# Copyright 2026 Google LLC. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""TensorCore exact Top-K, DCP merge, and non-negative compaction primitives.

Designed for TPUs without a wide 32-subcore SparseCore. Every vector operation
executes on native `(8, 128)` `int32`
TensorCore VREGs using:
  1. An order-preserving self-inverse IEEE-754 `float32 <-> int32` bijection.
  2. Collision-driven candidate staging in VMEM/VREGs (filtering cold tiles in
     a handful of VPU ops with a single scalar synchronization per KV block).
  3. 2D VREG bitonic sort and bitonic top-K merge using single-instruction
     `tpu.dynamic_gather` (`jnp.take_along_axis` on `(8, 128)`) for intra-VREG
     lane/sublane permutes and zero-permute register pairing across blocks.
  4. 8-sublane KV stream partitioning + log2(P) sublane tree reduction when
     fewer than 8 query rows are active (`B in {1, 2, 4}` decode).
"""

from collections.abc import Callable, Sequence
import functools
import itertools
import math
import operator
from typing import Any, NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# Strictly smaller than `ord(-inf) == -0x7F800001` (-2,139,095,041), so even a
# valid `-inf` score beats an empty/masked slot.
EMPTY_ORD_SENTINEL: int = -0x80000000  # int32(-2147483648)
BITS_NEG_INF: int = -0x00800000  # 0xFF800000 as signed int32 (-8388608)
# Minimum SparseCore subcores (cores * subcores) for the SparseCore top-k path.
MIN_SPARSECORE_TOPK_SUBCORES: int = 32


def has_full_sparsecore_topk() -> bool:
  """Returns True if the TPU has at least 32 SparseCore subcores.

  When False, Lightning Indexer uses the TensorCore top-k, DCP merge, and
  compaction kernels instead of SparseCore.
  """
  sc = pltpu.get_tpu_info().sparse_core
  return (
      sc is not None
      and sc.num_cores * sc.num_subcores >= MIN_SPARSECORE_TOPK_SUBCORES
  )


def next_power_of_2(x: int) -> int:
  if x <= 1:
    return 1
  return 1 << (x - 1).bit_length()


def align_to(x: int, a: int) -> int:
  return ((x + a - 1) // a) * a


def topk_capacity(k: int) -> tuple[int, int]:
  """Returns `(k_cap, num_blocks)` where `k_cap = 128 * num_blocks >= k`."""
  if k <= 0:
    raise ValueError(f"k must be positive, got {k}.")
  k_cap = max(128, next_power_of_2(k))
  return k_cap, k_cap // 128


def sublane_partition_count(bq_total: int, bkv_sz: int) -> int:
  """Number of sublanes cooperating per query row (`1, 2, or 8`)."""
  if bq_total >= 5 or (bq_total >= 2 and bkv_sz <= 2048):
    return 1
  bq_pow2 = next_power_of_2(max(1, bq_total))
  max_parts = 8 if bq_pow2 == 1 else 2
  num_tiles = max(1, bkv_sz // 128)
  return math.gcd(max_parts, num_tiles)


# --------------------------------------------------------------------------- #
# Order-preserving float32 <-> int32 bijection.
# --------------------------------------------------------------------------- #


def f32_bits_to_ord_i32(bits: jax.Array, valid_mask: jax.Array) -> jax.Array:
  """Maps raw `int32` IEEE-754 float32 bits to monotonic signed `int32` keys.

  Matches XLA `jax.lax.top_k`'s IEEE-754 `totalOrder` (`+0.0 > -0.0`, with
  `ord(+0.0) == 0` and `ord(-0.0) == -1`) and is an exact self-inverse
  bijection on all non-sentinel bit patterns.

  Args:
    bits: `int32` array of raw IEEE-754 `float32` bit patterns.
    valid_mask: Boolean mask, broadcastable to `bits`; masked-out entries map
      to `EMPTY_ORD_SENTINEL`.

  Returns:
    `int32` order keys with the same shape as `bits`.
  """
  sign_mask = lax.shift_right_arithmetic(bits, jnp.int32(31))
  ord_key = lax.bitwise_xor(
      bits, lax.bitwise_and(sign_mask, jnp.int32(0x7FFFFFFF))
  )
  return jnp.where(valid_mask, ord_key, jnp.int32(EMPTY_ORD_SENTINEL))


def f32_to_ord_i32(x: jax.Array, valid_mask: jax.Array) -> jax.Array:
  """Maps `float32` scores to monotonic signed `int32` keys."""
  bits = lax.bitcast_convert_type(x.astype(jnp.float32), jnp.int32)
  return f32_bits_to_ord_i32(bits, valid_mask)


def ord_i32_to_f32_bits(ord_key: jax.Array, is_valid: jax.Array) -> jax.Array:
  """Inverse of `f32_bits_to_ord_i32`: recovers exact `float32` bit patterns."""
  sign_mask = lax.shift_right_arithmetic(ord_key, jnp.int32(31))
  bits = lax.bitwise_xor(
      ord_key, lax.bitwise_and(sign_mask, jnp.int32(0x7FFFFFFF))
  )
  return jnp.where(is_valid, bits, jnp.int32(BITS_NEG_INF))


# --------------------------------------------------------------------------- #
# Native (8, 128) VREG bitonic sort & top-K merge primitives.
# --------------------------------------------------------------------------- #


def _lanes_2d() -> jax.Array:
  """Returns `(8, 128)` `int32` lane iota via hardware `tpu.iota`."""
  return lax.broadcasted_iota(jnp.int32, (8, 128), 1)


def _sublanes_2d() -> jax.Array:
  """Returns `(8, 128)` `int32` sublane iota via hardware `tpu.iota`."""
  return lax.broadcasted_iota(jnp.int32, (8, 128), 0)


def _gather_lanes(x: jax.Array, idx: jax.Array) -> jax.Array:
  """Single-VREG `tpu.dynamic_gather` along lane axis (`axis=-1`)."""
  return jnp.take_along_axis(
      x,
      idx,
      axis=-1,
      mode="promise_in_bounds",
      wrap_negative_indices=False,
  )


def _gather_sublanes(x: jax.Array, idx: jax.Array) -> jax.Array:
  """Single-VREG `tpu.dynamic_gather` along sublane axis (`axis=-2`)."""
  return jnp.take_along_axis(
      x,
      idx,
      axis=-2,
      mode="promise_in_bounds",
      wrap_negative_indices=False,
  )


def better_pair(
    ord_a: jax.Array,
    idx_a: jax.Array,
    ord_b: jax.Array,
    idx_b: jax.Array,
) -> jax.Array:
  """Strict `(score, -index)` comparator matching `jax.lax.top_k` tie-breaks."""
  return (ord_a > ord_b) | ((ord_a == ord_b) & (idx_a < idx_b))


def _compare_swap_lane_stage(
    ord_b: Sequence[jax.Array],
    idx_b: Sequence[jax.Array],
    *,
    d: int,
    lane_stage_log: int | None,
    descending: bool,
    split_dir: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Executes one intra-VREG (`d < 128`) bitonic stage across all `R` blocks."""
  num_blocks = len(ord_b)
  half = num_blocks // 2
  lanes = _lanes_2d()
  partner_idx = lax.bitwise_xor(lanes, jnp.int32(d))
  is_upper = lax.bitwise_and(lanes, jnp.int32(d)) != 0

  if lane_stage_log is None:
    shared_want_max = ~is_upper if descending else is_upper
  else:
    parity = (
        lax.bitwise_and(
            lax.shift_right_arithmetic(lanes, jnp.int32(lane_stage_log)),
            jnp.int32(1),
        )
        == 0
    )
    dir_desc_v = parity if descending else ~parity
    shared_want_max = lax.bitwise_xor(dir_desc_v, is_upper)

  new_ord: list[jax.Array] = []
  new_idx: list[jax.Array] = []
  for r in range(num_blocks):
    want_max = (
        ~shared_want_max if (split_dir and r >= half) else shared_want_max
    )
    o_self, i_self = ord_b[r], idx_b[r]
    o_part = _gather_lanes(o_self, partner_idx)
    i_part = _gather_lanes(i_self, partner_idx)

    # Distinct slots always hold distinct KV indices (or identical empty
    # sentinels where swapping is a no-op), so `self_better == ~part_better`
    # everywhere a swap changes the value: `(want_max & p) | (~want_max & ~p)`
    # simplifies to `~want_max ^ p` (1 mask XOR instead of 9 VPU mask ops).
    part_better = better_pair(o_part, i_part, o_self, i_self)
    swap = lax.bitwise_xor(~want_max, part_better)

    new_ord.append(jnp.where(swap, o_part, o_self))
    new_idx.append(jnp.where(swap, i_part, i_self))
  return new_ord, new_idx


def _compare_swap_block_stage(
    ord_b: Sequence[jax.Array],
    idx_b: Sequence[jax.Array],
    *,
    r_step: int,
    stage_log: int | None,
    log_b: int,
    descending: bool,
    split_dir: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Executes one inter-VREG block stage (`r_step < R`) with zero permutes."""
  num_blocks = len(ord_b)
  half = num_blocks // 2
  new_ord = list(ord_b)
  new_idx = list(idx_b)
  dir_desc_v: jax.Array | None = None
  if stage_log is not None and stage_log >= log_b:
    lanes = _lanes_2d()
    parity = (
        lax.bitwise_and(
            lax.shift_right_arithmetic(lanes, jnp.int32(stage_log - log_b)),
            jnp.int32(1),
        )
        == 0
    )
    dir_desc_v = parity if descending else ~parity

  for r0 in range(num_blocks):
    if (r0 & r_step) != 0:
      continue
    r1 = r0 | r_step
    flip = split_dir and (r0 >= half)
    o0, i0 = ord_b[r0], idx_b[r0]
    o1, i1 = ord_b[r1], idx_b[r1]
    if dir_desc_v is not None:
      dd_v = ~dir_desc_v if flip else dir_desc_v
      r1_better = better_pair(o1, i1, o0, i0)
      swap = lax.bitwise_xor(~dd_v, r1_better)
    else:
      dir_desc = descending != flip
      if stage_log is not None:
        dir_desc = (((r0 >> stage_log) & 1) == 0) == dir_desc
      swap = (
          better_pair(o1, i1, o0, i0)
          if dir_desc
          else better_pair(o0, i0, o1, i1)
      )
    new_ord[r0] = jnp.where(swap, o1, o0)
    new_ord[r1] = jnp.where(swap, o0, o1)
    new_idx[r0] = jnp.where(swap, i1, i0)
    new_idx[r1] = jnp.where(swap, i0, i1)
  return new_ord, new_idx


# Multi-block bitonic primitives keep `128 * R` items (`R = 2**log_b`) per
# sublane in column-first ("lane-major") order `pos = (lane << log_b) | r`:
#   * bits `[0, log_b)` index register block `r` (`0` cross-lane permutes);
#   * bits `[log_b, log_b + 7)` index lane `0..127` (`1` dynamic_gather).
# `lane_major_to_block_major` converts final results back to `r * 128 + lane`.
# In `bitonic_topk_2r_to_r` and `bitonic_topk_4r_to_r`, the top 1 or 2 bits of
# the sort network are mapped to lane bits `0` (and `1`) so the final top-half
# split pairs adjacent lanes via `_compact_half_blocks`.


def lane_major_to_block_major(
    blocks: tuple[jax.Array, ...],
) -> tuple[jax.Array, ...]:
  """Transposes `R` blocks from lane-major `lane * R + r` to `r * 128 + lane`.

  Args:
    blocks: Power-of-two `R` `(8, 128)` blocks in lane-major order.

  Returns:
    `R` `(8, 128)` blocks in contiguous block-major (`r * 128 + lane`) order.
  """
  num_blocks = len(blocks)
  if num_blocks <= 1:
    return blocks
  log_b = (num_blocks - 1).bit_length()
  lanes = _lanes_2d()
  l_rot = lax.bitwise_or(
      lax.shift_right_arithmetic(lanes, jnp.int32(log_b)),
      lax.shift_left(
          lax.bitwise_and(lanes, jnp.int32(num_blocks - 1)),
          jnp.int32(7 - log_b),
      ),
  )
  cur = [_gather_lanes(blk, l_rot) for blk in blocks]
  for s in range(log_b):
    step = 1 << s
    mask = lax.bitwise_and(lanes, jnp.int32(step)) != 0
    partner = lax.bitwise_xor(lanes, jnp.int32(step))
    nxt = list(cur)
    for r0 in range(num_blocks):
      if (r0 & step) != 0:
        continue
      r1 = r0 | step
      cross = jnp.where(mask, cur[r0], cur[r1])
      cross_p = _gather_lanes(cross, partner)
      nxt[r0] = jnp.where(mask, cross_p, cur[r0])
      nxt[r1] = jnp.where(mask, cur[r1], cross_p)
    cur = nxt
  return tuple(cur)


def _run_bitonic_step(
    ords: Sequence[jax.Array],
    idxs: Sequence[jax.Array],
    *,
    j: int,
    log_b: int,
    lane_bit: int | None = None,
    lane_stage_log: int | None = None,
    block_stage_log: int | None = None,
    descending: bool = True,
    split_dir: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Runs bitonic step `j` via a lane gather (`j >= log_b`) or block swap."""
  if j >= log_b:
    bit = (j - log_b) if lane_bit is None else lane_bit
    return _compare_swap_lane_stage(
        ords,
        idxs,
        d=1 << bit,
        lane_stage_log=lane_stage_log,
        descending=descending,
        split_dir=split_dir,
    )
  return _compare_swap_block_stage(
      ords,
      idxs,
      r_step=1 << j,
      stage_log=block_stage_log,
      log_b=log_b,
      descending=descending,
      split_dir=split_dir,
  )


def bitonic_merge_blocks(
    ord_blocks: tuple[jax.Array, ...],
    idx_blocks: tuple[jax.Array, ...],
    *,
    descending: bool = True,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Sorts a lane-major bitonic sequence held in `R` `(8, 128)` blocks."""
  num_blocks = len(ord_blocks)
  log_b = (num_blocks - 1).bit_length()
  total_log = 7 + log_b
  ord_b: Sequence[jax.Array] = ord_blocks
  idx_b: Sequence[jax.Array] = idx_blocks

  for j in range(total_log - 1, -1, -1):
    ord_b, idx_b = _run_bitonic_step(
        ord_b, idx_b, j=j, log_b=log_b, descending=descending
    )
  return tuple(ord_b), tuple(idx_b)


def _bitonic_sort_stages(
    ord_b: list[jax.Array],
    idx_b: list[jax.Array],
    *,
    log_b: int,
    descending: bool,
    split_dir: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Runs all column-first bitonic sort stages over `ord_b` / `idx_b`."""
  total_log = 7 + log_b
  for s in range(1, total_log + 1):
    stage_log = None if s == total_log else s
    lane_stage_log = None if stage_log is None else (stage_log - log_b)
    for j in range(s - 1, -1, -1):
      ord_b, idx_b = _run_bitonic_step(
          ord_b,
          idx_b,
          j=j,
          log_b=log_b,
          lane_stage_log=lane_stage_log,
          block_stage_log=stage_log,
          descending=descending,
          split_dir=split_dir,
      )
  return ord_b, idx_b


def _compact_half_blocks(
    ords: Sequence[jax.Array],
    idxs: Sequence[jax.Array],
    *,
    d: int,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Packs lane-`d` winners of the two `R`-block halves into `R` blocks."""
  r_half = len(ords) // 2
  lanes = _lanes_2d()
  p_idx = lax.bitwise_xor(lanes, jnp.int32(d))
  even_lane = lax.bitwise_and(lanes, jnp.int32(d)) == 0

  def _winner(o: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
    op = _gather_lanes(o, p_idx)
    ip = _gather_lanes(i, p_idx)
    take = better_pair(op, ip, o, i)
    return jnp.where(take, op, o), jnp.where(take, ip, i)

  packed_o: list[jax.Array] = []
  packed_i: list[jax.Array] = []
  for r in range(r_half):
    wo0, wi0 = _winner(ords[r], idxs[r])
    wo1, wi1 = _winner(ords[r + r_half], idxs[r + r_half])
    packed_o.append(jnp.where(even_lane, wo0, wo1))
    packed_i.append(jnp.where(even_lane, wi0, wi1))
  return packed_o, packed_i


def bitonic_sort_blocks(
    ord_blocks: tuple[jax.Array, ...],
    idx_blocks: tuple[jax.Array, ...],
    *,
    descending: bool = True,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Column-first bitonic sort of `128 * R` values into `lane * R + r` order.

  Args:
    ord_blocks: Power-of-two `R` `(8, 128)` `int32` order-key blocks.
    idx_blocks: Indices matching `ord_blocks`.
    descending: Whether to sort in descending `(score, -index)` order.

  Returns:
    `(sorted_ord, sorted_idx)` in lane-major (`lane * R + r`) order.
  """
  log_b = (len(ord_blocks) - 1).bit_length()
  ord_b, idx_b = _bitonic_sort_stages(
      list(ord_blocks), list(idx_blocks), log_b=log_b, descending=descending
  )
  return tuple(ord_b), tuple(idx_b)


def bitonic_topk_2r_to_r(
    ord_a: tuple[jax.Array, ...],
    idx_a: tuple[jax.Array, ...],
    ord_b: tuple[jax.Array, ...],
    idx_b: tuple[jax.Array, ...],
    *,
    descending: bool = True,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Fused Top-`128 * R` bitonic sort-and-compact of two `R`-block chunks.

  Args:
    ord_a: First chunk of power-of-two `R` `(8, 128)` order-key blocks.
    idx_a: Indices matching `ord_a`.
    ord_b: Second chunk of `R` `(8, 128)` order-key blocks.
    idx_b: Indices matching `ord_b`.
    descending: Sort order of the returned top `128 * R` entries.

  Returns:
    `(top_ord, top_idx)` of `R` `(8, 128)` blocks in lane-major order.
  """
  r_out = len(ord_a)
  assert len(ord_b) == r_out
  log_b = (r_out - 1).bit_length()
  log_2b = log_b + 1
  total_log = 7 + log_2b
  ords = list(ord_a) + list(ord_b)
  idxs = list(idx_a) + list(idx_b)

  # Route the MSB of the `2R`-block bitonic network to lane bit `0` (`d = 1`)
  # so `_compact_half_blocks(..., d=1)` can pack both halves' lane winners.
  for s in range(1, total_log):
    if s < log_2b:
      lane_stage_log = None
    elif s < total_log - 1:
      lane_stage_log = s - log_2b + 1
    else:
      lane_stage_log = 0
    block_stage_log = s if lane_stage_log is None else (log_2b + lane_stage_log)
    for j in range(s - 1, -1, -1):
      ords, idxs = _run_bitonic_step(
          ords,
          idxs,
          j=j,
          log_b=log_2b,
          lane_bit=j - log_2b + 1,
          lane_stage_log=lane_stage_log,
          block_stage_log=block_stage_log,
          descending=True,
      )

  packed_o, packed_i = _compact_half_blocks(ords, idxs, d=1)
  return bitonic_merge_blocks(
      tuple(packed_o), tuple(packed_i), descending=descending
  )


def bitonic_topk_4r_to_r(
    ords_4r: tuple[jax.Array, ...],
    idxs_4r: tuple[jax.Array, ...],
    *,
    descending: bool = True,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Fused Top-`128 * R` bitonic sort-and-compact of `4 * R` blocks.

  Args:
    ords_4r: `4 * R` (`R` a power of two) `(8, 128)` order-key blocks.
    idxs_4r: Indices matching `ords_4r`.
    descending: Sort order of the returned top `128 * R` entries.

  Returns:
    `(top_ord, top_idx)` of `R` `(8, 128)` blocks in lane-major order.
  """
  num_in = len(ords_4r)
  assert num_in % 4 == 0 and len(idxs_4r) == num_in
  r_out = num_in // 4
  log_b = (r_out - 1).bit_length()
  log_2b = log_b + 1
  log_4b = log_b + 2
  total_log = 7 + log_4b
  ords = list(ords_4r)
  idxs = list(idxs_4r)

  # Map the top two position bits (`total_log - 2`, `total_log - 1`) to lane
  # bits `0` and `1` so the two 2x compactions pair lanes at `d = 2` then `1`.
  def _lane_bit(pos_bit: int) -> int:
    if pos_bit < total_log - 2:
      return pos_bit - log_4b + 2
    if pos_bit == total_log - 2:
      return 0
    return 1

  for s in range(1, total_log - 1):
    dir_pos_bit = s if s < total_log - 2 else (total_log - 1)
    if dir_pos_bit < log_4b:
      lane_stage_log = None
      block_stage_log = dir_pos_bit
    else:
      lane_stage_log = _lane_bit(dir_pos_bit)
      block_stage_log = log_4b + lane_stage_log
    for j in range(s - 1, -1, -1):
      ords, idxs = _run_bitonic_step(
          ords,
          idxs,
          j=j,
          log_b=log_4b,
          lane_bit=_lane_bit(j) if j >= log_4b else None,
          lane_stage_log=lane_stage_log,
          block_stage_log=block_stage_log,
          descending=True,
      )

  mid_o, mid_i = _compact_half_blocks(ords, idxs, d=2)

  for j in range(log_b + 6, -1, -1):
    mid_o, mid_i = _run_bitonic_step(
        mid_o,
        mid_i,
        j=j,
        log_b=log_2b,
        lane_bit=j - log_b,
        lane_stage_log=0,
        block_stage_log=log_2b,
        descending=True,
    )

  packed_o, packed_i = _compact_half_blocks(mid_o, mid_i, d=1)
  return bitonic_merge_blocks(
      tuple(packed_o), tuple(packed_i), descending=descending
  )


def bitonic_sort_blocks_pair(
    ord_a: tuple[jax.Array, ...],
    idx_a: tuple[jax.Array, ...],
    ord_b: tuple[jax.Array, ...],
    idx_b: tuple[jax.Array, ...],
    *,
    desc_a: bool = True,
    desc_b: bool = False,
) -> tuple[
    tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]],
    tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]],
]:
  """Sorts two independent `R`-block chunks in lock-step into lane-major order.

  Args:
    ord_a: First chunk of power-of-two `R` `(8, 128)` order-key blocks.
    idx_a: Indices matching `ord_a`.
    ord_b: Second chunk of `R` `(8, 128)` order-key blocks.
    idx_b: Indices matching `ord_b`.
    desc_a: Sort direction for `(ord_a, idx_a)`.
    desc_b: Sort direction for `(ord_b, idx_b)`.

  Returns:
    `((sorted_a_ord, sorted_a_idx), (sorted_b_ord, sorted_b_idx))`, each in
    lane-major (`lane * R + r`) order.
  """
  num_blocks = len(ord_a)
  ords, idxs = _bitonic_sort_stages(
      list(ord_a) + list(ord_b),
      list(idx_a) + list(idx_b),
      log_b=(num_blocks - 1).bit_length(),
      descending=desc_a,
      split_dir=desc_a != desc_b,
  )
  return (
      (tuple(ords[:num_blocks]), tuple(idxs[:num_blocks])),
      (tuple(ords[num_blocks:]), tuple(idxs[num_blocks:])),
  )


def bitonic_topk_merge_blocks(
    top_ord: tuple[jax.Array, ...],
    top_idx: tuple[jax.Array, ...],
    cand_asc_ord: tuple[jax.Array, ...],
    cand_asc_idx: tuple[jax.Array, ...],
    *,
    descending: bool = True,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Returns the top `128 * R` of `top` (desc) and `cand` (asc), sorted."""
  merged_ord: list[jax.Array] = []
  merged_idx: list[jax.Array] = []
  for o_t, i_t, o_c, i_c in zip(top_ord, top_idx, cand_asc_ord, cand_asc_idx):
    take_cand = better_pair(o_c, i_c, o_t, i_t)
    merged_ord.append(jnp.where(take_cand, o_c, o_t))
    merged_idx.append(jnp.where(take_cand, i_c, i_t))
  return bitonic_merge_blocks(
      tuple(merged_ord), tuple(merged_idx), descending=descending
  )


def extract_row_kth_threshold(
    top_ord: tuple[jax.Array, ...],
    k: int,
) -> jax.Array:
  """Broadcasts each sublane's `(k - 1)`-th sorted key to `(8, 128)`."""
  num_blocks = len(top_ord)
  k_blk = (k - 1) % num_blocks
  k_lane = (k - 1) // num_blocks
  lane_idx = jnp.full((8, 128), k_lane, dtype=jnp.int32)
  return _gather_lanes(top_ord[k_blk], lane_idx)


def reduce_sublane_partitions(
    top_ord: tuple[jax.Array, ...],
    top_idx: tuple[jax.Array, ...],
    *,
    num_partitions: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Tree-reduces `num_partitions` sublanes per query, compacting to sublane q.

  Query `q` initially owns sublanes `[q * P, (q + 1) * P)`; on return its
  merged top-k is in sublane `q`.

  Args:
    top_ord: Per-sublane descending order keys, one `(8, 128)` block per
      128 slots.
    top_idx: Indices matching `top_ord`.
    num_partitions: Number of sublanes `P` cooperating per query.

  Returns:
    `(top_ord, top_idx)` with each query's merged top-k in sublane `q`.
  """
  if num_partitions <= 1:
    return top_ord, top_idx

  rev_lanes = lax.bitwise_xor(_lanes_2d(), jnp.int32(127))
  sublanes = _sublanes_2d()
  num_blocks = len(top_ord)
  step_p = num_partitions // 2
  while step_p >= 1:
    partner_sublanes = lax.bitwise_xor(sublanes, jnp.int32(step_p))
    cand_asc_ord = tuple(
        _gather_lanes(
            _gather_sublanes(top_ord[num_blocks - 1 - r], partner_sublanes),
            rev_lanes,
        )
        for r in range(num_blocks)
    )
    cand_asc_idx = tuple(
        _gather_lanes(
            _gather_sublanes(top_idx[num_blocks - 1 - r], partner_sublanes),
            rev_lanes,
        )
        for r in range(num_blocks)
    )
    top_ord, top_idx = bitonic_topk_merge_blocks(
        top_ord, top_idx, cand_asc_ord, cand_asc_idx
    )
    step_p //= 2

  # Sublane `q * num_partitions` holds query `q`; compact to sublane `q`.
  compact_idx = jnp.minimum(sublanes * jnp.int32(num_partitions), jnp.int32(7))
  top_ord = tuple(_gather_sublanes(o, compact_idx) for o in top_ord)
  top_idx = tuple(_gather_sublanes(i, compact_idx) for i in top_idx)
  return top_ord, top_idx


# --------------------------------------------------------------------------- #
# Collision-driven VMEM streaming accumulator.
# --------------------------------------------------------------------------- #


def init_topk_vmem(
    top_ord_ref: Any,
    top_idx_ref: Any,
    cand_ord_ref: Any,
    cand_idx_ref: Any,
    tau_ref: Any,
    *,
    num_q_groups: int,
    num_blocks: int,
) -> None:
  """Initializes streaming Top-K VMEM state for a new query block."""
  empty_ord = jnp.full((8, 128), EMPTY_ORD_SENTINEL, dtype=jnp.int32)
  empty_idx = jnp.full((8, 128), -1, dtype=jnp.int32)

  def _init_group(g, _):
    tau_ref[g] = empty_ord
    for r in range(num_blocks):
      top_ord_ref[g, r] = empty_ord
      top_idx_ref[g, r] = empty_idx
      cand_ord_ref[g, r] = empty_ord
      cand_idx_ref[g, r] = empty_idx
    return None

  if num_q_groups == 1:
    _init_group(0, None)
  else:
    lax.fori_loop(0, num_q_groups, _init_group, None)


def accumulate_subbatch_vmem(
    top_ord_ref: Any,
    top_idx_ref: Any,
    cand_ord_ref: Any,
    cand_idx_ref: Any,
    tau_ref: Any,
    *,
    q_group: jax.Array | int,
    tile_ords: tuple[jax.Array, ...],
    tile_idxs: tuple[jax.Array, ...],
    sub_step: jax.Array | int,
    k: int,
    num_blocks: int,
    tau_floor: jax.Array | None = None,
    inclusive: bool = False,
) -> None:
  """Streams `W` `(8, 128)` tiles (`W | num_blocks`) into VMEM Top-K state.

  Fast path (`~95%+` of steps): 1 scalar reduction across all `W` tiles, zero
  permutes, updating only the `W` target candidate buckets in place.
  Slow path (collision): tries a 64-lane XOR secondary probe when `W == 1`, and
  otherwise flushes all `num_blocks` candidate buckets into `top` via bitonic
  sort + merge, tightens `tau`, and stages the incoming tiles cleanly.

  Args:
    top_ord_ref: VMEM ref of the running descending top-k order keys.
    top_idx_ref: VMEM ref of the indices matching `top_ord_ref`.
    cand_ord_ref: VMEM ref of the staged candidate order keys.
    cand_idx_ref: VMEM ref of the indices matching `cand_ord_ref`.
    tau_ref: VMEM ref of each row's current k-th best order key.
    q_group: Query group (first index) of the refs to update.
    tile_ords: `W` incoming `(8, 128)` order-key tiles.
    tile_idxs: Indices matching `tile_ords`.
    sub_step: Streaming step, selecting the candidate buckets to target.
    k: Number of top entries to keep.
    num_blocks: Number of `(8, 128)` blocks in the top-k state.
    tau_floor: Optional extra per-row lower bound on the k-th best order key
      (backed by `k` entries held outside this state); the effective
      threshold is `max(tau, tau_floor)`.
    inclusive: Whether to keep entries equal to the threshold. Required when
      incoming tiles are not in increasing index order relative to the
      entries backing the threshold, so that index tie-breaks stay exact.
  """
  w_len = len(tile_ords)

  def _eff(t):
    if tau_floor is not None:
      t = jnp.maximum(t, tau_floor)
    if inclusive:
      t = jnp.where(t == EMPTY_ORD_SENTINEL, t, t - 1)
    return t

  assert len(tile_idxs) == w_len
  assert num_blocks % w_len == 0
  num_phases = num_blocks // w_len

  tau = _eff(tau_ref[q_group])
  if num_phases == 1:
    base_r = 0
    cand_o = [cand_ord_ref[q_group, w] for w in range(w_len)]
  else:
    phase = sub_step % num_phases
    base_r = phase * w_len
    cand_o = [cand_ord_ref[q_group, base_r + w] for w in range(w_len)]

  hots = [tile_ords[w] > tau for w in range(w_len)]
  colls = [hots[w] & (cand_o[w] > tau) for w in range(w_len)]

  hot_union = hots[0]
  coll_union = colls[0]
  for w in range(1, w_len):
    hot_union = hot_union | hots[w]
    coll_union = coll_union | colls[w]

  # Single scalar check for completely cold sub-batches: zero VMEM writes!
  @pl.when(jnp.any(hot_union))
  def _on_any_hot():
    any_coll = jnp.any(coll_union)

    @pl.when(~any_coll)
    def _fast_stage():
      for w in range(w_len):
        r_idx = w if num_phases == 1 else base_r + w
        cand_ord_ref[q_group, r_idx] = jnp.where(
            hots[w], tile_ords[w], cand_o[w]
        )
        cand_idx_ref[q_group, r_idx] = jnp.where(
            hots[w], tile_idxs[w], cand_idx_ref[q_group, r_idx]
        )

    @pl.when(any_coll)
    def _on_collision():
      def _flush_and_stage():
        cur_top_o = tuple(top_ord_ref[q_group, r] for r in range(num_blocks))
        cur_top_i = tuple(top_idx_ref[q_group, r] for r in range(num_blocks))
        cur_cand_o = tuple(cand_ord_ref[q_group, r] for r in range(num_blocks))
        cur_cand_i = tuple(cand_idx_ref[q_group, r] for r in range(num_blocks))

        cand_asc_o, cand_asc_i = bitonic_sort_blocks(
            cur_cand_o, cur_cand_i, descending=False
        )
        new_top_o, new_top_i = bitonic_topk_merge_blocks(
            cur_top_o, cur_top_i, cand_asc_o, cand_asc_i
        )
        for r in range(num_blocks):
          top_ord_ref[q_group, r] = new_top_o[r]
          top_idx_ref[q_group, r] = new_top_i[r]

        new_tau = extract_row_kth_threshold(new_top_o, k)
        tau_ref[q_group] = new_tau
        new_tau = _eff(new_tau)

        empty_o = jnp.full((8, 128), EMPTY_ORD_SENTINEL, dtype=jnp.int32)
        empty_i = jnp.full((8, 128), -1, dtype=jnp.int32)
        if num_phases == 1:
          for w in range(w_len):
            keep = tile_ords[w] > new_tau
            cand_ord_ref[q_group, w] = jnp.where(keep, tile_ords[w], empty_o)
            cand_idx_ref[q_group, w] = jnp.where(keep, tile_idxs[w], empty_i)
        else:
          for r in range(num_blocks):
            cand_ord_ref[q_group, r] = empty_o
            cand_idx_ref[q_group, r] = empty_i
          for w in range(w_len):
            r_idx = base_r + w
            keep = tile_ords[w] > new_tau
            cand_ord_ref[q_group, r_idx] = jnp.where(
                keep, tile_ords[w], empty_o
            )
            cand_idx_ref[q_group, r_idx] = jnp.where(
                keep, tile_idxs[w], empty_i
            )

      if w_len == 1:
        # 2-choice 64-lane XOR secondary probe (only paid on a collision).
        xor64 = lax.bitwise_xor(_lanes_2d(), jnp.int32(64))
        shuf_o = _gather_lanes(tile_ords[0], xor64)
        shuf_i = _gather_lanes(tile_idxs[0], xor64)
        shuf_hot = shuf_o > tau
        shuf_coll = jnp.any(shuf_hot & (cand_o[0] > tau))

        @pl.when(~shuf_coll)
        def _secondary_stage():
          r_idx = 0 if num_phases == 1 else base_r
          cand_ord_ref[q_group, r_idx] = jnp.where(shuf_hot, shuf_o, cand_o[0])
          cand_idx_ref[q_group, r_idx] = jnp.where(
              shuf_hot, shuf_i, cand_idx_ref[q_group, r_idx]
          )

        @pl.when(shuf_coll)
        def _secondary_flush():
          _flush_and_stage()

      else:
        _flush_and_stage()


def finalize_topk_vmem(
    top_ord_ref: Any,
    top_idx_ref: Any,
    cand_ord_ref: Any,
    cand_idx_ref: Any,
    tau_ref: Any,
    *,
    q_group: jax.Array | int,
    num_blocks: int,
    num_partitions: int = 1,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Flushes remaining staged candidates and reduces sublane partitions."""
  tau = tau_ref[q_group]
  cand_hot = cand_ord_ref[q_group, 0] > tau
  for r in range(1, num_blocks):
    cand_hot = cand_hot | (cand_ord_ref[q_group, r] > tau)

  @pl.when(jnp.any(cand_hot))
  def _final_flush():
    cur_top_o = tuple(top_ord_ref[q_group, r] for r in range(num_blocks))
    cur_top_i = tuple(top_idx_ref[q_group, r] for r in range(num_blocks))
    cur_cand_o = tuple(cand_ord_ref[q_group, r] for r in range(num_blocks))
    cur_cand_i = tuple(cand_idx_ref[q_group, r] for r in range(num_blocks))
    cand_asc_o, cand_asc_i = bitonic_sort_blocks(
        cur_cand_o, cur_cand_i, descending=False
    )
    merged_o, merged_i = bitonic_topk_merge_blocks(
        cur_top_o, cur_top_i, cand_asc_o, cand_asc_i
    )
    for r in range(num_blocks):
      top_ord_ref[q_group, r] = merged_o[r]
      top_idx_ref[q_group, r] = merged_i[r]

  final_o = tuple(top_ord_ref[q_group, r] for r in range(num_blocks))
  final_i = tuple(top_idx_ref[q_group, r] for r in range(num_blocks))
  if num_partitions > 1:
    final_o, final_i = reduce_sublane_partitions(
        final_o,
        final_i,
        num_partitions=num_partitions,
    )
  return lane_major_to_block_major(final_o), lane_major_to_block_major(final_i)


# --------------------------------------------------------------------------- #
# Per-lane sorted candidate lists (VALU-only streaming filter).
# --------------------------------------------------------------------------- #

# List levels kept in registers at a time by `lane_lists_insert_vmem`.
_LANE_LEVEL_BLOCK = 4


def lane_list_depth(num_blocks: int) -> int:
  """Depth `L` of the per-`(row, lane)` sorted candidate lists.

  Each row keeps `128 * L` candidates. The per-lane `num_blocks`-th best
  bounds the row's k-th best from below, and `L` is sized so that an entry
  falling off a list above that bound is rare for typical score streams.

  Args:
    num_blocks: Number of `(8, 128)` blocks of the top-k state.

  Returns:
    The list depth, a multiple of `num_blocks`.
  """
  if num_blocks <= 2:
    return 24
  if num_blocks == 4:
    return 32
  if num_blocks == 8:
    return 48
  return 4 * num_blocks


def init_lane_lists_vmem(
    lst_ord_ref: Any,
    lst_idx_ref: Any,
    *,
    q_group: jax.Array | int,
    depth: int,
) -> None:
  """Empties the per-lane candidate lists of `q_group`."""
  empty_o = jnp.full((8, 128), EMPTY_ORD_SENTINEL, dtype=jnp.int32)
  empty_i = jnp.full((8, 128), -1, dtype=jnp.int32)
  for i in range(depth):
    lst_ord_ref[q_group, i] = empty_o
    lst_idx_ref[q_group, i] = empty_i


def lane_lists_insert_vmem(
    lst_ord_ref: Any,
    lst_idx_ref: Any,
    *,
    q_group: jax.Array | int,
    tile_ords: tuple[jax.Array, ...],
    tile_idxs: tuple[jax.Array, ...],
    depth: int,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Inserts `W` tiles into the per-`(row, lane)` descending sorted lists.

  Each `(row, lane)` slot holds a descending list of `depth` entries across
  `depth` VMEM blocks. Tiles must arrive in strictly increasing KV index order
  per slot, so a new entry only moves above strictly smaller order keys and
  ties keep the lower index first. Pure VALU: one compare and four selects
  per tile and level, with no cross-lane permutes or scalar syncs.

  Args:
    lst_ord_ref: VMEM ref `[groups, depth, 8, 128]` of list order keys.
    lst_idx_ref: VMEM ref `[groups, depth, 8, 128]` of list indices.
    q_group: Query group (first index) of the refs to update.
    tile_ords: `W` incoming `(8, 128)` order-key tiles.
    tile_idxs: Indices matching `tile_ords`.
    depth: List depth `L`.

  Returns:
    `(ords, idxs)` of the `W` entries that fell off the end of the lists.
  """
  carry_o = list(tile_ords)
  carry_i = list(tile_idxs)
  # Levels are processed in small blocks whose loads are issued before the
  # previous block's stores, so the scheduler can overlap the
  # (level, tile) wavefront instead of serializing on VMEM dependencies.
  blocks = [
      range(lo, min(lo + _LANE_LEVEL_BLOCK, depth))
      for lo in range(0, depth, _LANE_LEVEL_BLOCK)
  ]

  def _load(levels):
    return [(lst_ord_ref[q_group, l], lst_idx_ref[q_group, l]) for l in levels]

  cur = _load(blocks[0])
  for b, levels in enumerate(blocks):
    nxt = _load(blocks[b + 1]) if b + 1 < len(blocks) else []
    out = []
    for a_o, a_i in cur:
      for w in range(len(tile_ords)):
        # Lists are sorted, so `x > a` holds from the insertion point onward.
        take = tile_ords[w] > a_o
        new_o = jnp.where(take, carry_o[w], a_o)
        new_i = jnp.where(take, carry_i[w], a_i)
        carry_o[w] = jnp.where(take, a_o, carry_o[w])
        carry_i[w] = jnp.where(take, a_i, carry_i[w])
        a_o, a_i = new_o, new_i
      out.append((a_o, a_i))
    for lvl, (a_o, a_i) in zip(levels, out):
      lst_ord_ref[q_group, lvl] = a_o
      lst_idx_ref[q_group, lvl] = a_i
    cur = nxt
  return carry_o, carry_i


def lane_lists_tau_floor(
    lst_ord_ref: Any,
    *,
    q_group: jax.Array | int,
    num_blocks: int,
) -> jax.Array:
  """Per-row lower bound on the k-th best key held by the lane lists.

  Every lane of a row holds `num_blocks` entries at or above its
  `num_blocks`-th entry, so the lane-minimum of that level is backed by
  `128 * num_blocks >= k` entries.

  Args:
    lst_ord_ref: VMEM ref `[groups, depth, 8, 128]` of list order keys.
    q_group: Query group (first index) of the refs to read.
    num_blocks: Number of `(8, 128)` blocks of the top-k state.

  Returns:
    `(8, 128)` per-row bound broadcast across lanes.
  """
  level = lst_ord_ref[q_group, num_blocks - 1]
  return jnp.broadcast_to(jnp.min(level, axis=1, keepdims=True), (8, 128))


def exclusive_threshold(tau: jax.Array) -> jax.Array:
  """Returns `t` with `x > t` iff `x >= tau` (keeps the sentinel)."""
  return jnp.where(tau == EMPTY_ORD_SENTINEL, tau, tau - 1)


def finalize_lane_lists_vmem(
    top_ord_ref: Any,
    top_idx_ref: Any,
    cand_ord_ref: Any,
    cand_idx_ref: Any,
    tau_ref: Any,
    lst_ord_ref: Any,
    lst_idx_ref: Any,
    *,
    q_groups: tuple[jax.Array | int, ...],
    k: int,
    num_blocks: int,
    depth: int,
    num_partitions: int = 1,
) -> list[tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]]:
  """Merges staged candidates and the lane lists into the final Top-K.

  Lane lists are merged `num_blocks` levels at a time. Levels are sorted per
  lane, so a level group whose best entry is below the running k-th best is
  skipped. The query groups in `q_groups` are processed in lock-step so their
  latency-bound sorting networks overlap; merging a group that is not needed
  is harmless.

  Args:
    top_ord_ref: VMEM ref of the running descending top-k order keys.
    top_idx_ref: VMEM ref of the indices matching `top_ord_ref`.
    cand_ord_ref: VMEM ref of the staged candidate order keys.
    cand_idx_ref: VMEM ref of the indices matching `cand_ord_ref`.
    tau_ref: VMEM ref of each row's current k-th best order key.
    lst_ord_ref: VMEM ref `[groups, depth + num_blocks, 8, 128]` of list
      order keys; the last `num_blocks` levels are scratch.
    lst_idx_ref: VMEM ref of the list indices, shaped like `lst_ord_ref`.
    q_groups: Query groups (first index) of the refs to finalize.
    k: Number of top entries to keep.
    num_blocks: Number of `(8, 128)` blocks in the top-k state.
    depth: List depth `L` (a multiple of `num_blocks`).
    num_partitions: Number of sublanes cooperating per query.

  Returns:
    Per query group, `(ords, idxs)` final descending blocks, partition-reduced.
  """
  assert depth % num_blocks == 0

  def _merge_level_into_top(ref_o, ref_i, lvl0):
    loaded = [
        (
            tuple(top_ord_ref[g, r] for r in range(num_blocks)),
            tuple(top_idx_ref[g, r] for r in range(num_blocks)),
            tuple(ref_o[g, lvl0 + r] for r in range(num_blocks)),
            tuple(ref_i[g, lvl0 + r] for r in range(num_blocks)),
        )
        for g in q_groups
    ]
    if len(loaded) == 2 and num_blocks <= 4:
      (cur0_o, cur0_i, blk0_o, blk0_i), (cur1_o, cur1_i, blk1_o, blk1_i) = (
          loaded
      )
      (asc0_o, asc0_i), (asc1_o, asc1_i) = bitonic_sort_blocks_pair(
          blk0_o, blk0_i, blk1_o, blk1_i, desc_a=False, desc_b=False
      )
      merged = [
          bitonic_topk_merge_blocks(cur0_o, cur0_i, asc0_o, asc0_i),
          bitonic_topk_merge_blocks(cur1_o, cur1_i, asc1_o, asc1_i),
      ]
    else:
      merged = []
      for cur_o, cur_i, blk_o, blk_i in loaded:
        asc_o, asc_i = bitonic_sort_blocks(blk_o, blk_i, descending=False)
        merged.append(bitonic_topk_merge_blocks(cur_o, cur_i, asc_o, asc_i))
    for g, (m_o, m_i) in zip(q_groups, merged, strict=True):
      for r in range(num_blocks):
        top_ord_ref[g, r] = m_o[r]
        top_idx_ref[g, r] = m_i[r]
      tau_ref[g] = extract_row_kth_threshold(m_o, k)

  # The staged candidates become one more level group so that a single merge
  # body serves every group.
  for g in q_groups:
    for r in range(num_blocks):
      lst_ord_ref[g, depth + r] = cand_ord_ref[g, r]
      lst_idx_ref[g, depth + r] = cand_idx_ref[g, r]

  def _merge_level_group(grp, _):
    lvl0 = grp * num_blocks
    # An entry equal to the k-th best may still win on its lower index.
    needed = functools.reduce(
        operator.or_,
        [
            (lst_ord_ref[g, lvl0 + r] >= tau_ref[g])
            & (lst_ord_ref[g, lvl0 + r] > EMPTY_ORD_SENTINEL)
            for g, r in itertools.product(q_groups, range(num_blocks))
        ],
    )
    pl.when(jnp.any(needed))(
        lambda: _merge_level_into_top(lst_ord_ref, lst_idx_ref, lvl0)
    )
    return None

  lax.fori_loop(0, depth // num_blocks + 1, _merge_level_group, None)

  results = []
  for g in q_groups:
    final_o = tuple(top_ord_ref[g, r] for r in range(num_blocks))
    final_i = tuple(top_idx_ref[g, r] for r in range(num_blocks))
    if num_partitions > 1:
      final_o, final_i = reduce_sublane_partitions(
          final_o,
          final_i,
          num_partitions=num_partitions,
      )
    results.append(
        (lane_major_to_block_major(final_o), lane_major_to_block_major(final_i))
    )
  return results


# --------------------------------------------------------------------------- #
# Threshold-select Top-K over VMEM-resident order keys.
# --------------------------------------------------------------------------- #

# Smallest order key of a valid entry (`EMPTY_ORD_SENTINEL` marks empty ones).
MIN_VALID_ORD: int = EMPTY_ORD_SENTINEL + 1
_INT32_MAX: int = 0x7FFFFFFF
# Buckets filled per pass over the keys (`2 * _FILL_BUCKETS + 1` live VREGs).
_FILL_BUCKETS: int = 8


def _row_sum(x: jax.Array) -> jax.Array:
  """Broadcasts each sublane's sum over the 128 lanes back to `(8, 128)`."""
  return jnp.broadcast_to(jnp.sum(x, axis=1, keepdims=True), x.shape)


def _count_lanes(load_tile, n_blocks, tiles_per_block: int, pred) -> jax.Array:
  """Per-lane count of `pred(key, block, tile)` over every key tile."""
  num_acc = min(4, tiles_per_block)
  zero = jnp.zeros((8, 128), jnp.int32)

  def _body(b, accs):
    accs = list(accs)
    for t in range(tiles_per_block):
      hit = pred(load_tile(b, t), b, t)
      accs[t % num_acc] = accs[t % num_acc] + jnp.where(hit, 1, 0)
    return tuple(accs)

  accs = lax.fori_loop(0, n_blocks, _body, (zero,) * num_acc)
  total = accs[0]
  for acc in accs[1:]:
    total = total + acc
  return total


def _row_reduce(x: jax.Array, op) -> jax.Array:
  """Broadcasts each sublane's `op`-reduction over the lanes to `(8, 128)`."""
  return jnp.broadcast_to(op(x, axis=1, keepdims=True), x.shape)


def _key_stats(load_tile, n_blocks, tiles_per_block: int):
  """Per-lane valid count, max key, and min valid key over every key tile."""
  lo = jnp.int32(MIN_VALID_ORD)
  init = (
      jnp.zeros((8, 128), jnp.int32),
      jnp.full((8, 128), EMPTY_ORD_SENTINEL, jnp.int32),
      jnp.full((8, 128), _INT32_MAX, jnp.int32),
  )

  def _body(b, carry):
    cnt, mx, mn = carry
    for t in range(tiles_per_block):
      x = load_tile(b, t)
      valid = x >= lo
      cnt = cnt + jnp.where(valid, 1, 0)
      mx = jnp.maximum(mx, x)
      mn = jnp.minimum(mn, jnp.where(valid, x, _INT32_MAX))
    return cnt, mx, mn

  return lax.fori_loop(0, n_blocks, _body, init)


def _subsample_prebracket(
    load_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    lo_t: jax.Array,
    hi_t: jax.Array,
    row_valid: jax.Array,
    cnt_lo: jax.Array,
    lane_lo: jax.Array,
    *,
    k: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Tightens `[lo_t, hi_t]` in one 3-probe pass using an 8-tile sample."""
  sign = jnp.int32(EMPTY_ORD_SENTINEL)
  # Sample 8 evenly spaced tiles (1024 entries per row) and sort descending.
  n_s = 8
  sample_o = []
  for s in range(n_s):
    b_s = (s * n_blocks) // n_s
    t_s = (s * (tiles_per_block // n_s)) % tiles_per_block
    sample_o.append(load_tile(b_s, t_s))
  zero_i = jnp.zeros((8, 128), dtype=jnp.int32)
  sample_i = tuple(zero_i + s for s in range(n_s))
  sorted_o, _ = bitonic_sort_blocks(tuple(sample_o), sample_i, descending=True)

  # Estimate the sample rank corresponding to k valid entries per row.
  lo_ord = jnp.int32(MIN_VALID_ORD)
  s_valid_lane = jnp.zeros((8, 128), dtype=jnp.int32)
  for s in range(n_s):
    s_valid_lane = s_valid_lane + jnp.where(sample_o[s] >= lo_ord, 1, 0)
  s_valid = _row_sum(s_valid_lane)
  total_cap = n_s * 128
  k_s = jnp.clip(
      (jnp.int32(k) * s_valid) // jnp.maximum(row_valid, 1),
      0,
      total_cap - 1,
  )

  def _pick_rank(rank: jax.Array) -> jax.Array:
    # `sorted_o` is in lane-major (`lane * n_s + r`) order.
    blk_idx = rank & (n_s - 1)
    lane_idx = rank >> 3
    picked = sorted_o[0]
    for s in range(1, n_s):
      picked = jnp.where(blk_idx == s, sorted_o[s], picked)
    return _gather_lanes(picked, lane_idx)

  r_lo = jnp.minimum(total_cap - 1, jnp.maximum(16, (k_s * 3) // 2 + 8))
  r_mid = jnp.clip(k_s, 0, total_cap - 1)
  r_hi = jnp.maximum(0, (k_s * 2) // 3 - 4)

  g_lo = jnp.clip(_pick_rank(r_lo), lo_t, hi_t)
  g_mid = jnp.clip(_pick_rank(r_mid), lo_t, hi_t)
  g_hi = jnp.clip(_pick_rank(r_hi), lo_t, hi_t)

  # Count all 3 probes in a single pass over the resident key tiles.
  num_acc = min(2, tiles_per_block)

  def _probe_body(b, accs):
    a1, a2, a3 = list(accs[0]), list(accs[1]), list(accs[2])
    for t in range(tiles_per_block):
      x = load_tile(b, t)
      slot = t % num_acc
      a1[slot] = a1[slot] + jnp.where(x >= g_lo, 1, 0)
      a2[slot] = a2[slot] + jnp.where(x >= g_mid, 1, 0)
      a3[slot] = a3[slot] + jnp.where(x >= g_hi, 1, 0)
    return tuple(a1), tuple(a2), tuple(a3)

  zero = (jnp.zeros((8, 128), jnp.int32),) * num_acc
  a1, a2, a3 = lax.fori_loop(0, n_blocks, _probe_body, (zero, zero, zero))
  l1, l2, l3 = a1[0], a2[0], a3[0]
  for i in range(1, num_acc):
    l1, l2, l3 = l1 + a1[i], l2 + a2[i], l3 + a3[i]
  r1, r2, r3 = _row_sum(l1), _row_sum(l2), _row_sum(l3)

  cur_lo, cur_hi = lo_t, hi_t
  for g_val, r_cnt, l_cnt in ((g_lo, r1, l1), (g_mid, r2, l2), (g_hi, r3, l3)):
    valid_lo = (r_cnt >= k) & (g_val > cur_lo) & (g_val <= cur_hi)
    cur_lo = jnp.where(valid_lo, g_val, cur_lo)
    cnt_lo = jnp.where(valid_lo, r_cnt, cnt_lo)
    lane_lo = jnp.where(valid_lo, l_cnt, lane_lo)
    valid_hi = (r_cnt < k) & (g_val > cur_lo) & (g_val <= cur_hi)
    g_minus_1 = lax.bitwise_xor(lax.bitwise_xor(g_val, sign) - 1, sign)
    cur_hi = jnp.where(valid_hi, g_minus_1, cur_hi)

  return cur_lo, cur_hi, cnt_lo, lane_lo


def select_threshold(
    load_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    *,
    k: int,
    slack: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Finds a per-row key threshold that keeps every Top-K candidate.

  Keeps a per-row bracket `[lo, hi]` of order keys with
  `count(key >= lo) >= min(k, num_valid)` and `count(key > hi) < k`, starting
  from the row's smallest valid and largest key, and bisects it with one count
  pass per step. It stops once every row has at most `k + slack` candidates
  `>= lo` or an empty bracket, in which case `lo` is the exact `k`-th largest
  key of the row.

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys; empty entries hold
      `EMPTY_ORD_SENTINEL`.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    k: Number of entries to keep per row.
    slack: Extra candidates per row tolerated before stopping early.

  Returns:
    `(t, row_count, lane_count)`: the `(8, 128)` row-broadcast threshold
    (always `>= MIN_VALID_ORD`), the row count of keys `>= t`, and the
    per-lane count of keys `>= t`.
  """
  sign = jnp.int32(EMPTY_ORD_SENTINEL)
  lane_valid, lane_max, lane_min = _key_stats(
      load_tile, n_blocks, tiles_per_block
  )
  row_valid = _row_sum(lane_valid)
  # Brackets live in the biased (unsigned order) domain: `u = key ^ sign`.
  lo_u = lax.bitwise_xor(
      jnp.maximum(_row_reduce(lane_min, jnp.min), MIN_VALID_ORD), sign
  )
  hi_u = lax.bitwise_xor(_row_reduce(lane_max, jnp.max), sign)

  def _converged(lo_u, hi_u, cnt_lo):
    return (cnt_lo <= k + slack) | (lo_u == hi_u)

  def _cond(state):
    return jnp.logical_not(state[0])

  def _body(state):
    _, lo_u, hi_u, cnt_lo, lane_lo = state
    # `width = hi - lo` as an unsigned value; the probe `lo + off` with
    # `off` in `[1, width]` always shrinks the bracket.
    width = hi_u - lo_u
    off = lax.shift_right_logical(width, 1) + lax.bitwise_and(width, 1)
    active = jnp.logical_not(_converged(lo_u, hi_u, cnt_lo))
    probe_u = jnp.where(active, lo_u + off, lo_u)
    probe = lax.bitwise_xor(probe_u, sign)
    lane = _count_lanes(
        load_tile, n_blocks, tiles_per_block, lambda x, b, tt: x >= probe
    )
    row = _row_sum(lane)
    keep = active & (row >= k)
    drop = active & (row < k)
    lo_u = jnp.where(keep, probe_u, lo_u)
    cnt_lo = jnp.where(keep, row, cnt_lo)
    lane_lo = jnp.where(keep, lane, lane_lo)
    hi_u = jnp.where(drop, probe_u - 1, hi_u)
    done = jnp.all(_converged(lo_u, hi_u, cnt_lo))
    return done, lo_u, hi_u, cnt_lo, lane_lo

  done = jnp.all(_converged(lo_u, hi_u, row_valid))
  cnt_lo, lane_lo = row_valid, lane_valid
  if tiles_per_block >= 8:

    def _pre(state):
      l_u, h_u, c_l, ln_l = state
      lo_t = lax.bitwise_xor(l_u, sign)
      hi_t = lax.bitwise_xor(h_u, sign)
      lo_t, hi_t, c_l, ln_l = _subsample_prebracket(
          load_tile,
          n_blocks,
          tiles_per_block,
          lo_t,
          hi_t,
          row_valid,
          c_l,
          ln_l,
          k=k,
      )
      return (
          lax.bitwise_xor(lo_t, sign),
          lax.bitwise_xor(hi_t, sign),
          c_l,
          ln_l,
      )

    lo_u, hi_u, cnt_lo, lane_lo = lax.cond(
        jnp.logical_not(done),
        _pre,
        lambda s: s,
        (lo_u, hi_u, cnt_lo, lane_lo),
    )
    done = jnp.all(_converged(lo_u, hi_u, cnt_lo))

  _, lo_u, _, row_cnt, lane_cnt = lax.while_loop(
      _cond, _body, (done, lo_u, hi_u, cnt_lo, lane_lo)
  )
  t = lax.bitwise_xor(lo_u, sign)
  return t, row_cnt, lane_cnt


def select_tie_bound(
    load_tile,
    idx_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    t: jax.Array,
    *,
    k: int,
    idx_bits: int,
) -> jax.Array:
  """Per-row index bound `j` so `key > t | (key == t & idx < j)` keeps k.

  Requires `t` to be the exact `k`-th largest key of each row. Ties at `t` are
  admitted by ascending index, matching `jax.lax.top_k`.

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys.
    idx_tile: `(block, tile) -> (8, 128)` int32 KV indices of the keys.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    t: Row-broadcast exact `k`-th largest keys.
    k: Number of entries to keep per row.
    idx_bits: Bits needed to represent every valid index.

  Returns:
    The `(8, 128)` row-broadcast exclusive index bound.
  """
  num_gt = _row_sum(
      _count_lanes(load_tile, n_blocks, tiles_per_block, lambda x, b, tt: x > t)
  )

  def _body(i, q):
    bit = jnp.int32(idx_bits - 1) - i
    cand = lax.bitwise_or(q, lax.shift_left(jnp.int32(1), bit))
    num_eq = _row_sum(
        _count_lanes(
            load_tile,
            n_blocks,
            tiles_per_block,
            lambda x, b, tt: (x == t) & (idx_tile(b, tt) < cand),
        )
    )
    return jnp.where(num_gt + num_eq < k, cand, q)

  q = lax.fori_loop(0, idx_bits, _body, jnp.zeros((8, 128), jnp.int32))
  return q + 1


def _fill_buckets(
    load_tile,
    idx_tile,
    n_blocks,
    tiles_per_block: int,
    select,
    base_rank,
    num_buckets: int,
    block_ctx=None,
) -> tuple[list[jax.Array], list[jax.Array], jax.Array]:
  """Gathers the selected keys whose per-lane rank is in a bucket window.

  Each lane keeps a shift register of `num_buckets` slots and pushes its
  selected keys (in scan order) whose rank is in
  `[base_rank, base_rank + num_buckets)`, so the buckets end up holding exactly
  that rank window (in no particular order).

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys.
    idx_tile: `(block, tile) -> (8, 128)` int32 KV indices of the keys.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    select: `(keys, idx, ctx, tile) -> bool` mask of the candidates, where
      `ctx` is `block_ctx(block)` and `tile` the static tile number.
    base_rank: Per-lane rank of the first bucket (static or dynamic).
    num_buckets: Number of `(8, 128)` buckets to fill.
    block_ctx: Optional `block -> ctx` evaluated once per block.

  Returns:
    `(ords, idxs, count)`: bucket lists (unfilled slots are empty with index
    `-1`) and the per-lane count of selected keys.
  """
  empty_o = jnp.full((8, 128), EMPTY_ORD_SENTINEL, dtype=jnp.int32)
  empty_i = jnp.full((8, 128), -1, dtype=jnp.int32)
  static_base = isinstance(base_rank, int)

  def _body(b, carry):
    cnt, ords, idxs = carry[0], list(carry[1]), list(carry[2])
    ctx = None if block_ctx is None else block_ctx(b)
    for t in range(tiles_per_block):
      x = load_tile(b, t)
      idx = idx_tile(b, t)
      sel = select(x, idx, ctx, t)
      if static_base and base_rank == 0:
        push = sel & (cnt < num_buckets)
      else:
        rel = cnt - base_rank
        push = sel & (rel >= 0) & (rel < num_buckets)
      for r in range(num_buckets - 1, 0, -1):
        ords[r] = jnp.where(push, ords[r - 1], ords[r])
        idxs[r] = jnp.where(push, idxs[r - 1], idxs[r])
      ords[0] = jnp.where(push, x, ords[0])
      idxs[0] = jnp.where(push, idx, idxs[0])
      cnt = cnt + jnp.where(sel, 1, 0)
    return cnt, tuple(ords), tuple(idxs)

  init = (
      jnp.zeros((8, 128), jnp.int32),
      (empty_o,) * num_buckets,
      (empty_i,) * num_buckets,
  )
  cnt, ords, idxs = lax.fori_loop(0, n_blocks, _body, init)
  return list(ords), list(idxs), cnt


def _top_of_chunks(ords0, idxs0, ext_o, ext_i, num_blocks: int):
  """Sorted descending top `128 * num_blocks` of two unsorted chunks."""
  if num_blocks <= 4 and len(ext_o) == num_blocks:
    return bitonic_topk_2r_to_r(
        tuple(ords0),
        tuple(idxs0),
        tuple(ext_o),
        tuple(ext_i),
        descending=True,
    )
  top_o, top_i = bitonic_sort_blocks(
      tuple(ords0), tuple(idxs0), descending=True
  )
  cand_o, cand_i = sort_blocks_padded(ext_o, ext_i, num_blocks)
  return bitonic_topk_merge_blocks(
      top_o, top_i, cand_o, cand_i, descending=True
  )


def _gather_into_top(
    load_tile,
    idx_tile,
    n_blocks,
    tiles_per_block: int,
    select,
    lane_cnt: jax.Array,
    top_ord_ref: Any,
    top_idx_ref: Any,
    *,
    q_group: jax.Array | int,
    num_blocks: int,
    block_ctx=None,
    extra_chunk=None,
) -> None:
  """Writes the sorted top `128 * num_blocks` selected keys to the top refs.

  Gathers + sorts the first round of `num_blocks` candidates per lane, then
  merges any remaining rounds one at a time in a bounded loop.

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys.
    idx_tile: `(block, tile) -> (8, 128)` int32 KV indices of the keys.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    select: Candidate mask, see `_fill_buckets`.
    lane_cnt: Per-lane number of candidates.
    top_ord_ref: VMEM ref receiving the descending Top-K order keys.
    top_idx_ref: VMEM ref receiving the indices matching `top_ord_ref`.
    q_group: Query group (first index) of the refs to write.
    num_blocks: Number of `(8, 128)` blocks in the Top-K state.
    block_ctx: Optional per-block context, see `_fill_buckets`.
    extra_chunk: Optional unsorted `(ords, idxs)` chunk of at most `num_blocks`
      blocks to merge in as well.
  """

  def _fill_ranks(base_rank, count: int):
    ords, idxs = [], []
    for s in range(0, count, _FILL_BUCKETS):
      o, i, _ = _fill_buckets(
          load_tile,
          idx_tile,
          n_blocks,
          tiles_per_block,
          select,
          base_rank + s,
          min(_FILL_BUCKETS, count - s),
          block_ctx,
      )
      ords += o
      idxs += i
    return ords, idxs

  ords0, idxs0 = _fill_ranks(0, num_blocks)
  if extra_chunk is not None:
    top_o, top_i = _top_of_chunks(
        ords0, idxs0, extra_chunk[0], extra_chunk[1], num_blocks
    )
  else:
    top_o, top_i = bitonic_sort_blocks(
        tuple(ords0), tuple(idxs0), descending=True
    )
  _write_top(top_ord_ref, top_idx_ref, q_group, top_o, top_i)

  max_cnt = jnp.max(lane_cnt)

  def _extra_round(rnd, _):
    if num_blocks > _FILL_BUCKETS:

      def _small_rem():
        ords, idxs = _fill_ranks(rnd * num_blocks, _FILL_BUCKETS)
        _merge_into_top(
            top_ord_ref, top_idx_ref, q_group, num_blocks, ords, idxs
        )

      def _full_rem():
        ords, idxs = _fill_ranks(rnd * num_blocks, num_blocks)
        _merge_into_top(
            top_ord_ref, top_idx_ref, q_group, num_blocks, ords, idxs
        )

      lax.cond(
          max_cnt - rnd * num_blocks <= _FILL_BUCKETS, _small_rem, _full_rem
      )
    else:
      ords, idxs = _fill_ranks(rnd * num_blocks, num_blocks)
      _merge_into_top(top_ord_ref, top_idx_ref, q_group, num_blocks, ords, idxs)
    return None

  num_rounds = (max_cnt + (num_blocks - 1)) // num_blocks
  lax.fori_loop(1, num_rounds, _extra_round, None)


def _empty_ord_block() -> jax.Array:
  return jnp.full((8, 128), EMPTY_ORD_SENTINEL, dtype=jnp.int32)


def _empty_idx_block() -> jax.Array:
  return jnp.full((8, 128), -1, dtype=jnp.int32)


def _write_top(top_ord_ref, top_idx_ref, q_group, top_o, top_i) -> None:
  for r, (o, i) in enumerate(zip(top_o, top_i, strict=True)):
    top_ord_ref[q_group, r] = o
    top_idx_ref[q_group, r] = i


def sort_blocks_padded(
    ords: Sequence[jax.Array],
    idxs: Sequence[jax.Array],
    num_blocks: int,
    *,
    descending: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Sorts `1 <= m <= num_blocks` blocks and pads to `num_blocks` blocks.

  Args:
    ords: `m` `(8, 128)` `int32` order-key blocks (`1 <= m <= num_blocks`).
    idxs: Indices matching `ords`.
    num_blocks: Target power-of-two block count.
    descending: Sort direction of the returned `num_blocks` blocks.

  Returns:
    `(sorted_ord, sorted_idx)` of `num_blocks` blocks in lane-major order,
    padded with empty sentinels.
  """
  m = len(ords)
  if m == num_blocks:
    return bitonic_sort_blocks(tuple(ords), tuple(idxs), descending=descending)
  if m < num_blocks and num_blocks % m == 0:
    ratio = num_blocks // m
    c_o, c_i = bitonic_sort_blocks(
        tuple(ords), tuple(idxs), descending=descending
    )
    lanes = _lanes_2d()
    span = 128 // ratio
    if descending:
      in_range = lanes < span
      base_src = lax.bitwise_and(lanes * jnp.int32(ratio), jnp.int32(127))
    else:
      base_lane = 128 - span
      in_range = lanes >= base_lane
      base_src = lax.bitwise_and(
          (lanes - jnp.int32(base_lane)) * jnp.int32(ratio), jnp.int32(127)
      )
    empty_o = _empty_ord_block()
    empty_i = _empty_idx_block()
    cand_o = []
    cand_i = []
    for b in range(ratio):
      src = lax.bitwise_or(base_src, jnp.int32(b))
      for r in range(m):
        cand_o.append(jnp.where(in_range, _gather_lanes(c_o[r], src), empty_o))
        cand_i.append(jnp.where(in_range, _gather_lanes(c_i[r], src), empty_i))
    return tuple(cand_o), tuple(cand_i)
  pad = num_blocks - m
  return bitonic_sort_blocks(
      tuple(ords) + (_empty_ord_block(),) * pad,
      tuple(idxs) + (_empty_idx_block(),) * pad,
      descending=descending,
  )


def _merge_into_top(
    top_ord_ref, top_idx_ref, q_group, num_blocks: int, ords, idxs
) -> None:
  """Merges up to `num_blocks` unsorted candidate blocks into the top refs."""
  cand_o, cand_i = sort_blocks_padded(ords, idxs, num_blocks)
  cur_o = tuple(top_ord_ref[q_group, r] for r in range(num_blocks))
  cur_i = tuple(top_idx_ref[q_group, r] for r in range(num_blocks))
  _write_top(
      top_ord_ref,
      top_idx_ref,
      q_group,
      *bitonic_topk_merge_blocks(cur_o, cur_i, cand_o, cand_i),
  )


def select_topk_vmem(
    load_tile,
    idx_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    top_ord_ref: Any,
    top_idx_ref: Any,
    *,
    q_group: jax.Array | int,
    k: int,
    num_blocks: int,
    idx_bits: int,
) -> None:
  """Exact per-row Top-K of VMEM-resident keys via threshold selection.

  1. `select_threshold` finds a per-row key threshold `t` keeping at least
     `k` (or every valid) candidates using only compare + count passes.
  2. If a row still has many more than `k` candidates (heavy ties at the
     exact `k`-th key), `select_tie_bound` admits the ties by ascending index
     so exactly `k` candidates remain.
  3. The candidates are gathered `num_blocks` per lane at a time and merged
     into the descending Top-K with bitonic sorts and merges, keeping
     `jax.lax.top_k`'s `(score, -index)` order.

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys.
    idx_tile: `(block, tile) -> (8, 128)` int32 KV indices of the keys.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    top_ord_ref: VMEM ref receiving the descending Top-K order keys.
    top_idx_ref: VMEM ref receiving the indices matching `top_ord_ref`.
    q_group: Query group (first index) of the refs to write.
    k: Number of top entries to keep.
    num_blocks: Number of `(8, 128)` blocks in the Top-K state.
    idx_bits: Bits needed to represent every valid index.
  """
  k_cap = 128 * num_blocks
  t, row_cnt, lane_cnt = select_threshold(
      load_tile, n_blocks, tiles_per_block, k=k, slack=max(64, k_cap // 8)
  )
  heavy_ties = jnp.any(row_cnt > 2 * k_cap)

  def _tie_mode():
    j = select_tie_bound(
        load_tile, idx_tile, n_blocks, tiles_per_block, t, k=k,
        idx_bits=idx_bits,
    )
    j = jnp.where(row_cnt > 2 * k_cap, j, jnp.int32(_INT32_MAX))
    lanes = _count_lanes(
        load_tile,
        n_blocks,
        tiles_per_block,
        lambda x, b, tt: (x > t) | ((x == t) & (idx_tile(b, tt) < j)),
    )
    return j, lanes

  def _plain_mode():
    return jnp.full((8, 128), _INT32_MAX, jnp.int32), lane_cnt

  bound, lane_cnt = lax.cond(heavy_ties, _tie_mode, _plain_mode)
  _gather_into_top(
      load_tile,
      idx_tile,
      n_blocks,
      tiles_per_block,
      lambda x, idx, ctx, tt: (x > t) | ((x == t) & (idx < bound)),
      lane_cnt,
      top_ord_ref,
      top_idx_ref,
      q_group=q_group,
      num_blocks=num_blocks,
  )


def summarize_key_block(
    load_tile: Callable[[int], jax.Array],
    tiles_per_block: int,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(best_key, first_tile_idx)` across the tiles of one key block.

  Args:
    load_tile: `tile -> (8, 128)` `int32` order keys for `tile` in
      `[0, tiles_per_block)`.
    tiles_per_block: Static number of `(8, 128)` tiles in the block.

  Returns:
    `(best_key, first_tile_idx)`, each `(8, 128)` `int32`.
  """
  best = load_tile(0)
  arg = jnp.zeros((8, 128), jnp.int32)
  for t in range(1, tiles_per_block):
    x = load_tile(t)
    better = x > best
    best = jnp.where(better, x, best)
    arg = jnp.where(better, t, arg)
  return best, arg


def select_topk_two_level(
    load_tile,
    idx_tile,
    load_cell_max,
    load_cell_arg,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    top_ord_ref: Any,
    top_idx_ref: Any,
    *,
    q_group: jax.Array | int,
    k: int,
    num_blocks: int,
    idx_bits: int,
) -> None:
  """Exact per-row Top-K using per-block lane maxima ("cells") as level 1.

  Each cell is the max key of one `(row, lane, block)` (see
  `summarize_key_block`). The threshold search and most of the candidate
  gathering run on the cells, which are `tiles_per_block` times fewer than the
  keys. Thresholding the cells is a valid lower bound for the keys
  (`count(key >= t) >= count(cell >= t)`), and every candidate key is either a
  cell or a "residual" key that is not its cell's max. A single pass over the
  keys gathers the (few) residual candidates. Heavy ties fall back to
  `select_topk_vmem` on the keys.

  Args:
    load_tile: `(block, tile) -> (8, 128)` int32 order keys.
    idx_tile: `(block, tile) -> (8, 128)` int32 KV indices of the keys; must be
      `idx_tile(b, 0) + 128 * tile`.
    load_cell_max: `block -> (8, 128)` max key of each lane in the block.
    load_cell_arg: `block -> (8, 128)` tile of the first max key in the block.
    n_blocks: Number of key blocks to scan (may be dynamic).
    tiles_per_block: Static number of `(8, 128)` tiles per block.
    top_ord_ref: VMEM ref receiving the descending Top-K order keys.
    top_idx_ref: VMEM ref receiving the indices matching `top_ord_ref`.
    q_group: Query group (first index) of the refs to write.
    k: Number of top entries to keep.
    num_blocks: Number of `(8, 128)` blocks in the Top-K state.
    idx_bits: Bits needed to represent every valid index.
  """
  k_cap = 128 * num_blocks
  # Cells are cheap to scan, so search them to a tight slack: fewer candidates
  # means fewer gather rounds and sorts.
  t, row_cnt, lane_cnt = select_threshold(
      lambda b, _: load_cell_max(b),
      n_blocks,
      1,
      k=k,
      slack=max(64, k_cap // (4 if num_blocks <= 8 else 32)),
  )
  heavy_ties = jnp.any(row_cnt > 2 * k_cap)
  thr = jnp.where(row_cnt < k, jnp.int32(MIN_VALID_ORD), t)
  res_buckets = min(num_blocks, 4)
  max_inline_residuals = 4 * res_buckets

  def _residual(x, idx, arg, tt):
    del idx
    return (x >= thr) & (arg != tt)

  def _fill_residuals(base_rank):
    return _fill_buckets(
        load_tile,
        idx_tile,
        n_blocks,
        tiles_per_block,
        _residual,
        base_rank,
        res_buckets,
        load_cell_arg,
    )

  def _skip_residuals():
    # Ignored because `heavy_ties` already selects `_exact_on_keys`.
    return (
        jnp.int32(0),
        [_empty_ord_block()] * res_buckets,
        [_empty_idx_block()] * res_buckets,
    )

  def _scan_residuals():
    res_o, res_i, res_cnt = _fill_residuals(0)
    return jnp.max(res_cnt), res_o, res_i

  max_res, res_o, res_i = lax.cond(heavy_ties, _skip_residuals, _scan_residuals)
  use_fallback = heavy_ties | (max_res > max_inline_residuals)

  @pl.when(use_fallback)
  def _exact_on_keys():
    select_topk_vmem(
        load_tile,
        idx_tile,
        n_blocks,
        tiles_per_block,
        top_ord_ref,
        top_idx_ref,
        q_group=q_group,
        k=k,
        num_blocks=num_blocks,
        idx_bits=idx_bits,
    )

  @pl.when(jnp.logical_not(use_fallback))
  def _cells_and_residuals():
    _gather_into_top(
        lambda b, _: load_cell_max(b),
        lambda b, _: idx_tile(b, 0) + load_cell_arg(b) * 128,
        n_blocks,
        1,
        lambda x, idx, ctx, tt: x >= thr,
        lane_cnt,
        top_ord_ref,
        top_idx_ref,
        q_group=q_group,
        num_blocks=num_blocks,
        extra_chunk=(res_o, res_i),
    )

    def _extra(rnd, _):
      ords, idxs, _ = _fill_residuals(rnd * res_buckets)
      _merge_into_top(top_ord_ref, top_idx_ref, q_group, num_blocks, ords, idxs)
      return None

    lax.fori_loop(1, (max_res + (res_buckets - 1)) // res_buckets, _extra, None)


# --------------------------------------------------------------------------- #
# Unsorted exact Top-K of VMEM-resident keys (bitmap selection, no sorting).
# --------------------------------------------------------------------------- #

# Probes per bracket-narrowing pass over the keys (`2**m - 1`).
_UNSORTED_PROBES: int = 3
# Per-lane slots holding the keys inside the final bracket. A row stops
# narrowing once no lane has more in-bracket keys than this.
_UNSORTED_BUCKETS: int = 8
# Emission keeps the selection bitmap in registers up to this many vregs.
_EMIT_REGISTER_VREGS: int = 16
# Most emission rounds staged in `emit_ref` at a time.
_EMIT_CHUNK_ROUNDS: int = 32
# The probes are placed by the lane-wise maxima of every `_SAMPLE_STRIDE`-th
# key tile, sorted along the lanes. First-pass probes sit at the sample ranks
# `E +- c * sqrt(E)`, `E` being the expected sample rank of the `k`-th key,
# for these `c` (descending, so the probes ascend).
_SAMPLE_STRIDE: int = 16
_FIRST_PASS_SDS: tuple[float, ...] = (3.0, 1.5, 0.0, -1.5, -3.0)


def _unsorted_bits_per_word(tiles_per_block: int) -> int:
  """Key tiles per bitmap word of `select_topk_unsorted` (a power of 2)."""
  return math.gcd(tiles_per_block, 32)


def unsorted_bitmap_words(tiles_per_block: int, max_blocks: int) -> int:
  """Bitmap words (per row block) used by `select_topk_unsorted`."""
  return max_blocks * (
      tiles_per_block // _unsorted_bits_per_word(tiles_per_block)
  )


def unsorted_emit_rounds(tiles_per_block: int, max_blocks: int, k: int) -> int:
  """Emission rounds staged at a time (`emit_ref` rows)."""
  return min(k, tiles_per_block * max_blocks, _EMIT_CHUNK_ROUNDS)


def _as_u(x: jax.Array) -> jax.Array:
  """Signed order key -> biased (unsigned order) key, both held as `int32`."""
  return lax.bitwise_xor(x, jnp.int32(EMPTY_ORD_SENTINEL))


_as_signed = _as_u  # The bias is its own inverse.


# Probes per round of the exact search within the in-bracket slots.
_SLOT_PROBES: int = 7


def _bracket_probes(
    lo_u: jax.Array, hi_u: jax.Array, num_probes: int
) -> list[jax.Array]:
  """`num_probes` non-decreasing biased keys in `(lo_u, hi_u]` if non-empty.

  Evenly spaced; once the bracket is narrower than `num_probes + 1` they are
  `lo_u + 1, lo_u + 2, ...` capped at `hi_u`, which finishes it.

  Args:
    lo_u: Biased lower bound.
    hi_u: Biased upper bound (`>= lo_u` as unsigned).
    num_probes: `2**m - 1` probes.

  Returns:
    The probes, as biased keys.
  """
  m = (num_probes + 1).bit_length() - 1
  step = jnp.maximum(lax.shift_right_logical(hi_u - lo_u, m), 1)
  probes = []
  for i in range(1, num_probes + 1):
    p = lo_u + step * jnp.int32(i)
    # Unsigned `min(p, hi_u)`; with `step == 1`, `lo_u + i` may pass `hi_u`
    # (or wrap around), so it is capped.
    over = (_as_signed(p) > _as_signed(hi_u)) | (
        _as_signed(p) <= _as_signed(lo_u)
    )
    probes.append(jnp.where(over, hi_u, p))
  return probes


# Loops over at most this many bitmap words (or slots) are unrolled.
_MAX_UNROLLED_WORDS: int = 16


def _short_loop(n: int, body, carry):
  """`lax.fori_loop(0, n, body, carry)`, unrolled for small static `n`."""
  if n <= _MAX_UNROLLED_WORDS:
    for i in range(n):
      carry = body(i, carry)
    return carry
  return lax.fori_loop(0, n, body, carry)


def _first_nonzero_word(
    load_word, num_words: int, shape: tuple[int, ...]
) -> tuple[jax.Array, jax.Array]:
  """Per element, the lowest `w` with `load_word(w) != 0` and that word.

  Args:
    load_word: `w -> shape` int32 bitmap word (`w` may be traced).
    num_words: Static number of words.
    shape: Shape of each word.

  Returns:
    `(first, word)`: `first` is `num_words` (and `word` is 0) where every
    word is 0.
  """

  def _body(w, carry):
    first, word = carry
    v = load_word(w)
    hit = (first == num_words) & (v != 0)
    return jnp.where(hit, w, first), jnp.where(hit, v, word)

  return _short_loop(
      num_words,
      _body,
      (jnp.full(shape, num_words, jnp.int32), jnp.zeros(shape, jnp.int32)),
  )


def _gather_lanes_rows(x: jax.Array, idx: jax.Array) -> jax.Array:
  """`_gather_lanes` of `(8 * n, 128)` arrays, one `(8, 128)` slab at a time."""
  if x.shape[0] == 8:
    return _gather_lanes(x, idx)
  return jnp.concatenate(
      [
          _gather_lanes(x[r : r + 8], idx[r : r + 8])
          for r in range(0, x.shape[0], 8)
      ],
      axis=0,
  )


def _lowest_bit_index(lowbit: jax.Array) -> jax.Array:
  """Index of the single set bit of each nonzero `lowbit` (any of 32 bits)."""
  bits = lax.bitcast_convert_type(lowbit.astype(jnp.float32), jnp.int32)
  return lax.bitwise_and(lax.shift_right_logical(bits, 23), 0xFF) - 127


def _lane_exclusive_prefix(x: jax.Array) -> jax.Array:
  """Exclusive prefix sum of each row along the lanes."""
  lanes = lax.broadcasted_iota(jnp.int32, x.shape, 1)
  s = x
  d = 1
  while d < 128:
    s = s + jnp.where(lanes >= d, pltpu.roll(s, d, 1), 0)
    d *= 2
  return s - x


def _sort_lanes_descending(x: jax.Array) -> jax.Array:
  """Sorts each row along the lanes, largest first (bitonic)."""
  lanes = lax.broadcasted_iota(jnp.int32, x.shape, 1)
  size = 2
  while size <= 128:
    d = size // 2
    while d:
      partner = _gather_lanes_rows(x, lax.bitwise_xor(lanes, d))
      lower = lax.bitwise_and(lanes, d) == 0
      desc = lax.bitwise_and(lanes, size) == 0
      x = jnp.where(
          lower == desc, jnp.maximum(x, partner), jnp.minimum(x, partner)
      )
      d //= 2
    size *= 2
  return x


class _UnsortedBracket(NamedTuple):
  """Per-row bracket of the `k`-th key left by `_unsorted_narrow_bracket`.

  Every field is `(rows, 128)` and constant along the lanes. Unless
  `take_all`, `count(key >= lo) >= k > count(key > hi)`.
  """

  # Signed order keys bounding the `k`-th key.
  lo: jax.Array
  hi: jax.Array
  # `count(key >= lo)` and `count(key > hi)`.
  cnt_lo: jax.Array
  cnt_gt: jax.Array
  # Rows with at most `k` valid keys, all of which are selected.
  take_all: jax.Array
  # Rows whose bracket is the single `k`-th key (`lo == hi`).
  exact: jax.Array


def _unsorted_narrow_bracket(
    load_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    num_words: int,
    shape: tuple[int, ...],
    *,
    k: int,
) -> _UnsortedBracket:
  """Step 1 of `select_topk_unsorted`: narrows each row's `k`-th key bracket.

  Counting passes over the keys, with probes placed by a sorted sample of the
  keys, until the bracket is a single key or no lane holds more than
  `_UNSORTED_BUCKETS` keys inside it.

  Args:
    load_tile: `(block, tile) -> (rows, 128)` int32 order keys.
    n_blocks: Number of key blocks to scan (may be dynamic); `>= 1`.
    tiles_per_block: Static number of key tiles per block.
    num_words: Bitmap words per row block (bounds the per-lane key counts).
    shape: `(rows, 128)`.
    k: Number of entries to keep per row.

  Returns:
    The narrowed bracket.
  """
  bpw = _unsorted_bits_per_word(tiles_per_block)
  nb_d = _UNSORTED_BUCKETS
  # Brackets are held as signed order keys; probes are always valid keys.
  zero = jnp.zeros(shape, jnp.int32)
  total_tiles = n_blocks * tiles_per_block
  n_t = jnp.maximum(total_tiles // _SAMPLE_STRIDE, 1)

  def _sample_max(i, col):
    g = i * _SAMPLE_STRIDE
    tile = load_tile(g // tiles_per_block, g % tiles_per_block)
    return jnp.maximum(col, tile)

  column = _sort_lanes_descending(
      lax.fori_loop(
          0, n_t, _sample_max, jnp.full(shape, EMPTY_ORD_SENTINEL, jnp.int32)
      )
  )

  def _sample_at(rank):
    # Column key of descending rank `rank`, as a valid key.
    picked = _gather_lanes_rows(column, jnp.clip(rank, 0, 127))
    return jnp.maximum(picked, MIN_VALID_ORD)

  # `m` sample keys above a key leave about `128 * (1 - (1 - m / n)**n_t)`
  # column keys above it (`n = 128 * n_t` sample keys).
  n_tf = (zero + n_t).astype(jnp.float32)

  def _column_rank(m):
    frac = jnp.clip(m / (128.0 * n_tf), 0.0, 1.0 - 1e-6)
    return 128.0 * (1.0 - jnp.exp(n_tf * jnp.log(1.0 - frac)))

  # Per-lane counts fit in `field` bits, so up to `per_word` counts of
  # non-decreasing probes share one accumulator: a key adds one to the field
  # of every probe it reaches, chosen with nested selects.
  field = (num_words * bpw).bit_length()
  per_word = max(1, min(3, 31 // field))
  field_mask = (1 << field) - 1

  def _count_pass(probes):
    """Per-lane `count(key >= p)` of non-decreasing (per row) `probes`."""
    packs = [probes[i : i + per_word] for i in range(0, len(probes), per_word)]

    def _body(b, accs):
      accs = list(accs)
      for t in range(tiles_per_block):
        x = load_tile(b, t)
        for j, pack in enumerate(packs):
          v = jnp.where(x >= pack[0], 1, 0)
          for m in range(1, len(pack)):
            weight = sum(1 << (field * i) for i in range(m + 1))
            v = jnp.where(x >= pack[m], weight, v)
          accs[j] = accs[j] + v
      return tuple(accs)

    accs = lax.fori_loop(0, n_blocks, _body, (zero,) * len(packs))
    counts = []
    for acc, pack in zip(accs, packs):
      for m in range(len(pack)):
        lane = lax.shift_right_logical(acc, field * m)
        counts.append(lax.bitwise_and(lane, field_mask))
    return counts

  def _update(state, probes, lane_counts):
    # Keeps `count(key >= lo) >= k > count(key > hi)` for any valid probes.
    lo, hi, cnt_lo, cnt_gt, lane_lo, lane_gt = state
    for p, lc in zip(probes, lane_counts):
      c = _row_sum(lc)
      up = (c >= k) & (p > lo)
      lo = jnp.where(up, p, lo)
      cnt_lo = jnp.where(up, c, cnt_lo)
      lane_lo = jnp.where(up, lc, lane_lo)
      down = (c < k) & (p - 1 < hi)
      hi = jnp.where(down, p - 1, hi)
      cnt_gt = jnp.where(down, c, cnt_gt)
      lane_gt = jnp.where(down, lc, lane_gt)
    return lo, hi, cnt_lo, cnt_gt, lane_lo, lane_gt

  # First pass: the valid count and probes placed by the sample around the
  # expected sample rank of the `k`-th key (plus the key right above the
  # middle one, which settles a `k`-th key with many ties in one pass).
  exp_rank = (
      jnp.float32(k) * n_tf / (zero + jnp.maximum(total_tiles, 1)).astype(
          jnp.float32
      )
  )
  sd = jnp.sqrt(exp_rank)
  first = []
  for c in _FIRST_PASS_SDS:
    rank = jnp.ceil(_column_rank(exp_rank + c * sd)) - 1.0
    first.append(_sample_at(rank.astype(jnp.int32)))
  # The probes ascend; so does the list with the tie probe after `mid`.
  half = len(first) // 2
  mid = first[half]
  tie = jnp.where(mid == _INT32_MAX, mid, mid + 1)
  above_mid = [jnp.maximum(p, tie) for p in first[half + 1 :]]
  first = first[: half + 1] + [tie] + above_mid
  lane_counts = _count_pass([jnp.int32(MIN_VALID_ORD)] + first)
  lane_valid = lane_counts[0]
  row_valid = _row_sum(lane_valid)
  take_all = row_valid <= k
  state = (
      jnp.full(shape, MIN_VALID_ORD, jnp.int32),
      jnp.full(shape, _INT32_MAX, jnp.int32),
      row_valid,
      zero,
      lane_valid,
      zero,
  )
  state = _update(state, first, lane_counts[1:])

  def _converged(state):
    lo, hi, _, _, lane_lo, lane_gt = state
    return (
        take_all
        | (lo == hi)
        | (_row_reduce(lane_lo - lane_gt, jnp.max) <= nb_d)
    )

  def _narrow(carry):
    _, state = carry
    lo, hi = state[0], state[1]
    # Column keys inside `[lo, hi]` hold descending ranks `[above, ge)`.
    above = _row_sum(jnp.where(column > hi, 1, 0))
    ge = _row_sum(jnp.where(column >= lo, 1, 0))
    n_in = ge - above
    num_p = _UNSORTED_PROBES
    # Ascending, like the evenly spaced probes.
    from_sample = [
        _sample_at(above + (n_in * i) // (num_p + 1))
        for i in range(num_p, 0, -1)
    ]
    # Sample probes need one probe above `lo` to make progress; otherwise
    # (or with too few column keys inside) the probes are evenly spaced.
    use_sample = (n_in > num_p) & (from_sample[-1] > lo)
    even = _bracket_probes(_as_u(lo), _as_u(hi), num_p)
    probes = [
        jnp.where(use_sample, ps, jnp.maximum(_as_signed(pe), MIN_VALID_ORD))
        for ps, pe in zip(from_sample, even)
    ]
    state = _update(state, probes, _count_pass(probes))
    return jnp.all(_converged(state)), state

  _, state = lax.while_loop(
      lambda c: jnp.logical_not(c[0]),
      _narrow,
      (jnp.all(_converged(state)), state),
  )
  lo, hi, cnt_lo, cnt_gt, _, _ = state
  return _UnsortedBracket(
      lo=lo,
      hi=hi,
      cnt_lo=cnt_lo,
      cnt_gt=cnt_gt,
      take_all=take_all,
      exact=jnp.logical_not(take_all) & (lo == hi),
  )


def _unsorted_mark_bitmaps(
    load_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    bracket: _UnsortedBracket,
    def_ref: Any,
    inb_ref: Any,
    tie_ref: Any,
) -> tuple[list[jax.Array], jax.Array]:
  """Step 2 of `select_topk_unsorted`: one marking pass over the keys.

  Sets the bits of the keys above the bracket in `def_ref` and of the keys
  inside it in `inb_ref`, clears `tie_ref`, and keeps each lane's first
  `_UNSORTED_BUCKETS` in-bracket keys in slots.

  Args:
    load_tile: `(block, tile) -> (rows, 128)` int32 order keys.
    n_blocks: Number of key blocks to scan (may be dynamic); `>= 1`.
    tiles_per_block: Static number of key tiles per block.
    bracket: The narrowed bracket.
    def_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    inb_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    tie_ref: `[num_words, rows, 128]` int32 VMEM scratch.

  Returns:
    `(slots, slot_cnt)`: the `_UNSORTED_BUCKETS` slots (slot 0 holds the
    newest key) and each lane's number of in-bracket keys.
  """
  bpw = _unsorted_bits_per_word(tiles_per_block)
  words_per_block = tiles_per_block // bpw
  num_words = def_ref.shape[0]
  nb_d = _UNSORTED_BUCKETS
  shape = tuple(def_ref.shape[1:])
  zero = jnp.zeros(shape, jnp.int32)
  # Keys above `gt_thr` are selected; keys in `[lo, gt_thr]` are candidates.
  gt_thr = jnp.where(
      bracket.take_all, jnp.int32(EMPTY_ORD_SENTINEL), bracket.hi
  )
  lo = jnp.where(bracket.take_all, jnp.int32(MIN_VALID_ORD), bracket.lo)
  empty = jnp.full(shape, EMPTY_ORD_SENTINEL, jnp.int32)

  def _mark(b, carry):
    slots, slot_cnt = list(carry[0]), carry[1]
    for wb in range(words_per_block):
      w_def, w_inb = zero, zero
      for j in range(bpw):
        x = load_tile(b, wb * bpw + j)
        bit = jnp.int32(1 << j) if j < 31 else jnp.int32(EMPTY_ORD_SENTINEL)
        gt = x > gt_thr
        inb = (x >= lo) & jnp.logical_not(gt)
        w_def = lax.bitwise_or(w_def, jnp.where(gt, bit, 0))
        w_inb = lax.bitwise_or(w_inb, jnp.where(inb, bit, 0))
        push = inb & (slot_cnt < nb_d)
        for r in range(nb_d - 1, 0, -1):
          slots[r] = jnp.where(push, slots[r - 1], slots[r])
        slots[0] = jnp.where(push, x, slots[0])
        slot_cnt = slot_cnt + jnp.where(inb, 1, 0)
      word = b * words_per_block + wb
      def_ref[word] = w_def
      inb_ref[word] = w_inb
    return tuple(slots), slot_cnt

  # Words past the scanned blocks stay empty.
  def _clear(w, _):
    def_ref[w] = zero
    inb_ref[w] = zero
    tie_ref[w] = zero
    return None

  _short_loop(num_words, _clear, None)
  slots, slot_cnt = lax.fori_loop(
      0, n_blocks, _mark, ((empty,) * nb_d, zero)
  )
  return list(slots), slot_cnt


def _unsorted_resolve_ties(
    tiles_per_block: int,
    bracket: _UnsortedBracket,
    slots: Sequence[jax.Array],
    slot_cnt: jax.Array,
    def_ref: Any,
    inb_ref: Any,
    tie_ref: Any,
    *,
    k: int,
) -> None:
  """Step 3 of `select_topk_unsorted`: completes the selection in `def_ref`.

  Finds the exact `k`-th key `tau` (from the slots, or the bracket if it is a
  single key), splits the in-bracket bits into `> tau` (into `def_ref`) and
  ties (into `tie_ref`), admits the lowest-index ties still needed, and merges
  them into `def_ref`. Works on the bitmaps and slots alone.

  Args:
    tiles_per_block: Static number of key tiles per block.
    bracket: The narrowed bracket.
    slots: The in-bracket key slots from `_unsorted_mark_bitmaps`.
    slot_cnt: Each lane's number of in-bracket keys.
    def_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    inb_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    tie_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    k: Number of entries to keep per row.
  """
  bpw = _unsorted_bits_per_word(tiles_per_block)
  num_words = def_ref.shape[0]
  nb_d = _UNSORTED_BUCKETS
  shape = tuple(def_ref.shape[1:])
  zero = jnp.zeros(shape, jnp.int32)
  empty = jnp.full(shape, EMPTY_ORD_SENTINEL, jnp.int32)
  take_all, exact = bracket.take_all, bracket.exact
  lo_u, hi_u = _as_u(bracket.lo), _as_u(bracket.hi)
  # Rows that rely on the slots (neither take-all nor a single key); by the
  # bracket's stopping rule no lane of theirs has more keys than slots.
  slot_rows = jnp.logical_not(take_all | exact)

  # ---- 3a. Exact k-th key of the slot rows from their slots. ----
  need = k - bracket.cnt_gt

  def _search(lh):
    blo, bhi = lh
    active = blo != bhi
    # Snap the bracket to the smallest and largest slot keys inside it, so
    # that the probes only split the candidates' own range.
    lo_s, hi_s = _as_signed(blo), _as_signed(bhi)
    mn = jnp.full(shape, _INT32_MAX, jnp.int32)
    mx = empty
    for sl in slots:
      inside = (sl >= lo_s) & (sl <= hi_s)
      mn = jnp.minimum(mn, jnp.where(inside, sl, _INT32_MAX))
      mx = jnp.maximum(mx, jnp.where(inside, sl, EMPTY_ORD_SENTINEL))
    blo = jnp.where(active, _as_u(_row_reduce(mn, jnp.min)), blo)
    bhi = jnp.where(active, _as_u(_row_reduce(mx, jnp.max)), bhi)
    probes = _bracket_probes(blo, bhi, _SLOT_PROBES)
    counts = []
    for p in probes:
      acc = zero
      for sl in slots:
        acc = acc + jnp.where(sl >= _as_signed(p), 1, 0)
      counts.append(_row_sum(acc))
    active = blo != bhi
    for p, c in zip(probes, counts):
      blo = jnp.where(active & (c >= need), p, blo)
    for p, c in zip(probes[::-1], counts[::-1]):
      bhi = jnp.where(active & (c < need), p - 1, bhi)
    return blo, bhi

  tau_u, _ = lax.while_loop(
      lambda lh: jnp.any(lh[0] != lh[1]),
      _search,
      (lo_u, jnp.where(slot_rows, hi_u, lo_u)),
  )
  tau = jnp.where(exact, _as_signed(lo_u), _as_signed(tau_u))
  gt_slots = _row_sum(
      functools.reduce(
          operator.add, [jnp.where(s > tau, 1, 0) for s in slots]
      )
  )
  eq_slots = _row_sum(
      functools.reduce(
          operator.add, [jnp.where(s == tau, 1, 0) for s in slots]
      )
  )
  # Ties at `tau` still to admit, and how many there are.
  rem = jnp.where(exact, k - bracket.cnt_gt, need - gt_slots)
  num_ties = jnp.where(exact, bracket.cnt_lo - bracket.cnt_gt, eq_slots)
  limited = jnp.logical_not(take_all) & (rem < num_ties)

  # ---- 3b. Split the slot rows' bracket bits into `> tau` and ties. ----
  # The `r`-th oldest bracket key of a lane is slot `slot_cnt - 1 - r`, and
  # its bit is the lane's `r`-th lowest bracket bit.
  def _split(r, _):
    first, word = _first_nonzero_word(
        lambda w: inb_ref[w], num_words, shape
    )
    has = slot_rows & (word != 0)
    lowbit = lax.bitwise_and(word, -word)
    pick = slot_cnt - 1 - r
    val = empty
    for s_i, s in enumerate(slots):
      val = jnp.where(pick == s_i, s, val)
    keep_gt = has & (val > tau)
    keep_tie = has & (val == tau)

    def _move_bit(w, _):
      here = first == w
      v = inb_ref[w]
      inb_ref[w] = jnp.where(has & here, lax.bitwise_xor(v, lowbit), v)
      def_ref[w] = lax.bitwise_or(
          def_ref[w], jnp.where(keep_gt & here, lowbit, 0)
      )
      tie_ref[w] = lax.bitwise_or(
          tie_ref[w], jnp.where(keep_tie & here, lowbit, 0)
      )
      return None

    _short_loop(num_words, _move_bit, None)
    return None

  # Skipped when every row is take-all or exact (common with many ties).
  lax.cond(
      jnp.any(slot_rows),
      lambda: _short_loop(nb_d, _split, None),
      lambda: None,
  )

  # Exact rows: every in-bracket key is a tie.
  def _copy_ties(w, _):
    tie_ref[w] = jnp.where(exact, inb_ref[w], tie_ref[w])
    return None

  _short_loop(num_words, _copy_ties, None)

  # ---- 3c. Admit the lowest-index `rem` ties of the limited rows. ----
  def _limit():
    # Word holding the `rem`-th tie (index order is word, bit, lane).
    def _find_word(w, carry):
      cum, cw, before = carry
      c = _row_sum(lax.population_count(tie_ref[w]))
      hit = (cw == num_words) & (cum + c >= rem)
      return (
          cum + c,
          jnp.where(hit, w, cw),
          jnp.where(hit, cum, before),
      )

    _, cw, before = _short_loop(
        num_words,
        _find_word,
        (zero, jnp.full(shape, num_words, jnp.int32), zero),
    )
    cword = _short_loop(
        num_words,
        lambda w, cword: jnp.where(cw == w, tie_ref[w], cword),
        zero,
    )
    left = rem - before
    # Bit of `cword` holding the `left`-th tie: the highest `cbit` with fewer
    # than `left` ties below it, by binary search (`bpw` is a power of 2).
    cbit = zero
    left_at = left
    step = bpw // 2
    while step:
      cand = cbit + step
      mask = lax.shift_left(jnp.int32(1), cand) - 1
      c = _row_sum(lax.population_count(lax.bitwise_and(cword, mask)))
      fewer = c < left
      cbit = jnp.where(fewer, cand, cbit)
      left_at = jnp.where(fewer, left - c, left_at)
      step //= 2
    plane = lax.bitwise_and(lax.shift_right_logical(cword, cbit), 1)
    keep_lane = (plane != 0) & (
        _lane_exclusive_prefix(plane) < left_at
    )
    below = lax.shift_left(jnp.int32(1), cbit) - 1

    def _keep(w, _):
      v = tie_ref[w]
      part = lax.bitwise_or(
          lax.bitwise_and(v, below),
          jnp.where(keep_lane, lax.shift_left(jnp.int32(1), cbit), 0),
      )
      kept = jnp.where(cw > w, v, jnp.where(cw == w, part, 0))
      tie_ref[w] = jnp.where(limited, kept, v)
      return None

    _short_loop(num_words, _keep, None)

  lax.cond(jnp.any(limited), _limit, lambda: None)

  def _merge(w, _):
    def_ref[w] = lax.bitwise_or(def_ref[w], tie_ref[w])
    return None

  _short_loop(num_words, _merge, None)


def _unsorted_emit_indices(
    tiles_per_block: int,
    def_ref: Any,
    emit_ref: Any,
    *,
    num_blocks: int,
    write_out: Callable[[tuple[jax.Array, ...]], None],
) -> None:
  """Step 4 of `select_topk_unsorted`: emits the indices set in `def_ref`.

  Each lane's selected indices (in tile order) come out back to back, lanes
  in order, followed by `-1` padding.

  Args:
    tiles_per_block: Static number of key tiles per block.
    def_ref: `[num_words, rows, 128]` int32 VMEM selection bitmaps.
    emit_ref: `[unsorted_emit_rounds(...), rows, 128]` int32 VMEM scratch.
    num_blocks: Number of `(rows, 128)` output blocks (`128 * num_blocks >=
      k`).
    write_out: Receives `num_blocks` block-major index blocks (`-1` padded).
  """
  bpw = _unsorted_bits_per_word(tiles_per_block)
  num_words = def_ref.shape[0]
  shape = tuple(def_ref.shape[1:])
  lanes = lax.broadcasted_iota(jnp.int32, shape, 1)
  zero = jnp.zeros(shape, jnp.int32)

  def _count(w, acc):
    return acc + lax.population_count(def_ref[w])

  lane_cnt = _short_loop(num_words, _count, zero)
  start = _lane_exclusive_prefix(lane_cnt)
  total = _row_sum(lane_cnt)
  num_rounds = jnp.max(lane_cnt)

  # Output position `p` takes round `p - start[l]` of the last lane `l` with
  # `start[l] <= p`.
  src_lane, rank = [], []
  for q in range(num_blocks):
    pos = q * 128 + lanes
    lane_of = zero
    step = 64
    while step:
      cand = lane_of + step
      after = _gather_lanes_rows(start, cand) <= pos
      lane_of = jnp.where(after, cand, lane_of)
      step //= 2
    src_lane.append(lane_of)
    rank.append(pos - _gather_lanes_rows(start, lane_of))

  # Round `r` holds each lane's `r`-th selected index (in tile order); the
  # rounds go through `emit_ref` in chunks of its size.
  chunk = emit_ref.shape[0]
  in_registers = num_words * (shape[0] // 8) <= _EMIT_REGISTER_VREGS

  def _extract(row, words):
    first = jnp.full(shape, num_words, jnp.int32)
    word = zero
    for w in range(num_words - 1, -1, -1):
      nz = words[w] != 0
      first = jnp.where(nz, w, first)
      word = jnp.where(nz, words[w], word)
    lowbit = lax.bitwise_and(word, -word)
    emit_ref[row] = (first * bpw + _lowest_bit_index(lowbit)) * 128 + lanes
    return tuple(
        lax.bitwise_xor(v, jnp.where(first == w, lowbit, 0))
        for w, v in enumerate(words)
    )

  def _extract_round(row, words):
    if in_registers:
      return _extract(row, words)
    # One word at a time: find the lowest set bit, then clear it.
    first, word = _first_nonzero_word(
        lambda w: def_ref[w], num_words, shape
    )
    lowbit = lax.bitwise_and(word, -word)
    emit_ref[row] = (first * bpw + _lowest_bit_index(lowbit)) * 128 + lanes

    def _clear_bit(w, _):
      v = def_ref[w]
      def_ref[w] = lax.bitwise_xor(v, jnp.where(first == w, lowbit, 0))
      return None

    _short_loop(num_words, _clear_bit, None)
    return words

  def _emit_chunk(c, carry):
    words, out = carry
    base = c * chunk
    n_r = jnp.minimum(num_rounds - base, chunk)
    words = lax.fori_loop(0, n_r, _extract_round, words)

    def _pick(r, out):
      row = emit_ref[r]
      return tuple(
          jnp.where(rk == base + r, _gather_lanes_rows(row, sl), o)
          for o, rk, sl in zip(out, rank, src_lane)
      )

    return words, lax.fori_loop(0, n_r, _pick, out)

  words0 = (
      tuple(def_ref[w] for w in range(num_words)) if in_registers else ()
  )
  _, out = lax.fori_loop(
      0,
      (num_rounds + (chunk - 1)) // chunk,
      _emit_chunk,
      (words0, (jnp.full(shape, -1, jnp.int32),) * num_blocks),
  )
  write_out(
      tuple(
          jnp.where(q * 128 + lanes < total, o, -1) for q, o in enumerate(out)
      )
  )


def select_topk_unsorted(
    load_tile,
    n_blocks: jax.Array | int,
    tiles_per_block: int,
    def_ref: Any,
    inb_ref: Any,
    tie_ref: Any,
    emit_ref: Any,
    *,
    k: int,
    num_blocks: int,
    write_out: Callable[[tuple[jax.Array, ...]], None],
) -> None:
  """Exact per-row Top-K of VMEM-resident keys, in no particular order.

  Selects the same `min(k, num_valid)` indices as `jax.lax.top_k` (ties at the
  `k`-th key admitted by ascending index) without sorting:

  1. A few counting passes narrow a per-row key bracket `[lo, hi]` with
     `count(key >= lo) >= k > count(key > hi)` until it is a single key or
     no lane holds more than `_UNSORTED_BUCKETS` keys inside it. The probes
     are placed by a sorted sample of the keys.
  2. One pass records per-lane bitmaps of the keys above and inside the
     bracket, and the in-bracket keys in `_UNSORTED_BUCKETS` per-lane slots.
  3. The exact `k`-th key and the index bound of the admitted ties are found
     on the bitmaps and slots alone.
  4. The selected indices are emitted from the bitmaps: each lane's indices
     (in tile order) back to back, lanes in order.

  Index `i` of key tile `(block, tile)` and lane `lane` is
  `(block * tiles_per_block + tile) * 128 + lane`. Rows are independent; a
  multiple of 8 rows (several query groups) hides the latency of the
  cross-lane steps.

  Args:
    load_tile: `(block, tile) -> (rows, 128)` int32 order keys.
    n_blocks: Number of key blocks to scan (may be dynamic); must be `>= 1`.
    tiles_per_block: Static number of key tiles per block.
    def_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    inb_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    tie_ref: `[num_words, rows, 128]` int32 VMEM scratch.
    emit_ref: `[unsorted_emit_rounds(...), rows, 128]` int32 VMEM scratch.
    k: Number of entries to keep per row.
    num_blocks: Number of `(rows, 128)` output blocks (`128 * num_blocks >=
      k`).
    write_out: Receives `num_blocks` block-major index blocks (`-1` padded).
  """
  bracket = _unsorted_narrow_bracket(
      load_tile,
      n_blocks,
      tiles_per_block,
      def_ref.shape[0],
      tuple(def_ref.shape[1:]),
      k=k,
  )
  slots, slot_cnt = _unsorted_mark_bitmaps(
      load_tile, n_blocks, tiles_per_block, bracket, def_ref, inb_ref, tie_ref
  )
  _unsorted_resolve_ties(
      tiles_per_block,
      bracket,
      slots,
      slot_cnt,
      def_ref,
      inb_ref,
      tie_ref,
      k=k,
  )
  _unsorted_emit_indices(
      tiles_per_block,
      def_ref,
      emit_ref,
      num_blocks=num_blocks,
      write_out=write_out,
  )


# --------------------------------------------------------------------------- #
# Standalone TensorCore kernels: Top-K, non-negative pack, and DCP merge.
# --------------------------------------------------------------------------- #


@functools.partial(
    jax.jit,
    static_argnames=("k", "return_scores", "tile_cols"),
)
def tensorcore_topk(
    scores: jax.Array,
    k: int,
    *,
    row_lengths: jax.Array | None = None,
    return_scores: bool = False,
    tile_cols: int = 1024,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Exact TensorCore Top-K over `scores` (`float32` or raw `int32` f32 bits).

  Args:
    scores: `[num_rows, num_cols]` array of `float32` scores or `int32` holding
      raw IEEE-754 `float32` bit patterns.
    k: Number of top entries to return per row (`k >= 1`).
    row_lengths: Optional `int32[num_rows]` causal/valid column limit per row.
    return_scores: If True, also return `int32[num_rows, k]` raw float32 score
      bits (`BITS_NEG_INF` for unfilled `-1` entries).
    tile_cols: Streaming tile width along columns (multiple of 128).

  Returns:
    `top_indices` of shape `[num_rows, k]`, or `(top_indices, top_scores_bits)`
    when `return_scores=True`.
  """
  if scores.ndim != 2:
    raise ValueError(f"scores must be 2D, got shape {scores.shape}.")
  if scores.dtype not in (jnp.float32, jnp.int32):
    raise ValueError(f"scores must be float32 or int32, got {scores.dtype}.")
  if tile_cols % 128 != 0 or tile_cols <= 0:
    raise ValueError(
        f"tile_cols ({tile_cols}) must be a positive multiple of 128."
    )

  num_rows, num_cols = scores.shape
  if num_rows == 0:
    empty_i = jnp.empty((0, k), dtype=jnp.int32)
    return (empty_i, empty_i) if return_scores else empty_i

  k_cap, num_blocks = topk_capacity(k)
  padded_rows = align_to(num_rows, 8)
  padded_cols = max(tile_cols, align_to(max(1, num_cols), tile_cols))

  if row_lengths is None:
    eff_lens = jnp.full((num_rows,), num_cols, dtype=jnp.int32)
  else:
    eff_lens = jnp.clip(row_lengths.astype(jnp.int32), 0, num_cols)
  if padded_rows > num_rows:
    eff_lens = jnp.pad(eff_lens, (0, padded_rows - num_rows), constant_values=0)

  is_bits = scores.dtype == jnp.int32
  pad_val = jnp.int32(BITS_NEG_INF) if is_bits else jnp.float32(-jnp.inf)
  if padded_rows > num_rows or padded_cols > num_cols:
    scores = jnp.pad(
        scores,
        ((0, padded_rows - num_rows), (0, padded_cols - num_cols)),
        constant_values=pad_val,
    )

  num_row_groups = padded_rows // 8
  num_col_steps = padded_cols // tile_cols
  tiles_per_step = tile_cols // 128
  subbatch_w = math.gcd(tiles_per_step, num_blocks)
  num_subbatches = tiles_per_step // subbatch_w
  out_blocks = (2 * num_blocks) if return_scores else num_blocks

  def _topk_kernel(
      eff_lens_smem,
      scores_vmem,
      out_vmem,
      top_o_ref,
      top_i_ref,
      cand_o_ref,
      cand_i_ref,
      tau_ref,
  ):
    rg = pl.program_id(0)
    cs = pl.program_id(1)

    @pl.when(cs == 0)
    def _init():
      init_topk_vmem(
          top_o_ref,
          top_i_ref,
          cand_o_ref,
          cand_i_ref,
          tau_ref,
          num_q_groups=1,
          num_blocks=num_blocks,
      )

    row_len_vec = jnp.concatenate(
        [
            jnp.full((1, 128), eff_lens_smem[rg * 8 + s], jnp.int32)
            for s in range(8)
        ],
        axis=0,
    )
    lanes = _lanes_2d()
    col_base = cs * tile_cols
    raw_block = scores_vmem[...]

    for sb in range(num_subbatches):
      t_ords = []
      t_idxs = []
      for w in range(subbatch_w):
        m = sb * subbatch_w + w
        s_tile = raw_block[:, m * 128 : (m + 1) * 128]
        idx_tile = (col_base + m * 128) + lanes
        valid = idx_tile < row_len_vec
        ord_tile = (
            f32_bits_to_ord_i32(s_tile, valid)
            if is_bits
            else f32_to_ord_i32(s_tile, valid)
        )
        t_ords.append(ord_tile)
        t_idxs.append(idx_tile)

      accumulate_subbatch_vmem(
          top_o_ref,
          top_i_ref,
          cand_o_ref,
          cand_i_ref,
          tau_ref,
          q_group=0,
          tile_ords=tuple(t_ords),
          tile_idxs=tuple(t_idxs),
          sub_step=cs * num_subbatches + sb,
          k=k,
          num_blocks=num_blocks,
      )

    @pl.when(cs == num_col_steps - 1)
    def _finish():
      fin_o, fin_i = finalize_topk_vmem(
          top_o_ref,
          top_i_ref,
          cand_o_ref,
          cand_i_ref,
          tau_ref,
          q_group=0,
          num_blocks=num_blocks,
      )
      idx_2d = jnp.concatenate(fin_i, axis=1)
      if return_scores:
        scores_2d = jnp.concatenate(
            [ord_i32_to_f32_bits(o, i >= 0) for o, i in zip(fin_o, fin_i)],
            axis=1,
        )
        combined = jnp.concatenate([idx_2d, scores_2d], axis=1)
        out_vmem[...] = combined.reshape(8, out_blocks, 128)
      else:
        out_vmem[...] = idx_2d.reshape(8, out_blocks, 128)

  vmem_shape = (1, num_blocks, 8, 128)
  raw_out = pl.pallas_call(
      _topk_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          in_specs=[
              pl.BlockSpec((8, tile_cols), lambda rg, cs, _: (rg, cs)),
          ],
          out_specs=pl.BlockSpec(
              (8, out_blocks, 128), lambda rg, cs, _: (rg, 0, 0)
          ),
          grid=(num_row_groups, num_col_steps),
          scratch_shapes=[
              pltpu.VMEM(vmem_shape, jnp.int32),
              pltpu.VMEM(vmem_shape, jnp.int32),
              pltpu.VMEM(vmem_shape, jnp.int32),
              pltpu.VMEM(vmem_shape, jnp.int32),
              pltpu.VMEM((1, 8, 128), jnp.int32),
          ],
      ),
      out_shape=jax.ShapeDtypeStruct((padded_rows, out_blocks, 128), jnp.int32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          disable_bounds_checks=True,
      ),
      name=f"tc_topk_k{k}_c{tile_cols}",
  )(eff_lens, scores)

  top_idx = raw_out[:num_rows, :num_blocks, :].reshape(num_rows, k_cap)[:, :k]
  if not return_scores:
    return top_idx
  top_scores = raw_out[:num_rows, num_blocks:, :].reshape(num_rows, k_cap)[
      :, :k
  ]
  return top_idx, top_scores


@jax.jit
def pack_nonnegative_tc(vals: jax.Array) -> jax.Array:
  """Left-packs each row's non-negative `int32` entries on TensorCore.

  Preserves exact original column relative order with `-1` suffix padding,
  matching `dcp_sc_compact.pack_nonnegative` without SparseCore.
  """
  if vals.ndim != 2:
    raise ValueError(f"vals must be 2D, got shape {vals.shape}.")
  if vals.dtype != jnp.int32:
    raise ValueError(f"vals must be int32, got {vals.dtype}.")

  num_rows, width = vals.shape
  if width % 16 != 0:
    raise ValueError(f"width ({width}) must be a multiple of 16")
  if num_rows == 0 or width == 0:
    return vals

  padded_rows = align_to(num_rows, 8)
  w_cap = max(128, next_power_of_2(width))
  num_blocks = w_cap // 128

  if padded_rows > num_rows or w_cap > width:
    vals = jnp.pad(
        vals,
        ((0, padded_rows - num_rows), (0, w_cap - width)),
        constant_values=-1,
    )

  def _pack_kernel(vals_vmem, out_vmem):
    v = vals_vmem[...]
    val_blocks = tuple(v[:, r * 128 : (r + 1) * 128] for r in range(num_blocks))
    key_blocks = []
    lanes = _lanes_2d()
    for r in range(num_blocks):
      rev_pos = jnp.int32(w_cap - r * 128) - lanes
      key_blocks.append(jnp.where(val_blocks[r] >= 0, rev_pos, jnp.int32(-1)))
    _, packed_vals = bitonic_sort_blocks(
        tuple(key_blocks), val_blocks, descending=True
    )
    packed_vals = lane_major_to_block_major(packed_vals)
    out_vmem[...] = jnp.concatenate(packed_vals, axis=1)

  packed = pl.pallas_call(
      _pack_kernel,
      in_specs=[pl.BlockSpec((8, w_cap), lambda rg: (rg, 0))],
      out_specs=pl.BlockSpec((8, w_cap), lambda rg: (rg, 0)),
      grid=(padded_rows // 8,),
      out_shape=jax.ShapeDtypeStruct((padded_rows, w_cap), jnp.int32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          disable_bounds_checks=True,
      ),
      name=f"tc_pack_nonneg_b{num_rows}_w{width}",
  )(vals)
  return packed[:num_rows, :width]


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "inputs_sorted"),
)
def dcp_merge_and_compact_tc(
    gathered_scores_bits: jax.Array,
    local_idxs: jax.Array,
    *,
    k: int,
    dcp_rank: jax.Array | int,
    dcp_size: int,
    inputs_sorted: bool = False,
) -> jax.Array:
  """Merges `[T, dcp_size * k]` DCP scores and left-packs owned local winners.

  Executes entirely on TensorCore in a single fused Pallas kernel:
  1. Merges the `dcp_size` per-rank `[k]` score blocks using deterministic
     `(score, -flat_col)` tie-breaking so all DCP ranks agree on global winners
     with multiplicity 1.
  2. Carries `local_idxs` only on `rank == dcp_rank` (`-1` on foreign ranks),
     avoiding cross-rank index communication and cross-VREG index gathers.
  3. Left-packs surviving `>= 0` owned local indices into a `-1`-padded prefix.
  """
  num_rows = local_idxs.shape[0]
  if num_rows == 0:
    return jnp.empty((0, k), dtype=jnp.int32)

  k_cap, num_blocks = topk_capacity(k)
  padded_rows = align_to(num_rows, 8)

  # Reshape `[T, dcp_size * k] -> [T, dcp_size, k]`, then pad to
  # `(padded_rows, dcp_size, k_cap)`.
  scores_3d = gathered_scores_bits.reshape(num_rows, dcp_size, k)
  if padded_rows > num_rows or k_cap > k:
    scores_3d = jnp.pad(
        scores_3d,
        ((0, padded_rows - num_rows), (0, 0), (0, k_cap - k)),
        constant_values=BITS_NEG_INF,
    )
    local_idxs_pad = jnp.pad(
        local_idxs,
        ((0, padded_rows - num_rows), (0, k_cap - k)),
        constant_values=-1,
    )
  else:
    local_idxs_pad = local_idxs

  scores_2d = scores_3d.reshape(padded_rows, dcp_size * k_cap)
  dcp_rank_arr = jnp.asarray([dcp_rank], dtype=jnp.int32)

  def _merge_and_pack_stage(
      ord_b: tuple[jax.Array, ...],
      col_b: tuple[jax.Array, ...],
      own_b: tuple[jax.Array, ...],
      cand_ord: tuple[jax.Array, ...],
      cand_col: tuple[jax.Array, ...],
      cand_own: tuple[jax.Array, ...],
  ):
    """Merges candidate rank chunk `(cand_ord, cand_col, cand_own)` into top."""
    total_len = 128 * num_blocks
    total_log = (total_len - 1).bit_length()

    lanes = _lanes_2d()
    if inputs_sorted:
      # Each rank's output from `tc_streamindex_topk` is already sorted
      # descending; reverse in 1 gather/block to get ascending bitonic partner.
      rev_lanes = lax.bitwise_xor(lanes, jnp.int32(127))
      c_ord = [_gather_lanes(o, rev_lanes) for o in reversed(cand_ord)]
      c_col = [_gather_lanes(c, rev_lanes) for c in reversed(cand_col)]
      c_own = [_gather_lanes(m, rev_lanes) for m in reversed(cand_own)]
    else:
      c_ord = list(cand_ord)
      c_col = list(cand_col)
      c_own = list(cand_own)
      for s in range(1, total_log + 1):
        stage_log = None if s == total_log else s
        for j in range(s - 1, -1, -1):
          d = 1 << j
          if d >= 128:
            r_step = d // 128
            for r0 in range(num_blocks):
              if (r0 & r_step) != 0:
                continue
              r1 = r0 | r_step
              dir_desc = (
                  False
                  if stage_log is None
                  else (((r0 * 128) >> stage_log) & 1) != 0
              )
              swap = (
                  better_pair(c_ord[r1], c_col[r1], c_ord[r0], c_col[r0])
                  if dir_desc
                  else better_pair(c_ord[r0], c_col[r0], c_ord[r1], c_col[r1])
              )
              o0, o1 = c_ord[r0], c_ord[r1]
              k0, k1 = c_col[r0], c_col[r1]
              m0, m1 = c_own[r0], c_own[r1]
              c_ord[r0], c_ord[r1] = jnp.where(swap, o1, o0), jnp.where(
                  swap, o0, o1
              )
              c_col[r0], c_col[r1] = jnp.where(swap, k1, k0), jnp.where(
                  swap, k0, k1
              )
              c_own[r0], c_own[r1] = jnp.where(swap, m1, m0), jnp.where(
                  swap, m0, m1
              )
          else:
            p_idx = lax.bitwise_xor(lanes, jnp.int32(d))
            is_upper = lax.bitwise_and(lanes, jnp.int32(d)) != 0
            shared_want_max: jax.Array | None = None
            if stage_log is None:
              shared_want_max = is_upper
            elif stage_log < 7:
              dir_desc_v = (
                  lax.bitwise_and(
                      lax.shift_right_arithmetic(lanes, jnp.int32(stage_log)),
                      jnp.int32(1),
                  )
                  != 0
              )
              shared_want_max = lax.bitwise_xor(dir_desc_v, is_upper)
            for r in range(num_blocks):
              if shared_want_max is not None:
                want_max = shared_want_max
              else:
                assert stage_log is not None
                dir_desc = (((r * 128) >> stage_log) & 1) != 0
                want_max = ~is_upper if dir_desc else is_upper
              os, cs_v, ms = c_ord[r], c_col[r], c_own[r]
              op = _gather_lanes(os, p_idx)
              cp = _gather_lanes(cs_v, p_idx)
              mp = _gather_lanes(ms, p_idx)
              part_better = better_pair(op, cp, os, cs_v)
              swap = lax.bitwise_xor(~want_max, part_better)
              c_ord[r] = jnp.where(swap, op, os)
              c_col[r] = jnp.where(swap, cp, cs_v)
              c_own[r] = jnp.where(swap, mp, ms)

    # Top-K bitonic merge of `top` (descending) and `c` (ascending).
    m_ord = []
    m_col = []
    m_own = []
    for r in range(num_blocks):
      take_c = better_pair(c_ord[r], c_col[r], ord_b[r], col_b[r])
      m_ord.append(jnp.where(take_c, c_ord[r], ord_b[r]))
      m_col.append(jnp.where(take_c, c_col[r], col_b[r]))
      m_own.append(jnp.where(take_c, c_own[r], own_b[r]))

    for j in range(total_log - 1, -1, -1):
      d = 1 << j
      if d >= 128:
        r_step = d // 128
        for r0 in range(num_blocks):
          if (r0 & r_step) != 0:
            continue
          r1 = r0 | r_step
          swap = better_pair(m_ord[r1], m_col[r1], m_ord[r0], m_col[r0])
          o0, o1 = m_ord[r0], m_ord[r1]
          k0, k1 = m_col[r0], m_col[r1]
          w0, w1 = m_own[r0], m_own[r1]
          m_ord[r0] = jnp.where(swap, o1, o0)
          m_ord[r1] = jnp.where(swap, o0, o1)
          m_col[r0] = jnp.where(swap, k1, k0)
          m_col[r1] = jnp.where(swap, k0, k1)
          m_own[r0] = jnp.where(swap, w1, w0)
          m_own[r1] = jnp.where(swap, w0, w1)
      else:
        p_idx = lax.bitwise_xor(lanes, jnp.int32(d))
        want_min = lax.bitwise_and(lanes, jnp.int32(d)) != 0
        for r in range(num_blocks):
          os, cs_v, ws = m_ord[r], m_col[r], m_own[r]
          op = _gather_lanes(os, p_idx)
          cp = _gather_lanes(cs_v, p_idx)
          wp = _gather_lanes(ws, p_idx)
          part_better = better_pair(op, cp, os, cs_v)
          swap = lax.bitwise_xor(want_min, part_better)
          m_ord[r] = jnp.where(swap, op, os)
          m_col[r] = jnp.where(swap, cp, cs_v)
          m_own[r] = jnp.where(swap, wp, ws)

    return tuple(m_ord), tuple(m_col), tuple(m_own)

  def _dcp_kernel(rank_smem, scores_vmem, my_idxs_vmem, out_vmem):
    my_rank = rank_smem[0]
    my_rank_vec = jnp.full((8, 128), my_rank, dtype=jnp.int32)
    s_all = scores_vmem[...]
    my_i = my_idxs_vmem[...]
    lanes = _lanes_2d()

    def _chunk_triples(r_rank: int):
      s_chunk = s_all[:, r_rank * k_cap : (r_rank + 1) * k_cap]
      is_mine = my_rank_vec == r_rank
      ords, cols, owns = [], [], []
      for b in range(num_blocks):
        pos = jnp.int32(b * 128) + lanes
        in_k = pos < jnp.int32(k)
        sb = s_chunk[:, b * 128 : (b + 1) * 128]
        valid = in_k & (sb != jnp.int32(BITS_NEG_INF))
        ords.append(f32_bits_to_ord_i32(sb, valid))
        col_v = jnp.int32(r_rank * k) + pos
        cols.append(jnp.where(valid, col_v, jnp.int32(0x7FFFFFFF)))
        ib = my_i[:, b * 128 : (b + 1) * 128]
        owns.append(jnp.where(valid & is_mine, ib, jnp.int32(-1)))
      return tuple(ords), tuple(cols), tuple(owns)

    top_o, top_c, top_m = _chunk_triples(0)
    if not inputs_sorted:
      # Sort rank 0's chunk descending first.
      empty_o = tuple(
          jnp.full((8, 128), EMPTY_ORD_SENTINEL, jnp.int32)
          for _ in range(num_blocks)
      )
      empty_c = tuple(
          jnp.full((8, 128), 0x7FFFFFFF, jnp.int32) for _ in range(num_blocks)
      )
      empty_m = tuple(
          jnp.full((8, 128), -1, jnp.int32) for _ in range(num_blocks)
      )
      top_o, top_c, top_m = _merge_and_pack_stage(
          empty_o, empty_c, empty_m, top_o, top_c, top_m
      )

    for r_rank in range(1, dcp_size):
      co, cc, cm = _chunk_triples(r_rank)
      top_o, top_c, top_m = _merge_and_pack_stage(
          top_o, top_c, top_m, co, cc, cm
      )

    # Mask positions >= k (when k < k_cap) and left-pack owned winners >= 0.
    pack_keys = []
    pack_vals = []
    for b in range(num_blocks):
      pos = jnp.int32(b * 128) + lanes
      in_k = pos < jnp.int32(k)
      valid_own = (
          in_k & (top_o[b] > jnp.int32(EMPTY_ORD_SENTINEL)) & (top_m[b] >= 0)
      )
      val_b = jnp.where(valid_own, top_m[b], jnp.int32(-1))
      rev_pos = jnp.int32(k_cap) - pos
      pack_keys.append(jnp.where(valid_own, rev_pos, jnp.int32(-1)))
      pack_vals.append(val_b)

    _, packed_vals = bitonic_sort_blocks(
        tuple(pack_keys), tuple(pack_vals), descending=True
    )
    packed_vals = lane_major_to_block_major(packed_vals)
    out_vmem[...] = jnp.concatenate(packed_vals, axis=1)

  packed = pl.pallas_call(
      _dcp_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          in_specs=[
              pl.BlockSpec((8, dcp_size * k_cap), lambda rg, _: (rg, 0)),
              pl.BlockSpec((8, k_cap), lambda rg, _: (rg, 0)),
          ],
          out_specs=pl.BlockSpec((8, k_cap), lambda rg, _: (rg, 0)),
          grid=(padded_rows // 8,),
      ),
      out_shape=jax.ShapeDtypeStruct((padded_rows, k_cap), jnp.int32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          disable_bounds_checks=True,
      ),
      name=f"tc_dcp_merge_compact_d{dcp_size}_k{k}",
  )(dcp_rank_arr, scores_2d, local_idxs_pad)
  return packed[:num_rows, :k]
