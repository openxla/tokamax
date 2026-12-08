# Copyright 2026 Google LLC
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
"""Modular routing sort and GMM tile-metadata subkernel.

Sorts top-k expert assignments into per-expert contiguous order and builds
gather/scatter index maps plus pre-computed GMM tile schedule tables in a
single TensorCore kernel, with an XLA fallback for large batches.
"""

from collections.abc import Callable
import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.route import config as config_lib
from tokamax._src.ops.experimental.routing_moe.route import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.route import spec as spec_lib

type _IncBankFn = Callable[[int, jax.Array | int], None]
type _ScatterBankFn = Callable[[int, jax.Array | int, jax.Array | int], None]
type _ScatterKFn = Callable[[jax.Array | int], None]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RoutingResult[T]:
  """Outputs of the routing sort and metadata subkernel."""

  gather: arg.RoutingWrapper[T]
  scatter: arg.RoutingWrapper[T]
  # Populated when the subkernel pre-computes GMM tile tables (e.g. TC_SMEM).
  tile_metadata: arg.TileMetadataWrapper[T] | None = None
  # Populated by the XLA path for routing_gmm's in-kernel metadata walk.
  group_sizes: T | None = None
  row_group: T | None = None


def _for_each_unrolled(
    length: int,
    step_fn: Callable[[jax.Array | int], None],
    *,
    static_limit: int,
    unroll: int,
    scope_name: str,
) -> None:
  """Runs `step_fn(idx)` for `0..length-1` via static unroll or `fori_loop`."""
  if length <= static_limit:
    for idx in range(length):
      step_fn(idx)
    return
  full_blocks = length // unroll

  @jax.named_scope(scope_name)
  def _block_body(blk_idx: jax.Array, _: None) -> None:
    base = blk_idx * unroll
    for i in range(unroll):
      step_fn(base + i)

  if full_blocks > 0:
    lax.fori_loop(0, full_blocks, _block_body, None)
  for idx in range(full_blocks * unroll, length):
    step_fn(idx)


def _zero_smem_banks(
    refs: tuple[hijax.TransformedRef, ...],
    length: int,
    *,
    dtype: jnp.dtype = jnp.dtype(jnp.int32),
) -> None:
  """Zeroes `ref[:length]` across SMEM banks using static or unrolled stores."""
  zero = jnp.asarray(0, dtype=dtype)
  num_banks = len(refs)

  def _zero_idx(idx: jax.Array | int) -> None:
    for ref in refs:
      ref[idx] = zero

  # 132 = (32 + 1) * 4 banks, also covering (128 + 1) * 1 bank without a loop.
  _for_each_unrolled(
      length,
      _zero_idx,
      static_limit=132 // num_banks,
      unroll=max(1, 32 // num_banks),
      scope_name="zero_block",
  )


def _count_single_bank(inc_bank: _IncBankFn, *, num_rows: int) -> None:
  """Counts rows into a single SMEM histogram bank."""
  _for_each_unrolled(
      num_rows,
      functools.partial(inc_bank, 0),
      static_limit=64,
      unroll=16,
      scope_name="count_block",
  )


def _count_multi_bank(
    inc_bank: _IncBankFn,
    *,
    num_tokens: int,
    topk: int,
    num_banks: int,
) -> None:
  """Counts contiguous token partitions interleaved across independent banks."""
  q_tokens = num_tokens // num_banks
  q_rows = q_tokens * topk
  unroll = max(1, 16 // num_banks)
  full_blocks = q_rows // unroll

  @jax.named_scope("count_block")
  def _block_body(blk_idx: jax.Array, _: None) -> None:
    base = blk_idx * unroll
    for i in range(unroll):
      idx = base + i
      for bank_idx in range(num_banks):
        inc_bank(bank_idx, idx + bank_idx * q_rows)

  if full_blocks > 0:
    lax.fori_loop(0, full_blocks, _block_body, None)
  for idx in range(full_blocks * unroll, q_rows):
    for bank_idx in range(num_banks):
      inc_bank(bank_idx, idx + bank_idx * q_rows)
  for row_idx in range(num_banks * q_rows, num_tokens * topk):
    inc_bank(num_banks - 1, row_idx)


@jax.named_scope("count_local_experts")
def _count_local_experts(
    topk_ref: hijax.TransformedRef,
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    group_start: jax.Array,
    *,
    num_tokens: int,
    topk: int,
    size_local_groups: int,
    num_mask_words: int,
    is_sharded: bool,
    use_bitmask: bool,
) -> None:
  """Counts rows per local expert and optionally populates the active mask."""
  limit_u32 = jnp.uint32(size_local_groups)
  sink_slot = jnp.int32(size_local_groups)
  one_i32 = jnp.int32(1)
  sink_word = jnp.uint32(num_mask_words)
  one_u32 = jnp.uint32(1)
  shift5 = jnp.uint32(5)
  mask31 = jnp.uint32(31)

  def _inc_bank(bank_idx: int, row_idx: jax.Array | int) -> None:
    group_idx = topk_ref[row_idx]
    local_group = group_idx - group_start if is_sharded else group_idx
    local_u32 = local_group.astype(jnp.uint32)
    is_local = local_u32 < limit_u32
    slot = jnp.where(is_local, local_group, sink_slot)
    counts_ref = counts_refs[bank_idx]
    counts_ref[slot] = counts_ref[slot] + one_i32
    if use_bitmask:
      word_idx = jnp.where(
          is_local, jnp.right_shift(local_u32, shift5), sink_word
      )
      bit_pos = jnp.bitwise_and(local_u32, mask31)
      mask_ref = active_mask_refs[bank_idx]
      mask_ref[word_idx] = jnp.bitwise_or(
          mask_ref[word_idx], jnp.left_shift(one_u32, bit_pos)
      )

  if len(counts_refs) == 1:
    _count_single_bank(_inc_bank, num_rows=num_tokens * topk)
  else:
    _count_multi_bank(
        _inc_bank,
        num_tokens=num_tokens,
        topk=topk,
        num_banks=len(counts_refs),
    )


@jax.named_scope("write_tile")
def _write_tile(
    gm_id: jax.Array,
    offset: jax.Array,
    *,
    local_group: jax.Array,
    end: jax.Array,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Writes one GMM tile entry and returns the next row offset."""
  rows = jnp.minimum(end - offset, tile_m)
  gm_group_ref[gm_id] = local_group
  gm_offset_ref[gm_id] = offset
  gm_rows_ref[gm_id] = rows
  return offset + rows


@jax.named_scope("single_tile")
def _emit_single_tile(
    *,
    local_group: jax.Array,
    row_offset: jax.Array,
    count: jax.Array,
    num_gm: jax.Array,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
) -> jax.Array:
  """Emits a single tile schedule entry for one expert."""
  gm_group_ref[num_gm] = local_group
  gm_offset_ref[num_gm] = row_offset
  gm_rows_ref[num_gm] = count
  return num_gm + jnp.int32(1)


@jax.named_scope("multi_tile")
def _emit_multi_tile(
    *,
    local_group: jax.Array,
    row_offset: jax.Array,
    count: jax.Array,
    num_gm: jax.Array,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Emits multiple `tile_m`-sized tile entries for one expert."""
  end = row_offset + count
  num_tiles = lax.div(
      (count + (tile_m - 1)).astype(jnp.uint32), jnp.uint32(tile_m)
  ).astype(jnp.int32)
  next_num_gm = num_gm + num_tiles
  write_fn = functools.partial(
      _write_tile,
      local_group=local_group,
      end=end,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
      tile_m=tile_m,
  )
  lax.fori_loop(num_gm, next_num_gm, write_fn, row_offset)
  return next_num_gm


def _emit_group_tiles(
    local_group: jax.Array,
    row_offset: jax.Array,
    count: jax.Array,
    num_gm: jax.Array,
    *,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Emits tile schedule entries for one non-empty local expert."""
  return lax.cond(
      count <= tile_m,
      functools.partial(
          _emit_single_tile,
          local_group=local_group,
          row_offset=row_offset,
          count=count,
          num_gm=num_gm,
          gm_group_ref=gm_group_ref,
          gm_offset_ref=gm_offset_ref,
          gm_rows_ref=gm_rows_ref,
      ),
      functools.partial(
          _emit_multi_tile,
          local_group=local_group,
          row_offset=row_offset,
          count=count,
          num_gm=num_gm,
          gm_group_ref=gm_group_ref,
          gm_offset_ref=gm_offset_ref,
          gm_rows_ref=gm_rows_ref,
          tile_m=tile_m,
      ),
  )


def _sum_counts_and_set_write_ptrs(
    counts_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    group_idx: jax.Array | int,
    row_offset: jax.Array,
) -> jax.Array:
  """Sets per-bank write pointers for `group_idx` and returns total count."""
  if len(counts_refs) == 1:
    write_ptr_refs[0][group_idx] = row_offset
    return counts_refs[0][group_idx]
  total = jnp.int32(0)
  cur_off = row_offset
  for counts_ref, write_ptr_ref in zip(
      counts_refs, write_ptr_refs, strict=True
  ):
    count = counts_ref[group_idx]
    write_ptr_ref[group_idx] = cur_off
    cur_off = cur_off + count
    total = total + count
  counts_refs[0][group_idx] = total
  return total


def _prefix_direct_step(
    group_idx: jax.Array | int,
    state: tuple[jax.Array, jax.Array, jax.Array],
    *,
    counts_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Accumulates prefix sum and single-tile metadata for `group_idx`."""
  row_offset, num_gm, max_count = state
  count = _sum_counts_and_set_write_ptrs(
      counts_refs, write_ptr_refs, group_idx, row_offset
  )
  gm_group_ref[num_gm] = jnp.int32(group_idx)
  gm_offset_ref[num_gm] = row_offset
  gm_rows_ref[num_gm] = count
  return (
      row_offset + count,
      num_gm + (count > jnp.int32(0)).astype(jnp.int32),
      jnp.maximum(max_count, count),
  )


@jax.named_scope("prefix_direct_fast")
def _prefix_direct_fast(
    counts_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    size_local_groups: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Branchless prefix sum and single-tile emit across local experts."""
  zero = jnp.int32(0)
  state = (zero, zero, zero)
  step_fn = functools.partial(
      _prefix_direct_step,
      counts_refs=counts_refs,
      write_ptr_refs=write_ptr_refs,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
  )
  if size_local_groups * len(counts_refs) <= 128:
    for group_idx in range(size_local_groups):
      state = step_fn(group_idx, state)
    return state

  unroll = 16
  full_blocks = size_local_groups // unroll

  @jax.named_scope("prefix_direct_block")
  def _block_body(
      blk_idx: jax.Array,
      cur_state: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    base = blk_idx * unroll
    for i in range(unroll):
      cur_state = step_fn(base + i, cur_state)
    return cur_state

  if full_blocks > 0:
    state = lax.fori_loop(0, full_blocks, _block_body, state)
  for group_idx in range(full_blocks * unroll, size_local_groups):
    state = step_fn(group_idx, state)
  return state


@jax.named_scope("rebuild_multi_tile")
def _rebuild_multi_tile_direct(
    counts_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    size_local_groups: int,
    tile_m: int,
) -> jax.Array:
  """Rebuilds tile tables when any expert exceeds `tile_m` rows."""
  zero = jnp.int32(0)

  @jax.named_scope("rebuild_group")
  def _group_body(group_idx: jax.Array, cur_gm: jax.Array) -> jax.Array:
    count = counts_ref[group_idx]
    return lax.cond(
        count > zero,
        lambda: _emit_group_tiles(
            group_idx,
            write_ptr_ref[group_idx],
            count,
            cur_gm,
            gm_group_ref=gm_group_ref,
            gm_offset_ref=gm_offset_ref,
            gm_rows_ref=gm_rows_ref,
            tile_m=tile_m,
        ),
        lambda: cur_gm,
    )

  return lax.fori_loop(0, size_local_groups, _group_body, zero)


def _for_each_set_bit[S](
    mask: jax.Array,
    base_group: jax.Array,
    init_state: S,
    body_fn: Callable[[jax.Array, S], S],
    *,
    scope_name: str,
) -> S:
  """Invokes `body_fn(local_group, state)` for each set bit in `mask`."""
  zero_u32 = jnp.uint32(0)
  thirty_one_u32 = jnp.uint32(31)

  @jax.named_scope(scope_name)
  def _step(inner: tuple[jax.Array, S]) -> tuple[jax.Array, S]:
    cur_mask, state = inner
    lowest_bit = jnp.bitwise_and(cur_mask, zero_u32 - cur_mask)
    bit_idx = (thirty_one_u32 - lax.clz(lowest_bit)).astype(jnp.int32)
    next_mask = jnp.bitwise_xor(cur_mask, lowest_bit)
    return next_mask, body_fn(base_group + bit_idx, state)

  _, final_state = lax.while_loop(
      lambda inner: inner[0] != zero_u32, _step, (mask, init_state)
  )
  return final_state


@jax.named_scope("rebuild_bitmask_word")
def _rebuild_bitmask_word(
    word_idx: jax.Array | int,
    num_gm: jax.Array,
    *,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Rebuilds multi-tile schedule for active experts in one 32-bit word."""
  mask = active_mask_ref[word_idx]
  base_group = jnp.left_shift(jnp.int32(word_idx), jnp.int32(5))

  def _emit_active(local_group: jax.Array, cur_gm: jax.Array) -> jax.Array:
    return _emit_group_tiles(
        local_group,
        write_ptr_ref[local_group],
        counts_ref[local_group],
        cur_gm,
        gm_group_ref=gm_group_ref,
        gm_offset_ref=gm_offset_ref,
        gm_rows_ref=gm_rows_ref,
        tile_m=tile_m,
    )

  return _for_each_set_bit(
      mask,
      base_group,
      num_gm,
      _emit_active,
      scope_name="rebuild_bitmask_step",
  )


@jax.named_scope("rebuild_multi_tile")
def _rebuild_multi_tile_bitmask(
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    num_mask_words: int,
    tile_m: int,
) -> jax.Array:
  """Rebuilds tile tables over active bitmask words for multi-tile experts."""
  word_fn = functools.partial(
      _rebuild_bitmask_word,
      counts_ref=counts_ref,
      active_mask_ref=active_mask_ref,
      write_ptr_ref=write_ptr_ref,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
      tile_m=tile_m,
  )
  num_gm = jnp.int32(0)
  if num_mask_words <= 16:
    for word_idx in range(num_mask_words):
      num_gm = word_fn(word_idx, num_gm)
    return num_gm
  return lax.fori_loop(0, num_mask_words, word_fn, num_gm)


def _prefix_bitmask_fast(
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    num_mask_words: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs single-tile prefix sum across all 32-bit active-expert words."""
  state = (jnp.int32(0), jnp.int32(0), jnp.int32(0))
  word_fn = functools.partial(
      _prefix_bitmask_word_fast,
      counts_refs=counts_refs,
      active_mask_refs=active_mask_refs,
      write_ptr_refs=write_ptr_refs,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
  )
  if num_mask_words <= 16:
    for word_idx in range(num_mask_words):
      state = word_fn(word_idx, state)
    return state
  return lax.fori_loop(0, num_mask_words, word_fn, state)


@jax.named_scope("prefix_bitmask_word")
def _prefix_bitmask_word_fast(
    word_idx: jax.Array | int,
    state: tuple[jax.Array, jax.Array, jax.Array],
    *,
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Scans one 32-bit active-expert word assuming single-tile experts."""
  mask = active_mask_refs[0][word_idx]
  for mask_ref in active_mask_refs[1:]:
    mask = jnp.bitwise_or(mask, mask_ref[word_idx])
  if len(active_mask_refs) > 1:
    active_mask_refs[0][word_idx] = mask
  base_group = jnp.left_shift(jnp.int32(word_idx), jnp.int32(5))
  one_i32 = jnp.int32(1)

  def _visit_active(
      local_group: jax.Array,
      cur: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    cur_off, cur_gm, cur_max = cur
    count = _sum_counts_and_set_write_ptrs(
        counts_refs, write_ptr_refs, local_group, cur_off
    )
    gm_group_ref[cur_gm] = local_group
    gm_offset_ref[cur_gm] = cur_off
    gm_rows_ref[cur_gm] = count
    return cur_off + count, cur_gm + one_i32, jnp.maximum(cur_max, count)

  return _for_each_set_bit(
      mask,
      base_group,
      state,
      _visit_active,
      scope_name="bitmask_step",
  )


def _run_prefix_pass(
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    cfg: config_lib.RouteConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, Callable[[], jax.Array]]:
  """Runs the single-tile prefix scan and returns the multi-tile rebuild fn."""
  spec = cfg.spec
  if cfg.plan.use_bitmask:
    total_local_rows, num_gm, max_count = _prefix_bitmask_fast(
        counts_refs,
        active_mask_refs,
        write_ptr_refs,
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        num_mask_words=spec.num_mask_words,
    )
    rebuild_fn = functools.partial(
        _rebuild_multi_tile_bitmask,
        counts_refs[0],
        active_mask_refs[0],
        write_ptr_refs[0],
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        num_mask_words=spec.num_mask_words,
        tile_m=spec.tile_m,
    )
    return total_local_rows, num_gm, max_count, rebuild_fn

  total_local_rows, num_gm, max_count = _prefix_direct_fast(
      counts_refs,
      write_ptr_refs,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      size_local_groups=spec.size_local_groups,
  )
  rebuild_fn = functools.partial(
      _rebuild_multi_tile_direct,
      counts_refs[0],
      write_ptr_refs[0],
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      size_local_groups=spec.size_local_groups,
      tile_m=spec.tile_m,
  )
  return total_local_rows, num_gm, max_count, rebuild_fn


def _write_tile_sink(
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    *,
    num_gm: jax.Array,
    max_num_gm: int,
) -> None:
  """Zeroes the sink tile entry and records `num_gm`."""
  sink = max_num_gm - 1
  zero = jnp.int32(0)
  gm_group_ref[sink] = zero
  gm_offset_ref[sink] = zero
  gm_rows_ref[sink] = zero
  num_gm_ref[0] = num_gm


@jax.named_scope("prefix_and_build_tiles")
def _prefix_and_build_tiles(
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    *,
    cfg: config_lib.RouteConfig,
) -> jax.Array:
  """Builds expert row offsets and GMM tile schedule tables in SMEM."""
  spec = cfg.spec
  total_local_rows, num_gm, max_count, rebuild_fn = _run_prefix_pass(
      counts_refs,
      active_mask_refs,
      write_ptr_refs,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      cfg=cfg,
  )
  if spec.num_rows > spec.tile_m:
    num_gm = lax.cond(
        max_count > jnp.int32(spec.tile_m),
        rebuild_fn,
        lambda: num_gm,
    )
  _write_tile_sink(
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      num_gm_ref,
      num_gm=num_gm,
      max_num_gm=spec.max_num_gm,
  )
  return total_local_rows


@jax.named_scope("zero_index_tail")
def _zero_index_tail(
    gather_ref: hijax.TransformedRef,
    scatter_ref: hijax.TransformedRef,
    num_local_rows: jax.Array,
    *,
    tail_count: int,
    buf_len: int,
) -> None:
  """Zeroes trailing entries after `num_local_rows` before scatter writes."""
  zero = jnp.int32(0)
  last_idx = jnp.int32(buf_len - 1)

  def _zero_one(offset: jax.Array | int) -> None:
    idx = jnp.minimum(num_local_rows + offset, last_idx)
    gather_ref[idx] = zero
    scatter_ref[idx] = zero

  _for_each_unrolled(
      tail_count,
      _zero_one,
      static_limit=64,
      unroll=16,
      scope_name="zero_tail_block",
  )


def _scatter_token_k(scatter_k: _ScatterKFn, *, topk: int) -> None:
  """Iterates over `k` slots using static unrolling for small `topk`."""
  if topk <= 16:
    for k in range(topk):
      scatter_k(k)
    return
  lax.fori_loop(0, topk, lambda k, _: scatter_k(k), None)


def _scatter_token_blocks(
    scatter_bank: _ScatterBankFn,
    *,
    num_tokens: int,
    topk: int,
) -> None:
  """Unrolls single-bank scatter over multi-token blocks."""
  tokens_per_blk = max(1, 16 // topk)
  full_blks = num_tokens // tokens_per_blk

  @jax.named_scope("scatter_token_block")
  def _tok_blk(blk_idx: jax.Array, _: None) -> None:
    base_token = blk_idx * tokens_per_blk
    for token_offset in range(tokens_per_blk):
      token_idx = base_token + token_offset
      base_row = token_idx * topk
      _scatter_token_k(
          lambda k, tok=token_idx, row=base_row: scatter_bank(0, tok, row + k),
          topk=topk,
      )

  lax.fori_loop(0, full_blks, _tok_blk, None)
  for token_idx in range(full_blks * tokens_per_blk, num_tokens):
    token_i32 = jnp.int32(token_idx)
    base_row_i32 = jnp.int32(token_idx * topk)
    _scatter_token_k(
        lambda k, tok=token_i32, row=base_row_i32: scatter_bank(
            0, tok, row + k
        ),
        topk=topk,
    )


def _scatter_single_bank(
    scatter_bank: _ScatterBankFn,
    *,
    num_tokens: int,
    topk: int,
) -> None:
  """Scatters rows into a single SMEM bank."""
  num_rows = num_tokens * topk
  if num_rows <= 64:
    for row_idx in range(num_rows):
      scatter_bank(0, jnp.int32(row_idx // topk), jnp.int32(row_idx))
    return
  _scatter_token_blocks(scatter_bank, num_tokens=num_tokens, topk=topk)


@jax.named_scope("scatter_token_block")
def _scatter_interleaved_token(
    token_offset: jax.Array | int,
    _: None,
    *,
    scatter_bank: _ScatterBankFn,
    q_tokens: int,
    topk: int,
    num_banks: int,
) -> None:
  """Scatters one token per bank across all `num_banks` partitions."""
  q_rows = q_tokens * topk
  base_row = token_offset * topk

  def _scatter_k(k: jax.Array | int) -> None:
    for bank_idx in range(num_banks):
      scatter_bank(
          bank_idx,
          token_offset + bank_idx * q_tokens,
          base_row + bank_idx * q_rows + k,
      )

  _scatter_token_k(_scatter_k, topk=topk)


def _scatter_remainder_token(
    token_idx: int,
    *,
    scatter_bank: _ScatterBankFn,
    bank_idx: int,
    topk: int,
) -> None:
  """Scatters one remainder token into `bank_idx`."""
  token_i32 = jnp.int32(token_idx)
  base_row = jnp.int32(token_idx * topk)

  def _scatter_k(k: jax.Array | int) -> None:
    scatter_bank(bank_idx, token_i32, base_row + k)

  _scatter_token_k(_scatter_k, topk=topk)


def _scatter_multi_bank(
    scatter_bank: _ScatterBankFn,
    *,
    num_tokens: int,
    topk: int,
    num_banks: int,
) -> None:
  """Scatters contiguous token partitions interleaved across banks."""
  q_tokens = num_tokens // num_banks
  step_fn = functools.partial(
      _scatter_interleaved_token,
      scatter_bank=scatter_bank,
      q_tokens=q_tokens,
      topk=topk,
      num_banks=num_banks,
  )
  if q_tokens <= 4:
    for token_offset in range(q_tokens):
      step_fn(jnp.int32(token_offset), None)
  else:
    lax.fori_loop(0, q_tokens, step_fn, None)
  for token_idx in range(num_banks * q_tokens, num_tokens):
    _scatter_remainder_token(
        token_idx, scatter_bank=scatter_bank, bank_idx=num_banks - 1, topk=topk
    )


@jax.named_scope("scatter_local_indices")
def _scatter_local_indices(
    topk_ref: hijax.TransformedRef,
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    gather_ref: hijax.TransformedRef,
    scatter_ref: hijax.TransformedRef,
    group_start: jax.Array,
    *,
    num_tokens: int,
    topk: int,
    size_local_groups: int,
    buf_len: int,
    is_sharded: bool,
) -> None:
  """Branchlessly scatters token and flat row indices into sorted positions."""
  limit_u32 = jnp.uint32(size_local_groups)
  sink_slot = jnp.int32(size_local_groups)
  sink_dst = jnp.int32(buf_len - 1)
  one_i32 = jnp.int32(1)

  zero_i32 = jnp.int32(0)
  for write_ptr_ref in write_ptr_refs:
    write_ptr_ref[sink_slot] = zero_i32

  def _scatter_bank(
      bank_idx: int, token_idx: jax.Array | int, row_idx: jax.Array | int
  ) -> None:
    group_idx = topk_ref[row_idx]
    local_group = group_idx - group_start if is_sharded else group_idx
    is_local = local_group.astype(jnp.uint32) < limit_u32
    slot = jnp.where(is_local, local_group, sink_slot)
    write_ptr_ref = write_ptr_refs[bank_idx]
    dst = write_ptr_ref[slot]
    write_ptr_ref[slot] = dst + one_i32
    safe_dst = jnp.where(is_local, dst, sink_dst)
    gather_ref[safe_dst] = token_idx
    scatter_ref[safe_dst] = row_idx

  if len(write_ptr_refs) > 1:
    _scatter_multi_bank(
        _scatter_bank,
        num_tokens=num_tokens,
        topk=topk,
        num_banks=len(write_ptr_refs),
    )
    return
  _scatter_single_bank(_scatter_bank, num_tokens=num_tokens, topk=topk)


def _tc_route_core(
    topk_ref: hijax.TransformedRef,
    group_offset_ref: hijax.TransformedRef,
    gather_smem_ref: hijax.TransformedRef,
    scatter_smem_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    counts_refs: tuple[hijax.TransformedRef, ...],
    active_mask_refs: tuple[hijax.TransformedRef, ...],
    write_ptr_refs: tuple[hijax.TransformedRef, ...],
    *,
    cfg: config_lib.RouteConfig,
) -> None:
  """Executes counting sort and tile-metadata generation in SMEM."""
  spec = cfg.spec
  group_start = group_offset_ref[0]
  with jax.named_scope("zero_counts"):
    _zero_smem_banks(counts_refs, spec.size_local_groups + 1)
  if cfg.plan.use_bitmask:
    with jax.named_scope("zero_active_mask"):
      _zero_smem_banks(
          active_mask_refs,
          spec.num_mask_words + 1,
          dtype=jnp.dtype(jnp.uint32),
      )
  _count_local_experts(
      topk_ref,
      counts_refs,
      active_mask_refs,
      group_start,
      num_tokens=spec.num_tokens,
      topk=spec.topk,
      size_local_groups=spec.size_local_groups,
      num_mask_words=spec.num_mask_words,
      is_sharded=spec.is_sharded,
      use_bitmask=cfg.plan.use_bitmask,
  )
  num_local_rows = _prefix_and_build_tiles(
      counts_refs,
      active_mask_refs,
      write_ptr_refs,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      num_gm_ref,
      cfg=cfg,
  )
  _zero_index_tail(
      gather_smem_ref,
      scatter_smem_ref,
      num_local_rows,
      tail_count=min(spec.tile_m, spec.num_rows),
      buf_len=spec.num_rows,
  )
  _scatter_local_indices(
      topk_ref,
      write_ptr_refs,
      gather_smem_ref,
      scatter_smem_ref,
      group_start,
      num_tokens=spec.num_tokens,
      topk=spec.topk,
      size_local_groups=spec.size_local_groups,
      buf_len=spec.num_rows,
      is_sharded=spec.is_sharded,
  )

  # Non-local rows scatter into `buf_len - 1`; restore its safety zero whenever
  # that slot is unused by local rows.
  is_full = num_local_rows == jnp.int32(spec.num_rows)
  last = spec.num_rows - 1
  zero = jnp.int32(0)
  gather_smem_ref[last] = jnp.where(is_full, gather_smem_ref[last], zero)
  scatter_smem_ref[last] = jnp.where(is_full, scatter_smem_ref[last], zero)


def _run_xla_route(
    topk_indices: jax.Array,
    cfg: config_lib.RouteConfig,
) -> RoutingResult[jax.Array]:
  """Runs the XLA sort_key_val + one_hot path."""
  spec = cfg.spec
  topk_flat = topk_indices.reshape(-1).astype(jnp.int32)
  row_group, argsort_indices = lax.sort_key_val(
      topk_flat,
      jnp.arange(topk_flat.size, dtype=jnp.int32),
      is_stable=True,
  )
  group_sizes = jax.nn.one_hot(
      topk_flat, spec.num_global_groups, dtype=jnp.int32
  ).sum(axis=0)
  return RoutingResult(
      gather=arg.RoutingWrapper.create(argsort_indices // spec.topk),
      scatter=arg.RoutingWrapper.create(
          argsort_indices, remote_axis=spec.remote_axis
      ),
      tile_metadata=None,
      group_sizes=group_sizes,
      row_group=row_group,
  )


def _run_tc_smem_route(
    topk_indices: jax.Array,
    group_offset: jax.Array,
    cfg: config_lib.RouteConfig,
) -> RoutingResult[jax.Array]:
  """Launches the TC SMEM counting sort + tile-metadata kernel."""
  spec = cfg.spec
  # TODO: XLA currently stages `topk_indices` synchronously into SMEM on
  # kernel entry because JAX skips SMEM in `input_memory_space_colors`. Revisit
  # once XLA/JAX supports hoisting and overlapping SMEM input copies.
  topk_smem = pltpu.with_memory_space_constraint(
      topk_indices.reshape(-1).astype(jnp.int32), pltpu.SMEM
  )
  offset_smem = pltpu.with_memory_space_constraint(
      group_offset.reshape((1,)).astype(jnp.int32), pltpu.SMEM
  )
  idx_out_type = pltpu.SMEM((spec.num_rows,), jnp.int32)
  tile_out_types = (
      pltpu.SMEM((spec.max_num_gm,), jnp.int32),
      pltpu.SMEM((spec.max_num_gm,), jnp.int32),
      pltpu.SMEM((spec.max_num_gm,), jnp.int32),
      pltpu.SMEM((1,), jnp.int32),
  )
  counts_types = tuple(
      pltpu.SMEM((spec.size_local_groups + 1,), jnp.int32)
      for _ in range(cfg.plan.num_banks)
  )
  if cfg.plan.use_bitmask:
    mask_types = tuple(
        pltpu.SMEM((spec.num_mask_words + 1,), jnp.uint32)
        for _ in range(cfg.plan.num_banks)
    )
  else:
    mask_types = ()
  write_ptr_types = tuple(
      pltpu.SMEM((spec.size_local_groups + 1,), jnp.int32)
      for _ in range(cfg.plan.num_banks)
  )
  scratch_types = (counts_types, mask_types, write_ptr_types)

  gather_idx, scatter_idx, gm_group, gm_offset, gm_rows, num_gm = pl.kernel(
      functools.partial(_tc_route_core, cfg=cfg),
      mesh=pltpu.TensorCoreMesh(
          axis_name="core", num_cores=cfg.tpu_info.num_cores
      ),
      out_type=(idx_out_type, idx_out_type, *tile_out_types),
      scratch_types=scratch_types,
      compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
      name=cfg.kernel_name,
  )(topk_smem, offset_smem)

  return RoutingResult(
      gather=arg.RoutingWrapper.create(gather_idx),
      scatter=arg.RoutingWrapper.create(
          scatter_idx, remote_axis=spec.remote_axis
      ),
      tile_metadata=arg.TileMetadataWrapper.create(
          gm_id_to_group_id=gm_group,
          gm_id_to_m_offset=gm_offset,
          gm_id_to_num_rows=gm_rows,
          num_gm=num_gm,
          num_rows=spec.num_rows,
          num_global_groups=spec.num_global_groups,
          size_local_groups=spec.size_local_groups,
          tile_m=spec.tile_m,
      ),
  )


@jax.jit(
    static_argnames=(
        "num_global_groups",
        "size_local_groups",
        "tile_m",
        "remote_axis",
        "plan",
    )
)
def routing_sort(
    topk_indices: jax.Array,
    *,
    num_global_groups: int,
    size_local_groups: int,
    tile_m: int,
    group_offset: jax.Array | None = None,
    remote_axis: tensor_spec.AxisSpec = None,
    plan: plan_lib.RoutePlan | plan_lib.ResolvedRoutePlan | None = None,
) -> RoutingResult[jax.Array]:
  """Sorts top-k expert assignments and builds GMM routing metadata.

  Args:
    topk_indices: Selected global expert indices `[num_tokens, topk]`.
    num_global_groups: Total number of experts across all EP shards.
    size_local_groups: Number of experts owned by this shard.
    tile_m: Row tile size used by the downstream `routing_gmm` call.
    group_offset: Starting global expert index for this shard `[1]`. Defaults to
      `[0]`.
    remote_axis: Optional mesh axis name(s) for remote EP scatter.
    plan: Optional execution plan selecting the backend routing method.

  Returns:
    `RoutingResult` holding `gather`, `scatter`, and either `tile_metadata`
    (for kernel-precomputed backends) or `group_sizes` + `row_group` (for XLA).
  """
  if topk_indices.ndim != 2:
    raise ValueError(
        f"Expected 2D topk_indices (num_tokens, topk), got {topk_indices.shape}"
    )
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  else:
    if group_offset.size != 1:
      raise ValueError(
          "group_offset must contain a single element, got shape"
          f" {group_offset.shape}."
      )
    group_offset = group_offset.reshape((1,))
  num_tokens, topk = topk_indices.shape
  route_spec = spec_lib.RouteSpec.create(
      num_tokens=num_tokens,
      topk=topk,
      num_global_groups=num_global_groups,
      size_local_groups=size_local_groups,
      tile_m=tile_m,
      remote_axis=remote_axis,
  )
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  resolved_plan = plan_lib.ResolvedRoutePlan.create(
      plan, spec=route_spec, tpu_info=tpu_info
  )
  cfg = config_lib.RouteConfig(
      spec=route_spec, plan=resolved_plan, tpu_info=tpu_info
  )

  match cfg.plan.method:
    case plan_lib.RouteMethod.TC_SMEM:
      return _run_tc_smem_route(topk_indices, group_offset, cfg)
    case plan_lib.RouteMethod.XLA:
      return _run_xla_route(topk_indices, cfg)
