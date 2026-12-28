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
"""Shared TensorCore helpers for all-pairs routing sort and fused histogram."""

from collections.abc import MutableSequence, Sequence

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util


def hbm_out_types(
    shapes: Sequence[tuple[int, int]],
) -> tuple[jax.ShapeDtypeStruct, ...]:
  """Builds default HBM `int32` output specs for `pl.kernel`."""
  return tuple(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes)


def vmem_out_types(
    shapes: Sequence[tuple[int, int]],
) -> tuple[pl.MemoryRef, ...]:
  """Builds VMEM `int32` scratch specs for `pl.kernel`."""
  return tuple(pltpu.VMEM(shape, jnp.int32) for shape in shapes)


def copy_outputs_to_hbm(
    out_vmem_refs: Sequence[hijax.TransformedRef],
    out_hbm_refs: Sequence[hijax.TransformedRef],
    dma_sem: hijax.TransformedRef,
) -> None:
  """Copies populated VMEM output tiles to HBM using overlapped DMAs."""
  copies = [
      pltpu.async_copy(src, dst, dma_sem)
      for src, dst in zip(out_vmem_refs, out_hbm_refs, strict=True)
  ]
  for copy in copies:
    copy.wait()


def unpack_all_pairs_outputs(
    outputs: Sequence[jax.Array],
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Extracts `(row_group, order, group_sizes)` from all-pairs outputs."""
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  padded_rows = cfg.all_pairs_padded_rows
  idx = 0
  order = outputs[idx].reshape((padded_rows,))[:num_rows]
  idx += 1
  row_group = None
  if emit_row_group:
    row_group = outputs[idx].reshape((padded_rows,))[:num_rows]
    idx += 1
  if cfg.fuse_histogram:
    group_sizes = outputs[idx].reshape((-1,))[:num_experts]
  else:
    group_sizes = sort_util.compute_one_hot_histogram(keys, cfg)
  return row_group, order, group_sizes


def bcast_row_8x128(arr_8x128: jax.Array, row_idx: int) -> jax.Array:
  """Replicates sublane `row_idx` (`0..7`) across all 8 rows of `(8, 128)`."""
  return jnp.take_along_axis(
      arr_8x128,
      jnp.full((8, 128), row_idx, dtype=jnp.int32),
      axis=0,
      mode="promise_in_bounds",
  )


def _vpu_sum_16_vregs(matrix_128x128: jax.Array) -> jax.Array:
  """Sums 16 `(8, 128)` slices of a `(128, 128)` `int32` tile into one VREG."""
  vregs = [matrix_128x128[v * 8 : (v + 1) * 8, :] for v in range(16)]
  for _ in range(4):
    vregs = [vregs[i] + vregs[i + 1] for i in range(0, len(vregs), 2)]
  return vregs[0]


def _vpu_reduce_sublanes_8x128(vreg_8x128: jax.Array) -> jax.Array:
  """Sums all 8 sublanes of `(8, 128)` and replicates the sum in every row."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  acc = vreg_8x128
  for bit in (4, 2, 1):
    acc = acc + jnp.take_along_axis(
        acc, rows ^ jnp.int32(bit), axis=0, mode="promise_in_bounds"
    )
  return acc


def mxu_histogram_row(
    keys_row: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts for one replicated 128-key row."""
  lanes = cfg.all_pairs_lanes
  lane_bits = cfg.all_pairs_lane_bits
  num_experts = cfg.spec.num_experts
  num_sublanes = cfg.fused_hist_sublanes
  rows = lax.broadcasted_iota(jnp.int32, (num_sublanes, lanes), 0)
  iota_row = lax.broadcasted_iota(jnp.int32, (lanes, lanes), 1)
  valid = (keys_row >= jnp.int32(0)) & (keys_row < jnp.int32(num_experts))
  hi = jnp.where(
      valid,
      lax.shift_right_logical(keys_row, jnp.int32(lane_bits)),
      jnp.int32(-1),
  )
  lo_tiled = jnp.tile(
      keys_row & jnp.int32(lanes - 1), (lanes // num_sublanes, 1)
  )
  lo_col = jnp.transpose(lo_tiled, (1, 0))
  lhs = (hi == rows).astype(jnp.bfloat16)
  rhs = (lo_col == iota_row).astype(jnp.bfloat16)
  return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32).astype(jnp.int32)


def _merge_and_unpack_byte_packed_halves(
    packed_lo: jax.Array,
    packed_hi: jax.Array | None,
) -> jax.Array:
  """Combines 4-row byte-packed `(8, 128)` halves and unpacks each row byte."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  if packed_hi is None:
    packed_merged = jnp.where(rows < 4, packed_lo, jnp.int32(0))
  else:
    packed_merged = jnp.where(rows < 4, packed_lo, packed_hi)
  for bit in (2, 1):
    packed_merged = packed_merged + jnp.take_along_axis(
        packed_merged, rows ^ jnp.int32(bit), axis=0, mode="promise_in_bounds"
    )
  return lax.shift_right_logical(
      packed_merged, (rows & jnp.int32(3)) << jnp.int32(3)
  ) & jnp.int32(0xFF)


def _compute_symmetric_multi_row_ranks(
    bcast_rows: Sequence[jax.Array],
) -> list[jax.Array]:
  """Computes global ascending stable ranks across `bcast_rows` via symmetry."""
  num_active_rows = len(bcast_rows)
  iota_col = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  iota_row = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  strict_upper = iota_col < iota_row

  partial_vregs: list[jax.Array] = []
  for s in range(num_active_rows):
    k_row_s = jnp.tile(bcast_rows[s], (16, 1))
    k_col_s = jnp.transpose(k_row_s, (1, 0))
    upper_sum_s: jax.Array | None = None

    for r in range(s):
      k_row_r = jnp.tile(bcast_rows[r], (16, 1))
      cmp_sr = (k_col_s < k_row_r).astype(jnp.int32)
      upper_sum_s = cmp_sr if upper_sum_s is None else (upper_sum_s + cmp_sr)
      partial_vregs[r] = partial_vregs[r] + _vpu_sum_16_vregs(cmp_sr)

    cmp_ss = ((k_col_s < k_row_s) | ((k_col_s == k_row_s) & strict_upper))
    cmp_ss = cmp_ss.astype(jnp.int32)
    if upper_sum_s is not None:
      cmp_ss = cmp_ss - jnp.transpose(upper_sum_s, (1, 0))
    partial_vregs.append(_vpu_sum_16_vregs(cmp_ss))

  return [
      _vpu_reduce_sublanes_8x128(partial_vregs[r]) + jnp.int32(128 * r)
      for r in range(num_active_rows)
  ]


def _pack_half_block_matches(
    target_col: jax.Array,
    shifted_col: jax.Array,
    iota_row: jax.Array,
    perm_rot4: jax.Array,
    half_idx: int,
    *,
    lane_bits: int,
) -> jax.Array:
  """Reduces byte-packed 1-based source columns targeting one 512-slot half."""
  in_half = target_col == (iota_row + jnp.int32(half_idx << lane_bits))
  packed = _vpu_sum_16_vregs(jnp.where(in_half, shifted_col, jnp.int32(0)))
  return packed + jnp.take_along_axis(
      packed, perm_rot4, axis=0, mode="promise_in_bounds"
  )


def _scatter_row_to_block(
    row_bcast: jax.Array,
    packed_lo: jax.Array,
    packed_hi: jax.Array | None,
    existing: jax.Array,
    *,
    overwrite_unconditionally: bool,
) -> jax.Array:
  """Gathers matching lanes from `row_bcast` into one `(8, 128)` block."""
  src_col_plus1 = _merge_and_unpack_byte_packed_halves(packed_lo, packed_hi)
  gathered = jnp.take_along_axis(
      row_bcast,
      jnp.maximum(src_col_plus1 - 1, 0),
      axis=1,
      mode="promise_in_bounds",
  )
  if overwrite_unconditionally:
    return gathered
  return jnp.where(src_col_plus1 > 0, gathered, existing)


def _scatter_row_by_rank_to_blocks(
    row_bcast: jax.Array,
    row_ranks: jax.Array,
    out_blocks: MutableSequence[jax.Array],
    cfg: config_lib.RoutingSortConfig,
    *,
    overwrite_unconditionally: bool,
) -> None:
  """Scatters one replicated 128-element `row_bcast` into `out_blocks`."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols_plus1 = lax.broadcasted_iota(jnp.int32, (8, 128), 1) + 1
  perm_rot4 = rows ^ jnp.int32(4)
  iota_row = lax.broadcasted_iota(jnp.int32, (128, 128), 1)

  # Decompose global rank into (half_block = rank >> 9,
  # sublane_in_half = (rank >> 7) & 3, col = rank & 127).
  target_half_and_col = ((row_ranks >> 9) << 7) | (row_ranks & 127)
  shifted_src_col = cols_plus1 << (((row_ranks >> 7) & 3) << 3)
  target_col = jnp.transpose(jnp.tile(target_half_and_col, (16, 1)), (1, 0))
  shifted_col = jnp.transpose(jnp.tile(shifted_src_col, (16, 1)), (1, 0))

  lane_bits = cfg.all_pairs_lane_bits
  num_full_blocks = cfg.all_pairs_num_full_blocks
  for block_idx in range(num_full_blocks):
    half_idx = 2 * block_idx
    packed_lo = _pack_half_block_matches(
        target_col,
        shifted_col,
        iota_row,
        perm_rot4,
        half_idx,
        lane_bits=lane_bits,
    )
    packed_hi = _pack_half_block_matches(
        target_col,
        shifted_col,
        iota_row,
        perm_rot4,
        half_idx + 1,
        lane_bits=lane_bits,
    )
    out_blocks[block_idx] = _scatter_row_to_block(
        row_bcast,
        packed_lo,
        packed_hi,
        out_blocks[block_idx],
        overwrite_unconditionally=overwrite_unconditionally,
    )

  if cfg.all_pairs_has_trailing_half_block:
    packed_lo = _pack_half_block_matches(
        target_col,
        shifted_col,
        iota_row,
        perm_rot4,
        2 * num_full_blocks,
        lane_bits=lane_bits,
    )
    out_blocks[num_full_blocks] = _scatter_row_to_block(
        row_bcast,
        packed_lo,
        None,
        out_blocks[num_full_blocks],
        overwrite_unconditionally=overwrite_unconditionally,
    )


def sort_multi_block_vpu(
    blocks: Sequence[jax.Array],
    cfg: config_lib.RoutingSortConfig,
    *,
    val_blocks: Sequence[jax.Array] | None = None,
) -> list[jax.Array]:
  """Globally sorts `(8, 128)` `int32` blocks ascending on the VPU."""
  vals = blocks if val_blocks is None else val_blocks
  active_rows = cfg.all_pairs_active_rows
  key_bcast_rows = [
      bcast_row_8x128(blocks[r // 8], r & 7) for r in range(active_rows)
  ]
  if val_blocks is None:
    val_bcast_rows = key_bcast_rows
  else:
    val_bcast_rows = [
        bcast_row_8x128(vals[r // 8], r & 7) for r in range(active_rows)
    ]
  ranks_per_row = _compute_symmetric_multi_row_ranks(key_bcast_rows)

  out_blocks = list(vals)
  if cfg.all_pairs_fills_all_blocks:
    _scatter_row_by_rank_to_blocks(
        val_bcast_rows[0],
        ranks_per_row[0],
        out_blocks,
        cfg,
        overwrite_unconditionally=True,
    )
    remaining_vals = val_bcast_rows[1:]
    remaining_ranks = ranks_per_row[1:]
  else:
    remaining_vals = val_bcast_rows
    remaining_ranks = ranks_per_row

  for row_bcast, rank_r in zip(remaining_vals, remaining_ranks, strict=True):
    _scatter_row_by_rank_to_blocks(
        row_bcast, rank_r, out_blocks, cfg, overwrite_unconditionally=False
    )
  return out_blocks
