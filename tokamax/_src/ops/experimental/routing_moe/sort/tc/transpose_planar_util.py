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
"""Shared TensorCore helpers for VMEM transpose-planar routing sort."""

from collections.abc import Sequence

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util


def default_out_types(
    shapes: Sequence[tuple[int, int]],
) -> tuple[jax.ShapeDtypeStruct, ...]:
  """Builds uncolored (default-memory-space) `int32` specs for `pl.kernel`."""
  return tuple(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes)


def vmem_scratch_types(
    shapes: Sequence[tuple[int, int]],
) -> tuple[pl.MemoryRef, ...]:
  """Builds VMEM `int32` scratch specs for `pl.kernel`."""
  return tuple(pltpu.VMEM(shape, jnp.int32) for shape in shapes)


def compiler_params(
    cfg: config_lib.RoutingSortConfig,
) -> pltpu.CompilerParams | None:
  """Returns Pallas TPU compiler params carrying `vmem_limit_bytes` if set."""
  if cfg.plan.vmem_limit_bytes is None:
    return None
  return pltpu.CompilerParams(vmem_limit_bytes=cfg.plan.vmem_limit_bytes)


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


def pack_active_keys(
    raw_keys: jax.Array,
    pos: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Packs active clamped keys as `(key << pos_bits) | pos` and pads tail."""
  sanitized = sort_util.clamp_routing_keys(raw_keys, cfg.spec.num_experts)
  packed = (sanitized << jnp.int32(cfg.spec.pos_bits)) | pos
  return jnp.where(
      pos < jnp.int32(cfg.spec.num_rows), packed, jnp.int32(cfg.tp_pad_i32)
  )


def unpack_tp_outputs(
    outputs: Sequence[jax.Array],
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Extracts `(row_group, order, group_sizes)` from transpose-planar tiles."""
  num_rows = cfg.spec.num_rows
  order = outputs[0].reshape((-1,))[:num_rows]
  row_group = (
      outputs[1].reshape((-1,))[:num_rows] if cfg.spec.need_row_group else None
  )
  return row_group, order, sort_util.compute_one_hot_histogram(keys, cfg)


def merge_exchange_pair_indices(
    pair_idx: int | jax.Array,
    p: int,
    d: int,
    r: int,
) -> tuple[jax.Array, jax.Array]:
  """Maps `pair_idx` (`0..num_pairs-1`) to `(i0, i0 + d)` (`(i0 & p) == r`)."""
  shift = p.bit_length() - 1
  idx = jnp.int32(pair_idx)
  low = idx & jnp.int32(p - 1)
  high = lax.shift_left(
      lax.shift_right_logical(idx, jnp.int32(shift)),
      jnp.int32(shift + 1),
  )
  i0 = high | jnp.int32(r) | low
  return i0, i0 + jnp.int32(d)


def _transpose_8x8_sublanes(blocks_8: Sequence[jax.Array]) -> list[jax.Array]:
  """Swaps VREG index `0..7` with sublane `0..7` across 8 `(8, 128)` VREGs."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cur = list(blocks_8)
  for stride in (1, 2, 4):
    perm = rows ^ jnp.int32(stride)
    keep = (rows & jnp.int32(stride)) == 0
    nxt = list(cur)
    for base in range(0, 8, 2 * stride):
      for off in range(stride):
        q0, q1 = base + off, base + off + stride
        p0 = jnp.take_along_axis(
            cur[q1], perm, axis=0, mode="promise_in_bounds"
        )
        p1 = jnp.take_along_axis(
            cur[q0], perm, axis=0, mode="promise_in_bounds"
        )
        nxt[q0] = jnp.where(keep, cur[q0], p0)
        nxt[q1] = jnp.where(keep, p1, cur[q1])
    cur = nxt
  return cur


def _sort_8_planes(planes_8: Sequence[jax.Array]) -> list[jax.Array]:
  """Sorts 8 `(8, 128)` VREGs across plane index `0..7` (19 comparators)."""
  planes = list(planes_8)
  stages = (
      ((0, 2), (1, 3), (4, 6), (5, 7)),
      ((0, 4), (1, 5), (2, 6), (3, 7)),
      ((0, 1), (2, 3), (4, 5), (6, 7)),
      ((2, 4), (3, 5)),
      ((1, 4), (3, 6)),
      ((1, 2), (3, 4), (5, 6)),
  )
  for stage in stages:
    for i, j in stage:
      planes[i], planes[j] = (
          jnp.minimum(planes[i], planes[j]),
          jnp.maximum(planes[i], planes[j]),
      )
  return planes


def _sort_16_planes(planes_16: Sequence[jax.Array]) -> list[jax.Array]:
  """Sorts 16 `(8, 128)` VREGs across plane index `0..15` (63 comparators)."""
  planes = _sort_8_planes(planes_16[:8]) + _sort_8_planes(planes_16[8:])
  merge_stages = (
      ((0, 8), (1, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14), (7, 15)),
      ((4, 8), (5, 9), (6, 10), (7, 11)),
      ((2, 4), (3, 5), (6, 8), (7, 9), (10, 12), (11, 13)),
      ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14)),
  )
  for stage in merge_stages:
    for i, j in stage:
      planes[i], planes[j] = (
          jnp.minimum(planes[i], planes[j]),
          jnp.maximum(planes[i], planes[j]),
      )
  return planes


def _sublane_swap(
    block: jax.Array, perm_r: jax.Array, want_max: jax.Array
) -> jax.Array:
  """Compare-exchanges `block` against its sublane permutation `perm_r`."""
  partner = jnp.take_along_axis(
      block, perm_r, axis=0, mode="promise_in_bounds"
  )
  return jnp.where(
      want_max, jnp.maximum(block, partner), jnp.minimum(block, partner)
  )


def _clean_vertical_sublanes(
    planes: Sequence[jax.Array],
    *,
    desc_planes: Sequence[bool] | None = None,
    desc_cols: jax.Array | None = None,
) -> list[jax.Array]:
  """Cleans bitonic 8-sublane runs (`axis=0`) within each VREG."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  out = list(planes)
  for d in (4, 2, 1):
    perm_r = rows ^ jnp.int32(d)
    is_hi = (rows & jnp.int32(d)) != 0
    if desc_cols is not None:
      want_max = is_hi ^ desc_cols
      out = [_sublane_swap(p, perm_r, want_max) for p in out]
    elif desc_planes is not None:
      inv_hi = ~is_hi
      out = [
          _sublane_swap(p, perm_r, inv_hi if is_desc else is_hi)
          for p, is_desc in zip(out, desc_planes, strict=True)
      ]
    else:
      out = [_sublane_swap(p, perm_r, is_hi) for p in out]
  return out


def _clean_vertical_128(
    planes_16: Sequence[jax.Array],
    *,
    desc_cols: jax.Array | None = None,
) -> list[jax.Array]:
  """Cleans a 128-element vertical bitonic run across 16 `(8, 128)` planes."""
  planes = list(planes_16)
  for half in (8, 4, 2, 1):
    next_p = list(planes)
    for base in range(0, 16, 2 * half):
      for off in range(half):
        i0, i1 = base + off, base + off + half
        lo = jnp.minimum(planes[i0], planes[i1])
        hi = jnp.maximum(planes[i0], planes[i1])
        if desc_cols is not None:
          next_p[i0] = jnp.where(desc_cols, hi, lo)
          next_p[i1] = jnp.where(desc_cols, lo, hi)
        else:
          next_p[i0], next_p[i1] = lo, hi
    planes = next_p
  return _clean_vertical_sublanes(planes, desc_cols=desc_cols)


def _clean_16_blocks_transposed(
    blocks_16: Sequence[jax.Array],
    *,
    desc_cols: jax.Array | None = None,
) -> list[jax.Array]:
  """Transposes 16 `(8, 128)` blocks, cleans columns, and transposes back."""
  t_col = jnp.transpose(jnp.concatenate(blocks_16, axis=0), (1, 0))
  planes = _clean_vertical_128(
      [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)],
      desc_cols=desc_cols,
  )
  tile_cur = jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))
  return [tile_cur[m * 8 : (m + 1) * 8, :] for m in range(16)]


def _compare_range_16(
    blocks: Sequence[jax.Array],
    next_b: list[jax.Array],
    start: int,
    stop: int,
    half: int,
    *,
    descending: bool,
) -> None:
  """Runs bitonic compare-exchange with stride `half` over `[start, stop)`."""
  for base in range(start, stop, 2 * half):
    for off in range(half):
      i0, i1 = base + off, base + off + half
      lo = jnp.minimum(blocks[i0], blocks[i1])
      hi = jnp.maximum(blocks[i0], blocks[i1])
      next_b[i0] = hi if descending else lo
      next_b[i1] = lo if descending else hi


def _bitonic_compare_16_blocks(
    blocks_16: Sequence[jax.Array],
    halves: Sequence[int],
    *,
    desc_group_bit: int | None = None,
) -> list[jax.Array]:
  """Runs bitonic compare-exchange across 16 VREGs for the given `halves`."""
  blocks = list(blocks_16)
  for half in halves:
    next_b = list(blocks)
    if desc_group_bit is None:
      _compare_range_16(blocks, next_b, 0, 16, half, descending=False)
    else:
      for grp in range(0, 16, 2 * desc_group_bit):
        mid = grp + desc_group_bit
        _compare_range_16(blocks, next_b, grp, mid, half, descending=False)
        _compare_range_16(
            blocks, next_b, mid, mid + desc_group_bit, half, descending=True
        )
    blocks = next_b
  return blocks


def _sort_128_columns_vertical(
    planes_16: Sequence[jax.Array],
    *,
    desc_cols: jax.Array | None = None,
) -> list[jax.Array]:
  """Sorts 128 independent 128-element columns vertically."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  planes = _sort_16_planes(planes_16)
  odd_sublane = (rows & jnp.int32(1)) != 0
  for k in range(8):
    p0, p1 = planes[k], planes[15 - k]
    planes[k] = jnp.where(odd_sublane, p1, p0)
    planes[15 - k] = jnp.where(odd_sublane, p0, p1)

  lo_t = _transpose_8x8_sublanes(planes[:8])
  hi_t = _transpose_8x8_sublanes(planes[8:])
  planes = []
  for p0, p1 in zip(lo_t, hi_t, strict=True):
    planes.extend((p0, p1))

  for group_bit, halves in ((4, (2, 1)), (8, (4, 2, 1))):
    planes = _bitonic_compare_16_blocks(
        planes, halves, desc_group_bit=group_bit
    )
    desc_planes = ((False,) * group_bit + (True,) * group_bit) * (
        8 // group_bit
    )
    planes = _clean_vertical_sublanes(planes, desc_planes=desc_planes)

  return _clean_vertical_128(planes, desc_cols=desc_cols)


def _sort_16x1k_leaves(
    tile_128x128: jax.Array,
    *,
    odd_blocks_descending: bool,
    sublanes: int,
) -> list[jax.Array]:
  """Sorts all 16 independent `(8, 128)` blocks of a `(128, 128)` tile."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = lax.broadcasted_iota(jnp.int32, (8, 128), 1)

  t_col = jnp.transpose(tile_128x128, (1, 0))
  planes = _sort_128_columns_vertical(
      [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)],
      desc_cols=(cols & jnp.int32(1)) != 0,
  )
  tile_cur = jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))
  blocks = [tile_cur[m * 8 : (m + 1) * 8, :] for m in range(16)]

  for stage_r in range(2):
    group_bit = jnp.int32(2 << stage_r)
    desc_sub = (rows & group_bit) != 0
    for sub_r in range(stage_r, -1, -1):
      d_r = jnp.int32(1 << sub_r)
      perm_r = rows ^ d_r
      want_max = ((rows & d_r) != 0) ^ desc_sub
      blocks = [_sublane_swap(b, perm_r, want_max) for b in blocks]
    blocks = _clean_16_blocks_transposed(
        blocks, desc_cols=(cols & group_bit) != 0
    )

  for sub_r in (2, 1, 0):
    d_r = jnp.int32(1 << sub_r)
    perm_r = rows ^ d_r
    is_hi_r = (rows & d_r) != 0
    odd_want_max = (~is_hi_r) if odd_blocks_descending else is_hi_r
    for pair in range(0, 16, 2):
      blocks[pair] = _sublane_swap(blocks[pair], perm_r, is_hi_r)
      blocks[pair + 1] = _sublane_swap(blocks[pair + 1], perm_r, odd_want_max)

  odd_blk_bit = jnp.int32(sublanes)
  desc_c_mask = ((cols & odd_blk_bit) != 0) if odd_blocks_descending else None
  return _clean_16_blocks_transposed(blocks, desc_cols=desc_c_mask)


def _merge_16k_block_runs_stage(
    blocks_16: Sequence[jax.Array],
    stage_idx: int,
    *,
    is_last_stage: bool,
    sublanes: int,
) -> list[jax.Array]:
  """Merges bitonic pairs of `1 << stage_idx` blocks inside a 16K tile."""
  cols = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  desc_bit = None if is_last_stage else (2 << stage_idx)
  blocks = _bitonic_compare_16_blocks(
      blocks_16,
      [1 << sub_m for sub_m in range(stage_idx, -1, -1)],
      desc_group_bit=desc_bit,
  )
  desc_planes = (
      None
      if desc_bit is None
      else ((False,) * desc_bit + (True,) * desc_bit) * (8 // desc_bit)
  )
  blocks = _clean_vertical_sublanes(blocks, desc_planes=desc_planes)
  col_bit = jnp.int32((2 * sublanes) << stage_idx)
  desc_cols = None if is_last_stage else ((cols & col_bit) != 0)
  return _clean_16_blocks_transposed(blocks, desc_cols=desc_cols)


def _reverse_16k_tile(tile_128x128: jax.Array) -> jax.Array:
  """Reverses all 16,384 elements of a `(128, 128)` tile without lane shifts."""
  rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  rev_rows = jnp.int32(7) - rows
  blocks = [
      jnp.take_along_axis(
          tile_128x128[(15 - m) * 8 : (16 - m) * 8, :],
          rev_rows,
          axis=0,
          mode="promise_in_bounds",
      )
      for m in range(16)
  ]
  t_col = jnp.transpose(jnp.concatenate(blocks, axis=0), (1, 0))
  planes = [
      jnp.take_along_axis(
          t_col[(15 - k) * 8 : (16 - k) * 8, :],
          rev_rows,
          axis=0,
          mode="promise_in_bounds",
      )
      for k in range(16)
  ]
  return jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))


def tp_sort_16k_tile(
    tile: jax.Array,
    *,
    num_merge_stages: int,
    has_merge_stages: bool,
    sublanes: int,
) -> jax.Array:
  """Sorts a `(128, 128)` tile into `1 << num_merge_stages`-block runs."""
  blocks = _sort_16x1k_leaves(
      tile, odd_blocks_descending=has_merge_stages, sublanes=sublanes
  )
  if has_merge_stages:
    for stage_idx in range(num_merge_stages - 1):
      blocks = _merge_16k_block_runs_stage(
          blocks, stage_idx, is_last_stage=False, sublanes=sublanes
      )
    blocks = _merge_16k_block_runs_stage(
        blocks, num_merge_stages - 1, is_last_stage=True, sublanes=sublanes
    )
  return jnp.concatenate(blocks, axis=0)


def tp_merge_2x16k_sorted_pair(
    tile_a: jax.Array,
    tile_b: jax.Array,
    *,
    sublanes: int,
) -> tuple[jax.Array, jax.Array]:
  """Merges two sorted `(128, 128)` 16K tiles into an ascending 32K pair."""
  tile_b_rev = _reverse_16k_tile(tile_b)
  lo_tile = jnp.minimum(tile_a, tile_b_rev)
  hi_tile = jnp.maximum(tile_a, tile_b_rev)
  lo_blocks = [lo_tile[m * 8 : (m + 1) * 8, :] for m in range(16)]
  hi_blocks = [hi_tile[m * 8 : (m + 1) * 8, :] for m in range(16)]
  merged_lo = _merge_16k_block_runs_stage(
      lo_blocks, 3, is_last_stage=True, sublanes=sublanes
  )
  merged_hi = _merge_16k_block_runs_stage(
      hi_blocks, 3, is_last_stage=True, sublanes=sublanes
  )
  return (
      jnp.concatenate(merged_lo, axis=0),
      jnp.concatenate(merged_hi, axis=0),
  )
