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
"""Transpose-planar in-VMEM TPU sort (`N <= 1M`, plus batched `n <= 128`).

Production backend for `implementation="mosaic_tpu_vmem"`, and shared
`16K`–`1M` in-VMEM sorting engine used by out-of-core `hbm_sample_sort`.

Idea in plain terms:
  Horizontal cross-lane shuffles inside a 128-lane TPU register are expensive,
  whereas elementwise `min`/`max` across 16 separate `(8, 128)` registers is
  free of cross-lane traffic. Transpose-planar sorting transposes each
  `(128, 128)` (`16K`-element) tile so 128-element rows stand vertically across
  16 VREGs x 8 sublanes, sorts each column vertically via a 63-comparator plane
  network + `transpose_8x8_sublanes` + vertical bitonic merges, and reuses the
  same transpose-and-clean pattern on each sublane/block merge stage so no
  horizontal cross-lane shuffles are needed.

  Across input sizes, `pallas_transpose_planar_sort_vmem` (and
  `pallas_batched_sort_rows_128_vmem`) dispatches to:
    - Tier 0 (`N <= 1,024`, `(8, 128)` row-wise, or packed 8-row batched
      `n <= 128`): VPU all-pairs rank sort (`all_pairs_sort`), permuting raw
      input bits directly (exact on subnormals and NaN payloads, zero fallback).
    - Tier 1 (`1,024 < N <= 16,384`): Single `(128, 128)` transpose-planar tile
      with active-row DMA and stage pruning (`1..4` merge stages).
    - Tier 2A (`16,384 < N <= 262,144`): Exact Batcher odd-even merge-exchange
      network over `2..16` sorted `16K` tiles in VMEM (zero scratch memory).
    - Tier 2B (`262,144 < N <= 1,048,576`): Pseudorandomly stripes `64K` strata
      across 64 `16K` tiles, routes `2K` quantile slices through super-buckets
      and sub-buckets, and runs an exact converging odd-even seam cleanup.

  Stability & special floats:
    Tiers 1–2B pack 1-word arrival tags `(g_idx << 1) | sign` (`g_idx < 2^20 =
    1M`) into unused `float32` subnormal/NaN gaps
    (`vmem_utils.encode_sortable_i32`). When `is_stable=True` on `float32`, a
    fused `(8, 128)` VMEM detection mask triggers
    `vmem_utils.exact_fallback_sort` iff valid subnormals or non-canonical NaNs
    are present.
"""

from collections.abc import Callable, Sequence
import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import all_pairs_sort
from tokamax._src.ops.experimental.sorting import vmem_utils

# ------------------------------------------------------------------------------
# Part 1: In-VREG (128, 128) 16K Transpose-Planar Primitives
# ------------------------------------------------------------------------------


type _ColumnDescMask = bool | jax.Array | None
type _SublaneDescMask = _ColumnDescMask | Sequence[bool]


def transpose_8x8_sublanes(blocks_8: Sequence[jax.Array]) -> list[jax.Array]:
  """Swaps VREG index `0..7` with sublane `0..7`: `out[u][q, :] = in[q][u, :]`.

  Applies the classic 3-stage (`stride = 1, 2, 4`) butterfly matrix-transpose
  across 8 registers and their 8 sublanes so all 128 SIMD lanes transpose in
  parallel without touching VMEM.

  Args:
    blocks_8: Sequence of 8 `(8, 128)` VREG arrays.

  Returns:
    List of 8 `(8, 128)` VREG arrays transposed between register and sublane.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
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
  # Optimal 6-stage, 19-comparator sorting network for N=8 (Knuth TAOCP Vol. 3,
  # Sec. 5.3.4) applied elementwise across whole VREGs: sorts 1,024 independent
  # 8-element arrays in parallel with zero lane or sublane shuffles.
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


def _clean_vertical_sublanes(
    planes: Sequence[jax.Array],
    *,
    desc_mask: _SublaneDescMask = None,
) -> list[jax.Array]:
  """Cleans bitonic 8-sublane runs (`axis=0`) within each VREG."""
  # `desc_mask` may be `None` (ascending), `bool`, per-plane `Sequence[bool]`,
  # or an `(8, 128)` boolean array selecting descending columns.
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  out = list(planes)
  for d in (4, 2, 1):
    perm_r = rows ^ jnp.int32(d)
    is_hi = (rows & jnp.int32(d)) != 0
    for idx_p, plane in enumerate(out):
      partner = jnp.take_along_axis(
          plane, perm_r, axis=0, mode="promise_in_bounds"
      )
      if desc_mask is None:
        want_max = is_hi
      elif isinstance(desc_mask, bool):
        want_max = (~is_hi) if desc_mask else is_hi
      elif isinstance(desc_mask, Sequence):
        want_max = (~is_hi) if desc_mask[idx_p] else is_hi
      else:
        want_max = is_hi ^ desc_mask
      out[idx_p] = jnp.where(
          want_max, jnp.maximum(plane, partner), jnp.minimum(plane, partner)
      )
  return out


def _clean_vertical_128(
    planes_16: Sequence[jax.Array],
    *,
    desc_mask: _ColumnDescMask = None,
) -> list[jax.Array]:
  """Cleans a 128-element vertical bitonic run across 16 `(8, 128)` planes."""
  planes = list(planes_16)
  for half in (8, 4, 2, 1):
    next_p = list(planes)
    for base in range(0, 16, 2 * half):
      for off in range(half):
        i0, i1 = base + off, base + off + half
        lo, hi = jnp.minimum(planes[i0], planes[i1]), jnp.maximum(
            planes[i0], planes[i1]
        )
        if desc_mask is None:
          next_p[i0], next_p[i1] = lo, hi
        elif isinstance(desc_mask, bool):
          next_p[i0] = hi if desc_mask else lo
          next_p[i1] = lo if desc_mask else hi
        else:
          next_p[i0] = jnp.where(desc_mask, hi, lo)
          next_p[i1] = jnp.where(desc_mask, lo, hi)
    planes = next_p
  return _clean_vertical_sublanes(planes, desc_mask=desc_mask)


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
    for base in range(0, 16, 2 * half):
      desc_b = desc_group_bit is not None and (base & desc_group_bit) != 0
      for off in range(half):
        i0, i1 = base + off, base + off + half
        lo, hi = jnp.minimum(blocks[i0], blocks[i1]), jnp.maximum(
            blocks[i0], blocks[i1]
        )
        next_b[i0] = hi if desc_b else lo
        next_b[i1] = lo if desc_b else hi
    blocks = next_b
  return blocks


def _sort_128_columns_vertical(
    planes_16: Sequence[jax.Array],
    *,
    desc_mask: _ColumnDescMask = None,
) -> list[jax.Array]:
  """Sorts 128 independent 128-element columns vertically with no lane shuffles.

  Args:
    planes_16: Sequence of 16 `(8, 128)` VREG slices of a `(128, 128)` tile.
    desc_mask: Optional boolean or `(8, 128)` mask selecting descending columns,
      or `None` to sort all 128 columns ascending.

  Returns:
    List of 16 `(8, 128)` VREG slices sorted vertically down all 128 rows.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  # Step 1: Sort across the 16 planes within each sublane `0..7`, producing 8
  # sorted 16-element runs per column (strided by 8 rows).
  planes = _sort_16_planes(planes_16)
  # Step 2: Reverse odd sublanes and transpose `(plane, sublane)` in each 8-VREG
  # half so the 8 sorted 16-element runs become contiguous 16-row blocks, with
  # adjacent pairs forming bitonic 32-element sequences.
  odd_sublane = (rows & jnp.int32(1)) != 0
  for k in range(8):
    p0, p1 = planes[k], planes[15 - k]
    planes[k] = jnp.where(odd_sublane, p1, p0)
    planes[15 - k] = jnp.where(odd_sublane, p0, p1)

  lo_t = transpose_8x8_sublanes(planes[:8])
  hi_t = transpose_8x8_sublanes(planes[8:])
  # Interleave low/high 8-element halves into contiguous `(2*u, 2*u+1)` pairs.
  planes = []
  for p0, p1 in zip(lo_t, hi_t, strict=True):
    planes.extend((p0, p1))

  # Step 3: Bitonic merge 32 -> 64 -> 128 down the vertical axis.
  for group_bit, halves in ((4, (2, 1)), (8, (4, 2, 1))):
    planes = _bitonic_compare_16_blocks(
        planes, halves, desc_group_bit=group_bit
    )
    planes = _clean_vertical_sublanes(
        planes, desc_mask=[(idx_p & group_bit) != 0 for idx_p in range(16)]
    )

  return _clean_vertical_128(planes, desc_mask=desc_mask)


def _sort_16x1k_leaves(
    tile_128x128: jax.Array,
    *,
    odd_blocks_descending: bool = True,
) -> list[jax.Array]:
  """Sorts all 16 independent `(8, 128)` (`1K`) blocks of a `(128, 128)` tile.

  Avoids slow horizontal cross-lane shuffles (`strides 1..64`) by transposing
  the `128 x 128` tile so each 128-element row becomes a vertical column sorted
  by `_sort_128_columns_vertical` (even rows ascending, odd rows descending),
  then running 3 stages of sublane + vertical-column bitonic merges to combine
  the 8 sorted rows inside every `(8, 128)` block.

  Args:
    tile_128x128: `(128, 128)` `int32` key tile (`16,384` elements).
    odd_blocks_descending: If True, sorts odd-indexed `(8, 128)` blocks
      descending so adjacent `(2*k, 2*k+1)` blocks form bitonic `2K` pairs.

  Returns:
    List of 16 sorted `(8, 128)` VREG blocks.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)

  t_col = jnp.transpose(tile_128x128, (1, 0))
  planes = _sort_128_columns_vertical(
      [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)],
      desc_mask=(cols & jnp.int32(1)) != 0,
  )
  tile_cur = jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))
  blocks = [tile_cur[m * 8 : (m + 1) * 8, :] for m in range(16)]

  for stage_r in range(3):
    for sub_r in range(stage_r, -1, -1):
      d_r = 1 << sub_r
      perm_r = rows ^ jnp.int32(d_r)
      is_hi_r = (rows & jnp.int32(d_r)) != 0
      for m in range(16):
        if stage_r < 2:
          want_max = is_hi_r ^ ((rows & jnp.int32(2 << stage_r)) != 0)
        else:
          desc_m = odd_blocks_descending and ((m & 1) != 0)
          want_max = (~is_hi_r) if desc_m else is_hi_r
        partner = jnp.take_along_axis(
            blocks[m], perm_r, axis=0, mode="promise_in_bounds"
        )
        blocks[m] = jnp.where(
            want_max,
            jnp.maximum(blocks[m], partner),
            jnp.minimum(blocks[m], partner),
        )

    # After transposing, `cols` equals original row `8 * block + sublane`, so
    # bit `2 << stage_r` selects odd sublane groups and bit `8` is `block & 1`.
    t_col = jnp.transpose(jnp.concatenate(blocks, axis=0), (1, 0))
    if stage_r < 2:
      desc_c_mask = (cols & jnp.int32(2 << stage_r)) != 0
    elif odd_blocks_descending:
      desc_c_mask = (cols & jnp.int32(8)) != 0
    else:
      desc_c_mask = None
    planes = _clean_vertical_128(
        [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)],
        desc_mask=desc_c_mask,
    )
    tile_cur = jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))
    blocks = [tile_cur[m * 8 : (m + 1) * 8, :] for m in range(16)]
  return blocks


def _merge_16k_block_runs_stage(
    blocks_16: Sequence[jax.Array],
    stage_idx: int,
    *,
    is_last_stage: bool,
) -> tuple[list[jax.Array], jax.Array]:
  """Merges bitonic pairs of `1 << stage_idx` blocks inside a `16K` tile."""
  # Returns `(blocks_16, planes_2d)` where `planes_2d` is the column-major
  # `(128, 128)` transpose right before transposing back to row-major.
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  desc_bit = (2 << stage_idx) if not is_last_stage else None
  blocks = _bitonic_compare_16_blocks(
      blocks_16,
      [1 << sub_m for sub_m in range(stage_idx, -1, -1)],
      desc_group_bit=desc_bit,
  )

  desc_sublanes = (
      [((m & (2 << stage_idx)) != 0) for m in range(16)]
      if not is_last_stage
      else False
  )
  blocks = _clean_vertical_sublanes(blocks, desc_mask=desc_sublanes)

  t_col = jnp.transpose(jnp.concatenate(blocks, axis=0), (1, 0))
  # In the transpose, `cols = 8 * block + sublane`, so `16 << stage_idx`
  # tests `(block & (2 << stage_idx)) != 0` for the next alternating run group.
  desc_cols = (
      ((cols & jnp.int32(16 << stage_idx)) != 0) if not is_last_stage else None
  )
  planes = _clean_vertical_128(
      [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)], desc_mask=desc_cols
  )
  planes_2d = jnp.concatenate(planes, axis=0)
  tile_cur = jnp.transpose(planes_2d, (1, 0))
  return [tile_cur[m * 8 : (m + 1) * 8, :] for m in range(16)], planes_2d


def reverse_runs_in_16k_tile(
    tile_128x128: jax.Array,
    run_blocks: int,
    *,
    reverse_all: bool = False,
) -> jax.Array:
  """Reverses odd `run_blocks` runs (or the entire tile if `reverse_all`).

  Transposes twice so 128-lane row reversals run vertically along blocks and
  sublanes without horizontal cross-lane shuffles.

  Args:
    tile_128x128: Input `(128, 128)` tile.
    run_blocks: Run size in `1K` blocks (`{1, 2, 4, 8}` when not `reverse_all`).
    reverse_all: When True, reverses the entire `16K` tile in one pass.

  Returns:
    Transformed `(128, 128)` tile with selected runs reversed.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  rev_rows = jnp.int32(7) - rows

  if reverse_all:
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

  blocks = [tile_128x128[m * 8 : (m + 1) * 8, :] for m in range(16)]
  for m_base in range(run_blocks, 16, 2 * run_blocks):
    rev_group = [
        jnp.take_along_axis(
            blocks[m_base + run_blocks - 1 - k],
            rev_rows,
            axis=0,
            mode="promise_in_bounds",
        )
        for k in range(run_blocks)
    ]
    for k in range(run_blocks):
      blocks[m_base + k] = rev_group[k]

  t_col = jnp.transpose(jnp.concatenate(blocks, axis=0), (1, 0))
  planes = [t_col[k * 8 : (k + 1) * 8, :] for k in range(16)]
  odd_run = (cols & jnp.int32(8 * run_blocks)) != 0
  for k in range(8):
    p0, p1 = planes[k], planes[15 - k]
    planes[k] = jnp.where(odd_run, p1, p0)
    planes[15 - k] = jnp.where(odd_run, p0, p1)
  for k in range(16):
    planes[k] = jnp.where(
        odd_run,
        jnp.take_along_axis(
            planes[k], rev_rows, axis=0, mode="promise_in_bounds"
        ),
        planes[k],
    )
  return jnp.transpose(jnp.concatenate(planes, axis=0), (1, 0))


def tp_sort_16k_tile_with_transposed(
    tile: jax.Array,
    num_merge_stages: int = 4,
) -> tuple[jax.Array, jax.Array]:
  """Sorts a `(128, 128)` tile and also returns its `(128, 128)` transpose.

  Exposes the column-major `planes_2d` matrix already produced by the final
  vertical bitonic pass before transposing to row-major order, so callers such
  as `hbm_pivots.compute_tile_bucket_splits` can search row maximums without
  paying a redundant `(128, 128)` XLU transpose.

  Args:
    tile: `(128, 128)` `int32` key tile (`16,384` elements).
    num_merge_stages: Number of block merge stages (`0..4`; `0` sorts 16
      independent `1K` blocks ascending, `4` sorts all `16K`).

  Returns:
    Tuple `(sorted_tile, sorted_tile_t)` where `sorted_tile_t == sorted_tile.T`.
  """
  if num_merge_stages < 0 or num_merge_stages > 4:
    raise ValueError(
        "tp_sort_16k_tile_with_transposed expects 0 <= num_merge_stages <= 4,"
        f" got {num_merge_stages}."
    )
  blocks = _sort_16x1k_leaves(
      tile, odd_blocks_descending=(num_merge_stages > 0)
  )
  planes_2d: jax.Array | None = None
  for stage_idx in range(num_merge_stages):
    blocks, planes_2d = _merge_16k_block_runs_stage(
        blocks, stage_idx, is_last_stage=(stage_idx == num_merge_stages - 1)
    )
  sorted_tile = jnp.concatenate(blocks, axis=0)
  if planes_2d is None:
    planes_2d = jnp.transpose(sorted_tile, (1, 0))
  return sorted_tile, planes_2d


def tp_sort_16k_tile(
    tile: jax.Array,
    num_merge_stages: int = 4,
) -> jax.Array:
  """Sorts a `(128, 128)` tile into `1 << num_merge_stages`-block runs."""
  sorted_tile, _ = tp_sort_16k_tile_with_transposed(
      tile, num_merge_stages=num_merge_stages
  )
  return sorted_tile


def tp_merge_sorted_runs(
    tile: jax.Array,
    start_stage_m: int,
    end_stage_m: int,
) -> jax.Array:
  """Merges sorted `1 << start_stage_m`-block runs into `1 << end_stage_m`."""
  if not (0 <= start_stage_m <= 4 and 0 <= end_stage_m <= 4):
    raise ValueError(
        "tp_merge_sorted_runs expects stages in 0..4, got"
        f" start_stage_m={start_stage_m}, end_stage_m={end_stage_m}."
    )
  if start_stage_m >= end_stage_m:
    return tile
  bitonic_tile = reverse_runs_in_16k_tile(tile, 1 << start_stage_m)
  blocks = [bitonic_tile[m * 8 : (m + 1) * 8, :] for m in range(16)]
  for stage_idx in range(start_stage_m, end_stage_m):
    blocks, _ = _merge_16k_block_runs_stage(
        blocks, stage_idx, is_last_stage=(stage_idx == end_stage_m - 1)
    )
  return jnp.concatenate(blocks, axis=0)


def tp_merge_2x16k_sorted_pair(
    tile_a: jax.Array,
    tile_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Merges two sorted `(128, 128)` `16K` tiles into an ascending `32K` pair.

  Reversing `tile_b` forms a `32K` bitonic sequence; elementwise `min`/`max`
  splits it into two `16K` bitonic tiles cleaned by `stage_idx=3` (all 16
  blocks -> 8 sublanes -> 128 columns).

  Args:
    tile_a: First sorted `(128, 128)` tile.
    tile_b: Second sorted `(128, 128)` tile.

  Returns:
    Pair `(lo_tile, hi_tile)` forming a globally sorted `32K` sequence.
  """
  tile_b_rev = reverse_runs_in_16k_tile(tile_b, 16, reverse_all=True)
  lo_tile = jnp.minimum(tile_a, tile_b_rev)
  hi_tile = jnp.maximum(tile_a, tile_b_rev)
  lo_blocks = [lo_tile[m * 8 : (m + 1) * 8, :] for m in range(16)]
  hi_blocks = [hi_tile[m * 8 : (m + 1) * 8, :] for m in range(16)]
  merged_lo, _ = _merge_16k_block_runs_stage(lo_blocks, 3, is_last_stage=True)
  merged_hi, _ = _merge_16k_block_runs_stage(hi_blocks, 3, is_last_stage=True)
  return (
      jnp.concatenate(merged_lo, axis=0),
      jnp.concatenate(merged_hi, axis=0),
  )


# ------------------------------------------------------------------------------
# Part 2: Multi-Tile Merge-Exchange (<= 256K) & Shared 1M Striped VMEM Engine
# ------------------------------------------------------------------------------


def odd_even_merge_exchange_stages(
    num_tiles: int,
) -> tuple[tuple[int, int, int, int], ...]:
  """Returns `(p, d, r, num_pairs)` stages for Batcher's merge-exchange sort."""
  # Supports any `num_tiles >= 2`, including non-powers of two (Knuth TAOCP
  # Vol. 3, Section 5.2.2, Algorithm M).
  if num_tiles <= 1:
    return ()
  stages: list[tuple[int, int, int, int]] = []
  top_pow2 = 1 << ((num_tiles - 1).bit_length() - 1)
  p = top_pow2
  while p >= 1:
    q = top_pow2
    r = 0
    d = p
    while True:
      n_pairs = sum(1 for i in range(num_tiles - d) if (i & p) == r)
      if n_pairs > 0:
        stages.append((p, d, r, n_pairs))
      if q == p:
        break
      d = q - p
      q //= 2
      r = p
    p //= 2
  return tuple(stages)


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
  high = jax.lax.shift_left(
      jax.lax.shift_right_logical(idx, jnp.int32(shift)),
      jnp.int32(shift + 1),
  )
  i0 = high | jnp.int32(r) | low
  return i0, i0 + jnp.int32(d)


def _merge_exchange_pair_py(
    idx: int, p: int, d: int, r: int
) -> tuple[int, int]:
  """Pure-Python equivalent of `merge_exchange_pair_indices`."""
  shift = p.bit_length() - 1
  i0 = ((idx >> shift) << (shift + 1)) | r | (idx & (p - 1))
  return i0, i0 + d


def odd_even_merge_exchange_pairs(
    num_tiles: int,
) -> tuple[tuple[int, int], ...]:
  """Expands `odd_even_merge_exchange_stages` into concrete `(i0, i1)` pairs."""
  pairs: list[tuple[int, int]] = []
  for p, d, r, n_pairs in odd_even_merge_exchange_stages(num_tiles):
    for idx in range(n_pairs):
      pairs.append(_merge_exchange_pair_py(idx, p, d, r))
  return tuple(pairs)


def _prf3(val: jax.Array, stratum: int | jax.Array, salt: int) -> jax.Array:
  """3-bit Murmur-style round function used by `feistel_permute_64`."""
  vu = val.astype(jnp.uint32)
  su = jnp.asarray(stratum, dtype=jnp.uint32) * jnp.uint32(0x85EBCA6B)
  h = (vu * jnp.uint32(0x9E3779B9)) ^ su ^ jnp.uint32(salt)
  h = (h ^ jax.lax.shift_right_logical(h, jnp.uint32(16))) * jnp.uint32(
      0xC2B2AE35
  )
  h = h ^ jax.lax.shift_right_logical(h, jnp.uint32(13))
  return (h & jnp.uint32(7)).astype(jnp.int32)


def feistel_permute_64(
    index: int | jax.Array, stratum: int | jax.Array
) -> jax.Array:
  """Bijective 4-round Feistel permutation on `0..63` keyed by `stratum`."""
  idx_i32 = jnp.int32(index)
  left = jax.lax.shift_right_logical(idx_i32, jnp.int32(3)) & jnp.int32(7)
  right = idx_i32 & jnp.int32(7)
  for round_idx, salt in enumerate(
      (0x27D4EB2D, 0x165667B1, 0xD3A2646C, 0xFD7046C5)
  ):
    if round_idx % 2 == 0:
      left = left ^ _prf3(right, stratum, salt)
    else:
      right = right ^ _prf3(left, stratum, salt)
  return (left << jnp.int32(3)) | right


def scramble_16k_tile_columns(
    tile_128x128: jax.Array,
    stratum_idx: int | jax.Array,
    tile_idx: int,
) -> jax.Array:
  """Permutes each row of `tile_128x128` via a row-keyed 7-bit XOR butterfly.

  Without input randomization, structured inputs (such as periodic strides of
  128 or 8,192) could align extreme values into the same column across strata
  and skew the `2K` quantile slices in `sort_1m_in_vmem`. Transposing first so
  original rows become columns lets a 7-step XOR butterfly (`3` sublane bits +
  `4` block bits) permute every 128-element row bijectively with zero cross-lane
  shuffles.

  Args:
    tile_128x128: `(128, 128)` `int32` tile.
    stratum_idx: Index of the `64K` stratum (`0..15`).
    tile_idx: Index of the `16K` tile within the stratum (`0..3`).

  Returns:
    Transposed `(128, 128)` tile with each original row bijectively scrambled.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  t_col = jnp.transpose(tile_128x128, (1, 0))
  c_blks = [t_col[cb * 8 : (cb + 1) * 8, :] for cb in range(16)]

  col_hash = jax.lax.shift_right_logical(
      cols * jnp.int32(0x9E37)
      + jnp.int32(stratum_idx) * jnp.int32(0x517C)
      + jnp.int32(tile_idx * 0x27D4),
      jnp.int32(4),
  ) ^ (cols * jnp.int32(3) + jnp.int32(tile_idx * 5))

  for sublane_bit, hash_bit in ((1, 16), (2, 32), (4, 64)):
    swap_sublane = (col_hash & jnp.int32(hash_bit)) != 0
    perm_r = rows ^ jnp.int32(sublane_bit)
    c_blks = [
        jnp.where(
            swap_sublane,
            jnp.take_along_axis(b, perm_r, axis=0, mode="promise_in_bounds"),
            b,
        )
        for b in c_blks
    ]

  for block_bit in (1, 2, 4, 8):
    swap_block = (col_hash & jnp.int32(block_bit)) != 0
    next_blks = list(c_blks)
    for i0 in range(16):
      if (i0 & block_bit) == 0:
        i1 = i0 | block_bit
        b0, b1 = c_blks[i0], c_blks[i1]
        next_blks[i0] = jnp.where(swap_block, b1, b0)
        next_blks[i1] = jnp.where(swap_block, b0, b1)
    c_blks = next_blks

  return jnp.concatenate(c_blks, axis=0)


def sort_tiles_merge_exchange_in_vmem(
    in_ref: Any,
    out_ref: Any,
    *,
    num_tiles: int,
    orig_dtype: jax.typing.DTypeLike,
    is_stable: bool,
    on_input_consumed: Callable[[], None] | None = None,
    special_flag_vmem: Any = None,
    valid_elems: int | None = None,
    use_zero_gap: jax.Array | None = None,
) -> None:
  """Sorts `num_tiles` (`2..16`) `16K` tiles via Batcher merge-exchange.

  Sorts each `(128, 128)` tile independently in VREGs into `out_ref` (at which
  point `in_ref` is no longer needed and `on_input_consumed` runs), then runs
  Knuth's odd-even merge-exchange stages using `tp_merge_2x16k_sorted_pair`.
  Requires zero scratch VMEM and avoids `sort_1m_in_vmem`'s 64-tile striping
  overhead on medium inputs (`16K < N <= 256K`).

  Args:
    in_ref: Input VMEM ref containing at least `num_tiles * 128` rows (slots
      `>= valid_elems` must be pre-padded with `pad_value_for_dtype`).
    out_ref: Output VMEM ref receiving sorted tiles (updated in place across
      merge stages after initial staging from `in_ref`).
    num_tiles: Number of `(128, 128)` tiles to sort (`2 <= num_tiles <= 16`).
    orig_dtype: Element dtype (`float32` or `int32`).
    is_stable: Whether to preserve relative arrival order of equal keys.
    on_input_consumed: Optional callback invoked once `in_ref` has been copied
      into `out_ref` (e.g. to prefetch the next HBM bucket), or `None`.
    special_flag_vmem: Optional `(8, 128)` `int32` VMEM ref receiving a non-zero
      mask iff any valid `float32` element is a subnormal or non-canonical NaN
      (when `is_stable`). Pass `valid_elems` whenever `in_ref` is tail-padded
      with `0x7FFFFFFF`, or padding will trigger a false positive.
    valid_elems: Optional unpadded element count for `special_flag_vmem`.
    use_zero_gap: Optional runtime scalar boolean overriding `is_stable` for
      key encoding/decoding (`special_flag_vmem` still gates on `is_stable`).
  """
  j_dtype = vmem_utils.validate_vmem_sort_dtype(orig_dtype)
  if num_tiles < 2 or num_tiles > 16:
    raise ValueError(
        "sort_tiles_merge_exchange_in_vmem requires 2 <= num_tiles <= 16, got"
        f" {num_tiles}."
    )
  stages = odd_even_merge_exchange_stages(num_tiles)
  check_special = (
      special_flag_vmem is not None and is_stable and (j_dtype == jnp.float32)
  )
  if check_special and valid_elems is not None:
    tile_lin = (
        jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) << jnp.int32(7)
    ) + jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  else:
    tile_lin = None

  def _init_tile(t_idx, sp_acc):
    raw_tile = in_ref[pl.ds(t_idx * 128, 128), :]
    base_idx = t_idx * jnp.int32(vmem_utils.TILE_ELEMS)
    if check_special:
      v_mask = (
          (base_idx + tile_lin) < jnp.int32(valid_elems)
          if tile_lin is not None
          else None
      )
      sp_acc = sp_acc | vmem_utils.special_f32_mask_8x128_i32(raw_tile, v_mask)
    keys = vmem_utils.encode_sortable_i32(
        raw_tile,
        j_dtype,
        is_stable=is_stable,
        base_elem_idx=base_idx,
        use_zero_gap=use_zero_gap,
    )
    out_ref[pl.ds(t_idx * 128, 128), :] = jax.lax.bitcast_convert_type(
        tp_sort_16k_tile(keys), j_dtype
    )
    return sp_acc

  init_acc = jnp.zeros((8, 128), dtype=jnp.int32) if check_special else None
  sp_acc = jax.lax.fori_loop(0, num_tiles, _init_tile, init_acc)
  if special_flag_vmem is not None:
    special_flag_vmem[...] = (
        sp_acc if check_special else jnp.zeros((8, 128), dtype=jnp.int32)
    )
  if on_input_consumed is not None:
    on_input_consumed()

  needs_decode = j_dtype != jnp.int32
  last_stage_idx = len(stages) - 1
  for stage_idx, (p_val, d_val, r_val, n_pairs) in enumerate(stages):
    decode_here = needs_decode and (stage_idx == last_stage_idx)

    def _stage_pair(idx, _, p=p_val, d=d_val, r=r_val, do_decode=decode_here):
      i0, i1 = merge_exchange_pair_indices(idx, p, d, r)
      tile_a = jax.lax.bitcast_convert_type(
          out_ref[pl.ds(i0 * 128, 128), :], jnp.int32
      )
      tile_b = jax.lax.bitcast_convert_type(
          out_ref[pl.ds(i1 * 128, 128), :], jnp.int32
      )
      out_a, out_b = tp_merge_2x16k_sorted_pair(tile_a, tile_b)
      if do_decode:
        out_ref[pl.ds(i0 * 128, 128), :] = vmem_utils.decode_sortable_i32(
            out_a, j_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
        )
        out_ref[pl.ds(i1 * 128, 128), :] = vmem_utils.decode_sortable_i32(
            out_b, j_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
        )
      else:
        out_ref[pl.ds(i0 * 128, 128), :] = jax.lax.bitcast_convert_type(
            out_a, j_dtype
        )
        out_ref[pl.ds(i1 * 128, 128), :] = jax.lax.bitcast_convert_type(
            out_b, j_dtype
        )
      return None

    jax.lax.fori_loop(0, n_pairs, _stage_pair, None)

  # Decode only the 0..2 boundary tiles not touched by the final merge stage.
  if needs_decode:
    last_p, last_d, last_r, last_n = stages[-1]
    last_touched: set[int] = set()
    for idx in range(last_n):
      i0, i1 = _merge_exchange_pair_py(idx, last_p, last_d, last_r)
      last_touched.add(i0)
      last_touched.add(i1)
    for t_idx in range(num_tiles):
      if t_idx not in last_touched:
        raw_i32 = jax.lax.bitcast_convert_type(
            out_ref[pl.ds(t_idx * 128, 128), :], jnp.int32
        )
        out_ref[pl.ds(t_idx * 128, 128), :] = vmem_utils.decode_sortable_i32(
            raw_i32, j_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
        )


def sort_1m_in_vmem(
    in_ref: Any,
    out_ref: Any,
    scratch_i32_ref: Any,
    *,
    num_active_strata: int | jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    is_stable: bool,
    on_input_consumed: Callable[[], None] | None = None,
    special_flag_vmem: Any = None,
    valid_elems: int | None = None,
    use_zero_gap: jax.Array | None = None,
) -> None:
  """Sorts up to `1M` elements (`1..16` `64K` strata) in VMEM (`out_ref`).

  Algorithm overview (`12 MiB` total VMEM across `in_ref`, `out_ref`,
  `scratch_i32_ref`):
    1. `_encode_and_stripe_stratum`: Encodes keys into sortable `int32` (with
       arrival tags when `is_stable=True`), scrambles rows, and stripes each
       `64K` stratum across 64 `1K` blocks via `transpose_8x8_sublanes`.
    2. `_run_pass1a`: Gathers 1 `1K` block from each active stratum (padded to
       `max_strata` in `{4, 8, 12, 16}`) via bijective `feistel_permute_64` to
       form 64 representative `16K` sample tiles, sorts each tile with
       `num_merge_stages` in `{2, 3, 4}`, and deals `2K` quantile slices into
       `2..8` `128K` super-buckets in `scratch_i32_ref`.
    3. `_pass1b_to_sub_buckets`: Merges 8 `2K` slices in each active
       super-bucket tile and deals `2K` quantile slices into `4 * active_strata`
       `16K` sub-buckets in `out_ref`.
    4. `_pass2_merge_sub_bucket` & odd-even boundary cleanup: Merges each `16K`
       sub-bucket and loops odd-even `32K` merges across adjacent `(b, b + 1)`
       sub-buckets until every tile seam is ordered (1 even-odd sweep on normal
       inputs; guaranteed convergence in `<= active_tiles // 2 <= 32` sweeps on
       any adversarial input by block odd-even transposition sort).

  Args:
    in_ref: `(8192, 128)` input VMEM ref (slots `[valid_elems, active_strata *
      65536)` must be pre-padded with `pad_value_for_dtype`; strata `>=
      num_active_strata` are not read).
    out_ref: `(8192, 128)` output VMEM ref receiving sorted values (only the
      first `num_active_strata * 512` rows are populated and decoded).
    scratch_i32_ref: `(8192, 128)` `int32` VMEM scratch ref.
    num_active_strata: Number of populated `64K` strata (`1..16`; static `int`
      is validated, runtime `jax.Array` is clamped to `[1, 16]`).
    orig_dtype: Element dtype (`float32` or `int32`).
    is_stable: Whether to preserve relative arrival order of equal keys.
    on_input_consumed: Optional callback invoked once `in_ref` has been striped
      into `out_ref` and may be reused (e.g. to prefetch the next HBM bucket),
      or `None` when no callback is needed.
    special_flag_vmem: Optional `(8, 128)` `int32` VMEM ref receiving a non-zero
      mask iff any valid `float32` element is a subnormal or non-canonical NaN
      (when `is_stable`). Pass `valid_elems` whenever active strata contain
      `0x7FFFFFFF` tail padding to avoid false positives.
    valid_elems: Optional unpadded element count for `special_flag_vmem`.
    use_zero_gap: Optional runtime scalar boolean overriding `is_stable` for
      key encoding/decoding (`special_flag_vmem` still gates on `is_stable`).
  """
  j_dtype = vmem_utils.validate_vmem_sort_dtype(orig_dtype)
  if isinstance(num_active_strata, int) and (
      num_active_strata < 1 or num_active_strata > 16
  ):
    raise ValueError(
        "sort_1m_in_vmem requires 1 <= num_active_strata <= 16, got"
        f" {num_active_strata}."
    )
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  pad_i32_blk = jnp.full((8, 128), vmem_utils.PAD_I32, dtype=jnp.int32)
  active_strata_i32 = jnp.minimum(
      jnp.maximum(jnp.int32(num_active_strata), jnp.int32(1)), jnp.int32(16)
  )
  check_special = (
      special_flag_vmem is not None and is_stable and (j_dtype == jnp.float32)
  )
  if check_special and valid_elems is not None:
    tile_lin = (
        jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) << jnp.int32(7)
    ) + jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  else:
    tile_lin = None

  def _encode_and_stripe_stratum(stratum_idx, sp_acc):
    base_blk = stratum_idx * jnp.int32(64)
    for tile_in_stratum in range(4):
      t_slice = pl.ds((base_blk + tile_in_stratum * 16) * 8, 128)
      base_idx = (
          stratum_idx * jnp.int32(4) + jnp.int32(tile_in_stratum)
      ) * jnp.int32(vmem_utils.TILE_ELEMS)
      raw_tile = in_ref[t_slice, :]
      if check_special:
        v_mask = (
            (base_idx + tile_lin) < jnp.int32(valid_elems)
            if tile_lin is not None
            else None
        )
        sp_acc = sp_acc | vmem_utils.special_f32_mask_8x128_i32(
            raw_tile, v_mask
        )
      encoded_tile = vmem_utils.encode_sortable_i32(
          raw_tile,
          j_dtype,
          is_stable=is_stable,
          base_elem_idx=base_idx,
          use_zero_gap=use_zero_gap,
      )
      scratch_i32_ref[t_slice, :] = scramble_16k_tile_columns(
          encoded_tile, stratum_idx, tile_in_stratum
      )
    # Stripe the 64 `1K` blocks (8 octants x 8 groups, split into 2 quads of 4
    # to fit in VREGs): rotating sublanes by `(octant + stratum_idx) & 7` and
    # transposing across octants spreads 128 elements from every octant into
    # every `1K` block in `out_ref`.
    for group_quad in range(2):
      group_base = group_quad * 4
      shifted_quads = []
      for octant in range(8):
        quad_slice = scratch_i32_ref[
            pl.ds((base_blk + octant * 8 + group_base) * 8, 32), :
        ]
        perm_r = (rows + jnp.int32(octant) + stratum_idx) & jnp.int32(7)
        shifted_quads.append([
            jnp.take_along_axis(
                quad_slice[j * 8 : (j + 1) * 8, :],
                perm_r,
                axis=0,
                mode="promise_in_bounds",
            )
            for j in range(4)
        ])
      for j in range(4):
        group_idx = group_base + j
        transposed = transpose_8x8_sublanes(
            [shifted_quads[octant][j] for octant in range(8)]
        )
        out_ref[pl.ds((base_blk + group_idx * 8) * 8, 64), :] = (
            jax.lax.bitcast_convert_type(
                jnp.concatenate(transposed, axis=0), j_dtype
            )
        )
    return sp_acc

  init_sp = (
      jnp.zeros((8, 128), dtype=jnp.int32) if check_special else jnp.int32(0)
  )
  final_sp = jax.lax.fori_loop(
      0, active_strata_i32, _encode_and_stripe_stratum, init_sp
  )
  if special_flag_vmem is not None:
    special_flag_vmem[...] = (
        final_sp if check_special else jnp.zeros((8, 128), dtype=jnp.int32)
    )
  if on_input_consumed is not None:
    on_input_consumed()

  def _run_pass1a(max_strata: int, num_merge_stages: int, max_super: int):
    # Strata `>= max_strata` are guaranteed 100% `PAD_I32`, so we skip reading
    # them, run fewer bitonic merge stages inside `tp_sort_16k_tile`, and only
    # store populated super-buckets `0 .. max_super - 1`.
    def _body(batch, _):
      blocks_in = []
      for stratum_m in range(max_strata):
        blk_in_stratum = feistel_permute_64(batch, stratum_m)
        blk_i32 = jax.lax.bitcast_convert_type(
            out_ref[pl.ds((stratum_m * 64 + blk_in_stratum) * 8, 8), :],
            jnp.int32,
        )
        blocks_in.append(
            jnp.where(
                jnp.int32(stratum_m) < active_strata_i32, blk_i32, pad_i32_blk
            )
        )
      for _ in range(max_strata, 16):
        blocks_in.append(pad_i32_blk)
      sorted_tile = tp_sort_16k_tile(
          jnp.concatenate(blocks_in, axis=0), num_merge_stages=num_merge_stages
      )
      tile_in_super = batch & jnp.int32(7)
      run_in_tile = jax.lax.shift_right_logical(batch, jnp.int32(3))
      for super_idx in range(max_super):
        dst_row = super_idx * 1024 + tile_in_super * 128 + run_in_tile * 16
        scratch_i32_ref[pl.ds(dst_row, 16), :] = sorted_tile[
            super_idx * 16 : (super_idx + 1) * 16, :
        ]
      return None

    jax.lax.fori_loop(0, 64, _body, None)

  def _pass1b_to_sub_buckets(sb_tile, _):
    super_idx = jax.lax.shift_right_logical(sb_tile, jnp.int32(3))
    tile_in_super = sb_tile & jnp.int32(7)
    merged = tp_merge_sorted_runs(
        scratch_i32_ref[pl.ds(sb_tile * 128, 128), :],
        start_stage_m=1,
        end_stage_m=4,
    )
    merged_out = jax.lax.bitcast_convert_type(merged, j_dtype)
    for sub_in_super in range(8):
      dst_row = (super_idx * 8 + sub_in_super) * 128 + tile_in_super * 16
      out_ref[pl.ds(dst_row, 16), :] = merged_out[
          sub_in_super * 16 : (sub_in_super + 1) * 16, :
      ]
    return None

  def _pass2_merge_sub_bucket(b_idx, _):
    tile_i32 = jax.lax.bitcast_convert_type(
        out_ref[pl.ds(b_idx * 128, 128), :], jnp.int32
    )
    merged = tp_merge_sorted_runs(tile_i32, start_stage_m=1, end_stage_m=4)
    out_ref[pl.ds(b_idx * 128, 128), :] = jax.lax.bitcast_convert_type(
        merged, j_dtype
    )
    return None

  needs_decode = j_dtype != jnp.int32
  col0_idx = jnp.zeros((8, 128), dtype=jnp.int32)
  col127_idx = jnp.full((8, 128), 127, dtype=jnp.int32)

  def _seam_inverted(prev_max_blk: jax.Array, next_min_blk: jax.Array):
    prev_max = jnp.take_along_axis(
        vmem_utils.bcast_row_8x128(prev_max_blk, 7),
        col127_idx,
        axis=1,
        mode="promise_in_bounds",
    )
    next_min = jnp.take_along_axis(
        vmem_utils.bcast_row_8x128(next_min_blk, 0),
        col0_idx,
        axis=1,
        mode="promise_in_bounds",
    )
    return (prev_max > next_min).astype(jnp.int32)

  def _merge_adjacent_pair(base_row: jax.Array):
    pair_i32 = jax.lax.bitcast_convert_type(
        out_ref[pl.ds(base_row, 256), :], jnp.int32
    )
    out_a, out_b = tp_merge_2x16k_sorted_pair(
        pair_i32[0:128, :], pair_i32[128:256, :]
    )
    out_ref[pl.ds(base_row, 256), :] = jax.lax.bitcast_convert_type(
        jnp.concatenate([out_a, out_b], axis=0), j_dtype
    )
    return out_a, out_b

  # Strata `>= active_strata_i32` contain only `PAD_I32`, so super-buckets
  # `>= ceil(active_strata_i32 / 2)` and sub-buckets `>= active_strata_i32 * 4`
  # are deterministically 100% `PAD_I32` and need no merging or decoding.
  active_sb_tiles = jax.lax.shift_right_logical(
      active_strata_i32 + jnp.int32(1), jnp.int32(1)
  ) * jnp.int32(8)
  active_tiles = active_strata_i32 * jnp.int32(4)
  active_even_pairs = jax.lax.shift_right_logical(active_tiles, jnp.int32(1))
  active_odd_pairs = jnp.maximum(active_even_pairs - jnp.int32(1), jnp.int32(0))

  if isinstance(num_active_strata, int):
    if num_active_strata <= 4:
      _run_pass1a(4, 2, 2)
    elif num_active_strata <= 8:
      _run_pass1a(8, 3, 4)
    elif num_active_strata <= 12:
      _run_pass1a(12, 4, 6)
    else:
      _run_pass1a(16, 4, 8)
  else:
    jax.lax.cond(
        active_strata_i32 <= jnp.int32(4),
        lambda: _run_pass1a(4, 2, 2),
        lambda: jax.lax.cond(
            active_strata_i32 <= jnp.int32(8),
            lambda: _run_pass1a(8, 3, 4),
            lambda: jax.lax.cond(
                active_strata_i32 <= jnp.int32(12),
                lambda: _run_pass1a(12, 4, 6),
                lambda: _run_pass1a(16, 4, 8),
            ),
        ),
    )
  jax.lax.fori_loop(0, active_sb_tiles, _pass1b_to_sub_buckets, None)
  jax.lax.fori_loop(0, active_tiles, _pass2_merge_sub_bucket, None)

  # Odd-even transposition over `active_tiles <= 64` sorted tiles: runs once on
  # typical inputs and loops up to `active_even_pairs` (`<= 32`) sweeps until
  # all even tile seams are ordered (odd seams are ordered by the odd pass).
  def _one_cleanup_sweep() -> jax.Array:
    jax.lax.fori_loop(
        0,
        active_even_pairs,
        lambda idx, _: (_merge_adjacent_pair(idx * 256), None)[1],
        None,
    )
    init_prev_max = jax.lax.bitcast_convert_type(
        out_ref[pl.ds(120, 8), :], jnp.int32
    )

    def _odd_pair_body(idx, carry):
      prev_max_blk, inv_acc = carry
      out_a, out_b = _merge_adjacent_pair(idx * 256 + 128)
      inv_acc = inv_acc | _seam_inverted(prev_max_blk, out_a[0:8, :])
      return out_b[120:128, :], inv_acc

    last_prev_max, inv_acc = jax.lax.fori_loop(
        0,
        active_odd_pairs,
        _odd_pair_body,
        (init_prev_max, jnp.zeros((8, 128), dtype=jnp.int32)),
    )
    last_min_blk = jax.lax.bitcast_convert_type(
        out_ref[pl.ds((active_tiles - jnp.int32(1)) * 128, 8), :], jnp.int32
    )
    inv_acc = inv_acc | _seam_inverted(last_prev_max, last_min_blk)
    return jnp.any(inv_acc != jnp.int32(0))

  jax.lax.while_loop(
      lambda s: s[0] & (s[1] < active_even_pairs),
      lambda s: (_one_cleanup_sweep(), s[1] + jnp.int32(1)),
      (jnp.bool_(True), jnp.int32(0)),
  )

  if needs_decode:

    def _decode_tile(t_idx, _):
      raw_i32 = jax.lax.bitcast_convert_type(
          out_ref[pl.ds(t_idx * 128, 128), :], jnp.int32
      )
      out_ref[pl.ds(t_idx * 128, 128), :] = vmem_utils.decode_sortable_i32(
          raw_i32, j_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
      )
      return None

    jax.lax.fori_loop(0, active_tiles, _decode_tile, None)


# ------------------------------------------------------------------------------
# Part 3: Top-Level Dispatcher
# ------------------------------------------------------------------------------


def _pad_1d_to_16k_tiles(x: jax.Array, num_tiles: int) -> jax.Array:
  """Pads 1D `x` at the tail to `num_tiles` `(128, 128)` tiles (`16K` each)."""
  n = x.shape[0]
  padded_n = num_tiles * vmem_utils.TILE_ELEMS
  if n < padded_n:
    x_padded = jnp.pad(
        x,
        (0, padded_n - n),
        constant_values=vmem_utils.pad_value_for_dtype(x.dtype),
    )
  else:
    x_padded = x
  return x_padded.reshape((num_tiles * 128, 128))


def transpose_planar_sort_2d(
    arr: jax.Array,
    active_rows: int | None = None,
    is_stable: bool = False,
    *,
    valid_elems: int | None = None,
) -> jax.Array:
  """Sorts a small `(8 * M, 128)` tile (`active_rows <= 16`) via VPU rank sort.

  Args:
    arr: Input 2D array of shape `(8 * M, 128)` (`M >= 1`).
    active_rows: Number of valid rows at the top of `arr` (`<= 16`), or `None`
      to sort all `arr.shape[0]` rows.
    is_stable: Whether equal keys preserve their input arrival order.
    valid_elems: Optional unpadded valid element count so valid `0x7FFFFFFF`
      float32 NaNs canonicalize below tail padding. When `None`, all `arr.size`
      elements are treated as valid (pass `valid_elems` when `arr` has
      `0x7FFFFFFF` tail padding).

  Returns:
    2D array of the same shape and dtype with the first `active_rows` sorted in
    row-major order.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(arr.dtype)
  if (
      arr.ndim != 2
      or arr.shape[1] != vmem_utils.VREG_LANES
      or arr.shape[0] < vmem_utils.VREG_SUBLANES
      or arr.shape[0] % vmem_utils.VREG_SUBLANES != 0
  ):
    raise ValueError(
        "transpose_planar_sort_2d expects shape (8 * M, 128) with M >= 1, got"
        f" {arr.shape}."
    )
  total_rows = arr.shape[0]
  if active_rows is not None and active_rows <= 0:
    return arr
  num_active_rows = (
      min(active_rows, total_rows) if active_rows is not None else total_rows
  )
  if num_active_rows > 16:
    raise ValueError(
        "transpose_planar_sort_2d supports active_rows <= 16, got"
        f" {num_active_rows}."
    )
  raw_i32 = jax.lax.bitcast_convert_type(arr, jnp.int32)
  is_pad: jax.Array | bool = False
  if orig_dtype == jnp.float32 and valid_elems is not None:
    if valid_elems < arr.size:
      rows_2d = jax.lax.broadcasted_iota(jnp.int32, arr.shape, 0)
      cols_2d = jax.lax.broadcasted_iota(jnp.int32, arr.shape, 1)
      is_pad = ((rows_2d << jnp.int32(7)) + cols_2d) >= jnp.int32(valid_elems)
  keys = vmem_utils.to_signed_sortable_i32(
      arr, orig_dtype, canonicalize_neg_zero=is_stable, is_pad=is_pad
  )

  key_blocks = [keys[b * 8 : (b + 1) * 8, :] for b in range(total_rows // 8)]
  val_blocks = [raw_i32[b * 8 : (b + 1) * 8, :] for b in range(total_rows // 8)]
  sorted_vals = jnp.concatenate(
      all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
          key_blocks, active_rows=num_active_rows, val_blocks=val_blocks
      ),
      axis=0,
  )
  return jax.lax.bitcast_convert_type(sorted_vals, orig_dtype)


TIER0_MAX_ELEMS = vmem_utils.PAGE_ELEMS  # 1,024 (one `(8, 128)` VREG).


def _run_transpose_planar_sort_vmem(
    x: jax.Array,
    dimension: int,
    is_stable: bool,
    *,
    return_special_flag: bool,
    output_in_vmem: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Executes VMEM transpose-planar tiers and optional special-float flag."""
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.size > vmem_utils.VMEM_MAX_ELEMS:
    raise ValueError(
        "pallas_transpose_planar_sort_vmem supports at most 1,048,576 elements,"
        f" got {x.size}."
    )
  zero_flag = jnp.zeros(
      (vmem_utils.VREG_SUBLANES, vmem_utils.VREG_LANES), dtype=jnp.int32
  )
  is_8x128_rows = x.shape == (
      vmem_utils.VREG_SUBLANES,
      vmem_utils.VREG_LANES,
  ) and dimension in (-1, 1)
  if not is_8x128_rows and (x.ndim != 1 or dimension not in (-1, 0)):
    raise ValueError(f"Unsupported shape={x.shape} and axis={dimension}.")
  if x.size <= 1:
    return x, (zero_flag if return_special_flag else None)

  # Tier 0: Small 1D (`N <= 1,024`) or `(8, 128)` row-wise sort.
  # Permutes raw input bits directly, so all subnormals and NaN payloads are
  # exact with zero fallback overhead.
  if is_8x128_rows or x.shape[0] <= TIER0_MAX_ELEMS:
    padded = vmem_utils.pad_to_vmem_2d(x, dimension)

    def _kernel_small(in_ref, out_ref):
      arr = in_ref[...]
      if not padded.is_global_sort:
        raw_i32 = jax.lax.bitcast_convert_type(arr, jnp.int32)
        is_pad: jax.Array | bool = False
        if orig_dtype == jnp.float32:
          v_mask = vmem_utils.valid_mask_2d(padded)
          if v_mask is not None:
            is_pad = ~v_mask
        keys = vmem_utils.to_signed_sortable_i32(
            arr, orig_dtype, canonicalize_neg_zero=is_stable, is_pad=is_pad
        )
        if padded.is_single_row_128:
          sorted_vals = all_pairs_sort.all_pairs_sort_single_row_128(
              keys, raw_i32
          )
        else:
          sorted_vals = all_pairs_sort.all_pairs_sort_rows_8x128(
              keys, active_rows=8, vals_8x128=raw_i32
          )
        out_ref[...] = jax.lax.bitcast_convert_type(sorted_vals, orig_dtype)
      else:
        out_ref[...] = transpose_planar_sort_2d(
            arr,
            active_rows=padded.active_rows,
            is_stable=is_stable,
            valid_elems=padded.valid_elems,
        )

    out_2d = vmem_utils.run_vmem_pallas_kernel(
        padded.x_2d, _kernel_small, name="pallas_transpose_planar_sort"
    )
    res = vmem_utils.unpad_from_vmem_2d(out_2d, padded)
    return res, (zero_flag if return_special_flag else None)

  n_valid = x.shape[0]
  check_special = (
      return_special_flag and is_stable and (orig_dtype == jnp.float32)
  )

  def _run_tier(
      tp_x_2d: jax.Array,
      kernel_fn: Callable[..., None],
      scratch: Sequence[Any] = (),
  ) -> tuple[jax.Array, jax.Array | None]:
    if check_special:
      out_2d, flag_vmem = vmem_utils.run_vmem_pallas_kernel_with_flag(
          tp_x_2d,
          kernel_fn,
          name="pallas_transpose_planar_sort",
          scratch_shapes=scratch,
          output_in_vmem=output_in_vmem,
      )
      return out_2d.reshape(-1)[:n_valid], flag_vmem
    out_2d = vmem_utils.run_vmem_pallas_kernel(
        tp_x_2d,
        kernel_fn,
        name="pallas_transpose_planar_sort",
        scratch_shapes=scratch,
    )
    return (
        out_2d.reshape(-1)[:n_valid],
        zero_flag if return_special_flag else None,
    )

  # Tier 1: Single `(128, 128)` tile in VREGs (`1,024 < N <= 16,384`).
  # Trailing `PAD_I32` runs are already sorted, so inputs `<= 2K`, `<= 4K`, or
  # `<= 8K` only need 1, 2, or 3 bitonic merge stages instead of all 4.
  if n_valid <= vmem_utils.TILE_ELEMS:
    if n_valid <= 2048:
      num_merge_stages = 1
    elif n_valid <= 4096:
      num_merge_stages = 2
    elif n_valid <= 8192:
      num_merge_stages = 3
    else:
      num_merge_stages = 4
    padded = vmem_utils.pad_to_vmem_2d(x, dimension)
    # Only the padded active `1K` blocks cross VMEM; trailing rows up to `128`
    # are materialized as `PAD_I32` inside VREGs.
    active_rows = padded.x_2d.shape[0]

    def _kernel_16k(in_ref, out_ref, *flag_args):
      raw_active = in_ref[...]
      if check_special:
        v_mask = vmem_utils.valid_mask_2d(padded)
        flag_args[0][...] = vmem_utils.special_f32_mask_8x128_i32(
            raw_active, v_mask
        )
      keys_active = vmem_utils.encode_sortable_i32(
          raw_active, orig_dtype, is_stable=is_stable
      )
      if active_rows < vmem_utils.TILE_ROWS:
        pad_tail = jnp.full(
            (vmem_utils.TILE_ROWS - active_rows, vmem_utils.VREG_LANES),
            vmem_utils.PAD_I32,
            dtype=jnp.int32,
        )
        keys = jnp.concatenate([keys_active, pad_tail], axis=0)
      else:
        keys = keys_active
      sorted_k = tp_sort_16k_tile(keys, num_merge_stages=num_merge_stages)
      out_ref[...] = vmem_utils.decode_sortable_i32(
          sorted_k[:active_rows, :], orig_dtype, is_stable=is_stable
      )

    return _run_tier(padded.x_2d, _kernel_16k)

  # Tier 2A: Exact Merge-Exchange over `2..16` `16K` tiles (`16K < N <= 256K`).
  # Sorts each `16K` tile independently, then executes Batcher's odd-even
  # network with `tp_merge_2x16k_sorted_pair` in place of scalar comparators.
  if n_valid <= 262144:
    num_tiles = max(2, (n_valid + 16383) // 16384)
    tp_x_2d = _pad_1d_to_16k_tiles(x, num_tiles=num_tiles)

    def _kernel_merge_exchange(in_ref, out_ref, *flag_args):
      sort_tiles_merge_exchange_in_vmem(
          in_ref,
          out_ref,
          num_tiles=num_tiles,
          orig_dtype=orig_dtype,
          is_stable=is_stable,
          special_flag_vmem=flag_args[0] if check_special else None,
          valid_elems=n_valid,
      )

    return _run_tier(tp_x_2d, _kernel_merge_exchange)

  # Tier 2B: Striped `1M` VMEM Sample-Sort (`256K < N <= 1M`).
  tp_x_2d = _pad_1d_to_16k_tiles(x, num_tiles=64)
  num_active_strata = max(1, (n_valid + 65535) // 65536)

  def _kernel_1m(in_ref, out_ref, *rest):
    if check_special:
      flag_vmem, scratch_i32_ref = rest
    else:
      flag_vmem = None
      (scratch_i32_ref,) = rest
    sort_1m_in_vmem(
        in_ref,
        out_ref,
        scratch_i32_ref,
        num_active_strata=num_active_strata,
        orig_dtype=orig_dtype,
        is_stable=is_stable,
        special_flag_vmem=flag_vmem,
        valid_elems=n_valid,
    )

  return _run_tier(
      tp_x_2d, _kernel_1m, scratch=[pltpu.VMEM(tp_x_2d.shape, jnp.int32)]
  )


def pallas_transpose_planar_sort_vmem_with_flag(
    x: jax.Array,
    dimension: int = -1,
    is_stable: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Runs VMEM sort without `cond`, returning `(result, special_flag_vmem)`.

  Used under `jax.vmap` so callers can hoist `jax.lax.cond` outside the batch
  (avoiding `vmap` lowering `cond` to eager `select`).

  Args:
    x: Input 1D array (`N <= 1M`) or `(8, 128)` array.
    dimension: Axis along which to sort (`-1`, `0`, or `1` for `(8, 128)`).
    is_stable: Whether equal keys preserve input arrival order.

  Returns:
    Tuple `(result, special_flag_vmem)` where `special_flag_vmem` is an
    `(8, 128)` `int32` mask that is non-zero iff `is_stable` on `float32` saw
    valid subnormals or non-canonical NaNs on Tiers 1–2B (always zero on Tier 0
    and `int32`).
  """
  res, flag = _run_transpose_planar_sort_vmem(
      x, dimension, is_stable, return_special_flag=True, output_in_vmem=False
  )
  assert flag is not None
  return res, flag


@functools.partial(jax.jit, static_argnames=("dimension", "is_stable"))
def pallas_transpose_planar_sort_vmem(
    x: jax.Array,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts `x` (`N <= 1M`) in VMEM via Transpose-Planar Sort.

  Dispatches across four size tiers matched to TPU register and VMEM capacity:
    - Tier 0 (`N <= 1K` or `(8, 128)` rows): All-pairs VPU rank sort.
    - Tier 1 (`1K < N <= 16K`): Single `(128, 128)` tile sorted in VREGs.
    - Tier 2A (`16K < N <= 256K`): In-place Batcher odd-even merge-exchange
      across `2..16` `16K` tiles (no scratch VMEM needed).
    - Tier 2B (`256K < N <= 1M`): Striped 2-level VMEM sample-sort (`64` tiles)
      with exact odd-even boundary cleanup.

  Args:
    x: Input 1D array (`N <= 1,048,576`) or `(8, 128)` 2D tile.
    dimension: Axis along which to sort (`-1`/`0` for 1D, `1`/`-1` for 2D).
    is_stable: Whether equal keys preserve their input arrival order.

  Returns:
    Sorted array with the same shape and dtype as `x`.
  """
  check_special = is_stable and (jnp.dtype(x.dtype) == jnp.float32)
  res, flag = _run_transpose_planar_sort_vmem(
      x, dimension, is_stable, return_special_flag=check_special
  )
  if check_special and flag is not None and x.size > TIER0_MAX_ELEMS:
    return vmem_utils.select_vmem_or_exact_fallback(
        flag, x, res, dimension=dimension
    )
  return res


@functools.partial(jax.jit, static_argnames=("is_stable",))
def pallas_batched_sort_rows_128_vmem(
    x: jax.Array,
    *,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts a 2D `(batch, n)` array (`n <= 128`) by packing 8 rows per VREG.

  Instead of broadcasting each row across all 8 sublanes under `jax.vmap`
  (wasting 87.5% of VPU capacity), packs 8 independent rows into each `(8, 128)`
  VREG and sorts them concurrently via `all_pairs_sort_rows_8x128` (streaming
  in `128`-row Pallas grid chunks when `batch_size > 128`). Permutes raw input
  bits directly, so `float32` subnormals and NaN payloads are bit-exact with
  zero fallback.

  Args:
    x: 2D array of shape `(batch, n)` with `n <= 128` (`float32` or `int32`).
    is_stable: Whether to preserve relative arrival order of equal keys.

  Returns:
    Sorted 2D array with the same shape and dtype as `x`.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.ndim != 2 or x.shape[1] > vmem_utils.VREG_LANES:
    raise ValueError(
        "pallas_batched_sort_rows_128_vmem expects 2D (batch, n) with"
        f" n <= 128, got {x.shape}."
    )
  batch_size, n = x.shape
  if batch_size == 0 or n <= 1:
    return x

  pad_val = vmem_utils.pad_value_for_dtype(orig_dtype)
  use_grid = batch_size > 128
  chunk_rows = 128 if use_grid else ((batch_size + 7) // 8) * 8
  chunk_blocks = chunk_rows // 8
  padded_batch = ((batch_size + chunk_rows - 1) // chunk_rows) * chunk_rows
  pad_b = padded_batch - batch_size
  pad_n = vmem_utils.VREG_LANES - n
  x_2d = (
      jnp.pad(x, ((0, pad_b), (0, pad_n)), constant_values=pad_val)
      if (pad_b > 0 or pad_n > 0)
      else x
  )

  def _kernel(in_ref, out_ref):
    cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    is_pad: jax.Array | bool = (
        (cols >= jnp.int32(n))
        if (orig_dtype == jnp.float32 and pad_n > 0)
        else False
    )

    def _sort_block(b_idx, active_r: int):
      blk = in_ref[pl.ds(b_idx * 8, 8), :]
      raw_i32 = jax.lax.bitcast_convert_type(blk, jnp.int32)
      keys = vmem_utils.to_signed_sortable_i32(
          blk, orig_dtype, canonicalize_neg_zero=is_stable, is_pad=is_pad
      )
      sorted_vals = all_pairs_sort.all_pairs_sort_rows_8x128(
          keys, active_rows=active_r, vals_8x128=raw_i32
      )
      out_ref[pl.ds(b_idx * 8, 8), :] = jax.lax.bitcast_convert_type(
          sorted_vals, orig_dtype
      )

    full_blocks = chunk_blocks if use_grid else (batch_size // 8)
    rem_rows = 0 if use_grid else (batch_size % 8)
    if full_blocks > 4:
      jax.lax.fori_loop(
          0, full_blocks, lambda b, _: (_sort_block(b, 8), None)[1], None
      )
    else:
      for b in range(full_blocks):
        _sort_block(b, 8)
    if rem_rows > 0:
      _sort_block(full_blocks, rem_rows)

  if not use_grid:
    out_2d = vmem_utils.run_vmem_pallas_kernel(
        x_2d, _kernel, name="pallas_batched_sort_rows_128"
    )
  else:
    out_2d = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x_2d.shape, x_2d.dtype),
        grid=(padded_batch // chunk_rows,),
        in_specs=[
            pl.BlockSpec((chunk_rows, vmem_utils.VREG_LANES), lambda c: (c, 0))
        ],
        out_specs=pl.BlockSpec(
            (chunk_rows, vmem_utils.VREG_LANES), lambda c: (c, 0)
        ),
        name="pallas_batched_sort_rows_128",
    )(x_2d)
  if pad_b == 0 and pad_n == 0:
    return out_2d
  return out_2d[:batch_size, :n]
