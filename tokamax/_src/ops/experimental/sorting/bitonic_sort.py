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
"""O(N log^2 N) Batcher bitonic sorting network for TPU VREGs and VMEM.

Reference implementation only; not used by `sort()`.

Idea in plain terms:
  Bitonic sort repeatedly merges pairs of monotonic runs of length `2^s` into
  sorted runs of length `2^(s+1)`. Reversing the second run turns the pair into
  a bitonic (up-then-down) sequence, which is sorted by comparing elements `2^d`
  apart (`d = s, s-1, ..., 0`) and keeping `min` on the left and `max` on the
  right. On TPU `(8, 128)` VREGs:
    - Strides `< 128` shuffle columns along axis 1 (cross-lane XLU).
    - Strides `128, 256, 512` shuffle sublanes along axis 0.
    - Strides `>= 1,024` compare whole `(8, 128)` VREGs elementwise on the VPU
      with zero shuffles.

  Execution regimes & stability:
    - `N <= 16K`: Fully in-VREG (`bitonic_sort_in_vregs_2d`), using trace-time
      virtual `+inf` (`None`) padding to avoid extra work on non-power-of-two
      block counts.
    - `16K < N <= 1M`: Tiled `(32, 128)` (`4K`) VMEM network
      (`run_tiled_vmem_sort`) over power-of-two `num_tiles` (`8..256`; `8 MiB`
      VMEM at `1M`, up to ~2x padding just above a power of two).
    - `is_stable=True` on `float32`: Uses 1-word zero-gap arrival tags
      (`< 2^20`) with `special_f32_mask_8x128_i32` fallback to
      `exact_fallback_sort`. Repeated `< 128` cross-lane shuffles and
      `O(N log^2 N)` passes make this slower than `transpose_planar_sort`.
"""

from collections.abc import Callable, Sequence
import functools

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import vmem_utils


def reverse_1024_block(block_8x128: jax.Array) -> jax.Array:
  """Reverses all 1,024 elements of an `(8, 128)` VREG across rows and lanes."""
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  rev_rows = jnp.take_along_axis(
      block_8x128, 7 - rows, axis=0, mode="promise_in_bounds"
  )
  return jnp.take_along_axis(
      rev_rows, 127 - cols, axis=1, mode="promise_in_bounds"
  )


def reverse_32x128_tile(tile_32x128: jax.Array) -> jax.Array:
  """Reverses a `4,096`-element `(32, 128)` tile across 4 `(8, 128)` blocks."""
  return jnp.concatenate(
      [
          reverse_1024_block(tile_32x128[(3 - b) * 8 : (4 - b) * 8, :])
          for b in range(4)
      ],
      axis=0,
  )


def bitonic_step_in_block(
    block_8x128: jax.Array,
    substage: int,
    *,
    partner_mask: int | None = None,
    want_max_mask: jax.Array | bool,
) -> jax.Array:
  """Runs one intra-VREG compare-and-swap at bit position `substage` (`0..9`).

  Viewing the `(8, 128)` VREG as a flattened `1,024`-element array indexed by
  `lin = row * 128 + col`, bit positions `0..6` correspond to intra-row column
  strides `1..64` (`axis=1`), while bit positions `7..9` correspond to sublane
  strides `128, 256, 512` (`axis=0`).

  Args:
    block_8x128: `(8, 128)` VREG block of sortable `int32` keys.
    substage: Bit index (`0..9`) of the compare-and-swap stride `1 << substage`.
    partner_mask: Optional XOR mask overriding the default axis mask
      (`1 << substage` on `axis=1` for `substage < 7`, or `1 << (substage - 7)`
      on `axis=0` for `substage >= 7`; used at `substage == stage < 7` to
      mirror-compare `col ^ (2^(stage+1) - 1)` without explicit reversal).
    want_max_mask: Boolean or `(8, 128)` mask selecting `max` (`True`) vs. `min`
      (`False`) at each element position.

  Returns:
    Updated `(8, 128)` VREG after one compare-and-swap step.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  if substage < 7:
    mask = (1 << substage) if partner_mask is None else partner_mask
    partner = jnp.take_along_axis(
        block_8x128, cols ^ mask, axis=1, mode="promise_in_bounds"
    )
  else:
    mask = (1 << (substage - 7)) if partner_mask is None else partner_mask
    partner = jnp.take_along_axis(
        block_8x128, rows ^ mask, axis=0, mode="promise_in_bounds"
    )
  lo = jnp.minimum(block_8x128, partner)
  hi = jnp.maximum(block_8x128, partner)
  return jnp.where(want_max_mask, hi, lo)


def bitonic_clean_block_sequence(
    bitonic_blocks: Sequence[jax.Array],
    *,
    stage_blocks: int | None = None,
    descending: bool | jax.Array = False,
) -> list[jax.Array]:
  """Cleans bitonic runs of `stage_blocks` `(8, 128)` VREGs into sorted order.

  Args:
    bitonic_blocks: Power-of-two sequence of `(8, 128)` VREGs organized into
      bitonic runs of `stage_blocks` blocks.
    stage_blocks: Power-of-two number of `(8, 128)` blocks per bitonic run
      (`1 <= stage_blocks <= len(bitonic_blocks)`), or `None` when the entire
      `bitonic_blocks` sequence forms a single bitonic run.
    descending: Direction of even-indexed runs (odd-indexed runs alternate when
      `stage_blocks < len(bitonic_blocks)`).

  Returns:
    List of `(8, 128)` VREGs with every `stage_blocks` run fully sorted.
  """
  num_blocks = len(bitonic_blocks)
  if stage_blocks is None:
    stage_blocks = num_blocks

  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  lin_idx = (rows << 7) | cols

  # Phase 1 (strides >= 1,024): compare whole `(8, 128)` VREGs elementwise on
  # the VPU with zero cross-lane or cross-sublane shuffles.
  current = list(bitonic_blocks)
  half = stage_blocks // 2
  while half >= 1:
    next_blocks = list(current)
    for base in range(0, num_blocks, 2 * half):
      group_odd = (
          ((base // stage_blocks) & 1) != 0
          if stage_blocks < num_blocks
          else False
      )
      desc_group = descending ^ group_odd
      for offset in range(half):
        lo_idx = base + offset
        hi_idx = lo_idx + half
        lo = jnp.minimum(current[lo_idx], current[hi_idx])
        hi = jnp.maximum(current[lo_idx], current[hi_idx])
        next_blocks[lo_idx] = jnp.where(desc_group, hi, lo)
        next_blocks[hi_idx] = jnp.where(desc_group, lo, hi)
    current = next_blocks
    half //= 2

  # Phase 2 (strides 512 down to 1): clean each `(8, 128)` block internally.
  for substage in range(9, -1, -1):
    is_upper = (lin_idx & (1 << substage)) != 0
    next_blocks = []
    for b, blk in enumerate(current):
      group_odd = (
          ((b // stage_blocks) & 1) != 0 if stage_blocks < num_blocks else False
      )
      desc_b = descending ^ group_odd
      next_blocks.append(
          bitonic_step_in_block(blk, substage, want_max_mask=is_upper ^ desc_b)
      )
    current = next_blocks
  return current


def _sort_rows_in_block(
    block_8x128: jax.Array,
    *,
    odd_rows_descending: bool = False,
) -> jax.Array:
  """Sorts each 128-element row of `(8, 128)` via stages `0..6`."""
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  odd_row = (rows & 1) != 0
  cur = block_8x128
  for stage in range(7):
    for substage in range(stage, -1, -1):
      # At substage == stage, mirror-compare `col ^ (2^(stage+1) - 1)` to form a
      # bitonic sequence without needing an explicit reversal pass.
      c_mask = ((2 << stage) - 1) if substage == stage else (1 << substage)
      is_upper = (cols & (1 << substage)) != 0
      # Flip odd rows on the final intra-row stage (stage == 6) when requested
      # so adjacent rows `(2*k, 2*k+1)` already form a bitonic pair for stage 7.
      want_max = (
          (is_upper ^ odd_row)
          if (odd_rows_descending and stage == 6)
          else is_upper
      )
      cur = bitonic_step_in_block(
          cur, substage, partner_mask=c_mask, want_max_mask=want_max
      )
  return cur


def bitonic_sort_1k_block(
    block_8x128: jax.Array,
    *,
    descending: bool = False,
) -> jax.Array:
  """Sorts all 1,024 elements of a single `(8, 128)` VREG (`stages 0..9`)."""
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  lin_idx = (rows << 7) | cols

  cur = _sort_rows_in_block(block_8x128, odd_rows_descending=True)
  for stage in (7, 8, 9):
    desc_group = (
        jnp.bool_(descending) if stage == 9 else ((lin_idx & (2 << stage)) != 0)
    )
    for substage in range(stage, -1, -1):
      is_upper = (lin_idx & (1 << substage)) != 0
      cur = bitonic_step_in_block(
          cur, substage, want_max_mask=is_upper ^ desc_group
      )
  return cur


def bitonic_sort_in_vregs_2d(
    x_2d: jax.Array,
    global_sort: bool = True,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts `1..16` `(8, 128)` blocks in VREGs (virtual `+inf` pow2 padding).

  When called directly with `is_stable=True` on `float32`, assumes no subnormals
  or non-canonical NaNs (see `pallas_bitonic_sort_vmem` for exact fallback).

  Args:
    x_2d: Input `(8 * K, 128)` array (`1 <= K <= 16`, `float32` or `int32`).
    global_sort: When True, sorts globally; when False, sorts each row of
      `(8, 128)` independently.
    is_stable: Whether equal keys preserve input arrival order.

  Returns:
    Sorted array with the same shape and dtype as `x_2d`.
  """
  if (
      x_2d.ndim != 2
      or x_2d.shape[1] != vmem_utils.VREG_LANES
      or x_2d.shape[0] <= 0
      or x_2d.shape[0] % vmem_utils.VREG_SUBLANES != 0
      or x_2d.shape[0] > vmem_utils.TILE_ROWS
  ):
    raise ValueError(
        "bitonic_sort_in_vregs_2d expects shape (8 * K, 128) with 1 <= K <= 16,"
        f" got {x_2d.shape}."
    )
  if not global_sort and x_2d.shape[0] != vmem_utils.VREG_SUBLANES:
    raise ValueError(
        "bitonic_sort_in_vregs_2d with global_sort=False expects shape"
        f" (8, 128), got {x_2d.shape}."
    )
  active_blocks = x_2d.shape[0] // 8
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_2d.dtype)
  keys_2d = vmem_utils.encode_sortable_i32(
      x_2d, orig_dtype, is_stable=is_stable
  )

  if not global_sort:
    sorted_keys = _sort_rows_in_block(keys_2d, odd_rows_descending=False)
    return vmem_utils.decode_sortable_i32(
        sorted_keys, orig_dtype, is_stable=is_stable
    )

  sorted_blocks = [
      bitonic_sort_1k_block(
          keys_2d[b * 8 : (b + 1) * 8, :],
          descending=(active_blocks > 1 and (b & 1) == 1),
      )
      for b in range(active_blocks)
  ]
  if active_blocks == 1:
    return vmem_utils.decode_sortable_i32(
        sorted_blocks[0], orig_dtype, is_stable=is_stable
    )

  # Pad block list to a power of two using `None` to represent virtual `+inf`
  # blocks, resolving comparisons against `None` at trace time with zero ops.
  pow2_blocks = 1 << (active_blocks - 1).bit_length()
  current: list[jax.Array | None] = sorted_blocks + [None] * (
      pow2_blocks - active_blocks
  )
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  lin_idx = (rows << 7) | cols

  stage_blocks = 2
  while stage_blocks <= pow2_blocks:
    half = stage_blocks // 2
    for base in range(0, pow2_blocks, stage_blocks):
      if base + half >= active_blocks:
        continue
      # Groups straddling `active_blocks` were not pre-sorted descending in
      # their upper half, so reverse their upper half explicitly.
      if base + stage_blocks > active_blocks:
        upper_rev: list[jax.Array | None] = []
        for b in range(base + stage_blocks - 1, base + half - 1, -1):
          blk_b = current[b]
          upper_rev.append(None if blk_b is None else reverse_1024_block(blk_b))
        for idx_off, rev_blk in enumerate(upper_rev):
          current[base + half + idx_off] = rev_blk

      group_odd = ((base // stage_blocks) & 1) != 0
      group_desc = (
          (stage_blocks < pow2_blocks)
          and group_odd
          and (base + stage_blocks <= active_blocks)
      )
      step = half
      while step >= 1:
        for sub_base in range(base, base + stage_blocks, 2 * step):
          for offset in range(step):
            lo_idx, hi_idx = sub_base + offset, sub_base + offset + step
            b_lo, b_hi = current[lo_idx], current[hi_idx]
            # Groups containing `None` straddle `active_blocks`, so `group_desc`
            # is always False and virtual `+inf` (`None`) routes to `hi_idx`.
            if b_hi is None:
              continue
            if b_lo is None:
              current[lo_idx], current[hi_idx] = b_hi, None
            else:
              b_min, b_max = jnp.minimum(b_lo, b_hi), jnp.maximum(b_lo, b_hi)
              current[lo_idx] = b_max if group_desc else b_min
              current[hi_idx] = b_min if group_desc else b_max
        step //= 2

      for b in range(base, min(base + stage_blocks, active_blocks)):
        blk = current[b]
        if blk is not None:
          for substage in range(9, -1, -1):
            is_upper = (lin_idx & (1 << substage)) != 0
            blk = bitonic_step_in_block(
                blk, substage, want_max_mask=is_upper ^ group_desc
            )
          current[b] = blk
    stage_blocks *= 2

  merged = jnp.concatenate(
      [b for b in current[:active_blocks] if b is not None], axis=0
  )
  return vmem_utils.decode_sortable_i32(merged, orig_dtype, is_stable=is_stable)


def _make_tiled_vmem_sort_kernel(
    x_2d: jax.Array,
    tile_sort_fn: Callable[[jax.Array], jax.Array],
    is_stable: bool,
    *,
    valid_elems: int | None = None,
    return_special_flag: bool = False,
) -> Callable[..., None]:
  """Validates `x_2d` and builds the tiled `(32, 128)` bitonic VMEM kernel."""
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_2d.dtype)
  if (
      x_2d.ndim != 2
      or x_2d.shape[1] != vmem_utils.VREG_LANES
      or x_2d.shape[0] < 32
      or x_2d.shape[0] % 32 != 0
  ):
    raise ValueError(
        "run_tiled_vmem_sort expects shape (num_tiles * 32, 128) with"
        f" num_tiles >= 1, got {x_2d.shape}."
    )
  num_tiles = x_2d.shape[0] // 32
  if (
      num_tiles & (num_tiles - 1)
  ) != 0 or x_2d.size > vmem_utils.VMEM_MAX_ELEMS:
    raise ValueError(
        "run_tiled_vmem_sort expects power-of-two num_tiles and size <= 1M,"
        f" got shape {x_2d.shape}."
    )
  log2_num_tiles = num_tiles.bit_length() - 1
  check_special = (
      return_special_flag and is_stable and (orig_dtype == jnp.float32)
  )

  def _kernel(in_ref, out_ref, *flag_args):
    tile_rows = jax.lax.broadcasted_iota(jnp.int32, (32, 128), 0)
    tile_cols = jax.lax.broadcasted_iota(jnp.int32, (32, 128), 1)
    tile_lin = (tile_rows << jnp.int32(7)) + tile_cols

    def _init_tile(t, sp_acc):
      raw_tile = in_ref[pl.ds(t * 32, 32), :]
      base_idx = t * jnp.int32(4096)
      if check_special:
        v_mask = (
            (base_idx + tile_lin) < jnp.int32(valid_elems)
            if valid_elems is not None
            else None
        )
        sp_acc = sp_acc | vmem_utils.special_f32_mask_8x128_i32(
            raw_tile, v_mask
        )
      keys = vmem_utils.encode_sortable_i32(
          raw_tile,
          orig_dtype,
          is_stable=is_stable,
          base_elem_idx=base_idx,
      )
      sorted_tile = tile_sort_fn(keys)
      res = jnp.where(
          (t & 1) != 0, reverse_32x128_tile(sorted_tile), sorted_tile
      )
      out_ref[pl.ds(t * 32, 32), :] = jax.lax.bitcast_convert_type(
          res, orig_dtype
      )
      return sp_acc

    def _stage_body(stage_idx, _):
      def _level_body(level, _):
        shift = stage_idx - 1 - level
        half = jax.lax.shift_left(jnp.int32(1), shift)

        def _pair_body(pair_idx, _):
          block_idx = jax.lax.shift_right_logical(pair_idx, shift)
          t_lo = jax.lax.shift_left(block_idx, shift + 1) | (
              pair_idx & (half - 1)
          )
          t_hi = t_lo | half
          desc = (stage_idx < log2_num_tiles) & (
              (jax.lax.shift_right_logical(t_lo, stage_idx) & 1) != 0
          )
          x_lo = jax.lax.bitcast_convert_type(
              out_ref[pl.ds(t_lo * 32, 32), :], jnp.int32
          )
          x_hi = jax.lax.bitcast_convert_type(
              out_ref[pl.ds(t_hi * 32, 32), :], jnp.int32
          )
          lo, hi = jnp.minimum(x_lo, x_hi), jnp.maximum(x_lo, x_hi)
          out_ref[pl.ds(t_lo * 32, 32), :] = jax.lax.bitcast_convert_type(
              jnp.where(desc, hi, lo), orig_dtype
          )
          out_ref[pl.ds(t_hi * 32, 32), :] = jax.lax.bitcast_convert_type(
              jnp.where(desc, lo, hi), orig_dtype
          )
          return None

        jax.lax.fori_loop(0, num_tiles // 2, _pair_body, None)
        return None

      jax.lax.fori_loop(0, stage_idx, _level_body, None)

      def _clean_tile(t, _):
        desc = (stage_idx < log2_num_tiles) & (
            (jax.lax.shift_right_logical(t, stage_idx) & 1) != 0
        )
        tile_i32 = jax.lax.bitcast_convert_type(
            out_ref[pl.ds(t * 32, 32), :], jnp.int32
        )
        cleaned = bitonic_clean_block_sequence(
            [tile_i32[b * 8 : (b + 1) * 8, :] for b in range(4)],
            stage_blocks=4,
            descending=desc,
        )
        out_ref[pl.ds(t * 32, 32), :] = jax.lax.bitcast_convert_type(
            jnp.concatenate(cleaned, axis=0), orig_dtype
        )
        return None

      jax.lax.fori_loop(0, num_tiles, _clean_tile, None)
      return None

    def _decode_tile(t, _):
      tile_i32 = jax.lax.bitcast_convert_type(
          out_ref[pl.ds(t * 32, 32), :], jnp.int32
      )
      out_ref[pl.ds(t * 32, 32), :] = vmem_utils.decode_sortable_i32(
          tile_i32, orig_dtype, is_stable=is_stable
      )
      return None

    init_acc = jnp.zeros((8, 128), dtype=jnp.int32) if check_special else None
    sp_acc = jax.lax.fori_loop(0, num_tiles, _init_tile, init_acc)
    if return_special_flag:
      flag_args[0][...] = (
          sp_acc if check_special else jnp.zeros((8, 128), dtype=jnp.int32)
      )
    jax.lax.fori_loop(1, log2_num_tiles + 1, _stage_body, None)
    if jnp.dtype(orig_dtype) != jnp.int32:
      jax.lax.fori_loop(0, num_tiles, _decode_tile, None)

  return _kernel


def run_tiled_vmem_sort(
    x_2d: jax.Array,
    tile_sort_fn: Callable[[jax.Array], jax.Array],
    is_stable: bool,
    name: str,
) -> jax.Array:
  """Sorts `(num_tiles * 32, 128)` (`4K <= N <= 1M`) via tiled VMEM loops.

  Used by `pallas_bitonic_sort_vmem` above `16K` elements (where the full array
  no longer fits in VREGs; `1M = 2^20` caps both `8 MiB` VMEM usage and 20-bit
  zero-gap arrival tags). Partitions `out_ref` into `num_tiles` `(32, 128)`
  (`4,096`-element) VMEM tiles:
    1. `_init_tile` sorts each `4K` tile in VREGs, reversing odd tiles so
       adjacent pairs `(2*k, 2*k+1)` already form `8K` bitonic sequences.
    2. For each merge stage `stage_idx` (`1 .. log2(num_tiles)`), `_level_body`
       executes all inter-tile compare-and-swaps (strides `>= 4,096`) by loading
       partner tiles `(t_lo, t_hi)` from VMEM and writing elementwise min/max
       back to VMEM, and `_clean_tile` finishes strides `2,048 .. 1` inside each
       `4K` tile in VREGs.

  When called directly with `is_stable=True` on `float32`, assumes no subnormals
  or non-canonical NaNs (callers needing exact fallback use
  `pallas_bitonic_sort_vmem`).

  Args:
    x_2d: Power-of-two padded `(num_tiles * 32, 128)` input tensor (tail slots
      pre-padded with `vmem_utils.pad_value_for_dtype`).
    tile_sort_fn: Callable sorting one pre-encoded `(32, 128)` `int32` key tile
      ascending (must not re-encode or decode keys).
    is_stable: Whether to encode arrival indices for `-0.0`/`NaN` stability.
    name: Pallas kernel debug name.

  Returns:
    Sorted `(num_tiles * 32, 128)` tensor in `x_2d.dtype`.
  """
  kernel = _make_tiled_vmem_sort_kernel(x_2d, tile_sort_fn, is_stable)
  return vmem_utils.run_vmem_pallas_kernel(x_2d, kernel, name=name)


def _run_tiled_vmem_sort_with_flag(
    x_2d: jax.Array,
    tile_sort_fn: Callable[[jax.Array], jax.Array],
    is_stable: bool,
    name: str,
    *,
    valid_elems: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Runs tiled VMEM sort and returns `(out_2d, special_f32_flag_vmem)`."""
  kernel = _make_tiled_vmem_sort_kernel(
      x_2d,
      tile_sort_fn,
      is_stable,
      valid_elems=valid_elems,
      return_special_flag=True,
  )
  return vmem_utils.run_vmem_pallas_kernel_with_flag(x_2d, kernel, name=name)


@functools.partial(jax.jit, static_argnames=("dimension", "is_stable"))
def pallas_bitonic_sort_vmem(
    x: jax.Array, dimension: int = -1, is_stable: bool = False
) -> jax.Array:
  """Sorts 1D (`N <= 1M`) or `(8, 128)` `x` in VMEM via Bitonic Sort.

  Uses in-VREG sorting with zero-op virtual `+inf` padding for `N <= 16K` and
  power-of-two padded tiled VMEM sorting above `16K`, falling back to
  `exact_fallback_sort` when `is_stable=True` on `float32` sees subnormals or
  non-canonical NaNs.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.size > vmem_utils.VMEM_MAX_ELEMS:
    raise ValueError(
        "pallas_bitonic_sort_vmem supports at most 1,048,576 elements, got"
        f" {x.size}."
    )
  if x.size <= 1:
    if x.ndim != 1 or dimension not in (-1, 0):
      raise ValueError(f"Unsupported shape={x.shape} and axis={dimension}.")
    return x
  check_special = is_stable and (orig_dtype == jnp.float32)

  flag_vmem: jax.Array | None = None
  if x.size <= vmem_utils.TILE_ELEMS:
    padded = vmem_utils.pad_to_vmem_2d(x, dimension, pow2_blocks=False)

    def _small_kernel(in_ref, out_ref, *flag_args):
      raw = in_ref[...]
      if check_special:
        v_mask = vmem_utils.valid_mask_2d(padded)
        flag_args[0][...] = vmem_utils.special_f32_mask_8x128_i32(raw, v_mask)
      out_ref[...] = bitonic_sort_in_vregs_2d(
          raw,
          global_sort=padded.is_global_sort,
          is_stable=is_stable,
      )

    if check_special:
      out_2d, flag_vmem = vmem_utils.run_vmem_pallas_kernel_with_flag(
          padded.x_2d, _small_kernel, name="pallas_bitonic_sort"
      )
    else:
      out_2d = vmem_utils.run_vmem_pallas_kernel(
          padded.x_2d, _small_kernel, name="pallas_bitonic_sort"
      )
  else:
    padded = vmem_utils.pad_to_vmem_2d(x, dimension, pow2_blocks=True)
    # `_init_tile` already encodes `int32` keys with arrival tags when stable.
    tile_sort_fn = lambda tile: bitonic_sort_in_vregs_2d(
        tile, global_sort=True, is_stable=False
    )
    if check_special:
      out_2d, flag_vmem = _run_tiled_vmem_sort_with_flag(
          padded.x_2d,
          tile_sort_fn=tile_sort_fn,
          is_stable=is_stable,
          name="pallas_bitonic_sort",
          valid_elems=padded.valid_elems,
      )
    else:
      out_2d = run_tiled_vmem_sort(
          padded.x_2d,
          tile_sort_fn=tile_sort_fn,
          is_stable=is_stable,
          name="pallas_bitonic_sort",
      )

  result = vmem_utils.unpad_from_vmem_2d(out_2d, padded)
  if flag_vmem is not None:
    return vmem_utils.select_vmem_or_exact_fallback(
        flag_vmem, x, result, dimension=dimension
    )
  return result
