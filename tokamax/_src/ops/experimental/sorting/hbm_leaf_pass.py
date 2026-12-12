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
"""Out-of-core HBM Pass 2: In-VMEM leaf bucket sort and remainder stitching.

Streams each range-partitioned HBM bucket (`<= 1M` elements) into VMEM using
pipelined single-buffer prefetch (`~16 MiB` VMEM workspace), sorts it in VMEM
(`hbm_pivots.sort_16k_tile_for_hbm` for `<= 16K`,
`sort_tiles_merge_exchange_in_vmem` with `4 / 8 / 16` tiles for
`16K < cnt <= 256K`, and `sort_1m_in_vmem` for `256K < cnt <= 1M`), stitches
any partial `1,024`-element remainder page from bucket `u - 1` so all HBM
writes stay `4 KiB`-aligned, and emits tiered (`256 KiB` / `64 KiB` / `4 KiB`)
HBM output DMAs.
"""

from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils

PAGE_ROWS = hbm_pivots.PAGE_ROWS
PAGE_LANES = hbm_pivots.PAGE_LANES
TILE_ROWS = hbm_pivots.TILE_ROWS
TILE_ELEMS = hbm_pivots.TILE_ELEMS
BUCKET_CAP_ELEMS = hbm_pivots.BUCKET_CAP_ELEMS
BUCKET_CAP_BLOCKS = hbm_pivots.BUCKET_CAP_BLOCKS
BUCKET_CAP_ROWS = hbm_pivots.BUCKET_CAP_ROWS
STATE_ELEM_COUNT = hbm_pivots.STATE_ELEM_COUNT

# Column indices of `(1, 4)` `pass2_info_smem` carry-over metadata across
# super-buckets in 2-level sorting.
_PASS2_GLOBAL_BLK = 0  # Next `4 KiB` (`1,024`-element) output page index.
_PASS2_IS_LAST = 1  # Nonzero iff flushing the final bucket / super-bucket.
_PASS2_REM_PREV = 2  # Leftover elements (`0..1023`) held in `rem_vmem`.

# Scratch `(1, 4)` `state_smem_ref` columns `[0, 1, 2]` track in-flight async
# output DMAs for the `256 KiB`, `64 KiB`, and `4 KiB` tiers respectively.


def decompose_aligned_dma_tiers(
    full_blks: int | jax.Array,
    *,
    can_256kb: bool,
    can_64kb: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Splits `full_blks` `4 KiB` pages into `256`, `64`, and `4 KiB` DMA tiers.

  `can_256kb` / `can_64kb` elide tiers at trace time when `out_hbm_ref` is too
  small because Mosaic statically validates DMA slice heights (`512` / `128`
  rows) against `out_hbm_ref.shape[0]` even inside 0-iteration loops.

  Args:
    full_blks: Total number of full `4 KiB` (`1,024`-element) pages to write.
    can_256kb: True when the destination HBM buffer holds at least `64` pages.
    can_64kb: True when the destination HBM buffer holds at least `16` pages.

  Returns:
    Tuple `(num_256kb, num_64kb_total, num_64kb_only, num_4kb_only, rem_start)`
    where `num_256kb * 64 + num_64kb_only * 16 + num_4kb_only == full_blks` and
    `rem_start` is the starting page index for the `4 KiB` tail loop.
  """
  blks_i32 = jnp.int32(full_blks)
  num_256kb = (
      jax.lax.shift_right_logical(blks_i32, jnp.int32(6))
      if can_256kb
      else jnp.int32(0)
  )
  num_64kb_total = (
      jax.lax.shift_right_logical(blks_i32, jnp.int32(4))
      if can_64kb
      else (num_256kb << jnp.int32(2))
  )
  num_64kb_only = num_64kb_total - (num_256kb << jnp.int32(2))
  rem_start = num_64kb_total << jnp.int32(4)
  num_4kb_only = blks_i32 - rem_start
  return num_256kb, num_64kb_total, num_64kb_only, num_4kb_only, rem_start


def shift_and_stitch_quad_pages(
    quad_pages_32x128: jax.Array,
    carry_page_8x128: jax.Array,
    rem_shift: int | jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Shifts 4 consecutive `(8, 128)` pages right by `rem_shift` and stitches.

  Because range-partitioned buckets have arbitrary sizes while HBM writes must
  stay `4 KB` (`1,024`-element page) aligned, each page is barrel-rotated right
  by `rem_shift` (`1..1023`) and its leading `[0, rem_shift)` lanes are filled
  from the previous page's wrapped tail. Unrolling 4 pages (`16 KB`) lets
  Mosaic pipeline 4 VPU rotations and coalesce `(32, 128)` VMEM I/O.

  Args:
    quad_pages_32x128: 4 contiguous `(8, 128)` sorted pages (`(32, 128)`).
    carry_page_8x128: `(8, 128)` page holding the previous bucket/page's wrapped
      prefix in `[0, rem_shift)`.
    rem_shift: Element offset (`1..1023`) of the first new element.

  Returns:
    A tuple `(stitched_32x128, next_carry_8x128)` containing 4 aligned output
    pages and the rotated 4th page carrying `[0, rem_shift)` to the next step.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
  keep_mask = ((rows << jnp.int32(7)) + cols) >= jnp.int32(rem_shift)
  rot = [
      vmem_utils.rotate_page_1024(
          quad_pages_32x128[j * PAGE_ROWS : (j + 1) * PAGE_ROWS, :], rem_shift
      )
      for j in range(4)
  ]
  prevs = [carry_page_8x128, rot[0], rot[1], rot[2]]
  out_quad = [jnp.where(keep_mask, rot[j], prevs[j]) for j in range(4)]
  return jnp.concatenate(out_quad, axis=0), rot[3]


def shift_and_stitch_single_page(
    page_8x128: jax.Array,
    carry_page_8x128: jax.Array,
    rem_shift: int | jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Shifts a single `(8, 128)` page right by `rem_shift` and stitches carry."""
  rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
  keep_mask = ((rows << jnp.int32(7)) + cols) >= jnp.int32(rem_shift)
  rot = vmem_utils.rotate_page_1024(page_8x128, rem_shift)
  return jnp.where(keep_mask, rot, carry_page_8x128), rot


def _drain_tiered_out_dmas(
    state_smem_ref: Any,
    src_ref: Any,
    out_hbm_ref: Any,
    out_dma_sem: Any,
    *,
    can_256kb: bool,
    can_64kb: bool,
) -> None:
  """Waits for all in-flight `256 KiB`, `64 KiB`, and `4 KiB` output DMAs."""
  # Zero-offset waits drain arbitrary-offset transfers of identical byte size
  # because Mosaic DMA semaphores account in transferred bytes.
  dma_tiers = [(2, PAGE_ROWS)]
  if can_64kb:
    dma_tiers.insert(0, (1, TILE_ROWS))
  if can_256kb:
    dma_tiers.insert(0, (0, 4 * TILE_ROWS))
  for slot_i, n_rows in dma_tiers:

    def _wait_dma(_, unused_state, rows_k=n_rows):
      del unused_state
      pltpu.make_async_copy(
          src_ref.at[pl.ds(0, rows_k), :],
          out_hbm_ref.at[pl.ds(0, rows_k), :],
          out_dma_sem,
      ).wait()
      return jnp.int32(0)

    jax.lax.fori_loop(0, state_smem_ref[0, slot_i], _wait_dma, jnp.int32(0))
    state_smem_ref[0, slot_i] = jnp.int32(0)


def _copy_aligned_blocks_to_hbm(
    src_vmem_ref: Any,
    out_hbm_ref: Any,
    hbm_blk_start: jax.Array,
    full_blks: jax.Array,
    out_dma_sem: Any,
    state_smem_ref: Any,
    *,
    can_256kb: bool,
    can_64kb: bool,
    async_mode: bool,
) -> None:
  """Writes `full_blks` pages using `256 KB`, `64 KB`, and `4 KB` DMAs."""
  num_256kb, num_64kb_total, num_64kb_only, num_4kb_only, rem_start = (
      decompose_aligned_dma_tiers(
          full_blks, can_256kb=can_256kb, can_64kb=can_64kb
      )
  )

  def _copy_span(blk_off, n_rows: int):
    src_slice = src_vmem_ref.at[pl.ds(blk_off * PAGE_ROWS, n_rows), :]
    dst_slice = out_hbm_ref.at[
        pl.ds((hbm_blk_start + blk_off) * PAGE_ROWS, n_rows), :
    ]
    if async_mode:
      pltpu.make_async_copy(src_slice, dst_slice, out_dma_sem).start()
    else:
      pltpu.async_copy(src_slice, dst_slice, out_dma_sem).wait()

  if can_256kb:
    jax.lax.fori_loop(
        0,
        num_256kb,
        lambda q_i, _: (_copy_span(q_i << jnp.int32(6), 4 * TILE_ROWS), 0)[1],
        0,
    )
  if can_64kb:
    jax.lax.fori_loop(
        num_256kb << jnp.int32(2),
        num_64kb_total,
        lambda m_i, _: (_copy_span(m_i << jnp.int32(4), TILE_ROWS), 0)[1],
        0,
    )
  jax.lax.fori_loop(
      rem_start,
      full_blks,
      lambda b_i, _: (_copy_span(b_i, PAGE_ROWS), 0)[1],
      0,
  )
  if async_mode:
    state_smem_ref[0, 0] = num_256kb
    state_smem_ref[0, 1] = num_64kb_only
    state_smem_ref[0, 2] = num_4kb_only


def _mask_and_pad_vmem_tail(
    buf_in_ref: Any,
    cnt_u: jax.Array,
    target_blks: jax.Array,
    pad_blk: jax.Array,
    lin_idx: jax.Array,
) -> None:
  """Pads `buf_in_ref` from `cnt_u` up to `target_blks * 1024` with sentinel."""
  full_valid_blks = jax.lax.shift_right_logical(cnt_u, jnp.int32(10))
  tail_elems = cnt_u & jnp.int32(1023)

  def _mask_partial():
    cur_b = buf_in_ref[pl.ds(full_valid_blks * PAGE_ROWS, PAGE_ROWS), :]
    buf_in_ref[pl.ds(full_valid_blks * PAGE_ROWS, PAGE_ROWS), :] = jnp.where(
        lin_idx < tail_elems, cur_b, pad_blk
    )
    return full_valid_blks + jnp.int32(1)

  pad_start = jax.lax.cond(
      tail_elems > jnp.int32(0), _mask_partial, lambda: full_valid_blks
  )

  def _pad_blk(b_i, _):
    buf_in_ref[pl.ds(b_i * PAGE_ROWS, PAGE_ROWS), :] = pad_blk
    return jnp.int32(0)

  jax.lax.fori_loop(pad_start, target_blks, _pad_blk, jnp.int32(0))


def _stage_shifted_bucket_output(
    buf_a_ref: Any,
    buf_out_ref: Any,
    rem_vmem_ref: Any,
    *,
    cnt_u: jax.Array,
    rem_prev: jax.Array,
    full_blks: jax.Array,
    new_rem: jax.Array,
) -> None:
  """Shifts sorted bucket pages in `buf_a_ref` by `rem_prev` into `buf_out`."""
  # Writes trailing `final_carry` into `buf_out_ref[num_blocks_u]` (requiring
  # `BUCKET_CAP_BLOCKS + 1 = 1,025` pages in `buf_out_ref` when a full `1M`
  # bucket has `rem_prev > 0`) so `buf_out_ref[full_blks]` always holds the
  # `new_rem` carry-over elements for both `num_blocks_u - 1` and `num_blocks_u`
  # cases.
  num_blocks_u = jax.lax.shift_right_logical(
      cnt_u + jnp.int32(1023), jnp.int32(10)
  )
  num_quads_u = jax.lax.shift_right_logical(num_blocks_u, jnp.int32(2))

  def _shift_quad(q_i, carry_vreg):
    base_b = q_i << jnp.int32(2)
    quad_in = buf_a_ref[pl.ds(base_b * PAGE_ROWS, 4 * PAGE_ROWS), :]
    stitched, next_carry = shift_and_stitch_quad_pages(
        quad_in, carry_vreg, rem_prev
    )
    buf_out_ref[pl.ds(base_b * PAGE_ROWS, 4 * PAGE_ROWS), :] = stitched
    return next_carry

  carry_after_quads = jax.lax.fori_loop(
      0, num_quads_u, _shift_quad, rem_vmem_ref[...]
  )

  def _shift_block(b_i, carry_vreg):
    blk = buf_a_ref[pl.ds(b_i * PAGE_ROWS, PAGE_ROWS), :]
    stitched, next_carry = shift_and_stitch_single_page(
        blk, carry_vreg, rem_prev
    )
    buf_out_ref[pl.ds(b_i * PAGE_ROWS, PAGE_ROWS), :] = stitched
    return next_carry

  final_carry = jax.lax.fori_loop(
      num_quads_u << jnp.int32(2), num_blocks_u, _shift_block, carry_after_quads
  )
  clamped_num_blks = jnp.minimum(
      jnp.maximum(num_blocks_u, jnp.int32(0)), jnp.int32(BUCKET_CAP_BLOCKS)
  )
  buf_out_ref[pl.ds(clamped_num_blks * PAGE_ROWS, PAGE_ROWS), :] = final_carry

  def _save_rem_out():
    clamped_full_blks = jnp.minimum(
        jnp.maximum(full_blks, jnp.int32(0)), jnp.int32(BUCKET_CAP_BLOCKS)
    )
    rem_vmem_ref[...] = buf_out_ref[
        pl.ds(clamped_full_blks * PAGE_ROWS, PAGE_ROWS), :
    ]

  jax.lax.cond(new_rem > jnp.int32(0), _save_rem_out, lambda: None)


def run_bucket_leaf_pass2(
    buckets_hbm: jax.Array,
    fine_state: jax.Array,
    *,
    num_fine_buckets: int,
    is_stable: bool,
    out_rows: int | None = None,
    out_2d: jax.Array | None = None,
    rem_vmem: jax.Array | None = None,
    pass2_info_smem: jax.Array | None = None,
    use_zero_gap_smem: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Sorts `num_fine_buckets` HBM buckets in VMEM and writes contiguous output.

  VMEM buffer lifecycle (~16 MiB total; requires `>= 20 MiB` usable VMEM):
    - `buf_in` (`4 MiB`): Single-buffer input reused to prefetch bucket `u + 1`
      as soon as bucket `u`'s tiles are consumed into VREGs / workspace.
    - `buf_a` + `buf_b_i32` (`8 MiB`): In-VMEM sort workspace (`<= 16K`,
      `4/8/16`-tile merge-exchange `<= 256K`, or `1M` striped engine).
    - `buf_out` (`4 MiB + 4 KiB`): Shifted output staging for async HBM writes
      when `rem_prev > 0`.

  Preconditions: callers must verify `0 <= fine_state[STATE_ELEM_COUNT, u] <=
  BUCKET_CAP_ELEMS` (Pass 2 clamps `cnt_u` without overflow reporting) and
  ensure `target_out_rows` covers all emitted output pages.

  Args:
    buckets_hbm: `(num_fine_buckets * 8192, 128)` HBM bucket buffer with valid
      elements densely packed in `[0, cnt_u)` per bucket.
    fine_state: `(4, num_fine_buckets)` SMEM state whose `STATE_ELEM_COUNT` row
      stores the exact valid element count of each bucket.
    num_fine_buckets: Number of buckets to sort and emit.
    is_stable: Whether to preserve relative arrival order of equal keys.
    out_rows: Output row count when allocating a fresh output buffer (`out_2d`
      is `None`), or `None` when writing into a preallocated `out_2d`.
    out_2d: Preallocated output HBM buffer aliased in-place for 2-level sorting,
      or `None` to allocate a new `(out_rows, 128)` buffer.
    rem_vmem: Optional carry-over `(8, 128)` partial page from a prior
      super-bucket, or `None` to start with an empty pad page.
    pass2_info_smem: Optional `(1, 4)` SMEM `[global_blk, is_last, rem_prev, 0]`
      carry-over state across super-buckets, or `None` for standalone 1-level
      sorting (`global_blk=0, is_last=1, rem_prev=0`).
    use_zero_gap_smem: Optional `(1, 4)` SMEM flag whose `[0, 0] != 0` selects
      zero-gap encoding vs raw IEEE-754 encoding at runtime.

  Returns:
    A tuple `(out_2d, next_rem_vmem, next_pass2_info_smem)` containing the
    sorted 2D HBM output buffer, the updated `(8, 128)` remainder page in VMEM,
    and the updated `(1, 4)` SMEM carry-over state (when `is_last != 0`, records
    `(final_blk, is_last, final_rem, 0)` prior to flushing the final partial
    page).
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(buckets_hbm.dtype)
  hbm_pivots.validate_hbm_vmem_capacity()
  if num_fine_buckets <= 0:
    raise ValueError(
        f"num_fine_buckets must be positive, got {num_fine_buckets}."
    )
  if (
      buckets_hbm.ndim != 2
      or buckets_hbm.shape[1] != PAGE_LANES
      or buckets_hbm.shape[0] < num_fine_buckets * BUCKET_CAP_ROWS
  ):
    raise ValueError(
        "buckets_hbm must have shape (rows >="
        f" {num_fine_buckets * BUCKET_CAP_ROWS}, {PAGE_LANES}), got"
        f" {buckets_hbm.shape}."
    )
  if (
      fine_state.ndim != 2
      or fine_state.shape[0] < 4
      or fine_state.shape[1] < num_fine_buckets
  ):
    raise ValueError(
        f"fine_state must have shape (>= 4, >= {num_fine_buckets}), got"
        f" {fine_state.shape}."
    )
  alias_out = out_2d is not None
  if out_2d is not None:
    target_out_rows = out_2d.shape[0]
  elif out_rows is not None:
    target_out_rows = out_rows
  else:
    raise ValueError("Either out_rows or out_2d must be provided.")
  if target_out_rows < PAGE_ROWS or target_out_rows % PAGE_ROWS != 0:
    raise ValueError(
        "target_out_rows must be a positive multiple of"
        f" {PAGE_ROWS}, got {target_out_rows}."
    )

  if rem_vmem is None:
    rem_vmem = vmem_utils.pad_block_8x128(orig_dtype)
  if pass2_info_smem is None:
    pass2_info_smem = jnp.array([[0, 1, 0, 0]], dtype=jnp.int32)

  has_zero_gap_flag = use_zero_gap_smem is not None
  can_256kb = target_out_rows >= 4 * TILE_ROWS
  can_64kb = target_out_rows >= TILE_ROWS

  def _pass2_kernel(*args):
    idx = 0
    hbm_buckets_ref = args[idx]
    fine_state_smem = args[idx + 1]
    idx += 2 + int(alias_out)  # Skip aliased input ref if present.
    rem_in_vmem_ref = args[idx]
    pass2_info_in_smem = args[idx + 1]
    idx += 2
    zero_gap_smem_ref = args[idx] if has_zero_gap_flag else None
    idx += int(has_zero_gap_flag)
    out_hbm_ref = args[idx]
    rem_out_vmem_ref = args[idx + 1]
    pass2_info_out_smem = args[idx + 2]
    scratch_refs = args[idx + 3 :]
    use_zero_gap = (
        zero_gap_smem_ref[0, 0] != jnp.int32(0)
        if zero_gap_smem_ref is not None
        else None
    )
    (
        buf_in_ref,
        buf_a_ref,
        buf_b_i32_ref,
        buf_out_ref,
        rem_vmem_ref,
        state_smem_ref,
        in_dma_sem,
        out_dma_sem,
    ) = scratch_refs

    rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
    lin_idx = (rows << jnp.int32(7)) + cols
    pad_blk = vmem_utils.pad_block_8x128(orig_dtype)

    rem_vmem_ref[...] = rem_in_vmem_ref[...]
    init_global_blk = pass2_info_in_smem[0, _PASS2_GLOBAL_BLK]
    init_rem_prev = pass2_info_in_smem[0, _PASS2_REM_PREV]
    for k_i in range(3):
      state_smem_ref[0, k_i] = jnp.int32(0)

    # Read only the `256 KB` (`64K`-element) strata that actually contain valid
    # data for bucket `u`, avoiding HBM traffic on unused bucket slack.
    def _bucket_strata(u) -> jax.Array:
      cnt_u = jnp.maximum(fine_state_smem[STATE_ELEM_COUNT, u], jnp.int32(0))
      return jnp.minimum(
          jax.lax.shift_right_logical(cnt_u + jnp.int32(65535), jnp.int32(16)),
          jnp.int32(16),
      )

    def _start_bucket_read(u):
      def _start_s(s_i, _):
        src_row = (u * BUCKET_CAP_BLOCKS + s_i * 64) * PAGE_ROWS
        pltpu.make_async_copy(
            hbm_buckets_ref.at[pl.ds(src_row, 4 * TILE_ROWS), :],
            buf_in_ref.at[pl.ds(s_i * 4 * TILE_ROWS, 4 * TILE_ROWS), :],
            in_dma_sem,
        ).start()
        return jnp.int32(0)

      jax.lax.fori_loop(0, _bucket_strata(u), _start_s, jnp.int32(0))

    def _wait_bucket_read(u):
      def _wait_s(_, unused_state):
        del unused_state
        # Offset 0 drains any `256 KiB` stratum via byte-counting DMA semaphore.
        pltpu.make_async_copy(
            hbm_buckets_ref.at[pl.ds(0, 4 * TILE_ROWS), :],
            buf_in_ref.at[pl.ds(0, 4 * TILE_ROWS), :],
            in_dma_sem,
        ).wait()
        return jnp.int32(0)

      jax.lax.fori_loop(0, _bucket_strata(u), _wait_s, jnp.int32(0))

    # Pipelined single-buffer prefetch: reuse `buf_in_ref` to start async HBM
    # reads for bucket `u + 1` as soon as bucket `u`'s tiles are consumed into
    # VREGs or scratch VMEM (overlapping reads with merge/output, saving 4 MiB).
    def _prefetch_next_u(u):
      jax.lax.cond(
          u + jnp.int32(1) < jnp.int32(num_fine_buckets),
          lambda: _start_bucket_read(u + jnp.int32(1)),
          lambda: None,
      )

    def _drain_pending_out():
      _drain_tiered_out_dmas(
          state_smem_ref,
          buf_out_ref,
          out_hbm_ref,
          out_dma_sem,
          can_256kb=can_256kb,
          can_64kb=can_64kb,
      )

    def _sort_bucket_16k(u, cnt_u):
      _mask_and_pad_vmem_tail(
          buf_in_ref, cnt_u, jnp.int32(16), pad_blk, lin_idx
      )
      raw_tile = buf_in_ref[pl.ds(0, TILE_ROWS), :]
      _prefetch_next_u(u)
      buf_a_ref[pl.ds(0, TILE_ROWS), :] = hbm_pivots.sort_16k_tile_for_hbm(
          raw_tile, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
      )

    def _sort_bucket_merge_exchange(u, cnt_u, num_tiles: int):
      _mask_and_pad_vmem_tail(
          buf_in_ref, cnt_u, jnp.int32(num_tiles * 16), pad_blk, lin_idx
      )
      transpose_planar_sort.sort_tiles_merge_exchange_in_vmem(
          buf_in_ref,
          buf_a_ref,
          num_tiles=num_tiles,
          orig_dtype=orig_dtype,
          is_stable=is_stable,
          on_input_consumed=lambda: _prefetch_next_u(u),
          use_zero_gap=use_zero_gap,
      )

    def _sort_bucket_1m(u, cnt_u):
      num_active_strata = jax.lax.shift_right_logical(
          cnt_u + jnp.int32(65535), jnp.int32(16)
      )
      _mask_and_pad_vmem_tail(
          buf_in_ref, cnt_u, num_active_strata * jnp.int32(64), pad_blk, lin_idx
      )
      transpose_planar_sort.sort_1m_in_vmem(
          buf_in_ref,
          buf_a_ref,
          buf_b_i32_ref,
          num_active_strata=num_active_strata,
          orig_dtype=orig_dtype,
          is_stable=is_stable,
          on_input_consumed=lambda: _prefetch_next_u(u),
          use_zero_gap=use_zero_gap,
      )

    _start_bucket_read(jnp.int32(0))

    def _bucket_body(u, carry):
      global_blk, rem_prev = carry
      cnt_u = jnp.minimum(
          jnp.maximum(fine_state_smem[STATE_ELEM_COUNT, u], jnp.int32(0)),
          jnp.int32(BUCKET_CAP_ELEMS),
      )
      _wait_bucket_read(u)
      total_valid = rem_prev + cnt_u
      # `cnt_u <= 1,048,576` and `rem_prev <= 1,023` -> `total_valid < 1,025 *
      # 1,024`, so `full_blks <= 1,024 == BUCKET_CAP_BLOCKS` without loss.
      full_blks = jnp.minimum(
          jax.lax.shift_right_logical(total_valid, jnp.int32(10)),
          jnp.int32(BUCKET_CAP_BLOCKS),
      )
      new_rem = total_valid & jnp.int32(1023)

      def _process_non_empty():
        jax.lax.cond(
            cnt_u <= jnp.int32(TILE_ELEMS),
            lambda: _sort_bucket_16k(u, cnt_u),
            lambda: jax.lax.cond(
                cnt_u <= jnp.int32(4 * TILE_ELEMS),
                lambda: _sort_bucket_merge_exchange(u, cnt_u, 4),
                lambda: jax.lax.cond(
                    cnt_u <= jnp.int32(8 * TILE_ELEMS),
                    lambda: _sort_bucket_merge_exchange(u, cnt_u, 8),
                    lambda: jax.lax.cond(
                        cnt_u <= jnp.int32(16 * TILE_ELEMS),
                        lambda: _sort_bucket_merge_exchange(u, cnt_u, 16),
                        lambda: _sort_bucket_1m(u, cnt_u),
                    ),
                ),
            ),
        )
        _drain_pending_out()

        # Aligned (`rem_prev == 0`) writes copy directly from `buf_a_ref` so
        # they must be synchronous before bucket `u + 1` overwrites `buf_a_ref`;
        # shifted (`rem_prev > 0`) writes stage into `buf_out_ref` (untouched by
        # sorting) so HBM writes overlap asynchronously with sorting `u + 1`.
        def _aligned_out():
          jax.lax.cond(
              full_blks > jnp.int32(0),
              lambda: _copy_aligned_blocks_to_hbm(
                  buf_a_ref,
                  out_hbm_ref,
                  global_blk,
                  full_blks,
                  out_dma_sem,
                  state_smem_ref,
                  can_256kb=can_256kb,
                  can_64kb=can_64kb,
                  async_mode=False,
              ),
              lambda: None,
          )

          def _save_rem_a():
            clamped_full_blks = jnp.minimum(
                jnp.maximum(full_blks, jnp.int32(0)),
                jnp.int32(BUCKET_CAP_BLOCKS - 1),
            )
            rem_vmem_ref[...] = buf_a_ref[
                pl.ds(clamped_full_blks * PAGE_ROWS, PAGE_ROWS), :
            ]

          jax.lax.cond(new_rem > jnp.int32(0), _save_rem_a, lambda: None)

        def _shifted_out():
          _stage_shifted_bucket_output(
              buf_a_ref,
              buf_out_ref,
              rem_vmem_ref,
              cnt_u=cnt_u,
              rem_prev=rem_prev,
              full_blks=full_blks,
              new_rem=new_rem,
          )
          jax.lax.cond(
              full_blks > jnp.int32(0),
              lambda: _copy_aligned_blocks_to_hbm(
                  buf_out_ref,
                  out_hbm_ref,
                  global_blk,
                  full_blks,
                  out_dma_sem,
                  state_smem_ref,
                  can_256kb=can_256kb,
                  can_64kb=can_64kb,
                  async_mode=True,
              ),
              lambda: None,
          )

        jax.lax.cond(rem_prev == jnp.int32(0), _aligned_out, _shifted_out)

      jax.lax.cond(
          cnt_u > jnp.int32(0),
          _process_non_empty,
          lambda: _prefetch_next_u(u),
      )
      return (global_blk + full_blks, new_rem)

    final_blk, final_rem = jax.lax.fori_loop(
        0, num_fine_buckets, _bucket_body, (init_global_blk, init_rem_prev)
    )
    _drain_pending_out()
    max_out_blk = jnp.int32(out_hbm_ref.shape[0] // PAGE_ROWS - 1)
    safe_final_blk = jnp.minimum(
        jnp.maximum(final_blk, jnp.int32(0)), max_out_blk
    )

    def _flush_final_partial():
      cur_rem = rem_vmem_ref[...]
      rem_vmem_ref[...] = jnp.where(lin_idx < final_rem, cur_rem, pad_blk)
      pltpu.async_copy(
          rem_vmem_ref.at[pl.ds(0, PAGE_ROWS), :],
          out_hbm_ref.at[pl.ds(safe_final_blk * PAGE_ROWS, PAGE_ROWS), :],
          out_dma_sem,
      ).wait()

    rem_out_vmem_ref[...] = rem_vmem_ref[...]
    pass2_info_out_smem[0, _PASS2_GLOBAL_BLK] = final_blk
    pass2_info_out_smem[0, _PASS2_IS_LAST] = pass2_info_in_smem[
        0, _PASS2_IS_LAST
    ]
    pass2_info_out_smem[0, _PASS2_REM_PREV] = final_rem
    pass2_info_out_smem[0, 3] = jnp.int32(0)
    is_last_super = pass2_info_in_smem[0, _PASS2_IS_LAST] != jnp.int32(0)
    jax.lax.cond(
        is_last_super & (final_rem > jnp.int32(0)),
        _flush_final_partial,
        lambda: None,
    )

  vmem_rem_in = pltpu.with_memory_space_constraint(rem_vmem, pltpu.VMEM)
  in_specs = [
      pl.BlockSpec(memory_space=pl.ANY),
      pl.BlockSpec(memory_space=pltpu.SMEM),
  ]
  inputs = [buckets_hbm, fine_state]
  alias_idx = len(inputs)
  if alias_out:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(out_2d)
  in_specs.extend([
      pl.BlockSpec(memory_space=pltpu.VMEM),
      pl.BlockSpec(memory_space=pltpu.SMEM),
  ])
  inputs.extend([vmem_rem_in, pass2_info_smem])
  if has_zero_gap_flag:
    assert use_zero_gap_smem is not None
    in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    inputs.append(use_zero_gap_smem)

  return pl.pallas_call(
      _pass2_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          scratch_shapes=[
              pltpu.VMEM((BUCKET_CAP_ROWS, PAGE_LANES), orig_dtype),
              pltpu.VMEM((BUCKET_CAP_ROWS, PAGE_LANES), orig_dtype),
              pltpu.VMEM((BUCKET_CAP_ROWS, PAGE_LANES), jnp.int32),
              pltpu.VMEM((BUCKET_CAP_ROWS + PAGE_ROWS, PAGE_LANES), orig_dtype),
              pltpu.VMEM((PAGE_ROWS, PAGE_LANES), orig_dtype),
              pltpu.SMEM((1, 4), jnp.int32),
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.DMA,
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct((target_out_rows, PAGE_LANES), orig_dtype),
          jax.ShapeDtypeStruct((PAGE_ROWS, PAGE_LANES), orig_dtype),
          jax.ShapeDtypeStruct((1, 4), jnp.int32),
      ],
      input_output_aliases={alias_idx: 0} if alias_out else {},
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=hbm_pivots.get_vmem_limit_bytes()
      ),
      name="hbm_bucket_leaf_pass2",
  )(*inputs)
