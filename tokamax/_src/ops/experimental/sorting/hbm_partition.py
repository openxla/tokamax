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
"""Out-of-core HBM bucket partitioning passes and in-place stability patching.

Streams unsorted HBM tiles into VMEM in `256 KiB` (`4 x 16K`) double-buffered
batches and scatters elements into range-partitioned HBM buckets using large
contiguous DMAs:
  - `append_chunk_to_paged_ring`: Pure single-bucket VREG barrel-shift helper
    that packs variable-length slices into full `4 KiB` (`1,024`-element) pages.
  - `fold_set_bits` & `for_each_set_bit`: Iterates over set bit indices (active
    quads, coarse groups, or fine buckets) in a 32-bit bitmask outside the inner
    compaction loop so per-bucket VPU compaction stays a single branchless,
    software-pipelined basic block.
  - `run_direct_bucket_pass1` (`*_with_flag`): 1-stage `32 KiB` ping-pong
    partitioner directly into `B <= 128` fine buckets (`1M < N <= 97.6M`),
    sorting each `16K` tile once instead of twice when all fine pivots fit in
    one `(8, 128)` key/rank VREG pair.
  - `run_super_bucket_pass1` (`*_with_flag`): Level-1 1-stage ping-pong
    partitioner into super-buckets (`out_2d` for primary buckets, `slack_hbm`
    for slack buckets), sharing the flat ping-pong kernel with direct Pass 1.
  - `run_cascaded_bucket_pass1` (`*_with_flag`): 2-stage VMEM cascade (`G`
    coarse groups -> `G * 32` fine buckets -> `16 KiB` or `32 KiB` HBM macro
    DMAs) when `B > 128`, shared by 1-level (up to `1B` on `>= 38 MiB` usable
    VMEM; lower on smaller-VMEM devices) and 2-level HBM sample sort.
  - `patch_zero_and_nan_stability_pallas`: Post-Pass-2 zero-extra-HBM repair
    kernel restoring exact `±0.0` and `NaN` bit patterns in arrival order when
    2-level stable `float32` sorting encounters subnormals or custom NaNs.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import vmem_utils

PAGE_ROWS = hbm_pivots.PAGE_ROWS
PAGE_LANES = hbm_pivots.PAGE_LANES
PAGE_ELEMS = hbm_pivots.PAGE_ELEMS
TILE_ROWS = hbm_pivots.TILE_ROWS
TILE_ELEMS = hbm_pivots.TILE_ELEMS
MACRO_PAGES = hbm_pivots.MACRO_PAGES
FINE_BUCKETS_PER_GROUP = hbm_pivots.FINE_BUCKETS_PER_GROUP
BUCKET_CAP_BLOCKS = hbm_pivots.BUCKET_CAP_BLOCKS
BUCKET_CAP_ROWS = hbm_pivots.BUCKET_CAP_ROWS
SUPER_MACRO_PAGES = hbm_pivots.SUPER_MACRO_PAGES

STATE_PARTIAL_FILL = hbm_pivots.STATE_PARTIAL_FILL
STATE_STAGE_SLOT = hbm_pivots.STATE_STAGE_SLOT
STATE_FLUSHED_MACROS = hbm_pivots.STATE_FLUSHED_MACROS
STATE_ELEM_COUNT = hbm_pivots.STATE_ELEM_COUNT
SPLIT_START_ROW = hbm_pivots.SPLIT_START_ROW
SPLIT_END_ROW = hbm_pivots.SPLIT_END_ROW
SPLIT_COUNT_ROW = hbm_pivots.SPLIT_COUNT_ROW

# Row indices of `(2, coarse_groups_padded + 2)` `coarse_state_smem`.
# Column `coarse_groups_padded` in row `_COARSE_PARTIAL_FILL` is overloaded as
# the scalar counter of in-flight fine-macro output DMAs (the final extra column
# is unused SMEM padding).
_COARSE_PARTIAL_FILL = 0
_COARSE_FULL_PAGES = 1

# Row indices of `(2, num_buckets)` `ctrl_smem_ref` in flat ping-pong Pass 1.
_CTRL_PENDING_ROW = 0  # Scalar counter at `[0, 0]` of in-flight output DMAs.
_CTRL_HALF_READY_ROW = 1  # Per-bucket ready half (`0`, `1`, or `-1`).

# 4 tiles (`64K` elements) per HBM prefetch batch.
_BATCH_TILES = 4
_DIRECT_MACRO_PAGES = 8  # 32 KiB per ping-pong HBM DMA half.
_CASCADED_WIDE_MACRO_PAGES = 8  # 32 KiB HBM macro DMAs when VMEM allows.
_CASCADED_WIDE_MACRO_HEADROOM_BYTES = 8 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class _BucketRing:
  """Compile-time bundle of VMEM/SMEM refs for one bucket compaction stage."""

  partial_ref: Any
  ring_ref: Any
  ring_pages: int
  state_smem: Any
  fill_row: int
  slot_row: int
  wrap_slot: bool = False


@dataclasses.dataclass(frozen=True)
class _InputStream:
  """Compile-time bundle for double-buffered 4-tile HBM-to-VMEM input DMAs."""

  vmem_0: Any
  vmem_1: Any
  sem_0: Any
  sem_1: Any
  batch_rows: int
  start_dma: Callable[[jax.Array, int, Any, Any], None]
  wait_dma: Callable[[jax.Array, int, Any, Any], None]


def append_chunk_to_paged_ring(
    pair_pages_16x128: jax.Array,
    start_offset: int | jax.Array,
    step_count: int | jax.Array,
    partial_page: jax.Array,
    fill_count: int | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Appends `step_count <= 1024` elements into a bucket's `(8, 128)` page.

  Extracts the `1,024`-element window starting at `start_offset & 1023` across
  two consecutive source pages (`pair_pages_16x128`), barrel-rotates it so the
  first new element lands at `fill_count`, and merges with `partial_page`.
  Only indices `< next_fill` in `next_partial` are valid; trailing lanes are
  overwritten by subsequent appends or masked with
  `vmem_utils.pad_block_8x128(orig_dtype)` during drain.

  Args:
    pair_pages_16x128: `(16, 128)` array holding two adjacent `(8, 128)` pages.
    start_offset: Starting element index (`s0 = start_offset & 1023` within the
      first `(8, 128)` page of `pair_pages_16x128`).
    step_count: Number of elements to append (`0 <= step_count <= 1024`).
    partial_page: Existing `(8, 128)` partial page with `fill_count` valid
      elements in row-major prefix `[0, fill_count)`.
    fill_count: Current valid element count in `partial_page` (`0..1023`).

  Returns:
    A tuple `(next_partial, completed_page, next_fill, page_emitted)` where
    `page_emitted` is True iff `fill_count + step_count >= 1024` (meaning
    `completed_page` holds a full `1,024`-element page ready to flush).
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
  lin_idx = (rows << jnp.int32(7)) + cols

  s0 = jnp.int32(start_offset) & jnp.int32(1023)
  fill_i32 = jnp.int32(fill_count)
  step_i32 = jnp.int32(step_count)

  # Stitch `[s0, 1024)` from page 0 and `[0, s0)` from page 1 into one `1,024`
  # ring, then rotate by `(fill_i32 - s0) mod 1024`: elements filling the rest
  # of `partial_page` land at `[fill_i32, 1024)`, while any overflow past 1,024
  # wraps directly to `[0, next_fill)` of `rotated`.
  combined = jnp.where(
      lin_idx < s0,
      pair_pages_16x128[PAGE_ROWS : 2 * PAGE_ROWS, :],
      pair_pages_16x128[0:PAGE_ROWS, :],
  )
  rotated = vmem_utils.rotate_page_1024(
      combined, (fill_i32 - s0) & jnp.int32(1023)
  )
  new_total = fill_i32 + step_i32
  fits_in_partial = new_total < jnp.int32(PAGE_ELEMS)
  completed_page = jnp.where(lin_idx >= fill_i32, rotated, partial_page)
  next_partial = jnp.where(fits_in_partial, completed_page, rotated)
  next_fill = jnp.where(
      fits_in_partial, new_total, new_total - jnp.int32(PAGE_ELEMS)
  )
  return next_partial, completed_page, next_fill, ~fits_in_partial


def fold_set_bits(
    mask: int | jax.Array,
    init_carry: Any,
    body_fn: Callable[[jax.Array, Any], Any],
) -> Any:
  """Folds `body_fn(bit_idx, carry)` in ascending order over set bits."""
  mask_u32 = jnp.uint32(mask)

  def _step(state):
    cur_m, carry = state
    lsb = cur_m & (jnp.uint32(0) - cur_m)
    bit_idx = jnp.int32(31) - jax.lax.clz(lsb).astype(jnp.int32)
    return cur_m ^ lsb, body_fn(bit_idx, carry)

  _, final_carry = jax.lax.while_loop(
      lambda s: s[0] != jnp.uint32(0), _step, (mask_u32, init_carry)
  )
  return final_carry


def for_each_set_bit(
    mask: int | jax.Array,
    body_fn: Callable[[jax.Array], None],
) -> None:
  """Calls `body_fn(bit_idx)` in ascending order for each set bit in `mask`."""
  fold_set_bits(
      mask, jnp.int32(0), lambda bit_idx, carry: (body_fn(bit_idx), carry)[1]
  )


def _start_dma(src_ref, src_row, dst_ref, dst_row, n_rows: int, sem) -> None:
  pltpu.make_async_copy(
      src_ref.at[pl.ds(src_row, n_rows), :],
      dst_ref.at[pl.ds(dst_row, n_rows), :],
      sem,
  ).start()


def _wait_dma(src_ref, src_row, dst_ref, dst_row, n_rows: int, sem) -> None:
  pltpu.make_async_copy(
      src_ref.at[pl.ds(src_row, n_rows), :],
      dst_ref.at[pl.ds(dst_row, n_rows), :],
      sem,
  ).wait()


def _sync_dma(src_ref, src_row, dst_ref, dst_row, n_rows: int, sem) -> None:
  copy = pltpu.make_async_copy(
      src_ref.at[pl.ds(src_row, n_rows), :],
      dst_ref.at[pl.ds(dst_row, n_rows), :],
      sem,
  )
  copy.start()
  copy.wait()


def _drain_pending_dmas(
    pending_smem_ref: Any,
    pending_row: int,
    pending_col: int,
    src_ref: Any,
    dst_ref: Any,
    dma_rows: int,
    dma_sem: Any,
) -> None:
  """Waits for all in-flight uniform-size async DMAs tracked in SMEM."""
  # Mosaic TPU DMA semaphores account in transferred bytes rather than per-copy
  # handles, so waiting with a `(dma_rows, 128)` descriptor matches any
  # in-flight transfer of that identical chunk size (even across primary/slack).
  pending = pending_smem_ref[pending_row, pending_col]
  jax.lax.fori_loop(
      0,
      pending,
      lambda _, _s: (_wait_dma(src_ref, 0, dst_ref, 0, dma_rows, dma_sem), 0)[
          1
      ],
      jnp.int32(0),
  )
  pending_smem_ref[pending_row, pending_col] = jnp.int32(0)


def _append_to_ring(
    ring: _BucketRing,
    bucket_idx: jax.Array,
    pair_b: jax.Array,
    l_pos: jax.Array,
    step_cnt: jax.Array,
    cur_part: jax.Array,
    fill_val: jax.Array,
    slot_val: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Appends up to `1,024` elements into a bucket's VMEM ring slot."""
  next_part, full_page, next_fill, emitted = append_chunk_to_paged_ring(
      pair_b, l_pos, step_cnt, cur_part, fill_val
  )
  # Write `full_page` unconditionally so quad compaction stays branchless; safe
  # because `slot_val` always points to an idle (non-DMA-ing) slot and only
  # advances when `emitted` is True.
  clamped_slot = jnp.minimum(
      jnp.maximum(slot_val, jnp.int32(0)), jnp.int32(ring.ring_pages - 1)
  )
  ring.ring_ref[
      pl.ds(
          (bucket_idx * ring.ring_pages + clamped_slot) * PAGE_ROWS, PAGE_ROWS
      ),
      :,
  ] = full_page
  raw_next_slot = jnp.where(emitted, slot_val + jnp.int32(1), slot_val)
  if ring.wrap_slot:
    next_slot = jnp.where(
        raw_next_slot == jnp.int32(ring.ring_pages),
        jnp.int32(0),
        raw_next_slot,
    )
  else:
    next_slot = raw_next_slot
  ring.state_smem[ring.fill_row, bucket_idx] = next_fill
  ring.state_smem[ring.slot_row, bucket_idx] = next_slot
  return next_part, raw_next_slot, emitted


def _load_quad_inputs(
    ring: _BucketRing,
    splits_smem: Any,
    sp_row_off: int,
    src_vmem: Any,
    src_base_row: jax.Array | int,
    split_base: jax.Array,
    state_base: jax.Array,
    *,
    accum_count_row: int | None = None,
) -> tuple[
    jax.Array,
    list[jax.Array],
    list[jax.Array],
    list[jax.Array],
    list[jax.Array],
    list[jax.Array],
]:
  """Hoists all 4 VMEM/SMEM loads for a branchless bucket-compaction quad."""
  # Reads a 2-page `(16, 128)` window at `min(l_j >> 10, 15)`; callers allocate
  # a `+ PAGE_ROWS` guard page filled with `pad_blk` at the end of `src_vmem`
  # so page-15 reads never go out of bounds on the last tile.
  part_quad = ring.partial_ref[pl.ds(state_base * PAGE_ROWS, 4 * PAGE_ROWS), :]
  l_vals, cnt_vals, fill_vals, slot_vals, pair_vals = [], [], [], [], []
  for j in range(4):
    sj = split_base + jnp.int32(j)
    bj = state_base + jnp.int32(j)
    lj = splits_smem[sp_row_off + SPLIT_START_ROW, sj]
    cntj = splits_smem[sp_row_off + SPLIT_COUNT_ROW, sj]
    if accum_count_row is not None:
      ring.state_smem[accum_count_row, bj] = (
          ring.state_smem[accum_count_row, bj] + cntj
      )
    m0j = jnp.minimum(
        jax.lax.shift_right_logical(lj, jnp.int32(10)), jnp.int32(15)
    )
    l_vals.append(lj)
    cnt_vals.append(cntj)
    fill_vals.append(ring.state_smem[ring.fill_row, bj])
    slot_vals.append(ring.state_smem[ring.slot_row, bj])
    pair_vals.append(
        src_vmem[pl.ds(src_base_row + m0j * PAGE_ROWS, 2 * PAGE_ROWS), :]
    )
  return part_quad, l_vals, cnt_vals, fill_vals, slot_vals, pair_vals


def _drain_overflow(
    ring: _BucketRing,
    bucket_idx: jax.Array,
    l_start: jax.Array,
    r_end: jax.Array,
    src_vmem: Any,
    src_base_row: jax.Array | int,
    init_carry: Any,
    on_step: Callable[[jax.Array, jax.Array, Any], Any],
) -> Any:
  """Streams elements past the first `1,024` of a skewed bucket slice."""

  def _chunk(state):
    pos, carry = state
    step = jnp.minimum(r_end - pos, jnp.int32(PAGE_ELEMS))
    m0 = jnp.minimum(
        jax.lax.shift_right_logical(pos, jnp.int32(10)), jnp.int32(15)
    )
    pair_b = src_vmem[pl.ds(src_base_row + m0 * PAGE_ROWS, 2 * PAGE_ROWS), :]
    partial_page = ring.partial_ref[pl.ds(bucket_idx * PAGE_ROWS, PAGE_ROWS), :]
    next_part, raw_slot, emitted = _append_to_ring(
        ring,
        bucket_idx,
        pair_b,
        pos,
        step,
        partial_page,
        ring.state_smem[ring.fill_row, bucket_idx],
        ring.state_smem[ring.slot_row, bucket_idx],
    )
    ring.partial_ref[pl.ds(bucket_idx * PAGE_ROWS, PAGE_ROWS), :] = next_part
    return pos + step, on_step(raw_slot, emitted, carry)

  _, final_carry = jax.lax.while_loop(
      lambda s: s[0] < r_end,
      _chunk,
      (l_start + jnp.int32(PAGE_ELEMS), init_carry),
  )
  return final_carry


def _sort_and_split_tile_in_vmem(
    vmem_batch_ref: Any,
    splits_vmem_ref: Any,
    ht: int,
    orig_dtype: jnp.dtype,
    pk_vreg: jax.Array,
    pr_vreg: jax.Array,
    *,
    t_idx: jax.Array,
    valid_cnt: jax.Array,
    num_buckets: int,
    is_stable: bool,
    is_full: bool,
    rank_shift: int = 14,
    use_scaled_rank: bool = False,
    sp_vmem_ref: Any = None,
    tile_lin: jax.Array | None = None,
    use_zero_gap: jax.Array | None = None,
) -> None:
  """Sorts tile `ht` in place and writes its `(8, 128)` bucket split table."""
  raw_t = vmem_batch_ref[pl.ds(ht * TILE_ROWS, TILE_ROWS), :]
  if sp_vmem_ref is not None:
    v_mask = (
        (tile_lin < valid_cnt)
        if (not is_full and tile_lin is not None)
        else None
    )
    sp_vmem_ref[...] = sp_vmem_ref[...] | vmem_utils.special_f32_mask_8x128_i32(
        raw_t, v_mask
    )
  s_t, k_t = hbm_pivots.sort_16k_tile_for_hbm_with_split_keys(
      raw_t, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )
  vmem_batch_ref[pl.ds(ht * TILE_ROWS, TILE_ROWS), :] = s_t
  splits_vmem_ref[pl.ds(ht * PAGE_ROWS, PAGE_ROWS), :] = (
      hbm_pivots.compute_tile_bucket_splits(
          s_t,
          orig_dtype,
          pk_vreg,
          pr_vreg,
          tile_base_rank=t_idx << jnp.int32(rank_shift),
          valid_in_tile=valid_cnt,
          num_buckets=num_buckets,
          is_full_tile=is_full,
          use_scaled_rank=use_scaled_rank,
          sorted_keys_t_i32=k_t,
      )
  )


def _sort_split_and_copy_batch(
    vmem_batch_ref: Any,
    base_t_idx: jax.Array,
    splits_vmem_ref: Any,
    splits_smem_ref: Any,
    splits_sem_0: Any,
    splits_sem_1: Any,
    sort_and_split_tile: Callable[[Any, int, jax.Array], None],
    compact_tile: Callable[[Any, int], None],
    before_compact: Callable[[], None] | None = None,
) -> None:
  """Sorts 4 tiles in two 2-tile halves to overlap VMEM->SMEM split copies."""
  # `before_compact` runs while split-table DMAs are in flight to overlap
  # draining prior output DMAs with VMEM->SMEM split transfers.
  half_rows = 2 * PAGE_ROWS
  for ht in range(2):
    sort_and_split_tile(vmem_batch_ref, ht, base_t_idx + jnp.int32(ht))
  _start_dma(splits_vmem_ref, 0, splits_smem_ref, 0, half_rows, splits_sem_0)
  for ht in range(2, 4):
    sort_and_split_tile(vmem_batch_ref, ht, base_t_idx + jnp.int32(ht))
  _start_dma(
      splits_vmem_ref,
      half_rows,
      splits_smem_ref,
      half_rows,
      half_rows,
      splits_sem_1,
  )
  if before_compact is not None:
    before_compact()
  _wait_dma(splits_vmem_ref, 0, splits_smem_ref, 0, half_rows, splits_sem_0)
  for ht in range(2):
    compact_tile(vmem_batch_ref, ht)
  _wait_dma(
      splits_vmem_ref,
      half_rows,
      splits_smem_ref,
      half_rows,
      half_rows,
      splits_sem_1,
  )
  for ht in range(2, 4):
    compact_tile(vmem_batch_ref, ht)


def _stream_double_buffered_batches(
    stream: _InputStream,
    num_full_batches: int | jax.Array,
    process_batch: Callable[[Any, jax.Array], None],
) -> None:
  """Streams 4-tile HBM batches through two ping-pong VMEM input buffers."""
  # Prefetches batch `b + 1` into the idle buffer while the VPU processes `b`.
  # Supports compile-time `int` counts (eliding dead branches) and runtime SMEM.
  is_static = isinstance(num_full_batches, int)
  num_batches_i32 = jnp.int32(num_full_batches)
  b_rows = stream.batch_rows
  if is_static:
    num_batch_pairs = num_full_batches // 2
    rem_full_batches = num_full_batches % 2
    if num_full_batches > 0:
      stream.start_dma(jnp.int32(0), b_rows, stream.vmem_0, stream.sem_0)
  else:
    num_batch_pairs = jax.lax.shift_right_logical(num_batches_i32, jnp.int32(1))
    rem_full_batches = num_batches_i32 & jnp.int32(1)
    jax.lax.cond(
        num_batches_i32 > jnp.int32(0),
        lambda: stream.start_dma(
            jnp.int32(0), b_rows, stream.vmem_0, stream.sem_0
        ),
        lambda: None,
    )

  def _pair_body(pair_idx, _):
    b0 = pair_idx * jnp.int32(2)
    b1 = b0 + jnp.int32(1)
    b0_row = b0 * jnp.int32(b_rows)
    b1_row = b1 * jnp.int32(b_rows)
    stream.start_dma(b1_row, b_rows, stream.vmem_1, stream.sem_1)
    stream.wait_dma(b0_row, b_rows, stream.vmem_0, stream.sem_0)
    process_batch(stream.vmem_0, b0 * jnp.int32(_BATCH_TILES))
    jax.lax.cond(
        b0 + jnp.int32(2) < num_batches_i32,
        lambda: stream.start_dma(
            (b0 + jnp.int32(2)) * jnp.int32(b_rows),
            b_rows,
            stream.vmem_0,
            stream.sem_0,
        ),
        lambda: None,
    )
    stream.wait_dma(b1_row, b_rows, stream.vmem_1, stream.sem_1)
    process_batch(stream.vmem_1, b1 * jnp.int32(_BATCH_TILES))
    return jnp.int32(0)

  if not is_static or num_batch_pairs > 0:
    jax.lax.fori_loop(0, num_batch_pairs, _pair_body, jnp.int32(0))

  def _finish_last():
    b_last = num_batches_i32 - jnp.int32(1)
    stream.wait_dma(
        b_last * jnp.int32(b_rows), b_rows, stream.vmem_0, stream.sem_0
    )
    process_batch(stream.vmem_0, b_last * jnp.int32(_BATCH_TILES))

  if is_static:
    if rem_full_batches == 1:
      _finish_last()
  else:
    jax.lax.cond(rem_full_batches == jnp.int32(1), _finish_last, lambda: None)


def _stream_static_tiles_with_tail(
    stream: _InputStream,
    n_elems: int,
    can_batch4: bool,
    in_hbm_ref: Any,
    tail_vmem_ref: Any | None,
    dma_tail_from_hbm: bool,
    pad_blk: jax.Array,
    process_batch: Callable[[Any, jax.Array], None],
    process_single_tile: Callable[[jax.Array, jax.Array, bool], None],
    before_single_tile: Callable[[], None] | None = None,
) -> None:
  """Streams full 4-tile batches, remaining full tiles, and optional tail."""
  num_full_tiles = n_elems // TILE_ELEMS
  rem_elems = n_elems - num_full_tiles * TILE_ELEMS
  num_full_batches = (num_full_tiles // _BATCH_TILES) if can_batch4 else 0
  rem_full_start = num_full_batches * _BATCH_TILES
  _stream_double_buffered_batches(stream, num_full_batches, process_batch)

  if rem_full_start < num_full_tiles:

    def _rem_full_body(t_idx, _):
      if before_single_tile is not None:
        before_single_tile()
      stream.start_dma(
          t_idx * TILE_ROWS, TILE_ROWS, stream.vmem_0, stream.sem_0
      )
      stream.wait_dma(t_idx * TILE_ROWS, TILE_ROWS, stream.vmem_0, stream.sem_0)
      process_single_tile(t_idx, jnp.int32(TILE_ELEMS), True)
      return jnp.int32(0)

    jax.lax.fori_loop(
        rem_full_start, num_full_tiles, _rem_full_body, jnp.int32(0)
    )

  if rem_elems > 0:
    if before_single_tile is not None:
      before_single_tile()
    if tail_vmem_ref is not None:
      stream.vmem_0[pl.ds(0, TILE_ROWS), :] = tail_vmem_ref[...]
    elif dma_tail_from_hbm:
      for p_pad in range(16):
        stream.vmem_0[pl.ds(p_pad * PAGE_ROWS, PAGE_ROWS), :] = pad_blk
      _sync_dma(
          in_hbm_ref,
          num_full_tiles * TILE_ROWS,
          stream.vmem_0,
          0,
          rem_elems // PAGE_LANES,
          stream.sem_0,
      )
    else:
      _sync_dma(
          in_hbm_ref,
          num_full_tiles * TILE_ROWS,
          stream.vmem_0,
          0,
          TILE_ROWS,
          stream.sem_0,
      )
    process_single_tile(jnp.int32(num_full_tiles), jnp.int32(rem_elems), False)


def _drain_staged_bucket_tail(
    ring: _BucketRing,
    bucket_idx: jax.Array,
    pad_blk: jax.Array,
    lin_idx: jax.Array,
    macro_pages: int,
    num_halves: int,
    flush_half_sync: Callable[[jax.Array, jax.Array], None],
) -> None:
  """Pads and flushes a bucket's remaining partial page and active DMA half."""
  stage_pages = num_halves * macro_pages
  fill_u = ring.state_smem[ring.fill_row, bucket_idx]
  slot_u = ring.state_smem[ring.slot_row, bucket_idx]

  def _flush_partial_page():
    partial_page = ring.partial_ref[pl.ds(bucket_idx * PAGE_ROWS, PAGE_ROWS), :]
    clamped_slot = jnp.minimum(
        jnp.maximum(slot_u, jnp.int32(0)), jnp.int32(stage_pages - 1)
    )
    ring.ring_ref[
        pl.ds((bucket_idx * stage_pages + clamped_slot) * PAGE_ROWS, PAGE_ROWS),
        :,
    ] = jnp.where(lin_idx < fill_u, partial_page, pad_blk)
    ring.state_smem[ring.fill_row, bucket_idx] = jnp.int32(0)
    raw_next_slot = slot_u + jnp.int32(1)
    jax.lax.cond(
        raw_next_slot == jnp.int32(macro_pages),
        lambda: flush_half_sync(bucket_idx, jnp.int32(0)),
        lambda: None,
    )
    if num_halves == 2:
      jax.lax.cond(
          raw_next_slot == jnp.int32(stage_pages),
          lambda: flush_half_sync(bucket_idx, jnp.int32(1)),
          lambda: None,
      )
    ring.state_smem[ring.slot_row, bucket_idx] = jnp.where(
        raw_next_slot == jnp.int32(stage_pages), jnp.int32(0), raw_next_slot
    )

  jax.lax.cond(fill_u > jnp.int32(0), _flush_partial_page, lambda: None)
  new_slot = ring.state_smem[ring.slot_row, bucket_idx]
  if num_halves == 2:
    in_hi = new_slot >= jnp.int32(macro_pages)
    rem_in_half = jnp.where(in_hi, new_slot - jnp.int32(macro_pages), new_slot)
    active_half = jnp.where(in_hi, jnp.int32(1), jnp.int32(0))
  else:
    rem_in_half = new_slot
    active_half = jnp.int32(0)

  def _flush_rem_half():
    base_sl = active_half * jnp.int32(macro_pages)

    def _pad_sl(sl, _):
      ring.ring_ref[
          pl.ds(
              (bucket_idx * stage_pages + base_sl + sl) * PAGE_ROWS, PAGE_ROWS
          ),
          :,
      ] = pad_blk
      return jnp.int32(0)

    jax.lax.fori_loop(rem_in_half, macro_pages, _pad_sl, jnp.int32(0))
    flush_half_sync(bucket_idx, active_half)

  jax.lax.cond(rem_in_half > jnp.int32(0), _flush_rem_half, lambda: None)


def _run_flat_bucket_pass1(
    x_2d: jax.Array,
    pivots_2d: jax.Array,
    n_elems: int,
    *,
    num_buckets: int,
    macro_pages: int,
    bucket_cap_blocks: int,
    is_stable: bool,
    primary_out_rows: int,
    num_buckets_in_primary: int,
    use_scaled_rank: bool,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
    return_special_flag: bool = False,
    use_zero_gap_smem: jax.Array | None = None,
    primary_out_alias: jax.Array | None = None,
    secondary_out_alias: jax.Array | None = None,
    kernel_name: str,
) -> tuple[jax.Array, ...]:
  """Shared 1-stage ping-pong HBM partitioner for `4 <= B <= 128` buckets."""
  # Streams 4-tile (`256 KiB`) batches through double-buffered VMEM, sorts each
  # `16K` tile in VREGs, splits across `num_buckets` in one VREG binary search,
  # and compacts 4 buckets per branchless quad into ping-pong staging rings.
  # Because `macro_pages >= 8 > _BATCH_TILES = 4`, non-overflow compaction emits
  # `<= 4` pages per batch and switches at most one half-buffer before the next
  # batch drains pending DMAs; rare `> 1,024`-element slices unconditionally
  # drain in-flight DMAs first and flush synchronously via `_drain_ovf`.
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_2d.dtype)
  if dma_tail_from_hbm and (n_elems % PAGE_ELEMS != 0):
    raise ValueError(
        "dma_tail_from_hbm=True requires n_elems to be a multiple of"
        f" {PAGE_ELEMS}, got {n_elems}."
    )
  if num_buckets <= 0 or num_buckets > PAGE_LANES or num_buckets % 4 != 0:
    raise ValueError(
        "num_buckets must be a positive multiple of 4 <= 128, got"
        f" {num_buckets}."
    )
  if macro_pages < _DIRECT_MACRO_PAGES:
    raise ValueError(
        f"macro_pages must be >= {_DIRECT_MACRO_PAGES}, got {macro_pages}."
    )
  if bucket_cap_blocks < macro_pages or bucket_cap_blocks % macro_pages != 0:
    raise ValueError(
        f"bucket_cap_blocks ({bucket_cap_blocks}) must be a positive multiple"
        f" of macro_pages ({macro_pages})."
    )
  if num_buckets_in_primary <= 0 or num_buckets_in_primary > num_buckets:
    raise ValueError(
        f"num_buckets_in_primary ({num_buckets_in_primary}) must be in"
        f" [1, {num_buckets}]."
    )

  has_secondary_out = num_buckets_in_primary < num_buckets
  alias_primary = primary_out_alias is not None
  alias_secondary = has_secondary_out and (secondary_out_alias is not None)
  has_zero_gap_flag = use_zero_gap_smem is not None
  check_special = (
      return_special_flag and is_stable and (orig_dtype == jnp.float32)
  )
  macro_rows = macro_pages * PAGE_ROWS
  stage_pages = 2 * macro_pages
  stage_rows = stage_pages * PAGE_ROWS
  cap_macros = bucket_cap_blocks // macro_pages
  num_quads = num_buckets // 4
  rank_shift = 10 if use_scaled_rank else 14

  b_rows = _BATCH_TILES * TILE_ROWS
  can_batch4 = x_2d.shape[0] >= b_rows
  in_buf_rows = b_rows if can_batch4 else TILE_ROWS
  use_vmem_tail = (
      tail_tile_2d is not None
      and not dma_tail_from_hbm
      and (n_elems % TILE_ELEMS) > 0
  )
  if not use_vmem_tail:
    req_rows = (
        (n_elems // PAGE_ELEMS) * PAGE_ROWS
        if dma_tail_from_hbm
        else ((n_elems + TILE_ELEMS - 1) // TILE_ELEMS) * TILE_ROWS
    )
    if x_2d.shape[0] < req_rows:
      raise ValueError(
          f"{kernel_name} requires x_2d rows >= {req_rows} when tail_tile_2d is"
          f" unused, got {x_2d.shape}."
      )

  def _flat_pass1_kernel(*args):
    idx = 0
    in_hbm_ref = args[idx]
    idx += 1
    tail_vmem_ref = args[idx] if use_vmem_tail else None
    idx += int(use_vmem_tail)
    pivots_vmem_ref = args[idx]
    idx += 1
    zero_gap_smem_ref = args[idx] if has_zero_gap_flag else None
    idx += int(has_zero_gap_flag) + int(alias_primary) + int(alias_secondary)
    primary_out_ref = args[idx]
    idx += 1
    secondary_out_ref = args[idx] if has_secondary_out else primary_out_ref
    idx += int(has_secondary_out)
    state_smem = args[idx]
    idx += 1
    special_flag_smem = args[idx] if return_special_flag else None
    idx += int(return_special_flag)
    scratch = args[idx:]
    (
        vmem_in_0_ref,
        vmem_in_1_ref,
        partial_ref,
        stage_ref,
        batch_splits_vmem_ref,
        ctrl_smem_ref,
        batch_splits_smem_ref,
        in_sem_0,
        in_sem_1,
        splits_sem_0,
        splits_sem_1,
        out_dma_sem,
        *opt_sp_scratch,
    ) = scratch
    sp_vmem_ref = opt_sp_scratch[0] if check_special else None
    use_zero_gap = (
        zero_gap_smem_ref[0, 0] != jnp.int32(0)
        if zero_gap_smem_ref is not None
        else None
    )

    ring = _BucketRing(
        partial_ref,
        stage_ref,
        stage_pages,
        state_smem,
        STATE_PARTIAL_FILL,
        STATE_STAGE_SLOT,
        wrap_slot=True,
    )
    rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
    lin_idx = (rows << jnp.int32(7)) + cols
    if check_special:
      tile_lin = (
          jax.lax.broadcasted_iota(jnp.int32, (TILE_ROWS, PAGE_LANES), 0) << 7
      ) + jax.lax.broadcasted_iota(jnp.int32, (TILE_ROWS, PAGE_LANES), 1)
    else:
      tile_lin = None
    if sp_vmem_ref is not None:
      sp_vmem_ref[...] = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
    pad_blk = vmem_utils.pad_block_8x128(orig_dtype)
    # Guard page after each 4-tile buffer for 2-page `(16, 128)` window reads.
    vmem_in_0_ref[pl.ds(in_buf_rows, PAGE_ROWS), :] = pad_blk
    vmem_in_1_ref[pl.ds(in_buf_rows, PAGE_ROWS), :] = pad_blk

    def _init_bucket(u, _):
      for r_i in range(4):
        state_smem[r_i, u] = jnp.int32(0)
      ctrl_smem_ref[_CTRL_PENDING_ROW, u] = jnp.int32(0)
      ctrl_smem_ref[_CTRL_HALF_READY_ROW, u] = jnp.int32(-1)
      return jnp.int32(0)

    jax.lax.fori_loop(0, num_buckets, _init_bucket, jnp.int32(0))

    pk_vreg = pivots_vmem_ref[pl.ds(0, PAGE_ROWS), :]
    pr_vreg = pivots_vmem_ref[pl.ds(PAGE_ROWS, PAGE_ROWS), :]

    def _drain_pending_out():
      _drain_pending_dmas(
          ctrl_smem_ref,
          _CTRL_PENDING_ROW,
          0,
          stage_ref,
          primary_out_ref,
          macro_rows,
          out_dma_sem,
      )

    def _ready_half(emitted, raw_slot):
      return jnp.where(
          emitted & (raw_slot == jnp.int32(macro_pages)),
          jnp.int32(0),
          jnp.where(
              emitted & (raw_slot == jnp.int32(stage_pages)),
              jnp.int32(1),
              jnp.int32(-1),
          ),
      )

    def _dma_half_to_hbm(u, half_idx, *, sync_wait: bool):
      # Overflow contract: clamp HBM macro index to `cap_macros - 1` so overflow
      # cannot write out of bounds, while leaving `STATE_FLUSHED_MACROS` and
      # `STATE_ELEM_COUNT` unclamped so the orchestrator detects overflow.
      m_idx = state_smem[STATE_FLUSHED_MACROS, u]
      safe_m = jnp.minimum(
          jnp.maximum(m_idx, jnp.int32(0)), jnp.int32(cap_macros - 1)
      )
      state_smem[STATE_FLUSHED_MACROS, u] = m_idx + jnp.int32(1)
      vmem_row = u * stage_rows + half_idx * macro_rows
      dma_fn = _sync_dma if sync_wait else _start_dma

      def _copy_to(dst_ref, dst_b):
        hbm_row = (dst_b * bucket_cap_blocks + safe_m * macro_pages) * PAGE_ROWS
        dma_fn(stage_ref, vmem_row, dst_ref, hbm_row, macro_rows, out_dma_sem)

      if has_secondary_out:
        jax.lax.cond(
            u < jnp.int32(num_buckets_in_primary),
            lambda: _copy_to(primary_out_ref, u),
            lambda: _copy_to(
                secondary_out_ref, u - jnp.int32(num_buckets_in_primary)
            ),
        )
      else:
        _copy_to(primary_out_ref, u)

      if not sync_wait:
        ctrl_smem_ref[_CTRL_PENDING_ROW, 0] = ctrl_smem_ref[
            _CTRL_PENDING_ROW, 0
        ] + jnp.int32(1)

    def _compact_tile(vmem_batch_ref, ht: int):
      tile_row_off = ht * TILE_ROWS
      sp_row_off = ht * PAGE_ROWS

      # Compact 4 buckets per iteration with zero inner branches so Mosaic
      # software-pipelines VPU barrel shifts and coalesces `(32, 128)` partial
      # VMEM I/O; rare `> 1,024` slices and DMA flushes set 1 bit per quad
      # (`<= 32` quads for `B <= 128`) and execute outside this loop.
      def _quad_body(q_idx, masks):
        ovf_mask, dma_mask = masks
        u_base = q_idx << jnp.int32(2)
        part_quad, l_vals, cnt_vals, fill_vals, slot_vals, pair_vals = (
            _load_quad_inputs(
                ring,
                batch_splits_smem_ref,
                sp_row_off,
                vmem_batch_ref,
                tile_row_off,
                u_base,
                u_base,
                accum_count_row=STATE_ELEM_COUNT,
            )
        )
        next_parts = []
        has_ovf = jnp.bool_(False)
        has_dma = jnp.bool_(False)
        for j in range(4):
          uj = u_base + jnp.int32(j)
          n_part, raw_slot, emitted = _append_to_ring(
              ring,
              uj,
              pair_vals[j],
              l_vals[j],
              jnp.minimum(cnt_vals[j], jnp.int32(PAGE_ELEMS)),
              part_quad[j * PAGE_ROWS : (j + 1) * PAGE_ROWS, :],
              fill_vals[j],
              slot_vals[j],
          )
          half_ready = _ready_half(emitted, raw_slot)
          next_parts.append(n_part)
          ctrl_smem_ref[_CTRL_HALF_READY_ROW, uj] = half_ready
          has_ovf = has_ovf | (cnt_vals[j] > jnp.int32(PAGE_ELEMS))
          has_dma = has_dma | (half_ready >= jnp.int32(0))

        partial_ref[pl.ds(u_base * PAGE_ROWS, 4 * PAGE_ROWS), :] = (
            jnp.concatenate(next_parts, axis=0)
        )
        q_bit = jnp.uint32(1) << q_idx.astype(jnp.uint32)
        return (
            jnp.where(has_ovf, ovf_mask | q_bit, ovf_mask),
            jnp.where(has_dma, dma_mask | q_bit, dma_mask),
        )

      ovf_qmask, dma_qmask = jax.lax.fori_loop(
          0, num_quads, _quad_body, (jnp.uint32(0), jnp.uint32(0))
      )

      def _flush_quad_dmas(q_idx):
        u_base = q_idx << jnp.int32(2)
        for j in range(4):
          uj = u_base + jnp.int32(j)
          h_ready = ctrl_smem_ref[_CTRL_HALF_READY_ROW, uj]
          jax.lax.cond(
              h_ready >= jnp.int32(0),
              lambda u_a=uj, h_a=h_ready: _dma_half_to_hbm(
                  u_a, h_a, sync_wait=False
              ),
              lambda: None,
          )

      jax.lax.cond(
          dma_qmask != jnp.uint32(0),
          lambda: for_each_set_bit(dma_qmask, _flush_quad_dmas),
          lambda: None,
      )

      def _drain_ovf():
        _drain_pending_out()

        def _ovf_quad(q_idx):
          u_base = q_idx << jnp.int32(2)
          for j in range(4):
            uj = u_base + jnp.int32(j)

            def _on_step(raw_slot, emitted, carry, u_a=uj):
              h_ready = _ready_half(emitted, raw_slot)
              jax.lax.cond(
                  h_ready >= jnp.int32(0),
                  lambda: _dma_half_to_hbm(u_a, h_ready, sync_wait=True),
                  lambda: None,
              )
              return carry

            _drain_overflow(
                ring,
                uj,
                batch_splits_smem_ref[sp_row_off + SPLIT_START_ROW, uj],
                batch_splits_smem_ref[sp_row_off + SPLIT_END_ROW, uj],
                vmem_batch_ref,
                tile_row_off,
                jnp.int32(0),
                _on_step,
            )

        for_each_set_bit(ovf_qmask, _ovf_quad)

      jax.lax.cond(ovf_qmask != jnp.uint32(0), _drain_ovf, lambda: None)

    def _sort_and_split(vmem_batch_ref, ht: int, t_idx, valid_cnt, is_full):
      _sort_and_split_tile_in_vmem(
          vmem_batch_ref,
          batch_splits_vmem_ref,
          ht,
          orig_dtype,
          pk_vreg,
          pr_vreg,
          t_idx=t_idx,
          valid_cnt=valid_cnt,
          num_buckets=num_buckets,
          is_stable=is_stable,
          is_full=is_full,
          rank_shift=rank_shift,
          use_scaled_rank=use_scaled_rank,
          sp_vmem_ref=sp_vmem_ref,
          tile_lin=tile_lin,
          use_zero_gap=use_zero_gap,
      )

    def _process_single_tile(t_idx, valid_cnt, is_full: bool):
      vmem_in_0_ref[pl.ds(TILE_ROWS, PAGE_ROWS), :] = pad_blk
      _sort_and_split(vmem_in_0_ref, 0, t_idx, valid_cnt, is_full)
      _sync_dma(
          batch_splits_vmem_ref,
          0,
          batch_splits_smem_ref,
          0,
          PAGE_ROWS,
          splits_sem_0,
      )
      _compact_tile(vmem_in_0_ref, 0)

    stream = _InputStream(
        vmem_in_0_ref,
        vmem_in_1_ref,
        in_sem_0,
        in_sem_1,
        b_rows,
        start_dma=lambda r, n, dst, sem: _start_dma(
            in_hbm_ref, r, dst, 0, n, sem
        ),
        wait_dma=lambda r, n, dst, sem: _wait_dma(
            in_hbm_ref, r, dst, 0, n, sem
        ),
    )
    _stream_static_tiles_with_tail(
        stream,
        n_elems,
        can_batch4,
        in_hbm_ref,
        tail_vmem_ref,
        dma_tail_from_hbm,
        pad_blk,
        process_batch=lambda buf, base_t: _sort_split_and_copy_batch(
            buf,
            base_t,
            batch_splits_vmem_ref,
            batch_splits_smem_ref,
            splits_sem_0,
            splits_sem_1,
            lambda b, ht, t_i: _sort_and_split(
                b, ht, t_i, jnp.int32(TILE_ELEMS), True
            ),
            _compact_tile,
            _drain_pending_out,
        ),
        process_single_tile=_process_single_tile,
        before_single_tile=_drain_pending_out,
    )
    _drain_pending_out()

    jax.lax.fori_loop(
        0,
        num_buckets,
        lambda u, _: (
            _drain_staged_bucket_tail(
                ring,
                u,
                pad_blk,
                lin_idx,
                macro_pages,
                2,
                lambda b_idx, h_idx: _dma_half_to_hbm(
                    b_idx, h_idx, sync_wait=True
                ),
            ),
            jnp.int32(0),
        )[1],
        jnp.int32(0),
    )
    if special_flag_smem is not None:
      vmem_utils.write_smem_flag(
          special_flag_smem,
          jnp.any(sp_vmem_ref[...] != jnp.int32(0)).astype(jnp.int32)
          if sp_vmem_ref is not None
          else jnp.int32(0),
      )

  vmem_pivots = pltpu.with_memory_space_constraint(pivots_2d, pltpu.VMEM)
  in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  inputs: list[jax.Array] = [x_2d]
  if use_vmem_tail:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
    inputs.append(pltpu.with_memory_space_constraint(tail_tile_2d, pltpu.VMEM))
  in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
  inputs.append(vmem_pivots)
  if has_zero_gap_flag:
    assert use_zero_gap_smem is not None
    in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    inputs.append(use_zero_gap_smem)

  aliases: dict[int, int] = {}
  if alias_primary:
    assert primary_out_alias is not None
    aliases[len(inputs)] = 0
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(primary_out_alias)
  if alias_secondary:
    assert secondary_out_alias is not None
    aliases[len(inputs)] = 1
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(secondary_out_alias)

  out_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  out_shape = [jax.ShapeDtypeStruct((primary_out_rows, PAGE_LANES), orig_dtype)]
  if has_secondary_out:
    secondary_out_rows = (
        (num_buckets - num_buckets_in_primary) * bucket_cap_blocks * PAGE_ROWS
    )
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(
        jax.ShapeDtypeStruct((secondary_out_rows, PAGE_LANES), orig_dtype)
    )
  out_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
  out_shape.append(jax.ShapeDtypeStruct((4, num_buckets), jnp.int32))
  if return_special_flag:
    out_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    out_shape.append(jax.ShapeDtypeStruct((1, 4), jnp.int32))

  scratch_shapes = [
      pltpu.VMEM((in_buf_rows + PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((in_buf_rows + PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((num_buckets * PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((num_buckets * stage_rows, PAGE_LANES), orig_dtype),
      pltpu.VMEM((_BATCH_TILES * PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.SMEM((2, num_buckets), jnp.int32),
      pltpu.SMEM((_BATCH_TILES * PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
  ]
  if check_special:
    scratch_shapes.append(pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.int32))
  return pl.pallas_call(
      _flat_pass1_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      out_shape=out_shape,
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=hbm_pivots.get_vmem_limit_bytes()
      ),
      name=kernel_name,
  )(*inputs)


def run_direct_bucket_pass1(
    x_2d: jax.Array,
    pivots_2d: jax.Array,
    n_elems: int,
    *,
    num_fine_buckets: int,
    is_stable: bool,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Partitions `x_2d` directly into `B <= 128` fine buckets in a single stage.

  When `num_fine_buckets <= 128` (`N <= 97.6M`, i.e.,
  `128 * TARGET_BUCKET_ELEMS`), all `B - 1` fine pivots fit in one `(8, 128)`
  key/rank VREG pair, avoiding a coarse-group VMEM sort and compaction pass.
  Each bucket owns a `64 KiB` (`16`-page) staging ring split into two `32 KiB`
  (`8`-page) ping-pong DMA halves.

  Args:
    x_2d: 2D HBM input covering at least the full `16K` tiles of `x` (or all
      padded tiles when `tail_tile_2d is None`).
    pivots_2d: `(16, 128)` flat pivot table from `extract_flat_pivots`.
    n_elems: Number of valid input elements in `x_2d`.
    num_fine_buckets: Number of fine buckets `B` (multiple of 4, `4 <= B <=
      128`).
    is_stable: Whether to preserve relative arrival order of equal keys.
    tail_tile_2d: Optional padded `(128, 128)` tail tile for zero-copy HBM views
      when `n_elems % 16384 != 0`.
    dma_tail_from_hbm: True when `n_elems` is a multiple of `1,024`
      (`PAGE_ELEMS`) so any partial `< 16K` tail is DMA'd directly from `x_2d`
      without `tail_tile_2d`.

  Returns:
    A tuple `(buckets_hbm, fine_state)` where `buckets_hbm` has shape
    `(B * 8192, 128)` and `fine_state[STATE_ELEM_COUNT, :]` holds exact
    unclamped bucket element counts (callers must check for `> 1M` overflow).
  """
  buckets_hbm, fine_state = _run_flat_bucket_pass1(
      x_2d,
      pivots_2d,
      n_elems,
      num_buckets=num_fine_buckets,
      macro_pages=_DIRECT_MACRO_PAGES,
      bucket_cap_blocks=BUCKET_CAP_BLOCKS,
      is_stable=is_stable,
      primary_out_rows=num_fine_buckets * BUCKET_CAP_ROWS,
      num_buckets_in_primary=num_fine_buckets,
      use_scaled_rank=False,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      kernel_name="hbm_direct_bucket_pass1",
  )
  return buckets_hbm, fine_state


def run_direct_bucket_pass1_with_flag(
    x_2d: jax.Array,
    pivots_2d: jax.Array,
    n_elems: int,
    *,
    num_fine_buckets: int,
    is_stable: bool,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs direct bucket Pass 1 and returns `(buckets, state, special_flag)`.

  Args:
    x_2d: Input `(R, 128)` HBM array (`float32` or `int32`).
    pivots_2d: Flat `(16, 128)` `(key, rank)` pivot table.
    n_elems: Valid element count in `x_2d` (plus optional `tail_tile_2d`).
    num_fine_buckets: Number of fine buckets (`4 <= B <= 128`, multiple of 4).
    is_stable: Whether equal keys preserve input arrival order.
    tail_tile_2d: Optional padded `(128, 128)` tail tile for non-tile lengths.
    dma_tail_from_hbm: When True, reads the tail tile from `tail_tile_2d` HBM.

  Returns:
    Tuple `(buckets, state, special_flag)` where `special_flag` is a `(1, 4)`
    `int32` SMEM array (`[0, 0] != 0` iff `is_stable` on `float32` saw valid
    subnormals or non-canonical NaNs).
  """
  buckets_hbm, fine_state, flag_smem = _run_flat_bucket_pass1(
      x_2d,
      pivots_2d,
      n_elems,
      num_buckets=num_fine_buckets,
      macro_pages=_DIRECT_MACRO_PAGES,
      bucket_cap_blocks=BUCKET_CAP_BLOCKS,
      is_stable=is_stable,
      primary_out_rows=num_fine_buckets * BUCKET_CAP_ROWS,
      num_buckets_in_primary=num_fine_buckets,
      use_scaled_rank=False,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      return_special_flag=True,
      kernel_name="hbm_direct_bucket_pass1",
  )
  return buckets_hbm, fine_state, flag_smem


def run_super_bucket_pass1(
    x_2d: jax.Array,
    tail_tile_2d: jax.Array | None,
    super_pivots_2d: jax.Array,
    *,
    n_elems: int,
    total_out_rows: int,
    num_super: int,
    super_in_out: int,
    super_cap_blocks: int,
    is_stable: bool,
    dma_tail_from_hbm: bool = False,
    out_2d_alias: jax.Array | None = None,
    slack_hbm_alias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Level 1: Splits `x_2d` into `num_super` super-buckets in `out_2d`/`slack`.

  Uses `1/16`-scaled arrival ranks (`idx >> 4`, advancing `1,024` units per
  `16K` tile) so composite `(key, arrival_rank)` pivot comparisons fit inside
  signed 32-bit integers up to `32B` elements. Each super-bucket owns a
  `2 * SUPER_MACRO_PAGES`-page ping-pong VMEM staging ring.

  Args:
    x_2d: 2D HBM input covering at least the full `16K` tiles of `x` (or all
      `ceil(n_elems / 1024) * 8` rows when `dma_tail_from_hbm=True`).
    tail_tile_2d: Optional padded `(128, 128)` tail tile when `n_elems` is not
      page-aligned.
    super_pivots_2d: `(16, 128)` super-bucket pivot table.
    n_elems: Total number of valid input elements.
    total_out_rows: Row count of `out_2d` (must be
      `>= super_in_out * super_cap_blocks * 8`).
    num_super: Total number of super-buckets (multiple of 4, `4 <= B <= 128`).
    super_in_out: Super-buckets placed in `out_2d` (`1 <= super_in_out <
      num_super`; remaining super-buckets go to `slack_hbm`).
    super_cap_blocks: Capacity per super-bucket in `1,024`-element pages
      (positive multiple of `SUPER_MACRO_PAGES`).
    is_stable: Whether to preserve relative arrival order of equal keys.
    dma_tail_from_hbm: True when `n_elems` is a multiple of `1,024`
      (`PAGE_ELEMS`) so any partial `< 16K` tail is DMA'd directly from `x_2d`.
    out_2d_alias: Optional preallocated `out_2d` buffer aliased in place.
    slack_hbm_alias: Optional preallocated `slack_hbm` buffer aliased in place.

  Returns:
    A tuple `(out_2d, slack_hbm, super_state)` with exact unclamped element
    counts in `super_state[STATE_ELEM_COUNT, :]`.
  """
  out_2d, slack_hbm, super_state = _run_flat_bucket_pass1(
      x_2d,
      super_pivots_2d,
      n_elems,
      num_buckets=num_super,
      macro_pages=SUPER_MACRO_PAGES,
      bucket_cap_blocks=super_cap_blocks,
      is_stable=is_stable,
      primary_out_rows=total_out_rows,
      num_buckets_in_primary=super_in_out,
      use_scaled_rank=True,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      primary_out_alias=out_2d_alias,
      secondary_out_alias=slack_hbm_alias,
      kernel_name="hbm_super_bucket_pass1",
  )
  return out_2d, slack_hbm, super_state


def run_super_bucket_pass1_with_flag(
    x_2d: jax.Array,
    tail_tile_2d: jax.Array | None,
    super_pivots_2d: jax.Array,
    *,
    n_elems: int,
    total_out_rows: int,
    num_super: int,
    super_in_out: int,
    super_cap_blocks: int,
    is_stable: bool,
    dma_tail_from_hbm: bool = False,
    use_zero_gap_smem: jax.Array | None = None,
    out_2d_alias: jax.Array | None = None,
    slack_hbm_alias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs Level-1 super-bucket Pass 1 returning `(out, slack, state, flag)`.

  Args:
    x_2d: Input `(R, 128)` HBM array (`float32` or `int32`).
    tail_tile_2d: Optional padded `(128, 128)` tail tile for non-tile lengths.
    super_pivots_2d: Flat `(16, 128)` super-bucket `(key, scaled_rank)` pivots.
    n_elems: Total valid element count.
    total_out_rows: Row height of the primary output HBM buffer `out`.
    num_super: Total number of super-buckets (`2 <= num_super <= 64`).
    super_in_out: Number of leading super-buckets placed inside `out`.
    super_cap_blocks: Capacity of each super-bucket in `4 KiB` pages.
    is_stable: Whether equal keys preserve input arrival order.
    dma_tail_from_hbm: When True, reads the tail tile from `tail_tile_2d` HBM.
    use_zero_gap_smem: Optional `(1, 4)` SMEM toggle (`1` for zero-gap encoding,
      `0` for raw signed-sortable keys).
    out_2d_alias: Optional pre-allocated HBM buffer donated for `out`.
    slack_hbm_alias: Optional pre-allocated HBM buffer donated for `slack`.

  Returns:
    Tuple `(out, slack, state, flag)` where `flag` is a `(1, 4)` `int32` SMEM
    array (`[0, 0] != 0` iff `is_stable` on `float32` saw valid subnormals or
    non-canonical NaNs).
  """
  out_2d, slack_hbm, super_state, flag_smem = _run_flat_bucket_pass1(
      x_2d,
      super_pivots_2d,
      n_elems,
      num_buckets=num_super,
      macro_pages=SUPER_MACRO_PAGES,
      bucket_cap_blocks=super_cap_blocks,
      is_stable=is_stable,
      primary_out_rows=total_out_rows,
      num_buckets_in_primary=super_in_out,
      use_scaled_rank=True,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      return_special_flag=True,
      use_zero_gap_smem=use_zero_gap_smem,
      primary_out_alias=out_2d_alias,
      secondary_out_alias=slack_hbm_alias,
      kernel_name="hbm_super_bucket_pass1",
  )
  return out_2d, slack_hbm, super_state, flag_smem


def _select_cascaded_macro_pages(
    coarse_groups_padded: int,
    num_fine_buckets: int,
) -> int:
  """Selects `32 KiB` (`8`-page) HBM macro DMAs when VMEM budget permits."""
  # Estimate wide-macro VMEM: `2 MiB` fixed input/splits/pivots + `132 KiB` per
  # coarse group (buffer + partial) + `36 KiB` per fine bucket (partial + 8-page
  # macro), requiring `8 MiB` compiler headroom below `get_vmem_limit_bytes()`.
  wide_vmem_bytes = (
      2 * 1024 * 1024
      + coarse_groups_padded * 132 * 1024
      + num_fine_buckets * (1 + _CASCADED_WIDE_MACRO_PAGES) * 4 * 1024
  )
  if (
      wide_vmem_bytes + _CASCADED_WIDE_MACRO_HEADROOM_BYTES
      <= hbm_pivots.get_vmem_limit_bytes()
  ):
    return _CASCADED_WIDE_MACRO_PAGES
  return MACRO_PAGES


def _run_cascaded_bucket_pass1_impl(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    pivots_2d: jax.Array,
    buckets_hbm: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_coarse_groups: int,
    is_stable: bool,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
    return_special_flag: bool = False,
    use_zero_gap_smem: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
  """Internal 2-stage cascaded Pass 1 with optional special-float flag."""
  # Pipeline overview:
  #   1. Double-buffered `256 KiB` (`4 x 16K`) HBM batch streaming into VMEM.
  #   2. Stage 1A: Sort each `16K` tile and scatter into `G` linear shift-down
  #      coarse VMEM buffers (`128 KiB` / `32` pages each).
  #   3. Stage 1B: Whenever a coarse buffer reaches `>= 16` pages (`16K` elems),
  #      sort those `16K` elements, scatter into its `32` fine buckets, flush
  #      `16 KiB`/`32 KiB` macro-DMAs asynchronously, and shift overflow down.
  #   4. Drain A (remaining coarse pages) -> Drain B (partial fine macros &
  #      exact unclamped `STATE_ELEM_COUNT`).
  # `num_coarse_groups` is validated `<= 64` (2 x 32-bit bitmasks) and VMEM-
  # capped by callers; `macro_pages` is a power of two for bit-shift counts.
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(primary_hbm_2d.dtype)
  if num_coarse_groups < 1 or num_coarse_groups > 64:
    raise ValueError(
        "run_cascaded_bucket_pass1 requires 1 <= num_coarse_groups <= 64, got"
        f" {num_coarse_groups}."
    )
  if (
      dma_tail_from_hbm
      and n_elems_static is not None
      and (n_elems_static % PAGE_ELEMS != 0)
  ):
    raise ValueError(
        "dma_tail_from_hbm=True requires n_elems_static to be a multiple of"
        f" {PAGE_ELEMS}, got {n_elems_static}."
    )
  has_secondary = secondary_hbm_2d is not None
  if n_elems_static is None and primary_hbm_2d.shape[0] < TILE_ROWS:
    raise ValueError(
        f"Dynamic cascaded Pass 1 requires primary_hbm_2d rows >= {TILE_ROWS},"
        f" got {primary_hbm_2d.shape}."
    )
  if has_secondary and secondary_hbm_2d.shape[0] < TILE_ROWS:
    raise ValueError(
        f"Cascaded Pass 1 requires secondary_hbm_2d rows >= {TILE_ROWS}, got"
        f" {secondary_hbm_2d.shape}."
    )
  alias_buckets = buckets_hbm is not None
  has_zero_gap_flag = use_zero_gap_smem is not None
  check_special = (
      return_special_flag and is_stable and (orig_dtype == jnp.float32)
  )
  batch_rows = _BATCH_TILES * TILE_ROWS
  can_batch4 = primary_hbm_2d.shape[0] >= batch_rows and (
      not has_secondary or secondary_hbm_2d.shape[0] >= batch_rows
  )
  num_fine_buckets = num_coarse_groups * FINE_BUCKETS_PER_GROUP
  # Pad `G` to a multiple of 4 for branchless 4-way quad compaction; dummy lanes
  # `>= num_coarse_groups` receive `cnt = 0` from `compute_tile_bucket_splits`.
  coarse_groups_padded = ((num_coarse_groups + 3) // 4) * 4
  num_coarse_quads = coarse_groups_padded // 4
  macro_pages = _select_cascaded_macro_pages(
      coarse_groups_padded, num_fine_buckets
  )
  macro_rows = macro_pages * PAGE_ROWS
  cap_macros = BUCKET_CAP_BLOCKS // macro_pages
  macro_elem_shift = (macro_pages * PAGE_ELEMS).bit_length() - 1

  # Each coarse buffer holds `< 16` pages before a tile and receives `<= 16` new
  # pages from one `16K` tile (`<= 31 < 32`), so `32` pages never overflow
  # before Stage 1B flushes `16` pages and shifts the remainder down.
  coarse_pages_cap = 32
  coarse_cap_rows = coarse_pages_cap * PAGE_ROWS

  use_vmem_tail = (
      not has_secondary
      and n_elems_static is not None
      and tail_tile_2d is not None
      and not dma_tail_from_hbm
      and (n_elems_static % TILE_ELEMS) > 0
  )
  if n_elems_static is not None and not has_secondary and not use_vmem_tail:
    req_rows = (
        (n_elems_static // PAGE_ELEMS) * PAGE_ROWS
        if dma_tail_from_hbm
        else ((n_elems_static + TILE_ELEMS - 1) // TILE_ELEMS) * TILE_ROWS
    )
    if primary_hbm_2d.shape[0] < req_rows:
      raise ValueError(
          "run_cascaded_bucket_pass1 requires primary_hbm_2d rows >="
          f" {req_rows} when tail_tile_2d is unused, got"
          f" {primary_hbm_2d.shape}."
      )

  def _pass1_kernel(*args):
    idx = 0
    in_hbm_ref = args[idx]
    idx += 1
    slack_hbm_ref = args[idx] if has_secondary else in_hbm_ref
    idx += int(has_secondary)
    tail_vmem_ref = args[idx] if use_vmem_tail else None
    idx += int(use_vmem_tail)
    pivots_vmem_ref = args[idx]
    idx += 1 + int(alias_buckets)  # Skip aliased input ref if present.
    info_smem_ref = args[idx]
    idx += 1
    zero_gap_smem_ref = args[idx] if has_zero_gap_flag else None
    idx += int(has_zero_gap_flag)
    hbm_buckets_ref = args[idx]
    fine_state_smem = args[idx + 1]
    idx += 2
    special_flag_smem = args[idx] if return_special_flag else None
    idx += int(return_special_flag)
    (  # pylint: disable=unbalanced-tuple-unpacking  # Variadic Pallas args.
        vmem_in_0_ref,
        vmem_in_1_ref,
        coarse_partial_ref,
        coarse_vmem_ref,
        fine_partial_ref,
        macro_stage_ref,
        batch_splits_vmem_ref,
        fine_splits_vmem_ref,
        coarse_state_smem,
        batch_splits_smem_ref,
        fine_splits_smem_ref,
        in_sem_0,
        in_sem_1,
        splits_sem_0,
        splits_sem_1,
        out_dma_sem,
        *opt_sp_scratch,
    ) = args[idx:]
    sp_vmem_ref = opt_sp_scratch[0] if check_special else None
    use_zero_gap = (
        zero_gap_smem_ref[0, 0] != jnp.int32(0)
        if zero_gap_smem_ref is not None
        else None
    )

    coarse_ring = _BucketRing(
        coarse_partial_ref,
        coarse_vmem_ref,
        coarse_pages_cap,
        coarse_state_smem,
        _COARSE_PARTIAL_FILL,
        _COARSE_FULL_PAGES,
    )
    fine_ring = _BucketRing(
        fine_partial_ref,
        macro_stage_ref,
        macro_pages,
        fine_state_smem,
        STATE_PARTIAL_FILL,
        STATE_STAGE_SLOT,
    )
    rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
    lin_idx = (rows << jnp.int32(7)) + cols
    if check_special:
      tile_lin = (
          jax.lax.broadcasted_iota(jnp.int32, (TILE_ROWS, PAGE_LANES), 0) << 7
      ) + jax.lax.broadcasted_iota(jnp.int32, (TILE_ROWS, PAGE_LANES), 1)
    else:
      tile_lin = None
    if sp_vmem_ref is not None:
      sp_vmem_ref[...] = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
    pad_blk = vmem_utils.pad_block_8x128(orig_dtype)
    vmem_in_0_ref[pl.ds(batch_rows, PAGE_ROWS), :] = pad_blk
    vmem_in_1_ref[pl.ds(batch_rows, PAGE_ROWS), :] = pad_blk

    def _init_coarse(g, _):
      coarse_state_smem[_COARSE_PARTIAL_FILL, g] = jnp.int32(0)
      coarse_state_smem[_COARSE_FULL_PAGES, g] = jnp.int32(0)
      return jnp.int32(0)

    jax.lax.fori_loop(0, coarse_groups_padded + 2, _init_coarse, jnp.int32(0))

    def _init_fine(u, _):
      for r_i in range(4):
        fine_state_smem[r_i, u] = jnp.int32(0)
      return jnp.int32(0)

    jax.lax.fori_loop(0, num_fine_buckets, _init_fine, jnp.int32(0))

    coarse_pk_vreg = pivots_vmem_ref[pl.ds(0, PAGE_ROWS), :]
    coarse_pr_vreg = pivots_vmem_ref[pl.ds(PAGE_ROWS, PAGE_ROWS), :]

    def _drain_pending_out_dmas():
      _drain_pending_dmas(
          coarse_state_smem,
          _COARSE_PARTIAL_FILL,
          coarse_groups_padded,
          macro_stage_ref,
          hbm_buckets_ref,
          macro_rows,
          out_dma_sem,
      )

    def _dma_fine_macro_to_hbm(u, *, sync_wait: bool):
      # Overflow contract: clamp HBM macro index to `cap_macros - 1` to avoid
      # OOB writes while keeping `STATE_FLUSHED_MACROS` unclamped for detection.
      m_idx = fine_state_smem[STATE_FLUSHED_MACROS, u]
      safe_m_idx = jnp.minimum(
          jnp.maximum(m_idx, jnp.int32(0)), jnp.int32(cap_macros - 1)
      )
      fine_state_smem[STATE_FLUSHED_MACROS, u] = m_idx + jnp.int32(1)
      fine_state_smem[STATE_STAGE_SLOT, u] = jnp.int32(0)
      hbm_row = (u * BUCKET_CAP_BLOCKS + safe_m_idx * macro_pages) * PAGE_ROWS
      dma_fn = _sync_dma if sync_wait else _start_dma
      dma_fn(
          macro_stage_ref,
          u * macro_rows,
          hbm_buckets_ref,
          hbm_row,
          macro_rows,
          out_dma_sem,
      )
      if not sync_wait:
        coarse_state_smem[_COARSE_PARTIAL_FILL, coarse_groups_padded] = (
            coarse_state_smem[_COARSE_PARTIAL_FILL, coarse_groups_padded]
            + jnp.int32(1)
        )

    def _flush_coarse_group_to_fine(g, t_idx, valid_in_tile, is_full: bool):
      """Stage 1B: Sorts 16K coarse buffer `g` and splits across 32 buckets."""
      raw_coarse_tile = coarse_vmem_ref[
          pl.ds(g * coarse_cap_rows, TILE_ROWS), :
      ]
      s_coarse_tile, k_coarse_t = (
          hbm_pivots.sort_16k_tile_for_hbm_with_split_keys(
              raw_coarse_tile,
              orig_dtype,
              is_stable=is_stable,
              use_zero_gap=use_zero_gap,
          )
      )
      coarse_vmem_ref[pl.ds(g * coarse_cap_rows, TILE_ROWS), :] = s_coarse_tile
      fine_pk_vreg = pivots_vmem_ref[
          pl.ds((2 + 2 * g) * PAGE_ROWS, PAGE_ROWS), :
      ]
      fine_pr_vreg = pivots_vmem_ref[
          pl.ds((3 + 2 * g) * PAGE_ROWS, PAGE_ROWS), :
      ]
      fine_splits_vmem_ref[...] = hbm_pivots.compute_tile_bucket_splits(
          s_coarse_tile,
          orig_dtype,
          fine_pk_vreg,
          fine_pr_vreg,
          tile_base_rank=t_idx << jnp.int32(14),
          valid_in_tile=valid_in_tile,
          num_buckets=FINE_BUCKETS_PER_GROUP,
          is_full_tile=is_full,
          sorted_keys_t_i32=k_coarse_t,
      )
      _start_dma(
          fine_splits_vmem_ref,
          0,
          fine_splits_smem_ref,
          0,
          PAGE_ROWS,
          splits_sem_0,
      )
      # Overlap draining single-buffered `fine_ring` output DMAs with the
      # fine-splits VMEM->SMEM transfer before Stage 1B overwrites macro slots.
      _drain_pending_out_dmas()
      _wait_dma(
          fine_splits_vmem_ref,
          0,
          fine_splits_smem_ref,
          0,
          PAGE_ROWS,
          splits_sem_0,
      )

      def _fine_quad_body(q_idx, masks):
        ovf_m, dma_m = masks
        k_base = q_idx << jnp.int32(2)
        u_base = (g << jnp.int32(5)) + k_base
        part_quad, l_vals, cnt_vals, fill_vals, slot_vals, pair_vals = (
            _load_quad_inputs(
                fine_ring,
                fine_splits_smem_ref,
                0,
                coarse_vmem_ref,
                g * coarse_cap_rows,
                k_base,
                u_base,
            )
        )
        next_parts = []
        for j in range(4):
          kj = k_base + jnp.int32(j)
          uj = u_base + jnp.int32(j)
          n_part, n_slot, _ = _append_to_ring(
              fine_ring,
              uj,
              pair_vals[j],
              l_vals[j],
              jnp.minimum(cnt_vals[j], jnp.int32(PAGE_ELEMS)),
              part_quad[j * PAGE_ROWS : (j + 1) * PAGE_ROWS, :],
              fill_vals[j],
              slot_vals[j],
          )
          next_parts.append(n_part)
          bitj = jnp.uint32(1) << kj.astype(jnp.uint32)
          ovf_m = jnp.where(
              cnt_vals[j] > jnp.int32(PAGE_ELEMS), ovf_m | bitj, ovf_m
          )
          dma_m = jnp.where(
              n_slot == jnp.int32(macro_pages), dma_m | bitj, dma_m
          )
        fine_partial_ref[pl.ds(u_base * PAGE_ROWS, 4 * PAGE_ROWS), :] = (
            jnp.concatenate(next_parts, axis=0)
        )
        return ovf_m, dma_m

      ovf_mask, dma_mask = jax.lax.fori_loop(
          0,
          FINE_BUCKETS_PER_GROUP // 4,
          _fine_quad_body,
          (jnp.uint32(0), jnp.uint32(0)),
      )
      for_each_set_bit(
          dma_mask,
          lambda k: _dma_fine_macro_to_hbm(
              (g << jnp.int32(5)) + k, sync_wait=False
          ),
      )

      def _drain_fine_overflow():
        _drain_pending_out_dmas()

        def _ovf_bucket(k):
          u = (g << jnp.int32(5)) + k

          def _on_step(n_slot, unused_emitted, carry):
            del unused_emitted
            jax.lax.cond(
                n_slot == jnp.int32(macro_pages),
                lambda: _dma_fine_macro_to_hbm(u, sync_wait=True),
                lambda: None,
            )
            return carry

          _drain_overflow(
              fine_ring,
              u,
              fine_splits_smem_ref[SPLIT_START_ROW, k],
              fine_splits_smem_ref[SPLIT_END_ROW, k],
              coarse_vmem_ref,
              g * coarse_cap_rows,
              jnp.int32(0),
              _on_step,
          )

        for_each_set_bit(ovf_mask, _ovf_bucket)

      jax.lax.cond(
          ovf_mask != jnp.uint32(0), _drain_fine_overflow, lambda: None
      )

    def _compact_tile_in_batch(vmem_batch_ref, base_t_idx, ht: int):
      """Stage 1A: Compacts sorted tile `ht` into `G` coarse VMEM buffers."""
      t_idx = base_t_idx + jnp.int32(ht)
      tile_row_off = ht * TILE_ROWS
      sp_row_off = ht * PAGE_ROWS

      def _coarse_quad_body(q_idx, masks):
        ovf_lo, ovf_hi, fl_lo, fl_hi = masks
        g_base = q_idx << jnp.int32(2)
        part_quad, l_vals, cnt_vals, fill_vals, pages_vals, pair_vals = (
            _load_quad_inputs(
                coarse_ring,
                batch_splits_smem_ref,
                sp_row_off,
                vmem_batch_ref,
                tile_row_off,
                g_base,
                g_base,
            )
        )
        next_parts = []
        quad_ovf = jnp.uint32(0)
        quad_fl = jnp.uint32(0)
        base_shift = (g_base & jnp.int32(31)).astype(jnp.uint32)
        for j in range(4):
          gj = g_base + jnp.int32(j)
          n_part, n_pages, _ = _append_to_ring(
              coarse_ring,
              gj,
              pair_vals[j],
              l_vals[j],
              jnp.minimum(cnt_vals[j], jnp.int32(PAGE_ELEMS)),
              part_quad[j * PAGE_ROWS : (j + 1) * PAGE_ROWS, :],
              fill_vals[j],
              pages_vals[j],
          )
          next_parts.append(n_part)
          bitj = jnp.uint32(1) << (base_shift + jnp.uint32(j))
          quad_ovf = jnp.where(
              cnt_vals[j] > jnp.int32(PAGE_ELEMS), quad_ovf | bitj, quad_ovf
          )
          quad_fl = jnp.where(n_pages >= jnp.int32(16), quad_fl | bitj, quad_fl)
        coarse_partial_ref[pl.ds(g_base * PAGE_ROWS, 4 * PAGE_ROWS), :] = (
            jnp.concatenate(next_parts, axis=0)
        )
        is_hi = q_idx >= jnp.int32(8)
        return (
            jnp.where(is_hi, ovf_lo, ovf_lo | quad_ovf),
            jnp.where(is_hi, ovf_hi | quad_ovf, ovf_hi),
            jnp.where(is_hi, fl_lo, fl_lo | quad_fl),
            jnp.where(is_hi, fl_hi | quad_fl, fl_hi),
        )

      ovf_lo, ovf_hi, fl_lo, fl_hi = jax.lax.fori_loop(
          0,
          num_coarse_quads,
          _coarse_quad_body,
          (jnp.uint32(0), jnp.uint32(0), jnp.uint32(0), jnp.uint32(0)),
      )

      def _drain_coarse_ovf_word(ovf_word, fl_word, g_offset):
        def _ovf_group(bit_idx, cur_fl):
          g = g_offset + bit_idx
          g_bit = jnp.uint32(1) << bit_idx.astype(jnp.uint32)
          return _drain_overflow(
              coarse_ring,
              g,
              batch_splits_smem_ref[sp_row_off + SPLIT_START_ROW, g],
              batch_splits_smem_ref[sp_row_off + SPLIT_END_ROW, g],
              vmem_batch_ref,
              tile_row_off,
              cur_fl,
              lambda n_pages, _em, fl_acc: jnp.where(
                  n_pages >= jnp.int32(16), fl_acc | g_bit, fl_acc
              ),
          )

        return fold_set_bits(ovf_word, fl_word, _ovf_group)

      fl_lo = jax.lax.cond(
          ovf_lo != jnp.uint32(0),
          lambda: _drain_coarse_ovf_word(ovf_lo, fl_lo, jnp.int32(0)),
          lambda: fl_lo,
      )
      if num_coarse_groups > 32:
        fl_hi = jax.lax.cond(
            ovf_hi != jnp.uint32(0),
            lambda: _drain_coarse_ovf_word(ovf_hi, fl_hi, jnp.int32(32)),
            lambda: fl_hi,
        )

      def _flush_coarse_group_and_shift(g):
        _flush_coarse_group_to_fine(g, t_idx, jnp.int32(TILE_ELEMS), True)
        rem_p = coarse_state_smem[_COARSE_FULL_PAGES, g] - jnp.int32(16)
        coarse_state_smem[_COARSE_FULL_PAGES, g] = rem_p

        def _shift_overflow(p_i, _):
          coarse_vmem_ref[
              pl.ds((g * coarse_pages_cap + p_i) * PAGE_ROWS, PAGE_ROWS), :
          ] = coarse_vmem_ref[
              pl.ds((g * coarse_pages_cap + 16 + p_i) * PAGE_ROWS, PAGE_ROWS),
              :,
          ]
          return jnp.int32(0)

        jax.lax.fori_loop(0, rem_p, _shift_overflow, jnp.int32(0))

      jax.lax.cond(
          fl_lo != jnp.uint32(0),
          lambda: for_each_set_bit(fl_lo, _flush_coarse_group_and_shift),
          lambda: None,
      )
      if num_coarse_groups > 32:
        jax.lax.cond(
            fl_hi != jnp.uint32(0),
            lambda: for_each_set_bit(
                fl_hi,
                lambda b: _flush_coarse_group_and_shift(jnp.int32(32) + b),
            ),
            lambda: None,
        )

    def _sort_and_split_coarse(vmem_batch_ref, ht: int, t_idx, valid_cnt, full):
      _sort_and_split_tile_in_vmem(
          vmem_batch_ref,
          batch_splits_vmem_ref,
          ht,
          orig_dtype,
          coarse_pk_vreg,
          coarse_pr_vreg,
          t_idx=t_idx,
          valid_cnt=valid_cnt,
          num_buckets=num_coarse_groups,
          is_stable=is_stable,
          is_full=full,
          sp_vmem_ref=sp_vmem_ref,
          tile_lin=tile_lin,
          use_zero_gap=use_zero_gap,
      )

    def _process_full_batch(vmem_batch_ref, base_t_idx):
      _sort_split_and_copy_batch(
          vmem_batch_ref,
          base_t_idx,
          batch_splits_vmem_ref,
          batch_splits_smem_ref,
          splits_sem_0,
          splits_sem_1,
          lambda buf, ht, t_i: _sort_and_split_coarse(
              buf, ht, t_i, jnp.int32(TILE_ELEMS), True
          ),
          lambda buf, ht: _compact_tile_in_batch(buf, base_t_idx, ht),
      )

    is_static_primary = (n_elems_static is not None) and (not has_secondary)
    if is_static_primary:
      use_secondary = jnp.int32(0)
      base_row_s = jnp.int32(0)
      valid_elems = jnp.int32(n_elems_static)
      num_tiles = jnp.int32((n_elems_static + TILE_ELEMS - 1) // TILE_ELEMS)
    else:
      use_secondary = info_smem_ref[0, 0]
      base_row_s = info_smem_ref[0, 1]
      valid_elems = info_smem_ref[0, 2]
      num_tiles = jax.lax.shift_right_logical(
          valid_elems + jnp.int32(TILE_ELEMS - 1), jnp.int32(14)
      )

    def _start_in_dma(row_off, n_rows: int, vmem_dst_ref, sem):
      src_r = jnp.maximum(base_row_s + row_off, jnp.int32(0))
      src_r0 = jnp.minimum(src_r, jnp.int32(in_hbm_ref.shape[0] - n_rows))
      if not has_secondary:
        _start_dma(in_hbm_ref, src_r0, vmem_dst_ref, 0, n_rows, sem)
        return
      src_r1 = jnp.minimum(src_r, jnp.int32(slack_hbm_ref.shape[0] - n_rows))
      jax.lax.cond(
          use_secondary == jnp.int32(0),
          lambda: _start_dma(in_hbm_ref, src_r0, vmem_dst_ref, 0, n_rows, sem),
          lambda: _start_dma(
              slack_hbm_ref, src_r1, vmem_dst_ref, 0, n_rows, sem
          ),
      )

    def _wait_in_dma(unused_row_off, n_rows: int, vmem_dst_ref, sem):
      del unused_row_off
      # Byte-counting DMA semaphore drains reads from primary or slack alike.
      _wait_dma(in_hbm_ref, 0, vmem_dst_ref, 0, n_rows, sem)

    def _process_single_coarse_tile(t_idx, valid_cnt, is_full: bool):
      vmem_in_0_ref[pl.ds(TILE_ROWS, PAGE_ROWS), :] = pad_blk
      _sort_and_split_coarse(vmem_in_0_ref, 0, t_idx, valid_cnt, is_full)
      _sync_dma(
          batch_splits_vmem_ref,
          0,
          batch_splits_smem_ref,
          0,
          PAGE_ROWS,
          splits_sem_0,
      )
      _compact_tile_in_batch(vmem_in_0_ref, t_idx, 0)

    stream = _InputStream(
        vmem_in_0_ref,
        vmem_in_1_ref,
        in_sem_0,
        in_sem_1,
        batch_rows,
        _start_in_dma,
        _wait_in_dma,
    )
    if n_elems_static is not None and not has_secondary:
      _stream_static_tiles_with_tail(
          stream,
          n_elems_static,
          can_batch4,
          in_hbm_ref,
          tail_vmem_ref,
          dma_tail_from_hbm,
          pad_blk,
          _process_full_batch,
          _process_single_coarse_tile,
      )
    else:
      if can_batch4:
        num_full_tiles = jax.lax.shift_right_logical(valid_elems, jnp.int32(14))
        num_full_batches = jax.lax.shift_right_logical(
            num_full_tiles, jnp.int32(2)
        )
        tail_start_tile = num_full_batches << jnp.int32(2)
        _stream_double_buffered_batches(
            stream, num_full_batches, _process_full_batch
        )
      else:
        tail_start_tile = jnp.int32(0)

      def _tail_tile_body(t_idx, _):
        _start_in_dma(t_idx * TILE_ROWS, TILE_ROWS, vmem_in_0_ref, in_sem_0)
        _wait_in_dma(jnp.int32(0), TILE_ROWS, vmem_in_0_ref, in_sem_0)
        valid_in_tile = jnp.minimum(
            jnp.maximum(valid_elems - (t_idx << jnp.int32(14)), jnp.int32(0)),
            jnp.int32(TILE_ELEMS),
        )
        _process_single_coarse_tile(t_idx, valid_in_tile, False)
        return jnp.int32(0)

      jax.lax.fori_loop(
          tail_start_tile, num_tiles, _tail_tile_body, jnp.int32(0)
      )

    # Drain A: Flush remaining elements in each coarse group into fine buckets.
    def _drain_coarse_group(g, _):
      fill_g = coarse_state_smem[_COARSE_PARTIAL_FILL, g]
      pages_g = coarse_state_smem[_COARSE_FULL_PAGES, g]
      rem_coarse = (pages_g << jnp.int32(10)) + fill_g

      def _do_drain_coarse():
        def _flush_part_g():
          part_g = coarse_partial_ref[pl.ds(g * PAGE_ROWS, PAGE_ROWS), :]
          safe_p = jnp.minimum(
              jnp.maximum(pages_g, jnp.int32(0)), jnp.int32(15)
          )
          coarse_vmem_ref[
              pl.ds((g * coarse_pages_cap + safe_p) * PAGE_ROWS, PAGE_ROWS), :
          ] = jnp.where(lin_idx < fill_g, part_g, pad_blk)
          return pages_g + jnp.int32(1)

        used_pages = jax.lax.cond(
            fill_g > jnp.int32(0), _flush_part_g, lambda: pages_g
        )

        def _pad_rem_pages(p, _):
          coarse_vmem_ref[
              pl.ds((g * coarse_pages_cap + p) * PAGE_ROWS, PAGE_ROWS), :
          ] = pad_blk
          return jnp.int32(0)

        jax.lax.fori_loop(used_pages, 16, _pad_rem_pages, jnp.int32(0))
        coarse_state_smem[_COARSE_PARTIAL_FILL, g] = jnp.int32(0)
        coarse_state_smem[_COARSE_FULL_PAGES, g] = jnp.int32(0)
        _flush_coarse_group_to_fine(g, num_tiles, rem_coarse, False)

      jax.lax.cond(rem_coarse > jnp.int32(0), _do_drain_coarse, lambda: None)
      return jnp.int32(0)

    jax.lax.fori_loop(0, num_coarse_groups, _drain_coarse_group, jnp.int32(0))
    _drain_pending_out_dmas()

    # Drain B: Record exact bucket counts and flush partial fine macros to HBM.
    def _drain_fine_bucket(u, _):
      fill_u = fine_state_smem[STATE_PARTIAL_FILL, u]
      slot_u = fine_state_smem[STATE_STAGE_SLOT, u]
      macro_u = fine_state_smem[STATE_FLUSHED_MACROS, u]
      fine_state_smem[STATE_ELEM_COUNT, u] = (
          (macro_u << jnp.int32(macro_elem_shift))
          + (slot_u << jnp.int32(10))
          + fill_u
      )
      _drain_staged_bucket_tail(
          fine_ring,
          u,
          pad_blk,
          lin_idx,
          macro_pages,
          1,
          lambda b_idx, _h: _dma_fine_macro_to_hbm(b_idx, sync_wait=True),
      )
      return jnp.int32(0)

    jax.lax.fori_loop(0, num_fine_buckets, _drain_fine_bucket, jnp.int32(0))
    if special_flag_smem is not None:
      vmem_utils.write_smem_flag(
          special_flag_smem,
          jnp.any(sp_vmem_ref[...] != jnp.int32(0)).astype(jnp.int32)
          if sp_vmem_ref is not None
          else jnp.int32(0),
      )

  vmem_pivots = pltpu.with_memory_space_constraint(pivots_2d, pltpu.VMEM)
  in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  inputs = [primary_hbm_2d]
  if has_secondary:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(secondary_hbm_2d)
  if use_vmem_tail:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
    inputs.append(pltpu.with_memory_space_constraint(tail_tile_2d, pltpu.VMEM))
  in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
  inputs.append(vmem_pivots)
  alias_idx = len(inputs)
  if alias_buckets:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(buckets_hbm)
  in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
  inputs.append(slice_info_smem)
  if has_zero_gap_flag:
    assert use_zero_gap_smem is not None
    in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    inputs.append(use_zero_gap_smem)

  scratch_shapes = [
      pltpu.VMEM((batch_rows + PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((batch_rows + PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((coarse_groups_padded * PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM(
          (coarse_groups_padded * coarse_cap_rows, PAGE_LANES), orig_dtype
      ),
      pltpu.VMEM((num_fine_buckets * PAGE_ROWS, PAGE_LANES), orig_dtype),
      pltpu.VMEM((num_fine_buckets * macro_rows, PAGE_LANES), orig_dtype),
      pltpu.VMEM((_BATCH_TILES * PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.SMEM((2, coarse_groups_padded + 2), jnp.int32),
      pltpu.SMEM((_BATCH_TILES * PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.SMEM((PAGE_ROWS, PAGE_LANES), jnp.int32),
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
  ]
  if check_special:
    scratch_shapes.append(pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.int32))
  buckets_shape = (
      buckets_hbm.shape
      if buckets_hbm is not None
      else (num_fine_buckets * BUCKET_CAP_ROWS, PAGE_LANES)
  )
  out_specs = [
      pl.BlockSpec(memory_space=pl.ANY),
      pl.BlockSpec(memory_space=pltpu.SMEM),
  ]
  out_shape = [
      jax.ShapeDtypeStruct(buckets_shape, orig_dtype),
      jax.ShapeDtypeStruct((4, num_fine_buckets), jnp.int32),
  ]
  if return_special_flag:
    out_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    out_shape.append(jax.ShapeDtypeStruct((1, 4), jnp.int32))
  return pl.pallas_call(
      _pass1_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      out_shape=out_shape,
      input_output_aliases={alias_idx: 0} if alias_buckets else {},
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=hbm_pivots.get_vmem_limit_bytes()
      ),
      name="hbm_cascaded_bucket_pass1",
  )(*inputs)


def run_cascaded_bucket_pass1(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    pivots_2d: jax.Array,
    buckets_hbm: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_coarse_groups: int,
    is_stable: bool,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
    use_zero_gap_smem: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Partitions an HBM slice into `G * 32` fine buckets via a 2-stage cascade.

  When `B > 128` (`N > 97.6M`), all fine pivots cannot fit in one `(8, 128)`
  VREG pair. Instead, Stage 1A scatters each sorted `16K` input tile into
  `G <= 64` linear shift-down coarse VMEM buffers (`128 KiB` / `32` pages each);
  whenever a coarse group accumulates `>= 16` pages (`16K` elements), Stage 1B
  sorts those `16K` elements in VREGs, splits them across that group's `32` fine
  buckets, flushes `16 KiB` or `32 KiB` HBM macro-pages (adaptive to VMEM), and
  shifts remaining coarse pages down.

  When `n_elems_static is None` (dynamic mode), the active HBM slice starting
  at `base_row` must contain at least `ceil(valid_elems / 16384) * 128` rows
  with trailing slots past `valid_elems` pre-padded to
  `vmem_utils.pad_value_for_dtype(dtype)` (guaranteed by Level-1 super-bucket
  drain).

  Args:
    primary_hbm_2d: Primary 2D HBM input `(rows, 128)`.
    secondary_hbm_2d: Optional secondary HBM input (`slack_hbm`) for Level 2, or
      `None` when reading only from `primary_hbm_2d`.
    pivots_2d: Packed coarse + fine pivot table from `extract_cascaded_pivots`.
    buckets_hbm: Optional preallocated `(B * 8192, 128)` HBM buffer aliased in
      place across super-buckets, or `None` to allocate a fresh buffer.
    slice_info_smem: `(1, 4)` `int32` SMEM `[use_secondary, base_row, n_elems,
      0]` (ignored when `n_elems_static` is set and `secondary_hbm_2d is None`).
    num_coarse_groups: Number of coarse groups `G` (`B = G * 32` fine buckets).
    is_stable: Whether to preserve relative arrival order of equal keys.
    n_elems_static: Optional static element count for zero-copy 1-level views.
    tail_tile_2d: Optional padded `(128, 128)` tail tile for unaligned 1-level
      inputs when `n_elems_static` is set.
    dma_tail_from_hbm: True when `n_elems_static` is a multiple of `1,024`
      (`PAGE_ELEMS`) so any partial `< 16K` tail is DMA'd directly from
      `primary_hbm_2d` without `tail_tile_2d`.
    use_zero_gap_smem: Optional `(1, 4)` SMEM flag selecting zero-gap vs raw
      IEEE-754 encoding at runtime.

  Returns:
    A tuple `(buckets_hbm, fine_state)` where `fine_state` has shape `(4, B)`
    in SMEM and `fine_state[STATE_ELEM_COUNT, u]` stores the exact unclamped
    element count written to bucket `u` (callers must check for `> 1M`
    overflow).
  """
  out_buckets, fine_state = _run_cascaded_bucket_pass1_impl(
      primary_hbm_2d,
      secondary_hbm_2d,
      pivots_2d,
      buckets_hbm,
      slice_info_smem,
      num_coarse_groups=num_coarse_groups,
      is_stable=is_stable,
      n_elems_static=n_elems_static,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      return_special_flag=False,
      use_zero_gap_smem=use_zero_gap_smem,
  )
  return out_buckets, fine_state


def run_cascaded_bucket_pass1_with_flag(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    pivots_2d: jax.Array,
    buckets_hbm: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_coarse_groups: int,
    is_stable: bool,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs cascaded Pass 1 and returns `(buckets, state, special_flag)`.

  Args:
    primary_hbm_2d: Primary `(R, 128)` HBM input array.
    secondary_hbm_2d: Optional secondary HBM array when reading a slack slice.
    pivots_2d: Cascaded coarse + fine pivot table.
    buckets_hbm: Optional pre-allocated destination HBM bucket buffer.
    slice_info_smem: `(1, 4)` SMEM slice descriptor `[src_id, start_row,
      valid_elems, 0]`.
    num_coarse_groups: Number of coarse groups `G` (`1 <= G <= 64`).
    is_stable: Whether equal keys preserve input arrival order.
    n_elems_static: Optional compile-time element count for 1-level calls.
    tail_tile_2d: Optional padded `(128, 128)` tail tile.
    dma_tail_from_hbm: When True, reads the tail tile from `tail_tile_2d` HBM.

  Returns:
    Tuple `(buckets, state, special_flag)` where `special_flag` is a `(1, 4)`
    `int32` SMEM array (`[0, 0] != 0` iff `is_stable` on `float32` saw valid
    subnormals or non-canonical NaNs).
  """
  out_buckets, fine_state, flag_smem = _run_cascaded_bucket_pass1_impl(
      primary_hbm_2d,
      secondary_hbm_2d,
      pivots_2d,
      buckets_hbm,
      slice_info_smem,
      num_coarse_groups=num_coarse_groups,
      is_stable=is_stable,
      n_elems_static=n_elems_static,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
      return_special_flag=True,
  )
  return out_buckets, fine_state, flag_smem


def _compact_1024_page_vreg(
    vals_f32: jax.Array,
    mask_8x128: jax.Array,
    upper_tri_bf16: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Compacts masked elements of an `(8, 128)` page into prefix `[0, cnt)`."""
  # Uses one MXU prefix sum per row plus a 10-step collision-free butterfly
  # left-pack across all 1,024 elements simultaneously.
  rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
  lin_idx = (rows << jnp.int32(7)) + cols
  col127 = jnp.full((PAGE_ROWS, PAGE_LANES), 127, dtype=jnp.int32)

  inc_row = jnp.matmul(
      mask_8x128.astype(jnp.bfloat16),
      upper_tri_bf16,
      preferred_element_type=jnp.float32,
  ).astype(jnp.int32)
  row_dst = inc_row - mask_8x128.astype(jnp.int32)
  row_cnt = jnp.take_along_axis(
      inc_row, col127, axis=1, mode="promise_in_bounds"
  )
  inc_sub = row_cnt
  for dr in (1, 2, 4):
    prev_sub = jnp.take_along_axis(
        inc_sub,
        jnp.maximum(rows - jnp.int32(dr), jnp.int32(0)),
        axis=0,
        mode="promise_in_bounds",
    )
    inc_sub = inc_sub + jnp.where(rows >= jnp.int32(dr), prev_sub, jnp.int32(0))
  dst = (inc_sub - row_cnt) + row_dst
  total_cnt = jnp.sum(
      jnp.where(mask_8x128, jnp.float32(1.0), jnp.float32(0.0))
  ).astype(jnp.int32)

  val_i32 = jax.lax.bitcast_convert_type(vals_f32, jnp.int32)
  shift = lin_idx - dst
  active = mask_8x128
  next_row_idx = jnp.minimum(rows + jnp.int32(1), jnp.int32(7))

  def _shift_left(arr: jax.Array, dist: int) -> jax.Array:
    if dist < PAGE_LANES:
      src_c = (cols + jnp.int32(dist)) & jnp.int32(127)
      same_r = jnp.take_along_axis(arr, src_c, axis=1, mode="promise_in_bounds")
      next_r = jnp.take_along_axis(
          same_r, next_row_idx, axis=0, mode="promise_in_bounds"
      )
      return jnp.where(cols < jnp.int32(PAGE_LANES - dist), same_r, next_r)
    src_r = jnp.minimum(rows + jnp.int32(dist >> 7), jnp.int32(7))
    return jnp.take_along_axis(arr, src_r, axis=0, mode="promise_in_bounds")

  for dist in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
    move = active & ((shift & jnp.int32(dist)) != jnp.int32(0))
    meta = jnp.where(move, shift | jnp.int32(-0x80000000), shift)
    pulled_meta = _shift_left(meta, dist)
    pulled_val = _shift_left(val_i32, dist)
    in_bounds = (lin_idx + jnp.int32(dist)) < jnp.int32(PAGE_ELEMS)
    take_right = (pulled_meta < jnp.int32(0)) & in_bounds
    val_i32 = jnp.where(take_right, pulled_val, val_i32)
    if dist < 512:
      shift = jnp.where(take_right, pulled_meta & jnp.int32(0x3FF), shift)
      active = (active & (~move)) | take_right

  return jax.lax.bitcast_convert_type(val_i32, jnp.float32), total_cnt


def patch_zero_and_nan_stability_pallas(
    x_2d: jax.Array,
    tail_tile_2d: jax.Array | None,
    out_2d: jax.Array,
    n_elems: int,
    *,
    dma_tail_from_hbm: bool = False,
) -> jax.Array:
  """Restores exact `±0.0` and `NaN`-payload arrival order in place in `out_2d`.

  Streams untouched `x_2d` once in arrival order, compacts matching `±0.0` and
  `NaN` elements per `(8, 128)` page with butterfly left-pack, stages `128 KiB`
  contiguous output batches in VMEM, and overwrites the `±0.0` and `NaN` spans
  of `out_2d` in place with zero extra HBM.

  Preconditions: `float32`, `n_elems >= 1`, and `out_2d` is already sorted in
  raw IEEE-754 order so all `±0.0` are contiguous (between negative and
  positive subnormals) and all `NaN`s are contiguous at the end after `+inf`.

  Args:
    x_2d: Original unsorted 2D HBM view (`float32`).
    tail_tile_2d: Optional `(128, 128)` tail tile when `n_elems` is unaligned.
    out_2d: Raw-IEEE-754 sorted 2D HBM output buffer (`float32`), aliased in
      place.
    n_elems: Exact valid element count (`>= 1`).
    dma_tail_from_hbm: True when `n_elems` is a multiple of `PAGE_ELEMS`.

  Returns:
    `out_2d` with `±0.0` and all `NaN` bit patterns in exact arrival order.
  """
  if (
      jnp.dtype(x_2d.dtype) != jnp.float32
      or jnp.dtype(out_2d.dtype) != jnp.float32
  ):
    raise ValueError("patch_zero_and_nan_stability_pallas requires float32.")
  total_pages = (n_elems + PAGE_ELEMS - 1) // PAGE_ELEMS
  last_page_elems = ((n_elems - 1) & (PAGE_ELEMS - 1)) + 1
  batch_pages = 64
  batch_rows = batch_pages * PAGE_ROWS
  can_batch64 = x_2d.shape[0] >= batch_rows
  in_buf_rows = batch_rows if can_batch64 else PAGE_ROWS
  stage_pages = min(32, max(1, total_pages))
  stage_rows = stage_pages * PAGE_ROWS
  use_vmem_tail = (
      tail_tile_2d is not None
      and not dma_tail_from_hbm
      and (n_elems % TILE_ELEMS) > 0
  )
  if not use_vmem_tail and x_2d.shape[0] < total_pages * PAGE_ROWS:
    raise ValueError(
        "patch_zero_and_nan_stability_pallas requires x_2d rows >="
        f" {total_pages * PAGE_ROWS} when tail_tile_2d is unused, got"
        f" {x_2d.shape}."
    )

  def _patch_kernel(*args):
    idx = 0
    in_hbm_ref = args[idx]
    idx += 1
    tail_vmem_ref = args[idx] if use_vmem_tail else None
    idx += int(use_vmem_tail)
    # Skip aliased input ref for `out_2d`.
    out_hbm_ref = args[idx + 1]
    (
        vmem_in_ref,
        probe_ref,
        z_buf_ref,
        nan_buf_ref,
        z_stage_ref,
        nan_stage_ref,
        dma_sem,
    ) = args[idx + 2 :]

    rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
    lin_idx = (rows << jnp.int32(7)) + cols
    upper_tri_bf16 = vmem_utils.upper_triangular_128x128_bf16()
    max_out_page = jnp.int32(total_pages - 1)
    max_stage_base = jnp.int32(total_pages - stage_pages)

    def _find_boundary(pred_lt_fn):
      def _bsearch_body(state):
        lo_p, hi_p = state
        mid_p = lo_p + jax.lax.shift_right_logical(hi_p - lo_p, jnp.int32(1))
        _sync_dma(
            out_hbm_ref, mid_p * PAGE_ROWS, probe_ref, 0, PAGE_ROWS, dma_sem
        )
        valid_p = jnp.where(
            mid_p == max_out_page,
            jnp.int32(last_page_elems),
            jnp.int32(PAGE_ELEMS),
        )
        has_ge = jnp.any((~pred_lt_fn(probe_ref[...])) & (lin_idx < valid_p))
        return (
            jnp.where(has_ge, lo_p, mid_p + jnp.int32(1)),
            jnp.where(has_ge, mid_p, hi_p),
        )

      p_star, _ = jax.lax.while_loop(
          lambda s: s[0] < s[1],
          _bsearch_body,
          (jnp.int32(0), jnp.int32(total_pages)),
      )

      def _count_in_star():
        _sync_dma(
            out_hbm_ref, p_star * PAGE_ROWS, probe_ref, 0, PAGE_ROWS, dma_sem
        )
        valid_p = jnp.where(
            p_star == max_out_page,
            jnp.int32(last_page_elems),
            jnp.int32(PAGE_ELEMS),
        )
        lt_m = pred_lt_fn(probe_ref[...]) & (lin_idx < valid_p)
        return jnp.sum(
            jnp.where(lt_m, jnp.float32(1.0), jnp.float32(0.0))
        ).astype(jnp.int32)

      off_star = jax.lax.cond(
          p_star < jnp.int32(total_pages),
          _count_in_star,
          lambda: jnp.int32(0),
      )
      return p_star, off_star

    z_start_p, z_start_off = _find_boundary(
        lambda blk: vmem_utils.to_signed_sortable_i32(
            blk, jnp.float32, canonicalize_neg_zero=True
        )
        < jnp.int32(0)
    )
    nan_start_p, nan_start_off = _find_boundary(
        lambda blk: (
            jax.lax.bitcast_convert_type(blk, jnp.int32) & jnp.int32(0x7FFFFFFF)
        )
        <= jnp.int32(0x7F800000)
    )

    jax.lax.cond(
        z_start_p < jnp.int32(total_pages),
        lambda: _sync_dma(
            out_hbm_ref,
            jnp.minimum(z_start_p, max_out_page) * PAGE_ROWS,
            z_buf_ref,
            0,
            PAGE_ROWS,
            dma_sem,
        ),
        lambda: None,
    )
    jax.lax.cond(
        nan_start_p < jnp.int32(total_pages),
        lambda: _sync_dma(
            out_hbm_ref,
            jnp.minimum(nan_start_p, max_out_page) * PAGE_ROWS,
            nan_buf_ref,
            0,
            PAGE_ROWS,
            dma_sem,
        ),
        lambda: None,
    )

    def _append_masked_page(
        blk_f32, mask_8x128, buf_ref, stage_ref, flush_p, cur_off, stg_cnt, wr
    ):
      def _do_append():
        compacted, total_cnt = _compact_1024_page_vreg(
            blk_f32, mask_8x128, upper_tri_bf16
        )
        pair = jnp.concatenate([compacted, compacted], axis=0)
        next_part, full_page, next_off, emitted = append_chunk_to_paged_ring(
            pair, 0, total_cnt, buf_ref[...], cur_off
        )
        buf_ref[...] = next_part

        def _stage_full():
          stage_ref[pl.ds(stg_cnt * PAGE_ROWS, PAGE_ROWS), :] = full_page
          next_cnt = stg_cnt + jnp.int32(1)

          def _flush_stage():
            safe_p = jnp.minimum(flush_p, max_stage_base)
            _sync_dma(
                stage_ref,
                0,
                out_hbm_ref,
                safe_p * PAGE_ROWS,
                stage_rows,
                dma_sem,
            )
            return flush_p + jnp.int32(stage_pages), jnp.int32(0)

          return jax.lax.cond(
              next_cnt == jnp.int32(stage_pages),
              _flush_stage,
              lambda: (flush_p, next_cnt),
          )

        next_fp, next_sc = jax.lax.cond(
            emitted, _stage_full, lambda: (flush_p, stg_cnt)
        )
        return next_fp, next_off, next_sc, jnp.bool_(True)

      return jax.lax.cond(
          jnp.any(mask_8x128),
          _do_append,
          lambda: (flush_p, cur_off, stg_cnt, wr),
      )

    def _process_page(raw_page, valid_cnt, state, is_full: bool):
      z_fp, z_off, z_sc, z_wr, n_fp, n_off, n_sc, n_wr = state
      bits = jax.lax.bitcast_convert_type(raw_page, jnp.int32)
      abs_bits = bits & jnp.int32(0x7FFFFFFF)
      is_z = abs_bits == jnp.int32(0)
      is_n = abs_bits > jnp.int32(0x7F800000)
      if not is_full:
        v_m = lin_idx < valid_cnt
        is_z = is_z & v_m
        is_n = is_n & v_m
      z_fp, z_off, z_sc, z_wr = _append_masked_page(
          raw_page, is_z, z_buf_ref, z_stage_ref, z_fp, z_off, z_sc, z_wr
      )
      n_fp, n_off, n_sc, n_wr = _append_masked_page(
          raw_page, is_n, nan_buf_ref, nan_stage_ref, n_fp, n_off, n_sc, n_wr
      )
      return z_fp, z_off, z_sc, z_wr, n_fp, n_off, n_sc, n_wr

    state = (
        z_start_p,
        z_start_off,
        jnp.int32(0),
        jnp.bool_(False),
        nan_start_p,
        nan_start_off,
        jnp.int32(0),
        jnp.bool_(False),
    )

    def _stream_full_pages(num_full_p: int, st):
      num_batches = (num_full_p // batch_pages) if can_batch64 else 0

      def _batch_body(b_i, cur_st):
        _sync_dma(
            in_hbm_ref,
            b_i * jnp.int32(batch_rows),
            vmem_in_ref,
            0,
            batch_rows,
            dma_sem,
        )
        return jax.lax.fori_loop(
            0,
            batch_pages,
            lambda p, s: _process_page(
                vmem_in_ref[pl.ds(p * PAGE_ROWS, PAGE_ROWS), :],
                jnp.int32(PAGE_ELEMS),
                s,
                True,
            ),
            cur_st,
        )

      if num_batches > 0:
        st = jax.lax.fori_loop(0, num_batches, _batch_body, st)
      rem_start = num_batches * batch_pages
      if rem_start < num_full_p:

        def _rem_body(p_i, cur_st):
          _sync_dma(
              in_hbm_ref, p_i * PAGE_ROWS, vmem_in_ref, 0, PAGE_ROWS, dma_sem
          )
          return _process_page(
              vmem_in_ref[pl.ds(0, PAGE_ROWS), :],
              jnp.int32(PAGE_ELEMS),
              cur_st,
              True,
          )

        st = jax.lax.fori_loop(rem_start, num_full_p, _rem_body, st)
      return st

    if use_vmem_tail:
      num_full_tiles = n_elems // TILE_ELEMS
      rem_elems = n_elems - num_full_tiles * TILE_ELEMS
      state = _stream_full_pages(num_full_tiles * 16, state)
      assert tail_vmem_ref is not None
      for p_t in range(16):
        v_cnt = min(max(rem_elems - p_t * PAGE_ELEMS, 0), PAGE_ELEMS)
        if v_cnt > 0:
          state = _process_page(
              tail_vmem_ref[pl.ds(p_t * PAGE_ROWS, PAGE_ROWS), :],
              jnp.int32(v_cnt),
              state,
              v_cnt == PAGE_ELEMS,
          )
    else:
      full_pages = n_elems // PAGE_ELEMS
      rem_elems = n_elems - full_pages * PAGE_ELEMS
      state = _stream_full_pages(full_pages, state)
      if rem_elems > 0:
        _sync_dma(
            in_hbm_ref,
            jnp.int32(full_pages * PAGE_ROWS),
            vmem_in_ref,
            0,
            PAGE_ROWS,
            dma_sem,
        )
        state = _process_page(
            vmem_in_ref[pl.ds(0, PAGE_ROWS), :],
            jnp.int32(rem_elems),
            state,
            False,
        )

    z_fp, z_off, z_sc, z_wr, n_fp, n_off, n_sc, n_wr = state

    def _drain_staged(flush_p, stg_cnt, stage_ref):
      def _write_one(k, _):
        safe_p = jnp.minimum(flush_p + k, max_out_page)
        _sync_dma(
            stage_ref,
            k * PAGE_ROWS,
            out_hbm_ref,
            safe_p * PAGE_ROWS,
            PAGE_ROWS,
            dma_sem,
        )
        return jnp.int32(0)

      jax.lax.fori_loop(0, stg_cnt, _write_one, jnp.int32(0))

    # Drain all staged full pages before partial spans so a shared boundary page
    # where `nan` filled its suffix never overwrites `z`'s partial prefix.
    _drain_staged(z_fp, z_sc, z_stage_ref)
    _drain_staged(n_fp, n_sc, nan_stage_ref)

    def _flush_partial_span(cur_p, cur_off, start_p, start_off, buf_ref):
      safe_p = jnp.minimum(cur_p, max_out_page)
      _sync_dma(
          out_hbm_ref, safe_p * PAGE_ROWS, probe_ref, 0, PAGE_ROWS, dma_sem
      )
      start_in_p = jnp.where(cur_p == start_p, start_off, jnp.int32(0))
      in_span = (lin_idx >= start_in_p) & (lin_idx < cur_off)
      probe_ref[...] = jnp.where(in_span, buf_ref[...], probe_ref[...])
      _sync_dma(
          probe_ref, 0, out_hbm_ref, safe_p * PAGE_ROWS, PAGE_ROWS, dma_sem
      )

    jax.lax.cond(
        z_wr & (z_off > jnp.int32(0)),
        lambda: _flush_partial_span(
            z_fp + z_sc, z_off, z_start_p, z_start_off, z_buf_ref
        ),
        lambda: None,
    )
    jax.lax.cond(
        n_wr & (n_off > jnp.int32(0)),
        lambda: _flush_partial_span(
            n_fp + n_sc, n_off, nan_start_p, nan_start_off, nan_buf_ref
        ),
        lambda: None,
    )

  in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  inputs: list[jax.Array] = [x_2d]
  if use_vmem_tail:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
    inputs.append(pltpu.with_memory_space_constraint(tail_tile_2d, pltpu.VMEM))
  alias_idx = len(inputs)
  in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
  inputs.append(out_2d)

  return pl.pallas_call(
      _patch_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          scratch_shapes=[
              pltpu.VMEM((in_buf_rows, PAGE_LANES), jnp.float32),
              pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.float32),
              pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.float32),
              pltpu.VMEM((PAGE_ROWS, PAGE_LANES), jnp.float32),
              pltpu.VMEM((stage_rows, PAGE_LANES), jnp.float32),
              pltpu.VMEM((stage_rows, PAGE_LANES), jnp.float32),
              pltpu.SemaphoreType.DMA,
          ],
      ),
      out_shape=jax.ShapeDtypeStruct(out_2d.shape, jnp.float32),
      input_output_aliases={alias_idx: 0},
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=hbm_pivots.get_vmem_limit_bytes()
      ),
      name="hbm_patch_zero_nan_stability",
  )(*inputs)
