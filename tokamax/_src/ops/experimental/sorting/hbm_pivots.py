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
"""Stratified HBM sampling, quantile/exact pivots, and tile split search.

Provides Pass 0 and bucket-boundary helpers for out-of-core HBM sample sort:
  - `gather_stratified_samples_pallas` & `gather_stratified_rows_1level`: Read
    jittered `4 KiB` sample pages (or `128`-element rows for `<= 1B`) from HBM
    using overflow-safe quotient/remainder math (`stratified_interval_bounds`)
    so tensors exceeding `2^31` elements (`> 8 GiB`) never overflow `int32`.
  - `compute_stratified_sample_ranks`, `select_quantile_pivots`, &
    `extract_{flat,cascaded,super}_pivots`: Pair each sampled value with its
    stratum-spread arrival rank so equal keys divide evenly across buckets
    instead of piling into one bucket.
  - `sort_16k_tile_for_hbm*` & `compute_tile_bucket_splits`: Sort `(128, 128)`
    tiles and binary-search row maximums (`0..126`, 7 steps) plus the single
    straddling row to find `[start, end, count]` for up to 128 buckets in one
    `(8, 128)` VREG.
  - `find_exact_flat_pivots` & `find_exact_cascaded_pivots`: Zero-extra-HBM
    exact parallel binary-search fallback (`_count_pivots_le_pallas` using
    4-bin byte-packed VREG counters and 31-bit `(lo, hi)` limbs) invoked if
    stratified sampling overflows a super-bucket or fine bucket.
"""

from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils

PAGE_ROWS = vmem_utils.VREG_SUBLANES  # 8
PAGE_LANES = vmem_utils.VREG_LANES  # 128
PAGE_ELEMS = vmem_utils.PAGE_ELEMS  # 1,024 elements (4 KiB)
TILE_ROWS = vmem_utils.TILE_ROWS  # 128
TILE_ELEMS = vmem_utils.TILE_ELEMS  # 16,384 elements (64 KiB)
MACRO_PAGES = 4  # 16 KiB min HBM flush macro in cascaded Pass 1
FINE_BUCKETS_PER_GROUP = 32  # Fine buckets per coarse group in cascaded Pass 1
BUCKET_CAP_ELEMS = vmem_utils.VMEM_MAX_ELEMS  # 1,048,576 (4 MiB)
BUCKET_CAP_BLOCKS = BUCKET_CAP_ELEMS // PAGE_ELEMS  # 1,024 blocks
BUCKET_CAP_ROWS = BUCKET_CAP_BLOCKS * PAGE_ROWS  # 8,192 rows
TARGET_BUCKET_ELEMS = 762_600  # ~762.6K mean (+37.5% slack to 1M cap)
SINGLE_LEVEL_MAX_ELEMS = 1_073_741_824  # 1B (2^30)
MAX_SUPER_CASCADE_ELEMS = 32_000_000_000  # 32B (fits 1/16-scaled int32 ranks)
SUPER_BUCKETS = 32  # Level-1 super-buckets in 2-level cascade
SUPER_IN_OUT = 28  # Super-buckets placed in `out_2d` (+14.3% slack; 4 in slack)
SUPER_MACRO_PAGES = 32  # 128 KiB per ping-pong half in Level 1
SUB_MAX_COARSE_GROUPS = 38  # Up to 1,216 fine buckets per super-bucket
VMEM_LIMIT_BYTES = 48 * 1024 * 1024  # 48 MiB kernel VMEM cap
MIN_HBM_VMEM_LIMIT_BYTES = 20 * 1024 * 1024  # Floor for Pass 2 (~16 MiB) + tmp
_TPU_VMEM_USAGE_FRACTION = 0.9


def get_vmem_limit_bytes() -> int:
  """Returns the kernel VMEM budget, capped to the active TPU's capacity.

  Leaves 10% headroom for compiler-managed allocations on smaller-VMEM TPUs
  while preserving the 48 MiB budget on 64+ MiB chips.
  """
  try:
    tpu_info = pltpu.get_tpu_info()
    return min(
        VMEM_LIMIT_BYTES,
        int(tpu_info.vmem_capacity_bytes * _TPU_VMEM_USAGE_FRACTION),
    )
  except (RuntimeError, ValueError, AttributeError, TypeError):
    return VMEM_LIMIT_BYTES


def validate_hbm_vmem_capacity() -> None:
  """Raises `NotImplementedError` if TPU VMEM cannot fit HBM sort scratch."""
  limit = get_vmem_limit_bytes()
  if limit < MIN_HBM_VMEM_LIMIT_BYTES:
    raise NotImplementedError(
        "Out-of-core HBM sample sort requires at least"
        f" {MIN_HBM_VMEM_LIMIT_BYTES // (1024 * 1024)} MiB of usable VMEM,"
        f" but this device provides {limit // (1024 * 1024)} MiB."
    )


# Per-bucket `(4, num_buckets)` SMEM state rows shared by Pass 1 and Pass 2.
STATE_PARTIAL_FILL = 0  # Valid elements (`0..1023`) in the bucket's VMEM page.
STATE_STAGE_SLOT = 1  # Next page slot inside the bucket's VMEM staging ring.
STATE_FLUSHED_MACROS = 2  # Number of macro-chunks already flushed to HBM.
STATE_ELEM_COUNT = 3  # Exact total elements routed into the bucket.

# Row indices of the `(8, 128)` VREG / SMEM table returned by
# `compute_tile_bucket_splits`.
SPLIT_START_ROW = 0
SPLIT_END_ROW = 1
SPLIT_COUNT_ROW = 2


def stratified_interval_bounds(
    idx: int | jax.Array,
    total_units: int | jax.Array,
    num_samples: int,
) -> tuple[jax.Array, jax.Array]:
  """Computes overflow-safe `(lo, span)` bounds for stratum `idx`.

  Decomposes `total_units = (quot << shift) + rem` so `(idx * total_units) >>
  shift` evaluates without 32-bit overflow up to `32B` elements.
  Works for both scalar Pallas loop indices and vectorized JAX arrays.

  Args:
    idx: Stratum index or array of indices in `[0, num_samples)`.
    total_units: Total valid pages or rows (`1 <= total_units < 2^31`, NOT raw
      element counts `>= 2^31`).
    num_samples: Power-of-two number of stratified intervals (`<= 65,536`,
      where `nxt_u * rem <= 0xFFFF0000` stays inside `uint32`).

  Returns:
    A tuple `(lo, span)` of `int32` arrays where `span = max(1, hi - lo)`.
  """
  if (
      num_samples <= 0
      or num_samples > 65536
      or (num_samples & (num_samples - 1)) != 0
  ):
    raise ValueError(
        f"num_samples must be a power of two in [1, 65536], got {num_samples}."
    )
  shift_u = jnp.uint32(num_samples.bit_length() - 1)
  units_u = jnp.maximum(jnp.int32(total_units), jnp.int32(1)).astype(jnp.uint32)
  quot = jax.lax.shift_right_logical(units_u, shift_u)
  rem = units_u & jnp.uint32(num_samples - 1)
  idx_u = jnp.int32(idx).astype(jnp.uint32)
  lo = (
      idx_u * quot + jax.lax.shift_right_logical(idx_u * rem, shift_u)
  ).astype(jnp.int32)
  nxt_u = idx_u + jnp.uint32(1)
  hi = (
      nxt_u * quot + jax.lax.shift_right_logical(nxt_u * rem, shift_u)
  ).astype(jnp.int32)
  return lo, jnp.maximum(jnp.int32(1), hi - lo)


def _stratum_jitter_hash(idx: jax.Array) -> jax.Array:
  """Returns a 16-bit multiplicative hash of stratum index `idx` as `int32`.

  Jitters the sampled page or row inside its stratum so periodic input spikes
  cannot alias with a fixed stride (covers spans `<= 65,536` uniformly).

  Args:
    idx: `int32` stratum index (scalar or array).

  Returns:
    `int32` hash in `[0, 65,536)` with the same shape as `idx`.
  """
  u_hash = idx.astype(jnp.uint32) * jnp.uint32(0x27D4EB2D)
  return (
      (u_hash ^ jax.lax.shift_right_logical(u_hash, jnp.uint32(15)))
      & jnp.uint32(0xFFFF)
  ).astype(jnp.int32)


def gather_stratified_samples_pallas(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_sample_pages: int = 4096,
    sample_single_row: bool = False,
) -> jax.Array:
  """Gathers `num_sample_pages` jittered `(8, 128)` pages from HBM into VMEM.

  Uses `stratified_interval_bounds` so stratified interval offsets never
  overflow signed 32-bit integers on `10B+` element inputs. When
  `sample_single_row=True`, draws `num_sample_pages * 8` independent jittered
  `128`-element rows (8x more strata at the same output VMEM footprint) via
  aligned `(8, 128)` staging DMAs so monotonic inputs stay balanced.

  Args:
    primary_hbm_2d: Primary 2D HBM buffer of shape `(rows, 128)`.
    secondary_hbm_2d: Optional secondary 2D HBM buffer (used when `slice_info`
      selects `slack_hbm` in 2-level sorting), or `None` when sampling only from
      `primary_hbm_2d`.
    slice_info_smem: `(1, 4)` `int32` SMEM array `[use_secondary, base_row,
      num_valid_rows, 0]`. Column 2 is **rows** here, unlike
      `extract_cascaded_pivots`, `_count_pivots_le_pallas`, and `hbm_partition`
      which pass **elements** (`n_elems`) in column 2.
    num_sample_pages: Power-of-two number of `1,024`-element output pages to
      gather (`num_sample_pages * 4 KiB` output buffer must fit in VMEM).
    sample_single_row: If True, fills each output row from its own stratified
      `128`-element HBM row rather than copying contiguous `8`-row pages.

  Returns:
    `(num_sample_pages * 8, 128)` sample array in VMEM.
  """
  # `stratified_interval_bounds` supports at most `65,536` strata, and
  # single-row sampling draws `8` strata per output page.
  max_pages = 8192 if sample_single_row else 65536
  if (
      num_sample_pages <= 0
      or num_sample_pages > max_pages
      or (num_sample_pages & (num_sample_pages - 1)) != 0
  ):
    raise ValueError(
        f"num_sample_pages must be a power of two in [1, {max_pages}], got"
        f" {num_sample_pages}."
    )
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(primary_hbm_2d.dtype)
  if (
      primary_hbm_2d.ndim != 2
      or primary_hbm_2d.shape[1] != PAGE_LANES
      or primary_hbm_2d.shape[0] < PAGE_ROWS
  ):
    raise ValueError(
        "primary_hbm_2d must have shape (rows >= 8, 128), got"
        f" {primary_hbm_2d.shape}."
    )
  has_secondary = secondary_hbm_2d is not None
  if has_secondary and (
      secondary_hbm_2d.ndim != 2
      or secondary_hbm_2d.shape[1] != PAGE_LANES
      or secondary_hbm_2d.shape[0] < PAGE_ROWS
  ):
    raise ValueError(
        "secondary_hbm_2d must have shape (rows >= 8, 128), got"
        f" {secondary_hbm_2d.shape}."
    )

  num_strata = num_sample_pages * PAGE_ROWS
  batch_strata = min(num_strata, 32)

  def _gather_kernel(*args):
    if sample_single_row:
      *hbm_and_info, out_vmem_ref, scratch_vmem_ref, dma_sem = args
    else:
      *hbm_and_info, out_vmem_ref, dma_sem = args
      scratch_vmem_ref = out_vmem_ref
    if has_secondary:
      hbm0_ref, hbm1_ref, info_smem_ref = hbm_and_info
    else:
      hbm0_ref, info_smem_ref = hbm_and_info
      hbm1_ref = hbm0_ref

    use_hbm1 = info_smem_ref[0, 0]
    base_row = info_smem_ref[0, 1]
    num_valid_rows = jnp.maximum(info_smem_ref[0, 2], jnp.int32(1))
    max_valid_row = jnp.maximum(num_valid_rows - jnp.int32(1), jnp.int32(0))
    num_valid_pages = jnp.maximum(
        jax.lax.shift_right_logical(num_valid_rows, jnp.int32(3)), jnp.int32(1)
    )
    max_page_idx = jnp.maximum(num_valid_pages - jnp.int32(1), jnp.int32(0))
    batch_pages = min(num_sample_pages, 32)
    num_batches = num_sample_pages // batch_pages

    def _row_stratum_addr(s_i: jax.Array, max_row: jax.Array):
      r_lo, span_r = stratified_interval_bounds(s_i, num_valid_rows, num_strata)
      row_off = jnp.minimum(
          r_lo + jax.lax.rem(_stratum_jitter_hash(s_i), span_r), max_valid_row
      )
      abs_row = base_row + row_off
      aligned_row = jnp.minimum(
          jnp.maximum(abs_row & jnp.int32(-PAGE_ROWS), jnp.int32(0)), max_row
      )
      sub_r = jnp.minimum(
          jnp.maximum(abs_row - aligned_row, jnp.int32(0)),
          jnp.int32(PAGE_ROWS - 1),
      )
      return aligned_row, sub_r

    # Pipeline random `4 KiB` HBM reads before waiting so HBM latency overlaps
    # across samples rather than stalling per copy.
    def _gather_from(hbm_ref):
      max_row = jnp.int32(hbm_ref.shape[0] - PAGE_ROWS)

      if sample_single_row:
        num_row_batches = num_strata // batch_strata
        out_pages_per_batch = batch_strata // PAGE_ROWS
        rows_8 = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)

        def _copy_row_batch(b_i, _):
          base_s = b_i * jnp.int32(batch_strata)
          base_out_p = b_i * jnp.int32(out_pages_per_batch)

          def _start_row(k, _):
            aligned_row, _ = _row_stratum_addr(base_s + k, max_row)
            pltpu.make_async_copy(
                hbm_ref.at[pl.ds(aligned_row, PAGE_ROWS), :],
                scratch_vmem_ref.at[pl.ds(k * PAGE_ROWS, PAGE_ROWS), :],
                dma_sem,
            ).start()
            return jnp.int32(0)

          def _wait_row(_, unused_state):
            del unused_state
            # As in `_wait_page` below, any `(PAGE_ROWS, PAGE_LANES)` slice
            # drains one `4 KiB` copy from the byte-counting DMA semaphore.
            pltpu.make_async_copy(
                hbm_ref.at[pl.ds(0, PAGE_ROWS), :],
                scratch_vmem_ref.at[pl.ds(0, PAGE_ROWS), :],
                dma_sem,
            ).wait()
            return jnp.int32(0)

          jax.lax.fori_loop(0, batch_strata, _start_row, jnp.int32(0))
          jax.lax.fori_loop(0, batch_strata, _wait_row, jnp.int32(0))

          # Pick each staged page's sampled sublane with static row broadcasts
          # (no dynamic VMEM indexing) and pack 8 sampled rows per output page.
          for op_idx in range(out_pages_per_batch):
            packed = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
            for j in range(PAGE_ROWS):
              k_off = op_idx * PAGE_ROWS + j
              _, sub_r = _row_stratum_addr(base_s + jnp.int32(k_off), max_row)
              blk_i32 = jax.lax.bitcast_convert_type(
                  scratch_vmem_ref[
                      k_off * PAGE_ROWS : (k_off + 1) * PAGE_ROWS, :
                  ],
                  jnp.int32,
              )
              picked = vmem_utils.bcast_row_8x128(blk_i32, 0)
              for r_idx in range(1, PAGE_ROWS):
                picked = jnp.where(
                    sub_r == jnp.int32(r_idx),
                    vmem_utils.bcast_row_8x128(blk_i32, r_idx),
                    picked,
                )
              packed = jnp.where(rows_8 == jnp.int32(j), picked, packed)
            out_vmem_ref[
                pl.ds((base_out_p + jnp.int32(op_idx)) * PAGE_ROWS, PAGE_ROWS),
                :,
            ] = jax.lax.bitcast_convert_type(packed, orig_dtype)
          return jnp.int32(0)

        jax.lax.fori_loop(0, num_row_batches, _copy_row_batch, jnp.int32(0))
        return

      def _copy_batch(b_i, _):
        base_p = b_i * jnp.int32(batch_pages)

        def _start_page(k, _):
          p_i = base_p + k
          p_lo, span_p = stratified_interval_bounds(
              p_i, num_valid_pages, num_sample_pages
          )
          page_off = jnp.minimum(
              p_lo + jax.lax.rem(_stratum_jitter_hash(p_i), span_p),
              max_page_idx,
          )
          src_row = jnp.minimum(
              jnp.maximum(base_row + (page_off << jnp.int32(3)), jnp.int32(0)),
              max_row,
          )
          pltpu.make_async_copy(
              hbm_ref.at[pl.ds(src_row, PAGE_ROWS), :],
              out_vmem_ref.at[pl.ds(p_i * PAGE_ROWS, PAGE_ROWS), :],
              dma_sem,
          ).start()
          return jnp.int32(0)

        def _wait_page(_, unused_state):
          del unused_state
          # Mosaic DMA semaphores count transferred bytes, so waiting on any
          # `(PAGE_ROWS, PAGE_LANES)` slice drains one `4 KiB` page copy.
          pltpu.make_async_copy(
              hbm_ref.at[pl.ds(0, PAGE_ROWS), :],
              out_vmem_ref.at[pl.ds(0, PAGE_ROWS), :],
              dma_sem,
          ).wait()
          return jnp.int32(0)

        jax.lax.fori_loop(0, batch_pages, _start_page, jnp.int32(0))
        jax.lax.fori_loop(0, batch_pages, _wait_page, jnp.int32(0))
        return jnp.int32(0)

      jax.lax.fori_loop(0, num_batches, _copy_batch, jnp.int32(0))

    if not has_secondary:
      _gather_from(hbm0_ref)
    else:
      jax.lax.cond(
          use_hbm1 == jnp.int32(0),
          lambda: _gather_from(hbm0_ref),
          lambda: _gather_from(hbm1_ref),
      )

  in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  inputs = [primary_hbm_2d]
  if has_secondary:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(secondary_hbm_2d)
  in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
  inputs.append(slice_info_smem)
  scratch_shapes: list[Any] = []
  if sample_single_row:
    scratch_shapes.append(
        pltpu.VMEM((batch_strata * PAGE_ROWS, PAGE_LANES), orig_dtype)
    )
  scratch_shapes.append(pltpu.SemaphoreType.DMA)

  return pl.pallas_call(
      _gather_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=scratch_shapes,
      ),
      out_shape=jax.ShapeDtypeStruct(
          (num_sample_pages * PAGE_ROWS, PAGE_LANES), orig_dtype
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=get_vmem_limit_bytes()
      ),
      name=(
          "hbm_gather_stratified_rows"
          if sample_single_row
          else "hbm_gather_stratified_samples"
      ),
  )(*inputs)


def compute_stratified_sample_row_ranks(
    num_valid_rows: int | jax.Array,
    num_sample_rows: int,
    max_rank: int | jax.Array,
) -> jax.Array:
  """Computes arrival-rank estimates for single-row stratified samples.

  Matches `gather_stratified_samples_pallas(..., sample_single_row=True)`:
  sample row `i` stands for stratum `[lo_i, lo_i + span_i)` rows, so its `128`
  elements spread evenly across the stratum's `span_i * 128` arrival ranks.

  Args:
    num_valid_rows: Valid `128`-element rows in the sampled slice (`< 2^24`, so
      `row * 128` fits `int32`).
    num_sample_rows: Power-of-two number of sampled rows (`<= 65,536`).
    max_rank: Largest valid arrival rank (inclusive) used to clamp estimates.

  Returns:
    `(num_sample_rows * 128,)` `int32` arrival ranks in sample order.
  """
  r_i = jnp.arange(num_sample_rows, dtype=jnp.int32)
  r_lo, span_rows = stratified_interval_bounds(
      r_i, num_valid_rows, num_sample_rows
  )
  cols = jnp.arange(PAGE_LANES, dtype=jnp.int32)
  raw_ranks = (r_lo[:, None] << jnp.int32(7)) + cols[None, :] * span_rows[
      :, None
  ]
  clamped_max = jnp.maximum(jnp.int32(max_rank), jnp.int32(0))
  return jnp.minimum(raw_ranks.reshape(-1), clamped_max)


def compute_stratified_sample_ranks(
    num_valid_pages: int | jax.Array,
    num_sample_pages: int,
    max_rank: int | jax.Array,
    *,
    scale_by_16: bool = False,
) -> jax.Array:
  """Computes 1D arrival-rank estimates for `num_sample_pages` sampled pages.

  Args:
    num_valid_pages: Total valid `1,024`-element pages in the HBM slice.
    num_sample_pages: Power-of-two number of sampled pages.
    max_rank: Maximum inclusive arrival rank (`n_elems - 1`, or scaled max).
    scale_by_16: If True, scales ranks by `1/16` (`idx >> 4`) so `10B+` element
      ranks fit in signed `int32`.

  Returns:
    1D `int32` array of length `num_sample_pages * 1024` with arrival ranks.
  """
  p_i = jnp.arange(num_sample_pages, dtype=jnp.int32)
  p_lo, span_pages = stratified_interval_bounds(
      p_i, num_valid_pages, num_sample_pages
  )
  c_i = jnp.arange(PAGE_ELEMS, dtype=jnp.int32)

  # Spread the 1,024 elements of sample page `p_i` uniformly across the stratum
  # interval `[p_lo * 1024, (p_lo + span_pages) * 1024)` instead of clumping
  # them at the jittered `page_off`, so all-equal-key inputs still produce
  # exact uniform `N / B` rank quantiles. Requires `valid_elems < 2^31` when
  # `scale_by_16=False`, or `num_valid_pages * 64 < 2^31` (`<= 34.36B`) when
  # `scale_by_16=True`.
  if scale_by_16:
    raw_ranks = (p_lo[:, None] << jnp.int32(6)) + jax.lax.shift_right_logical(
        c_i[None, :] * span_pages[:, None], jnp.int32(4)
    )
  else:
    raw_ranks = (p_lo[:, None] << jnp.int32(10)) + (
        c_i[None, :] * span_pages[:, None]
    )
  clamped_max = jnp.maximum(jnp.int32(max_rank), jnp.int32(0))
  return jnp.minimum(raw_ranks.reshape(-1), clamped_max)


def select_quantile_pivots(
    sample_keys_i32: jax.Array,
    sample_ranks_i32: jax.Array,
    num_buckets: int,
) -> tuple[jax.Array, jax.Array]:
  """Sorts `(key, rank)` sample pairs and picks `num_buckets - 1` quantiles.

  Pairing each sampled key with its arrival rank ensures that heavily duplicated
  keys (such as `50%` zeros) split evenly across buckets by arrival position
  instead of overflowing a single bucket's `1M`-element VMEM capacity, while
  preserving global arrival order across buckets when `is_stable=True`.

  Args:
    sample_keys_i32: 1D signed `int32` order-preserving sample keys.
    sample_ranks_i32: 1D `int32` approximate arrival ranks for each sample.
    num_buckets: Target number of range buckets (`>= 2`).

  Returns:
    A tuple `(pivot_keys, pivot_ranks)` of 1D `int32` arrays, each of length
    `num_buckets - 1`.
  """
  if num_buckets < 2:
    raise ValueError(f"num_buckets must be >= 2, got {num_buckets}.")
  if (
      sample_keys_i32.ndim != 1
      or sample_keys_i32.shape != sample_ranks_i32.shape
      or sample_keys_i32.shape[0] <= 0
  ):
    raise ValueError(
        "select_quantile_pivots expects matching non-empty 1D key/rank arrays,"
        f" got {sample_keys_i32.shape} and {sample_ranks_i32.shape}."
    )
  s_keys, s_ranks = jax.lax.sort(
      [sample_keys_i32, sample_ranks_i32],
      dimension=-1,
      is_stable=False,
      num_keys=2,
  )
  num_samples = sample_keys_i32.shape[0]
  q_idx = jnp.asarray(
      [((i + 1) * num_samples) // num_buckets for i in range(num_buckets - 1)],
      dtype=jnp.int32,
  )
  return s_keys[q_idx], s_ranks[q_idx]


def pack_flat_pivots_to_vmem(
    p_keys: jax.Array,
    p_ranks: jax.Array,
) -> jax.Array:
  """Packs `<= 128` `(key, rank)` pivots into two `(8, 128)` VMEM blocks.

  Accepts up to `127` active boundaries plus an optional trailing `PAD_I32`
  sentinel. Broadcasts `p_keys` across all 8 sublanes of rows `0..7` and
  `p_ranks` across rows `8..15` (padding unused lanes `>= len(p_keys)` with
  `PAD_I32`), so lane `b` can be compared in parallel across all 8 sublanes.

  Args:
    p_keys: 1D `int32` pivot keys (`len(p_keys) <= 128`).
    p_ranks: 1D `int32` pivot arrival ranks (`len(p_ranks) == len(p_keys)`).

  Returns:
    `(16, 128)` `int32` pivot table ready for `compute_tile_bucket_splits`.
  """
  if (
      p_keys.ndim != 1
      or p_keys.shape != p_ranks.shape
      or p_keys.shape[0] > PAGE_LANES
  ):
    raise ValueError(
        "pack_flat_pivots_to_vmem expects matching 1D arrays of length <= 128,"
        f" got {p_keys.shape} and {p_ranks.shape}."
    )
  num_pivots = p_keys.shape[0]
  pad_tail = jnp.full(
      (PAGE_LANES - num_pivots,), vmem_utils.PAD_I32, dtype=jnp.int32
  )
  key_128 = jnp.concatenate([p_keys, pad_tail], axis=0)
  rank_128 = jnp.concatenate([p_ranks, pad_tail], axis=0)
  key_blk = jnp.broadcast_to(
      key_128.reshape((1, PAGE_LANES)), (PAGE_ROWS, PAGE_LANES)
  )
  rank_blk = jnp.broadcast_to(
      rank_128.reshape((1, PAGE_LANES)), (PAGE_ROWS, PAGE_LANES)
  )
  return jnp.concatenate([key_blk, rank_blk], axis=0)


def pack_cascaded_pivots_to_vmem(
    p_keys: jax.Array,
    p_ranks: jax.Array,
    num_coarse_groups: int,
) -> jax.Array:
  """Packs `G * 32 - 1` fine pivots into `(2 * (G + 1) * 8, 128)` VMEM blocks.

  Reshapes the `G * 32 - 1` fine pivots (+ 1 `PAD_I32` sentinel) into `(G, 32)`
  groups: column `31` of each group forms the `G - 1` coarse group boundaries
  stored in rows `[0:16, :]`, and columns `0..30` of group `g` form its 31
  internal fine boundaries (with group `g`'s upper coarse bound in column `31`)
  stored in rows `[(2 + 2 * g) * 8 : (4 + 2 * g) * 8, :]`.

  Args:
    p_keys: 1D `int32` array of `G * 32 - 1` fine bucket pivot keys.
    p_ranks: 1D `int32` array of `G * 32 - 1` fine bucket pivot ranks.
    num_coarse_groups: Number of coarse groups `G` (`B = G * 32`).

  Returns:
    `int32` table with coarse pivots in `[0:16, :]` and interleaved per-group
    fine pivots in `[16:, :]`.
  """
  if num_coarse_groups < 1 or num_coarse_groups > PAGE_LANES:
    raise ValueError(
        "pack_cascaded_pivots_to_vmem expects 1 <= num_coarse_groups <= 128,"
        f" got {num_coarse_groups}."
    )
  expected_pivots = num_coarse_groups * FINE_BUCKETS_PER_GROUP - 1
  if p_keys.shape != (expected_pivots,) or p_ranks.shape != (expected_pivots,):
    raise ValueError(
        f"pack_cascaded_pivots_to_vmem expects {expected_pivots} pivots, got"
        f" {p_keys.shape} and {p_ranks.shape}."
    )
  pad_1 = jnp.full((1,), vmem_utils.PAD_I32, dtype=jnp.int32)
  fine_keys = jnp.concatenate([p_keys, pad_1], axis=0).reshape(
      (num_coarse_groups, FINE_BUCKETS_PER_GROUP)
  )
  fine_ranks = jnp.concatenate([p_ranks, pad_1], axis=0).reshape(
      (num_coarse_groups, FINE_BUCKETS_PER_GROUP)
  )

  coarse_2d = pack_flat_pivots_to_vmem(
      fine_keys[:, FINE_BUCKETS_PER_GROUP - 1],
      fine_ranks[:, FINE_BUCKETS_PER_GROUP - 1],
  )
  pad_fine = jnp.full(
      (num_coarse_groups, PAGE_LANES - FINE_BUCKETS_PER_GROUP),
      vmem_utils.PAD_I32,
      dtype=jnp.int32,
  )
  f_key_blks = jnp.broadcast_to(
      jnp.concatenate([fine_keys, pad_fine], axis=1)[:, None, :],
      (num_coarse_groups, PAGE_ROWS, PAGE_LANES),
  )
  f_rank_blks = jnp.broadcast_to(
      jnp.concatenate([fine_ranks, pad_fine], axis=1)[:, None, :],
      (num_coarse_groups, PAGE_ROWS, PAGE_LANES),
  )
  fine_interleaved = jnp.stack([f_key_blks, f_rank_blks], axis=1).reshape(
      (2 * num_coarse_groups * PAGE_ROWS, PAGE_LANES)
  )
  return jnp.concatenate([coarse_2d, fine_interleaved], axis=0)


def gather_stratified_rows_1level(
    x_2d: jax.Array,
    n_elems: int,
    *,
    max_sample_rows: int = 2048,
) -> tuple[jax.Array, jax.Array]:
  """Gathers jittered stratified `(128,)` HBM rows and arrival ranks (`<= 1B`).

  Args:
    x_2d: 2D HBM input of shape `(rows, 128)`.
    n_elems: Total number of valid elements (`<= 1,073,741,824`).
    max_sample_rows: Power-of-two cap on sampled `128`-element rows.

  Returns:
    A tuple `(sample_keys_i32, sample_ranks_i32)` of 1D `int32` arrays.
  """
  if (
      max_sample_rows <= 0
      or max_sample_rows > 65536
      or (max_sample_rows & (max_sample_rows - 1)) != 0
  ):
    raise ValueError(
        "max_sample_rows must be a power of two in [1, 65536], got"
        f" {max_sample_rows}."
    )
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_2d.dtype)
  if x_2d.ndim != 2 or x_2d.shape[1] != PAGE_LANES or x_2d.shape[0] < 1:
    raise ValueError(
        f"x_2d must have shape (rows >= 1, 128), got {x_2d.shape}."
    )
  if n_elems <= 0 or n_elems > SINGLE_LEVEL_MAX_ELEMS:
    raise ValueError(
        "gather_stratified_rows_1level expects 1 <= n_elems <="
        f" {SINGLE_LEVEL_MAX_ELEMS}, got {n_elems}."
    )
  num_valid_rows = max(min(n_elems // PAGE_LANES, x_2d.shape[0]), 1)
  capped_rows = min(num_valid_rows, max_sample_rows)
  row_shift = capped_rows.bit_length() - 1
  num_sample_rows = 1 << row_shift

  i = jnp.arange(num_sample_rows, dtype=jnp.int32)
  r_lo, span_r = stratified_interval_bounds(i, num_valid_rows, num_sample_rows)
  u_hash = i.astype(jnp.uint32) * jnp.uint32(0x9E3779B9)
  jitter = jax.lax.rem(
      jax.lax.shift_right_logical(u_hash, jnp.uint32(16)).astype(jnp.int32),
      span_r,
  )
  row_idx = jnp.minimum(r_lo + jitter, jnp.int32(num_valid_rows - 1))
  samples_1d = x_2d[row_idx, :].reshape(-1)
  # Canonicalize `-0.0` to `+0.0` so equal zeros split by arrival rank instead
  # of placing `-0.0` before `+0.0` across buckets when `is_stable=True`.
  sample_keys = vmem_utils.to_signed_sortable_i32(
      samples_1d, orig_dtype, canonicalize_neg_zero=True
  )
  cols = jnp.arange(PAGE_LANES, dtype=jnp.int32)
  ranks_2d = (r_lo[:, None] << jnp.int32(7)) + cols[None, :] * span_r[:, None]
  sample_ranks = jnp.minimum(
      ranks_2d.reshape(-1), jnp.int32(max(n_elems - 1, 0))
  )
  return sample_keys, sample_ranks


def extract_flat_pivots(
    x_2d: jax.Array,
    n_elems: int,
    *,
    num_buckets: int,
    max_sample_rows: int = 2048,
) -> jax.Array:
  """Extracts `(16, 128)` flat `(key, rank)` pivots for `num_buckets <= 128`."""
  sample_keys, sample_ranks = gather_stratified_rows_1level(
      x_2d, n_elems, max_sample_rows=max_sample_rows
  )
  p_keys, p_ranks = select_quantile_pivots(
      sample_keys, sample_ranks, num_buckets
  )
  return pack_flat_pivots_to_vmem(p_keys, p_ranks)


def extract_cascaded_pivots(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_coarse_groups: int,
    num_sample_pages: int = 1024,
    n_elems_static: int | None = None,
    sample_single_row: bool = False,
) -> jax.Array:
  """Extracts and packs coarse + fine `(key, rank)` pivots for Pass 1.

  Args:
    primary_hbm_2d: Primary 2D HBM buffer of shape `(rows, 128)`.
    secondary_hbm_2d: Optional secondary HBM buffer (`slack_hbm` in 2-level
      mode), or `None` for 1-level HBM sorting.
    slice_info_smem: `(1, 4)` `int32` SMEM `[use_secondary, base_row, n_elems,
      0]` describing the active HBM slice when `n_elems_static` is `None`.
    num_coarse_groups: Number of coarse groups `G` (`B = G * 32` fine buckets).
    num_sample_pages: Power-of-two sample pages for dynamic Pallas gathering
      (ignored on the static 1-level path, which samples `2,048` rows for
      `B <= 256` and `8,192` rows for `B > 256`).
    n_elems_static: Static valid element count for 1-level sorting (enabling a
      vectorized row gather without launching a separate Pallas kernel), or
      `None` when slice bounds live dynamically in `slice_info_smem`.
    sample_single_row: Forwarded to `gather_stratified_samples_pallas` on the
      dynamic path so each output row comes from its own jittered stratum.

  Returns:
    `(2 * (G + 1) * 8, 128)` `int32` coarse + fine pivot table.
  """
  num_fine_buckets = num_coarse_groups * FINE_BUCKETS_PER_GROUP
  if secondary_hbm_2d is None and n_elems_static is not None:
    max_rows = 8192 if num_fine_buckets > 256 else 2048
    sample_keys, sample_ranks = gather_stratified_rows_1level(
        primary_hbm_2d, n_elems_static, max_sample_rows=max_rows
    )
    p_keys, p_ranks = select_quantile_pivots(
        sample_keys, sample_ranks, num_fine_buckets
    )
    return pack_cascaded_pivots_to_vmem(p_keys, p_ranks, num_coarse_groups)

  orig_dtype = jnp.dtype(primary_hbm_2d.dtype)
  valid_elems = slice_info_smem[0, 2]
  num_valid_rows = jnp.maximum(
      jax.lax.shift_right_logical(valid_elems, jnp.int32(7)),
      jnp.int32(PAGE_ROWS),
  )
  gather_info = slice_info_smem.at[0, 2].set(num_valid_rows)
  samples_2d = gather_stratified_samples_pallas(
      primary_hbm_2d,
      secondary_hbm_2d,
      gather_info,
      num_sample_pages=num_sample_pages,
      sample_single_row=sample_single_row,
  )
  sample_keys = vmem_utils.to_signed_sortable_i32(
      samples_2d.reshape(-1), orig_dtype, canonicalize_neg_zero=True
  )
  if sample_single_row:
    sample_ranks = compute_stratified_sample_row_ranks(
        num_valid_rows,
        num_sample_pages * PAGE_ROWS,
        valid_elems - jnp.int32(1),
    )
  else:
    num_valid_pages = jnp.maximum(
        jax.lax.shift_right_logical(num_valid_rows, jnp.int32(3)), jnp.int32(1)
    )
    sample_ranks = compute_stratified_sample_ranks(
        num_valid_pages,
        num_sample_pages,
        valid_elems - jnp.int32(1),
        scale_by_16=False,
    )
  p_keys, p_ranks = select_quantile_pivots(
      sample_keys, sample_ranks, num_fine_buckets
  )
  return pack_cascaded_pivots_to_vmem(p_keys, p_ranks, num_coarse_groups)


def extract_super_pivots(
    x_2d: jax.Array,
    n_elems: int,
    *,
    num_super: int = SUPER_BUCKETS,
    num_sample_pages: int = 4096,
) -> jax.Array:
  """Extracts `(16, 128)` super-bucket pivots using `1/16`-scaled ranks.

  Args:
    x_2d: 2D HBM input `(rows, 128)`.
    n_elems: Total valid elements (up to `32B`; scaled ranks fit `int32`).
    num_super: Number of super-buckets (`<= 128`, default `32`).
    num_sample_pages: Power-of-two `4 KiB` pages gathered into VMEM (callers on
      `20 MiB` VMEM chips should pass `<= 2,048` = `8 MiB`).

  Returns:
    `(16, 128)` `int32` pivot table for `run_super_bucket_pass1`.
  """
  orig_dtype = jnp.dtype(x_2d.dtype)
  num_valid_rows = max(min(n_elems // PAGE_LANES, x_2d.shape[0]), PAGE_ROWS)
  gather_info = jnp.array([[0, 0, num_valid_rows, 0]], dtype=jnp.int32)
  samples_2d = gather_stratified_samples_pallas(
      x_2d, None, gather_info, num_sample_pages=num_sample_pages
  )
  sample_keys = vmem_utils.to_signed_sortable_i32(
      samples_2d.reshape(-1), orig_dtype, canonicalize_neg_zero=True
  )
  num_valid_pages = max(num_valid_rows >> 3, 1)
  max_scaled_rank = max((num_valid_pages << 6) - 1, 0)
  sample_ranks = compute_stratified_sample_ranks(
      num_valid_pages,
      num_sample_pages,
      max_scaled_rank,
      scale_by_16=True,
  )
  p_keys, p_ranks = select_quantile_pivots(sample_keys, sample_ranks, num_super)
  return pack_flat_pivots_to_vmem(p_keys, p_ranks)


def _canonicalize_encoded_keys_for_splits(
    encoded_i32: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    is_stable: bool,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Canonicalizes `-0.0` / `NaN` tags on encoded keys for pivot comparisons."""
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return encoded_i32
  if not is_stable and use_zero_gap is None:
    # Unstable `to_signed_sortable_i32` already canonicalized NaNs and matches
    # pivot keys everywhere except `-0.0` (`-1`), which maps to `+0.0` (`0`).
    return jnp.where(encoded_i32 == jnp.int32(-1), jnp.int32(0), encoded_i32)
  # Stable zero-gap encoding places `±0.0` tags in `[0, 0x00200000)` (checked
  # via the wider subnormal-free `[0, 0x00800000)` band) and NaN tags in
  # `[0x7FA00000, 0x7FC00000)`; collapse both to their canonical keys.
  is_zero_range = (encoded_i32 >= jnp.int32(0)) & (
      encoded_i32 < jnp.int32(0x00800000)
  )
  is_nan_range = (encoded_i32 >= jnp.int32(0x7FA00000)) & (
      encoded_i32 < jnp.int32(0x7FC00000)
  )
  if use_zero_gap is not None:
    # Bitwise masks avoid bool-vector arith.select (fails on jax 0.12.0).
    is_zero_range = (use_zero_gap & is_zero_range) | (
        (~use_zero_gap) & (encoded_i32 == jnp.int32(-1))
    )
    is_nan_range = is_nan_range & use_zero_gap
  return jnp.where(
      is_zero_range,
      jnp.int32(0),
      jnp.where(is_nan_range, jnp.int32(0x7FC00000), encoded_i32),
  )


def sort_16k_tile_for_hbm_with_split_keys(
    raw_tile: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    is_stable: bool,
    use_zero_gap: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Sorts a `(128, 128)` tile and returns transposed keys for split search.

  Reuses the column-major `int32` keys already computed inside
  `tp_sort_16k_tile_with_transposed`, avoiding a redundant `float32 -> int32`
  re-encode and `(128, 128)` XLU transpose inside `compute_tile_bucket_splits`.

  Args:
    raw_tile: Unsorted `(128, 128)` tile (`float32` or `int32`).
    orig_dtype: Element dtype of `raw_tile`.
    is_stable: Whether to preserve relative arrival order of equal keys.
    use_zero_gap: Optional runtime scalar boolean selecting zero-gap vs raw
      IEEE-754 key encoding inside a single compiled kernel.

  Returns:
    Tuple `(sorted_tile, sorted_keys_t_i32)` ready for
    `compute_tile_bucket_splits`.
  """
  keys_i32 = vmem_utils.encode_sortable_i32(
      raw_tile, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )
  sorted_i32, sorted_t_i32 = (
      transpose_planar_sort.tp_sort_16k_tile_with_transposed(keys_i32)
  )
  sorted_tile = vmem_utils.decode_sortable_i32(
      sorted_i32, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )
  split_keys_t = _canonicalize_encoded_keys_for_splits(
      sorted_t_i32, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )
  return sorted_tile, split_keys_t


def sort_16k_tile_for_hbm(
    raw_tile: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    is_stable: bool,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Sorts a `(128, 128)` tile in VREGs (exact `±0.0`/`NaN` iff `is_stable`)."""
  keys_i32 = vmem_utils.encode_sortable_i32(
      raw_tile, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )
  sorted_i32 = transpose_planar_sort.tp_sort_16k_tile(keys_i32)
  return vmem_utils.decode_sortable_i32(
      sorted_i32, orig_dtype, is_stable=is_stable, use_zero_gap=use_zero_gap
  )


def compute_tile_bucket_splits(
    sorted_tile: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    piv_keys_vreg: jax.Array,
    piv_ranks_vreg: jax.Array,
    *,
    tile_base_rank: jax.Array,
    valid_in_tile: jax.Array,
    num_buckets: int,
    is_full_tile: bool = False,
    use_scaled_rank: bool = False,
    sorted_keys_t_i32: jax.Array | None = None,
) -> jax.Array:
  """Finds `[start, end, count]` per bucket inside a sorted `(128, 128)` tile.

  Stability invariant: compares `(sorted_tile[r, c], tile_base_rank + r * 128 +
  c)` using post-sort intra-tile positions. Within a sorted `16K` tile `t`,
  `(key, rank)` is monotonically non-decreasing (making the 7-step row-max
  binary search exact), strictly separated across tiles `t < t + 1`, and splits
  equal-key runs along their already-stable intra-tile arrival order.

  Args:
    sorted_tile: Row-major sorted `(128, 128)` tile.
    orig_dtype: Element dtype of `sorted_tile`.
    piv_keys_vreg: `(8, 128)` VREG of bucket pivot keys in signed `int32`.
    piv_ranks_vreg: `(8, 128)` VREG of bucket pivot arrival ranks.
    tile_base_rank: Base arrival rank of element `0` in `sorted_tile`.
    valid_in_tile: Number of valid (unpadded) elements in `sorted_tile`.
    num_buckets: Number of active buckets (`<= 128`).
    is_full_tile: True when `valid_in_tile` is statically `16,384`.
    use_scaled_rank: True when ranks use `1/16` scaling (`idx >> 4`).
    sorted_keys_t_i32: Optional pre-transposed canonical signed-sortable `int32`
      keys from `sort_16k_tile_for_hbm_with_split_keys`, skipping re-encoding
      and `(128, 128)` transposition when provided.

  Returns:
    `(8, 128)` `int32` VREG where lane `b` holds `start` in `SPLIT_START_ROW`
    (row 0), `end` in `SPLIT_END_ROW` (row 1), and `count = end - start` in
    `SPLIT_COUNT_ROW` (row 2).
  """
  if num_buckets < 1 or num_buckets > PAGE_LANES:
    raise ValueError(
        "compute_tile_bucket_splits expects 1 <= num_buckets <= 128, got"
        f" {num_buckets}."
    )
  rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)

  # Phase 1 (Row-level binary search): Because `sorted_tile` is row-major
  # sorted, column 127 holds each row's maximum key. Transposing puts all 128
  # row maximums into row 7 of `k_tile_t[120:128, :]`, letting up to 128 pivots
  # binary-search row maximums `0..126` in 7 steps (stopping at `r_full <= 127`
  # so row `r_full` is always in bounds for Phase 2).
  if sorted_keys_t_i32 is not None:
    k_tile_t = sorted_keys_t_i32
  else:
    k_tile = vmem_utils.to_signed_sortable_i32(
        sorted_tile, orig_dtype, canonicalize_neg_zero=True
    )
    k_tile_t = jnp.transpose(k_tile, (1, 0))
  row_max_k = vmem_utils.bcast_row_8x128(k_tile_t[120:128, :], 7)
  base_end_rank = tile_base_rank + jnp.int32(7 if use_scaled_rank else 127)
  row_rank_shift = jnp.int32(3 if use_scaled_rank else 7)

  r_full = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
  for step in (64, 32, 16, 8, 4, 2, 1):
    probe = r_full + jnp.int32(step - 1)
    pk_probe = jnp.take_along_axis(
        row_max_k, probe, axis=1, mode="promise_in_bounds"
    )
    pr_probe = base_end_rank + (probe << row_rank_shift)
    le_row = (pk_probe < piv_keys_vreg) | (
        (pk_probe == piv_keys_vreg) & (pr_probe <= piv_ranks_vreg)
    )
    if not is_full_tile:
      lin_end = (probe << jnp.int32(7)) + jnp.int32(127)
      le_row = le_row & (lin_end < valid_in_tile)
    r_full = jnp.where(le_row, r_full + jnp.int32(step), r_full)

  # Phase 2 (Straddling-row scan): `r_full` is in `[0, 127]`, with all elements
  # in rows `0 .. r_full - 1` `<= pivot` and row `r_full` the sole straddling
  # row (or row `127` when all 128 rows are `<= pivot`). Scan its 16 `(8,)`
  # column chunks and sum matches across sublanes.
  base_straddle_lin = (r_full << jnp.int32(7)) + rows
  base_straddle_rank = (
      tile_base_rank + (r_full << jnp.int32(3))
      if use_scaled_rank
      else tile_base_rank + base_straddle_lin
  )
  col_acc = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
  for c_blk in range(16):
    k_col = jnp.take_along_axis(
        k_tile_t[c_blk * PAGE_ROWS : (c_blk + 1) * PAGE_ROWS, :],
        r_full,
        axis=1,
        mode="promise_in_bounds",
    )
    # When `use_scaled_rank=True` (`>> 4`), all 8 columns in `c_blk` share the
    # same scaled rank offset `c_blk >> 1`.
    rank_col = base_straddle_rank + jnp.int32(
        (c_blk >> 1) if use_scaled_rank else (c_blk * PAGE_ROWS)
    )
    le_col = (k_col < piv_keys_vreg) | (
        (k_col == piv_keys_vreg) & (rank_col <= piv_ranks_vreg)
    )
    if not is_full_tile:
      lin_col = base_straddle_lin + jnp.int32(c_blk * PAGE_ROWS)
      le_col = le_col & (lin_col < valid_in_tile)
    col_acc = col_acc + le_col.astype(jnp.int32)

  col_sum = vmem_utils.vpu_reduce_sublanes_8x128(col_acc)
  raw_split_idx = (r_full << jnp.int32(7)) + col_sum
  split_idx = (
      raw_split_idx
      if is_full_tile
      else jnp.minimum(raw_split_idx, valid_in_tile)
  )
  # Phase 3 (Adjacent split differencing): `r_b` is the cumulative upper bound
  # for bucket `b`; shifting right by 1 gives `l_b` and `cnt_b = r_b - l_b`.
  r_b = jnp.where(cols >= jnp.int32(num_buckets - 1), valid_in_tile, split_idx)
  r_prev = jnp.take_along_axis(
      r_b,
      jnp.maximum(cols - jnp.int32(1), jnp.int32(0)),
      axis=1,
      mode="promise_in_bounds",
  )
  l_b = jnp.where(cols == jnp.int32(0), jnp.int32(0), r_prev)
  cnt_b = r_b - l_b
  return jnp.where(
      rows == jnp.int32(SPLIT_START_ROW),
      l_b,
      jnp.where(rows == jnp.int32(SPLIT_END_ROW), r_b, cnt_b),
  )


def _add_u64_pair(
    a_lo: jax.Array, a_hi: jax.Array, b_lo: jax.Array, b_hi: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Adds two `(lo_u32, hi_u32)` pairs without requiring `x64`."""
  s_lo = a_lo + b_lo
  carry = (s_lo < a_lo).astype(jnp.uint32)
  return s_lo, a_hi + b_hi + carry


def _sub_u64_pair(
    a_lo: jax.Array, a_hi: jax.Array, b_lo: jax.Array, b_hi: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Subtracts `(b_lo, b_hi)` from `(a_lo, a_hi)` (`a >= b`) in `uint32`."""
  borrow = (a_lo < b_lo).astype(jnp.uint32)
  return a_lo - b_lo, a_hi - b_hi - borrow


def _reduce_31bit_limbs_to_u64(
    lo31_3d: jax.Array, hi31_3d: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Reduces `(B, 1024)` 31-bit `(lo, hi)` limbs into `(lo_u32, hi_u32)`."""
  # Each limb is in `[0, 2^31)`. Split `lo31` into 15-bit + 16-bit halves so
  # 1,024-element `uint32` sums (`<= 1024 * 65535 = 67M`) never overflow `u32`.
  lo_u = lo31_3d.astype(jnp.uint32)
  hi_u = hi31_3d.astype(jnp.uint32)
  lo15 = lo_u & jnp.uint32(0x7FFF)
  hi16 = lo_u >> jnp.uint32(15)
  s_lo15 = jnp.sum(lo15, axis=1, dtype=jnp.uint32)
  s_hi16 = jnp.sum(hi16, axis=1, dtype=jnp.uint32) + (s_lo15 >> jnp.uint32(15))
  # Total `lo31` sum = `(s_lo15 & 0x7FFF) + (s_hi16 << 15)` (value < 2^41).
  sum_lo_lo = (s_lo15 & jnp.uint32(0x7FFF)) | (
      (s_hi16 & jnp.uint32(0x1FFFF)) << jnp.uint32(15)
  )
  sum_lo_hi = s_hi16 >> jnp.uint32(17)
  # Each `hi31` unit represents `2^31`, so `sum(hi31) * 2^31` contributes
  # `(s_hi & 1) << 31` to `lo_u32` and `s_hi >> 1` to `hi_u32`.
  s_hi = jnp.sum(hi_u, axis=1, dtype=jnp.uint32)
  hi_contrib_lo = (s_hi & jnp.uint32(1)) << jnp.uint32(31)
  hi_contrib_hi = s_hi >> jnp.uint32(1)
  return _add_u64_pair(sum_lo_lo, sum_lo_hi, hi_contrib_lo, hi_contrib_hi)


def _count_pivots_le_pallas(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    piv_keys_1d: jax.Array,
    piv_ranks_1d: jax.Array,
    bounds_smem: jax.Array,
    *,
    num_buckets: int,
    use_scaled_rank: bool,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Streams an HBM slice and returns cumulative `(lo_u32, hi_u32)` bin counts.

  Counts exact bucket populations for `num_buckets` (`2 <= B <= 64`) sorted
  `(key, rank)` pivots using zero extra HBM and 4-bin byte-packed VREG
  counters flushed to 31-bit `(lo, hi)` limbs per 64-page batch (exact up to
  `32B+` elements without `x64`).

  Args:
    primary_hbm_2d: Primary 2D HBM array `(rows, 128)`.
    secondary_hbm_2d: Optional secondary HBM buffer (`slack_hbm`) or `None`.
    slice_info_smem: `(1, 4)` `int32` SMEM `[use_secondary, base_row, n_elems,
      0]` (ignored when `n_elems_static` is set and `secondary_hbm_2d` is
      `None`).
    piv_keys_1d: `(num_buckets - 1,)` sorted signed-sortable `int32` keys.
    piv_ranks_1d: `(num_buckets - 1,)` `int32` arrival ranks.
    bounds_smem: `(2, 4)` `int32` SMEM range filter: row 0 = `[has_lo, lo_k,
      lo_r, 0]` (`>` lower bound), row 1 = `[has_hi, hi_k, hi_r, 0]` (`<=` upper
      bound).
    num_buckets: Number of target buckets (`2 <= num_buckets <= 64`).
    use_scaled_rank: Whether arrival ranks use `1/16` scaling (`idx >> 4`).
    n_elems_static: Static valid element count when reading from `0`.
    tail_tile_2d: Optional `(128, 128)` tail tile when `n_elems_static` is set.
    dma_tail_from_hbm: True when static tail is page-aligned inside HBM.

  Returns:
    Tuple `(cum_lo_u32, cum_hi_u32)` of shape `(num_buckets,)` where entry `b`
    is the cumulative count of in-range elements in buckets `0 .. b`.
  """
  if num_buckets < 2 or num_buckets > 64:
    raise ValueError(
        "_count_pivots_le_pallas requires 2 <= num_buckets <= 64, got"
        f" {num_buckets}."
    )
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(primary_hbm_2d.dtype)
  has_secondary = secondary_hbm_2d is not None
  num_pivots = num_buckets - 1
  num_bins_padded = ((num_buckets + 3) // 4) * 4
  num_groups = num_bins_padded // 4

  piv_2d = pack_flat_pivots_to_vmem(piv_keys_1d, piv_ranks_1d)
  batch_pages = 64
  batch_rows = batch_pages * PAGE_ROWS
  can_batch64 = primary_hbm_2d.shape[0] >= batch_rows and (
      not has_secondary or secondary_hbm_2d.shape[0] >= batch_rows
  )
  use_vmem_tail = (
      not has_secondary
      and n_elems_static is not None
      and tail_tile_2d is not None
      and not dma_tail_from_hbm
      and (n_elems_static % TILE_ELEMS) > 0
  )
  if n_elems_static is not None and not has_secondary and not use_vmem_tail:
    req_rows = ((n_elems_static + PAGE_ELEMS - 1) // PAGE_ELEMS) * PAGE_ROWS
    if primary_hbm_2d.shape[0] < req_rows:
      raise ValueError(
          f"_count_pivots_le_pallas requires primary_hbm_2d rows >= {req_rows}"
          f" when tail_tile_2d is unused, got {primary_hbm_2d.shape}."
      )
  steps = tuple(s for s in (32, 16, 8, 4, 2, 1) if s < num_buckets)

  def _kernel(*args):
    idx = 0
    hbm0_ref = args[idx]
    idx += 1
    hbm1_ref = args[idx] if has_secondary else hbm0_ref
    idx += int(has_secondary)
    tail_vmem_ref = args[idx] if use_vmem_tail else None
    idx += int(use_vmem_tail)
    piv_vmem_ref = args[idx]
    info_smem_ref = args[idx + 1]
    bounds_smem_ref = args[idx + 2]
    lo_out_ref = args[idx + 3]
    hi_out_ref = args[idx + 4]
    vmem_in_ref, dma_sem = args[idx + 5 :]

    rows = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (PAGE_ROWS, PAGE_LANES), 1)
    lin_idx = (rows << jnp.int32(7)) + cols
    pk_vreg = piv_vmem_ref[pl.ds(0, PAGE_ROWS), :]
    pr_vreg = piv_vmem_ref[pl.ds(PAGE_ROWS, PAGE_ROWS), :]

    zero_blk = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
    for b in range(num_buckets):
      lo_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :] = zero_blk
      hi_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :] = zero_blk

    no_lo = (
        jnp.broadcast_to(bounds_smem_ref[0, 0], (PAGE_ROWS, PAGE_LANES))
        == jnp.int32(0)
    )
    lo_k = bounds_smem_ref[0, 1]
    lo_r = bounds_smem_ref[0, 2]
    no_hi = (
        jnp.broadcast_to(bounds_smem_ref[1, 0], (PAGE_ROWS, PAGE_LANES))
        == jnp.int32(0)
    )
    hi_k = bounds_smem_ref[1, 1]
    hi_r = bounds_smem_ref[1, 2]

    def _classify_and_accum_page(raw_page, page_idx, valid_cnt, acc, is_full):
      keys = vmem_utils.to_signed_sortable_i32(
          raw_page, orig_dtype, canonicalize_neg_zero=True
      )
      if use_scaled_rank:
        ranks = (page_idx << jnp.int32(6)) + jax.lax.shift_right_logical(
            lin_idx, jnp.int32(4)
        )
      else:
        ranks = (page_idx << jnp.int32(10)) + lin_idx

      lo_ok = (keys > lo_k) | ((keys == lo_k) & (ranks > lo_r))
      hi_ok = (keys < hi_k) | ((keys == hi_k) & (ranks <= hi_r))
      # Bitwise masks avoid bool-vector arith.select (fails on jax 0.12.0).
      in_range = (no_lo | lo_ok) & (no_hi | hi_ok)
      if not is_full:
        in_range = in_range & (lin_idx < valid_cnt)

      bin_idx = jnp.zeros((PAGE_ROWS, PAGE_LANES), dtype=jnp.int32)
      for step in steps:
        probe = bin_idx + jnp.int32(step - 1)
        safe_probe = jnp.minimum(probe, jnp.int32(num_pivots - 1))
        pk = jnp.take_along_axis(
            pk_vreg, safe_probe, axis=1, mode="promise_in_bounds"
        )
        pr = jnp.take_along_axis(
            pr_vreg, safe_probe, axis=1, mode="promise_in_bounds"
        )
        gt = (keys > pk) | ((keys == pk) & (ranks > pr))
        bin_idx = jnp.where(
            gt & (probe < jnp.int32(num_pivots)),
            bin_idx + jnp.int32(step),
            bin_idx,
        )

      # Pack 4 x 8-bit bin counters per `int32` lane in `acc[0..num_groups-1]`
      # (safe from byte carry since each batch flushes after `64 <= 255` pages),
      # then unpack into 31-bit `(lo, hi)` VMEM limbs in `_flush_acc`.
      byte_val = jnp.where(
          in_range,
          jax.lax.shift_left(
              jnp.int32(1), (bin_idx & jnp.int32(3)) << jnp.int32(3)
          ),
          jnp.int32(0),
      )
      grp = jax.lax.shift_right_logical(bin_idx, jnp.int32(2))
      return tuple(
          acc[g] + jnp.where(grp == jnp.int32(g), byte_val, jnp.int32(0))
          for g in range(num_groups)
      )

    def _flush_acc(acc):
      for g in range(num_groups):
        for sub in range(4):
          b = g * 4 + sub
          if b < num_buckets:
            delta = jax.lax.shift_right_logical(
                acc[g], jnp.int32(sub * 8)
            ) & jnp.int32(0xFF)
            old_lo = lo_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :]
            new_lo = old_lo + delta
            carry = jax.lax.shift_right_logical(new_lo, jnp.int32(31))
            lo_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :] = new_lo & jnp.int32(
                0x7FFFFFFF
            )
            hi_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :] = (
                hi_out_ref[pl.ds(b * PAGE_ROWS, PAGE_ROWS), :] + carry
            )

    init_acc = tuple(zero_blk for _ in range(num_groups))
    use_sec = info_smem_ref[0, 0]
    base_row_s = (
        jnp.int32(0)
        if (n_elems_static is not None and not has_secondary)
        else info_smem_ref[0, 1]
    )

    def _read_hbm_rows(row_off, n_rows: int):
      src_r = jnp.maximum(base_row_s + row_off, jnp.int32(0))
      src_r0 = jnp.minimum(src_r, jnp.int32(hbm0_ref.shape[0] - n_rows))
      if not has_secondary:
        pltpu.async_copy(
            hbm0_ref.at[pl.ds(src_r0, n_rows), :],
            vmem_in_ref.at[pl.ds(0, n_rows), :],
            dma_sem,
        ).wait()
        return
      src_r1 = jnp.minimum(src_r, jnp.int32(hbm1_ref.shape[0] - n_rows))
      jax.lax.cond(
          use_sec == jnp.int32(0),
          lambda: pltpu.async_copy(
              hbm0_ref.at[pl.ds(src_r0, n_rows), :],
              vmem_in_ref.at[pl.ds(0, n_rows), :],
              dma_sem,
          ).wait(),
          lambda: pltpu.async_copy(
              hbm1_ref.at[pl.ds(src_r1, n_rows), :],
              vmem_in_ref.at[pl.ds(0, n_rows), :],
              dma_sem,
          ).wait(),
      )

    def _process_full_pages(total_full_pages):
      num_batches = (
          jax.lax.shift_right_logical(total_full_pages, jnp.int32(6))
          if can_batch64
          else jnp.int32(0)
      )

      def _batch_body(b_i, _):
        base_p = b_i << jnp.int32(6)
        _read_hbm_rows(base_p * PAGE_ROWS, batch_rows)
        acc = jax.lax.fori_loop(
            0,
            batch_pages,
            lambda p, a: _classify_and_accum_page(
                vmem_in_ref[pl.ds(p * PAGE_ROWS, PAGE_ROWS), :],
                base_p + p,
                jnp.int32(PAGE_ELEMS),
                a,
                True,
            ),
            init_acc,
        )
        _flush_acc(acc)
        return jnp.int32(0)

      jax.lax.fori_loop(0, num_batches, _batch_body, jnp.int32(0))
      rem_start = num_batches << jnp.int32(6)

      def _rem_page_body(p_i, _):
        _read_hbm_rows(p_i * PAGE_ROWS, PAGE_ROWS)
        page_acc = _classify_and_accum_page(
            vmem_in_ref[pl.ds(0, PAGE_ROWS), :],
            p_i,
            jnp.int32(PAGE_ELEMS),
            init_acc,
            True,
        )
        _flush_acc(page_acc)
        return jnp.int32(0)

      jax.lax.fori_loop(
          rem_start, total_full_pages, _rem_page_body, jnp.int32(0)
      )

    if n_elems_static is not None and not has_secondary:
      if use_vmem_tail:
        num_full_tiles = n_elems_static // TILE_ELEMS
        rem_elems = n_elems_static - num_full_tiles * TILE_ELEMS
        full_pages = num_full_tiles * 16
        _process_full_pages(jnp.int32(full_pages))
        assert tail_vmem_ref is not None
        tail_acc = init_acc
        for p_t in range(16):
          v_cnt = min(max(rem_elems - p_t * PAGE_ELEMS, 0), PAGE_ELEMS)
          if v_cnt > 0:
            tail_acc = _classify_and_accum_page(
                tail_vmem_ref[pl.ds(p_t * PAGE_ROWS, PAGE_ROWS), :],
                jnp.int32(full_pages + p_t),
                jnp.int32(v_cnt),
                tail_acc,
                v_cnt == PAGE_ELEMS,
            )
        _flush_acc(tail_acc)
      else:
        full_pages = n_elems_static // PAGE_ELEMS
        rem_elems = n_elems_static - full_pages * PAGE_ELEMS
        _process_full_pages(jnp.int32(full_pages))
        if rem_elems > 0:
          _read_hbm_rows(jnp.int32(full_pages * PAGE_ROWS), PAGE_ROWS)
          tail_acc = _classify_and_accum_page(
              vmem_in_ref[pl.ds(0, PAGE_ROWS), :],
              jnp.int32(full_pages),
              jnp.int32(rem_elems),
              init_acc,
              False,
          )
          _flush_acc(tail_acc)
    else:
      valid_elems = info_smem_ref[0, 2]
      full_pages = jax.lax.shift_right_logical(valid_elems, jnp.int32(10))
      rem_elems = valid_elems & jnp.int32(1023)
      _process_full_pages(full_pages)

      def _handle_dyn_tail():
        _read_hbm_rows(full_pages * PAGE_ROWS, PAGE_ROWS)
        tail_acc = _classify_and_accum_page(
            vmem_in_ref[pl.ds(0, PAGE_ROWS), :],
            full_pages,
            rem_elems,
            init_acc,
            False,
        )
        _flush_acc(tail_acc)

      jax.lax.cond(rem_elems > jnp.int32(0), _handle_dyn_tail, lambda: None)

  vmem_piv = pltpu.with_memory_space_constraint(piv_2d, pltpu.VMEM)
  in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
  inputs: list[jax.Array] = [primary_hbm_2d]
  if has_secondary:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    inputs.append(secondary_hbm_2d)
  if use_vmem_tail:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
    inputs.append(pltpu.with_memory_space_constraint(tail_tile_2d, pltpu.VMEM))
  in_specs.extend([
      pl.BlockSpec(memory_space=pltpu.VMEM),
      pl.BlockSpec(memory_space=pltpu.SMEM),
      pl.BlockSpec(memory_space=pltpu.SMEM),
  ])
  inputs.extend([vmem_piv, slice_info_smem, bounds_smem])

  in_buf_rows = batch_rows if can_batch64 else PAGE_ROWS
  out_rows = num_buckets * PAGE_ROWS
  lo_vmem, hi_vmem = pl.pallas_call(
      _kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=[
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
          ],
          scratch_shapes=[
              pltpu.VMEM((in_buf_rows, PAGE_LANES), orig_dtype),
              pltpu.SemaphoreType.DMA,
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct((out_rows, PAGE_LANES), jnp.int32),
          jax.ShapeDtypeStruct((out_rows, PAGE_LANES), jnp.int32),
      ],
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=get_vmem_limit_bytes()
      ),
      name="hbm_count_pivots_le",
  )(*inputs)

  bin_lo, bin_hi = _reduce_31bit_limbs_to_u64(
      lo_vmem.reshape((num_buckets, PAGE_ELEMS)),
      hi_vmem.reshape((num_buckets, PAGE_ELEMS)),
  )

  def _prefix_step(carry, elem):
    c_lo, c_hi = _add_u64_pair(carry[0], carry[1], elem[0], elem[1])
    return (c_lo, c_hi), (c_lo, c_hi)

  _, (cum_lo, cum_hi) = jax.lax.scan(
      _prefix_step, (jnp.uint32(0), jnp.uint32(0)), (bin_lo, bin_hi)
  )
  return cum_lo, cum_hi


def _find_exact_quantile_pairs(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    bounds_smem: jax.Array,
    *,
    num_buckets: int,
    use_scaled_rank: bool,
    total_lo_u32: jax.Array,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
    return_cum_counts: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Finds exact `(p_keys, p_ranks)` quantiles in one fused `while_loop`."""
  # Fuses 4 phases into one `while_loop` so Mosaic compiles
  # `_count_pivots_le_pallas` once per call site:
  #   - Steps `0..31`: Unsigned-shifted 32-bit key binary search (`probe_r =
  #     PAD_I32`).
  #   - Steps `32..33`: Measure `count(key < p_key)` (`probe_r = -1`) and
  #     `count(key <= p_key)` (`probe_r = PAD_I32`); skip rank search unless any
  #     duplicate span exceeds `1,024` or adjacent pivot keys collide (saving 31
  #     HBM passes when small duplicate runs fit inside bucket slack).
  #   - Steps `34..34+rank_bits-1`: Arrival-rank binary search on tied keys.
  #   - Optional step `34+rank_bits`: Final cumulative counts when
  #     `return_cum_counts=True`.
  # Counts unsorted HBM arrival ranks while Pass 1 uses post-sort intra-tile
  # ranks, so boundary counts can shift by up to one `16K` straddling tile per
  # pivot (absorbed by caller headroom).
  num_pivs = num_buckets - 1
  if n_elems_static is not None and secondary_hbm_2d is None:
    targets_py = [
        ((b + 1) * n_elems_static) // num_buckets for b in range(num_pivs)
    ]
    tgt_lo = jnp.asarray([t & 0xFFFFFFFF for t in targets_py], dtype=jnp.uint32)
    tgt_hi = jnp.asarray([t >> 32 for t in targets_py], dtype=jnp.uint32)
    max_rank = (
        max(((n_elems_static + PAGE_ELEMS - 1) // PAGE_ELEMS) << 6, 1)
        if use_scaled_rank
        else max(n_elems_static, 1)
    )
    rank_bits = min(31, max(1, max_rank.bit_length()))
    max_rank_hi = min((1 << rank_bits) - 1, vmem_utils.PAD_I32)
  else:
    # Dynamic total count lives in `total_lo_u32` (`<= 1.2B < 2^31`, `hi == 0`).
    tot_i32 = total_lo_u32.astype(jnp.int32)
    b_idx = jnp.arange(1, num_buckets, dtype=jnp.int32)
    q_tot = tot_i32 // jnp.int32(num_buckets)
    r_tot = tot_i32 - q_tot * jnp.int32(num_buckets)
    tgt_lo = (b_idx * q_tot + (b_idx * r_tot) // jnp.int32(num_buckets)).astype(
        jnp.uint32
    )
    tgt_hi = jnp.zeros((num_pivs,), dtype=jnp.uint32)
    rank_bits = 31
    max_rank_hi = vmem_utils.PAD_I32

  max_ranks = jnp.full((num_pivs,), vmem_utils.PAD_I32, dtype=jnp.int32)
  neg_one_ranks = jnp.full((num_pivs,), -1, dtype=jnp.int32)
  rank_end_step = 34 + rank_bits
  final_step = rank_end_step + (1 if return_cum_counts else 0)

  def _cond(state):
    step, _, _, _, _, _, _, _, needs_rank, _ = state
    return (step < jnp.int32(34)) | (
        needs_rank & (step < jnp.int32(final_step))
    )

  def _body(state):
    (
        step,
        lo_u,
        hi_u,
        p_keys,
        r_lo,
        r_hi,
        lt_lo,
        lt_hi,
        needs_rank,
        last_cum_lo,
    ) = state
    in_key = step < jnp.int32(32)
    is_lt_check = step == jnp.int32(32)
    is_le_check = step == jnp.int32(33)
    in_rank = (step >= jnp.int32(34)) & (step < jnp.int32(rank_end_step))

    mid_u = lo_u + ((hi_u - lo_u) >> jnp.uint32(1))
    mid_k = (mid_u ^ jnp.uint32(0x80000000)).astype(jnp.int32)
    r_mid = r_lo + jax.lax.shift_right_logical(r_hi - r_lo, jnp.int32(1))

    probe_k = jnp.where(in_key, mid_k, p_keys)
    probe_r = jnp.where(
        in_key | is_le_check,
        max_ranks,
        jnp.where(
            is_lt_check,
            neg_one_ranks,
            jnp.where(in_rank, r_mid, r_lo),
        ),
    )
    cum_lo, cum_hi = _count_pivots_le_pallas(
        primary_hbm_2d,
        secondary_hbm_2d,
        slice_info_smem,
        probe_k,
        probe_r,
        bounds_smem,
        num_buckets=num_buckets,
        use_scaled_rank=use_scaled_rank,
        n_elems_static=n_elems_static,
        tail_tile_2d=tail_tile_2d,
        dma_tail_from_hbm=dma_tail_from_hbm,
    )
    c_lo, c_hi = cum_lo[:num_pivs], cum_hi[:num_pivs]
    ge_tgt = (c_hi > tgt_hi) | ((c_hi == tgt_hi) & (c_lo >= tgt_lo))

    next_lo_u = jnp.where(
        in_key, jnp.where(ge_tgt, lo_u, mid_u + jnp.uint32(1)), lo_u
    )
    next_hi_u = jnp.where(in_key, jnp.where(ge_tgt, mid_u, hi_u), hi_u)
    next_p_keys = jnp.where(
        step == jnp.int32(31),
        (next_lo_u ^ jnp.uint32(0x80000000)).astype(jnp.int32),
        p_keys,
    )
    next_lt_lo = jnp.where(is_lt_check, c_lo, lt_lo)
    next_lt_hi = jnp.where(is_lt_check, c_hi, lt_hi)

    span_lo, span_hi = _sub_u64_pair(c_lo, c_hi, lt_lo, lt_hi)
    has_dup_key = (
        jnp.any(p_keys[:-1] == p_keys[1:]) if num_pivs > 1 else jnp.bool_(False)
    )
    calc_needs_rank = (
        jnp.any((span_hi > jnp.uint32(0)) | (span_lo > jnp.uint32(1024)))
        | has_dup_key
    )
    next_needs_rank = jnp.where(is_le_check, calc_needs_rank, needs_rank)
    next_r_lo = jnp.where(
        in_rank, jnp.where(ge_tgt, r_lo, r_mid + jnp.int32(1)), r_lo
    )
    next_r_hi = jnp.where(in_rank, jnp.where(ge_tgt, r_mid, r_hi), r_hi)
    # Record `cum_lo` on `is_le_check` (final when `not needs_rank`) and on the
    # post-rank step `rank_end_step` (final when `needs_rank`).
    save_cum = is_le_check | (step == jnp.int32(rank_end_step))
    next_cum_lo = jnp.where(save_cum, cum_lo, last_cum_lo)
    return (
        step + jnp.int32(1),
        next_lo_u,
        next_hi_u,
        next_p_keys,
        next_r_lo,
        next_r_hi,
        next_lt_lo,
        next_lt_hi,
        next_needs_rank,
        next_cum_lo,
    )

  init_state = (
      jnp.int32(0),
      jnp.zeros((num_pivs,), dtype=jnp.uint32),
      jnp.full((num_pivs,), 0xFFFFFFFF, dtype=jnp.uint32),
      jnp.zeros((num_pivs,), dtype=jnp.int32),
      jnp.zeros((num_pivs,), dtype=jnp.int32),
      jnp.full((num_pivs,), max_rank_hi, dtype=jnp.int32),
      jnp.zeros((num_pivs,), dtype=jnp.uint32),
      jnp.zeros((num_pivs,), dtype=jnp.uint32),
      jnp.bool_(False),
      jnp.zeros((num_buckets,), dtype=jnp.uint32),
  )
  _, _, _, p_keys, r_lo, _, _, _, needs_rank, final_cum_lo = jax.lax.while_loop(
      _cond, _body, init_state
  )
  p_ranks = jnp.where(needs_rank, r_lo, max_ranks)
  return p_keys, p_ranks, final_cum_lo


def find_exact_flat_pivots(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_buckets: int,
    use_scaled_rank: bool,
    n_elems_static: int | None = None,
    tail_tile_2d: jax.Array | None = None,
    dma_tail_from_hbm: bool = False,
) -> jax.Array:
  """Finds exact `(16, 128)` flat pivots (`2 <= B <= 64`) with zero extra HBM.

  Streams the input HBM slice `34` to `65` times via
  `_find_exact_quantile_pairs` and packs exact `(key, rank)` boundaries.

  Args:
    primary_hbm_2d: Primary `(R, 128)` HBM input array.
    secondary_hbm_2d: Optional secondary HBM array for 2-level slack slices.
    slice_info_smem: `(1, 4)` SMEM descriptor `[src_id, start_row, n_elems, 0]`.
    num_buckets: Target bucket count `B` (`2 <= B <= 64`).
    use_scaled_rank: Whether to scale ranks for `> 2^31`-element 2-level inputs.
    n_elems_static: Optional compile-time element count for 1-level calls.
    tail_tile_2d: Optional padded `(128, 128)` tail tile.
    dma_tail_from_hbm: When True, reads the tail tile from `tail_tile_2d` HBM.

  Returns:
    Packed `(16, 128)` `int32` flat pivot table.
  """
  bounds_smem = jnp.zeros((2, 4), dtype=jnp.int32)
  total_lo = (
      jnp.uint32(n_elems_static & 0xFFFFFFFF)
      if n_elems_static is not None
      else slice_info_smem[0, 2].astype(jnp.uint32)
  )
  p_keys, p_ranks, _ = _find_exact_quantile_pairs(
      primary_hbm_2d,
      secondary_hbm_2d,
      slice_info_smem,
      bounds_smem,
      num_buckets=num_buckets,
      use_scaled_rank=use_scaled_rank,
      total_lo_u32=total_lo,
      n_elems_static=n_elems_static,
      tail_tile_2d=tail_tile_2d,
      dma_tail_from_hbm=dma_tail_from_hbm,
  )
  return pack_flat_pivots_to_vmem(p_keys, p_ranks)


def find_exact_cascaded_pivots(
    primary_hbm_2d: jax.Array,
    secondary_hbm_2d: jax.Array | None,
    slice_info_smem: jax.Array,
    *,
    num_coarse_groups: int,
) -> jax.Array:
  """Finds exact coarse + fine cascaded pivots with zero extra HBM.

  Solves `num_coarse_groups` (`2..64`) coarse boundaries (`34-66` HBM passes)
  followed by `32` fine boundaries per coarse group sequentially (`G * 34` to
  `G * 65` passes over the `< 2^31`-element super-bucket slice). Future work:
  repair only overflowing coarse groups and batch 2 groups per 64-bucket pass.

  Args:
    primary_hbm_2d: Primary `(R, 128)` HBM input array.
    secondary_hbm_2d: Optional secondary HBM array for 2-level slack slices.
    slice_info_smem: `(1, 4)` SMEM descriptor `[src_id, start_row, n_elems, 0]`.
    num_coarse_groups: Number of coarse groups `G` (`2 <= G <= 64`).

  Returns:
    Packed cascaded `(key, rank)` pivot table for `hbm_partition`.
  """
  if num_coarse_groups < 2 or num_coarse_groups > 64:
    raise ValueError(
        "find_exact_cascaded_pivots requires 2 <= num_coarse_groups <= 64, got"
        f" {num_coarse_groups}."
    )
  unbounded = jnp.zeros((2, 4), dtype=jnp.int32)
  valid_elems = slice_info_smem[0, 2].astype(jnp.uint32)
  coarse_k, coarse_r, cum_lo = _find_exact_quantile_pairs(
      primary_hbm_2d,
      secondary_hbm_2d,
      slice_info_smem,
      unbounded,
      num_buckets=num_coarse_groups,
      use_scaled_rank=False,
      total_lo_u32=valid_elems,
      return_cum_counts=True,
  )
  prev_cum = jnp.concatenate([jnp.zeros((1,), dtype=jnp.uint32), cum_lo[:-1]])
  group_counts = cum_lo - prev_cum

  pad1 = jnp.full((1,), vmem_utils.PAD_I32, dtype=jnp.int32)
  c_k_all = jnp.concatenate([coarse_k, pad1], axis=0)
  c_r_all = jnp.concatenate([coarse_r, pad1], axis=0)

  def _solve_group_fine(g_idx, carry):
    fk_table, fr_table = carry
    has_lo = (g_idx > jnp.int32(0)).astype(jnp.int32)
    has_hi = (g_idx < jnp.int32(num_coarse_groups - 1)).astype(jnp.int32)
    prev_g = jnp.maximum(g_idx - jnp.int32(1), jnp.int32(0))
    lo_k, lo_r = c_k_all[prev_g], c_r_all[prev_g]
    hi_k, hi_r = c_k_all[g_idx], c_r_all[g_idx]
    bounds = jnp.array(
        [
            [has_lo, lo_k, lo_r, jnp.int32(0)],
            [has_hi, hi_k, hi_r, jnp.int32(0)],
        ],
        dtype=jnp.int32,
    )
    fk_g, fr_g, _ = _find_exact_quantile_pairs(
        primary_hbm_2d,
        secondary_hbm_2d,
        slice_info_smem,
        bounds,
        num_buckets=FINE_BUCKETS_PER_GROUP,
        use_scaled_rank=False,
        total_lo_u32=group_counts[g_idx],
    )
    # Clamp fine pivots lexicographically into `[lo, hi]` so unpacked cascaded
    # pivots stay monotonic even on small duplicate spans or empty groups.
    below_lo = (has_lo != jnp.int32(0)) & (
        (fk_g < lo_k) | ((fk_g == lo_k) & (fr_g < lo_r))
    )
    fk_g = jnp.where(below_lo, lo_k, fk_g)
    fr_g = jnp.where(below_lo, lo_r, fr_g)
    above_hi = (has_hi != jnp.int32(0)) & (
        (fk_g > hi_k) | ((fk_g == hi_k) & (fr_g > hi_r))
    )
    fk_g = jnp.where(above_hi, hi_k, fk_g)
    fr_g = jnp.where(above_hi, hi_r, fr_g)

    row_k = jnp.concatenate([fk_g, hi_k.reshape((1,))], axis=0)
    row_r = jnp.concatenate([fr_g, hi_r.reshape((1,))], axis=0)
    return fk_table.at[g_idx].set(row_k), fr_table.at[g_idx].set(row_r)

  init_table = jnp.full(
      (num_coarse_groups, FINE_BUCKETS_PER_GROUP),
      vmem_utils.PAD_I32,
      dtype=jnp.int32,
  )
  fk_2d, fr_2d = jax.lax.fori_loop(
      0, num_coarse_groups, _solve_group_fine, (init_table, init_table)
  )
  num_fine_pivs = num_coarse_groups * FINE_BUCKETS_PER_GROUP - 1
  return pack_cascaded_pivots_to_vmem(
      fk_2d.reshape(-1)[:num_fine_pivs],
      fr_2d.reshape(-1)[:num_fine_pivs],
      num_coarse_groups,
  )
