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
"""Three-pass (11/11/10-bit) LSD radix sort for TPU VREGs and VMEM.

Reference implementation only; not used by `sort()`.

Idea in plain terms:
  LSD radix sort converts 32-bit values into unsigned order-preserving bits and
  stably buckets them 3 times from lowest bits to highest (`11`, `11`, and `10`
  bits = `2,048` or `1,024` buckets per pass). Since TPU vector registers lack
  random scalar atomic scatter-adds:
    - For `N <= 1,024` (one VREG), each pass runs MXU `bfloat16` all-pairs digit
      comparison (`O(N^2)` per pass) on packed `(digit, arrival_index)`.
    - For `1,024 < N <= 8,192` (multi-block), we factor each digit into `(hi,
      lo)` (`lo` in `0..127` matching the 128-lane vector width), accumulate a
      2D histogram on the MXU, run an exact `int32` prefix sum (splitting counts
      into 7-bit halves so `bfloat16` never rounds), and scatter in 4-block
      (`32`-row) MXU chunks. Hard-capped at `8,192` (`64` rows) by the 13-bit
      intra-bucket rank field.

  Stability:
    When `is_stable=True` on `float32`, keys are sign-magnitude flipped without
    overwriting NaNs and `-0.0`/NaNs are canonicalized only transiently during
    digit extraction, so subnormals and custom NaNs survive natively; fallback
    to `exact_fallback_sort` triggers only when a valid element collides with
    `PAD_I32` (`0x7FFFFFFF`) on a tail-padded array.
"""

from collections.abc import Sequence
import functools

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import vmem_utils

DEFAULT_PASS_BITS = (11, 11, 10)


def _to_raw_u32_in_i32(
    x: jax.Array, orig_dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Sign-magnitude flips `float32` without overwriting NaN payloads."""
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.float32:
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    mask = jax.lax.shift_right_arithmetic(bits, jnp.int32(31)) | jnp.int32(
        -0x80000000
    )
    return bits ^ mask
  return vmem_utils.to_sortable_u32_in_i32(x, j_dtype)


def _validate_pass_bits(
    pass_bits: Sequence[int], max_bits: int, fn_name: str
) -> None:
  """Validates per-pass digit widths and ensures total width covers 32 bits."""
  if not pass_bits or any(b <= 0 or b > max_bits for b in pass_bits):
    raise ValueError(
        f"{fn_name} requires 1 <= bits <= {max_bits} per pass, got {pass_bits}."
    )
  if sum(pass_bits) != 32:
    raise ValueError(
        f"{fn_name} requires sum(pass_bits) == 32, got {pass_bits}"
        f" (sum={sum(pass_bits)})."
    )


def _extract_radix_digit(
    key: jax.Array,
    shift: int | jax.Array,
    bits: int,
    *,
    canonicalize_neg_zero: bool,
    preserve_pad_sentinel: bool = False,
) -> jax.Array:
  """Extracts the `bits`-bit unsigned digit starting at `shift`."""
  if canonicalize_neg_zero:
    # In raw unsigned-sortable encoding:
    #   -0.0 is 0x7FFFFFFF -> map to +0.0 (-0x80000000)
    #   negative NaNs are [0, 0x007FFFFF) and positive NaNs are (-0x00800000, 0)
    #   -> map real NaNs to canonical 0xFFC00000 (-0x00400000) for digit reads
    #   so exact NaN sign & payload bits stay intact in arrival order, while
    #   tail padding (-1 == 0xFFFFFFFF) stays strictly larger than every NaN
    #   when `preserve_pad_sentinel=True`.
    key = jnp.where(key == jnp.int32(0x7FFFFFFF), jnp.int32(-0x80000000), key)
    is_neg_nan = (key >= jnp.int32(0)) & (key < jnp.int32(0x007FFFFF))
    is_pos_nan = (key > jnp.int32(-0x00800000)) & (
        key < jnp.int32(-1 if preserve_pad_sentinel else 0)
    )
    key = jnp.where(is_neg_nan | is_pos_nan, jnp.int32(-0x00400000), key)
  return jax.lax.shift_right_logical(key, jnp.int32(shift)) & jnp.int32(
      (1 << bits) - 1
  )


def _radix_pass_rows_8x128(
    key: jax.Array,
    shift: int | jax.Array,
    bits: int,
    *,
    active_rows: int = 8,
    canonicalize_neg_zero: bool = False,
    replicate_row0: bool = False,
    preserve_pad_sentinel: bool = False,
) -> jax.Array:
  """Stably sorts `active_rows` independent 128-element rows by one digit.

  Packs `(digit << 7) | col_idx` so ties break by arrival column, then uses two
  MXU `bfloat16` matmuls (`float32` accumulator) per row: the first sums strict
  predecessors (`cmp_bf16`) to get exact destination ranks `0..127`, and the
  second inverts `rank -> src_col` for a single `take_along_axis` gather.

  Args:
    key: `(8, 128)` unsigned-sortable `int32` key block.
    shift: Starting bit offset of the current radix pass.
    bits: Width of the radix digit in bits (`1..24`; signed `int32` `<` on
      `(digit << 7) | col` requires bit 31 = `0`).
    active_rows: Number of leading rows (`1..8`) to sort.
    canonicalize_neg_zero: If True, transiently maps `-0.0` to `+0.0` and all
      real NaNs to canonical `0xFFC00000` during digit reads (preserving exact
      sign/payload bits in arrival order).
    replicate_row0: If True, broadcasts row 0's sorted order across all 8 rows.
    preserve_pad_sentinel: If True, keeps `0xFFFFFFFF` (the unsigned-encoded
      `PAD_I32 = 0x7FFFFFFF`) strictly above canonicalized NaNs.

  Returns:
    `(8, 128)` key block stably sorted within each active row by the digit.
  """
  eff_rows = 1 if replicate_row0 else min(active_rows, 8)
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  ones_bf16 = jnp.ones((8, 128), dtype=jnp.bfloat16)
  cols_bf16 = cols.astype(jnp.bfloat16)

  digit = _extract_radix_digit(
      key,
      shift,
      bits,
      canonicalize_neg_zero=canonicalize_neg_zero,
      preserve_pad_sentinel=preserve_pad_sentinel,
  )
  packed = (digit << 7) | cols

  src_idx = cols
  for r in range(eff_rows):
    p_row = jnp.tile(vmem_utils.bcast_row_8x128(packed, r), (16, 1))
    cmp_bf16 = (jnp.transpose(p_row, (1, 0)) < p_row).astype(jnp.bfloat16)
    rank_r = jnp.dot(
        ones_bf16, cmp_bf16, preferred_element_type=jnp.float32
    ).astype(jnp.int32)
    match_bf16 = (iota_col == jnp.tile(rank_r, (16, 1))).astype(jnp.bfloat16)
    src_col_r = jax.lax.dot_general(
        cols_bf16,
        match_bf16,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    if replicate_row0 or (r == 0 and eff_rows == 8):
      src_idx = src_col_r
    else:
      src_idx = jnp.where(rows == r, src_col_r, src_idx)

  return jnp.take_along_axis(key, src_idx, axis=1, mode="promise_in_bounds")


def _radix_pass_single_block_1024(
    key: jax.Array,
    shift: int | jax.Array,
    bits: int,
    *,
    active_rows: int,
    canonicalize_neg_zero: bool,
    preserve_pad_sentinel: bool = False,
) -> jax.Array:
  """Runs one global `bits`-bit radix pass across up to `1,024` elements.

  Packs `(digit << 10) | linear_idx` (`0 <= linear_idx < 1024`) to form a strict
  total order across the `(8, 128)` block, sums pairwise `<` indicators across
  all active rows on the MXU, and scatters each source row into its `(dst_r,
  dst_c)` positions using 1-based column indices (`cols_plus1_bf16`) so `0`
  marks slots not written by row `r`.

  Args:
    key: `(8, 128)` unsigned-sortable `int32` key block.
    shift: Starting bit offset of the current radix pass.
    bits: Width of the radix digit in bits (`1..21`; signed `int32` `<` on
      `(digit << 10) | g_idx` requires bit 31 = `0`).
    active_rows: Number of valid 128-element rows (`1..8`).
    canonicalize_neg_zero: If True, transiently maps `-0.0` to `+0.0` and all
      real NaNs to canonical `0xFFC00000` during digit reads.
    preserve_pad_sentinel: If True, keeps `0xFFFFFFFF` (the unsigned-encoded
      `PAD_I32 = 0x7FFFFFFF`) strictly above canonicalized NaNs.

  Returns:
    `(8, 128)` key block globally sorted across `active_rows * 128` elements.
  """
  eff_rows = min(active_rows, 8)
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  g_idx = (rows << 7) | cols
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  ones_bf16 = jnp.ones((8, 128), dtype=jnp.bfloat16)
  cols_plus1_bf16 = (cols + 1).astype(jnp.bfloat16)

  digit = _extract_radix_digit(
      key,
      shift,
      bits,
      canonicalize_neg_zero=canonicalize_neg_zero,
      preserve_pad_sentinel=preserve_pad_sentinel,
  )
  packed = (digit << 10) | g_idx
  k_bcast_rows = [vmem_utils.bcast_row_8x128(key, r) for r in range(eff_rows)]
  p_rows = [
      jnp.tile(vmem_utils.bcast_row_8x128(packed, r), (16, 1))
      for r in range(eff_rows)
  ]

  out = key
  for r in range(eff_rows):
    p_col_r = jnp.transpose(p_rows[r], (1, 0))
    cmp_sum_bf16 = sum(
        (p_rows[s] < p_col_r).astype(jnp.bfloat16) for s in range(eff_rows)
    )
    rank_r = jax.lax.dot_general(
        ones_bf16,
        cmp_sum_bf16,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    dst_r, dst_c = rank_r >> 7, rank_r & 127
    lhs = jnp.where(dst_r == rows, cols_plus1_bf16, jnp.bfloat16(0.0))
    rhs = (jnp.tile(dst_c, (16, 1)) == iota_col).astype(jnp.bfloat16)
    sc_plus1 = jax.lax.dot_general(
        lhs, rhs, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.int32)
    gathered = jnp.take_along_axis(
        k_bcast_rows[r],
        jnp.maximum(sc_plus1 - 1, 0),
        axis=1,
        mode="promise_in_bounds",
    )
    out = (
        gathered
        if (r == 0 and eff_rows == 8)
        else jnp.where(sc_plus1 > 0, gathered, out)
    )
  return out


def _lookup_2d_bucket_table(
    table_blocks: Sequence[jax.Array],
    hi_r: jax.Array,
    lo_r: jax.Array,
) -> jax.Array:
  """Looks up `table[hi_r, lo_r]` across 1 or 2 `(8, 128)` bucket VREGs."""
  hi_sub = hi_r & jnp.int32(7)
  by_lo_0 = jnp.take_along_axis(
      table_blocks[0], lo_r, axis=1, mode="promise_in_bounds"
  )
  val_0 = jnp.take_along_axis(by_lo_0, hi_sub, axis=0, mode="promise_in_bounds")
  if len(table_blocks) == 1:
    return val_0
  by_lo_1 = jnp.take_along_axis(
      table_blocks[1], lo_r, axis=1, mode="promise_in_bounds"
  )
  val_1 = jnp.take_along_axis(by_lo_1, hi_sub, axis=0, mode="promise_in_bounds")
  return jnp.where(hi_r < 8, val_0, val_1)


def build_2d_radix_histogram(
    blocks: Sequence[jax.Array],
    shift: int | jax.Array,
    bits: int,
    *,
    active_rows: int,
    canonicalize_neg_zero: bool = False,
    preserve_pad_sentinel: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Counts occurrences per `(hi, lo)` bucket and records intra-bucket ranks.

  Args:
    blocks: Sequence of `(8, 128)` `int32` key blocks.
    shift: Bit offset of the current radix digit.
    bits: Digit width in bits (`1..11`; `<= 2` `(8, 128)` histogram VREGs).
    active_rows: Number of valid 128-element rows across `blocks` (must be
      `<= 64`, i.e., `<= 8,192` elements, so intra-bucket ranks fit in 13 bits).
    canonicalize_neg_zero: If True, transiently maps `-0.0` to `+0.0` and all
      real NaNs to canonical `0xFFC00000` during digit reads.
    preserve_pad_sentinel: If True, keeps `0xFFFFFFFF` (the unsigned-encoded
      `PAD_I32 = 0x7FFFFFFF`) strictly above canonicalized NaNs.

  Returns:
    A tuple `(bucket_counts, packed_ranks)` where `bucket_counts` holds 1
    (`bits <= 10`) or 2 (`bits == 11`) `(8, 128)` histogram VREGs indexed by
    `[hi, lo]`, and `packed_ranks` stores `(digit << 13) | rank_within_bucket`
    per input block.
  """
  if bits <= 0 or bits > 11:
    raise ValueError(
        f"build_2d_radix_histogram requires 1 <= bits <= 11, got {bits}."
    )
  eff_rows = min(active_rows, 8 * len(blocks))
  num_active_blocks = (eff_rows + 7) // 8
  num_hi_blocks = 1 << max(bits - 10, 0)

  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  iota_row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  strict_upper = iota_col < iota_row
  ones_bf16 = jnp.ones((8, 128), dtype=jnp.bfloat16)

  running_hist = [
      jnp.zeros((8, 128), dtype=jnp.int32) for _ in range(num_hi_blocks)
  ]
  packed_ranks = [
      jnp.zeros((8, 128), dtype=jnp.int32) for _ in range(num_active_blocks)
  ]

  # Split each digit into `hi = digit >> 7` (`0..7` or `0..15`, sublanes) and
  # `lo = digit & 127` (`0..127`, SIMD lanes). For each 128-element input row:
  #   1. Look up `prior_count` from earlier rows in `running_hist[hi, lo]`.
  #   2. Count `intra_row_rank` (same digit at an earlier lane in the same row).
  #   3. Add this row's outer-product indicator `lhs @ rhs_lo` into
  #      `running_hist` on the MXU in a single matmul.
  for b in range(num_active_blocks):
    digit_b = _extract_radix_digit(
        blocks[b],
        shift,
        bits,
        canonicalize_neg_zero=canonicalize_neg_zero,
        preserve_pad_sentinel=preserve_pad_sentinel,
    )
    for sub in range(min(eff_rows - b * 8, 8)):
      d_r = vmem_utils.bcast_row_8x128(digit_b, sub)
      hi_r = jax.lax.shift_right_logical(d_r, jnp.int32(7))
      lo_r = d_r & jnp.int32(127)
      prior_count = _lookup_2d_bucket_table(running_hist, hi_r, lo_r)

      d_row = jnp.tile(d_r, (16, 1))
      d_col = jnp.transpose(d_row, (1, 0))
      same_earlier = ((d_col == d_row) & strict_upper).astype(jnp.bfloat16)
      intra_row_rank = jnp.dot(
          ones_bf16, same_earlier, preferred_element_type=jnp.float32
      ).astype(jnp.int32)

      packed_row = (d_r << 13) | (prior_count + intra_row_rank)
      packed_ranks[b] = (
          packed_row
          if sub == 0
          else jnp.where(rows == sub, packed_row, packed_ranks[b])
      )

      rhs_lo = ((d_col & jnp.int32(127)) == iota_row).astype(jnp.bfloat16)
      lhs_0 = (hi_r == rows).astype(jnp.bfloat16)
      if num_hi_blocks == 1:
        delta = jnp.dot(
            lhs_0, rhs_lo, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        running_hist[0] = running_hist[0] + delta
      else:
        lhs_1 = (hi_r == (rows + 8)).astype(jnp.bfloat16)
        delta_16 = jnp.dot(
            jnp.concatenate([lhs_0, lhs_1], axis=0),
            rhs_lo,
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        running_hist[0] = running_hist[0] + delta_16[:8, :]
        running_hist[1] = running_hist[1] + delta_16[8:, :]

  return running_hist, packed_ranks


def exclusive_prefix_sum_2d_histogram(
    bucket_counts: Sequence[jax.Array],
) -> list[jax.Array]:
  """Computes exact `int32` exclusive prefix sums across `(8, 128)` histograms.

  Splits counts into 7-bit low (`& 127`) and high (`>> 7`) parts before the MXU
  upper-triangular matmul so `bfloat16`'s 8-bit significand (7-bit mantissa,
  exact on integers `0..256`) never rounds. Exact for bucket counts `<= 32,895`
  (`(256 << 7) + 127`; always holds for `N <= 8,192`).

  Args:
    bucket_counts: Sequence of 1 or 2 `(8, 128)` `int32` bucket count VREGs.

  Returns:
    List of `(8, 128)` `int32` VREGs holding exclusive bucket start offsets.
  """
  num_hi_blocks = len(bucket_counts)
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  full_127 = jnp.full((8, 128), 127, dtype=jnp.int32)
  w_triu_bf16 = vmem_utils.upper_triangular_128x128_bf16()

  parts_bf16 = jnp.concatenate(
      [(h & jnp.int32(127)).astype(jnp.bfloat16) for h in bucket_counts]
      + [
          jax.lax.shift_right_logical(h, jnp.int32(7)).astype(jnp.bfloat16)
          for h in bucket_counts
      ],
      axis=0,
  )
  inc_parts = jnp.dot(
      parts_bf16, w_triu_bf16, preferred_element_type=jnp.float32
  ).astype(jnp.int32)

  exc_offsets = []
  carry = jnp.zeros((8, 128), dtype=jnp.int32)
  for hb, cnt in enumerate(bucket_counts):
    inc_lo = inc_parts[hb * 8 : (hb + 1) * 8, :]
    inc_hi = inc_parts[
        (num_hi_blocks + hb) * 8 : (num_hi_blocks + hb + 1) * 8, :
    ]
    # `inc` is the inclusive prefix sum along each 128-lane row; `row_tot` takes
    # column 127 (total per row), and the 3-step Hillis-Steele scan (`1, 2, 4`)
    # accumulates totals from preceding sublanes.
    inc = inc_lo + (inc_hi << 7)
    row_tot = jnp.take_along_axis(
        inc, full_127, axis=1, mode="promise_in_bounds"
    )
    row_cum = row_tot
    for step in (1, 2, 4):
      prev_r = jnp.take_along_axis(
          row_cum, jnp.maximum(rows - step, 0), axis=0, mode="promise_in_bounds"
      )
      row_cum = row_cum + jnp.where(rows >= step, prev_r, 0)
    exc_offsets.append((inc - cnt) + (row_cum - row_tot) + carry)
    if hb + 1 < num_hi_blocks:
      carry = carry + vmem_utils.bcast_row_8x128(row_cum, 7)
  return exc_offsets


def scatter_blocks_by_radix_bucket(
    blocks: Sequence[jax.Array],
    packed_ranks: Sequence[jax.Array],
    bucket_offsets: Sequence[jax.Array],
    *,
    active_rows: int,
) -> list[jax.Array]:
  """Scatters active rows into destination `(8, 128)` blocks in 4-block chunks.

  Combines each element's exclusive bucket start offset with its intra-bucket
  rank to obtain `global_rank = dst_r * 128 + dst_c`, then uses MXU indicator
  matmuls (`32 x 128` by `128 x 128`) with 1-based source columns (`1..128`) to
  route elements into 4 destination blocks (`32` rows) per MXU call.

  Args:
    blocks: Input `(8, 128)` key blocks.
    packed_ranks: `(digit << 13) | intra_bucket_rank` per active input block.
    bucket_offsets: Exclusive bucket start offsets from
      `exclusive_prefix_sum_2d_histogram`.
    active_rows: Number of valid 128-element rows across `blocks` (`<= 64`,
      matching the 13-bit `intra_bucket_rank` field).

  Returns:
    List of `(8, 128)` blocks stably permuted by the current radix pass.
  """
  eff_rows = min(active_rows, 8 * len(blocks))
  num_active_blocks = (eff_rows + 7) // 8
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  cols_plus1_bf16 = (cols + 1).astype(jnp.bfloat16)

  out_blocks = list(blocks)
  chunk_blocks = 4

  for b in range(num_active_blocks):
    for sub in range(min(eff_rows - b * 8, 8)):
      k_r = vmem_utils.bcast_row_8x128(blocks[b], sub)
      packed_r = vmem_utils.bcast_row_8x128(packed_ranks[b], sub)
      d_r = jax.lax.shift_right_logical(packed_r, jnp.int32(13))
      intra_rank = packed_r & jnp.int32(0x1FFF)
      hi_r = jax.lax.shift_right_logical(d_r, jnp.int32(7))
      lo_r = d_r & jnp.int32(127)

      global_rank = (
          _lookup_2d_bucket_table(bucket_offsets, hi_r, lo_r) + intra_rank
      )
      dst_r = jax.lax.shift_right_logical(global_rank, jnp.int32(7))
      dst_c = global_rank & jnp.int32(127)
      rhs = (jnp.tile(dst_c, (16, 1)) == iota_col).astype(jnp.bfloat16)

      for c_start in range(0, num_active_blocks, chunk_blocks):
        c_len = min(chunk_blocks, num_active_blocks - c_start)
        rows_chunk = jax.lax.broadcasted_iota(
            jnp.int32, (8 * c_len, 128), 0
        ) + (c_start * 8)
        lhs_chunk = jnp.where(
            jnp.tile(dst_r, (c_len, 1)) == rows_chunk,
            jnp.tile(cols_plus1_bf16, (c_len, 1)),
            jnp.bfloat16(0.0),
        )
        sc_chunk = jax.lax.dot_general(
            lhs_chunk,
            rhs,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        for m_off in range(c_len):
          m = c_start + m_off
          sc_m = sc_chunk[m_off * 8 : (m_off + 1) * 8, :]
          gathered = jnp.take_along_axis(
              k_r, jnp.maximum(sc_m - 1, 0), axis=1, mode="promise_in_bounds"
          )
          out_blocks[m] = jnp.where(sc_m > 0, gathered, out_blocks[m])

  return out_blocks


def _encode_for_radix(
    x: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    canon_neg_zero: bool,
    preserve_pad_sentinel: bool,
) -> jax.Array:
  """Encodes `x` as unsigned-sortable `int32` keys for LSD radix passes."""
  if canon_neg_zero:
    return _to_raw_u32_in_i32(x, orig_dtype)
  is_pad = None if preserve_pad_sentinel else False
  return vmem_utils.to_sortable_u32_in_i32(x, orig_dtype, is_pad=is_pad)


def radix_sort_single_row_128(
    x_8x128: jax.Array,
    is_stable: bool = False,
    pass_bits: Sequence[int] = DEFAULT_PASS_BITS,
    *,
    preserve_pad_sentinel: bool = False,
) -> jax.Array:
  """Sorts 128 elements in row 0 of `x_8x128` via LSD radix sort.

  Args:
    x_8x128: Input `(8, 128)` VREG (`float32` or `int32`).
    is_stable: Whether equal keys preserve input order (`-0.0`/`NaN` handling).
    pass_bits: Bit widths per LSD pass summing to `32` (`<= 24` bits each).
    preserve_pad_sentinel: Keeps `PAD_I32` tail sentinels at the top.

  Returns:
    `(8, 128)` VREG with row 0's sorted elements replicated across all 8 rows.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_8x128.dtype)
  _validate_pass_bits(
      pass_bits, max_bits=24, fn_name="radix_sort_single_row_128"
  )
  canon_neg_zero = is_stable and (orig_dtype == jnp.float32)
  encoded = _encode_for_radix(
      x_8x128,
      orig_dtype,
      canon_neg_zero=canon_neg_zero,
      preserve_pad_sentinel=preserve_pad_sentinel,
  )
  key = vmem_utils.bcast_row_8x128(encoded, 0)
  shift = 0
  for bits in pass_bits:
    key = _radix_pass_rows_8x128(
        key,
        shift,
        bits,
        active_rows=1,
        canonicalize_neg_zero=canon_neg_zero,
        replicate_row0=True,
        preserve_pad_sentinel=preserve_pad_sentinel,
    )
    shift += bits
  return vmem_utils.from_sortable_u32_in_i32(key, orig_dtype)


def radix_sort_8x128(
    x_8x128: jax.Array,
    global_1024: bool = True,
    is_stable: bool = False,
    active_rows: int = 8,
    pass_bits: Sequence[int] = DEFAULT_PASS_BITS,
    *,
    preserve_pad_sentinel: bool = False,
) -> jax.Array:
  """Sorts one `(8, 128)` VREG globally or row-wise via LSD radix sort.

  Args:
    x_8x128: Input `(8, 128)` VREG (`float32` or `int32`).
    global_1024: When True, sorts across rows; when False, sorts each row.
    is_stable: Whether equal keys preserve input order (`-0.0`/`NaN` handling).
    active_rows: Leading rows (`<= 8`) to sort; trailing rows stay unchanged.
    pass_bits: Bit widths per LSD pass summing to `32`.
    preserve_pad_sentinel: Keeps `PAD_I32` tail sentinels at the top.

  Returns:
    Sorted `(8, 128)` VREG matching `x_8x128.dtype`.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x_8x128.dtype)
  _validate_pass_bits(
      pass_bits,
      max_bits=21 if global_1024 else 24,
      fn_name="radix_sort_8x128",
  )
  if active_rows <= 0:
    return x_8x128
  if global_1024 and active_rows == 1:
    sorted_r0 = radix_sort_single_row_128(
        x_8x128,
        is_stable=is_stable,
        pass_bits=pass_bits,
        preserve_pad_sentinel=preserve_pad_sentinel,
    )
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    return jnp.where(rows == 0, sorted_r0, x_8x128)

  canon_neg_zero = is_stable and (orig_dtype == jnp.float32)
  key = _encode_for_radix(
      x_8x128,
      orig_dtype,
      canon_neg_zero=canon_neg_zero,
      preserve_pad_sentinel=preserve_pad_sentinel,
  )
  shift = 0
  for bits in pass_bits:
    if not global_1024:
      key = _radix_pass_rows_8x128(
          key,
          shift,
          bits,
          active_rows=min(active_rows, 8),
          canonicalize_neg_zero=canon_neg_zero,
          preserve_pad_sentinel=preserve_pad_sentinel,
      )
    else:
      key = _radix_pass_single_block_1024(
          key,
          shift,
          bits,
          active_rows=active_rows,
          canonicalize_neg_zero=canon_neg_zero,
          preserve_pad_sentinel=preserve_pad_sentinel,
      )
    shift += bits
  decoded = vmem_utils.from_sortable_u32_in_i32(key, orig_dtype)
  if active_rows < 8:
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    return jnp.where(rows < jnp.int32(active_rows), decoded, x_8x128)
  return decoded


def radix_sort_multi_block(
    blocks: Sequence[jax.Array],
    active_rows: int,
    is_stable: bool = False,
    pass_bits: Sequence[int] = DEFAULT_PASS_BITS,
    *,
    preserve_pad_sentinel: bool = False,
) -> list[jax.Array]:
  """Sorts multiple `(8, 128)` blocks (`N <= 8K`) via LSD radix sort.

  Args:
    blocks: Non-empty sequence of `(8, 128)` VREGs (`float32` or `int32`).
    active_rows: Leading rows (`0..64`) to sort globally; rest stay unchanged.
    is_stable: Whether equal keys preserve input order (`-0.0`/`NaN` handling).
    pass_bits: Bit widths per LSD pass summing to `32` (`<= 11` bits each).
    preserve_pad_sentinel: Keeps `PAD_I32` tail sentinels at the top.

  Returns:
    List of `(8, 128)` VREGs with the leading `active_rows` sorted globally.
  """
  if not blocks:
    raise ValueError("radix_sort_multi_block requires at least one block.")
  if active_rows < 0 or active_rows > 64:
    raise ValueError(
        "radix_sort_multi_block supports 0 <= active_rows <= 64 (8,192"
        f" elements), got {active_rows}."
    )
  _validate_pass_bits(pass_bits, max_bits=11, fn_name="radix_sort_multi_block")
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(blocks[0].dtype)
  eff_rows = min(active_rows, 8 * len(blocks))
  if eff_rows == 0:
    return list(blocks)
  num_active_blocks = (eff_rows + 7) // 8
  canon_neg_zero = is_stable and (orig_dtype == jnp.float32)
  key_blocks = [
      _encode_for_radix(
          b,
          orig_dtype,
          canon_neg_zero=canon_neg_zero,
          preserve_pad_sentinel=preserve_pad_sentinel,
      )
      for b in blocks[:num_active_blocks]
  ]
  shift = 0
  for bits in pass_bits:
    hist, packed_ranks = build_2d_radix_histogram(
        key_blocks,
        shift,
        bits,
        active_rows=eff_rows,
        canonicalize_neg_zero=canon_neg_zero,
        preserve_pad_sentinel=preserve_pad_sentinel,
    )
    offsets = exclusive_prefix_sum_2d_histogram(hist)
    key_blocks = scatter_blocks_by_radix_bucket(
        key_blocks, packed_ranks, offsets, active_rows=eff_rows
    )
    shift += bits
  out_blocks = [
      vmem_utils.from_sortable_u32_in_i32(kb, orig_dtype) for kb in key_blocks
  ]
  rem_rows = eff_rows % 8
  if rem_rows != 0:
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    last_idx = num_active_blocks - 1
    out_blocks[last_idx] = jnp.where(
        rows < jnp.int32(rem_rows), out_blocks[last_idx], blocks[last_idx]
    )
  out_blocks.extend(blocks[num_active_blocks:])
  return out_blocks


@functools.partial(jax.jit, static_argnames=("dimension", "is_stable"))
def pallas_radix_sort_vmem(
    x: jax.Array,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts 1D (`N <= 8K`) or `(8, 128)` `x` in VMEM via 3-pass radix sort."""
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.size > 8192:
    raise ValueError(
        f"pallas_radix_sort_vmem supports at most 8,192 elements, got {x.size}."
    )
  if x.size <= 1:
    if x.ndim != 1 or dimension not in (-1, 0):
      raise ValueError(f"Unsupported shape={x.shape} and axis={dimension}.")
    return x
  padded = vmem_utils.pad_to_vmem_2d(x, dimension)
  num_blocks = padded.x_2d.shape[0] // 8
  has_pad = (
      padded.valid_elems < vmem_utils.VREG_LANES
      if padded.is_single_row_128
      else padded.valid_elems < padded.x_2d.size
  )
  # Transient digit canonicalization preserves subnormals and custom NaNs
  # natively; only a valid user `0x7FFFFFFF` NaN colliding with `PAD_I32` tail
  # padding requires falling back to `exact_fallback_sort`.
  check_pad_nan = is_stable and (orig_dtype == jnp.float32) and has_pad

  def _kernel(in_ref, out_ref, *flag_args):
    arr = in_ref[...]
    if check_pad_nan:
      bits = jax.lax.bitcast_convert_type(arr, jnp.int32)
      valid_mask = vmem_utils.valid_mask_2d(padded)
      has_pad_nan = bits == jnp.int32(vmem_utils.PAD_I32)
      if valid_mask is not None:
        has_pad_nan = has_pad_nan & valid_mask
      flag_args[0][...] = vmem_utils.reduce_bool_mask_8x128_i32(has_pad_nan)
    if padded.is_single_row_128:
      out_ref[...] = radix_sort_single_row_128(
          arr, is_stable=is_stable, preserve_pad_sentinel=has_pad
      )
    elif num_blocks == 1:
      out_ref[...] = radix_sort_8x128(
          arr,
          global_1024=padded.is_global_sort,
          is_stable=is_stable,
          active_rows=padded.active_rows,
          preserve_pad_sentinel=has_pad,
      )
    else:
      blocks = [arr[b * 8 : (b + 1) * 8, :] for b in range(num_blocks)]
      sorted_blocks = radix_sort_multi_block(
          blocks,
          active_rows=padded.active_rows,
          is_stable=is_stable,
          preserve_pad_sentinel=has_pad,
      )
      out_ref[...] = jnp.concatenate(sorted_blocks, axis=0)

  if check_pad_nan:
    out_2d, flag_vmem = vmem_utils.run_vmem_pallas_kernel_with_flag(
        padded.x_2d, _kernel, name="pallas_radix_sort"
    )
    result = vmem_utils.unpad_from_vmem_2d(out_2d, padded)
    return vmem_utils.select_vmem_or_exact_fallback(
        flag_vmem, x, result, dimension=dimension
    )

  out_2d = vmem_utils.run_vmem_pallas_kernel(
      padded.x_2d, _kernel, name="pallas_radix_sort"
  )
  return vmem_utils.unpad_from_vmem_2d(out_2d, padded)
