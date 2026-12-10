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
"""Pure-VPU O(N^2) all-pairs comparison rank sort (`N <= 8K` leaf primitives).

Provides the Tier 0 (`N <= 1,024`) and packed 8-row batched (`n <= 128`) VPU
rank-sort primitives used by `transpose_planar_sort`, plus the standalone
`pallas_all_pairs_sort_vmem` reference kernel up to `8K`.

Idea in plain terms:
  To sort `N` items in parallel without data-dependent branching, count for each
  item `x[i]` how many items precede it (`x[j] < x[i]`, breaking ties by
  `j < i`). That count is `x[i]`'s exact destination index `rank[i]` in the
  sorted output, so placing each item at `out[rank[i]] = x[i]` finishes a stable
  sort in one pass. Key TPU implementation details:
    - Because VREGs lack arbitrary scatter, `out[rank[i]] = x[i]` is executed
      by inverting ranks (`src_col[dst] = src`) via a `(128, 128)` match + VPU
      tree sum—byte-packing 4 rows per `int32` to cut reduction work 4x—and
      finishing with an in-register gather (`take_along_axis`).
    - Multi-row sorting exploits `r < s` comparison antisymmetry to halve
      cross-row `(128, 128)` comparisons.
    - Permuting raw input bits (`val_blocks`) separately from signed-sortable
      keys preserves `float32` subnormals and NaN payloads with zero fallback.
"""

from collections.abc import MutableSequence, Sequence
import functools

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import vmem_utils


def _merge_and_unpack_byte_packed_halves(
    packed_lo: jax.Array,
    packed_hi: jax.Array | None,
) -> jax.Array:
  """Combines 4-row byte-packed `(8, 128)` halves and unpacks each row byte."""
  # Assumes both halves already completed stride-4 sublane reduction
  # (`x[s] == x[s ^ 4]`) and each byte sum stays `<= 255` (no cross-byte carry).
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  if packed_hi is None:
    packed_merged = jnp.where(rows < 4, packed_lo, jnp.int32(0))
  else:
    packed_merged = jnp.where(rows < 4, packed_lo, packed_hi)
  for bit in (2, 1):
    packed_merged = packed_merged + jnp.take_along_axis(
        packed_merged, rows ^ jnp.int32(bit), axis=0, mode="promise_in_bounds"
    )
  return jax.lax.shift_right_logical(
      packed_merged, (rows & jnp.int32(3)) << jnp.int32(3)
  ) & jnp.int32(0xFF)


def compute_128x128_rank_and_invert(
    key_row_8x128: jax.Array,
    *,
    descending: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Computes stable ranks (`0..127`) and inverse gather indices for a row.

  Args:
    key_row_8x128: `(8, 128)` VREG with the 128 keys replicated in all 8 rows.
    descending: If True, orders largest keys first while preserving arrival
      order (`i < j`) among equal keys.

  Returns:
    A tuple `(ranks_8x128, src_col_8x128)` where `ranks_8x128[:, src]` is the
    destination rank of column `src`, and `src_col_8x128[:, dst]` is the source
    column `src` that belongs at sorted position `dst`.
  """
  # Tile the 8-sublane VREG 16x vertically into a `(128, 128)` grid so entry
  # `(i, j)` compares `key[i]` (`k_col`) against `key[j]` (`k_row`).
  k_row = jnp.tile(key_row_8x128, (16, 1))
  k_col = jnp.transpose(k_row, (1, 0))
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  iota_row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)

  # Break ties by `iota_col < iota_row` (`i < j`) so equal keys preserve arrival
  # order and `ranks` is a strict bijection onto `0..127`.
  strict_cmp = (k_col > k_row) if descending else (k_col < k_row)
  precedes = strict_cmp | ((k_col == k_row) & (iota_col < iota_row))
  ranks = vmem_utils.vpu_column_sum_128x128(precedes.astype(jnp.int32))

  # Invert the bijection for `take_along_axis` gather: for each destination
  # slot `dst` (`iota_row`), exactly one source index `src` (`iota_col`) has
  # `ranks[src] == dst`, so summing matches yields `src_col[dst]`.
  rank_col = jnp.transpose(jnp.tile(ranks, (16, 1)), (1, 0))
  src_col = vmem_utils.vpu_column_sum_128x128(
      jnp.where(rank_col == iota_row, iota_col, jnp.int32(0))
  )
  return ranks, src_col


def all_pairs_sort_single_row_128(
    x_8x128: jax.Array,
    vals_8x128: jax.Array | None = None,
    *,
    descending: bool = False,
) -> jax.Array:
  """Sorts row 0 of `x_8x128`, permuting `vals_8x128` (defaulting to keys).

  Expects pre-encoded sortable keys in `x_8x128` when `float32` NaNs or `-0.0`
  may be present. Callers preserving rows `1..7` must mask `rows == 0`.

  Args:
    x_8x128: Key `(8, 128)` VREG (row 0 is sorted).
    vals_8x128: Optional payload `(8, 128)` VREG permuted by row 0's order.
    descending: When True, sorts row 0 in descending order.

  Returns:
    `(8, 128)` VREG with row 0's sorted values replicated across all 8 rows.
  """
  key_row0 = vmem_utils.bcast_row_8x128(x_8x128, 0)
  val_row0 = (
      key_row0
      if vals_8x128 is None
      else vmem_utils.bcast_row_8x128(vals_8x128, 0)
  )
  _, src_col = compute_128x128_rank_and_invert(key_row0, descending=descending)
  return jnp.take_along_axis(
      val_row0, src_col, axis=1, mode="promise_in_bounds"
  )


def _pack_4row_inverse_perm(
    row_ranks: Sequence[jax.Array],
    iota_col: jax.Array,
    iota_row: jax.Array,
    perm_rot4: jax.Array,
) -> jax.Array:
  """Packs up to 4 rows' gather indices (`0..127`) into the 4 bytes of `int32`.

  Each row's source column index fits in 7 bits (`0..127`), and at most one
  source column matches each destination slot `dst` per row. Shifting row
  `r_off`'s match into byte `r_off` (`<< (r_off * 8)`) lets one VPU tree sum
  reduce 4 independent rows simultaneously without cross-byte carry.

  Args:
    row_ranks: Sequence of `1..4` `(8, 128)` rank VREGs (`0..127`).
    iota_col: `(128, 128)` row-axis iota (`0..127`).
    iota_row: `(128, 128)` column-axis iota (`0..127`).
    perm_rot4: `(8, 128)` sublane permutation `rows ^ 4`.

  Returns:
    `(8, 128)` `int32` VREG reduced across sublanes `(s, s + 4)` with up to 4
    byte-packed source column indices.
  """
  packed_128: jax.Array | None = None
  for r_off, rank_r in enumerate(row_ranks):
    rank_col = jnp.transpose(jnp.tile(rank_r, (16, 1)), (1, 0))
    term = jnp.where(
        rank_col == iota_row, iota_col << (r_off * 8), jnp.int32(0)
    )
    packed_128 = term if packed_128 is None else (packed_128 | term)
  assert packed_128 is not None
  sum_8 = vmem_utils.vpu_sum_16_vregs(packed_128)
  return sum_8 + jnp.take_along_axis(
      sum_8, perm_rot4, axis=0, mode="promise_in_bounds"
  )


def all_pairs_sort_rows_8x128(
    x_8x128: jax.Array,
    *,
    active_rows: int = 8,
    vals_8x128: jax.Array | None = None,
) -> jax.Array:
  """Sorts `active_rows` (`0..8`) independent 128-element rows in `(8, 128)`.

  Args:
    x_8x128: `(8, 128)` `int32` key block.
    active_rows: Number of leading rows (`0..8`) to sort independently; trailing
      rows `>= active_rows` are left unchanged.
    vals_8x128: Optional `(8, 128)` payload block gathered by sorted key order
      (preserving raw bit patterns such as subnormals and NaN payloads).

  Returns:
    `(8, 128)` array with the first `active_rows` rows sorted ascending.
  """
  vals = x_8x128 if vals_8x128 is None else vals_8x128
  num_active_rows = min(max(active_rows, 0), 8)
  if num_active_rows == 0:
    return vals

  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
  perm_rot4 = rows ^ jnp.int32(4)
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  iota_row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  strict_upper = iota_col < iota_row

  ranks = []
  for r in range(num_active_rows):
    x_r = vmem_utils.bcast_row_8x128(x_8x128, r)
    k_row = jnp.tile(x_r, (16, 1))
    k_col = jnp.transpose(k_row, (1, 0))
    cmp_mat = ((k_col < k_row) | ((k_col == k_row) & strict_upper)).astype(
        jnp.int32
    )
    ranks.append(vmem_utils.vpu_column_sum_128x128(cmp_mat))

  # Reduce rows `0..3` into sublanes `0..3` (`packed_lo`) and rows `4..7` into
  # sublanes `4..7` (`packed_hi`), merge into one `(8, 128)` VREG, finish the
  # stride-2 and stride-1 butterfly steps together, and unpack byte `row % 4`.
  packed_lo = _pack_4row_inverse_perm(ranks[:4], iota_col, iota_row, perm_rot4)
  packed_hi = (
      _pack_4row_inverse_perm(ranks[4:], iota_col, iota_row, perm_rot4)
      if num_active_rows > 4
      else None
  )
  src_idx = _merge_and_unpack_byte_packed_halves(packed_lo, packed_hi)
  if num_active_rows < 8:
    src_idx = jnp.where(rows < num_active_rows, src_idx, cols)
  return jnp.take_along_axis(vals, src_idx, axis=1, mode="promise_in_bounds")


def _compute_symmetric_multi_row_ranks(
    bcast_rows: Sequence[jax.Array],
    *,
    descending: bool = False,
) -> list[jax.Array]:
  """Computes global stable ranks across `bcast_rows` via `r < s` symmetry.

  For distinct rows `r < s`, every element of row `r` arrived before every
  element of row `s`, so evaluating `cmp_sr[i, j] = (x[s, i] < x[r, j])` (or
  `>` when `descending`) adds `cmp_sr` to row `r`'s rank while contributing
  `128 - cmp_sr^T` to row `s`, halving cross-row `(128, 128)` comparisons.

  Args:
    bcast_rows: Sequence of `(8, 128)` VREGs, each holding one 128-element input
      row replicated across all 8 sublanes.
    descending: If True, orders largest keys first while keeping `r < s` and `i
      < j` arrival order on ties.

  Returns:
    List of `(8, 128)` VREGs containing global sorted ranks in
    `[0, 128 * len(bcast_rows))`.
  """
  num_active_rows = len(bcast_rows)
  iota_col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  iota_row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  strict_upper = iota_col < iota_row

  partial_vregs: list[jax.Array] = []
  for s in range(num_active_rows):
    k_row_s = jnp.tile(bcast_rows[s], (16, 1))
    k_col_s = jnp.transpose(k_row_s, (1, 0))
    upper_sum_s: jax.Array | None = None

    for r in range(s):
      k_row_r = jnp.tile(bcast_rows[r], (16, 1))
      cmp_sr = (k_col_s > k_row_r) if descending else (k_col_s < k_row_r)
      cmp_sr = cmp_sr.astype(jnp.int32)
      upper_sum_s = cmp_sr if upper_sum_s is None else (upper_sum_s + cmp_sr)
      partial_vregs[r] = partial_vregs[r] + vmem_utils.vpu_sum_16_vregs(cmp_sr)

    strict_ss = (k_col_s > k_row_s) if descending else (k_col_s < k_row_s)
    cmp_ss = (strict_ss | ((k_col_s == k_row_s) & strict_upper)).astype(
        jnp.int32
    )
    if upper_sum_s is not None:
      cmp_ss = cmp_ss - jnp.transpose(upper_sum_s, (1, 0))
    partial_vregs.append(vmem_utils.vpu_sum_16_vregs(cmp_ss))

  return [
      vmem_utils.vpu_reduce_sublanes_8x128(partial_vregs[r])
      + jnp.int32(128 * r)
      for r in range(num_active_rows)
  ]


def _scatter_row_by_rank_to_blocks(
    row_bcast: jax.Array,
    row_ranks: jax.Array,
    out_blocks: MutableSequence[jax.Array],
    *,
    num_dst_blocks: int,
    num_half_blocks: int,
    overwrite_unconditionally: bool = False,
) -> None:
  """Scatters one 128-element `row_bcast` into `out_blocks` in place.

  Unlike single-row sorting where all 128 output slots are filled by one row,
  here 128 elements scatter sparsely across up to `8,192` (`64` rows) output
  positions. Encoding source columns as 1-based `1..128` (`cols_plus1`) lets `0`
  represent "no element from this row landed at this destination slot" while
  still fitting in one unsigned byte (`<= 128`). Four destination sublanes (one
  `512`-element half-block) are byte-packed into each `int32` reduction.

  Args:
    row_bcast: `(8, 128)` VREG holding one 128-element source row in all rows.
    row_ranks: `(8, 128)` VREG of injective global destination indices for
      `row_bcast` (at most one `1..128` source per destination byte lane).
    out_blocks: Destination `(8, 128)` blocks updated in place at matching
      destination positions.
    num_dst_blocks: Number of leading blocks in `out_blocks` that can receive
      valid elements.
    num_half_blocks: Number of `512`-element half-blocks that can receive valid
      elements.
    overwrite_unconditionally: True on the very first row (`r == 0`) when every
      slot will eventually be written by some row, saving a `jnp.where`.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  cols_plus1 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1) + 1
  perm_rot4 = rows ^ jnp.int32(4)
  iota_row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)

  # Decompose global rank into `(half_block = rank >> 9, sublane_in_half =
  # (rank >> 7) & 3, col = rank & 127)`.
  target_half_and_col = ((row_ranks >> 9) << 7) | (row_ranks & 127)
  shifted_src_col = cols_plus1 << (((row_ranks >> 7) & 3) << 3)
  target_col = jnp.transpose(jnp.tile(target_half_and_col, (16, 1)), (1, 0))
  shifted_col = jnp.transpose(jnp.tile(shifted_src_col, (16, 1)), (1, 0))

  for block_idx in range(num_dst_blocks):
    half_idx = 2 * block_idx
    in_lo = target_col == (iota_row + jnp.int32(half_idx << 7))
    packed_lo = vmem_utils.vpu_sum_16_vregs(
        jnp.where(in_lo, shifted_col, jnp.int32(0))
    )
    packed_lo = packed_lo + jnp.take_along_axis(
        packed_lo, perm_rot4, axis=0, mode="promise_in_bounds"
    )
    packed_hi: jax.Array | None = None
    if half_idx + 1 < num_half_blocks:
      in_hi = target_col == (iota_row + jnp.int32((half_idx + 1) << 7))
      packed_hi = vmem_utils.vpu_sum_16_vregs(
          jnp.where(in_hi, shifted_col, jnp.int32(0))
      )
      packed_hi = packed_hi + jnp.take_along_axis(
          packed_hi, perm_rot4, axis=0, mode="promise_in_bounds"
      )
    src_col_plus1 = _merge_and_unpack_byte_packed_halves(packed_lo, packed_hi)
    gathered = jnp.take_along_axis(
        row_bcast,
        jnp.maximum(src_col_plus1 - 1, 0),
        axis=1,
        mode="promise_in_bounds",
    )
    out_blocks[block_idx] = (
        gathered
        if overwrite_unconditionally
        else jnp.where(src_col_plus1 > 0, gathered, out_blocks[block_idx])
    )


def vpu_only_all_pairs_sort_multi_block(
    blocks: Sequence[jax.Array],
    active_rows: int | None = None,
    descending: bool = False,
    *,
    val_blocks: Sequence[jax.Array] | None = None,
) -> list[jax.Array]:
  """Globally sorts a sequence of `(8, 128)` `int32` VREG blocks on the VPU.

  Args:
    blocks: Sequence of `(8, 128)` `int32` key blocks (practically `<= 8` blocks
      = `8K`, enforced by `pallas_all_pairs_sort_vmem`, as `O(active_rows^2)`
      comparisons are unrolled at trace time).
    active_rows: Number of leading 128-element rows containing valid keys, or
      `None` to sort all `8 * len(blocks)` rows; rows `>= active_rows` pass
      through unchanged from `val_blocks` (or `blocks`).
    descending: If True, places largest keys first across the `active_rows`.
    val_blocks: Optional `(8, 128)` payload blocks (matching `blocks` shapes)
      scattered by key order so exact float bit patterns (subnormals and NaN
      payloads) survive sorting.

  Returns:
    List of `(8, 128)` `int32` blocks in globally sorted row-major order.
  """
  vals = blocks if val_blocks is None else val_blocks
  num_blocks = len(blocks)
  total_rows = 8 * num_blocks
  eff_rows = (
      min(max(active_rows, 0), total_rows)
      if active_rows is not None
      else total_rows
  )
  if eff_rows <= 0:
    return list(vals)

  if eff_rows == 1:
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    sorted_r0 = all_pairs_sort_single_row_128(
        blocks[0], vals[0], descending=descending
    )
    out_blocks = list(vals)
    out_blocks[0] = jnp.where(rows == 0, sorted_r0, vals[0])
    return out_blocks

  key_bcast_rows = [
      vmem_utils.bcast_row_8x128(blocks[r // 8], r & 7) for r in range(eff_rows)
  ]
  if val_blocks is None:
    val_bcast_rows = key_bcast_rows
  else:
    val_bcast_rows = [
        vmem_utils.bcast_row_8x128(vals[r // 8], r & 7) for r in range(eff_rows)
    ]
  ranks_per_row = _compute_symmetric_multi_row_ranks(
      key_bcast_rows, descending=descending
  )

  out_blocks = list(vals)
  num_dst_blocks = min((eff_rows + 7) // 8, num_blocks)
  num_half_blocks = (eff_rows + 3) // 4

  for r, rank_r in enumerate(ranks_per_row):
    _scatter_row_by_rank_to_blocks(
        val_bcast_rows[r],
        rank_r,
        out_blocks,
        num_dst_blocks=num_dst_blocks,
        num_half_blocks=num_half_blocks,
        overwrite_unconditionally=(r == 0 and eff_rows == total_rows),
    )
  return out_blocks


@functools.partial(jax.jit, static_argnames=("dimension", "is_stable"))
def pallas_all_pairs_sort_vmem(
    x: jax.Array,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts 1D (`N <= 8K`) or `(8, 128)` `x` in VMEM via all-pairs rank sort.

  Permutes raw input bits directly (`float32` or `int32`), so equal keys always
  preserve arrival order, subnormals, and NaN payloads with zero fallback
  (`is_stable` toggles `-0.0`/`+0.0` canonicalization).
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.size > 8192:
    raise ValueError(
        "pallas_all_pairs_sort_vmem supports at most 8,192 elements, got"
        f" {x.size}."
    )
  if x.size <= 1:
    if x.ndim != 1 or dimension not in (-1, 0):
      raise ValueError(f"Unsupported shape={x.shape} and axis={dimension}.")
    return x
  padded = vmem_utils.pad_to_vmem_2d(x, dimension)
  num_blocks = padded.x_2d.shape[0] // 8

  def _kernel(in_ref, out_ref):
    raw_2d = in_ref[...]
    raw_i32 = jax.lax.bitcast_convert_type(raw_2d, jnp.int32)
    is_pad: jax.Array | bool = False
    if orig_dtype == jnp.float32:
      v_mask = vmem_utils.valid_mask_2d(padded)
      if v_mask is not None:
        is_pad = ~v_mask
    keys_2d = vmem_utils.to_signed_sortable_i32(
        raw_2d, orig_dtype, canonicalize_neg_zero=is_stable, is_pad=is_pad
    )
    if not padded.is_global_sort and not padded.is_single_row_128:
      sorted_vals = all_pairs_sort_rows_8x128(keys_2d, vals_8x128=raw_i32)
    else:
      key_blocks = [keys_2d[b * 8 : (b + 1) * 8, :] for b in range(num_blocks)]
      val_blocks = [raw_i32[b * 8 : (b + 1) * 8, :] for b in range(num_blocks)]
      sorted_blocks = vpu_only_all_pairs_sort_multi_block(
          key_blocks, active_rows=padded.active_rows, val_blocks=val_blocks
      )
      sorted_vals = jnp.concatenate(sorted_blocks, axis=0)
    out_ref[...] = jax.lax.bitcast_convert_type(sorted_vals, orig_dtype)

  out_2d = vmem_utils.run_vmem_pallas_kernel(
      padded.x_2d, _kernel, name="pallas_all_pairs_sort"
  )
  return vmem_utils.unpad_from_vmem_2d(out_2d, padded)
