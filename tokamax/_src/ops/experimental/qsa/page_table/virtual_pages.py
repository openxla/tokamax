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
"""Virtual page tables mapping selected index blocks onto the main KV pool.

The main KV pool `[num_pages, page_size, ...]` is viewed as a pool of virtual
pages of `compress_ratio` tokens each (`[-1, compress_ratio, ...]`), so that
each compressed index block maps to exactly one virtual page. Every query token
becomes an independent `q_len = 1` row whose page table lists its attended
blocks followed by the partial tail block that holds the token itself.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.common import config as config_lib


def _pallas_lookup_pages_kernel(
    # Inputs.
    tables_ref,  # [row_tile, padded_pps] i32
    logical_ref,  # [row_tile, padded_cols] i32
    # Outputs.
    out_ref,  # [row_tile, padded_cols] i32
    *,
    num_chunks: int,
    col_tile: int,
    lane_tile: int,
) -> None:
  """Gathers `tables[r, logical[r, c]]` via 128-lane VMEM chunked lookups."""
  padded_cols = logical_ref.shape[1]
  lane_bits = lane_tile.bit_length() - 1
  lane_mask = lane_tile - 1

  def _lookup_tile(col_start: jax.Array | int, width: int) -> None:
    logical = logical_ref[:, pl.ds(col_start, width)]
    chunk_id = lax.shift_right_logical(logical, jnp.int32(lane_bits))
    lane_idx = lax.bitwise_and(logical, jnp.int32(lane_mask))
    out = jnp.take_along_axis(
        tables_ref[:, :lane_tile],
        lane_idx,
        axis=1,
        mode="promise_in_bounds",
        wrap_negative_indices=False,
    )
    for c in range(1, num_chunks):
      gathered = jnp.take_along_axis(
          tables_ref[:, c * lane_tile : (c + 1) * lane_tile],
          lane_idx,
          axis=1,
          mode="promise_in_bounds",
          wrap_negative_indices=False,
      )
      out = jnp.where(chunk_id == jnp.int32(c), gathered, out)
    out_ref[:, pl.ds(col_start, width)] = out

  full_tiles = padded_cols // col_tile
  rem_cols = padded_cols % col_tile
  if full_tiles == 1:
    _lookup_tile(0, col_tile)
  elif full_tiles > 1:
    lax.fori_loop(
        0,
        full_tiles,
        lambda tile_idx, _: _lookup_tile(tile_idx * col_tile, col_tile),
        None,
    )
  if rem_cols > 0:
    _lookup_tile(full_tiles * col_tile, rem_cols)


@jax.named_scope("pallas_lookup_pages")
def _pallas_lookup_pages(
    tables: jax.Array,
    logical_page: jax.Array,
    *,
    row_tile: int = 8,
    interpret: bool = False,
) -> jax.Array:
  """TPU Pallas VMEM gather for `take_along_axis(tables, logical_page, 1)`.

  Each row tile keeps its entire page table resident in VMEM and processes
  `logical_page` in 512-column tiles using TPU's 128-lane dynamic gather across
  `cdiv(pages_per_seq, 128)` table chunks.

  Args:
    tables: `int32[rows, pages_per_seq]` physical page tables (cast to `int32`
      if needed).
    logical_page: `int32[rows, cols]` in-range column indices (cast to `int32`
      if needed).
    row_tile: Rows per Pallas VMEM tile (typically `tpu_info.num_sublanes`).
    interpret: Whether to run Pallas in CPU interpret mode.

  Returns:
    `int32[rows, cols]` selected page IDs.
  """
  lane_tile = 128
  max_col_tile = 512

  if tables.ndim != 2 or logical_page.ndim != 2:
    raise ValueError(
        f"Expected 2D tables and logical_page, got {tables.shape} and"
        f" {logical_page.shape}."
    )
  num_rows, pages_per_seq = tables.shape
  if logical_page.shape[0] != num_rows:
    raise ValueError(
        f"Expected matching row counts, got tables.shape={tables.shape} and"
        f" logical_page.shape={logical_page.shape}."
    )
  cols = logical_page.shape[1]
  if num_rows == 0 or cols == 0:
    return jnp.empty((num_rows, cols), dtype=jnp.int32)
  if pages_per_seq <= 0:
    raise ValueError(
        f"Expected pages_per_seq > 0 for non-empty lookup, got {tables.shape}."
    )
  if tables.dtype != jnp.int32:
    tables = tables.astype(jnp.int32)
  if logical_page.dtype != jnp.int32:
    logical_page = logical_page.astype(jnp.int32)

  padded_rows = config_lib.align_to(num_rows, row_tile)
  num_chunks = config_lib.cdiv(pages_per_seq, lane_tile)
  padded_pps = num_chunks * lane_tile
  padded_cols = config_lib.align_to(cols, lane_tile)

  if padded_rows != num_rows or padded_pps != pages_per_seq:
    tables = jnp.pad(
        tables, ((0, padded_rows - num_rows), (0, padded_pps - pages_per_seq))
    )
  if padded_rows != num_rows or padded_cols != cols:
    logical_page = jnp.pad(
        logical_page, ((0, padded_rows - num_rows), (0, padded_cols - cols))
    )

  col_tile = min(padded_cols, max_col_tile)
  out = pl.pallas_call(
      functools.partial(
          _pallas_lookup_pages_kernel,
          num_chunks=num_chunks,
          col_tile=col_tile,
          lane_tile=lane_tile,
      ),
      in_specs=[
          pl.BlockSpec((row_tile, padded_pps), lambda r: (r, 0)),
          pl.BlockSpec((row_tile, padded_cols), lambda r: (r, 0)),
      ],
      out_specs=pl.BlockSpec((row_tile, padded_cols), lambda r: (r, 0)),
      grid=(padded_rows // row_tile,),
      out_shape=jax.ShapeDtypeStruct((padded_rows, padded_cols), tables.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
      ),
      interpret=interpret,
      name="qsa_lookup_pages",
  )(tables, logical_page)
  return out[:num_rows, :cols]


@jax.named_scope("one_hot_lookup")
def _one_hot_lookup(tables: jax.Array, logical_page: jax.Array) -> jax.Array:
  """Exact `take_along_axis(tables, logical_page, 1)` on the MXU.

  Each non-negative int32 page ID is split into four 8-bit digits, which are
  exact in bfloat16, and selected with a one-hot matmul.

  Args:
    tables: `int32[rows, pages_per_seq]` non-negative page tables.
    logical_page: `int32[rows, cols]` in-range column indices.

  Returns:
    `int32[rows, cols]` selected page IDs.
  """
  pages_per_seq = tables.shape[1]
  one_hot = (
      logical_page[..., None]
      == jnp.arange(pages_per_seq, dtype=jnp.int32)
  ).astype(jnp.bfloat16)
  shifts = jnp.array([0, 8, 16, 24], jnp.int32)
  digits = ((tables[..., None] >> shifts) & 0xFF).astype(jnp.bfloat16)
  picked = jnp.einsum(
      "rcp,rpd->rcd", one_hot, digits, preferred_element_type=jnp.float32
  ).astype(jnp.int32)
  return (
      picked[..., 0]
      | (picked[..., 1] << 8)
      | (picked[..., 2] << 16)
      | (picked[..., 3] << 24)
  )


def _xla_lookup_pages(
    tables: jax.Array,
    logical_page: jax.Array,
    *,
    max_elements: int = 1 << 24,
    min_rows: int = 8,
) -> jax.Array:
  """Chunked one-hot matmul fallback for `_lookup_pages` on non-TPU backends.

  Args:
    tables: `int32[rows, pages_per_seq]` non-negative page tables.
    logical_page: `int32[rows, cols]` in-range column indices.
    max_elements: Maximum one-hot elements (`rows * cols * pages_per_seq`) per
      lookup chunk.
    min_rows: Smallest row chunk worth an MXU lookup; narrower chunks use a flat
      gather.

  Returns:
    `int32[rows, cols]` selected page IDs.
  """
  num_rows, pages_per_seq = tables.shape
  cols = logical_page.shape[1]
  chunk = max_elements // max(1, cols * pages_per_seq)
  if chunk >= num_rows:
    return _one_hot_lookup(tables, logical_page)
  if chunk < min_rows:
    min_cols = 128
    col_chunk = max_elements // max(1, min(num_rows, min_rows) * pages_per_seq)
    col_chunk = (col_chunk // min_cols) * min_cols
    if min_cols <= col_chunk < cols:
      full_cols = (cols // col_chunk) * col_chunk
      lp_chunks = logical_page[:, :full_cols].reshape(num_rows, -1, col_chunk)
      out = jax.lax.map(
          lambda lp: _xla_lookup_pages(
              tables, lp, max_elements=max_elements, min_rows=min_rows
          ),
          jnp.swapaxes(lp_chunks, 0, 1),
      )
      out = jnp.swapaxes(out, 0, 1).reshape(num_rows, full_cols)
      if full_cols < cols:
        rest = _xla_lookup_pages(
            tables,
            logical_page[:, full_cols:],
            max_elements=max_elements,
            min_rows=min_rows,
        )
        out = jnp.concatenate([out, rest], axis=1)
      return out
    row_offset = jnp.arange(num_rows, dtype=jnp.int32)[:, None] * pages_per_seq
    return jnp.take(tables.reshape(-1), row_offset + logical_page, axis=0)
  full_rows = num_rows // chunk * chunk
  out = jax.lax.map(
      lambda xs: _one_hot_lookup(*xs),
      (
          tables[:full_rows].reshape(-1, chunk, pages_per_seq),
          logical_page[:full_rows].reshape(-1, chunk, cols),
      ),
  ).reshape(full_rows, cols)
  if full_rows < num_rows:
    # The remainder (fewer than `chunk` rows) fits one one-hot lookup; no
    # padded dummy rows are computed.
    rest = _one_hot_lookup(tables[full_rows:], logical_page[full_rows:])
    out = jnp.concatenate([out, rest], axis=0)
  return out


def _lookup_pages(
    tables: jax.Array,
    logical_page: jax.Array,
) -> jax.Array:
  """`take_along_axis(tables, logical_page, axis=1)` for page tables.

  On TPU v4+ with 128-lane VREGs (`num_sublanes` a positive multiple of 8),
  runs a Pallas VMEM chunked gather (`_pallas_lookup_pages`). On other
  backends, falls back to chunked one-hot matmuls (`_xla_lookup_pages`).

  Args:
    tables: `int32[rows, pages_per_seq]` non-negative page tables.
    logical_page: `int32[rows, cols]` in-range column indices.

  Returns:
    `int32[rows, cols]` selected page IDs.
  """
  try:
    tpu_info = pltpu.get_tpu_info()
  except (ValueError, RuntimeError):
    tpu_info = None
  if (
      tpu_info is not None
      and tpu_info.generation >= 4
      and tpu_info.num_sublanes >= 8
      and tpu_info.num_sublanes % 8 == 0
      and tpu_info.num_lanes == 128
  ):
    return _pallas_lookup_pages(
        tables, logical_page, row_tile=tpu_info.num_sublanes
    )
  return _xla_lookup_pages(tables, logical_page)


def physical_slots(
    block_tables: jax.Array,
    req_ids: jax.Array,
    positions: jax.Array,
    valid: jax.Array,
    *,
    page_size: int,
    num_pages: int,
) -> tuple[jax.Array, jax.Array]:
  """Maps token positions to `(page, slot)` coordinates of a paged pool.

  Args:
    block_tables: `int32[num_seqs, pages_per_seq]` physical page table.
    req_ids: `int32[...]` request index per token.
    positions: `int32[...]` absolute token position within its request.
    valid: `bool[...]` mask of tokens to map.
    page_size: Tokens per physical page.
    num_pages: Number of physical pages. Invalid tokens, out-of-range
      `req_ids`, negative positions, positions past the end of the page table,
      and page-table entries that are out of range (`-1` or `>= num_pages`)
      all map to this out-of-bounds page, so that
      `.at[...].set(..., mode="drop")` skips them.

  Returns:
    `(pages, slots)` with the same shape as `positions`.
  """
  safe_pos = jnp.maximum(positions, 0)
  logical_page = safe_pos // page_size
  num_seqs, pages_per_seq = block_tables.shape
  pages = block_tables[
      jnp.clip(req_ids, 0, num_seqs - 1),
      jnp.clip(logical_page, 0, pages_per_seq - 1),
  ]
  in_bounds = (
      valid
      & (req_ids >= 0)
      & (req_ids < num_seqs)
      & (positions >= 0)
      & (logical_page < pages_per_seq)
      & (pages >= 0)
      & (pages < num_pages)
  )
  pages = jnp.where(in_bounds, pages, num_pages)
  return pages, safe_pos % page_size


def logical_blocks_to_virtual_pages(
    blocks: jax.Array,
    req_tables: jax.Array,
    *,
    page_size: int,
    compress_ratio: int,
) -> jax.Array:
  """Maps logical block IDs to virtual page IDs through physical page tables.

  Block `b` covers tokens `[b * compress_ratio, (b + 1) * compress_ratio)`.
  Its virtual page is
  `(tables[req, b * cr // page_size] * page_size + b * cr % page_size) // cr`.

  Args:
    blocks: `int32[num_tokens, num_cols]` non-negative logical block IDs.
    req_tables: `int32[num_tokens, pages_per_seq]` page table of each token's
      request.
    page_size: Tokens per physical page. Must be a multiple of
      `compress_ratio`.
    compress_ratio: Tokens per block (the virtual page size).

  Returns:
    `int32[num_tokens, num_cols]` virtual page IDs.
  """
  config_lib.validate_page_size(page_size, compress_ratio)
  token_pos = blocks * compress_ratio
  logical_page = jnp.clip(token_pos // page_size, 0, req_tables.shape[1] - 1)
  phys_page = _lookup_pages(jnp.maximum(req_tables, 0), logical_page)
  return (phys_page * page_size + token_pos % page_size) // compress_ratio


@jax.named_scope("build_virtual_page_table")
def build_virtual_page_table(
    blocks: jax.Array,
    query_lengths: jax.Array,
    req_tables: jax.Array,
    *,
    config: config_lib.QsaConfig,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Builds the unified dense + sparse virtual page table.

  For a token with causal length `L`, `complete = L // cr` blocks are complete
  and `tail = L % cr` tokens sit in the open block `complete`.

  * Dense rows (`complete <= topk_blocks`) attend blocks `0 .. complete - 1` in
    order (ignoring `blocks`), followed by the tail block. `kv_len = L`.
  * Sparse rows attend their `n` selected `blocks` (`n = topk_blocks` unless
    the selection carries suffix `-1` padding), followed by the tail block
    right after them. `kv_len = n * cr + tail`; `-1` slots are excluded from
    `kv_len` and attention.

  The tail block is always placed last, so the only partially filled virtual
  page of a row is its final page. Columns are padded to
  `align_to(topk_blocks + 1, page_alignment)` so that `batched_rpa` consumes
  the flattened table without re-padding.

  When every row is dense, a `jax.lax.cond` takes a static fast path: column
  `c` reads page `c // B` of the row's table (`B = page_size // cr` blocks per
  page), so the table prefix is repeated and offset with no gather or
  `_lookup_pages` call.

  Args:
    blocks: `int32[num_tokens, topk_blocks]` selected block IDs. Dense rows
      (`complete <= topk_blocks`) and padding rows ignore `blocks`, which may be
      `-1` padded there. Sparse rows (`complete > topk_blocks`) supply
      non-negative block IDs as a prefix, optionally followed by `-1` padding
      when fewer than `topk_blocks` blocks were selected; the number of
      non-negative entries sets the prefix length, and a negative entry inside
      that prefix is clamped to block 0.
    query_lengths: `int32[num_tokens]` causal length `L` (`0` for padding).
    req_tables: `int32[num_tokens, pages_per_seq]` page table of each token's
      request.
    config: Static `QsaConfig`.
    page_size: Tokens per physical page of the main pool.

  Returns:
    `(page_indices, kv_lens)` of shapes `int32[num_tokens, num_virtual_cols]`
    and `int32[num_tokens]`. Padding rows get `kv_len = 0` and page `0`.
  """
  cr = config.compress_ratio
  config_lib.validate_page_size(page_size, cr)
  topk = config.topk_blocks
  num_tokens = blocks.shape[0]
  if blocks.shape != (num_tokens, topk):
    raise ValueError(
        f"Expected blocks of shape (T, {topk}), got {blocks.shape}."
    )
  num_cols = config.num_virtual_cols
  # Only `topk + 1` columns (selected blocks plus the tail) can be valid; the
  # lane-alignment padding is appended after the page lookup.
  active_cols = topk + 1

  lengths = jnp.maximum(query_lengths, 0)
  complete = lengths // cr
  tail = lengths % cr
  is_dense = complete <= topk
  cols = jnp.arange(active_cols, dtype=jnp.int32)[None, :]

  def _dense_pages(_) -> tuple[jax.Array, jax.Array]:
    # Dense rows read block `c` in column `c`: page `c // B`, slot `c % B`.
    blocks_per_page = page_size // cr
    needed = config_lib.cdiv(active_cols, blocks_per_page)
    pages_per_seq = req_tables.shape[1]
    if pages_per_seq >= needed:
      prefix = req_tables[:, :needed]
    else:
      # Repeating the last page matches the lookup's clamp to the table end.
      prefix = jnp.pad(
          req_tables, ((0, 0), (0, needed - pages_per_seq)), mode="edge"
      )
    phys_page = jnp.repeat(
        jnp.maximum(prefix, 0), blocks_per_page, axis=1
    )[:, :active_cols]
    pages = phys_page * blocks_per_page + cols % blocks_per_page
    return pages.astype(jnp.int32), complete

  def _sparse_pages(_) -> tuple[jax.Array, jax.Array]:
    # Sparse rows attend their valid prefix of selected blocks; suffix `-1`
    # padding (fewer than `topk_blocks` selectable blocks) is excluded.
    sparse_count = jnp.sum(blocks >= 0, axis=-1, dtype=jnp.int32)
    count = jnp.where(is_dense, complete, jnp.minimum(complete, sparse_count))
    valid = cols < (count + (tail > 0))[:, None]
    padded_blocks = jnp.pad(blocks, ((0, 0), (0, 1)))
    groups = jnp.where(is_dense[:, None], cols, padded_blocks)
    groups = jnp.where(cols == count[:, None], complete[:, None], groups)
    safe_groups = jnp.where(valid, jnp.maximum(groups, 0), 0)
    pages = logical_blocks_to_virtual_pages(
        safe_groups, req_tables, page_size=page_size, compress_ratio=cr
    )
    return pages.astype(jnp.int32), count

  pages, count = jax.lax.cond(
      jnp.all(is_dense), _dense_pages, _sparse_pages, None
  )
  num_used = count + (tail > 0)
  valid = cols < num_used[:, None]
  page_indices = jnp.where(valid, pages, 0).astype(jnp.int32)
  if num_cols > active_cols:
    page_indices = jnp.pad(
        page_indices, ((0, 0), (0, num_cols - active_cols))
    )
  kv_lens = (count * cr + tail).astype(jnp.int32)
  return page_indices, kv_lens
