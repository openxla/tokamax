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
"""Query-selected sparse attention (QSA) composed over Batched RPA.

One `qsa_attention` call:

1. Writes this step's K/V into the main KV pool in Batched RPA's native layout.
2. Writes newly completed compressed keys to the index pool and recent raw
   keys to the per-request raw-key ring.
3. Selects up to `topk_blocks` completed blocks per query token.
4. Builds a unified dense + sparse virtual page table over
   `compress_ratio`-token virtual pages of the main pool. Every query token is
   an independent `q_len = 1` row. When a request brings several tokens, up to
   `prefill_group_size` consecutive tokens instead share one row that lists
   the union of their blocks, with a per-page query bitmask.
5. Runs Batched RPA with `skip_kv_update=True` over the virtual page view.
"""

import functools

import jax
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.batched_rpa.kernel import wrapper as rpa_wrapper
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc as group_union_lib
from tokamax._src.ops.experimental.qsa.index_cache import update as index_lib
from tokamax._src.ops.experimental.qsa.page_table import virtual_pages
from tokamax._src.ops.lightning_indexer import api as lightning_indexer_api


def _quantize(x: jax.Array, scale: float, dtype: jnp.dtype) -> jax.Array:
  info = jnp.finfo(dtype)
  y = x.astype(jnp.float32) / scale
  return jnp.clip(y, float(info.min), float(info.max)).astype(dtype)


def pack_kv_rows(
    k: jax.Array,
    v: jax.Array,
    *,
    layout: config_lib.KvRowLayout,
    kv_dtype: jax.typing.DTypeLike,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> jax.Array:
  """Packs per-token K/V into `[num_tokens, *main_pool.shape[2:]]` rows.

  8-bit pools store `clip(x / scale)` cast to `kv_dtype`; wider pools store `x`
  cast to `kv_dtype` without scaling. Heads are interleaved as
  `k0, v0, k1, v1, ...` and, for `layout.num_folds > 1`, folded fold-major to
  match `batched_rpa`'s `fold_kv_cache_head_dim`.

  Args:
    k: `[num_tokens, num_kv_heads, head_dim]` keys.
    v: `[num_tokens, num_kv_heads, head_dim]` values.
    layout: Per-token row layout of the main pool.
    kv_dtype: Dtype of the main pool.
    k_scale: Per-tensor key scale (8-bit pools only).
    v_scale: Per-tensor value scale (8-bit pools only).

  Returns:
    `[num_tokens, kv_hbm_stride, kv_packing, storage_head_dim]` rows.
  """
  kv_dtype = jnp.dtype(kv_dtype)
  num_tokens = k.shape[0]
  # `itemsize` rounds sub-byte dtypes (e.g. `int4`) up to one byte; use bits.
  bits = jax.dtypes.itemsize_bits(kv_dtype)
  if bits < 8:
    raise NotImplementedError(f"Unsupported sub-byte KV dtype {kv_dtype}.")
  if bits == 8:
    if not jnp.issubdtype(kv_dtype, jnp.floating):
      raise NotImplementedError(f"Unsupported 8-bit KV dtype {kv_dtype}.")
    if k_scale is None or v_scale is None:
      raise ValueError("8-bit KV pools require k_scale and v_scale.")
    k = _quantize(k, k_scale, kv_dtype)
    v = _quantize(v, v_scale, kv_dtype)
  else:
    k = k.astype(kv_dtype)
    v = v.astype(kv_dtype)

  num_heads_x2 = 2 * layout.num_kv_heads
  kv = jnp.stack([k, v], axis=2).reshape(num_tokens, num_heads_x2, -1)
  folded_dim = layout.folded_head_dim
  if layout.num_folds > 1:
    kv = (
        kv.reshape(num_tokens, num_heads_x2, layout.num_folds, folded_dim)
        .transpose(0, 2, 1, 3)
        .reshape(num_tokens, layout.num_rows, folded_dim)
    )
  kv = jnp.pad(
      kv,
      (
          (0, 0),
          (0, layout.kv_hbm_stride * layout.kv_packing - layout.num_rows),
          (0, layout.storage_head_dim - folded_dim),
      ),
  )
  return kv.reshape(
      num_tokens,
      layout.kv_hbm_stride,
      layout.kv_packing,
      layout.storage_head_dim,
  )


@jax.named_scope("write_main_kv")
def _write_main_kv(
    main_pool: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_tables: jax.Array,
    tokens: batch_lib.TokenMetadata,
    *,
    config: config_lib.QsaConfig,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> jax.Array:
  """Writes this step's K/V directly into `main_pool` (padding rows dropped).

  Args:
    main_pool: `[num_pages, page_size, kv_hbm_stride, kv_packing, lanes]` pool.
    k: `[num_tokens, num_kv_heads, head_dim]` keys.
    v: `[num_tokens, num_kv_heads, head_dim]` values.
    block_tables: `int32[num_seqs, pages_per_seq]` physical page table.
    tokens: Per-token metadata of this step.
    config: Static `QsaConfig`.
    k_scale: Per-tensor key scale (8-bit pools only).
    v_scale: Per-tensor value scale (8-bit pools only).

  Returns:
    The updated `main_pool`.
  """
  num_pages, page_size = main_pool.shape[:2]
  layout = config_lib.KvRowLayout.from_pool(
      main_pool.shape, main_pool.dtype, config.num_kv_heads, config.head_dim
  )
  rows = pack_kv_rows(
      k,
      v,
      layout=layout,
      kv_dtype=main_pool.dtype,
      k_scale=k_scale,
      v_scale=v_scale,
  )
  pages, slots = virtual_pages.physical_slots(
      block_tables,
      tokens.req_ids,
      tokens.positions,
      tokens.valid,
      page_size=page_size,
      num_pages=num_pages,
  )
  return main_pool.at[pages, slots].set(rows, mode="drop")


@jax.named_scope("select_blocks")
def select_blocks(
    index_q: jax.Array,
    index_pool: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    block_tables: jax.Array,
    tokens: batch_lib.TokenMetadata,
    distribution: jax.Array | None = None,
    *,
    config: config_lib.QsaConfig,
    index_weights: jax.Array | None = None,
) -> jax.Array:
  """Selects up to `topk_blocks` completed blocks per query token.

  This is the single swap point for block selection. A token with causal
  length `L` may attend the `L // cr` completed blocks. If they all fit in the
  budget, they are returned in order. Otherwise the blocks are scored as
  `sum_h w[h] * relu(rope(index_q[h], L - 1) . compressed_k[b])` and the
  `topk_blocks` best are returned, breaking ties towards lower block IDs.

  The pure-JAX fallback runs only when `lightning_indexer` is not a direct
  match (`bfloat16` `index_q` and pool, `index_head_dim % 128 == 0`, positive
  `default_index_scale` when `index_weights is None`). Otherwise this calls
  `lightning_indexer` with `complete_blocks_only=True` and `sorted=False`
  over `index_pool`'s `HEAD_ALONG_SUBLANE` layout. Returned block IDs have
  unspecified order, and callers must keep index page IDs for active completed
  blocks in range because `lightning_indexer` clamps out-of-range page IDs
  instead of masking them.

  Args:
    index_q: `[num_tokens, index_num_heads, index_head_dim]` indexer queries
      (before RoPE).
    index_pool: Compressed-key pool `bfloat16[num_index_pages, blocks_per_page
      // 2, 2, index_head_dim]`.
    seq_lens: `int32[max_num_seqs]` total KV length of each request.
    query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths.
    block_tables: `int32` index page tables, `[max_num_seqs,
      index_pages_per_seq]` or flattened. Active entries covering completed
      blocks must be in `[0, num_index_pages)` on the `lightning_indexer` path.
    tokens: Per-token metadata of this step.
    distribution: Optional `int32[3]` Batched RPA distribution, for fused
      backends. Defaults to all requests when `None`.
    config: Static `QsaConfig`.
    index_weights: Optional `[num_tokens, index_num_heads]` per-head weights.
      `None` uses `config.default_index_scale` for every head.

  Returns:
    `int32[num_tokens, topk_blocks]` block IDs, `-1` padded.
  """
  tables = batch_lib.reshape_block_tables(block_tables, seq_lens.shape[0])
  lengths = jnp.maximum(tokens.query_lengths, 0)
  cr = config.compress_ratio
  topk = config.topk_blocks
  num_tokens = index_q.shape[0]
  complete = lengths // cr
  cols = jnp.arange(topk, dtype=jnp.int32)[None, :]
  dense = jnp.where(cols < complete[:, None], cols, -1)
  num_blocks = tables.shape[1] * 2 * index_pool.shape[1]
  if num_blocks <= topk:
    return dense

  def fused(_) -> jax.Array:
    max_num_seqs = seq_lens.shape[0]
    raw_n_active = max_num_seqs if distribution is None else distribution[2]
    n_active = jnp.clip(jnp.asarray(raw_n_active, jnp.int32), 0, max_num_seqs)
    seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_lens = query_start_loc[1:] - query_start_loc[:-1]
    # `lightning_indexer` runs `[0, distribution[0])` through `static_q_len=1`
    # decode, so stop the decode prefix before any multi-token verify window.
    is_unit_decode = (seq_idx < n_active) & (q_lens == 1)
    n_unit = jnp.min(jnp.where(is_unit_decode, n_active, seq_idx))
    li_dist = jnp.array([n_unit, n_unit, n_active], jnp.int32)
    q_rot = index_lib.apply_rope(
        index_q,
        jnp.maximum(lengths - 1, 0)[:, None],
        rope_dim=config.rope_dim,
        theta=config.rope_theta,
    ).astype(index_q.dtype)
    weights = (
        None if index_weights is None else index_weights.astype(jnp.float32)
    )
    out = lightning_indexer_api.lightning_indexer(
        q=q_rot,
        indexer_weights=weights,
        cache_kv=index_pool,
        seq_lens=seq_lens,
        page_indices=tables.reshape(-1),
        cu_q_lens=query_start_loc,
        distribution=li_dist,
        k=topk,
        compression_ratio=cr,
        kv_layout="head_along_sublane",
        uniform_q_len=None,
        complete_blocks_only=True,
        sorted=False,
    )
    assert isinstance(out, jax.Array)
    out = jnp.where(tokens.valid[:, None], out, -1)
    return jnp.where((complete <= topk)[:, None], dense, out)

  def score_row(
      req_keys: jax.Array,
      block_page_valid: jax.Array,
      args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
  ) -> jax.Array:
    q_row, w_row, req, length = args
    keys = req_keys[req].astype(jnp.float32)
    q_rot = index_lib.apply_rope(
        q_row, length - 1, rope_dim=config.rope_dim, theta=config.rope_theta
    )
    logits = jnp.einsum(
        "hd,gd->hg", q_rot, keys, precision=jax.lax.Precision.HIGHEST
    )
    scores = jnp.sum(jax.nn.relu(logits) * w_row[:, None], axis=0)
    # Blocks on out-of-range index pages are never selected; if fewer than
    # `topk` blocks remain, the extra slots come out as `-1` below.
    visible = (jnp.arange(num_blocks, dtype=jnp.int32) < length // cr) & (
        block_page_valid[req]
    )
    scores = jnp.where(visible, scores, -jnp.inf)
    values, ids = jax.lax.top_k(scores, topk)
    return jnp.where(values > -jnp.inf, ids, -1).astype(jnp.int32)

  def scored(_) -> jax.Array:
    # Only this branch reads compressed keys, so batches where every row is
    # dense never materialize them.
    weights = index_weights
    if weights is None:
      weights = jnp.full(
          (num_tokens, config.index_num_heads),
          config.default_index_scale,
          jnp.float32,
      )
    # Compressed keys of each request, gathered once per request:
    # `[max_num_seqs, num_blocks, D]`.
    req_keys = index_lib.gather_compressed_keys(
        index_pool, tables, config=config
    )
    page_valid = (tables >= 0) & (tables < index_pool.shape[0])
    block_page_valid = jnp.repeat(page_valid, 2 * index_pool.shape[1], axis=1)
    # Query rows scored per iteration of the pure-JAX block selection.
    select_batch_size = 8
    sparse = jax.lax.map(
        functools.partial(score_row, req_keys, block_page_valid),
        (index_q, weights.astype(jnp.float32), tokens.req_ids, lengths),
        batch_size=select_batch_size,
    )
    return jnp.where((complete <= topk)[:, None], dense, sparse)

  use_lightning_indexer = (
      index_q.dtype == jnp.bfloat16
      and index_pool.dtype == jnp.bfloat16
      and config.index_head_dim % 128 == 0
      and (index_weights is not None or config.default_index_scale > 0)
  )
  select_fn = fused if use_lightning_indexer else scored
  return jax.lax.cond(
      jnp.all(complete <= topk), lambda _: dense, select_fn, None
  )


def chunk_layout(num_tokens: int, chunk_size: int) -> tuple[int, int]:
  """Returns `(num_chunks, rows_per_chunk)` for the RPA token chunking."""
  # Row alignment of single-chunk RPA calls.
  row_alignment = 8
  if num_tokens <= chunk_size:
    rows = min(config_lib.align_to(num_tokens, row_alignment), chunk_size)
    return 1, rows
  return config_lib.cdiv(num_tokens, chunk_size), chunk_size


def chunk_num_active(
    num_active: jax.Array, num_chunks: int, rows_per_chunk: int
) -> jax.Array:
  """Returns `int32[num_chunks]` number of real rows in each chunk."""
  starts = jnp.arange(num_chunks, dtype=jnp.int32) * rows_per_chunk
  return jnp.clip(num_active - starts, 0, rows_per_chunk).astype(jnp.int32)


@jax.named_scope("qsa_attend")
def _attend(
    q: jax.Array,
    page_indices: jax.Array,
    kv_lens: jax.Array,
    num_active: jax.Array,
    main_pool: jax.Array,
    *,
    config: config_lib.QsaConfig,
    k_scale: float | None,
    v_scale: float | None,
    q_scale: float | None = None,
    quantize_p: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Runs Batched RPA over virtual pages, chunked along query rows.

  Each chunk holds at most `config.chunk_size` rows. This bounds the number of
  schedule steps per RPA call, which is capped at a fixed multiple of the
  per-call capacity, until schedule storage is sized dynamically. The main
  pool is threaded through the chunks as the RPA `kv_cache` carry. Every row
  is a `q_len = 1` decode row, so only the decode kernel is compiled and run
  (`decode_only=True`).

  Args:
    q: `[num_tokens, num_q_heads, head_dim]` queries.
    page_indices: `int32[num_tokens, num_virtual_cols]` virtual page table.
    kv_lens: `int32[num_tokens]` virtual KV lengths.
    num_active: `int32[]` number of real rows (a contiguous prefix).
    main_pool: Main KV pool.
    config: Static `QsaConfig`.
    k_scale: Per-tensor key scale (8-bit pools only).
    v_scale: Per-tensor value scale (8-bit pools only).
    q_scale: Optional per-tensor query scale; quantizes queries to the KV dtype
      inside the kernel.
    quantize_p: Whether to cast attention probabilities to the KV dtype before
      the PV matmul.

  Returns:
    `(out, main_pool)` with padding rows of `out` zeroed.
  """
  num_tokens, num_q_heads, head_dim = q.shape
  num_chunks, rows = chunk_layout(num_tokens, config.chunk_size)
  pad = num_chunks * rows - num_tokens
  q = jnp.pad(q, ((0, pad), (0, 0), (0, 0)))
  page_indices = jnp.pad(page_indices, ((0, pad), (0, 0)))
  kv_lens = jnp.pad(kv_lens, (0, pad))
  active_per_chunk = chunk_num_active(num_active, num_chunks, rows)

  virtual_cache = main_pool.reshape(
      -1, config.compress_ratio, *main_pool.shape[2:]
  )
  # `keys`/`values` only carry the logical unfolded shape for validation; with
  # `skip_kv_update=True` all KV is read from `kv_cache`.
  dummy_kv = jnp.zeros(
      (rows, config.num_kv_heads, config.head_dim), main_pool.dtype
  )
  cu_q_lens = jnp.arange(rows + 1, dtype=jnp.int32)
  row_ids = jnp.arange(rows, dtype=jnp.int32)
  num_virtual_pages = virtual_cache.shape[0]

  @jax.named_scope("run_chunk")
  def run_chunk(
      cache: jax.Array,
      xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array]:
    q_c, pages_c, lens_c, n_active = xs
    active = row_ids < n_active
    # Rows past `n_active` (outside `distribution`, which must cover a
    # contiguous active prefix) and active rows without KV get `kv_len = 1` on
    # page 0, which keeps `kv_len - q_len` non-negative; their outputs are
    # zeroed below.
    has_kv = active & (lens_c > 0)
    lens_c = jnp.where(has_kv, lens_c, 1)
    # Safety net: the kernel does not bounds-check its HBM page reads, so
    # clamp pages into the pool even if a caller passes an out-of-range ID.
    pages_c = jnp.where(
        has_kv[:, None], jnp.clip(pages_c, 0, num_virtual_pages - 1), 0
    )
    distribution = jnp.array([n_active, n_active, n_active], jnp.int32)
    out_c, cache = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q_c,
        dummy_kv,
        dummy_kv,
        cache,
        lens_c,
        pages_c.reshape(-1),
        cu_q_lens,
        distribution,
        sm_scale=config.sm_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quantize_p=quantize_p,
        decode_block_sizes=config.decode_block_sizes,
        prefill_block_sizes=config.effective_prefill_block_sizes,
        skip_kv_update=True,
        decode_only=True,
        kv_layout=config.kv_layout,
    )
    out_c = jnp.where(has_kv[:, None, None], out_c, 0)
    return cache, out_c

  if num_chunks == 1:
    virtual_cache, out = run_chunk(
        virtual_cache, (q, page_indices, kv_lens, active_per_chunk[0])
    )
  else:
    virtual_cache, out = jax.lax.scan(
        run_chunk,
        virtual_cache,
        (
            q.reshape(num_chunks, rows, num_q_heads, head_dim),
            page_indices.reshape(num_chunks, rows, -1),
            kv_lens.reshape(num_chunks, rows),
            active_per_chunk,
        ),
    )
    out = out.reshape(num_chunks * rows, num_q_heads, head_dim)
  return out[:num_tokens], virtual_cache.reshape(main_pool.shape)


@jax.named_scope("qsa_attend_grouped")
def _attend_grouped(
    q: jax.Array,
    page_indices: jax.Array,
    page_bitmask: jax.Array,
    kv_lens: jax.Array,
    groups: batch_lib.GroupMetadata,
    num_active_tokens: jax.Array,
    main_pool: jax.Array,
    *,
    config: config_lib.QsaConfig,
    k_scale: float | None,
    v_scale: float | None,
    q_scale: float | None = None,
    quantize_p: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Runs Batched RPA over grouped union virtual pages with `page_bitmask`.

  Every group is one `RpaCase.MIXED` sequence under `page_bitmask` and causal
  masking. When `num_groups` exceeds `config.effective_prefill_chunk_groups`,
  groups are chunked along the group axis without moving or reordering `q`.

  Args:
    q: `[num_tokens, num_q_heads, head_dim]` queries.
    page_indices: `int32[num_groups, W]` virtual page of each union block.
    page_bitmask: `int32[num_groups, W]` query bitmask of each union block.
    kv_lens: `int32[num_groups]` virtual KV length of each group.
    groups: Per-group metadata from `batch.group_metadata`.
    num_active_tokens: `int32[]` count of real query tokens.
    main_pool: Main KV pool.
    config: Static `QsaConfig` with `prefill_group_size > 1`.
    k_scale: Per-tensor key scale (8-bit pools only).
    v_scale: Per-tensor value scale (8-bit pools only).
    q_scale: Optional per-tensor query scale.
    quantize_p: Whether to cast attention probabilities to the KV dtype.

  Returns:
    `(out, main_pool)` with padding rows of `out` zeroed.
  """
  num_tokens, num_q_heads, head_dim = q.shape
  num_groups = groups.q_lens.shape[0]
  chunk_groups = min(num_groups, config.effective_prefill_chunk_groups)
  num_chunks = config_lib.cdiv(num_groups, chunk_groups)
  virtual_cache = main_pool.reshape(
      -1, config.compress_ratio, *main_pool.shape[2:]
  )
  num_virtual_pages = virtual_cache.shape[0]
  prefill_blocks = config.effective_prefill_block_sizes
  # Every group runs under `RpaCase.MIXED` (`distribution[0] == 0`), so the
  # compiled `RpaCase.DECODE` pass is unused. Give it `batch_size=1` and the
  # prefill `bkv_sz` to keep its schedule chunk small inside 1 MiB SMEM.
  # TODO: Skip the DECODE pass once Batched RPA supports it.
  unused_decode_blocks = rpa_configs.BlockSizes(
      bq_sz=1,
      bq_c_sz=1,
      bkv_sz=prefill_blocks.bkv_sz,
      batch_size=1,
  )

  def run_call(
      cache: jax.Array,
      q_c: jax.Array,
      pages_c: jax.Array,
      bitmask_c: jax.Array,
      kv_lens_c: jax.Array,
      cu_q_lens_c: jax.Array,
      n_active: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    q_lens_c = cu_q_lens_c[1:] - cu_q_lens_c[:-1]
    dummy_kv = jnp.zeros(
        (q_c.shape[0], config.num_kv_heads, config.head_dim), main_pool.dtype
    )
    out_c, cache = rpa_wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q_c,
        dummy_kv,
        dummy_kv,
        cache,
        # The kernel needs `kv_len >= q_len` and does not bounds-check pages.
        jnp.maximum(kv_lens_c, q_lens_c),
        jnp.clip(pages_c, 0, num_virtual_pages - 1).reshape(-1),
        cu_q_lens_c,
        # No decode sequences: every group runs under `RpaCase.MIXED`.
        jnp.array([0, 0, n_active], jnp.int32),
        sm_scale=config.sm_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quantize_p=quantize_p,
        decode_block_sizes=unused_decode_blocks,
        prefill_block_sizes=prefill_blocks,
        use_causal_mask=True,
        skip_kv_update=True,
        decode_only=False,
        kv_layout=config.kv_layout,
        page_bitmask=bitmask_c.reshape(-1),
    )
    return cache, out_c

  if num_chunks == 1:
    virtual_cache, out = run_call(
        virtual_cache,
        q,
        page_indices,
        page_bitmask,
        kv_lens,
        groups.cu_q_lens,
        groups.num_active,
    )
  else:
    pad_g = num_chunks * chunk_groups - num_groups
    if pad_g:
      pages_p = jnp.pad(page_indices, ((0, pad_g), (0, 0)))
      bitmask_p = jnp.pad(page_bitmask, ((0, pad_g), (0, 0)))
      kv_lens_p = jnp.pad(kv_lens, (0, pad_g))
      q_lens_p = jnp.pad(groups.q_lens, (0, pad_g))
    else:
      pages_p, bitmask_p, kv_lens_p, q_lens_p = (
          page_indices,
          page_bitmask,
          kv_lens,
          groups.q_lens,
      )

    q_lens_chunks = q_lens_p.reshape(num_chunks, chunk_groups)
    cu_q_chunks = jnp.concatenate(
        [
            jnp.zeros((num_chunks, 1), jnp.int32),
            jnp.cumsum(q_lens_chunks, axis=1, dtype=jnp.int32),
        ],
        axis=1,
    )
    chunk_starts = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_groups
    tok_starts = groups.cu_q_lens[chunk_starts]
    active_chunks = chunk_num_active(
        groups.num_active, num_chunks, chunk_groups
    )

    chunk_tokens = min(num_tokens, chunk_groups * config.prefill_group_size)
    q_padded = jnp.pad(q, ((0, chunk_tokens), (0, 0), (0, 0)))
    out_padded = jnp.zeros(
        (num_tokens + chunk_tokens, num_q_heads, head_dim), q.dtype
    )

    @jax.named_scope("run_grouped_chunk")
    def run_chunk(
        carry: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, ...],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
      cache, out_acc = carry
      pages_c, bitmask_c, kv_lens_c, cu_q_c, tok_start, n_active = xs
      q_c = jax.lax.dynamic_slice(
          q_padded, (tok_start, 0, 0), (chunk_tokens, num_q_heads, head_dim)
      )
      cache, out_c = run_call(
          cache, q_c, pages_c, bitmask_c, kv_lens_c, cu_q_c, n_active
      )
      # Rows past its tokens are rewritten by later chunks or zeroed below.
      out_acc = jax.lax.dynamic_update_slice(out_acc, out_c, (tok_start, 0, 0))
      return (cache, out_acc), None

    (virtual_cache, out_padded), _ = jax.lax.scan(
        run_chunk,
        (virtual_cache, out_padded),
        (
            pages_p.reshape(num_chunks, chunk_groups, -1),
            bitmask_p.reshape(num_chunks, chunk_groups, -1),
            kv_lens_p.reshape(num_chunks, chunk_groups),
            cu_q_chunks,
            tok_starts,
            active_chunks,
        ),
    )
    out = out_padded[:num_tokens]

  active_tok = jnp.arange(num_tokens, dtype=jnp.int32) < num_active_tokens
  out = jnp.where(active_tok[:, None, None], out, 0)
  return out, virtual_cache.reshape(main_pool.shape)


@functools.partial(
    jax.jit,
    static_argnames=("config", "k_scale", "v_scale", "q_scale", "quantize_p"),
    donate_argnames=("main_pool", "index_pool", "raw_ring"),
)
def qsa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    raw_ring: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    block_tables: jax.Array,
    distribution: jax.Array | None = None,
    index_weights: jax.Array | None = None,
    index_norm_weight: jax.Array | None = None,
    index_block_tables: jax.Array | None = None,
    raw_ring_indices: jax.Array | None = None,
    *,
    config: config_lib.QsaConfig,
    k_scale: float | None = None,
    v_scale: float | None = None,
    q_scale: float | None = None,
    quantize_p: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs one QSA layer step over a ragged batch of decode/prefill requests.

  `q` and `k` arrive with RoPE already applied; `index_q` and `index_k` arrive
  without RoPE (it is applied here). The returned `out` is the attention output
  before any output gating.

  Args:
    q: `[num_tokens, num_q_heads, head_dim]` attention queries.
    k: `[num_tokens, num_kv_heads, head_dim]` attention keys of this step.
    v: `[num_tokens, num_kv_heads, head_dim]` attention values of this step.
    index_q: `[num_tokens, index_num_heads, index_head_dim]` indexer queries.
    index_k: `[num_tokens, index_head_dim]` raw indexer keys of this step.
    main_pool: Donated `HEAD_ALONG_SUBLANE` main KV pool `[num_pages, page_size,
      kv_hbm_stride, kv_packing, lanes]`, as produced by `batched_rpa`'s
      `get_kv_cache_shape` (folded for 8-bit dtypes).
    index_pool: Donated compressed-key pool `bfloat16[num_index_pages,
      blocks_per_index_page // 2, 2, index_head_dim]`.
    raw_ring: Donated raw-key ring `bfloat16[num_ring_slots, ring_size,
      index_head_dim]`, where `ring_size` is a multiple of `compress_ratio` that
      covers the open block plus any speculative tokens that may be rejected
      (e.g. `2 * compress_ratio` with up to `compress_ratio - 1` draft tokens).
    seq_lens: `int32[max_num_seqs]` total KV length of each request, including
      this step's tokens.
    query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths.
    block_tables: `int32` physical page table, `[max_num_seqs, pages_per_seq]`
      or flattened.
    distribution: Optional `int32[3]` Batched RPA distribution. Only
      `distribution[2]` (the number of active requests) is used. Defaults to
      `max_num_seqs`.
    index_weights: Optional `[num_tokens, index_num_heads]` indexer weights.
      `None` uses `config.default_index_scale` for every head.
    index_norm_weight: Optional `[index_head_dim]` multiplicative RMSNorm weight
      of pooled indexer keys (`x * rsqrt(mean(x^2) + eps) * w`). `None` applies
      no weight.
    index_block_tables: Optional `int32` index page tables, `[max_num_seqs,
      index_pages_per_seq]` or flattened. `None` reuses `block_tables`, which
      requires `blocks_per_index_page == page_size // compress_ratio`.
    raw_ring_indices: Optional `int32[max_num_seqs]` ring slot of each request.
      Out-of-range slots drop the request's ring writes. `None` uses slot `r`
      for request `r`.
    config: Static `QsaConfig`.
    k_scale: Python float key scale for 8-bit pools, `None` otherwise.
    v_scale: Python float value scale for 8-bit pools, `None` otherwise.
    q_scale: Optional Python float query scale for 8-bit pools. When set,
      queries are quantized to the KV dtype inside the attention kernel (`clip(q
      / q_scale)`); `None` keeps queries in their input dtype.
    quantize_p: Whether to cast attention probabilities to the KV dtype before
      the PV matmul. Off by default.

  Returns:
    `(out, main_pool, index_pool, raw_ring)`, where `out` has the shape of `q`
    and rows past the last real token are zero.
  """
  config.validate_inputs(
      q=q,
      k=k,
      v=v,
      index_q=index_q,
      index_k=index_k,
      main_pool=main_pool,
      index_pool=index_pool,
      raw_ring=raw_ring,
      seq_lens=seq_lens,
      query_start_loc=query_start_loc,
      block_tables=block_tables,
      index_block_tables=index_block_tables,
      raw_ring_indices=raw_ring_indices,
      index_weights=index_weights,
      k_scale=k_scale,
      v_scale=v_scale,
      q_scale=q_scale,
      distribution=distribution,
      index_norm_weight=index_norm_weight,
  )
  max_num_seqs = seq_lens.shape[0]
  tables = batch_lib.reshape_block_tables(block_tables, max_num_seqs)
  if index_block_tables is None:
    index_tables = tables
  else:
    index_tables = batch_lib.reshape_block_tables(
        index_block_tables, max_num_seqs
    )
  num_seqs = None if distribution is None else distribution[2]
  tokens = batch_lib.token_metadata(
      query_start_loc, seq_lens, q.shape[0], num_seqs
  )

  main_pool = _write_main_kv(
      main_pool,
      k,
      v,
      tables,
      tokens,
      config=config,
      k_scale=k_scale,
      v_scale=v_scale,
  )
  index_pool, raw_ring = index_lib.update_index_pool(
      index_pool,
      raw_ring,
      index_k,
      index_tables,
      tokens,
      config=config,
      raw_ring_indices=raw_ring_indices,
      norm_weight=index_norm_weight,
  )

  blocks = select_blocks(
      index_q,
      index_pool,
      seq_lens,
      query_start_loc,
      index_tables,
      tokens,
      distribution,
      config=config,
      index_weights=index_weights,
  )

  def run_decode(pool: jax.Array) -> tuple[jax.Array, jax.Array]:
    req_tables = tables[tokens.req_ids]
    page_indices, kv_lens = virtual_pages.build_virtual_page_table(
        blocks,
        tokens.query_lengths,
        req_tables,
        config=config,
        page_size=main_pool.shape[1],
    )
    return _attend(
        q,
        page_indices,
        kv_lens,
        tokens.num_active,
        pool,
        config=config,
        k_scale=k_scale,
        v_scale=v_scale,
        q_scale=q_scale,
        quantize_p=quantize_p,
    )

  if config.prefill_group_size == 1 or q.shape[0] == 1:
    out, main_pool = run_decode(main_pool)
  else:
    groups = batch_lib.group_metadata(
        query_start_loc,
        seq_lens,
        q.shape[0],
        num_seqs,
        group_size=config.prefill_group_size,
    )

    def run_grouped(pool: jax.Array) -> tuple[jax.Array, jax.Array]:
      # Selected blocks of each group's tokens: `[num_groups, BQ, topk_blocks]`.
      offsets = jnp.arange(config.prefill_group_size, dtype=jnp.int32)
      rows = jnp.clip(groups.cu_q_lens[:-1, None] + offsets, 0, q.shape[0] - 1)
      in_group = offsets < groups.q_lens[:, None]
      union = group_union_lib.group_union_pallas_tc(
          jnp.where(in_group[:, :, None], blocks[rows], -1),
          groups.first_positions,
          groups.q_lens,
          compress_ratio=config.compress_ratio,
          max_union_blocks=config.effective_max_union_blocks,
      )
      page_indices = virtual_pages.logical_blocks_to_virtual_pages(
          union.union_blocks,
          tables[groups.req_ids],
          page_size=main_pool.shape[1],
          compress_ratio=config.compress_ratio,
      )
      return _attend_grouped(
          q,
          page_indices,
          union.page_bitmask,
          union.kv_lens,
          groups,
          tokens.num_active,
          pool,
          config=config,
          k_scale=k_scale,
          v_scale=v_scale,
          q_scale=q_scale,
          quantize_p=quantize_p,
      )

    out, main_pool = jax.lax.cond(
        groups.all_decode, run_decode, run_grouped, main_pool
    )
  return out, main_pool, index_pool, raw_ring
