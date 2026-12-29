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
"""Pure-JAX float32 reference implementation of QSA.

The reference operates on dense, unpaged per-request histories and shares no
code with the paged implementation, so it can validate the end-to-end layer.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.qsa.common import config as config_lib


def _rms_norm(x: jax.Array, weight: jax.Array | None, eps: float) -> jax.Array:
  y = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
  return y if weight is None else y * weight.astype(jnp.float32)


def _rope(
    x: jax.Array, positions: jax.Array, rope_dim: int, theta: float
) -> jax.Array:
  """Rotate-half RoPE over the leading `rope_dim` channels."""
  if rope_dim == 0:
    return x
  half = rope_dim // 2
  freqs = 1.0 / (theta ** (jnp.arange(half, dtype=jnp.float32) * 2 / rope_dim))
  angles = positions.astype(jnp.float32)[..., None] * freqs
  cos, sin = jnp.cos(angles), jnp.sin(angles)
  x1, x2 = x[..., :half], x[..., half:rope_dim]
  return jnp.concatenate(
      [x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rope_dim:]], axis=-1
  )


def compressed_keys(
    seq_index_k: jax.Array,
    *,
    config: config_lib.QsaConfig,
    norm_weight: jax.Array | None = None,
) -> jax.Array:
  """Returns `[num_seqs, max_len // cr, index_head_dim]` block keys.

  Keys are rounded to bfloat16, matching their storage precision.

  Args:
    seq_index_k: `[num_seqs, max_len, index_head_dim]` raw indexer keys.
    config: Static `QsaConfig`.
    norm_weight: Optional `[index_head_dim]` RMSNorm weight. `None` applies
      no weight.

  Returns:
    Float32 `[num_seqs, max_len // cr, index_head_dim]` keys of every complete
    block, `rope(rms_norm(mean(raw)), b * cr)`, rounded to bfloat16.
  """
  cr = config.compress_ratio
  num_seqs, max_len, dim = seq_index_k.shape
  num_blocks = max_len // cr
  raw = seq_index_k[:, : num_blocks * cr].astype(jnp.bfloat16)
  raw = raw.astype(jnp.float32).reshape(num_seqs, num_blocks, cr, dim)
  pooled = jnp.mean(raw, axis=2)
  normed = _rms_norm(pooled, norm_weight, config.norm_eps)
  starts = jnp.arange(num_blocks, dtype=jnp.int32) * cr
  keys = _rope(normed, starts, config.rope_dim, config.rope_theta)
  return keys.astype(jnp.bfloat16).astype(jnp.float32)


def expected_index_pool(
    seq_index_k: jax.typing.ArrayLike,
    seq_lens: jax.typing.ArrayLike,
    index_block_tables: jax.typing.ArrayLike,
    *,
    num_index_pages: int,
    blocks_per_page: int,
    config: config_lib.QsaConfig,
    norm_weight: jax.Array | None = None,
) -> jax.Array:
  """Expected `[num_index_pages, blocks_per_page, dim]` compressed keys.

  Builds, from dense histories, the compressed key of every completed block at
  `[index_block_tables[seq, b // blocks_per_page], b % blocks_per_page]`.
  Unwritten entries are zero. This is a host-side test helper; `seq_lens` and
  `index_block_tables` must be concrete.

  Args:
    seq_index_k: `[num_seqs, max_len, index_head_dim]` raw indexer keys.
    seq_lens: `int32[num_seqs]` number of written tokens per request.
    index_block_tables: `int32[num_seqs, index_pages_per_seq]` index page
      tables.
    num_index_pages: Number of pages in the index pool.
    blocks_per_page: Compressed keys per index page.
    config: Static `QsaConfig`.
    norm_weight: Optional `[index_head_dim]` RMSNorm weight. `None` applies no
      weight.

  Returns:
    Float32 keys (bfloat16-rounded values). Compare against
    `index_pool.reshape(num_index_pages, blocks_per_page, -1)`.
  """
  cr = config.compress_ratio
  pool = jnp.zeros(
      (num_index_pages, blocks_per_page, config.index_head_dim), jnp.float32
  )
  block_keys = compressed_keys(
      jnp.asarray(seq_index_k), config=config, norm_weight=norm_weight
  )
  tables = np.asarray(index_block_tables)
  for seq, length in enumerate(np.asarray(seq_lens)):
    blocks = np.arange(length // cr)
    pool = pool.at[
        tables[seq, blocks // blocks_per_page], blocks % blocks_per_page
    ].set(block_keys[seq, : length // cr])
  return pool


def expected_raw_ring(
    seq_index_k: jax.typing.ArrayLike,
    seq_lens: jax.typing.ArrayLike,
    raw_ring_indices: jax.typing.ArrayLike,
    *,
    num_ring_slots: int,
    ring_size: int,
) -> jax.Array:
  """Expected `[num_ring_slots, ring_size, dim]` raw-key ring.

  Request `seq` stores the raw keys of its last `min(len, ring_size)`
  positions `p` at `[raw_ring_indices[seq], p % ring_size]`; other entries are
  zero. This is a host-side test helper; `seq_lens` and `raw_ring_indices`
  must be concrete.

  Args:
    seq_index_k: `[num_seqs, max_len, index_head_dim]` raw indexer keys.
    seq_lens: `int32[num_seqs]` number of written tokens per request.
    raw_ring_indices: `int32[num_seqs]` ring slot per request; out-of-range
      slots are skipped.
    num_ring_slots: Number of ring slots.
    ring_size: Raw keys per ring slot.

  Returns:
    Float32 raw keys (bfloat16-rounded values).
  """
  raw = jnp.asarray(seq_index_k).astype(jnp.bfloat16).astype(jnp.float32)
  ring = jnp.zeros((num_ring_slots, ring_size, raw.shape[-1]), jnp.float32)
  slots = np.asarray(raw_ring_indices)
  for seq, length in enumerate(np.asarray(seq_lens)):
    if not 0 <= slots[seq] < num_ring_slots:
      continue
    pos = np.arange(max(length - ring_size, 0), length)
    ring = ring.at[slots[seq], pos % ring_size].set(raw[seq, pos])
  return ring


def _attend_one_token(
    args: tuple[jax.Array, ...],
    *,
    seq_k: jax.Array,
    seq_v: jax.Array,
    block_keys: jax.Array,
    config: config_lib.QsaConfig,
    index_q_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Selects blocks for one query token and attends over them."""
  q_row, index_q_row, w_row, req, pos, valid = args
  cr = config.compress_ratio
  topk = config.topk_blocks
  num_blocks = block_keys.shape[1]
  max_len = seq_k.shape[1]
  length = pos + 1
  complete = length // cr

  # Block scoring with ReLU-weighted heads; lowest block ID wins ties.
  q_rot = _rope(index_q_row, pos, config.rope_dim, config.rope_theta)
  if index_q_dtype is not None:
    q_rot = q_rot.astype(index_q_dtype).astype(jnp.float32)
  logits = jnp.einsum(
      "hd,gd->hg",
      q_rot,
      block_keys[req],
      precision=jax.lax.Precision.HIGHEST,
  )
  scores = jnp.sum(jnp.maximum(logits, 0.0) * w_row[:, None], axis=0)
  block_ids = jnp.arange(num_blocks, dtype=jnp.int32)
  visible = block_ids < complete
  scores = jnp.where(visible, scores, -jnp.inf)
  order = jnp.argsort(-scores, stable=True)[: min(topk, num_blocks)]
  topk_mask = jnp.zeros((num_blocks,), jnp.bool_).at[order].set(True)
  selected = jnp.where(complete <= topk, visible, topk_mask & visible)

  # KV mask: selected completed blocks plus the open tail block.
  kv_pos = jnp.arange(max_len, dtype=jnp.int32)
  if num_blocks == 0:
    # Histories shorter than one block have no completed blocks to select.
    in_selected = jnp.zeros((max_len,), jnp.bool_)
  else:
    kv_block = jnp.minimum(kv_pos // cr, num_blocks - 1)
    in_selected = (kv_pos < complete * cr) & selected[kv_block]
  in_tail = (kv_pos >= complete * cr) & (kv_pos < length)
  kv_mask = in_selected | in_tail

  group = config.num_q_heads // config.num_kv_heads
  k = jnp.repeat(seq_k[req], group, axis=1)  # [max_len, num_q_heads, dim]
  v = jnp.repeat(seq_v[req], group, axis=1)
  logits = jnp.einsum(
      "hd,lhd->hl", q_row, k, precision=jax.lax.Precision.HIGHEST
  )
  logits = jnp.where(kv_mask[None, :], logits * config.sm_scale, -jnp.inf)
  probs = jax.nn.softmax(logits, axis=-1)
  out = jnp.einsum("hl,lhd->hd", probs, v, precision=jax.lax.Precision.HIGHEST)
  return jnp.where(valid, out, 0.0)


def qsa_reference(
    q: jax.Array,
    index_q: jax.Array,
    seq_k: jax.Array,
    seq_v: jax.Array,
    seq_index_k: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: int | None = None,
    index_weights: jax.Array | None = None,
    index_norm_weight: jax.Array | None = None,
    *,
    config: config_lib.QsaConfig,
    index_q_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Float32 reference of `qsa_attention`'s output.

  Args:
    q: `[num_tokens, num_q_heads, head_dim]` attention queries.
    index_q: `[num_tokens, index_num_heads, index_head_dim]` indexer queries.
    seq_k: `[max_num_seqs, max_len, num_kv_heads, head_dim]` full key history
      of each request, including this step's tokens (dequantized for 8-bit
      caches).
    seq_v: `[max_num_seqs, max_len, num_kv_heads, head_dim]` value history.
    seq_index_k: `[max_num_seqs, max_len, index_head_dim]` raw indexer keys.
    seq_lens: `int32[max_num_seqs]` total length of each request.
    query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths. Entries
      past `num_seqs` are ignored.
    num_seqs: Number of active requests. `None` uses `max_num_seqs`.
    index_weights: Optional `[num_tokens, index_num_heads]` indexer weights.
      `None` uses `config.default_index_scale` for every head.
    index_norm_weight: Optional `[index_head_dim]` RMSNorm weight. `None`
      applies no weight.
    config: Static `QsaConfig`.
    index_q_dtype: Optional dtype to round rotated `index_q` to before scoring
      (matching kernels that cast `q_rot` before the dot product). `None` keeps
      float32 precision.

  Returns:
    Float32 `[num_tokens, num_q_heads, head_dim]` output (zero for padding).
  """
  num_tokens = q.shape[0]
  max_num_seqs = seq_lens.shape[0]
  if num_seqs is None:
    num_seqs = max_num_seqs
  token_idx = jnp.arange(num_tokens, dtype=jnp.int32)
  # Slots `>= num_seqs` may be zero-padded; clamp their ends to the last
  # active end so the boundaries stay sorted and never match a real token.
  seq_ends = jnp.where(
      jnp.arange(max_num_seqs) < num_seqs,
      query_start_loc[1:],
      query_start_loc[num_seqs],
  )
  req = jnp.searchsorted(seq_ends, token_idx, side="right")
  req = jnp.minimum(req, max_num_seqs - 1).astype(jnp.int32)
  valid = token_idx < query_start_loc[num_seqs]
  q_lens = query_start_loc[1:] - query_start_loc[:-1]
  pos = seq_lens[req] - q_lens[req] + token_idx - query_start_loc[req]
  pos = jnp.where(valid, pos, 0)
  if index_weights is None:
    index_weights = jnp.full(
        (num_tokens, config.index_num_heads), config.default_index_scale
    )

  block_keys = compressed_keys(
      seq_index_k, config=config, norm_weight=index_norm_weight
  )
  fn = functools.partial(
      _attend_one_token,
      seq_k=seq_k.astype(jnp.float32),
      seq_v=seq_v.astype(jnp.float32),
      block_keys=block_keys,
      config=config,
      index_q_dtype=index_q_dtype,
  )
  return jax.lax.map(
      fn,
      (
          q.astype(jnp.float32),
          index_q.astype(jnp.float32),
          index_weights.astype(jnp.float32),
          req,
          pos,
          valid,
      ),
      batch_size=16,
  )
