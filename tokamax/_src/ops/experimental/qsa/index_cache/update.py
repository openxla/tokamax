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
"""Paged indexer-key cache: RoPE, RMSNorm, block pooling, and cache updates.

The indexer cache has two parts:

* `index_pool`: compressed keys, `bfloat16[num_index_pages,
  blocks_per_page // 2, 2, index_head_dim]`. This is the `HEAD_ALONG_SUBLANE`
  bfloat16 packing of `blocks_per_page` keys per page, so block `b` of a page
  lives at `[page, b // 2, b % 2]` and a fused indexer can read the pool as is.
  Pages are addressed through block tables of logical index pages (the main
  KV block tables when `blocks_per_page == page_size // compress_ratio`).
* `raw_ring`: recent raw keys, `bfloat16[num_ring_slots, ring_size,
  index_head_dim]`. Each request owns one ring slot and stores the raw key of
  position `p` at `p % ring_size`. Only the raw keys of a still-open block are
  ever read back, so `ring_size` only needs to be a multiple of
  `compress_ratio` that covers the open block plus any speculative tokens that
  may later be rejected (e.g. `compress_ratio` without speculation, or
  `2 * compress_ratio` for up to `compress_ratio - 1` draft tokens).

The compressed key of block `b` is
`rope(rms_norm(mean(raw[b * cr:(b + 1) * cr])), position=b * cr)`.
"""

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.page_table import virtual_pages


def rms_norm(
    x: jax.Array, weight: jax.Array | None = None, *, eps: float
) -> jax.Array:
  """Float32 RMSNorm over the last axis: `x * rsqrt(mean(x^2) + eps) * w`.

  Args:
    x: `[..., dim]` input.
    weight: Optional `[dim]` multiplicative weight. `None` applies no weight.
    eps: Epsilon added to the mean square.

  Returns:
    Float32 array with the shape of `x`. An all-zero row stays zero.
  """
  x = x.astype(jnp.float32)
  y = x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)
  if weight is not None:
    y = y * weight.astype(jnp.float32)
  return y


def apply_rope(
    x: jax.Array, positions: jax.Array, *, rope_dim: int, theta: float
) -> jax.Array:
  """Applies rotate-half RoPE to the leading `rope_dim` channels in float32.

  Args:
    x: `[..., dim]` input.
    positions: Integer positions broadcastable to `x.shape[:-1]`.
    rope_dim: Number of leading channels to rotate (`0` is a no-op).
    theta: RoPE base frequency.

  Returns:
    Float32 array with the same shape as `x`.
  """
  x = x.astype(jnp.float32)
  if rope_dim == 0:
    return x
  half = rope_dim // 2
  inv_freq = 1.0 / (
      theta ** (jnp.arange(half, dtype=jnp.float32) * 2.0 / rope_dim)
  )
  angles = positions.astype(jnp.float32)[..., None] * inv_freq
  cos, sin = jnp.cos(angles), jnp.sin(angles)
  x1, x2, rest = x[..., :half], x[..., half:rope_dim], x[..., rope_dim:]
  return jnp.concatenate(
      [x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1
  )


@jax.named_scope("compress_block")
def compress_block(
    raw_keys: jax.Array,
    block_start: jax.Array,
    *,
    config: config_lib.QsaConfig,
    norm_weight: jax.Array | None = None,
) -> jax.Array:
  """Pools `compress_ratio` raw keys into one compressed key.

  Args:
    raw_keys: `[..., compress_ratio, index_head_dim]` raw indexer keys.
    block_start: `int32[...]` position of the first token of each block.
    config: Static `QsaConfig`.
    norm_weight: Optional `[index_head_dim]` RMSNorm weight. `None` applies
      no weight.

  Returns:
    Float32 `[..., index_head_dim]` compressed keys:
    `rope(rms_norm(mean(raw_keys)), block_start)`.
  """
  pooled = jnp.mean(raw_keys.astype(jnp.float32), axis=-2)
  normed = rms_norm(pooled, norm_weight, eps=config.norm_eps)
  return apply_rope(
      normed, block_start, rope_dim=config.rope_dim, theta=config.rope_theta
  )


def index_pool_shape(
    num_pages: int, blocks_per_page: int, index_head_dim: int
) -> tuple[int, int, int, int]:
  """Returns the compressed-key pool shape for `blocks_per_page` keys/page.

  Args:
    num_pages: Number of index pool pages (`> 0`).
    blocks_per_page: Compressed keys per page (positive and even).
    index_head_dim: Indexer head dimension.

  Returns:
    `(num_pages, blocks_per_page // 2, 2, index_head_dim)`.

  Raises:
    ValueError: If `num_pages <= 0` or `blocks_per_page` is not a positive
      even number.
  """
  if num_pages <= 0:
    raise ValueError(f"Expected num_pages > 0, got {num_pages=}.")
  if blocks_per_page <= 0 or blocks_per_page % 2 != 0:
    raise ValueError(
        f"Expected a positive even blocks_per_page, got {blocks_per_page=}."
    )
  return (num_pages, blocks_per_page // 2, 2, index_head_dim)


def validate_index_pool(
    index_pool: jax.Array, *, config: config_lib.QsaConfig
) -> None:
  """Requires a non-empty `bfloat16[pages, blocks // 2, 2, dim]` pool.

  Args:
    index_pool: Compressed-key pool.
    config: Static `QsaConfig`.

  Raises:
    ValueError: If the shape or dtype is invalid.
  """
  config.validate_index_pool(index_pool)


def validate_raw_ring(
    raw_ring: jax.Array, *, config: config_lib.QsaConfig
) -> None:
  """Requires a non-empty `bfloat16[slots, ring_size, dim]` raw-key ring.

  Args:
    raw_ring: Raw-key ring.
    config: Static `QsaConfig`.

  Raises:
    ValueError: If the shape or dtype is invalid, or `ring_size` is not a
      positive multiple of `compress_ratio`.
  """
  config.validate_raw_ring(raw_ring)


def compressed_key_pages(
    index_pool: jax.Array, *, config: config_lib.QsaConfig
) -> jax.Array:
  """Views `index_pool` as `[num_index_pages, blocks_per_page, dim]` keys.

  Args:
    index_pool: Compressed-key pool.
    config: Static `QsaConfig`.

  Returns:
    bfloat16 keys, where `[page, b]` is block `b` of `page`.
  """
  validate_index_pool(index_pool, config=config)
  num_pages, packed_slots = index_pool.shape[:2]
  return index_pool.reshape(num_pages, 2 * packed_slots, config.index_head_dim)


def gather_compressed_keys(
    index_pool: jax.Array,
    req_tables: jax.Array,
    *,
    config: config_lib.QsaConfig,
) -> jax.Array:
  """Gathers the compressed keys of the pages referenced by `req_tables`.

  Reads only the referenced pages. Negative or out-of-range page IDs are
  clamped to `[0, num_index_pages - 1]`; callers mask the blocks of invalid or
  unallocated pages separately.

  Args:
    index_pool: Compressed-key pool.
    req_tables: `int32[..., index_pages_per_seq]` index page tables.
    config: Static `QsaConfig`.

  Returns:
    bfloat16 `[..., index_pages_per_seq * blocks_per_page, index_head_dim]`,
    where entry `b` is the compressed key of logical block `b`. Entries of
    blocks that are not complete yet are unspecified.
  """
  validate_index_pool(index_pool, config=config)
  pages = index_pool[jnp.clip(req_tables, 0, index_pool.shape[0] - 1)]
  return pages.reshape(*req_tables.shape[:-1], -1, config.index_head_dim)


def _ring_slots(
    tokens: batch_lib.TokenMetadata,
    raw_ring_indices: jax.Array | None,
    *,
    num_seqs: int,
) -> jax.Array:
  """Returns each token's ring slot (its request's slot).

  Args:
    tokens: Per-token metadata.
    raw_ring_indices: Optional `int32[num_seqs]` ring slot of each request.
      `None` uses slot `r` for request `r`.
    num_seqs: Number of request slots.

  Returns:
    `int32[num_tokens]` ring slots; `-1` for out-of-range request IDs, so their
    ring reads and writes are dropped downstream.
  """
  in_bounds = (tokens.req_ids >= 0) & (tokens.req_ids < num_seqs)
  if raw_ring_indices is None:
    return jnp.where(in_bounds, tokens.req_ids, -1)
  slots = raw_ring_indices[jnp.clip(tokens.req_ids, 0, num_seqs - 1)]
  return jnp.where(in_bounds, slots, -1)


def _raw_groups(
    raw_k: jax.Array,
    raw_ring: jax.Array,
    tokens: batch_lib.TokenMetadata,
    ring_slots: jax.Array,
    compress_ratio: int,
) -> tuple[jax.Array, jax.Array]:
  """Collects the `compress_ratio` raw keys ending at each token.

  Keys written earlier in this step are taken from `raw_k`; older keys from
  the token's ring slot, which still holds them because the ring is only
  updated after this read.

  Args:
    raw_k: bfloat16 `[num_tokens, dim]` raw keys of this step.
    raw_ring: Raw-key ring before this step's writes.
    tokens: Per-token metadata.
    ring_slots: `int32[num_tokens]` ring slot of each token.
    compress_ratio: Tokens per block.

  Returns:
    `(groups, needs_ring)`: bfloat16 `[num_tokens, compress_ratio, dim]` raw
    keys of positions `pos - compress_ratio + 1 .. pos` (unspecified for
    incomplete groups), and `bool[num_tokens]` whether any of them comes from
    the ring rather than this step.
  """
  if compress_ratio == 1:
    return raw_k[:, None, :], jnp.zeros((raw_k.shape[0],), jnp.bool_)
  num_ring_slots, ring_size = raw_ring.shape[:2]
  num_tokens = raw_k.shape[0]
  pad = compress_ratio - 1

  def previous(x: jax.Array, fill) -> jax.Array:
    # `[num_tokens, compress_ratio - 1, ...]` values of rows `t - back` for
    # `back = compress_ratio - 1, ..., 1`, via static slices (no gathers).
    padded = jnp.pad(
        x, ((pad, 0),) + ((0, 0),) * (x.ndim - 1), constant_values=fill
    )
    return jnp.stack(
        [
            padded[pad - back : pad - back + num_tokens]
            for back in range(pad, 0, -1)
        ],
        axis=1,
    )

  prev_valid = previous(tokens.valid, False)
  prev_req = previous(tokens.req_ids, -1)
  prev_raw_k = previous(raw_k, 0)
  in_step = prev_valid & (prev_req == tokens.req_ids[:, None])
  # The token's own key (`back == 0`) always comes from `raw_k`; only the
  # `compress_ratio - 1` earlier positions may come from the ring.
  back_prev = jnp.arange(pad, 0, -1, dtype=jnp.int32)
  ring_rows = raw_ring[
      jnp.clip(ring_slots, 0, num_ring_slots - 1)[:, None],
      (tokens.positions[:, None] - back_prev[None, :]) % ring_size,
  ]
  prev_keys = jnp.where(in_step[..., None], prev_raw_k, ring_rows)
  groups = jnp.concatenate([prev_keys, raw_k[:, None, :]], axis=1)
  return groups, ~jnp.all(in_step, axis=1)


def _write_ring(
    raw_ring: jax.Array,
    raw_k: jax.Array,
    tokens: batch_lib.TokenMetadata,
    ring_slots: jax.Array,
) -> jax.Array:
  """Writes the last `ring_size` raw keys of each request into its ring slot.

  Only a request's last `ring_size` tokens of this step are written, so the
  writes never collide. Writes to slots outside `[0, num_ring_slots)` drop.

  Args:
    raw_ring: Raw-key ring.
    raw_k: bfloat16 `[num_tokens, dim]` raw keys of this step.
    tokens: Per-token metadata.
    ring_slots: `int32[num_tokens]` ring slot of each token.

  Returns:
    The updated `raw_ring`.
  """
  num_ring_slots, ring_size = raw_ring.shape[:2]
  num_tokens = raw_k.shape[0]
  if ring_size >= num_tokens:
    in_tail = jnp.ones((num_tokens,), jnp.bool_)
  else:
    # Row `t + ring_size` (static shift, no gather) ends `t`'s tail when it
    # is padding or belongs to another request.
    next_valid = jnp.pad(
        tokens.valid[ring_size:], (0, ring_size), constant_values=False
    )
    next_req = jnp.pad(
        tokens.req_ids[ring_size:], (0, ring_size), constant_values=-1
    )
    in_tail = ~next_valid | (next_req != tokens.req_ids)
  write = (
      tokens.valid
      & (tokens.positions >= 0)
      & in_tail
      & (ring_slots >= 0)
      & (ring_slots < num_ring_slots)
  )
  write_slots = jnp.where(write, ring_slots, num_ring_slots)
  return raw_ring.at[write_slots, tokens.positions % ring_size].set(
      raw_k, mode="drop"
  )


@jax.named_scope("update_index_pool")
def update_index_pool(
    index_pool: jax.Array,
    raw_ring: jax.Array,
    index_k: jax.Array,
    block_tables: jax.Array,
    tokens: batch_lib.TokenMetadata,
    *,
    config: config_lib.QsaConfig,
    raw_ring_indices: jax.Array | None = None,
    norm_weight: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Writes this step's completed compressed keys and recent raw keys.

  Every valid token that completes a block (`(pos + 1) % compress_ratio == 0`)
  pools the block's raw keys, taken from this step's `index_k` or, for
  positions written in earlier steps, from its ring slot, and writes the
  compressed key to `index_pool`. Only then are the last `ring_size` raw keys
  of each request written to its ring slot. All writes are O(num_tokens)
  scatters; invalid tokens and out-of-range pages or ring slots are dropped.
  A block that needs earlier-step keys from an out-of-range ring slot is not
  written (rather than pooling another slot's keys).

  With speculative decoding, keys of rejected tokens may land in the ring and
  in `index_pool`; the next step rewrites those positions before they are
  read, so no rollback is needed as long as `ring_size` covers the open block
  plus the speculative tokens.

  Args:
    index_pool: Compressed-key pool `bfloat16[num_index_pages, blocks_per_page
      // 2, 2, index_head_dim]`.
    raw_ring: Raw-key ring `bfloat16[num_ring_slots, ring_size,
      index_head_dim]`.
    index_k: `[num_tokens, index_head_dim]` raw indexer keys of this step.
    block_tables: `int32[num_seqs, index_pages_per_seq]` index page tables.
    tokens: Per-token metadata of this step.
    config: Static `QsaConfig`.
    raw_ring_indices: Optional `int32[num_seqs]` ring slot of each request.
      `None` uses slot `r` for request `r`.
    norm_weight: Optional `[index_head_dim]` RMSNorm weight of pooled keys.
      `None` applies no weight.

  Returns:
    `(index_pool, raw_ring)`, updated.

  Raises:
    ValueError: If `index_pool`, `raw_ring`, or `raw_ring_indices` has an
      invalid shape or dtype.
  """
  validate_index_pool(index_pool, config=config)
  validate_raw_ring(raw_ring, config=config)
  compress_ratio = config.compress_ratio
  num_index_pages, packed_slots = index_pool.shape[:2]
  raw_k = index_k.astype(jnp.bfloat16)
  num_seqs = block_tables.shape[0]
  if raw_ring_indices is not None and (
      raw_ring_indices.shape != (num_seqs,)
      or raw_ring_indices.dtype != jnp.int32
  ):
    raise ValueError(
        f"Expected int32 raw_ring_indices of shape ({num_seqs},), got"
        f" {raw_ring_indices.dtype}{list(raw_ring_indices.shape)}."
    )
  ring_slots = _ring_slots(tokens, raw_ring_indices, num_seqs=num_seqs)

  # Read every closing token's raw group before the ring is updated.
  groups, needs_ring = _raw_groups(
      raw_k, raw_ring, tokens, ring_slots, compress_ratio
  )
  ring_in_bounds = (ring_slots >= 0) & (ring_slots < raw_ring.shape[0])
  closes = (
      tokens.valid
      & ((tokens.positions + 1) % compress_ratio == 0)
      # Blocks that straddle steps need a valid ring slot for earlier keys.
      & (ring_in_bounds | ~needs_ring)
  )
  compressed = compress_block(
      groups,
      tokens.positions + 1 - compress_ratio,
      config=config,
      norm_weight=norm_weight,
  ).astype(jnp.bfloat16)
  pages, slots = virtual_pages.physical_slots(
      block_tables,
      tokens.req_ids,
      tokens.positions // compress_ratio,
      closes,
      page_size=2 * packed_slots,
      num_pages=num_index_pages,
  )
  index_pool = index_pool.at[pages, slots // 2, slots % 2].set(
      compressed, mode="drop"
  )
  raw_ring = _write_ring(raw_ring, raw_k, tokens, ring_slots)
  return index_pool, raw_ring
