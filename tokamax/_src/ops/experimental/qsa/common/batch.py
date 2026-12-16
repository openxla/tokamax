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
"""Maps ragged batch metadata to per-token request IDs and positions."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class TokenMetadata(NamedTuple):
  """Per-token view of a ragged batch.

  Attributes:
    req_ids: `int32[num_tokens]` request index of each row (`0` for padding).
    positions: `int32[num_tokens]` absolute position of each row within its
      request (`-1` for padding).
    valid: `bool[num_tokens]` whether a row holds a real token.
    num_active: `int32[]` number of real rows. Real rows always form the
      contiguous prefix `[0, num_active)`.
  """

  req_ids: jax.Array
  positions: jax.Array
  valid: jax.Array
  num_active: jax.Array

  @property
  def query_lengths(self) -> jax.Array:
    """`int32[num_tokens]` causal length `position + 1` (`0` for padding)."""
    return jnp.where(self.valid, self.positions + 1, 0)


def reshape_block_tables(block_tables: jax.Array, num_seqs: int) -> jax.Array:
  """Reshapes 1D or 2D `block_tables` to `[num_seqs, pages_per_seq]`."""
  if block_tables.ndim == 2:
    return block_tables
  return block_tables.reshape(num_seqs, -1)


@jax.named_scope("token_metadata")
def token_metadata(
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    num_tokens: int,
    num_seqs: jax.Array | int | None = None,
) -> TokenMetadata:
  """Computes per-token request IDs and positions of a ragged batch.

  Args:
    query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths. Entries
      past `num_seqs` are ignored and may hold arbitrary (e.g. zero) padding.
    seq_lens: `int32[max_num_seqs]` total KV length of each request, including
      this step's tokens.
    num_tokens: Number of rows in the token-major inputs (including padding).
    num_seqs: Number of active requests. Defaults to `max_num_seqs`.

  Returns:
    A `TokenMetadata`.
  """
  max_num_seqs = seq_lens.shape[0]
  if num_seqs is None:
    num_seqs = max_num_seqs
  # Out-of-range counts (static or dynamic) are clamped so indexing stays in
  # bounds and real rows never exceed `num_tokens`.
  num_seqs = jnp.clip(jnp.asarray(num_seqs, jnp.int32), 0, max_num_seqs)
  token_idx = jnp.arange(num_tokens, dtype=jnp.int32)
  # Slots `>= num_seqs` may be zero-padded; clamp their ends to the last active
  # end so the boundaries stay sorted and never match a real token.
  seq_ends = jnp.where(
      jnp.arange(max_num_seqs, dtype=jnp.int32) < num_seqs,
      query_start_loc[1:],
      query_start_loc[num_seqs],
  )
  req_ids = jnp.searchsorted(seq_ends, token_idx, side="right").astype(
      jnp.int32
  )
  req_ids = jnp.minimum(req_ids, max_num_seqs - 1)
  num_active = jnp.clip(query_start_loc[num_seqs], 0, num_tokens).astype(
      jnp.int32
  )
  valid = token_idx < num_active
  # `seq_lens[r] - q_len[r]` tokens precede this step's tokens of request `r`.
  positions = seq_lens[req_ids] - query_start_loc[req_ids + 1] + token_idx
  return TokenMetadata(
      req_ids=jnp.where(valid, req_ids, 0),
      positions=jnp.where(valid, positions, -1),
      valid=valid,
      num_active=num_active,
  )


class GroupMetadata(NamedTuple):
  """Per-group view of a ragged batch split into chunks of at most `BQ` tokens.

  Every active request is partitioned into consecutive chunks of at most `BQ`
  tokens without reordering `q`, so group `g` holds token rows `[cu_q_lens[g],
  cu_q_lens[g + 1])`. Active groups form the contiguous prefix `[0,
  num_active)`.

  Attributes:
    req_ids: `int32[max_groups]` request index of each group (`0` for padding).
    first_positions: `int32[max_groups]` absolute KV position of query 0 of each
      group (`-1` for padding).
    q_lens: `int32[max_groups]` active query count in `[0, BQ]` (`0` for
      padding).
    cu_q_lens: `int32[max_groups + 1]` cumulative `q_lens` across groups.
    num_active: `int32[]` number of active groups.
    all_decode: `bool[]` whether every active request has `q_len <= 1`.
  """

  req_ids: jax.Array
  first_positions: jax.Array
  q_lens: jax.Array
  cu_q_lens: jax.Array
  num_active: jax.Array
  all_decode: jax.Array


def max_num_groups(num_tokens: int, max_num_seqs: int, group_size: int) -> int:
  """Returns the most groups a batch of `num_tokens` rows can split into."""
  if num_tokens <= 0 or max_num_seqs <= 0 or group_size <= 0:
    raise ValueError(
        "Expected positive num_tokens, max_num_seqs, and group_size, got"
        f" {num_tokens=}, {max_num_seqs=}, {group_size=}."
    )
  active_reqs = min(max_num_seqs, num_tokens)
  return active_reqs + (num_tokens - active_reqs) // group_size


@jax.named_scope("group_metadata")
def group_metadata(
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    num_tokens: int,
    num_seqs: jax.Array | int | None = None,
    *,
    group_size: int,
) -> GroupMetadata:
  """Splits active requests into consecutive chunks of at most `group_size`.

  Args:
    query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths. Entries
      past `num_seqs` are ignored.
    seq_lens: `int32[max_num_seqs]` total KV length of each request, including
      this step's tokens.
    num_tokens: Number of rows in the token-major inputs (including padding).
    num_seqs: Number of active requests. Defaults to `max_num_seqs`.
    group_size: Maximum consecutive tokens grouped from one request.

  Returns:
    A `GroupMetadata` of static width `max_num_groups(num_tokens, max_num_seqs,
    group_size)`.
  """
  max_num_seqs = seq_lens.shape[0]
  max_groups = max_num_groups(num_tokens, max_num_seqs, group_size)
  if num_seqs is None:
    num_seqs = max_num_seqs
  num_seqs = jnp.clip(jnp.asarray(num_seqs, jnp.int32), 0, max_num_seqs)

  req_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
  active_req = req_idx < num_seqs
  req_starts = jnp.where(
      active_req, jnp.clip(query_start_loc[:-1], 0, num_tokens), 0
  )
  req_ends = jnp.where(
      active_req, jnp.clip(query_start_loc[1:], 0, num_tokens), 0
  )
  req_q_lens = jnp.maximum(req_ends - req_starts, 0)
  all_decode = jnp.all(req_q_lens <= 1)

  req_groups = (req_q_lens + (group_size - 1)) // group_size
  group_ends = jnp.cumsum(req_groups, dtype=jnp.int32)
  group_starts = group_ends - req_groups
  num_active = jnp.minimum(group_ends[-1], max_groups).astype(jnp.int32)

  g_idx = jnp.arange(max_groups, dtype=jnp.int32)
  req_ids = jnp.searchsorted(group_ends, g_idx, side="right").astype(jnp.int32)
  req_ids = jnp.minimum(req_ids, max_num_seqs - 1)
  valid = g_idx < num_active
  offset = (g_idx - group_starts[req_ids]) * group_size

  q_lens = jnp.where(
      valid, jnp.minimum(group_size, req_q_lens[req_ids] - offset), 0
  )
  req_first_pos = (
      seq_lens[req_ids] - query_start_loc[req_ids + 1] + req_starts[req_ids]
  )
  first_positions = jnp.where(valid, req_first_pos + offset, -1)
  req_ids = jnp.where(valid, req_ids, 0)
  cu_q_lens = jnp.concatenate(
      [jnp.zeros((1,), jnp.int32), jnp.cumsum(q_lens, dtype=jnp.int32)]
  )
  return GroupMetadata(
      req_ids=req_ids,
      first_positions=first_positions,
      q_lens=q_lens,
      cu_q_lens=cu_q_lens,
      num_active=num_active,
      all_decode=all_decode,
  )
