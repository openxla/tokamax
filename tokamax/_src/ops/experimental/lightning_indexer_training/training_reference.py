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
"""Pure JAX reference for unpaged (training) Lightning Indexer scores."""

import jax
from jax import lax
import jax.numpy as jnp


def default_q_positions(batch: int, q_len: int, kv_len: int) -> jax.Array:
  """Positions of `q_len` queries that are the last tokens of `kv_len` keys."""
  pos = jnp.arange(q_len, dtype=jnp.int32) + (kv_len - q_len)
  return jnp.broadcast_to(pos, (batch, q_len))


def canonicalize_side_inputs(
    batch: int,
    q_len: int,
    kv_len: int,
    q_positions: jax.Array | None,
    q_segment_ids: jax.Array | None,
    kv_segment_ids: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Fills in default positions and segment ids (all in one segment)."""
  if q_positions is None:
    q_positions = default_q_positions(batch, q_len, kv_len)
  if q_segment_ids is None:
    q_segment_ids = jnp.zeros((batch, q_len), jnp.int32)
  if kv_segment_ids is None:
    kv_segment_ids = jnp.zeros((batch, kv_len), jnp.int32)
  return (
      q_positions.astype(jnp.int32),
      q_segment_ids.astype(jnp.int32),
      kv_segment_ids.astype(jnp.int32),
  )


def visibility_mask(
    q_positions: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    *,
    causal: bool,
) -> jax.Array:
  """Returns bool `[B, T, S]`: same segment and, if causal, key <= query."""
  vis = q_segment_ids[:, :, None] == kv_segment_ids[:, None, :]
  if causal:
    kv_pos = jnp.arange(kv_segment_ids.shape[1], dtype=jnp.int32)
    vis = vis & (kv_pos[None, None, :] <= q_positions[:, :, None])
  return vis


@jax.custom_jvp
def _positive_zero(x: jax.Array) -> jax.Array:
  """Canonicalizes `-0.0` to `+0.0` while preserving identity gradients."""
  return jnp.where(x == 0.0, jnp.zeros_like(x), x)


@_positive_zero.defjvp
def _positive_zero_jvp(primals, tangents):
  (x,) = primals
  (dx,) = tangents
  return _positive_zero(x), dx


def indexer_scores(
    q: jax.Array,
    weights: jax.Array,
    k: jax.Array,
    *,
    q_positions: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    causal: bool = True,
    mask_value: float = -jnp.inf,
) -> jax.Array:
  """Unpaged Lightning Indexer scores.

  `scores[b, t, s] = sum_h weights[b, t, h] * relu(q[b, t, h] . k[b, s])` for
  visible pairs and `mask_value` elsewhere. Float32 inputs use float32
  (`HIGHEST`) matmuls; other dtypes use their native MXU precision with float32
  accumulation. Zero scores are stored as `+0.0`.

  Args:
    q: `[B, T, H, D]` indexer queries.
    weights: `[B, T, H]` per-head weights.
    k: `[B, S, D]` indexer keys, one head shared by all query heads.
    q_positions: `[B, T]` key-space position of each query. Defaults to the
      last `T` of `S` positions.
    q_segment_ids: `[B, T]` segment of each query. Defaults to one segment.
    kv_segment_ids: `[B, S]` segment of each key. Defaults to one segment.
    causal: Mask keys after the query position.
    mask_value: Score of pairs that are not visible.

  Returns:
    Float32 scores of shape `[B, T, S]`.
  """
  b, t, _, _ = q.shape
  s = k.shape[1]
  q_positions, q_segment_ids, kv_segment_ids = canonicalize_side_inputs(
      b, t, s, q_positions, q_segment_ids, kv_segment_ids
  )
  all_f32 = q.dtype == jnp.float32 and k.dtype == jnp.float32
  precision = lax.Precision.HIGHEST if all_f32 else lax.Precision.DEFAULT

  # Recomputed in the backward pass so autodiff keeps no `[H, B, T, S]` tensor.
  @jax.checkpoint
  def head_scores(q_h, w_h):  # [B, T, D], [B, T]
    g = jnp.einsum(
        "btd,bsd->bts",
        q_h,
        k,
        preferred_element_type=jnp.float32,
        precision=precision,
    )
    return w_h.astype(jnp.float32)[..., None] * jax.nn.relu(g)

  def head(acc, xs):
    return acc + head_scores(*xs), None

  init = jnp.zeros((b, t, s), jnp.float32)
  scores, _ = lax.scan(
      head, init, (jnp.moveaxis(q, 2, 0), jnp.moveaxis(weights, 2, 0))
  )
  scores = _positive_zero(scores)
  vis = visibility_mask(
      q_positions, q_segment_ids, kv_segment_ids, causal=causal
  )
  return jnp.where(vis, scores, mask_value)


def select_topk(scores: jax.Array, k: int) -> jax.Array:
  """Exact top-k key indices per row with a deterministic tie-break.

  A row selects every key whose score is above its k-th largest score, then
  the keys tied with the k-th score in ascending key order. Keys scored `-inf`
  (or NaN) are never selected.

  Args:
    scores: `[..., S]` float scores; masked keys are `-inf`.
    k: Number of keys to select per row.

  Returns:
    int32 `[..., k]` selected key indices in ascending order, with `-1` after
    the last selected key when fewer than `k` keys are selectable.
  """
  s = scores.shape[-1]
  if s < k:
    pad = [(0, 0)] * (scores.ndim - 1) + [(0, k - s)]
    scores = jnp.pad(scores, pad, constant_values=-jnp.inf)
    s = k
  selectable = scores > -jnp.inf
  scores = jnp.where(selectable, scores, -jnp.inf)
  kth = lax.top_k(scores, k)[0][..., -1:]
  above = selectable & (scores > kth)
  tied = selectable & (scores == kth)
  need = k - jnp.sum(above, axis=-1, keepdims=True, dtype=jnp.int32)
  rank = jnp.cumsum(tied, axis=-1, dtype=jnp.int32)
  selected = above | (tied & (rank <= need))
  key = jnp.where(selected, jnp.arange(s, dtype=jnp.int32), s)
  idx = -lax.top_k(-key, k)[0]
  return jnp.where(idx < s, idx, -1).astype(jnp.int32)
