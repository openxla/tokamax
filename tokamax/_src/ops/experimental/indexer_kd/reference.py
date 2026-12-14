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
"""Plain-JAX reference for the indexer knowledge-distillation (KD) losses."""

from collections.abc import Callable
import functools
import math

import jax
import jax.numpy as jnp

# Dimensions.
#   *B  leading batch dimensions
#   T   query tokens
#   S   key tokens
#   H   teacher (attention) heads
#   C   teacher query / latent width
#   J   student (indexer) heads
#   D   student head dim
#
# Teacher: P_t = sum_h softmax(q_abs[t, h] . latents) / (H + EPS) over the
# keys of query t (no gradient). Student: Q_t = softmax(score_t) over the same
# keys with score[t, s] = sum_j w[t, j] relu(qi[t, j] . k[s]). Loss per query:
# KL_t = sum_s P (log(P + EPS) - log(Q + EPS)).

EPS = 1e-8
_LOG_EPS = math.log(EPS)
# Finite, so a query without any visible key keeps finite gradients.
_MASK_VALUE = -1e30
_HIGHEST = jax.lax.Precision.HIGHEST
_DEFAULT_CHUNK_SIZE = 256


def kl_terms(p: jax.Array, logq: jax.Array) -> jax.Array:
  """Returns `p * (log(p + EPS) - log(q + EPS))` with `q = exp(logq)`."""
  # `logaddexp` avoids an exp / log round trip of q, which loses accuracy in
  # f32 when the KL is near zero.
  log_q_eps = jnp.logaddexp(jnp.minimum(logq, 0.0), _LOG_EPS)
  return p * (jnp.log(p + EPS) - log_q_eps)


def student_einsum(
    subscripts: str, x: jax.Array, y: jax.Array, *, fp32_scores: bool
) -> jax.Array:
  """Student matmul: f32 operands at HIGHEST precision if `fp32_scores`."""
  if fp32_scores:
    x, y = x.astype(jnp.float32), y.astype(jnp.float32)
    return jnp.einsum(
        subscripts, x, y, precision=_HIGHEST, preferred_element_type=jnp.float32
    )
  return jnp.einsum(subscripts, x, y, preferred_element_type=jnp.float32)


def map_batch_dims(
    fn: Callable[..., jax.Array],
    num_batch_dims: int,
    *args: jax.Array | None,
    use_vmap: bool = True,
) -> jax.Array:
  """Applies `fn` over `num_batch_dims` leading dims of every non-None arg."""
  if num_batch_dims == 0:
    return fn(*args)
  first = next(a for a in args if a is not None)
  batch_shape = first.shape[:num_batch_dims]
  batch_size = math.prod(batch_shape)
  flat = [
      None if a is None else a.reshape(batch_size, *a.shape[num_batch_dims:])
      for a in args
  ]
  if use_vmap:
    out = jax.vmap(fn)(*flat)
  else:
    # `lax.map` needs no batching rule, so it also works for kernels.
    out = jax.lax.map(lambda xs: fn(*xs), tuple(flat))
  return out.reshape(*batch_shape, *out.shape[1:])


def default_positions_and_segments(
    num_queries: int,
    num_keys: int,
    q_positions: jax.Array | None,
    q_segment_ids: jax.Array | None,
    kv_segment_ids: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Fills in bottom-right aligned query positions and a single segment."""
  if q_positions is None:
    q_positions = jnp.arange(num_queries, dtype=jnp.int32) + (
        num_keys - num_queries
    )
  if q_segment_ids is None:
    q_segment_ids = jnp.zeros((num_queries,), jnp.int32)
  if kv_segment_ids is None:
    kv_segment_ids = jnp.zeros((num_keys,), jnp.int32)
  return (
      q_positions.astype(jnp.int32),
      q_segment_ids.astype(jnp.int32),
      kv_segment_ids.astype(jnp.int32),
  )


def _kl_rows(
    z: jax.Array,  # [t, H, n] f32 teacher logits, masked
    score: jax.Array,  # [t, n] f32 student scores, masked
    mask: jax.Array,  # [t, n] bool
) -> jax.Array:
  """Per-query KL over the `n` candidate keys of each query."""
  num_heads = z.shape[1]
  p = jnp.sum(jax.nn.softmax(z, axis=-1), axis=1) / (num_heads + EPS)
  p = jax.lax.stop_gradient(jnp.where(mask, p, 0.0))
  logq = jax.nn.log_softmax(score, axis=-1)
  return jnp.sum(jnp.where(mask, kl_terms(p, logq), 0.0), axis=-1)


def _student_scores(
    a: jax.Array,  # [t, J, n] f32
    w: jax.Array,  # [t, J]
    mask: jax.Array,  # [t, n] bool
) -> jax.Array:
  score = jnp.einsum(
      "tjn,tj->tn",
      jax.nn.relu(a),
      w.astype(jnp.float32),
      precision=_HIGHEST,
      preferred_element_type=jnp.float32,
  )
  return jnp.where(mask, score, _MASK_VALUE)


def _chunked(
    fn: Callable[..., jax.Array],
    chunk_size: int,
    *row_args: jax.Array | None,
) -> jax.Array:
  """Applies `fn` to query chunks of `row_args` (leading dim T)."""
  first = next(a for a in row_args if a is not None)
  num_queries = first.shape[0]
  if chunk_size <= 0 or num_queries % chunk_size:
    raise ValueError(
        f"chunk_size ({chunk_size}) must be positive and divide the number of"
        f" queries ({num_queries})."
    )
  n = num_queries // chunk_size
  xs = tuple(
      None if a is None else a.reshape(n, chunk_size, *a.shape[1:])
      for a in row_args
  )
  out = jax.lax.map(jax.checkpoint(lambda xs: fn(*xs)), xs)
  return out.reshape(num_queries, *out.shape[2:])


def _indexer_kd_dense(
    q_abs: jax.Array,
    latents: jax.Array,
    qi: jax.Array,
    w: jax.Array,
    k: jax.Array,
    q_positions: jax.Array | None,
    q_segment_ids: jax.Array | None,
    kv_segment_ids: jax.Array | None,
    *,
    fp32_scores: bool,
    chunk_size: int | None,
) -> jax.Array:
  """Unbatched dense KD loss per query, `[T]`."""
  T = q_abs.shape[0]
  S = latents.shape[0]
  q_pos, q_seg, kv_seg = default_positions_and_segments(
      T, S, q_positions, q_segment_ids, kv_segment_ids
  )
  q_abs = jax.lax.stop_gradient(q_abs)
  latents = jax.lax.stop_gradient(latents)
  k_pos = jnp.arange(S, dtype=jnp.int32)

  def chunk(q_abs_c, qi_c, w_c, q_pos_c, q_seg_c):
    mask = (k_pos[None, :] <= q_pos_c[:, None]) & (
        kv_seg[None, :] == q_seg_c[:, None]
    )
    z = jnp.einsum(
        "thc,kc->thk",
        q_abs_c,
        latents,
        precision=_HIGHEST,
        preferred_element_type=jnp.float32,
    )
    z = jnp.where(mask[:, None, :], z, _MASK_VALUE)
    a = student_einsum("tjd,kd->tjk", qi_c, k, fp32_scores=fp32_scores)
    return _kl_rows(z, _student_scores(a, w_c, mask), mask)

  if chunk_size is None:
    if T == 0:
      return jnp.zeros((0,), jnp.float32)
    eff_chunk_size = min(T, _DEFAULT_CHUNK_SIZE)
    pad = (-T) % eff_chunk_size
    if pad:
      q_abs = jnp.pad(q_abs, [(0, pad), (0, 0), (0, 0)])
      qi = jnp.pad(qi, [(0, pad), (0, 0), (0, 0)])
      w = jnp.pad(w, [(0, pad), (0, 0)])
      q_pos = jnp.pad(q_pos, [(0, pad)], constant_values=-1)
      q_seg = jnp.pad(q_seg, [(0, pad)])
    return _chunked(chunk, eff_chunk_size, q_abs, qi, w, q_pos, q_seg)[:T]
  return _chunked(chunk, chunk_size, q_abs, qi, w, q_pos, q_seg)


@functools.partial(jax.jit, static_argnames=("fp32_scores", "chunk_size"))
def indexer_kd_dense(
    q_abs: jax.Array,
    latents: jax.Array,
    qi: jax.Array,
    w: jax.Array,
    k: jax.Array,
    *,
    q_positions: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    fp32_scores: bool = False,
    chunk_size: int | None = None,
) -> jax.Array:
  """Dense indexer KD loss of every query over its visible keys.

  Key `s` is visible to query `t` if `s <= q_positions[t]` and the segment ids
  match. The teacher (`q_abs`, `latents`) takes no gradient.

  Args:
    q_abs: Teacher queries `[*B, T, H, C]`, softmax scale folded in.
    latents: Teacher keys `[*B, S, C]`.
    qi: Student queries `[*B, T, J, D]`.
    w: Student head weights `[*B, T, J]`.
    k: Student keys `[*B, S, D]`.
    q_positions: Key-axis position of each query `[*B, T]`. Defaults to
      `arange(T) + S - T`.
    q_segment_ids: Query segment ids `[*B, T]`.
    kv_segment_ids: Key segment ids `[*B, S]`.
    fp32_scores: Computes the student matmuls in f32 at HIGHEST precision.
    chunk_size: Queries per chunk; bounds the `[chunk, H, S]` logits.

  Returns:
    The KL of every query, `[*B, T]` f32.
  """
  fn = functools.partial(
      _indexer_kd_dense, fp32_scores=fp32_scores, chunk_size=chunk_size
  )
  return map_batch_dims(
      fn,
      q_abs.ndim - 3,
      q_abs,
      latents,
      qi,
      w,
      k,
      q_positions,
      q_segment_ids,
      kv_segment_ids,
  )
