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
"""Plain-JAX differentiable reference for unpaged training SparseMLA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

M_FLOOR = -0.7 * float(np.finfo(np.float32).max)


def _sparse_mla_chunk(
    q_full: jax.Array,
    lat: jax.Array,
    topk_indices: jax.Array,
    attention_sinks: jax.Array | None,
    *,
    d_nope: int,
    sm_scale: float,
    differentiate_lse: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes sparse MLA for one query chunk `[B, C, H, D_total]`."""
  s = lat.shape[1]
  valid = (topk_indices >= 0) & (topk_indices < s)
  safe_idx = jnp.where(valid, topk_indices, 0)
  g = jax.vmap(lambda x, idx: jnp.take(x, idx, axis=0))(lat, safe_idx)
  z_raw = jnp.einsum(
      "bthc,btkc->bthk",
      q_full.astype(jnp.float32),
      g,
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  if sm_scale != 1.0:
    z_raw = z_raw * jnp.float32(sm_scale)
  valid_h = valid[:, :, None, :]
  z = jnp.where(valid_h, z_raw, -jnp.inf)
  max_logit = jnp.max(z, axis=-1)
  floor = jnp.float32(M_FLOOR)
  if attention_sinks is not None:
    sink32 = attention_sinks[None, None, :].astype(jnp.float32)
    m = jnp.maximum(max_logit, jnp.maximum(sink32, floor))
    sink_finite = jnp.isfinite(sink32)
    sink_term = jnp.where(
        sink_finite, jnp.exp(jnp.where(sink_finite, sink32 - m, 0.0)), 0.0
    )
  else:
    m = jnp.maximum(max_logit, floor)
    sink_term = jnp.float32(0.0)
  p = jnp.where(
      valid_h, jnp.exp(jnp.where(valid_h, z_raw - m[..., None], 0.0)), 0.0
  )
  den = jnp.sum(p, axis=-1) + sink_term
  pos = den > 0.0
  den_safe = jnp.where(pos, den, 1.0)
  probs = jnp.where(pos[..., None], p / den_safe[..., None], 0.0)
  out = jnp.einsum(
      "bthk,btkc->bthc",
      probs,
      g[..., :d_nope],
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  lse = jnp.where(pos, m + jnp.log(den_safe), m)
  return (
      out.astype(q_full.dtype),
      lse if differentiate_lse else jax.lax.stop_gradient(lse),
      jax.lax.stop_gradient(max_logit),
  )


def sparse_mla_training_reference(
    q: jax.Array,
    k_nope: jax.Array,
    topk_indices: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    k_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    q_chunk_size: int | None = None,
    differentiate_lse: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Computes unpaged training SparseMLA and `(lse, max_logit)` residuals.

  Args:
    q: `[B, T, H, D_nope + D_rope]` unified query, or `[B, T, H, D_nope]` latent
      query when `q_rope` is provided or `k_rope` is `None`.
    k_nope: `[B, S, D_nope]` latent KV (also used as values).
    topk_indices: `[B, T, K]` int32 selected key indices; valid keys within each
      query row must be distinct, and values `< 0` or `>= S` are masked out.
    q_rope: Optional `[B, T, H, D_rope]` split RoPE query.
    k_rope: Optional `[B, S, D_rope]` RoPE keys (`None` sets `D_rope = 0`).
    attention_sinks: Optional `[H]` per-head sink logits entering only the
      softmax denominator.
    sm_scale: Scale applied to `Q @ K^T` logits.
    q_chunk_size: Optional query chunk size dividing `T` to bound XLA memory via
      a checkpointed `lax.scan`.
    differentiate_lse: If True, leaves `lse` differentiable (for online-softmax
      / SWA merge backward); otherwise applies `stop_gradient` to `lse`.

  Returns:
    `(out, (lse, max_logit))`, where `out` has shape `[B, T, H, D_nope]` and
    `q.dtype`, and `lse` / `max_logit` are float32 `[B, T, H]`.
  """
  if k_rope is None and q_rope is not None:
    raise ValueError("q_rope requires k_rope to be provided.")
  d_nope = k_nope.shape[-1]
  q_full = jnp.concatenate([q, q_rope], axis=-1) if q_rope is not None else q
  # Cast KV to f32 before gather so backward scatter-add accumulates in f32.
  if k_rope is None:
    lat = k_nope.astype(jnp.float32)
  else:
    lat = jnp.concatenate([k_nope, k_rope], axis=-1).astype(jnp.float32)
  b, t, h, d_total = q_full.shape
  if q_chunk_size is None or q_chunk_size == t:
    out, lse, max_logit = _sparse_mla_chunk(
        q_full,
        lat,
        topk_indices,
        attention_sinks,
        d_nope=d_nope,
        sm_scale=sm_scale,
        differentiate_lse=differentiate_lse,
    )
    return out, (lse, max_logit)

  num_chunks = t // q_chunk_size
  q_chunks = jnp.moveaxis(
      q_full.reshape(b, num_chunks, q_chunk_size, h, d_total), 1, 0
  )
  idx_chunks = jnp.moveaxis(
      topk_indices.reshape(b, num_chunks, q_chunk_size, topk_indices.shape[-1]),
      1,
      0,
  )

  def body(_, xs):
    qc, ic = xs
    return None, _sparse_mla_chunk(
        qc,
        lat,
        ic,
        attention_sinks,
        d_nope=d_nope,
        sm_scale=sm_scale,
        differentiate_lse=differentiate_lse,
    )

  _, (out, lse, max_logit) = jax.lax.scan(
      jax.checkpoint(body), None, (q_chunks, idx_chunks)
  )
  out = jnp.moveaxis(out, 0, 1).reshape(b, t, h, d_nope)
  lse = jnp.moveaxis(lse, 0, 1).reshape(b, t, h)
  max_logit = jnp.moveaxis(max_logit, 0, 1).reshape(b, t, h)
  return out, (lse, max_logit)
