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
"""Plain-XLA reference for the fused PLE post-projection kernel."""

# Dimensions.
#   T         total packed tokens across the batch
#   R         number of requests in the batch
#   R_plus_1  cumulative query_start_loc length (R + 1)
#   S         number of hyper-connection streams
#   D         per-stream hidden dimension
#   SD        total channel dimension across all streams (S * D)
#   K         depthwise dilated conv kernel width
#   W         conv history window length, (K - 1) * dilation

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping

# pylint: disable=invalid-name


@jaxtyping.jaxtyped
def ple_gate_conv_jax(
    key_raw: Float[Array, "T SD"],
    value: Float[Array, "T D"],
    hidden_states: Float[Array, "T SD"],
    conv_windows: Float[Array, "R W SD"],
    query_start_loc: Int[Array, "R_plus_1"],
    w_norm_key: Float[Array, "S D"],
    w_norm_query: Float[Array, "S D"],
    w_norm_conv: Float[Array, "S D"],
    w_conv: Float[Array, "SD K"],
    *,
    rms_norm_eps: float = 1e-6,
    rms_norm_offset: float = 1.0,
) -> tuple[Float[Array, "T SD"], Float[Array, "R W SD"]]:
  """Plain-XLA reference of ple_gate_conv_pallas.

  Matches vLLM's GPU kernels: math runs in f32 (f64 for f64 inputs), and every
  intermediate tensor vLLM materializes is rounded to the activation dtype.
  Call it outside jit, where XLA may skip those roundings.
  """
  dtype = hidden_states.dtype
  work_dtype = jnp.float64 if dtype == jnp.float64 else jnp.float32
  T, SD = hidden_states.shape
  S, D = w_norm_key.shape
  R, W, _ = conv_windows.shape
  _, K = w_conv.shape
  dilation = W // (K - 1)
  key_raw, value, hidden, windows, w_conv = (
      x.astype(work_dtype)
      for x in (key_raw, value, hidden_states, conv_windows, w_conv)
  )

  def gemma_rms_norm(x, w):
    x = x.reshape(T, S, D)
    inv_rms = jax.lax.rsqrt(
        jnp.mean(x * x, axis=-1, keepdims=True) + rms_norm_eps
    )
    out = x * inv_rms * (rms_norm_offset + w.astype(work_dtype))
    return out.reshape(T, SD).astype(dtype).astype(work_dtype)

  # Per-stream signed-sqrt sigmoid gate on dot(norm(key), norm(query)).
  key = gemma_rms_norm(key_raw, w_norm_key)
  query = gemma_rms_norm(hidden, w_norm_query)
  products = (key * query).astype(dtype).astype(work_dtype)
  dot = jnp.sum(products.reshape(T, S, D), axis=-1).astype(dtype)
  gate = (dot.astype(work_dtype) / math.sqrt(D)).astype(dtype)
  gate = gate.astype(work_dtype)
  magnitude = jnp.sqrt(jnp.maximum(jnp.abs(gate), 1e-6)).astype(dtype)
  sig = jax.nn.sigmoid(jnp.sign(gate) * magnitude.astype(work_dtype))
  sig = sig.astype(dtype).astype(work_dtype)
  gated = (sig[..., None] * value[:, None, :]).reshape(T, SD)
  gated = gated.astype(dtype).astype(work_dtype)
  conv_in = gemma_rms_norm(gated, w_norm_conv)

  # Row e of request r's sequence concat(conv_windows[r], conv_in[start:end]).
  def seq_rows(req, start, e):
    from_window = windows[req, jnp.minimum(e, W - 1)]
    from_new = conv_in[jnp.clip(start + e - W, 0, T - 1)]
    return jnp.where((e < W)[:, None], from_window, from_new)

  # Depthwise dilated conv: a token at position p reads rows p + k * dilation.
  qsl = query_start_loc.astype(jnp.int32)
  tok = jnp.arange(T)
  req = jnp.searchsorted(qsl, tok, side="right") - 1
  pos = tok - qsl[req]
  taps = jnp.stack(
      [seq_rows(req, qsl[req], pos + k * dilation) for k in range(K)], axis=1
  )
  conv_out = jnp.einsum(
      "tks,sk->ts", taps, w_conv, precision=jax.lax.Precision.HIGHEST
  )
  conv_out = conv_out.astype(dtype).astype(work_dtype)
  silu = jax.nn.silu(conv_out).astype(dtype).astype(work_dtype)
  # Like vLLM: round gated + silu first, then add the residual.
  h_out = hidden + (gated + silu).astype(dtype).astype(work_dtype)

  # New window: the last W rows of each request's sequence.
  reqs = jnp.arange(R)
  starts, qlens = qsl[:-1], qsl[1:] - qsl[:-1]
  new_windows = jnp.stack(
      [seq_rows(reqs, starts, qlens + j) for j in range(W)], axis=1
  )
  return h_out.astype(dtype), new_windows.astype(dtype)
