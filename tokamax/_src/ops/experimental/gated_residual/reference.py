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
"""Plain JAX reference for gated-residual hyper-connections."""

# Dimensions.
#   T   tokens
#   S   hyper-connection streams (hc_count)
#   D   per-stream hidden size
#   SD  flattened stream hidden size (S * D)
#   R   low-rank gate bottleneck

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping


@jaxtyping.jaxtyped
def gated_residual_mix_jax(
    x: Float[Array, "T SD"],
    hc_norm: Float[Array, "SD"],
    w_down: Float[Array, "R SD"],
    w_up_t: Float[Array, "R SD"],
    w_inject: Float[Array, "S SD"] | None = None,
    *,
    hc_count: int = 4,
    rms_norm_eps: float = 1e-6,
) -> tuple[Float[Array, "T D"], Float[Array, "T S"] | None]:
  """Reference gated-residual `mix` returning `(block_input, inject_weight)`."""
  if hc_count < 1:
    raise ValueError(f"hc_count must be >= 1, got {hc_count}.")
  num_tokens, hc_hidden = x.shape
  if hc_hidden % hc_count != 0:
    raise ValueError(
        f"x.shape[-1] ({hc_hidden}) must be divisible by hc_count ({hc_count})."
    )
  if w_down.ndim != 2:
    raise ValueError(f"w_down must be 2D, got shape {w_down.shape}.")
  low_rank, _ = w_down.shape
  for name, arr, want in (
      ("hc_norm", hc_norm, (hc_hidden,)),
      ("w_down", w_down, (low_rank, hc_hidden)),
      ("w_up_t", w_up_t, (low_rank, hc_hidden)),
      ("w_inject", w_inject, (hc_count, hc_hidden)),
  ):
    if arr is not None and arr.shape != want:
      raise ValueError(f"{name} must have shape {want}, got {arr.shape}.")
  hidden_size = hc_hidden // hc_count

  x_f32 = x.astype(jnp.float32).reshape(num_tokens, hc_count, hidden_size)
  var = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
  normed = (x_f32 * jax.lax.rsqrt(var + rms_norm_eps)).reshape(
      num_tokens, hc_hidden
  )
  x_norm = (normed * (1.0 + hc_norm.astype(jnp.float32))).astype(x.dtype)

  inv_s = 1.0 / hc_count
  down = jax.lax.dot_general(
      x_norm,
      w_down,
      (((1,), (1,)), ((), ())),
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  z = jax.nn.silu(down * inv_s).astype(x.dtype)
  up = jax.lax.dot_general(
      z,
      w_up_t,
      (((1,), (0,)), ((), ())),
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  gate = jax.nn.sigmoid(up).reshape(num_tokens, hc_count, hidden_size)
  x_norm_3d = x_norm.astype(jnp.float32).reshape(
      num_tokens, hc_count, hidden_size
  )
  block_input = jnp.mean(gate * x_norm_3d, axis=1).astype(x.dtype)

  if w_inject is None:
    return block_input, None
  inj_logits = jax.lax.dot_general(
      x_norm,
      w_inject,
      (((1,), (1,)), ((), ())),
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  return block_input, 2.0 * jax.nn.sigmoid(inj_logits * inv_s)


@jaxtyping.jaxtyped
def gated_residual_combine_jax(
    block_output: Float[Array, "T D"],
    x: Float[Array, "T SD"],
    inject_weight: Float[Array, "T S"],
) -> Float[Array, "T SD"]:
  """Reference gated-residual `combine` injecting `block_output` into `x`."""
  num_tokens, hidden_size = block_output.shape
  inj_tokens, hc_count = inject_weight.shape
  if inj_tokens != num_tokens:
    raise ValueError(
        f"inject_weight must have shape ({num_tokens}, {hc_count}), got"
        f" {inject_weight.shape}."
    )
  if x.shape != (num_tokens, hc_count * hidden_size):
    raise ValueError(
        f"x must have shape ({num_tokens}, {hc_count * hidden_size}), got"
        f" {x.shape}."
    )
  res = x.astype(jnp.float32).reshape(num_tokens, hc_count, hidden_size)
  out = (
      res
      + block_output.astype(jnp.float32)[:, None, :]
      * inject_weight.astype(jnp.float32)[:, :, None]
  )
  return out.reshape(num_tokens, hc_count * hidden_size).astype(x.dtype)
