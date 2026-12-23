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
"""Dense FP32 attention with BF16x6 residual products on Hopper."""

# Dimensions.
#   B  batch
#   H  heads
#   Q  query sequence length
#   K  key/value sequence length
#   D  head dimension (64)

import math
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import (  # pylint: disable=g-importing-member,g-multiple-import
  Array,
  Float,
)

from tokamax._src import gpu_utils, jaxtyping
from tokamax._src.ops.experimental.bf16x6_attention import (
  pallas_mosaic_gpu as kernel,
)
from tokamax._src.ops.experimental.bf16x6_attention import policy

type Implementation = Literal["xla", "mosaic_gpu"]

_BLOCK = 2 * policy.HEAD
_DEFAULT_CONFIG = policy.Config()


def _check(x: jax.Array, shape: tuple[int, ...]) -> None:
  if x.shape != shape or x.dtype != jnp.float32:
    raise ValueError(f"Expected FP32 {shape}.")


def _aligned(q: jax.Array, k: jax.Array) -> bool:
  return q.shape == k.shape and q.shape[2] % _BLOCK == 0


def _validate(
  q: jax.Array, k: jax.Array, v: jax.Array, scale: float, paired: bool
) -> None:
  if q.ndim != 4 or k.ndim != 4 or min(*q.shape, *k.shape) <= 0:
    raise ValueError("Expected positive [B, H, S, 64] dimensions.")
  B, H, Q, _ = q.shape
  _, _, K, _ = k.shape
  if not math.isfinite(scale) or abs(scale) > jnp.finfo(jnp.float32).max:
    raise ValueError("Expected a finite FP32 scale.")
  heads = B * H
  if heads > 65535:
    raise ValueError("Too many batch-head pairs.")
  for tensor, seq_len in ((q, Q), (k, K), (v, K)):
    _check(tensor, (B, H, seq_len, policy.HEAD))
    padded_len = seq_len + (-seq_len) % _BLOCK
    if heads * padded_len * policy.HEAD * policy.LIMBS >= 2**31:
      raise ValueError("Packed indexing exceeds int32.")
  if paired and not _aligned(q, k):
    raise ValueError(
      "Paired statistics and fused backward require complete self-attention"
      " tiles."
    )


def _flat(x: jax.Array) -> jax.Array:
  seq_len = x.shape[2]
  extra = -seq_len % _BLOCK
  if extra:
    x = jnp.pad(x, ((0, 0), (0, 0), (0, extra), *([(0, 0)] * (x.ndim - 3))))
  return x.reshape(-1, *x.shape[2:])


def _restore(x: jax.Array, ref: jax.Array) -> jax.Array:
  seq_len = ref.shape[2]
  return x[:, :seq_len].reshape(ref.shape)


def _passes(
  scale: float,
  keys: int,
  config: policy.Config,
  deterministic: bool | None = None,
  head_batch: int | None = None,
):
  if not gpu_utils.is_sm90():
    raise NotImplementedError(
      "BF16x6 Pallas attention requires an NVIDIA Hopper (SM90) GPU."
    )
  return kernel.make_passes(
    scale=float(scale),
    valid_keys=keys,
    config=config,
    deterministic=deterministic,
    head_batch=head_batch,
  )


@partial(jax.jit, static_argnames=("scale", "save_stats", "config"))
@jaxtyping.jaxtyped
def forward(
  query: Float[Array, "B H Q 64"],
  key: Float[Array, "B H K 64"],
  value: Float[Array, "B H K 64"],
  scale: float = policy.SCALE,
  *,
  save_stats: bool = False,
  config: policy.Config = _DEFAULT_CONFIG,
) -> tuple[
  Float[Array, "B H Q 64"], Float[Array, "B H Q"] | Float[Array, "2 B H Q"]
]:
  """Returns O and natural-log LSE or stacked row reference and reciprocal."""
  _validate(query, key, value, scale, save_stats)
  B, H, Q, _ = query.shape
  _, _, K, _ = key.shape
  fwd, _ = _passes(scale, K, config)
  out, (_, _, _, row_max, row_inv) = fwd(*map(_flat, (query, key, value)))
  state = (
    jnp.stack((row_max, row_inv)).reshape(2, B, H, Q)
    if save_stats
    else (row_max - jnp.log(row_inv))[:, :Q].reshape(B, H, Q)
  )
  return _restore(out, query), state


@partial(
  jax.jit, static_argnames=("scale", "deterministic", "head_batch", "config")
)
@jaxtyping.jaxtyped
def backward(
  grad_output: Float[Array, "B H Q 64"],
  query: Float[Array, "B H Q 64"],
  key: Float[Array, "B H K 64"],
  value: Float[Array, "B H K 64"],
  output: Float[Array, "B H Q 64"],
  lse: Float[Array, "B H Q"] | Float[Array, "2 B H Q"],
  scale: float = policy.SCALE,
  *,
  deterministic: bool | None = None,
  head_batch: int | None = None,
  config: policy.Config = _DEFAULT_CONFIG,
) -> tuple[
  Float[Array, "B H Q 64"],
  Float[Array, "B H K 64"],
  Float[Array, "B H K 64"],
]:
  """Consumes external state with split, ordered (True) or bulk (False) dQ."""
  paired = lse.ndim == 4
  _validate(query, key, value, scale, paired or deterministic is not None)
  B, H, Q, _ = query.shape
  _, _, K, _ = key.shape
  for tensor in (grad_output, output):
    _check(tensor, query.shape)
  stat_shape = (B, H, Q)
  _check(lse, (2, *stat_shape) if paired else stat_shape)
  _, bwd = _passes(scale, K, config, deterministic, head_batch)
  row_max, row_inv = lse if paired else (lse, jnp.ones_like(lse))
  inputs = (query, key, value)
  packets = kernel.pack_qkv(*map(_flat, inputs))
  grads = bwd(
    _flat(output),
    (*packets, _flat(row_max), _flat(row_inv)),
    _flat(grad_output),
  )
  return tuple(map(_restore, grads, inputs))


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def attention(
  query: Float[Array, "B H Q 64"],
  key: Float[Array, "B H K 64"],
  value: Float[Array, "B H K 64"],
  scale: float = policy.SCALE,
  deterministic: bool | None = None,
  head_batch: int | None = None,
  config: policy.Config = _DEFAULT_CONFIG,
) -> Float[Array, "B H Q 64"]:
  """Applies attention with static options and a custom reverse-mode derivative."""
  return _forward_vjp(
    query, key, value, scale, deterministic, head_batch, config
  )[0]


def _forward_vjp(q, k, v, scale, deterministic, head_batch, config):
  policy.resolve_reduction(deterministic, head_batch, config.rounds)
  paired = _aligned(q, k)
  if deterministic is not None and not paired:
    raise ValueError("Fused backward requires complete self-attention tiles.")
  y, state = forward(q, k, v, scale, save_stats=paired, config=config)
  return y, (q, k, v, y, state)


def _backward_vjp(scale, deterministic, head_batch, config, saved, grad):
  return backward(
    grad,
    *saved,
    scale,
    deterministic=deterministic,
    head_batch=head_batch,
    config=config,
  )


attention.defvjp(_forward_vjp, _backward_vjp)
