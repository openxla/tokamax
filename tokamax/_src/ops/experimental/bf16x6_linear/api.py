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
"""Dense FP32 frozen linear projections with BF16x6 Tensor Core emulation."""

# Dimensions.
#   *B  one or two leading batch/sequence dimensions (collapsed to M)
#   N   output features (weight rows)
#   K   input features (weight columns)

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
from tokamax._src.ops.experimental.bf16x6_linear import base, policy
from tokamax._src.ops.experimental.bf16x6_linear import (
  pallas_mosaic_gpu as kernel,
)

type Implementation = Literal["xla", "mosaic_gpu"]

PackedWeight = kernel.PackedWeight
pack_weight = kernel.pack_weight
_DEFAULT_CONFIG = policy.Config()


def _validate_weight(
  weight: jax.Array | PackedWeight, config: policy.Config
) -> tuple[int, int]:
  if isinstance(weight, PackedWeight):
    if config.backend != "pallas":
      raise ValueError("PackedWeight requires backend='pallas'.")
    if weight.hi.ndim != 2 or min(weight.hi.shape) <= 0:
      raise ValueError("Expected positive 2D PackedWeight [N, K].")
    N, K = weight.hi.shape
    for limb in weight:
      if limb.shape != (N, K) or limb.dtype != jnp.bfloat16:
        raise ValueError("PackedWeight limbs must be matching BF16 [N, K].")
    return N, K
  if weight.ndim != 2 or min(weight.shape) <= 0 or weight.dtype != jnp.float32:
    raise ValueError("Expected a positive 2D FP32 [N, K] weight.")
  N, K = weight.shape
  return N, K


def _validate_activation(
  x: jax.Array, expected_last: int, name: str
) -> tuple[int, tuple[int, ...]]:
  if x.ndim not in (2, 3) or min(x.shape) <= 0 or x.dtype != jnp.float32:
    raise ValueError(f"Expected a positive 2D or 3D FP32 {name}.")
  *leading, last_dim = x.shape
  if last_dim != expected_last:
    raise ValueError(
      f"Expected {name} trailing dim {expected_last}, got {last_dim}."
    )
  return math.prod(leading), tuple(leading)


def _validate_bias(bias: jax.Array | None, n: int) -> None:
  if bias is None:
    return
  if bias.ndim != 1 or bias.shape != (n,) or bias.dtype != jnp.float32:
    raise ValueError(f"Expected 1D FP32 bias of shape ({n},).")


def _require_sm90() -> None:
  if not gpu_utils.is_sm90():
    raise NotImplementedError(
      "BF16x6 Pallas linear requires an NVIDIA Hopper (SM90) GPU."
    )


def _forward_impl(
  x: jax.Array,
  weight: jax.Array | PackedWeight,
  bias: jax.Array | None,
  config: policy.Config,
) -> jax.Array:
  N, K = _validate_weight(weight, config)
  M, leading = _validate_activation(x, K, "input")
  _validate_bias(bias, N)
  x_2d = x.reshape(M, K)
  if config.backend == "jax_x6":
    return base.forward_jax(x_2d, weight, bias).reshape(*leading, N)
  _require_sm90()
  policy.validate_tile_divisibility(M, N, K, config)
  a_limbs = kernel.pack_matrix(x_2d)
  b_limbs = (
    weight if isinstance(weight, PackedWeight) else kernel.pack_weight(weight)
  )
  y = kernel.linear_gemm(
    a_limbs, b_limbs, bias, transpose_rhs=True, config=config
  )
  return y.reshape(*leading, N)


def _dx_impl(
  grad_output: jax.Array,
  weight: jax.Array | PackedWeight,
  config: policy.Config,
) -> jax.Array:
  N, K = _validate_weight(weight, config)
  M, leading = _validate_activation(grad_output, N, "grad_output")
  dy_2d = grad_output.reshape(M, N)
  if config.backend == "jax_x6":
    return base.dx_jax(dy_2d, weight).reshape(*leading, K)
  _require_sm90()
  policy.validate_tile_divisibility(M, K, N, config)
  a_limbs = kernel.pack_matrix(dy_2d)
  b_limbs = (
    weight if isinstance(weight, PackedWeight) else kernel.pack_weight(weight)
  )
  grad_x = kernel.linear_gemm(
    a_limbs, b_limbs, None, transpose_rhs=False, config=config
  )
  return grad_x.reshape(*leading, K)


@partial(jax.jit, static_argnames=("config",))
@jaxtyping.jaxtyped
def forward(
  x: Float[Array, "*B K"],
  weight: Float[Array, "N K"] | PackedWeight,
  bias: Float[Array, "N"] | None = None,  # noqa: F821
  *,
  config: policy.Config = _DEFAULT_CONFIG,
) -> Float[Array, "*B N"]:
  """Computes FP32 `x @ weight.T + bias` using BF16x6 emulation."""
  return _forward_impl(x, weight, bias, config)


@partial(jax.jit, static_argnames=("config",))
@jaxtyping.jaxtyped
def dx(
  grad_output: Float[Array, "*B N"],
  weight: Float[Array, "N K"] | PackedWeight,
  *,
  config: policy.Config = _DEFAULT_CONFIG,
) -> Float[Array, "*B K"]:
  """Computes FP32 input gradient `grad_output @ weight` without `weight.T`."""
  return _dx_impl(grad_output, weight, config)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _freeze(value, name: str):
  del name
  return value


def _freeze_fwd(value, name: str):
  del name
  return value, None


def _freeze_bwd(name: str, _, grad):
  del grad
  raise ValueError(
    f"BF16x6 linear does not support gradients with respect to frozen {name}."
  )


_freeze.defvjp(_freeze_fwd, _freeze_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _linear_vjp(
  x: jax.Array,
  weight: jax.Array | PackedWeight,
  bias: jax.Array | None,
  config: policy.Config,
  dx_config: policy.Config,
) -> jax.Array:
  del dx_config
  return _forward_impl(x, weight, bias, config)


def _linear_vjp_fwd(
  x: jax.Array,
  weight: jax.Array | PackedWeight,
  bias: jax.Array | None,
  config: policy.Config,
  dx_config: policy.Config,
):
  w_is_packed = isinstance(weight, PackedWeight)
  has_bias = bias is not None
  N, K = _validate_weight(weight, config)
  M, _ = _validate_activation(x, K, "input")
  _validate_bias(bias, N)
  if config.backend == "pallas":
    _require_sm90()
    policy.validate_tile_divisibility(M, N, K, config)
  if dx_config.backend == "pallas":
    _require_sm90()
    policy.validate_tile_divisibility(M, K, N, dx_config)
  if config.backend == "pallas" and dx_config.backend == "pallas":
    saved_weight = weight if w_is_packed else kernel.pack_weight(weight)
  else:
    saved_weight = weight
  y = _forward_impl(x, saved_weight, bias, config)
  # Save only the weight representation; dX never needs x or bias.
  return y, (saved_weight, w_is_packed, has_bias)


def _linear_vjp_bwd(
  config: policy.Config, dx_config: policy.Config, res, grad: jax.Array
):
  del config
  saved_weight, w_is_packed, has_bias = res
  grad_x = _dx_impl(grad, saved_weight, dx_config)
  N, K = saved_weight.shape
  zero_w = (
    jax.tree.map(jnp.zeros_like, saved_weight)
    if w_is_packed
    else jnp.zeros((N, K), jnp.float32)
  )
  zero_b = jnp.zeros((N,), jnp.float32) if has_bias else None
  return grad_x, zero_w, zero_b


_linear_vjp.defvjp(_linear_vjp_fwd, _linear_vjp_bwd)


def linear(
  x: Float[Array, "*B K"],
  weight: Float[Array, "N K"] | PackedWeight,
  bias: Float[Array, "N"] | None = None,  # noqa: F821
  config: policy.Config = _DEFAULT_CONFIG,
  dx_config: policy.Config | None = None,
) -> Float[Array, "*B N"]:
  """Applies frozen-weight BF16x6 linear with custom input-only VJP."""
  bwd_config = config if dx_config is None else dx_config
  frozen_w = _freeze(weight, "weight")
  frozen_b = None if bias is None else _freeze(bias, "bias")
  return _linear_vjp(x, frozen_w, frozen_b, config, bwd_config)
