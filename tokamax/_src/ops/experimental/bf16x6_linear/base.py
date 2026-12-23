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
"""Plain-JAX and DotAlgorithmPreset.BF16_BF16_F32_X6 linear implementations."""

# Dimensions.
#   M  collapsed leading batch/sequence extent
#   N  output features (weight rows)
#   K  input features (weight columns)

import jax
import jax.numpy as jnp

from tokamax._src import precision as precision_lib


def _dot_f32(
  a: jax.Array, b: jax.Array, precision: jax.lax.PrecisionLike
) -> jax.Array:
  preset = precision_lib.to_dot_algorithm_preset(a.dtype, b.dtype, precision)
  out_dtype = jnp.float64 if a.dtype == jnp.float64 else jnp.float32
  return jnp.matmul(a, b, precision=preset, preferred_element_type=out_dtype)


def forward_jax(
  x_2d: jax.Array,
  weight: jax.Array,
  bias: jax.Array | None,
  *,
  precision: jax.lax.PrecisionLike = (
    jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
  ),
) -> jax.Array:
  """Computes `x_2d @ weight.T + bias` in FP32 with an explicit dot preset."""
  y = _dot_f32(x_2d, weight.T, precision)
  return y if bias is None else y + bias


def dx_jax(
  dy_2d: jax.Array,
  weight: jax.Array,
  *,
  precision: jax.lax.PrecisionLike = (
    jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
  ),
) -> jax.Array:
  """Computes `dy_2d @ weight` in FP32 with an explicit dot preset."""
  return _dot_f32(dy_2d, weight, precision)
