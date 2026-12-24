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
"""Plain-JAX reference implementations for BF16x6 dense FP32 attention."""

# Dimensions.
#   B  batch
#   H  heads
#   Q  query sequence length
#   K  key/value sequence length
#   D  head dimension (64)

import jax
import jax.numpy as jnp
from jaxtyping import (  # pylint: disable=g-importing-member,g-multiple-import
  Array,
  Float,
)

from tokamax._src import jaxtyping
from tokamax._src import precision as precision_lib
from tokamax._src.ops.experimental.bf16x6_attention import policy


@jaxtyping.jaxtyped
def attention_reference(
  query: Float[Array, "B H Q 64"],
  key: Float[Array, "B H K 64"],
  value: Float[Array, "B H K 64"],
  scale: float = policy.SCALE,
  *,
  precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> tuple[Float[Array, "B H Q 64"], Float[Array, "B H Q"]]:
  """Plain-JAX reference FP32 attention returning `(output, natural_lse)`."""
  preset = precision_lib.to_dot_algorithm_preset(
    query.dtype, key.dtype, precision
  )
  out_dtype = jnp.float64 if query.dtype == jnp.float64 else jnp.float32
  scores = (
    jnp.matmul(
      query,
      jnp.swapaxes(key, -1, -2),
      precision=preset,
      preferred_element_type=out_dtype,
    )
    * scale
  )
  lse = jax.nn.logsumexp(scores, axis=-1)
  probs = jax.nn.softmax(scores, axis=-1)
  out = jnp.matmul(
    probs, value, precision=preset, preferred_element_type=out_dtype
  )
  return out, lse
