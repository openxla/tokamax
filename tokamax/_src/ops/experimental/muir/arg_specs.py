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
"""Muir linear attention argument specifications."""

from typing import Any, Final

import jax
import jax.numpy as jnp
from tokamax._src import numerics
from tokamax._src.autotuning import arg_spec

ShapeDtype = jax.ShapeDtypeStruct


def _muir_workload_spec(
    *,
    name: str,
    batch_size: int = 2,
    num_heads: int = 16,
    seq_len: int = 4096,
    key_dim: int = 128,
    val_dim: int = 128,
    chunk_size: int = 256,
    dtype: Any = jnp.bfloat16,
    head_major: bool = True,
    with_epilogue: bool = True,
) -> arg_spec.ArgSpec:
  """Builds a representative Muir pretraining workload."""
  qk_shape = (
      (batch_size, num_heads, seq_len, key_dim)
      if head_major
      else (batch_size, seq_len, num_heads, key_dim)
  )
  v_shape = (
      (batch_size, num_heads, seq_len, val_dim)
      if head_major
      else (batch_size, seq_len, num_heads, val_dim)
  )
  # Keep key magnitudes bounded so ||k_t||^2 < 2.0 (contractive delta rule).
  key_bound = (1.5 / key_dim) ** 0.5

  args: dict[str, Any] = {
      "q_hat": numerics.FloatRangedArrayInitializer(
          shape=qk_shape, dtype=dtype, minval=-key_bound, maxval=key_bound
      ),
      "k": numerics.FloatRangedArrayInitializer(
          shape=qk_shape, dtype=dtype, minval=-key_bound, maxval=key_bound
      ),
      "k_hat": numerics.FloatRangedArrayInitializer(
          shape=qk_shape, dtype=dtype, minval=-key_bound, maxval=key_bound
      ),
      "v_hat": ShapeDtype(v_shape, dtype),
      "log_alpha": numerics.FloatRangedArrayInitializer(
          shape=qk_shape, dtype=jnp.float32, minval=-5.0, maxval=0.0
      ),
      "chunk_size": chunk_size,
      "output_final_state": False,
      "head_major": head_major,
  }
  if with_epilogue:
    args["rms_scale"] = numerics.FloatRangedArrayInitializer(
        shape=(num_heads, val_dim), dtype=jnp.float32, minval=0.8, maxval=1.2
    )
    args["out_gate"] = ShapeDtype(v_shape, dtype)

  return arg_spec.ArgSpec(
      args=args,
      project="muir",
      name=name,
      tags=("primary",),
  )


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    # Muir-1.3B (H=16, D=128) pretraining shapes.
    _muir_workload_spec(
        name="muir_1p3b_b2_h16_t2048_d128_bf16",
        batch_size=2,
        num_heads=16,
        seq_len=2048,
    ),
    _muir_workload_spec(
        name="muir_1p3b_b2_h16_t4096_d128_bf16",
        batch_size=2,
        num_heads=16,
        seq_len=4096,
    ),
    _muir_workload_spec(
        name="muir_1p3b_b2_h16_t8192_d128_bf16",
        batch_size=2,
        num_heads=16,
        seq_len=8192,
    ),
)
