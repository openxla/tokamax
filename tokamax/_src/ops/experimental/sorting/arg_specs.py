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
"""Argument specifications and representative benchmark shapes for Sort."""

import jax
import jax.numpy as jnp
from tokamax._src.autotuning import arg_spec

ShapeDtype = jax.ShapeDtypeStruct


def _make_argspec(
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike = jnp.float32,
    is_stable: bool = False,
    tags: tuple[arg_spec.Tag, ...] = ("primary", "forward_only"),
) -> arg_spec.ArgSpec:
  """Builds a sorting benchmark `ArgSpec` for `shape`, `dtype`, `is_stable`."""
  return arg_spec.ArgSpec(
      args={
          "x": ShapeDtype(shape, dtype),
          "is_stable": is_stable,
      },
      project="sorting",
      name=name,
      tags=tags,
  )


# Representative sorting workloads across ML model primitives (LLM top-p/nucleus
# sampling over vocabulary logits, MoE token-to-expert routing, batched ranking)
# and architectural memory tiers (VMEM <= 1M, HBM streaming 32M..1B). Specs
# currently cover `float32` and `bfloat16`; `int32` coverage is future work.
ARG_SPECS: tuple[arg_spec.ArgSpec, ...] = (
    # Small & VMEM scales (candidate ranking, sparse attention index sort)
    _make_argspec(
        name="n128_f32_unstable",
        shape=(128,),
        is_stable=False,
        tags=("primary", "forward_only", "ci_tests"),
    ),
    _make_argspec(
        name="n1024_f32_unstable",
        shape=(1024,),
        is_stable=False,
        tags=("primary", "forward_only", "ci_tests"),
    ),
    _make_argspec(
        name="n16384_f32_unstable",
        shape=(16384,),
        is_stable=False,
    ),
    # LLM vocabulary top-p / nucleus sampling (128K and 256K vocabularies)
    _make_argspec(
        name="llm_vocab_128k_f32_unstable",
        shape=(131072,),
        is_stable=False,
    ),
    _make_argspec(
        name="llm_vocab_256k_f32_unstable",
        shape=(262144,),
        is_stable=False,
    ),
    _make_argspec(
        name="llm_vocab_256k_f32_stable",
        shape=(262144,),
        is_stable=True,
    ),
    _make_argspec(
        name="llm_vocab_256k_bf16_unstable",
        shape=(262144,),
        dtype=jnp.bfloat16,
        is_stable=False,
    ),
    # Batched LLM decode top-p & candidate scoring shapes (`n = 64 <= 2,048`
    # routes to `"xla"` under default dispatch and exercises packed 8-row VREG
    # sorting under explicit `implementation="mosaic_tpu_vmem"`).
    _make_argspec(
        name="batch32_n64_f32_unstable",
        shape=(32, 64),
        is_stable=False,
    ),
    _make_argspec(
        name="batch16_n12800_f32_unstable",
        shape=(16, 12800),
        is_stable=False,
    ),
    _make_argspec(
        name="batch16_vocab256k_f32_unstable",
        shape=(16, 262144),
        is_stable=False,
    ),
    # Global MoE token-to-expert routing (1M active token-expert pairs)
    _make_argspec(
        name="moe_routing_1m_f32_unstable",
        shape=(1048576,),
        is_stable=False,
    ),
    _make_argspec(
        name="moe_routing_1m_f32_stable",
        shape=(1048576,),
        is_stable=True,
    ),
    # Out-of-core HBM streaming (RL replay, quantile calibration, dedup)
    _make_argspec(
        name="hbm_32m_f32_unstable",
        shape=(33554432,),
        is_stable=False,
    ),
    _make_argspec(
        name="hbm_64m_f32_unstable",
        shape=(67108864,),
        is_stable=False,
    ),
    _make_argspec(
        name="hbm_64m_f32_stable",
        shape=(67108864,),
        is_stable=True,
    ),
    _make_argspec(
        name="hbm_64m_bf16_unstable",
        shape=(67108864,),
        dtype=jnp.bfloat16,
        is_stable=False,
    ),
    # Multi-gigabyte regime (1B = 4.0 GiB)
    _make_argspec(
        name="hbm_1b_f32_unstable",
        shape=(1073741824,),
        is_stable=False,
    ),
    _make_argspec(
        name="hbm_1b_f32_stable",
        shape=(1073741824,),
        is_stable=True,
    ),
)
