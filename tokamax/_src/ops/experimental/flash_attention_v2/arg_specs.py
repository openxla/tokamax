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
"""Benchmark argument specifications for varlen Flash Attention v2."""

from collections.abc import Sequence
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.autotuning import arg_spec


class _HashableArray(np.ndarray):
  """Hashable numpy array wrapper for ArgSpec metadata keys."""

  def __new__(cls, input_array):
    return np.asarray(input_array).view(cls)

  def __hash__(self):
    return hash((self.tobytes(), self.shape, self.dtype))


def _make_spec(
    name: str,
    *,
    lengths: Sequence[int],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    total_tokens: int | None = None,
    tags: tuple[str, ...] = ("primary",),
) -> arg_spec.ArgSpec:
  """Constructs a varlen Flash Attention v2 ArgSpec."""
  valid_tokens = sum(lengths)
  tokens = valid_tokens if total_tokens is None else total_tokens
  cu = _HashableArray(np.array([0, *np.cumsum(lengths)], dtype=np.int32))
  return arg_spec.ArgSpec(
      args={
          "q": jax.ShapeDtypeStruct((tokens, num_q_heads, head_dim), jnp.bfloat16),
          "k": jax.ShapeDtypeStruct((tokens, num_kv_heads, head_dim), jnp.bfloat16),
          "v": jax.ShapeDtypeStruct((tokens, num_kv_heads, head_dim), jnp.bfloat16),
          "cu_seqlens_q": cu,
          "cu_seqlens_kv": cu,
          "causal": causal,
      },
      project="flash_attention_v2",
      name=name,
      tags=tags,
  )


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    # Packed ViT workloads (non-causal)
    _make_spec(
        "dsv41_vit_d64_b8_1024",
        lengths=(5476,) * 8,
        num_q_heads=16,
        num_kv_heads=16,
        head_dim=64,
        causal=False,
        total_tokens=46976,
    ),
    _make_spec(
        "qwen3_vl_vit_d72_b2",
        lengths=(768, 1280),
        num_q_heads=16,
        num_kv_heads=16,
        head_dim=72,
        causal=False,
    ),
    _make_spec(
        "qwen25_vl_vit_d80_b4",
        lengths=(1024,) * 4,
        num_q_heads=16,
        num_kv_heads=16,
        head_dim=80,
        causal=False,
    ),
    _make_spec(
        "kimi_k3_vit_d128_b4",
        lengths=(1536,) * 4,
        num_q_heads=12,
        num_kv_heads=12,
        head_dim=128,
        causal=False,
    ),
    # Long-context causal LLM workloads (D256 MHA & GQA)
    _make_spec(
        "causal_mha_d256_32k",
        lengths=(32768,),
        num_q_heads=32,
        num_kv_heads=32,
        head_dim=256,
        causal=True,
    ),
    _make_spec(
        "causal_gqa_32_4_d256_32k",
        lengths=(32768,),
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=256,
        causal=True,
    ),
)
