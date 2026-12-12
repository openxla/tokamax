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
"""Benchmark and autotuning argument specifications for Routing MoE."""

from __future__ import annotations

from collections.abc import Sequence
import functools
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import numerics
from tokamax._src.autotuning import arg_spec


@functools.lru_cache(maxsize=128)
def _compute_deterministic_topk_routing(
    num_tokens: int, num_experts: int, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
  """Computes deterministic top-k weights and indices from random logits."""
  rng = np.random.default_rng(seed)
  logits = rng.standard_normal((num_tokens, num_experts), dtype=np.float32)
  max_logits = np.max(logits, axis=-1, keepdims=True)
  exp_logits = np.exp(logits - max_logits)
  scores = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
  chosen = np.argsort(-scores, axis=-1)[:, :k]
  weights = np.take_along_axis(scores, chosen, axis=-1)
  weights = (weights / np.sum(weights, axis=-1, keepdims=True)).astype(
      np.float32
  )
  return weights, chosen.astype(np.int32)


class _TopkRoutingArrayInitializer(
    jax.ShapeDtypeStruct, numerics.ArrayInitializer
):
  """Initializer for valid top-k routing weights and expert indices."""

  def __init__(
      self,
      *,
      num_tokens: int,
      num_experts: int,
      k: int,
      field: str,
      seed: int,
      sharding: jax.sharding.Sharding | None = None,
  ):
    dtype = jnp.int32 if field == "indices" else jnp.float32
    super().__init__((num_tokens, k), dtype, sharding=sharding)
    self.num_tokens = num_tokens
    self.num_experts = num_experts
    self.k = k
    self.field = field
    self.seed = seed

  def __call__(self, rng: np.random.Generator) -> np.ndarray:
    del rng
    weights, indices = _compute_deterministic_topk_routing(
        self.num_tokens, self.num_experts, self.k, self.seed
    )
    return indices if self.field == "indices" else weights

  def with_sharding(
      self, sharding: jax.sharding.Sharding
  ) -> _TopkRoutingArrayInitializer:
    return _TopkRoutingArrayInitializer(
        num_tokens=self.num_tokens,
        num_experts=self.num_experts,
        k=self.k,
        field=self.field,
        seed=self.seed,
        sharding=sharding,
    )


def _make_spec(
    name: str,
    *,
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    ep: int = 8,
    ep_axis: str = "d",
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    w_quant_block_size: int | None = None,
    activation: str = "silu",
    project: str,
    tags: tuple[arg_spec.Tag, ...] = ("forward_only",),
) -> arg_spec.ArgSpec:
  """Creates an EP-sharded `ArgSpec` for Routing MoE in modular layout."""
  mesh = jax.sharding.AbstractMesh(
      (ep,), (ep_axis,), axis_types=(jax.sharding.AxisType.Auto,)
  )
  act_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(ep_axis)
  )
  w_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(ep_axis, None, None)
  )
  w_scale_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(ep_axis, None, None, None)
  )

  routing_seed = zlib.adler32(
      f"{project}_{name}_{num_tokens}_{num_experts}_{top_k}".encode()
  )

  args = dict(
      hidden_states=jax.ShapeDtypeStruct(
          (num_tokens, hidden_size), dtype, sharding=act_sharding
      ),
      topk_weights=_TopkRoutingArrayInitializer(
          num_tokens=num_tokens,
          num_experts=num_experts,
          k=top_k,
          field="weights",
          seed=routing_seed,
          sharding=act_sharding,
      ),
      topk_indices=_TopkRoutingArrayInitializer(
          num_tokens=num_tokens,
          num_experts=num_experts,
          k=top_k,
          field="indices",
          seed=routing_seed,
          sharding=act_sharding,
      ),
      w1=jax.ShapeDtypeStruct(
          (num_experts, hidden_size, 2 * intermediate_size),
          w_dtype,
          sharding=w_sharding,
      ),
      w2=jax.ShapeDtypeStruct(
          (num_experts, intermediate_size, hidden_size),
          w_dtype,
          sharding=w_sharding,
      ),
      mesh=mesh,
      activation=activation,
      tp_axis=None,
      ep_axis=ep_axis,
      use_sp=True,
  )
  if jnp.dtype(w_dtype) != jnp.dtype(dtype):
    w1_blocks, w2_blocks = _scale_block_counts(
        hidden_size, intermediate_size, w_quant_block_size
    )
    args["w1_scale"] = jax.ShapeDtypeStruct(
        (num_experts, w1_blocks, 1, 2 * intermediate_size),
        jnp.float32,
        sharding=w_scale_sharding,
    )
    args["w2_scale"] = jax.ShapeDtypeStruct(
        (num_experts, w2_blocks, 1, hidden_size),
        jnp.float32,
        sharding=w_scale_sharding,
    )
  return arg_spec.ArgSpec(args=args, project=project, name=name, tags=tags)


def _scale_block_counts(
    hidden_size: int,
    intermediate_size: int,
    w_quant_block_size: int | None,
) -> tuple[int, int]:
  """Returns `(w1_blocks, w2_blocks)` along each projection's contracting dim."""
  if w_quant_block_size is None:
    return 1, 1
  if (
      hidden_size % w_quant_block_size != 0
      or intermediate_size % w_quant_block_size != 0
  ):
    raise ValueError(
        f"w_quant_block_size={w_quant_block_size} must divide"
        f" hidden_size={hidden_size} and intermediate_size={intermediate_size}."
    )
  return (
      hidden_size // w_quant_block_size,
      intermediate_size // w_quant_block_size,
  )


_INFERENCEX_8K1K_NUM_TOKENS: tuple[tuple[str, int], ...] = (
    ("decode_8", 8),
    ("decode_32", 32),
    ("decode_64", 64),
    ("decode_128", 128),
    ("decode_256", 256),
    ("decode_512", 512),
    ("decode_1024", 1024),
    ("prefill_8192", 8192),
    ("prefill_16384", 16384),
)

_QWEN3_8_FLASH_NEXT_NUM_TOKENS: tuple[tuple[str, int], ...] = (
    ("decode_8", 8),
    ("decode_32", 32),
    ("decode_256", 256),
    ("prefill_4096", 4096),
    ("prefill_16384", 16384),
)

_GLM_5_3_NUM_TOKENS: tuple[tuple[str, int], ...] = (
    ("decode_8", 8),
    ("decode_256", 256),
    ("prefill_8192", 8192),
)

_DSV4_1_FLASH_NUM_TOKENS: tuple[tuple[str, int], ...] = (
    ("decode_8", 8),
    ("decode_256", 256),
    ("decode_1024", 1024),
    ("prefill_4096", 4096),
    ("prefill_8192", 8192),
)


def _model_specs(
    *,
    project: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tags: tuple[arg_spec.Tag, ...],
    w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    w_quant_block_size: int | None = None,
    activation: str = "silu",
    token_counts: Sequence[tuple[str, int]] = _INFERENCEX_8K1K_NUM_TOKENS,
) -> tuple[arg_spec.ArgSpec, ...]:
  """Creates one model's specs over the given token counts, EP=8."""
  return tuple(
      _make_spec(
          name,
          num_tokens=tokens,
          num_experts=num_experts,
          hidden_size=hidden_size,
          intermediate_size=intermediate_size,
          top_k=top_k,
          ep=8,
          w_dtype=w_dtype,
          w_quant_block_size=w_quant_block_size,
          activation=activation,
          project=project,
          tags=tags,
      )
      for name, tokens in token_counts
  )


def _qwen3_5_397b_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """Qwen3.5-397B MoE layer with FP8 weights and EP=8."""
  return _model_specs(
      project="qwen3.5_397b",
      num_experts=512,
      hidden_size=4096,
      intermediate_size=1024,
      top_k=10,
      tags=("primary", "forward_only"),
  )


def _qwen3_8_specs() -> tuple[arg_spec.ArgSpec, ...]:
  return _model_specs(
      project="qwen3.8_max",
      num_experts=512,
      hidden_size=8192,
      intermediate_size=2048,
      top_k=10,
      tags=("primary", "forward_only"),
  )


def _qwen3_8_flash_next_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """Qwen3.8-Flash-Next MoE layer with FP8 and EP=8."""
  return _model_specs(
      project="qwen3.8_flash_next",
      num_experts=512,
      hidden_size=2560,
      intermediate_size=640,
      top_k=10,
      tags=("primary", "forward_only"),
      token_counts=_QWEN3_8_FLASH_NEXT_NUM_TOKENS,
  )


def _glm_5_3_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """GLM-5.3 MoE layer with subchannel FP8 (qb=512) and EP=8."""
  return _model_specs(
      project="glm_5_3",
      num_experts=256,
      hidden_size=6144,
      intermediate_size=2048,
      top_k=8,
      w_quant_block_size=512,
      tags=("forward_only",),
      token_counts=_GLM_5_3_NUM_TOKENS,
  )


def _dsv4_1_flash_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """DeepSeek-V4.1-Flash MoE layer with subchannel FP4 (qb=256) and EP=8."""
  return _model_specs(
      project="dsv4.1_flash",
      num_experts=384,
      hidden_size=5120,
      intermediate_size=2304,
      top_k=6,
      w_dtype=jnp.float4_e2m1fn,
      w_quant_block_size=256,
      activation="silu_and_mul_with_clamp",
      tags=("forward_only",),
      token_counts=_DSV4_1_FLASH_NUM_TOKENS,
  )


ARG_SPECS: tuple[arg_spec.ArgSpec, ...] = (
    _qwen3_5_397b_specs()
    + _qwen3_8_specs()
    + _qwen3_8_flash_next_specs()
    + _glm_5_3_specs()
    + _dsv4_1_flash_specs()
)
