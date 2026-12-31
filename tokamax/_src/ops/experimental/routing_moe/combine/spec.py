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
"""Validated problem specification of the output_reduce kernel."""

import dataclasses

import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class OutputReduceSpec:
  """Validated input specifications of output_reduce."""

  # Compact rows to reduce, `topk` rows per token.
  rows: tensor_spec.ActivationSpec
  # Shape `[num_tokens, topk]` of the top-k weights.
  num_tokens: int
  topk: int
  weights_dtype: jnp.dtype
  out_dtype: jnp.dtype
  # Number of local experts when `topk_indices` masks rows to a shard's range,
  # or None when all picks are reduced densely.
  num_local_experts: int | None

  def __post_init__(self) -> None:
    if self.rows.dtype not in (jnp.bfloat16, jnp.float8_e4m3fn):
      raise ValueError(
          "rows dtype must be bfloat16 or float8_e4m3fn, got"
          f" {self.rows.dtype}"
      )
    weights_shape = (self.num_tokens, self.topk)
    if self.num_tokens <= 0 or self.topk <= 0:
      raise ValueError(f"weights must not be empty, got {weights_shape}")
    if self.rows.row_size != self.num_tokens * self.topk:
      raise ValueError(
          f"weights must be [T, K] with T * K == {self.rows.row_size}, got"
          f" {weights_shape}"
      )
    if self.rows.col_size <= 0 or self.rows.col_size % 128 != 0:
      raise ValueError(
          f"hidden_size ({self.rows.col_size}) must be a positive multiple of"
          " 128."
      )
    if self.num_local_experts is not None and self.num_local_experts <= 0:
      raise ValueError(
          f"num_local_experts must be positive, got {self.num_local_experts}"
      )
    quant = self.rows.quant
    if quant is not None and not isinstance(
        quant, tensor_spec.LaneStridedQuantSpec
    ):
      raise NotImplementedError(
          f"Only LaneStridedQuantSpec is supported. Got {quant}"
      )

  @property
  def has_topk_indices(self) -> bool:
    return self.num_local_experts is not None

  @property
  def hidden_size(self) -> int:
    return self.rows.col_size

  @property
  def chunks(self) -> int:
    return self.rows.num_physical_chunks

  @property
  def in_dtype(self) -> jnp.dtype:
    return self.rows.dtype

  @property
  def is_quantized(self) -> bool:
    return self.rows.quant is not None
