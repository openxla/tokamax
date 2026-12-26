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
"""Validated problem specification of the routing_sort kernel."""

import dataclasses
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingSortSpec:
  """Validated input and output specification for MoE routing sort."""

  num_rows: int
  num_experts: int
  in_dtype: jnp.dtype
  need_row_group: bool

  def __post_init__(self) -> None:
    if self.num_rows < 0:
      raise ValueError(f"num_rows must be non-negative. Got {self.num_rows}.")
    if not jnp.issubdtype(self.in_dtype, jnp.integer):
      raise ValueError(
          "routing_sort expects integer topk_indices_flat, got"
          f" {self.in_dtype}."
      )
    i32_max = jnp.iinfo(jnp.int32).max
    if self.num_experts < 0 or self.num_experts > i32_max:
      raise ValueError(
          f"routing_sort expects 0 <= num_experts <= {i32_max}, got"
          f" {self.num_experts}."
      )

  @classmethod
  def create(
      cls,
      *,
      num_rows: int,
      num_experts: int,
      in_dtype: jax.typing.DTypeLike,
      need_row_group: bool = True,
  ) -> Self:
    """Creates a validated `RoutingSortSpec`."""
    return cls(
        num_rows=num_rows,
        num_experts=num_experts,
        in_dtype=jnp.dtype(in_dtype),
        need_row_group=need_row_group,
    )

  @property
  def is_empty(self) -> bool:
    """Whether the input contains zero rows."""
    return self.num_rows == 0

  @property
  def is_trivial(self) -> bool:
    """Whether the input has at most one row and needs no sorting."""
    return self.num_rows <= 1

  @property
  def has_empty_histogram(self) -> bool:
    """Whether the histogram is all zeros (no rows or no experts)."""
    return self.num_rows == 0 or self.num_experts == 0

  @property
  def default_factored_mxu_lo_bits(self) -> int:
    """Default low-digit bit width for sqrt-factored MXU histogram."""
    if self.num_experts <= 1:
      return 1
    return max(1, (self.num_experts - 1).bit_length() // 2)

  @property
  def needs_int32_clamp(self) -> bool:
    """Whether `in_dtype` can hold values outside signed `int32`."""
    i32 = jnp.iinfo(jnp.int32)
    iinfo = jnp.iinfo(self.in_dtype)
    return iinfo.min < i32.min or iinfo.max > i32.max

  @property
  def pos_bits(self) -> int:
    """Minimum bit width representing every row index in `[0, num_rows)`."""
    if self.num_rows <= 1:
      return 1
    return (self.num_rows - 1).bit_length()

  def can_pack_key_pos(self, padded_rows: int | None = None) -> bool:
    """Returns whether `(key << pos_bits) | pos` fits strictly below `2^31-1`."""
    rows = self.num_rows if padded_rows is None else padded_rows
    bits = max(1, (rows - 1).bit_length())
    max_packed = ((self.num_experts + 2) << bits) - 1
    return max_packed < jnp.iinfo(jnp.int32).max
