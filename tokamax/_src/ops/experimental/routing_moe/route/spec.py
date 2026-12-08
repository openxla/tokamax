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
"""Validated problem specification of the routing sort subkernel."""

import dataclasses
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RouteSpec:
  """Validated problem specification for `routing_sort`."""

  num_tokens: int
  topk: int
  num_global_groups: int
  size_local_groups: int
  tile_m: int
  remote_axis: tuple[str, ...] | None

  def __post_init__(self) -> None:
    if self.num_tokens < 0:
      raise ValueError(
          f"num_tokens must be non-negative. Got {self.num_tokens}."
      )
    if self.topk <= 0:
      raise ValueError(f"topk must be positive. Got {self.topk}.")
    if self.size_local_groups <= 0:
      raise ValueError(
          f"size_local_groups must be positive. Got {self.size_local_groups}."
      )
    if self.num_global_groups < self.size_local_groups:
      raise ValueError(
          f"num_global_groups ({self.num_global_groups}) must be >= "
          f"size_local_groups ({self.size_local_groups})."
      )
    if self.tile_m <= 0:
      raise ValueError(f"tile_m must be positive. Got {self.tile_m}.")
    if self.remote_axis is not None:
      if not self.remote_axis:
        raise ValueError("remote_axis must be None or a non-empty tuple.")
      tensor_spec.normalize_axis(self.remote_axis)

  @classmethod
  def create(
      cls,
      *,
      num_tokens: int,
      topk: int,
      num_global_groups: int,
      size_local_groups: int,
      tile_m: int,
      remote_axis: tensor_spec.AxisSpec = None,
  ) -> Self:
    """Normalizes `remote_axis` into a validated `RouteSpec`."""
    return cls(
        num_tokens=num_tokens,
        topk=topk,
        num_global_groups=num_global_groups,
        size_local_groups=size_local_groups,
        tile_m=tile_m,
        remote_axis=tensor_spec.normalize_axis(remote_axis) or None,
    )

  @property
  def num_rows(self) -> int:
    return self.num_tokens * self.topk

  @property
  def is_sharded(self) -> bool:
    return self.size_local_groups < self.num_global_groups

  @property
  def metadata_spec(self) -> tensor_spec.TileMetadataSpec:
    return tensor_spec.TileMetadataSpec(
        num_rows=self.num_rows,
        num_global_groups=self.num_global_groups,
        size_local_groups=self.size_local_groups,
        tile_m=self.tile_m,
    )

  @property
  def max_num_gm(self) -> int:
    return self.metadata_spec.max_num_gm

  @property
  def num_mask_words(self) -> int:
    return pl.cdiv(self.size_local_groups, 32)
