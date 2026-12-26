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
"""Resolved static configuration of the routing_sort kernel."""

import dataclasses
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib
from tokamax._src.ops.experimental.sorting import vmem_utils


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class RoutingSortConfig:
  """Compile-time static configuration of `routing_sort`."""

  spec: spec_lib.RoutingSortSpec
  plan: plan_lib.ResolvedRoutingSortPlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo | None

  @classmethod
  def create(
      cls,
      *,
      spec: spec_lib.RoutingSortSpec,
      plan: plan_lib.ResolvedRoutingSortPlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
  ) -> Self:
    """Assembles the config from `spec` and the resolved `plan`."""
    return cls(spec=spec, plan=plan, tpu_info=tpu_info)

  @property
  def tp_is_single_tile(self) -> bool:
    """Whether transpose-planar sort fits inside one `(128, 128)` tile."""
    return self.spec.num_rows <= vmem_utils.TILE_ELEMS

  @property
  def tp_active_blocks(self) -> int:
    """Active `(8, 128)` blocks for single-tile transpose-planar sort."""
    return max(1, pl.cdiv(self.spec.num_rows, vmem_utils.PAGE_ELEMS))

  @property
  def tp_num_merge_stages(self) -> int:
    """Merge stages (`0..4`) for single-tile transpose-planar sort."""
    return (self.tp_active_blocks - 1).bit_length()

  @property
  def tp_single_tile_needs_pad(self) -> bool:
    """Whether single-tile sort must right-pad keys to full `(8, 128)` pages."""
    return self.spec.num_rows < self.tp_active_blocks * vmem_utils.PAGE_ELEMS

  @property
  def tp_single_tile_needs_tail_pad(self) -> bool:
    """Whether single-tile sort must pad sublane rows up to `TILE_ROWS`."""
    return (
        self.tp_active_blocks * vmem_utils.VREG_SUBLANES < vmem_utils.TILE_ROWS
    )

  @property
  def tp_num_tiles(self) -> int:
    """Number of `(128, 128)` tiles for merge-exchange transpose-planar sort."""
    return pl.cdiv(self.spec.num_rows, vmem_utils.TILE_ELEMS)

  @property
  def tp_me_needs_pad(self) -> bool:
    """Whether merge-exchange sort must right-pad keys to full 16K tiles."""
    return self.spec.num_rows < self.tp_num_tiles * vmem_utils.TILE_ELEMS
