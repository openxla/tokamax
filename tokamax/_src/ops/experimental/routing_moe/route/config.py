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
"""Resolved static configuration of the routing sort subkernel.

Config is the single source of truth that the kernel reads. It assembles the
problem spec and the resolved plan without applying tuning heuristics.
"""

import dataclasses

from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.route import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.route import spec as spec_lib


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RouteConfig:
  """Compile-time static configuration of the routing sort subkernel.

  Attributes:
    spec: Validated problem specification for `routing_sort`.
    plan: Concrete resolved routing plan.
    tpu_info: Target TPU hardware metadata used for SMEM budget checks.
  """

  spec: spec_lib.RouteSpec
  plan: plan_lib.ResolvedRoutePlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo

  def __post_init__(self) -> None:
    if self.plan.method == plan_lib.RouteMethod.TC_SMEM:
      if self.spec.num_rows == 0:
        raise ValueError("TC_SMEM routing requires num_rows > 0.")
      plan_lib.validate_smem_budget(
          self.spec,
          num_banks=self.plan.num_banks,
          use_bitmask=self.plan.use_bitmask,
          tpu_info=self.tpu_info,
      )

  @property
  def kernel_name(self) -> str:
    """Returns a descriptive name for the compiled routing sort kernel."""
    return (
        f"routing_sort_tc_smem-t{self.spec.num_tokens}-k{self.spec.topk}"
        f"-g{self.spec.size_local_groups}-tm{self.spec.tile_m}"
    )
