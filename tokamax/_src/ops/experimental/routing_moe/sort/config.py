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
  def sc_padded_rows(self) -> int:
    """Row count padded up to `plan.sc_pad_alignment`."""
    align = self.plan.sc_pad_alignment
    return pl.cdiv(self.spec.num_rows, align) * align

  @property
  def sc_needs_pad(self) -> bool:
    """Whether SparseCore-aligned sort must right-pad keys."""
    return self.spec.num_rows < self.sc_padded_rows

  @property
  def factored_mxu_lo_bits(self) -> int:
    """Low-digit bit width for sqrt-factored MXU histogram."""
    return self.spec.default_factored_mxu_lo_bits

  @property
  def factored_mxu_lo_size(self) -> int:
    """Number of low-digit bins for sqrt-factored MXU histogram."""
    return 1 << self.factored_mxu_lo_bits

  @property
  def factored_mxu_hi_size(self) -> int:
    """Number of high-digit bins for sqrt-factored MXU histogram."""
    return pl.cdiv(self.spec.num_experts, self.factored_mxu_lo_size)
