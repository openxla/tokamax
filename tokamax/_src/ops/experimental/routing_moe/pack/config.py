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

"""Resolved static configuration of the input_pack kernel.

Config is the single source of truth that the kernel reads. It assembles the
problem spec and the resolved plan without applying tuning heuristics.
"""

import dataclasses
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.pack import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import spec as spec_lib


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class InputPackConfig:
  """Compile-time static configuration of the `input_pack` kernel."""

  spec: spec_lib.InputPackSpec
  plan: plan_lib.ResolvedInputPackPlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo

  def __post_init__(self) -> None:
    num_lanes = self.tpu_info.num_lanes
    if self.spec.dim_size % num_lanes != 0:
      raise ValueError(
          f"dim_size ({self.spec.dim_size}) must be divisible by num_lanes"
          f" ({num_lanes})."
      )
    if (quant := self.spec.out_quant) is not None:
      if quant.block_size % num_lanes != 0:
        raise NotImplementedError(
            "input_pack requires SubchannelQuantSpec.block_size to be a"
            f" multiple of num_lanes ({num_lanes}). Got"
            f" block_size={quant.block_size}."
        )
    if (
        self.spec.rotation is not None
        and not self.tpu_info.supports_block_scaled
    ):
      raise NotImplementedError(
          "input_pack rotation requires TPU_8T or newer. Got"
          f" {self.tpu_info.chip_version}."
      )

  @classmethod
  def create(
      cls,
      *,
      spec: spec_lib.InputPackSpec,
      plan: plan_lib.ResolvedInputPackPlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Assembles the config from the spec and the resolved plan."""
    return cls(spec=spec, plan=plan, tpu_info=tpu_info)

  @property
  def num_tiles(self) -> int:
    return pl.cdiv(self.spec.batch_size, self.plan.tile_rows)

  @property
  def num_active_buffers(self) -> int:
    return min(self.plan.num_buffers, self.num_tiles)

  @property
  def kernel_name(self) -> str:
    name = (
        f"input_pack_b{self.spec.batch_size}_d{self.spec.dim_size}"
        f"_t{self.plan.tile_rows}"
    )
    if (quant := self.spec.out_quant) is not None:
      name += f"_q{self.spec.out_dtype}_bs{quant.block_size}"
    if self.spec.rotation is not None:
      name += f"_r{self.spec.rotation}"
    return name
