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
import json
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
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
    match self.spec.out_quant:
      case None:
        pass
      case tensor_spec.SubchannelQuantSpec(block_size=block_size):
        if block_size % num_lanes != 0:
          raise NotImplementedError(
              "input_pack requires SubchannelQuantSpec.block_size to be a"
              f" multiple of num_lanes ({num_lanes}). Got"
              f" block_size={block_size}."
          )
      case tensor_spec.CompactBlockScaledQuantSpec():
        if not self.tpu_info.supports_block_scaled:
          raise NotImplementedError(
              "Block-scaled quantization requires TPU_8T or newer. Got"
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
  def in_rows(self) -> int:
    """The kernel input row count after padding up to `tile_rows`."""
    return max(self.spec.batch_size, self.plan.tile_rows)

  @property
  def clamp_in_tail(self) -> bool:
    """Whether input DMA must clamp the final tile to `in_rows`."""
    return self.in_rows % self.plan.tile_rows != 0

  @property
  def clamp_out_tail(self) -> bool:
    """Whether output DMA must clamp the final tile to `spec.batch_size`."""
    return self.spec.batch_size % self.plan.tile_rows != 0

  @property
  def vmem_chunks(self) -> int:
    """The bank-conflict-free VMEM chunk stride for output tiles."""
    return plan_lib.vmem_chunks(self.spec, self.tpu_info)

  @property
  def kernel_name(self) -> str:
    name = (
        f"input_pack_b{self.spec.batch_size}_d{self.spec.dim_size}"
        f"_t{self.plan.tile_rows}"
    )
    match self.spec.out_quant:
      case tensor_spec.SubchannelQuantSpec(block_size=block_size):
        name += f"_q{self.spec.out_dtype}_bs{block_size}"
      case tensor_spec.CompactBlockScaledQuantSpec(decontiguize=decontiguize):
        name += f"_q{self.spec.out_dtype}_mx{'_dc' if decontiguize else ''}"
    return name

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""

    def to_json(obj: object) -> object:
      if isinstance(obj, extended_tpu_info.ExtendedTpuInfo):
        return str(obj.chip_version)
      if dataclasses.is_dataclass(obj):
        return vars(obj)
      return str(obj)

    return {"xprof_metadata": json.dumps(self, default=to_json)}
