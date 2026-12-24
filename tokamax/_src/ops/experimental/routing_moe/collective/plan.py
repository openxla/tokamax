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
"""Tunable parameters and planner for the MoE input collective."""

import dataclasses
import enum
from typing import Literal, Self

import jax
from tokamax._src.ops.experimental.routing_moe.collective import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


class InputCollectiveMode(enum.StrEnum):
  """Collective implementation used to send input activations."""

  # XLA all-gather across reduction_axis.
  XLA_ALL_GATHER = enum.auto()
  # Preferred ragged all-to-all based on HW capability.
  ALL2ALL = enum.auto()
  # SparseCore ragged all-to-all.
  SC_ALL2ALL = enum.auto()
  # CAE ragged all-to-all. Raises NotImplementedError until implemented.
  # TODO: Add support for CAE all-to-all.
  CAE_ALL2ALL = enum.auto()


type ResolvedInputCollectiveMode = Literal[
    InputCollectiveMode.XLA_ALL_GATHER,
    InputCollectiveMode.SC_ALL2ALL,
    InputCollectiveMode.CAE_ALL2ALL,
]


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class InputCollectivePlan:
  """User-provided plan where None fields will be determined by heuristic."""

  # Defaults to XLA_ALL_GATHER when None.
  mode: InputCollectiveMode | None = None
  # Number of distinct phases of ragged all-to-all grouped by local experts.
  num_phases: int | None = None
  # Fraction of per-worker VMEM used for all-to-all buffers, in (0, 1].
  vmem_usage_fraction: float | None = None


def _all2all_ineligibility_reason(
    label: str,
    spec: spec_lib.InputCollectiveSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> str | None:
  """Returns why SparseCore all-to-all is unavailable, or None if eligible."""
  # TODO: Remove all these constraints (Except for HW limitations).
  if spec.num_local_experts is None:
    return f"{label} requires num_local_experts."
  if spec.ep_size <= 1:
    return f"{label} requires ep_size > 1, got {spec.ep_size}."
  if len(spec.ep_axis) != 1:
    return (
        f"{label}: multi-axis EP is not implemented, got"
        f" ep_axis={spec.ep_axis}."
    )
  if spec.tp_size > 1:
    return f"{label}: hybrid TP is not implemented, got tp_size={spec.tp_size}."
  if tpu_info is None:
    return f"{label} requires target tpu_info."
  if tpu_info.sparse_core is None:
    return (
        f"{label} requires SparseCore, which is not present on"
        f" {tpu_info.chip_version}."
    )
  if tpu_info.num_cores != 1:
    return (
        f"{label}: multi-core TensorCore is not implemented, got"
        f" num_cores={tpu_info.num_cores}."
    )
  # TODO: Remove once minimum JAX >= 0.12.1.
  if jax.__version_info__ < (0, 12, 1):
    return f"{label} requires JAX >= 0.12.1, got {jax.__version__}."
  return None


def _validate_num_phases(
    num_phases: int | None, spec: spec_lib.InputCollectiveSpec
) -> None:
  """Validates num_phases against spec when specified."""
  if num_phases is None:
    return
  if num_phases <= 0:
    raise ValueError(f"num_phases ({num_phases}) must be positive.")
  if spec.num_local_experts is not None and num_phases > spec.num_local_experts:
    raise ValueError(
        f"num_phases ({num_phases}) must not exceed num_local_experts"
        f" ({spec.num_local_experts})."
    )


def _validate_vmem_usage_fraction(vmem_usage_fraction: float | None) -> None:
  """Validates vmem_usage_fraction is in (0, 1] when specified."""
  if vmem_usage_fraction is not None and not 0 < vmem_usage_fraction <= 1:
    raise ValueError(
        f"vmem_usage_fraction ({vmem_usage_fraction}) must be in (0, 1]."
    )


def _resolve_mode(
    plan_mode: InputCollectiveMode | None,
    *,
    spec: spec_lib.InputCollectiveSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> ResolvedInputCollectiveMode:
  """Resolves an explicit InputCollectiveMode or defaults to XLA_ALL_GATHER."""
  match plan_mode:
    case None | InputCollectiveMode.XLA_ALL_GATHER:
      return InputCollectiveMode.XLA_ALL_GATHER
    case (InputCollectiveMode.ALL2ALL | InputCollectiveMode.SC_ALL2ALL) as mode:
      reason = _all2all_ineligibility_reason(mode.name, spec, tpu_info)
      if reason is not None:
        raise NotImplementedError(reason)
      return InputCollectiveMode.SC_ALL2ALL
    case InputCollectiveMode.CAE_ALL2ALL:
      raise NotImplementedError("CAE_ALL2ALL is not yet implemented.")


@dataclass_util.resolves_from(InputCollectivePlan)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedInputCollectivePlan:
  """Plan with None fields from user-provided plan resolved by heuristic."""

  mode: ResolvedInputCollectiveMode
  num_phases: int | None
  # Fraction of per-worker VMEM used for all-to-all. None for XLA_ALL_GATHER.
  vmem_usage_fraction: float | None

  def __post_init__(self) -> None:
    if self.mode == InputCollectiveMode.ALL2ALL:
      raise ValueError(
          "ResolvedInputCollectivePlan.mode must be a concrete mode, got"
          " ALL2ALL."
      )
    if self.num_phases is not None:
      if self.num_phases <= 0:
        raise ValueError(f"num_phases ({self.num_phases}) must be positive.")
      if self.mode == InputCollectiveMode.XLA_ALL_GATHER:
        raise ValueError(
            "num_phases requires SC_ALL2ALL or CAE_ALL2ALL, got"
            f" {self.mode.name}."
        )
    if self.vmem_usage_fraction is not None:
      _validate_vmem_usage_fraction(self.vmem_usage_fraction)
      if self.mode == InputCollectiveMode.XLA_ALL_GATHER:
        raise ValueError(
            "vmem_usage_fraction requires SC_ALL2ALL or CAE_ALL2ALL, got"
            f" {self.mode.name}."
        )
    elif self.mode != InputCollectiveMode.XLA_ALL_GATHER:
      raise ValueError(f"vmem_usage_fraction must be set for {self.mode.name}.")

  @classmethod
  def create(
      cls,
      plan: InputCollectivePlan | None,
      *,
      spec: spec_lib.InputCollectiveSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Resolves unset fields and raises on incompatible overrides."""
    if plan is None:
      plan = InputCollectivePlan()

    _validate_num_phases(plan.num_phases, spec)
    _validate_vmem_usage_fraction(plan.vmem_usage_fraction)
    mode = _resolve_mode(plan.mode, spec=spec, tpu_info=tpu_info)
    vmem_usage_fraction = plan.vmem_usage_fraction
    if (
        vmem_usage_fraction is None
        and mode != InputCollectiveMode.XLA_ALL_GATHER
    ):
      vmem_usage_fraction = 0.75
    return cls(
        mode=mode,
        num_phases=plan.num_phases,
        vmem_usage_fraction=vmem_usage_fraction,
    )
