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
"""Tunable plan and resolved static config for the group union Pallas kernel."""

import dataclasses
import json
from typing import ClassVar, Self

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.group_union import spec as spec_lib
from tokamax._src.ops.experimental.sorting import vmem_utils


def _num_r_for(union_spec: spec_lib.GroupUnionSpec) -> int:
  """Returns the padded power-of-two `(8, 128)` input VREG count `R`."""
  return pl.next_power_of_2(
      pl.cdiv(union_spec.group_size * union_spec.topk, vmem_utils.PAGE_ELEMS)
  )


def _validate_hardware(
    union_spec: spec_lib.GroupUnionSpec,
    num_r: int,
    tpu_info: pltpu.TpuInfo | None,
) -> None:
  """Raises `NotImplementedError` if TPU tiling or `R` exceeds kernel limits."""
  if tpu_info is not None:
    expected = (vmem_utils.VREG_SUBLANES, vmem_utils.VREG_LANES)
    tiling = (
        tpu_info.get_sublane_tiling(jnp.dtype(jnp.int32)),
        tpu_info.num_lanes,
    )
    if tiling != expected:
      raise NotImplementedError(
          f"group_union_pallas_tc requires int32 tiling {expected}, got"
          f" {tiling}."
      )
  max_vregs = vmem_utils.TILE_ROWS // vmem_utils.VREG_SUBLANES
  if num_r > max_vregs:
    raise NotImplementedError(
        "group_union_pallas_tc supports padded group_size * topk <= "
        f"{max_vregs * vmem_utils.PAGE_ELEMS} (R <= {max_vregs}), got"
        f" group_size={union_spec.group_size}, topk={union_spec.topk}"
        f" (R={num_r})."
    )


def _select_batch_groups(
    *,
    num_groups: int,
    num_r: int,
    interpret: bool,
) -> int:
  """Selects heuristic lockstep `batch_groups` (`tg`) within VREG caps."""
  if interpret:
    return 1
  # Cap lockstep VREGs at 64 (`tg * R <= 64`) and `tg <= 16` to hide XLU
  # latency without spilling VREGs into VMEM.
  max_groups = min(16, vmem_utils.VREG_LANES, 64 // num_r, max(num_groups, 1))
  return 1 << (max(max_groups, 1).bit_length() - 1)


@dataclasses.dataclass(frozen=True, kw_only=True)
class GroupUnionPlan:
  """Optional tuning overrides where `None` delegates to heuristics.

  Attributes:
    batch_groups: Power-of-two lockstep groups processed per kernel step (`tg`).
    vmem_limit_bytes: Optional explicit Mosaic VMEM cap in bytes.
  """

  batch_groups: int | None = None
  vmem_limit_bytes: int | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class GroupUnionConfig:
  """Compile-time static configuration of the `group_union_pallas_tc` kernel."""

  SUBLANES: ClassVar[int] = vmem_utils.VREG_SUBLANES
  LANES: ClassVar[int] = vmem_utils.VREG_LANES
  VREG_ELEMS: ClassVar[int] = vmem_utils.PAGE_ELEMS
  PACKED_MASK_BITS: ClassVar[int] = 16

  spec: spec_lib.GroupUnionSpec
  batch_groups: int
  vmem_limit_bytes: int | None
  tpu_info: pltpu.TpuInfo | None
  interpret: bool

  def __post_init__(self) -> None:
    _validate_hardware(self.spec, self.num_r, self.tpu_info)
    if (
        not 1 <= self.batch_groups <= self.LANES
        or (self.batch_groups & (self.batch_groups - 1)) != 0
    ):
      raise ValueError(
          f"Expected power-of-two batch_groups in 1..{self.LANES}, got"
          f" {self.batch_groups}."
      )
    if self.vmem_limit_bytes is not None and self.vmem_limit_bytes <= 0:
      raise ValueError(
          f"Expected vmem_limit_bytes > 0, got {self.vmem_limit_bytes}."
      )

  @classmethod
  def create(
      cls,
      *,
      union_spec: spec_lib.GroupUnionSpec,
      plan: GroupUnionPlan | None = None,
      tpu_info: pltpu.TpuInfo | None = None,
      interpret: bool = False,
  ) -> Self:
    """Resolves the plan and builds a validated kernel config."""
    plan = GroupUnionPlan() if plan is None else plan
    if plan.batch_groups is not None:
      batch_groups = plan.batch_groups
    else:
      batch_groups = _select_batch_groups(
          num_groups=union_spec.num_groups,
          num_r=_num_r_for(union_spec),
          interpret=interpret,
      )
    return cls(
        spec=union_spec,
        batch_groups=batch_groups,
        vmem_limit_bytes=plan.vmem_limit_bytes,
        tpu_info=tpu_info,
        interpret=interpret,
    )

  @property
  def num_r(self) -> int:
    return _num_r_for(self.spec)

  @property
  def kernel_max_union_blocks(self) -> int:
    return min(self.spec.max_union_blocks, self.spec.lossless_width)

  @property
  def num_out_tiles(self) -> int:
    return pl.cdiv(self.kernel_max_union_blocks, self.VREG_ELEMS)

  @property
  def padded_groups(self) -> int:
    return pl.cdiv(self.spec.num_groups, self.batch_groups) * self.batch_groups

  @property
  def num_batches(self) -> int:
    return self.padded_groups // self.batch_groups

  @property
  def use_packed_compaction(self) -> bool:
    return self.spec.group_size <= self.PACKED_MASK_BITS

  @property
  def kernel_name(self) -> str:
    return (
        f"qsa_group_union_tc_g{self.spec.num_groups}"
        f"_bq{self.spec.group_size}_k{self.spec.topk}"
        f"_cr{self.spec.compress_ratio}_w{self.spec.max_union_blocks}"
        f"_b{self.batch_groups}"
    )

  def xprof_metadata(self) -> dict[str, str]:
    """Returns JSON-serialized config metadata for XProf."""

    def to_json(obj: object) -> object:
      if isinstance(obj, pltpu.TpuInfo):
        return str(obj.chip_version)
      if dataclasses.is_dataclass(obj):
        return vars(obj)
      return str(obj)

    return {"xprof_metadata": json.dumps(self, default=to_json)}
