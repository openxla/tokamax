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
"""Tunable parameters and hardware-derived planner of routing_sort."""

import dataclasses
import enum
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


class RoutingSortBackend(enum.StrEnum):
  """Sort execution backend."""

  XLA = enum.auto()
  TRANSPOSE_PLANAR = enum.auto()


class RoutingHistogramBackend(enum.StrEnum):
  """Expert histogram execution backend."""

  ONE_HOT = enum.auto()


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingSortPlan:
  """User-provided plan where None fields are determined by heuristic."""

  sort_backend: RoutingSortBackend | None = None
  histogram_backend: RoutingHistogramBackend | None = None
  vmem_limit_bytes: int | None = None
  vmem_usage_fraction: float | None = None


def tile_elems(tpu_info: extended_tpu_info.ExtendedTpuInfo) -> int:
  """Returns elements in one square `(num_lanes, num_lanes)` tile."""
  return tpu_info.num_lanes * tpu_info.num_lanes


def dedicated_sparsecore_lanes(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int | None:
  """Returns SparseCore lane count on chips supporting 1D sort offload."""
  sc_lanes = tpu_info.sparse_core_lanes
  if sc_lanes is None:
    return None
  if (
      tpu_info.sparse_core_num_cores < 1
      or tpu_info.sparse_core_num_subcores < tpu_info.num_lanes // sc_lanes
  ):
    return None
  return sc_lanes


def sparsecore_sort_min_elems(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int | None:
  """Returns minimum rows where XLA offloads 1D `int32` sort to SparseCore."""
  sc_lanes = dedicated_sparsecore_lanes(tpu_info)
  if sc_lanes is None:
    return None
  # Scales inversely with SparseCore vector width: 8 tiles (128K) at 16 lanes
  # (v7/v7x/8t) and 16 tiles (256K) at 8 lanes (v5p/v6e).
  return max(1, tpu_info.num_lanes // sc_lanes) * tile_elems(tpu_info)


def transpose_planar_min_elems(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns exclusive row floor for default `TRANSPOSE_PLANAR` dispatch."""
  page_elems = 8 * 128
  return 2 * min(tpu_info.vreg_elems, page_elems)


def transpose_planar_vmem_bytes(
    num_rows: int,
    *,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    need_row_group: bool,
) -> int:
  """Returns estimated VMEM bytes required by transpose-planar sort."""
  page_elems = 8 * 128
  tile_elems_16k = 128 * 128
  num_buffers = 2 + int(need_row_group)
  if num_rows <= tile_elems_16k:
    active_blocks = max(1, pl.cdiv(num_rows, page_elems))
    padded_elems = active_blocks * page_elems
    scratch_elems = tile_elems_16k
  else:
    num_tiles = pl.cdiv(num_rows, tile_elems_16k)
    padded_elems = num_tiles * tile_elems_16k
    scratch_elems = 2 * tile_elems_16k
  return (num_buffers * padded_elems + scratch_elems) * tpu_info.word_bytes


def fits_transpose_planar_vmem(
    num_rows: int,
    *,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    need_row_group: bool,
    vmem_limit_bytes: int,
    vmem_usage_fraction: float = 0.25,
) -> bool:
  """Returns whether transpose-planar sort fits inside the VMEM budget."""
  budget = int(vmem_limit_bytes * vmem_usage_fraction)
  needed = transpose_planar_vmem_bytes(
      num_rows, tpu_info=tpu_info, need_row_group=need_row_group
  )
  return needed <= budget


@dataclass_util.resolves_from(
    RoutingSortPlan, dropped=("vmem_usage_fraction",)
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutingSortPlan:
  """Concrete execution plan resolved from `RoutingSortPlan`."""

  sort_backend: RoutingSortBackend
  histogram_backend: RoutingHistogramBackend
  vmem_limit_bytes: int | None

  def __post_init__(self) -> None:
    if self.vmem_limit_bytes is not None and self.vmem_limit_bytes <= 0:
      raise ValueError(
          f"vmem_limit_bytes ({self.vmem_limit_bytes}) must be positive."
      )

  @classmethod
  def create(
      cls,
      plan: RoutingSortPlan | None,
      *,
      spec: spec_lib.RoutingSortSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
  ) -> Self:
    """Resolves unset plan fields from `spec` and hardware `tpu_info`."""
    if plan is None:
      plan = RoutingSortPlan()
    vmem_limit, vmem_usage_fraction = _resolve_vmem_budget(plan, tpu_info)
    sc_min = None if tpu_info is None else sparsecore_sort_min_elems(tpu_info)
    sort_backend = _resolve_sort_backend(
        plan.sort_backend,
        spec=spec,
        tpu_info=tpu_info,
        sc_min=sc_min,
        vmem_limit=vmem_limit,
        vmem_usage_fraction=vmem_usage_fraction,
    )
    hist_backend = (
        RoutingHistogramBackend.ONE_HOT
        if plan.histogram_backend is None
        else plan.histogram_backend
    )
    return cls(
        sort_backend=sort_backend,
        histogram_backend=hist_backend,
        vmem_limit_bytes=vmem_limit,
    )


def _resolve_vmem_budget(
    plan: RoutingSortPlan,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> tuple[int | None, float]:
  """Validates and resolves `(vmem_limit_bytes, vmem_usage_fraction)`."""
  vmem_usage_fraction = (
      0.25 if plan.vmem_usage_fraction is None else plan.vmem_usage_fraction
  )
  if not 0 < vmem_usage_fraction <= 1:
    raise ValueError(
        f"vmem_usage_fraction ({vmem_usage_fraction}) must be in (0, 1]."
    )
  if plan.vmem_limit_bytes is not None and plan.vmem_limit_bytes <= 0:
    raise ValueError(
        f"vmem_limit_bytes ({plan.vmem_limit_bytes}) must be positive."
    )
  if tpu_info is None:
    return plan.vmem_limit_bytes, vmem_usage_fraction
  vmem_limit = (
      tpu_info.vmem_budget_bytes
      if plan.vmem_limit_bytes is None
      else min(plan.vmem_limit_bytes, tpu_info.vmem_budget_bytes)
  )
  return vmem_limit, vmem_usage_fraction


def _validate_transpose_planar_backend(
    *,
    spec: spec_lib.RoutingSortSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
    vmem_limit: int | None,
    vmem_usage_fraction: float,
) -> None:
  """Validates an explicit `TRANSPOSE_PLANAR` sort backend request."""
  lanes = 128
  if tpu_info is not None and tpu_info.num_lanes != lanes:
    raise ValueError(
        f"TRANSPOSE_PLANAR requires {lanes} lanes, got {tpu_info.num_lanes}."
    )
  if spec.num_rows <= 1:
    return
  if not spec.can_pack_key_pos():
    raise ValueError(
        f"TRANSPOSE_PLANAR cannot pack (N={spec.num_rows},"
        f" E={spec.num_experts}) into signed int32."
    )
  if (
      tpu_info is not None
      and vmem_limit is not None
      and not fits_transpose_planar_vmem(
          spec.num_rows,
          tpu_info=tpu_info,
          need_row_group=spec.need_row_group,
          vmem_limit_bytes=vmem_limit,
          vmem_usage_fraction=vmem_usage_fraction,
      )
  ):
    raise ValueError(
        f"TRANSPOSE_PLANAR for N={spec.num_rows} exceeds VMEM budget"
        f" ({int(vmem_limit * vmem_usage_fraction)} bytes)."
    )


def _resolve_sort_backend(
    requested: RoutingSortBackend | None,
    *,
    spec: spec_lib.RoutingSortSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
    sc_min: int | None,
    vmem_limit: int | None,
    vmem_usage_fraction: float,
) -> RoutingSortBackend:
  """Validates an explicit `sort_backend` or picks a hardware default."""
  if requested == RoutingSortBackend.TRANSPOSE_PLANAR:
    _validate_transpose_planar_backend(
        spec=spec,
        tpu_info=tpu_info,
        vmem_limit=vmem_limit,
        vmem_usage_fraction=vmem_usage_fraction,
    )
  if requested is not None:
    return requested
  if tpu_info is None:
    return RoutingSortBackend.XLA
  lanes = 128
  if (
      tpu_info.num_lanes == lanes
      and spec.num_rows > transpose_planar_min_elems(tpu_info)
      and (sc_min is None or spec.num_rows < sc_min)
      and spec.can_pack_key_pos()
      and vmem_limit is not None
      and fits_transpose_planar_vmem(
          spec.num_rows,
          tpu_info=tpu_info,
          need_row_group=spec.need_row_group,
          vmem_limit_bytes=vmem_limit,
          vmem_usage_fraction=vmem_usage_fraction,
      )
  ):
    return RoutingSortBackend.TRANSPOSE_PLANAR
  return RoutingSortBackend.XLA
