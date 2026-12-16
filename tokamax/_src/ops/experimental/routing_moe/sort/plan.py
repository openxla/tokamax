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

from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib
from tokamax._src.ops.experimental.sorting import vmem_utils


class RoutingSortBackend(enum.StrEnum):
  """Sort execution backend."""

  XLA = enum.auto()
  ALL_PAIRS = enum.auto()


class RoutingHistogramBackend(enum.StrEnum):
  """Expert histogram execution backend."""

  ONE_HOT = enum.auto()
  FUSED_MXU = enum.auto()


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingSortPlan:
  """User-provided plan where None fields are determined by heuristic."""

  sort_backend: RoutingSortBackend | None = None
  histogram_backend: RoutingHistogramBackend | None = None


def get_active_tpu_info() -> extended_tpu_info.ExtendedTpuInfo | None:
  """Returns active `ExtendedTpuInfo`, or `None` on non-TPU hosts."""
  try:
    return extended_tpu_info.get_extended_tpu_info()
  except (ValueError, RuntimeError):
    return None


def all_pairs_max_elems(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns heuristic row limit for all-pairs sort (two kernel VREG pages)."""
  return 2 * min(tpu_info.vreg_elems, vmem_utils.PAGE_ELEMS)


def all_pairs_capacity_elems() -> int:
  """Returns maximum rows supported when explicitly selecting `ALL_PAIRS`."""
  return vmem_utils.VREG_SUBLANES * vmem_utils.PAGE_ELEMS


def fused_mxu_max_experts(
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> int:
  """Returns maximum experts supported by the fused VREG MXU histogram."""
  if tpu_info is not None:
    sublanes = tpu_info.num_sublanes
    if (
        sublanes % vmem_utils.VREG_SUBLANES == 0
        and vmem_utils.VREG_LANES % sublanes == 0
    ):
      return sublanes * vmem_utils.VREG_LANES
  return vmem_utils.PAGE_ELEMS


@dataclass_util.resolves_from(RoutingSortPlan)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutingSortPlan:
  """Concrete execution plan resolved from `RoutingSortPlan`."""

  sort_backend: RoutingSortBackend
  histogram_backend: RoutingHistogramBackend

  def __post_init__(self) -> None:
    if (
        self.histogram_backend == RoutingHistogramBackend.FUSED_MXU
        and self.sort_backend != RoutingSortBackend.ALL_PAIRS
    ):
      raise ValueError("FUSED_MXU histogram requires sort_backend=ALL_PAIRS.")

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
    sort_backend = _resolve_sort_backend(
        plan.sort_backend, spec=spec, tpu_info=tpu_info
    )
    hist_backend = _resolve_histogram_backend(
        plan.histogram_backend,
        sort_backend=sort_backend,
        spec=spec,
        tpu_info=tpu_info,
    )
    return cls(sort_backend=sort_backend, histogram_backend=hist_backend)


def _resolve_sort_backend(
    requested: RoutingSortBackend | None,
    *,
    spec: spec_lib.RoutingSortSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> RoutingSortBackend:
  """Validates an explicit `sort_backend` or picks a hardware default."""
  ap_cap = all_pairs_capacity_elems()
  lanes = vmem_utils.VREG_LANES
  if requested == RoutingSortBackend.ALL_PAIRS:
    if tpu_info is not None and tpu_info.num_lanes != lanes:
      raise ValueError(
          f"ALL_PAIRS requires {lanes} lanes, got {tpu_info.num_lanes}."
      )
    if spec.num_rows > ap_cap:
      raise ValueError(
          f"ALL_PAIRS supports N <= {ap_cap}, got {spec.num_rows}."
      )
  if requested is not None:
    return requested
  if tpu_info is None:
    return RoutingSortBackend.XLA
  if (
      1 < spec.num_rows <= min(all_pairs_max_elems(tpu_info), ap_cap)
      and tpu_info.num_lanes == lanes
  ):
    return RoutingSortBackend.ALL_PAIRS
  return RoutingSortBackend.XLA


def _resolve_histogram_backend(
    requested: RoutingHistogramBackend | None,
    *,
    sort_backend: RoutingSortBackend,
    spec: spec_lib.RoutingSortSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> RoutingHistogramBackend:
  """Validates an explicit `histogram_backend` or picks a hardware default."""
  max_fused_e = fused_mxu_max_experts(tpu_info)
  if (
      requested == RoutingHistogramBackend.FUSED_MXU
      and spec.num_experts > max_fused_e
  ):
    raise ValueError(
        f"FUSED_MXU supports num_experts <= {max_fused_e}, got"
        f" {spec.num_experts}."
    )
  if requested is not None:
    return requested
  if (
      sort_backend == RoutingSortBackend.ALL_PAIRS
      and spec.num_experts <= max_fused_e
  ):
    return RoutingHistogramBackend.FUSED_MXU
  return RoutingHistogramBackend.ONE_HOT
