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
"""Tunable parameters and heuristic planner of the routing sort subkernel.

`RoutePlan` exposes optional overrides where `None` delegates to heuristics,
while `ResolvedRoutePlan` holds concrete parameters consumed by config
construction and the kernel.
"""

import dataclasses
import enum
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.route import spec as spec_lib


class RouteMethod(enum.StrEnum):
  """Backend implementation used to sort routing indices and build metadata."""

  # Single-kernel TensorCore SMEM counting sort + fused tile-metadata build.
  TC_SMEM = enum.auto()
  # Pure-XLA sort_key_val + one_hot; routing_gmm builds tile tables in-kernel.
  XLA = enum.auto()


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutePlan:
  """User-provided plan where None fields are determined by heuristic."""

  method: RouteMethod | None = None
  num_banks: int | None = None
  use_bitmask: bool | None = None
  # Heuristic bound omitted once resolved.
  max_tc_smem_rows: int | None = None

  def __post_init__(self) -> None:
    if self.num_banks is not None and self.num_banks <= 0:
      raise ValueError(f"num_banks must be positive. Got {self.num_banks}.")
    if self.max_tc_smem_rows is not None and self.max_tc_smem_rows < 0:
      raise ValueError(
          f"max_tc_smem_rows must be non-negative. Got {self.max_tc_smem_rows}."
      )


def _align_smem_bytes(num_bytes: int) -> int:
  """Rounds an SMEM buffer size up to Mosaic's 512 B allocation alignment."""
  return pl.align_to(max(num_bytes, 4), 512)


def smem_estimate(
    spec: spec_lib.RouteSpec,
    *,
    num_banks: int,
    use_bitmask: bool,
) -> dict[str, int]:
  """Estimates SMEM allocation sizes in bytes for the TC_SMEM routing kernel."""
  idx_bytes = _align_smem_bytes(4 * spec.num_rows)
  tile_bytes = _align_smem_bytes(4 * spec.max_num_gm)
  scalar_bytes = _align_smem_bytes(4)
  bank_bytes = _align_smem_bytes(4 * (spec.size_local_groups + 1))
  allocs = {
      "topk_indices": idx_bytes,
      "group_offset": scalar_bytes,
      "gather_idx": idx_bytes,
      "scatter_idx": idx_bytes,
      "gm_id_to_group_id": tile_bytes,
      "gm_id_to_m_offset": tile_bytes,
      "gm_id_to_num_rows": tile_bytes,
      "num_gm": scalar_bytes,
      "counts": num_banks * bank_bytes,
      "write_ptrs": num_banks * bank_bytes,
  }
  if use_bitmask:
    allocs["active_mask"] = num_banks * _align_smem_bytes(
        4 * (spec.num_mask_words + 1)
    )
  return allocs


def _default_use_bitmask(spec: spec_lib.RouteSpec) -> bool:
  """Returns whether active-expert bitmasking beats a direct static scan."""
  # TODO: Empirical thresholds from TPU7x sweeps; revisit on other chips.
  if spec.size_local_groups <= 64:
    return False
  return (
      spec.size_local_groups > 128 or spec.size_local_groups > 2 * spec.num_rows
  )


def _default_num_banks(spec: spec_lib.RouteSpec) -> int:
  """Returns SMEM histogram/write-pointer bank count to hide RMW latency."""
  # TODO: Empirical bank policy from TPU7x sweeps; revisit on other chips.
  if spec.num_tokens >= 8 and spec.num_rows >= 2 * spec.size_local_groups:
    return 4
  return 1


def default_max_tc_smem_rows(plan: RoutePlan | None) -> int:
  """Returns the row-count cutoff for auto-selecting `RouteMethod.TC_SMEM`."""
  if plan is not None and plan.max_tc_smem_rows is not None:
    return plan.max_tc_smem_rows
  # TODO: Empirical cutoff from TPU7x sweeps; revisit on other chips.
  return 512


def validate_smem_budget(
    spec: spec_lib.RouteSpec,
    *,
    num_banks: int,
    use_bitmask: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> None:
  """Raises `ValueError` if TC_SMEM allocations exceed `smem_budget_bytes`."""
  needed_smem = sum(
      smem_estimate(spec, num_banks=num_banks, use_bitmask=use_bitmask).values()
  )
  if needed_smem > tpu_info.smem_budget_bytes:
    raise ValueError(
        f"TC_SMEM routing needs an estimated {needed_smem} bytes of SMEM,"
        f" exceeding the budget of {tpu_info.smem_budget_bytes} bytes."
    )


def _resolve_method(
    plan: RoutePlan,
    *,
    spec: spec_lib.RouteSpec,
    num_banks: int,
    use_bitmask: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> RouteMethod:
  """Resolves routing method, enforcing `tpu_info.smem_budget_bytes`."""
  if plan.method is None:
    max_rows = default_max_tc_smem_rows(plan)
    method = (
        RouteMethod.TC_SMEM if spec.num_rows <= max_rows else RouteMethod.XLA
    )
  else:
    method = plan.method
  if method != RouteMethod.TC_SMEM:
    return method

  try:
    validate_smem_budget(
        spec, num_banks=num_banks, use_bitmask=use_bitmask, tpu_info=tpu_info
    )
  except ValueError:
    if plan.method is None:
      return RouteMethod.XLA
    raise
  return method


@dataclass_util.resolves_from(RoutePlan, dropped=("max_tc_smem_rows",))
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutePlan:
  """Plan with None fields from `RoutePlan` resolved by heuristic."""

  method: RouteMethod
  num_banks: int
  use_bitmask: bool

  def __post_init__(self) -> None:
    if self.num_banks <= 0:
      raise ValueError(f"num_banks must be positive. Got {self.num_banks}.")

  @classmethod
  def create(
      cls,
      plan: RoutePlan | Self | None,
      *,
      spec: spec_lib.RouteSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if isinstance(plan, cls):
      return plan
    if plan is None:
      plan = RoutePlan()
    if spec.num_rows == 0:
      return cls(method=RouteMethod.XLA, num_banks=1, use_bitmask=False)

    num_banks = (
        _default_num_banks(spec) if plan.num_banks is None else plan.num_banks
    )
    use_bitmask = (
        _default_use_bitmask(spec)
        if plan.use_bitmask is None
        else plan.use_bitmask
    )
    method = _resolve_method(
        plan,
        spec=spec,
        num_banks=num_banks,
        use_bitmask=use_bitmask,
        tpu_info=tpu_info,
    )
    return cls(method=method, num_banks=num_banks, use_bitmask=use_bitmask)
