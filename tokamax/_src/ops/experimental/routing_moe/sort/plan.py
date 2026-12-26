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

import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


class RoutingSortBackend(enum.StrEnum):
  """Sort execution backend."""

  XLA = enum.auto()
  SPARSECORE_ALIGNED = enum.auto()


class RoutingHistogramBackend(enum.StrEnum):
  """Expert histogram execution backend."""

  ONE_HOT = enum.auto()
  FACTORED_MXU = enum.auto()


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingSortPlan:
  """User-provided plan where None fields are determined by heuristic."""

  sort_backend: RoutingSortBackend | None = None
  histogram_backend: RoutingHistogramBackend | None = None
  sc_pad_alignment: int | None = None

  def __post_init__(self) -> None:
    if self.sc_pad_alignment is not None and self.sc_pad_alignment <= 0:
      raise ValueError(
          f"sc_pad_alignment ({self.sc_pad_alignment}) must be positive."
      )


def get_active_tpu_info() -> extended_tpu_info.ExtendedTpuInfo | None:
  """Returns active `ExtendedTpuInfo`, or `None` on non-TPU hosts."""
  try:
    return extended_tpu_info.get_extended_tpu_info()
  except (ValueError, RuntimeError):
    return None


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


def one_hot_max_elems(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns maximum rows where dense `one_hot` beats factored MXU."""
  # Swept on TPU7x; not yet verified on 16-sublane hardware.
  return 2 * tpu_info.vreg_elems


def one_hot_max_experts(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns maximum experts where dense `one_hot` matches factored MXU."""
  # Swept on TPU7x; not yet verified on 16-sublane hardware.
  return max(1, tpu_info.num_lanes // 4)


def max_exact_f32_count() -> int:
  """Returns largest consecutive integer exact in `float32` accumulation."""
  return 1 << (jnp.finfo(jnp.float32).nmant + 1)


@dataclass_util.resolves_from(RoutingSortPlan)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutingSortPlan:
  """Concrete execution plan resolved from `RoutingSortPlan`."""

  sort_backend: RoutingSortBackend
  histogram_backend: RoutingHistogramBackend
  sc_pad_alignment: int

  def __post_init__(self) -> None:
    if self.sc_pad_alignment <= 0:
      raise ValueError(
          f"sc_pad_alignment ({self.sc_pad_alignment}) must be positive."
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
    max_exact = max_exact_f32_count()
    if (
        plan.histogram_backend == RoutingHistogramBackend.FACTORED_MXU
        and spec.num_rows > max_exact
    ):
      raise ValueError(
          f"FACTORED_MXU supports num_rows <= {max_exact}, got"
          f" {spec.num_rows}."
      )

    if tpu_info is None:
      return cls(
          sort_backend=(
              RoutingSortBackend.XLA
              if plan.sort_backend is None
              else plan.sort_backend
          ),
          histogram_backend=(
              RoutingHistogramBackend.ONE_HOT
              if plan.histogram_backend is None
              else plan.histogram_backend
          ),
          sc_pad_alignment=(
              1 if plan.sc_pad_alignment is None else plan.sc_pad_alignment
          ),
      )

    sc_lanes = dedicated_sparsecore_lanes(tpu_info)
    sc_min = sparsecore_sort_min_elems(tpu_info)
    sc_align = (
        (sc_lanes or 1)
        if plan.sc_pad_alignment is None
        else plan.sc_pad_alignment
    )

    if plan.sort_backend is not None:
      sort_backend = plan.sort_backend
    elif sc_min is not None and spec.num_rows >= sc_min:
      sort_backend = RoutingSortBackend.SPARSECORE_ALIGNED
    else:
      sort_backend = RoutingSortBackend.XLA

    if plan.histogram_backend is not None:
      hist_backend = plan.histogram_backend
    elif (
        spec.num_rows > one_hot_max_elems(tpu_info)
        and spec.num_rows <= max_exact_f32_count()
        and spec.num_experts > one_hot_max_experts(tpu_info)
    ):
      hist_backend = RoutingHistogramBackend.FACTORED_MXU
    else:
      hist_backend = RoutingHistogramBackend.ONE_HOT

    return cls(
        sort_backend=sort_backend,
        histogram_backend=hist_backend,
        sc_pad_alignment=sc_align,
    )
