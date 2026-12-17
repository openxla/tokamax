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

"""Tunable parameters and heuristic planner of the input_pack kernel.

`InputPackPlan` exposes optional overrides where `None` delegates to the
heuristic planner, while `ResolvedInputPackPlan` holds the concrete parameters
consumed by config construction and the kernel.
"""

import dataclasses
import math
from typing import Self

import jax
from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.pack import spec as spec_lib


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class InputPackPlan:
  """User-provided plan where None fields are determined by heuristic."""

  tile_rows: int | None = None
  num_buffers: int | None = None
  vmem_limit_bytes: int | None = None
  # Heuristic bounds omitted once resolved.
  max_tile_rows: int | None = None
  vmem_usage_fraction: float | None = None


def sublane_tiling(
    spec: spec_lib.InputPackSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns the row sublane alignment required by input and output dtypes."""
  in_dtype = jax.dtypes.canonicalize_dtype(spec.in_dtype)
  out_dtype = jax.dtypes.canonicalize_dtype(spec.out_dtype)
  return max(
      tpu_info.get_sublane_tiling(in_dtype),
      tpu_info.get_sublane_tiling(out_dtype),
  )


def vmem_chunks(
    spec: spec_lib.InputPackSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns bank-conflict-free VMEM chunk stride for output tiles."""
  chunk_cols = layout_util.get_packing(spec.out_dtype) * tpu_info.num_lanes
  num_physical_chunks = pl.cdiv(
      spec.dim_size + spec.out_spec.quant_col_size, chunk_cols
  )
  return layout_util.to_bank_conflict_aware_stride(
      num_physical_chunks,
      bank_size=tpu_info.num_vmem_banks,
      num_steps=tpu_info.num_sublanes,
  )


def vmem_bytes_per_row(
    spec: spec_lib.InputPackSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns VMEM scratch bytes per row for one input and output buffer slot."""
  in_dtype = jax.dtypes.canonicalize_dtype(spec.in_dtype)
  return (
      spec.dim_size * in_dtype.itemsize
      + vmem_chunks(spec, tpu_info) * tpu_info.sublane_bytes
  )


def scratch_vmem_bytes(
    spec: spec_lib.InputPackSpec,
    *,
    tile_rows: int,
    num_buffers: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns total VMEM scratch bytes for the input and output buffers."""
  return num_buffers * tile_rows * vmem_bytes_per_row(spec, tpu_info)


def _select_tile_rows(
    plan: InputPackPlan,
    *,
    spec: spec_lib.InputPackSpec,
    num_buffers: int,
    max_tile_rows: int,
    vmem_budget_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Selects a sublane-aligned tile size within `vmem_budget_bytes`."""
  sublane_size = sublane_tiling(spec, tpu_info)
  batch_sublanes = max(1, spec.batch_size // sublane_size)
  if plan.tile_rows is None:
    # `block_scaled.rotate_activations` pads each tile to `rotate_row_align`
    # rows; avoid splitting a batch into tiles smaller than that when possible.
    if spec.rotation is not None:
      rotate_row_align = 128
      row_step = max(
          sublane_size,
          min(rotate_row_align, batch_sublanes * sublane_size),
      )
    else:
      row_step = sublane_size
    batch_steps = max(1, spec.batch_size // row_step)
    # Cap at ceil(total_steps / 2) when possible so HBM DMAs overlap with
    # VPU relayout via double buffering without creating a tiny 3rd tile.
    total_steps = pl.cdiv(spec.batch_size, row_step)
    max_tile_steps = max(
        1,
        min(max_tile_rows // row_step, pl.cdiv(total_steps, 2)),
    )
    # Prefer an exact divisor of `batch_steps` when it is at least half of
    # `max_tile_steps` to avoid a partial last tile; otherwise use
    # `max_tile_steps` instead of degrading to single-step tiles.
    gcd_steps = math.gcd(batch_steps, max_tile_steps)
    if spec.batch_size % row_step == 0 and gcd_steps >= max(
        1, max_tile_steps // 2
    ):
      tile_steps = gcd_steps
    else:
      tile_steps = max_tile_steps
    tile_rows = row_step * tile_steps
  else:
    if plan.tile_rows <= 0 or plan.tile_rows % sublane_size != 0:
      raise ValueError(
          f"tile_rows ({plan.tile_rows}) must be a positive multiple of"
          f" sublane_size ({sublane_size}) for {spec.in_dtype} input and"
          f" {spec.out_dtype} output."
      )
    tile_rows = sublane_size * min(
        batch_sublanes, plan.tile_rows // sublane_size
    )

  bytes_per_row = vmem_bytes_per_row(spec, tpu_info)

  while (
      tile_rows > sublane_size
      and num_buffers * tile_rows * bytes_per_row > vmem_budget_bytes
  ):
    tile_rows = max(
        sublane_size, ((tile_rows // sublane_size) // 2) * sublane_size
    )
  return tile_rows


@dataclass_util.resolves_from(
    InputPackPlan,
    dropped=("max_tile_rows", "vmem_usage_fraction"),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedInputPackPlan:
  """Plan with None fields from `InputPackPlan` resolved by heuristic."""

  tile_rows: int
  num_buffers: int
  vmem_limit_bytes: int

  def __post_init__(self) -> None:
    if self.tile_rows <= 0:
      raise ValueError(f"tile_rows ({self.tile_rows}) must be positive.")
    if self.num_buffers <= 0:
      raise ValueError(f"num_buffers ({self.num_buffers}) must be positive.")
    if self.vmem_limit_bytes <= 0:
      raise ValueError(
          f"vmem_limit_bytes ({self.vmem_limit_bytes}) must be positive."
      )

  @classmethod
  def create(
      cls,
      plan: InputPackPlan | None,
      *,
      spec: spec_lib.InputPackSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if plan is None:
      plan = InputPackPlan()

    max_num_buffers = 2 if plan.num_buffers is None else plan.num_buffers
    if max_num_buffers <= 0:
      raise ValueError(f"num_buffers ({max_num_buffers}) must be positive.")

    max_tile_rows = 512 if plan.max_tile_rows is None else plan.max_tile_rows
    if max_tile_rows <= 0:
      raise ValueError(f"max_tile_rows ({max_tile_rows}) must be positive.")

    vmem_usage_fraction = (
        0.75 if plan.vmem_usage_fraction is None else plan.vmem_usage_fraction
    )
    if not 0 < vmem_usage_fraction <= 1:
      raise ValueError(
          f"vmem_usage_fraction ({vmem_usage_fraction}) must be in (0, 1]."
      )

    vmem_budget = tpu_info.vmem_budget_bytes
    vmem_limit_bytes = (
        vmem_budget if plan.vmem_limit_bytes is None else plan.vmem_limit_bytes
    )
    if vmem_limit_bytes <= 0:
      raise ValueError(
          f"vmem_limit_bytes ({vmem_limit_bytes}) must be positive."
      )
    vmem_limit_bytes = min(vmem_limit_bytes, vmem_budget)

    tile_rows = _select_tile_rows(
        plan,
        spec=spec,
        num_buffers=max_num_buffers,
        max_tile_rows=max_tile_rows,
        vmem_budget_bytes=int(vmem_limit_bytes * vmem_usage_fraction),
        tpu_info=tpu_info,
    )
    num_tiles = pl.cdiv(spec.batch_size, tile_rows)
    num_buffers = max(1, min(num_tiles, max_num_buffers))
    needed_vmem = scratch_vmem_bytes(
        spec, tile_rows=tile_rows, num_buffers=num_buffers, tpu_info=tpu_info
    )
    if needed_vmem > vmem_limit_bytes:
      raise ValueError(
          f"input_pack needs {needed_vmem} bytes of VMEM for"
          f" tile_rows={tile_rows} with {num_buffers} buffers"
          f" (dim_size={spec.dim_size}), over the limit of"
          f" {vmem_limit_bytes} bytes."
      )
    return cls(
        tile_rows=tile_rows,
        num_buffers=num_buffers,
        vmem_limit_bytes=vmem_limit_bytes,
    )
