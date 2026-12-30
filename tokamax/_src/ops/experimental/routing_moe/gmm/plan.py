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
"""Tunable parameters and heuristic planner of the routing GMM kernel.

`RoutingGmmPlan` exposes optional overrides where `None` delegates to the
heuristic planner, `GmmPlanDefaults` holds the static and hardware-derived
defaults consulted when fields are unset, and `ResolvedGmmPlan` holds the
concrete parameters consumed by config construction and the kernel. Keeping them
separate avoids carrying `None` unions past planning.
"""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import itertools
from typing import Self

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import roofline
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import sram_estimate


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingGmmPlan:
  """User-provided plan where None fields will be determined by heuristic."""

  tile_m: int | None = None
  tile_k: int | None = None
  tile_k2: int | None = None
  tile_n: int | None = None
  bucket_base: int | None = None
  num_xo_buffers: int | None = None
  num_w_buffers: int | None = None
  num_stash_buffers: int | None = None
  # Accumulator dtype across quantization blocks and K tiles.
  acc_dtype: jax.typing.DTypeLike | None = None
  # Dtype in which inputs are fed to the MXU. Performs dynamic quantization if
  # the dtype does not match with storage dtype.
  matmul_dtype: jax.typing.DTypeLike | None = None
  # Dtype in which the intermediate is fed to the MXU for the fused down
  # projection `w2`.
  w2_matmul_dtype: jax.typing.DTypeLike | None = None
  # Block size if dynamic quantization is performed.
  x_quant_block_size: int | None = None
  # VMEM staging dtype for output tiles before output quantization.
  stash_dtype: jax.typing.DTypeLike | None = None
  # Whether gate/up and down projections run in one fused kernel when w2 is set.
  fuse_up_and_down: bool | None = None
  vmem_limit_bytes: int | None = None
  # Walk only the groups with rows when building the metadata (needs the
  # row_group input of routing_gmm).
  live_group_walk: bool | None = None
  # Keep routing gather/scatter indices in SMEM instead of streaming from HBM.
  smem_indices: bool | None = None
  # Scan ahead in weight BufferedRefs to deduplicate consecutive expert tiles.
  weight_lookahead: bool | None = None
  # Keep small x in VMEM outside the kernel so rows gather in VMEM.
  prefetched_x: bool | None = None
  # Delay copy_out of the previous tile past k2 slice 0 when k2-tiled.
  delay_copy_out: bool | None = None

  # Meta tuning fields that influence how other tuning fields are chosen.
  # ----------------------------------------------------------------------------
  # These fields bound the heuristic search and are omitted once resolved.
  vmem_usage_fraction: float | None = None
  # Upper bound when num_w_buffers is grown into spare VMEM, so that the next
  # groups' weight DMAs stay in flight during the current group's compute.
  max_num_w_buffers: int | None = None
  # Upper bound when num_xo_buffers is grown into spare VMEM on remote-scatter
  # prefill.
  max_num_xo_buffers: int | None = None
  # Upper bound on tile_m for heuristic bucket sizing.
  max_tile_m: int | None = None
  # Upper bound on the number of buckets (tile_m / bucket_base).
  max_num_buckets: int | None = None

  def __post_init__(self) -> None:
    dataclass_util.require_positive(self.tile_m, "tile_m")
    dataclass_util.require_positive(self.tile_k, "tile_k")
    dataclass_util.require_positive(self.tile_k2, "tile_k2")
    dataclass_util.require_positive(self.tile_n, "tile_n")
    dataclass_util.require_positive(self.bucket_base, "bucket_base")
    dataclass_util.require_positive(self.max_num_w_buffers, "max_num_w_buffers")
    dataclass_util.require_positive(
        self.max_num_xo_buffers, "max_num_xo_buffers"
    )
    dataclass_util.require_positive(self.max_tile_m, "max_tile_m")
    dataclass_util.require_positive(self.max_num_buckets, "max_num_buckets")


@dataclass_util.defaults_for(
    RoutingGmmPlan,
    heuristic=(
        "tile_m",
        "tile_k",
        "tile_k2",
        "tile_n",
        "bucket_base",
        "num_xo_buffers",
        "num_w_buffers",
        "matmul_dtype",
        "w2_matmul_dtype",
        "fuse_up_and_down",
        "vmem_limit_bytes",
        "live_group_walk",
        "smem_indices",
        "weight_lookahead",
        "prefetched_x",
        "delay_copy_out",
        "max_num_w_buffers",
    ),
    internal=(
        "base_num_xo_buffers",
        "base_num_w_buffers",
        "delay_copy_out_min_tile_m",
        "roofline_params",
    ),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class GmmPlanDefaults:
  """Static and hardware-derived defaults for unset RoutingGmmPlan fields."""

  # Applied when output quantization is enabled.
  num_stash_buffers: int
  acc_dtype: jnp.dtype
  # Applied when activation subchannel quantization is enabled.
  x_quant_block_size: int
  # Applied when output quantization is enabled.
  stash_dtype: jnp.dtype
  vmem_usage_fraction: float
  max_num_xo_buffers: int
  max_tile_m: int
  max_num_buckets: int
  # Internal planner baselines not exposed as user fields on RoutingGmmPlan.
  # Starting activation buffer count before remote-scatter VMEM growth.
  base_num_xo_buffers: int
  # Starting weight buffer count before spare-VMEM growth.
  base_num_w_buffers: int
  # Minimum tile_m at which copy_out is delayed past k2 slice 0 by default.
  delay_copy_out_min_tile_m: int
  # Empirical roofline cost-model parameters.
  roofline_params: roofline.RooflineModelParams

  @classmethod
  def create(
      cls,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Returns default plan parameters for `tpu_info`.

    Args:
      tpu_info: Optional target TPU hardware info, or `None` when chip-specific
        info is unavailable.
    """
    return cls(
        num_stash_buffers=2,
        acc_dtype=jnp.bfloat16.dtype,
        # TODO: Choose different block size based on HW.
        x_quant_block_size=512,
        stash_dtype=jnp.bfloat16.dtype,
        vmem_usage_fraction=0.9,
        # TODO: Derive the default cap of 16 analytically from
        # remote scatter latency and Mosaic pipeline overhead.
        max_num_xo_buffers=16,
        # TODO: Lift the 256 cap once larger tiles are validated.
        max_tile_m=256,
        # TODO: The default was chosen empirically. Revisit it
        # based on instruction memory size.
        max_num_buckets=2,
        base_num_xo_buffers=3,
        base_num_w_buffers=2,
        delay_copy_out_min_tile_m=64,
        roofline_params=roofline.RooflineModelParams.create(tpu_info),
    )


def _resolve_smem_indices(
    plan: RoutingGmmPlan,
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> bool:
  """Resolves whether routing indices reside entirely in SMEM."""
  if plan.smem_indices is not None:
    return plan.smem_indices
  if (spec.gather is None and spec.scatter is None) or spec.size_out_m <= 0:
    return False
  # Bound `gm_id_to_*` before tiling runs using minimum `tile_m` so SMEM
  # indices stay within smem_budget_bytes for any tiling.
  min_tile_m = plan.tile_m or tpu_info.num_sublanes
  allocs = _estimate_smem_allocations(
      spec,
      tile_m=min_tile_m,
      smem_indices=True,
      num_sent_slots=4,
  )
  return sum(allocs.values()) <= tpu_info.smem_budget_bytes


def _resolve_prefetched_x(
    plan: RoutingGmmPlan,
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    smem_indices: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> bool:
  """Resolves whether `x` is constrained to VMEM for in-VMEM gathering."""
  x, gather = spec.x, spec.gather
  has_local_gather = gather is not None and gather.remote_axis is None
  can_prefetch_x = (
      has_local_gather
      and smem_indices
      and not isinstance(x.quant, tensor_spec.LaneStridedQuantSpec)
      and x.row_size > 0
      and (plan.tile_k is None or plan.tile_k == spec.size_k)
  )
  if plan.prefetched_x is not None:
    if plan.prefetched_x and not can_prefetch_x:
      raise ValueError(
          "prefetched_x=True requires local gather, smem_indices=True,"
          " non-empty x without LaneStrided quantization, and untiled K."
      )
    return plan.prefetched_x
  return can_prefetch_x and x.row_size <= 2 * tpu_info.num_sublanes


def _resolve_vmem_limit_bytes(
    plan: RoutingGmmPlan,
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    prefetched_x: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Resolves the kernel VMEM limit in bytes."""
  vmem_budget = tpu_info.vmem_budget_bytes
  if prefetched_x and plan.vmem_limit_bytes is None:
    return sram_estimate.prefetched_x_vmem_limit_bytes(
        x_row_size=spec.x.row_size,
        x_num_physical_chunks=spec.x.num_physical_chunks,
        tpu_info=tpu_info,
    )
  return min(plan.vmem_limit_bytes or vmem_budget, vmem_budget)


@dataclass_util.resolves_from(
    RoutingGmmPlan,
    dropped=(
        "vmem_usage_fraction",
        "max_num_w_buffers",
        "max_num_xo_buffers",
        "max_tile_m",
        "max_num_buckets",
    ),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedGmmPlan:
  """Plan with None fields from user-provided plan resolved by heuristic."""

  tile_m: int
  tile_k: int
  # It is None unless w2 is fused into the same kernel.
  tile_k2: int | None
  tile_n: int
  bucket_base: int
  num_xo_buffers: int
  num_w_buffers: int
  # It is None unless the output is quantized.
  num_stash_buffers: int | None
  acc_dtype: jnp.dtype
  matmul_dtype: jnp.dtype
  # It is None unless w2 is set.
  w2_matmul_dtype: jnp.dtype | None
  # It is None unless x is dynamically quantized.
  x_quant_block_size: int | None
  # It is None unless the output is quantized.
  stash_dtype: jnp.dtype | None
  fuse_up_and_down: bool
  vmem_limit_bytes: int
  live_group_walk: bool
  smem_indices: bool
  weight_lookahead: bool
  prefetched_x: bool
  delay_copy_out: bool

  @property
  def w_tile_n(self) -> int:
    """Output tile width of the `w` projection."""
    return self.tile_n if self.tile_k2 is None else self.tile_k2

  @property
  def bucket_rows(self) -> list[int]:
    bucket_base = self.bucket_base
    # Explicitly include tile_m in case tile_m % bucket_base != 0.
    return [*range(bucket_base, self.tile_m, bucket_base), self.tile_m]

  @property
  def tile_m_idx(self) -> int:
    # TODO: Fetch this from tpu_info instead of using magic numbers.
    num_lanes = 128
    return pl.cdiv(self.tile_m, num_lanes) * num_lanes

  @property
  def idx_ring_size(self) -> int:
    # Index uses 2 buffers. Despite this, we add at least one more gap to ensure
    # write slot does not overwrite read slot.
    return self.tile_m_idx * max(self.num_xo_buffers, 3)

  @property
  def idx_buffer_size(self) -> int:
    # Add tile_m_idx for "runway" mentioned in IndexBufferedRef docstring.
    return self.idx_ring_size + self.tile_m_idx

  @property
  def num_idx_buffers(self) -> int:
    # We hardcode this and make it immutable since it is load bearing.
    # It is because "2" works correctly for determining a slot index even when
    # a dividend is underflowed uint.
    return 2

  @property
  def num_sent_slots(self) -> int:
    """Number of SMEM histogram slots to keep track of sent rows."""
    # Each per-row remote DMA updates a [size_ep] SMEM histogram via:
    # 1. dynamically indexed load (indexed by destination device),
    # 2. increment by 1 (0 if the DMA is a no-op),
    # 3. dynamically indexed store.
    # Because the index is dynamic, the compiler cannot prove consecutive rows
    # target different devices and serializes them due to a potential RAW
    # hazard. Splitting into 4 separate allocations lets each read-modify-write
    # latency of the instructions to overlap with work on the other slots.
    return 4

  @classmethod
  def create(
      cls,
      plan: RoutingGmmPlan | None,
      *,
      spec: gmm_spec_lib.RoutingGmmSpec,
      out_format: out_format_lib.ResolvedActivationFormat,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if plan is None:
      plan = RoutingGmmPlan()
    defaults = GmmPlanDefaults.create(tpu_info)

    matmul_dtype, acc_dtype, x_quant_block_size = _resolve_dtypes(
        plan,
        defaults=defaults,
        x=spec.x,
        w=spec.w,
        out_format=out_format,
        tpu_info=tpu_info,
    )
    num_stash_buffers, stash_dtype = _resolve_stash(
        plan, defaults=defaults, out_quant=out_format.quant
    )

    live_group_walk = _resolve_live_group_walk(plan, spec=spec)
    smem_indices = _resolve_smem_indices(plan, spec=spec, tpu_info=tpu_info)
    prefetched_x = _resolve_prefetched_x(
        plan, spec=spec, smem_indices=smem_indices, tpu_info=tpu_info
    )

    if spec.w2 is None and plan.tile_k2 is not None:
      raise ValueError("tile_k2 requires w2 to be set.")
    if spec.w2 is None and plan.fuse_up_and_down:
      raise ValueError("fuse_up_and_down=True requires w2 to be set.")
    if spec.w2 is None and plan.w2_matmul_dtype is not None:
      raise ValueError("w2_matmul_dtype requires w2 to be set.")

    vmem_usage_fraction = (
        defaults.vmem_usage_fraction
        if plan.vmem_usage_fraction is None
        else plan.vmem_usage_fraction
    )
    vmem_limit_bytes = _resolve_vmem_limit_bytes(
        plan, spec=spec, prefetched_x=prefetched_x, tpu_info=tpu_info
    )
    effective_vmem_limit_bytes = int(vmem_usage_fraction * vmem_limit_bytes)
    tiling, fuse_up_and_down = resolve_tiling_and_fusion(
        plan,
        defaults=defaults,
        spec=spec,
        matmul_dtype=matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_format.dtype,
        out_quant=out_format.quant,
        num_stash_buffers=num_stash_buffers,
        stash_dtype=stash_dtype,
        prefetched_x=prefetched_x,
        vmem_limit_bytes=effective_vmem_limit_bytes,
        tpu_info=tpu_info,
    )
    if not fuse_up_and_down and plan.w2_matmul_dtype is not None:
      raise ValueError("w2_matmul_dtype requires fuse_up_and_down=True.")
    w2_matmul_dtype = _resolve_w2_matmul_dtype(
        plan,
        x=spec.x,
        w2=spec.w2,
        matmul_dtype=matmul_dtype,
        tile_m=tiling.tile_m,
        tpu_info=tpu_info,
    )
    x_quant_block_size = _default_x_quant_block_size(
        x_quant_block_size,
        defaults=defaults,
        enabled=fuse_up_and_down,
        lhs_dtype=inter_dtype(spec.x),
        matmul_dtype=w2_matmul_dtype,
        w=spec.w2,
    )
    weight_lookahead = _resolve_weight_lookahead(
        plan,
        spec=spec,
        tile_m=tiling.tile_m,
        num_w_buffers=tiling.num_w_buffers,
    )
    num_xo_buffers = tiling.num_xo_buffers
    if spec.w2 is None or fuse_up_and_down:
      num_xo_buffers = _grow_num_xo_buffers(
          plan,
          defaults=defaults,
          tiling=tiling,
          matmul_dtype=matmul_dtype,
          w2_matmul_dtype=w2_matmul_dtype,
          acc_dtype=acc_dtype,
          num_stash_buffers=num_stash_buffers,
          stash_dtype=stash_dtype,
          fuse_up_and_down=fuse_up_and_down,
          smem_indices=smem_indices,
          spec=spec,
          out_format=out_format,
          vmem_limit_bytes=effective_vmem_limit_bytes,
          tpu_info=tpu_info,
      )
    # Keep copy_out on slice 0 for small-m tiles to avoid delaying decode.
    delay_copy_out = (
        tiling.tile_m >= defaults.delay_copy_out_min_tile_m
        if plan.delay_copy_out is None
        else plan.delay_copy_out
    )
    return cls(
        tile_m=tiling.tile_m,
        tile_k=tiling.tile_k,
        tile_k2=tiling.tile_k2,
        tile_n=tiling.tile_n,
        bucket_base=tiling.bucket_base,
        num_xo_buffers=num_xo_buffers,
        num_w_buffers=tiling.num_w_buffers,
        num_stash_buffers=num_stash_buffers,
        acc_dtype=acc_dtype,
        matmul_dtype=matmul_dtype,
        w2_matmul_dtype=w2_matmul_dtype,
        x_quant_block_size=x_quant_block_size,
        stash_dtype=stash_dtype,
        fuse_up_and_down=fuse_up_and_down,
        vmem_limit_bytes=vmem_limit_bytes,
        live_group_walk=live_group_walk,
        smem_indices=smem_indices,
        weight_lookahead=weight_lookahead,
        prefetched_x=prefetched_x,
        delay_copy_out=delay_copy_out,
    )


def check_smem(
    allocations: dict[str, int],
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    *,
    kernel_name: str = "Routing gmm",
) -> None:
  """Raises if the kernel's SMEM `allocations` (bytes) exceed the budget."""
  sram_estimate.check_smem(
      allocations,
      tpu_info=tpu_info,
      kernel_name=kernel_name,
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Tiling:
  """Tile sizes and buffer counts of the routing GMM kernel."""

  tile_m: int
  tile_k: int
  tile_k2: int | None
  tile_n: int
  bucket_base: int
  num_xo_buffers: int
  num_w_buffers: int


def _can_unfuse(
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> bool:
  """Returns whether `spec`'s intermediate width fits compact unfused layout."""
  assert spec.size_k2 is not None
  return spec.size_k2 % tpu_info.num_lanes == 0


def _unfused_specs(
    spec: gmm_spec_lib.RoutingGmmSpec,
) -> tuple[gmm_spec_lib.RoutingGmmSpec, gmm_spec_lib.RoutingGmmSpec]:
  """Splits a fused `w1+w2` spec into its unfused gate/up and down specs."""
  assert spec.w2 is not None
  act_dtype = inter_dtype(spec.x)
  w1_spec = gmm_spec_lib.RoutingGmmSpec(
      x=spec.x,
      w=spec.w,
      w2=None,
      gather=spec.gather,
      scatter=None,
      num_global_groups=spec.num_global_groups,
      fuse_act=spec.fuse_act,
      size_ep=1,
      size_row_group=spec.size_row_group,
  )
  w2_spec = gmm_spec_lib.RoutingGmmSpec(
      x=tensor_spec.ActivationSpec(
          row_size=spec.size_out_m,
          col_size=spec.w2.in_size,
          dtype=act_dtype,
          quant=None,
      ),
      w=spec.w2,
      w2=None,
      gather=None,
      scatter=spec.scatter,
      num_global_groups=spec.num_global_groups,
      fuse_act=None,
      size_ep=spec.size_ep,
      size_row_group=spec.size_row_group,
  )
  return w1_spec, w2_spec


def unfused_plans(
    plan: RoutingGmmPlan,
    spec: gmm_spec_lib.RoutingGmmSpec,
) -> tuple[RoutingGmmPlan, RoutingGmmPlan]:
  """Returns per-projection custom plans for unfused gate/up and down."""
  w1_plan = dataclasses.replace(
      plan,
      num_stash_buffers=None,
      stash_dtype=None,
      tile_n=None,
      smem_indices=(
          None
          if spec.gather is None and spec.scatter is not None
          else plan.smem_indices
      ),
      x_quant_block_size=(
          None if spec.x.quant is not None else plan.x_quant_block_size
      ),
  )
  w2_plan = dataclasses.replace(
      plan,
      tile_k=None,
      prefetched_x=None,
      smem_indices=(
          None
          if spec.scatter is None and spec.gather is not None
          else plan.smem_indices
      ),
  )
  return w1_plan, w2_plan


def _explicit_lane_strided_block_col_size(
    out_quant: out_format_lib.ResolvedQuantFormat | None,
) -> int | None:
  """Returns the fixed `block_col_size` of explicit LaneStrided quant."""
  if isinstance(out_quant, out_format_lib.ResolvedLaneStrided) and isinstance(
      out_quant.block_col_size, int
  ):
    return out_quant.block_col_size
  return None


def _unfused_pair_latency_s(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    matmul_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    out_quant: out_format_lib.ResolvedQuantFormat | None,
    num_stash_buffers: int | None,
    stash_dtype: jnp.dtype | None,
    prefetched_x: bool = False,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[float, Tiling] | None:
  """Returns `(total_latency_s, w1_tiling)` for unfused `(w1, w2)`, or None."""
  if not _can_unfuse(spec, tpu_info):
    return None
  w1_spec, w2_spec = _unfused_specs(spec)
  w1_plan, w2_plan = unfused_plans(plan, spec)
  w2_matmul_dtype = preferred_matmul_x_dtype(
      w2_plan,
      x_dtype=w2_spec.x.dtype,
      w=w2_spec.w,
      tpu_info=tpu_info,
      x_quant=w2_spec.x.quant,
  )
  w1_out_dtype = inter_dtype(spec.x)
  w1_acc_dtype = _resolve_acc_dtype(
      w1_plan,
      defaults=defaults,
      out_dtype=w1_out_dtype,
      has_out_quant=False,
  )
  w1_best = _best_single_tiling(
      w1_plan,
      defaults=defaults,
      spec=w1_spec,
      matmul_dtype=matmul_dtype,
      acc_dtype=w1_acc_dtype,
      out_dtype=w1_out_dtype,
      out_quant=None,
      num_stash_buffers=None,
      stash_dtype=None,
      prefetched_x=prefetched_x,
      vmem_limit_bytes=vmem_limit_bytes,
      tpu_info=tpu_info,
  )
  w2_vmem_limit_bytes = vmem_limit_bytes
  if prefetched_x and plan.vmem_limit_bytes is None:
    w2_vmem_usage_fraction = (
        defaults.vmem_usage_fraction
        if w2_plan.vmem_usage_fraction is None
        else w2_plan.vmem_usage_fraction
    )
    w2_vmem_limit_bytes = int(
        w2_vmem_usage_fraction
        * _resolve_vmem_limit_bytes(
            w2_plan, spec=w2_spec, prefetched_x=False, tpu_info=tpu_info
        )
    )
  w2_best = _best_single_tiling(
      w2_plan,
      defaults=defaults,
      spec=w2_spec,
      matmul_dtype=w2_matmul_dtype,
      acc_dtype=acc_dtype,
      out_dtype=out_dtype,
      out_quant=out_quant,
      num_stash_buffers=num_stash_buffers,
      stash_dtype=stash_dtype,
      prefetched_x=False,
      vmem_limit_bytes=w2_vmem_limit_bytes,
      tpu_info=tpu_info,
  )
  if w1_best is None or w2_best is None:
    return None
  explicit_block_col_size = _explicit_lane_strided_block_col_size(out_quant)
  if (
      explicit_block_col_size is not None
      and w2_best[1].tile_n != explicit_block_col_size
  ):
    return None
  return w1_best[0] + w2_best[0], _finish_single_tiling(plan, spec, w1_best[1])


def _should_try_fused(
    plan: RoutingGmmPlan,
    spec: gmm_spec_lib.RoutingGmmSpec,
    out_quant: out_format_lib.ResolvedQuantFormat | None,
    *,
    force_fused: bool,
) -> bool:
  """Returns whether fused execution is eligible for candidate scoring."""
  if spec.w2 is None or (
      plan.fuse_up_and_down is not None and not plan.fuse_up_and_down
  ):
    return False
  explicit_block_col_size = _explicit_lane_strided_block_col_size(out_quant)
  return force_fused or explicit_block_col_size in (None, spec.size_out_n)


def resolve_tiling_and_fusion(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    matmul_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    out_quant: out_format_lib.ResolvedQuantFormat | None,
    num_stash_buffers: int | None = None,
    stash_dtype: jnp.dtype | None = None,
    prefetched_x: bool = False,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[Tiling, bool]:
  """Selects fusion and tiling minimizing roofline latency within VMEM."""
  force_fused = bool(
      plan.fuse_up_and_down
      or plan.tile_k2 is not None
      or plan.w2_matmul_dtype is not None
  )
  fused = None
  if _should_try_fused(plan, spec, out_quant, force_fused=force_fused):
    fused = _fused_tiling(
        plan,
        defaults=defaults,
        spec=spec,
        matmul_dtype=matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        out_quant=out_quant,
        num_stash_buffers=num_stash_buffers,
        stash_dtype=stash_dtype,
        prefetched_x=prefetched_x,
        vmem_limit_bytes=vmem_limit_bytes,
        tpu_info=tpu_info,
    )
  if fused is not None:
    if force_fused:
      return fused[1], True
    unfused = _unfused_pair_latency_s(
        plan,
        defaults=defaults,
        spec=spec,
        matmul_dtype=matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        out_quant=out_quant,
        num_stash_buffers=num_stash_buffers,
        stash_dtype=stash_dtype,
        prefetched_x=prefetched_x,
        vmem_limit_bytes=vmem_limit_bytes,
        tpu_info=tpu_info,
    )
    if unfused is None or fused[0] <= unfused[0]:
      return fused[1], True
    return unfused[1], False
  if spec.w2 is not None and plan.fuse_up_and_down:
    raise ValueError(
        "fuse_up_and_down=True, but no fused tiling fits the VMEM budget"
        f" of {vmem_limit_bytes} bytes (even with the intermediate dim sliced)."
    )
  if plan.tile_k2 is not None:
    raise ValueError("tile_k2 requires fuse_up_and_down=True.")
  if spec.w2 is not None and not _can_unfuse(spec, tpu_info):
    raise ValueError(
        f"Cannot run unfused with size_k2={spec.size_k2} (must be a multiple"
        f" of {tpu_info.num_lanes})."
    )
  return (
      calculate_tiling(
          plan,
          defaults=defaults,
          spec=spec,
          matmul_dtype=matmul_dtype,
          acc_dtype=acc_dtype,
          out_dtype=out_dtype,
          out_quant=out_quant,
          num_stash_buffers=num_stash_buffers,
          stash_dtype=stash_dtype,
          prefetched_x=prefetched_x,
          vmem_limit_bytes=vmem_limit_bytes,
          tpu_info=tpu_info,
      ),
      False,
  )


def _row_align(
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns row alignment (`2 * num_sublanes` on multi-tile routed ops)."""
  min_tile_m = tpu_info.num_sublanes
  return (
      2 * min_tile_m
      if (spec.has_routed_io and spec.x.row_size > min_tile_m)
      else min_tile_m
  )


def _max_group_rows(
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Rows a tile ever needs, aligned to packed sublane width."""
  row_align = _row_align(spec, tpu_info)
  return row_align * max(1, pl.cdiv(spec.x.row_size, row_align))


def _tile_m_limits(
    plan: RoutingGmmPlan, *, defaults: GmmPlanDefaults
) -> tuple[int, int]:
  """Returns the max tile_m and max number of buckets of the heuristic."""
  max_tile_m = (
      defaults.max_tile_m if plan.max_tile_m is None else plan.max_tile_m
  )
  max_num_buckets = (
      defaults.max_num_buckets
      if plan.max_num_buckets is None
      else plan.max_num_buckets
  )
  return max_tile_m, max_num_buckets


def _use_roofline_tile_m(
    plan: RoutingGmmPlan,
    spec: gmm_spec_lib.RoutingGmmSpec,
    min_tile_m: int,
) -> bool:
  """Returns whether `tile_m` should be chosen by roofline over routed load."""
  return (
      plan.tile_m is None
      and spec.has_routed_io
      and spec.num_global_groups > 0
      and spec.size_out_m > 0
      and spec.x.row_size > 2 * min_tile_m
  )


def _power_of_two_step_downs(start: int, floor_m: int) -> list[int]:
  """Returns `[start]` and descending powers of two down to `floor_m`."""
  vals = [start]
  cur = start
  while cur > floor_m:
    cur = max(1 << ((cur - 1).bit_length() - 1), floor_m)
    vals.append(cur)
  return vals


def _candidate_tile_ms(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> list[int]:
  """Returns valid `tile_m` candidates in descending order."""
  if plan.tile_m is not None:
    return [plan.tile_m]
  max_tile_m, max_num_buckets = _tile_m_limits(plan, defaults=defaults)
  if plan.bucket_base is not None:
    return [
        n * plan.bucket_base
        for n in range(max_num_buckets, 0, -1)
        if n == 1 or n * plan.bucket_base <= max_tile_m
    ]

  min_tile_m = tpu_info.num_sublanes
  row_align = _row_align(spec, tpu_info)
  max_group_rows = _max_group_rows(spec, tpu_info)
  upper = max(
      min_tile_m, (min(max_tile_m, max_group_rows) // min_tile_m) * min_tile_m
  )
  if not _use_roofline_tile_m(plan, spec, min_tile_m):
    return _power_of_two_step_downs(upper, min_tile_m)

  # Step by `row_align` up to `num_lanes` (one `tile_m_idx` width), then by
  # `num_lanes` above it since `[num_lanes, 2 * num_lanes]` bucketing covers
  # intermediate loads without expanding the candidate grid or index ring.
  lanes = tpu_info.num_lanes
  candidates = set(range(row_align, min(lanes, upper) + 1, row_align))
  candidates.update(range(lanes, upper + 1, lanes))
  candidates.add(upper)
  return sorted(candidates, reverse=True)


def k2_slice_holds_whole_scale_words(
    tile_k2: int, size_k2: int, w2: tensor_spec.WeightSpec
) -> bool:
  """Whether a k2 slice holds whole packed subchannel scale words.

  A slice that covers all of k2 always does.

  Args:
    tile_k2: Size of the k2 slice.
    size_k2: Full k2 size.
    w2: Spec of w2, which must use subchannel quantization.

  Returns:
    Whether the slice holds whole packed scale words.
  """
  assert isinstance(w2.quant, tensor_spec.SubchannelQuantSpec)
  if tile_k2 == size_k2:
    return True
  # A slice narrower than a block still loads one block's scale.
  num_blocks = max(1, tile_k2 // w2.quant.block_size)
  return num_blocks % w2.scale_packing == 0


def _tile_k2_fits_w2_quant(
    tile_k2: int, size_k2: int, w2: tensor_spec.WeightSpec
) -> bool:
  """Whether a k2 slice of `tile_k2` is compatible with w2's quantization."""
  if w2.quant is None:
    return True
  if not isinstance(w2.quant, tensor_spec.SubchannelQuantSpec):
    return False
  sizes = (tile_k2, w2.quant.block_size)
  if max(sizes) % min(sizes) != 0:
    return False
  # A slice must hold whole packed scale words unless it covers all of k2.
  return k2_slice_holds_whole_scale_words(tile_k2, size_k2, w2)


def _tile_k2_candidates(
    size_k2: int,
    w2: tensor_spec.WeightSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> list[int]:
  """The k2 tilings the fused kernel accepts, fewest first."""
  candidates = []
  for num_k2_tiles in range(1, pl.cdiv(size_k2, tpu_info.num_lanes) + 1):
    if size_k2 % num_k2_tiles != 0:
      continue
    tile_k2 = size_k2 // num_k2_tiles
    if tile_k2 % tpu_info.num_lanes != 0:
      continue
    if _tile_k2_fits_w2_quant(tile_k2, size_k2, w2):
      candidates.append(tile_k2)
  return candidates


def _candidate_bucket_bases(
    plan: RoutingGmmPlan,
    *,
    tile_m: int,
    spec: gmm_spec_lib.RoutingGmmSpec,
    row_align: int,
    max_num_buckets: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> list[int]:
  """Returns valid `bucket_base` options for `tile_m`."""
  if plan.bucket_base is not None:
    return [plan.bucket_base]
  lanes = tpu_info.num_lanes
  if not spec.has_routed_io:
    if (
        max_num_buckets >= 2
        and tile_m >= 2 * lanes
        and (tile_m // 2) % row_align == 0
    ):
      return [tile_m // 2]
    return [tile_m]
  options = [tile_m]
  if (
      max_num_buckets >= 2
      and tile_m >= lanes
      and (tile_m // 2) % row_align == 0
  ):
    options.append(tile_m // 2)
  return options


def _w_has_small_quant_block(
    w: tensor_spec.WeightSpec, tpu_info: extended_tpu_info.ExtendedTpuInfo
) -> bool:
  """Returns whether w's quant blocks are narrower than the MXU."""
  if not isinstance(w.quant, tensor_spec.SubchannelQuantSpec):
    return False
  return w.quant.block_size < tpu_info.mxu_column_size


def dequantizes_w_before_matmul(
    *,
    x_dtype: jnp.dtype,
    matmul_dtype: jnp.dtype,
    w: tensor_spec.WeightSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    is_prequant: bool = False,
) -> bool:
  """Returns whether `w` is dequantized into `matmul_dtype` before matmul."""
  return (
      not is_prequant
      and matmul_dtype == x_dtype
      and _w_has_small_quant_block(w, tpu_info)
  )


def check_block_scaled_matmul_dtype(dtype: jnp.dtype, name: str) -> None:
  """Raises `ValueError` if `dtype` is not a supported block-scaled LHS."""
  if dtype not in block_scaled.FP8_DTYPES:
    raise ValueError(
        f"Block-scaled {name} must be in {block_scaled.FP8_DTYPES}."
        f" Got {dtype}."
    )


def preferred_matmul_x_dtype(
    plan: RoutingGmmPlan | None,
    *,
    x_dtype: jax.typing.DTypeLike,
    w: tensor_spec.WeightSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    x_quant: tensor_spec.QuantSpec | None = None,
) -> jnp.dtype:
  """Returns the MXU LHS dtype `routing_gmm` uses for `(x_dtype, x_quant, w)`.

  Args:
    plan: Optional GMM plan override, or `None` to use defaults.
    x_dtype: Input activation dtype.
    w: Target weight specification.
    tpu_info: Target TPU hardware info.
    x_quant: Optional quantization spec already applied to activations, or
      `None` if activations are unquantized.

  Returns:
    The MXU activation dtype `routing_gmm` uses, falling back to `x_dtype` when
    no supported quantized MXU activation dtype exists for `w.dtype` on
    `tpu_info`.

  Raises:
    NotImplementedError: If `w.dtype` is not supported on `tpu_info`.
  """
  if not tpu_info.is_dtype_supported(w.dtype):
    raise NotImplementedError(
        f"{w.dtype} weights are not supported on {tpu_info.chip_version}."
    )
  resolved_x_dtype = jnp.dtype(x_dtype)
  if plan is not None and plan.matmul_dtype is not None:
    return jnp.dtype(plan.matmul_dtype)
  if w.quant is None or x_quant is not None:
    return resolved_x_dtype
  match w.quant:
    case tensor_spec.BlockScaledQuantSpec():
      if w.dtype in block_scaled.FP8_DTYPES:
        return w.dtype
      return jnp.dtype(jnp.float8_e4m3fn)
    case tensor_spec.SubchannelQuantSpec():
      if _w_has_small_quant_block(w, tpu_info):
        return resolved_x_dtype
      matmul_dtype = tpu_info.preferred_quantized_matmul_dtype(w.dtype)
      if matmul_dtype is None:
        return resolved_x_dtype
      return matmul_dtype


def preferred_prequant_x_dtype(
    plan: RoutingGmmPlan | None,
    *,
    x_dtype: jax.typing.DTypeLike,
    w: tensor_spec.WeightSpec | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> jnp.dtype | None:
  """Returns the pre-quantized `x` dtype `routing_gmm` benefits from for `w`.

  Args:
    plan: Optional GMM plan override, or `None` to use defaults. Setting
      `x_quant_block_size` or a non-narrowing `matmul_dtype` disables
      pre-quantization.
    x_dtype: Unquantized input activation dtype.
    w: Target weight specification, or `None` if unavailable.
    tpu_info: Target TPU hardware info.

  Returns:
    The quantized activation dtype to pre-quantize `x` into, or `None` when
    pre-quantization is disabled or unsupported.
  """
  if (
      w is None
      or (plan is not None and plan.x_quant_block_size is not None)
      or not isinstance(w.quant, tensor_spec.SubchannelQuantSpec)
      or not tpu_info.is_dtype_supported(w.dtype)
  ):
    return None
  matmul_dtype = preferred_matmul_x_dtype(
      plan, x_dtype=x_dtype, w=w, tpu_info=tpu_info
  )
  if (
      matmul_dtype == jnp.dtype(x_dtype)
      or jax.dtypes.itemsize_bits(matmul_dtype) != 8
      or tpu_info.preferred_quantized_matmul_dtype(w.dtype) is None
  ):
    return None
  both_float = jnp.issubdtype(matmul_dtype, jnp.floating) and jnp.issubdtype(
      w.dtype, jnp.floating
  )
  both_int = jnp.issubdtype(matmul_dtype, jnp.integer) and jnp.issubdtype(
      w.dtype, jnp.integer
  )
  if not (both_float or both_int):
    return None
  return matmul_dtype


def inter_dtype(x: tensor_spec.ActivationSpec) -> jnp.dtype:
  """Returns the unquantized activation dtype for intermediates and outputs."""
  return gmm_spec_lib.inter_dtype(x)


def _default_x_quant_block_size(
    x_quant_block_size: int | None,
    *,
    defaults: GmmPlanDefaults,
    enabled: bool,
    lhs_dtype: jnp.dtype,
    matmul_dtype: jnp.dtype | None,
    w: tensor_spec.WeightSpec | None,
) -> int | None:
  """Defaults `x_quant_block_size` to subchannel size when LHS narrows."""
  if (
      enabled
      and x_quant_block_size is None
      and w is not None
      and matmul_dtype is not None
      and matmul_dtype != lhs_dtype
      and not isinstance(w.quant, tensor_spec.BlockScaledQuantSpec)
  ):
    return defaults.x_quant_block_size
  return x_quant_block_size


def _resolve_acc_dtype(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    out_dtype: jnp.dtype,
    has_out_quant: bool,
) -> jnp.dtype:
  """Resolves accumulator dtype for a projection's output format."""
  if plan.acc_dtype is not None:
    return jnp.dtype(plan.acc_dtype)
  if not has_out_quant and not extended_tpu_info.fits_in(
      out_dtype, defaults.acc_dtype
  ):
    return jnp.float32.dtype
  return defaults.acc_dtype


def _resolve_dtypes(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    x: tensor_spec.ActivationSpec,
    w: tensor_spec.WeightSpec,
    out_format: out_format_lib.ResolvedActivationFormat,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[jnp.dtype, jnp.dtype, int | None]:
  """Resolves execution dtypes and `x` quantization block size."""
  if isinstance(x.quant, tensor_spec.LaneStridedQuantSpec):
    raise NotImplementedError("LaneStrided pre-quantized x is not supported.")
  if x.quant is not None:
    if w.quant is None:
      raise NotImplementedError("Pre-quantized x requires a quantized w.")
    if isinstance(w.quant, tensor_spec.BlockScaledQuantSpec):
      raise NotImplementedError(
          "Pre-quantized x is not supported with BlockScaledQuantSpec."
      )
  x_quant_block_size = plan.x_quant_block_size
  if (
      isinstance(w.quant, tensor_spec.BlockScaledQuantSpec)
      and not tpu_info.supports_block_scaled
  ):
    raise NotImplementedError(
        "Block-scaled quantization requires TPU_8T or newer. Got"
        f" {tpu_info.chip_version}."
    )

  matmul_dtype = preferred_matmul_x_dtype(
      plan, x_dtype=x.dtype, w=w, tpu_info=tpu_info, x_quant=x.quant
  )
  if isinstance(w.quant, tensor_spec.BlockScaledQuantSpec):
    check_block_scaled_matmul_dtype(matmul_dtype, "matmul_dtype")
  x_quant_block_size = _default_x_quant_block_size(
      x_quant_block_size,
      defaults=defaults,
      enabled=x.quant is None,
      lhs_dtype=x.dtype,
      matmul_dtype=matmul_dtype,
      w=w,
  )

  acc_dtype = _resolve_acc_dtype(
      plan,
      defaults=defaults,
      out_dtype=out_format.dtype,
      has_out_quant=out_format.quant is not None,
  )
  return matmul_dtype, acc_dtype, x_quant_block_size


def _resolve_live_group_walk(
    plan: RoutingGmmPlan, *, spec: gmm_spec_lib.RoutingGmmSpec
) -> bool:
  """Resolves whether metadata walks only the groups with rows."""
  live_group_walk = plan.live_group_walk
  if live_group_walk is None:
    # The walk pays off while most of this shard's groups are empty.
    # size_out_m counts the routed rows of all shards, i.e. (token, pick)
    # pairs, num_tokens * top-k. A shard gets size_out_m * group_size /
    # num_global_groups of them on average, which is fewer than its
    # group_size groups exactly when size_out_m < num_global_groups, under TP
    # or EP alike. This also keeps row_group, one int32 per routed row in
    # SMEM, small.
    return spec.size_row_group > 0 and spec.size_out_m < spec.num_global_groups
  if not live_group_walk:
    return False
  if not spec.size_row_group:
    raise ValueError("live_group_walk requires the row_group input.")
  return True


def _resolve_stash(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    out_quant: out_format_lib.ResolvedQuantFormat | None,
) -> tuple[int | None, jnp.dtype | None]:
  """Resolves VMEM stash parameters for quantized output."""
  num_stash_buffers = plan.num_stash_buffers
  stash_dtype = (
      None if plan.stash_dtype is None else jnp.dtype(plan.stash_dtype)
  )
  if out_quant is not None:
    if num_stash_buffers is None:
      num_stash_buffers = defaults.num_stash_buffers
    if stash_dtype is None:
      stash_dtype = defaults.stash_dtype
  return num_stash_buffers, stash_dtype


def _resolve_w2_matmul_dtype(
    plan: RoutingGmmPlan,
    *,
    x: tensor_spec.ActivationSpec,
    w2: tensor_spec.WeightSpec | None,
    matmul_dtype: jnp.dtype,
    tile_m: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> jnp.dtype | None:
  """Resolves the LHS execution dtype for the fused down projection `w2`.

  Args:
    plan: User plan. `w2_matmul_dtype` and `matmul_dtype` overrides are kept.
    x: Input activation spec.
    w2: Down-projection weight spec, or None if there is no `w2`.
    matmul_dtype: Resolved MXU input dtype of the gate/up projection.
    tile_m: Resolved row tile size.
    tpu_info: TPU the kernel runs on.

  Returns:
    None when there is no `w2`, otherwise the dtype the intermediate is fed to
    the MXU in.
  """
  if w2 is None:
    return None
  if plan.w2_matmul_dtype is not None:
    resolved_w2 = jnp.dtype(plan.w2_matmul_dtype)
    if isinstance(w2.quant, tensor_spec.BlockScaledQuantSpec):
      check_block_scaled_matmul_dtype(resolved_w2, "w2_matmul_dtype")
    return resolved_w2
  if plan.matmul_dtype is not None:
    return matmul_dtype
  # On small tiles, dynamically quantizing the intermediate activation costs
  # more on VPU than feeding it directly to a hardware mixed-precision MXU,
  # provided w2's quantization block is at least mxu_column_size (narrower
  # blocks would dequantize the full w2 weight tensor before matmul).
  act_dtype = inter_dtype(x)
  if (
      isinstance(w2.quant, tensor_spec.SubchannelQuantSpec)
      and w2.quant.block_size >= tpu_info.mxu_column_size
      and tile_m <= 2 * tpu_info.num_sublanes
      and tpu_info.is_matmul_supported(act_dtype, w2.dtype)
  ):
    return act_dtype
  return matmul_dtype


def _supports_fusion(
    plan: RoutingGmmPlan, *, spec: gmm_spec_lib.RoutingGmmSpec
) -> bool:
  """Returns whether the fused kernel supports the weights and K/N tiling."""
  w, w2 = spec.w, spec.w2
  assert w2 is not None
  if w.dtype != w2.dtype or type(w.quant) is not type(w2.quant):
    # The intermediate is fed to the down projection in x's dtype, which is
    # only valid when both weights share a precision.
    return False
  # Fused execution does not support weight tiling along K or N.
  tile_k = plan.tile_k or spec.size_k
  tile_n = plan.tile_n or spec.size_out_n
  return tile_k == spec.size_k and tile_n == spec.size_out_n


def _w_buffer_range(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tile_m: int,
) -> tuple[int, int]:
  """Returns the min and max number of weight buffers to try."""
  if plan.num_w_buffers is not None:
    return plan.num_w_buffers, plan.num_w_buffers
  min_num_w_buffers = defaults.base_num_w_buffers
  # TODO: On fused two-projection kernels at tile_m >= 64, tile
  # compute empirically covers weight DMA latency at 4 buffers while avoiding
  # extra prologue weight prefetches; on large (>= 12 MiB) expert weights, cap
  # at 3 buffers so prologue weight DMAs do not stall slot 0.
  if _is_large_expert_weight(spec):
    default_max = 3
  elif spec.w2 is not None and tile_m >= 64:
    default_max = 4
  else:
    default_max = 8
  max_num_w_buffers = max(
      min_num_w_buffers,
      default_max if plan.max_num_w_buffers is None else plan.max_num_w_buffers,
  )
  return min_num_w_buffers, max_num_w_buffers


def _max_fitting_w_buffers(
    fits: Callable[[int], bool],
    *,
    min_num_w_buffers: int,
    max_num_w_buffers: int,
) -> int | None:
  """Returns the most weight buffers that fit, or None if the min doesn't."""
  if not fits(min_num_w_buffers):
    return None
  # Spend spare VMEM on deeper weight prefetch.
  num_w_buffers = min_num_w_buffers
  while num_w_buffers < max_num_w_buffers and fits(num_w_buffers + 1):
    num_w_buffers += 1
  return num_w_buffers


def _best_bucket_base(
    *,
    plan: RoutingGmmPlan,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tile_m: int,
    tile_k2: int | None,
    tile_n: int,
    num_w_buffers: int,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    out_is_quantized: bool,
    prefetched_x: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[float, int]:
  """Picks `(latency_s, bucket_base)` minimizing latency for one tiling."""
  _, max_num_buckets = _tile_m_limits(plan, defaults=defaults)
  row_align = _row_align(spec, tpu_info)
  buckets = _candidate_bucket_bases(
      plan,
      tile_m=tile_m,
      spec=spec,
      row_align=row_align,
      max_num_buckets=max_num_buckets,
      tpu_info=tpu_info,
  )
  best_latency_s = float("inf")
  best_bucket_base = buckets[0]
  for bucket_base in buckets:
    latency_s = roofline.estimate_kernel_latency_s(
        spec=spec,
        tile_m=tile_m,
        bucket_base=bucket_base,
        tile_k2=tile_k2,
        tile_n=tile_n,
        matmul_dtype=matmul_dtype,
        w2_matmul_dtype=w2_matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        tpu_info=tpu_info,
        params=defaults.roofline_params,
        num_w_buffers=num_w_buffers,
        out_is_quantized=out_is_quantized,
        prefetched_x=prefetched_x,
    )
    if latency_s < best_latency_s:
      best_latency_s = latency_s
      best_bucket_base = bucket_base
  return best_latency_s, best_bucket_base


def _fused_k2_candidates(
    plan: RoutingGmmPlan,
    size_k2: int,
    w2: tensor_spec.WeightSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> list[int]:
  """Returns `tile_k2` candidates for the fused kernel, untiled first."""
  if plan.tile_k2 is not None:
    return [plan.tile_k2]
  candidates = [size_k2]
  if w2.quant is not None and not isinstance(
      w2.quant, tensor_spec.SubchannelQuantSpec
  ):
    return candidates
  candidates.extend(
      tile_k2
      for tile_k2 in _tile_k2_candidates(size_k2, w2, tpu_info)
      if tile_k2 < size_k2
  )
  return candidates


def _fused_candidate_pairs(
    tile_ms: Sequence[int],
    k2_candidates: Sequence[int],
    *,
    prefer_k2_slice_before_smaller_m: bool,
) -> list[tuple[int, int]]:
  """Orders `(tile_k2, tile_m)` candidates for fused tiling search."""
  if prefer_k2_slice_before_smaller_m:
    return [
        (tile_k2, tile_m)
        for tile_m, tile_k2 in itertools.product(tile_ms, k2_candidates)
    ]
  return list(itertools.product(k2_candidates, tile_ms))


def _fused_tiling(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    matmul_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    out_quant: out_format_lib.ResolvedQuantFormat | None,
    num_stash_buffers: int | None = None,
    stash_dtype: jnp.dtype | None = None,
    prefetched_x: bool = False,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[float, Tiling] | None:
  """Returns `(latency_s, tiling)` for the best VMEM-fitting fused kernel."""
  x, w, w2 = spec.x, spec.w, spec.w2
  size_k2 = spec.size_k2
  assert w2 is not None and size_k2 is not None
  if not _supports_fusion(plan, spec=spec):
    return None
  tile_k, tile_n = spec.size_k, spec.size_out_n
  num_xo_buffers = (
      defaults.base_num_xo_buffers
      if plan.num_xo_buffers is None
      else plan.num_xo_buffers
  )
  use_roofline = _use_roofline_tile_m(plan, spec, tpu_info.num_sublanes)
  tile_ms = _candidate_tile_ms(
      plan, defaults=defaults, spec=spec, tpu_info=tpu_info
  )
  k2_candidates = _fused_k2_candidates(plan, size_k2, w2, tpu_info)
  estimate_vmem = functools.partial(
      _vmem_estimate,
      x=x,
      w=w,
      w2=w2,
      is_fused_act=spec.is_fused_act,
      matmul_dtype=matmul_dtype,
      acc_dtype=acc_dtype,
      out_dtype=out_dtype,
      out_quant=out_quant,
      tile_k=tile_k,
      tile_n=tile_n,
      num_xo_buffers=num_xo_buffers,
      num_stash_buffers=num_stash_buffers,
      stash_dtype=stash_dtype,
      tpu_info=tpu_info,
  )

  # Direct mode without forced fusion keeps the largest tile_m and tries k2
  # slicing before stepping tile_m down; forced fusion keeps k2 untiled first.
  candidate_pairs = _fused_candidate_pairs(
      tile_ms,
      k2_candidates,
      prefer_k2_slice_before_smaller_m=(
          not use_roofline and not plan.fuse_up_and_down
      ),
  )

  best: tuple[float, Tiling] | None = None
  for tile_k2, tile_m in candidate_pairs:
    w2_matmul_dtype = _resolve_w2_matmul_dtype(
        plan,
        x=x,
        w2=w2,
        matmul_dtype=matmul_dtype,
        tile_m=tile_m,
        tpu_info=tpu_info,
    )
    min_w_buffers, max_w_buffers = _w_buffer_range(
        plan, defaults=defaults, spec=spec, tile_m=tile_m
    )
    num_w_buffers = _max_fitting_w_buffers(
        lambda n, tile_m=tile_m, tile_k2=tile_k2, w2_dtype=w2_matmul_dtype: (
            estimate_vmem(
                tile_m=tile_m,
                tile_k2=tile_k2,
                num_w_buffers=n,
                w2_matmul_dtype=w2_dtype,
            )
            <= vmem_limit_bytes
        ),
        min_num_w_buffers=min_w_buffers,
        max_num_w_buffers=max_w_buffers,
    )
    if num_w_buffers is None:
      continue
    latency_s, bucket_base = _best_bucket_base(
        plan=plan,
        defaults=defaults,
        spec=spec,
        tile_m=tile_m,
        tile_k2=tile_k2,
        tile_n=tile_n,
        num_w_buffers=num_w_buffers,
        matmul_dtype=matmul_dtype,
        w2_matmul_dtype=w2_matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        out_is_quantized=out_quant is not None,
        prefetched_x=prefetched_x,
        tpu_info=tpu_info,
    )
    candidate = (
        latency_s,
        Tiling(
            tile_m=tile_m,
            tile_k=tile_k,
            tile_k2=tile_k2,
            tile_n=tile_n,
            bucket_base=bucket_base,
            num_xo_buffers=num_xo_buffers,
            num_w_buffers=num_w_buffers,
        ),
    )
    if best is None or candidate[0] < best[0]:
      best = candidate
    if not use_roofline:
      return best
  return best


def metadata_smem_estimate(
    spec: gmm_spec_lib.RoutingGmmSpec, plan: ResolvedGmmPlan
) -> dict[str, int]:
  """Estimates SMEM allocation sizes in bytes for the metadata helper kernel."""
  return sram_estimate.metadata_smem_bytes(
      num_global_groups=spec.num_global_groups,
      size_local_groups=spec.size_local_groups,
      size_out_m=spec.size_out_m,
      tile_m=plan.tile_m,
      live_group_walk=plan.live_group_walk,
      size_row_group=spec.size_row_group,
  )


def _estimate_smem_allocations(
    spec: gmm_spec_lib.RoutingGmmSpec,
    *,
    tile_m: int,
    smem_indices: bool,
    num_sent_slots: int,
    num_idx_buffers: int = 0,
    idx_buffer_size: int = 0,
) -> dict[str, int]:
  """Estimates SMEM allocations in bytes for the main routing GMM kernel."""
  gather_num_indices = None if spec.gather is None else spec.gather.num_indices
  scatter_num_indices = (
      None if spec.scatter is None else spec.scatter.num_indices
  )
  is_remote_scatter = (
      spec.scatter is not None and spec.scatter.remote_axis is not None
  )
  return sram_estimate.kernel_smem_bytes(
      size_local_groups=spec.size_local_groups,
      size_out_m=spec.size_out_m,
      tile_m=tile_m,
      smem_indices=smem_indices,
      num_sent_slots=num_sent_slots,
      gather_num_indices=gather_num_indices,
      scatter_num_indices=scatter_num_indices,
      is_remote_scatter=is_remote_scatter,
      size_ep=spec.size_ep,
      num_idx_buffers=num_idx_buffers,
      idx_buffer_size=idx_buffer_size,
  )


def smem_estimate(
    spec: gmm_spec_lib.RoutingGmmSpec,
    plan: ResolvedGmmPlan,
    *,
    smem_indices: bool | None = None,
) -> dict[str, int]:
  """Estimates SMEM allocation sizes in bytes for the main routing GMM kernel.

  Args:
    spec: Problem spec.
    plan: Resolved plan.
    smem_indices: Whether routing indices are SMEM kernel inputs. Defaults to
      `plan.smem_indices`.

  Returns:
    SMEM bytes of each main-kernel allocation, keyed by name.
  """
  if smem_indices is None:
    smem_indices = plan.smem_indices
  return _estimate_smem_allocations(
      spec,
      tile_m=plan.tile_m,
      smem_indices=smem_indices,
      num_idx_buffers=plan.num_idx_buffers,
      idx_buffer_size=plan.idx_buffer_size,
      num_sent_slots=plan.num_sent_slots,
  )


def _matmul_vmem_bytes(
    weight: tensor_spec.WeightSpec,
    *,
    x_dtype: jnp.dtype,
    lhs_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    tile_m: int,
    k_tile: int,
    n_tile: int,
    num_w_buffers: int,
    num_w_refs: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    x_quant_block_size: int | None = None,
) -> int:
  """Estimates VMEM bytes for one matmul's weights, scales, and VREG spills."""
  w_quant_block_size = None
  w_scale_dtype = None
  w_is_block_scaled = False
  match weight.quant:
    case None:
      pass
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      w_quant_block_size = block_size
      w_scale_dtype = weight.scale_dtype
    case tensor_spec.BlockScaledQuantSpec():
      w_is_block_scaled = True
  return sram_estimate.matmul_vmem_bytes(
      w_dtype=weight.dtype,
      x_dtype=x_dtype,
      lhs_dtype=lhs_dtype,
      acc_dtype=acc_dtype,
      tile_m=tile_m,
      k_tile=k_tile,
      n_tile=n_tile,
      num_w_buffers=num_w_buffers,
      num_w_refs=num_w_refs,
      tpu_info=tpu_info,
      x_quant_block_size=x_quant_block_size,
      w_quant_block_size=w_quant_block_size,
      w_scale_dtype=w_scale_dtype,
      w_is_block_scaled=w_is_block_scaled,
      w_has_global_scale=weight.has_global_scale,
      w_has_bias=weight.has_bias,
  )


# SMEM is estimated from the spec and plan by smem_estimate, and checked
# against smem_budget_bytes in RoutingGmmConfig.__post_init__.
def _vmem_estimate(
    *,
    x: tensor_spec.ActivationSpec,
    w: tensor_spec.WeightSpec,
    w2: tensor_spec.WeightSpec | None = None,
    is_fused_act: bool = False,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None = None,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    out_quant: out_format_lib.ResolvedQuantFormat | None = None,
    tile_m: int,
    tile_k: int,
    tile_k2: int | None = None,
    tile_n: int,
    num_xo_buffers: int,
    num_w_buffers: int,
    num_stash_buffers: int | None = None,
    stash_dtype: jnp.dtype | None = None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Estimates VMEM usage in bytes for routing GMM."""
  act_dtype = inter_dtype(x)
  # NOTE: x_chunk size stays as-is since we don't support K tiling yet.
  x_vmem = sram_estimate.x_vmem_bytes(
      tile_m=tile_m,
      x_num_physical_chunks=x.num_physical_chunks,
      num_xo_buffers=num_xo_buffers,
      tpu_info=tpu_info,
  )
  out_vmem = sram_estimate.out_vmem_bytes(
      tile_m=tile_m,
      tile_n=tile_n,
      out_dtype=out_dtype,
      has_out_quant=out_quant is not None,
      num_xo_buffers=num_xo_buffers,
      num_stash_buffers=num_stash_buffers,
      stash_dtype=stash_dtype,
      tpu_info=tpu_info,
  )
  num_w1_refs = 2 if is_fused_act else 1
  w1_n_tile = tile_n if w2 is None else tile_k2
  assert w1_n_tile is not None
  x_quant_block_size = (
      x.quant.block_size
      if isinstance(x.quant, tensor_spec.SubchannelQuantSpec)
      else None
  )
  matmul_vmem = _matmul_vmem_bytes(
      w,
      x_dtype=x.dtype,
      lhs_dtype=matmul_dtype,
      acc_dtype=acc_dtype,
      tile_m=tile_m,
      k_tile=tile_k,
      n_tile=w1_n_tile,
      num_w_buffers=num_w_buffers,
      num_w_refs=num_w1_refs,
      tpu_info=tpu_info,
      x_quant_block_size=x_quant_block_size,
  )
  if w2 is not None:
    assert tile_k2 is not None
    w2_lhs_dtype = matmul_dtype if w2_matmul_dtype is None else w2_matmul_dtype
    matmul_vmem += _matmul_vmem_bytes(
        w2,
        x_dtype=act_dtype,
        lhs_dtype=w2_lhs_dtype,
        acc_dtype=acc_dtype,
        tile_m=tile_m,
        k_tile=tile_k2,
        n_tile=tile_n,
        num_w_buffers=num_w_buffers,
        num_w_refs=1,
        tpu_info=tpu_info,
    )
    matmul_vmem += sram_estimate.fused_out_acc_vmem_bytes(
        tile_m=tile_m,
        tile_k2=tile_k2,
        w2_in_size=w2.in_size,
        tile_n=tile_n,
        acc_dtype=acc_dtype,
    )
  return x_vmem + out_vmem + matmul_vmem


def _w_tile_n_candidates(
    w_plan_tile_n: int | None,
    *,
    w_out_n: int,
    out_chunk_cols: int,
) -> list[int]:
  """Returns valid `tile_n` divisors of `w_out_n`, largest first."""
  if w_plan_tile_n is not None:
    return [w_plan_tile_n]
  return [
      w_out_n // k
      for k in range(1, w_out_n // out_chunk_cols + 1)
      if w_out_n % (k * out_chunk_cols) == 0
  ] or [w_out_n]


def _expert_weight_bytes(spec: gmm_spec_lib.RoutingGmmSpec) -> int:
  """Returns HBM bytes of one expert's weight tensor(s)."""
  w = spec.w
  total = w.in_size * w.out_size * jax.dtypes.itemsize_bits(w.dtype) // 8
  if spec.w2 is not None:
    w2 = spec.w2
    total += w2.in_size * w2.out_size * jax.dtypes.itemsize_bits(w2.dtype) // 8
  return total


def _is_large_expert_weight(spec: gmm_spec_lib.RoutingGmmSpec) -> bool:
  """Whether one expert's weights are large enough to cap weight prefetch."""
  return _expert_weight_bytes(spec) >= 12 * 1024 * 1024


def _resolve_weight_lookahead(
    plan: RoutingGmmPlan,
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tile_m: int,
    num_w_buffers: int,
) -> bool:
  """Resolves whether weight BufferedRefs scan ahead across expert tiles."""
  if plan.weight_lookahead is not None:
    return plan.weight_lookahead
  if spec.size_local_groups <= 1 or spec.x.row_size <= tile_m:
    return False
  if (
      (spec.gather is not None or spec.scatter is not None)
      and spec.num_global_groups > 0
      and num_w_buffers >= 4
  ):
    # TODO: Per-row routed DMAs saturate the scalar ALU when
    # BufferedRef lookahead scans run on short groups; when fewer than 4 weight
    # buffers fit, keep lookahead enabled so multi-tile hot groups never starve
    # next-expert prefetch.
    return spec.size_out_m > 4 * tile_m * spec.num_global_groups
  return True


def _grow_num_xo_buffers(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    tiling: Tiling,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    num_stash_buffers: int | None,
    stash_dtype: jnp.dtype | None,
    fuse_up_and_down: bool,
    smem_indices: bool,
    spec: gmm_spec_lib.RoutingGmmSpec,
    out_format: out_format_lib.ResolvedActivationFormat,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Grows activation buffer count into spare VMEM on remote-scatter prefill."""
  if plan.num_xo_buffers is not None:
    return tiling.num_xo_buffers
  remote_scatter = (
      spec.scatter is not None and spec.scatter.remote_axis is not None
  )
  if not remote_scatter:
    return tiling.num_xo_buffers
  # Keep compact pre-v8 VMEM chips and sub-lane-width small-batch tilings
  # (where weight DMA dominates small activation gathers/scatters) at the
  # baseline buffer count unless explicitly requested via num_xo_buffers.
  if tpu_info.generation < 8:
    return tiling.num_xo_buffers
  if tiling.tile_m < tpu_info.num_lanes:
    return tiling.num_xo_buffers

  # Wait to grow xo buffers until tiling and w buffers are fixed so deeper
  # buffering never shrinks tile_m or triggers k2 slicing. Cap buffers at half
  # the expected dense shard tiles so prologue/drain overhead never dominates
  # steady state, and cap at max_num_xo_buffers to bound SMEM index ring size
  # and unrolled DMA IR.
  max_num_xo_buffers = (
      defaults.max_num_xo_buffers
      if plan.max_num_xo_buffers is None
      else plan.max_num_xo_buffers
  )
  expected_dense_tiles = spec.size_out_m // (spec.size_ep * tiling.tile_m)
  max_buffers = min(max_num_xo_buffers, expected_dense_tiles // 2)
  if tiling.num_xo_buffers >= max_buffers:
    return tiling.num_xo_buffers

  smem_budget = tpu_info.smem_budget_bytes
  w2 = spec.w2 if fuse_up_and_down else None
  tile_m_idx = pl.cdiv(tiling.tile_m, tpu_info.num_lanes) * tpu_info.num_lanes

  def fits(num_xo_buffers: int) -> bool:
    vmem = _vmem_estimate(
        x=spec.x,
        w=spec.w,
        w2=w2,
        is_fused_act=spec.is_fused_act,
        matmul_dtype=matmul_dtype,
        w2_matmul_dtype=w2_matmul_dtype,
        acc_dtype=acc_dtype,
        out_dtype=out_format.dtype,
        out_quant=out_format.quant,
        tile_m=tiling.tile_m,
        tile_k=tiling.tile_k,
        tile_k2=tiling.tile_k2,
        tile_n=tiling.tile_n,
        num_xo_buffers=num_xo_buffers,
        num_w_buffers=tiling.num_w_buffers,
        num_stash_buffers=num_stash_buffers,
        stash_dtype=stash_dtype,
        tpu_info=tpu_info,
    )
    if vmem > vmem_limit_bytes:
      return False
    # Mirrors `ResolvedGmmPlan.{num_idx_buffers,idx_buffer_size,num_sent_slots}`
    smem_allocs = _estimate_smem_allocations(
        spec,
        tile_m=tiling.tile_m,
        smem_indices=smem_indices,
        num_sent_slots=4,
        num_idx_buffers=2,
        idx_buffer_size=tile_m_idx * (max(num_xo_buffers, 3) + 1),
    )
    return sum(smem_allocs.values()) <= smem_budget

  num_xo_buffers = tiling.num_xo_buffers
  while num_xo_buffers < max_buffers and fits(num_xo_buffers + 1):
    num_xo_buffers += 1
  return num_xo_buffers


def _first_fitting_single_tiling(
    *,
    tile_ms: Sequence[int],
    n_candidates: Sequence[int],
    tile_k: int,
    num_xo_buffers: int,
    prefer_untiled_n: bool,
    fit_w_buffers: Callable[[int, int], int | None],
    score_bucket: Callable[..., tuple[float, int]],
) -> tuple[float, Tiling] | None:
  """Returns the first VMEM-fitting `(latency_s, tiling)`."""
  if prefer_untiled_n:
    pairs = (
        (tile_m, w_tile_n)
        for w_tile_n, tile_m in itertools.product(n_candidates, tile_ms)
    )
  else:
    pairs = itertools.product(tile_ms, n_candidates)
  for tile_m, w_tile_n in pairs:
    num_w_buffers = fit_w_buffers(tile_m, w_tile_n)
    if num_w_buffers is not None:
      latency_s, bucket_base = score_bucket(
          tile_m=tile_m, tile_n=w_tile_n, num_w_buffers=num_w_buffers
      )
      return latency_s, Tiling(
          tile_m=tile_m,
          tile_k=tile_k,
          tile_k2=None,
          tile_n=w_tile_n,
          bucket_base=bucket_base,
          num_xo_buffers=num_xo_buffers,
          num_w_buffers=num_w_buffers,
      )
  return None


def _best_for_n_tile(
    *,
    tile_ms: Sequence[int],
    tile_k: int,
    w_tile_n: int,
    num_xo_buffers: int,
    fit_w_buffers: Callable[[int, int], int | None],
    max_w_buffers: Callable[[int], int],
    score_bucket: Callable[..., tuple[float, int]],
) -> tuple[tuple[float, Tiling] | None, float]:
  """Returns `(best_feasible, best_unconstrained_latency_s)` for `w_tile_n`."""
  best: tuple[float, Tiling] | None = None
  unconstrained_s = float("inf")
  for tile_m in tile_ms:
    max_w = max_w_buffers(tile_m)
    unconstrained_lat, unconstrained_bucket = score_bucket(
        tile_m=tile_m, tile_n=w_tile_n, num_w_buffers=max_w
    )
    unconstrained_s = min(unconstrained_s, unconstrained_lat)
    num_w_buffers = fit_w_buffers(tile_m, w_tile_n)
    if num_w_buffers is None:
      continue
    if num_w_buffers == max_w:
      latency_s, bucket_base = unconstrained_lat, unconstrained_bucket
    else:
      latency_s, bucket_base = score_bucket(
          tile_m=tile_m, tile_n=w_tile_n, num_w_buffers=num_w_buffers
      )
    if best is None or latency_s < best[0]:
      best = (
          latency_s,
          Tiling(
              tile_m=tile_m,
              tile_k=tile_k,
              tile_k2=None,
              tile_n=w_tile_n,
              bucket_base=bucket_base,
              num_xo_buffers=num_xo_buffers,
              num_w_buffers=num_w_buffers,
          ),
      )
  return best, unconstrained_s


def _best_single_tiling(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    matmul_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype | None = None,
    out_quant: out_format_lib.ResolvedQuantFormat | None = None,
    num_stash_buffers: int | None = None,
    stash_dtype: jnp.dtype | None = None,
    prefetched_x: bool = False,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[float, Tiling] | None:
  """Returns `(latency_s, tiling)` for the best VMEM-fitting single GMM."""
  num_xo_buffers = (
      defaults.base_num_xo_buffers
      if plan.num_xo_buffers is None
      else plan.num_xo_buffers
  )
  tile_k = plan.tile_k or spec.size_k
  use_roofline = _use_roofline_tile_m(plan, spec, tpu_info.num_sublanes)
  tile_ms = _candidate_tile_ms(
      plan, defaults=defaults, spec=spec, tpu_info=tpu_info
  )
  w_out_dtype = inter_dtype(spec.x) if out_dtype is None else out_dtype
  out_chunk_cols = layout_util.get_packing(w_out_dtype) * tpu_info.num_lanes
  n_candidates = _w_tile_n_candidates(
      plan.tile_n,
      w_out_n=spec.size_out_n,
      out_chunk_cols=out_chunk_cols,
  )
  estimate_vmem = functools.partial(
      _vmem_estimate,
      x=spec.x,
      w=spec.w,
      is_fused_act=spec.is_fused_act,
      matmul_dtype=matmul_dtype,
      acc_dtype=acc_dtype,
      out_dtype=w_out_dtype,
      out_quant=out_quant,
      tile_k=tile_k,
      num_xo_buffers=num_xo_buffers,
      num_stash_buffers=num_stash_buffers,
      stash_dtype=stash_dtype,
      tpu_info=tpu_info,
  )
  score_bucket = functools.partial(
      _best_bucket_base,
      plan=plan,
      defaults=defaults,
      spec=spec,
      tile_k2=None,
      matmul_dtype=matmul_dtype,
      w2_matmul_dtype=None,
      acc_dtype=acc_dtype,
      out_dtype=w_out_dtype,
      out_is_quantized=out_quant is not None,
      prefetched_x=prefetched_x,
      tpu_info=tpu_info,
  )

  def fitting_w_buffers(tile_m: int, w_tile_n: int) -> int | None:
    min_w_buffers, max_w_buffers = _w_buffer_range(
        plan, defaults=defaults, spec=spec, tile_m=tile_m
    )
    return _max_fitting_w_buffers(
        lambda n: estimate_vmem(tile_m=tile_m, tile_n=w_tile_n, num_w_buffers=n)
        <= vmem_limit_bytes,
        min_num_w_buffers=min_w_buffers,
        max_num_w_buffers=max_w_buffers,
    )

  explicit_block_col_size = _explicit_lane_strided_block_col_size(out_quant)
  if not use_roofline:
    return _first_fitting_single_tiling(
        tile_ms=tile_ms,
        n_candidates=n_candidates,
        tile_k=tile_k,
        num_xo_buffers=num_xo_buffers,
        prefer_untiled_n=(
            plan.tile_n is None and explicit_block_col_size == spec.size_out_n
        ),
        fit_w_buffers=fitting_w_buffers,
        score_bucket=score_bucket,
    )

  def max_w_buffers(tile_m: int) -> int:
    return _w_buffer_range(plan, defaults=defaults, spec=spec, tile_m=tile_m)[1]

  best: tuple[float, Tiling] | None = None
  # Evaluate N-sliced candidates when untiled N cannot fit its roofline-optimal
  # tile_m and prefetch depth; stop once an N-tile reaches its unconstrained
  # optimum (or matches an explicit LaneStrided width).
  for w_tile_n in n_candidates:
    best_for_n, unconstrained_s = _best_for_n_tile(
        tile_ms=tile_ms,
        tile_k=tile_k,
        w_tile_n=w_tile_n,
        num_xo_buffers=num_xo_buffers,
        fit_w_buffers=fitting_w_buffers,
        max_w_buffers=max_w_buffers,
        score_bucket=score_bucket,
    )
    if best_for_n is None:
      continue
    if best is None or best_for_n[0] < best[0]:
      best = best_for_n
    if best_for_n[0] <= unconstrained_s or w_tile_n == explicit_block_col_size:
      break
  return best


def _finish_single_tiling(
    plan: RoutingGmmPlan,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tiling: Tiling,
) -> Tiling:
  """Remaps `w1`'s `tile_n` to `tile_k2` when `spec` also carries `w2`."""
  if spec.size_k2 is None:
    return tiling
  return dataclasses.replace(
      tiling,
      tile_k2=tiling.tile_n,
      tile_n=plan.tile_n or spec.size_out_n,
  )


def calculate_tiling(
    plan: RoutingGmmPlan,
    *,
    defaults: GmmPlanDefaults,
    spec: gmm_spec_lib.RoutingGmmSpec,
    matmul_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype | None = None,
    out_quant: out_format_lib.ResolvedQuantFormat | None = None,
    num_stash_buffers: int | None = None,
    stash_dtype: jnp.dtype | None = None,
    prefetched_x: bool = False,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> Tiling:
  """Resolves tile sizes and buffer counts of the unfused routing GMM."""
  if spec.size_k2 is not None:
    target_spec = _unfused_specs(spec)[0]
    target_plan = unfused_plans(plan, spec)[0]
    target_out_dtype = inter_dtype(spec.x)
    target_acc_dtype = _resolve_acc_dtype(
        target_plan,
        defaults=defaults,
        out_dtype=target_out_dtype,
        has_out_quant=False,
    )
    target_out_quant = None
    target_num_stash_buffers = None
    target_stash_dtype = None
  else:
    target_spec = spec
    target_plan = plan
    target_out_dtype = out_dtype
    target_acc_dtype = acc_dtype
    target_out_quant = out_quant
    target_num_stash_buffers = num_stash_buffers
    target_stash_dtype = stash_dtype

  best = _best_single_tiling(
      target_plan,
      defaults=defaults,
      spec=target_spec,
      matmul_dtype=matmul_dtype,
      acc_dtype=target_acc_dtype,
      out_dtype=target_out_dtype,
      out_quant=target_out_quant,
      num_stash_buffers=target_num_stash_buffers,
      stash_dtype=target_stash_dtype,
      prefetched_x=prefetched_x,
      vmem_limit_bytes=vmem_limit_bytes,
      tpu_info=tpu_info,
  )
  if best is not None:
    return _finish_single_tiling(plan, spec, best[1])
  tile_k = target_plan.tile_k or target_spec.size_k
  tile_m = target_plan.tile_m or tpu_info.num_sublanes
  w_tile_n = target_plan.tile_n or target_spec.size_out_n
  raise ValueError(
      f"Tiles ({tile_m=}, {tile_k=}, tile_n={w_tile_n}) exceed the VMEM budget"
      f" of {vmem_limit_bytes} bytes."
  )
