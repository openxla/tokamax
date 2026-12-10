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
"""Tunable parameters of the routing MoE layer.

`RoutingMoEPlan` exposes optional overrides where `None` delegates to
heuristics, while `ResolvedMoEPlan` holds the concrete parameters consumed by
layer config construction. Plan fields affect performance without changing the
output value, shape, dtype, or sharding of MoE.
"""

import dataclasses
from typing import Self

import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan_lib
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.route import spec as route_spec_lib


def _auto_scatter_dtype(
    *,
    remote_scatter: bool,
    spec: moe_spec_lib.RoutingMoESpec,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jnp.dtype | None:
  """Returns quantized `scatter_format` dtype when auto-enabled, else None."""
  if (
      not remote_scatter
      or tpu_info is None
      or spec.w2.quant is None
      or spec.x.dtype != jnp.bfloat16
  ):
    return None
  fp8_dtype = jnp.dtype(jnp.float8_e4m3fn)
  # Follow the MXU activation dtype this chip prefers for `w2` (FP8 for FP8 and
  # FP4 weights on TPU v7+); routing_gmm quantizes scatter only to e4m3fn.
  if tpu_info.preferred_quantized_matmul_dtype(spec.w2.dtype) != fp8_dtype:
    return None
  chunk_cols = layout_util.get_packing(fp8_dtype) * tpu_info.num_lanes
  tile_n = None if gmm_plan is None else gmm_plan.tile_n
  if any(n is not None and n % chunk_cols for n in (spec.w2.out_size, tile_n)):
    return None
  return fp8_dtype


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingMoEPlan:
  """User-provided plan where None fields will be determined by heuristic."""

  # Whether routing_gmm scatters output rows directly to each token's owner.
  remote_scatter: bool | None = None
  # Output format of input_pack fed into routing_gmm's gather input.
  gather_format: out_format.ActivationFormat | None = None
  # Output format of routing_gmm fed into output_reduce_unpack.
  scatter_format: out_format.ActivationFormat | None = None
  # Unresolved sub-kernel plans are forwarded to each kernel to resolve locally.
  gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None
  pack_plan: pack_plan_lib.InputPackPlan | None = None
  combine_plan: combine_plan_lib.OutputReducePlan | None = None
  route_plan: route_plan_lib.RoutePlan | None = None
  # Minimum per-shard tokens to auto-enable quantized activation all-gather.
  quant_gather_min_local_tokens: int | None = None

  def __post_init__(self) -> None:
    if (
        self.quant_gather_min_local_tokens is not None
        and self.quant_gather_min_local_tokens < 0
    ):
      raise ValueError(
          "quant_gather_min_local_tokens must be non-negative, got"
          f" {self.quant_gather_min_local_tokens}."
      )


def _should_use_quant_gather(
    plan: RoutingMoEPlan,
    *,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jnp.dtype | None:
  """Returns quantized `gather_format` dtype when auto-enabled, else None."""
  min_local_tokens = (
      256
      if plan.quant_gather_min_local_tokens is None
      else plan.quant_gather_min_local_tokens
  )
  if (
      tpu_info is None
      or spec.num_gather_shards <= 1
      or spec.local_num_tokens < min_local_tokens
      or spec.x.dtype != jnp.bfloat16
  ):
    return None

  gather_dtype = gmm_plan_lib.preferred_prequant_x_dtype(
      plan.gmm_plan, x_dtype=spec.x.dtype, w=spec.w1, tpu_info=tpu_info
  )
  fp8_dtype = jnp.dtype(jnp.float8_e4m3fn)
  # pack.input_pack currently quantizes only to float8_e4m3fn.
  if gather_dtype != fp8_dtype:
    return None
  default_block_size = gmm_plan_lib.GmmPlanDefaults.create(
      tpu_info
  ).x_quant_block_size
  if default_block_size % tpu_info.num_lanes != 0:
    return None
  chunk_cols = layout_util.get_packing(fp8_dtype) * tpu_info.num_lanes
  if spec.w1.in_size % chunk_cols != 0:
    return None
  if (
      isinstance(spec.w1.quant, tensor_spec.SubchannelQuantSpec)
      and spec.w1.quant.block_size < spec.w1.in_size
  ):
    block_sizes = (default_block_size, spec.w1.quant.block_size)
    if max(block_sizes) % min(block_sizes) != 0:
      return None
  return fp8_dtype


@dataclass_util.resolves_from(
    RoutingMoEPlan,
    dropped=("quant_gather_min_local_tokens",),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedMoEPlan:
  """Plan with None fields from user-provided plan resolved by heuristic."""

  remote_scatter: bool
  gather_format: out_format.ResolvedActivationFormat
  scatter_format: out_format.ResolvedActivationFormat
  # Sub-kernel plans remain unresolved so each kernel resolves its own locally.
  gmm_plan: gmm_plan_lib.RoutingGmmPlan | None
  pack_plan: pack_plan_lib.InputPackPlan | None
  combine_plan: combine_plan_lib.OutputReducePlan | None
  route_plan: route_plan_lib.RoutePlan

  @classmethod
  def create(
      cls,
      plan: RoutingMoEPlan | None,
      *,
      spec: moe_spec_lib.RoutingMoESpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters.

    Args:
      plan: Optional user-provided plan; `None` uses default heuristics.
      spec: Validated MoE layer problem specification.
      tpu_info: Target TPU hardware info, or `None` to disable auto quant gather
        and auto quant scatter.

    Returns:
      Resolved plan with concrete formats and execution flags.
    """
    if plan is None:
      plan = RoutingMoEPlan()

    remote_scatter = plan.remote_scatter
    if remote_scatter is None:
      remote_scatter = False
    raw_gather_format = plan.gather_format
    if (raw_gather_format is None or raw_gather_format.dtype is None) and (
        gather_dtype := _should_use_quant_gather(
            plan,
            spec=spec,
            tpu_info=tpu_info,
        )
    ) is not None:
      raw_gather_format = out_format.ActivationFormat(
          dtype=gather_dtype,
          quant=out_format.auto_quant,
      )
    gather_format = out_format.ResolvedActivationFormat.create(
        raw_gather_format,
        default_dtype=spec.x.dtype,
        default_quant=out_format.ResolvedSubchannel(
            block_size=gmm_plan_lib.GmmPlanDefaults.create(
                tpu_info
            ).x_quant_block_size
        ),
    )
    raw_scatter_format = plan.scatter_format
    if (raw_scatter_format is None or raw_scatter_format.dtype is None) and (
        scatter_dtype := _auto_scatter_dtype(
            remote_scatter=remote_scatter,
            spec=spec,
            gmm_plan=plan.gmm_plan,
            tpu_info=tpu_info,
        )
    ) is not None:
      raw_scatter_format = out_format.ActivationFormat(
          dtype=scatter_dtype,
          quant=out_format.auto_quant,
      )
    scatter_format = out_format.ResolvedActivationFormat.create(
        raw_scatter_format,
        default_dtype=spec.x.dtype,
        default_quant=out_format.ResolvedLaneStrided(
            block_col_size=out_format.tile_size
        ),
    )
    route_plan = (
        route_plan_lib.RoutePlan()
        if plan.route_plan is None
        else plan.route_plan
    )

    return cls(
        remote_scatter=remote_scatter,
        gather_format=gather_format,
        scatter_format=scatter_format,
        gmm_plan=plan.gmm_plan,
        pack_plan=plan.pack_plan,
        combine_plan=plan.combine_plan,
        route_plan=route_plan,
    )


def _should_fallback_to_xla(
    num_rows: int,
    route_plan: route_plan_lib.RoutePlan,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
) -> bool:
  """Returns whether `routing_sort` should skip GMM planning and use XLA."""
  if num_rows == 0 or route_plan.method == route_plan_lib.RouteMethod.XLA:
    return True
  if route_plan.method is not None:
    return False
  return num_rows > route_plan_lib.default_max_tc_smem_rows(route_plan) or bool(
      gmm_plan is not None and gmm_plan.live_group_walk
  )


def resolve_route_params(
    *,
    x_spec: tensor_spec.ActivationSpec,
    w1_spec: tensor_spec.WeightSpec,
    w2_spec: tensor_spec.WeightSpec,
    spec: moe_spec_lib.RoutingMoESpec,
    plan: ResolvedMoEPlan,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> tuple[int, route_plan_lib.ResolvedRoutePlan]:
  """Resolves `tile_m` and `ResolvedRoutePlan` for `routing_sort`."""
  num_rows = spec.num_tokens * spec.topk
  route_plan = plan.route_plan
  gmm_plan = plan.gmm_plan
  xla_plan = route_plan_lib.ResolvedRoutePlan(
      method=route_plan_lib.RouteMethod.XLA, num_banks=1, use_bitmask=False
  )
  if _should_fallback_to_xla(num_rows, route_plan, gmm_plan):
    return 1, xla_plan

  if tpu_info is None:
    tpu_info = extended_tpu_info.get_extended_tpu_info(mesh=spec.mesh)
  remote_axis = (spec.ep_axis or None) if plan.remote_scatter else None
  size_ep = spec.ep_size if remote_axis is not None else 1
  gather_spec = tensor_spec.RoutingSpec(num_indices=num_rows, remote_axis=None)
  scatter_spec = tensor_spec.RoutingSpec(
      num_indices=num_rows, remote_axis=remote_axis
  )
  resolved_gmm_plan = gmm_plan_lib.resolve_plan(
      x_spec=x_spec,
      w_spec=w1_spec,
      w2_spec=w2_spec,
      gather_spec=gather_spec,
      scatter_spec=scatter_spec,
      num_global_groups=spec.w1.group_size,
      fuse_act=spec.activation,
      out_format=plan.scatter_format,
      custom_plan=gmm_plan,
      precomputed_metadata=True,
      tpu_info=tpu_info,
      size_ep=size_ep,
  )
  if not resolved_gmm_plan.smem_indices:
    if route_plan.method is None:
      return 1, xla_plan
    raise ValueError("TC_SMEM routing requires smem_indices=True.")
  r_spec = route_spec_lib.RouteSpec.create(
      num_tokens=spec.num_tokens,
      topk=spec.topk,
      num_global_groups=spec.w1.group_size,
      size_local_groups=w1_spec.group_size,
      tile_m=resolved_gmm_plan.tile_m,
      remote_axis=remote_axis,
  )
  resolved_route = route_plan_lib.ResolvedRoutePlan.create(
      route_plan, spec=r_spec, tpu_info=tpu_info
  )
  return resolved_gmm_plan.tile_m, resolved_route
