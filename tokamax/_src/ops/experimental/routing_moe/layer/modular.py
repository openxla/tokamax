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

"""Modular MoE entry point accepting pre-computed top-k weights and indices."""

import dataclasses
import functools

import jax
from jax import numpy as jnp
from jax import sharding
from tokamax._src.ops.experimental.routing_moe.combine import kernel as combine
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import config
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack
from tokamax._src.ops.experimental.routing_moe.route import kernel as route


def _prepare_ep_inputs(
    topk_weights: jax.Array,
    w2_bias: jax.Array | None,
    ep_shard_idx: jax.Array | None,
    *,
    local_num_experts: int,
    cfg: config.RoutingMoEConfig,
) -> tuple[int, jax.Array, jax.Array | None, jax.Array]:
  """Derives global expert count, shard group offset, and EP-local inputs."""
  if cfg.ep_axis is None:
    return (
        local_num_experts,
        jnp.array([0], dtype=jnp.int32),
        w2_bias,
        topk_weights,
    )

  num_ep_shards = jax.lax.axis_size(cfg.ep_axis)
  global_num_experts = local_num_experts * num_ep_shards
  if ep_shard_idx is None:
    ep_shard_idx = jax.lax.axis_index(cfg.ep_axis)
  elif not jnp.isscalar(ep_shard_idx):
    ep_shard_idx = ep_shard_idx[0]
  group_offset = jnp.array([ep_shard_idx * local_num_experts], dtype=jnp.int32)
  if w2_bias is not None:
    w2_bias = jnp.where(ep_shard_idx == 0, w2_bias, 0)
  if cfg.plan.remote_scatter and not cfg.use_sp:
    num_local_tokens = topk_weights.shape[0] // num_ep_shards
    topk_weights = jax.lax.dynamic_slice_in_dim(
        topk_weights,
        ep_shard_idx * num_local_tokens,
        num_local_tokens,
        axis=0,
    )
  return global_num_experts, group_offset, w2_bias, topk_weights


def _all_gather_activation(
    x_compact: arg.ActivationWrapper[jax.Array], axis_name: tuple[str, ...]
) -> arg.ActivationWrapper[jax.Array]:
  """Perform all-gather with zero-cost compact <-> large layout conversion."""
  x_shape = x_compact.data.shape
  # Because XLA all-gather only supports large layout, we need to perform
  # reshape into large layout first. But since large layout with last dim
  # of 128 has the same data arrangement as compact layout, the reshape is free.
  x_large = jax.lax.all_gather(
      x_compact.data.reshape(-1, x_shape[-1]),
      axis_name=axis_name,
      axis=0,
      tiled=True,
  )
  x_new = x_large.reshape(-1, *x_shape[1:])
  spec_new = dataclasses.replace(x_compact.spec, row_size=x_new.shape[0])
  return arg.ActivationWrapper(data=x_new, scale=None, spec=spec_new)


def _align_gmm_smem_indices(
    route_plan: route.RoutePlan,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
) -> gmm_plan_lib.RoutingGmmPlan | None:
  """Aligns `gmm_plan.smem_indices` with an explicit `route_plan` setting."""
  if route_plan.smem_indices is None:
    return gmm_plan
  if (
      gmm_plan is not None
      and gmm_plan.smem_indices is not None
      and gmm_plan.smem_indices != route_plan.smem_indices
  ):
    raise ValueError(
        f"route_plan.smem_indices ({route_plan.smem_indices}) conflicts with"
        f" gmm_plan.smem_indices ({gmm_plan.smem_indices})."
    )
  if gmm_plan is None:
    return gmm_plan_lib.RoutingGmmPlan(smem_indices=route_plan.smem_indices)
  return dataclasses.replace(gmm_plan, smem_indices=route_plan.smem_indices)


def _resolve_route_params(
    *,
    x_spec: spec_lib.ActivationSpec,
    w1_spec: spec_lib.WeightSpec,
    w2_spec: spec_lib.WeightSpec,
    num_rows: int,
    global_num_experts: int,
    remote_axis: str | None,
    cfg: config.RoutingMoEConfig,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
) -> tuple[int, route.RoutePlan, gmm_plan_lib.RoutingGmmPlan | None]:
  """Resolves `tile_m`, `RoutePlan`, and aligned `gmm_plan` for `routing_gmm`."""
  route_plan = cfg.plan.route_plan
  xla_plan = dataclasses.replace(route_plan, method=route.RouteMethod.XLA)
  if not route.uses_precomputed_metadata(route_plan, num_rows=num_rows):
    return 1, xla_plan, gmm_plan
  if (
      route_plan.method is None
      and gmm_plan is not None
      and gmm_plan.live_group_walk
  ):
    return 1, xla_plan, gmm_plan

  aligned_gmm_plan = _align_gmm_smem_indices(route_plan, gmm_plan)
  gather_spec = spec_lib.RoutingSpec(
      num_indices=num_rows, remote_axis=None, pad_size=0
  )
  scatter_spec = spec_lib.RoutingSpec(
      num_indices=num_rows, remote_axis=remote_axis, pad_size=0
  )
  resolved_gmm_plan = gmm.resolve_plan(
      x_spec=x_spec,
      w_spec=w1_spec,
      w2_spec=w2_spec,
      gather_spec=gather_spec,
      scatter_spec=scatter_spec,
      num_global_groups=global_num_experts,
      fuse_act=cfg.activation,
      out_format=cfg.gmm_out_format,
      custom_plan=aligned_gmm_plan,
      precomputed_metadata=True,
  )
  if not resolved_gmm_plan.fuse_up_and_down and route_plan.method is None:
    return 1, xla_plan, gmm_plan

  smem_indices = resolved_gmm_plan.smem_indices
  pad_size = (
      (0 if smem_indices else resolved_gmm_plan.tile_m_idx)
      if route_plan.pad_size is None
      else route_plan.pad_size
  )
  effective_plan = dataclasses.replace(
      route_plan, smem_indices=smem_indices, pad_size=pad_size
  )
  return resolved_gmm_plan.tile_m, effective_plan, aligned_gmm_plan


def _routing_moe_local(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    ep_shard_idx: jax.Array | None,
    *,
    cfg: config.RoutingMoEConfig,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None,
) -> jax.Array:
  """MPMD MoE function that invokes io kernels and routing gmm."""

  local_num_experts = w1.shape[0]

  # Step 1: Bookkeep sharding related logistics.
  global_num_experts, group_offset, w2_bias, topk_weights = _prepare_ep_inputs(
      topk_weights,
      w2_bias,
      ep_shard_idx,
      local_num_experts=local_num_experts,
      cfg=cfg,
  )

  # Step 2: Preprocess inputs for routing gmm.
  # If SP is used, this must be done before all-gather to reduce cost.
  x_compact = pack.input_pack(x, cfg.gmm_in_format)

  if cfg.use_sp:
    # Step 3: If input is not replicated (SP), perform all-gather.
    if not cfg.plan.remote_scatter:
      topk_weights = jax.lax.all_gather(
          topk_weights, axis_name=cfg.reduction_axis, axis=0, tiled=True
      )
    topk_indices = jax.lax.all_gather(
        topk_indices, axis_name=cfg.reduction_axis, axis=0, tiled=True
    )
    x_compact = _all_gather_activation(x_compact, axis_name=cfg.reduction_axis)

  # Step 4: Sort indices and build routing / tile metadata.
  # NOTE: Unlike topk, index sorting has to be done after all-gather to ensure
  # all shards have the same information.
  w1_wrapper = arg.SingleWeightWrapper.create(
      w1, w1_scale, w1_bias, fused_gate_up=True
  )
  w2_wrapper = arg.SingleWeightWrapper.create(w2, w2_scale, w2_bias)
  remote_axis = cfg.ep_axis if cfg.plan.remote_scatter else None
  tile_m, route_plan, effective_gmm_plan = _resolve_route_params(
      x_spec=x_compact.spec,
      w1_spec=w1_wrapper.spec,
      w2_spec=w2_wrapper.spec,
      num_rows=topk_indices.size,
      global_num_experts=global_num_experts,
      remote_axis=remote_axis,
      cfg=cfg,
      gmm_plan=gmm_plan,
  )
  routing = route.routing_sort(
      topk_indices,
      num_global_groups=global_num_experts,
      size_local_groups=local_num_experts,
      tile_m=tile_m,
      group_offset=group_offset,
      remote_axis=remote_axis,
      plan=route_plan,
  )

  # Step 5: Invoke GMM Gate and Up.
  gmm_res = gmm.routing_gmm(
      x=x_compact,
      w=w1_wrapper,
      w2=w2_wrapper,
      group_sizes=routing.group_sizes,
      gather=routing.gather,
      scatter=routing.scatter,
      fuse_act=cfg.activation,
      out_format=cfg.gmm_out_format,
      group_offset=None if routing.tile_metadata is not None else group_offset,
      row_group=routing.row_group,
      precomputed_metadata=routing.tile_metadata,
      custom_plan=effective_gmm_plan,
  )

  # Step 6: Postprocess outputs from routing gmm. With remote_scatter or
  # without EP sharding, every row in gmm_res is valid on this shard.
  if cfg.plan.remote_scatter or cfg.ep_axis is None:
    out = combine.output_reduce_unpack(gmm_res, topk_weights)
  else:
    out = combine.output_reduce_unpack(
        gmm_res,
        topk_weights,
        topk_indices,
        group_offset,
        local_num_experts,
    )

  # Step 7: Combine across devices.
  match cfg.output_collective:
    case config.OutputCollective.NONE:
      return out
    case config.OutputCollective.ALL_GATHER:
      return jax.lax.all_gather(
          out, axis_name=cfg.reduction_axis, axis=0, tiled=True
      )
    case config.OutputCollective.REDUCE_SCATTER:
      return jax.lax.psum_scatter(
          out, axis_name=cfg.reduction_axis, scatter_dimension=0, tiled=True
      )
    case config.OutputCollective.ALL_REDUCE:
      return jax.lax.psum(out, axis_name=cfg.reduction_axis)


@jax.jit(
    static_argnames=(
        "mesh",
        "activation",
        "tp_axis",
        "ep_axis",
        "use_sp",
        "reduce_output",
        "moe_plan",
        "gmm_plan",
    )
)
def routing_moe(
    hidden_states: jax.Array,
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    mesh: sharding.Mesh,
    activation: str,
    tp_axis: str | None,
    ep_axis: str | None,
    use_sp: bool = False,
    reduce_output: bool = True,
    moe_plan: moe_plan_lib.RoutingMoEPlan | None = None,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None,
    ep_shard_idx: jax.Array | None = None,
) -> jax.Array:
  """Route tokens in hidden_states into each experts based on routing.

  Args:
    hidden_states: [num_tokens, hidden_size]
    topk_weights: routing weights of selected experts [num_tokens, topk]
    topk_indices: expert indices of selected experts [num_tokens, topk]
    w1: first moe weights [num_experts, hidden_size, intermediate_size * 2]
    w2: second moe weights [num_experts, intermediate_size, hidden_size]
    w1_scale: optional w1 scale, `[num_experts, num_blocks, 1,
      intermediate_size * 2]` or block-scaled `[num_experts, scale_rows,
      intermediate_size * 2]`.
    w2_scale: optional w2 scale, `[num_experts, num_blocks, 1, hidden_size]` or
      block-scaled `[num_experts, scale_rows, hidden_size]`.
    w1_bias: optional bias of w1 [num_experts, 1, intermediate_size * 2]
    w2_bias: optional bias of w2 [num_experts, 1, hidden_size]
    mesh: mesh to perform moe.
    activation: activation function to perform on the output of w1.
    tp_axis: tensor parallelism axis name.
    ep_axis: expert parallelism axis name.
    use_sp: use sequence parallelism.
    reduce_output: reduce output across devices.
    moe_plan: optional MoE layer execution plan.
    gmm_plan: optional GMM kernel execution plan.
    ep_shard_idx: optional int32 [num_shards] that holds each ep_shard's index.

  Returns:
    Output of moe operation. [num_tokens, hidden_size] if reduce_output=True,
    else [num_shards * num_tokens, hidden_size].
  """
  if w1_bias is not None or w2_bias is not None:
    raise NotImplementedError("Bias is currently not supported.")

  resolved_plan = moe_plan_lib.ResolvedMoEPlan.create(
      moe_plan, x_dtype=hidden_states.dtype
  )
  cfg = config.RoutingMoEConfig.create(
      tp_axis=tp_axis,
      ep_axis=ep_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
      activation=activation,
      plan=resolved_plan,
      mesh=mesh,
      w1_scale_shape=None if w1_scale is None else w1_scale.shape,
      w2_scale_shape=None if w2_scale is None else w2_scale.shape,
  )

  # PartitionSpec leaves match None inputs because None has no PyTree leaves.
  return jax.shard_map(
      functools.partial(
          _routing_moe_local,
          cfg=cfg,
          gmm_plan=gmm_plan,
      ),
      mesh=mesh,
      in_specs=(
          cfg.act_pspec,
          cfg.act_pspec,
          cfg.act_pspec,
          cfg.w1_pspec,
          cfg.w2_pspec,
          cfg.w1_scale_pspec,
          cfg.w2_scale_pspec,
          cfg.w1_bias_pspec,
          cfg.w2_bias_pspec,
          cfg.ep_shard_idx_pspec,
      ),
      out_specs=cfg.out_pspec,
      check_vma=False,
  )(
      hidden_states,
      topk_weights,
      topk_indices,
      w1,
      w2,
      w1_scale,
      w2_scale,
      w1_bias,
      w2_bias,
      ep_shard_idx,
  )
