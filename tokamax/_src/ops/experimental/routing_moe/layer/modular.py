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
from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
from tokamax._src.ops.experimental.routing_moe.combine import kernel as combine
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import config
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan_lib


def _pack_plan_for_layer(
    cfg: config.RoutingMoEConfig,
    *,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> pack_plan_lib.InputPackPlan | None:
  """Caps `input_pack` scoped VMEM when weight prefetch may run concurrently."""
  pack_plan = cfg.plan.pack_plan
  if pack_plan is not None and pack_plan.vmem_limit_bytes is not None:
    return pack_plan
  gmm_prefetched_w = (
      None if cfg.plan.gmm_plan is None else cfg.plan.gmm_plan.prefetched_w
  )
  may_prefetch_w = (
      cfg.allow_gmm_weight_prefetch
      if gmm_prefetched_w is None
      else gmm_prefetched_w
  )
  if not may_prefetch_w:
    return pack_plan
  # XLA may schedule `input_pack` while prefetched weight buffers are live; cap
  # its scoped VMEM to XLA's default scoped VMEM budget instead of full chip
  # VMEM.
  min_pack_vmem_bytes = 4 * 1024 * 1024
  if tpu_info is None:
    tpu_info = extended_tpu_info.get_extended_tpu_info()
  vmem_limit = min(
      tpu_info.vmem_budget_bytes,
      max(
          gmm_plan_lib.default_scoped_vmem_bytes(tpu_info), min_pack_vmem_bytes
      ),
  )
  return dataclasses.replace(
      pack_plan or pack_plan_lib.InputPackPlan(),
      vmem_limit_bytes=vmem_limit,
  )


def _prepare_inputs(
    topk_indices: jax.Array,
    topk_weights: jax.Array,
    ep_shard_idx: jax.Array | None,
    *,
    local_num_experts: int,
    cfg: config.RoutingMoEConfig,
) -> tuple[int, jax.Array, jax.Array, jax.Array]:
  """Derives global expert count, shard group offset, and EP-local inputs."""
  num_ep_shards = jax.lax.axis_size(cfg.spec.ep_axis)
  if ep_shard_idx is None:
    ep_shard_idx = jax.lax.axis_index(cfg.spec.ep_axis)
  elif not jnp.isscalar(ep_shard_idx):
    ep_shard_idx = ep_shard_idx[0]
  global_num_experts = local_num_experts * num_ep_shards

  # Calculate starting expert group offset of the current shard.
  group_offset = jnp.array([ep_shard_idx * local_num_experts], dtype=jnp.int32)
  # No computation is needed when topk_weights = 0. Setting that value to
  # global_num_experts cleanly allows GMM to skip the compute.
  topk_indices = jnp.where(topk_weights == 0, global_num_experts, topk_indices)

  if cfg.plan.remote_scatter and not cfg.spec.use_sp:
    num_local_tokens = topk_weights.shape[0] // num_ep_shards
    topk_weights = jax.lax.dynamic_slice_in_dim(
        topk_weights,
        ep_shard_idx * num_local_tokens,
        num_local_tokens,
        axis=0,
    )
  return global_num_experts, group_offset, topk_indices, topk_weights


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
    logical_weight_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """MPMD MoE function that invokes io kernels and routing gmm."""

  local_num_experts = w1.shape[0]
  topk = topk_indices.shape[-1]

  # Step 1: Bookkeep sharding related logistics.
  global_num_experts, group_offset, topk_indices, topk_weights = (
      _prepare_inputs(
          topk_indices,
          topk_weights,
          ep_shard_idx,
          local_num_experts=local_num_experts,
          cfg=cfg,
      )
  )

  # TP shards each produce a partial w2 output that is summed, so each adds an
  # equal share of w2_bias. This avoids lax.axis_index, which torch_tpu can't
  # compile outside a Pallas kernel.
  if w2_bias is not None and cfg.spec.tp_axis:
    w2_bias = w2_bias / jax.lax.axis_size(cfg.spec.tp_axis)

  # Step 2: Preprocess inputs for routing gmm.
  # If SP is used, this must be done before all-gather to reduce cost.
  x_compact = pack.input_pack(
      x, cfg.gmm_in_format, plan=_pack_plan_for_layer(cfg)
  )

  if cfg.spec.use_sp and cfg.spec.reduction_axis:
    # Step 3: If input is not replicated (SP), perform all-gather.
    if cfg.plan.remote_scatter:
      x_compact, (topk_indices,) = packed_gather.all_gather_data(
          x_compact,
          (topk_indices,),
          axis_name=cfg.spec.reduction_axis,
      )
    else:
      x_compact, (topk_indices, topk_weights) = packed_gather.all_gather_data(
          x_compact,
          (topk_indices, topk_weights),
          axis_name=cfg.spec.reduction_axis,
      )

  # Step 4: Sort indices and compute expert group sizes.
  # NOTE: Unlike topk, index sorting has to be done after all-gather to ensure
  # all shards have the same information.
  topk_indices_flat = topk_indices.flatten()
  # One stable sort gives both the order of the routed rows and, as its sorted
  # keys, the group of each sorted row (`row_group`), so the latter is free.
  row_group, topk_argsort_indices = jax.lax.sort_key_val(
      topk_indices_flat,
      jnp.arange(topk_indices_flat.size, dtype=jnp.int32),
      is_stable=True,
  )
  group_sizes = jax.nn.one_hot(
      topk_indices_flat, global_num_experts, dtype=jnp.int32
  ).sum(axis=0)

  # Step 5: Invoke GMM Gate and Up.
  gmm_res = gmm.routing_gmm(
      x=x_compact,
      w=arg.SingleWeightWrapper.create(
          w1,
          w1_scale,
          w1_bias,
          fused_gate_up=True,
          logical_weight_dtype=logical_weight_dtype,
      ),
      w2=arg.SingleWeightWrapper.create(
          w2, w2_scale, w2_bias, logical_weight_dtype=logical_weight_dtype
      ),
      group_sizes=group_sizes,
      gather=arg.RoutingWrapper.create(topk_argsort_indices // topk),
      scatter=arg.RoutingWrapper.create(
          topk_argsort_indices,
          remote_axis=cfg.spec.ep_axis if cfg.plan.remote_scatter else None,
      ),
      fuse_act=cfg.spec.activation,
      out_format=cfg.gmm_out_format,
      group_offset=group_offset,
      row_group=row_group,
      custom_plan=cfg.plan.gmm_plan,
      allow_auto_prefetch_w=cfg.allow_gmm_weight_prefetch,
  )

  # Step 6: Postprocess outputs from routing gmm. With remote_scatter or
  # without EP sharding, every row in gmm_res is valid on this shard.
  if cfg.plan.remote_scatter or not cfg.spec.ep_axis:
    out = combine.output_reduce_unpack(
        gmm_res, topk_weights, plan=cfg.plan.combine_plan
    )
  else:
    out = combine.output_reduce_unpack(
        gmm_res,
        topk_weights,
        topk_indices,
        group_offset,
        local_num_experts,
        plan=cfg.plan.combine_plan,
    )

  # Step 7: Combine across devices.
  match cfg.output_collective:
    case config.OutputCollective.NONE:
      return out
    case config.OutputCollective.ALL_GATHER:
      return jax.lax.all_gather(
          out, axis_name=cfg.spec.reduction_axis, axis=0, tiled=True
      )
    case config.OutputCollective.REDUCE_SCATTER:
      return jax.lax.psum_scatter(
          out,
          axis_name=cfg.spec.reduction_axis,
          scatter_dimension=0,
          tiled=True,
      )
    case config.OutputCollective.ALL_REDUCE:
      return jax.lax.psum(out, axis_name=cfg.spec.reduction_axis)


@jax.jit(
    static_argnames=(
        "mesh",
        "activation",
        "tp_axis",
        "ep_axis",
        "use_sp",
        "reduce_output",
        "plan",
        "logical_weight_dtype",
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
    tp_axis: tensor_spec.AxisSpec,
    ep_axis: tensor_spec.AxisSpec,
    use_sp: bool = False,
    reduce_output: bool = True,
    plan: moe_plan_lib.RoutingMoEPlan | None = None,
    ep_shard_idx: jax.Array | None = None,
    *,
    logical_weight_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Route tokens in hidden_states into each expert based on routing.

  Args:
    hidden_states: [num_tokens, hidden_size]
    topk_weights: routing weights of selected experts [num_tokens, topk]
    topk_indices: expert indices of selected experts [num_tokens, topk]
    w1: first moe weights [num_experts, hidden_size, intermediate_size * 2]
    w2: second moe weights [num_experts, intermediate_size, hidden_size]
    w1_scale: optional w1 scale, `[num_experts, num_blocks, 1, intermediate_size
      * 2]` or block-scaled `[num_experts, scale_rows, intermediate_size * 2]`.
    w2_scale: optional w2 scale, `[num_experts, num_blocks, 1, hidden_size]` or
      block-scaled `[num_experts, scale_rows, hidden_size]`.
    w1_bias: optional bias of w1 [num_experts, 1, intermediate_size * 2]
    w2_bias: optional bias of w2 [num_experts, 1, hidden_size]
    mesh: mesh to perform moe.
    activation: activation function to perform on the output of w1.
    tp_axis: tensor parallelism mesh axis name(s).
    ep_axis: expert parallelism mesh axis name(s).
    use_sp: use sequence parallelism.
    reduce_output: reduce output across devices.
    plan: optional MoE layer execution plan.
    ep_shard_idx: optional int32 [num_shards] that holds each ep_shard's index.
    logical_weight_dtype: optional logical weight dtype to bitcast w1 and w2 to
      inside the kernel without an HBM copy. Storage bitwidth must be an integer
      multiple of logical bitwidth, with packed elements along axis 1.

  Returns:
    Output of moe operation. [num_tokens, hidden_size] if reduce_output=True,
    else [num_shards * num_tokens, hidden_size].
  """
  if hidden_states.ndim != 2:
    raise ValueError(
        f"Expected 2D hidden_states, got shape {hidden_states.shape}."
    )
  if topk_weights.ndim != 2 or topk_weights.shape != topk_indices.shape:
    raise ValueError(
        "Expected 2D topk_weights and topk_indices with matching shapes, got"
        f" {topk_weights.shape} and {topk_indices.shape}."
    )
  if topk_indices.shape[0] != hidden_states.shape[0]:
    raise ValueError(
        f"topk_indices tokens ({topk_indices.shape[0]}) must match"
        f" hidden_states tokens ({hidden_states.shape[0]})."
    )

  x_spec = tensor_spec.ActivationSpec(
      row_size=hidden_states.shape[0],
      col_size=hidden_states.shape[1],
      dtype=hidden_states.dtype,
      quant=None,
  )
  w1_spec = arg.SingleWeightWrapper.create(
      w1,
      w1_scale,
      w1_bias,
      fused_gate_up=True,
      logical_weight_dtype=logical_weight_dtype,
  ).spec
  w2_spec = arg.SingleWeightWrapper.create(
      w2, w2_scale, w2_bias, logical_weight_dtype=logical_weight_dtype
  ).spec
  moe_spec = moe_spec_lib.RoutingMoESpec.create(
      x=x_spec,
      topk=topk_indices.shape[1],
      w1=w1_spec,
      w2=w2_spec,
      activation=activation,
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
  )
  resolved_plan = moe_plan_lib.ResolvedMoEPlan.create(
      plan,
      spec=moe_spec,
      tpu_info=extended_tpu_info.get_extended_tpu_info(mesh=mesh),
  )
  cfg = config.RoutingMoEConfig(spec=moe_spec, plan=resolved_plan)

  # PartitionSpec leaves match None inputs because None has no PyTree leaves.
  return jax.shard_map(
      functools.partial(
          _routing_moe_local,
          cfg=cfg,
          logical_weight_dtype=logical_weight_dtype,
      ),
      mesh=mesh,
      in_specs=(
          moe_spec.act_pspec,
          moe_spec.act_pspec,
          moe_spec.act_pspec,
          moe_spec.w1_pspec,
          moe_spec.w2_pspec,
          moe_spec.w1_scale_pspec,
          moe_spec.w2_scale_pspec,
          moe_spec.w1_bias_pspec,
          moe_spec.w2_bias_pspec,
          moe_spec.ep_shard_idx_pspec,
      ),
      out_specs=moe_spec.out_pspec,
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
