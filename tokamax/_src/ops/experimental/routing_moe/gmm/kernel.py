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
"""Module that handles XLA side preprocessing and invokes routing gmm kernel.

Many of the tensor manipulation logic is intentionally placed here instead of
other modules. This is because we want any XLA side logic that is handled
outside of the kernel to be consolidated here without scavenging other modules.
"""

import dataclasses
import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import config
from tokamax._src.ops.experimental.routing_moe.gmm import metadata
from tokamax._src.ops.experimental.routing_moe.gmm import pipeline
from tokamax._src.ops.experimental.routing_moe.gmm import plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm.memory import data_ref
from tokamax._src.ops.experimental.routing_moe.gmm.memory import sram_io


def _padded_indices(
    routing: arg.RoutingWrapper[jax.Array] | None, pad_size: int
) -> jax.Array | None:
  """Pads indices by `pad_size` so tile DMA and indexing stay in bounds."""
  if routing is None:
    return None
  return jnp.pad(routing.indices, (0, pad_size))


def _weight_ref(
    wrapper: arg.SingleWeightWrapper[jax.Array],
) -> data_ref.SingleWeightRef[jax.Array]:
  """Unwraps a `SingleWeightWrapper` into a `SingleWeightRef`."""
  w_scale = wrapper.scale
  quant = wrapper.spec.quant
  if isinstance(quant, tensor_spec.SubchannelQuantSpec) and not isinstance(
      quant, tensor_spec.E4m3SubchannelQuantSpec
  ):
    assert w_scale is not None
    w_scale = w_scale.astype(jnp.float32)
  # Keep nvfp4's e4m3 block scales narrow: casting to f32 here would materialize
  # a 4x larger copy in HBM and 4x the scale DMA traffic. The kernel upcasts
  # them in registers instead.
  return data_ref.SingleWeightRef(
      weight=wrapper.weight,
      scale=w_scale,
      bias=wrapper.bias,
      global_scale=wrapper.global_scale,
  )


def _prepare_kernel_args(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array] | None,
    *,
    metadata_ref: metadata.MetadataRef[jax.Array],
    gather: arg.RoutingWrapper[jax.Array] | None,
    scatter: arg.RoutingWrapper[jax.Array] | None,
    cfg: config.RoutingGmmConfig,
) -> tuple[
    metadata.MetadataRef[jax.Array],
    sram_io.PipelineInputs[jax.Array],
    pltpu.MemorySpace,
]:
  """Preprocesses XLA inputs and binds memory-space constraints."""
  # Wrap inputs in the pipeline's parameter object. emit_pipeline needs HBM
  # refs and VMEM allocations to share one pytree structure, so the API
  # wrappers are reduced to their data here.
  smem_indices = cfg.plan.smem_indices
  pad_size = 0 if smem_indices else cfg.plan.tile_m_idx
  inputs = sram_io.PipelineInputs[jax.Array](
      x=x.data,
      w=_weight_ref(w),
      w2=None if w2 is None else _weight_ref(w2),
      gather_idx=_padded_indices(gather, pad_size),
      scatter_idx=_padded_indices(scatter, pad_size),
  )

  # Re-bind SMEM after pl.kernel resets returned avals to Device memory space.
  metadata_ref = sram_io.map_memory_constraint(metadata_ref, pltpu.SMEM)
  idx_space = pltpu.SMEM if smem_indices else pltpu.HBM
  inputs = inputs.with_memory_constraints(
      x_space=cfg.x.memory_space, idx_space=idx_space
  )
  out = pltpu.HBM(cfg.out.spec.physical_compact_shape, cfg.out.spec.dtype)
  return metadata_ref, inputs, out


def _prefetch_weights(
    metadata_ref: metadata.MetadataRef[jax.Array],
    w: data_ref.WeightRef[jax.Array],
    w2: data_ref.WeightRef[jax.Array] | None,
    *,
    cfg: config.RoutingGmmConfig,
) -> tuple[Any, Any]:
  """Launches async step-0 weight DMAs and returns mutable VMEM/semaphore refs."""
  vmem_types, sem_types = sram_io.weight_prefetch_out_types(w, w2, cfg)
  # Cap scoped VMEM to one VREG tile per SMEM input so live VMEM buffers stay
  # resident across this helper (matches compute_metadata).
  vreg_bytes = cfg.tpu_info.num_sublanes * cfg.tpu_info.sublane_bytes
  vmem_limit_bytes = len(jax.tree.leaves(metadata_ref)) * vreg_bytes
  w2_arg = w2 if cfg.plan.prefetch_w2 else None
  w_vmem, w_sem = pl.kernel(
      functools.partial(pipeline.prefetch_weights_kernel, cfg=cfg),
      mesh=pltpu.TensorCoreMesh(
          axis_name="core", num_cores=cfg.tpu_info.num_cores
      ),
      out_type=(vmem_types, sem_types),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=cfg.prefetch_w_kernel_name,
  )(metadata_ref, w, w2_arg)
  w_vmem_refs = jax.tree.map(
      lambda a: jax.new_ref(a, memory_space=pltpu.VMEM), w_vmem
  )
  w_sem_refs = jax.tree.map(
      lambda s: jax.new_ref(s, memory_space=pltpu.SEMAPHORE), w_sem
  )
  return w_vmem_refs, w_sem_refs


def _unfused_plans(
    custom_plan: plan.RoutingGmmPlan | None,
    x_spec: tensor_spec.ActivationSpec,
) -> tuple[plan.RoutingGmmPlan | None, plan.RoutingGmmPlan | None]:
  """Returns per-projection custom plans for unfused gate/up and down."""
  if custom_plan is None:
    return None, None
  w1_plan = dataclasses.replace(custom_plan, prefetch_w2=False)
  if x_spec.quant is not None:
    # Dynamic-quant block size only applies to the down projection here.
    w1_plan = dataclasses.replace(w1_plan, x_quant_block_size=None)
  # The w2 call reads the gathered `gmm1_res`, so `prefetched_x` is skipped and
  # external weight prefetch is disabled so it does not compete with w1 VMEM.
  w2_plan = dataclasses.replace(
      custom_plan, prefetched_x=None, prefetched_w=False, prefetch_w2=False
  )
  return w1_plan, w2_plan


@jax.jit(
    static_argnames=(
        "fuse_act",
        "out_format",
        "custom_plan",
        "allow_auto_prefetch_w",
    )
)
def routing_gmm(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    *,
    w2: arg.SingleWeightWrapper[jax.Array] | None = None,
    row_group: jax.Array | None = None,
    group_offset: jax.Array | None = None,
    gather: arg.RoutingWrapper[jax.Array] | None = None,
    scatter: arg.RoutingWrapper[jax.Array] | None = None,
    fuse_act: str | None = None,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    custom_plan: plan.RoutingGmmPlan | None = None,
    allow_auto_prefetch_w: bool = False,
) -> arg.ActivationWrapper[jax.Array]:
  """Computes grouped matrix multiplication with pipelined routing.

  Args:
    x: Input activation in compact layout.
    w: First (or only) expert weight.
    group_sizes: Row count per global expert group [global_groups].
    w2: Optional second expert weight for the down projection.
    row_group: Optional global group ID per sorted row [routed_rows].
    group_offset: Optional starting global group index for this shard [1].
    gather: Optional input row-index map. Reads x contiguously when None.
    scatter: Optional output row-index map. Writes contiguously when None.
    fuse_act: Optional gated activation applied after the w projection.
    out_format: Optional target output format. Defaults to unquantized
      `bfloat16` when `x` is pre-quantized, or `x.spec.dtype` otherwise.
    custom_plan: Optional execution plan overriding heuristic defaults.
    allow_auto_prefetch_w: Whether heuristic weight prefetching is permitted
      when `custom_plan.prefetched_w` is unset (e.g. under SP activation
      all-gather).

  Returns:
    Output activation in compact layout.
  """
  if x.scale is not None:
    raise NotImplementedError(
        "Separate x.scale is not supported; pass scales inline in x.data."
    )
  gather_spec = None if gather is None else gather.spec
  scatter_spec = None if scatter is None else scatter.spec
  w2_spec = None if w2 is None else w2.spec

  # Step 1: Build problem spec, resolve format and plan, and assemble config.
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  size_ep = 1
  if scatter_spec is not None and scatter_spec.remote_axis is not None:
    size_ep = jax.lax.axis_size(scatter_spec.remote_axis)
  gmm_spec = gmm_spec_lib.RoutingGmmSpec(
      x=x.spec,
      w=w.spec,
      w2=w2_spec,
      gather=gather_spec,
      scatter=scatter_spec,
      num_global_groups=group_sizes.size,
      fuse_act=fuse_act,
      size_ep=size_ep,
      size_row_group=0 if row_group is None else row_group.size,
  )
  resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=plan.inter_dtype(x.spec),
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  resolved_plan = plan.ResolvedGmmPlan.create(
      custom_plan,
      spec=gmm_spec,
      out_format=resolved_out_format,
      tpu_info=tpu_info,
      allow_auto_prefetch_w=allow_auto_prefetch_w,
  )
  if w2 is not None and not resolved_plan.fuse_up_and_down:
    # Even though plan has resolved to disable up and down fusion, we do not
    # override custom plan as we need to respect user's custom plan.
    # TODO: Figure out a better way to handle this. Maybe simply
    # raise error if up down fusion is not possible.
    w1_plan, w2_plan = _unfused_plans(custom_plan, x.spec)
    gmm1_res = routing_gmm(
        x=x,
        w=w,
        group_sizes=group_sizes,
        row_group=row_group,
        group_offset=group_offset,
        gather=gather,
        fuse_act=fuse_act,
        custom_plan=w1_plan,
        allow_auto_prefetch_w=allow_auto_prefetch_w,
    )
    return routing_gmm(
        x=gmm1_res,
        w=w2,
        group_sizes=group_sizes,
        row_group=row_group,
        group_offset=group_offset,
        scatter=scatter,
        out_format=resolved_out_format,
        custom_plan=w2_plan,
    )

  cfg = config.RoutingGmmConfig.create(
      spec=gmm_spec,
      out_format=resolved_out_format,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )

  # Step 2: Compute per-tile SMEM metadata in a standalone helper kernel.
  metadata_ref = metadata.compute_metadata(
      group_sizes, group_offset, cfg, row_group=row_group
  )

  # Step 3: Prepare kernel inputs and memory space constraints.
  metadata_ref, inputs, out = _prepare_kernel_args(
      x,
      w,
      w2,
      metadata_ref=metadata_ref,
      gather=gather,
      scatter=scatter,
      cfg=cfg,
  )
  remote = cfg.out.mode == config.RoutingMode.REMOTE

  prefetched_w = (
      _prefetch_weights(metadata_ref, inputs.w, inputs.w2, cfg=cfg)
      if cfg.plan.prefetched_w
      else None
  )

  # Step 4: Call kernel.
  num_cores = cfg.tpu_info.num_cores
  # NOTE: On megacore hardware, this will incur redundant compute. Frture work
  # is needed to enable parallelism in such hardware.
  out_data = pl.kernel(
      functools.partial(pipeline.outer_pipeline, cfg=cfg),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=num_cores),
      out_type=out,
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
          disable_bounds_checks=True,
          # Remote DMA barriers use the collective barrier semaphore.
          collective_id=0 if remote else None,
          # NOTE: This is critical to ensure DMA instructions are correctly
          # scheduled to avoid resource contention.
          flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
      ),
      name=cfg.kernel_name,
      metadata=cfg.kernel_metadata,
  )(metadata_ref, inputs, prefetched_w)
  return arg.ActivationWrapper(data=out_data, scale=None, spec=cfg.out.spec)
