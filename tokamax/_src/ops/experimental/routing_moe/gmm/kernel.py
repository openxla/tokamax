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
from tokamax._src.ops.experimental.routing_moe.gmm import memory_ref
from tokamax._src.ops.experimental.routing_moe.gmm import metadata
from tokamax._src.ops.experimental.routing_moe.gmm import pipeline
from tokamax._src.ops.experimental.routing_moe.gmm import plan


def _padded_indices(
    routing: arg.RoutingWrapper[jax.Array] | None, pad_size: int
) -> jax.Array | None:
  """Pads indices by `pad_size` so tile DMA and indexing stay in bounds."""
  if routing is None:
    return None
  return jnp.pad(routing.indices, (0, pad_size))


def _weight_ref(
    wrapper: arg.SingleWeightWrapper[jax.Array],
) -> memory_ref.SingleWeightRef[jax.Array]:
  """Unwraps a `SingleWeightWrapper` into a `SingleWeightRef`."""
  w_scale = wrapper.scale
  if isinstance(wrapper.spec.quant, tensor_spec.SubchannelQuantSpec):
    assert w_scale is not None
    w_scale = w_scale.astype(jnp.float32)
  return memory_ref.SingleWeightRef(
      weight=wrapper.weight, scale=w_scale, bias=wrapper.bias
  )


def _validate_precomputed_metadata(
    precomputed: arg.TileMetadataWrapper[jax.Array],
    cfg: config.RoutingGmmConfig,
) -> None:
  """Validates that `precomputed` matches `cfg`'s tiling and group specs."""
  mspec = precomputed.spec
  if mspec.tile_m != cfg.plan.tile_m:
    raise ValueError(
        f"precomputed_metadata tile_m ({mspec.tile_m}) must match resolved"
        f" tile_m ({cfg.plan.tile_m})."
    )
  if mspec.size_local_groups != cfg.spec.size_local_groups:
    raise ValueError(
        f"precomputed_metadata size_local_groups ({mspec.size_local_groups})"
        f" must match w.group_size ({cfg.spec.size_local_groups})."
    )
  if mspec.num_rows != cfg.spec.size_out_m:
    raise ValueError(
        f"precomputed_metadata num_rows ({mspec.num_rows}) must match"
        f" size_out_m ({cfg.spec.size_out_m})."
    )


def _prepare_metadata_args(
    group_sizes: jax.Array | None,
    *,
    row_group: jax.Array | None,
    group_offset: jax.Array | None,
    precomputed_metadata: arg.TileMetadataWrapper[jax.Array] | None,
    cfg: config.RoutingGmmConfig,
) -> tuple[
    metadata.MetadataInputs[jax.Array]
    | metadata.PrecomputedMetadataInputs[jax.Array],
    Any,
]:
  """Builds SMEM metadata inputs and optional scratch spec."""
  if precomputed_metadata is not None:
    _validate_precomputed_metadata(precomputed_metadata, cfg)
    metadata_in = metadata.PrecomputedMetadataInputs[jax.Array](
        gm_id_to_group_id=precomputed_metadata.gm_id_to_group_id,
        gm_id_to_m_offset=precomputed_metadata.gm_id_to_m_offset,
        gm_id_to_num_rows=precomputed_metadata.gm_id_to_num_rows,
        num_gm=precomputed_metadata.num_gm,
    )
    return memory_ref.map_memory_constraint(metadata_in, pltpu.SMEM), None

  assert group_sizes is not None
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  else:
    group_offset = jnp.atleast_1d(group_offset).astype(jnp.int32)
  row_group_i32 = None if row_group is None else row_group.astype(jnp.int32)
  metadata_in, metadata_scratch = metadata.create_metadata(
      group_sizes.astype(jnp.int32), group_offset, cfg, row_group=row_group_i32
  )
  return (
      memory_ref.map_memory_constraint(metadata_in, pltpu.SMEM),
      metadata_scratch,
  )


def _prepare_kernel_args(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array] | None,
    group_sizes: jax.Array | None,
    *,
    row_group: jax.Array | None,
    group_offset: jax.Array | None,
    gather: arg.RoutingWrapper[jax.Array] | None,
    scatter: arg.RoutingWrapper[jax.Array] | None,
    cfg: config.RoutingGmmConfig,
    precomputed_metadata: arg.TileMetadataWrapper[jax.Array] | None = None,
) -> tuple[
    metadata.MetadataInputs[jax.Array]
    | metadata.PrecomputedMetadataInputs[jax.Array],
    Any,
    memory_ref.PipelineInputs[jax.Array],
    pltpu.MemorySpace,
]:
  """Preprocesses XLA inputs and binds memory-space constraints."""
  smem_indices = cfg.plan.smem_indices
  pad_size = 0 if smem_indices else cfg.plan.tile_m_idx
  inputs = memory_ref.PipelineInputs[jax.Array](
      x=x.data,
      w=_weight_ref(w),
      w2=None if w2 is None else _weight_ref(w2),
      gather_idx=_padded_indices(gather, pad_size),
      scatter_idx=_padded_indices(scatter, pad_size),
  )

  metadata_in, metadata_scratch = _prepare_metadata_args(
      group_sizes,
      row_group=row_group,
      group_offset=group_offset,
      precomputed_metadata=precomputed_metadata,
      cfg=cfg,
  )

  idx_space = pltpu.SMEM if smem_indices else pltpu.HBM
  inputs = inputs.with_memory_constraints(
      x_space=cfg.x.memory_space, idx_space=idx_space
  )
  out = pltpu.HBM(cfg.out.spec.physical_compact_shape, cfg.out.spec.dtype)
  return metadata_in, metadata_scratch, inputs, out


def resolve_plan(
    *,
    x_spec: tensor_spec.ActivationSpec,
    w_spec: tensor_spec.WeightSpec,
    w2_spec: tensor_spec.WeightSpec | None,
    gather_spec: tensor_spec.RoutingSpec | None,
    scatter_spec: tensor_spec.RoutingSpec | None,
    num_global_groups: int,
    fuse_act: str | None = None,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    custom_plan: plan.RoutingGmmPlan | None = None,
    precomputed_metadata: bool = False,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
    size_ep: int | None = None,
) -> plan.ResolvedGmmPlan:
  """Resolves the concrete `ResolvedGmmPlan` for a `routing_gmm` call."""
  return plan.resolve_plan(
      x_spec=x_spec,
      w_spec=w_spec,
      w2_spec=w2_spec,
      gather_spec=gather_spec,
      scatter_spec=scatter_spec,
      num_global_groups=num_global_groups,
      fuse_act=fuse_act,
      out_format=out_format,
      custom_plan=custom_plan,
      precomputed_metadata=precomputed_metadata,
      tpu_info=tpu_info,
      size_ep=size_ep,
  )


def validate_metadata_source(
    group_sizes: jax.Array | None,
    row_group: jax.Array | None,
    group_offset: jax.Array | None,
    precomputed_metadata: arg.TileMetadataWrapper[jax.Array] | None,
) -> int:
  """Validates metadata inputs and returns `num_global_groups`."""
  if precomputed_metadata is not None:
    if (
        group_sizes is not None
        or row_group is not None
        or group_offset is not None
    ):
      raise ValueError(
          "group_sizes, row_group, and group_offset must be None when"
          " precomputed_metadata is provided."
      )
    return precomputed_metadata.spec.num_global_groups
  if group_sizes is None:
    raise ValueError(
        "Either group_sizes or precomputed_metadata must be provided."
    )
  return group_sizes.size


@jax.jit(static_argnames=("fuse_act", "out_format", "custom_plan"))
def routing_gmm(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array | None = None,
    *,
    w2: arg.SingleWeightWrapper[jax.Array] | None = None,
    row_group: jax.Array | None = None,
    group_offset: jax.Array | None = None,
    gather: arg.RoutingWrapper[jax.Array] | None = None,
    scatter: arg.RoutingWrapper[jax.Array] | None = None,
    fuse_act: str | None = None,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    custom_plan: plan.RoutingGmmPlan | None = None,
    precomputed_metadata: arg.TileMetadataWrapper[jax.Array] | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Computes grouped matrix multiplication with pipelined routing.

  Args:
    x: Input activation in compact layout.
    w: First (or only) expert weight.
    group_sizes: Row count per global expert group `[global_groups]`. Mutually
      exclusive with `precomputed_metadata`.
    w2: Optional second expert weight for the down projection.
    row_group: Optional global group ID per sorted row `[routed_rows]`.
    group_offset: Optional starting global group index for this shard `[1]`.
    gather: Optional input row-index map. Reads x contiguously when None.
    scatter: Optional output row-index map. Writes contiguously when None.
    fuse_act: Optional gated activation applied after the w projection.
    out_format: Optional target output format. Defaults to unquantized
      `bfloat16` when `x` is pre-quantized, or `x.spec.dtype` otherwise.
    custom_plan: Optional execution plan overriding heuristic defaults.
    precomputed_metadata: Optional pre-computed GMM tile schedule tables in
      SMEM, skipping in-kernel metadata generation.

  Returns:
    Output activation in compact layout.
  """
  if x.scale is not None:
    raise NotImplementedError(
        "Separate x.scale is not supported; pass scales inline in x.data."
    )
  num_global_groups = validate_metadata_source(
      group_sizes, row_group, group_offset, precomputed_metadata
  )
  gather_spec = None if gather is None else gather.spec
  scatter_spec = None if scatter is None else scatter.spec
  w2_spec = None if w2 is None else w2.spec

  # Step 1: Build problem spec, resolve format and plan, and assemble config.
  gmm_spec, resolved_out_format, resolved_plan, tpu_info = (
      plan.resolve_plan_context(
          x_spec=x.spec,
          w_spec=w.spec,
          w2_spec=w2_spec,
          gather_spec=gather_spec,
          scatter_spec=scatter_spec,
          num_global_groups=num_global_groups,
          fuse_act=fuse_act,
          out_format=out_format,
          custom_plan=custom_plan,
          size_row_group=0 if row_group is None else row_group.size,
          precomputed_metadata=precomputed_metadata is not None,
      )
  )
  if w2 is not None and not resolved_plan.fuse_up_and_down:
    # Even though plan has resolved to disable up and down fusion, we do not
    # override custom plan as we need to respect user's custom plan.
    # TODO: Figure out a better way to handle this. Maybe simply
    # raise error if up down fusion is not possible.
    precomputed_tile_m = (
        None
        if precomputed_metadata is None
        else precomputed_metadata.spec.tile_m
    )
    w1_plan, w2_plan = plan.unfused_plans(
        custom_plan, x.spec, precomputed_tile_m
    )
    gmm1_res = routing_gmm(
        x=x,
        w=w,
        group_sizes=group_sizes,
        row_group=row_group,
        group_offset=group_offset,
        gather=gather,
        fuse_act=fuse_act,
        custom_plan=w1_plan,
        precomputed_metadata=precomputed_metadata,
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
        precomputed_metadata=precomputed_metadata,
    )

  cfg = config.RoutingGmmConfig.create(
      spec=gmm_spec,
      out_format=resolved_out_format,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )

  # Step 2: Prepare kernel inputs and memory space constraints.
  metadata_in, metadata_scratch, inputs, out = _prepare_kernel_args(
      x,
      w,
      w2,
      group_sizes,
      row_group=row_group,
      group_offset=group_offset,
      gather=gather,
      scatter=scatter,
      cfg=cfg,
      precomputed_metadata=precomputed_metadata,
  )
  remote = cfg.out.mode == config.RoutingMode.REMOTE
  scratch_types = () if metadata_scratch is None else (metadata_scratch,)

  # Step 3: Call kernel.
  num_cores = cfg.tpu_info.num_cores
  # NOTE: On megacore hardware, this will incur redundant compute. Frture work
  # is needed to enable parallelism in such hardware.
  out_data = pl.kernel(
      functools.partial(pipeline.outer_pipeline, cfg=cfg),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=num_cores),
      out_type=out,
      scratch_types=scratch_types,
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
  )(metadata_in, inputs)
  return arg.ActivationWrapper(data=out_data, scale=None, spec=cfg.out.spec)
