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
"""Input relayout helper from large to compact layout."""

import functools
import typing

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import quant_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.pack import config
from tokamax._src.ops.experimental.routing_moe.pack import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import spec as spec_lib


def _quantize_rows(
    x: jax.Array,  # [rows, dim_size]
    *,
    dtype: jnp.dtype,
    quant: tensor_spec.SubchannelQuantSpec,
    num_lanes: int,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `x` by `quant.block_size` and packs block scales into lanes."""
  cols = x.shape[-1]
  block_size = quant.block_size
  q_blocks = []
  block_scales = []
  for start in range(0, cols, block_size):
    block = x[:, start : min(start + block_size, cols)]
    scale, inv_scale = quant_util.compute_scale(block, dtype, quant)
    q_blocks.append(quant_util.quantize(block, inv_scale, dtype))
    block_scales.append(scale)

  q_x = jnp.concat(q_blocks, axis=-1)
  scales = layout_util.concat_along_lane(block_scales, lanesize=num_lanes)
  return q_x, scales.astype(jnp.float32)


def _input_pack_kernel(
    in_hbm_ref: hijax.TransformedRef,
    out_hbm_ref: hijax.TransformedRef,
    *,
    in_scratch_ref: hijax.TransformedRef,
    out_scratch_ref: hijax.TransformedRef,
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    cfg: config.InputPackConfig,
) -> None:
  """Double-buffered HBM-to-VMEM relayout from large to compact layout.

  When `batch_size` is not a multiple of `tile_rows`, the final tile reads the
  remaining rows rounded up to `num_sublanes` from the physically sublane-padded
  HBM input, relayouts the full VMEM tile, and writes only the remaining valid
  rows to the untiled output.

  Args:
    in_hbm_ref: 2D input HBM ref `(batch_size, dim_size)`.
    out_hbm_ref: 4D compact output HBM ref.
    in_scratch_ref: Multi-buffered VMEM input scratch ref.
    out_scratch_ref: Multi-buffered VMEM output scratch ref.
    send_sem_ref: DMA semaphores for output writes.
    recv_sem_ref: DMA semaphores for input reads.
    cfg: Static kernel configuration.
  """
  tile_rows = cfg.plan.tile_rows
  num_buffers = cfg.plan.num_buffers
  batch_size = cfg.spec.batch_size

  def num_dma_rows(
      tile_idx: jax.Array | int, total_rows: int, *, clamp_tail: bool
  ) -> jax.Array | int:
    if clamp_tail:
      return jnp.minimum(tile_rows, total_rows - tile_idx * tile_rows)
    return tile_rows

  def copy_in(tile_idx: jax.Array | int, slot: jax.Array | int):
    start_row = tile_idx * tile_rows
    num_rows = num_dma_rows(tile_idx, cfg.in_rows, clamp_tail=cfg.clamp_in_tail)
    num_sublanes = cfg.tpu_info.num_sublanes
    num_rows = pl.cdiv(num_rows, num_sublanes) * num_sublanes
    return pltpu.make_async_copy(
        in_hbm_ref.at[pl.ds(start_row, num_rows)],
        in_scratch_ref.at[slot, pl.ds(0, num_rows)],
        recv_sem_ref.at[slot],
    )

  def copy_out(tile_idx: jax.Array | int, slot: jax.Array | int):
    start_row = tile_idx * tile_rows
    num_rows = num_dma_rows(tile_idx, batch_size, clamp_tail=cfg.clamp_out_tail)
    return pltpu.make_async_copy(
        out_scratch_ref.at[
            slot, pl.ds(0, num_rows), : cfg.spec.out_spec.num_physical_chunks
        ],
        out_hbm_ref.at[pl.ds(start_row, num_rows)],
        send_sem_ref.at[slot],
    )

  # Prologue.
  for slot in range(cfg.num_active_buffers):
    copy_in(slot, slot).start()

  # Body.
  @pl.loop(0, cfg.num_tiles)
  @jax.named_scope("step")
  def step(tile_idx: jax.Array) -> None:
    """Executes one double-buffered pipeline iteration for `tile_idx`."""
    slot = tile_idx % num_buffers

    @pl.when(tile_idx >= num_buffers)
    def _():
      copy_out(tile_idx - num_buffers, slot).wait()

    copy_in(tile_idx, slot).wait()

    val = in_scratch_ref.at[slot][...]
    out_spec = cfg.spec.out_spec
    match cfg.spec.out_quant:
      case None:
        pass
      case tensor_spec.CompactBlockScaledQuantSpec(decontiguize=decontiguize):
        val, scales = block_scaled.quantize_lhs(
            val, matmul_dtype=cfg.spec.out_dtype, decontiguize=decontiguize
        )
        val = jnp.concat([val, pltpu.bitcast(scales, val.dtype)], axis=-1)
      case tensor_spec.SubchannelQuantSpec() as quant:
        val, scales = _quantize_rows(
            val,
            dtype=cfg.spec.out_dtype,
            quant=quant,
            num_lanes=cfg.tpu_info.num_lanes,
        )
        scale_chunks = jnp.split(scales, out_spec.num_scale_chunks, axis=-1)
        for i, scale_chunk in enumerate(scale_chunks):
          scale_u32 = pltpu.bitcast(scale_chunk, jnp.uint32)
          layout_util.store_compact_chunk(
              out_scratch_ref.at[slot],
              0,
              out_spec.num_logical_chunks + i,
              scale_u32,
          )
      case _:
        typing.assert_never(cfg.spec.out_quant)

    layout_util.store_large_to_compact(out_scratch_ref.at[slot], val)
    copy_out(tile_idx, slot).start(priority=1)

    next_tile_idx = tile_idx + num_buffers

    @pl.when(next_tile_idx < cfg.num_tiles)
    def _():
      copy_in(next_tile_idx, slot).start()

  # Epilogue.
  for tile_idx in range(cfg.num_tiles - cfg.num_active_buffers, cfg.num_tiles):
    copy_out(tile_idx, tile_idx % num_buffers).wait()


def _scratch_types(cfg: config.InputPackConfig) -> dict[str, pl.MemoryRef]:
  """Scratch buffers of `_input_pack_kernel`, keyed by its parameter names."""
  return dict(
      in_scratch_ref=pltpu.VMEM(
          (cfg.plan.num_buffers, cfg.plan.tile_rows, cfg.spec.dim_size),
          cfg.spec.in_dtype,
      ),
      out_scratch_ref=pltpu.VMEM(
          (
              cfg.plan.num_buffers,
              cfg.plan.tile_rows,
              cfg.vmem_chunks,
              layout_util.get_packing(cfg.spec.out_dtype),
              cfg.tpu_info.num_lanes,
          ),
          cfg.spec.out_dtype,
      ),
      send_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
      recv_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
  )


@jax.jit(static_argnames=("out_format", "plan"))
def input_pack(
    x: jax.Array,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    *,
    plan: plan_lib.InputPackPlan | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Relayouts input `x` from large 2D layout to 4D compact layout."""
  if x.ndim != 2:
    raise ValueError(f"Expected 2D input (batch_size, dim_size), got {x.shape}")

  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=x.dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  pack_spec = spec_lib.InputPackSpec.create(
      batch_size=x.shape[0],
      dim_size=x.shape[1],
      in_dtype=x.dtype,
      out_format=resolved_format,
  )
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  resolved_plan = plan_lib.ResolvedInputPackPlan.create(
      plan, spec=pack_spec, tpu_info=tpu_info
  )
  cfg = config.InputPackConfig.create(
      spec=pack_spec, plan=resolved_plan, tpu_info=tpu_info
  )

  # TODO: Remove this padding and use `pl.pad_ref` in
  # `_input_pack_kernel` once the minimum JAX version is >= 0.12.1.
  x = jnp.pad(x, ((0, cfg.in_rows - cfg.spec.batch_size), (0, 0)))

  # No layout constraint on `x`: the kernel is equally fast with any sublane
  # tiling, and leaving the choice to XLA avoids a relayout copy for inputs in
  # XLA's default layout and lets producers in the same jit match the kernel.
  out = pl.kernel(
      functools.partial(_input_pack_kernel, cfg=cfg),
      # TODO: Make this configurable based on VMEM limit.
      out_type=pltpu.HBM(
          cfg.spec.out_spec.physical_compact_shape, cfg.spec.out_dtype
      ),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types=_scratch_types(cfg),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=cfg.kernel_name,
      metadata=cfg.kernel_metadata,
  )(x)
  return arg.ActivationWrapper(data=out, scale=None, spec=cfg.spec.out_spec)
