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
"""Main kernel module for orchestrating DMA and computation pipeline."""

from collections.abc import Sequence
import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import quant_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import compute
from tokamax._src.ops.experimental.routing_moe.gmm import config
from tokamax._src.ops.experimental.routing_moe.gmm import metadata
from tokamax._src.ops.experimental.routing_moe.gmm.memory import data_ref
from tokamax._src.ops.experimental.routing_moe.gmm.memory import reg_io
from tokamax._src.ops.experimental.routing_moe.gmm.memory import sram_io


def _matmul(
    act: jax.Array,
    w_ref: data_ref.WeightRef[hijax.TransformedRef],
    *,
    w_spec: tensor_spec.WeightSpec,
    compute_cfg: config.ComputeConfig,
    act_scale: list[jax.Array] | None = None,
    apply_bias: bool = True,
) -> jax.Array:
  """Loads one weight tile and applies `compute.matmul` to `act`."""
  weight = reg_io.load_weight(w_ref)
  weight_scale = weight_bias = None
  if w_spec.has_scale:
    weight_scale = reg_io.load_weight_scale(w_ref, compute_cfg.matmul_mode)
  if apply_bias and w_spec.has_bias:
    weight_bias = reg_io.load_weight_bias(w_ref)
  weight_global_scale = None
  if w_spec.has_global_scale:
    weight_global_scale = reg_io.load_weight_global_scale(w_ref)
  return compute.matmul(
      compute_cfg,
      act,
      weight,
      weight_scale,
      weight_bias,
      act_scale,
      w_global_scale=weight_global_scale,
  )


def _quantize_and_store_out_even(
    vmem_ref: hijax.TransformedRef,
    cols: Sequence[jax.Array],
    inv_even: jax.Array,
    *,
    out_dtype: jnp.dtype,
    num_chunks: int,
    packing: int,
) -> None:
  """Quantizes and stores an even number of `sublanes`-row blocks."""
  # Even pairs of sublane groups pack two adjacent columns into bf16 and cast
  # directly to 1-byte words: word k holds [c0[2k], c1[2k], c0[2k+1], c1[2k+1]].
  # Repacking low/high u16 halves recovers compact words for rows 2k and 2k+1.
  inv_even_bf16 = pltpu.bitcast(inv_even, jnp.bfloat16)
  for chunk in range(num_chunks):
    c0, c1, c2, c3 = cols[chunk * packing : (chunk + 1) * packing]
    lo = pltpu.bitcast(
        pltpu.pack_elementwise([c0, c1], packed_dtype=jnp.bfloat16),
        jnp.bfloat16,
    )
    hi = pltpu.bitcast(
        pltpu.pack_elementwise([c2, c3], packed_dtype=jnp.bfloat16),
        jnp.bfloat16,
    )
    reg_io.store_quant_out_even_chunk(
        vmem_ref,
        chunk,
        quant_util.quantize(lo, inv_even_bf16, out_dtype),
        quant_util.quantize(hi, inv_even_bf16, out_dtype),
    )


def _quantize_and_store_out_tail(
    vmem_ref: hijax.TransformedRef,
    cols: Sequence[jax.Array],
    inv_tail: jax.Array,
    *,
    first_row: int,
    out_dtype: jnp.dtype,
    num_chunks: int,
    packing: int,
    sublanes: int,
    lanes: int,
) -> None:
  """Quantizes and stores a single trailing `sublanes`-row block."""

  # A single sublane block cannot be bitcast to uint32 as row pairs; interleave
  # its packed bf16 pairs in a small scoped VMEM buffer instead.
  @functools.partial(
      pl.run_scoped,
      chunk_buf=pltpu.VMEM((2 * sublanes, lanes), jnp.uint32),
      inv_buf=pltpu.VMEM((2 * sublanes, lanes), jnp.uint32),
  )
  def _run(
      chunk_buf: hijax.TransformedRef, inv_buf: hijax.TransformedRef
  ) -> None:
    inv_tail_bf16 = reg_io.interleave_u32_as_bf16(inv_buf, inv_tail, inv_tail)
    for chunk in range(num_chunks):
      c0, c1, c2, c3 = cols[chunk * packing : (chunk + 1) * packing]
      chunk_bf16 = reg_io.interleave_u32_as_bf16(
          chunk_buf,
          pltpu.pack_elementwise([c0, c1], packed_dtype=jnp.bfloat16),
          pltpu.pack_elementwise([c2, c3], packed_dtype=jnp.bfloat16),
      )
      q_chunk = quant_util.quantize(chunk_bf16, inv_tail_bf16, out_dtype)
      reg_io.store_quant_out_chunk(vmem_ref, first_row, chunk, q_chunk)


def _quantize_and_store_out(
    vmem_ref: hijax.TransformedRef,
    value: jax.Array,
    *,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Quantizes `value` with per-lane scales directly into compact `vmem_ref`."""
  out_spec = cfg.out.spec
  quant = out_spec.quant
  assert isinstance(quant, tensor_spec.LaneStridedQuantSpec)
  out_dtype = out_spec.dtype
  num_chunks = out_spec.num_logical_chunks // cfg.num_n
  sublanes = cfg.tpu_info.num_sublanes
  rows, num_cols = value.shape
  packing, lanes = map(int, vmem_ref.shape[2:])
  assert packing == 4 and num_cols % lanes == 0

  vmem_ref = pltpu.annotate(vmem_ref, no_hazard_no_deps=True)
  value_f32 = value.astype(jnp.float32)
  scale, inv_scale = quant_util.compute_scale(value_f32, out_dtype, quant)
  reg_io.store_quant_out_scale(vmem_ref, scale, num_chunks=num_chunks)
  inv_packed = pltpu.pack_elementwise(
      [inv_scale, inv_scale], packed_dtype=jnp.bfloat16
  )
  cols = jnp.split(value_f32, num_cols // lanes, axis=-1)
  pad_blocks = num_chunks * packing - len(cols)
  if pad_blocks:
    cols.extend([jnp.zeros_like(cols[0])] * pad_blocks)

  even_rows = rows - rows % (2 * sublanes)
  if even_rows:
    has_tail = even_rows < rows
    _quantize_and_store_out_even(
        vmem_ref.at[:even_rows] if has_tail else vmem_ref,
        [col[:even_rows] for col in cols] if has_tail else cols,
        inv_packed[:even_rows] if has_tail else inv_packed,
        out_dtype=out_dtype,
        num_chunks=num_chunks,
        packing=packing,
    )

  if even_rows < rows:
    assert rows - even_rows == sublanes
    _quantize_and_store_out_tail(
        vmem_ref,
        [col[even_rows:] for col in cols],
        inv_packed[even_rows:],
        first_row=even_rows,
        out_dtype=out_dtype,
        num_chunks=num_chunks,
        packing=packing,
        sublanes=sublanes,
        lanes=lanes,
    )


def _shift_gm(
    grid_indices: sram_io.GridIndices, gm_offset: int
) -> sram_io.GridIndices:
  """Returns `grid_indices` shifted along `gm_id` by `gm_offset`."""
  n_id, gm_id, k2_id, k1_id = grid_indices
  return (n_id, gm_id + gm_offset, k2_id, k1_id)


def _core_kernel(
    in_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_ref: hijax.TransformedRef,
    final_allocs: sram_io.PipelineAllocs,
    in_hbm_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_hbm_ref: hijax.TransformedRef,
    grid_indices: sram_io.GridIndices,
    *,
    bucket_m: int,
    is_first_k2_step: bool,
    is_last_k2_step: bool,
    copy_out: bool,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Runs one static-bucket step, overlapping manual DMAs with MXU compute.

  All operations in this function are intentionally devoid of dynamic control
  branches to maximize instruction-level parallelism with MXU compute. When
  dynamic branching is needed, the decision is offloaded to the caller and
  passed into this function as a static value.

  Args:
    in_ref: Current VMEM slot references for the pipelined inputs.
    out_ref: Current VMEM slot reference for the output activation.
    final_allocs: Allocated pipeline BufferedRefs and staging buffers.
    in_hbm_ref: HBM references for kernel inputs.
    out_hbm_ref: HBM reference for the output activation.
    grid_indices: Grid coordinates `(n_id, gm_id, k2_id, k1_id)` of the step.
    bucket_m: Static number of rows to compute.
    is_first_k2_step: Whether this is the first accumulation slice of the tile.
    is_last_k2_step: Whether this is the last accumulation slice of the tile.
    copy_out: Whether to issue the previous tile's copy-out DMA.
    cfg: Static configuration for the routing GMM kernel.
  """
  num_xo_buffers = cfg.plan.num_xo_buffers
  x_bref, out_bref = final_allocs.x_bref, final_allocs.out
  out_acc_ref = final_allocs.out_acc

  # Step 1: Wait DMA for the current step slot.
  if is_first_k2_step:
    x_bref.branchless_wait_in(in_hbm_ref.x, grid_indices)
  if is_last_k2_step:
    # The out slot is only written on the last slice, so wait for its
    # previous copy-out as late as possible to give the DMA more slack.
    out_bref.branchless_wait_out(
        out_hbm_ref, _shift_gm(grid_indices, -num_xo_buffers)
    )

  # Step 2: Start input DMA for the next prefetch slot.
  # NOTE: While we typically issue DMA for the other slots before waiting for
  # current slot, that will prevent DMA instructions to be pipelined with
  # compute. Therefore, DMA is issued after the waiting.
  if is_first_k2_step:
    x_bref.branchless_copy_in(
        in_hbm_ref.x, _shift_gm(grid_indices, num_xo_buffers - 1)
    )

  # Step 3: Read input from VMEM.
  act, act_scale = reg_io.load_x(in_ref.x.at[:bucket_m], cfg=cfg)

  # Step 4: Perform computation.
  act = _matmul(
      act,
      in_ref.w,
      w_spec=cfg.spec.w,
      compute_cfg=cfg.compute,
      act_scale=act_scale,
  )
  act = compute.apply_act_fn(act, cfg.spec.fuse_act)

  if cfg.spec.w2 is not None:
    assert in_ref.w2 is not None and cfg.compute2 is not None
    act = act.astype(cfg.inter_dtype)
    # The bias is added once, on the last k2 slice.
    act = _matmul(
        act,
        in_ref.w2,
        w_spec=cfg.spec.w2,
        compute_cfg=cfg.compute2,
        apply_bias=is_last_k2_step,
    )

  # Start output DMA for previous step slot after the loads because a remote
  # DMA is a global memory barrier, so issuing it earlier would hold every
  # load and the matmul behind it instead of sharing bundles with the matmul.
  if copy_out:
    out_bref.branchless_copy_out(out_hbm_ref, _shift_gm(grid_indices, -1))

  # Later slices accumulate onto the partial sum of earlier slices.
  if not is_first_k2_step:
    assert out_acc_ref is not None
    act += reg_io.load_out_acc(out_acc_ref, bucket_m)

  # Step 5: Write output into VMEM, or save the partial sum across slices.
  if is_last_k2_step:
    if cfg.out.spec.quant is not None:
      _quantize_and_store_out(out_ref.at[:bucket_m], act, cfg=cfg)
    else:
      reg_io.store_out(out_ref.at[:bucket_m], act)
  else:
    assert out_acc_ref is not None
    reg_io.store_out_acc(out_acc_ref, act)


def _inner_pipeline(
    step: pltpu.PipelineStep,
    in_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_ref: hijax.TransformedRef,
    *,
    final_allocs: sram_io.PipelineAllocs,
    in_hbm_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_hbm_ref: hijax.TransformedRef,
    metadata_ref: metadata.MetadataRef[hijax.TransformedRef],
    cfg: config.RoutingGmmConfig,
) -> None:
  """Dispatches one pipeline step into `_core_kernel`."""
  n_id, gm_id, k2_id, k1_id = step.index
  grid_indices = (n_id, gm_id, k2_id, k1_id)

  def bucket_fn(bucket_m: int) -> None:
    def _call_kernel(
        *,
        is_first_k2_step: bool = False,
        is_last_k2_step: bool = False,
        copy_out: bool = False,
    ) -> None:
      _core_kernel(
          in_ref,
          out_ref,
          final_allocs,
          in_hbm_ref,
          out_hbm_ref,
          grid_indices,
          bucket_m=bucket_m,
          is_first_k2_step=is_first_k2_step,
          is_last_k2_step=is_last_k2_step,
          copy_out=copy_out,
          cfg=cfg,
      )

    # Keep copy_out on slice 0 for small-m tiles to avoid delaying decode.
    delay_copy_out = cfg.plan.tile_m >= 64

    @jax.named_scope(f"bm{bucket_m}_first_last")
    def bucket_fn_first_last():
      _call_kernel(is_first_k2_step=True, is_last_k2_step=True, copy_out=True)

    @jax.named_scope(f"bm{bucket_m}_first")
    def bucket_fn_first():
      _call_kernel(is_first_k2_step=True, copy_out=not delay_copy_out)

    @jax.named_scope(f"bm{bucket_m}_second")
    def bucket_fn_second():
      _call_kernel(copy_out=True)

    @jax.named_scope(f"bm{bucket_m}_mid")
    def bucket_fn_mid():
      _call_kernel()

    @jax.named_scope(f"bm{bucket_m}_last")
    def bucket_fn_last():
      _call_kernel(
          is_last_k2_step=True,
          copy_out=delay_copy_out and cfg.num_k2 == 2,
      )

    # Only compile the variants that can run for the given num_k2.
    is_first_k2 = k2_id == 0
    is_last_k2 = k2_id == cfg.num_k2 - 1
    match cfg.num_k2:
      case 1:
        bucket_fn_first_last()
      case 2:
        lax.cond(is_first_k2, bucket_fn_first, bucket_fn_last)
      case 3 if delay_copy_out:
        k2_idx = jnp.where(is_first_k2, 0, jnp.where(is_last_k2, 2, 1))
        lax.switch(k2_idx, [bucket_fn_first, bucket_fn_second, bucket_fn_last])
      case _ if delay_copy_out:
        k2_idx = jnp.where(
            is_first_k2,
            0,
            jnp.where(k2_id == 1, 1, jnp.where(is_last_k2, 3, 2)),
        )
        lax.switch(
            k2_idx,
            [bucket_fn_first, bucket_fn_second, bucket_fn_mid, bucket_fn_last],
        )
      case _:
        k2_idx = jnp.where(is_first_k2, 0, jnp.where(is_last_k2, 2, 1))
        lax.switch(k2_idx, [bucket_fn_first, bucket_fn_mid, bucket_fn_last])

  # Select which bucket to choose based on number of active rows of given tile.
  num_rows = metadata_ref.gm_id_to_num_rows[gm_id]
  bucket_base = cfg.plan.bucket_base
  num_buckets = (num_rows + bucket_base - 1) // bucket_base
  bucket_idx = num_buckets - 1

  lax.switch(
      bucket_idx,
      [
          functools.partial(bucket_fn, bucket_m)
          for bucket_m in cfg.plan.bucket_rows
      ],
  )


def _prologue(
    final_allocs: sram_io.PipelineAllocs,
    in_hbm_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    *,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Prefetches gather indices and initial input activation tiles."""
  gather_idx = final_allocs.gather_bref
  if gather_idx is not None:
    assert in_hbm_ref.gather_idx is not None
    # Prefetch num_xo_buffers - 1 worth of indices into gather SMEM.
    offset = gather_idx.fetch_offset
    for gm_id in range(cfg.plan.num_xo_buffers - 1):
      gather_idx.copy_in(in_hbm_ref.gather_idx, (0, gm_id - offset, 0, 0))
    # NOTE: Even if number of gather idx buffers is smaller than
    # num_xo_buffers - 1, it does not cause any race condition as semaphores
    # merely count the size of the total data transfer without concerning
    # each individual DMA instruction.
    for gm_id in range(cfg.plan.num_xo_buffers - 1):
      gather_idx.wait_in(in_hbm_ref.gather_idx, (0, gm_id - offset, 0, 0))

  final_allocs.x_bref.prologue()
  final_allocs.out.prologue()

  # Prefetch first num_xo_buffers - 1 input tiles.
  for gm_id in range(cfg.plan.num_xo_buffers - 1):
    final_allocs.x_bref.branchless_copy_in(in_hbm_ref.x, (0, gm_id, 0, 0))


def _epilogue(
    final_allocs: sram_io.PipelineAllocs,
    in_hbm_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_hbm_ref: hijax.TransformedRef,
    *,
    num_gm: jax.Array,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Issues the final output DMA and drains all output buffers."""
  scatter_idx = final_allocs.scatter_bref
  last_n = cfg.num_n - 1
  if scatter_idx is not None:
    assert in_hbm_ref.scatter_idx is not None
    scatter_idx.wait_in(in_hbm_ref.scatter_idx, (last_n, num_gm, 0, 0))

  # Issue DMA for final compute tile and drain all output buffers.
  # Output written into VMEM at step i is copied out at step i + 1, so the
  # final compute step's output DMA is issued here.
  final_allocs.out.branchless_copy_out(
      out_hbm_ref, (last_n, num_gm - 1, 0, 0)
  )
  for buf_idx in range(cfg.plan.num_xo_buffers):
    final_allocs.out.branchless_wait_out(
        out_hbm_ref, (last_n, num_gm - cfg.plan.num_xo_buffers + buf_idx, 0, 0)
    )

  final_allocs.x_bref.epilogue(in_hbm_ref.x)
  final_allocs.out.epilogue(out_hbm_ref)


def outer_pipeline(
    metadata_ref: metadata.MetadataRef[hijax.TransformedRef],
    in_hbm_ref: sram_io.PipelineInputs[hijax.TransformedRef],
    out_hbm_ref: hijax.TransformedRef,
    *,
    cfg: config.RoutingGmmConfig,
) -> None:
  """Allocates scoped buffers and schedules the routing GMM pipeline.

  Args:
    metadata_ref: Pre-computed SMEM references for tile scheduling.
    in_hbm_ref: HBM references for kernel inputs (or SMEM for unstreamed
      indices).
    out_hbm_ref: HBM reference for the kernel output.
    cfg: Static configuration for the routing GMM kernel.
  """
  num_gm = metadata_ref.num_gm[0]

  allocs = sram_io.PipelineAllocs.create(in_hbm_ref, metadata_ref, cfg)
  in_hbm_ref = in_hbm_ref.transform_for_pipeline(cfg)

  @functools.partial(pl.run_scoped, final_allocs=allocs)
  def _run(final_allocs: sram_io.PipelineAllocs) -> None:
    final_allocs = final_allocs.bind_idx_refs(in_hbm_ref)

    _prologue(final_allocs, in_hbm_ref, cfg=cfg)

    # Body:
    # Unbuffered SMEM index refs stay None in `allocs.in_specs` (after
    # `bind_idx_refs` above), so omit them here to match the PyTree structure.
    pipeline_in_ref = (
        dataclasses.replace(in_hbm_ref, gather_idx=None, scatter_idx=None)
        if cfg.plan.smem_indices
        else in_hbm_ref
    )
    pltpu.emit_pipeline(
        functools.partial(
            _inner_pipeline,
            cfg=cfg,
            metadata_ref=metadata_ref,
            final_allocs=final_allocs,
            in_hbm_ref=in_hbm_ref,
            out_hbm_ref=out_hbm_ref,
        ),
        in_specs=(allocs.in_specs,),
        out_specs=allocs.out_spec,
        grid=(cfg.num_n, num_gm, cfg.num_k2, cfg.num_k),
        _explicit_indices=True,
    )(pipeline_in_ref, out_hbm_ref, allocations=final_allocs.all_tree)

    _epilogue(final_allocs, in_hbm_ref, out_hbm_ref, num_gm=num_gm, cfg=cfg)
