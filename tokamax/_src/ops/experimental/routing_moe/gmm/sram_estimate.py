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
"""Static VMEM and SMEM footprint estimators for the routing GMM kernel."""

import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util


def _cdiv(a: int, b: int) -> int:
  """Returns ceiling integer division of `a` by `b`."""
  return (a + b - 1) // b


def _tile_metadata_smem_bytes(
    *, size_local_groups: int, size_out_m: int, tile_m: int
) -> dict[str, int]:
  """Estimates SMEM bytes for the per-tile metadata tables."""
  max_num_gm = size_local_groups + _cdiv(size_out_m, tile_m)
  return {
      "gm_id_to_group_id": 4 * max_num_gm,
      "gm_id_to_m_offset": 4 * max_num_gm,
      "gm_id_to_num_rows": 4 * max_num_gm,
      "num_gm": 4,
  }


def metadata_smem_bytes(
    *,
    num_global_groups: int,
    size_local_groups: int,
    size_out_m: int,
    tile_m: int,
    live_group_walk: bool,
    size_row_group: int,
) -> dict[str, int]:
  """Estimates SMEM bytes for the metadata helper kernel, keyed by name."""
  allocs = {
      "group_sizes": 4 * num_global_groups,
      "group_offset": 4,
  }
  if live_group_walk:
    allocs["row_group"] = 4 * size_row_group
  allocs.update(
      _tile_metadata_smem_bytes(
          size_local_groups=size_local_groups,
          size_out_m=size_out_m,
          tile_m=tile_m,
      )
  )
  return allocs


def kernel_smem_bytes(
    *,
    size_local_groups: int,
    size_out_m: int,
    tile_m: int,
    smem_indices: bool,
    num_sent_slots: int,
    gather_num_indices: int | None = None,
    scatter_num_indices: int | None = None,
    is_remote_scatter: bool = False,
    size_ep: int = 1,
    num_idx_buffers: int = 0,
    idx_buffer_size: int = 0,
) -> dict[str, int]:
  """Estimates SMEM bytes for the main routing GMM kernel, keyed by name.

  Args:
    size_local_groups: Number of groups assigned to this shard.
    size_out_m: Total routed output rows.
    tile_m: Row tile size.
    smem_indices: Whether routing indices are passed as SMEM kernel inputs.
    num_sent_slots: Number of SMEM histogram slots for remote scatter counts.
    gather_num_indices: Gather index count, or None when gather is disabled.
    scatter_num_indices: Scatter index count, or None when scatter is disabled.
    is_remote_scatter: Whether scatter routes rows across devices.
    size_ep: Expert-parallel group size used to size `sent_counts`.
    num_idx_buffers: Number of streamed index buffers when `smem_indices` is
      False.
    idx_buffer_size: Words per streamed index buffer when `smem_indices` is
      False.

  Returns:
    SMEM bytes of each main-kernel allocation, keyed by name.
  """
  allocs = _tile_metadata_smem_bytes(
      size_local_groups=size_local_groups,
      size_out_m=size_out_m,
      tile_m=tile_m,
  )
  # smem_indices covers indices passed as SMEM kernel inputs.
  for name, num_indices in (
      ("gather_idx", gather_num_indices),
      ("scatter_idx", scatter_num_indices),
  ):
    if num_indices is not None:
      if smem_indices:
        allocs[name] = 4 * num_indices
      else:
        allocs[f"{name}_buffers"] = 4 * num_idx_buffers * idx_buffer_size

  if is_remote_scatter:
    allocs["sent_counts"] = 4 * num_sent_slots * size_ep
  return allocs


def check_smem(
    allocations: dict[str, int],
    *,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    kernel_name: str = "Routing gmm",
) -> None:
  """Raises `ValueError` if SMEM `allocations` exceed `tpu_info`'s budget."""
  total = sum(allocations.values())
  budget = tpu_info.smem_budget_bytes
  if total <= budget:
    return
  hint = "Reduce the tokens"
  if "row_group" in allocations:
    hint += ", or set live_group_walk=False if row_group is large"
  elif "gather_idx" in allocations or "scatter_idx" in allocations:
    hint += ", or set smem_indices=False if routing indices are large"
  raise ValueError(
      f"{kernel_name} SMEM allocations {allocations} total {total} bytes, over"
      f" the budget of {budget} bytes. {hint}."
  )


def prefetched_x_vmem_limit_bytes(
    *,
    x_row_size: int,
    x_num_physical_chunks: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns the scoped VMEM limit after reserving space for prefetched `x`."""
  sublanes = tpu_info.num_sublanes
  padded_m = _cdiv(x_row_size, sublanes) * sublanes
  x_bytes = padded_m * x_num_physical_chunks * tpu_info.sublane_bytes
  # Leave headroom outside scoped VMEM so XLA can stage `x` in VMEM.
  return (tpu_info.vmem_budget_bytes - 2 * x_bytes) & ~4095


def x_vmem_bytes(
    *,
    tile_m: int,
    x_num_physical_chunks: int,
    num_xo_buffers: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Estimates VMEM bytes for buffered compact input activation tiles."""
  # Chunk size equals the bytes of a single sublane.
  x_chunks = layout_util.to_bank_conflict_aware_stride(
      x_num_physical_chunks,
      bank_size=tpu_info.num_vmem_banks,
      num_steps=tpu_info.num_sublanes,
  )
  return num_xo_buffers * tile_m * x_chunks * tpu_info.sublane_bytes


def out_vmem_bytes(
    *,
    tile_m: int,
    tile_n: int,
    out_dtype: jnp.dtype,
    has_out_quant: bool,
    num_xo_buffers: int,
    num_stash_buffers: int | None,
    stash_dtype: jnp.dtype | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Estimates VMEM bytes for output tiles and optional quantization stash.

  Args:
    tile_m: Row tile size.
    tile_n: Output column tile size.
    out_dtype: Output element dtype.
    has_out_quant: Whether output quantization is enabled.
    num_xo_buffers: Number of activation/output VMEM buffers.
    num_stash_buffers: Stash buffer count when `has_out_quant` is True, or None
      otherwise.
    stash_dtype: Stash VMEM dtype when `has_out_quant` is True, or None
      otherwise.
    tpu_info: Target TPU hardware properties.

  Returns:
    Estimated output VMEM bytes.
  """
  chunk_bytes = tpu_info.sublane_bytes
  out_chunk_cols = layout_util.get_packing(out_dtype) * tpu_info.num_lanes
  out_logical_chunks = _cdiv(tile_n, out_chunk_cols)
  out_physical_chunks = out_logical_chunks + (1 if has_out_quant else 0)
  out_chunks = layout_util.to_bank_conflict_aware_stride(
      out_physical_chunks,
      bank_size=tpu_info.num_vmem_banks,
      num_steps=tpu_info.num_sublanes,
  )
  out_vmem = num_xo_buffers * tile_m * out_chunks * chunk_bytes
  if has_out_quant:
    assert num_stash_buffers is not None and stash_dtype is not None
    out_bits = jax.dtypes.itemsize_bits(out_dtype)
    stash_bits = jax.dtypes.itemsize_bits(stash_dtype)
    stash_ratio = max(stash_bits // out_bits, 1)
    stash_cols = out_logical_chunks * out_chunk_cols
    out_vmem += num_stash_buffers * tile_m * stash_cols * stash_bits // 8
    out_vmem += num_stash_buffers * (1 + stash_ratio) * tile_m * chunk_bytes
  return out_vmem


def matmul_vmem_bytes(
    *,
    w_dtype: jnp.dtype,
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
    w_quant_block_size: int | None = None,
    w_scale_dtype: jnp.dtype | None = None,
    w_is_block_scaled: bool = False,
    w_has_global_scale: bool = False,
    w_has_bias: bool = False,
) -> int:
  """Estimates VMEM bytes for one matmul's weights, accumulators, and spills.

  Args:
    w_dtype: Weight storage dtype.
    x_dtype: Input activation storage dtype.
    lhs_dtype: Execution dtype fed to the MXU LHS.
    acc_dtype: Accumulator dtype.
    tile_m: Row tile size.
    k_tile: Contracting tile size.
    n_tile: Output column tile size per weight reference.
    num_w_buffers: Number of buffered weight slots.
    num_w_refs: Number of weight tensors (`2` for fused gate/up, else `1`).
    tpu_info: Target TPU hardware properties.
    x_quant_block_size: Pre-quantized subchannel input block size along K, or
      None when `x` is not pre-quantized with subchannel scales.
    w_quant_block_size: Subchannel weight block size along K, or None if not
      subchannel-quantized.
    w_scale_dtype: Subchannel weight scale dtype when `w_quant_block_size` is
      set, or None otherwise.
    w_is_block_scaled: Whether weights use strided block-scaled quantization.
    w_has_global_scale: Whether subchannel weights carry a per-channel fp32
      global scale.
    w_has_bias: Whether weights carry a per-channel fp32 bias.

  Returns:
    Estimated VMEM bytes for the matmul.
  """
  if w_is_block_scaled and w_quant_block_size is not None:
    raise ValueError(
        "w_is_block_scaled and w_quant_block_size cannot both be set."
    )
  w_bits = jax.dtypes.itemsize_bits(w_dtype)
  w_vmem = num_w_refs * num_w_buffers * k_tile * n_tile * w_bits // 8
  scale_vmem = 0
  bytes_per_fp32 = 4
  if w_quant_block_size is not None:
    assert w_scale_dtype is not None
    num_blocks = _cdiv(k_tile, w_quant_block_size)
    scale_bytes = jnp.dtype(w_scale_dtype).itemsize
    scale_vmem = num_w_refs * num_w_buffers * num_blocks * n_tile * scale_bytes
    if w_has_global_scale:
      scale_vmem += num_w_refs * num_w_buffers * n_tile * bytes_per_fp32
  elif w_is_block_scaled:
    scale_vmem = (
        num_w_refs
        * num_w_buffers
        * block_scaled.kernel_scale_rows(k_tile, dtype=lhs_dtype)
        * n_tile
    )
  bias_vmem = 0
  if w_has_bias:
    bias_vmem = num_w_refs * num_w_buffers * n_tile * bytes_per_fp32

  # Every matmul path tiles N in `mxu_column_size` strips, so at most one
  # dequantized weight strip and one accumulator strip stay live at a time.
  acc_cols = min(num_w_refs * n_tile, tpu_info.mxu_column_size)
  acc_bits = jax.dtypes.itemsize_bits(acc_dtype)
  acc_vmem = tile_m * acc_cols * acc_bits // 8

  # `x` stays live in large-layout VREGs across N strips, and pre-quantized
  # inputs also keep lane-broadcast scales in `acc_dtype`.
  x_bits = jax.dtypes.itemsize_bits(x_dtype)
  lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
  vreg_spill_vmem = tile_m * k_tile * max(x_bits, lhs_bits) // 8
  if x_quant_block_size is not None:
    num_x_blocks = _cdiv(k_tile, x_quant_block_size)
    vreg_spill_vmem += (
        num_x_blocks * tile_m * tpu_info.num_lanes * acc_bits // 8
    )
  if lhs_dtype != x_dtype and w_is_block_scaled:
    vreg_spill_vmem += block_scaled.activation_scale_vmem_bytes(
        tile_m, k_tile, lhs_dtype
    )
  return w_vmem + scale_vmem + bias_vmem + acc_vmem + vreg_spill_vmem


def fused_out_acc_vmem_bytes(
    *,
    tile_m: int,
    tile_k2: int,
    w2_in_size: int,
    tile_n: int,
    acc_dtype: jnp.dtype,
) -> int:
  """Estimates VMEM bytes for the cross-`k2` output accumulator when sliced."""
  if tile_k2 >= w2_in_size:
    return 0
  # Output accumulator kept across k2 slices (PipelineAllocs.out_acc). The
  # fused intermediate activation stays in VREGs and is counted by w2's LHS
  # spill term in `matmul_vmem_bytes`.
  acc_bits = jax.dtypes.itemsize_bits(acc_dtype)
  return tile_m * tile_n * acc_bits // 8
