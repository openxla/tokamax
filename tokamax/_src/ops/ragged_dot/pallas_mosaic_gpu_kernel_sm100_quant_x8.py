# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""Ragged dot Pallas-Mosaic-GPU Quantized Kernel (Blackwell)."""

import dataclasses
import functools
from typing import Any
from absl import logging
import jax
from jax import lax
from jax.experimental import pallas as pl
import jax.experimental.mosaic.gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp
from jaxtyping import Array, Float, Integer  # pylint: disable=g-multiple-import,g-importing-member
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith
from jaxlib.mlir.dialects import gpu
from jaxlib.mlir.dialects import memref as memref_dialect
import qwix
from tokamax._src import jaxtyping
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src.ops.ragged_dot import base
from tokamax._src.ops.ragged_dot import pallas_mosaic_gpu_common as common


# Warp in main WarpGroup
_MMA_WARP = 0
_W_TMA_WARP = 1
_X_TMA_WARP = 2
_SCALE_TMA_WARP = 3
_TMEM = plgpu.Layout.TCGEN05_TMEM_NATIVE
_TCGEN05 = plgpu.Layout.TCGEN05
_TCGEN05_TRANSPOSED = plgpu.Layout.TCGEN05_TRANSPOSED
_TCGEN05_COL = _TCGEN05.reduce(0)
_TCGEN05_ROW = _TCGEN05.reduce(1)


@dataclasses.dataclass(frozen=True)
class KernelConfig:
  """Config to set register count and number of warpgroups."""

  deq_wg: int
  total_wg: int
  main_wg_regs: int
  deq_wg_regs: int
  store_wg_regs: int
  store_wg: int = 1

  def __post_init__(self):
    """Validate register count and number of warpgroups."""
    if self.deq_wg + 1 + self.store_wg != self.total_wg:
      raise ValueError(
          f"total_wg ({self.total_wg}) must equal deq_wg ({self.deq_wg}) + 1 +"
          f" store_wg ({self.store_wg})."
      )
    avg_regs = 65536 // (self.total_wg * 128)
    default_regs = (avg_regs // 8) * 8
    max_available = self.total_wg * 128 * default_regs

    total_used = 128 * (
        self.main_wg_regs
        + self.deq_wg * self.deq_wg_regs
        + self.store_wg * self.store_wg_regs
    )
    if total_used > max_available:
      raise ValueError(
          f"Total register count used ({total_used}) exceeds maximum available"
          f" registers ({max_available}) for {self.total_wg} warpgroups"
          f" (default {default_regs} regs/thread)."
      )

  def set_max_registers(self, reg_count: int):
    """Wraps plgpu.set_max_registers to automatically determine the action."""
    avg_regs = 65536 // (self.total_wg * 128)
    default_regs = (avg_regs // 8) * 8
    if reg_count >= default_regs:
      plgpu.set_max_registers(reg_count, action="increase")
    elif reg_count < default_regs:
      plgpu.set_max_registers(reg_count, action="decrease")


PREFILL_CONFIG = KernelConfig(
    deq_wg=1,
    total_wg=3,
    main_wg_regs=96,
    deq_wg_regs=200,
    store_wg_regs=208,
)

DECODE_CONFIG = KernelConfig(
    deq_wg=2,
    total_wg=4,
    main_wg_regs=104,
    deq_wg_regs=128,
    store_wg_regs=152,
)

# `DECODE_CONFIG` for `cluster_block_m >= 64`. A store warpgroup thread holds
# 2 * `cluster_block_m` float32 accumulator values, which spill at
# `cluster_block_m = 64` with 160 registers; the TMA/MMA warpgroup spills with
# 80.
DECODE_WIDE_ACC_CONFIG = KernelConfig(
    deq_wg=2,
    total_wg=4,
    main_wg_regs=88,
    deq_wg_regs=128,
    store_wg_regs=168,
)

# Splits the epilogue across two store warpgroups (`store_m = cluster_block_m
# // 2`), halving live float32 accumulators per store thread so 144 regs/thread
# fits wide tiles (`cluster_block_m` up to 128) without spilling while keeping
# 1 dequant warpgroup (160 regs) and a lean TMA/MMA warpgroup (64 regs) within
# the 4-warpgroup 65536-register CTA budget.
TWO_STORE_CONFIG = KernelConfig(
    deq_wg=1,
    store_wg=2,
    total_wg=4,
    main_wg_regs=64,
    deq_wg_regs=160,
    store_wg_regs=144,
)


def _select_kernel_config(
    m: int,
    cluster_block_m: int,
    dequant_warpgroups: int | None,
    store_warpgroups: int | None = None,
) -> KernelConfig:
  """Returns the warpgroup layout and register budgets for a launch.

  Args:
    m: Rows of `lhs`, padding included.
    cluster_block_m: Rows of a (cluster) tile.
    dequant_warpgroups: `Config.dequant_warpgroups`.
    store_warpgroups: `Config.store_warpgroups`.
  """
  if store_warpgroups == 2:
    if dequant_warpgroups == 2:
      raise NotImplementedError(
          "store_warpgroups=2 is only supported with 1 dequant warpgroup."
      )
    if dequant_warpgroups not in (None, 1):
      raise ValueError(f"Unsupported {dequant_warpgroups=}.")
    return TWO_STORE_CONFIG
  if store_warpgroups not in (None, 1):
    raise ValueError(f"Unsupported {store_warpgroups=}.")
  if dequant_warpgroups is None:
    # `m` counts padding rows, so a padded decode buffer can reach 8192 rows.
    dequant_warpgroups = 1 if m >= 8192 else 2
  if dequant_warpgroups == 1:
    return PREFILL_CONFIG
  if dequant_warpgroups == 2:
    return DECODE_WIDE_ACC_CONFIG if cluster_block_m >= 64 else DECODE_CONFIG
  raise ValueError(f"Unsupported {dequant_warpgroups=}.")


def _scale_smem_rows(cluster_block_m: int, dtype: jax.typing.DTypeLike) -> int:
  """Rows of one activation scale stage in SMEM, padded to 128-byte alignment."""
  align = 128 // jnp.dtype(dtype).itemsize
  return -(-max(cluster_block_m, 64) // align) * align


def _compute_stages(
    block_m: int,
    block_n: int,
    cluster_size: int,
    block_k: int,
    x_dtype: jax.typing.DTypeLike,
    w_dtype: jax.typing.DTypeLike,
    ws_dtype: jax.typing.DTypeLike,
    xs_dtype: jax.typing.DTypeLike,
    xsum_dtype: jax.typing.DTypeLike | None,
    acc_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
    deq_wg: int,
) -> tuple[int, int, int, int, int]:
  """Compute `(w, x, scale, deq, acc)` pipeline stage counts."""
  # 4096 bytes is reserved for barriers.
  smem_capacity = common.get_smem_capacity() - 4096
  tmem_max_cols = 512
  tmem_bank_bits = 32
  tmem_bank_x_elems = tmem_bank_bits // mgpu_lib.num_bits(x_dtype)
  tmem_bank_acc_elems = tmem_bank_bits // mgpu_lib.num_bits(acc_dtype)
  w_bf16_tmem_cols = block_k // tmem_bank_x_elems
  acc_tmem_cols = block_m * cluster_size // tmem_bank_acc_elems
  # Reserve two accumulator stages before extra dequant stages at block_k >= 512
  # so wide M tiles overlap MMA with TMEM load and rescale.
  min_deq_stages = max(2, deq_wg)
  if (
      block_k >= 512
      and 2 * acc_tmem_cols + min_deq_stages * w_bf16_tmem_cols <= tmem_max_cols
  ):
    acc_stages = 2
  else:
    acc_stages = 1
  deq_stages = (tmem_max_cols - acc_stages * acc_tmem_cols) // w_bf16_tmem_cols
  deq_stages = (deq_stages // deq_wg) * deq_wg
  acc_stages += (
      tmem_max_cols - acc_stages * acc_tmem_cols - deq_stages * w_bf16_tmem_cols
  ) // acc_tmem_cols
  # acc_stages is at most 4 to avoid too much barriers in the kernel.
  acc_stages = min(acc_stages, 4)

  out_smem_bytes = (
      block_m * cluster_size * block_n * jnp.dtype(out_dtype).itemsize
  )
  smem_capacity -= out_smem_bytes
  x_smem_bytes = block_m * block_k * mgpu_lib.num_bits(x_dtype) // 8
  w_smem_bytes = block_n * block_k * mgpu_lib.num_bits(w_dtype) // 8
  ws_smem_bytes = block_n * mgpu_lib.num_bits(ws_dtype) // 8
  cluster_block_m = cluster_size * block_m
  xs_smem_bytes = (
      _scale_smem_rows(cluster_block_m, xs_dtype)
      * mgpu_lib.num_bits(xs_dtype)
      // 8
  )
  if xsum_dtype is None:
    xsum_smem_bytes = 0
  else:
    xsum_smem_bytes = (
        _scale_smem_rows(cluster_block_m, xsum_dtype)
        * mgpu_lib.num_bits(xsum_dtype)
        // 8
    )
  xw_stages, smem_capacity = divmod(smem_capacity, x_smem_bytes + w_smem_bytes)
  xw_stages = (int(xw_stages) // deq_wg) * deq_wg
  scale_smem_bytes = ws_smem_bytes + xs_smem_bytes + xsum_smem_bytes
  # scale_stages is at most 4 to avoid too much barriers in the kernel.
  scale_stages = int(min(smem_capacity // scale_smem_bytes, 4))
  w_stages = x_stages = int(xw_stages)
  # Use leftover SMEM for one extra weight stage when wide tiles only fit 2
  # paired (x, w) stages.
  if (
      block_k >= 512
      and cluster_block_m >= 96
      and deq_wg == 1
      and x_stages == 2
      and smem_capacity - scale_stages * scale_smem_bytes >= w_smem_bytes
  ):
    w_stages += 1
  return w_stages, x_stages, scale_stages, int(deq_stages), int(acc_stages)


def _write_scales_to_gmem(
    gmem_ref: pl.MemoryRef,
    smem_ref: pl.MemoryRef,
    copy_size: jax.Array,
    offset: jax.Array,
    scale_col: jax.Array,
    block_start_m: jax.Array,
    cluster_block_m: int,
) -> None:
  @plgpu.inline_mgpu(
      arg_types=(
          plgpu.RefType(),  # gmem_ref: out_scales (m, n_sub)
          plgpu.RefType(),  # smem_ref: out_scales_smem [cluster_block_m]
          plgpu.Layout.WG_SPLAT,  # copy_size = actual_size
          plgpu.Layout.WG_SPLAT,  # offset = start_within_block
          plgpu.Layout.WG_SPLAT,  # scale_col
          plgpu.Layout.WG_SPLAT,  # block_start_m
      ),
  )
  def _store(
      ctx, gmem_ref, smem_ref, copy_size, offset, scale_col, block_start_m
  ):
    del ctx
    index = ir.IndexType.get()
    lane = arith.remui(
        gpu.thread_id(gpu.Dimension.x), arith.constant(index, 128)
    )
    off_i = arith.index_cast(index, offset.registers.item())
    lim_i = arith.addi(
        off_i, arith.index_cast(index, copy_size.registers.item())
    )
    col_i = arith.index_cast(index, scale_col.registers.item())
    bs_i = arith.index_cast(index, block_start_m.registers.item())
    # Loop lanes over rows if cluster_block_m > 128.
    for row_base in range(0, cluster_block_m, 128):
      row = (
          lane
          if row_base == 0
          else arith.addi(arith.constant(index, row_base), lane)
      )
      cond = arith.andi(
          arith.cmpi(arith.CmpIPredicate.sge, row, off_i),
          arith.cmpi(arith.CmpIPredicate.slt, row, lim_i),
      )
      with mgpu.utils.when(cond):
        gmem_m = arith.addi(bs_i, row)
        val = memref_dialect.load(smem_ref, [row])
        memref_dialect.store(val, gmem_ref, [gmem_m, col_i])

  return _store(gmem_ref, smem_ref, copy_size, offset, scale_col, block_start_m)


def _select_alt_tile(
    pri_tasks: jax.Array,
    alt_tasks: jax.Array,
    *,
    pri_n_iters: int,
    alt_n_iters: int,
    num_clusters: int,
    wave_costs_ns: tuple[int, int, int, int],
) -> jax.Array:
  """Returns whether `alt` has lower linear wave cost than `pri`."""
  pri_base, pri_wave, alt_base, alt_wave = wave_costs_ns
  pri_waves = (pri_tasks * pri_n_iters + num_clusters - 1) // num_clusters
  alt_waves = (alt_tasks * alt_n_iters + num_clusters - 1) // num_clusters
  return (alt_base + alt_wave * alt_waves) < (pri_base + pri_wave * pri_waves)


def _build_quant_x8_kernel_entry(
    lhs: Float[qwix.QArray, "M K"],
    rhs: Float[qwix.QArray, "G K N"],
    group_sizes: Integer[Array, "G"],
    out_dtype,
    config: common.Config,
    activation: base.ActivationFunction | None = None,
    *,
    int4_to_fp8_offline_permute: bool = False,
    pdl_weight_prefetch: bool = False,
    pdl_launch_dependents: bool = False,
):
  """Returns the Pallas kernel for fp8xint4 ragged dot.

  If `int4_to_fp8_offline_permute` is True, `rhs.qvalue` must have been
  permuted offline with
  `mosaic_gpu.apply_int4_to_fp8_offline_permute(qvalue, axis=1)`, which lets
  the dequant skip the nibble-reordering PRMTs.

  The kernel is using the trick of biased fp8 encoding to avoid explicit
  dequantization from int4 to float8_e4m3fn.

  w_fp32 = 512 * w_biased_fp8 - 8.0
  acc = (w_fp32 * w_scale) @ (x * x_scale)
  acc = (512 * (w_biased_fp8 @ x) - 8.0 * x_row_sum) * w_scale * x_scale

  The warpgroup layout is selected by `_select_kernel_config`:
    - `PREFILL_CONFIG`: 1 dequant + 1 main (TMA/MMA) + 1 store WG.
    - `DECODE_CONFIG` / `DECODE_WIDE_ACC_CONFIG`: 2 dequant + 1 main + 1 store.
    - `TWO_STORE_CONFIG` (`store_warpgroups=2`): 1 dequant + 1 main + 2 store
      WGs, splitting each tile's M rows into disjoint halves
      (`store_m = cluster_block_m // store_wgs`) to halve epilogue register
      pressure and throughput bottlenecks on wide tiles.

  Key pipeline details:
    - Activation scales (and `x_sum`) in SMEM are padded to 128-byte alignment
      via `_scale_smem_rows`, enabling non-64-multiple `cluster_block_m` tiles
      such as collective `block_m=48` (96 rows).
    - On the non-epilogue-quant path, TMA output stores overlap asynchronously
      with the next tile's K-loop (`wait_smem_to_gmem(0, wait_read_only=True)`
      runs before SMEM reuse on `local_index > 0`, and `wait_read_only=False`
      drains in-flight TMA stores on warpgroup exit).
    - With `pdl_weight_prefetch=True`, weight and weight-scale TMA loads start
      ahead of `griddepcontrol_wait()`; with `pdl_launch_dependents=True`,
      `_MAIN_WG` synchronizes its warps via `warpgroup_barrier()` after
      `nd_loop`, drains `griddepcontrol_wait()` if prefetching, and signals
      `griddepcontrol_launch_dependents()` while the epilogue drains.

  Args:
    lhs: The left hand side of the ragged dot. shape: (m, k)
    rhs: The right hand side of the ragged dot. shape: (g, k, n)
    group_sizes: The group sizes of the ragged dot. shape: (g)
    out_dtype: The output dtype of the ragged dot.
    config: The configuration of the ragged dot.
    activation: Optional activation function to apply to the output of the
      ragged dot.
    int4_to_fp8_offline_permute: Whether `rhs.qvalue` was permuted offline along
      K so the dequant path skips nibble-reordering PRMTs.
    pdl_weight_prefetch: Launch as a programmatic dependent of the previous
      kernel. `rhs` and its scales are loaded (and `rhs` dequantized) right
      away, `lhs` only once the previous kernel has finished. `rhs` must not
      come from that kernel, and group info must come from a custom kernel.
    pdl_launch_dependents: Signal `griddepcontrol_launch_dependents` once all
      TMA loads and MMAs of the CTA are issued, while the epilogue drains. The
      immediate successor must not read the output via `ld.global.nc` (it must
      be a PDL-safe custom kernel using coherent loads/TMA after
      `griddepcontrol.wait`, or set `xla.no_invariant_operands` / disable XLA
      PDL).

  Returns:
    The output of the ragged dot. shape: (m, n)
  """

  assert rhs.zero_point is None

  block_m = config.block_m
  block_n = config.block_n
  block_k = config.block_k
  collective = config.collective
  cluster_block_m = (block_m * 2) if collective else block_m
  cluster_block_n = (block_n * 2) if collective else block_n

  w, w_scales = (rhs.qvalue.mT, rhs.scale)
  num_groups, n, k_w = w.shape
  m, k_x = lhs.shape
  tile_k = k_w // w_scales.shape[1]

  kernel_config = _select_kernel_config(
      m, cluster_block_m, config.dequant_warpgroups, config.store_warpgroups
  )
  logging.info(
      "Using %d dequant and %d store warpgroup(s) for m = %d,"
      " cluster_block_m = %d",
      kernel_config.deq_wg,
      kernel_config.store_wg,
      m,
      cluster_block_m,
  )
  # Dequant WarpGroup
  _DEQ_WG = kernel_config.deq_wg
  # MMA + TMA
  _MAIN_WG = _DEQ_WG
  # Scale ACC and Store
  _STORE_WG = _MAIN_WG + 1
  store_wgs = kernel_config.store_wg
  if store_wgs > 1 and cluster_block_m % (8 * store_wgs) != 0:
    raise NotImplementedError(
        f"store_warpgroups={store_wgs} requires cluster_block_m"
        f" ({cluster_block_m}) divisible by {8 * store_wgs}."
    )

  if k_w != k_x:
    raise NotImplementedError(
        f"Contraction dim mismatch: weights.shape[1]={k_w}, x.shape[-1]={k_x}"
    )

  if group_sizes.shape != (num_groups,):
    raise NotImplementedError(
        "Expected group_sizes to have shape"
        f" {(num_groups,)} but got {group_sizes.shape}"
    )

  if config.split_m != 1:
    raise NotImplementedError("split_m is not supported.")

  if config.post_scale:
    raise NotImplementedError("post_scale is not supported.")

  if lhs.qtype not in (jnp.float8_e4m3fn, jnp.int8):
    raise NotImplementedError(
        "Only float8_e4m3fn or int8 lhs supported, got:"
        f" {lhs.qtype=} {lhs.dtype=}."
    )

  if rhs.qtype != jnp.int4:
    raise NotImplementedError(
        f"Only supported rhs to be int4, got: {rhs.dtype=}."
    )

  is_fp8 = lhs.qtype == jnp.float8_e4m3fn

  # Optional fused output quantization (bf16 acc -> fp8 QArray). One CTA owns
  # one `block_n` N-tile, so the output subchannel must equal `block_n`.
  epilogue_quant_subchannel_size = config.epilogue_quant_subchannel_size
  epilogue_quant_enabled = config.epilogue_quant_qtype is not None
  # Quantize the same bf16 values the unfused path would; scale stored in bf16.
  epilogue_quant_input_dtype = jnp.bfloat16
  epilogue_quant_dtype = None
  if epilogue_quant_enabled != (epilogue_quant_subchannel_size is not None):
    raise NotImplementedError(
        "epilogue_quant_qtype and epilogue_quant_subchannel_size must be set"
        " together."
    )
  if epilogue_quant_subchannel_size is not None:
    if store_wgs > 1:
      raise NotImplementedError(
          "Fused output quantization is not supported with store_warpgroups"
          " > 1."
      )
    if not is_fp8:
      raise NotImplementedError(
          "Fused output quantization is only supported for fp8 lhs."
      )
    if epilogue_quant_subchannel_size != block_n:
      raise NotImplementedError(
          "Fused output quantization requires subchannel == block_n"
          f" ({block_n}); got {epilogue_quant_subchannel_size=}. (Larger"
          " subchannels need a collective/cross-CTA reduction.)"
      )
    epilogue_quant_dtype = jnp.dtype(config.epilogue_quant_qtype)
    if epilogue_quant_dtype != jnp.float8_e4m3fn:
      raise NotImplementedError(
          f"Unsupported epilogue_quant_qtype={config.epilogue_quant_qtype!r}."
      )
    if n % epilogue_quant_subchannel_size != 0:
      raise NotImplementedError(
          f"n must be divisible by {epilogue_quant_subchannel_size=}, got {n=}."
      )

  if tile_k % block_k != 0:
    raise NotImplementedError(
        f"tile_k must be multiple of block_k, got: {tile_k=} {block_k=}."
    )
  acc_tmem_dtype = jnp.float32 if is_fp8 else jnp.int32
  w_stages, x_stages, scale_stages, deq_stages, acc_stages = _compute_stages(
      block_m,
      block_n,
      2 if collective else 1,
      block_k,
      x_dtype=lhs.qtype,
      w_dtype=rhs.qtype,
      ws_dtype=rhs.scale.dtype,
      xs_dtype=lhs.scale.dtype,
      xsum_dtype=jnp.float32 if is_fp8 else None,
      acc_dtype=acc_tmem_dtype,
      out_dtype=out_dtype,
      deq_wg=_DEQ_WG,
  )
  # Split wide fp8 TMEM accumulator loads into two halves to cut peak live
  # registers and avoid spills in the store warpgroup.
  if (
      is_fp8
      and block_k >= 512
      and cluster_block_m >= 64
      and not epilogue_quant_enabled
      and (cluster_block_m // store_wgs) % 16 == 0
  ):
    store_chunks = 2
  else:
    store_chunks = 1

  logging.info(
      "w_stages: %d, x_stages: %d, scale_stages: %d, deq_stages: %d,"
      " acc_stages: %d, store_chunks: %d",
      w_stages,
      x_stages,
      scale_stages,
      deq_stages,
      acc_stages,
      store_chunks,
  )
  if deq_stages % _DEQ_WG != 0:
    raise ValueError(
        f"deq_stages ({deq_stages}) must be a multiple of _DEQ_WG ({_DEQ_WG})"
        " to avoid deadlocks."
    )
  if w_stages % _DEQ_WG != 0:
    raise ValueError(
        f"w_stages ({w_stages}) must be a multiple of _DEQ_WG"
        f" ({_DEQ_WG}) to avoid deadlocks."
    )

  x_dtype = lhs.qtype
  x_smem_shape = (x_stages, block_m, block_k)
  w_smem_shape = (w_stages, block_n, block_k)
  x_smem = common.tiled_swizzled_smem(x_smem_shape, x_dtype, "x")
  w_smem = common.tiled_swizzled_smem(w_smem_shape, w.dtype, "w")

  x, scales = lhs.qvalue, lhs.scale
  expected_d = k_x // tile_k

  # The packed [scale | x_sum] layout is float32. A plain lhs whose subchannel
  # is half the weight subchannel has the same shape, so plain float32 scales
  # at that ratio are ambiguous and take this branch.
  if (
      is_fp8
      and scales.dtype == jnp.float32
      and scales.shape[1] == 2 * expected_d
  ):
    tile_xk = k_x // expected_d
    scales = scales.mT
    x_scales, x_sum = jnp.split(scales, 2, axis=0)
  else:
    tile_xk = k_x // scales.shape[1]
    x_scales = scales.mT
    if is_fp8:
      x_sum = (
          x.astype(jnp.float32).reshape(m, -1, tile_xk).sum(-1).swapaxes(-1, -2)
      )
    else:
      x_sum = None

  # The activation subchannel may be finer than the weight subchannel, as long as
  # it divides it and each block_k tile stays within one activation subchannel.
  if tile_k % tile_xk != 0:
    raise NotImplementedError(
        "Activation subchannel (tile_xk) must divide weight subchannel"
        f" (tile_k), got: {tile_xk=} {tile_k=}."
    )
  if tile_xk % block_k != 0:
    raise NotImplementedError(
        f"tile_xk must be a multiple of block_k, got: {tile_xk=} {block_k=}."
    )

  xs_rows = _scale_smem_rows(cluster_block_m, x_scales.dtype)
  x_sum_rows = (
      0 if x_sum is None else _scale_smem_rows(cluster_block_m, x_sum.dtype)
  )

  n_iters = pl.cdiv(n, cluster_block_n)
  align_tile = 8
  group_info = common.GroupInfo.create_aligned(
      group_sizes,
      cluster_block_m,
      pl.cdiv(m, cluster_block_m) + num_groups - 1,
      align_tile,
  )
  if pdl_weight_prefetch and group_info.cached_num_non_empty_blocks is None:
    # Group info is read before the wait as well. It is known to be complete by
    # then only if a kernel that makes no early PDL launch computed it.
    raise NotImplementedError(
        "`pdl_weight_prefetch` requires group info that a custom kernel"
        " computed."
    )

  def kernel(*refs, scoped):
    # Epilogue mode appends an out-scales output; it is the LAST ref/buffer.
    refs = list(refs)
    out_scales_gmem = refs.pop() if epilogue_quant_enabled else None
    (
        x_gmem,
        x_sum_gmem,
        x_scales_gmem,
        w_gmem,
        w_scales_gmem,
        group_id_gmem,
        start_within_block_gmem,
        actual_size_gmem,
        block_start_gmem,
        m_iters_gmem,
        out_gmem,
    ) = refs
    (
        scratch_buffers,
        barriers,
    ) = scoped
    scratch_buffers = list(scratch_buffers)
    out_scales_smem = scratch_buffers.pop() if epilogue_quant_enabled else None
    (
        x_smem,
        xs_smem,
        x_sum_smem,
        w_smem,
        ws_smem,
        w_tmem,
        out_smem,
        acc_tmem,
    ) = scratch_buffers
    (
        x_barrier,
        x_consumed_barrier,
        w_barrier,
        w_consumed_barrier,
        xws_barrier,
        xws_consumed_barrier,
        w_tmem_ready_barrier,
        w_tmem_consumed_barrier,
        acc_ready_barrier,
        acc_consumed_barrier,
    ) = barriers
    m_iters = plgpu.load(m_iters_gmem, layout=plgpu.Layout.WG_SPLAT)
    linear_grid = m_iters * n_iters
    m, k = x_gmem.shape
    num_k_iters = pl.cdiv(k, block_k)
    cluster_idx = lax.axis_index("x")
    is_lead_block = cluster_idx == 0

    wg = jax.lax.axis_index("wg")

    def mn_loop(loop_info: plgpu.NDLoopInfo, *, wg_id: int):
      (lin_idx,) = loop_info.index
      local_index = loop_info.local_index
      tid_m, tid_n = plgpu.planar_snake(
          lin_idx,
          (m_iters, n_iters),
          config.grid_minor_dim,
          config.grid_tile_width,
      )
      slice_n = pl.ds(tid_n * cluster_block_n + cluster_idx * block_n, block_n)

      def _mma_tma_wg():
        group_id = group_id_gmem[tid_m]
        block_start = pl.multiple_of(block_start_gmem[tid_m], align_tile)
        slice_m = pl.ds(block_start, cluster_block_m)

        @plgpu.warp_map
        def _per_warp(warp_id):

          @pl.when(warp_id == _X_TMA_WARP)
          def x_tma_warp():
            def do_tma_x(ki, slot):
              plgpu.copy_gmem_to_smem(
                  x_gmem.at[
                      slice_m,
                      pl.ds(ki * block_k, block_k),
                  ],
                  x_smem.at[slot],
                  x_barrier.at[slot],
                  leader_tracked=plgpu.CopyPartition.PARTITIONED(0)
                  if collective
                  else None,
                  collective_axes="x" if collective else None,
              )

            if pdl_weight_prefetch:
              pl.when(local_index == 0)(plgpu.griddepcontrol_wait)

            @pl.loop(0, num_k_iters)
            def _x_tma_loop(ki):
              global_ki = ki + local_index * num_k_iters
              slot = mgpu_lib.urem(global_ki, x_stages)

              @pl.when(global_ki >= x_stages)
              def _wait_x_consumed():
                plgpu.barrier_wait(x_consumed_barrier.at[slot])

              do_tma_x(ki, slot)

          @pl.when(warp_id == _W_TMA_WARP)
          def w_tma_warp():

            @pl.loop(0, num_k_iters)
            def loop_body(ki):
              global_ki = ki + local_index * num_k_iters
              slot = mgpu_lib.urem(global_ki, w_stages)

              @pl.when(global_ki >= w_stages)
              def _wait_w_consumed():
                plgpu.barrier_wait(w_consumed_barrier.at[slot])

              # For 2CTA we still use a non-collective due to dequantization
              plgpu.copy_gmem_to_smem(
                  w_gmem.at[group_id, slice_n, pl.ds(ki * block_k, block_k)],
                  w_smem.at[slot],
                  w_barrier.at[slot],
              )

          @pl.when(warp_id == _SCALE_TMA_WARP)
          def ws_tma_warp():

            def do_tma_ws(ki, slot):
              plgpu.copy_gmem_to_smem(
                  w_scales_gmem.at[
                      group_id,
                      mgpu_lib.udiv(ki, tile_k // block_k),
                      slice_n,
                  ],
                  ws_smem.at[slot],
                  xws_barrier.at[slot],
              )

            def do_tma_xs(ki, slot):
              plgpu.copy_gmem_to_smem(
                  x_scales_gmem.at[
                      mgpu_lib.udiv(ki, tile_xk // block_k),
                      pl.ds(block_start, xs_rows),
                  ],
                  xs_smem.at[slot],
                  xws_barrier.at[slot],
              )
              if is_fp8:
                plgpu.copy_gmem_to_smem(
                    x_sum_gmem.at[
                        mgpu_lib.udiv(ki, tile_xk // block_k),
                        pl.ds(block_start, x_sum_rows),
                    ],
                    x_sum_smem.at[slot],
                    xws_barrier.at[slot],
                )

            if pdl_weight_prefetch:
              prefetch_scale_k = min(scale_stages, num_k_iters)

              @pl.when(local_index == 0)
              def _prefetch_ws():
                for ki in range(prefetch_scale_k):
                  do_tma_ws(ki, ki)
                plgpu.griddepcontrol_wait()
                for ki in range(prefetch_scale_k):
                  do_tma_xs(ki, ki)

              start_ki = jnp.where(
                  local_index == 0,
                  jnp.int32(prefetch_scale_k),
                  jnp.int32(0),
              )
            else:
              start_ki = 0

            @pl.loop(start_ki, num_k_iters)
            def _tma_ws_loop(ki):
              global_ki = ki + local_index * num_k_iters
              slot = mgpu_lib.urem(global_ki, scale_stages)

              @pl.when(global_ki >= scale_stages)
              def _():
                plgpu.barrier_wait(xws_consumed_barrier.at[slot])

              do_tma_ws(ki, slot)
              do_tma_xs(ki, slot)

          @pl.when((warp_id == _MMA_WARP) & is_lead_block)
          def mma_warp():

            @pl.loop(0, num_k_iters)
            def do_mma(ki):
              global_ki = ki + local_index * num_k_iters
              x_slot = mgpu_lib.urem(global_ki, x_stages)
              w_slot = mgpu_lib.urem(global_ki, deq_stages)
              acc_slot = mgpu_lib.urem(global_ki, acc_stages)

              @pl.when(global_ki >= acc_stages)
              def _():
                with jax.named_scope("wait_acc_consumed"):
                  plgpu.barrier_wait(acc_consumed_barrier.at[acc_slot])

              with jax.named_scope("wait_x_tma"):
                plgpu.barrier_wait(x_barrier.at[x_slot])
              with jax.named_scope("wait_w_deq"):
                plgpu.barrier_wait(w_tmem_ready_barrier.at[w_slot])
              # All lanes of the warp wait above, but one lane issues the MMA
              # and the commits. Sync so that every lane has left its waits
              # before the commits let those barriers move on.
              mgpu_lib.warp_barrier()

              acc_slice = pl.ds(acc_slot * cluster_block_m, cluster_block_m)

              plgpu.tcgen05_mma(
                  acc_tmem.at[:, acc_slice],
                  w_tmem.at[:, pl.ds(w_slot * block_k, block_k)],
                  x_smem.at[x_slot].T,
                  w_tmem_consumed_barrier.at[w_slot],
                  accumulate=False,
                  collective_axis="x" if collective else None,
              )
              plgpu.tcgen05_commit_arrive(
                  acc_ready_barrier.at[acc_slot],
                  collective_axis="x" if collective else None,
              )

              plgpu.tcgen05_commit_arrive(
                  x_consumed_barrier.at[x_slot],
                  collective_axis="x" if collective else None,
              )

      def _deq_wg():
        tile_offset = local_index * num_k_iters
        # Barrier phases are tracked per thread, so each barrier slot must
        # always be waited on by the same warpgroup. Warpgroup `wg` takes the
        # iterations with global_ki % _DEQ_WG == wg.
        ki_start = wg
        if num_k_iters % _DEQ_WG:
          # (wg - tile_offset) mod _DEQ_WG, written with non-negative operands.
          ki_start = lax.rem(
              wg + (-num_k_iters % _DEQ_WG) * local_index, _DEQ_WG
          )

        @pl.loop(ki_start, num_k_iters, step=_DEQ_WG)
        def _dequantize(ki):
          with jax.named_scope("indices"):
            global_ki = ki + tile_offset
            data_slot = mgpu_lib.urem(global_ki, w_stages)
            w_slot = mgpu_lib.urem(global_ki, deq_stages)
          with jax.named_scope("wait_w_tma"):
            plgpu.barrier_wait(w_barrier.at[data_slot])

          tile_d = min(256, block_k)
          for di in range(block_k // tile_d):
            with jax.named_scope("load_w_smem"):
              w = plgpu.load(
                  w_smem.at[data_slot, :, pl.ds(di * tile_d, tile_d)],
                  layout=_TMEM(8),
                  optimized=False,
              )
            if di == block_k // tile_d - 1:
              mgpu_lib.fence_async_shared_cta()
              plgpu.barrier_arrive(w_consumed_barrier.at[data_slot])

            with jax.named_scope("dequant"):
              if is_fp8:
                w = mgpu_lib.int4_as_biased_f8e4m3fn(
                    w, _TMEM(8), offline_permuted=int4_to_fp8_offline_permute
                )
              else:
                w = w.astype(x_dtype)
            w = plgpu.layout_cast(w, _TMEM(4))
            if di == 0:

              @pl.when((global_ki >= deq_stages))
              def _():
                plgpu.barrier_wait(w_tmem_consumed_barrier.at[w_slot])

            with jax.named_scope("store"):
              plgpu.async_store_tmem(
                  w_tmem.at[:, pl.ds(w_slot * block_k + di * tile_d, tile_d)],
                  w,
              )
          plgpu.commit_tmem()
          with jax.named_scope("arrive"):
            plgpu.barrier_arrive(w_tmem_ready_barrier.at[w_slot])

      def _store_wg(store_wg_idx: int = 0):
        acc_dtype = jnp.float32
        store_m = cluster_block_m // store_wgs
        m_off = store_wg_idx * store_m
        chunk_m = store_m // store_chunks
        acc_carries: tuple[jax.Array, ...] = ()
        acc_carry = None
        if store_chunks > 1:
          acc_carries = tuple(
              plgpu.layout_cast(
                  jnp.zeros((block_n, chunk_m), dtype=acc_dtype),
                  _TCGEN05,
              )
              for _ in range(store_chunks)
          )

          def _chunk_loop_body(ki, carries):
            global_ki = ki + local_index * num_k_iters
            scale_slot = mgpu_lib.urem(global_ki, scale_stages)
            acc_slot = mgpu_lib.urem(global_ki, acc_stages)
            with jax.named_scope("wait_scales"):
              plgpu.barrier_wait(xws_barrier.at[scale_slot])
            ws = plgpu.load(
                ws_smem.at[scale_slot], layout=_TCGEN05_ROW
            ).astype(acc_dtype)
            with jax.named_scope("wait_acc_ready"):
              plgpu.barrier_wait(acc_ready_barrier.at[acc_slot])
            k_iters_per_subchannel = tile_xk // block_k
            apply_bias = mgpu_lib.urem(ki, k_iters_per_subchannel) == 0
            next_carries = []
            for c in range(store_chunks):
              c_off = m_off + c * chunk_m
              x_scale = plgpu.load(
                  xs_smem.at[scale_slot, pl.ds(c_off, chunk_m)],
                  layout=_TCGEN05_COL,
              ).astype(acc_dtype)
              x_sum_c = plgpu.load(
                  x_sum_smem.at[scale_slot, pl.ds(c_off, chunk_m)],
                  layout=_TCGEN05_COL,
              ).astype(acc_dtype)
              if c == store_chunks - 1:
                mgpu_lib.fence_async_shared_cta()
                plgpu.barrier_arrive(xws_consumed_barrier.at[scale_slot])
              acc_slice = pl.ds(acc_slot * cluster_block_m + c_off, chunk_m)
              acc = plgpu.async_load_tmem(acc_tmem.at[:, acc_slice])
              plgpu.wait_load_tmem()
              if c == store_chunks - 1:
                plgpu.barrier_arrive(acc_consumed_barrier.at[acc_slot])
              apply_bias_coef = lax.broadcast_in_dim(
                  apply_bias.astype(x_sum_c.dtype), x_sum_c.shape, ()
              )
              bias_val = -8 * x_sum_c * apply_bias_coef
              int_bias = plgpu.layout_cast(
                  lax.broadcast_in_dim(bias_val, acc.shape, [1]),
                  _TCGEN05,
              )
              acc = acc * 512 + int_bias
              ws_b = plgpu.layout_cast(
                  lax.broadcast_in_dim(ws, acc.shape, (0,)), _TCGEN05
              )
              xs_b = plgpu.layout_cast(
                  lax.broadcast_in_dim(x_scale, acc.shape, (1,)), _TCGEN05
              )
              next_carries.append(
                  carries[c] + acc.astype(acc_dtype) * (ws_b * xs_b)
              )
            return tuple(next_carries)

          acc_carries = lax.fori_loop(
              0, num_k_iters, _chunk_loop_body, acc_carries
          )
        else:
          acc_carry = plgpu.layout_cast(
              jnp.zeros((block_n, store_m), dtype=acc_dtype),
              _TCGEN05,
          )

          def _loop_body(ki, acc_carry):
            global_ki = ki + local_index * num_k_iters
            scale_slot = mgpu_lib.urem(global_ki, scale_stages)
            acc_slot = mgpu_lib.urem(global_ki, acc_stages)
            acc_slice = pl.ds(acc_slot * cluster_block_m + m_off, store_m)

            with jax.named_scope("wait_scales"):
              plgpu.barrier_wait(xws_barrier.at[scale_slot])
            with jax.named_scope("[scale]load"):
              ws = plgpu.load(ws_smem.at[scale_slot], layout=_TCGEN05_ROW)
              ws = ws.astype(acc_dtype)
              x_scale = plgpu.load(
                  xs_smem.at[scale_slot, pl.ds(m_off, store_m)],
                  layout=_TCGEN05_COL,
              ).astype(acc_dtype)
              if is_fp8:
                x_sum = plgpu.load(
                    x_sum_smem.at[scale_slot, pl.ds(m_off, store_m)],
                    layout=_TCGEN05_COL,
                ).astype(acc_dtype)
              else:
                x_sum = None
            mgpu_lib.fence_async_shared_cta()
            plgpu.barrier_arrive(xws_consumed_barrier.at[scale_slot])
            with jax.named_scope("wait_acc_ready"):
              plgpu.barrier_wait(acc_ready_barrier.at[acc_slot])
            with jax.named_scope("load_acc"):
              acc = plgpu.async_load_tmem(acc_tmem.at[:, acc_slice])
              plgpu.wait_load_tmem()
            plgpu.barrier_arrive(acc_consumed_barrier.at[acc_slot])

            with jax.named_scope("rescale_acc"):
              if is_fp8:
                assert x_sum is not None
                k_iters_per_subchannel = tile_xk // block_k
                apply_bias = mgpu_lib.urem(ki, k_iters_per_subchannel) == 0
                apply_bias_coef = lax.broadcast_in_dim(
                    apply_bias.astype(x_sum.dtype), x_sum.shape, ()
                )
                bias_val = -8 * x_sum * apply_bias_coef
                int_bias = plgpu.layout_cast(
                    lax.broadcast_in_dim(bias_val, acc.shape, [1]),
                    _TCGEN05,
                )
                acc = acc * 512 + int_bias
              ws = plgpu.layout_cast(
                  lax.broadcast_in_dim(ws, acc.shape, (0,)), _TCGEN05
              )
              x_scale = plgpu.layout_cast(
                  lax.broadcast_in_dim(x_scale, acc.shape, (1,)), _TCGEN05
              )
              return acc_carry + acc.astype(acc_dtype) * (ws * x_scale)

          acc_carry = lax.fori_loop(0, num_k_iters, _loop_body, acc_carry)
          if activation is not None:
            acc_carry = activation(acc_carry)

        start_within_block = start_within_block_gmem[tid_m]
        actual_size = actual_size_gmem[tid_m]
        block_start = pl.multiple_of(block_start_gmem[tid_m], align_tile)

        with jax.named_scope("acc -> SMEM"):
          if out_scales_smem is None:

            @pl.when(local_index > 0)
            def _():
              plgpu.wait_smem_to_gmem(0, wait_read_only=True)

            if store_chunks > 1:
              for c in range(store_chunks):
                ac = acc_carries[c]
                if activation is not None:
                  ac = activation(ac)
                out_smem.at[
                    pl.ds(m_off + c * chunk_m, chunk_m)
                ].T[...] = plgpu.layout_cast(
                    ac.astype(out_smem.dtype),
                    plgpu.Layout.TCGEN05_TRANSPOSED,
                )
            elif store_wgs == 1:
              assert acc_carry is not None
              out_smem.T[...] = plgpu.layout_cast(
                  acc_carry.astype(out_smem.dtype),
                  plgpu.Layout.TCGEN05_TRANSPOSED,
              )
            else:
              assert acc_carry is not None
              out_smem.at[pl.ds(m_off, store_m)].T[...] = plgpu.layout_cast(
                  acc_carry.astype(out_smem.dtype),
                  plgpu.Layout.TCGEN05_TRANSPOSED,
              )
          else:
            assert acc_carry is not None
            quant_t_dtype = jnp.float32
            qmax = float(jnp.finfo(epilogue_quant_dtype).max)
            acc_t = plgpu.layout_cast(
                acc_carry.astype(quant_t_dtype), _TCGEN05_TRANSPOSED
            )
            absmax = jnp.abs(acc_t).max(axis=0).astype(jnp.float32)  # [m]
            out_scale = jnp.where(
                absmax == 0.0, jnp.array(1.0, absmax.dtype), absmax / qmax
            )
            # Round the scale to its storage dtype once and divide by exactly
            # that value, so q * stored_scale round-trips.
            out_scale_q = out_scale.astype(out_scales_smem.dtype)
            inv = plgpu.layout_cast(
                lax.broadcast_in_dim(
                    1.0 / out_scale_q.astype(jnp.float32),
                    acc_carry.shape,
                    [1],
                ),
                _TCGEN05_TRANSPOSED,
            )
            q = acc_t.astype(jnp.float32) * inv
            q = jnp.clip(q, -qmax, qmax)
            out_smem.T[...] = q.astype(epilogue_quant_dtype)
            out_scales_smem[...] = out_scale_q
          plgpu.commit_smem()

        with jax.named_scope("SMEM -> GMEM"):
          if epilogue_quant_subchannel_size is not None:
            assert out_scales_gmem is not None
            assert out_scales_smem is not None
            # Scatter scales before value TMA to overlap GMEM stores.
            scale_col = mgpu_lib.udiv(
                tid_n * cluster_block_n + cluster_idx * block_n,
                epilogue_quant_subchannel_size,
            )
            _write_scales_to_gmem(
                out_scales_gmem,
                out_scales_smem,
                actual_size,
                start_within_block,
                scale_col,
                block_start,
                cluster_block_m,
            )
            common.copy_ragged_smem_to_gmem(
                out_smem,
                out_gmem,
                block_start=block_start,
                start_within_block=start_within_block,
                actual_size=actual_size,
                ns=slice_n,
                max_rows=min(cluster_block_m, m),
            )
          else:
            # Overlap TMA epilogue stores with the next tile's K-loop; each
            # store WG writes its disjoint row slice [m_off, m_off + store_m).
            lo = jnp.maximum(start_within_block, jnp.int32(m_off))
            hi = jnp.minimum(
                start_within_block + actual_size, jnp.int32(m_off + store_m)
            )
            wg_actual = jnp.maximum(hi - lo, jnp.int32(0))
            common.copy_ragged_smem_to_gmem(
                out_smem,
                out_gmem,
                block_start=block_start,
                start_within_block=lo,
                actual_size=wg_actual,
                ns=slice_n,
                max_rows=min(store_m, m),
                wait=False,
            )

      if wg_id == _MAIN_WG:
        _mma_tma_wg()
      elif wg_id >= _STORE_WG:
        _store_wg(wg_id - _STORE_WG)
      else:
        _deq_wg()

    def run_wg(is_wg: jax.Array, max_regs: int, wg_id: int):
      @pl.when(is_wg)
      def _():
        kernel_config.set_max_registers(max_regs)
        plgpu.nd_loop((linear_grid,), collective_axes=("sm",))(
            functools.partial(mn_loop, wg_id=wg_id)
        )
        if not epilogue_quant_enabled and wg_id >= _STORE_WG:
          plgpu.wait_smem_to_gmem(0, wait_read_only=False)
        if pdl_launch_dependents and wg_id == _MAIN_WG:
          # `unsafe_no_auto_barriers=True` lets `_MAIN_WG` warps exit `nd_loop`
          # independently; sync before waiting (for empty-tile CTAs) and
          # signaling dependents.
          mgpu_lib.warpgroup_barrier()
          if pdl_weight_prefetch:
            plgpu.griddepcontrol_wait()
          plgpu.griddepcontrol_launch_dependents()

    # Each warpgroup sets its register budget once and runs its own tile loop.
    # In a shared loop, warpgroups with different budgets merge at every tile.
    run_wg(wg == _MAIN_WG, kernel_config.main_wg_regs, _MAIN_WG)
    # Every dequant warpgroup (`wg < _DEQ_WG`) runs the `_deq_wg` loop.
    run_wg(wg < _DEQ_WG, kernel_config.deq_wg_regs, 0)
    for s_idx in range(store_wgs):
      run_wg(
          wg == _STORE_WG + s_idx,
          kernel_config.store_wg_regs,
          _STORE_WG + s_idx,
      )

    if pdl_weight_prefetch:
      # The waits above sit inside `warp_map`; this one marks the kernel as a
      # PDL dependent.
      plgpu.griddepcontrol_wait()

  def kernel_entry(*refs):
    w_tmem = plgpu.TMEM(
        (block_n, deq_stages * block_k),
        dtype=x_dtype,
        packed=True,
        collective=collective,
    )
    ws_smem = plgpu.SMEM(
        (scale_stages, block_n),
        dtype=w_scales.dtype,
    )
    xs_smem = plgpu.SMEM((scale_stages, xs_rows), dtype=x_scales.dtype)
    if x_sum is None:
      x_sum_smem = None
    else:
      x_sum_smem = plgpu.SMEM((scale_stages, x_sum_rows), x_sum.dtype)
    out_smem_shape = (cluster_block_m, block_n)
    out_smem_dtype = epilogue_quant_dtype or out_dtype
    out_smem = common.tiled_swizzled_smem(
        out_smem_shape, out_smem_dtype, "out", swizzle=128, tiling_prefix=(1,)
    )
    acc_tmem = plgpu.TMEM(
        (block_n, acc_stages * cluster_block_m),
        dtype=acc_tmem_dtype,
        collective=collective,
    )
    x_barrier = plgpu.Barrier(num_barriers=x_stages)
    x_consumed_barrier = plgpu.Barrier(
        num_barriers=x_stages, orders_tensor_core=True
    )
    w_barrier = plgpu.Barrier(num_barriers=w_stages)
    w_consumed_barrier = plgpu.Barrier(num_barriers=w_stages)
    xws_barrier = plgpu.Barrier(
        num_barriers=scale_stages, num_arrivals=3 if is_fp8 else 2
    )
    xws_consumed_barrier = plgpu.Barrier(
        num_barriers=scale_stages, num_arrivals=store_wgs
    )
    w_tmem_consumed_barrier = plgpu.Barrier(
        num_barriers=deq_stages, orders_tensor_core=True
    )
    acc_ready_barrier = plgpu.Barrier(
        num_barriers=acc_stages, orders_tensor_core=True
    )
    if collective:
      w_tmem_ready_barrier = plgpu.ClusterBarrier(
          num_barriers=deq_stages,
          collective_axes=("x",),
          orders_tensor_core=True,
          leader_tracked=True,
      )
      acc_consumed_barrier = plgpu.ClusterBarrier(
          num_barriers=acc_stages,
          collective_axes=("x",),
          orders_tensor_core=True,
          leader_tracked=True,
          num_arrivals=store_wgs,
      )
    else:
      w_tmem_ready_barrier = plgpu.Barrier(
          num_barriers=deq_stages, orders_tensor_core=True
      )
      acc_consumed_barrier = plgpu.Barrier(
          num_barriers=acc_stages,
          orders_tensor_core=True,
          num_arrivals=store_wgs,
      )

    scratch = [
        x_smem,
        xs_smem,
        x_sum_smem,
        w_smem,
        ws_smem,
        w_tmem,
        out_smem,
        acc_tmem,
    ]
    if epilogue_quant_enabled:
      # LAST, matches the pop() in kernel()
      scratch.append(plgpu.SMEM((cluster_block_m,), epilogue_quant_input_dtype))

    pl.run_scoped(
        lambda *args: kernel(*refs, scoped=args),
        tuple(scratch),
        (
            x_barrier,
            x_consumed_barrier,
            w_barrier,
            w_consumed_barrier,
            xws_barrier,
            xws_consumed_barrier,
            w_tmem_ready_barrier,
            w_tmem_consumed_barrier,
            acc_ready_barrier,
            acc_consumed_barrier,
        ),
        collective_axes="wg",
    )

  profile = False
  num_sms = backend.get_default_device().core_count
  num_sms = num_sms // 2 if profile else num_sms
  if epilogue_quant_enabled:
    assert epilogue_quant_subchannel_size is not None
    # Scales in (m, n_subchannels) order: the scatter is uncoalesced anyway, so
    # m-major is free here and avoids a transpose-on-return.
    out_type = (
        jax.ShapeDtypeStruct((m, n), epilogue_quant_dtype),
        jax.ShapeDtypeStruct(
            (m, n // epilogue_quant_subchannel_size),
            epilogue_quant_input_dtype,
        ),
    )
  else:
    out_type = jax.ShapeDtypeStruct((m, n), jnp.bfloat16)

  if epilogue_quant_enabled:
    kernel_name = "ragged_dot_fp8_quant_fused_output_sm100"
  elif is_fp8:
    kernel_name = "ragged_dot_fp8_quant_sm100"
  else:
    kernel_name = "ragged_dot_i8_quant_sm100"
  if int4_to_fp8_offline_permute:
    kernel_name += "_offline_permute"

  common_args = (x, x_sum, x_scales, w, w_scales)
  gi_args = (
      group_info.group_id,
      group_info.start_within_block,
      group_info.actual_size,
      group_info.block_start,
      group_info.num_non_empty_blocks,
  )
  return (
      kernel_entry,
      common_args,
      gi_args,
      out_type,
      _DEQ_WG + 1 + store_wgs,
      collective,
      cluster_block_m,
      n_iters,
      epilogue_quant_dtype,
      kernel_name,
      num_sms,
      profile,
  )


@jaxtyping.jaxtyped
def ragged_dot_gpu_quant_x8_blackwell_kernel(
    lhs: Float[qwix.QArray, "M K"],
    rhs: Float[qwix.QArray, "G K N"],
    group_sizes: Integer[Array, "G"],
    out_dtype,
    config: common.Config,
    activation: base.ActivationFunction | None = None,
    *,
    int4_to_fp8_offline_permute: bool = False,
    pdl_weight_prefetch: bool = False,
    pdl_launch_dependents: bool = False,
    alt_config: common.Config | None = None,
    alt_wave_costs_ns: tuple[int, int, int, int] | None = None,
) -> Float[Array, "M N"] | qwix.QArray:
  """Runs the SM100 fp8/int8 x int4 ragged dot kernel.

  When `alt_config` and `alt_wave_costs_ns` are set, both tile configs are
  compiled into one kernel that picks `alt_config` via an in-kernel branch when
  `alt_base + alt_wave * alt_waves < pri_base + pri_wave * pri_waves`, using
  each config's `GroupInfo.num_non_empty_blocks`. Both configs must share
  `collective`, `block_k`, and total warpgroup count.
  """
  if (alt_config is None) != (alt_wave_costs_ns is None):
    raise ValueError(
        "alt_config and alt_wave_costs_ns must be set together, got"
        f" {alt_config=} and {alt_wave_costs_ns=}."
    )
  if alt_wave_costs_ns is not None and (
      len(alt_wave_costs_ns) != 4
      or any(
          isinstance(c, bool) or not isinstance(c, int) or c < 0
          for c in alt_wave_costs_ns
      )
  ):
    raise ValueError(
        "alt_wave_costs_ns must be 4 non-negative ints"
        f" (pri_base, pri_wave, alt_base, alt_wave), got {alt_wave_costs_ns!r}."
    )
  if alt_config is not None and alt_config.block_k != config.block_k:
    raise ValueError(
        "alt_config.block_k must match config.block_k to preserve reduction"
        f" order, got {alt_config.block_k} vs {config.block_k}."
    )

  (
      kernel_entry,
      common_args,
      gi_args,
      out_type,
      num_threads,
      collective,
      pri_cbm,
      pri_n_iters,
      epilogue_quant_dtype,
      kernel_name,
      num_sms,
      profile,
  ) = _build_quant_x8_kernel_entry(
      lhs,
      rhs,
      group_sizes,
      out_dtype,
      config,
      activation=activation,
      int4_to_fp8_offline_permute=int4_to_fp8_offline_permute,
      pdl_weight_prefetch=pdl_weight_prefetch,
      pdl_launch_dependents=pdl_launch_dependents,
  )
  num_clusters = num_sms // 2 if collective else num_sms
  call_args: tuple[Any, ...] = (*common_args, *gi_args)

  if alt_config is not None:
    assert alt_wave_costs_ns is not None
    (
        alt_entry,
        _,
        alt_gi_args,
        _,
        alt_num_threads,
        alt_collective,
        alt_cbm,
        alt_n_iters,
        alt_epilogue_quant_dtype,
        _,
        _,
        _,
    ) = _build_quant_x8_kernel_entry(
        lhs,
        rhs,
        group_sizes,
        out_dtype,
        alt_config,
        activation=activation,
        int4_to_fp8_offline_permute=int4_to_fp8_offline_permute,
        pdl_weight_prefetch=pdl_weight_prefetch,
        pdl_launch_dependents=pdl_launch_dependents,
    )
    if alt_num_threads != num_threads or alt_collective != collective:
      raise ValueError(
          f"alt_config must match total warpgroups ({alt_num_threads} vs"
          f" {num_threads}) and collective ({alt_collective} vs {collective})."
      )
    if epilogue_quant_dtype is not None or alt_epilogue_quant_dtype is not None:
      raise NotImplementedError(
          "alt_config is not supported with fused output quantization."
      )
    pri_entry = kernel_entry
    wave_costs = alt_wave_costs_ns

    def dual_entry(*refs):
      c_refs = refs[:5]
      gi0_refs = refs[5:10]
      gi1_refs = refs[10:15]
      out_refs = refs[15:]
      t0 = plgpu.load(gi0_refs[4], layout=plgpu.Layout.WG_SPLAT)
      t1 = plgpu.load(gi1_refs[4], layout=plgpu.Layout.WG_SPLAT)
      use_alt = _select_alt_tile(
          t0,
          t1,
          pri_n_iters=pri_n_iters,
          alt_n_iters=alt_n_iters,
          num_clusters=num_clusters,
          wave_costs_ns=wave_costs,
      )
      # Put the primary tile in the `then` (fallthrough) region of `scf.if` so
      # the common balanced path sits at the start of the kernel text.
      lax.cond(
          jnp.logical_not(use_alt),
          lambda: pri_entry(*c_refs, *gi0_refs, *out_refs),
          lambda: alt_entry(*c_refs, *gi1_refs, *out_refs),
      )
      if pdl_weight_prefetch:
        plgpu.griddepcontrol_wait()

    kernel_entry = dual_entry
    call_args = (*common_args, *gi_args, *alt_gi_args)
    kernel_name += f"_dual_{pri_cbm}_{alt_cbm}"

  f = plgpu.kernel(
      kernel_entry,
      out_type=out_type,
      num_threads=num_threads,
      thread_name="wg",
      grid=(num_clusters,),
      grid_names=("sm",),
      cluster=(1 + collective,),
      cluster_names=("x",),
      kernel_name=kernel_name,
      compiler_params=plgpu.CompilerParams(
          approx_math=True,
          unsafe_no_auto_barriers=True,
          profile_space=250 if profile else 0,
          profile_dir="sponge" if profile else "",
          lowering_semantics=plgpu.LoweringSemantics.Warpgroup,
      ),
  )
  out = f(*call_args)
  if epilogue_quant_dtype is not None:
    qvalue, scales = out
    return qwix.QArray(qvalue, scales, qtype=epilogue_quant_dtype)
  return out
