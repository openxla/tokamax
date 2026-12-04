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
"""Common utilities for Mosaic GPU attention implementations."""

import functools
from typing import Annotated, Any

import jax
from jax.experimental import pallas as pl
import jax.experimental.mosaic.gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith
from jaxlib.mlir.dialects import llvm
from jaxlib.mlir.dialects import nvvm
from jaxlib.mlir.dialects import vector
import numpy as np
import pydantic
import qwix
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src import precision as precision_lib
from tokamax._src import quantization
from tokamax._src import shape as shape_lib
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.attention import base


CanonicalPrecision = precision_lib.CanonicalPrecision
QArray = qwix.QArray
_FORBID_EXTRA = pydantic.ConfigDict(extra="forbid")


@pydantic.dataclasses.dataclass(
    frozen=True, kw_only=True, slots=True, config=_FORBID_EXTRA
)
class ConfigBase:
  """Common configuration parameters for Pallas-Mosaic-GPU kernels.

  Attributes:
    block_q: Block size along Q sequence length.
    block_kv: Block size along K/V sequence length.
    num_stages: Number of tma stages for loading KV.
    fold_q_sequence_heads: Whether to fold seq_q into num_q_heads.
    split_k: Number of chunks to split seq_len_k into to improve parallelism.
  """

  # TODO: Relax block size constraints to multiple of 32.
  block_q: Annotated[int, pydantic.Field(multiple_of=64, gt=0)] = 64
  block_kv: Annotated[int, pydantic.Field(multiple_of=64, gt=0)] = 64
  num_stages: pydantic.PositiveInt = 2
  fold_q_sequence_heads: pydantic.StrictBool = False
  split_k: pydantic.PositiveInt = 1

  def __post_init__(self):
    if type(self) is ConfigBase:  # pylint: disable=unidiomatic-typecheck
      raise ValueError("Cannot use ConfigBase directly. Use a subclass.")


MIN_SWIZZLE = 32


# The contracting dimension for `wgmma` / `tcgen05.mma` must be a multiple of
# the minimum swizzle size (in number of elements).
def pad_head_dim_to_next_multiple_of_min_swizzle(x):
  m = 8 * MIN_SWIZZLE // mgpu_lib.num_bits(x.dtype)
  return shape_lib.pad_to_next_multiple_of(x, m, -1)


def decompose_mask(mask, q, k, q_indices, k_indices):
  """Decomposes `mask` into a mask array, `is_causal`, `k_start` and `k_end`."""
  if mask is None:
    return None, False, None, None

  is_causal = False
  k_start = None
  k_end = None

  if k_indices is None:
    is_causal = mask.is_causal
    mask, causal_mask, k_start, k_end = mask.take(
        "causal_mask", "k_start", "k_end"
    )

    # Fold `causal_mask` into `k_end`. If `q_indices` is not `None`, then this
    # is necessary for correctness. Otherwise, it is a performance optimization.
    if causal_mask is not None and (
        not is_causal or q_indices is not None or k_end is not None
    ):
      if q_indices is None:
        q_indices = jnp.arange(q.shape[-3], dtype=jnp.int32)
      k_end_ = q_indices + (causal_mask.offset + 1)
      k_end = k_end_ if k_end is None else jnp.minimum(k_end, k_end_)
      if causal_mask.window_size is not None:
        k_start_ = k_end_ - causal_mask.window_size
        k_start = (
            k_start_ if k_start is None else jnp.maximum(k_start, k_start_)
        )
      is_causal = False

    if k_start is not None:
      k_start = jax.lax.broadcast_to_rank(k_start, 2).astype(jnp.int32)
    if k_end is not None:
      k_end = jax.lax.broadcast_to_rank(k_end, 2).astype(jnp.int32)

  q_len_or_indices = q.shape[-3] if q_indices is None else q_indices
  k_len_or_indices = k.shape[-3] if k_indices is None else k_indices
  mask = mask.as_array(q_len_or_indices, k_len_or_indices)
  return mask, is_causal, k_start, k_end


def k_range_block_minmax(
    k_range: jax.Array | None, kv_seq_len: int, block_q: int
) -> tuple[jax.Array, jax.Array] | None:
  """Pre-reduces `k_start` or `k_end` to `(min, max)` per Q-block of `block_q`."""
  if k_range is None:
    return None
  if k_range.shape[-1] == 1:
    return k_range, k_range

  def pad_reduce(pad_value: int):
    k_range_ = shape_lib.pad_to_next_multiple_of(
        k_range, block_q, -1, pad_value
    )
    return shape_lib.einshape("...(bq)->...bq", q=block_q)(k_range_)

  return jnp.min(pad_reduce(kv_seq_len), -1), jnp.max(pad_reduce(0), -1)


def cast_qkv[
    Q: (jax.Array, QArray), K: (jax.Array, QArray), V: (jax.Array, QArray)
](
    q: Q, k: K, v: V, precision: tuple[CanonicalPrecision, CanonicalPrecision]
) -> tuple[Q, K, V]:
  """Casts Q, K, and V to the given precision."""

  def cast(x, precision):
    # Quantized arrays inherently define their precision (e.g., int8) and
    # cannot contain infinities, so we bypass sanitization and downcasting.
    if isinstance(x, QArray):
      return x
    assert precision != jax.lax.DotAlgorithmPreset.DEFAULT
    if precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32:
      return safe_downcast(x, jnp.bfloat16)
    if precision == jax.lax.DotAlgorithmPreset.F16_F16_F32:
      return safe_downcast(x, jnp.float16)
    raise NotImplementedError(f"Unsupported precision: {precision}")

  q_k_dot_precision, p_v_dot_precision = precision
  q_k_dot_precision = precision_lib.to_dot_algorithm_preset(
      q.dtype, k.dtype, q_k_dot_precision
  )
  p_v_dot_precision = precision_lib.to_dot_algorithm_preset(
      v.dtype, v.dtype, p_v_dot_precision
  )
  q = cast(q, q_k_dot_precision)
  k = cast(k, q_k_dot_precision)
  v = cast(v, p_v_dot_precision)
  return q, k, v


def _broadcast_to_rank(x, rank):
  return None if x is None else jax.lax.broadcast_to_rank(x, rank)


def extract_q_range(
    mask,
    q_ndim: int,
    q_indices,
    k_indices,
    *,
    fold_q_sequence_heads: bool = False,
):
  """Extracts key-independent `q_start` and `q_end` from `mask`."""
  if (
      mask is None
      or q_indices is not None
      or k_indices is not None
      or fold_q_sequence_heads
  ):
    return mask, None, None

  q_start = None
  q_end = None
  if mask.q_start is not None and mask.q_start.shape[-1] == 1:
    mask, q_start = mask.take("q_start")
    q_start = jax.lax.broadcast_to_rank(q_start, q_ndim - 1).astype(jnp.int32)
  if mask.q_end is not None and mask.q_end.shape[-1] == 1:
    mask, q_end = mask.take("q_end")
    q_end = jax.lax.broadcast_to_rank(q_end, q_ndim - 1).astype(jnp.int32)
  return mask, q_start, q_end


def prepare_inputs(
    q,
    k,
    v,
    *,
    bias,
    mask,
    q_indices,
    k_indices,
    precision,
    fold_q_sequence_heads,
):
  """Prepares inputs for the standard attention kernel."""
  # TODO: Support in-kernel dequantization.
  q, k, v = map(quantization.as_array, (q, k, v))
  q, k, v = cast_qkv(q, k, v, precision)

  if fold_q_sequence_heads:
    q, bias, mask, _, q_indices = base.fold_q_sequence_heads(
        q, bias, mask, None, q_indices, k.shape[-3], k.shape[-2]
    )

  mask, is_causal, k_start, k_end = decompose_mask(
      mask, q, k, q_indices, k_indices
  )

  bias = _broadcast_to_rank(bias, q.ndim)
  mask = _broadcast_to_rank(mask, q.ndim)
  k_start = _broadcast_to_rank(k_start, q.ndim - 1)
  k_end = _broadcast_to_rank(k_end, q.ndim - 1)
  return q, k, v, bias, mask, is_causal, k_start, k_end


def eval_input_shapes(
    ba: op_lib.BoundArguments,
    *,
    fold_q_sequence_heads: bool,
    split_k: int,
    extract_q_range_flag: bool = False,
):
  """Evaluates the shape of the inputs after `prepare_inputs`."""
  def _prep(q, k, v, *, bias, mask, q_indices, k_indices):
    if extract_q_range_flag:
      mask, _, _ = extract_q_range(
          mask,
          q.ndim,
          q_indices,
          k_indices,
          fold_q_sequence_heads=fold_q_sequence_heads,
      )
    return prepare_inputs(
        q,
        k,
        v,
        bias=bias,
        mask=mask,
        q_indices=q_indices,
        k_indices=k_indices,
        precision=ba.kwargs["precision"],
        fold_q_sequence_heads=fold_q_sequence_heads,
    )

  q, k, v, bias, mask, _, _, _ = jax.eval_shape(
      _prep,
      *ba.args,
      bias=ba.kwargs["bias"],
      mask=ba.kwargs["mask"],
      q_indices=ba.kwargs["q_indices"],
      k_indices=ba.kwargs["k_indices"],
  )

  if split_k > 1:
    k_seq_len = pl.cdiv(k.shape[-3], split_k)
    k_shape = (split_k, *k.shape[:-3], k_seq_len, *k.shape[-2:])
    k = jax.ShapeDtypeStruct(k_shape, k.dtype)
    v = jax.ShapeDtypeStruct(k_shape[:-1] + (v.shape[-1],), v.dtype)
    if bias is not None:
      bias_shape = (split_k, *bias.shape[:-1], k_seq_len)
      bias = jax.ShapeDtypeStruct(bias_shape, bias.dtype)
    if mask is not None:
      mask_shape = (split_k, *mask.shape[:-1], k_seq_len)
      mask = jax.ShapeDtypeStruct(mask_shape, mask.dtype)

  return q, k, v, bias, mask


def load_bcast(
    ref: Any,
    idx: tuple[int | jax.Array | pl.Slice, ...],
    *,
    layout: Any,
    optimized: bool = False,
) -> jax.Array:
  """Loads from a reference, with given index, broadcasting if needed."""
  new_idx = []
  shape = []
  bcast_dims = []
  ld_layout = layout
  # NOTE: We could add support for `idx` shorter than `ref.ndim`.
  for d, ix in zip(ref.shape, idx, strict=True):
    new_idx.append(0 if d == 1 else ix)

    if isinstance(ix, pl.Slice):
      if d == 1:
        ld_layout = ld_layout.reduce(len(shape))
      else:
        bcast_dims.append(len(shape))
      shape.append(ix.size)

  new_idx = tuple(new_idx)
  if bcast_dims:
    value = plgpu.load(ref.at[new_idx], layout=ld_layout, optimized=optimized)
  else:  # Scalar value.
    value = ref[new_idx]
  value = jax.lax.broadcast_in_dim(value, shape, bcast_dims)
  return value if layout is None else plgpu.layout_cast(value, layout)


MASK_PACK_DTYPE = jnp.int8
MASK_PACKED_BITS = mgpu_lib.num_bits(MASK_PACK_DTYPE)
MIN_MASK_COLS = 128 // MASK_PACKED_BITS


def pack_mask(mask: jax.Array, block_kv: int | None = None) -> jax.Array:
  """Packs a boolean mask into bits.

  Args:
    mask: The boolean mask.
    block_kv: If given, each block of `block_kv` columns narrower than
      `MIN_MASK_COLS * MASK_PACKED_BITS` is padded to `MIN_MASK_COLS` bytes so
      that TMA can load any block. Must be a positive multiple of
      `MASK_PACKED_BITS`.

  Returns:
    The packed mask.
  """
  mask = jnp.packbits(mask, axis=-1, bitorder="little").view(MASK_PACK_DTYPE)
  if block_kv is None or block_kv >= MIN_MASK_COLS * MASK_PACKED_BITS:
    return shape_lib.pad_to_next_multiple_of(mask, m=MIN_MASK_COLS, axis=-1)
  block_cols = block_kv // MASK_PACKED_BITS
  mask = shape_lib.pad_to_next_multiple_of(mask, m=block_cols, axis=-1)
  mask = mask.reshape(*mask.shape[:-1], -1, block_cols)
  mask = shape_lib.pad_to_next_multiple_of(mask, m=MIN_MASK_COLS, axis=-1)
  return mask.reshape(*mask.shape[:-2], -1)


def unpack_bool_bits_tmem_native(a):
  """Unpacks boolean bits from an int packed array in TMEM_NATIVE layout."""
  packed_bits = mgpu_lib.num_bits(a.dtype)
  if packed_bits not in {4, 8, 16}:
    raise ValueError("Only 4, 8, 16 boolean packing is supported")
  target_cols = a.shape[1] * packed_bits
  out_layout = plgpu.Layout.TCGEN05_TMEM_NATIVE
  out_mgpu_layout = out_layout.to_mgpu()

  @plgpu.inline_mgpu(
      arg_types=(plgpu.Layout.TCGEN05_TMEM_NATIVE(32 // packed_bits),),
      return_type=plgpu.ShapeDtypeStruct(
          (128, target_cols),
          jnp.bool_,  # pyrefly: ignore[bad-argument-type]
          out_layout,
      ),
  )
  def unpack_booleans(_, fa: mgpu.FragmentedArray):
    out_registers = np.empty(
        out_mgpu_layout.registers_shape((128, target_cols)),
        dtype=object,
    )
    i32_type = ir.IntegerType.get_signless(32)
    out_i32_ty = ir.VectorType.get([2], i32_type)
    zero_i32_vec = vector.broadcast(out_i32_ty, mgpu.c(0, i32_type))

    for (row_idx, col_idx, *_), reg_a in np.ndenumerate(fa.registers):
      vec1_i32_ty = ir.VectorType.get([1], i32_type)
      reg_v1_i32 = vector.bitcast(vec1_i32_ty, reg_a)
      reg_i32_scalar = vector.extract(
          reg_v1_i32,
          dynamic_position=[],
          static_position=ir.DenseI64ArrayAttr.get([0]),
      )
      reg_v2_i32 = vector.broadcast(out_i32_ty, reg_i32_scalar)

      for i in range(16):
        bit_masks = np.array([1 << (i * 2), 1 << (i * 2 + 1)], dtype=np.uint32)
        bit_mask_attr = ir.DenseIntElementsAttr.get(bit_masks, type=out_i32_ty)
        bit_mask = arith.constant(out_i32_ty, bit_mask_attr)
        and_res = arith.andi(reg_v2_i32, bit_mask)
        cmp_res = arith.cmpi(arith.CmpIPredicate.ne, and_res, zero_i32_vec)
        logical_col = col_idx * 16 + i
        out_registers[row_idx, logical_col] = cmp_res

    return mgpu.FragmentedArray(
        _registers=out_registers,
        _layout=out_mgpu_layout,
        _is_signed=False,
    )

  return unpack_booleans(a)


def warp_any(x: jax.Array, layout: Any) -> jax.Array:
  """Returns a per-warp boolean indicating if any element in `x` is True."""
  per_warp_type = plgpu.ShapeDtypeStruct((), jnp.bool_, plgpu.Layout.WG_SPLAT)  # pyrefly: ignore[bad-argument-type]

  @plgpu.inline_mgpu(arg_types=(layout,), return_type=per_warp_type)
  def _warp_any(_, x_fa):
    regs_flat = x_fa.registers.flat
    thread_val = functools.reduce(arith.ori, regs_flat)
    if isinstance(thread_val.type, ir.VectorType):
      vec_len = ir.VectorType(thread_val.type).shape[0]
      if vec_len == 1:
        thread_val = vector.extract(thread_val, [], [0])
      else:
        elems = [vector.extract(thread_val, [], [i]) for i in range(vec_len)]
        thread_val = functools.reduce(arith.ori, elems)
    i32 = ir.IntegerType.get_signless(32)
    mask = arith.constant(i32, 0xFFFFFFFF)
    warp_val = nvvm.vote_sync(mask, thread_val, "any")
    return mgpu.FragmentedArray.splat(warp_val, (), is_signed=False)

  return _warp_any(x)


def safe_downcast(
    arr: jax.Array, target_dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Clips the array to the target dtype's range before casting to prevent infinities."""
  if arr.dtype == target_dtype:
    return arr
  finfo = jnp.finfo(target_dtype)
  return jnp.clip(arr, finfo.min, finfo.max).astype(target_dtype)


def ptxas_schedule_barrier():
  """Prevents ptxas from reordering barriers or WGMMA waits across this point."""
  per_wg_bool = plgpu.ShapeDtypeStruct((), jnp.bool_, plgpu.Layout.WG_SPLAT)  # pyrefly: ignore[bad-argument-type]

  @plgpu.inline_mgpu(return_type=per_wg_bool)
  def _never(_):
    i32 = ir.IntegerType.get_signless(32)
    ctaid = mgpu.utils.inline_ptx(
        "mov.u32 $0, %ctaid.x;", result_types=i32, has_side_effects=True
    )
    pred = arith.cmpi(arith.CmpIPredicate.eq, ctaid, arith.constant(i32, -1))
    return mgpu.FragmentedArray.splat(pred, (), is_signed=False)

  @plgpu.inline_mgpu()
  def _wg_sync(_):
    mgpu.warpgroup_barrier()

  jax.lax.while_loop(lambda _: _never(), lambda _: _wg_sync(), None)


@plgpu.inline_mgpu()
def commit_cp_async_group(_):
  """Commits an empty `cp.async` group to keep wait_group counts constant."""
  nvvm.cp_async_commit_group()


def cp_async_gmem_to_smem(src, dst, swizzle: int | None = None):
  """Issues a 2D tiled `cp.async` from any strided GMEM slice into SMEM.

  SMEM scratch refs no longer carry their tiling/swizzle in `dst.transforms`,
  so the swizzle must be supplied to match the allocation. A mismatch raises a
  "Transform mismatch" error during lowering.

  Args:
    src: The GMEM source ref (2D, contiguous minor dimension).
    dst: The SMEM destination ref, allocated with
      `mosaic_gpu.tiled_swizzled_smem` (default `tiling_prefix`).
    swizzle: The swizzle used for the `dst` allocation. Defaults to
      `tiled_swizzled_smem`'s default; pass it when the allocation overrides it.
  """
  elem_bits = mgpu_lib.num_bits(dst.dtype)
  if swizzle is None:
    swizzle = plgpu.find_swizzle(dst.shape[-1] * elem_bits)
  tiling = (8, 8 * swizzle // elem_bits)
  src_kw: dict[str, Any] = (
      {"write": False} if hasattr(plgpu.RefType, "write") else {}
  )
  dst_kw: dict[str, Any] = (
      {"read": False} if hasattr(plgpu.RefType, "read") else {}
  )
  src_ty = plgpu.RefType(**src_kw)
  dst_ty = plgpu.RefType(
      transforms=(
          plgpu.TilingTransform(tiling),
          plgpu.SwizzleTransform(swizzle),
      ),
      **dst_kw,
  )

  @plgpu.inline_mgpu(arg_types=(src_ty, dst_ty))
  def _copy(_, gmem_view, smem_view):
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    gmem_ref_ty = ir.MemRefType(gmem_view.type)
    smem_ref_ty = ir.MemRefType(smem_view.type)
    if gmem_ref_ty.rank != 2:
      raise NotImplementedError(f"Expected 2D GMEM view, got {gmem_ref_ty}")
    element_type = gmem_ref_ty.element_type
    element_bitwidth = mgpu.bitwidth(element_type)
    if element_bitwidth < 8:
      raise NotImplementedError(
          f"Sub-byte cp.async unsupported: {element_type}"
      )
    is_f8 = (
        isinstance(element_type, ir.FloatType)
        and ir.FloatType(element_type).width == 8
    )
    gep_type = ir.IntegerType.get_signless(8) if is_f8 else element_type
    gmem_strides, _ = gmem_ref_ty.get_strides_and_offset()
    if gmem_strides[-1] != 1:
      raise NotImplementedError(
          f"Expected contiguous minor GMEM stride, got {gmem_strides}"
      )
    layout = mgpu.fragmented_array.tiled_copy_smem_gmem_layout(
        *smem_ref_ty.shape[-4:-2], swizzle, element_bitwidth  # pyrefly: ignore[bad-argument-count]
    )
    dst_tiled_strides = [
        arith.constant(i32, s)
        for s in layout.tiling.tile_strides(tuple(gmem_strides))[
            gmem_ref_ty.rank :
        ]
    ]
    lane_offset = mgpu.utils.dyn_dot(layout.lane_indices(), dst_tiled_strides)
    warp_offset = mgpu.utils.dyn_dot(layout.warp_indices(), dst_tiled_strides)
    dyn_offset = arith.extui(i64, arith.addi(lane_offset, warp_offset))
    transfers = mgpu.FragmentedArray.transfer_tiled(
        smem_view, swizzle, layout, tuple(gmem_ref_ty.shape), optimized=False
    )
    gmem_base_ptr = mgpu.utils.getelementptr(
        mgpu.utils.memref_ptr(gmem_view), [dyn_offset], gep_type
    )
    gmem_base_ptr = llvm.addrspacecast(
        llvm.PointerType.get(address_space=1), gmem_base_ptr
    )
    bytes_per_transfer = layout.vector_length * element_bitwidth // 8
    cache_modifier = (
        nvvm.LoadCacheModifierKind.CG
        if bytes_per_transfer == 16
        else nvvm.LoadCacheModifierKind.CA
    )
    for _, _, get_base_idx, smem_ptr in transfers:
      constant_offset = sum(
          i * s for i, s in zip(get_base_idx(), gmem_strides, strict=True)
      )
      gmem_ptr = mgpu.utils.getelementptr(
          gmem_base_ptr, [constant_offset], gep_type
      )
      nvvm.cp_async_shared_global(
          smem_ptr, gmem_ptr, bytes_per_transfer, cache_modifier
      )
    nvvm.cp_async_commit_group()

  _copy(src, dst)
