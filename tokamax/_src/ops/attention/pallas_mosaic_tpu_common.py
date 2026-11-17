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
"""Common utilities for native Pallas Mosaic TPU FlashAttention."""

import dataclasses
import enum
import math
from typing import Any, Final, Literal

import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import qwix
from tokamax._src import precision as precision_lib
from tokamax._src import quantization
from tokamax._src import shape as shape_lib
from tokamax._src.ops.attention import base

NUM_SUBLANES: Final[int] = 8
NUM_LANES: Final[int] = 128
SUBLANE_ROWS: Final[int] = 32
MASK_VALUE: Final[float] = -1e30
LOG2E: Final[float] = math.log2(math.e)
LN2: Final[float] = math.log(2.0)
MASK_VALUE_LOG2: Final[float] = MASK_VALUE * LOG2E

FLAG_INIT: Final[int] = 1
FLAG_WRITE: Final[int] = 2
FLAG_FULL: Final[int] = 4
FLAG_EMPTY: Final[int] = 8
FLAG_NOOP: Final[int] = 16

SUPPORTED_DTYPES: Final[frozenset[jnp.dtype]] = frozenset({
    jnp.dtype(jnp.float32),
    jnp.dtype(jnp.bfloat16),
    jnp.dtype(jnp.float16),
})
SUPPORTED_QTYPES: Final[frozenset[jnp.dtype]] = frozenset({
    jnp.dtype(jnp.int8),
    jnp.dtype(jnp.int4),
})


class QKVLayout(enum.IntEnum):
  """Physical memory layout for Q, K, V tensors entering `pallas_call`.

  IntEnum values 1 and 2 match checked-in autotuning JSON caches.
  """

  HEAD_DIM_MINOR = 1  # (B, H, seq_pad, head_dim_pad)
  SEQ_MINOR = 2  # (B, H, head_dim_pad, seq_pad)


def align_up(x: int, multiple: int) -> int:
  """Rounds positive integer `x` up to the next multiple of `multiple`."""
  return ((x + multiple - 1) // multiple) * multiple


def pick_div(n: int, cands: tuple[int, ...], limit: int = 1 << 30) -> int:
  """Returns the first divisor of `n` in `cands` not exceeding `limit`."""
  return next((c for c in cands if c <= limit and n % c == 0), NUM_LANES)


def pick_tile(seq_pad: int, target: int) -> int:
  """Returns a tile size up to `target` for a lane-aligned `seq_pad`."""
  if seq_pad <= target:
    return seq_pad
  div = pick_div(seq_pad, (2048, 1024, 512, 256, 128), target)
  if div >= 256 or seq_pad < 1280:
    return div
  return min(target, 1024 if seq_pad >= 4096 else 512)


def max_block_b(
    *,
    bq: int,
    bkv: int,
    bkv_c: int,
    max_d: int,
    vmem_bytes: int,
    is_vjp: bool = False,
) -> int:
  """Returns the safe upper bound on `block_b` for a tile config."""
  num_sub = max(1, bkv // bkv_c)
  med_vmem = vmem_bytes >= 60 * 1024 * 1024
  has_30m = (not is_vjp) and vmem_bytes >= 30 * 1024 * 1024
  small_d_med = max_d <= 64 and med_vmem
  unroll_num = 16 if small_d_med else (8 if (is_vjp or not med_vmem) else 14)
  max_unroll = max(1, unroll_num // num_sub)
  if bq * bkv >= 1024 * 1024:
    max_tile = 2
  elif (bq * bkv if is_vjp else bq * bkv_c) >= 768 * 768:
    max_tile = 4 if med_vmem else 2
  elif bq * bkv_c >= 512 * 512:
    max_tile = 8 if small_d_med else (4 if (med_vmem or has_30m) else 2)
  else:
    max_tile = (
        16
        if small_d_med
        else (8 if (med_vmem or has_30m) else (2 if is_vjp else 4))
    )
  return min(max_unroll, max_tile)


def clamp_tiling(
    *,
    bq: int,
    bkv: int,
    bkv_c: int,
    block_b: int,
    b_total: int,
    folded_q_len: int,
    orig_kv_len: int,
    max_d: int,
    vmem_bytes: int,
    fits_fn: Any,
    is_vjp: bool = False,
    keep_512_long: bool = False,
) -> tuple[int, int, int, int, int]:
  """Clamps `(bq, bkv, bkv_c, block_b, eff_stages)` to sequence & VMEM."""
  bb = max(1, block_b if b_total % block_b == 0 else math.gcd(b_total, block_b))
  q_nat = max(NUM_LANES, align_up(folded_q_len, NUM_LANES))
  kv_nat = max(NUM_LANES, align_up(orig_kv_len, NUM_LANES))
  if not (keep_512_long and bq == 512 and folded_q_len >= 1280):
    bq = min(bq, q_nat)
  bq = max(NUM_LANES, align_up(bq, NUM_LANES))
  if not (keep_512_long and bkv == 512 and orig_kv_len >= 1280):
    bkv = min(bkv, kv_nat)
  bkv = max(NUM_LANES, align_up(bkv, NUM_LANES))
  bkv_c = max(NUM_LANES, (min(bkv_c, bkv) // NUM_LANES) * NUM_LANES)
  while bkv % bkv_c != 0 and bkv_c > NUM_LANES:
    bkv_c -= NUM_LANES

  def _step_bb(cur_bb: int) -> int:
    cur_bb -= 1
    while cur_bb > 1 and b_total % cur_bb != 0:
      cur_bb -= 1
    return cur_bb

  if bb > 1:
    bb_cap = max_block_b(
        bq=bq,
        bkv=bkv,
        bkv_c=bkv_c,
        max_d=max_d,
        vmem_bytes=vmem_bytes,
        is_vjp=is_vjp,
    )
    while bb > bb_cap:
      bb = _step_bb(bb)

  eff_stages = 2
  while bb > 1 and not fits_fn(bq, bkv, bkv_c, bb, eff_stages):
    bb = _step_bb(bb)
  while bq > NUM_LANES and not fits_fn(bq, bkv, bkv_c, bb, eff_stages):
    bq = max(NUM_LANES, (bq // 2 // NUM_LANES) * NUM_LANES)
  if not is_vjp and not fits_fn(bq, bkv, bkv_c, bb, eff_stages):
    eff_stages = 1
  while bkv > NUM_LANES and not fits_fn(bq, bkv, bkv_c, bb, eff_stages):
    bkv = max(NUM_LANES, (bkv // 2 // NUM_LANES) * NUM_LANES)
    bkv_c = min(bkv_c, bkv)
    while bkv % bkv_c != 0 and bkv_c > NUM_LANES:
      bkv_c -= NUM_LANES
  return bq, bkv, bkv_c, bb, eff_stages


def elem_bytes(dtype: Any) -> int:
  """Returns per-element byte size (treating `int4` conservatively as 1)."""
  dt = jnp.dtype(dtype)
  return 1 if dt == jnp.int4 else max(1, dt.itemsize)


def kernel_elem_bytes(dtype: Any) -> int:
  """Returns in-kernel element size (`float16` is upcast to `float32`)."""
  dt = jnp.dtype(dtype)
  return 4 if dt == jnp.float16 else elem_bytes(dt)


def upcast_f16_if_needed(x: Any) -> Any:
  """Upcasts `float16` arrays (or `QArray` scales) to `float32`."""
  if x is None:
    return None
  if isinstance(x, quantization.AsQArray):
    x = quantization.as_array_or_qarray(x)
  if isinstance(x, qwix.QArray):
    if jnp.dtype(x.scale.dtype) == jnp.float16:
      return dataclasses.replace(x, scale=x.scale.astype(jnp.float32))
    return x
  return x.astype(jnp.float32) if jnp.dtype(x.dtype) == jnp.float16 else x


def should_swap_seq_dim_to_minor(seq_len: int, head_dim: int) -> bool:
  """Returns True when swapping `seq_len` to minor saves XLA 128-lane pad."""
  return head_dim * align_up(seq_len, NUM_LANES) < seq_len * align_up(
      head_dim, NUM_LANES
  )


def _unwrap_tracer_chain(leaf: Any) -> tuple[bool, Any]:
  """Walks JAX tracer wrappers, returning `(has_batch_tracer, innermost)`."""
  is_batched = False
  cur: Any = leaf
  for _ in range(8):
    if not isinstance(cur, jax.Array):
      break
    if "Batch" in type(cur).__name__:
      is_batched = True
    nxt = getattr(cur, "val", None)
    if nxt is None:
      nxt = getattr(cur, "primal", None)
    if nxt is None or nxt is cur or not hasattr(nxt, "shape"):
      break
    cur = nxt
  return is_batched, cur


def is_batch_traced(x: Any) -> bool:
  """Returns True if any leaf in `x` is a JAX `vmap` BatchTracer."""
  return any(_unwrap_tracer_chain(leaf)[0] for leaf in jax.tree.leaves(x))


def outer_vmap_factor(x: Any) -> int:
  """Returns the product of outer `jax.vmap` axis sizes across leaves in `x`."""
  factor = 1
  for leaf in jax.tree.leaves(x):
    if not isinstance(leaf, jax.Array):
      continue
    base_size = max(1, math.prod(leaf.shape))
    _, cur = _unwrap_tracer_chain(leaf)
    try:
      outer_size = math.prod(int(d) for d in cur.shape)
      factor = max(factor, outer_size // base_size)
    except (TypeError, ValueError):
      pass
  return factor


def is_quantized(x: Any) -> bool:
  """Returns True if `x` is a `qwix.QArray` or `quantization.AsQArray`."""
  return isinstance(x, (qwix.QArray, quantization.AsQArray))


@dataclasses.dataclass(frozen=True, slots=True)
class TpuSpec:
  """Hardware characteristics per TensorCore / JAX TPU device."""

  generation: int
  num_cores: int
  mxu_column_size: int
  vmem_capacity_bytes: int
  sublane_tiling_16bit: int
  hbm_capacity_bytes: int = 16 * 1024**3

  @property
  def vmem_bytes(self) -> int:
    return self.vmem_capacity_bytes

  @property
  def hbm_bytes(self) -> int:
    return self.hbm_capacity_bytes * self.num_cores


def get_tpu_spec() -> TpuSpec:
  """Queries Pallas TPU hardware metadata with safe fallbacks."""
  try:
    info = pltpu.get_tpu_info()
    gen = int(info.generation)
    sublane_16b = 16 if gen >= 7 else 8
    try:
      sublane_16b = int(info.get_sublane_tiling(jnp.dtype(jnp.bfloat16)))
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    hbm_cap = int(getattr(info, "hbm_capacity_bytes", 0)) or (32 * 1024**3)
    return TpuSpec(
        generation=gen,
        num_cores=int(info.num_cores),
        mxu_column_size=int(info.mxu_column_size),
        vmem_capacity_bytes=int(info.vmem_capacity_bytes),
        sublane_tiling_16bit=sublane_16b,
        hbm_capacity_bytes=hbm_cap,
    )
  except Exception:  # pylint: disable=broad-exception-caught
    return TpuSpec(
        generation=6,
        num_cores=1,
        mxu_column_size=256,
        vmem_capacity_bytes=64 * 1024 * 1024,
        sublane_tiling_16bit=8,
        hbm_capacity_bytes=32 * 1024**3,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class DotSpec:
  """Resolved Pallas Mosaic TPU `dot_general` operand dtype and precision."""

  preset: jax.lax.DotAlgorithmPreset
  operand_dtype: jnp.dtype
  lax_precision: jax.lax.Precision


def resolve_dot_spec(
    lhs_dtype: jax.typing.DTypeLike,
    rhs_dtype: jax.typing.DTypeLike,
    prec: base.CanonicalPrecision,
) -> DotSpec:
  """Maps `(lhs_dtype, rhs_dtype, CanonicalPrecision)` to Mosaic `DotSpec`."""
  if isinstance(prec, jax.lax.DotAlgorithm):
    raise NotImplementedError(
        "Custom `DotAlgorithm` is not supported on Mosaic TPU."
    )
  preset = precision_lib.to_dot_algorithm_preset(lhs_dtype, rhs_dtype, prec)
  dot_preset = jax.lax.DotAlgorithmPreset
  match preset:
    case dot_preset.BF16_BF16_F32:
      return DotSpec(preset, jnp.dtype(jnp.bfloat16), jax.lax.Precision.DEFAULT)
    case dot_preset.F16_F16_F32 | dot_preset.BF16_BF16_F32_X3:
      return DotSpec(preset, jnp.dtype(jnp.float32), jax.lax.Precision.HIGH)
    case (
        dot_preset.BF16_BF16_F32_X6
        | dot_preset.BF16_BF16_F32_X9
        | dot_preset.F32_F32_F32
    ):
      return DotSpec(preset, jnp.dtype(jnp.float32), jax.lax.Precision.HIGHEST)
    case _:
      raise NotImplementedError(
          f"DotAlgorithmPreset {preset} is not supported on Mosaic TPU."
      )


def cast_dot_operand(x: jax.Array, spec: DotSpec) -> jax.Array:
  """Casts VREG tile `x` to `spec.operand_dtype`."""
  return x if x.dtype == spec.operand_dtype else x.astype(spec.operand_dtype)


def tile_q_col(col_128: jax.Array, width: int) -> jax.Array:
  """Tiles a lane-replicated `(bq, 128)` VREG vector to `(bq, width)`."""
  if width == NUM_LANES:
    return col_128
  if width < NUM_LANES:
    return col_128[:, :width]
  reps = (width + NUM_LANES - 1) // NUM_LANES
  tiled = jnp.tile(col_128, (1, reps))
  return tiled if reps * NUM_LANES == width else tiled[:, :width]


def tile_row_seq_minor(row_128: jax.Array, d_pad: int) -> jax.Array:
  """Transposes `(bq, 128)` row vector to `(d_pad, bq)` for seq-minor tiles."""
  rt = row_128.T
  if d_pad == NUM_LANES:
    return rt
  if d_pad < NUM_LANES:
    return rt[:d_pad, :]
  reps = (d_pad + NUM_LANES - 1) // NUM_LANES
  tiled = jnp.tile(rt, (reps, 1))
  return tiled if reps * NUM_LANES == d_pad else tiled[:d_pad, :]


def resolve_qarray(
    x: jax.Array | qwix.QArray | quantization.AsQArray,
    name: str,
) -> jax.Array | qwix.QArray:
  """Materializes `AsQArray -> QArray` and enforces `zero_point is None`."""
  y = quantization.as_array_or_qarray(x)
  if isinstance(y, qwix.QArray):
    if y.zero_point is not None:
      raise NotImplementedError(
          f"`{name}` QArray with non-None `zero_point` is not supported on"
          " Mosaic TPU."
      )
    qtype = jnp.dtype(y.qtype if y.qtype is not None else y.qvalue.dtype)
    if (
        qtype not in SUPPORTED_QTYPES
        or jnp.dtype(y.qvalue.dtype) not in SUPPORTED_QTYPES
    ):
      raise NotImplementedError(
          f"`{name}` QArray qtype {qtype} is not supported on Mosaic TPU"
          " (expected int8 or int4)."
      )
    if jnp.dtype(y.scale.dtype) not in SUPPORTED_DTYPES:
      raise NotImplementedError(
          f"`{name}` QArray scale dtype {y.scale.dtype} is not supported."
      )
  return y


def _validate_single_operand(x: Any, name: str) -> None:
  """Validates dtype and quantization properties of `q`, `k`, or `v`."""
  if isinstance(x, (qwix.QArray, quantization.AsQArray)):
    resolve_qarray(x, name)
  elif jnp.dtype(x.dtype) not in SUPPORTED_DTYPES:
    raise NotImplementedError(
        f"`{name}` dtype {x.dtype} is not supported on Mosaic TPU"
        " (only float16, bfloat16, and float32 are supported)."
    )


def head_dim_minor_pad(head_dim: int) -> int:
  """Returns the HBM head_dim for an unquantized `HEAD_DIM_MINOR` operand.

  Sizes up to 64 pad to 64 and multiples of 64 are kept as is (the block spans
  the full head_dim); other sizes are padded to a multiple of `NUM_LANES`.
  """
  if head_dim <= 64:
    return 64
  if head_dim % 64 == 0:
    return head_dim
  return align_up(head_dim, NUM_LANES)


def seq_minor_eligibility(
    *,
    orig_d_qk: int,
    orig_d_out: int,
    tpu_spec: TpuSpec,
    normalize_output: bool = True,
    q_quant: bool = False,
    k_quant: bool = False,
    v_quant: bool = False,
) -> tuple[bool, bool, bool, bool]:
  """Returns `(can_unpad_sm_qk, can_unpad_sm_vo, can_sm_q, can_sm_v)`."""
  sublane_align = max(16, tpu_spec.sublane_tiling_16bit)
  can_unpad_sm_qk = (
      normalize_output
      and (
          orig_d_qk <= 64
          or (orig_d_qk > NUM_LANES and orig_d_qk % NUM_LANES != 0)
      )
      and orig_d_qk % sublane_align == 0
      and not q_quant
      and not k_quant
  )
  can_unpad_sm_vo = (
      normalize_output
      and orig_d_out <= 64
      and orig_d_out % sublane_align == 0
      and not v_quant
  )
  can_sm_q = normalize_output and orig_d_qk % NUM_LANES == 0 and not q_quant
  can_sm_v = normalize_output and orig_d_out % NUM_LANES == 0 and not v_quant
  return can_unpad_sm_qk, can_unpad_sm_vo, can_sm_q, can_sm_v


def resolve_fwd_d_pad(
    q: Any,
    k: Any,
    v: Any,
    *,
    orig_d_qk: int,
    orig_d_out: int,
    eff_group_size: int,
    q_layout: QKVLayout,
    k_layout: QKVLayout,
    v_layout: QKVLayout,
    tpu_spec: TpuSpec,
    normalize_output: bool = True,
) -> tuple[bool, bool, int, int]:
  """Returns `(can_unpad_qk_seq_minor, out_seq_minor, d_qk_pad, d_out_pad)`."""
  sublane_align = max(16, tpu_spec.sublane_tiling_16bit)
  can_unpad_qk_seq_minor = (
      normalize_output
      and q_layout == QKVLayout.SEQ_MINOR
      and k_layout == QKVLayout.SEQ_MINOR
      and not is_quantized(q)
      and not is_quantized(k)
      and eff_group_size == 1
  )
  out_seq_minor = (
      normalize_output
      and v_layout == QKVLayout.SEQ_MINOR
      and not is_quantized(v)
      and eff_group_size == 1
      and orig_d_out < NUM_LANES
      and align_up(orig_d_out, sublane_align) <= NUM_LANES
  )
  if can_unpad_qk_seq_minor:
    d_qk_pad = align_up(orig_d_qk, sublane_align)
  elif is_quantized(q) or is_quantized(k):
    d_qk_pad = align_up(orig_d_qk, NUM_LANES)
  else:
    d_qk_pad = head_dim_minor_pad(orig_d_qk)
  if out_seq_minor:
    d_out_pad = align_up(orig_d_out, sublane_align)
  elif is_quantized(v):
    d_out_pad = align_up(orig_d_out, NUM_LANES)
  else:
    d_out_pad = head_dim_minor_pad(orig_d_out)
  return can_unpad_qk_seq_minor, out_seq_minor, d_qk_pad, d_out_pad


def resolve_vjp_layouts_and_d_pad(
    *,
    orig_d_qk: int,
    orig_d_out: int,
    eff_group_size: int,
    q_layout: QKVLayout,
    k_layout: QKVLayout,
    v_layout: QKVLayout,
    tpu_spec: TpuSpec,
) -> tuple[QKVLayout, QKVLayout, QKVLayout, int, int]:
  """Returns `(q_layout, k_layout, v_layout, d_qk_pad, d_out_pad)` for VJP."""
  if eff_group_size > 1:
    q_layout = QKVLayout.HEAD_DIM_MINOR
    k_layout = QKVLayout.HEAD_DIM_MINOR
    v_layout = QKVLayout.HEAD_DIM_MINOR
  sublane_align = max(16, tpu_spec.sublane_tiling_16bit)
  sm_qk = q_layout == QKVLayout.SEQ_MINOR and k_layout == QKVLayout.SEQ_MINOR
  sm_vo = v_layout == QKVLayout.SEQ_MINOR
  d_qk_pad = (
      align_up(orig_d_qk, sublane_align)
      if sm_qk
      else head_dim_minor_pad(orig_d_qk)
  )
  d_out_pad = (
      align_up(orig_d_out, sublane_align)
      if sm_vo
      else head_dim_minor_pad(orig_d_out)
  )
  return q_layout, k_layout, v_layout, d_qk_pad, d_out_pad


def validate_inputs(
    q: Any,
    k: Any,
    v: Any,
    *,
    bias: Any,
    logits_dtype: jax.typing.DTypeLike,
    dropout_mask: Any,
    dropout_rate: float | jax.Array | jax.ShapeDtypeStruct,
    paging_info: base.PagingInfo | None,
    mask: base.Mask,
    q_indices: Any,
    k_indices: Any,
) -> None:
  """Validates inputs and raises `NotImplementedError` or `ValueError`."""
  if paging_info is not None:
    raise NotImplementedError("Paged attention is not supported on Mosaic TPU.")
  if dropout_mask is not None or (
      isinstance(dropout_rate, (jax.Array, jax.ShapeDtypeStruct))
      or float(dropout_rate) != 0.0
  ):
    raise NotImplementedError("Dropout is not supported on Mosaic TPU.")

  _validate_single_operand(q, "q")
  _validate_single_operand(k, "k")
  _validate_single_operand(v, "v")

  if jnp.dtype(logits_dtype) != jnp.float32:
    raise NotImplementedError(
        f"`logits_dtype` {logits_dtype} is not supported on Mosaic TPU"
        " (only float32 is supported)."
    )
  if bias is not None:
    bias_dt = jnp.dtype(bias.dtype)
    if not jnp.issubdtype(bias_dt, jnp.floating):
      raise ValueError(f"Expected floating-point `bias`, got dtype={bias_dt}.")
    if bias_dt not in SUPPORTED_DTYPES:
      raise NotImplementedError(
          f"`bias` dtype {bias.dtype} is not supported on Mosaic TPU."
      )

  if q.ndim < 3 or k.ndim != q.ndim or v.ndim != q.ndim:
    raise ValueError(
        f"Expected `q`, `k`, `v` to have matching rank >= 3; got {q.shape=},"
        f" {k.shape=}, {v.shape=}."
    )
  if q.shape[:-3] != k.shape[:-3] or q.shape[:-3] != v.shape[:-3]:
    raise ValueError(
        f"Expected `q`, `k`, `v` batch dims to match; got {q.shape[:-3]},"
        f" {k.shape[:-3]}, {v.shape[:-3]}."
    )

  seq_q, num_q_heads, head_dim = q.shape[-3:]
  seq_kv, num_kv_heads, head_dim_k = k.shape[-3:]
  seq_v, num_v_heads, _ = v.shape[-3:]
  if seq_kv != seq_v or num_kv_heads != num_v_heads:
    raise ValueError(
        f"`k` and `v` seq/head shapes must match; got {k.shape=} vs {v.shape=}."
    )
  if head_dim != head_dim_k:
    raise ValueError(
        f"`q` and `k` head_dim must match; got {head_dim} vs {head_dim_k}."
    )
  if seq_q <= 0 or seq_kv <= 0:
    raise ValueError(
        f"Sequence lengths must be positive; got {seq_q=}, {seq_kv=}."
    )
  if num_q_heads <= 0 or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"`num_q_heads` ({num_q_heads}) must be a positive multiple of"
        f" `num_kv_heads` ({num_kv_heads})."
    )

  def _can_bcast(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    try:
      return jnp.broadcast_shapes(shape, target) == target
    except ValueError:
      return False

  attn_shape = (*q.shape[:-3], num_q_heads, seq_q, seq_kv)
  for aux, aux_name in ((bias, "bias"), (mask.bool_mask, "mask.bool_mask")):
    if aux is not None and not _can_bcast(aux.shape, attn_shape):
      raise ValueError(
          f"`{aux_name}` shape {aux.shape} cannot broadcast to {attn_shape}."
      )

  if mask.causal_mask is not None:
    for cm_v, cm_n in (
        (mask.causal_mask.offset, "mask.causal_mask.offset"),
        (mask.causal_mask.window_size, "mask.causal_mask.window_size"),
    ):
      cm_shape = getattr(cm_v, "shape", None)
      if cm_shape and not _can_bcast(cm_shape, q.shape[:-3]):
        raise ValueError(
            f"`{cm_n}` shape {cm_shape} cannot broadcast to {q.shape[:-3]}."
        )

  q_1d_shape = (*q.shape[:-3], num_q_heads, seq_q)
  q_1d_kv = (*q.shape[:-3], num_kv_heads, seq_q)
  if q_indices is not None and not _can_bcast(q_indices.shape, q_1d_shape):
    raise ValueError(
        f"`q_indices` shape {q_indices.shape} cannot broadcast to {q_1d_shape}."
    )
  for bnd, bnd_name in (
      (mask.k_start, "mask.k_start"),
      (mask.k_end, "mask.k_end"),
  ):
    if bnd is not None and not (
        _can_bcast(bnd.shape, q_1d_kv) or _can_bcast(bnd.shape, q_1d_shape)
    ):
      raise ValueError(
          f"`{bnd_name}` shape {bnd.shape} cannot broadcast to"
          f" {q_1d_kv} or {q_1d_shape}."
      )

  kv_qhead_1d = (*k.shape[:-3], num_q_heads, seq_kv)
  kv_1d_kv = (*k.shape[:-3], num_kv_heads, seq_kv)
  for bnd, bnd_name in (
      (mask.q_start, "mask.q_start"),
      (mask.q_end, "mask.q_end"),
      (k_indices, "k_indices"),
  ):
    if bnd is not None and not (
        _can_bcast(bnd.shape, kv_1d_kv) or _can_bcast(bnd.shape, kv_qhead_1d)
    ):
      raise ValueError(
          f"`{bnd_name}` shape {bnd.shape} cannot broadcast to"
          f" {kv_1d_kv} or {kv_qhead_1d}."
      )


def _collapse_leading_batch(
    x: jax.Array,
    target_batch_dims: tuple[int, ...],
    tail_ndim: int,
    *,
    allow_b_bcast: bool = True,
) -> tuple[jax.Array, int, bool]:
  """Collapses leading batch dims into `(1, *tail)` or `(b_total, *tail)`."""
  b_total = max(1, math.prod(target_batch_dims))
  target_rank = len(target_batch_dims) + tail_ndim
  if x.ndim < target_rank:
    x = x.reshape((1,) * (target_rank - x.ndim) + x.shape)
  lead, tail = x.shape[:-tail_ndim], x.shape[-tail_ndim:]
  if not target_batch_dims or (allow_b_bcast and all(d == 1 for d in lead)):
    return x.reshape(1, *tail), 1, b_total > 1
  if lead != target_batch_dims:
    with shape_lib.upcast_broadcast():
      x = jnp.broadcast_to(x, (*target_batch_dims, *tail))
  return x.reshape(b_total, *tail), b_total, False


def is_b_bcast(x: Any, b_total: int, tail_ndim: int) -> bool:
  """Returns whether `x` broadcasts across the flattened batch axis."""
  if x is None or b_total <= 1:
    return False
  if hasattr(x, "qvalue") and hasattr(x, "scale"):
    return is_b_bcast(x.qvalue, b_total, tail_ndim) and is_b_bcast(
        x.scale, b_total, tail_ndim
    )
  shape = x.shape
  return len(shape) <= tail_ndim or all(d == 1 for d in shape[:-tail_ndim])


def is_2d_aux(aux: Any, eff_group_size: int = 1) -> bool:
  """Returns True when `prepare_aux_2d` classifies `aux` as `'matrix'` mode."""
  if aux is None or getattr(aux, "ndim", 0) < 2 or aux.shape[-1] <= 1:
    return False
  if aux.shape[-2] > 1:
    return True
  h_dim = aux.shape[-3] if aux.ndim >= 3 else 1
  return eff_group_size > 1 and h_dim > 1


def can_fold_gqa(
    group_size: int,
    *,
    num_kv_heads: int,
    mask: base.Mask,
    k_indices: Any,
    orig_q_len: int = 0,
    bias: Any = None,
) -> bool:
  """Returns True when `(T_q, G)` can be folded into `T_q * G` sequence rows."""
  if group_size <= 1 or (group_size & (group_size - 1)) != 0:
    return False
  for bnd in (mask.q_start, mask.q_end, k_indices):
    if bnd is not None and getattr(bnd, "ndim", 0) >= 2:
      if bnd.shape[-2] not in (1, num_kv_heads):
        return False
  if orig_q_len > 0:
    bias_el = (
        kernel_elem_bytes(bias.dtype)
        if bias is not None and hasattr(bias, "dtype")
        else 2
    )
    q_fold_pad = align_up(orig_q_len * group_size, 1024)
    for aux, aux_el in ((bias, bias_el), (mask.bool_mask, 1)):
      if aux is None or getattr(aux, "ndim", 0) < 2 or aux.shape[-1] <= 1:
        continue
      t_q = aux.shape[-2]
      h_dim = aux.shape[-3] if aux.ndim >= 3 else 1
      kv_pad_ub = align_up(aux.shape[-1], 1024)
      if h_dim > 1 and t_q == 1:
        if (
            orig_q_len > 1
            or num_kv_heads * q_fold_pad * kv_pad_ub * aux_el > 64 * 1024**2
        ):
          return False
      if h_dim == 1 and t_q > 1:
        if q_fold_pad * kv_pad_ub * aux_el > 64 * 1024**2:
          return False
  return True


def repeat_kv_heads(x: Any, repeats: int) -> Any:
  """Repeats KV heads of an Array or QArray by `repeats` along axis `-2`."""
  if repeats <= 1:
    return x
  y = quantization.as_array_or_qarray(x)
  with shape_lib.upcast_broadcast():
    if isinstance(y, qwix.QArray):
      qv = jnp.repeat(y.qvalue, repeats, axis=-2)
      sc = (
          y.scale
          if y.scale.shape[-2] == 1
          else jnp.repeat(y.scale, repeats, axis=-2)
      )
      return dataclasses.replace(y, qvalue=qv, scale=sc)
    return jnp.repeat(y, repeats, axis=-2)


# ---------------------------------------------------------------------------
# Shared batch-chunking helpers for large-batch HBM control.
# ---------------------------------------------------------------------------


def choose_batch_chunk(
    *,
    b_total: int,
    block_b: int,
    est_bytes: int,
    max_buf_bytes: int,
    scan_cap: int,
    chunk_budget: int,
    dma_limit: int,
) -> tuple[int, int, int, int] | None:
  """Returns `(b_chunk, num_chunks, pad_b, eff_bb)` if chunking is needed."""
  if b_total <= 1 or (est_bytes <= scan_cap and max_buf_bytes <= dma_limit):
    return None
  eff_bb = block_b if b_total % block_b == 0 else 1
  min_div = max(1, eff_bb)
  raw_target = min(
      b_total,
      (b_total * chunk_budget) // max(1, est_bytes),
      (b_total * dma_limit) // max(1, max_buf_bytes),
  )
  if raw_target < min_div:
    eff_bb = min_div = 1
  target = max(min_div, min(b_total // 2, raw_target))
  b_chunk = target
  min_search = max(min_div, target // 2)
  while b_chunk > min_search and (
      b_total % b_chunk != 0 or b_chunk % min_div != 0
  ):
    b_chunk -= 1
  if b_total % b_chunk != 0:
    b_chunk = max(min_div, (target // min_div) * min_div)
  num_chunks = (b_total + b_chunk - 1) // b_chunk
  pad_b = num_chunks * b_chunk - b_total
  return b_chunk, num_chunks, pad_b, eff_bb


def flatten_batch_leaf(
    x: Any,
    batch_dims: tuple[int, ...],
    tail_rank: int,
    b_total: int,
    pad_b: int,
    pad_val: float | int = 0,
) -> tuple[Any, bool]:
  """Flattens leading batch dims to `(1, *tail)` or `(b_total + pad_b, ...)`."""
  if hasattr(x, "qvalue") and hasattr(x, "scale"):
    qv_f, qv_bc = flatten_batch_leaf(
        x.qvalue, batch_dims, tail_rank, b_total, pad_b, pad_val=0
    )
    sc_f, sc_bc = flatten_batch_leaf(
        x.scale, batch_dims, tail_rank, b_total, pad_b, pad_val=1.0
    )
    return ("qarray", qv_f, qv_bc, sc_f, sc_bc, x.qtype), (qv_bc and sc_bc)
  if x is None or not isinstance(x, jax.Array):
    return x, True
  target_rank = len(batch_dims) + tail_rank
  if x.ndim < target_rank:
    x = x.reshape((1,) * (target_rank - x.ndim) + x.shape)
  lead, tail = x.shape[: len(batch_dims)], x.shape[len(batch_dims) :]
  if not batch_dims or all(d == 1 for d in lead):
    return x.reshape(1, *tail), True
  if lead != batch_dims:
    with shape_lib.upcast_broadcast():
      x = jnp.broadcast_to(x, (*batch_dims, *tail))
  x_flat = x.reshape(b_total, *tail)
  if pad_b > 0:
    pad_arr = (
        jnp.zeros((pad_b, *tail), dtype=x_flat.dtype)
        if pad_val == 0
        else jnp.full((pad_b, *tail), pad_val, dtype=x_flat.dtype)
    )
    x_flat = jnp.concatenate([x_flat, pad_arr], axis=0)
  return x_flat, False


def slice_batch_leaf(
    x_flat: Any, is_bcast: bool, b_start: jax.Array, b_chunk: int
) -> Any:
  """Slices `(b_chunk, *tail)` along axis 0, or returns `x_flat`."""
  if isinstance(x_flat, tuple) and len(x_flat) == 6 and x_flat[0] == "qarray":
    _, qv_f, qv_bc, sc_f, sc_bc, qtype = x_flat
    return qwix.QArray(
        slice_batch_leaf(qv_f, qv_bc, b_start, b_chunk),
        slice_batch_leaf(sc_f, sc_bc, b_start, b_chunk),
        None,
        qtype=qtype,
    )
  if is_bcast or x_flat is None or not isinstance(x_flat, jax.Array):
    return x_flat
  return lax.dynamic_slice_in_dim(x_flat, b_start, b_chunk, axis=0)


def flatten_mask_for_batch_scan(
    mask: base.Mask,
    batch_dims: tuple[int, ...],
    b_total: int,
    pad_b: int,
) -> tuple[Any, ...]:
  """Flattens all dynamic fields of `mask` for batch-chunked `lax.scan`."""
  fl = lambda x, tr: flatten_batch_leaf(x, batch_dims, tr, b_total, pad_b)
  cm = mask.causal_mask
  return (
      fl(mask.bool_mask, 3),
      fl(mask.q_start, 2),
      fl(mask.q_end, 2),
      fl(mask.k_start, 2),
      fl(mask.k_end, 2),
      fl(None if cm is None else cm.offset, 0),
      fl(None if cm is None else cm.window_size, 0),
      cm is not None,
  )


def slice_mask_for_batch_scan(
    flat_mask: tuple[Any, ...], b_start: jax.Array, b_chunk: int
) -> base.Mask:
  """Slices a flattened mask tuple for one batch chunk."""
  bm, qs, qe, ks, ke, co, cw, has_cm = flat_mask
  sl = lambda pair: slice_batch_leaf(pair[0], pair[1], b_start, b_chunk)
  cm_c = None
  if has_cm:
    co_c, cw_c = sl(co), sl(cw)
    if isinstance(co_c, jax.Array) and co_c.size == 1:
      co_c = co_c.reshape(())
    if isinstance(cw_c, jax.Array) and cw_c.size == 1:
      cw_c = cw_c.reshape(())
    cm_c = base.CausalMask(offset=co_c, window_size=cw_c)
  return base.Mask(
      causal_mask=cm_c,
      bool_mask=sl(bm),
      q_start=sl(qs),
      q_end=sl(qe),
      k_start=sl(ks),
      k_end=sl(ke),
  )


# ---------------------------------------------------------------------------
# Operand preparation & Pallas BlockSpecs.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedScale:
  """Canonicalized 4D scale tensor for in-kernel VMEM QArray dequantization."""

  array: jax.Array
  mode: Literal["static_d", "subchannel_1", "full"]
  b_bcast: bool
  h_bcast: bool


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedQKV:
  """Canonicalized 4D Q, K, or V operand for `pallas_call`."""

  values: jax.Array
  scale: PreparedScale | None
  layout: QKVLayout
  orig_head_dim: int
  padded_head_dim: int
  dequant_dtype: jnp.dtype
  b_bcast: bool


def _prepare_scale(
    scale: jax.Array,
    *,
    target_batch_dims: tuple[int, ...],
    orig_seq_len: int,
    seq_pad: int,
    num_kv_heads: int,
    group_size: int,
    orig_head_dim: int,
    padded_head_dim: int,
    is_q: bool,
) -> PreparedScale:
  """Canonicalizes QArray `scale` to 4D `(s_B, s_H_kv, dim2, dim3)`."""
  if scale.dtype != jnp.float32:
    scale = scale.astype(jnp.float32)
  sc4, s_b, b_bcast = _collapse_leading_batch(scale, target_batch_dims, 3)
  s_t, s_h, s_d = sc4.shape[-3:]
  target_h = (
      num_kv_heads * group_size if (is_q and group_size > 1) else num_kv_heads
  )
  if s_t <= 0 or s_t > orig_seq_len or orig_seq_len % s_t != 0:
    raise ValueError(f"Unsupported scale seq dim {s_t} for {orig_seq_len=}.")
  if s_h <= 0 or s_h > target_h or target_h % s_h != 0:
    raise ValueError(f"Unsupported scale head dim {s_h} for {target_h=}.")
  if s_d <= 0 or s_d > orig_head_dim or orig_head_dim % s_d != 0:
    raise ValueError(
        f"Unsupported scale subchannel dim {s_d} for {orig_head_dim=}."
    )
  with shape_lib.upcast_broadcast():
    if 1 < s_t < orig_seq_len:
      sc4 = jnp.repeat(sc4, orig_seq_len // s_t, axis=1)
      s_t = orig_seq_len
    if 1 < s_h < target_h:
      sc4 = jnp.repeat(sc4, target_h // s_h, axis=2)
      s_h = target_h

    if is_q and group_size > 1:
      if s_h == 1 and s_t == 1:
        sc_bh = sc4.reshape(s_b, 1, 1, s_d)
        h_bcast = num_kv_heads > 1
      elif s_h == 1:
        sc_bh = jnp.swapaxes(jnp.repeat(sc4, group_size, axis=1), 1, 2)
        h_bcast = num_kv_heads > 1
      else:
        sc_g = sc4.reshape(s_b, s_t, num_kv_heads, group_size, s_d)
        if s_t == 1 and orig_seq_len > 1:
          sc_g = jnp.broadcast_to(
              sc_g, (s_b, orig_seq_len, num_kv_heads, group_size, s_d)
          )
        sc_bh = jnp.transpose(sc_g, (0, 2, 1, 3, 4)).reshape(
            s_b, num_kv_heads, orig_seq_len * group_size, s_d
        )
        h_bcast = False
    else:
      sc_bh = jnp.swapaxes(sc4, 1, 2)
      h_bcast = sc_bh.shape[1] == 1 and num_kv_heads > 1

    s_b_cur, s_h_cur, s_seq_cur, s_d_cur = sc_bh.shape
    if s_seq_cur == 1:
      if s_d_cur == 1:
        sc_exp = jnp.broadcast_to(sc_bh, (s_b_cur, s_h_cur, 1, orig_head_dim))
      elif s_d_cur < orig_head_dim:
        sc_exp = jnp.repeat(sc_bh, orig_head_dim // s_d_cur, axis=-1)
      else:
        sc_exp = sc_bh
      if orig_head_dim < padded_head_dim:
        sc_exp = jnp.pad(
            sc_exp,
            ((0, 0), (0, 0), (0, 0), (0, padded_head_dim - orig_head_dim)),
        )
      sc_exp = jnp.broadcast_to(
          sc_exp, (s_b_cur, s_h_cur, SUBLANE_ROWS, padded_head_dim)
      )
      return PreparedScale(sc_exp, "static_d", b_bcast, h_bcast)

    if s_seq_cur < seq_pad:
      sc_bh = jnp.pad(sc_bh, ((0, 0), (0, 0), (0, seq_pad - s_seq_cur), (0, 0)))
    if s_d_cur == 1:
      sc_sub1 = jnp.broadcast_to(
          jnp.swapaxes(sc_bh, -2, -1),
          (s_b_cur, s_h_cur, NUM_SUBLANES, seq_pad),
      )
      return PreparedScale(sc_sub1, "subchannel_1", b_bcast, h_bcast)
    if s_d_cur < orig_head_dim:
      sc_bh = jnp.repeat(sc_bh, orig_head_dim // s_d_cur, axis=-1)
    if orig_head_dim < padded_head_dim:
      sc_bh = jnp.pad(
          sc_bh, ((0, 0), (0, 0), (0, 0), (0, padded_head_dim - orig_head_dim))
      )
    return PreparedScale(sc_bh, "full", b_bcast, h_bcast)


def _fold_and_pad_qkv(
    arr4: jax.Array,
    *,
    num_kv_heads: int,
    group_size: int,
    is_q: bool,
    seq_pad: int,
    d_pad: int,
    layout: QKVLayout,
) -> jax.Array:
  """Transposes `(B, T, H, D)` to 4D kernel layout and pads `(seq, D)`."""
  orig_seq, _, orig_d = arr4.shape[1:]
  pad_d = d_pad - orig_d
  if is_q and group_size > 1:
    arr_bh = jnp.transpose(
        arr4.reshape(arr4.shape[0], orig_seq, num_kv_heads, group_size, orig_d),
        (0, 2, 1, 3, 4),
    ).reshape(arr4.shape[0], num_kv_heads, orig_seq * group_size, orig_d)
    pad_seq = seq_pad - arr_bh.shape[2]
    if pad_seq > 0 or pad_d > 0:
      arr_bh = jnp.pad(arr_bh, ((0, 0), (0, 0), (0, pad_seq), (0, pad_d)))
    return (
        jnp.swapaxes(arr_bh, 2, 3) if layout == QKVLayout.SEQ_MINOR else arr_bh
    )
  if layout == QKVLayout.SEQ_MINOR:
    arr_bh = jnp.transpose(arr4, (0, 2, 3, 1))
    pad_seq = seq_pad - orig_seq
    if pad_d > 0 or pad_seq > 0:
      arr_bh = jnp.pad(arr_bh, ((0, 0), (0, 0), (0, pad_d), (0, pad_seq)))
    return arr_bh
  arr_bh = jnp.swapaxes(arr4, 1, 2)
  pad_seq = seq_pad - orig_seq
  if pad_seq > 0 or pad_d > 0:
    arr_bh = jnp.pad(arr_bh, ((0, 0), (0, 0), (0, pad_seq), (0, pad_d)))
  return arr_bh


def prepare_qkv(
    x: jax.Array | qwix.QArray | quantization.AsQArray,
    *,
    name: str,
    target_batch_dims: tuple[int, ...],
    seq_pad: int,
    num_kv_heads: int,
    group_size: int,
    is_q: bool,
    requested_layout: QKVLayout,
    dot_spec: DotSpec,
    tpu_spec: TpuSpec,
    allow_b_bcast: bool = False,
    min_d_pad: int = 0,
    prescale: float | None = None,
    allow_bf16_prescale: bool = True,
) -> PreparedQKV:
  """Canonicalizes `q`, `k`, or `v` to 4D `(B_x, H_kv, ...)`."""
  y = resolve_qarray(x, name)
  b_total = max(1, math.prod(target_batch_dims))

  if isinstance(y, qwix.QArray):
    orig_seq, _, orig_d = y.qvalue.shape[-3:]
    d_pad = align_up(max(orig_d, min_d_pad), NUM_LANES)
    sc_b_bcast = y.scale.ndim <= 3 or all(d == 1 for d in y.scale.shape[:-3])
    qv4, _, b_bcast = _collapse_leading_batch(
        y.qvalue,
        target_batch_dims,
        3,
        allow_b_bcast=allow_b_bcast and sc_b_bcast,
    )
    qv_bh = _fold_and_pad_qkv(
        qv4,
        num_kv_heads=num_kv_heads,
        group_size=group_size,
        is_q=is_q,
        seq_pad=seq_pad,
        d_pad=d_pad,
        layout=QKVLayout.HEAD_DIM_MINOR,
    )
    prep_scale = _prepare_scale(
        y.scale,
        target_batch_dims=(() if b_bcast else target_batch_dims),
        orig_seq_len=orig_seq,
        seq_pad=seq_pad,
        num_kv_heads=num_kv_heads,
        group_size=group_size,
        orig_head_dim=orig_d,
        padded_head_dim=d_pad,
        is_q=is_q,
    )
    if b_bcast and b_total > 1:
      prep_scale = dataclasses.replace(prep_scale, b_bcast=True)
    return PreparedQKV(
        qv_bh,
        prep_scale,
        QKVLayout.HEAD_DIM_MINOR,
        orig_d,
        d_pad,
        jnp.dtype(y.dtype),
        b_bcast,
    )

  orig_dtype = jnp.dtype(y.dtype)
  orig_d = y.shape[-1]
  target_dtype = (
      jnp.bfloat16
      if (orig_dtype == jnp.float32 and dot_spec.operand_dtype == jnp.bfloat16)
      else orig_dtype
  )
  if prescale is not None and prescale != 1.0:
    bf16_scale = float(np.dtype(jnp.bfloat16).type(prescale))
    if (
        allow_bf16_prescale
        and orig_dtype == target_dtype == jnp.bfloat16
        and abs(bf16_scale - prescale) <= 2e-3 * abs(prescale)
    ):
      y = y * jnp.bfloat16(prescale)
    else:
      y = (y.astype(jnp.float32) * jnp.float32(prescale)).astype(target_dtype)
  elif target_dtype != orig_dtype:
    y = y.astype(target_dtype)

  arr4, _, b_bcast = _collapse_leading_batch(
      y, target_batch_dims, 3, allow_b_bcast=allow_b_bcast
  )
  sublane_align = max(16, tpu_spec.sublane_tiling_16bit)
  if requested_layout == QKVLayout.SEQ_MINOR and group_size == 1:
    d_pad = align_up(max(orig_d, min_d_pad), sublane_align)
  else:
    d_pad = head_dim_minor_pad(max(orig_d, min_d_pad))
  arr_bh = _fold_and_pad_qkv(
      arr4,
      num_kv_heads=num_kv_heads,
      group_size=group_size,
      is_q=is_q,
      seq_pad=seq_pad,
      d_pad=d_pad,
      layout=requested_layout,
  )
  return PreparedQKV(
      arr_bh, None, requested_layout, orig_d, d_pad, orig_dtype, b_bcast
  )


def dequantize_tile(
    qval_tile: jax.Array,
    scale_ref: Any | None,
    scale_meta: PreparedScale | None,
    *,
    b_local: int,
    seq_slice: pl.Slice | slice,
    target_dtype: jnp.dtype,
) -> jax.Array:
  """Dequantizes (or casts) a VMEM Q/K/V tile to `target_dtype`."""
  if scale_ref is None or scale_meta is None:
    return (
        qval_tile
        if qval_tile.dtype == target_dtype
        else qval_tile.astype(target_dtype)
    )
  sb = 0 if scale_meta.b_bcast else b_local
  qf = qval_tile.astype(scale_ref.dtype)
  seq_len_tile, d_pad = qval_tile.shape
  if scale_meta.mode == "static_d":
    sc = jnp.tile(scale_ref[sb, 0, :, :], (seq_len_tile // SUBLANE_ROWS, 1))
  elif scale_meta.mode == "subchannel_1":
    sc = jnp.tile(scale_ref[sb, 0, :, seq_slice], (d_pad // NUM_SUBLANES, 1)).T
  else:
    sc = scale_ref[sb, 0, seq_slice, :]
  return (qf * sc).astype(target_dtype)


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedAux2D:
  """Broadcast-preserving 4D auxiliary input (`bias` or `bool_mask`)."""

  array: jax.Array
  mode: Literal["scalar", "row", "col", "matrix"]
  b_bcast: bool
  h_bcast: bool


def prepare_aux_2d(
    x: jax.Array | None,
    *,
    target_batch_dims: tuple[int, ...],
    orig_q_len: int,
    orig_kv_len: int,
    seq_q_pad: int,
    seq_kv_pad: int,
    num_kv_heads: int,
    group_size: int = 1,
    as_int8_mask: bool = False,
    pad_value: float | int = 0,
) -> PreparedAux2D | None:
  """Canonicalizes `*#B #H #T #t` auxiliary tensor to 4D without broadcast."""
  if x is None:
    return None
  if as_int8_mask:
    x = x.astype(jnp.int8)
  x4, b_x, b_bcast = _collapse_leading_batch(x, target_batch_dims, 3)
  h_dim, t_q_dim, t_kv_dim = x4.shape[-3:]
  num_q_heads = num_kv_heads * group_size
  with shape_lib.upcast_broadcast():
    if group_size == 1 or (h_dim == 1 and t_q_dim == 1):
      h_bcast = h_dim == 1 and (
          num_kv_heads > 1 if group_size > 1 else num_q_heads > 1
      )
      if t_q_dim == 1 and t_kv_dim == 1:
        arr = jnp.broadcast_to(x4, (b_x, h_dim, SUBLANE_ROWS, NUM_LANES))
        return PreparedAux2D(arr, "scalar", b_bcast, h_bcast)
      if t_q_dim == 1:
        arr = (
            jnp.pad(
                x4,
                ((0, 0), (0, 0), (0, 0), (0, seq_kv_pad - t_kv_dim)),
                constant_values=pad_value,
            )
            if t_kv_dim < seq_kv_pad
            else x4
        )
        arr = jnp.broadcast_to(arr, (b_x, h_dim, SUBLANE_ROWS, seq_kv_pad))
        return PreparedAux2D(arr, "col", b_bcast, h_bcast)
      x_fold = x4
    elif h_dim == 1:
      x_fold = jnp.repeat(x4, group_size, axis=2)
      h_bcast = num_kv_heads > 1
    else:
      x5 = x4.reshape(b_x, num_kv_heads, group_size, t_q_dim, t_kv_dim)
      if t_q_dim == 1 and orig_q_len > 1:
        x5 = jnp.broadcast_to(
            x5, (b_x, num_kv_heads, group_size, orig_q_len, t_kv_dim)
        )
      x_fold = jnp.swapaxes(x5, 2, 3).reshape(
          b_x, num_kv_heads, orig_q_len * group_size, t_kv_dim
      )
      h_bcast = False

    if t_kv_dim == 1:
      arr = (
          jnp.pad(
              x_fold,
              ((0, 0), (0, 0), (0, seq_q_pad - x_fold.shape[2]), (0, 0)),
              constant_values=pad_value,
          )
          if x_fold.shape[2] < seq_q_pad
          else x_fold
      )
      arr = jnp.broadcast_to(
          arr, (arr.shape[0], arr.shape[1], seq_q_pad, NUM_LANES)
      )
      return PreparedAux2D(arr, "row", b_bcast, h_bcast)

    pad_q = seq_q_pad - x_fold.shape[2]
    pad_kv = seq_kv_pad - orig_kv_len
    arr = (
        jnp.pad(
            x_fold,
            ((0, 0), (0, 0), (0, pad_q), (0, pad_kv)),
            constant_values=pad_value,
        )
        if (pad_q > 0 or pad_kv > 0)
        else x_fold
    )
    return PreparedAux2D(arr, "matrix", b_bcast, h_bcast)


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedBound1D:
  """Broadcast-preserving 4D `int32` 1D bound or index tensor."""

  array: jax.Array
  raw_1d: jax.Array
  seq_bcast: bool
  b_bcast: bool
  h_bcast: bool
  is_kv_indexed: bool = False


def prepare_bound_1d(
    x: jax.Array | np.ndarray | int | None,
    *,
    target_batch_dims: tuple[int, ...],
    orig_seq_len: int,
    seq_pad: int,
    num_kv_heads: int,
    group_size: int = 1,
    is_kv_indexed: bool = False,
    pad_value: int = 0,
) -> PreparedBound1D | None:
  """Canonicalizes `*#B #H seq` bound/index array to VREG-aligned 4D `int32`."""
  if x is None:
    return None
  arr3, b_x, b_bcast = _collapse_leading_batch(
      jnp.asarray(x, dtype=jnp.int32), target_batch_dims, 2
  )
  h_dim, s_dim = arr3.shape[-2:]
  num_q_heads = num_kv_heads * group_size
  with shape_lib.upcast_broadcast():
    if is_kv_indexed:
      h_target = num_kv_heads if group_size > 1 else num_q_heads
      h_bcast = h_dim == 1 and h_target > 1
      if s_dim == 1:
        out = jnp.broadcast_to(
            arr3[:, :, None, :], (b_x, h_dim, SUBLANE_ROWS, NUM_LANES)
        )
        return PreparedBound1D(out, arr3, True, b_bcast, h_bcast, True)
      raw_pad = (
          jnp.pad(
              arr3,
              ((0, 0), (0, 0), (0, seq_pad - s_dim)),
              constant_values=pad_value,
          )
          if s_dim < seq_pad
          else arr3
      )
      out = jnp.broadcast_to(
          raw_pad[:, :, None, :], (b_x, h_dim, SUBLANE_ROWS, seq_pad)
      )
      return PreparedBound1D(out, raw_pad, False, b_bcast, h_bcast, True)

    # Q-indexed bound (`k_start`, `k_end`, `q_indices`): Q lives on sublanes.
    if group_size == 1 or h_dim in (1, num_kv_heads):
      h_bcast = h_dim == 1 and (
          num_kv_heads > 1 if group_size > 1 else num_q_heads > 1
      )
      if s_dim == 1:
        out = jnp.broadcast_to(
            arr3[:, :, None, :], (b_x, h_dim, SUBLANE_ROWS, NUM_LANES)
        )
        return PreparedBound1D(out, arr3, True, b_bcast, h_bcast, False)
      raw_fold = (
          arr3 if group_size == 1 else jnp.repeat(arr3, group_size, axis=2)
      )
    else:
      h_bcast = False
      arr4 = arr3.reshape(b_x, num_kv_heads, group_size, s_dim)
      if s_dim == 1 and orig_seq_len > 1:
        arr4 = jnp.broadcast_to(
            arr4, (b_x, num_kv_heads, group_size, orig_seq_len)
        )
      raw_fold = jnp.swapaxes(arr4, 2, 3).reshape(
          b_x, num_kv_heads, orig_seq_len * group_size
      )

    if raw_fold.shape[2] < seq_pad:
      raw_fold = jnp.pad(
          raw_fold,
          ((0, 0), (0, 0), (0, seq_pad - raw_fold.shape[2])),
          constant_values=pad_value,
      )
    out = jnp.broadcast_to(
        raw_fold[:, :, :, None],
        (raw_fold.shape[0], raw_fold.shape[1], seq_pad, NUM_LANES),
    )
    return PreparedBound1D(out, raw_fold, False, b_bcast, h_bcast, False)


@dataclasses.dataclass(frozen=True, slots=True)
class MaskPreps:
  """Prepared bias, boolean mask, causal params, bounds, and index tensors."""

  bias: PreparedAux2D | None
  bool_mask: PreparedAux2D | None
  c_off: PreparedBound1D | None
  c_win: PreparedBound1D | None
  q_start: PreparedBound1D | None
  q_end: PreparedBound1D | None
  k_start: PreparedBound1D | None
  k_end: PreparedBound1D | None
  q_indices: PreparedBound1D | None
  k_indices: PreparedBound1D | None
  has_causal: bool
  static_c_off: int
  has_win: bool
  static_c_win: int
  has_any_bounds_or_causal: bool

  def arrays(self) -> tuple[jax.Array | None, ...]:
    """Returns the 10-tuple of input arrays matching `make_mask_block_specs`."""
    return (
        None if self.bias is None else self.bias.array,
        None if self.bool_mask is None else self.bool_mask.array,
        None if self.c_off is None else self.c_off.array,
        None if self.c_win is None else self.c_win.array,
        None if self.q_start is None else self.q_start.array,
        None if self.q_end is None else self.q_end.array,
        None if self.k_start is None else self.k_start.array,
        None if self.k_end is None else self.k_end.array,
        None if self.q_indices is None else self.q_indices.array,
        None if self.k_indices is None else self.k_indices.array,
    )

  def has_no_aux_or_bounds(self) -> bool:
    """Returns True when no bias, mask, dynamic bounds, or indices exist."""
    return all(
        x is None
        for x in (
            self.bias,
            self.bool_mask,
            self.c_off,
            self.c_win,
            self.q_start,
            self.q_end,
            self.k_start,
            self.k_end,
            self.q_indices,
            self.k_indices,
        )
    )


def prepare_mask_and_bounds(
    *,
    bias: jax.Array | None,
    mask: base.Mask,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    batch_dims: tuple[int, ...],
    orig_q_len: int,
    folded_q_len: int,
    orig_kv_len: int,
    q_pad: int,
    kv_pad: int,
    eff_num_kv_heads: int,
    eff_group_size: int,
) -> MaskPreps:
  """Canonicalizes bias, bool mask, causal parameters, bounds, and indices."""
  aux_kw = dict(
      target_batch_dims=batch_dims,
      orig_q_len=orig_q_len,
      orig_kv_len=orig_kv_len,
      seq_q_pad=q_pad,
      seq_kv_pad=kv_pad,
      num_kv_heads=eff_num_kv_heads,
      group_size=eff_group_size,
  )
  bias_prep = prepare_aux_2d(bias, as_int8_mask=False, pad_value=0.0, **aux_kw)
  mask_prep = prepare_aux_2d(
      mask.bool_mask, as_int8_mask=True, pad_value=0, **aux_kw
  )

  def _prep_q_bnd(x: Any, pad_value: int = 0) -> PreparedBound1D | None:
    return prepare_bound_1d(
        x,
        target_batch_dims=batch_dims,
        orig_seq_len=orig_q_len,
        seq_pad=q_pad,
        num_kv_heads=eff_num_kv_heads,
        group_size=eff_group_size,
        is_kv_indexed=False,
        pad_value=pad_value,
    )

  def _prep_kv_bnd(x: Any, pad_value: int = 0) -> PreparedBound1D | None:
    return prepare_bound_1d(
        x,
        target_batch_dims=batch_dims,
        orig_seq_len=orig_kv_len,
        seq_pad=kv_pad,
        num_kv_heads=eff_num_kv_heads,
        group_size=eff_group_size,
        is_kv_indexed=True,
        pad_value=pad_value,
    )

  has_causal = mask.causal_mask is not None
  c_off_prep = c_win_prep = None
  static_c_off = static_c_win = 0
  has_win = False
  if has_causal:
    assert mask.causal_mask is not None
    if isinstance(mask.causal_mask.offset, jax.Array):
      co = mask.causal_mask.offset
      c_off_prep = _prep_q_bnd(co[..., None, None] if co.ndim > 0 else co)
    else:
      static_c_off = int(mask.causal_mask.offset)
    if mask.causal_mask.window_size is not None:
      has_win = True
      if isinstance(mask.causal_mask.window_size, jax.Array):
        cw = mask.causal_mask.window_size
        c_win_prep = _prep_q_bnd(cw[..., None, None] if cw.ndim > 0 else cw)
      else:
        static_c_win = int(mask.causal_mask.window_size)

  q_start_prep = _prep_kv_bnd(mask.q_start, pad_value=orig_q_len + 1)
  q_end_prep = _prep_kv_bnd(mask.q_end, pad_value=0)
  k_start_prep = _prep_q_bnd(mask.k_start, pad_value=orig_kv_len + 1)
  k_end_prep = _prep_q_bnd(mask.k_end, pad_value=0)
  q_indices_prep = _prep_q_bnd(q_indices, pad_value=0)
  k_indices_prep = _prep_kv_bnd(k_indices, pad_value=0)

  has_any = (
      has_causal
      or any(
          p is not None
          for p in (
              q_start_prep,
              q_end_prep,
              k_start_prep,
              k_end_prep,
              q_indices_prep,
              k_indices_prep,
          )
      )
      or folded_q_len != q_pad
      or orig_kv_len != kv_pad
  )
  return MaskPreps(
      bias=bias_prep,
      bool_mask=mask_prep,
      c_off=c_off_prep,
      c_win=c_win_prep,
      q_start=q_start_prep,
      q_end=q_end_prep,
      k_start=k_start_prep,
      k_end=k_end_prep,
      q_indices=q_indices_prep,
      k_indices=k_indices_prep,
      has_causal=has_causal,
      static_c_off=static_c_off,
      has_win=has_win,
      static_c_win=static_c_win,
      has_any_bounds_or_causal=has_any,
  )


# ---------------------------------------------------------------------------
# Unified static & dynamic block-skipping schedules.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class StaticTileSchedule:
  """Precomputed SMEM tile schedule `(outer_blk, inner_blk, flags)`."""

  num_parts: int
  max_steps: int
  table: jax.Array  # int32[3, num_parts, max_steps]
  np_table: np.ndarray | None = None

  def active_mask(self, num_outer: int, num_inner: int) -> jax.Array | None:
    """Returns `bool[num_outer, num_inner]` if any tile is unvisited."""
    tbl = (
        self.np_table
        if self.np_table is not None
        else np.asarray(self.table, dtype=np.int32)
    )
    fl = tbl[2].reshape(-1)
    is_act = (fl & (FLAG_NOOP | FLAG_EMPTY)) == 0
    act = np.zeros((num_outer, num_inner), dtype=bool)
    act[tbl[0].reshape(-1)[is_act], tbl[1].reshape(-1)[is_act]] = True
    return None if bool(np.all(act)) else jnp.asarray(act)


def _is_static_uniform_bound(x: Any) -> bool:
  if x is None or isinstance(x, (int, np.integer)):
    return True
  if isinstance(x, jax.Array):
    return False
  if isinstance(x, np.ndarray):
    return x.ndim == 0 or all(d == 1 for d in x.shape[:-1])
  return False


def can_use_static_schedule(
    mask: base.Mask, q_indices: Any, k_indices: Any
) -> bool:
  """Returns True when active blocks are statically uniform across B & H."""
  if q_indices is not None or k_indices is not None:
    return False
  if not any(
      x is not None
      for x in (
          mask.causal_mask,
          mask.q_start,
          mask.q_end,
          mask.k_start,
          mask.k_end,
      )
  ):
    return False
  if any(
      not _is_static_uniform_bound(b)
      for b in (mask.q_start, mask.q_end, mask.k_start, mask.k_end)
  ):
    return False
  if mask.causal_mask is not None and (
      isinstance(mask.causal_mask.offset, jax.Array)
      or isinstance(mask.causal_mask.window_size, jax.Array)
  ):
    return False
  return True


def _extract_static_1d(x: Any, length: int) -> np.ndarray | None:
  if x is None:
    return None
  arr = np.asarray(x, dtype=np.int64).reshape(-1)
  if arr.size == 1:
    return np.full((length,), int(arr[0]), dtype=np.int64)
  return arr[:length]


def _folded_partition(num_blocks: int, num_parts: int) -> list[list[int]]:
  """Partitions `[0, num_blocks)` pairing light & heavy triangular blocks."""
  parts: list[list[int]] = [[] for _ in range(num_parts)]
  for i in range(num_blocks):
    q_idx, r_idx = divmod(i, num_parts)
    p = r_idx if (q_idx % 2 == 0) else (num_parts - 1 - r_idx)
    parts[p].append(i)
  return parts


def build_static_schedule(
    *,
    bq: int,
    bkv: int,
    orig_q_len: int,
    orig_kv_len: int,
    group_size: int,
    mask: base.Mask,
    num_parts: int,
    kv_outer: bool = False,
) -> StaticTileSchedule:
  """Builds static `(outer_blk, inner_blk, flags)` schedule on host.

  With `kv_outer=False`, row 0 is `qb` and row 1 is `kvb`.
  With `kv_outer=True`, row 0 is `kvb` and row 1 is `qb`.
  """
  folded_q_len = orig_q_len * group_size
  num_q_blocks = align_up(folded_q_len, bq) // bq
  num_kv_blocks = align_up(orig_kv_len, bkv) // bkv
  num_outer = num_kv_blocks if kv_outer else num_q_blocks
  eff_parts = max(1, min(num_parts, num_outer))

  ks_arr = _extract_static_1d(mask.k_start, orig_q_len)
  ke_arr = _extract_static_1d(mask.k_end, orig_q_len)
  qs_arr = _extract_static_1d(mask.q_start, orig_kv_len)
  qe_arr = _extract_static_1d(mask.q_end, orig_kv_len)

  cm = mask.causal_mask
  has_causal = cm is not None
  c_off = int(cm.offset) if cm is not None else 0
  c_win = (
      int(cm.window_size)
      if cm is not None and cm.window_size is not None
      else None
  )

  def _block_minmax(
      arr: np.ndarray | None,
      n_blks: int,
      blk_sz: int,
      limit: int,
      div: int,
      empty_val: int,
  ) -> tuple[list[int], list[int]]:
    mins, maxs = [], []
    if arr is None:
      return mins, maxs
    for b in range(n_blks):
      s0, s1 = b * blk_sz, min((b + 1) * blk_sz, limit)
      if s0 >= s1:
        mins.append(empty_val)
        maxs.append(empty_val)
      else:
        sub = arr[s0 // div : (s1 - 1) // div + 1]
        mins.append(int(sub.min()))
        maxs.append(int(sub.max()))
    return mins, maxs

  ks_min, ks_max = _block_minmax(
      ks_arr, num_q_blocks, bq, folded_q_len, group_size, orig_kv_len + 1
  )
  ke_min, ke_max = _block_minmax(
      ke_arr, num_q_blocks, bq, folded_q_len, group_size, 0
  )
  qs_min, qs_max = _block_minmax(
      qs_arr, num_kv_blocks, bkv, orig_kv_len, 1, orig_q_len + 1
  )
  qe_min, qe_max = _block_minmax(qe_arr, num_kv_blocks, bkv, orig_kv_len, 1, 0)

  def _tile_is_full(qb: int, kvb: int, q0: int, q1_inc: int) -> bool:
    r0, r1 = qb * bq, min((qb + 1) * bq, folded_q_len)
    k0, k1_inc = kvb * bkv, kvb * bkv + bkv - 1
    if (r1 - r0) != bq or k1_inc >= orig_kv_len:
      return False
    if has_causal:
      if k1_inc > q0 + c_off:
        return False
      if c_win is not None and k0 < q1_inc + c_off - c_win + 1:
        return False
    if ks_arr is not None and k0 < ks_max[qb]:
      return False
    if ke_arr is not None and k1_inc >= ke_min[qb]:
      return False
    if qs_arr is not None and q0 < qs_max[kvb]:
      return False
    if qe_arr is not None and q1_inc >= qe_min[kvb]:
      return False
    return True

  part_bins = _folded_partition(num_outer, eff_parts)
  part_steps: list[list[tuple[int, int, int]]] = [[] for _ in range(eff_parts)]

  for part_idx, outer_list in enumerate(part_bins):
    steps = part_steps[part_idx]
    for outer_b in outer_list:
      active: list[tuple[int, bool]] = []
      if not kv_outer:
        qb = outer_b
        r0, r1 = qb * bq, min((qb + 1) * bq, folded_q_len)
        if r0 < r1:
          q0, q1_inc = r0 // group_size, (r1 - 1) // group_size
          k_lo, k_hi = 0, orig_kv_len
          if has_causal:
            k_hi = min(k_hi, q1_inc + c_off + 1)
            if c_win is not None:
              k_lo = max(k_lo, q0 + c_off - c_win + 1)
          if ks_arr is not None:
            k_lo = max(k_lo, ks_min[qb])
          if ke_arr is not None:
            k_hi = min(k_hi, ke_max[qb])
          kvb_lo = max(0, k_lo // bkv) if k_lo < k_hi else 0
          kvb_hi = (
              min(num_kv_blocks, (k_hi - 1) // bkv + 1) if k_lo < k_hi else 0
          )
          for kvb in range(kvb_lo, kvb_hi):
            if qs_arr is not None and q1_inc < qs_min[kvb]:
              continue
            if qe_arr is not None and q0 >= qe_max[kvb]:
              continue
            active.append((kvb, _tile_is_full(qb, kvb, q0, q1_inc)))
      else:
        kvb = outer_b
        k0, k1 = kvb * bkv, min((kvb + 1) * bkv, orig_kv_len)
        if k0 < k1:
          k1_inc = k1 - 1
          q_lo, q_hi = 0, orig_q_len
          if has_causal:
            q_lo = max(q_lo, k0 - c_off)
            if c_win is not None:
              q_hi = min(q_hi, k1_inc - c_off + c_win)
          if qs_arr is not None:
            q_lo = max(q_lo, qs_min[kvb])
          if qe_arr is not None:
            q_hi = min(q_hi, qe_max[kvb])
          r_lo, r_hi = q_lo * group_size, q_hi * group_size
          qb_lo = max(0, r_lo // bq) if r_lo < r_hi else 0
          qb_hi = min(num_q_blocks, (r_hi - 1) // bq + 1) if r_lo < r_hi else 0
          for qb in range(qb_lo, qb_hi):
            r0, r1 = qb * bq, min((qb + 1) * bq, folded_q_len)
            if r0 >= r1:
              continue
            if ks_arr is not None and k1_inc < ks_min[qb]:
              continue
            if ke_arr is not None and k0 >= ke_max[qb]:
              continue
            q0, q1_inc = r0 // group_size, (r1 - 1) // group_size
            active.append((qb, _tile_is_full(qb, kvb, q0, q1_inc)))

      if not active:
        steps.append((outer_b, 0, FLAG_INIT | FLAG_WRITE | FLAG_EMPTY))
      else:
        n_act = len(active)
        for idx, (inner_b, is_full) in enumerate(active):
          fl = (
              (FLAG_INIT if idx == 0 else 0)
              | (FLAG_WRITE if idx == n_act - 1 else 0)
              | (FLAG_FULL if is_full else 0)
          )
          steps.append((outer_b, inner_b, fl))

  max_steps = max(max(len(s) for s in part_steps), 1)
  table = np.zeros((3, eff_parts, max_steps), dtype=np.int32)
  for p_idx, steps in enumerate(part_steps):
    if not steps:
      table[2, p_idx, :] = FLAG_NOOP
      continue
    for s_idx, (ob, ib, fl) in enumerate(steps):
      table[0, p_idx, s_idx] = ob
      table[1, p_idx, s_idx] = ib
      table[2, p_idx, s_idx] = fl
    last_ob, last_ib, _ = steps[-1]
    table[0, p_idx, len(steps) :] = last_ob
    table[1, p_idx, len(steps) :] = last_ib
    table[2, p_idx, len(steps) :] = FLAG_NOOP

  return StaticTileSchedule(
      num_parts=eff_parts,
      max_steps=max_steps,
      table=jnp.asarray(table, dtype=jnp.int32),
      np_table=table,
  )


def _reduce_prepared_bound_over_blocks(
    prep: PreparedBound1D,
    *,
    num_b_groups: int,
    block_b: int,
    num_heads: int,
    num_blocks: int,
    block_seq: int,
    valid_seq_len: int,
    op_kind: Literal["min", "max"],
) -> jax.Array:
  """Reduces a `PreparedBound1D` to `(num_b_groups, num_heads, num_blocks)`."""
  red = jnp.min if op_kind == "min" else jnp.max
  raw = prep.raw_1d
  with shape_lib.upcast_broadcast():
    if prep.seq_bcast:
      vals = jnp.broadcast_to(
          raw[:, :, 0:1], (raw.shape[0], raw.shape[1], num_blocks)
      )
    else:
      in_b = jnp.arange(num_blocks * block_seq, dtype=jnp.int32) < valid_seq_len
      neutral = jnp.int32(2**30 if op_kind == "min" else -(2**30))
      masked = jnp.where(in_b[None, None, :], raw, neutral)
      vals = red(
          masked.reshape(raw.shape[0], raw.shape[1], num_blocks, block_seq),
          axis=-1,
      )
    if prep.b_bcast:
      vals = jnp.broadcast_to(vals, (num_b_groups, vals.shape[1], num_blocks))
    else:
      vals = red(
          vals.reshape(num_b_groups, block_b, vals.shape[1], num_blocks), axis=1
      )
    if prep.h_bcast:
      vals = jnp.broadcast_to(vals, (num_b_groups, num_heads, num_blocks))
    elif vals.shape[1] != num_heads and vals.shape[1] % num_heads == 0:
      g_ratio = vals.shape[1] // num_heads
      vals = red(
          vals.reshape(num_b_groups, num_heads, g_ratio, num_blocks), axis=2
      )
    elif vals.shape[1] != num_heads and num_heads % vals.shape[1] == 0:
      vals = jnp.repeat(vals, num_heads // vals.shape[1], axis=1)
  return vals


def compute_dynamic_block_bounds(
    *,
    num_b_groups: int,
    block_b: int,
    num_heads: int,
    num_q_blocks: int,
    num_kv_blocks: int,
    bq: int,
    bkv: int,
    orig_q_len: int,
    orig_kv_len: int,
    group_size: int,
    mask: base.Mask,
    mask_preps: MaskPreps,
) -> jax.Array | None:
  """Computes active KV-block range `[lo, hi)` per Q block.

  Returns `int32[2, num_b_groups, num_heads, num_q_blocks]` or `None`.
  """
  if mask_preps.k_indices is not None or num_kv_blocks <= 1:
    return None
  if not any(
      x is not None
      for x in (
          mask.causal_mask,
          mask_preps.q_indices,
          mask_preps.q_start,
          mask_preps.q_end,
          mask_preps.k_start,
          mask_preps.k_end,
      )
  ):
    return None

  folded_q_len = orig_q_len * group_size
  qb_arange = jnp.arange(num_q_blocks, dtype=jnp.int32)
  s0 = qb_arange * bq
  s1_inc = jnp.minimum((qb_arange + 1) * bq, folded_q_len) - 1
  ob_valid = s0 < folded_q_len
  shape3 = (num_b_groups, num_heads, num_q_blocks)

  def _red(prep: PreparedBound1D, n_b: int, b_s: int, v_len: int, op: Any):
    return _reduce_prepared_bound_over_blocks(
        prep,
        num_b_groups=num_b_groups,
        block_b=block_b,
        num_heads=num_heads,
        num_blocks=n_b,
        block_seq=b_s,
        valid_seq_len=v_len,
        op_kind=op,
    )

  if mask_preps.q_indices is not None:
    o_min = _red(mask_preps.q_indices, num_q_blocks, bq, folded_q_len, "min")
    o_max = _red(mask_preps.q_indices, num_q_blocks, bq, folded_q_len, "max")
  else:
    o_min = jnp.broadcast_to((s0 // group_size)[None, None, :], shape3)
    o_max = jnp.broadcast_to(
        (jnp.maximum(s1_inc, 0) // group_size)[None, None, :], shape3
    )

  in_lo = jnp.zeros(shape3, dtype=jnp.int32)
  in_hi = jnp.full(shape3, orig_kv_len, dtype=jnp.int32)

  if mask.causal_mask is not None:
    c_off = jnp.asarray(mask.causal_mask.offset, dtype=jnp.int32)
    if c_off.ndim > 0:
      c_off = c_off.reshape(-1)
      if c_off.size == num_b_groups * block_b:
        c_bg = c_off.reshape(num_b_groups, block_b)
        co_max = jnp.max(c_bg, axis=1)[:, None, None]
        co_min = jnp.min(c_bg, axis=1)[:, None, None]
      elif c_off.size > 1:
        co_max = jnp.max(c_off).reshape(1, 1, 1)
        co_min = jnp.min(c_off).reshape(1, 1, 1)
      else:
        co_max = co_min = c_off.reshape(1, 1, 1)
    else:
      co_max = co_min = c_off
    in_hi = jnp.minimum(in_hi, o_max + co_max + 1)
    if mask.causal_mask.window_size is not None:
      c_win = jnp.asarray(mask.causal_mask.window_size, dtype=jnp.int32)
      if c_win.ndim > 0:
        c_win = jnp.max(c_win)
      in_lo = jnp.maximum(in_lo, o_min + co_min - c_win + 1)

  if mask_preps.k_start is not None:
    in_lo = jnp.maximum(
        in_lo, _red(mask_preps.k_start, num_q_blocks, bq, folded_q_len, "min")
    )
  if mask_preps.k_end is not None:
    in_hi = jnp.minimum(
        in_hi, _red(mask_preps.k_end, num_q_blocks, bq, folded_q_len, "max")
    )

  outer_active = jnp.broadcast_to(ob_valid[None, None, :], shape3)
  other_seq = num_kv_blocks * bkv
  if mask_preps.q_start is not None:
    g_min = _red(mask_preps.q_start, 1, other_seq, orig_kv_len, "min")
    outer_active = outer_active & (o_max >= g_min)
  if mask_preps.q_end is not None:
    g_max = _red(mask_preps.q_end, 1, other_seq, orig_kv_len, "max")
    outer_active = outer_active & (o_min < g_max)

  has_valid = (
      outer_active & (in_lo < in_hi) & (in_hi > 0) & (in_lo < orig_kv_len)
  )
  r_lo = jnp.maximum(in_lo, 0)
  r_hi = jnp.minimum(in_hi, orig_kv_len)
  b_lo = jnp.where(has_valid, jnp.clip(r_lo // bkv, 0, num_kv_blocks), 0)
  b_hi = jnp.where(
      has_valid, jnp.clip((r_hi - 1) // bkv + 1, 0, num_kv_blocks), 0
  )
  b_hi = jnp.where(b_lo < b_hi, b_hi, b_lo)
  return jnp.stack([b_lo, b_hi], axis=0).astype(jnp.int32)


# ---------------------------------------------------------------------------
# Pallas BlockSpec builders & VMEM tile extractors.
# ---------------------------------------------------------------------------


def make_qkv_block_spec(
    prep: PreparedQKV,
    *,
    block_b: int,
    b_seq: int,
    idx_fn,
    is_kv: bool,
    head_group_div: int = 1,
    pipeline_mode: Any = None,
) -> pl.BlockSpec:
  """Creates a 4D `pl.BlockSpec` for a prepared Q, K, or V operand."""
  bb = 1 if prep.b_bcast else block_b
  d_pad = prep.padded_head_dim

  def _map(*args):
    bg, h_idx, qb, kvb = idx_fn(*args)
    b_i = 0 if prep.b_bcast else bg
    h_i = h_idx // head_group_div if head_group_div > 1 else h_idx
    s_i = kvb if is_kv else qb
    if prep.layout == QKVLayout.HEAD_DIM_MINOR:
      return (b_i, h_i, s_i, 0)
    return (b_i, h_i, 0, s_i)

  shape = (
      (bb, 1, b_seq, d_pad)
      if prep.layout == QKVLayout.HEAD_DIM_MINOR
      else (bb, 1, d_pad, b_seq)
  )
  return pl.BlockSpec(shape, _map, pipeline_mode=pipeline_mode)


def make_scale_block_spec(
    scale_meta: PreparedScale | None,
    *,
    block_b: int,
    b_seq: int,
    d_pad: int,
    idx_fn,
    is_kv: bool,
    head_group_div: int = 1,
    pipeline_mode: Any = None,
) -> pl.BlockSpec | None:
  """Creates a 4D `pl.BlockSpec` for a `PreparedScale`."""
  if scale_meta is None:
    return None
  bb = 1 if scale_meta.b_bcast else block_b

  def _map(*args):
    bg, h_idx, qb, kvb = idx_fn(*args)
    b_i = 0 if scale_meta.b_bcast else bg
    h_i = (
        0
        if scale_meta.h_bcast
        else (h_idx // head_group_div if head_group_div > 1 else h_idx)
    )
    if scale_meta.mode == "static_d":
      return (b_i, h_i, 0, 0)
    s_i = kvb if is_kv else qb
    return (
        (b_i, h_i, 0, s_i)
        if scale_meta.mode == "subchannel_1"
        else (b_i, h_i, s_i, 0)
    )

  if scale_meta.mode == "static_d":
    return pl.BlockSpec((bb, 1, SUBLANE_ROWS, d_pad), _map)
  if scale_meta.mode == "subchannel_1":
    return pl.BlockSpec(
        (bb, 1, NUM_SUBLANES, b_seq), _map, pipeline_mode=pipeline_mode
    )
  return pl.BlockSpec((bb, 1, b_seq, d_pad), _map, pipeline_mode=pipeline_mode)


def make_aux_2d_block_spec(
    aux: PreparedAux2D | None,
    *,
    block_b: int,
    bq: int,
    bkv: int,
    idx_fn,
    q_pipeline_mode: Any = None,
    kv_pipeline_mode: Any = None,
) -> pl.BlockSpec | None:
  """Creates broadcast-aware 4D `pl.BlockSpec` for `PreparedAux2D`."""
  if aux is None:
    return None
  bb = 1 if aux.b_bcast else block_b

  def _map(*args):
    bg, h_idx, qb, kvb = idx_fn(*args)
    b_i = 0 if aux.b_bcast else bg
    h_i = 0 if aux.h_bcast else h_idx
    if aux.mode == "matrix":
      return (b_i, h_i, qb, kvb)
    if aux.mode == "col":
      return (b_i, h_i, 0, kvb)
    if aux.mode == "row":
      return (b_i, h_i, qb, 0)
    return (b_i, h_i, 0, 0)

  if aux.mode == "matrix":
    pm = kv_pipeline_mode if kv_pipeline_mode is not None else q_pipeline_mode
    return pl.BlockSpec((bb, 1, bq, bkv), _map, pipeline_mode=pm)
  if aux.mode == "col":
    return pl.BlockSpec(
        (bb, 1, SUBLANE_ROWS, bkv), _map, pipeline_mode=kv_pipeline_mode
    )
  if aux.mode == "row":
    return pl.BlockSpec(
        (bb, 1, bq, NUM_LANES), _map, pipeline_mode=q_pipeline_mode
    )
  return pl.BlockSpec((bb, 1, SUBLANE_ROWS, NUM_LANES), _map)


def bound_head_group_div(
    bnd: PreparedBound1D | None, eff_num_heads: int
) -> int:
  """Returns head divisor mapping `eff_num_heads` grid index to `bnd` heads."""
  if bnd is None or bnd.h_bcast:
    return 1
  h_bnd = bnd.array.shape[1]
  return (
      eff_num_heads // h_bnd
      if (h_bnd != eff_num_heads and eff_num_heads % h_bnd == 0)
      else 1
  )


def make_bound_1d_block_spec(
    bnd: PreparedBound1D | None,
    *,
    block_b: int,
    b_seq: int,
    is_kv_seq: bool,
    idx_fn,
    head_group_div: int = 1,
    pipeline_mode: Any = None,
) -> pl.BlockSpec | None:
  """Creates broadcast-aware 4D `pl.BlockSpec` for `PreparedBound1D`."""
  if bnd is None:
    return None
  bb = 1 if bnd.b_bcast else block_b

  def _map(*args):
    bg, h_idx, qb, kvb = idx_fn(*args)
    b_i = 0 if bnd.b_bcast else bg
    h_i = (
        0
        if bnd.h_bcast
        else (h_idx // head_group_div if head_group_div > 1 else h_idx)
    )
    if bnd.seq_bcast:
      return (b_i, h_i, 0, 0)
    return (b_i, h_i, 0, kvb) if is_kv_seq else (b_i, h_i, qb, 0)

  if bnd.seq_bcast:
    return pl.BlockSpec((bb, 1, SUBLANE_ROWS, NUM_LANES), _map)
  if is_kv_seq:
    return pl.BlockSpec(
        (bb, 1, SUBLANE_ROWS, b_seq), _map, pipeline_mode=pipeline_mode
    )
  return pl.BlockSpec(
      (bb, 1, b_seq, NUM_LANES), _map, pipeline_mode=pipeline_mode
  )


def make_mask_block_specs(
    mask_preps: MaskPreps,
    *,
    block_b: int,
    bq: int,
    bkv: int,
    eff_num_kv_heads: int,
    idx_fn,
    q_pm: Any = None,
    kv_pm: Any = None,
) -> tuple[pl.BlockSpec | None, ...]:
  """Builds the 10-tuple of `pl.BlockSpec`s matching `MaskPreps.arrays()`."""

  def _aux(p: PreparedAux2D | None) -> pl.BlockSpec | None:
    return make_aux_2d_block_spec(
        p,
        block_b=block_b,
        bq=bq,
        bkv=bkv,
        idx_fn=idx_fn,
        q_pipeline_mode=q_pm,
        kv_pipeline_mode=kv_pm,
    )

  def _bnd(p: PreparedBound1D | None, is_kv: bool) -> pl.BlockSpec | None:
    return make_bound_1d_block_spec(
        p,
        block_b=block_b,
        b_seq=bkv if is_kv else bq,
        is_kv_seq=is_kv,
        idx_fn=idx_fn,
        head_group_div=bound_head_group_div(p, eff_num_kv_heads),
        pipeline_mode=kv_pm if is_kv else q_pm,
    )

  return (
      _aux(mask_preps.bias),
      _aux(mask_preps.bool_mask),
      _bnd(mask_preps.c_off, False),
      _bnd(mask_preps.c_win, False),
      _bnd(mask_preps.q_start, True),
      _bnd(mask_preps.q_end, True),
      _bnd(mask_preps.k_start, False),
      _bnd(mask_preps.k_end, False),
      _bnd(mask_preps.q_indices, False),
      _bnd(mask_preps.k_indices, True),
  )


def extract_aux_2d_tile(
    aux_ref: Any,
    aux_meta: PreparedAux2D,
    *,
    b_local: int,
    bq: int,
    bkv_c: int,
    slice_k: slice,
) -> jax.Array:
  """Extracts `(bq, bkv_c)` VREG tile from a 4D VMEM `PreparedAux2D` ref."""
  b_i = 0 if aux_meta.b_bcast else b_local
  if aux_meta.mode == "matrix":
    return aux_ref[b_i, 0, :, slice_k]
  if aux_meta.mode == "row":
    return tile_q_col(aux_ref[b_i, 0, :, :], bkv_c)
  if aux_meta.mode == "col":
    return jnp.tile(aux_ref[b_i, 0, :, slice_k], (bq // SUBLANE_ROWS, 1))
  return jnp.tile(
      aux_ref[b_i, 0, :, :], (bq // SUBLANE_ROWS, bkv_c // NUM_LANES)
  )


def extract_bound_1d_tile(
    bnd_ref: Any,
    bnd_meta: PreparedBound1D,
    *,
    b_local: int,
    bq: int,
    bkv_c: int,
    slice_k: slice,
) -> jax.Array:
  """Extracts `(bq, bkv_c)` VREG tile from a 4D VMEM `PreparedBound1D` ref."""
  b_i = 0 if bnd_meta.b_bcast else b_local
  if bnd_meta.seq_bcast:
    return jnp.tile(
        bnd_ref[b_i, 0, :, :], (bq // SUBLANE_ROWS, bkv_c // NUM_LANES)
    )
  if bnd_meta.is_kv_indexed:
    return jnp.tile(bnd_ref[b_i, 0, :, slice_k], (bq // SUBLANE_ROWS, 1))
  return tile_q_col(bnd_ref[b_i, 0, :, :], bkv_c)


# ---------------------------------------------------------------------------
# In-kernel logits, soft-cap, and mask evaluation.
# ---------------------------------------------------------------------------


def eval_tile_logits_and_mask(
    q_tile: jax.Array,
    k_tile: jax.Array,
    *,
    q_layout: QKVLayout,
    k_layout: QKVLayout,
    qk_dot_spec: DotSpec,
    logits_scale: float,
    logits_soft_cap: float | None,
    qb: int | jax.Array,
    k_offset: int | jax.Array,
    bq: int,
    bkv_c: int,
    slice_k: slice,
    b_local: int,
    folded_q_len: int,
    orig_kv_len: int,
    group_size: int,
    skip_causal_bounds_mask: bool,
    mask_preps: MaskPreps,
    mask_refs: tuple[Any, ...],
    fuse_log2e: bool = False,
    precomputed_qk: jax.Array | None = None,
    q_prescaled: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
  """Computes `(s_masked, valid_or_none, tanh_val_or_none)` in `float32`."""
  (
      bias_ref,
      mask_ref,
      c_off_ref,
      c_win_ref,
      q_start_ref,
      q_end_ref,
      k_start_ref,
      k_end_ref,
      q_indices_ref,
      k_indices_ref,
  ) = mask_refs
  if precomputed_qk is not None:
    s = precomputed_qk
  else:
    q_c = 1 if q_layout == QKVLayout.HEAD_DIM_MINOR else 0
    k_c = 1 if k_layout == QKVLayout.HEAD_DIM_MINOR else 0
    s = lax.dot_general(
        q_tile,
        k_tile,
        (((q_c,), (k_c,)), ((), ())),
        precision=(qk_dot_spec.lax_precision, qk_dot_spec.lax_precision),
        preferred_element_type=jnp.float32,
    )

  ext_kw = dict(b_local=b_local, bq=bq, bkv_c=bkv_c, slice_k=slice_k)
  do_fuse_log2e = fuse_log2e and logits_soft_cap is None
  if do_fuse_log2e:
    if bias_ref is not None and mask_preps.bias is not None:
      b_tile = extract_aux_2d_tile(bias_ref, mask_preps.bias, **ext_kw).astype(
          jnp.float32
      )
      if q_prescaled:
        s = s + b_tile * LOG2E
      else:
        s = (s * logits_scale + b_tile) if logits_scale != 1.0 else (s + b_tile)
        s = s * LOG2E
    elif not q_prescaled:
      s = s * float(logits_scale * LOG2E)
  else:
    if not q_prescaled and logits_scale != 1.0:
      s = s * logits_scale
    if bias_ref is not None and mask_preps.bias is not None:
      b_tile = extract_aux_2d_tile(bias_ref, mask_preps.bias, **ext_kw).astype(
          jnp.float32
      )
      s = s + b_tile

  tanh_val = None
  if logits_soft_cap is not None:
    tanh_val = jnp.tanh(s / logits_soft_cap)
    s = logits_soft_cap * tanh_val

  if mask_ref is None and skip_causal_bounds_mask:
    return s, None, tanh_val

  valid: jax.Array | None = None
  if mask_ref is not None and mask_preps.bool_mask is not None:
    valid = (
        extract_aux_2d_tile(mask_ref, mask_preps.bool_mask, **ext_kw).astype(
            jnp.int32
        )
        != 0
    )

  if not skip_causal_bounds_mask:
    r_pos = qb * bq + lax.broadcasted_iota(jnp.int32, (bq, bkv_c), 0)
    col_pos = k_offset + lax.broadcasted_iota(jnp.int32, (bq, bkv_c), 1)
    in_bounds = (r_pos < folded_q_len) & (col_pos < orig_kv_len)
    valid = in_bounds if valid is None else (valid & in_bounds)

    if q_indices_ref is not None and mask_preps.q_indices is not None:
      q_idx = extract_bound_1d_tile(
          q_indices_ref, mask_preps.q_indices, **ext_kw
      )
    elif group_size == 1:
      q_idx = r_pos
    else:
      q_idx = lax.shift_right_arithmetic(
          r_pos, jnp.int32(group_size.bit_length() - 1)
      )

    if k_indices_ref is not None and mask_preps.k_indices is not None:
      k_idx = extract_bound_1d_tile(
          k_indices_ref, mask_preps.k_indices, **ext_kw
      )
    else:
      k_idx = col_pos

    if mask_preps.has_causal:
      c_off = (
          extract_bound_1d_tile(c_off_ref, mask_preps.c_off, **ext_kw)
          if (c_off_ref is not None and mask_preps.c_off is not None)
          else mask_preps.static_c_off
      )
      valid = valid & (q_idx >= (k_idx - c_off))
      if mask_preps.has_win:
        c_win = (
            extract_bound_1d_tile(c_win_ref, mask_preps.c_win, **ext_kw)
            if (c_win_ref is not None and mask_preps.c_win is not None)
            else mask_preps.static_c_win
        )
        valid = valid & (q_idx < (k_idx - c_off + c_win))

    for ref, meta, idx, is_ge in (
        (q_start_ref, mask_preps.q_start, q_idx, True),
        (q_end_ref, mask_preps.q_end, q_idx, False),
        (k_start_ref, mask_preps.k_start, k_idx, True),
        (k_end_ref, mask_preps.k_end, k_idx, False),
    ):
      if ref is not None and meta is not None:
        bnd = extract_bound_1d_tile(ref, meta, **ext_kw)
        valid = valid & ((idx >= bnd) if is_ge else (idx < bnd))

  assert valid is not None
  mask_fill = jnp.float32(MASK_VALUE_LOG2 if do_fuse_log2e else MASK_VALUE)
  return jnp.where(valid, s, mask_fill), valid, tanh_val
