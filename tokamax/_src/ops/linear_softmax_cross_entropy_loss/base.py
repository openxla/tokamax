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
"""XLA implementation of linear softmax cross-entropy loss."""

import dataclasses
from typing import Any, ClassVar, Literal, override

import jax
from jax.extend import backend
import jax.numpy as jnp
from jaxtyping import Array, Integer, Real  # pylint: disable=g-importing-member,g-multiple-import
from tokamax._src import shape
from tokamax._src.ops import op

# Residuals are (LSE,).
type Residuals = tuple[Real[Array, "B"],]

# Chunking budgets for the XLA backend:
# - Native-dtype logits <= budget (512 MiB on TPU/CPU and GPUs with <=24 GiB
#   allocator limit; 2 GiB on larger-VRAM GPUs) run unchunked when f32[H, V] dw
#   fits in 4 GiB.
# - Multi-chunk TPU runs use VMEM-bounded 2D vocab-outer tiling (16 MiB logit
#   tile, v_block <= 4096, f32[H, v_block] dw_v <= 128 MiB) to keep logits/s
#   out of HBM and avoid repeated full-vocab w/dw passes.
# - Multi-chunk GPU/CPU runs use 1D batch-only chunking when >= 256 rows fit
#   and dw <= 4 GiB, falling back to 2D vocab-outer tiling (v_block <= 65536,
#   dw_v <= 512 MiB) otherwise.
_MIN_B_BLOCK_SIZE = 256
_BLOCK_ALIGN = 128
_MAX_UNCHUNKED_LOGITS_BYTES = 512 * 1024 * 1024
_MAX_UNCHUNKED_LOGITS_BYTES_GPU = 2 * 1024 * 1024 * 1024
_GPU_LARGE_VRAM_THRESHOLD_BYTES = 24 * 1024 * 1024 * 1024
_MAX_DW_CARRY_BYTES = 4 * 1024 * 1024 * 1024
_MAX_V_BLOCK_SIZE = 65536
_TPU_2D_TILE_BYTES = 16 * 1024 * 1024
_TPU_2D_MAX_B_BLOCK_SIZE = 2048
_TPU_2D_MAX_V_BLOCK_SIZE = 4096
_TPU_2D_MAX_DW_V_BYTES = 128 * 1024 * 1024
_F32_BYTES = jnp.dtype(jnp.float32).itemsize
_GPU_PLATFORMS = ("gpu", "cuda", "rocm")


def _target_device() -> jax.Device | jax.sharding.AbstractDevice:
  default_device = backend.get_default_device()
  abstract_device = jax.sharding.get_abstract_mesh().abstract_device
  if (
      abstract_device is not None
      and abstract_device.device_kind != default_device.device_kind
  ):
    return abstract_device
  return default_device


def _is_large_vram_gpu(
    device: jax.Device | jax.sharding.AbstractDevice,
) -> bool:
  if device.platform not in _GPU_PLATFORMS or not isinstance(
      device, jax.Device
  ):
    return False
  try:
    stats = device.memory_stats()
  except jax.errors.JaxRuntimeError:
    return False
  return (
      isinstance(stats, dict)
      and stats.get("bytes_limit", 0) > _GPU_LARGE_VRAM_THRESHOLD_BYTES
  )


def _max_logits_bytes() -> int:
  if _is_large_vram_gpu(_target_device()):
    return _MAX_UNCHUNKED_LOGITS_BYTES_GPU
  return _MAX_UNCHUNKED_LOGITS_BYTES


def _prepare_gpu_loop_operands(
    x: jax.Array, w: jax.Array
) -> tuple[jax.Array, jax.typing.DTypeLike | None]:
  """Hoists loop-invariant weight casts for 1D GPU scan loops."""
  # Promote `w` before the scan so XLA GPU dispatches cuBLAS instead of
  # mixed-dtype Triton GEMM fusions. Gate large copies on large-VRAM GPUs, and
  # return the chunk dtype for `x` so `x` is cast per slice (never downcast).
  device = _target_device()
  if device.platform not in _GPU_PLATFORMS:
    return w, None
  dot_dtype = jnp.promote_types(x.dtype, w.dtype)
  w_dot = w
  if w.dtype != dot_dtype:
    w_bytes = w.size * jnp.dtype(dot_dtype).itemsize
    if _is_large_vram_gpu(device) or w_bytes <= _MAX_UNCHUNKED_LOGITS_BYTES:
      w_dot = w.astype(dot_dtype)
  if w_dot.dtype != dot_dtype:
    return w, None
  return w_dot, dot_dtype if x.dtype != dot_dtype else None


def _cast_if_needed(
    arr: jax.Array, dtype: jax.typing.DTypeLike | None
) -> jax.Array:
  return arr.astype(dtype) if dtype is not None else arr


def _validate_reduction(reduction: str) -> None:
  if reduction not in ("sum", "mean", "none"):
    raise ValueError(f"Unsupported reduction method: {reduction}")


def _to_signed_labels(labels: jax.Array) -> jax.Array:
  # Promote unsigned/narrow labels so `labels - v_start` and `-1` stay signed.
  if labels.dtype == jnp.uint64:
    return labels.astype(jnp.int64)
  if (
      jnp.issubdtype(labels.dtype, jnp.unsignedinteger)
      or labels.dtype.itemsize < 4
  ):
    return labels.astype(jnp.int32)
  return labels


def _align_down(value: int) -> int:
  aligned = (value // _BLOCK_ALIGN) * _BLOCK_ALIGN
  return aligned if aligned > 0 else max(value, 1)


def _align_up(value: int) -> int:
  return ((value + _BLOCK_ALIGN - 1) // _BLOCK_ALIGN) * _BLOCK_ALIGN


def _even_aligned_block(dim: int, max_block: int) -> int:
  max_aligned = _align_down(max_block)
  num_chunks = (dim + max_aligned - 1) // max_aligned
  even = (dim + num_chunks - 1) // num_chunks
  aligned_even = _align_up(even) if max_aligned >= _BLOCK_ALIGN else even
  return min(dim, max_aligned, aligned_even)


def _choose_tpu_2d_block_sizes(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    elem_bytes: int,
    max_logits_bytes: int,
) -> tuple[int, int]:
  """Chooses VMEM-bounded 2D (b_block, v_block) for multi-chunk TPU runs."""
  tile_bytes = min(_TPU_2D_TILE_BYTES, max_logits_bytes)
  max_v = min(_TPU_2D_MAX_V_BLOCK_SIZE, tile_bytes // elem_bytes)
  if h_dim > 0:
    dw_v_budget = min(_TPU_2D_MAX_DW_V_BYTES, max_logits_bytes)
    max_v = min(max_v, dw_v_budget // (h_dim * _F32_BYTES))
  max_v = _align_down(max_v)
  if max_v >= 1024:
    max_v = 1 << (max_v.bit_length() - 1)
  v_block = min(v_dim, max_v)
  max_b_tile = min(
      _TPU_2D_MAX_B_BLOCK_SIZE, tile_bytes // (v_block * elem_bytes)
  )
  return _even_aligned_block(b_dim, max_b_tile), v_block


def _choose_block_sizes(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    elem_bytes: int,
    max_logits_bytes: int = _MAX_UNCHUNKED_LOGITS_BYTES,
    is_tpu: bool = False,
) -> tuple[int, int]:
  """Chooses (b_block_size, v_block_size) within HBM budgets."""
  if b_dim == 0 or v_dim == 0:
    return max(b_dim, 1), max(v_dim, 1)
  max_b = max_logits_bytes // (v_dim * elem_bytes)
  dw_fits = h_dim * v_dim * _F32_BYTES <= _MAX_DW_CARRY_BYTES
  if dw_fits and max_b >= b_dim:
    return b_dim, v_dim
  if is_tpu:
    return _choose_tpu_2d_block_sizes(
        b_dim, h_dim, v_dim, elem_bytes, max_logits_bytes
    )
  if dw_fits and max_b >= _MIN_B_BLOCK_SIZE:
    return _even_aligned_block(b_dim, max_b), v_dim
  b_block = min(b_dim, _MIN_B_BLOCK_SIZE)
  max_v = min(
      _MAX_V_BLOCK_SIZE,
      max_logits_bytes // (b_block * elem_bytes),
  )
  if h_dim > 0:
    dw_v_budget = min(max_logits_bytes, _MAX_UNCHUNKED_LOGITS_BYTES)
    max_v = min(max_v, dw_v_budget // (h_dim * _F32_BYTES))
  return b_block, min(v_dim, _align_down(max_v))


def _resolve_block_sizes(
    x: jax.Array | jax.ShapeDtypeStruct,
    w: jax.Array | jax.ShapeDtypeStruct,
    b_block_size: int | None,
    v_block_size: int | None,
) -> tuple[int, int]:
  """Validates explicit block sizes or resolves them for the target device."""
  if b_block_size is not None and b_block_size <= 0:
    raise ValueError(f"b_block_size must be positive, got {b_block_size}")
  if v_block_size is not None and v_block_size <= 0:
    raise ValueError(f"v_block_size must be positive, got {v_block_size}")
  b_dim, h_dim = x.shape
  v_dim = w.shape[1]
  if b_block_size is not None and v_block_size is not None:
    return min(b_dim, b_block_size) or 1, min(v_dim, v_block_size) or 1
  elem_bytes = jnp.dtype(jnp.promote_types(x.dtype, w.dtype)).itemsize
  device = _target_device()
  auto_b, auto_v = _choose_block_sizes(
      b_dim,
      h_dim,
      v_dim,
      elem_bytes,
      max_logits_bytes=_max_logits_bytes(),
      is_tpu=device.platform == "tpu",
  )
  return (
      min(b_dim, b_block_size if b_block_size is not None else auto_b) or 1,
      min(v_dim, v_block_size if v_block_size is not None else auto_v) or 1,
  )


def _resolve_bwd_scaling(
    dout: Real[Array, "*"] | float,
    b_dim: int,
    reduction: Literal["sum", "mean", "none"],
) -> tuple[jax.Array | None, jax.Array | None]:
  """Returns (per_row_dout, scalar_scale) for the given reduction."""
  if reduction == "none":
    return (
        jnp.broadcast_to(jnp.asarray(dout, dtype=jnp.float32), (b_dim,)),
        None,
    )
  scale = jnp.asarray(dout, dtype=jnp.float32)
  if reduction == "mean":
    scale = scale / b_dim
  return None, scale


def _target_logits(logits: jax.Array, local_labels: jax.Array) -> jax.Array:
  """Returns float32 target logits for in-range labels, 0 otherwise."""
  v_width = logits.shape[1]
  if v_width == 0:
    return jnp.zeros((logits.shape[0],), dtype=jnp.float32)
  target = jnp.take_along_axis(logits, local_labels[:, None], axis=-1)[
      :, 0
  ].astype(jnp.float32)
  in_range = (local_labels >= 0) & (local_labels < v_width)
  return jnp.where(in_range, target, 0.0)


def _target_logits_masked(
    logits: jax.Array, local_labels: jax.Array
) -> jax.Array:
  """Returns float32 target logits via fused mask-reduce instead of gather."""
  v_width = logits.shape[1]
  mask = local_labels[:, None] == jnp.arange(v_width, dtype=local_labels.dtype)
  return jnp.sum(jnp.where(mask, logits.astype(jnp.float32), 0.0), axis=-1)


def _fwd_batch_chunk(
    x_b: jax.Array,
    labels_b: jax.Array,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Computes (loss_per_sample, lse) for one batch chunk over full vocab."""
  # Keep logits in native dtype for HBM bandwidth; upcast inside logsumexp.
  logits = jnp.dot(x_b, w, preferred_element_type=None)
  lse = jax.nn.logsumexp(logits.astype(jnp.float32), axis=-1)
  return lse - _target_logits(logits, labels_b), lse


def _softmax_grad(
    logits: jax.Array,
    lse_b: jax.Array,
    labels_b: jax.Array,
    num_classes: int,
    dout_b: jax.Array | None,
) -> jax.Array:
  """Computes softmax cross-entropy gradient wrt logits for one block."""
  s_f32 = jnp.exp(logits.astype(jnp.float32) - lse_b[:, None]) - jax.nn.one_hot(
      labels_b, num_classes, dtype=jnp.float32
  )
  s_dtype = logits.dtype
  if dout_b is not None:
    s_f32 = s_f32 * dout_b[:, None]
    # Keep float16 per-sample gradients in float32 to avoid loss-scaling
    # overflow and small-dout underflow; bfloat16 shares float32's exponent.
    if logits.dtype == jnp.float16:
      s_dtype = jnp.float32
  return s_f32.astype(s_dtype)


def _bwd_batch_chunk(
    dout_b: jax.Array | None,
    lse_b: jax.Array,
    x_b: jax.Array,
    labels_b: jax.Array,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Computes unscaled float32 (dx_b, dw_b) for one batch chunk."""
  logits = jnp.dot(x_b, w, preferred_element_type=None)
  s = _softmax_grad(logits, lse_b, labels_b, w.shape[1], dout_b)
  dx_b = jnp.dot(s, w.T, preferred_element_type=jnp.float32)
  dw_b = jnp.dot(x_b.T, s, preferred_element_type=jnp.float32)
  return dx_b, dw_b


def _reduce_loss(
    loss_per_sample: jax.Array,
    reduction: Literal["sum", "mean", "none"],
) -> jax.Array:
  if reduction == "sum":
    return jnp.sum(loss_per_sample, dtype=jnp.float32)
  if reduction == "mean":
    return jnp.mean(loss_per_sample, dtype=jnp.float32)
  return loss_per_sample


def _fwd_batch_only(
    x: jax.Array,
    labels_signed: jax.Array,
    w: jax.Array,
    b_block_size: int,
    reduction: Literal["sum", "mean", "none"],
) -> tuple[jax.Array, jax.Array]:
  """Forward pass over full vocab (unchunked when b_block_size >= b_dim)."""
  b_dim, h_dim = x.shape
  if b_block_size >= b_dim:
    loss_per_sample, lse = _fwd_batch_chunk(x, labels_signed, w)
    return _reduce_loss(loss_per_sample, reduction), lse

  w_dot, x_chunk_dtype = _prepare_gpu_loop_operands(x, w)
  num_full = b_dim // b_block_size
  full_b = num_full * b_block_size
  x_blocks = x[:full_b].reshape(num_full, b_block_size, h_dim)
  labels_blocks = labels_signed[:full_b].reshape(num_full, b_block_size)

  def _body(_, inputs):
    x_b, labels_b = inputs
    x_b = _cast_if_needed(x_b, x_chunk_dtype)
    return None, _fwd_batch_chunk(x_b, labels_b, w_dot)

  _, (loss_blocks, lse_blocks) = jax.lax.scan(
      _body, None, (x_blocks, labels_blocks)
  )
  loss_all = loss_blocks.reshape(full_b)
  lse_all = lse_blocks.reshape(full_b)

  if full_b < b_dim:
    x_tail = _cast_if_needed(x[full_b:], x_chunk_dtype)
    loss_tail, lse_tail = _fwd_batch_chunk(
        x_tail, labels_signed[full_b:], w_dot
    )
    loss_all = jnp.concatenate([loss_all, loss_tail], axis=0)
    lse_all = jnp.concatenate([lse_all, lse_tail], axis=0)

  return _reduce_loss(loss_all, reduction), lse_all


def _bwd_batch_only(
    dout: Real[Array, "*"] | float,
    lse: jax.Array,
    x: jax.Array,
    labels_signed: jax.Array,
    w: jax.Array,
    b_block_size: int,
    reduction: Literal["sum", "mean", "none"],
) -> tuple[jax.Array, jax.Array]:
  """Backward pass over full vocab (unchunked when b_block_size >= b_dim)."""
  b_dim, h_dim = x.shape
  v_dim = w.shape[1]
  x_dtype, w_dtype = x.dtype, w.dtype
  dout_vec, scale = _resolve_bwd_scaling(dout, b_dim, reduction)
  if b_block_size >= b_dim:
    dx, dw = _bwd_batch_chunk(dout_vec, lse, x, labels_signed, w)
    if scale is not None:
      dx, dw = dx * scale, dw * scale
    return dx.astype(x_dtype), dw.astype(w_dtype)

  w_dot, x_chunk_dtype = _prepare_gpu_loop_operands(x, w)
  num_full = b_dim // b_block_size
  full_b = num_full * b_block_size
  x_blocks = x[:full_b].reshape(num_full, b_block_size, h_dim)
  labels_blocks = labels_signed[:full_b].reshape(num_full, b_block_size)
  lse_blocks = lse[:full_b].reshape(num_full, b_block_size)
  dout_blocks = (
      dout_vec[:full_b].reshape(num_full, b_block_size)
      if dout_vec is not None
      else None
  )

  def _body(dw_c, inputs):
    x_b, labels_b, lse_b, dout_b = inputs
    x_b = _cast_if_needed(x_b, x_chunk_dtype)
    dx_b, dw_b = _bwd_batch_chunk(dout_b, lse_b, x_b, labels_b, w_dot)
    if scale is not None:
      dx_b = dx_b * scale
    return dw_c + dw_b, dx_b.astype(x_dtype)

  dw = jnp.zeros((h_dim, v_dim), dtype=jnp.float32)
  dw, dx_blocks = jax.lax.scan(
      _body, dw, (x_blocks, labels_blocks, lse_blocks, dout_blocks)
  )
  dx = dx_blocks.reshape(full_b, h_dim)

  if full_b < b_dim:
    x_tail = _cast_if_needed(x[full_b:], x_chunk_dtype)
    dx_tail, dw_tail = _bwd_batch_chunk(
        dout_vec[full_b:] if dout_vec is not None else None,
        lse[full_b:],
        x_tail,
        labels_signed[full_b:],
        w_dot,
    )
    if scale is not None:
      dx_tail = dx_tail * scale
    dw = dw + dw_tail
    dx = jnp.concatenate([dx, dx_tail.astype(x_dtype)], axis=0)

  if scale is not None:
    dw = dw * scale
  return dx, dw.astype(w_dtype)


def _fwd_2d_vocab_block(
    lse_all: jax.Array,
    target_all: jax.Array,
    w_v: jax.Array,
    v_start: jax.Array | int,
    x_padded: jax.Array,
    labels_padded: jax.Array,
    b_block_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Accumulates (lse_all, target_all) for one vocab block across batches."""
  b_dim_padded, h_dim = x_padded.shape
  num_b_blocks = b_dim_padded // b_block_size
  if num_b_blocks == 1:
    logits = jnp.dot(x_padded, w_v, preferred_element_type=None)
    return (
        jnp.logaddexp(
            lse_all, jax.nn.logsumexp(logits.astype(jnp.float32), axis=-1)
        ),
        target_all + _target_logits_masked(logits, labels_padded - v_start),
    )

  def _b_step(i, carry):
    lse_c, target_c = carry
    b_start = i * b_block_size
    x_b = jax.lax.dynamic_slice(x_padded, (b_start, 0), (b_block_size, h_dim))
    labels_b = jax.lax.dynamic_slice(labels_padded, (b_start,), (b_block_size,))
    logits = jnp.dot(x_b, w_v, preferred_element_type=None)
    lse_b = jnp.logaddexp(
        jax.lax.dynamic_slice(lse_c, (b_start,), (b_block_size,)),
        jax.nn.logsumexp(logits.astype(jnp.float32), axis=-1),
    )
    target_b = jax.lax.dynamic_slice(
        target_c, (b_start,), (b_block_size,)
    ) + _target_logits_masked(logits, labels_b - v_start)
    lse_c = jax.lax.dynamic_update_slice(lse_c, lse_b, (b_start,))
    target_c = jax.lax.dynamic_update_slice(target_c, target_b, (b_start,))
    return lse_c, target_c

  if num_b_blocks > 0:
    lse_all, target_all = jax.lax.fori_loop(
        0, num_b_blocks, _b_step, (lse_all, target_all)
    )
  return lse_all, target_all


def _bwd_2d_vocab_block(
    dx_acc: jax.Array,
    dw: jax.Array,
    w_v: jax.Array,
    v_start: jax.Array | int,
    x_padded: jax.Array,
    labels_padded: jax.Array,
    lse_padded: jax.Array,
    dout_padded: jax.Array | None,
    b_block_size: int,
    scale: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
  """Accumulates backward grads for one vocab block across all batch blocks."""
  b_dim_padded, h_dim = x_padded.shape
  v_width = w_v.shape[1]
  num_b_blocks = b_dim_padded // b_block_size
  if num_b_blocks == 1:
    logits = jnp.dot(x_padded, w_v, preferred_element_type=None)
    s = _softmax_grad(
        logits, lse_padded, labels_padded - v_start, v_width, dout_padded
    )
    dx_acc = dx_acc + jnp.dot(s, w_v.T, preferred_element_type=jnp.float32)
    dw_v = jnp.dot(x_padded.T, s, preferred_element_type=jnp.float32)
    if scale is not None:
      dw_v = dw_v * scale
    dw = jax.lax.dynamic_update_slice(dw, dw_v.astype(w_v.dtype), (0, v_start))
    return dx_acc, dw

  def _b_step(i, b_carry):
    dx_c, dw_v = b_carry
    b_start = i * b_block_size
    x_b = jax.lax.dynamic_slice(x_padded, (b_start, 0), (b_block_size, h_dim))
    labels_b = jax.lax.dynamic_slice(labels_padded, (b_start,), (b_block_size,))
    lse_b = jax.lax.dynamic_slice(lse_padded, (b_start,), (b_block_size,))
    dout_b = (
        jax.lax.dynamic_slice(dout_padded, (b_start,), (b_block_size,))
        if dout_padded is not None
        else None
    )
    logits_bv = jnp.dot(x_b, w_v, preferred_element_type=None)
    s_bv = _softmax_grad(logits_bv, lse_b, labels_b - v_start, v_width, dout_b)
    dx_b = jax.lax.dynamic_slice(
        dx_c, (b_start, 0), (b_block_size, h_dim)
    ) + jnp.dot(s_bv, w_v.T, preferred_element_type=jnp.float32)
    dx_c = jax.lax.dynamic_update_slice(dx_c, dx_b, (b_start, 0))
    dw_v = dw_v + jnp.dot(x_b.T, s_bv, preferred_element_type=jnp.float32)
    return dx_c, dw_v

  dw_v = jnp.zeros((h_dim, v_width), dtype=jnp.float32)
  # Guard against tracing a zero-trip dynamic_slice when b_dim == 0.
  if num_b_blocks > 0:
    dx_acc, dw_v = jax.lax.fori_loop(0, num_b_blocks, _b_step, (dx_acc, dw_v))
  if scale is not None:
    dw_v = dw_v * scale
  dw = jax.lax.dynamic_update_slice(dw, dw_v.astype(w_v.dtype), (0, v_start))
  return dx_acc, dw


def _linear_softmax_cross_entropy_loss_fwd_xla(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    b_block_size: int | None = None,
    v_block_size: int | None = None,
) -> tuple[Real[Array, "*"], Real[Array, "B"]]:
  """XLA forward pass for linear softmax cross-entropy loss."""
  _validate_reduction(reduction)
  b_dim, h_dim = x.shape
  v_dim = w.shape[1]
  b_block_size, v_block_size = _resolve_block_sizes(
      x, w, b_block_size, v_block_size
  )
  labels_signed = _to_signed_labels(labels)
  if v_block_size >= v_dim:
    return _fwd_batch_only(x, labels_signed, w, b_block_size, reduction)

  x_padded = shape.pad_to_next_multiple_of(x, b_block_size, axis=0)
  labels_padded = shape.pad_to_next_multiple_of(
      labels_signed, b_block_size, axis=0, pad_value=-1
  )
  b_dim_padded = x_padded.shape[0]
  lse_all = jnp.full((b_dim_padded,), -jnp.inf, dtype=jnp.float32)
  target_all = jnp.zeros((b_dim_padded,), dtype=jnp.float32)
  num_full_v = v_dim // v_block_size
  v_tail_start = num_full_v * v_block_size

  def _v_step(j, carry):
    v_start = j * v_block_size
    w_v = jax.lax.dynamic_slice(w, (0, v_start), (h_dim, v_block_size))
    return _fwd_2d_vocab_block(
        carry[0],
        carry[1],
        w_v,
        v_start,
        x_padded,
        labels_padded,
        b_block_size,
    )

  lse_all, target_all = jax.lax.fori_loop(
      0, num_full_v, _v_step, (lse_all, target_all)
  )

  if v_dim % v_block_size > 0:
    lse_all, target_all = _fwd_2d_vocab_block(
        lse_all,
        target_all,
        w[:, v_tail_start:],
        v_tail_start,
        x_padded,
        labels_padded,
        b_block_size,
    )

  lse = lse_all[:b_dim]
  loss_per_sample = lse - target_all[:b_dim]
  return _reduce_loss(loss_per_sample, reduction), lse


def _linear_softmax_cross_entropy_loss_bwd_xla(
    dout: Real[Array, "*"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    b_block_size: int | None = None,
    v_block_size: int | None = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  """XLA backward pass for linear softmax cross-entropy loss."""
  _validate_reduction(reduction)
  b_dim, h_dim = x.shape
  v_dim = w.shape[1]
  b_block_size, v_block_size = _resolve_block_sizes(
      x, w, b_block_size, v_block_size
  )
  labels_signed = _to_signed_labels(labels)
  if v_block_size >= v_dim:
    return _bwd_batch_only(
        dout, lse, x, labels_signed, w, b_block_size, reduction
    )

  x_padded = shape.pad_to_next_multiple_of(x, b_block_size, axis=0)
  labels_padded = shape.pad_to_next_multiple_of(
      labels_signed, b_block_size, axis=0, pad_value=-1
  )
  lse_padded = shape.pad_to_next_multiple_of(
      lse, b_block_size, axis=0, pad_value=jnp.inf
  )
  dout_vec, scale = _resolve_bwd_scaling(dout, b_dim, reduction)
  dout_padded = (
      shape.pad_to_next_multiple_of(dout_vec, b_block_size, axis=0)
      if dout_vec is not None
      else None
  )

  # Vocab-outer loop keeps the f32 dw_v accumulator bounded to [H, v_block].
  # Align dw's minor dim to _BLOCK_ALIGN (128) so dynamic_update_slice stays
  # TPU tile-aligned instead of falling back to an unaligned sub-tile copy.
  v_dw_padded = _align_up(v_dim)
  dx = jnp.zeros((x_padded.shape[0], h_dim), dtype=jnp.float32)
  dw = jnp.zeros((h_dim, v_dw_padded), dtype=w.dtype)
  num_full_v = v_dim // v_block_size
  v_tail_start = num_full_v * v_block_size

  def _v_step(j, carry):
    v_start = j * v_block_size
    w_v = jax.lax.dynamic_slice(w, (0, v_start), (h_dim, v_block_size))
    return _bwd_2d_vocab_block(
        carry[0],
        carry[1],
        w_v,
        v_start,
        x_padded,
        labels_padded,
        lse_padded,
        dout_padded,
        b_block_size,
        scale,
    )

  dx, dw = jax.lax.fori_loop(0, num_full_v, _v_step, (dx, dw))

  if v_dim % v_block_size > 0:
    dx, dw = _bwd_2d_vocab_block(
        dx,
        dw,
        w[:, v_tail_start:],
        v_tail_start,
        x_padded,
        labels_padded,
        lse_padded,
        dout_padded,
        b_block_size,
        scale,
    )

  dx = dx[:b_dim, :]
  if v_dw_padded > v_dim:
    dw = dw[:, :v_dim]
  if scale is not None:
    dx = dx * scale
  return dx.astype(x.dtype), dw


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearSoftmaxCrossEntropyLoss[C](
    op.Op[Any, jax.Array, Residuals, C, None]
):
  """Linear Softmax Cross-Entropy Loss op using XLA.

  Stays on `NullConfig` so `xla` bypasses autotuning cache lookups; under
  `jax.vmap`, the logit chunk budget applies per slice.
  """

  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self, "vjp", LinearSoftmaxCrossEntropyLossVjp(config=self.config)
      )

  @override
  def _fwd(
      self,
      x: Real[Array, "B H"],
      labels: Integer[Array, "B"],
      w: Real[Array, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      config: C,
      return_residuals: bool,
  ) -> tuple[jax.Array, Residuals | None]:
    del config
    loss, lse = _linear_softmax_cross_entropy_loss_fwd_xla(
        x, labels, w, reduction=reduction
    )
    return loss, (lse,) if return_residuals else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearSoftmaxCrossEntropyLossVjp[C](op.Op[Any, Any, None, C, None]):
  """Linear Softmax Cross-Entropy Loss VJP op using XLA."""

  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  def _fwd(
      self,
      residuals: Residuals,
      out: jax.Array,
      dout: Real[Array, "*"],
      x: Real[Array, "B H"],
      labels: Integer[Array, "B"],
      w: Real[Array, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      config: C,
      return_residuals: bool,
  ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
    del out, config, return_residuals
    (lse,) = residuals
    x_grad, w_grad = _linear_softmax_cross_entropy_loss_bwd_xla(
        dout, lse, x, labels, w, reduction=reduction
    )
    labels_grad = jnp.zeros_like(labels)
    return (x_grad, labels_grad, w_grad), None
