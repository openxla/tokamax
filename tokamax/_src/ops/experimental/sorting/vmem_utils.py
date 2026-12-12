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
"""Shared VMEM layout, float32/bfloat16 key bijection, and VREG helpers.

TPU vector registers (VREGs) hold 32-bit values in `(8, 128)` tiles (8 sublanes
of 128 lanes = 1,024 elements = 4 KiB). This module provides the common building
blocks used across VMEM and HBM sorting kernels:
  - Padding 1D and `(8, 128)` inputs into `(8 * num_blocks, 128)` VMEM tiles,
    valid masks, Pallas VMEM kernel runners, and `(1, 4)` SMEM flag helpers.
  - Lossless FTZ/DAZ-free `bfloat16` bitcast and 32-bit shift conversions
    (`bf16_to_u16_bits`, `u16_to_bf16_bits`, `bf16_to_f32_bits`,
    `f32_to_bf16_bits`) with `custom_vmap` support.
  - Order-preserving `float32 <-> int32` bit encodings (including 1-word
    zero-gap arrival tags for `is_stable=True`), special-float detection, and
    DAZ-free `exact_fallback_sort`.
  - Single-VREG sublane broadcast, 1,024-element barrel rotation, MXU
    prefix-sum matrix construction, and VPU tree reductions.
"""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

VREG_SUBLANES = 8
VREG_LANES = 128
PAGE_ELEMS = VREG_SUBLANES * VREG_LANES  # 1,024 elements (4 KiB)
TILE_ROWS = 128
TILE_ELEMS = TILE_ROWS * VREG_LANES  # 16,384 elements (64 KiB)
VMEM_MAX_ELEMS = 1_048_576  # 1M elements (4 MiB)
PAD_I32 = 0x7FFFFFFF


@dataclasses.dataclass(frozen=True)
class PaddedVmemShape:
  """Metadata for restoring a padded `(8 * K, 128)` VMEM tensor to user shape.

  Attributes:
    x_2d: Padded 2D input tensor with shape `(8 * num_blocks, 128)`.
    orig_shape: Original shape of the caller's input tensor.
    valid_elems: Number of unpadded elements in `x`.
    active_rows: Number of 128-element rows containing at least one valid value.
    is_single_row_128: True when a 1D input with `n <= 128` was broadcast across
      all 8 sublanes of a single `(8, 128)` VREG.
    is_global_sort: True when sorting across the entire 2D tensor (1D input),
      False when sorting each 128-element row independently.
  """

  x_2d: jax.Array
  orig_shape: tuple[int, ...]
  valid_elems: int
  active_rows: int
  is_single_row_128: bool
  is_global_sort: bool


def validate_vmem_sort_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
  """Validates that `dtype` is supported by 32-bit VMEM/HBM sort kernels."""
  j_dtype = jnp.dtype(dtype)
  if j_dtype not in (jnp.float32, jnp.int32):
    raise NotImplementedError(
        f"Unsupported dtype for TPU sort kernel: {j_dtype}. Expected float32"
        " or int32."
    )
  return j_dtype


def pad_value_for_dtype(dtype: jax.typing.DTypeLike) -> jax.Array:
  """Returns a sentinel value sorting after every valid element of `dtype`."""
  # On stable and masked paths all real `float32` NaNs canonicalize to
  # `0x7FC00000` (or `0x7FA00000 | tag` when `is_stable=True`), leaving
  # `0x7FFFFFFF` strictly larger than `+inf` and canonical `NaN` so tail
  # padding never mixes with user data. Unstable unmasked `float32` paths
  # (`is_pad=None`) leave user `0x7FFFFFFF` NaNs intact at the NaN tail.
  j_dtype = jnp.dtype(dtype)
  if j_dtype == jnp.float32:
    return jax.lax.bitcast_convert_type(jnp.int32(PAD_I32), jnp.float32)
  if jnp.issubdtype(j_dtype, jnp.floating):
    if j_dtype.itemsize == 2:
      return jax.lax.bitcast_convert_type(jnp.uint16(0x7FFF), j_dtype)
    if j_dtype.itemsize == 8:
      if not jax.config.jax_enable_x64:
        raise NotImplementedError(
            f"Unsupported 64-bit floating dtype without x64 enabled: {j_dtype}"
        )
      return jax.lax.bitcast_convert_type(
          jnp.uint64(0x7FFFFFFFFFFFFFFF), j_dtype
      )
    raise NotImplementedError(f"Unsupported floating dtype: {j_dtype}")
  if jnp.issubdtype(j_dtype, jnp.integer):
    return jnp.asarray(jnp.iinfo(j_dtype).max, dtype=j_dtype)
  raise NotImplementedError(f"Unsupported dtype for sort padding: {j_dtype}")


def pad_block_8x128(dtype: jax.typing.DTypeLike) -> jax.Array:
  """Returns an `(8, 128)` VREG filled with `pad_value_for_dtype(dtype)`."""
  j_dtype = jnp.dtype(dtype)
  if j_dtype == jnp.float32:
    return jax.lax.bitcast_convert_type(
        jnp.full((VREG_SUBLANES, VREG_LANES), PAD_I32, dtype=jnp.int32),
        jnp.float32,
    )
  return jnp.full(
      (VREG_SUBLANES, VREG_LANES), pad_value_for_dtype(j_dtype), dtype=j_dtype
  )


def pad_to_vmem_2d(
    x: jax.Array,
    dimension: int,
    *,
    pow2_blocks: bool = False,
) -> PaddedVmemShape:
  """Pads a 1D or `(8, 128)` array into `(8 * num_blocks, 128)` VMEM tiles.

  Args:
    x: 1D input array or `(8, 128)` VREG array.
    dimension: Axis along which to sort (`-1` or `0` for 1D; `-1` or `1` for
      `(8, 128)`).
    pow2_blocks: If True, pads the block count up to a power of two.

  Returns:
    `PaddedVmemShape` containing the `(rows, 128)` array and unpadding metadata.
  """
  orig_shape = x.shape
  if orig_shape == (VREG_SUBLANES, VREG_LANES) and dimension in (-1, 1):
    return PaddedVmemShape(
        x_2d=x,
        orig_shape=orig_shape,
        valid_elems=x.size,
        active_rows=VREG_SUBLANES,
        is_single_row_128=False,
        is_global_sort=False,
    )
  if len(orig_shape) != 1 or dimension not in (-1, 0):
    raise ValueError(f"Unsupported shape={orig_shape} and axis={dimension}.")

  n = orig_shape[0]
  pad_val = pad_value_for_dtype(x.dtype)
  if n <= VREG_LANES:
    x_128 = (
        jnp.pad(x, (0, VREG_LANES - n), constant_values=pad_val)
        if n < VREG_LANES
        else x
    )
    x_2d = jnp.broadcast_to(
        x_128.reshape((1, VREG_LANES)), (VREG_SUBLANES, VREG_LANES)
    )
    return PaddedVmemShape(
        x_2d=x_2d,
        orig_shape=orig_shape,
        valid_elems=n,
        active_rows=1,
        is_single_row_128=True,
        is_global_sort=False,
    )

  num_units = max((n + PAGE_ELEMS - 1) // PAGE_ELEMS, 1)
  if pow2_blocks:
    num_units = 1 << (num_units - 1).bit_length()
  padded_n = num_units * PAGE_ELEMS
  x_padded = (
      jnp.pad(x, (0, padded_n - n), constant_values=pad_val)
      if n < padded_n
      else x
  )
  return PaddedVmemShape(
      x_2d=x_padded.reshape((padded_n // VREG_LANES, VREG_LANES)),
      orig_shape=orig_shape,
      valid_elems=n,
      active_rows=max((n + VREG_LANES - 1) // VREG_LANES, 1),
      is_single_row_128=False,
      is_global_sort=True,
  )


def valid_mask_2d(padded: PaddedVmemShape) -> jax.Array | None:
  """Returns boolean mask of valid entries in `padded.x_2d`, or `None`."""
  if padded.is_single_row_128:
    if padded.valid_elems >= VREG_LANES:
      return None
    cols = jax.lax.broadcasted_iota(jnp.int32, (VREG_SUBLANES, VREG_LANES), 1)
    return cols < jnp.int32(padded.valid_elems)
  if padded.valid_elems < padded.x_2d.size:
    rows = jax.lax.broadcasted_iota(jnp.int32, padded.x_2d.shape, 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, padded.x_2d.shape, 1)
    return ((rows << jnp.int32(7)) + cols) < jnp.int32(padded.valid_elems)
  return None


def write_smem_flag(flag_ref: Any, value: jax.Array | int) -> None:
  """Writes scalar `int32` `value` to column 0 of a `(1, 4)` SMEM flag."""
  # Zero unused columns `1..3` for Pallas SMEM alignment.
  zero = jnp.int32(0)
  flag_ref[0, 0] = jnp.int32(value)
  flag_ref[0, 1] = zero
  flag_ref[0, 2] = zero
  flag_ref[0, 3] = zero


_BF16_STREAM_BLOCK_ELEMS = 65_536
_BF16_STREAM_CHUNK_ELEMS = 8_192
_BF16_1D_MAX_CHUNK_ELEMS = 1_073_741_824  # 2^30 (keeps 1D block offset < 2^31)


def _is_tpu_backend() -> bool:
  """Returns True when the active default JAX backend is TPU."""
  try:
    return jax.default_backend() == "tpu"
  except RuntimeError:
    return False


def _stream_tpu(
    x: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    chunk_fn: Callable[[Any, Any, int, int], None],
    name: str,
) -> jax.Array:
  """Streams an arbitrary-rank array through a 1D Pallas TPU kernel.

  Flattens `x` to 1D and restores `x.shape` on exit (the `bfloat16` callers
  restrict `_stream_tpu` to `ndim <= 1` so rank-`>= 2` arrays use a layout-
  preserving `pl.ANY` DMA bitcast instead of a reshape). Splits inputs `> 2^30`
  elements into `2^30`-element chunks to avoid 32-bit block-offset overflow up
  to `32B` elements; note that `jnp.concatenate` temporarily holds both the
  chunks and the concatenated output in HBM above `2^30` elements.

  Args:
    x: Input TPU array.
    out_dtype: Output element dtype.
    chunk_fn: Per-chunk kernel body `(in_ref, out_ref, offset, size)`.
    name: Pallas kernel name.

  Returns:
    Transformed array with the same shape as `x` and dtype `out_dtype`.
  """
  orig_shape = x.shape
  out_j_dtype = jnp.dtype(out_dtype)
  if x.size == 0:
    return jnp.empty(orig_shape, dtype=out_j_dtype)
  x_1d = x.reshape((-1,))
  total = x_1d.shape[0]
  if total > _BF16_1D_MAX_CHUNK_ELEMS:
    parts = [
        _stream_tpu(
            x_1d[start : min(start + _BF16_1D_MAX_CHUNK_ELEMS, total)],
            out_j_dtype,
            chunk_fn,
            name,
        )
        for start in range(0, total, _BF16_1D_MAX_CHUNK_ELEMS)
    ]
    return jnp.concatenate(parts, axis=0).reshape(orig_shape)

  if total <= _BF16_STREAM_CHUNK_ELEMS:
    block = ((total + PAGE_ELEMS - 1) // PAGE_ELEMS) * PAGE_ELEMS
    chunk = block
  else:
    block = min(
        ((total + _BF16_STREAM_CHUNK_ELEMS - 1) // _BF16_STREAM_CHUNK_ELEMS)
        * _BF16_STREAM_CHUNK_ELEMS,
        _BF16_STREAM_BLOCK_ELEMS,
    )
    chunk = _BF16_STREAM_CHUNK_ELEMS
  grid = ((total + block - 1) // block,)

  def _kernel(in_ref, out_ref):
    if block == chunk:
      chunk_fn(in_ref, out_ref, 0, block)
    else:
      for off in range(0, block, chunk):
        chunk_fn(in_ref, out_ref, off, chunk)

  out_1d = pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((total,), out_j_dtype),
      grid=grid,
      in_specs=[pl.BlockSpec((block,), lambda i: (i,))],
      out_specs=pl.BlockSpec((block,), lambda i: (i,)),
      name=name,
  )(x_1d)
  return out_1d.reshape(orig_shape)


def _elementwise_custom_vmap(
    fn: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
  """Wraps an elementwise op so `jax.vmap` applies `fn` to the full batch."""
  # Prevents `vmap` from lowering elementwise `bfloat16` Pallas calls into
  # batched XLA copies that flush subnormals or quiet NaNs.
  wrapped = jax.custom_batching.custom_vmap(fn)

  @wrapped.def_vmap
  def _vmap_rule(axis_size, in_batched, x):
    del axis_size
    (is_batched,) = in_batched
    return wrapped(x), is_batched

  return wrapped


def _bitcast_16bit_tpu(
    x: jax.Array, out_dtype: jax.typing.DTypeLike, name: str
) -> jax.Array:
  """Bitcasts 16-bit `bfloat16 <-> uint16` without TPU subnormal FTZ."""
  out_j_dtype = jnp.dtype(out_dtype)
  if x.size == 0:
    return jnp.empty(x.shape, dtype=out_j_dtype)
  if x.ndim >= 2:
    # Keep `pl.ANY` layout for rank >= 2 so XLA does not insert a `bf16`
    # copy that flushes subnormals or quiets NaNs.
    def _dma_kernel(in_ref, out_ref):
      def _body(sem):
        pltpu.async_copy(in_ref.bitcast(out_j_dtype), out_ref, sem).wait()

      pl.run_scoped(_body, pltpu.SemaphoreType.DMA)

    return pl.pallas_call(
        _dma_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, out_j_dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        name=name,
    )(x)

  def _chunk(in_ref, out_ref, off, size):
    sl = pl.ds(off, size)
    out_ref[sl] = jax.lax.bitcast_convert_type(in_ref[sl], out_j_dtype)

  return _stream_tpu(x, out_j_dtype, _chunk, name)


@_elementwise_custom_vmap
def bf16_to_u16_bits(x: jax.Array) -> jax.Array:
  """Reinterprets `bfloat16` bits as `uint16` without TPU subnormal FTZ."""
  if x.dtype != jnp.bfloat16:
    raise ValueError(f"Expected bfloat16 input, got {x.dtype}.")
  if not _is_tpu_backend():
    return jax.lax.bitcast_convert_type(x, jnp.uint16)
  return _bitcast_16bit_tpu(x, jnp.uint16, "bf16_to_u16_bits")


@_elementwise_custom_vmap
def u16_to_bf16_bits(x: jax.Array) -> jax.Array:
  """Reinterprets `uint16` bits as `bfloat16` without TPU subnormal FTZ."""
  if x.dtype != jnp.uint16:
    raise ValueError(f"Expected uint16 input, got {x.dtype}.")
  if not _is_tpu_backend():
    return jax.lax.bitcast_convert_type(x, jnp.bfloat16)
  return _bitcast_16bit_tpu(x, jnp.bfloat16, "u16_to_bf16_bits")


@_elementwise_custom_vmap
def bf16_to_f32_bits(x: jax.Array) -> jax.Array:
  """Widens `bfloat16` to `float32` via lossless 16-bit left shift."""
  if x.dtype != jnp.bfloat16:
    raise ValueError(f"Expected bfloat16 input, got {x.dtype}.")
  if not _is_tpu_backend() or x.ndim >= 2:
    u16 = bf16_to_u16_bits(x)
    u32 = u16.astype(jnp.uint32)
    return jax.lax.bitcast_convert_type(u32 << jnp.uint32(16), jnp.float32)

  def _chunk(in_ref, out_ref, off, size):
    sl = pl.ds(off, size)
    u32 = jax.lax.bitcast_convert_type(in_ref[sl], jnp.uint16).astype(
        jnp.uint32
    )
    out_ref[sl] = jax.lax.bitcast_convert_type(
        u32 << jnp.uint32(16), jnp.float32
    )

  return _stream_tpu(x, jnp.float32, _chunk, "bf16_to_f32_bits")


@_elementwise_custom_vmap
def f32_to_bf16_bits(x: jax.Array) -> jax.Array:
  """Narrows `float32` to `bfloat16` by truncating the low 16 mantissa bits.

  Lossless inverse of `bf16_to_f32_bits` (preserving subnormals and NaN
  payloads without rounding or TPU FTZ).
  """
  if x.dtype != jnp.float32:
    raise ValueError(f"Expected float32 input, got {x.dtype}.")
  if not _is_tpu_backend() or x.ndim >= 2:
    u32 = jax.lax.bitcast_convert_type(x, jnp.uint32)
    u16 = jax.lax.shift_right_logical(u32, jnp.uint32(16)).astype(jnp.uint16)
    return u16_to_bf16_bits(u16)

  def _chunk(in_ref, out_ref, off, size):
    sl = pl.ds(off, size)
    u32 = jax.lax.bitcast_convert_type(in_ref[sl], jnp.uint32)
    u16 = jax.lax.shift_right_logical(u32, jnp.uint32(16)).astype(jnp.uint16)
    out_ref[sl] = jax.lax.bitcast_convert_type(u16, jnp.bfloat16)

  return _stream_tpu(x, jnp.bfloat16, _chunk, "f32_to_bf16_bits")


def unpad_from_vmem_2d(
    out_2d: jax.Array,
    padded: PaddedVmemShape,
) -> jax.Array:
  """Restores a sorted `(8 * num_blocks, 128)` tensor to `padded.orig_shape`."""
  if padded.is_single_row_128:
    return out_2d[0, : padded.valid_elems]
  if len(padded.orig_shape) == 1:
    return out_2d.reshape(-1)[: padded.valid_elems]
  return out_2d.reshape(padded.orig_shape)


def run_vmem_pallas_kernel(
    x_2d: jax.Array,
    kernel_fn: Callable[..., None],
    name: str,
    scratch_shapes: Sequence[Any] = (),
) -> jax.Array:
  """Runs `kernel_fn` on `(rows, 128)` input `x_2d` staged in VMEM."""
  return pl.pallas_call(
      kernel_fn,
      out_shape=jax.ShapeDtypeStruct(x_2d.shape, x_2d.dtype),
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=list(scratch_shapes),
      name=name,
  )(x_2d)


def run_vmem_pallas_kernel_with_flag(
    x_2d: jax.Array,
    kernel_fn: Callable[..., None],
    name: str,
    scratch_shapes: Sequence[Any] = (),
    *,
    output_in_vmem: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Runs `kernel_fn` returning `(out_2d, flag_8x128_vmem)`.

  Keeps the `(8, 128)` special-float flag explicitly in `pltpu.VMEM` to avoid
  an HBM roundtrip. When `output_in_vmem=True` (default for 1D VMEM kernels),
  also pins `out_2d` to `pltpu.VMEM` so downstream `jax.lax.cond` fallback
  branches cannot force XLA Memory Space Assignment to spill `out_2d` to HBM.
  Set `output_in_vmem=False` for `jax.vmap`-batched callers whose stacked
  outputs exceed VMEM capacity.

  Args:
    x_2d: Padded 2D VMEM input array.
    kernel_fn: Pallas kernel taking `(x_ref, out_ref, flag_ref, *scratch)`.
    name: Kernel name for profiling and compilation caches.
    scratch_shapes: Optional Pallas scratch buffer declarations.
    output_in_vmem: Whether to constrain `out_2d` to `pltpu.VMEM`.

  Returns:
    Tuple `(out_2d, flag_8x128_vmem)`.
  """
  out_shape_0 = (
      pltpu.VMEM(x_2d.shape, x_2d.dtype)
      if output_in_vmem
      else jax.ShapeDtypeStruct(x_2d.shape, x_2d.dtype)
  )
  return pl.pallas_call(
      kernel_fn,
      out_shape=[
          out_shape_0,
          pltpu.VMEM((VREG_SUBLANES, VREG_LANES), jnp.int32),
      ],
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=[
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
      ],
      scratch_shapes=list(scratch_shapes),
      name=name,
  )(x_2d)


def is_special_f32_stable_bits(
    x_f32: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
  """Returns boolean mask of `float32` subnormals or non-canonical NaNs."""
  # Standard `±0.0`, normals, `±inf`, and canonical `±NaN` (`0x7FC00000` /
  # `0xFFC00000`) return False because 1-word `encode_zero_gap_with_gidx`
  # handles them bit-exact.
  bits = jax.lax.bitcast_convert_type(x_f32, jnp.int32)
  abs_bits = bits & jnp.int32(0x7FFFFFFF)
  is_subnormal = (abs_bits > jnp.int32(0)) & (abs_bits < jnp.int32(0x00800000))
  is_noncanon_nan = (abs_bits > jnp.int32(0x7F800000)) & (
      abs_bits != jnp.int32(0x7FC00000)
  )
  special = is_subnormal | is_noncanon_nan
  return special if valid_mask is None else (special & valid_mask)


def reduce_bool_mask_8x128_i32(mask_2d: jax.Array) -> jax.Array:
  """Reduces a `(8*K, 128)` boolean mask by OR-ing blocks to `(8, 128)` i32."""
  if (
      mask_2d.ndim != 2
      or mask_2d.shape[1] != VREG_LANES
      or mask_2d.shape[0] <= 0
      or mask_2d.shape[0] % VREG_SUBLANES != 0
  ):
    raise ValueError(
        "reduce_bool_mask_8x128_i32 expects shape (8 * K, 128) with K >= 1,"
        f" got {mask_2d.shape}."
    )
  num_blocks = mask_2d.shape[0] // VREG_SUBLANES
  blocks = [
      mask_2d[b * VREG_SUBLANES : (b + 1) * VREG_SUBLANES, :]
      for b in range(num_blocks)
  ]
  while len(blocks) > 1:
    nxt = [blocks[i] | blocks[i + 1] for i in range(0, len(blocks) - 1, 2)]
    if len(blocks) % 2 == 1:
      nxt.append(blocks[-1])
    blocks = nxt
  return blocks[0].astype(jnp.int32)


def special_f32_mask_8x128_i32(
    x_f32: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
  """Reduces `is_special_f32_stable_bits` on `(8*K, 128)` to `(8, 128)` i32."""
  return reduce_bool_mask_8x128_i32(
      is_special_f32_stable_bits(x_f32, valid_mask)
  )


def exact_fallback_sort(
    x: jax.Array,
    *,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """Pure-JAX sort preserving `float32`/`bfloat16` subnormals and NaN bits.

  For `float32` and `bfloat16`, sorts on signed-sortable `int32` keys while
  carrying raw values as payload; other dtypes delegate directly to
  `jax.lax.sort`.

  Args:
    x: Input array of any shape and supported dtype.
    dimension: Axis along which to sort.
    is_stable: Whether equal keys preserve input arrival order.

  Returns:
    Sorted array with the same shape and dtype as `x`.
  """
  # Sorting on `int32` order-preserving keys while carrying `x` as payload
  # avoids TPU floating-point subnormal DAZ and preserves exact bit patterns.
  j_dtype = jnp.dtype(x.dtype)
  if j_dtype in (jnp.float32, jnp.bfloat16):
    is_bf16 = j_dtype == jnp.bfloat16
    f32_bits = bf16_to_f32_bits(x) if is_bf16 else x
    keys = to_signed_sortable_i32(
        f32_bits, jnp.float32, canonicalize_neg_zero=True, is_pad=False
    )
    _, sorted_vals = jax.lax.sort(
        [keys, f32_bits], dimension=dimension, is_stable=is_stable, num_keys=1
    )
    return f32_to_bf16_bits(sorted_vals) if is_bf16 else sorted_vals
  return jax.lax.sort(x, dimension=dimension, is_stable=is_stable)


def _stage_fallback_to_vmem(x: jax.Array) -> jax.Array:
  """Copies an aligned fallback sort result into `pltpu.VMEM` on TPU."""
  if not _is_tpu_backend():
    return x
  is_1d_aligned = x.ndim == 1 and x.size > 0 and x.size % VREG_LANES == 0
  is_2d_aligned = (
      x.ndim == 2
      and x.shape[0] > 0
      and x.shape[0] % VREG_SUBLANES == 0
      and x.shape[1] == VREG_LANES
  )
  if is_1d_aligned or is_2d_aligned:
    x_hbm = pltpu.with_memory_space_constraint(x, pltpu.HBM)
    return pl.pallas_call(
        pltpu.sync_copy,
        out_shape=pltpu.VMEM(x.shape, x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        name="fallback_stage_to_vmem",
    )(x_hbm)
  return x


def select_vmem_or_exact_fallback(
    flag_vmem: jax.Array,
    x: jax.Array,
    vmem_result: jax.Array,
    *,
    dimension: int = -1,
) -> jax.Array:
  """Selects `exact_fallback_sort(x)` when `flag_vmem` is non-zero.

  Stages aligned TPU fallback results into `pltpu.VMEM` so both `jax.lax.cond`
  branches agree on VMEM placement and XLA Memory Space Assignment does not
  spill `vmem_result` to HBM on the fast path.

  Args:
    flag_vmem: `(8, 128)` `int32` special-float indicator mask in VMEM.
    x: Original input array to pass to `exact_fallback_sort` if needed.
    vmem_result: Fast-path sorted result produced by the VMEM kernel.
    dimension: Axis along which to sort in the fallback path.

  Returns:
    Sorted array with the same shape and dtype as `x`.
  """
  def _fallback() -> jax.Array:
    return _stage_fallback_to_vmem(
        exact_fallback_sort(x, dimension=dimension, is_stable=True)
    )

  return jax.lax.cond(
      jnp.any(flag_vmem != jnp.int32(0)),
      _fallback,
      lambda: vmem_result,
  )


def _canonicalize_f32_bits(
    x: jax.Array,
    canonicalize_neg_zero: bool,
    is_pad: jax.Array | bool | None,
) -> jax.Array:
  """Bitcasts `float32` to `int32`, canonicalizing NaNs and optional `-0.0`."""
  bits = jax.lax.bitcast_convert_type(x, jnp.int32)
  abs_bits = bits & jnp.int32(0x7FFFFFFF)
  if isinstance(is_pad, bool):
    if is_pad:
      bits = jnp.full_like(bits, jnp.int32(PAD_I32))
    else:
      is_real_nan = abs_bits > jnp.int32(0x7F800000)
      bits = jnp.where(is_real_nan, jnp.int32(0x7FC00000), bits)
  elif is_pad is None:
    is_real_nan = (abs_bits > jnp.int32(0x7F800000)) & (
        bits != jnp.int32(PAD_I32)
    )
    bits = jnp.where(is_real_nan, jnp.int32(0x7FC00000), bits)
  else:
    is_pad_arr = jnp.asarray(is_pad, dtype=jnp.bool_)
    is_real_nan = (abs_bits > jnp.int32(0x7F800000)) & (~is_pad_arr)
    bits = jnp.where(
        is_pad_arr,
        jnp.int32(PAD_I32),
        jnp.where(is_real_nan, jnp.int32(0x7FC00000), bits),
    )
  if canonicalize_neg_zero:
    bits = jnp.where(bits == jnp.int32(-0x80000000), jnp.int32(0), bits)
  return bits


def to_sortable_u32_in_i32(
    x: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    canonicalize_neg_zero: bool = False,
    is_pad: jax.Array | bool | None = None,
) -> jax.Array:
  """Maps `float32` or `int32` to `int32` bits whose unsigned order matches `<`.

  IEEE-754 floats use sign-magnitude representation, so negative floats with
  larger magnitudes have larger raw bit patterns (backwards for integer `<`).
  Flipping all 32 bits for negative floats (`bits < 0`) and flipping only the
  sign bit (`0x80000000`) for non-negative floats maps canonicalized `float32`
  `[-inf, -0.0, +0.0, +inf, NaN]` monotonically onto unsigned `[0x007FFFFF ..
  0xFFC00000]` (reserving `0xFFFFFFFF` for `PAD_I32`), while `int32` spans
  `0x00000000 .. 0xFFFFFFFF`. Radix sort uses this unsigned layout directly to
  extract bit slices from LSB to MSB.

  Args:
    x: Input array (`float32` or `int32`).
    orig_dtype: Element dtype of `x`.
    canonicalize_neg_zero: If True, maps `-0.0` to `+0.0` before encoding so
      equal zeros share identical digits.
    is_pad: Controls `0x7FFFFFFF` sentinel handling: a boolean mask marks exact
      tail-padding positions (mapping user `0x7FFFFFFF` NaNs to `0x7FC00000`),
      `False` treats all elements as valid (canonicalizing every NaN including
      `0x7FFFFFFF`), `True` marks all elements as tail padding, and `None`
      preserves `0x7FFFFFFF` as tail padding.

  Returns:
    `int32` array whose unsigned 32-bit order matches IEEE-754 / `int32` `<`.
  """
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.float32:
    bits = _canonicalize_f32_bits(x, canonicalize_neg_zero, is_pad)
    # Arithmetic shift by 31 yields `0xFFFFFFFF` for negative floats and `0`
    # for non-negative floats; OR-ing `0x80000000` always flips the sign bit.
    mask = jax.lax.shift_right_arithmetic(bits, jnp.int32(31)) | jnp.int32(
        -0x80000000
    )
    return bits ^ mask
  if j_dtype == jnp.int32:
    return x ^ jnp.int32(-0x80000000)
  raise NotImplementedError(f"Unsupported dtype for sort key: {j_dtype}")


def from_sortable_u32_in_i32(
    key: jax.Array, orig_dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Inverts `to_sortable_u32_in_i32` back to `orig_dtype`."""
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.float32:
    # Encoded negative floats have MSB `0` (`key >= 0`), so `~(key >> 31)` is
    # `0xFFFFFFFF` for original negatives and `0x80000000` for non-negatives.
    inv_mask = (
        ~jax.lax.shift_right_arithmetic(key, jnp.int32(31))
    ) | jnp.int32(-0x80000000)
    return jax.lax.bitcast_convert_type(key ^ inv_mask, jnp.float32)
  if j_dtype == jnp.int32:
    return key ^ jnp.int32(-0x80000000)
  raise NotImplementedError(f"Unsupported dtype for sort key: {j_dtype}")


def to_signed_sortable_i32(
    x: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    canonicalize_neg_zero: bool = False,
    is_pad: jax.Array | bool | None = None,
) -> jax.Array:
  """Maps `float32` or `int32` to signed `int32` keys for VPU `<`/min/max.

  Primary key bijection used by all production VMEM and HBM kernels. For
  `float32`, XORing negative values (`bits < 0`) with `0x7FFFFFFF` reverses
  their sign-magnitude order into monotonic two's-complement order while
  leaving non-negative floats unchanged (`int32` passes through unchanged).
  Decoding canonicalized `float32` keys maps real NaNs to `+qNaN`
  (`0x7FC00000`).

  Args:
    x: Input array (`float32` or `int32`).
    orig_dtype: Element dtype of `x`.
    canonicalize_neg_zero: If True, maps `-0.0` (`-1`) to `+0.0` (`0`) so equal
      zeros tie during comparisons.
    is_pad: Controls `0x7FFFFFFF` sentinel handling (same contract as
      `to_sortable_u32_in_i32`).

  Returns:
    Signed `int32` array whose signed `<` order matches IEEE-754 / `int32` `<`.
  """
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return x
  if j_dtype == jnp.float32:
    bits = _canonicalize_f32_bits(x, canonicalize_neg_zero, is_pad)
    sign_mask = jax.lax.shift_right_arithmetic(bits, jnp.int32(31)) & jnp.int32(
        0x7FFFFFFF
    )
    return bits ^ sign_mask
  raise NotImplementedError(f"Unsupported dtype for sort key: {j_dtype}")


def from_signed_sortable_i32(
    key: jax.Array, orig_dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Inverts `to_signed_sortable_i32` back to `orig_dtype`."""
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return key
  if j_dtype == jnp.float32:
    sign_mask = jax.lax.shift_right_arithmetic(key, jnp.int32(31)) & jnp.int32(
        0x7FFFFFFF
    )
    return jax.lax.bitcast_convert_type(key ^ sign_mask, jnp.float32)
  raise NotImplementedError(f"Unsupported dtype for sort key: {j_dtype}")


def encode_zero_gap_with_gidx(
    x: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    g_idx: jax.Array,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Encodes `float32` as signed `int32` with arrival-order tags on `0`/`NaN`.

  Any two equal normal `float32` values (or `int32` values) share identical bit
  patterns, so only `-0.0` (`0x80000000`) vs. `+0.0` (`0x00000000`) and signed
  `NaN`s need arrival tags for 1-word `is_stable=True` sorting.

  Precondition when `use_zero_gap` is enabled (or `None`): inputs must contain
  no subnormals or non-canonical NaNs (checked by callers via
  `is_special_f32_stable_bits` to trigger exact fallback). Under that
  precondition, the 23-bit subnormal range `[0, 0x007FFFFF]` sits unused between
  `-min_normal` and `+min_normal`, so packing `(g_idx << 1) | sign_bit`
  (`g_idx < 2^20`) into `[0, 0x00200000)` for zeros and `[0x7FA00000,
  0x7FC00000)` for canonical `NaN`s preserves arrival order and sign bits inside
  a single 32-bit word.

  Args:
    x: Input array (`float32` or `int32`).
    orig_dtype: Element dtype of `x`.
    g_idx: Arrival index (`0 <= g_idx < 2^20`) matching `x.shape`.
    use_zero_gap: Optional runtime scalar boolean; when False, falls back
      branchlessly to raw IEEE-754 signed-sortable keys (preserving subnormals
      and `±0.0` bit-exact while canonicalizing real NaNs to `0x7FC00000`).
      Always preserves `0x7FFFFFFF` as `PAD_I32` (callers detect valid user
      `0x7FFFFFFF` NaNs via `is_special_f32_stable_bits`).

  Returns:
    Signed-sortable `int32` keys preserving arrival order on `0` and `NaN`.
  """
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return x
  if j_dtype != jnp.float32:
    raise NotImplementedError(f"Unsupported dtype: {j_dtype}")
  bits = jax.lax.bitcast_convert_type(x, jnp.int32)
  abs_bits = bits & jnp.int32(0x7FFFFFFF)
  is_zero = abs_bits == jnp.int32(0)
  if use_zero_gap is not None:
    is_zero = is_zero & use_zero_gap
  sign_mask = jax.lax.shift_right_arithmetic(bits, jnp.int32(31))
  is_neg = sign_mask & jnp.int32(1)
  tag = (g_idx << jnp.int32(1)) | is_neg
  is_real_nan = (abs_bits > jnp.int32(0x7F800000)) & (
      bits != jnp.int32(PAD_I32)
  )
  if use_zero_gap is not None:
    nan_encoded = jnp.where(
        use_zero_gap, jnp.int32(0x7FA00000) | tag, jnp.int32(0x7FC00000)
    )
  else:
    nan_encoded = jnp.int32(0x7FA00000) | tag
  normal_encoded = bits ^ (sign_mask & jnp.int32(0x7FFFFFFF))
  return jnp.where(
      is_zero,
      tag,
      jnp.where(is_real_nan, nan_encoded, normal_encoded),
  )


def from_zero_gap_sortable_i32(
    keys_i32: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Inverts `encode_zero_gap_with_gidx` back to `orig_dtype`."""
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return keys_i32
  if j_dtype != jnp.float32:
    raise NotImplementedError(f"Unsupported dtype: {j_dtype}")
  # Low bit of `tag` holds the original sign bit (`1` -> `-0.0` / `-NaN`).
  sign_bit = (keys_i32 & jnp.int32(1)) << jnp.int32(31)
  # Aligned bitmasks test `[0, 0x00800000)` and `[0x7FA00000, 0x7FC00000)`.
  is_zero_range = (keys_i32 & jnp.int32(-0x00800000)) == jnp.int32(0)
  is_nan_range = (keys_i32 & jnp.int32(-0x00200000)) == jnp.int32(0x7FA00000)
  if use_zero_gap is not None:
    is_zero_range = is_zero_range & use_zero_gap
    is_nan_range = is_nan_range & use_zero_gap
  sign_mask = jax.lax.shift_right_arithmetic(keys_i32, jnp.int32(31))
  normal_bits = keys_i32 ^ (sign_mask & jnp.int32(0x7FFFFFFF))
  out_bits = jnp.where(
      is_zero_range,
      sign_bit,
      jnp.where(is_nan_range, jnp.int32(0x7FC00000) | sign_bit, normal_bits),
  )
  return jax.lax.bitcast_convert_type(out_bits, jnp.float32)


def encode_sortable_i32(
    x: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    is_stable: bool = False,
    base_elem_idx: int | jax.Array = 0,
    canonicalize_neg_zero: bool = False,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Encodes 1D or `(rows, 128)` `x` into signed-sortable `int32` keys.

  Args:
    x: 1D or `(rows, 128)` input array.
    orig_dtype: Element dtype of `x`.
    is_stable: If True on `float32`, embeds arrival-order tags on `0`/`NaN`.
    base_elem_idx: Starting linear element index of `x` (must satisfy
      `base_elem_idx + x.size <= 2^20` so every arrival tag fits in 20 bits).
    canonicalize_neg_zero: If True when `not is_stable`, maps `-0.0` to `+0.0`.
    use_zero_gap: Optional runtime scalar boolean overriding `is_stable` for
      `float32` branchlessly inside a single compiled kernel.

  Returns:
    Signed-sortable `int32` keys with the same shape as `x`.
  """
  j_dtype = jnp.dtype(orig_dtype)
  if j_dtype == jnp.int32:
    return x
  if not is_stable and use_zero_gap is None:
    return to_signed_sortable_i32(
        x, j_dtype, canonicalize_neg_zero=canonicalize_neg_zero
    )
  if x.ndim == 1:
    lin_idx = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
  elif x.ndim == 2 and x.shape[1] == VREG_LANES:
    row_iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    col_iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    lin_idx = (row_iota << jnp.int32(7)) + col_iota
  else:
    raise ValueError(
        f"encode_sortable_i32 expects 1D or (rows, 128) input, got {x.shape}."
    )
  return encode_zero_gap_with_gidx(
      x,
      j_dtype,
      jnp.int32(base_elem_idx) + lin_idx,
      use_zero_gap=use_zero_gap,
  )


def decode_sortable_i32(
    keys_i32: jax.Array,
    orig_dtype: jax.typing.DTypeLike,
    *,
    is_stable: bool = False,
    use_zero_gap: jax.Array | None = None,
) -> jax.Array:
  """Inverts `encode_sortable_i32` back to `orig_dtype`."""
  j_dtype = jnp.dtype(orig_dtype)
  if is_stable or use_zero_gap is not None:
    return from_zero_gap_sortable_i32(
        keys_i32, j_dtype, use_zero_gap=use_zero_gap
    )
  return from_signed_sortable_i32(keys_i32, j_dtype)


def bcast_row_8x128(arr_8x128: jax.Array, row_idx: int) -> jax.Array:
  """Replicates sublane `row_idx` (`0..7`) across all 8 rows of `(8, 128)`."""
  return jnp.take_along_axis(
      arr_8x128,
      jnp.full((VREG_SUBLANES, VREG_LANES), row_idx, dtype=jnp.int32),
      axis=0,
      mode="promise_in_bounds",
  )


def rotate_page_1024(
    page_8x128: jax.Array,
    shift: int | jax.Array,
) -> jax.Array:
  """Cyclically shifts a flattened 1,024-element `(8, 128)` page forward.

  Decomposes `shift (mod 1024)` into `128 * row_shift + col_shift`. Rotating
  each 128-lane row right by `col_shift` wraps the last `col_shift` elements of
  every row into columns `0 .. col_shift - 1`; advancing all columns down by
  `row_shift` sublanes (via a 3-step `4, 2, 1` barrel shift) plus 1 extra
  sublane on the wrapped prefix `cols < col_shift` completes the 1D ring shift.

  Args:
    page_8x128: `(8, 128)` input page (`1,024` elements in row-major order).
    shift: Forward barrel-rotation offset in elements.

  Returns:
    Rotated `(8, 128)` page where element `i` comes from `(i - shift) mod 1024`.
  """
  rows = jax.lax.broadcasted_iota(jnp.int32, (VREG_SUBLANES, VREG_LANES), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (VREG_SUBLANES, VREG_LANES), 1)
  perm_down4 = (rows + jnp.int32(4)) & jnp.int32(7)
  perm_down2 = (rows + jnp.int32(6)) & jnp.int32(7)
  perm_down1 = (rows + jnp.int32(7)) & jnp.int32(7)

  shift_i32 = jnp.int32(shift)
  col_shift = shift_i32 & jnp.int32(127)
  row_shift = jax.lax.shift_right_logical(shift_i32, jnp.int32(7)) & jnp.int32(
      7
  )

  shifted = jnp.take_along_axis(
      page_8x128,
      (cols - col_shift) & jnp.int32(127),
      axis=1,
      mode="promise_in_bounds",
  )
  for bit, perm in ((4, perm_down4), (2, perm_down2), (1, perm_down1)):
    shifted = jnp.where(
        (row_shift & jnp.int32(bit)) != jnp.int32(0),
        jnp.take_along_axis(shifted, perm, axis=0, mode="promise_in_bounds"),
        shifted,
    )
  wrapped = jnp.take_along_axis(
      shifted, perm_down1, axis=0, mode="promise_in_bounds"
  )
  return jnp.where(cols < col_shift, wrapped, shifted)


def upper_triangular_128x128_bf16() -> jax.Array:
  """Returns a `(128, 128)` upper-triangular ones matrix for MXU prefix sums.

  Right-multiplying a row vector by this matrix computes inclusive prefix sums
  in `bfloat16` (exact for integer sums `<= 256`, e.g., 0/1 masks or 7-bit
  split counts).
  """
  tri_r = jax.lax.broadcasted_iota(jnp.int32, (VREG_LANES, VREG_LANES), 0)
  tri_c = jax.lax.broadcasted_iota(jnp.int32, (VREG_LANES, VREG_LANES), 1)
  return jnp.where(tri_r <= tri_c, 1.0, 0.0).astype(jnp.bfloat16)


def vpu_sum_16_vregs(matrix_128x128: jax.Array) -> jax.Array:
  """Sums 16 `(8, 128)` slices of a `(128, 128)` `int32` tile into one VREG.

  Pairs slices in a balanced 4-level binary tree (15 vector adds) so sublane `s`
  accumulates rows `s, s + 8, ..., s + 120` in `log2(16) = 4` VPU dependency
  steps rather than a 15-step serial chain.

  Args:
    matrix_128x128: `(128, 128)` `int32` matrix.

  Returns:
    `(8, 128)` `int32` VREG summed across the 16 vertical `(8, 128)` slices.
  """
  vregs = [matrix_128x128[v * 8 : (v + 1) * 8, :] for v in range(16)]
  while len(vregs) > 1:
    vregs = [vregs[i] + vregs[i + 1] for i in range(0, len(vregs), 2)]
  return vregs[0]


def vpu_reduce_sublanes_8x128(vreg_8x128: jax.Array) -> jax.Array:
  """Sums all 8 sublanes of `(8, 128)` and replicates the sum in every row."""
  rows = jax.lax.broadcasted_iota(jnp.int32, (VREG_SUBLANES, VREG_LANES), 0)
  acc = vreg_8x128
  for bit in (4, 2, 1):
    acc = acc + jnp.take_along_axis(
        acc, rows ^ jnp.int32(bit), axis=0, mode="promise_in_bounds"
    )
  return acc


def vpu_column_sum_128x128(matrix_128x128: jax.Array) -> jax.Array:
  """Sums axis 0 of `(128, 128)` `int32` into a replicated `(8, 128)` VREG."""
  return vpu_reduce_sublanes_8x128(vpu_sum_16_vregs(matrix_128x128))
