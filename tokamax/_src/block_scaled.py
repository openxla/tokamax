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
"""Hooks for block-scaled matmuls on TPU.

Block-scaled matmuls are not available in open-source builds, where
`is_available()` returns False and the other hooks raise `NotImplementedError`.
"""

import types

import jax
import jax.numpy as jnp

FP8_DTYPES = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))
FP4_DTYPES = (jnp.dtype(jnp.float4_e2m1fn),)
DTYPES = FP8_DTYPES + FP4_DTYPES

ROTATIONS = (
    "had32",
    "octahad32",
    "had32_hybrid_bf16",
    "had32_hybrid_fp8",
    "had32_hybrid_fp8_2pass",
)


def is_available() -> bool:
  """Returns whether block-scaled matmul support is available in this build."""
  return False


def _layout() -> types.ModuleType:
  """Returns the block-scale layout module."""
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def check_dtype_combo(
    lhs_dtype: jax.typing.DTypeLike, rhs_dtype: jax.typing.DTypeLike
) -> tuple[jnp.dtype, jnp.dtype]:
  """Validates `(lhs_dtype, rhs_dtype)` for TPU8t `block_scaled_dot`."""
  return _layout().check_dtype_combo(lhs_dtype, rhs_dtype)


def check_contracting_size(
    k: int,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    *,
    decontiguize: bool = False,
) -> None:
  """Raises `ValueError` if `k` is invalid (`dtype` is the LHS/matmul dtype)."""
  _layout().check_contracting_size(k, dtype, decontiguize=decontiguize)


def check_tile_k(
    tile_k: int,
    k: int,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> None:
  """Raises `ValueError` if `tile_k` is invalid (`dtype` is the LHS dtype)."""
  _layout().check_tile_k(tile_k, k, dtype)


def tile_k_step(dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn) -> int:
  """Returns the required `tile_k` alignment step when `tile_k < k`."""
  return _layout().tile_k_step(dtype)


def rotation_span() -> int:
  """Returns the required contracting-size alignment for rotations."""
  return _layout().ROTATION_SPAN


def check_rotation(rotation: str, k: int | None = None) -> None:
  """Raises `ValueError` if `rotation` or contracting size `k` is invalid."""
  _layout().check_rotation(rotation, k)


def lhs_scale_cols(
    k: int, *, dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn
) -> int:
  """Returns `quantize_lhs` scale columns for `k` (`dtype` is the LHS dtype)."""
  return _layout().lhs_scale_cols(k, dtype)


def scale_rows(
    k: int,
    *,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> int:
  """Returns the scale axis size for `k` (`dtype` is the LHS/matmul dtype)."""
  return _layout().compact_scale_rows(k, dtype)


def kernel_scale_rows(
    k: int,
    *,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> int:
  """Returns kernel scale axis size after `prepare_scales` (`dtype` is LHS)."""
  return _layout().padded_rhs_scale_rows(k, dtype)


def lhs_scale_vreg_rows() -> int:
  """Returns the VREG row count for one packed LHS scale block."""
  return _layout().LHS_SCALE_VREG_ROWS


def packed_lhs_scale_m_group() -> int:
  """Returns the LHS row count covered by one packed LHS scale block."""
  return _layout().PACKED_LHS_SCALE_M_GROUP


def packed_lhs_scale_rows(m: int) -> int:
  """Returns packed LHS scale rows along `m`."""
  return _layout().padded_lhs_scale_rows(m)


def packed_lhs_scale_cols(
    k: int,
    *,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> int:
  """Returns packed hardware-layout LHS scale columns along `k`."""
  return _layout().packed_lhs_scale_cols(k, dtype)


def packed_lhs_scale_shape(
    m: int,
    k: int,
    *,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> tuple[int, int]:
  """Returns `(m_scales, k_scales)` for packed pre-quantized LHS scales."""
  return _layout().packed_lhs_scale_shape(m, k, dtype)


def activation_scale_vmem_bytes(
    tile_m: int,
    tile_k: int,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> int:
  """Returns scratch VMEM bytes for one LHS tile's scales (`dtype` is LHS)."""
  return _layout().lhs_scale_vmem_bytes(tile_m, tile_k, dtype)


def rotation_vmem_bytes(tile_m: int, tile_k: int, *, rotation: str) -> int:
  """Returns scratch VMEM bytes for one tile's in-kernel Hadamard rotation."""
  return _layout().rotation_vmem_bytes(tile_m, tile_k, rotation=rotation)


def prepare_scales(
    scale: jax.Array,
    k: int,
    *,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> jax.Array:
  """Prepares `[..., rows, n]` weight scales (`dtype` is the LHS dtype)."""
  return _layout().prepare_rhs_scales(scale, k, dtype)


def decontiguize_rhs(
    rhs: jax.Array,
    rhs_scale: jax.Array,
    *,
    lhs_dtype: jax.typing.DTypeLike,
    k_axis: int = -2,
) -> tuple[jax.Array, jax.Array]:
  """Permutes contiguous-block `(rhs, rhs_scale)` into the strided layout.

  Args:
    rhs: Quantized weights with contiguous blocks along `k_axis`.
    rhs_scale: Unpadded `float8_e8m0fnu` scales along `k_axis`; call
      `prepare_scales` afterwards if padded scales are needed.
    lhs_dtype: LHS dtype selecting the block-scale layout.
    k_axis: Contracting axis of `rhs` and `rhs_scale`.

  Returns:
    `(rhs, rhs_scale)` permuted into the strided layout.
  """
  return _layout().decontiguize_rhs(
      rhs, rhs_scale, lhs_dtype=lhs_dtype, k_axis=k_axis
  )


def decontiguize_rhs_output(
    rhs: jax.Array,
    rhs_scale: jax.Array,
    *,
    lhs_dtype: jax.typing.DTypeLike,
    n_axis: int = -1,
) -> tuple[jax.Array, jax.Array]:
  """Permutes upstream `(rhs, rhs_scale)` along `n_axis` for a downstream op.

  Permute fused gate/up halves separately so each half is aligned without mixing
  columns, and permute any upstream bias along the same axis.

  Args:
    rhs: Upstream quantized weights.
    rhs_scale: Upstream `float8_e8m0fnu` scales matching `rhs` on `n_axis`.
    lhs_dtype: Downstream matmul's LHS dtype selecting the layout.
    n_axis: Output (non-contracting) axis of `rhs` and `rhs_scale`.

  Returns:
    `(rhs, rhs_scale)` permuted along `n_axis`.
  """
  return _layout().decontiguize_rhs_output(
      rhs, rhs_scale, lhs_dtype=lhs_dtype, n_axis=n_axis
  )


def quantize(
    x: jax.Array,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    *,
    lhs_dtype: jax.typing.DTypeLike | None = None,
    rotation: str | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `[..., k, n]` weights into quantized data and `e8m0` scales.

  Args:
    x: Floating-point weights of shape `[..., k, n]`.
    dtype: Target quantized weight dtype in `DTYPES`.
    lhs_dtype: LHS dtype selecting the block-scale layout. Required when `dtype`
      is in `FP4_DTYPES` to disambiguate W4A4 vs W4A8; defaults to `dtype` for
      FP8.
    rotation: Optional named 32-way rotation in `ROTATIONS` applied along axis
      `-2` before quantization.

  Returns:
    `(w_q, w_scale)` quantized weights and compact `e8m0` scales.
  """
  return _layout().quantize_rhs(
      x, dtype, lhs_dtype=lhs_dtype, rotation=rotation
  )


def _pallas() -> types.ModuleType:
  """Returns the Pallas TPU block-scaled kernel module."""
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def rotate_activations(x: jax.Array, *, rotation: str) -> jax.Array:
  """Applies a named 32-way Hadamard rotation to a 2D activation tile."""
  return _pallas().rotate_activations(x, rotation=rotation)


def quantize_lhs_tile(
    x: jax.Array,
    *,
    matmul_dtype: jax.typing.DTypeLike,
    max_blended_vregs: int = 2,
    decontiguize: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Dynamically quantizes a 2D LHS tile into `(lhs_q, lhs_scale)`."""
  return _pallas().quantize_lhs_tile(
      x,
      matmul_dtype=matmul_dtype,
      max_blended_vregs=max_blended_vregs,
      decontiguize=decontiguize,
  )


def quantize_lhs(
    x: jax.Array,
    *,
    matmul_dtype: jax.typing.DTypeLike,
    decontiguize: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Dynamically quantizes `[m, k]` `x` for repeated `dot_quantized_lhs` calls.

  Args:
    x: Activation tile, with `k` a multiple of the coarse block size.
    matmul_dtype: LHS dtype in `DTYPES`.
    decontiguize: Whether to permute `x` to match `decontiguize_rhs` weights.

  Returns:
    `(x_q, x_scale)`, where row `i` of the
    `[m, lhs_scale_cols(k, dtype=matmul_dtype)]` `e8m0` scales belongs to
    row `i` of `x_q`, so both can be gathered by row.
  """
  return _pallas().quantize_lhs(
      x, matmul_dtype=matmul_dtype, decontiguize=decontiguize
  )


def dot_quantized_lhs(
    x_q: jax.Array,
    x_scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
) -> jax.Array:
  """Computes a block-scaled dot from `quantize_lhs` outputs."""
  return _pallas().dot_quantized_lhs(
      x_q, x_scale, w, w_scale, acc_dtype=acc_dtype
  )


def matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    matmul_dtype: jax.typing.DTypeLike,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
    decontiguize: bool = False,
    rotation: str | None = None,
    x_scale: jax.Array | None = None,
) -> jax.Array:
  """Computes a 2D block-scaled matmul (dynamic or pre-quantized LHS)."""
  return _pallas().matmul(
      x,
      w,
      w_scale,
      matmul_dtype=matmul_dtype,
      acc_dtype=acc_dtype,
      decontiguize=decontiguize,
      rotation=rotation,
      x_scale=x_scale,
  )
