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

import dataclasses
import functools
import types
from typing import NamedTuple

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
ROTATION_SPAN = 512
OCTAQUANT_ROTATIONS = ("had32", "octahad32")


class OctaQuantLayout(NamedTuple):
  """Weight and padded-LHS row layout for OctaQuant."""

  k_total: int
  scale_rows: int
  k_fp8: int
  fp8_residual_k: int
  lhs_k: int


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("qvalue", "scale", "inv_col_scale"),
    meta_fields=(
        "k",
        "k_fp8",
        "rotation",
        "hadamard_on_fp8_subchannels",
        "fp8_residual_k",
    ),
)
@dataclasses.dataclass(frozen=True, slots=True)
class OctaQuantArray:
  """Pre-quantized OctaQuant weight container with logical contracting `k`."""

  qvalue: jax.Array
  scale: jax.Array
  inv_col_scale: jax.Array
  k: int
  _: dataclasses.KW_ONLY
  k_fp8: int | None = None
  rotation: str | None = "octahad32"
  hadamard_on_fp8_subchannels: bool = False
  fp8_residual_k: int = 0

  @property
  def shape(self) -> tuple[int, ...]:
    return (*self.qvalue.shape[:-2], self.k, self.qvalue.shape[-1])

  @property
  def dtype(self) -> jnp.dtype:
    return jnp.dtype(self.qvalue.dtype)

  @property
  def ndim(self) -> int:
    return self.qvalue.ndim


def is_available() -> bool:
  """Returns whether block-scaled matmul support is available in this build."""
  return False


def _layout() -> types.ModuleType:
  """Returns the block-scale layout module."""
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def check_contracting_size(
    k: int, dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn
) -> None:
  """Raises `ValueError` if `k` is invalid (`dtype` is the LHS/matmul dtype)."""
  _layout().check_contracting_size(k, dtype)


def check_tile_k(
    tile_k: int,
    k: int,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> None:
  """Raises `ValueError` if `tile_k` is invalid (`dtype` is the LHS dtype)."""
  _layout().check_tile_k(tile_k, k, dtype)


def tile_k_stride(dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn) -> int:
  """Returns the sub-K tile alignment stride (`dtype` is the LHS dtype)."""
  return _layout().tile_k_stride(dtype)


def check_rotation(rotation: str, k: int | None = None) -> None:
  """Raises `ValueError` if `rotation` or contracting size `k` is invalid."""
  _layout().check_rotation(rotation, k)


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


def matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    matmul_dtype: jax.typing.DTypeLike,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
    rotation: str | None = None,
) -> jax.Array:
  """Computes a 2D block-scaled matmul with dynamic activation quantization."""
  return _pallas().matmul(
      x,
      w,
      w_scale,
      matmul_dtype=matmul_dtype,
      acc_dtype=acc_dtype,
      rotation=rotation,
  )


def octaquant_layout(
    k: int,
    *,
    k_fp8: int | None = None,
    rotation: str | None = "octahad32",
    hadamard_on_fp8_subchannels: bool = False,
    fp8_residual_k: int = 0,
) -> OctaQuantLayout:
  """Returns the weight and padded-LHS row layout for OctaQuant."""
  return OctaQuantLayout(
      *_layout().octaquant_layout(
          k,
          k_fp8=k_fp8,
          rotation=rotation,
          hadamard_on_fp8_subchannels=hadamard_on_fp8_subchannels,
          fp8_residual_k=fp8_residual_k,
      )
  )


def quantize_octaquant(
    x: jax.Array,
    *,
    k_fp8: int | None = None,
    rotation: str | None = "octahad32",
    hadamard_on_fp8_subchannels: bool = False,
    fp8_residual_k: int = 0,
    mse_optimal_scale: bool = True,
    opt_col_scale: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Quantizes `[..., k, n]` weights to OctaQuant `(w_q, w_scale, inv_col_scale)`.

  Unlike `quantize()`, which returns unpadded `w_q` and compact scales that
  require `prepare_scales()`, this returns already-padded `w_q` and
  kernel-ready `w_scale`.

  Args:
    x: Floating-point weights of shape `[..., k, n]`.
    k_fp8: Optional number of leading FP8 sparse-pass channels.
    rotation: Optional rotation in `OCTAQUANT_ROTATIONS` (defaults to
      `"octahad32"`).
    hadamard_on_fp8_subchannels: Whether to also rotate the FP8 subchannels.
    fp8_residual_k: Optional FP8 residual width.
    mse_optimal_scale: Whether to choose block scales by MSE.
    opt_col_scale: Whether to optimize per-column pre-scales.

  Returns:
    `(w_q, w_scale, inv_col_scale)` with padded `w_q` `[..., k_total, n]`,
    kernel-ready `w_scale` `[..., scale_rows, n]`, and `[..., 1, n]` `float32`
    `inv_col_scale`.
  """
  return _layout().quantize_octaquant(
      x,
      k_fp8=k_fp8,
      rotation=rotation,
      hadamard_on_fp8_subchannels=hadamard_on_fp8_subchannels,
      fp8_residual_k=fp8_residual_k,
      mse_optimal_scale=mse_optimal_scale,
      opt_col_scale=opt_col_scale,
  )


def octaquant_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    inv_col_scale: jax.Array,
    *,
    k: int | None = None,
    k_fp8: int | None = None,
    rotation: str | None = "octahad32",
    hadamard_on_fp8_subchannels: bool = False,
    fp8_residual_k: int = 0,
    auto_fp8_row_scale: bool = True,
    use_acc_chain: bool = True,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
) -> jax.Array:
  """Computes a 2D single-tile OctaQuant matmul with dynamic quantization.

  Pass `k` when `x` is pre-padded to the kernel's padded LHS width `lhs_k`
  rather than matching the logical contracting size `k` used to prepare the
  weights; columns `x[:, k:lhs_k]` must be zero-filled.

  Args:
    x: 2D `[m, x_k]` activation tile (`x_k == k` or pre-padded `lhs_k`).
    w_q: Padded `[k_total, n]` `float4_e2m1fn` weights from
      `quantize_octaquant`.
    w_scale: Kernel-ready `[scale_rows, n]` `float8_e8m0fnu` weight scales.
    inv_col_scale: `[1, n]` `float32` per-column output scales.
    k: Optional logical contraction size when `x` is pre-padded to `lhs_k`.
    k_fp8: Optional number of leading FP8 sparse-pass channels.
    rotation: Optional rotation in `OCTAQUANT_ROTATIONS` matching preparation.
    hadamard_on_fp8_subchannels: Whether FP8 subchannels are rotated.
    fp8_residual_k: Optional FP8 residual width.
    auto_fp8_row_scale: Whether to enable automatic FP8 row scaling.
    use_acc_chain: Whether to chain Pass-2 accumulation onto Pass 1.
    acc_dtype: Output dtype (accumulation is `float32`).

  Returns:
    `[m, n]` matrix product in `acc_dtype`.
  """
  return _pallas().octaquant_matmul(
      x,
      w_q,
      w_scale,
      inv_col_scale,
      k=k,
      k_fp8=k_fp8,
      rotation=rotation,
      hadamard_on_fp8_subchannels=hadamard_on_fp8_subchannels,
      fp8_residual_k=fp8_residual_k,
      auto_fp8_row_scale=auto_fp8_row_scale,
      use_acc_chain=use_acc_chain,
      acc_dtype=acc_dtype,
  )
