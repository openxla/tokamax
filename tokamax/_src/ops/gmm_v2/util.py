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
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled


def is_block_scaled_scale(scale: jax.Array | None) -> bool:
  """Returns whether `scale` uses TPU8t `float8_e8m0fnu` block scaling."""
  return scale is not None and scale.dtype == jnp.float8_e8m0fnu


def supports_block_scaled(tpu_info: pltpu.TpuInfo) -> bool:
  """Returns whether `tpu_info` supports TPU8t native block-scaled matmuls."""
  return (
      tpu_info.chip_version == pltpu.ChipVersion.TPU_8T
      or tpu_info.generation > 8
  )


def _validate_block_scaled_common(
    lhs: jax.Array,
    *,
    fuse_act: str | None,
    maybe_quantize_lhs: bool,
    lhs_scale: jax.Array | None,
    label: str = "Block-scaled matmul",
) -> pltpu.TpuInfo:
  """Validates shared hardware and operand prerequisites."""
  if not block_scaled.is_available():
    raise NotImplementedError(f"{label} is not available in this build.")
  tpu_info = pltpu.get_tpu_info()
  if not supports_block_scaled(tpu_info):
    raise NotImplementedError(f"{label} requires TPU8t (or newer) hardware.")
  if fuse_act is not None:
    raise NotImplementedError(f"{label} does not support fuse_act.")
  if not maybe_quantize_lhs:
    raise ValueError(f"{label} requires maybe_quantize_lhs=True.")
  if lhs.dtype != jnp.bfloat16:
    raise ValueError(f"{label} requires bfloat16 lhs, got {lhs.dtype}.")
  if lhs_scale is not None:
    raise ValueError(f"{label} does not support lhs_scale.")
  return tpu_info


def validate_block_scaled_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array,
    *,
    size_group: int,
    size_k: int,
    size_n: int,
    fuse_act: str | None,
    maybe_quantize_lhs: bool,
    lhs_scale: jax.Array | None,
    lhs_quant_dtype: jnp.dtype | None,
) -> None:
  """Validates inputs for TPU8t native block-scaled FP8/FP4 matmul."""
  tpu_info = _validate_block_scaled_common(
      lhs,
      fuse_act=fuse_act,
      maybe_quantize_lhs=maybe_quantize_lhs,
      lhs_scale=lhs_scale,
  )
  rhs_dtype = jnp.dtype(rhs.dtype)
  if rhs_dtype not in block_scaled.DTYPES:
    raise ValueError(
        f"Unsupported block-scaled rhs dtype {rhs_dtype}; expected one of"
        f" {block_scaled.DTYPES}."
    )
  if rhs_dtype in block_scaled.FP4_DTYPES and lhs_quant_dtype is None:
    raise ValueError(
        "Block-scaled FP4 requires explicit lhs_quant_dtype (e.g."
        " float4_e2m1fn for W4A4 or float8_e4m3fn for W4A8)."
    )
  matmul_dtype = (
      jnp.dtype(lhs_quant_dtype) if lhs_quant_dtype is not None else rhs_dtype
  )
  if matmul_dtype not in block_scaled.DTYPES:
    raise ValueError(
        f"Unsupported block-scaled lhs_quant_dtype: {matmul_dtype}."
    )
  if (
      matmul_dtype in block_scaled.FP4_DTYPES
      and rhs_dtype not in block_scaled.FP4_DTYPES
  ):
    raise ValueError(
        f"Block-scaled lhs_quant_dtype ({matmul_dtype}) cannot be narrower"
        f" than rhs dtype ({rhs_dtype})."
    )
  block_scaled.check_contracting_size(size_k, matmul_dtype)
  if size_k % tpu_info.num_lanes != 0:
    raise ValueError(
        f"Block-scaled size_k ({size_k}) must be a multiple of num_lanes"
        f" ({tpu_info.num_lanes})."
    )
  if rhs_scale.ndim not in (3, 4):
    raise ValueError(
        "Block-scaled rhs_scale must be 3D (G, scale_rows, N) or 4D"
        f" (G, scale_rows, 1, N), got shape {rhs_scale.shape}."
    )
  scale_rows = rhs_scale.shape[1]
  expected_shapes = (
      (size_group, scale_rows, size_n),
      (size_group, scale_rows, 1, size_n),
  )
  if rhs_scale.shape not in expected_shapes:
    raise ValueError(
        f"Block-scaled rhs_scale shape {rhs_scale.shape} does not match"
        f" expected {expected_shapes}."
    )
  compact_rows = block_scaled.scale_rows(size_k, dtype=matmul_dtype)
  padded_rows = block_scaled.kernel_scale_rows(size_k, dtype=matmul_dtype)
  if scale_rows not in (compact_rows, padded_rows):
    expected = (
        str(compact_rows)
        if compact_rows == padded_rows
        else f"{compact_rows} or {padded_rows}"
    )
    raise ValueError(
        f"Block-scaled rhs_scale rows must be {expected} for"
        f" size_k={size_k}, got {scale_rows}."
    )


def validate_octaquant_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    inv_col_scale: jax.Array,
    *,
    size_group: int,
    size_k: int,
    size_n: int,
    fuse_act: str | None,
    maybe_quantize_lhs: bool,
    lhs_scale: jax.Array | None,
    lhs_quant_dtype: jnp.dtype | None,
    k_fp8: int | None,
    rotation: str | None,
    hadamard_on_fp8_subchannels: bool,
    fp8_residual_k: int,
) -> int:
  """Validates inputs for TPU8t OctaQuant matmul and returns `k_total`."""
  tpu_info = _validate_block_scaled_common(
      lhs,
      fuse_act=fuse_act,
      maybe_quantize_lhs=maybe_quantize_lhs,
      lhs_scale=lhs_scale,
      label="OctaQuant",
  )
  if size_k <= 0 or size_k % tpu_info.num_lanes != 0:
    raise ValueError(
        f"OctaQuant size_k ({size_k}) must be a positive multiple of num_lanes"
        f" ({tpu_info.num_lanes})."
    )
  if jnp.dtype(rhs.dtype) != jnp.float4_e2m1fn:
    raise ValueError(f"OctaQuant requires float4_e2m1fn rhs, got {rhs.dtype}.")
  if (
      lhs_quant_dtype is not None
      and jnp.dtype(lhs_quant_dtype) != jnp.float4_e2m1fn
  ):
    raise ValueError(
        "OctaQuant only supports float4_e2m1fn lhs_quant_dtype (or None), got"
        f" {lhs_quant_dtype}."
    )
  if not is_block_scaled_scale(rhs_scale):
    raise ValueError("OctaQuant requires float8_e8m0fnu rhs_scale.")
  assert rhs_scale is not None
  if rotation is not None and rotation not in block_scaled.OCTAQUANT_ROTATIONS:
    raise ValueError(
        "OctaQuant rotation must be None or one of"
        f" {block_scaled.OCTAQUANT_ROTATIONS}, got {rotation!r}."
    )
  layout = block_scaled.octaquant_layout(
      size_k,
      k_fp8=k_fp8,
      rotation=rotation,
      hadamard_on_fp8_subchannels=hadamard_on_fp8_subchannels,
      fp8_residual_k=fp8_residual_k,
  )
  expected_rhs_shape = (size_group, layout.k_total, size_n)
  if rhs.shape != expected_rhs_shape:
    raise ValueError(
        f"OctaQuant rhs shape mismatch: got {rhs.shape}, expected"
        f" {expected_rhs_shape} for size_k={size_k}."
    )
  expected_scale_shapes = (
      (size_group, layout.scale_rows, size_n),
      (size_group, layout.scale_rows, 1, size_n),
  )
  if rhs_scale.shape not in expected_scale_shapes:
    raise ValueError(
        f"OctaQuant rhs_scale shape {rhs_scale.shape} does not match expected"
        f" {expected_scale_shapes}."
    )
  if inv_col_scale.dtype != jnp.float32:
    raise ValueError(
        f"OctaQuant inv_col_scale must be float32, got {inv_col_scale.dtype}."
    )
  expected_col_shape = (size_group, 1, size_n)
  if inv_col_scale.shape != expected_col_shape:
    raise ValueError(
        f"OctaQuant inv_col_scale shape {inv_col_scale.shape} does not match"
        f" expected {expected_col_shape}."
    )
  return layout.k_total


def get_group_sizes(batch_size: int, num_groups: int) -> jax.Array:
  distribution = jax.random.uniform(
      jax.random.key(0), (num_groups - 1,), dtype=jnp.float32
  )
  distribution = distribution / jnp.sum(distribution)
  group_sizes = jnp.floor(distribution * batch_size).astype(jnp.int32)
  return jnp.append(group_sizes, batch_size - jnp.sum(group_sizes))


def quantize_tensor(
    x: jax.Array, dtype: jnp.dtype, axis: int = -1, block_size: int = 256
):
  if jnp.issubdtype(dtype, jnp.integer):
    dtype_info = jnp.iinfo(dtype)
    max_val = int(dtype_info.max)
    min_val = int(dtype_info.min)
  else:
    dtype_info = jnp.finfo(dtype)
    max_val = float(dtype_info.max)
    min_val = float(dtype_info.min)

  orig_shape = x.shape
  blocked_shape = orig_shape[:axis] + (-1, block_size) + orig_shape[axis + 1 :]
  x_blocked = x.reshape(blocked_shape)

  x_blocked_abs_max = jnp.max(jnp.abs(x_blocked), axis=axis + 1, keepdims=True)
  scale = x_blocked_abs_max / max_val
  x_blocked_q = jnp.clip(x_blocked / scale, min_val, max_val).astype(dtype)

  x_q = x_blocked_q.reshape(orig_shape)
  x_q = jnp.nan_to_num(x_q)
  scale = scale.squeeze(axis=axis + 1).astype(jnp.float32)
  return x_q, scale
