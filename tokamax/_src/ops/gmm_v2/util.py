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
import abc
import dataclasses
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled


_E8M0_UNIT = 127


def _row_slice(
    gm_id_to_m_offset: Any, gm_id: jax.Array, size_lhs_sublane: int
) -> pl.Slice:
  m_start = gm_id_to_m_offset[gm_id]
  m_end = gm_id_to_m_offset[gm_id + 1]
  row_start = m_start // size_lhs_sublane
  row_end = pl.cdiv(m_end, size_lhs_sublane)
  return pl.ds(row_start, row_end - row_start)


class LhsScaleLayout(abc.ABC):
  """Strategy encapsulating LHS scale layout, BlockSpec, and memory costs."""

  def min_lhs_sublane(self, default_sublane: int) -> int:
    return default_sublane

  def pad_m(
      self, scale: jax.Array | None, size_m: int, padded_size_m: int
  ) -> jax.Array | None:
    del size_m, padded_size_m
    return scale

  def prepare_host(
      self, scale: jax.Array | None, size_m: int, num_lanes: int
  ) -> jax.Array | None:
    del size_m, num_lanes
    return scale

  def block_spec(
      self,
      bounded_slice_gm: pl.BoundedSlice,
      size_lhs_sublane: int,
      tile_k: int,
      num_lanes: int,
      index_map_fn: Any,
  ) -> pl.BlockSpec | None:
    del bounded_slice_gm, size_lhs_sublane, tile_k, num_lanes, index_map_fn
    return None

  def index(
      self,
      gm_id_to_m_offset: Any,
      gm_id: jax.Array,
      size_lhs_sublane: int,
      k_id: jax.Array,
  ) -> tuple[Any, ...]:
    del gm_id_to_m_offset, gm_id, size_lhs_sublane, k_id
    return (0, 0)

  def reshape_hbm(
      self, scale: jax.Array | None, size_lhs_sublane: int
  ) -> jax.Array | None:
    del size_lhs_sublane
    return scale

  def slice_tile(
      self,
      raw_scale: jax.Array | None,
      bucket_m: int,
      tile_k: int,
      num_lanes: int,
      target_dtype: jax.typing.DTypeLike,
  ) -> jax.Array | None:
    del raw_scale, bucket_m, tile_k, num_lanes, target_dtype
    return None

  def vmem_bytes(self, tm: int, tk: int, num_lanes: int) -> int:
    del tm, tk, num_lanes
    return 0

  def hbm_bytes(self, size_m: int, size_k: int) -> int:
    del size_m, size_k
    return 0


@dataclasses.dataclass(frozen=True)
class NoLhsScale(LhsScaleLayout):
  """No LHS scale tensor."""


@dataclasses.dataclass(frozen=True)
class PerTensorLhsScale(LhsScaleLayout):
  """Scalar `[1, 1]` float32 LHS scale shared across all tiles."""

  def prepare_host(
      self, scale: jax.Array | None, size_m: int, num_lanes: int
  ) -> jax.Array | None:
    del size_m, num_lanes
    assert scale is not None
    return scale.astype(jnp.float32)

  def block_spec(
      self,
      bounded_slice_gm: pl.BoundedSlice,
      size_lhs_sublane: int,
      tile_k: int,
      num_lanes: int,
      index_map_fn: Any,
  ) -> pl.BlockSpec:
    del bounded_slice_gm, size_lhs_sublane, tile_k, num_lanes
    return pl.BlockSpec((1, 1), index_map_fn)

  def slice_tile(
      self,
      raw_scale: jax.Array | None,
      bucket_m: int,
      tile_k: int,
      num_lanes: int,
      target_dtype: jax.typing.DTypeLike,
  ) -> jax.Array:
    del bucket_m, tile_k, num_lanes
    assert raw_scale is not None
    return raw_scale.astype(target_dtype)


@dataclasses.dataclass(frozen=True)
class PerRowLhsScale(LhsScaleLayout):
  """Per-row `[M, 1]` float32 LHS scale broadcast across lanes."""

  def pad_m(
      self, scale: jax.Array | None, size_m: int, padded_size_m: int
  ) -> jax.Array | None:
    assert scale is not None
    scale_pad = ((0, padded_size_m - size_m),) + ((0, 0),) * (scale.ndim - 1)
    return jnp.pad(scale, scale_pad, constant_values=1.0)

  def prepare_host(
      self, scale: jax.Array | None, size_m: int, num_lanes: int
  ) -> jax.Array | None:
    assert scale is not None
    return jnp.broadcast_to(
        scale.astype(jnp.float32).reshape(size_m, -1), (size_m, num_lanes)
    )

  def block_spec(
      self,
      bounded_slice_gm: pl.BoundedSlice,
      size_lhs_sublane: int,
      tile_k: int,
      num_lanes: int,
      index_map_fn: Any,
  ) -> pl.BlockSpec:
    del tile_k
    return pl.BlockSpec(
        (bounded_slice_gm, size_lhs_sublane, num_lanes), index_map_fn
    )

  def index(
      self,
      gm_id_to_m_offset: Any,
      gm_id: jax.Array,
      size_lhs_sublane: int,
      k_id: jax.Array,
  ) -> tuple[Any, ...]:
    del k_id
    return (_row_slice(gm_id_to_m_offset, gm_id, size_lhs_sublane), 0, 0)

  def reshape_hbm(
      self, scale: jax.Array | None, size_lhs_sublane: int
  ) -> jax.Array | None:
    assert scale is not None
    return scale.reshape(-1, size_lhs_sublane, scale.shape[-1])

  def slice_tile(
      self,
      raw_scale: jax.Array | None,
      bucket_m: int,
      tile_k: int,
      num_lanes: int,
      target_dtype: jax.typing.DTypeLike,
  ) -> jax.Array:
    del tile_k
    assert raw_scale is not None
    return raw_scale.reshape(-1, num_lanes)[:bucket_m, :1].astype(target_dtype)

  def vmem_bytes(self, tm: int, tk: int, num_lanes: int) -> int:
    del tk
    return 2 * tm * num_lanes * 4

  def hbm_bytes(self, size_m: int, size_k: int) -> int:
    del size_k
    return size_m * 4


@dataclasses.dataclass(frozen=True)
class BlockScaledLhsScale(LhsScaleLayout):
  """Pre-quantized TPU8t packed `float8_e8m0fnu` LHS scale."""

  quant_dtype: jnp.dtype

  def min_lhs_sublane(self, default_sublane: int) -> int:
    return max(default_sublane, block_scaled.packed_lhs_scale_m_group())

  def pad_m(
      self, scale: jax.Array | None, size_m: int, padded_size_m: int
  ) -> jax.Array | None:
    assert scale is not None
    if scale.ndim != 2 or scale.shape[0] != block_scaled.packed_lhs_scale_rows(size_m):
      return scale
    return pad_block_scaled_lhs_scale(scale, padded_size_m)

  def _rows_per_sublane(self, size_lhs_sublane: int) -> int:
    m_group = block_scaled.packed_lhs_scale_m_group()
    vreg_rows = block_scaled.lhs_scale_vreg_rows()
    if size_lhs_sublane <= m_group:
      return vreg_rows
    if size_lhs_sublane % m_group != 0:
      raise ValueError(
          f"size_lhs_sublane ({size_lhs_sublane}) must be <= {m_group} or a"
          f" multiple of {m_group}."
      )
    return (size_lhs_sublane // m_group) * vreg_rows

  def block_spec(
      self,
      bounded_slice_gm: pl.BoundedSlice,
      size_lhs_sublane: int,
      tile_k: int,
      num_lanes: int,
      index_map_fn: Any,
  ) -> pl.BlockSpec:
    del num_lanes
    return pl.BlockSpec(
        (
            bounded_slice_gm,
            self._rows_per_sublane(size_lhs_sublane),
            block_scaled.packed_lhs_scale_cols(tile_k, dtype=self.quant_dtype),
        ),
        index_map_fn,
    )

  def index(
      self,
      gm_id_to_m_offset: Any,
      gm_id: jax.Array,
      size_lhs_sublane: int,
      k_id: jax.Array,
  ) -> tuple[Any, ...]:
    return (_row_slice(gm_id_to_m_offset, gm_id, size_lhs_sublane), 0, k_id)

  def reshape_hbm(
      self, scale: jax.Array | None, size_lhs_sublane: int
  ) -> jax.Array | None:
    assert scale is not None
    return scale.reshape(
        -1, self._rows_per_sublane(size_lhs_sublane), scale.shape[-1]
    )

  def slice_tile(
      self,
      raw_scale: jax.Array | None,
      bucket_m: int,
      tile_k: int,
      num_lanes: int,
      target_dtype: jax.typing.DTypeLike,
  ) -> jax.Array:
    del num_lanes, target_dtype
    assert raw_scale is not None
    cols = block_scaled.packed_lhs_scale_cols(tile_k, dtype=self.quant_dtype)
    rows = block_scaled.packed_lhs_scale_rows(bucket_m)
    return raw_scale.reshape(-1, cols)[:rows]

  def vmem_bytes(self, tm: int, tk: int, num_lanes: int) -> int:
    del num_lanes
    return (
        2
        * block_scaled.packed_lhs_scale_rows(tm)
        * block_scaled.packed_lhs_scale_cols(tk, dtype=self.quant_dtype)
    )

  def hbm_bytes(self, size_m: int, size_k: int) -> int:
    return block_scaled.packed_lhs_scale_rows(size_m) * block_scaled.packed_lhs_scale_cols(
        size_k, dtype=self.quant_dtype
    )


def make_lhs_scale_layout(
    lhs_scale: jax.Array | None,
    *,
    quant_dtype: jnp.dtype | None = None,
    use_block_scaled_matmul: bool = False,
) -> LhsScaleLayout:
  """Constructs the `LhsScaleLayout` strategy for `lhs_scale`."""
  if lhs_scale is None:
    return NoLhsScale()
  if use_block_scaled_matmul and is_block_scaled_scale(lhs_scale):
    return BlockScaledLhsScale(
        quant_dtype=quant_dtype or jnp.dtype(jnp.float8_e4m3fn)
    )
  if lhs_scale.ndim >= 1 and lhs_scale.shape[0] > 0 and lhs_scale.shape != (1, 1):
    return PerRowLhsScale()
  return PerTensorLhsScale()


def is_block_scaled_scale(scale: jax.Array | None) -> bool:
  """Returns whether `scale` uses TPU8t `float8_e8m0fnu` block scaling."""
  return scale is not None and scale.dtype == jnp.float8_e8m0fnu


def supports_block_scaled(tpu_info: pltpu.TpuInfo) -> bool:
  return (
      tpu_info.chip_version == pltpu.ChipVersion.TPU_8T
      or tpu_info.generation > 8
  )


def resolve_block_scaled_lhs_dtype(
    lhs_dtype: jax.typing.DTypeLike,
    rhs_dtype: jax.typing.DTypeLike,
    lhs_quant_dtype: jax.typing.DTypeLike | None,
) -> jnp.dtype:
  """Resolves the effective quantized LHS dtype for `block_scaled_dot`."""
  lhs_dt = jnp.dtype(lhs_dtype)
  if lhs_dt in block_scaled.DTYPES:
    return lhs_dt
  if lhs_quant_dtype is not None:
    return jnp.dtype(lhs_quant_dtype)
  rhs_dt = jnp.dtype(rhs_dtype)
  return (
      rhs_dt
      if rhs_dt in block_scaled.FP8_DTYPES
      else jnp.dtype(jnp.float8_e4m3fn)
  )


def pad_e8m0_axis(
    scale: jax.Array, axis: int, target_size: int
) -> jax.Array:
  """Pads a `float8_e8m0fnu` array along `axis` with unit scale (1.0)."""
  pad = target_size - scale.shape[axis]
  if pad <= 0:
    return scale
  pad_width = [(0, 0)] * scale.ndim
  pad_width[axis] = (0, pad)
  u8 = jax.lax.bitcast_convert_type(scale, jnp.uint8)
  u8 = jnp.pad(u8, pad_width, constant_values=jnp.uint8(_E8M0_UNIT))
  return jax.lax.bitcast_convert_type(u8, jnp.float8_e8m0fnu)


def pad_block_scaled_lhs_scale(
    lhs_scale: jax.Array, padded_size_m: int
) -> jax.Array:
  """Pads `[m_scales, k_scales]` `e8m0` LHS scales to `padded_size_m // 8`."""
  target_rows = block_scaled.packed_lhs_scale_rows(padded_size_m)
  return pad_e8m0_axis(lhs_scale, 0, target_rows)


def validate_block_scaled_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    *,
    size_group: int,
    size_k: int,
    size_n: int,
    fuse_act: str | None,
    maybe_quantize_lhs: bool,
    lhs_scale: jax.Array | None,
    lhs_quant_dtype: jnp.dtype | None,
) -> None:
  """Validates inputs for TPU8t native `block_scaled_dot` matmul."""
  if not block_scaled.is_available():
    raise NotImplementedError(
        "Block-scaled matmul is not available in this build."
    )
  if not supports_block_scaled(pltpu.get_tpu_info()):
    raise NotImplementedError(
        "Block-scaled matmul requires TPU8t (or newer) hardware."
    )
  if not is_block_scaled_scale(rhs_scale):
    raise ValueError(
        "use_block_scaled_matmul=True requires float8_e8m0fnu rhs_scale."
    )
  assert rhs_scale is not None
  if fuse_act is not None:
    raise NotImplementedError("Block-scaled matmul does not support fuse_act.")

  lhs_dt = jnp.dtype(lhs.dtype)
  if lhs_dt in block_scaled.DTYPES:
    if not is_block_scaled_scale(lhs_scale):
      raise ValueError(
          "Pre-quantized block-scaled lhs requires float8_e8m0fnu lhs_scale."
      )
    if lhs_quant_dtype is not None and jnp.dtype(lhs_quant_dtype) != lhs_dt:
      raise ValueError(
          f"Pre-quantized block-scaled lhs dtype ({lhs_dt}) does not match"
          f" lhs_quant_dtype ({lhs_quant_dtype})."
      )
    expected_lhs_scale = block_scaled.packed_lhs_scale_shape(
        lhs.shape[0], size_k, dtype=lhs_dt
    )
    assert lhs_scale is not None
    if lhs_scale.shape != expected_lhs_scale:
      raise ValueError(
          f"Block-scaled lhs_scale shape {lhs_scale.shape} does not match"
          f" expected {expected_lhs_scale}."
      )
  elif lhs_dt == jnp.bfloat16:
    if not maybe_quantize_lhs:
      raise NotImplementedError(
          "Dynamic block-scaled bf16 lhs requires maybe_quantize_lhs=True."
      )
    if lhs_scale is not None:
      raise NotImplementedError(
          "Dynamic block-scaled bf16 lhs does not support lhs_scale."
      )
  else:
    raise NotImplementedError(
        "Block-scaled matmul requires bfloat16 or pre-quantized"
        f" {block_scaled.DTYPES} lhs, got {lhs.dtype}."
    )

  matmul_dtype = resolve_block_scaled_lhs_dtype(
      lhs.dtype, rhs.dtype, lhs_quant_dtype
  )
  try:
    block_scaled.check_dtype_combo(matmul_dtype, rhs.dtype)
    block_scaled.check_contracting_size(size_k, matmul_dtype)
  except ValueError as e:
    raise NotImplementedError(str(e)) from e
  num_lanes = pltpu.get_tpu_info().num_lanes
  if size_k % num_lanes != 0:
    raise NotImplementedError(
        f"Block-scaled matmul requires size_k ({size_k}) to be a multiple of"
        f" num_lanes ({num_lanes})."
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
