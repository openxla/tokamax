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
"""Pallas Mosaic TPU operator wrappers for causal depthwise 1D convolution."""

# Dimensions.
#   B  batch size
#   S  sequence length
#   C  channel count
#   K  depthwise convolution kernel width

import dataclasses
import itertools
import math
from typing import Annotated, Any, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.causal_conv1d import base
from tokamax._src.ops.experimental.causal_conv1d import pallas_mosaic_tpu_kernel as kernel_lib

_BLOCK_S_CANDIDATES = (256, 128, 64, 32, 16, 8)
_BLOCK_C_CANDIDATES = (1024, 512, 256, 128)
_V7X_BLOCK_S_CANDIDATES = (1024, 512, 256, 128, 64, 32, 16, 8)
_V7X_BLOCK_C_CANDIDATES = (2048, 1024, 512, 256, 128)
# Leave headroom under TPU v7x's 32 MiB default scoped VMEM for double-buffered
# x, dy, dx tiles (6x) plus weights, mask, and halo scratch.
_MAX_TILE_VMEM_BYTES = 28 * 1024 * 1024
_SUPPORTED_DTYPES = frozenset({
    jnp.dtype(jnp.bfloat16),
    jnp.dtype(jnp.float32),
})


def _tpu_generation() -> int | None:
  try:
    return pltpu.get_tpu_info().generation
  except (ValueError, RuntimeError):
    return None


def _resolve_interpret(interpret: bool) -> bool | pltpu.InterpretParams:
  if not interpret:
    return False
  return pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")


def _fits_vmem(block_s: int, block_c: int, dtype: jnp.dtype) -> bool:
  return (
      6 * block_s * block_c * jnp.dtype(dtype).itemsize <= _MAX_TILE_VMEM_BYTES
  )


def _is_valid_block_s(
    block_s: int, seq_len: int, sublanes: int, sublane_tiling: int
) -> bool:
  if block_s < sublanes or block_s % sublanes != 0 or seq_len % block_s != 0:
    return False
  if block_s < seq_len and block_s % sublane_tiling != 0:
    return False
  return True


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tile configuration for Pallas Mosaic TPU causal_conv1d.

  Attributes:
    block_s: Sequence tile size along S (positive multiple of 8).
    block_c: Channel tile size along C (positive multiple of 128).
  """

  block_s: Annotated[int, pydantic.Field(gt=0, multiple_of=8)] = 256
  block_c: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 1024


def _channel_granularity(
    channels: int, split_sizes: tuple[int, ...] | None
) -> int:
  if split_sizes is None:
    return channels
  return math.gcd(*split_sizes)


def _check_tpu_supported(
    x: jax.Array | base.AbstractArray,
    kernel: jax.Array | base.AbstractArray,
    *,
    split_sizes: tuple[int, ...] | None,
    dtype: jnp.dtype,
    config: Config | None = None,
) -> None:
  """Raises NotImplementedError for shapes or dtypes unsupported on Mosaic TPU."""
  sublanes, lanes = kernel_lib.tpu_tile_shape()
  batch, seq_len, channels = x.shape
  k_size, _, _ = kernel.shape
  canon_dtype = jnp.dtype(dtype)
  if batch < 1:
    raise NotImplementedError(
        f"Mosaic TPU causal_conv1d requires batch >= 1, got {batch}."
    )
  if canon_dtype not in _SUPPORTED_DTYPES:
    raise NotImplementedError(
        "Mosaic TPU causal_conv1d supports bfloat16/float32, got"
        f" {canon_dtype}."
    )
  if (
      jnp.dtype(x.dtype) not in _SUPPORTED_DTYPES
      or jnp.dtype(kernel.dtype) not in _SUPPORTED_DTYPES
  ):
    raise NotImplementedError(
        "Mosaic TPU causal_conv1d requires bfloat16/float32 inputs, got"
        f" x={x.dtype}, kernel={kernel.dtype}."
    )
  if k_size > kernel_lib.MAX_KERNEL_SIZE:
    raise NotImplementedError(
        "Mosaic TPU causal_conv1d supports kernel_size <= "
        f"{kernel_lib.MAX_KERNEL_SIZE}, got {k_size}."
    )
  if seq_len < sublanes or seq_len % sublanes != 0:
    raise NotImplementedError(
        f"Sequence length S={seq_len} must be a positive multiple of"
        f" {sublanes}."
    )
  c_gcd = _channel_granularity(channels, split_sizes)
  if c_gcd < lanes or c_gcd % lanes != 0:
    raise NotImplementedError(
        f"Channel/split granularity {c_gcd} must be a positive multiple of"
        f" {lanes}."
    )
  if config is not None:
    sublane_tiling = kernel_lib.tpu_sublane_tiling(canon_dtype)
    if config.block_s < sublanes or config.block_s % sublanes != 0:
      raise NotImplementedError(
          f"block_s={config.block_s} must be a positive multiple of"
          f" sublanes={sublanes}."
      )
    if seq_len % config.block_s != 0:
      raise NotImplementedError(
          f"block_s={config.block_s} does not divide S={seq_len}."
      )
    if config.block_s < seq_len and config.block_s % sublane_tiling != 0:
      raise NotImplementedError(
          f"block_s={config.block_s} must be a multiple of sublane tiling"
          f" {sublane_tiling} for dtype={canon_dtype} when block_s < S."
      )
    if config.block_c < lanes or config.block_c % lanes != 0:
      raise NotImplementedError(
          f"block_c={config.block_c} must be a positive multiple of"
          f" lanes={lanes}."
      )
    if c_gcd % config.block_c != 0:
      raise NotImplementedError(
          f"block_c={config.block_c} does not divide channel granularity"
          f" {c_gcd}."
      )


def _valid_candidates(
    seq_len: int, c_gcd: int, dtype: jnp.dtype
) -> list[tuple[int, int]]:
  """Returns VMEM-safe, hardware-aligned (block_s, block_c) candidates."""
  sublanes, lanes = kernel_lib.tpu_tile_shape()
  sublane_tiling = kernel_lib.tpu_sublane_tiling(jnp.dtype(dtype))
  gen = _tpu_generation()
  if gen is not None and gen >= 7:
    bs_cands, bc_cands = _V7X_BLOCK_S_CANDIDATES, _V7X_BLOCK_C_CANDIDATES
  else:
    bs_cands, bc_cands = _BLOCK_S_CANDIDATES, _BLOCK_C_CANDIDATES
  valid_bs = [
      bs
      for bs in bs_cands
      if _is_valid_block_s(bs, seq_len, sublanes, sublane_tiling)
  ]
  valid_bc = [
      bc
      for bc in bc_cands
      if bc >= lanes and bc % lanes == 0 and c_gcd % bc == 0
  ]
  return [
      (bs, bc)
      for bs, bc in itertools.product(valid_bs, valid_bc)
      if _fits_vmem(bs, bc, dtype)
  ]


def _select_heuristic_config(ba: op.BoundArguments) -> Config:
  """Selects largest valid (block_s, block_c) tile for the bound arguments."""
  x = ba.arguments["x"]
  kernel = ba.arguments["kernel"]
  split_sizes = ba.arguments["split_sizes"]
  dtype = ba.arguments["dtype"]
  _check_tpu_supported(x, kernel, split_sizes=split_sizes, dtype=dtype)
  _, seq_len, channels = x.shape
  c_gcd = _channel_granularity(channels, split_sizes)
  pairs = _valid_candidates(seq_len, c_gcd, dtype)
  if not pairs:
    raise NotImplementedError(
        f"No aligned Mosaic TPU tile fits S={seq_len}, C_gcd={c_gcd},"
        f" dtype={dtype}."
    )
  block_s, block_c = pairs[0]
  return Config(block_s=block_s, block_c=block_c)


def _select_autotuning_configs(ba: op.BoundArguments) -> set[Config]:
  """Enumerates valid (block_s, block_c) configs for autotuning."""
  x = ba.arguments["x"]
  kernel = ba.arguments["kernel"]
  split_sizes = ba.arguments["split_sizes"]
  dtype = ba.arguments["dtype"]
  try:
    _check_tpu_supported(x, kernel, split_sizes=split_sizes, dtype=dtype)
  except NotImplementedError:
    return set()
  _, seq_len, channels = x.shape
  c_gcd = _channel_granularity(channels, split_sizes)
  return {
      Config(block_s=bs, block_c=bc)
      for bs, bc in _valid_candidates(seq_len, c_gcd, dtype)
  }


def _is_supported_device(device: jax.Device, interpret: bool) -> bool:
  if interpret:
    return True
  if device.platform != "tpu":
    return False
  try:
    with jax.default_device(device):
      return pltpu.get_tpu_info().generation >= 6
  except (ValueError, RuntimeError):
    return True


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuCausalConv1d(base.CausalConv1d[Config, Any]):
  """Pallas Mosaic TPU causal depthwise 1D convolution."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False
  _: dataclasses.KW_ONLY
  interpret: bool = False

  def __post_init__(self) -> None:
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          base.CausalConv1dVjp(bypass_device_check=self.bypass_device_check),
      )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      x: Float[Array, "B S C"],
      kernel: Float[Array, "K 1 C"],
      *,
      activation: base.Activation,
      split_sizes: tuple[int, ...] | None,
      mask: base.Mask | None,
      masked_splits: tuple[bool, ...] | None,
      dtype: jnp.dtype,
      return_residuals: bool,
      config: Config,
  ) -> tuple[base.Output, base.Residuals]:
    del return_residuals
    _check_tpu_supported(
        x, kernel, split_sizes=split_sizes, dtype=dtype, config=config
    )
    out = kernel_lib.causal_conv1d_fwd_pallas(
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
        dtype=dtype,
        block_s=config.block_s,
        block_c=config.block_c,
        interpret=_resolve_interpret(self.interpret),
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    return _select_heuristic_config(ba)

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    return _select_autotuning_configs(ba)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return _is_supported_device(device, self.interpret)
