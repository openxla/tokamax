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
"""Pallas Mosaic TPU operator wrappers for the indexer KD ops."""

import dataclasses
import itertools
from typing import Annotated, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.indexer_kd import base
from tokamax._src.ops.experimental.indexer_kd import pallas_mosaic_tpu_dense_kernel as dense_kernel

# Fraction of the VMEM capacity used as the scoped VMEM limit; XLA keeps part
# of the VMEM for itself.
_VMEM_LIMIT_FRACTION = 0.75


def _vmem_limit_bytes() -> int | None:
  """Scoped VMEM limit, or None (compiler default) when no TPU is active."""
  try:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * _VMEM_LIMIT_FRACTION)
  except (ValueError, RuntimeError):
    return None


def _fits_vmem(
    ba: op.BoundArguments,
    block_q: int,
    block_k: int,
    vmem_limit_bytes: int | None,
) -> bool:
  """Checks whether a `(block_q, block_k)` tile fits in `vmem_limit_bytes`."""
  if vmem_limit_bytes is None:
    return True
  q_abs = ba.arguments["q_abs"]
  latents = ba.arguments["latents"]
  qi = ba.arguments["qi"]
  k = ba.arguments["k"]
  h, c = q_abs.shape[-2], q_abs.shape[-1]
  j, d = qi.shape[-2], qi.shape[-1]
  q_abs_bytes = q_abs.dtype.itemsize
  latents_bytes = latents.dtype.itemsize
  qi_bytes = qi.dtype.itemsize
  k_bytes = k.dtype.itemsize
  # Peak VMEM across forward, `_dq_kernel`, and `_dk_kernel`: double-buffered
  # inputs, f32 gradient outputs/scratches, and `[block_q, block_k]` tiles.
  estimated = (
      2 * block_q * h * c * q_abs_bytes
      + 2 * block_k * c * latents_bytes
      + 2 * block_q * j * d * qi_bytes
      + 2 * block_k * d * k_bytes
      + max(12 * block_q * j * d, 12 * block_k * d)
      + 8 * block_q * (h + j) * block_k
  )
  return estimated <= vmem_limit_bytes


def _check_inputs(
    q_abs: jax.Array,
    latents: jax.Array,
    qi: jax.Array,
    w: jax.Array,
    k: jax.Array,
    fp32_scores: bool,
) -> None:
  """Raises `NotImplementedError` for inputs the kernels do not support."""
  for name, arr in (
      ("q_abs", q_abs),
      ("latents", latents),
      ("qi", qi),
      ("w", w),
      ("k", k),
  ):
    if arr.dtype not in (jnp.bfloat16, jnp.float32):
      raise NotImplementedError(
          f"{name} dtype {arr.dtype} is not supported; expected bfloat16 or"
          " float32."
      )
  if q_abs.dtype != latents.dtype:
    raise NotImplementedError(
        f"q_abs ({q_abs.dtype}) and latents ({latents.dtype}) must have the"
        " same dtype."
    )
  if not fp32_scores and qi.dtype != k.dtype:
    raise NotImplementedError(
        f"qi ({qi.dtype}) and k ({k.dtype}) must have the same dtype unless"
        " fp32_scores=True."
    )
  if not all(x.size for x in (q_abs, latents, qi, w, k)):
    raise NotImplementedError("Empty inputs are not supported.")


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class DenseConfig:
  """Tiling of the dense KD kernels.

  Attributes:
    block_q: Query tile size along `T` (positive multiple of 8).
    block_k: Key tile size along `S` (positive multiple of 128).
    vmem_limit_bytes: Scoped VMEM limit in bytes, or None for the compiler
      default.
  """

  block_q: Annotated[int, pydantic.Field(gt=0, multiple_of=8)] = 8
  block_k: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 512
  vmem_limit_bytes: pydantic.PositiveInt | None = None


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuIndexerKdDense(base.IndexerKdDense[DenseConfig]):
  """Pallas Mosaic TPU dense indexer KD loss."""

  config_cls: ClassVar[type[DenseConfig]] = DenseConfig
  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q_abs: Float[Array, "*B T H C"],
      latents: Float[Array, "*B S C"],
      qi: Float[Array, "*B T J D"],
      w: Float[Array, "*B T J"],
      k: Float[Array, "*B S D"],
      *,
      q_positions: Int[Array, "*B T"] | None = None,
      q_segment_ids: Int[Array, "*B T"] | None = None,
      kv_segment_ids: Int[Array, "*B S"] | None = None,
      fp32_scores: bool = False,
      return_residuals: bool = False,
      config: DenseConfig,
  ) -> tuple[Float[Array, "*B T"], None]:
    del return_residuals
    _check_inputs(q_abs, latents, qi, w, k, fp32_scores)
    *_, T, H, _ = q_abs.shape
    S = latents.shape[-2]
    J = qi.shape[-2]
    try:
      dense_kernel.check_tiling(
          T=T,
          S=S,
          H=H,
          J=J,
          block_q=config.block_q,
          block_k=config.block_k,
      )
    except ValueError as e:
      raise NotImplementedError(str(e)) from e
    out = dense_kernel.indexer_kd_dense(
        q_abs,
        latents,
        qi,
        w,
        k,
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        block_q=config.block_q,
        block_k=config.block_k,
        fp32_scores=fp32_scores,
        vmem_limit_bytes=config.vmem_limit_bytes,
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> DenseConfig:
    S = ba.arguments["latents"].shape[-2]
    vmem_limit_bytes = _vmem_limit_bytes()
    block_k = next(
        (
            b
            for b in (512, 256, 128)
            if S % b == 0 and _fits_vmem(ba, 8, b, vmem_limit_bytes)
        ),
        None,
    )
    if block_k is None:
      if not _fits_vmem(ba, 8, 128, vmem_limit_bytes):
        raise NotImplementedError(
            "No (block_q, block_k) tile fits in"
            f" {vmem_limit_bytes} bytes of VMEM."
        )
      block_k = 128
    return DenseConfig(
        block_q=8, block_k=block_k, vmem_limit_bytes=vmem_limit_bytes
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[DenseConfig]:
    T = ba.arguments["q_abs"].shape[-3]
    S = ba.arguments["latents"].shape[-2]
    vmem_limit_bytes = _vmem_limit_bytes()
    return {
        DenseConfig(
            block_q=block_q, block_k=block_k, vmem_limit_bytes=vmem_limit_bytes
        )
        for block_q, block_k in itertools.product(
            (8, 16), (128, 256, 512, 1024)
        )
        if T % block_q == 0
        and S % block_k == 0
        and _fits_vmem(ba, block_q, block_k, vmem_limit_bytes)
    }

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    try:
      with jax.default_device(device):
        return pltpu.get_tpu_info().generation >= 5
    except (ValueError, RuntimeError):
      return True
