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
"""Pallas/Mosaic TPU operator wrapper for Muir linear attention."""

import dataclasses
from typing import Annotated, ClassVar

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.muir import base
from tokamax._src.ops.experimental.muir import pallas_mosaic_tpu_kernel as kernel
from typing_extensions import override


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Configuration for the Pallas/Mosaic TPU Muir attention kernel.

  Attributes:
    chunk_size: Within-chunk token length in ``{128, 256}``.
    mini_batch: Optional head streams ``MB`` packed per Pallas program.
    rematerialize: When ``True``, recomputes ``(M, T^{-1}, Z)`` in backward
      instead of saving them as HBM residuals.
    interpret: Optional Pallas CPU interpret mode override.
    vmem_limit_bytes: Optional explicit VMEM limit passed to Pallas
      ``CompilerParams``.
  """

  chunk_size: Annotated[int, pydantic.Field(gt=0)] = 256
  mini_batch: Annotated[int, pydantic.Field(gt=0)] | None = None
  rematerialize: bool = False
  interpret: bool | None = None
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None


def _requested_chunk_size(ba: op.BoundArguments) -> int:
  requested = ba.arguments.get("chunk_size")
  return 256 if requested is None else int(requested)


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuMuirAttention(base.MuirAttention[Config, None]):
  """VMEM-fused Pallas/Mosaic TPU implementation of Muir linear attention."""

  config_cls: ClassVar[type[Config]] = Config

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q_hat: Float[Array, "d0 d1 d2 K"],
      k: Float[Array, "d0 d1 d2 K"],
      k_hat: Float[Array, "d0 d1 d2 K"],
      v_hat: Float[Array, "d0 d1 d2 V"],
      log_alpha: Float[Array, "d0 d1 d2 K"],
      *,
      init_state: Float[Array, "B H K V"] | None = None,
      output_final_state: bool = False,
      chunk_size: int | None = None,
      high_prec: bool | None = None,
      rms_scale: Float[Array, "..."] | None = None,
      rms_eps: float = 1e-5,
      out_gate: Float[Array, "d0 d1 d2 V"] | None = None,
      head_major: bool = True,
      return_residuals: bool = False,
      config: Config,
  ) -> tuple[base.Output, None]:
    del return_residuals
    resolved_chunk_size = (
        config.chunk_size if chunk_size is None else chunk_size
    )
    if resolved_chunk_size not in (128, 256):
      raise NotImplementedError(
          "`mosaic_tpu` supports chunk_size in {128, 256}; got"
          f" {resolved_chunk_size}."
      )
    operand_dtypes = (
        q_hat.dtype,
        k.dtype,
        k_hat.dtype,
        v_hat.dtype,
        log_alpha.dtype,
    )
    if out_gate is not None:
      operand_dtypes += (out_gate.dtype,)
    unsupported = [
        dt for dt in operand_dtypes if dt not in (jnp.bfloat16, jnp.float32)
    ]
    if unsupported:
      raise NotImplementedError(
          "`mosaic_tpu` supports bfloat16 and float32 inputs only; got"
          f" {unsupported[0]}."
      )
    out, s_final = kernel.muir_pl_chunkwise(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=resolved_chunk_size,
        mini_batch=config.mini_batch,
        high_prec=high_prec,
        interpret=config.interpret,
        rematerialize=config.rematerialize,
        vmem_limit_bytes=config.vmem_limit_bytes,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
    return (out, s_final), None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    return Config(chunk_size=_requested_chunk_size(ba))

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    requested = ba.arguments.get("chunk_size")
    if requested is not None:
      if int(requested) not in (128, 256):
        return set()
      return {Config(chunk_size=int(requested))}
    return {Config(chunk_size=128), Config(chunk_size=256)}

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if self.config is not None and self.config.interpret:
      return True
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 5
