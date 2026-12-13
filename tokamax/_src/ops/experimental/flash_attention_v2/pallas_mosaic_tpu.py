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
"""Pallas/Mosaic TPU v7x backend for varlen Flash Attention v2."""

import math
from typing import Annotated, ClassVar, Literal, override

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.flash_attention_v2 import base
from tokamax._src.ops.experimental.flash_attention_v2.kernel import api as kernel_api
from tokamax._src.ops.experimental.flash_attention_v2.kernel import config as kernel_config


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Autotuning parameters for the Flash Attention v2 TPU v7x Pallas kernel.

  Attributes:
    kv_lookahead: Number of KV tiles prefetched ahead (2, 4, or 6).
    kv_cache_tiles: Optional number of pinned KV cache tiles in VMEM.
    output_buffers: Number of output VMEM buffers (1 or 2), or None for auto.
    q_residency: Number of resident Q rows per program (512 or 1024).
    q_buffers: Number of Q VMEM buffers (1 or 2).
    kv_ring_buffers: Optional ring buffer slot count (0 for full residency, or
      at least `kv_lookahead + 3`).
    io_layout: IO path selection (`"auto"`, `"native"`, or `"blocked"`).
  """

  kv_lookahead: Literal[2, 4, 6] = kernel_config.DEFAULT_KV_LOOKAHEAD
  kv_cache_tiles: Annotated[int, pydantic.Field(ge=0)] | None = None
  output_buffers: Literal[1, 2] | None = None
  q_residency: Literal[512, 1024] = kernel_config.DEFAULT_Q_ROWS
  q_buffers: Literal[1, 2] = 1
  kv_ring_buffers: Annotated[int, pydantic.Field(ge=0)] | None = None
  io_layout: Literal["auto", "native", "blocked"] = "auto"

  def __post_init__(self) -> None:
    # Delegate cross-field invariant validation to TuningConfig.
    self.to_tuning_config()

  def to_tuning_config(self) -> kernel_config.TuningConfig:
    """Converts this Tokamax Config into a kernel `TuningConfig`."""
    return kernel_config.TuningConfig(
        kv_lookahead=self.kv_lookahead,
        kv_cache_tiles=self.kv_cache_tiles,
        output_buffers=self.output_buffers,
        q_residency=self.q_residency,
        q_buffers=self.q_buffers,
        kv_ring_buffers=self.kv_ring_buffers,
        io_layout=self.io_layout,
    )


class PallasMosaicTpuFlashAttentionV2(base.FlashAttentionV2[Config]):
  """Tokamax operator invoking the TPU v7x pipelined varlen Flash Attention v2 kernel."""

  config_cls: ClassVar[type[Config]] = Config

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "Tq Hq D"],
      k: Float[Array, "Tkv Hkv D"],
      v: Float[Array, "Tkv Hkv D"],
      cu_seqlens_q: Int[Array, "B_plus_1"],
      cu_seqlens_kv: Int[Array, "B_plus_1"],
      *,
      causal: bool = True,
      window_size: tuple[int, int] = (-1, -1),
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      q_scale: base.HeadValue | None = None,
      k_scale: base.HeadValue | None = None,
      v_scale: base.HeadValue | None = None,
      attention_sink: base.HeadValue | None = None,
      return_residuals: bool = False,
      config: Config,
  ) -> tuple[Float[Array, "Tq Hq D"], None]:
    del return_residuals
    if (
        not pltpu.is_tpu_device()
        or pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X
    ):
      raise NotImplementedError(
          "PallasMosaicTpuFlashAttentionV2 requires TPU v7x."
      )
    if (
        q.dtype != jnp.bfloat16
        or k.dtype != jnp.bfloat16
        or v.dtype != jnp.bfloat16
    ):
      raise NotImplementedError(
          "PallasMosaicTpuFlashAttentionV2 requires bfloat16 Q/K/V, got"
          f" ({q.dtype}, {k.dtype}, {v.dtype})."
      )
    head_dim = q.shape[2]
    if not (0 < head_dim <= kernel_config.MAX_HEAD_DIM):
      raise NotImplementedError(
          f"PallasMosaicTpuFlashAttentionV2 supports 0 < head_dim <="
          f" {kernel_config.MAX_HEAD_DIM}, got {head_dim}."
      )
    if config.io_layout == "blocked" and head_dim != kernel_config.HEAD_DIM:
      raise NotImplementedError(
          f"Blocked IO requires head_dim == {kernel_config.HEAD_DIM}, got"
          f" {head_dim}."
      )

    effective_mask_value = -math.inf if mask_value is None else mask_value
    out = kernel_api.flash_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        causal=causal,
        window_size=window_size,
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        mask_value=effective_mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_sink=attention_sink,
        tuning=config.to_tuning_config(),
    )
    if q.shape[0] > 0:
      valid = jnp.arange(q.shape[0], dtype=jnp.int32) < cu_seqlens_q[-1]
      out = jnp.where(valid[:, None, None], out, jnp.zeros((), dtype=out.dtype))
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q = ba.arguments["q"]
    k = ba.arguments["k"]
    cu_seqlens_q = ba.arguments["cu_seqlens_q"]
    mask_val = ba.arguments["mask_value"]
    tuning = kernel_config.select_tuning(
        q.shape[0],
        k.shape[0],
        cu_seqlens_q.shape[0] - 1,
        q.shape[1],
        k.shape[1],
        causal=ba.arguments["causal"],
        window_size=ba.arguments["window_size"],
        mask_value=-math.inf if mask_val is None else mask_val,
    )
    return Config(
        kv_lookahead=tuning.kv_lookahead,
        kv_cache_tiles=tuning.kv_cache_tiles,
        output_buffers=tuning.output_buffers,
        q_residency=tuning.q_residency,
        q_buffers=tuning.q_buffers,
        kv_ring_buffers=tuning.kv_ring_buffers,
        io_layout=tuning.io_layout,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q = ba.arguments["q"]
    configs = {self._get_heuristics_config(ba)}
    for q_residency in (kernel_config.DEFAULT_Q_ROWS, kernel_config.MAX_Q_ROWS):
      for kv_lookahead in (2, 4):
        configs.add(
            Config(
                q_residency=q_residency,
                kv_lookahead=kv_lookahead,
                io_layout="auto",
            )
        )
    if q.shape[2] == kernel_config.HEAD_DIM:
      configs.add(Config(q_residency=kernel_config.DEFAULT_Q_ROWS, io_layout="native"))
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return (
        device.platform == "tpu"
        and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
    )
