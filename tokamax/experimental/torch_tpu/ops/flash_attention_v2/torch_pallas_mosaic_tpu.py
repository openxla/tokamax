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
"""Tokamax PyTorch wrapper for Pallas Mosaic TPU v7x Flash Attention v2."""

from collections.abc import Sequence
import dataclasses
from typing import Any, Literal, override

import jax
from tokamax._src.ops.experimental.flash_attention_v2 import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops import torch_op
from tokamax.experimental.torch_tpu.ops.flash_attention_v2 import torch_base
import torch

Config = jax_pallas_mosaic_tpu.Config

_IO_LAYOUT_TO_INT: dict[Literal["auto", "native", "blocked"], int] = {
    "auto": 0,
    "native": 1,
    "blocked": 2,
}
_INT_TO_IO_LAYOUT: dict[int, Literal["auto", "native", "blocked"]] = {
    v: k for k, v in _IO_LAYOUT_TO_INT.items()
}


class _PallasMosaicTpuFlashAttentionV2(
    torch_base._FlashAttentionV2[Config]  # pylint: disable=protected-access
):
  """Pallas Mosaic TPU v7x Flash Attention v2 Op wrapped for PyTorch."""

  def __init__(self) -> None:
    torch_op.TorchOp.__init__(self)
    self.op_impl_jax = jax_pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2()
    self.jax_op_name = "pallas_mosaic_tpu_flash_attention_v2"
    self.is_vjp = False
    self.fake_impl = self._fake_impl

  @override
  def deconstruct_config(  # pyrefly: ignore[bad-override]
      self, config: Config | None
  ) -> tuple[int, ...] | None:
    """Deconstructs a Config object into a flat 7-int tuple for jax_op."""
    if config is None:
      return None
    assert (
        len(dataclasses.fields(config)) == 7
    ), f"Expected 7 fields in Config, got {len(dataclasses.fields(config))}."
    return (
        int(config.kv_lookahead),
        -1 if config.kv_cache_tiles is None else int(config.kv_cache_tiles),
        -1 if config.output_buffers is None else int(config.output_buffers),
        int(config.q_residency),
        int(config.q_buffers),
        -1 if config.kv_ring_buffers is None else int(config.kv_ring_buffers),
        _IO_LAYOUT_TO_INT[config.io_layout],
    )

  @override
  def reconstruct_config(self, *config_parts: Any) -> Config:
    """Rebuilds the deconstructed 7-int tuple back into a Config."""
    if not config_parts or config_parts[0] is None:
      raise ValueError("Forward config cannot be None.")
    flat = config_parts[0]
    if isinstance(flat, Config):
      return flat
    assert len(flat) == 7, f"Invalid config: {flat!r}"
    return Config(
        kv_lookahead=int(flat[0]),  # type: ignore[arg-type]
        kv_cache_tiles=None if flat[1] < 0 else int(flat[1]),
        output_buffers=None if flat[2] < 0 else int(flat[2]),  # type: ignore[arg-type]
        q_residency=int(flat[3]),  # type: ignore[arg-type]
        q_buffers=int(flat[4]),  # type: ignore[arg-type]
        kv_ring_buffers=None if flat[5] < 0 else int(flat[5]),
        io_layout=_INT_TO_IO_LAYOUT[int(flat[6])],
    )

  @override
  def __call__(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      cu_seqlens_q: torch.Tensor,
      cu_seqlens_kv: torch.Tensor,
      *,
      causal: bool = True,
      window_size: tuple[int, int] = (-1, -1),
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      q_scale: torch.Tensor | None = None,
      k_scale: torch.Tensor | None = None,
      v_scale: torch.Tensor | None = None,
      attention_sink: torch.Tensor | None = None,
      config: Config | None = None,
      configs: tuple[Config | None, Any] | None = None,
  ) -> torch.Tensor:
    fwd_config = config if configs is None else configs[0]
    assert self._torch_tokamax_op is not None, (
        "Forward op not registered. This means that self.op_impl_jax is not set"
        " in the constructor."
    )
    return self._torch_tokamax_op(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_sink=attention_sink,
        causal=causal,
        window_size=(int(window_size[0]), int(window_size[1])),
        sm_scale=sm_scale,
        logits_soft_cap=float(logits_soft_cap),
        mask_value=None if mask_value is None else float(mask_value),
        config=self.deconstruct_config(fwd_config),
    )

  @override
  def op_impl_call(
      self,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      cu_seqlens_q: jax.Array,
      cu_seqlens_kv: jax.Array,
      q_scale: jax.Array | None = None,
      k_scale: jax.Array | None = None,
      v_scale: jax.Array | None = None,
      attention_sink: jax.Array | None = None,
      causal: bool = True,
      window_size: Sequence[int] = (-1, -1),
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      config: tuple[int, ...] | None = None,
  ) -> jax.Array:
    assert self.op_impl_jax is not None, (
        "Forward class not set. This means that self.op_impl_jax is not set"
        " in the constructor."
    )
    assert config is not None, "Forward config not set."
    kernel_cfg = self.reconstruct_config(config)
    out, _ = self.op_impl_jax._fwd(  # pylint: disable=protected-access
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        causal=causal,
        window_size=(int(window_size[0]), int(window_size[1])),
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_sink=attention_sink,
        return_residuals=False,
        config=kernel_cfg,
    )
    return out


# Singleton instance of Pallas Mosaic TPU FlashAttentionV2.
PallasMosaicTpuFlashAttentionV2 = _PallasMosaicTpuFlashAttentionV2()  # pylint: disable=invalid-name
