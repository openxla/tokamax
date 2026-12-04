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
"""Base class for PyTorch interfaces to Tokamax Flash Attention v2."""

from collections.abc import Sequence
from typing import Any, TypeVar, override

import jax
from tokamax._src.ops.experimental.flash_attention_v2 import base as jax_base
from tokamax.experimental.torch_tpu.ops import torch_op
import torch

_Config = TypeVar("_Config")


class _FlashAttentionV2(torch_op.TorchOp[_Config]):
  """Varlen Flash Attention v2 PyTorch Op using the plain-JAX reference."""

  def __init__(self) -> None:
    super().__init__()
    self.op_impl_jax = jax_base.FlashAttentionV2()
    self.jax_op_name = "base_flash_attention_v2"
    self.is_vjp = False
    self.fake_impl = self._fake_impl

  def _fake_impl(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      cu_seqlens_q: torch.Tensor,
      cu_seqlens_kv: torch.Tensor,
      q_scale: torch.Tensor | None = None,
      k_scale: torch.Tensor | None = None,
      v_scale: torch.Tensor | None = None,
      attention_sink: torch.Tensor | None = None,
      causal: bool = True,
      window_left: int = -1,
      window_right: int = -1,
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      config: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """Meta/fake implementation for symbolic shape tracing in torch.compile."""
    del k, v, cu_seqlens_q, cu_seqlens_kv, q_scale, k_scale, v_scale
    del attention_sink, causal, window_left, window_right, sm_scale
    del logits_soft_cap, mask_value, config
    return torch.empty_like(q)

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
      config: _Config | None = None,
      configs: tuple[Any, Any] | None = None,
  ) -> torch.Tensor:
    del config, configs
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
        window_left=int(window_size[0]),
        window_right=int(window_size[1]),
        sm_scale=sm_scale,
        logits_soft_cap=float(logits_soft_cap),
        mask_value=None if mask_value is None else float(mask_value),
        config=None,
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
      window_left: int = -1,
      window_right: int = -1,
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      config: tuple[int, ...] | None = None,
  ) -> jax.Array:
    del config
    assert self.op_impl_jax is not None, (
        "Forward class not set. This means that self.op_impl_jax is not set"
        " in the constructor."
    )
    out, _ = self.op_impl_jax._fwd(  # pylint: disable=protected-access
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        causal=causal,
        window_size=(window_left, window_right),
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_sink=attention_sink,
        return_residuals=False,
        config=None,
    )
    return out


# Singleton instance of base FlashAttentionV2.
FlashAttentionV2 = _FlashAttentionV2()  # pylint: disable=invalid-name
