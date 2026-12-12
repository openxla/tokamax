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
"""Base class for PyTorch interfaces to Tokamax Routing MoE operators."""

from typing import Any, TypeVar, override
import jax
from tokamax._src.ops.experimental.routing_moe.adaptor import base as jax_base
from tokamax.experimental.torch_tpu.ops import torch_op
import torch

_Config = TypeVar("_Config")


class _RoutingMoe(torch_op.TorchOp[_Config]):
  """Base class for Routing MoE operators."""

  def __init__(self) -> None:
    super().__init__()
    # The reference op uses `jax.lax.ragged_dot`, whose default lowering
    # (`mhlo.ragged_dot`) is not supported by `torch_tpu`'s compiler pipeline.
    jax.config.update("jax_ragged_dot_use_ragged_dot_instruction", False)
    self.jax_op_name = "base_routing_moe"
    self.op_impl_jax = jax_base.RoutingMoe()
    self.is_vjp = False
    self.fake_impl = self._fake_impl

  def _fake_impl(
      self,
      hidden_states: torch.Tensor,
      *args: Any,
      **kwargs: Any,
  ) -> torch.Tensor:
    """Meta/fake implementation for symbolic shape tracing in torch.compile."""
    del args, kwargs
    return torch.empty_like(hidden_states)

  @override
  def __call__(
      self,
      hidden_states: torch.Tensor,
      topk_weights: torch.Tensor,
      topk_indices: torch.Tensor,
      w1: torch.Tensor,
      w2: torch.Tensor,
      w1_scale: torch.Tensor | None = None,
      w2_scale: torch.Tensor | None = None,
      w1_bias: torch.Tensor | None = None,
      w2_bias: torch.Tensor | None = None,
      *,
      activation: str = "silu",
      config: _Config | None = None,
  ) -> torch.Tensor:
    del config
    assert self._torch_tokamax_op is not None, "Forward op not registered."
    return self._torch_tokamax_op(
        hidden_states,
        topk_weights,
        topk_indices.to(torch.int32),
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        activation=activation,
    )

  @override
  def op_impl_call(
      self,
      hidden_states: jax.Array,
      topk_weights: jax.Array,
      topk_indices: jax.Array,
      w1: jax.Array,
      w2: jax.Array,
      w1_scale: jax.Array | None = None,
      w2_scale: jax.Array | None = None,
      w1_bias: jax.Array | None = None,
      w2_bias: jax.Array | None = None,
      activation: str = "silu",
  ) -> jax.Array:
    assert self.op_impl_jax is not None, "Forward class not set."
    out, _ = self.op_impl_jax._fwd(  # pylint: disable=protected-access
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        activation=activation,
        config=None,
    )
    return out


RoutingMoe = _RoutingMoe()  # pylint: disable=invalid-name
