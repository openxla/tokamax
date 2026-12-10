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
"""Routing MoE base operator class."""

import math
from typing import Any, TypeVar
import jax
from jaxtyping import Array
from jaxtyping import Float
from jaxtyping import Int
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.routing_moe.adaptor import reference
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from typing_extensions import override

_Config = TypeVar("_Config")
AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray


class RoutingMoe(op.Op[Any, jax.Array, None, _Config, Any]):
  """Base operator interface for Tokamax Routing MoE."""

  @jaxtyping.jaxtyped
  @override
  def bind(
      self,
      hidden_states: Float[Array | AbstractArray, "T H"],
      topk_weights: Float[Array | AbstractArray, "T K"],
      topk_indices: Int[Array | AbstractArray, "T K"],
      w1: Array | AbstractArray,
      w2: Array | AbstractArray,
      w1_scale: Array | AbstractArray | None = None,
      w2_scale: Array | AbstractArray | None = None,
      w1_bias: Array | AbstractArray | None = None,
      w2_bias: Array | AbstractArray | None = None,
      mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
      activation: str = "silu",
      tp_axis: tensor_spec.AxisSpec = None,
      ep_axis: tensor_spec.AxisSpec = None,
      use_sp: bool = False,
      reduce_output: bool = True,
      ep_shard_idx: Int[Array | AbstractArray, "S"] | None = None,
      *,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    if topk_weights.shape != topk_indices.shape:
      raise ValueError(
          f"topk_weights.shape {topk_weights.shape} does not match"
          f" topk_indices.shape {topk_indices.shape}."
      )
    if topk_weights.shape[0] != hidden_states.shape[0]:
      raise ValueError(
          f"topk_weights tokens {topk_weights.shape[0]} does not match"
          f" hidden_states tokens {hidden_states.shape[0]}."
      )
    ep_axes = tensor_spec.normalize_axis(ep_axis)
    if (
        ep_shard_idx is not None
        and ep_axes
        and mesh is not None
        and all(ax in mesh.shape for ax in ep_axes)
    ):
      ep_size = math.prod(mesh.shape[ax] for ax in ep_axes)
      if ep_shard_idx.shape[0] != ep_size:
        raise ValueError(
            f"ep_shard_idx length {ep_shard_idx.shape[0]} does not match"
            f" mesh axis {ep_axis!r} size {ep_size}."
        )
    return super().bind(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        mesh=mesh,
        activation=activation,
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=use_sp,
        reduce_output=reduce_output,
        ep_shard_idx=ep_shard_idx,
        return_residuals=return_residuals,
    )

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      hidden_states: Float[Array, "T H"],
      topk_weights: Float[Array, "T K"],
      topk_indices: Int[Array, "T K"],
      w1: Array,
      w2: Array,
      w1_scale: Array | None = None,
      w2_scale: Array | None = None,
      w1_bias: Array | None = None,
      w2_bias: Array | None = None,
      mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
      activation: str = "silu",
      tp_axis: tensor_spec.AxisSpec = None,
      ep_axis: tensor_spec.AxisSpec = None,
      use_sp: bool = False,
      reduce_output: bool = True,
      ep_shard_idx: Int[Array, "S"] | None = None,
      *,
      return_residuals: bool = False,
      config: _Config | None = None,
  ) -> tuple[jax.Array, None]:
    del config, return_residuals
    return (
        reference.routing_moe_reference(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            mesh=mesh,
            activation=activation,
            tp_axis=tp_axis,
            ep_axis=ep_axis,
            use_sp=use_sp,
            reduce_output=reduce_output,
            ep_shard_idx=ep_shard_idx,
        ),
        None,
    )
