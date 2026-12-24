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
"""Static problem specification for the routing MoE input collective."""

import dataclasses
import math
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class InputCollectiveSpec:
  """Validated problem specification for the input collective.

  Attributes:
    x: Local shard activation spec in compact layout.
    topk: Number of routed experts per token (topk_indices.shape[1]).
    num_local_experts: Experts resident on each EP shard, or None if unset.
    ep_axis: Normalized expert-parallelism mesh axis names.
    tp_axis: Normalized tensor-parallelism mesh axis names.
    ep_axis_sizes: Shard counts corresponding to ep_axis.
    tp_axis_sizes: Shard counts corresponding to tp_axis.
  """

  x: tensor_spec.ActivationSpec
  topk: int
  num_local_experts: int | None
  ep_axis: tuple[str, ...]
  tp_axis: tuple[str, ...]
  ep_axis_sizes: tuple[int, ...]
  tp_axis_sizes: tuple[int, ...]

  def __post_init__(self) -> None:
    if self.x.row_size < 0:
      raise ValueError(f"x.row_size ({self.x.row_size}) must be non-negative.")
    if self.topk <= 0:
      raise ValueError(f"topk ({self.topk}) must be positive.")
    if self.num_local_experts is not None and self.num_local_experts <= 0:
      raise ValueError(
          f"num_local_experts ({self.num_local_experts}) must be positive."
      )
    if len(self.ep_axis_sizes) != len(self.ep_axis):
      raise ValueError(
          f"ep_axis_sizes ({self.ep_axis_sizes}) must match ep_axis"
          f" ({self.ep_axis})."
      )
    if len(self.tp_axis_sizes) != len(self.tp_axis):
      raise ValueError(
          f"tp_axis_sizes ({self.tp_axis_sizes}) must match tp_axis"
          f" ({self.tp_axis})."
      )
    if any(size <= 0 for size in self.ep_axis_sizes):
      raise ValueError(
          f"ep_axis_sizes ({self.ep_axis_sizes}) must be positive."
      )
    if any(size <= 0 for size in self.tp_axis_sizes):
      raise ValueError(
          f"tp_axis_sizes ({self.tp_axis_sizes}) must be positive."
      )
    if set(self.ep_axis) & set(self.tp_axis):
      raise ValueError(
          f"ep_axis ({self.ep_axis}) and tp_axis ({self.tp_axis}) must be"
          " disjoint."
      )

  @classmethod
  def create(
      cls,
      *,
      x: arg.ActivationWrapper[jax.Array],
      topk_indices: jax.Array,
      topk_weights: jax.Array | None = None,
      ep_axis: tensor_spec.AxisSpec,
      tp_axis: tensor_spec.AxisSpec = None,
      num_local_experts: int | None = None,
  ) -> Self:
    """Validates traced inputs inside shard_map and builds the spec."""
    if x.scale is not None:
      raise NotImplementedError(
          "Separate x_compact.scale is not supported; pass scales inline in"
          " x_compact.data."
      )
    if x.phased_sync is not None:
      raise ValueError(
          "Input collective does not accept phased activations"
          " (x.phased_sync must be None)."
      )
    if topk_indices.ndim != 2:
      raise ValueError(
          f"Expected 2D topk_indices, got shape {topk_indices.shape}."
      )
    if not jnp.issubdtype(topk_indices.dtype, jnp.integer):
      raise ValueError(
          f"topk_indices must have an integer dtype, got {topk_indices.dtype}."
      )
    if topk_indices.shape[0] != x.spec.row_size:
      raise ValueError(
          f"topk_indices row count ({topk_indices.shape[0]}) must match"
          f" x.spec.row_size ({x.spec.row_size})."
      )
    if topk_weights is not None and topk_weights.shape != topk_indices.shape:
      raise ValueError(
          f"topk_weights shape ({topk_weights.shape}) must match"
          f" topk_indices shape ({topk_indices.shape})."
      )

    norm_ep = tensor_spec.normalize_axis(ep_axis)
    norm_tp = tensor_spec.normalize_axis(tp_axis)
    ep_axis_sizes = tuple(map(jax.lax.axis_size, norm_ep))
    tp_axis_sizes = tuple(map(jax.lax.axis_size, norm_tp))
    return cls(
        x=x.spec,
        topk=topk_indices.shape[1],
        num_local_experts=num_local_experts,
        ep_axis=norm_ep,
        tp_axis=norm_tp,
        ep_axis_sizes=ep_axis_sizes,
        tp_axis_sizes=tp_axis_sizes,
    )

  @property
  def batch_size(self) -> int:
    """Local per-shard token count."""
    return self.x.row_size

  @property
  def ep_size(self) -> int:
    """Number of shards along ep_axis."""
    return math.prod(self.ep_axis_sizes)

  @property
  def tp_size(self) -> int:
    """Number of shards along tp_axis."""
    return math.prod(self.tp_axis_sizes)

  @property
  def reduction_axis(self) -> tuple[str, ...]:
    """Combined mesh axes over which activations and routing are gathered."""
    return (*self.ep_axis, *self.tp_axis)

  @property
  def reduction_axis_sizes(self) -> tuple[int, ...]:
    """Shard counts corresponding to reduction_axis."""
    return (*self.ep_axis_sizes, *self.tp_axis_sizes)

  @property
  def num_reduction_shards(self) -> int:
    """Total shards participating in the input collective."""
    return self.ep_size * self.tp_size

  @property
  def out_spec(self) -> tensor_spec.ActivationSpec:
    """Output activation spec after gathering across reduction_axis."""
    return dataclasses.replace(
        self.x, row_size=self.x.row_size * self.num_reduction_shards
    )
