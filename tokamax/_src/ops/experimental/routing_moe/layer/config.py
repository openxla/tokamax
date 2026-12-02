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

"""Resolved static configuration of the routing MoE layer."""

import dataclasses
import enum
from typing import Self

from jax import sharding
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.layer import plan as plan_lib


type AxisSpec = str | tuple[str, ...] | None


def w1_scale_pspec(
    scale_shape: tuple[int, ...] | None,
    *,
    ep_axis: AxisSpec,
    tp_axis: AxisSpec,
) -> sharding.PartitionSpec:
  """Returns the `w1` scale `PartitionSpec` for 3D or 4D scales."""
  if scale_shape is not None and len(scale_shape) not in (3, 4):
    raise ValueError(
        f"Expected w1_scale to have rank 3 or 4, got {scale_shape}."
    )
  if scale_shape is not None and len(scale_shape) == 3:
    return sharding.PartitionSpec(ep_axis, None, tp_axis)
  return sharding.PartitionSpec(ep_axis, None, None, tp_axis)


def w2_scale_pspec(
    scale_shape: tuple[int, ...] | None,
    *,
    ep_axis: AxisSpec,
    tp_axis: AxisSpec,
) -> sharding.PartitionSpec:
  """Returns the `w2` scale `PartitionSpec` for 3D or 4D scales."""
  if scale_shape is not None and len(scale_shape) not in (3, 4):
    raise ValueError(
        f"Expected w2_scale to have rank 3 or 4, got {scale_shape}."
    )
  if scale_shape is not None and len(scale_shape) == 3:
    return sharding.PartitionSpec(ep_axis, tp_axis, None)
  # Per-channel 4D scales have a single block shared across TP shards.
  block_axis = (
      tp_axis if scale_shape is not None and scale_shape[1] > 1 else None
  )
  return sharding.PartitionSpec(ep_axis, block_axis, None, None)


class OutputCollective(enum.StrEnum):
  """Cross-device collective applied to unpacked MoE outputs."""

  NONE = enum.auto()
  ALL_GATHER = enum.auto()
  REDUCE_SCATTER = enum.auto()
  ALL_REDUCE = enum.auto()


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class RoutingMoEConfig:
  """Compile-time static configuration of the routing MoE layer."""

  tp_axis: str | None
  ep_axis: str | None
  use_sp: bool
  reduce_output: bool
  activation: str
  plan: plan_lib.ResolvedMoEPlan
  w1_scale_shape: tuple[int, ...] | None
  w2_scale_shape: tuple[int, ...] | None

  def __post_init__(self) -> None:
    if self.plan.remote_scatter:
      if self.ep_axis is None:
        raise ValueError("remote_scatter requires ep_axis.")
      if self.tp_axis is not None:
        raise NotImplementedError(
            "remote_scatter with hybrid parallelism is not yet supported."
        )
      if not self.reduce_output:
        raise ValueError(
            "remote_scatter cannot be True when reduce_output is False."
        )
    _ = self.w1_scale_pspec
    _ = self.w2_scale_pspec

  @classmethod
  def create(
      cls,
      *,
      tp_axis: str | None,
      ep_axis: str | None,
      use_sp: bool,
      reduce_output: bool,
      activation: str,
      plan: plan_lib.ResolvedMoEPlan,
      mesh: sharding.Mesh | sharding.AbstractMesh,
      w1_scale_shape: tuple[int, ...] | None = None,
      w2_scale_shape: tuple[int, ...] | None = None,
  ) -> Self:
    """Assembles the config and validates the plan against layer parameters."""

    if tp_axis is not None and tp_axis not in mesh.shape:
      raise ValueError(
          f"{tp_axis=} is provided but it is not present at {mesh.shape=}"
      )
    if ep_axis is not None and ep_axis not in mesh.shape:
      raise ValueError(
          f"{ep_axis=} is provided but it is not present at {mesh.shape=}"
      )

    if ep_axis is not None and tp_axis is not None:
      # Supporting (TP, EP) is possible but number of potential use cases is too
      # small to justify complexities on supporting both (EP, TP) and (TP, EP).
      ep_axis_idx = mesh.axis_names.index(ep_axis)
      tp_axis_idx = mesh.axis_names.index(tp_axis)

      if ep_axis_idx > tp_axis_idx:
        raise NotImplementedError(
            "Only supports hybrid parallelism where ep_axis comes before"
            f" tp_axis. Currently {ep_axis_idx=} and {tp_axis_idx=}"
        )

    return cls(
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=use_sp,
        reduce_output=reduce_output,
        activation=activation,
        plan=plan,
        w1_scale_shape=w1_scale_shape,
        w2_scale_shape=w2_scale_shape,
    )

  @property
  def reduction_axis(self) -> tuple[str, ...]:
    """The mesh axes over which partial MoE outputs are combined."""
    return tuple(ax for ax in (self.ep_axis, self.tp_axis) if ax is not None)

  @property
  def act_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of the input activations and top-k routing tensors."""
    if self.use_sp:
      return sharding.PartitionSpec(self.reduction_axis)
    return sharding.PartitionSpec(None)

  @property
  def w1_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w1`."""
    return sharding.PartitionSpec(self.ep_axis, None, self.tp_axis)

  @property
  def w2_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w2`."""
    return sharding.PartitionSpec(self.ep_axis, self.tp_axis, None)

  @property
  def w1_scale_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w1_scale`."""
    return w1_scale_pspec(
        self.w1_scale_shape, ep_axis=self.ep_axis, tp_axis=self.tp_axis
    )

  @property
  def w2_scale_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w2_scale`."""
    return w2_scale_pspec(
        self.w2_scale_shape, ep_axis=self.ep_axis, tp_axis=self.tp_axis
    )

  @property
  def w1_bias_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w1_bias`."""
    return sharding.PartitionSpec(self.ep_axis, None, self.tp_axis)

  @property
  def w2_bias_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w2_bias`."""
    return sharding.PartitionSpec(self.ep_axis, None, None)

  @property
  def ep_shard_idx_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `ep_shard_idx`."""
    return sharding.PartitionSpec(self.ep_axis)

  @property
  def gmm_in_format(self) -> out_format.ResolvedActivationFormat:
    """The ResolvedActivationFormat produced by input_pack for routing_gmm."""
    # TODO: Add support for gather quantization.
    return self.plan.gather_format

  @property
  def gmm_out_format(self) -> out_format.ResolvedActivationFormat:
    """The ResolvedActivationFormat produced by routing_gmm."""
    return self.plan.scatter_format

  @property
  def out_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of the layer output."""
    if self.reduce_output:
      return self.act_pspec
    # Ideally, we want to use P(unreduced={axis}) but that is only supported in
    # explicit mesh mode. Instead, we create an axis where output is unreduced.
    # TODO: Make gmm work in explicit mesh mode.
    return sharding.PartitionSpec(self.reduction_axis)

  @property
  def output_collective(self) -> OutputCollective:
    """The cross-device collective applied to unpacked MoE outputs."""
    unreduced = set(self.reduction_axis)
    if self.plan.remote_scatter:
      output_spec = sharding.PartitionSpec(self.reduction_axis)
    else:
      output_spec = sharding.PartitionSpec(None, unreduced=unreduced)

    if self.reduce_output:
      expected_out_spec = self.act_pspec
    else:
      expected_out_spec = sharding.PartitionSpec(None, unreduced=unreduced)

    if output_spec == expected_out_spec:
      return OutputCollective.NONE
    if not output_spec.unreduced:
      return OutputCollective.ALL_GATHER
    if expected_out_spec == sharding.PartitionSpec(self.reduction_axis):
      return OutputCollective.REDUCE_SCATTER
    return OutputCollective.ALL_REDUCE
