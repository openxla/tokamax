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

from jax import sharding
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.layer import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib


class OutputCollective(enum.StrEnum):
  """Cross-device collective applied to unpacked MoE outputs."""

  NONE = enum.auto()
  ALL_GATHER = enum.auto()
  REDUCE_SCATTER = enum.auto()
  ALL_REDUCE = enum.auto()


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingMoEConfig:
  """Compile-time static configuration of the routing MoE layer."""

  spec: moe_spec_lib.RoutingMoESpec
  plan: plan_lib.ResolvedMoEPlan

  def __post_init__(self) -> None:
    if self.plan.remote_scatter:
      if not self.spec.ep_axis:
        raise ValueError("remote_scatter requires ep_axis.")
      if self.spec.tp_size > 1:
        raise NotImplementedError(
            "remote_scatter with hybrid parallelism is not yet supported."
        )
      if not self.spec.reduce_output:
        raise ValueError(
            "remote_scatter cannot be True when reduce_output is False."
        )
      if self.spec.num_tokens % self.spec.ep_size != 0:
        raise ValueError(
            f"num_tokens ({self.spec.num_tokens}) must divide evenly across"
            f" ep_size ({self.spec.ep_size}) for remote_scatter."
        )

  @property
  def gmm_in_format(self) -> out_format.ResolvedActivationFormat:
    """The ResolvedActivationFormat produced by input_pack for routing_gmm."""
    return self.plan.gather_format

  @property
  def gmm_out_format(self) -> out_format.ResolvedActivationFormat:
    """The ResolvedActivationFormat produced by routing_gmm."""
    return self.plan.scatter_format

  @property
  def allow_gmm_weight_prefetch(self) -> bool:
    """Whether SP activation all-gather is large enough to overlap weight DMA."""
    # Minimum per-shard tokens for SP activation all-gather to expose enough ICI
    # wait on TC to overlap initial weight prefetching.
    min_local_tokens = 256
    return (
        self.spec.num_gather_shards > 1
        and self.spec.local_num_tokens >= min_local_tokens
    )

  @property
  def output_collective(self) -> OutputCollective:
    """The cross-device collective applied to unpacked MoE outputs."""
    reduction_axis = self.spec.reduction_axis
    unreduced = set(reduction_axis)
    if self.plan.remote_scatter:
      output_spec = sharding.PartitionSpec(reduction_axis)
    else:
      output_spec = sharding.PartitionSpec(None, unreduced=unreduced)

    if self.spec.reduce_output:
      expected_out_spec = self.spec.act_pspec
    else:
      expected_out_spec = sharding.PartitionSpec(None, unreduced=unreduced)

    if output_spec == expected_out_spec:
      return OutputCollective.NONE
    if not output_spec.unreduced:
      return OutputCollective.ALL_GATHER
    if expected_out_spec == sharding.PartitionSpec(reduction_axis):
      return OutputCollective.REDUCE_SCATTER
    return OutputCollective.ALL_REDUCE
