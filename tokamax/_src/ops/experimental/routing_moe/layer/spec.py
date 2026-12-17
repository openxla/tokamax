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
"""Validated problem specification of the routing MoE layer."""

import dataclasses
import math
from typing import Self

from jax import sharding
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


def w1_scale_pspec(
    scale_shape: tuple[int, ...] | None,
    *,
    ep_axis: tensor_spec.AxisSpec,
    tp_axis: tensor_spec.AxisSpec,
) -> sharding.PartitionSpec:
  """Returns the `w1` scale `PartitionSpec` for 3D or 4D scales."""
  ep = tensor_spec.normalize_axis(ep_axis)
  tp = tensor_spec.normalize_axis(tp_axis)
  if scale_shape is not None and len(scale_shape) not in (3, 4):
    raise ValueError(
        f"Expected w1_scale to have rank 3 or 4, got {scale_shape}."
    )
  if scale_shape is not None and len(scale_shape) == 3:
    return sharding.PartitionSpec(ep, None, tp)
  return sharding.PartitionSpec(ep, None, None, tp)


def w2_scale_pspec(
    scale_shape: tuple[int, ...] | None,
    *,
    ep_axis: tensor_spec.AxisSpec,
    tp_axis: tensor_spec.AxisSpec,
) -> sharding.PartitionSpec:
  """Returns the `w2` scale `PartitionSpec` for 3D or 4D scales."""
  ep = tensor_spec.normalize_axis(ep_axis)
  tp = tensor_spec.normalize_axis(tp_axis)
  if scale_shape is not None and len(scale_shape) not in (3, 4):
    raise ValueError(
        f"Expected w2_scale to have rank 3 or 4, got {scale_shape}."
    )
  if scale_shape is not None and len(scale_shape) == 3:
    return sharding.PartitionSpec(ep, tp, None)
  # Per-channel 4D scales have a single block shared across TP shards.
  block_axis = tp if scale_shape is not None and scale_shape[1] > 1 else None
  return sharding.PartitionSpec(ep, block_axis, None, None)


def _validate_axes(
    mesh: sharding.AbstractMesh,
    ep_axis: tuple[str, ...],
    tp_axis: tuple[str, ...],
) -> None:
  """Validates EP and TP mesh axes against `mesh`."""
  if not isinstance(ep_axis, tuple):
    raise TypeError(f"ep_axis must be tuple[str, ...], got {ep_axis!r}.")
  if not isinstance(tp_axis, tuple):
    raise TypeError(f"tp_axis must be tuple[str, ...], got {tp_axis!r}.")
  tensor_spec.normalize_axis(ep_axis)
  tensor_spec.normalize_axis(tp_axis)

  for ax in ep_axis:
    if ax not in mesh.shape:
      raise ValueError(f"ep_axis {ax!r} is not present in {mesh.shape=}.")
  for ax in tp_axis:
    if ax not in mesh.shape:
      raise ValueError(f"tp_axis {ax!r} is not present in {mesh.shape=}.")

  overlap = set(ep_axis) & set(tp_axis)
  if overlap:
    raise ValueError(
        f"ep_axis {ep_axis!r} and tp_axis {tp_axis!r} overlap on axes"
        f" {sorted(overlap)}."
    )


def _validate_tensors(
    x: tensor_spec.ActivationSpec,
    topk: int,
    w1: tensor_spec.WeightSpec,
    w2: tensor_spec.WeightSpec,
) -> None:
  """Validates global activation, routing, and weight shapes."""
  if x.quant is not None:
    raise ValueError(
        f"Layer input activation x must be unquantized. Got {x.quant}."
    )
  if x.row_size < 0:
    raise ValueError(f"x row_size must be non-negative. Got {x.row_size}.")
  if x.col_size <= 0:
    raise ValueError(f"x col_size must be positive. Got {x.col_size}.")
  if topk <= 0:
    raise ValueError(f"topk must be positive. Got {topk}.")
  if not w1.fused_gate_up:
    raise ValueError("w1 must have fused_gate_up=True.")
  if w2.fused_gate_up:
    raise ValueError("w2 cannot have fused_gate_up=True.")
  if x.col_size != w1.in_size:
    raise ValueError(
        f"x col_size ({x.col_size}) must match w1 in_size ({w1.in_size})."
    )
  if w1.in_size != w2.out_size:
    raise ValueError(
        f"w1 in_size ({w1.in_size}) must match w2 out_size ({w2.out_size})."
    )
  if w1.out_size != 2 * w2.in_size:
    raise ValueError(
        f"w1 out_size ({w1.out_size}) must be 2 * w2 in_size ({w2.in_size})."
    )
  if w1.group_size != w2.group_size:
    raise ValueError(
        f"w1 group_size ({w1.group_size}) must match w2 group_size"
        f" ({w2.group_size})."
    )


def _validate_sharding_divisibility(
    x: tensor_spec.ActivationSpec,
    w1: tensor_spec.WeightSpec,
    w2: tensor_spec.WeightSpec,
    *,
    ep_size: int,
    tp_size: int,
    num_gather_shards: int,
) -> None:
  """Validates that sharded tensor dimensions divide evenly across shards."""
  if w1.group_size % ep_size != 0:
    raise ValueError(
        f"num_experts ({w1.group_size}) must divide evenly across ep_size"
        f" ({ep_size})."
    )
  if w2.in_size % tp_size != 0:
    raise ValueError(
        f"intermediate_size ({w2.in_size}) must divide evenly across tp_size"
        f" ({tp_size})."
    )
  if x.row_size % num_gather_shards != 0:
    raise ValueError(
        f"num_tokens ({x.row_size}) must divide evenly across"
        f" num_gather_shards ({num_gather_shards})."
    )
  match w2.quant:
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      # Each TP shard needs whole [packing, out] scale rows. A single block
      # (per-channel scale) is replicated instead.
      num_blocks = w2.in_size // block_size
      num_rows = num_blocks // w2.scale_packing
      if num_blocks > 1 and num_rows % tp_size != 0:
        raise ValueError(
            f"w2 scale num_blocks ({num_blocks}) in rows of"
            f" {w2.scale_packing} ({num_rows}) must divide evenly across"
            f" tp_size ({tp_size})."
        )
    case tensor_spec.BlockScaledQuantSpec(scale_rows=scale_rows):
      if scale_rows % tp_size != 0:
        raise ValueError(
            f"w2 block scale_rows ({scale_rows}) must divide evenly across"
            f" tp_size ({tp_size})."
        )
    case None:
      pass


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingMoESpec:
  """Validated global tensor specs and sharding semantics of routing MoE."""

  x: tensor_spec.ActivationSpec
  topk: int
  w1: tensor_spec.WeightSpec
  w2: tensor_spec.WeightSpec
  activation: str
  mesh: sharding.AbstractMesh
  ep_axis: tuple[str, ...]
  tp_axis: tuple[str, ...]
  use_sp: bool
  reduce_output: bool
  # Optional named 32-way Hadamard rotations for block-scaled `w1` and `w2`.
  w1_rotation: str | None
  w2_rotation: str | None

  def __post_init__(self) -> None:
    _validate_axes(self.mesh, self.ep_axis, self.tp_axis)
    _validate_tensors(self.x, self.topk, self.w1, self.w2)
    _validate_sharding_divisibility(
        self.x,
        self.w1,
        self.w2,
        ep_size=self.ep_size,
        tp_size=self.tp_size,
        num_gather_shards=self.num_gather_shards,
    )
    for name, rot, w, local_k in (
        ("w1_rotation", self.w1_rotation, self.w1, self.w1.in_size),
        (
            "w2_rotation",
            self.w2_rotation,
            self.w2,
            self.w2.in_size // self.tp_size,
        ),
    ):
      if rot is not None:
        if not isinstance(w.quant, tensor_spec.BlockScaledQuantSpec):
          raise ValueError(
              f"{name} requires BlockScaledQuantSpec weights. Got {w.quant}."
          )
        block_scaled.check_rotation(rot, local_k)

  @classmethod
  def create(
      cls,
      *,
      x: tensor_spec.ActivationSpec,
      topk: int,
      w1: tensor_spec.WeightSpec,
      w2: tensor_spec.WeightSpec,
      activation: str,
      mesh: sharding.Mesh | sharding.AbstractMesh,
      ep_axis: tensor_spec.AxisSpec,
      tp_axis: tensor_spec.AxisSpec,
      use_sp: bool,
      reduce_output: bool,
      w1_rotation: str | None = None,
      w2_rotation: str | None = None,
  ) -> Self:
    """Normalizes mesh and axis specs into a validated `RoutingMoESpec`."""
    return cls(
        x=x,
        topk=topk,
        w1=w1,
        w2=w2,
        activation=activation,
        mesh=mesh.abstract_mesh,
        ep_axis=tensor_spec.normalize_axis(ep_axis),
        tp_axis=tensor_spec.normalize_axis(tp_axis),
        use_sp=use_sp,
        reduce_output=reduce_output,
        w1_rotation=w1_rotation,
        w2_rotation=w2_rotation,
    )

  @property
  def ep_size(self) -> int:
    """Number of shards across expert parallelism axes."""
    return math.prod(self.mesh.shape[ax] for ax in self.ep_axis)

  @property
  def tp_size(self) -> int:
    """Number of shards across tensor parallelism axes."""
    return math.prod(self.mesh.shape[ax] for ax in self.tp_axis)

  @property
  def reduction_axis(self) -> tuple[str, ...]:
    """The mesh axes over which partial MoE outputs are combined."""
    return (*self.ep_axis, *self.tp_axis)

  @property
  def num_reduction_shards(self) -> int:
    """Total number of shards participating in MoE output reduction."""
    return self.ep_size * self.tp_size

  @property
  def num_gather_shards(self) -> int:
    """Number of shards participating in activation all-gather."""
    return self.num_reduction_shards if self.use_sp else 1

  @property
  def local_num_tokens(self) -> int:
    """Per-shard token count on layer entry."""
    return self.x.row_size // self.num_gather_shards

  @property
  def num_tokens(self) -> int:
    """Global token count."""
    return self.x.row_size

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
    scale_shape = self.w1.scale_shape if self.w1.has_scale else None
    return w1_scale_pspec(
        scale_shape, ep_axis=self.ep_axis, tp_axis=self.tp_axis
    )

  @property
  def w2_scale_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w2_scale`."""
    scale_shape = self.w2.scale_shape if self.w2.has_scale else None
    return w2_scale_pspec(
        scale_shape, ep_axis=self.ep_axis, tp_axis=self.tp_axis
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
  def w1_global_scale_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w1_global_scale`."""
    return self.w1_bias_pspec

  @property
  def w2_global_scale_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `w2_global_scale`."""
    return self.w2_bias_pspec

  @property
  def ep_shard_idx_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of `ep_shard_idx`."""
    return sharding.PartitionSpec(self.ep_axis)

  @property
  def out_pspec(self) -> sharding.PartitionSpec:
    """The PartitionSpec of the layer output."""
    if self.reduce_output:
      return self.act_pspec
    # Ideally, we want to use P(unreduced={axis}) but that is only supported in
    # explicit mesh mode. Instead, we create an axis where output is unreduced.
    # TODO: Make gmm work in explicit mesh mode.
    return sharding.PartitionSpec(self.reduction_axis)
