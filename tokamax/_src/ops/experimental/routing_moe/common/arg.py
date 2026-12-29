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
"""PyTree wrappers pairing kernel tensor data with static specifications."""

import dataclasses
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhasedActivationSync[T]:
  """TC-resident phased receive semaphores for async activation all-to-all.

  Attributes:
    recv_sems: Per-phase DMA receive semaphores [num_phases] on tc_mesh.
    remote_sems: Per-phase bitpacked count semaphores [num_phases] on tc_mesh.
    spec: Static phase layout and semaphore bitpacking metadata.
  """

  recv_sems: T  # [P] DMA
  remote_sems: T  # [P]
  spec: spec_lib.PhasedSyncSpec = dataclasses.field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ActivationWrapper[T]:
  """Activation data in compact layout together with its spec."""

  data: T
  scale: T | None
  spec: spec_lib.ActivationSpec = dataclasses.field(metadata=dict(static=True))
  phased_sync: PhasedActivationSync[T] | None = None

  def __post_init__(self) -> None:
    # Skip validation for non jax.Array.
    if not isinstance(self.data, jax.Array):
      return
    if self.data.shape != self.spec.physical_compact_shape:
      raise ValueError(
          "Activation data must have shape"
          f" {self.spec.physical_compact_shape}. Got {self.data.shape}."
      )
    if self.data.dtype != self.spec.dtype:
      raise ValueError(
          f"Activation data must have dtype {self.spec.dtype}. Got"
          f" {self.data.dtype}."
      )
    if self.scale is not None and self.spec.quant is None:
      raise ValueError(
          "Activation scale requires spec.quant to be set. Got"
          f" scale={self.scale is not None}, quant={self.spec.quant}."
      )


def carrier_packing_factor(
    storage_dtype: jnp.dtype,
    logical_weight_dtype: jnp.dtype,
) -> int:
  """Returns logical elements per carrier element (storage >= logical bits)."""
  if storage_dtype == logical_weight_dtype:
    return 1
  s_bits, l_bits = map(
      jax.dtypes.itemsize_bits, (storage_dtype, logical_weight_dtype)
  )
  is_power_of_2 = (
      l_bits > 0 and l_bits.bit_count() == 1 and s_bits.bit_count() == 1
  )
  is_valid_ratio = l_bits <= s_bits <= 32 and s_bits % l_bits == 0
  if not (is_power_of_2 and is_valid_ratio):
    raise ValueError(
        f"Carrier bitcast {storage_dtype} -> {logical_weight_dtype} is not"
        " validated; expected power-of-2 bitwidths with"
        f" logical_bits ({l_bits}) <= storage_bits ({s_bits}) <= 32 and"
        " storage_bits divisible by logical_bits."
    )
  return s_bits // l_bits


def _resolve_weight_quant_spec(
    scale: jax.Array | None,
    *,
    in_size: int,
    quant: spec_lib.WeightQuantSpec | None,
    decontiguize: bool,
) -> spec_lib.WeightQuantSpec | None:
  """Validates `decontiguize` and infers `WeightQuantSpec` from `scale`."""
  if decontiguize:
    if quant is not None:
      raise ValueError(
          "decontiguize cannot be set when quant is provided; set it on"
          " BlockScaledQuantSpec instead."
      )
    if scale is None or scale.ndim != 3:
      raise ValueError("decontiguize requires 3D block-scaled scales.")
  if quant is not None or scale is None:
    return quant
  match scale.ndim:
    case 3:
      return spec_lib.BlockScaledQuantSpec(
          scale_rows=scale.shape[1], decontiguize=decontiguize
      )
    case 4:
      _, num_words, packing, _ = scale.shape
      num_blocks = num_words * packing
      block_size = 0 if num_blocks == 0 else in_size // num_blocks
      return spec_lib.SubchannelQuantSpec(
          block_size=block_size,
          is_replicated_scale=False,
          scale_dtype=scale.dtype,
      )
    case _:
      raise ValueError(
          "Weight scale must be 3D (block-scaled) or 4D (subchannel) when"
          f" quant is not specified. Got shape {scale.shape}."
      )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SingleWeightWrapper[T]:
  """Expert weight, scale, and bias together with their spec."""

  weight: T
  scale: T | None
  bias: T | None
  spec: spec_lib.WeightSpec = dataclasses.field(metadata=dict(static=True))
  global_scale: T | None = None

  def __post_init__(self) -> None:
    if not isinstance(self.weight, jax.Array):
      return
    packing = carrier_packing_factor(self.weight.dtype, self.spec.dtype)
    if self.spec.in_size % packing != 0:
      raise ValueError(
          f"Spec in_size ({self.spec.in_size}) must be divisible by packing"
          f" factor {packing} ({self.weight.dtype} -> {self.spec.dtype})."
      )
    expected_shape = (
        self.spec.group_size,
        self.spec.in_size // packing,
        self.spec.out_size,
    )
    if self.weight.shape != expected_shape:
      raise ValueError(
          f"Weight must have shape {expected_shape}. Got {self.weight.shape}."
      )
    if (self.scale is None) != (self.spec.quant is None):
      raise ValueError(
          "Weight scale must be present iff spec.quant is set. Got"
          f" scale={self.scale is not None}, quant={self.spec.quant}."
      )
    if self.scale is not None:
      self._validate_scale()
    if (self.global_scale is not None) != self.spec.has_global_scale:
      raise ValueError(
          "Weight global scale must be present iff spec.has_global_scale is"
          f" set. Got global_scale={self.global_scale is not None},"
          f" has_global_scale={self.spec.has_global_scale}."
      )
    if self.global_scale is not None:
      self._validate_global_scale()
    if (self.bias is not None) != self.spec.has_bias:
      raise ValueError(
          "Weight bias must be present iff spec.has_bias is set. Got"
          f" bias={self.bias is not None}, has_bias={self.spec.has_bias}."
      )
    if self.bias is not None:
      assert isinstance(self.bias, jax.Array)
      if self.bias.shape != self.spec.bias_shape:
        raise ValueError(
            f"Weight bias must have shape {self.spec.bias_shape}. Got"
            f" {self.bias.shape}."
        )

  def _validate_scale(self) -> None:
    """Validates the scale's shape and dtype against the spec."""
    assert isinstance(self.scale, jax.Array)
    if self.scale.shape != self.spec.scale_shape:
      raise ValueError(
          f"Weight scale must have shape {self.spec.scale_shape}. Got"
          f" {self.scale.shape}."
      )
    if self.scale.dtype != self.spec.scale_dtype:
      raise ValueError(
          f"Weight scale must have dtype {self.spec.scale_dtype}. Got"
          f" {self.scale.dtype}."
      )

  def _validate_global_scale(self) -> None:
    """Validates the global scale's shape and dtype against the spec."""
    assert isinstance(self.global_scale, jax.Array)
    if self.global_scale.shape != self.spec.global_scale_shape:
      raise ValueError(
          "Weight global scale must have shape"
          f" {self.spec.global_scale_shape}. Got {self.global_scale.shape}."
      )
    if self.global_scale.dtype != self.spec.global_scale_dtype:
      raise ValueError(
          "Weight global scale must have dtype"
          f" {self.spec.global_scale_dtype}. Got {self.global_scale.dtype}."
      )

  @classmethod
  def create(
      cls,
      weight: jax.Array,  # [group, in // weight_packing, out]
      # [group, num_blocks // packing, packing, out] in f32/float8_e4m3fn or
      # [group, scale_rows, out] in float8_e8m0fnu.
      scale: jax.Array | None = None,
      bias: jax.Array | None = None,  # [group, 1, out]
      *,
      global_scale: jax.Array | None = None,  # [group, 1, out]
      quant: spec_lib.WeightQuantSpec | None = None,
      decontiguize: bool = False,
      fused_gate_up: bool = False,
      logical_weight_dtype: jax.typing.DTypeLike | None = None,
  ) -> Self:
    """Builds a weight wrapper whose spec is derived from the given arrays.

    When `logical_weight_dtype` differs from `weight.dtype`, the kernel
    bitcasts the HBM weight ref to `logical_weight_dtype` without copying it.
    """
    group_size, storage_in_size, out_size = weight.shape
    resolved_dtype = (
        weight.dtype
        if logical_weight_dtype is None
        else jnp.dtype(logical_weight_dtype)
    )
    weight_packing = carrier_packing_factor(weight.dtype, resolved_dtype)
    in_size = storage_in_size * weight_packing
    quant = _resolve_weight_quant_spec(
        scale,
        in_size=in_size,
        quant=quant,
        decontiguize=decontiguize,
    )
    weight_spec = spec_lib.WeightSpec(
        group_size=group_size,
        in_size=in_size,
        out_size=out_size,
        dtype=resolved_dtype,
        quant=quant,
        has_bias=bias is not None,
        has_global_scale=global_scale is not None,
        fused_gate_up=fused_gate_up,
    )
    return cls(
        weight=weight,
        scale=scale,
        bias=bias,
        spec=weight_spec,
        global_scale=global_scale,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RoutingWrapper[T]:
  """Row indices together with the spec of the map they define."""

  indices: T
  spec: spec_lib.RoutingSpec = dataclasses.field(metadata=dict(static=True))

  def __post_init__(self) -> None:
    if not isinstance(self.indices, jax.Array):
      return
    if self.indices.ndim != 1 or self.indices.shape[0] != self.spec.num_indices:
      raise ValueError(
          f"Routing indices must be 1D of length {self.spec.num_indices}. Got"
          f" shape {self.indices.shape}."
      )
    if self.indices.dtype != jnp.int32:
      raise ValueError(
          f"Routing indices must be int32. Got {self.indices.dtype}."
      )

  @classmethod
  def create(
      cls,
      indices: jax.Array,  # [num_indices]
      *,
      remote_axis: spec_lib.AxisSpec = None,
  ) -> Self:
    """Builds a routing wrapper whose spec is derived from indices.

    Args:
      indices: 1D int32 routing index array.
      remote_axis: Mesh axis name(s) for remote collective DMA, or `None` / `()`
        for device-local routing.

    Returns:
      A `RoutingWrapper` pairing `indices` with its derived `RoutingSpec`.
    """
    routing_spec = spec_lib.RoutingSpec(
        num_indices=indices.shape[0],
        remote_axis=spec_lib.normalize_axis(remote_axis) or None,
    )
    return cls(indices=indices, spec=routing_spec)
