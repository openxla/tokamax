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
"""Static specifications of materialized kernel inputs and outputs.

A spec describes the concrete shape, dtype, and layout of a tensor and is
defined by the tensor's producer.
"""

import dataclasses
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import layout_util


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class SubchannelQuantSpec:
  """Contiguous blocks of `block_size` elements share a scale."""

  block_size: int
  # Set to True when scale value is replicated along lane dimension.
  is_replicated_scale: bool
  scale_dtype: jnp.dtype

  def __post_init__(self) -> None:
    if self.block_size <= 0:
      raise ValueError(f"block_size must be positive. Got {self.block_size}.")
    supported = (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float8_e4m3fn),
    )
    if self.scale_dtype not in supported:
      raise ValueError(
          f"scale_dtype {self.scale_dtype} is not validated. Validated dtypes:"
          f" {supported}."
      )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class LaneStridedQuantSpec:
  """Elements strided by 128 lanes in `block_col_size` columns share a scale."""

  # Unlike regular subchannel quantization - where a single scale is shared by a
  # continuous region of memory - in lane-strided quantization a single scale is
  # shared by elements with a stride of the hardware lane size. Computing the
  # scale therefore requires no expensive cross-lane reduction and eliminates
  # lane padding.
  #
  # For example, assume the following data with a HW lane size of 2, where ||
  # denotes a HW lane boundary and | denotes an element boundary.
  # || a | b || c | d || e | f || g | h ||
  #
  # Regular subchannel quantization with block size of 4 runs:
  #
  # Step 1: Split along blocks. (no-op: register aliasing)
  # block 0: || a | b || c | d ||
  # block 1: || e | f || g | h ||
  #
  # Step 2: Split along lanes. (no-op: register aliasing)
  # block 0.0: || a | b ||
  # block 0.1: || c | d ||
  # block 1.0: || e | f ||
  # block 1.1: || g | h ||
  #
  # Step 3: Elementwise reduction. (cheap)
  # block 0: || a/c | b/d ||
  # block 1: || e/g | f/h ||
  #
  # Step 4: Cross lane reduction. (expensive)
  # block 0: || a/c/b/d | N/A ||
  # block 1: || e/g/f/h | N/A ||
  #
  # Lane-strided quantization instead runs:
  #
  # Step 1: Split along lanes. (no-op: register aliasing)
  # 0: || a | b ||
  # 1: || c | d ||
  # 2: || e | f ||
  # 3: || g | h ||
  #
  # Step 2: Elementwise reduction. (cheap)
  # || a/c/e/g | b/d/f/h ||
  #
  # Compared to subchannel quantization, this approach has two benefits:
  # 1. There is no expensive cross-lane reduction.
  # 2. Every lane entry stores useful scale data.
  #
  # Note that unlike subchannel quantization, the number of elements sharing a
  # scale (block_col_size // num_lanes) scales with block_col_size.
  block_col_size: int

  def __post_init__(self) -> None:
    lanes = 128
    if self.block_col_size <= 0 or self.block_col_size % lanes != 0:
      raise ValueError(
          f"block_col_size must be a positive multiple of {lanes}. Got"
          f" {self.block_col_size}."
      )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class CompactBlockScaledQuantSpec:
  """Embedded e8m0 block scales for pre-quantized block-scaled activations."""

  decontiguize: bool


type QuantSpec = (
    SubchannelQuantSpec | LaneStridedQuantSpec | CompactBlockScaledQuantSpec
)


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class BlockScaledQuantSpec:
  """Strided block-scaled weights with 3D `[group, scale_rows, out]` scales.

  Unlike contiguous `SubchannelQuantSpec` or single-element
  `LaneStridedQuantSpec`, each `float8_e8m0fnu` scale groups strided
  multi-element segments along `in_size`, and `scale_rows` may include hardware
  alignment padding. When `decontiguize` is True, the weight's contracting axis
  was permuted from contiguous blocks and activations are permuted online to
  match.
  """

  scale_rows: int
  decontiguize: bool

  def __post_init__(self) -> None:
    if self.scale_rows <= 0:
      raise ValueError(f"scale_rows must be positive. Got {self.scale_rows}.")


type WeightQuantSpec = SubchannelQuantSpec | BlockScaledQuantSpec


def _cdiv(a: int, b: int) -> int:
  return (a + b - 1) // b


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class ActivationSpec:
  """Static shape, dtype, and quantization spec of a compact activation."""

  row_size: int
  # Logical column size. Physical compact storage rounds this up to
  # `padded_col_size` before appending `quant_col_size`.
  col_size: int
  dtype: jnp.dtype
  quant: QuantSpec | None

  def __post_init__(self) -> None:
    match self.quant:
      case None:
        return
      case SubchannelQuantSpec(scale_dtype=scale_dtype):
        if scale_dtype != jnp.float32:
          raise ValueError(
              f"Activation scale_dtype must be float32. Got {scale_dtype}."
          )
      case LaneStridedQuantSpec(block_col_size=block_col_size):
        if self.col_size % block_col_size != 0:
          raise ValueError(
              f"quant block_col_size ({block_col_size}) must divide col_size"
              f" ({self.col_size})."
          )
        chunk_cols = layout_util.get_packing(self.dtype) * 128
        if block_col_size != self.col_size and block_col_size % chunk_cols != 0:
          raise ValueError(
              f"quant block_col_size ({block_col_size}) must be a multiple of"
              f" compact chunk width ({chunk_cols})."
          )
      case CompactBlockScaledQuantSpec():
        if self.dtype not in block_scaled.FP8_DTYPES:
          raise ValueError(
              "CompactBlockScaledQuantSpec requires dtype in"
              f" {block_scaled.FP8_DTYPES}. Got {self.dtype}."
          )
        chunk_cols = layout_util.get_packing(self.dtype) * 128
        if self.col_size % chunk_cols != 0:
          raise ValueError(
              f"col_size ({self.col_size}) must be a multiple of {chunk_cols}"
              " for CompactBlockScaledQuantSpec."
          )
      case _:
        raise NotImplementedError(f"Not supported QuantSpec {self.quant}.")

  @property
  def quant_col_size(self) -> int:
    """Extra physical column width in dtype elements for embedded scales."""
    lanes = 128
    match self.quant:
      case None:
        return 0
      case SubchannelQuantSpec(block_size=block_size):
        # Each lane in a scale chunk holds one block's f32 scale.
        num_blocks = _cdiv(self.col_size, block_size)
        num_scale_chunks = _cdiv(num_blocks, lanes)
        return num_scale_chunks * lanes * layout_util.get_packing(self.dtype)
      case LaneStridedQuantSpec(block_col_size=block_col_size):
        num_blocks = self.col_size // block_col_size
        return num_blocks * lanes * layout_util.get_packing(self.dtype)
      case CompactBlockScaledQuantSpec():
        return block_scaled.lhs_scale_cols(self.col_size, dtype=self.dtype)
      case _:
        raise NotImplementedError(f"Not supported QuantSpec {self.quant}.")

  @property
  def num_logical_chunks(self) -> int:
    return self.logical_compact_shape[1]

  @property
  def num_scale_chunks(self) -> int:
    return self.num_physical_chunks - self.num_logical_chunks

  @property
  def num_physical_chunks(self) -> int:
    return self.physical_compact_shape[1]

  @property
  def padded_col_size(self) -> int:
    """Logical column width padded up to a whole compact chunk."""
    return layout_util.to_large_shape(self.logical_compact_shape)[1]

  @property
  def logical_compact_shape(self) -> tuple[int, int, int, int]:
    return layout_util.to_compact_shape(
        (self.row_size, self.col_size), self.dtype
    )

  @property
  def physical_compact_shape(self) -> tuple[int, int, int, int]:
    return layout_util.to_compact_shape(
        (self.row_size, self.padded_col_size + self.quant_col_size), self.dtype
    )

  @property
  def large_shape(self) -> tuple[int, int]:
    # Embedded scales only exist in compact layout, so 2D large shape is
    # always logical.
    return (self.row_size, self.col_size)


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class WeightSpec:
  """Static description of a grouped expert weight tensor."""

  group_size: int
  # Logical size after unpacking any carrier bitcast (e.g. int8 -> 2x int4).
  in_size: int
  out_size: int
  # Logical dtype after any carrier bitcast (e.g. float4_e2m1fn -> int4).
  dtype: jnp.dtype
  quant: WeightQuantSpec | None
  has_bias: bool
  # A `[group, 1, out]` float32 scale that multiplies each output channel.
  has_global_scale: bool
  # Columns hold the gate and up weights concatenated, each out_size // 2 wide.
  fused_gate_up: bool

  def __post_init__(self) -> None:
    if self.has_global_scale and not isinstance(
        self.quant, SubchannelQuantSpec
    ):
      raise ValueError(
          f"has_global_scale requires a SubchannelQuantSpec. Got {self.quant}."
      )
    match self.quant:
      case None:
        pass
      case SubchannelQuantSpec(block_size=block_size):
        if self.in_size % block_size != 0:
          raise ValueError(
              f"quant block_size ({block_size}) must divide in_size"
              f" ({self.in_size})."
          )
        num_blocks = self.in_size // block_size
        if num_blocks % self.scale_packing != 0:
          raise ValueError(
              f"Scale num_blocks ({num_blocks}) must be a multiple of the"
              f" scale packing ({self.scale_packing})."
          )
      case BlockScaledQuantSpec():
        if self.dtype not in block_scaled.DTYPES:
          raise ValueError(
              f"BlockScaledQuantSpec requires dtype in {block_scaled.DTYPES}."
              f" Got {self.dtype}."
          )
    if self.fused_gate_up and self.out_size % 2 != 0:
      raise ValueError(
          f"Fused gate/up weight needs an even out_size. Got {self.out_size}."
      )

  @property
  def has_scale(self) -> bool:
    return self.quant is not None

  @property
  def decontiguize(self) -> bool:
    return (
        isinstance(self.quant, BlockScaledQuantSpec) and self.quant.decontiguize
    )

  @property
  def shape(self) -> tuple[int, int, int]:
    return (self.group_size, self.in_size, self.out_size)

  @property
  def scale_dtype(self) -> jnp.dtype:
    assert self.quant is not None
    match self.quant:
      case SubchannelQuantSpec(scale_dtype=scale_dtype):
        return scale_dtype
      case BlockScaledQuantSpec():
        return jnp.dtype(jnp.float8_e8m0fnu)

  @property
  def scale_packing(self) -> int:
    """Number of block scales in one 32-bit word."""
    return layout_util.get_packing(self.scale_dtype)

  @property
  def scale_shape(self) -> tuple[int, int, int] | tuple[int, int, int, int]:
    assert self.quant is not None
    match self.quant:
      case SubchannelQuantSpec(block_size=block_size):
        num_blocks = self.in_size // block_size
        return (
            self.group_size,
            num_blocks // self.scale_packing,
            self.scale_packing,
            self.out_size,
        )
      case BlockScaledQuantSpec(scale_rows=scale_rows):
        return (self.group_size, scale_rows, self.out_size)

  @property
  def global_scale_dtype(self) -> jnp.dtype:
    assert self.has_global_scale
    return jnp.dtype(jnp.float32)

  @property
  def global_scale_shape(self) -> tuple[int, int, int]:
    assert self.has_global_scale
    return (self.group_size, 1, self.out_size)

  @property
  def bias_shape(self) -> tuple[int, int, int]:
    return (self.group_size, 1, self.out_size)


type AxisSpec = str | tuple[str, ...] | None


def normalize_axis(axis: AxisSpec) -> tuple[str, ...]:
  """Normalizes an axis spec to a flat, duplicate-free tuple of axis names."""
  if axis is None:
    return ()
  if isinstance(axis, str):
    return (axis,)
  if isinstance(axis, tuple):
    for ax in axis:
      if not isinstance(ax, str):
        raise TypeError(
            f"Axis tuple elements must be str, got {ax!r} in {axis!r}."
        )
    if len(set(axis)) != len(axis):
      raise ValueError(f"Axis tuple contains duplicate names: {axis!r}.")
    return axis
  raise TypeError(
      f"Axis spec must be str, tuple[str, ...], or None. Got {axis!r}."
  )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class PhasedSyncSpec:
  """Static metadata for phased async activation receive semaphores.

  Attributes:
    num_phases: Number of ordered local-expert send phases.
    experts_per_phase: Local experts grouped into each phase.
    num_senders: Total remote workers signaling each phase (ep_size *
      num_workers).
    remote_sem_shift: Bit offset reserving upper semaphore bits for num_senders.
  """

  # Consider the following example
  # Num devices = 2
  # Num experts = 8 (num local experts = 4)
  # Num rows = 4 (num local rows = 2)
  # Topk = 4
  # Num phases = 2 (num local experts per phase = 2)
  #
  # Assume rows are sharded like below with following topk values.
  # - device 0:
  #   - row 0: [5, 0, 2, 7]
  #   - row 1: [6, 1, 2, 7]
  # - device 1:
  #   - row 2: [3, 0, 2, 1]
  #   - row 3: [2, 6, 3, 7]
  #
  # Step 1: Extract which device & which phase each topk maps to - which can
  # be calculated as follows
  # dev = expert // num_local_experts
  # local_expert = expert % num_local_experts
  # phase = local_expert // num_local_experts_per_phase
  #
  # using (dev, phase) annotation
  # - device 0:
  #   - row 0: [5, 0, 2, 7] -> (1, 0) & (0, 0) & (0, 1) & (1, 1)
  #   - row 1: [6, 1, 2, 7] -> (1, 1) & (0, 0) & (0, 1) & (1, 1)
  # - device 1:
  #   - row 2: [3, 0, 2, 1] -> (0, 1) & (0, 0) & (0, 1) & (0, 0)
  #   - row 3: [2, 6, 3, 7] -> (0, 1) & (1, 1) & (0, 1) & (1, 1)
  #
  # Step 2: Merge values with same destination. Only leave earliest phase value.
  # - device 0:
  #   - row 0: (1, 0) & (0, 0)  # Removed (0, 1) & (1, 1).
  #   - row 1: (1, 1) & (0, 0)  # Removed (0, 1) & (1, 1).
  # - device 1:
  #   - row 2: (0, 0)  # Removed (0, 1), (0, 1) & (0, 0).
  #   - row 3: (0, 1) & (1, 1)  # Removed (0, 1) & (1, 1).
  #
  # Step 3: Start phased DMA
  # - phase 0:
  #   - device 0:
  #     - row 0: (1, 0) & (0, 0)
  #     - row 1: (0, 0)
  #   - device 1:
  #     - row 2: (0, 0)
  # - phase 1:
  #   - device 0:
  #     - row 1: (1, 1)
  #   - device 1:
  #     - row 3: (0, 1) & (1, 1)

  num_phases: int
  experts_per_phase: int
  num_senders: int
  remote_sem_shift: int

  def __post_init__(self) -> None:
    if self.num_phases <= 0:
      raise ValueError(f"num_phases ({self.num_phases}) must be positive.")
    if self.experts_per_phase <= 0:
      raise ValueError(
          f"experts_per_phase ({self.experts_per_phase}) must be positive."
      )
    if self.num_senders <= 0:
      raise ValueError(f"num_senders ({self.num_senders}) must be positive.")
    if self.remote_sem_shift <= 0 or self.num_senders >= (
        1 << (31 - self.remote_sem_shift)
    ):
      raise ValueError(
          f"remote_sem_shift ({self.remote_sem_shift}) cannot pack"
          f" num_senders={self.num_senders}."
      )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class RoutingSpec:
  """Static description of a row-index map."""

  num_indices: int
  # Mesh axes across which indices address remote devices via collective DMA.
  # None when routing stays local to the device.
  remote_axis: tuple[str, ...] | None

  def __post_init__(self) -> None:
    if self.remote_axis is None:
      return
    if not isinstance(self.remote_axis, tuple):
      raise TypeError(
          "remote_axis must be tuple[str, ...] or None, got"
          f" {self.remote_axis!r}."
      )
    if not self.remote_axis:
      raise ValueError("remote_axis must be non-empty or None.")
    normalize_axis(self.remote_axis)
