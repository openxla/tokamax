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
from abc import ABC, abstractmethod
from collections.abc import Callable
import dataclasses
import functools
import math
from typing import Any, Protocol, Tuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import config

# TODO: Remove once minimum JAX >= 0.12.1.
HAS_PAD_REF: bool = hasattr(pl, "pad_ref")

# Util.


def swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
  """Activation used in some models such as GPT-OSS."""

  gate = jnp.clip(gate, max=limit)
  up = jnp.clip(up, min=-limit, max=limit)
  glu = gate * jax.nn.sigmoid(alpha * gate)
  return (up + 1.0) * glu


def silu_and_mul_with_clamp(
    gate: jax.Array, up: jax.Array, limit: float = 10.0
) -> jax.Array:
  """Activation used in some models DeepSeek V4."""
  # The limit value is from DSV4's config.
  # TODO: pass limit from model config, instead of hardcoding here.
  gate = jnp.clip(gate, max=limit)
  up = jnp.clip(up, min=-limit, max=limit)
  return jax.nn.silu(gate) * up


def situ_and_mul(
    gate: jax.Array, up: jax.Array, beta: float, linear_beta: float | None
) -> jax.Array:
  gate = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
  if linear_beta is not None:
    up = linear_beta * jnp.tanh(up / linear_beta)
  return gate * up


def interleave_lane(
    lhs: jax.Array, rhs: jax.Array, axis: int = -1
) -> jax.Array:
  """Interleaves two arrays in lane-sized chunks along `axis` at zero-cost.

  Args:
    lhs: Left-hand input array.
    rhs: Right-hand input array of identical shape to `lhs`.
    axis: Axis along which lane-sized chunks are interleaved.

  Returns:
    Concatenated array with lane-sized chunks alternating between `lhs` and
    `rhs`.
  """
  assert lhs.shape == rhs.shape
  chunk_size = pltpu.get_tpu_info().num_lanes
  num_chunks = lhs.shape[axis] // chunk_size
  lhs_chunks = jnp.split(lhs, num_chunks, axis=axis)
  rhs_chunks = jnp.split(rhs, num_chunks, axis=axis)
  interleaved = []
  for i in range(num_chunks):
    interleaved += [lhs_chunks[i], rhs_chunks[i]]
  return jnp.concat(interleaved, axis=axis)


def deinterleave_lane(val: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Deinterleaves an array along lane dim at zero-cost."""
  chunk_size = pltpu.get_tpu_info().num_lanes
  num_chunks = val.shape[-1] // chunk_size
  chunks = jnp.split(val, num_chunks, axis=-1)
  lhs = jnp.concat(chunks[0::2], axis=-1)
  rhs = jnp.concat(chunks[1::2], axis=-1)
  return lhs, rhs


def apply_act_fn(acc: jax.Array, fuse_act: str | None):
  """Applies a fused activation function to the accumulator.

  This function is used when an activation function is fused with the matrix
  multiplication. The input accumulator `acc` is expected to contain
  concatenated results for both the 'gate' and 'up' projections.

  Args:
    acc: The accumulator array, with the last dimension being 2 * tile_n.
    fuse_act: The name of the activation function to apply.

  Returns:
    The result of applying the activation function.

  Raises:
    NotImplementedError: If an unsupported `fuse_act` is provided.
  """

  if fuse_act is None:
    return acc

  acc_gate, acc_up = deinterleave_lane(acc)
  match fuse_act:
    case "silu":
      return jax.nn.silu(acc_gate) * acc_up
    case "gelu":
      return jax.nn.gelu(acc_gate) * acc_up
    case "gelu_tanh":
      return jax.nn.gelu(acc_gate, approximate=True) * acc_up
    case "swigluoai":
      return swigluoai(acc_gate, acc_up)
    case "silu_and_mul_with_clamp":
      return silu_and_mul_with_clamp(acc_gate, acc_up)
    case str() if fuse_act.startswith("situ:"):
      _, beta, linear_beta = fuse_act.split(":")
      linear_beta = None if linear_beta == "none" else float(linear_beta)
      return situ_and_mul(acc_gate, acc_up, float(beta), linear_beta)
    case _:
      raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def align_to(x, a):
  return pl.cdiv(x, a) * a


def pad_lanes(ref: Any) -> Any:
  """Pads the trailing lane dimension of `ref` to a multiple of `num_lanes`."""
  aligned_n = align_to(ref.shape[-1], pltpu.get_tpu_info().num_lanes)
  if ref.shape[-1] == aligned_n:
    return ref
  assert HAS_PAD_REF
  return pl.pad_ref(ref, (*ref.shape[:-1], aligned_n))


def get_num_cores(tpu_info: Any) -> int:
  """Returns the number of TensorCores that the kernel grid is split across.

  In MegaCore mode (e.g. TPU v4 and v5p), the parallel grid dimensions are
  partitioned across `tpu_info.num_cores` TensorCores. When multi-core mode is
  disabled, the whole grid runs on a single core.

  Args:
    tpu_info: The `pltpu.TpuInfo` of the current device.
  """
  if config.disable_multi_core_mode.value:
    return 1
  num_cores = getattr(tpu_info, "num_cores", 1)
  return num_cores if type(num_cores) is int and num_cores > 1 else 1


def split_for_cores(
    size: int,
    num_tiles: int,
    num_cores: int,
    num_lanes: int,
    min_tile: int,
    *,
    allow_padding: bool = True,
) -> tuple[int, int] | None:
  """Splits `size` into a multiple of `num_cores` equal, lane-aligned tiles.

  Prefers the fewest tiles that exactly cover `align_to(size, num_lanes)`. When
  no exact split exists (e.g. `align_to(size, num_lanes) // num_lanes` is odd
  for `num_cores == 2`) and `allow_padding` is True, falls back to the fewest
  lane-aligned tiles whose `cdiv(size, tile)` still equals the tile count.

  Args:
    size: The size of the dimension to split.
    num_tiles: The current number of tiles. The result has at least as many.
    num_cores: The number of TensorCores the tiles are partitioned across.
    num_lanes: The number of lanes that each tile must be aligned to.
    min_tile: The smallest allowed tile size.
    allow_padding: Whether to allow padded splits (`tile * cand > aligned_size`)
      when no exact split exists.

  Returns:
    `(num_tiles, tile)` for the chosen split, or `None` if no valid split
    exists.
  """
  aligned_size = align_to(size, num_lanes)
  start = align_to(max(num_tiles, 1), num_cores)
  padded_fallback: tuple[int, int] | None = None
  for cand in range(start, aligned_size // num_lanes + 1, num_cores):
    tile = align_to(size, cand * num_lanes) // cand
    if tile < min_tile:
      break
    if tile * cand == aligned_size:
      return cand, tile
    if (
        allow_padding
        and padded_fallback is None
        and pl.cdiv(size, tile) == cand
    ):
      padded_fallback = (cand, tile)
  return padded_fallback


def _get_lhs_sublane_size(dtype: jnp.dtype, size_m: int) -> int:
  """Sublane block size the kernel processes lhs rows in."""
  size_lhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(dtype)
  size_lhs_sublane = min(size_lhs_sublane, size_m)
  return size_lhs_sublane


def pack_int4_nibbles_to_int8(w_i4: jax.Array, block_size: int = 128) -> jax.Array:
  """Packs signed int4 weights `[E, K, N]` into nibble-packed int8 `[E, K//2, N]`.

  Within each `block_size` K-block, rows `[0:block_size//2]` occupy the low
  nibble and rows `[block_size//2:block_size]` occupy the high nibble so on-chip
  unpack via `int8` shifts (`jax#39018`) reconstructs each block via zero-shuffle
  concatenation along axis 0.
  """
  num_groups, size_k, size_n = w_i4.shape
  if size_k % block_size != 0 or block_size % 2 != 0:
    raise ValueError(
        f"size_k ({size_k}) must be divisible by even block_size ({block_size})."
    )
  num_blocks = size_k // block_size
  half = block_size // 2
  w_blk = w_i4.astype(jnp.int32).reshape(num_groups, num_blocks, 2, half, size_n)
  lo = w_blk[:, :, 0, :, :] & 0xF
  hi = w_blk[:, :, 1, :, :] & 0xF
  packed = ((hi << 4) | lo).astype(jnp.uint8).view(jnp.int8)
  return packed.reshape(num_groups, size_k // 2, size_n)


def _unpack_int4_nibbles_signed(
    wp: jax.Array, target_dtype: jnp.dtype
) -> jax.Array:
  """On-chip signed int4 nibble unpack from int8 `[half_bs, cols]` -> `[bs, cols]`."""
  lo = lax.shift_right_arithmetic(lax.shift_left(wp, jnp.int8(4)), jnp.int8(4))
  hi = lax.shift_right_arithmetic(wp, jnp.int8(4))
  return jnp.concatenate(
      [lo.astype(target_dtype), hi.astype(target_dtype)], axis=0
  )


def pack_lhs_subchannel_scales(
    lhs_scale: jax.Array, tile_k: int, size_k: int, num_lanes: int = 128
) -> jax.Array:
  """Packs `[M, num_lhs_blocks]` scales -> `[num_k, M, num_sub * num_lanes]` f32.

  Ensures contiguous 128-lane HBM->VMEM DMAs with zero narrow-block scatter and
  zero `lax.dynamic_slice` inside the Pallas TPU kernel.
  """
  size_m, total_blocks = lhs_scale.shape
  lhs_bs = size_k // total_blocks
  num_k = pl.cdiv(size_k, tile_k)
  num_sub = pl.cdiv(tile_k, lhs_bs)
  padded_blocks = num_k * num_sub
  if padded_blocks > total_blocks:
    lhs_scale = jnp.pad(
        lhs_scale, ((0, 0), (0, padded_blocks - total_blocks))
    )
  s = lhs_scale.reshape(size_m, num_k, num_sub).transpose(1, 0, 2)
  s = jnp.repeat(s[..., None], num_lanes, axis=-1).reshape(
      num_k, size_m, num_sub * num_lanes
  )
  return s.astype(jnp.float32)


def get_packing_factor(
    storage_dtype: jnp.dtype, quant_dtype: jnp.dtype | None
) -> int:
  if quant_dtype is None or quant_dtype == storage_dtype:
    return 1
  storage_bits = jax.dtypes.itemsize_bits(storage_dtype)
  quant_bits = jax.dtypes.itemsize_bits(quant_dtype)
  packing_factor, remainder = divmod(storage_bits, quant_bits)
  if remainder != 0:
    raise ValueError(
        f"Storage dtype {storage_dtype} is not divisible by "
        f"quant dtype {quant_dtype}"
    )
  return packing_factor


# Define data classes.


class RhsRef(ABC):
  """Abstract class that defines interfaces for rhs values."""

  @abstractmethod
  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    """Returns the weight tile array in `[K, N]` (or `[N, K]` if transposed).

    Args:
      transpose_rhs: Whether `rhs` is stored in `[num_groups, N, K]` layout,
        determining the interleave axis for fused gate/up weights.

    Returns:
      Weight tile array loaded from VMEM.
    """
    ...

  @abstractmethod
  def get_scale(self, replicate_size: int | None = None) -> jax.Array:
    """Returns scale array, optionally replicated across sublanes."""
    ...

  @abstractmethod
  def get_bias(self) -> jax.Array:
    ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
  """Dataclass for a single weights."""

  weight: Any
  scale: Any | None
  bias: Any | None

  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    """See base class."""
    del transpose_rhs
    return self.weight[...]

  def get_scale(self, replicate_size: int | None = None) -> jax.Array:
    assert self.scale is not None
    if replicate_size is not None:
      # Perform zero-stride load for efficient broadcasting across sublanes.
      return self.scale[:, pl.ds(0, replicate_size, 0), :]
    return self.scale[...]

  def get_bias(self) -> jax.Array:
    assert self.bias is not None
    return self.bias[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightsRef(RhsRef):
  """Dataclass for gate and up weights used in fused activation."""

  gate: WeightsRef
  up: WeightsRef

  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    """See base class."""
    w_gate = self.gate.get_weight(transpose_rhs=transpose_rhs)
    w_up = self.up.get_weight(transpose_rhs=transpose_rhs)
    return interleave_lane(w_gate, w_up, axis=0 if transpose_rhs else -1)

  def get_scale(self, replicate_size: int | None = None) -> jax.Array:
    s_gate = self.gate.get_scale(replicate_size)
    s_up = self.up.get_scale(replicate_size)
    return interleave_lane(s_gate, s_up)

  def get_bias(self) -> jax.Array:
    b_gate = self.gate.get_bias()
    b_up = self.up.get_bias()
    return interleave_lane(b_gate, b_up)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PrologueWeightsRef[T]:
  """Prologue-fused RHS weight inputs (or BlockSpecs), scale, and bias."""

  weights: tuple[T, ...]
  scale: T | None = None
  bias: T | None = None

  def get_weights(
      self: "PrologueWeightsRef[jax.Array]",
  ) -> tuple[jax.Array, ...]:
    return tuple(w[...] for w in self.weights)

  def get_scale(
      self: "PrologueWeightsRef[jax.Array]", replicate_size: int | None = None
  ) -> jax.Array:
    assert self.scale is not None
    if replicate_size is not None:
      return self.scale[:, pl.ds(0, replicate_size, 0), :]
    return self.scale[...]

  def get_bias(self: "PrologueWeightsRef[jax.Array]") -> jax.Array:
    assert self.bias is not None
    return self.bias[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class LhsRef[T]:
  """Unfused lhs operand (or its BlockSpec) and optional quantization scale.

  Unlike `rhs`, the lhs is passed to the kernel *unquantized*. When
  `scale` is provided, the kernel uses it to quantize the lhs (i.e.
  `qvalue = clip(lhs / scale)` and the result is multiplied back by `scale`).
  The scale's shape encodes the granularity (per-tensor `[1, 1]`; extensible to
  per-channel `[M, 1]` and sub-channel `[M, num_blocks]`).
  """

  value: T
  scale: T | None = None

  def get_value(self: "LhsRef[jax.Array]") -> jax.Array:
    return self.value[...]

  def get_scale(self: "LhsRef[jax.Array]") -> jax.Array:
    assert self.scale is not None
    return self.scale[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedLhsRef[T]:
  """Prologue-fused lhs inputs (or their BlockSpecs) and optional lhs scale."""

  values: tuple[T, ...]
  scale: T | None = None

  def get_values(self: "FusedLhsRef[jax.Array]") -> tuple[jax.Array, ...]:
    return tuple(v[...] for v in self.values)

  def get_scale(self: "FusedLhsRef[jax.Array]") -> jax.Array:
    assert self.scale is not None
    return self.scale[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedOutRefs[T]:
  """Wraps epilogue-fused output refs so `pl.kernel` passes one `out_ref`."""

  refs: tuple[T, ...]

  def __post_init__(self):
    if not self.refs:
      raise ValueError("`FusedOutRefs` requires at least 1 ref (got 0).")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
  gm_id_to_group_id: jax.Array
  gm_id_to_m_offset: jax.Array


@dataclasses.dataclass(frozen=True)
class TileSizes:
  """Tile sizes and VMEM pipeline buffer counts for GMM kernels.

  Attributes:
    tile_m: Tile size along the M (token/row) dimension.
    tile_k: Tile size along the K (contracting) dimension.
    tile_n: Tile size along the N (output) dimension.
    bucket_base: Row granularity of uniform M-buckets.
    lhs_buffer_count: VMEM pipeline buffer count for LHS tiles.
    rhs_buffer_count: VMEM pipeline buffer count (>= 2) for RHS weight tiles.
  """

  tile_m: int
  tile_k: int
  tile_n: int
  bucket_base: int
  lhs_buffer_count: int = 2
  rhs_buffer_count: int = 3

  def __post_init__(self):
    if self.rhs_buffer_count < 2:
      raise ValueError(
          f"rhs_buffer_count must be >= 2; got {self.rhs_buffer_count}."
      )


@dataclasses.dataclass(frozen=True)
class Dimensions:
  size_m: int
  size_k: int
  size_n: int
  size_group: int
  size_lhs_group: int
  size_lhs_sublane: int


@dataclasses.dataclass(frozen=True)
class InputConfigs:
  quant_dtype: jnp.dtype | None
  quant_block_size: int | None
  dtype: jnp.dtype
  has_bias: bool = False
  # Whether a scale array accompanies this input. The *direction* is inferred
  # from the dtype relationship: when the input already arrives quantized
  # (dtype == quant_dtype) the scale dequantizes it (rhs); when it arrives
  # unquantized (dtype != quant_dtype) the scale quantizes it online (lhs).
  has_scale: bool = False
  is_per_group_scale: bool = False
  is_transposed: bool = False

  @property
  def should_nibble_unpack(self) -> bool:
    """True if 2x signed INT4 weights are nibble-packed in INT8 carriers."""
    return (
        self.dtype == jnp.dtype(jnp.int8)
        and self.quant_dtype == jnp.dtype(jnp.int4)
    )

  @property
  def should_unpack(self) -> bool:
    """True if rhs weights are sub-byte (e.g. INT4) packed in INT32/UINT32 carriers."""
    return (
        get_packing_factor(self.dtype, self.quant_dtype) > 1
        and not self.should_nibble_unpack
    )

  @property
  def has_subchannel_lhs_scale(self) -> bool:
    """True when pre-quantized lhs carries 2D `[M, num_blocks]` block scales."""
    return (
        self.has_scale
        and not self.should_quantize
        and self.quant_block_size is not None
    )

  @property
  def should_use_external_scale(self) -> bool:
    # A scale is present but the input is not yet quantized
    # (dtype != quant_dtype). The kernel uses it to quantize the input online
    # and multiply the result by the scale after. This differs from an already
    # quantized input (dtype == quant_dtype), whose scale only dequantizes after
    # the matmul.
    return (
        self.has_scale
        and self.quant_dtype is not None
        and self.dtype != self.quant_dtype
    )

  @property
  def should_dequantize_before_matmul(self) -> bool:
    """Dequantize rhs before matmul if block size limits MXU utilization."""
    if not self.has_scale:
      return False
    assert self.quant_block_size is not None
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    return self.quant_block_size < mxu_size

  @property
  def should_dequantize_after_matmul(self) -> bool:
    return self.has_scale and not self.should_dequantize_before_matmul

  @property
  def should_quantize(self) -> bool:
    if self.quant_dtype is None:
      return False
    return self.quant_dtype != self.dtype


@dataclasses.dataclass(frozen=True)
class GmmConfigs:
  tiles: TileSizes
  dims: Dimensions
  lhs_cfgs: InputConfigs
  rhs_cfgs: InputConfigs
  out_dtype: jnp.dtype
  acc_dtype: jnp.dtype
  zero_init: bool
  fuse_act: str | None
  transpose_rhs: bool = False
  has_partial_sum: bool = False

  @property
  def num_quant_blocks_per_tile_k(self) -> int:
    return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]

  @property
  def num_lhs_quant_blocks_per_tile_k(self) -> int:
    assert self.lhs_cfgs.quant_block_size is not None
    return pl.cdiv(self.tiles.tile_k, self.lhs_cfgs.quant_block_size)

  @property
  def out_size_n(self) -> int:
    if self.fuse_act is None:
      return self.dims.size_n
    else:
      return self.dims.size_n // 2


@dataclasses.dataclass(frozen=True)
class TilingRequest:
  """Inputs passed to a GMM `tile_info` callback.

  New tiling inputs are added as fields with defaults, so existing callbacks
  keep working when the kernel gains new features.
  """

  dims: Dimensions
  lhs_cfgs: InputConfigs
  rhs_cfgs: InputConfigs
  vmem_limit_bytes: int
  fuse_act: str | None = None
  has_partial_sum: bool = False
  is_out_fused: bool = False


TileFn = Callable[[TilingRequest], TileSizes]

type PrologueFn = Callable[
    [tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...]],
    jax.Array,
]
type EpilogueFn = Callable[
    [
        tuple[jax.Array, ...],
        tuple[jax.Array, ...],
        tuple[jax.Array, ...],
        jax.Array,
    ],
    tuple[jax.Array, ...],
]
type LhsSpec = LhsRef[pl.BlockSpec]
type FusedLhsSpec = FusedLhsRef[pl.BlockSpec]
type PrologueWeightsSpec = PrologueWeightsRef[pl.BlockSpec]
type OutFusionInputRefs = tuple[jax.Array, ...]
type OutFusionInputSpecs = tuple[pl.BlockSpec, ...]


class GmmSpecTransformFn(Protocol):
  """Transforms GMM BlockSpecs and extracts pulled/pushed fusion functions."""

  def __call__(
      self,
      *,
      lhs_ref: LhsRef[jax.Array] | FusedLhsRef[jax.Array],
      out_ref: jax.Array | FusedOutRefs[jax.Array],
      lhs_spec: LhsSpec,
      rhs_spec: WeightsRef,
      out_spec: pl.BlockSpec,
      cfgs: GmmConfigs,
  ) -> tuple[
      LhsRef[jax.Array] | FusedLhsRef[jax.Array],
      jax.Array | FusedOutRefs[jax.Array],
      LhsSpec | FusedLhsSpec,
      WeightsRef | PrologueWeightsSpec,
      OutFusionInputSpecs,
      pl.BlockSpec | FusedOutRefs[pl.BlockSpec],
      PrologueFn | None,
      PrologueFn | None,
      EpilogueFn | None,
  ]:
    ...


class GmmFusionSpecProtocol(Protocol):
  """Protocol for GMM v2 Pallas fuser specifications."""

  @property
  def is_lhs_fused(self) -> bool:
    """Returns whether `lhs` carries a fused prologue."""
    ...

  @property
  def is_out_fused(self) -> bool:
    """Returns whether the output carries a fused epilogue."""
    ...

  def prepare(
      self,
      *,
      lhs: jax.Array,
      rhs: jax.Array,
      lhs_scale: jax.Array | None,
      rhs_scale: jax.Array | None,
      rhs_bias: jax.Array | None,
      cfgs: GmmConfigs,
      raw_out_type: jax.ShapeDtypeStruct,
  ) -> tuple[
      LhsRef[jax.Array] | FusedLhsRef[jax.Array],
      WeightsRef | PrologueWeightsRef[jax.Array],
      OutFusionInputRefs,
      jax.ShapeDtypeStruct | FusedOutRefs[jax.ShapeDtypeStruct],
      pl.MemoryRef | FusedOutRefs[pl.MemoryRef],
      GmmSpecTransformFn,
  ]:
    """Prepares fused operands, output type, and BlockSpec transform."""
    ...


class IndexMaps:
  """Index maps for GMM kernel."""

  def __init__(
      self,
      metadata_ref: MetadataRef,
      cfgs: GmmConfigs,
      *,
      num_gm: jax.Array,
  ):
    self.metadata_ref = metadata_ref
    self.cfgs = cfgs
    self.num_gm = num_gm

  def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start

    return (pl.ds(row_start, row_size), 0, k_id)

  def lhs_scale_index_map(
      self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    if self.cfgs.lhs_cfgs.has_subchannel_lhs_scale:
      m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
      m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
      row_start = m_start // self.cfgs.dims.size_lhs_sublane
      row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
      return (k_id, pl.ds(row_start, row_end - row_start), 0, 0)
    del gm_id, k_id
    return (0, 0)

  def rhs_weight_index_map(
      self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    if self.cfgs.transpose_rhs:
      return (group_id, n_id, k_id)
    return (group_id, k_id, n_id)

  def rhs_bias_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    return (group_id, 0, n_id)

  def rhs_scale_index_map(
      self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    # Simply multiplying k_id by num_quant_blocks_per_tile_k will not work
    # since a single quant block could be shared along multiple k tile.
    k_row = k_id * self.cfgs.tiles.tile_k
    b_row = k_row // self.cfgs.rhs_cfgs.quant_block_size  # pyrefly: ignore[unsupported-operation]
    b_tile_id = b_row // self.cfgs.num_quant_blocks_per_tile_k
    return (group_id, b_tile_id, 0, n_id)

  def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
    is_last_gm = gm_id == (self.num_gm - 1)
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
    last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
    row_size = row_end - row_start

    return (pl.ds(row_start, row_size), 0, n_id)

  def partial_sum_index_map(
      self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array
  ):
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start

    return (pl.ds(row_start, row_size), 0, n_id)


def generate_block_specs(
    metadata_ref: MetadataRef,
    cfgs: GmmConfigs,
    *,
    num_gm: jax.Array,
) -> Tuple[Tuple[LhsSpec, WeightsRef, pl.BlockSpec | None], pl.BlockSpec]:
  """Generates block specs for the given lhs, rhs, and out refs."""

  index_map = IndexMaps(metadata_ref, cfgs, num_gm=num_gm)
  bounded_slice_gm = pl.BoundedSlice(
      cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane
  )

  lhs_value_spec = pl.BlockSpec(
      (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
      index_map.lhs_index_map,
      pipeline_mode=pl.Buffered(buffer_count=cfgs.tiles.lhs_buffer_count),
  )
  lhs_scale_spec = None
  if cfgs.lhs_cfgs.has_scale:
    if cfgs.lhs_cfgs.has_subchannel_lhs_scale:
      num_lanes = pltpu.get_tpu_info().num_lanes
      lhs_scale_spec = pl.BlockSpec(
          (
              None,
              bounded_slice_gm,
              cfgs.dims.size_lhs_sublane,
              cfgs.num_lhs_quant_blocks_per_tile_k * num_lanes,
          ),
          index_map.lhs_scale_index_map,
          pipeline_mode=pl.Buffered(buffer_count=2),
      )
    else:
      lhs_scale_spec = pl.BlockSpec(
          (1, 1),
          index_map.lhs_scale_index_map,
      )
  lhs_block_spec = LhsRef(value=lhs_value_spec, scale=lhs_scale_spec)

  rhs_weight_tile_k = (
      cfgs.tiles.tile_k // 2
      if cfgs.rhs_cfgs.should_nibble_unpack
      else cfgs.tiles.tile_k
  )
  if cfgs.transpose_rhs:
    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_n, rhs_weight_tile_k),
        index_map.rhs_weight_index_map,
        pipeline_mode=pl.Buffered(buffer_count=cfgs.tiles.rhs_buffer_count),
    )
  else:
    rhs_weight_spec = pl.BlockSpec(
        (None, rhs_weight_tile_k, cfgs.tiles.tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=pl.Buffered(buffer_count=cfgs.tiles.rhs_buffer_count),
    )
  rhs_scale_block_spec = rhs_bias_block_spec = partial_sum_block_spec = None
  if cfgs.rhs_cfgs.has_bias:
    rhs_bias_block_spec = pl.BlockSpec(
        (None, 1, cfgs.tiles.tile_n),
        index_map.rhs_bias_index_map,
    )
  if cfgs.rhs_cfgs.has_scale:
    rhs_scale_block_spec = pl.BlockSpec(
        (None, cfgs.num_quant_blocks_per_tile_k, 1, cfgs.tiles.tile_n),
        index_map.rhs_scale_index_map,
    )

  if cfgs.has_partial_sum:
    partial_sum_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        index_map.partial_sum_index_map,
    )

  rhs_block_spec = WeightsRef(
      weight=rhs_weight_spec,
      scale=rhs_scale_block_spec,
      bias=rhs_bias_block_spec,
  )

  out_block_spec = pl.BlockSpec(
      (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
      index_map.out_index_map,
  )

  return (
      (lhs_block_spec, rhs_block_spec, partial_sum_block_spec),
      out_block_spec,
  )


# Define kernels.


def _store_fused_tile(
    tile: jax.Array,  # [acc_m, tile_n]
    out_ref: jax.Array,  # [tile_m, tile_n]
    partial_out_ref: jax.Array,  # [sublane, tile_n]
    *,
    m_start_local: jax.Array,
    m_end_local: jax.Array,
    gm_id: jax.Array,
    sublane: int,
) -> None:
  """Masks out-of-group rows, carries sublane partials, and stores `tile`."""
  acc_m = tile.shape[0]
  assert acc_m % sublane == 0
  assert acc_m <= out_ref.shape[0], f"{acc_m=} must be <= {out_ref.shape[0]=}"

  last_row = m_end_local // sublane
  iota = lax.broadcasted_iota(jnp.int32, tile.shape, 0)
  mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
  tile_masked = jnp.where(mask, tile, 0).astype(out_ref.dtype)
  partial_out_zeros = jnp.zeros_like(partial_out_ref)
  prev_partial = jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])
  # Fused `tiled_out_ref` is 2D `(tile_m, out_tile_n)`. Apply the
  # `partial_out_ref` sublane boundary carry-over on 2D slices in VREGs
  # before storing so we avoid 2D->3D `xir.memref_reshape` (unsupported
  # for bf16 on TPU v6e).
  first_block = tile_masked[:sublane] + prev_partial
  if acc_m > sublane:
    tile_out = jnp.concatenate([first_block, tile_masked[sublane:]], axis=0)
  else:
    tile_out = first_block
  out_ref[:acc_m] = tile_out
  last_block = partial_out_zeros
  for sublane_block_idx in range(acc_m // sublane):
    if sublane_block_idx == 0:
      block = first_block
    else:
      block = tile_out[
          sublane_block_idx * sublane : (sublane_block_idx + 1) * sublane
      ]
    last_block = jnp.where(last_row == sublane_block_idx, block, last_block)
  partial_out_ref[...] = jnp.where(
      m_end_local % sublane == 0, partial_out_zeros, last_block
  )


def inner_kernel(
    step: pltpu.PipelineStep,
    # In
    tiled_lhs_ref: LhsRef[jax.Array] | FusedLhsRef[jax.Array],
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: RhsRef | PrologueWeightsRef[jax.Array],  # [tile_k, tile_n]
    # Partial Sum
    tiled_partial_sum_ref: jax.Array | None,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    tiled_out_fusion_input_refs: OutFusionInputRefs,
    # Out
    tiled_out_ref: jax.Array | FusedOutRefs[jax.Array],
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Scratch
    partial_out_ref: jax.Array | FusedOutRefs[jax.Array],
    # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
    lhs_fn: PrologueFn | None = None,
    rhs_fn: PrologueFn | None = None,
    out_fn: EpilogueFn | None = None,
):
  """Inner kernel invoked by emit_pipeline to perform matmul.

  tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
  Additionally, m_start and m_end does not have to align with tile boundaries
  [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
  [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
  invalid data and needs to be masked out.

  Args:
    step: Current pipeline step.
    tiled_lhs_ref: Contains value lhs[m_start:m_end, k_start:k_end] (or
      prologue-fused LHS VMEM refs).
    tiled_rhs_ref: Contains value rhs[g_id, k_start:k_end, n_start:n_end]. where
      g_id is the group associated with lhs[m_start:m_end, :]
    tiled_partial_sum_ref: Contains value partial_sum[m_start:m_end,
      n_start:n_end], or None if there is no partial sum.
    tiled_out_fusion_input_refs: Tiled VMEM refs for arrays closed over by the
      output fusion, or `()` when unfused.
    tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
    partial_out_ref: Contains last size_lhs_sublane rows of the previous output.
      Will be initialized to zero if this is first tile for grid[n_id, :, :].
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    cfgs: GmmConfigs.
    lhs_fn: Optional pulled prologue function for fused lhs inputs.
    rhs_fn: Optional pulled prologue function for fused rhs inputs.
    out_fn: Optional pulled epilogue function for fused outputs.
  """
  gm_id = step.index[1]
  m_start = metadata_ref.gm_id_to_m_offset[gm_id]
  m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
  m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

  m_start_local = m_start - m_offset
  m_end_local = m_end - m_offset

  def _matmul(is_first_k_step: bool, is_last_k_step: bool, bucket_m: int):
    tpu_info = pltpu.get_tpu_info()
    mxu_size = tpu_info.mxu_column_size
    pids = step.index

    # Step 1: Input pre-processing.
    # Unfused `lhs` is reshaped to 3D `(M // sublane, sublane, K)` outside
    # `emit_pipeline`, so `tiled_lhs_ref.get_value()` reshapes the 3D VMEM tile
    # back to 2D `(tile_m, tile_k)`. When fused (`FusedLhsRef`),
    # `pallas.fuser`'s reshape rule rejects `pl.BoundedSlice`, so
    # `GmmFusionSpec` pulls a 2D `(BoundedSlice(tile_m), tile_k)` spec directly
    # through the prologue: `tiled_lhs_ref.values` holds the prologue's VMEM
    # Refs, `lhs_fn(pids, (), lhs_vals)` runs at `pids = step.index` (`() = no
    # scalar prefetch`) to yield a 2D `(tile_m, tile_k)` tile, and `[:bucket_m]`
    # trims to the active M-bucket.
    if isinstance(tiled_lhs_ref, FusedLhsRef):
      assert lhs_fn is not None
      tiled_lhs = lhs_fn(pids, (), tiled_lhs_ref.get_values())[:bucket_m]
    else:
      tiled_lhs = tiled_lhs_ref.get_value().reshape(-1, cfgs.tiles.tile_k)[
          :bucket_m
      ]
    # Similarly, `rhs_fn` evaluates any fused RHS prologue on the VMEM Refs in
    # `PrologueWeightsRef.weights` to produce a weight tile.
    if isinstance(tiled_rhs_ref, PrologueWeightsRef):
      assert rhs_fn is not None
      tiled_rhs = rhs_fn(pids, (), tiled_rhs_ref.get_weights())
    else:
      tiled_rhs = tiled_rhs_ref.get_weight(transpose_rhs=cfgs.transpose_rhs)

    # Sub-MXU weight quantization (`quant_block_size < mxu_column_size`) is
    # dequantized per N-strip inside the `start_n` loop below instead of
    # materializing a full `(tile_k, rhs_tile_n)` BF16 buffer upfront. This
    # shrinks transient dequant VMEM by `rhs_tile_n / mxu_size` and lets Mosaic
    # overlap VPU dequant of strip `j+1` with MXU compute of strip `j`.
    rhs_tile_n = tiled_rhs.shape[0 if cfgs.transpose_rhs else 1]
    rhs_qbs = cfgs.rhs_cfgs.quant_block_size
    dequant_before_matmul = (
        cfgs.rhs_cfgs.should_dequantize_before_matmul
        and not cfgs.lhs_cfgs.has_subchannel_lhs_scale
        and not cfgs.rhs_cfgs.should_nibble_unpack
    )
    tiled_rhs_pre_scale = None
    if dequant_before_matmul:
      if cfgs.transpose_rhs:
        tiled_rhs_pre_scale = jnp.moveaxis(
            tiled_rhs_ref.get_scale().astype(cfgs.lhs_cfgs.dtype), -1, 0
        )
      else:
        tiled_rhs_pre_scale = tiled_rhs_ref.get_scale(
            replicate_size=rhs_qbs
        ).astype(cfgs.lhs_cfgs.dtype)

    valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
    tile_k_end = cfgs.tiles.tile_k
    if is_last_k_step and valid_k != 0:
      # Bound the K matmul loops to valid_k on partial tail tiles: trailing
      # rhs_scale rows in VMEM are leftover data and can be NaN, so even
      # masking invalid lhs/rhs to 0 would still produce 0 * NaN = NaN.
      tile_k_end = valid_k
      # `lhs` needs to be masked over k-axis iff `lhs` contains `jnp.nan`s
      # Otherwise, only masking `rhs` to zeros is sufficient.
      mask_lhs = lax.broadcasted_iota(jnp.int32, tiled_lhs.shape, 1) < valid_k
      tiled_lhs = jnp.where(mask_lhs, tiled_lhs, 0)

      k_axis = 1 if cfgs.transpose_rhs else 0
      rhs_valid_k = (
          valid_k // 2 if cfgs.rhs_cfgs.should_nibble_unpack else valid_k
      )
      mask_rhs = (
          lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, k_axis) < rhs_valid_k
      )
      tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)
      if dequant_before_matmul:
        assert tiled_rhs_pre_scale is not None
        # Mask out trailing K-blocks in `tiled_rhs_pre_scale` BEFORE dequant
        # multiplication so leftover NaNs in VMEM cannot produce `0 * NaN = NaN`.
        valid_blocks = pl.cdiv(valid_k, rhs_qbs)  # pyrefly: ignore[bad-argument-type]
        scale_b_axis = 1 if cfgs.transpose_rhs else 0
        mask_scale = (
            lax.broadcasted_iota(
                jnp.int32, tiled_rhs_pre_scale.shape, scale_b_axis
            )
            < valid_blocks
        )
        tiled_rhs_pre_scale = jnp.where(mask_scale, tiled_rhs_pre_scale, 0)

    def rhs_block(
        start_k: int, end_k: int, start_n: int, end_n: int
    ) -> jax.Array:
      if cfgs.transpose_rhs:
        return tiled_rhs[start_n:end_n, start_k:end_k]
      return tiled_rhs[start_k:end_k, start_n:end_n]

    def dot_rhs(
        lhs_b: jax.Array,
        rhs_b: jax.Array,
        pref_dtype: jax.typing.DTypeLike,
    ) -> jax.Array:
      if cfgs.transpose_rhs:
        return lax.dot_general(
            lhs_b,
            rhs_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=pref_dtype,
        )
      return jnp.matmul(lhs_b, rhs_b, preferred_element_type=pref_dtype)

    # Step 2: Matmul.
    num_mxus = getattr(tpu_info, "num_mxus", 1)
    num_lanes = tpu_info.num_lanes
    nibble_unpack = cfgs.rhs_cfgs.should_nibble_unpack
    acc_list = []
    if not cfgs.lhs_cfgs.should_quantize:
      # Unquantized / pre-quantized matmul path.
      is_int_dot = (
          not nibble_unpack
          and jnp.issubdtype(tiled_lhs.dtype, jnp.integer)
          and jnp.issubdtype(tiled_rhs.dtype, jnp.integer)
      )
      pref_dtype = jnp.int32 if is_int_dot else jnp.float32
      has_sub_ls = cfgs.lhs_cfgs.has_subchannel_lhs_scale
      has_rhs_post_scale = cfgs.rhs_cfgs.should_dequantize_after_matmul or (
          cfgs.rhs_cfgs.has_scale and (has_sub_ls or nibble_unpack)
      )

      if has_sub_ls:
        lhs_qbs = cfgs.lhs_cfgs.quant_block_size
        assert lhs_qbs is not None
        num_lhs_sub = cfgs.num_lhs_quant_blocks_per_tile_k
        ls_2d = tiled_lhs_ref.get_scale().reshape(-1, num_lhs_sub * num_lanes)[
            :bucket_m
        ]
        lanes_per_mxu = mxu_size // num_lanes
        sa_list = []
        for s_idx in range(num_lhs_sub):
          sa_128 = ls_2d[:, s_idx * num_lanes : (s_idx + 1) * num_lanes].astype(
              acc_ref.dtype
          )
          sa_list.append(
              sa_128
              if lanes_per_mxu == 1
              else jnp.concatenate([sa_128] * lanes_per_mxu, axis=1)
          )
        step_k = (
            math.gcd(lhs_qbs, rhs_qbs)  # pyrefly: ignore[bad-argument-type]
            if has_rhs_post_scale
            else lhs_qbs
        )
        num_sub_k = pl.cdiv(tile_k_end, step_k)
        interleave_n = (
            min(num_mxus, rhs_tile_n // mxu_size)
            if (
                rhs_tile_n % mxu_size == 0
                and rhs_tile_n >= 2 * mxu_size
                and num_sub_k <= 16
            )
            else 1
        )
        group_n = mxu_size * interleave_n
        for start_n in range(0, rhs_tile_n, group_n):
          cur_strips = min(interleave_n, pl.cdiv(rhs_tile_n - start_n, mxu_size))
          accs = [None] * cur_strips
          for start_k in range(0, tile_k_end, step_k):
            end_k = min(cfgs.tiles.tile_k, start_k + step_k)
            lhs_sub = tiled_lhs[:, start_k:end_k]
            sa_s = sa_list[start_k // lhs_qbs]
            partials = []
            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              p = dot_rhs(
                  lhs_sub,
                  rhs_block(start_k, end_k, cn0, cn1),
                  pref_dtype,
              ).astype(acc_ref.dtype)
              partials.append(p)
            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              col_size = cn1 - cn0
              sa_slice = sa_s[:, :col_size]
              if has_rhs_post_scale:
                b_id = start_k // rhs_qbs  # pyrefly: ignore[unsupported-operation]
                sb = tiled_rhs_ref.get_scale(replicate_size=bucket_m)[
                    b_id, :, cn0:cn1
                ].astype(acc_ref.dtype)
                scaled = partials[j] * (sa_slice * sb)
              else:
                scaled = partials[j] * sa_slice
              accs[j] = scaled if accs[j] is None else (accs[j] + scaled)
          acc_list.extend(accs)
      elif nibble_unpack:
        # On-chip jax#39018 nibble-unpacked W4A16 with interleaved N-stripes.
        assert not cfgs.transpose_rhs
        assert rhs_qbs is not None and rhs_qbs % 2 == 0
        half_bs = rhs_qbs // 2
        num_sub_k = pl.cdiv(tile_k_end, rhs_qbs)
        interleave_n = (
            min(num_mxus, rhs_tile_n // mxu_size)
            if (
                rhs_tile_n % mxu_size == 0
                and rhs_tile_n >= 2 * mxu_size
                and num_sub_k <= 16
            )
            else 1
        )
        group_n = mxu_size * interleave_n
        for start_n in range(0, rhs_tile_n, group_n):
          cur_strips = min(interleave_n, pl.cdiv(rhs_tile_n - start_n, mxu_size))
          accs = [None] * cur_strips
          for start_k in range(0, tile_k_end, rhs_qbs):
            end_k = min(cfgs.tiles.tile_k, start_k + rhs_qbs)
            p0 = (start_k // rhs_qbs) * half_bs
            p1 = p0 + (end_k - start_k) // 2
            lhs_sub = tiled_lhs[:, start_k:end_k]
            partials = []
            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              w_unp = _unpack_int4_nibbles_signed(
                  tiled_rhs[p0:p1, cn0:cn1], cfgs.lhs_cfgs.dtype
              )
              p = dot_rhs(lhs_sub, w_unp, pref_dtype).astype(acc_ref.dtype)
              partials.append(p)
            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              if has_rhs_post_scale:
                b_id = start_k // rhs_qbs
                sb = tiled_rhs_ref.get_scale(replicate_size=bucket_m)[
                    b_id, :, cn0:cn1
                ].astype(acc_ref.dtype)
                scaled = partials[j] * sb
              else:
                scaled = partials[j]
              accs[j] = scaled if accs[j] is None else (accs[j] + scaled)
          acc_list.extend(accs)
      else:
        unquant_k_step = cfgs.tiles.tile_k if dequant_before_matmul else rhs_qbs
        num_blocks = (
            cfgs.num_quant_blocks_per_tile_k if dequant_before_matmul else 1
        )
        for start_n in range(0, rhs_tile_n, mxu_size):
          end_n = min(rhs_tile_n, start_n + mxu_size)
          col_size = end_n - start_n

          acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
          for start_k in range(0, tile_k_end, unquant_k_step):  # pyrefly: ignore[bad-argument-type]
            end_k = min(cfgs.tiles.tile_k, start_k + unquant_k_step)  # pyrefly: ignore[unsupported-operation]
            rhs_sub = rhs_block(start_k, end_k, start_n, end_n)
            if dequant_before_matmul:
              assert tiled_rhs_pre_scale is not None
              if cfgs.transpose_rhs:
                rhs_sub = (
                    rhs_sub.astype(cfgs.lhs_cfgs.dtype).reshape(
                        col_size, num_blocks, rhs_qbs
                    )
                    * tiled_rhs_pre_scale[start_n:end_n]
                ).reshape(col_size, end_k - start_k)
              else:
                rhs_sub = (
                    rhs_sub.astype(cfgs.lhs_cfgs.dtype).reshape(
                        num_blocks, rhs_qbs, col_size
                    )
                    * tiled_rhs_pre_scale[:, :, start_n:end_n]
                ).reshape(end_k - start_k, col_size)

            block_acc = dot_rhs(
                tiled_lhs[:, start_k:end_k],
                rhs_sub,
                pref_dtype,
            ).astype(acc_ref.dtype)

            if has_rhs_post_scale:
              b_id = start_k // rhs_qbs  # pyrefly: ignore[unsupported-operation]
              rhs_scale_replicated = tiled_rhs_ref.get_scale(
                  replicate_size=bucket_m
              )[b_id, :, start_n : start_n + col_size]
              block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

            acc_n += block_acc
          acc_list.append(acc_n)
    else:
      # Quantized matmul path with hoisted LHS quantization + N-stripe interleaving.
      lhs_q_dtype = cfgs.lhs_cfgs.quant_dtype
      q_block_size = cfgs.lhs_cfgs.quant_block_size
      assert q_block_size is not None

      if jnp.issubdtype(lhs_q_dtype, jnp.floating):  # pyrefly: ignore[bad-argument-type]
        dtype_max = float(jnp.finfo(lhs_q_dtype).max)
        preferred_element_type = jnp.float32
      else:
        dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
        preferred_element_type = jnp.int32

      lhs_scale = lhs_scale_inv = None
      should_use_external_scale = cfgs.lhs_cfgs.should_use_external_scale
      if should_use_external_scale:
        lhs_scale = tiled_lhs_ref.get_scale().astype(acc_ref.dtype)
        lhs_scale_inv = 1.0 / lhs_scale
      ext_lhs_scale_const_k = (
          should_use_external_scale
          and lhs_scale is not None
          and lhs_scale.shape[-1] == 1
      )

      has_rhs_post_scale = cfgs.rhs_cfgs.should_dequantize_after_matmul or (
          cfgs.rhs_cfgs.has_scale and nibble_unpack
      )
      step_k = (
          math.gcd(q_block_size, rhs_qbs)  # pyrefly: ignore[bad-argument-type]
          if has_rhs_post_scale
          else q_block_size
      )

      # Hoist LHS block quantization ONCE outside the N-strip loop when small.
      k_starts = list(range(0, tile_k_end, q_block_size))
      hoist_lhs = len(k_starts) <= 8
      lhs_q_blocks = []
      lhs_s_blocks = []

      def _quantize_lhs_block(start_k: int, end_k: int):
        block_lhs = tiled_lhs[:, start_k:end_k]
        if should_use_external_scale:
          assert lhs_scale is not None and lhs_scale_inv is not None
          q = jnp.clip(
              block_lhs * lhs_scale_inv, -dtype_max, dtype_max
          ).astype(lhs_q_dtype)
          s = lhs_scale
        else:
          block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
          s = block_abs_max / dtype_max
          s_inv = jnp.where(s == 0, 0, 1 / s)
          q = (block_lhs * s_inv).astype(lhs_q_dtype)
        return q, s.astype(acc_ref.dtype)

      if hoist_lhs:
        for start_k in k_starts:
          end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
          bq, bs = _quantize_lhs_block(start_k, end_k)
          lhs_q_blocks.append(bq)
          lhs_s_blocks.append(bs)

      num_sub_k = pl.cdiv(tile_k_end, step_k)
      max_il = 2 if nibble_unpack else num_mxus
      use_interleave = (
          rhs_tile_n % mxu_size == 0
          and rhs_tile_n >= 2 * mxu_size
          and num_sub_k <= 16
          and (step_k == mxu_size or nibble_unpack)
      )
      interleave_n = min(max_il, rhs_tile_n // mxu_size) if use_interleave else 1
      group_n = mxu_size * interleave_n

      for start_n in range(0, rhs_tile_n, group_n):
        cur_strips = min(interleave_n, pl.cdiv(rhs_tile_n - start_n, mxu_size))
        acc_ns = [
            jnp.zeros(
                (bucket_m, min(mxu_size, rhs_tile_n - (start_n + j * mxu_size))),
                dtype=acc_ref.dtype,
            )
            for j in range(cur_strips)
        ]
        for blk_idx, start_k in enumerate(k_starts):
          end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
          if hoist_lhs:
            block_lhs_q = lhs_q_blocks[blk_idx]
            block_scale = lhs_s_blocks[blk_idx]
          else:
            block_lhs_q, block_scale = _quantize_lhs_block(start_k, end_k)
          block_len = end_k - start_k
          sub_limit = min(block_len, tile_k_end - start_k)
          block_accs = [
              acc_ns[j] if ext_lhs_scale_const_k else None
              for j in range(cur_strips)
          ]
          for sub_k in range(0, sub_limit, step_k):
            sub_end_k = min(block_len, sub_k + step_k)
            abs_sk = start_k + sub_k
            abs_ek = start_k + sub_end_k
            partials = []
            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              if nibble_unpack:
                assert not cfgs.transpose_rhs
                assert rhs_qbs is not None and (abs_ek - abs_sk) % 2 == 0
                p0 = abs_sk // 2
                p1 = abs_ek // 2
                sub_rhs = _unpack_int4_nibbles_signed(
                    tiled_rhs[p0:p1, cn0:cn1], lhs_q_dtype
                )
              else:
                sub_rhs = rhs_block(abs_sk, abs_ek, cn0, cn1)
                if not tpu_info.is_matmul_supported(lhs_q_dtype, sub_rhs.dtype):
                  sub_rhs = sub_rhs.astype(lhs_q_dtype)
              p = dot_rhs(
                  block_lhs_q[:, sub_k:sub_end_k],
                  sub_rhs,
                  preferred_element_type,
              ).astype(acc_ref.dtype)
              partials.append(p)

            for j in range(cur_strips):
              cn0 = start_n + j * mxu_size
              cn1 = min(rhs_tile_n, cn0 + mxu_size)
              sub_acc = partials[j]
              if has_rhs_post_scale:
                b_id = abs_sk // rhs_qbs  # pyrefly: ignore[unsupported-operation]
                sb = tiled_rhs_ref.get_scale(replicate_size=bucket_m)[
                    b_id, :, cn0:cn1
                ].astype(acc_ref.dtype)
                sub_acc = sub_acc * sb
              block_accs[j] = (
                  sub_acc
                  if block_accs[j] is None
                  else (block_accs[j] + sub_acc)
              )

          for j in range(cur_strips):
            assert block_accs[j] is not None
            if ext_lhs_scale_const_k:
              acc_ns[j] = block_accs[j]
            else:
              acc_ns[j] += block_accs[j] * block_scale

        for j in range(cur_strips):
          if ext_lhs_scale_const_k:
            assert lhs_scale is not None
            acc_ns[j] *= lhs_scale
          acc_list.append(acc_ns[j])

    acc = jnp.concatenate(acc_list, axis=1)

    # Step 3: Output post-processing.
    if not is_first_k_step:
      acc += acc_ref[:bucket_m]
    acc_m = acc.shape[0]

    if is_last_k_step:
      if (
          cfgs.lhs_cfgs.has_scale
          and not cfgs.lhs_cfgs.should_quantize
          and not cfgs.lhs_cfgs.has_subchannel_lhs_scale
      ):
        acc *= tiled_lhs_ref.get_scale().astype(acc.dtype)
      if cfgs.rhs_cfgs.has_bias:
        tiled_rhs_bias = tiled_rhs_ref.get_bias()
        acc += tiled_rhs_bias.astype(acc.dtype)
      if cfgs.has_partial_sum:
        assert tiled_partial_sum_ref is not None, (
            "cfgs.has_partial_sum is True but no partial-sum ref was passed"
        )
        # `acc` covers only `acc_m` rows (the current bucket), while the
        # partial sum block spans the full `tile_m`. Slice it the same way the
        # output ref is written below.
        partial_sum_tile = tiled_partial_sum_ref.reshape(
            -1, cfgs.tiles.tile_n
        )[:acc_m]
        acc += partial_sum_tile.astype(acc.dtype)

      acc = apply_act_fn(acc, cfgs.fuse_act)
      # Evaluate `out_fn` before group-row masking and `partial_out_ref`
      # sublane accumulation:
      # 1. `out_fn` and `tiled_out_fusion_input_refs` were pushed/pulled against
      #    the full 2D `(tile_m, tile_n)` output BlockSpec and `cfgs.out_dtype`,
      #    while `acc` has dynamic bucket height `bucket_m <= tile_m` (`acc_m`)
      #    in `acc_dtype` (`f32`). Cast to `cfgs.out_dtype`, zero-pad rows up to
      #    `tile_m` when `bucket_m < tile_m`, evaluate `out_fn`, and slice back
      #    to `[:acc_m]`.
      # 2. Running `out_fn` before `jnp.where(mask, acc, 0)` ensures non-zero
      #    epilogues (e.g. `+ bias`) leave out-of-group rows strictly 0, so
      #    adjacent groups sharing an unaligned `size_lhs_sublane` boundary do
      #    not corrupt neighboring rows or double-count `+ bias` when summed via
      #    `partial_out_ref`.
      sublane = cfgs.dims.size_lhs_sublane
      if isinstance(tiled_out_ref, FusedOutRefs):
        assert out_fn is not None
        assert isinstance(partial_out_ref, FusedOutRefs)
        acc_out = acc.astype(cfgs.out_dtype)
        if bucket_m < cfgs.tiles.tile_m:
          acc_out = jnp.pad(
              acc_out, ((0, cfgs.tiles.tile_m - bucket_m), (0, 0))
          )
        out_vals = tuple(r[...] for r in tiled_out_fusion_input_refs)
        fused_outs = out_fn(pids, (), out_vals, acc_out)
        for fused_tile, out_leaf_ref, partial_leaf_ref in zip(
            fused_outs,
            tiled_out_ref.refs,
            partial_out_ref.refs,
            strict=True,
        ):
          _store_fused_tile(
              fused_tile[:acc_m],
              out_leaf_ref,
              partial_leaf_ref,
              m_start_local=m_start_local,
              m_end_local=m_end_local,
              gm_id=gm_id,
              sublane=sublane,
          )
      else:
        assert not isinstance(partial_out_ref, FusedOutRefs)
        last_row = m_end_local // sublane
        # Mask out rows that does not belong to the current group.
        iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
        mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
        acc_masked = jnp.where(mask, acc, 0)

        # If this is the first tile for grid[n_id, :, :], we initialize the
        # partial out to zeros. Otherwise, partial out from last tile of
        # grid[n_id-1, :, :] can be used and cause numeric issues.
        partial_out_zeros = jnp.zeros_like(partial_out_ref)
        prev_partial = jnp.where(
            gm_id == 0, partial_out_zeros, partial_out_ref[...]
        )

        # Write the final output to the output ref.
        tiled_out_2d_ref = tiled_out_ref.reshape(-1, tiled_out_ref.shape[-1])
        tiled_out_2d_ref[:acc_m] = acc_masked.astype(tiled_out_ref.dtype)

        # Accumulate the partial output from the previous step.
        tiled_out_ref[0] += prev_partial

        # Consider following case where size_lhs_sublane = 4, number denotes
        # group id and | denotes boundaries between sublanes:
        # | 0 0 1 2 | 2 2 2 2 | 3 3 4 4 |
        #
        # Assuming group id of current step is 1, current step will not
        # completely fill size_lhs_sublane rows and will be revisited at the
        # next step. By storing the partial rows into the partial_out_ref, the
        # next step can read them and accumulate to them. Additionally, for
        # group id of 2, since it completely fills the size_lhs_sublane rows,
        # we need to zero out partial_out_ref to avoid numeric error for
        # group 3.
        partial_out_ref[...] = jnp.where(
            m_end_local % sublane == 0,
            partial_out_zeros,
            tiled_out_ref[last_row],
        )
    else:
      acc_ref[:acc_m] = acc

  def run_matmul_step(bucket_idx: int):
    bucket_m = cfgs.tiles.bucket_base * (bucket_idx + 1)

    @jax.named_scope(f"bm{bucket_m}_first_last")
    def matmul_first_last():
      _matmul(is_first_k_step=True, is_last_k_step=True, bucket_m=bucket_m)

    @jax.named_scope(f"bm{bucket_m}_first")
    def matmul_first():
      _matmul(is_first_k_step=True, is_last_k_step=False, bucket_m=bucket_m)

    @jax.named_scope(f"bm{bucket_m}_mid")
    def matmul_mid():
      _matmul(is_first_k_step=False, is_last_k_step=False, bucket_m=bucket_m)

    @jax.named_scope(f"bm{bucket_m}_last")
    def matmul_last():
      _matmul(is_first_k_step=False, is_last_k_step=True, bucket_m=bucket_m)

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    if num_k == 1:
      matmul_first_last()
      return
    k_id = step.index[2]
    is_first_k_step = k_id == 0
    is_last_k_step = k_id == (num_k - 1)

    lax.cond(
        is_first_k_step,
        lambda: lax.cond(is_last_k_step, matmul_first_last, matmul_first),
        lambda: lax.cond(is_last_k_step, matmul_last, matmul_mid),
    )

  branches = []
  for bucket_idx in range(cfgs.tiles.tile_m // cfgs.tiles.bucket_base):
    branches.append(functools.partial(run_matmul_step, bucket_idx=bucket_idx))
  bucket_idx = select_bucket_idx(m_end_local, cfgs.tiles.bucket_base)
  lax.switch(bucket_idx, branches)


def select_bucket_idx(m_end_local: jax.Array, bucket_base: int) -> jax.Array:
  """Returns the index of the smallest bucket that covers rows [0, m_end_local).

  Bucket `i` computes `bucket_base * (i + 1)` rows, so the result is
  `ceil(m_end_local / bucket_base) - 1`.

  Args:
    m_end_local: One past the last row of the current group, relative to the
      start of the tile.
    bucket_base: Number of rows in the smallest bucket.
  """
  # m_end_local is one past the last row, so the last row is m_end_local - 1.
  # Using m_end_local directly picks one bucket too many whenever the row count
  # is a multiple of bucket_base. lax.switch clamps the index, so -1 (no rows)
  # selects the smallest bucket.
  return (m_end_local - 1) // bucket_base


def _start_m_offset(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset: jax.Array,
) -> jax.Array:
  """Returns the sum of the sizes of the groups before group_offset.

  Args:
    lhs_group_sizes_ref: The group sizes of lhs.
    group_offset: Offset of the first group to process.
  """

  @jax.named_scope("skip_group_loop")
  def skip_group_loop(lhs_group_id, start_m_offset):
    return start_m_offset + lhs_group_sizes_ref[lhs_group_id]

  return lax.fori_loop(0, group_offset, skip_group_loop, 0)


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
  """Fills the metadata for the given lhs group sizes and group offset.

  Sums the sizes of the groups before group_offset to find where the local
  groups start. Then, for each local group, determines the number of gm tiles
  that are needed to process it and fills starting and ending offset
  (gm_id_to_m_offset), and the group id (gm_id_to_group_id) for each gm tile.

  Args:
    lhs_group_sizes_ref: The group sizes of lhs.
    group_offset_ref: Offset of the first group to process.
    metadata_ref: Metadata that is used to determine the group id and m offsets
      for each gmm tile.
    cfgs: GmmConfigs.

  Returns:
      The number of gm tiles to process lhs with given group offset.
  """

  group_offset = group_offset_ref[0]
  max_num_group = group_offset + cfgs.dims.size_group
  metadata_ref.gm_id_to_m_offset[0] = 0

  @jax.named_scope("inner_tm_loop")
  def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id):
    local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
    tm_size = jnp.minimum(
        cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset
    )

    metadata_ref.gm_id_to_group_id[tm_id] = group_id

    next_m_offset = curr_m_offset + tm_size
    metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
    metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset

    return next_m_offset

  @jax.named_scope("outer_group_loop")
  def outer_group_loop(lhs_group_id, carry):
    num_gm, start_m_offset = carry

    group_id = lhs_group_id - group_offset
    group_size = lhs_group_sizes_ref[lhs_group_id]
    end_m_offset = start_m_offset + group_size

    # Assume following arguments:
    # - size_lhs_sublane & tile_m = 4
    # - group_size = 3
    # - start_m_offset = 7
    #
    # If we visualize it, it will look like this where:
    # - |: denotes boundaries between sublanes
    # - 0: denotes values for other groups
    # - 1: denotes values for the current group
    # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
    #
    # In this example, we see that we require processing 2 m tiles.
    # But, performing a naive cdiv(group_size, tile_m) will return 1.
    # Instead, adding local_offset will give us the correct value.
    local_offset = start_m_offset % cfgs.dims.size_lhs_sublane
    aligned_group_size = group_size + local_offset
    curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)

    # Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
    curr_num_gm = jnp.where(group_size > 0, curr_num_gm, 0)
    next_num_gm = num_gm + curr_num_gm

    tm_loop_fn = functools.partial(
        inner_tm_loop,
        end_m_offset=end_m_offset,
        group_id=group_id,
    )
    lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

    return next_num_gm, end_m_offset

  # Groups before group_offset get no gm tiles; they only move where the local
  # groups start. Sum their sizes in a separate loop instead of walking them
  # through outer_group_loop, which runs before the first DMA of the call.
  start_m_offset = _start_m_offset(lhs_group_sizes_ref, group_offset)
  num_gm, _ = lax.fori_loop(
      group_offset, max_num_group, outer_group_loop, (0, start_m_offset)
  )
  return num_gm


def zero_out_start(
    out_ref: jax.Array,  # [size_m, size_n]
    zero_ref: jax.Array,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    dims: Dimensions,
):
  """Zero out output rows that are not used in the computation."""

  num_lanes = pltpu.get_tpu_info().num_lanes
  assert num_lanes == zero_ref.shape[-1]
  zero_ref[...] = jnp.zeros_like(zero_ref)

  zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
  out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
  row_size = zero_dma.shape[0]

  compute_start = metadata_ref.gm_id_to_m_offset[0]
  compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

  left_zero_start = 0
  left_zero_end = compute_start // dims.size_lhs_sublane
  left_zero_size = left_zero_end - left_zero_start
  left_num_loops = pl.cdiv(left_zero_size, row_size)

  right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
  right_zero_end = out_dma.shape[0]
  right_zero_size = right_zero_end - right_zero_start
  right_num_loops = pl.cdiv(right_zero_size, row_size)

  def fill_zero(i, zero_size, *, start, end):
    dma_start = start + i * row_size
    dma_end = jnp.minimum(dma_start + row_size, end)
    dma_size = dma_end - dma_start

    # Static loop. Will be unrolled during compile time.
    for n_start in range(0, out_dma.shape[-1], num_lanes):
      n_end = n_start + num_lanes
      pltpu.make_async_copy(
          src_ref=zero_dma.at[pl.ds(0, dma_size)],
          dst_ref=out_dma.at[pl.ds(dma_start, dma_size), :, n_start:n_end],
          sem=semaphore_ref.at[0],
      ).start(priority=1)

    return zero_size + dma_size

  @jax.named_scope("left_fill_zero")
  def left_fill_zero(i, zero_size):
    return fill_zero(i, zero_size, start=left_zero_start, end=left_zero_end)

  @jax.named_scope("right_fill_zero")
  def right_fill_zero(i, zero_size):
    return fill_zero(i, zero_size, start=right_zero_start, end=right_zero_end)

  zero_size = lax.fori_loop(0, left_num_loops, left_fill_zero, 0)
  zero_size = lax.fori_loop(0, right_num_loops, right_fill_zero, zero_size)
  return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
  out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
  pltpu.make_async_copy(
      src_ref=out_dma.at[pl.ds(0, zero_size)],
      dst_ref=out_dma.at[pl.ds(0, zero_size)],
      sem=semaphore_ref.at[0],
  ).wait()


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: LhsRef[jax.Array] | FusedLhsRef[jax.Array],
    rhs_ref: WeightsRef | PrologueWeightsRef[jax.Array],
    out_fusion_input_refs: OutFusionInputRefs,
    # Out
    out_ref: jax.Array | FusedOutRefs[jax.Array],  # [size_m, size_n]
    # Scratch memory
    partial_out_ref: jax.Array | FusedOutRefs[jax.Array],
    # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | FusedOutRefs[jax.Array] | None,
    # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | FusedOutRefs[jax.Array] | None,  # [1]
    *,
    cfgs: GmmConfigs,
    spec_transform_fn: GmmSpecTransformFn | None = None,
):
  """Entry point for GMM kernel.

  Computes metadata to determine which rows of lhs needs processing and how
  they will be tiled. And then, invoke inner kernel using metadata.

  Uses the following notation:
  - g: rhs group dimension
  - m: Batch dimension
  - gm: Batch tiling dimension. Aligned to size_lhs_sublane and has tile size
    of tile_m. Skips over empty groups and accounts for revisited tiles.
  - k: in dimension
  - n: out dimension

  Args:
    lhs_group_sizes_ref: Reference to the group sizes of lhs.
    group_offset_ref: Reference to the group offset.
    lhs_ref: Reference to the lhs (or prologue-fused lhs refs).
    rhs_ref: Reference to the rhs (or prologue-fused rhs refs).
    out_fusion_input_refs: References to HBM arrays closed over by the output
      fusion, or `()` when unfused.
    out_ref: Reference to the out.
    partial_out_ref: Reference to the partial output.
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    zero_ref: Scratch memory for storing zero values used in initialization.
    semaphore_ref: Semaphore for zero initialization DMAs.
    cfgs: GmmConfigs.
    spec_transform_fn: Optional callback transforming BlockSpecs and
      pulled/pushed fusion functions when running under `@op_fusion.fuse`.
  """
  num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
  num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)
  out_ref = _map_out(pad_lanes, out_ref)

  if cfgs.rhs_cfgs.should_unpack:
    assert isinstance(rhs_ref, WeightsRef)
    rhs_weight = rhs_ref.weight.bitcast(cfgs.rhs_cfgs.quant_dtype)
    rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)

  # Fill metadata buffer and return number of group & m interations.
  num_gm = fill_metadata(
      lhs_group_sizes_ref,
      group_offset_ref,
      metadata_ref,
      cfgs=cfgs,
  )

  if cfgs.zero_init:
    assert zero_ref is not None and semaphore_ref is not None
    zero_sizes = [
        zero_out_start(ref, zero, sem, metadata_ref, num_gm, dims=cfgs.dims)
        for ref, zero, sem in zip(
            _maybe_flatten_fused_out_refs(out_ref),
            _maybe_flatten_fused_out_refs(zero_ref),
            _maybe_flatten_fused_out_refs(semaphore_ref),
            strict=True,
        )
    ]

  (lhs_spec, rhs_spec, partial_sum_spec), out_spec = generate_block_specs(
      metadata_ref, cfgs, num_gm=num_gm
  )
  if spec_transform_fn is not None:
    (
        lhs_in,
        out_in,
        lhs_spec,
        rhs_spec,
        out_fusion_input_specs,
        out_spec,
        pulled_lhs_fn,
        pulled_rhs_fn,
        pulled_out_fn,
    ) = spec_transform_fn(
        lhs_ref=lhs_ref,
        out_ref=out_ref,
        lhs_spec=lhs_spec,
        rhs_spec=rhs_spec,
        out_spec=out_spec,
        cfgs=cfgs,
    )
  else:
    assert isinstance(lhs_ref, LhsRef)
    assert not isinstance(out_ref, FusedOutRefs)
    pulled_lhs_fn = pulled_rhs_fn = pulled_out_fn = None
    out_fusion_input_specs: OutFusionInputSpecs = ()
    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed. The lhs quant scale
    # (when present) is small and statically tiled, so it is passed through
    # as-is.
    lhs_value_in = lhs_ref.value.reshape(
        -1, cfgs.dims.size_lhs_sublane, lhs_ref.value.shape[-1]
    )
    lhs_scale_in = lhs_ref.scale
    if lhs_scale_in is not None and cfgs.lhs_cfgs.has_subchannel_lhs_scale:
      lhs_scale_in = lhs_scale_in.reshape(
          lhs_scale_in.shape[0],
          -1,
          cfgs.dims.size_lhs_sublane,
          lhs_scale_in.shape[-1],
      )
    lhs_in = LhsRef(value=lhs_value_in, scale=lhs_scale_in)
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])

  if cfgs.fuse_act is not None:
    assert isinstance(rhs_ref, WeightsRef)
    assert isinstance(rhs_spec, WeightsRef)
    rhs_up_weight = (
        rhs_ref.weight.at[:, cfgs.out_size_n :, :]
        if cfgs.transpose_rhs
        else rhs_ref.weight.at[..., cfgs.out_size_n :]
    )
    rhs_up_scale = (
        None
        if rhs_ref.scale is None
        else rhs_ref.scale.at[..., cfgs.out_size_n :]
    )
    rhs_up_bias = (
        None
        if rhs_ref.bias is None
        else rhs_ref.bias.at[..., cfgs.out_size_n :]
    )
    rhs_up_ref = WeightsRef(
        weight=rhs_up_weight, scale=rhs_up_scale, bias=rhs_up_bias
    )
    rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)  # pyrefly: ignore[bad-assignment]

    rhs_spec = FusedWeightsRef(
        gate=rhs_spec,
        up=rhs_spec,
    )

  # Partition output tiles across TCs in MegaCore mode over both parallel
  # dimensions.
  # TODO: Revert temporary fallback to unblock vmap on older JAX.
  # DO NOT EDIT THIS BLOCK: This path is a temporary fallback to unblock
  # until Tokamax updates its JAX version.
  core_axis_name = None if config.disable_multi_core_mode.value else "core"
  dimension_semantics = (
      None
      if config.disable_multi_core_mode.value
      else (pltpu.PARALLEL, pltpu.ARBITRARY, pltpu.ARBITRARY)
  )
  pipeline_fn = pltpu.emit_pipeline(
      functools.partial(
          inner_kernel,
          cfgs=cfgs,
          lhs_fn=pulled_lhs_fn,
          rhs_fn=pulled_rhs_fn,
          out_fn=pulled_out_fn,
      ),
      grid=(num_n, num_gm, num_k),
      in_specs=(lhs_spec, rhs_spec, partial_sum_spec, out_fusion_input_specs),
      out_specs=out_spec,
      core_axis_name=core_axis_name,
      dimension_semantics=dimension_semantics,
      _explicit_indices=True,
  )

  # With a partial sum, `out_ref` is initialized with it and accumulated into in
  # place.
  partial_sum_in = out_in if cfgs.has_partial_sum else None
  scratches = [partial_out_ref, acc_ref, metadata_ref]
  pipeline_fn(
      lhs_in,
      rhs_ref,
      partial_sum_in,
      out_fusion_input_refs,
      out_in,
      scratches=scratches,
  )

  if cfgs.zero_init:
    assert semaphore_ref is not None
    for ref, sem, z_size in zip(
        _maybe_flatten_fused_out_refs(out_ref),
        _maybe_flatten_fused_out_refs(semaphore_ref),
        zero_sizes,  # pyrefly: ignore[unbound-name]
        strict=True,
    ):
      zero_out_end(ref, sem, z_size, dims=cfgs.dims)


def calculate_tiling_from_request(req: TilingRequest) -> TileSizes:
  """Default `TileFn` for `gmm_v2`: calls `calculate_tiling` with `req`."""
  # Reserve 28% VMEM headroom for Mosaic TPU compiler scratch, VREG spills, and
  # MXU alignment padding inside `CompilerParams(vmem_limit_bytes=...)`, while
  # keeping `calculate_tiling()`'s direct analytical budget contract exact.
  return calculate_tiling(
      req.dims,
      req.lhs_cfgs,
      req.rhs_cfgs,
      int(req.vmem_limit_bytes * 0.72),
      req.fuse_act,
      req.has_partial_sum,
      req.is_out_fused,
  )


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    has_partial_sum: bool = False,
    is_out_fused: bool = False,
) -> TileSizes:
  """Calculate optimal tile sizes for GMM kernel."""

  lhs_dtype = lhs_cfgs.dtype
  rhs_dtype = rhs_cfgs.quant_dtype or rhs_cfgs.dtype

  lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
  rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)

  tpu_info = pltpu.get_tpu_info()

  # When using bf16 for lhs and rhs, 128 is the largest tile_m value that is
  # safe to use for most scenarios. But if lower bitwidth is used, we need
  # to tweak tile_m to account for using faster hardware unit.
  gen = getattr(tpu_info, "generation", None)
  tpu_generation = gen if type(gen) is int else 0
  if tpu_generation >= 8:
    bf16_bf16_tile_m = 256
  else:
    bf16_bf16_tile_m = 256 if rhs_cfgs.is_transposed else 128
  rhs_mod = min(pl.cdiv(16, rhs_bits), 2)
  tile_m = bf16_bf16_tile_m // rhs_mod
  if lhs_cfgs.should_quantize:
    tile_m *= 2
  tile_m = min(tile_m, dims.size_m)

  # To avoid stalling MXU, we add some buffer room where tile_n cannot go
  # smaller than 2x of mxu_column_size.
  tile_n_limit = tpu_info.mxu_column_size * 2
  tile_n_limit = min(tile_n_limit, dims.size_n)

  size_n_per_rhs = dims.size_n
  fuse_act_factor = 1
  if fuse_act is not None:
    # When computing activation function, rhs is concatenated along dim n.
    fuse_act_factor = 2
    size_n_per_rhs //= fuse_act_factor
    tile_n_limit //= fuse_act_factor

  def _is_tile_k_quant_block_compatible(tk: int) -> bool:
    if rhs_cfgs.quant_block_size is None:
      return True
    if (
        tk % rhs_cfgs.quant_block_size != 0
        and rhs_cfgs.quant_block_size % tk != 0
    ):
      return False
    return True

  # Initialize tile_k and tile_n to their maximum valid values.
  num_k_tiles = num_n_tiles = 1
  num_lanes = pltpu.get_tpu_info().num_lanes
  tile_k = align_to(dims.size_k, num_lanes)
  tile_n = align_to(size_n_per_rhs, num_lanes)

  def _gmm_vmem_estimate(
      tm: int, tn: int, tk: int, lhs_buffer_count: int = 2
  ) -> int:
    # 1. LHS tile (double- or triple-buffered HBM load)
    lhs_tile_bytes = lhs_bits // 8
    lhs_vmem = lhs_buffer_count * tm * tk * lhs_tile_bytes
    # If LHS is quantized on-the-fly, we need an extra single-buffered cast
    # buffer in VMEM.
    if lhs_cfgs.should_quantize:
      lhs_quant_bits = jax.dtypes.itemsize_bits(lhs_cfgs.quant_dtype)  # pyrefly: ignore[bad-argument-type]
      lhs_vmem += tm * tk * (lhs_quant_bits // 8)
    if lhs_cfgs.has_subchannel_lhs_scale and lhs_cfgs.quant_block_size is not None:
      num_lhs_sub = pl.cdiv(tk, lhs_cfgs.quant_block_size)
      lhs_vmem += 2 * tm * num_lhs_sub * num_lanes * 4

    # 2. RHS tile (triple-buffered, includes scale and bias if present)
    # If fuse_act is enabled, we have both gate and up weights,
    # so RHS memory is doubled.
    rhs_weight_vmem = (
        (tk // 2) * tn
        if rhs_cfgs.should_nibble_unpack
        else tk * tn * rhs_bits // 8
    )
    rhs_scale_vmem = 0
    if rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
      num_quant_blocks_per_tile_k = pl.cdiv(tk, rhs_cfgs.quant_block_size)
      rhs_scale_vmem = num_quant_blocks_per_tile_k * tn * 4
    rhs_bias_vmem = 0
    if rhs_cfgs.has_bias:
      rhs_bias_vmem = tn * 4
    rhs_vmem = fuse_act_factor * (
        3 * rhs_weight_vmem + 2 * rhs_scale_vmem + 2 * rhs_bias_vmem
    )

    # 3. Accumulator
    acc_cols = fuse_act_factor * tn
    acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
    acc_vmem = tm * acc_cols * acc_dtype_bytes

    # 4. Output tile (double-buffered) and partial sum tile (double-buffered)
    # TODO: Account for multiple fused outputs (and their dtypes /
    # epilogue side inputs) when estimating output VMEM.
    out_dtype_bytes = jax.dtypes.itemsize_bits(lhs_cfgs.dtype) // 8
    out_vmem = 2 * tm * tn * out_dtype_bytes
    partial_sum_vmem = 2 * tm * tn * out_dtype_bytes if has_partial_sum else 0

    # 5. Live multi-K accumulator temporary (coexists with acc_ref when tk < K)
    # and sub-MXU N-strip dequant buffer.
    live_acc_vmem = tm * acc_cols * 4 if tk < dims.size_k else 0
    effective_pre_dequant = (
        rhs_cfgs.should_dequantize_before_matmul
        and not lhs_cfgs.has_subchannel_lhs_scale
        and not rhs_cfgs.should_nibble_unpack
    )
    dequant_strip_vmem = (
        tk * min(tn, tpu_info.mxu_column_size) * (lhs_bits // 8)
        if effective_pre_dequant
        else 0
    )
    return (
        lhs_vmem
        + rhs_vmem
        + acc_vmem
        + live_acc_vmem
        + out_vmem
        + partial_sum_vmem
        + dequant_strip_vmem
    )

  # Cap tile_n for heavy blockwise/nibble-quantized paths (1024 on v5e mxu=128,
  # 2048 on v6e mxu=256) to avoid N=2048 IMEM spills on v5e.
  heavy_subblock = (
      lhs_cfgs.has_subchannel_lhs_scale
      or (
          lhs_cfgs.should_quantize
          and lhs_cfgs.quant_block_size is not None
          and rhs_cfgs.quant_block_size is not None
          and lhs_cfgs.quant_block_size <= rhs_cfgs.quant_block_size
      )
      or (rhs_cfgs.should_nibble_unpack and lhs_cfgs.should_quantize)
  )
  max_heavy_tile_n = 8 * tpu_info.mxu_column_size
  if heavy_subblock and tile_n > max_heavy_tile_n:
    while tile_n > max_heavy_tile_n and tile_n > tile_n_limit:
      num_n_tiles += 1
      tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

  # Multiple k tiles will introduce accumulation overhead. Thus, we first try
  # to fit the tensors into vmem by only adjusting tile_n.

  # Decrease tile_n until total memory fits in vmem limit.
  while (
      _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
      and tile_n > tile_n_limit
  ):
    num_n_tiles += 1
    tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

  # If we overshot the floor, step back up to the limit.
  if tile_n < tile_n_limit:
    num_n_tiles -= 1
    tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

  # In MegaCore mode only the n grid dimension is split across TensorCores (see
  # `kernel_main`), so use a multiple of `num_cores` n tiles to keep every core
  # busy. Fused outputs require exact `tile_n` divisibility (see `gmm_fuser`).
  num_cores = get_num_cores(tpu_info)
  if num_cores > 1 and num_n_tiles % num_cores:
    split = split_for_cores(
        size_n_per_rhs,
        num_n_tiles,
        num_cores,
        num_lanes,
        tile_n_limit,
        allow_padding=not is_out_fused,
    )
    if split is not None:
      num_n_tiles, tile_n = split

  # Cap the number of unrolled quant sub-blocks per K tile to prevent Mosaic
  # compile-time blowup and TPU IMEM thrashing on deep K shapes (e.g. K=7168,
  # bs=128). Pre-matmul N-strip dequant emits ONE fused tile_k dot per strip
  # (no per-subblock matmul unrolling), so do not artificially split tile_k.
  is_pre_dequant_only = (
      rhs_cfgs.should_dequantize_before_matmul
      and not lhs_cfgs.has_subchannel_lhs_scale
      and not rhs_cfgs.should_nibble_unpack
  )

  def _exceeds_subblock_cap(tk: int) -> bool:
    if not rhs_cfgs.has_scale or rhs_cfgs.quant_block_size is None:
      return False
    if is_pre_dequant_only:
      return False
    n_sub = pl.cdiv(tk, rhs_cfgs.quant_block_size)
    limit = 8 if (heavy_subblock or tk < dims.size_k) else 32
    return n_sub > limit

  # If memory is STILL exceeded (or sub-block unroll cap hit), decrease tile_k.
  if (
      _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
      or _exceeds_subblock_cap(tile_k)
  ):
    # Decrease tile_k until total memory fits in vmem limit and tile_k is valid.
    while (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
        or _exceeds_subblock_cap(tile_k)
        or not _is_tile_k_quant_block_compatible(tile_k)
    ) and tile_k > num_lanes:
      num_k_tiles += 1
      tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

  if (
      rhs_cfgs.has_scale
      and rhs_cfgs.quant_block_size is not None
      and not _is_tile_k_quant_block_compatible(tile_k)
  ):
    tile_k = rhs_cfgs.quant_block_size

  if tile_n == 0 or tile_k == 0:
    final_estimate = _gmm_vmem_estimate(tile_m, tile_n, tile_k)
    raise ValueError(
        f"Could not find valid tile sizes for {dims=} and"
        f" {final_estimate=} (limit: {vmem_limit_bytes})."
    )

  # TODO: max number of bucket was choosen empiirically.
  # Revisit the value to be based on number of instruction memory size.
  # Each bucket adds a fully unrolled copy of the matmul body. On TPU8, the
  # larger VMEM allows tiles big enough that 3+ buckets can exceed instruction
  # memory, which can make the kernel >2x slower, so use fewer buckets there.
  num_q_subblocks = (
      pl.cdiv(tile_k, rhs_cfgs.quant_block_size)
      if (rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None)
      else 1
  )
  # On multi-K or fine-grained dynamic-LHS blockwise kernels (>= 4 post-matmul
  # sub-blocks per tile), capping to 2 M-buckets prevents TPU IMEM thrashing.
  is_multi_k = tile_k < dims.size_k
  has_post_subblocks = (not is_pre_dequant_only) and num_q_subblocks >= 4
  fine_lhs_quant_final = (
      lhs_cfgs.should_quantize
      and lhs_cfgs.quant_block_size is not None
      and rhs_cfgs.quant_block_size is not None
      and lhs_cfgs.quant_block_size <= rhs_cfgs.quant_block_size
  )
  max_num_buckets = (
      2
      if (
          tpu_generation >= 8
          or (is_multi_k and has_post_subblocks)
          or (fine_lhs_quant_final and has_post_subblocks)
      )
      else 4
  )
  bucket_base = tile_m
  # For transposed RHS (dlhs), cap tile_m at the average group size so tiles do
  # not pad and XLU-transpose rows past typical group boundaries. Keep full
  # bucket growth for non-transposed forward calls, where larger tile_m avoids
  # re-streaming hot expert weights under skewed routing.
  num_groups = max(1, dims.size_group, dims.size_lhs_group)
  max_tile_m = (
      min(dims.size_m, max(bucket_base, dims.size_m // num_groups))
      if rhs_cfgs.is_transposed
      else dims.size_m
  )
  for _ in range(1, max_num_buckets):
    new_tile_m = tile_m + bucket_base
    if new_tile_m > max_tile_m:
      break
    if _gmm_vmem_estimate(new_tile_m, tile_n, tile_k) > vmem_limit_bytes:
      break
    tile_m = new_tile_m

  # Up to this point, we have found tile_m, tile_n, tile_k for
  # lhs_buffer_count == 2. So it's guaranteed the for loop below can find an
  # available lhs_buffer_count.
  max_lhs_buffers = 4 if tpu_generation >= 8 else 3
  lhs_buffer_count = 2
  for count in range(max_lhs_buffers, 2, -1):
    if (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k, lhs_buffer_count=count)
        <= vmem_limit_bytes
    ):
      lhs_buffer_count = count
      break

  return TileSizes(
      tile_m=tile_m,
      tile_k=tile_k,
      tile_n=tile_n,
      bucket_base=bucket_base,
      lhs_buffer_count=lhs_buffer_count,
  )


def is_manually_cast_matmul_dtype_combo(
    lhs_dtype: jax.typing.DTypeLike, rhs_dtype: jax.typing.DTypeLike
) -> bool:
  """Some dtype combos are not implicitly supported/promoted by JAX but we support them in the kernel through explicit casting."""
  manual_cast_dtype_combo = {
      # (lhs_dtype, rhs_dtype)
      (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.int4)),
      (jnp.dtype(jnp.float8_e5m2), jnp.dtype(jnp.int4)),
      (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float4_e2m1fn)),
      (jnp.dtype(jnp.float8_e5m2), jnp.dtype(jnp.float4_e2m1fn)),
      (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.bfloat16)),
      (jnp.dtype(jnp.float8_e5m2), jnp.dtype(jnp.bfloat16)),
  }
  return (jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)) in manual_cast_dtype_combo


def normalize_group_offset(group_offset: jax.Array | int | None) -> jax.Array:
  """Returns `group_offset` with `None` and scalars converted to `int32[1]`."""
  if group_offset is None:
    return jnp.array([0], dtype=jnp.int32)
  if isinstance(group_offset, int) or jnp.isscalar(group_offset):
    # Also accept a Python int or 0-d array (e.g. under `jax.disable_jit()`,
    # where it is not traced).
    return jnp.asarray(group_offset, dtype=jnp.int32).reshape((1,))
  return group_offset


def validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    partial_sum: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    fuse_act: str | None = None,
    maybe_quantize_lhs: bool = True,
    lhs_scale: jax.Array | None = None,
    transpose_rhs: bool = False,
    lhs_quant_dtype: jnp.dtype | None = None,
    packing_factor: int = 1,
    out_dtype: jnp.dtype | None = None,
) -> Dimensions:
  """Validates the inputs for the GMM kernel."""

  size_m, size_k = lhs.shape
  if len(rhs.shape) != 3:
    raise ValueError(f"rhs must be 3D, got shape {rhs.shape}.")
  size_group = rhs.shape[0]
  size_n = rhs.shape[1] if transpose_rhs else rhs.shape[2]
  size_lhs_group = group_sizes.shape[0]

  assert size_group <= size_lhs_group
  if transpose_rhs:
    if packing_factor > 1 or jax.dtypes.itemsize_bits(rhs.dtype) < 8:
      raise ValueError(
          "transpose_rhs is not supported for sub-byte rhs dtypes."
      )
    expected_rhs_shape = (size_group, size_n, size_k)
    if rhs.shape != expected_rhs_shape:
      raise ValueError(
          f"rhs shape mismatch for transpose_rhs=True: got {rhs.shape},"
          f" expected {expected_rhs_shape}."
      )
  elif size_k % packing_factor != 0 or rhs.shape != (
      size_group,
      size_k // packing_factor,
      size_n,
  ):
    raise ValueError(
        f"rhs shape mismatch: got {rhs.shape}, expected"
        f" ({size_group}, {size_k // packing_factor}, {size_n})"
        f" (with size_k={size_k}, packing_factor={packing_factor})."
    )
  if rhs_bias is not None:
    assert rhs_bias.shape == (size_group, 1, size_n)
  if partial_sum is not None:
    if fuse_act is not None:
      raise NotImplementedError("partial_sum does not support fuse_act.")
    assert partial_sum.shape == (size_m, size_n), (
        f"partial_sum shape {partial_sum.shape}. Expecting ({size_m},"
        f" {size_n})"
    )
    expected_dtype = lhs.dtype if out_dtype is None else jnp.dtype(out_dtype)
    if partial_sum.dtype != expected_dtype:
      raise ValueError(
          f"partial_sum dtype ({partial_sum.dtype}) must match output dtype"
          f" ({expected_dtype})."
      )
  if rhs_scale is not None:
    num_quant_blocks = rhs_scale.shape[1]
    assert rhs_scale.shape == (size_group, num_quant_blocks, 1, size_n), (
        f"rhs_scale shape {rhs_scale.shape}. Expecting ({size_group},"
        f" {num_quant_blocks}, 1, {size_n})"
    )
    assert size_k % num_quant_blocks == 0

  if lhs_scale is not None:
    is_per_tensor = lhs_scale.shape == (1, 1)
    is_subchannel = (
        not maybe_quantize_lhs
        and lhs_scale.ndim == 2
        and lhs_scale.shape[0] == size_m
        and size_k % lhs_scale.shape[1] == 0
    )
    assert is_per_tensor or is_subchannel, (
        "lhs_scale must be per-tensor (1, 1) or pre-quantized sub-channel "
        f"({size_m}, num_k_blocks) dividing size_k={size_k}, got "
        f"{lhs_scale.shape}."
    )

  assert group_offset.shape == (1,)

  if lhs_quant_dtype is not None:
    if not maybe_quantize_lhs:
      raise ValueError(
          "lhs_quant_dtype cannot be set when maybe_quantize_lhs is False."
      )
    tpu_info = pltpu.get_tpu_info()
    if not tpu_info.is_matmul_supported(
        lhs_quant_dtype, rhs.dtype
    ) and not is_manually_cast_matmul_dtype_combo(lhs_quant_dtype, rhs.dtype):
      raise ValueError(
          f"lhs_quant_dtype ({lhs_quant_dtype}) and rhs dtype ({rhs.dtype}) "
          "are not a supported combination."
      )

  size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
  if fuse_act is not None:
    num_lanes = pltpu.get_tpu_info().num_lanes
    if size_n % (2 * num_lanes) != 0:
      raise ValueError(
          f"{size_n=} should be divisible by 2 * num_lanes when fuse_act is "
          "enabled since we need to split n dimension for gate and up."
      )

  return Dimensions(
      size_m=size_m,
      size_k=size_k,
      size_n=size_n,
      size_group=size_group,
      size_lhs_group=size_lhs_group,
      size_lhs_sublane=size_lhs_sublane,
  )


def get_cost_estimate(cfgs: GmmConfigs):
  """Returns the cost estimate for the GMM kernel."""

  dims = cfgs.dims
  lhs_dtype = cfgs.lhs_cfgs.quant_dtype or cfgs.lhs_cfgs.dtype
  rhs_dtype = cfgs.rhs_cfgs.quant_dtype or cfgs.rhs_cfgs.dtype

  # We use bits for rhs since it could sub-byte dtype like int4.
  rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
  fp32_bytes = jnp.dtype(jnp.float32).itemsize

  # TODO: Add compute flops for quant, dequant, and bias.
  flops = 2 * dims.size_m * dims.size_k * dims.size_n

  lhs_bytes = dims.size_m * dims.size_k * jnp.dtype(lhs_dtype).itemsize

  rhs_size = dims.size_group * dims.size_k * dims.size_n
  rhs_bytes = rhs_size * rhs_bits // 8
  if cfgs.rhs_cfgs.has_scale:
    num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]
    rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * fp32_bytes
  if cfgs.rhs_cfgs.has_bias:
    rhs_bytes += dims.size_group * dims.size_n * fp32_bytes

  out_bytes = dims.size_m * cfgs.out_size_n * cfgs.out_dtype.itemsize

  total_bytes = lhs_bytes + rhs_bytes + out_bytes

  return pl.CostEstimate(
      flops=flops,
      bytes_accessed=total_bytes,
      transcendentals=0,
  )


def get_scope_name(cfgs: GmmConfigs) -> str:
  """Returns the profiling scope/kernel name for a `GmmConfigs` instance."""
  dims = cfgs.dims
  tiles = cfgs.tiles
  scope_name = (
      f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}"
      f"-act_{cfgs.fuse_act}-n_{dims.size_n}"
      f"-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
  )
  if cfgs.transpose_rhs:
    scope_name += "-transpose_rhs"
  scope_name += f"-rhsbuf_{cfgs.tiles.rhs_buffer_count}"
  return scope_name


def make_gmm_configs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    partial_sum: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    tile_info: TileSizes | TileFn,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    fuse_act: str | None = None,
    lhs_scale: jax.Array | None = None,
    transpose_rhs: bool = False,
    lhs_quant_dtype: jnp.dtype | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    lhs_quant_block_size: int = 512,
    is_out_fused: bool = False,
):
  """Fills the GMM config for the GMM kernel."""
  packing_factor = get_packing_factor(rhs.dtype, rhs_quant_dtype)

  dims = validate_inputs(
      lhs,
      rhs,
      rhs_scale,
      rhs_bias,
      partial_sum,
      group_sizes,
      group_offset,
      fuse_act,
      maybe_quantize_lhs,
      lhs_scale,
      transpose_rhs=transpose_rhs,
      lhs_quant_dtype=lhs_quant_dtype,
      packing_factor=packing_factor,
      out_dtype=out_dtype,
  )

  if rhs_scale is not None:
    has_scale = True
    rhs_quant_dtype = rhs_quant_dtype or rhs.dtype
    num_blocks = rhs_scale.shape[1]
    block_size = dims.size_k // num_blocks
  else:
    has_scale = False
    block_size = dims.size_k

  rhs_cfgs = InputConfigs(
      quant_dtype=rhs_quant_dtype,
      quant_block_size=block_size,
      dtype=rhs.dtype,
      has_bias=rhs_bias is not None,
      has_scale=has_scale,
      is_transposed=transpose_rhs,
  )

  is_subchannel_lhs_scale = (
      lhs_scale is not None
      and not maybe_quantize_lhs
      and lhs_scale.shape != (1, 1)
  )
  if (
      rhs_cfgs.should_dequantize_before_matmul
      and jnp.issubdtype(lhs.dtype, jnp.integer)
      and not is_subchannel_lhs_scale
  ):
    raise ValueError(
        "Pre-matmul rhs dequantization"
        f" (quant_block_size={rhs_cfgs.quant_block_size} <"
        f" mxu_column_size={pltpu.get_tpu_info().mxu_column_size}) casts rhs"
        f" scales to lhs.dtype ({lhs.dtype}), which is not supported for"
        " integer lhs dtypes."
    )

  lhs_q_dtype = None
  if maybe_quantize_lhs and (
      rhs_cfgs.should_dequantize_after_matmul
      or rhs_cfgs.should_nibble_unpack
  ):
    if lhs_quant_dtype is not None:
      lhs_q_dtype = lhs_quant_dtype
    else:
      # Choose lhs quantization dtype based on TPU hardware support
      # only if lhs_quant_dtype is not provided.
      assert rhs_quant_dtype is not None
      is_rhs_float = jnp.issubdtype(rhs_quant_dtype, jnp.floating)
      tpu_info = pltpu.get_tpu_info()
      # Check if there is hardware compute support for rhs dtype group.
      if tpu_info.fp8_ops_per_second > 0:
        # Special handling for 4-bit integer rhs as it can be converted to fp8
        # without a numeric issues. Note that this is not the case for 4-bit
        # floating rhs as conversion to int8 will cause numeric issues.
        # see is_manually_cast_matmul_dtype_combo()
        is_rhs_4bits = jax.dtypes.itemsize_bits(rhs_quant_dtype) == 4
        if is_rhs_float or is_rhs_4bits:
          lhs_q_dtype = jnp.float8_e4m3fn.dtype
      if tpu_info.int8_ops_per_second > 0:
        if not is_rhs_float:
          lhs_q_dtype = jnp.int8.dtype

  if lhs_scale is not None and maybe_quantize_lhs:
    assert lhs_q_dtype is not None, (
        "lhs_scale requires lhs quantization to engage, but no lhs quant "
        "dtype was selected. Ensure rhs is quantized and the hardware supports "
        "fp8/int8 matmul."
    )
  has_lhs_scale = lhs_scale is not None

  resolved_lhs_qbs = (
      dims.size_k // lhs_scale.shape[1]
      if is_subchannel_lhs_scale
      else (lhs_quant_block_size if lhs_q_dtype is not None else None)
  )
  lhs_cfgs = InputConfigs(
      quant_dtype=lhs_q_dtype,
      quant_block_size=resolved_lhs_qbs,
      dtype=lhs.dtype,
      has_scale=has_lhs_scale,
  )

  if out_dtype is None:
    out_dtype = lhs.dtype

  if acc_dtype is None:
    if lhs_cfgs.quant_dtype is None:
      acc_dtype = jnp.float32.dtype
    else:
      # Input quantization requires elementwise ops which can put pressure on
      # VPUs. Using faster bf16 hardware during accumulation can help offset the
      # pressure.
      acc_dtype = jnp.bfloat16.dtype

  if isinstance(tile_info, TileSizes):
    tiles = tile_info
  else:
    tiles = tile_info(
        TilingRequest(
            dims=dims,
            lhs_cfgs=lhs_cfgs,
            rhs_cfgs=rhs_cfgs,
            # pyrefly: ignore[bad-argument-type]
            vmem_limit_bytes=vmem_limit_bytes,
            fuse_act=fuse_act,
            has_partial_sum=partial_sum is not None,
            is_out_fused=is_out_fused,
        )
    )

  return GmmConfigs(
      dims=dims,
      tiles=tiles,
      lhs_cfgs=lhs_cfgs,
      rhs_cfgs=rhs_cfgs,
      out_dtype=jnp.dtype(out_dtype),
      acc_dtype=jnp.dtype(acc_dtype),
      zero_init=zero_initialize,
      fuse_act=fuse_act,
      transpose_rhs=transpose_rhs,
      has_partial_sum=partial_sum is not None,
  )


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
  cfgs_dict = dataclasses.asdict(cfgs)
  ret = {}
  for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
    key = jax.tree_util.keystr(path, simple=True, separator=".")
    if not isinstance(val, str | int | float):
      val = str(val)
    ret[key] = val
  return ret


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "lhs_quant_dtype",
        "rhs_quant_dtype",
        "lhs_quant_block_size",
        "zero_initialize",
        "fuse_act",
        "transpose_rhs",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n] (or [size_group, size_n, size_k] if transpose_rhs)
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | int | None = None,  # int32[1]
    lhs_scale: jax.Array | None = None,  # [1, 1] (per-tensor)
    partial_sum: jax.Array | None = None,  # [size_m, size_n]
    *,
    tile_info: TileSizes | TileFn = calculate_tiling_from_request,
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    lhs_quant_dtype: jnp.dtype | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    lhs_quant_block_size: int = 512,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    transpose_rhs: bool = False,
    fusion_spec: GmmFusionSpecProtocol | None = None,
) -> jax.Array:
  """GMM kernel implemented with emit_pipeline.

  Dynamically calculate offset lhs/out tiles to reduce redundant computations.
  Additionally, it adjusts dma size based on number of valid rows and utilize
  triple buffering on weights to better utilize memory.

  Args:
    lhs: lhs with shape [size_m, size_k].
    rhs: rhs with shape [size_group, size_k, size_n] (or [size_group, size_n,
      size_k] if transpose_rhs) if native else [size_group, size_k // 8, size_n]
      if packed.
    group_sizes: The group sizes of lhs rows of shape [size_lhs_group,].
    rhs_scale: The rhs scale of shape [size_group, num_blocks, 1, out_size].
    rhs_bias: The rhs bias of shape [size_group, 1, out_size].
    group_offset: Optional. The group offset of shape [1,].
    lhs_scale: Optional per-tensor `[1, 1]` scale. When `maybe_quantize_lhs`
      quantizes an unquantized `lhs`, `lhs_scale` calibrates `lhs` and scales
      the matmul output back. When `maybe_quantize_lhs=False`, `lhs_scale` is
      applied directly to the matmul output before `rhs_bias` / `partial_sum`.
    partial_sum: Optional. Partial sums of shape [size_m, size_n], added to the
      matmul result inside the kernel (after rhs_bias). This avoids a separate
      HBM round-trip when a GMM is accumulated in chunks, e.g. along k. Must
      have the output dtype; the output is written in place over this buffer.
      Not supported together with fuse_act.
    lhs_quant_dtype: Optional jnp.dtype to use for quantizing lhs
    rhs_quant_dtype: Optional jnp.dtype to use for quantizing rhs
    tile_info: The tile sizes, or a function that takes a `TilingRequest` and
      returns them.
    vmem_limit_bytes: Optional vmem limit in bytes.
    precision: Unused. Exists for compatibility reasons.
    preferred_element_type: Optional jnp.dtype for the output matrix.
    acc_dtype: Optional jnp.dtype for the accumulator.
    maybe_quantize_lhs: Quantize lhs if set to True and rhs is quantized.
    zero_initialize: Whether to initialize unvisited output elements to zero.
    fuse_act: Activation function to fuse with GMM, None if no fusion.
    transpose_rhs: Whether to transpose rhs in-core without HBM transposition.
    fusion_spec: Optional `GmmFusionSpec` describing fused prologue/epilogue
      functions when invoked via `@op.fuse`.

  Returns:
    Output of shape [size_m, size_n].
  """

  del precision

  # The kernel reshapes lhs by its sublane block, so pad the rows up to it.
  # The extra rows sit past every group, so they add no work, and they are
  # sliced back off the output below.
  size_m = lhs.shape[0]
  size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
  padded_size_m = align_to(size_m, size_lhs_sublane)
  if padded_size_m != size_m:
    if fusion_spec is not None and (
        fusion_spec.is_lhs_fused or fusion_spec.is_out_fused
    ):
      raise NotImplementedError(
          f"Fused lhs/out in gmm_v2 requires size_m ({size_m}) to be aligned"
          f" to size_lhs_sublane ({size_lhs_sublane})."
      )
    lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
    if (
        lhs_scale is not None
        and not maybe_quantize_lhs
        and lhs_scale.ndim == 2
        and lhs_scale.shape[0] == size_m
        and lhs_scale.shape != (1, 1)
    ):
      lhs_scale = jnp.pad(lhs_scale, ((0, padded_size_m - size_m), (0, 0)))
    if partial_sum is not None:
      partial_sum = jnp.pad(
          partial_sum, ((0, padded_size_m - size_m), (0, 0))
      )

  group_offset = normalize_group_offset(group_offset)

  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

  cfgs = make_gmm_configs(
      lhs,
      rhs,
      rhs_scale,
      rhs_bias,
      partial_sum,
      group_sizes,
      group_offset,
      tile_info=tile_info,
      vmem_limit_bytes=vmem_limit_bytes,
      out_dtype=preferred_element_type,
      acc_dtype=acc_dtype,
      maybe_quantize_lhs=maybe_quantize_lhs,
      zero_initialize=zero_initialize,
      fuse_act=fuse_act,
      lhs_scale=lhs_scale,
      transpose_rhs=transpose_rhs,
      lhs_quant_dtype=lhs_quant_dtype,
      rhs_quant_dtype=rhs_quant_dtype,
      lhs_quant_block_size=lhs_quant_block_size,
      is_out_fused=fusion_spec is not None and fusion_spec.is_out_fused,
  )
  dims = cfgs.dims
  tiles = cfgs.tiles

  # Prepare block specs.
  if cfgs.lhs_cfgs.has_scale:
    assert lhs_scale is not None
    if cfgs.lhs_cfgs.has_subchannel_lhs_scale:
      lhs_scale = pack_lhs_subchannel_scales(
          lhs_scale,
          tiles.tile_k,
          dims.size_k,
          num_lanes=pltpu.get_tpu_info().num_lanes,
      )
    else:
      lhs_scale = lhs_scale.astype(jnp.float32)
  else:
    lhs_scale = None

  if rhs_scale is not None:
    rhs_scale = rhs_scale.astype(jnp.float32)
  if rhs_bias is not None:
    rhs_bias = rhs_bias.astype(jnp.float32)

  num_lanes = pltpu.get_tpu_info().num_lanes
  aligned_n = align_to(cfgs.out_size_n, num_lanes)
  raw_out_type = jax.ShapeDtypeStruct((dims.size_m, aligned_n), cfgs.out_dtype)
  # `out_fusion_input_values` holds external arrays closed over by an output
  # fusion (e.g. epilogue bias or residual), passed as HBM kernel inputs so
  # `emit_pipeline` prefetches their tiles into VMEM for `out_fn`.
  if fusion_spec is not None:
    (
        lhs_in,
        rhs_weights,
        out_fusion_input_values,
        out_init,
        partial_out_shape,
        spec_transform_fn,
    ) = fusion_spec.prepare(
        lhs=lhs,
        rhs=rhs,
        lhs_scale=lhs_scale,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        cfgs=cfgs,
        raw_out_type=raw_out_type,
    )
  else:
    lhs_in = LhsRef(value=lhs, scale=lhs_scale)
    rhs_weights = WeightsRef(weight=rhs, scale=rhs_scale, bias=rhs_bias)
    out_fusion_input_values: OutFusionInputRefs = ()
    out_init = raw_out_type
    partial_out_shape = pltpu.VMEM(
        (dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype
    )
    spec_transform_fn = None

  # Initialize scratch shapes.
  max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
  acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
  scratch_shapes = [
      # partial_out_ref
      partial_out_shape,
      # acc_ref (minimal dummy allocation when num_k == 1 since acc_ref is dead)
      pltpu.VMEM(
          (tiles.tile_m, acc_cols)
          if pl.cdiv(dims.size_k, tiles.tile_k) > 1
          else (dims.size_lhs_sublane, num_lanes),
          cfgs.acc_dtype,
      ),
      # metadata_ref
      MetadataRef(
          gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
          gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
      ),
  ]

  if cfgs.zero_init:
    # TODO: Create better heuristics for determining this value.
    target_zero_ref_bytes = 2 * 1024 * 1024

    # Zero initialization is done by tiling size_m dim where each tile invokes
    # zero initializing DMA for up-to tile_zero_m rows. This means larger
    # tile_zero_m will result in fewer number of tiles and lead to smaller
    # overhead. However, in order to invoke DMA call up-to tile_zero_m rows, we
    # need to store equivalent sized memory in VMEM buffer for the duration of
    # DMA. Storing [tile_zero_m, size_n] in buffer will trigger OOM if
    # tile_zero_m is too large. Instead, if we set column size as num_lanes
    # (which is smallest allowed column size for DMA) and reuse the buffer by
    # size_n//num_lanes times in a single tile, we can significantly increase
    # tile_zero_m without triggering OOM.
    out_leaves = _maybe_flatten_fused_out_refs(out_init)
    per_out_bytes = target_zero_ref_bytes // len(out_leaves)
    assert per_out_bytes > 0, (
        "Zero-ref size is too small to even store a single row for each"
        " output. Increase target_zero_ref_bytes."
    )

    def _make_zero_vmem(out_init_: jax.ShapeDtypeStruct) -> pl.MemoryRef:
      out_bytes = jnp.dtype(out_init_.dtype).itemsize
      raw_rows = per_out_bytes // num_lanes // out_bytes
      assert raw_rows > 0, (
          "Zero-ref size is too small to even store a single row for each"
          " output. Increase target_zero_ref_bytes."
      )
      # `zero_out_start` reshapes `zero_ref` by `size_lhs_sublane`, and
      # `raw_rows` may not be divisible when `len(out_leaves)` isn't a power
      # of 2.
      aligned_rows = max(
          dims.size_lhs_sublane,
          (raw_rows // dims.size_lhs_sublane) * dims.size_lhs_sublane,
      )
      tile_zero_m = min(aligned_rows, dims.size_m)
      return pltpu.VMEM((tile_zero_m, num_lanes), out_init_.dtype)

    zero_vmem_refs = _map_out(_make_zero_vmem, out_init)
    semaphore_init: Callable[[jax.ShapeDtypeStruct], pl.MemoryRef] = (
        lambda _: pltpu.SemaphoreType.DMA((1,))
    )
    zero_semaphore_refs = _map_out(semaphore_init, out_init)
    scratch_shapes += [
        zero_vmem_refs,
        zero_semaphore_refs,
    ]
  else:
    scratch_shapes += [None, None]

  kernel_fn = functools.partial(
      kernel_main, cfgs=cfgs, spec_transform_fn=spec_transform_fn
  )

  if partial_sum is not None and config.disable_multi_core_mode.value:
    raise NotImplementedError(
        "partial_sum is not supported with disable_multi_core_mode."
    )

  # TODO: Revert temporary fallback to unblock vmap on older JAX.
  # DO NOT EDIT THIS BLOCK: This path is a temporary fallback to unblock
  # until Tokamax updates its JAX version.
  if config.disable_multi_core_mode.value:
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    out = pl.pallas_call(
        kernel_fn,
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                jax.tree.map(lambda _: hbm_spec, lhs_in),
                jax.tree.map(lambda _: hbm_spec, rhs_weights),
                jax.tree.map(lambda _: hbm_spec, out_fusion_input_values),
            ],
            out_specs=jax.tree.map(lambda _: hbm_spec, out_init),
            # pyrefly: ignore[bad-argument-type]
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=get_scope_name(cfgs),
        cost_estimate=get_cost_estimate(cfgs),
        metadata=get_metadata(cfgs),  # pyrefly: ignore[bad-argument-type]
    )(
        group_sizes,
        group_offset,
        lhs_in,
        rhs_weights,
        out_fusion_input_values,
    )
    # When output is fused, the epilogue already ran inside the kernel on
    # aligned (size_m, out_size_n) tiles (so there is no padding to trim) and
    # may have changed `out`'s column width from `cfgs.out_size_n`.
    if isinstance(out, FusedOutRefs):
      return out.refs[0] if len(out.refs) == 1 else out.refs  # pyrefly: ignore[bad-return]
    return out[:size_m, : cfgs.out_size_n]

  group_sizes = pltpu.with_memory_space_constraint(group_sizes, pltpu.SMEM)
  group_offset = pltpu.with_memory_space_constraint(group_offset, pltpu.SMEM)

  # Configure per-core execution over TensorCore mesh for MegaCore scaling.
  gmm_kernel = functools.partial(
      pl.kernel,
      kernel_fn,
      mesh=pltpu.TensorCoreMesh(axis_name="core"),
      scratch_types=scratch_shapes,  # pyrefly: ignore[bad-argument-type]
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=get_scope_name(cfgs),
      cost_estimate=get_cost_estimate(cfgs),
      metadata=get_metadata(cfgs),  # pyrefly: ignore[bad-argument-type]
  )

  if partial_sum is None:
    out = gmm_kernel(out_type=out_init)(
        group_sizes,
        group_offset,
        lhs_in,
        rhs_weights,
        out_fusion_input_values,
    )
  else:
    pad_n = 0 if HAS_PAD_REF else aligned_n - partial_sum.shape[1]
    if pad_n:
      partial_sum = jnp.pad(partial_sum, ((0, 0), (0, pad_n)))
    out_ref = jax.new_ref(partial_sum)
    gmm_kernel(out_type=())(
        group_sizes,
        group_offset,
        lhs_in,
        rhs_weights,
        out_fusion_input_values,
        out_ref,
    )
    out = jax.freeze(out_ref)
  # When output is fused, the epilogue already ran inside the kernel on
  # aligned (size_m, out_size_n) tiles (so there is no padding to trim) and
  # may have changed `out`'s column width from `cfgs.out_size_n`.
  if isinstance(out, FusedOutRefs):
    return out.refs[0] if len(out.refs) == 1 else out.refs  # pyrefly: ignore[bad-return]
  return out[:size_m, : cfgs.out_size_n]


def _maybe_flatten_fused_out_refs[T](x: T | FusedOutRefs[T]) -> tuple[T, ...]:
  return x.refs if isinstance(x, FusedOutRefs) else (x,)


def _map_out[T, U](
    fn: Callable[[T], U], x: T | FusedOutRefs[T]
) -> U | FusedOutRefs[U]:
  if isinstance(x, FusedOutRefs):
    return FusedOutRefs(tuple(fn(r) for r in x.refs))
  return fn(x)
