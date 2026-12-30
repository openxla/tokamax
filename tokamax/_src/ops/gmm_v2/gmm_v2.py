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
import enum
import functools
import math
from typing import Any, Protocol, Tuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src import config
from tokamax._src.ops.gmm_v2 import util as gmm_util

# TODO: Remove once minimum JAX >= 0.12.1.
HAS_PAD_REF: bool = hasattr(pl, "pad_ref")

# Default K block size for in-kernel dynamic lhs quantization.
_DEFAULT_LHS_QUANT_BLOCK_SIZE = 512
# Floor for row-block absmax under `lhs_f32_scale` so zero rows stay finite.
_LHS_F32_SCALE_EPS = 1e-12


def dequantize_fp8_codes(
    codes: jax.Array, scale: jax.Array, dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Dequantizes float8 `codes` with `scale` in float32 and casts to `dtype`.

  Args:
    codes: Quantized float8 input array.
    scale: Dequantization scale array broadcastable to `codes`.
    dtype: Target output element dtype.

  Returns:
    Dequantized array cast to `dtype`.
  """
  return (codes.astype(jnp.float32) * scale).astype(dtype)


# Util.

is_block_scaled_scale = gmm_util.is_block_scaled_scale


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


def _get_lhs_sublane_size(
    dtype: jnp.dtype,
    size_m: int,
    scale_layout: gmm_util.LhsScaleLayout = gmm_util.NoLhsScale(),
) -> int:
  """Sublane block size the kernel processes lhs rows in."""
  size_lhs_sublane = scale_layout.min_lhs_sublane(
      pltpu.get_tpu_info().get_sublane_tiling(dtype)
  )
  return min(size_lhs_sublane, size_m)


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


def _validate_lhs_quant_block_size(
    lhs_quant_block_size: int | None, num_lanes: int
) -> None:
  """Validates `lhs_quant_block_size` is `None`, `0`, or a `num_lanes` multiple."""
  if lhs_quant_block_size is None:
    return
  if (
      isinstance(lhs_quant_block_size, bool)
      or not isinstance(lhs_quant_block_size, int)
      or lhs_quant_block_size < 0
  ):
    raise ValueError(
        "lhs_quant_block_size must be None or an int >= 0; got"
        f" {lhs_quant_block_size!r}."
    )
  if lhs_quant_block_size > 0 and lhs_quant_block_size % num_lanes != 0:
    raise ValueError(
        "Positive lhs_quant_block_size must be a multiple of"
        f" {num_lanes}; got {lhs_quant_block_size}."
    )


def _validate_row_or_scalar_scale_shape(
    scale: jax.Array, size_m: int, name: str
) -> None:
  """Validates `scale` for `(1, 1)` or per-row `size_m` shapes."""
  valid_shapes = (
      (1, 1),
      (size_m,),
      (size_m, 1),
  )
  if scale.shape not in valid_shapes:
    raise ValueError(
        f"{name} must have shape (1, 1), (size_m,), or (size_m, 1) with"
        f" size_m={size_m} (which may be sublane-padded); got"
        f" {scale.shape}."
    )


def _is_row_scale(scale: jax.Array | None) -> bool:
  """Returns whether `scale` is a non-empty per-row scale (not `(1, 1)`)."""
  return (
      scale is not None
      and scale.ndim >= 1
      and scale.shape[0] > 0
      and scale.shape != (1, 1)
  )


def _pad_row_scale(scale: jax.Array | None, pad_rows: int) -> jax.Array | None:
  """Pads a per-row `scale` along axis 0 with `1.0`."""
  if not _is_row_scale(scale):
    return scale
  assert scale is not None
  scale_pad = ((0, pad_rows),) + ((0, 0),) * (scale.ndim - 1)
  return jnp.pad(scale, scale_pad, constant_values=1.0)


def _prepare_row_or_scalar_scale(
    scale: jax.Array | None,
    *,
    has_scale: bool,
    is_row_scale: bool,
    size_m: int,
    num_lanes: int,
) -> jax.Array | None:
  """Casts an active scale to `float32` and broadcasts row scales to lanes."""
  if not has_scale:
    return None
  assert scale is not None
  scale = scale.astype(jnp.float32)
  if is_row_scale:
    scale = jnp.broadcast_to(scale.reshape(size_m, -1), (size_m, num_lanes))
  return scale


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


class ContractScaleMode(enum.Enum):
  """How `rhs_contract_scale` is applied inside `gmm_v2`."""

  NONE = "none"
  RHS_DEQUANT = "rhs_dequant"
  LHS_SCALE = "lhs_scale"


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
  is_row_scale: bool = False
  dequant_in_vmem: bool = False
  is_block_scaled: bool = False
  scale_rows: int | None = None
  scale_layout: gmm_util.LhsScaleLayout = gmm_util.NoLhsScale()

  @property
  def should_unpack(self) -> bool:
    """True if rhs weights are sub-byte (e.g.

    INT4) packed in INT32/UINT32 carriers.
    """
    return get_packing_factor(self.dtype, self.quant_dtype) > 1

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
    if not self.has_scale or self.dequant_in_vmem or self.is_block_scaled:
      return False
    assert self.quant_block_size is not None
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    return self.quant_block_size < mxu_size

  @property
  def should_dequantize_after_matmul(self) -> bool:
    return (
        self.has_scale
        and not self.is_block_scaled
        and not self.should_dequantize_before_matmul
        and not self.dequant_in_vmem
    )

  @property
  def should_quantize(self) -> bool:
    if self.quant_dtype is None:
      return False
    return self.quant_dtype != self.dtype

  @property
  def should_apply_post_matmul_scale(self) -> bool:
    return (
        self.has_scale and not self.should_quantize and not self.is_block_scaled
    )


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
  lhs_f32_scale: bool = False
  lhs_hoist_quant: bool = False
  dequant_rhs_in_vmem: bool = False
  contract_scale_mode: ContractScaleMode = ContractScaleMode.NONE
  rhs_dequant_dtype: jnp.dtype | None = None
  has_out_scale: bool = False
  is_row_out_scale: bool = False

  @property
  def rhs_dequant_cache(self) -> bool:
    """Whether `RHS_DEQUANT` caches the dequantized weight tile."""
    return (
        self.contract_scale_mode is ContractScaleMode.RHS_DEQUANT
        and self.tiles.tile_k == self.dims.size_k
    )

  @property
  def num_quant_blocks_per_tile_k(self) -> int:
    if self.rhs_cfgs.quant_block_size == self.dims.size_k:
      return 1
    return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]

  @property
  def scale_rows_per_tile_k(self) -> int:
    assert self.rhs_cfgs.is_block_scaled
    if self.tiles.tile_k == self.dims.size_k:
      assert self.rhs_cfgs.scale_rows is not None
      return self.rhs_cfgs.scale_rows
    assert self.lhs_cfgs.quant_dtype is not None
    rows = block_scaled.scale_rows(
        self.tiles.tile_k, dtype=self.lhs_cfgs.quant_dtype
    )
    # `check_tile_k` aligns sub-K tiles to `tile_k_step`, where compact and
    # padded scale rows are identical (no intra-tile padding gap).
    assert rows == block_scaled.kernel_scale_rows(
        self.tiles.tile_k, dtype=self.lhs_cfgs.quant_dtype
    )
    return rows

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
  rhs_dequant_dtype: jnp.dtype | None = None
  contract_scale_mode: ContractScaleMode = ContractScaleMode.NONE
  has_row_out_scale: bool = False
  out_dtype: jnp.dtype | None = None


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

  def _row_or_scalar_scale_index_map(
      self, gm_id: jax.Array, is_row_scale: bool
  ):
    """Returns the block index for a per-row or per-tensor scale array."""
    if is_row_scale:
      m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
      m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
      row_start = m_start // self.cfgs.dims.size_lhs_sublane
      row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
      row_size = row_end - row_start
      return (pl.ds(row_start, row_size), 0, 0)
    # Per-tensor scale: a single [1, 1] value shared across every tile, so the
    # block always reads index 0.
    del gm_id
    return (0, 0)

  def lhs_scale_index_map(
      self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    """Returns the block index for block-scaled, per-row, or per-tensor `lhs_scale`."""
    return self.cfgs.lhs_cfgs.scale_layout.index(
        self.metadata_ref.gm_id_to_m_offset,
        gm_id,
        self.cfgs.dims.size_lhs_sublane,
        k_id,
    )

  def out_scale_index_map(
      self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    """Returns the block index for per-row or per-tensor `out_scale`."""
    del k_id
    return self._row_or_scalar_scale_index_map(
        gm_id, self.cfgs.is_row_out_scale
    )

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
    """Returns the block index for `rhs_scale`."""
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    if self.cfgs.rhs_cfgs.is_block_scaled:
      return (group_id, k_id, n_id)
    # Simply multiplying k_id by num_quant_blocks_per_tile_k will not work
    # since a single quant block could be shared along multiple k tile.
    k_row = k_id * self.cfgs.tiles.tile_k
    b_row = k_row // self.cfgs.rhs_cfgs.quant_block_size  # pyrefly: ignore[unsupported-operation]
    b_tile_id = b_row // self.cfgs.num_quant_blocks_per_tile_k
    return (group_id, b_tile_id, 0, n_id)

  def rhs_contract_scale_index_map(
      self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array
  ):
    """Returns `(group_id, 0, k_id)` for `[size_group, 1, size_k]` scales."""
    del n_id
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    return (group_id, 0, k_id)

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


def _elides_acc_scratch(
    tpu_generation: int,
    tile_k: int,
    size_k: int,
    *,
    has_rhs_contract_scale: bool,
) -> bool:
  """Returns whether single-K `gmm_v2` avoids indexing `acc_ref` across K."""
  return (
      tpu_generation >= 5
      and size_k > 0
      and tile_k > 0
      and pl.cdiv(size_k, tile_k) == 1
      and not has_rhs_contract_scale
  )


def get_tpu_generation(tpu_info: Any | None = None) -> int:
  """Returns the integer TPU generation, or 0 if unknown."""
  if tpu_info is None:
    try:
      info = pltpu.get_tpu_info()
    except ValueError:
      return 0
  else:
    info = tpu_info
  gen = getattr(info, "generation", None)
  # Exact `type()` check rejects `unittest.mock.create_autospec` int proxies.
  return gen if type(gen) is int else 0  # pylint: disable=unidiomatic-typecheck


def _uses_rhs_lookahead(
    *,
    tpu_generation: int,
    rhs_buffer_count: int,
    fuse_act: str | None,
    has_rhs_scale: bool = False,
    avg_group_size: int = 0,
) -> bool:
  """Returns whether `generate_block_specs` enables RHS lookahead buffering."""
  if tpu_generation < 7 or rhs_buffer_count < 3 or fuse_act is not None:
    return False
  # Large-group quantized prefills reuse the same expert weight across many
  # consecutive M tiles, where lookahead adds pipeline/scale overhead.
  if has_rhs_scale and avg_group_size >= 2048:
    return False
  return True


def generate_block_specs(
    metadata_ref: MetadataRef,
    cfgs: GmmConfigs,
    *,
    num_gm: jax.Array,
) -> Tuple[
    Tuple[LhsSpec, WeightsRef, pl.BlockSpec | None, pl.BlockSpec | None],
    pl.BlockSpec,
]:
  """Generates block specs for the given lhs, rhs, and out refs."""

  index_map = IndexMaps(metadata_ref, cfgs, num_gm=num_gm)
  bounded_slice_gm = pl.BoundedSlice(
      cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane
  )

  tpu_gen = get_tpu_generation()
  total_groups = max(1, cfgs.dims.size_group, cfgs.dims.size_lhs_group)
  avg_g = cfgs.dims.size_m // total_groups
  use_rhs_lookahead = _uses_rhs_lookahead(
      tpu_generation=tpu_gen,
      rhs_buffer_count=cfgs.tiles.rhs_buffer_count,
      fuse_act=cfgs.fuse_act,
      has_rhs_scale=cfgs.rhs_cfgs.has_scale,
      avg_group_size=avg_g,
  )
  use_lhs_lookahead = (
      use_rhs_lookahead
      and cfgs.tiles.lhs_buffer_count >= 3
      and not (cfgs.transpose_rhs and cfgs.tiles.tile_m >= 1024)
  )

  lhs_value_spec = pl.BlockSpec(
      (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
      index_map.lhs_index_map,
      pipeline_mode=pl.Buffered(
          buffer_count=cfgs.tiles.lhs_buffer_count,
          use_lookahead=use_lhs_lookahead,
      ),
  )
  def _make_row_or_scalar_scale_spec(
      has_scale: bool,
      is_row_scale: bool,
      scale_index_map: Callable[..., Any],
  ) -> pl.BlockSpec | None:
    if not has_scale:
      return None
    if is_row_scale:
      num_lanes = pltpu.get_tpu_info().num_lanes
      return pl.BlockSpec(
          (bounded_slice_gm, cfgs.dims.size_lhs_sublane, num_lanes),
          scale_index_map,
      )
    return pl.BlockSpec(
        (1, 1),
        scale_index_map,
        pipeline_mode=pl.Buffered(buffer_count=2),
    )

  lhs_scale_spec = cfgs.lhs_cfgs.scale_layout.block_spec(
      bounded_slice_gm,
      cfgs.dims.size_lhs_sublane,
      cfgs.tiles.tile_k,
      pltpu.get_tpu_info().num_lanes,
      index_map.lhs_scale_index_map,
  )
  lhs_block_spec = LhsRef(value=lhs_value_spec, scale=lhs_scale_spec)

  rhs_buf_mode = pl.Buffered(
      buffer_count=cfgs.tiles.rhs_buffer_count,
      use_lookahead=use_rhs_lookahead,
  )
  if cfgs.transpose_rhs:
    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_n, cfgs.tiles.tile_k),
        index_map.rhs_weight_index_map,
        pipeline_mode=rhs_buf_mode,
    )
  else:
    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=rhs_buf_mode,
    )
  use_scale_lookahead = (
      use_rhs_lookahead
      and cfgs.rhs_cfgs.has_scale
      and not cfgs.rhs_cfgs.is_block_scaled
      and cfgs.num_quant_blocks_per_tile_k <= 4
  )
  rhs_bias_mode = pl.Buffered(
      buffer_count=3 if use_rhs_lookahead else 2,
      use_lookahead=use_rhs_lookahead,
  )
  rhs_scale_mode = pl.Buffered(
      buffer_count=3 if use_scale_lookahead else 2,
      use_lookahead=use_scale_lookahead,
  )
  rhs_scale_block_spec = rhs_bias_block_spec = partial_sum_block_spec = None
  if cfgs.rhs_cfgs.has_bias:
    rhs_bias_block_spec = pl.BlockSpec(
        (None, 1, cfgs.tiles.tile_n),
        index_map.rhs_bias_index_map,
        pipeline_mode=rhs_bias_mode,
    )
  if cfgs.rhs_cfgs.has_scale:
    if cfgs.rhs_cfgs.is_block_scaled:
      rhs_scale_block_spec = pl.BlockSpec(
          (None, cfgs.scale_rows_per_tile_k, cfgs.tiles.tile_n),
          index_map.rhs_scale_index_map,
      )
    else:
      rhs_scale_block_spec = pl.BlockSpec(
          (None, cfgs.num_quant_blocks_per_tile_k, 1, cfgs.tiles.tile_n),
          index_map.rhs_scale_index_map,
          pipeline_mode=rhs_scale_mode,
      )
  elif cfgs.contract_scale_mode is not ContractScaleMode.NONE:
    rhs_scale_block_spec = pl.BlockSpec(
        (None, 1, cfgs.tiles.tile_k),
        index_map.rhs_contract_scale_index_map,
    )

  if cfgs.has_partial_sum:
    partial_sum_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        index_map.partial_sum_index_map,
    )

  out_scale_spec = _make_row_or_scalar_scale_spec(
      cfgs.has_out_scale,
      cfgs.is_row_out_scale,
      index_map.out_scale_index_map,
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
      (lhs_block_spec, rhs_block_spec, partial_sum_block_spec, out_scale_spec),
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


def _rhs_block_key(
    step: pltpu.PipelineStep, metadata_ref: MetadataRef, cfgs: GmmConfigs
) -> jax.Array:
  """Returns the unique int32 id for the step's `(group, n_tile)` block."""
  num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)
  group_id = metadata_ref.gm_id_to_group_id[step.index[1]]
  return group_id * num_n + step.index[0]


def _rhs_cache_miss(
    rhs_cache_refs: tuple[jax.Array, jax.Array] | None,
    step: pltpu.PipelineStep,
    metadata_ref: MetadataRef,
    cfgs: GmmConfigs,
) -> jax.Array:
  """Checks whether `rhs_cache_refs` misses on `step` and updates SMEM key."""
  assert cfgs.rhs_dequant_cache and rhs_cache_refs is not None
  key_ref = rhs_cache_refs[1]
  key = _rhs_block_key(step, metadata_ref, cfgs)
  miss = key != key_ref[0]
  key_ref[0] = key
  return miss


def inner_kernel(
    step: pltpu.PipelineStep,
    # In
    tiled_lhs_ref: LhsRef[jax.Array] | FusedLhsRef[jax.Array],
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: RhsRef | PrologueWeightsRef[jax.Array],  # [tile_k, tile_n]
    # Partial Sum
    tiled_partial_sum_ref: jax.Array | None,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    tiled_out_scale_ref: jax.Array | None,
    tiled_out_fusion_input_refs: OutFusionInputRefs,
    # Out
    tiled_out_ref: jax.Array | FusedOutRefs[jax.Array],
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Scratch
    partial_out_ref: jax.Array | FusedOutRefs[jax.Array],
    # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    rhs_cache_refs: tuple[jax.Array, jax.Array] | None = None,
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
    tiled_out_scale_ref: Optional post-matmul scale tile (`[1, 1]` or
      `[tile_m // size_lhs_sublane, size_lhs_sublane, num_lanes]`), or None.
    tiled_out_fusion_input_refs: Tiled VMEM refs for arrays closed over by the
      output fusion, or `()` when unfused.
    tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
    partial_out_ref: Contains last size_lhs_sublane rows of the previous output.
      Will be initialized to zero if this is first tile for grid[n_id, :, :].
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    rhs_cache_refs: Optional `(rhs_cache_vmem_ref, rhs_cache_key_smem_ref)` pair
      when `cfgs.rhs_dequant_cache` is enabled.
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

  def _matmul(
      is_first_k_step: bool,
      is_last_k_step: bool,
      bucket_m: int,
      dequant_from_codes: bool = False,
  ):
    tpu_info = pltpu.get_tpu_info()
    mxu_size = tpu_info.mxu_column_size
    num_lanes = tpu_info.num_lanes
    pids = step.index

    def _get_row_or_scalar_scale_tile(
        scale: jax.Array,
        is_row_scale: bool,
        target_dtype: jax.typing.DTypeLike,
        *,
        target_width: int | None = None,
    ) -> jax.Array:
      if is_row_scale:
        rows = scale.reshape(-1, num_lanes)[:bucket_m]
        if (
            target_width is not None
            and target_width > 0
            and target_width % num_lanes == 0
        ):
          # Row scales are already broadcast to num_lanes; tiling avoids slicing
          # [:, :1] and re-broadcasting through the XLU.
          return jnp.tile(
              rows.astype(target_dtype), (1, target_width // num_lanes)
          )
        scale = rows[:, :1]
      return scale.astype(target_dtype)

    def _get_lhs_scale_tile(target_dtype: jax.typing.DTypeLike) -> jax.Array:
      raw_scale = (
          tiled_lhs_ref.get_scale() if tiled_lhs_ref.scale is not None else None
      )
      out = cfgs.lhs_cfgs.scale_layout.slice_tile(
          raw_scale, bucket_m, cfgs.tiles.tile_k, num_lanes, target_dtype
      )
      assert out is not None
      return out

    def _get_out_scale_tile(
        target_dtype: jax.typing.DTypeLike,
        *,
        target_width: int | None = None,
    ) -> jax.Array:
      assert tiled_out_scale_ref is not None
      return _get_row_or_scalar_scale_tile(
          tiled_out_scale_ref[...],
          cfgs.is_row_out_scale,
          target_dtype,
          target_width=target_width,
      )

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
    # `dequant_from_codes` applies only to `ContractScaleMode.RHS_DEQUANT`: True
    # dequantizes this step's strips from codes (writing through to the VMEM
    # cache when enabled); False reads the cached tile.
    is_rhs_contract_dequant = (
        cfgs.contract_scale_mode is ContractScaleMode.RHS_DEQUANT
    )
    dequant_codes_refs = None
    rhs_cached_ref = None
    rhs_dequant_scale = None
    rhs_qbs = cfgs.rhs_cfgs.quant_block_size
    if is_rhs_contract_dequant and dequant_from_codes:
      assert isinstance(tiled_rhs_ref, WeightsRef)
      assert tiled_rhs_ref.scale is not None
      cache_ref = (
          rhs_cache_refs[0]  # pyrefly: ignore[unsupported-operation]
          if cfgs.rhs_dequant_cache
          else None
      )
      dequant_codes_refs = (
          tiled_rhs_ref.weight,
          tiled_rhs_ref.scale,
          cache_ref,
      )
      tiled_rhs = None
      rhs_tile_n = cfgs.tiles.tile_n
      rhs_qbs = cfgs.tiles.tile_k
    elif is_rhs_contract_dequant:
      assert rhs_cache_refs is not None
      rhs_cached_ref = rhs_cache_refs[0]
      tiled_rhs = None
      rhs_tile_n = cfgs.tiles.tile_n
      rhs_qbs = cfgs.tiles.tile_k
    else:
      # Similarly, `rhs_fn` evaluates any fused RHS prologue on the VMEM Refs in
      # `PrologueWeightsRef.weights` to produce a weight tile.
      if isinstance(tiled_rhs_ref, PrologueWeightsRef):
        assert rhs_fn is not None
        tiled_rhs = rhs_fn(pids, (), tiled_rhs_ref.get_weights())
      else:
        tiled_rhs = tiled_rhs_ref.get_weight(transpose_rhs=cfgs.transpose_rhs)

      # This should only be taken in the case where we don't requantize
      # the scales and thus we need to dequantize inside VMEM to avoid small
      # contracting dimmensions
      rhs_tile_n = tiled_rhs.shape[0 if cfgs.transpose_rhs else 1]
      if cfgs.dequant_rhs_in_vmem:
        # Keep `tiled_rhs` as raw codes; `rhs_block` dequantizes one N-strip
        # at a time so the f32 intermediate never spans the whole tile.
        rhs_dequant_scale = tiled_rhs_ref.get_scale().astype(jnp.float32)
        rhs_qbs = cfgs.tiles.tile_k
      elif cfgs.rhs_cfgs.should_dequantize_before_matmul:
        num_blocks = cfgs.num_quant_blocks_per_tile_k
        block_k = cfgs.tiles.tile_k // num_blocks
        if cfgs.transpose_rhs:
          tiled_rhs_scale = tiled_rhs_ref.get_scale().astype(
              cfgs.lhs_cfgs.dtype
          )
          tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
              rhs_tile_n, num_blocks, block_k
          )
          tiled_rhs_dequant = tiled_rhs_dequant * jnp.moveaxis(
              tiled_rhs_scale, -1, 0
          )
          tiled_rhs = tiled_rhs_dequant.reshape(rhs_tile_n, cfgs.tiles.tile_k)
        else:
          tiled_rhs_scale = tiled_rhs_ref.get_scale(
              replicate_size=block_k
          ).astype(cfgs.lhs_cfgs.dtype)
          tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
              num_blocks, block_k, rhs_tile_n
          )
          tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
          tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)
        rhs_qbs = cfgs.tiles.tile_k

    rhs_mask_valid_k = None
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

      if cfgs.dequant_rhs_in_vmem:
        rhs_mask_valid_k = valid_k
      elif tiled_rhs is not None:
        k_axis = 1 if cfgs.transpose_rhs else 0
        mask_rhs = (
            lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, k_axis) < valid_k
        )
        tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

    contract_scale = None
    if cfgs.contract_scale_mode is ContractScaleMode.LHS_SCALE:
      contract_scale = tiled_rhs_ref.get_scale().astype(jnp.float32)
      if is_last_k_step and valid_k != 0:
        mask_scale = (
            lax.broadcasted_iota(jnp.int32, contract_scale.shape, 1) < valid_k
        )
        contract_scale = jnp.where(mask_scale, contract_scale, 0.0)
      if not cfgs.lhs_cfgs.should_quantize:
        tiled_lhs = (tiled_lhs.astype(jnp.float32) * contract_scale).astype(
            tiled_lhs.dtype
        )

    def _dequant_rhs_strip(start_n: int, end_n: int) -> jax.Array:
      assert tiled_rhs is not None and rhs_dequant_scale is not None
      assert cfgs.rhs_dequant_dtype is not None
      dequant_dt = cfgs.rhs_dequant_dtype
      num_blocks = cfgs.num_quant_blocks_per_tile_k
      block_k = cfgs.tiles.tile_k // num_blocks
      col = end_n - start_n
      scale_n = rhs_dequant_scale[:, :, start_n:end_n]  # [nb, 1, col]
      if cfgs.transpose_rhs:
        if block_k % num_lanes == 0:
          pieces = [
              dequantize_fp8_codes(
                  tiled_rhs[start_n:end_n, b * block_k : (b + 1) * block_k],
                  scale_n[b].T,
                  dequant_dt,
              )
              for b in range(num_blocks)
          ]
          deq = (
              pieces[0]
              if num_blocks == 1
              else jnp.concatenate(pieces, axis=1)
          )
        else:
          codes = tiled_rhs[start_n:end_n, :].reshape(col, num_blocks, block_k)
          deq = dequantize_fp8_codes(
              codes, jnp.moveaxis(scale_n, -1, 0), dequant_dt
          ).reshape(col, cfgs.tiles.tile_k)
      else:
        if block_k % tpu_info.get_sublane_tiling(dequant_dt) == 0:
          pieces = [
              dequantize_fp8_codes(
                  tiled_rhs[b * block_k : (b + 1) * block_k, start_n:end_n],
                  scale_n[b],
                  dequant_dt,
              )
              for b in range(num_blocks)
          ]
          deq = (
              pieces[0]
              if num_blocks == 1
              else jnp.concatenate(pieces, axis=0)
          )
        else:
          codes = tiled_rhs[:, start_n:end_n].reshape(num_blocks, block_k, col)
          deq = dequantize_fp8_codes(codes, scale_n, dequant_dt).reshape(
              cfgs.tiles.tile_k, col
          )
      if rhs_mask_valid_k is not None:
        k_axis = 1 if cfgs.transpose_rhs else 0
        deq = jnp.where(
            lax.broadcasted_iota(jnp.int32, deq.shape, k_axis)
            < rhs_mask_valid_k,
            deq,
            0,
        )
      return deq

    def rhs_block(
        start_k: int, end_k: int, start_n: int, end_n: int
    ) -> jax.Array:
      if dequant_codes_refs is not None:
        codes_ref, scale_ref, cache_ref = dequant_codes_refs
        assert cfgs.rhs_dequant_dtype is not None
        end_k_bounded = min(end_k, cfgs.tiles.tile_k)
        block = dequantize_fp8_codes(
            codes_ref[start_n:end_n, start_k:end_k_bounded],
            scale_ref[:, start_k:end_k_bounded],
            cfgs.rhs_dequant_dtype,
        )
        if cache_ref is not None:
          cache_ref[start_n:end_n, start_k:end_k_bounded] = block
        return block
      if rhs_cached_ref is not None:
        end_k_bounded = min(end_k, cfgs.tiles.tile_k)
        return rhs_cached_ref[start_n:end_n, start_k:end_k_bounded]
      if cfgs.dequant_rhs_in_vmem:
        assert start_k == 0 and end_k == cfgs.tiles.tile_k
        return _dequant_rhs_strip(start_n, end_n)
      assert tiled_rhs is not None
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
    if cfgs.rhs_cfgs.is_block_scaled:
      assert cfgs.lhs_cfgs.quant_dtype is not None
      assert tiled_rhs is not None
      raw_lhs_scale = (
          tiled_lhs_ref.get_scale() if tiled_lhs_ref.scale is not None else None
      )
      tiled_lhs_scale = cfgs.lhs_cfgs.scale_layout.slice_tile(
          raw_lhs_scale,
          bucket_m,
          cfgs.tiles.tile_k,
          num_lanes,
          acc_ref.dtype,
      )
      acc = block_scaled.matmul(
          tiled_lhs,
          tiled_rhs.T if cfgs.transpose_rhs else tiled_rhs,
          tiled_rhs_ref.get_scale(),
          x_scale=tiled_lhs_scale,
          matmul_dtype=cfgs.lhs_cfgs.quant_dtype,
          acc_dtype=acc_ref.dtype,
      )
    elif not cfgs.lhs_cfgs.should_quantize:
      # Unquantized (or pre-quantized 8-bit lhs) matmul path.
      if (
          is_rhs_contract_dequant or cfgs.dequant_rhs_in_vmem
      ) and cfgs.rhs_dequant_dtype is not None:
        rhs_dtype = cfgs.rhs_dequant_dtype
      elif tiled_rhs is None:
        rhs_dtype = cfgs.rhs_cfgs.dtype
      else:
        rhs_dtype = tiled_rhs.dtype
      acc_list = []
      is_int_dot = jnp.issubdtype(tiled_lhs.dtype, jnp.integer) and (
          jnp.issubdtype(rhs_dtype, jnp.integer)
      )
      pref_dtype = jnp.int32 if is_int_dot else jnp.float32
      for start_n in range(0, rhs_tile_n, mxu_size):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
        for start_k in range(0, tile_k_end, rhs_qbs):  # pyrefly: ignore[bad-argument-type]
          end_k = min(cfgs.tiles.tile_k, start_k + rhs_qbs)  # pyrefly: ignore[unsupported-operation]

          rhs_b = rhs_block(start_k, end_k, start_n, end_n)
          if (
              jax.dtypes.itemsize_bits(rhs_b.dtype)
              < jax.dtypes.itemsize_bits(tiled_lhs.dtype)
              and not tpu_info.is_matmul_supported(tiled_lhs.dtype, rhs_b.dtype)
              and (
                  is_manually_cast_matmul_dtype_combo(
                      tiled_lhs.dtype, rhs_b.dtype
                  )
                  or cfgs.contract_scale_mode is ContractScaleMode.LHS_SCALE
              )
          ):
            rhs_b = rhs_b.astype(tiled_lhs.dtype)
          block_acc = dot_rhs(
              tiled_lhs[:, start_k:end_k],
              rhs_b,
              pref_dtype,
          ).astype(acc_ref.dtype)

          if cfgs.rhs_cfgs.should_dequantize_after_matmul:
            b_id = start_k // rhs_qbs  # pyrefly: ignore[unsupported-operation]
            rhs_scale_replicated = tiled_rhs_ref.get_scale(
                replicate_size=bucket_m
            )[b_id, :, start_n : start_n + col_size]
            block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

          acc_n += block_acc
        acc_list.append(acc_n)
      acc = jnp.concatenate(acc_list, axis=1)
    else:
      # Quantized matmul path.
      acc_list = []
      lhs_q_dtype = cfgs.lhs_cfgs.quant_dtype
      q_block_size = cfgs.lhs_cfgs.quant_block_size

      if jnp.issubdtype(lhs_q_dtype, jnp.floating):  # pyrefly: ignore[bad-argument-type]
        dtype_max = float(jnp.finfo(lhs_q_dtype).max)
        preferred_element_type = jnp.float32
      else:
        dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
        preferred_element_type = jnp.int32

      # When the caller supplies a quantization scale, use it directly instead
      # of computing a dynamic per-block absmax.
      lhs_scale = lhs_scale_inv = None
      should_use_external_scale = cfgs.lhs_cfgs.should_use_external_scale
      if should_use_external_scale:
        lhs_scale = _get_lhs_scale_tile(acc_ref.dtype)
        lhs_scale_inv = jnp.where(lhs_scale == 0, 0, 1.0 / lhs_scale)
      # With a k-invariant lhs scale, sub-block results accumulate directly
      # into acc_n and the scale is applied once after the k loop.
      ext_lhs_scale_const_k = (
          should_use_external_scale
          and lhs_scale is not None
          and lhs_scale.shape[-1] == 1
      )

      def _quantize_lhs_block(
          start_k: int,
          end_k: int,
      ) -> tuple[jax.Array, jax.Array]:
        block_lhs = tiled_lhs[:, start_k:end_k]
        block_contract_scale = (
            None if contract_scale is None else contract_scale[:, start_k:end_k]
        )
        if should_use_external_scale:
          assert block_contract_scale is None
          assert lhs_scale is not None
          assert lhs_scale_inv is not None
          block_lhs_q = jnp.clip(
              block_lhs * lhs_scale_inv, -dtype_max, dtype_max
          ).astype(lhs_q_dtype)
          return block_lhs_q, lhs_scale
        if cfgs.lhs_f32_scale:
          x_f32 = block_lhs.astype(jnp.float32)
          if block_contract_scale is not None:
            x_f32 = x_f32 * block_contract_scale
          block_abs_max = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
          block_scale = (
              jnp.maximum(block_abs_max, _LHS_F32_SCALE_EPS) / dtype_max
          )
          return (x_f32 / block_scale).astype(lhs_q_dtype), block_scale
        assert block_contract_scale is None
        block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
        block_scale = block_abs_max / dtype_max
        # If block_scale=0, it will cause division by zero and return either
        # NaN or Inf. Since this can cause numeric issue when downcasting to
        # quantized value, we convert them into 0.
        block_scale_inv = jnp.where(block_scale == 0, 0, 1 / block_scale)
        return (block_lhs * block_scale_inv).astype(lhs_q_dtype), block_scale

      assert q_block_size is not None
      k_ranges = [
          (start_k, min(cfgs.tiles.tile_k, start_k + q_block_size))
          for start_k in range(0, tile_k_end, q_block_size)
      ]
      hoisted_lhs_blocks = None
      if cfgs.lhs_hoist_quant:
        hoisted_lhs_blocks = [
            _quantize_lhs_block(start_k, end_k) for start_k, end_k in k_ranges
        ]

      # Without n outer loop, result of quantized matmul becomes available only
      # at the last iteration of the loop. This means [tile_m, tile_n] value
      # needs to be stored until the last iteration. By adding n outer loop,
      # result of [tile_m, mxu_size] becomes available at the end of every k
      # inner loop which can be used to pipeline subsequent VPU or VST ops with
      # MXU ops for the next [tile_m, mxu_size].
      step_k = (
          math.gcd(q_block_size, rhs_qbs)  # pyrefly: ignore[bad-argument-type]
          if cfgs.rhs_cfgs.should_dequantize_after_matmul
          else q_block_size
      )
      for start_n in range(0, rhs_tile_n, mxu_size):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
        for k_index, (start_k, end_k) in enumerate(k_ranges):
          block_rhs = rhs_block(start_k, end_k, start_n, end_n)
          if hoisted_lhs_blocks is not None:
            block_lhs_q, block_scale = hoisted_lhs_blocks[k_index]
          else:
            # Perform lhs quantization. Note that for every block_lhs,
            # same computation will be performed tiles_n//mxu_size times.
            # But we can let compiler perform CSE and avoid recomputation.
            block_lhs_q, block_scale = _quantize_lhs_block(start_k, end_k)

          # Unlike unquantized path, compiler may not perform implicit type
          # conversion due to numeric concerns. As this can cause unsupported
          # matmul error, explicit type conversion is performed.
          if not tpu_info.is_matmul_supported(lhs_q_dtype, block_rhs.dtype):
            block_rhs = block_rhs.astype(lhs_q_dtype)

          block_len = end_k - start_k
          sub_limit = min(block_len, tile_k_end - start_k)
          # Initialize to None rather than jnp.zeros to avoid emitting an extra
          # VPU add instruction on the first sub-block in Pallas/Mosaic lowering
          block_acc = acc_n if ext_lhs_scale_const_k else None
          for sub_k in range(0, sub_limit, step_k):  # pyrefly: ignore[bad-argument-type]
            sub_end_k = min(block_len, sub_k + step_k)  # pyrefly: ignore[unsupported-operation]
            sub_rhs = (
                block_rhs[:, sub_k:sub_end_k]
                if cfgs.transpose_rhs
                else block_rhs[sub_k:sub_end_k, :]
            )
            sub_acc = dot_rhs(
                block_lhs_q[:, sub_k:sub_end_k],
                sub_rhs,
                preferred_element_type,
            ).astype(acc_ref.dtype)

            # Apply rhs subchannel scale per quant block.
            if cfgs.rhs_cfgs.should_dequantize_after_matmul:
              b_id = (start_k + sub_k) // rhs_qbs  # pyrefly: ignore[unsupported-operation]
              rhs_scale_replicated = tiled_rhs_ref.get_scale(
                  replicate_size=bucket_m
              )[b_id, :, start_n : start_n + col_size]
              sub_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

            block_acc = sub_acc if block_acc is None else block_acc + sub_acc

          assert block_acc is not None
          if ext_lhs_scale_const_k:
            acc_n = block_acc
          else:
            block_acc *= block_scale.astype(acc_ref.dtype)
            acc_n += block_acc
        if ext_lhs_scale_const_k:
          assert lhs_scale is not None
          acc_n *= lhs_scale
        acc_list.append(acc_n)
      acc = jnp.concatenate(acc_list, axis=1)

    # Step 3: Output post-processing.
    if not is_first_k_step:
      acc += acc_ref[:bucket_m]
    acc_m = acc.shape[0]

    if is_last_k_step:
      if cfgs.lhs_cfgs.should_apply_post_matmul_scale:
        acc *= _get_lhs_scale_tile(acc.dtype)
      if cfgs.has_out_scale:
        acc *= _get_out_scale_tile(acc.dtype, target_width=acc.shape[1])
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
        # Mask out rows that do not belong to the current group.
        iota_shape = (
            (acc.shape[0], 1)
            if (acc.dtype.itemsize >= 2 and acc.shape[1] % num_lanes == 0)
            else acc.shape
        )
        iota = lax.broadcasted_iota(jnp.int32, iota_shape, 0)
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
    if cfgs.contract_scale_mode is ContractScaleMode.RHS_DEQUANT:
      if cfgs.rhs_dequant_cache:
        miss = _rhs_cache_miss(rhs_cache_refs, step, metadata_ref, cfgs)

        @jax.named_scope(f"bm{bucket_m}_first_last_dequant_from_codes")
        def matmul_first_last_dequant():
          _matmul(
              is_first_k_step=True,
              is_last_k_step=True,
              bucket_m=bucket_m,
              dequant_from_codes=True,
          )

        lax.cond(miss, matmul_first_last_dequant, matmul_first_last)
        return
      k_id = step.index[2]

      @jax.named_scope(f"bm{bucket_m}_first_dequant_from_codes")
      def matmul_first_dequant():
        _matmul(
            is_first_k_step=True,
            is_last_k_step=False,
            bucket_m=bucket_m,
            dequant_from_codes=True,
        )

      @jax.named_scope(f"bm{bucket_m}_last_dequant_from_codes")
      def matmul_last_dequant():
        _matmul(
            is_first_k_step=False,
            is_last_k_step=True,
            bucket_m=bucket_m,
            dequant_from_codes=True,
        )

      if num_k == 2:
        lax.cond(k_id == 0, matmul_first_dequant, matmul_last_dequant)
        return

      @jax.named_scope(f"bm{bucket_m}_mid_dequant_from_codes")
      def matmul_mid_dequant():
        _matmul(
            is_first_k_step=False,
            is_last_k_step=False,
            bucket_m=bucket_m,
            dequant_from_codes=True,
        )

      lax.cond(
          k_id == 0,
          matmul_first_dequant,
          lambda: lax.cond(
              k_id == (num_k - 1), matmul_last_dequant, matmul_mid_dequant
          ),
      )
      return
    if cfgs.dequant_rhs_in_vmem:
      if num_k == 1:
        matmul_first_last()
        return
      k_id = step.index[2]
      if num_k == 2:
        lax.cond(k_id == 0, matmul_first, matmul_last)
        return
      lax.cond(
          k_id == 0,
          matmul_first,
          lambda: lax.cond(k_id == (num_k - 1), matmul_last, matmul_mid),
      )
      return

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

    @pl.when(curr_num_gm == 1)
    def _store_single_gm():
      metadata_ref.gm_id_to_group_id[num_gm] = group_id
      metadata_ref.gm_id_to_m_offset[num_gm] = start_m_offset
      metadata_ref.gm_id_to_m_offset[num_gm + 1] = end_m_offset

    @pl.when(curr_num_gm > 1)
    def _store_multi_gm():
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

  zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
  out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
  row_size = zero_dma.shape[0]

  compute_start = metadata_ref.gm_id_to_m_offset[0]
  compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

  left_zero_start = 0
  left_zero_end = compute_start // dims.size_lhs_sublane
  left_zero_size = jnp.maximum(left_zero_end - left_zero_start, 0)

  right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
  right_zero_end = out_dma.shape[0]
  right_zero_size = jnp.maximum(right_zero_end - right_zero_start, 0)
  zero_size = left_zero_size + right_zero_size

  def fill_zero(i, carry, *, start, end):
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

    return carry + dma_size

  @pl.when(zero_size > 0)
  def _issue_zero_dmas():
    zero_ref[...] = jnp.zeros_like(zero_ref)
    left_num_loops = pl.cdiv(left_zero_size, row_size)
    right_num_loops = pl.cdiv(right_zero_size, row_size)
    lax.fori_loop(
        0,
        left_num_loops,
        functools.partial(fill_zero, start=left_zero_start, end=left_zero_end),
        0,
    )
    lax.fori_loop(
        0,
        right_num_loops,
        functools.partial(
            fill_zero, start=right_zero_start, end=right_zero_end
        ),
        0,
    )

  return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
  @pl.when(zero_size > 0)
  def _wait_zero_dmas():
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
    out_scale_ref: jax.Array | None,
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
    rhs_cache_refs: tuple[jax.Array, jax.Array] | None = None,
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
    out_scale_ref: Optional reference to the post-matmul `out_scale` HBM array.
    out_fusion_input_refs: References to HBM arrays closed over by the output
      fusion, or `()` when unfused.
    out_ref: Reference to the out.
    partial_out_ref: Reference to the partial output.
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    zero_ref: Scratch memory for storing zero values used in initialization.
    semaphore_ref: Semaphore for zero initialization DMAs.
    rhs_cache_refs: Optional `(rhs_cache_vmem_ref, rhs_cache_key_smem_ref)` pair
      when `cfgs.rhs_dequant_cache` is enabled.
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

  (lhs_spec, rhs_spec, partial_sum_spec, out_scale_spec), out_spec = (
      generate_block_specs(metadata_ref, cfgs, num_gm=num_gm)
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
    # rhs_ref uses static tiling thus reshape is not needed.
    lhs_value_in = lhs_ref.value.reshape(
        -1, cfgs.dims.size_lhs_sublane, lhs_ref.value.shape[-1]
    )
    lhs_in = LhsRef(value=lhs_value_in, scale=lhs_ref.scale)
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])

  lhs_in = dataclasses.replace(
      lhs_in,
      scale=cfgs.lhs_cfgs.scale_layout.reshape_hbm(
          lhs_in.scale, cfgs.dims.size_lhs_sublane
      ),
  )

  out_scale_in = out_scale_ref
  if cfgs.is_row_out_scale:
    assert out_scale_in is not None
    out_scale_in = out_scale_in.reshape(
        -1, cfgs.dims.size_lhs_sublane, out_scale_in.shape[-1]
    )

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
      in_specs=(
          lhs_spec,
          rhs_spec,
          partial_sum_spec,
          out_scale_spec,
          out_fusion_input_specs,
      ),
      out_specs=out_spec,
      core_axis_name=core_axis_name,
      dimension_semantics=dimension_semantics,
      _explicit_indices=True,
  )

  # With a partial sum, `out_ref` is initialized with it and accumulated into in
  # place.
  partial_sum_in = out_in if cfgs.has_partial_sum else None
  scratches: list[Any] = [partial_out_ref, acc_ref, metadata_ref]
  if cfgs.rhs_dequant_cache:
    assert rhs_cache_refs is not None
    rhs_cache_refs[1][0] = jnp.int32(-1)
    scratches.append(rhs_cache_refs)
  pipeline_fn(
      lhs_in,
      rhs_ref,
      partial_sum_in,
      out_scale_in,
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
  return calculate_tiling(
      req.dims,
      req.lhs_cfgs,
      req.rhs_cfgs,
      req.vmem_limit_bytes,
      req.fuse_act,
      req.has_partial_sum,
      req.is_out_fused,
      req.rhs_dequant_dtype,
      req.contract_scale_mode,
      req.has_row_out_scale,
      req.out_dtype,
  )


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    has_partial_sum: bool = False,
    is_out_fused: bool = False,
    rhs_dequant_dtype: jnp.dtype | None = None,
    contract_scale_mode: ContractScaleMode = ContractScaleMode.NONE,
    has_row_out_scale: bool = False,
    out_dtype: jnp.dtype | None = None,
) -> TileSizes:
  """Calculate optimal tile sizes for GMM kernel."""
  is_rhs_contract_dequant = (
      contract_scale_mode is ContractScaleMode.RHS_DEQUANT
  )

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
  # The 8-bit MXU path runs at 2x the bf16 rate whether lhs is quantized online
  # or runs an 8-bit-or-less matmul directly with pre-quantized operands.
  is_prequantized_8bit_matmul = (
      lhs_bits <= 8
      and rhs_bits <= 8
      and (
          tpu_info.is_matmul_supported(lhs_dtype, rhs_dtype)
          or is_manually_cast_matmul_dtype_combo(lhs_dtype, rhs_dtype)
      )
  )
  if lhs_cfgs.should_quantize or is_prequantized_8bit_matmul:
    tile_m *= 2
  min_tile_m = dims.size_lhs_sublane
  if rhs_cfgs.is_block_scaled and dims.size_m > 0:
    min_tile_m = min(
        dims.size_m, max(dims.size_lhs_sublane, 2 * tpu_info.num_sublanes)
    )
  tile_m = max(min(tile_m, dims.size_m), min_tile_m)
  if min_tile_m > 0:
    tile_m = min(align_to(tile_m, min_tile_m), dims.size_m)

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
    if rhs_cfgs.is_block_scaled:
      assert lhs_cfgs.quant_dtype is not None
      try:
        block_scaled.check_tile_k(tk, dims.size_k, lhs_cfgs.quant_dtype)
      except ValueError:
        return False
      return True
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
  tile_k = (
      dims.size_k
      if rhs_cfgs.is_block_scaled
      else align_to(dims.size_k, num_lanes)
  )
  tile_n = align_to(size_n_per_rhs, num_lanes)

  def _gmm_vmem_estimate(
      tm: int, tn: int, tk: int, lhs_buffer_count: int = 2
  ) -> int:
    # 1. LHS tile (double- or triple-buffered HBM load)
    lhs_vmem = lhs_buffer_count * tm * tk * lhs_bits // 8
    lhs_vmem += lhs_cfgs.scale_layout.vmem_bytes(tm, tk, num_lanes)
    # If LHS is quantized on-the-fly, we need an extra single-buffered cast
    # buffer in VMEM.
    if lhs_cfgs.should_quantize:
      lhs_quant_bits = jax.dtypes.itemsize_bits(lhs_cfgs.quant_dtype)  # pyrefly: ignore[bad-argument-type]
      lhs_vmem += tm * tk * lhs_quant_bits // 8
      if rhs_cfgs.is_block_scaled:
        assert lhs_cfgs.quant_dtype is not None
        lhs_vmem += block_scaled.activation_scale_vmem_bytes(
            tm, tk, dtype=lhs_cfgs.quant_dtype
        )

    # 2. RHS tile (triple-buffered, includes scale and bias if present)
    # If fuse_act is enabled, we have both gate and up weights,
    # so RHS memory is doubled.
    rhs_weight_vmem = tk * tn * rhs_bits // 8
    rhs_scale_vmem = 0
    num_quant_blocks_per_tile_k = 0
    if rhs_cfgs.is_block_scaled:
      assert lhs_cfgs.quant_dtype is not None
      rhs_scale_vmem = (
          block_scaled.kernel_scale_rows(tk, dtype=lhs_cfgs.quant_dtype) * tn
      )
    elif rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
      num_quant_blocks_per_tile_k = (
          1
          if rhs_cfgs.quant_block_size == dims.size_k
          else pl.cdiv(tk, rhs_cfgs.quant_block_size)
      )
      # Mosaic pads the 1-sublane `(None, num_blocks, 1, tn)` f32 scale block
      # to `num_sublanes` sublanes per block.
      rhs_scale_vmem = (
          num_quant_blocks_per_tile_k * tpu_info.num_sublanes * tn * 4
      )
    elif contract_scale_mode is not ContractScaleMode.NONE:
      # Mosaic pads the 1-sublane `(None, 1, tk)` f32 scale block to
      # `num_sublanes` sublanes.
      rhs_scale_vmem = tpu_info.num_sublanes * tk * 4
    rhs_bias_vmem = 0
    if rhs_cfgs.has_bias:
      rhs_bias_vmem = tn * 4
    total_groups = max(1, dims.size_group, dims.size_lhs_group)
    has_lookahead = _uses_rhs_lookahead(
        tpu_generation=tpu_generation,
        rhs_buffer_count=3,
        fuse_act=fuse_act,
        has_rhs_scale=rhs_cfgs.has_scale,
        avg_group_size=dims.size_m // total_groups,
    )
    rhs_bias_buffers = 3 if has_lookahead else 2
    if (
        has_lookahead
        and rhs_cfgs.has_scale
        and not rhs_cfgs.is_block_scaled
        and num_quant_blocks_per_tile_k <= 4
    ):
      rhs_scale_buffers = 3
    else:
      rhs_scale_buffers = 2
    rhs_vmem = fuse_act_factor * (
        3 * rhs_weight_vmem
        + rhs_scale_buffers * rhs_scale_vmem
        + rhs_bias_buffers * rhs_bias_vmem
    )
    if rhs_cfgs.dequant_in_vmem:
      # One in-flight N-strip: f32 `codes * scale` plus its dequant-dtype cast.
      dequant_dt = rhs_dequant_dtype or lhs_dtype
      strip_n = min(tpu_info.mxu_column_size, fuse_act_factor * tn)
      rhs_vmem += (
          tk * strip_n * (4 + jax.dtypes.itemsize_bits(dequant_dt) // 8)
      )
    elif is_rhs_contract_dequant and tk == dims.size_k:
      dequant_dt = rhs_dequant_dtype or lhs_dtype
      dequant_bytes = jax.dtypes.itemsize_bits(dequant_dt) // 8
      rhs_vmem += tk * tn * dequant_bytes

    # 3. Accumulator: retain the full accumulator estimate even on single-K
    # tiles where `acc_ref` scratch is elided, leaving headroom for Mosaic's
    # live matmul output VMEM stack spill across row masking and casting.
    acc_cols = fuse_act_factor * tn
    if (
        lhs_cfgs.quant_dtype is not None
        and not rhs_cfgs.is_block_scaled
        and contract_scale_mode is not ContractScaleMode.LHS_SCALE
    ):
      acc_dtype_bytes = 2
    else:
      acc_dtype_bytes = 4
    acc_vmem = tm * acc_cols * acc_dtype_bytes

    # 4. Output tile (double-buffered) and partial sum tile (double-buffered)
    # TODO: Account for multiple fused outputs (and their dtypes /
    # epilogue side inputs) when estimating output VMEM.
    resolved_out_dtype = out_dtype or lhs_cfgs.dtype
    out_dtype_bytes = max(1, jax.dtypes.itemsize_bits(resolved_out_dtype) // 8)
    out_vmem = 2 * tm * tn * out_dtype_bytes
    if has_row_out_scale:
      out_vmem += 2 * tm * num_lanes * 4
    partial_sum_vmem = 2 * tm * tn * out_dtype_bytes if has_partial_sum else 0

    return lhs_vmem + rhs_vmem + acc_vmem + out_vmem + partial_sum_vmem

  # Multiple k tiles will introduce accumulation overhead. Thus, we first try
  # to fit the tensors into vmem by only adjusting tile_n.

  # Decrease tile_n until total memory fits in vmem limit.
  last_valid_n = (num_n_tiles, tile_n)
  while (
      _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
      or (is_rhs_contract_dequant and size_n_per_rhs % tile_n != 0)
  ) and tile_n > max(tile_n_limit, num_lanes):
    num_n_tiles += 1
    tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles
    if (
        tile_n < last_valid_n[1]
        and tile_n >= tile_n_limit
        and (not is_rhs_contract_dequant or size_n_per_rhs % tile_n == 0)
    ):
      last_valid_n = (num_n_tiles, tile_n)

  # If we overshot the floor or ended on an indivisible tile_n for
  # RHS_DEQUANT, step back to the last valid split.
  if tile_n < tile_n_limit or (
      is_rhs_contract_dequant and size_n_per_rhs % tile_n != 0
  ):
    num_n_tiles, tile_n = last_valid_n

  # In MegaCore mode only the n grid dimension is split across TensorCores (see
  # `kernel_main`), so use a multiple of `num_cores` n tiles to keep every core
  # busy. Fused outputs and `RHS_DEQUANT` require exact `tile_n`
  # divisibility (see `gmm_fuser` and `make_gmm_configs`).
  num_cores = get_num_cores(tpu_info)
  if num_cores > 1 and num_n_tiles % num_cores:
    split = split_for_cores(
        size_n_per_rhs,
        num_n_tiles,
        num_cores,
        num_lanes,
        tile_n_limit,
        allow_padding=not (is_out_fused or is_rhs_contract_dequant),
    )
    if split is not None:
      num_n_tiles, tile_n = split

  # If memory is STILL exceeded after tile_n adjustment, we must decrease
  # tile_k.
  last_valid_k = tile_k
  if _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes:
    if rhs_cfgs.is_block_scaled:
      assert lhs_cfgs.quant_dtype is not None
      k_step = block_scaled.tile_k_step(lhs_cfgs.quant_dtype)
      while (
          _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
          or not _is_tile_k_quant_block_compatible(tile_k)
      ) and tile_k > k_step:
        num_k_tiles += 1
        next_tk = align_to(dims.size_k, num_k_tiles * k_step) // num_k_tiles
        next_tk = (next_tk // k_step) * k_step
        tile_k = (
            min(next_tk, tile_k - k_step) if next_tk >= tile_k else next_tk
        )
        if _is_tile_k_quant_block_compatible(tile_k):
          last_valid_k = tile_k
    else:
      # Decrease tile_k until total memory fits in vmem limit and tile_k is
      # valid.
      while (
          _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
          or not _is_tile_k_quant_block_compatible(tile_k)
          or (is_rhs_contract_dequant and dims.size_k % tile_k != 0)
      ) and tile_k > num_lanes:
        num_k_tiles += 1
        tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

  if rhs_cfgs.is_block_scaled:
    if not _is_tile_k_quant_block_compatible(tile_k):
      tile_k = last_valid_k
    while (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
        and min_tile_m > 0
        and tile_m > min_tile_m
    ):
      next_tile_m = max(min_tile_m, (tile_m // 2 // min_tile_m) * min_tile_m)
      if next_tile_m == tile_m:
        break
      tile_m = next_tile_m
    if _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes:
      final_estimate = _gmm_vmem_estimate(tile_m, tile_n, tile_k)
      raise ValueError(
          f"Could not find valid block-scaled tile sizes for {dims=} and"
          f" {final_estimate=} (limit: {vmem_limit_bytes})."
      )
  elif (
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
  max_num_buckets = 2 if tpu_generation >= 8 else 4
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
  # On TPU v5e, tile_m above 256 makes the kernel up to 2.5x slower once the
  # weight tile has more than 2**22 elements (e.g. 2176x2048 or 4096x2048),
  # even with a single bucket. Smaller weight tiles keep the full growth: with
  # f32 weights and ~1k rows per group, tile_m=512 is 10-16% faster than 256
  # there, as each step's matmul hides more of the next group's weight fetch.
  if (
      getattr(tpu_info, "chip_version", None) == pltpu.ChipVersion.TPU_V5E
      and tile_k * tile_n * fuse_act_factor > 2**22
  ):
    max_tile_m = min(max_tile_m, 256)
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


def _default_out_dtype(
    lhs_dtype: jnp.dtype,
    rhs_scale: jax.Array | None,
    *,
    use_block_scaled_matmul: bool = False,
) -> jnp.dtype:
  if (
      use_block_scaled_matmul
      and is_block_scaled_scale(rhs_scale)
      and jnp.dtype(lhs_dtype) in block_scaled.DTYPES
  ):
    return jnp.bfloat16.dtype
  return jnp.dtype(lhs_dtype)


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
    out_scale: jax.Array | None = None,
    use_block_scaled_matmul: bool = False,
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
    expected_dtype = (
        _default_out_dtype(
            lhs.dtype,
            rhs_scale,
            use_block_scaled_matmul=use_block_scaled_matmul,
        )
        if out_dtype is None
        else jnp.dtype(out_dtype)
    )
    if partial_sum.dtype != expected_dtype:
      raise ValueError(
          f"partial_sum dtype ({partial_sum.dtype}) must match output dtype"
          f" ({expected_dtype})."
      )
  if use_block_scaled_matmul:
    gmm_util.validate_block_scaled_inputs(
        lhs,
        rhs,
        rhs_scale,
        size_group=size_group,
        size_k=size_k,
        size_n=size_n,
        fuse_act=fuse_act,
        maybe_quantize_lhs=maybe_quantize_lhs,
        lhs_scale=lhs_scale,
        lhs_quant_dtype=lhs_quant_dtype,
    )
  elif rhs_scale is not None:
    if rhs_scale.ndim != 4:
      raise ValueError(f"rhs_scale must be 4D, got shape {rhs_scale.shape}.")
    num_quant_blocks = rhs_scale.shape[1]
    assert rhs_scale.shape == (size_group, num_quant_blocks, 1, size_n), (
        f"rhs_scale shape {rhs_scale.shape}. Expecting ({size_group},"
        f" {num_quant_blocks}, 1, {size_n})"
    )
    assert size_k % num_quant_blocks == 0

  if lhs_scale is not None and not use_block_scaled_matmul:
    if is_block_scaled_scale(lhs_scale):
      raise NotImplementedError(
          "Block-scaled float8_e8m0fnu lhs_scale requires"
          " use_block_scaled_matmul=True."
      )
    _validate_row_or_scalar_scale_shape(lhs_scale, size_m, "lhs_scale")
  if out_scale is not None:
    _validate_row_or_scalar_scale_shape(out_scale, size_m, "out_scale")

  assert group_offset.shape == (1,)

  if lhs_quant_dtype is not None and not use_block_scaled_matmul:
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

  size_lhs_sublane = _get_lhs_sublane_size(
      lhs.dtype,
      size_m,
      gmm_util.make_lhs_scale_layout(
          lhs_scale, use_block_scaled_matmul=use_block_scaled_matmul
      ),
  )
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

  lhs_bytes = (
      dims.size_m * dims.size_k * jax.dtypes.itemsize_bits(lhs_dtype) // 8
  )
  lhs_bytes += cfgs.lhs_cfgs.scale_layout.hbm_bytes(dims.size_m, dims.size_k)

  rhs_size = dims.size_group * dims.size_k * dims.size_n
  rhs_bytes = rhs_size * rhs_bits // 8
  if cfgs.rhs_cfgs.has_scale:
    if cfgs.rhs_cfgs.is_block_scaled:
      assert cfgs.rhs_cfgs.scale_rows is not None
      rhs_bytes += dims.size_group * cfgs.rhs_cfgs.scale_rows * dims.size_n
    else:
      num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]
      rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * fp32_bytes
  elif cfgs.contract_scale_mode is not ContractScaleMode.NONE:
    rhs_bytes += dims.size_group * dims.size_k * fp32_bytes
  if cfgs.rhs_cfgs.has_bias:
    rhs_bytes += dims.size_group * dims.size_n * fp32_bytes

  out_bytes = dims.size_m * cfgs.out_size_n * cfgs.out_dtype.itemsize
  if cfgs.has_out_scale and cfgs.is_row_out_scale:
    out_bytes += dims.size_m * fp32_bytes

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
  if (
      cfgs.lhs_cfgs.should_quantize
      and cfgs.lhs_cfgs.quant_block_size != _DEFAULT_LHS_QUANT_BLOCK_SIZE
  ):
    scope_name += f"-lqbs_{cfgs.lhs_cfgs.quant_block_size}"
  if cfgs.lhs_f32_scale:
    scope_name += "-lf32s"
  if cfgs.lhs_hoist_quant:
    scope_name += "-lhoist"
  if cfgs.has_out_scale:
    scope_name += "-os"
  if cfgs.dequant_rhs_in_vmem:
    scope_name += "-rhs_vmem_dq"
  if cfgs.contract_scale_mode is ContractScaleMode.RHS_DEQUANT:
    scope_name += "-rhs_cdq"
  elif cfgs.contract_scale_mode is ContractScaleMode.LHS_SCALE:
    scope_name += "-rhs_cs"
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
    is_out_fused: bool = False,
    lhs_quant_block_size: int | None = None,
    lhs_f32_scale: bool = False,
    lhs_hoist_quant: bool = False,
    out_scale: jax.Array | None = None,
    dequant_rhs_in_vmem: bool = False,
    rhs_contract_scale: jax.Array | None = None,
    rhs_dequant_dtype: jax.typing.DTypeLike | None = None,
    use_block_scaled_matmul: bool = False,
):
  """Fills the GMM config for the GMM kernel."""
  num_lanes = pltpu.get_tpu_info().num_lanes
  _validate_lhs_quant_block_size(lhs_quant_block_size, num_lanes)
  if rhs_contract_scale is not None and dequant_rhs_in_vmem:
    raise ValueError(
        "Cannot specify both rhs_contract_scale and dequant_rhs_in_vmem=True."
    )
  if dequant_rhs_in_vmem and rhs_scale is None:
    raise ValueError("dequant_rhs_in_vmem=True requires rhs_scale.")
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
      out_scale=out_scale,
      use_block_scaled_matmul=use_block_scaled_matmul,
  )

  is_fp8_rhs = (
      jax.dtypes.itemsize_bits(rhs.dtype) == 8
      and jnp.issubdtype(rhs.dtype, jnp.floating)
  )
  # Route W8A8, non-transposed, non-float8, and unaligned shapes to LHS-side
  # scaling so they work without the VMEM weight dequantization cache.
  if rhs_contract_scale is None:
    contract_scale_mode = ContractScaleMode.NONE
  elif rhs_dequant_dtype is not None or (
      transpose_rhs
      and is_fp8_rhs
      and lhs_quant_dtype is None
      and dims.size_k % num_lanes == 0
      and dims.size_n % num_lanes == 0
  ):
    contract_scale_mode = ContractScaleMode.RHS_DEQUANT
  else:
    contract_scale_mode = ContractScaleMode.LHS_SCALE

  rhs_is_block_scaled = use_block_scaled_matmul and is_block_scaled_scale(
      rhs_scale
  )
  if rhs_scale is not None:
    has_scale = True
    rhs_quant_dtype = rhs_quant_dtype or rhs.dtype
    if rhs_is_block_scaled:
      block_size = None
      scale_rows = rhs_scale.shape[1]
    else:
      num_blocks = rhs_scale.shape[1]
      block_size = dims.size_k // num_blocks
      scale_rows = None
  else:
    has_scale = False
    block_size = dims.size_k
    scale_rows = None

  rhs_cfgs = InputConfigs(
      quant_dtype=rhs_quant_dtype,
      quant_block_size=block_size,
      dtype=rhs.dtype,
      has_bias=rhs_bias is not None,
      has_scale=has_scale,
      is_transposed=transpose_rhs,
      dequant_in_vmem=dequant_rhs_in_vmem,
      is_block_scaled=rhs_is_block_scaled,
      scale_rows=scale_rows,
  )

  if (
      rhs_cfgs.should_dequantize_before_matmul or dequant_rhs_in_vmem
  ) and jnp.issubdtype(lhs.dtype, jnp.integer):
    raise ValueError(
        "Pre-matmul rhs dequantization casts rhs scales to floating point,"
        f" which is not supported for integer lhs dtypes ({lhs.dtype})."
    )

  lhs_is_8bit_or_less = jax.dtypes.itemsize_bits(lhs.dtype) <= 8
  lhs_q_dtype = None
  if rhs_cfgs.is_block_scaled:
    lhs_q_dtype = gmm_util.resolve_block_scaled_lhs_dtype(
        lhs.dtype, rhs.dtype, lhs_quant_dtype
    )
  elif maybe_quantize_lhs and (
      rhs_cfgs.should_dequantize_after_matmul
      or (
          contract_scale_mode is ContractScaleMode.LHS_SCALE
          and lhs_quant_dtype is not None
      )
  ):
    if lhs_quant_dtype is not None:
      lhs_q_dtype = jnp.dtype(lhs_quant_dtype)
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
  # A <=8-bit lhs is already quantized: never requantize it, but mark it with
  # quant_dtype == dtype (see InputConfigs.has_scale comment) whenever the
  # 8-bit MXU path engages, so acc_dtype matches existing and online
  # quantization (`should_quantize` stays False).
  if lhs_is_8bit_or_less and lhs_q_dtype is not None:
    lhs_q_dtype = jnp.dtype(lhs.dtype)

  if (
      lhs_scale is not None
      and rhs_contract_scale is None
      and maybe_quantize_lhs
      and not lhs_is_8bit_or_less
      and lhs_q_dtype is None
  ):
    raise ValueError(
        "lhs_scale with unquantized lhs requires lhs quantization to engage"
        " (needs a post-matmul quantized rhs, i.e. rhs_scale with quant"
        " block >= mxu_column_size, on fp8/int8-capable hardware)."
    )
  has_lhs_scale = lhs_scale is not None
  lhs_is_block_scaled = rhs_cfgs.is_block_scaled and is_block_scaled_scale(
      lhs_scale
  )
  is_row_lhs_scale = (
      lhs_scale is not None
      and not lhs_is_block_scaled
      and lhs_scale.shape != (1, 1)
  )
  has_out_scale = out_scale is not None
  is_row_out_scale = out_scale is not None and out_scale.shape != (1, 1)
  if lhs_quant_block_size is None:
    resolved_lhs_qbs = _DEFAULT_LHS_QUANT_BLOCK_SIZE
  elif lhs_quant_block_size == 0:
    resolved_lhs_qbs = dims.size_k
  else:
    resolved_lhs_qbs = lhs_quant_block_size

  lhs_scale_layout = gmm_util.make_lhs_scale_layout(
      lhs_scale,
      quant_dtype=lhs_q_dtype,
      use_block_scaled_matmul=rhs_cfgs.is_block_scaled,
  )
  lhs_cfgs = InputConfigs(
      quant_dtype=lhs_q_dtype,
      # Input quantization involves reading all elements in a block to compute
      # scale value. Since this operation is very memory intensive, we use a
      # block size that is small enough to minimize memory overhead but large
      # enough to minimize compute overhead of quantization.
      quant_block_size=resolved_lhs_qbs,
      dtype=lhs.dtype,
      has_scale=has_lhs_scale,
      is_row_scale=is_row_lhs_scale,
      is_block_scaled=lhs_is_block_scaled,
      scale_layout=lhs_scale_layout,
  )

  resolved_rhs_dequant_dtype: jnp.dtype | None = None
  if rhs_contract_scale is not None:
    if rhs_scale is not None or rhs_bias is not None or fuse_act is not None:
      raise NotImplementedError(
          "rhs_contract_scale does not support rhs_scale, rhs_bias, or"
          " fuse_act."
      )
    if lhs_scale is not None:
      raise NotImplementedError(
          "rhs_contract_scale requires an unscaled, unquantized lhs"
          " (does not support lhs_scale)."
      )
    if (
        not jnp.issubdtype(lhs.dtype, jnp.floating)
        or jax.dtypes.itemsize_bits(lhs.dtype) < 16
    ):
      raise NotImplementedError(
          "rhs_contract_scale requires an unscaled, unquantized lhs"
          f" (floating-point with at least 16 bits); got {lhs.dtype}."
      )
    valid_contract_shapes = (
        (dims.size_group, 1, dims.size_k),
        (dims.size_group, 1, 1, dims.size_k),
    )
    if rhs_contract_scale.shape not in valid_contract_shapes:
      raise ValueError(
          "rhs_contract_scale must have shape"
          f" {(dims.size_group, 1, dims.size_k)} or"
          f" {(dims.size_group, 1, 1, dims.size_k)}; got"
          f" {rhs_contract_scale.shape}."
      )
    if contract_scale_mode is ContractScaleMode.RHS_DEQUANT:
      if not transpose_rhs:
        raise NotImplementedError(
            "rhs_contract_scale with VMEM RHS dequantization requires"
            " transpose_rhs=True."
        )
      if lhs_quant_dtype is not None or lhs_cfgs.should_quantize:
        raise NotImplementedError(
            "rhs_contract_scale with VMEM RHS dequantization requires an"
            " unscaled, unquantized lhs."
        )
      if not is_fp8_rhs:
        raise ValueError(
            f"rhs_contract_scale requires float8 rhs codes; got {rhs.dtype}."
        )
  if dequant_rhs_in_vmem and (
      lhs_is_8bit_or_less
      or lhs_quant_dtype is not None
      or lhs_cfgs.should_quantize
  ):
    raise ValueError(
        "dequant_rhs_in_vmem=True is not supported with quantized or <=8-bit"
        f" lhs; got lhs.dtype={lhs.dtype}, lhs_quant_dtype="
        f"{lhs_quant_dtype or lhs_cfgs.quant_dtype}."
    )
  if (
      contract_scale_mode is ContractScaleMode.RHS_DEQUANT
      or dequant_rhs_in_vmem
  ):
    resolved_rhs_dequant_dtype = jnp.dtype(
        lhs.dtype if rhs_dequant_dtype is None else rhs_dequant_dtype
    )
    if not jnp.issubdtype(resolved_rhs_dequant_dtype, jnp.floating):
      raise ValueError(
          "rhs_dequant_dtype must be a floating-point dtype; got"
          f" {resolved_rhs_dequant_dtype}."
      )
  elif rhs_dequant_dtype is not None:
    raise ValueError(
        "rhs_dequant_dtype requires rhs_contract_scale or"
        " dequant_rhs_in_vmem=True."
    )

  if out_dtype is None:
    out_dtype = _default_out_dtype(
        lhs.dtype,
        rhs_scale,
        use_block_scaled_matmul=use_block_scaled_matmul,
    )

  if acc_dtype is None:
    if (
        lhs_cfgs.quant_dtype is None
        or rhs_cfgs.is_block_scaled
        or contract_scale_mode is ContractScaleMode.LHS_SCALE
    ):
      # Per-channel contract scales can span wide dynamic ranges across K
      # blocks, where bfloat16 accumulation loses precision.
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
            rhs_dequant_dtype=resolved_rhs_dequant_dtype,
            contract_scale_mode=contract_scale_mode,
            has_row_out_scale=is_row_out_scale,
            out_dtype=jnp.dtype(out_dtype),
        )
    )

  if (
      (dequant_rhs_in_vmem or rhs_cfgs.should_dequantize_before_matmul)
      and rhs_scale is not None
      and block_size is not None
      and rhs_scale.shape[1] > 1
      and tiles.tile_k % block_size != 0
      and block_size % tiles.tile_k != 0
  ):
    mode = (
        "dequant_rhs_in_vmem=True"
        if dequant_rhs_in_vmem
        else "Pre-matmul rhs dequantization"
    )
    raise ValueError(
        f"{mode} requires tile_k ({tiles.tile_k}) to be a"
        f" multiple or divisor of rhs quant_block_size ({block_size})."
    )

  if not has_lhs_scale and lhs_cfgs.should_quantize:
    if lhs_quant_block_size == 0 and tiles.tile_k != dims.size_k:
      raise NotImplementedError(
          "lhs_quant_block_size=0 (full-K dynamic lhs quantization) requires a"
          f" single K tile (tile_k == size_k); got {tiles=}, {dims=}."
      )
    if (
        lhs_quant_block_size is not None
        and lhs_quant_block_size > 0
        and tiles.tile_k < min(dims.size_k, lhs_quant_block_size)
    ):
      raise NotImplementedError(
          f"lhs_quant_block_size={lhs_quant_block_size} exceeds tile_k="
          f"{tiles.tile_k} with size_k={dims.size_k}; got {tiles=}, {dims=}."
      )

  if contract_scale_mode is ContractScaleMode.RHS_DEQUANT:
    if (
        tiles.tile_n % 32 != 0
        or tiles.tile_k % num_lanes != 0
        or dims.size_n % tiles.tile_n != 0
        or dims.size_k % tiles.tile_k != 0
    ):
      raise NotImplementedError(
          f"rhs_contract_scale requires tile_n % 32 == 0, tile_k % {num_lanes}"
          " == 0, and whole tiles dividing size_n and size_k; got"
          f" {tiles=}, {dims=}."
      )

  resolved_lhs_f32_scale = bool(lhs_f32_scale) or (
      contract_scale_mode is ContractScaleMode.LHS_SCALE
      and lhs_cfgs.should_quantize
  )
  if rhs_cfgs.is_block_scaled:
    assert lhs_q_dtype is not None
    block_scaled.check_tile_k(tiles.tile_k, dims.size_k, lhs_q_dtype)
    if tiles.tile_m < dims.size_lhs_sublane:
      raise ValueError(
          f"Block-scaled tile_m ({tiles.tile_m}) must be >= size_lhs_sublane"
          f" ({dims.size_lhs_sublane})."
      )
    if dims.size_lhs_sublane > 0 and (
        tiles.tile_m % dims.size_lhs_sublane != 0
        or tiles.bucket_base % dims.size_lhs_sublane != 0
    ):
      raise ValueError(
          f"Block-scaled tile_m ({tiles.tile_m}) and bucket_base"
          f" ({tiles.bucket_base}) must be multiples of size_lhs_sublane"
          f" ({dims.size_lhs_sublane})."
      )
    if tiles.tile_n % num_lanes != 0:
      raise ValueError(
          f"Block-scaled tile_n ({tiles.tile_n}) must be a multiple of"
          f" num_lanes ({num_lanes})."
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
      lhs_f32_scale=resolved_lhs_f32_scale,
      lhs_hoist_quant=bool(lhs_hoist_quant),
      dequant_rhs_in_vmem=bool(dequant_rhs_in_vmem),
      contract_scale_mode=contract_scale_mode,
      rhs_dequant_dtype=resolved_rhs_dequant_dtype,
      has_out_scale=has_out_scale,
      is_row_out_scale=is_row_out_scale,
  )


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
  """Returns flattened Pallas metadata for `cfgs`, omitting unset flags."""
  cfgs_dict = dataclasses.asdict(cfgs)
  ret = {}
  for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
    key = jax.tree_util.keystr(path, simple=True, separator=".")
    if key == "lhs_f32_scale" and not cfgs.lhs_f32_scale:
      continue
    if key == "lhs_hoist_quant" and not cfgs.lhs_hoist_quant:
      continue
    if key == "dequant_rhs_in_vmem" and not cfgs.dequant_rhs_in_vmem:
      continue
    if key == "contract_scale_mode":
      if cfgs.contract_scale_mode is ContractScaleMode.NONE:
        continue
      ret[key] = cfgs.contract_scale_mode.value
      if cfgs.contract_scale_mode is ContractScaleMode.RHS_DEQUANT:
        # Downstream callers match "rhs_contract_dequant" in lowered metadata.
        ret["rhs_contract_dequant"] = True
      continue
    if key == "rhs_dequant_dtype" and cfgs.rhs_dequant_dtype is None:
      continue
    if key in ("has_out_scale", "is_row_out_scale") and not val:
      continue
    if key in ("lhs_cfgs.is_row_scale", "rhs_cfgs.is_row_scale") and not val:
      continue
    if (
        key in ("lhs_cfgs.dequant_in_vmem", "rhs_cfgs.dequant_in_vmem")
        and not val
    ):
      continue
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
        "zero_initialize",
        "fuse_act",
        "transpose_rhs",
        "lhs_quant_block_size",
        "lhs_f32_scale",
        "lhs_hoist_quant",
        "dequant_rhs_in_vmem",
        "rhs_dequant_dtype",
        "use_block_scaled_matmul",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n] (or [size_group, size_n, size_k] if transpose_rhs)
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | int | None = None,  # int32[1]
    lhs_scale: jax.Array | None = None,  # [1, 1] or [size_m, 1]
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
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    transpose_rhs: bool = False,
    lhs_quant_block_size: int | None = None,
    lhs_f32_scale: bool = False,
    lhs_hoist_quant: bool = False,
    out_scale: jax.Array | None = None,  # [1, 1] or [size_m, 1]
    dequant_rhs_in_vmem: bool = False,
    rhs_contract_scale: jax.Array | None = None,  # [size_group, 1, size_k]
    rhs_dequant_dtype: jax.typing.DTypeLike | None = None,
    fusion_spec: GmmFusionSpecProtocol | None = None,
    use_block_scaled_matmul: bool = False,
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
    lhs_scale: Optional per-tensor `[1, 1]` or per-row (`[size_m]` or
      `[size_m, 1]`) scale. When `maybe_quantize_lhs` quantizes an unquantized
      `lhs`, `lhs_scale` calibrates `lhs` and scales the matmul output back.
      When `lhs` is already 8-bit or `maybe_quantize_lhs=False`, `lhs_scale`
      scales the matmul output directly before `rhs_bias` / `partial_sum`.
    partial_sum: Optional. Partial sums of shape [size_m, size_n], added to the
      matmul result inside the kernel (after rhs_bias). This avoids a separate
      HBM round-trip when a GMM is accumulated in chunks, e.g. along k. Must
      have the output dtype; the output is written in place over this buffer.
      Not supported together with fuse_act.
    tile_info: The tile sizes, or a function that takes a `TilingRequest` and
      returns them.
    vmem_limit_bytes: Optional vmem limit in bytes.
    precision: Unused. Exists for compatibility reasons.
    preferred_element_type: Optional jnp.dtype for the output matrix.
    acc_dtype: Optional jnp.dtype for the accumulator.
    maybe_quantize_lhs: Quantize lhs if set to True and rhs is quantized (unless
      `lhs` is already 8-bit or narrower).
    lhs_quant_dtype: Optional jnp.dtype to use for quantizing lhs.
    rhs_quant_dtype: Optional jnp.dtype to use for quantizing rhs.
    zero_initialize: Whether to initialize unvisited output elements to zero.
    fuse_act: Activation function to fuse with GMM, None if no fusion.
    transpose_rhs: Whether to transpose rhs in-core without HBM transposition.
    lhs_quant_block_size: Optional K block size for in-kernel dynamic lhs
      quantization (`None` for default `512`, `0` for full-K `size_k` on a
      single K tile, or a positive multiple of `num_lanes`).
    lhs_f32_scale: If True, compute dynamic lhs quantization block scales in
      `float32` (`max(absmax, 1e-12) / dtype_max`) instead of `bfloat16`. Always
      enabled for LHS-side `rhs_contract_scale` with online `lhs` quantization.
    lhs_hoist_quant: If True, quantize each lhs K block once per tile outside
      the N strip loop.
    out_scale: Optional per-tensor `[1, 1]` or per-row (`[size_m]` or
      `[size_m, 1]`) post-matmul scale applied to the accumulator
      `(lhs @ rhs) * out_scale` before `rhs_bias`, `partial_sum`, `fuse_act`,
      and fused epilogues. Orthogonal to `lhs_scale`, dynamic online `lhs`
      quantization, and `rhs_contract_scale`.
    dequant_rhs_in_vmem: If True, stream quantized `rhs` and `rhs_scale` into
      VMEM and dequantize to `rhs_dequant_dtype` (default `lhs.dtype`) before
      performing an unquantized MXU matmul. The MXU sees exactly the weights of
      dequantizing in HBM,
      `(rhs.astype(float32) * rhs_scale).astype(rhs_dequant_dtype)` (e.g. for
      fake-quant training), and the output matches a `gmm_v2` call on those
      weights bit-for-bit at the same tiling when `tile_k <= size_k`. Slower
      than post-matmul scaling (`maybe_quantize_lhs=False`), which applies
      `rhs_scale` in `float32` after the matmul without rounding the
      dequantized weights; prefer that unless bit-exact parity is needed.
    rhs_contract_scale: Optional `[size_group, 1, size_k]` (or
      `[size_group, 1, 1, size_k]`) contraction-axis scale. When
      `rhs_dequant_dtype` is set, or for aligned (`size_k % num_lanes == 0`,
      `size_n % num_lanes == 0`) float8 `rhs` with `transpose_rhs=True` and
      `lhs_quant_dtype=None`, dequantizes `[mxu_size, tile_k]` strips in VMEM
      during the matmul and caches the dequantized `[tile_n, tile_k]` weight
      tile across M tiles when `tile_k == size_k`. Otherwise multiplies each
      `lhs` tile along `k` in `float32` in VMEM: casts back to `lhs.dtype` for
      unquantized matmul, or scales directly in `float32` before online `lhs`
      quantization (`lhs_quant_dtype`, enabling `lhs_f32_scale`). Supports W8A8
      quantization, `transpose_rhs=False`, non-float8 `rhs`, and unaligned
      `size_k`/`size_n`.
    rhs_dequant_dtype: Optional target floating-point dtype for VMEM weight
      dequantization with `rhs_contract_scale` or `dequant_rhs_in_vmem=True`
      (`None` defaults to `lhs.dtype`).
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
  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes
  lhs_scale_layout = gmm_util.make_lhs_scale_layout(
      lhs_scale, use_block_scaled_matmul=use_block_scaled_matmul
  )
  size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m, lhs_scale_layout)
  pad_m_align = size_lhs_sublane
  if use_block_scaled_matmul:
    pad_m_align = max(
        lhs_scale_layout.min_lhs_sublane(
            tpu_info.get_sublane_tiling(lhs.dtype)
        ),
        2 * tpu_info.num_sublanes,
    )
  padded_size_m = align_to(size_m, pad_m_align) if size_m > 0 else size_m
  if padded_size_m != size_m:
    if fusion_spec is not None and (
        fusion_spec.is_lhs_fused or fusion_spec.is_out_fused
    ):
      raise NotImplementedError(
          f"Fused lhs/out in gmm_v2 requires size_m ({size_m}) to be aligned"
          f" to pad_m_align ({pad_m_align})."
      )
    pad_rows = padded_size_m - size_m
    lhs = jnp.pad(lhs, ((0, pad_rows), (0, 0)))
    if partial_sum is not None:
      partial_sum = jnp.pad(partial_sum, ((0, pad_rows), (0, 0)))
    lhs_scale = lhs_scale_layout.pad_m(lhs_scale, size_m, padded_size_m)
    out_scale = _pad_row_scale(out_scale, pad_rows)

  group_offset = normalize_group_offset(group_offset)

  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * 0.9)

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
      is_out_fused=fusion_spec is not None and fusion_spec.is_out_fused,
      lhs_quant_block_size=lhs_quant_block_size,
      lhs_f32_scale=lhs_f32_scale,
      lhs_hoist_quant=lhs_hoist_quant,
      out_scale=out_scale,
      dequant_rhs_in_vmem=dequant_rhs_in_vmem,
      rhs_contract_scale=rhs_contract_scale,
      rhs_dequant_dtype=rhs_dequant_dtype,
      use_block_scaled_matmul=use_block_scaled_matmul,
  )
  dims = cfgs.dims
  tiles = cfgs.tiles

  # Prepare block specs.
  if lhs_scale is not None and cfgs.lhs_cfgs.is_block_scaled:
    assert cfgs.lhs_cfgs.quant_dtype is not None
    scale_cols_per_tile_k = block_scaled.packed_lhs_scale_cols(
        tiles.tile_k, dtype=cfgs.lhs_cfgs.quant_dtype
    )
    aligned_c = align_to(lhs_scale.shape[1], scale_cols_per_tile_k)
    lhs_scale = gmm_util.pad_e8m0_axis(lhs_scale, 1, aligned_c)
  lhs_scale = cfgs.lhs_cfgs.scale_layout.prepare_host(
      lhs_scale, dims.size_m, num_lanes
  )
  out_scale = _prepare_row_or_scalar_scale(
      out_scale,
      has_scale=cfgs.has_out_scale,
      is_row_scale=cfgs.is_row_out_scale,
      size_m=dims.size_m,
      num_lanes=num_lanes,
  )

  if cfgs.contract_scale_mode is not ContractScaleMode.NONE:
    assert rhs_contract_scale is not None and rhs_scale is None
    rhs_scale = rhs_contract_scale.reshape(
        dims.size_group, 1, dims.size_k
    ).astype(jnp.float32)
  elif rhs_scale is not None:
    if cfgs.rhs_cfgs.is_block_scaled:
      if rhs_scale.ndim == 4:
        rhs_scale = rhs_scale[:, :, 0, :]
      aligned_r = align_to(rhs_scale.shape[1], cfgs.scale_rows_per_tile_k)
      rhs_scale = gmm_util.pad_e8m0_axis(rhs_scale, 1, aligned_r)
    else:
      rhs_scale = rhs_scale.astype(jnp.float32)
      aligned_b = align_to(rhs_scale.shape[1], cfgs.num_quant_blocks_per_tile_k)
      if rhs_scale.shape[1] < aligned_b:
        pad_b = aligned_b - rhs_scale.shape[1]
        rhs_scale = jnp.pad(rhs_scale, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
  if rhs_bias is not None:
    rhs_bias = rhs_bias.astype(jnp.float32)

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

  # Initialize scratch shapes. On single-K tiles (without rhs_contract_scale),
  # `acc_ref` is never indexed across K steps, so allocate a minimal placeholder
  # to free VMEM for larger tiles and lookahead buffers.
  max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
  acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
  elides_acc = _elides_acc_scratch(
      get_tpu_generation(tpu_info),
      tiles.tile_k,
      dims.size_k,
      has_rhs_contract_scale=(
          cfgs.contract_scale_mode is not ContractScaleMode.NONE
      ),
  )
  acc_shape = (
      (tpu_info.num_sublanes, num_lanes)
      if elides_acc
      else (tiles.tile_m, acc_cols)
  )
  scratch_shapes = [
      # partial_out_ref
      partial_out_shape,
      # acc_ref
      pltpu.VMEM(acc_shape, cfgs.acc_dtype),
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
  if cfgs.rhs_dequant_cache:
    assert cfgs.rhs_dequant_dtype is not None
    scratch_shapes.append((
        pltpu.VMEM((tiles.tile_n, tiles.tile_k), cfgs.rhs_dequant_dtype),
        pltpu.SMEM((1,), jnp.int32),
    ))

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
                jax.tree.map(lambda _: hbm_spec, out_scale),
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
        out_scale,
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
        out_scale,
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
        out_scale,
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
