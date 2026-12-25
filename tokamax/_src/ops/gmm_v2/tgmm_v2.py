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
# """TGMM kernel."""

from collections.abc import Callable
import dataclasses
import functools
from typing import Protocol, Tuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import config
from tokamax._src.ops.gmm_v2 import gmm_v2


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class OperandRef[T]:
  """Bundles an unfused operand (or BlockSpec) with optional per-channel scale.

  Registered as a pytree so it can be passed as a single 'pl.pallas_call' /
  'emit_pipeline' operand (and in_spec). When 'scale' is None it contributes no
  pytree leaf, so the kernel signature stays fixed-arity regardless of whether a
  scale is present; the kernel just reads 'lhs_ref.scale' / 'rhs_ref.scale'
  (None or a ref).
  """

  value: T
  scale: T | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedOperandRef[T]:
  """Bundles prologue-fused operand inputs (or BlockSpecs) and optional scale."""

  values: tuple[T, ...]
  scale: T | None = None

  def get_values(self: "FusedOperandRef[jax.Array]") -> tuple[jax.Array, ...]:
    return tuple(v[...] for v in self.values)


@dataclasses.dataclass(frozen=True)
class TgmmTilingRequest:
  """Inputs passed to a TGMM `tile_info` callback.

  New tiling inputs are added as fields with defaults, so existing callbacks
  keep working when the kernel gains new features.
  """

  dims: gmm_v2.Dimensions
  lhs_cfgs: gmm_v2.InputConfigs
  rhs_cfgs: gmm_v2.InputConfigs
  vmem_limit_bytes: int
  out_dtype: jnp.dtype
  acc_dtype: jnp.dtype
  target_zero_ref_bytes: int
  has_partial_sum: bool = False
  is_out_fused: bool = False
  is_lhs_fused: bool = False
  is_rhs_fused: bool = False


TileTgmmFn = Callable[[TgmmTilingRequest], gmm_v2.TileSizes]

type OperandSpec = OperandRef[pl.BlockSpec]
type FusedOperandSpec = FusedOperandRef[pl.BlockSpec]


class TgmmSpecTransformFn(Protocol):
  """Transforms TGMM BlockSpecs and extracts pulled/pushed fusion functions."""

  def __call__(
      self,
      *,
      lhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      rhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      lhs_spec: OperandSpec,
      rhs_spec: OperandSpec,
      out_specs: pl.BlockSpec,
      cfgs: gmm_v2.GmmConfigs,
  ) -> tuple[
      OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      OperandSpec | FusedOperandSpec,
      OperandSpec | FusedOperandSpec,
      gmm_v2.OutFusionInputSpecs,
      pl.BlockSpec,
      gmm_v2.PrologueFn | None,
      gmm_v2.PrologueFn | None,
      gmm_v2.EpilogueFn | None,
  ]:
    ...


class TgmmFusionSpecProtocol(Protocol):
  """Protocol for TGMM v2 Pallas fuser specifications."""

  @property
  def is_lhs_fused(self) -> bool:
    """Returns whether `lhs` carries a fused prologue."""
    ...

  @property
  def is_rhs_fused(self) -> bool:
    """Returns whether `rhs` carries a fused prologue."""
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
      cfgs: gmm_v2.GmmConfigs,
      raw_out_type: jax.ShapeDtypeStruct,
  ) -> tuple[
      OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      OperandRef[jax.Array] | FusedOperandRef[jax.Array],
      gmm_v2.OutFusionInputRefs,
      jax.ShapeDtypeStruct,
      TgmmSpecTransformFn,
  ]:
    """Prepares fused operands, output type, and BlockSpec transform."""
    ...


def get_scope_name(cfgs: gmm_v2.GmmConfigs) -> str:
  dims = cfgs.dims
  tiles = cfgs.tiles
  return (
      f"tgmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
      f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
  )


def get_cost_estimate(cfgs: gmm_v2.GmmConfigs) -> pl.CostEstimate:
  dims = cfgs.dims
  flops = 2 * dims.size_m * dims.size_k * dims.size_n
  lhs_bytes = dims.size_m * dims.size_k * cfgs.lhs_cfgs.dtype.itemsize
  rhs_bytes = dims.size_m * dims.size_n * cfgs.rhs_cfgs.dtype.itemsize
  out_bytes = (
      dims.size_group * dims.size_k * dims.size_n * cfgs.out_dtype.itemsize
  )
  return pl.CostEstimate(
      flops=flops,
      bytes_accessed=lhs_bytes + rhs_bytes + out_bytes,
      transcendentals=0,
  )


def _tgmm_vmem_bytes(
    tile_m: int,
    tile_k: int,
    tile_n: int,
    *,
    lhs_dtype: jnp.dtype,
    rhs_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    target_zero_ref_bytes: int,
    has_partial_sum: bool = False,
    lhs_buffers: int = 2,
    rhs_buffers: int = 2,
) -> int:
  """Estimates VMEM bytes for a candidate TGMM tiling and buffer count."""
  acc_bytes = jax.dtypes.itemsize_bits(acc_dtype) // 8
  out_bytes = jax.dtypes.itemsize_bits(out_dtype) // 8
  lhs_bytes = jax.dtypes.itemsize_bits(lhs_dtype) // 8
  rhs_bytes = jax.dtypes.itemsize_bits(rhs_dtype) // 8
  partial_sum_bytes = 2 * out_bytes if has_partial_sum else 0
  return (
      tile_k * tile_n * (acc_bytes + 2 * out_bytes + partial_sum_bytes)
      + (lhs_buffers + 2) * (tile_m * tile_k * lhs_bytes)
      + (rhs_buffers + 1) * (tile_m * tile_n * rhs_bytes)
      + target_zero_ref_bytes
  )


_TARGET_ZERO_REF_BYTES = 2 * 1024 * 1024


def select_tgmm_buffer_count(
    tiles: gmm_v2.TileSizes,
    *,
    lhs_dtype: jnp.dtype,
    rhs_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    vmem_limit_bytes: int,
    target_zero_ref_bytes: int = _TARGET_ZERO_REF_BYTES,
    has_partial_sum: bool = False,
    has_lhs_scale: bool = False,
    has_rhs_scale: bool = False,
    is_lhs_fused: bool = False,
    is_rhs_fused: bool = False,
    is_out_fused: bool = False,
) -> gmm_v2.TileSizes:
  """Selects 4/3-buffer lookahead on TPU v7+ when VMEM permits."""
  # Disabled on TPU < v7 (lookahead not enabled), for fused prologues/epilogues
  # (pulled operands share the BlockSpec pipeline untracked by
  # `_tgmm_vmem_bytes`), for scaled inputs, and for sub-16-bit inputs (extra
  # dequantization/cast buffers).
  if (
      gmm_v2.get_tpu_generation() < 7
      or tiles.lhs_buffer_count != 2
      or is_lhs_fused
      or is_rhs_fused
      or is_out_fused
      or has_lhs_scale
      or has_rhs_scale
      or jnp.dtype(lhs_dtype).itemsize < 2
      or jnp.dtype(rhs_dtype).itemsize < 2
  ):
    return tiles
  # 0.70 leaves headroom for 4-buffer lookahead plus compiler temporaries;
  # 0.94 keeps a 6% safety margin for 3-buffer lookahead against VMEM OOMs.
  for buf_count, frac in ((4, 0.70), (3, 0.94)):
    if _tgmm_vmem_bytes(
        tiles.tile_m,
        tiles.tile_k,
        tiles.tile_n,
        lhs_dtype=lhs_dtype,
        rhs_dtype=rhs_dtype,
        out_dtype=out_dtype,
        acc_dtype=acc_dtype,
        target_zero_ref_bytes=target_zero_ref_bytes,
        has_partial_sum=has_partial_sum,
        lhs_buffers=buf_count,
        rhs_buffers=buf_count,
    ) <= int(vmem_limit_bytes * frac):
      return dataclasses.replace(tiles, lhs_buffer_count=buf_count)
  return tiles


def with_auto_tgmm_buffer_count(
    tiles: gmm_v2.TileSizes, req: TgmmTilingRequest
) -> gmm_v2.TileSizes:
  """Selects 4/3-buffer lookahead on TPU v7+ for a `TgmmTilingRequest`."""
  return select_tgmm_buffer_count(
      tiles,
      lhs_dtype=req.lhs_cfgs.dtype,
      rhs_dtype=req.rhs_cfgs.dtype,
      out_dtype=req.out_dtype,
      acc_dtype=req.acc_dtype,
      vmem_limit_bytes=req.vmem_limit_bytes,
      target_zero_ref_bytes=req.target_zero_ref_bytes,
      has_partial_sum=req.has_partial_sum,
      has_lhs_scale=req.lhs_cfgs.has_scale,
      has_rhs_scale=req.rhs_cfgs.has_scale,
      is_lhs_fused=req.is_lhs_fused,
      is_rhs_fused=req.is_rhs_fused,
      is_out_fused=req.is_out_fused,
  )


def calculate_tgmm_tiling_from_request(
    req: TgmmTilingRequest,
) -> gmm_v2.TileSizes:
  """Default `TileTgmmFn` for `tgmm_v2`: calls `calculate_tgmm_tiling`."""
  tiles = calculate_tgmm_tiling(
      req.dims,
      req.lhs_cfgs,
      req.rhs_cfgs,
      req.vmem_limit_bytes,
      req.out_dtype,
      req.acc_dtype,
      req.target_zero_ref_bytes,
      req.has_partial_sum,
      req.is_out_fused,
  )
  return with_auto_tgmm_buffer_count(tiles, req)


def calculate_tgmm_tiling(
    dims: gmm_v2.Dimensions,
    lhs_cfgs: gmm_v2.InputConfigs,
    rhs_cfgs: gmm_v2.InputConfigs,
    vmem_limit_bytes: int,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    target_zero_ref_bytes: int,
    has_partial_sum: bool = False,
    is_out_fused: bool = False,
) -> gmm_v2.TileSizes:
  """Calculate optimal tile sizes for TGMM kernel."""
  # In tgmm, we calculate lhs.T @ dout which doesn't require quantization.
  # Since we use it in MOE, the m can be dynamic and small. So we don't
  # want it to be too big. At the same time, because the mxu size is 256, the
  # rhs is divided into 256x256 tiles. The lhs is divided to blocks of 256-wide
  # (256 on the contracting dimension) rows. So any size less than 256 will
  # have the same perf as using 256.
  bf16_bf16_tile_m = 256
  tile_m = min(bf16_bf16_tile_m, dims.size_m)
  tile_m = max(tile_m, dims.size_lhs_sublane)

  tpu_info = pltpu.get_tpu_info()
  num_k_tiles = num_n_tiles = 1
  num_lanes = tpu_info.num_lanes
  tile_n = gmm_v2.align_to(dims.size_n, num_lanes)
  # To avoid stalling MXU, we add some buffer room where tile_n cannot go
  # smaller than 2x of mxu_column_size.
  tile_n_lower_bound = tpu_info.mxu_column_size * 2
  tile_n_lower_bound = min(tile_n_lower_bound, dims.size_n)
  tile_k = gmm_v2.align_to(dims.size_k, num_lanes)

  def within_vmem_limit(tile_m, tile_k, tile_n, *, num_buffers: int = 2):
    return (
        _tgmm_vmem_bytes(
            tile_m,
            tile_k,
            tile_n,
            lhs_dtype=lhs_cfgs.dtype,
            rhs_dtype=rhs_cfgs.dtype,
            out_dtype=out_dtype,
            acc_dtype=acc_dtype,
            target_zero_ref_bytes=target_zero_ref_bytes,
            has_partial_sum=has_partial_sum,
            lhs_buffers=num_buffers,
            rhs_buffers=num_buffers,
        )
        <= vmem_limit_bytes
    )

  prev_tile_n = tile_n
  while not within_vmem_limit(tile_m, tile_k, tile_n):
    num_n_tiles += 1
    # The reason why we do "tile_n * num_n_tiles must cover size_n." is
    # tile_n must be a multiple of num_lanes and
    # tile_n * num_n_tiles must cover size_n.
    tile_n = (
        gmm_v2.align_to(dims.size_n, num_n_tiles * num_lanes) // num_n_tiles
    )
    # If size_n is small and awkwardly sized (e.g., size_n=100, num_lanes=128),
    # align_to(100, N*128) // N can get stuck at a constant value (128) as N
    # grows. If that constant value is above the floor and budget still
    # doesn't fit, the loop never terminates. That's why we need to check if
    # "tile_n >= prev_tile_n".
    if tile_n < tile_n_lower_bound or tile_n >= prev_tile_n:
      break
    prev_tile_n = tile_n

  if tile_n < tile_n_lower_bound:
    num_n_tiles -= 1
    tile_n = (
        gmm_v2.align_to(dims.size_n, num_n_tiles * num_lanes) // num_n_tiles
    )

  prev_tile_k = tile_k
  while not within_vmem_limit(tile_m, tile_k, tile_n):
    num_k_tiles += 1
    tile_k = (
        gmm_v2.align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles
    )
    if tile_k < num_lanes or tile_k >= prev_tile_k:
      break
    prev_tile_k = tile_k

  if tile_k < num_lanes:
    num_k_tiles -= 1
    tile_k = (
        gmm_v2.align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles
    )

  if not within_vmem_limit(tile_m, tile_k, tile_n):
    raise ValueError(
        f"Could not find valid tile sizes for tgmm. dims={dims},"
        f" tiles=({tile_m},{tile_k},{tile_n}), vmem={vmem_limit_bytes}"
    )

  # In MegaCore mode both the n and k grid dimensions are parallel (see
  # `tgmm_kernel_main`), and the grid is split across TensorCores along the
  # first of them whose tile count is a multiple of `num_cores`. If neither is,
  # split the larger of k and n, so that each core re-reads only the operand of
  # the smaller one. Exact splits are preferred over padded splits (e.g. when
  # both k and n are odd multiples of `num_lanes`), which fused outputs don't
  # support. Splitting only shrinks tiles, so VMEM usage stays in limit.
  num_cores = gmm_v2.get_num_cores(tpu_info)
  if num_cores > 1 and num_n_tiles % num_cores and num_k_tiles % num_cores:
    tile_k_lower_bound = min(tpu_info.mxu_column_size * 2, dims.size_k)
    split_k = gmm_v2.split_for_cores(
        dims.size_k,
        num_k_tiles,
        num_cores,
        num_lanes,
        tile_k_lower_bound,
        allow_padding=False,
    )
    split_n = gmm_v2.split_for_cores(
        dims.size_n,
        num_n_tiles,
        num_cores,
        num_lanes,
        tile_n_lower_bound,
        allow_padding=False,
    )
    if split_k is not None and (dims.size_k >= dims.size_n or split_n is None):
      num_k_tiles, tile_k = split_k
    elif split_n is not None:
      num_n_tiles, tile_n = split_n
    elif not is_out_fused:
      # Prefer a padded n split: the output is padded along k to a multiple of
      # `tile_k`, so a padded k split forces an extra HBM slice copy of the
      # output, while n is only padded to `num_lanes`.
      split_n = gmm_v2.split_for_cores(
          dims.size_n,
          num_n_tiles,
          num_cores,
          num_lanes,
          tile_n_lower_bound,
          allow_padding=True,
      )
      if split_n is not None:
        num_n_tiles, tile_n = split_n
      else:
        split_k = gmm_v2.split_for_cores(
            dims.size_k,
            num_k_tiles,
            num_cores,
            num_lanes,
            tile_k_lower_bound,
            allow_padding=True,
        )
        if split_k is not None:
          num_k_tiles, tile_k = split_k

  # TpuInfo does not expose VREG count or IMEM capacity, so choose the bucket
  # cap empirically by generation (cf. gmm_v2.calculate_tiling):
  # - gen <= 6 (32 VREGs): 3+ buckets spill VREGs from full-tile int32 masks.
  # - gen == 7 (64 VREGs, 64 MiB VMEM): 3 buckets fit in VREGs and IMEM
  #   (4 buckets overflow 4 MiB IMEM on large BF16 tiles).
  # - gen >= 8 (128+ MiB VMEM): larger (tile_k, tile_n) tiles overflow IMEM at
  #   3+ buckets.
  tpu_gen = gmm_v2.get_tpu_generation(tpu_info)
  max_num_buckets = 3 if tpu_gen == 7 else 2
  bucket_base = tile_m
  num_groups = max(1, dims.size_group, dims.size_lhs_group)
  avg_group = dims.size_m // num_groups
  max_tile_m = min(dims.size_m, max(bucket_base, avg_group))
  for _ in range(1, max_num_buckets):
    new_tile_m = tile_m + bucket_base
    if new_tile_m > max_tile_m:
      break
    if not within_vmem_limit(new_tile_m, tile_k, tile_n):
      break
    tile_m = new_tile_m

  return gmm_v2.TileSizes(
      tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=bucket_base
  )


def _validate_scale_shape(
    scale: jax.Array | None,
    *,
    name: str,
    size: int,
    size_name: str,
    num_actual_groups: int,
) -> bool:
  """Validates pooled or per-group scale shape and returns is_per_group."""
  if scale is None:
    return False
  if scale.ndim != 3 or scale.shape[1:] != (1, size):
    raise ValueError(
        f"expecting {name}.shape to be (1, 1, {size_name}) or"
        f" (num_actual_groups, 1, {size_name}) with {size_name}={size}, but got"
        f" {scale.shape}"
    )
  if scale.shape[0] not in (1, num_actual_groups):
    raise NotImplementedError(
        f"tgmm_v2 only supports pooled (1, 1, {size_name}) or per-group"
        f" (num_actual_groups={num_actual_groups}, 1, {size_name}) {name};"
        f" got {scale.shape}."
    )
  return scale.shape[0] > 1


def _prepare_scale(scale: jax.Array, size: int, num_lanes: int) -> jax.Array:
  """Casts scale to float32 and pads its trailing channel axis when needed."""
  scale = scale.astype(jnp.float32)
  pad = 0 if gmm_v2.HAS_PAD_REF else gmm_v2.align_to(size, num_lanes) - size
  return jnp.pad(scale, ((0, 0), (0, 0), (0, pad))) if pad > 0 else scale


def make_tgmm_configs(
    lhs: jax.Array,  # [m, k]
    rhs: jax.Array,  # [m, n]
    rhs_scale: jax.Array | None,  # [1, 1, n] or [num_actual_groups, 1, n]
    partial_sum: jax.Array | None,  # [num_actual_groups, k, n]
    group_sizes: jax.Array,
    num_actual_groups: int,
    *,
    tile_info: gmm_v2.TileSizes | TileTgmmFn,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype | None,
    target_zero_ref_bytes: int,
    is_out_fused: bool = False,
    lhs_scale: jax.Array | None = None,  # [1, 1, k] or [G, 1, k]
    is_lhs_fused: bool = False,
    is_rhs_fused: bool = False,
):
  """Fills the GMM config for the TGMM kernel."""
  assert out_dtype, "out_dtype cannot be None"
  assert lhs.shape[0] == rhs.shape[0], (
      f"lhs and rhs m-dim mismatch: {lhs.shape[0]}!={rhs.shape[0]} {lhs.shape}"
      f" vs {rhs.shape}"
  )
  size_m, size_k = lhs.shape
  _, size_n = rhs.shape
  rhs_is_per_group = _validate_scale_shape(
      rhs_scale,
      name="rhs_scale",
      size=size_n,
      size_name="size_n",
      num_actual_groups=num_actual_groups,
  )
  lhs_is_per_group = _validate_scale_shape(
      lhs_scale,
      name="lhs_scale",
      size=size_k,
      size_name="size_k",
      num_actual_groups=num_actual_groups,
  )
  if partial_sum is not None:
    assert partial_sum.shape == (num_actual_groups, size_k, size_n), (
        f"partial_sum shape {partial_sum.shape}. Expecting"
        f" ({num_actual_groups}, {size_k}, {size_n})"
    )
    if partial_sum.dtype != jnp.dtype(out_dtype):
      raise ValueError(
          f"partial_sum dtype ({partial_sum.dtype}) must match output dtype"
          f" ({jnp.dtype(out_dtype)})."
      )
  # size_lhs_sublane is used in tgmm_inner_kernel to set the
  # (m/size_lhs_sublane, size_lhs_sublane, ...) reshape tile used on the m-axis
  # for both 'tiled_lhs_ref' and 'tiled_rhs_ref'.
  size_lhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(lhs.dtype)
  size_lhs_sublane = min(size_lhs_sublane, size_m)
  size_rhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(rhs.dtype)
  size_rhs_sublane = min(size_rhs_sublane, size_m)
  assert size_lhs_sublane == size_rhs_sublane, (
      f"size_lhs_sublane should be the same as size_rhs_sublane {lhs.dtype=},"
      f" {rhs.dtype=}"
  )
  dims = gmm_v2.Dimensions(
      size_m=size_m,
      size_k=size_k,
      size_n=size_n,
      size_group=num_actual_groups,  # weight.shape[0]
      size_lhs_group=group_sizes.shape[0],
      size_lhs_sublane=size_lhs_sublane,
  )

  rhs_quant_block_size_m = size_m
  rhs_cfgs = gmm_v2.InputConfigs(
      quant_dtype=None,
      quant_block_size=rhs_quant_block_size_m,
      dtype=rhs.dtype,
      has_scale=(rhs_scale is not None),
      is_per_group_scale=rhs_is_per_group,
  )
  lhs_cfgs = gmm_v2.InputConfigs(
      quant_dtype=None,
      quant_block_size=size_m if lhs_scale is not None else -1,
      dtype=lhs.dtype,
      has_scale=(lhs_scale is not None),
      is_per_group_scale=lhs_is_per_group,
  )

  fuse_act = None  # fuse_act has to be None in tgmm.
  if acc_dtype is None:
    acc_dtype = jnp.float32.dtype
  if isinstance(tile_info, gmm_v2.TileSizes):
    tiles = tile_info
  else:
    tiles = tile_info(
        TgmmTilingRequest(
            dims=dims,
            lhs_cfgs=lhs_cfgs,
            rhs_cfgs=rhs_cfgs,
            # pyrefly: ignore[bad-argument-type]
            vmem_limit_bytes=vmem_limit_bytes,
            out_dtype=out_dtype,
            acc_dtype=acc_dtype,
            target_zero_ref_bytes=target_zero_ref_bytes,
            has_partial_sum=partial_sum is not None,
            is_out_fused=is_out_fused,
            is_lhs_fused=is_lhs_fused,
            is_rhs_fused=is_rhs_fused,
        )
    )
  assert tiles.tile_m % tiles.bucket_base == 0, (
      f"tile_m ({tiles.tile_m}) must be divisible by bucket_base"
      f" ({tiles.bucket_base})"
  )

  return gmm_v2.GmmConfigs(
      dims=dims,
      tiles=tiles,
      lhs_cfgs=lhs_cfgs,
      rhs_cfgs=rhs_cfgs,
      out_dtype=jnp.dtype(out_dtype),
      acc_dtype=jnp.dtype(acc_dtype),
      # GMM's 'zero_init' zeros unvisited m-rows via DMA, which doesn't apply to
      # tgmm's [num_groups, k, n] output. The actual zero-initialization for
      # tgmm accumulation happens at the 'pallas_call' level.
      zero_init=False,
      fuse_act=fuse_act,
      has_partial_sum=partial_sum is not None,
  )


def tgmm_inner_kernel(
    step: pltpu.PipelineStep,
    tiled_lhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
    # .value: [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    # .scale: [1, 1, tile_k] or None
    tiled_rhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
    # .value: [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # .scale: [1, 1, tile_n] or None
    tiled_partial_sum_ref: jax.Array | None,
    # [None, tile_k, tile_n]
    tiled_out_fusion_input_refs: gmm_v2.OutFusionInputRefs,
    tiled_out_ref: jax.Array,
    acc_ref: jax.Array,
    metadata_ref: gmm_v2.MetadataRef,
    *,
    num_gm: jax.Array,
    cfgs: gmm_v2.GmmConfigs,
    lhs_fn: gmm_v2.PrologueFn | None = None,
    rhs_fn: gmm_v2.PrologueFn | None = None,
    out_fn: gmm_v2.EpilogueFn | None = None,
):
  """Inner kernel for TGMM computation.

  This kernel performs the matrix multiplication for a single tile of the output
  in the TGMM operation (lhs.T @ rhs). It handles masking for partial groups
  and accumulation across different group-major tiles.

  Args:
    step: Current pipeline step.
    tiled_lhs_ref: OperandRef (or FusedOperandRef) bundling the tiled LHS data
      and its optional per-K scale ('.scale', None when there is no scale).
    tiled_rhs_ref: OperandRef (or FusedOperandRef) bundling the tiled RHS data
      and its optional per-N scale ('.scale', None when there is no scale).
    tiled_partial_sum_ref: Reference to the tiled partial sum
      [None, tile_k, tile_n], or None if there is no partial sum.
    tiled_out_fusion_input_refs: Tiled VMEM refs for arrays closed over by the
      output fusion, or `()` when unfused.
    tiled_out_ref: Reference to the tiled output buffer [None, tile_k, tile_n].
    acc_ref: Scratch memory for accumulation [tile_k, tile_n].
    metadata_ref: Contains metadata like group offsets and group IDs.
    num_gm: Total number of group-major tiles.
    cfgs: GmmConfigs object containing kernel configurations.
    lhs_fn: Optional pulled prologue function for fused lhs inputs.
    rhs_fn: Optional pulled prologue function for fused rhs inputs.
    out_fn: Optional pulled epilogue function for fused outputs.
  """
  # NB: grid=(num_n, num_k, num_gm)
  tiled_lhs_scale_ref = tiled_lhs_ref.scale
  tiled_rhs_scale_ref = tiled_rhs_ref.scale
  gm_id = step.index[2]

  # Mask out invalid rows in the LHS/RHS tiles.
  # The DMA loads tiles aligned to sublane boundaries, but the actual group
  # data may not start/end on those boundaries.
  m_start = metadata_ref.gm_id_to_m_offset[gm_id]
  m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
  m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane
  m_start_local = m_start - m_offset
  m_end_local = m_end - m_offset

  num_lanes = pltpu.get_tpu_info().num_lanes

  def _matmul(is_new_group: bool, is_group_changing: bool, bucket_m: int):
    pids = step.index
    if isinstance(tiled_lhs_ref, FusedOperandRef):
      assert lhs_fn is not None
      tiled_lhs = lhs_fn(pids, (), tiled_lhs_ref.get_values())[:bucket_m]
    else:
      tiled_lhs_val_ref = tiled_lhs_ref.value
      tiled_lhs = tiled_lhs_val_ref.reshape(-1, tiled_lhs_val_ref.shape[-1])[
          :bucket_m
      ]

    if isinstance(tiled_rhs_ref, FusedOperandRef):
      assert rhs_fn is not None
      tiled_rhs = rhs_fn(pids, (), tiled_rhs_ref.get_values())[:bucket_m]
    else:
      tiled_rhs_val_ref = tiled_rhs_ref.value
      tiled_rhs = tiled_rhs_val_ref.reshape(-1, tiled_rhs_val_ref.shape[-1])[
          :bucket_m
      ]

    if not is_new_group and not is_group_changing:
      # Strict interior tile: every row in [0, tile_m) belongs to this group.
      lhs_masked = tiled_lhs
      rhs_masked = tiled_rhs
    elif (
        tiled_lhs.dtype.itemsize >= 2
        and tiled_rhs.dtype.itemsize >= 2
        and tiled_lhs.shape[1] % num_lanes == 0
        and tiled_rhs.shape[1] % num_lanes == 0
    ):
      row_iota = lax.broadcasted_iota(jnp.int32, (bucket_m, 1), 0)
      if is_new_group and is_group_changing:
        row_mask = (m_start_local <= row_iota) & (row_iota < m_end_local)
      elif is_new_group:
        row_mask = m_start_local <= row_iota
      else:
        row_mask = row_iota < m_end_local
      lhs_masked = jnp.where(row_mask, tiled_lhs, 0)
      rhs_masked = jnp.where(row_mask, tiled_rhs, 0)
    else:
      lhs_iota = lax.broadcasted_iota(jnp.int32, tiled_lhs.shape, 0)
      lhs_mask = jnp.logical_and(
          m_start_local <= lhs_iota, lhs_iota < m_end_local
      )
      lhs_masked = jnp.where(lhs_mask, tiled_lhs, 0)
      # If there are no NaNs, masking both lhs and rhs shouldn't be necessary.
      # But without masking both, we sometimes see the result contain NaNs so we
      # decide to mask both to be safe.
      rhs_iota = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0)
      rhs_mask = jnp.logical_and(
          m_start_local <= rhs_iota, rhs_iota < m_end_local
      )
      rhs_masked = jnp.where(rhs_mask, tiled_rhs, 0)

    is_int_dot = jnp.issubdtype(lhs_masked.dtype, jnp.integer) and (
        jnp.issubdtype(rhs_masked.dtype, jnp.integer)
    )
    pref_dtype = jnp.int32 if is_int_dot else jnp.float32
    acc = jax.lax.dot_general(
        lhs_masked,
        rhs_masked,
        (((0,), (0,)), ((), ())),
        preferred_element_type=pref_dtype,
    ).astype(acc_ref.dtype)

    if not is_new_group:
      acc += acc_ref[...]

    if is_group_changing:
      if cfgs.lhs_cfgs.has_scale:
        # pyrefly: ignore[unsupported-operation]
        lhs_scale_slice = tiled_lhs_scale_ref[0]
        # Broadcast (1, tile_k) -> (tile_n, tile_k) along lanes before `.T` so
        # Mosaic TPU keeps a valid VREG layout; keep float32 scale precision.
        acc *= jnp.broadcast_to(
            lhs_scale_slice, (acc.shape[1], acc.shape[0])
        ).T
      if cfgs.rhs_cfgs.has_scale:
        # pyrefly: ignore[unsupported-operation]
        scale_slice = tiled_rhs_scale_ref[0]
        acc *= scale_slice
      if cfgs.has_partial_sum:
        assert tiled_partial_sum_ref is not None, (
            "cfgs.has_partial_sum is True but no partial-sum ref was passed"
        )
        acc += tiled_partial_sum_ref[...].astype(acc.dtype)
      if out_fn is not None:
        out_vals = tuple(r[...] for r in tiled_out_fusion_input_refs)
        [acc] = out_fn(pids, (), out_vals, acc.astype(cfgs.out_dtype))
      tiled_out_ref[...] = acc.astype(tiled_out_ref.dtype)
    else:
      acc_ref[...] = acc

  prev_gm_id = jnp.where(gm_id > 0, gm_id - 1, 0)
  is_first_gm = gm_id == 0
  group_id_changed = (
      metadata_ref.gm_id_to_group_id[gm_id]
      != metadata_ref.gm_id_to_group_id[prev_gm_id]
  )
  new_group = jnp.logical_or(is_first_gm, group_id_changed)

  is_last_gm = gm_id == (num_gm - 1)
  next_gm_id = jnp.where(is_last_gm, gm_id, gm_id + 1)
  next_group_id = metadata_ref.gm_id_to_group_id[next_gm_id]
  cur_group_id = metadata_ref.gm_id_to_group_id[gm_id]
  group_is_changing = jnp.logical_or(is_last_gm, cur_group_id != next_group_id)

  def run_matmul_step(bucket_m: int, *, is_last_bucket: bool):
    @jax.named_scope(f"bm{bucket_m}_matmul_new_group_and_changing")
    def matmul_new_group_and_changing():
      _matmul(is_new_group=True, is_group_changing=True, bucket_m=bucket_m)

    @jax.named_scope(f"bm{bucket_m}_matmul_group_changing")
    def matmul_group_changing():
      _matmul(is_new_group=False, is_group_changing=True, bucket_m=bucket_m)

    if not is_last_bucket:
      # A small bucket (non-last bucket) can only be a group's last tile (hence
      # group_is_changing = True), because any non-final tile of a group fills
      # all `tile_m` rows (see `fill_metadata`).
      lax.cond(
          new_group,
          matmul_new_group_and_changing,
          matmul_group_changing,
      )
      return

    @jax.named_scope(f"bm{bucket_m}_matmul_new_group")
    def matmul_new_group():
      _matmul(is_new_group=True, is_group_changing=False, bucket_m=bucket_m)

    @jax.named_scope(f"bm{bucket_m}_matmul")
    def matmul():
      _matmul(is_new_group=False, is_group_changing=False, bucket_m=bucket_m)

    lax.cond(
        new_group,
        lambda: lax.cond(
            group_is_changing,
            # gm_id is the only one in its group =>
            # group_size + local_offset ≤ tile_m.
            matmul_new_group_and_changing,
            # matmul_new_group: first gm_id of a multi-gm group =>
            # group spans ≥ 2 gm_ids.
            matmul_new_group,
        ),
        lambda: lax.cond(
            group_is_changing,
            # matmul_group_changing: last gm_id of a multi-gm group.
            matmul_group_changing,
            # matmul: middle gm_id => group spans ≥ 3 gm_ids =>
            # group_size + local_offset > 2*tile_m.
            matmul,
        ),
    )

  # Dispatch to dynamic M-buckets to skip zero-masked padding rows on boundary
  # tiles. lax.switch clamps the index so full tiles select the last bucket.
  bucket_base = cfgs.tiles.bucket_base
  num_buckets = cfgs.tiles.tile_m // bucket_base
  bucket_idx = jnp.maximum(0, (m_end_local - 1) // bucket_base)
  lax.switch(
      bucket_idx,
      [
          functools.partial(
              run_matmul_step,
              bucket_m=bucket_base * (i + 1),
              is_last_bucket=(i == num_buckets - 1),
          )
          for i in range(num_buckets)
      ],
  )


class TgmmIndexMaps:
  """Index maps for TGMM kernel."""

  def __init__(self, metadata_ref: gmm_v2.MetadataRef, cfgs: gmm_v2.GmmConfigs):
    self.metadata_ref = metadata_ref
    self.cfgs = cfgs

  def lhs_index_map(self, n_id: jax.Array, k_id: jax.Array, gm_id: jax.Array):
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start
    return (pl.ds(row_start, row_size), 0, k_id)

  def rhs_index_map(self, n_id: jax.Array, k_id: jax.Array, gm_id: jax.Array):
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start
    return (pl.ds(row_start, row_size), 0, n_id)

  def lhs_scale_index_map(
      self, n_id: jax.Array, k_id: jax.Array, gm_id: jax.Array
  ):
    del n_id
    if self.cfgs.lhs_cfgs.is_per_group_scale:
      group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
      return (group_id, 0, k_id)
    return (0, 0, k_id)

  def rhs_scale_index_map(
      self, n_id: jax.Array, k_id: jax.Array, gm_id: jax.Array
  ):
    if self.cfgs.rhs_cfgs.is_per_group_scale:
      group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
      return (group_id, 0, n_id)
    return (0, 0, n_id)

  def out_index_map(self, n_id: jax.Array, k_id: jax.Array, gm_id: jax.Array):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    return (group_id, k_id, n_id)


def generate_tgmm_block_specs(
    metadata_ref: gmm_v2.MetadataRef, cfgs: gmm_v2.GmmConfigs
) -> Tuple[Tuple[OperandSpec, OperandSpec, pl.BlockSpec | None], pl.BlockSpec]:
  """Generates block specs for the given lhs, rhs, and out refs."""
  index_map = TgmmIndexMaps(metadata_ref, cfgs)
  # NB: in tgmm, LHS is reshaped from (M, K) to (-1, size_lhs_sublane, K) so
  # that DMA transfers are aligned to sublane boundaries. The first dimension
  # after this reshape has size tile_m // size_lhs_sublane — i.e., the number of
  # "sublane-rows" in a tile.
  bounded_slice_gm = pl.BoundedSlice(
      cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane
  )
  use_lookahead = (
      gmm_v2.get_tpu_generation() >= 7 and cfgs.tiles.lhs_buffer_count >= 3
  )
  buf_mode = pl.Buffered(
      buffer_count=cfgs.tiles.lhs_buffer_count,
      use_lookahead=use_lookahead,
  )
  lhs_block_spec = pl.BlockSpec(
      (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
      index_map.lhs_index_map,
      pipeline_mode=buf_mode,
  )
  rhs_block_spec = pl.BlockSpec(
      (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
      index_map.rhs_index_map,
      pipeline_mode=buf_mode,
  )
  lhs_scale_block_spec = None
  if cfgs.lhs_cfgs.has_scale:
    lhs_scale_block_spec = pl.BlockSpec(
        (1, 1, cfgs.tiles.tile_k),
        index_map.lhs_scale_index_map,
    )
  lhs_spec = OperandRef(value=lhs_block_spec, scale=lhs_scale_block_spec)
  rhs_scale_block_spec = None
  if cfgs.rhs_cfgs.has_scale:
    rhs_scale_block_spec = pl.BlockSpec(
        (1, 1, cfgs.tiles.tile_n),
        index_map.rhs_scale_index_map,
    )
  rhs_spec = OperandRef(value=rhs_block_spec, scale=rhs_scale_block_spec)
  out_block_spec = pl.BlockSpec(
      (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
      index_map.out_index_map,
  )
  partial_sum_block_spec = None
  if cfgs.has_partial_sum:
    partial_sum_block_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
        index_map.out_index_map,
    )

  return (lhs_spec, rhs_spec, partial_sum_block_spec), out_block_spec


def zero_out_start(
    lhs_group_sizes_ref,  # int32[size_lhs_group]
    group_offset_ref,  # int32[1]
    out_ref,  # [num_actual_groups, k, n]
    zero_ref,  # [tile_zero_k, num_lanes]
    semaphore_ref,  # [1]
):
  """If group_sizes[i]==0, kick off async DMAs to zero out drhs[i]."""
  num_actual_groups, aligned_k, aligned_n = out_ref.shape
  tile_zero_k = zero_ref.shape[0]
  zero_ref_3d = zero_ref.reshape(1, tile_zero_k, -1)
  num_lanes = pltpu.get_tpu_info().num_lanes
  assert aligned_n % num_lanes == 0

  group_offset = group_offset_ref[0]

  def count_empty(local_group_id, count):
    is_empty = lhs_group_sizes_ref[local_group_id + group_offset] == 0
    return count + is_empty.astype(jnp.int32)

  num_groups_to_zero = lax.fori_loop(
      0, num_actual_groups, count_empty, jnp.int32(0)
  )

  @pl.when(num_groups_to_zero > 0)
  def _start_zero_dmas():
    zero_ref[...] = jnp.zeros_like(zero_ref)

    def launch_for_group(local_group_id, _):
      @pl.when(lhs_group_sizes_ref[local_group_id + group_offset] == 0)
      def _copy_empty_group():
        for i in range(pl.cdiv(aligned_k, tile_zero_k)):
          size_k_to_copy = min(tile_zero_k, aligned_k - i * tile_zero_k)
          for j in range(aligned_n // num_lanes):
            src = zero_ref_3d.at[0:1, 0:size_k_to_copy]
            dst = out_ref.at[
                pl.ds(local_group_id, 1),
                i * tile_zero_k : i * tile_zero_k + size_k_to_copy,
                j * num_lanes : (j + 1) * num_lanes,
            ]
            pltpu.make_async_copy(
                src_ref=src,
                dst_ref=dst,
                sem=semaphore_ref.at[0],
            ).start(priority=1)

      return 0

    lax.fori_loop(0, num_actual_groups, launch_for_group, 0)

  return num_groups_to_zero


def zero_out_end(
    num_groups_to_zero,
    out_ref,  # [num_actual_groups, k, n]
    semaphore_ref,  # [1]
):
  """Drain the DMAs started by zero_out_start."""

  @pl.when(num_groups_to_zero > 0)
  def _wait_zero_dmas():
    dst = out_ref.at[pl.ds(0, num_groups_to_zero),]
    src = dst
    pltpu.make_async_copy(
        src_ref=src,
        dst_ref=dst,
        sem=semaphore_ref.at[0],
    ).wait()


def tgmm_kernel_main(
    lhs_group_sizes_ref,  # int32[size_lhs_group]
    group_offset_ref,  # int32[1]
    lhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
    rhs_ref: OperandRef[jax.Array] | FusedOperandRef[jax.Array],
    out_fusion_input_refs: gmm_v2.OutFusionInputRefs,
    out_ref,  # [num_actual_groups, k, n]
    # Scratch memory
    acc_ref: jax.Array,  # [tile_k, tile_n]
    metadata_ref: gmm_v2.MetadataRef,
    zero_ref: jax.Array,  # [tile_zero_k, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    *,
    cfgs: gmm_v2.GmmConfigs,
    spec_transform_fn: TgmmSpecTransformFn | None = None,
):
  """Main kernel function for TGMM computation.

  Args:
    lhs_group_sizes_ref: Reference to the group sizes of lhs.
    group_offset_ref: Reference to the group offset.
    lhs_ref: OperandRef (or FusedOperandRef) bundling the LHS array ('.value'
      [m, k]) and its optional per-K scale ('.scale' [1, 1, k] or
      [num_actual_groups, 1, k], None when there is no scale).
    rhs_ref: OperandRef (or FusedOperandRef) bundling the RHS array ('.value'
      [m, n]) and its optional per-N scale ('.scale' [1, 1, n] or
      [num_actual_groups, 1, n], None when there is no scale).
    out_fusion_input_refs: References to HBM arrays closed over by the output
      fusion, or `()` when unfused.
    out_ref: Reference to the output array [num_groups, k, n].
    acc_ref: Scratch memory reference for accumulation [tile_k, tile_n].
    metadata_ref: Reference to the metadata structure.
    zero_ref: Scratch buffer for zeroing empty groups' output.
    semaphore_ref: DMA semaphore for the zeroing copies.
    cfgs: GmmConfigs object containing kernel configurations.
    spec_transform_fn: Optional callback transforming BlockSpecs and
      pulled/pushed fusion functions when running under `@op_fusion.fuse`.
  """
  out_ref = gmm_v2.pad_lanes(out_ref)
  if lhs_ref.scale is not None:
    lhs_ref = dataclasses.replace(
        lhs_ref, scale=gmm_v2.pad_lanes(lhs_ref.scale)
    )
  if rhs_ref.scale is not None:
    rhs_ref = dataclasses.replace(
        rhs_ref, scale=gmm_v2.pad_lanes(rhs_ref.scale)
    )

  # With a partial sum, `out_ref` is initialized with it and accumulated into in
  # place, so empty groups already hold their result and must not be zeroed.
  num_groups_to_zero = None
  if not cfgs.has_partial_sum:
    num_groups_to_zero = zero_out_start(
        lhs_group_sizes_ref,
        group_offset_ref,
        out_ref,
        zero_ref,
        semaphore_ref,
    )

  num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
  num_n = pl.cdiv(cfgs.dims.size_n, cfgs.tiles.tile_n)
  num_gm = gmm_v2.fill_metadata(
      lhs_group_sizes_ref,
      group_offset_ref,
      metadata_ref,
      cfgs=cfgs,
  )

  (lhs_spec, rhs_spec, partial_sum_spec), out_specs = generate_tgmm_block_specs(
      metadata_ref, cfgs
  )
  if spec_transform_fn is not None:
    (
        lhs_operand,
        rhs_operand,
        lhs_spec,
        rhs_spec,
        out_fusion_input_specs,
        out_specs,
        pulled_lhs_fn,
        pulled_rhs_fn,
        pulled_out_fn,
    ) = spec_transform_fn(
        lhs_ref=lhs_ref,
        rhs_ref=rhs_ref,
        lhs_spec=lhs_spec,
        rhs_spec=rhs_spec,
        out_specs=out_specs,
        cfgs=cfgs,
    )
  else:
    assert isinstance(lhs_ref, OperandRef)
    assert isinstance(rhs_ref, OperandRef)
    pulled_lhs_fn = pulled_rhs_fn = pulled_out_fn = None
    out_fusion_input_specs: gmm_v2.OutFusionInputSpecs = ()
    lhs_value = lhs_ref.value
    lhs_in = lhs_value.reshape(
        -1, cfgs.dims.size_lhs_sublane, lhs_value.shape[-1]
    )
    lhs_operand = OperandRef(value=lhs_in, scale=lhs_ref.scale)
    rhs_value = rhs_ref.value
    rhs_in = rhs_value.reshape(
        -1, cfgs.dims.size_lhs_sublane, rhs_value.shape[-1]
    )
    rhs_operand = OperandRef(value=rhs_in, scale=rhs_ref.scale)

  # Partition output tiles across TCs in MegaCore mode over both N and K
  # dimensions.
  # TODO: Revert temporary fallback to unblock vmap on older JAX.
  # DO NOT EDIT THIS BLOCK: This path is a temporary fallback to unblock
  # until Tokamax updates its JAX version.
  core_axis_name = None if config.disable_multi_core_mode.value else "core"
  dimension_semantics = (
      None
      if config.disable_multi_core_mode.value
      else (pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY)
  )
  pipeline_fn = pltpu.emit_pipeline(
      functools.partial(
          tgmm_inner_kernel,
          num_gm=num_gm,
          cfgs=cfgs,
          lhs_fn=pulled_lhs_fn,
          rhs_fn=pulled_rhs_fn,
          out_fn=pulled_out_fn,
      ),
      grid=(num_n, num_k, num_gm),
      in_specs=(lhs_spec, rhs_spec, partial_sum_spec, out_fusion_input_specs),
      out_specs=out_specs,
      core_axis_name=core_axis_name,
      dimension_semantics=dimension_semantics,
      _explicit_indices=True,
  )
  partial_sum_in = out_ref if cfgs.has_partial_sum else None
  scratches = [acc_ref, metadata_ref]

  pipeline_fn(
      lhs_operand,
      rhs_operand,
      partial_sum_in,
      out_fusion_input_refs,
      out_ref,
      scratches=scratches,
  )
  if not cfgs.has_partial_sum:
    zero_out_end(
        num_groups_to_zero,
        out_ref,
        semaphore_ref,
    )


def validate_tgmm_inputs(
    group_sizes: jax.Array,
    num_actual_groups: int,
    group_offset: jax.Array | int | None = None,
) -> None:
  """Validates inputs to 'tgmm_v2'.

  Call this eagerly before invoking the kernel. It is not jit-safe because it
  concretizes 'group_offset'.

  Args:
    group_sizes: The sizes of each group.
    num_actual_groups: The number of actual groups.
    group_offset: An optional offset for the group indices.
  """
  group_offset = gmm_v2.normalize_group_offset(group_offset)
  if group_sizes.size < group_offset[0] + num_actual_groups:
    raise ValueError(
        f"group_sizes.size ({group_sizes.size}) must be >= group_offset"
        f" ({group_offset[0]}) + num_actual_groups ({num_actual_groups})"
    )


@jax.jit(
    static_argnames=[
        "num_actual_groups",
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "transpose_out",
    ],
)
def tgmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_m, size_n]
    group_sizes: jax.Array,
    num_actual_groups: int,
    rhs_scale: (
        jax.Array | None
    ) = None,  # [1, 1, size_n] or [num_actual_groups, 1, size_n]
    group_offset: jax.Array | int | None = None,
    partial_sum: jax.Array | None = None,  # [num_actual_groups, size_k, size_n]
    *,
    lhs_scale: jax.Array | None = None,  # [1, 1, size_k] or [G, 1, size_k]
    tile_info: gmm_v2.TileSizes | TileTgmmFn = (
        calculate_tgmm_tiling_from_request
    ),
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    fusion_spec: TgmmFusionSpecProtocol | None = None,
    transpose_out: bool = False,
):
  """Computes a transposed grouped matrix multiplication.

  This kernel computes
  grad_rhs=lhs[sizes[i-1]:sizes[i], :].T @ rhs[sizes[i-1]:sizes[i], :], aka
  grad_rhs = lhs.T @ grad, or its group-wise transpose
  `[num_actual_groups, size_n, size_k]` directly without an HBM transpose copy
  when `transpose_out=True`.

  Args:
    lhs: The left-hand side array with shape [size_m, size_k].
    rhs: The right-hand side array with shape [size_m, size_n].
    group_sizes: The group sizes of lhs with shape [size_lhs_group].
    num_actual_groups: The actual number of groups: weight.shape[0].
    rhs_scale: Optional per-N scale of rhs, with shape [1, 1, size_n] (pooled)
      or [num_actual_groups, 1, size_n] (per-group).
    group_offset: An optional offset for the group indices.
    partial_sum: Optional. Partial sums of shape [num_actual_groups, size_k,
      size_n] (or [num_actual_groups, size_n, size_k] when
      `transpose_out=True`), added to the result inside the kernel (after
      scaling). This avoids a separate HBM round-trip when a TGMM is accumulated
      in chunks, e.g. along m. Groups with no rows return their partial sum
      unchanged. Must have the output dtype; the output is written in place over
      this buffer.
    lhs_scale: Optional per-K scale of lhs, `[1, 1, size_k]` (pooled) or
      `[num_actual_groups, 1, size_k]` (per-group); `out[g] = diag(lhs_scale[g])
      @ (lhs_g.T @ rhs_g) @ diag(rhs_scale[g])`.
    tile_info: Specifies the tiling strategy. Can be a `TileSizes` object or a
      function that takes a `TgmmTilingRequest` and returns one.
    vmem_limit_bytes: The VMEM limit in bytes for the kernel.
    precision: Unused. Exists for compatibility reasons.
    preferred_element_type: Optional jnp.dtype for the output matrix.
    acc_dtype: Optional jnp.dtype for the accumulator.
    fusion_spec: Optional `TgmmFusionSpec` describing fused prologue/epilogue
      functions when invoked via `@op_fusion.fuse`.
    transpose_out: If True, emits `(lhs.T @ rhs).swapaxes(1, 2)` with shape
      `[num_actual_groups, size_n, size_k]` directly into HBM.

  Returns:
    The result of the transposed grouped matrix multiplication, with shape
    [num_actual_groups, size_k, size_n] (or [num_actual_groups, size_n, size_k]
    when `transpose_out=True`).
  """
  del precision
  group_offset = gmm_v2.normalize_group_offset(group_offset)
  if transpose_out:
    lhs, rhs = rhs, lhs
    lhs_scale, rhs_scale = rhs_scale, lhs_scale
    if isinstance(tile_info, gmm_v2.TileSizes):
      tile_info = dataclasses.replace(
          tile_info,
          tile_k=tile_info.tile_n,
          tile_n=tile_info.tile_k,
      )
  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

  # Target VMEM size for the zero-init scratch buffer (zero_ref). The actual
  # allocation may be smaller after capping by size_k and rounding down to a
  # sublane multiple, so this also serves as an upper bound used by
  # calculate_tgmm_tiling when reserving VMEM for zero_ref.
  target_zero_ref_bytes = _TARGET_ZERO_REF_BYTES

  cfgs = make_tgmm_configs(
      lhs,
      rhs,
      rhs_scale,
      partial_sum,
      group_sizes,
      num_actual_groups,
      tile_info=tile_info,
      vmem_limit_bytes=vmem_limit_bytes,
      # pyrefly: ignore[bad-argument-type]
      out_dtype=preferred_element_type,
      acc_dtype=acc_dtype,
      target_zero_ref_bytes=target_zero_ref_bytes,
      is_out_fused=fusion_spec is not None and fusion_spec.is_out_fused,
      lhs_scale=lhs_scale,
      is_lhs_fused=fusion_spec is not None and fusion_spec.is_lhs_fused,
      is_rhs_fused=fusion_spec is not None and fusion_spec.is_rhs_fused,
  )
  dims = cfgs.dims
  tiles = cfgs.tiles

  num_lanes = pltpu.get_tpu_info().num_lanes
  aligned_n = gmm_v2.align_to(dims.size_n, num_lanes)
  # Pad K up to a tile_k multiple so (a) every k-tile written by the matmul
  # stays in-bounds, and (b) the zero-init path can slice in sublane-aligned
  # chunks. tile_k is num_lanes-aligned, which is also sublane-tile-aligned.
  aligned_k = gmm_v2.align_to(dims.size_k, tiles.tile_k)

  if rhs_scale is not None:
    rhs_scale = _prepare_scale(rhs_scale, dims.size_n, num_lanes)
  if lhs_scale is not None:
    lhs_scale = _prepare_scale(lhs_scale, dims.size_k, num_lanes)

  raw_out_type = jax.ShapeDtypeStruct(
      (num_actual_groups, aligned_k, aligned_n), cfgs.out_dtype
  )
  # `out_fusion_input_values` holds external arrays closed over by an output
  # fusion (e.g. epilogue bias or residual), passed as HBM kernel inputs so
  # `emit_pipeline` prefetches their tiles into VMEM for `out_fn`.
  if fusion_spec is not None:
    (
        lhs_operand,
        rhs_operand,
        out_fusion_input_values,
        out_init,
        spec_transform_fn,
    ) = fusion_spec.prepare(
        lhs=lhs,
        rhs=rhs,
        lhs_scale=lhs_scale,
        rhs_scale=rhs_scale,
        cfgs=cfgs,
        raw_out_type=raw_out_type,
    )
  else:
    lhs_operand = OperandRef(value=lhs, scale=lhs_scale)
    rhs_operand = OperandRef(value=rhs, scale=rhs_scale)
    out_fusion_input_values: gmm_v2.OutFusionInputRefs = ()
    out_init = raw_out_type
    spec_transform_fn = None

  max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
  scratch_shapes = [
      # acc_ref
      pltpu.VMEM((tiles.tile_k, tiles.tile_n), cfgs.acc_dtype),
      # metadata_ref
      gmm_v2.MetadataRef(
          gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
          gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
      ),
  ]

  # Prepare zero initializing the drhs[i, :, :] where the group_size[i] is 0.
  out_bytes = jnp.dtype(out_init.dtype).itemsize
  tile_zero_k = target_zero_ref_bytes // num_lanes // out_bytes
  tile_zero_k = min(tile_zero_k, out_init.shape[1])
  size_out_sublane = pltpu.get_tpu_info().get_sublane_tiling(out_init.dtype)
  tile_zero_k = (tile_zero_k // size_out_sublane) * size_out_sublane
  assert tile_zero_k > 0
  scratch_shapes += [
      pltpu.VMEM((tile_zero_k, num_lanes), out_init.dtype),
      pltpu.SemaphoreType.DMA((1,)),
  ]

  kernel_fn = functools.partial(
      tgmm_kernel_main, cfgs=cfgs, spec_transform_fn=spec_transform_fn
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
    in_specs = [
        jax.tree.map(lambda _: hbm_spec, lhs_operand),
        # the tree.map build a
        # OperandRef(value=hbm_spec, scale=None if scale is None else hbm_spec.
        jax.tree.map(lambda _: hbm_spec, rhs_operand),
        jax.tree.map(lambda _: hbm_spec, out_fusion_input_values),
    ]
    out = pl.pallas_call(
        kernel_fn,
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            # pyrefly: ignore[bad-argument-type]
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=get_scope_name(cfgs),
        cost_estimate=get_cost_estimate(cfgs),
        # the metadata here is for profiling, debugging, and cost modeling.
        # It does not affect the kernel's computation.
        # pyrefly: ignore[bad-argument-type]
        metadata=gmm_v2.get_metadata(cfgs),
    )(
        group_sizes,
        group_offset,
        lhs_operand,
        rhs_operand,
        out_fusion_input_values,
    )
    # When output is fused, the epilogue already ran inside the kernel on
    # tile-aligned (size_k, size_n) tiles (so there is no padding to trim) and
    # may have changed `out`'s shape.
    if fusion_spec is not None and fusion_spec.is_out_fused:
      return out
    return out[:, : dims.size_k, : dims.size_n]

  group_sizes = pltpu.with_memory_space_constraint(group_sizes, pltpu.SMEM)
  group_offset = pltpu.with_memory_space_constraint(group_offset, pltpu.SMEM)

  # Configure per-core execution over TensorCore mesh for MegaCore scaling.
  tgmm_kernel = functools.partial(
      pl.kernel,
      kernel_fn,
      mesh=pltpu.TensorCoreMesh(axis_name="core"),
      # pyrefly: ignore[bad-argument-type]
      scratch_types=scratch_shapes,
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=get_scope_name(cfgs),
      cost_estimate=get_cost_estimate(cfgs),
      # the metadata here is for profiling, debugging, and cost modeling.
      # It does not affect the kernel's computation.
      # pyrefly: ignore[bad-argument-type]
      metadata=gmm_v2.get_metadata(cfgs),
  )

  if partial_sum is None:
    out = tgmm_kernel(out_type=out_init)(
        group_sizes,
        group_offset,
        lhs_operand,
        rhs_operand,
        out_fusion_input_values,
    )
  else:
    pad_k = aligned_k - dims.size_k
    pad_n = 0 if gmm_v2.HAS_PAD_REF else aligned_n - dims.size_n
    if pad_k or pad_n:
      partial_sum = jnp.pad(partial_sum, ((0, 0), (0, pad_k), (0, pad_n)))
    out_ref = jax.new_ref(partial_sum)
    tgmm_kernel(out_type=())(
        group_sizes,
        group_offset,
        lhs_operand,
        rhs_operand,
        out_fusion_input_values,
        out_ref,
    )
    out = jax.freeze(out_ref)
  # When output is fused, the epilogue already ran inside the kernel on
  # tile-aligned (size_k, size_n) tiles (so there is no padding to trim) and
  # may have changed `out`'s shape.
  if fusion_spec is not None and fusion_spec.is_out_fused:
    return out
  return out[:, : dims.size_k, : dims.size_n]
