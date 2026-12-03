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

"""Analytical tile-level roofline cost model for routing GMM planning."""

import dataclasses
import functools
import math
from typing import Self

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


def _require_non_negative(value: float, name: str) -> None:
  if value < 0:
    raise ValueError(f"{name} must be non-negative, got {value}.")


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RooflineModelParams:
  """Empirical hardware and workload parameters for the GMM roofline model.

  TODO: Calibrate empirical utilization ratios and fixed overheads per
  TPU generation from hardware profiling sweeps instead of sharing one default.
  """

  # Empirical Negative Binomial routing load CV (shot noise at small mean load,
  # expert imbalance at large mean load).
  load_cv: float
  # Empirical utilization/bandwidth ratios relative to peak per-core HBM/MXU.
  scattered_dma_bw_efficiency: float
  mxu_efficiency: float
  vmem_to_hbm_bw_ratio: float
  # TODO: Derive remote scatter ICI bandwidth from chip/topology link
  # specs instead of scaling HBM bandwidth by an empirical ratio.
  remote_scatter_ici_bw_ratio: float
  # Empirical fixed, per-step, and per-padded-slot overheads (seconds).
  padded_slot_descriptor_s: float
  kernel_launch_s: float
  bucketing_dispatch_s: float
  pipeline_step_s: float
  # Empirical penalty for imperfect HBM/compute overlap across groups and VMEM
  # ports at baseline double-buffering (scales inversely with `num_w_buffers`).
  overlap_penalty: float
  # Fraction of MXU streaming time that stretches active vector issue beyond the
  # MXU weight-push floor, spreading weight VLOADs across more cycles.
  vload_spread_stream_fraction: float
  # VMEM weight-VLOAD port utilization threshold above which dense weight VLOADs
  # contend with concurrent HBM-to-VMEM weight DMA on VMEM banks.
  vmem_vload_util_threshold: float
  # Fractional HBM weight-DMA slowdown per unit of excess VLOAD utilization
  # above `vmem_vload_util_threshold` at shallow prefetch (`<= 3` buffers).
  vmem_bank_contention_penalty: float

  def __post_init__(self) -> None:
    for name, value in (
        ("load_cv", self.load_cv),
        ("scattered_dma_bw_efficiency", self.scattered_dma_bw_efficiency),
        ("mxu_efficiency", self.mxu_efficiency),
        ("vmem_to_hbm_bw_ratio", self.vmem_to_hbm_bw_ratio),
        ("remote_scatter_ici_bw_ratio", self.remote_scatter_ici_bw_ratio),
        ("vmem_vload_util_threshold", self.vmem_vload_util_threshold),
    ):
      dataclass_util.require_positive(value, name)
    for name, value in (
        ("vload_spread_stream_fraction", self.vload_spread_stream_fraction),
        ("vmem_vload_util_threshold", self.vmem_vload_util_threshold),
    ):
      if value > 1.0:
        raise ValueError(f"{name} must be at most 1.0, got {value}.")
    for name, value in (
        ("padded_slot_descriptor_s", self.padded_slot_descriptor_s),
        ("kernel_launch_s", self.kernel_launch_s),
        ("bucketing_dispatch_s", self.bucketing_dispatch_s),
        ("pipeline_step_s", self.pipeline_step_s),
        ("overlap_penalty", self.overlap_penalty),
        ("vload_spread_stream_fraction", self.vload_spread_stream_fraction),
        ("vmem_bank_contention_penalty", self.vmem_bank_contention_penalty),
    ):
      _require_non_negative(value, name)

  @classmethod
  def create(
      cls,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Returns default empirical roofline parameters for `tpu_info`."""
    del tpu_info
    return cls(
        load_cv=0.35,
        scattered_dma_bw_efficiency=0.25,
        mxu_efficiency=0.6,
        vmem_to_hbm_bw_ratio=3.0,
        remote_scatter_ici_bw_ratio=0.03,
        padded_slot_descriptor_s=2.0e-9,
        kernel_launch_s=3.0e-6,
        bucketing_dispatch_s=0.5e-6,
        pipeline_step_s=1.0e-6,
        overlap_penalty=0.15,
        vload_spread_stream_fraction=0.25,
        vmem_vload_util_threshold=0.80,
        vmem_bank_contention_penalty=1.0,
    )


def _weight_bytes(w: tensor_spec.WeightSpec) -> float:
  """Returns HBM bytes for one expert's weight, scales, and optional bias."""
  f32_bytes = float(jnp.dtype(jnp.float32).itemsize)
  total = w.in_size * w.out_size * jax.dtypes.itemsize_bits(w.dtype) / 8.0
  match w.quant:
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      scale_bytes = float(jnp.dtype(w.scale_dtype).itemsize)
      total += (w.in_size // block_size) * w.out_size * scale_bytes
      if w.has_global_scale:
        total += w.out_size * f32_bytes
    case tensor_spec.BlockScaledQuantSpec(scale_rows=scale_rows):
      total += scale_rows * w.out_size
    case None:
      pass
  if w.has_bias:
    total += w.out_size * f32_bytes
  return total


def _x_row_bytes(
    spec: gmm_spec_lib.RoutingGmmSpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Returns HBM bytes per input row, including inline scales when quantized."""
  if spec.x.quant is not None:
    return float(spec.x.num_physical_chunks * tpu_info.sublane_bytes)
  return spec.size_k * jax.dtypes.itemsize_bits(spec.x.dtype) / 8.0


def _out_row_bytes(
    spec: gmm_spec_lib.RoutingGmmSpec,
    out_dtype: jnp.dtype,
    *,
    out_is_quantized: bool,
    num_n_slices: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Returns HBM/ICI bytes per output row, including per-slice scale chunks."""
  data_bytes = spec.size_out_n * jax.dtypes.itemsize_bits(out_dtype) / 8.0
  if not out_is_quantized:
    return data_bytes
  return data_bytes + num_n_slices * tpu_info.sublane_bytes


def _group_tile_cost(
    rows: int, tile_m: int, bucket_base: int
) -> tuple[int, int]:
  """Returns `(num_tiles, padded_mxu_rows)` for one expert with `rows` rows."""
  full, rem = divmod(rows, tile_m)
  if rem == 0:
    return full, full * tile_m
  padded_rem = min(tile_m, pl.cdiv(rem, bucket_base) * bucket_base)
  return full + 1, full * tile_m + padded_rem


@functools.lru_cache(maxsize=256)
def _expected_group_work(
    mean_group_rows: float,
    tile_m: int,
    bucket_base: int,
    load_cv: float,
) -> tuple[float, float, float]:
  """Returns `(p_active, E[tiles], E[padded_rows])` for a routed group."""
  exact_pmf_max_mean = 64.0
  exact_pmf_tail_sigmas = 6.0
  quadrature_z_points = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)

  shape_k = 1.0 / (load_cv * load_cv)
  sigma = math.sqrt(mean_group_rows + (load_cv * mean_group_rows) ** 2)

  if mean_group_rows <= exact_pmf_max_mean:
    log_p0 = shape_k * math.log(shape_k / (shape_k + mean_group_rows))
    log_q = math.log(mean_group_rows / (shape_k + mean_group_rows))
    lgamma_k = math.lgamma(shape_k)
    hi = max(tile_m, int(mean_group_rows + exact_pmf_tail_sigmas * sigma) + 2)
    e_tiles = 0.0
    e_padded = 0.0
    for rows in range(1, hi + 1):
      log_p = (
          math.lgamma(rows + shape_k)
          - lgamma_k
          - math.lgamma(rows + 1)
          + log_p0
          + rows * log_q
      )
      prob = math.exp(log_p)
      tiles, padded = _group_tile_cost(rows, tile_m, bucket_base)
      e_tiles += prob * tiles
      e_padded += prob * padded
    return 1.0 - math.exp(log_p0), e_tiles, e_padded

  weights = [math.exp(-0.5 * z * z) for z in quadrature_z_points]
  weight_sum = sum(weights)
  e_tiles = 0.0
  e_padded = 0.0
  for z, weight in zip(quadrature_z_points, weights, strict=True):
    tiles, padded = _group_tile_cost(
        max(1, int(round(mean_group_rows + z * sigma))), tile_m, bucket_base
    )
    e_tiles += (weight / weight_sum) * tiles
    e_padded += (weight / weight_sum) * padded
  return 1.0, e_tiles, e_padded


def _is_remote_scatter(spec: gmm_spec_lib.RoutingGmmSpec) -> bool:
  return (
      spec.scatter is not None
      and spec.scatter.remote_axis is not None
      and spec.size_ep > 1
  )


def _activation_dma_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    shard_rows: float,
    num_tiles: float,
    tile_m: int,
    num_n_slices: int,
    x_row_bytes: float,
    out_row_bytes: float,
    prefetched_x: bool,
    hbm_bw_bytes_per_s: float,
    params: RooflineModelParams,
) -> float:
  """Estimates local HBM activation transfer and padded-slot descriptor time."""
  scatter_eff = params.scattered_dma_bw_efficiency
  t_act = 0.0
  if not prefetched_x:
    x_bw = hbm_bw_bytes_per_s * (
        scatter_eff if spec.gather is not None else 1.0
    )
    t_act += num_n_slices * shard_rows * x_row_bytes / x_bw
  if not _is_remote_scatter(spec):
    out_bw = hbm_bw_bytes_per_s * (
        scatter_eff if spec.scatter is not None else 1.0
    )
    t_act += shard_rows * out_row_bytes / out_bw
  # BranchlessBufferedRef loops over all `tile_m` slots, issuing a zero-byte
  # descriptor per padded row on each n-slice.
  num_routed_hbm = int(spec.gather is not None and not prefetched_x) + int(
      spec.scatter is not None
  )
  pad_rows = max(0.0, num_tiles * tile_m - shard_rows)
  t_act += (
      num_n_slices * pad_rows * num_routed_hbm * params.padded_slot_descriptor_s
  )
  return t_act


def _mxu_push_ops_per_second(
    w: tensor_spec.WeightSpec,
    *,
    lhs_dtype: jnp.dtype,
    x_dtype: jnp.dtype,
    is_prequant: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Returns peak MXU weight-push ops/s for `w` after any pre-matmul cast."""
  dequant_before_mm = (
      not is_prequant
      and lhs_dtype == x_dtype
      and isinstance(w.quant, tensor_spec.SubchannelQuantSpec)
      and w.quant.block_size < tpu_info.mxu_column_size
  )
  if dequant_before_mm or not tpu_info.is_matmul_supported(lhs_dtype, w.dtype):
    return float(tpu_info.mxu_ops_per_second(lhs_dtype, lhs_dtype))
  ops_mm = tpu_info.mxu_ops_per_second(lhs_dtype, w.dtype)
  return float(max(ops_mm, tpu_info.mxu_ops_per_second(w.dtype, w.dtype)))


def _projection_mxu_seconds(
    w: tensor_spec.WeightSpec,
    *,
    lhs_dtype: jnp.dtype,
    x_dtype: jnp.dtype,
    is_prequant: bool,
    total_padded_rows: float,
    num_tiles: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> tuple[float, float]:
  """Returns `(t_mxu, t_vload_span)` in seconds for one weight projection."""
  elements = float(w.in_size * w.out_size)
  ops_eff = params.mxu_efficiency * tpu_info.mxu_ops_per_second(
      lhs_dtype, w.dtype
  )
  t_stream = (2.0 * total_padded_rows * elements) / ops_eff
  # Pushing a `(C, C)` weight block into an MXU takes the same MXU time as
  # streaming `C / 2` rows (`C * K * N` ops), independent of `tile_m`.
  ops_push = _mxu_push_ops_per_second(
      w,
      lhs_dtype=lhs_dtype,
      x_dtype=x_dtype,
      is_prequant=is_prequant,
      tpu_info=tpu_info,
  )
  t_push = (num_tiles * tpu_info.mxu_column_size * elements) / ops_push
  # MXU shadow registers overlap push with streaming (`max(t_stream, t_push)`),
  # while vector-issue spacing stretches the weight-VLOAD window with rows.
  t_mxu = max(t_stream, t_push)
  t_vload_span = max(
      t_stream, t_push + params.vload_spread_stream_fraction * t_stream
  )
  return t_mxu, t_vload_span


def _compute_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    total_padded_rows: float,
    num_tiles: float,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    num_k2_slices: int,
    num_n_slices: int,
    x_row_bytes: float,
    out_row_bytes: float,
    hbm_bw_bytes_per_s: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> tuple[float, tuple[tuple[float, float], ...]]:
  """Returns `(t_compute, ((w_bytes, t_vload_span), ...))` for MXU and VPU."""
  t_mxu, t_span = _projection_mxu_seconds(
      spec.w,
      lhs_dtype=matmul_dtype,
      x_dtype=spec.x.dtype,
      is_prequant=spec.x.quant is not None,
      total_padded_rows=total_padded_rows,
      num_tiles=num_tiles,
      tpu_info=tpu_info,
      params=params,
  )
  vmem_bw = params.vmem_to_hbm_bw_ratio * hbm_bw_bytes_per_s
  w_bytes = _weight_bytes(spec.w)
  if spec.w2 is None:
    vpu_bytes_per_row = num_n_slices * x_row_bytes + out_row_bytes
    t_vpu = (total_padded_rows * vpu_bytes_per_row) / vmem_bw
    return t_mxu + t_vpu, ((w_bytes, t_span + t_vpu),)

  assert w2_matmul_dtype is not None
  w2_x_dtype = gmm_spec_lib.inter_dtype(spec.x)
  t_mxu_w2, t_span_w2 = _projection_mxu_seconds(
      spec.w2,
      lhs_dtype=w2_matmul_dtype,
      x_dtype=w2_x_dtype,
      is_prequant=False,
      total_padded_rows=total_padded_rows,
      num_tiles=num_tiles,
      tpu_info=tpu_info,
      params=params,
  )
  # `w` reads `x` on every k2-slice; `w2` accumulates `out_acc` across slices
  # and writes `out` once.
  acc_row_bytes = spec.size_out_n * jax.dtypes.itemsize_bits(acc_dtype) / 8.0
  t_vpu_w = (total_padded_rows * num_k2_slices * x_row_bytes) / vmem_bw
  vpu_w2_bytes = out_row_bytes + (num_k2_slices - 1) * 2.0 * acc_row_bytes
  t_vpu_w2 = (total_padded_rows * vpu_w2_bytes) / vmem_bw
  return (
      t_mxu + t_mxu_w2 + t_vpu_w + t_vpu_w2,
      (
          (w_bytes, t_span + t_vpu_w),
          (_weight_bytes(spec.w2), t_span_w2 + t_vpu_w2),
      ),
  )


@functools.lru_cache(maxsize=32)
def _peak_vmem_weight_read_bw(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Returns peak VMEM-to-MXU weight-read bandwidth in bytes/s."""
  dtypes = (
      jnp.bfloat16,
      jnp.float8_e4m3fn,
      jnp.int8,
      jnp.int4,
      jnp.float4_e2m1fn,
  )
  peak_byte_ops = max(
      tpu_info.mxu_ops_per_second(dtype, dtype)
      * (jax.dtypes.itemsize_bits(dtype) / 8.0)
      for dtype in dtypes
  )
  return peak_byte_ops / tpu_info.mxu_column_size


def _vmem_bank_contention_seconds(
    *,
    t_hbm_w: float,
    w_vload_bytes: float,
    t_vload_span: float,
    num_w_buffers: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> float:
  """Estimates HBM weight-DMA slowdown from dense weight-VLOAD bursts."""
  if num_w_buffers < 2 or w_vload_bytes <= 0 or t_vload_span <= 0:
    return 0.0
  vload_util = (w_vload_bytes / t_vload_span) / _peak_vmem_weight_read_bw(
      tpu_info
  )
  excess = max(0.0, vload_util - params.vmem_vload_util_threshold)
  # Double- and triple-buffering (`<= 2` prefetch slots) drain to one in-flight
  # DMA under HBM-weight-bound decode; deeper prefetch rings absorb bursts.
  contention_exposure = min(1.0, 2.0 / (num_w_buffers - 1))
  return (
      t_hbm_w
      * params.vmem_bank_contention_penalty
      * excess
      * contention_exposure
  )


def _body_latency_seconds(
    *,
    t_hbm: float,
    t_compute: float,
    t_startup: float,
    t_ici: float,
    num_w_buffers: int,
    params: RooflineModelParams,
) -> float:
  """Combines HBM, compute, and ICI paths for the pipeline steady state."""
  if num_w_buffers == 1:
    return max(t_hbm + t_compute, t_ici)
  overlap = params.overlap_penalty * (2.0 / num_w_buffers)
  # Slot 0's weight DMA is part of t_hbm, so only compute waits on t_startup.
  return max(t_hbm, t_startup + t_compute, t_ici) + overlap * min(
      t_hbm, t_compute
  )


def _remote_scatter_ici_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    shard_rows: float,
    out_row_bytes: float,
    hbm_bw_bytes_per_s: float,
    params: RooflineModelParams,
) -> float:
  """Estimates ICI transfer time for remote EP scatter, or 0 for local."""
  if not _is_remote_scatter(spec):
    return 0.0
  remote_frac = 1.0 - 1.0 / spec.size_ep
  return (remote_frac * shard_rows * out_row_bytes) / (
      params.remote_scatter_ici_bw_ratio * hbm_bw_bytes_per_s
  )


def estimate_kernel_latency_s(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    tile_m: int,
    bucket_base: int,
    tile_k2: int | None,
    tile_n: int,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
    num_w_buffers: int = 2,
    out_is_quantized: bool = False,
    prefetched_x: bool = False,
) -> float:
  """Estimates per-core latency (seconds) of one `routing_gmm` kernel.

  Args:
    spec: Problem specification for the GMM kernel.
    tile_m: Row tile size.
    bucket_base: Minimum row bucket size.
    tile_k2: Intermediate tile size for fused down projection, or None when
      unfused (`spec.w2 is None`).
    tile_n: Output column tile size.
    matmul_dtype: MXU input dtype for `w`.
    w2_matmul_dtype: MXU input dtype for fused `w2`, or None when unfused.
    acc_dtype: Accumulator dtype.
    out_dtype: Output activation dtype.
    tpu_info: Hardware info for the target TensorCore.
    params: Empirical roofline parameters.
    num_w_buffers: Number of VMEM weight prefetch buffers.
    out_is_quantized: Whether the output carries inline per-N-slice scales.
    prefetched_x: Whether `x` is VMEM-resident (zero HBM gather DMA).

  Returns:
    Estimated per-core kernel latency in seconds.
  """
  dataclass_util.require_positive(num_w_buffers, "num_w_buffers")
  hbm_bw_bytes_per_s = float(tpu_info.mem_bw_bytes_per_second)
  local_groups = spec.size_local_groups
  if local_groups == 0 or spec.size_out_m == 0:
    active_groups = num_tiles = total_padded_rows = shard_rows = 0.0
  else:
    global_groups = spec.num_global_groups
    mean_group_rows = spec.size_out_m / global_groups
    p_active, e_tiles, e_padded = _expected_group_work(
        mean_group_rows, tile_m, bucket_base, params.load_cv
    )
    active_groups = max(1.0, local_groups * p_active)
    num_tiles = max(active_groups, local_groups * e_tiles)
    total_padded_rows = max(
        float(min(tile_m, bucket_base)), local_groups * e_padded
    )
    shard_rows = spec.size_out_m * (local_groups / global_groups)

  if spec.w2 is not None:
    assert tile_k2 is not None
    num_k2_slices = pl.cdiv(spec.w2.in_size, tile_k2)
    num_n_slices = 1
  else:
    num_k2_slices = 1
    num_n_slices = pl.cdiv(spec.size_out_n, tile_n)
  # Slicing k2 (inner to gm_id) reloads weights on every m-tile; slicing n
  # (outer to gm_id) still reuses each n-slice across a group's m-tiles.
  w_loads = num_tiles if num_k2_slices > 1 else active_groups

  x_row_bytes = _x_row_bytes(spec, tpu_info)
  out_row_bytes = _out_row_bytes(
      spec,
      out_dtype,
      out_is_quantized=out_is_quantized,
      num_n_slices=num_n_slices,
      tpu_info=tpu_info,
  )
  t_compute, proj_vload_spans = _compute_seconds(
      spec=spec,
      total_padded_rows=total_padded_rows,
      num_tiles=num_tiles,
      matmul_dtype=matmul_dtype,
      w2_matmul_dtype=w2_matmul_dtype,
      acc_dtype=acc_dtype,
      num_k2_slices=num_k2_slices,
      num_n_slices=num_n_slices,
      x_row_bytes=x_row_bytes,
      out_row_bytes=out_row_bytes,
      hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
      tpu_info=tpu_info,
      params=params,
  )
  expert_weight_bytes = sum(
      proj_w_bytes for proj_w_bytes, _ in proj_vload_spans
  )
  t_hbm_w = w_loads * expert_weight_bytes / hbm_bw_bytes_per_s
  t_contention = sum(
      _vmem_bank_contention_seconds(
          t_hbm_w=w_loads * proj_w_bytes / hbm_bw_bytes_per_s,
          w_vload_bytes=num_tiles * proj_w_bytes,
          t_vload_span=proj_span,
          num_w_buffers=num_w_buffers,
          tpu_info=tpu_info,
          params=params,
      )
      for proj_w_bytes, proj_span in proj_vload_spans
  )
  t_act = _activation_dma_seconds(
      spec=spec,
      shard_rows=shard_rows,
      num_tiles=num_tiles,
      tile_m=tile_m,
      num_n_slices=num_n_slices,
      x_row_bytes=x_row_bytes,
      out_row_bytes=out_row_bytes,
      prefetched_x=prefetched_x,
      hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
      params=params,
  )
  t_hbm = t_hbm_w + t_act + t_contention
  t_ici = _remote_scatter_ici_seconds(
      spec=spec,
      shard_rows=shard_rows,
      out_row_bytes=out_row_bytes,
      hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
      params=params,
  )

  total_steps = num_tiles * num_k2_slices * num_n_slices
  if num_tiles > 0:
    slice_weight_bytes = expert_weight_bytes / (num_k2_slices * num_n_slices)
    t_startup = slice_weight_bytes / hbm_bw_bytes_per_s
    t_bucket = params.bucketing_dispatch_s if bucket_base < tile_m else 0.0
  else:
    t_startup = 0.0
    t_bucket = 0.0
  t_body = _body_latency_seconds(
      t_hbm=t_hbm,
      t_compute=t_compute,
      t_startup=t_startup,
      t_ici=t_ici,
      num_w_buffers=num_w_buffers,
      params=params,
  )
  return (
      params.kernel_launch_s
      + t_bucket
      + total_steps * params.pipeline_step_s
      + t_body
  )
