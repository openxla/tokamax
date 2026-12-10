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

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


@dataclasses.dataclass(frozen=True, kw_only=True)
class RooflineModelParams:
  """Empirical hardware and workload parameters for the GMM roofline model.

  TODO: Calibrate empirical utilization ratios and fixed overheads per
  TPU generation from hardware profiling sweeps instead of sharing one default.
  """

  # Empirical Negative Binomial routing load CV (shot noise at small mean load,
  # expert imbalance at large mean load).
  load_cv: float = 0.35
  # Empirical utilization/bandwidth ratios relative to peak per-core HBM/MXU.
  scattered_dma_bw_efficiency: float = 0.25
  # TODO: Model MXU utilization drop at small tile_m (below MXU column
  # width) where weight-push latency dominates compute.
  mxu_efficiency: float = 0.6
  vmem_to_hbm_bw_ratio: float = 3.0
  # TODO: Derive remote scatter ICI bandwidth from chip/topology link
  # specs instead of scaling HBM bandwidth by an empirical ratio.
  remote_scatter_ici_bw_ratio: float = 0.03
  # Empirical fixed, per-step, and per-padded-slot overheads (seconds).
  padded_slot_descriptor_s: float = 2.0e-9
  kernel_launch_s: float = 3.0e-6
  bucketing_dispatch_s: float = 0.5e-6
  pipeline_step_s: float = 1.0e-6
  # Empirical penalty for imperfect HBM/compute overlap across groups and VMEM
  # ports.
  overlap_penalty: float = 0.15

  def __post_init__(self) -> None:
    if self.load_cv <= 0:
      raise ValueError(f"load_cv must be positive, got {self.load_cv}.")
    if self.scattered_dma_bw_efficiency <= 0:
      raise ValueError(
          "scattered_dma_bw_efficiency must be positive, got"
          f" {self.scattered_dma_bw_efficiency}."
      )
    if self.mxu_efficiency <= 0:
      raise ValueError(
          f"mxu_efficiency must be positive, got {self.mxu_efficiency}."
      )
    if self.vmem_to_hbm_bw_ratio <= 0:
      raise ValueError(
          "vmem_to_hbm_bw_ratio must be positive, got"
          f" {self.vmem_to_hbm_bw_ratio}."
      )
    if self.remote_scatter_ici_bw_ratio <= 0:
      raise ValueError(
          "remote_scatter_ici_bw_ratio must be positive, got"
          f" {self.remote_scatter_ici_bw_ratio}."
      )
    if self.padded_slot_descriptor_s < 0:
      raise ValueError(
          "padded_slot_descriptor_s must be non-negative, got"
          f" {self.padded_slot_descriptor_s}."
      )
    if self.kernel_launch_s < 0:
      raise ValueError(
          f"kernel_launch_s must be non-negative, got {self.kernel_launch_s}."
      )
    if self.bucketing_dispatch_s < 0:
      raise ValueError(
          "bucketing_dispatch_s must be non-negative, got"
          f" {self.bucketing_dispatch_s}."
      )
    if self.pipeline_step_s < 0:
      raise ValueError(
          f"pipeline_step_s must be non-negative, got {self.pipeline_step_s}."
      )
    if self.overlap_penalty < 0:
      raise ValueError(
          f"overlap_penalty must be non-negative, got {self.overlap_penalty}."
      )


def _weight_bytes(w: tensor_spec.WeightSpec) -> float:
  """Returns HBM bytes for one expert's weight, scales, and optional bias."""
  f32_bytes = float(jnp.dtype(jnp.float32).itemsize)
  total = w.in_size * w.out_size * jax.dtypes.itemsize_bits(w.dtype) / 8.0
  match w.quant:
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      total += (w.in_size // block_size) * w.out_size * f32_bytes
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
    out_dtype: jnp.dtype,
    out_is_quantized: bool,
    prefetched_x: bool,
    hbm_bw_bytes_per_s: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> float:
  """Estimates local HBM activation transfer and padded-slot DMA overhead."""
  x_row_bytes = _x_row_bytes(spec, tpu_info)
  out_row_bytes = _out_row_bytes(
      spec,
      out_dtype,
      out_is_quantized=out_is_quantized,
      num_n_slices=num_n_slices,
      tpu_info=tpu_info,
  )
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

  # BranchlessBufferedRef loops over all `tile_m` slots per tile, issuing a
  # zero-byte descriptor for each padded row on each n-slice.
  num_routed_hbm = int(spec.gather is not None and not prefetched_x) + int(
      spec.scatter is not None
  )
  pad_rows = max(0.0, num_tiles * tile_m - shard_rows)
  return (
      t_act
      + num_n_slices
      * pad_rows
      * num_routed_hbm
      * params.padded_slot_descriptor_s
  )


def _compute_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    total_padded_rows: float,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    num_k2_slices: int,
    num_n_slices: int,
    hbm_bw_bytes_per_s: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> float:
  """Estimates MXU and per-slice VPU/VMEM compute time."""
  # Assumes flat mxu_efficiency across tile_m; small tile_m regimes are
  # typically HBM weight-DMA bound.
  mxu_eff = params.mxu_efficiency
  ops_w1 = mxu_eff * tpu_info.mxu_ops_per_second(matmul_dtype, spec.w.dtype)
  t_mxu = (2.0 * total_padded_rows * spec.size_k * spec.w.out_size) / ops_w1
  if spec.w2 is not None:
    assert w2_matmul_dtype is not None
    ops_w2 = mxu_eff * tpu_info.mxu_ops_per_second(
        w2_matmul_dtype, spec.w2.dtype
    )
    t_mxu += (
        2.0 * total_padded_rows * spec.w2.in_size * spec.w2.out_size
    ) / ops_w2

  # Slicing k2 re-reads/re-quantizes x and accumulates out_acc in VMEM per
  # slice; slicing n re-quantizes x per slice.
  x_row_bytes = _x_row_bytes(spec, tpu_info)
  acc_row_bytes = spec.size_out_n * jax.dtypes.itemsize_bits(acc_dtype) / 8.0
  slice_bytes_per_row = (num_k2_slices - 1) * (
      x_row_bytes + 2.0 * acc_row_bytes
  ) + (num_n_slices - 1) * x_row_bytes
  t_slice_vpu = (total_padded_rows * slice_bytes_per_row) / (
      params.vmem_to_hbm_bw_ratio * hbm_bw_bytes_per_s
  )
  return t_mxu + t_slice_vpu


def _remote_scatter_ici_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    shard_rows: float,
    out_dtype: jnp.dtype,
    out_is_quantized: bool,
    num_n_slices: int,
    hbm_bw_bytes_per_s: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    params: RooflineModelParams,
) -> float:
  """Estimates ICI transfer time for remote EP scatter, or 0 for local."""
  if not _is_remote_scatter(spec):
    return 0.0
  out_row_bytes = _out_row_bytes(
      spec,
      out_dtype,
      out_is_quantized=out_is_quantized,
      num_n_slices=num_n_slices,
      tpu_info=tpu_info,
  )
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
    out_is_quantized: bool = False,
    prefetched_x: bool = False,
    params: RooflineModelParams | None = None,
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
    out_is_quantized: Whether the output carries inline per-N-slice scales.
    prefetched_x: Whether `x` is VMEM-resident (zero HBM gather DMA).
    params: Empirical roofline parameters, or None to use defaults.

  Returns:
    Estimated per-core kernel latency in seconds.
  """
  # TODO: Account for weight prefetch depth (`num_w_buffers`) so the
  # model can weigh deeper weight buffering against larger `tile_m`.
  if params is None:
    params = RooflineModelParams()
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
    expert_weight_bytes = _weight_bytes(spec.w) + _weight_bytes(spec.w2)
    num_k2_slices = pl.cdiv(spec.w2.in_size, tile_k2)
    num_n_slices = 1
  else:
    expert_weight_bytes = _weight_bytes(spec.w)
    num_k2_slices = 1
    num_n_slices = pl.cdiv(spec.size_out_n, tile_n)
  # Slicing k2 (inner to gm_id) reloads weights on every m-tile; slicing n
  # (outer to gm_id) still reuses each n-slice across a group's m-tiles.
  w_loads = num_tiles if num_k2_slices > 1 else active_groups

  t_hbm = (w_loads * expert_weight_bytes / hbm_bw_bytes_per_s) + (
      _activation_dma_seconds(
          spec=spec,
          shard_rows=shard_rows,
          num_tiles=num_tiles,
          tile_m=tile_m,
          num_n_slices=num_n_slices,
          out_dtype=out_dtype,
          out_is_quantized=out_is_quantized,
          prefetched_x=prefetched_x,
          hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
          tpu_info=tpu_info,
          params=params,
      )
  )
  t_compute = _compute_seconds(
      spec=spec,
      total_padded_rows=total_padded_rows,
      matmul_dtype=matmul_dtype,
      w2_matmul_dtype=w2_matmul_dtype,
      acc_dtype=acc_dtype,
      num_k2_slices=num_k2_slices,
      num_n_slices=num_n_slices,
      hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
      tpu_info=tpu_info,
      params=params,
  )
  t_ici = _remote_scatter_ici_seconds(
      spec=spec,
      shard_rows=shard_rows,
      out_dtype=out_dtype,
      out_is_quantized=out_is_quantized,
      num_n_slices=num_n_slices,
      hbm_bw_bytes_per_s=hbm_bw_bytes_per_s,
      tpu_info=tpu_info,
      params=params,
  )

  total_steps = num_tiles * num_k2_slices * num_n_slices
  if num_tiles > 0:
    slice_weight_bytes = expert_weight_bytes / (num_k2_slices * num_n_slices)
    t_startup = slice_weight_bytes / hbm_bw_bytes_per_s
  else:
    t_startup = 0.0
  t_bucket = params.bucketing_dispatch_s if bucket_base < tile_m else 0.0
  # Slot 0's weight DMA is part of t_hbm, so only compute waits on t_startup.
  # Per-group load variance and shared VMEM ports prevent full HBM/compute
  # overlap, so cutting compute rows (e.g. via bucketing) still saves time.
  t_body = max(
      t_hbm, t_startup + t_compute, t_ici
  ) + params.overlap_penalty * min(t_hbm, t_compute)
  return (
      params.kernel_launch_s
      + t_bucket
      + total_steps * params.pipeline_step_s
      + t_body
  )
