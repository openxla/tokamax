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

import math

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


def _cdiv(a: int, b: int) -> int:
  return (a + b - 1) // b


def _weight_bytes(w: tensor_spec.WeightSpec) -> float:
  """Returns HBM bytes for one expert's weight, scales, and optional bias."""
  total = w.in_size * w.out_size * jax.dtypes.itemsize_bits(w.dtype) / 8.0
  match w.quant:
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      total += (w.in_size // block_size) * w.out_size * 4.0
    case tensor_spec.BlockScaledQuantSpec(scale_rows=scale_rows):
      total += scale_rows * w.out_size
    case None:
      pass
  if w.has_bias:
    total += w.out_size * 4.0
  return total


def _group_tile_cost(
    rows: int, tile_m: int, bucket_base: int
) -> tuple[int, int]:
  """Returns `(num_tiles, padded_mxu_rows)` for one expert with `rows` rows."""
  full, rem = divmod(rows, tile_m)
  if rem == 0:
    return full, full * tile_m
  padded_rem = min(tile_m, _cdiv(rem, bucket_base) * bucket_base)
  return full + 1, full * tile_m + padded_rem


def _expected_group_work(
    lam: float, tile_m: int, bucket_base: int
) -> tuple[float, float, float]:
  """Returns `(p_active, E[tiles], E[padded_rows])` for a routed group."""
  # Negative Binomial with routing load CV 0.35 (Poisson shot noise at small
  # lam, expert load imbalance at large lam).
  cv = 0.35
  shape_k = 1.0 / (cv * cv)
  sigma = math.sqrt(lam + (cv * lam) ** 2)

  if lam <= 64.0:
    log_p0 = shape_k * math.log(shape_k / (shape_k + lam))
    log_q = math.log(lam / (shape_k + lam))
    lgamma_k = math.lgamma(shape_k)
    hi = max(tile_m, int(lam + 6.0 * sigma) + 2)
    e_tiles = 0.0
    e_padded = 0.0
    for r in range(1, hi + 1):
      log_p = (
          math.lgamma(r + shape_k)
          - lgamma_k
          - math.lgamma(r + 1)
          + log_p0
          + r * log_q
      )
      p = math.exp(log_p)
      tiles, padded = _group_tile_cost(r, tile_m, bucket_base)
      e_tiles += p * tiles
      e_padded += p * padded
    return 1.0 - math.exp(log_p0), e_tiles, e_padded

  pts = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
  wts = [math.exp(-0.5 * z * z) for z in pts]
  w_sum = sum(wts)
  e_tiles = 0.0
  e_padded = 0.0
  for z, w in zip(pts, wts, strict=True):
    tiles, padded = _group_tile_cost(
        max(1, int(round(lam + z * sigma))), tile_m, bucket_base
    )
    e_tiles += (w / w_sum) * tiles
    e_padded += (w / w_sum) * padded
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
    r_shard: float,
    n_tiles: float,
    tile_m: int,
    num_n_slices: int,
    out_dtype: jnp.dtype,
    bw: float,
) -> float:
  """Estimates local HBM activation transfer and padded-slot DMA overhead."""
  x_row_b = spec.size_k * jax.dtypes.itemsize_bits(spec.x.dtype) / 8.0
  o_row_b = spec.size_out_n * jax.dtypes.itemsize_bits(out_dtype) / 8.0
  # Scattered 1D row DMAs sustain ~25% of contiguous HBM bandwidth.
  x_bw = bw * (0.25 if spec.gather is not None else 1.0)
  t_act = num_n_slices * r_shard * x_row_b / x_bw
  if not _is_remote_scatter(spec):
    o_bw = bw * (0.25 if spec.scatter is not None else 1.0)
    t_act += r_shard * o_row_b / o_bw

  # BranchlessBufferedRef loops over all `tile_m` slots per tile, issuing a
  # zero-byte descriptor for each padded row on each n-slice.
  num_routed = int(spec.gather is not None) + int(spec.scatter is not None)
  pad_rows = max(0.0, n_tiles * tile_m - r_shard)
  return t_act + num_n_slices * pad_rows * num_routed * 2.0e-9


def _compute_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    total_padded_rows: float,
    matmul_dtype: jnp.dtype,
    w2_matmul_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype,
    num_k2_slices: int,
    num_n_slices: int,
    bw: float,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Estimates MXU and per-slice VPU/VMEM compute time."""
  mxu_eff = 0.6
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
  x_row_b = spec.size_k * jax.dtypes.itemsize_bits(spec.x.dtype) / 8.0
  acc_row_b = spec.size_out_n * jax.dtypes.itemsize_bits(acc_dtype) / 8.0
  slice_bytes_per_row = (num_k2_slices - 1) * (x_row_b + 2.0 * acc_row_b) + (
      num_n_slices - 1
  ) * x_row_b
  t_slice_vpu = (total_padded_rows * slice_bytes_per_row) / (3.0 * bw)
  return t_mxu + t_slice_vpu


def _remote_scatter_ici_seconds(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    r_shard: float,
    out_dtype: jnp.dtype,
    bw: float,
) -> float:
  """Estimates ICI transfer time for remote EP scatter, or 0 for local."""
  if not _is_remote_scatter(spec):
    return 0.0
  o_row_b = spec.size_out_n * jax.dtypes.itemsize_bits(out_dtype) / 8.0
  remote_frac = 1.0 - 1.0 / spec.size_ep
  return (remote_frac * r_shard * o_row_b) / (0.03 * bw)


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
) -> float:
  """Estimates per-core latency (seconds) of one `routing_gmm` kernel."""
  bw = float(tpu_info.mem_bw_bytes_per_second)
  g_local = spec.size_local_groups
  if g_local == 0 or spec.size_out_m == 0:
    g_act = n_tiles = total_padded_rows = r_shard = 0.0
  else:
    g_global = spec.num_global_groups
    lam = spec.size_out_m / g_global
    p_active, e_tiles, e_padded = _expected_group_work(lam, tile_m, bucket_base)
    g_act = max(1.0, g_local * p_active)
    n_tiles = max(g_act, g_local * e_tiles)
    total_padded_rows = max(float(min(tile_m, bucket_base)), g_local * e_padded)
    r_shard = spec.size_out_m * (g_local / g_global)

  if spec.w2 is not None:
    assert tile_k2 is not None
    w_expert_b = _weight_bytes(spec.w) + _weight_bytes(spec.w2)
    num_k2_slices = _cdiv(spec.w2.in_size, tile_k2)
    num_n_slices = 1
  else:
    w_expert_b = _weight_bytes(spec.w)
    num_k2_slices = 1
    num_n_slices = _cdiv(spec.size_out_n, tile_n)
  # Slicing k2 (inner to gm_id) reloads weights on every m-tile; slicing n
  # (outer to gm_id) still reuses each n-slice across a group's m-tiles.
  w_loads = n_tiles if num_k2_slices > 1 else g_act

  t_hbm = (w_loads * w_expert_b / bw) + _activation_dma_seconds(
      spec=spec,
      r_shard=r_shard,
      n_tiles=n_tiles,
      tile_m=tile_m,
      num_n_slices=num_n_slices,
      out_dtype=out_dtype,
      bw=bw,
  )
  t_compute = _compute_seconds(
      spec=spec,
      total_padded_rows=total_padded_rows,
      matmul_dtype=matmul_dtype,
      w2_matmul_dtype=w2_matmul_dtype,
      acc_dtype=acc_dtype,
      num_k2_slices=num_k2_slices,
      num_n_slices=num_n_slices,
      bw=bw,
      tpu_info=tpu_info,
  )
  t_ici = _remote_scatter_ici_seconds(
      spec=spec, r_shard=r_shard, out_dtype=out_dtype, bw=bw
  )

  total_steps = n_tiles * num_k2_slices * num_n_slices
  t_startup = (w_expert_b / (num_k2_slices * num_n_slices)) / bw
  t_launch = 3.0e-6
  t_bucket = 0.5e-6 if bucket_base < tile_m else 0.0
  # Slot 0's weight DMA is part of t_hbm, so only compute waits on t_startup.
  # Per-group load variance and shared VMEM ports prevent full HBM/compute
  # overlap, so cutting compute rows (e.g. via bucketing) still saves time.
  t_body = max(t_hbm, t_startup + t_compute, t_ici) + 0.15 * min(
      t_hbm, t_compute
  )
  return t_launch + t_bucket + total_steps * 1.0e-6 + t_body
