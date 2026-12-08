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
"""Tunable parameters of the routing MoE layer.

`RoutingMoEPlan` exposes optional overrides where `None` delegates to
heuristics, while `ResolvedMoEPlan` holds the concrete parameters consumed by
layer config construction. Plan fields affect performance without changing the
output value, shape, dtype, or sharding of MoE.
"""

import dataclasses
import math
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan_lib


def _auto_scatter_dtype(
    *,
    remote_scatter: bool,
    spec: moe_spec_lib.RoutingMoESpec,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jnp.dtype | None:
  """Returns quantized `scatter_format` dtype when auto-enabled, else None."""
  if (
      not remote_scatter
      or tpu_info is None
      or spec.w2.quant is None
      or spec.x.dtype != jnp.bfloat16
  ):
    return None
  fp8_dtype = jnp.dtype(jnp.float8_e4m3fn)
  # Follow the MXU activation dtype this chip prefers for `w2` (FP8 for FP8 and
  # FP4 weights on TPU v7+); routing_gmm quantizes scatter only to e4m3fn.
  if tpu_info.preferred_quantized_matmul_dtype(spec.w2.dtype) != fp8_dtype:
    return None
  chunk_cols = layout_util.get_packing(fp8_dtype) * tpu_info.num_lanes
  tile_n = None if gmm_plan is None else gmm_plan.tile_n
  if any(n is not None and n % chunk_cols for n in (spec.w2.out_size, tile_n)):
    return None
  return fp8_dtype


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutingMoEPlan:
  """User-provided plan where None fields will be determined by heuristic."""

  # Whether routing_gmm scatters output rows directly to each token's owner.
  remote_scatter: bool | None = None
  # Output format of input_pack fed into routing_gmm's gather input.
  gather_format: out_format.ActivationFormat | None = None
  # Output format of routing_gmm fed into output_reduce_unpack.
  scatter_format: out_format.ActivationFormat | None = None
  # Unresolved sub-kernel plans are forwarded to each kernel to resolve locally.
  gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None
  pack_plan: pack_plan_lib.InputPackPlan | None = None
  combine_plan: combine_plan_lib.OutputReducePlan | None = None
  # Global token chunk size for overlapping collectives with GMM. `None` uses
  # the roofline heuristic; `0` disables chunking.
  token_chunk_size: int | None = None
  # Minimum global tokens to auto-enable quantized activation all-gather.
  quant_gather_min_global_tokens: int | None = None

  def __post_init__(self) -> None:
    if (
        self.quant_gather_min_global_tokens is not None
        and self.quant_gather_min_global_tokens < 0
    ):
      raise ValueError(
          "quant_gather_min_global_tokens must be non-negative, got"
          f" {self.quant_gather_min_global_tokens}."
      )
    if self.token_chunk_size is not None and self.token_chunk_size < 0:
      raise ValueError(
          f"token_chunk_size must be non-negative, got {self.token_chunk_size}."
      )


@dataclass_util.defaults_for(
    RoutingMoEPlan,
    heuristic=(
        "remote_scatter",
        "gather_format",
        "scatter_format",
        "gmm_plan",
        "pack_plan",
        "combine_plan",
        "token_chunk_size",
    ),
    internal=(
        "hbm_utilization",
        "mxu_utilization",
        "collective_to_hbm_bw_ratio",
        "chunk_launch_overhead_s",
        "min_chunk_speedup",
    ),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class MoEPlanDefaults:
  """Static and hardware-derived defaults for unset RoutingMoEPlan fields."""

  # Minimum global tokens to auto-enable quantized activation all-gather.
  quant_gather_min_global_tokens: int
  # Sustained fraction of peak HBM bandwidth for expert weight loads.
  hbm_utilization: float
  # Sustained fraction of peak MXU throughput for grouped matmuls.
  mxu_utilization: float
  # Effective ICI collective bandwidth relative to HBM bandwidth (pltpu.TpuInfo
  # does not expose ICI bandwidth; 0.07 is ~260 GB/s on TPU v7).
  collective_to_hbm_bw_ratio: float
  # Fixed per-chunk kernel and collective dispatch overhead in seconds.
  chunk_launch_overhead_s: float
  # Minimum predicted relative latency reduction required to increase chunks.
  min_chunk_speedup: float

  @classmethod
  def create(
      cls,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Returns default plan parameters for `tpu_info`."""
    del tpu_info
    return cls(
        quant_gather_min_global_tokens=1024,
        hbm_utilization=0.75,
        mxu_utilization=0.60,
        collective_to_hbm_bw_ratio=0.07,
        chunk_launch_overhead_s=40e-6,
        min_chunk_speedup=0.06,
    )


def _quant_gather_min_global_tokens(
    plan: RoutingMoEPlan,
    defaults: MoEPlanDefaults,
) -> int:
  """Returns the minimum global token count to auto-enable FP8 gather."""
  if plan.quant_gather_min_global_tokens is not None:
    return plan.quant_gather_min_global_tokens
  return defaults.quant_gather_min_global_tokens


def _should_use_quant_gather(
    plan: RoutingMoEPlan,
    *,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jnp.dtype | None:
  """Returns quantized `gather_format` dtype when auto-enabled, else None."""
  min_global_tokens = _quant_gather_min_global_tokens(plan, defaults)
  if (
      tpu_info is None
      or spec.num_gather_shards <= 1
      or spec.num_tokens < min_global_tokens
      or spec.x.dtype != jnp.bfloat16
  ):
    return None

  gather_dtype = gmm_plan_lib.preferred_prequant_x_dtype(
      plan.gmm_plan, x_dtype=spec.x.dtype, w=spec.w1, tpu_info=tpu_info
  )
  fp8_dtype = jnp.dtype(jnp.float8_e4m3fn)
  # pack.input_pack currently quantizes only to float8_e4m3fn.
  if gather_dtype != fp8_dtype:
    return None
  default_block_size = gmm_plan_lib.GmmPlanDefaults.create(
      tpu_info
  ).x_quant_block_size
  if default_block_size % tpu_info.num_lanes != 0:
    return None
  chunk_cols = layout_util.get_packing(fp8_dtype) * tpu_info.num_lanes
  if spec.w1.in_size % chunk_cols != 0:
    return None
  if (
      isinstance(spec.w1.quant, tensor_spec.SubchannelQuantSpec)
      and spec.w1.quant.block_size < spec.w1.in_size
  ):
    block_sizes = (default_block_size, spec.w1.quant.block_size)
    if max(block_sizes) % min(block_sizes) != 0:
      return None
  return fp8_dtype


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ChunkRoofline:
  """Unchunked (`C=1`) per-device roofline times for chunk-count selection."""

  tokens_per_expert: float
  tile_pad_rows: float
  mxu_unpadded_s: float
  weight_load_s: float
  all_gather_s: float
  reduce_scatter_s: float
  launch_overhead_s: float


def _estimate_chunked_latency_s(
    num_chunks: int, roofline: _ChunkRoofline
) -> float:
  """Estimates per-device MoE layer latency when split into `num_chunks`."""
  chunk_tokens_per_expert = roofline.tokens_per_expert / num_chunks
  tile_efficiency = chunk_tokens_per_expert / (
      chunk_tokens_per_expert + roofline.tile_pad_rows
  )
  mxu_s = (roofline.mxu_unpadded_s / num_chunks) / tile_efficiency
  gmm_s = max(mxu_s, roofline.weight_load_s)
  ag_s = roofline.all_gather_s / num_chunks
  rs_s = roofline.reduce_scatter_s / num_chunks
  if num_chunks == 1:
    pipeline_s = ag_s + gmm_s + rs_s
  else:
    # Chunk 0 overlaps with AG_1, middle chunks overlap with
    # AG_{i+1} + RS_{i-1}, and the last chunk overlaps with RS_{C-2}.
    pipeline_s = (
        ag_s
        + max(gmm_s, ag_s)
        + (num_chunks - 2) * max(gmm_s, ag_s + rs_s)
        + max(gmm_s, rs_s)
        + rs_s
    )
  return pipeline_s + num_chunks * roofline.launch_overhead_s


def _select_best_chunk_count(
    *,
    num_tokens: int,
    local_num_tokens: int,
    min_quant_gather_global_tokens: int | None,
    min_speedup: float,
    roofline: _ChunkRoofline,
) -> int:
  """Selects the best uniform chunk count (`1` means no chunking)."""
  best_chunks = 1
  best_latency_s = _estimate_chunked_latency_s(1, roofline)
  for num_chunks in (2, 4):
    if local_num_tokens % num_chunks != 0:
      continue
    chunk_global_tokens = num_tokens // num_chunks
    if (
        min_quant_gather_global_tokens is not None
        and chunk_global_tokens < min_quant_gather_global_tokens
    ):
      continue
    candidate_latency_s = _estimate_chunked_latency_s(num_chunks, roofline)
    if candidate_latency_s <= (1.0 - min_speedup) * best_latency_s:
      best_chunks, best_latency_s = num_chunks, candidate_latency_s
  return best_chunks


def _build_chunk_roofline(
    *,
    gather_dtype: jnp.dtype,
    remote_scatter: bool,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    hbm_bytes_per_second: float,
    mxu_ops_per_second: float,
) -> _ChunkRoofline:
  """Derives unchunked per-device roofline times from layer spec and TPU rates."""
  local_experts = spec.w1.group_size // spec.ep_size
  hidden_size = spec.w1.in_size
  local_intermediate = spec.w2.in_size // spec.tp_size
  mxu_col = tpu_info.mxu_column_size
  intermediate_pad_efficiency = local_intermediate / (
      math.ceil(local_intermediate / mxu_col) * mxu_col
  )

  w1_elem_bytes = jax.dtypes.itemsize_bits(spec.w1.dtype) / 8.0
  w2_elem_bytes = jax.dtypes.itemsize_bits(spec.w2.dtype) / 8.0
  weight_bytes_per_device = (
      local_experts
      * hidden_size
      * local_intermediate
      * (2.0 * w1_elem_bytes + w2_elem_bytes)
  )
  weight_load_s = weight_bytes_per_device / (
      defaults.hbm_utilization * hbm_bytes_per_second
  )

  total_flops = (
      6.0
      * (spec.num_tokens * spec.topk / spec.ep_size)
      * hidden_size
      * local_intermediate
  )
  mxu_unpadded_s = total_flops / (
      defaults.mxu_utilization
      * mxu_ops_per_second
      * intermediate_pad_efficiency
  )

  collective_bw = defaults.collective_to_hbm_bw_ratio * hbm_bytes_per_second
  comm_scale = (spec.num_gather_shards - 1) / spec.num_gather_shards
  gather_bytes = jax.dtypes.itemsize_bits(gather_dtype) / 8.0
  all_gather_s = (
      spec.num_tokens * hidden_size * gather_bytes * comm_scale
  ) / collective_bw
  if remote_scatter:
    reduce_scatter_s = 0.0
  else:
    # combine.output_reduce_unpack defaults to bfloat16 regardless of x.dtype.
    out_bytes = jax.dtypes.itemsize_bits(jnp.bfloat16) / 8.0
    reduce_scatter_s = (
        spec.num_tokens * hidden_size * out_bytes * comm_scale
    ) / collective_bw

  return _ChunkRoofline(
      tokens_per_expert=(spec.num_tokens * spec.topk) / spec.w1.group_size,
      tile_pad_rows=mxu_col / 4.0,
      mxu_unpadded_s=mxu_unpadded_s,
      weight_load_s=weight_load_s,
      all_gather_s=all_gather_s,
      reduce_scatter_s=reduce_scatter_s,
      launch_overhead_s=defaults.chunk_launch_overhead_s,
  )


def _auto_token_chunk_size(
    *,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    gather_dtype: jnp.dtype,
    remote_scatter: bool,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
    min_quant_gather_global_tokens: int | None,
) -> int | None:
  """Chooses a uniform global token chunk size from a TPU roofline model."""
  if (
      not spec.use_sp
      or not spec.reduce_output
      or spec.num_gather_shards <= 1
      or spec.local_num_tokens <= 0
      or tpu_info is None
      or spec.w1.group_size <= 0
      or spec.w2.in_size <= 0
      or not tpu_info.is_dtype_supported(spec.w1.dtype)
      or not tpu_info.is_dtype_supported(spec.w2.dtype)
  ):
    return None
  hbm_bytes_per_second = float(
      tpu_info.mem_bw_bytes_per_second() * tpu_info.num_cores
  )
  matmul_dtype = gmm_plan_lib.preferred_matmul_x_dtype(
      gmm_plan, x_dtype=gather_dtype, w=spec.w1, tpu_info=tpu_info
  )
  mxu_ops_per_second = float(
      tpu_info.mxu_ops_per_second(matmul_dtype, spec.w1.dtype)
      * tpu_info.num_cores
  )
  if hbm_bytes_per_second <= 0.0 or mxu_ops_per_second <= 0.0:
    return None

  roofline = _build_chunk_roofline(
      gather_dtype=gather_dtype,
      remote_scatter=remote_scatter,
      defaults=defaults,
      spec=spec,
      tpu_info=tpu_info,
      hbm_bytes_per_second=hbm_bytes_per_second,
      mxu_ops_per_second=mxu_ops_per_second,
  )
  best_chunks = _select_best_chunk_count(
      num_tokens=spec.num_tokens,
      local_num_tokens=spec.local_num_tokens,
      min_quant_gather_global_tokens=min_quant_gather_global_tokens,
      min_speedup=defaults.min_chunk_speedup,
      roofline=roofline,
  )
  return None if best_chunks == 1 else spec.num_tokens // best_chunks


def _resolve_chunk_and_gather(
    plan: RoutingMoEPlan,
    *,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    remote_scatter: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> tuple[int | None, out_format.ActivationFormat | None]:
  """Resolves `token_chunk_size` and raw `gather_format` consistently."""
  raw_gather_format = plan.gather_format
  if raw_gather_format is not None and raw_gather_format.dtype is not None:
    auto_gather_dtype = None
    base_gather_dtype = jnp.dtype(raw_gather_format.dtype)
  else:
    auto_gather_dtype = _should_use_quant_gather(
        plan, defaults=defaults, spec=spec, tpu_info=tpu_info
    )
    base_gather_dtype = auto_gather_dtype or spec.x.dtype

  min_quant_gather_global = _quant_gather_min_global_tokens(plan, defaults)
  if plan.token_chunk_size == 0:
    token_chunk_size = None
  elif plan.token_chunk_size is not None:
    token_chunk_size = plan.token_chunk_size
  else:
    token_chunk_size = _auto_token_chunk_size(
        gmm_plan=plan.gmm_plan,
        gather_dtype=base_gather_dtype,
        remote_scatter=remote_scatter,
        defaults=defaults,
        spec=spec,
        tpu_info=tpu_info,
        min_quant_gather_global_tokens=(
            None if auto_gather_dtype is None else min_quant_gather_global
        ),
    )

  if auto_gather_dtype is None:
    return token_chunk_size, raw_gather_format

  effective_global = (
      min(spec.num_tokens, token_chunk_size)
      if token_chunk_size is not None
      else spec.num_tokens
  )
  if effective_global >= min_quant_gather_global:
    raw_gather_format = out_format.ActivationFormat(
        dtype=auto_gather_dtype,
        quant=out_format.auto_quant,
    )
  return token_chunk_size, raw_gather_format


@dataclass_util.resolves_from(
    RoutingMoEPlan,
    dropped=("quant_gather_min_global_tokens",),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedMoEPlan:
  """Plan with None fields from user-provided plan resolved by heuristic."""

  remote_scatter: bool
  gather_format: out_format.ResolvedActivationFormat
  scatter_format: out_format.ResolvedActivationFormat
  # Sub-kernel plans remain unresolved so each kernel resolves its own locally.
  gmm_plan: gmm_plan_lib.RoutingGmmPlan | None
  pack_plan: pack_plan_lib.InputPackPlan | None
  combine_plan: combine_plan_lib.OutputReducePlan | None
  # Global token chunk size; `None` disables chunking (unlike `RoutingMoEPlan`,
  # where `None` selects the heuristic and `0` disables chunking).
  token_chunk_size: int | None

  def __post_init__(self) -> None:
    if self.token_chunk_size is not None and self.token_chunk_size <= 0:
      raise ValueError(
          f"token_chunk_size must be positive, got {self.token_chunk_size}."
      )

  @classmethod
  def create(
      cls,
      plan: RoutingMoEPlan | None,
      *,
      spec: moe_spec_lib.RoutingMoESpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters.

    Args:
      plan: Optional user-provided plan; `None` uses default heuristics.
      spec: Validated MoE layer problem specification.
      tpu_info: Target TPU hardware info, or `None` to disable auto quant
        gather, auto quant scatter, and auto token chunking.

    Returns:
      Resolved plan with concrete formats and execution flags.
    """
    if plan is None:
      plan = RoutingMoEPlan()

    defaults = MoEPlanDefaults.create(tpu_info)
    remote_scatter = bool(plan.remote_scatter)
    token_chunk_size, raw_gather_format = _resolve_chunk_and_gather(
        plan,
        defaults=defaults,
        spec=spec,
        remote_scatter=remote_scatter,
        tpu_info=tpu_info,
    )
    gather_format = out_format.ResolvedActivationFormat.create(
        raw_gather_format,
        default_dtype=spec.x.dtype,
        default_quant=out_format.ResolvedSubchannel(
            block_size=gmm_plan_lib.GmmPlanDefaults.create(
                tpu_info
            ).x_quant_block_size
        ),
    )
    raw_scatter_format = plan.scatter_format
    if (raw_scatter_format is None or raw_scatter_format.dtype is None) and (
        scatter_dtype := _auto_scatter_dtype(
            remote_scatter=remote_scatter,
            spec=spec,
            gmm_plan=plan.gmm_plan,
            tpu_info=tpu_info,
        )
    ) is not None:
      raw_scatter_format = out_format.ActivationFormat(
          dtype=scatter_dtype,
          quant=out_format.auto_quant,
      )
    scatter_format = out_format.ResolvedActivationFormat.create(
        raw_scatter_format,
        default_dtype=spec.x.dtype,
        default_quant=out_format.ResolvedLaneStrided(
            block_col_size=out_format.tile_size
        ),
    )

    return cls(
        remote_scatter=remote_scatter,
        gather_format=gather_format,
        scatter_format=scatter_format,
        gmm_plan=plan.gmm_plan,
        pack_plan=plan.pack_plan,
        combine_plan=plan.combine_plan,
        token_chunk_size=token_chunk_size,
    )
