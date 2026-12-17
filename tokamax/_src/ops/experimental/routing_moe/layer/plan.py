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
  # Minimum per-shard tokens to auto-enable quantized activation all-gather.
  quant_gather_min_local_tokens: int | None = None

  def __post_init__(self) -> None:
    if (
        self.quant_gather_min_local_tokens is not None
        and self.quant_gather_min_local_tokens < 0
    ):
      raise ValueError(
          "quant_gather_min_local_tokens must be non-negative, got"
          f" {self.quant_gather_min_local_tokens}."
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
        "hbm_efficiency",
        "mxu_efficiency",
        "ici_to_hbm_bw_ratio",
        "tile_pad_mxu_fraction",
        "chunk_launch_overhead_s",
        "min_chunk_speedup",
        "min_step_up_speedup",
        "candidate_chunk_counts",
    ),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class MoEPlanDefaults:
  """Static and hardware-derived defaults for unset RoutingMoEPlan fields."""

  # Minimum per-shard tokens to auto-enable quantized activation all-gather.
  quant_gather_min_local_tokens: int
  # Internal planner baselines for the auto token-chunking roofline model.
  # Fraction of peak HBM bandwidth sustained during expert weight loads.
  hbm_efficiency: float
  # Fraction of peak MXU throughput sustained during grouped matmuls.
  mxu_efficiency: float
  # Effective per-device ICI collective bandwidth relative to HBM bandwidth.
  ici_to_hbm_bw_ratio: float
  # Fraction of `mxu_column_size` used as an M-dim tile padding proxy.
  tile_pad_mxu_fraction: float
  # Fixed per-chunk kernel and collective launch overhead in seconds.
  chunk_launch_overhead_s: float
  # Minimum predicted speedup over unchunked execution to enable chunking.
  min_chunk_speedup: float
  # Minimum additional predicted speedup required to increase chunk count.
  min_step_up_speedup: float
  # Uniform chunk counts evaluated by the roofline heuristic.
  candidate_chunk_counts: tuple[int, ...]

  @classmethod
  def create(
      cls,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
  ) -> Self:
    """Returns default plan parameters for `tpu_info`."""
    del tpu_info
    return cls(
        # TODO: Derive from activation all-gather quantize/pack breakeven
        # across TPU generations; 256 was chosen empirically on TPU v7.
        quant_gather_min_local_tokens=256,
        # TODO: Measure sustained weight-load HBM efficiency across TPU
        # generations; 0.75 was chosen empirically on TPU v7.
        hbm_efficiency=0.75,
        # TODO: Calibrate sustained grouped-matmul MXU efficiency across
        # TPU generations and dtypes; 0.60 was chosen empirically on TPU v7.
        mxu_efficiency=0.60,
        # TODO: Replace with chip- and topology-aware ICI bandwidth from
        # `ExtendedTpuInfo`; 0.07 assumes a TPU v7 2D/3D torus collective rate
        # and does not account for 1D rings or other TPU generations.
        ici_to_hbm_bw_ratio=0.07,
        # TODO: Derive M-dim bucket padding waste from `bucket_base` /
        # `num_sublanes` rather than `0.25 * mxu_column_size` (empirical proxy
        # chosen on TPU v7 where mxu_column_size=256 gives 64 rows).
        tile_pad_mxu_fraction=0.25,
        # TODO: Measure per-chunk kernel and collective launch overhead
        # across TPU generations; 40 us was chosen empirically on TPU v7.
        chunk_launch_overhead_s=40e-6,
        # TODO: Revisit the 8% entry hysteresis after profiling skewed
        # routing and non-v7 TPU generations.
        min_chunk_speedup=0.08,
        # TODO: Revisit the 3% step-up hysteresis across chunk counts.
        min_step_up_speedup=0.03,
        # Power-of-two chunk counts balancing overlap against weight reloads
        # and unrolled compile time.
        candidate_chunk_counts=(2, 4),
    )


def _quant_gather_min_local_tokens(
    plan: RoutingMoEPlan,
    defaults: MoEPlanDefaults,
) -> int:
  """Returns the minimum per-shard token count to auto-enable FP8 gather."""
  if plan.quant_gather_min_local_tokens is not None:
    return plan.quant_gather_min_local_tokens
  return defaults.quant_gather_min_local_tokens


def _should_use_quant_gather(
    plan: RoutingMoEPlan,
    *,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jnp.dtype | None:
  """Returns quantized `gather_format` dtype when auto-enabled, else None."""
  min_local_tokens = _quant_gather_min_local_tokens(plan, defaults)
  if (
      tpu_info is None
      or spec.num_gather_shards <= 1
      or spec.local_num_tokens < min_local_tokens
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
class _ChunkCostInputs:
  """Per-device shape and rate inputs for `_estimate_chunked_latency_s`."""

  total_tokens: int
  topk: int
  global_experts: int
  ep_size: int
  hidden_size: int
  local_intermediate: int
  mxu_ops: float
  intermediate_pad_efficiency: float
  tile_pad: float
  hbm_time_s: float
  all_gather_time_s: float
  reduce_scatter_time_s: float
  remote_scatter_ici_time_s: float
  defaults: MoEPlanDefaults


def _estimate_chunked_latency_s(
    num_chunks: int, inputs: _ChunkCostInputs
) -> float:
  """Estimates steady-state per-device layer latency for `num_chunks` chunks."""
  chunk_tokens = inputs.total_tokens / num_chunks
  tokens_per_expert = (chunk_tokens * inputs.topk) / inputs.global_experts
  tile_pad_efficiency = tokens_per_expert / (
      tokens_per_expert + inputs.tile_pad
  )
  flops_chunk = (
      6.0
      * (chunk_tokens * inputs.topk / inputs.ep_size)
      * inputs.hidden_size
      * inputs.local_intermediate
  )
  mxu_time_s = flops_chunk / (
      inputs.defaults.mxu_efficiency
      * inputs.mxu_ops
      * inputs.intermediate_pad_efficiency
      * tile_pad_efficiency
  )
  chunk_remote_ici_s = inputs.remote_scatter_ici_time_s / num_chunks
  gmm_time_s = max(mxu_time_s, inputs.hbm_time_s, chunk_remote_ici_s)
  chunk_all_gather_s = inputs.all_gather_time_s / num_chunks
  chunk_reduce_scatter_s = inputs.reduce_scatter_time_s / num_chunks
  if num_chunks == 1:
    pipeline_s = chunk_all_gather_s + gmm_time_s + chunk_reduce_scatter_s
  else:
    # Step 0 overlaps GMM_0 with AG_1, middle steps overlap GMM_i with AG_{i+1}
    # and RS_{i-1}, and the last step overlaps GMM_{C-1} with RS_{C-2}; under
    # remote_scatter=True (chunk_reduce_scatter_s=0), GMM_i's RDMA scatter
    # (chunk_remote_ici_s) shares ICI.
    pipeline_s = (
        chunk_all_gather_s
        + max(gmm_time_s, chunk_all_gather_s + chunk_remote_ici_s)
        + (num_chunks - 2)
        * max(
            gmm_time_s,
            chunk_all_gather_s + chunk_reduce_scatter_s + chunk_remote_ici_s,
        )
        + max(gmm_time_s, chunk_reduce_scatter_s + chunk_remote_ici_s)
        + chunk_reduce_scatter_s
    )
  return pipeline_s + num_chunks * inputs.defaults.chunk_launch_overhead_s


def _select_best_chunk_count(
    *,
    local_num_tokens: int,
    min_quant_gather_local_tokens: int | None,
    inputs: _ChunkCostInputs,
) -> int:
  """Selects the best uniform chunk count (1 means no chunking)."""
  base_latency_s = _estimate_chunked_latency_s(1, inputs)
  best_chunk_count, best_latency_s = 1, base_latency_s
  for num_chunks in inputs.defaults.candidate_chunk_counts:
    if local_num_tokens % num_chunks != 0:
      continue
    chunk_local_tokens = local_num_tokens // num_chunks
    if (
        min_quant_gather_local_tokens is not None
        and chunk_local_tokens < min_quant_gather_local_tokens
    ):
      continue
    candidate_latency_s = _estimate_chunked_latency_s(num_chunks, inputs)
    threshold_s = (
        (1.0 - inputs.defaults.min_chunk_speedup) * base_latency_s
        if best_chunk_count == 1
        else (1.0 - inputs.defaults.min_step_up_speedup) * best_latency_s
    )
    if candidate_latency_s <= threshold_s:
      best_chunk_count, best_latency_s = num_chunks, candidate_latency_s
  return best_chunk_count


def _local_weight_bytes(
    w: tensor_spec.WeightSpec,
    *,
    local_in: int,
    local_out: int,
    tp_size: int,
    shard_in: bool,
) -> float:
  """Returns HBM bytes of one local expert's weight tensor and scales."""
  total = local_in * local_out * jax.dtypes.itemsize_bits(w.dtype) / 8.0
  match w.quant:
    case tensor_spec.SubchannelQuantSpec(block_size=block_size):
      num_blocks = w.in_size // block_size
      local_blocks = (
          max(1, num_blocks // tp_size) if shard_in else num_blocks
      )
      total += (
          local_blocks * local_out * float(jnp.dtype(w.scale_dtype).itemsize)
      )
    case tensor_spec.BlockScaledQuantSpec(scale_rows=scale_rows):
      local_scale_rows = scale_rows // tp_size if shard_in else scale_rows
      total += (
          local_scale_rows
          * local_out
          * float(jnp.dtype(w.scale_dtype).itemsize)
      )
    case None:
      pass
  return total


def _effective_mxu_ops(
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    *,
    gather_dtype: jnp.dtype,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> float:
  """Returns logical-device harmonic MXU ops/s across w1 (2/3) and w2 (1/3)."""
  w1_dtype = gmm_plan_lib.preferred_matmul_x_dtype(
      gmm_plan, x_dtype=gather_dtype, w=spec.w1, tpu_info=tpu_info
  )
  if gmm_plan is not None and gmm_plan.w2_matmul_dtype is not None:
    w2_dtype = jnp.dtype(gmm_plan.w2_matmul_dtype)
  elif gmm_plan is not None and gmm_plan.matmul_dtype is not None:
    w2_dtype = w1_dtype
  else:
    w2_dtype = gmm_plan_lib.preferred_matmul_x_dtype(
        gmm_plan, x_dtype=spec.x.dtype, w=spec.w2, tpu_info=tpu_info
    )
  w1_ops = float(
      tpu_info.mxu_ops_per_second(w1_dtype, spec.w1.dtype) * tpu_info.num_cores
  )
  w2_ops = float(
      tpu_info.mxu_ops_per_second(w2_dtype, spec.w2.dtype) * tpu_info.num_cores
  )
  if w1_ops <= 0.0 or w2_ops <= 0.0:
    return 0.0
  return 3.0 / (2.0 / w1_ops + 1.0 / w2_ops)


def _build_chunk_cost_inputs(
    *,
    gather_dtype: jnp.dtype,
    scatter_dtype: jnp.dtype,
    remote_scatter: bool,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    hbm_bw: float,
    mxu_ops: float,
) -> _ChunkCostInputs:
  """Derives per-device roofline cost inputs from layer spec and TPU rates."""
  global_experts = spec.w1.group_size
  local_experts = global_experts // spec.ep_size
  hidden_size = spec.w1.in_size
  local_intermediate = spec.w2.in_size // spec.tp_size
  mxu_col = tpu_info.mxu_column_size
  intermediate_pad_efficiency = local_intermediate / (
      math.ceil(local_intermediate / mxu_col) * mxu_col
  )
  w1_bytes = _local_weight_bytes(
      spec.w1,
      local_in=hidden_size,
      local_out=2 * local_intermediate,
      tp_size=spec.tp_size,
      shard_in=False,
  )
  w2_bytes = _local_weight_bytes(
      spec.w2,
      local_in=local_intermediate,
      local_out=hidden_size,
      tp_size=spec.tp_size,
      shard_in=True,
  )
  # Assumes fused gate/up+down GMM so HBM traffic is dominated by weight loads
  # rather than intermediate activation spill.
  weight_bytes_per_chip = local_experts * (w1_bytes + w2_bytes)
  hbm_time_s = weight_bytes_per_chip / (defaults.hbm_efficiency * hbm_bw)

  total_tokens = spec.num_tokens
  ici_bw = defaults.ici_to_hbm_bw_ratio * hbm_bw
  comm_scale = (spec.num_gather_shards - 1) / spec.num_gather_shards
  gather_bytes = jax.dtypes.itemsize_bits(gather_dtype) / 8.0
  out_bytes = jax.dtypes.itemsize_bits(spec.x.dtype) / 8.0
  all_gather_time_s = (
      total_tokens * hidden_size * gather_bytes * comm_scale
  ) / ici_bw
  if remote_scatter:
    reduce_scatter_time_s = 0.0
    scatter_bytes = jax.dtypes.itemsize_bits(scatter_dtype) / 8.0
    remote_ep_scale = (spec.ep_size - 1) / spec.ep_size
    remote_rows_per_chip = (total_tokens * spec.topk / spec.ep_size) * (
        remote_ep_scale
    )
    remote_scatter_ici_time_s = (
        remote_rows_per_chip * hidden_size * scatter_bytes
    ) / ici_bw
  else:
    reduce_scatter_time_s = (
        total_tokens * hidden_size * out_bytes * comm_scale
    ) / ici_bw
    remote_scatter_ici_time_s = 0.0
  return _ChunkCostInputs(
      total_tokens=total_tokens,
      topk=spec.topk,
      global_experts=global_experts,
      ep_size=spec.ep_size,
      hidden_size=hidden_size,
      local_intermediate=local_intermediate,
      mxu_ops=mxu_ops,
      intermediate_pad_efficiency=intermediate_pad_efficiency,
      tile_pad=mxu_col * defaults.tile_pad_mxu_fraction,
      hbm_time_s=hbm_time_s,
      all_gather_time_s=all_gather_time_s,
      reduce_scatter_time_s=reduce_scatter_time_s,
      remote_scatter_ici_time_s=remote_scatter_ici_time_s,
      defaults=defaults,
  )


def _auto_token_chunk_size(
    *,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    gather_dtype: jnp.dtype,
    scatter_dtype: jnp.dtype,
    remote_scatter: bool,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
    min_quant_gather_local_tokens: int | None,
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
  hbm_bw = float(tpu_info.mem_bw_bytes_per_second() * tpu_info.num_cores)
  mxu_ops = _effective_mxu_ops(
      gmm_plan, gather_dtype=gather_dtype, spec=spec, tpu_info=tpu_info
  )
  if hbm_bw <= 0.0 or mxu_ops <= 0.0:
    return None

  cost_inputs = _build_chunk_cost_inputs(
      gather_dtype=gather_dtype,
      scatter_dtype=scatter_dtype,
      remote_scatter=remote_scatter,
      defaults=defaults,
      spec=spec,
      tpu_info=tpu_info,
      hbm_bw=hbm_bw,
      mxu_ops=mxu_ops,
  )
  best_chunk_count = _select_best_chunk_count(
      local_num_tokens=spec.local_num_tokens,
      min_quant_gather_local_tokens=min_quant_gather_local_tokens,
      inputs=cost_inputs,
  )
  return None if best_chunk_count == 1 else spec.num_tokens // best_chunk_count


def _resolve_chunk_and_gather(
    plan: RoutingMoEPlan,
    *,
    defaults: MoEPlanDefaults,
    spec: moe_spec_lib.RoutingMoESpec,
    remote_scatter: bool,
    scatter_dtype: jnp.dtype,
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

  min_quant_gather_local = _quant_gather_min_local_tokens(plan, defaults)
  if plan.token_chunk_size == 0:
    token_chunk_size = None
  elif plan.token_chunk_size is not None:
    token_chunk_size = plan.token_chunk_size
  else:
    token_chunk_size = _auto_token_chunk_size(
        gmm_plan=plan.gmm_plan,
        gather_dtype=base_gather_dtype,
        scatter_dtype=scatter_dtype,
        remote_scatter=remote_scatter,
        defaults=defaults,
        spec=spec,
        tpu_info=tpu_info,
        min_quant_gather_local_tokens=(
            None if auto_gather_dtype is None else min_quant_gather_local
        ),
    )

  if auto_gather_dtype is None:
    return token_chunk_size, raw_gather_format

  effective_local = (
      min(spec.local_num_tokens, token_chunk_size // spec.num_gather_shards)
      if token_chunk_size is not None
      else spec.local_num_tokens
  )
  if effective_local >= min_quant_gather_local:
    raw_gather_format = out_format.ActivationFormat(
        dtype=auto_gather_dtype,
        quant=out_format.auto_quant,
    )
  return token_chunk_size, raw_gather_format


@dataclass_util.resolves_from(
    RoutingMoEPlan,
    dropped=("quant_gather_min_local_tokens",),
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
    token_chunk_size, raw_gather_format = _resolve_chunk_and_gather(
        plan,
        defaults=defaults,
        spec=spec,
        remote_scatter=remote_scatter,
        scatter_dtype=scatter_format.dtype,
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

    return cls(
        remote_scatter=remote_scatter,
        gather_format=gather_format,
        scatter_format=scatter_format,
        gmm_plan=plan.gmm_plan,
        pack_plan=plan.pack_plan,
        combine_plan=plan.combine_plan,
        token_chunk_size=token_chunk_size,
    )
