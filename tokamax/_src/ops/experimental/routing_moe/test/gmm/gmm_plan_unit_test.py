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
"""Unit tests for the routing_gmm planner.

The planner only does arithmetic on shapes and TPU info, so these tests run on
CPU against a fixed TPU generation.
"""

import dataclasses
import functools
import math
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import hijax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import metadata
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import roofline
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm.memory import sram_io


def _tpu_info() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)


def _make_x_spec(
    rows: int,
    cols: int,
    *,
    prequantized: bool,
    x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> spec.ActivationSpec:
  if prequantized:
    return spec.ActivationSpec(
        row_size=rows,
        col_size=cols,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec.SubchannelQuantSpec(
            block_size=cols, is_replicated_scale=True
        ),
    )
  return spec.ActivationSpec(
      row_size=rows, col_size=cols, dtype=jnp.dtype(x_dtype), quant=None
  )


def _make_routing_specs(
    routed_rows: int,
    *,
    with_gather: bool,
    with_scatter: bool,
    remote_scatter: bool,
) -> tuple[spec.RoutingSpec | None, spec.RoutingSpec | None]:
  """Builds the gather and scatter routing specs of `_make_spec`."""
  gather = scatter = None
  if with_gather:
    gather = spec.RoutingSpec(num_indices=routed_rows, remote_axis=None)
  if with_scatter:
    scatter = spec.RoutingSpec(
        num_indices=routed_rows,
        remote_axis=("ep",) if remote_scatter else None,
    )
  return gather, scatter


def _make_spec(
    num_tokens: int,
    *,
    quantized: bool = True,
    with_down: bool = False,
    size_n: int = 1280,
    size_k2: int = 768,
    size_k: int = 2560,
    num_experts: int = 512,
    ep_size: int = 4,
    top_k: int = 10,
    x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w_dtype: jnp.dtype | None = None,
    row_group: bool = True,
    with_scatter: bool = True,
    remote_scatter: bool = False,
    has_bias: bool = False,
    num_w_q_blocks: int = 1,
    w_q_block_size: int | None = None,
    routed: bool = True,
    with_gather: bool = True,
    fused_gate_up: bool | None = None,
    prequantized_x: bool = False,
    size_out_m_override: int | None = None,
    e4m3_scale: bool = False,
) -> gmm_spec_lib.RoutingGmmSpec:
  """Builds a RoutingGmmSpec, by default for a 512-expert, top-10 MoE layer."""
  if with_down:
    size_n = 2 * size_k2
  if fused_gate_up is None:
    fused_gate_up = with_down
  routed_rows = (
      num_tokens * top_k if size_out_m_override is None else size_out_m_override
  )
  x = _make_x_spec(
      num_tokens if with_gather else routed_rows,
      size_k,
      prequantized=prequantized_x,
      x_dtype=x_dtype,
  )
  w_dtype = (
      w_dtype
      if w_dtype is not None
      else jnp.dtype(jnp.float8_e4m3fn if quantized else jnp.bfloat16)
  )

  def weight_spec(
      in_size: int, out_size: int, *, fused_gate_up: bool = False
  ) -> spec.WeightSpec:
    quant = None
    if quantized:
      quant_cls = (
          spec.E4m3SubchannelQuantSpec
          if e4m3_scale
          else spec.SubchannelQuantSpec
      )
      quant = quant_cls(
          block_size=w_q_block_size or in_size // num_w_q_blocks,
          is_replicated_scale=False,
      )
    return spec.WeightSpec(
        group_size=num_experts // ep_size,
        in_size=in_size,
        out_size=out_size,
        dtype=w_dtype,
        quant=quant,
        has_bias=has_bias,
        fused_gate_up=fused_gate_up,
    )

  # Gate/up projection, and optionally the down projection, which takes the
  # activation of the gate/up output (half its width).
  w = weight_spec(size_k, size_n, fused_gate_up=fused_gate_up)
  w2 = weight_spec(size_n // 2, size_k) if with_down else None
  gather = scatter = None
  if routed:
    gather, scatter = _make_routing_specs(
        routed_rows,
        with_gather=with_gather,
        with_scatter=with_scatter,
        remote_scatter=remote_scatter,
    )
  return gmm_spec_lib.RoutingGmmSpec(
      x=x,
      w=w,
      w2=w2,
      gather=gather,
      scatter=scatter,
      num_global_groups=num_experts,
      fuse_act="silu" if with_down else None,
      size_ep=ep_size if remote_scatter else 1,
      size_row_group=routed_rows if row_group else 0,
  )


def _resolve(
    num_tokens: int,
    custom_plan: gmm_plan.RoutingGmmPlan | None = None,
    *,
    quantized: bool = True,
    prequantized_x: bool = False,
    with_down: bool = False,
    out_format: out_format_lib.ActivationFormat | None = None,
    size_n: int = 1280,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
    w_dtype: jnp.dtype | None = None,
    row_group: bool = True,
    **spec_kwargs: Any,
) -> gmm_plan.ResolvedGmmPlan:
  """Resolves the plan of `_make_spec(num_tokens, ...)`."""
  gmm_spec = _make_spec(
      num_tokens,
      quantized=quantized,
      with_down=with_down,
      size_n=size_n,
      w_dtype=w_dtype,
      row_group=row_group,
      prequantized_x=prequantized_x,
      **spec_kwargs,
  )
  resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=gmm_plan.inter_dtype(gmm_spec.x),
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  return gmm_plan.ResolvedGmmPlan.create(
      custom_plan,
      spec=gmm_spec,
      out_format=resolved_out_format,
      tpu_info=_tpu_info() if tpu_info is None else tpu_info,
  )


def _make_config(
    num_tokens: int,
    custom_plan: gmm_plan.RoutingGmmPlan | None = None,
    *,
    quantized: bool = True,
    row_group: bool = True,
    with_down: bool = False,
    with_scatter: bool = True,
    **spec_kwargs: Any,
) -> gmm_config.RoutingGmmConfig:
  """Builds a RoutingGmmConfig, by default for a 512-expert, top-10 MoE layer."""
  gmm_spec = _make_spec(
      num_tokens,
      quantized=quantized,
      row_group=row_group,
      with_down=with_down,
      with_scatter=with_scatter,
      **spec_kwargs,
  )
  resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
      None,
      default_dtype=gmm_spec.x.dtype,
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  tpu_info = _tpu_info()
  resolved_plan = gmm_plan.ResolvedGmmPlan.create(
      custom_plan,
      spec=gmm_spec,
      out_format=resolved_out_format,
      tpu_info=tpu_info,
  )
  return gmm_config.RoutingGmmConfig.create(
      spec=gmm_spec,
      out_format=resolved_out_format,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )


class TileMTest(parameterized.TestCase):
  """Checks the tile_m the planner picks."""

  @parameterized.product(num_tokens=[1, 4, 8], quantized=[True, False])
  def test_decode_tile_is_one_sublane_tile(
      self, num_tokens: int, quantized: bool
  ):
    # An expert gets at most one row per token, so one sublane tile suffices.
    resolved = _resolve(num_tokens, quantized=quantized)
    min_tile_m = _tpu_info().num_sublanes
    self.assertEqual(resolved.tile_m, min_tile_m)
    self.assertEqual(resolved.bucket_rows, [min_tile_m])

  @parameterized.product(quantized=[True, False])
  def test_zero_tokens_uses_one_sublane_tile(self, quantized: bool):
    min_tile_m = _tpu_info().num_sublanes
    self.assertEqual(_resolve(0, quantized=quantized).tile_m, min_tile_m)

  def test_zero_or_unspecified_load_uses_token_cap(self):
    base = _make_spec(128, quantized=False, row_group=False)
    no_rows = spec.RoutingSpec(num_indices=0, remote_axis=None)
    spec_zero_m = dataclasses.replace(base, gather=no_rows, scatter=no_rows)
    spec_zero_groups = dataclasses.replace(
        base, w=dataclasses.replace(base.w, group_size=0), num_global_groups=0
    )
    resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=base.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    for gmm_spec in (spec_zero_m, spec_zero_groups):
      resolved = gmm_plan.ResolvedGmmPlan.create(
          None,
          spec=gmm_spec,
          out_format=resolved_out_format,
          tpu_info=_tpu_info(),
      )
      self.assertEqual(resolved.tile_m, 128)
      self.assertEqual(resolved.bucket_rows, [128])

  @parameterized.parameters(12, 64, 200)
  def test_direct_tile_is_capped_at_tokens(self, num_tokens: int):
    min_tile_m = _tpu_info().num_sublanes
    self.assertEqual(
        _resolve(num_tokens, routed=False).tile_m,
        min_tile_m * math.ceil(num_tokens / min_tile_m),
    )

  @parameterized.parameters(256, 4096)
  def test_direct_tile_is_unchanged_from_256_tokens(self, num_tokens: int):
    self.assertEqual(_resolve(num_tokens, routed=False).tile_m, 256)

  def test_routed_tile_scales_with_mean_group_load(self):
    token_counts = (12, 64, 256, 512, 1024, 2048, 3072, 4096, 8192)
    tile_ms = [
        _resolve(n, with_down=True, size_k2=256).tile_m for n in token_counts
    ]
    self.assertEqual(tile_ms, sorted(tile_ms))
    self.assertGreater(len(set(tile_ms)), 3)
    self.assertEqual(tile_ms[0], 16)
    self.assertEqual(tile_ms[-1], 256)
    self.assertEqual(
        _resolve(512, with_down=True, size_k2=256).bucket_rows, [32]
    )

  def test_high_load_keeps_two_buckets_even_for_small_expert_weights(self):
    # At 16,384 tokens (320 mean rows/expert), small weights (< 12 MiB) still
    # keep [128, 256] buckets so tail tiles <= 128 rows halve MXU/DMA work.
    resolved = _resolve(16384)
    self.assertEqual(resolved.tile_m, 256)
    self.assertEqual(resolved.bucket_rows, [128, 256])

  def test_large_weights_fuse_with_k2_slicing_at_low_load_and_unfuse_at_high(
      self,
  ):
    # Large weights (~36 MiB/expert) cannot fit fused untiled on TPU 7x. At low
    # load (~1 tile/expert), fused k2-slicing avoids weight reloads and beats
    # unfused; at high load (multi-tile/expert), k2-slicing reloads weights per
    # m-tile so the roofline unfuses.
    low_load = _resolve(
        64,
        with_down=True,
        size_k=6144,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
    )
    high_load = _resolve(
        8192,
        with_down=True,
        size_k=6144,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
    )
    self.assertTrue(low_load.fuse_up_and_down)
    self.assertIsNotNone(low_load.tile_k2)
    self.assertLess(low_load.tile_k2, 2048)
    self.assertFalse(high_load.fuse_up_and_down)

  def test_hardware_rates_and_larger_vmem_adapt_across_chips(self):
    tpu_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    for info in (tpu_7x, tpu_8i, tpu_8t):
      self.assertGreater(info.mem_bw_bytes_per_second, 0)
      self.assertGreater(
          info.mxu_ops_per_second(
              jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)
          ),
          0,
      )
      self.assertGreater(
          info.mxu_ops_per_second(
              jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e4m3fn)
          ),
          0,
      )
    # TPU 8i has larger VMEM than TPU 7x, so high-load 36 MiB experts fit fused
    # untiled instead of unfusing.
    plan_8i = _resolve(
        8192,
        with_down=True,
        size_k=6144,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
        tpu_info=tpu_8i,
    )
    self.assertTrue(plan_8i.fuse_up_and_down)
    self.assertEqual(plan_8i.tile_k2, 2048)

  def test_large_expert_weights_keep_two_buckets_above_bucket_base(self):
    # 2,560 x 6,144 fp8 weights are 15 MiB per expert (>= 12 MiB threshold).
    small_batch = _resolve(16, size_n=6144)
    self.assertEqual(small_batch.bucket_rows, [16])
    for num_tokens in (8192, 16384):
      with self.subTest(num_tokens=num_tokens):
        resolved = _resolve(num_tokens, size_n=6144)
        self.assertEqual(resolved.tile_m, 256)
        self.assertEqual(resolved.bucket_rows, [128, 256])

  @parameterized.parameters(8192, 16384)
  def test_large_prefill_reaches_max_tile_m(self, num_tokens: int):
    self.assertLessEqual(_resolve(num_tokens, with_down=True).tile_m, 256)
    self.assertEqual(_resolve(16384, with_down=True).tile_m, 256)
    self.assertEqual(_resolve(16384, with_down=False).tile_m, 256)

  def test_max_tile_m_caps_routed_tile_m(self):
    unbounded = _resolve(
        8192,
        with_down=False,
        with_gather=False,
        with_scatter=True,
        size_k=3072,
        size_n=2048,
    )
    self.assertGreater(unbounded.tile_m, 128)
    capped = _resolve(
        8192,
        gmm_plan.RoutingGmmPlan(max_tile_m=128),
        with_down=False,
        with_gather=False,
        with_scatter=True,
        size_k=3072,
        size_n=2048,
    )
    self.assertEqual(capped.tile_m, 128)

  def test_explicit_tile_m_is_kept(self):
    custom_plan = gmm_plan.RoutingGmmPlan(tile_m=128)
    self.assertEqual(_resolve(8, custom_plan).tile_m, 128)
    fused_plan = gmm_plan.RoutingGmmPlan(tile_m=256)
    self.assertEqual(_resolve(256, fused_plan, with_down=True).tile_m, 256)

  @parameterized.named_parameters(
      ("tpu_7x_overlay_reserve", pltpu.ChipVersion.TPU_7X, 64 * 1024),
      ("tpu_8i_sc_spmem_reserve", pltpu.ChipVersion.TPU_8I, 2 * 1024 * 1024),
      ("tpu_8t_sc_spmem_reserve", pltpu.ChipVersion.TPU_8T, 8 * 1024 * 1024),
  )
  def test_default_vmem_limit_reserves_xla_headroom(
      self, chip: pltpu.ChipVersion, expected_reserve: int
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    expected = tpu_info.vmem_capacity_bytes - expected_reserve
    self.assertEqual(tpu_info.vmem_budget_bytes, expected)
    self.assertEqual(
        _resolve(
            8, gmm_plan.RoutingGmmPlan(prefetched_x=False), tpu_info=tpu_info
        ).vmem_limit_bytes,
        expected,
    )
    oversized = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=tpu_info.vmem_capacity_bytes
    )
    self.assertEqual(
        _resolve(8, oversized, tpu_info=tpu_info).vmem_limit_bytes, expected
    )

  @parameterized.parameters(False, True)
  def test_vmem_limit_reserves_prefetched_x_headroom(
      self, prequantized_x: bool
  ):
    tpu_info = _tpu_info()
    budget = tpu_info.vmem_budget_bytes
    x = _make_spec(9, prequantized_x=prequantized_x).x
    sublanes = tpu_info.num_sublanes
    padded_m = ((x.row_size + sublanes - 1) // sublanes) * sublanes
    x_bytes = padded_m * x.num_physical_chunks * 4 * tpu_info.num_lanes
    expected = (budget - 2 * x_bytes) & ~4095
    self.assertEqual(
        _resolve(
            9, prequantized_x=prequantized_x, tpu_info=tpu_info
        ).vmem_limit_bytes,
        expected,
    )
    self.assertEqual(
        _resolve(
            9,
            gmm_plan.RoutingGmmPlan(prefetched_x=False),
            prequantized_x=prequantized_x,
            tpu_info=tpu_info,
        ).vmem_limit_bytes,
        budget,
    )
    explicit_limit = 16 * 1024 * 1024
    self.assertEqual(
        _resolve(
            9,
            gmm_plan.RoutingGmmPlan(vmem_limit_bytes=explicit_limit),
            prequantized_x=prequantized_x,
            tpu_info=tpu_info,
        ).vmem_limit_bytes,
        explicit_limit,
    )

  def test_forced_fusion_steps_tile_m_down_to_fit_vmem(self):
    # At 16,384 tokens with unquantized bf16 weights, a 22 MiB budget cannot
    # fit untiled fused weights so default unfuses at tile_m=256 while forced
    # fusion slices k2; with untiled k2 under 32 MiB, forced fusion steps
    # tile_m down to 128.
    tight_budget = dict(
        vmem_limit_bytes=22 * 1024 * 1024, vmem_usage_fraction=1.0
    )
    default_plan = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(**tight_budget),
        quantized=False,
        with_down=True,
    )
    forced_sliced = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(fuse_up_and_down=True, **tight_budget),
        quantized=False,
        with_down=True,
    )
    forced_untiled = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True,
            tile_k2=768,
            vmem_limit_bytes=32 * 1024 * 1024,
            vmem_usage_fraction=1.0,
        ),
        quantized=False,
        with_down=True,
    )
    self.assertFalse(default_plan.fuse_up_and_down)
    self.assertEqual(default_plan.tile_m, 256)
    self.assertTrue(forced_sliced.fuse_up_and_down)
    self.assertIsNotNone(forced_sliced.tile_k2)
    self.assertLess(forced_sliced.tile_k2, 768)
    self.assertTrue(forced_untiled.fuse_up_and_down)
    self.assertEqual(forced_untiled.tile_m, 128)

  def test_forced_fusion_step_down_aligns_non_power_of_two_tile_m(self):
    # At 200 direct tokens, default tile_m is clamped to 200 (25 * 8,
    # ~30.1 MiB); stepping down under a 28 MiB budget must stay a multiple of
    # num_sublanes (128 at ~27.4 MiB, not 200 // 2 = 100).
    cfg = _make_config(
        200,
        gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True,
            vmem_limit_bytes=28 * 1024 * 1024,
            vmem_usage_fraction=1.0,
        ),
        quantized=False,
        with_down=True,
        routed=False,
    )
    self.assertTrue(cfg.plan.fuse_up_and_down)
    self.assertEqual(cfg.plan.tile_m, 128)
    self.assertEqual(cfg.plan.bucket_rows, [128])

  def test_forced_fusion_step_down_respects_explicit_bucket_base(self):
    # Under a 26 MiB budget, tile_m=128 (~27.4 MiB) does not fit untiled while
    # smaller tile_m does; an explicit bucket_base=128 bounds the step-down so
    # RoutingGmmConfig validation never sees tile_m < bucket_base.
    tighter_budget = dict(
        vmem_limit_bytes=26 * 1024 * 1024, vmem_usage_fraction=1.0
    )
    unbounded = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(fuse_up_and_down=True, **tighter_budget),
        quantized=False,
        with_down=True,
    )
    self.assertLess(unbounded.tile_m, 128)

    cfg = _make_config(
        16384,
        gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True, bucket_base=128, **tighter_budget
        ),
        quantized=False,
        with_down=True,
    )
    self.assertEqual(cfg.plan.bucket_base, 128)
    self.assertGreaterEqual(cfg.plan.tile_m, cfg.plan.bucket_base)


class FusedK2SlicingTest(parameterized.TestCase):
  """Checks when the fused kernel slices the intermediate (k2) dim."""

  def test_fits_whole_k2_when_vmem_allows(self):
    # A layer that fits fused with the whole k2 dim is never sliced.
    resolved = _resolve(8, with_down=True)
    self.assertTrue(resolved.fuse_up_and_down)
    # `_resolve(with_down=True)` uses an intermediate size of 1536 // 2.
    self.assertEqual(resolved.tile_k2, 768)

  def test_remote_scatter_selects_split_k2_plan(self):
    # With a remote unpermute at full load, the planner keeps tile_m=256 and
    # slices k2.
    resolved = _resolve(
        16384,
        with_down=True,
        size_k=7168,
        size_k2=3072,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_q_block_size=512,
        remote_scatter=True,
    )
    self.assertTrue(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_m, 256)
    self.assertEqual(resolved.tile_k2, 512)
    self.assertEqual(resolved.tile_n, 7168)
    self.assertEqual(resolved.num_w_buffers, 2)

  def test_local_scatter_falls_back_to_unfused(self):
    # Without a remote unpermute at full load, slicing k2 is not worth it: run
    # unfused.
    resolved = _resolve(
        16384,
        with_down=True,
        size_k=7168,
        size_k2=3072,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_q_block_size=512,
        remote_scatter=False,
    )
    self.assertFalse(resolved.fuse_up_and_down)


class MatmulDtypeTest(parameterized.TestCase):
  """Checks the matmul dtype the planner picks."""

  @parameterized.product(
      chip=[
          pltpu.ChipVersion.TPU_7X,
          pltpu.ChipVersion.TPU_8I,
          pltpu.ChipVersion.TPU_8T,
      ],
      w_dtype=[jnp.float4_e2m1fn, jnp.int4, jnp.uint4],
  )
  def test_4bit_weights_resolve_to_fp8_activation(
      self, chip: pltpu.ChipVersion, w_dtype: jax.typing.DTypeLike
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = _resolve(
        8, tpu_info=tpu_info, with_down=True, w_dtype=jnp.dtype(w_dtype)
    )
    self.assertEqual(resolved.matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))
    self.assertEqual(resolved.x_quant_block_size, 512)
    self.assertTrue(resolved.fuse_up_and_down)

  @parameterized.product(
      chip=[
          pltpu.ChipVersion.TPU_V5E,
          pltpu.ChipVersion.TPU_V5P,
          pltpu.ChipVersion.TPU_V6E,
      ],
      w_dtype=[jnp.int4, jnp.uint4],
  )
  def test_pre_v7_4bit_int_weights_resolve_to_int8_activation(
      self, chip: pltpu.ChipVersion, w_dtype: jax.typing.DTypeLike
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = _resolve(
        8, tpu_info=tpu_info, with_down=True, w_dtype=jnp.dtype(w_dtype)
    )
    self.assertEqual(resolved.matmul_dtype, jnp.dtype(jnp.int8))
    self.assertEqual(resolved.x_quant_block_size, 512)
    self.assertTrue(resolved.fuse_up_and_down)

  @parameterized.product(
      chip=[
          pltpu.ChipVersion.TPU_V4,
          pltpu.ChipVersion.TPU_7X,
          pltpu.ChipVersion.TPU_8I,
          pltpu.ChipVersion.TPU_8T,
      ],
      w_dtype=[jnp.int8, jnp.uint8],
  )
  def test_int8_weights_without_native_int8_mxu_fall_back_to_unquantized_x(
      self, chip: pltpu.ChipVersion, w_dtype: jax.typing.DTypeLike
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = _resolve(
        8, tpu_info=tpu_info, with_down=True, w_dtype=jnp.dtype(w_dtype)
    )
    self.assertEqual(resolved.matmul_dtype, jnp.dtype(jnp.bfloat16))
    self.assertIsNone(resolved.x_quant_block_size)

  @parameterized.named_parameters(
      ("v6e_fp8_e4m3fn", pltpu.ChipVersion.TPU_V6E, jnp.float8_e4m3fn),
      ("tpu_8i_fp8_fnuz", pltpu.ChipVersion.TPU_8I, jnp.float8_e4m3b11fnuz),
  )
  def test_fp8_weights_without_supported_fp8_activation_fall_back_to_unquantized_x(
      self, chip: pltpu.ChipVersion, w_dtype: jax.typing.DTypeLike
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = _resolve(8, tpu_info=tpu_info, w_dtype=jnp.dtype(w_dtype))
    self.assertEqual(resolved.matmul_dtype, jnp.dtype(jnp.bfloat16))
    self.assertIsNone(resolved.x_quant_block_size)

  def test_unsupported_weight_dtype_raises(self):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V6E
    )
    with self.assertRaisesRegex(
        NotImplementedError, "weights are not supported"
    ):
      _resolve(8, tpu_info=tpu_info, w_dtype=jnp.dtype(jnp.float4_e2m1fn))

  def test_explicit_matmul_dtype_bypasses_fp8_activation_lookup(self):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V6E
    )
    custom_plan = gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16)
    resolved = _resolve(
        8, custom_plan, tpu_info=tpu_info, w_dtype=jnp.dtype(jnp.float8_e4m3fn)
    )
    self.assertEqual(resolved.matmul_dtype, jnp.bfloat16)
    self.assertIsNone(resolved.x_quant_block_size)

  def test_small_w_blocks_keep_x_unquantized(self):
    # size_k=2560 in 20 blocks gives 128-wide blocks, below the MXU width so we
    # dequant weight before the matmul for better mxu utilization.
    # In this case, we don't quantize the activations. Otherwise, fp8 @ bf16
    # costs precision and buys no speed.
    resolved = _resolve(8, num_w_q_blocks=20)
    self.assertEqual(resolved.matmul_dtype, jnp.bfloat16)
    self.assertIsNone(resolved.x_quant_block_size)

  def test_small_w_blocks_keep_explicit_matmul_dtype(self):
    custom_plan = gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float8_e4m3fn)
    resolved = _resolve(8, custom_plan, num_w_q_blocks=20)
    self.assertEqual(resolved.matmul_dtype, jnp.float8_e4m3fn)

  @parameterized.named_parameters(
      dict(
          testcase_name="unquantized_bf16_defaults_to_bf16",
          x_dtype=jnp.bfloat16,
          out_format=None,
          custom_plan=None,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="unquantized_f32_promotes_default_to_f32",
          x_dtype=jnp.float32,
          out_format=None,
          custom_plan=None,
          expected=jnp.float32,
      ),
      dict(
          testcase_name="quantized_out_with_f32_x_keeps_bf16",
          x_dtype=jnp.float32,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
          ),
          custom_plan=None,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="explicit_bf16_on_f32_is_preserved",
          x_dtype=jnp.float32,
          out_format=None,
          custom_plan=gmm_plan.RoutingGmmPlan(acc_dtype=jnp.bfloat16),
          expected=jnp.bfloat16,
      ),
  )
  def test_acc_dtype_resolution(
      self,
      x_dtype: jax.typing.DTypeLike,
      out_format: out_format_lib.ActivationFormat | None,
      custom_plan: gmm_plan.RoutingGmmPlan | None,
      expected: jax.typing.DTypeLike,
  ):
    resolved = _resolve(
        8,
        custom_plan,
        quantized=False,
        x_dtype=x_dtype,
        w_dtype=jnp.dtype(x_dtype),
        out_format=out_format,
        size_n=1024,
    )
    self.assertEqual(resolved.acc_dtype, jnp.dtype(expected))


class NumWBuffersTest(parameterized.TestCase):
  """Checks the number of weight buffers the planner picks."""

  @parameterized.product(
      num_tokens=[1, 8, 128, 256, 4096], quantized=[True, False]
  )
  def test_spare_vmem_grows_weight_buffers_to_default_max(
      self, num_tokens: int, quantized: bool
  ):
    resolved = _resolve(num_tokens, quantized=quantized)
    self.assertEqual(resolved.num_w_buffers, 8)

  @parameterized.parameters(2, 4, 6)
  def test_max_num_w_buffers_caps_growth(self, max_num_w_buffers: int):
    custom_plan = gmm_plan.RoutingGmmPlan(max_num_w_buffers=max_num_w_buffers)
    resolved = _resolve(8, custom_plan)
    self.assertEqual(resolved.num_w_buffers, max_num_w_buffers)

  @parameterized.parameters(2, 4, 6)
  def test_explicit_num_w_buffers_is_kept(self, num_w_buffers: int):
    custom_plan = gmm_plan.RoutingGmmPlan(num_w_buffers=num_w_buffers)
    self.assertEqual(_resolve(8, custom_plan).num_w_buffers, num_w_buffers)

  def test_extra_weight_buffers_step_down_smoothly_for_fusion(self):
    resolved = _resolve(8, with_down=True)
    self.assertTrue(resolved.fuse_up_and_down)
    self.assertEqual(resolved.num_w_buffers, 8)
    # 32 MiB fits 7 buffers for w alone, and steps down smoothly to 5 buffers
    # once w2 is included; 16 MiB steps all the way down to 2 buffers.
    for vmem_mib, expected_buffers in ((32, 5), (16, 2)):
      for fuse_up_and_down in (None, True):
        with self.subTest(vmem_mib=vmem_mib, fuse_up_and_down=fuse_up_and_down):
          custom_plan = gmm_plan.RoutingGmmPlan(
              vmem_limit_bytes=vmem_mib * 1024 * 1024,
              fuse_up_and_down=fuse_up_and_down,
          )
          resolved = _resolve(8, custom_plan, with_down=True)
          self.assertTrue(resolved.fuse_up_and_down)
          self.assertEqual(resolved.num_w_buffers, expected_buffers)


class W2MatmulDtypeTest(parameterized.TestCase):
  """Checks automatic mixed-precision selection for the down projection."""

  def test_small_tile_uses_unquantized_lhs_when_hw_supports_mixed_matmul(self):
    resolved = _resolve(8, with_down=True)
    self.assertEqual(resolved.matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.bfloat16))

  def test_large_tile_uses_quantized_lhs(self):
    resolved = _resolve(512, with_down=True)
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))

  def test_explicit_matmul_dtype_overrides_w2(self):
    custom_plan = gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float8_e4m3fn)
    resolved = _resolve(8, custom_plan, with_down=True)
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))

  def test_explicit_w2_matmul_dtype_is_kept(self):
    custom_plan = gmm_plan.RoutingGmmPlan(w2_matmul_dtype=jnp.float8_e4m3fn)
    resolved = _resolve(8, custom_plan, with_down=True)
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))

  def test_w2_matmul_dtype_without_down_projection_raises(self):
    custom_plan = gmm_plan.RoutingGmmPlan(w2_matmul_dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "w2_matmul_dtype requires w2"):
      _resolve(8, custom_plan, with_down=False)

  def test_w2_matmul_dtype_without_fusion_raises(self):
    custom_plan = gmm_plan.RoutingGmmPlan(
        fuse_up_and_down=False, w2_matmul_dtype=jnp.bfloat16
    )
    with self.assertRaisesRegex(
        ValueError, "w2_matmul_dtype requires fuse_up_and_down=True"
    ):
      _resolve(8, custom_plan, with_down=True)

  def test_w2_matmul_dtype_is_none_without_down_projection(self):
    self.assertIsNone(_resolve(8, with_down=False).w2_matmul_dtype)

  def test_falls_back_to_quantized_lhs_without_mixed_matmul_support(self):
    # TPU v6e has native int8 x int8, but no native bf16 x int8 matmul.
    tpu_v6e = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V6E
    )
    resolved = _resolve(
        8, tpu_info=tpu_v6e, with_down=True, w_dtype=jnp.dtype(jnp.int8)
    )
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.int8))

  def test_small_w2_quant_block_uses_quantized_lhs(self):
    gmm_spec = _make_spec(8, with_down=True)
    assert gmm_spec.w2 is not None
    small_block_w2 = dataclasses.replace(
        gmm_spec.w2,
        quant=spec.SubchannelQuantSpec(
            block_size=128, is_replicated_scale=False
        ),
    )
    gmm_spec = dataclasses.replace(gmm_spec, w2=small_block_w2)
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        None, spec=gmm_spec, out_format=out_fmt, tpu_info=_tpu_info()
    )
    self.assertEqual(resolved.w2_matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))


class QuantStashPlanTest(parameterized.TestCase):

  def test_unquantized_out_resolves_stash_fields_to_none(self):
    resolved = _resolve(8)
    self.assertIsNone(resolved.num_stash_buffers)
    self.assertIsNone(resolved.stash_dtype)

  def test_quantized_out_resolves_default_stash_fields(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    resolved = _resolve(8, out_format=fmt, size_n=1024)
    self.assertEqual(resolved.num_stash_buffers, 2)
    self.assertEqual(resolved.stash_dtype, jnp.dtype(jnp.bfloat16))

  def test_explicit_supported_stash_fields_are_preserved(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    custom_plan = gmm_plan.RoutingGmmPlan(
        num_stash_buffers=2, stash_dtype=jnp.bfloat16
    )
    resolved = _resolve(8, custom_plan, out_format=fmt, size_n=1024)
    self.assertEqual(resolved.num_stash_buffers, 2)
    self.assertEqual(resolved.stash_dtype, jnp.dtype(jnp.bfloat16))

  @parameterized.named_parameters(
      dict(
          testcase_name="extra_stash_buffers",
          extra_plan=gmm_plan.RoutingGmmPlan(num_stash_buffers=3),
      ),
      dict(
          testcase_name="wider_stash_dtype",
          extra_plan=gmm_plan.RoutingGmmPlan(stash_dtype=jnp.float32),
      ),
  )
  def test_tiling_and_fusion_vmem_estimates_account_for_stash(
      self, extra_plan: gmm_plan.RoutingGmmPlan
  ):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    # 13.5 MB fits tile_m=256 with 2 bf16 stash buffers (13,377,536 bytes), but
    # overflows to tile_m=128 with 3 buffers or f32 stash dtype. 512 tokens with
    # 16 experts give 320 expected rows per group so target >= 256.
    single_budget = dict(vmem_limit_bytes=13_500_000, vmem_usage_fraction=1.0)
    default_single = _resolve(
        512,
        gmm_plan.RoutingGmmPlan(**single_budget),
        out_format=fmt,
        size_n=1024,
        num_experts=16,
    )
    larger_stash_single = _resolve(
        512,
        dataclasses.replace(extra_plan, **single_budget),
        out_format=fmt,
        size_n=1024,
        num_experts=16,
    )
    self.assertEqual(default_single.tile_m, 256)
    self.assertEqual(larger_stash_single.tile_m, 128)

    # 13.55 MB fits fused untiled up/down with tile_m=32 and 2 bf16 stash
    # buffers (13,459,456 bytes), but must slice k2 with 3 buffers or f32 stash.
    fused_budget = dict(
        tile_m=32, vmem_limit_bytes=13_550_000, vmem_usage_fraction=1.0
    )
    default_two_stage = _resolve(
        32,
        gmm_plan.RoutingGmmPlan(**fused_budget),
        with_down=True,
        out_format=fmt,
    )
    larger_stash_two_stage = _resolve(
        32,
        dataclasses.replace(extra_plan, **fused_budget),
        with_down=True,
        out_format=fmt,
    )
    self.assertTrue(default_two_stage.fuse_up_and_down)
    self.assertEqual(default_two_stage.tile_k2, 768)
    self.assertTrue(larger_stash_two_stage.fuse_up_and_down)
    self.assertIsNotNone(larger_stash_two_stage.tile_k2)
    self.assertLess(larger_stash_two_stage.tile_k2, 768)


def _shape_bytes(shape: tuple[int, ...], dtype: jax.typing.DTypeLike) -> int:
  return math.prod(shape) * jnp.dtype(dtype).itemsize


def _leaf_name(path: jax.tree_util.KeyPath) -> str:
  return jax.tree_util.keystr(path, simple=True, separator=".")


def _traced_metadata_smem_allocations(
    cfg: gmm_config.RoutingGmmConfig,
    metadata_in: metadata.MetadataInputs[jax.Array],
) -> dict[str, int]:
  """Logical bytes of each SMEM allocation for the metadata helper kernel."""
  if jax.typeof(metadata_in.group_sizes).memory_space != pltpu.SMEM:
    raise ValueError(
        "smem_allocations must be called under jit, where SMEM constraints are"
        " active."
    )
  allocs = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(metadata_in):
    if jax.typeof(leaf).memory_space == pltpu.SMEM:
      key = _leaf_name(path)
      assert key not in allocs
      allocs[key] = _shape_bytes(leaf.shape, leaf.dtype)
  for path, ref in jax.tree_util.tree_leaves_with_path(
      metadata.MetadataRef.create_smem_types(cfg)
  ):
    if ref.memory_space == pltpu.SMEM:
      key = _leaf_name(path)
      assert key not in allocs
      allocs[key] = _shape_bytes(ref.shape, ref.dtype)
  return allocs


def _traced_smem_allocations(
    cfg: gmm_config.RoutingGmmConfig,
    metadata_ref: metadata.MetadataRef[jax.Array],
    inputs: sram_io.PipelineInputs[jax.Array],
) -> dict[str, int]:
  """Logical bytes of each SMEM allocation for the main routing GMM kernel."""
  allocs = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(metadata_ref):
    if jax.typeof(leaf).memory_space == pltpu.SMEM:
      key = _leaf_name(path)
      assert key not in allocs
      allocs[key] = _shape_bytes(leaf.shape, leaf.dtype)
  for path, leaf in jax.tree_util.tree_leaves_with_path(inputs):
    if jax.typeof(leaf).memory_space == pltpu.SMEM:
      key = _leaf_name(path)
      assert key not in allocs
      allocs[key] = _shape_bytes(leaf.shape, leaf.dtype)
  pipeline_smem_keys = {
      (
          jax.tree_util.GetAttrKey("inputs"),
          jax.tree_util.GetAttrKey("gather_idx"),
      ): "gather_idx_buffers",
      (
          jax.tree_util.GetAttrKey("inputs"),
          jax.tree_util.GetAttrKey("scatter_idx"),
      ): "scatter_idx_buffers",
      (
          jax.tree_util.GetAttrKey("out"),
          jax.tree_util.GetAttrKey("sent_counts"),
      ): "sent_counts",
  }
  pipeline_allocs = sram_io.PipelineAllocs.create(
      cast(sram_io.PipelineInputs[hijax.TransformedRef], inputs),
      cast(metadata.MetadataRef[hijax.TransformedRef], metadata_ref),
      cfg,
  )
  for path, ref in jax.tree_util.tree_leaves_with_path(pipeline_allocs):
    if getattr(ref, "memory_space", None) != pltpu.SMEM:
      continue
    key = pipeline_smem_keys.get(path[:2], _leaf_name(path))
    allocs[key] = allocs.get(key, 0) + _shape_bytes(ref.shape, ref.dtype)
  return allocs


def _weight_wrapper(
    weight_spec: spec.WeightSpec | None,
) -> arg.SingleWeightWrapper | None:
  if weight_spec is None:
    return None
  scale = None
  if weight_spec.quant is not None:
    scale = jax.ShapeDtypeStruct(
        weight_spec.scale_shape, weight_spec.scale_dtype
    )
  return arg.SingleWeightWrapper(
      weight=jax.ShapeDtypeStruct(weight_spec.shape, weight_spec.dtype),
      scale=scale,
      bias=None,
      spec=weight_spec,
  )


def _routing_wrapper(
    routing_spec: spec.RoutingSpec | None,
) -> arg.RoutingWrapper | None:
  if routing_spec is None:
    return None
  return arg.RoutingWrapper(
      indices=jax.ShapeDtypeStruct((routing_spec.num_indices,), jnp.int32),
      spec=routing_spec,
  )


def _trace_and_record(
    act_data,
    w_wrapper,
    w2_wrapper,
    group_sizes,
    row_group,
    gather,
    scatter,
    raw_metadata,
    *,
    cfg: gmm_config.RoutingGmmConfig,
    metadata_allocs: dict[str, int],
    gmm_allocs: dict[str, int],
) -> None:
  metadata_in = metadata._prepare_metadata_inputs(
      group_sizes, None, cfg, row_group=row_group
  )
  metadata_allocs.update(_traced_metadata_smem_allocations(cfg, metadata_in))
  metadata_ref, inputs, _ = kernel._prepare_kernel_args(
      act_data,
      w_wrapper,
      w2_wrapper,
      metadata_ref=raw_metadata,
      gather=gather,
      scatter=scatter,
      cfg=cfg,
  )
  gmm_allocs.update(_traced_smem_allocations(cfg, metadata_ref, inputs))


def _kernel_smem_pair(
    cfg: gmm_config.RoutingGmmConfig,
) -> tuple[dict[str, int], dict[str, int]]:
  """Returns `(metadata_allocs, gmm_allocs)` SMEM dicts for `cfg`."""
  sds = jax.ShapeDtypeStruct
  spec_val = cfg.spec
  metadata_allocs: dict[str, int] = {}
  gmm_allocs: dict[str, int] = {}
  act_wrapper = arg.ActivationWrapper(
      data=sds(spec_val.x.physical_compact_shape, spec_val.x.dtype),
      scale=None,
      spec=spec_val.x,
  )
  row_group = (
      sds((spec_val.size_row_group,), jnp.int32)
      if spec_val.size_row_group
      else None
  )
  raw_metadata = jax.tree.map(
      lambda r: sds(r.shape, r.dtype),
      metadata.MetadataRef.create_smem_types(cfg),
  )
  trace_fn = functools.partial(
      _trace_and_record,
      cfg=cfg,
      metadata_allocs=metadata_allocs,
      gmm_allocs=gmm_allocs,
  )
  jax.eval_shape(
      trace_fn,
      act_wrapper,
      _weight_wrapper(spec_val.w),
      _weight_wrapper(spec_val.w2),
      sds((spec_val.num_global_groups,), jnp.int32),
      row_group,
      _routing_wrapper(spec_val.gather),
      _routing_wrapper(spec_val.scatter),
      raw_metadata,
  )
  return metadata_allocs, gmm_allocs


def _kernel_smem(cfg: gmm_config.RoutingGmmConfig) -> dict[str, int]:
  """SMEM allocations that `routing_gmm` hands its main kernel for `cfg`."""
  _, gmm_allocs = _kernel_smem_pair(cfg)
  return gmm_allocs


class SmemBudgetTest(parameterized.TestCase):
  """Checks the SMEM budget and kernel SMEM allocation accounting."""

  def test_budget(self):
    # int(0.6 * 1 MiB) - 32 KiB = 596,377 B on TPU v7x.
    self.assertEqual(_tpu_info().smem_budget_bytes, 596_377)

  def test_smem_allocations_outside_jit_raises(self):
    cfg = _make_config(8, quantized=False, row_group=False)
    spec_val = cfg.spec
    metadata_in = metadata._prepare_metadata_inputs(
        jnp.zeros((spec_val.num_global_groups,), jnp.int32),
        None,
        cfg,
        row_group=None,
    )
    with self.assertRaisesRegex(
        ValueError, "smem_allocations must be called under jit"
    ):
      _traced_metadata_smem_allocations(cfg, metadata_in)

  def test_smem_total_is_derived_from_kernel_args(self):
    # Streamed indices, so the gather and scatter tables are HBM ring buffers.
    custom_plan = gmm_plan.RoutingGmmPlan(
        live_group_walk=True, smem_indices=False
    )
    cfg = _make_config(4096, custom_plan)
    meta_allocs, gmm_allocs = _kernel_smem_pair(cfg)
    self.assertEqual(meta_allocs["row_group"], 4 * 40960)
    self.assertEqual(
        sum(meta_allocs.values()),
        # group_sizes, group_offset, row_group, tile tables, and num_gm.
        4 * 512 + 4 + 4 * 40960 + 3 * (4 * cfg.max_num_gm) + 4,
    )
    self.assertEqual(
        sum(gmm_allocs.values()),
        # Tile tables, num_gm, and the gather and scatter index buffers.
        3 * (4 * cfg.max_num_gm)
        + 4
        + 2 * (4 * cfg.plan.num_idx_buffers * cfg.plan.idx_buffer_size),
    )
    meta_est = gmm_plan.metadata_smem_estimate(cfg.spec, cfg.plan)
    gmm_est = gmm_plan.smem_estimate(cfg.spec, cfg.plan)
    self.assertEqual(meta_est, meta_allocs)
    self.assertEqual(gmm_est, gmm_allocs)

  def test_forced_walk_raises_under_static_budget(self):
    # 18000 tokens * top-k 10: row_group is 720,000 B, over the 596,377 B
    # budget.
    with self.assertRaisesRegex(ValueError, "row_group.*596377"):
      _make_config(18000, gmm_plan.RoutingGmmPlan(live_group_walk=True))

  def test_live_group_walk_requires_row_group(self):
    forced = gmm_plan.RoutingGmmPlan(live_group_walk=True)
    with self.assertRaisesRegex(ValueError, "requires the row_group"):
      _make_config(8, forced, row_group=False)

  def test_default_live_group_walk_without_row_group_uses_sorted_walk(self):
    self.assertTrue(_resolve(8, row_group=True).live_group_walk)
    self.assertFalse(_resolve(8, row_group=False).live_group_walk)

  def test_compute_metadata_rejects_missing_row_group(self):
    cfg = _make_config(8, gmm_plan.RoutingGmmPlan(live_group_walk=True))
    with self.assertRaisesRegex(ValueError, "requires row_group"):
      metadata.compute_metadata(
          jnp.zeros((cfg.spec.num_global_groups,), jnp.int32),
          None,
          cfg,
          row_group=None,
      )

  def test_separate_kernel_smem_budgets_allow_combined_over_budget(self):
    # row_group (200 KB) lives only in the metadata kernel while gather_idx and
    # scatter_idx (400 KB) live only in the main kernel; combined > 596,377 B.
    cfg = _make_config(
        50000, gmm_plan.RoutingGmmPlan(live_group_walk=True), top_k=1
    )
    self.assertTrue(cfg.plan.smem_indices)
    meta_allocs = gmm_plan.metadata_smem_estimate(cfg.spec, cfg.plan)
    gmm_allocs = gmm_plan.smem_estimate(cfg.spec, cfg.plan)
    budget = cfg.tpu_info.smem_budget_bytes
    self.assertLessEqual(sum(meta_allocs.values()), budget)
    self.assertLessEqual(sum(gmm_allocs.values()), budget)
    combined = sum((meta_allocs | gmm_allocs).values())
    self.assertGreater(combined, budget)

  def test_metadata_kernel_overflow_without_live_walk_raises(self):
    # Large num_global_groups overflows group_sizes in the metadata kernel even
    # when live_group_walk=False and main-kernel SMEM fits.
    with self.assertRaisesRegex(
        ValueError, "Routing gmm metadata SMEM allocations.*group_sizes"
    ):
      _make_config(
          8,
          gmm_plan.RoutingGmmPlan(live_group_walk=False),
          num_experts=150_000,
          ep_size=100,
      )

  def test_main_kernel_smem_indices_overflow_raises(self):
    with self.assertRaisesRegex(
        ValueError, "Routing gmm SMEM allocations.*smem_indices=False"
    ):
      _make_config(
          80_000,
          gmm_plan.RoutingGmmPlan(live_group_walk=False, smem_indices=True),
          top_k=1,
      )


class SmemEstimateMatchesKernelTest(parameterized.TestCase):
  """Checks metadata_smem_estimate and smem_estimate match traced kernels."""

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_1_up_walk",
          num_tokens=1,
          with_down=False,
          with_scatter=False,
          row_group=True,
          live_group_walk=True,
      ),
      dict(
          testcase_name="decode_16_up_sorted",
          num_tokens=16,
          with_down=False,
          with_scatter=False,
          row_group=True,
          live_group_walk=False,
      ),
      dict(
          testcase_name="decode_16_fused_walk",
          num_tokens=16,
          with_down=True,
          with_scatter=True,
          row_group=True,
          live_group_walk=True,
      ),
      dict(
          testcase_name="decode_16_up_no_row_group",
          num_tokens=16,
          with_down=False,
          with_scatter=False,
          row_group=False,
          live_group_walk=False,
      ),
      dict(
          testcase_name="prefill_256_up_walk",
          num_tokens=256,
          with_down=False,
          with_scatter=False,
          row_group=True,
          live_group_walk=True,
      ),
      dict(
          testcase_name="prefill_256_up_sorted",
          num_tokens=256,
          with_down=False,
          with_scatter=False,
          row_group=True,
          live_group_walk=False,
      ),
      dict(
          testcase_name="prefill_256_fused_sorted",
          num_tokens=256,
          with_down=True,
          with_scatter=True,
          row_group=True,
          live_group_walk=False,
      ),
      dict(
          testcase_name="prefill_4096_up_walk",
          num_tokens=4096,
          with_down=False,
          with_scatter=False,
          row_group=True,
          live_group_walk=True,
      ),
      dict(
          testcase_name="prefill_4096_fused_sorted",
          num_tokens=4096,
          with_down=True,
          with_scatter=True,
          row_group=True,
          live_group_walk=False,
      ),
      dict(
          testcase_name="prefill_4096_up_no_row_group",
          num_tokens=4096,
          with_down=False,
          with_scatter=False,
          row_group=False,
          live_group_walk=False,
      ),
      dict(
          testcase_name="decode_16_fused_remote_walk",
          num_tokens=16,
          with_down=True,
          with_scatter=True,
          row_group=True,
          live_group_walk=True,
          remote_scatter=True,
          ep_size=8,
      ),
      dict(
          testcase_name="prefill_4096_fused_remote_sorted",
          num_tokens=4096,
          with_down=True,
          with_scatter=True,
          row_group=True,
          live_group_walk=False,
          remote_scatter=True,
          ep_size=64,
      ),
  )
  def test_estimate_matches_traced_allocations(
      self,
      num_tokens: int,
      with_down: bool,
      with_scatter: bool,
      row_group: bool,
      live_group_walk: bool,
      remote_scatter: bool = False,
      ep_size: int = 4,
  ):
    custom_plan = gmm_plan.RoutingGmmPlan(live_group_walk=live_group_walk)
    cfg = _make_config(
        num_tokens,
        custom_plan,
        quantized=True,
        row_group=row_group,
        with_down=with_down,
        with_scatter=with_scatter,
        remote_scatter=remote_scatter,
        ep_size=ep_size,
    )
    traced_meta, traced = _kernel_smem_pair(cfg)
    estimated_meta = gmm_plan.metadata_smem_estimate(cfg.spec, cfg.plan)
    estimated = gmm_plan.smem_estimate(cfg.spec, cfg.plan)
    self.assertEqual(sum(estimated_meta.values()), sum(traced_meta.values()))
    self.assertEqual(estimated_meta, traced_meta)
    self.assertEqual(sum(estimated.values()), sum(traced.values()))
    self.assertEqual(estimated, traced)
    if remote_scatter:
      self.assertEqual(
          estimated["sent_counts"], 4 * cfg.plan.num_sent_slots * ep_size
      )
    else:
      self.assertNotIn("sent_counts", estimated)

  def test_smem_indices_estimate(self):
    cfg = _make_config(16, quantized=True)
    est_hbm = gmm_plan.smem_estimate(cfg.spec, cfg.plan, smem_indices=False)
    est_smem = gmm_plan.smem_estimate(cfg.spec, cfg.plan, smem_indices=True)
    self.assertIn("gather_idx_buffers", est_hbm)
    self.assertIn("scatter_idx_buffers", est_hbm)
    self.assertIn("gather_idx", est_smem)
    self.assertIn("scatter_idx", est_smem)
    assert cfg.spec.gather is not None and cfg.spec.scatter is not None
    num_idx = cfg.spec.gather.num_indices
    # SMEM index tables are unpadded; dead rows are clamped in the kernel.
    self.assertEqual(est_smem["gather_idx"], 4 * num_idx)
    self.assertEqual(est_smem["scatter_idx"], 4 * num_idx)


class SmemIndicesTest(parameterized.TestCase):
  """Checks the smem_indices heuristic."""

  @parameterized.named_parameters(
      # Default uses SMEM whenever worst-case SMEM estimate fits budget
      # (596,377 B on 1 MiB TPU v7x SMEM).
      dict(testcase_name="decode_1", num_tokens=1, top_k=10, expected=True),
      dict(
          testcase_name="prefill_4k_top10",
          num_tokens=4096,
          top_k=10,
          expected=True,
      ),
      dict(
          testcase_name="at_threshold", num_tokens=62614, top_k=1, expected=True
      ),
      dict(
          testcase_name="above_threshold",
          num_tokens=62615,
          top_k=1,
          expected=False,
      ),
  )
  def test_smem_indices_default(
      self, num_tokens: int, top_k: int, expected: bool
  ):
    self.assertEqual(_resolve(num_tokens, top_k=top_k).smem_indices, expected)

  def test_smem_indices_independent_of_row_group_under_live_group_walk(self):
    # row_group lives only in the metadata helper kernel, so live_group_walk
    # does not take SMEM away from the main kernel's gather/scatter indices.
    self.assertTrue(
        _resolve(
            50000, gmm_plan.RoutingGmmPlan(live_group_walk=False), top_k=1
        ).smem_indices
    )
    self.assertTrue(
        _resolve(
            50000, gmm_plan.RoutingGmmPlan(live_group_walk=True), top_k=1
        ).smem_indices
    )

  def test_smem_indices_default_with_gather_only(self):
    self.assertTrue(_resolve(8, with_scatter=False).smem_indices)
    self.assertTrue(_resolve(65000, top_k=1, with_scatter=False).smem_indices)

  def test_smem_indices_default_is_off_in_direct_mode(self):
    self.assertFalse(_resolve(8, routed=False).smem_indices)

  def test_smem_indices_default_is_off_when_empty(self):
    self.assertFalse(_resolve(0, top_k=10).smem_indices)

  @parameterized.parameters(True, False)
  def test_explicit_smem_indices_is_kept(self, smem_indices: bool):
    custom_plan = gmm_plan.RoutingGmmPlan(smem_indices=smem_indices)
    self.assertEqual(
        _resolve(6500, custom_plan, top_k=10).smem_indices, smem_indices
    )

  def _block_scaled_spec_and_fmt(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    base = _make_spec(8, with_down=True)
    w = dataclasses.replace(
        base.w,
        quant=spec.BlockScaledQuantSpec(
            scale_rows=block_scaled.scale_rows(base.w.in_size)
        ),
    )
    assert base.w2 is not None
    w2 = dataclasses.replace(
        base.w2,
        quant=spec.BlockScaledQuantSpec(
            scale_rows=block_scaled.scale_rows(base.w2.in_size)
        ),
    )
    bs_spec = dataclasses.replace(base, w=w, w2=w2)
    resolved_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=bs_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    return bs_spec, resolved_fmt

  @parameterized.named_parameters(
      dict(testcase_name="default_matmul_dtype", custom_plan=None),
      dict(
          testcase_name="explicit_matmul_dtype",
          custom_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float8_e4m3fn),
      ),
  )
  def test_block_scaled_plan_rejects_unsupported_chip(
      self, custom_plan: gmm_plan.RoutingGmmPlan | None
  ):
    bs_spec, resolved_fmt = self._block_scaled_spec_and_fmt()
    with self.assertRaisesRegex(NotImplementedError, "requires TPU_8T"):
      gmm_plan.ResolvedGmmPlan.create(
          custom_plan,
          spec=bs_spec,
          out_format=resolved_fmt,
          tpu_info=_tpu_info(),
      )

  def test_block_scaled_tpu_8t_plan_and_smem(self):
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    bs_spec, resolved_fmt = self._block_scaled_spec_and_fmt()
    resolved = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bs_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    self.assertEqual(resolved.tile_m, 16)
    self.assertEqual(resolved.bucket_rows, [16])
    self.assertIsNone(resolved.x_quant_block_size)
    self.assertTrue(resolved.fuse_up_and_down)
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=bs_spec,
        out_format=resolved_fmt,
        plan=resolved,
        tpu_info=tpu_8t,
    )
    self.assertEqual(
        gmm_plan.smem_estimate(cfg.spec, cfg.plan), _kernel_smem(cfg)
    )

  def test_block_scaled_mixed_w2_quant_disables_fusion(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    base = _make_spec(8, with_down=True)
    mixed_spec = dataclasses.replace(
        base,
        w=dataclasses.replace(
            base.w,
            quant=spec.BlockScaledQuantSpec(
                scale_rows=block_scaled.scale_rows(base.w.in_size)
            ),
        ),
    )
    resolved_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=mixed_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        None, spec=mixed_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    self.assertFalse(resolved.fuse_up_and_down)


class VmemEstimateTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="single", with_down=False),
      dict(testcase_name="up_down", with_down=True),
  )
  def test_vmem_estimate_bias(self, with_down: bool):
    num_w_buffers = 3

    def estimate(has_bias: bool) -> int:
      gmm_spec = _make_spec(8, with_down=with_down, has_bias=has_bias)
      return gmm_plan._vmem_estimate(
          x=gmm_spec.x,
          w=gmm_spec.w,
          w2=gmm_spec.w2,
          is_fused_act=gmm_spec.is_fused_act,
          matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=gmm_spec.x.dtype,
          tile_m=128,
          tile_k=gmm_spec.size_k,
          tile_k2=gmm_spec.size_k2,
          tile_n=gmm_spec.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    bytes_per_f32 = 4
    gmm_spec = _make_spec(8, with_down=with_down)
    bias_cols = gmm_spec.w.out_size
    if gmm_spec.w2 is not None:
      bias_cols += gmm_spec.w2.out_size
    self.assertEqual(
        estimate(True) - estimate(False),
        num_w_buffers * bias_cols * bytes_per_f32,
    )

  @parameterized.named_parameters(
      dict(testcase_name="single", with_down=False),
      dict(testcase_name="up_down", with_down=True),
  )
  def test_vmem_estimate_scale(self, with_down: bool):
    num_w_buffers = 3

    def estimate(num_w_q_blocks: int) -> int:
      gmm_spec = _make_spec(
          8, with_down=with_down, num_w_q_blocks=num_w_q_blocks
      )
      return gmm_plan._vmem_estimate(
          x=gmm_spec.x,
          w=gmm_spec.w,
          w2=gmm_spec.w2,
          is_fused_act=gmm_spec.is_fused_act,
          matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=gmm_spec.x.dtype,
          tile_m=128,
          tile_k=gmm_spec.size_k,
          tile_k2=gmm_spec.size_k2,
          tile_n=gmm_spec.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    # Only the scale term depends on the number of weight quant blocks, so one
    # more block adds one f32 scale row per weight buffer.
    bytes_per_f32 = 4
    gmm_spec = _make_spec(8, with_down=with_down)
    scale_cols = gmm_spec.w.out_size
    if gmm_spec.w2 is not None:
      scale_cols += gmm_spec.w2.out_size
    self.assertEqual(
        estimate(2) - estimate(1),
        num_w_buffers * scale_cols * bytes_per_f32,
    )

  def test_vmem_estimate_dequantized_w(self):
    num_w_buffers = 3

    def estimate(num_w_q_blocks: int) -> int:
      gmm_spec = _make_spec(8, num_w_q_blocks=num_w_q_blocks)
      return gmm_plan._vmem_estimate(
          x=gmm_spec.x,
          w=gmm_spec.w,
          matmul_dtype=gmm_spec.x.dtype,
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=gmm_spec.x.dtype,
          tile_m=128,
          tile_k=gmm_spec.size_k,
          tile_n=gmm_spec.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    # 128-wide blocks are below the MXU width, so the estimate adds a bf16
    # copy of the dequantized w tile on top of the extra scale rows.
    gmm_spec = _make_spec(8)
    size_k, size_n = gmm_spec.size_k, gmm_spec.size_out_n
    bytes_per_f32, bytes_per_bf16 = 4, 2
    self.assertEqual(
        estimate(20) - estimate(1),
        num_w_buffers * 19 * size_n * bytes_per_f32
        + size_k * size_n * bytes_per_bf16,
    )

  def test_vmem_estimate_prequantized_x_skips_w_dequant(self):
    num_w_buffers = 3

    def estimate(num_w_q_blocks: int) -> int:
      gmm_spec = _make_spec(
          8, num_w_q_blocks=num_w_q_blocks, prequantized_x=True
      )
      return gmm_plan._vmem_estimate(
          x=gmm_spec.x,
          w=gmm_spec.w,
          matmul_dtype=gmm_spec.x.dtype,
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=jnp.dtype(jnp.bfloat16),
          tile_m=128,
          tile_k=gmm_spec.size_k,
          tile_n=gmm_spec.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    # 128-wide w blocks are below MXU width, but pre-quantized x runs a
    # quantized matmul and scales afterward instead of dequantizing w.
    gmm_spec = _make_spec(8, prequantized_x=True)
    size_n = gmm_spec.size_out_n
    bytes_per_f32 = 4
    self.assertEqual(
        estimate(20) - estimate(1),
        num_w_buffers * 19 * size_n * bytes_per_f32,
    )

  @parameterized.named_parameters(
      dict(testcase_name="single", with_down=False),
      dict(testcase_name="up_down", with_down=True),
  )
  def test_vmem_estimate_block_scaled_scale(self, with_down: bool):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    num_w_buffers = 3
    tile_m = 64

    def estimate(use_block_scaled: bool) -> int:
      base = _make_spec(8, with_down=with_down)
      quant = (
          spec.BlockScaledQuantSpec(scale_rows=64) if use_block_scaled else None
      )
      w = dataclasses.replace(base.w, quant=quant)
      w2 = None
      if base.w2 is not None:
        w2 = dataclasses.replace(base.w2, quant=quant)
      return gmm_plan._vmem_estimate(
          x=base.x,
          w=w,
          w2=w2,
          is_fused_act=base.is_fused_act,
          matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=base.x.dtype,
          tile_m=tile_m,
          tile_k=base.size_k,
          tile_k2=base.size_k2,
          tile_n=base.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    # Each weight adds its kernel scales per buffer plus one tile of in-kernel
    # activation scales.
    base = _make_spec(8, with_down=with_down)
    weights = [(base.w, base.size_k)]
    if base.w2 is not None:
      weights.append((base.w2, base.w2.in_size))
    expected = sum(
        num_w_buffers * block_scaled.kernel_scale_rows(k) * w.out_size
        + block_scaled.activation_scale_vmem_bytes(tile_m, k)
        for w, k in weights
    )
    self.assertEqual(estimate(True) - estimate(False), expected)


class E4m3SubchannelPlanTest(parameterized.TestCase):
  """Checks the planner for e4m3 block scales (nvfp4) with a global scale."""

  @parameterized.named_parameters(
      # 64 blocks: slices of 64, 32, 16 or 8 blocks are whole packed words.
      dict(
          testcase_name="whole_scale_words",
          size_k2=1024,
          block_size=16,
          expected=[1024, 512, 256, 128],
      ),
      # 48 blocks: slices of 48, 24, 16 or 8 blocks.
      dict(
          testcase_name="whole_scale_words_768",
          size_k2=768,
          block_size=16,
          expected=[768, 384, 256, 128],
      ),
      # 8 blocks: slices of 256 or 128 rows hold 2 or 1 blocks, not a whole
      # packed word of 4.
      dict(
          testcase_name="fewer_than_four_blocks_per_slice",
          size_k2=1024,
          block_size=128,
          expected=[1024, 512],
      ),
  )
  def test_tile_k2_candidates(
      self, size_k2: int, block_size: int, expected: list[int]
  ):
    # The w2 matmul goes over k2. The kernel can split k2 into slices of tile_k2
    # rows and load one slice at a time. The existing rules for a slice:
    # - it divides k2 evenly and it is a multiple of 128.
    # New rule: each slice also loads its own block scales, which are packed 4
    # blocks per 32-bit word ([num_blocks // 4, 4, out]). A slice must hold a
    # multiple of 4 blocks, unless it is the whole k2 dim.
    w2 = _make_spec(
        8,
        with_down=True,
        size_k2=size_k2,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=block_size,
        e4m3_scale=True,
    ).w2
    assert w2 is not None
    self.assertEqual(
        gmm_plan._tile_k2_candidates(size_k2, w2, _tpu_info()), expected
    )

  def test_vmem_estimate_charges_e4m3_scales_and_global_scale(self):
    num_w_buffers = 3

    def make_spec(e4m3_scale: bool) -> gmm_spec_lib.RoutingGmmSpec:
      return _make_spec(
          8,
          with_down=True,
          w_dtype=jnp.dtype(jnp.float4_e2m1fn),
          w_q_block_size=16,
          e4m3_scale=e4m3_scale,
      )

    def estimate(e4m3_scale: bool) -> int:
      gmm_spec = make_spec(e4m3_scale)
      return gmm_plan._vmem_estimate(
          x=gmm_spec.x,
          w=gmm_spec.w,
          w2=gmm_spec.w2,
          is_fused_act=gmm_spec.is_fused_act,
          matmul_dtype=gmm_spec.x.dtype,
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=gmm_spec.x.dtype,
          tile_m=128,
          tile_k=gmm_spec.size_k,
          tile_k2=gmm_spec.size_k2,
          tile_n=gmm_spec.size_out_n,
          num_xo_buffers=2,
          num_w_buffers=num_w_buffers,
          tpu_info=_tpu_info(),
      )

    # Per weight buffer, each block scale drops from 4 bytes (f32) to 1 byte
    # (e4m3), and each output column adds a 4-byte global scale.
    gmm_spec = make_spec(e4m3_scale=True)
    expected = 0
    for w in (gmm_spec.w, gmm_spec.w2):
      assert w is not None
      num_blocks = w.in_size // 16
      expected += num_w_buffers * w.out_size * (num_blocks * (1 - 4) + 4)
    self.assertEqual(estimate(True) - estimate(False), expected)


class BufferingAndLookaheadTest(parameterized.TestCase):
  """Checks weight buffering and lookahead heuristics."""

  def test_large_fused_tile_caps_default_weight_buffers_at_four(self):
    self.assertEqual(_resolve(32, with_down=True).num_w_buffers, 8)
    self.assertEqual(_resolve(2048, with_down=True).num_w_buffers, 4)
    self.assertEqual(_resolve(2048, with_down=False).num_w_buffers, 8)
    override = gmm_plan.RoutingGmmPlan(max_num_w_buffers=6)
    self.assertEqual(_resolve(2048, override, with_down=True).num_w_buffers, 6)

  def test_large_expert_weights_cap_buffers_and_keep_lookahead(self):
    # 2,560 x 5,120 fp8 weights are 12.5 MiB per expert (>= 12 MiB): 3 buffers
    # fit in VMEM, and fewer than 4 buffers keep lookahead enabled above tile_m.
    decode = _resolve(8, size_n=5120)
    prefill = _resolve(4096, size_n=5120)
    self.assertEqual(decode.num_w_buffers, 3)
    self.assertFalse(decode.weight_lookahead)
    self.assertEqual(prefill.num_w_buffers, 3)
    self.assertTrue(prefill.weight_lookahead)

  @parameterized.named_parameters(
      dict(testcase_name="decode", num_tokens=8, routed=True, expected=False),
      dict(
          testcase_name="prefill_4k_routed",
          num_tokens=4096,
          routed=True,
          expected=False,
      ),
      dict(
          testcase_name="prefill_64k_routed",
          num_tokens=65536,
          routed=True,
          expected=True,
      ),
      dict(
          testcase_name="direct_at_tile_m",
          num_tokens=64,
          routed=False,
          expected=False,
      ),
      dict(
          testcase_name="direct_above_tile_m",
          num_tokens=512,
          routed=False,
          expected=True,
      ),
  )
  def test_weight_lookahead_default(
      self, num_tokens: int, routed: bool, expected: bool
  ):
    self.assertEqual(
        _resolve(num_tokens, routed=routed).weight_lookahead, expected
    )

  @parameterized.parameters((8, True), (65536, False))
  def test_explicit_weight_lookahead_is_kept(
      self, num_tokens: int, weight_lookahead: bool
  ):
    custom_plan = gmm_plan.RoutingGmmPlan(weight_lookahead=weight_lookahead)
    self.assertEqual(
        _resolve(num_tokens, custom_plan).weight_lookahead, weight_lookahead
    )

  def test_remote_scatter_prefill_grows_xo_buffers_without_shrinking_tiling(
      self,
  ):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    baseline = _resolve(
        8192,
        gmm_plan.RoutingGmmPlan(num_xo_buffers=3),
        with_down=True,
        ep_size=16,
        top_k=8,
        num_experts=512,
        size_k=4096,
        size_k2=1024,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    grown = _resolve(
        8192,
        with_down=True,
        ep_size=16,
        top_k=8,
        num_experts=512,
        size_k=4096,
        size_k2=1024,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertGreater(grown.num_xo_buffers, 3)
    self.assertLessEqual(grown.num_xo_buffers, 8)
    self.assertEqual(grown.tile_m, baseline.tile_m)
    self.assertEqual(grown.tile_k2, baseline.tile_k2)
    self.assertEqual(grown.num_w_buffers, baseline.num_w_buffers)

    # Tight VMEM budget stops growth before forcing k2 slicing or smaller tiles.
    tight = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=20 * 1024 * 1024, vmem_usage_fraction=1.0
    )
    tight_base = _resolve(
        8192,
        dataclasses.replace(tight, num_xo_buffers=3),
        with_down=True,
        ep_size=4,
        top_k=8,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    tight_grown = _resolve(
        8192,
        tight,
        with_down=True,
        ep_size=4,
        top_k=8,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(tight_grown.tile_m, tight_base.tile_m)
    self.assertEqual(tight_grown.tile_k2, tight_base.tile_k2)
    self.assertEqual(tight_grown.num_w_buffers, tight_base.num_w_buffers)
    self.assertGreater(tight_grown.num_xo_buffers, 3)
    self.assertLess(tight_grown.num_xo_buffers, 16)

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_8i_decode",
          num_tokens=16,
          ep_size=4,
          top_k=10,
          chip_version=pltpu.ChipVersion.TPU_8I,
          remote_scatter=True,
      ),
      dict(
          testcase_name="tpu_8i_small_prefill",
          num_tokens=768,
          ep_size=4,
          top_k=8,
          chip_version=pltpu.ChipVersion.TPU_8I,
          remote_scatter=True,
      ),
      dict(
          testcase_name="tpu_8i_local_scatter",
          num_tokens=8192,
          ep_size=4,
          top_k=10,
          chip_version=pltpu.ChipVersion.TPU_8I,
          remote_scatter=False,
      ),
      dict(
          testcase_name="tpu_7x_default",
          num_tokens=8192,
          ep_size=8,
          top_k=10,
          chip_version=pltpu.ChipVersion.TPU_7X,
          remote_scatter=True,
      ),
  )
  def test_cases_keeping_default_xo_buffers(
      self,
      num_tokens: int,
      ep_size: int,
      top_k: int,
      chip_version: pltpu.ChipVersion,
      remote_scatter: bool,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip_version)
    resolved = _resolve(
        num_tokens,
        with_down=True,
        ep_size=ep_size,
        top_k=top_k,
        size_k=4096,
        size_k2=1024,
        tpu_info=tpu_info,
        remote_scatter=remote_scatter,
    )
    self.assertEqual(resolved.num_xo_buffers, 3)

  def test_tpu8_remote_scatter_grows_xo_to_default_cap(self):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    resolved_8i = _resolve(
        8192,
        with_down=True,
        ep_size=8,
        top_k=10,
        size_k=4096,
        size_k2=1024,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(resolved_8i.num_xo_buffers, 16)

  def test_max_num_xo_buffers_caps_growth_on_v8_only(self):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    capped = _resolve(
        8192,
        gmm_plan.RoutingGmmPlan(max_num_xo_buffers=6),
        with_down=True,
        ep_size=8,
        top_k=10,
        size_k=4096,
        size_k2=1024,
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(capped.num_xo_buffers, 6)

    pre_v8_with_max = _resolve(
        8192,
        gmm_plan.RoutingGmmPlan(max_num_xo_buffers=5),
        with_down=False,
        quantized=False,
        ep_size=8,
        top_k=10,
        size_k=256,
        size_n=256,
        tpu_info=_tpu_info(),
        remote_scatter=True,
    )
    self.assertEqual(pre_v8_with_max.num_xo_buffers, 3)

    pre_v8_explicit = _resolve(
        8192,
        gmm_plan.RoutingGmmPlan(num_xo_buffers=5),
        with_down=False,
        quantized=False,
        ep_size=8,
        top_k=10,
        size_k=256,
        size_n=256,
        tpu_info=_tpu_info(),
        remote_scatter=True,
    )
    self.assertEqual(pre_v8_explicit.num_xo_buffers, 5)

  @parameterized.parameters(0, -1)
  def test_invalid_max_num_xo_buffers_raises(self, max_num_xo_buffers: int):
    with self.assertRaisesRegex(ValueError, "max_num_xo_buffers"):
      gmm_plan.RoutingGmmPlan(max_num_xo_buffers=max_num_xo_buffers)

  def test_qwen38_max_remote_scatter_grows_xo_buffers(self):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    fp8 = jnp.dtype(jnp.float8_e4m3fn)
    max_bf16_base = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(num_xo_buffers=3),
        with_down=True,
        ep_size=32,
        top_k=10,
        num_experts=512,
        size_k=8192,
        size_k2=2048,
        w_dtype=fp8,
        out_format=out_format_lib.ActivationFormat(dtype=jnp.bfloat16),
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    max_bf16 = _resolve(
        16384,
        with_down=True,
        ep_size=32,
        top_k=10,
        num_experts=512,
        size_k=8192,
        size_k2=2048,
        w_dtype=fp8,
        out_format=out_format_lib.ActivationFormat(dtype=jnp.bfloat16),
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(max_bf16.num_xo_buffers, 7)
    self.assertEqual(max_bf16.tile_m, max_bf16_base.tile_m)
    self.assertEqual(max_bf16.tile_k2, max_bf16_base.tile_k2)
    self.assertEqual(max_bf16.num_w_buffers, max_bf16_base.num_w_buffers)

    max_fp8 = _resolve(
        16384,
        with_down=True,
        ep_size=32,
        top_k=10,
        num_experts=512,
        size_k=8192,
        size_k2=2048,
        w_dtype=fp8,
        out_format=out_format_lib.ActivationFormat(
            dtype=fp8, quant=out_format_lib.auto_quant
        ),
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(max_fp8.num_xo_buffers, 9)

    flash_bf16 = _resolve(
        16384,
        with_down=True,
        ep_size=32,
        top_k=10,
        num_experts=512,
        size_k=2560,
        size_k2=768,
        w_dtype=fp8,
        out_format=out_format_lib.ActivationFormat(dtype=jnp.bfloat16),
        tpu_info=tpu_8i,
        remote_scatter=True,
    )
    self.assertEqual(flash_bf16.num_xo_buffers, 10)

  @parameterized.parameters(3, 5)
  def test_explicit_num_xo_buffers_is_kept(self, num_xo_buffers: int):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    custom_plan = gmm_plan.RoutingGmmPlan(num_xo_buffers=num_xo_buffers)
    resolved = _resolve(
        8192, custom_plan, with_down=True, tpu_info=tpu_8i, remote_scatter=True
    )
    self.assertEqual(resolved.num_xo_buffers, num_xo_buffers)

  def test_xo_buffers_respect_smem_budget(self):
    # Large tile tables leave room for streamed indices only up to a modest
    # num_xo_buffers without exceeding smem_budget.
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    gmm_spec = _make_spec(
        1_150_000,
        top_k=10,
        ep_size=4,
        size_k=256,
        size_n=256,
        quantized=False,
        remote_scatter=True,
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None, default_dtype=gmm_spec.x.dtype
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        gmm_plan.RoutingGmmPlan(
            tile_m=256, live_group_walk=False, smem_indices=False
        ),
        spec=gmm_spec,
        out_format=out_fmt,
        tpu_info=tpu_8i,
    )
    self.assertGreater(resolved.num_xo_buffers, 3)
    self.assertLess(resolved.num_xo_buffers, 16)
    self.assertLessEqual(
        sum(gmm_plan.smem_estimate(gmm_spec, resolved).values()),
        tpu_8i.smem_budget_bytes,
    )
    over_smem = dataclasses.replace(
        resolved, num_xo_buffers=resolved.num_xo_buffers + 1
    )
    self.assertGreater(
        sum(gmm_plan.smem_estimate(gmm_spec, over_smem).values()),
        tpu_8i.smem_budget_bytes,
    )


class PrefetchedXTest(parameterized.TestCase):
  """Checks the prefetched_x heuristic and validation."""

  @parameterized.named_parameters(
      dict(testcase_name="decode_1", num_tokens=1, routed=True, expected=True),
      dict(testcase_name="decode_8", num_tokens=8, routed=True, expected=True),
      dict(
          testcase_name="decode_8_prequantized",
          num_tokens=8,
          routed=True,
          prequantized_x=True,
          expected=True,
      ),
      dict(
          testcase_name="at_threshold",
          num_tokens=16,
          routed=True,
          expected=True,
      ),
      dict(
          testcase_name="above_threshold",
          num_tokens=17,
          routed=True,
          expected=False,
      ),
      dict(
          testcase_name="direct_mode",
          num_tokens=8,
          routed=False,
          expected=False,
      ),
  )
  def test_prefetched_x_default(
      self,
      num_tokens: int,
      routed: bool,
      expected: bool,
      prequantized_x: bool = False,
  ) -> None:
    self.assertEqual(
        _resolve(
            num_tokens, routed=routed, prequantized_x=prequantized_x
        ).prefetched_x,
        expected,
    )

  def test_prefetched_x_disabled_when_smem_indices_disabled(self) -> None:
    custom_plan = gmm_plan.RoutingGmmPlan(smem_indices=False)
    self.assertFalse(_resolve(8, custom_plan).prefetched_x)

  @parameterized.parameters((32, True), (8, False))
  def test_explicit_prefetched_x_is_kept(
      self, num_tokens: int, prefetched_x: bool
  ) -> None:
    custom_plan = gmm_plan.RoutingGmmPlan(prefetched_x=prefetched_x)
    self.assertEqual(
        _resolve(num_tokens, custom_plan).prefetched_x, prefetched_x
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="unrouted",
          custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=True),
          num_tokens=8,
          routed=False,
      ),
      dict(
          testcase_name="without_smem_indices",
          custom_plan=gmm_plan.RoutingGmmPlan(
              prefetched_x=True, smem_indices=False
          ),
          num_tokens=8,
      ),
      dict(
          testcase_name="tiled_k",
          custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=True, tile_k=1024),
          num_tokens=8,
      ),
      dict(
          testcase_name="empty_tokens",
          custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=True),
          num_tokens=0,
          size_out_m_override=8,
      ),
  )
  def test_invalid_prefetched_x_raises(
      self,
      custom_plan: gmm_plan.RoutingGmmPlan,
      num_tokens: int,
      routed: bool = True,
      size_out_m_override: int | None = None,
  ) -> None:
    with self.assertRaisesRegex(ValueError, r"prefetched_x=True requires"):
      _resolve(
          num_tokens,
          custom_plan,
          routed=routed,
          size_out_m_override=size_out_m_override,
      )


_SUBCHANNEL_512 = spec.SubchannelQuantSpec(
    block_size=512, is_replicated_scale=False
)
_SUBCHANNEL_64 = spec.SubchannelQuantSpec(
    block_size=64, is_replicated_scale=False
)
_BLOCK_SCALED = spec.BlockScaledQuantSpec(scale_rows=32)


class PreferredMatmulXDtypeTest(parameterized.TestCase):
  """Checks preferred MXU and pre-quantization activation dtype helpers."""

  def _make_w(
      self,
      dtype: jax.typing.DTypeLike,
      quant: spec.WeightQuantSpec | None,
  ) -> spec.WeightSpec:
    return spec.WeightSpec(
        group_size=8,
        in_size=1024,
        out_size=512,
        dtype=jnp.dtype(dtype),
        quant=quant,
        has_bias=False,
        fused_gate_up=True,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_e4m3fn",
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="fp8_e5m2",
          w_dtype=jnp.float8_e5m2,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="fp4",
          w_dtype=jnp.float4_e2m1fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="int8_falls_back_to_x_dtype",
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="int8_falls_back_to_fp32_x_dtype",
          x_dtype=jnp.float32,
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float32,
      ),
      dict(
          testcase_name="uint8_falls_back_to_x_dtype",
          w_dtype=jnp.uint8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="int4_on_8i",
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="uint4_on_8i",
          w_dtype=jnp.uint4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="v2_fp8_falls_back_to_x_dtype",
          chip=pltpu.ChipVersion.TPU_V2,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="v3_int4_falls_back_to_x_dtype",
          chip=pltpu.ChipVersion.TPU_V3,
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="v4i_int8_falls_back_to_x_dtype",
          chip=pltpu.ChipVersion.TPU_V4I,
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="v4_int4_falls_back_to_x_dtype",
          chip=pltpu.ChipVersion.TPU_V4,
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="tpu_7_int4",
          chip=pltpu.ChipVersion.TPU_7,
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="v6e_int8",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_uint8",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.uint8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_int4",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_uint4",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.uint4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_fp8_fnuz",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float8_e4m3b11fnuz,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3b11fnuz,
      ),
      dict(
          testcase_name="v6e_fp8_e5m2",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float8_e5m2,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3b11fnuz,
      ),
      dict(
          testcase_name="v6e_fp8_e4m3fn_falls_back_to_x_dtype",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="tpu_8i_fp8_fnuz_falls_back_to_x_dtype",
          w_dtype=jnp.float8_e4m3b11fnuz,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="unsupported_fp8_e4m3fnuz_falls_back_to_x_dtype",
          w_dtype=jnp.float8_e4m3fnuz,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="unsupported_fp8_e5m2fnuz_falls_back_to_x_dtype",
          w_dtype=jnp.float8_e5m2fnuz,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="wider_int16_falls_back_to_x_dtype",
          w_dtype=jnp.int16,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="unquantized",
          w_dtype=jnp.bfloat16,
          w_quant=None,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="unquantized_fp32",
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
          w_quant=None,
          expected=jnp.float32,
      ),
      dict(
          testcase_name="unquantized_fp16",
          w_dtype=jnp.float16,
          w_quant=None,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="prequantized_x_keeps_x_dtype",
          x_dtype=jnp.float8_e4m3fn,
          x_quant=_SUBCHANNEL_512,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="block_scaled_uses_w_dtype",
          w_dtype=jnp.float8_e5m2,
          w_quant=_BLOCK_SCALED,
          expected=jnp.float8_e5m2,
      ),
      dict(
          testcase_name="small_block_keeps_x_dtype",
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_64,
          expected=jnp.bfloat16,
      ),
      dict(
          testcase_name="explicit_matmul_dtype_overrides_small_block",
          matmul_dtype=jnp.float8_e4m3fn,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_64,
          expected=jnp.float8_e4m3fn,
      ),
  )
  def test_preferred_matmul_x_dtype(
      self,
      *,
      x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      x_quant: spec.QuantSpec | None = None,
      w_dtype: jax.typing.DTypeLike,
      w_quant: spec.WeightQuantSpec | None,
      chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_8I,
      matmul_dtype: jax.typing.DTypeLike | None = None,
      expected: jax.typing.DTypeLike,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    plan = (
        None
        if matmul_dtype is None
        else gmm_plan.RoutingGmmPlan(matmul_dtype=matmul_dtype)
    )
    actual = gmm_plan.preferred_matmul_x_dtype(
        plan,
        x_dtype=x_dtype,
        x_quant=x_quant,
        w=self._make_w(w_dtype, w_quant),
        tpu_info=tpu_info,
    )
    self.assertEqual(actual, jnp.dtype(expected))

  @parameterized.product(
      chip=[
          pltpu.ChipVersion.TPU_V2,
          pltpu.ChipVersion.TPU_V3,
          pltpu.ChipVersion.TPU_V4I,
          pltpu.ChipVersion.TPU_V4,
          pltpu.ChipVersion.TPU_V5E,
          pltpu.ChipVersion.TPU_V5P,
          pltpu.ChipVersion.TPU_V6E,
      ],
      matmul_dtype=[None, jnp.bfloat16],
  )
  def test_preferred_matmul_x_dtype_unsupported_weight_raises(
      self,
      *,
      chip: pltpu.ChipVersion,
      matmul_dtype: jax.typing.DTypeLike | None,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    plan = (
        None
        if matmul_dtype is None
        else gmm_plan.RoutingGmmPlan(matmul_dtype=matmul_dtype)
    )
    with self.assertRaisesRegex(
        NotImplementedError, "weights are not supported"
    ):
      gmm_plan.preferred_matmul_x_dtype(
          plan,
          x_dtype=jnp.bfloat16,
          w=self._make_w(jnp.float4_e2m1fn, _SUBCHANNEL_512),
          tpu_info=tpu_info,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_e4m3fn",
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="fp8_e5m2",
          w_dtype=jnp.float8_e5m2,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="fp4",
          w_dtype=jnp.float4_e2m1fn,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="int4_kind_mismatch_on_8i",
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="uint4_kind_mismatch_on_8i",
          w_dtype=jnp.uint4,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="int8_unsupported_on_8i",
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="v6e_int8",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_int4",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.int4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_uint4",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.uint4,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.int8,
      ),
      dict(
          testcase_name="v6e_fp8_fnuz",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float8_e4m3b11fnuz,
          w_quant=_SUBCHANNEL_512,
          expected=jnp.float8_e4m3b11fnuz,
      ),
      dict(
          testcase_name="v6e_fp8_e4m3fn",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="v6e_fp4",
          chip=pltpu.ChipVersion.TPU_V6E,
          w_dtype=jnp.float4_e2m1fn,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="missing_w",
          w_dtype=None,
          w_quant=None,
          expected=None,
      ),
      dict(
          testcase_name="unquantized",
          w_dtype=jnp.bfloat16,
          w_quant=None,
          expected=None,
      ),
      dict(
          testcase_name="block_scaled",
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_BLOCK_SCALED,
          expected=None,
      ),
      dict(
          testcase_name="small_block",
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_64,
          expected=None,
      ),
      dict(
          testcase_name="small_block_explicit_fp8_override",
          matmul_dtype=jnp.float8_e4m3fn,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_64,
          expected=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="matmul_dtype_bf16_override",
          matmul_dtype=jnp.bfloat16,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="matmul_dtype_kind_mismatch",
          matmul_dtype=jnp.float8_e4m3fn,
          w_dtype=jnp.int8,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
      dict(
          testcase_name="x_quant_block_size_override",
          x_quant_block_size=512,
          w_dtype=jnp.float8_e4m3fn,
          w_quant=_SUBCHANNEL_512,
          expected=None,
      ),
  )
  def test_preferred_prequant_x_dtype(
      self,
      *,
      x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      w_dtype: jax.typing.DTypeLike | None,
      w_quant: spec.WeightQuantSpec | None,
      chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_8I,
      matmul_dtype: jax.typing.DTypeLike | None = None,
      x_quant_block_size: int | None = None,
      expected: jax.typing.DTypeLike | None,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    if matmul_dtype is None and x_quant_block_size is None:
      plan = None
    else:
      plan = gmm_plan.RoutingGmmPlan(
          matmul_dtype=matmul_dtype,
          x_quant_block_size=x_quant_block_size,
      )
    w = None if w_dtype is None else self._make_w(w_dtype, w_quant)
    actual = gmm_plan.preferred_prequant_x_dtype(
        plan, x_dtype=x_dtype, w=w, tpu_info=tpu_info
    )
    expected_dtype = None if expected is None else jnp.dtype(expected)
    self.assertEqual(actual, expected_dtype)


class GmmPlanDefaultsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="without_tpu_info", pass_tpu_info=False),
      dict(testcase_name="with_tpu_info", pass_tpu_info=True),
  )
  def test_create_populates_expected_defaults(self, pass_tpu_info: bool):
    tpu_info = _tpu_info() if pass_tpu_info else None
    defaults = gmm_plan.GmmPlanDefaults.create(tpu_info)
    self.assertEqual(
        defaults,
        gmm_plan.GmmPlanDefaults(
            num_stash_buffers=2,
            acc_dtype=jnp.bfloat16.dtype,
            x_quant_block_size=512,
            stash_dtype=jnp.bfloat16.dtype,
            vmem_usage_fraction=0.9,
            max_num_xo_buffers=16,
            max_tile_m=256,
            max_num_buckets=2,
            roofline_params=roofline.RooflineModelParams(),
            base_num_xo_buffers=3,
            base_num_w_buffers=2,
        ),
    )


class RooflineAndPlannerContractTest(parameterized.TestCase):

  def test_roofline_handles_zero_rows(self):
    gmm_spec = _make_spec(0, with_down=True)
    latency_s = roofline.estimate_kernel_latency_s(
        spec=gmm_spec,
        tile_m=16,
        bucket_base=16,
        tile_k2=gmm_spec.size_k2,
        tile_n=gmm_spec.size_out_n,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=_tpu_info(),
    )
    self.assertEqual(latency_s, roofline.RooflineModelParams().kernel_launch_s)

  def test_roofline_k2_slicing_reloads_weights_while_n_slicing_reuses_them(
      self,
  ):
    # On a weight-heavy multi-tile-per-group shape, slicing k2 (inner to gm_id)
    # reloads weights on every m-tile, whereas slicing n (outer to gm_id)
    # reuses each n-slice across a group's m-tiles and only re-reads x.
    fused_spec = _make_spec(
        512,
        routed=False,
        with_down=True,
        size_k=2048,
        size_k2=4096,
        num_experts=4,
        ep_size=1,
        top_k=2,
    )
    single_spec = _make_spec(
        512,
        routed=False,
        with_down=False,
        size_k=2048,
        size_n=4096,
        num_experts=4,
        ep_size=1,
        top_k=2,
    )
    common = dict(
        tile_m=64,
        bucket_base=64,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=_tpu_info(),
    )
    fused_untiled = roofline.estimate_kernel_latency_s(
        spec=fused_spec,
        tile_k2=4096,
        tile_n=2048,
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        **common,
    )
    fused_sliced = roofline.estimate_kernel_latency_s(
        spec=fused_spec,
        tile_k2=1024,
        tile_n=2048,
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        **common,
    )
    single_untiled = roofline.estimate_kernel_latency_s(
        spec=single_spec,
        tile_k2=None,
        tile_n=4096,
        w2_matmul_dtype=None,
        **common,
    )
    single_sliced = roofline.estimate_kernel_latency_s(
        spec=single_spec,
        tile_k2=None,
        tile_n=1024,
        w2_matmul_dtype=None,
        **common,
    )
    self.assertGreater(fused_sliced, fused_untiled)
    self.assertGreater(single_sliced, single_untiled)
    self.assertGreater(
        fused_sliced / fused_untiled, single_sliced / single_untiled
    )

  def test_roofline_multi_bucket_and_acc_dtype(self):
    gmm_spec = _make_spec(256, with_down=True, num_experts=64, top_k=4)
    common = dict(
        spec=gmm_spec,
        tile_m=256,
        tile_k2=256,
        tile_n=gmm_spec.size_out_n,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        out_dtype=jnp.dtype(jnp.float8_e4m3fn),
        tpu_info=_tpu_info(),
    )
    b64 = roofline.estimate_kernel_latency_s(
        bucket_base=64, acc_dtype=jnp.dtype(jnp.bfloat16), **common
    )
    b128 = roofline.estimate_kernel_latency_s(
        bucket_base=128, acc_dtype=jnp.dtype(jnp.bfloat16), **common
    )
    b128_f32 = roofline.estimate_kernel_latency_s(
        bucket_base=128, acc_dtype=jnp.dtype(jnp.float32), **common
    )
    self.assertLess(b64, b128)
    self.assertGreater(b128_f32, b128)

  def test_roofline_small_local_group_respects_bucket_base_floor(self):
    gmm_spec = _make_spec(
        32,
        with_down=False,
        quantized=False,
        size_k=4096,
        size_n=4096,
        num_experts=16,
        ep_size=16,
        top_k=4,
    )
    common = dict(
        spec=gmm_spec,
        tile_m=256,
        tile_k2=None,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.bfloat16),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=_tpu_info(),
    )
    b128 = roofline.estimate_kernel_latency_s(bucket_base=128, **common)
    b256 = roofline.estimate_kernel_latency_s(bucket_base=256, **common)
    self.assertLess(b128, b256)

  def test_fused_only_overrides_stay_fused_when_unfused_cheaper(self):
    # At full load with local scatter, default picks unfused; setting tile_k2
    # or w2_matmul_dtype with fuse_up_and_down=None keeps fusion enabled.
    kwargs = dict(
        with_down=True,
        size_k=7168,
        size_k2=3072,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_q_block_size=512,
        remote_scatter=False,
    )
    self.assertFalse(_resolve(16384, **kwargs).fuse_up_and_down)
    with_tk2 = _resolve(16384, gmm_plan.RoutingGmmPlan(tile_k2=512), **kwargs)
    self.assertTrue(with_tk2.fuse_up_and_down)
    self.assertEqual(with_tk2.tile_k2, 512)
    with_w2_dt = _resolve(
        16384,
        gmm_plan.RoutingGmmPlan(w2_matmul_dtype=jnp.bfloat16),
        **kwargs,
    )
    self.assertTrue(with_w2_dt.fuse_up_and_down)
    self.assertEqual(with_w2_dt.w2_matmul_dtype, jnp.dtype(jnp.bfloat16))

  def test_explicit_full_tile_k_and_tile_n_do_not_corrupt_unfused_scoring(self):
    # Setting tile_k=size_k and tile_n=size_out_n is a no-op for the outer
    # w1+w2 op and must not leak size_out_n into w1 or size_k into w2 scoring.
    kwargs = dict(
        with_down=True,
        size_k=7168,
        size_k2=3072,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_q_block_size=512,
        remote_scatter=False,
    )
    default_resolved = _resolve(16384, **kwargs)
    explicit_plan = gmm_plan.RoutingGmmPlan(tile_k=7168, tile_n=7168)
    explicit_resolved = _resolve(16384, explicit_plan, **kwargs)
    self.assertEqual(explicit_resolved.fuse_up_and_down, False)
    self.assertEqual(explicit_resolved, default_resolved)

    gmm_spec = _make_spec(16384, **kwargs)
    w1_plan, w2_plan = gmm_plan.unfused_plans(explicit_plan, gmm_spec)
    self.assertEqual(w1_plan.tile_k, 7168)
    self.assertIsNone(w1_plan.tile_n)
    self.assertIsNone(w2_plan.tile_k)
    self.assertEqual(w2_plan.tile_n, 7168)

    sub_tile_plan = gmm_plan.RoutingGmmPlan(fuse_up_and_down=False, tile_n=512)
    w1_sub, w2_sub = gmm_plan.unfused_plans(sub_tile_plan, gmm_spec)
    self.assertIsNone(w1_sub.tile_n)
    self.assertEqual(w2_sub.tile_n, 512)

  def test_quantized_output_tile_size_supports_n_tiling(self):
    tpu_info = _tpu_info()
    gmm_spec = _make_spec(1024, with_down=False, size_k=2048, size_n=4096)
    tiled_out = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.LaneStrided(
                block_col_size=out_format_lib.tile_size
            ),
        ),
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    tiled_plan = gmm_plan.ResolvedGmmPlan.create(
        gmm_plan.RoutingGmmPlan(
            tile_m=256,
            vmem_limit_bytes=16 * 1024 * 1024,
            vmem_usage_fraction=1.0,
        ),
        spec=gmm_spec,
        out_format=tiled_out,
        tpu_info=tpu_info,
    )
    tiled_cfg = gmm_config.RoutingGmmConfig.create(
        spec=gmm_spec,
        out_format=tiled_out,
        plan=tiled_plan,
        tpu_info=tpu_info,
    )
    self.assertLess(tiled_cfg.plan.tile_n, 4096)

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_8i_bf16_explicit_full_row",
          chip=pltpu.ChipVersion.TPU_8I,
          num_tokens=256,
          top_k=4,
          size_k=8192,
          size_n=4096,
          num_experts=16,
          ep_size=8,
          quantized=False,
          with_gather=True,
          explicit_block_col_size=True,
      ),
      dict(
          testcase_name="tpu_7x_fp8_sorted_w2_explicit_full_row",
          chip=pltpu.ChipVersion.TPU_7X,
          num_tokens=4096,
          top_k=1,
          size_k=4096,
          size_n=4096,
          num_experts=16,
          ep_size=16,
          quantized=True,
          with_gather=False,
          explicit_block_col_size=True,
      ),
      dict(
          testcase_name="tpu_v6e_bf16_top1_auto_quant",
          chip=pltpu.ChipVersion.TPU_V6E,
          num_tokens=200,
          top_k=1,
          size_k=4096,
          size_n=2048,
          num_experts=1,
          ep_size=1,
          quantized=False,
          with_gather=False,
          explicit_block_col_size=False,
      ),
  )
  def test_single_stage_quantized_output_stays_untiled_in_n_when_vmem_fits(
      self,
      *,
      chip: pltpu.ChipVersion,
      num_tokens: int,
      top_k: int,
      size_k: int,
      size_n: int,
      num_experts: int,
      ep_size: int,
      quantized: bool,
      with_gather: bool,
      explicit_block_col_size: bool,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    gmm_spec = _make_spec(
        num_tokens,
        with_down=False,
        quantized=quantized,
        with_gather=with_gather,
        with_scatter=True,
        remote_scatter=False,
        size_k=size_k,
        size_n=size_n,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        w_q_block_size=512,
    )
    quant = (
        out_format_lib.LaneStrided(block_col_size=size_n)
        if explicit_block_col_size
        else out_format_lib.auto_quant
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(dtype=jnp.float8_e4m3fn, quant=quant),
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        None, spec=gmm_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=gmm_spec, out_format=out_fmt, plan=resolved, tpu_info=tpu_info
    )
    self.assertEqual(cfg.plan.tile_n, size_n)

  def test_forced_unfused_with_w2_uses_roofline_tiling_at_prefill(self):
    resolved = _resolve(
        4096,
        gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
        with_down=True,
        size_k=4096,
        size_k2=1536,
        num_experts=128,
        ep_size=8,
        top_k=8,
    )
    self.assertFalse(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_n, 4096)
    self.assertEqual(resolved.tile_k2, 1536)
    self.assertGreater(resolved.tile_m, _tpu_info().num_sublanes)

  def test_unaligned_max_tile_m_stays_sublane_aligned(self):
    cfg = _make_config(
        1024, gmm_plan.RoutingGmmPlan(max_tile_m=20), with_down=True
    )
    self.assertEqual(cfg.plan.tile_m % _tpu_info().num_sublanes, 0)
    self.assertLessEqual(cfg.plan.tile_m, 20)

  def test_explicit_bucket_base_above_tile_m_rejected_by_config(self):
    resolved = _resolve(
        1024, gmm_plan.RoutingGmmPlan(tile_m=64, bucket_base=128)
    )
    self.assertEqual(resolved.bucket_base, 128)
    with self.assertRaisesRegex(ValueError, "bucket_base"):
      _make_config(1024, gmm_plan.RoutingGmmPlan(tile_m=64, bucket_base=128))

  def test_unfused_plans_clears_stash_fields_for_w1(self):
    gmm_spec = _make_spec(1024, with_down=True, size_k=512, size_k2=512)
    plan = gmm_plan.RoutingGmmPlan(
        fuse_up_and_down=False,
        num_stash_buffers=2,
        stash_dtype=jnp.float32,
    )
    w1_plan, w2_plan = gmm_plan.unfused_plans(plan, gmm_spec)
    self.assertIsNone(w1_plan.num_stash_buffers)
    self.assertIsNone(w1_plan.stash_dtype)
    self.assertEqual(w2_plan.num_stash_buffers, 2)
    self.assertEqual(w2_plan.stash_dtype, jnp.float32)

    w1_cfg = _make_config(
        1024, w1_plan, with_down=False, size_k=512, size_n=512
    )
    self.assertIsNone(w1_cfg.plan.num_stash_buffers)
    self.assertIsNone(w1_cfg.plan.stash_dtype)

  def test_unfused_plans_clears_cross_projection_tile_overrides(self):
    gmm_spec = _make_spec(1024, with_down=True, size_k=1024, size_k2=768)
    plan = gmm_plan.RoutingGmmPlan(
        fuse_up_and_down=False, tile_k=1024, tile_n=512
    )
    w1_plan, w2_plan = gmm_plan.unfused_plans(plan, gmm_spec)
    self.assertIsNone(w1_plan.tile_n)
    self.assertIsNone(w2_plan.tile_k)

    resolved = _resolve(1024, plan, with_down=True, size_k=1024, size_k2=768)
    self.assertFalse(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_k2, 768)
    self.assertEqual(resolved.tile_n, 512)

  @parameterized.parameters(
      gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
      gmm_plan.RoutingGmmPlan(vmem_limit_bytes=1),
  )
  def test_unaligned_size_k2_cannot_run_unfused(
      self, plan: gmm_plan.RoutingGmmPlan
  ):
    with self.assertRaisesRegex(ValueError, "size_k2=64"):
      _resolve(
          1024, plan, with_down=True, size_k=256, size_k2=64, w_q_block_size=64
      )

  @parameterized.parameters(128, 384, 640)
  def test_odd_lane_multiple_size_k2_can_run_unfused(self, size_k2: int):
    resolved = _resolve(
        1024,
        gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
        with_down=True,
        size_k=256,
        size_k2=size_k2,
        w_q_block_size=128,
    )
    self.assertFalse(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_k2, size_k2)
    self.assertEqual(resolved.tile_n, 256)
    w1_resolved = _resolve(
        1024,
        with_down=False,
        size_k=256,
        size_n=size_k2,
        w_q_block_size=128,
    )
    self.assertEqual(w1_resolved.tile_n, size_k2)

  @parameterized.named_parameters(
      (
          "tile_m_zero",
          lambda: gmm_plan.RoutingGmmPlan(tile_m=0),
          "tile_m must be positive",
      ),
      (
          "tile_m_neg",
          lambda: gmm_plan.RoutingGmmPlan(tile_m=-16),
          "tile_m must be positive",
      ),
      (
          "tile_k_zero",
          lambda: gmm_plan.RoutingGmmPlan(tile_k=0),
          "tile_k must be positive",
      ),
      (
          "tile_k2_zero",
          lambda: gmm_plan.RoutingGmmPlan(tile_k2=0),
          "tile_k2 must be positive",
      ),
      (
          "tile_n_zero",
          lambda: gmm_plan.RoutingGmmPlan(tile_n=0),
          "tile_n must be positive",
      ),
      (
          "bucket_base_zero",
          lambda: gmm_plan.RoutingGmmPlan(bucket_base=0),
          "bucket_base must be positive",
      ),
      (
          "max_tile_m_zero",
          lambda: gmm_plan.RoutingGmmPlan(max_tile_m=0),
          "max_tile_m must be positive",
      ),
      (
          "max_num_buckets_zero",
          lambda: gmm_plan.RoutingGmmPlan(max_num_buckets=0),
          "max_num_buckets must be positive",
      ),
      (
          "roofline_load_cv_zero",
          lambda: roofline.RooflineModelParams(load_cv=0.0),
          "load_cv must be positive",
      ),
      (
          "roofline_scattered_dma_eff_zero",
          lambda: roofline.RooflineModelParams(scattered_dma_bw_efficiency=0.0),
          "scattered_dma_bw_efficiency must be positive",
      ),
      (
          "roofline_mxu_eff_neg",
          lambda: roofline.RooflineModelParams(mxu_efficiency=-0.1),
          "mxu_efficiency must be positive",
      ),
      (
          "roofline_vmem_hbm_ratio_zero",
          lambda: roofline.RooflineModelParams(vmem_to_hbm_bw_ratio=0.0),
          "vmem_to_hbm_bw_ratio must be positive",
      ),
      (
          "roofline_remote_ici_ratio_zero",
          lambda: roofline.RooflineModelParams(remote_scatter_ici_bw_ratio=0.0),
          "remote_scatter_ici_bw_ratio must be positive",
      ),
      (
          "roofline_padded_slot_neg",
          lambda: roofline.RooflineModelParams(padded_slot_descriptor_s=-1.0),
          "padded_slot_descriptor_s must be non-negative",
      ),
      (
          "roofline_launch_neg",
          lambda: roofline.RooflineModelParams(kernel_launch_s=-1.0),
          "kernel_launch_s must be non-negative",
      ),
      (
          "roofline_bucketing_dispatch_neg",
          lambda: roofline.RooflineModelParams(bucketing_dispatch_s=-1.0),
          "bucketing_dispatch_s must be non-negative",
      ),
      (
          "roofline_pipeline_step_neg",
          lambda: roofline.RooflineModelParams(pipeline_step_s=-1.0),
          "pipeline_step_s must be non-negative",
      ),
      (
          "roofline_overlap_penalty_neg",
          lambda: roofline.RooflineModelParams(overlap_penalty=-0.1),
          "overlap_penalty must be non-negative",
      ),
      (
          "roofline_vload_spread_neg",
          lambda: roofline.RooflineModelParams(
              vload_spread_stream_fraction=-0.1
          ),
          "vload_spread_stream_fraction must be non-negative",
      ),
      (
          "roofline_vload_spread_gt_one",
          lambda: roofline.RooflineModelParams(
              vload_spread_stream_fraction=1.1
          ),
          "vload_spread_stream_fraction must be at most 1.0",
      ),
      (
          "roofline_vload_thresh_zero",
          lambda: roofline.RooflineModelParams(vmem_vload_util_threshold=0.0),
          "vmem_vload_util_threshold must be positive",
      ),
      (
          "roofline_vload_thresh_gt_one",
          lambda: roofline.RooflineModelParams(vmem_vload_util_threshold=1.1),
          "vmem_vload_util_threshold must be at most 1.0",
      ),
      (
          "roofline_contention_neg",
          lambda: roofline.RooflineModelParams(
              vmem_bank_contention_penalty=-0.1
          ),
          "vmem_bank_contention_penalty must be non-negative",
      ),
  )
  def test_non_positive_plan_tile_fields_raise_value_error(
      self, make_plan: Any, expected_msg: str
  ):
    with self.assertRaisesRegex(ValueError, expected_msg):
      make_plan()

  def test_small_batch_explicit_lane_strided_steps_tile_m_before_slicing_n(
      self,
  ):
    # On small batch (x.row_size <= 2 * num_sublanes -> non-roofline path) with
    # explicit LaneStrided(block_col_size=size_out_n), step tile_m down to fit
    # untiled N instead of slicing tile_n < block_col_size.
    tpu_info = _tpu_info()
    gmm_spec = _make_spec(
        16,
        with_down=False,
        size_k=2048,
        size_n=2048,
        num_experts=16,
        ep_size=4,
        top_k=1,
        quantized=False,
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.LaneStrided(block_col_size=2048),
        ),
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    vmem_at_16 = gmm_plan._vmem_estimate(
        x=gmm_spec.x,
        w=gmm_spec.w,
        matmul_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=out_fmt.dtype,
        out_quant=out_fmt.quant,
        tile_m=16,
        tile_k=2048,
        tile_n=2048,
        num_xo_buffers=3,
        num_w_buffers=2,
        num_stash_buffers=2,
        stash_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    vmem_at_8 = gmm_plan._vmem_estimate(
        x=gmm_spec.x,
        w=gmm_spec.w,
        matmul_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=out_fmt.dtype,
        out_quant=out_fmt.quant,
        tile_m=8,
        tile_k=2048,
        tile_n=2048,
        num_xo_buffers=3,
        num_w_buffers=2,
        num_stash_buffers=2,
        stash_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    self.assertLess(vmem_at_8, vmem_at_16)
    plan = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=vmem_at_8, vmem_usage_fraction=1.0
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        plan, spec=gmm_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=gmm_spec, out_format=out_fmt, plan=resolved, tpu_info=tpu_info
    )
    self.assertEqual(cfg.plan.tile_n, 2048)
    self.assertEqual(cfg.plan.tile_m, 8)

  def test_unfused_plans_clears_smem_indices_on_unrouted_leg(self):
    plan = gmm_plan.RoutingGmmPlan(smem_indices=True)

    scatter_only = _make_spec(
        256, with_down=True, with_gather=False, with_scatter=True
    )
    w1_plan, w2_plan = gmm_plan.unfused_plans(plan, scatter_only)
    self.assertIsNone(w1_plan.smem_indices)
    self.assertTrue(w2_plan.smem_indices)
    w1_cfg = _make_config(
        256, w1_plan, with_down=False, with_gather=False, with_scatter=False
    )
    self.assertFalse(w1_cfg.plan.smem_indices)

    gather_only = _make_spec(
        256, with_down=True, with_gather=True, with_scatter=False
    )
    w1_plan, w2_plan = gmm_plan.unfused_plans(plan, gather_only)
    self.assertTrue(w1_plan.smem_indices)
    self.assertIsNone(w2_plan.smem_indices)

    unrouted = _make_spec(256, with_down=True, routed=False)
    w1_plan, w2_plan = gmm_plan.unfused_plans(plan, unrouted)
    self.assertTrue(w1_plan.smem_indices)
    self.assertTrue(w2_plan.smem_indices)

  def test_explicit_lane_strided_stays_fused_when_unfused_w2_would_slice_n(
      self,
  ):
    # Under a tight VMEM budget, unfused w2 must slice tile_n < size_out_n,
    # violating explicit LaneStrided(block_col_size=size_out_n), while fused
    # k2-slicing keeps tile_n == size_out_n.
    tpu_info = _tpu_info()
    gmm_spec = _make_spec(
        8192,
        with_down=True,
        size_k=4096,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
        remote_scatter=True,
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.LaneStrided(
                block_col_size=gmm_spec.size_out_n
            ),
        ),
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    plan = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=14 * 1024 * 1024, vmem_usage_fraction=1.0
    )
    unquant_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    unquant_resolved = gmm_plan.ResolvedGmmPlan.create(
        plan, spec=gmm_spec, out_format=unquant_fmt, tpu_info=tpu_info
    )
    self.assertFalse(unquant_resolved.fuse_up_and_down)

    resolved = gmm_plan.ResolvedGmmPlan.create(
        plan, spec=gmm_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=gmm_spec, out_format=out_fmt, plan=resolved, tpu_info=tpu_info
    )
    self.assertTrue(cfg.plan.fuse_up_and_down)
    self.assertEqual(cfg.plan.tile_n, gmm_spec.size_out_n)
    self.assertIsNotNone(cfg.plan.tile_k2)
    self.assertLess(cfg.plan.tile_k2, 2048)

  def test_explicit_lane_strided_smaller_than_out_n_falls_back_to_unfused(self):
    # Fused kernels never slice tile_n < size_out_n, so an explicit LaneStrided
    # block_col_size < size_out_n must skip fusion and fall back to unfused.
    tpu_info = _tpu_info()
    gmm_spec = _make_spec(
        256,
        with_down=True,
        size_k=4096,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
        remote_scatter=True,
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.LaneStrided(
                block_col_size=gmm_spec.size_out_n // 2
            ),
        ),
        default_dtype=gmm_spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    plan = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=14 * 1024 * 1024, vmem_usage_fraction=1.0
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        plan, spec=gmm_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    self.assertFalse(resolved.fuse_up_and_down)
    _, w2_spec = gmm_plan._unfused_specs(gmm_spec)
    _, w2_plan = gmm_plan.unfused_plans(plan, gmm_spec)
    w2_resolved = gmm_plan.ResolvedGmmPlan.create(
        w2_plan, spec=w2_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=w2_spec, out_format=out_fmt, plan=w2_resolved, tpu_info=tpu_info
    )
    self.assertEqual(cfg.plan.tile_n, gmm_spec.size_out_n // 2)

  def test_tight_vmem_single_prefill_slices_n_instead_of_crushing_tile_m(self):
    # Gated fp8 w1 (K=7168, N=4096 -> 28 MiB/expert) fits untiled N=4096 in
    # 57.5 MiB only at tiny tile_m, whereas slicing N=2048 fits tile_m=256.
    resolved = _resolve(
        8192,
        with_down=False,
        fused_gate_up=True,
        size_k=7168,
        size_n=4096,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
    )
    self.assertLess(resolved.tile_n, 4096)
    self.assertGreaterEqual(resolved.tile_m, 128)

  def test_direct_mode_slices_k2_before_shrinking_tile_m(self):
    # Under tight VMEM in direct mode (fuse_up_and_down=None), fused tries
    # k2-slicing at tile_m=256 before stepping tile_m down to 16.
    resolved = _resolve(
        512,
        gmm_plan.RoutingGmmPlan(
            vmem_limit_bytes=20 * 1024 * 1024, vmem_usage_fraction=1.0
        ),
        routed=False,
        with_down=True,
        size_k=2048,
        size_k2=2048,
        num_experts=8,
        ep_size=1,
        top_k=1,
        w_q_block_size=512,
    )
    self.assertEqual(resolved.tile_m, 256)

  def test_vmem_exhaustion_raises_value_error(self):
    tiny_vmem = gmm_plan.RoutingGmmPlan(
        vmem_limit_bytes=1024, vmem_usage_fraction=1.0
    )
    with self.assertRaisesRegex(ValueError, "no fused tiling fits"):
      _resolve(
          256,
          dataclasses.replace(tiny_vmem, fuse_up_and_down=True),
          with_down=True,
      )
    with self.assertRaisesRegex(ValueError, "exceed the VMEM budget"):
      _resolve(256, tiny_vmem, with_down=False)

  def test_odd_lane_multiple_size_k2_prefers_fused_at_high_load(self):
    resolved = _resolve(
        16384,
        with_down=True,
        size_k=2048,
        size_k2=384,
        num_experts=64,
        ep_size=4,
        top_k=8,
        w_q_block_size=128,
    )
    self.assertTrue(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_k2, 384)

  def test_roofline_params_override_influences_planner(self):
    # Raising kernel_launch_s heavily makes two unfused kernels much more
    # expensive than one fused k2-sliced kernel at high load.
    kwargs = dict(
        with_down=True,
        size_k=6144,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
    )
    self.assertFalse(_resolve(8192, **kwargs).fuse_up_and_down)
    high_launch = gmm_plan.RoutingGmmPlan(
        roofline_params=roofline.RooflineModelParams(kernel_launch_s=1.0)
    )
    self.assertTrue(_resolve(8192, high_launch, **kwargs).fuse_up_and_down)

  def test_roofline_boundary_and_feature_branches(self):
    tpu_info = _tpu_info()
    # 1. local_groups == 0 returns kernel_launch_s even with bucket_base<tile_m.
    zero_group_spec = _make_spec(64, num_experts=4, ep_size=8, with_down=False)
    self.assertEqual(zero_group_spec.size_local_groups, 0)
    self.assertEqual(
        roofline.estimate_kernel_latency_s(
            spec=zero_group_spec,
            tile_m=32,
            bucket_base=16,
            tile_k2=None,
            tile_n=zero_group_spec.size_out_n,
            matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
            w2_matmul_dtype=None,
            acc_dtype=jnp.dtype(jnp.bfloat16),
            out_dtype=jnp.dtype(jnp.bfloat16),
            tpu_info=tpu_info,
        ),
        roofline.RooflineModelParams().kernel_launch_s,
    )

    # 2. High mean load (lam > 64) exercises quadrature path.
    high_load_spec = _make_spec(
        2048, num_experts=16, ep_size=4, top_k=4, with_down=False
    )
    self.assertGreater(
        high_load_spec.size_out_m / high_load_spec.num_global_groups, 64.0
    )
    quad_latency = roofline.estimate_kernel_latency_s(
        spec=high_load_spec,
        tile_m=256,
        bucket_base=128,
        tile_k2=None,
        tile_n=high_load_spec.size_out_n,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    self.assertGreater(
        quad_latency, roofline.RooflineModelParams().kernel_launch_s
    )

    # 3. remote_scatter=True increases latency over local scatter on ICI.
    local_spec = _make_spec(
        4096, num_experts=64, ep_size=8, top_k=4, remote_scatter=False
    )
    remote_spec = _make_spec(
        4096, num_experts=64, ep_size=8, top_k=4, remote_scatter=True
    )
    common = dict(
        tile_m=256,
        bucket_base=128,
        tile_k2=None,
        tile_n=local_spec.size_out_n,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    self.assertGreater(
        roofline.estimate_kernel_latency_s(spec=remote_spec, **common),
        roofline.estimate_kernel_latency_s(spec=local_spec, **common),
    )

    # 4. BlockScaledQuantSpec and has_bias=True add weight HBM bytes.
    base_spec = _make_spec(
        64,
        quantized=False,
        has_bias=False,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    bias_spec = _make_spec(
        64,
        quantized=False,
        has_bias=True,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    bs_weight = dataclasses.replace(
        base_spec.w, quant=spec.BlockScaledQuantSpec(scale_rows=16)
    )
    bs_spec = dataclasses.replace(base_spec, w=bs_weight)
    base_lat = roofline.estimate_kernel_latency_s(spec=base_spec, **common)
    bias_lat = roofline.estimate_kernel_latency_s(spec=bias_spec, **common)
    bs_lat = roofline.estimate_kernel_latency_s(spec=bs_spec, **common)
    self.assertGreater(bias_lat, base_lat)
    self.assertGreater(bs_lat, base_lat)

    # 5. prefetched_x=True removes HBM gather DMA cost; quantized output adds
    # per-N-slice inline scale bytes.
    gather_spec = _make_spec(
        256, num_experts=16, ep_size=4, top_k=4, with_down=False
    )
    unprefetched = roofline.estimate_kernel_latency_s(
        spec=gather_spec, prefetched_x=False, **common
    )
    prefetched = roofline.estimate_kernel_latency_s(
        spec=gather_spec, prefetched_x=True, **common
    )
    self.assertLess(prefetched, unprefetched)

    unquant_out = roofline.estimate_kernel_latency_s(
        spec=gather_spec, out_is_quantized=False, **common
    )
    quant_out = roofline.estimate_kernel_latency_s(
        spec=gather_spec, out_is_quantized=True, **common
    )
    self.assertGreater(quant_out, unquant_out)

    # 6. Pre-quantized x accounts for inline scale chunks.
    prequant_spec = _make_spec(
        256,
        num_experts=16,
        ep_size=4,
        top_k=4,
        with_down=False,
        prequantized_x=True,
    )
    self.assertGreater(
        roofline.estimate_kernel_latency_s(spec=prequant_spec, **common),
        roofline.RooflineModelParams().kernel_launch_s,
    )

  def test_roofline_rejects_non_positive_num_w_buffers(self):
    gmm_spec = _make_spec(64, with_down=False)
    with self.assertRaisesRegex(ValueError, "num_w_buffers must be positive"):
      roofline.estimate_kernel_latency_s(
          spec=gmm_spec,
          tile_m=16,
          bucket_base=16,
          tile_k2=None,
          tile_n=gmm_spec.size_out_n,
          matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
          w2_matmul_dtype=None,
          acc_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=jnp.dtype(jnp.bfloat16),
          tpu_info=_tpu_info(),
          num_w_buffers=0,
      )

  def test_roofline_vmem_bank_contention_and_buffer_depth(self):
    tpu_info = _tpu_info()
    # 12 MiB/expert FP8 MoE (K=4096, K2=1024, E=512, EP=8, top-10) at T=256.
    fp8_spec = _make_spec(
        256,
        with_down=True,
        size_k=4096,
        size_k2=1024,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    common = dict(
        spec=fp8_spec,
        tile_k2=1024,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    no_cont = roofline.RooflineModelParams(vmem_bank_contention_penalty=0.0)

    # At tiny tile_m=16 with shallow prefetch (3 buffers), VMEM weight-VLOAD
    # contention penalizes HBM weight DMA; at tile_m=64 it drops to zero.
    lat_16_default = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=3,
        **common,
    )
    lat_16_no_cont = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=3,
        params=no_cont,
        **common,
    )
    lat_64_default = roofline.estimate_kernel_latency_s(
        tile_m=64,
        bucket_base=64,
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        num_w_buffers=3,
        **common,
    )
    lat_64_no_cont = roofline.estimate_kernel_latency_s(
        tile_m=64,
        bucket_base=64,
        w2_matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        num_w_buffers=3,
        params=no_cont,
        **common,
    )
    self.assertGreater(lat_16_default, lat_16_no_cont)
    self.assertEqual(lat_64_default, lat_64_no_cont)
    self.assertLess(lat_64_default, lat_16_default)

    # Deeper weight prefetch reduces both overlap and contention penalties.
    lat_16_buf2 = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=2,
        **common,
    )
    lat_16_buf8 = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=8,
        **common,
    )
    self.assertLess(lat_16_buf8, lat_16_default)
    self.assertLess(lat_16_default, lat_16_buf2)

    # Contention-depth isolation: with overlap_penalty=0, deeper prefetch (8
    # buffers vs 3) still lowers latency by attenuating VMEM bank contention.
    no_ovl = roofline.RooflineModelParams(overlap_penalty=0.0)
    self.assertLess(
        roofline.estimate_kernel_latency_s(
            tile_m=16,
            bucket_base=16,
            w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
            num_w_buffers=8,
            params=no_ovl,
            **common,
        ),
        roofline.estimate_kernel_latency_s(
            tile_m=16,
            bucket_base=16,
            w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
            num_w_buffers=3,
            params=no_ovl,
            **common,
        ),
    )

    # Single weight buffer serializes HBM weight DMA and compute (slower than
    # double-buffering) and incurs no concurrent-DMA bank contention.
    lat_16_buf1 = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=1,
        **common,
    )
    lat_16_buf1_no_cont = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=1,
        params=no_cont,
        **common,
    )
    self.assertGreater(lat_16_buf1, lat_16_buf2)
    self.assertEqual(lat_16_buf1, lat_16_buf1_no_cont)

    # Weight-push floor: for equal total rows (64) on one expert, four tile_m=16
    # tiles re-push weights 4x and exceed a single tile_m=64 tile even with
    # zero step, descriptor, overlap, and contention overheads.
    single_expert = _make_spec(
        64,
        routed=False,
        with_down=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
    )
    push_only = roofline.RooflineModelParams(
        pipeline_step_s=0.0,
        padded_slot_descriptor_s=0.0,
        overlap_penalty=0.0,
        vmem_bank_contention_penalty=0.0,
    )
    push_common = dict(
        spec=single_expert,
        tile_k2=None,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
        params=push_only,
    )
    self.assertGreater(
        roofline.estimate_kernel_latency_s(
            tile_m=16, bucket_base=16, **push_common
        ),
        roofline.estimate_kernel_latency_s(
            tile_m=64, bucket_base=64, **push_common
        ),
    )

  def test_planner_avoids_vmem_contention_on_fp8_while_keeping_small_fp4_tiles(
      self,
  ):
    # Shallow-buffered 12 MiB FP8 decode selects tile_m=64 to avoid VMEM
    # weight-VLOAD contention; disabling contention drops it back to tile_m=16.
    fp8_kwargs = dict(
        with_down=True,
        size_k=4096,
        size_k2=1024,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    for num_tokens in (64, 256, 512):
      with self.subTest(fp8_decode_tokens=num_tokens):
        resolved = _resolve(num_tokens, **fp8_kwargs)
        self.assertTrue(resolved.fuse_up_and_down)
        self.assertEqual(resolved.tile_m, 64)
        self.assertEqual(resolved.num_w_buffers, 3)

    no_cont_plan = gmm_plan.RoutingGmmPlan(
        roofline_params=roofline.RooflineModelParams(
            vmem_bank_contention_penalty=0.0
        )
    )
    self.assertEqual(_resolve(256, no_cont_plan, **fp8_kwargs).tile_m, 16)

    # FP4 weights pack 2x elements per VLOAD byte, staying below the contention
    # threshold and keeping small tile_m=16.
    fp4_dsv = _resolve(
        256,
        with_down=True,
        size_k=5120,
        size_k2=2304,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=256,
    )
    self.assertTrue(fp4_dsv.fuse_up_and_down)
    self.assertEqual(fp4_dsv.tile_m, 16)

    fp4_gpt = _resolve(
        64,
        with_down=True,
        size_k=3072,
        size_k2=3072,
        num_experts=128,
        ep_size=2,
        top_k=4,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=512,
        has_bias=True,
    )
    self.assertTrue(fp4_gpt.fuse_up_and_down)
    self.assertEqual(fp4_gpt.tile_m, 16)

    # Deep-buffered small FP8 weights (8 buffers) keep tile_m=16 at decode and
    # preserve [64, 128] buckets at TP=2 prefill (padded descriptors stay in
    # HBM DMA time).
    small_fp8_decode = _resolve(
        256,
        with_down=True,
        size_k=2560,
        size_k2=640,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    self.assertEqual(small_fp8_decode.num_w_buffers, 8)
    self.assertEqual(small_fp8_decode.tile_m, 16)

    small_fp8_tp2_prefill = _resolve(
        4096,
        with_down=True,
        size_k=2048,
        size_k2=320,
        num_experts=512,
        ep_size=1,
        top_k=10,
    )
    self.assertEqual(small_fp8_tp2_prefill.bucket_rows, [64, 128])

    # Large 36 MiB FP8 weights stay fused with k2-slicing at batch 8.
    large_fp8_decode_8 = _resolve(
        8,
        with_down=True,
        size_k=8192,
        size_k2=2048,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    self.assertTrue(large_fp8_decode_8.fuse_up_and_down)
    self.assertEqual(large_fp8_decode_8.tile_k2, 1024)

    # 36 MiB GLM-5.3 decode_256 fuses with k2=1024 and tile_m=64.
    glm_decode_256 = _resolve(
        256,
        with_down=True,
        size_k=6144,
        size_k2=2048,
        num_experts=256,
        ep_size=8,
        top_k=8,
        w_q_block_size=512,
    )
    self.assertTrue(glm_decode_256.fuse_up_and_down)
    self.assertEqual(glm_decode_256.tile_k2, 1024)
    self.assertEqual(glm_decode_256.tile_m, 64)

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen3_8_max_decode_256",
          size_k=8192,
          size_k2=2048,
          num_experts=512,
          top_k=10,
      ),
      dict(
          testcase_name="glm_5_3_decode_256",
          size_k=6144,
          size_k2=2048,
          num_experts=256,
          top_k=8,
          w_q_block_size=512,
      ),
      dict(
          testcase_name="qwen3_5_397b_decode_256",
          size_k=4096,
          size_k2=1024,
          num_experts=512,
          top_k=10,
      ),
  )
  def test_tpu_8i_per_projection_contention_avoids_tiny_fp8_decode_tile(
      self,
      *,
      size_k: int,
      size_k2: int,
      num_experts: int,
      top_k: int,
      w_q_block_size: int | None = None,
  ):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    resolved = _resolve(
        256,
        with_down=True,
        prequantized_x=True,
        size_k=size_k,
        size_k2=size_k2,
        num_experts=num_experts,
        ep_size=8,
        top_k=top_k,
        w_q_block_size=w_q_block_size,
        tpu_info=tpu_8i,
    )
    self.assertTrue(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_k2, size_k2)
    self.assertGreaterEqual(resolved.tile_m, 64)

  def test_tpu_8i_asymmetric_w_and_w2_dtypes_still_penalize_vmem_contention(
      self,
  ):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    gmm_spec = _make_spec(
        256,
        with_down=True,
        prequantized_x=True,
        size_k=8192,
        size_k2=2048,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    common = dict(
        spec=gmm_spec,
        tile_m=16,
        bucket_base=16,
        tile_k2=2048,
        tile_n=8192,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_8i,
        num_w_buffers=3,
    )
    no_cont = roofline.RooflineModelParams(vmem_bank_contention_penalty=0.0)
    self.assertGreater(
        roofline.estimate_kernel_latency_s(**common),
        roofline.estimate_kernel_latency_s(params=no_cont, **common),
    )

  def test_tpu_8i_keeps_small_fp4_decode_tile(self):
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    resolved = _resolve(
        256,
        with_down=True,
        size_k=5120,
        size_k2=2304,
        num_experts=384,
        ep_size=8,
        top_k=6,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=256,
        tpu_info=tpu_8i,
    )
    self.assertTrue(resolved.fuse_up_and_down)
    self.assertEqual(resolved.tile_m, 16)

  def test_roofline_push_rate_handles_casts_dequant_and_cross_chip_dtypes(self):
    # 1. TPU 8i fp8 @ int4: missing int4_ops in TpuInfo must not fall back to
    # bf16 push rate (which would inflate t_push 8x above fp8 matmul rate).
    tpu_8i = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8I
    )
    single_8i = _make_spec(
        256,
        routed=False,
        with_down=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_dtype=jnp.dtype(jnp.int4),
    )
    single_8i_fp8 = _make_spec(
        256,
        routed=False,
        with_down=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    push_only = roofline.RooflineModelParams(
        pipeline_step_s=0.0,
        padded_slot_descriptor_s=0.0,
        overlap_penalty=0.0,
        vmem_bank_contention_penalty=0.0,
    )
    lat_8i_int4 = roofline.estimate_kernel_latency_s(
        spec=single_8i,
        tile_m=256,
        bucket_base=256,
        tile_k2=None,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_8i,
        params=push_only,
    )
    lat_8i_fp8 = roofline.estimate_kernel_latency_s(
        spec=single_8i_fp8,
        tile_m=256,
        bucket_base=256,
        tile_k2=None,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_8i,
        params=push_only,
    )
    # INT4 has half the weight HBM bytes and same FP8 MXU throughput as FP8.
    self.assertLessEqual(lat_8i_int4, lat_8i_fp8)

    # 2. TPU 8t fp8 @ fp4 and v6e int8 @ int4 cast weights to lhs_dtype before
    # matmul, avoiding false VMEM bank contention on 4-bit weights.
    for chip, w_dtype, expected_tile_m in (
        (pltpu.ChipVersion.TPU_8T, jnp.dtype(jnp.float4_e2m1fn), 32),
        (pltpu.ChipVersion.TPU_V6E, jnp.dtype(jnp.int4), 16),
    ):
      with self.subTest(chip=chip, w_dtype=w_dtype):
        info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
        resolved = _resolve(
            256,
            with_down=True,
            size_k=5120,
            size_k2=2304,
            num_experts=384,
            ep_size=8,
            top_k=6,
            w_dtype=w_dtype,
            w_q_block_size=256,
            tpu_info=info,
        )
        self.assertEqual(resolved.tile_m, expected_tile_m)

    # 3. Small quant blocks (< mxu_column_size) dequantize w to bf16 before
    # matmul, so weight push uses bf16 rate rather than fp8 rate.
    tpu_7x = _tpu_info()
    small_blk = _make_spec(
        64,
        routed=False,
        with_down=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_q_block_size=128,
    )
    large_blk = _make_spec(
        64,
        routed=False,
        with_down=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_q_block_size=512,
    )
    dequant_common = dict(
        tile_m=16,
        bucket_base=16,
        tile_k2=None,
        tile_n=4096,
        matmul_dtype=jnp.dtype(jnp.bfloat16),
        w2_matmul_dtype=None,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_7x,
        params=push_only,
    )
    self.assertGreater(
        roofline.estimate_kernel_latency_s(spec=small_blk, **dequant_common),
        1.3
        * roofline.estimate_kernel_latency_s(spec=large_blk, **dequant_common),
    )

  @parameterized.parameters(0, 1)
  def test_max_num_w_buffers_below_base_clamps_to_base_in_routed_single_stage(
      self, max_num_w_buffers: int
  ):
    resolved = _resolve(
        256,
        gmm_plan.RoutingGmmPlan(max_num_w_buffers=max_num_w_buffers),
        with_down=False,
    )
    self.assertEqual(resolved.num_w_buffers, 2)

  def test_default_two_projection_evaluates_unfused_pair_with_quantized_out(
      self,
  ):
    base_spec = _make_spec(
        1024,
        with_down=True,
        size_k=2048,
        size_k2=1024,
        w_q_block_size=512,
    )
    assert base_spec.w2 is not None
    # Make w2's quantization block narrower than MXU column width so w1 uses
    # fp8 matmul_dtype while w2 resolves to bf16 via preferred_matmul_x_dtype.
    asymmetric_spec = dataclasses.replace(
        base_spec,
        w2=dataclasses.replace(
            base_spec.w2,
            quant=spec.SubchannelQuantSpec(
                block_size=128, is_replicated_scale=False
            ),
        ),
    )
    resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.LaneStrided(
                block_col_size=out_format_lib.tile_size
            ),
        ),
        default_dtype=gmm_plan.inter_dtype(asymmetric_spec.x),
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    resolved = gmm_plan.ResolvedGmmPlan.create(
        None,
        spec=asymmetric_spec,
        out_format=resolved_out_format,
        tpu_info=_tpu_info(),
    )
    self.assertIsNotNone(resolved.tile_k2)

  def test_e4m3_subchannel_weight_bytes_uses_1_byte_scales_and_global_scale(
      self,
  ):
    f32_spec = _make_spec(
        64,
        with_down=False,
        size_k=2048,
        size_n=2048,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=16,
        e4m3_scale=False,
    )
    e4m3_spec = _make_spec(
        64,
        with_down=False,
        size_k=2048,
        size_n=2048,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=16,
        e4m3_scale=True,
    )
    expected_e4m3 = 2048 * 2048 * 0.5 + (2048 // 16) * 2048 * 1.0 + 2048 * 4.0
    self.assertEqual(roofline._weight_bytes(e4m3_spec.w), expected_e4m3)
    self.assertLess(
        roofline._weight_bytes(e4m3_spec.w), roofline._weight_bytes(f32_spec.w)
    )

  def test_fused_k2_candidates_respect_e4m3_scale_words_for_slices(self):
    spec_e4m3 = _make_spec(
        8,
        with_down=True,
        size_k2=1024,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=128,
        e4m3_scale=True,
    )
    assert spec_e4m3.w2 is not None
    self.assertEqual(
        gmm_plan._fused_k2_candidates(
            gmm_plan.RoutingGmmPlan(),
            1024,
            spec_e4m3.w2,
            _tpu_info(),
        ),
        [1024, 512],
    )


if __name__ == "__main__":
  absltest.main()
