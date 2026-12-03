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
"""Unit tests for the analytical roofline cost model in `roofline.py`."""

from collections.abc import Callable
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import roofline
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


def _tpu_info() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)


def _params(**overrides: float) -> roofline.RooflineModelParams:
  return dataclasses.replace(roofline.RooflineModelParams.create(), **overrides)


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
            block_size=cols,
            is_replicated_scale=True,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
  return spec.ActivationSpec(
      row_size=rows, col_size=cols, dtype=jnp.dtype(x_dtype), quant=None
  )


def _make_weight_spec(
    in_size: int,
    out_size: int,
    *,
    group_size: int,
    w_dtype: jnp.dtype,
    quantized: bool,
    w_q_block_size: int | None,
    e4m3_scale: bool,
    has_bias: bool,
    has_global_scale: bool,
    fused_gate_up: bool = False,
) -> spec.WeightSpec:
  """Builds a WeightSpec for roofline unit tests."""
  quant = None
  if quantized:
    quant = spec.SubchannelQuantSpec(
        block_size=w_q_block_size or in_size,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float8_e4m3fn if e4m3_scale else jnp.float32),
    )
  return spec.WeightSpec(
      group_size=group_size,
      in_size=in_size,
      out_size=out_size,
      dtype=w_dtype,
      quant=quant,
      has_bias=has_bias,
      has_global_scale=has_global_scale,
      fused_gate_up=fused_gate_up,
  )


def _make_routing_specs(
    routed_rows: int,
    *,
    routed: bool,
    with_gather: bool,
    with_scatter: bool,
    remote_scatter: bool,
) -> tuple[spec.RoutingSpec | None, spec.RoutingSpec | None]:
  """Builds gather and scatter routing specs for roofline unit tests."""
  if not routed:
    return None, None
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
    with_scatter: bool = True,
    remote_scatter: bool = False,
    has_bias: bool = False,
    w_q_block_size: int | None = None,
    routed: bool = True,
    with_gather: bool = True,
    prequantized_x: bool = False,
    e4m3_scale: bool = False,
    has_global_scale: bool = False,
) -> gmm_spec_lib.RoutingGmmSpec:
  """Builds a RoutingGmmSpec for roofline unit tests."""
  if with_down:
    size_n = 2 * size_k2
  routed_rows = num_tokens * top_k
  x = _make_x_spec(
      num_tokens if with_gather else routed_rows,
      size_k,
      prequantized=prequantized_x,
      x_dtype=x_dtype,
  )
  resolved_w_dtype = (
      w_dtype
      if w_dtype is not None
      else jnp.dtype(jnp.float8_e4m3fn if quantized else jnp.bfloat16)
  )
  weight_kwargs = dict(
      group_size=num_experts // ep_size,
      w_dtype=resolved_w_dtype,
      quantized=quantized,
      w_q_block_size=w_q_block_size,
      e4m3_scale=e4m3_scale,
      has_bias=has_bias,
      has_global_scale=has_global_scale,
  )
  w = _make_weight_spec(
      size_k, size_n, fused_gate_up=with_down, **weight_kwargs
  )
  w2 = (
      _make_weight_spec(size_n // 2, size_k, **weight_kwargs)
      if with_down
      else None
  )
  gather, scatter = _make_routing_specs(
      routed_rows,
      routed=routed,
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
      size_row_group=routed_rows,
  )


class RooflineModelParamsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="without_tpu_info", pass_tpu_info=False),
      dict(testcase_name="with_tpu_info", pass_tpu_info=True),
  )
  def test_create_populates_expected_defaults(self, pass_tpu_info: bool):
    tpu_info = _tpu_info() if pass_tpu_info else None
    params = roofline.RooflineModelParams.create(tpu_info)
    self.assertEqual(
        params,
        roofline.RooflineModelParams(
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
        ),
    )

  @parameterized.named_parameters(
      (
          "load_cv_zero",
          lambda: _params(load_cv=0.0),
          "load_cv must be positive",
      ),
      (
          "scattered_dma_eff_zero",
          lambda: _params(scattered_dma_bw_efficiency=0.0),
          "scattered_dma_bw_efficiency must be positive",
      ),
      (
          "mxu_eff_neg",
          lambda: _params(mxu_efficiency=-0.1),
          "mxu_efficiency must be positive",
      ),
      (
          "vmem_hbm_ratio_zero",
          lambda: _params(vmem_to_hbm_bw_ratio=0.0),
          "vmem_to_hbm_bw_ratio must be positive",
      ),
      (
          "remote_ici_ratio_zero",
          lambda: _params(remote_scatter_ici_bw_ratio=0.0),
          "remote_scatter_ici_bw_ratio must be positive",
      ),
      (
          "padded_slot_neg",
          lambda: _params(padded_slot_descriptor_s=-1.0),
          "padded_slot_descriptor_s must be non-negative",
      ),
      (
          "launch_neg",
          lambda: _params(kernel_launch_s=-1.0),
          "kernel_launch_s must be non-negative",
      ),
      (
          "bucketing_dispatch_neg",
          lambda: _params(bucketing_dispatch_s=-1.0),
          "bucketing_dispatch_s must be non-negative",
      ),
      (
          "pipeline_step_neg",
          lambda: _params(pipeline_step_s=-1.0),
          "pipeline_step_s must be non-negative",
      ),
      (
          "overlap_penalty_neg",
          lambda: _params(overlap_penalty=-0.1),
          "overlap_penalty must be non-negative",
      ),
      (
          "vload_spread_neg",
          lambda: _params(vload_spread_stream_fraction=-0.1),
          "vload_spread_stream_fraction must be non-negative",
      ),
      (
          "vload_spread_gt_one",
          lambda: _params(vload_spread_stream_fraction=1.1),
          "vload_spread_stream_fraction must be at most 1.0",
      ),
      (
          "vload_thresh_zero",
          lambda: _params(vmem_vload_util_threshold=0.0),
          "vmem_vload_util_threshold must be positive",
      ),
      (
          "vload_thresh_gt_one",
          lambda: _params(vmem_vload_util_threshold=1.1),
          "vmem_vload_util_threshold must be at most 1.0",
      ),
      (
          "contention_neg",
          lambda: _params(vmem_bank_contention_penalty=-0.1),
          "vmem_bank_contention_penalty must be non-negative",
      ),
  )
  def test_invalid_params_raise_value_error(
      self,
      make_params: Callable[[], roofline.RooflineModelParams],
      expected_msg: str,
  ):
    with self.assertRaisesRegex(ValueError, expected_msg):
      make_params()


class RooflineUnitTest(parameterized.TestCase):

  def test_roofline_handles_zero_rows(self):
    gmm_spec = _make_spec(0, with_down=True)
    params = roofline.RooflineModelParams.create()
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
        params=params,
    )
    self.assertEqual(latency_s, params.kernel_launch_s)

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
        params=roofline.RooflineModelParams.create(),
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
        params=roofline.RooflineModelParams.create(),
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
        params=roofline.RooflineModelParams.create(),
    )
    b128 = roofline.estimate_kernel_latency_s(bucket_base=128, **common)
    b256 = roofline.estimate_kernel_latency_s(bucket_base=256, **common)
    self.assertLess(b128, b256)

  def test_roofline_boundary_and_feature_branches(self):
    tpu_info = _tpu_info()
    params = roofline.RooflineModelParams.create()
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
            params=params,
        ),
        params.kernel_launch_s,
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
        params=params,
    )
    self.assertGreater(quad_latency, params.kernel_launch_s)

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
        params=params,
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
        params.kernel_launch_s,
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
          params=roofline.RooflineModelParams.create(),
          num_w_buffers=0,
      )

  def test_roofline_vmem_bank_contention_and_buffer_depth(self):
    tpu_info = _tpu_info()
    default_params = roofline.RooflineModelParams.create()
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
    no_cont = _params(vmem_bank_contention_penalty=0.0)

    # At tiny tile_m=16 with shallow prefetch (3 buffers), VMEM weight-VLOAD
    # contention penalizes HBM weight DMA; at tile_m=64 it drops to zero.
    lat_16_default = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=3,
        params=default_params,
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
        params=default_params,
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
        params=default_params,
        **common,
    )
    lat_16_buf8 = roofline.estimate_kernel_latency_s(
        tile_m=16,
        bucket_base=16,
        w2_matmul_dtype=jnp.dtype(jnp.bfloat16),
        num_w_buffers=8,
        params=default_params,
        **common,
    )
    self.assertLess(lat_16_buf8, lat_16_default)
    self.assertLess(lat_16_default, lat_16_buf2)

    # Contention-depth isolation: with overlap_penalty=0, deeper prefetch (8
    # buffers vs 3) still lowers latency by attenuating VMEM bank contention.
    no_ovl = _params(overlap_penalty=0.0)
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
        params=default_params,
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
    push_only = _params(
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
    self.assertGreater(
        roofline.estimate_kernel_latency_s(
            params=roofline.RooflineModelParams.create(tpu_8i), **common
        ),
        roofline.estimate_kernel_latency_s(
            params=_params(vmem_bank_contention_penalty=0.0), **common
        ),
    )

  def test_roofline_push_rate_handles_casts_and_dequant(self):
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
    push_only = _params(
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

    # 2. Small quant blocks (< mxu_column_size) dequantize w to bf16 before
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
    e4m3_no_global_spec = _make_spec(
        64,
        with_down=False,
        size_k=2048,
        size_n=2048,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=16,
        e4m3_scale=True,
        has_global_scale=False,
    )
    e4m3_spec = _make_spec(
        64,
        with_down=False,
        size_k=2048,
        size_n=2048,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=16,
        e4m3_scale=True,
        has_global_scale=True,
    )
    expected_no_global = 2048 * 2048 * 0.5 + (2048 // 16) * 2048 * 1.0
    expected_e4m3 = expected_no_global + 2048 * 4.0
    self.assertEqual(
        roofline._weight_bytes(e4m3_no_global_spec.w), expected_no_global
    )
    self.assertEqual(roofline._weight_bytes(e4m3_spec.w), expected_e4m3)
    self.assertLess(
        roofline._weight_bytes(e4m3_spec.w), roofline._weight_bytes(f32_spec.w)
    )


if __name__ == "__main__":
  absltest.main()
