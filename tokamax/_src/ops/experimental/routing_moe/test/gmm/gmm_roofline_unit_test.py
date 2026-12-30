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


def _tpu_info(
    chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_7X,
) -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(chip)


def _params(**overrides: float) -> roofline.RooflineModelParams:
  return dataclasses.replace(roofline.RooflineModelParams.create(), **overrides)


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
    w_dtype: jnp.dtype | None = None,
    remote_scatter: bool = False,
    has_bias: bool = False,
    w_q_block_size: int | None = None,
    routed: bool = True,
    prequantized_x: bool = False,
    e4m3_scale: bool = False,
    has_global_scale: bool = False,
) -> gmm_spec_lib.RoutingGmmSpec:
  """Builds a RoutingGmmSpec for roofline unit tests."""
  if with_down:
    size_n = 2 * size_k2
  routed_rows = num_tokens * top_k
  x_quant = None
  if prequantized_x:
    x_quant = spec.SubchannelQuantSpec(
        block_size=size_k,
        is_replicated_scale=True,
        scale_dtype=jnp.dtype(jnp.float32),
    )
  x = spec.ActivationSpec(
      row_size=num_tokens,
      col_size=size_k,
      dtype=jnp.dtype(jnp.float8_e4m3fn if prequantized_x else jnp.bfloat16),
      quant=x_quant,
  )
  resolved_w_dtype = (
      w_dtype
      if w_dtype is not None
      else jnp.dtype(jnp.float8_e4m3fn if quantized else jnp.bfloat16)
  )
  w_kwargs = dict(
      group_size=num_experts // ep_size,
      w_dtype=resolved_w_dtype,
      quantized=quantized,
      w_q_block_size=w_q_block_size,
      e4m3_scale=e4m3_scale,
      has_bias=has_bias,
      has_global_scale=has_global_scale,
  )
  w = _make_weight_spec(size_k, size_n, fused_gate_up=with_down, **w_kwargs)
  w2 = _make_weight_spec(size_n // 2, size_k, **w_kwargs) if with_down else None
  gather = None
  scatter = None
  if routed:
    gather = spec.RoutingSpec(num_indices=routed_rows, remote_axis=None)
    scatter = spec.RoutingSpec(
        num_indices=routed_rows,
        remote_axis=("ep",) if remote_scatter else None,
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


def _estimate(
    gmm_spec: gmm_spec_lib.RoutingGmmSpec,
    *,
    tile_m: int = 16,
    bucket_base: int | None = None,
    tile_k2: int | None = None,
    tile_n: int | None = None,
    matmul_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    w2_matmul_dtype: jax.typing.DTypeLike | None = None,
    acc_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
    params: roofline.RooflineModelParams | None = None,
    num_w_buffers: int = 2,
    out_is_quantized: bool = False,
    prefetched_x: bool = False,
) -> float:
  """Calls `estimate_kernel_latency_s` with sensible defaults for tests."""
  info = _tpu_info() if tpu_info is None else tpu_info
  resolved_k2 = gmm_spec.size_k2 if tile_k2 is None else tile_k2
  resolved_w2_dt = None
  if gmm_spec.w2 is not None:
    resolved_w2_dt = jnp.dtype(
        matmul_dtype if w2_matmul_dtype is None else w2_matmul_dtype
    )
  return roofline.estimate_kernel_latency_s(
      spec=gmm_spec,
      tile_m=tile_m,
      bucket_base=tile_m if bucket_base is None else bucket_base,
      tile_k2=resolved_k2,
      tile_n=gmm_spec.size_out_n if tile_n is None else tile_n,
      matmul_dtype=jnp.dtype(matmul_dtype),
      w2_matmul_dtype=resolved_w2_dt,
      acc_dtype=jnp.dtype(acc_dtype),
      out_dtype=jnp.dtype(out_dtype),
      tpu_info=info,
      params=roofline.RooflineModelParams.create(info)
      if params is None
      else params,
      num_w_buffers=num_w_buffers,
      out_is_quantized=out_is_quantized,
      prefetched_x=prefetched_x,
  )


class RooflineModelParamsTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_create_populates_expected_defaults(self, pass_tpu_info: bool):
    params = roofline.RooflineModelParams.create(
        _tpu_info() if pass_tpu_info else None
    )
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

  @parameterized.parameters(
      ("load_cv", 0.0, "must be positive"),
      ("scattered_dma_bw_efficiency", 0.0, "must be positive"),
      ("mxu_efficiency", -0.1, "must be positive"),
      ("vmem_to_hbm_bw_ratio", 0.0, "must be positive"),
      ("remote_scatter_ici_bw_ratio", 0.0, "must be positive"),
      ("vmem_vload_util_threshold", 0.0, "must be positive"),
      ("vmem_vload_util_threshold", 1.1, "must be at most 1.0"),
      ("vload_spread_stream_fraction", -0.1, "must be non-negative"),
      ("vload_spread_stream_fraction", 1.1, "must be at most 1.0"),
      ("padded_slot_descriptor_s", -1.0, "must be non-negative"),
      ("kernel_launch_s", -1.0, "must be non-negative"),
      ("bucketing_dispatch_s", -1.0, "must be non-negative"),
      ("pipeline_step_s", -1.0, "must be non-negative"),
      ("overlap_penalty", -0.1, "must be non-negative"),
      ("vmem_bank_contention_penalty", -0.1, "must be non-negative"),
  )
  def test_invalid_params_raise_value_error(
      self, field: str, value: float, expected_msg: str
  ):
    with self.assertRaisesRegex(ValueError, f"{field} {expected_msg}"):
      _params(**{field: value})


class RooflineUnitTest(parameterized.TestCase):

  def test_zero_work_and_invalid_buffers(self):
    launch_s = roofline.RooflineModelParams.create().kernel_launch_s
    self.assertEqual(_estimate(_make_spec(0, with_down=True)), launch_s)
    zero_groups = _make_spec(64, num_experts=4, ep_size=8)
    self.assertEqual(
        _estimate(zero_groups, tile_m=32, bucket_base=16), launch_s
    )
    with self.assertRaisesRegex(ValueError, "num_w_buffers must be positive"):
      _estimate(_make_spec(64), num_w_buffers=0)

  def test_k2_slicing_reloads_weights_while_n_slicing_reuses_them(self):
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
        size_k=2048,
        size_n=4096,
        num_experts=4,
        ep_size=1,
        top_k=2,
    )
    fused_untiled = _estimate(fused_spec, tile_m=64, tile_k2=4096)
    fused_sliced = _estimate(fused_spec, tile_m=64, tile_k2=1024)
    single_untiled = _estimate(single_spec, tile_m=64, tile_n=4096)
    single_sliced = _estimate(single_spec, tile_m=64, tile_n=1024)
    self.assertGreater(fused_sliced, fused_untiled)
    self.assertGreater(single_sliced, single_untiled)
    self.assertGreater(
        fused_sliced / fused_untiled, single_sliced / single_untiled
    )

  def test_bucketing_acc_dtype_and_bucket_base_floor(self):
    fused = _make_spec(256, with_down=True, num_experts=64, top_k=4)
    b64 = _estimate(fused, tile_m=256, bucket_base=64, tile_k2=256)
    b128 = _estimate(fused, tile_m=256, bucket_base=128, tile_k2=256)
    b128_f32 = _estimate(
        fused, tile_m=256, bucket_base=128, tile_k2=256, acc_dtype=jnp.float32
    )
    self.assertLess(b64, b128)
    self.assertGreater(b128_f32, b128)

    small_grp = _make_spec(
        32,
        quantized=False,
        size_k=4096,
        size_n=4096,
        num_experts=16,
        ep_size=16,
        top_k=4,
    )
    self.assertLess(
        _estimate(
            small_grp, tile_m=256, bucket_base=128, matmul_dtype=jnp.bfloat16
        ),
        _estimate(
            small_grp, tile_m=256, bucket_base=256, matmul_dtype=jnp.bfloat16
        ),
    )

  def test_feature_and_quadrature_branches(self):
    launch_s = roofline.RooflineModelParams.create().kernel_launch_s
    # High mean load (> 64) exercises quadrature path.
    high_load = _make_spec(2048, num_experts=16, ep_size=4, top_k=4)
    self.assertGreater(
        _estimate(high_load, tile_m=256, bucket_base=128), launch_s
    )

    # Remote scatter ICI > local scatter.
    local = _make_spec(4096, num_experts=64, ep_size=8, top_k=4)
    remote = _make_spec(
        4096, num_experts=64, ep_size=8, top_k=4, remote_scatter=True
    )
    self.assertGreater(
        _estimate(remote, tile_m=256, bucket_base=128),
        _estimate(local, tile_m=256, bucket_base=128),
    )

    # Bias and BlockScaledQuantSpec add weight HBM bytes.
    base = _make_spec(64, quantized=False, w_dtype=jnp.dtype(jnp.float8_e4m3fn))
    bias = _make_spec(
        64, quantized=False, has_bias=True, w_dtype=jnp.dtype(jnp.float8_e4m3fn)
    )
    bs = dataclasses.replace(
        base,
        w=dataclasses.replace(
            base.w,
            quant=spec.BlockScaledQuantSpec(scale_rows=16, decontiguize=False),
        ),
    )
    self.assertGreater(_estimate(bias, tile_m=256), _estimate(base, tile_m=256))
    self.assertGreater(_estimate(bs, tile_m=256), _estimate(base, tile_m=256))

    # prefetched_x lowers latency; quantized output adds scale traffic.
    gather = _make_spec(256, num_experts=16, ep_size=4, top_k=4)
    self.assertLess(
        _estimate(gather, tile_m=256, prefetched_x=True),
        _estimate(gather, tile_m=256, prefetched_x=False),
    )
    self.assertGreater(
        _estimate(gather, tile_m=256, out_is_quantized=True),
        _estimate(gather, tile_m=256, out_is_quantized=False),
    )
    prequant = _make_spec(
        256, num_experts=16, ep_size=4, top_k=4, prequantized_x=True
    )
    self.assertGreater(_estimate(prequant, tile_m=256), launch_s)

  def test_vmem_bank_contention_buffer_depth_and_weight_push_floor(self):
    fp8_spec = _make_spec(
        256,
        with_down=True,
        size_k=4096,
        size_k2=1024,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    no_cont = _params(vmem_bank_contention_penalty=0.0)
    no_ovl = _params(overlap_penalty=0.0)

    # Shallow prefetch at tile_m=16 hits VMEM bank contention; tile_m=64 avoids.
    lat_16 = _estimate(
        fp8_spec, tile_m=16, w2_matmul_dtype=jnp.bfloat16, num_w_buffers=3
    )
    lat_16_nc = _estimate(
        fp8_spec,
        tile_m=16,
        w2_matmul_dtype=jnp.bfloat16,
        num_w_buffers=3,
        params=no_cont,
    )
    lat_64 = _estimate(fp8_spec, tile_m=64, num_w_buffers=3)
    lat_64_nc = _estimate(fp8_spec, tile_m=64, num_w_buffers=3, params=no_cont)
    self.assertGreater(lat_16, lat_16_nc)
    self.assertEqual(lat_64, lat_64_nc)
    self.assertLess(lat_64, lat_16)

    # Deeper prefetch reduces overlap and contention; single buffer serializes.
    lat_buf2 = _estimate(
        fp8_spec, tile_m=16, w2_matmul_dtype=jnp.bfloat16, num_w_buffers=2
    )
    lat_buf8 = _estimate(
        fp8_spec, tile_m=16, w2_matmul_dtype=jnp.bfloat16, num_w_buffers=8
    )
    self.assertLess(lat_buf8, lat_16)
    self.assertLess(lat_16, lat_buf2)
    self.assertLess(
        _estimate(
            fp8_spec,
            tile_m=16,
            w2_matmul_dtype=jnp.bfloat16,
            num_w_buffers=8,
            params=no_ovl,
        ),
        _estimate(
            fp8_spec,
            tile_m=16,
            w2_matmul_dtype=jnp.bfloat16,
            num_w_buffers=3,
            params=no_ovl,
        ),
    )
    lat_buf1 = _estimate(
        fp8_spec, tile_m=16, w2_matmul_dtype=jnp.bfloat16, num_w_buffers=1
    )
    lat_buf1_nc = _estimate(
        fp8_spec,
        tile_m=16,
        w2_matmul_dtype=jnp.bfloat16,
        num_w_buffers=1,
        params=no_cont,
    )
    self.assertGreater(lat_buf1, lat_buf2)
    self.assertEqual(lat_buf1, lat_buf1_nc)

    # Weight-push floor: 4x tile_m=16 re-pushes weights 4x vs 1x tile_m=64.
    single = _make_spec(
        64,
        routed=False,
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
    self.assertGreater(
        _estimate(single, tile_m=16, params=push_only),
        _estimate(single, tile_m=64, params=push_only),
    )

  def test_tpu_8i_asymmetric_contention_and_push_rates(self):
    tpu_8i = _tpu_info(pltpu.ChipVersion.TPU_8I)
    fused_8i = _make_spec(
        256,
        with_down=True,
        prequantized_x=True,
        size_k=8192,
        size_k2=2048,
        num_experts=512,
        ep_size=8,
        top_k=10,
    )
    self.assertGreater(
        _estimate(
            fused_8i,
            tile_m=16,
            w2_matmul_dtype=jnp.bfloat16,
            num_w_buffers=3,
            tpu_info=tpu_8i,
        ),
        _estimate(
            fused_8i,
            tile_m=16,
            w2_matmul_dtype=jnp.bfloat16,
            num_w_buffers=3,
            tpu_info=tpu_8i,
            params=_params(vmem_bank_contention_penalty=0.0),
        ),
    )

    # TPU 8i fp8 @ int4 uses fp8 rate (not bf16 fallback); small quant blocks
    # dequantize to bf16 before matmul.
    push_only = _params(
        pipeline_step_s=0.0,
        padded_slot_descriptor_s=0.0,
        overlap_penalty=0.0,
        vmem_bank_contention_penalty=0.0,
    )
    s_int4 = _make_spec(
        256,
        routed=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_dtype=jnp.dtype(jnp.int4),
    )
    s_fp8 = _make_spec(
        256,
        routed=False,
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    self.assertLessEqual(
        _estimate(s_int4, tile_m=256, tpu_info=tpu_8i, params=push_only),
        _estimate(s_fp8, tile_m=256, tpu_info=tpu_8i, params=push_only),
    )

    small_blk = _make_spec(
        64,
        routed=False,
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
        size_k=4096,
        size_n=4096,
        num_experts=1,
        ep_size=1,
        top_k=1,
        w_q_block_size=512,
    )
    self.assertGreater(
        _estimate(
            small_blk, tile_m=16, matmul_dtype=jnp.bfloat16, params=push_only
        ),
        1.3
        * _estimate(
            large_blk, tile_m=16, matmul_dtype=jnp.bfloat16, params=push_only
        ),
    )

  def test_e4m3_subchannel_weight_bytes_and_global_scale(self):
    common = dict(
        size_k=2048,
        size_n=2048,
        w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        w_q_block_size=16,
    )
    f32_spec = _make_spec(64, e4m3_scale=False, **common)
    e4m3_no_global = _make_spec(
        64, e4m3_scale=True, has_global_scale=False, **common
    )
    e4m3_global = _make_spec(
        64, e4m3_scale=True, has_global_scale=True, **common
    )
    expected_no_global = 2048 * 2048 * 0.5 + (2048 // 16) * 2048 * 1.0
    self.assertEqual(
        roofline._weight_bytes(e4m3_no_global.w), expected_no_global
    )
    self.assertEqual(
        roofline._weight_bytes(e4m3_global.w), expected_no_global + 2048 * 4.0
    )
    self.assertLess(
        roofline._weight_bytes(e4m3_global.w),
        roofline._weight_bytes(f32_spec.w),
    )


if __name__ == "__main__":
  absltest.main()
