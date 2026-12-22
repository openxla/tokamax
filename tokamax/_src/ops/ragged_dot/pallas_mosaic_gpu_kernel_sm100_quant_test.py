# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

import dataclasses
import functools
import os
import re
from typing import cast, override
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp
import pydantic
import qwix
from tokamax._src import gpu_utils
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src import quantization
from tokamax._src.ops.ragged_dot import base
from tokamax._src.ops.ragged_dot import pallas_mosaic_gpu
from tokamax._src.ops.ragged_dot import (
    pallas_mosaic_gpu_kernel_sm100_quant_x8 as sm100_quant_x8,
)
from tokamax._src.ops.ragged_dot import test_base


def silu(x):
  return x * jax.nn.sigmoid(x)


def _pdl_direct_consumer(
    inp: jax.Array, *, wait_pdl: bool, block_m: int = 32, block_n: int = 128
) -> jax.Array:
  """Reads bf16 outputs coherently with an optional PDL wait at entry."""
  rows, cols = inp.shape
  iter_m = pl.cdiv(rows, block_m)
  iter_n = pl.cdiv(cols, block_n)
  layout = plgpu.Layout.TILED(
      plgpu.Tiling(((4, block_n), (block_n // 32,))),
      warp_dims=(-3,),
      lane_dims=(-2,),
      vector_dim=-1,
  )

  def kernel(inp_ref, out_ref):
    if wait_pdl:
      plgpu.griddepcontrol_wait()

    @plgpu.nd_loop((iter_m, iter_n), collective_axes=("cta",))
    def _(loop_info: plgpu.NDLoopInfo):
      mi, ni = loop_info.index
      tile_slice = (pl.ds(mi * block_m, block_m), pl.ds(ni * block_n, block_n))
      loaded = plgpu.load(
          inp_ref.at[tile_slice], layout=layout, optimized=False
      )
      scaled = (loaded.astype(jnp.float32) * 1.5 + 0.125).astype(inp.dtype)
      plgpu.store(out_ref.at[tile_slice], scaled, optimized=False)

  return plgpu.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct(inp.shape, inp.dtype),
      grid=(max(1, min(64, iter_m * iter_n)),),
      grid_names=("cta",),
      kernel_name="pdl_test_consumer",
  )(inp)


_CONFIG = pallas_mosaic_gpu.Config(
    block_m=16,
    block_n=128,
    block_k=128,
    num_stages=2,
    split_k=1,
    persistent=True,
    collective=False,
    grid_minor_dim=pallas_mosaic_gpu.common.MatmulDimension.M,
    grid_tile_width=1,
)


class _Sm100QuantTestBase(test_base.RaggedDotTestBase):
  """Shared base class for SM100 8-bit x int4 quantized ragged dot tests."""

  _quant_a_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn
  _default_block_k: int = 128

  def __init__(self, *args):
    op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()

    def fn(lhs, rhs, *, config=None, **kwargs):
      if config is None:
        config = test_base.test_config.get()
      if config is None:
        config = dataclasses.replace(_CONFIG, block_k=self._default_block_k)

      expect_supported = gpu_utils.is_sm100()
      lhs_ = jax.eval_shape(quantization.as_array_or_qarray, lhs)
      rhs_ = jax.eval_shape(quantization.as_array_or_qarray, rhs)

      tile_k = rhs_.scale_tile_shape[1] if isinstance(rhs_, qwix.QArray) else 0
      config = dataclasses.replace(
          config,
          block_k=min(config.block_k, max(tile_k, 32)),
      )
      if (
          not isinstance(rhs_, qwix.QArray)
          or (rhs_.qtype != jnp.int4)
          or (rhs_.scale_tile_shape[0] != 1)
          or (rhs_.scale_tile_shape[1] % config.block_k != 0)
          or (rhs_.scale_tile_shape[2] != 1)
      ):
        expect_supported = False

      if isinstance(lhs_, qwix.QArray) and lhs_.qtype != self._quant_a_dtype:
        expect_supported = False
      if (
          self._quant_a_dtype == jnp.int8
          and not gpu_utils.has_tcgen05_int8_support()
      ):
        expect_supported = False

      if expect_supported:
        return op.replace(config=config)(lhs, rhs, **kwargs)

      with self.assertRaises(NotImplementedError) as e:
        _ = op.replace(config=config)(lhs, rhs, **kwargs)
      self.skipTest(f"Test not supported: {e.exception}")

    super().__init__(*args, dot_fn=fn)

  def setUp(self):
    if jax.default_backend() == "tpu":
      self.skipTest("Not supported on TPUs.")
    if not gpu_utils.is_sm100():
      self.skipTest("Not supported on non-sm100 GPUs.")
    super().setUp()

  @override
  def _test_quantized(
      self,
      a_dtype,
      b_dtype,
      a_tile_shape,
      b_tile_shape,
      use_as_qarray,
      activation=None,
      task=(8, 512, 256, 512),
  ):
    self.skipTest("Not supported.")

  @override
  def _test_preferred_element_type(self, out_type):
    self.skipTest("Not supported.")

  @override
  def _test_vjp(self, num_groups, m, k, n, activation=None):
    self.skipTest("Not supported.")

  @override
  def _test_bench(self, spec):
    self.skipTest("Not supported.")

  @override
  def _test_simple(self, dtype):
    self.skipTest("Not supported.")

  @override
  def test_padded(self):
    num_groups, m, k, n = 8, 1024, 128, 256
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        random_groups=True,
        use_as_qarray=True,
        quant_a_dtype=self._quant_a_dtype,
        a_tile_shape=(1, 128),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 128, 1),
    )
    expected = test_base.ref(a, b, group_sizes)
    actual = self._dot_fn(a, b, group_sizes=group_sizes, activation=None)
    count = sum(group_sizes)
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.01, rtol=0.005
    )

  @override
  def test_group_sizes(self):
    num_groups, m, k, n = 8, 1024, 128, 256
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        random_groups=False,
        use_as_qarray=True,
        quant_a_dtype=self._quant_a_dtype,
        a_tile_shape=(1, 128),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 128, 1),
    )
    expected = test_base.ref(a, b, group_sizes=group_sizes)
    group_sizes = base.GroupSizes(group_sizes, (1,) * num_groups)
    actual = self._dot_fn(a, b, group_sizes=group_sizes, activation=None)
    chex.assert_trees_all_close(actual, expected, atol=0.01, rtol=0.005)

  @override
  def test_zero_group_sizes(self):
    num_groups, m, k, n = 8, 1024, 512, 256
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        random_groups=True,
        use_as_qarray=True,
        quant_a_dtype=self._quant_a_dtype,
        a_tile_shape=(1, 256),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 256, 1),
    )

    for i in range(2**num_groups):
      group_sizes_ = jnp.where(jnp.unpackbits(jnp.uint8(i)), group_sizes, 0)
      with self.subTest(f"group_sizes={group_sizes_.tolist()}"):
        expected = test_base.ref(a, b, group_sizes_)
        actual = self._dot_fn(a, b, group_sizes=group_sizes_, activation=None)
        count = sum(group_sizes_)
        chex.assert_trees_all_close(
            actual[:count], expected[:count], atol=0.01, rtol=0.005
        )


class PallasMosaicGpuKernelSm100FP8QuantTest(_Sm100QuantTestBase):
  """Tests for Pallas Mosaic GPU kernel with fp8xi4 quantization."""

  _quant_a_dtype = jnp.float8_e4m3fn
  _default_block_k = 128

  @parameterized.product(
      subchannels=(512, 256, 128),
      use_as_qarray=(True, False),
      activation=(None, test_base.relu, jax.nn.tanh),
      task=(
          (8, 512, 512, 512),
          (16, 1024, 1024, 1024),
          (16, 2048, 1024, 1024),
      ),
      block_m=(16, 32),
      block_k=(512, 256, 128),
  )
  def test_wi4_afp8_quantized(
      self, subchannels, use_as_qarray, activation, task, block_m, block_k
  ):
    if subchannels < block_k:
      self.skipTest("subchannels < block_k")
    config = dataclasses.replace(_CONFIG, block_m=block_m, block_k=block_k)
    with test_base.ConfigManager(config):
      test_base.RaggedDotTestBase._test_quantized(
          self,
          "float8_e4m3fn",
          "int4",
          (1, subchannels),
          (1, subchannels, 1),
          use_as_qarray,
          activation,
          task,
      )

  def _dequant(self, qarray: qwix.QArray, subchannel: int) -> jax.Array:
    q = qarray.qvalue.astype(jnp.float32)
    s = jnp.repeat(qarray.scale.astype(jnp.float32), subchannel, axis=1)
    return q * s

  @parameterized.product(
      block_k=(128,), activation=(None, test_base.relu, silu)
  )
  def test_epilogue_quant(self, block_k, activation):
    num_groups, m, k, n = 8, 512, 256, 512
    sub = 128
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    config = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=block_k,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=sub,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, jnp.asarray(group_sizes), jnp.bfloat16, config, activation
    )
    self.assertIsInstance(out, qwix.QArray)
    self.assertEqual(out.qvalue.dtype, jnp.float8_e4m3fn)
    actual = self._dequant(out, sub)
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.06, rtol=0.1
    )
    out2 = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, jnp.asarray(group_sizes), jnp.bfloat16, config, activation
    )
    self.assertIsInstance(out2, qwix.QArray)
    chex.assert_trees_all_equal(out.qvalue, out2.qvalue)
    chex.assert_trees_all_equal(out.scale, out2.scale)

  # A weight subchannel of 2x the activation subchannel gives the same scale
  # shape as the packed [scale | x_sum] layout. The `float32` case checks that a
  # plain float32-scale lhs outside the 2x shape takes the plain branch.
  @parameterized.product(
      case=(
          (128, 256, jnp.bfloat16),
          (128, 512, jnp.bfloat16),
          (256, 512, jnp.bfloat16),
          (128, 512, jnp.float32),
      ),
      block_k=(128,),
      activation=(None, test_base.relu),
  )
  def test_relaxed_activation_subchannel(self, case, block_k, activation):
    a_subchannel, weight_subchannel, dtype = case
    num_groups, m, k, n = 8, 512, 512, 512
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        dtype,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, a_subchannel),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, weight_subchannel, 1),
    )
    config = dataclasses.replace(
        _CONFIG, block_m=16, block_n=128, block_k=block_k
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, jnp.asarray(group_sizes), jnp.bfloat16, config, activation
    )
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        out[:count], expected[:count], atol=0.01, rtol=0.005
    )

  @parameterized.named_parameters(
      dict(testcase_name="odd_num_k_iters_1", num_k_iters=1),
      dict(testcase_name="odd_num_k_iters_3", num_k_iters=3),
      dict(testcase_name="even_num_k_iters_4", num_k_iters=4),
      dict(testcase_name="odd_num_k_iters_5", num_k_iters=5),
      dict(testcase_name="odd_num_k_iters_7", num_k_iters=7),
  )
  def test_multiple_tiles_per_sm(self, num_k_iters):
    # m < 8192 selects the decode warpgroup config. Each SM runs at least four
    # tiles and 20 k iterations, twice the 10 data stages that `_compute_stages`
    # gives this config, so every barrier slot is reused across tiles.
    block_m, block_n, block_k = 16, 128, 256
    num_groups, m = 16, 1024
    num_sms = jax.devices()[0].core_count
    tiles_per_sm = max(4, (19 + num_k_iters) // num_k_iters)
    n = block_n * (tiles_per_sm * num_sms // (m // block_m) + 1)
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        num_k_iters * block_k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, block_k),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, block_k, 1),
    )
    config = dataclasses.replace(
        _CONFIG, block_m=block_m, block_n=block_n, block_k=block_k
    )
    actual = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, jnp.asarray(group_sizes), jnp.bfloat16, config, None
    )
    expected = test_base.ref(a, b, group_sizes)
    chex.assert_trees_all_close(actual, expected, atol=0.01, rtol=0.005)

  @parameterized.product(
      m=(512, 8192),
      collective=(False, True),
      dequant_warpgroups=(1, 2),
  )
  def test_dequant_warpgroups(self, m, collective, dequant_warpgroups):
    # Both layouts issue the same MMAs in the same order, so every explicit
    # layout must match the default for `m` bit for bit. 256 routed rows in an
    # `m = 8192` buffer is a padded decode batch. `block_m=32` with
    # `collective=True` covers `cluster_block_m = 64`.
    num_groups, k, n = 8, 1024, 512
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, 512),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 512, 1),
    )
    group_sizes = jnp.array((34, 26, 27, 32, 31, 32, 33, 41), jnp.int32)
    count = int(group_sizes.sum())
    config = dataclasses.replace(
        _CONFIG,
        block_m=32 if collective else 16,
        block_k=512,
        collective=collective,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
    expected = kernel(
        a, b, group_sizes, jnp.bfloat16, config, test_base.relu
    )
    actual = kernel(
        a,
        b,
        group_sizes,
        jnp.bfloat16,
        dataclasses.replace(config, dequant_warpgroups=dequant_warpgroups),
        test_base.relu,
    )
    chex.assert_trees_all_equal(actual[:count], expected[:count])
    reference = test_base.ref(a, b, group_sizes, test_base.relu)
    chex.assert_trees_all_close(
        actual[:count], reference[:count], atol=0.01, rtol=0.005
    )

  @parameterized.product(
      block_m_and_coll=((32, False), (32, True), (48, True)),
      store_warpgroups=(1, 2),
  )
  def test_store_warpgroups(self, block_m_and_coll, store_warpgroups):
    block_m, collective = block_m_and_coll
    block_k, block_n = 512, 128
    # Size `n` and `k` so every CTA/cluster runs >= 2 tiles (`local_index > 0`,
    # exercising `wait_smem_to_gmem(0, wait_read_only=True)`) and > 4 K-iters
    # (`global_ki >= max(scale_stages, acc_stages)`, exercising multi-arrival
    # `xws_consumed_barrier` and `acc_consumed_barrier` waits).
    num_groups, m, k = 8, 1024, 5 * block_k
    num_sms = jax.devices()[0].core_count
    cluster_size = 2 if collective else 1
    num_clusters = num_sms // cluster_size
    cluster_block_n = block_n * cluster_size
    n_tiles = max(4, (2 * num_clusters + num_groups - 1) // num_groups)
    n = cluster_block_n * n_tiles
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, block_k),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, block_k, 1),
    )
    group_sizes = jnp.array((34, 26, 27, 72, 31, 32, 33, 41), jnp.int32)
    count = int(group_sizes.sum())
    base_cfg = dataclasses.replace(
        _CONFIG,
        block_m=block_m,
        block_k=block_k,
        collective=collective,
        dequant_warpgroups=1,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
    expected = kernel(
        a,
        b,
        group_sizes,
        jnp.bfloat16,
        base_cfg,
        silu,
    )
    actual = kernel(
        a,
        b,
        group_sizes,
        jnp.bfloat16,
        dataclasses.replace(base_cfg, store_warpgroups=store_warpgroups),
        silu,
    )
    chex.assert_trees_all_equal(actual[:count], expected[:count])
    reference = test_base.ref(a, b, group_sizes, silu)
    chex.assert_trees_all_close(
        actual[:count], reference[:count], atol=0.01, rtol=0.005
    )

  @parameterized.parameters(jnp.int8, jnp.float8_e4m3fn)
  def test_sm100_quant_autotuning_configs_tcgen05_alignment(self, lhs_qtype):
    a, b, group_sizes = self._create_inputs(
        num_groups=8,
        m=1024,
        k=1024,
        n=512,
        dtype=jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=lhs_qtype,
        a_tile_shape=(1, 512),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 512, 1),
    )
    op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()
    ba = op.bind(a, b, group_sizes=group_sizes)
    configs = op._get_sm100_autotuning_configs(ba)
    self.assertNotEmpty(configs)
    align_scale = 2 if lhs_qtype == jnp.int8 else 1
    for c in configs:
      self.assertEqual(
          c.block_m % ((16 if c.collective else 8) * align_scale), 0
      )
    pairs = {(c.block_m, c.collective) for c in configs}
    if lhs_qtype == jnp.int8:
      self.assertNotIn((48, True), pairs)
      self.assertNotIn((8, False), pairs)
    else:
      self.assertIn((48, True), pairs)
      self.assertNotIn((8, True), pairs)

  def test_pdl_cache_key_isolation_and_disk_cache_reuse(self):
    base_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()
    device_kind = jax.devices()[0].device_kind
    base_cache = base_op.get_autotuning_cache(device_kind)
    for flagged_op in (
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
            int4_to_fp8_offline_permute=True
        ),
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(pdl_weight_prefetch=True),
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(pdl_launch_dependents=True),
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
            int4_to_fp8_offline_permute=True,
            pdl_weight_prefetch=True,
            pdl_launch_dependents=True,
        ),
    ):
      self.assertNotEqual(flagged_op._cache_key_op(), base_op._cache_key_op())
      flagged_cache = flagged_op.get_autotuning_cache(device_kind)
      self.assertIsNot(flagged_cache, base_cache)
      self.assertEqual(set(flagged_cache.keys()), set(base_cache.keys()))

    dual_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        config=_CONFIG,
        alt_config=_CONFIG,
        alt_wave_costs_ns=(1000, 4000, 1200, 3000),
    )
    self.assertNotEqual(dual_op._cache_key_op(), base_op._cache_key_op())
    self.assertFalse(dual_op._use_on_disk_autotuning_cache)
    self.assertEmpty(dual_op.get_autotuning_cache(device_kind))

  @parameterized.parameters(False, True)
  def test_pdl_warpgroup_barrier_and_wait_precede_launch_dependents_in_ptx(
      self, collective: bool
  ):
    num_groups, m, k, n = 8, 512, 384, 512
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, 128),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 128, 1),
    )
    gs = jnp.array((34, 26, 27, 72, 31, 32, 33, 41), jnp.int32)
    count = int(gs.sum())
    config = dataclasses.replace(
        _CONFIG,
        block_m=32 if collective else 16,
        block_n=128,
        block_k=128,
        collective=collective,
    )
    jit_pdl = jax.jit(
        functools.partial(
            sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel,
            out_dtype=jnp.bfloat16,
            config=config,
            activation=None,
            pdl_weight_prefetch=True,
            pdl_launch_dependents=True,
        )
    )
    expected = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, gs, jnp.bfloat16, config, None
    )
    dump_dir = self.create_tempdir().full_path
    with (
        self._precomputed_group_info(),
        mock.patch.dict(os.environ, {"MOSAIC_GPU_DUMP_TO": dump_dir}),
    ):
      compiled = jit_pdl.lower(a, b, gs).compile()
      actual = jax.block_until_ready(compiled(a, b, gs))
    chex.assert_trees_all_equal(actual[:count], expected[:count])

    ptx_files = sorted(
        f
        for f in os.listdir(dump_dir)
        if "ragged_dot_fp8_quant_sm100" in f and f.endswith(".ptx")
    )
    self.assertNotEmpty(ptx_files)
    with open(os.path.join(dump_dir, ptx_files[-1]), encoding="utf-8") as f:
      ptx = f.read()
    stripped = re.sub(r"//[^\n]*", "", ptx)
    stripped = re.sub(r"^\s*\.loc\b[^\n]*$", "", stripped, flags=re.MULTILINE)
    self.assertRegex(
        stripped,
        r"bar\.sync\s+[^;]+,\s*128;\s*"
        r"griddepcontrol\.wait;\s*griddepcontrol\.launch_dependents;",
    )

  @parameterized.product(
      collective=(False, True),
      pdl_weight_prefetch=(False, True),
  )
  def test_pdl_launch_dependents_producer_consumer_chain(
      self, collective: bool, pdl_weight_prefetch: bool
  ):
    num_groups, m, k, n = 8, 1024, 512, 1024
    sub = 256
    a, w, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        random_groups=True,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    config = dataclasses.replace(
        _CONFIG,
        block_m=32 if collective else 16,
        block_k=sub,
        collective=collective,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel

    def run_chain(a_in, w_in, enable_pdl: bool):
      dot_out = kernel(
          a_in,
          w_in,
          group_sizes,
          jnp.bfloat16,
          config,
          silu,
          pdl_weight_prefetch=pdl_weight_prefetch and enable_pdl,
          pdl_launch_dependents=enable_pdl,
      )
      return _pdl_direct_consumer(cast(jax.Array, dot_out), wait_pdl=enable_pdl)

    count = int(group_sizes.sum())
    with self._precomputed_group_info():
      chain_pdl = jax.jit(functools.partial(run_chain, enable_pdl=True))
      chain_ref = jax.jit(functools.partial(run_chain, enable_pdl=False))
      for shift in range(4):
        a_i = dataclasses.replace(a, qvalue=jnp.roll(a.qvalue, shift, axis=0))
        chex.assert_trees_all_equal(
            chain_pdl(a_i, w)[:count], chain_ref(a_i, w)[:count]
        )

  def test_pdl_launch_dependents_unfused_activation_raises(self):
    a, b, group_sizes = self._create_inputs(
        8,
        512,
        256,
        512,
        jnp.bfloat16,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, 256),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 256, 1),
    )
    with self.assertRaisesRegex(NotImplementedError, "return_residuals"):
      pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(pdl_launch_dependents=True)(
          a, b, group_sizes=group_sizes, activation=silu, return_residuals=True
      )

  def _precomputed_group_info(self):
    """Makes group info a constant, as if an earlier kernel had computed it."""
    group_info_cls = pallas_mosaic_gpu.common.GroupInfo
    create_aligned = group_info_cls.create_aligned

    def create(*args, **kwargs):
      with jax.ensure_compile_time_eval():
        info = create_aligned(*args, **kwargs)
        return group_info_cls(
            *dataclasses.astuple(info),
            precomputed_num_non_empty_blocks=info.num_non_empty_blocks,
        )

    return mock.patch.object(group_info_cls, "create_aligned", create)

  @parameterized.parameters(False, True)
  def test_pdl_weight_prefetch(self, collective):
    num_groups, m, k, n = 8, 1024, 512, 2048
    sub = 256
    kwargs = dict(
        random_groups=True,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    a, w1, group_sizes = self._create_inputs(
        num_groups, m, k, n, jnp.bfloat16, **kwargs
    )
    _, w2, _ = self._create_inputs(num_groups, m, n, k, jnp.bfloat16, **kwargs)
    config = dataclasses.replace(
        _CONFIG,
        block_m=32 if collective else 16,
        block_k=sub,
        collective=collective,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel

    def chain(a, w1, w2, pdl):
      h = kernel(a, w1, group_sizes, jnp.bfloat16, config, test_base.relu)
      # `lhs` of the second kernel is written by the kernel right before it.
      h = qwix.quantize(
          cast(jax.Array, h), jnp.float8_e4m3fn, tiled_axes={0: 1, 1: sub}
      )
      return kernel(
          h, w2, group_sizes, jnp.bfloat16, config, pdl_weight_prefetch=pdl
      )

    count = int(group_sizes.sum())
    with self._precomputed_group_info():
      chain_pdl = jax.jit(functools.partial(chain, pdl=True))
      chain_ref = jax.jit(functools.partial(chain, pdl=False))
      for shift in range(8):
        # New data in every call: a read of stale `lhs` shows up as a mismatch.
        a_i = dataclasses.replace(a, qvalue=jnp.roll(a.qvalue, shift, axis=0))
        chex.assert_trees_all_equal(
            chain_pdl(a_i, w1, w2)[:count], chain_ref(a_i, w1, w2)[:count]
        )

  def test_pdl_weight_prefetch_needs_precomputed_group_info(self):
    a, b, group_sizes = self._create_inputs(
        8,
        512,
        256,
        512,
        jnp.bfloat16,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, 256),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 256, 1),
    )
    config = dataclasses.replace(_CONFIG, block_k=256)
    with self.assertRaisesRegex(NotImplementedError, "group info"):
      sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
          a, b, group_sizes, jnp.bfloat16, config, pdl_weight_prefetch=True
      )

  def _offline_permute_inputs(self, m=512):
    num_groups, k, n = 8, 1024, 512
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, 512),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, 512, 1),
    )
    b_permuted = dataclasses.replace(
        b, qvalue=mgpu_lib.apply_int4_to_fp8_offline_permute(b.qvalue, axis=1)
    )
    return a, b, b_permuted, jnp.asarray(group_sizes)

  @parameterized.named_parameters(
      dict(testcase_name="decode"),
      dict(testcase_name="decode_silu", activation=silu),
      # Uneven and empty groups, so tiles straddle group boundaries.
      dict(testcase_name="ragged", group_sizes=(0, 130, 0, 200, 0, 98, 84, 0)),
      # m >= 8192 selects the prefill warpgroup config.
      dict(testcase_name="prefill_collective", m=8192, collective=True),
  )
  def test_int4_to_fp8_offline_permute_kernel(
      self, m=512, group_sizes=None, activation=None, collective=False
  ):
    a, b, b_permuted, default_group_sizes = self._offline_permute_inputs(m)
    if group_sizes is None:
      group_sizes = default_group_sizes
    else:
      group_sizes = jnp.array(group_sizes, jnp.int32)
    config = dataclasses.replace(
        _CONFIG, block_m=32 if collective else 16, collective=collective
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
    expected = kernel(a, b, group_sizes, jnp.bfloat16, config, activation)
    actual = kernel(
        a,
        b_permuted,
        group_sizes,
        jnp.bfloat16,
        config,
        activation,
        int4_to_fp8_offline_permute=True,
    )
    chex.assert_trees_all_equal(actual, expected)
    # Negative control: permuted weights without the flag must differ.
    wrong = kernel(a, b_permuted, group_sizes, jnp.bfloat16, config, activation)
    self.assertFalse(
        bool(jnp.array_equal(cast(jax.Array, wrong), cast(jax.Array, expected)))
    )

  def _packed_fp8_int4_inputs(self, m, k, n, num_groups=12, packed_f32=True):
    x_key, w_key = jax.random.split(jax.random.key(0))
    x_dtype = jnp.float32 if packed_f32 else jnp.bfloat16
    x = qwix.quantize(
        jax.random.normal(x_key, (m, k), x_dtype),
        jnp.float8_e4m3fn,
        tiled_axes={0: 1, 1: 512},
    )
    if packed_f32:
      x_sum = x.qvalue.astype(jnp.float32).reshape(m, -1, 512).sum(-1)
      x = dataclasses.replace(
          x, scale=jnp.concatenate((x.scale, x_sum), axis=1)
      )
    w = qwix.quantize(
        jax.random.normal(w_key, (num_groups, k, n), jnp.bfloat16),
        jnp.int4,
        tiled_axes={0: 1, 1: 512, 2: 1},
    )
    w = dataclasses.replace(
        w, qvalue=mgpu_lib.apply_int4_to_fp8_offline_permute(w.qvalue, axis=1)
    )
    return x, w

  @parameterized.named_parameters(
      dict(
          testcase_name="ffi_m64_d1_s1",
          k=2560,
          n=10240,
          block_m=32,
          deq=1,
          store=None,
          collective=True,
          grid="N",
          width=2,
      ),
      dict(
          testcase_name="ffi_m96_d1_s2",
          k=2560,
          n=10240,
          block_m=48,
          deq=1,
          store=2,
          collective=True,
          grid="M",
          width=1,
      ),
      dict(
          testcase_name="ffi_m128_d1_s2",
          k=2560,
          n=10240,
          block_m=64,
          deq=1,
          store=2,
          collective=True,
          grid="M",
          width=1,
      ),
      dict(
          testcase_name="ffo_m64_d2_s1",
          k=10240,
          n=2560,
          block_m=32,
          deq=2,
          store=None,
          collective=True,
          grid="N",
          width=2,
      ),
      dict(
          testcase_name="ffo_m96_d1_s1",
          k=10240,
          n=2560,
          block_m=48,
          deq=1,
          store=None,
          collective=True,
          grid="M",
          width=1,
      ),
      dict(
          testcase_name="ffo_m128_d1_s2",
          k=10240,
          n=2560,
          block_m=64,
          deq=1,
          store=2,
          collective=True,
          grid="M",
          width=1,
      ),
      dict(
          testcase_name="bf16_scale_non_collective_m64",
          k=1024,
          n=1024,
          block_m=64,
          deq=1,
          store=None,
          collective=False,
          grid="M",
          width=1,
          packed_f32=False,
      ),
  )
  def test_wide_tile_block_k512_bitwise_matches_32_rows(
      self,
      k,
      n,
      block_m,
      deq,
      store,
      collective,
      grid,
      width,
      packed_f32=True,
  ):
    sizes = (0, 1, 63, 64, 65, 95, 96, 97, 127, 128, 129, 205)
    count = sum(sizes)
    x, w = self._packed_fp8_int4_inputs(
        m=2048, k=k, n=n, num_groups=len(sizes), packed_f32=packed_f32
    )
    group_sizes = jnp.array(sizes, jnp.int32)
    # 32-row collective tile stays on the unchunked store path.
    control = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_k=512,
        collective=True,
        persistent=False,
        dequant_warpgroups=1,
    )
    config = dataclasses.replace(
        control,
        block_m=block_m,
        collective=collective,
        dequant_warpgroups=deq,
        store_warpgroups=store,
        grid_minor_dim=pallas_mosaic_gpu.common.MatmulDimension[grid],
        grid_tile_width=width,
    )
    is_ffi = n > k
    activation = silu if is_ffi else None
    kernel = functools.partial(
        sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel,
        int4_to_fp8_offline_permute=True,
    )
    with self._precomputed_group_info():
      expected = kernel(x, w, group_sizes, jnp.bfloat16, control, activation)
      actual = kernel(
          x,
          w,
          group_sizes,
          jnp.bfloat16,
          config,
          activation,
          pdl_launch_dependents=is_ffi,
          pdl_weight_prefetch=(k > n),
      )
    expected = cast(jax.Array, expected)[:count]
    actual = cast(jax.Array, actual)[:count]
    self.assertTrue(jnp.all(jnp.isfinite(expected)))
    self.assertTrue(jnp.any(expected != 0))
    chex.assert_trees_all_equal(
        actual.view(jnp.uint16), expected.view(jnp.uint16)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="ffi_96_64",
          k=2560,
          n=10240,
          alt_block_m=32,
          alt_deq=2,
          alt_store=None,
          alt_grid="N",
          alt_width=2,
          costs=(7356, 4142, 8210, 3364),
      ),
      dict(
          testcase_name="ffo_96_64",
          k=10240,
          n=2560,
          alt_block_m=32,
          alt_deq=2,
          alt_store=None,
          alt_grid="N",
          alt_width=2,
          costs=(7937, 14125, 10127, 10013),
      ),
      dict(
          testcase_name="ffi_96_128",
          k=2560,
          n=10240,
          alt_block_m=64,
          alt_deq=1,
          alt_store=2,
          alt_grid="M",
          alt_width=1,
          costs=(7356, 4142, 6307, 5104),
      ),
      dict(
          testcase_name="ffo_96_128",
          k=10240,
          n=2560,
          alt_block_m=64,
          alt_deq=1,
          alt_store=2,
          alt_grid="M",
          alt_width=1,
          costs=(7937, 14125, 4299, 17501),
      ),
  )
  def test_dual_tile_bitwise_and_single_kernel(
      self,
      k,
      n,
      alt_block_m,
      alt_deq,
      alt_store,
      alt_grid,
      alt_width,
      costs,
  ):
    m = 4096
    x, w = self._packed_fp8_int4_inputs(m=m, k=k, n=n, num_groups=12)
    common = pallas_mosaic_gpu.common
    pri_cfg = dataclasses.replace(
        _CONFIG,
        block_m=48,
        block_k=512,
        collective=True,
        persistent=False,
        dequant_warpgroups=1,
        store_warpgroups=2,
        grid_minor_dim=common.MatmulDimension.M,
        grid_tile_width=1,
    )
    alt_cfg = dataclasses.replace(
        pri_cfg,
        block_m=alt_block_m,
        dequant_warpgroups=alt_deq,
        store_warpgroups=alt_store,
        grid_minor_dim=common.MatmulDimension[alt_grid],
        grid_tile_width=alt_width,
    )
    is_ffi = n > k
    activation = silu if is_ffi else None
    ref_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        config=pri_cfg, int4_to_fp8_offline_permute=True
    )
    dual_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        config=pri_cfg,
        alt_config=alt_cfg,
        alt_wave_costs_ns=costs,
        int4_to_fp8_offline_permute=True,
        pdl_launch_dependents=is_ffi,
        pdl_weight_prefetch=not is_ffi,
    )
    group_info_cls = common.GroupInfo
    orig_create = group_info_cls.create_aligned

    def create_dynamic(*args, **kwargs):
      info = orig_create(*args, **kwargs)
      return group_info_cls(
          *dataclasses.astuple(info),
          precomputed_num_non_empty_blocks=info.num_non_empty_blocks,
      )

    distributions = {
        "all_empty": (0,) * 12,
        "all_le_64": (48,) * 12,
        "all_65_96": (80,) * 12,
        "all_97_128": (112,) * 12,
        "mixed_unaligned": (0, 1, 63, 64, 65, 95, 96, 97, 127, 128, 129, 205),
        "heavy_skew": (
            260, 240, 210, 225, 250, 200, 195, 230, 215, 205, 190, 220
        ),
    }
    with mock.patch.object(group_info_cls, "create_aligned", create_dynamic):
      ref_fn = jax.jit(
          lambda x_, w_, gs: ref_op(
              x_, w_, group_sizes=gs, activation=activation
          )
      )
      dual_fn = jax.jit(
          lambda x_, w_, gs: dual_op(
              x_, w_, group_sizes=gs, activation=activation
          )
      )
      sample_gs = jnp.array(distributions["mixed_unaligned"], jnp.int32)
      hlo = dual_fn.lower(x, w, sample_gs).compile().as_text() or ""
      self.assertNotIn(" conditional(", hlo)
      self.assertIn(f"_dual_96_{alt_block_m * 2}", hlo)
      for name, sizes in distributions.items():
        with self.subTest(distribution=name):
          gs = jnp.array(sizes, jnp.int32)
          count = sum(sizes)
          actual = cast(jax.Array, dual_fn(x, w, gs))
          if count == 0:
            jax.block_until_ready(actual)
            continue
          expected = cast(jax.Array, ref_fn(x, w, gs))[:count]
          chex.assert_trees_all_equal(
              actual[:count].view(jnp.uint16), expected.view(jnp.uint16)
          )

  def test_dual_tile_validation_errors(self):
    x, w = self._packed_fp8_int4_inputs(m=512, k=1024, n=1024, num_groups=4)
    gs = jnp.array((64, 64, 64, 64), jnp.int32)
    pri = dataclasses.replace(
        _CONFIG,
        block_m=48,
        block_k=512,
        collective=True,
        dequant_warpgroups=1,
        store_warpgroups=2,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
    with self.assertRaisesRegex(ValueError, "set together"):
      kernel(x, w, gs, jnp.bfloat16, pri, alt_config=pri)
    with self.assertRaisesRegex(ValueError, "non-negative ints"):
      kernel(
          x,
          w,
          gs,
          jnp.bfloat16,
          pri,
          alt_config=pri,
          alt_wave_costs_ns=(1, -1, 1, 1),
      )
    with self.assertRaisesRegex(ValueError, "block_k"):
      kernel(
          x,
          w,
          gs,
          jnp.bfloat16,
          pri,
          alt_config=dataclasses.replace(pri, block_k=256),
          alt_wave_costs_ns=(1, 1, 1, 1),
      )
    with self.assertRaisesRegex(ValueError, "total warpgroups"):
      kernel(
          x,
          w,
          gs,
          jnp.bfloat16,
          pri,
          alt_config=dataclasses.replace(pri, store_warpgroups=None),
          alt_wave_costs_ns=(1, 1, 1, 1),
      )
    with self.assertRaisesRegex(ValueError, "collective"):
      kernel(
          x,
          w,
          gs,
          jnp.bfloat16,
          pri,
          alt_config=dataclasses.replace(pri, collective=False),
          alt_wave_costs_ns=(1, 1, 1, 1),
      )
    pri_1s = dataclasses.replace(pri, store_warpgroups=1)
    epq = dataclasses.replace(
        pri_1s,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=128,
    )
    for cfg, alt_cfg in ((epq, pri_1s), (pri_1s, epq)):
      with self.assertRaisesRegex(
          NotImplementedError, "fused output quantization"
      ):
        kernel(
            x,
            w,
            gs,
            jnp.bfloat16,
            cfg,
            alt_config=alt_cfg,
            alt_wave_costs_ns=(1, 1, 1, 1),
        )
    with self.assertRaisesRegex(ValueError, "explicit `config`"):
      pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          alt_config=pri, alt_wave_costs_ns=(1, 1, 1, 1)
      )(x, w, group_sizes=gs)
    with self.assertRaisesRegex(NotImplementedError, "alt_config"):
      pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          config=pri, alt_config=pri, alt_wave_costs_ns=(1, 1, 1, 1)
      )(jnp.ones((512, 1024), jnp.bfloat16), w, group_sizes=gs)

  @parameterized.named_parameters(
      dict(
          testcase_name="ffi_96_64",
          k=2560,
          n=10240,
          alt_block_m=32,
          alt_deq=2,
          alt_store=None,
          alt_grid="N",
          alt_width=2,
          costs=(7356, 4142, 8210, 3364),
          pri_sizes=(80,) * 12,
          alt_sizes=(48,) * 12,
      ),
      dict(
          testcase_name="ffo_96_128",
          k=10240,
          n=2560,
          alt_block_m=64,
          alt_deq=1,
          alt_store=2,
          alt_grid="M",
          alt_width=1,
          costs=(7937, 14125, 4299, 17501),
          pri_sizes=(80,) * 12,
          alt_sizes=(112,) * 12,
      ),
  )
  def test_dual_tile_alt_branch_executes(
      self,
      k,
      n,
      alt_block_m,
      alt_deq,
      alt_store,
      alt_grid,
      alt_width,
      costs,
      pri_sizes,
      alt_sizes,
  ):
    m, num_groups = 4096, 12
    x, w = self._packed_fp8_int4_inputs(m=m, k=k, n=n, num_groups=num_groups)
    w_shifted = dataclasses.replace(
        w,
        qvalue=jnp.roll(w.qvalue, -1, axis=0),
        scale=jnp.roll(w.scale, -1, axis=0),
    )
    common = pallas_mosaic_gpu.common
    pri_cfg = dataclasses.replace(
        _CONFIG,
        block_m=48,
        block_k=512,
        collective=True,
        persistent=False,
        dequant_warpgroups=1,
        store_warpgroups=2,
        grid_minor_dim=common.MatmulDimension.M,
        grid_tile_width=1,
    )
    alt_cfg = dataclasses.replace(
        pri_cfg,
        block_m=alt_block_m,
        dequant_warpgroups=alt_deq,
        store_warpgroups=alt_store,
        grid_minor_dim=common.MatmulDimension[alt_grid],
        grid_tile_width=alt_width,
    )
    activation = silu if n > k else None
    ref_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        config=pri_cfg, int4_to_fp8_offline_permute=True
    )
    dual_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        config=pri_cfg,
        alt_config=alt_cfg,
        alt_wave_costs_ns=costs,
        int4_to_fp8_offline_permute=True,
    )
    alt_cbm = alt_block_m * 2
    group_info_cls = common.GroupInfo
    orig_create = group_info_cls.create_aligned

    def create_with_alt_sentinel(group_sizes, tile, *args, **kwargs):
      info = orig_create(group_sizes, tile, *args, **kwargs)
      group_id = (
          (info.group_id + 1) % num_groups
          if tile == alt_cbm
          else info.group_id
      )
      return dataclasses.replace(
          info,
          group_id=group_id,
          precomputed_num_non_empty_blocks=info.num_non_empty_blocks,
      )

    with mock.patch.object(
        group_info_cls, "create_aligned", create_with_alt_sentinel
    ):
      dual_fn = jax.jit(
          lambda x_, w_, gs: dual_op(
              x_, w_, group_sizes=gs, activation=activation
          )
      )
      ref_fn = jax.jit(
          lambda x_, w_, gs: ref_op(
              x_, w_, group_sizes=gs, activation=activation
          )
      )
      # Single compiled dual-tile kernel must hit `pri_entry` for `pri_sizes`
      # and `alt_entry` (reading the shifted `group_id`) for `alt_sizes`.
      pri_gs = jnp.array(pri_sizes, jnp.int32)
      pri_count = sum(pri_sizes)
      actual_pri = cast(jax.Array, dual_fn(x, w, pri_gs))[:pri_count]
      expected_pri = cast(jax.Array, ref_fn(x, w, pri_gs))[:pri_count]
      shifted_pri = cast(jax.Array, ref_fn(x, w_shifted, pri_gs))[:pri_count]
      chex.assert_trees_all_equal(
          actual_pri.view(jnp.uint16), expected_pri.view(jnp.uint16)
      )
      self.assertFalse(bool(jnp.array_equal(actual_pri, shifted_pri)))

      alt_gs = jnp.array(alt_sizes, jnp.int32)
      alt_count = sum(alt_sizes)
      actual_alt = cast(jax.Array, dual_fn(x, w, alt_gs))[:alt_count]
      expected_alt = cast(jax.Array, ref_fn(x, w_shifted, alt_gs))[:alt_count]
      unshifted_alt = cast(jax.Array, ref_fn(x, w, alt_gs))[:alt_count]
      chex.assert_trees_all_equal(
          actual_alt.view(jnp.uint16), expected_alt.view(jnp.uint16)
      )
      self.assertFalse(bool(jnp.array_equal(actual_alt, unshifted_alt)))

  @parameterized.named_parameters(
      dict(
          testcase_name="ffi_96_64_pdl_launch",
          is_ffi=True,
          alt_block_m=32,
          alt_deq=2,
          alt_store=None,
          alt_grid="N",
          alt_width=2,
          costs=(7356, 4142, 8210, 3364),
          alt_sizes=(48,) * 12,
      ),
      dict(
          testcase_name="ffo_96_64_pdl_prefetch",
          is_ffi=False,
          alt_block_m=32,
          alt_deq=2,
          alt_store=None,
          alt_grid="N",
          alt_width=2,
          costs=(7937, 14125, 10127, 10013),
          alt_sizes=(48,) * 12,
      ),
      dict(
          testcase_name="ffo_96_128_pdl_prefetch",
          is_ffi=False,
          alt_block_m=64,
          alt_deq=1,
          alt_store=2,
          alt_grid="M",
          alt_width=1,
          costs=(7937, 14125, 4299, 17501),
          alt_sizes=(112,) * 12,
      ),
  )
  def test_dual_tile_pdl_producer_consumer_chain(
      self,
      is_ffi,
      alt_block_m,
      alt_deq,
      alt_store,
      alt_grid,
      alt_width,
      costs,
      alt_sizes,
  ):
    m, d, f, num_groups = 2048, 2560, 10240, 12
    x, w1 = self._packed_fp8_int4_inputs(m=m, k=d, n=f, num_groups=num_groups)
    _, w2 = self._packed_fp8_int4_inputs(m=m, k=f, n=d, num_groups=num_groups)
    common = pallas_mosaic_gpu.common
    pri_cfg = dataclasses.replace(
        _CONFIG,
        block_m=48,
        block_k=512,
        collective=True,
        persistent=False,
        dequant_warpgroups=1,
        store_warpgroups=2,
        grid_minor_dim=common.MatmulDimension.M,
        grid_tile_width=1,
    )
    alt_cfg = dataclasses.replace(
        pri_cfg,
        block_m=alt_block_m,
        dequant_warpgroups=alt_deq,
        store_warpgroups=alt_store,
        grid_minor_dim=common.MatmulDimension[alt_grid],
        grid_tile_width=alt_width,
    )
    group_info_cls = common.GroupInfo
    orig_create = group_info_cls.create_aligned

    def create_dynamic(*args, **kwargs):
      info = orig_create(*args, **kwargs)
      return group_info_cls(
          *dataclasses.astuple(info),
          precomputed_num_non_empty_blocks=info.num_non_empty_blocks,
      )

    def run_chain(x_in, w1_in, w2_in, gs, enable_pdl: bool):
      if is_ffi:
        ffi_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
            config=pri_cfg,
            alt_config=alt_cfg,
            alt_wave_costs_ns=costs,
            int4_to_fp8_offline_permute=True,
            pdl_launch_dependents=enable_pdl,
        )
        dot_out = cast(
            jax.Array, ffi_op(x_in, w1_in, group_sizes=gs, activation=silu)
        )
        return _pdl_direct_consumer(dot_out, wait_pdl=enable_pdl)

      prod_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          config=pri_cfg, int4_to_fp8_offline_permute=True
      )
      h = cast(jax.Array, prod_op(x_in, w1_in, group_sizes=gs, activation=silu))
      h_q = qwix.quantize(h, jnp.float8_e4m3fn, tiled_axes={0: 1, 1: 512})
      ffo_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          config=pri_cfg,
          alt_config=alt_cfg,
          alt_wave_costs_ns=costs,
          int4_to_fp8_offline_permute=True,
          pdl_weight_prefetch=enable_pdl,
      )
      return cast(jax.Array, ffo_op(h_q, w2_in, group_sizes=gs))

    with mock.patch.object(group_info_cls, "create_aligned", create_dynamic):
      chain_pdl = jax.jit(functools.partial(run_chain, enable_pdl=True))
      chain_ref = jax.jit(functools.partial(run_chain, enable_pdl=False))
      # Exercise both primary-selected (`(80,)*12`) and alt-selected
      # distributions.
      for name, sizes in (("pri", (80,) * 12), ("alt", alt_sizes)):
        gs = jnp.array(sizes, jnp.int32)
        count = sum(sizes)
        with self.subTest(branch=name):
          for shift in range(4):
            x_i = dataclasses.replace(
                x,
                qvalue=jnp.roll(x.qvalue, shift, axis=0),
                scale=jnp.roll(x.scale, shift, axis=0),
            )
            actual = chain_pdl(x_i, w1, w2, gs)[:count]
            expected = chain_ref(x_i, w1, w2, gs)[:count]
            chex.assert_trees_all_equal(
                actual.view(jnp.uint16), expected.view(jnp.uint16)
            )

  def test_int4_to_fp8_offline_permute_op(self):
    a, b, b_permuted, group_sizes = self._offline_permute_inputs()
    expected = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()(
        a, b, group_sizes=group_sizes
    )
    actual = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        int4_to_fp8_offline_permute=True
    )(a, b_permuted, group_sizes=group_sizes)
    chex.assert_trees_all_equal(actual, expected)

  def test_int4_to_fp8_offline_permute_unsupported_raises(self):
    _, b, _, group_sizes = self._offline_permute_inputs()
    lhs = jnp.ones((512, 1024), jnp.bfloat16)  # Non-fp8 lhs -> other kernel.
    with self.assertRaisesRegex(
        NotImplementedError, "int4_to_fp8_offline_permute"
    ):
      pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          int4_to_fp8_offline_permute=True
      )(lhs, b, group_sizes=group_sizes)

  @parameterized.product(
      block_k=(128,),
      activation=(None, test_base.relu),
      block_m=(16, 64),
      group_sizes_pat=(
          (33, 67, 50, 80, 70, 60, 90, 62),
          (1, 7, 199, 1, 100, 50, 151, 3),
          (0, 130, 0, 200, 0, 98, 84, 0),
      ),
  )
  def test_epilogue_quant_ragged(
      self, block_k, activation, block_m, group_sizes_pat
  ):
    num_groups, m, k, n = 8, 512, 256, 512
    sub = 128
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    group_sizes = jnp.array(group_sizes_pat, jnp.int32)
    assert int(group_sizes.sum()) == m, group_sizes_pat
    config = dataclasses.replace(
        _CONFIG,
        block_m=block_m,
        block_n=128,
        block_k=block_k,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=sub,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, group_sizes, jnp.bfloat16, config, activation
    )
    self.assertIsInstance(out, qwix.QArray)
    actual = self._dequant(out, sub)
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(group_sizes.sum())
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.06, rtol=0.1
    )

  @parameterized.product(block_m=(128, 256))
  def test_epilogue_quant_ragged_large_block_m(self, block_m):
    num_groups, m, k, n = 8, 1024, 256, 512
    sub = 128
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    group_sizes = jnp.array([130, 1, 200, 99, 150, 7, 250, 187], jnp.int32)
    assert int(group_sizes.sum()) == m
    config = dataclasses.replace(
        _CONFIG,
        block_m=block_m,
        block_n=128,
        block_k=128,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=sub,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, group_sizes, jnp.bfloat16, config, None
    )
    self.assertIsInstance(out, qwix.QArray)
    actual = self._dequant(out, sub)
    expected = test_base.ref(a, b, group_sizes, None)
    count = int(group_sizes.sum())
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.06, rtol=0.1
    )

  @parameterized.product(activation=(None, test_base.relu, silu))
  def test_epilogue_quant_prod_config(self, activation):
    num_groups, m, k, n = 8, 512, 1024, 512
    sub = 512
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    group_sizes = jnp.array([33, 67, 50, 80, 70, 60, 90, 62], jnp.int32)
    assert int(group_sizes.sum()) == m
    config = dataclasses.replace(
        _CONFIG,
        block_m=32,
        block_n=128,
        block_k=256,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=128,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, group_sizes, jnp.bfloat16, config, activation
    )
    self.assertIsInstance(out, qwix.QArray)
    actual = self._dequant(out, 128)
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(group_sizes.sum())
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.06, rtol=0.1
    )

  @parameterized.product(activation=(None, test_base.relu))
  def test_epilogue_quant_target_config(self, activation):
    num_groups, m, k, n = 8, 512, 1024, 512
    sub = 512
    a, b, _ = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    group_sizes = jnp.array([33, 67, 50, 80, 70, 60, 90, 62], jnp.int32)
    assert int(group_sizes.sum()) == m
    config = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=512,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=128,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, group_sizes, jnp.bfloat16, config, activation
    )
    self.assertIsInstance(out, qwix.QArray)
    self.assertEqual(out.qvalue.dtype, jnp.float8_e4m3fn)
    actual = self._dequant(out, 128)
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(group_sizes.sum())
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.06, rtol=0.1
    )

  @parameterized.product(activation=(None, test_base.relu, silu))
  def test_chained_two_ragged_dots(self, activation):
    num_groups, m, k, n = 8, 512, 256, 512
    sub = 128
    a, w1, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    _, w2, _ = self._create_inputs(
        num_groups,
        m,
        n,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    gs = jnp.asarray(group_sizes)
    cfg_fused = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=128,
        epilogue_quant_qtype=jnp.float8_e4m3fn,
        epilogue_quant_subchannel_size=sub,
    )
    cfg_plain = dataclasses.replace(
        _CONFIG, block_m=16, block_n=128, block_k=128
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel

    h_fused = kernel(a, w1, gs, jnp.bfloat16, cfg_fused, activation)
    self.assertIsInstance(h_fused, qwix.QArray)
    self.assertEqual(h_fused.qvalue.dtype, jnp.float8_e4m3fn)
    y_fused = kernel(h_fused, w2, gs, jnp.bfloat16, cfg_plain, None)

    h_bf16 = kernel(a, w1, gs, jnp.bfloat16, cfg_plain, activation)
    self.assertIsInstance(h_bf16, jax.Array)
    h_base = qwix.quantize(h_bf16, jnp.float8_e4m3fn, tiled_axes={0: 1, 1: sub})
    y_base = kernel(h_base, w2, gs, jnp.bfloat16, cfg_plain, None)

    count = int(sum(group_sizes))
    fused = jnp.asarray(y_fused[:count], jnp.float32)
    base_out = jnp.asarray(y_base[:count], jnp.float32)
    rel_mae = jnp.abs(fused - base_out).mean() / jnp.maximum(
        jnp.abs(base_out).mean(), 1e-6
    )
    self.assertLess(float(rel_mae), 0.1)

  def test_epilogue_quant_routing_gating(self):
    g, m, k, n = 8, 512, 256, 512
    x = jnp.zeros((m, k), jnp.bfloat16)
    w = jnp.zeros((g, k, n), jnp.bfloat16)
    x_fp8 = quantization.AsQArray(
        x, jnp.float8_e4m3fn, tiled_axes={0: 1, 1: 128}
    )
    w_i4 = quantization.AsQArray(w, jnp.int4, tiled_axes={0: 1, 1: 128, 2: 1})

    op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
        enable_fused_epilogue_quant=True
    )

    def epi_qtype(lhs, rhs, pet):
      ba = pallas_mosaic_gpu.op.BoundArguments(
          op,
          {
              "lhs": lhs,
              "rhs": rhs,
              "preferred_element_type": pet,
              "ragged_dot_dimension_numbers": base.DEFAULT_RAGGED_DOT_DIM_NUMS,
          },
      )
      return op._get_heuristics_config(ba).epilogue_quant_qtype

    self.assertEqual(
        jnp.dtype(epi_qtype(x_fp8, w_i4, jnp.float8_e4m3fn)), jnp.float8_e4m3fn
    )
    self.assertIsNone(epi_qtype(x_fp8, w_i4, jnp.bfloat16))
    self.assertIsNone(epi_qtype(x_fp8, w_i4, None))
    self.assertIsNone(epi_qtype(x, w, jnp.float8_e4m3fn))

    op_disabled = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()

    def epi_qtype_disabled(lhs, rhs, pet):
      ba = pallas_mosaic_gpu.op.BoundArguments(
          op_disabled,
          {
              "lhs": lhs,
              "rhs": rhs,
              "preferred_element_type": pet,
              "ragged_dot_dimension_numbers": base.DEFAULT_RAGGED_DOT_DIM_NUMS,
          },
      )
      return op_disabled._get_heuristics_config(ba).epilogue_quant_qtype

    self.assertIsNone(epi_qtype_disabled(x_fp8, w_i4, jnp.float8_e4m3fn))

  @parameterized.product(
      use_as_qarray=(True, False),
      task=(
          (16, 2048, 1024, 2048),
          (16, 1024, 1024, 2048),
          (16, 2048, 2048, 1024),
          (16, 1024, 2048, 1024),
      ),
  )
  def test_heuristic_quality_eval_shapes_op(self, use_as_qarray, task):
    a_dtype = jnp.dtype("float8_e4m3fn")
    b_dtype = jnp.dtype("int4")
    num_groups, m, k, n = task
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        random_groups=True,
        use_as_qarray=use_as_qarray,
        quant_a_dtype=a_dtype,
        a_tile_shape=(1, 512),
        quant_b_dtype=b_dtype,
        b_tile_shape=(1, 512, 1),
    )
    config = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=256,
    )
    with test_base.ConfigManager(config):
      actual = self._dot_fn(a, b, group_sizes=group_sizes, activation=None)
    expected = test_base.ref(a, b, group_sizes, None)
    count = sum(group_sizes)
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.015, rtol=0.01
    )

  @parameterized.product(
      task=(
          (16, 2048, 1024, 2048),
          (16, 1024, 1024, 2048),
          (16, 2048, 2048, 1024),
          (16, 1024, 2048, 1024),
      ),
  )
  def test_heuristic_quality_eval_shapes_kernel(self, task):
    num_groups, m, k, n = task
    sub = 512
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    config = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=256,
        epilogue_quant_qtype=None,
        epilogue_quant_subchannel_size=None,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a, b, jnp.asarray(group_sizes), jnp.bfloat16, config, None
    )
    self.assertNotIsInstance(out, qwix.QArray)
    expected = test_base.ref(a, b, group_sizes, None)
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        out[:count], expected[:count], atol=0.015, rtol=0.01
    )

  @parameterized.product(
      task=(
          (16, 2048, 1024, 2048),
          (16, 1024, 1024, 2048),
          (16, 2048, 2048, 1024),
          (16, 1024, 2048, 1024),
      ),
      block_k=(256, 128),
  )
  def test_heuristic_quality_eval_shapes_bug_reproduction(self, task, block_k):
    num_groups, m, k, n = task
    sub = 512
    a, b, group_sizes = self._create_inputs(
        num_groups,
        m,
        k,
        n,
        jnp.bfloat16,
        use_as_qarray=False,
        quant_a_dtype=jnp.float8_e4m3fn,
        a_tile_shape=(1, sub),
        quant_b_dtype=jnp.int4,
        b_tile_shape=(1, sub, 1),
    )
    expected = test_base.ref(a, b, group_sizes, None)

    qvalue_f32 = a.qvalue.astype(jnp.float32)
    rowsum = qvalue_f32.reshape(m, -1, sub).sum(-1)
    a_scales = jnp.concatenate([a.scale.astype(jnp.float32), rowsum], axis=1)
    a_fused = qwix.QArray(a.qvalue, a_scales, None, jnp.float8_e4m3fn)

    config = dataclasses.replace(
        _CONFIG,
        block_m=16,
        block_n=128,
        block_k=block_k,
        epilogue_quant_qtype=None,
        epilogue_quant_subchannel_size=None,
    )
    out = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel(
        a_fused, b, jnp.asarray(group_sizes), jnp.bfloat16, config, None
    )
    self.assertNotIsInstance(out, qwix.QArray)
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        out[:count], expected[:count], atol=0.015, rtol=0.01
    )


class PallasMosaicGpuKernelSm100I8QuantTest(_Sm100QuantTestBase):
  """Tests for Pallas Mosaic GPU kernel with i8xi4 quantization."""

  _quant_a_dtype = jnp.int8
  _default_block_k = 512

  @parameterized.product(
      tile_shape=(
          (1, 512, 1),
          (1, 256, 1),
      ),
      use_as_qarray=(True, False),
      activation=(None, test_base.relu, jax.nn.tanh),
      task=((8, 512, 512, 512),),
  )
  def test_wi4_ai8_quantized(self, tile_shape, use_as_qarray, activation, task):
    test_base.RaggedDotTestBase._test_quantized(
        self,
        "int8",
        "int4",
        tile_shape,
        tile_shape,
        use_as_qarray,
        activation,
        task,
    )


class PallasMosaicGpuKernelSm100Bf16I8QuantTest(parameterized.TestCase):
  """Tests for SM100 bf16 x int8 quantized ragged dot."""

  def setUp(self):
    if jax.default_backend() == "tpu":
      self.skipTest("Not supported on TPUs.")
    if not gpu_utils.is_sm100():
      self.skipTest("Not supported on non-sm100 GPUs.")
    super().setUp()

  def _create_inputs(self, *, use_as_qarray: bool):
    num_groups, m, k, n = 8, 512, 512, 512
    ka, kb, kg = jax.random.split(
        jax.random.key(sum(self._testMethodName.encode())), 3
    )
    a = (0.1 * jax.random.normal(ka, (m, k), dtype=jnp.float32)).astype(
        jnp.bfloat16
    )
    b_bf16 = (
        0.1 * jax.random.normal(kb, (num_groups, k, n), dtype=jnp.float32)
    ).astype(jnp.bfloat16)
    tiled_axes = {0: 1, 1: 256, 2: 1}
    if use_as_qarray:
      b = quantization.AsQArray(b_bf16, jnp.int8, tiled_axes=tiled_axes)
    else:
      b = qwix.quantize(b_bf16, jnp.int8, tiled_axes=tiled_axes)
    group_sizes = jax.random.randint(
        kg, (num_groups,), 0, m // num_groups, dtype=jnp.int32
    )
    return a, b, group_sizes

  @parameterized.named_parameters(
      dict(testcase_name="in_loop_k128", block_k=128),
      dict(testcase_name="in_loop_k256", block_k=256),
      dict(
          testcase_name="in_loop_relu",
          block_k=128,
          activation=test_base.relu,
      ),
      dict(testcase_name="post_scale_k128", block_k=128, post_scale=True),
      dict(testcase_name="post_scale_k256", block_k=256, post_scale=True),
      dict(testcase_name="collective", block_k=128, collective=True),
      dict(
          testcase_name="collective_post_scale",
          block_k=128,
          collective=True,
          post_scale=True,
      ),
  )
  def test_bf16_xi8_configs(
      self,
      block_k,
      collective=False,
      post_scale=False,
      activation=None,
  ):
    a, b, group_sizes = self._create_inputs(use_as_qarray=False)
    config = pallas_mosaic_gpu.Config(
        block_m=64,
        block_n=128,
        block_k=block_k,
        num_stages=2,
        split_k=1,
        collective=collective,
        post_scale=post_scale,
    )
    op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(config=config)
    actual = op(a, b, group_sizes=group_sizes, activation=activation)
    expected = test_base.ref(a, b, group_sizes, activation)
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.01, rtol=0.005
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="default_dims",
          dims=base.DEFAULT_RAGGED_DOT_DIM_NUMS,
          transpose_rhs=False,
          use_as_qarray=True,
      ),
      dict(
          testcase_name="trans_rhs",
          dims=base.TRANS_RHS_RAGGED_DOT_DIM_NUMS,
          transpose_rhs=True,
          use_as_qarray=False,
      ),
  )
  def test_bf16_xi8_default_heuristic(
      self, dims, transpose_rhs, use_as_qarray
  ):
    a, b, group_sizes = self._create_inputs(use_as_qarray=use_as_qarray)
    expected = test_base.ref(a, b, group_sizes)
    rhs = b.mT if transpose_rhs else b
    op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()
    actual = op(
        a,
        rhs,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=dims,
    )
    count = int(sum(group_sizes))
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.01, rtol=0.005
    )


class SelectKernelConfigTest(parameterized.TestCase):
  """Tests the SM100 x8 kernel's warpgroup layout selection."""

  @parameterized.named_parameters(
      dict(
          testcase_name="small_m",
          m=4096,
          cluster_block_m=32,
          dequant_warpgroups=None,
          expected=sm100_quant_x8.DECODE_CONFIG,
      ),
      dict(
          testcase_name="small_m_wide_acc",
          m=4096,
          cluster_block_m=64,
          dequant_warpgroups=None,
          expected=sm100_quant_x8.DECODE_WIDE_ACC_CONFIG,
      ),
      dict(
          testcase_name="small_m_explicit_wide_acc",
          m=4096,
          cluster_block_m=64,
          dequant_warpgroups=2,
          expected=sm100_quant_x8.DECODE_WIDE_ACC_CONFIG,
      ),
      dict(
          testcase_name="large_m",
          m=8192,
          cluster_block_m=64,
          dequant_warpgroups=None,
          expected=sm100_quant_x8.PREFILL_CONFIG,
      ),
      dict(
          testcase_name="large_m_two_dequant_warpgroups",
          m=8192,
          cluster_block_m=32,
          dequant_warpgroups=2,
          expected=sm100_quant_x8.DECODE_CONFIG,
      ),
      dict(
          testcase_name="large_m_two_dequant_warpgroups_wide_acc",
          m=8192,
          cluster_block_m=64,
          dequant_warpgroups=2,
          expected=sm100_quant_x8.DECODE_WIDE_ACC_CONFIG,
      ),
      dict(
          testcase_name="small_m_one_dequant_warpgroup",
          m=4096,
          cluster_block_m=32,
          dequant_warpgroups=1,
          expected=sm100_quant_x8.PREFILL_CONFIG,
      ),
  )
  def test_select_kernel_config(
      self, m, cluster_block_m, dequant_warpgroups, expected
  ):
    actual = sm100_quant_x8._select_kernel_config(  # pylint: disable=protected-access
        m, cluster_block_m, dequant_warpgroups
    )
    self.assertIs(actual, expected)

  def test_invalid_dequant_warpgroups(self):
    with self.assertRaises(pydantic.ValidationError):
      dataclasses.replace(_CONFIG, dequant_warpgroups=3)

  def test_select_two_store_warpgroups(self):
    self.assertIs(
        sm100_quant_x8._select_kernel_config(8192, 64, 1, 2),  # pylint: disable=protected-access
        sm100_quant_x8.TWO_STORE_CONFIG,
    )
    self.assertIs(
        sm100_quant_x8._select_kernel_config(8192, 64, None, 2),  # pylint: disable=protected-access
        sm100_quant_x8.TWO_STORE_CONFIG,
    )
    with self.assertRaises(NotImplementedError):
      sm100_quant_x8._select_kernel_config(8192, 64, 2, 2)  # pylint: disable=protected-access
    for invalid in (0, 3, -1):
      with self.assertRaises(ValueError):
        sm100_quant_x8._select_kernel_config(8192, 64, invalid, 2)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      dict(
          testcase_name="m64_bk512_d1",
          block_m=32,
          block_k=512,
          deq_wg=1,
          expected=(4, 4, 4, 3, 2),
      ),
      dict(
          testcase_name="m64_bk512_d2",
          block_m=32,
          block_k=512,
          deq_wg=2,
          expected=(4, 4, 4, 2, 4),
      ),
      dict(
          testcase_name="m96_bk512_d1",
          block_m=48,
          block_k=512,
          deq_wg=1,
          expected=(3, 3, 4, 2, 2),
      ),
      dict(
          testcase_name="m128_bk512_d1",
          block_m=64,
          block_k=512,
          deq_wg=1,
          expected=(3, 2, 4, 2, 2),
      ),
      dict(
          testcase_name="m96_bk256_d1_unchanged",
          block_m=48,
          block_k=256,
          deq_wg=1,
          expected=(7, 7, 3, 6, 1),
      ),
  )
  def test_compute_stages_wide_tiles(self, block_m, block_k, deq_wg, expected):
    with mock.patch.object(
        pallas_mosaic_gpu.common, "get_smem_capacity", return_value=227 * 1024
    ):
      actual = sm100_quant_x8._compute_stages(  # pylint: disable=protected-access
          block_m=block_m,
          block_n=128,
          cluster_size=2,
          block_k=block_k,
          x_dtype=jnp.float8_e4m3fn,
          w_dtype=jnp.int4,
          ws_dtype=jnp.bfloat16,
          xs_dtype=jnp.float32,
          xsum_dtype=jnp.float32,
          acc_dtype=jnp.float32,
          out_dtype=jnp.bfloat16,
          deq_wg=deq_wg,
      )
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="ffi_96_64_light_picks_64",
          t0=12,
          t1=15,
          n_iters=40,
          costs=(7356, 4142, 8210, 3364),
          expected=True,
      ),
      dict(
          testcase_name="ffi_96_64_straggler_picks_96",
          t0=12,
          t1=16,
          n_iters=40,
          costs=(7356, 4142, 8210, 3364),
          expected=False,
      ),
      dict(
          testcase_name="ffo_96_64_mild_skew_picks_64",
          t0=24,
          t1=24,
          n_iters=10,
          costs=(7937, 14125, 10127, 10013),
          expected=True,
      ),
      dict(
          testcase_name="ffo_96_64_heavy_skew_picks_96",
          t0=71,
          t1=101,
          n_iters=10,
          costs=(7937, 14125, 10127, 10013),
          expected=False,
      ),
      dict(
          testcase_name="ffo_96_128_balanced_picks_96",
          t0=15,
          t1=12,
          n_iters=10,
          costs=(7937, 14125, 4299, 17501),
          expected=False,
      ),
      dict(
          testcase_name="ffo_96_128_spillover_picks_128",
          t0=16,
          t1=12,
          n_iters=10,
          costs=(7937, 14125, 4299, 17501),
          expected=True,
      ),
      dict(
          testcase_name="ffi_96_128_mid_picks_96",
          t0=24,
          t1=24,
          n_iters=40,
          costs=(7356, 4142, 6307, 5104),
          expected=False,
      ),
  )
  def test_select_alt_tile(self, t0, t1, n_iters, costs, expected):
    actual = bool(
        sm100_quant_x8._select_alt_tile(  # pylint: disable=protected-access
            jnp.int32(t0),
            jnp.int32(t1),
            pri_n_iters=n_iters,
            alt_n_iters=n_iters,
            num_clusters=76,
            wave_costs_ns=costs,
        )
    )
    self.assertEqual(actual, expected)


if __name__ == "__main__":
  absltest.main()
