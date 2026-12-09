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

import contextlib
import dataclasses
import functools
import os
import pathlib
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


def _pdl_direct_producer(
    inp: jax.Array, *, launch_pdl: bool, block_m: int = 32, block_k: int = 128
) -> jax.Array:
  """Negates fp8 inputs and optionally signals PDL dependents before stores."""
  rows, cols = inp.shape
  iter_m = pl.cdiv(rows, block_m)
  iter_k = pl.cdiv(cols, block_k)
  layout = plgpu.Layout.TILED(
      plgpu.Tiling(((4, block_k), (block_k // 32,))),
      warp_dims=(-3,),
      lane_dims=(-2,),
      vector_dim=-1,
  )

  def kernel(inp_ref, out_ref):
    if launch_pdl:
      # Signal before stores finish so a missing consumer wait can race.
      plgpu.griddepcontrol_launch_dependents()

    @plgpu.nd_loop((iter_m, iter_k), collective_axes=("cta",))
    def _(loop_info: plgpu.NDLoopInfo):
      mi, ki = loop_info.index
      tile_slice = (pl.ds(mi * block_m, block_m), pl.ds(ki * block_k, block_k))
      loaded = plgpu.load(
          inp_ref.at[tile_slice], layout=layout, optimized=False
      )
      negated = (-loaded.astype(jnp.float32)).astype(inp.dtype)
      plgpu.store(out_ref.at[tile_slice], negated, optimized=False)

  return plgpu.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct(inp.shape, inp.dtype),
      grid=(max(1, min(64, iter_m * iter_k)),),
      grid_names=("cta",),
      kernel_name="pdl_test_producer",
  )(inp)


def _pdl_direct_consumer(
    inp: jax.Array, *, wait_pdl: bool, block_m: int = 32, block_n: int = 128
) -> jax.Array:
  """Reads bf16 outputs directly with an optional PDL wait at entry."""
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


def _extract_entry_kernel_ops(hlo_text: str) -> list[str]:
  """Returns kernel-launching HLO instructions in the ENTRY execution order."""
  # Parse computations by name so we can inline any `%command_buffer` call.
  comp_bodies: dict[str, str] = {}
  entry_name = None
  for block in hlo_text.split("\n\n"):
    lines = block.strip().splitlines()
    if not lines:
      continue
    header = lines[0].strip()
    if not header.endswith("{"):
      continue
    if header.startswith("ENTRY "):
      name = header[len("ENTRY ") :].split("(", 1)[0].strip().lstrip("%")
      entry_name = name
    else:
      name = header.split("(", 1)[0].strip().lstrip("%")
    comp_bodies[name] = "\n".join(lines[1:])

  if entry_name is None:
    raise AssertionError("ENTRY computation not found in HLO text.")

  def collect(comp_name: str) -> list[str]:
    ops = []
    for line in comp_bodies.get(comp_name, "").splitlines():
      stripped = line.strip()
      if not stripped or stripped in ("{", "}"):
        continue
      if stripped.startswith("ROOT "):
        stripped = stripped[len("ROOT ") :]
      if " = " not in stripped:
        continue
      rhs = stripped.split(" = ", 1)[1]
      if "call(" in rhs and "to_apply=%" in rhs:
        callee = rhs.split("to_apply=%", 1)[1].split(",", 1)[0].split(" ", 1)[0]
        ops.extend(collect(callee))
      elif any(
          tok in rhs
          for tok in (
              "custom-call(",
              "custom-call-start(",
              "fusion(",
              "copy(",
              "transpose(",
              "reduce(",
          )
      ):
        tag = ""
        if "fusion(" in rhs and "calls=%" in rhs:
          callee = rhs.split("calls=%", 1)[1].split(",", 1)[0].split(" ", 1)[0]
          if "mosaic_gpu_v2" in comp_bodies.get(callee, ""):
            tag = " [mosaic_gpu_v2]"
        ops.append(stripped + tag)
    return ops

  return collect(entry_name)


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

  @parameterized.product(
      pdl_weight_prefetch=(False, True),
      pdl_launch_dependents=(False, True),
      shape_case=(
          # num_k_iters (6) > scale_stages (4), uneven and empty groups.
          (512, 768, 512, (0, 130, 0, 200, 0, 98, 84, 0)),
          # Single K iteration (num_k_iters == 1).
          (512, 128, 512, (64,) * 8),
          # All-empty groups (CTAs skip `mn_loop`).
          (512, 512, 512, (0,) * 8),
          # Multi-tile persistent loop (2048 tiles >> SMs -> local_index >= 1).
          (2048, 512, 2048, (256,) * 8),
      ),
  )
  def test_pdl_modes(
      self,
      pdl_weight_prefetch: bool,
      pdl_launch_dependents: bool,
      shape_case: tuple[int, int, int, tuple[int, ...]],
  ):
    m, k, n, group_sizes_pattern = shape_case
    num_groups = len(group_sizes_pattern)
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
    gs = jnp.array(group_sizes_pattern, jnp.int32)
    config = dataclasses.replace(_CONFIG, block_m=16, block_n=128, block_k=128)
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
    jit_pdl = jax.jit(
        functools.partial(
            kernel,
            out_dtype=jnp.bfloat16,
            config=config,
            activation=None,
            pdl_weight_prefetch=pdl_weight_prefetch,
            pdl_launch_dependents=pdl_launch_dependents,
        )
    )
    jit_ref = jax.jit(
        functools.partial(
            kernel,
            out_dtype=jnp.bfloat16,
            config=config,
            activation=None,
        )
    )
    with self._precomputed_group_info():
      compiled_pdl = jit_pdl.lower(a, b, gs).compile()
      hlo = compiled_pdl.as_text()
      self.assertIsNotNone(hlo)
      if pdl_weight_prefetch:
        self.assertIn("griddepcontrol.wait;", hlo)
      else:
        self.assertNotIn("griddepcontrol.wait;", hlo)
      if pdl_launch_dependents:
        self.assertIn("griddepcontrol.launch_dependents;", hlo)
      else:
        self.assertNotIn("griddepcontrol.launch_dependents;", hlo)

      actual = compiled_pdl(a, b, gs)
      count = int(gs.sum())
      if count > 0:
        expected = jit_ref(a, b, gs)
        chex.assert_trees_all_equal(actual[:count], expected[:count])

  def test_pdl_wait_precedes_launch_dependents_in_ptx(self):
    # Use a distinct shape so Mosaic GPU always compiles and dumps PTX rather
    # than hitting an in-process kernel cache from other tests.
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
    gs = jnp.zeros((num_groups,), jnp.int32)
    config = dataclasses.replace(_CONFIG, block_m=16, block_n=128, block_k=128)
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
    dump_dir = self.create_tempdir().full_path
    with (
        self._precomputed_group_info(),
        mock.patch.dict(os.environ, {"MOSAIC_GPU_DUMP_TO": dump_dir}),
    ):
      compiled = jit_pdl.lower(a, b, gs).compile()
      jax.block_until_ready(compiled(a, b, gs))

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
    # Empty-tile CTAs skip `mn_loop`, so `_MAIN_WG` must execute
    # `griddepcontrol.wait` right before `griddepcontrol.launch_dependents`.
    self.assertRegex(
        stripped,
        r"griddepcontrol\.wait;\s*griddepcontrol\.launch_dependents;",
    )

  def test_pdl_weight_prefetch_group_info_uses_gpu_acquire_loads_in_ptx(self):
    # Distinct shape so Mosaic GPU compiles fresh PTX rather than hitting the
    # in-process kernel cache from other tests.
    num_groups, m, k, n = 8, 512, 384, 640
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
    gs = jnp.array((32, 0, 64, 16, 48, 0, 24, 40), jnp.int32)
    count = int(gs.sum())
    config = dataclasses.replace(_CONFIG, block_m=16, block_n=128, block_k=128)
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel

    def compile_and_dump(pdl_weight_prefetch: bool):
      dump_dir = self.create_tempdir().full_path
      jit_fn = jax.jit(
          functools.partial(
              kernel,
              out_dtype=jnp.bfloat16,
              config=config,
              activation=None,
              pdl_weight_prefetch=pdl_weight_prefetch,
          )
      )
      with (
          self._precomputed_group_info(),
          mock.patch.dict(os.environ, {"MOSAIC_GPU_DUMP_TO": dump_dir}),
      ):
        compiled = jit_fn.lower(a, b, gs).compile()
        out = jax.block_until_ready(compiled(a, b, gs))
      ptx_files = sorted(
          f
          for f in os.listdir(dump_dir)
          if "ragged_dot_fp8_quant_sm100" in f and f.endswith(".ptx")
      )
      self.assertNotEmpty(ptx_files)
      with open(os.path.join(dump_dir, ptx_files[-1]), encoding="utf-8") as f:
        return out, f.read()

    out_ref, ptx_ref = compile_and_dump(False)
    out_pdl, ptx_pdl = compile_and_dump(True)
    chex.assert_trees_all_equal(out_pdl[:count], out_ref[:count])

    # Default non-PDL path emits no GPU-acquire loads; `pdl_weight_prefetch`
    # emits 6: `m_iters_gmem` (1), `group_id_gmem` + `block_start_gmem` in
    # `_mma_tma_wg` (2), and `start_within_block_gmem` + `actual_size_gmem` +
    # `block_start_gmem` in `_store_wg` (3).
    acquire_re = re.compile(r"ld\.acquire\.gpu\.global\.s32\b")
    self.assertEmpty(acquire_re.findall(ptx_ref))
    self.assertLen(acquire_re.findall(ptx_pdl), 6)

  @parameterized.parameters(False, True)
  def test_pdl_direct_handoff_chain(self, collective: bool):
    # m=2048, n=2048 gives >=1024 tiles (>> num SMs -> local_index >= 1), and
    # k=768 with block_k=128 gives num_k_iters=6 > scale_stages=4.
    num_groups, m, k, n = 8, 2048, 768, 2048
    sub = 128
    a, w, _ = self._create_inputs(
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
    gs = jnp.array((0, 310, 0, 520, 0, 418, 800, 0), jnp.int32)
    block_m = 32 if collective else 16
    config = dataclasses.replace(
        _CONFIG,
        block_m=block_m,
        block_n=128,
        block_k=sub,
        collective=collective,
    )
    kernel = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel

    def pack_negated_scales(qval: jax.Array, scale: jax.Array) -> jax.Array:
      # Pre-pack [x_scale | x_sum(-qval)] in f32 so the ragged dot does not
      # insert an XLA row-sum reduction between producer and ragged dot.
      neg_q = (-qval.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
      x_sum = neg_q.astype(jnp.float32).reshape(m, -1, sub).sum(-1)
      return jnp.concatenate([scale.astype(jnp.float32), x_sum], axis=-1)

    def run_chain(
        q_in: jax.Array,
        packed_scales_t: jax.Array,
        w_q_t: jax.Array,
        w_scale: jax.Array,
        gs_in: jax.Array,
        *,
        enable_pdl: bool,
    ):
      produced_q = _pdl_direct_producer(
          q_in, launch_pdl=enable_pdl, block_m=32, block_k=sub
      )
      # Pass pre-transposed scales and weights so `.mT` inside the kernel folds
      # away and XLA schedules producer -> ragged_dot -> consumer back-to-back.
      lhs_q = qwix.QArray(
          qvalue=produced_q, scale=packed_scales_t.mT, qtype=jnp.float8_e4m3fn
      )
      w_in = qwix.QArray(qvalue=w_q_t.mT, scale=w_scale, qtype=jnp.int4)
      dot_out = kernel(
          lhs_q,
          w_in,
          gs_in,
          jnp.bfloat16,
          config,
          None,
          pdl_weight_prefetch=enable_pdl,
          pdl_launch_dependents=enable_pdl,
      )
      return _pdl_direct_consumer(
          cast(jax.Array, dot_out), wait_pdl=enable_pdl, block_m=32, block_n=128
      )

    packed_scales = pack_negated_scales(a.qvalue, a.scale)
    packed_scales_t = packed_scales.mT
    w_q_t = w.qvalue.mT
    with self._precomputed_group_info():
      jit_pdl = jax.jit(functools.partial(run_chain, enable_pdl=True))
      jit_ref = jax.jit(functools.partial(run_chain, enable_pdl=False))
      compiled_pdl = jit_pdl.lower(
          a.qvalue, packed_scales_t, w_q_t, w.scale, gs
      ).compile()
      compiled_ref = jit_ref.lower(
          a.qvalue, packed_scales_t, w_q_t, w.scale, gs
      ).compile()

      # Verify direct adjacency in ENTRY: producer -> ragged_dot -> consumer
      # with zero intervening XLA kernels (transpose/reduce/fusion).
      hlo = compiled_pdl.as_text()
      self.assertIsNotNone(hlo)
      kernel_ops = _extract_entry_kernel_ops(hlo)
      mosaic_indices = [
          i for i, op in enumerate(kernel_ops) if "mosaic_gpu_v2" in op
      ]
      self.assertLen(
          mosaic_indices,
          3,
          msg=f"Expected 3 Mosaic GPU kernels, got {mosaic_indices} in:\n"
          + "\n".join(kernel_ops),
      )
      self.assertEqual(
          mosaic_indices,
          [mosaic_indices[0], mosaic_indices[0] + 1, mosaic_indices[0] + 2],
          msg=f"Expected 3 adjacent Mosaic GPU kernels, got: {kernel_ops}",
      )
      self.assertRegex(hlo, r"griddepcontrol\.wait;")
      self.assertRegex(hlo, r"griddepcontrol\.launch_dependents;")

      count = int(gs.sum())
      for shift in range(4):
        q_i = jnp.roll(a.qvalue, shift, axis=0)
        scales_t_i = jnp.roll(packed_scales_t, shift, axis=1)
        actual = compiled_pdl(q_i, scales_t_i, w_q_t, w.scale, gs)
        expected = compiled_ref(q_i, scales_t_i, w_q_t, w.scale, gs)
        chex.assert_trees_all_equal(actual[:count], expected[:count])

  def test_pdl_cache_key_isolation_and_disk_cache_reuse(self):
    base_op = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot()
    device_kind = jax.devices()[0].device_kind
    base_cache = base_op.get_autotuning_cache(device_kind)
    for pdl_op in (
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(pdl_weight_prefetch=True),
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(pdl_launch_dependents=True),
        pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
            pdl_weight_prefetch=True, pdl_launch_dependents=True
        ),
    ):
      # Distinct support domains must not alias in-memory autotuning caches.
      self.assertNotEqual(pdl_op._cache_key_op(), base_op._cache_key_op())
      pdl_cache = pdl_op.get_autotuning_cache(device_kind)
      self.assertIsNot(pdl_cache, base_cache)
      # On-disk JSON caches still load by op class name.
      self.assertEqual(set(pdl_cache.keys()), set(base_cache.keys()))

  @parameterized.parameters(
      (True, False),
      (False, True),
      (True, True),
  )
  def test_pdl_unsupported_raises(
      self, pdl_weight_prefetch: bool, pdl_launch_dependents: bool
  ):
    _, b, _, group_sizes = self._offline_permute_inputs()
    lhs = jnp.ones((512, 1024), jnp.bfloat16)  # Non-x8 lhs -> other kernel.
    with self.assertRaisesRegex(
        NotImplementedError, "pdl_weight_prefetch.*pdl_launch_dependents"
    ):
      pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          pdl_weight_prefetch=pdl_weight_prefetch,
          pdl_launch_dependents=pdl_launch_dependents,
      )(lhs, b, group_sizes=group_sizes)

  @parameterized.parameters(
      (True, False),
      (False, True),
      (True, True),
  )
  def test_pdl_op(self, pdl_weight_prefetch: bool, pdl_launch_dependents: bool):
    a, _, b_permuted, group_sizes = self._offline_permute_inputs()
    with self._precomputed_group_info():
      expected = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          int4_to_fp8_offline_permute=True
      )(a, b_permuted, group_sizes=group_sizes)
      actual = pallas_mosaic_gpu.PallasMosaicGpuRaggedDot(
          int4_to_fp8_offline_permute=True,
          pdl_weight_prefetch=pdl_weight_prefetch,
          pdl_launch_dependents=pdl_launch_dependents,
      )(a, b_permuted, group_sizes=group_sizes)
    count = int(group_sizes.sum())
    chex.assert_trees_all_equal(actual[:count], expected[:count])

  @parameterized.named_parameters(
      ("single_group_dynamic_hint", 1, (64,), False),
      ("multi_group_skewed_with_zero", 4, (8, 0, 16, 64), False),
      ("multi_group_skewed_pdl_prefetch", 4, (8, 0, 16, 64), True),
  )
  def test_dynamic_per_expert_w_l2_hint_gpu_parity_and_ptx(
      self, num_groups, group_sizes, pdl_weight_prefetch
  ):
    m, k, n, sub = 128, 256, 256, 128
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
    gs = jnp.array(group_sizes, dtype=jnp.int32)
    count = sum(group_sizes)
    run_kernel = functools.partial(
        sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel,
        a,
        b,
        gs,
        jnp.bfloat16,
        _CONFIG,
        None,
        pdl_weight_prefetch=pdl_weight_prefetch,
    )
    group_ctx = (
        self._precomputed_group_info()
        if pdl_weight_prefetch
        else contextlib.nullcontext()
    )
    with (
        group_ctx,
        mock.patch.object(
            mgpu_lib, "supports_l2_cache_hint", return_value=False
        ),
    ):
      no_l2 = run_kernel()

    dump_dir = self.create_tempdir().full_path
    with (
        group_ctx,
        mock.patch.object(mgpu_lib, "get_l2_cache_capacity", return_value=1024),
        mock.patch.dict(os.environ, {"MOSAIC_GPU_DUMP_TO": dump_dir}),
    ):
      actual = run_kernel()
      jax.block_until_ready(actual)

    chex.assert_trees_all_equal(actual[:count], no_l2[:count])
    expected = test_base.ref(a, b, list(group_sizes), None)
    chex.assert_trees_all_close(
        actual[:count], expected[:count], atol=0.02, rtol=0.02
    )
    if mgpu_lib.supports_l2_cache_hint(warpgroup_semantics=True):
      ptx_files = sorted(
          pathlib.Path(dump_dir).glob("*ragged_dot_fp8_quant_sm100*.ptx")
      )
      self.assertNotEmpty(ptx_files)
      ptx = ptx_files[-1].read_text()
      self.assertIn("createpolicy.fractional.L2::evict_first.b64", ptx)
      self.assertIn("createpolicy.fractional.L2::evict_unchanged.b64", ptx)
      self.assertNotIn("createpolicy.fractional.L2::evict_last.b64", ptx)
      self.assertNotIn("createpolicy.fractional.L2::evict_normal.b64", ptx)
      if pdl_weight_prefetch and num_groups > 1:
        self.assertGreaterEqual(
            len(re.findall(r"ld\.acquire\.gpu\.global\.s32\b", ptx)), 10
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

  def test_per_expert_w_l2_hint(self):
    ef = int(mgpu_lib.L2CacheHint.EVICT_FIRST)
    eu = int(mgpu_lib.L2CacheHint.EVICT_UNCHANGED)
    g1 = jnp.array([0, 0, 0], dtype=jnp.int32)
    for tile_idx, m_iters, n_iters, expected in (
        (0, 1, 2, ef),
        (1, 2, 2, ef),
        (0, 3, 2, eu),
        (0, 1, 1, ef),
        (1, 2, 1, eu),
    ):
      got = sm100_quant_x8._per_expert_w_l2_hint(
          g1,
          jnp.int32(tile_idx),
          jnp.int32(m_iters),
          jnp.int32(0),
          num_groups=1,
          n_iters=n_iters,
      )
      self.assertEqual(int(got), expected)

    for gids, m_iters, n_iters, expected in (
        (
            [0, 0, 1, 2, 2, 2, 3, 3, 3, 3],
            8,
            2,
            [ef, ef, ef, eu, eu, eu, ef, ef],
        ),
        (
            [0, 0, 1, 2, 2, 2, 3, 3, 3, 3],
            8,
            1,
            [eu, eu, ef, eu, eu, eu, eu, eu],
        ),
        ([0, 0, 0, 1, 1, 1], 6, 2, [eu] * 6),
    ):
      group_ids = jnp.array(gids, dtype=jnp.int32)
      got = [
          int(
              sm100_quant_x8._per_expert_w_l2_hint(
                  group_ids,
                  jnp.int32(t),
                  jnp.int32(m_iters),
                  group_ids[t],
                  num_groups=4,
                  n_iters=n_iters,
              )
          )
          for t in range(m_iters)
      ]
      self.assertEqual(got, expected)

    gids = jnp.array([0, 1, 1, 1], dtype=jnp.int32)
    with mock.patch.object(
        pallas_mosaic_gpu.common,
        "load_group_info_i32",
        side_effect=lambda ref, idx, *, bypass_l1=False: ref[idx],
    ) as load_spy:
      got = sm100_quant_x8._per_expert_w_l2_hint(
          gids,
          jnp.int32(2),
          jnp.int32(4),
          jnp.int32(1),
          num_groups=2,
          n_iters=2,
          bypass_l1=True,
      )
    self.assertEqual(int(got), eu)
    self.assertLen(load_spy.call_args_list, 4)
    self.assertTrue(all(c.kwargs["bypass_l1"] for c in load_spy.call_args_list))

if __name__ == "__main__":
  absltest.main()
