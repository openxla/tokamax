# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for Pallas Mosaic TPU GatedLinearUnit."""

import copy
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import batching
from tokamax._src import config as config_lib
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.gated_linear_unit import api
from tokamax._src.ops.gated_linear_unit import base
from tokamax._src.ops.gated_linear_unit import pallas_mosaic_tpu
from tokamax._src.ops.gated_linear_unit import pallas_mosaic_tpu_kernel as kernel
from tokamax._src.ops.gated_linear_unit import test_base


class PallasMosaicTpuGatedLinearUnitUnitTest(parameterized.TestCase):
  """CPU-runnable unit tests for config, heuristics, and device checks."""

  @parameterized.parameters(
      dict(tile_m=12, tile_k=128, tile_n=128, regex="multiple of"),
      dict(tile_m=128, tile_k=4, tile_n=128, regex="multiple of"),
      dict(tile_m=16, tile_k=64, tile_n=128, regex="multiple of 128"),
      dict(tile_m=128, tile_k=128, tile_n=64, regex="multiple of"),
      dict(tile_m=0, tile_k=128, tile_n=128, regex="greater than 0"),
  )
  def test_invalid_config_tile_sizes_raises(
      self, tile_m, tile_k, tile_n, regex
  ):
    with self.assertRaisesRegex(ValueError, regex):
      pallas_mosaic_tpu.Config(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n)

  def test_dot_algorithm_precision_raises(self):
    algo = jax.lax.DotAlgorithm(
        lhs_precision_type=jnp.dtype(jnp.bfloat16),
        rhs_precision_type=jnp.dtype(jnp.bfloat16),
        accumulation_type=jnp.dtype(jnp.float32),
    )
    with self.assertRaisesRegex(
        NotImplementedError, "Unsupported precision on Mosaic TPU"
    ):
      pallas_mosaic_tpu._resolve_tpu_dot_precision(algo, jnp.dtype(jnp.float32))

  def test_extract_problem_spec_vmap_and_partial_bound_args(self):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    x_batched = batching.BatchedShapeDtype(
        shape=(128, 256), dtype=jnp.bfloat16, vmap_axes=((0, 4),)
    )
    w_unbatched = batching.BatchedShapeDtype(
        shape=(256, 2, 128), dtype=jnp.bfloat16, vmap_axes=(None,)
    )
    w_batched = batching.BatchedShapeDtype(
        shape=(256, 2, 128), dtype=jnp.bfloat16, vmap_axes=((0, 4),)
    )

    ba_unbatched = op.BoundArguments(
        glu_op, {"x": x_batched, "weights": w_unbatched}
    )
    spec_unbatched = pallas_mosaic_tpu._extract_problem_spec(ba_unbatched)
    self.assertEqual(spec_unbatched.m_padded, 512)
    self.assertFalse(spec_unbatched.return_residuals)

    ba_batched = op.BoundArguments(
        glu_op, {"x": x_batched, "weights": w_batched}
    )
    spec_batched = pallas_mosaic_tpu._extract_problem_spec(ba_batched)
    self.assertEqual(spec_batched.m_padded, 128)

  @parameterized.parameters(
      dict(
          k=1024, n=512, dtype=jnp.bfloat16, gen=6, unfused=False, expected=True
      ),
      dict(
          k=1024,
          n=512,
          dtype=jnp.bfloat16,
          gen=5,
          unfused=False,
          expected=False,
      ),
      dict(
          k=1024, n=512, dtype=jnp.bfloat16, gen=6, unfused=True, expected=False
      ),
      dict(
          k=1000,
          n=512,
          dtype=jnp.bfloat16,
          gen=6,
          unfused=False,
          expected=False,
      ),
      dict(
          k=512, n=512, dtype=jnp.bfloat16, gen=6, unfused=False, expected=False
      ),
      dict(
          k=384, n=768, dtype=jnp.float32, gen=6, unfused=False, expected=True
      ),
      dict(
          k=128, n=256, dtype=jnp.float32, gen=6, unfused=False, expected=False
      ),
  )
  def test_use_fused_weights_3d(self, k, n, dtype, gen, unfused, expected):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    x = jax.ShapeDtypeStruct((256, k), dtype)
    if unfused:
      weights = (
          jax.ShapeDtypeStruct((k, n), dtype),
          jax.ShapeDtypeStruct((k, n), dtype),
      )
    else:
      weights = jax.ShapeDtypeStruct((k, 2, n), dtype)
    ba = glu_op.bind(x, weights)
    spec = pallas_mosaic_tpu._extract_problem_spec(ba, tpu_generation=gen)
    self.assertEqual(spec.fused_weights_3d, expected)

  def test_select_heuristic_config_branches(self):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    v6e_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
    v5p_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V5P, 2)

    with self.subTest("unaligned_m_avoids_wasteful_padding"):
      ba = glu_op.bind(
          jax.ShapeDtypeStruct((520, 1024), jnp.bfloat16),
          jax.ShapeDtypeStruct((1024, 2, 1024), jnp.bfloat16),
      )
      cfg = pallas_mosaic_tpu._select_heuristic_config(
          pallas_mosaic_tpu._extract_problem_spec(ba), v6e_info
      )
      self.assertEqual(cfg.tile_m, 128)
      self.assertEqual(cfg.tile_k, 1024)

    with self.subTest("odd_multiple_of_256_prefers_exact_m_divisor"):
      ba = glu_op.bind(
          jax.ShapeDtypeStruct((2304, 384), jnp.float32),
          jax.ShapeDtypeStruct((384, 2, 768), jnp.float32),
      )
      spec = pallas_mosaic_tpu._extract_problem_spec(
          ba, tpu_generation=v5p_info.generation
      )
      cfg = pallas_mosaic_tpu._select_heuristic_config(spec, v5p_info)
      self.assertEqual(2304 % cfg.tile_m, 0)
      self.assertEqual((2304 // cfg.tile_m) % v5p_info.num_cores, 0)
      self.assertEqual(cfg.tile_k, 384)
      self.assertEqual(cfg.tile_n, 768)

    with self.subTest("large_m_small_n_keeps_full_n_tile"):
      ba = glu_op.bind(
          jax.ShapeDtypeStruct((16384, 512), jnp.bfloat16),
          jax.ShapeDtypeStruct((512, 2, 256), jnp.bfloat16),
      )
      cfg = pallas_mosaic_tpu._select_heuristic_config(
          pallas_mosaic_tpu._extract_problem_spec(ba), v6e_info
      )
      self.assertEqual(cfg.tile_n, 256)
      self.assertEqual(cfg.tile_k, 512)

    with self.subTest("large_k_uses_multi_k_tiling"):
      ba = glu_op.bind(
          jax.ShapeDtypeStruct((1024, 8192), jnp.bfloat16),
          jax.ShapeDtypeStruct((8192, 2, 1024), jnp.bfloat16),
      )
      cfg = pallas_mosaic_tpu._select_heuristic_config(
          pallas_mosaic_tpu._extract_problem_spec(ba), v6e_info
      )
      self.assertLess(cfg.tile_k, 8192)
      self.assertEqual(8192 % cfg.tile_k, 0)

    with self.subTest("batched_small_k_uses_batch_tiling"):
      ba = glu_op.bind(
          jax.ShapeDtypeStruct((1024, 768, 64), jnp.bfloat16),
          jax.ShapeDtypeStruct((64, 2, 256), jnp.bfloat16),
      )
      spec = pallas_mosaic_tpu._extract_problem_spec(
          ba, tpu_generation=v5p_info.generation
      )
      self.assertEqual(spec.b_dim, 1024)
      self.assertEqual(spec.m_padded, 768)
      cfg = pallas_mosaic_tpu._select_heuristic_config(spec, v5p_info)
      self.assertEqual(cfg.tile_m, 768)
      self.assertEqual(cfg.tile_k, 64)
      self.assertEqual(cfg.tile_n, 256)
      tb = kernel._select_batch_tile(
          spec.b_dim,
          tm=cfg.tile_m,
          tk=cfg.tile_k,
          tn=cfg.tile_n,
          itemsize=spec.itemsize,
          nk=1,
          nm=1,
          nn=1,
          num_cores=v5p_info.num_cores,
          vmem_budget=int(0.8 * v5p_info.vmem_capacity_bytes),
          return_residuals=False,
          fused_weights_3d=False,
      )
      self.assertGreater(tb, 1)
      self.assertEqual(spec.b_dim % tb, 0)
      self.assertEqual((spec.b_dim // tb) % v5p_info.num_cores, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="multi_k_never_n_major",
          nk=2,
          outer_m=8,
          nn=2,
          m_total=4096,
          n_pad=1536,
          num_cores=2,
          expected=False,
      ),
      dict(
          testcase_name="single_n_never_n_major",
          nk=1,
          outer_m=8,
          nn=1,
          m_total=4096,
          n_pad=768,
          num_cores=2,
          expected=False,
      ),
      dict(
          testcase_name="odd_nn_avoids_core_skew_when_outer_m_even",
          nk=1,
          outer_m=8,
          nn=3,
          m_total=4096,
          n_pad=1536,
          num_cores=2,
          expected=False,
      ),
      dict(
          testcase_name="even_nn_balances_odd_outer_m",
          nk=1,
          outer_m=7,
          nn=2,
          m_total=4352,
          n_pad=1536,
          num_cores=2,
          expected=True,
      ),
      dict(
          testcase_name="single_outer_m_uses_n_major_on_dual_core",
          nk=1,
          outer_m=1,
          nn=2,
          m_total=512,
          n_pad=1536,
          num_cores=2,
          expected=True,
      ),
      dict(
          testcase_name="single_outer_m_stays_m_major_on_single_core",
          nk=1,
          outer_m=1,
          nn=2,
          m_total=512,
          n_pad=1536,
          num_cores=1,
          expected=False,
      ),
      dict(
          testcase_name="batched_nb1_uses_nb_times_nm_for_traffic_cost",
          nk=1,
          outer_m=1,
          m_tiles=4,
          nn=2,
          m_total=1024,
          n_pad=1536,
          num_cores=1,
          expected=True,
      ),
  )
  def test_use_n_major(
      self, nk, outer_m, nn, m_total, n_pad, num_cores, expected, m_tiles=None
  ):
    self.assertEqual(
        kernel.use_n_major(
            nk=nk,
            outer_m=outer_m,
            nn=nn,
            m_total=m_total,
            n_pad=n_pad,
            num_cores=num_cores,
            m_tiles=m_tiles,
        ),
        expected,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="n_1536_avoids_odd_nn_core_skew",
          m_dim=4096,
          k_dim=384,
          n_dim=1536,
          dtype=jnp.bfloat16,
          min_tile_m=512,
      ),
      dict(
          testcase_name="odd_256_uses_large_cdiv_tile_m",
          m_dim=4352,
          k_dim=384,
          n_dim=1536,
          dtype=jnp.bfloat16,
          min_tile_m=512,
      ),
      dict(
          testcase_name="f32_odd_256_uses_large_cdiv_tile_m",
          m_dim=1792,
          k_dim=768,
          n_dim=1536,
          dtype=jnp.float32,
          min_tile_m=512,
      ),
      dict(
          testcase_name="f32_nn1_odd_256_uses_large_cdiv_tile_m",
          m_dim=4352,
          k_dim=384,
          n_dim=768,
          dtype=jnp.float32,
          min_tile_m=512,
      ),
  )
  def test_select_heuristic_core_balance_and_cdiv_tail(
      self, m_dim, k_dim, n_dim, dtype, min_tile_m
  ):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    v5p_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V5P, 2)
    ba = glu_op.bind(
        jax.ShapeDtypeStruct((m_dim, k_dim), dtype),
        jax.ShapeDtypeStruct((k_dim, 2, n_dim), dtype),
    )
    spec = pallas_mosaic_tpu._extract_problem_spec(
        ba, tpu_generation=v5p_info.generation
    )
    cfg = pallas_mosaic_tpu._select_heuristic_config(spec, v5p_info)
    self.assertGreaterEqual(cfg.tile_m, min_tile_m)
    padded_m = kernel.align_up(spec.m_padded, cfg.tile_m)
    self.assertTrue(
        pallas_mosaic_tpu._is_core_balanced(
            spec=spec,
            tile_k=cfg.tile_k,
            nm=padded_m // cfg.tile_m,
            nn=spec.n_padded // cfg.tile_n,
            num_cores=v5p_info.num_cores,
        )
    )

  @parameterized.parameters(
      (jax.nn.silu, True),
      (copy.deepcopy(jax.nn.silu), True),
      (jax.nn.sigmoid, False),
      (copy.deepcopy(jax.nn.sigmoid), False),
  )
  def test_accurate_logistic_rewrite(self, act, is_silu):
    vals = jnp.array([-20.0, -10.0, -1.0, 0.0, 1.0, 10.0], dtype=jnp.float32)
    expected_sigmoid = 1.0 / (1.0 + jnp.exp(-vals))
    expected = vals * expected_sigmoid if is_silu else expected_sigmoid
    jaxpr = jax.make_jaxpr(act)(jax.ShapeDtypeStruct(vals.shape, vals.dtype))
    self.assertTrue(kernel._contains_logistic(jaxpr.jaxpr))
    actual = kernel._apply_activation(vals, act)
    chex.assert_trees_all_close(actual, expected, rtol=1e-6, atol=1e-7)

  @parameterized.parameters(jax.nn.gelu, jax.nn.relu)
  def test_non_logistic_activations_not_rewritten(self, act):
    vals = jnp.array([-20.0, -10.0, -1.0, 0.0, 1.0, 10.0], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(act)(jax.ShapeDtypeStruct(vals.shape, vals.dtype))
    self.assertFalse(kernel._contains_logistic(jaxpr.jaxpr))

  def test_get_tpu_info_errors_and_device_inference(self):
    v4_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V4, 1)
    v6e_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)

    with mock.patch.object(
        pltpu, "get_tpu_info", side_effect=ValueError("Unsupported CPU")
    ):
      with self.assertRaises(NotImplementedError):
        pallas_mosaic_tpu._get_tpu_info()

    with mock.patch.object(pltpu, "get_tpu_info", return_value=v4_info):
      with self.assertRaises(NotImplementedError):
        pallas_mosaic_tpu._get_tpu_info()

    fake_tpu = mock.MagicMock(platform="tpu")
    with (
        mock.patch.object(jax, "default_device") as mock_default_dev,
        mock.patch.object(pltpu, "get_tpu_info", return_value=v6e_info),
    ):
      self.assertIs(pallas_mosaic_tpu._get_tpu_info([fake_tpu]), v6e_info)
      mock_default_dev.assert_called_once_with(fake_tpu)

  def test_supported_on(self):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    cpu_device = mock.MagicMock(platform="cpu")
    self.assertFalse(glu_op.supported_on(cpu_device))

    tpu_device = mock.MagicMock(platform="tpu")
    v4_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V4, 1)
    v5e_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V5E, 1)
    with mock.patch.object(jax, "default_device"):
      with mock.patch.object(pltpu, "get_tpu_info", return_value=v4_info):
        self.assertFalse(glu_op.supported_on(tpu_device))
      with mock.patch.object(pltpu, "get_tpu_info", return_value=v5e_info):
        self.assertTrue(glu_op.supported_on(tpu_device))

  @parameterized.parameters(
      ((1024, 1024), 2048, jnp.bfloat16),
      ((768, 384), 768, jnp.float32),
      ((1024, 640), 640, jnp.bfloat16),
  )
  def test_autotuning_configs_non_empty(self, x_shape, n_dim, dtype):
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    v6e_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
    ba = glu_op.bind(
        jax.ShapeDtypeStruct(x_shape, dtype),
        jax.ShapeDtypeStruct((x_shape[-1], 2, n_dim), dtype),
        activation=jax.nn.silu,
    )
    with mock.patch.object(pltpu, "get_tpu_info", return_value=v6e_info):
      configs = glu_op._get_autotuning_configs(ba)
      self.assertNotEmpty(configs)
      self.assertIn(ba.heuristics_config, configs)

  def test_cross_compile_on_cpu_falls_back_to_xla(self):
    if jax.default_backend() != "cpu":
      self.skipTest("CPU cross-compile fallback test requires CPU backend.")
    lhs = jnp.ones((128, 128), dtype=jnp.bfloat16)
    weights = jnp.ones((128, 2, 128), dtype=jnp.bfloat16)
    impls = {
        "mosaic_tpu": pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(),
        "xla": api.IMPLEMENTATIONS["xla"],
    }
    with (
        mock.patch.object(api, "IMPLEMENTATIONS", impls),
        mock.patch.object(api, "_DEFAULT_IMPLEMENTATIONS", ("mosaic", "xla")),
        config_lib.cross_compile(True),
    ):
      out = api.gated_linear_unit(
          lhs, weights, activation=jax.nn.silu, implementation=None
      )
      out_ref = api.gated_linear_unit(
          lhs, weights, activation=jax.nn.silu, implementation="xla"
      )
    chex.assert_trees_all_close(out, out_ref)


class PallasMosaicTpuGatedLinearUnitTest(test_base.GatedLinearUnitTestBase):

  def __init__(self, *args):
    super().__init__(
        *args, glu_fn=pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    )

  def setUp(self):
    if not pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit().supported_on(
        jax.devices()[0]
    ):
      self.skipTest("Only supported on TPU v5+.")
    super().setUp()

  @parameterized.parameters(
      dict(
          m_dim=128,
          k=128,
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
      ),
      dict(
          m_dim=256,
          k=512,
          n_dim=256,
          dtype=jnp.bfloat16,
          activation=jax.nn.gelu,
      ),
      dict(
          m_dim=128, k=256, n_dim=128, dtype=jnp.float32, activation=jax.nn.relu
      ),
      dict(
          m_dim=128, k=128, n_dim=128, dtype=jnp.float16, activation=jax.nn.silu
      ),
      dict(
          m_dim=100,
          k=100,
          n_dim=150,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
      ),
      dict(
          m_dim=256,
          k=256,
          n_dim=256,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          use_tuple_weights=True,
      ),
      dict(m_dim=128, k=128, n_dim=128, dtype=jnp.bfloat16, activation=None),
      dict(m_dim=64, k=64, n_dim=128, dtype=jnp.bfloat16, activation=None),
      dict(
          m_dim=1024,
          k=512,
          n_dim=512,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
      ),
  )
  def test_shapes_and_dtypes_with_vjp(
      self,
      *,
      m_dim: int,
      k: int,
      n_dim: int,
      dtype: jax.typing.DTypeLike,
      activation,
      use_tuple_weights: bool = False,
  ):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(42), 3)
    lhs = jax.random.normal(rng0, (m_dim, k), dtype=dtype)
    weights = jax.random.normal(rng1, (k, 2, n_dim), dtype=dtype) / jnp.sqrt(
        jnp.array(k, dtype=jnp.float32)
    ).astype(dtype)
    dout = jax.random.normal(rng2, (m_dim, n_dim), dtype=dtype)

    if use_tuple_weights:
      weights = jnp.unstack(weights, axis=1)

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    fn = functools.partial(glu_op, activation=activation)
    ref_fn = functools.partial(ref_op, activation=activation)

    out, vjp_fn = jax.vjp(fn, lhs, weights)
    out_ref, vjp_ref_fn = jax.vjp(ref_fn, lhs, weights)

    atol = 5e-2 if dtype != jnp.float32 else 1e-2
    rtol = 2e-2 if dtype != jnp.float32 else 1e-2
    chex.assert_trees_all_close(out, out_ref, atol=atol, rtol=rtol)
    grads = vjp_fn(dout)
    grads_ref = vjp_ref_fn(dout)
    grad_atol = 1e-1 if dtype != jnp.float32 else 2e-2
    grad_rtol = 3e-2 if dtype != jnp.float32 else 1e-2
    chex.assert_trees_all_close(
        grads, grads_ref, atol=grad_atol, rtol=grad_rtol
    )

  @parameterized.product(
      dtype=(jnp.bfloat16, jnp.float32, jnp.float16),
      precision=(
          jax.lax.Precision.DEFAULT,
          jax.lax.Precision.HIGH,
          jax.lax.Precision.HIGHEST,
          jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      ),
  )
  def test_supported_precisions(self, dtype, precision):
    rng0, rng1 = jax.random.split(jax.random.PRNGKey(11))
    lhs = jax.random.normal(rng0, (128, 256), dtype=dtype)
    weights = jax.random.normal(rng1, (256, 2, 128), dtype=dtype) / 16.0

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    out = jax.jit(
        functools.partial(glu_op, activation=jax.nn.silu, precision=precision)
    )(lhs, weights)
    out_ref = jax.jit(
        functools.partial(ref_op, activation=jax.nn.silu, precision=precision)
    )(lhs, weights)

    high_prec = dtype == jnp.float32 and precision in (
        jax.lax.Precision.HIGH,
        jax.lax.Precision.HIGHEST,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
    )
    atol = 1e-3 if high_prec else 5e-2
    rtol = 1e-3 if high_prec else 2e-2
    chex.assert_trees_all_close(out, out_ref, atol=atol, rtol=rtol)

  def test_bfloat16_with_global_highest_matmul_precision(self):
    rng0, rng1 = jax.random.split(jax.random.PRNGKey(13))
    lhs = jax.random.normal(rng0, (128, 128), dtype=jnp.bfloat16)
    weights = jax.random.normal(rng1, (128, 2, 128), dtype=jnp.bfloat16) / 12.0

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    with jax.default_matmul_precision("highest"):
      out = jax.jit(functools.partial(glu_op, activation=jax.nn.silu))(
          lhs, weights
      )
      out_ref = jax.jit(functools.partial(ref_op, activation=jax.nn.silu))(
          lhs, weights
      )
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)

  @parameterized.parameters(
      dict(precision=jax.lax.DotAlgorithmPreset.F16_F16_F32),
      dict(precision=jax.lax.DotAlgorithmPreset.F32_F32_F32),
      dict(precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32),
      dict(precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3),
      dict(precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9),
      dict(precision=(jax.lax.Precision.DEFAULT, jax.lax.Precision.HIGH)),
  )
  def test_unsupported_precision_raises(self, precision):
    lhs = jnp.ones((128, 128), dtype=jnp.float32)
    weights = jnp.ones((128, 2, 128), dtype=jnp.float32)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    with self.assertRaisesRegex(
        NotImplementedError, "Unsupported|Asymmetric operand precision"
    ):
      glu_op(lhs, weights, activation=jax.nn.silu, precision=precision)

  def test_asymmetric_precision_falls_back_to_xla(self):
    lhs = jnp.ones((128, 128), dtype=jnp.float32)
    weights = jnp.ones((128, 2, 128), dtype=jnp.float32)
    precision = (jax.lax.Precision.DEFAULT, jax.lax.Precision.HIGH)
    out = api.gated_linear_unit(
        lhs, weights, activation=jax.nn.silu, precision=precision
    )
    out_ref = base.GatedLinearUnit()(
        lhs, weights, activation=jax.nn.silu, precision=precision
    )
    chex.assert_trees_all_close(out, out_ref, atol=1e-2, rtol=1e-2)

  def test_mismatched_dtypes_falls_back_to_xla(self):
    lhs = jnp.ones((128, 128), dtype=jnp.bfloat16)
    weights = jnp.ones((128, 2, 128), dtype=jnp.float32)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    with self.assertRaisesRegex(
        NotImplementedError, "requires matching x and weights dtypes"
    ):
      glu_op(lhs, weights, activation=jax.nn.silu)
    out = api.gated_linear_unit(lhs, weights, activation=jax.nn.silu)
    out_ref = base.GatedLinearUnit()(lhs, weights, activation=jax.nn.silu)
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)

  def test_mismatched_tuple_weight_dtypes_raises(self):
    lhs = jnp.ones((128, 128), dtype=jnp.bfloat16)
    weights = (
        jnp.ones((128, 128), dtype=jnp.bfloat16),
        jnp.ones((128, 128), dtype=jnp.float32),
    )
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    with self.assertRaisesRegex(
        NotImplementedError, "Tuple weights must have identical dtypes"
    ):
      glu_op(lhs, weights, activation=jax.nn.silu)

  def test_unsupported_dtype_falls_back_to_xla(self):
    lhs = jnp.ones((128, 128), dtype=jnp.int32)
    weights = jnp.ones((128, 2, 128), dtype=jnp.int32)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    with jaxtyping.disable_jaxtyping(True):
      with self.assertRaisesRegex(NotImplementedError, "only supports"):
        glu_op(lhs, weights, activation=jax.nn.silu)
      out = api.gated_linear_unit(lhs, weights, activation=jax.nn.silu)
      out_ref = base.GatedLinearUnit()(lhs, weights, activation=jax.nn.silu)
      chex.assert_trees_all_equal(out, out_ref)

  @parameterized.named_parameters(
      dict(
          testcase_name="unfused_mismatched_n",
          weight_shapes=((64, 128), (64, 256)),
          regex="Incompatible shapes",
      ),
      dict(
          testcase_name="unfused_mismatched_k",
          weight_shapes=((64, 128), (128, 128)),
          regex="Incompatible shapes",
      ),
      dict(
          testcase_name="unfused_one_tuple",
          weight_shapes=((64, 128),),
          regex="Expected 2 tuple weight arrays",
      ),
      dict(
          testcase_name="unfused_three_tuple",
          weight_shapes=((64, 128), (64, 128), (64, 128)),
          regex="Expected 2 tuple weight arrays",
      ),
      dict(
          testcase_name="fused_wrong_k",
          weight_shapes=(128, 2, 128),
          regex="Incompatible shapes",
      ),
      dict(
          testcase_name="fused_wrong_gate_dim",
          weight_shapes=(64, 3, 128),
          regex="Incompatible shapes",
      ),
  )
  def test_mismatched_weight_shapes_raises_without_jaxtyping(
      self, weight_shapes, regex
  ):
    lhs = jnp.zeros((128, 64), dtype=jnp.bfloat16)
    if isinstance(weight_shapes[0], tuple):
      weights = tuple(jnp.zeros(s, dtype=jnp.bfloat16) for s in weight_shapes)
    else:
      weights = jnp.zeros(weight_shapes, dtype=jnp.bfloat16)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    with jaxtyping.disable_jaxtyping(True):
      with self.assertRaisesRegex(ValueError, regex):
        glu_op(lhs, weights, activation=jax.nn.silu)

  @parameterized.product(
      use_tuple_weights=(False, True),
      vmap_mode=("x_only", "both", "weights_only", "partial_tuple"),
  )
  def test_vmap_execution(self, use_tuple_weights: bool, vmap_mode: str):
    if vmap_mode == "partial_tuple" and not use_tuple_weights:
      self.skipTest("partial_tuple only applies to tuple weights.")

    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(7), 3)
    b, m, k, n = 4, 128, 256, 256
    lhs_shape = (m, k) if vmap_mode == "weights_only" else (b, m, k)
    lhs = jax.random.normal(rng0, lhs_shape, dtype=jnp.bfloat16)

    if use_tuple_weights:
      w0_shape = (k, n) if vmap_mode == "x_only" else (b, k, n)
      w1_shape = (
          (k, n) if vmap_mode in ("x_only", "partial_tuple") else (b, k, n)
      )
      weights = (
          jax.random.normal(rng1, w0_shape, dtype=jnp.bfloat16) / 16.0,
          jax.random.normal(rng2, w1_shape, dtype=jnp.bfloat16) / 16.0,
      )
    else:
      w_shape = (k, 2, n) if vmap_mode == "x_only" else (b, k, 2, n)
      weights = jax.random.normal(rng1, w_shape, dtype=jnp.bfloat16) / 16.0

    in_axes = {
        "x_only": (0, None),
        "both": (0, 0),
        "weights_only": (None, 0),
        "partial_tuple": (0, (0, None)),
    }[vmap_mode]

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    fn = jax.vmap(
        functools.partial(glu_op, activation=jax.nn.silu), in_axes=in_axes
    )
    ref_fn = jax.vmap(
        functools.partial(ref_op, activation=jax.nn.silu), in_axes=in_axes
    )

    out = jax.jit(fn)(lhs, weights)
    out_ref = jax.jit(ref_fn)(lhs, weights)
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)

  @parameterized.parameters(128, 256)
  def test_vmap_multi_k_with_residuals(self, n_dim: int):
    rng0, rng1 = jax.random.split(jax.random.PRNGKey(13), 2)
    b, m, k = 3, 128, 256
    lhs = jax.random.normal(rng0, (b, m, k), dtype=jnp.bfloat16)
    weights = (
        jax.random.normal(rng1, (b, k, 2, n_dim), dtype=jnp.bfloat16) / 16.0
    )
    cfg = pallas_mosaic_tpu.Config(tile_m=128, tile_k=128, tile_n=128)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=cfg)
    ref_op = base.GatedLinearUnit()

    fn = jax.vmap(
        functools.partial(glu_op, activation=jax.nn.silu, return_residuals=True)
    )
    ref_fn = jax.vmap(
        functools.partial(ref_op, activation=jax.nn.silu, return_residuals=True)
    )
    chex.assert_trees_all_close(
        jax.jit(fn)(lhs, weights),
        jax.jit(ref_fn)(lhs, weights),
        atol=5e-2,
        rtol=2e-2,
    )

  @parameterized.product(
      shape=(
          ((128, 64), 128),
          ((768, 768, 64), 128),
          ((1024, 3072), 1024),
          ((8192, 4096), 4096),
          ((16384, 512), 256),
      ),
      dtype=(jnp.bfloat16, jnp.float32),
      return_residuals=(False, True),
      activation=(jax.nn.silu, jax.nn.gelu),
  )
  def test_configs_compile_in_vmem(
      self, shape, dtype, return_residuals, activation
  ):
    x_shape, n_dim = shape
    k_dim = x_shape[-1]
    x = jax.ShapeDtypeStruct(x_shape, dtype)
    weights = jax.ShapeDtypeStruct((k_dim, 2, n_dim), dtype)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ba = glu_op.bind(
        x, weights, activation=activation, return_residuals=return_residuals
    )
    tpu_info = pltpu.get_tpu_info()
    spec = pallas_mosaic_tpu._extract_problem_spec(
        ba, num_lanes=tpu_info.num_lanes, tpu_generation=tpu_info.generation
    )

    def estimate(config):
      nm = kernel.align_up(spec.m_padded, config.tile_m) // config.tile_m
      nn = spec.n_padded // config.tile_n
      nk = spec.k_padded // config.tile_k
      n_major = pallas_mosaic_tpu._tile_n_major(
          spec=spec,
          tile_k=config.tile_k,
          nm=nm,
          nn=nn,
          num_cores=tpu_info.num_cores,
      )
      return kernel.estimate_vmem_bytes(
          config.tile_m,
          config.tile_k,
          config.tile_n,
          spec.itemsize,
          single_k_step=(nk == 1),
          return_residuals=return_residuals,
          fused_weights_3d=spec.fused_weights_3d,
          cache_fused_w=kernel.uses_fused_w_cache(
              fused_weights_3d=spec.fused_weights_3d,
              nk=nk,
              n_major=n_major,
              nn=nn,
          ),
      )

    vmem_budget = int(
        pallas_mosaic_tpu._VMEM_BUDGET_FRACTION * tpu_info.vmem_capacity_bytes
    )
    largest = max(ba.autotuning_configs, key=estimate)
    for config in {ba.heuristics_config, largest}:
      with self.subTest(config=config):
        self.assertLessEqual(estimate(config), vmem_budget)
        fn = functools.partial(
            pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=config),
            activation=activation,
            return_residuals=return_residuals,
        )
        jax.jit(fn).lower(x, weights).compile()

  @parameterized.product(
      shape=((128, 384, 128), (128, 384, 256), (300, 300, 300)),
      return_residuals=(False, True),
  )
  def test_multi_k_steps_matches_reference(
      self, shape: tuple[int, int, int], return_residuals: bool
  ):
    m_dim, k_dim, n_dim = shape
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(99), 3)
    lhs = jax.random.normal(rng0, (m_dim, k_dim), dtype=jnp.bfloat16)
    weights = (
        jax.random.normal(rng1, (k_dim, 2, n_dim), dtype=jnp.bfloat16) / 20
    )
    cfg = pallas_mosaic_tpu.Config(tile_m=128, tile_k=128, tile_n=128)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=cfg)
    ref_op = base.GatedLinearUnit()

    out = glu_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    ref = ref_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    chex.assert_trees_all_close(out, ref, atol=5e-2, rtol=2e-2)

    if not return_residuals:
      dout = jax.random.normal(rng2, (m_dim, n_dim), dtype=jnp.bfloat16)
      _, vjp_fn = jax.vjp(
          functools.partial(glu_op, activation=jax.nn.silu), lhs, weights
      )
      _, vjp_ref_fn = jax.vjp(
          functools.partial(ref_op, activation=jax.nn.silu), lhs, weights
      )
      chex.assert_trees_all_close(
          vjp_fn(dout), vjp_ref_fn(dout), atol=1e-1, rtol=3e-2
      )

  @parameterized.parameters(False, True)
  def test_n_major_single_k_matches_reference(self, return_residuals: bool):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(101), 3)
    lhs = jax.random.normal(rng0, (512, 128), dtype=jnp.bfloat16)
    weights = jax.random.normal(rng1, (128, 2, 256), dtype=jnp.bfloat16) / 12.0
    cfg = pallas_mosaic_tpu.Config(tile_m=128, tile_k=128, tile_n=128)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=cfg)
    ref_op = base.GatedLinearUnit()
    out = glu_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    ref = ref_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    chex.assert_trees_all_close(out, ref, atol=5e-2, rtol=2e-2)

    if not return_residuals:
      dout = jax.random.normal(rng2, (512, 256), dtype=jnp.bfloat16)
      _, vjp_fn = jax.vjp(
          functools.partial(glu_op, activation=jax.nn.silu), lhs, weights
      )
      _, vjp_ref_fn = jax.vjp(
          functools.partial(ref_op, activation=jax.nn.silu), lhs, weights
      )
      chex.assert_trees_all_close(
          vjp_fn(dout), vjp_ref_fn(dout), atol=1e-1, rtol=3e-2
      )

  def test_return_residuals_unaligned_with_batch(self):
    rng0, rng1 = jax.random.split(jax.random.PRNGKey(123))
    lhs = jax.random.normal(rng0, (2, 100, 70), dtype=jnp.bfloat16)
    weights = jax.random.normal(rng1, (70, 2, 150), dtype=jnp.bfloat16) / 10.0

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    out, res = glu_op(lhs, weights, activation=None, return_residuals=True)
    out_ref, res_ref = ref_op(
        lhs, weights, activation=None, return_residuals=True
    )

    self.assertEqual(out.shape, (2, 100, 150))
    self.assertEqual(res.shape, (2, 100, 2, 150))
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)
    chex.assert_trees_all_close(res, res_ref, atol=5e-2, rtol=2e-2)

  @parameterized.parameters((0, 64, 128), (128, 0, 128), (128, 64, 0))
  def test_empty_dimensions_with_residuals(self, m_dim, k_dim, n_dim):
    lhs = jnp.zeros((m_dim, k_dim), dtype=jnp.bfloat16)
    weights = jnp.zeros((k_dim, 2, n_dim), dtype=jnp.bfloat16)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    out, res = glu_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=True
    )
    self.assertEqual(out.shape, (m_dim, n_dim))
    self.assertEqual(res.shape, (m_dim, 2, n_dim))
    chex.assert_trees_all_equal(
        out, jnp.zeros((m_dim, n_dim), dtype=jnp.bfloat16)
    )
    chex.assert_trees_all_equal(
        res, jnp.zeros((m_dim, 2, n_dim), dtype=jnp.bfloat16)
    )

  @parameterized.product(
      return_residuals=(False, True),
      config=(
          None,
          pallas_mosaic_tpu.Config(tile_m=128, tile_k=512, tile_n=256),
      ),
  )
  def test_fused_3d_weights_matches_reference(
      self, return_residuals: bool, config: pallas_mosaic_tpu.Config | None
  ):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(2026), 3)
    lhs = jax.random.normal(rng0, (256, 1024), dtype=jnp.bfloat16)
    weights = jax.random.normal(rng1, (1024, 2, 512), dtype=jnp.bfloat16) / 32.0
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=config)
    ref_op = base.GatedLinearUnit()

    out = glu_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    ref = ref_op(
        lhs, weights, activation=jax.nn.silu, return_residuals=return_residuals
    )
    chex.assert_trees_all_close(out, ref, atol=5e-2, rtol=2e-2)

    if not return_residuals:
      dout = jax.random.normal(rng2, (256, 512), dtype=jnp.bfloat16)
      _, vjp_fn = jax.vjp(
          functools.partial(glu_op, activation=jax.nn.silu), lhs, weights
      )
      _, vjp_ref_fn = jax.vjp(
          functools.partial(ref_op, activation=jax.nn.silu), lhs, weights
      )
      chex.assert_trees_all_close(
          vjp_fn(dout), vjp_ref_fn(dout), atol=1e-1, rtol=3e-2
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_3d_tb_gt_1_fwd_only",
          x_shape=(16, 256, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=False,
      ),
      dict(
          testcase_name="bf16_3d_tb_gt_1",
          x_shape=(16, 256, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
      ),
      dict(
          testcase_name="f32_3d_tuple_weights",
          x_shape=(8, 256, 64),
          n_dim=256,
          dtype=jnp.float32,
          activation=jax.nn.sigmoid,
          return_residuals=True,
          use_tuple_weights=True,
      ),
      dict(
          testcase_name="f16_3d_batched",
          x_shape=(8, 256, 64),
          n_dim=128,
          dtype=jnp.float16,
          activation=jax.nn.silu,
          return_residuals=True,
      ),
      dict(
          testcase_name="bf16_4d_leading_batch",
          x_shape=(2, 8, 256, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
      ),
      dict(
          testcase_name="bf16_prime_batch_tb_1",
          x_shape=(3, 256, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
      ),
      dict(
          testcase_name="bf16_unaligned_m_k_n",
          x_shape=(8, 192, 60),
          n_dim=150,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
      ),
      dict(
          testcase_name="bf16_n_major_4d_grid",
          x_shape=(3, 256, 64),
          n_dim=256,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
          config=pallas_mosaic_tpu.Config(tile_m=128, tile_k=64, tile_n=128),
      ),
      dict(
          testcase_name="bf16_multi_k_batched",
          x_shape=(8, 256, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
          config=pallas_mosaic_tpu.Config(tile_m=128, tile_k=32, tile_n=128),
      ),
      dict(
          testcase_name="bf16_batched_cdiv_tail",
          x_shape=(8, 384, 64),
          n_dim=128,
          dtype=jnp.bfloat16,
          activation=jax.nn.silu,
          return_residuals=True,
          config=pallas_mosaic_tpu.Config(tile_m=256, tile_k=64, tile_n=128),
      ),
  )
  def test_batched_small_k_matches_reference(
      self,
      *,
      x_shape: tuple[int, ...],
      n_dim: int,
      dtype: jax.typing.DTypeLike,
      activation,
      return_residuals: bool,
      use_tuple_weights: bool = False,
      config: pallas_mosaic_tpu.Config | None = None,
  ):
    k_dim = x_shape[-1]
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(314), 3)
    lhs = jax.random.normal(rng0, x_shape, dtype=dtype)
    weights = jax.random.normal(rng1, (k_dim, 2, n_dim), dtype=dtype) / 8.0
    if use_tuple_weights:
      weights = jnp.unstack(weights, axis=1)

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=config)
    ref_op = base.GatedLinearUnit()

    result = jax.jit(
        functools.partial(
            glu_op, activation=activation, return_residuals=return_residuals
        )
    )(lhs, weights)
    ref_result = jax.jit(
        functools.partial(
            ref_op, activation=activation, return_residuals=return_residuals
        )
    )(lhs, weights)
    atol = 5e-2 if dtype != jnp.float32 else 1e-2
    rtol = 2e-2 if dtype != jnp.float32 else 1e-2
    chex.assert_trees_all_close(result, ref_result, atol=atol, rtol=rtol)

    dout = jax.random.normal(rng2, (*x_shape[:-1], n_dim), dtype=dtype)
    _, vjp_fn = jax.vjp(
        functools.partial(glu_op, activation=activation), lhs, weights
    )
    _, vjp_ref_fn = jax.vjp(
        functools.partial(ref_op, activation=activation), lhs, weights
    )
    grad_atol = 1e-1 if dtype != jnp.float32 else 2e-2
    grad_rtol = 3e-2 if dtype != jnp.float32 else 1e-2
    chex.assert_trees_all_close(
        vjp_fn(dout), vjp_ref_fn(dout), atol=grad_atol, rtol=grad_rtol
    )

  def test_batched_small_k_avoids_x_transpose_copy(self):
    lhs = jax.ShapeDtypeStruct((64, 256, 64), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((64, 2, 128), jnp.bfloat16)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    fn = functools.partial(glu_op, activation=jax.nn.silu)
    hlo = jax.jit(fn).lower(lhs, weights).compile().as_text()
    assert hlo is not None
    self.assertNotIn("transpose(", hlo)

  @parameterized.parameters(
      jax.nn.silu,
      copy.deepcopy(jax.nn.silu),
      jax.nn.sigmoid,
      copy.deepcopy(jax.nn.sigmoid),
  )
  def test_float32_bf16_preset_tight_numerics(self, activation):
    rng0, rng1 = jax.random.split(jax.random.PRNGKey(271))
    # Unscaled N(0, 1) produces large negative gate values exercising the
    # sigmoid/silu tail where tpu.logistic tanh approximation loses precision.
    lhs = jax.random.normal(rng0, (256, 384), dtype=jnp.float32)
    weights = jax.random.normal(rng1, (384, 2, 768), dtype=jnp.float32)
    precision = jax.lax.DotAlgorithmPreset.BF16_BF16_F32

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    out = jax.jit(
        functools.partial(glu_op, activation=activation, precision=precision)
    )(lhs, weights)
    out_ref = jax.jit(
        functools.partial(ref_op, activation=activation, precision=precision)
    )(lhs, weights)

    pct_close = float(jnp.mean(jnp.isclose(out, out_ref, rtol=1e-5, atol=1e-8)))
    self.assertGreaterEqual(pct_close, 0.99)
    chex.assert_trees_all_close(out, out_ref, rtol=1e-4, atol=1e-4)

  def test_return_residuals_vjp_uses_major_gate_up_axis(self):
    lhs = jax.ShapeDtypeStruct((512, 128), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((128, 2, 256), jnp.bfloat16)
    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()

    def loss_fn(x, w):
      return jnp.sum(glu_op(x, w, activation=jax.nn.silu))

    hlo = (
        jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
        .lower(lhs, weights)
        .compile()
        .as_text()
    )
    assert hlo is not None
    self.assertIn("bf16[2,512,256]", hlo)

  @parameterized.named_parameters(
      dict(
          testcase_name="odd_256_n_major_cached_w",
          m_dim=4352,
          k_dim=384,
          n_dim=1536,
          dtype=jnp.bfloat16,
          config=None,
      ),
      dict(
          testcase_name="sub_128_tail_nn1_cached_w",
          m_dim=272,
          k_dim=384,
          n_dim=768,
          dtype=jnp.float32,
          config=pallas_mosaic_tpu.Config(tile_m=256, tile_k=384, tile_n=768),
      ),
      dict(
          testcase_name="m_smaller_than_tile_m",
          m_dim=17,
          k_dim=128,
          n_dim=128,
          dtype=jnp.bfloat16,
          config=pallas_mosaic_tpu.Config(tile_m=128, tile_k=128, tile_n=128),
      ),
  )
  def test_cdiv_tail_and_cached_fused_weights_matches_reference(
      self,
      m_dim: int,
      k_dim: int,
      n_dim: int,
      dtype: jax.typing.DTypeLike,
      config: pallas_mosaic_tpu.Config | None,
  ):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(404), 3)
    lhs = jax.random.normal(rng0, (m_dim, k_dim), dtype=dtype)
    weights = jax.random.normal(rng1, (k_dim, 2, n_dim), dtype=dtype) / 24.0
    dout = jax.random.normal(rng2, (m_dim, n_dim), dtype=dtype)

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit(config=config)
    ref_op = base.GatedLinearUnit()

    atol = 5e-2 if dtype != jnp.float32 else 1e-2
    rtol = 2e-2 if dtype != jnp.float32 else 1e-2
    for return_residuals in (False, True):
      out = jax.jit(
          functools.partial(
              glu_op, activation=jax.nn.silu, return_residuals=return_residuals
          )
      )(lhs, weights)
      ref = jax.jit(
          functools.partial(
              ref_op, activation=jax.nn.silu, return_residuals=return_residuals
          )
      )(lhs, weights)
      chex.assert_trees_all_close(out, ref, atol=atol, rtol=rtol)

    _, vjp_fn = jax.vjp(
        functools.partial(glu_op, activation=jax.nn.silu), lhs, weights
    )
    _, vjp_ref_fn = jax.vjp(
        functools.partial(ref_op, activation=jax.nn.silu), lhs, weights
    )
    grad_atol = 1e-1 if dtype != jnp.float32 else 2e-2
    grad_rtol = 3e-2 if dtype != jnp.float32 else 1e-2
    chex.assert_trees_all_close(
        vjp_fn(dout), vjp_ref_fn(dout), atol=grad_atol, rtol=grad_rtol
    )

  def test_3d_fused_weights_vjp_unpacks_on_tpu(self):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(505), 3)
    lhs = jax.random.normal(rng0, (8, 256, 128), dtype=jnp.bfloat16)
    weights = jax.random.normal(rng1, (128, 2, 512), dtype=jnp.bfloat16) / 16.0
    dout = jax.random.normal(rng2, (8, 256, 512), dtype=jnp.bfloat16)

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    self.assertIsInstance(
        glu_op.vjp, pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnitVjp
    )
    ref_op = base.GatedLinearUnit()

    out, vjp_fn = jax.vjp(
        functools.partial(glu_op, activation=jax.nn.silu), lhs, weights
    )
    out_ref, vjp_ref_fn = jax.vjp(
        functools.partial(ref_op, activation=jax.nn.silu), lhs, weights
    )
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)
    chex.assert_trees_all_close(
        vjp_fn(dout), vjp_ref_fn(dout), atol=1e-1, rtol=3e-2
    )

    def loss_fn(x, w):
      return jnp.sum(glu_op(x, w, activation=jax.nn.silu))

    hlo = (
        jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
        .lower(lhs, weights)
        .compile()
        .as_text()
    )
    self.assertIsNotNone(hlo)
    self.assertIn("stack", hlo)

  @parameterized.product(
      dtype=(jnp.bfloat16, jnp.float32),
      precision=(jax.lax.Precision.HIGH, jax.lax.Precision.HIGHEST),
      batch_dim=((), (2, 3, 1)),
  )
  def test_explicit_vjp_matches_base_tightly_on_tpu(
      self, dtype, precision, batch_dim
  ):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(0), 3)
    x = jax.random.normal(rng0, batch_dim + (2, 3), dtype=dtype)
    w = jax.random.normal(rng1, (3, 2, 5), dtype=dtype)
    do = jax.random.normal(rng2, batch_dim + (2, 5), dtype=dtype)
    f = functools.partial(
        base.GatedLinearUnit(
            vjp=pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnitVjp()
        ),
        activation=jax.nn.swish,
        precision=precision,
    )
    f_ref = functools.partial(
        base.GatedLinearUnit(),
        activation=jax.nn.swish,
        precision=precision,
    )
    out, vjp_fn = jax.vjp(f, x, w)
    out_ref, vjp_ref_fn = jax.vjp(f_ref, x, w)
    dx, dw = vjp_fn(do)
    dx_ref, dw_ref = vjp_ref_fn(do)
    chex.assert_trees_all_close(out, out_ref)
    chex.assert_trees_all_close(dw, dw_ref, atol=2e-6)
    chex.assert_trees_all_close(dx, dx_ref, atol=2e-6)

  @parameterized.parameters(
      (jnp.float32, jnp.bfloat16),
      (jnp.bfloat16, jnp.float32),
  )
  def test_explicit_vjp_mixed_dtypes_on_tpu(self, x_dtype, w_dtype):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(1), 3)
    x = jax.random.normal(rng0, (4, 8), dtype=x_dtype)
    w = jax.random.normal(rng1, (8, 2, 16), dtype=w_dtype)
    do = jax.random.normal(rng2, (4, 16), dtype=x_dtype)
    f = functools.partial(
        base.GatedLinearUnit(
            vjp=pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnitVjp()
        ),
        activation=jax.nn.silu,
        precision=jax.lax.Precision.HIGH,
    )
    f_ref = functools.partial(
        base.GatedLinearUnit(),
        activation=jax.nn.silu,
        precision=jax.lax.Precision.HIGH,
    )
    out, vjp_fn = jax.vjp(f, x, w)
    out_ref, vjp_ref_fn = jax.vjp(f_ref, x, w)
    dx, dw = vjp_fn(do)
    dx_ref, dw_ref = vjp_ref_fn(do)
    self.assertEqual(dx.dtype, x_dtype)
    self.assertEqual(dw.dtype, w_dtype)
    chex.assert_trees_all_close(out, out_ref)
    chex.assert_trees_all_close(dx, dx_ref, atol=1e-2, rtol=1e-2)
    chex.assert_trees_all_close(dw, dw_ref, atol=1e-2, rtol=1e-2)

  @parameterized.parameters(((0, None),), ((0, 0),))
  def test_vmap_fused_weights_vjp_matches_reference(self, in_axes):
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(606), 3)
    b, m, k, n = 4, 128, 256, 256
    lhs = jax.random.normal(rng0, (b, m, k), dtype=jnp.bfloat16)
    w_shape = (k, 2, n) if in_axes[1] is None else (b, k, 2, n)
    weights = jax.random.normal(rng1, w_shape, dtype=jnp.bfloat16) / 16.0
    dout = jax.random.normal(rng2, (b, m, n), dtype=jnp.bfloat16)

    glu_op = pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
    ref_op = base.GatedLinearUnit()

    fn = jax.vmap(
        functools.partial(glu_op, activation=jax.nn.silu), in_axes=in_axes
    )
    ref_fn = jax.vmap(
        functools.partial(ref_op, activation=jax.nn.silu), in_axes=in_axes
    )
    out, vjp_fn = jax.vjp(fn, lhs, weights)
    out_ref, vjp_ref_fn = jax.vjp(ref_fn, lhs, weights)
    chex.assert_trees_all_close(out, out_ref, atol=5e-2, rtol=2e-2)
    chex.assert_trees_all_close(
        vjp_fn(dout), vjp_ref_fn(dout), atol=1e-1, rtol=3e-2
    )


if __name__ == "__main__":
  absltest.main()
