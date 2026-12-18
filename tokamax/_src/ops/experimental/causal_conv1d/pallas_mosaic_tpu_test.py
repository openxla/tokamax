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
"""Tests for the Pallas Mosaic TPU causal depthwise 1D convolution op."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src.ops.experimental.causal_conv1d import api
from tokamax._src.ops.experimental.causal_conv1d import base
from tokamax._src.ops.experimental.causal_conv1d import pallas_mosaic_tpu
from tokamax._src.ops.experimental.causal_conv1d import pallas_mosaic_tpu_kernel
from tokamax._src.ops.experimental.causal_conv1d import test_base
from tokamax.ops.experimental import tpu as tokamax_experimental_tpu


def _interpret() -> bool:
  return jax.default_backend() != "tpu"


def _make_op(
    config: pallas_mosaic_tpu.Config | None = None,
) -> pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d:
  return pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d(
      config=config, interpret=_interpret()
  )


class PallasMosaicTpuCausalConv1dTest(parameterized.TestCase):

  def test_experimental_tpu_exports(self):
    self.assertIs(
        tokamax_experimental_tpu.CausalConv1d,
        pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d,
    )
    self.assertIs(
        tokamax_experimental_tpu.CausalConv1dConfig,
        pallas_mosaic_tpu.Config,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="split_qkv_f32_single_block",
          batch=2,
          seq_len=16,
          split_sizes=(128, 128, 128),
          masked_splits=(False, True, True),
          kernel_size=4,
          activation="silu",
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
          y_atol=1e-5,
          g_atol=1e-4,
      ),
      dict(
          testcase_name="split_qkv_bf16_k1",
          batch=2,
          seq_len=48,
          split_sizes=(128, 128, 256),
          masked_splits=(False, True, True),
          kernel_size=1,
          activation="silu",
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          y_atol=2e-2,
          g_atol=1e-1,
      ),
      dict(
          testcase_name="split_qkv_bf16_k2",
          batch=2,
          seq_len=48,
          split_sizes=(128, 128, 256),
          masked_splits=(False, True, True),
          kernel_size=2,
          activation="silu",
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          y_atol=2e-2,
          g_atol=1e-1,
      ),
      dict(
          testcase_name="split_qkv_bf16_f32_weights_no_mask",
          batch=2,
          seq_len=48,
          split_sizes=(128, 128, 256),
          masked_splits=None,
          kernel_size=4,
          activation="silu",
          with_mask=False,
          block_s=16,
          block_c=128,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.float32,
          y_atol=2e-2,
          g_atol=1e-1,
      ),
      dict(
          testcase_name="split_qkv_bf16_k8_max_width",
          batch=1,
          seq_len=32,
          split_sizes=(128, 128, 128),
          masked_splits=(False, True, True),
          kernel_size=8,
          activation="silu",
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          y_atol=2e-2,
          g_atol=2e-1,
      ),
      dict(
          testcase_name="split_qkv_multi_subtile",
          batch=1,
          seq_len=256,
          split_sizes=(256, 256, 512),
          masked_splits=(False, True, True),
          kernel_size=4,
          activation="silu",
          with_mask=True,
          block_s=128,
          block_c=256,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          y_atol=2e-2,
          g_atol=2e-1,
      ),
      dict(
          testcase_name="split_2way_no_activation_masked_first",
          batch=2,
          seq_len=32,
          split_sizes=(128, 256),
          masked_splits=(True, False),
          kernel_size=4,
          activation=None,
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
          y_atol=1e-5,
          g_atol=1e-4,
      ),
      dict(
          testcase_name="unsplit_silu_no_mask",
          batch=2,
          seq_len=64,
          split_sizes=None,
          masked_splits=None,
          kernel_size=4,
          activation="silu",
          with_mask=False,
          block_s=32,
          block_c=128,
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          y_atol=2e-2,
          g_atol=1e-1,
      ),
      dict(
          testcase_name="unsplit_no_activation_with_mask",
          batch=2,
          seq_len=32,
          split_sizes=None,
          masked_splits=None,
          kernel_size=4,
          activation=None,
          with_mask=True,
          block_s=16,
          block_c=128,
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
          y_atol=1e-5,
          g_atol=1e-4,
      ),
  )
  def test_fwd_and_vjp_match_xla(
      self,
      batch,
      seq_len,
      split_sizes,
      masked_splits,
      kernel_size,
      activation,
      with_mask,
      block_s,
      block_c,
      x_dtype,
      w_dtype,
      y_atol,
      g_atol,
  ):
    channels = sum(split_sizes) if split_sizes is not None else 256
    x, kernel, mask = test_base.make_inputs(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        kernel_size=kernel_size,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
        with_mask=with_mask,
        seed=10 + seq_len + kernel_size,
    )
    dout = test_base.make_cotangents(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        split_sizes=split_sizes,
        dtype=x_dtype,
        seed=40 + kernel_size,
    )
    cfg = pallas_mosaic_tpu.Config(block_s=block_s, block_c=block_c)
    op = _make_op(cfg)
    ref = base.CausalConv1d()

    def call(fn, xi, wi):
      return fn(
          xi,
          wi,
          activation=activation,
          split_sizes=split_sizes,
          mask=mask,
          masked_splits=masked_splits,
          dtype=x_dtype,
      )

    ref_out, vj_ref = jax.vjp(lambda xi, wi: call(ref, xi, wi), x, kernel)
    pal_out, vj_pal = jax.vjp(lambda xi, wi: call(op, xi, wi), x, kernel)
    ref_parts = ref_out if isinstance(ref_out, tuple) else (ref_out,)
    pal_parts = pal_out if isinstance(pal_out, tuple) else (pal_out,)
    y_rtol = 1e-5 if x_dtype == jnp.float32 else 1e-2
    g_rtol = 1e-4 if x_dtype == jnp.float32 else 2e-2
    for pa, ra in zip(pal_parts, ref_parts, strict=True):
      np.testing.assert_allclose(
          np.asarray(pa, np.float32),
          np.asarray(ra, np.float32),
          atol=y_atol,
          rtol=y_rtol,
      )
    dx_ref, dw_ref = vj_ref(dout)
    dx_pal, dw_pal = vj_pal(dout)
    self.assertEqual(dx_pal.dtype, x.dtype)
    self.assertEqual(dw_pal.dtype, kernel.dtype)
    np.testing.assert_allclose(
        np.asarray(dx_pal, np.float32),
        np.asarray(dx_ref, np.float32),
        atol=g_atol,
        rtol=g_rtol,
    )
    np.testing.assert_allclose(
        np.asarray(dw_pal, np.float32),
        np.asarray(dw_ref, np.float32),
        atol=g_atol,
        rtol=g_rtol,
    )

  def test_autotuning_configs_match_xla(self):
    x, kernel, mask = test_base.make_inputs(
        batch=1,
        seq_len=16,
        channels=256,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=5,
    )
    op = _make_op()
    bound = op.bind(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128),
        mask=mask,
        masked_splits=(False, True),
    )
    configs = bound.autotuning_configs
    self.assertNotEmpty(configs)
    expected = base.CausalConv1d()(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128),
        mask=mask,
        masked_splits=(False, True),
    )
    for config in configs:
      with self.subTest(config=config):
        actual = op.replace(config=config)(
            x,
            kernel,
            activation="silu",
            split_sizes=(128, 128),
            mask=mask,
            masked_splits=(False, True),
        )
        for a, e in zip(actual, expected, strict=True):
          np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5)

  def test_jit(self):
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=32,
        channels=512,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=19,
    )
    op = _make_op(pallas_mosaic_tpu.Config(block_s=16, block_c=128))
    ref = base.CausalConv1d()

    @functools.partial(jax.jit, static_argnums=2)
    def loss_fn(xi, wi, fn):
      q, k, v = fn(
          xi,
          wi,
          activation="silu",
          split_sizes=(128, 128, 256),
          mask=mask,
          masked_splits=(False, True, True),
      )
      return jnp.sum(q) + jnp.sum(k) + jnp.sum(v)

    gx_pal, gw_pal = jax.grad(lambda a, b: loss_fn(a, b, op), argnums=(0, 1))(
        x, kernel
    )
    gx_ref, gw_ref = jax.grad(lambda a, b: loss_fn(a, b, ref), argnums=(0, 1))(
        x, kernel
    )
    np.testing.assert_allclose(gx_pal, gx_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gw_pal, gw_ref, rtol=1e-4, atol=1e-4)

  def test_jit_and_remat(self):
    if jax.default_backend() != "tpu":
      self.skipTest(
          "Pallas TPU interpret mode emits IO effects unsupported by"
          " jax.checkpoint."
      )
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=32,
        channels=512,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=19,
    )
    op = _make_op(pallas_mosaic_tpu.Config(block_s=16, block_c=128))
    ref = base.CausalConv1d()

    @functools.partial(jax.jit, static_argnums=2)
    def loss_fn(xi, wi, fn):
      def block(a, b):
        q, k, v = fn(
            a,
            b,
            activation="silu",
            split_sizes=(128, 128, 256),
            mask=mask,
            masked_splits=(False, True, True),
        )
        return jnp.sum(q) + jnp.sum(k) + jnp.sum(v)

      return jax.checkpoint(block)(xi, wi)

    gx_pal, gw_pal = jax.grad(lambda a, b: loss_fn(a, b, op), argnums=(0, 1))(
        x, kernel
    )
    gx_ref, gw_ref = jax.grad(lambda a, b: loss_fn(a, b, ref), argnums=(0, 1))(
        x, kernel
    )
    np.testing.assert_allclose(gx_pal, gx_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gw_pal, gw_ref, rtol=1e-4, atol=1e-4)

  def test_unsupported_inputs_raise_not_implemented(self):
    op = _make_op()
    x = jnp.zeros((1, 16, 256), jnp.bfloat16)
    w = jnp.zeros((4, 1, 256), jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      op(x, jnp.zeros((9, 1, 256), jnp.bfloat16))
    with self.assertRaises(NotImplementedError):
      op(jnp.zeros((1, 12, 256), jnp.bfloat16), w)
    with self.assertRaises(NotImplementedError):
      op(x, w, split_sizes=(64, 192))
    with self.assertRaises(NotImplementedError):
      op(x.astype(jnp.float16), w.astype(jnp.float16))
    with self.assertRaises(NotImplementedError):
      op(jnp.zeros((0, 16, 256), jnp.bfloat16), w)
    with self.assertRaises(NotImplementedError):
      _make_op(pallas_mosaic_tpu.Config(block_s=32, block_c=128))(x, w)
    with self.assertRaises(NotImplementedError):
      _make_op(pallas_mosaic_tpu.Config(block_s=16, block_c=512))(x, w)

  def test_16_sublane_and_v7x_f32_heuristics(self):
    op = pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d(bypass_device_check=True)
    x_bf16 = jax.ShapeDtypeStruct((1, 32, 256), jnp.bfloat16)
    w_bf16 = jax.ShapeDtypeStruct((4, 1, 256), jnp.bfloat16)
    with (
        mock.patch.object(
            pallas_mosaic_tpu_kernel, "tpu_tile_shape", return_value=(16, 128)
        ),
        mock.patch.object(
            pallas_mosaic_tpu_kernel, "tpu_sublane_tiling", return_value=16
        ),
        mock.patch.object(pallas_mosaic_tpu, "_tpu_generation", return_value=8),
    ):
      ba = op.bind(x_bf16, w_bf16)
      configs = ba.autotuning_configs
      self.assertNotEmpty(configs)
      for cfg in configs:
        self.assertEqual(cfg.block_s % 16, 0)
      with self.assertRaises(NotImplementedError):
        pallas_mosaic_tpu._check_tpu_supported(
            x_bf16,
            w_bf16,
            split_sizes=None,
            dtype=jnp.dtype(jnp.bfloat16),
            config=pallas_mosaic_tpu.Config(block_s=8, block_c=128),
        )

    x_f32 = jax.ShapeDtypeStruct((1, 1024, 2048), jnp.float32)
    w_f32 = jax.ShapeDtypeStruct((4, 1, 2048), jnp.float32)
    with (
        mock.patch.object(
            pallas_mosaic_tpu_kernel, "tpu_tile_shape", return_value=(8, 128)
        ),
        mock.patch.object(
            pallas_mosaic_tpu_kernel, "tpu_sublane_tiling", return_value=8
        ),
        mock.patch.object(pallas_mosaic_tpu, "_tpu_generation", return_value=7),
    ):
      cfg_f32 = op.bind(x_f32, w_f32).heuristics_config
      self.assertLessEqual(
          6 * cfg_f32.block_s * cfg_f32.block_c * 4,
          pallas_mosaic_tpu._MAX_TILE_VMEM_BYTES,
      )

  def test_int_mask_default_masked_splits_mixed_dtype_and_trailing_nan_fwd(
      self,
  ):
    x, kernel, mask_bool = test_base.make_inputs(
        batch=2,
        seq_len=32,
        channels=256,
        kernel_size=4,
        x_dtype=jnp.bfloat16,
        w_dtype=jnp.float32,
        with_mask=True,
        seed=53,
    )
    assert mask_bool is not None
    mask_int = mask_bool.astype(jnp.int32)
    op = _make_op(pallas_mosaic_tpu.Config(block_s=16, block_c=128))
    ref = base.CausalConv1d()
    pal = op(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128),
        mask=mask_int,
        dtype=jnp.float32,
    )
    exp = ref(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128),
        mask=mask_int,
        dtype=jnp.float32,
    )
    assert isinstance(pal, tuple) and isinstance(exp, tuple)
    for pa, ra in zip(pal, exp, strict=True):
      self.assertEqual(pa.dtype, jnp.float32)
      np.testing.assert_allclose(pa, ra, rtol=1e-5, atol=1e-5)

    # Trailing masked NaNs in x stay masked to 0 in forward output.
    trailing_mask = (jnp.arange(32)[None, :] < 24).repeat(2, axis=0)
    x_nan = x.at[:, 24:, :].set(jnp.nan)
    out_nan = op(
        x_nan,
        kernel.astype(jnp.bfloat16),
        activation="silu",
        mask=trailing_mask,
    )
    assert isinstance(out_nan, jax.Array)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_nan))))
    self.assertTrue(bool(jnp.all(out_nan[:, 24:, :] == 0.0)))

  def test_shard_map_check_vma_true(self):
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=32,
        channels=256,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=61,
    )
    assert mask is not None
    op = _make_op(pallas_mosaic_tpu.Config(block_s=16, block_c=128))
    ref = base.CausalConv1d()
    mesh = Mesh(np.array([jax.devices()[0]]), ("dp",))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("dp", None, None), P(None, None, None), P("dp", None)),
        out_specs=P("dp", None, None),
        check_vma=True,
    )
    def _run(xi, wi, mi):
      return op(xi, wi, activation="silu", mask=mi)

    actual = _run(x, kernel, mask)
    expected = ref(x, kernel, activation="silu", mask=mask)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  def test_mosaic_tpu_aot_lowering_production_shape(self):
    x = jax.ShapeDtypeStruct((8, 8192, 8192), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((4, 1, 8192), jnp.bfloat16)
    m = jax.ShapeDtypeStruct((8, 8192), jnp.bool_)
    dq = jax.ShapeDtypeStruct((8, 8192, 2048), jnp.bfloat16)
    dk = jax.ShapeDtypeStruct((8, 8192, 2048), jnp.bfloat16)
    dv = jax.ShapeDtypeStruct((8, 8192, 4096), jnp.bfloat16)
    op = pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d(bypass_device_check=True)

    def run_both(xi, wi, mi, dqi, dki, dvi):
      out, vj = jax.vjp(
          lambda a, b: op(
              a,
              b,
              activation="silu",
              split_sizes=(2048, 2048, 4096),
              mask=mi,
              masked_splits=(False, True, True),
              dtype=jnp.bfloat16,
          ),
          xi,
          wi,
      )
      return out, vj((dqi, dki, dvi))

    exported = jax.export.export(jax.jit(run_both), platforms=("tpu",))(
        x, w, m, dq, dk, dv
    )
    mlir = exported.mlir_module()
    self.assertIn("causal_conv1d_silu_fwd", mlir)

  @parameterized.parameters(jnp.bfloat16, jnp.float32)
  def test_api_mosaic_tpu_on_hardware(self, x_dtype):
    if jax.default_backend() != "tpu":
      self.skipTest("Hardware Mosaic TPU test requires TPU backend.")
    seq_len = 2048
    split_sizes = (2048, 2048, 2048)
    channels = sum(split_sizes)
    x, kernel, mask = test_base.make_inputs(
        batch=1,
        seq_len=seq_len,
        channels=channels,
        kernel_size=4,
        x_dtype=x_dtype,
        with_mask=True,
        seed=81,
    )
    dq, dk, dv = test_base.make_cotangents(
        batch=1,
        seq_len=seq_len,
        channels=channels,
        split_sizes=split_sizes,
        dtype=x_dtype,
        seed=84,
    )
    ref_out, vj_ref = jax.vjp(
        lambda xi, wi: api.causal_conv1d(
            xi,
            wi,
            activation="silu",
            split_sizes=split_sizes,
            mask=mask,
            masked_splits=(False, True, True),
            implementation="xla",
        ),
        x,
        kernel,
    )
    tpu_out, vj_tpu = jax.vjp(
        lambda xi, wi: api.causal_conv1d(
            xi,
            wi,
            activation="silu",
            split_sizes=split_sizes,
            mask=mask,
            masked_splits=(False, True, True),
            implementation="mosaic_tpu",
        ),
        x,
        kernel,
    )
    y_atol, y_rtol = (1e-5, 1e-5) if x_dtype == jnp.float32 else (2e-2, 1e-2)
    g_atol, g_rtol = (1e-4, 1e-4) if x_dtype == jnp.float32 else (2e-1, 2e-2)
    for pa, ra in zip(tpu_out, ref_out, strict=True):
      np.testing.assert_allclose(
          np.asarray(pa, np.float32),
          np.asarray(ra, np.float32),
          atol=y_atol,
          rtol=y_rtol,
      )
    dx_ref, dw_ref = vj_ref((dq, dk, dv))
    dx_tpu, dw_tpu = vj_tpu((dq, dk, dv))
    np.testing.assert_allclose(
        np.asarray(dx_tpu, np.float32),
        np.asarray(dx_ref, np.float32),
        atol=g_atol,
        rtol=g_rtol,
    )
    np.testing.assert_allclose(
        np.asarray(dw_tpu, np.float32),
        np.asarray(dw_ref, np.float32),
        atol=g_atol,
        rtol=g_rtol,
    )


if __name__ == "__main__":
  absltest.main()
