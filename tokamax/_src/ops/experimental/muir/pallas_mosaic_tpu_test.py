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
"""Tests for the Pallas/Mosaic TPU Muir linear attention kernel."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.muir import api
from tokamax._src.ops.experimental.muir import pallas_mosaic_tpu
from tokamax._src.ops.experimental.muir import pallas_mosaic_tpu_kernel as kernel
from tokamax._src.ops.experimental.muir import reference
from tokamax._src.ops.experimental.muir import test_base


class PallasMosaicTpuMuirAttentionTest(test_base.MuirAttentionTestBase):
  default_chunk_size = 128

  def setUp(self):
    super().setUp()
    if jax.default_backend() == "gpu":
      self.skipTest("Pallas Mosaic TPU kernel test only runs on TPU or CPU.")
    self._use_interpret = jax.default_backend() != "tpu"
    self.op_fn = lambda *args, **kwargs: kernel.muir_pl_chunkwise(
        *args, interpret=self._use_interpret, **kwargs
    )

  @parameterized.named_parameters(
      dict(testcase_name="f32_remat", dtype=jnp.float32),
      dict(testcase_name="bf16_remat", dtype=jnp.bfloat16),
  )
  def test_rematerialize_parity(self, dtype: jax.typing.DTypeLike):
    self._check_parity(
        batch=1,
        num_heads=2,
        seq_len=256,
        d_k=32,
        d_v=32,
        dtype=dtype,
        chunk_size=128,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
        seed=31,
        op_kwargs={"rematerialize": True},
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_d128_mb2",
          dtype=jnp.float32,
          num_heads=2,
          rms_2d=True,
      ),
      dict(
          testcase_name="bf16_d128_mb2_2d",
          dtype=jnp.bfloat16,
          num_heads=2,
          rms_2d=True,
      ),
      dict(
          testcase_name="bf16_d128_mb2_1d",
          dtype=jnp.bfloat16,
          num_heads=2,
          rms_2d=False,
      ),
      dict(
          testcase_name="bf16_d128_mb2_2d_full",
          dtype=jnp.bfloat16,
          num_heads=3,
          rms_2d=True,
      ),
  )
  def test_production_dim_128_and_mini_batch_2(
      self, dtype: jax.typing.DTypeLike, num_heads: int, rms_2d: bool
  ):
    """Covers d=128 tile-aligned shape and explicit mini_batch=2 (incl.

    2d_full).
    """
    self._check_parity(
        batch=2,
        num_heads=num_heads,
        seq_len=128,
        d_k=128,
        d_v=128,
        dtype=dtype,
        chunk_size=128,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=rms_2d,
        seed=41,
        op_kwargs={"mini_batch": 2},
    )

  def test_bf16_extreme_decay_precision(self):
    """Verifies exact 3-part bf16 decay splits hold under -150.0 decays."""
    inputs = test_base.make_muir_inputs(
        seed=53,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.bfloat16,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
    )
    t_idx = jnp.arange(128)[None, None, :, None]
    d_idx = jnp.arange(32)[None, None, None, :]
    inputs.log_alpha = jnp.where(
        (d_idx < 8) & ((t_idx % 8) == 0), -150.0, inputs.log_alpha
    )
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(153), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 2, 32, 32), dtype=jnp.float32)

    ref_out, ref_sf, ref_grads = test_base.run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out, sf, grads = test_base.run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=128
    )
    test_base.assert_rel_close(out, ref_out, rtol=3e-2, name="bf16_ext_out")
    assert sf is not None and ref_sf is not None
    test_base.assert_rel_close(sf, ref_sf, rtol=3e-2, name="bf16_ext_sf")
    for name in ref_grads:
      test_base.assert_rel_close(
          grads[name], ref_grads[name], rtol=5e-2, name=f"bf16_ext_d_{name}"
      )

  def test_op_wrapper_and_fallback(self):
    """Checks PallasMosaicTpuMuirAttention Op wrapper and unsupported fallback."""
    inputs = test_base.make_muir_inputs(
        seed=61,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.float32,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
    )
    op = pallas_mosaic_tpu.PallasMosaicTpuMuirAttention(
        config=pallas_mosaic_tpu.Config(
            chunk_size=128, interpret=self._use_interpret
        )
    )
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(161), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 2, 32, 32), dtype=jnp.float32)
    out_op, sf_op, grads_op = test_base.run_value_and_grad(
        op, inputs, ct_out, ct_sf
    )
    ref_out, ref_sf, ref_grads = test_base.run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    test_base.assert_rel_close(out_op, ref_out, rtol=5e-5, name="op_out")
    assert sf_op is not None and ref_sf is not None
    test_base.assert_rel_close(sf_op, ref_sf, rtol=5e-5, name="op_sf")
    for name in ref_grads:
      test_base.assert_rel_close(
          grads_op[name], ref_grads[name], rtol=2e-4, name=f"op_d_{name}"
      )

    # Unsupported chunk_size raises NotImplementedError and yields no autotune
    # configs so api.muir_attention falls back cleanly.
    ba_unsupported = op.bind(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        chunk_size=64,
    )
    self.assertEmpty(op._get_autotuning_configs(ba_unsupported))
    with self.assertRaisesRegex(NotImplementedError, "chunk_size"):
      op(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=64,
      )
    out_fb, _ = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        chunk_size=64,
        implementation=(op, "xla_chunked"),
    )
    ref_no_epi, _ = reference.muir_sequential(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
    )
    test_base.assert_rel_close(out_fb, ref_no_epi, rtol=5e-5, name="fb_out")

    # Unsupported operand dtype (including mixed float16/bfloat16) falls back.
    with self.assertRaisesRegex(NotImplementedError, "bfloat16 and float32"):
      op(
          inputs.q_hat.astype(jnp.float16),
          inputs.k.astype(jnp.bfloat16),
          inputs.k_hat.astype(jnp.bfloat16),
          inputs.v_hat.astype(jnp.bfloat16),
          inputs.log_alpha,
      )
    out_f16, _ = api.muir_attention(
        inputs.q_hat.astype(jnp.float16),
        inputs.k.astype(jnp.float16),
        inputs.k_hat.astype(jnp.float16),
        inputs.v_hat.astype(jnp.float16),
        inputs.log_alpha,
        chunk_size=128,
        implementation=(op, "xla_chunked"),
    )
    test_base.assert_rel_close(
        out_f16, ref_no_epi, rtol=5e-3, name="fb_f16_out"
    )

    # Exercise string-based api.muir_attention(..., implementation="mosaic_tpu")
    # on TPU hardware.
    if jax.default_backend() == "tpu":
      out_api, _ = api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=128,
          implementation="mosaic_tpu",
      )
      test_base.assert_rel_close(
          out_api, ref_no_epi, rtol=5e-5, name="api_mosaic_tpu_out"
      )

  def test_bf16_high_prec_uses_float32_work_dtype(self):
    """Checks high_prec=True keeps intermediates in f32 while returning bf16."""
    inputs = test_base.make_muir_inputs(
        seed=67,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.bfloat16,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
    )
    out_hp, sf_hp = self.op_fn(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        chunk_size=128,
        high_prec=True,
        rms_scale=inputs.rms_scale,
        out_gate=inputs.out_gate,
    )
    ref_out, ref_sf = reference.muir_sequential(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        rms_scale=inputs.rms_scale,
        out_gate=inputs.out_gate,
    )
    self.assertEqual(out_hp.dtype, jnp.bfloat16)
    test_base.assert_rel_close(out_hp, ref_out, rtol=5e-3, name="hp_bf16_out")
    assert sf_hp is not None and ref_sf is not None
    test_base.assert_rel_close(sf_hp, ref_sf, rtol=5e-5, name="hp_bf16_sf")

  def test_select_mini_batch(self):
    """Validates VMEM-capacity mini-batch selection and error handling."""
    self.assertEqual(
        kernel._select_mini_batch(
            4,
            None,
            jnp.bfloat16,
            use_interpret=False,
            vmem_capacity_bytes=64 * 1024 * 1024,
        ),
        2,
    )
    self.assertEqual(
        kernel._select_mini_batch(
            4,
            None,
            jnp.bfloat16,
            use_interpret=False,
            vmem_capacity_bytes=16 * 1024 * 1024,
        ),
        1,
    )
    self.assertEqual(
        kernel._select_mini_batch(
            4,
            None,
            jnp.float32,
            use_interpret=False,
            vmem_capacity_bytes=64 * 1024 * 1024,
        ),
        1,
    )
    self.assertEqual(
        kernel._select_mini_batch(
            3,
            None,
            jnp.bfloat16,
            use_interpret=False,
            vmem_capacity_bytes=64 * 1024 * 1024,
        ),
        1,
    )
    with self.assertRaisesRegex(ValueError, "mini_batch"):
      kernel._select_mini_batch(3, 2, jnp.bfloat16, use_interpret=True)
    with self.assertRaisesRegex(ValueError, "mini_batch"):
      kernel._select_mini_batch(4, 0, jnp.bfloat16, use_interpret=True)

  def test_split_bf16_dot_helpers(self):
    """Verifies 2-part and exact 3-part bf16 dot primitives."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(71), 2)
    a = jax.random.normal(k1, (2, 16, 32), dtype=jnp.float32)
    b = jax.random.normal(k2, (2, 32, 16), dtype=jnp.float32)
    ref_ab = jnp.einsum(
        "mik,mkj->mij", a, b, precision=jax.lax.Precision.HIGHEST
    )
    approx_ab = kernel._dot_mixed(a, b, lhs_f32=True, rhs_f32=True)
    test_base.assert_rel_close(approx_ab, ref_ab, rtol=5e-4, name="dot_mixed_2")

    mask = jnp.tril(jnp.ones((16, 16), dtype=jnp.float32))
    large_a = a * 1e3 + 1e-3
    ref_ma = jnp.einsum(
        "ij,mjk->mik", mask, large_a, precision=jax.lax.Precision.HIGHEST
    )
    exact_ma = kernel._dot_const(
        mask, large_a, high_prec=False, exact_triple=True
    )
    test_base.assert_rel_close(
        exact_ma, ref_ma, rtol=1e-6, name="dot_const_triple"
    )

  def test_get_tpu_limits_reraises_without_interpret(self):
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", side_effect=RuntimeError("no tpu")
    ):
      with self.assertRaisesRegex(RuntimeError, "no tpu"):
        kernel.get_tpu_limits(interpret=False)
      fallback = kernel.get_tpu_limits(interpret=True)
      self.assertEqual(fallback.vmem_capacity_bytes, 16 * 1024 * 1024)

  def test_vmem_limit_bytes_caps_auto_mini_batch(self):
    inputs = test_base.make_muir_inputs(
        seed=79,
        batch=2,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.bfloat16,
    )
    fake_limits = kernel.TpuLimits(
        vmem_capacity_bytes=64 * 1024 * 1024,
        vmem_limit_bytes=int(64 * 1024 * 1024 * 0.9),
        num_sublanes=8,
        num_lanes=128,
    )
    seen_capacities: list[int] = []
    orig_select = kernel._select_mini_batch

    def _spy_select(*args, **kwargs):
      seen_capacities.append(kwargs["vmem_capacity_bytes"])
      return orig_select(*args, **kwargs)

    with (
        mock.patch.object(kernel, "get_tpu_limits", return_value=fake_limits),
        mock.patch.object(
            kernel, "_select_mini_batch", side_effect=_spy_select
        ),
    ):
      kernel.muir_pl_chunkwise(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=128,
          interpret=self._use_interpret,
          vmem_limit_bytes=16 * 1024 * 1024,
      )
    self.assertLen(seen_capacities, 1)
    self.assertLess(seen_capacities[0], 32 * 1024 * 1024)
    self.assertEqual(
        orig_select(
            4,
            None,
            jnp.bfloat16,
            use_interpret=False,
            vmem_capacity_bytes=seen_capacities[0],
        ),
        1,
    )

  def test_unsupported_tpu_tile_layout_falls_back(self):
    """Non-(8, 128) TPU tile layouts raise NotImplementedError for fallback."""
    inputs = test_base.make_muir_inputs(
        seed=89,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.float32,
    )
    fake_limits = kernel.TpuLimits(
        vmem_capacity_bytes=32 * 1024 * 1024,
        vmem_limit_bytes=int(32 * 1024 * 1024 * 0.9),
        num_sublanes=16,
        num_lanes=128,
    )
    op = pallas_mosaic_tpu.PallasMosaicTpuMuirAttention(
        config=pallas_mosaic_tpu.Config(
            chunk_size=128, interpret=self._use_interpret
        )
    )
    with mock.patch.object(kernel, "get_tpu_limits", return_value=fake_limits):
      with self.assertRaisesRegex(NotImplementedError, "tile layout"):
        op(
            inputs.q_hat,
            inputs.k,
            inputs.k_hat,
            inputs.v_hat,
            inputs.log_alpha,
        )
      out_fb, _ = api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=128,
          implementation=(op, "xla_chunked"),
      )
    ref_out, _ = reference.muir_sequential(
        inputs.q_hat, inputs.k, inputs.k_hat, inputs.v_hat, inputs.log_alpha
    )
    test_base.assert_rel_close(out_fb, ref_out, rtol=5e-5, name="layout_fb_out")

  def test_vmem_overflow_raises_not_implemented_and_falls_back(self):
    """Tiles exceeding resolved_vmem_limit fall back to xla_chunked."""
    inputs = test_base.make_muir_inputs(
        seed=97,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=32,
        d_v=32,
        dtype=jnp.float32,
    )
    tight_op = pallas_mosaic_tpu.PallasMosaicTpuMuirAttention(
        config=pallas_mosaic_tpu.Config(
            chunk_size=128,
            interpret=self._use_interpret,
            vmem_limit_bytes=1024 * 1024,
        )
    )
    with self.assertRaisesRegex(NotImplementedError, "VMEM usage"):
      tight_op(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
      )
    out_fb, _ = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        chunk_size=128,
        implementation=(tight_op, "xla_chunked"),
    )
    ref_out, _ = reference.muir_sequential(
        inputs.q_hat, inputs.k, inputs.k_hat, inputs.v_hat, inputs.log_alpha
    )
    test_base.assert_rel_close(out_fb, ref_out, rtol=5e-5, name="vmem_fb_out")

  def test_fwd_residuals_skip_v_hat_without_rematerialize(self):
    """Verifies _muir_pallas_core_fwd saves v_hat only when remat is enabled."""
    inputs = test_base.make_muir_inputs(
        seed=101,
        batch=1,
        num_heads=1,
        seq_len=128,
        d_k=128,
        d_v=128,
        dtype=jnp.bfloat16,
    )
    qh = inputs.q_hat.reshape(1, 1, 1, 128, 128)
    kk = inputs.k.reshape(1, 1, 1, 128, 128)
    kh = inputs.k_hat.reshape(1, 1, 1, 128, 128)
    vh = inputs.v_hat.reshape(1, 1, 1, 128, 128)
    la = inputs.log_alpha.reshape(1, 1, 1, 128, 128)
    s0 = jnp.zeros((1, 1, 1, 128, 128), dtype=jnp.float32)
    vmem = kernel.get_tpu_limits(interpret=self._use_interpret).vmem_limit_bytes

    _, res_no_remat = kernel._muir_pallas_core_fwd(
        qh, kk, kh, vh, la, s0, None, None,
        128, 128, 1e-5, False, self._use_interpret, False, "none", vmem,
    )
    self.assertIsNone(res_no_remat[3])

    _, res_remat = kernel._muir_pallas_core_fwd(
        qh, kk, kh, vh, la, s0, None, None,
        128, 128, 1e-5, False, self._use_interpret, True, "none", vmem,
    )
    self.assertIsNotNone(res_remat[3])

  def test_pivot_decays_exact_triple_precision(self):
    """Checks lam2_piv preserves float32 precision under large negative lam2."""
    c, d_k = 128, 16
    row_cc = jax.lax.broadcasted_iota(jnp.int32, (c, c), 0)
    col_cc = jax.lax.broadcasted_iota(jnp.int32, (c, c), 1)
    row_ck = jax.lax.broadcasted_iota(jnp.int32, (1, c, d_k), 1)
    # Large negative baseline + fine variation exceeding 16-bit 2-part bf16.
    lam2 = (
        -1000.0
        - jnp.arange(c, dtype=jnp.float32)[None, :, None] * 1e-3
        - jnp.arange(d_k, dtype=jnp.float32)[None, None, :] * 1e-4
    )
    _, lam2_piv, _, _ = kernel._level_pivot_decays(
        lam2, row_cc, col_cc, row_ck, 8, high_prec=False
    )
    expected_idx = (jnp.arange(c) // 16) * 16 + 7
    expected_piv = lam2[:, expected_idx, :]
    test_base.assert_rel_close(
        lam2_piv, expected_piv, rtol=1e-6, name="level_lam2_piv"
    )

    _, lam2_piv_h, _, _, _, _ = kernel._half_pivot_decays(
        lam2, half=64, high_prec=False
    )
    expected_piv_h = jnp.broadcast_to(lam2[:, 63:64, :], (1, 64, d_k))
    test_base.assert_rel_close(
        lam2_piv_h, expected_piv_h, rtol=1e-6, name="half_lam2_piv"
    )

  def test_tpu_c256_d128_mb2_hardware(self):
    """Runs C=256, d=128 parity (MB=2 bf16, MB=1 f32) with interpret=False."""
    if jax.default_backend() != "tpu":
      self.skipTest("Hardware TPU test runs with interpret=False on TPU only.")
    for dtype in (jnp.float32, jnp.bfloat16):
      with self.subTest(dtype=dtype):
        self._check_parity(
            batch=1,
            num_heads=4,
            seq_len=512,
            d_k=128,
            d_v=128,
            dtype=dtype,
            chunk_size=256,
            with_init_state=True,
            with_epilogue=True,
            rms_2d=True,
            seed=83,
            op_kwargs={"mini_batch": 2 if dtype == jnp.bfloat16 else 1},
        )


if __name__ == "__main__":
  absltest.main()
