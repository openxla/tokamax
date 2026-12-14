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
"""Tests for pure-JAX Muir linear attention operators and public API."""

import functools
from typing import Any, cast

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.muir import api
from tokamax._src.ops.experimental.muir import arg_specs
from tokamax._src.ops.experimental.muir import base
from tokamax._src.ops.experimental.muir import reference
from tokamax._src.ops.experimental.muir import test_base
from tokamax._src.ops.experimental.muir import xla_chunked


class XlaChunkedMuirAttentionTest(test_base.MuirAttentionTestBase):
  default_chunk_size = 64

  def setUp(self):
    super().setUp()
    self.op_fn = lambda *args, **kwargs: api.muir_attention(
        *args, implementation="xla_chunked", **kwargs
    )

  def test_api_default_and_xla_dispatch(self):
    inputs = test_base.make_muir_inputs(
        seed=5,
        batch=1,
        num_heads=2,
        seq_len=32,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
    )
    out_auto, sf_auto = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        chunk_size=16,
        rms_scale=inputs.rms_scale,
        out_gate=inputs.out_gate,
    )
    out_xla, sf_xla = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        rms_scale=inputs.rms_scale,
        out_gate=inputs.out_gate,
        implementation="xla",
    )
    test_base.assert_rel_close(out_auto, out_xla, rtol=5e-5, name="api_out")
    assert sf_auto is not None and sf_xla is not None
    test_base.assert_rel_close(sf_auto, sf_xla, rtol=5e-5, name="api_sf")

    # Verify default output_final_state=False forward & VJP, plus xla VJP.
    ct_out = jax.random.normal(
        jax.random.PRNGKey(505), inputs.v_hat.shape, dtype=jnp.float32
    )
    ref_out, ref_sf, ref_grads = test_base.run_value_and_grad(
        reference.muir_sequential,
        inputs,
        ct_out,
        None,
        output_final_state=False,
    )
    self.assertIsNone(ref_sf)
    impls: tuple[api.Implementation, ...] = ("xla_chunked", "xla")
    for impl in impls:
      out, sf, grads = test_base.run_value_and_grad(
          functools.partial(api.muir_attention, implementation=impl),
          inputs,
          ct_out,
          None,
          output_final_state=False,
          chunk_size=16 if impl == "xla_chunked" else None,
      )
      self.assertIsNone(sf)
      test_base.assert_rel_close(out, ref_out, rtol=5e-5, name=f"{impl}_out")
      for name in ref_grads:
        test_base.assert_rel_close(
            grads[name], ref_grads[name], rtol=5e-5, name=f"{impl}_d_{name}"
        )

  def test_validation_errors(self):
    inputs = test_base.make_muir_inputs(
        seed=9,
        batch=1,
        num_heads=2,
        seq_len=16,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
    )
    with self.assertRaisesRegex((ValueError, TypeError), "implementation"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          implementation=cast(Any, "nonexistent"),
      )
    with self.assertRaisesRegex(ValueError, "must not be an empty sequence"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          implementation=(),
      )
    with self.assertRaisesRegex(NotImplementedError, "chunk_size"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=12,
          implementation="xla_chunked",
      )
    with self.assertRaises(ValueError):
      xla_chunked.Config(chunk_size=12)
    with self.assertRaisesRegex(ValueError, "chunk_size"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          chunk_size=0,
          implementation="xla",
      )
    for bad_eps in (0.0, -1e-5):
      with self.assertRaisesRegex(ValueError, "rms_eps"):
        api.muir_attention(
            inputs.q_hat,
            inputs.k,
            inputs.k_hat,
            inputs.v_hat,
            inputs.log_alpha,
            rms_eps=bad_eps,
            implementation="xla",
        )
    with self.assertRaisesRegex(ValueError, "rms_scale shape"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          rms_scale=jnp.ones((3, 16), dtype=jnp.float32),
          implementation="xla",
      )
    with self.assertRaisesRegex(ValueError, "init_state shape"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          init_state=jnp.zeros((1, 1, 16, 16), dtype=jnp.float32),
          implementation="xla",
      )

  def test_clamp_preserves_nan(self):
    x = jnp.array([-2000.0, -1.0, 0.0, 1.0, jnp.nan], dtype=jnp.float32)
    y_np = reference.clamp_nonpositive(x)
    y_la = reference.clamp_log_alpha(x)
    self.assertTrue(bool(jnp.isnan(y_np[-1])))
    self.assertTrue(bool(jnp.isnan(y_la[-1])))
    np.testing.assert_allclose(y_np[:-1], [-2000.0, -1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        y_la[:-1], [reference.MIN_LOG_ALPHA, -1.0, 0.0, 0.0]
    )

  def test_float16_auto_precision_preserves_high_prec(self):
    inputs = test_base.make_muir_inputs(
        seed=13,
        batch=1,
        num_heads=2,
        seq_len=32,
        d_k=16,
        d_v=16,
        dtype=jnp.float16,
        with_init_state=True,
    )
    out_auto, sf_auto = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        chunk_size=16,
        implementation="xla_chunked",
    )
    out_hp, sf_hp = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        init_state=inputs.init_state,
        output_final_state=True,
        chunk_size=16,
        high_prec=True,
        implementation="xla_chunked",
    )
    np.testing.assert_array_equal(out_auto, out_hp)
    assert sf_auto is not None and sf_hp is not None
    np.testing.assert_array_equal(sf_auto, sf_hp)

    # Also verify float16 forward + VJP numerical parity against reference.
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(113), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 2, 16, 16), dtype=jnp.float32)
    ref_out, ref_sf, ref_grads = test_base.run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out, sf, grads = test_base.run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=16
    )
    test_base.assert_rel_close(out, ref_out, rtol=2e-3, name="f16_out")
    assert sf is not None and ref_sf is not None
    test_base.assert_rel_close(sf, ref_sf, rtol=2e-3, name="f16_sf")
    for name in ref_grads:
      test_base.assert_rel_close(
          grads[name], ref_grads[name], rtol=5e-3, name=f"f16_d_{name}"
      )

  def test_bfloat16_high_prec_and_mixed_dtypes_use_float32_intermediates(self):
    inputs = test_base.make_muir_inputs(
        seed=29,
        batch=1,
        num_heads=2,
        seq_len=128,
        d_k=16,
        d_v=16,
        dtype=jnp.bfloat16,
        with_init_state=True,
    )
    ck1, ck2 = jax.random.split(jax.random.PRNGKey(129), 2)
    ct_out = jax.random.normal(ck1, inputs.v_hat.shape, dtype=jnp.float32)
    ct_sf = jax.random.normal(ck2, (1, 2, 16, 16), dtype=jnp.float32)
    ref_out, ref_sf, ref_grads = test_base.run_value_and_grad(
        reference.muir_sequential, inputs, ct_out, ct_sf
    )
    out_hp, sf_hp, grads_hp = test_base.run_value_and_grad(
        self.op_fn, inputs, ct_out, ct_sf, chunk_size=64, high_prec=True
    )
    self.assertEqual(out_hp.dtype, jnp.bfloat16)
    test_base.assert_rel_close(out_hp, ref_out, rtol=1e-2, name="bf16_hp_out")
    assert sf_hp is not None and ref_sf is not None
    test_base.assert_rel_close(sf_hp, ref_sf, rtol=1e-4, name="bf16_hp_sf")
    for name in ref_grads:
      test_base.assert_rel_close(
          grads_hp[name], ref_grads[name], rtol=1e-2, name=f"bf16_hp_d_{name}"
      )

    # Mixed dtypes (float32 q/k/k_hat with bfloat16 v_hat) should auto-select
    # high precision and return v_hat.dtype.
    mixed = test_base.MuirInputs(
        q_hat=inputs.q_hat.astype(jnp.float32),
        k=inputs.k.astype(jnp.float32),
        k_hat=inputs.k_hat.astype(jnp.float32),
        v_hat=inputs.v_hat,
        log_alpha=inputs.log_alpha,
        init_state=inputs.init_state,
    )
    ref_m_out, ref_m_sf, ref_m_grads = test_base.run_value_and_grad(
        reference.muir_sequential, mixed, ct_out, ct_sf
    )
    m_out, m_sf, m_grads = test_base.run_value_and_grad(
        self.op_fn, mixed, ct_out, ct_sf, chunk_size=64
    )
    self.assertEqual(m_out.dtype, jnp.bfloat16)
    test_base.assert_rel_close(m_out, ref_m_out, rtol=1e-2, name="mixed_out")
    assert m_sf is not None and ref_m_sf is not None
    test_base.assert_rel_close(m_sf, ref_m_sf, rtol=1e-4, name="mixed_sf")
    for name in ref_m_grads:
      test_base.assert_rel_close(
          m_grads[name], ref_m_grads[name], rtol=1e-2, name=f"mixed_d_{name}"
      )

  def test_single_impl_reraises_not_implemented_directly(self):
    inputs = test_base.make_muir_inputs(
        seed=17,
        batch=1,
        num_heads=1,
        seq_len=16,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
    )

    def _failing_impl(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("unsupported shape")

    with self.assertRaisesRegex(NotImplementedError, "unsupported shape"):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          implementation=_failing_impl,
      )
    with self.assertRaises(ExceptionGroup):
      api.muir_attention(
          inputs.q_hat,
          inputs.k,
          inputs.k_hat,
          inputs.v_hat,
          inputs.log_alpha,
          implementation=(_failing_impl, _failing_impl),
      )

    # Succeeding fallback: (_failing_impl, "xla") and non-power-of-two
    # chunk_size=12 with implementation=None falling back to "xla".
    out_xla, _ = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        implementation="xla",
    )
    out_fb, _ = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        implementation=(_failing_impl, "xla"),
    )
    test_base.assert_rel_close(out_fb, out_xla, rtol=1e-6, name="fallback_out")

    out_c12, _ = api.muir_attention(
        inputs.q_hat,
        inputs.k,
        inputs.k_hat,
        inputs.v_hat,
        inputs.log_alpha,
        chunk_size=12,
    )
    test_base.assert_rel_close(out_c12, out_xla, rtol=1e-6, name="c12_fb_out")

  def test_leaf_only_chunk_size(self):
    """Checks forward/backward parity at chunk_size=8 (zero tree merges)."""
    self._check_parity(
        batch=1,
        num_heads=2,
        seq_len=16,
        d_k=16,
        d_v=16,
        dtype=jnp.float32,
        chunk_size=8,
        with_init_state=True,
        with_epilogue=True,
        rms_2d=True,
        seed=31,
    )

  def test_matches_float64_step_recurrence_fwd_bwd(self):
    """Verifies xla and xla_chunked against an independent float64 oracle."""
    rng = np.random.default_rng(707)
    bsz, heads, seq_len, d_k, d_v = 2, 3, 32, 16, 16

    def _unit_keys(shape):
      x = rng.standard_normal(shape)
      return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)

    q_hat = (_unit_keys((bsz, heads, seq_len, d_k)) * 0.8).astype(np.float32)
    beta = 1.95 / (
        1.0 + np.exp(-rng.standard_normal((bsz, heads, seq_len, d_k)))
    )
    sqrt_beta = np.sqrt(beta)
    k = (_unit_keys((bsz, heads, seq_len, d_k)) * sqrt_beta).astype(np.float32)
    k_hat = (_unit_keys((bsz, heads, seq_len, d_k)) * sqrt_beta).astype(
        np.float32
    )
    v_hat = (rng.standard_normal((bsz, heads, seq_len, d_v)) * 0.5).astype(
        np.float32
    )
    raw_a = rng.standard_normal((bsz, heads, seq_len, d_k))
    log_alpha = (-np.log1p(np.exp(raw_a)) * 0.5).astype(np.float32)
    s0 = (rng.standard_normal((bsz, heads, d_k, d_v)) * 0.2).astype(np.float32)
    ct_out = rng.standard_normal((bsz, heads, seq_len, d_v)).astype(np.float32)
    ct_sf = (rng.standard_normal((bsz, heads, d_k, d_v)) * 0.2).astype(
        np.float32
    )

    # Independent float64 token-by-token forward and analytical backward.
    q64 = q_hat.astype(np.float64)
    k64 = k.astype(np.float64)
    kh64 = k_hat.astype(np.float64)
    v64 = v_hat.astype(np.float64)
    la64 = log_alpha.astype(np.float64)
    s_cur = s0.astype(np.float64).copy()
    s_hist = np.empty((seq_len + 1, bsz, heads, d_k, d_v), dtype=np.float64)
    s_dec_hist = np.empty((seq_len, bsz, heads, d_k, d_v), dtype=np.float64)
    v_tilde_hist = np.empty((seq_len, bsz, heads, d_v), dtype=np.float64)
    out_ref = np.empty((bsz, heads, seq_len, d_v), dtype=np.float64)
    s_hist[0] = s_cur

    for t in range(seq_len):
      alpha_t = np.exp(la64[:, :, t])
      s_dec = alpha_t[:, :, :, None] * s_cur
      s_dec_hist[t] = s_dec
      proj = np.einsum("bhk,bhkv->bhv", kh64[:, :, t], s_dec)
      v_tilde = v64[:, :, t] - proj
      v_tilde_hist[t] = v_tilde
      s_cur = s_dec + k64[:, :, t, :, None] * v_tilde[:, :, None, :]
      s_hist[t + 1] = s_cur
      out_ref[:, :, t] = np.einsum("bhk,bhkv->bhv", q64[:, :, t], s_cur)
    sf_ref = s_cur.copy()

    do64 = ct_out.astype(np.float64)
    ds = ct_sf.astype(np.float64).copy()
    dq_ref = np.empty_like(q64)
    dk_ref = np.empty_like(k64)
    dkh_ref = np.empty_like(kh64)
    dv_ref = np.empty_like(v64)
    dla_ref = np.empty_like(la64)
    for t in range(seq_len - 1, -1, -1):
      dq_ref[:, :, t] = np.einsum("bhkv,bhv->bhk", s_hist[t + 1], do64[:, :, t])
      ds = ds + q64[:, :, t, :, None] * do64[:, :, t, None, :]
      dk_ref[:, :, t] = np.einsum("bhkv,bhv->bhk", ds, v_tilde_hist[t])
      dv_tilde = np.einsum("bhk,bhkv->bhv", k64[:, :, t], ds)
      dv_ref[:, :, t] = dv_tilde
      dp = -dv_tilde
      dkh_ref[:, :, t] = np.einsum("bhkv,bhv->bhk", s_dec_hist[t], dp)
      ds_dec = ds + kh64[:, :, t, :, None] * dp[:, :, None, :]
      dla_ref[:, :, t] = np.sum(ds_dec * s_dec_hist[t], axis=-1)
      ds = np.exp(la64[:, :, t])[:, :, :, None] * ds_dec
    ds0_ref = ds

    ref_grads_f64 = {
        "q_hat": dq_ref,
        "k": dk_ref,
        "k_hat": dkh_ref,
        "v_hat": dv_ref,
        "log_alpha": dla_ref,
        "init_state": ds0_ref,
    }

    inputs_f32 = test_base.MuirInputs(
        q_hat=jnp.asarray(q_hat),
        k=jnp.asarray(k),
        k_hat=jnp.asarray(k_hat),
        v_hat=jnp.asarray(v_hat),
        log_alpha=jnp.asarray(log_alpha),
        init_state=jnp.asarray(s0),
    )
    ct_out_j = jnp.asarray(ct_out)
    ct_sf_j = jnp.asarray(ct_sf)

    for label, fn in (
        ("xla", reference.muir_sequential),
        (
            "xla_chunked",
            functools.partial(xla_chunked.muir_xla_chunked, chunk_size=16),
        ),
    ):
      out, sf, grads = test_base.run_value_and_grad(
          fn, inputs_f32, ct_out_j, ct_sf_j
      )
      np.testing.assert_allclose(
          out, out_ref, rtol=1e-4, atol=1e-4, err_msg=f"{label}_out"
      )
      assert sf is not None
      np.testing.assert_allclose(
          sf, sf_ref, rtol=1e-4, atol=1e-4, err_msg=f"{label}_sf"
      )
      for name, expected in ref_grads_f64.items():
        np.testing.assert_allclose(
            grads[name],
            expected,
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"{label}_d_{name}",
        )

    # On CPU, also exercise reference.muir_sequential(..., accum_dtype=float64).
    if jax.default_backend() == "cpu":
      with jax.enable_x64():
        inputs_f64 = test_base.MuirInputs(
            q_hat=jnp.asarray(q64),
            k=jnp.asarray(k64),
            k_hat=jnp.asarray(kh64),
            v_hat=jnp.asarray(v64),
            log_alpha=jnp.asarray(la64),
            init_state=jnp.asarray(s0.astype(np.float64)),
        )
        diff_vals = inputs_f64.to_diff_dict()

        def _loss_f64(params):
          o_, sf_ = reference.muir_sequential(
              params["q_hat"],
              params["k"],
              params["k_hat"],
              params["v_hat"],
              params["log_alpha"],
              init_state=params["init_state"],
              output_final_state=True,
              accum_dtype=jnp.float64,
          )
          assert sf_ is not None
          loss = jnp.sum(o_ * jnp.asarray(do64)) + jnp.sum(
              sf_ * jnp.asarray(ct_sf.astype(np.float64))
          )
          return loss, (o_, sf_)

        (_, (out_f64, sf_f64)), grads_f64 = jax.jit(
            jax.value_and_grad(_loss_f64, has_aux=True)
        )(diff_vals)
        np.testing.assert_allclose(
            out_f64, out_ref, rtol=1e-10, atol=1e-10, err_msg="x64_out"
        )
        np.testing.assert_allclose(
            sf_f64, sf_ref, rtol=1e-10, atol=1e-10, err_msg="x64_sf"
        )
        for name, expected in ref_grads_f64.items():
          np.testing.assert_allclose(
              grads_f64[name],
              expected,
              rtol=1e-10,
              atol=1e-10,
              err_msg=f"x64_d_{name}",
          )

  def test_arg_specs_bind(self):
    """Verifies all ARG_SPECS bind cleanly to xla and xla_chunked ops."""
    self.assertNotEmpty(arg_specs.ARG_SPECS)
    xla_op = base.MuirAttention()
    chunked_op = xla_chunked.XlaChunkedMuirAttention()
    for spec in arg_specs.ARG_SPECS:
      ba_xla = xla_op.bind(**spec.args)
      ba_chunked = chunked_op.bind(**spec.args)
      self.assertIsNotNone(ba_xla)
      self.assertIsNotNone(ba_chunked)


if __name__ == "__main__":
  absltest.main()
