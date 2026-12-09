# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Unit tests for Hopper SM90 Mosaic GPU RWKV-7 operator."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import gpu_utils
from tokamax._src.ops import op
from tokamax._src.ops.experimental.rwkv7 import api
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_gpu


def _make_inputs(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    dtype: jax.typing.DTypeLike,
):
  dim = 64
  k0, k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 9)
  q = jax.random.normal(k0, (batch_size, seq_len, num_heads, dim), dtype) * (
      dim**-0.5
  )
  k = jax.random.normal(k1, (batch_size, seq_len, num_heads, dim), dtype)
  k = (
      k / jnp.linalg.norm(k.astype(jnp.float32), axis=-1, keepdims=True)
  ).astype(dtype)
  v = jax.random.normal(k2, (batch_size, seq_len, num_heads, dim), dtype)
  alpha = jax.random.normal(
      k3, (batch_size, seq_len, num_heads, dim), dtype
  ) * (dim**-0.5)
  beta = jax.random.normal(k4, (batch_size, seq_len, num_heads, dim), dtype) * (
      dim**-0.5
  )
  # Keep per-step log-decay in the RWKV-7 range [-0.55, -0.05] so chunk-start
  # exponentials stay well conditioned in float32.
  gk = (
      -0.05
      - 0.5
      * jax.nn.sigmoid(
          jax.random.normal(
              k5, (batch_size, seq_len, num_heads, dim), jnp.float32
          )
      )
  ).astype(dtype)
  grad_out = jax.random.normal(k6, (batch_size, seq_len, num_heads, dim), dtype)
  s0 = (
      jax.random.normal(k7, (batch_size, num_heads, dim, dim), jnp.float32)
      * 0.25
  ).astype(dtype)
  grad_final_state = jax.random.normal(
      k8, (batch_size, num_heads, dim, dim), dtype
  )
  return q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state


class PallasMosaicGpuRwkv7Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not gpu_utils.is_sm90():
      self.skipTest("Pallas Mosaic GPU SM90 RWKV-7 test requires Hopper SM90.")

  @parameterized.named_parameters(
      dict(
          testcase_name="fp32_split_bwd",
          batch_size=1,
          seq_len=256,
          num_heads=4,
          dtype=jnp.float32,
          scale=1.0,
          # FP32 SM90 WGMMA uses 10-bit TF32 Tensor Cores vs FP32 reference.
          rtol=1.5e-2,
          atol=1.5e-2,
      ),
      dict(
          testcase_name="bf16_split_bwd",
          batch_size=1,
          seq_len=256,
          num_heads=4,
          dtype=jnp.bfloat16,
          scale=None,
          rtol=5e-2,
          atol=5e-2,
      ),
      dict(
          testcase_name="bf16_fused_bwd_bh32",
          batch_size=2,
          seq_len=192,
          num_heads=16,
          dtype=jnp.bfloat16,
          scale=1.0,
          rtol=5e-2,
          atol=5e-2,
      ),
  )
  def test_fwd_and_bwd_match_reference(
      self,
      batch_size: int,
      seq_len: int,
      num_heads: int,
      dtype: jax.typing.DTypeLike,
      scale: float | None,
      rtol: float,
      atol: float,
  ):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(123), batch_size, seq_len, num_heads, dtype
    )

    def mgpu_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = api.rwkv7_delta_rule(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          scale=scale,
          initial_state=s0_,
          output_final_state=True,
          implementation="mosaic",
      )
      assert s_ is not None
      return (
          jnp.sum(out_.astype(jnp.float32) * grad_out.astype(jnp.float32))
          + jnp.sum(
              s_.astype(jnp.float32) * grad_final_state.astype(jnp.float32)
          ),
          (out_, s_),
      )

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=64,
          scale=scale,
          initial_state=s0_.astype(jnp.float32),
          output_final_state=True,
      )
      return (
          jnp.sum(out_ * grad_out.astype(jnp.float32))
          + jnp.sum(s_ * grad_final_state.astype(jnp.float32)),
          (out_, s_),
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        mgpu_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)
    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk.astype(jnp.float32),
        s0.astype(jnp.float32),
    )

    self.assertEqual(actual_out.dtype, jnp.dtype(dtype))
    self.assertEqual(actual_s.dtype, jnp.dtype(dtype))
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32), expected_out, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        actual_s.astype(jnp.float32), expected_s, rtol=rtol, atol=atol
    )
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      self.assertEqual(actual_g.dtype, jnp.dtype(dtype), msg=name)
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32),
          expected_g,
          rtol=rtol,
          atol=atol,
          err_msg=name,
      )

  # FP32 SM90 WGMMA uses 10-bit TF32 Tensor Cores vs FP32 reference.
  @parameterized.parameters((jnp.float32, 1.5e-2), (jnp.bfloat16, 5e-2))
  def test_segment_ids_packing_fwd_bwd(
      self, dtype: jax.typing.DTypeLike, tol: float
  ):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(2026), 2, 192, 4, dtype
    )
    seg = np.zeros((2, 192), dtype=np.int32)
    seg[0, 0:40] = 1
    seg[0, 40:56] = 0
    seg[0, 56:110] = 1
    seg[0, 110:150] = 2
    seg[0, 150:160] = -1
    seg[0, 160:192] = 1
    seg[1, 0:16] = 0
    seg[1, 16:100] = 3
    seg[1, 100:192] = 4
    segment_ids = jnp.asarray(seg)

    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()

    def mgpu_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=segment_ids,
      )
      assert s_ is not None
      return (
          jnp.sum(out_.astype(jnp.float32) * grad_out.astype(jnp.float32))
          + jnp.sum(
              s_.astype(jnp.float32) * grad_final_state.astype(jnp.float32)
          ),
          (out_, s_),
      )

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=64,
          scale=1.0,
          initial_state=s0_.astype(jnp.float32),
          output_final_state=True,
          segment_ids=segment_ids,
      )
      return (
          jnp.sum(out_ * grad_out.astype(jnp.float32))
          + jnp.sum(s_ * grad_final_state.astype(jnp.float32)),
          (out_, s_),
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        mgpu_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)
    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk.astype(jnp.float32),
        s0.astype(jnp.float32),
    )

    np.testing.assert_allclose(
        actual_out.astype(jnp.float32), expected_out, rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        actual_s.astype(jnp.float32), expected_s, rtol=tol, atol=tol
    )
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32),
          expected_g,
          rtol=tol,
          atol=tol,
          err_msg=name,
      )
    pad_mask = seg <= 0
    for g in actual_grads[:6]:
      np.testing.assert_array_equal(np.asarray(g)[pad_mask], 0)

  def test_residual_checkpoint_name_and_no_final_state(self):
    q, k, v, alpha, beta, gk, grad_out, _, _ = _make_inputs(
        jax.random.PRNGKey(77), 1, 128, 4, jnp.bfloat16
    )
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    policy = jax.checkpoint_policies.save_only_these_names("rwkv7_res")

    @functools.partial(jax.checkpoint, policy=policy)
    def checkpointed_loss(q_, k_, v_, a_, b_, gk_):
      out_, final_s = op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          output_final_state=False,
          residual_checkpoint_name="rwkv7_res",
      )
      self.assertIsNone(final_s)
      return jnp.sum(out_.astype(jnp.float32) * grad_out.astype(jnp.float32))

    def ref_loss(q_, k_, v_, a_, b_, gk_):
      out_, _ = base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=64,
          output_final_state=False,
      )
      return jnp.sum(out_ * grad_out.astype(jnp.float32))

    jaxpr = jax.make_jaxpr(
        jax.value_and_grad(checkpointed_loss, argnums=(0, 1, 2, 3, 4, 5))
    )(q, k, v, alpha, beta, gk)
    self.assertIn("rwkv7_res", str(jaxpr))

    actual_val, actual_grads = jax.value_and_grad(
        checkpointed_loss, argnums=(0, 1, 2, 3, 4, 5)
    )(q, k, v, alpha, beta, gk)
    expected_val, expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5)
    )(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk.astype(jnp.float32),
    )
    np.testing.assert_allclose(actual_val, expected_val, rtol=5e-2, atol=5e-2)
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk"), actual_grads, expected_grads
    ):
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32),
          expected_g,
          rtol=5e-2,
          atol=5e-2,
          err_msg=name,
      )

  def test_initial_state_none_and_segment_ids_bwd(self):
    q, k, v, alpha, beta, gk, grad_out, _, _ = _make_inputs(
        jax.random.PRNGKey(411), 1, 128, 4, jnp.bfloat16
    )
    seg = np.zeros((1, 128), dtype=np.int32)
    seg[0, 0:48] = 1
    seg[0, 48:64] = 0
    seg[0, 64:128] = 2
    segment_ids = jnp.asarray(seg)
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()

    def mgpu_loss(q_, k_, v_, a_, b_, gk_):
      out_, s_ = op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          scale=1.0,
          initial_state=None,
          output_final_state=False,
          segment_ids=segment_ids,
      )
      self.assertIsNone(s_)
      return jnp.sum(out_.astype(jnp.float32) * grad_out.astype(jnp.float32))

    def ref_loss(q_, k_, v_, a_, b_, gk_):
      out_, _ = base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=64,
          scale=1.0,
          initial_state=None,
          output_final_state=False,
          segment_ids=segment_ids,
      )
      return jnp.sum(out_ * grad_out.astype(jnp.float32))

    actual_grads = jax.grad(mgpu_loss, argnums=(0, 1, 2, 3, 4, 5))(
        q, k, v, alpha, beta, gk
    )
    expected_grads = jax.grad(ref_loss, argnums=(0, 1, 2, 3, 4, 5))(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk.astype(jnp.float32),
    )
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk"), actual_grads, expected_grads
    ):
      self.assertEqual(actual_g.dtype, jnp.bfloat16, msg=name)
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32),
          expected_g,
          rtol=5e-2,
          atol=5e-2,
          err_msg=name,
      )

  def test_mixed_dtype_cotangent_vjp(self):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final = _make_inputs(
        jax.random.PRNGKey(512), 1, 128, 4, jnp.bfloat16
    )
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    (out, final_s), res = op_inst._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        scale=1.0,
        initial_state=s0,
        output_final_state=False,
        return_residuals=True,
    )
    # Pass an fp32 grad_out cotangent with bf16 inputs and verify dv stays bf16
    # and grad_final is ignored when output_final_state=False.
    assert isinstance(op_inst.vjp, pallas_mosaic_gpu.PallasMosaicGpuRwkv7Vjp)
    grads, _ = op_inst.vjp._fwd(
        res,
        (out, final_s),
        (grad_out.astype(jnp.float32), grad_final.astype(jnp.float32)),
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        scale=1.0,
        initial_state=s0,
        output_final_state=False,
    )
    for name in ("q", "k", "v", "alpha", "beta", "gk", "initial_state"):
      self.assertEqual(grads[name].dtype, jnp.bfloat16, msg=name)
      self.assertTrue(np.all(np.isfinite(np.asarray(grads[name]))), msg=name)

  @parameterized.parameters((jnp.float32, 1.5e-2), (jnp.bfloat16, 5e-2))
  def test_strong_decay_midpoint_fwd_bwd(
      self, dtype: jax.typing.DTypeLike, tol: float
  ):
    q, k, v, alpha, beta, _, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(613), 1, 192, 4, dtype
    )
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()

    # Exact midpoint-centered regime: gk in [-2.0, 0.0] (|c_last| up to ~128,
    # exceeding single-sided exp(88) limit while staying within 2 * EXP_CLIP).
    gk_mod = jax.random.uniform(
        jax.random.PRNGKey(614), (1, 192, 4, 64), minval=-2.0, maxval=0.0
    ).astype(dtype)

    def mgpu_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      assert s_ is not None
      return (
          jnp.sum(out_.astype(jnp.float32) * grad_out.astype(jnp.float32))
          + jnp.sum(
              s_.astype(jnp.float32) * grad_final_state.astype(jnp.float32)
          ),
          (out_, s_),
      )

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_, s_ = base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=64,
          scale=1.0,
          initial_state=s0_.astype(jnp.float32),
          output_final_state=True,
      )
      return (
          jnp.sum(out_ * grad_out.astype(jnp.float32))
          + jnp.sum(s_ * grad_final_state.astype(jnp.float32)),
          (out_, s_),
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        mgpu_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk_mod, s0)
    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk_mod.astype(jnp.float32),
        s0.astype(jnp.float32),
    )
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32), expected_out, rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        actual_s.astype(jnp.float32), expected_s, rtol=tol, atol=tol
    )
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32),
          expected_g,
          rtol=tol,
          atol=tol,
          err_msg=name,
      )

    # Extreme arg_specs.py range gk in [-5.0, 0.0]: verify finite outputs/grads.
    gk_ext = jax.random.uniform(
        jax.random.PRNGKey(615), (1, 192, 4, 64), minval=-5.0, maxval=0.0
    ).astype(dtype)
    (_, (ext_out, ext_s)), ext_grads = jax.value_and_grad(
        mgpu_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk_ext, s0)
    self.assertTrue(np.all(np.isfinite(np.asarray(ext_out))))
    self.assertTrue(np.all(np.isfinite(np.asarray(ext_s))))
    for name, g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"), ext_grads
    ):
      self.assertTrue(np.all(np.isfinite(np.asarray(g))), msg=name)

  @parameterized.parameters((jnp.float32, 1.5e-2), (jnp.bfloat16, 5e-2))
  def test_matches_float64_step_recurrence_fwd_bwd(
      self, dtype: jax.typing.DTypeLike, tol: float
  ):
    # Canonical RWKV-7 (Goose) step-by-step float64 recurrence verification:
    #   S_t = S_{t-1} @ (diag(exp(w_t)) + a_t b_t^T) + v_t k_t^T,  y_t = S_t r_t
    rng = np.random.default_rng(707)
    bsz, seq_len, heads, head_dim = 1, 192, 4, 64
    r = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(
        np.float32
    ) * (head_dim**-0.5)
    k = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(
        np.float32
    ) * (head_dim**-0.5)
    v = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(np.float32)
    kk = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(np.float32)
    kk = kk / np.maximum(np.linalg.norm(kk, axis=-1, keepdims=True), 1e-6)
    iclr = 1.0 / (1.0 + np.exp(-rng.standard_normal(kk.shape))).astype(
        np.float32
    )
    alpha = -kk
    beta = kk * iclr
    raw_w = rng.standard_normal(kk.shape).astype(np.float32)
    gk = (-np.exp(-0.5) / (1.0 + np.exp(-raw_w))).astype(np.float32)
    s0_kv = (
        rng.standard_normal((bsz, heads, head_dim, head_dim)).astype(np.float32)
        * 0.2
    )
    dy = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(np.float32)
    ds_final_kv = (
        rng.standard_normal((bsz, heads, head_dim, head_dim)).astype(np.float32)
        * 0.2
    )

    r64 = r.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    a64 = alpha.astype(np.float64)
    b64 = beta.astype(np.float64)
    w64 = gk.astype(np.float64)
    dy64 = dy.astype(np.float64)
    s_vk = np.swapaxes(s0_kv.astype(np.float64), -2, -1).copy()
    s_hist = np.empty((seq_len + 1, bsz, heads, head_dim, head_dim), np.float64)
    sa_hist = np.empty((seq_len, bsz, heads, head_dim), np.float64)
    y_ref = np.empty((bsz, seq_len, heads, head_dim), np.float64)
    s_hist[0] = s_vk
    for t in range(seq_len):
      ew = np.exp(w64[:, t])
      sa = np.einsum("bhvk,bhk->bhv", s_vk, a64[:, t])
      sa_hist[t] = sa
      s_vk = (
          s_vk * ew[:, :, None, :]
          + sa[:, :, :, None] * b64[:, t, :, None, :]
          + v64[:, t, :, :, None] * k64[:, t, :, None, :]
      )
      s_hist[t + 1] = s_vk
      y_ref[:, t] = np.einsum("bhvk,bhk->bhv", s_vk, r64[:, t])
    s_final_ref_kv = np.swapaxes(s_vk, -2, -1)

    ds_vk = np.swapaxes(ds_final_kv.astype(np.float64), -2, -1).copy()
    dr_ref = np.empty_like(r64)
    dk_ref = np.empty_like(k64)
    dv_ref = np.empty_like(v64)
    da_ref = np.empty_like(a64)
    db_ref = np.empty_like(b64)
    dw_ref = np.empty_like(w64)
    for t in range(seq_len - 1, -1, -1):
      dr_ref[:, t] = np.einsum("bhvk,bhv->bhk", s_hist[t + 1], dy64[:, t])
      ds_vk = ds_vk + dy64[:, t, :, :, None] * r64[:, t, :, None, :]
      ew = np.exp(w64[:, t])
      dv_ref[:, t] = np.einsum("bhvk,bhk->bhv", ds_vk, k64[:, t])
      dk_ref[:, t] = np.einsum("bhvk,bhv->bhk", ds_vk, v64[:, t])
      db_ref[:, t] = np.einsum("bhvk,bhv->bhk", ds_vk, sa_hist[t])
      dsa = np.einsum("bhvk,bhk->bhv", ds_vk, b64[:, t])
      da_ref[:, t] = np.einsum("bhvk,bhv->bhk", s_hist[t], dsa)
      dw_ref[:, t] = np.einsum("bhvk,bhvk->bhk", ds_vk, s_hist[t]) * ew
      ds_vk = (
          ds_vk * ew[:, :, None, :] + dsa[:, :, :, None] * a64[:, t, :, None, :]
      )
    ds0_ref_kv = np.swapaxes(ds_vk, -2, -1)

    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()

    def mgpu_loss(q_, k_, v_, a_, b_, gk_, s0_):
      o_, s_ = op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=64,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      assert s_ is not None
      return (
          jnp.sum(o_.astype(jnp.float32) * dy)
          + jnp.sum(s_.astype(jnp.float32) * ds_final_kv),
          (o_, s_),
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        mgpu_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        jnp.asarray(r, dtype=dtype),
        jnp.asarray(k, dtype=dtype),
        jnp.asarray(v, dtype=dtype),
        jnp.asarray(alpha, dtype=dtype),
        jnp.asarray(beta, dtype=dtype),
        jnp.asarray(gk, dtype=dtype),
        jnp.asarray(s0_kv, dtype=dtype),
    )

    np.testing.assert_allclose(
        actual_out.astype(jnp.float32), y_ref, rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        actual_s.astype(jnp.float32), s_final_ref_kv, rtol=tol, atol=tol
    )
    for name, actual_g, ref_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        (dr_ref, dk_ref, dv_ref, da_ref, db_ref, dw_ref, ds0_ref_kv),
    ):
      np.testing.assert_allclose(
          actual_g.astype(jnp.float32), ref_g, rtol=tol, atol=tol, err_msg=name
      )

  def test_unsupported_shapes_raise_not_implemented(self):
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    q32 = jnp.ones((1, 64, 2, 32), dtype=jnp.float32)
    with self.assertRaises(NotImplementedError):
      op_inst(q32, q32, q32, q32, q32, -q32, chunk_size=64)
    q64 = jnp.ones((1, 128, 2, 64), dtype=jnp.float32)
    with self.assertRaises(NotImplementedError):
      op_inst(q64, q64, q64, q64, q64, -q64, chunk_size=128)
    pinned = pallas_mosaic_gpu.PallasMosaicGpuRwkv7(
        config=pallas_mosaic_gpu.Config(chunk_size=64)
    )
    with self.assertRaises(NotImplementedError):
      pinned(q64, q64, q64, q64, q64, -q64, chunk_size=128)
    q_empty = jnp.ones((0, 64, 2, 64), dtype=jnp.float32)
    with self.assertRaises(NotImplementedError):
      op_inst(q_empty, q_empty, q_empty, q_empty, q_empty, -q_empty)

  def test_api_mosaic_dispatch_and_invalid_name(self):
    self.assertIn("mosaic_gpu", api.IMPLEMENTATIONS)
    q, k, v, alpha, beta, gk, _, s0, _ = _make_inputs(
        jax.random.PRNGKey(801), 1, 64, 2, jnp.bfloat16
    )
    out_mosaic, s_mosaic = api.rwkv7_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        initial_state=s0,
        output_final_state=True,
        implementation="mosaic",
    )
    out_direct, s_direct = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        initial_state=s0,
        output_final_state=True,
    )
    np.testing.assert_array_equal(
        np.asarray(out_mosaic), np.asarray(out_direct)
    )
    np.testing.assert_array_equal(np.asarray(s_mosaic), np.asarray(s_direct))
    with self.assertRaises((NotImplementedError, TypeError)):
      api.rwkv7_delta_rule(
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          implementation="mosaic_gpu",  # type: ignore[arg-type]
      )

  @parameterized.parameters(
      "q", "k", "v", "alpha", "beta", "gk", "initial_state"
  )
  def test_unsupported_input_dtypes_raise_not_implemented(self, bad_arg: str):
    q, k, v, alpha, beta, gk, _, s0, _ = _make_inputs(
        jax.random.PRNGKey(802), 1, 64, 2, jnp.bfloat16
    )
    inputs = {
        "q": q,
        "k": k,
        "v": v,
        "alpha": alpha,
        "beta": beta,
        "gk": gk,
        "initial_state": s0,
    }
    inputs[bad_arg] = inputs[bad_arg].astype(jnp.float16)
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    with self.assertRaisesRegex(NotImplementedError, bad_arg):
      op_inst(
          inputs["q"],
          inputs["k"],
          inputs["v"],
          inputs["alpha"],
          inputs["beta"],
          inputs["gk"],
          chunk_size=64,
          initial_state=inputs["initial_state"],
      )
    # Default fallback sequence routes unsupported dtypes to XLA cleanly.
    out_fb, _ = api.rwkv7_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["alpha"],
        inputs["beta"],
        inputs["gk"],
        chunk_size=64,
        initial_state=inputs["initial_state"],
        implementation=("mosaic", "xla"),
    )
    self.assertEqual(out_fb.shape, (1, 64, 2, 64))

  def test_unsupported_cotangent_dtypes_raise_not_implemented(self):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final = _make_inputs(
        jax.random.PRNGKey(803), 1, 64, 2, jnp.bfloat16
    )
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    (out, final_s), res = op_inst._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        initial_state=s0,
        output_final_state=True,
        return_residuals=True,
    )
    assert isinstance(op_inst.vjp, pallas_mosaic_gpu.PallasMosaicGpuRwkv7Vjp)
    with self.assertRaisesRegex(NotImplementedError, "grad_out"):
      op_inst.vjp._fwd(
          res,
          (out, final_s),
          (grad_out.astype(jnp.float16), grad_final),
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          chunk_size=64,
          initial_state=s0,
          output_final_state=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "d_final_state"):
      op_inst.vjp._fwd(
          res,
          (out, final_s),
          (grad_out, grad_final.astype(jnp.float16)),
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          chunk_size=64,
          initial_state=s0,
          output_final_state=True,
      )

  def test_context_parallel_validates_before_collectives(self):
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("cp",))
    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=mesh, axis_name="cp", cp_mode="seq"
    )
    q32 = jnp.ones((1, 64, 2, 32), dtype=jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      op_inst(
          q32,
          q32,
          q32,
          q32,
          q32,
          -q32,
          chunk_size=64,
          context_parallel_metadata=cp_meta,
      )
    q64 = jnp.ones((1, 64, 2, 64), dtype=jnp.bfloat16)
    k_f16 = jnp.ones((1, 64, 2, 64), dtype=jnp.float16)
    with self.assertRaisesRegex(NotImplementedError, "k"):
      op_inst(
          q64,
          k_f16,
          q64,
          q64,
          q64,
          -q64,
          chunk_size=64,
          context_parallel_metadata=cp_meta,
      )
    q_bad_t = jnp.ones((1, 32, 2, 64), dtype=jnp.bfloat16)
    with self.assertRaises(ValueError):
      op_inst(
          q_bad_t,
          q_bad_t,
          q_bad_t,
          q_bad_t,
          q_bad_t,
          -q_bad_t,
          chunk_size=64,
          context_parallel_metadata=cp_meta,
      )

  def test_context_parallel_honors_bypass_device_check_context(self):
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7()
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("cp",))
    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=mesh, axis_name="cp", cp_mode="seq"
    )
    q32 = jnp.ones((1, 64, 2, 32), dtype=jnp.bfloat16)
    with mock.patch.object(
        pallas_mosaic_gpu.PallasMosaicGpuRwkv7,
        "supported_on",
        return_value=False,
    ):
      with self.assertRaisesRegex(NotImplementedError, "Not supported on"):
        op_inst(
            q32,
            q32,
            q32,
            q32,
            q32,
            -q32,
            chunk_size=64,
            context_parallel_metadata=cp_meta,
        )
      with op.bypass_device_check_context():
        with self.assertRaisesRegex(NotImplementedError, "K=V=64"):
          op_inst(
              q32,
              q32,
              q32,
              q32,
              q32,
              -q32,
              chunk_size=64,
              context_parallel_metadata=cp_meta,
          )

  def test_call_mgpu_local_explicit_approx_math(self):
    q, k, v, alpha, beta, gk, _, s0, _ = _make_inputs(
        jax.random.PRNGKey(804), 1, 64, 2, jnp.bfloat16
    )
    reset = jnp.zeros((1, 64), dtype=jnp.bool_)
    op_inst = pallas_mosaic_gpu.PallasMosaicGpuRwkv7(
        config=pallas_mosaic_gpu.Config(chunk_size=64, approx_math=False)
    )
    out_none, _ = pallas_mosaic_gpu._call_mgpu_local(
        op_inst,
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        scale=1.0,
        initial_state=s0,
        output_final_state=False,
        approx_math=True,
    )
    out_reset, _ = pallas_mosaic_gpu._call_mgpu_local(
        op_inst,
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=64,
        scale=1.0,
        initial_state=s0,
        output_final_state=False,
        reset=reset,
        approx_math=True,
    )
    np.testing.assert_allclose(
        out_none.astype(jnp.float32),
        out_reset.astype(jnp.float32),
        rtol=1e-3,
        atol=1e-3,
    )


if __name__ == "__main__":
  absltest.main()
