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
"""Unit tests for RWKV-7 Pallas TPU operator."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu


def _make_inputs(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    val_dim: int,
    dtype: jnp.dtype = jnp.float32,
):
  k0, k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 9)
  q = jax.random.normal(
      k0, (batch_size, seq_len, num_heads, key_dim), dtype
  ) * (key_dim**-0.5)
  k = jax.random.normal(k1, (batch_size, seq_len, num_heads, key_dim), dtype)
  k = (
      k / jnp.linalg.norm(k.astype(jnp.float32), axis=-1, keepdims=True)
  ).astype(dtype)
  v = jax.random.normal(k2, (batch_size, seq_len, num_heads, val_dim), dtype)
  alpha = jax.random.normal(
      k3, (batch_size, seq_len, num_heads, key_dim), dtype
  ) * (key_dim**-0.5)
  beta = jax.random.normal(
      k4, (batch_size, seq_len, num_heads, key_dim), dtype
  ) * (key_dim**-0.5)
  gk = -jax.nn.sigmoid(
      jax.random.normal(k5, (batch_size, seq_len, num_heads, key_dim), dtype)
  )
  grad_out = jax.random.normal(
      k6, (batch_size, seq_len, num_heads, val_dim), dtype
  )
  s0 = (
      jax.random.normal(k7, (batch_size, num_heads, key_dim, val_dim), dtype)
      * 0.25
  )
  grad_final_state = jax.random.normal(
      k8, (batch_size, num_heads, key_dim, val_dim), dtype
  )
  return q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state


def _collect_pallas_eqns(jaxpr_or_closed):
  jaxpr = getattr(jaxpr_or_closed, "jaxpr", jaxpr_or_closed)
  if getattr(jaxpr, "is_high", False):
    jaxpr = jax.interpreters.partial_eval.lower_jaxpr2(jaxpr)
  eqns = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "pallas_call":
      eqns.append(eqn)
    for param_val in eqn.params.values():
      if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
        eqns.extend(_collect_pallas_eqns(param_val))
      elif isinstance(param_val, tuple):
        for item in param_val:
          if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
            eqns.extend(_collect_pallas_eqns(item))
  return eqns


class PallasMosaicTpuRwkv7Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() == "gpu":
      self.skipTest("Pallas Mosaic TPU kernel is not supported on GPU.")

  def test_pallas_fwd_matches_reference(self):
    key = jax.random.PRNGKey(123)
    batch_size, seq_len, num_heads, key_dim, val_dim = 2, 128, 4, 16, 16
    chunk_size = 64

    k0, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
    q = jax.random.normal(
        k0, (batch_size, seq_len, num_heads, key_dim), dtype=jnp.float32
    ) * (key_dim**-0.5)
    k = jax.random.normal(
        k1, (batch_size, seq_len, num_heads, key_dim), dtype=jnp.float32
    ) * (key_dim**-0.5)
    v = jax.random.normal(
        k2, (batch_size, seq_len, num_heads, val_dim), dtype=jnp.float32
    )
    alpha = jax.random.normal(
        k3, (batch_size, seq_len, num_heads, key_dim), dtype=jnp.float32
    ) * (key_dim**-0.5)
    beta = jax.random.normal(
        k4, (batch_size, seq_len, num_heads, key_dim), dtype=jnp.float32
    ) * (key_dim**-0.5)
    gk = -jax.nn.sigmoid(
        jax.random.normal(
            k5, (batch_size, seq_len, num_heads, key_dim), dtype=jnp.float32
        )
    )

    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7()
    (actual_out, actual_s), _ = op_instance._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        output_final_state=True,
    )
    expected_out, expected_s = base.rwkv7_reference(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        output_final_state=True,
    )

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-4, atol=1e-4)

  def test_pallas_bwd_matches_autodiff_reference(self):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(456), 2, 128, 4, 16, 16
    )
    chunk_size = 64

    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7()
    (actual_out, _), residuals = op_instance._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
        return_residuals=True,
    )

    vjp_op = pallas_mosaic_tpu.PallasMosaicTpuRwkv7Vjp()
    actual_grads, _ = vjp_op._fwd(
        residuals,
        actual_out,
        (grad_out, grad_final_state),
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
    )

    def loss_fn(q_, k_, v_, a_, b_, gk_, s0_):
      out_ref, s_final_ref = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      return jnp.sum(out_ref * grad_out) + jnp.sum(
          s_final_ref * grad_final_state
      )

    expected_grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5, 6))(
        q, k, v, alpha, beta, gk, s0
    )
    for name, expected in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"), expected_grads
    ):
      np.testing.assert_allclose(
          actual_grads[name], expected, rtol=1e-4, atol=1e-4, err_msg=name
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="k64_v64_c128_head_pack_2",
          batch_size=1,
          seq_len=256,
          num_heads=4,
          key_dim=64,
          val_dim=64,
          chunk_size=128,
          head_pack=2,
          precision="highest",
          two_pass_bf16=False,
          dtype=jnp.float32,
          rtol=1e-3,
          atol=1e-3,
      ),
      dict(
          testcase_name="k128_v128_c128_head_pack_1",
          batch_size=1,
          seq_len=256,
          num_heads=2,
          key_dim=128,
          val_dim=128,
          chunk_size=128,
          head_pack=1,
          precision="highest",
          two_pass_bf16=False,
          dtype=jnp.float32,
          rtol=1e-3,
          atol=1e-3,
      ),
      dict(
          testcase_name="rectangular_k32_v64_c64",
          batch_size=1,
          seq_len=128,
          num_heads=2,
          key_dim=32,
          val_dim=64,
          chunk_size=64,
          head_pack=1,
          precision="highest",
          two_pass_bf16=False,
          dtype=jnp.float32,
          rtol=1e-3,
          atol=1e-3,
      ),
      dict(
          testcase_name="bf16_k64_c128_two_pass",
          batch_size=1,
          seq_len=256,
          num_heads=4,
          key_dim=64,
          val_dim=64,
          chunk_size=128,
          head_pack=2,
          precision="high",
          two_pass_bf16=True,
          dtype=jnp.bfloat16,
          rtol=4e-2,
          atol=4e-2,
      ),
      dict(
          testcase_name="bf16_k64_c128_mixed",
          batch_size=1,
          seq_len=256,
          num_heads=4,
          key_dim=64,
          val_dim=64,
          chunk_size=128,
          head_pack=2,
          precision="mixed",
          two_pass_bf16=True,
          dtype=jnp.bfloat16,
          rtol=5e-2,
          atol=5e-2,
      ),
  )
  def test_shapes_and_precisions_fwd_bwd(
      self,
      batch_size: int,
      seq_len: int,
      num_heads: int,
      key_dim: int,
      val_dim: int,
      chunk_size: int,
      head_pack: int,
      precision: str,
      two_pass_bf16: bool,
      dtype: jnp.dtype,
      rtol: float,
      atol: float,
  ):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(789),
        batch_size,
        seq_len,
        num_heads,
        key_dim,
        val_dim,
        dtype=dtype,
    )
    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        precision=precision,
        two_pass_bf16=two_pass_bf16,
        head_pack=head_pack,
        bypass_device_check=True,
    )
    (actual_out, actual_s), residuals = op_instance._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
        return_residuals=True,
    )
    actual_grads, _ = op_instance.vjp._fwd(
        residuals,
        (actual_out, actual_s),
        (grad_out, grad_final_state),
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
    )

    def ref_fn(q_, k_, v_, a_, b_, gk_, s0_):
      return base.rwkv7_reference(
          q_.astype(jnp.float32),
          k_.astype(jnp.float32),
          v_.astype(jnp.float32),
          a_.astype(jnp.float32),
          b_.astype(jnp.float32),
          gk_.astype(jnp.float32),
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_.astype(jnp.float32),
          output_final_state=True,
      )

    expected_out, expected_s = ref_fn(q, k, v, alpha, beta, gk, s0)
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32), expected_out, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        actual_s.astype(jnp.float32), expected_s, rtol=rtol, atol=atol
    )

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_r, s_r = ref_fn(q_, k_, v_, a_, b_, gk_, s0_)
      return jnp.sum(out_r * grad_out.astype(jnp.float32)) + jnp.sum(
          s_r * grad_final_state.astype(jnp.float32)
      )

    expected_grads = jax.grad(ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6))(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        alpha.astype(jnp.float32),
        beta.astype(jnp.float32),
        gk.astype(jnp.float32),
        s0.astype(jnp.float32),
    )
    for name, expected in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"), expected_grads
    ):
      np.testing.assert_allclose(
          actual_grads[name].astype(jnp.float32),
          expected,
          rtol=rtol,
          atol=atol,
          err_msg=name,
      )

  def test_segment_ids_packing_fwd_bwd(self):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(2026), 2, 256, 4, 64, 64, dtype=jnp.float32
    )
    seg = np.zeros((2, 256), dtype=np.int32)
    # Batch 0: internal zero padding inside doc 1, doc 2, negative pad, reused 1
    seg[0, 0:40] = 1
    seg[0, 40:56] = 0
    seg[0, 56:150] = 1
    seg[0, 150:200] = 2
    seg[0, 200:212] = -1
    seg[0, 212:256] = 1
    # Batch 1: leading padding then two documents crossing chunk boundary 128
    seg[1, 0:16] = 0
    seg[1, 16:140] = 3
    seg[1, 140:256] = 4
    segment_ids = jnp.asarray(seg)

    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        precision="highest", bypass_device_check=True
    )
    (actual_out, actual_s), residuals = op_instance._fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=128,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
        segment_ids=segment_ids,
        return_residuals=True,
    )
    actual_grads, _ = op_instance.vjp._fwd(
        residuals,
        (actual_out, actual_s),
        (grad_out, grad_final_state),
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=128,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
        segment_ids=segment_ids,
    )

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_r, s_r = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=128,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=segment_ids,
      )
      return jnp.sum(out_r * grad_out) + jnp.sum(s_r * grad_final_state), (
          out_r,
          s_r,
      )

    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)
    for name, expected in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"), expected_grads
    ):
      np.testing.assert_allclose(
          actual_grads[name], expected, rtol=1e-3, atol=1e-3, err_msg=name
      )
    pad_mask = seg <= 0
    for name in ("q", "k", "v", "alpha", "beta", "gk"):
      np.testing.assert_array_equal(np.asarray(actual_grads[name])[pad_mask], 0)

  def test_residual_checkpoint_name_and_cost_estimate(self):
    q, k, v, alpha, beta, gk, grad_out, _, _ = _make_inputs(
        jax.random.PRNGKey(321), 1, 128, 4, 64, 64, dtype=jnp.float32
    )
    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        bypass_device_check=True, interpret=False
    )
    policy = jax.checkpoint_policies.save_only_these_names("rwkv7_res")

    @functools.partial(jax.checkpoint, policy=policy)
    def layer(q_, k_, v_, a_, b_, gk_):
      o_, _ = op_instance(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=128,
          scale=1.0,
          residual_checkpoint_name="rwkv7_res",
      )
      return o_

    def loss_fn(q_, k_, v_, a_, b_, gk_):
      return jnp.sum(layer(q_, k_, v_, a_, b_, gk_) * grad_out)

    jaxpr = jax.make_jaxpr(jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5)))(
        q, k, v, alpha, beta, gk
    )

    def _collect_pallas_conds(jaxpr_or_closed):
      jaxpr = getattr(jaxpr_or_closed, "jaxpr", jaxpr_or_closed)
      if getattr(jaxpr, "is_high", False):
        jaxpr = jax.interpreters.partial_eval.lower_jaxpr2(jaxpr)
      found = []
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
          branches = eqn.params.get("branches", ())
          if any(_collect_pallas_eqns(b) for b in branches):
            found.append(eqn)
            continue
        for param_val in eqn.params.values():
          if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
            found.extend(_collect_pallas_conds(param_val))
          elif isinstance(param_val, tuple):
            for item in param_val:
              if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                found.extend(_collect_pallas_conds(item))
      return found

    pallas_conds = _collect_pallas_conds(jaxpr)
    # Exactly 1 forward dispatch and 1 backward dispatch (no forward
    # recomputation under outer jax.checkpoint).
    self.assertLen(pallas_conds, 2)
    pallas_eqns = _collect_pallas_eqns(jaxpr)
    self.assertLen(pallas_eqns, 4)
    for eqn in pallas_eqns:
      cost = eqn.params.get("cost_estimate")
      self.assertIsNotNone(cost)
      self.assertGreater(cost.flops, 0)
      self.assertGreater(cost.bytes_accessed, 0)

  @parameterized.parameters(64, 128)
  def test_strong_decay_no_nan_fwd_bwd(self, chunk_size: int):
    # Matches arg_specs.py gk range [-5.0, 0.0], where cumulative log-decay over
    # a 128-token chunk exceeds float32 exp2 range without clamping/splitting.
    q, k, v, alpha, beta, _, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(909), 1, 256, 2, 64, 64, dtype=jnp.float32
    )
    gk = jax.random.uniform(
        jax.random.PRNGKey(910), (1, 256, 2, 64), minval=-5.0, maxval=0.0
    )
    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        precision="highest", bypass_device_check=True
    )

    def pallas_loss(q_, k_, v_, a_, b_, gk_, s0_):
      o_, s_ = op_instance(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      return jnp.sum(o_ * grad_out) + jnp.sum(s_ * grad_final_state), (o_, s_)

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      o_, s_ = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      return jnp.sum(o_ * grad_out) + jnp.sum(s_ * grad_final_state), (o_, s_)

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        pallas_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)
    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    self.assertTrue(np.all(np.isfinite(np.asarray(actual_out))))
    self.assertTrue(np.all(np.isfinite(np.asarray(actual_s))))
    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      self.assertTrue(np.all(np.isfinite(np.asarray(actual_g))), msg=name)
      np.testing.assert_allclose(
          actual_g, expected_g, rtol=1e-3, atol=1e-3, err_msg=name
      )

  def test_invalid_chunk_size_raises(self):
    q = jnp.ones((1, 100, 2, 16), dtype=jnp.float32)
    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        bypass_device_check=True
    )
    with self.assertRaises(ValueError):
      op_instance.bind(q, q, q, q, q, q, chunk_size=64)
    with self.assertRaises(ValueError):
      pallas_mosaic_tpu.Config(chunk_size=48)
    with self.assertRaises(NotImplementedError):
      q48 = jnp.ones((1, 48, 2, 16), dtype=jnp.float32)
      op_instance(q48, q48, q48, q48, q48, q48, chunk_size=12)
    with self.assertRaises(NotImplementedError):
      q8 = jnp.ones((1, 8, 2, 64), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_pack=2, bypass_device_check=True
      )(q8, q8, q8, q8, q8, q8, chunk_size=8)
    with self.assertRaises(NotImplementedError):
      q_odd_h = jnp.ones((1, 16, 3, 64), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_pack=2, bypass_device_check=True
      )(q_odd_h, q_odd_h, q_odd_h, q_odd_h, q_odd_h, q_odd_h, chunk_size=16)
    with self.assertRaises(NotImplementedError):
      q_bad_k = jnp.ones((1, 16, 2, 32), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_pack=2, bypass_device_check=True
      )(q_bad_k, q_bad_k, q_bad_k, q_bad_k, q_bad_k, q_bad_k, chunk_size=16)
    with self.assertRaises(NotImplementedError):
      q_bad_hg = jnp.ones((1, 16, 4, 64), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_pack=1, head_groups=3, bypass_device_check=True
      )(q_bad_hg, q_bad_hg, q_bad_hg, q_bad_hg, q_bad_hg, q_bad_hg, chunk_size=16)
    with self.assertRaises(ValueError):
      q16_h2 = jnp.ones((1, 16, 2, 64), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_pack=3, bypass_device_check=True
      )(q16_h2, q16_h2, q16_h2, q16_h2, q16_h2, q16_h2, chunk_size=16)
    with self.assertRaises(ValueError):
      q16_h2 = jnp.ones((1, 16, 2, 64), dtype=jnp.float32)
      pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          head_groups=0, bypass_device_check=True
      )(q16_h2, q16_h2, q16_h2, q16_h2, q16_h2, q16_h2, chunk_size=16)
    with self.assertRaises(NotImplementedError):
      q256 = jnp.ones((1, 256, 2, 16), dtype=jnp.float32)
      op_instance._fwd(q256, q256, q256, q256, q256, q256, chunk_size=256)
    with self.assertRaises(NotImplementedError):
      q16 = jnp.ones((1, 16, 2, 16), dtype=jnp.float32)
      op_instance._fwd(q16, q16, q16, q16, q16, q16, chunk_size=4)

  @parameterized.parameters(64, 128)
  def test_matches_float64_step_recurrence_fwd_bwd(self, chunk_size: int):
    # Canonical RWKV-7 (Goose) step-by-step float64 recurrence verification:
    #   S_t = S_{t-1} @ (diag(exp(w_t)) + a_t b_t^T) + v_t k_t^T,  y_t = S_t r_t
    rng = np.random.default_rng(707)
    bsz, seq_len, heads, head_dim = 1, 256, 4, 64
    r = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(np.float32)
    k = rng.standard_normal((bsz, seq_len, heads, head_dim)).astype(np.float32)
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

    op_instance = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
        precision="highest", bypass_device_check=True
    )

    def pallas_loss(q_, k_, v_, a_, b_, gk_, s0_):
      o_, s_ = op_instance(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
      )
      return jnp.sum(o_ * dy) + jnp.sum(s_ * ds_final_kv), (o_, s_)

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        pallas_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        jnp.asarray(r),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.asarray(alpha),
        jnp.asarray(beta),
        jnp.asarray(gk),
        jnp.asarray(s0_kv),
    )

    np.testing.assert_allclose(actual_out, y_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, s_final_ref_kv, rtol=1e-3, atol=1e-3)
    for name, actual_g, ref_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        (dr_ref, dk_ref, dv_ref, da_ref, db_ref, dw_ref, ds0_ref_kv),
    ):
      np.testing.assert_allclose(
          actual_g, ref_g, rtol=1e-3, atol=1e-3, err_msg=name
      )


if __name__ == "__main__":
  absltest.main()
