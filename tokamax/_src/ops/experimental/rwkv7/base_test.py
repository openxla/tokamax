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
"""Unit tests for RWKV-7 base operator and API."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.rwkv7 import api
from tokamax._src.ops.experimental.rwkv7 import base


def _make_inputs(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    val_dim: int,
    dtype: jnp.dtype = jnp.float32,
):
  k0, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
  q = jax.random.normal(
      k0, (batch_size, seq_len, num_heads, key_dim), dtype
  ) * (key_dim**-0.5)
  k = jax.random.normal(
      k1, (batch_size, seq_len, num_heads, key_dim), dtype
  ) * (key_dim**-0.5)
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
  return q, k, v, alpha, beta, gk


class Rwkv7BaseTest(absltest.TestCase):

  def test_base_and_api_match_reference(self):
    q, k, v, alpha, beta, gk = _make_inputs(
        jax.random.PRNGKey(42), 2, 128, 4, 16, 16
    )
    chunk_size = 64

    op_instance = base.Rwkv7()
    actual_out, actual_s = op_instance(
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
    api_out, api_s = api.rwkv7_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        output_final_state=True,
        implementation="xla",
    )

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(api_out, expected_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(api_s, expected_s, rtol=1e-5, atol=1e-5)

  def test_rectangular_kv_and_default_scale(self):
    q, k, v, alpha, beta, gk = _make_inputs(
        jax.random.PRNGKey(7), 2, 64, 3, 16, 32
    )
    out_default, s_default = base.rwkv7_reference(
        q, k, v, alpha, beta, gk, chunk_size=32, output_final_state=True
    )
    out_explicit, s_explicit = base.rwkv7_reference(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=32,
        scale=16**-0.5,
        output_final_state=True,
    )
    self.assertEqual(out_default.shape, (2, 64, 3, 32))
    self.assertEqual(s_default.shape, (2, 3, 16, 32))
    np.testing.assert_allclose(out_default, out_explicit, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s_default, s_explicit, rtol=1e-6, atol=1e-6)

  def test_segment_ids_packing_semantics(self):
    key = jax.random.PRNGKey(99)
    k_in, k_s0, k_do = jax.random.split(key, 3)
    q, k, v, alpha, beta, gk = _make_inputs(k_in, 1, 64, 2, 8, 8)
    s0 = jax.random.normal(k_s0, (1, 2, 8, 8), dtype=jnp.float32) * 0.25
    grad_out = jax.random.normal(k_do, (1, 2, 64, 8), dtype=jnp.float32)
    grad_out = jnp.swapaxes(grad_out, 1, 2)

    # Doc 1: [0..15] with internal padding [16..19] and continuation [20..31],
    # Doc 2: [32..47], negative padding [48..51], Doc 3 (reused ID 1): [52..63].
    seg = np.zeros((1, 64), dtype=np.int32)
    seg[0, 0:16] = 1
    seg[0, 16:20] = 0
    seg[0, 20:32] = 1
    seg[0, 32:48] = 2
    seg[0, 48:52] = -1
    seg[0, 52:64] = 1
    segment_ids = jnp.asarray(seg)

    packed_out, packed_s = base.rwkv7_reference(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=16,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
        segment_ids=segment_ids,
    )

    # Doc 1 continues across internal zero padding and starts from s0.
    doc1_idx = np.r_[0:16, 20:32]
    doc1_out, _ = base.rwkv7_reference(
        q[:, doc1_idx],
        k[:, doc1_idx],
        v[:, doc1_idx],
        alpha[:, doc1_idx],
        beta[:, doc1_idx],
        gk[:, doc1_idx],
        chunk_size=28,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
    )
    # Doc 2 starts from zero state.
    doc2_out, _ = base.rwkv7_reference(
        q[:, 32:48],
        k[:, 32:48],
        v[:, 32:48],
        alpha[:, 32:48],
        beta[:, 32:48],
        gk[:, 32:48],
        chunk_size=16,
        scale=1.0,
        output_final_state=True,
    )
    # Doc 3 reuses ID 1 after ID 2, so it resets to zero state.
    doc3_out, doc3_s = base.rwkv7_reference(
        q[:, 52:64],
        k[:, 52:64],
        v[:, 52:64],
        alpha[:, 52:64],
        beta[:, 52:64],
        gk[:, 52:64],
        chunk_size=12,
        scale=1.0,
        output_final_state=True,
    )

    np.testing.assert_allclose(
        packed_out[:, doc1_idx], doc1_out, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        packed_out[:, 32:48], doc2_out, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        packed_out[:, 52:64], doc3_out, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(packed_s, doc3_s, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(packed_out[:, 16:20], 0.0)
    np.testing.assert_array_equal(packed_out[:, 48:52], 0.0)

    def packed_loss(q_, k_, v_, a_, b_, gk_):
      o_, _ = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=16,
          scale=1.0,
          initial_state=s0,
          segment_ids=segment_ids,
      )
      return jnp.sum(o_ * grad_out)

    grads = jax.grad(packed_loss, argnums=(0, 1, 2, 3, 4, 5))(
        q, k, v, alpha, beta, gk
    )
    for g in grads:
      np.testing.assert_array_equal(g[:, 16:20], 0.0)
      np.testing.assert_array_equal(g[:, 48:52], 0.0)

  def test_matches_float64_step_recurrence_fwd_bwd(self):
    # Canonical RWKV-7 (Goose) parameterization:
    #   S_t = S_{t-1} @ (diag(exp(w_t)) + a_t b_t^T) + v_t k_t^T,  y_t = S_t r_t
    # where S_t has shape [B, H, V, K] (= Tokamax [B, H, K, V]^T),
    # a_t = -kk_t (unit-norm key), b_t = kk_t * iclr_t, w_t = -exp(-0.5) * sig.
    rng = np.random.default_rng(707)
    bsz, seq_len, heads, head_dim = 2, 128, 3, 16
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

    # Pure float64 token-by-token forward + analytical backward in [B, H, V, K].
    r64, k64, v64 = (
        r.astype(np.float64),
        k.astype(np.float64),
        v.astype(np.float64),
    )
    a64, b64, w64 = (
        alpha.astype(np.float64),
        beta.astype(np.float64),
        gk.astype(np.float64),
    )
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

    def tokamax_loss(q_, k_, v_, a_, b_, gk_, s0_):
      o_, s_ = base.rwkv7_reference(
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
      return jnp.sum(o_ * dy) + jnp.sum(s_ * ds_final_kv), (o_, s_)

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        tokamax_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(
        jnp.asarray(r),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.asarray(alpha),
        jnp.asarray(beta),
        jnp.asarray(gk),
        jnp.asarray(s0_kv),
    )

    np.testing.assert_allclose(actual_out, y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(actual_s, s_final_ref_kv, rtol=1e-4, atol=1e-4)
    for name, actual_g, ref_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        (dr_ref, dk_ref, dv_ref, da_ref, db_ref, dw_ref, ds0_ref_kv),
    ):
      np.testing.assert_allclose(
          actual_g, ref_g, rtol=1e-4, atol=1e-4, err_msg=name
      )


if __name__ == "__main__":
  absltest.main()
