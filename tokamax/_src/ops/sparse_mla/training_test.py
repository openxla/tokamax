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
"""Tests for unpaged training SparseMLA reference, API, bitonic, and meta."""

from __future__ import annotations

import math
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike  # pylint: disable=g-importing-member
import numpy as np
import tokamax
from tokamax._src.ops.sparse_mla import api
from tokamax._src.ops.sparse_mla import training_bitonic
from tokamax._src.ops.sparse_mla import training_meta
from tokamax._src.ops.sparse_mla import training_reference


def _interpret() -> bool:
  return jax.default_backend() != "tpu"


def _make_sparse_mla_inputs(
    *,
    b: int = 2,
    t: int = 16,
    s: int = 32,
    h: int = 4,
    d_nope: int = 32,
    d_rope: int = 16,
    k: int = 8,
    dtype: DTypeLike = jnp.float32,
    with_sinks: bool = True,
    with_invalid: bool = True,
    seed: int = 0,
):
  rng = np.random.default_rng(seed)
  q_nope = jnp.asarray(
      rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=dtype
  )
  q_rope = jnp.asarray(
      rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=dtype
  )
  k_nope = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=dtype)
  k_rope = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=dtype)
  sinks = (
      jnp.asarray(rng.standard_normal((h,)) * 0.5, dtype=jnp.float32)
      if with_sinks
      else None
  )
  idx = np.full((b, t, k), -1, dtype=np.int32)
  for bi in range(b):
    for ti in range(t):
      if with_invalid:
        n_valid = int(rng.integers(0, min(k, s) + 1))
      else:
        n_valid = min(k, s)
      if n_valid > 0:
        picked = np.sort(rng.choice(s, size=n_valid, replace=False))
        idx[bi, ti, :n_valid] = picked
  return q_nope, q_rope, k_nope, k_rope, jnp.asarray(idx), sinks


def _dense_mla_ref(
    q_nope: jax.Array,
    q_rope: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array,
    attention_sinks: jax.Array | None,
    sm_scale: float = 1.0,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  q_full = jnp.concatenate([q_nope, q_rope], axis=-1).astype(jnp.float32)
  k_full = jnp.concatenate([k_nope, k_rope], axis=-1).astype(jnp.float32)
  logits = jnp.einsum(
      "bthc,bsc->bths",
      q_full,
      k_full,
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  ) * jnp.float32(sm_scale)
  if mask is not None:
    mask_h = mask[:, :, None, :]
    masked_logits = jnp.where(mask_h, logits, -jnp.inf)
  else:
    mask_h = None
    masked_logits = logits
  max_logit = jnp.max(masked_logits, axis=-1)
  floor = jnp.float32(training_reference.M_FLOOR)
  if attention_sinks is not None:
    sink32 = attention_sinks[None, None, :].astype(jnp.float32)
    m = jnp.maximum(max_logit, jnp.maximum(sink32, floor))
    sink_finite = jnp.isfinite(sink32)
    sink_term = jnp.where(
        sink_finite, jnp.exp(jnp.where(sink_finite, sink32 - m, 0.0)), 0.0
    )
  else:
    m = jnp.maximum(max_logit, floor)
    sink_term = jnp.float32(0.0)
  if mask_h is not None:
    p = jnp.where(
        mask_h, jnp.exp(jnp.where(mask_h, logits - m[..., None], 0.0)), 0.0
    )
  else:
    p = jnp.exp(logits - m[..., None])
  den = jnp.sum(p, axis=-1) + sink_term
  pos = den > 0.0
  den_safe = jnp.where(pos, den, 1.0)
  probs = jnp.where(pos[..., None], p / den_safe[..., None], 0.0)
  out = jnp.einsum(
      "bths,bsc->bthc",
      probs,
      k_nope.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )
  lse = jnp.where(pos, m + jnp.log(den_safe), m)
  return out.astype(q_nope.dtype), lse, max_logit


class TrainingApiTest(parameterized.TestCase):

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      with_sinks=[False, True],
      d_dims=[(32, 16), (64, 32)],
  )
  def test_matches_dense_attention_fwd_and_bwd(
      self,
      dtype: DTypeLike,
      with_sinks: bool,
      d_dims: tuple[int, int],
  ):
    d_nope, d_rope = d_dims
    b, t, s, h = 2, 8, 12, 4
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    q_nope, q_rope, k_nope, k_rope, _, sinks = _make_sparse_mla_inputs(
        b=b,
        t=t,
        s=s,
        h=h,
        d_nope=d_nope,
        d_rope=d_rope,
        k=s,
        dtype=dtype,
        with_sinks=with_sinks,
        with_invalid=False,
        seed=1,
    )
    all_idx = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, t, s))
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)

    expected_out, expected_lse, expected_mx = _dense_mla_ref(
        q_nope, q_rope, k_nope, k_rope, sinks, sm_scale=sm_scale
    )
    actual_out, (actual_lse, actual_mx) = api.sparse_mla_training(
        q_unified,
        k_nope,
        all_idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        return_residuals=True,
    )
    tol = 1e-5 if dtype == jnp.float32 else 2e-2
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32),
        expected_out.astype(jnp.float32),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(actual_lse, expected_lse, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_mx, expected_mx, rtol=1e-5, atol=1e-5)

    dout = jnp.asarray(
        np.random.default_rng(7).standard_normal(expected_out.shape),
        dtype=dtype,
    )

    def ref_loss(qn, qr, kn, kr, sk):
      out, _, _ = _dense_mla_ref(qn, qr, kn, kr, sk, sm_scale=sm_scale)
      return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))

    def sparse_loss(qn, qr, kn, kr, sk):
      out = api.sparse_mla_training(
          qn,
          kn,
          all_idx,
          q_rope=qr,
          k_rope=kr,
          attention_sinks=sk,
          sm_scale=sm_scale,
      )
      return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))

    argnums = (0, 1, 2, 3, 4) if with_sinks else (0, 1, 2, 3)
    ref_grads = jax.grad(ref_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    sparse_grads = jax.grad(sparse_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    gtol = 1e-4 if dtype == jnp.float32 else 3e-2
    for rg, sg in zip(ref_grads, sparse_grads, strict=True):
      np.testing.assert_allclose(
          sg.astype(jnp.float32),
          rg.astype(jnp.float32),
          rtol=gtol,
          atol=gtol,
      )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      with_sinks=[False, True],
  )
  def test_masked_sparse_subset_matches_dense_fwd_and_bwd(
      self,
      dtype: DTypeLike,
      with_sinks: bool,
  ):
    b, t, s, h, d_nope, d_rope, k = 2, 8, 20, 4, 32, 16, 8
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    q_nope, q_rope, k_nope, k_rope, _, sinks = _make_sparse_mla_inputs(
        b=b,
        t=t,
        s=s,
        h=h,
        d_nope=d_nope,
        d_rope=d_rope,
        k=k,
        dtype=dtype,
        with_sinks=with_sinks,
        with_invalid=False,
        seed=11,
    )
    rng = np.random.default_rng(12)
    idx_np = np.full((b, t, k), -1, dtype=np.int32)
    mask_np = np.zeros((b, t, s), dtype=bool)
    for bi in range(b):
      for ti in range(t):
        if ti == 0:
          # Mix of < 0 and >= s invalid entries with zero valid keys.
          idx_np[bi, ti, :4] = -3
          idx_np[bi, ti, 4:] = s + 2
          continue
        n_valid = int(rng.integers(1, k - 1))
        picked = np.sort(rng.choice(s, size=n_valid, replace=False))
        idx_np[bi, ti, :n_valid] = picked
        mask_np[bi, ti, picked] = True
        # Populate invalid tail with both < 0 and >= s sentinels.
        idx_np[bi, ti, n_valid] = -5
        if n_valid + 1 < k:
          idx_np[bi, ti, n_valid + 1 :] = s + ti
    idx = jnp.asarray(idx_np)
    mask = jnp.asarray(mask_np)
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)

    expected_out, expected_lse, expected_mx = _dense_mla_ref(
        q_nope, q_rope, k_nope, k_rope, sinks, sm_scale=sm_scale, mask=mask
    )
    actual_out, (actual_lse, actual_mx) = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        return_residuals=True,
    )
    tol = 1e-5 if dtype == jnp.float32 else 2e-2
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32),
        expected_out.astype(jnp.float32),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(actual_lse, expected_lse, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_mx, expected_mx, rtol=1e-5, atol=1e-5)

    dout = jnp.asarray(
        np.random.default_rng(13).standard_normal(expected_out.shape),
        dtype=dtype,
    )

    def ref_loss(qn, qr, kn, kr, sk):
      out, _, _ = _dense_mla_ref(
          qn, qr, kn, kr, sk, sm_scale=sm_scale, mask=mask
      )
      return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))

    def sparse_loss(qn, qr, kn, kr, sk):
      out = api.sparse_mla_training(
          qn,
          kn,
          idx,
          q_rope=qr,
          k_rope=kr,
          attention_sinks=sk,
          sm_scale=sm_scale,
      )
      return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))

    argnums = (0, 1, 2, 3, 4) if with_sinks else (0, 1, 2, 3)
    ref_grads = jax.grad(ref_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    sparse_grads = jax.grad(sparse_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    gtol = 1e-4 if dtype == jnp.float32 else 3e-2
    for rg, sg in zip(ref_grads, sparse_grads, strict=True):
      np.testing.assert_allclose(
          sg.astype(jnp.float32),
          rg.astype(jnp.float32),
          rtol=gtol,
          atol=gtol,
      )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      with_sinks=[False, True],
  )
  def test_split_q_matches_unified_q_bitwise(
      self, dtype: DTypeLike, with_sinks: bool
  ):
    q_nope, q_rope, k_nope, k_rope, idx, sinks = _make_sparse_mla_inputs(
        b=2,
        t=16,
        s=32,
        h=4,
        d_nope=64,
        d_rope=32,
        k=8,
        dtype=dtype,
        with_sinks=with_sinks,
        with_invalid=True,
        seed=2,
    )
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)
    out_u, (lse_u, mx_u) = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=0.125,
        return_residuals=True,
    )
    out_s, (lse_s, mx_s) = api.sparse_mla_training(
        q_nope,
        k_nope,
        idx,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=0.125,
        return_residuals=True,
    )
    np.testing.assert_array_equal(out_s, out_u)
    np.testing.assert_array_equal(lse_s, lse_u)
    np.testing.assert_array_equal(mx_s, mx_u)

    dout = jnp.ones_like(out_u, dtype=jnp.float32)

    def loss_u(qu, kn, kr, sk):
      o = api.sparse_mla_training(
          qu, kn, idx, k_rope=kr, attention_sinks=sk, sm_scale=0.125
      )
      return jnp.sum(o.astype(jnp.float32) * dout)

    def loss_s(qn, qr, kn, kr, sk):
      o = api.sparse_mla_training(
          qn,
          kn,
          idx,
          q_rope=qr,
          k_rope=kr,
          attention_sinks=sk,
          sm_scale=0.125,
      )
      return jnp.sum(o.astype(jnp.float32) * dout)

    if with_sinks:
      dqu, dkn_u, dkr_u, dsk_u = jax.grad(loss_u, argnums=(0, 1, 2, 3))(
          q_unified, k_nope, k_rope, sinks
      )
      dqn_s, dqr_s, dkn_s, dkr_s, dsk_s = jax.grad(
          loss_s, argnums=(0, 1, 2, 3, 4)
      )(q_nope, q_rope, k_nope, k_rope, sinks)
      np.testing.assert_array_equal(dsk_s, dsk_u)
    else:
      dqu, dkn_u, dkr_u = jax.grad(loss_u, argnums=(0, 1, 2))(
          q_unified, k_nope, k_rope, sinks
      )
      dqn_s, dqr_s, dkn_s, dkr_s = jax.grad(loss_s, argnums=(0, 1, 2, 3))(
          q_nope, q_rope, k_nope, k_rope, sinks
      )
    np.testing.assert_array_equal(
        jnp.concatenate([dqn_s, dqr_s], axis=-1), dqu
    )
    np.testing.assert_array_equal(dkn_s, dkn_u)
    np.testing.assert_array_equal(dkr_s, dkr_u)

  def test_chunked_scan_matches_unchunked_fwd_and_bwd(self):
    q_nope, q_rope, k_nope, k_rope, idx, sinks = _make_sparse_mla_inputs(
        b=2, t=16, s=24, h=4, d_nope=32, d_rope=16, k=6, seed=3
    )
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)
    out_full, (lse_full, mx_full) = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        return_residuals=True,
    )
    out_chunk, (lse_chunk, mx_chunk) = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        q_chunk_size=4,
        return_residuals=True,
    )
    np.testing.assert_allclose(out_chunk, out_full, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(lse_chunk, lse_full, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mx_chunk, mx_full, rtol=1e-6, atol=1e-6)

    def loss(qu, kn, kr, sk, chunk):
      o, _ = api.sparse_mla_training(
          qu,
          kn,
          idx,
          k_rope=kr,
          attention_sinks=sk,
          q_chunk_size=chunk,
          return_residuals=True,
      )
      return jnp.sum(o)

    g_full = jax.grad(loss, argnums=(0, 1, 2, 3))(
        q_unified, k_nope, k_rope, sinks, None
    )
    g_chunk = jax.grad(loss, argnums=(0, 1, 2, 3))(
        q_unified, k_nope, k_rope, sinks, 4
    )
    for gf, gc in zip(g_full, g_chunk, strict=True):
      np.testing.assert_allclose(gc, gf, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(None, "finite", "neg_inf")
  def test_all_masked_rows_finite_and_zero_grad(self, sink_mode: str | None):
    q_nope, q_rope, k_nope, k_rope, idx, _ = _make_sparse_mla_inputs(
        b=1, t=8, s=16, h=4, d_nope=32, d_rope=16, k=4, with_sinks=False, seed=4
    )
    idx = idx.at[:, :4, :].set(-1)
    if sink_mode is None:
      sinks = None
    elif sink_mode == "finite":
      sinks = jnp.array([-1.0, 0.0, 1.5, -5.0], dtype=jnp.float32)
    else:
      sinks = jnp.full((4,), -jnp.inf, dtype=jnp.float32)

    out, (lse, mx) = api.sparse_mla_training(
        q_nope,
        k_nope,
        idx,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=sinks,
        return_residuals=True,
    )
    np.testing.assert_array_equal(out[:, :4], 0.0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(lse))))
    self.assertTrue(bool(jnp.all(jnp.isneginf(mx[:, :4]))))
    if sink_mode in (None, "neg_inf"):
      np.testing.assert_array_equal(
          lse[:, :4], jnp.full_like(lse[:, :4], training_reference.M_FLOOR)
      )

    def loss(qn, qr, kn, kr, sk):
      o = api.sparse_mla_training(
          qn, kn, idx, q_rope=qr, k_rope=kr, attention_sinks=sk
      )
      return jnp.sum(o)

    argnums = (0, 1, 2, 3, 4) if sinks is not None else (0, 1, 2, 3)
    grads = jax.grad(loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    for g in grads:
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
    np.testing.assert_array_equal(grads[0][:, :4], 0.0)
    np.testing.assert_array_equal(grads[1][:, :4], 0.0)

  @parameterized.parameters(False, True)
  def test_packed_multi_document_straddling_blocks_and_tail_padding(
      self, with_sinks: bool
  ):
    # Pack 3 docs of lengths (5, 6, 7) + 6 padded tail tokens = 24 tokens so
    # every doc boundary (5, 11, 18) straddles a qb=4 query block.
    b, t, s, h, d_nope, d_rope, k, qb = 1, 24, 24, 4, 32, 16, 4, 4
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    q_nope, q_rope, k_nope, k_rope, _, sinks = _make_sparse_mla_inputs(
        b=b,
        t=t,
        s=s,
        h=h,
        d_nope=d_nope,
        d_rope=d_rope,
        k=k,
        dtype=jnp.float32,
        with_sinks=with_sinks,
        with_invalid=False,
        seed=17,
    )
    doc_spans = [(0, 5), (5, 11), (11, 18)]
    rng = np.random.default_rng(18)
    idx_np = np.full((b, t, k), -1, dtype=np.int32)
    mask_np = np.zeros((b, t, s), dtype=bool)
    for start, end in doc_spans:
      for qi in range(start, end):
        avail = np.arange(start, qi + 1, dtype=np.int32)
        n_pick = min(k, len(avail))
        picked = np.sort(rng.choice(avail, size=n_pick, replace=False))
        idx_np[0, qi, :n_pick] = picked
        mask_np[0, qi, picked] = True
    idx = jnp.asarray(idx_np)
    mask = jnp.asarray(mask_np)
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)

    expected_out, expected_lse, expected_mx = _dense_mla_ref(
        q_nope, q_rope, k_nope, k_rope, sinks, sm_scale=sm_scale, mask=mask
    )
    actual_out, (actual_lse, actual_mx) = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        topk_is_sorted=True,
        return_residuals=True,
    )
    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_lse, expected_lse, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_mx, expected_mx, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual_out[:, 18:], 0.0)

    # Perturbing doc 1 KV must not change doc 0 or doc 2 outputs.
    k_nope_pert = k_nope.at[:, 5:11].add(10.0)
    k_rope_pert = k_rope.at[:, 5:11].add(10.0)
    out_pert = api.sparse_mla_training(
        q_unified,
        k_nope_pert,
        idx,
        k_rope=k_rope_pert,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        topk_is_sorted=True,
    )
    np.testing.assert_array_equal(out_pert[:, :5], actual_out[:, :5])
    np.testing.assert_array_equal(out_pert[:, 11:18], actual_out[:, 11:18])

    dout = jnp.asarray(
        np.random.default_rng(19).standard_normal(expected_out.shape),
        dtype=jnp.float32,
    )

    def ref_loss(qn, qr, kn, kr, sk):
      out, _, _ = _dense_mla_ref(
          qn, qr, kn, kr, sk, sm_scale=sm_scale, mask=mask
      )
      return jnp.sum(out * dout)

    def sparse_loss(qn, qr, kn, kr, sk):
      out = api.sparse_mla_training(
          qn,
          kn,
          idx,
          q_rope=qr,
          k_rope=kr,
          attention_sinks=sk,
          sm_scale=sm_scale,
          topk_is_sorted=True,
      )
      return jnp.sum(out * dout)

    argnums = (0, 1, 2, 3, 4) if with_sinks else (0, 1, 2, 3)
    ref_grads = jax.grad(ref_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    sparse_grads = jax.grad(sparse_loss, argnums=argnums)(
        q_nope, q_rope, k_nope, k_rope, sinks
    )
    for rg, sg in zip(ref_grads, sparse_grads, strict=True):
      self.assertTrue(bool(jnp.all(jnp.isfinite(sg))))
      np.testing.assert_allclose(sg, rg, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(sparse_grads[0][:, 18:], 0.0)
    np.testing.assert_array_equal(sparse_grads[1][:, 18:], 0.0)
    np.testing.assert_array_equal(sparse_grads[2][:, 18:], 0.0)
    np.testing.assert_array_equal(sparse_grads[3][:, 18:], 0.0)

    # Union metadata keeps straddling blocks isolated per doc and tail empty.
    meta = training_meta.build_union_meta(
        idx[0], num_keys=s, qb=qb, seg=8, use_bitonic=False
    )
    rows, mem = training_meta.segments_dense(meta)
    rows_np, mem_np = np.asarray(rows), np.asarray(mem)
    grp_np = np.asarray(meta.seg_group)
    nseg = int(meta.num_seg)
    self.assertEqual(int(meta.usize[-1]), 0)
    for blk in range(meta.nb):
      b_segs = [si for si in range(nseg) if grp_np[si] == blk]
      for r in range(qb):
        qi = blk * qb + r
        expected_keys = sorted(int(v) for v in idx_np[0, qi] if 0 <= v < s)
        actual_keys = []
        for si in b_segs:
          for j in range(rows_np.shape[1]):
            if rows_np[si, j] >= 0 and ((int(mem_np[si, j]) >> r) & 1):
              actual_keys.append(int(rows_np[si, j]))
        self.assertEqual(actual_keys, expected_keys)

  def test_public_reexport_and_validation(self):
    q_nope, q_rope, k_nope, k_rope, idx, sinks = _make_sparse_mla_inputs(
        b=1, t=8, s=16, h=4, d_nope=32, d_rope=16, k=4, seed=5
    )
    q_unified = jnp.concatenate([q_nope, q_rope], axis=-1)
    out = tokamax.ops.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        implementation=("xla",),
    )
    self.assertEqual(out.shape, (1, 8, 4, 32))
    out_sorted = tokamax.ops.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        topk_is_sorted=True,
        implementation=("xla",),
    )
    np.testing.assert_array_equal(out_sorted, out)

    with self.assertRaisesRegex(NotImplementedError, "k_rope=None"):
      api.sparse_mla_training(q_nope, k_nope, idx, implementation="xla")
    with self.assertRaisesRegex(ValueError, "q_rope requires k_rope"):
      api.sparse_mla_training(
          q_nope, k_nope, idx, q_rope=q_rope, implementation="xla"
      )
    with self.assertRaisesRegex(ValueError, "empty sequence"):
      api.sparse_mla_training(
          q_unified, k_nope, idx, k_rope=k_rope, implementation=()
      )
    with self.assertRaisesRegex(ValueError, "Unknown implementation"):
      api.sparse_mla_training(
          q_unified,
          k_nope,
          idx,
          k_rope=k_rope,
          implementation=cast(Any, "unknown"),
      )
    with self.assertRaisesRegex(ValueError, "unified q dim"):
      api.sparse_mla_training(q_nope, k_nope, idx, k_rope=k_rope)
    with self.assertRaisesRegex(ValueError, "split q_rope"):
      api.sparse_mla_training(
          q_unified, k_nope, idx, q_rope=q_rope, k_rope=k_rope
      )
    with self.assertRaisesRegex(ValueError, "q_chunk_size"):
      api.sparse_mla_training(
          q_unified, k_nope, idx, k_rope=k_rope, q_chunk_size=3
      )
    with self.assertRaisesRegex(ValueError, "positive"):
      api.sparse_mla_training(
          jnp.zeros((1, 0, 4, 48), dtype=jnp.float32),
          k_nope,
          jnp.zeros((1, 0, 4), dtype=jnp.int32),
          k_rope=k_rope,
      )

    # Dtype mismatch checks in SparseMlaTraining.bind().
    with self.assertRaisesRegex(ValueError, "matching dtypes"):
      api.sparse_mla_training(
          q_unified, k_nope.astype(jnp.bfloat16), idx, k_rope=k_rope
      )
    with self.assertRaisesRegex(ValueError, "matching dtypes"):
      api.sparse_mla_training(
          q_unified, k_nope, idx, k_rope=k_rope.astype(jnp.bfloat16)
      )
    with self.assertRaisesRegex(ValueError, "q_rope dtype"):
      api.sparse_mla_training(
          q_nope,
          k_nope,
          idx,
          q_rope=q_rope.astype(jnp.bfloat16),
          k_rope=k_rope,
      )

    # Implementation sequence fallback and NotImplementedError / ExceptionGroup.
    def _unsupported_a(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("backend A unsupported")

    def _unsupported_b(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("backend B unsupported")

    out_fallback = api.sparse_mla_training(
        q_unified,
        k_nope,
        idx,
        k_rope=k_rope,
        attention_sinks=sinks,
        implementation=(_unsupported_a, "xla"),
    )
    np.testing.assert_array_equal(out_fallback, out)

    with self.assertRaisesRegex(NotImplementedError, "backend A unsupported"):
      api.sparse_mla_training(
          q_unified,
          k_nope,
          idx,
          k_rope=k_rope,
          implementation=(_unsupported_a,),
      )
    with self.assertRaises(ExceptionGroup) as ctx:
      api.sparse_mla_training(
          q_unified,
          k_nope,
          idx,
          k_rope=k_rope,
          implementation=(_unsupported_a, _unsupported_b),
      )
    self.assertLen(ctx.exception.exceptions, 2)
    self.assertTrue(
        all(
            isinstance(e, NotImplementedError)
            for e in ctx.exception.exceptions
        )
    )


class TrainingBitonicTest(parameterized.TestCase):

  @parameterized.parameters(
      (1, 1024, 1), (4, 256, 1), (8, 128, 2), (16, 128, 1), (32, 32, 1)
  )
  def test_union_rows_matches_xla_union_core(self, qb: int, k: int, g: int):
    nb = 2 if _interpret() else 4
    t = nb * qb
    num_keys = 4096
    seg = 256
    rng = np.random.default_rng(50 + qb * 10 + k + g)
    idx = np.full((t, k), -1, dtype=np.int32)
    for qi in range(t):
      if qi < qb:
        # First block completely empty.
        continue
      n_valid = int(rng.integers(1, k + 1))
      idx[qi, :n_valid] = np.sort(
          rng.choice(num_keys, size=n_valid, replace=False)
      )
    idx_j = jnp.asarray(idx)
    uk_ref, um_ref, us_ref = training_meta.union_core(idx_j, num_keys, qb, seg)
    uk_bt, um_bt, us_bt = training_meta.union_core_fast(
        idx_j,
        num_keys,
        qb,
        seg,
        use_bitonic=True,
        step_elems=g * qb * k,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(uk_bt, uk_ref)
    np.testing.assert_array_equal(um_bt, um_ref)
    np.testing.assert_array_equal(us_bt, us_ref)
    if qb == 32:
      # Verify bit 31 (int32 sign bit) is exercised and preserved.
      self.assertTrue(bool(jnp.any(um_bt < 0)))

  def test_bitonic_validation(self):
    x = jnp.zeros((2, 512), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "power of 2"):
      training_bitonic.union_rows(
          x,
          run=128,
          r_bits=2,
          qb=4,
          num_keys=1024,
          empty=training_meta.BIG,
          interpret=_interpret(),
      )
    x2 = jnp.zeros((3, 1024), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "divisible"):
      training_bitonic.union_rows(
          x2,
          run=256,
          r_bits=2,
          qb=4,
          num_keys=1024,
          empty=training_meta.BIG,
          g=2,
          interpret=_interpret(),
      )
    x3 = jnp.zeros((2, 1024), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "power of 2"):
      training_bitonic.union_rows(
          x3,
          run=300,
          r_bits=2,
          qb=4,
          num_keys=1024,
          empty=training_meta.BIG,
          interpret=_interpret(),
      )
    with self.assertRaisesRegex(ValueError, "Invalid"):
      training_bitonic.union_rows(
          x3,
          run=256,
          r_bits=1,
          qb=4,
          num_keys=1024,
          empty=training_meta.BIG,
          interpret=_interpret(),
      )


class TrainingMetaTest(parameterized.TestCase):

  def test_build_union_meta_reconstructs_exact_selection(self):
    t, k, num_keys, qb, seg = 32, 32, 512, 8, 64
    rng = np.random.default_rng(100)
    idx = np.full((t, k), -1, dtype=np.int32)
    for qi in range(t):
      if qi // qb == 1:
        continue  # empty block
      n_valid = int(rng.integers(0, k + 1))
      if n_valid > 0:
        idx[qi, :n_valid] = np.sort(
            rng.choice(num_keys, size=n_valid, replace=False)
        )
    meta = training_meta.build_union_meta(
        jnp.asarray(idx), num_keys, qb, seg, use_bitonic=False
    )
    rows, mem = training_meta.segments_dense(meta)
    rows_np = np.asarray(rows)
    mem_np = np.asarray(mem)
    grp_np = np.asarray(meta.seg_group)
    nseg = int(meta.num_seg)
    self.assertEqual(nseg, int(training_meta.needed_segments(meta.usize, seg)))

    for b in range(meta.nb):
      b_segs = [s for s in range(nseg) if grp_np[s] == b]
      self.assertNotEmpty(b_segs)
      for r in range(qb):
        qi = b * qb + r
        expected_keys = sorted(int(v) for v in idx[qi] if 0 <= v < num_keys)
        actual_keys = []
        for s in b_segs:
          for j in range(seg):
            if rows_np[s, j] >= 0 and ((int(mem_np[s, j]) >> r) & 1):
              actual_keys.append(int(rows_np[s, j]))
        self.assertEqual(actual_keys, expected_keys)

  def test_seg_table_multi_part_and_overflow_cap(self):
    t, k, num_keys, qb, seg = 16, 32, 256, 4, 32
    rng = np.random.default_rng(101)
    idx = np.stack([
        np.sort(rng.choice(num_keys, size=k, replace=False)).astype(np.int32)
        for _ in range(t)
    ])
    meta_parts = training_meta.build_union_meta(
        jnp.asarray(idx), num_keys, qb, seg, num_parts=4, use_bitonic=False
    )
    pstart, pcount, part_size = training_meta.part_bounds(
        meta_parts.ukey, meta_parts.usize, num_keys, num_parts=4
    )
    self.assertEqual(part_size, meta_parts.part_size)
    self.assertEqual(int(jnp.sum(pcount)), int(jnp.sum(meta_parts.usize)))
    # Parts are ordered non-decreasingly across active segments.
    nseg = int(meta_parts.num_seg)
    parts = np.asarray(meta_parts.seg_part)[:nseg]
    self.assertTrue(bool(np.all(parts[:-1] <= parts[1:])))
    self.assertEqual(pstart.shape, (4 * meta_parts.nb,))

    # Overflow capacity clamp: cap smaller than needed_segments.
    meta_capped = training_meta.build_union_meta(
        jnp.asarray(idx), num_keys, qb, seg, num_seg_cap=2, use_bitonic=False
    )
    self.assertEqual(int(meta_capped.num_seg), 2)
    self.assertGreater(
        int(training_meta.needed_segments(meta_capped.usize, seg)), 2
    )

  def test_union_meta_pytree_under_jit(self):
    idx = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (8, 16))
    meta = training_meta.build_union_meta(
        idx, num_keys=64, qb=4, seg=32, use_bitonic=False
    )

    @jax.jit
    def total_keys(m: training_meta.UnionMeta) -> jax.Array:
      return jnp.sum(m.usize) + m.num_seg

    self.assertEqual(int(total_keys(meta)), 32 + 2)

  @parameterized.parameters((32, 16), (512, 64))
  def test_pack_latent_and_split_q_parameterized(
      self, d_nope: int, d_rope: int
  ):
    rng = np.random.default_rng(102 + d_nope)
    k_nope = jnp.asarray(rng.standard_normal((4, d_nope)), dtype=jnp.bfloat16)
    k_rope = jnp.asarray(rng.standard_normal((4, d_rope)), dtype=jnp.bfloat16)
    packed = training_meta.pack_latent(k_nope, k_rope)
    self.assertEqual(packed.shape, (4, (d_nope + d_rope) // 2))
    self.assertEqual(packed.dtype, jnp.uint32)

    # Unpack low/high bf16 halves and verify exact equality.
    lo_u16 = (packed & 0xFFFF).astype(jnp.uint16)
    hi_u16 = (packed >> 16).astype(jnp.uint16)
    lo_bf16 = jax.lax.bitcast_convert_type(lo_u16, jnp.bfloat16)
    hi_bf16 = jax.lax.bitcast_convert_type(hi_u16, jnp.bfloat16)
    half_nope = d_nope // 2
    unpacked_nope = jnp.concatenate(
        [lo_bf16[:, :half_nope], hi_bf16[:, :half_nope]], axis=-1
    )
    unpacked_rope = jnp.concatenate(
        [lo_bf16[:, half_nope:], hi_bf16[:, half_nope:]], axis=-1
    )
    np.testing.assert_array_equal(unpacked_nope, k_nope)
    np.testing.assert_array_equal(unpacked_rope, k_rope)

    q = jnp.concatenate([k_nope, k_rope], axis=-1)
    q_lo, q_hi = training_meta.split_q(q, d_nope=d_nope, d_rope=d_rope)
    np.testing.assert_array_equal(q_lo, lo_bf16)
    np.testing.assert_array_equal(q_hi, hi_bf16)

  def test_segment_capacity_multiple_of_16(self):
    cap = training_meta.segment_capacity(
        t=4096, qb=8, seg=512, topk=2048, num_chunks=2, cap_frac=1.0
    )
    self.assertEqual(cap % 16, 0)
    self.assertGreaterEqual(cap, 16)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      training_meta.segment_capacity(
          t=4096, qb=8, seg=512, topk=2048, seg_prior=-1.0
      )

  @parameterized.parameters(
      (4, 16, True),    # qb * k = 64 < MIN_ROW_LEN
      (8, 150, True),   # k not a power of 2
      (3, 512, True),   # qb * k not a power of 2
      (4, 256, False),  # explicit use_bitonic=False
  )
  def test_union_core_fast_fallback_to_xla(
      self, qb: int, k: int, use_bitonic: bool
  ):
    t = 2 * qb
    num_keys = 1024
    seg = 128
    rng = np.random.default_rng(200 + qb + k)
    idx = np.full((t, k), -1, dtype=np.int32)
    for qi in range(t):
      n_valid = int(rng.integers(0, k + 1))
      if n_valid > 0:
        idx[qi, :n_valid] = np.sort(
            rng.choice(num_keys, size=n_valid, replace=False)
        )
    idx_j = jnp.asarray(idx)
    uk_ref, um_ref, us_ref = training_meta.union_core(idx_j, num_keys, qb, seg)
    # interpret=False verifies XLA fallback runs without launching TPU Pallas.
    uk_fast, um_fast, us_fast = training_meta.union_core_fast(
        idx_j,
        num_keys,
        qb,
        seg,
        use_bitonic=use_bitonic,
        interpret=False,
    )
    np.testing.assert_array_equal(uk_fast, uk_ref)
    np.testing.assert_array_equal(um_fast, um_ref)
    np.testing.assert_array_equal(us_fast, us_ref)

  def test_explicit_valid_intersects_index_bounds(self):
    qb, k, nb = 4, 256, 2
    t = nb * qb
    num_keys = 1024
    seg = 256
    rng = np.random.default_rng(210)
    idx = np.full((t, k), -1, dtype=np.int32)
    for qi in range(t):
      picked = np.sort(rng.choice(num_keys, size=k - 8, replace=False))
      idx[qi, : k - 8] = picked
      idx[qi, k - 8 : k - 4] = num_keys + 5  # >= num_keys invalid tail
      idx[qi, k - 4 :] = -1                  # < 0 invalid tail
    # Explicit valid mask erroneously True on both < 0 and >= num_keys entries,
    # and False on interior (non-tail) and tail valid keys.
    valid = np.ones((t, k), dtype=bool)
    valid[:, 0] = False
    valid[:, k // 2] = False
    valid[:, k - 12 : k - 8] = False

    idx_j = jnp.asarray(idx)
    valid_j = jnp.asarray(valid)
    uk_xla, um_xla, us_xla = training_meta.union_core(
        idx_j, num_keys, qb, seg, valid=valid_j
    )
    # Explicit valid falls back to XLA even when use_bitonic=True, avoiding
    # silent bitonic corruption on non-tail masks (interpret=False verifies
    # fallback runs without launching Pallas).
    uk_fast, um_fast, us_fast = training_meta.union_core_fast(
        idx_j,
        num_keys,
        qb,
        seg,
        valid=valid_j,
        use_bitonic=True,
        interpret=False,
    )
    np.testing.assert_array_equal(uk_fast, uk_xla)
    np.testing.assert_array_equal(um_fast, um_xla)
    np.testing.assert_array_equal(us_fast, us_xla)

    meta_fast = training_meta.build_union_meta(
        idx_j,
        num_keys,
        qb,
        seg,
        valid=valid_j,
        num_parts=2,
        use_bitonic=True,
        interpret=False,
    )
    meta_xla = training_meta.build_union_meta(
        idx_j,
        num_keys,
        qb,
        seg,
        valid=valid_j,
        num_parts=2,
        use_bitonic=False,
    )
    np.testing.assert_array_equal(meta_fast.ukey, meta_xla.ukey)
    np.testing.assert_array_equal(meta_fast.umem, meta_xla.umem)
    np.testing.assert_array_equal(meta_fast.usize, meta_xla.usize)
    np.testing.assert_array_equal(meta_fast.seg_start, meta_xla.seg_start)
    np.testing.assert_array_equal(meta_fast.seg_count, meta_xla.seg_count)

    # Every non-sentinel key must be strictly within [0, num_keys).
    uk_flat = np.asarray(uk_xla).reshape(nb, -1)
    for bi in range(nb):
      cnt = int(us_xla[bi])
      self.assertTrue(np.all(uk_flat[bi, :cnt] >= 0))
      self.assertTrue(np.all(uk_flat[bi, :cnt] < num_keys))
      np.testing.assert_array_equal(uk_flat[bi, cnt:], training_meta.BIG)

  def test_part_bounds_clamps_near_big_and_validates_shapes(self):
    # num_keys near BIG where num_parts * part_size exceeds BIG (2**30):
    # 3 * align8(ceil((2**30 - 2) / 3)) = 1073741832 > BIG = 1073741824.
    num_keys = training_meta.BIG - 2
    seg = 16
    nb, nc = 2, 4
    ukey = np.full((nb, nc, seg), training_meta.BIG, dtype=np.int32)
    ukey[0, 0, :4] = [0, 10, training_meta.BIG // 2, num_keys - 1]
    ukey[1, 0, :2] = [100, num_keys - 10]
    usize = jnp.array([4, 2], dtype=jnp.int32)
    ukey_j = jnp.asarray(ukey)

    pstart, pcount, _ = training_meta.part_bounds(
        ukey_j, usize, num_keys, num_parts=3
    )
    self.assertEqual(int(jnp.sum(pcount)), 6)
    self.assertTrue(bool(jnp.all(pstart >= 0)))
    self.assertTrue(bool(jnp.all(pcount >= 0)))

    tb = training_meta.seg_table(ukey_j, usize, num_keys, seg, num_parts=3)
    self.assertEqual(int(jnp.sum(tb["seg_count"])), 6)

    # Small num_keys where aligned part_size leaves trailing empty partitions.
    ukey_small = np.full((1, 3, 8), training_meta.BIG, dtype=np.int32)
    ukey_small[0, 0, :3] = [1, 7, 9]
    usize_small = jnp.array([3], dtype=jnp.int32)
    _, pcount_small, part_size_small = training_meta.part_bounds(
        jnp.asarray(ukey_small), usize_small, num_keys=10, num_parts=4
    )
    self.assertEqual(part_size_small, 8)
    np.testing.assert_array_equal(pcount_small, np.array([2, 1, 0, 0]))

    # Shape validation in seg_table and part_bounds.
    with self.assertRaisesRegex(ValueError, "ukey shape"):
      training_meta.seg_table(ukey_j.reshape(nb, -1), usize, num_keys, seg)
    with self.assertRaisesRegex(ValueError, "ukey shape"):
      training_meta.seg_table(ukey_j, usize, num_keys, seg=8)
    with self.assertRaisesRegex(ValueError, "usize shape"):
      training_meta.seg_table(
          ukey_j, jnp.zeros((nb + 1,), jnp.int32), num_keys, seg
      )
    with self.assertRaisesRegex(ValueError, "ndim >= 2"):
      training_meta.part_bounds(jnp.zeros((4,), jnp.int32), usize, num_keys, 2)
    with self.assertRaisesRegex(ValueError, "usize shape"):
      training_meta.part_bounds(
          ukey_j, jnp.zeros((nb + 1,), jnp.int32), num_keys, 2
      )


if __name__ == "__main__":
  absltest.main()
