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
"""Tests for Pallas Mosaic TPU training SparseMLA backward VJP & SC scatter."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import checkify
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.sparse_mla import api
from tokamax._src.ops.sparse_mla import training_base
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu as tpu_op
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp as vjp_op
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp_kernel as vjp_kernel
from tokamax._src.ops.sparse_mla import training_reference


def _interpret() -> bool:
  return jax.default_backend() != "tpu"


def _make_distinct_topk(
    rng: np.random.Generator,
    t: int,
    s: int,
    k: int,
    *,
    num_masked_rows: int = 0,
    invalid_frac: float = 0.0,
) -> jax.Array:
  rows = np.empty((t, k), dtype=np.int32)
  for i in range(t):
    rows[i] = rng.choice(s, size=k, replace=False).astype(np.int32)
  if invalid_frac > 0.0:
    mask = rng.random((t, k)) < invalid_frac
    rows = np.where(mask, -1, rows)
  if num_masked_rows > 0:
    rows[:num_masked_rows] = -1
  return jnp.asarray(rows, dtype=jnp.int32)


def _make_inputs(
    seed: int,
    *,
    b: int = 1,
    t: int = 8,
    s: int = 64,
    h: int = 8,
    k: int = 16,
    d_nope: int = 256,
    d_rope: int = 64,
    dtype=jnp.bfloat16,
    with_sinks: bool = False,
    num_masked_rows: int = 0,
    invalid_frac: float = 0.0,
):
  rng = np.random.default_rng(seed)
  q_nope = jnp.asarray(
      rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=dtype
  )
  q_rope = jnp.asarray(
      rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=dtype
  )
  q = jnp.concatenate([q_nope, q_rope], axis=-1)
  k_nope = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=dtype)
  k_rope = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=dtype)
  do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=dtype)
  topk = jnp.stack(
      [
          _make_distinct_topk(
              rng,
              t,
              s,
              k,
              num_masked_rows=num_masked_rows,
              invalid_frac=invalid_frac,
          )
          for _ in range(b)
      ],
      axis=0,
  )
  sinks = (
      jnp.asarray(rng.standard_normal((h,)) * 0.5, dtype=jnp.float32)
      if with_sinks
      else None
  )
  return q, q_nope, q_rope, k_nope, k_rope, topk, sinks, do


def _ref_grads(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array,
    topk: jax.Array,
    do: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
):
  """Computes exact XLA reference forward output, LSE, and VJP gradients."""
  def _loss(q_, kn_, kr_, qr_, sinks_):
    out, _ = training_reference.sparse_mla_training_reference(
        q_,
        kn_,
        topk,
        q_rope=qr_,
        k_rope=kr_,
        attention_sinks=sinks_,
        sm_scale=sm_scale,
    )
    return jnp.sum(out.astype(jnp.float32) * do.astype(jnp.float32))

  out_ref, (lse_ref, _) = training_reference.sparse_mla_training_reference(
      q,
      k_nope,
      topk,
      q_rope=q_rope,
      k_rope=k_rope,
      attention_sinks=attention_sinks,
      sm_scale=sm_scale,
  )
  dq, dkn, dkr, dqr, dsinks = jax.grad(_loss, argnums=(0, 1, 2, 3, 4))(
      q, k_nope, k_rope, q_rope, attention_sinks
  )
  return out_ref, lse_ref, dq, dqr, dkn, dkr, dsinks


class ScatterMetadataAndAfterTest(absltest.TestCase):

  def test_dl_row_width_safe_lse_and_sink_grad(self):
    self.assertEqual(vjp_kernel.dl_row_width(256, 64), 384)
    self.assertEqual(vjp_kernel.dl_row_width(512, 64), 640)
    with self.assertRaises(ValueError):
      vjp_kernel.dl_row_width(0, 64)

    lse = jnp.array([1.5, float("-inf"), float("nan")], dtype=jnp.float32)
    safe = vjp_kernel.safe_lse(lse)
    m_floor_f32 = float(np.float32(vjp_kernel.M_FLOOR))
    self.assertAlmostEqual(float(safe[0]), 1.5, places=6)
    self.assertEqual(float(safe[1]), m_floor_f32)
    self.assertEqual(float(safe[2]), m_floor_f32)

    sinks = jnp.array(
        [0.5, float("-inf"), -1.0, float("-inf"), 2.0, float("inf")],
        jnp.float32,
    )
    lse_2d = jnp.array(
        [
            [
                1.0,
                float("-inf"),
                -1.0,
                vjp_kernel.M_FLOOR,
                float("-inf"),
                1.0,
            ]
        ],
        jnp.float32,
    )
    delta_2d = jnp.array([[0.25, 0.0, 0.0, 0.0, 0.0, 0.5]], jnp.float32)
    ds = vjp_kernel.sink_grad(sinks, lse_2d, delta_2d)
    self.assertFalse(bool(jnp.any(jnp.isnan(ds))))
    self.assertAlmostEqual(float(ds[0]), -np.exp(0.5 - 1.0) * 0.25, places=6)
    self.assertEqual(float(ds[1]), 0.0)
    self.assertEqual(float(ds[2]), 0.0)
    self.assertEqual(float(ds[3]), 0.0)
    # Finite sink with -inf lse and +inf sink must both return 0.0 without NaN.
    self.assertEqual(float(ds[4]), 0.0)
    self.assertEqual(float(ds[5]), 0.0)

  def test_after_tie_sentinel_preserves_index(self):
    idx = jnp.arange(256, dtype=jnp.int32)
    for sentinel in (
        jnp.full((4, 4), float("nan"), dtype=jnp.float32),
        jnp.full((2, 8), float("inf"), dtype=jnp.float32),
        jnp.full((1,), 0x7FFFFFFF, dtype=jnp.int32),
    ):
      out = jax.jit(vjp_kernel.after)(idx, sentinel)
      np.testing.assert_array_equal(np.asarray(out), np.asarray(idx))

  def test_fine_ranges_desc_rows_simulation_and_overflow_bounds(self):
    rng = np.random.default_rng(19)
    t, s, k, qb, seg = 16, 300, 32, 4, 128
    topk = _make_distinct_topk(rng, t, s, k, invalid_frac=0.1)
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(
        topk, s, qb=qb, seg=seg, num_chunks=2, use_bitonic=False,
        interpret=_interpret(),
    )
    metas = vjp_kernel.attach_bwd_meta(metas, s, key_tile=256)

    # Simulate the exact tail-clamped desc_rows scatter loop on fine_ranges and
    # verify exact match against reduce_dl_xla.
    d_tot = 16
    rpd = 16
    _, ncores, nsub = vjp_kernel._sc_geometry()
    sub_keys = 256 // nsub
    s_pad = fwd_kernel.align_up(s, 256 * ncores)
    acc_sim = np.zeros((s_pad, d_tot), dtype=np.float32)
    acc_xla = np.zeros((s, d_tot), dtype=np.float32)

    for ci, meta in enumerate(metas):
      assert meta.x_keys is not None and meta.x_ranges_fine is not None
      dl = jnp.asarray(
          rng.standard_normal((meta.num_seg_cap * seg, d_tot)),
          dtype=jnp.float32,
      )
      acc_xla += np.asarray(
          vjp_kernel.reduce_dl_xla(dl, meta.x_keys, meta, s, d_tot)
      )
      keys_np = np.asarray(meta.x_keys)
      dl_np = np.asarray(dl)
      rng_np = np.asarray(meta.x_ranges_fine)
      n_rows = dl_np.shape[0]
      flags = np.asarray(vjp_kernel.touched_subtiles([meta.x_ranges_fine], 16))
      for e in range(rng_np.shape[0] - 1):
        if flags[e, 0] == 0:
          self.assertTrue(np.all(rng_np[e + 1] == rng_np[e]))
          continue
        k_lo, k_hi = e * sub_keys, (e + 1) * sub_keys
        for blk in range(rng_np.shape[1]):
          lo, hi = int(rng_np[e, blk]), int(rng_np[e + 1, blk])
          if hi <= lo:
            continue
          loa = (lo // 8) * 8
          nch = (hi - loa + rpd - 1) // rpd
          for step in range(nch):
            r0, ls = fwd_kernel.desc_rows(jnp.int32(loa), step, rpd, n_rows)
            r0_i, ls_i = int(r0), int(ls)
            self.assertGreaterEqual(r0_i, 0)
            self.assertLessEqual(r0_i + rpd, n_rows)
            win_lo = max(lo, ls_i)
            win_hi = min(hi, ls_i + rpd)
            for rid in range(r0_i, r0_i + rpd):
              if win_lo <= rid < win_hi:
                key = int(keys_np[rid])
                self.assertGreaterEqual(key, k_lo)
                self.assertLess(key, k_hi)
                acc_sim[key] += dl_np[rid]
      del ci

    np.testing.assert_allclose(acc_sim[:s], acc_xla, rtol=1e-5, atol=1e-5)

    # Under capacity overflow (cap = nb_c = 2), block 0 ranges must stay
    # strictly within [0, seg) and never bleed into block 1 [seg, 2 * seg).
    topk_ovf = jnp.arange(16 * 48, dtype=jnp.int32).reshape(16, 48) % 1024
    ovf_metas, overflow, _ = fwd_kernel.build_chunk_metas_fwd(
        topk_ovf,
        1024,
        qb=4,
        seg=128,
        num_chunks=2,
        cap=2,
        keep_every_block=True,
        use_bitonic=False,
        interpret=_interpret(),
    )
    self.assertTrue(bool(jnp.all(overflow)))
    ovf_metas = vjp_kernel.attach_bwd_meta(ovf_metas, 1024, key_tile=256)
    for meta in ovf_metas:
      assert meta.x_ranges_fine is not None
      rng_np = np.asarray(meta.x_ranges_fine)
      self.assertLessEqual(int(np.max(rng_np[:, 0])), 128)
      self.assertGreaterEqual(int(np.min(rng_np[:, 1])), 128)
      self.assertLessEqual(int(np.max(rng_np[:, 1])), 256)


class BwdStagedAndKdTeacherTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("d256_r64_no_sinks", 256, 64, False),
      ("d256_r64_sinks", 256, 64, True),
      ("d512_r64_no_sinks", 512, 64, False),
      ("d512_r64_sinks", 512, 64, True),
  )
  def test_bwd_matches_xla_grad_dims_and_sinks(
      self, d_nope: int, d_rope: int, with_sinks: bool
  ):
    q, _, _, k_nope, k_rope, topk, sinks, do = _make_inputs(
        seed=110 + d_nope + int(with_sinks),
        b=1,
        t=8,
        s=64,
        h=8,
        k=16,
        d_nope=d_nope,
        d_rope=d_rope,
        with_sinks=with_sinks,
    )
    out_ref, lse_ref, dq_ref, _, dkn_ref, dkr_ref, ds_ref = _ref_grads(
        q, k_nope, k_rope, topk, do, attention_sinks=sinks
    )
    dq, dqr, dkn, dkr, ds = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        qb=4,
        seg=256,
        subt_bwd=2,
        scatter_key_tile=256,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    self.assertIsNone(dqr)
    self.assertEqual(dq.dtype, q.dtype)
    self.assertEqual(dkn.dtype, k_nope.dtype)
    self.assertEqual(dkr.dtype, k_rope.dtype)
    np.testing.assert_allclose(
        np.asarray(dq.astype(jnp.float32)),
        np.asarray(dq_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkn.astype(jnp.float32)),
        np.asarray(dkn_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkr.astype(jnp.float32)),
        np.asarray(dkr_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    if with_sinks:
      assert ds is not None and ds_ref is not None
      np.testing.assert_allclose(
          np.asarray(ds), np.asarray(ds_ref), rtol=2e-2, atol=2e-2
      )
    else:
      self.assertIsNone(ds)

  def test_bwd_unsorted_default_and_sorted_bitonic_at_qb_k_1024(self):
    # Exercises qb * k == 1024 (power of 2 >= 1024) in backward: default
    # use_bitonic_meta=False stays accurate on unsorted topk_indices, while
    # explicit use_bitonic_meta=True matches bitwise on pre-sorted ascending
    # rows (invalid tail).
    t, s, h, k, qb, seg = 16, 256, 8, 64, 16, 256
    q, _, _, k_nope, k_rope, topk_unsorted, sinks, do = _make_inputs(
        seed=260,
        b=1,
        t=t,
        s=s,
        h=h,
        k=k,
        d_nope=256,
        d_rope=64,
        with_sinks=True,
        invalid_frac=0.1,
    )
    out_ref, lse_ref, dq_ref, _, dkn_ref, dkr_ref, ds_ref = _ref_grads(
        q, k_nope, k_rope, topk_unsorted, do, attention_sinks=sinks
    )
    dq_def, _, dkn_def, dkr_def, ds_def = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk_unsorted[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        qb=qb,
        seg=seg,
        subt_bwd=2,
        interpret=_interpret(),
    )
    assert ds_def is not None and ds_ref is not None
    np.testing.assert_allclose(
        np.asarray(dq_def.astype(jnp.float32)),
        np.asarray(dq_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkn_def.astype(jnp.float32)),
        np.asarray(dkn_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkr_def.astype(jnp.float32)),
        np.asarray(dkr_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(ds_def), np.asarray(ds_ref), rtol=2e-2, atol=2e-2
    )

    raw = np.asarray(topk_unsorted[0])
    sorted_rows = np.full_like(raw, -1)
    for qi in range(t):
      valid_keys = np.sort(raw[qi][raw[qi] >= 0])
      sorted_rows[qi, : len(valid_keys)] = valid_keys
    topk_sorted = jnp.asarray(sorted_rows, dtype=jnp.int32)

    dq_bt, _, dkn_bt, dkr_bt, ds_bt = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk_sorted,
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        qb=qb,
        seg=seg,
        subt_bwd=2,
        use_bitonic_meta=True,
        interpret=_interpret(),
    )
    assert ds_bt is not None
    np.testing.assert_array_equal(
        np.asarray(dq_bt.astype(jnp.float32)),
        np.asarray(dq_def.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkn_bt.astype(jnp.float32)),
        np.asarray(dkn_def.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkr_bt.astype(jnp.float32)),
        np.asarray(dkr_def.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(ds_bt), np.asarray(ds_def))

  def test_split_q_bwd_bitwise_identical_and_sm_scale(self):
    q, q_nope, q_rope, k_nope, k_rope, topk, sinks, do = _make_inputs(
        seed=220, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64,
        with_sinks=True,
    )
    sm_scale = 0.125
    out_ref, lse_ref, dq_ref, _, dkn_ref, dkr_ref, ds_ref = _ref_grads(
        q, k_nope, k_rope, topk, do, attention_sinks=sinks, sm_scale=sm_scale
    )
    dq_u, _, dkn_u, dkr_u, ds_u = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        sm_scale=sm_scale,
        qb=4,
        seg=128,
        subt_bwd=1,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    dq_n, dq_r, dkn_s, dkr_s, ds_s = vjp_kernel.sparse_mla_bwd_single(
        q_nope[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        q_rope=q_rope[0],
        attention_sinks=sinks,
        sm_scale=sm_scale,
        qb=4,
        seg=128,
        subt_bwd=1,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    assert dq_r is not None and ds_u is not None and ds_s is not None
    dq_joined = jnp.concatenate([dq_n, dq_r], axis=-1)
    np.testing.assert_array_equal(
        np.asarray(dq_u.astype(jnp.float32)),
        np.asarray(dq_joined.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkn_u.astype(jnp.float32)),
        np.asarray(dkn_s.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkr_u.astype(jnp.float32)),
        np.asarray(dkr_s.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(ds_u), np.asarray(ds_s))

    np.testing.assert_allclose(
        np.asarray(dq_u.astype(jnp.float32)),
        np.asarray(dq_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkn_u.astype(jnp.float32)),
        np.asarray(dkn_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkr_u.astype(jnp.float32)),
        np.asarray(dkr_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(ds_u), np.asarray(ds_ref), rtol=2e-2, atol=2e-2
    )

  @parameterized.named_parameters(
      ("no_sinks", None),
      ("neg_inf_sinks", "neg_inf"),
      ("finite_sinks", "finite"),
  )
  def test_all_masked_rows_bwd_nan_free(self, sink_mode):
    q, _, _, k_nope, k_rope, topk, finite_sinks, do = _make_inputs(
        seed=330,
        b=1,
        t=8,
        s=64,
        h=8,
        k=16,
        d_nope=256,
        d_rope=64,
        with_sinks=True,
        num_masked_rows=2,
        invalid_frac=0.25,
    )
    if sink_mode is None:
      sinks = None
    elif sink_mode == "neg_inf":
      sinks = jnp.full((8,), float("-inf"), dtype=jnp.float32)
    else:
      sinks = finite_sinks

    out_fwd, (lse_fwd, _) = fwd_kernel.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    dq, _, dkn, dkr, ds = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_fwd,
        lse_fwd,
        do[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        subt_bwd=1,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(dq))))
    self.assertFalse(bool(jnp.any(jnp.isnan(dkn))))
    self.assertFalse(bool(jnp.any(jnp.isnan(dkr))))
    if ds is not None:
      self.assertFalse(bool(jnp.any(jnp.isnan(ds))))
    np.testing.assert_array_equal(
        np.asarray(dq[:2].astype(jnp.float32)),
        np.zeros((2, 8, 320), dtype=np.float32),
    )

  def test_multi_chunk_and_rotating_gather_slots_sentinel(self):
    q, _, _, k_nope, k_rope, topk, sinks, do = _make_inputs(
        seed=440, b=1, t=16, s=64, h=8, k=16, d_nope=256, d_rope=64,
        with_sinks=True,
    )
    out_ref, lse_ref, dq_ref, _, dkn_ref, dkr_ref, _ = _ref_grads(
        q, k_nope, k_rope, topk, do, attention_sinks=sinks
    )
    dq_gate, _, dkn_gate, dkr_gate, _ = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        num_chunks=4,
        subt_bwd=1,
        inflight=1,
        use_gather_slots=False,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    dq_slot, _, dkn_slot, dkr_slot, _ = vjp_kernel.sparse_mla_bwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        out_ref[0],
        lse_ref[0],
        do[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        num_chunks=4,
        subt_bwd=1,
        inflight=1,
        use_gather_slots=True,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    with self.assertRaisesRegex(ValueError, "scatter_mode"):
      vjp_kernel.sparse_mla_bwd_single(
          q[0],
          k_nope[0],
          k_rope[0],
          topk[0],
          out_ref[0],
          lse_ref[0],
          do[0],
          qb=4,
          seg=128,
          scatter_mode="invalid",  # type: ignore[arg-type]
          interpret=_interpret(),
      )
    np.testing.assert_array_equal(
        np.asarray(dq_gate.astype(jnp.float32)),
        np.asarray(dq_slot.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkn_gate.astype(jnp.float32)),
        np.asarray(dkn_slot.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(dkr_gate.astype(jnp.float32)),
        np.asarray(dkr_slot.astype(jnp.float32)),
    )
    np.testing.assert_allclose(
        np.asarray(dq_slot.astype(jnp.float32)),
        np.asarray(dq_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkn_slot.astype(jnp.float32)),
        np.asarray(dkn_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkr_slot.astype(jnp.float32)),
        np.asarray(dkr_ref[0].astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )

  def test_in_bwd_kd_teacher_and_fused_kl_match_standalone_and_ref(self):
    q, _, _, k_nope, k_rope, topk, sinks, do = _make_inputs(
        seed=550, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64,
        with_sinks=True,
    )
    qb, seg, h = 4, 256, 8
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(
        topk[0], 64, qb=qb, seg=seg, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = fwd_kernel.pack_latent_padded(k_nope[0], k_rope[0])
    staged = fwd_kernel.stage_latent_rows(
        packed, fwd_kernel.staged_indices(meta, 64), meta.num_seg * seg
    )
    q_blk = q[0].reshape(2, qb * h, 320)
    out_blk, stats_blk = fwd_kernel.fwd_staged(
        q_blk,
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        with_max=True,
        own_max=True,
        blocked=True,
        interpret=_interpret(),
    )
    lse_blk = stats_blk[..., 0:1]
    lns_blk = stats_blk[..., 2:3]
    do_blk = do[0].reshape(2, qb * h, 256)
    delta_blk = jnp.sum(
        do_blk.astype(jnp.float32) * out_blk.astype(jnp.float32),
        axis=-1,
        keepdims=True,
    )
    kd_ratio = vjp_kernel.kd_ratio_from_stats(lse_blk, lns_blk)

    # Standalone teacher vs in-bwd teacher.
    teacher_standalone = vjp_kernel.kd_teacher_staged(
        q_blk,
        staged,
        lns_blk,
        meta,
        heads=h,
        d_nope=256,
        d_rope=64,
        interpret=_interpret(),
    )
    _, _, teacher_bwd = vjp_kernel.bwd_staged(
        q_blk,
        staged,
        meta,
        lse_blk,
        delta_blk,
        do_blk,
        d_nope=256,
        d_rope=64,
        subt=2,
        blocked=True,
        kd_ratio=kd_ratio,
        interpret=_interpret(),
    )
    n_seg = int(meta.num_seg)
    np.testing.assert_allclose(
        np.asarray(teacher_bwd[:n_seg]),
        np.asarray(teacher_standalone[:n_seg]),
        rtol=1e-4,
        atol=1e-4,
    )
    # Every selected row's teacher sums to H / (H + 1e-8) ~= 1.
    row_sums = np.sum(np.asarray(teacher_bwd[:n_seg]), axis=-1)
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=2e-2)

    # Fused in-bwd KL loss & d/dlogq vs exact JAX autodiff (including logq = 0
    # balanced-tie point on a selected slot).
    mem = fwd_kernel.segment_mem(meta)[:n_seg]
    r_idx = jnp.arange(qb, dtype=jnp.int32)[None, :, None]
    sel = (jnp.bitwise_and(jnp.right_shift(mem, r_idx), 1) == 1)
    sel_coords = np.argwhere(np.asarray(sel))
    self.assertNotEmpty(sel_coords)
    tie_s, tie_q, tie_j = (int(c) for c in sel_coords[0])

    rng = np.random.default_rng(551)
    logq = jnp.asarray(
        rng.uniform(-4.0, 0.5, size=(meta.num_seg_cap, qb, seg)),
        dtype=jnp.float32,
    )
    logq = logq.at[tie_s, tie_q, tie_j].set(0.0)
    g_kl = 0.75
    _, _, dlq_bwd, kl_seg = vjp_kernel.bwd_staged(
        q_blk,
        staged,
        meta,
        lse_blk,
        delta_blk,
        do_blk,
        d_nope=256,
        d_rope=64,
        subt=2,
        blocked=True,
        kd_ratio=kd_ratio,
        kd_lq=logq,
        kd_g=g_kl,
        interpret=_interpret(),
    )
    t_live = jnp.where(sel, teacher_bwd[:n_seg], 0.0)

    def _kl_ref(lq_):
      lqv = jnp.where(sel, lq_, 0.0)
      mq = jnp.minimum(lqv, 0.0)
      lse_q = jnp.logaddexp(mq, vjp_kernel._LOG_KD_EPS)
      return jnp.sum(
          jnp.where(
              sel, t_live * (jnp.log(t_live + vjp_kernel._KD_EPS) - lse_q), 0.0
          )
      )

    kl_ref, vjp_fn = jax.vjp(_kl_ref, logq[:n_seg])
    (dlq_ref,) = vjp_fn(jnp.float32(g_kl))
    # JAX's gradient of minimum(x, 0) at x == 0 can be 1.0 or 0.5 depending on
    # lowering; assert the explicit balanced-tie formula at the selected tie
    # point and compare all non-zero entries against JAX autodiff.
    kl_got = float(jnp.sum(kl_seg[:n_seg, 0, 0]))
    self.assertAlmostEqual(kl_got, float(kl_ref), places=4)
    expected_tie = (
        -0.5 * g_kl * float(t_live[tie_s, tie_q, tie_j])
        / (1.0 + vjp_kernel._KD_EPS)
    )
    np.testing.assert_allclose(
        float(dlq_bwd[tie_s, tie_q, tie_j]), expected_tie, rtol=1e-5, atol=1e-5
    )
    non_zero = np.asarray(logq[:n_seg]) != 0.0
    np.testing.assert_allclose(
        np.asarray(dlq_bwd[:n_seg])[non_zero],
        np.asarray(dlq_ref)[non_zero],
        rtol=1e-4,
        atol=1e-4,
    )

  def test_kd_teacher_bwd_staged_and_cap_overflow_guardrails(self):
    q, q_nope, q_rope, k_nope, k_rope, topk, _, do = _make_inputs(
        seed=558, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64
    )
    qb, seg, h = 4, 128, 8
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(
        topk[0], 64, qb=qb, seg=seg, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = fwd_kernel.pack_latent_padded(k_nope[0], k_rope[0])
    staged = fwd_kernel.stage_latent_rows(
        packed, fwd_kernel.staged_indices(meta, 64), meta.num_seg * seg
    )
    q_blk = q[0].reshape(2, qb * h, 320)
    qn_blk = q_nope[0].reshape(2, qb * h, 256)
    qr_blk = q_rope[0].reshape(2, qb * h, 64)
    lns_blk = jnp.zeros((2, qb * h, 1), dtype=jnp.float32)

    meta_2p = dataclasses.replace(meta, num_parts=2)
    with self.assertRaisesRegex(ValueError, "num_parts == 1"):
      vjp_kernel.kd_teacher_staged(
          q_blk, staged, lns_blk, meta_2p, heads=h, d_nope=256, d_rope=64
      )
    with self.assertRaisesRegex(ValueError, "staged shape"):
      vjp_kernel.kd_teacher_staged(
          q_blk, staged[:seg], lns_blk, meta, heads=h, d_nope=256, d_rope=64
      )
    with self.assertRaisesRegex(ValueError, "blk_off"):
      vjp_kernel.kd_teacher_staged(
          q_blk,
          staged,
          lns_blk,
          meta,
          heads=h,
          d_nope=256,
          d_rope=64,
          blk_off=1,
      )
    with self.assertRaisesRegex(ValueError, "q_blk shape"):
      vjp_kernel.kd_teacher_staged(
          qn_blk, staged, lns_blk, meta, heads=h, d_nope=256, d_rope=64
      )
    with self.assertRaisesRegex(ValueError, "lns_blk shape"):
      vjp_kernel.kd_teacher_staged(
          q_blk,
          staged,
          lns_blk[:1],
          meta,
          heads=h,
          d_nope=256,
          d_rope=64,
      )
    with self.assertRaisesRegex(ValueError, "q_rope_blk shape"):
      vjp_kernel.kd_teacher_staged(
          qn_blk,
          staged,
          lns_blk,
          meta,
          heads=h,
          d_nope=256,
          d_rope=64,
          q_rope_blk=qr_blk[:1],
      )
    with self.assertRaisesRegex(ValueError, "blk_off"):
      vjp_kernel.bwd_staged(
          q[0],
          staged,
          meta,
          jnp.zeros((8, h), dtype=jnp.float32),
          jnp.zeros((8, h), dtype=jnp.float32),
          do[0],
          d_nope=256,
          d_rope=64,
          blk_off=1,
      )

    # checkify catches segment capacity overflow in backward when cap is tight.
    q_ovf, _, _, kn_ovf, kr_ovf, _, _, do_ovf = _make_inputs(
        seed=559, b=1, t=16, s=1024, h=8, k=48, d_nope=256, d_rope=64
    )
    topk_ovf = jnp.arange(16 * 48, dtype=jnp.int32).reshape(16, 48) % 1024
    out_ovf = jnp.zeros((16, 8, 256), dtype=jnp.bfloat16)
    lse_ovf = jnp.zeros((16, 8), dtype=jnp.float32)

    def _run_bwd_capped(cap_val: int):
      return vjp_kernel.sparse_mla_bwd_single(
          q_ovf[0],
          kn_ovf[0],
          kr_ovf[0],
          topk_ovf,
          out_ovf,
          lse_ovf,
          do_ovf[0],
          qb=4,
          seg=128,
          num_chunks=2,
          cap=cap_val,
          subt_bwd=1,
          interpret=_interpret(),
      )

    err_ovf, _ = jax.jit(checkify.checkify(lambda: _run_bwd_capped(2)))()
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, "segment capacity overflow"
    ):
      err_ovf.throw()
    err_ok, _ = jax.jit(checkify.checkify(lambda: _run_bwd_capped(8)))()
    err_ok.throw()


class PallasMosaicTpuVjpOpTest(parameterized.TestCase):

  def test_vjp_config_heuristics_and_base_vjp(self):
    op = vjp_op.PallasMosaicTpuSparseMlaTrainingVjp()
    self.assertFalse(op.supports_symbolic_shapes)
    with self.assertRaises(ValueError):
      vjp_op.Config(scatter_mode="invalid")  # type: ignore[arg-type]
    ba = op.bind(
        (
            jax.ShapeDtypeStruct((1, 16, 8), jnp.float32),
            jax.ShapeDtypeStruct((1, 16, 8), jnp.float32),
        ),
        jax.ShapeDtypeStruct((1, 16, 8, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 16, 8, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 16, 8, 320), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 64, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 16, 16), jnp.int32),
        k_rope=jax.ShapeDtypeStruct((1, 64, 64), jnp.bfloat16),
    )
    cfg = op._get_heuristics_config(ba)
    self.assertEqual(cfg.qb, 16)
    self.assertEqual(cfg.scatter_mode, "fence")
    self.assertGreaterEqual(cfg.subt_bwd, 1)
    self.assertIsNone(cfg.vmem_limit_bytes)

    # Large shape (T=8192, H=128, K=2048, d_nope=512, d_rope=64) must chunk
    # enough to keep float32 partial dL within the HBM budget.
    ba_large = op.bind(
        (
            jax.ShapeDtypeStruct((1, 8192, 128), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192, 128), jnp.float32),
        ),
        jax.ShapeDtypeStruct((1, 8192, 128, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8192, 128, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8192, 128, 576), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 32768, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8192, 2048), jnp.int32),
        k_rope=jax.ShapeDtypeStruct((1, 32768, 64), jnp.bfloat16),
    )
    cfg_large = op._get_heuristics_config(ba_large)
    self.assertGreaterEqual(cfg_large.num_chunks, 16)

    # Shapes fitting forward packed_row_width HBM but exceeding backward
    # dl_row_width HBM must be rejected in forward heuristics so api.py falls
    # back to "xla" before jax.grad invokes VJP.
    fwd_op_hbm = tpu_op.PallasMosaicTpuSparseMlaTraining()
    ba_vjp_oom = fwd_op_hbm.bind(
        jax.ShapeDtypeStruct((1, 32, 8, 1152), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 32768, 1024), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 32, 32768), jnp.int32),
        k_rope=jax.ShapeDtypeStruct((1, 32768, 128), jnp.bfloat16),
    )
    with self.assertRaisesRegex(NotImplementedError, "SMEM/HBM"):
      fwd_op_hbm._get_heuristics_config(ba_vjp_oom)

    # Direct base SparseMlaTrainingVjp coverage + bypass_device_check forwarding
    # + b > 1 bfloat16 sink accumulation + float32 fallback.
    q, _, _, k_nope, k_rope, topk, sinks_f32, do = _make_inputs(
        seed=705, b=2, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64,
        with_sinks=True,
    )
    assert sinks_f32 is not None
    sinks_bf16 = sinks_f32.astype(jnp.bfloat16)
    out_ref, lse_ref, dq_ref, _, dkn_ref, dkr_ref, ds_ref = _ref_grads(
        q, k_nope, k_rope, topk, do, attention_sinks=sinks_bf16
    )
    with self.assertRaisesRegex(NotImplementedError, "bfloat16"):
      op._fwd(
          (lse_ref, lse_ref),
          out_ref.astype(jnp.float32),
          do.astype(jnp.float32),
          q.astype(jnp.float32),
          k_nope.astype(jnp.float32),
          topk,
          k_rope=k_rope.astype(jnp.float32),
          config=vjp_op.Config(qb=4, seg=128, subt_bwd=1),
      )

    def _f32_loss(impl, q_, kn_, kr_):
      o = api.sparse_mla_training(
          q_, kn_, topk, k_rope=kr_, implementation=impl
      )
      return jnp.sum(o * do.astype(jnp.float32))

    g_f32_fb = jax.grad(_f32_loss, argnums=(1, 2, 3))(
        ("mosaic_tpu", "xla"),
        q.astype(jnp.float32),
        k_nope.astype(jnp.float32),
        k_rope.astype(jnp.float32),
    )
    g_f32_xla = jax.grad(_f32_loss, argnums=(1, 2, 3))(
        "xla",
        q.astype(jnp.float32),
        k_nope.astype(jnp.float32),
        k_rope.astype(jnp.float32),
    )
    for g_fb, g_x in zip(g_f32_fb, g_f32_xla, strict=True):
      np.testing.assert_array_equal(np.asarray(g_fb), np.asarray(g_x))

    base_vjp = training_base.SparseMlaTrainingVjp()
    grads_base = base_vjp(
        (lse_ref, lse_ref),
        out_ref,
        do,
        q,
        k_nope,
        topk,
        k_rope=k_rope,
        attention_sinks=sinks_bf16,
    )
    self.assertEqual(grads_base["topk_indices"].dtype, jax.dtypes.float0)
    np.testing.assert_allclose(
        np.asarray(grads_base["q"].astype(jnp.float32)),
        np.asarray(dq_ref.astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    ds_base = grads_base["attention_sinks"]
    assert ds_base is not None
    np.testing.assert_allclose(
        np.asarray(ds_base.astype(jnp.float32)),
        np.asarray(ds_ref.astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    with self.assertRaises(NotImplementedError):
      base_vjp(
          (lse_ref, lse_ref),
          out_ref,
          do,
          q,
          k_nope,
          topk,
          k_rope=k_rope,
          return_residuals=True,
      )

    # Forwarding bypass_device_check=True lets jax.grad run in interpret mode
    # off-TPU as well as on TPU, and verifies bf16 sink accumulation across b=2.
    bypass_op = tpu_op.PallasMosaicTpuSparseMlaTraining(
        bypass_device_check=True
    )
    self.assertIsInstance(
        bypass_op.vjp, vjp_op.PallasMosaicTpuSparseMlaTrainingVjp
    )
    assert isinstance(bypass_op.vjp, vjp_op.PallasMosaicTpuSparseMlaTrainingVjp)
    self.assertTrue(bypass_op.vjp.bypass_device_check)
    dq_bp, dkn_bp, dkr_bp, ds_bp = jax.grad(
        lambda q_, kn_, kr_, s_: jnp.sum(
            bypass_op(
                q_, kn_, topk, k_rope=kr_, attention_sinks=s_
            ).astype(jnp.float32)
            * do.astype(jnp.float32)
        ),
        argnums=(0, 1, 2, 3),
    )(q, k_nope, k_rope, sinks_bf16)
    self.assertEqual(ds_bp.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(dq_bp.astype(jnp.float32)),
        np.asarray(dq_ref.astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkn_bp.astype(jnp.float32)),
        np.asarray(dkn_ref.astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dkr_bp.astype(jnp.float32)),
        np.asarray(dkr_ref.astype(jnp.float32)),
        rtol=5e-2,
        atol=5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(ds_bp.astype(jnp.float32)),
        np.asarray(ds_ref.astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )

  @parameterized.parameters(False, True)
  def test_packed_multi_doc_straddling_and_tail_padding_grad(
      self, with_sinks: bool
  ):
    # Pack 3 docs of lengths (5, 6, 7) + 6 all-(-1) padded tail tokens = 24
    # tokens so every doc boundary straddles a qb=4 query block.
    b, t, s, h, k, d_nope, d_rope = 1, 24, 24, 8, 4, 256, 64
    q, _, _, k_nope, k_rope, _, sinks, do = _make_inputs(
        seed=709 + int(with_sinks),
        b=b,
        t=t,
        s=s,
        h=h,
        k=k,
        d_nope=d_nope,
        d_rope=d_rope,
        with_sinks=with_sinks,
    )
    rng = np.random.default_rng(719)
    idx_np = np.full((b, t, k), -1, dtype=np.int32)
    for start, end in ((0, 5), (5, 11), (11, 18)):
      for qi in range(start, end):
        avail = np.arange(start, qi + 1, dtype=np.int32)
        n_pick = min(k, len(avail))
        idx_np[0, qi, :n_pick] = np.sort(
            rng.choice(avail, size=n_pick, replace=False)
        )
    topk = jnp.asarray(idx_np)
    mosaic_op = tpu_op.PallasMosaicTpuSparseMlaTraining(
        config=tpu_op.Config(qb=4, seg=128, row_split=2),
        vjp=vjp_op.PallasMosaicTpuSparseMlaTrainingVjp(
            config=vjp_op.Config(qb=4, seg=128, subt_bwd=1),
            bypass_device_check=True,
        ),
        bypass_device_check=True,
    )

    def _loss(fn, q_, kn_, kr_, s_):
      out = fn(
          q_, kn_, topk, k_rope=kr_, attention_sinks=s_, topk_is_sorted=True
      )
      return jnp.sum(out.astype(jnp.float32) * do.astype(jnp.float32)), out

    argnums = (1, 2, 3, 4) if with_sinks else (1, 2, 3)
    (_, out_tpu), grads_tpu = jax.value_and_grad(
        _loss, argnums=argnums, has_aux=True
    )(mosaic_op, q, k_nope, k_rope, sinks)
    (_, out_xla), grads_xla = jax.value_and_grad(
        _loss, argnums=argnums, has_aux=True
    )(
        lambda *a, **kw: api.sparse_mla_training(
            *a, implementation="xla", **kw
        ),
        q,
        k_nope,
        k_rope,
        sinks,
    )
    np.testing.assert_array_equal(
        np.asarray(out_tpu[:, 18:].astype(jnp.float32)), 0.0
    )
    np.testing.assert_allclose(
        np.asarray(out_tpu.astype(jnp.float32)),
        np.asarray(out_xla.astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    for gt, gx in zip(grads_tpu, grads_xla, strict=True):
      self.assertTrue(bool(jnp.all(jnp.isfinite(gt))))
      np.testing.assert_allclose(
          np.asarray(gt.astype(jnp.float32)),
          np.asarray(gx.astype(jnp.float32)),
          rtol=5e-2,
          atol=5e-2,
      )
    np.testing.assert_array_equal(
        np.asarray(grads_tpu[0][:, 18:].astype(jnp.float32)), 0.0
    )
    np.testing.assert_array_equal(
        np.asarray(grads_tpu[1][:, 18:].astype(jnp.float32)), 0.0
    )
    np.testing.assert_array_equal(
        np.asarray(grads_tpu[2][:, 18:].astype(jnp.float32)), 0.0
    )

  @parameterized.named_parameters(
      ("b1_unified", 1, False, False),
      ("b2_split_sorted", 2, True, True),
  )
  def test_api_grad_and_vjp_mosaic_tpu_matches_xla(
      self, batch_size: int, split_q: bool, topk_is_sorted: bool
  ):
    op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    if not op.supported_on(backend.get_default_device()):
      self.skipTest("Requires TPU7x with SparseCore.")

    q, q_nope, q_rope, k_nope, k_rope, topk, sinks, do = _make_inputs(
        seed=710 + batch_size + int(split_q),
        b=batch_size,
        t=8,
        s=64,
        h=8,
        k=16,
        d_nope=256,
        d_rope=64,
        with_sinks=True,
    )
    if topk_is_sorted:
      topk = jnp.sort(topk, axis=-1)
    q_in = q_nope if split_q else q
    qr_in = q_rope if split_q else None

    def _loss(impl, q_, kn_, kr_, qr_, s_):
      out = api.sparse_mla_training(
          q_,
          kn_,
          topk,
          q_rope=qr_,
          k_rope=kr_,
          attention_sinks=s_,
          sm_scale=0.5,
          topk_is_sorted=topk_is_sorted,
          implementation=impl,
      )
      return jnp.sum(out.astype(jnp.float32) * do.astype(jnp.float32))

    # Exercise both explicit implementation="mosaic_tpu" and default None.
    grads_tpu = jax.jit(
        jax.grad(_loss, argnums=(1, 2, 3, 4, 5)), static_argnums=0
    )("mosaic_tpu", q_in, k_nope, k_rope, qr_in, sinks)
    grads_def = jax.jit(
        jax.grad(_loss, argnums=(1, 2, 3, 4, 5)), static_argnums=0
    )(None, q_in, k_nope, k_rope, qr_in, sinks)
    grads_xla = jax.jit(
        jax.grad(_loss, argnums=(1, 2, 3, 4, 5)), static_argnums=0
    )("xla", q_in, k_nope, k_rope, qr_in, sinks)

    for g_tpu, g_def, g_xla in zip(
        grads_tpu, grads_def, grads_xla, strict=True
    ):
      if g_xla is None:
        self.assertIsNone(g_tpu)
        continue
      np.testing.assert_array_equal(
          np.asarray(g_tpu.astype(jnp.float32)),
          np.asarray(g_def.astype(jnp.float32)),
      )
      np.testing.assert_allclose(
          np.asarray(g_tpu.astype(jnp.float32)),
          np.asarray(g_xla.astype(jnp.float32)),
          rtol=5e-2,
          atol=5e-2,
      )

    # Also verify jax.vjp with traced integer topk_indices returns float0.
    def _fwd_fn(q_, kn_, kr_, idx_):
      return api.sparse_mla_training(
          q_,
          kn_,
          idx_,
          q_rope=qr_in,
          k_rope=kr_,
          attention_sinks=sinks,
          sm_scale=0.5,
          topk_is_sorted=topk_is_sorted,
          implementation="mosaic_tpu",
      )

    out_vjp, vjp_fn = jax.jit(
        lambda a, b, c, d: jax.vjp(_fwd_fn, a, b, c, d)
    )(q_in, k_nope, k_rope, topk)
    self.assertEqual(out_vjp.shape, do.shape)
    dq_v, dkn_v, dkr_v, didx_v = vjp_fn(do)
    self.assertEqual(didx_v.dtype, jax.dtypes.float0)
    np.testing.assert_allclose(
        np.asarray(dq_v.astype(jnp.float32)),
        np.asarray(grads_tpu[0].astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(dkn_v.astype(jnp.float32)),
        np.asarray(grads_tpu[1].astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(dkr_v.astype(jnp.float32)),
        np.asarray(grads_tpu[2].astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_sc_scatter_add_det_fence_and_vec(self):
    if not fwd_kernel.has_sparse_core():
      self.skipTest("Requires SparseCore TPU.")

    rng = np.random.default_rng(810)
    t, s, k, qb, seg, dlw = 16, 512, 32, 4, 128, 384
    topk = _make_distinct_topk(rng, t, s, k, invalid_frac=0.1)
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(
        topk, s, qb=qb, seg=seg, num_chunks=2, use_bitonic=False
    )
    metas = vjp_kernel.attach_bwd_meta(metas, s, key_tile=256)
    _, ncores, _ = vjp_kernel._sc_geometry()
    s_pad = fwd_kernel.align_up(s, 256 * ncores)
    dls = [
        jnp.asarray(
            rng.standard_normal((m.num_seg_cap * seg, dlw)) * 0.25,
            dtype=jnp.float32,
        )
        for m in metas
    ]
    keyss = [m.x_keys for m in metas if m.x_keys is not None]
    rngs = [m.x_ranges_fine for m in metas if m.x_ranges_fine is not None]
    self.assertLen(keyss, len(metas))
    self.assertLen(rngs, len(metas))

    ref = sum(
        vjp_kernel.reduce_dl_xla(dl, keys, m, s, dlw)
        for dl, keys, m in zip(dls, keyss, metas, strict=True)
    )
    acc0 = jnp.zeros((s_pad, dlw), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "key_tile"):
      vjp_kernel.sc_scatter_add_det_inplace(
          dls, keyss, rngs, acc0, key_tile=30
      )
    with self.assertRaisesRegex(ValueError, "len\\(rngs\\)"):
      vjp_kernel.sc_scatter_add_det_inplace(
          dls, keyss, rngs[:1], acc0, key_tile=256
      )
    with self.assertRaisesRegex(ValueError, "nbuf"):
      vjp_kernel.sc_scatter_add_det_inplace(
          dls, keyss, rngs, acc0, key_tile=256, nbuf=0, prefetch=False
      )
    with self.assertRaisesRegex(ValueError, "num_sc_cores"):
      vjp_kernel.sc_scatter_add_det_vec(
          dls, keyss, rngs, acc0, key_tile=256, num_sc_cores=0
      )
    out_fence_1 = vjp_kernel.sc_scatter_add_det_inplace(
        dls, keyss, rngs, acc0, key_tile=256, fence=True, debug_checks=True
    )
    out_fence_2 = vjp_kernel.sc_scatter_add_det_inplace(
        dls, keyss, rngs, acc0, key_tile=256, fence=True, debug_checks=True
    )
    out_vec = vjp_kernel.sc_scatter_add_det_vec(
        dls, keyss, rngs, acc0, key_tile=256, debug_checks=True
    )
    # Cross-run bitwise determinism for fenced scatter-add and exact match vs
    # vec and XLA reference.
    np.testing.assert_array_equal(
        np.asarray(out_fence_1), np.asarray(out_fence_2)
    )
    np.testing.assert_array_equal(
        np.asarray(out_fence_1[:s]), np.asarray(out_vec[:s])
    )
    np.testing.assert_allclose(
        np.asarray(out_fence_1[:s]), np.asarray(ref), rtol=1e-4, atol=1e-4
    )

  def test_sc_scatter_add_guards_out_of_tile_and_unsorted_topk(self):
    if not fwd_kernel.has_sparse_core():
      self.skipTest("Requires SparseCore TPU.")

    rng = np.random.default_rng(811)
    t, s, k, qb, seg, dlw = 16, 512, 32, 4, 128, 384
    topk = _make_distinct_topk(rng, t, s, k)
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(
        topk, s, qb=qb, seg=seg, num_chunks=1, use_bitonic=False
    )
    metas = vjp_kernel.attach_bwd_meta(metas, s, key_tile=256)
    _, ncores, _ = vjp_kernel._sc_geometry()
    s_pad = fwd_kernel.align_up(s, 256 * ncores)
    dl = jnp.asarray(
        rng.standard_normal((metas[0].num_seg_cap * seg, dlw)) * 0.25,
        dtype=jnp.float32,
    )
    keys = metas[0].x_keys
    rngs = metas[0].x_ranges_fine
    assert keys is not None and rngs is not None
    keys_bad = keys.at[0].set(-1).at[1].set(-(2**30)).at[2].set(2**30)
    dl_expected = dl.at[:3].set(0.0)
    acc0 = jnp.zeros((s_pad, dlw), dtype=jnp.float32)

    out_fence_bad = vjp_kernel.sc_scatter_add_det_inplace(
        [dl], [keys_bad], [rngs], acc0, key_tile=256, fence=True,
        debug_checks=True,
    )
    out_fence_exp = vjp_kernel.sc_scatter_add_det_inplace(
        [dl_expected], [keys], [rngs], acc0, key_tile=256, fence=True,
        debug_checks=True,
    )
    out_vec_bad = vjp_kernel.sc_scatter_add_det_vec(
        [dl], [keys_bad], [rngs], acc0, key_tile=256, debug_checks=True
    )
    out_vec_exp = vjp_kernel.sc_scatter_add_det_vec(
        [dl_expected], [keys], [rngs], acc0, key_tile=256, debug_checks=True
    )
    np.testing.assert_array_equal(
        np.asarray(out_fence_bad), np.asarray(out_fence_exp)
    )
    np.testing.assert_array_equal(
        np.asarray(out_vec_bad), np.asarray(out_vec_exp)
    )

    # Mis-sorted topk_indices with leading -1 under use_bitonic_meta=True at
    # qb * K == 1024 must not trigger out-of-bounds SparseCore scatter writes.
    q_u, _, _, kn_u, kr_u, topk_u, _, do_u = _make_inputs(
        seed=812, b=1, t=16, s=512, h=8, k=64, d_nope=256, d_rope=64
    )
    topk_bad = topk_u[0].at[:, 0].set(-1)
    out_u, (lse_u, _) = fwd_kernel.sparse_mla_fwd_single(
        q_u[0], kn_u[0], kr_u[0], topk_bad, qb=16, seg=128,
        use_bitonic_meta=True,
    )
    for mode in ("fence", "vec"):
      dq, _, dkn, dkr, _ = vjp_kernel.sparse_mla_bwd_single(
          q_u[0],
          kn_u[0],
          kr_u[0],
          topk_bad,
          out_u,
          lse_u,
          do_u[0],
          qb=16,
          seg=128,
          scatter_mode=mode,
          scatter_key_tile=256,
          use_bitonic_meta=True,
          debug_checks=True,
      )
      for arr in (dq, dkn, dkr):
        self.assertTrue(bool(jnp.all(jnp.isfinite(arr))))


if __name__ == "__main__":
  absltest.main()
