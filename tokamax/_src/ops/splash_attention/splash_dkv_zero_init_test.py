# Copyright 2026 The Tokamax Authors.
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
"""Tests for SplashAttention dKV schedules that omit empty KV rows."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import base
from tokamax._src.ops.splash_attention import splash_attention_kernel as splash
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib

_B = 128  # Block size and head dim.


def _num_active(info: mask_info_lib.MaskInfo) -> int:
  assert info.num_active_blocks is not None
  return int(info.num_active_blocks[0])


def _inputs(seed, qh, kvh, is_mqa, s_q, s_kv):
  keys = jax.random.split(jax.random.key(seed), 4)
  kv_sh = (s_kv, _B) if is_mqa else (kvh, s_kv, _B)
  shs = ((qh, s_q, _B), kv_sh, kv_sh, (qh, s_q, _B))
  return tuple(
      jax.random.normal(r, s, jnp.bfloat16) * jnp.bfloat16(c)
      for r, s, c in zip(keys, shs, (_B**-0.5, 0.5, 0.5, 0.5))
  )


def _vjp_with_dirty_pool(fn, do, *primals):
  """Runs `jax.vjp(fn, *primals)` next to dead non-zero buffers shaped like k."""

  @jax.jit
  def run(do, *primals):
    d = [jnp.sin(p.astype(jnp.float32) * 13 + 7.5) * 25 for p in primals[1:3]]
    d = jax.lax.optimization_barrier([*d, *(x.astype(jnp.bfloat16) for x in d)])
    o, vjp_fn = jax.vjp(fn, *primals)
    z = (
        jnp.sum(jnp.stack([x.reshape(-1)[0].astype(jnp.float32) for x in d]))
        * 0.0
    )
    return o, vjp_fn(do + z.astype(do.dtype))

  return run(do, *primals)


def _structured_case(kind):
  """Returns `(s_kv, mask, segment_ids, empty KV slices)` for `s_q=256`."""
  if kind == "local":
    m = mask_lib.LocalMask((256, 768), (128, 0), 256)
    return 768, m, None, (slice(0, 128), slice(512, 768))
  mask_np = np.zeros((256, 512), dtype=bool)
  mask_np[:, 128:] = True
  kv_ids = jnp.array([0] * 256 + [9] * 256, jnp.int32)
  seg = base.SegmentIds(jnp.zeros(256, jnp.int32), kv_ids)
  return 512, mask_lib.NumpyMask(mask_np), seg, (slice(0, 128), slice(256, 512))


class SplashDkvZeroInitTest(parameterized.TestCase):
  """Tests active-only dKV MaskInfo schedules and zero-initialized dK/dV."""

  def test_static_mask_omits_empty_kv_rows_in_dkv(self):
    mask_np = np.zeros((512, 1024), dtype=bool)
    mask_np[:, :384] = True
    mask = mask_lib.NumpyMask(mask_np)
    # Default `omit_empty_dkv_rows=False` visits every KV row.
    legacy, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True
    )
    self.assertEqual(_num_active(legacy), 17)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:17]), range(8))
    z, p = np.zeros((2, 4), np.int32), np.full((2, 4), -1, np.int32)
    # pylint: disable=protected-access
    rows0, *_, n0 = mask_info_lib._generate_shard_metadata(z, p, True, True)
    # pylint: enable=protected-access
    assert rows0 is not None
    self.assertEqual((n0, set(rows0.tolist())), (4, set(range(4))))
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    n = _num_active(dkv_info)
    self.assertEqual(n, 12)
    self.assertCountEqual(set(np.asarray(dkv_info.active_rows)[:n]), {0, 1, 2})
    self.assertTrue(np.all(np.asarray(dkv_info.block_mask)[:n] > 0))
    # 2 of 4 KV rows active: 1 empty row is padded for 3-row DMA spacing.
    mask_m2 = mask_lib.NumpyMask(
        np.pad(np.ones((512, 256), bool), ((0, 0), (0, 256)))
    )
    dkv_m2, _ = mask_info_lib.process_mask_dkv(
        mask_m2, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(_num_active(dkv_m2), 2 * 4 + 1)

  def test_dynamic_mask_omits_empty_kv_rows_in_dkv(self):
    dyn_dkv = mask_info_lib.process_dynamic_mask_dkv
    mask_np = np.zeros((256, 1024), dtype=bool)
    for kv_blk in (1, 3, 5):
      mask_np[:, kv_blk * _B : (kv_blk + 1) * _B] = True
    legacy = dyn_dkv(jnp.asarray(mask_np), (_B, _B))
    self.assertEqual(_num_active(legacy), 11)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:11]), range(8))
    z1 = jnp.zeros((256, _B), dtype=bool)
    self.assertEqual(_num_active(dyn_dkv(z1, (_B, _B))), 1)
    dkv_info = dyn_dkv(jnp.asarray(mask_np), (_B, _B), omit_empty_dkv_rows=True)
    n = _num_active(dkv_info)
    self.assertEqual(n, 6)
    rows = np.asarray(dkv_info.active_rows)[:n]
    cols = np.asarray(dkv_info.active_cols)[:n]
    np.testing.assert_array_equal(rows, [1, 1, 3, 3, 5, 5])
    np.testing.assert_array_equal(cols, [0, 1, 0, 1, 0, 1])
    m4 = jnp.zeros((256, 512), dtype=bool).at[:, :_B].set(True)
    dkv_1of4 = dyn_dkv(m4, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1of4), 4)
    self.assertCountEqual(set(np.asarray(dkv_1of4.active_rows)[:4]), {0, 1, 2})
    m2 = jnp.zeros((256, 256), dtype=bool).at[:, :_B].set(True)
    dkv_2blk = dyn_dkv(m2, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_2blk), 2)
    np.testing.assert_array_equal(np.asarray(dkv_2blk.active_rows)[:2], [0, 0])
    dkv_1blk = dyn_dkv(z1, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1blk), 0)

  def test_dkv_q_blocks_are_contiguous_with_empty_kv_rows(self):
    mask_np = np.zeros((256, 1024), dtype=bool)
    mask_np[:128, :256] = True
    mask_np[128:256, 256:384] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertTrue(mask_info_lib.dkv_q_blocks_are_contiguous(dkv_info, 2))
    self.assertTrue(mask_info_lib.dkv_has_unvisited_kv_rows(dkv_info, 8))

  def test_zero_unvisited_kv_rows_with_int8_active_rows(self):
    mask_np = np.zeros((_B, 258 * _B), dtype=bool)
    mask_np[:, :_B] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(np.asarray(dkv_info.active_rows).dtype, np.int8)
    dk = jnp.ones((2, 258 * _B, 4), jnp.float32)
    (out,) = mask_info_lib.zero_unvisited_dkv_rows(dkv_info, 258, _B, dk)
    np.testing.assert_array_equal(out[:, : 3 * _B], 1.0)
    np.testing.assert_array_equal(out[:, 3 * _B :], 0.0)

  def _make_attn(self, mask, is_mqa, is_dyn, cfg):
    p, s = ("dynamic_", "") if is_dyn else ("", "_single_device")
    return getattr(splash, f"make_{p}splash_{'mqa' if is_mqa else 'mha'}{s}")(
        mask, config=cfg
    )

  def _run_and_verify(
      self, fn, q, k, v, do, mask, slices, is_mqa, seg=None, sinks=None
  ):
    primals = (q, k, v) if sinks is None else (q, k, v, sinks)
    o, grads = _vjp_with_dirty_pool(fn, do, *primals)
    for x in (o, *grads):
      self.assertTrue(np.isfinite(np.asarray(x)).all())
    for sl in slices:
      np.testing.assert_array_equal(np.asarray(grads[1][..., sl, :]), 0.0)
      np.testing.assert_array_equal(np.asarray(grads[2][..., sl, :]), 0.0)
    if not np.any(np.asarray(mask)):
      np.testing.assert_array_equal(np.asarray(grads[0]), 0.0)
      return
    f32 = lambda x: None if x is None else x.astype(jnp.float32)
    args = (f32(q), f32(k), f32(v), mask, seg, f32(sinks))
    o_ref, st = base.attention_reference(
        *args, is_mqa=is_mqa, save_residuals=True
    )
    grads_ref = base.attention_reference_vjp(
        do.astype(jnp.float32), *args, o_ref, st["logsumexp"], is_mqa=is_mqa
    )
    np.testing.assert_allclose(o, o_ref, atol=2e-2, rtol=2e-2)
    for g, g_ref in zip(grads, grads_ref):
      assert g_ref is not None
      np.testing.assert_allclose(g, g_ref, atol=8e-2, rtol=8e-2)

  def test_full_kv_static_mask_skips_zeroing_unless_segmented(self):
    mask = mask_lib.CausalMask((512, 512))
    q, k, v, do = _inputs(3, 4, 2, False, 512, 512)
    orig_zeros = jnp.zeros

    def forbid_dk(shape, dtype=None, **kw):
      assert not (shape == k.shape and dtype == jnp.float32)
      return orig_zeros(shape, dtype=dtype, **kw)

    seg = base.SegmentIds(
        jnp.zeros(512, jnp.int32), jnp.array([0] * 384 + [1] * 128, jnp.int32)
    )
    for dq_steps in (1, 3):
      attn = self._make_attn(
          mask, False, False, self._config(dq_reduction_steps=dq_steps)
      )
      self.assertFalse(attn.kwargs["config"].dkv_has_unvisited_kv_rows)
      jax.clear_caches()
      try:
        with (
            mock.patch.object(splash.jnp, "zeros", forbid_dk),
            mock.patch.object(
                mask_info_lib,
                "zero_unvisited_dkv_rows",
                side_effect=AssertionError("unexpected"),
            ),
        ):
          jax.block_until_ready(jax.vjp(attn, q, k, v)[1](do))
      finally:
        jax.clear_caches()
      fn = lambda q_, k_, v_, a=attn: a(q_, k_, v_, seg)
      m_arr = jnp.asarray(mask[:, :])
      self._run_and_verify(
          fn, q, k, v, do, m_arr, (slice(384, None),), False, seg
      )

  @parameterized.named_parameters(
      ("mha_dq3_zero_where", 2, 2, False, 3),
      ("mqa_dq1_alias_zeros", 2, 1, True, 1),
  )
  def test_dynamic_mask_resets_dkv_has_unvisited_kv_rows(
      self, qh, kvh, is_mqa, dq_steps
  ):
    cfg = self._make_attn(
        mask_lib.FullMask((256, 256)),
        False,
        False,
        self._config(dq_reduction_steps=dq_steps),
    ).kwargs["config"]
    self.assertFalse(cfg.dkv_has_unvisited_kv_rows)
    mask_np = np.zeros((256, 512), dtype=bool)
    mask_np[:, :256] = True
    attn = self._make_attn(jnp.asarray(mask_np), is_mqa, True, cfg)
    self.assertTrue(attn.kwargs["config"].dkv_has_unvisited_kv_rows)
    q, k, v, do = _inputs(7, qh, kvh, is_mqa, 256, 512)
    self._run_and_verify(
        attn, q, k, v, do, jnp.asarray(mask_np), (slice(256, None),), is_mqa
    )

  def _config(self, **kwargs):
    if jax.default_backend() not in ("cpu", "tpu"):
      self.skipTest("Requires CPU interpret or TPU.")
    return splash.SplashConfig(
        block_q=_B,
        block_kv=_B,
        block_q_dkv=_B,
        block_kv_dkv=_B,
        interpret=jax.default_backend() != "tpu",
        **kwargs,
    )

  def _check_empty_kv_tail(self, qh, kvh, is_mqa, s_kv, is_dyn, dq_steps):
    cfg = self._config(dq_reduction_steps=dq_steps)
    q, k, v, do = _inputs(0, qh, kvh, is_mqa, 256, s_kv)
    active = 0 if s_kv == _B else (_B if s_kv >= 1024 else s_kv // 2)
    mask_np = np.zeros((256, s_kv), dtype=bool)
    if active:
      mask_np[:, :active] = np.tril(np.ones((256, active), bool), active - 256)
      mask_np[:, 0] = True
    mask_in = jnp.asarray(mask_np) if is_dyn else mask_lib.NumpyMask(mask_np)
    attn = self._make_attn(mask_in, is_mqa, is_dyn, cfg)
    if dq_steps is not None:
      assert attn.dkv_mask_info is not None
      n = _num_active(attn.dkv_mask_info)
      rows = np.asarray(attn.dkv_mask_info.active_rows)[:n]
      self.assertLess(np.unique(rows).size, s_kv // _B)
    self._run_and_verify(
        attn, q, k, v, do, jnp.asarray(mask_np), (slice(active, None),), is_mqa
    )

  @parameterized.named_parameters(
      ("mqa_1of8_dynamic_dq1", 2, 1, True, 1024, True, 1),
      ("gqa_static_dq3", 4, 2, False, 512, False, 3),
      ("gqa_static_dq1", 4, 2, False, 512, False, 1),
      ("gqa_static_dense_grid", 4, 2, False, 512, False, None),
      ("gqa_2step_static_dq1", 4, 2, False, 256, False, 1),
      ("mha_static_dq1", 2, 2, False, 512, False, 1),
      ("mqa_1step_dynamic_dq1", 2, 1, True, 128, True, 1),
      ("gqa_1step_dynamic_dq3", 4, 2, False, 128, True, 3),
  )
  def test_bwd_numerics_with_empty_kv_blocks(
      self, qh, kvh, is_mqa, s_kv, is_dyn, dq_steps
  ):
    self._check_empty_kv_tail(qh, kvh, is_mqa, s_kv, is_dyn, dq_steps)

  @parameterized.named_parameters(
      ("local_mqa_dq3_sinks", "local", 4, 1, 3, False, True, False),
      ("local_gqa_seq_sinks_max_logit", "local", 4, 2, 1, True, True, True),
      ("row0_seg_gqa_dq1", "row0_seg", 4, 2, 1, False, False, False),
      ("row0_seg_gqa_dq3", "row0_seg", 4, 2, 3, False, False, False),
  )
  def test_structured_masks_layouts_segments_sinks_and_max_logit(
      self, kind, qh, kvh, dq_steps, seq_minor, use_sinks, use_max_logit
  ):
    lay = (
        splash.QKVLayout.SEQ_MINOR
        if seq_minor
        else splash.QKVLayout.HEAD_DIM_MINOR
    )
    cfg = self._config(
        dq_reduction_steps=dq_steps, q_layout=lay, k_layout=lay, v_layout=lay
    )
    is_mqa = kvh == 1
    s_kv, mask, seg_ids, slices = _structured_case(kind)
    q, k, v, do = _inputs(17, qh, kvh, is_mqa, 256, s_kv)
    sinks = jax.random.normal(jax.random.key(5), (qh,), jnp.bfloat16)
    sinks = (sinks * jnp.bfloat16(0.5)) if use_sinks else None
    max_l = (
        jnp.linspace(3.5, 4.5, qh, dtype=jnp.float32) if use_max_logit else None
    )
    attn = self._make_attn(mask, is_mqa, False, cfg)
    fn = lambda q_, k_, v_, *s: attn(
        q_, k_, v_, seg_ids, *(s or (None,)), max_logit_value=max_l
    )
    m_arr = jnp.asarray(mask[:, :])
    self._run_and_verify(fn, q, k, v, do, m_arr, slices, is_mqa, seg_ids, sinks)

  def _assert_each_fails(self, target, name, fake, cases):
    jax.clear_caches()
    try:
      with mock.patch.object(target, name, side_effect=fake):
        for case in cases:
          with self.subTest(case=case), self.assertRaises(AssertionError):
            self._check_empty_kv_tail(*case)
    finally:
      jax.clear_caches()

  def test_negative_control_without_jnp_zeros_fails(self):
    orig_zeros, shapes = jnp.zeros, {(512, _B), (2, 512, _B)}
    unzeroed = (
        lambda shape, dtype=None, **kw: jnp.full(shape, 7.25, dtype=dtype)
        if (dtype == jnp.float32 and shape in shapes)
        else orig_zeros(shape, dtype=dtype, **kw)
    )
    self._assert_each_fails(
        splash.jnp,
        "zeros",
        unzeroed,
        ((2, 1, True, 512, True, 1), (4, 2, False, 512, False, 1)),
    )

  def test_negative_control_without_jnp_where_fails(self):
    orig_where, shapes = jnp.where, {(512, _B), (2, 512, _B), (2, 256, _B)}

    def unmasked(cond, *args, **kw):
      x = args[0] if args else kw.get("x")
      y = args[1] if len(args) > 1 else kw.get("y")
      if (
          x is not None
          and isinstance(y, int)
          and y == 0
          and getattr(x, "shape", None) in shapes
      ):
        return orig_where(cond, x, jnp.full_like(x, 2.875))
      return orig_where(cond, *args, **kw)

    self._assert_each_fails(
        mask_info_lib.jnp,
        "where",
        unmasked,
        (
            (2, 2, False, 512, True, 3),
            (4, 2, False, 512, True, 3),
            (4, 2, False, 256, True, 1),
        ),
    )


if __name__ == "__main__":
  absltest.main()
