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
"""Tests for Pallas Mosaic TPU training SparseMLA forward and SC kernels."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import checkify
from jax.experimental.pallas import tpu as pltpu
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src import config as config_lib
from tokamax._src.ops.sparse_mla import api
from tokamax._src.ops.sparse_mla import training_meta
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu as tpu_op
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as kernel_lib
from tokamax._src.ops.sparse_mla import training_reference
from tokamax.ops import tpu as tokamax_tpu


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
  """Generates `[T, K]` int32 indices with distinct valid keys per query."""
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
  k_nope = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=dtype)
  if d_rope > 0:
    q_rope = jnp.asarray(
        rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=dtype
    )
    k_rope = jnp.asarray(
        rng.standard_normal((b, s, d_rope)) * 0.25, dtype=dtype
    )
    q = jnp.concatenate([q_nope, q_rope], axis=-1)
  else:
    q_rope = None
    k_rope = None
    q = q_nope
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
  return q, q_nope, q_rope, k_nope, k_rope, topk, sinks


class PackedLatentAndTailHelpersTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("d256_r64_s16", 256, 64, 16, 160, 256),
      ("d256_r256_s16_unpadded", 256, 256, 16, 256, 256),
      ("d512_r64_s1024", 512, 64, 1024, 288, 384),
      ("d512_r64_s523_unaligned", 512, 64, 523, 288, 384),
      ("d256_r0_s16", 256, 0, 16, 128, 128),
      ("d512_r0_s1024", 512, 0, 1024, 256, 256),
      ("d512_r0_s523_unaligned", 512, 0, 523, 256, 256),
  )
  def test_pack_and_unpack_roundtrip(
      self,
      d_nope: int,
      d_rope: int,
      s: int,
      expected_w_used: int,
      expected_w_pad: int,
  ):
    w_used, w_pad = kernel_lib.packed_row_width(d_nope, d_rope)
    self.assertEqual((w_used, w_pad), (expected_w_used, expected_w_pad))

    rng = np.random.default_rng(11 + d_nope + d_rope + s)
    k_nope = jnp.asarray(
        rng.standard_normal((s, d_nope)), dtype=jnp.bfloat16
    )
    k_rope = (
        jnp.asarray(rng.standard_normal((s, d_rope)), dtype=jnp.bfloat16)
        if d_rope > 0
        else None
    )
    pack_jit = jax.jit(kernel_lib.pack_latent_padded)
    if not _interpret():
      hlo = pack_jit.lower(k_nope, k_rope).as_text("stablehlo")
      if s % 8 == 0:
        self.assertIn("sparse_mla_pack_latent_u32", hlo)
      else:
        self.assertNotIn("sparse_mla_pack_latent_u32", hlo)
    packed = pack_jit(k_nope, k_rope)
    packed_xla = kernel_lib._pack_latent_padded_xla(k_nope, k_rope)
    self.assertEqual(packed.shape, (s, w_pad))
    self.assertEqual(packed.dtype, jnp.uint32)
    np.testing.assert_array_equal(np.asarray(packed), np.asarray(packed_xla))
    if w_pad > w_used:
      np.testing.assert_array_equal(
          np.asarray(packed[:, w_used:]),
          np.zeros((s, w_pad - w_used), dtype=np.uint32),
      )

    unpacked = kernel_lib.unpack_latent_tile(packed, d_nope, d_rope)
    expected = (
        k_nope if k_rope is None else jnp.concatenate([k_nope, k_rope], axis=1)
    )
    np.testing.assert_array_equal(
        np.asarray(unpacked.astype(jnp.float32)),
        np.asarray(expected.astype(jnp.float32)),
    )

  def test_pack_latent_padded_validates_shapes(self):
    k_nope = jnp.zeros((16, 256), dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "2D k_nope"):
      kernel_lib.pack_latent_padded(jnp.zeros((1, 16, 256), dtype=jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, "k_rope shape"):
      kernel_lib.pack_latent_padded(
          k_nope, jnp.zeros((32, 64), dtype=jnp.bfloat16)
      )
    with self.assertRaisesRegex(ValueError, "k_rope shape"):
      kernel_lib.pack_latent_padded(
          k_nope, jnp.zeros((16, 0), dtype=jnp.bfloat16)
      )
    with self.assertRaisesRegex(ValueError, "k_rope shape"):
      kernel_lib.pack_latent_padded(
          k_nope, jnp.zeros((1, 16, 64), dtype=jnp.bfloat16)
      )
    empty = kernel_lib.pack_latent_padded(
        jnp.zeros((0, 256), dtype=jnp.bfloat16),
        jnp.zeros((0, 64), dtype=jnp.bfloat16),
    )
    self.assertEqual(empty.shape, (0, 256))
    with self.assertRaisesRegex(ValueError, "q_rope requires k_rope"):
      kernel_lib.sparse_mla_fwd_single(
          jnp.zeros((8, 8, 256), dtype=jnp.bfloat16),
          k_nope,
          None,
          jnp.zeros((8, 16), dtype=jnp.int32),
          q_rope=jnp.zeros((8, 8, 64), dtype=jnp.bfloat16),
          qb=4,
          seg=128,
          interpret=_interpret(),
      )

  @parameterized.named_parameters(
      ("aligned_interior", 128, 32, 16, 80, 8),
      ("tail_clamped", 128, 32, 112, 128, 8),
      ("single_partial_tail", 64, 32, 48, 60, 8),
      ("exact_buffer_size", 32, 32, 8, 32, 8),
      ("align16_tail_clamped", 128, 32, 112, 128, 16),
  )
  def test_desc_rows_clamps_tail_dma(
      self, n_rows: int, rpd: int, lo: int, hi: int, align: int
  ):
    loa = (lo // align) * align
    n_desc = -(-(hi - loa) // rpd)
    covered = []
    for k in range(n_desc):
      r0, logical_start = kernel_lib.desc_rows(
          jnp.int32(loa), k, rpd, n_rows, align=align
      )
      r0_i = int(r0)
      ls_i = int(logical_start)
      self.assertEqual(r0_i % align, 0)
      self.assertGreaterEqual(r0_i, 0)
      self.assertLessEqual(r0_i + rpd, n_rows)
      self.assertGreaterEqual(ls_i, r0_i)
      self.assertLessEqual(ls_i, r0_i + rpd)
      end_i = min(ls_i + rpd, hi)
      self.assertLessEqual(end_i, r0_i + rpd)
      for row in range(max(ls_i, lo), end_i):
        covered.append(row)
    self.assertEqual(covered, list(range(lo, hi)))

  def test_require_scatter_rows_validation(self):
    dl = jnp.zeros((64, 16), dtype=jnp.float32)
    keys = jnp.zeros((64,), dtype=jnp.int32)
    kernel_lib.require_scatter_rows("ok", [dl], [keys], rpd=32)
    kernel_lib.require_scatter_rows("ok16", [dl], [keys], rpd=32, align=16)

    with self.assertRaisesRegex(ValueError, "multiple of 8"):
      kernel_lib.require_scatter_rows("bad_rpd", [dl], [keys], rpd=12)
    with self.assertRaisesRegex(ValueError, "multiple of 16"):
      kernel_lib.require_scatter_rows(
          "bad_rpd16", [dl], [keys], rpd=24, align=16
      )
    with self.assertRaisesRegex(ValueError, "length mismatch"):
      kernel_lib.require_scatter_rows("bad_len", [dl, dl], [keys], rpd=32)
    with self.assertRaisesRegex(ValueError, "buffer rows"):
      kernel_lib.require_scatter_rows(
          "short", [jnp.zeros((16, 16))], [jnp.zeros((16,), jnp.int32)], rpd=32
      )
    with self.assertRaisesRegex(ValueError, "keys shape"):
      kernel_lib.require_scatter_rows(
          "bad_keys", [dl], [jnp.zeros((32,), jnp.int32)], rpd=32
      )


class ChunkMetaFwdTest(absltest.TestCase):

  def test_single_and_multi_chunk_matches_union_core(self):
    rng = np.random.default_rng(7)
    t, s, k, qb, seg = 16, 256, 32, 4, 128
    topk = _make_distinct_topk(rng, t, s, k, invalid_frac=0.1)
    ukey_ref, umem_ref, _ = training_meta.union_core(topk, s, qb, seg)

    for num_chunks in (1, 2):
      metas, overflow, max_needed = kernel_lib.build_chunk_metas_fwd(
          topk,
          s,
          qb=qb,
          seg=seg,
          num_chunks=num_chunks,
          use_bitonic=False,
          interpret=_interpret(),
      )
      self.assertLen(metas, num_chunks)
      self.assertFalse(bool(jnp.any(overflow)))
      self.assertGreaterEqual(int(max_needed), 1)
      nb_c = (t // qb) // num_chunks
      for ci, meta in enumerate(metas):
        b0 = ci * nb_c
        np.testing.assert_array_equal(
            np.asarray(meta.ukey), np.asarray(ukey_ref[b0 : b0 + nb_c])
        )
        n_seg = int(meta.num_seg)
        grp = np.asarray(meta.seg_group)[:n_seg]
        starts = np.asarray(meta.seg_start)[:n_seg] // seg
        expected_mem = np.asarray(umem_ref[b0 : b0 + nb_c])[grp, starts]
        np.testing.assert_array_equal(
            np.asarray(meta.x_mem)[:n_seg], expected_mem
        )
        self.assertTrue(bool(jnp.all((meta.x_rows >= 0) & (meta.x_rows < s))))

  def test_overflow_preserves_first_segment_per_block(self):
    # Each block of qb=4 queries selects 4 * 48 = 192 distinct keys (> seg=128),
    # needing 2 segments per block (4 segments per chunk), while cap=2.
    t, s, k, qb, seg = 16, 1024, 48, 4, 128
    topk = jnp.arange(t * k, dtype=jnp.int32).reshape(t, k) % s
    with self.assertRaisesRegex(ValueError, "blocks per chunk"):
      kernel_lib.build_chunk_metas_fwd(
          topk, s, qb=qb, seg=seg, num_chunks=2, cap=1, interpret=_interpret()
      )
    metas, overflow, max_needed = kernel_lib.build_chunk_metas_fwd(
        topk,
        s,
        qb=qb,
        seg=seg,
        num_chunks=2,
        cap=2,
        use_bitonic=False,
        interpret=_interpret(),
    )
    self.assertTrue(bool(jnp.all(overflow)))
    self.assertEqual(int(max_needed), 4)
    for meta in metas:
      self.assertEqual(int(meta.num_seg), 2)
      np.testing.assert_array_equal(
          np.asarray(meta.seg_group), np.array([0, 1], dtype=np.int32)
      )
      np.testing.assert_array_equal(
          np.asarray(meta.seg_start), np.array([0, 0], dtype=np.int32)
      )


class FwdStagedKernelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("d256_r64_no_sinks", 256, 64, False),
      ("d256_r64_sinks", 256, 64, True),
      ("d512_r64_no_sinks", 512, 64, False),
      ("d512_r64_sinks", 512, 64, True),
      ("d256_r0_no_sinks", 256, 0, False),
      ("d512_r0_sinks", 512, 0, True),
  )
  def test_matches_reference_dims_and_sinks(
      self, d_nope: int, d_rope: int, with_sinks: bool
  ):
    q, _, _, k_nope, k_rope, topk, sinks = _make_inputs(
        seed=101 + d_nope + d_rope + int(with_sinks),
        b=1,
        t=8,
        s=64,
        h=8,
        k=16,
        d_nope=d_nope,
        d_rope=d_rope,
        with_sinks=with_sinks,
    )
    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q, k_nope, topk, k_rope=k_rope, attention_sinks=sinks
        )
    )
    out, (lse, mx) = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        None if k_rope is None else k_rope[0],
        topk[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        row_split=2,
        interpret=_interpret(),
    )
    self.assertEqual(out.dtype, q.dtype)
    self.assertEqual(lse.dtype, jnp.float32)
    self.assertEqual(mx.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(out_ref[0].astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse), np.asarray(lse_ref[0]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx), np.asarray(mx_ref[0]), rtol=2e-2, atol=2e-2
    )

  def test_unsorted_default_and_sorted_bitonic_at_qb_k_1024(self):
    # Exercises qb * k == 1024 (power of 2 >= 1024) where bitonic union is
    # eligible: unsorted rows must stay accurate under the default
    # use_bitonic_meta=False, and pre-sorted ascending rows (invalid tail)
    # must match bitwise between use_bitonic_meta=True and False.
    t, s, h, k, qb, seg = 16, 256, 8, 64, 16, 256
    q, _, _, k_nope, k_rope, topk_unsorted, sinks = _make_inputs(
        seed=150,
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
    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q, k_nope, topk_unsorted, k_rope=k_rope, attention_sinks=sinks
        )
    )
    out_def, (lse_def, mx_def) = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk_unsorted[0],
        attention_sinks=sinks,
        qb=qb,
        seg=seg,
        row_split=2,
        interpret=_interpret(),
    )
    np.testing.assert_allclose(
        np.asarray(out_def.astype(jnp.float32)),
        np.asarray(out_ref[0].astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse_def), np.asarray(lse_ref[0]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx_def), np.asarray(mx_ref[0]), rtol=2e-2, atol=2e-2
    )

    # Sort each row ascending with invalid (-1) entries pushed to the tail.
    raw = np.asarray(topk_unsorted[0])
    sorted_rows = np.full_like(raw, -1)
    for qi in range(t):
      valid_keys = np.sort(raw[qi][raw[qi] >= 0])
      sorted_rows[qi, : len(valid_keys)] = valid_keys
    topk_sorted = jnp.asarray(sorted_rows, dtype=jnp.int32)

    metas_bt, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk_sorted,
        s,
        qb=qb,
        seg=seg,
        use_bitonic=True,
        interpret=_interpret(),
    )
    metas_xla, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk_sorted,
        s,
        qb=qb,
        seg=seg,
        use_bitonic=False,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(metas_bt[0].ukey), np.asarray(metas_xla[0].ukey)
    )
    np.testing.assert_array_equal(
        np.asarray(metas_bt[0].x_rows), np.asarray(metas_xla[0].x_rows)
    )
    np.testing.assert_array_equal(
        np.asarray(metas_bt[0].x_mem), np.asarray(metas_xla[0].x_mem)
    )

    out_bt, (lse_bt, mx_bt) = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk_sorted,
        attention_sinks=sinks,
        qb=qb,
        seg=seg,
        row_split=2,
        use_bitonic_meta=True,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(out_bt.astype(jnp.float32)),
        np.asarray(out_def.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(lse_bt), np.asarray(lse_def))
    np.testing.assert_array_equal(np.asarray(mx_bt), np.asarray(mx_def))

  def test_split_q_and_row_split_bitwise_identical(self):
    q, q_nope, q_rope, k_nope, k_rope, topk, sinks = _make_inputs(
        seed=202, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64,
        with_sinks=True,
    )
    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 64, qb=4, seg=128, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )

    out_u2, stats_u2 = kernel_lib.fwd_staged(
        q[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        row_split=2,
        interpret=_interpret(),
    )
    out_s2, stats_s2 = kernel_lib.fwd_staged(
        q_nope[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        q_rope=q_rope[0],
        attention_sinks=sinks,
        row_split=2,
        interpret=_interpret(),
    )
    out_u1, stats_u1 = kernel_lib.fwd_staged(
        q[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        row_split=1,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(out_u2.astype(jnp.float32)),
        np.asarray(out_s2.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(stats_u2), np.asarray(stats_s2))
    if not _interpret():
      # On Mosaic TPU MXU, row_split=1 and row_split=2 are bitwise identical.
      np.testing.assert_array_equal(
          np.asarray(out_u2.astype(jnp.float32)),
          np.asarray(out_u1.astype(jnp.float32)),
      )
      np.testing.assert_array_equal(np.asarray(stats_u2), np.asarray(stats_u1))
    else:
      # In CPU/GPU interpret mode, XLA matmul blocking on M vs M/2 can differ
      # by 1 float32 ULP.
      np.testing.assert_allclose(
          np.asarray(out_u2.astype(jnp.float32)),
          np.asarray(out_u1.astype(jnp.float32)),
          rtol=1e-6,
          atol=1e-6,
      )
      np.testing.assert_allclose(
          np.asarray(stats_u2), np.asarray(stats_u1), rtol=1e-6, atol=1e-6
      )

  @parameterized.named_parameters(
      ("no_sinks", None),
      ("neg_inf_sinks", "neg_inf"),
      ("finite_sinks", "finite"),
  )
  def test_all_masked_and_partial_masked_rows_nan_free(self, sink_mode):
    q, _, _, k_nope, k_rope, topk, finite_sinks = _make_inputs(
        seed=303,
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

    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 64, qb=4, seg=128, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )
    out, stats = kernel_lib.fwd_staged(
        q[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        row_split=2,
        with_lse_ns=True,
        interpret=_interpret(),
    )
    lse, mx, lse_ns = stats[..., 0], stats[..., 1], stats[..., 2]
    self.assertFalse(bool(jnp.any(jnp.isnan(out))))
    self.assertFalse(bool(jnp.any(jnp.isnan(lse))))
    self.assertFalse(bool(jnp.any(jnp.isnan(mx))))
    self.assertFalse(bool(jnp.any(jnp.isnan(lse_ns))))

    # Rows 0..1 selected no keys: output is 0, max_logit and lse_ns are -inf.
    np.testing.assert_array_equal(
        np.asarray(out[:2].astype(jnp.float32)),
        np.zeros((2, 8, 256), dtype=np.float32),
    )
    self.assertTrue(bool(jnp.all(mx[:2] == float("-inf"))))
    self.assertTrue(bool(jnp.all(lse_ns[:2] == float("-inf"))))
    if sink_mode == "finite":
      assert sinks is not None
      np.testing.assert_allclose(
          np.asarray(lse[:2]),
          np.broadcast_to(np.asarray(sinks)[None, :], (2, 8)),
          rtol=1e-5,
          atol=1e-5,
      )
    else:
      np.testing.assert_array_equal(
          np.asarray(lse[:2]),
          np.full((2, 8), kernel_lib.M_FLOOR, dtype=np.float32),
      )

    # Compare all rows against the XLA reference.
    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q, k_nope, topk, k_rope=k_rope, attention_sinks=sinks
        )
    )
    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(out_ref[0].astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse[2:]), np.asarray(lse_ref[0, 2:]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx[2:]), np.asarray(mx_ref[0, 2:]), rtol=2e-2, atol=2e-2
    )

  def test_dominant_sink_prevents_lse_ns_underflow(self):
    q, _, _, k_nope, k_rope, topk, _ = _make_inputs(
        seed=404, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64
    )
    # Exceed logits by > 104 so exp(z - m) underflows float32 subnormals.
    dominant_sinks = jnp.full((8,), 120.0, dtype=jnp.float32)
    _, (lse_ns_ref, _) = training_reference.sparse_mla_training_reference(
        q, k_nope, topk, k_rope=k_rope, attention_sinks=None
    )

    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 64, qb=4, seg=128, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )

    _, stats_own = kernel_lib.fwd_staged(
        q[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=dominant_sinks,
        with_lse_ns=True,
        interpret=_interpret(),
    )
    np.testing.assert_allclose(
        np.asarray(stats_own[..., 2]),
        np.asarray(lse_ns_ref[0]),
        rtol=2e-2,
        atol=2e-2,
    )

  def test_sm_scale_multi_chunk_and_pass_staged(self):
    q, _, _, k_nope, k_rope, topk, sinks = _make_inputs(
        seed=505,
        b=1,
        t=16,
        s=64,
        h=8,
        k=16,
        d_nope=256,
        d_rope=64,
        with_sinks=True,
    )
    sm_scale = 0.125
    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q,
            k_nope,
            topk,
            k_rope=k_rope,
            attention_sinks=sinks,
            sm_scale=sm_scale,
        )
    )
    out_mc, (lse_mc, mx_mc) = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        attention_sinks=sinks,
        sm_scale=sm_scale,
        qb=4,
        seg=128,
        num_chunks=2,
        row_split=2,
        use_bitonic_meta=False,
        interpret=_interpret(),
    )
    np.testing.assert_allclose(
        np.asarray(out_mc.astype(jnp.float32)),
        np.asarray(out_ref[0].astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse_mc), np.asarray(lse_ref[0]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx_mc), np.asarray(mx_ref[0]), rtol=2e-2, atol=2e-2
    )

    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 64, qb=4, seg=128, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )
    q_blk = q[0].reshape(4, 32, 320)
    out_a, stats_a, staged_out = kernel_lib.fwd_staged(
        q_blk,
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        blocked=True,
        pass_staged=True,
        interpret=_interpret(),
    )
    out_b, stats_b = kernel_lib.fwd_staged(
        q_blk,
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        attention_sinks=sinks,
        sm_scale=sm_scale,
        blocked=True,
        pass_staged=False,
        interpret=_interpret(),
    )
    self.assertEqual(stats_a.shape[-1], 2)
    np.testing.assert_array_equal(
        np.asarray(staged_out), np.asarray(staged)
    )
    np.testing.assert_array_equal(
        np.asarray(out_a.astype(jnp.float32)),
        np.asarray(out_b.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(stats_a), np.asarray(stats_b))

  def test_f32_split_q_and_qb32(self):
    # Exercises float32 inputs + split q_rope (d_rope=64) and qb=32 (sign bit
    # 31 in mask_bias).
    q, q_nope, q_rope, k_nope, k_rope, topk, sinks = _make_inputs(
        seed=555,
        b=1,
        t=32,
        s=128,
        h=4,
        k=16,
        d_nope=256,
        d_rope=64,
        dtype=jnp.float32,
        with_sinks=True,
    )
    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q, k_nope, topk, k_rope=k_rope, attention_sinks=sinks
        )
    )
    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 128, qb=32, seg=128, use_bitonic=False, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )
    out, stats = kernel_lib.fwd_staged(
        q_nope[0],
        staged,
        meta,
        d_nope=256,
        d_rope=64,
        q_rope=q_rope[0],
        attention_sinks=sinks,
        row_split=2,
        interpret=_interpret(),
    )
    self.assertEqual(out.dtype, jnp.float32)
    self.assertEqual(stats.shape, (32, 4, 2))
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(out_ref[0]), rtol=3e-2, atol=3e-2
    )
    np.testing.assert_allclose(
        np.asarray(stats[..., 0]), np.asarray(lse_ref[0]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(stats[..., 1]), np.asarray(mx_ref[0]), rtol=2e-2, atol=2e-2
    )

  def test_kernel_guardrails_blk_off_meta_and_cap(self):
    q, _, _, k_nope, k_rope, topk, _ = _make_inputs(
        seed=556, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64
    )
    with self.assertRaisesRegex(ValueError, "blocks per chunk"):
      kernel_lib.build_chunk_metas_fwd(topk[0], 64, qb=4, seg=128, cap=0)
    metas, _, _ = kernel_lib.build_chunk_metas_fwd(
        topk[0], 64, qb=4, seg=128, interpret=_interpret()
    )
    meta = metas[0]
    packed = kernel_lib.pack_latent_padded(k_nope[0], k_rope[0])
    staged = kernel_lib.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * 128
    )
    with self.assertRaisesRegex(ValueError, "blk_off"):
      kernel_lib.fwd_staged(
          q[0],
          staged,
          meta,
          d_nope=256,
          d_rope=64,
          blk_off=1,
          interpret=_interpret(),
      )
    if not kernel_lib.has_sparse_core():
      with self.assertRaises(NotImplementedError):
        kernel_lib.stage_latent_rows(
            packed,
            meta.x_rows,
            meta.num_seg * 128,
            use_sparse_core=True,
        )

    # checkify catches segment capacity overflow when cap is too small.
    q_ovf, _, _, kn_ovf, kr_ovf, _, _ = _make_inputs(
        seed=557, b=1, t=16, s=1024, h=8, k=48, d_nope=256, d_rope=64
    )
    topk_ovf = jnp.arange(16 * 48, dtype=jnp.int32).reshape(16, 48) % 1024

    def _run_capped(cap_val: int):
      return kernel_lib.sparse_mla_fwd_single(
          q_ovf[0],
          kn_ovf[0],
          kr_ovf[0],
          topk_ovf,
          qb=4,
          seg=128,
          num_chunks=2,
          cap=cap_val,
          interpret=_interpret(),
      )

    err_ovf, _ = jax.jit(checkify.checkify(lambda: _run_capped(2)))()
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, "segment capacity overflow"
    ):
      err_ovf.throw()
    err_ok, _ = jax.jit(checkify.checkify(lambda: _run_capped(8)))()
    err_ok.throw()

    # Non-checkify overflow inspection via TrainingMeta + check_overflow=False
    # and bitwise parity when reusing precomputed TrainingMeta.
    meta_ovf = kernel_lib.build_training_meta(
        topk_ovf,
        1024,
        qb=4,
        seg=128,
        num_chunks=2,
        cap=2,
        interpret=_interpret(),
    )
    self.assertTrue(bool(jnp.all(meta_ovf.overflow)))
    self.assertEqual(int(meta_ovf.max_needed), 4)
    err_no_chk, (out_ovf, _) = jax.jit(
        checkify.checkify(
            lambda: kernel_lib.sparse_mla_fwd_single(
                q_ovf[0],
                kn_ovf[0],
                kr_ovf[0],
                topk_ovf,
                qb=4,
                seg=128,
                num_chunks=2,
                meta=meta_ovf,
                check_overflow=False,
                interpret=_interpret(),
            )
        )
    )()
    err_no_chk.throw()
    self.assertEqual(out_ovf.shape, (16, 8, 256))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_ovf))))
    err_meta_chk, _ = jax.jit(
        checkify.checkify(
            lambda: kernel_lib.sparse_mla_fwd_single(
                q_ovf[0],
                kn_ovf[0],
                kr_ovf[0],
                topk_ovf,
                qb=4,
                seg=128,
                num_chunks=2,
                meta=meta_ovf,
                check_overflow=True,
                interpret=_interpret(),
            )
        )
    )()
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, "segment capacity overflow"
    ):
      err_meta_chk.throw()

    meta_ok = kernel_lib.build_training_meta(
        topk[0], 64, qb=4, seg=128, num_chunks=1, interpret=_interpret()
    )
    self.assertFalse(bool(jnp.any(meta_ok.overflow)))
    out_reuse, stats_reuse = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        qb=4,
        seg=128,
        meta=meta_ok,
        interpret=_interpret(),
    )
    out_fresh, stats_fresh = kernel_lib.sparse_mla_fwd_single(
        q[0],
        k_nope[0],
        k_rope[0],
        topk[0],
        qb=4,
        seg=128,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(out_reuse.astype(jnp.float32)),
        np.asarray(out_fresh.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(stats_reuse[0]), np.asarray(stats_fresh[0])
    )
    with self.assertRaisesRegex(ValueError, "Precomputed meta"):
      kernel_lib.sparse_mla_fwd_single(
          q[0],
          k_nope[0],
          k_rope[0],
          topk[0],
          qb=4,
          seg=256,
          meta=meta_ok,
          interpret=_interpret(),
      )
    with self.assertRaisesRegex(ValueError, "Precomputed meta"):
      kernel_lib.validate_training_meta(
          meta_ok, t=8, num_keys=64, qb=4, seg=128, num_chunks=1, cap=8
      )
    uneven_meta = kernel_lib.TrainingMeta(
        metas=(
            dataclasses.replace(
                meta_ovf.metas[0], ukey=meta_ovf.metas[0].ukey[:1]
            ),
            dataclasses.replace(
                meta_ovf.metas[1],
                ukey=jnp.concatenate(
                    [meta_ovf.metas[1].ukey, meta_ovf.metas[1].ukey[:1]], axis=0
                ),
            ),
        ),
        overflow=meta_ovf.overflow,
        max_needed=meta_ovf.max_needed,
        cap=meta_ovf.cap,
    )
    with self.assertRaisesRegex(ValueError, "Precomputed meta"):
      kernel_lib.validate_training_meta(
          uneven_meta, t=16, num_keys=1024, qb=4, seg=128, num_chunks=2, cap=2
      )
    with self.assertRaisesRegex(ValueError, "divisible"):
      kernel_lib.validate_training_meta(
          meta_ok, t=10, num_keys=64, qb=4, seg=128, num_chunks=1, cap=None
      )
    with self.assertRaisesRegex(ValueError, "divisible"):
      kernel_lib.validate_training_meta(
          meta_ok, t=8, num_keys=64, qb=0, seg=128, num_chunks=1, cap=None
      )
    mismatch_cap_meta = dataclasses.replace(
        meta_ovf,
        metas=(
            meta_ovf.metas[0],
            dataclasses.replace(meta_ovf.metas[1], num_seg_cap=4),
        ),
    )
    with self.assertRaisesRegex(ValueError, "Precomputed meta"):
      kernel_lib.validate_training_meta(
          mismatch_cap_meta,
          t=16,
          num_keys=1024,
          qb=4,
          seg=128,
          num_chunks=2,
          cap=2,
      )


class PallasMosaicTpuOpTest(parameterized.TestCase):

  def test_config_validation_exports_and_heuristics(self):
    self.assertIs(
        tokamax_tpu.SparseMlaTraining, tpu_op.PallasMosaicTpuSparseMlaTraining
    )
    self.assertIs(tokamax_tpu.SparseMlaTrainingConfig, tpu_op.Config)
    self.assertTrue(tpu_op.Config().use_gather_slots)
    self.assertGreater(kernel_lib.default_vmem_limit_bytes(), 0)

    with self.assertRaisesRegex(ValueError, "must divide qb"):
      tpu_op.Config(qb=4, row_split=3)
    with self.assertRaises(ValueError):
      tpu_op.Config(seg=100)
    with self.assertRaises(ValueError):
      tpu_op.Config(gather_streams=5)

    op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    self.assertFalse(op.supports_symbolic_shapes)
    for t, h, expected_qb, expected_split in (
        (16, 8, 16, 2),
        (16, 128, 4, 2),
        (8, 1, 8, 1),
    ):
      ba = op.bind(
          jax.ShapeDtypeStruct((1, t, h, 320), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 64, 256), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, t, 16), jnp.int32),
          k_rope=jax.ShapeDtypeStruct((1, 64, 64), jnp.bfloat16),
      )
      cfg = op._get_heuristics_config(ba)
      self.assertEqual(cfg.qb, expected_qb)
      self.assertEqual(cfg.row_split, expected_split)
      self.assertGreaterEqual(cfg.num_chunks, 1)
      self.assertIsNone(cfg.vmem_limit_bytes)

    # Large shape (T=32768, H=128, K=1024, d_nope=512, d_rope=64) must chunk
    # enough to keep the staged HBM buffer within DEFAULT_MAX_PARTIAL_BYTES.
    ba_large = op.bind(
        jax.ShapeDtypeStruct((1, 32768, 128, 576), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 32768, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 32768, 1024), jnp.int32),
        k_rope=jax.ShapeDtypeStruct((1, 32768, 64), jnp.bfloat16),
    )
    cfg_large = op._get_heuristics_config(ba_large)
    nb_c = (32768 // cfg_large.qb) // cfg_large.num_chunks
    worst_cap = (
        nb_c
        * kernel_lib.align_up(cfg_large.qb * 1024, cfg_large.seg)
        // cfg_large.seg
    )
    eff_cap = max(8, kernel_lib.align_up(worst_cap, 8))
    _, w_pad = kernel_lib.packed_row_width(512, 64)
    self.assertLessEqual(
        eff_cap * cfg_large.seg * w_pad * 4,
        kernel_lib.DEFAULT_MAX_PARTIAL_BYTES,
    )

    # Heuristics and autotuning support k_rope=None (d_rope=0).
    ba_nope = op.bind(
        jax.ShapeDtypeStruct((1, 16, 8, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 64, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 16, 16), jnp.int32),
        k_rope=None,
    )
    cfg_nope = op._get_heuristics_config(ba_nope)
    self.assertEqual(cfg_nope.qb, 16)
    self.assertIn(cfg_nope, op._get_autotuning_configs(ba_nope))

    # Small top-k (K <= 512) caps qb * h at 512; K > 512 and 512 < H <= 1024
    # fallback keep 1024.
    for t, h, k, d_nope, d_rope, expected_qb, expected_seg in (
        (32768, 64, 512, 512, 0, 8, 512),
        (32768, 64, 513, 512, 0, 16, 512),
        (32768, 32, 512, 512, 0, 16, 512),
        (32768, 16, 512, 512, 0, 32, 512),
        (32768, 8, 512, 512, 0, 32, 512),
        (32, 1024, 512, 512, 0, 1, 512),
        (4096, 128, 2048, 512, 64, 8, 512),
    ):
      with self.subTest(t=t, h=h, k=k):
        k_rope_arg = (
            jax.ShapeDtypeStruct((1, 32768, d_rope), jnp.bfloat16)
            if d_rope
            else None
        )
        ba_cfg = op.bind(
            jax.ShapeDtypeStruct((1, t, h, d_nope + d_rope), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 32768, d_nope), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, t, k), jnp.int32),
            k_rope=k_rope_arg,
        )
        cfg_shape = op._get_heuristics_config(ba_cfg)
        self.assertEqual(cfg_shape.qb, expected_qb)
        self.assertEqual(cfg_shape.seg, expected_seg)
        self.assertIn(cfg_shape, op._get_autotuning_configs(ba_cfg))

  def test_unsupported_shapes_cap_fallback_and_cross_compile(self):
    op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    q, _, _, k_nope, k_rope, topk, _ = _make_inputs(
        seed=606, b=1, t=8, s=64, h=8, k=16, d_nope=256, d_rope=64
    )
    # Direct _fwd rejects non-256-aligned d_nope regardless of backend.
    q_small = jnp.zeros((1, 8, 8, 64), jnp.bfloat16)
    kn_small = jnp.zeros((1, 64, 32), jnp.bfloat16)
    kr_small = jnp.zeros((1, 64, 32), jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      op._fwd(
          q_small,
          kn_small,
          topk,
          k_rope=kr_small,
          config=tpu_op.Config(qb=4, seg=128, row_split=2),
      )
    with self.assertRaises(NotImplementedError):
      op._fwd(
          q.astype(jnp.float16),
          k_nope.astype(jnp.float16),
          topk,
          k_rope=k_rope.astype(jnp.float16),
          config=tpu_op.Config(qb=4, seg=128, row_split=2),
      )
    # float32 inputs are rejected by mosaic_tpu so ("mosaic_tpu", "xla")
    # falls back to Precision.HIGHEST xla instead of silently casting to bf16.
    with self.assertRaisesRegex(NotImplementedError, "bfloat16"):
      op._fwd(
          q.astype(jnp.float32),
          k_nope.astype(jnp.float32),
          topk,
          k_rope=k_rope.astype(jnp.float32),
          config=tpu_op.Config(qb=4, seg=128, row_split=2),
      )
    out_f32_fb = api.sparse_mla_training(
        q.astype(jnp.float32),
        k_nope.astype(jnp.float32),
        topk,
        k_rope=k_rope.astype(jnp.float32),
        implementation=("mosaic_tpu", "xla"),
    )
    out_f32_xla = api.sparse_mla_training(
        q.astype(jnp.float32),
        k_nope.astype(jnp.float32),
        topk,
        k_rope=k_rope.astype(jnp.float32),
        implementation="xla",
    )
    np.testing.assert_array_equal(
        np.asarray(out_f32_fb), np.asarray(out_f32_xla)
    )

    # Cap outside [nb_c, MAX_SCALAR_PREFETCH_BYTES // 16] raises
    # NotImplementedError so backend fallback chains work cleanly.
    with self.assertRaises(NotImplementedError):
      jax.eval_shape(
          lambda q_, kn_, kr_, idx_: op._fwd(
              q_,
              kn_,
              idx_,
              k_rope=kr_,
              config=tpu_op.Config(qb=8, seg=128, num_chunks=1, row_split=2),
          ),
          jax.ShapeDtypeStruct((1, 32768, 8, 320), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 32768, 256), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 32768, 64), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 32768, 1024), jnp.int32),
      )
    with self.assertRaises(NotImplementedError):
      jax.eval_shape(
          lambda q_, kn_, kr_, idx_: op._fwd(
              q_,
              kn_,
              idx_,
              k_rope=kr_,
              config=tpu_op.Config(
                  qb=4, seg=128, num_chunks=1, row_split=2, cap_frac=0.01
              ),
          ),
          jax.ShapeDtypeStruct((1, 128, 8, 320), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 128, 256), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 128, 64), jnp.bfloat16),
          jax.ShapeDtypeStruct((1, 128, 16), jnp.int32),
      )
    # Config(cap_frac=...) runs cleanly through _fwd.
    out_cf, _ = op._fwd(
        q,
        k_nope,
        topk,
        k_rope=k_rope,
        config=tpu_op.Config(qb=4, seg=128, row_split=2, cap_frac=1.5),
    )
    self.assertEqual(out_cf.shape, (1, 8, 8, 256))

    if not op.supported_on(backend.get_default_device()):
      with self.assertRaises(NotImplementedError):
        api.sparse_mla_training(
            q, k_nope, topk, k_rope=k_rope, implementation="mosaic_tpu"
        )
      out_fb = api.sparse_mla_training(
          q, k_nope, topk, k_rope=k_rope, implementation=("mosaic_tpu", "xla")
      )
      out_xla = api.sparse_mla_training(
          q, k_nope, topk, k_rope=k_rope, implementation="xla"
      )
      np.testing.assert_array_equal(
          np.asarray(out_fb.astype(jnp.float32)),
          np.asarray(out_xla.astype(jnp.float32)),
      )
      # Cross-compilation on CPU must lower TPU Pallas custom_call, not HLO
      # interpret loops, including topk_is_sorted=True at qb * K >= 1024.
      with config_lib.cross_compile(True):
        exported = jax.export.export(
            jax.jit(
                lambda q_, kn_, kr_, idx_: api.sparse_mla_training(
                    q_,
                    kn_,
                    idx_,
                    k_rope=kr_,
                    topk_is_sorted=True,
                    implementation="mosaic_tpu",
                )
            ),
            platforms=("tpu",),
            disabled_checks=[
                jax.export.DisabledSafetyCheck.custom_call("tpu_custom_call")
            ],
        )(
            jax.ShapeDtypeStruct((1, 16, 8, 320), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 64, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 64, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 16, 64), jnp.int32),
        )
        self.assertIn("tpu_custom_call", exported.mlir_module())

      # Cross-compiling with an explicit TPU7x AbstractMesh lowers SparseCore
      # gather and bitonic union, and fails closed on misaligned gather_streams.
      tpu7x_mesh = jax.sharding.AbstractMesh(
          (),
          (),
          abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
      )
      with (
          jax.sharding.use_abstract_mesh(tpu7x_mesh),
          config_lib.cross_compile(True),
      ):
        self.assertTrue(kernel_lib.has_sparse_core())
        exported_sc = jax.export.export(
            jax.jit(
                lambda q_, kn_, kr_, idx_: api.sparse_mla_training(
                    q_,
                    kn_,
                    idx_,
                    k_rope=kr_,
                    topk_is_sorted=True,
                    implementation="mosaic_tpu",
                )
            ),
            platforms=("tpu",),
            disabled_checks=[
                jax.export.DisabledSafetyCheck.custom_call("tpu_custom_call")
            ],
        )(
            jax.ShapeDtypeStruct((1, 16, 8, 320), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 64, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 64, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 16, 64), jnp.int32),
        )
        mlir_sc = exported_sc.mlir_module()
        self.assertIn("tpu_custom_call", mlir_sc)
        self.assertIn("sc_gather", mlir_sc)
        with self.assertRaisesRegex(ValueError, "multiple of 48"):
          jax.eval_shape(
              lambda p_, i_: kernel_lib.stage_latent_rows(
                  p_, i_, 1024, gather_chunk=2048, gather_streams=3
              ),
              jax.ShapeDtypeStruct((64, 256), jnp.uint32),
              jax.ShapeDtypeStruct((1024,), jnp.int32),
          )

  @parameterized.named_parameters(
      ("b1_unified", 1, False, False, True),
      ("b2_split_sorted", 2, True, True, True),
      ("b2_nope_only", 2, False, True, False),
  )
  def test_api_mosaic_tpu_matches_xla_reference(
      self,
      batch_size: int,
      split_q: bool,
      topk_is_sorted: bool,
      with_rope: bool,
  ):
    op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    if not op.supported_on(backend.get_default_device()):
      self.skipTest("Requires TPU7x with SparseCore.")

    q, q_nope, q_rope, k_nope, k_rope, topk, sinks = _make_inputs(
        seed=707 + batch_size + int(split_q) + int(with_rope),
        b=batch_size,
        t=8,
        s=64,
        h=8,
        k=16,
        d_nope=256,
        d_rope=64 if with_rope else 0,
        with_sinks=True,
    )
    if topk_is_sorted:
      topk = jnp.sort(topk, axis=-1)
    q_in = q_nope if split_q else q
    qr_in = q_rope if split_q else None

    jit_tpu = jax.jit(
        lambda q_, kn_, kr_, idx_, qr_, s_: api.sparse_mla_training(
            q_,
            kn_,
            idx_,
            q_rope=qr_,
            k_rope=kr_,
            attention_sinks=s_,
            sm_scale=0.5,
            topk_is_sorted=topk_is_sorted,
            return_residuals=True,
            implementation="mosaic_tpu",
        )
    )
    out_tpu, (lse_tpu, mx_tpu) = jit_tpu(
        q_in, k_nope, k_rope, topk, qr_in, sinks
    )
    out_xla, (lse_xla, mx_xla) = api.sparse_mla_training(
        q_in,
        k_nope,
        topk,
        q_rope=qr_in,
        k_rope=k_rope,
        attention_sinks=sinks,
        sm_scale=0.5,
        topk_is_sorted=topk_is_sorted,
        return_residuals=True,
        implementation="xla",
    )
    np.testing.assert_allclose(
        np.asarray(out_tpu.astype(jnp.float32)),
        np.asarray(out_xla.astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse_tpu), np.asarray(lse_xla), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx_tpu), np.asarray(mx_xla), rtol=2e-2, atol=2e-2
    )

  @parameterized.named_parameters(
      ("streams_1_fresh", 1, False),
      ("streams_4_slot", 4, True),
  )
  def test_sc_gather_single_and_multi_stream(
      self, streams: int, use_slot: bool
  ):
    if not kernel_lib.has_sparse_core():
      self.skipTest("Requires SparseCore TPU.")

    rng = np.random.default_rng(808 + streams)
    s, w_pad, cap_rows, chunk, n_valid = 512, 256, 2048, 512, 1300
    x = jnp.asarray(
        rng.integers(0, 2**31 - 1, size=(s, w_pad), dtype=np.uint32)
    )
    idx = jnp.asarray(rng.integers(0, s, size=(cap_rows,), dtype=np.int32))
    slot = jnp.zeros((cap_rows, w_pad), dtype=jnp.uint32) if use_slot else None

    with self.assertRaisesRegex(ValueError, "num_sc_cores"):
      kernel_lib.sc_gather(
          x, idx, jnp.int32(n_valid), chunk=chunk, streams=streams,
          num_sc_cores=0,
      )
    if streams == 1:
      sc = pltpu.get_tpu_info().sparse_core
      assert sc is not None
      with self.assertRaisesRegex(
          ValueError, f"multiple of {sc.num_lanes * 3}"
      ):
        kernel_lib.stage_latent_rows(
            x, idx, jnp.int32(n_valid), gather_chunk=2048, gather_streams=3
        )
    out = kernel_lib.sc_gather(
        x,
        idx,
        jnp.int32(n_valid),
        chunk=chunk,
        streams=streams,
        out=slot,
        debug_checks=True,
    )
    expected = jnp.take(x, idx[:n_valid], axis=0)
    np.testing.assert_array_equal(
        np.asarray(out[:n_valid]), np.asarray(expected)
    )


if __name__ == "__main__":
  absltest.main()
