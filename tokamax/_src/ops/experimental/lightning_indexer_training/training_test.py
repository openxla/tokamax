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
"""Tests for unpaged (training) Lightning Indexer scores and top-k."""

import contextlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src import hlo_utils
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.experimental.lightning_indexer_training import api
from tokamax._src.ops.experimental.lightning_indexer_training import training_base
from tokamax._src.ops.experimental.lightning_indexer_training import training_pallas_mosaic_tpu
from tokamax._src.ops.experimental.lightning_indexer_training import training_reference
from tokamax._src.ops.experimental.lightning_indexer_training import training_scores
from tokamax._src.ops.topk import api as topk_api


def _on_tpu() -> bool:
  return jax.default_backend() == "tpu"


def _make_inputs(
    *,
    seed: int = 0,
    b: int = 1,
    t: int = 64,
    s: int = 256,
    h: int = 32,
    d: int = 128,
    dtype: str = "float32",
    num_segments: int = 1,
):
  kq, kk, kw = jax.random.split(jax.random.key(seed), 3)
  q = jax.random.normal(kq, (b, t, h, d), jnp.float32).astype(dtype)
  k = jax.random.normal(kk, (b, s, d), jnp.float32).astype(dtype)
  w = jax.random.normal(kw, (b, t, h), jnp.float32) * (h**-0.5)
  q_positions = training_reference.default_q_positions(b, t, s)
  kv_segment_ids = jnp.broadcast_to(
      jnp.arange(s, dtype=jnp.int32) * num_segments // s, (b, s)
  )
  q_segment_ids = jnp.take_along_axis(kv_segment_ids, q_positions, axis=1)
  return dict(
      q=q,
      weights=w,
      k=k,
      q_positions=q_positions,
      q_segment_ids=q_segment_ids,
      kv_segment_ids=kv_segment_ids,
  )


def _naive_scores(q, weights, k, q_positions, q_segment_ids, kv_segment_ids):
  q, k, w = (np.asarray(x, np.float64) for x in (q, k, weights))
  g = np.einsum("bthd,bsd->btsh", q, k)
  scores = np.einsum("btsh,bth->bts", np.maximum(g, 0.0), w)
  s = k.shape[1]
  vis = (
      np.asarray(q_segment_ids)[:, :, None]
      == np.asarray(kv_segment_ids)[:, None, :]
  )
  vis &= np.arange(s)[None, None, :] <= np.asarray(q_positions)[:, :, None]
  return np.where(vis, scores, -np.inf)


def _naive_select(scores: np.ndarray, k: int) -> np.ndarray:
  out = np.full(scores.shape[:-1] + (k,), -1, np.int32)
  for row in np.ndindex(*scores.shape[:-1]):
    x = scores[row]
    order = sorted(
        (i for i in range(x.shape[0]) if x[i] > -np.inf),
        key=lambda i: (-x[i], i),
    )
    chosen = sorted(order[:k])
    out[row][: len(chosen)] = chosen
  return out


def _interpret() -> bool:
  return not _on_tpu()


def _layout(kind: str, t: int, s: int):
  """Returns `(q_positions, q_segment_ids, kv_segment_ids)` for a layout.

  Args:
    kind: "causal" (one sequence), "packed" (5 documents), "striped" (query
      halves swapped, like a context-parallel shard) or "packed_striped".
    t: Number of queries.
    s: Number of keys.
  """
  q_positions = training_reference.default_q_positions(1, t, s)
  kv_segment_ids = jnp.zeros((1, s), jnp.int32)
  if "packed" in kind:
    kv_segment_ids = (jnp.arange(s, dtype=jnp.int32) * 5 // s)[None]
  if "striped" in kind:
    half = t // 2
    q_positions = jnp.concatenate(
        [q_positions[:, half:], q_positions[:, :half]], axis=1
    )
  q_segment_ids = jnp.take_along_axis(kv_segment_ids, q_positions, axis=1)
  return q_positions, q_segment_ids, kv_segment_ids


class TrainingReferenceTest(parameterized.TestCase):

  @parameterized.product(h=(32, 64, 128), num_segments=(1, 3))
  def test_reference_matches_naive(self, h, num_segments):
    inputs = _make_inputs(h=h, num_segments=num_segments, seed=h)
    actual = training_reference.indexer_scores(**inputs)
    expected = _naive_scores(**inputs)
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)

  def test_zero_scores_are_positive_zero(self):
    inputs = _make_inputs(t=8, s=128, h=32)
    inputs["weights"] = jnp.zeros_like(inputs["weights"])
    scores = training_reference.indexer_scores(**inputs)
    finite = np.asarray(scores)[np.isfinite(scores)]
    self.assertFalse(np.any(np.signbit(finite)))

  def test_select_topk_tie_break(self):
    ninf = -np.inf
    scores = jnp.array(
        [
            [3.0, 1.0, 1.0, 1.0, 0.0, 5.0],
            [ninf, 2.0, ninf, ninf, ninf, ninf],
            [ninf] * 6,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        jnp.float32,
    )
    actual = training_reference.select_topk(scores, 3)
    expected = [[0, 1, 5], [1, -1, -1], [-1, -1, -1], [0, 1, 2]]
    np.testing.assert_array_equal(actual, expected)

  @parameterized.parameters(1, 8, 16, 40)
  def test_select_topk_heavy_ties(self, k):
    rng = np.random.default_rng(k)
    scores = rng.integers(0, 4, size=(6, 32)).astype(np.float32)
    scores[rng.random(scores.shape) < 0.3] = -np.inf
    actual = training_reference.select_topk(jnp.asarray(scores), k)
    np.testing.assert_array_equal(actual, _naive_select(scores, k))


class TrainingKernelTest(parameterized.TestCase):

  @parameterized.product(
      h=(32, 64, 128),
      dtype=("float32", "bfloat16"),
      shape=((64, 256, 32, 128), (256, 256, 64, 128)),
  )
  def test_fwd_matches_reference(self, h, dtype, shape):
    t, s, block_q, block_kv = shape
    inputs = _make_inputs(t=t, s=s, h=h, dtype=dtype, num_segments=3, seed=1)
    actual = training_scores.scores_fwd(
        *inputs.values(),
        causal=True,
        mask_value=float("-inf"),
        block_q=block_q,
        block_kv=block_kv,
        interpret=_interpret(),
    )
    expected = training_reference.indexer_scores(**inputs)
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    scale = float(jnp.max(jnp.where(jnp.isinf(expected), 0.0, expected)))
    tol = 1e-5 if dtype == "float32" else 1e-2
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol * scale)

  def test_fwd_zero_scores_are_positive_zero(self):
    inputs = _make_inputs(t=64, s=128, h=32, seed=13)
    inputs["q"] = jnp.zeros_like(inputs["q"])
    inputs["weights"] = -jnp.ones_like(inputs["weights"])
    actual = np.asarray(
        training_scores.scores_fwd(
            *inputs.values(),
            causal=True,
            mask_value=float("-inf"),
            block_q=32,
            block_kv=128,
            interpret=_interpret(),
        )
    )
    finite = actual[np.isfinite(actual)]
    self.assertGreater(finite.size, 0)
    np.testing.assert_array_equal(finite, 0.0)
    self.assertFalse(np.any(np.signbit(finite)))

  @parameterized.product(
      h=(32, 64, 128),
      case=(
          (64, 256, 32, 128, True),
          (64, 256, 32, 128, False),
          (256, 256, 64, 128, True),
      ),
      dtype=("float32", "bfloat16"),
  )
  def test_bwd_matches_reference(self, h, case, dtype):
    t, s, block_q, block_kv, causal = case
    inputs = _make_inputs(t=t, s=s, h=h, num_segments=2, seed=2, dtype=dtype)
    # Zero query rows put every relu input at exactly 0.
    inputs["q"] = inputs["q"].at[:, :8].set(0)
    ds = jax.random.normal(jax.random.key(3), (1, t, s), jnp.float32)
    actual = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=causal,
        block_q=block_q,
        block_kv=block_kv,
        interpret=_interpret(),
    )
    side = {
        n: inputs[n] for n in ("q_positions", "q_segment_ids", "kv_segment_ids")
    }

    def ref(q, w, k):
      return training_reference.indexer_scores(
          q, w, k, causal=causal, mask_value=0.0, **side
      )

    _, f_vjp = jax.vjp(ref, inputs["q"], inputs["weights"], inputs["k"])
    expected = f_vjp(ds)
    tol = 1e-4 if dtype == "float32" else 2e-2
    for name, a, e in zip(("dq", "dw", "dk"), actual, expected):
      with self.subTest(name):
        self.assertEqual(a.dtype, e.dtype)
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=tol, atol=tol * scale)
        if name == "dq":
          np.testing.assert_array_equal(a[:, :8], 0)

  @parameterized.product(
      kind=("causal", "packed", "striped", "packed_striped"),
      dtype=("float32", "bfloat16"),
  )
  def test_block_skip(self, kind, dtype):
    self._check_block_skip(kind, dtype, True, h=32)

  @parameterized.parameters("float32", "bfloat16")
  def test_block_skip_not_causal(self, dtype):
    self._check_block_skip("packed_striped", dtype, False, h=32)

  @parameterized.parameters(64, 128)
  def test_block_skip_heads(self, h):
    self._check_block_skip("packed_striped", "bfloat16", True, h=h)

  def _run_fwd_bwd_skip_pair(self, inputs, ds, *, causal, block_q, block_kv):
    out = {}
    for skip in (False, True):
      fwd = training_scores.scores_fwd(
          *inputs.values(),
          mask_value=float("-inf"),
          causal=causal,
          block_q=block_q,
          block_kv=block_kv,
          block_skip=skip,
          interpret=_interpret(),
      )
      bwd = training_scores.scores_bwd(
          *inputs.values(),
          ds,
          causal=causal,
          block_q=block_q,
          block_kv=block_kv,
          block_skip=skip,
          interpret=_interpret(),
      )
      out[skip] = (fwd, *bwd)
    # Skipped tiles add exact zeros, so the two paths differ only by compiler
    # rounding (a few ulp in interpret mode).
    for name, a, e in zip(("scores", "dq", "dw", "dk"), out[True], out[False]):
      with self.subTest(f"skip_vs_no_skip_{name}"):
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        np.testing.assert_array_equal(np.isinf(a), np.isinf(e))
        finite = np.isfinite(e)
        scale = float(np.max(np.abs(e[finite]), initial=1.0))
        np.testing.assert_allclose(
            a[finite], e[finite], rtol=2e-5, atol=1e-6 * scale
        )
    return out[True]

  def _assert_skip_matches_reference(
      self, actual, inputs, side, ds, *, causal, dtype
  ):
    q, w, k = inputs["q"], inputs["weights"], inputs["k"]
    expected = training_reference.indexer_scores(q, w, k, causal=causal, **side)
    finite = jnp.isfinite(expected)
    np.testing.assert_array_equal(jnp.isfinite(actual[0]), finite)
    scale = float(np.max(np.where(finite, jnp.abs(expected), 0.0)))
    tol = 1e-5 if dtype == "float32" else 1e-2
    np.testing.assert_allclose(actual[0], expected, rtol=tol, atol=tol * scale)

    def ref(q, w, k):
      return training_reference.indexer_scores(
          q, w, k, causal=causal, mask_value=0.0, **side
      )

    _, f_vjp = jax.vjp(ref, q, w, k)
    tol = 1e-4 if dtype == "float32" else 2e-2
    for name, a, e in zip(("dq", "dw", "dk"), actual[1:], f_vjp(ds)):
      with self.subTest(f"vs_reference_{name}"):
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=tol, atol=tol * scale)

  def _check_block_skip(self, kind, dtype, causal, h):
    t = s = 256
    inputs = _make_inputs(t=t, s=s, h=h, dtype=dtype, seed=4)
    side = dict(
        zip(
            ("q_positions", "q_segment_ids", "kv_segment_ids"),
            _layout(kind, t, s),
        )
    )
    inputs.update(side)
    ds = jax.random.normal(jax.random.key(6), (1, t, s), jnp.float32)
    actual = self._run_fwd_bwd_skip_pair(
        inputs, ds, causal=causal, block_q=32, block_kv=128
    )
    self._assert_skip_matches_reference(
        actual, inputs, side, ds, causal=causal, dtype=dtype
    )

  def test_block_skip_non_monotonic_segments(self):
    t, s, tq, tk = 128, 512, 32, 128
    inputs = _make_inputs(t=t, s=s, h=32, dtype="float32", seed=15)
    # Key tiles alternate segments [0, 1, 0, 1] so segment-0 query tiles have
    # an interior dead key tile (tile 1) between live tiles 0 and 2.
    kv_segment_ids = jnp.repeat(
        jnp.array([[0, 1, 0, 1]], dtype=jnp.int32), tk, axis=1
    )
    q_segment_ids = jnp.repeat(
        jnp.array([[0, 1, 0, 1]], dtype=jnp.int32), tq, axis=1
    )
    q_positions = jnp.full((1, t), s - 1, dtype=jnp.int32)
    side = dict(
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
    )
    inputs.update(side)
    ds = jax.random.normal(jax.random.key(16), (1, t, s), jnp.float32)
    actual = self._run_fwd_bwd_skip_pair(
        inputs, ds, causal=True, block_q=tq, block_kv=tk
    )
    self._assert_skip_matches_reference(
        actual, inputs, side, ds, causal=True, dtype="float32"
    )

  def test_skipped_tile_index_reuses_live_tile(self):
    t, s, tq, tk = 128, 512, 32, 128
    nq, nk = t // tq, s // tk
    kv_segment_ids = jnp.repeat(
        jnp.array([[0, 1, 0, 1]], dtype=jnp.int32), tk, axis=1
    )
    q_segment_ids = jnp.repeat(
        jnp.array([[0, 1, 0, 1]], dtype=jnp.int32), tq, axis=1
    )
    q_positions = jnp.full((1, t), s - 1, dtype=jnp.int32)
    qt, kt = training_scores.tile_tables(
        q_positions,
        q_segment_ids,
        kv_segment_ids,
        block_q=tq,
        block_kv=tk,
        causal=True,
    )
    kv_idx = training_scores._kv_index(True, nq, nk, tk)  # pylint: disable=protected-access
    q_idx = training_scores._q_index(True, nq, nk, tk)  # pylint: disable=protected-access
    # Segment-0 query tile 0 has live key tiles {0, 2}; interior dead tile 1
    # must reuse lo=0 rather than fetching tile 1.
    self.assertEqual(
        [int(kv_idx(0, 0, j, qt, kt)) for j in range(nk)], [0, 0, 2, 2]
    )
    # Segment-1 query tile 1 has live key tiles {1, 3}; leading dead tile 0 and
    # interior dead tile 2 both reuse lo=1.
    self.assertEqual(
        [int(kv_idx(0, 1, j, qt, kt)) for j in range(nk)], [1, 1, 1, 3]
    )
    # Symmetrically in the key-major grid for dk:
    self.assertEqual(
        [int(q_idx(0, 0, i, qt, kt)) for i in range(nq)], [0, 0, 2, 2]
    )
    self.assertEqual(
        [int(q_idx(0, 1, i, qt, kt)) for i in range(nq)], [1, 1, 1, 3]
    )

  @parameterized.parameters(0.0, -1e4)
  def test_fwd_finite_mask_value_with_block_skip(self, mask_value):
    t, s, tq, tk = 128, 256, 32, 128
    inputs = _make_inputs(t=t, s=s, h=32, num_segments=2, seed=25)
    # Query tile 0 matches no key segment, exercising skipped-tile output fills
    # alongside masked elements inside live tiles.
    inputs["q_segment_ids"] = inputs["q_segment_ids"].at[:, :tq].set(99)
    expected = training_reference.indexer_scores(
        **inputs, causal=True, mask_value=mask_value
    )
    vis = np.asarray(
        training_reference.visibility_mask(
            inputs["q_positions"],
            inputs["q_segment_ids"],
            inputs["kv_segment_ids"],
            causal=True,
        )
    )
    for block_skip in (False, True):
      with self.subTest(block_skip=block_skip):
        actual = training_scores.scores_fwd(
            *inputs.values(),
            causal=True,
            mask_value=mask_value,
            block_q=tq,
            block_kv=tk,
            block_skip=block_skip,
            interpret=_interpret(),
        )
        np.testing.assert_array_equal(np.asarray(actual)[~vis], mask_value)
        scale = float(np.max(np.abs(np.asarray(expected)[vis])))
        np.testing.assert_allclose(
            actual, expected, rtol=1e-5, atol=1e-5 * scale
        )

  @parameterized.parameters("causal", "packed", "striped", "packed_striped")
  def test_tile_tables_are_conservative(self, kind):
    t, s, tq, tk = 256, 512, 32, 128
    q_positions, q_segment_ids, kv_segment_ids = _layout(kind, t, s)
    q_table, kv_table = training_scores.tile_tables(
        q_positions,
        q_segment_ids,
        kv_segment_ids,
        block_q=tq,
        block_kv=tk,
        causal=True,
    )
    nq, nk = t // tq, s // tk
    q_table = np.asarray(q_table).reshape(nq, 5)
    kv_table = np.asarray(kv_table).reshape(nk, 4)
    vis = np.asarray(
        training_reference.visibility_mask(
            q_positions, q_segment_ids, kv_segment_ids, causal=True
        )
    )[0]
    tile_vis = vis.reshape(nq, tq, nk, tk).any(axis=(1, 3))
    live = (
        (np.arange(nk)[None, :] * tk <= q_table[:, 0:1])
        & (kv_table[None, :, 1] >= q_table[:, 1:2])
        & (kv_table[None, :, 0] <= q_table[:, 2:3])
    )
    self.assertTrue(np.all(live[tile_vis]))
    self.assertLess(live.sum(), live.size)
    for i in range(nq):
      cols = np.flatnonzero(live[i])
      if cols.size:
        self.assertEqual(q_table[i, 3], cols[0])
        self.assertEqual(q_table[i, 4], cols[-1])
    for j in range(nk):
      rows = np.flatnonzero(live[:, j])
      if rows.size:
        self.assertEqual(kv_table[j, 2], rows[0])
        self.assertEqual(kv_table[j, 3], rows[-1])

  def test_block_skip_batched_with_dead_tiles(self):
    t = s = 256
    tq, tk = 32, 128
    inputs = _make_inputs(b=2, t=t, s=s, h=32, seed=8)
    layouts = [_layout("packed", t, s), _layout("striped", t, s)]
    q_positions, q_segment_ids, kv_segment_ids = (
        jnp.concatenate(x, axis=0) for x in zip(*layouts)
    )
    # Batch 1: the first query tile and the last key tile match no segment.
    q_segment_ids = q_segment_ids.at[1, :tq].set(99)
    kv_segment_ids = kv_segment_ids.at[1, s - tk :].set(77)
    side = dict(
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
    )
    inputs.update(side)
    ds = jax.random.normal(jax.random.key(9), (2, t, s), jnp.float32)
    actual = self._run_fwd_bwd_skip_pair(
        inputs, ds, causal=True, block_q=tq, block_kv=tk
    )
    scores, dq, dw, dk = (np.asarray(x) for x in actual)
    self.assertTrue(np.all(np.isneginf(scores[1, :tq])))
    np.testing.assert_array_equal(dq[1, :tq], 0)
    np.testing.assert_array_equal(dw[1, :tq], 0)
    np.testing.assert_array_equal(dk[1, s - tk :], 0)
    self._assert_skip_matches_reference(
        actual, inputs, side, ds, causal=True, dtype="float32"
    )

    q_table, kv_table = training_scores.tile_tables(
        q_positions,
        q_segment_ids,
        kv_segment_ids,
        block_q=tq,
        block_kv=tk,
        causal=True,
    )
    q_table = np.asarray(q_table).reshape(2, t // tq, 5)
    kv_table = np.asarray(kv_table).reshape(2, s // tk, 4)
    np.testing.assert_array_equal(q_table[1, 0, 3:], [0, 0])
    np.testing.assert_array_equal(kv_table[1, -1, 2:], [0, 0])

  def test_unsupported_dtypes_and_blocks(self):
    inputs = _make_inputs(t=64, dtype="bfloat16")
    kwargs = dict(
        causal=True, mask_value=float("-inf"), block_kv=128, interpret=True
    )
    with self.assertRaisesRegex(NotImplementedError, "multiple of 16"):
      training_scores.scores_fwd(*inputs.values(), block_q=8, **kwargs)
    inputs["k"] = inputs["k"].astype(jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, "same dtype"):
      training_scores.scores_fwd(*inputs.values(), block_q=32, **kwargs)
    f16_inputs = _make_inputs(t=64, dtype="float16")
    with self.assertRaisesRegex(NotImplementedError, "float32 or bfloat16"):
      training_scores.scores_fwd(*f16_inputs.values(), block_q=32, **kwargs)
    bwd_inputs = _make_inputs(t=64, s=128, dtype="float32")
    with self.assertRaisesRegex(ValueError, "dscores shape"):
      training_scores.scores_bwd(
          *bwd_inputs.values(),
          jnp.zeros((1, 64, 64), jnp.float32),
          causal=True,
          block_q=32,
          block_kv=128,
          interpret=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "multiple of 16"):
      training_scores.scores_bwd(
          *bwd_inputs.values(),
          jnp.zeros((1, 64, 128), jnp.bfloat16),
          causal=True,
          block_q=8,
          block_kv=128,
          interpret=True,
      )
    for name, bad_shape in (
        ("q_positions", (2, 32)),
        ("q_segment_ids", (2, 32)),
        ("kv_segment_ids", (2, 64)),
    ):
      bad = dict(bwd_inputs, **{name: jnp.zeros(bad_shape, jnp.int32)})
      with self.assertRaisesRegex(ValueError, f"{name} shape"):
        training_scores.scores_fwd(
            *bad.values(),
            causal=True,
            mask_value=float("-inf"),
            block_q=32,
            block_kv=128,
            interpret=True,
        )
      with self.assertRaisesRegex(ValueError, f"{name} shape"):
        training_scores.scores_bwd(
            *bad.values(),
            jnp.zeros((1, 64, 128), jnp.float32),
            causal=True,
            block_q=32,
            block_kv=128,
            interpret=True,
        )

  @parameterized.parameters("float32", "bfloat16")
  def test_bfloat16_weights_fwd_bwd_and_heuristics(self, dtype):
    inputs = _make_inputs(t=64, s=128, h=32, dtype=dtype, seed=17)
    inputs["weights"] = inputs["weights"].astype(jnp.bfloat16)
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores()
    cfg = op.bind(inputs["q"], inputs["weights"], inputs["k"]).heuristics_config
    self.assertGreaterEqual(cfg.block_q, 16)
    actual_fwd = training_scores.scores_fwd(
        *inputs.values(),
        causal=True,
        mask_value=float("-inf"),
        block_q=32,
        block_kv=128,
        interpret=_interpret(),
    )
    expected_fwd = training_reference.indexer_scores(**inputs)
    np.testing.assert_array_equal(
        np.isinf(actual_fwd), np.isinf(expected_fwd)
    )
    scale = float(
        jnp.max(jnp.where(jnp.isinf(expected_fwd), 0.0, expected_fwd))
    )
    np.testing.assert_allclose(
        actual_fwd, expected_fwd, rtol=2e-2, atol=2e-2 * scale
    )
    ds = jax.random.normal(jax.random.key(18), (1, 64, 128), jnp.float32)
    actual_bwd = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=32,
        block_kv=128,
        interpret=_interpret(),
    )
    side = {
        n: inputs[n] for n in ("q_positions", "q_segment_ids", "kv_segment_ids")
    }

    def ref(q, w, k):
      return training_reference.indexer_scores(q, w, k, mask_value=0.0, **side)

    _, f_vjp = jax.vjp(ref, inputs["q"], inputs["weights"], inputs["k"])
    for name, a, e in zip(("dq", "dw", "dk"), actual_bwd, f_vjp(ds)):
      with self.subTest(name):
        self.assertEqual(a.dtype, e.dtype)
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=2e-2, atol=2e-2 * scale)

  def test_bwd_bfloat16_dscores(self):
    inputs = _make_inputs(t=64, s=128, h=32, dtype="float32", seed=21)
    ds = jax.random.normal(jax.random.key(22), (1, 64, 128), jnp.bfloat16)
    actual = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=32,
        block_kv=128,
        interpret=_interpret(),
    )
    side = {
        n: inputs[n] for n in ("q_positions", "q_segment_ids", "kv_segment_ids")
    }

    def ref(q, w, k):
      return training_reference.indexer_scores(q, w, k, mask_value=0.0, **side)

    _, f_vjp = jax.vjp(ref, inputs["q"], inputs["weights"], inputs["k"])
    expected = f_vjp(ds.astype(jnp.float32))
    for name, a, e in zip(("dq", "dw", "dk"), actual, expected):
      with self.subTest(name):
        self.assertEqual(a.dtype, e.dtype)
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4 * scale)

  def test_small_full_query_tile_below_sublane_multiple(self):
    # `tq == t == 8 < 16` (the bfloat16 sublane multiple) is allowed because
    # there is only one query tile.
    inputs = _make_inputs(t=8, s=128, h=32, dtype="bfloat16", seed=19)
    inputs["weights"] = inputs["weights"].astype(jnp.bfloat16)
    actual = training_scores.scores_fwd(
        *inputs.values(),
        causal=True,
        mask_value=float("-inf"),
        block_q=8,
        block_kv=128,
        interpret=_interpret(),
    )
    expected = training_reference.indexer_scores(**inputs)
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    scale = float(jnp.max(jnp.where(jnp.isinf(expected), 0.0, expected)))
    np.testing.assert_allclose(actual, expected, rtol=2e-2, atol=2e-2 * scale)

  def test_unsupported_head_dim(self):
    inputs = _make_inputs(d=64)
    with self.assertRaisesRegex(NotImplementedError, "head_dim"):
      training_scores.scores_fwd(
          *inputs.values(),
          causal=True,
          mask_value=float("-inf"),
          block_q=32,
          block_kv=128,
          interpret=True,
      )

  def test_invalid_blocks_and_empty_inputs(self):
    kwargs = dict(causal=True, mask_value=float("-inf"), interpret=True)
    inputs = _make_inputs()
    with self.assertRaisesRegex(ValueError, "must be positive"):
      training_scores.scores_fwd(
          *inputs.values(), block_q=0, block_kv=128, **kwargs
      )
    inputs = _make_inputs(t=0)
    with self.assertRaisesRegex(NotImplementedError, "Empty inputs"):
      training_scores.scores_fwd(
          *inputs.values(), block_q=32, block_kv=128, **kwargs
      )

  def test_fit_dq_block_q(self):
    limit = training_scores.INTERPRET_VMEM_LIMIT_BYTES
    fit = training_scores.fit_dq_block_q
    bf16, f32 = jnp.bfloat16, jnp.float32
    self.assertEqual(fit(512, 256, 512, 64, 256, bf16, f32, f32, limit), 128)
    self.assertEqual(fit(512, 256, 512, 64, 128, bf16, f32, f32, limit), 256)
    self.assertEqual(fit(512, 256, 512, 32, 256, bf16, f32, f32, limit), 256)
    # Double-buffered f32 shapes that exceed 48 MiB on TPU7x without halving.
    self.assertEqual(fit(512, 256, 512, 64, 128, f32, f32, f32, limit), 128)
    self.assertEqual(fit(256, 128, 512, 128, 128, f32, f32, f32, limit), 64)
    self.assertEqual(fit(512, 256, 1024, 64, 128, f32, f32, f32, limit), 128)
    self.assertEqual(fit(64, 32, 128, 32, 128, f32, bf16, f32, 1), 16)
    self.assertEqual(fit(64, 32, 128, 32, 128, f32, f32, bf16, 1), 16)

    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
        bypass_device_check=True
    )
    assert isinstance(
        op.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    inputs = _make_inputs(t=512, s=1024, h=64, d=256, dtype="bfloat16")
    with mock.patch.object(
        training_scores, "default_vmem_limit_bytes", return_value=limit
    ):
      ba = op.bind(inputs["q"], inputs["weights"], inputs["k"])
      self.assertEqual(ba.heuristics_config.block_q, 256)
      self.assertIn(
          256,
          {c.block_q for c in op._get_autotuning_configs(ba)},  # pylint: disable=protected-access
      )
      vjp_ba = op.vjp.bind(**ba.vjp_arg_spec)
      self.assertEqual(vjp_ba.heuristics_config.block_q, 256)
      self.assertIn(
          256,
          {c.block_q for c in op.vjp._get_autotuning_configs(vjp_ba)},  # pylint: disable=protected-access
      )

  @parameterized.parameters(False, True)
  def test_bwd_dq_block_halving_matches_reference(self, block_skip):
    t, s, h, d = 64, 256, 32, 128
    inputs = _make_inputs(
        t=t, s=s, h=h, d=d, dtype="bfloat16", num_segments=2, seed=47
    )
    ds = jax.random.normal(jax.random.key(48), (1, t, s), jnp.float32)
    est_32 = training_scores.dq_vmem_bytes(32, 128, h, d, 2, 4, 4)
    est_64 = training_scores.dq_vmem_bytes(64, 128, h, d, 2, 4, 4)
    limit = (est_32 + est_64) // 2
    self.assertEqual(
        training_scores.fit_dq_block_q(
            t, 64, 128, h, d, jnp.bfloat16, jnp.float32, jnp.float32, limit
        ),
        32,
    )
    actual = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=64,
        block_kv=128,
        block_skip=block_skip,
        vmem_limit_bytes=limit,
        interpret=_interpret(),
    )
    explicit_32 = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=32,
        block_kv=128,
        block_skip=block_skip,
        vmem_limit_bytes=limit,
        interpret=_interpret(),
    )
    explicit_64 = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=64,
        block_kv=128,
        block_skip=block_skip,
        vmem_limit_bytes=training_scores.INTERPRET_VMEM_LIMIT_BYTES,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(actual[0], explicit_32[0])
    np.testing.assert_array_equal(actual[1], explicit_32[1])
    np.testing.assert_array_equal(actual[2], explicit_64[2])
    side = {
        n: inputs[n] for n in ("q_positions", "q_segment_ids", "kv_segment_ids")
    }

    def ref(q, w, k):
      return training_reference.indexer_scores(q, w, k, mask_value=0.0, **side)

    _, f_vjp = jax.vjp(ref, inputs["q"], inputs["weights"], inputs["k"])
    for name, a, e in zip(("dq", "dw", "dk"), actual, f_vjp(ds)):
      with self.subTest(name):
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=2e-2, atol=2e-2 * scale)

  def test_bwd_wide_head_dim_tpu(self):
    if not _on_tpu():
      self.skipTest("TPU VMEM test only runs on TPU.")
    t, s, h, d = 512, 1024, 64, 256
    # 3 segments split across s=1024 ensure dq/dk exercise both two-live-tile
    # accumulation and dead-tile skipping across nk=2, nq>=2.
    inputs = _make_inputs(
        t=t, s=s, h=h, d=d, dtype="bfloat16", num_segments=3, seed=49
    )
    ds = jax.random.normal(jax.random.key(50), (1, t, s), jnp.float32)
    actual = training_scores.scores_bwd(
        *inputs.values(),
        ds,
        causal=True,
        block_q=256,
        block_kv=512,
        block_skip=True,
    )
    side = {
        n: inputs[n] for n in ("q_positions", "q_segment_ids", "kv_segment_ids")
    }

    def ref(q, w, k):
      return training_reference.indexer_scores(q, w, k, mask_value=0.0, **side)

    _, f_vjp = jax.vjp(ref, inputs["q"], inputs["weights"], inputs["k"])
    expected = f_vjp(ds)
    for name, a, e in zip(("dq", "dw", "dk"), actual, expected):
      with self.subTest(("scores_bwd", name)):
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=2e-2, atol=2e-2 * scale)

    def loss(q, w, k):
      out = api.lightning_indexer_scores(
          q, w, k, mask_value=0.0, implementation="mosaic", **side
      )
      return jnp.sum(out * ds)

    api_grads = jax.grad(loss, argnums=(0, 1, 2))(
        inputs["q"], inputs["weights"], inputs["k"]
    )
    for name, a, e in zip(("dq", "dw", "dk"), api_grads, expected):
      with self.subTest(("api_mosaic", name)):
        a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
        scale = float(np.max(np.abs(e)))
        np.testing.assert_allclose(a, e, rtol=2e-2, atol=2e-2 * scale)


class TrainingApiTest(parameterized.TestCase):

  def _implementations(self):
    impls = ["xla"]
    if _on_tpu():
      impls.append("mosaic")
    return impls

  @parameterized.product(h=(32, 64, 128), dtype=("float32", "bfloat16"))
  def test_scores_and_grads(self, h, dtype):
    inputs = _make_inputs(
        t=128, s=256, h=h, num_segments=2, seed=h, dtype=dtype
    )
    q, w, k = inputs.pop("q"), inputs.pop("weights"), inputs.pop("k")
    q = q.at[:, :8].set(0)
    ds = jax.random.normal(jax.random.key(5), (1, 128, 256), jnp.float32)

    def ref_loss(q, w, k):
      out = training_reference.indexer_scores(q, w, k, mask_value=0.0, **inputs)
      return jnp.sum(out * ds)

    expected = jax.grad(ref_loss, argnums=(0, 1, 2))(q, w, k)
    tol = 1e-4 if dtype == "float32" else 2e-2
    for impl in self._implementations():
      with self.subTest(impl):

        def loss(q, w, k, impl=impl):
          out = api.lightning_indexer_scores(
              q, w, k, mask_value=0.0, implementation=impl, **inputs
          )
          return jnp.sum(out * ds)

        actual = jax.grad(loss, argnums=(0, 1, 2))(q, w, k)
        for a, e in zip(actual, expected):
          self.assertEqual(a.dtype, e.dtype)
          a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
          scale = float(np.max(np.abs(e)))
          np.testing.assert_allclose(a, e, rtol=tol, atol=tol * scale)

  def test_default_positions_are_suffix(self):
    inputs = _make_inputs(t=64, s=256)
    q, w, k = inputs["q"], inputs["weights"], inputs["k"]
    ds = jax.random.normal(jax.random.key(23), (1, 64, 256), jnp.float32)

    def ref_loss(q, w, k):
      return jnp.sum(
          training_reference.indexer_scores(q, w, k, mask_value=0.0) * ds
      )

    expected_grads = jax.grad(ref_loss, argnums=(0, 1, 2))(q, w, k)
    expected_idx = training_reference.select_topk(
        training_reference.indexer_scores(q, w, k), 16
    )
    for impl in self._implementations():
      with self.subTest(impl):
        explicit = api.lightning_indexer_scores(
            q,
            w,
            k,
            q_positions=inputs["q_positions"],
            q_segment_ids=inputs["q_segment_ids"],
            kv_segment_ids=inputs["kv_segment_ids"],
            implementation=impl,
        )
        implicit = api.lightning_indexer_scores(q, w, k, implementation=impl)
        np.testing.assert_array_equal(explicit, implicit)

        def loss(q, w, k, impl=impl):
          out = api.lightning_indexer_scores(
              q, w, k, mask_value=0.0, implementation=impl
          )
          return jnp.sum(out * ds)

        actual_grads = jax.grad(loss, argnums=(0, 1, 2))(q, w, k)
        for a, e in zip(actual_grads, expected_grads):
          a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
          scale = float(np.max(np.abs(e)))
          np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4 * scale)

        idx, _ = api.lightning_indexer_topk(
            q, w, k, topk=16, implementation=impl
        )
        np.testing.assert_array_equal(idx, expected_idx)

  @parameterized.product(q_chunk_size=(None, 32), causal=(True, False))
  def test_topk(self, q_chunk_size, causal):
    t, s, topk = 128, 256, 48
    inputs = _make_inputs(t=t, s=s, num_segments=3, seed=7)
    scores = training_reference.indexer_scores(**inputs, causal=causal)
    expected_idx = training_reference.select_topk(scores, topk)
    expected_scores = np.take_along_axis(
        np.asarray(scores), np.maximum(np.asarray(expected_idx), 0), axis=-1
    )
    expected_scores = np.where(
        np.asarray(expected_idx) >= 0, expected_scores, -np.inf
    )
    for impl in self._implementations():
      with self.subTest(impl):
        idx, picked = api.lightning_indexer_topk(
            **inputs,
            topk=topk,
            causal=causal,
            q_chunk_size=q_chunk_size,
            implementation=impl,
        )
        self.assertEqual(idx.dtype, jnp.int32)
        self.assertEqual(idx.shape, (1, t, topk))
        np.testing.assert_array_equal(idx, expected_idx)
        np.testing.assert_allclose(picked, expected_scores, rtol=1e-5)

  def test_topk_default_and_fallback_dispatch(self):
    # `d=64` forces Mosaic scores to raise NotImplementedError and fall back to
    # XLA while `top_k` still uses default dispatch.
    t, s, topk = 128, 256, 48
    inputs = _make_inputs(t=t, s=s, d=64, num_segments=2, seed=11)
    scores = training_reference.indexer_scores(**inputs)
    expected_idx = training_reference.select_topk(scores, topk)
    expected_scores = np.take_along_axis(
        np.asarray(scores), np.maximum(np.asarray(expected_idx), 0), axis=-1
    )
    expected_scores = np.where(
        np.asarray(expected_idx) >= 0, expected_scores, -np.inf
    )
    for impl in (None, ("mosaic", "xla")):
      with self.subTest(impl=impl):
        idx, picked = api.lightning_indexer_topk(
            **inputs, topk=topk, implementation=impl
        )
        np.testing.assert_array_equal(idx, expected_idx)
        np.testing.assert_allclose(picked, expected_scores, rtol=1e-5)

  def test_topk_short_rows_are_padded(self):
    inputs = _make_inputs(t=128, s=128)
    for impl in self._implementations():
      with self.subTest(impl):
        idx, picked = api.lightning_indexer_topk(
            **inputs, topk=16, implementation=impl
        )
        np.testing.assert_array_equal(idx[0, 0], [0] + [-1] * 15)
        np.testing.assert_array_equal(idx[0, 3], [0, 1, 2, 3] + [-1] * 12)
        self.assertTrue(np.all(np.isneginf(picked[0, 0, 1:])))

  @parameterized.parameters(12, 160)
  def test_topk_unaligned_and_wider_than_keys(self, topk):
    # topk=12 is not a multiple of 16 (must fall back to XLA top_k rather than
    # raising ValueError); topk=160 > s=128 exercises -inf padding on keys.
    inputs = _make_inputs(t=64, s=128, num_segments=2, seed=31)
    scores = training_reference.indexer_scores(**inputs)
    expected_idx = training_reference.select_topk(scores, topk)
    for impl in self._implementations():
      with self.subTest(impl):
        idx, picked = api.lightning_indexer_topk(
            **inputs, topk=topk, q_chunk_size=32, implementation=impl
        )
        np.testing.assert_array_equal(idx, expected_idx)
        self.assertTrue(np.all(np.isneginf(np.asarray(picked)[idx < 0])))

  def test_topk_ignores_nan_scores_from_scorer(self):
    inputs = _make_inputs(t=32, s=128, seed=33)
    raw = np.full((1, 32, 128), -np.inf, dtype=np.float32)
    raw[:, :, 0] = np.nan
    raw[:, :, 5] = 3.0
    raw[:, :, 10] = np.nan
    raw[:, :, 20] = 1.0

    def _nan_scorer(*args, **kwargs):
      del args, kwargs
      return jnp.asarray(raw)

    if _on_tpu():
      self.assertIn("mosaic_tpu", topk_api.IMPLEMENTATIONS)
    idx, picked = api.lightning_indexer_topk(
        **inputs, topk=16, implementation=_nan_scorer
    )
    expected_row = np.array([5, 20] + [-1] * 14, dtype=np.int32)
    np.testing.assert_array_equal(idx[0, 0], expected_row)
    np.testing.assert_array_equal(
        picked[0, 0, :2], np.array([3.0, 1.0], dtype=np.float32)
    )
    self.assertTrue(np.all(np.isneginf(picked[0, 0, 2:])))

  def test_topk_above_sparsecore_limit_routes_to_xla(self):
    # topk=4112 is a multiple of 16 above _SC_TOPK_MAX_K (4096), so it must
    # route top-k selection to XLA instead of raising ValueError.
    inputs = _make_inputs(t=16, s=4224, h=8, seed=35)
    topk = 4112
    for impl in self._implementations():
      with self.subTest(impl):
        scores = api.lightning_indexer_scores(**inputs, implementation=impl)
        expected_idx = training_reference.select_topk(scores, topk)
        idx, picked = api.lightning_indexer_topk(
            **inputs, topk=topk, implementation=impl
        )
        self.assertEqual(idx.shape, (1, 16, topk))
        self.assertTrue(np.all(np.asarray(idx) >= 0))
        np.testing.assert_array_equal(idx, expected_idx)
        expected_picked = np.take_along_axis(
            np.asarray(scores), np.asarray(expected_idx), axis=-1
        )
        np.testing.assert_array_equal(picked, expected_picked)

  def test_topk_dispatch_opspecs_tpu7x(self):
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("SparseCore top_k is only supported on TPU7x.")
    inputs = _make_inputs(t=32, s=256, h=32, seed=37)
    args = (
        inputs["q"],
        inputs["weights"],
        inputs["k"],
        inputs["q_positions"],
        inputs["q_segment_ids"],
        inputs["kv_segment_ids"],
    )
    sc_topk_cls = type(topk_api.IMPLEMENTATIONS["mosaic_tpu"])
    scores_cls = (
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores
    )

    def _lowered_op_types(impl, topk, call_args=args):
      @jax.jit
      def f(q, w, k, qpos, qseg, kseg):
        return api.lightning_indexer_topk(
            q,
            w,
            k,
            topk=topk,
            q_positions=qpos,
            q_segment_ids=qseg,
            kv_segment_ids=kseg,
            implementation=impl,
        )

      opspecs = hlo_utils.get_opspecs(
          f.lower(*call_args), include_xla_kernels=False
      )
      return {type(spec.op) for spec in opspecs}

    mosaic_types = _lowered_op_types("mosaic", topk=16)
    self.assertIn(scores_cls, mosaic_types)
    self.assertIn(sc_topk_cls, mosaic_types)

    self.assertEmpty(_lowered_op_types("xla", topk=16))

    wide_inputs = _make_inputs(t=16, s=4224, h=8, seed=39)
    wide_args = (
        wide_inputs["q"],
        wide_inputs["weights"],
        wide_inputs["k"],
        wide_inputs["q_positions"],
        wide_inputs["q_segment_ids"],
        wide_inputs["kv_segment_ids"],
    )
    wide_types = _lowered_op_types("mosaic", topk=4112, call_args=wide_args)
    self.assertIn(scores_cls, wide_types)
    self.assertNotIn(sc_topk_cls, wide_types)

  @parameterized.parameters(None, 16)
  def test_topk_empty_queries(self, q_chunk_size):
    inputs = _make_inputs(t=0, s=256)
    for impl in self._implementations():
      with self.subTest(impl):
        idx, picked = api.lightning_indexer_topk(
            **inputs, topk=16, q_chunk_size=q_chunk_size, implementation=impl
        )
        self.assertEqual(idx.shape, (1, 0, 16))
        self.assertEqual(idx.dtype, jnp.int32)
        self.assertEqual(picked.shape, (1, 0, 16))
        self.assertEqual(picked.dtype, jnp.float32)

  def test_topk_validation(self):
    inputs = _make_inputs(t=64, s=256)
    with self.assertRaisesRegex(ValueError, "topk must be positive"):
      api.lightning_indexer_topk(**inputs, topk=0)
    with self.assertRaisesRegex(ValueError, "q_chunk_size"):
      api.lightning_indexer_topk(**inputs, topk=8, q_chunk_size=48)
    empty_inputs = _make_inputs(t=0, s=256)
    with self.assertRaisesRegex(ValueError, "q_chunk_size"):
      api.lightning_indexer_topk(**empty_inputs, topk=8, q_chunk_size=0)
    with self.assertRaisesRegex(ValueError, "empty sequence"):
      api.lightning_indexer_topk(**empty_inputs, topk=8, implementation=())
    with self.assertRaisesRegex(ValueError, "Unknown implementation"):
      api.lightning_indexer_topk(
          **empty_inputs,
          topk=8,
          implementation=("nonexistent", "xla"),  # pyrefly: ignore[bad-argument-type]
      )
    h = inputs["q"].shape[2]
    for name, bad_val, pattern in (
        ("q", jnp.zeros((1, 64, h), jnp.float32), "q must be 4D"),
        ("weights", jnp.zeros((2, 32, h), jnp.float32), "weights shape"),
        ("k", jnp.zeros((2, 256, 128), jnp.float32), "k shape"),
        ("q_positions", jnp.zeros((2, 32), jnp.int32), "q_positions shape"),
        ("q_segment_ids", jnp.zeros((2, 32), jnp.int32), "q_segment_ids shape"),
        (
            "kv_segment_ids",
            jnp.zeros((1, 128), jnp.int32),
            "kv_segment_ids shape",
        ),
    ):
      bad = dict(inputs, **{name: bad_val})
      with self.assertRaisesRegex(ValueError, pattern):
        api.lightning_indexer_topk(
            bad["q"],
            bad["weights"],
            bad["k"],
            topk=8,
            q_positions=bad["q_positions"],
            q_segment_ids=bad["q_segment_ids"],
            kv_segment_ids=bad["kv_segment_ids"],
            q_chunk_size=32,
        )
    with self.assertRaisesRegex(ValueError, "weights shape"):
      api.lightning_indexer_topk(
          empty_inputs["q"],
          jnp.zeros((2, 0, h), jnp.float32),
          empty_inputs["k"],
          topk=8,
          q_positions=empty_inputs["q_positions"],
          q_segment_ids=empty_inputs["q_segment_ids"],
          kv_segment_ids=empty_inputs["kv_segment_ids"],
      )

  def test_invalid_implementation(self):
    inputs = _make_inputs(t=64, s=256)
    with self.assertRaisesRegex(ValueError, "empty sequence"):
      api.lightning_indexer_scores(**inputs, implementation=())
    with self.assertRaisesRegex(ValueError, "Unknown implementation"):
      api.lightning_indexer_scores(
          **inputs, implementation=("nonexistent", "xla")  # pyrefly: ignore[bad-argument-type]
      )

    def _unsupported(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("unsupported")

    with self.assertRaises(NotImplementedError):
      api.lightning_indexer_scores(**inputs, implementation=_unsupported)
    with self.assertRaisesRegex(ExceptionGroup, "All implementations failed"):
      api.lightning_indexer_scores(
          **inputs, implementation=(_unsupported, _unsupported)
      )

  def test_mosaic_falls_back_when_no_block_q_fits(self):
    inputs = _make_inputs(t=16, s=128, h=4096, dtype="bfloat16")
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores()
    with mock.patch.object(
        training_scores,
        "default_vmem_limit_bytes",
        return_value=training_scores.INTERPRET_VMEM_LIMIT_BYTES,
    ):
      ba = op.bind(inputs["q"], inputs["weights"], inputs["k"])
      with self.assertRaisesRegex(NotImplementedError, "No block_q fits"):
        _ = ba.heuristics_config
      actual = api.lightning_indexer_scores(
          **inputs, implementation=("mosaic", "xla")
      )
    expected = training_reference.indexer_scores(**inputs)
    np.testing.assert_array_equal(actual, expected)

  @parameterized.parameters(dict(t=0, d=128), dict(t=64, d=0))
  def test_empty_inputs_fall_back_to_xla(self, t, d):
    inputs = _make_inputs(t=t, s=256, d=d)
    actual = api.lightning_indexer_scores(
        **inputs, implementation=("mosaic", "xla")
    )
    expected = training_reference.indexer_scores(**inputs)
    np.testing.assert_array_equal(actual, expected)

  @parameterized.product(
      shape=((32, 128, 512), (64, 128, 512), (128, 128, 256), (32, 256, 512)),
      dtype=("float32", "bfloat16"),
  )
  def test_mosaic_heuristic_blocks_at_vmem_budget(self, shape, dtype):
    if not _on_tpu():
      self.skipTest("Mosaic only runs on TPU.")
    h, d, t = shape
    s = 1024
    inputs = _make_inputs(
        t=t, s=s, h=h, d=d, num_segments=2, seed=h + d, dtype=dtype
    )
    q, w, k = inputs.pop("q"), inputs.pop("weights"), inputs.pop("k")
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores()
    cfg = op.bind(q, w, k).heuristics_config
    has_extra_vmem = (
        training_scores.default_vmem_limit_bytes()
        > training_scores.INTERPRET_VMEM_LIMIT_BYTES
    )
    if dtype == "bfloat16" or (h, d) == (32, 128) or has_extra_vmem:
      expected_bq = t
    else:
      expected_bq = t // 2
    self.assertEqual((cfg.block_q, cfg.block_kv), (expected_bq, 512))
    ds = jax.random.normal(jax.random.key(6), (1, t, s), jnp.float32)

    def grads(impl):
      def loss(q, w, k):
        out = api.lightning_indexer_scores(
            q, w, k, mask_value=0.0, implementation=impl, **inputs
        )
        return jnp.sum(out * ds)

      return jax.grad(loss, argnums=(0, 1, 2))(q, w, k)

    tol = 1e-4 if dtype == "float32" else 2e-2
    for a, e in zip(grads("mosaic"), grads("xla")):
      a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
      scale = float(np.max(np.abs(e)))
      np.testing.assert_allclose(a, e, rtol=tol, atol=tol * scale)

  @parameterized.parameters("float32", "bfloat16")
  def test_mosaic_config(self, dtype):
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores()
    inputs = _make_inputs(t=128, s=1024, h=128, dtype=dtype)
    ba = op.bind(inputs["q"], inputs["weights"], inputs["k"])
    cfg = ba.heuristics_config
    self.assertEqual(128 % cfg.block_q, 0)
    self.assertEqual(1024 % cfg.block_kv, 0)
    self.assertGreaterEqual(cfg.block_q, training_scores.min_block_q(dtype))
    self.assertIsNotNone(cfg.vmem_limit_bytes)
    self.assertTrue(
        training_pallas_mosaic_tpu._fits_vmem(  # pylint: disable=protected-access
            inputs["q"],
            cfg.block_q,
            cfg.block_kv,
            cfg.vmem_limit_bytes,
            w=inputs["weights"],
        )
    )
    self.assertIn(cfg, op._get_autotuning_configs(ba))  # pylint: disable=protected-access
    self.assertIsInstance(op, training_base.LightningIndexerScores)

  def test_vjp_config_is_independent_of_fwd_config(self):
    cfg1 = training_pallas_mosaic_tpu.Config(block_q=32, block_kv=128)
    cfg2 = training_pallas_mosaic_tpu.Config(block_q=64, block_kv=256)
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
        config=cfg1
    )
    assert isinstance(
        op.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    self.assertEqual(op.config, cfg1)
    self.assertIsNone(op.vjp.config)

    replaced = op.replace(config=cfg2)
    assert isinstance(
        replaced.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    self.assertEqual(replaced.config, cfg2)
    self.assertIsNone(replaced.vjp.config)

    custom_vjp = (
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp(
            config=cfg1
        )
    )
    with_vjp = op.replace(config=cfg2, vjp=custom_vjp)
    assert isinstance(
        with_vjp.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    self.assertEqual(with_vjp.vjp.config, cfg1)

  @parameterized.parameters(float("-inf"), 0.0, -1e9)
  def test_bound_args_json_roundtrip_mask_value(self, mask_value):
    inputs = _make_inputs(t=64, s=128, h=32, seed=41)
    scores_op = (
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
            bypass_device_check=True
        )
    )
    ba = scores_op.bind(
        inputs["q"], inputs["weights"], inputs["k"], mask_value=mask_value
    )
    json_ba = ba.replace(op=scores_op.replace(vjp=None))
    rt = op_lib.BOUND_ARGS_ADAPTER.validate_json(
        op_lib.BOUND_ARGS_ADAPTER.dump_json(json_ba)
    )
    self.assertEqual(rt.arguments["mask_value"], mask_value)

    assert isinstance(
        scores_op.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    vjp_ba = scores_op.vjp.bind(**ba.vjp_arg_spec)
    vjp_rt = op_lib.BOUND_ARGS_ADAPTER.validate_json(
        op_lib.BOUND_ARGS_ADAPTER.dump_json(vjp_ba)
    )
    self.assertEqual(vjp_rt.arguments["mask_value"], mask_value)

  def test_zero_weights_gradients_nonzero_and_match(self):
    inputs = _make_inputs(t=64, s=128, h=8, num_segments=2, seed=11)
    q, k = inputs.pop("q"), inputs.pop("k")
    inputs.pop("weights")
    w = jnp.zeros((1, 64, 8), dtype=jnp.float32)
    ds = jnp.ones((1, 64, 128), dtype=jnp.float32)

    def ref_loss(q, w, k):
      out = training_reference.indexer_scores(q, w, k, mask_value=0.0, **inputs)
      return jnp.sum(out * ds)

    dq_ref, dw_ref, dk_ref = jax.grad(ref_loss, argnums=(0, 1, 2))(q, w, k)
    self.assertGreater(float(np.max(np.abs(dw_ref))), 0.0)
    for impl in self._implementations():
      with self.subTest(impl):

        def loss(q, w, k, impl=impl):
          out = api.lightning_indexer_scores(
              q, w, k, mask_value=0.0, implementation=impl, **inputs
          )
          return jnp.sum(out * ds)

        actual = jax.grad(loss, argnums=(0, 1, 2))(q, w, k)
        for a, e in zip(actual, (dq_ref, dw_ref, dk_ref), strict=True):
          np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4)

  def test_select_topk_ignores_nan_scores(self):
    scores = jnp.array(
        [
            [jnp.nan, 1.0, 5.0, jnp.nan, 3.0],
            [jnp.nan, -jnp.inf, jnp.nan, 2.0, -jnp.inf],
        ],
        dtype=jnp.float32,
    )
    idx = training_reference.select_topk(scores, 2)
    np.testing.assert_array_equal(idx, np.array([[2, 4], [3, -1]]))

  def test_multibatch_scores_grads_and_topk(self):
    inputs = _make_inputs(b=2, t=64, s=128, h=8, num_segments=2, seed=13)
    q, w, k = inputs.pop("q"), inputs.pop("weights"), inputs.pop("k")
    ds = jax.random.normal(jax.random.key(14), (2, 64, 128), jnp.float32)

    def ref_loss(q, w, k):
      out = training_reference.indexer_scores(q, w, k, mask_value=0.0, **inputs)
      return jnp.sum(out * ds)

    expected_grads = jax.grad(ref_loss, argnums=(0, 1, 2))(q, w, k)
    expected_scores = training_reference.indexer_scores(q, w, k, **inputs)
    expected_idx = training_reference.select_topk(expected_scores, 16)
    for impl in self._implementations():
      with self.subTest(impl):

        def loss(q, w, k, impl=impl):
          out = api.lightning_indexer_scores(
              q, w, k, mask_value=0.0, implementation=impl, **inputs
          )
          return jnp.sum(out * ds)

        for a, e in zip(
            jax.grad(loss, argnums=(0, 1, 2))(q, w, k),
            expected_grads,
            strict=True,
        ):
          np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4)
        idx, _ = api.lightning_indexer_topk(
            q, w, k, topk=16, q_chunk_size=32, implementation=impl, **inputs
        )
        np.testing.assert_array_equal(idx, expected_idx)

  def test_mixed_weights_dtype_sublane_alignment(self):
    inputs = _make_inputs(t=64, s=128, h=8, dtype="float32")
    inputs["weights"] = inputs["weights"].astype(jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError, "multiple of 16"):
      training_scores.scores_fwd(
          *inputs.values(),
          causal=True,
          mask_value=float("-inf"),
          block_q=8,
          block_kv=128,
          interpret=True,
      )

  def test_vjp_traced_side_inputs_and_nan_masked_cotangents(self):
    inputs = _make_inputs(t=64, s=128, h=32, num_segments=2, seed=21)
    q, w, k = inputs["q"], inputs["weights"], inputs["k"]
    qpos, qseg, kseg = (
        inputs["q_positions"],
        inputs["q_segment_ids"],
        inputs["kv_segment_ids"],
    )
    vis = training_reference.visibility_mask(qpos, qseg, kseg, causal=True)
    ds_clean = jax.random.normal(jax.random.key(22), (1, 64, 128), jnp.float32)
    ds_nan_masked = jnp.where(vis, ds_clean, jnp.nan)

    def ref(q_, w_, k_):
      return training_reference.indexer_scores(
          q_,
          w_,
          k_,
          q_positions=qpos,
          q_segment_ids=qseg,
          kv_segment_ids=kseg,
          mask_value=0.0,
      )

    _, ref_vjp = jax.vjp(ref, q, w, k)
    expected_grads = ref_vjp(jnp.where(vis, ds_clean, 0.0))

    for impl in self._implementations():
      with self.subTest(impl):

        def fn(q_, w_, k_, qpos_, qseg_, kseg_, impl=impl):
          return api.lightning_indexer_scores(
              q_,
              w_,
              k_,
              q_positions=qpos_,
              q_segment_ids=qseg_,
              kv_segment_ids=kseg_,
              implementation=impl,
          )

        scores, fn_vjp = jax.vjp(fn, q, w, k, qpos, qseg, kseg)
        self.assertTrue(
            np.all(np.isneginf(np.asarray(scores)[~np.asarray(vis)]))
        )
        dq, dw, dk, dqpos, dqseg, dkseg = fn_vjp(ds_nan_masked)
        for cot in (dqpos, dqseg, dkseg):
          self.assertEqual(cot.dtype, jax.dtypes.float0)
        for name, a, e in zip(("dq", "dw", "dk"), (dq, dw, dk), expected_grads):
          with self.subTest(name):
            self.assertTrue(np.all(np.isfinite(np.asarray(a))))
            np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4)

  def test_unsupported_dtype_falls_back_to_xla(self):
    inputs = _make_inputs(t=64, s=128, h=8, dtype="float16", seed=23)
    actual = api.lightning_indexer_scores(
        **inputs, implementation=("mosaic", "xla")
    )
    expected = training_reference.indexer_scores(**inputs)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

  def test_heuristics_config_respects_joint_vmem_bound(self):
    # `h=1, d=12288` at 48 MiB VMEM: `dq_vmem_bytes` allows `block_q=64`, while
    # `dk_vmem_bytes` rejects `128` and `64` at `block_kv=128`, leaving
    # `(32, 16, 8)`.
    q = jnp.zeros((1, 128, 1, 12288), jnp.float32)
    w = jnp.zeros((1, 128, 1), jnp.float32)
    vmem = training_scores.INTERPRET_VMEM_LIMIT_BYTES
    candidates = training_pallas_mosaic_tpu._block_q_candidates(q, w, vmem)  # pylint: disable=protected-access
    self.assertEqual(candidates, (32, 16, 8))
    for bq in candidates:
      self.assertTrue(
          training_pallas_mosaic_tpu._fits_vmem(q, bq, 128, vmem, w=w)  # pylint: disable=protected-access
      )

  def test_vjp_heuristics_respect_dout_dtype(self):
    q = jnp.zeros((1, 128, 1, 12288), jnp.float32)
    w = jnp.zeros((1, 128, 1), jnp.float32)
    bf16_dout = jnp.zeros((1, 128, 128), jnp.bfloat16)
    vmem = training_scores.INTERPRET_VMEM_LIMIT_BYTES
    self.assertEqual(
        training_pallas_mosaic_tpu._block_q_candidates(  # pylint: disable=protected-access
            q, w, vmem, dscores=bf16_dout
        ),
        (32, 16),
    )

    scores_op = (
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
            bypass_device_check=True
        )
    )
    assert isinstance(
        scores_op.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    inputs_24 = _make_inputs(t=24, s=128, h=32, dtype="float32", seed=45)
    vjp_spec_24 = scores_op.bind(
        inputs_24["q"], inputs_24["weights"], inputs_24["k"]
    ).vjp_arg_spec
    vjp_ba_24 = scores_op.vjp.bind(
        **(vjp_spec_24 | dict(dout=jnp.zeros((1, 24, 128), jnp.bfloat16)))
    )
    self.assertGreaterEqual(vjp_ba_24.heuristics_config.block_q, 16)

    inputs_64 = _make_inputs(t=64, s=128, h=32, dtype="float32", seed=46)
    vjp_spec_64 = scores_op.bind(
        inputs_64["q"], inputs_64["weights"], inputs_64["k"]
    ).vjp_arg_spec
    f32_ba = scores_op.vjp.bind(**vjp_spec_64)
    bf16_ba = scores_op.vjp.bind(
        **(vjp_spec_64 | dict(dout=jnp.zeros((1, 64, 128), jnp.bfloat16)))
    )
    f32_bqs = {c.block_q for c in scores_op.vjp._get_autotuning_configs(f32_ba)}  # pylint: disable=protected-access
    bf16_bqs = {
        c.block_q for c in scores_op.vjp._get_autotuning_configs(bf16_ba)  # pylint: disable=protected-access
    }
    self.assertIn(8, f32_bqs)
    self.assertNotIn(8, bf16_bqs)
    self.assertTrue(all(bq >= 16 for bq in bf16_bqs))

  def test_vjp_arg_spec_binding(self):
    inputs = _make_inputs(t=64, s=128, h=32, num_segments=2, seed=27)
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
        bypass_device_check=not _on_tpu()
    )
    ba = op.bind(
        inputs["q"],
        inputs["weights"],
        inputs["k"],
        q_positions=inputs["q_positions"],
        q_segment_ids=inputs["q_segment_ids"],
        kv_segment_ids=inputs["kv_segment_ids"],
    )
    assert isinstance(
        op.vjp,
        training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScoresVjp,
    )
    vjp_spec = ba.vjp_arg_spec
    vjp_ba = op.vjp.bind(**vjp_spec)
    self.assertEqual(vjp_ba.arguments["dout"].shape, (1, 64, 128))
    self.assertEqual(vjp_ba.heuristics_config, ba.heuristics_config)
    if _on_tpu():
      ds = jax.random.normal(jax.random.key(28), (1, 64, 128), jnp.float32)
      scores = op(**ba.arguments)
      grads = op.vjp(**(vjp_spec | dict(out=scores, dout=ds)))
      _, ref_vjp = jax.vjp(
          lambda q, w, k: training_reference.indexer_scores(
              q,
              w,
              k,
              q_positions=inputs["q_positions"],
              q_segment_ids=inputs["q_segment_ids"],
              kv_segment_ids=inputs["kv_segment_ids"],
              mask_value=0.0,
          ),
          inputs["q"],
          inputs["weights"],
          inputs["k"],
      )
      for name, expected in zip(("q", "weights", "k"), ref_vjp(ds)):
        with self.subTest(name):
          np.testing.assert_allclose(
              grads[name], expected, rtol=1e-4, atol=1e-4
          )

  @parameterized.parameters(ValueError("no TPU"), RuntimeError("no TPU"))
  def test_offline_xaot_get_tpu_info_fallback(self, exc):
    op = training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores(
        config=training_pallas_mosaic_tpu.Config(
            block_q=32, block_kv=128, vmem_limit_bytes=None
        ),
        bypass_device_check=True,
    )
    inputs = _make_inputs(t=64, s=128, h=32, seed=29)
    fake_tpu = mock.Mock(platform="tpu")
    fake_cpu = mock.Mock(platform="cpu")
    with (
        mock.patch.object(
            training_scores.pltpu, "get_tpu_info", side_effect=exc
        ),
        mock.patch.object(
            jax, "default_device", return_value=contextlib.nullcontext()
        ),
    ):
      self.assertEqual(
          training_scores.default_vmem_limit_bytes(),
          training_scores.INTERPRET_VMEM_LIMIT_BYTES,
      )
      self.assertTrue(op.supported_on(fake_tpu))
      self.assertFalse(op.supported_on(fake_cpu))
      out_shape = jax.eval_shape(
          op,
          inputs["q"],
          inputs["weights"],
          inputs["k"],
          q_positions=inputs["q_positions"],
          q_segment_ids=inputs["q_segment_ids"],
          kv_segment_ids=inputs["kv_segment_ids"],
      )
      self.assertEqual(out_shape.shape, (1, 64, 128))
      self.assertEqual(out_shape.dtype, jnp.float32)


if __name__ == "__main__":
  absltest.main()
