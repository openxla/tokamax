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

"""Tests for the SparseCore top-k kernel."""

import dataclasses
import itertools
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.topk import pallas_mosaic_tpu_kernel as sc_module
from tokamax._src.ops.topk import reference
from tokamax._src.ops.topk import test_base
from tokamax._src.ops.topk.pallas_mosaic_tpu_kernel import (
    LANES,
    MAX_SLICE_WORDS,
    _align_to,
    _pick_partition,
    sparsecore_topk,
)

N_SHORT = 10240  # --max-model-len 9216
N_128K = 133120  # --max-model-len 132096
N_1M = 1048576  # --max-model-len 1048576

SEED = 20260904


def _topk_n(max_model_len: int, page_size: int = 1024, bkv_p: int = 2) -> int:
  pages_per_seq = -(-max_model_len // page_size)
  return _align_to(pages_per_seq, bkv_p) * page_size // 128 * 128


def _reference_scores(
    scores: np.ndarray, k: int, row_lengths: np.ndarray
) -> np.ndarray:
  """Exact top-k scores per row, descending, -inf suffix-padded."""
  out = np.full((scores.shape[0], k), -np.inf, np.float32)
  for i in range(scores.shape[0]):
    row = scores[i, : int(row_lengths[i])]
    eligible = row[row > -np.inf]
    vals = np.sort(eligible)[::-1][:k]
    out[i, : vals.size] = vals
  return out


def _mismatch(
    scores: np.ndarray, idx: np.ndarray, k: int, row_lengths: np.ndarray
) -> str | None:
  """Returns None if idx is a valid exact top-k, else a failure reason."""
  b, n = scores.shape
  ref = _reference_scores(scores, k, row_lengths)
  got = np.full((b, k), -np.inf, np.float32)

  for i in range(b):
    sel = idx[i]
    live = sel[sel >= 0]
    n_live = live.size
    if not (np.all(idx[i, n_live:] < 0) and np.all(idx[i, :n_live] >= 0)):
      return f"row {i}: -1 padding is not a suffix"
    if n_live and live.max() >= n:
      return f"row {i}: index {live.max()} out of range for n={n}"
    if np.unique(live).size != n_live:
      return f"row {i}: duplicate indices"
    if n_live and live.max() >= 0:
      beyond = live[live >= int(row_lengths[i])]
      if beyond.size:
        return (
            f"row {i}: index {beyond[0]} at or beyond "
            f"row_length {int(row_lengths[i])}"
        )
    vals = np.sort(scores[i, live])[::-1] if n_live else np.zeros(0)
    got[i, : vals.size] = vals

  n_ref = np.isfinite(ref).sum(axis=1)
  n_got = np.isfinite(got).sum(axis=1)
  if not (n_ref == n_got).all():
    bad = int(np.flatnonzero(n_ref != n_got)[0])
    return (
        f"row {bad}: returned {n_got[bad]} valid entries, expected {n_ref[bad]}"
    )

  finite = np.isfinite(ref) & np.isfinite(got)
  if finite.any():
    diff = np.abs(ref[finite] - got[finite]).max()
    if diff != 0.0:
      return f"max score difference {diff!r}, expected exactly 0.0"
  return None


def _scores(kind: str, b: int, n: int, rng: np.random.Generator) -> np.ndarray:
  """Generates test score matrices."""
  if kind == "strict_desc":
    # Strictly descending negative values to exercise monotone_key on negative floats.
    return np.repeat(-np.arange(n, dtype=np.float32)[None, :], b, axis=0)
  if kind == "heavy_ties":
    # 17 distinct values across the row to force ties at partition boundaries.
    return rng.integers(0, 17, size=(b, n), dtype=np.int8).astype(np.float32)
  if kind in ("random", "relu0", "int"):
    return test_base.make_tied_scores(kind, b, n, rng, relu0_zero_prob=0.995)
  if kind == "all_neg_inf":
    return np.full((b, n), -np.inf, np.float32)
  raise ValueError(kind)


def _run(scores: np.ndarray, k: int, row_lengths: np.ndarray) -> np.ndarray:
  return np.asarray(
      jax.block_until_ready(
          sparsecore_topk(jnp.asarray(scores), k, jnp.asarray(row_lengths))
      )
  )


# (name, b, n, k, expected_p) covering single-stage (P=1) and two-stage paths.
SHAPES = (
    ("p1_b64_n10240", 64, N_SHORT, 2048, 1),
    ("p2_b16_n10240", 16, N_SHORT, 2048, 2),
    ("p8_b16_n133120", 16, N_128K, 2048, 8),
    ("p8_b64_n133120", 64, N_128K, 2048, 8),
    ("p8_b16_n133120_k512", 16, N_128K, 512, 8),
    ("p8_b1024_n133120", 1024, N_128K, 2048, 8),
)


class SparseCoreTopKTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest(
          "SparseCore TopK Pallas TPU kernel requires TPU v7 or newer."
      )

  def test_shape_derivation_matches_max_model_len(self):
    """The 128K shape is derived, not hardcoded, so a page-size change shows."""
    assert _topk_n(9216) == N_SHORT
    assert _topk_n(132096) == N_128K
    assert _topk_n(1048576, page_size=256) == N_1M

  @parameterized.parameters((64, 2048), (128, 2048))
  def test_exact_topk_1m_single_stage_partition(self, b, k):
    """Verifies exact execution at N=1M (direct P=16 on 512KB, stream on 256KB)."""
    sc = pltpu.get_tpu_info().sparse_core
    assert sc is not None
    max_slice_words, _ = sc_module._sc_slice_word_limits(k)
    if N_1M > sc.num_subcores * max_slice_words:
      assert (
          sc_module._pick_singlepass_stream_p(
              b,
              N_1M,
              k,
              ordered=False,
              return_scores=False,
              write_empty_rows=True,
          )
          is not None
      )
    else:
      p = _pick_partition(b, N_1M, k)
      assert p == 16, f"Expected p=16 for {b=} {k=} at N_1M, got {p=}"
      assert N_1M // p <= MAX_SLICE_WORDS
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, N_1M, rng)
    row_lengths = np.full(b, N_1M, np.int32)
    assert (
        _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None
    )

  @parameterized.named_parameters(*SHAPES)
  def test_partition_factor_is_what_these_tests_assume(
      self, b, n, k, expected_p
  ):
    """Verifies _pick_partition returns the expected partition factor P."""
    _, max_double_buf_words = sc_module._sc_slice_word_limits(k)
    if (
        max_double_buf_words < sc_module.MAX_DOUBLE_BUF_WORDS
        and n > max_double_buf_words
    ):
      p_min = sc_module._cdiv(n, max_double_buf_words)
      expected_p = max(expected_p, 1 << (p_min - 1).bit_length())
    assert _pick_partition(b, n, k) == expected_p

  @parameterized.named_parameters(
      (f"{name}_{kind}", b, n, k, kind)
      for name, b, n, k, _ in SHAPES
      for kind in ("strict_desc", "random", "heavy_ties")
  )
  def test_exact_topk_full_rows(self, b, n, k, kind):
    rng = np.random.default_rng(SEED)
    scores = _scores(kind, b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    assert (
        _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None
    )

  @parameterized.named_parameters(*SHAPES)
  def test_exact_topk_ragged_rows_straddle_partition_boundaries(
      self, b, n, k, expected_p
  ):
    """Verifies exact top-k when ragged row_lengths straddle partition boundaries."""
    n_p = n // expected_p
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, n, rng)
    edges = sorted({
        min(max(e, 0), n)
        for e in (
            0,
            1,
            LANES,
            k,
            n_p - 1,
            n_p,
            n_p + 1,
            2 * n_p,
            2 * n_p + 17,
            3 * n_p,
            n - 1,
            n,
        )
    })
    row_lengths = np.array([edges[i % len(edges)] for i in range(b)], np.int32)
    assert (
        _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None
    )

  @parameterized.named_parameters(
      (name, b, n, k) for name, b, n, k, _ in SHAPES
  )
  def test_all_neg_inf_rows_return_no_selection(self, b, n, k):
    """-inf is never eligible, so every output slot must be -1."""
    rng = np.random.default_rng(SEED)
    scores = _scores("all_neg_inf", b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    idx = _run(scores, k, row_lengths)
    assert (idx == -1).all(), f"expected all -1, got {np.unique(idx)[:8]}"
    assert _mismatch(scores, idx, k, row_lengths) is None

  def test_topk_concentrated_in_the_last_partition(self):
    """Verifies multi-partition top-k when all top-k elements sit in the tail."""
    b, n, k = 16, N_128K, 2048
    assert _pick_partition(b, n, k) >= 8
    rng = np.random.default_rng(SEED)
    scores = np.full((b, n), -1e30, np.float32)
    scores[:, -(k + 64) :] = rng.standard_normal((b, k + 64)).astype(np.float32)
    row_lengths = np.full(b, n, np.int32)
    assert (
        _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None
    )

  @parameterized.parameters("worst_index", "drop_one", "duplicate", "negative")
  def test_comparison_detects_a_wrong_index(self, corruption):
    """Verifies _mismatch rejects corrupted top-k outputs."""
    b, n, k = 16, N_128K, 2048
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    idx = _run(scores, k, row_lengths)
    assert _mismatch(scores, idx, k, row_lengths) is None, "baseline must pass"

    bad = idx.copy()
    if corruption == "worst_index":
      bad[0, 0] = int(np.argmin(scores[0, : int(row_lengths[0])]))
    elif corruption == "drop_one":
      bad[0, 0] = -1
    elif corruption == "duplicate":
      bad[0, 0] = int(bad[0, 1])
    elif corruption == "negative":
      bad[0, 0] = n + 5

    assert (
        _mismatch(scores, bad, k, row_lengths) is not None
    ), f"corruption {corruption!r} was not detected"

  @parameterized.parameters(
      (32, 2048, 256),  # single_stage
      (4, 8192, 256),  # two_stage
  )
  def test_return_scores(self, b: int, n: int, k: int):
    """Verifies return_scores=True returns matching scores and -inf for pad."""
    np.random.seed(800 + b + n + k)
    scores = np.random.randn(b, n).astype(np.float32)
    row_lengths = np.random.randint(k, n + 1, size=(b,), dtype=np.int32)

    actual_idxs, actual_scores_bits = sparsecore_topk(
        jnp.array(scores),
        k,
        row_lengths=jnp.array(row_lengths),
        return_scores=True,
    )
    assert _mismatch(scores, actual_idxs, k, row_lengths) is None

    actual_scores = np.asarray(
        jax.lax.bitcast_convert_type(actual_scores_bits, jnp.float32)
    )
    for r in range(b):
      for i in range(k):
        idx = int(actual_idxs[r, i])
        score_val = actual_scores[r, i]
        if idx >= 0:
          np.testing.assert_allclose(score_val, scores[r, idx], rtol=1e-5)
        else:
          assert score_val == -np.inf


# (name, b, n, k) covering P == 1 and P > 1, with and without candidate
# compaction, rows shorter than 3k, and n that is not a multiple of 16 * P.
ORDERED_SHAPES = (
    ("p1_b64_n32768", 64, 32768, 2048),
    ("p8_b16_n262144", 16, 262144, 2048),
    ("p8_b16_n133120_k512", 16, N_128K, 512),
    ("p16_b2_n65536", 2, 65536, 2048),
    ("p1_b64_n4096", 64, 4096, 2048),
    ("p2_b16_n5120", 16, 5120, 2048),
    ("p1_b32_n2048", 32, 2048, 2048),
    ("p2_b4_n40001", 4, 40001, 2048),
    ("p16_b2_n524296", 2, 524296, 2048),
)


def _run_ordered(
    scores: np.ndarray, k: int, row_lengths: np.ndarray | None = None, **kwargs
) -> np.ndarray:
  return np.asarray(
      sparsecore_topk(
          jnp.asarray(scores),
          k,
          None if row_lengths is None else jnp.asarray(row_lengths),
          ordered=True,
          **kwargs,
      )
  )


def _reference_ordered(
    scores: np.ndarray, k: int, row_lengths: np.ndarray
) -> np.ndarray:
  return np.asarray(
      reference.topk(
          jnp.asarray(scores), k, jnp.asarray(row_lengths), ordered=True
      )
  )


def _causal_row_lengths(
    b: int, n: int, k: int, rng: np.random.Generator
) -> np.ndarray:
  """Ascending row lengths with one row shorter than k and one full row."""
  row_lengths = np.sort(rng.integers(1, n + 1, size=b)).astype(np.int32)
  row_lengths[0] = k // 3
  row_lengths[-1] = n
  return row_lengths


class SparseCoreTopKOrderedTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest(
          "SparseCore TopK Pallas TPU kernel requires TPU v7 or newer."
      )

  @parameterized.named_parameters(
      (f"{name}_{kind}", b, n, k, kind)
      for (name, b, n, k), kind in itertools.product(
          ORDERED_SHAPES, ("random", "relu0", "int")
      )
  )
  def test_ordered_matches_reference(self, b, n, k, kind):
    sc = pltpu.get_tpu_info().sparse_core
    assert sc is not None
    max_slice_words, _ = sc_module._sc_slice_word_limits(k)
    if n > sc.num_subcores * max_slice_words:
      self.skipTest(f"{n=} exceeds direct SparseCore VMEM capacity.")
    rng = np.random.default_rng(SEED)
    scores = _scores(kind, b, n, rng)
    row_lengths = _causal_row_lengths(b, n, k, rng)
    want = _reference_ordered(scores, k, row_lengths)
    self.assertIsNone(_mismatch(scores, want, k, row_lengths))

    np.testing.assert_array_equal(_run_ordered(scores, k, row_lengths), want)
    # Masking with -inf selects the same columns as passing row lengths.
    visible = np.arange(n)[None, :] < row_lengths[:, None]
    masked = np.where(visible, scores, -np.inf).astype(np.float32)
    np.testing.assert_array_equal(_run_ordered(masked, k), want)

  @parameterized.parameters(
      (16, N_128K, 2048),  # P > 1
      (64, N_SHORT, 2048),  # P == 1
  )
  def test_ordered_signed_zeros_tie(self, b, n, k):
    rng = np.random.default_rng(SEED)
    scores = np.where(rng.random((b, n)) < 0.5, -0.0, 0.0).astype(np.float32)
    scores[:, :: n // (k // 2)] = 1.0
    row_lengths = np.full(b, n, np.int32)
    want = _reference_ordered(scores, k, row_lengths)

    idx, bits = sparsecore_topk(
        jnp.asarray(scores), k, ordered=True, return_scores=True
    )
    np.testing.assert_array_equal(idx, want)
    # The zeros come back as +0.0 whatever their sign was.
    np.testing.assert_array_equal(
        np.asarray(bits),
        np.take_along_axis(np.abs(scores), want, axis=1).view(np.int32),
    )

  def test_ordered_shape_reads_rows_in_row_major_order(self):
    b, n, k = 16, N_128K, 2048
    rng = np.random.default_rng(SEED)
    scores = _scores("relu0", b, n, rng)
    row_lengths = _causal_row_lengths(b, n, k, rng)
    want = _run_ordered(scores, k, row_lengths)
    for view in ((b, n // 128, 128), (b * n,), (b // 4, 4, n)):
      np.testing.assert_array_equal(
          _run_ordered(scores.reshape(view), k, row_lengths, shape=(b, n)),
          want,
      )

  def test_ordered_shape_unaligned_pads_non_2d_view(self):
    # b=3, n=1000 triggers both pad_b > 0 and pad_n > 0 on TPU7x (p=8,
    # groups_per_chip=4, slice_len=128), exercising words.reshape(b, n) inside
    # the padding branch on non-2D inputs.
    b, n, k = 3, 1000, 64
    rng = np.random.default_rng(SEED)
    scores = _scores("int", b, n, rng)
    row_lengths = _causal_row_lengths(b, n, k, rng)
    want = _reference_ordered(scores, k, row_lengths)
    for view in ((b, 10, 100), (b * n,)):
      with self.subTest(view=view):
        np.testing.assert_array_equal(
            _run_ordered(scores.reshape(view), k, row_lengths, shape=(b, n)),
            want,
        )

  def test_ordered_requires_writing_empty_rows(self):
    with self.assertRaisesRegex(ValueError, "write_empty_rows"):
      sparsecore_topk(
          jnp.zeros((32, 2048), jnp.float32),
          16,
          ordered=True,
          write_empty_rows=False,
      )

  def test_shape_must_hold_all_scores(self):
    with self.assertRaisesRegex(ValueError, "do not hold"):
      sparsecore_topk(jnp.zeros((32, 2048), jnp.float32), 16, shape=(32, 1024))


_VMEM_512K = 512 * 1024
_VMEM_256K = 256 * 1024

# (num_cores, num_subcores, vmem_bytes, b, n, k, expected_p)
GEOMETRIES = (
    (2, 16, _VMEM_512K, 64, N_SHORT, 2048, 1),
    (2, 16, _VMEM_512K, 16, N_SHORT, 2048, 2),
    (2, 16, _VMEM_512K, 16, N_128K, 2048, 8),
    (2, 16, _VMEM_256K, 16, N_128K, 2048, 16),
    (4, 16, _VMEM_512K, 16, N_SHORT, 2048, 4),
    (4, 16, _VMEM_512K, 128, N_1M, 2048, 16),
    (1, 16, _VMEM_512K, 16, N_SHORT, 2048, 1),
    (1, 4, _VMEM_512K, 1, N_SHORT, 2048, 4),
    (1, 4, _VMEM_512K, 64, N_128K, 2048, 4),
)


def _with_sc_geometry(
    num_cores: int,
    num_subcores: int,
    vmem_bytes: int,
    *,
    generation: int | None = None,
    num_lanes: int | None = None,
):
  info = pltpu.get_tpu_info()
  sc = info.sparse_core
  assert sc is not None
  return dataclasses.replace(
      info,
      generation=info.generation if generation is None else generation,
      sparse_core=dataclasses.replace(
          sc,
          num_cores=num_cores,
          num_subcores=num_subcores,
          vmem_capacity_bytes=vmem_bytes,
          num_lanes=sc.num_lanes if num_lanes is None else num_lanes,
      ),
  )


class SparseCoreGeometryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest(
          "SparseCore TopK Pallas TPU kernel requires TPU v7 or newer."
      )

  @parameterized.parameters(*GEOMETRIES)
  def test_partition_factor_follows_the_geometry(
      self, num_cores, num_subcores, vmem_bytes, b, n, k, expected_p
  ):
    fake_info = _with_sc_geometry(num_cores, num_subcores, vmem_bytes)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=fake_info, autospec=True
    ):
      p = _pick_partition(b, n, k)
    self.assertEqual(p, expected_p)

  @parameterized.parameters(
      (2, 16, _VMEM_512K, 16 * MAX_SLICE_WORDS + LANES),
      (2, 16, _VMEM_256K, 16 * (MAX_SLICE_WORDS // 2) + LANES),
      (1, 4, _VMEM_512K, 4 * MAX_SLICE_WORDS + LANES),
  )
  def test_rows_larger_than_a_sparsecore_are_not_implemented(
      self, num_cores, num_subcores, vmem_bytes, n
  ):
    fake_info = _with_sc_geometry(num_cores, num_subcores, vmem_bytes)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=fake_info, autospec=True
    ):
      with self.assertRaisesRegex(NotImplementedError, "does not fit"):
        _pick_partition(1, n, 2048)

  def test_input_validation_and_empty_batch(self):
    scores = jnp.zeros((2, 32), dtype=jnp.float32)
    bad_shape: Any = (2, 4, 4)
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      sparsecore_topk(scores, 16, shape=bad_shape)
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      sparsecore_topk(scores, 16, shape=(-2, -32))
    with self.assertRaisesRegex(ValueError, "must be >= k="):
      sparsecore_topk(scores[:, :8], 16)
    with self.assertRaisesRegex(ValueError, "row_lengths shape"):
      sparsecore_topk(scores, 16, row_lengths=jnp.array([32], dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "must be positive"):
      _pick_partition(0, 64, 16)

    empty_scores = jnp.empty((0, 64), dtype=jnp.float32)
    idx, bits = sparsecore_topk(
        empty_scores, 16, return_scores=True, ordered=True
    )
    self.assertEqual(idx.shape, (0, 16))
    self.assertEqual(bits.shape, (0, 16))

  @parameterized.named_parameters(
      ("one_core", 1, 16),
      ("half_the_subcores", 2, 8),
      ("one_core_quarter_of_the_subcores", 1, 4),
  )
  def test_topk_on_a_smaller_sparsecore(self, num_cores, num_subcores):
    """Runs the kernel on a SparseCore mesh smaller than the hardware one."""
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    assert sc is not None
    if sc.num_cores < num_cores or sc.num_subcores < num_subcores:
      self.skipTest(f"Needs {num_cores} x {num_subcores} subcores.")
    if (
        num_cores < sc.num_cores or num_subcores < sc.num_subcores
    ) and jax.__version_info__ < (0, 12, 1):
      self.skipTest(
          "Smaller SparseCore meshes with subcore barriers require JAX >="
          f" 0.12.1 (got {jax.__version__})."
      )
    smaller = dataclasses.replace(
        info,
        sparse_core=dataclasses.replace(
            sc, num_cores=num_cores, num_subcores=num_subcores
        ),
    )
    rng = np.random.default_rng(SEED)
    # P == 1 over several waves, P > 1 by choice, and P > 1 forced by n.
    for b, n, k in ((40, 4096, 256), (3, 16384, 256), (2, 131072, 256)):
      scores = _scores("int", b, n, rng)
      row_lengths = _causal_row_lengths(b, n, k, rng)
      # The unjitted function, so that no trace of another geometry is reused.
      with mock.patch.object(
          pltpu, "get_tpu_info", return_value=smaller, autospec=True
      ):
        # jax.jit attaches __wrapped__ at runtime.
        # pyrefly: ignore[missing-attribute]
        got = sc_module.sparsecore_topk.__wrapped__(
            jnp.asarray(scores), k, jnp.asarray(row_lengths), ordered=True
        )
      with self.subTest(b=b, n=n):
        np.testing.assert_array_equal(
            got, _reference_ordered(scores, k, row_lengths)
        )


TWO_STAGE = (16, N_128K, 2048)
SINGLE_STAGE = (64, N_SHORT, 2048)


def _stage_group_ids(b, n, k, **kwargs) -> list[int | None]:
  """Returns the scheduling_group_id received by each top-k kernel call."""
  seen: list[int | None] = []

  def _direct_stub(
      scores,
      k_,
      row_lengths,
      *,
      local_idxs=None,
      p=1,
      write_empty=True,
      return_scores=True,
      scheduling_group_id=None,
      **kwargs,
  ):
    del row_lengths, local_idxs, p, write_empty, kwargs
    seen.append(scheduling_group_id)
    out = jnp.zeros((scores.shape[0], k_), jnp.int32)
    return (out, out) if return_scores else out

  def _stream_stub(
      scores,
      k_,
      row_lengths,
      *,
      p=1,
      scheduling_group_id=None,
      **kwargs,
  ):
    del row_lengths, p, kwargs
    seen.append(scheduling_group_id)
    return jnp.zeros((scores.shape[0], k_), jnp.int32)

  with (
      mock.patch.object(sc_module, "_sc_topk_direct", _direct_stub),
      mock.patch.object(
          sc_module, "_sc_singlepass_stream_topk", _stream_stub
      ),
  ):
    sc_module.sparsecore_topk.__wrapped__(jnp.zeros((b, n), jnp.float32), k, **kwargs)  # pyrefly: ignore[missing-attribute]
  return seen


class SparseCoreTopKSchedulingGroupTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest(
          "SparseCore TopK Pallas TPU kernel requires TPU v7 or newer."
      )

  @parameterized.named_parameters(
      (
          "p8_both",
          TWO_STAGE,
          dict(scheduling_group_id=3, stage2_scheduling_group_id=4),
          [3],
      ),
      ("p8_stage1_only", TWO_STAGE, dict(scheduling_group_id=3), [3]),
      ("p8_stage2_only", TWO_STAGE, dict(stage2_scheduling_group_id=4), [None]),
      ("p8_neither", TWO_STAGE, {}, [None]),
      (
          "p1_both",
          SINGLE_STAGE,
          dict(scheduling_group_id=3, stage2_scheduling_group_id=4),
          [3],
      ),
      (
          "p1_stage2_only",
          SINGLE_STAGE,
          dict(stage2_scheduling_group_id=4),
          [None],
      ),
  )
  def test_each_stage_gets_the_group_id_it_was_given(
      self, shape, kwargs, expected
  ):
    b, n, k = shape
    if shape == TWO_STAGE:
      assert _pick_partition(b, n, k) >= 8
    else:
      assert _pick_partition(b, n, k) == 1
    assert _stage_group_ids(b, n, k, **kwargs) == expected

  def test_scheduling_group_ids_reach_the_lowered_hlo(self):
    """Verifies scheduling group IDs appear as frontend attributes in lowered HLO."""
    b, n, k = TWO_STAGE
    assert _pick_partition(b, n, k) >= 8
    scores = jnp.zeros((b, n), jnp.float32)
    row_lengths = jnp.full((b,), n, jnp.int32)

    def _text(**kwargs):
      return sparsecore_topk.lower(scores, k, row_lengths, **kwargs).as_text()

    both = _text(scheduling_group_id=3, stage2_scheduling_group_id=4)
    assert '_scheduling_group_id = "3"' in both

    # Nothing is annotated unless it was asked for.
    stage1_only = _text(scheduling_group_id=3)
    assert '_scheduling_group_id = "3"' in stage1_only
    assert "_scheduling_group_id" not in _text()

  @parameterized.parameters("random", "heavy_ties")
  def test_scheduling_group_ids_do_not_change_the_selection(self, kind):
    """A scheduling hint that changed the answer would be a correctness bug."""
    b, n, k = TWO_STAGE
    rng = np.random.default_rng(SEED)
    scores = _scores(kind, b, n, rng)
    row_lengths = np.full(b, n, np.int32)

    plain = _run(scores, k, row_lengths)
    grouped = np.asarray(
        jax.block_until_ready(
            sparsecore_topk(
                jnp.asarray(scores),
                k,
                jnp.asarray(row_lengths),
                scheduling_group_id=3,
                stage2_scheduling_group_id=4,
            )
        )
    )

    assert _mismatch(scores, grouped, k, row_lengths) is None
    # Indices may legitimately differ on ties, the selected scores may not.
    np.testing.assert_array_equal(
        np.sort(
            np.take_along_axis(scores, np.maximum(plain, 0), axis=1), axis=1
        ),
        np.sort(
            np.take_along_axis(scores, np.maximum(grouped, 0), axis=1), axis=1
        ),
    )


def _monotone_np(vals_f32: np.ndarray) -> np.ndarray:
  """Exact IEEE-754 bit-level monotone int32 ordering (+0.0 > -0.0)."""
  bits = np.asarray(vals_f32, dtype=np.float32).view(np.int32)
  mask = (bits >> 31) & np.int32(0x7FFFFFFF)
  return bits ^ mask


def _assert_bit_exact_topk(
    scores_f32: np.ndarray,
    row_lengths: np.ndarray,
    got_idxs: np.ndarray,
    k: int,
):
  """Asserts got_idxs matches bit-exact top-k over monotone float32 keys."""
  b, n = scores_f32.shape
  assert got_idxs.shape == (b, k), f"got shape {got_idxs.shape}, want {(b, k)}"
  assert got_idxs.dtype == np.int32, f"got dtype {got_idxs.dtype}, want int32"
  for r in range(b):
    rlen = min(int(row_lengths[r]), n)
    row = scores_f32[r, :rlen]
    valid_vals = row[row > -np.inf]
    exp_cnt = min(k, valid_vals.shape[0])
    got_row = got_idxs[r]
    got_valid = got_row[got_row >= 0]
    if exp_cnt < k:
      np.testing.assert_array_equal(got_row[exp_cnt:], -1)
    assert (
        got_valid.shape[0] == exp_cnt
    ), f"row {r}: got {got_valid.shape[0]} valid entries, expected {exp_cnt}"
    assert np.unique(got_valid).shape[0] == exp_cnt, f"row {r}: duplicate idxs"
    if exp_cnt:
      assert (
          got_valid.max() < rlen
      ), f"row {r}: index {got_valid.max()} >= row_length {rlen}"
      got_mono = np.sort(_monotone_np(row[got_valid]))[::-1]
      exp_mono = np.sort(_monotone_np(valid_vals))[::-1][:exp_cnt]
      np.testing.assert_array_equal(
          got_mono, exp_mono, err_msg=f"row {r}: bit-exact monotone mismatch"
      )


class SparseCoreSinglePassStreamTopKTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest(
          "SparseCore TopK Pallas TPU kernel requires TPU v7 or newer."
      )

  @parameterized.named_parameters(
      ("p1_b32_default", 32, 1, 8192, 6144),
      ("p1_b40_multiwave", 40, 1, 8192, 4096),
      ("p2_b16_singlewave", 16, 2, 8192, 6144),
      ("p2_b17_multiwave", 17, 2, 8192, 6144),
      ("p2_b31_multiwave", 31, 2, 8192, 6144),
  )
  def test_bit_exact_adversarial_edge_cases(self, b, p, tile_len, prune_thresh):
    rng = np.random.default_rng(SEED + b + p)
    n, k = 65536, 2048
    scores = rng.standard_normal((b, n)).astype(np.float32) * 5.0
    scores[0, :] = np.arange(n, dtype=np.float32)  # strictly increasing
    scores[1, :] = np.arange(n, 0, -1, dtype=np.float32)  # strictly decreasing
    scores[2, :] = 1.0  # all identical
    scores[3, : 3 * k] = 15.5  # heavy ties
    scores[4, :] = np.float32(-0.0)
    scores[4, -500:] = np.float32(+0.0)  # +0.0 at tail must beat -0.0
    scores[5, :] = 0.1
    scores[5, -k:] = np.linspace(10.0, 20.0, k, dtype=np.float32)  # tail sink
    scores[6, k // 2 :] = -np.inf
    scores[7, :] = -np.inf
    neg_sub = np.int32(-0x7FFFFFFF).view(np.float32)
    pos_sub = np.int32(1).view(np.float32)
    scores[8, :] = neg_sub
    scores[8, -300:] = np.float32(-0.0)
    scores[8, -200:] = np.float32(+0.0)
    scores[8, -100:] = pos_sub
    # Exact cand_cap saturation: prune_thresh winners in tile 0 followed by
    # strictly larger tile_len values in tile 1 hit prune_thresh + tile_len.
    scores[13, :] = -np.inf
    scores[13, :prune_thresh] = 1.0
    scores[13, tile_len : 2 * tile_len] = 2.0
    # Negative finite winners only (including -FLT_MAX).
    scores[14, :] = -np.arange(1, n + 1, dtype=np.float32)
    scores[14, -1] = np.finfo(np.float32).min
    # p=2 unaligned peer tail: k0 == 0 and k1 == 19 (all negative).
    half = n // 2
    scores[15, :] = -np.inf
    scores[15, half : half + 19] = np.linspace(-5.0, -1.0, 19, dtype=np.float32)

    lens = np.full((b,), n, dtype=np.int32)
    lens[9] = 0
    lens[10] = k // 2
    lens[11] = 12345
    lens[12] = tile_len + 13
    lens[14] = n + 500  # row_lengths > n must clamp to n
    if p == 2 and b > 16:
      # Short wave-1 rows ensure s == 1 finishes wave 1 rapidly, stressing
      # wave double-buffering across barrier between wave 0 and wave 1.
      lens[16:] = 4096
      lens[16] = 0

    got = np.asarray(
        jax.jit(
            lambda s, l: sc_module._sc_singlepass_stream_topk(
                s,
                k,
                l,
                p=p,
                tile_len=tile_len,
                prune_thresh=prune_thresh,
            )
        )(jnp.asarray(scores), jnp.asarray(lens))
    )
    _assert_bit_exact_topk(scores, lens, got, k)

  def test_p2_unaligned_peers_and_small_k(self):
    b, n, k = 16, 20005, 48  # n % 16 != 0 and padded_n > n
    slice_len = sc_module._cdiv(n, 32) * 16  # LANES * p = 32 -> half = 10016
    scores = np.full((b, n), -np.inf, dtype=np.float32)
    # Row 0: k0 % 16 != 0 (7) and k1 % 16 != 0 (9), total < k, all negative.
    scores[0, :7] = np.linspace(-20.0, -10.0, 7, dtype=np.float32)
    scores[0, slice_len : slice_len + 9] = np.linspace(
        -9.0, -1.0, 9, dtype=np.float32
    )
    # Row 1: k0 == 0, k1 == 11 (all negative; zero-pad must not leak).
    scores[1, slice_len : slice_len + 11] = np.linspace(
        -15.0, -5.0, 11, dtype=np.float32
    )
    # Row 2: k0 % 16 != 0 (21) and k1 == 0.
    scores[2, :21] = np.linspace(-30.0, -10.0, 21, dtype=np.float32)
    # Row 3: k0 == 35 and k1 == 29 (both unaligned, total > k -> merge radix).
    scores[3, :35] = np.linspace(-50.0, -16.0, 35, dtype=np.float32)
    scores[3, slice_len : slice_len + 29] = np.linspace(
        -40.0, -12.0, 29, dtype=np.float32
    )
    # Remaining rows: all negative finite scores across full unaligned n.
    scores[4:, :] = -np.arange(1, n + 1, dtype=np.float32)[None, :]

    lens = np.full((b,), n, dtype=np.int32)
    lens[4] = n + 100
    lens[5] = -5  # negative row_lengths must clip to 0
    got = np.asarray(
        jax.jit(
            lambda s, l: sc_module._sc_singlepass_stream_topk(s, k, l, p=2)
        )(jnp.asarray(scores), jnp.asarray(lens))
    )
    _assert_bit_exact_topk(scores, np.maximum(lens, 0), got, k)

  @parameterized.named_parameters(
      ("n16385_p2_b16", 16, 16385, 2048, 2),
      ("n16385_p2_b7_idle_tail", 7, 16385, 512, 2),
      ("n16385_p1_b33_idle_tail", 33, 16385, 2048, 1),
      ("n133120_p2_b16_nopad", 16, 133120, 2048, 2),
      ("n133120_p1_b33_nopad", 33, 133120, 2048, 1),
  )
  def test_unaligned_n_and_partial_wave(self, b, n, k, p):
    rng = np.random.default_rng(SEED + n + b + p)
    scores = rng.standard_normal((b, n)).astype(np.float32) * 3.0
    # Put clear winners in the partial final tile of both halves.
    scores[0, -17:] = np.linspace(50.0, 66.0, 17, dtype=np.float32)
    if p == 2:
      half = (sc_module._cdiv(n, 32) * 32) // 2
      scores[1, half - 17 : half] = np.linspace(
          50.0, 66.0, 17, dtype=np.float32
      )
    lens = np.full((b,), n, dtype=np.int32)
    lens[-1] = -3  # negative length must clip to 0

    fn = jax.jit(
        lambda s, l: sc_module._sc_singlepass_stream_topk(s, k, l, p=p)
    )
    if n % (16 * p) == 0:
      hlo = fn.lower(jnp.asarray(scores), jnp.asarray(lens)).as_text()
      # Only lengths_2d should be padded; scores must not emit a pad op.
      self.assertEqual(hlo.count("stablehlo.pad"), 1)
    got = np.asarray(fn(jnp.asarray(scores), jnp.asarray(lens)))
    _assert_bit_exact_topk(scores, np.maximum(lens, 0), got, k)

  def test_p2_multiwave_war_race(self):
    # Wave-0 winners all live in s == 1's half while wave-1 rows fit inside
    # s == 0's half, so s == 1 finishes wave 1 immediately.
    rng = np.random.default_rng(SEED + 1)
    sc = pltpu.get_tpu_info().sparse_core
    assert sc is not None
    groups_per_chip = sc.num_cores * (sc.num_subcores // 2)
    b = groups_per_chip + min(8, groups_per_chip)
    n, k = 20000, 2048
    half = (sc_module._cdiv(n, 32) * 32) // 2
    scores = np.full((b, n), 1.0, dtype=np.float32)
    scores[:groups_per_chip, half:] = 10.0 + rng.uniform(
        0.0, 1.0, size=(groups_per_chip, n - half)
    ).astype(np.float32)
    scores[groups_per_chip:, :8192] = (
        rng.standard_normal((b - groups_per_chip, 8192)).astype(np.float32)
        * 3.0
    )
    lens = np.array(
        [n] * groups_per_chip + [8192] * (b - groups_per_chip), dtype=np.int32
    )

    fn = jax.jit(
        lambda s, l: sc_module._sc_singlepass_stream_topk(s, k, l, p=2)
    )
    for _ in range(3):
      got = np.asarray(fn(jnp.asarray(scores), jnp.asarray(lens)))
      _assert_bit_exact_topk(scores, lens, got, k)

  def test_int32_bits_non_2d_padded_n_and_scheduling_group_id(self):
    rng = np.random.default_rng(SEED + 2)
    b, n, k = 33, 20003, 512  # padded_b > b, padded_n > n, n % 16 != 0
    scores = -np.abs(rng.standard_normal((b, n)).astype(np.float32)) - 0.5
    scores_i32 = scores.view(np.int32)
    lens = np.full((b,), n, dtype=np.int32)
    lens[0] = n + 77

    fn_with_gid = jax.jit(
        lambda s, l: sc_module._sc_singlepass_stream_topk(
            s, k, l, p=1, shape=(b, n), scheduling_group_id=7
        )
    )
    hlo_gid = fn_with_gid.lower(
        jnp.asarray(scores_i32.reshape(-1)), jnp.asarray(lens)
    ).as_text()
    self.assertIn('_scheduling_group_id = "7"', hlo_gid)

    fn_no_gid = jax.jit(
        lambda s, l: sc_module._sc_singlepass_stream_topk(
            s, k, l, p=1, shape=(b, n), scheduling_group_id=None
        )
    )
    hlo_no_gid = fn_no_gid.lower(
        jnp.asarray(scores_i32.reshape(-1)), jnp.asarray(lens)
    ).as_text()
    self.assertNotIn("_scheduling_group_id", hlo_no_gid)

    got = np.asarray(
        fn_with_gid(jnp.asarray(scores_i32.reshape(-1)), jnp.asarray(lens))
    )
    _assert_bit_exact_topk(scores, lens, got, k)

  def test_streaming_validation_errors(self):
    s = jnp.zeros((16, 16384), jnp.float32)
    l = jnp.full((16,), 16384, jnp.int32)
    with self.assertRaisesRegex(ValueError, "Expected p in"):
      sc_module._sc_singlepass_stream_topk(s, 512, l, p=4)
    with self.assertRaisesRegex(ValueError, "tile_len"):
      sc_module._sc_singlepass_stream_topk(s, 512, l, p=1, tile_len=100)
    with self.assertRaisesRegex(ValueError, "prune_thresh"):
      sc_module._sc_singlepass_stream_topk(s, 512, l, p=1, prune_thresh=256)

  @parameterized.named_parameters(
      ("gen7_256k_disabled", 7, _VMEM_256K, 16, 16, 32, 65536, 2048, {}, None),
      ("gen8_512k_disabled", 8, _VMEM_512K, 16, 16, 32, 65536, 2048, {}, None),
      ("gen8_128k_too_small", 8, 128 * 1024, 16, 16, 32, 65536, 2048, {}, None),
      ("gen8_8lanes_disabled", 8, _VMEM_256K, 16, 8, 32, 65536, 2048, {}, None),
      ("gen8_256k_p1_b32", 8, _VMEM_256K, 16, 16, 32, 65536, 2048, {}, 1),
      ("gen8_256k_p1_b17", 8, _VMEM_256K, 16, 16, 17, 65536, 2048, {}, 1),
      ("gen8_256k_p2_b16", 8, _VMEM_256K, 16, 16, 16, 65536, 2048, {}, 2),
      (
          "gen8_256k_b15_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          15,
          65536,
          2048,
          {},
          None,
      ),
      ("gen8_256k_b4_n1m_p2", 8, _VMEM_256K, 16, 16, 4, 1048576, 1024, {}, 2),
      (
          "gen8_256k_odd_subcores_p1",
          8,
          _VMEM_256K,
          3,
          16,
          3,
          65536,
          2048,
          {},
          1,
      ),
      (
          "gen8_256k_n32768_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          32,
          32768,
          2048,
          {},
          None,
      ),
      ("gen8_256k_n32769_p1", 8, _VMEM_256K, 16, 16, 32, 32769, 2048, {}, 1),
      (
          "gen8_256k_k2064_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          32,
          65536,
          2064,
          {},
          None,
      ),
      (
          "gen8_256k_ordered_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          32,
          65536,
          2048,
          dict(ordered=True),
          None,
      ),
      (
          "gen8_256k_return_scores_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          32,
          65536,
          2048,
          dict(return_scores=True),
          None,
      ),
      (
          "gen8_256k_no_write_empty_disabled",
          8,
          _VMEM_256K,
          16,
          16,
          32,
          65536,
          2048,
          dict(write_empty_rows=False),
          None,
      ),
  )
  def test_dispatch_gate(
      self,
      generation,
      vmem_bytes,
      num_subcores,
      num_lanes,
      b,
      n,
      k,
      kwargs,
      expected,
  ):
    fake_info = _with_sc_geometry(
        2,
        num_subcores,
        vmem_bytes,
        generation=generation,
        num_lanes=num_lanes,
    )
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=fake_info, autospec=True
    ):
      got = sc_module._pick_singlepass_stream_p(
          b,
          n,
          k,
          ordered=kwargs.get("ordered", False),
          return_scores=kwargs.get("return_scores", False),
          write_empty_rows=kwargs.get("write_empty_rows", True),
      )
    self.assertEqual(got, expected)

  def test_dispatch_gate_no_sparsecore(self):
    fake_info = dataclasses.replace(pltpu.get_tpu_info(), sparse_core=None)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=fake_info, autospec=True
    ):
      self.assertIsNone(
          sc_module._pick_singlepass_stream_p(
              32,
              65536,
              2048,
              ordered=False,
              return_scores=False,
              write_empty_rows=True,
          )
      )

  @parameterized.parameters((16, 2), (17, 1), (32, 1))
  def test_sparsecore_topk_end_to_end_streaming_shapes(self, b, expected_p):
    rng = np.random.default_rng(SEED + 100 + b)
    n, k = 65536, 2048
    scores = rng.standard_normal((b, n)).astype(np.float32) * 5.0
    scores[0, :] = np.arange(n, dtype=np.float32)
    scores[1, :] = np.float32(-0.0)
    scores[1, -500:] = np.float32(+0.0)
    lens = np.full((b,), n, dtype=np.int32)
    if b > 16:
      lens[16:] = 4096
      lens[16] = 0

    fake_info = _with_sc_geometry(2, 16, _VMEM_256K, generation=8)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=fake_info, autospec=True
    ):
      fn = jax.jit(
          lambda s, l: sc_module.sparsecore_topk.__wrapped__(  # pyrefly: ignore[missing-attribute]
              s, k, l
          )
      )
      hlo = fn.lower(jnp.asarray(scores), jnp.asarray(lens)).as_text()
      self.assertIn(f"sc_topk_sp_b{b}_n{n}_k{k}_p{expected_p}", hlo)
      got = np.asarray(fn(jnp.asarray(scores), jnp.asarray(lens)))
    _assert_bit_exact_topk(scores, lens, got, k)


if __name__ == "__main__":
  absltest.main()
