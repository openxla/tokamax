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
    """Verifies single-stage P=16 VMEM_SHARED execution at N=1M (64K slices)."""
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
    """Verifies two-stage top-k when all top-k elements sit in the final slice."""
    b, n, k, p = 16, N_128K, 2048, 8
    assert _pick_partition(b, n, k) == p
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


def _with_sc_geometry(num_cores: int, num_subcores: int, vmem_bytes: int):
  info = pltpu.get_tpu_info()
  sc = info.sparse_core
  assert sc is not None
  return dataclasses.replace(
      info,
      sparse_core=dataclasses.replace(
          sc,
          num_cores=num_cores,
          num_subcores=num_subcores,
          vmem_capacity_bytes=vmem_bytes,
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
  """Returns the scheduling_group_id received by each _sc_topk_direct call."""
  seen: list[int | None] = []

  def _stub(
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

  with mock.patch.object(sc_module, "_sc_topk_direct", _stub):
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
    assert _pick_partition(b, n, k) == (8 if shape == TWO_STAGE else 1)
    assert _stage_group_ids(b, n, k, **kwargs) == expected

  def test_scheduling_group_ids_reach_the_lowered_hlo(self):
    """Verifies scheduling group IDs appear as frontend attributes in lowered HLO."""
    b, n, k = TWO_STAGE
    assert _pick_partition(b, n, k) == 8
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


if __name__ == "__main__":
  absltest.main()
