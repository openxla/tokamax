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
"""Shared correctness tests for TopK implementations."""

import itertools

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.topk import base


def assert_topk_matches_reference(
    scores: np.ndarray,
    actual_indices: np.ndarray | jax.Array,
    k: int,
    row_lengths: np.ndarray | None = None,
    actual_scores_bits: np.ndarray | jax.Array | None = None,
) -> None:
  """Verifies that reference output matches base.TopK output."""
  b, n = scores.shape
  idx = np.asarray(actual_indices, dtype=np.int32)
  assert idx.shape == (b, k), f"Expected shape {(b, k)}, got {idx.shape}"

  if row_lengths is None:
    eff_lengths = np.full((b,), n, dtype=np.int32)
  else:
    eff_lengths = np.asarray(row_lengths, dtype=np.int32)

  base_op = base.TopK()
  ref_indices, ref_scores_bits = base_op(
      jnp.asarray(scores, dtype=jnp.float32),
      k,
      None if row_lengths is None else jnp.asarray(eff_lengths),
      return_scores=True,
  )
  ref_idx = np.asarray(ref_indices, dtype=np.int32)
  ref_scores = np.asarray(
      jax.lax.bitcast_convert_type(ref_scores_bits, jnp.float32)
  )

  for i in range(b):
    sel = idx[i]
    live = sel[sel >= 0]
    n_live = live.size
    assert np.all(sel[:n_live] >= 0) and np.all(
        sel[n_live:] == -1
    ), f"row {i}: -1 padding is not a suffix: {sel}"
    if n_live:
      assert live.max() < int(
          eff_lengths[i]
      ), f"row {i}: index {live.max()} >= row_length {int(eff_lengths[i])}"
      assert (
          np.unique(live).size == n_live
      ), f"row {i}: duplicate indices in {live}"

    ref_live = ref_idx[i][ref_idx[i] >= 0]
    assert (
        n_live == ref_live.size
    ), f"row {i}: got {n_live} valid indices, expected {ref_live.size}"
    if n_live:
      got_vals = np.sort(scores[i, live])[::-1]
      want_vals = ref_scores[i, :n_live]
      np.testing.assert_array_equal(got_vals, want_vals)

  if actual_scores_bits is not None:
    got_scores = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray(actual_scores_bits, dtype=jnp.int32), jnp.float32
        )
    )
    assert got_scores.shape == (b, k)
    for i in range(b):
      for j in range(k):
        col = int(idx[i, j])
        if col >= 0:
          assert got_scores[i, j] == scores[i, col]
        else:
          assert got_scores[i, j] == -np.inf


def ordered_topk_oracle(
    scores: np.ndarray, k: int, row_lengths: np.ndarray | None = None
) -> np.ndarray:
  """NumPy top-k per row: ascending columns, lowest on ties, -1 padded."""
  b, n = scores.shape
  out = np.full((b, k), -1, np.int32)
  for i in range(b):
    row = scores[i, : n if row_lengths is None else int(row_lengths[i])]
    cols = np.flatnonzero(row > -np.inf)
    # A stable sort by descending score keeps the lowest columns among ties.
    top = cols[np.argsort(-row[cols], kind="stable")[:k]]
    out[i, : top.size] = np.sort(top)
  return out


def make_tied_scores(
    kind: str,
    b: int,
    n: int,
    rng: np.random.Generator,
    *,
    relu0_zero_prob: float = 0.9,
) -> np.ndarray:
  """Scores whose k-th value is usually tied."""
  values = rng.standard_normal((b, n), dtype=np.float32)
  if kind == "random":
    return values
  if kind == "relu0":
    # Mostly zeros, as after a ReLU.
    return np.where(
        rng.random((b, n)) < relu0_zero_prob, np.float32(0), np.abs(values)
    )
  if kind == "int":
    # A few integer values; adding 0.0 turns -0.0 into +0.0.
    return np.round(values * 2) + 0.0
  raise ValueError(kind)


# (name, b, n, k) covering both partition regimes of the SparseCore kernel,
# rows shorter than 3k, and n that is not a multiple of the slice width.
_ORDERED_SHAPES = (
    ("single_stage_b32_n2048_k256", 32, 2048, 256),
    ("two_stage_b4_n8192_k256", 4, 8192, 256),
    ("short_b16_n640_k256", 16, 640, 256),
    ("all_b8_n256_k256", 8, 256, 256),
    ("odd_b4_n40001_k256", 4, 40001, 256),
)


class TopKTestBase(parameterized.TestCase):
  """Correctness suite shared by all TopK implementations."""

  def __init__(self, *args, topk_fn):
    super().__init__(*args)
    self._topk_fn = topk_fn

  @parameterized.named_parameters(
      dict(testcase_name="single_stage_b32_n2048_k16", b=32, n=2048, k=16),
      dict(testcase_name="single_stage_b32_n2048_k256", b=32, n=2048, k=256),
      dict(testcase_name="two_stage_b4_n8192_k256", b=4, n=8192, k=256),
      dict(testcase_name="two_stage_b16_n10240_k512", b=16, n=10240, k=512),
  )
  def test_topk_full_rows(self, b: int, n: int, k: int):
    rng = np.random.default_rng(42 + b + n + k)
    scores = rng.standard_normal((b, n), dtype=np.float32)
    actual = self._topk_fn(jnp.asarray(scores), k)
    assert_topk_matches_reference(scores, actual, k)

  @parameterized.named_parameters(
      dict(testcase_name="single_stage_ragged", b=32, n=2048, k=64),
      dict(testcase_name="two_stage_ragged", b=4, n=8192, k=64),
  )
  def test_topk_ragged_row_lengths(self, b: int, n: int, k: int):
    rng = np.random.default_rng(100 + b + n + k)
    scores = rng.standard_normal((b, n), dtype=np.float32)
    # Include empty rows (0), partial rows (< k), and longer rows.
    row_lengths = np.array(
        [0, k // 2, k, n // 2] + list(rng.integers(0, n + 1, size=(b - 4,))),
        dtype=np.int32,
    )
    actual = self._topk_fn(
        jnp.asarray(scores), k, row_lengths=jnp.asarray(row_lengths)
    )
    assert_topk_matches_reference(scores, actual, k, row_lengths=row_lengths)

  def test_topk_neg_inf_and_ties(self):
    b, n, k = 16, 2048, 32
    rng = np.random.default_rng(7)
    scores = rng.integers(-5, 5, size=(b, n), dtype=np.int8).astype(np.float32)
    scores[0, :] = -np.inf
    scores[1, 10:] = -np.inf
    actual = self._topk_fn(jnp.asarray(scores), k)
    assert_topk_matches_reference(scores, actual, k)

  @parameterized.parameters(
      (32, 2048, 64),
      (4, 8192, 64),
  )
  def test_topk_return_scores(self, b: int, n: int, k: int):
    rng = np.random.default_rng(200 + b + n + k)
    scores = rng.standard_normal((b, n), dtype=np.float32)
    row_lengths = rng.integers(k // 2, n + 1, size=(b,), dtype=np.int32)
    actual_idx, actual_scores_bits = self._topk_fn(
        jnp.asarray(scores),
        k,
        row_lengths=jnp.asarray(row_lengths),
        return_scores=True,
    )
    assert_topk_matches_reference(
        scores,
        actual_idx,
        k,
        row_lengths=row_lengths,
        actual_scores_bits=actual_scores_bits,
    )

  def test_topk_int32_bitcast_scores(self):
    b, n, k = 16, 2048, 32
    rng = np.random.default_rng(99)
    scores = rng.standard_normal((b, n), dtype=np.float32)
    scores_i32 = jax.lax.bitcast_convert_type(jnp.asarray(scores), jnp.int32)
    actual = self._topk_fn(scores_i32, k)
    assert_topk_matches_reference(scores, actual, k)

  @parameterized.named_parameters(
      (f"{name}_{kind}", b, n, k, kind)
      for (name, b, n, k), kind in itertools.product(
          _ORDERED_SHAPES, ("random", "relu0", "int")
      )
  )
  def test_topk_ordered(self, b: int, n: int, k: int, kind: str):
    """Checks every output position against the NumPy oracle."""
    rng = np.random.default_rng(300 + b + n + k)
    scores = make_tied_scores(kind, b, n, rng)
    # Include empty rows (0), partial rows (< k), and full rows.
    row_lengths = np.array(
        [0, k // 2, k, n] + list(rng.integers(0, n + 1, size=(b - 4,))),
        dtype=np.int32,
    )
    actual_idx, actual_scores_bits = self._topk_fn(
        jnp.asarray(scores),
        k,
        row_lengths=jnp.asarray(row_lengths),
        return_scores=True,
        ordered=True,
    )
    np.testing.assert_array_equal(
        actual_idx, ordered_topk_oracle(scores, k, row_lengths)
    )
    assert_topk_matches_reference(
        scores,
        actual_idx,
        k,
        row_lengths=row_lengths,
        actual_scores_bits=actual_scores_bits,
    )

  def test_topk_ordered_signed_zeros_tie(self):
    b, n, k = 16, 2048, 64
    rng = np.random.default_rng(11)
    scores = np.where(rng.random((b, n)) < 0.5, -0.0, 0.0).astype(np.float32)
    scores[:, ::97] = 1.0
    actual_idx, actual_scores_bits = self._topk_fn(
        jnp.asarray(scores), k, return_scores=True, ordered=True
    )
    want_idx = ordered_topk_oracle(scores, k)
    np.testing.assert_array_equal(actual_idx, want_idx)
    # The zeros come back as +0.0 whatever their sign was.
    np.testing.assert_array_equal(
        np.asarray(actual_scores_bits),
        np.take_along_axis(np.abs(scores), want_idx, axis=1).view(np.int32),
    )

  @parameterized.parameters(False, True)
  def test_topk_shape(self, ordered: bool):
    b, n, k = 16, 4096, 64
    rng = np.random.default_rng(13)
    scores = make_tied_scores("int", b, n, rng)
    for view in ((b, n // 128, 128), (b * n,)):
      actual = self._topk_fn(
          jnp.asarray(scores.reshape(view)), k, ordered=ordered, shape=(b, n)
      )
      assert_topk_matches_reference(scores, actual, k)
      if ordered:
        np.testing.assert_array_equal(actual, ordered_topk_oracle(scores, k))
