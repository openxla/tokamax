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
"""Tests for base TopK operator."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.topk import base
from tokamax._src.ops.topk import reference
from tokamax._src.ops.topk import test_base


class BaseTopKTest(test_base.TopKTestBase):

  def __init__(self, *args):
    super().__init__(*args, topk_fn=base.TopK())

  def test_known_values(self):
    op = base.TopK()
    scores = jnp.array(
        [[3.0, 1.0, 4.0, 2.0], [5.0, -jnp.inf, 2.0, 6.0]], dtype=jnp.float32
    )
    row_lengths = jnp.array([4, 3], dtype=jnp.int32)
    indices, scores_bits = op(
        scores, 3, row_lengths=row_lengths, return_scores=True
    )
    np.testing.assert_array_equal(
        indices, np.array([[2, 0, 3], [0, 2, -1]], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        jax.lax.bitcast_convert_type(scores_bits, jnp.float32),
        np.array([[4.0, 3.0, 2.0], [5.0, 2.0, -np.inf]], dtype=np.float32),
    )

  def test_known_values_ordered(self):
    op = base.TopK()
    scores = jnp.array(
        [
            [1.0, 3.0, 3.0, 3.0, 0.0, 5.0],
            [2.0, 2.0, -jnp.inf, 2.0, 2.0, 2.0],
            [-0.0, 0.0, -1.0, 0.0, -0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    row_lengths = jnp.array([6, 4, 6], dtype=jnp.int32)
    indices, scores_bits = op(
        scores, 4, row_lengths=row_lengths, return_scores=True, ordered=True
    )
    np.testing.assert_array_equal(
        indices,
        np.array([[1, 2, 3, 5], [0, 1, 3, -1], [0, 1, 3, 4]], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        scores_bits,
        np.array(
            [[3.0, 3.0, 3.0, 5.0], [2.0, 2.0, 2.0, -np.inf], [0.0] * 4],
            dtype=np.float32,
        ).view(np.int32),
    )

  @parameterized.parameters(1, 8, 21, 22, 24, 25, 32, 48, 63, 64)
  def test_ordered_ties_keep_lowest_columns_for_any_k(self, k):
    op = base.TopK()
    n = 64
    scores = jnp.zeros((1, n), dtype=jnp.float32)
    # Includes n < 3k, where lax.top_k alone may keep other columns of a tie.
    indices = op(scores, k, ordered=True)
    np.testing.assert_array_equal(indices, np.arange(k)[None, :])

  def test_bind_validation(self):
    op = base.TopK()
    scores = jnp.zeros((2, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "k must be positive"):
      op.bind(scores, 0)
    with self.assertRaisesRegex(ValueError, "must be >= k"):
      op.bind(scores, 5)
    with self.assertRaisesRegex(ValueError, "must be 2D"):
      op.bind(scores.reshape(2, 2, 2), 2)
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      op.bind(scores, 2, shape=(2, 8))
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      op.bind(scores, 2, shape=(-2, -4))
    with self.assertRaisesRegex(ValueError, "must be >= k"):
      op.bind(scores, 5, shape=(2, 4))
    op.bind(scores.reshape(2, 2, 2), 2, shape=(2, 4))

    bad_shape: Any = (2, 2, 2)
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      reference.topk(scores, 2, shape=bad_shape)
    with self.assertRaisesRegex(ValueError, "do not hold shape="):
      reference.topk(scores, 2, shape=(-2, -4))


if __name__ == "__main__":
  absltest.main()
