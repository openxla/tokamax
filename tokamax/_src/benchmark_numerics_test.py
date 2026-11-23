# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmark_numerics
from tokamax._src import numerics


class BenchmarkNumericsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('bf16_one_ulp', jnp.bfloat16, [1.0, 2.0], [1.0078125, 2.015625], 1.0),
      ('bf16_divergent', jnp.bfloat16, [1.0, 2.0], [1.5, 2.5], 0.0),
      ('fp8_one_ulp', jnp.float8_e4m3fn, [1.0, 2.0], [1.125, 2.25], 1.0),
      ('fp8_divergent', jnp.float8_e4m3fn, [1.0, 2.0], [1.5, 3.0], 0.0),
      ('int32_exact', jnp.int32, [100_000, 100_000], [100_001, 100_000], 0.5),
      ('f32_close', jnp.float32, [1.0, 2.0], [1.0 + 1e-6, 2.0 + 1e-6], 1.0),
      ('f32_far', jnp.float32, [1.0, 2.0], [1.0 + 1e-4, 2.0 + 1e-4], 0.0),
  )
  def test_percent_close_uses_dtype_tolerances(
      self, dtype, expected, actual, expected_percent_close
  ):
    metrics = benchmark_numerics.numerics_metrics(
        jnp.array(actual, dtype=dtype), jnp.array(expected, dtype=dtype)
    )
    self.assertEqual(metrics['percent_close'], expected_percent_close)
    self.assertFalse(metrics['has_nan'])

  def test_unknown_dtype_uses_default_tolerances(self):
    self.assertEqual(
        benchmark_numerics.tolerances('complex64'),
        (benchmark_numerics.DEFAULT_RTOL, benchmark_numerics.DEFAULT_ATOL),
    )

  def test_without_reference_only_reports_nans(self):
    metrics = benchmark_numerics.numerics_metrics(jnp.array([1.0, jnp.nan]))
    self.assertEqual(metrics, {'has_nan': True})

  def test_compares_first_element_of_tuple_outputs(self):
    reference = (jnp.array([1.0, 2.0]), jnp.array([0.0]))
    output = (jnp.array([1.0, 3.0]), jnp.array([100.0]))
    metrics = benchmark_numerics.numerics_metrics(output, reference)
    self.assertEqual(metrics['percent_close'], 0.5)
    self.assertEqual(metrics['max_absolute_diff'], 1.0)
    self.assertEqual(metrics['l2_diff_max'], 1.0)

  def test_reduces_over_leaves(self):
    reference = {'a': jnp.array([1.0, 2.0]), 'b': jnp.array([0.0, 0.0])}
    output = {'a': jnp.array([1.0, 2.0]), 'b': jnp.array([3.0, 4.0])}
    metrics = benchmark_numerics.numerics_metrics(output, reference)
    self.assertEqual(metrics['percent_close'], 1.0)
    self.assertEqual(metrics['max_absolute_diff'], 4.0)
    self.assertEqual(metrics['max_absolute_diff_values'], (0.0, 4.0))
    self.assertEqual(metrics['l2_diff_max'], 5.0)
    self.assertEqual(metrics['l2_diff_rss'], 5.0)

  @parameterized.named_parameters(
      ('random', None),
      ('nan', 30),
  )
  def test_chunked_diff_summary_matches_unchunked(self, nan_index):
    rng = np.random.default_rng(0)
    expected = rng.normal(size=(5, 10)).astype(np.float32)
    actual = expected + rng.normal(scale=1e-5, size=(5, 10)).astype(np.float32)
    # A tie for the largest difference in two chunks: the first one is used.
    actual[0, 3], actual[2, 0] = expected[0, 3] + 1, expected[2, 0] + 1
    if nan_index is not None:
      actual.reshape(-1)[nan_index] = np.nan
    rtol, atol = benchmark_numerics.tolerances('float32')
    unchunked = numerics.array_diff_summary(
        expected, actual, rtol=rtol, atol=atol
    )

    with mock.patch.object(benchmark_numerics, '_CHUNK_ELEMENTS', 7):
      chunked = benchmark_numerics.diff_summary(
          jnp.asarray(expected), jnp.asarray(actual)
      )

    np.testing.assert_equal(
        chunked.max_absolute_diff_values, unchunked.max_absolute_diff_values
    )
    self.assertEqual(chunked.percent_close, unchunked.percent_close)
    self.assertEqual(chunked.allclose, unchunked.allclose)
    np.testing.assert_allclose(chunked.l2_diff, unchunked.l2_diff, rtol=1e-12)

  def test_chunked_diff_summary_checks_shapes(self):
    with mock.patch.object(benchmark_numerics, '_CHUNK_ELEMENTS', 2):
      with self.assertRaisesRegex(ValueError, 'same shape'):
        benchmark_numerics.diff_summary(np.zeros((2, 3)), np.zeros((3, 2)))


if __name__ == '__main__':
  absltest.main()
