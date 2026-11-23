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
from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmark_numerics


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

  def test_grades_first_element_of_wrapped_output(self):
    reference = (jnp.array([1.0, 2.0]), jnp.array([0.0]))
    output = (jnp.array([1.0, 3.0]), jnp.array([100.0]))
    metrics = benchmark_numerics.numerics_metrics(
        output, reference, output_is_wrapped=True
    )
    self.assertEqual(metrics['percent_close'], 0.5)
    self.assertEqual(metrics['max_absolute_diff'], 1.0)
    self.assertEqual(metrics['l2_diff_max'], 1.0)

  def test_grades_every_output(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    far = jnp.full((4,), 2.0, dtype=jnp.float32)
    # Shaped like `((conv_state, recurrent_state), out)`.
    metrics = benchmark_numerics.numerics_metrics(
        ((close, close), far), ((close, close), close)
    )
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertEqual(metrics['max_absolute_diff'], 1.0)

  def test_reduces_over_leaves(self):
    reference = {'a': jnp.array([1.0, 2.0]), 'b': jnp.array([0.0, 0.0])}
    output = {'a': jnp.array([1.0, 2.0]), 'b': jnp.array([3.0, 4.0])}
    metrics = benchmark_numerics.numerics_metrics(output, reference)
    # `percent_close` is that of the least close array.
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertEqual(metrics['max_absolute_diff'], 4.0)
    self.assertEqual(metrics['max_absolute_diff_values'], (0.0, 4.0))
    self.assertEqual(metrics['l2_diff_max'], 5.0)
    self.assertEqual(metrics['l2_diff_rss'], 5.0)

  def test_nan_in_a_later_output_is_reported(self):
    finite = jnp.array([1.0, 2.0])
    with_nan = jnp.array([1.0, jnp.nan])
    metrics = benchmark_numerics.numerics_metrics(
        (finite + 1, with_nan), (finite, finite)
    )
    self.assertTrue(metrics['has_nan'])
    self.assertTrue(np.isnan(metrics['max_absolute_diff']))
    self.assertTrue(np.isnan(metrics['l2_diff_max']))

  @parameterized.named_parameters(
      ('listed_output_within_listed_tolerance', '[1]', 0.005, 1.0),
      ('listed_output_outside_listed_tolerance', '[1]', 0.1, 0.0),
      ('unlisted_output_outside_own_tolerance', '[0]', 0.005, 0.0),
  )
  def test_tolerance_dtypes(self, listed_path, relative_error, percent_close):
    expected = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
    metrics = benchmark_numerics.numerics_metrics(
        (expected, expected * (1 + relative_error)),
        (expected, expected),
        tolerance_dtypes={listed_path: 'bfloat16'},
    )
    self.assertEqual(metrics['percent_close'], percent_close)

  def test_tolerance_dtype_does_not_tighten(self):
    expected_fp8 = jnp.array([1.0, 2.0], dtype=jnp.float8_e4m3fn)
    # One float8 ULP: within the float8 tolerance, outside the bfloat16 one.
    actual_one_ulp = jnp.array([1.125, 2.25], dtype=jnp.float8_e4m3fn)
    metrics = benchmark_numerics.numerics_metrics(
        (actual_one_ulp,), (expected_fp8,), tolerance_dtypes={'[0]': 'bfloat16'}
    )
    self.assertEqual(metrics['percent_close'], 1.0)

  @parameterized.named_parameters(
      ('forward', 'forward', {}, False),
      ('forward_res', 'forward_res', {}, False),
      ('vjp', 'vjp', {}, False),
      ('forward_and_vjp', 'forward_and_vjp', {}, True),
      ('return_residuals', 'forward', {'return_residuals': True}, True),
  )
  def test_is_output_wrapped(self, benchmark_mode, kwargs, expected):
    self.assertEqual(
        benchmark_numerics.is_output_wrapped(benchmark_mode, kwargs), expected
    )


if __name__ == '__main__':
  absltest.main()
