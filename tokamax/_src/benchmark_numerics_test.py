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
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmark_numerics


class BenchmarkNumericsTest(parameterized.TestCase):

  def test_bf16_tolerates_one_ulp(self):
    expected_bf16 = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.bfloat16)
    # Differing by 1 bfloat16 ULP (2^-7 = 0.0078125 relative diff).
    actual_bf16 = jnp.array(
        [1.0078125, 2.015625, 4.03125, 8.0625], dtype=jnp.bfloat16
    )
    metrics = benchmark_numerics.numerics_metrics(actual_bf16, expected_bf16)
    self.assertEqual(metrics['percent_close'], 1.0)
    self.assertFalse(metrics['has_nan'])
    self.assertAlmostEqual(
        typing.cast(float, metrics['max_absolute_diff']), 0.0625, places=4
    )

  def test_bf16_detects_divergence(self):
    expected_bf16 = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.bfloat16)
    actual_divergent = jnp.array([1.5, 2.5, 5.0, 10.0], dtype=jnp.bfloat16)
    metrics = benchmark_numerics.numerics_metrics(
        actual_divergent, expected_bf16
    )
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertFalse(metrics['has_nan'])

  def test_float8_e4m3fn_tolerates_one_ulp(self):
    expected_fp8 = jnp.array([1.0, 2.0], dtype=jnp.float8_e4m3fn)
    actual_one_ulp = jnp.array([1.125, 2.25], dtype=jnp.float8_e4m3fn)
    metrics = benchmark_numerics.numerics_metrics(actual_one_ulp, expected_fp8)
    self.assertEqual(metrics['percent_close'], 1.0)
    self.assertFalse(metrics['has_nan'])

  def test_float8_e4m3fn_detects_divergence(self):
    expected_fp8 = jnp.array([1.0, 2.0], dtype=jnp.float8_e4m3fn)
    actual_divergent = jnp.array([1.5, 3.0], dtype=jnp.float8_e4m3fn)
    metrics = benchmark_numerics.numerics_metrics(
        actual_divergent, expected_fp8
    )
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertFalse(metrics['has_nan'])

  def test_int32_exact_check(self):
    expected_int32 = jnp.array([100_000, 100_000], dtype=jnp.int32)
    actual_int32 = jnp.array([100_001, 100_000], dtype=jnp.int32)
    metrics = benchmark_numerics.numerics_metrics(actual_int32, expected_int32)
    self.assertEqual(metrics['percent_close'], 0.5)
    self.assertFalse(metrics['has_nan'])
    for key in (
        'max_absolute_diff',
        'max_absolute_diff_values',
        'l2_diff_max',
        'l2_diff_rss',
    ):
      self.assertNotIn(key, metrics)

  def test_bool_and_large_int64_exact_check(self):
    expected_bool = jnp.array([True, False, True, False], dtype=jnp.bool_)
    actual_bool = jnp.array([True, True, True, False], dtype=jnp.bool_)
    bool_metrics = benchmark_numerics.numerics_metrics(
        actual_bool, expected_bool
    )
    self.assertEqual(bool_metrics['percent_close'], 0.75)
    self.assertFalse(bool_metrics['has_nan'])
    self.assertNotIn('max_absolute_diff', bool_metrics)
    self.assertNotIn('l2_diff_max', bool_metrics)

    # 2**53 and 2**53 + 1 are indistinguishable in float64.
    expected_i64 = np.array([2**53, 2**53 + 1], dtype=np.int64)
    actual_i64 = np.array([2**53, 2**53], dtype=np.int64)
    i64_metrics = benchmark_numerics.numerics_metrics(actual_i64, expected_i64)
    self.assertEqual(i64_metrics['percent_close'], 0.5)
    self.assertNotIn('max_absolute_diff', i64_metrics)
    self.assertNotIn('l2_diff_max', i64_metrics)

    expected_u64 = np.array([2**63, 2**63 + 1], dtype=np.uint64)
    actual_u64 = np.array([2**63, 2**63], dtype=np.uint64)
    u64_metrics = benchmark_numerics.numerics_metrics(actual_u64, expected_u64)
    self.assertEqual(u64_metrics['percent_close'], 0.5)
    self.assertNotIn('max_absolute_diff', u64_metrics)

  def test_discrete_jax_arrays_compare_on_device(self):
    expected = jnp.array([10, 20, 30, 40], dtype=jnp.int32)
    actual = jnp.array([10, 25, 30, 40], dtype=jnp.int32)
    with (
        mock.patch.object(
            jnp, 'count_nonzero', wraps=jnp.count_nonzero
        ) as mock_jnp_count,
        mock.patch.object(np, 'count_nonzero', autospec=True) as mock_np_count,
    ):
      metrics = benchmark_numerics.numerics_metrics(actual, expected)
    self.assertEqual(metrics['percent_close'], 0.75)
    mock_jnp_count.assert_called_once()
    mock_np_count.assert_not_called()

    mixed_metrics = benchmark_numerics.numerics_metrics(
        actual, np.array([10, 25, 30, 40], dtype=np.int32)
    )
    self.assertEqual(mixed_metrics['percent_close'], 1.0)

  def test_mixed_float_and_discrete_scoping(self):
    expected_float = jnp.array([1.0, 2.0], dtype=jnp.float32)
    actual_float = jnp.array([1.0, 2.0 + 1e-6], dtype=jnp.float32)
    expected_idx = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    actual_idx = jnp.array([0, 1000, 2, 2000], dtype=jnp.int32)
    expected_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
    actual_mask = jnp.array([True, False, False, False], dtype=jnp.bool_)

    metrics = benchmark_numerics.numerics_metrics(
        (actual_float, actual_idx, actual_mask),
        (expected_float, expected_idx, expected_mask),
    )
    self.assertEqual(metrics['percent_close'], 0.5)
    self.assertAlmostEqual(
        typing.cast(float, metrics['max_absolute_diff']), 1e-6, places=7
    )
    self.assertAlmostEqual(
        typing.cast(float, metrics['l2_diff_max']), 1e-6, places=7
    )
    self.assertAlmostEqual(
        typing.cast(float, metrics['l2_diff_rss']), 1e-6, places=7
    )

  def test_empty_arrays(self):
    empty_f32 = jnp.zeros((0,), dtype=jnp.float32)
    float_metrics = benchmark_numerics.numerics_metrics(empty_f32, empty_f32)
    self.assertEqual(float_metrics['percent_close'], 1.0)
    self.assertEqual(float_metrics['max_absolute_diff'], 0.0)
    self.assertEqual(float_metrics['l2_diff_max'], 0.0)
    self.assertEqual(float_metrics['l2_diff_rss'], 0.0)

    empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
    int_metrics = benchmark_numerics.numerics_metrics(empty_i32, empty_i32)
    self.assertEqual(int_metrics['percent_close'], 1.0)
    self.assertNotIn('max_absolute_diff', int_metrics)

  def test_has_nan_ignores_non_inexact_dtypes(self):
    float0_arr = jnp.zeros((4,), dtype=jax.dtypes.float0)
    float0_np = np.zeros((4,), dtype=jax.dtypes.float0)
    int_arr = jnp.array([1, 2, 3], dtype=jnp.int32)
    int_np = np.array([1, 2, 3], dtype=np.int32)
    bool_arr = jnp.array([True, False], dtype=jnp.bool_)
    bool_np = np.array([True, False], dtype=np.bool_)
    clean_float = jnp.array([1.0, 2.0], dtype=jnp.float32)
    clean_np_f32 = np.array([1.0, 2.0], dtype=np.float32)
    clean_np_bf16 = np.array([1.0, 2.0], dtype=jnp.bfloat16)
    nan_float = jnp.array([1.0, jnp.nan], dtype=jnp.float32)
    nan_np_f32 = np.array([1.0, np.nan], dtype=np.float32)
    nan_np_bf16 = np.array([1.0, float('nan')], dtype=jnp.bfloat16)

    self.assertFalse(
        benchmark_numerics.has_nan((
            clean_float,
            clean_np_f32,
            clean_np_bf16,
            float0_arr,
            float0_np,
            int_arr,
            int_np,
            bool_arr,
            bool_np,
        ))
    )
    self.assertTrue(
        benchmark_numerics.has_nan((nan_float, float0_arr, int_arr, bool_arr))
    )
    self.assertTrue(
        benchmark_numerics.has_nan((clean_float, nan_np_f32, float0_np))
    )
    self.assertTrue(
        benchmark_numerics.has_nan((clean_float, nan_np_bf16, float0_np))
    )

  def test_rejects_unsupported_dtypes(self):
    complex_arr = jnp.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=jnp.complex64)
    empty_complex = jnp.zeros((0,), dtype=jnp.complex64)
    with self.assertRaisesRegex(ValueError, 'Unsupported dtype'):
      benchmark_numerics.numerics_metrics(complex_arr, complex_arr)
    with self.assertRaisesRegex(ValueError, 'Unsupported dtype'):
      benchmark_numerics.numerics_metrics(empty_complex, empty_complex)

  def test_propagates_nan_across_leaves(self):
    finite_ref = jnp.array([1.0, 2.0], dtype=jnp.float32)
    finite_act = jnp.array([1.0, 3.0], dtype=jnp.float32)
    nan_act = jnp.array([1.0, jnp.nan], dtype=jnp.float32)
    metrics = benchmark_numerics.numerics_metrics(
        (finite_act, nan_act), (finite_ref, finite_ref)
    )
    self.assertTrue(metrics['has_nan'])
    self.assertTrue(np.isnan(metrics['max_absolute_diff']))
    self.assertTrue(np.isnan(metrics['l2_diff_max']))
    self.assertTrue(np.isnan(metrics['l2_diff_rss']))

    # Matching infinities pass `_numerics_sanity_checker` yet yield `inf - inf`.
    inf_grad = jnp.array([jnp.inf, 1.0], dtype=jnp.float32)
    inf_metrics = benchmark_numerics.numerics_metrics(
        (finite_ref, (inf_grad,)),
        (finite_ref, (inf_grad,)),
        benchmark_mode='forward_and_vjp',
    )
    self.assertFalse(inf_metrics['has_nan'])
    self.assertTrue(np.isnan(inf_metrics['max_absolute_diff']))
    self.assertTrue(np.isnan(inf_metrics['l2_diff_max']))
    self.assertTrue(np.isnan(inf_metrics['l2_diff_rss']))

  def test_f32_behavior_unchanged(self):
    expected_f32 = jnp.array([1.0, 2.0, 4.0], dtype=jnp.float32)
    actual_close = jnp.array(
        [1.0 + 1e-6, 2.0 + 1e-6, 4.0 + 1e-6], dtype=jnp.float32
    )
    metrics_close = benchmark_numerics.numerics_metrics(
        actual_close, expected_f32
    )
    self.assertEqual(metrics_close['percent_close'], 1.0)

    actual_far = jnp.array(
        [1.0 + 1e-4, 2.0 + 1e-4, 4.0 + 1e-4], dtype=jnp.float32
    )
    metrics_far = benchmark_numerics.numerics_metrics(actual_far, expected_f32)
    self.assertEqual(metrics_far['percent_close'], 0.0)

  def test_grades_every_output(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    far = jnp.full((4,), 2.0, dtype=jnp.float32)
    # Shaped like the GDN output, `((conv_state, recurrent_state), out)`.
    metrics = benchmark_numerics.numerics_metrics(
        ((close, close), far), ((close, close), close)
    )
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertEqual(metrics['max_absolute_diff'], 1.0)

  def test_reports_worst_output(self):
    expected = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
    half_far = jnp.array([1.0, 2.0, 5.0, 9.0], dtype=jnp.float32)
    metrics = benchmark_numerics.numerics_metrics(
        (expected, half_far), (expected, expected)
    )
    self.assertEqual(metrics['percent_close'], 0.5)

  def test_unwraps_residuals(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    far = jnp.full((4,), 2.0, dtype=jnp.float32)
    metrics = benchmark_numerics.numerics_metrics(
        (close, far), (close, close), return_residuals=True
    )
    self.assertEqual(metrics['percent_close'], 1.0)
    self.assertEqual(metrics['max_absolute_diff'], 0.0)

  def test_logs_percent_close_per_output(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    far = jnp.full((4,), 2.0, dtype=jnp.float32)
    with self.assertLogs(level='INFO') as logs:
      benchmark_numerics.numerics_metrics((close, far), (close, close))
    log_text = '\n'.join(logs.output)
    self.assertIn(
        "Percent close per output: {'[0]': 1.0, '[1]': 0.0}", log_text
    )
    self.assertIn("L2 diff per output: {'[0]': 0.0, '[1]': 2.0}", log_text)
    self.assertIn(
        "Max absolute diff per output: {'[0]': 0.0, '[1]': 1.0}", log_text
    )

  def test_logs_grad_keys_in_forward_and_vjp(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    far = jnp.full((4,), 2.0, dtype=jnp.float32)
    with self.assertLogs(level='INFO') as logs:
      benchmark_numerics.numerics_metrics(
          (close, ((close, far),)),
          (close, ((close, close),)),
          benchmark_mode='forward_and_vjp',
      )
    log_text = '\n'.join(logs.output)
    self.assertIn(
        "Percent close per output: {'': 1.0, 'grad[0][0]': 1.0,"
        " 'grad[0][1]': 0.0}",
        log_text,
    )
    self.assertIn(
        "L2 diff per output: {'': 0.0, 'grad[0][0]': 0.0, 'grad[0][1]': 2.0}",
        log_text,
    )
    self.assertIn(
        "Max absolute diff per output: {'': 0.0, 'grad[0][0]': 0.0,"
        " 'grad[0][1]': 1.0}",
        log_text,
    )

  def test_skips_paired_float0_and_rejects_mismatches(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    float0 = jnp.zeros((4,), dtype=jax.dtypes.float0)
    metrics = benchmark_numerics.numerics_metrics(
        (close, float0), (close, float0)
    )
    self.assertEqual(metrics['percent_close'], 1.0)
    self.assertEqual(metrics['max_absolute_diff'], 0.0)

    only_float0 = benchmark_numerics.numerics_metrics(float0, float0)
    self.assertEqual(only_float0, {'has_nan': False})

    with self.assertRaisesRegex(ValueError, 'same dtype'):
      benchmark_numerics.numerics_metrics(float0, close)
    with self.assertRaisesRegex(ValueError, 'same dtype'):
      benchmark_numerics.numerics_metrics(close, float0)
    with self.assertRaisesRegex(ValueError, 'same shape'):
      benchmark_numerics.numerics_metrics(
          float0, jnp.zeros((8,), dtype=jax.dtypes.float0)
      )

  def test_rejects_invalid_structure_and_mode(self):
    close = jnp.ones((4,), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'Output PyTree structure mismatch'):
      benchmark_numerics.numerics_metrics((close, close), {'a': close})
    with self.assertRaisesRegex(ValueError, r'`\(output, residuals\)` pair'):
      benchmark_numerics.numerics_metrics(
          close, (close, close), return_residuals=True
      )
    with self.assertRaisesRegex(ValueError, r'`\(output, grads\)` pairs'):
      benchmark_numerics.numerics_metrics(
          close, (close, close), benchmark_mode='forward_and_vjp'
      )
    with self.assertRaisesRegex(ValueError, r'`\(primals, tangents\)` pairs'):
      benchmark_numerics.numerics_metrics(
          close, (close, close), benchmark_mode='jvp'
      )
    with self.assertRaisesRegex(ValueError, 'Unsupported benchmark_mode'):
      benchmark_numerics.numerics_metrics(
          close,
          close,
          benchmark_mode='invalid_mode',  # pyrefly: ignore[bad-argument-type]
      )

  def test_without_reference_only_reports_nans(self):
    metrics = benchmark_numerics.numerics_metrics(jnp.array([1.0, jnp.nan]))
    self.assertEqual(metrics, {'has_nan': True})

  def test_reduces_over_leaves(self):
    reference = {'a': jnp.array([1.0, 2.0]), 'b': jnp.array([0.0, 0.0])}
    output = {'a': jnp.array([1.0, 5.0]), 'b': jnp.array([0.0, 4.0])}
    metrics = benchmark_numerics.numerics_metrics(output, reference)
    self.assertEqual(metrics['percent_close'], 0.5)
    self.assertEqual(metrics['max_absolute_diff'], 4.0)
    self.assertEqual(metrics['max_absolute_diff_values'], (0.0, 4.0))
    self.assertEqual(metrics['l2_diff_max'], 4.0)
    self.assertEqual(metrics['l2_diff_rss'], 5.0)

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

  def test_jvp_applies_tolerance_dtypes_to_primals_and_tangents(self):
    expected = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
    # Within the bfloat16 tolerance, outside the float32 one.
    off_by_half_percent = expected * 1.005
    primal_or_tangent_ref = ((expected, expected), expected)
    primal_or_tangent_act = ((expected, off_by_half_percent), expected)
    metrics = benchmark_numerics.numerics_metrics(
        (primal_or_tangent_act, primal_or_tangent_act),
        (primal_or_tangent_ref, primal_or_tangent_ref),
        benchmark_mode='jvp',
        tolerance_dtypes={'[0][1]': 'bfloat16'},
    )
    self.assertEqual(metrics['percent_close'], 1.0)

  @parameterized.parameters('forward', 'forward_res')
  def test_forward_modes_skip_residuals(self, benchmark_mode):
    out = jnp.array([1.0, 2.0])
    metrics = benchmark_numerics.numerics_metrics(
        (out, jnp.array([5.0])),
        (out, (jnp.array([0.0]), jnp.array([0.0]))),
        benchmark_mode=benchmark_mode,
        return_residuals=True,
    )
    self.assertEqual(metrics['percent_close'], 1.0)

  def test_vjp_grades_gradients_without_tolerance_dtypes(self):
    grad = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
    # Within the bfloat16 tolerance, outside the float32 one.
    with self.assertLogs(level='INFO') as logs:
      metrics = benchmark_numerics.numerics_metrics(
          (grad * 1.005,),
          (grad,),
          benchmark_mode='vjp',
          tolerance_dtypes={'[0]': 'bfloat16'},
      )
    self.assertEqual(metrics['percent_close'], 0.0)
    self.assertIn("'grad[0]': 0.0", '\n'.join(logs.output))

  @parameterized.named_parameters(
      ('output_diverges', 1.005, 1.0, 1.0),
      ('gradient_diverges', 1.0, 1.005, 0.0),
  )
  def test_forward_and_vjp_with_residuals(
      self, output_scale, gradient_scale, percent_close
  ):
    x = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
    # The residuals differ in structure, and aren't graded.
    metrics = benchmark_numerics.numerics_metrics(
        ((x * output_scale, (x,)), (x * gradient_scale,)),
        ((x, x + 1), (x,)),
        benchmark_mode='forward_and_vjp',
        return_residuals=True,
        # Relaxes the op output, but not the gradient.
        tolerance_dtypes={'': 'bfloat16', '[0]': 'bfloat16'},
    )
    self.assertEqual(metrics['percent_close'], percent_close)

  def test_jvp_with_residuals(self):
    x = jnp.array([1.0, 2.0])
    metrics = benchmark_numerics.numerics_metrics(
        ((x, x + 1), (x * 2, x + 2)),
        ((x, x), (x * 2, x)),
        benchmark_mode='jvp',
        return_residuals=True,
    )
    self.assertEqual(metrics['percent_close'], 1.0)
    metrics = benchmark_numerics.numerics_metrics(
        ((x, x), (x * 3, x)),
        ((x, x), (x * 2, x)),
        benchmark_mode='jvp',
        return_residuals=True,
    )
    self.assertEqual(metrics['percent_close'], 0.0)


if __name__ == '__main__':
  absltest.main()
