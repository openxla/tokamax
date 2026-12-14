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
"""CPU unit tests for GDN FP8 matmul and power-of-two scaling helpers."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.causal_conv1d_gated_delta_rule import fp8_matmul


def _rel_l2(ref: jax.Array, got: jax.Array) -> float:
  r = np.asarray(ref, dtype=np.float32)
  y = np.asarray(got, dtype=np.float32)
  return float(np.linalg.norm(r - y) / (np.linalg.norm(r) + 1e-12))


class Fp8MatmulTest(parameterized.TestCase):

  @parameterized.parameters(16.0, 256.0, 300.0)
  def test_col_pow2_scale_exact_inverse_and_bound(self, max_abs: float):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((64, 128)).astype(np.float32)
    x[:, 0] *= 1000.0
    x[:, 1] *= 1e-4
    x[:, 2] = 0.0
    x[:, 3] = max_abs
    x_bf16 = jnp.asarray(x, dtype=jnp.bfloat16)

    scale, inv_scale = jax.jit(
        fp8_matmul.compute_column_pow2_scales, static_argnames=("max_abs",)
    )(x_bf16, max_abs=max_abs)
    self.assertEqual(scale.dtype, jnp.bfloat16)
    self.assertEqual(inv_scale.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(scale * inv_scale, dtype=np.float32),
        np.ones((1, 128), dtype=np.float32),
    )
    scaled = x_bf16 * inv_scale
    self.assertLess(float(jnp.max(jnp.abs(scaled))), max_abs)
    # Non-zero columns must use a tight scale (rejecting constant over-scaling).
    col_max = np.max(np.abs(np.asarray(scaled, dtype=np.float32)), axis=0)
    nonzero_cols = np.arange(128) != 2
    min_col_bound = (
        max_abs / 2.0 if max_abs in (16.0, 256.0) else 0.49 * max_abs
    )
    self.assertGreaterEqual(float(np.min(col_max[nonzero_cols])), min_col_bound)
    np.testing.assert_array_equal(
        np.asarray(scaled * scale, dtype=np.float32),
        np.asarray(x_bf16, dtype=np.float32),
    )

  def test_pow2_scales_from_amax_clamps_min_and_max_scale(self):
    amax = jnp.array([[0.0, 1e-35, 1.0, 1e38]], dtype=jnp.bfloat16)
    scale, inv_scale = fp8_matmul.pow2_scales_from_amax(amax, max_abs=16.0)
    self.assertEqual(scale.dtype, jnp.bfloat16)
    self.assertEqual(inv_scale.dtype, jnp.bfloat16)
    self.assertEqual(float(scale[0, 0]), fp8_matmul._MIN_POW2_SCALE)
    self.assertEqual(float(scale[0, 1]), fp8_matmul._MIN_POW2_SCALE)
    self.assertEqual(float(scale[0, 3]), fp8_matmul._MAX_POW2_SCALE)

    custom_scale, custom_inv = fp8_matmul.pow2_scales_from_amax(
        jnp.array([[1e-6, 16.0, 1e6]], dtype=jnp.bfloat16),
        max_abs=16.0,
        min_scale=2.0**-4,
        max_scale=2.0**4,
    )
    np.testing.assert_array_equal(
        np.asarray(custom_scale, dtype=np.float32),
        np.array([[2.0**-4, 2.0, 2.0**4]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(custom_scale * custom_inv, dtype=np.float32),
        np.ones((1, 3), dtype=np.float32),
    )

  def test_pow2_scale_validation_errors(self):
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      fp8_matmul.compute_column_pow2_scales(
          jnp.ones((4, 4), dtype=jnp.float16), max_abs=16.0
      )
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      fp8_matmul.pow2_scales_from_amax(
          jnp.ones((1, 4), dtype=jnp.float32), max_abs=16.0
      )
    with self.assertRaisesRegex(ValueError, "max_abs"):
      fp8_matmul.compute_column_pow2_scales(
          jnp.ones((4, 4), dtype=jnp.bfloat16), max_abs=0.0
      )
    with self.assertRaisesRegex(ValueError, "max_abs"):
      fp8_matmul.pow2_scales_from_amax(
          jnp.ones((1, 4), dtype=jnp.bfloat16), max_abs=-1.0
      )
    for bad_max_abs in (float("nan"), float("inf"), float("-inf")):
      with self.assertRaisesRegex(ValueError, "max_abs"):
        fp8_matmul.pow2_scales_from_amax(
            jnp.ones((1, 4), dtype=jnp.bfloat16), max_abs=bad_max_abs
        )

  def test_pow2_scales_preserve_nan(self):
    amax = jnp.array([[1.0, float("nan"), 16.0]], dtype=jnp.bfloat16)
    scale, inv_scale = fp8_matmul.pow2_scales_from_amax(amax, max_abs=16.0)
    self.assertTrue(bool(jnp.isnan(scale[0, 1])))
    self.assertTrue(bool(jnp.isnan(inv_scale[0, 1])))
    self.assertEqual(float(scale[0, 0] * inv_scale[0, 0]), 1.0)
    self.assertEqual(float(scale[0, 2] * inv_scale[0, 2]), 1.0)

    x = jnp.array([[1.0, float("nan")], [2.0, 3.0]], dtype=jnp.bfloat16)
    col_scale, col_inv = fp8_matmul.compute_column_pow2_scales(x, max_abs=16.0)
    self.assertEqual(float(col_scale[0, 0] * col_inv[0, 0]), 1.0)
    self.assertTrue(bool(jnp.isnan(col_scale[0, 1])))
    self.assertTrue(bool(jnp.isnan(col_inv[0, 1])))

  @parameterized.parameters(
      (None, 5e-3),
      (jnp.float8_e4m3fn, 6e-3),
      (jnp.float8_e5m2, 1.5e-2),
  )
  def test_split_high_low_and_dot_match_float32(self, fp8_dtype, max_rel):
    rng = np.random.default_rng(11)
    lhs = jnp.asarray(rng.standard_normal((64, 128)), dtype=jnp.float32)
    rhs = jnp.asarray(rng.standard_normal((128, 64)), dtype=jnp.float32)
    dt = None if fp8_dtype is None else jnp.dtype(fp8_dtype)
    want_dtypes = [jnp.dtype(jnp.bfloat16)] if dt is None else [dt, dt]

    lhs_parts = fp8_matmul.split_high_low(lhs.astype(jnp.bfloat16), dt)
    rhs_parts = fp8_matmul.split_high_low(rhs, dt, truncate_e4m3=True)
    self.assertEqual([p.dtype for p in lhs_parts], want_dtypes)
    self.assertEqual([p.dtype for p in rhs_parts], want_dtypes)

    got = fp8_matmul.dot_general(
        lhs_parts,
        rhs_parts,
        (((1,), (0,)), ((), ())),
    )
    self.assertEqual(got.dtype, jnp.float32)
    ref = jnp.matmul(lhs, rhs, precision=jax.lax.Precision.HIGHEST)
    self.assertLessEqual(_rel_l2(ref, got), max_rel)

  def test_split_high_low_truncate_e4m3_differs_from_rounding(self):
    # 1.9375 = 1.1111_2: truncation keeps top 3 mantissa bits (1.875 + 0.0625),
    # while round-to-nearest rounds high up to 2.0 (2.0 - 0.0625).
    x = jnp.array([1.9375], dtype=jnp.bfloat16)
    dt = jnp.dtype(jnp.float8_e4m3fn)
    trunc_hi, trunc_lo = fp8_matmul.split_high_low(x, dt, truncate_e4m3=True)
    round_hi, round_lo = fp8_matmul.split_high_low(x, dt, truncate_e4m3=False)
    self.assertEqual(trunc_hi.dtype, dt)
    self.assertEqual(trunc_lo.dtype, dt)
    self.assertEqual(float(trunc_hi[0]), 1.875)
    self.assertEqual(float(trunc_lo[0]), 0.0625)
    self.assertEqual(float(round_hi[0]), 2.0)
    self.assertEqual(float(round_lo[0]), -0.0625)

  def test_dot_general_operand_combinations_and_validation(self):
    rng = np.random.default_rng(13)
    lhs = jnp.asarray(rng.standard_normal((32, 64)), dtype=jnp.float32)
    rhs = jnp.asarray(rng.standard_normal((64, 32)), dtype=jnp.float32)
    dims = (((1,), (0,)), ((), ()))
    ref = jnp.matmul(lhs, rhs, precision=jax.lax.Precision.HIGHEST)
    dt = jnp.dtype(jnp.float8_e4m3fn)
    lhs_fp8 = fp8_matmul.split_high_low(lhs.astype(jnp.bfloat16), dt)
    rhs_fp8 = fp8_matmul.split_high_low(rhs.astype(jnp.bfloat16), dt)
    self.assertEqual([p.dtype for p in lhs_fp8], [dt, dt])
    self.assertEqual([p.dtype for p in rhs_fp8], [dt, dt])

    got_bare = fp8_matmul.dot_general(
        lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16), dims
    )
    self.assertEqual(got_bare.dtype, jnp.float32)
    self.assertLessEqual(_rel_l2(ref, got_bare), 5e-3)

    got_12 = fp8_matmul.dot_general(lhs.astype(jnp.bfloat16), rhs_fp8, dims)
    self.assertEqual(got_12.dtype, jnp.float32)
    self.assertLessEqual(_rel_l2(ref, got_12), 6e-3)

    with self.assertRaisesRegex(ValueError, "Unsupported operand part counts"):
      fp8_matmul.dot_general(lhs_fp8, rhs.astype(jnp.bfloat16), dims)

    with self.assertRaises(ValueError):
      fp8_matmul.dot_general([], rhs_fp8, dims)
    with self.assertRaises(ValueError):
      fp8_matmul.dot_general(lhs_fp8 + [lhs_fp8[0]], rhs_fp8, dims)


if __name__ == "__main__":
  absltest.main()
