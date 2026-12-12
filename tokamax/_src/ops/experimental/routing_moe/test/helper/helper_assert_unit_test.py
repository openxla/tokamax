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
"""Unit tests for `helper_assert`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast

jax.config.parse_flags_with_absl()


class HelperAssertTest(parameterized.TestCase):

  @parameterized.parameters(
      ((), jnp.float32),
      ((4,), jnp.bfloat16),
      ((2, 3), jnp.float8_e4m3fn),
      ((2, 3), jnp.float8_e5m2),
      ((2, 3), jnp.int8),
      ((2, 3), jnp.int32),
      ((2, 3), jnp.bool_),
  )
  def test_assert_bit_exact_passes_on_matching_arrays(
      self, shape: tuple[int, ...], dtype: jax.typing.DTypeLike
  ):
    x = jnp.zeros(shape, dtype=dtype)
    helper_assert.assert_bit_exact(x, x)
    helper_assert.assert_bit_exact(np.asarray(x), x)

  def test_assert_bit_exact_distinguishes_signed_zero(self):
    pos = jnp.array([0.0], dtype=jnp.float32)
    neg = jnp.array([-0.0], dtype=jnp.float32)
    with self.assertRaisesRegex(AssertionError, "Mismatched elements: 1 / 1"):
      helper_assert.assert_bit_exact(pos, neg)

  def test_assert_bit_exact_handles_fp8_nan_bytes(self):
    raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
    a = helper_bitcast.bitcast(jnp.asarray(raw), jnp.float8_e4m3fn)
    b = helper_bitcast.bitcast(jnp.asarray(raw), jnp.float8_e4m3fn)
    helper_assert.assert_bit_exact(a, b)

    # Flipping 0xFF (-NaN) to 0x7F (+NaN) must fail bit-exact check.
    flipped = raw.copy()
    flipped[15, 15] = 0x7F
    c = helper_bitcast.bitcast(jnp.asarray(flipped), jnp.float8_e4m3fn)
    with self.assertRaisesRegex(AssertionError, "Mismatched elements: 1 / 256"):
      helper_assert.assert_bit_exact(a, c)

  def test_assert_bit_exact_rejects_dtype_and_shape_mismatch(self):
    f32 = jnp.zeros((2, 2), dtype=jnp.float32)
    u32 = jnp.zeros((2, 2), dtype=jnp.uint32)
    with self.assertRaises(AssertionError):
      helper_assert.assert_bit_exact(f32, u32)
    with self.assertRaises(AssertionError):
      helper_assert.assert_bit_exact(f32, f32.reshape(4))

  def test_assert_bit_exact_supports_non_contiguous_slices_and_pytrees(self):
    a = np.arange(16, dtype=np.float32).reshape(4, 4)[:, ::2]
    b = a.copy()
    helper_assert.assert_bit_exact({"x": a, "y": None}, {"x": b, "y": None})

  def test_assert_close_reports_tolerance_and_mismatches(self):
    a = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
    b = jnp.array([1.0, 2.0, 3.5], dtype=jnp.bfloat16)
    helper_assert.assert_close(a, b, rtol=0.0, atol=0.5)
    with self.assertRaisesRegex(
        AssertionError, r"Not equal to tolerance rtol=0\.01, atol=0\.01"
    ):
      helper_assert.assert_close(a, b, rtol=1e-2, atol=1e-2)

  def test_assert_close_handles_nan_and_inf(self):
    a = jnp.array([1.0, jnp.nan, jnp.inf], dtype=jnp.bfloat16)
    b = jnp.array([1.0, jnp.nan, jnp.inf], dtype=jnp.bfloat16)
    helper_assert.assert_close(a, b, rtol=1e-6, atol=0.0)

    c = jnp.array([1.0, 0.0, jnp.inf], dtype=jnp.bfloat16)
    with self.assertRaises(AssertionError):
      helper_assert.assert_close(a, c, rtol=1e-6, atol=0.0)

  def test_assert_close_does_not_round_large_int32(self):
    a = jnp.array([2**24], dtype=jnp.int32)
    b = jnp.array([2**24 + 1], dtype=jnp.int32)
    with self.assertRaisesRegex(AssertionError, "Not equal to tolerance"):
      helper_assert.assert_close(a, b, rtol=0.0, atol=0.0)


if __name__ == "__main__":
  absltest.main()
