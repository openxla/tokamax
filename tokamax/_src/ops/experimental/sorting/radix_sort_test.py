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
"""Unit tests and XProf benchmarks for `radix_sort`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import radix_sort
from tokamax._src.ops.experimental.sorting import test_utils


class RadixSortTest(parameterized.TestCase):

  @parameterized.parameters(1, 2)
  def test_exclusive_prefix_sum_2d_histogram_exact_beyond_bf16(
      self, num_hi_blocks: int
  ):
    # Counts up to 600 exceed bfloat16's exact integer limit (256), exercising
    # the 7-bit split MXU prefix sum.
    counts = [
        jax.random.randint(
            jax.random.PRNGKey(20 + b),
            (8, 128),
            minval=0,
            maxval=600,
            dtype=jnp.int32,
        )
        for b in range(num_hi_blocks)
    ]
    offsets = radix_sort.exclusive_prefix_sum_2d_histogram(counts)
    actual_flat = np.concatenate(
        [np.asarray(o) for o in offsets], axis=0
    ).reshape(-1)
    counts_flat = np.concatenate(
        [np.asarray(c) for c in counts], axis=0
    ).reshape(-1)
    expected_flat = np.cumsum(counts_flat) - counts_flat
    np.testing.assert_array_equal(actual_flat, expected_flat)

  def test_multi_block_radix_sort_primitive(self):
    blocks = [
        test_utils.make_duplicate_input(
            (8, 128), dtype=jnp.float32, seed=30 + b
        )
        for b in range(3)
    ]
    sorted_blocks = radix_sort.radix_sort_multi_block(
        blocks, active_rows=19, is_stable=True
    )
    flat_in = jnp.concatenate(blocks, axis=0).reshape(-1)[: 19 * 128]
    flat_out = jnp.concatenate(sorted_blocks, axis=0).reshape(-1)[: 19 * 128]
    expected = jax.lax.sort(flat_in, dimension=-1, is_stable=True)
    test_utils.assert_sorted_matches_xla(flat_out, expected, is_stable=True)

  def test_radix_sort_8x128_rowwise_respects_active_rows(self):
    x = jax.random.randint(
        jax.random.PRNGKey(41), (8, 128), minval=-50, maxval=50, dtype=jnp.int32
    )
    out = radix_sort.radix_sort_8x128(
        x, global_1024=False, is_stable=True, active_rows=3
    )
    np.testing.assert_array_equal(
        np.asarray(out[:3]), np.sort(np.asarray(x[:3]), axis=1)
    )
    np.testing.assert_array_equal(np.asarray(out[3:]), np.asarray(x[3:]))

  def test_direct_primitives_nan_stability_and_inactive_rows(self):
    # Direct calls preserve `0x7FFFFFFF` quiet NaN arrival order relative to
    # `0x7FC00000`, and keep non-canonical NaNs untouched in inactive rows.
    raw = np.zeros((8, 128), dtype=np.uint32)
    raw[0, 0] = 0x7FFFFFFF
    raw[0, 1] = 0x7FC00000
    raw[0, 2] = 0xFF800001  # -sNaN
    raw[0, 3] = 0x00000001  # +min_subnormal
    raw[0, 4] = 0x80000000  # -0.0
    raw[0, 5] = 0x00000000  # +0.0
    raw[4, 0] = 0x7FC01234  # non-canonical NaN in inactive row
    x_f32 = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float32)

    r0 = radix_sort.radix_sort_single_row_128(x_f32, is_stable=True)
    r0_bits = np.asarray(jax.lax.bitcast_convert_type(r0[0], jnp.uint32))
    np.testing.assert_array_equal(
        r0_bits[-3:], np.array([0x7FFFFFFF, 0x7FC00000, 0xFF800001], np.uint32)
    )

    out_unstable = radix_sort.radix_sort_8x128(
        x_f32, global_1024=False, is_stable=False, active_rows=2
    )
    out_u32 = np.asarray(jax.lax.bitcast_convert_type(out_unstable, jnp.uint32))
    self.assertEqual(int(out_u32[4, 0]), 0x7FC01234)

    out_mb = radix_sort.radix_sort_multi_block(
        [x_f32, x_f32], active_rows=2, is_stable=False
    )
    mb_u32_0 = np.asarray(jax.lax.bitcast_convert_type(out_mb[0], jnp.uint32))
    mb_u32_1 = np.asarray(jax.lax.bitcast_convert_type(out_mb[1], jnp.uint32))
    self.assertEqual(int(mb_u32_0[4, 0]), 0x7FC01234)
    self.assertEqual(int(mb_u32_1[4, 0]), 0x7FC01234)

  def test_input_guards(self):
    blk = jnp.zeros((8, 128), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "at most 8,192"):
      radix_sort.pallas_radix_sort_vmem(jnp.zeros((8193,), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "Unsupported shape"):
      radix_sort.pallas_radix_sort_vmem(jnp.zeros((1, 1), dtype=jnp.int32))
    for n in (0, 1):
      x = jnp.arange(n, dtype=jnp.float32)
      np.testing.assert_array_equal(
          np.asarray(radix_sort.pallas_radix_sort_vmem(x)), np.asarray(x)
      )
    with self.assertRaisesRegex(ValueError, "1 <= bits <= 11"):
      radix_sort.build_2d_radix_histogram([blk], 0, 12, active_rows=1)
    with self.assertRaisesRegex(ValueError, "1 <= bits <= 24"):
      radix_sort.radix_sort_single_row_128(blk, pass_bits=(25, 7))
    with self.assertRaisesRegex(ValueError, "sum\\(pass_bits\\) == 32"):
      radix_sort.radix_sort_single_row_128(blk, pass_bits=(11, 11, 9))
    with self.assertRaisesRegex(ValueError, "1 <= bits <= 21"):
      radix_sort.radix_sort_8x128(blk, global_1024=True, pass_bits=(22, 10))
    with self.assertRaisesRegex(ValueError, "1 <= bits <= 24"):
      radix_sort.radix_sort_8x128(blk, global_1024=False, pass_bits=(25, 7))
    with self.assertRaisesRegex(ValueError, "at least one block"):
      radix_sort.radix_sort_multi_block([], active_rows=1)
    with self.assertRaisesRegex(ValueError, "0 <= active_rows <= 64"):
      radix_sort.radix_sort_multi_block([blk], active_rows=65)
    with self.assertRaisesRegex(ValueError, "1 <= bits <= 11"):
      radix_sort.radix_sort_multi_block(
          [blk], active_rows=1, pass_bits=(12, 10, 10)
      )
    with self.assertRaisesRegex(ValueError, "sum\\(pass_bits\\) == 32"):
      radix_sort.radix_sort_multi_block(
          [blk], active_rows=1, pass_bits=(11, 11, 9)
      )
    for bad_dtype in (jnp.bfloat16, jnp.float16, jnp.bool_, jnp.complex64):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        radix_sort.pallas_radix_sort_vmem(jnp.zeros((16,), dtype=bad_dtype))

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_8K)
  )
  def test_radix_sort_unstable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        radix_sort.pallas_radix_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=False,
        iterations=3,
    )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_8K)
  )
  def test_radix_sort_stable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        radix_sort.pallas_radix_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=True,
        iterations=3,
    )

  @parameterized.named_parameters(
      ("extremes_n100_f32_unstable", 100, jnp.float32, False),
      ("extremes_n1500_f32_stable", 1500, jnp.float32, True),
      ("extremes_n1500_i32_stable", 1500, jnp.int32, True),
  )
  def test_nonpow2_and_extremes(
      self, n: int, dtype: jnp.dtype, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_adversarial_input(n, "extremes", dtype=dtype, seed=88)
    actual = radix_sort.pallas_radix_sort_vmem(x, is_stable=is_stable)
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  @parameterized.named_parameters(
      ("special_n100_stable", 100, True),
      ("special_n1500_stable", 1500, True),
      ("special_n8192_stable", 8192, True),
      ("special_n1500_unstable", 1500, False),
  )
  def test_special_floats_and_8192_all_equal(self, n: int, is_stable: bool):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(n, dtype=jnp.float32, seed=91)
    actual = radix_sort.pallas_radix_sort_vmem(x, is_stable=is_stable)
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

    # Also test without 0x7FFFFFFF so the pure-VMEM radix NaN-payload path runs.
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    x_no_pad_nan = jax.lax.bitcast_convert_type(
        jnp.where(bits == jnp.int32(0x7FFFFFFF), jnp.int32(0x7FC00001), bits),
        jnp.float32,
    )
    actual_no_pad = radix_sort.pallas_radix_sort_vmem(
        x_no_pad_nan, is_stable=is_stable
    )
    expected_no_pad = test_utils.reference_exact_sort(
        x_no_pad_nan, dimension=-1, is_stable=is_stable
    )
    test_utils.assert_sorted_matches_xla(
        actual_no_pad, expected_no_pad, is_stable=is_stable
    )

    if n == 8192:
      x_eq = jnp.full((8192,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
      actual_eq = radix_sort.pallas_radix_sort_vmem(x_eq, is_stable=is_stable)
      np.testing.assert_array_equal(np.asarray(actual_eq), np.asarray(x_eq))

  def test_8x128_rows_special_floats_stable(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(
        1024, dtype=jnp.float32, seed=93
    ).reshape((8, 128))
    actual = radix_sort.pallas_radix_sort_vmem(x, dimension=1, is_stable=True)
    expected = test_utils.reference_exact_sort(x, dimension=1, is_stable=True)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=True)


if __name__ == "__main__":
  absltest.main()
