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
"""Unit tests and XProf benchmarks for `bitonic_sort`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import bitonic_sort
from tokamax._src.ops.experimental.sorting import test_utils


class BitonicSortTest(parameterized.TestCase):

  def test_reverse_1024_block_and_32x128_tile(self):
    blk = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    rev_blk = bitonic_sort.reverse_1024_block(blk)
    np.testing.assert_array_equal(
        np.asarray(rev_blk).reshape(-1), np.arange(1023, -1, -1, dtype=np.int32)
    )

    tile = jnp.arange(4096, dtype=jnp.int32).reshape((32, 128))
    rev_tile = bitonic_sort.reverse_32x128_tile(tile)
    np.testing.assert_array_equal(
        np.asarray(rev_tile).reshape(-1),
        np.arange(4095, -1, -1, dtype=np.int32),
    )

  @parameterized.parameters(False, True)
  def test_bitonic_sort_1k_block_primitive(self, descending: bool):
    blk = jax.random.randint(
        jax.random.PRNGKey(3),
        (8, 128),
        minval=-500,
        maxval=500,
        dtype=jnp.int32,
    )
    actual = np.asarray(
        bitonic_sort.bitonic_sort_1k_block(blk, descending=descending)
    ).reshape(-1)
    expected = np.sort(np.asarray(blk).reshape(-1))
    if descending:
      expected = expected[::-1]
    np.testing.assert_array_equal(actual, expected)

  def test_bitonic_sort_in_vregs_2d_nonpow2_blocks(self):
    # 3 blocks (24 rows = 3,072 elements) exercises symbolic-None +inf padding.
    x_2d = test_utils.make_duplicate_input((24, 128), dtype=jnp.float32, seed=9)
    actual = bitonic_sort.bitonic_sort_in_vregs_2d(
        x_2d, global_sort=True, is_stable=True
    )
    expected = jax.lax.sort(x_2d.reshape(-1), dimension=-1, is_stable=True)
    test_utils.assert_sorted_matches_xla(
        actual.reshape(-1), expected, is_stable=True
    )

  def test_input_guards(self):
    with self.assertRaisesRegex(ValueError, "at most 1,048,576"):
      bitonic_sort.pallas_bitonic_sort_vmem(
          jnp.zeros((1_048_577,), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "Unsupported shape"):
      bitonic_sort.pallas_bitonic_sort_vmem(
          jnp.zeros((1, 1), dtype=jnp.float32)
      )
    for n in (0, 1):
      x = jnp.arange(n, dtype=jnp.float32)
      np.testing.assert_array_equal(
          np.asarray(bitonic_sort.pallas_bitonic_sort_vmem(x)), np.asarray(x)
      )
    for bad_dtype in (jnp.bfloat16, jnp.float16, jnp.bool_, jnp.complex64):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        bitonic_sort.pallas_bitonic_sort_vmem(jnp.zeros((16,), dtype=bad_dtype))
    with self.assertRaisesRegex(ValueError, "expects shape"):
      bitonic_sort.bitonic_sort_in_vregs_2d(
          jnp.zeros((0, 128), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "expects shape"):
      bitonic_sort.bitonic_sort_in_vregs_2d(
          jnp.zeros((136, 128), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "global_sort=False"):
      bitonic_sort.bitonic_sort_in_vregs_2d(
          jnp.zeros((16, 128), dtype=jnp.float32), global_sort=False
      )
    with self.assertRaisesRegex(ValueError, "power-of-two"):
      bitonic_sort.run_tiled_vmem_sort(
          jnp.zeros((96, 128), dtype=jnp.float32),
          tile_sort_fn=lambda t: t,
          is_stable=False,
          name="bad_nonpow2",
      )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_1M)
  )
  def test_bitonic_sort_unstable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        bitonic_sort.pallas_bitonic_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=False,
        iterations=3,
    )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_1M)
  )
  def test_bitonic_sort_stable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        bitonic_sort.pallas_bitonic_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=True,
        iterations=3,
    )

  @parameterized.named_parameters(
      ("extremes_n100_f32_unstable", 100, jnp.float32, False),
      ("extremes_n3000_f32_stable", 3000, jnp.float32, True),
      ("extremes_n3000_i32_unstable", 3000, jnp.int32, False),
  )
  def test_nonpow2_and_extremes(
      self, n: int, dtype: jnp.dtype, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_adversarial_input(n, "extremes", dtype=dtype, seed=66)
    actual = bitonic_sort.pallas_bitonic_sort_vmem(x, is_stable=is_stable)
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  @parameterized.named_parameters(
      ("special_n100_stable", 100, True),
      ("special_n3000_stable", 3000, True),
      ("special_n20000_stable", 20000, True),
      ("special_n20000_unstable", 20000, False),
  )
  def test_special_floats_and_tiled_nonpow2(self, n: int, is_stable: bool):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(n, dtype=jnp.float32, seed=97)
    actual = bitonic_sort.pallas_bitonic_sort_vmem(x, is_stable=is_stable)
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

    if n == 20000:
      x_i32 = test_utils.make_adversarial_input(
          n, "extremes", dtype=jnp.int32, seed=98
      )
      actual_i32 = bitonic_sort.pallas_bitonic_sort_vmem(
          x_i32, is_stable=is_stable
      )
      expected_i32 = jax.lax.sort(x_i32, dimension=-1, is_stable=is_stable)
      test_utils.assert_sorted_matches_xla(
          actual_i32, expected_i32, is_stable=is_stable
      )

  def test_8x128_rows_special_floats_stable(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(
        1024, dtype=jnp.float32, seed=99
    ).reshape((8, 128))
    actual = bitonic_sort.pallas_bitonic_sort_vmem(
        x, dimension=1, is_stable=True
    )
    expected = test_utils.reference_exact_sort(x, dimension=1, is_stable=True)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=True)


if __name__ == "__main__":
  absltest.main()
