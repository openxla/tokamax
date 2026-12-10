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
"""Unit tests and XProf benchmarks for `all_pairs_sort`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import all_pairs_sort
from tokamax._src.ops.experimental.sorting import test_utils


class AllPairsSortTest(parameterized.TestCase):

  def test_single_row_and_multi_row_8x128_primitives(self):
    x = jax.random.randint(
        jax.random.PRNGKey(1), (8, 128), minval=-20, maxval=20, dtype=jnp.int32
    )
    row0_sorted = all_pairs_sort.all_pairs_sort_single_row_128(x)
    np.testing.assert_array_equal(
        np.asarray(row0_sorted[0]), np.sort(np.asarray(x[0]))
    )

    rows_sorted = all_pairs_sort.all_pairs_sort_rows_8x128(x, active_rows=5)
    np.testing.assert_array_equal(
        np.asarray(rows_sorted[:5]), np.sort(np.asarray(x[:5]), axis=1)
    )
    np.testing.assert_array_equal(
        np.asarray(rows_sorted[5:]), np.asarray(x[5:])
    )

  @parameterized.parameters(2, 4, 12)
  def test_multi_block_vpu_rank_sort_primitive(self, active_rows: int):
    num_blocks = (active_rows + 7) // 8
    blocks = [
        jax.random.randint(
            jax.random.PRNGKey(10 + b),
            (8, 128),
            minval=-30,
            maxval=30,
            dtype=jnp.int32,
        )
        for b in range(num_blocks)
    ]
    sorted_blocks = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
        blocks, active_rows=active_rows
    )
    flat_in = np.concatenate([np.asarray(b) for b in blocks], axis=0).reshape(
        -1
    )
    flat_out = np.concatenate(
        [np.asarray(b) for b in sorted_blocks], axis=0
    ).reshape(-1)
    valid_n = active_rows * 128
    np.testing.assert_array_equal(
        flat_out[:valid_n], np.sort(flat_in[:valid_n], kind="stable")
    )

  @parameterized.parameters(1, 3)
  def test_multi_block_descending_with_partial_active_rows(
      self, active_rows: int
  ):
    blocks = [
        jax.random.randint(
            jax.random.PRNGKey(20 + b),
            (8, 128),
            minval=-30,
            maxval=30,
            dtype=jnp.int32,
        )
        for b in range(2)
    ]
    sorted_blocks = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
        blocks, active_rows=active_rows, descending=True
    )
    flat_in = np.concatenate([np.asarray(b) for b in blocks], axis=0)
    flat_out = np.concatenate([np.asarray(b) for b in sorted_blocks], axis=0)
    np.testing.assert_array_equal(
        flat_out[:active_rows].reshape(-1),
        np.sort(flat_in[:active_rows].reshape(-1))[::-1],
    )
    np.testing.assert_array_equal(flat_out[active_rows:], flat_in[active_rows:])

    # Descending tie-breaking preserves arrival order (`i < j`) on equal keys.
    val_blocks = [
        jnp.arange(b * 1024, (b + 1) * 1024, dtype=jnp.int32).reshape((8, 128))
        for b in range(2)
    ]
    sorted_vals = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
        blocks, active_rows=active_rows, descending=True, val_blocks=val_blocks
    )
    vals_out = np.concatenate([np.asarray(b) for b in sorted_vals], axis=0)
    flat_keys = flat_in[:active_rows].reshape(-1)
    expected_order = np.argsort(-flat_keys, kind="stable")
    np.testing.assert_array_equal(
        vals_out[:active_rows].reshape(-1), expected_order
    )
    np.testing.assert_array_equal(
        vals_out[active_rows:],
        np.concatenate([np.asarray(b) for b in val_blocks], axis=0)[
            active_rows:
        ],
    )

  def test_input_guards(self):
    with self.assertRaisesRegex(ValueError, "at most 8,192"):
      all_pairs_sort.pallas_all_pairs_sort_vmem(
          jnp.zeros((8193,), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "Unsupported shape"):
      all_pairs_sort.pallas_all_pairs_sort_vmem(
          jnp.zeros((1, 1), dtype=jnp.float32)
      )
    for n in (0, 1):
      x = jnp.arange(n, dtype=jnp.float32)
      np.testing.assert_array_equal(
          np.asarray(all_pairs_sort.pallas_all_pairs_sort_vmem(x)),
          np.asarray(x),
      )
    for bad_dtype in (jnp.bfloat16, jnp.float16, jnp.bool_, jnp.complex64):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        all_pairs_sort.pallas_all_pairs_sort_vmem(
            jnp.zeros((16,), dtype=bad_dtype)
        )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_8K)
  )
  def test_all_pairs_sort_unstable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        all_pairs_sort.pallas_all_pairs_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=False,
        iterations=3,
    )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_8K)
  )
  def test_all_pairs_sort_stable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        all_pairs_sort.pallas_all_pairs_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=True,
        iterations=3,
    )

  @parameterized.named_parameters(
      ("xla_n128", True),
      ("all_pairs_n128", False),
  )
  def test_vmem_staging_filter_matches_subtraction(self, use_xla: bool):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_random_input((128,), dtype=jnp.float32, seed=42)
    if use_xla:
      sort_fn = lambda arr: jax.lax.sort(arr, dimension=-1, is_stable=False)
    else:
      sort_fn = lambda arr: all_pairs_sort.pallas_all_pairs_sort_vmem(
          arr, dimension=-1, is_stable=False
      )
    compiled = (
        jax.jit(
            lambda arr: test_utils.stage_from_vmem(
                sort_fn(test_utils.stage_to_vmem(arr))
            )
        )
        .lower(x)
        .compile()
    )
    total_us = test_utils.measure_xprof_median_us(
        compiled, x, event_filter_regex=None, iterations=3
    )
    stage_us = test_utils.measure_xprof_median_us(
        compiled,
        x,
        event_filter_regex=test_utils.VMEM_STAGING_ONLY_REGEX,
        iterations=3,
    )
    sort_only_us = test_utils.measure_xprof_median_us(
        compiled,
        x,
        event_filter_regex=test_utils.VMEM_EXCLUDE_STAGING_REGEX,
        iterations=3,
    )
    self.assertGreater(stage_us, 0.2)
    self.assertGreater(sort_only_us, 0.1)
    self.assertAlmostEqual(sort_only_us, total_us - stage_us, delta=0.2)

  @parameterized.named_parameters(
      ("extremes_n100_f32_unstable", 100, jnp.float32, False),
      ("extremes_n100_f32_stable", 100, jnp.float32, True),
      ("extremes_n1500_i32_stable", 1500, jnp.int32, True),
  )
  def test_nonpow2_and_extremes(
      self, n: int, dtype: jnp.dtype, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_adversarial_input(n, "extremes", dtype=dtype, seed=55)
    actual = all_pairs_sort.pallas_all_pairs_sort_vmem(x, is_stable=is_stable)
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  @parameterized.named_parameters(
      ("special_n1_stable", 1, True),
      ("special_n100_unstable", 100, False),
      ("special_n100_stable", 100, True),
      ("special_n128_stable", 128, True),
      ("special_n129_stable", 129, True),
      ("special_n1500_stable", 1500, True),
  )
  def test_special_floats_and_all_int32_max(self, n: int, is_stable: bool):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(n, dtype=jnp.float32, seed=71)
    actual = all_pairs_sort.pallas_all_pairs_sort_vmem(x, is_stable=is_stable)
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

    x_max = jnp.full((n,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    actual_max = all_pairs_sort.pallas_all_pairs_sort_vmem(
        x_max, is_stable=is_stable
    )
    np.testing.assert_array_equal(np.asarray(actual_max), np.asarray(x_max))

  def test_8x128_rows_special_floats_stable(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(
        1024, dtype=jnp.float32, seed=73
    ).reshape((8, 128))
    actual = all_pairs_sort.pallas_all_pairs_sort_vmem(
        x, dimension=1, is_stable=True
    )
    expected = test_utils.reference_exact_sort(x, dimension=1, is_stable=True)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=True)


if __name__ == "__main__":
  absltest.main()
