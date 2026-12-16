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
"""Correctness tests for routing_sort and histogram_factored_mxu."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.sort import kernel
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib

jax.config.parse_flags_with_absl()


def _reference_routing_sort(
    keys: np.ndarray, num_experts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes exact NumPy reference `(row_group, order, group_sizes)`."""
  keys_i64 = keys.astype(np.int64)
  if np.issubdtype(keys.dtype, np.unsignedinteger):
    in_bounds = keys <= np.uint64(num_experts)
  else:
    in_bounds = (keys_i64 >= 0) & (keys_i64 <= num_experts)
  clamped = np.where(in_bounds, keys_i64, num_experts).astype(np.int32)
  order = np.argsort(clamped, kind="stable").astype(np.int32)
  row_group = clamped[order]
  valid = clamped[clamped < num_experts]
  group_sizes = np.bincount(valid, minlength=num_experts).astype(np.int32)
  return row_group, order, group_sizes


def _make_keys(
    num_rows: int, num_experts: int, pattern: str, seed: int
) -> np.ndarray:
  """Generates 1D `int32` routing indices following `pattern`."""
  rng = np.random.default_rng(seed)
  if pattern == "random":
    return rng.integers(0, num_experts + 1, size=num_rows, dtype=np.int32)
  if pattern == "all_equal":
    val = min(3, num_experts)
    return np.full((num_rows,), val, dtype=np.int32)
  if pattern == "all_sentinel":
    return np.full((num_rows,), num_experts, dtype=np.int32)
  if pattern == "reverse":
    hi = max(1, num_experts)
    return (np.arange(num_rows, dtype=np.int32)[::-1] % (hi + 1)).astype(
        np.int32
    )
  if pattern == "out_of_range":
    vals = rng.integers(-5, num_experts + 6, size=num_rows, dtype=np.int32)
    return vals
  raise ValueError(f"Unknown pattern: {pattern}")


class RoutingSortUnitTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("empty", 0, 8),
      ("empty_no_experts", 0, 0),
      ("single_valid", 1, 8),
      ("single_no_experts", 1, 0),
      ("small_no_experts", 17, 0),
      ("small_one_expert", 17, 1),
  )
  def test_trivial_shapes(self, num_rows: int, num_experts: int):
    keys_np = _make_keys(num_rows, num_experts, "random", seed=1)
    if num_rows == 1 and num_experts == 8:
      keys_np = np.array([3], dtype=np.int32)
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, num_experts)
    keys = jnp.asarray(keys_np)
    for need_row_group in (True, False):
      rg, order, gs = jax.jit(
          lambda k, nrg=need_row_group: kernel.routing_sort(
              k, num_experts, need_row_group=nrg
          )
      )(keys)
      if need_row_group:
        np.testing.assert_array_equal(np.asarray(rg), ref_rg)
      else:
        self.assertIsNone(rg)
      np.testing.assert_array_equal(np.asarray(order), ref_ord)
      np.testing.assert_array_equal(np.asarray(gs), ref_gs)

  def test_wide_and_unsigned_dtypes_clamped(self):
    num_experts = 16

    def _check(keys_np: np.ndarray) -> None:
      ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, num_experts)
      rg, order, gs = jax.jit(lambda k: kernel.routing_sort(k, num_experts))(
          jnp.asarray(keys_np)
      )
      np.testing.assert_array_equal(np.asarray(rg), ref_rg)
      np.testing.assert_array_equal(np.asarray(order), ref_ord)
      np.testing.assert_array_equal(np.asarray(gs), ref_gs)

    _check(
        np.array([0, 5, 16, 17, (1 << 31), (1 << 32) - 1, 5], dtype=np.uint32)
    )
    with jax.enable_x64():
      _check(
          np.array(
              [0, 5, 16, (1 << 32) + 5, (1 << 63), (1 << 64) - 1, 5],
              dtype=np.uint64,
          )
      )
      _check(
          np.array(
              [-(1 << 63), -(1 << 32) + 5, -1, 0, 5, 16, (1 << 32) + 5],
              dtype=np.int64,
          )
      )

  @parameterized.named_parameters(
      ("xla_mxu_no_experts", 17, 0, "random", "xla", "factored_mxu", True),
      ("xla_one_hot_128", 128, 16, "random", "xla", "one_hot", True),
      ("xla_mxu_1025", 1025, 64, "out_of_range", "xla", "factored_mxu", True),
      ("xla_mxu_no_rg", 2048, 513, "reverse", "xla", "factored_mxu", False),
      (
          "sc_al_mxu_131075",
          131_075,
          512,
          "random",
          "sparsecore_aligned",
          "factored_mxu",
          True,
      ),
      (
          "sc_al_mxu_131075_no_rg",
          131_075,
          512,
          "all_equal",
          "sparsecore_aligned",
          "factored_mxu",
          False,
      ),
      (
          "sc_al_mxu_262148_sentinel",
          262_148,
          256,
          "all_sentinel",
          "sparsecore_aligned",
          "factored_mxu",
          True,
      ),
      (
          "default_large_655360",
          655_360,
          512,
          "random",
          None,
          None,
          False,
      ),
  )
  def test_routing_sort_matches_reference(
      self,
      num_rows: int,
      num_experts: int,
      pattern: str,
      sort_name: str | None,
      hist_name: str | None,
      need_row_group: bool,
  ):
    if jax.default_backend() == "cpu" and num_rows > 16_384:
      self.skipTest("Large routing_sort cases run on TPU targets.")
    keys_np = _make_keys(num_rows, num_experts, pattern, seed=42)
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, num_experts)
    sort_plan = plan_lib.RoutingSortPlan(
        sort_backend=(
            None
            if sort_name is None
            else plan_lib.RoutingSortBackend(sort_name)
        ),
        histogram_backend=(
            None
            if hist_name is None
            else plan_lib.RoutingHistogramBackend(hist_name)
        ),
        sc_pad_alignment=16 if sort_name == "sparsecore_aligned" else None,
    )
    in_bounds_opts = (False,) if pattern == "out_of_range" else (False, True)
    keys = jnp.asarray(keys_np)
    for keys_in_bounds in in_bounds_opts:
      rg, order, gs = jax.jit(
          lambda k, kib=keys_in_bounds: kernel.routing_sort(
              k,
              num_experts,
              need_row_group=need_row_group,
              keys_in_bounds=kib,
              plan=sort_plan,
          )
      )(keys)
      if need_row_group:
        np.testing.assert_array_equal(np.asarray(rg), ref_rg)
      else:
        self.assertIsNone(rg)
      np.testing.assert_array_equal(np.asarray(order), ref_ord)
      np.testing.assert_array_equal(np.asarray(gs), ref_gs)

  def test_sc_aligned_on_cpu_small_unaligned(self):
    keys_np = _make_keys(53, 37, "out_of_range", seed=7)
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, 37)
    sort_plan = plan_lib.RoutingSortPlan(
        sort_backend=plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
        histogram_backend=plan_lib.RoutingHistogramBackend.FACTORED_MXU,
        sc_pad_alignment=16,
    )
    rg, order, gs = jax.jit(
        lambda k: kernel.routing_sort(k, 37, plan=sort_plan)
    )(jnp.asarray(keys_np))
    np.testing.assert_array_equal(np.asarray(rg), ref_rg)
    np.testing.assert_array_equal(np.asarray(order), ref_ord)
    np.testing.assert_array_equal(np.asarray(gs), ref_gs)

  @parameterized.named_parameters(
      ("empty_rows", 0, 8, None),
      ("empty_experts", 64, 0, None),
      ("empty_both", 0, 0, None),
      ("e1", 64, 1, None),
      ("e33", 256, 33, None),
      ("e512_custom_lo", 256, 512, 3),
      ("e2048", 512, 2048, None),
  )
  def test_histogram_factored_mxu(
      self, num_rows: int, num_experts: int, lo_bits: int | None
  ):
    keys_np = _make_keys(num_rows, num_experts, "out_of_range", seed=11)
    _, _, ref_gs = _reference_routing_sort(keys_np, num_experts)
    got = jax.jit(
        lambda k: kernel.histogram_factored_mxu(k, num_experts, lo_bits=lo_bits)
    )(jnp.asarray(keys_np))
    np.testing.assert_array_equal(np.asarray(got), ref_gs)

  def test_histogram_factored_mxu_non_int32_dtypes(self):
    num_experts = 16

    def _check(keys_np: np.ndarray) -> None:
      _, _, ref_gs = _reference_routing_sort(keys_np, num_experts)
      got = jax.jit(lambda k: kernel.histogram_factored_mxu(k, num_experts))(
          jnp.asarray(keys_np)
      )
      self.assertEqual(got.dtype, jnp.int32)
      np.testing.assert_array_equal(np.asarray(got), ref_gs)

    _check(np.array([-5, -1, 0, 5, 15, 16, 17, 5], dtype=np.int16))
    _check(np.array([0, 5, 15, 16, 65535, 5], dtype=np.uint16))
    _check(
        np.array([0, 5, 16, 17, (1 << 31), (1 << 32) - 1, 5], dtype=np.uint32)
    )
    with jax.enable_x64():
      _check(
          np.array(
              [0, 5, 16, (1 << 32) + 5, (1 << 63), (1 << 64) - 1, 5],
              dtype=np.uint64,
          )
      )
      _check(
          np.array(
              [-(1 << 63), -(1 << 32) + 5, -1, 0, 5, 16, (1 << 32) + 5],
              dtype=np.int64,
          )
      )

  def test_eager_routing_sort_and_histogram_match_reference(self):
    keys_np = _make_keys(80, 37, "out_of_range", seed=17)
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, 37)
    keys = jnp.asarray(keys_np)
    rg, order, gs = kernel.routing_sort(
        keys,
        37,
        need_row_group=True,
        keys_in_bounds=False,
        plan=plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
            histogram_backend=plan_lib.RoutingHistogramBackend.FACTORED_MXU,
            sc_pad_alignment=16,
        ),
    )
    np.testing.assert_array_equal(np.asarray(rg), ref_rg)
    np.testing.assert_array_equal(np.asarray(order), ref_ord)
    np.testing.assert_array_equal(np.asarray(gs), ref_gs)
    np.testing.assert_array_equal(
        np.asarray(kernel.histogram_factored_mxu(keys, 37, lo_bits=3)), ref_gs
    )

  def test_invalid_inputs_raise(self):
    with self.assertRaisesRegex(ValueError, "1D topk_indices_flat"):
      kernel.routing_sort(jnp.zeros((2, 4), dtype=jnp.int32), 4)
    with self.assertRaisesRegex(ValueError, "1D topk_indices_flat"):
      kernel.histogram_factored_mxu(jnp.zeros((2, 4), dtype=jnp.int32), 4)
    with self.assertRaisesRegex(ValueError, "1D topk_indices_flat"):
      kernel.histogram_factored_mxu(jnp.zeros((), dtype=jnp.int32), 4)
    with self.assertRaisesRegex(ValueError, "integer topk_indices_flat"):
      kernel.histogram_factored_mxu(jnp.zeros((4,), dtype=jnp.float32), 4)
    with self.assertRaisesRegex(ValueError, "integer topk_indices_flat"):
      kernel.routing_sort(jnp.zeros((4,), dtype=jnp.float32), 4)
    with self.assertRaisesRegex(ValueError, "0 <= num_experts"):
      kernel.routing_sort(jnp.zeros((4,), dtype=jnp.int32), -1)
    for num_rows in (0, 1):
      for bad_align in (0, -8):
        with self.assertRaisesRegex(
            ValueError, "sc_pad_alignment .* must be positive"
        ):
          kernel.routing_sort(
              jnp.zeros((num_rows,), dtype=jnp.int32),
              4,
              plan=plan_lib.RoutingSortPlan(sc_pad_alignment=bad_align),
          )
    too_many = plan_lib.max_exact_f32_count() + 1
    big_keys = jax.ShapeDtypeStruct((too_many,), jnp.int32)
    mxu_plan = plan_lib.RoutingSortPlan(
        histogram_backend=plan_lib.RoutingHistogramBackend.FACTORED_MXU
    )
    with self.assertRaisesRegex(ValueError, "FACTORED_MXU supports num_rows"):
      jax.eval_shape(lambda k: kernel.histogram_factored_mxu(k, 4), big_keys)
    with self.assertRaisesRegex(ValueError, "FACTORED_MXU supports num_rows"):
      jax.eval_shape(
          lambda k: kernel.routing_sort(k, 4, plan=mxu_plan), big_keys
      )


if __name__ == "__main__":
  absltest.main()
