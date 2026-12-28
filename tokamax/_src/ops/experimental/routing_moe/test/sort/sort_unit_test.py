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
"""Correctness tests for routing_sort with transpose-planar sort."""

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
    return rng.integers(-5, num_experts + 6, size=num_rows, dtype=np.int32)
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
    keys_u32 = np.array(
        [0, 5, 16, 17, (1 << 31), (1 << 32) - 1, 5], dtype=np.uint32
    )
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_u32, num_experts)
    rg, order, gs = jax.jit(lambda k: kernel.routing_sort(k, num_experts))(
        jnp.asarray(keys_u32)
    )
    np.testing.assert_array_equal(np.asarray(rg), ref_rg)
    np.testing.assert_array_equal(np.asarray(order), ref_ord)
    np.testing.assert_array_equal(np.asarray(gs), ref_gs)

  @parameterized.named_parameters(
      ("xla_one_hot_128", 128, 16, "random", "xla", "one_hot", True),
      ("xla_one_hot_1025", 1025, 64, "out_of_range", "xla", "one_hot", True),
      ("xla_one_hot_2048_no_rg", 2048, 513, "reverse", "xla", "one_hot", False),
      (
          "tp_512_sub_1k_rg",
          512,
          64,
          "out_of_range",
          "transpose_planar",
          "one_hot",
          True,
      ),
      (
          "tp_512_sub_1k_no_rg",
          512,
          64,
          "random",
          "transpose_planar",
          "one_hot",
          False,
      ),
      ("tp_1025", 1025, 512, "random", "transpose_planar", None, True),
      ("tp_4096_no_rg", 4096, 512, "reverse", "transpose_planar", None, False),
      ("tp_16384_eq", 16_384, 512, "all_equal", "transpose_planar", None, True),
      ("tp_40960", 40_960, 512, "random", "transpose_planar", None, False),
      ("tp_40960_rg", 40_960, 512, "out_of_range", None, None, True),
      ("tp_81920", 81_920, 512, "random", "transpose_planar", None, False),
      (
          "tp_262144_explicit",
          262_144,
          512,
          "random",
          "transpose_planar",
          "one_hot",
          False,
      ),
      (
          "tp_393216_past_256k",
          393_216,
          512,
          "random",
          "transpose_planar",
          "one_hot",
          False,
      ),
      (
          "default_sc_131072",
          131_072,
          512,
          "all_sentinel",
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
    if jax.default_backend() == "cpu" and (
        num_rows > 16_384 or sort_name == "transpose_planar"
    ):
      self.skipTest("TPU-only routing_sort case.")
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

  def test_eager_routing_sort_matches_reference(self):
    keys_np = _make_keys(80, 32, "out_of_range", seed=17)
    ref_rg, ref_ord, ref_gs = _reference_routing_sort(keys_np, 32)
    rg, order, gs = kernel.routing_sort(
        jnp.asarray(keys_np),
        32,
        need_row_group=True,
        keys_in_bounds=False,
        plan=plan_lib.RoutingSortPlan(),
    )
    np.testing.assert_array_equal(np.asarray(rg), ref_rg)
    np.testing.assert_array_equal(np.asarray(order), ref_ord)
    np.testing.assert_array_equal(np.asarray(gs), ref_gs)

  def test_invalid_inputs_raise(self):
    with self.assertRaisesRegex(ValueError, "1D topk_indices_flat"):
      kernel.routing_sort(jnp.zeros((2, 4), dtype=jnp.int32), 4)
    with self.assertRaisesRegex(ValueError, "integer topk_indices_flat"):
      kernel.routing_sort(jnp.zeros((4,), dtype=jnp.float32), 4)
    with self.assertRaisesRegex(ValueError, "0 <= num_experts"):
      kernel.routing_sort(jnp.zeros((4,), dtype=jnp.int32), -1)
    for num_rows in (0, 1, 16):
      with self.assertRaisesRegex(ValueError, "vmem_limit_bytes"):
        jax.eval_shape(
            lambda k: kernel.routing_sort(
                k, 4, plan=plan_lib.RoutingSortPlan(vmem_limit_bytes=0)
            ),
            jax.ShapeDtypeStruct((num_rows,), jnp.int32),
        )
      with self.assertRaisesRegex(ValueError, "vmem_usage_fraction"):
        jax.eval_shape(
            lambda k: kernel.routing_sort(
                k, 4, plan=plan_lib.RoutingSortPlan(vmem_usage_fraction=0.0)
            ),
            jax.ShapeDtypeStruct((num_rows,), jnp.int32),
        )
    tp_plan = plan_lib.RoutingSortPlan(
        sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR,
        vmem_limit_bytes=1,
    )
    for num_rows in (0, 1):
      rg, order, gs = jax.eval_shape(
          lambda k: kernel.routing_sort(k, 4, plan=tp_plan),
          jax.ShapeDtypeStruct((num_rows,), jnp.int32),
      )
      self.assertIsNotNone(rg)
      assert rg is not None
      self.assertEqual(rg.shape, (num_rows,))
      self.assertEqual(order.shape, (num_rows,))
      self.assertEqual(gs.shape, (4,))
    with self.assertRaisesRegex(ValueError, "cannot pack"):
      jax.eval_shape(
          lambda k: kernel.routing_sort(
              k,
              600_000,
              plan=plan_lib.RoutingSortPlan(
                  sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
              ),
          ),
          jax.ShapeDtypeStruct((262_144,), jnp.int32),
      )


if __name__ == "__main__":
  absltest.main()
