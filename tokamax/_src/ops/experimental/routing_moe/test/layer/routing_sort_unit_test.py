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
"""Unit parity tests for general-shape MoE routing sort."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
# Keep jax.experimental.pallas for tokamax's jax>=0.12.0 compatibility.
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.layer import routing_sort

jax.config.parse_flags_with_absl()


def _make_keys(
    n: int,
    num_experts: int,
    *,
    seed: int = 0,
    padded_frac: float = 0.0,
    pattern: str = "random",
) -> jax.Array:
  rng = np.random.default_rng(seed)
  if n == 0:
    return jnp.empty((0,), dtype=jnp.int32)
  if num_experts == 0:
    return jnp.zeros((n,), dtype=jnp.int32)
  if pattern == "random":
    arr = rng.integers(0, num_experts, size=(n,), dtype=np.int32)
  elif pattern == "all_equal":
    arr = np.full((n,), min(7, num_experts - 1), dtype=np.int32)
  elif pattern == "all_sentinel":
    arr = np.full((n,), num_experts, dtype=np.int32)
  elif pattern == "reverse":
    arr = (np.arange(n - 1, -1, -1, dtype=np.int32)) % num_experts
  elif pattern == "skewed":
    hot = rng.integers(0, min(4, num_experts), size=(n,), dtype=np.int32)
    cold = rng.integers(0, num_experts, size=(n,), dtype=np.int32)
    arr = np.where(rng.random(n) < 0.7, hot, cold).astype(np.int32)
  else:
    raise ValueError(f"Unknown pattern: {pattern}")
  if padded_frac > 0.0:
    pad_mask = rng.random(n) < padded_frac
    arr = np.where(pad_mask, num_experts, arr).astype(np.int32)
  return jnp.asarray(arr, dtype=jnp.int32)


@functools.cache
def _jitted_all_pairs(num_experts: int, emit_row_group: bool, interpret: bool):
  return jax.jit(
      lambda k: routing_sort.sort_all_pairs_tpu(
          k, num_experts, emit_row_group=emit_row_group, interpret=interpret
      )
  )


@functools.cache
def _jitted_dispatch(num_experts: int, need_row_group: bool):
  return jax.jit(
      lambda k: routing_sort.sort_routing_indices(
          k, num_experts, need_row_group=need_row_group
      )
  )


@functools.cache
def _jitted_factored_mxu(num_experts: int):
  return jax.jit(lambda k: routing_sort.histogram_factored_mxu(k, num_experts))


@functools.cache
def _jitted_xla_reference(num_experts: int):
  return jax.jit(lambda k: routing_sort.sort_xla_reference(k, num_experts))


class RoutingSortUnitTest(parameterized.TestCase):

  def _assert_matches_reference(
      self,
      keys: jax.Array,
      num_experts: int,
      got_row_group: jax.Array | None,
      got_order: jax.Array,
      got_group_sizes: jax.Array,
      *,
      check_row_group: bool = True,
  ) -> None:
    keys_np = np.asarray(keys, dtype=np.int32)
    expected_order = np.argsort(keys_np, kind="stable").astype(np.int32)
    expected_row_group = keys_np[expected_order]
    valid = keys_np[(keys_np >= 0) & (keys_np < num_experts)]
    expected_group_sizes = np.bincount(valid, minlength=num_experts).astype(
        np.int32
    )
    np.testing.assert_array_equal(np.asarray(got_order), expected_order)
    np.testing.assert_array_equal(
        np.asarray(got_group_sizes), expected_group_sizes
    )
    if check_row_group:
      self.assertIsNotNone(got_row_group)
      np.testing.assert_array_equal(
          np.asarray(got_row_group), expected_row_group
      )
    else:
      self.assertIsNone(got_row_group)

  @parameterized.product(
      shape_cfg=[
          (0, 128),
          (1, 128),
          (10, 512),
          (40, 512),
          (44, 513),
          (64, 256),
          (80, 512),
          (120, 512),
          (127, 256),
          (128, 256),
          (129, 256),
          (160, 512),
          (200, 1),
          (256, 128),
          (320, 512),
          (512, 160),
          (640, 512),
          (704, 513),
          (1023, 512),
          (1024, 512),
          (80, 2048),
      ],
      pattern=["random", "all_equal", "all_sentinel", "reverse", "skewed"],
      emit_row_group=[True, False],
  )
  def test_all_pairs_bit_exact(
      self,
      shape_cfg: tuple[int, int],
      pattern: str,
      emit_row_group: bool,
  ):
    n, num_experts = shape_cfg
    is_tpu = jax.default_backend() == "tpu"
    keys = _make_keys(
        n,
        num_experts,
        seed=n * 31 + num_experts,
        padded_frac=0.25 if pattern == "random" else 0.0,
        pattern=pattern,
    )
    fn = _jitted_all_pairs(num_experts, emit_row_group, not is_tpu)
    row_group, order, group_sizes = fn(keys)
    self._assert_matches_reference(
        keys,
        num_experts,
        row_group,
        order,
        group_sizes,
        check_row_group=emit_row_group,
    )

  @parameterized.product(
      shape_cfg=[
          (0, 128),
          (1, 128),
          (40, 512),
          (44, 513),
          (200, 1),
          (256, 128),
          (704, 513),
          (1024, 512),
          (1025, 256),
          (2048, 256),
          (2560, 512),
          (4096, 128),
          (8192, 128),
          (16384, 128),
          (16385, 512),
          (20480, 512),
          (40960, 512),
          (65536, 256),
          (81920, 512),
          (131071, 512),
          (131072, 128),
          (131075, 513),
          (163840, 512),
          (180224, 512),
          (655360, 512),
          (4096, 2048),
          (4096, 600_000),
      ],
      need_row_group=[True, False],
  )
  def test_sort_routing_indices_bit_exact(
      self,
      shape_cfg: tuple[int, int],
      need_row_group: bool,
  ):
    n, num_experts = shape_cfg
    keys = _make_keys(
        n, num_experts, seed=n + num_experts, padded_frac=0.2, pattern="skewed"
    )
    row_group, order, group_sizes = _jitted_dispatch(
        num_experts, need_row_group
    )(keys)
    self._assert_matches_reference(
        keys,
        num_experts,
        row_group,
        order,
        group_sizes,
        check_row_group=need_row_group,
    )

  @parameterized.parameters(
      (0, 128),
      (40, 0),
      (40, 512),
      (44, 513),
      (200, 1),
      (2048, 16),
      (2048, 32),
      (2048, 33),
      (2048, 256),
      (2048, 1024),
      (2048, 1025),
      (81920, 512),
      (81920, 2048),
      (163840, 512),
  )
  def test_factored_mxu_histogram_bit_exact(self, n: int, num_experts: int):
    keys = _make_keys(
        n, num_experts, seed=n * 7 + num_experts, padded_frac=0.25,
        pattern="skewed",
    )
    got = _jitted_factored_mxu(num_experts)(keys)
    ref = jax.nn.one_hot(keys, num_experts, dtype=jnp.int32).sum(axis=0)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

  @parameterized.product(
      shape_cfg=[
          (2048, 200_000),
          (4096, 200_000),
          (8192, 200_000),
          (262144, 512),
      ],
      emit_row_group=[True, False],
  )
  def test_transpose_planar_fused_direct(
      self, shape_cfg: tuple[int, int], emit_row_group: bool
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU.")
    n, num_experts = shape_cfg
    keys = _make_keys(
        n, num_experts, seed=n + num_experts, padded_frac=0.1, pattern="random"
    )
    got_row_group, got_order = jax.jit(
        lambda k: routing_sort.sort_transpose_planar_fused_tpu(
            k, num_experts, emit_row_group=emit_row_group
        )
    )(keys)
    keys_np = np.asarray(keys, dtype=np.int32)
    expected_order = np.argsort(keys_np, kind="stable").astype(np.int32)
    np.testing.assert_array_equal(np.asarray(got_order), expected_order)
    if emit_row_group:
      self.assertIsNotNone(got_row_group)
      np.testing.assert_array_equal(
          np.asarray(got_row_group), keys_np[expected_order]
      )
    else:
      self.assertIsNone(got_row_group)

  @parameterized.parameters(
      (1, 16),
      (44, 64),
      (200, 64),
      (2000, 64),
      (20000, 64),
      (131075, 64),
  )
  def test_out_of_range_keys_clamped_to_sentinel(
      self, n: int, num_experts: int
  ):
    rng = np.random.default_rng(n * 13 + num_experts)
    arr = rng.integers(0, num_experts, size=(n,), dtype=np.int32)
    bad_vals = np.array(
        [-1, -100, num_experts, num_experts + 1, num_experts + 2, 0x7FFFFFFF],
        dtype=np.int32,
    )
    count = min(n, bad_vals.size)
    arr[:count] = bad_vals[:count]
    keys = jnp.asarray(arr, dtype=jnp.int32)
    clamped = jnp.asarray(
        np.where((arr >= 0) & (arr <= num_experts), arr, num_experts),
        dtype=jnp.int32,
    )
    got_row_group, got_order, got_group_sizes = _jitted_dispatch(
        num_experts, True
    )(keys)
    self._assert_matches_reference(
        clamped, num_experts, got_row_group, got_order, got_group_sizes
    )

  @parameterized.parameters((44, 64), (200, 64))
  def test_all_pairs_out_of_range_keys_clamped(self, n: int, num_experts: int):
    is_tpu = jax.default_backend() == "tpu"
    rng = np.random.default_rng(n * 17 + num_experts)
    arr = rng.integers(0, num_experts, size=(n,), dtype=np.int32)
    arr[:6] = np.array(
        [-1, -42, num_experts, num_experts + 1, num_experts + 5, 0x7FFFFFFF],
        dtype=np.int32,
    )
    keys = jnp.asarray(arr, dtype=jnp.int32)
    clamped = jnp.asarray(
        np.where((arr >= 0) & (arr <= num_experts), arr, num_experts),
        dtype=jnp.int32,
    )
    got_row_group, got_order, got_group_sizes = _jitted_all_pairs(
        num_experts, True, not is_tpu
    )(keys)
    self._assert_matches_reference(
        clamped, num_experts, got_row_group, got_order, got_group_sizes
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="dispatch_2d",
          fn=routing_sort.sort_routing_indices,
          shape=(1, 10),
          dtype=jnp.int32,
          num_experts=16,
          regex="1D topk_indices_flat",
      ),
      dict(
          testcase_name="dispatch_float",
          fn=routing_sort.sort_routing_indices,
          shape=(16,),
          dtype=jnp.float32,
          num_experts=16,
          regex="integer topk_indices_flat",
      ),
      dict(
          testcase_name="dispatch_negative_experts",
          fn=routing_sort.sort_routing_indices,
          shape=(16,),
          dtype=jnp.int32,
          num_experts=-1,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="all_pairs_2d",
          fn=routing_sort.sort_all_pairs_tpu,
          shape=(2, 4),
          dtype=jnp.int32,
          num_experts=16,
          regex="1D topk_indices_flat",
      ),
      dict(
          testcase_name="all_pairs_bool",
          fn=routing_sort.sort_all_pairs_tpu,
          shape=(16,),
          dtype=jnp.bool_,
          num_experts=16,
          regex="integer topk_indices_flat",
      ),
      dict(
          testcase_name="all_pairs_negative_experts",
          fn=routing_sort.sort_all_pairs_tpu,
          shape=(16,),
          dtype=jnp.int32,
          num_experts=-1,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="tp_fused_2d",
          fn=routing_sort.sort_transpose_planar_fused_tpu,
          shape=(2, 1024),
          dtype=jnp.int32,
          num_experts=16,
          regex="1D topk_indices_flat",
      ),
      dict(
          testcase_name="tp_fused_negative_experts",
          fn=routing_sort.sort_transpose_planar_fused_tpu,
          shape=(2048,),
          dtype=jnp.int32,
          num_experts=-1,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="hist_2d",
          fn=routing_sort.histogram_factored_mxu,
          shape=(16, 4),
          dtype=jnp.int32,
          num_experts=64,
          regex="1D topk_indices_flat",
      ),
      dict(
          testcase_name="hist_negative_experts",
          fn=routing_sort.histogram_factored_mxu,
          shape=(16,),
          dtype=jnp.int32,
          num_experts=-1,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="ref_2d",
          fn=routing_sort.sort_xla_reference,
          shape=(2, 8),
          dtype=jnp.int32,
          num_experts=16,
          regex="1D topk_indices_flat",
      ),
      dict(
          testcase_name="ref_negative_experts",
          fn=routing_sort.sort_xla_reference,
          shape=(16,),
          dtype=jnp.int32,
          num_experts=-1,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="dispatch_experts_overflow",
          fn=routing_sort.sort_routing_indices,
          shape=(16,),
          dtype=jnp.int32,
          num_experts=1 << 31,
          regex="0 <= num_experts",
      ),
      dict(
          testcase_name="all_pairs_too_large",
          fn=routing_sort.sort_all_pairs_tpu,
          shape=(1025,),
          dtype=jnp.int32,
          num_experts=16,
          regex="N <= 1024",
      ),
      dict(
          testcase_name="tp_fused_too_small",
          fn=routing_sort.sort_transpose_planar_fused_tpu,
          shape=(1024,),
          dtype=jnp.int32,
          num_experts=16,
          regex="1024 < N <= 262144",
      ),
      dict(
          testcase_name="tp_fused_too_large",
          fn=routing_sort.sort_transpose_planar_fused_tpu,
          shape=(262145,),
          dtype=jnp.int32,
          num_experts=16,
          regex="1024 < N <= 262144",
      ),
      dict(
          testcase_name="tp_fused_unpackable",
          fn=routing_sort.sort_transpose_planar_fused_tpu,
          shape=(2048,),
          dtype=jnp.int32,
          num_experts=2_000_000,
          regex="Cannot pack",
      ),
  )
  def test_invalid_inputs_raise_value_error(
      self, fn, shape: tuple[int, ...], dtype, num_experts: int, regex: str
  ):
    keys = jnp.zeros(shape, dtype=dtype)
    with self.assertRaisesRegex(ValueError, regex):
      fn(keys, num_experts)

  @parameterized.product(
      shape_cfg=[(2560, 512), (20480, 512), (131075, 513)],
      pattern=["all_equal", "all_sentinel", "reverse"],
  )
  def test_sort_routing_indices_large_patterns(
      self, shape_cfg: tuple[int, int], pattern: str
  ):
    n, num_experts = shape_cfg
    keys = _make_keys(n, num_experts, seed=n + num_experts, pattern=pattern)
    row_group, order, group_sizes = _jitted_dispatch(num_experts, True)(keys)
    self._assert_matches_reference(
        keys, num_experts, row_group, order, group_sizes
    )

  @parameterized.product(
      shape_cfg=[(40, 16_777_215), (200, 2_100_000)],
      emit_row_group=[True, False],
  )
  def test_all_pairs_unpacked_fallback(
      self, shape_cfg: tuple[int, int], emit_row_group: bool
  ):
    is_tpu = jax.default_backend() == "tpu"
    n, num_experts = shape_cfg
    keys = _make_keys(n, num_experts, seed=42, padded_frac=0.1)
    row_group, order, group_sizes = _jitted_all_pairs(
        num_experts, emit_row_group, not is_tpu
    )(keys)
    self._assert_matches_reference(
        keys,
        num_experts,
        row_group,
        order,
        group_sizes,
        check_row_group=emit_row_group,
    )

  def test_uint32_high_bit_keys_clamped_before_int32_cast(self):
    is_tpu = jax.default_backend() == "tpu"
    num_experts = 16
    raw = np.array([3, 0x80000001, 0, 0xFFFFFFFF, 16, 17], dtype=np.uint32)
    keys = jnp.asarray(raw, dtype=jnp.uint32)
    clamped = jnp.asarray([3, 16, 0, 16, 16, 16], dtype=jnp.int32)
    got_row_group, got_order, got_group_sizes = _jitted_all_pairs(
        num_experts, True, not is_tpu
    )(keys)
    self._assert_matches_reference(
        clamped, num_experts, got_row_group, got_order, got_group_sizes
    )

  def test_zero_experts_succeeds(self):
    is_tpu = jax.default_backend() == "tpu"
    keys = jnp.asarray([-1, 0, 5, 100], dtype=jnp.int32)
    row_group, order, group_sizes = _jitted_all_pairs(0, True, not is_tpu)(keys)
    self.assertIsNotNone(row_group)
    np.testing.assert_array_equal(np.asarray(row_group), np.zeros((4,)))
    np.testing.assert_array_equal(np.asarray(order), np.arange(4))
    self.assertEqual(group_sizes.shape, (0,))

  @parameterized.parameters((0, 16), (1, 16), (44, 64), (200, 1), (256, 32))
  def test_sort_xla_reference_bit_exact(self, n: int, num_experts: int):
    keys = _make_keys(
        n, num_experts, seed=n * 19 + num_experts, padded_frac=0.2
    )
    row_group, order, group_sizes = _jitted_xla_reference(num_experts)(keys)
    self._assert_matches_reference(
        keys, num_experts, row_group, order, group_sizes
    )

  def test_sort_xla_reference_clamps_out_of_range_keys(self):
    num_experts = 16
    arr = np.array([-10, -1, 0, 5, 16, 17, 0x7FFFFFFF], dtype=np.int32)
    keys = jnp.asarray(arr, dtype=jnp.int32)
    clamped = jnp.asarray(
        np.where((arr >= 0) & (arr <= num_experts), arr, num_experts),
        dtype=jnp.int32,
    )
    row_group, order, group_sizes = _jitted_xla_reference(num_experts)(keys)
    self._assert_matches_reference(
        clamped, num_experts, row_group, order, group_sizes
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_v5e",
          chip=pltpu.ChipVersion.TPU_V5E,
          expected_threshold=262144,
          expected_sc_lanes=None,
      ),
      dict(
          testcase_name="tpu_v6e",
          chip=pltpu.ChipVersion.TPU_V6E,
          expected_threshold=262144,
          expected_sc_lanes=8,
      ),
      dict(
          testcase_name="tpu_7x",
          chip=pltpu.ChipVersion.TPU_7X,
          expected_threshold=131072,
          expected_sc_lanes=16,
      ),
      dict(
          testcase_name="tpu_8i",
          chip=pltpu.ChipVersion.TPU_8I,
          expected_threshold=131072,
          expected_sc_lanes=None,
      ),
  )
  def test_tpu_info_tier_thresholds(
      self,
      chip: pltpu.ChipVersion,
      expected_threshold: int,
      expected_sc_lanes: int | None,
  ):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(
        routing_sort._sc_sort_threshold(tpu_info), expected_threshold
    )
    self.assertEqual(
        routing_sort._get_dedicated_sparsecore_lanes(tpu_info),
        expected_sc_lanes,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="sparsecore_aligned",
          n=131075,
          num_experts=513,
          seed=11,
          pattern="skewed",
          need_row_group=True,
      ),
      dict(
          testcase_name="unpacked_fallback",
          n=4096,
          num_experts=600_000,
          seed=13,
          pattern="random",
          need_row_group=False,
      ),
  )
  def test_tpu_info_explicit_dispatch(
      self,
      n: int,
      num_experts: int,
      seed: int,
      pattern: str,
      need_row_group: bool,
  ):
    tpu_v7 = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    keys = _make_keys(n, num_experts, seed=seed, pattern=pattern)
    row_group, order, group_sizes = routing_sort.sort_routing_indices(
        keys, num_experts, need_row_group=need_row_group, tpu_info=tpu_v7
    )
    self._assert_matches_reference(
        keys,
        num_experts,
        row_group,
        order,
        group_sizes,
        check_row_group=need_row_group,
    )


if __name__ == "__main__":
  absltest.main()
