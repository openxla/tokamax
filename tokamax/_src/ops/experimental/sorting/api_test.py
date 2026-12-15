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
"""Tests and ArgSpec benchmarks for Sort public API and TPU operators."""

import gc
import math
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
import jax.numpy as jnp
import numpy as np
from tokamax._src import config as tokamax_config
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.experimental.sorting import api
from tokamax._src.ops.experimental.sorting import arg_specs
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import hbm_sample_sort
from tokamax._src.ops.experimental.sorting import test_utils
from tokamax._src.ops.experimental.sorting import vmem_utils


class ApiSortTest(parameterized.TestCase):

  def tearDown(self):
    super().tearDown()
    gc.collect()

  def test_xla_implementation(self):
    rng = np.random.default_rng(42)
    x = rng.standard_normal(512).astype(np.float32)
    out = api.sort(jnp.asarray(x), implementation="xla")
    np.testing.assert_array_equal(np.asarray(out), np.sort(x))

  def test_default_dispatch(self):
    rng = np.random.default_rng(42)
    x = rng.standard_normal(512).astype(np.float32)
    out = api.sort(jnp.asarray(x))
    np.testing.assert_array_equal(np.asarray(out), np.sort(x))

  def test_registered_implementations(self):
    self.assertIn("xla", api.IMPLEMENTATIONS)
    self.assertNotIn("mosaic_tpu", api.IMPLEMENTATIONS)
    if test_utils.is_tpu():
      self.assertIn("mosaic_tpu_vmem", api.IMPLEMENTATIONS)
      self.assertIn("mosaic_tpu_hbm", api.IMPLEMENTATIONS)
    with self.assertRaisesRegex(ValueError, "Unsupported implementation"):
      api.sort(
          jnp.ones(16, dtype=jnp.float32),
          implementation=cast(Any, "mosaic_tpu"),
      )
    with self.assertRaisesRegex(ValueError, "Unsupported implementation"):
      api.sort(
          jnp.ones(16, dtype=jnp.float32),
          implementation=cast(Any, ("bogus_impl", "xla")),
      )

  def test_default_dispatch_crossovers_and_symbolic_shapes(self):
    def _sel(shape, *, is_stable=False):
      return api._select_default_implementations(
          cast(Any, jax.ShapeDtypeStruct(shape, jnp.float32)),
          is_stable=is_stable,
      )

    if "mosaic_tpu_vmem" in api.IMPLEMENTATIONS:
      self.assertEqual(_sel((2, 2048)), ("xla",))
      self.assertEqual(_sel((2, 2049)), ("mosaic_tpu_vmem", "xla"))
      self.assertEqual(_sel((1_048_576,)), ("mosaic_tpu_vmem", "xla"))
      self.assertEqual(_sel((1_048_577,)), ("xla",))
      self.assertEqual(
          _sel((3_145_727,), is_stable=True),
          ("xla",),
      )
      self.assertEqual(
          _sel((3_145_728,), is_stable=True),
          ("mosaic_tpu_hbm", "xla"),
      )
      self.assertEqual(
          _sel((6_291_455,), is_stable=False),
          ("xla",),
      )
      self.assertEqual(
          _sel((6_291_456,), is_stable=False),
          ("mosaic_tpu_hbm", "xla"),
      )
    (n_sym,) = export.symbolic_shape("n", constraints=("n >= 1",))
    self.assertEqual(_sel((n_sym,)), ("xla",))

    # Symbolic shapes fall back cleanly to XLA in `api.sort` while explicit
    # Pallas ops raise `NotImplementedError`.
    exported = export.export(jax.jit(api.sort))(
        jax.ShapeDtypeStruct((n_sym,), jnp.float32)
    )
    x = jnp.array([3.0, -2.0, 0.5, -0.5], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(exported.call(x)), np.sort(np.asarray(x))
    )
    if "mosaic_tpu_vmem" in api.IMPLEMENTATIONS:
      for impl in ("mosaic_tpu_vmem", "mosaic_tpu_hbm"):
        with self.assertRaisesRegex(NotImplementedError, "symbolic shapes"):
          export.export(
              jax.jit(
                  lambda a, im=impl: api.sort(
                      a, implementation=cast(api.Implementation, im)
                  )
              )
          )(jax.ShapeDtypeStruct((n_sym,), jnp.float32))

  def test_cpu_explicit_tpu_impl_raises(self):
    if test_utils.is_tpu():
      self.skipTest("CPU-only device check test")
    cpu_dev = jax.devices()[0]
    for impl in ("mosaic_tpu_vmem", "mosaic_tpu_hbm"):
      if impl in api.IMPLEMENTATIONS:
        self.assertFalse(api.IMPLEMENTATIONS[impl].supported_on(cpu_dev))
        with self.assertRaises(NotImplementedError):
          api.sort(
              jnp.ones(16, dtype=jnp.float32),
              implementation=cast(api.Implementation, impl),
          )
      else:
        with self.assertRaisesRegex(ValueError, "Unsupported implementation"):
          api.sort(
              jnp.ones(16, dtype=jnp.float32),
              implementation=cast(api.Implementation, impl),
          )

  def test_fallback_sequence(self):
    def _raising_impl(x, **kwargs):
      del x, kwargs
      raise NotImplementedError("Intentional test fallback")

    rng = np.random.default_rng(42)
    x = rng.standard_normal(256).astype(np.float32)
    out = api.sort(jnp.asarray(x), implementation=[_raising_impl, "xla"])
    np.testing.assert_array_equal(np.asarray(out), np.sort(x))
    with self.assertRaisesRegex(
        NotImplementedError, "No supported sorting implementation"
    ):
      api.sort(jnp.asarray(x), implementation=[_raising_impl, _raising_impl])

  def test_count_mismatches_on_device_detects_subnormals_without_daz(self):
    # `check_bits=False` must still distinguish subnormals from `±0.0` on TPU.
    sub_f32_1d = jnp.asarray(
        np.array([0x00000001, 0x80000001], dtype=np.uint32).view(np.float32)
    )
    zeros_f32 = jnp.zeros((2,), dtype=jnp.float32)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                sub_f32_1d, zeros_f32, check_bits=False
            )
        ),
        2,
    )
    # `-0.0` vs `+0.0` and different NaN payloads still match when unstable.
    neg_zero_and_qnan = jnp.asarray(
        np.array([0x80000000, 0x7FC00000], dtype=np.uint32).view(np.float32)
    )
    pos_zero_and_snan = jnp.asarray(
        np.array([0x00000000, 0xFF800001], dtype=np.uint32).view(np.float32)
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                neg_zero_and_qnan, pos_zero_and_snan, check_bits=False
            )
        ),
        0,
    )
    sub_bf16 = jnp.asarray(
        np.array([0x0001, 0x807F], dtype=np.uint16).view(jnp.bfloat16)
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                sub_bf16,
                jnp.zeros((2,), dtype=jnp.bfloat16),
                check_bits=False,
            )
        ),
        2,
    )

  def test_empty_implementation_sequence_and_scalar_input_errors(self):
    with self.assertRaisesRegex(ValueError, "must not be an empty sequence"):
      api.sort(jnp.ones(16, dtype=jnp.float32), implementation=())
    with self.assertRaises((TypeError, ValueError)):
      api.sort(jnp.asarray(1.0, dtype=jnp.float32))

  def test_trivial_shapes_and_odd_bf16_stable_assertion(self):
    x_one = jnp.array([3.5], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(api.sort(x_one)), np.asarray(x_one)
    )
    x_zero_batch = jnp.zeros((0, 256), dtype=jnp.float32)
    self.assertEqual(api.sort(x_zero_batch).shape, (0, 256))
    if test_utils.is_tpu():
      self.assertEqual(
          api.sort(x_zero_batch, implementation="mosaic_tpu_vmem").shape,
          (0, 256),
      )
      np.testing.assert_array_equal(
          np.asarray(api.sort(x_one, implementation="mosaic_tpu_vmem")),
          np.asarray(x_one),
      )
    x_bf16_odd = jnp.asarray(
        np.array([-0.0, 0.0, 1.5, -2.0, np.nan], dtype=np.float32),
        dtype=jnp.bfloat16,
    )
    expected = jax.lax.sort(x_bf16_odd, dimension=-1, is_stable=True)
    test_utils.assert_sorted_matches_xla(
        api.sort(x_bf16_odd, is_stable=True), expected, is_stable=True
    )

  @parameterized.named_parameters(
      ("f32_unstable", jnp.float32, False),
      ("f32_stable", jnp.float32, True),
      ("i32_unstable", jnp.int32, False),
      ("i32_stable", jnp.int32, True),
  )
  def test_explicit_tpu_vmem_and_hbm_dispatch(
      self, dtype: jnp.dtype, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x_vmem = (
        test_utils.make_duplicate_input((2048,), dtype=dtype, seed=11)
        if is_stable
        else test_utils.make_random_input((2048,), dtype=dtype, seed=11)
    )
    out_vmem = api.sort(
        x_vmem, is_stable=is_stable, implementation="mosaic_tpu_vmem"
    )
    exp_vmem = jax.lax.sort(x_vmem, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(
        out_vmem, exp_vmem, is_stable=is_stable
    )

    x_hbm = (
        test_utils.make_duplicate_input((2_000_000,), dtype=dtype, seed=22)
        if is_stable
        else test_utils.make_random_input((2_000_000,), dtype=dtype, seed=22)
    )
    out_hbm = api.sort(
        x_hbm, is_stable=is_stable, implementation="mosaic_tpu_hbm"
    )
    exp_hbm = jax.lax.sort(x_hbm, dimension=-1, is_stable=is_stable)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            out_hbm, exp_hbm, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  def test_tpu_size_boundaries_and_vmem_to_hbm_fallback(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    vmem_op = api.IMPLEMENTATIONS["mosaic_tpu_vmem"]
    hbm_op = api.IMPLEMENTATIONS["mosaic_tpu_hbm"]

    # PallasMosaicTpuHbmSort rejects N <= 1M.
    x_small = test_utils.make_random_input((1024,), dtype=jnp.float32, seed=5)
    with self.assertRaisesRegex(NotImplementedError, "requires N > 1M"):
      hbm_op(x_small)

    # PallasMosaicTpuVmemSort rejects N > 1M, enabling clean fallback to HBM.
    x_over_1m = test_utils.make_random_input(
        (1_048_576 + 128,), dtype=jnp.float32, seed=6
    )
    with self.assertRaisesRegex(NotImplementedError, "only supports N <= 1M"):
      vmem_op(x_over_1m)

    out_fb = api.sort(
        x_over_1m, implementation=("mosaic_tpu_vmem", "mosaic_tpu_hbm")
    )
    exp_fb = jax.lax.sort(x_over_1m, dimension=-1, is_stable=False)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_fb, exp_fb, check_bits=False
            )
        ),
        0,
    )

    # Default dispatch covers 1M < N < crossover (via XLA) and N >= crossover
    # (via HBM).
    out_default_mid = api.sort(x_over_1m)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_default_mid, exp_fb, check_bits=False
            )
        ),
        0,
    )
    x_24m = test_utils.make_duplicate_input(
        (24_000_000,), dtype=jnp.float32, seed=7
    )
    out_24m = api.sort(x_24m, is_stable=True)
    exp_24m = jax.lax.sort(x_24m, dimension=-1, is_stable=True)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_24m, exp_24m, check_bits=True
            )
        ),
        0,
    )

  def test_unsupported_dtypes_raise_and_fallback_to_xla(self):
    def _check_fallback(arr: jax.Array) -> None:
      if test_utils.is_tpu():
        with self.assertRaisesRegex(
            NotImplementedError, "only supports float32, bfloat16, and int32"
        ):
          api.IMPLEMENTATIONS["mosaic_tpu_vmem"](arr)
      out = api.sort(arr)
      expected = jax.lax.sort(arr, dimension=-1, is_stable=False)
      np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))

    for arr in (
        jnp.asarray(
            np.array([3.0, -1.0, 0.0, 2.5, -4.0, 1.25], dtype=np.float32),
            dtype=jnp.float16,
        ),
        jnp.array([3, -1, 0, 2, -4, 1], dtype=jnp.int16),
        jnp.array([3, 1, 0, 2, 4, 1], dtype=jnp.uint32),
        jnp.array([True, False, True, False], dtype=jnp.bool_),
    ):
      _check_fallback(arr)
    with jax.enable_x64():
      for arr in (
          jnp.array([3.0, -1.0, 0.0, 2.5], dtype=jnp.float64),
          jnp.array([3, -1, 0, 2], dtype=jnp.int64),
      ):
        _check_fallback(arr)

    with self.assertRaises((TypeError, ValueError)):
      api.sort(jnp.array([1.0 + 2.0j, 0.5 - 1.0j], dtype=jnp.complex64))

    if test_utils.is_tpu():
      x_f16_large = jnp.ones((1_048_576 + 128,), dtype=jnp.float16)
      with self.assertRaisesRegex(
          NotImplementedError, "only supports float32, bfloat16, and int32"
      ):
        api.IMPLEMENTATIONS["mosaic_tpu_hbm"](x_f16_large)

  def test_hbm_vmem_capacity_and_32b_limit_guards(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    hbm_op = api.IMPLEMENTATIONS["mosaic_tpu_hbm"]
    with self.assertRaisesRegex(NotImplementedError, "supports at most"):
      jax.eval_shape(
          hbm_op,
          jax.ShapeDtypeStruct(
              (hbm_pivots.MAX_SUPER_CASCADE_ELEMS + 1,), jnp.float32
          ),
      )
    x_2m = test_utils.make_random_input((2_000_000,), dtype=jnp.float32, seed=8)
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=16 * 1024 * 1024
    ):
      with self.assertRaisesRegex(NotImplementedError, "usable VMEM"):
        hbm_op(x_2m)
      out = api.sort(x_2m, implementation=("mosaic_tpu_hbm", "xla"))
    expected = jax.lax.sort(x_2m, dimension=-1, is_stable=False)
    self.assertEqual(
        int(test_utils.count_mismatches_on_device(out, expected, False)), 0
    )

  def test_vmap_vmem_and_hbm_fallback(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    for shape in ((4, 256), (4, 20_000)):
      for is_stable in (False, True):
        x = (
            test_utils.make_duplicate_input(shape, dtype=jnp.float32, seed=71)
            if is_stable
            else test_utils.make_random_input(shape, dtype=jnp.float32, seed=71)
        )
        out = jax.jit(
            jax.vmap(lambda row, s=is_stable: api.sort(row, is_stable=s))
        )(x)
        exp = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
        self.assertEqual(
            int(
                test_utils.count_mismatches_on_device(
                    out, exp, check_bits=is_stable
                )
            ),
            0,
        )

    # `jax.vmap` on `bfloat16` (including non-aligned sizes, subnormals, custom
    # NaNs, and `in_axes=1`) exercises 2D streaming without TPU packing crashes.
    for shape in ((4, 100), (4, 1029), (4, 20_000)):
      x_bf16 = test_utils.make_special_float_input(
          shape, dtype=jnp.bfloat16, seed=72
      )
      for is_stable in (False, True):
        out_bf16 = jax.jit(
            jax.vmap(
                lambda row, s=is_stable: api.sort(
                    row, is_stable=s, implementation="mosaic_tpu_vmem"
                )
            )
        )(x_bf16)
        exp_bf16 = test_utils.reference_exact_sort(
            x_bf16, dimension=-1, is_stable=is_stable
        )
        self.assertEqual(
            int(
                test_utils.count_mismatches_on_device(
                    out_bf16, exp_bf16, check_bits=is_stable
                )
            ),
            0,
        )
    x_bf16_t = test_utils.make_special_float_input(
        (1029, 4), dtype=jnp.bfloat16, seed=74
    )
    out_bf16_t = jax.jit(
        jax.vmap(
            lambda col: api.sort(
                col, is_stable=True, implementation="mosaic_tpu_vmem"
            ),
            in_axes=1,
            out_axes=1,
        )
    )(x_bf16_t)
    exp_bf16_t = test_utils.reference_exact_sort(
        x_bf16_t, dimension=0, is_stable=True
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_bf16_t, exp_bf16_t, check_bits=True
            )
        ),
        0,
    )

    # Direct `vmap` over short rows (`n <= 2,048`) selects `"xla"` first, just
    # like batched ND calls, and `vmap(jit(...))` on stable `float32 > 1,024`
    # matches `jax.lax.sort` bit-exact via `custom_vmap` ND forwarding.
    seen_impls: list[tuple[str, ...]] = []

    def _capture_short_impls(row):
      seen_impls.append(
          api._select_default_implementations(row, is_stable=False)
      )
      return row

    jax.vmap(_capture_short_impls)(jnp.zeros((32, 64), dtype=jnp.float32))
    self.assertEqual(seen_impls[0][0], "xla")

    x_vmem_stable = test_utils.make_duplicate_input(
        (4, 20_000), dtype=jnp.float32, seed=71
    )
    out_vmem_vj = jax.vmap(jax.jit(lambda r: api.sort(r, is_stable=True)))(
        x_vmem_stable
    )
    exp_vmem_vj = jax.lax.sort(x_vmem_stable, dimension=-1, is_stable=True)
    test_utils.assert_sorted_matches_xla(
        out_vmem_vj, exp_vmem_vj, is_stable=True
    )

    # `jax.vmap` over HBM-scale inputs maps row-by-row via `jax.lax.map`,
    # including across `jax.vmap(jax.jit(api.sort))`.
    x_hbm_batched = test_utils.make_random_input(
        (2, 6_500_000), dtype=jnp.float32, seed=73
    )
    exp_hbm_vmap = jax.lax.sort(x_hbm_batched, dimension=-1, is_stable=False)
    for out_hbm_vmap in (
        jax.vmap(api.IMPLEMENTATIONS["mosaic_tpu_hbm"])(x_hbm_batched),
        jax.vmap(jax.jit(api.sort))(x_hbm_batched),
        jax.jit(jax.vmap(api.sort))(x_hbm_batched),
    ):
      self.assertEqual(
          int(
              test_utils.count_mismatches_on_device(
                  out_hbm_vmap, exp_hbm_vmap, check_bits=False
              )
          ),
          0,
      )
    out_hbm_stable_vj = jax.vmap(
        jax.jit(lambda r: api.sort(r, is_stable=True))
    )(x_hbm_batched)
    exp_hbm_stable = jax.lax.sort(x_hbm_batched, dimension=-1, is_stable=True)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_hbm_stable_vj, exp_hbm_stable, check_bits=True
            )
        ),
        0,
    )

  @parameterized.named_parameters(
      ("bf16_vmem_256k_unstable", (262144,), False, "mosaic_tpu_vmem"),
      ("bf16_vmem_256k_stable", (262144,), True, "mosaic_tpu_vmem"),
      ("bf16_batch16_256k_unstable", (16, 262144), False, "mosaic_tpu_vmem"),
      ("bf16_vmem_1m_unstable", (1048576,), False, "mosaic_tpu_vmem"),
      ("bf16_hbm_16m_unstable", (16777216,), False, "mosaic_tpu_hbm"),
      ("bf16_hbm_16m_stable", (16777216,), True, "mosaic_tpu_hbm"),
      ("bf16_hbm_64m_unstable", (67108864,), False, "mosaic_tpu_hbm"),
  )
  def test_bfloat16_vmem_and_hbm_sort(
      self,
      shape: tuple[int, ...],
      is_stable: bool,
      impl: api.Implementation,
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x_f32 = (
        test_utils.make_duplicate_input(shape, dtype=jnp.float32, seed=55)
        if is_stable
        else test_utils.make_random_input(shape, dtype=jnp.float32, seed=55)
    )
    x = x_f32.astype(jnp.bfloat16)
    ours_fn = jax.jit(
        lambda a: api.sort(a, is_stable=is_stable, implementation=impl)
    )
    xla_fn = jax.jit(
        lambda a: jax.lax.sort(a, dimension=-1, is_stable=is_stable)
    )
    actual = ours_fn(x)
    expected = xla_fn(x)
    self.assertEqual(actual.dtype, jnp.bfloat16)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=is_stable
            )
        ),
        0,
    )
    c_ours = ours_fn.lower(x).compile()
    c_xla = xla_fn.lower(x).compile()
    ours_us = test_utils.measure_xprof_median_us(c_ours, x, iterations=3)
    xla_us = test_utils.measure_xprof_median_us(c_xla, x, iterations=3)
    print(
        f"[bf16_bench] shape={str(shape):14s} | stable={str(is_stable):5s} |"
        f" ours_us={ours_us:10.3f} | xla_us={xla_us:10.3f} |"
        f" speedup={xla_us / ours_us:5.2f}x",
        flush=True,
    )

  @parameterized.named_parameters(
      ("bf16_vmem_n100_stable", 100, True, "mosaic_tpu_vmem"),
      ("bf16_vmem_n1500_stable", 1500, True, "mosaic_tpu_vmem"),
      ("bf16_vmem_n4097_stable", 4097, True, "mosaic_tpu_vmem"),
      ("bf16_vmem_special_unstable", 16_384 + 137, False, "mosaic_tpu_vmem"),
      ("bf16_vmem_special_stable", 16_384 + 137, True, "mosaic_tpu_vmem"),
      ("bf16_vmem_n70000_stable", 70_000, True, "mosaic_tpu_vmem"),
      ("bf16_vmem_tier2b_stable", 262_144 + 137, True, "mosaic_tpu_vmem"),
      ("bf16_hbm_special_unstable", 2_000_000 + 137, False, "mosaic_tpu_hbm"),
      ("bf16_hbm_special_stable", 2_000_000 + 137, True, "mosaic_tpu_hbm"),
  )
  def test_bfloat16_special_values(
      self, n: int, is_stable: bool, impl: api.Implementation
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    special = test_utils.make_special_float_input(
        n, dtype=jnp.bfloat16, seed=319
    )
    actual = api.sort(special, is_stable=is_stable, implementation=impl)
    expected = test_utils.reference_exact_sort(
        special, dimension=-1, is_stable=is_stable
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=is_stable
            )
        ),
        0,
    )
    if n <= 20_000:
      # Cross-check against a host-CPU bit-exact oracle so no TPU flush can
      # hide behind a shared device reference.
      in_u16 = np.asarray(special).view(np.uint16)
      act_u16 = np.asarray(actual).view(np.uint16)
      self.assertIn(np.uint16(0x0001), in_u16)
      self.assertIn(np.uint16(0x807F), in_u16)
      self.assertIn(np.uint16(0x7FFF), in_u16)
      self.assertIn(np.uint16(0xFF81), in_u16)
      self.assertIn(np.uint16(0x0001), act_u16)
      self.assertIn(np.uint16(0x807F), act_u16)
      if is_stable:
        in_f32 = (in_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        order = np.argsort(in_f32, kind="stable")
        np.testing.assert_array_equal(act_u16, in_u16[order])

  @parameterized.named_parameters(
      ("f32_hoisted_cond_true", jnp.float32),
      ("bf16_hoisted_cond_true", jnp.bfloat16),
  )
  def test_batched_vmem_hoisted_special_fallback_true_branch(
      self, dtype: jnp.dtype
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    # Put clean rows alongside one row containing subnormals and custom NaNs to
    # exercise the `True` branch of the hoisted batched `lax.cond`.
    clean = test_utils.make_duplicate_input((3, 20_000), dtype=dtype, seed=41)
    special_row = test_utils.make_special_float_input(
        (1, 20_000), dtype=dtype, seed=43
    )
    if dtype == jnp.bfloat16:
      x = vmem_utils.u16_to_bf16_bits(
          jnp.concatenate(
              [
                  vmem_utils.bf16_to_u16_bits(clean),
                  vmem_utils.bf16_to_u16_bits(special_row),
              ],
              axis=0,
          )
      )
    else:
      x = jnp.concatenate([clean, special_row], axis=0)
    actual = api.sort(x, is_stable=True, implementation="mosaic_tpu_vmem")
    expected = test_utils.reference_exact_sort(x, dimension=-1, is_stable=True)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=True
            )
        ),
        0,
    )

  @parameterized.named_parameters(
      ("bf16_path_a_16x100_stable", (16, 100), True),
      ("bf16_path_c_4x1500_stable", (4, 1500), True),
      ("bf16_path_c_4x20000_unstable", (4, 20_000), False),
  )
  def test_batched_bf16_special_floats_all_paths(
      self, shape: tuple[int, int], is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(
        shape, dtype=jnp.bfloat16, seed=331
    )
    actual = api.sort(x, is_stable=is_stable, implementation="mosaic_tpu_vmem")
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=is_stable
            )
        ),
        0,
    )

  def test_null_config_bypasses_cache_miss_error_and_bound_args_roundtrip(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    vmem_op = api.IMPLEMENTATIONS["mosaic_tpu_vmem"]
    hbm_op = api.IMPLEMENTATIONS["mosaic_tpu_hbm"]
    self.assertIs(vmem_op.config_cls, op_lib.NullConfig)
    self.assertIs(hbm_op.config_cls, op_lib.NullConfig)

    x_small = test_utils.make_random_input((256,), dtype=jnp.float32, seed=13)
    x_hbm = test_utils.make_random_input(
        (1_500_000,), dtype=jnp.float32, seed=14
    )
    with tokamax_config.autotuning_cache_miss_fallback("error"):
      out_vmem = vmem_op(x_small)
      out_hbm = hbm_op(x_hbm)
    np.testing.assert_array_equal(
        np.asarray(out_vmem), np.sort(np.asarray(x_small))
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_hbm, jax.lax.sort(x_hbm), check_bits=False
            )
        ),
        0,
    )
    ba = vmem_op.bind(jax.ShapeDtypeStruct((256,), jnp.float32), is_stable=True)
    rt = op_lib.BOUND_ARGS_ADAPTER.validate_json(
        op_lib.BOUND_ARGS_ADAPTER.dump_json(ba)
    )
    self.assertEqual(rt.arguments["x"].shape, (256,))

  @parameterized.named_parameters(
      ("vmem_1d_f32_stable", (256,), jnp.float32, True, "mosaic_tpu_vmem"),
      ("vmem_1d_f32_unstable", (256,), jnp.float32, False, "mosaic_tpu_vmem"),
      ("vmem_1d_bf16_stable", (256,), jnp.bfloat16, True, "mosaic_tpu_vmem"),
      ("vmem_3d_f32_stable", (2, 3, 256), jnp.float32, True, "mosaic_tpu_vmem"),
      ("vmem_n1_f32", (1,), jnp.float32, True, "mosaic_tpu_vmem"),
      ("vmem_zero_batch", (0, 64), jnp.float32, True, "mosaic_tpu_vmem"),
      ("hbm_2m_f32_stable", (2_000_000,), jnp.float32, True, "mosaic_tpu_hbm"),
      (
          "hbm_2m_f32_unstable",
          (2_000_000,),
          jnp.float32,
          False,
          "mosaic_tpu_hbm",
      ),
      (
          "hbm_2m_bf16_stable",
          (2_000_000,),
          jnp.bfloat16,
          True,
          "mosaic_tpu_hbm",
      ),
      (
          "hbm_2m_bf16_unstable",
          (2_000_000,),
          jnp.bfloat16,
          False,
          "mosaic_tpu_hbm",
      ),
  )
  def test_tpu_vjp_and_grad_special_floats(
      self,
      shape: tuple[int, ...],
      dtype: jnp.dtype,
      is_stable: bool,
      impl: api.Implementation,
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    n_total = math.prod(shape)
    if n_total > 0:
      x = test_utils.make_special_float_input(shape, dtype=dtype, seed=521)
    else:
      x = jnp.zeros(shape, dtype=dtype)
    weights = jnp.asarray(
        (np.arange(n_total, dtype=np.int32) % 97 + 1).reshape(shape),
        dtype=dtype,
    )

    def _ours(a):
      return api.sort(a, is_stable=is_stable, implementation=impl)

    y_ours, vjp_ours = jax.jit(lambda a: jax.vjp(_ours, a))(x)
    (dx_ours,) = jax.jit(vjp_ours)(weights)

    # Reference exact VJP using DAZ-free integer keys so subnormals and NaNs
    # route gradients identically to `_fwd_with_exact_residuals`.
    def _exact_ref_vjp(a, w):
      if n_total == 0 or shape[-1] <= 1:
        return a, w
      is_bf16 = dtype == jnp.bfloat16
      f32_b = vmem_utils.bf16_to_f32_bits(a) if is_bf16 else a
      keys = vmem_utils.to_signed_sortable_i32(
          f32_b, jnp.float32, canonicalize_neg_zero=True, is_pad=False
      )
      iota = jax.lax.broadcasted_iota(jnp.int32, a.shape, a.ndim - 1)
      _, sy_vals, idx = jax.lax.sort(
          [keys, f32_b, iota], dimension=-1, is_stable=is_stable, num_keys=1
      )
      sy = vmem_utils.f32_to_bf16_bits(sy_vals) if is_bf16 else sy_vals
      batch_dims = tuple(range(a.ndim - 1))
      dnums = jax.lax.ScatterDimensionNumbers(
          update_window_dims=(),
          inserted_window_dims=(a.ndim - 1,),
          scatter_dims_to_operand_dims=(a.ndim - 1,),
          operand_batching_dims=batch_dims,
          scatter_indices_batching_dims=batch_dims,
      )
      dx = jax.lax.scatter_add(
          jnp.zeros_like(w),
          idx[..., None],
          w,
          dimension_numbers=dnums,
          unique_indices=True,
          mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
      )
      return sy, dx

    y_ref, dx_ref = jax.jit(_exact_ref_vjp)(x, weights)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                y_ours, y_ref, check_bits=is_stable
            )
        ),
        0,
    )
    if is_stable:
      self.assertEqual(
          int(
              test_utils.count_mismatches_on_device(
                  dx_ours, dx_ref, check_bits=True
              )
          ),
          0,
      )
    else:
      test_utils.assert_unstable_vjp_matches(x, dx_ours, dx_ref)

  def test_tpu_vjp_default_dispatch_int32_remat_vmap_and_4b_guard(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    # Default dispatch `api.sort` under `jax.grad`, `vmap(grad)`, and `remat`.
    x = test_utils.make_duplicate_input((4, 256), dtype=jnp.float32, seed=607)
    w = jnp.arange(1, 1025, dtype=jnp.float32).reshape((4, 256))
    g_ours = jax.jit(
        jax.grad(
            lambda a: jnp.sum(
                jax.remat(lambda z: api.sort(z, is_stable=True))(a) * w
            )
        )
    )(x)
    g_ref = jax.jit(
        jax.grad(lambda a: jnp.sum(jax.lax.sort(a, is_stable=True) * w))
    )(x)
    np.testing.assert_array_equal(np.asarray(g_ours), np.asarray(g_ref))

    g_vmap = jax.jit(
        jax.vmap(
            lambda row, wt: jax.grad(
                lambda r: jnp.sum(
                    api.sort(
                        r, is_stable=True, implementation="mosaic_tpu_vmem"
                    )
                    * wt
                )
            )(row)
        )
    )(x, w)
    np.testing.assert_array_equal(np.asarray(g_vmap), np.asarray(g_ref))

    # `vmap(grad)` on `bfloat16` with subnormals exercises 2D streaming VJP
    # using strictly distinct weights verified against the host integer oracle.
    x_bf16 = test_utils.make_special_float_input(
        (4, 130), dtype=jnp.bfloat16, seed=608
    )
    w_u16 = (0x3F80 + np.arange(4 * 130, dtype=np.uint16)).reshape((4, 130))
    w_bf16 = vmem_utils.u16_to_bf16_bits(jnp.asarray(w_u16))
    g_bf16_vmap = jax.jit(
        jax.vmap(
            lambda row, wt: jax.grad(
                lambda r: jnp.sum(
                    api.sort(
                        r, is_stable=True, implementation="mosaic_tpu_vmem"
                    )
                    * wt
                )
            )(row)
        )
    )(x_bf16, w_bf16)
    self.assertEqual(g_bf16_vmap.shape, (4, 130))
    self.assertEqual(g_bf16_vmap.dtype, jnp.bfloat16)
    order = test_utils.numpy_exact_argsort(x_bf16, dimension=-1)
    expected_g_u16 = np.empty_like(w_u16)
    np.put_along_axis(expected_g_u16, order, w_u16, axis=-1)
    actual_g_u16 = np.asarray(g_bf16_vmap).view(np.uint16)
    np.testing.assert_array_equal(actual_g_u16, expected_g_u16)

    # Non-inexact `int32` returns `float0` cotangent without crashing.
    x_i32 = jnp.array([5, 1, 3, 2], dtype=jnp.int32)
    y_i32, vjp_i32 = jax.vjp(
        lambda a: api.sort(a, implementation="mosaic_tpu_vmem"), x_i32
    )
    (dx_i32,) = vjp_i32(jnp.zeros(x_i32.shape, dtype=jax.dtypes.float0))
    self.assertEqual(dx_i32.dtype, jax.dtypes.float0)
    np.testing.assert_array_equal(
        np.asarray(y_i32), np.array([1, 2, 3, 5], dtype=jnp.int32)
    )

    # Stable VJP rejects `N > 2^31 - 1` cleanly; unstable VJP above `2^32`
    # requires `jax_enable_x64=True`.
    hbm_op = api.IMPLEMENTATIONS["mosaic_tpu_hbm"]
    with self.assertRaisesRegex(NotImplementedError, "2\\^31 - 1"):
      jax.eval_shape(
          lambda a: jax.vjp(lambda z: hbm_op(z, is_stable=True), a),
          jax.ShapeDtypeStruct(((1 << 31),), jnp.float32),
      )
    with self.assertRaisesRegex(NotImplementedError, "jax_enable_x64"):
      jax.eval_shape(
          lambda a: jax.vjp(hbm_op, a),
          jax.ShapeDtypeStruct(((1 << 32) + 1,), jnp.float32),
      )

  @parameterized.named_parameters(
      ("zero_batch_2d", (0, 128), False),
      ("zero_batch_3d", (2, 0, 128), True),
      ("batch32_n64", (32, 64), False),
      ("batch13_n100_stable", (13, 100), True),
      ("batch256_n64_grid", (256, 64), False),
      ("batch16_n12800", (16, 12800), True),
      ("nd_3d_2x3x64", (2, 3, 64), True),
      ("nd_3d_2x3x20000_stable", (2, 3, 20000), True),
      ("nd_4d_2x2x3x64", (2, 2, 3, 64), False),
      ("batch64_vocab256k_64mb", (64, 262144), False),
  )
  def test_batched_vmem_and_default_sort(
      self, shape: tuple[int, ...], is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = (
        test_utils.make_duplicate_input(shape, dtype=jnp.float32, seed=31)
        if is_stable
        else test_utils.make_random_input(shape, dtype=jnp.float32, seed=31)
    )
    out_vmem = api.sort(
        x, is_stable=is_stable, implementation="mosaic_tpu_vmem"
    )
    out_default = api.sort(x, is_stable=is_stable)
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_vmem, expected, check_bits=is_stable
            )
        ),
        0,
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out_default, expected, check_bits=is_stable
            )
        ),
        0,
    )

  def test_batched_hbm_rejects_nd_and_default_falls_back(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x_2d_large = test_utils.make_random_input(
        (2, 1_500_000), dtype=jnp.float32, seed=99
    )
    with self.assertRaisesRegex(NotImplementedError, "only supports 1D inputs"):
      api.IMPLEMENTATIONS["mosaic_tpu_hbm"](x_2d_large)
    out = api.sort(x_2d_large)
    expected = jax.lax.sort(x_2d_large, dimension=-1, is_stable=False)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                out, expected, check_bits=False
            )
        ),
        0,
    )

  @parameterized.named_parameters(*[
      (spec.name, spec)
      for spec in arg_specs.ARG_SPECS
      if math.prod(spec.args["x"].shape) <= 67_108_864
  ])
  def test_arg_specs_end_to_end_benchmarks(self, spec):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x_spec = spec.args["x"]
    shape = x_spec.shape
    dtype = x_spec.dtype
    is_stable = spec.args["is_stable"]
    x = (
        test_utils.make_duplicate_input(shape, dtype=dtype, seed=123)
        if is_stable
        else test_utils.make_random_input(shape, dtype=dtype, seed=123)
    )
    api_fn = jax.jit(lambda a, s=is_stable: api.sort(a, is_stable=s))
    tpu_impl: api.Implementation = (
        "mosaic_tpu_vmem" if shape[-1] <= 1_048_576 else "mosaic_tpu_hbm"
    )
    tpu_fn = jax.jit(
        lambda a, s=is_stable, im=tpu_impl: api.sort(
            a, is_stable=s, implementation=cast(api.Implementation, im)
        )
    )
    xla_fn = jax.jit(
        lambda a, s=is_stable: jax.lax.sort(a, dimension=-1, is_stable=s)
    )

    actual = api_fn(x)
    actual_tpu = tpu_fn(x)
    expected = xla_fn(x)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=is_stable
            )
        ),
        0,
    )
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual_tpu, expected, check_bits=is_stable
            )
        ),
        0,
    )

    c_api = api_fn.lower(x).compile()
    c_tpu = tpu_fn.lower(x).compile()
    c_xla = xla_fn.lower(x).compile()
    api_us = test_utils.measure_xprof_median_us(c_api, x, iterations=3)
    tpu_us = test_utils.measure_xprof_median_us(c_tpu, x, iterations=3)
    xla_us = test_utils.measure_xprof_median_us(c_xla, x, iterations=3)
    print(
        f"[argspec] name={spec.name:32s} | shape={str(shape):16s} |"
        f" stable={str(is_stable):5s} | api_us={api_us:10.3f} |"
        f" {tpu_impl}_us={tpu_us:10.3f} | xla_us={xla_us:10.3f} |"
        f" speedup={xla_us / api_us:5.2f}x",
        flush=True,
    )

  @parameterized.named_parameters(
      ("packed_32x64_unstable", (32, 64), False),
      ("packed_32x64_stable", (32, 64), True),
      ("packed_16x128_unstable", (16, 128), False),
      ("packed_16x128_stable", (16, 128), True),
      ("vmap_4x1500_unstable", (4, 1500), False),
      ("vmap_4x1500_stable", (4, 1500), True),
      ("vmap_4x20000_unstable", (4, 20000), False),
      ("vmap_4x20000_stable", (4, 20000), True),
  )
  def test_batched_int32_vmem_and_vmap(
      self, shape: tuple[int, int], is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_random_input(shape, dtype=jnp.int32, seed=821)
    expected = np.sort(np.asarray(x), axis=-1, kind="stable")
    out_batched = jax.jit(
        lambda a: api.sort(
            a, is_stable=is_stable, implementation="mosaic_tpu_vmem"
        )
    )(x)
    out_vmap = jax.jit(
        jax.vmap(
            lambda r: api.sort(
                r, is_stable=is_stable, implementation="mosaic_tpu_vmem"
            )
        )
    )(x)
    np.testing.assert_array_equal(np.asarray(out_batched), expected)
    np.testing.assert_array_equal(np.asarray(out_vmap), expected)

  def test_hbm_two_level_through_op_and_vmap(self):
    """Runs the 2-level cascade through the `Sort` op, alone and under vmap."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_random_input(
        (2, 67_108_864), dtype=jnp.float32, seed=917
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=False)
    two_level_fn = hbm_sample_sort.sort_two_level_super_cascade
    # Shrink the single-level VMEM limit so `64M` rows take the 2-level path
    # (normally `> 1B`), including its overflow guard, inside the op wrapper.
    jax.clear_caches()
    try:
      with (
          mock.patch.object(
              hbm_sample_sort,
              "_max_cascaded_coarse_groups_for_vmem",
              autospec=True,
              return_value=2,
          ),
          mock.patch.object(
              hbm_sample_sort,
              "sort_two_level_super_cascade",
              autospec=True,
              side_effect=two_level_fn,
          ) as mock_two_level,
      ):
        out_1d = api.sort(x[0], implementation="mosaic_tpu_hbm")
        out_vmap = jax.vmap(
            jax.jit(lambda r: api.sort(r, implementation="mosaic_tpu_hbm"))
        )(x)
      mock_two_level.assert_called()
    finally:
      jax.clear_caches()
    for actual, want in ((out_1d, expected[0]), (out_vmap, expected)):
      self.assertEqual(
          int(
              test_utils.count_mismatches_on_device(
                  actual, want, check_bits=False
              )
          ),
          0,
      )

  def test_two_level_residual_overflow_raises_through_op(self):
    """Verifies forced 2-level residual overflow raises across op/jit/vmap."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")

    def _pivot_killer(num_pages: int) -> np.ndarray:
      p_i = np.arange(2048, dtype=np.int64)
      p_lo = (p_i * num_pages) >> 11
      span_p = np.maximum(1, (((p_i + 1) * num_pages) >> 11) - p_lo)
      u_hash = p_i.astype(np.uint32) * np.uint32(0x27D4EB2D)
      h_p = ((u_hash ^ (u_hash >> np.uint32(15))) & np.uint32(0xFFFF)).astype(
          np.int64
      )
      sampled = np.minimum(p_lo + (h_p % span_p), num_pages - 1)
      arr = np.ones((num_pages, 1024), dtype=np.float32)
      arr[sampled, :] = np.float32(0.0)
      return arr.reshape(-1)

    def _bad_exact(x_2d, *args, num_buckets, n_elems_static, **kwargs):
      del args, kwargs
      return hbm_pivots.extract_super_pivots(
          x_2d, n_elems_static, num_super=num_buckets, num_sample_pages=2048
      )

    x16 = jnp.asarray(_pivot_killer(16384))
    x64 = jnp.asarray(_pivot_killer(65536))
    jax.clear_caches()
    try:
      with mock.patch.object(
          hbm_pivots, "find_exact_flat_pivots", side_effect=_bad_exact
      ):
        with self.assertRaisesRegex(
            Exception, "bucket capacity overflowed on N=16777216"
        ):
          try:
            hbm_sample_sort.sort_two_level_super_cascade(x16, is_stable=False)
          finally:
            jax.effects_barrier()
        jax.effects_barrier()
        with mock.patch.object(
            hbm_sample_sort,
            "_max_cascaded_coarse_groups_for_vmem",
            autospec=True,
            return_value=2,
        ):
          for fn in (
              lambda: api.sort(x64, implementation="mosaic_tpu_hbm"),
              lambda: jax.jit(
                  lambda a: api.sort(a, implementation="mosaic_tpu_hbm")
              )(x64),
              lambda: jax.vmap(
                  jax.jit(
                      lambda r: api.sort(r, implementation="mosaic_tpu_hbm")
                  )
              )(jnp.stack([x64, x64])),
          ):
            with self.assertRaisesRegex(
                Exception, "bucket capacity overflowed on N=67108864"
            ):
              try:
                fn()
              finally:
                jax.effects_barrier()
            jax.effects_barrier()
    finally:
      jax.clear_caches()


if __name__ == "__main__":
  absltest.main()
