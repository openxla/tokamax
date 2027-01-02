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

import contextlib
import enum
import functools
import io
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
import jax.numpy as jnp
import numpy as np
from tokamax._src import gpu_utils
from tokamax._src import mosaic_gpu as common


class PallasMosaicGpuUtilsTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() == "tpu":
      self.skipTest("Not supported on TPUs.")
    if not (gpu_utils.is_sm100() or gpu_utils.is_sm90()):
      self.skipTest("The test is only for Hopper and Blackwell gen gpus")
    super().setUp()

  def test_encode_i4_as_biased_f8e4m3fn(
      self,
  ):

    shape = (128, 128)

    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn),
    )
    def kernel(x_ref, o_ref):
      layout = plgpu.Layout.WGMMA_UPCAST_4X
      x = plgpu.load(x_ref, layout=layout, optimized=False)
      x = common.int4_as_biased_f8e4m3fn(x, layout)
      plgpu.store(o_ref, x, optimized=False)

    x = jnp.arange(-8, 8, dtype=jnp.int8)
    x = jnp.tile(x, shape[0] * shape[1] // 16).astype(jnp.int4)
    x = jax.random.permutation(jax.random.key(1), x, axis=0).reshape(shape)

    actual = kernel(x).astype(jnp.float32) * 512 - 8
    np.testing.assert_array_equal(actual, x.astype(jnp.float32))

  @parameterized.parameters(
      ((128, 128, 256), plgpu.Layout.WGMMA_UPCAST_4X),
      ((128, 128, 256), plgpu.Layout.TCGEN05_TMEM_NATIVE(8)),
  )
  def test_tcgen05_biased_i4_f8e4m3fn(self, shape, layout):
    if not gpu_utils.is_sm100():
      self.skipTest("The test is only for Blackwell")
    m, n, k = shape
    w_dtype = jnp.int4
    fp8_dtype = jnp.float8_e4m3fn

    i4_transforms = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(32))
    f8_transforms = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(64))

    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct((m, n), jnp.float32),
        scratch_types=dict(
            b_up_smem=plgpu.SMEM((n, k), fp8_dtype, transforms=f8_transforms),
            barrier_ref=plgpu.Barrier(orders_tensor_core=True),
            acc_tmem=plgpu.TMEM((m, n), jnp.float32),
        ),
    )
    def kernel(a_gmem, b_gmem, out_gmem, b_up_smem, barrier_ref, acc_tmem):
      @functools.partial(
          plgpu.emit_pipeline,
          grid=(),
          in_specs=[
              plgpu.BlockSpec((m, k), lambda: (0, 0), transforms=f8_transforms),
              plgpu.BlockSpec((n, k), lambda: (0, 0), transforms=i4_transforms),
          ],
      )
      def pipeline(_, a_smem, b_smem):
        b = plgpu.load(b_smem, layout=layout, optimized=False)

        # Note, this approach for row sum calculation is slow due to upcasting
        a = plgpu.load(a_smem, layout=plgpu.Layout.TCGEN05)
        a_row_sum = a.astype(jnp.float32).sum(1)

        b_up_smem[...] = common.int4_as_biased_f8e4m3fn(b, layout)
        plgpu.commit_smem()

        plgpu.tcgen05_mma(
            acc_tmem,
            a_smem,
            b_up_smem.T,
            accumulate=False,
            barrier=barrier_ref,
        )

        plgpu.barrier_wait(barrier_ref)
        # Following the scheme D = A@B with B as biased f8e4m3fn
        # the accumulator should be descaled & debiased
        # `S * D - Z * row_sum(A)` where S is scale=512 and Z is bias=8
        acc = 512 * plgpu.async_load_tmem(acc_tmem, layout=plgpu.Layout.TCGEN05)
        acc -= 8 * lax.broadcast_in_dim(a_row_sum, acc.shape, [0])
        plgpu.store(out_gmem, acc, optimized=False)

      pipeline(a_gmem, b_gmem)

    a = jax.random.uniform(jax.random.key(1), shape=(m, k), dtype=jnp.float32)
    a_f8 = a.astype(fp8_dtype)
    b = jax.random.randint(
        jax.random.key(2), shape=(n, k), minval=-8, maxval=7, dtype=w_dtype
    )
    actual = kernel(a_f8, b)
    ref = a_f8.astype(jnp.float32) @ b.astype(jnp.float32).T
    np.testing.assert_array_equal(actual, ref)

  def test_warp_map_when(self):
    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct((8,), jnp.int32),
        num_threads=2,
        thread_name="wg",
    )
    def kernel(x_ref, out_ref):
      wg_idx = lax.axis_index("wg")

      @common.warp_map_when(wg_idx == 0)
      def _(warp_id):
        out_ref[warp_id] = x_ref[warp_id] + 10

      @common.warp_map_when(wg_idx == 1)
      def _(warp_id):
        out_ref[4 + warp_id] = x_ref[4 + warp_id] + 20

    x = jnp.arange(8, dtype=jnp.int32)
    actual = kernel(x)
    expected = jnp.array([10, 11, 12, 13, 24, 25, 26, 27], dtype=jnp.int32)
    np.testing.assert_array_equal(actual, expected)

  def test_udiv_urem_ucdiv_kernel(self):
    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct((6, 3), jnp.int32),
        grid=(6,),
        grid_names=("i",),
    )
    def kernel(out_ref):
      i = lax.axis_index("i")
      out_ref[i, 0] = common.udiv(i, 3)
      out_ref[i, 1] = common.urem(i, 3)
      out_ref[i, 2] = common.ucdiv(i, 3)

    actual = kernel()
    expected = jnp.array(
        [[0, 0, 0], [0, 1, 1], [0, 2, 1], [1, 0, 1], [1, 1, 2], [1, 2, 2]],
        dtype=jnp.int32,
    )
    np.testing.assert_array_equal(actual, expected)

  @parameterized.parameters("static", "dynamic")
  def test_persistent_kernel_per_warpgroup_loop(self, mode):
    if mode == "dynamic" and not gpu_utils.is_sm100():
      self.skipTest("CLC dynamic scheduling requires SM100+.")

    def body(grid_loop):
      wg = lax.axis_index("wg")
      for wg_id, offset in ((0, 10), (1, 100)):

        @pl.when(wg == wg_id)
        def _(wg_id=wg_id, offset=offset):
          @grid_loop(init_carry=jnp.int32(0))
          def _(refs, loop_info, carry):
            x_ref, out_ref = refs
            (idx,) = loop_info.index
            out_ref[idx, wg_id] = x_ref[idx, wg_id] + offset
            return carry + 1

    if mode == "static":
      kernel_fn = common.static_scheduling_persistent_kernel
    else:
      kernel_fn = functools.partial(
          common.dynamic_scheduling_persistent_kernel, grid_names=("tiles",)
      )
    fn = kernel_fn(
        body,
        out_type=jax.ShapeDtypeStruct((6, 2, 128), jnp.int32),
        grid=(6,),
        num_threads=2,
        thread_name="wg",
    )
    x = jnp.arange(2 * 6 * 2 * 128, dtype=jnp.int32).reshape(2, 6, 2, 128)
    actual = jax.vmap(fn)(x)
    expected = x + jnp.array([[[10], [100]]], dtype=jnp.int32)
    np.testing.assert_array_equal(actual, expected)

  @parameterized.parameters(True, False)
  def test_bar_operation_emits_convergent_inline_ptx(self, aligned):
    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct((1,), jnp.int32),
        num_threads=2,
        thread_name="wg",
        debug=True,
    )
    def kernel(out_ref):
      wg = lax.axis_index("wg")

      @pl.when(wg == 0)
      def _():
        common.bar_arrive(4, num_threads=256, aligned=aligned)
        out_ref[0] = jnp.int32(1)

      @pl.when(wg == 1)
      def _():
        common.bar_sync(4, num_threads=256, aligned=aligned)

    debug_out = io.StringIO()
    with contextlib.redirect_stdout(debug_out):
      lowered = jax.jit(kernel).lower()
    mlir_lines = debug_out.getvalue().splitlines()
    instr = "bar" if aligned else "barrier"
    for ptx in (f"{instr}.arrive 4, 256;", f"{instr}.sync 4, 256;"):
      matching = [line for line in mlir_lines if f'"{ptx}"' in line]
      self.assertNotEmpty(matching, msg=f"Missing {ptx!r} in lowered MLIR.")
      for line in matching:
        self.assertRegex(
            line,
            rf'llvm\.inline_asm\b[^"\n]*\bconvergent\b[^"\n]*"{re.escape(ptx)}"',
        )
    self.assertEqual(int(lowered.compile()()[0]), 1)

  @parameterized.product(
      warpgroup_semantics=(True, False),
      dynamic=(False, True),
  )
  def test_copy_gmem_to_smem_with_l2_hint_kernel(
      self, warpgroup_semantics, dynamic
  ):
    shape = (128, 128)
    semantics = (
        plgpu.LoweringSemantics.Warpgroup
        if warpgroup_semantics
        else plgpu.LoweringSemantics.Lane
    )

    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct(shape, jnp.float32),
        scratch_types=dict(
            smem=plgpu.SMEM(shape, jnp.float32),
            bar=plgpu.Barrier(),
        ),
        compiler_params=plgpu.CompilerParams(lowering_semantics=semantics),
    )
    def kernel(x_gmem, o_gmem, smem, bar):
      hint = (
          jnp.int32(common.L2CacheHint.EVICT_FIRST)
          if dynamic
          else common.L2CacheHint.EVICT_FIRST
      )
      common.copy_gmem_to_smem_with_l2_hint(
          x_gmem,
          smem,
          barrier=bar,
          l2_cache_hint=hint,
          warpgroup_semantics=warpgroup_semantics,
      )
      plgpu.barrier_wait(bar)
      plgpu.copy_smem_to_gmem(smem, o_gmem)
      plgpu.wait_smem_to_gmem(0)

    x = jnp.arange(shape[0] * shape[1], dtype=jnp.float32).reshape(shape)
    np.testing.assert_array_equal(kernel(x), x)


class UnsignedDivRemTest(parameterized.TestCase):

  def test_python_ints(self):
    q = common.udiv(17, 5)
    r = common.urem(17, 5)
    c1 = common.ucdiv(17, 5)
    c2 = common.ucdiv(15, 5)
    c0 = common.ucdiv(0, 5)
    self.assertIsInstance(q, int)
    self.assertIsInstance(r, int)
    self.assertIsInstance(c1, int)
    self.assertEqual(q, 3)
    self.assertEqual(r, 2)
    self.assertEqual(c1, 4)
    self.assertEqual(c2, 3)
    self.assertEqual(c0, 0)

  @parameterized.parameters(jnp.int32, jnp.uint32)
  def test_jax_arrays(self, dtype):
    a = jnp.array([0, 1, 4, 5, 6, 17], dtype=dtype)
    b = jnp.full_like(a, 5)

    for divisor in (b, 5):
      q = common.udiv(a, divisor)
      r = common.urem(a, divisor)
      c = common.ucdiv(a, divisor)
      self.assertEqual(q.dtype, dtype)
      self.assertEqual(r.dtype, dtype)
      self.assertEqual(c.dtype, dtype)
      np.testing.assert_array_equal(q, [0, 0, 0, 1, 1, 3])
      np.testing.assert_array_equal(r, [0, 1, 4, 0, 1, 2])
      np.testing.assert_array_equal(c, [0, 1, 1, 1, 2, 4])


class EstimateSmemBytesTest(absltest.TestCase):

  def test_ref_union(self):
    smem_union = common.RefUnion(
        (plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((128,), jnp.float32)),
        plgpu.SMEM((256,), jnp.float32),
    )
    self.assertEqual(common.estimate_smem_bytes(smem_union), 2048)

    tmem_union = common.RefUnion(
        plgpu.TMEM((128, 64), jnp.float32),
        plgpu.TMEM((128, 128), jnp.float16, packed=True),
    )
    self.assertEqual(common.estimate_smem_bytes(tmem_union), 4)


class L2CacheHintHelpersTest(absltest.TestCase):

  def test_l2_cache_hint_helpers(self):
    calls = []

    def copy_no_hint(src, dst, *, barrier, **kw):
      calls.append((src, dst, barrier, kw))

    def copy_hint(src, dst, *, barrier, l2_cache_hint=None, **kw):
      calls.append((src, dst, barrier, {**kw, "l2_cache_hint": l2_cache_hint}))

    def _call(**kwargs):
      common.copy_gmem_to_smem_with_l2_hint("s", "d", "b", **kwargs)
      return calls[-1]

    ns = types.SimpleNamespace
    mgpu_no_attr = ns(dialect=ns(AsyncLoadOp=ns()))
    mgpu_attr = ns(dialect=ns(AsyncLoadOp=ns(l2_cache_hint=object())))
    self.assertEqual(
        {h.name: int(h) for h in common.L2CacheHint},
        {
            "EVICT_UNCHANGED": 0,
            "EVICT_FIRST": 1,
            "EVICT_LAST": 2,
            "EVICT_NORMAL": 3,
        },
    )

    with (
        mock.patch.object(common.plgpu, "copy_gmem_to_smem", copy_no_hint),
        mock.patch.object(common, "mgpu", mgpu_attr),
    ):
      self.assertFalse(common.supports_l2_cache_hint(warpgroup_semantics=True))
      self.assertFalse(common.supports_l2_cache_hint(warpgroup_semantics=False))
      self.assertEqual(
          _call(l2_cache_hint=common.L2CacheHint.EVICT_FIRST),
          ("s", "d", "b", {}),
      )

    with (
        mock.patch.object(common.plgpu, "copy_gmem_to_smem", copy_hint),
        mock.patch.object(common, "mgpu", mgpu_no_attr),
    ):
      self.assertFalse(common.supports_l2_cache_hint(warpgroup_semantics=True))
      self.assertTrue(common.supports_l2_cache_hint(warpgroup_semantics=False))
      self.assertEqual(
          _call(
              l2_cache_hint=common.L2CacheHint.EVICT_FIRST,
              warpgroup_semantics=True,
          ),
          ("s", "d", "b", {"l2_cache_hint": None}),
      )
      self.assertEqual(
          _call(
              l2_cache_hint=common.L2CacheHint.EVICT_FIRST,
              warpgroup_semantics=False,
          ),
          ("s", "d", "b", {"l2_cache_hint": common.L2CacheHint.EVICT_FIRST}),
      )

    class OtherEnum(enum.IntEnum):
      ZEROS = 2

    dyn_hint = jnp.int32(common.L2CacheHint.EVICT_FIRST)
    with (
        mock.patch.object(common.plgpu, "copy_gmem_to_smem", copy_hint),
        mock.patch.object(common, "mgpu", mgpu_attr),
    ):
      self.assertTrue(common.supports_l2_cache_hint(warpgroup_semantics=True))
      self.assertEqual(
          _call(
              collective_axes="x", l2_cache_hint=common.L2CacheHint.EVICT_LAST
          ),
          (
              "s",
              "d",
              "b",
              {
                  "collective_axes": "x",
                  "l2_cache_hint": common.L2CacheHint.EVICT_LAST,
              },
          ),
      )
      self.assertEqual(
          _call(l2_cache_hint=None), ("s", "d", "b", {"l2_cache_hint": None})
      )
      self.assertEqual(
          _call(l2_cache_hint=dyn_hint),
          ("s", "d", "b", {"l2_cache_hint": dyn_hint}),
      )
      common.copy_gmem_to_smem_with_l2_hint(
          "s", "d", barrier=None, l2_cache_hint=common.L2CacheHint.EVICT_FIRST
      )
      self.assertEqual(calls[-1], ("s", "d", None, {"l2_cache_hint": None}))
      sm80_dev = mock.Mock(platform="gpu", compute_capability="8.0")
      self.assertFalse(
          common.supports_l2_cache_hint(
              warpgroup_semantics=False, device=sm80_dev
          )
      )
      for bad_static in ("evict_first", OtherEnum.ZEROS):
        with self.assertRaisesRegex(TypeError, "Expected an L2CacheHint"):
          _call(l2_cache_hint=bad_static)  # type: ignore[arg-type]
      for bad_dyn in (
          jnp.array([1], jnp.int32),
          jnp.array(1.0, jnp.float32),
          jnp.array(1, jnp.int2),
      ):
        with self.assertRaisesRegex(ValueError, "Dynamic l2_cache_hint"):
          _call(l2_cache_hint=bad_dyn)


class GetL2CacheCapacityTest(parameterized.TestCase):

  @parameterized.parameters(
      ("10.0", 148, 132_644_864),
      ("10.0", 18, (132_644_864 * 18) // 148),
      ("10.3", 152, 135_528_448),
      ("10.7", 212, 132_120_576),
      ("9.0", 132, 52_428_800),
      ("9.0", 114, 52_428_800),
      ("9.0", 16, (52_428_800 * 16) // 132),
  )
  def test_sm_version_and_mig_lookup(self, cc, core_count, expected):
    dev = mock.Mock(
        platform="gpu",
        compute_capability=cc,
        core_count=core_count,
        l2_cache_size=None,
    )
    self.assertEqual(common.get_l2_cache_capacity(dev), expected)

  def test_prefers_direct_l2_cache_size_attribute(self):
    dev = mock.Mock(
        platform="gpu",
        compute_capability="11.0",
        core_count=200,
        l2_cache_size=268_435_456,
    )
    self.assertEqual(common.get_l2_cache_capacity(dev), 268_435_456)

  def test_abstract_device_falls_back_to_default_gpu_cc(self):
    default_dev = mock.Mock(
        platform="gpu",
        device_kind="NVIDIA B200",
        compute_capability="10.0",
        core_count=148,
        l2_cache_size=None,
    )
    abstract_dev = mock.Mock(
        platform="gpu",
        device_kind="NVIDIA B200",
        compute_capability=None,
        core_count=148,
        l2_cache_size=None,
    )
    with mock.patch.object(
        common.gpu_utils.backend, "get_default_device", return_value=default_dev
    ):
      self.assertEqual(
          common.get_l2_cache_capacity(abstract_dev), 132_644_864
      )

  @parameterized.parameters(
      ("cpu", None),
      ("gpu", "8.0"),
      ("gpu", "8.9"),
      ("gpu", "12.0"),
      ("gpu", "7.0"),
      ("gpu", None),
      ("gpu", "inf"),
      ("gpu", "<unk>"),
  )
  def test_returns_none_for_unsupported_devices(self, platform, cc):
    dev = mock.Mock(
        platform=platform,
        device_kind="u",
        compute_capability=cc,
        core_count=148,
        l2_cache_size=None,
    )
    self.assertIsNone(common.get_l2_cache_capacity(dev))


if __name__ == "__main__":
  absltest.main()
