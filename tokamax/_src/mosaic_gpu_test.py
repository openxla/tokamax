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

import functools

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


_LDMATRIX_INT4 = plgpu.Layout.TILED(
    plgpu.Tiling(((128, 32), (32, 32), (8, 32), (8,))),
    warp_dims=(-7,),
    lane_dims=(-3, -2),
    vector_dim=-1,
)
_STMATRIX_FP8 = plgpu.Layout.TILED(
    plgpu.Tiling(((128, 16), (32, 16), (8, 16), (4,))),
    warp_dims=(-7,),
    lane_dims=(-3, -2),
    vector_dim=-1,
)
_SPLIT_LAYOUTS = dict(
    tmem=(
        plgpu.Layout.TCGEN05_TMEM_NATIVE(8),
        plgpu.Layout.TCGEN05_TMEM_NATIVE(4),
    ),
    stmatrix=(_LDMATRIX_INT4, _STMATRIX_FP8),
)


def _even_odd_order(size: int, group: int) -> np.ndarray:
  within = np.concatenate([np.arange(0, group, 2), np.arange(1, group, 2)])
  return (np.arange(0, size, group)[:, None] + within).ravel()


def _random_int4(shape: tuple[int, ...], seed: int) -> jax.Array:
  x = jax.random.randint(jax.random.key(seed), shape, -8, 8, jnp.int8)
  return x.astype(jnp.int4)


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

  @parameterized.named_parameters(
      dict(testcase_name="tmem", split="tmem", group=8),
      dict(testcase_name="stmatrix", split="stmatrix", group=32),
  )
  def test_encode_i4_as_biased_f8e4m3fn_deinterleaved(self, split, group):
    in_layout, out_layout = _SPLIT_LAYOUTS[split]
    shape = (128, 128)

    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn),
    )
    def kernel(x_ref, o_ref):
      x = plgpu.load(x_ref, layout=in_layout, optimized=False)
      x = common.int4_as_biased_f8e4m3fn_deinterleaved(x, in_layout, out_layout)
      plgpu.store(o_ref, x, optimized=False)

    x = _random_int4(shape, seed=2)
    actual = kernel(x).astype(jnp.float32) * 512 - 8
    order = _even_odd_order(shape[1], group)
    np.testing.assert_array_equal(actual, x.astype(jnp.float32)[:, order])

  def test_encode_i4_as_biased_f8e4m3fn_ldmatrix_stmatrix_smem(self):
    shape = (128, 128)

    @functools.partial(
        plgpu.kernel,
        out_type=jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn),
        scratch_types=dict(
            x_smem=common.tiled_swizzled_smem(shape, jnp.int4, swizzle=64),
            o_smem=common.tiled_swizzled_smem(
                shape, jnp.float8_e4m3fn, swizzle=64
            ),
            barrier=plgpu.Barrier(),
        ),
    )
    def kernel(x_gmem, o_gmem, x_smem, o_smem, barrier):
      plgpu.copy_gmem_to_smem(x_gmem, x_smem, barrier=barrier)
      plgpu.barrier_wait(barrier)
      x = plgpu.load(x_smem, layout=_LDMATRIX_INT4)
      o_smem[...] = common.int4_as_biased_f8e4m3fn_deinterleaved(
          x, _LDMATRIX_INT4, _STMATRIX_FP8
      )
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(o_smem, o_gmem)
      plgpu.wait_smem_to_gmem(0)

    x = _random_int4(shape, seed=3)
    actual = kernel(x).astype(jnp.float32) * 512 - 8
    order = _even_odd_order(shape[1], 32)
    np.testing.assert_array_equal(actual, x.astype(jnp.float32)[:, order])

  def test_encode_i4_as_biased_f8e4m3fn_deinterleaved_validation(self):
    x = _random_int4((128, 128), seed=4)
    with self.assertRaisesRegex(ValueError, "tile halved"):
      common.int4_as_biased_f8e4m3fn_deinterleaved(
          x, _LDMATRIX_INT4, plgpu.Layout.TCGEN05_TMEM_NATIVE(4)
      )
    with self.assertRaisesRegex(NotImplementedError, "8 consecutive"):
      common.int4_as_biased_f8e4m3fn_deinterleaved(
          x,
          plgpu.Layout.TCGEN05_TMEM_NATIVE(4),
          plgpu.Layout.TCGEN05_TMEM_NATIVE(2),
      )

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
    smem_union = plgpu.RefUnion(
        (plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((128,), jnp.float32)),
        plgpu.SMEM((256,), jnp.float32),
    )
    self.assertEqual(common.estimate_smem_bytes(smem_union), 2048)

    tmem_union = plgpu.RefUnion(
        plgpu.TMEM((128, 64), jnp.float32),
        plgpu.TMEM((128, 128), jnp.float16, packed=True),
    )
    self.assertEqual(common.estimate_smem_bytes(tmem_union), 4)


if __name__ == "__main__":
  absltest.main()
