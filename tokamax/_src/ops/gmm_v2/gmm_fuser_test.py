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
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental.pallas import fuser
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import config
from tokamax._src.ops.gmm_v2 import gmm_fuser
from tokamax._src.ops.gmm_v2 import gmm_v2
from tokamax._src.ops.gmm_v2 import tgmm_v2
from tokamax._src.ops.gmm_v2 import util
from tokamax.ops import op_fusion


def _rms_norm(
    x: jax.Array, weight: jax.Array, eps: float = 1e-6
) -> jax.Array:
  ms = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
  return (x.astype(jnp.float32) * jax.lax.rsqrt(ms + eps)).astype(
      x.dtype
  ) * weight


class GmmFuserTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
      skewed_groups=[False, True],
  )
  def test_gmm_v2_fusible_prologue_and_epilogue(
      self, fuse_decorator, disable_multi_core_mode, skewed_groups
  ):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3 = jax.random.split(jax.random.key(0), 4)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16)
    out_bias = jax.random.normal(k3, (1, n), jnp.bfloat16)

    @jax.jit
    @fuse_decorator
    def fused_gmm(x, w, r, b, gs):
      x_norm = _rms_norm(x, w)
      out = gmm_fuser.gmm_v2_fusible(x_norm, r, gs)
      return jax.nn.silu(out + b)

    gs = (
        jnp.array([3, 2, 17, m - 22], dtype=jnp.int32)
        if skewed_groups
        else util.get_group_sizes(m, num_groups)
    )
    with config.disable_multi_core_mode(disable_multi_core_mode):
      actual = fused_gmm(lhs, rms_weight, rhs, out_bias, gs)
      expected = jax.nn.silu(
          gmm_v2.gmm_v2(_rms_norm(lhs, rms_weight), rhs, gs) + out_bias
      )
      chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.named_parameters(
      dict(
          testcase_name="m65536_k1280_n1536_g128",
          m=65536,
          k=1280,
          n=1536,
          num_groups=128,
      ),
      dict(
          testcase_name="m147456_k1280_n512_g32",
          m=147456,
          k=1280,
          n=512,
          num_groups=32,
      ),
      dict(
          testcase_name="m98304_k1280_n1536_g128",
          m=98304,
          k=1280,
          n=1536,
          num_groups=128,
      ),
  )
  def test_gmm_v2_fusible_residual_add_epilogue(self, m, k, n, num_groups):
    """Test `GMM(lhs, rhs, group_sizes) + residual` can be fused into the kernel."""
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    residual = jax.random.normal(k2, (m, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    @jax.jit
    @op_fusion.fuse
    def fused_gmm(x, r, res, gs):
      return gmm_fuser.gmm_v2_fusible(x, r, gs) + res

    actual = fused_gmm(lhs, rhs, residual, group_sizes)
    expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes) + residual
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.named_parameters(
      dict(
          testcase_name="full_tile_n",
          n=256,
          tile_n=256,
          expected_error=None,
          multi_output=False,
      ),
      dict(
          testcase_name="full_tile_n_multi_output",
          n=256,
          tile_n=256,
          expected_error=None,
          multi_output=True,
      ),
      dict(
          testcase_name="half_tile_n_not_compatible_with_lax_split_semantic",
          n=512,
          tile_n=256,
          # `jax.lax.split`'s semantic is not compatible if you have tile_n
          # that does not span over the whole hidden dimension.
          expected_error="split over partial blocks not supported",
          multi_output=False,
      ),
      dict(
          testcase_name="non_divisible_tile_n",
          n=768,
          tile_n=512,
          # For width-changing epilogues, require `n` to be divisible by
          # `tile_n` so every N-tile has the same unpadded width and maps
          # `epilogue([tile_m, tile_n]) => [tile_m, new_tile_n]` cleanly onto
          # equal, lane-aligned output tiles (`new_tile_n = new_n // num_n`).
          expected_error="Width-changing output fusion requires raw_out",
          multi_output=False,
      ),
  )
  def test_gmm_v2_fusible_swiglu_split_epilogue(
      self, n, tile_n, expected_error, multi_output
  ):
    """Test `h = GMM(lhs, rhs); gate, up = split(h); silu(gate) * up`."""
    m, k, num_groups = 256, 256, 4
    k0, k1 = jax.random.split(jax.random.key(7), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    def swiglu(h):
      gate, up = jax.lax.split(h, (n // 2, n // 2), axis=-1)
      # Cast the gate and up to float32 before element-wise op because
      # f32 is more numerically stable.
      out = (
          jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)
      ).astype(h.dtype)
      return (out, gate, up) if multi_output else out

    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=tile_n, bucket_base=64
    )

    @jax.jit
    @op_fusion.fuse
    def fused_gmm(x, r, gs):
      return swiglu(gmm_fuser.gmm_v2_fusible(x, r, gs, tile_info=tile_info))

    if expected_error is not None:
      with self.assertRaisesRegex(NotImplementedError, expected_error):
        fused_gmm(lhs, rhs, group_sizes)
      return

    actual = fused_gmm(lhs, rhs, group_sizes)
    expected = swiglu(gmm_v2.gmm_v2(lhs, rhs, group_sizes))
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  def test_gmm_v2_fusible_non_divisible_tile_n_element_wise_op(self):
    m, k, n, num_groups = 256, 256, 768, 4
    k0, k1 = jax.random.split(jax.random.key(8), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=512, bucket_base=64
    )

    @jax.jit
    @op_fusion.fuse
    def fused_gmm(x, r, gs):
      return jax.nn.silu(
          gmm_fuser.gmm_v2_fusible(x, r, gs, tile_info=tile_info)
      )

    actual = fused_gmm(lhs, rhs, group_sizes)
    expected = jax.nn.silu(gmm_v2.gmm_v2(lhs, rhs, group_sizes))
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.named_parameters(
      dict(
          testcase_name="m65536_k1280_n1536_g128",
          m=65536,
          k=1280,
          n=1536,
          num_groups=128,
      ),
      dict(
          testcase_name="m147456_k1280_n512_g32",
          m=147456,
          k=1280,
          n=512,
          num_groups=32,
      ),
      dict(
          testcase_name="m98304_k1280_n1536_g128",
          m=98304,
          k=1280,
          n=1536,
          num_groups=128,
      ),
  )
  def test_gmm_v2_fusible_multi_output_epilogue(self, m, k, n, num_groups):
    """Tests multi-output epilogue: `h = GMM(lhs, rhs); return swish(h), d(swish)/dh`."""
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    def act_and_grad(h_f32):
      # Inline swish to avoid `block_spec._call_jaxpr_eval_rule` bug in
      # JAX <= 0.12.0 on `jax.jit`-ed `jax.nn.swish` function.
      def swish(h):
        return h * jax.lax.logistic(h)
      act_f32, vjp_fn = jax.vjp(swish, h_f32)
      (dact_f32,) = vjp_fn(jnp.ones_like(act_f32))
      return act_f32.astype(jnp.bfloat16), dact_f32.astype(jnp.bfloat16)

    @jax.jit
    @op_fusion.fuse
    def fused_gmm(x, r, gs):
      h_f32 = gmm_fuser.gmm_v2_fusible(
          x, r, gs, preferred_element_type=jnp.float32
      )
      return act_and_grad(h_f32)

    actual = fused_gmm(lhs, rhs, group_sizes)
    ref_h_f32 = gmm_v2.gmm_v2(
        lhs, rhs, group_sizes, preferred_element_type=jnp.float32  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = act_and_grad(ref_h_f32)
    self.assertEqual(actual[0].dtype, jnp.bfloat16)
    self.assertEqual(actual[1].dtype, jnp.bfloat16)
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  def test_gmm_v2_fusible_rhs_prologue(self):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(1), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    rhs_scale_factor = jax.random.uniform(
        k2, (1, 1, n), jnp.bfloat16, minval=0.5, maxval=1.5
    )
    group_sizes = util.get_group_sizes(m, num_groups)

    @jax.jit
    @fuser.fuse
    def fused_gmm(x, r, s, gs):
      return gmm_fuser.gmm_v2_fusible(x, r * s, gs)

    actual = fused_gmm(lhs, rhs, rhs_scale_factor, group_sizes)
    expected = gmm_v2.gmm_v2(lhs, rhs * rhs_scale_factor, group_sizes)
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  def test_gmm_v2_fusible_quantized_and_fuse_act(self):
    m, k, n, num_groups = 256, 256, 512, 4
    k0, k1, k2 = jax.random.split(jax.random.key(2), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16)
    rhs_q, rhs_scale = util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=256  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = util.get_group_sizes(m, num_groups)

    @jax.jit
    @fuser.fuse
    def fused_gmm(x, w, rq, rs, gs):
      return gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rq,
          gs,
          rhs_scale=rs,
          fuse_act="silu",
          preferred_element_type=jnp.bfloat16,
      )

    actual = fused_gmm(lhs, rms_weight, rhs_q, rhs_scale, group_sizes)
    expected = gmm_v2.gmm_v2(
        _rms_norm(lhs, rms_weight),
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        fuse_act="silu",
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
  )
  def test_gmm_v2_fusible_rhs_buffer_count(
      self, fuse_decorator, disable_multi_core_mode
  ):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(7), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16)
    gs = jnp.array([0, 32, 64, m - 96], dtype=jnp.int32)
    tile_info = gmm_v2.TileSizes(
        tile_m=128,
        tile_k=256,
        tile_n=128,
        bucket_base=128,
        rhs_buffer_count=2,
    )

    @jax.jit
    @fuse_decorator
    def fused_gmm(x, w, r, group_sizes):
      return jax.nn.silu(
          gmm_fuser.gmm_v2_fusible(
              _rms_norm(x, w),
              r,
              group_sizes,
              tile_info=tile_info,
          )
      )

    with config.disable_multi_core_mode(disable_multi_core_mode):
      lowered_text = fused_gmm.lower(lhs, rms_weight, rhs, gs).as_text()
      self.assertIn("rhsbuf_2", lowered_text)
      actual = fused_gmm(lhs, rms_weight, rhs, gs)
      expected = jax.nn.silu(
          gmm_v2.gmm_v2(
              _rms_norm(lhs, rms_weight),
              rhs,
              gs,
              tile_info=tile_info,
          )
      )
      chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
  )
  def test_tgmm_v2_fusible_prologue_and_epilogue(
      self, fuse_decorator, disable_multi_core_mode
  ):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(3), 5)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (m, n), jnp.bfloat16)
    rhs_gain = jax.random.uniform(
        k3, (1, n), jnp.bfloat16, minval=0.5, maxval=1.5
    )
    out_bias = jax.random.normal(k4, (num_groups, 1, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    @jax.jit
    @fuse_decorator
    def fused_tgmm(x, w, dy, gain, b, gs):
      out = gmm_fuser.tgmm_v2_fusible(
          _rms_norm(x, w),
          dy * gain,
          gs,
          num_groups,
          preferred_element_type=jnp.bfloat16,
      )
      return out + b

    with config.disable_multi_core_mode(disable_multi_core_mode):
      actual = fused_tgmm(lhs, rms_weight, rhs, rhs_gain, out_bias, group_sizes)
      expected = (
          tgmm_v2.tgmm_v2(
              _rms_norm(lhs, rms_weight),
              rhs * rhs_gain,
              group_sizes,
              num_groups,
              preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          )
          + out_bias
      )
      chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
  )
  def test_tgmm_v2_fusible_transpose_out(self, fuse_decorator):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3 = jax.random.split(jax.random.key(7), 4)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    dout = jax.random.normal(k2, (m, n), jnp.bfloat16)
    out_bias_t = jax.random.normal(k3, (num_groups, 1, k), jnp.bfloat16)
    gs_tgmm = jnp.array([7, 19, 65, m - 91], dtype=jnp.int32)

    @jax.jit
    @fuse_decorator
    def fused_tgmm_transpose_out(x, w, dy, b_t, group_sizes):
      return (
          gmm_fuser.tgmm_v2_fusible(
              _rms_norm(x, w),
              dy,
              group_sizes,
              num_groups,
              preferred_element_type=jnp.bfloat16,
              transpose_out=True,
          )
          + b_t
      )

    tgmm_actual = fused_tgmm_transpose_out(
        lhs, rms_weight, dout, out_bias_t, gs_tgmm
    )
    tgmm_expected = (
        tgmm_v2.tgmm_v2(
            _rms_norm(lhs, rms_weight),
            dout,
            gs_tgmm,
            num_groups,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
            transpose_out=True,
        )
        + out_bias_t
    )
    chex.assert_trees_all_close(
        tgmm_actual, tgmm_expected, atol=2e-2, rtol=2e-2
    )

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
  )
  def test_tgmm_v2_fusible_lhs_scale(self, fuse_decorator):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(8), 5)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    dout = jax.random.normal(k2, (m, n), jnp.bfloat16)
    lhs_scale = jax.random.uniform(
        k3, (num_groups, 1, k), jnp.float32, minval=0.5, maxval=1.5
    )
    rhs_scale = jax.random.uniform(
        k4, (1, 1, n), jnp.float32, minval=0.5, maxval=1.5
    )
    gs_tgmm = jnp.array([7, 19, 65, m - 91], dtype=jnp.int32)

    @jax.jit
    @fuse_decorator
    def fused_tgmm(x, w, dy, l_scale, r_scale, group_sizes):
      return gmm_fuser.tgmm_v2_fusible(
          _rms_norm(x, w),
          dy,
          group_sizes,
          num_groups,
          rhs_scale=r_scale,
          lhs_scale=l_scale,
          preferred_element_type=jnp.bfloat16,
          transpose_out=False,
      )

    actual = fused_tgmm(
        lhs, rms_weight, dout, lhs_scale, rhs_scale, gs_tgmm
    )
    expected = tgmm_v2.tgmm_v2(
        _rms_norm(lhs, rms_weight),
        dout,
        gs_tgmm,
        num_groups,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=False,
    )
    chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[None, fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
      skewed_groups=[False, True],
  )
  def test_gmm_v2_fusible_no_fusion(
      self, fuse_decorator, disable_multi_core_mode, skewed_groups
  ):
    m, k, n, num_groups = 200, 256, 256, 4
    k0, k1 = jax.random.split(jax.random.key(4), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    gs = (
        jnp.array([3, 2, 17, m - 22], dtype=jnp.int32)
        if skewed_groups
        else util.get_group_sizes(m, num_groups)
    )

    def run_gmm(x, r, group_sizes):
      return gmm_fuser.gmm_v2_fusible(x, r, group_sizes)

    if fuse_decorator is not None:
      run_gmm = fuse_decorator(run_gmm)
    run_gmm = jax.jit(run_gmm)

    with config.disable_multi_core_mode(disable_multi_core_mode):
      actual = run_gmm(lhs, rhs, gs)
      expected = gmm_v2.gmm_v2(lhs, rhs, gs)
      chex.assert_trees_all_equal(actual, expected)

  @parameterized.product(
      fuse_decorator=[None, fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
      skewed_groups=[False, True],
  )
  def test_tgmm_v2_fusible_no_fusion(
      self, fuse_decorator, disable_multi_core_mode, skewed_groups
  ):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1 = jax.random.split(jax.random.key(5), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    dout = jax.random.normal(k1, (m, n), jnp.bfloat16)
    gs = (
        jnp.array([3, 2, 17, m - 22], dtype=jnp.int32)
        if skewed_groups
        else util.get_group_sizes(m, num_groups)
    )

    def run_tgmm(x, dy, group_sizes):
      return gmm_fuser.tgmm_v2_fusible(
          x, dy, group_sizes, num_groups, preferred_element_type=jnp.bfloat16
      )

    if fuse_decorator is not None:
      run_tgmm = fuse_decorator(run_tgmm)
    run_tgmm = jax.jit(run_tgmm)

    with config.disable_multi_core_mode(disable_multi_core_mode):
      actual = run_tgmm(lhs, dout, gs)
      expected = tgmm_v2.tgmm_v2(
          lhs, dout, gs, num_groups, preferred_element_type=jnp.bfloat16  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      chex.assert_trees_all_equal(actual, expected)

  def test_direct_unfused_calls(self):
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(6), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    dout = jax.random.normal(k2, (m, n), jnp.bfloat16)
    group_sizes = util.get_group_sizes(m, num_groups)

    gmm_actual = gmm_fuser.gmm_v2_fusible(lhs, rhs, group_sizes)
    gmm_expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes)
    chex.assert_trees_all_equal(gmm_actual, gmm_expected)

    tgmm_actual = gmm_fuser.tgmm_v2_fusible(
        lhs, dout, group_sizes, num_groups, preferred_element_type=jnp.bfloat16
    )
    tgmm_expected = tgmm_v2.tgmm_v2(
        lhs, dout, group_sizes, num_groups, preferred_element_type=jnp.bfloat16  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(tgmm_actual, tgmm_expected)

    gmm_with_psum = gmm_v2.gmm_v2(
        lhs, rhs, group_sizes, partial_sum=dout
    )
    chex.assert_trees_all_close(
        gmm_with_psum, gmm_expected + dout, atol=2e-2, rtol=2e-2
    )
    tgmm_psum_init = jnp.ones_like(tgmm_expected)
    tgmm_with_psum = tgmm_v2.tgmm_v2(
        lhs,
        dout,
        group_sizes,
        num_groups,
        partial_sum=tgmm_psum_init,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(
        tgmm_with_psum, tgmm_expected + tgmm_psum_init, atol=2e-2, rtol=2e-2
    )

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
  )
  def test_fusible_row_lhs_scale(self, fuse_decorator):
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(9), 5)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs_f = jax.random.uniform(k2, (num_groups, k, n), jnp.float32, -0.5, 0.5)
    rhs_q, rhs_scale_q = util.quantize_tensor(
        rhs_f,
        # Intentionally pass float8 dtype to util.quantize_tensor.
        jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=k,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    row_lhs_scale = (
        jax.random.uniform(k3, (m, 1), jnp.float32, 0.2, 1.5) / fp8_max
    )
    out_bias = jax.random.normal(k4, (1, n), jnp.bfloat16)
    gs = jnp.array([19, 0, 145, 92], dtype=jnp.int32)

    @jax.jit
    @fuse_decorator
    def fused_row_scale(x, w, rq, rs, ls, b, group_sizes):
      out = gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rq,
          group_sizes,
          rhs_scale=rs,
          lhs_scale=ls,
          preferred_element_type=jnp.bfloat16,
      )
      return out + b

    actual_rs = fused_row_scale(
        lhs, rms_weight, rhs_q, rhs_scale, row_lhs_scale, out_bias, gs
    )
    expected_rs = (
        gmm_v2.gmm_v2(
            _rms_norm(lhs, rms_weight),
            rhs_q,
            gs,
            rhs_scale=rhs_scale,
            lhs_scale=row_lhs_scale,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
        + out_bias
    )
    chex.assert_trees_all_close(actual_rs, expected_rs, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
  )
  def test_fusible_dynamic_lhs_quant_options(
      self, fuse_decorator, disable_multi_core_mode
  ):
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    m, k, n, num_groups = 256, 512, 256, 4
    k0, k1, k2, k3 = jax.random.split(jax.random.key(10), 4)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs_f = jax.random.uniform(k2, (num_groups, k, n), jnp.float32, -0.5, 0.5)
    rhs_q, rhs_scale_q = util.quantize_tensor(
        rhs_f,
        # Intentionally pass float8 dtype to util.quantize_tensor.
        jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=k,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    out_bias = jax.random.normal(k3, (1, n), jnp.bfloat16)
    gs = jnp.array([19, 0, 145, 92], dtype=jnp.int32)

    @jax.jit
    @fuse_decorator
    def fused_quant_opts(x, w, rq, rs, b, group_sizes):
      out = gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rq,
          group_sizes,
          rhs_scale=rs,
          lhs_quant_block_size=256,
          lhs_f32_scale=True,
          lhs_hoist_quant=True,
          preferred_element_type=jnp.bfloat16,
      )
      return out + b

    with config.disable_multi_core_mode(disable_multi_core_mode):
      lowered_text = fused_quant_opts.lower(
          lhs, rms_weight, rhs_q, rhs_scale, out_bias, gs
      ).as_text()
      self.assertIn("-lqbs_256-lf32s-lhoist", lowered_text)
      actual = fused_quant_opts(lhs, rms_weight, rhs_q, rhs_scale, out_bias, gs)
      expected = (
          gmm_v2.gmm_v2(
              _rms_norm(lhs, rms_weight),
              rhs_q,
              gs,
              rhs_scale=rhs_scale,
              lhs_quant_block_size=256,
              lhs_f32_scale=True,
              lhs_hoist_quant=True,
              preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          )
          + out_bias
      )
      chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      fuse_decorator=[fuser.fuse, op_fusion.fuse],
      disable_multi_core_mode=[False, True],
  )
  def test_fusible_vmem_rhs_dequant(
      self, fuse_decorator, disable_multi_core_mode
  ):
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(11), 5)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs_f = jax.random.uniform(k2, (num_groups, k, n), jnp.float32, -0.5, 0.5)
    rhs_q, rhs_scale_q = util.quantize_tensor(
        rhs_f,
        # Intentionally pass float8 dtype to util.quantize_tensor.
        jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=k,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_codes_t = jnp.swapaxes(rhs_q, 1, 2)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    contract_scale = (
        jnp.abs(jax.random.normal(k3, (num_groups, 1, k), jnp.float32)) + 0.2
    ) / fp8_max
    out_bias = jax.random.normal(k4, (1, n), jnp.bfloat16)
    gs = jnp.array([19, 0, 145, 92], dtype=jnp.int32)

    @jax.jit
    @fuse_decorator
    def fused_contract_dequant(x, w, rc, cs, b, group_sizes):
      out = gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rc,
          group_sizes,
          transpose_rhs=True,
          rhs_contract_scale=cs,
          preferred_element_type=jnp.bfloat16,
      )
      return out + b

    @jax.jit
    @fuse_decorator
    def fused_vmem_dequant(x, w, rq, rs, b, group_sizes):
      out = gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rq,
          group_sizes,
          rhs_scale=rs,
          dequant_rhs_in_vmem=True,
          rhs_dequant_dtype=jnp.bfloat16,
          preferred_element_type=jnp.bfloat16,
      )
      return out + b

    with config.disable_multi_core_mode(disable_multi_core_mode):
      self.assertIn(
          "-rhs_cdq",
          fused_contract_dequant.lower(
              lhs, rms_weight, rhs_codes_t, contract_scale, out_bias, gs
          ).as_text(),
      )
      actual_cdq = fused_contract_dequant(
          lhs, rms_weight, rhs_codes_t, contract_scale, out_bias, gs
      )
      expected_cdq = (
          gmm_v2.gmm_v2(
              _rms_norm(lhs, rms_weight),
              rhs_codes_t,
              gs,
              transpose_rhs=True,
              rhs_contract_scale=contract_scale,
              preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          )
          + out_bias
      )
      chex.assert_trees_all_close(
          actual_cdq, expected_cdq, atol=2e-2, rtol=2e-2
      )

      self.assertIn(
          "-rhs_vmem_dq",
          fused_vmem_dequant.lower(
              lhs, rms_weight, rhs_q, rhs_scale, out_bias, gs
          ).as_text(),
      )
      actual_dq = fused_vmem_dequant(
          lhs, rms_weight, rhs_q, rhs_scale, out_bias, gs
      )
      expected_dq = (
          gmm_v2.gmm_v2(
              _rms_norm(lhs, rms_weight),
              rhs_q,
              gs,
              rhs_scale=rhs_scale,
              dequant_rhs_in_vmem=True,
              rhs_dequant_dtype=jnp.bfloat16,
              preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          )
          + out_bias
      )
      chex.assert_trees_all_close(actual_dq, expected_dq, atol=2e-2, rtol=2e-2)

  @parameterized.product(transpose_rhs=[True, False])
  def test_fusible_rhs_contract_dequant_unsupported_with_fused_rhs(
      self, transpose_rhs
  ):
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    lhs = jnp.zeros((128, 256), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.zeros((4, 256, 256), dtype=jnp.bfloat16)
    contract_scale = jnp.ones((4, 1, 256), dtype=jnp.float32)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)

    @jax.jit
    @op_fusion.fuse
    def fused_rhs_cdq(x, r, cs, group_sizes):
      return gmm_fuser.gmm_v2_fusible(
          x,
          r.astype(jnp.float8_e4m3fn),
          group_sizes,
          transpose_rhs=transpose_rhs,
          rhs_contract_scale=cs,
      )

    with self.assertRaisesRegex(NotImplementedError, "rhs_contract_scale"):
      fused_rhs_cdq(lhs, rhs_bf16, contract_scale, gs)

  @parameterized.product(transpose_rhs=[False, True])
  def test_fusible_vmem_rhs_dequant_prologue_rhs(self, transpose_rhs):
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    m, k, n, num_groups = 128, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(12), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs_shape = (num_groups, n, k) if transpose_rhs else (num_groups, k, n)
    rhs_bf16 = jax.random.uniform(k1, rhs_shape, jnp.bfloat16, -0.5, 0.5)
    rhs_scale = (
        jnp.abs(jax.random.normal(k2, (num_groups, 2, 1, n), jnp.float32)) + 0.1
    )
    gs = jnp.array([19, 0, 65, 44], dtype=jnp.int32)

    @jax.jit
    @op_fusion.fuse
    def fused_rhs_dequant(x, r, rs, group_sizes):
      return gmm_fuser.gmm_v2_fusible(
          x,
          r.astype(jnp.float8_e4m3fn),
          group_sizes,
          rhs_scale=rs,
          transpose_rhs=transpose_rhs,
          dequant_rhs_in_vmem=True,
          rhs_dequant_dtype=jnp.bfloat16,
          preferred_element_type=jnp.bfloat16,
      )

    actual = fused_rhs_dequant(lhs, rhs_bf16, rhs_scale, gs)
    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_bf16.astype(jnp.float8_e4m3fn),
        gs,
        rhs_scale=rhs_scale,
        transpose_rhs=transpose_rhs,
        dequant_rhs_in_vmem=True,
        rhs_dequant_dtype=jnp.bfloat16,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.parameters(fuser.fuse, op_fusion.fuse)
  def test_fusible_out_scale(self, fuse_decorator):
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("FP8 e5m2 out_scale test requires TPU gen 7+.")
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(13), 6)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs_codes_t = jax.random.normal(
        k2, (num_groups, n, k), jnp.float32
    ).astype(jnp.float8_e4m3fn)
    contract_scale = (
        jnp.abs(jax.random.normal(k3, (num_groups, 1, k), jnp.float32)) + 0.2
    )
    out_scale = jax.random.uniform(k4, (m, 1), jnp.float32, 0.5, 10.0)
    out_bias = jax.random.normal(k5, (1, n), jnp.bfloat16)
    gs = jnp.array([19, 0, 145, 92], dtype=jnp.int32)
    q_dtype = jnp.dtype(jnp.float8_e5m2)

    @jax.jit
    @fuse_decorator
    def fused_out_scale(x, w, rc, cs, os, b, group_sizes):
      out = gmm_fuser.gmm_v2_fusible(
          _rms_norm(x, w),
          rc,
          group_sizes,
          lhs_quant_dtype=q_dtype,
          transpose_rhs=True,
          out_scale=os,
          rhs_contract_scale=cs,
          preferred_element_type=jnp.dtype(jnp.bfloat16),
      )
      return out + b

    lowered = fused_out_scale.lower(
        lhs, rms_weight, rhs_codes_t, contract_scale, out_scale, out_bias, gs
    ).as_text()
    self.assertIn("-os", lowered)
    actual = fused_out_scale(
        lhs, rms_weight, rhs_codes_t, contract_scale, out_scale, out_bias, gs
    )
    expected = (
        gmm_v2.gmm_v2(
            _rms_norm(lhs, rms_weight),
            rhs_codes_t,
            gs,
            lhs_quant_dtype=q_dtype,
            transpose_rhs=True,
            out_scale=out_scale,
            rhs_contract_scale=contract_scale,
            preferred_element_type=jnp.dtype(jnp.bfloat16),
        )
        + out_bias
    )
    chex.assert_trees_all_close(actual, expected, atol=5e-2, rtol=5e-2)


if __name__ == "__main__":
  absltest.main()
