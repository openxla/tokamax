# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.linear_softmax_cross_entropy_loss import reference
from tokamax._src.ops.linear_softmax_cross_entropy_loss import test_utils


class FlashLceReferenceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="ref_fwd_small_size_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=1024,
          reduction="sum",
      ),
      dict(
          testcase_name="ref_fwd_medium_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
      dict(
          testcase_name="ref_fwd_small_size_mean_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=1024,
          reduction="mean",
      ),
      dict(
          testcase_name="ref_fwd_medium_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
      ),
      dict(
          testcase_name="ref_fwd_small_size_none_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=1024,
          reduction="none",
      ),
  )
  def test_reference_fwd_running_correctly(
      self, b_dim, h_dim, v_dim, reduction
  ):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )

    loss, lse = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w, reduction=reduction
    )
    self.assertIsNotNone(loss)
    self.assertEqual(lse.dtype, jnp.float32)

  @parameterized.named_parameters(
      ("bf16", jnp.bfloat16),
      ("f16", jnp.float16),
      ("f32", jnp.float32),
  )
  def test_reference_lse_dtype_float32(self, dtype):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 128, 64, 256, dtype=dtype
    )
    _, lse = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w
    )
    self.assertEqual(lse.dtype, jnp.float32)

  @parameterized.named_parameters(
      dict(
          testcase_name="ref_bwd_small_size_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="ref_bwd_medium_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
      dict(
          testcase_name="ref_bwd_small_size_mean_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="ref_bwd_medium_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
      ),
      dict(
          testcase_name="ref_bwd_small_size_none_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="none",
      ),
  )
  def test_reference_bwd_matches_jax_grad(self, b_dim, h_dim, v_dim, reduction):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )

    if reduction == "none":
      dout = jax.random.normal(jax.random.key(123), (b_dim,))

      def loss_fn(x_in, w_in):
        loss, _ = reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x_in, labels, w_in, reduction="none"
        )
        return jnp.sum(dout * loss)

      jax_grad_x, jax_grad_w = jax.grad(loss_fn, argnums=(0, 1))(x, w)
    else:
      dout = 1.0
      (jax_grad_x, jax_grad_w), _ = jax.grad(
          reference.linear_softmax_cross_entropy_loss_fwd_reference,
          argnums=(0, 2),
          has_aux=True,
      )(x, labels, w, reduction=reduction)

    lse = jax.nn.logsumexp(x @ w, axis=-1)
    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction=reduction
        )
    )

    self.assertTrue(jnp.allclose(ref_grad_x, jax_grad_x, atol=3e-2, rtol=3e-2))
    self.assertTrue(jnp.allclose(ref_grad_w, jax_grad_w, atol=3e-2, rtol=3e-2))

  @parameterized.named_parameters(
      ("highest", jax.lax.Precision.HIGHEST),
      ("bf16_x3", jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3),
  )
  def test_reference_precision_bwd_matches_jax_grad(self, precision):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 256, 128, 512
    )
    (jax_dx, jax_dw), lse = jax.grad(
        reference.linear_softmax_cross_entropy_loss_fwd_reference,
        argnums=(0, 2),
        has_aux=True,
    )(x, labels, w, reduction="mean", precision=precision)
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        1.0, lse, x, labels, w, reduction="mean", precision=precision
    )
    self.assertTrue(jnp.allclose(ref_dx, jax_dx, atol=1e-4, rtol=1e-4))
    self.assertTrue(jnp.allclose(ref_dw, jax_dw, atol=1e-4, rtol=1e-4))

  @parameterized.named_parameters(
      ("zero_mean", 0, "mean"),
      ("partial_sum", 100, "sum"),
      ("partial_mean", 100, "mean"),
      ("partial_none", 100, "none"),
      ("above_b_mean", 500, "mean"),
  )
  def test_reference_num_valid_rows_matches_sliced(self, nv, reduction):
    b_dim, h_dim, v_dim = 256, 64, 512
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )
    clamped_nv = max(0, min(nv, b_dim))
    x_poisoned = x.at[clamped_nv:].set(jnp.nan)
    labels_poisoned = labels.at[clamped_nv:].set(-1)
    if reduction == "none":
      dout = (
          jnp.linspace(0.5, 1.5, b_dim, dtype=jnp.float32)
          .at[clamped_nv:]
          .set(jnp.nan)
      )
    else:
      dout = jnp.array(1.0, dtype=jnp.float32)
    nv_arr = jnp.int32(nv)
    loss, lse = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x_poisoned,
        labels_poisoned,
        w,
        reduction=reduction,
        num_valid_rows=nv_arr,
    )
    dx, dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        dout,
        lse,
        x_poisoned,
        labels_poisoned,
        w,
        reduction=reduction,
        num_valid_rows=nv_arr,
    )
    self.assertTrue(jnp.all(lse[clamped_nv:] == 0.0))
    self.assertTrue(jnp.all(dx[clamped_nv:] == 0.0))
    if reduction == "none":
      self.assertTrue(jnp.all(loss[clamped_nv:] == 0.0))
    if clamped_nv == 0:
      for arr in (loss, lse, dx, dw):
        self.assertTrue(jnp.all(arr == 0.0))
      return

    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x[:clamped_nv], labels[:clamped_nv], w, reduction=reduction
        )
    )
    ref_dout = dout[:clamped_nv] if reduction == "none" else dout
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        ref_dout,
        ref_lse,
        x[:clamped_nv],
        labels[:clamped_nv],
        w,
        reduction=reduction,
    )
    if reduction == "none":
      self.assertTrue(
          jnp.allclose(loss[:clamped_nv], ref_loss, atol=1e-4, rtol=1e-4)
      )
    else:
      self.assertTrue(jnp.allclose(loss, ref_loss, atol=1e-4, rtol=1e-4))
    self.assertTrue(
        jnp.allclose(lse[:clamped_nv], ref_lse, atol=1e-4, rtol=1e-4)
    )
    self.assertTrue(jnp.allclose(dx[:clamped_nv], ref_dx, atol=3e-2, rtol=3e-2))
    self.assertTrue(jnp.allclose(dw, ref_dw, atol=3e-2, rtol=3e-2))

  def test_num_valid_rows_clamps_wide_python_ints(self):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 64, 32, 128, dtype=jnp.float32
    )
    loss_hi, lse_hi = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w, reduction="mean", num_valid_rows=2**40
    )
    dx_hi, dw_hi = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        jnp.float32(1.0),
        lse_hi,
        x,
        labels,
        w,
        reduction="mean",
        num_valid_rows=2**40,
    )
    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction="mean"
        )
    )
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        jnp.float32(1.0), ref_lse, x, labels, w, reduction="mean"
    )
    self.assertTrue(jnp.allclose(loss_hi, ref_loss, atol=1e-5, rtol=1e-5))
    self.assertTrue(jnp.allclose(dx_hi, ref_dx, atol=1e-5, rtol=1e-5))
    self.assertTrue(jnp.allclose(dw_hi, ref_dw, atol=1e-5, rtol=1e-5))

    loss_lo, lse_lo = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w, reduction="mean", num_valid_rows=-(2**40)
    )
    dx_lo, dw_lo = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        jnp.float32(1.0),
        lse_lo,
        x,
        labels,
        w,
        reduction="mean",
        num_valid_rows=-(2**40),
    )
    self.assertEqual(float(loss_lo), 0.0)
    self.assertTrue(jnp.all(lse_lo == 0.0))
    self.assertTrue(jnp.all(dx_lo == 0.0))
    self.assertTrue(jnp.all(dw_lo == 0.0))

  def test_num_valid_rows_shape_1_and_wide_arrays(self):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 64, 32, 128, dtype=jnp.float32
    )
    nv_1d = jnp.array([30], dtype=jnp.int32)
    loss_1d, lse_1d = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w, reduction="mean", num_valid_rows=nv_1d
    )
    loss_0d, lse_0d = reference.linear_softmax_cross_entropy_loss_fwd_reference(
        x, labels, w, reduction="mean", num_valid_rows=jnp.int32(30)
    )
    self.assertTrue(jnp.allclose(loss_1d, loss_0d, atol=1e-6, rtol=1e-6))
    self.assertTrue(jnp.allclose(lse_1d, lse_0d, atol=1e-6, rtol=1e-6))

    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction="mean"
        )
    )
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        jnp.float32(1.0), ref_lse, x, labels, w, reduction="mean"
    )
    with jax.enable_x64():
      wide_hi_cases = (jnp.uint32(2**31 + 100), jnp.array([2**40], jnp.int64))
      wide_lo = jnp.array([-(2**40)], dtype=jnp.int64)
      for nv_hi in wide_hi_cases:
        loss_hi, lse_hi = (
            reference.linear_softmax_cross_entropy_loss_fwd_reference(
                x, labels, w, reduction="mean", num_valid_rows=nv_hi
            )
        )
        dx_hi, dw_hi = (
            reference.linear_softmax_cross_entropy_loss_bwd_reference(
                jnp.float32(1.0),
                lse_hi,
                x,
                labels,
                w,
                reduction="mean",
                num_valid_rows=nv_hi,
            )
        )
        self.assertTrue(jnp.allclose(loss_hi, ref_loss, atol=1e-5, rtol=1e-5))
        self.assertTrue(jnp.allclose(dx_hi, ref_dx, atol=1e-5, rtol=1e-5))
        self.assertTrue(jnp.allclose(dw_hi, ref_dw, atol=1e-5, rtol=1e-5))
      loss_lo, lse_lo = (
          reference.linear_softmax_cross_entropy_loss_fwd_reference(
              x, labels, w, reduction="mean", num_valid_rows=wide_lo
          )
      )
      self.assertEqual(float(loss_lo), 0.0)
      self.assertTrue(jnp.all(lse_lo == 0.0))

  @parameterized.named_parameters(
      dict(
          testcase_name="bool_py", make_nv=lambda: True, pattern="integer dtype"
      ),
      dict(
          testcase_name="float_py", make_nv=lambda: 3.5, pattern="integer dtype"
      ),
      dict(
          testcase_name="str_py", make_nv=lambda: "10", pattern="integer dtype"
      ),
      dict(
          testcase_name="float_arr",
          make_nv=lambda: jnp.float32(10.0),
          pattern="integer dtype",
      ),
      dict(
          testcase_name="bool_arr",
          make_nv=lambda: jnp.bool_(True),
          pattern="integer dtype",
      ),
      dict(
          testcase_name="shape_2",
          make_nv=lambda: jnp.array([1, 2], dtype=jnp.int32),
          pattern="scalar or shape",
      ),
      dict(
          testcase_name="shape_1x1",
          make_nv=lambda: jnp.array([[1]], dtype=jnp.int32),
          pattern="scalar or shape",
      ),
  )
  def test_num_valid_rows_invalid_raises(self, make_nv: Any, pattern: str):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 64, 32, 128, dtype=jnp.float32
    )
    with self.assertRaisesRegex(ValueError, pattern):
      reference.linear_softmax_cross_entropy_loss_fwd_reference(
          x, labels, w, num_valid_rows=make_nv()
      )


if __name__ == "__main__":
  absltest.main()
