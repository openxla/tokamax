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

import itertools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src import hlo_utils
from tokamax._src.ops.linear_softmax_cross_entropy_loss import api
from tokamax._src.ops.linear_softmax_cross_entropy_loss import test_utils


def _api_fwd_bwd_matches_reference_test_cases():
  sizes = [
      ("small", 1024, 512, 2048),
      ("small_unaligned", 1024, 520, 2049),
      ("medium", 4096, 1024, 4096),
  ]
  reductions = ["sum", "mean"]

  for (size_name, b, h, v), reduction, impl in itertools.product(
      sizes,
      reductions,
      list(api.IMPLEMENTATIONS.keys()) + [None],
  ):
    yield dict(
        testcase_name=f"{size_name}_{reduction}_{impl}",
        b_dim=b,
        h_dim=h,
        v_dim=v,
        reduction=reduction,
        test_impl=impl,
        reference_impl="xla",
    )


class ApiTest(parameterized.TestCase):

  @parameterized.named_parameters(*_api_fwd_bwd_matches_reference_test_cases())
  def test_api_fwd_bwd_matches_reference(
      self,
      b_dim,
      h_dim,
      v_dim,
      reduction,
      test_impl,
      reference_impl,
  ):
    if test_impl == "mosaic_tpu" and jax.default_backend() != "tpu":
      self.skipTest("Pallas Mosaic TPU is only supported on TPUs.")

    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )

    test_loss, (test_x_grad, test_w_grad) = jax.value_and_grad(
        api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
    )(x, labels, w, reduction=reduction, implementation=test_impl)

    ref_loss, (ref_x_grad, ref_w_grad) = jax.value_and_grad(
        api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
    )(x, labels, w, reduction=reduction, implementation=reference_impl)

    self.assertTrue(jnp.allclose(ref_loss, test_loss, atol=1e-4, rtol=1e-4))
    self.assertTrue(jnp.allclose(ref_x_grad, test_x_grad, atol=3e-2, rtol=3e-2))
    self.assertTrue(jnp.allclose(ref_w_grad, test_w_grad, atol=3e-2, rtol=3e-2))

  @parameterized.named_parameters(
      dict(
          testcase_name="small_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="medium_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
  )
  def test_correct_implementation_used(
      self,
      b_dim,
      h_dim,
      v_dim,
      reduction,
  ):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )

    opspecs = hlo_utils.get_opspecs(
        jax.jit(
            jax.value_and_grad(
                api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
            ),
            static_argnames=[
                "reduction",
                "implementation",
            ],
        ).lower(x, labels, w, reduction=reduction),
        include_xla_kernels=False,
    )

    if jax.default_backend() == "tpu":
      mosaic_tpu_impl = type(api.IMPLEMENTATIONS.get("mosaic_tpu"))
      self.assertIsInstance(opspecs[0].op, mosaic_tpu_impl)
    else:
      # CPU / GPU are using XLA implementation
      self.assertEmpty(opspecs)

  def test_sequence_implementation_matches_string_implementation(self):
    b_dim = 128
    h_dim = 64
    v_dim = 256
    x_input, labels, weights = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )
    result_seq = api.linear_softmax_cross_entropy_loss(
        x_input, labels, weights, implementation=("xla",)
    )
    result_str = api.linear_softmax_cross_entropy_loss(
        x_input, labels, weights, implementation="xla"
    )
    self.assertTrue(jnp.allclose(result_seq, result_str, atol=1e-4, rtol=1e-4))

  def test_empty_sequence_implementation_raises_value_error(self):
    b_dim = 128
    h_dim = 64
    v_dim = 256
    x_input, labels, weights = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )
    with self.assertRaises(ValueError):
      api.linear_softmax_cross_entropy_loss(
          x_input, labels, weights, implementation=()
      )

  def test_unsupported_implementation_raises_value_error(self):
    b_dim = 128
    h_dim = 64
    v_dim = 256
    x_input, labels, weights = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )
    bad_impl: Any = "non_existent"
    with self.assertRaises(ValueError):
      api.linear_softmax_cross_entropy_loss(
          x_input, labels, weights, implementation=bad_impl
      )

  def test_sequence_fallback_on_not_implemented_error(self):
    b_dim = 128
    h_dim = 64
    v_dim = 256
    x_input, labels, weights = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim
    )

    def failing_impl(
        x,
        labels,
        weights,
        *,
        reduction="sum",
        precision=None,
        num_valid_rows=None,
    ):
      del x, labels, weights, reduction, precision, num_valid_rows
      raise NotImplementedError("Not implemented on this hardware.")

    result = api.linear_softmax_cross_entropy_loss(
        x_input, labels, weights, implementation=(failing_impl, "xla")
    )
    expected = api.linear_softmax_cross_entropy_loss(
        x_input, labels, weights, implementation="xla"
    )
    self.assertTrue(jnp.allclose(result, expected, atol=1e-4, rtol=1e-4))

  @parameterized.product(
      precision_and_tol=(
          (jax.lax.Precision.DEFAULT, 3e-2),
          (jax.lax.Precision.HIGH, 1e-3),
          (jax.lax.Precision.HIGHEST, 1e-4),
          (jax.lax.DotAlgorithmPreset.BF16_BF16_F32, 3e-2),
          (jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3, 1e-3),
          (jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6, 1e-4),
      ),
      dtype=(jnp.bfloat16, jnp.float32),
  )
  def test_precision_matches_reference(self, precision_and_tol, dtype):
    precision, f32_tol = precision_and_tol
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 1024, 512, 2048, dtype=dtype
    )
    fn = jax.jit(
        jax.value_and_grad(
            api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
        ),
        static_argnames=["reduction", "precision", "implementation"],
    )
    if jax.default_backend() == "tpu":
      opspecs = hlo_utils.get_opspecs(
          fn.lower(x, labels, w, reduction="mean", precision=precision),
          include_xla_kernels=False,
      )
      mosaic_tpu_impl = type(api.IMPLEMENTATIONS.get("mosaic_tpu"))
      self.assertIsInstance(opspecs[0].op, mosaic_tpu_impl)
    loss, (dx, dw) = fn(x, labels, w, reduction="mean", precision=precision)
    ref_loss, (ref_dx, ref_dw) = fn(
        x,
        labels,
        w,
        reduction="mean",
        precision=precision,
        implementation="xla",
    )
    tol = f32_tol if dtype == jnp.float32 else 2e-2
    loss_tol = f32_tol if dtype == jnp.float32 else 1e-3
    self.assertTrue(jnp.allclose(loss, ref_loss, atol=loss_tol, rtol=loss_tol))
    self.assertTrue(jnp.allclose(dx, ref_dx, atol=tol, rtol=tol))
    self.assertTrue(jnp.allclose(dw, ref_dw, atol=tol, rtol=tol))

  def test_invalid_precision_raises_value_error(self):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 128, 64, 256
    )
    with self.assertRaisesRegex(
        ValueError, "Unsupported enum value.*not_a_precision"
    ):
      api.linear_softmax_cross_entropy_loss(
          x, labels, w, precision="not_a_precision", implementation="xla"
      )

  def test_unsupported_tpu_precision_falls_back_to_xla(self):
    if jax.default_backend() != "tpu":
      self.skipTest("TPU fallback test only runs on TPU.")
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 1024, 512, 2048
    )
    unsupported = (jax.lax.Precision.HIGH, jax.lax.Precision.DEFAULT)
    with self.assertRaisesRegex(
        NotImplementedError, "Mismatched operand precisions"
    ):
      api.linear_softmax_cross_entropy_loss(
          x, labels, w, precision=unsupported, implementation="mosaic_tpu"
      )
    result = api.linear_softmax_cross_entropy_loss(
        x, labels, w, precision=unsupported
    )
    expected = api.linear_softmax_cross_entropy_loss(
        x, labels, w, precision=unsupported, implementation="xla"
    )
    self.assertTrue(jnp.allclose(result, expected, atol=1e-4, rtol=1e-4))

  @parameterized.named_parameters(
      ("zero_sum", 0, "sum"),
      ("negative_mean", -5, "mean"),
      ("partial_none", 300, "none"),
      ("boundary_mean", 1024, "mean"),
      ("straddle_sum", 1500, "sum"),
      ("full_mean", 2048, "mean"),
      ("above_b_sum", 5000, "sum"),
  )
  def test_num_valid_rows_matches_sliced(self, nv, reduction):
    b_dim, h_dim, v_dim = 2048, 512, 2048
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim, dtype=jnp.float32
    )
    clamped_nv = max(0, min(nv, b_dim))
    x_poisoned = x.at[clamped_nv:].set(jnp.nan)
    labels_poisoned = labels.at[clamped_nv:].set(-1)
    nv_arg = jnp.array([nv], dtype=jnp.int32) if nv % 2 == 0 else jnp.int32(nv)

    dout_full = (
        jnp.linspace(0.5, 1.5, b_dim, dtype=jnp.float32)
        if reduction == "none"
        else jnp.array(1.0, dtype=jnp.float32)
    )

    def run_fwd_bwd(x_in, labels_in, w_in, nv_in, dout_in, impl):
      loss, vjp_fn = jax.vjp(
          lambda xi, wi: api.linear_softmax_cross_entropy_loss(
              xi,
              labels_in,
              wi,
              reduction=reduction,
              num_valid_rows=nv_in,
              implementation=impl,
          ),
          x_in,
          w_in,
      )
      dx, dw = vjp_fn(dout_in)
      return loss, dx, dw

    dout_poisoned = (
        dout_full.at[clamped_nv:].set(jnp.nan)
        if reduction == "none"
        else dout_full
    )
    ref_dout = dout_full[:clamped_nv] if reduction == "none" else dout_full

    for impl in (None, "xla"):
      loss, dx, dw = run_fwd_bwd(
          x_poisoned, labels_poisoned, w, nv_arg, dout_poisoned, impl=impl
      )
      self.assertTrue(jnp.all(dx[clamped_nv:] == 0.0))
      if reduction == "none":
        self.assertTrue(jnp.all(loss[clamped_nv:] == 0.0))
      if clamped_nv == 0:
        self.assertTrue(jnp.all(loss == 0.0))
        self.assertTrue(jnp.all(dx == 0.0))
        self.assertTrue(jnp.all(dw == 0.0))
      else:
        ref_loss, ref_dx, ref_dw = run_fwd_bwd(
            x[:clamped_nv], labels[:clamped_nv], w, None, ref_dout, impl="xla"
        )
        if reduction == "none":
          self.assertTrue(
              jnp.allclose(loss[:clamped_nv], ref_loss, atol=1e-3, rtol=1e-3)
          )
        else:
          self.assertTrue(jnp.allclose(loss, ref_loss, atol=1e-3, rtol=1e-3))
        self.assertTrue(
            jnp.allclose(dx[:clamped_nv], ref_dx, atol=3e-2, rtol=3e-2)
        )
        self.assertTrue(jnp.allclose(dw, ref_dw, atol=3e-2, rtol=3e-2))

  def test_num_valid_rows_no_recompilation(self):
    b_dim, h_dim, v_dim = 2048, 512, 2048
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim, dtype=jnp.bfloat16
    )
    trace_count = 0

    @jax.jit
    def fn(x_in, labels_in, w_in, nv_in):
      nonlocal trace_count
      trace_count += 1
      return jax.value_and_grad(
          api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
      )(x_in, labels_in, w_in, reduction="mean", num_valid_rows=nv_in)

    if jax.default_backend() == "tpu":
      opspecs = hlo_utils.get_opspecs(
          fn.lower(x, labels, w, jnp.int32(512)),
          include_xla_kernels=False,
      )
      mosaic_tpu_impl = type(api.IMPLEMENTATIONS.get("mosaic_tpu"))
      self.assertIsInstance(opspecs[0].op, mosaic_tpu_impl)

    for nv in (0, 2048, 500, 1024, 0):
      loss, (dx, dw) = fn(x, labels, w, jnp.int32(nv))
      self.assertTrue(jnp.all(dx[nv:] == 0.0))
      if nv == 0:
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(jnp.all(dx == 0.0))
        self.assertTrue(jnp.all(dw == 0.0))
      else:
        ref_loss, (ref_dx, ref_dw) = jax.value_and_grad(
            api.linear_softmax_cross_entropy_loss, argnums=(0, 2)
        )(x[:nv], labels[:nv], w, reduction="mean", implementation="xla")
        self.assertTrue(jnp.allclose(loss, ref_loss, atol=5e-2, rtol=5e-2))
        self.assertTrue(jnp.allclose(dx[:nv], ref_dx, atol=5e-2, rtol=5e-2))
        self.assertTrue(jnp.allclose(dw, ref_dw, atol=5e-2, rtol=5e-2))
    self.assertEqual(trace_count, 1)

  def test_num_valid_rows_invalid_raises(self):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 128, 64, 256
    )
    with self.assertRaisesRegex(ValueError, "scalar or shape"):
      api.linear_softmax_cross_entropy_loss(
          x,
          labels,
          w,
          num_valid_rows=jnp.array([10, 20], dtype=jnp.int32),
          implementation="xla",
      )
    bad_nvs: tuple[Any, ...] = (
        jnp.array(3.5, dtype=jnp.float32),
        jnp.array(True),
        True,
    )
    for bad_nv in bad_nvs:
      with self.assertRaisesRegex(ValueError, "integer dtype"):
        api.linear_softmax_cross_entropy_loss(
            x, labels, w, num_valid_rows=bad_nv, implementation="xla"
        )

  def test_custom_implementation_without_num_valid_rows_param(self):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(42), 128, 64, 256
    )

    def custom_impl(x_in, labels_in, weights_in, *, reduction, precision):
      del labels_in, weights_in, reduction, precision
      return jnp.sum(x_in)

    out = api.linear_softmax_cross_entropy_loss(
        x, labels, w, implementation=(custom_impl,)
    )
    self.assertTrue(jnp.allclose(out, jnp.sum(x)))


if __name__ == "__main__":
  absltest.main()
