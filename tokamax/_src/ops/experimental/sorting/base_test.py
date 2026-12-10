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
"""Tests for base Sort operator."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
import jax.numpy as jnp
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.experimental.sorting import base


class BaseSortTest(parameterized.TestCase):

  @parameterized.parameters(
      (128, False),
      (128, True),
      (1024, False),
      (1024, True),
  )
  def test_sort_1d_float32(self, n: int, is_stable: bool):
    rng = np.random.default_rng(42)
    x = rng.standard_normal(n).astype(np.float32)
    op = base.Sort()
    out = op(jnp.asarray(x), is_stable=is_stable)
    np.testing.assert_array_equal(np.asarray(out), np.sort(x))

  @parameterized.parameters(
      (128, False),
      (1024, True),
  )
  def test_sort_1d_int32(self, n: int, is_stable: bool):
    rng = np.random.default_rng(42)
    x = rng.integers(-1000, 1000, size=n, dtype=np.int32)
    op = base.Sort()
    out = op(jnp.asarray(x), is_stable=is_stable)
    np.testing.assert_array_equal(np.asarray(out), np.sort(x))

  def test_sort_2d(self):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((4, 256)).astype(np.float32)
    op = base.Sort()
    out = op(jnp.asarray(x), is_stable=False)
    expected = np.sort(x, axis=-1)
    np.testing.assert_array_equal(np.asarray(out), expected)

  def test_validation_guards_residuals_and_abstract_bind(self):
    op = base.Sort()
    x = jnp.array([3.0, 1.0, 2.0], dtype=jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, "Only num_keys=1"):
      op(x, num_keys=2)
    with self.assertRaisesRegex(ValueError, "Last dimension must be positive"):
      op(jnp.zeros((2, 0), dtype=jnp.float32))
    with self.assertRaises((TypeError, ValueError)):
      op(jnp.asarray(1.0, dtype=jnp.float32))
    with jaxtyping.disable_jaxtyping(True):
      with self.assertRaisesRegex(ValueError, "0D"):
        op(jnp.asarray(1.0, dtype=jnp.float32))

    out, residuals = op(x, is_stable=True, return_residuals=True)
    np.testing.assert_array_equal(
        np.asarray(out), np.array([1.0, 2.0, 3.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(residuals), np.array([1, 2, 0], dtype=np.int32)
    )
    _, int_res = op(
        jnp.array([3, 1, 2], dtype=jnp.int32), return_residuals=True
    )
    self.assertIsNone(int_res)
    ba = op.bind(jax.ShapeDtypeStruct((4, 16), jnp.float32), is_stable=True)
    self.assertEqual(ba.arguments["x"].shape, (4, 16))
    self.assertTrue(ba.arguments["is_stable"])
    serialized = op_lib.BOUND_ARGS_ADAPTER.dump_json(ba)
    roundtripped = op_lib.BOUND_ARGS_ADAPTER.validate_json(serialized)
    self.assertEqual(roundtripped.arguments["x"].shape, (4, 16))
    self.assertTrue(roundtripped.arguments["is_stable"])

  @parameterized.named_parameters(
      ("1d_f32_stable", (16,), jnp.float32, True),
      ("1d_f32_unstable", (16,), jnp.float32, False),
      ("1d_bf16_stable", (16,), jnp.bfloat16, True),
      ("3d_f32_stable", (2, 3, 12), jnp.float32, True),
      ("n1_f32", (1,), jnp.float32, True),
      ("zero_batch_f32", (0, 8), jnp.float32, True),
  )
  def test_vjp_grad_matches_lax_sort(
      self, shape: tuple[int, ...], dtype: jnp.dtype, is_stable: bool
  ):
    op = base.Sort()
    rng = np.random.default_rng(7)
    x_np = rng.choice([-2.0, -0.0, 0.0, 1.0, 1.0, 3.0], size=shape).astype(
        np.float32
    )
    x = jnp.asarray(x_np, dtype=dtype)
    weights = jnp.asarray(
        np.arange(1, x.size + 1, dtype=np.float32).reshape(shape), dtype=dtype
    )

    def _ours(a):
      return op(a, is_stable=is_stable)

    def _ref(a):
      return jax.lax.sort(a, dimension=-1, is_stable=is_stable)

    y_ours, vjp_ours = jax.vjp(_ours, x)
    y_ref, vjp_ref = jax.vjp(_ref, x)
    (dx_ours,) = vjp_ours(weights)
    (dx_ref,) = vjp_ref(weights)
    np.testing.assert_array_equal(np.asarray(y_ours), np.asarray(y_ref))
    if is_stable:
      np.testing.assert_array_equal(np.asarray(dx_ours), np.asarray(dx_ref))
    else:
      # Equal keys (`-0.0 == +0.0`) may permute gradients within each key group.
      canon_x = np.where(np.asarray(x) == 0, 0.0, np.asarray(x))
      dx_o_np = np.asarray(dx_ours)
      dx_r_np = np.asarray(dx_ref)
      for key_val in np.unique(canon_x):
        mask = canon_x == key_val
        np.testing.assert_array_equal(
            np.sort(dx_o_np[mask]), np.sort(dx_r_np[mask])
        )

  def test_vjp_non_inexact_remat_vmap_and_higher_order(self):
    op = base.Sort()
    for x_non_diff in (
        jnp.array([3, 1, 2], dtype=jnp.int32),
        jnp.array([3, 1, 2], dtype=jnp.uint32),
        jnp.array([True, False, True], dtype=jnp.bool_),
    ):
      y, f_vjp = jax.vjp(op, x_non_diff)
      (dx,) = f_vjp(jnp.zeros(x_non_diff.shape, dtype=jax.dtypes.float0))
      self.assertEqual(dx.dtype, jax.dtypes.float0)
      self.assertEqual(dx.shape, x_non_diff.shape)
      np.testing.assert_array_equal(
          np.asarray(y), np.asarray(jax.lax.sort(x_non_diff))
      )

    x = jnp.array([[3.0, 1.0, 1.0, 2.0], [4.0, -1.0, 0.0, 2.0]], jnp.float32)
    w = jnp.arange(1, 9, dtype=jnp.float32).reshape((2, 4))

    def _loss(a):
      return jnp.sum(jax.remat(lambda z: op(z, is_stable=True))(a) * w)

    def _ref_loss(a):
      return jnp.sum(jax.lax.sort(a, dimension=-1, is_stable=True) * w)

    np.testing.assert_array_equal(
        np.asarray(jax.grad(_loss)(x)), np.asarray(jax.grad(_ref_loss)(x))
    )
    g_vmap = jax.vmap(
        lambda row, wt: jax.grad(lambda r: jnp.sum(op(r, is_stable=True) * wt))(
            row
        )
    )(x, w)
    np.testing.assert_array_equal(
        np.asarray(g_vmap), np.asarray(jax.grad(_ref_loss)(x))
    )
    g_of_vmap = jax.grad(
        lambda a: jnp.sum(jax.vmap(lambda r: op(r, is_stable=True))(a) * w)
    )(x)
    np.testing.assert_array_equal(
        np.asarray(g_of_vmap), np.asarray(jax.grad(_ref_loss)(x))
    )
    _, hvp = jax.jvp(jax.grad(_loss), (x,), (jnp.ones_like(x),))
    np.testing.assert_array_equal(np.asarray(hvp), np.zeros_like(np.asarray(x)))

  def test_symbolic_shape_export(self):
    op = base.Sort()
    (n_sym,) = export.symbolic_shape("n", constraints=("n >= 1",))
    exported = export.export(jax.jit(op))(
        jax.ShapeDtypeStruct((n_sym,), jnp.float32)
    )
    x = jnp.array([4.0, -1.0, 2.0, 0.0], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(exported.call(x)),
        np.array([-1.0, 0.0, 2.0, 4.0], dtype=jnp.float32),
    )

    exported_grad = export.export(
        jax.jit(
            lambda a, w: jax.grad(lambda z: jnp.sum(op(z, is_stable=True) * w))(
                a
            )
        )
    )(
        jax.ShapeDtypeStruct((n_sym,), jnp.float32),
        jax.ShapeDtypeStruct((n_sym,), jnp.float32),
    )
    w = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(exported_grad.call(x, w)),
        np.array([40.0, 10.0, 30.0, 20.0], dtype=jnp.float32),
    )


if __name__ == "__main__":
  absltest.main()
