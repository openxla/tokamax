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

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from tokamax._src.ops.gated_linear_unit import base
from tokamax._src.ops.gated_linear_unit import test_base

jax.config.update("jax_enable_x64", True)


class GatedLinearUnitTest(test_base.GatedLinearUnitTestBase):

  def __init__(self, *args):
    super().__init__(*args, glu_fn=base.GatedLinearUnit())

  @parameterized.product(
      dtype=[jnp.bfloat16, jnp.float32, jnp.float64],
      precision=[
          # TODO: Enable this after figuring out why it gives large
          # differences on A100/H100 on FP32.
          # jax.lax.Precision.DEFAULT,
          jax.lax.Precision.HIGH,
          jax.lax.Precision.HIGHEST,
      ],
      batch_dim=[(), (2, 3, 1)],
  )
  def test_explicit_vjp(self, dtype, batch_dim, precision):
    activation = jax.nn.swish
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(0), 3)
    x = jax.random.normal(key=rng0, shape=batch_dim + (2, 3), dtype=dtype)
    w = jax.random.normal(key=rng1, shape=(3, 2, 5), dtype=dtype)
    do = jax.random.normal(key=rng2, shape=batch_dim + (2, 5), dtype=dtype)

    f = functools.partial(
        base.GatedLinearUnit(vjp=base.GatedLinearUnitVjp()),
        activation=activation,
        precision=precision,
    )
    f_ref = functools.partial(
        base.GatedLinearUnit(), activation=activation, precision=precision
    )

    @jax.jit
    def f_vjp(x, w, do):
      out, vjp = jax.vjp(f, x, w)
      return out, vjp(do)

    @jax.jit
    def f_vjp_ref(x, w, do):
      out, vjp = jax.vjp(f_ref, x, w)
      return out, vjp(do)

    out, (dx, dw) = f_vjp(x, w, do)
    out_ref, (dx_ref, dw_ref) = f_vjp_ref(x, w, do)

    chex.assert_trees_all_close(out, out_ref)

    atol = 1e-09 if dtype == jnp.float64 else 2e-06
    chex.assert_trees_all_close(dw, dw_ref, atol=atol)
    chex.assert_trees_all_close(dx, dx_ref, atol=atol)

  @parameterized.product(
      unfused=[False, True],
      activation=[None, jax.nn.swish],
  )
  def test_vjp_reuses_residuals(self, unfused, activation):
    x = jnp.ones((4, 8), jnp.bfloat16)
    if unfused:
      w = (jnp.ones((8, 16), jnp.bfloat16), jnp.ones((8, 16), jnp.bfloat16))
    else:
      w = jnp.ones((8, 2, 16), jnp.bfloat16)
    out = jnp.ones((4, 16), jnp.bfloat16)
    dout = jnp.ones((4, 16), jnp.bfloat16)
    vjp_op = base.GatedLinearUnitVjp()
    vjp_jit = jax.jit(
        functools.partial(
            vjp_op,
            activation=activation,
            precision=(jax.lax.Precision.DEFAULT, jax.lax.Precision.DEFAULT),
        )
    )

    zero_res = jnp.zeros((4, 2, 16), jnp.bfloat16)
    dx_zero, dw_zero = vjp_jit(zero_res, out, dout, x, w)
    # With zero residuals, both gate and projection are 0 so gradients must be
    # identically zero (recomputing x @ w would give non-zero gradients).
    chex.assert_trees_all_equal(dx_zero, jnp.zeros_like(x))
    chex.assert_trees_all_equal(dw_zero, jax.tree.map(jnp.zeros_like, w))

    # Perturbed non-zero residuals must drive the exact gradients rather than
    # the forward matmul `x @ w = 8`.
    res = jnp.broadcast_to(
        jnp.array([2.0, 3.0], jnp.bfloat16)[None, :, None], (4, 2, 16)
    )
    dx, dw = vjp_jit(res, out, dout, x, w)

    def epilogue(y):
      g = y[..., 0, :].astype(jnp.float32)
      p = y[..., 1, :].astype(jnp.float32)
      if activation is not None:
        g = activation(g)
      return (g * p).astype(jnp.bfloat16)

    dy = jax.vjp(epilogue, res)[1](dout)[0]
    expected_dx = jnp.einsum(
        "...jn,kjn->...k", dy, jnp.ones((8, 2, 16), jnp.bfloat16)
    )
    expected_dw_fused = jnp.einsum("...k,...jn->kjn", x, dy)
    expected_dw = (
        (expected_dw_fused[:, 0, :], expected_dw_fused[:, 1, :])
        if unfused
        else expected_dw_fused
    )
    chex.assert_trees_all_close(dx, expected_dx, atol=1e-2)
    chex.assert_trees_all_close(dw, expected_dw, atol=1e-2)

  def test_tpu_abstract_mesh_uses_unstack_and_matches_gpu(self):
    x = jnp.ones((4, 8), jnp.bfloat16)
    w = jnp.ones((8, 2, 16), jnp.bfloat16)
    glu = base.GatedLinearUnit()

    def loss_fn(x_in, w_in):
      return jnp.sum(glu(x_in, w_in, activation=jax.nn.swish))

    tpu_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice("TPU v6 lite", 1, "tpu"),
    )
    gpu_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice("NVIDIA H100", 132, "gpu"),
    )

    with jax.sharding.use_abstract_mesh(tpu_mesh):
      tpu_jaxpr = str(jax.make_jaxpr(jax.value_and_grad(loss_fn, (0, 1)))(x, w))
    with jax.sharding.use_abstract_mesh(gpu_mesh):
      gpu_jaxpr = str(jax.make_jaxpr(jax.value_and_grad(loss_fn, (0, 1)))(x, w))

    self.assertIn("unstack[axis=1]", tpu_jaxpr)
    self.assertIn("stack[axis=1]", tpu_jaxpr)
    self.assertNotIn("split[", tpu_jaxpr)
    self.assertIn("split[axis=1", gpu_jaxpr)
    self.assertIn("concatenate[dimension=1]", gpu_jaxpr)

    # Verify per-array NamedSharding without `use_abstract_mesh` also selects
    # the TPU unpack path (column-parallel TP sharding on N under Explicit).
    sharded_x = jax.ShapeDtypeStruct(
        (4, 8),
        jnp.bfloat16,
        sharding=jax.sharding.NamedSharding(
            tpu_mesh, jax.sharding.PartitionSpec(None, None)
        ),
    )
    sharded_w = jax.ShapeDtypeStruct(
        (8, 2, 16),
        jnp.bfloat16,
        sharding=jax.sharding.NamedSharding(
            tpu_mesh, jax.sharding.PartitionSpec(None, None, "x")
        ),
    )
    sharded_jaxpr = str(
        jax.make_jaxpr(jax.value_and_grad(loss_fn, (0, 1)))(
            sharded_x, sharded_w
        )
    )
    self.assertIn("unstack[axis=1]", sharded_jaxpr)
    self.assertIn("stack[axis=1]", sharded_jaxpr)

    # Verify numerical equivalence between TPU and GPU unpack paths for both
    # default autodiff and explicit `GatedLinearUnitVjp` (fused and unfused).
    rng0, rng1, rng2 = jax.random.split(jax.random.PRNGKey(0), 3)
    x_num = jax.random.normal(rng0, (4, 8), jnp.bfloat16)
    w_fused = jax.random.normal(rng1, (8, 2, 16), jnp.bfloat16)
    w_unfused = (w_fused[:, 0, :], w_fused[:, 1, :])
    dout = jax.random.normal(rng2, (4, 16), jnp.bfloat16)

    for op_fn in (glu, base.GatedLinearUnit(vjp=base.GatedLinearUnitVjp())):
      for w_num in (w_fused, w_unfused):

        def fwd_and_vjp(x_in, w_in, op_fn=op_fn):
          out, vjp_fn = jax.vjp(
              functools.partial(op_fn, activation=jax.nn.swish), x_in, w_in
          )
          return out, vjp_fn(dout)

        with mock.patch.object(base, "_is_tpu_target", return_value=True):
          tpu_res = jax.jit(fwd_and_vjp)(x_num, w_num)
        with mock.patch.object(base, "_is_tpu_target", return_value=False):
          gpu_res = jax.jit(fwd_and_vjp)(x_num, w_num)
        chex.assert_trees_all_equal(tpu_res, gpu_res)


if __name__ == "__main__":
  absltest.main()
