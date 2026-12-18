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
import typing
from typing import Final
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import export
import jax.numpy as jnp
from tokamax._src import gpu_utils
from tokamax._src import hlo_utils
from tokamax._src.ops.normalization import api
from tokamax._src.ops.normalization import base
from tokamax._src.ops.normalization import test_base

_IMPLEMENTATIONS: Final[tuple[str | None, ...]] = typing.get_args(
    api.Implementation.__value__
) + (None,)

import sys
from absl import flags
FLAGS = flags.FLAGS
FLAGS(sys.argv[:1])  # Parse absl flags before absltest.main()


def _get_input_data(shape, dtype=jnp.bfloat16):
  rng0, rng1 = jax.random.split(jax.random.PRNGKey(0))
  x = jax.random.normal(rng0, shape, dtype=dtype)
  scale = jax.random.uniform(rng1, (shape[-1],), dtype=dtype)
  offset = jax.random.uniform(rng1, (shape[-1],), dtype=dtype)
  return x, scale, offset


class LayerNormTest(parameterized.TestCase):

  @parameterized.parameters(*_IMPLEMENTATIONS)
  def test_basic_api(self, implementation):
    if implementation == "triton" and not gpu_utils.has_triton_support():
      self.skipTest("Triton not supported on this platform.")
    # The Mosaic GPU normalization kernel needs no Hopper-only feature.
    if implementation == "mosaic" and not gpu_utils.has_mosaic_gpu_support():
      self.skipTest("Mosaic GPU not supported on this platform.")

    x, scale, offset = _get_input_data(shape=(128, 32), dtype=jnp.bfloat16)

    @jax.jit
    @functools.partial(jax.value_and_grad)
    def norm_fn(x, scale, offset):
      out = api.layer_norm(x, scale, offset, implementation=implementation)
      return jnp.sum(out)

    @jax.jit
    @functools.partial(jax.value_and_grad)
    def norm_fn_ref(x, scale, offset):
      out = api.layer_norm(x, scale, offset, implementation="xla")
      return jnp.sum(out)

    out = norm_fn(x, scale, offset)
    out_golden = norm_fn_ref(x, scale, offset)

    with self.subTest("value"):
      chex.assert_trees_all_close(out, out_golden)

    with self.subTest("symbolic serialization"):
      (a,) = export.symbolic_shape("a")
      x_shape = jax.ShapeDtypeStruct((a, 32), x.dtype)
      param_shape = jax.ShapeDtypeStruct(scale.shape, x.dtype)

      if implementation in ("triton", "mosaic"):
        with self.assertRaisesRegex(Exception, "all implementations failed"):
          export.export(
              norm_fn,
              disabled_checks=hlo_utils.DISABLE_JAX_EXPORT_CHECKS,
          )(x_shape, param_shape, param_shape)
        # Change shape to non-symbolic to test standard export.
        x_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)

      exported = export.export(
          norm_fn,
          disabled_checks=hlo_utils.DISABLE_JAX_EXPORT_CHECKS,
      )(x_shape, param_shape, param_shape)
      serialized: bytearray = exported.serialize()
      rehydrated_norm: export.Exported = export.deserialize(serialized)
      out_rehydrated = jax.jit(rehydrated_norm.call)(x, scale, offset)
      chex.assert_trees_all_close(out_rehydrated, out_golden)

    with self.subTest("correct_implementation_used"):
      opspecs = hlo_utils.get_opspecs(
          norm_fn.lower(x, scale, offset),
          include_xla_kernels=(implementation == "xla"),
      )
      triton_impl = type(api.IMPLEMENTATIONS.get("triton"))
      triton_vjp_impl = type(
          getattr(api.IMPLEMENTATIONS.get("triton"), "vjp", None)
      )
      match implementation:
        case "triton":
          self.assertIsInstance(opspecs[0].op, triton_impl)
          self.assertIsInstance(opspecs[1].op, triton_vjp_impl)
        case "xla":
          self.assertIsInstance(opspecs[0].op, type(api.IMPLEMENTATIONS["xla"]))
        case None:
          if jax.default_backend() == "gpu":
            # Ensure the Triton implementation is used.
            self.assertIsInstance(opspecs[0].op, triton_impl)
            self.assertIsInstance(opspecs[1].op, triton_vjp_impl)

  def test_callable_x_closure(self):
    norm = api.IMPLEMENTATIONS["xla"]
    x, scale, offset = _get_input_data(shape=(4, 16, 32), dtype=jnp.float32)
    bias = jax.random.normal(jax.random.PRNGKey(1), x.shape, dtype=x.dtype)

    def fn(x_in, b_in, s, o):
      return norm(lambda: x_in * 2.0 + b_in, s, o)

    def ref(x_in, b_in, s, o):
      return norm(x_in * 2.0 + b_in, s, o)

    with self.subTest("jit"):
      actual = jax.jit(fn)(x, bias, scale, offset)
      expected = jax.jit(ref)(x, bias, scale, offset)
      chex.assert_trees_all_close(actual, expected)

    with self.subTest("vmap_batched_closure"):
      actual = jax.jit(jax.vmap(fn, in_axes=(0, 0, None, None)))(
          x, bias, scale, offset
      )
      expected = jax.jit(jax.vmap(ref, in_axes=(0, 0, None, None)))(
          x, bias, scale, offset
      )
      chex.assert_trees_all_close(actual, expected)

    with self.subTest("vmap_mixed_closure"):
      actual = jax.vmap(fn, in_axes=(0, None, None, None))(
          x, bias[0], scale, offset
      )
      expected = jax.vmap(ref, in_axes=(0, None, None, None))(
          x, bias[0], scale, offset
      )
      chex.assert_trees_all_close(actual, expected)

    with self.subTest("value_and_grad"):
      loss = lambda x_in, b_in, s, o: jnp.sum(fn(x_in, b_in, s, o))
      ref_loss = lambda x_in, b_in, s, o: jnp.sum(ref(x_in, b_in, s, o))
      actual = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3)))(
          x, bias, scale, offset
      )
      expected = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3)))(
          x, bias, scale, offset
      )
      chex.assert_trees_all_close(actual, expected)

    with self.subTest("zero_capture"):
      actual = jax.jit(
          lambda s, o: norm(lambda: jnp.ones((8, 32), jnp.float32), s, o)
      )(scale, offset)
      expected = norm(jnp.ones((8, 32), jnp.float32), scale, offset)
      chex.assert_trees_all_close(actual, expected)

    if gpu_utils.has_triton_support():
      with self.subTest("triton_rejects_callable"):
        with self.assertRaises(NotImplementedError):
          jax.jit(
              lambda x_in, s, o: api.IMPLEMENTATIONS["triton"](
                  lambda: x_in * 2.0, s, o
              )
          )(x, scale, offset)

    with self.subTest("vjp_rejects_callable"):
      with self.assertRaises(NotImplementedError):
        jax.jit(
            lambda x_in, s, o: base.Normalization(
                vjp=base.NormalizationVjp()
            )(lambda: x_in * 2.0, s, o)
        )(x, scale, offset)


class LayerNormTritonTest(test_base.NormalizationTestBase):
  IMPL = "triton"

  def __init__(self, *args):
    norm_fn = functools.partial(api.layer_norm, implementation=self.IMPL)  # pyrefly: ignore[bad-argument-type]
    super().__init__(*args, norm_fn=norm_fn)

  def setUp(self):
    if not gpu_utils.has_triton_support():
      self.skipTest("Triton not supported on this platform.")
    super().setUp()


class LayerNormXlATest(test_base.NormalizationTestBase):
  IMPL = "xla"

  def __init__(self, *args):
    norm_fn = functools.partial(api.layer_norm, implementation=self.IMPL)  # pyrefly: ignore[bad-argument-type]
    super().__init__(*args, norm_fn=norm_fn)


if __name__ == "__main__":
  absltest.main()
