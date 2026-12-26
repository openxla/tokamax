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
"""Contract, frozen-VJP, and FP64 numerical tests for BF16x6 frozen linear."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np

from tokamax._src import gpu_utils
from tokamax._src.ops.experimental.bf16x6_attention import base as attn_base
from tokamax._src.ops.experimental.bf16x6_linear import base as lin_base
from tokamax.experimental import bf16x6_attention as fa
from tokamax.experimental import bf16x6_linear as lin


def _rel_l2(actual: jax.Array, expected: jax.Array) -> float:
  diff = np.asarray(actual, dtype=np.float64) - np.asarray(
    expected, dtype=np.float64
  )
  ref = np.asarray(expected, dtype=np.float64)
  return float(np.linalg.norm(diff) / np.linalg.norm(ref))


class LinearTest(unittest.TestCase):
  def test_invalid_config(self):
    for factory in (
      partial(lin.Config, backend="tf32"),
      partial(lin.Config, backend="jax_x6", rounds=5),
      partial(lin.Config, rounds=3),
      partial(lin.Config, groups=3),
      partial(lin.Config, tile_m=32),
      partial(lin.Config, tile_n=32),
      partial(lin.Config, tile_k=16),
      partial(lin.Config, num_stages=5),
      partial(lin.Config, memory_registers=32),
      partial(lin.Config, tile_m=128, tile_n=128, tile_k=64, num_stages=3),
    ):
      with self.assertRaises(ValueError):
        factory()

  def test_contract(self):
    x = jnp.zeros((128, 64), jnp.float32)
    w = jnp.zeros((128, 64), jnp.float32)
    b = jnp.zeros((128,), jnp.float32)
    jax_cfg = lin.Config(backend="jax_x6")
    for call in (
      partial(lin.forward, x.astype(jnp.bfloat16), w, config=jax_cfg),
      partial(lin.forward, x, w.astype(jnp.bfloat16), config=jax_cfg),
      partial(lin.forward, x, w, b[:64], config=jax_cfg),
      partial(lin.forward, x[:, :32], w, config=jax_cfg),
      partial(lin.forward, x[None, None, :, :], w, config=jax_cfg),
      partial(lin.dx, x, w, config=jax_cfg),
      partial(lin.pack_weight, w.astype(jnp.bfloat16)),
      partial(lin.forward, x, lin.pack_weight(w), config=jax_cfg),
    ):
      with self.assertRaises((ValueError, jaxtyping.TypeCheckError)):
        call()

  def test_non_hopper_pallas_raises_not_implemented(self):
    if gpu_utils.is_sm90():
      self.skipTest("Only applies on non-Hopper devices.")
    x = jnp.zeros((128, 128), jnp.float32)
    w = jnp.zeros((128, 128), jnp.float32)
    with self.assertRaises(NotImplementedError):
      lin.forward(x, w)

  def test_frozen_weight_and_bias_reject_gradients(self):
    x = jnp.ones((128, 64), jnp.float32)
    w = jnp.ones((128, 64), jnp.float32)
    b = jnp.ones((128,), jnp.float32)
    cfg = lin.Config(backend="jax_x6")

    with self.assertRaisesRegex(ValueError, "frozen weight"):
      jax.grad(lambda w_: lin.linear(x, w_, b, config=cfg).sum())(w)
    with self.assertRaisesRegex(ValueError, "frozen bias"):
      jax.grad(lambda b_: lin.linear(x, w, b_, config=cfg).sum())(b)

  def test_pack_weight_preserves_fp32_value(self):
    rng = np.random.default_rng(11)
    w = jnp.asarray(rng.standard_normal((128, 64), dtype=np.float32))
    pw = lin.pack_weight(w)
    self.assertEqual(pw.shape, (128, 64))
    reconstructed = (
      pw.hi.astype(jnp.float32)
      + pw.mid.astype(jnp.float32)
      + pw.lo.astype(jnp.float32)
    )
    np.testing.assert_allclose(reconstructed, w, atol=1e-6, rtol=1e-6)

  def _compare(
    self, x_shape, n, *, use_bias, config, dx_config=None, prepack=False
  ):
    if config.backend == "pallas" and not gpu_utils.is_sm90():
      self.skipTest("Requires Hopper (SM90) GPU.")
    k = x_shape[-1]
    rng = np.random.default_rng(17)
    x = jnp.asarray(rng.standard_normal(x_shape, dtype=np.float32))
    w = jnp.asarray(rng.standard_normal((n, k), dtype=np.float32))
    b = (
      jnp.asarray(rng.standard_normal((n,), dtype=np.float32))
      if use_bias
      else None
    )
    dy = jnp.asarray(rng.standard_normal((*x_shape[:-1], n), dtype=np.float32))
    # Exercise non-contiguous upstream gradient view.
    dy_strided = jnp.swapaxes(jnp.swapaxes(dy, -1, -2), -1, -2)

    with jax.enable_x64():
      x64, w64, dy64 = (t.astype(jnp.float64) for t in (x, w, dy_strided))
      b64 = None if b is None else b.astype(jnp.float64)
      ref_y = lin_base.forward_jax(
        x64.reshape(-1, k), w64, b64, precision=jax.lax.Precision.HIGHEST
      ).reshape(*x_shape[:-1], n)
      ref_dx = lin_base.dx_jax(
        dy64.reshape(-1, n), w64, precision=jax.lax.Precision.HIGHEST
      ).reshape(x_shape)

    weight_arg = lin.pack_weight(w) if prepack else w
    bwd_cfg = config if dx_config is None else dx_config
    y, pullback = jax.vjp(
      lambda x_: lin.linear(
        x_, weight_arg, b, config=config, dx_config=dx_config
      ),
      x,
    )
    (actual_dx,) = pullback(dy_strided)
    y_explicit = lin.forward(x, weight_arg, b, config=config)
    dx_explicit = lin.dx(dy_strided, weight_arg, config=bwd_cfg)

    for actual, expected in (
      (y, ref_y),
      (y_explicit, ref_y),
      (actual_dx, ref_dx),
      (dx_explicit, ref_dx),
    ):
      self.assertEqual(actual.dtype, jnp.float32)
      self.assertLessEqual(_rel_l2(actual, expected), 1e-5)
      np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(y, y_explicit)
    np.testing.assert_array_equal(actual_dx, dx_explicit)

  def test_jax_x6_backend(self):
    cfg = lin.Config(backend="jax_x6")
    for shape, n, use_bias in (
      ((128, 64), 128, False),
      ((2, 128, 128), 256, True),
    ):
      with self.subTest(shape=shape, n=n, bias=use_bias):
        self._compare(shape, n, use_bias=use_bias, config=cfg)

  def test_pallas_configs(self):
    configs = (
      lin.Config(tile_m=64, tile_n=128, tile_k=64, num_stages=2),
      lin.Config(tile_m=64, tile_n=128, tile_k=32, num_stages=3),
      lin.Config(tile_m=64, tile_n=64, tile_k=32, num_stages=3),
      lin.Config(
        tile_m=64, tile_n=128, tile_k=64, num_stages=2, resident_ctas=16
      ),
    )
    for cfg in configs:
      for prepack in (False, True):
        with self.subTest(cfg=cfg, prepack=prepack):
          self._compare(
            (2, 128, 128), 256, use_bias=True, config=cfg, prepack=prepack
          )

  def test_frozen_mha_composition_jax_x6(self):
    rng = np.random.default_rng(42)
    b, s, h, d = 1, 32, 2, 64
    dim = h * d
    w_scale = np.float32(dim**-0.5)
    x = jnp.asarray(rng.standard_normal((b, s, dim), dtype=np.float32))
    w_qkv = jnp.asarray(
      rng.standard_normal((3 * dim, dim), dtype=np.float32) * w_scale
    )
    b_qkv = jnp.asarray(
      rng.standard_normal((3 * dim,), dtype=np.float32) * w_scale
    )
    w_out = jnp.asarray(
      rng.standard_normal((dim, dim), dtype=np.float32) * w_scale
    )
    b_out = jnp.asarray(rng.standard_normal((dim,), dtype=np.float32) * w_scale)
    dy = jnp.asarray(rng.standard_normal((b, s, dim), dtype=np.float32))
    scale = d**-0.5
    lin_cfg = lin.Config(backend="jax_x6")

    def mha_x6(x_):
      qkv = lin.linear(x_, w_qkv, b_qkv, config=lin_cfg)
      q, k, v = jnp.split(qkv, 3, axis=-1)
      q, k, v = (t.reshape(b, s, h, d).transpose(0, 2, 1, 3) for t in (q, k, v))
      attn, _ = attn_base.attention_reference(
        q,
        k,
        v,
        scale=scale,
        precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      )
      merged = attn.transpose(0, 2, 1, 3).reshape(b, s, dim)
      return lin.linear(merged, w_out, b_out, config=lin_cfg)

    with jax.enable_x64():

      def mha_fp64(x_):
        qkv = x_ @ w_qkv.astype(jnp.float64).T + b_qkv.astype(jnp.float64)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q, k, v = (
          t.reshape(b, s, h, d).transpose(0, 2, 1, 3) for t in (q, k, v)
        )
        attn, _ = attn_base.attention_reference(q, k, v, scale=scale)
        merged = attn.transpose(0, 2, 1, 3).reshape(b, s, dim)
        return merged @ w_out.astype(jnp.float64).T + b_out.astype(jnp.float64)

      ref_y, ref_pull = jax.vjp(mha_fp64, x.astype(jnp.float64))
      (ref_dx,) = ref_pull(dy.astype(jnp.float64))

    out, pull = jax.vjp(mha_x6, x)
    (actual_dx,) = pull(dy)
    self.assertLessEqual(_rel_l2(out, ref_y), 1e-5)
    self.assertLessEqual(_rel_l2(actual_dx, ref_dx), 1e-5)
    np.testing.assert_allclose(out, ref_y, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(actual_dx, ref_dx, atol=1e-4, rtol=1e-4)

  def test_frozen_mha_composition_pallas(self):
    if not gpu_utils.is_sm90():
      self.skipTest("Requires Hopper (SM90) GPU.")
    rng = np.random.default_rng(42)
    b, s, h, d = 1, 128, 2, 64
    dim = h * d
    w_scale = np.float32(dim**-0.5)
    x = jnp.asarray(rng.standard_normal((b, s, dim), dtype=np.float32))
    w_qkv = jnp.asarray(
      rng.standard_normal((3 * dim, dim), dtype=np.float32) * w_scale
    )
    b_qkv = jnp.asarray(
      rng.standard_normal((3 * dim,), dtype=np.float32) * w_scale
    )
    w_out = jnp.asarray(
      rng.standard_normal((dim, dim), dtype=np.float32) * w_scale
    )
    b_out = jnp.asarray(rng.standard_normal((dim,), dtype=np.float32) * w_scale)
    dy = jnp.asarray(rng.standard_normal((b, s, dim), dtype=np.float32))
    scale = d**-0.5

    def mha_pallas(x_):
      qkv = lin.linear(x_, w_qkv, b_qkv)
      q, k, v = jnp.split(qkv, 3, axis=-1)
      q, k, v = (t.reshape(b, s, h, d).transpose(0, 2, 1, 3) for t in (q, k, v))
      attn = fa.attention(q, k, v, scale=scale)
      merged = attn.transpose(0, 2, 1, 3).reshape(b, s, dim)
      return lin.linear(merged, w_out, b_out)

    with jax.enable_x64():

      def mha_fp64(x_):
        qkv = x_ @ w_qkv.astype(jnp.float64).T + b_qkv.astype(jnp.float64)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q, k, v = (
          t.reshape(b, s, h, d).transpose(0, 2, 1, 3) for t in (q, k, v)
        )
        attn, _ = attn_base.attention_reference(q, k, v, scale=scale)
        merged = attn.transpose(0, 2, 1, 3).reshape(b, s, dim)
        return merged @ w_out.astype(jnp.float64).T + b_out.astype(jnp.float64)

      ref_y, ref_pull = jax.vjp(mha_fp64, x.astype(jnp.float64))
      (ref_dx,) = ref_pull(dy.astype(jnp.float64))

    out, pull = jax.vjp(mha_pallas, x)
    (actual_dx,) = pull(dy)
    self.assertLessEqual(_rel_l2(out, ref_y), 1e-5)
    self.assertLessEqual(_rel_l2(actual_dx, ref_dx), 1e-5)
    np.testing.assert_allclose(out, ref_y, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(actual_dx, ref_dx, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
  unittest.main()
