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
"""Contract, reference, and numerical tests for Hopper BF16x6 attention."""

import unittest
from functools import partial

import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np

from tokamax._src import gpu_utils
from tokamax._src.ops.experimental import bf16x6_common
from tokamax._src.ops.experimental.bf16x6_attention import base
from tokamax.experimental import bf16x6_attention as fa

_DEFAULT_CONFIG = fa.Config()


class AttentionTest(unittest.TestCase):
  def test_invalid_config(self):
    for factory in (
      partial(fa.Pipeline, memory_registers=32),
      partial(fa.Pipeline, stages=0),
      partial(fa.Config, rounds=3),
      partial(fa.Config, independent=True),
      partial(fa.Config, fused=fa.Pipeline(groups=2)),
    ):
      with self.assertRaises(ValueError):
        factory()

  def test_contract(self):
    x = jnp.zeros((1, 1, 65, 64), jnp.float32)
    for call in (
      partial(fa.forward, x, x, x, save_stats=True),
      partial(fa.forward, x, x, x, float("nan")),
      partial(fa.forward, x, x, x.astype(jnp.bfloat16)),
      partial(fa.forward, x, x, x[:, :, :2]),
      partial(fa.attention, x, x, x, deterministic=True),
      partial(fa.attention, x, x, x, head_batch=2),
      partial(fa.backward, x, x, x, x, x, x),
    ):
      with self.assertRaises((ValueError, jaxtyping.TypeCheckError)):
        call()

  def test_non_hopper_raises_not_implemented(self):
    if gpu_utils.is_sm90():
      self.skipTest("Only applies on non-Hopper devices.")
    x = jnp.zeros((1, 1, 128, 64), jnp.float32)
    with self.assertRaises(NotImplementedError):
      fa.forward(x, x, x)

  def test_three_limb_split_reconstructs_fp32(self):
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((16, 64), dtype=np.float32))
    hi, mid, lo = jax.jit(
      partial(bf16x6_common.split_bf16_limbs, explicit=True)
    )(x)
    for limb in (hi, mid, lo):
      self.assertEqual(limb.dtype, jnp.bfloat16)
    reconstructed = (
      hi.astype(jnp.float32) + mid.astype(jnp.float32) + lo.astype(jnp.float32)
    )
    np.testing.assert_allclose(reconstructed, x, atol=1e-6, rtol=1e-6)

  def test_reference_matches_fp64(self):
    rng = np.random.default_rng(9)
    q, k, v, grad = (
      jnp.asarray(rng.standard_normal((1, 2, n, 64), dtype=np.float32))
      for n in (33, 47, 47, 33)
    )
    scale = 0.125
    with jax.enable_x64():
      args64 = tuple(t.astype(jnp.float64) for t in (q, k, v))
      ref_out, ref_lse = base.attention_reference(*args64, scale=scale)
      _, pull64 = jax.vjp(
        lambda *a: base.attention_reference(*a, scale=scale)[0], *args64
      )
      ref_grads = pull64(grad.astype(jnp.float64))

    for prec in (
      jax.lax.Precision.HIGHEST,
      jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
    ):
      with self.subTest(precision=prec):
        out, lse = base.attention_reference(
          q, k, v, scale=scale, precision=prec
        )

        def _ref_out(q_, k_, v_, p=prec):
          return base.attention_reference(q_, k_, v_, scale=scale, precision=p)[
            0
          ]

        _, pull = jax.vjp(_ref_out, q, k, v)
        grads = pull(grad)
        np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(lse, ref_lse, atol=1e-5, rtol=1e-5)
        for actual, expected in zip(grads, ref_grads, strict=True):
          np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

  def _compare(self, q_len, k_len, mode=None, config=_DEFAULT_CONFIG):
    if not gpu_utils.is_sm90():
      self.skipTest("Requires Hopper (SM90) GPU.")
    rng = np.random.default_rng(4)
    q, k, v, grad = (
      jnp.asarray(rng.standard_normal((1, 3, n, 64), dtype=np.float32))
      for n in (q_len, k_len, k_len, q_len)
    )
    scale = 0.0625
    options = {
      "deterministic": mode,
      "head_batch": 2 if mode else None,
      "config": config,
    }
    with jax.enable_x64():
      args64 = tuple(t.astype(jnp.float64) for t in (q, k, v))
      ref, lse = base.attention_reference(*args64, scale=scale)
      _, pull64 = jax.vjp(
        lambda *a: base.attention_reference(*a, scale=scale)[0], *args64
      )
      expected = pull64(grad.astype(jnp.float64))

    op = partial(fa.attention, scale=scale, **options)
    out, pull = jax.vjp(op, q, k, v)
    actual = pull(grad)
    paired = q_len == k_len
    y, state = fa.forward(q, k, v, scale, save_stats=paired, config=config)
    row = state[0] - jnp.log(state[1]) if paired else state
    np.testing.assert_allclose(row, lse, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(y, out)
    again = fa.backward(grad, q, k, v, y, state.copy(), scale, **options)
    for a, b in zip(
      (out, *actual, *again), (ref, *expected, *expected), strict=True
    ):
      self.assertEqual(a.dtype, jnp.float32)
      np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    if mode is not False:
      for a, b in zip(actual, again, strict=True):
        np.testing.assert_array_equal(a, b)

  def test_reductions(self):
    for mode in (None, True, False):
      with self.subTest(mode=mode):
        self._compare(256, 256, mode)

  def test_rectangular(self):
    for q, k in ((65, 167), (167, 65), (1, 2)):
      with self.subTest(q=q, k=k):
        self._compare(q, k)

  def test_pipeline_options(self):
    self._compare(
      128,
      128,
      config=fa.Config(
        rounds=5,
        ftz=True,
        conditional=True,
        overlap=False,
        independent=True,
      ),
    )
    self._compare(
      128,
      128,
      config=fa.Config(rounds=4, forward=fa.Pipeline(resident_ctas=2)),
    )


if __name__ == "__main__":
  unittest.main()
