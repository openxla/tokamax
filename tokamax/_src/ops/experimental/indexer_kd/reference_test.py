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
"""Tests for the indexer KD reference."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.indexer_kd import reference
from tokamax._src.ops.experimental.indexer_kd import test_base


class DenseReferenceTest(parameterized.TestCase):

  @parameterized.product(
      num_heads=(32, 64, 128), num_segments=(1, 3), batch=((), (2,))
  )
  def test_matches_oracle(self, num_heads, num_segments, batch):
    inputs = test_base.make_dense_inputs(
        T=32,
        S=48,
        H=num_heads,
        C=32,
        J=8,
        D=16,
        batch=batch,
        num_segments=num_segments,
    )
    actual = reference.indexer_kd_dense(**inputs, fp32_scores=True)
    expected = test_base.dense_oracle(**inputs)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

  def test_chunk_size_does_not_change_result(self):
    inputs = test_base.make_dense_inputs(T=64, S=64, H=32, C=32, J=8, D=16)
    full = reference.indexer_kd_dense(**inputs, fp32_scores=True, chunk_size=64)
    chunked = reference.indexer_kd_dense(
        **inputs, fp32_scores=True, chunk_size=8
    )
    np.testing.assert_allclose(chunked, full, rtol=1e-6, atol=1e-7)

  def test_invalid_chunk_size_raises(self):
    inputs = test_base.make_dense_inputs(T=24, S=24, H=32, C=32, J=8, D=16)
    with self.assertRaisesRegex(ValueError, "chunk_size"):
      reference.indexer_kd_dense(**inputs, chunk_size=16)
    with self.assertRaisesRegex(ValueError, "chunk_size"):
      reference.indexer_kd_dense(**inputs, chunk_size=0)

  @parameterized.parameters(17, 257)
  def test_odd_query_length_matches_oracle_and_grads(self, num_queries):
    inputs = test_base.make_dense_inputs(
        T=num_queries, S=260, H=8, C=16, J=4, D=16, num_segments=2, seed=3
    )
    actual = reference.indexer_kd_dense(**inputs, fp32_scores=True)
    expected = test_base.dense_oracle(**inputs)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    diff = (inputs["qi"], inputs["w"], inputs["k"])

    def loss(chunk_size, qi, w, k):
      args = dict(inputs, qi=qi, w=w, k=k)
      return jnp.sum(
          reference.indexer_kd_dense(
              **args, fp32_scores=True, chunk_size=chunk_size
          )
      )

    grads_default = jax.grad(
        lambda *d: loss(None, *d), argnums=(0, 1, 2)
    )(*diff)
    grads_full = jax.grad(
        lambda *d: loss(num_queries, *d), argnums=(0, 1, 2)
    )(*diff)
    for g, e in zip(grads_default, grads_full, strict=True):
      np.testing.assert_allclose(g, e, rtol=1e-5, atol=1e-6)

  def test_batched_empty_queries(self):
    inputs = test_base.make_dense_inputs(
        T=0, S=16, H=8, C=16, J=4, D=16, batch=(2,)
    )
    out = reference.indexer_kd_dense(**inputs)
    self.assertEqual(out.shape, (2, 0))
    self.assertEqual(out.dtype, jnp.float32)

  def test_teacher_takes_no_gradient(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    grads = jax.grad(
        lambda q_abs, latents: jnp.sum(
            reference.indexer_kd_dense(
                q_abs, latents, inputs["qi"], inputs["w"], inputs["k"]
            )
        ),
        argnums=(0, 1),
    )(inputs["q_abs"], inputs["latents"])
    for g in grads:
      np.testing.assert_array_equal(g, 0.0)

  def test_query_without_visible_keys_is_zero(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    q_positions = jnp.arange(16, dtype=jnp.int32).at[3].set(-1)
    def loss_fn(qi):
      return reference.indexer_kd_dense(
          inputs["q_abs"],
          inputs["latents"],
          qi,
          inputs["w"],
          inputs["k"],
          q_positions=q_positions,
      )
    self.assertEqual(float(loss_fn(inputs["qi"])[3]), 0.0)
    dqi = jax.grad(lambda qi: jnp.sum(loss_fn(qi)))(inputs["qi"])
    self.assertTrue(bool(jnp.all(jnp.isfinite(dqi))))
    np.testing.assert_array_equal(dqi[3], 0.0)


if __name__ == "__main__":
  absltest.main()
