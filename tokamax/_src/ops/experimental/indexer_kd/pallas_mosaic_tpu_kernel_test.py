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
"""Tests for the indexer KD Pallas kernels (interpret mode off TPU)."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.indexer_kd import pallas_mosaic_tpu_dense_kernel as dense_kernel
from tokamax._src.ops.experimental.indexer_kd import reference
from tokamax._src.ops.experimental.indexer_kd import test_base

_GRAD_ARGNAMES = ("qi", "w", "k")


def _interpret() -> bool:
  return jax.default_backend() != "tpu"


def _value_and_grads(fn, inputs, g):
  """Per-query loss and the grads of `sum(g * loss)` w.r.t. qi, w and k."""

  def loss(diff_args):
    return jnp.sum(g * fn(**inputs, **diff_args))

  diff_args = {name: inputs.pop(name) for name in _GRAD_ARGNAMES}
  out = fn(**inputs, **diff_args)
  grads = jax.grad(loss)(diff_args)
  inputs.update(diff_args)
  return out, grads


def _assert_close(actual, expected, grads, expected_grads, *, rtol, atol):
  np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
  for name in _GRAD_ARGNAMES:
    np.testing.assert_allclose(
        np.asarray(grads[name], np.float32),
        np.asarray(expected_grads[name], np.float32),
        rtol=rtol,
        atol=atol,
        err_msg=name,
    )


class DenseKernelTest(parameterized.TestCase):

  @parameterized.product(
      num_heads=(32, 64, 128),
      num_segments=(1, 3),
      dtype_and_fp32=(
          ("float32", True),
          ("bfloat16", False),
          ("bfloat16", True),
      ),
  )
  def test_matches_reference(self, num_heads, num_segments, dtype_and_fp32):
    dtype, fp32_scores = dtype_and_fp32
    inputs = test_base.make_dense_inputs(
        T=128,
        S=256,
        H=num_heads,
        C=64,
        J=8,
        D=32,
        dtype=jnp.dtype(dtype),
        num_segments=num_segments,
    )
    g = jax.random.uniform(jax.random.key(1), (128,), jnp.float32)
    kernel_fn = functools.partial(
        dense_kernel.indexer_kd_dense,
        block_q=8,
        block_k=128,
        fp32_scores=fp32_scores,
        interpret=_interpret(),
    )
    ref_fn = functools.partial(
        reference.indexer_kd_dense, fp32_scores=fp32_scores
    )
    actual, grads = _value_and_grads(kernel_fn, inputs, g)
    expected, expected_grads = _value_and_grads(ref_fn, inputs, g)
    tol = 2e-4 if dtype == "float32" else 2e-2
    _assert_close(actual, expected, grads, expected_grads, rtol=tol, atol=tol)

  @parameterized.parameters((8, 128), (16, 256))
  def test_permuted_query_positions(self, block_q, block_k):
    # Non-monotonic positions: the dk index maps must still visit every query
    # tile that sees a key tile.
    T, S = 64, 512
    inputs = test_base.make_dense_inputs(T=T, S=S, H=32, C=64, J=16, D=32)
    perm = jax.random.permutation(jax.random.key(2), S)[:T]
    inputs["q_positions"] = perm.astype(jnp.int32)
    g = jnp.ones((T,), jnp.float32)
    kernel_fn = functools.partial(
        dense_kernel.indexer_kd_dense,
        block_q=block_q,
        block_k=block_k,
        fp32_scores=True,
        interpret=_interpret(),
    )
    ref_fn = functools.partial(reference.indexer_kd_dense, fp32_scores=True)
    actual, grads = _value_and_grads(kernel_fn, inputs, g)
    expected, expected_grads = _value_and_grads(ref_fn, inputs, g)
    _assert_close(actual, expected, grads, expected_grads, rtol=2e-4, atol=2e-4)

  def test_batch_dims(self):
    inputs = test_base.make_dense_inputs(
        T=64, S=128, H=32, C=64, J=8, D=32, batch=(2,), num_segments=2
    )
    g = jnp.ones((2, 64), jnp.float32)
    kernel_fn = functools.partial(
        dense_kernel.indexer_kd_dense,
        block_q=8,
        block_k=128,
        fp32_scores=True,
        interpret=_interpret(),
    )
    ref_fn = functools.partial(reference.indexer_kd_dense, fp32_scores=True)
    actual, grads = _value_and_grads(kernel_fn, inputs, g)
    expected, expected_grads = _value_and_grads(ref_fn, inputs, g)
    _assert_close(actual, expected, grads, expected_grads, rtol=2e-4, atol=2e-4)

  def test_fp32_scores_matches_float64_oracle(self):
    inputs = test_base.make_dense_inputs(T=64, S=128, H=32, C=64, J=8, D=32)
    actual = dense_kernel.indexer_kd_dense(
        **inputs,
        block_q=8,
        block_k=128,
        fp32_scores=True,
        interpret=_interpret(),
    )
    expected = test_base.dense_oracle(**inputs)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

  @parameterized.parameters(32, 64)
  def test_mla_shape(self, num_heads):
    # MLA widths: C = 512 + 64 is not a multiple of 128.
    T, S = 64, 256
    inputs = test_base.make_dense_inputs(
        T=T, S=S, H=num_heads, C=576, J=32, D=128, dtype=jnp.bfloat16
    )
    g = jax.random.uniform(jax.random.key(6), (T,), jnp.float32)
    kernel_fn = functools.partial(
        dense_kernel.indexer_kd_dense,
        block_q=8,
        block_k=128,
        fp32_scores=True,
        interpret=_interpret(),
    )
    ref_fn = functools.partial(reference.indexer_kd_dense, fp32_scores=True)
    actual, grads = _value_and_grads(kernel_fn, inputs, g)
    expected, expected_grads = _value_and_grads(ref_fn, inputs, g)
    _assert_close(actual, expected, grads, expected_grads, rtol=2e-2, atol=2e-2)

  def test_boundary_q_positions_and_zero_teacher_grads(self):
    # Cover negative positions (including a fully masked first query tile),
    # positions >= S, and T > S with default positions, plus zero teacher grads.
    num_queries, num_keys = 32, 128
    inputs = test_base.make_dense_inputs(
        T=num_queries, S=num_keys, H=32, C=64, J=8, D=32
    )
    q_positions = (
        jnp.arange(num_queries, dtype=jnp.int32)
        .at[:10]
        .set(-1)
        .at[-8:]
        .set(num_keys + 16)
    )
    inputs["q_positions"] = q_positions
    g = jax.random.uniform(jax.random.key(7), (num_queries,), jnp.float32)
    kernel_fn = functools.partial(
        dense_kernel.indexer_kd_dense,
        block_q=8,
        block_k=128,
        fp32_scores=True,
        interpret=_interpret(),
    )
    ref_fn = functools.partial(reference.indexer_kd_dense, fp32_scores=True)
    actual, grads = _value_and_grads(kernel_fn, inputs, g)
    expected, expected_grads = _value_and_grads(ref_fn, inputs, g)
    _assert_close(actual, expected, grads, expected_grads, rtol=2e-4, atol=2e-4)
    np.testing.assert_array_equal(np.asarray(actual[:10]), 0.0)
    np.testing.assert_array_equal(np.asarray(grads["qi"][:10]), 0.0)
    np.testing.assert_array_equal(np.asarray(grads["w"][:10]), 0.0)

    def teacher_loss(q_abs, latents):
      return jnp.sum(
          g
          * kernel_fn(
              q_abs,
              latents,
              inputs["qi"],
              inputs["w"],
              inputs["k"],
              q_positions=q_positions,
          )
      )

    for tg in jax.grad(teacher_loss, argnums=(0, 1))(
        inputs["q_abs"], inputs["latents"]
    ):
      np.testing.assert_array_equal(np.asarray(tg), 0.0)

    # T > S with default positions (`arange(T) + S - T` has negative leading
    # entries).
    t_gt_s = test_base.make_dense_inputs(T=144, S=128, H=32, C=64, J=8, D=32)
    g2 = jax.random.uniform(jax.random.key(8), (144,), jnp.float32)
    actual2, grads2 = _value_and_grads(kernel_fn, t_gt_s, g2)
    expected2, expected_grads2 = _value_and_grads(ref_fn, t_gt_s, g2)
    _assert_close(
        actual2, expected2, grads2, expected_grads2, rtol=2e-4, atol=2e-4
    )

  @parameterized.parameters(
      dict(T=60, S=256, H=32, J=8, block_q=8, block_k=128),
      dict(T=64, S=200, H=32, J=8, block_q=8, block_k=128),
      dict(T=64, S=256, H=12, J=8, block_q=8, block_k=128),
      dict(T=64, S=256, H=32, J=4, block_q=8, block_k=128),
      dict(T=64, S=256, H=32, J=8, block_q=4, block_k=128),
      dict(T=64, S=256, H=32, J=8, block_q=0, block_k=128),
      dict(T=64, S=256, H=32, J=8, block_q=8, block_k=-128),
      dict(T=0, S=256, H=32, J=8, block_q=8, block_k=128),
  )
  def test_check_tiling_raises(self, **kwargs):
    with self.assertRaises(ValueError):
      dense_kernel.check_tiling(**kwargs)


if __name__ == "__main__":
  absltest.main()
