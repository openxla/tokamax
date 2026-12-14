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
"""Tests for TopK API."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src import hlo_utils
from tokamax._src.ops.topk import api
from tokamax._src.ops.topk import test_base


class ApiTest(parameterized.TestCase):

  def test_topk_api_xla(self):
    scores = jnp.array([[3.0, 1.0, 4.0, 2.0], [5.0, 9.0, 2.0, 6.0]])
    k = 2

    @jax.jit
    def f(scores):
      return api.top_k(scores, k, implementation="xla")

    res_idx = f(scores)
    np.testing.assert_array_equal(res_idx, np.array([[2, 0], [1, 3]]))

    with self.subTest("correct_implementation_used"):
      opspecs = hlo_utils.get_opspecs(
          f.lower(scores), include_xla_kernels=False
      )
      self.assertEmpty(opspecs)

  def test_topk_api_ordered_xla(self):
    scores = jnp.array([[3.0, 1.0, 3.0, 3.0], [5.0, 9.0, 9.0, -jnp.inf]])

    @jax.jit
    def f(scores):
      return api.top_k(
          scores.reshape(2, 2, 2),
          3,
          ordered=True,
          shape=(2, 4),
          implementation="xla",
      )

    np.testing.assert_array_equal(f(scores), np.array([[0, 2, 3], [0, 1, 2]]))

  def test_topk_api_fallback_on_not_implemented(self):
    scores = jnp.array([[3.0, 1.0, 4.0, 2.0], [5.0, 9.0, 2.0, 6.0]])

    def _unsupported(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("unsupported shape")

    res_idx = api.top_k(
        scores, 2, ordered=True, implementation=(_unsupported, "xla")
    )
    np.testing.assert_array_equal(res_idx, np.array([[0, 2], [1, 3]]))

  def test_topk_api_mosaic_tpu_falls_back_to_xla_on_not_implemented(self):
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Only tested on TPU7x.")

    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=g-import-not-at-top
    from tokamax._src.ops.topk import pallas_mosaic_tpu_kernel  # pylint: disable=g-import-not-at-top

    sc = pltpu.get_tpu_info().sparse_core
    assert sc is not None
    n = sc.num_subcores * pallas_mosaic_tpu_kernel.MAX_SLICE_WORDS + 16
    scores = jnp.arange(n, dtype=jnp.float32)[None, :]
    res_idx = api.top_k(
        scores, 16, ordered=True, implementation=("mosaic_tpu", "xla")
    )
    np.testing.assert_array_equal(res_idx, np.arange(n - 16, n)[None, :])

  def test_topk_api_empty_batch_mosaic_tpu(self):
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Only tested on TPU7x.")

    scores = jnp.empty((0, 64), dtype=jnp.float32)
    idx, score_bits = api.top_k(
        scores,
        16,
        return_scores=True,
        ordered=True,
        implementation="mosaic_tpu",
    )
    self.assertEqual(idx.shape, (0, 16))
    self.assertEqual(score_bits.shape, (0, 16))

  def test_topk_api_invalid_shape_length(self):
    scores = jnp.zeros((2, 4), dtype=jnp.float32)
    bad_shape: Any = (2, 2, 2)
    with self.assertRaises((ValueError, TypeError)):
      api.top_k(scores, 2, shape=bad_shape, implementation="xla")

  def test_topk_api_ordered_mosaic_tpu(self):
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Only tested on TPU7x.")

    rng = np.random.default_rng(0)
    b, n, k = 32, 2048, 16
    scores_np = test_base.make_tied_scores("int", b, n, rng)
    scores = jnp.asarray(scores_np.reshape(b, n // 128, 128))

    @jax.jit
    def f(scores):
      return api.top_k(
          scores, k, ordered=True, shape=(b, n), implementation="mosaic_tpu"
      )

    np.testing.assert_array_equal(
        f(scores), test_base.ordered_topk_oracle(scores_np, k)
    )

  def test_topk_api_mosaic_tpu(self):
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Only tested on TPU7x.")

    rng = np.random.default_rng(0)
    scores_np = rng.standard_normal((32, 2048), dtype=np.float32)
    scores = jnp.asarray(scores_np)
    k = 16

    @jax.jit
    def f(scores):
      return api.top_k(scores, k, implementation="mosaic_tpu")

    res_idx = f(scores)
    test_base.assert_topk_matches_reference(scores_np, res_idx, k)

    with self.subTest("correct_implementation_used"):
      opspecs = hlo_utils.get_opspecs(
          f.lower(scores), include_xla_kernels=False
      )
      self.assertNotEmpty(opspecs)
      self.assertIsInstance(
          opspecs[0].op, type(api.IMPLEMENTATIONS["mosaic_tpu"])
      )


if __name__ == "__main__":
  absltest.main()
