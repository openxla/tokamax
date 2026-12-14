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
"""Tests for the Pallas Mosaic TPU indexer KD operators."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.indexer_kd import api
from tokamax._src.ops.experimental.indexer_kd import base
from tokamax._src.ops.experimental.indexer_kd import pallas_mosaic_tpu
from tokamax._src.ops.experimental.indexer_kd import test_base
from tokamax.ops.experimental import tpu as tokamax_experimental_tpu


def _grads(op, inputs, **kwargs):
  diff = (inputs["qi"], inputs["w"], inputs["k"])

  def loss(qi, w, k):
    args = dict(inputs, qi=qi, w=w, k=k)
    return jnp.sum(op(**args, **kwargs))

  return jax.grad(loss, argnums=(0, 1, 2))(*diff)


class PallasMosaicTpuIndexerKdTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")

  @parameterized.product(
      num_heads=(32, 64, 128),
      dtype_and_fp32=(
          ("float32", True),
          ("bfloat16", True),
          ("bfloat16", False),
      ),
  )
  def test_dense_matches_xla(self, num_heads, dtype_and_fp32):
    dtype, fp32_scores = dtype_and_fp32
    inputs = test_base.make_dense_inputs(
        T=256,
        S=512,
        H=num_heads,
        C=128,
        J=16,
        D=64,
        dtype=jnp.dtype(dtype),
        num_segments=2,
    )
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    ref = base.IndexerKdDense()
    tol = 2e-4 if dtype == "float32" else 2e-2
    np.testing.assert_allclose(
        op(**inputs, fp32_scores=fp32_scores),
        ref(**inputs, fp32_scores=fp32_scores),
        rtol=tol,
        atol=tol,
    )
    for g, e in zip(
        _grads(op, inputs, fp32_scores=fp32_scores),
        _grads(ref, inputs, fp32_scores=fp32_scores),
        strict=True,
    ):
      np.testing.assert_allclose(
          np.asarray(g, np.float32),
          np.asarray(e, np.float32),
          rtol=tol,
          atol=tol,
      )

  @parameterized.parameters(32, 64)
  def test_mla_shape_matches_xla(self, num_heads):
    inputs = test_base.make_dense_inputs(
        T=256, S=1024, H=num_heads, C=576, J=32, D=128, dtype=jnp.bfloat16
    )
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    ref = base.IndexerKdDense()
    np.testing.assert_allclose(
        op(**inputs, fp32_scores=True),
        ref(**inputs, fp32_scores=True),
        rtol=2e-2,
        atol=2e-2,
    )
    for g, e in zip(
        _grads(op, inputs, fp32_scores=True),
        _grads(ref, inputs, fp32_scores=True),
        strict=True,
    ):
      np.testing.assert_allclose(
          np.asarray(g, np.float32),
          np.asarray(e, np.float32),
          rtol=2e-2,
          atol=2e-2,
      )

  def test_dense_autotuning_configs_match_xla(self):
    inputs = test_base.make_dense_inputs(T=64, S=1024, H=32, C=64, J=8, D=32)
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    bound = op.bind(**inputs, fp32_scores=True)
    configs = bound.autotuning_configs
    self.assertNotEmpty(configs)
    expected = base.IndexerKdDense()(**inputs, fp32_scores=True)
    for config in configs:
      with self.subTest(f"{config=}"):
        actual = op.replace(config=config)(**inputs, fp32_scores=True)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

  def test_api_falls_back_to_xla_for_untileable_shapes(self):
    inputs = test_base.make_dense_inputs(T=12, S=100, H=32, C=64, J=8, D=32)
    with self.assertRaises(NotImplementedError):
      api.indexer_kd_dense(**inputs, implementation="mosaic")
    np.testing.assert_allclose(
        api.indexer_kd_dense(**inputs, fp32_scores=True),
        api.indexer_kd_dense(**inputs, fp32_scores=True, implementation="xla"),
    )

  def test_mixed_teacher_dtypes_not_implemented(self):
    inputs = test_base.make_dense_inputs(T=64, S=128, H=32, C=64, J=8, D=32)
    inputs["latents"] = inputs["latents"].astype(jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()(**inputs)

  def test_mixed_student_dtypes(self):
    inputs = test_base.make_dense_inputs(T=64, S=128, H=32, C=64, J=8, D=32)
    inputs["qi"] = inputs["qi"].astype(jnp.bfloat16)
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    with self.assertRaisesRegex(NotImplementedError, "qi"):
      op(**inputs)
    np.testing.assert_allclose(
        op(**inputs, fp32_scores=True),
        base.IndexerKdDense()(**inputs, fp32_scores=True),
        rtol=2e-4,
        atol=2e-4,
    )

  def test_empty_inputs_fall_back_to_xla(self):
    inputs = test_base.make_dense_inputs(T=0, S=128, H=32, C=64, J=8, D=32)
    with self.assertRaisesRegex(NotImplementedError, "Empty"):
      pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()(**inputs)
    self.assertEqual(api.indexer_kd_dense(**inputs).shape, (0,))
    batched = test_base.make_dense_inputs(
        T=0, S=128, H=32, C=64, J=8, D=32, batch=(2,)
    )
    self.assertEqual(api.indexer_kd_dense(**batched).shape, (2, 0))

  def test_unsupported_dtype_falls_back_to_xla(self):
    inputs = test_base.make_dense_inputs(
        T=64, S=128, H=32, C=64, J=8, D=32, dtype=jnp.float16
    )
    with self.assertRaisesRegex(NotImplementedError, "not supported"):
      pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()(**inputs)
    np.testing.assert_allclose(
        api.indexer_kd_dense(**inputs),
        api.indexer_kd_dense(**inputs, implementation="xla"),
    )

  def test_autotuning_includes_block_k_128(self):
    inputs = test_base.make_dense_inputs(T=64, S=128, H=32, C=64, J=8, D=32)
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    configs = op.bind(**inputs).autotuning_configs
    self.assertTrue(any(c.block_k == 128 for c in configs))

  def test_public_tpu_exports(self):
    self.assertIs(
        tokamax_experimental_tpu.IndexerKdDense,
        pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense,
    )
    self.assertIs(
        tokamax_experimental_tpu.IndexerKdDenseConfig,
        pallas_mosaic_tpu.DenseConfig,
    )

  def test_vmem_overflow_falls_back_to_xla(self):
    inputs = test_base.make_dense_inputs(T=64, S=512, H=32, C=32, J=8, D=16)
    expected = api.indexer_kd_dense(**inputs, implementation="xla")
    with mock.patch.object(
        pallas_mosaic_tpu, "_vmem_limit_bytes", return_value=100_000
    ):
      with self.assertRaisesRegex(NotImplementedError, "No .* tile fits"):
        api.indexer_kd_dense(**inputs, implementation="mosaic")
      actual = api.indexer_kd_dense(**inputs, implementation=("mosaic", "xla"))
    np.testing.assert_allclose(actual, expected)


if __name__ == "__main__":
  absltest.main()
