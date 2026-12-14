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
"""Tests for the XLA indexer KD ops and the API."""

import contextlib
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.indexer_kd import api
from tokamax._src.ops.experimental.indexer_kd import base
from tokamax._src.ops.experimental.indexer_kd import pallas_mosaic_tpu
from tokamax._src.ops.experimental.indexer_kd import reference
from tokamax._src.ops.experimental.indexer_kd import test_base
from tokamax.ops import experimental as tokamax_experimental


class IndexerKdDenseTest(parameterized.TestCase):

  @parameterized.parameters(1, 2)
  def test_op_and_api_match_reference(self, num_segments):
    inputs = test_base.make_dense_inputs(
        T=32, S=32, H=32, C=32, J=8, D=16, num_segments=num_segments
    )
    expected = reference.indexer_kd_dense(**inputs)
    np.testing.assert_allclose(base.IndexerKdDense()(**inputs), expected)
    np.testing.assert_allclose(
        api.indexer_kd_dense(**inputs, implementation="xla"), expected
    )

  def test_grads_match_reference(self):
    inputs = test_base.make_dense_inputs(T=32, S=32, H=32, C=32, J=8, D=16)
    args = (inputs["q_abs"], inputs["latents"])

    def loss(fn, qi, w, k):
      return jnp.sum(fn(*args, qi, w, k))

    diff = (inputs["qi"], inputs["w"], inputs["k"])
    grads = jax.grad(
        lambda *d: loss(base.IndexerKdDense(), *d), argnums=(0, 1, 2)
    )(*diff)
    expected = jax.grad(
        lambda *d: loss(reference.indexer_kd_dense, *d), argnums=(0, 1, 2)
    )(*diff)
    for g, e in zip(grads, expected, strict=True):
      np.testing.assert_allclose(g, e, rtol=1e-6, atol=1e-7)

  def test_segment_ids_must_be_given_together(self):
    inputs = test_base.make_dense_inputs(
        T=16, S=16, H=32, C=32, J=8, D=16, num_segments=2
    )
    del inputs["kv_segment_ids"]
    with self.assertRaisesRegex(ValueError, "together"):
      base.IndexerKdDense()(**inputs)

  def test_shape_mismatch_raises(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    inputs["k"] = inputs["k"][:8]
    with self.assertRaises((ValueError, TypeError)):
      base.IndexerKdDense()(**inputs)

  def test_invalid_implementation_raises(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    with self.assertRaisesRegex(ValueError, "empty sequence"):
      api.indexer_kd_dense(**inputs, implementation=())
    unknown: Any = ("nonexistent", "xla")
    with self.assertRaisesRegex(ValueError, "Unknown implementation"):
      api.indexer_kd_dense(**inputs, implementation=unknown)

    def _unsupported(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("unsupported")

    with self.assertRaises(NotImplementedError):
      api.indexer_kd_dense(**inputs, implementation=_unsupported)
    with self.assertRaisesRegex(ExceptionGroup, "All implementations failed"):
      api.indexer_kd_dense(
          **inputs, implementation=(_unsupported, _unsupported)
      )

  def test_default_implementation_and_batched_empty_fallback(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    expected = reference.indexer_kd_dense(**inputs)
    np.testing.assert_allclose(api.indexer_kd_dense(**inputs), expected)
    empty = test_base.make_dense_inputs(
        T=0, S=16, H=32, C=32, J=8, D=16, batch=(2,)
    )
    out = api.indexer_kd_dense(**empty)
    self.assertEqual(out.shape, (2, 0))
    f16_inputs = test_base.make_dense_inputs(
        T=16, S=128, H=32, C=32, J=8, D=16, dtype=jnp.float16
    )
    np.testing.assert_allclose(
        api.indexer_kd_dense(**f16_inputs),
        reference.indexer_kd_dense(**f16_inputs),
    )

  def test_callable_implementation(self):
    inputs = test_base.make_dense_inputs(T=16, S=16, H=32, C=32, J=8, D=16)
    expected = reference.indexer_kd_dense(**inputs)
    actual = api.indexer_kd_dense(
        **inputs, implementation=base.IndexerKdDense()
    )
    np.testing.assert_allclose(actual, expected)

  def test_pallas_configs_without_tpu_info(self):
    if jax.default_backend() == "tpu":
      self.skipTest("Checks the configs off TPU.")
    inputs = test_base.make_dense_inputs(T=64, S=512, H=32, C=32, J=8, D=16)
    bound = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense().bind(**inputs)
    self.assertIsNone(bound.heuristics_config.vmem_limit_bytes)
    self.assertNotEmpty(bound.autotuning_configs)
    self.assertTrue(
        pallas_mosaic_tpu._fits_vmem(bound, 8, 512, 48 * 1024 * 1024)  # pylint: disable=protected-access
    )
    self.assertFalse(
        pallas_mosaic_tpu._fits_vmem(bound, 8, 512, 1024)  # pylint: disable=protected-access
    )

  def test_public_ops_export(self):
    self.assertIs(tokamax_experimental.indexer_kd_dense, api.indexer_kd_dense)

  @parameterized.parameters(
      (2_000_000, 512),
      (1_000_000, 256),
      (600_000, 128),
  )
  def test_heuristics_config_vmem_step_down(self, vmem_limit, expected_block_k):
    inputs = test_base.make_dense_inputs(T=64, S=512, H=32, C=32, J=8, D=16)
    bound = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense().bind(**inputs)
    with mock.patch.object(
        pallas_mosaic_tpu, "_vmem_limit_bytes", return_value=vmem_limit
    ):
      cfg = bound.heuristics_config
    self.assertEqual(cfg.block_k, expected_block_k)
    self.assertEqual(cfg.vmem_limit_bytes, vmem_limit)

  def test_heuristics_config_vmem_overflow_raises(self):
    inputs = test_base.make_dense_inputs(T=64, S=512, H=32, C=32, J=8, D=16)
    bound = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense().bind(**inputs)
    with mock.patch.object(
        pallas_mosaic_tpu, "_vmem_limit_bytes", return_value=100_000
    ):
      with self.assertRaisesRegex(NotImplementedError, "No .* tile fits"):
        _ = bound.heuristics_config

  def test_supported_on_tpu_generation_gating(self):
    op = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
    fake_tpu = mock.Mock(platform="tpu")
    fake_cpu = mock.Mock(platform="cpu")
    self.assertFalse(op.supported_on(fake_cpu))
    for gen, expected in ((4, False), (5, True), (7, True)):
      with (
          self.subTest(generation=gen),
          mock.patch.object(
              jax, "default_device", return_value=contextlib.nullcontext()
          ) as mock_default_device,
          mock.patch.object(
              pallas_mosaic_tpu.pltpu,
              "get_tpu_info",
              return_value=mock.Mock(generation=gen),
          ),
      ):
        self.assertEqual(op.supported_on(fake_tpu), expected)
        mock_default_device.assert_called_once_with(fake_tpu)
    for exc in (ValueError("no TPU"), RuntimeError("no TPU")):
      with (
          self.subTest(exc=type(exc).__name__),
          mock.patch.object(
              jax, "default_device", return_value=contextlib.nullcontext()
          ),
          mock.patch.object(
              pallas_mosaic_tpu.pltpu, "get_tpu_info", side_effect=exc
          ),
      ):
        self.assertTrue(op.supported_on(fake_tpu))


if __name__ == "__main__":
  absltest.main()
