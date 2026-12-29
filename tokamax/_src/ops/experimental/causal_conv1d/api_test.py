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
"""Tests for the public causal_conv1d API."""

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.causal_conv1d import api
from tokamax._src.ops.experimental.causal_conv1d import base
from tokamax._src.ops.experimental.causal_conv1d import test_base
from tokamax.ops import experimental as tokamax_experimental


class CausalConv1dApiTest(parameterized.TestCase):

  def test_exported_from_experimental_namespace(self):
    self.assertIs(tokamax_experimental.causal_conv1d, api.causal_conv1d)

  def test_default_matches_xla(self):
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=32,
        channels=512,
        kernel_size=4,
        x_dtype=jnp.bfloat16,
        with_mask=True,
        seed=3,
    )
    actual = api.causal_conv1d(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128, 256),
        mask=mask,
        masked_splits=(False, True, True),
    )
    expected = api.causal_conv1d(
        x,
        kernel,
        activation="silu",
        split_sizes=(128, 128, 256),
        mask=mask,
        masked_splits=(False, True, True),
        implementation="xla",
    )
    assert isinstance(actual, tuple)
    assert isinstance(expected, tuple)
    for a, e in zip(actual, expected, strict=True):
      np.testing.assert_allclose(
          np.asarray(a, np.float32),
          np.asarray(e, np.float32),
          rtol=1e-2,
          atol=2e-2,
      )

  def test_non_multiple_shapes_succeed_via_default(self):
    x, kernel, _ = test_base.make_inputs(
        batch=1, seq_len=10, channels=48, kernel_size=9, x_dtype=jnp.float32
    )
    actual = api.causal_conv1d(x, kernel, activation="silu")
    expected = base.CausalConv1d()(x, kernel, activation="silu")
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    if "mosaic_tpu" in api.IMPLEMENTATIONS:
      with self.assertRaises(NotImplementedError):
        api.causal_conv1d(
            x, kernel, activation="silu", implementation="mosaic_tpu"
        )

  def test_callable_fallback_and_error_dispatch(self):
    x, kernel, _ = test_base.make_inputs(
        batch=1, seq_len=8, channels=128, x_dtype=jnp.float32
    )

    def _unsupported(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("unsupported backend")

    expected = base.CausalConv1d()(x, kernel, activation="silu")
    actual = api.causal_conv1d(
        x, kernel, activation="silu", implementation=(_unsupported, "xla")
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    actual_callable = api.causal_conv1d(
        x, kernel, activation="silu", implementation=base.CausalConv1d()
    )
    np.testing.assert_allclose(actual_callable, expected, rtol=1e-5, atol=1e-5)

    with self.assertRaisesRegex(NotImplementedError, "unsupported backend"):
      api.causal_conv1d(x, kernel, implementation=_unsupported)

    with self.assertRaises(ExceptionGroup) as ctx:
      api.causal_conv1d(x, kernel, implementation=(_unsupported, _unsupported))
    self.assertLen(ctx.exception.exceptions, 2)

  def test_invalid_implementation_raises(self):
    x, kernel, _ = test_base.make_inputs(
        batch=1, seq_len=8, channels=128, x_dtype=jnp.float32
    )
    with self.assertRaisesRegex(ValueError, "empty sequence"):
      api.causal_conv1d(x, kernel, implementation=())
    with self.assertRaisesRegex(ValueError, "Unknown implementation"):
      api.causal_conv1d(x, kernel, implementation="nonexistent")  # type: ignore[arg-type]


if __name__ == "__main__":
  absltest.main()
