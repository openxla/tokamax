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
"""Tests for the varlen Flash Attention v2 API."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend import backend
import jax.numpy as jnp
import jaxtyping
import numpy as np
from tokamax._src import hlo_utils
from tokamax._src.ops.experimental.flash_attention_v2 import api
from tokamax._src.ops.experimental.flash_attention_v2 import test_base


class ApiTest(parameterized.TestCase):

  @parameterized.product(
      causal=[False, True],
      impl=["xla", "mosaic"],
  )
  def test_basic_api(self, causal: bool, impl: api.Implementation):
    if impl == "mosaic" and backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Mosaic backend only supported on TPU7x.")

    lengths = (63, 129)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths,
        num_q_heads=16,
        num_kv_heads=16,
        head_dim=64,
        pad_tokens=64,
    )

    @jax.jit
    def fn(q, k, v, cu_q, cu_kv):
      return api.flash_attention_v2(
          q, k, v, cu_q, cu_kv, causal=causal, implementation=impl
      )

    actual = fn(q, k, v, cu_q, cu_kv)
    expected = test_base.naive_reference(q, k, v, lengths, causal=causal)

    with self.subTest("value"):
      np.testing.assert_allclose(
          np.asarray(actual, dtype=np.float32), expected, atol=0.015, rtol=0.015
      )

    with self.subTest("correct_impl"):
      opspecs = hlo_utils.get_opspecs(
          fn.lower(q, k, v, cu_q, cu_kv), include_xla_kernels=False
      )
      if impl == "xla":
        self.assertEmpty(opspecs)
      else:
        self.assertNotEmpty(opspecs)
        self.assertIsInstance(
            opspecs[0].op, type(api.IMPLEMENTATIONS["mosaic"])
        )

  def test_default_fallback_on_f32(self):
    lengths = (32, 48)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=64,
        dtype=jnp.float32,
    )
    out = jax.jit(lambda *a: api.flash_attention_v2(*a, causal=False))(
        q, k, v, cu_q, cu_kv
    )
    expected = test_base.naive_reference(q, k, v, lengths, causal=False)
    np.testing.assert_allclose(
        np.asarray(out, dtype=np.float32), expected, atol=1e-4, rtol=1e-4
    )

  def test_unknown_implementation_raises(self):
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=(16,), num_q_heads=8, num_kv_heads=8, head_dim=64
    )
    with self.assertRaises((ValueError, jaxtyping.TypeCheckError)):
      api.flash_attention_v2(q, k, v, cu_q, cu_kv, implementation="bogus")  # type: ignore[arg-type]


if __name__ == "__main__":
  absltest.main()
