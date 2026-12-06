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
"""Tests for the plain-JAX baseline implementation of Flash Attention v2."""

from absl.testing import absltest
import jax.numpy as jnp
import jaxtyping
from tokamax._src.ops.experimental.flash_attention_v2 import base
from tokamax._src.ops.experimental.flash_attention_v2 import test_base


class BaseFlashAttentionV2Test(test_base.FlashAttentionV2TestBase):

  def __init__(self, *args):
    super().__init__(*args, attention_fn=base.FlashAttentionV2())

  def test_rejects_mismatched_kv_shapes(self):
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=(16,), num_q_heads=8, num_kv_heads=4, head_dim=64
    )
    with self.assertRaises((ValueError, jaxtyping.TypeCheckError)):
      base.FlashAttentionV2().bind(q, k, v[:, :2, :], cu_q, cu_kv)

  def test_rejects_non_divisible_gqa_heads(self):
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=(16,), num_q_heads=6, num_kv_heads=4, head_dim=64
    )
    with self.assertRaisesRegex(ValueError, "positive multiple"):
      base.FlashAttentionV2().bind(q, k, v, cu_q, cu_kv)

  def test_rejects_non_int32_cu_seqlens(self):
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=(16,), num_q_heads=8, num_kv_heads=8, head_dim=64
    )
    with self.assertRaisesRegex(ValueError, "int32"):
      base.FlashAttentionV2().bind(
          q, k, v, cu_q.astype(jnp.int16), cu_kv.astype(jnp.int16)
      )

  def test_rejects_return_residuals(self):
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=(16,), num_q_heads=8, num_kv_heads=8, head_dim=64
    )
    with self.assertRaises(NotImplementedError):
      base.FlashAttentionV2().bind(
          q, k, v, cu_q, cu_kv, return_residuals=True
      )


if __name__ == "__main__":
  absltest.main()
