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
"""Tests for the PyTorch base Flash Attention v2 wrapper."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from tokamax._src.ops.experimental.flash_attention_v2 import test_base as jax_test_base
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.flash_attention_v2 import torch_base
import torch
import torch_tpu  # pylint: disable=unused-import


class TorchBaseFlashAttentionV2Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    torch.manual_seed(0)

  @parameterized.named_parameters(
      dict(testcase_name="vit_d64_non_causal", head_dim=64, causal=False),
      dict(testcase_name="causal_d128", head_dim=128, causal=True),
  )
  def test_matches_jax_reference(self, head_dim: int, causal: bool):
    lengths = (63, 129)
    q_j, k_j, v_j, cu_q_j, cu_kv_j = jax_test_base.make_inputs(
        lengths=lengths,
        num_q_heads=16,
        num_kv_heads=16,
        head_dim=head_dim,
        pad_tokens=64,
    )
    q = torch_test_utils.jax_to_torch(q_j, device="tpu")
    k = torch_test_utils.jax_to_torch(k_j, device="tpu")
    v = torch_test_utils.jax_to_torch(v_j, device="tpu")
    cu_q = torch_test_utils.jax_to_torch(cu_q_j, device="tpu")
    cu_kv = torch_test_utils.jax_to_torch(cu_kv_j, device="tpu")

    out = torch_base.FlashAttentionV2(q, k, v, cu_q, cu_kv, causal=causal)
    expected = jax_test_base.naive_reference(
        q_j, k_j, v_j, lengths, causal=causal
    )
    np.testing.assert_allclose(
        out.cpu().float().numpy(), expected, atol=0.015, rtol=0.015
    )


if __name__ == "__main__":
  absltest.main()
