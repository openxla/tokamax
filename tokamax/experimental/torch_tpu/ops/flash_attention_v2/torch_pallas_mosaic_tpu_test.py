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
"""Tests for the Pallas Mosaic TPU v7x PyTorch Flash Attention v2 wrapper."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from tokamax._src.ops.experimental.flash_attention_v2 import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax._src.ops.experimental.flash_attention_v2 import test_base as jax_test_base
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.flash_attention_v2 import torch_pallas_mosaic_tpu
import torch
from torch._subclasses import fake_tensor
import torch_tpu  # pylint: disable=unused-import

Config = jax_pallas_mosaic_tpu.Config


class PallasMosaicTpuFlashAttentionV2TorchTest(parameterized.TestCase):

  def test_config_round_trip(self):
    op_wrapper = torch_pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2
    for cfg in (
        Config(),
        Config(
            kv_lookahead=4,
            kv_cache_tiles=2,
            output_buffers=2,
            q_residency=1024,
            q_buffers=2,
            kv_ring_buffers=7,
            io_layout="native",
        ),
        Config(io_layout="blocked", kv_ring_buffers=0),
    ):
      encoded = op_wrapper.deconstruct_config(cfg)
      self.assertIsNotNone(encoded)
      self.assertEqual(op_wrapper.reconstruct_config(encoded), cfg)

  def test_fake_tensor_tracing(self):
    op_wrapper = torch_pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2
    with fake_tensor.FakeTensorMode():
      q = torch.empty((256, 16, 64), dtype=torch.bfloat16)
      k = torch.empty((256, 4, 64), dtype=torch.bfloat16)
      v = torch.empty((256, 4, 64), dtype=torch.bfloat16)
      cu = torch.empty((3,), dtype=torch.int32)
      out = op_wrapper._fake_impl(q, k, v, cu, cu)  # pylint: disable=protected-access
      self.assertEqual(out.shape, q.shape)
      self.assertEqual(out.dtype, q.dtype)

  @parameterized.named_parameters(
      dict(
          testcase_name="vit_d64_non_causal_padded",
          head_dim=64,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(63, 129, 257),
          pad_tokens=63,
          causal=False,
          window_size=(-1, -1),
      ),
      dict(
          testcase_name="gqa_d128_causal_window",
          head_dim=128,
          num_q_heads=16,
          num_kv_heads=4,
          lengths=(63, 257),
          pad_tokens=0,
          causal=True,
          window_size=(127, 63),
      ),
      dict(
          testcase_name="causal_d256",
          head_dim=256,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(512,),
          pad_tokens=0,
          causal=True,
          window_size=(-1, -1),
      ),
  )
  def test_matches_jax_reference_on_tpu_v7x(
      self,
      *,
      head_dim: int,
      num_q_heads: int,
      num_kv_heads: int,
      lengths: tuple[int, ...],
      pad_tokens: int,
      causal: bool,
      window_size: tuple[int, int],
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    device = jax.devices()[0]
    if not jax_pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2().supported_on(
        device
    ):
      self.skipTest(f"Op not supported on {device.device_kind}.")

    q_j, k_j, v_j, cu_q_j, cu_kv_j = jax_test_base.make_inputs(
        lengths=lengths,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        pad_tokens=pad_tokens,
    )
    q = torch_test_utils.jax_to_torch(q_j, device="tpu")
    k = torch_test_utils.jax_to_torch(k_j, device="tpu")
    v = torch_test_utils.jax_to_torch(v_j, device="tpu")
    cu_q = torch_test_utils.jax_to_torch(cu_q_j, device="tpu")
    cu_kv = torch_test_utils.jax_to_torch(cu_kv_j, device="tpu")

    out = torch_pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2(
        q,
        k,
        v,
        cu_q,
        cu_kv,
        causal=causal,
        window_size=window_size,
    )
    expected = jax_test_base.naive_reference(
        q_j, k_j, v_j, lengths, causal=causal, window_size=window_size
    )
    np.testing.assert_allclose(
        out.cpu().float().numpy(), expected, atol=0.015, rtol=0.015
    )


if __name__ == "__main__":
  absltest.main()
