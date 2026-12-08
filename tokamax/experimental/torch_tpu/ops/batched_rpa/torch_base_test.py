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
"""Tests for Batched RPA base operator."""

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src.ops.batched_rpa import base as jax_base
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.batched_rpa import torch_base
import torch
import torch_tpu


class BaseTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="bf16", kv_dtype=torch.bfloat16),
      dict(testcase_name="fp8_e4m3fn", kv_dtype=torch.float8_e4m3fn),
  )
  def test_base_matches_reference(self, kv_dtype):
    total_q_tokens = 4
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128
    kv_packing = 4 // kv_dtype.itemsize

    torch.manual_seed(0)
    device = "tpu"

    queries = torch.randn(
        (total_q_tokens, num_q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    keys = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    ).to(kv_dtype)
    values = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    ).to(kv_dtype)
    kv_cache = torch.randn(
        (
            total_pages,
            page_size,
            (num_kv_heads * 2) // kv_packing,
            kv_packing,
            head_dim_aligned,
        ),
        dtype=torch.bfloat16,
        device=device,
    ).to(kv_dtype)
    kv_lens = torch.tensor([8, 8], dtype=torch.int32, device=device)
    page_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    cu_q_lens = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    distribution = torch.tensor([0, 0, 2], dtype=torch.int32, device=device)

    jax_queries = torch_test_utils.torch_to_jax(queries)
    jax_keys = torch_test_utils.torch_to_jax(keys)
    jax_values = torch_test_utils.torch_to_jax(values)
    jax_kv_cache = torch_test_utils.torch_to_jax(kv_cache)
    jax_kv_lens = torch_test_utils.torch_to_jax(kv_lens)
    jax_page_indices = torch_test_utils.torch_to_jax(page_indices)
    jax_cu_q_lens = torch_test_utils.torch_to_jax(cu_q_lens)
    jax_distribution = torch_test_utils.torch_to_jax(distribution)

    op = torch_base.BatchedRpa
    outputs = {}
    for quantize_p in (False, True):
      ref_out, ref_kv = jax_base.BatchedRpa()(
          queries=jax_queries,
          keys=jax_keys,
          values=jax_values,
          kv_cache=jax_kv_cache,
          kv_lens=jax_kv_lens,
          page_indices=jax_page_indices,
          cu_q_lens=jax_cu_q_lens,
          distribution=jax_distribution,
          quantize_p=quantize_p,
      )
      base_out, base_kv = op(
          queries=queries,
          keys=keys,
          values=values,
          kv_cache=kv_cache,
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
          quantize_p=quantize_p,
      )

      self.assertEqual(ref_out.shape, base_out.shape)
      self.assertEqual(ref_kv.shape, base_kv.shape)
      ref_out_as_torch = torch_test_utils.jax_to_torch(ref_out, device=device)
      self.assertTrue(torch.allclose(ref_out_as_torch, base_out, atol=1e-3))
      outputs[quantize_p] = base_out

    if kv_dtype == torch.float8_e4m3fn:
      self.assertFalse(torch.equal(outputs[True], outputs[False]))


if __name__ == "__main__":
  absltest.main()
