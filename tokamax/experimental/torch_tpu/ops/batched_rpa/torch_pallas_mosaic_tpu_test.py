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
"""Tests for Pallas Mosaic TPU Batched RPA."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from tokamax._src.ops.batched_rpa import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops import torch_utils
from tokamax.experimental.torch_tpu.ops.batched_rpa import torch_base
from tokamax.experimental.torch_tpu.ops.batched_rpa import torch_pallas_mosaic_tpu
import torch
import torch_tpu


class PallasMosaicTpuBatchedRpaTest(parameterized.TestCase):

  def _make_inputs(
      self,
      seq_lens,
      q_lens,
      distribution,
      page_size,
      *,
      kv_dtype=torch.bfloat16,
      seed=0,
  ):
    device = "tpu"
    torch.manual_seed(seed)

    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128
    kv_packing = 4 // kv_dtype.itemsize

    total_q_tokens = sum(q_lens)
    cu_q_lens = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
    for i, ql in enumerate(q_lens):
      cu_q_lens[i + 1] = cu_q_lens[i] + ql

    pages_per_seq = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = num_seqs * pages_per_seq

    page_indices = torch.arange(total_pages, dtype=torch.int32, device=device)
    kv_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    distribution_tensor = torch.tensor(
        distribution, dtype=torch.int32, device=device
    )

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
    return (
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution_tensor,
    )

  def _assert_pallas_matches_jax(
      self,
      queries,
      keys,
      values,
      kv_cache,
      kv_lens,
      page_indices,
      cu_q_lens,
      distribution,
      *,
      quantize_p=False,
  ):
    device = str(queries.device)
    op_jax_kernel = jax_pallas_mosaic_tpu.PallasTpuBatchedRpa()
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuBatchedRpa

    ref_out, ref_kv = op_jax_kernel(
        queries=torch_test_utils.torch_to_jax(queries),
        keys=torch_test_utils.torch_to_jax(keys),
        values=torch_test_utils.torch_to_jax(values),
        kv_cache=torch_test_utils.torch_to_jax(kv_cache),
        kv_lens=torch_test_utils.torch_to_jax(kv_lens),
        page_indices=torch_test_utils.torch_to_jax(page_indices),
        cu_q_lens=torch_test_utils.torch_to_jax(cu_q_lens),
        distribution=torch_test_utils.torch_to_jax(distribution),
        quantize_p=quantize_p,
    )
    pallas_out, pallas_kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        # Round-trip through CPU so the donated buffer is distinct from
        # `kv_cache`; `clone()` aliases the underlying PJRT buffer under
        # donation.
        kv_cache=kv_cache.cpu().to(device),
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        quantize_p=quantize_p,
    )

    ref_out_as_torch = torch_test_utils.jax_to_torch(ref_out, device=device)
    ref_kv_as_torch = torch_test_utils.jax_to_torch(ref_kv, device=device)
    self.assertEqual(pallas_out.shape, ref_out.shape)
    self.assertEqual(pallas_kv.shape, ref_kv.shape)
    torch.testing.assert_close(pallas_out, ref_out_as_torch)
    torch.testing.assert_close(
        pallas_kv.to(torch.float32), ref_kv_as_torch.to(torch.float32)
    )
    return pallas_out

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_only",
          seq_lens=[128, 128, 128, 128],
          q_lens=[1, 1, 1, 1],
          distribution=[4, 4, 4],
          page_size=128,
      ),
      dict(
          testcase_name="prefill_only",
          seq_lens=[128, 128],
          q_lens=[128, 128],
          distribution=[0, 2, 2],
          page_size=128,
      ),
      dict(
          testcase_name="mixed_prefill_decode",
          seq_lens=[128, 128, 128],
          q_lens=[1, 1, 128],
          distribution=[2, 3, 3],
          page_size=128,
      ),
  )
  def test_pallas_matches_reference(
      self, seq_lens, q_lens, distribution, page_size
  ):
    inputs = self._make_inputs(seq_lens, q_lens, distribution, page_size)
    self._assert_pallas_matches_jax(*inputs)

  def test_pallas_quantize_p_fp8_matches_reference(self):
    inputs = self._make_inputs(
        seq_lens=[128, 128],
        q_lens=[1, 128],
        distribution=[1, 2, 2],
        page_size=128,
        kv_dtype=torch.float8_e4m3fn,
        seed=77,
    )
    outputs = {
        quantize_p: self._assert_pallas_matches_jax(
            *inputs, quantize_p=quantize_p
        )
        for quantize_p in (False, True)
    }
    self.assertFalse(torch.equal(outputs[True], outputs[False]))

  def test_call_without_config_uses_heuristics_config(self):
    device = "tpu"
    torch.manual_seed(0)

    seq_lens = [128, 128]
    q_lens = [1, 1]
    page_size = 128
    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128
    total_q_tokens = sum(q_lens)

    cu_q_lens = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    pages_per_seq = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = num_seqs * pages_per_seq
    page_indices = torch.arange(total_pages, dtype=torch.int32, device=device)
    kv_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    distribution = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)

    queries = torch.randn(
        (total_q_tokens, num_q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    keys = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    values = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=torch.bfloat16,
        device=device,
    )

    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuBatchedRpa
    expected_config, _ = torch_utils.get_configs(
        op_pallas,
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        from_autotuning_cache=False,
    )

    kv_cache_expected = kv_cache.cpu().to(device)
    out, kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )
    expected_out, expected_kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache_expected,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        config=expected_config,
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(kv, expected_kv)

  def test_torch_compile_call_without_config_uses_heuristics_config(self):
    device = "tpu"
    torch.manual_seed(0)

    seq_lens = [128, 128, 128]
    q_lens = [1, 1, 1]
    page_size = 128
    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128
    total_q_tokens = sum(q_lens)

    cu_q_lens = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    pages_per_seq = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = num_seqs * pages_per_seq
    page_indices = torch.arange(total_pages, dtype=torch.int32, device=device)
    kv_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    distribution = torch.tensor([3, 3, 3], dtype=torch.int32, device=device)

    queries = torch.randn(
        (total_q_tokens, num_q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    keys = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    values = torch.randn(
        (total_q_tokens, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=torch.bfloat16,
        device=device,
    )

    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuBatchedRpa
    expected_config, _ = torch_utils.get_configs(
        op_pallas,
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        from_autotuning_cache=False,
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    ):
      return op_pallas(
          queries=queries,
          keys=keys,
          values=values,
          kv_cache=kv_cache,
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
      )

    kv_cache_expected = kv_cache.cpu().to(device)
    out, kv = compiled_fn(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    expected_out, expected_kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache_expected,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        config=expected_config,
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(kv, expected_kv)

  def test_deconstruct_and_reconstruct_config(self):
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuBatchedRpa
    self.assertIsNone(op_pallas.deconstruct_config(None))

    default_cfg = jax_pallas_mosaic_tpu.Config()
    self.assertEqual(
        op_pallas.deconstruct_config(default_cfg), (0, 0, 0, 0, 0, 0)
    )
    self.assertEqual(
        op_pallas.reconstruct_config((0, 0, 0, 0, 0, 0)), default_cfg
    )

    explicit_cfg = jax_pallas_mosaic_tpu.Config(
        prefill_bq_sz=128,
        prefill_bq_c_sz=64,
        decode_bkv_sz=2048,
        prefill_bkv_sz=512,
        decode_batch_size=8,
        prefill_batch_size=2,
    )
    deconstructed = op_pallas.deconstruct_config(explicit_cfg)
    self.assertEqual(deconstructed, (128, 64, 2048, 512, 8, 2))
    self.assertEqual(op_pallas.reconstruct_config(deconstructed), explicit_cfg)


if __name__ == "__main__":
  absltest.main()
