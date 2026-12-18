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
"""Tests for Batched RPA Pallas Mosaic TPU operator."""

import os
from unittest import mock

_LIBTPU_FLAG = "--xla_tpu_use_dynamic_smem_negotiation=true"
if _LIBTPU_FLAG not in os.environ.get("LIBTPU_INIT_ARGS", ""):
  os.environ["LIBTPU_INIT_ARGS"] = (
      os.environ.get("LIBTPU_INIT_ARGS", "") + f" {_LIBTPU_FLAG}"
  ).strip()

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops import op
from tokamax._src.ops.batched_rpa import base
from tokamax._src.ops.batched_rpa import pallas_mosaic_tpu
from tokamax._src.ops.batched_rpa import reference
from tokamax._src.ops.batched_rpa.kernel import wrapper

jax.config.parse_flags_with_absl()


class PallasMosaicTpuBatchedRpaTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 5:
        self.skipTest("Pallas TPU kernel requires TPU v5 or newer.")
    except Exception:
      self.skipTest("Failed to get TPU info.")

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
      dict(
          testcase_name="non_causal_prefill_only",
          seq_lens=[128, 128],
          q_lens=[128, 128],
          distribution=[0, 2, 2],
          page_size=128,
          use_causal_mask=False,
      ),
      dict(
          testcase_name="non_causal_mixed_prefill_decode",
          seq_lens=[128, 128, 128],
          q_lens=[1, 1, 128],
          distribution=[2, 3, 3],
          page_size=128,
          use_causal_mask=False,
      ),
  )
  def test_pallas_matches_reference(
      self, seq_lens, q_lens, distribution, page_size, use_causal_mask=True
  ):
    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128

    total_q_tokens = sum(q_lens)
    cu_q_lens = np.zeros(num_seqs + 1, dtype=np.int32)
    for i, ql in enumerate(q_lens):
      cu_q_lens[i + 1] = cu_q_lens[i] + ql

    pages_per_seq = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = num_seqs * pages_per_seq

    page_indices = np.arange(total_pages, dtype=np.int32)
    kv_lens = np.array(seq_lens, dtype=np.int32)
    distribution = np.array(distribution, dtype=np.int32)

    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jax.random.normal(
        k4,
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )

    cu_q_lens_jax = jnp.array(cu_q_lens)
    kv_lens_jax = jnp.array(kv_lens)
    page_indices_jax = jnp.array(page_indices)
    distribution_jax = jnp.array(distribution)

    op_base = base.BatchedRpa()
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    ref_out, ref_kv = op_base(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens_jax,
        page_indices=page_indices_jax,
        cu_q_lens=cu_q_lens_jax,
        distribution=distribution_jax,
        use_causal_mask=use_causal_mask,
    )

    pallas_out, pallas_kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens_jax,
        page_indices=page_indices_jax,
        cu_q_lens=cu_q_lens_jax,
        distribution=distribution_jax,
        use_causal_mask=use_causal_mask,
    )

    self.assertEqual(pallas_out.shape, ref_out.shape)
    chex.assert_trees_all_close(pallas_out, ref_out, atol=0.15, rtol=0.15)

  def test_uncached_run_uses_tuning_select_block_sizes(self):
    seq_lens = [256, 256, 256]
    q_lens = [1, 1, 128]
    page_size = 128
    num_seqs = len(seq_lens)
    total_q_tokens = sum(q_lens)
    pages_per_seq = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = num_seqs * pages_per_seq

    cu_q_lens = jnp.array([0, 1, 2, 130], dtype=jnp.int32)
    kv_lens = jnp.array(seq_lens, dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    distribution = jnp.array([2, 3, 3], dtype=jnp.int32)

    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    queries = jax.random.normal(
        k1, (total_q_tokens, 4, 128), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(k2, (total_q_tokens, 2, 128), dtype=jnp.bfloat16)
    values = jax.random.normal(
        k3, (total_q_tokens, 2, 128), dtype=jnp.bfloat16
    )
    kv_cache = jax.random.normal(
        k4, (total_pages, page_size, 2, 2, 128), dtype=jnp.bfloat16
    )

    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()
    selected: list[
        tuple[wrapper.configs.RpaCase, wrapper.configs.BlockSizes]
    ] = []
    rpa_calls: list[dict[str, object]] = []
    abstract_eval_depth = 0
    rpa_cls = pallas_mosaic_tpu.PallasTpuBatchedRpa
    orig_abstract_eval = rpa_cls._abstract_eval  # pylint: disable=protected-access
    orig_rpa = wrapper.ragged_paged_attention
    orig_select = wrapper.tuning.select_block_sizes

    def tracked_abstract_eval(op_self, ba):
      nonlocal abstract_eval_depth
      abstract_eval_depth += 1
      try:
        return orig_abstract_eval(op_self, ba)
      finally:
        abstract_eval_depth -= 1

    def spy_rpa(*args, **kwargs):
      if abstract_eval_depth == 0:
        rpa_calls.append(kwargs)
      return orig_rpa(*args, **kwargs)

    def spy_select(*args, **kwargs):
      block_sizes = orig_select(*args, **kwargs)
      if abstract_eval_depth == 0:
        selected.append((kwargs["mode"], block_sizes))
      return block_sizes

    with (
        mock.patch.object(rpa_cls, "_abstract_eval", tracked_abstract_eval),
        mock.patch.object(op_pallas, "get_autotuning_cache", return_value={}),
        mock.patch.object(
            wrapper,
            "ragged_paged_attention",
            side_effect=spy_rpa,
        ),
        mock.patch.object(
            wrapper.tuning, "select_block_sizes", side_effect=spy_select
        ),
        mock.patch.object(
            wrapper.configs, "RpaConfigs", wraps=wrapper.configs.RpaConfigs
        ) as mock_rpa_cfgs,
    ):
      out, _ = op_pallas(
          queries=queries,
          keys=keys,
          values=values,
          kv_cache=kv_cache,
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
      )
      out.block_until_ready()

    self.assertLen(rpa_calls, 1)
    self.assertIsNone(rpa_calls[0]["decode_block_sizes"])
    self.assertIsNone(rpa_calls[0]["prefill_block_sizes"])
    selected_modes = [mode for mode, _ in selected]
    self.assertEqual(
        selected_modes,
        [wrapper.configs.RpaCase.DECODE, wrapper.configs.RpaCase.MIXED],
    )
    used_blocks = [call.kwargs["block"] for call in mock_rpa_cfgs.call_args_list]
    for _, block_sizes in selected:
      self.assertIn(block_sizes, used_blocks)

  def test_pallas_attention_sink_and_decode_query_size(self):
    seq_lens = [128, 128]
    q_lens = [2, 2]
    distribution = [2, 2, 2]
    page_size = 128
    decode_query_size = 2
    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128

    total_q_tokens = sum(q_lens)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    total_pages = num_seqs
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    kv_lens = jnp.array(seq_lens, dtype=jnp.int32)
    distribution_jax = jnp.array(distribution, dtype=jnp.int32)

    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(42), 5)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jax.random.normal(
        k4,
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )
    attention_sink = jax.random.normal(k5, (num_q_heads,), dtype=jnp.float32)

    op_base = base.BatchedRpa()
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    ref_out, _ = op_base(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        attention_sink=attention_sink,
        decode_query_size=decode_query_size,
    )
    pallas_out, _ = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        attention_sink=attention_sink,
        decode_query_size=decode_query_size,
    )

    self.assertEqual(pallas_out.shape, ref_out.shape)
    chex.assert_trees_all_close(pallas_out, ref_out, atol=0.15, rtol=0.15)

  def test_pallas_quantize_p_fp8_matches_reference(self):
    seq_lens = [128, 128]
    q_lens = [1, 128]
    distribution = [1, 2, 2]
    page_size = 128
    num_seqs = len(seq_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    head_dim_aligned = 128
    kv_packing = 4

    total_q_tokens = sum(q_lens)
    cu_q_lens = jnp.array([0, 1, 129], dtype=jnp.int32)
    pages_per_seq = max(
        (seq_len + page_size - 1) // page_size for seq_len in seq_lens
    )
    total_pages = num_seqs * pages_per_seq
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    kv_lens = jnp.array(seq_lens, dtype=jnp.int32)
    distribution_jax = jnp.array(distribution, dtype=jnp.int32)

    key1, key2, key3, key4 = jax.random.split(jax.random.key(77), 4)
    queries = jax.random.normal(
        key1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        key2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    values = jax.random.normal(
        key3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    kv_cache = jax.random.normal(
        key4,
        (
            total_pages,
            page_size,
            (num_kv_heads * 2) // kv_packing,
            kv_packing,
            head_dim_aligned,
        ),
        dtype=jnp.bfloat16,
    ).astype(jnp.float8_e4m3fn)

    op_base = base.BatchedRpa()
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    ref_out, _ = op_base(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        quantize_p=True,
    )
    pallas_out, _ = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        quantize_p=True,
    )

    self.assertEqual(pallas_out.shape, ref_out.shape)
    # Both kernel and reference scale p by 256x before casting to float8_e4m3fn.
    chex.assert_trees_all_close(pallas_out, ref_out, atol=0.15, rtol=0.15)

  @parameterized.parameters((8, 1), (8, 2))
  def test_pallas_folded_fp8_head_along_sublane_matches_reference(
      self, num_q_heads, num_kv_heads
  ):
    seq_lens = [16, 16]
    q_lens = [1, 16]
    distribution = [1, 2, 2]
    page_size = 16
    num_seqs = len(seq_lens)
    head_dim = 256
    total_q_tokens = sum(q_lens)
    cu_q_lens = jnp.array([0, 1, 17], dtype=jnp.int32)
    total_pages = num_seqs
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    kv_lens = jnp.array(seq_lens, dtype=jnp.int32)
    distribution_jax = jnp.array(distribution, dtype=jnp.int32)

    key1, key2, key3, key4 = jax.random.split(jax.random.key(88), 4)
    queries = (
        jax.random.normal(
            key1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.float32
        )
        * 0.25
    ).astype(jnp.bfloat16)
    keys = (
        jax.random.normal(
            key2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
        )
        * 0.25
    ).astype(jnp.float8_e4m3fn)
    values = (
        jax.random.normal(
            key3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
        )
        * 0.25
    ).astype(jnp.float8_e4m3fn)
    kv_cache_shape = wrapper.get_kv_cache_shape(
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        jnp.float8_e4m3fn,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )
    kv_cache = (
        jax.random.normal(key4, kv_cache_shape, dtype=jnp.float32) * 0.25
    ).astype(jnp.float8_e4m3fn)

    op_base = base.BatchedRpa()
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    ref_out, ref_kv = op_base(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )
    pallas_out, pallas_kv = op_pallas(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution_jax,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )

    self.assertEqual(pallas_out.shape, ref_out.shape)
    self.assertEqual(pallas_kv.shape, ref_kv.shape)
    self.assertEqual(pallas_kv.shape, kv_cache_shape)
    chex.assert_trees_all_close(pallas_out, ref_out, atol=0.2, rtol=0.2)
    np.testing.assert_array_equal(
        np.asarray(pallas_kv.astype(jnp.float32)),
        np.asarray(ref_kv.astype(jnp.float32)),
    )

  @parameterized.product(decode_only=[True, False], return_lse=[False, True])
  def test_skip_kv_update_omits_kv_cache_output(self, decode_only, return_lse):
    num_pages, page_size = 37, 128
    kv_shape = wrapper.get_kv_cache_shape(
        num_pages,
        page_size,
        1,
        128,
        jnp.bfloat16,
        chip_version=pltpu.get_tpu_info().chip_version,
    )
    k1, k2, k3 = jax.random.split(jax.random.key(7), 3)
    q = jax.random.normal(k1, (8, 8, 128), jnp.bfloat16) * 0.1
    kv_init = jax.random.normal(k2, kv_shape, jnp.bfloat16) * 0.1
    k_new = jax.random.normal(k3, (8, 1, 128), jnp.bfloat16) * 0.1
    v_new = k_new * 0.5
    page_indices = jnp.arange(16, dtype=jnp.int32)
    kv_lens = jnp.array([64, 130, 200, 16], dtype=jnp.int32)
    cu_q_lens = jnp.array(
        [0, 1, 2, 3, 4] if decode_only else [0, 1, 5, 6, 8], dtype=jnp.int32
    )
    dist = jnp.array(
        [4, 4, 4] if decode_only else [1, 1, 4], dtype=jnp.int32
    )

    upd = wrapper.ragged_paged_attention(
        q,
        k_new,
        v_new,
        jnp.array(kv_init, copy=True),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist,
        skip_kv_update=False,
        decode_only=decode_only,
        return_lse=return_lse,
    )
    kv_after_np = np.asarray(upd[1].astype(jnp.float32))
    dummy = jnp.full_like(k_new, jnp.nan)
    compiled = wrapper.ragged_paged_attention.lower(
        q,
        dummy,
        dummy,
        upd[1],
        kv_lens,
        page_indices,
        cu_q_lens,
        dist,
        skip_kv_update=True,
        decode_only=decode_only,
        return_lse=return_lse,
    ).compile()
    hlo = compiled.as_text()
    assert hlo is not None
    rpa_calls = [
        line
        for line in hlo.splitlines()
        if 'custom_call_target="tpu_custom_call"' in line
        and ("RPAd-" in line or "RPAm-" in line)
    ]
    self.assertLen(rpa_calls, 1 if decode_only else 2)
    kv_prefix = f"[{num_pages},{page_size},"
    self.assertIn(kv_prefix, hlo)
    for line in rpa_calls:
      self.assertNotIn(kv_prefix, line.split("custom-call(")[0])

    ro = compiled(
        q,
        dummy,
        dummy,
        jnp.array(upd[1], copy=True),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist,
    )
    n_tok = int(cu_q_lens[-1])
    np.testing.assert_allclose(
        np.asarray(ro[0][:n_tok].astype(jnp.float32)),
        np.asarray(upd[0][:n_tok].astype(jnp.float32)),
        rtol=1e-2,
        atol=2e-2,
        equal_nan=False,
    )
    np.testing.assert_array_equal(
        np.asarray(ro[1].astype(jnp.float32)), kv_after_np
    )
    if return_lse:
      assert len(upd) == 3 and len(ro) == 3
      np.testing.assert_allclose(
          np.asarray(ro[2][:n_tok].astype(jnp.float32)),
          np.asarray(upd[2][:n_tok].astype(jnp.float32)),
          rtol=1e-2,
          atol=2e-2,
          equal_nan=False,
      )

  @parameterized.product(num_layers=(2, 12), decode_only=(False, True))
  def test_layers_sharing_metadata_keep_one_prefetch_per_layer(
      self, num_layers, decode_only
  ):
    # Dense layers share all RPA metadata, so XLA CSE merges their identical
    # scheduler calls. It must not merge their SMEM prefetches: each RPA kernel
    # waits once on its own prefetch semaphore (a merged prefetch hangs the
    # second layer) and aliases its SMEM schedule in place (a shared one makes
    # XLA copy it per layer, which runs out of SMEM at 12 layers).
    q_lens = [1, 1] if decode_only else [1, 1, 128]
    page_size = 128
    num_seqs = len(q_lens)
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    total_q_tokens = sum(q_lens)
    total_pages = num_seqs
    cu_q_lens = jnp.array(np.cumsum([0, *q_lens]), dtype=jnp.int32)
    kv_lens = jnp.full((num_seqs,), page_size, dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    distribution = jnp.array([2, num_seqs, num_seqs], dtype=jnp.int32)

    k1, k2, k3, k4 = jax.random.split(jax.random.key(7), 4)
    # Scaled by 1/sqrt(head_dim), as a model's softmax scale does, so 12 layers
    # of bf16 rounding stay within the tolerance.
    queries = jax.random.normal(
        k1, (num_layers, total_q_tokens, num_q_heads, head_dim), jnp.bfloat16
    ) * (head_dim**-0.5)
    keys = jax.random.normal(
        k2, (num_layers, total_q_tokens, num_kv_heads, head_dim), jnp.bfloat16
    )
    values = jax.random.normal(
        k3, (num_layers, total_q_tokens, num_kv_heads, head_dim), jnp.bfloat16
    )
    kv_caches = jax.random.normal(
        k4,
        (num_layers, total_pages, page_size, num_kv_heads, 2, head_dim),
        jnp.bfloat16,
    )

    def run_layer(rpa_op, layer, layer_queries, keys, values, kv_caches):
      out, _ = rpa_op(
          queries=layer_queries,
          keys=keys[layer],
          values=values[layer],
          kv_cache=kv_caches[layer],
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
          decode_only=decode_only,
      )
      return out

    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    def compile_layers(layers):
      # Each layer's queries depend on the previous layer's output, as in a
      # model, so no layer's RPA inputs exist before the previous layer ran.
      # The small scale keeps the queries, and so the softmax sharpness, close
      # to those of the other tests.
      def run_layers(queries, keys, values, kv_caches):
        outs = []
        prev_out = jnp.zeros_like(queries[0])
        for layer in range(layers):
          out = run_layer(
              op_pallas,
              layer,
              queries[layer] + 0.01 * prev_out,
              keys,
              values,
              kv_caches,
          )
          prev_out = out.astype(queries.dtype)
          outs.append(out)
        return jnp.stack(outs)

      return (
          jax.jit(run_layers).lower(queries, keys, values, kv_caches).compile()
      )

    def count_calls(compiled):
      hlo = compiled.as_text()
      assert hlo is not None
      return {
          name: sum(
              1
              for line in hlo.splitlines()
              if "custom-call(" in line and name in line
          )
          for name in ("rpa_metadata_schedule", "rpa_smem_prefetch_start")
      }

    # Check the compiled HLO before running, so a merged prefetch fails here
    # instead of hanging the TPU.
    one_layer = count_calls(compile_layers(1))
    self.assertGreater(one_layer["rpa_metadata_schedule"], 0)
    self.assertGreater(one_layer["rpa_smem_prefetch_start"], 0)
    compiled = compile_layers(num_layers)
    all_layers = count_calls(compiled)
    self.assertEqual(
        all_layers["rpa_metadata_schedule"],
        one_layer["rpa_metadata_schedule"],
        "The layers do not share a schedule, so this test does not cover them.",
    )
    self.assertEqual(
        all_layers["rpa_smem_prefetch_start"],
        num_layers * one_layer["rpa_smem_prefetch_start"],
    )

    pallas_out = compiled(queries, keys, values, kv_caches)
    # Compare each layer with the reference on that layer's own inputs, so
    # rounding differences do not compound across layers.
    op_base = base.BatchedRpa()
    prev_out = jnp.zeros_like(queries[0])
    for layer in range(num_layers):
      ref_out = run_layer(
          op_base,
          layer,
          queries[layer] + 0.01 * prev_out,
          keys,
          values,
          kv_caches,
      )
      chex.assert_trees_all_close(
          pallas_out[layer], ref_out, atol=0.15, rtol=0.15
      )
      prev_out = pallas_out[layer].astype(queries.dtype)


class PallasMosaicTpuSchedulerContractTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")

  def test_cp_group_size_without_cp_rank_raises(self):
    with self.assertRaisesRegex(
        ValueError, "cp_rank must be provided when cp_group_size is set"
    ):
      pallas_mosaic_tpu._build_scheduler_and_extra_scalars(
          cp_group_size=2,
          cp_rank=None,
          attention_scope=base.AttentionScope.CACHE_ONLY,
      )

  def test_cp_rank_without_cp_group_size_raises(self):
    with self.assertRaisesRegex(
        ValueError, "cp_group_size must be set when cp_rank is provided"
    ):
      pallas_mosaic_tpu._build_scheduler_and_extra_scalars(
          cp_group_size=None,
          cp_rank=jnp.int32(0),
          attention_scope=base.AttentionScope.FULL,
      )

  def test_attention_scope_without_cp_group_size_raises(self):
    with self.assertRaisesRegex(ValueError, "requires cp_group_size to be set"):
      pallas_mosaic_tpu._build_scheduler_and_extra_scalars(
          cp_group_size=None,
          cp_rank=None,
          attention_scope=base.AttentionScope.CACHE_ONLY,
      )

  def test_scalar_0d_cp_rank_reshaped_to_1d(self):
    scheduler, extra_scalars = (
        pallas_mosaic_tpu._build_scheduler_and_extra_scalars(
            cp_group_size=2,
            cp_rank=jnp.int32(1),
            attention_scope=base.AttentionScope.CACHE_ONLY,
        )
    )
    self.assertEqual(type(scheduler).__name__, "StripedCacheScheduler")
    self.assertEqual(len(extra_scalars), 1)
    self.assertEqual(extra_scalars[0].shape, (1,))


class PallasMosaicTpuConfigTest(parameterized.TestCase):

  def test_default_heuristics_config_leaves_block_sizes_none(self):
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()
    cfg = op_pallas._get_heuristics_config(None)  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(cfg, pallas_mosaic_tpu.Config())
    self.assertIsNone(cfg.prefill_bq_sz)
    self.assertIsNone(cfg.prefill_bq_c_sz)
    self.assertIsNone(cfg.decode_bkv_sz)
    self.assertIsNone(cfg.prefill_bkv_sz)
    self.assertIsNone(cfg.decode_batch_size)
    self.assertIsNone(cfg.prefill_batch_size)
    self.assertEqual(cfg.to_block_sizes(1), (None, None))

  def test_to_block_sizes_supports_separate_decode_and_prefill_bkv_sz(self):
    cfg = pallas_mosaic_tpu.Config(
        prefill_bq_sz=128,
        prefill_bq_c_sz=64,
        decode_bkv_sz=2048,
        prefill_bkv_sz=512,
        decode_batch_size=8,
        prefill_batch_size=2,
    )
    decode_bs, prefill_bs = cfg.to_block_sizes(decode_query_size=2)
    self.assertEqual(
        decode_bs,
        wrapper.configs.BlockSizes(
            bq_sz=2, bq_c_sz=2, bkv_sz=2048, batch_size=8
        ),
    )
    self.assertEqual(
        prefill_bs,
        wrapper.configs.BlockSizes(
            bq_sz=128, bq_c_sz=64, bkv_sz=512, batch_size=2
        ),
    )

  def test_config_rejects_prefill_bq_c_sz_gt_prefill_bq_sz(self):
    with self.assertRaises(ValueError):
      pallas_mosaic_tpu.Config(
          prefill_bq_sz=64,
          prefill_bq_c_sz=128,
          decode_bkv_sz=512,
          prefill_bkv_sz=512,
          decode_batch_size=8,
          prefill_batch_size=2,
      )

  @parameterized.parameters(
      dict(decode_bkv_sz=256),
      dict(prefill_bkv_sz=256),
      dict(
          prefill_bq_sz=128,
          prefill_bq_c_sz=64,
          decode_bkv_sz=512,
          prefill_bkv_sz=512,
          decode_batch_size=8,
      ),
      dict(
          prefill_bq_sz=128,
          prefill_bq_c_sz=64,
          decode_bkv_sz=512,
          decode_batch_size=8,
          prefill_batch_size=2,
      ),
  )
  def test_config_rejects_mixed_none_and_int_fields(self, **kwargs):
    with self.assertRaisesRegex(ValueError, "either all None or all set"):
      pallas_mosaic_tpu.Config(**kwargs)

  def test_autotuning_configs_include_separate_decode_and_prefill_bkv(self):
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()
    configs = op_pallas._get_autotuning_configs(
        op.BoundArguments(op_pallas, {"distribution": np.array([2, 3, 3])})
    )
    self.assertLen(configs, 120)
    self.assertTrue(
        all(
            c.decode_bkv_sz is not None
            and c.prefill_bkv_sz is not None
            and c.decode_bkv_sz >= c.prefill_bkv_sz
            for c in configs
        )
    )
    self.assertTrue(any(c.decode_bkv_sz != c.prefill_bkv_sz for c in configs))
    self.assertEqual(
        configs,
        op_pallas._get_autotuning_configs(
            op.BoundArguments(op_pallas, {"distribution": np.array([4, 4, 4])})
        ),
    )

  def test_autotuning_configs_shape_based_caps(self):
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()

    # Decode-only shape: total_q_tokens=48 caps prefill_bq_sz to {64} -> 40.
    decode_ba = op.BoundArguments(
        op_pallas,
        {
            "queries": jax.ShapeDtypeStruct((48, 16, 256), jnp.bfloat16),
            "kv_cache": jax.ShapeDtypeStruct(
                (1536, 256, 1, 2, 256), jnp.float8_e4m3fn
            ),
            "kv_lens": jax.ShapeDtypeStruct((48,), jnp.int32),
            "page_indices": jax.ShapeDtypeStruct((48 * 32,), jnp.int32),
            "kv_layout": base.KVLayout.HEAD_ALONG_SUBLANE,
        },
    )
    decode_configs = op_pallas._get_autotuning_configs(decode_ba)
    self.assertLen(decode_configs, 40)
    self.assertEqual({c.prefill_bq_sz for c in decode_configs}, {64})

    # Single-seq short-context shape: max_seq_len=512 caps bkv to {256, 512}
    # (3 pairs) and num_seqs=1 caps decode_bs=1, prefill_bs=1 -> 9 configs.
    short_ba = op.BoundArguments(
        op_pallas,
        {
            "queries": jax.ShapeDtypeStruct((512, 16, 256), jnp.bfloat16),
            "kv_cache": jax.ShapeDtypeStruct(
                (2, 256, 1, 2, 256), jnp.float8_e4m3fn
            ),
            "kv_lens": jax.ShapeDtypeStruct((1,), jnp.int32),
            "page_indices": jax.ShapeDtypeStruct((2,), jnp.int32),
            "kv_layout": base.KVLayout.HEAD_ALONG_SUBLANE,
        },
    )
    short_configs = op_pallas._get_autotuning_configs(short_ba)
    self.assertLen(short_configs, 9)
    self.assertEqual({c.decode_bkv_sz for c in short_configs}, {256, 512})
    self.assertEqual({c.decode_batch_size for c in short_configs}, {1})
    self.assertEqual({c.prefill_batch_size for c in short_configs}, {1})

    # page_size=512 excludes bkv=256 (not divisible) for both layouts.
    for layout, cache_shape in (
        (base.KVLayout.HEAD_ALONG_SUBLANE, (768, 512, 1, 2, 256)),
        (base.KVLayout.SEQ_ALONG_LANE, (768, 1, 1, 256, 512)),
    ):
      aligned_ba = op.BoundArguments(
          op_pallas,
          {
              "queries": jax.ShapeDtypeStruct((48, 16, 256), jnp.bfloat16),
              "kv_cache": jax.ShapeDtypeStruct(cache_shape, jnp.float8_e4m3fn),
              "kv_lens": jax.ShapeDtypeStruct((48,), jnp.int32),
              "page_indices": jax.ShapeDtypeStruct((48 * 16,), jnp.int32),
              "kv_layout": layout,
          },
      )
      aligned_configs = op_pallas._get_autotuning_configs(aligned_ba)
      self.assertTrue(
          all(
              c.decode_bkv_sz is not None
              and c.prefill_bkv_sz is not None
              and c.decode_bkv_sz % 512 == 0
              and c.prefill_bkv_sz % 512 == 0
              for c in aligned_configs
          )
      )
      self.assertNotIn(256, {c.prefill_bkv_sz for c in aligned_configs})

  def test_autotuning_configs_decode_only_pins_prefill_fields(self):
    op_pallas = pallas_mosaic_tpu.PallasTpuBatchedRpa()
    ba = op.BoundArguments(
        op_pallas,
        {
            "queries": jax.ShapeDtypeStruct((48, 16, 256), jnp.bfloat16),
            "kv_cache": jax.ShapeDtypeStruct(
                (1536, 256, 1, 2, 256), jnp.float8_e4m3fn
            ),
            "kv_lens": jax.ShapeDtypeStruct((48,), jnp.int32),
            "page_indices": jax.ShapeDtypeStruct((48 * 32,), jnp.int32),
            "kv_layout": base.KVLayout.HEAD_ALONG_SUBLANE,
            "decode_only": True,
        },
    )
    configs = op_pallas._get_autotuning_configs(ba)
    # 4 decode_bkv_sz * 2 decode_batch_size = 8 configs; prefill fields pinned.
    self.assertLen(configs, 8)
    self.assertEqual({c.prefill_bq_sz for c in configs}, {64})
    self.assertEqual({c.prefill_bkv_sz for c in configs}, {256})
    self.assertEqual({c.prefill_batch_size for c in configs}, {1})
    self.assertEqual(
        {c.decode_bkv_sz for c in configs}, {256, 512, 1024, 2048}
    )
    self.assertEqual({c.decode_batch_size for c in configs}, {4, 8})


if __name__ == "__main__":
  absltest.main()
