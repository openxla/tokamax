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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.batched_rpa import api
from tokamax._src.ops.batched_rpa import arg_specs
from tokamax._src.ops.batched_rpa import base
from tokamax._src.ops.batched_rpa import pallas_mosaic_tpu
from tokamax._src.ops.batched_rpa import reference
from tokamax._src.ops.batched_rpa.kernel import configs

jax.config.parse_flags_with_absl()


@jax.jit
def _reference_run_fn(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  return reference.batched_ragged_paged_attention_reference(
      queries=queries,
      keys=keys,
      values=values,
      kv_cache=kv_cache,
      kv_lens=kv_lens,
      page_indices=page_indices,
      cu_q_lens=cu_q_lens,
      distribution=distribution,
  )


class BatchedRpaBaseTest(parameterized.TestCase):

  def test_base_matches_reference(self):
    total_q_tokens = 4
    max_num_seqs = 2
    seq_len = 16
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128
    pages_per_seq = 2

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
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    ref_out, ref_kv = reference.batched_ragged_paged_attention_reference(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )

    op = base.BatchedRpa()
    base_out, base_kv = op(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )

    self.assertEqual(ref_out.shape, base_out.shape)
    self.assertEqual(ref_kv.shape, base_kv.shape)
    self.assertTrue(jnp.allclose(ref_out, base_out, atol=0.1, rtol=0.1))

  def test_reference_jit_mixed_prefill_decode(self):
    total_q_tokens = 5
    max_num_seqs = 2
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128

    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )
    # Sequence 0: decode (q_len = 1, kv_len = 8)
    # Sequence 1: prefill (q_len = 4, kv_len = 4)
    kv_lens = jnp.array([8, 4], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 1, 5], dtype=jnp.int32)
    # distribution: 1 decode, 1 prefill (cumulative 2), 0 mixed (cumulative 2)
    distribution = jnp.array([1, 2, 2], dtype=jnp.int32)

    out, new_cache = _reference_run_fn(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
    self.assertEqual(out.shape, queries.shape)
    self.assertEqual(new_cache.shape, kv_cache.shape)

  def test_high_level_api_with_extended_kwargs(self):
    total_q_tokens = 4
    max_num_seqs = 2
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128

    k1, k2, k3 = jax.random.split(jax.random.key(2), 3)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    out, new_cache, lse = (  # pyrefly: ignore[bad-unpacking]
        api.batched_ragged_paged_attention(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            v_scale=1.0,
            decode_query_size=2,
            skip_kv_update=True,
            return_lse=True,
            implementation="reference",
        )
    )
    self.assertEqual(out.shape, queries.shape)
    self.assertEqual(new_cache.shape, kv_cache.shape)
    self.assertEqual(lse.shape, (total_q_tokens, num_q_heads))

    out_std, new_cache_std = (  # pyrefly: ignore[bad-unpacking]
        api.batched_ragged_paged_attention(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            v_scale=1.0,
            decode_query_size=2,
            skip_kv_update=True,
            return_lse=False,
            implementation="reference",
        )
    )
    self.assertEqual(out_std.shape, queries.shape)
    self.assertEqual(new_cache_std.shape, kv_cache.shape)

  def test_attention_sink_matches_expected(self):
    total_q_tokens = 4
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128

    k1, k2, k3, k4 = jax.random.split(jax.random.key(3), 4)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.float32
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    )
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.float32,
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)
    attention_sink = jax.random.normal(k4, (num_q_heads,), dtype=jnp.float32)

    out_no_sink, _, lse_no_sink = (  # pyrefly: ignore[bad-unpacking]
        api.batched_ragged_paged_attention(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            return_lse=True,
            implementation="reference",
        )
    )
    out_sink, _, lse_sink = (  # pyrefly: ignore[bad-unpacking]
        api.batched_ragged_paged_attention(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            attention_sink=attention_sink,
            return_lse=True,
            implementation="reference",
        )
    )

    expected_lse = jnp.logaddexp(lse_no_sink, attention_sink[None, :])
    expected_scale = jnp.exp(lse_no_sink - expected_lse)[:, :, None]
    self.assertTrue(jnp.allclose(lse_sink, expected_lse, atol=0.1, rtol=0.1))
    self.assertTrue(
        jnp.allclose(out_sink, out_no_sink * expected_scale, atol=0.1, rtol=0.1)
    )

  def test_reference_non_causal_attends_to_later_tokens(self):
    # Non-causal attention (e.g. DFlash draft blocks): each query attends to
    # every KV position of its own sequence, including later new tokens.
    seq_len = 4
    num_seqs = 2
    total_q_tokens = seq_len * num_seqs
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    head_dim_aligned = 128

    k1, k2, k3 = jax.random.split(jax.random.key(4), 3)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.float32
    )
    keys = jax.random.normal(
        k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    )
    values = jax.random.normal(
        k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    )
    kwargs = dict(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=jnp.zeros(
            (num_seqs, page_size, num_kv_heads, 2, head_dim_aligned),
            dtype=jnp.float32,
        ),
        kv_lens=jnp.full((num_seqs,), seq_len, dtype=jnp.int32),
        page_indices=jnp.arange(num_seqs, dtype=jnp.int32),
        cu_q_lens=jnp.arange(0, total_q_tokens + 1, seq_len, dtype=jnp.int32),
        distribution=jnp.array([0, 0, num_seqs], dtype=jnp.int32),
    )
    # Exact float32 matmuls, so the comparison holds on TPU as well as CPU.
    with jax.default_matmul_precision("float32"):
      out, _ = (  # pyrefly: ignore[bad-unpacking]
          api.batched_ragged_paged_attention(
              **kwargs, use_causal_mask=False, implementation="reference"
          )
      )
      causal_out, _ = (  # pyrefly: ignore[bad-unpacking]
          api.batched_ragged_paged_attention(
              **kwargs, implementation="reference"
          )
      )

      group = num_q_heads // num_kv_heads
      for s in range(num_seqs):
        tokens = slice(s * seq_len, (s + 1) * seq_len)
        k = jnp.repeat(keys[tokens], group, axis=1)
        v = jnp.repeat(values[tokens], group, axis=1)
        probs = jax.nn.softmax(
            jnp.einsum("qhd,khd->hqk", queries[tokens], k), axis=-1
        )
        expected = jnp.einsum("hqk,khd->qhd", probs, v)
        self.assertTrue(
            jnp.allclose(out[tokens], expected, atol=1e-4, rtol=1e-4),
            msg=f"max abs error {jnp.max(jnp.abs(out[tokens] - expected))}",
        )
        # With the causal mask, a sequence's first query sees only its own key.
        self.assertFalse(
            jnp.allclose(causal_out[tokens][0], expected[0], atol=1e-2)
        )

  def test_quantize_p_bf16_close_to_unquantized(self):
    total_q_tokens = 4
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128

    key1, key2, key3 = jax.random.split(jax.random.key(4), 3)
    queries = jax.random.normal(
        key1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jax.random.normal(
        key2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    values = jax.random.normal(
        key3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.bfloat16,
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    out_unquant, _, lse_unquant = (
        reference.batched_ragged_paged_attention_reference(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            quantize_p=False,
            return_lse=True,
        )
    )
    out_quant, _, lse_quant = (
        reference.batched_ragged_paged_attention_reference(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            quantize_p=True,
            return_lse=True,
        )
    )
    self.assertTrue(jnp.allclose(lse_quant, lse_unquant, atol=1e-2, rtol=1e-2))
    self.assertTrue(jnp.allclose(out_quant, out_unquant, atol=0.2, rtol=0.2))

  def test_bind_int8_kv_head_dim_matches(self):
    total_q_tokens = 4
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    op = base.BatchedRpa()
    queries = jnp.zeros(
        (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jnp.zeros((total_q_tokens, num_kv_heads, head_dim), dtype=jnp.int8)
    values = jnp.zeros((total_q_tokens, num_kv_heads, head_dim), dtype=jnp.int8)
    kv_cache = jnp.zeros((4, 8, num_kv_heads, 2, 128), dtype=jnp.int8)
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    bound = op.bind(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )
    self.assertEqual(bound.arguments["keys"].dtype, jnp.int8)

  def test_bind_packed_uint8_kv_head_dim_halved(self):
    total_q_tokens = 4
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    kv_head_dim = head_dim // 2
    op = base.BatchedRpa()
    queries = jnp.zeros(
        (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    keys = jnp.zeros(
        (total_q_tokens, num_kv_heads, kv_head_dim), dtype=jnp.uint8
    )
    values = jnp.zeros(
        (total_q_tokens, num_kv_heads, kv_head_dim), dtype=jnp.uint8
    )
    kv_cache = jnp.zeros((4, 8, num_kv_heads, 2, 128), dtype=jnp.uint8)
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    bound = op.bind(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )
    self.assertEqual(bound.arguments["keys"].shape[-1], kv_head_dim)

  def test_bind_mismatched_kv_head_dim_raises(self):
    total_q_tokens = 4
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    op = base.BatchedRpa()
    queries = jnp.zeros(
        (total_q_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_cache = jnp.zeros((4, 8, num_kv_heads, 2, 128), dtype=jnp.bfloat16)
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    with self.assertRaises(ValueError):
      op.bind(
          queries=queries,
          keys=jnp.zeros(
              (total_q_tokens, num_kv_heads, 32), dtype=jnp.bfloat16
          ),
          values=jnp.zeros(
              (total_q_tokens, num_kv_heads, 32), dtype=jnp.bfloat16
          ),
          kv_cache=kv_cache,
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
      )

    with self.assertRaises(ValueError):
      op.bind(
          queries=queries,
          keys=jnp.zeros((total_q_tokens, num_kv_heads, 30), dtype=jnp.uint8),
          values=jnp.zeros((total_q_tokens, num_kv_heads, 30), dtype=jnp.uint8),
          kv_cache=kv_cache,
          kv_lens=kv_lens,
          page_indices=page_indices,
          cu_q_lens=cu_q_lens,
          distribution=distribution,
      )

  def test_quantize_p_with_v_scale(self):
    total_q_tokens = 4
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    total_pages = 8
    head_dim_aligned = 128

    key1, key2, key3 = jax.random.split(jax.random.key(10), 3)
    queries = jax.random.normal(
        key1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.float32
    )
    keys = jax.random.normal(
        key2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    ).astype(jnp.float8_e4m3fn)
    values = jax.random.normal(
        key3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
    ).astype(jnp.float8_e4m3fn)
    kv_cache = jnp.zeros(
        (total_pages, page_size, num_kv_heads, 2, head_dim_aligned),
        dtype=jnp.float8_e4m3fn,
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    out_unquant, _ = reference.batched_ragged_paged_attention_reference(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        v_scale=0.5,
        quantize_p=False,
    )
    out_quant, _ = reference.batched_ragged_paged_attention_reference(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        v_scale=0.5,
        quantize_p=True,
    )
    self.assertEqual(out_quant.shape, queries.shape)
    self.assertTrue(jnp.all(jnp.isfinite(out_quant)))
    self.assertTrue(jnp.allclose(out_quant, out_unquant, atol=1.0, rtol=1.0))

  def test_folded_fp8_kv_cache_head_along_sublane(self):
    total_q_tokens = 4
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 256
    total_pages = 4
    kv_packing = 4
    fold = configs.num_lane_folds_in_head_dim(
        head_dim,
        jnp.dtype(jnp.float8_e4m3fn),
        configs.KVLayout.HEAD_ALONG_SUBLANE,
        128,
    )
    self.assertEqual(fold, 2)

    key1, key2, key3, key4 = jax.random.split(jax.random.key(21), 4)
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
    kv_cache_unfolded = (
        jax.random.normal(
            key4,
            (
                total_pages,
                page_size,
                (num_kv_heads * 2) // kv_packing,
                kv_packing,
                head_dim,
            ),
            dtype=jnp.float32,
        )
        * 0.25
    ).astype(jnp.float8_e4m3fn)
    kv_cache_folded = (
        kv_cache_unfolded.reshape(
            total_pages, page_size, num_kv_heads * 2, fold, head_dim // fold
        )
        .transpose(0, 1, 3, 2, 4)
        .reshape(
            total_pages,
            page_size,
            (num_kv_heads * 2 * fold) // kv_packing,
            kv_packing,
            head_dim // fold,
        )
    )
    kv_lens = jnp.array([8, 8], dtype=jnp.int32)
    page_indices = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    op = base.BatchedRpa()
    out_unfolded, cache_unfolded = op(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache_unfolded,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )
    out_folded, cache_folded = op(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache_folded,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )

    self.assertEqual(cache_folded.shape, kv_cache_folded.shape)
    self.assertTrue(
        jnp.array_equal(
            out_folded.astype(jnp.float32), out_unfolded.astype(jnp.float32)
        )
    )
    expected_folded = (
        cache_unfolded.reshape(
            total_pages, page_size, num_kv_heads * 2, fold, head_dim // fold
        )
        .transpose(0, 1, 3, 2, 4)
        .reshape(kv_cache_folded.shape)
    )
    self.assertTrue(
        jnp.array_equal(
            cache_folded.astype(jnp.float32),
            expected_folded.astype(jnp.float32),
        )
    )

    out_skip, cache_skip = op(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache_folded,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        skip_kv_update=True,
        kv_layout=base.KVLayout.HEAD_ALONG_SUBLANE,
    )
    self.assertEqual(cache_skip.shape, kv_cache_folded.shape)
    self.assertTrue(
        jnp.array_equal(
            cache_skip.astype(jnp.float32), kv_cache_folded.astype(jnp.float32)
        )
    )
    self.assertTrue(jnp.all(jnp.isfinite(out_skip)))

  def test_quantize_p_fp8_preserves_small_weights_with_sink(self):
    # Sink logit +7.0 puts token probs at exp(-7) = 9.1e-4, below unscaled E4M3
    # min subnormal (1.95e-3) but normal under 256x scaling.
    common = dict(
        queries=jnp.zeros((4, 4, 64), dtype=jnp.bfloat16),
        keys=jnp.zeros((4, 2, 64), dtype=jnp.float8_e4m3fn),
        values=jnp.ones((4, 2, 64), dtype=jnp.float8_e4m3fn),
        kv_cache=jnp.zeros((8, 8, 2, 2, 128), dtype=jnp.float8_e4m3fn),
        kv_lens=jnp.array([2, 2], dtype=jnp.int32),
        page_indices=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        cu_q_lens=jnp.array([0, 2, 4], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
        attention_sink=jnp.full((4,), 7.0, dtype=jnp.float32),
        out_dtype=jnp.float32,
    )
    out_unquant, _ = reference.batched_ragged_paged_attention_reference(
        **common, quantize_p=False
    )
    out_quant, _ = reference.batched_ragged_paged_attention_reference(
        **common, quantize_p=True
    )
    self.assertTrue(jnp.all(out_quant > 0.0))
    self.assertTrue(jnp.allclose(out_quant, out_unquant, rtol=0.1, atol=1e-4))

  @parameterized.named_parameters(
      dict(
          testcase_name="non_floating",
          dtype_q=jnp.bfloat16,
          dtype_out=jnp.bfloat16,
          dtype_softmax_acc=jnp.int32,
          error_regex="floating-point",
      ),
      dict(
          testcase_name="narrower_than_q",
          dtype_q=jnp.float32,
          dtype_out=jnp.bfloat16,
          dtype_softmax_acc=jnp.bfloat16,
          error_regex="at least as wide",
      ),
      dict(
          testcase_name="narrower_than_out",
          dtype_q=jnp.bfloat16,
          dtype_out=jnp.float32,
          dtype_softmax_acc=jnp.bfloat16,
          error_regex="at least as wide",
      ),
      dict(
          testcase_name="fp16_with_bf16_out",
          dtype_q=jnp.bfloat16,
          dtype_out=jnp.bfloat16,
          dtype_softmax_acc=jnp.float16,
          error_regex="represent all values",
      ),
  )
  def test_layout_config_rejects_invalid_softmax_acc_dtype(
      self, dtype_q, dtype_out, dtype_softmax_acc, error_regex
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      configs.LayoutConfig(
          num_q_heads=4,
          num_kv_heads=1,
          head_dim=64,
          page_size=16,
          dtype_q=jnp.dtype(dtype_q),
          dtype_kv=jnp.dtype(jnp.bfloat16),
          dtype_out=jnp.dtype(dtype_out),
          _dtype_softmax_acc=jnp.dtype(dtype_softmax_acc),
      )

  def test_autotuning_cache_key_canonicalizes_sm_scale(self):
    rpa_op = base.BatchedRpa()
    dummy_q = jnp.zeros((4, 4, 64), dtype=jnp.bfloat16)
    dummy_kv = jnp.zeros((4, 2, 64), dtype=jnp.bfloat16)
    dummy_cache = jnp.zeros((8, 8, 2, 2, 128), dtype=jnp.bfloat16)
    args = (
        dummy_q,
        dummy_kv,
        dummy_kv,
        dummy_cache,
        jnp.array([4], dtype=jnp.int32),
        jnp.array([0], dtype=jnp.int32),
        jnp.array([0, 4], dtype=jnp.int32),
        jnp.array([0, 1, 1], dtype=jnp.int32),
    )
    ba1 = rpa_op.bind(*args, sm_scale=0.5)
    ba2 = rpa_op.bind(*args, sm_scale=base.SM_SCALE)
    key1 = ba1.autotuning_cache_key
    key2 = ba2.autotuning_cache_key
    self.assertEqual(key1, key2)
    self.assertEqual(key1["sm_scale"], base.SM_SCALE)
    self.assertEqual(ba1.arguments["sm_scale"], 0.5)

  @parameterized.named_parameters(
      (spec.full_name, spec) for spec in arg_specs.ARG_SPECS
  )
  def test_arg_specs_bind_cache_key_sm_scale(self, spec):
    self.assertEqual(spec.args["sm_scale"], base.SM_SCALE)

  def _make_minimal_api_kwargs(self):
    k1, k2, k3 = jax.random.split(jax.random.key(42), 3)
    return dict(
        queries=jax.random.normal(k1, (4, 4, 64), dtype=jnp.bfloat16),
        keys=jax.random.normal(k2, (4, 2, 64), dtype=jnp.bfloat16),
        values=jax.random.normal(k3, (4, 2, 64), dtype=jnp.bfloat16),
        kv_cache=jnp.zeros((8, 8, 2, 2, 128), dtype=jnp.bfloat16),
        kv_lens=jnp.array([8, 8], dtype=jnp.int32),
        page_indices=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        cu_q_lens=jnp.array([0, 2, 4], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
    )

  def test_api_default_falls_back_on_not_implemented(self):
    kwargs = self._make_minimal_api_kwargs()
    expected_out = api.batched_ragged_paged_attention(
        **kwargs, implementation="reference"
    )[0]

    unsupported = mock.Mock(
        side_effect=NotImplementedError("unsupported device")
    )

    with (
        mock.patch.object(
            api,
            "IMPLEMENTATIONS",
            immutabledict.immutabledict(
                mosaic_tpu=unsupported,
                reference=api.IMPLEMENTATIONS["reference"],
            ),
        ),
        mock.patch.object(
            api, "_DEFAULT_IMPLEMENTATIONS", ("mosaic_tpu", "reference")
        ),
    ):
      out = api.batched_ragged_paged_attention(**kwargs, implementation=None)[0]
      with self.assertRaisesRegex(
          ExceptionGroup, "all implementations failed"
      ) as cm:
        api.batched_ragged_paged_attention(
            **kwargs, use_per_token_scale=True, implementation=None
        )

    self.assertEqual(unsupported.call_count, 2)
    self.assertLen(cm.exception.exceptions, 2)
    self.assertTrue(jnp.array_equal(out, expected_out))

  def test_api_default_unmocked(self):
    kwargs = self._make_minimal_api_kwargs()
    mosaic_impl = api.IMPLEMENTATIONS["mosaic_tpu"]
    self.assertIsInstance(mosaic_impl, pallas_mosaic_tpu.PallasTpuBatchedRpa)
    expected_out = api.batched_ragged_paged_attention(
        **kwargs, implementation="reference"
    )[0]
    out = api.batched_ragged_paged_attention(**kwargs, implementation=None)[0]
    if mosaic_impl.supported_on(jax.devices()[0]):
      # Fresh kwargs because `mosaic_tpu` donates `kv_cache`.
      mosaic_out = api.batched_ragged_paged_attention(
          **self._make_minimal_api_kwargs(), implementation="mosaic_tpu"
      )[0]
      self.assertTrue(jnp.allclose(out, expected_out, atol=0.15, rtol=0.15))
      self.assertTrue(jnp.array_equal(out, mosaic_out))
    else:
      with self.assertRaises(NotImplementedError):
        api.batched_ragged_paged_attention(
            **kwargs, implementation="mosaic_tpu"
        )
      self.assertTrue(jnp.array_equal(out, expected_out))

  def test_api_sequence_callable_and_errors(self):
    kwargs = self._make_minimal_api_kwargs()
    expected_out = api.batched_ragged_paged_attention(
        **kwargs, implementation=base.BatchedRpa()
    )[0]

    def _fail(**_):
      raise NotImplementedError("nope")

    out = api.batched_ragged_paged_attention(
        **kwargs, implementation=(_fail, "reference")
    )[0]
    self.assertTrue(jnp.array_equal(out, expected_out))

    with self.assertRaisesRegex(ValueError, "Unknown implementation: unknown"):
      api.batched_ragged_paged_attention(
          **kwargs,
          # pyrefly: ignore[bad-argument-type] - intentionally invalid name.
          implementation="unknown",
      )
    with self.assertRaisesRegex(ValueError, "Unknown implementation: unknown"):
      api.batched_ragged_paged_attention(
          **kwargs,
          # pyrefly: ignore[bad-argument-type] - intentionally invalid name.
          implementation=("unknown", "reference"),
      )
    with self.assertRaisesRegex(ValueError, "must not be an empty sequence"):
      api.batched_ragged_paged_attention(**kwargs, implementation=())
    with self.assertRaisesRegex(NotImplementedError, "nope"):
      api.batched_ragged_paged_attention(**kwargs, implementation=_fail)
    with self.assertRaisesRegex(NotImplementedError, "nope"):
      api.batched_ragged_paged_attention(**kwargs, implementation=(_fail,))
    with self.assertRaisesRegex(
        ExceptionGroup, "all implementations failed"
    ) as cm:
      api.batched_ragged_paged_attention(
          **kwargs, implementation=(_fail, _fail)
      )
    self.assertLen(cm.exception.exceptions, 2)

  def test_reference_rejects_unsupported_options_and_honors_mask_value(self):
    kwargs = self._make_minimal_api_kwargs()
    with self.assertRaisesRegex(
        NotImplementedError, "Non-causal attention does not support sliding"
    ):
      api.batched_ragged_paged_attention(
          **kwargs,
          use_causal_mask=False,
          sliding_window=4,
          implementation="reference",
      )
    with self.assertRaisesRegex(NotImplementedError, "Context Parallel"):
      api.batched_ragged_paged_attention(
          **kwargs, cp_group_size=2, implementation="reference"
      )
    with self.assertRaisesRegex(NotImplementedError, "Context Parallel"):
      jax.jit(
          lambda rank: api.batched_ragged_paged_attention(
              **kwargs, cp_rank=rank, implementation="reference"
          )
      )(jnp.int32(0))
    with self.assertRaisesRegex(NotImplementedError, "Context Parallel"):
      api.batched_ragged_paged_attention(
          **kwargs,
          attention_scope=configs.AttentionScope.CACHE_ONLY,
          implementation="reference",
      )
    with self.assertRaisesRegex(NotImplementedError, "kv_layout"):
      api.batched_ragged_paged_attention(
          **kwargs,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
          implementation="reference",
      )
    uint8_kwargs = self._make_minimal_api_kwargs()
    uint8_kwargs["keys"] = jnp.zeros((4, 2, 32), dtype=jnp.uint8)
    uint8_kwargs["values"] = jnp.zeros((4, 2, 32), dtype=jnp.uint8)
    uint8_kwargs["kv_cache"] = jnp.zeros((8, 8, 2, 2, 128), dtype=jnp.uint8)
    with self.assertRaisesRegex(NotImplementedError, "Packed uint8 KV"):
      api.batched_ragged_paged_attention(
          **uint8_kwargs, implementation="reference"
      )

    out_default = api.batched_ragged_paged_attention(
        **kwargs, implementation="reference"
    )[0]
    out_full_str = api.batched_ragged_paged_attention(
        **kwargs, attention_scope="full", implementation="reference"
    )[0]
    self.assertTrue(jnp.array_equal(out_default, out_full_str))

    # With a finite mask_value (0.0), masked positions contribute to softmax
    # unlike the default -1e30 mask.
    out_zero_mask = api.batched_ragged_paged_attention(
        **kwargs, mask_value=0.0, implementation="reference"
    )[0]
    self.assertTrue(jnp.all(jnp.isfinite(out_zero_mask)))
    self.assertFalse(jnp.allclose(out_default, out_zero_mask, atol=1e-3))

  def test_reference_static_scales_match_multiplicative_dequantization(self):
    seq_len = 4
    num_seqs = 2
    total_q_tokens = seq_len * num_seqs
    page_size = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 64
    head_dim_aligned = 128
    kv_dtype = jnp.float8_e4m3fn
    q_scale, k_scale, v_scale = 0.5, 4.0, 0.25
    sm_scale = 0.125

    k1, k2, k3 = jax.random.split(jax.random.key(99), 3)
    queries = jax.random.normal(
        k1, (total_q_tokens, num_q_heads, head_dim), dtype=jnp.float32
    )
    queries = queries.at[0, 0, 0].set(jnp.float32(500.0))
    keys = (
        jax.random.normal(
            k2, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
        )
        * 0.5
    ).astype(kv_dtype)
    values = (
        jax.random.normal(
            k3, (total_q_tokens, num_kv_heads, head_dim), dtype=jnp.float32
        )
        * 0.5
    ).astype(kv_dtype)
    kwargs = dict(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=jnp.zeros(
            (num_seqs, page_size, num_kv_heads, 2, head_dim_aligned),
            dtype=kv_dtype,
        ),
        kv_lens=jnp.full((num_seqs,), seq_len, dtype=jnp.int32),
        page_indices=jnp.arange(num_seqs, dtype=jnp.int32),
        cu_q_lens=jnp.arange(0, total_q_tokens + 1, seq_len, dtype=jnp.int32),
        distribution=jnp.array([0, 0, num_seqs], dtype=jnp.int32),
        sm_scale=sm_scale,
    )

    with jax.default_matmul_precision("float32"):
      out, _ = (  # pyrefly: ignore[bad-unpacking]
          api.batched_ragged_paged_attention(
              **kwargs,
              q_scale=q_scale,
              k_scale=k_scale,
              v_scale=v_scale,
              implementation="reference",
          )
      )
      out_unscaled_v, _ = (  # pyrefly: ignore[bad-unpacking]
          api.batched_ragged_paged_attention(
              **kwargs,
              q_scale=q_scale,
              k_scale=k_scale,
              implementation="reference",
          )
      )

      finfo = jnp.finfo(kv_dtype)
      q_quant = (
          jnp.clip(
              queries / q_scale, min=float(finfo.min), max=float(finfo.max)
          )
          .astype(kv_dtype)
          .astype(jnp.float32)
      )
      group = num_q_heads // num_kv_heads
      causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
      for s in range(num_seqs):
        tokens = slice(s * seq_len, (s + 1) * seq_len)
        k = jnp.repeat(keys[tokens].astype(jnp.float32), group, axis=1)
        v = jnp.repeat(values[tokens].astype(jnp.float32), group, axis=1)
        scores = (
            jnp.einsum("qhd,khd->hqk", q_quant[tokens], k)
            * sm_scale
            * q_scale
            * k_scale
        )
        scores = jnp.where(causal[None, :, :], scores, -1e30)
        probs = jax.nn.softmax(scores, axis=-1)
        expected = jnp.einsum("hqk,khd->qhd", probs, v) * v_scale
        self.assertTrue(
            jnp.allclose(out[tokens], expected, atol=1e-4, rtol=1e-4),
            msg=f"max abs error {jnp.max(jnp.abs(out[tokens] - expected))}",
        )
      self.assertTrue(
          jnp.allclose(out, out_unscaled_v * v_scale, atol=1e-5, rtol=1e-5)
      )

  def test_use_mxu_k_scale_config(self):
    block = configs.BlockSizes(
        bq_sz=16, bq_c_sz=16, bkv_sz=256, batch_size=1
    )

    def _make_cfgs(
        *,
        dtype_kv=jnp.float8_e4m3fn,
        per_token_scale=True,
        per_token_scale_dtype=jnp.float8_e8m0fnu,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        head_dim=128,
    ):
      model = configs.ModelConfigs(
          num_q_heads=16,
          num_kv_heads=2,
          head_dim=head_dim,
          mask_value=-1e30,
      )
      serve = configs.ServingConfigs(
          num_seqs=1,
          page_size=128,
          total_q_tokens=16,
          num_page_indices=2,
          dtype_q=jnp.dtype(jnp.bfloat16),
          dtype_kv=jnp.dtype(dtype_kv),
          dtype_out=jnp.dtype(jnp.bfloat16),
          per_token_scale=per_token_scale,
          per_token_scale_dtype=(
              None
              if per_token_scale_dtype is None
              else jnp.dtype(per_token_scale_dtype)
          ),
          kv_layout=kv_layout,
      )
      return configs.RpaConfigs(
          block=block,
          model=model,
          serve=serve,
          mode=configs.RpaCase.MIXED,
          vmem_limit_bytes=64 * 1024 * 1024,
      )

    def _check(cfgs_obj, *, num_sublanes=16) -> bool:
      layout = configs.LayoutConfig.from_configs(
          cfgs_obj.model, cfgs_obj.serve, num_lanes=128, num_sublanes=num_sublanes
      )
      with mock.patch.object(
          configs.RpaConfigs,
          "layout",
          new_callable=mock.PropertyMock,
          return_value=layout,
      ):
        return cfgs_obj.use_mxu_k_scale

    avail = block_scaled.is_available()
    self.assertEqual(_check(_make_cfgs(), num_sublanes=16), avail)
    self.assertEqual(
        _check(_make_cfgs(dtype_kv=jnp.uint8), num_sublanes=16), avail
    )
    self.assertFalse(_check(_make_cfgs(), num_sublanes=8))
    self.assertFalse(
        _check(_make_cfgs(per_token_scale_dtype=jnp.bfloat16), num_sublanes=16)
    )
    self.assertFalse(
        _check(_make_cfgs(per_token_scale=False), num_sublanes=16)
    )
    self.assertFalse(_check(_make_cfgs(head_dim=64), num_sublanes=16))


if __name__ == "__main__":
  absltest.main()
