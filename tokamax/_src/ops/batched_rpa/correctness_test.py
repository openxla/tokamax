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
"""Correctness tests for batched ragged paged attention."""

# This test is adapted from RPAv3
# (experimental/users/jevinjiang/ullm/tests/ragged_paged_attention_v3_test.py).

import os
from typing import Any

_LIBTPU_FLAG = "--xla_tpu_use_dynamic_smem_negotiation=true"
if _LIBTPU_FLAG not in os.environ.get("LIBTPU_INIT_ARGS", ""):
  os.environ["LIBTPU_INIT_ARGS"] = (
      os.environ.get("LIBTPU_INIT_ARGS", "") + f" {_LIBTPU_FLAG}"
  ).strip()

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import dtypes
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src import test_utils as jtu
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import utils
from tokamax._src.ops.batched_rpa.kernel import wrapper

jax.config.parse_flags_with_absl()


@jax.jit
def _assert_cache_equal(actual: jax.Array, expected: jax.Array) -> jax.Array:
  return jnp.all(jnp.logical_or(jnp.isnan(expected), actual == expected))


def cdiv(a, b):
  return (a + b - 1) // b


def merge_kv(
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
):
  assert k.shape == v.shape
  assert k.dtype == v.dtype
  max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
  kv_packing = utils.get_dtype_packing(k.dtype)
  actual_num_kv_heads_x2 = actual_num_kv_heads * 2
  num_kv_heads_x2 = utils.align_to(actual_num_kv_heads_x2, kv_packing)

  head_dim = utils.align_to(actual_head_dim, 128)
  kv = jnp.pad(
      jnp.concat([k, v], axis=-1).reshape(
          max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
      ),
      (
          (0, 0),
          (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
          (0, head_dim - actual_head_dim),
      ),
      constant_values=0,
  ).reshape(
      max_num_tokens,
      num_kv_heads_x2 // kv_packing,
      kv_packing,
      head_dim,
  )
  return kv


def ref_ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    kv_cache: jax.Array,
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing,
    #  head_dim]
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    attention_sink: jax.Array | None = None,  # f32[actual_num_q_heads]
    *,
    use_causal_mask: bool = True,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    return_lse: bool = False,
):
  if out_dtype is None:
    out_dtype = jnp.float32 if queries.dtype == jnp.float32 else jnp.bfloat16

  if mask_value is None:
    # We do not set to -inf directly because (-inf) - (-inf) is nan.
    mask_value = -float(jnp.finfo(out_dtype).max)

  actual_head_dim = queries.shape[2]
  actual_num_q_heads = queries.shape[1]
  actual_num_kv_heads = keys.shape[1]
  merged_kv = merge_kv(keys, values)
  assert merged_kv.shape[-3:] == kv_cache.shape[-3:]

  _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim = (
      kv_cache.shape
  )
  num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
  assert num_kv_heads_x2 % 2 == 0
  assert actual_num_q_heads % actual_num_kv_heads == 0
  assert head_dim % 128 == 0
  assert utils.get_dtype_packing(kv_cache.dtype) == kv_packing
  assert num_kv_heads_x2 == utils.align_to(actual_num_kv_heads * 2, kv_packing)
  actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
  max_num_seqs = kv_lens.shape[0]
  num_page_indices = page_indices.shape[0]
  assert num_page_indices % max_num_seqs == 0
  pages_per_seq = num_page_indices // max_num_seqs
  outputs = []
  lses = []

  for i in range(distribution[-1]):
    q_start = cu_q_lens[i]
    q_end = cu_q_lens[i + 1]
    q_len = q_end - q_start

    kv_len = kv_lens[i]
    indices_start = i * pages_per_seq
    indices_end = indices_start + cdiv(kv_len, page_size)
    indices = page_indices[indices_start:indices_end]
    q = queries[q_start:q_end, :, :actual_head_dim]

    # Update the kv cache.
    assert kv_len - q_len >= 0
    gathered_kv = kv_cache[indices]
    gathered_shape = gathered_kv.shape
    gathered_kv = gathered_kv.reshape(-1, *gathered_shape[-3:])
    gathered_kv = gathered_kv.at[kv_len - q_len : kv_len].set(
        merged_kv[q_start:q_end]
    )
    kv_cache = kv_cache.at[indices].set(gathered_kv.reshape(gathered_shape))

    kv = gathered_kv.reshape(-1, num_kv_heads_x2, head_dim)[
        :, : actual_num_kv_heads * 2, :
    ].reshape(-1, actual_num_kv_heads, head_dim * 2)
    k = kv[:kv_len, :, :head_dim][:, :, :actual_head_dim]
    v = kv[:kv_len, :, head_dim:][:, :, :actual_head_dim]
    k = jnp.repeat(k, actual_num_q_heads_per_kv_head, axis=1)
    v = jnp.repeat(v, actual_num_q_heads_per_kv_head, axis=1)

    if q_scale is not None:
      q = q / q_scale
      if jnp.issubdtype(k.dtype, jnp.floating):
        dtype_info = jnp.finfo(k.dtype)
        minval = float(dtype_info.min)
        maxval = float(dtype_info.max)
        q = jnp.clip(q, min=minval, max=maxval)
      q = q.astype(k.dtype)

    attn = jnp.einsum(
        "qhd,khd->hqk", q, k, preferred_element_type=jnp.float32
    ).astype(out_dtype)
    attn *= sm_scale
    if k_scale is not None:
      attn *= k_scale
    if q_scale is not None:
      attn *= q_scale
    if soft_cap is not None:
      attn = soft_cap * jnp.tanh(attn / soft_cap)

    if use_causal_mask:
      q_span = (kv_len - q_len) + jax.lax.broadcasted_iota(
          jnp.int32, attn.shape, 1
      )
      kv_span = jax.lax.broadcasted_iota(jnp.int32, attn.shape, 2)
      mask = q_span >= kv_span
      if sliding_window is not None:
        mask = jnp.logical_and(mask, q_span < kv_span + sliding_window)
      attn = jnp.where(mask, attn, mask_value)

    if attention_sink is not None:
      sink = attention_sink.astype(attn.dtype).reshape(-1, 1, 1)
      sink = jnp.broadcast_to(sink, (attn.shape[0], attn.shape[1], 1))
      attn = jnp.concat([sink, attn], axis=2)
      if return_lse:
        lses.append(jax.nn.logsumexp(attn, axis=-1).T)
      attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)
      attn = attn[..., 1:]
    else:
      if return_lse:
        lses.append(jax.nn.logsumexp(attn, axis=-1).T)
      attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)

    out = jnp.einsum("hqk,khd->qhd", attn, v).astype(out_dtype)
    if v_scale is not None:
      out *= v_scale

    outputs.append(out)

  result = jnp.concatenate(outputs, axis=0)
  if return_lse:
    return result, kv_cache, jnp.concatenate(lses, axis=0)
  return result, kv_cache


def _fold_raw_kv_for_rpa(
    kv_raw: jax.Array,
    num_kv_heads: int,
    head_dim: int,
) -> jax.Array:
  """Packs `[pages, page_size, H_kv, 2 * D]` raw KV into folded cache layout."""
  num_pages, page_size, _, _ = kv_raw.shape
  kv_packing = utils.get_dtype_packing(kv_raw.dtype)
  num_kv_x2_aligned = utils.align_to(num_kv_heads * 2, kv_packing)
  kv_padded = jnp.pad(
      kv_raw.reshape(num_pages, page_size, num_kv_heads * 2, head_dim),
      ((0, 0), (0, 0), (0, num_kv_x2_aligned - num_kv_heads * 2), (0, 0)),
  ).reshape(
      num_pages,
      page_size,
      num_kv_x2_aligned // kv_packing,
      kv_packing,
      head_dim,
  )
  return wrapper.fold_kv_cache_head_dim(kv_padded, num_kv_heads, head_dim)


def _page_bitmask_reference_attention(
    q_raw: jax.Array,
    kv_raw: jax.Array,
    page_table: np.ndarray,
    cu_q_lens: jax.Array,
    kv_lens: list[int],
    pm_table: np.ndarray,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    pages_per_seq: int,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
  """Returns float32 `(out, lse)` references for page-bitmasked sequences."""
  ref_outs = []
  ref_lses = []
  q_per_kv = num_q_heads // num_kv_heads
  pm_bits = pm_table.view(np.uint32)
  for s, kvl in enumerate(kv_lens):
    qs, qe = int(cu_q_lens[s]), int(cu_q_lens[s + 1])
    ql = qe - qs
    phys = page_table[
        s * pages_per_seq : s * pages_per_seq + cdiv(kvl, page_size)
    ]
    kv_s = kv_raw[phys].reshape(-1, num_kv_heads, 2 * head_dim)[:kvl]
    k_s = jnp.repeat(kv_s[:, :, :head_dim].astype(jnp.float32), q_per_kv, 1)
    v_s = jnp.repeat(kv_s[:, :, head_dim:].astype(jnp.float32), q_per_kv, 1)
    q_s = q_raw[qs:qe].astype(jnp.float32)
    scores = jnp.einsum("qhd,khd->hqk", q_s, k_s) * sm_scale
    # Query `t` sits at KV position `kv_len - q_len + t` and also needs bit `t`
    # of the page word.
    q_idx = np.arange(ql)[:, None]
    pos = np.arange(kvl)[None, :]
    page_words = pm_bits[s, pos // page_size]
    mask = (pos <= kvl - ql + q_idx) & (
        ((page_words >> q_idx.astype(np.uint32)) & 1) == 1
    )
    mask_arr = jnp.asarray(mask)[None, :, :]
    has_any = mask_arr.any(axis=-1, keepdims=True)
    scores = jnp.where(mask_arr, scores, -jnp.inf)
    safe_scores = jnp.where(has_any, scores, 0.0)
    probs = jnp.where(has_any, jax.nn.softmax(safe_scores, axis=-1), 0.0)
    ref_outs.append(jnp.einsum("hqk,khd->qhd", probs, v_s))
    ref_lse = jnp.where(
        has_any[:, :, 0], jax.nn.logsumexp(safe_scores, axis=-1), -jnp.inf
    ).T
    ref_lses.append(ref_lse)
  return jnp.concatenate(ref_outs, axis=0), jnp.concatenate(ref_lses, axis=0)


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class RaggedPagedAttentionKernelTest(jtu.JaxTestCase):

  def _test_ragged_paged_attention(
      self,
      seq_lens,  # List[(q_len, kv_len)]
      num_heads,  # [num_q_heads, num_kv_heads]
      head_dim,
      page_size,
      q_dtype,
      kv_dtype,
      num_pages,
      *,
      bq_sz=64,
      bkv_sz=256,
      bq_csz=32,
      vmem_limit_bytes=64 * 1024 * 1024,
      max_num_batched_tokens=512,
      max_num_seq=8,
      sliding_window: int | None = None,
      soft_cap: float | None = None,
      q_scale: float | None = None,
      k_scale: float | None = None,
      v_scale: float | None = None,
      kv_layout: configs.KVLayout = configs.KVLayout.SEQ_ALONG_LANE,
      decode_query_size: int = 1,
      distribution: jax.Array | None = None,
      sm_scale: float = 1.0,
      nan_kv_seq_idx: int | None = None,
      attention_sink: jax.Array | None = None,  # f32[num_q_heads]
      use_causal_mask: bool = True,
      skip_kv_update: bool = False,
      auto_decode_block_sizes: bool = False,
      auto_prefill_block_sizes: bool = False,
      decode_only: bool = False,
  ):
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
      # Tokens live on the lane dim, so page_size must be a multiple of 128.
      page_size = utils.align_to(page_size, 128)
    bkv_sz = utils.align_to(bkv_sz, page_size)

    rng = np.random.default_rng(1234)

    def gen_random(shape, dtype):
      return jnp.array(rng.random(size=shape, dtype=np.float32)).astype(dtype)

    if not jtu.is_device_tpu_at_least(version=4):
      self.skipTest("Expect TPUv4+")
    cu_q_lens = [0]
    kv_lens = []
    for q_len, kv_len in seq_lens:
      assert q_len <= kv_len
      cu_q_lens.append(cu_q_lens[-1] + q_len)
      kv_lens.append(kv_len)

    max_num_batched_tokens = max(
        utils.align_to(cu_q_lens[-1], 128), max_num_batched_tokens
    )
    max_num_seq = max(utils.align_to(len(seq_lens), 8), max_num_seq)
    max_kv_len = max(kv_lens)
    pages_per_seq = cdiv(max_kv_len, page_size)
    num_q_heads, num_kv_heads = num_heads

    q = gen_random((max_num_batched_tokens, num_q_heads, head_dim), q_dtype)
    k = gen_random((max_num_batched_tokens, num_kv_heads, head_dim), kv_dtype)
    v = gen_random((max_num_batched_tokens, num_kv_heads, head_dim), kv_dtype)
    page_cnt = 0
    page_indices_list = []
    kv_pages_list = []
    seq_page_ranges = []
    kv_packing = utils.get_dtype_packing(kv_dtype)
    padded_head_dim = utils.align_to(head_dim, 128)
    num_kv_heads_x2 = utils.align_to(num_kv_heads * 2, kv_packing)
    for kv_len in kv_lens:
      kv = gen_random(
          (
              kv_len,
              num_kv_heads_x2 // kv_packing,
              kv_packing,
              padded_head_dim,
          ),
          kv_dtype,
      )
      kv = jnp.pad(
          kv,
          (
              (
                  0,
                  cdiv(kv_len, page_size) * page_size - kv_len,
              ),
              (0, 0),
              (0, 0),
              (0, 0),
          ),
          constant_values=jnp.nan,
      ).reshape(
          -1,
          page_size,
          num_kv_heads_x2 // kv_packing,
          kv_packing,
          padded_head_dim,
      )
      indices = page_cnt + jnp.arange(kv.shape[0], dtype=jnp.int32)
      indices = jnp.pad(
          indices,
          ((0, pages_per_seq - indices.shape[0]),),
          constant_values=jnp.nan,
      )
      page_indices_list.append(indices)
      seq_page_ranges.append((page_cnt, page_cnt + kv.shape[0]))
      page_cnt += kv.shape[0]
      kv_pages_list.append(kv)

    kv_cache = jnp.concatenate(kv_pages_list, axis=0)
    kv_cache = jnp.pad(
        kv_cache,
        ((0, num_pages - kv_cache.shape[0]), (0, 0), (0, 0), (0, 0), (0, 0)),
        constant_values=jnp.nan,
    )
    nan_rows = None
    if nan_kv_seq_idx is not None:
      # Fill this sequence's cached KV with NaN, so it attends to NaN.
      first, last = seq_page_ranges[nan_kv_seq_idx]
      kv_cache = kv_cache.at[first:last].set(jnp.nan)
      nan_rows = slice(cu_q_lens[nan_kv_seq_idx], cu_q_lens[nan_kv_seq_idx + 1])
    page_indices = jnp.stack(page_indices_list, axis=0)
    page_indices = jnp.pad(
        page_indices,
        ((0, max_num_seq - page_indices.shape[0]), (0, 0)),
        constant_values=jnp.nan,
    )
    page_indices = page_indices.reshape(-1)

    cu_q_lens = jnp.array(cu_q_lens, dtype=jnp.int32)
    cu_q_lens = jnp.pad(cu_q_lens, (0, max_num_seq + 1 - cu_q_lens.shape[0]))
    kv_lens = jnp.array(kv_lens, dtype=jnp.int32)
    kv_lens = jnp.pad(kv_lens, (0, max_num_seq - kv_lens.shape[0]))
    if distribution is None:
      distribution = jnp.array([0, 0, len(seq_lens)], dtype=jnp.int32)

    args = (
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        attention_sink,
    )

    kwargs = {
        "sm_scale": sm_scale,
        "sliding_window": sliding_window,
        "soft_cap": soft_cap,
        "q_scale": q_scale,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "use_causal_mask": use_causal_mask,
    }

    expected, expected_kv_cache = ref_ragged_paged_attention(
        *jax.tree.map(lambda x: x.copy(), args),
        **kwargs,
    )

    # With skip_kv_update the caller has already written this step's KV, so
    # the kernel reads it all from the reference's updated cache.
    rpa_kv_cache = expected_kv_cache if skip_kv_update else kv_cache
    # Poison this step's K/V so any new-KV fetch or writeback shows up as NaN.
    rpa_k = jnp.full_like(k, jnp.nan) if skip_kv_update else k
    rpa_v = jnp.full_like(v, jnp.nan) if skip_kv_update else v
    num_sublanes = pltpu.get_tpu_info().num_sublanes
    aligned_head_dim_rpa = utils.align_to(
        head_dim,
        num_sublanes * kv_packing
        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        else 128,
    )

    if aligned_head_dim_rpa != 128:
      rpa_kv_cache = rpa_kv_cache[..., :aligned_head_dim_rpa]

    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
      # kv_cache shape: [num_pages, page_size, num_kv_heads_x2 // kv_packing,
      #                  kv_packing, aligned_head_dim_rpa]
      rpa_kv_cache = rpa_kv_cache.reshape(
          num_pages,
          page_size,
          num_kv_heads_x2,
          aligned_head_dim_rpa // kv_packing,
          kv_packing,
      ).transpose(0, 2, 3, 4, 1)
    else:
      rpa_kv_cache = wrapper.fold_kv_cache_head_dim(
          rpa_kv_cache, num_kv_heads, head_dim
      )

    rpa_args = (
        q,
        rpa_k,
        rpa_v,
        rpa_kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        attention_sink,
    )

    rpa_bkv_sz = bkv_sz
    rpa_batch_size = 2
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
      rpa_batch_size = 1

    has_decode = int(distribution[0]) > 0
    decode_block_sizes = configs.BlockSizes(
        bq_sz=decode_query_size if has_decode else bq_sz,
        bq_c_sz=decode_query_size if has_decode else bq_csz,
        bkv_sz=rpa_bkv_sz,
        batch_size=rpa_batch_size,
    )
    prefill_block_sizes = configs.BlockSizes(
        bq_sz=bq_sz,
        bq_c_sz=bq_csz,
        bkv_sz=rpa_bkv_sz,
        batch_size=rpa_batch_size,
    )
    # Let `tuning.calculate_block_sizes` pick the selected passes' tiles.
    if auto_decode_block_sizes:
      decode_block_sizes = None
    if auto_prefill_block_sizes:
      prefill_block_sizes = None

    output, updated_kv_cache = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        *jax.tree.map(lambda x: x.copy(), rpa_args),
        **kwargs,
        decode_block_sizes=decode_block_sizes,
        prefill_block_sizes=prefill_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        skip_kv_update=skip_kv_update,
        decode_only=decode_only,
    )
    output = output[: cu_q_lens[distribution[-1]]]

    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
      # updated_kv_cache shape: [num_pages, num_kv_heads_x2,
      #                          aligned_head_dim_rpa // kv_packing, kv_packing,
      #                          page_size]
      updated_kv_cache = updated_kv_cache.transpose(0, 4, 1, 2, 3).reshape(
          num_pages,
          page_size,
          num_kv_heads_x2 // kv_packing,
          kv_packing,
          aligned_head_dim_rpa,
      )
    else:
      updated_kv_cache = wrapper.unfold_kv_cache_head_dim(
          updated_kv_cache, num_kv_heads, head_dim
      )
      expected_kv_cache = wrapper.unfold_kv_cache_head_dim(
          wrapper.fold_kv_cache_head_dim(
              expected_kv_cache, num_kv_heads, head_dim
          ),
          num_kv_heads,
          head_dim,
      )

    if aligned_head_dim_rpa != 128:
      expected_kv_cache = expected_kv_cache[..., :aligned_head_dim_rpa]

    dtype_bits = dtypes.itemsize_bits(jnp.dtype(kv_dtype))
    tols = {
        32: 0.15,
        16: 0.2,
        8: 0.2,
        4: 0.2,
    }
    tol = tols[dtype_bits]
    if nan_rows is not None:
      # Every other sequence must stay finite and match the reference.
      keep = np.ones(output.shape[0], dtype=bool)
      keep[nan_rows] = False
      output, expected = output[keep], expected[keep]
      self.assertTrue(jnp.isfinite(output).all().item())
    self.assertAllClose(output, expected, atol=tol, rtol=tol)
    self.assertTrue(
        _assert_cache_equal(updated_kv_cache, expected_kv_cache).item(),
        "updated_kv_cache does not match expected_kv_cache",
    )
    self.assertEqual(output.shape[-1], head_dim)

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      block_sizes=[
          # (bq_sz, bkv_sz, bq_csz)
          (64, 256, 32),
          (60, 48, 30),
      ],
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
      page_size=[16, 256, 512],
      # 1.0 (e.g. Gemma4) folds the kernel's scale multiply away; 128**-0.5 is
      # head_dim**-0.5 (e.g. Qwen3).
      sm_scale=[1.0, 128**-0.5],
  )
  def test_ragged_paged_attention_basic(
      self, dtype, block_sizes, kv_layout, page_size, sm_scale
  ):
    seq_lens = [(192, 328), (128, 180), (64, 255)]
    num_heads = (32, 8)
    head_dim = 128
    num_pages = 100

    bq_sz, bkv_sz, bq_csz = block_sizes

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_csz=bq_csz,
        kv_layout=kv_layout,
        sm_scale=sm_scale,
    )

  @parameterized.product(
      page_size=[128, 256, 512],
      bq_sz=[1, 4, 64],
  )
  def test_ragged_paged_attention_seq_along_lane_page_size(
      self, page_size, bq_sz
  ):
    # page_size > 128 only matters for SEQ_ALONG_LANE, where tokens are packed
    # along the lane dim. bq_sz in (1, 4) in DECODE mode takes the decode stitch
    # path; bq_sz=64 in MIXED mode takes the prefill roll path.
    is_decode = bq_sz <= 4
    q_len = bq_sz if is_decode else 5
    seq_lens = [(q_len, n) for n in (18, 129, 597, 1107, 31, 1328)]
    n_seqs = len(seq_lens)
    dist = (
        jnp.array([n_seqs, n_seqs, n_seqs], dtype=jnp.int32)
        if is_decode
        else jnp.array([0, 0, n_seqs], dtype=jnp.int32)
    )
    self._test_ragged_paged_attention(
        seq_lens,
        (32, 8),
        128,
        page_size,
        jnp.bfloat16,
        jnp.bfloat16,
        1000,
        bq_sz=bq_sz,
        bq_csz=bq_sz,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=bq_sz if is_decode else 1,
        distribution=dist,
    )

  @parameterized.product(
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
  )
  def test_ragged_paged_attention_large_schedule(self, kv_layout):
    # The 8 GiB KV cache is held several times over (input, reference output,
    # kernel input and output), which exceeds the HBM of chips before v7.
    if not jtu.is_device_tpu_at_least(version=7):
      self.skipTest("Expect TPUv7+")
    seq_lens = [(1, 8191)] * 1024
    num_heads = (16, 1)
    head_dim = 256
    page_size = 256
    q_dtype = jnp.bfloat16.dtype
    kv_dtype = jnp.bfloat16.dtype
    num_pages = cdiv(8192, page_size) * len(seq_lens) + 32
    bq_sz = 1
    bq_csz = 1
    bkv_sz = 1792

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
        num_pages,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_csz=bq_csz,
        kv_layout=kv_layout,
    )

  def test_ragged_paged_attention_decode_schedule_past_default_size(self):
    # 256 sequences of 64 K/V blocks each. With 32 pages per K/V block a step is
    # large (max_steps_ub=384), so 8,192 steps need 22 chunks (> default 16).
    if not jtu.is_device_tpu_at_least(version=7):
      self.skipTest("Expect TPUv7+")
    seq_lens = [(1, 16383)] * 256
    page_size = 8
    self._test_ragged_paged_attention(
        seq_lens,
        (4, 1),
        128,
        page_size,
        jnp.bfloat16.dtype,
        jnp.bfloat16.dtype,
        cdiv(16384, page_size) * len(seq_lens) + 32,
        bq_sz=1,
        bkv_sz=256,
        bq_csz=1,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
    )

  def test_ragged_paged_attention_mixed_small_page_past_default_schedule_size(
      self,
  ):
    # 256 sequences of 16 query tokens over 20 K/V blocks each. With 128 pages
    # per K/V block a step is large, so this mixed schedule needs more than the
    # default 16 chunks.
    if not jtu.is_device_tpu_at_least(version=7):
      self.skipTest("Expect TPUv7+")
    seq_lens = [(16, 10240)] * 256
    page_size = 4
    self._test_ragged_paged_attention(
        seq_lens,
        (12, 1),
        256,
        page_size,
        jnp.bfloat16,
        jnp.bfloat16,
        cdiv(10240, page_size) * len(seq_lens) + 32,
        bq_sz=16,
        bkv_sz=512,
        bq_csz=16,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        distribution=jnp.array([0, 0, len(seq_lens)], dtype=jnp.int32),
        skip_kv_update=True,
    )

  @parameterized.named_parameters(
      # Small-page prefill: page_size=4, bq_sz=16, bkv_sz=512 (128 pages),
      # 12:1 heads, head_dim=256 fp8 KV folded into 2 lane slots.
      dict(
          testcase_name="page_size_4_fp8_head_fold",
          seq_lens=[(1, 777), (1, 1030), (16, 2048), (16, 1500), (16, 513)]
          + [(16, 16), (13, 999), (16, 2048)],
          distribution=(2, 2, 8),
          num_heads=(12, 1),
          head_dim=256,
          page_size=4,
          kv_dtype=jnp.float8_e4m3fn,
          bq_sz=16,
          bkv_sz=512,
          kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="seq_along_lane",
          seq_lens=[(1, 300), (64, 640), (100, 257), (37, 37)],
          distribution=(1, 1, 4),
          num_heads=(8, 2),
          head_dim=128,
          page_size=128,
          kv_dtype=jnp.bfloat16,
          bq_sz=64,
          bkv_sz=256,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
      ),
  )
  def test_ragged_paged_attention_skip_kv_update(
      self,
      seq_lens,
      distribution,
      num_heads,
      head_dim,
      page_size,
      kv_dtype,
      bq_sz,
      bkv_sz,
      kv_layout,
  ):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    num_pages = sum(cdiv(kv_len, page_size) for _, kv_len in seq_lens) + 16
    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        jnp.bfloat16,
        kv_dtype,
        num_pages,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_csz=bq_sz,
        kv_layout=kv_layout,
        distribution=jnp.array(distribution, dtype=jnp.int32),
        skip_kv_update=True,
    )

  # TODO: b/000000000 - Support integer (int8, int4) and fp4 kv cache
  @parameterized.product(
      q_dtype=[jnp.bfloat16],
      kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
      kv_scales=[(0.5, 0.5), (None, None)],
  )
  def test_ragged_paged_attention_quantized_kv_cache(
      self, q_dtype, kv_dtype, kv_scales
  ):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    seq_lens = [(192, 328), (128, 180), (64, 255)]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000
    k_scale, v_scale = kv_scales

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
        num_pages,
        k_scale=k_scale,
        v_scale=v_scale,
    )

  @parameterized.product(
      num_heads=[(8, 1), (8, 2), (12, 3)],
      head_dim=[256, 512],
      kv_scales=[(0.5, 0.5), (None, None)],
  )
  def test_ragged_paged_attention_kv_head_dim_fold(
      self, num_heads, head_dim, kv_scales
  ):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    seq_lens = [(1, 129), (1, 18), (65, 255), (120, 328)]
    distribution = jnp.array([2, 2, 4], dtype=jnp.int32)
    page_size = 16
    num_pages = 200
    k_scale, v_scale = kv_scales

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        jnp.bfloat16,
        jnp.float8_e4m3fn,
        num_pages,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        distribution=distribution,
    )

  @parameterized.product(
      q_dtype=[jnp.bfloat16],
      kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
      q_scale=[0.5],
      kv_scales=[(0.5, 0.5), (None, None)],
  )
  def test_ragged_paged_attention_quantized_attention(
      self, q_dtype, kv_dtype, q_scale, kv_scales
  ):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    seq_lens = [(192, 328), (128, 180), (64, 255)]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000
    k_scale, v_scale = kv_scales

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
        num_pages,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_ragged_paged_attention_decode_only(self, dtype):
    seq_lens = [
        (1, 18),
        (1, 129),
        (1, 597),
        (1, 122),
        (1, 64),
        (1, 322),
        (1, 463),
        (1, 181),
        (1, 1107),
        (1, 123),
        (1, 31),
        (1, 18),
        (1, 1229),
        (1, 229),
        (1, 87),
        (1, 1328),
    ]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_ragged_paged_attention_spec_decode(self, dtype):
    # Multi-token decode queries (e.g. speculative decoding verification)
    # where K > 1 new tokens are added to sequences at various existing lengths
    # including page-boundary crossings (page_size = 16).
    seq_lens = [
        (4, 18),
        (4, 129),
        (4, 597),
        (4, 122),
        (4, 64),
        (4, 322),
        (4, 463),
        (4, 181),
        (4, 1107),
        (4, 123),
        (4, 31),
        (4, 18),
        (4, 1229),
        (4, 229),
        (4, 87),
        (4, 1328),
    ]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000

    distribution = jnp.array(
        [len(seq_lens), len(seq_lens), len(seq_lens)], dtype=jnp.int32
    )

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        distribution=distribution,
        decode_query_size=4,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
  )
  def test_ragged_paged_attention_non_causal_spec_decode(
      self, dtype, kv_layout
  ):
    # DFlash draft blocks: K + 1 = 16 queries per sequence attend to every KV
    # position, including the block's own later tokens. KV lengths cross
    # page and KV-tile boundaries, so the last tile is often partial.
    q_len = 16
    seq_lens = [
        (q_len, kv_len) for kv_len in (16, 17, 129, 256, 257, 597, 1107, 1328)
    ]
    self._test_ragged_paged_attention(
        seq_lens,
        (32, 8),
        128,
        16,
        dtype,
        dtype,
        1000,
        bq_sz=q_len,
        bq_csz=q_len,
        kv_layout=kv_layout,
        distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
        decode_query_size=q_len,
        use_causal_mask=False,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      block_sizes=[
          # (bq_sz, bkv_sz, bq_csz)
          (64, 256, 32),
          (60, 48, 30),
      ],
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
  )
  def test_ragged_paged_attention_non_causal_mixed(
      self, dtype, block_sizes, kv_layout
  ):
    # Ragged prefill and decode in the MIXED stage. Early Q tiles of a
    # prefill must now visit KV tiles past their diagonal.
    seq_lens = [(192, 328), (1, 129), (64, 64), (7, 300), (130, 515), (1, 18)]
    bq_sz, bkv_sz, bq_csz = block_sizes
    self._test_ragged_paged_attention(
        seq_lens,
        (32, 8),
        128,
        16,
        dtype,
        dtype,
        1000,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_csz=bq_csz,
        kv_layout=kv_layout,
        use_causal_mask=False,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
      q_len=[1, 4],
      use_causal_mask=[True, False],
  )
  def test_ragged_paged_attention_nan_kv_stays_in_its_sequence(
      self, dtype, kv_layout, q_len, use_causal_mask
  ):
    # The kernel carries its running max, sum and output from one sequence
    # to the next. NaN in one sequence's cached KV (e.g. written mid-batch by a
    # corrupted MTP draft, not produced by the kernel itself) must not leak
    # into the sequences after it. Those later sequences fill whole KV blocks:
    # a partly filled block can also read NaN from stale V rows that an earlier
    # sequence left in VMEM, which is a separate issue.
    seq_lens = [
        (q_len, kv_len) for kv_len in (129, 597, 256, 512, 768, 256, 1024, 512)
    ]
    self._test_ragged_paged_attention(
        seq_lens,
        (32, 8),
        128,
        16,
        dtype,
        dtype,
        1000,
        bq_sz=q_len,
        bq_csz=q_len,
        kv_layout=kv_layout,
        distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
        decode_query_size=q_len,
        nan_kv_seq_idx=1,
        use_causal_mask=use_causal_mask,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_ragged_paged_attention_prefill_only(self, dtype):
    seq_lens = [
        (5, 18),
        (15, 129),
        (120, 597),
        (100, 122),
        (21, 64),
        (32, 322),
        (251, 463),
        (40, 181),
        (64, 1107),
        (99, 123),
        (10, 31),
        (5, 18),
        (3, 1229),
        (120, 229),
        (9, 87),
        (2, 1328),
    ]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_ragged_paged_attention_mixed(self, dtype):
    seq_lens = [
        (5, 18),
        (1, 129),
        (120, 597),
        (1, 122),
        (1, 64),
        (32, 322),
        (251, 463),
        (1, 181),
        (1, 1107),
        (99, 123),
        (1, 31),
        (5, 18),
        (3, 1229),
        (117, 229),
        (1, 87),
        (1, 1328),
    ]
    num_heads = (32, 8)
    head_dim = 128
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
    )

  @parameterized.product(
      num_seqs=[1, 17],
      num_heads=[(32, 8), (12, 2), (5, 1), (3, 3)],
      head_dim=[80, 240],
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_ragged_paged_attention_complex(
      self,
      num_seqs,
      num_heads,
      head_dim,
      dtype,
  ):
    rng = np.random.default_rng(1234)
    q_lens = rng.integers(1, 100, num_seqs)
    kv_lens = q_lens + rng.integers(0, 50, num_seqs)
    seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
    )

  @parameterized.product(
      sliding_window=[None, 5, 128],
  )
  def test_ragged_paged_attention_sliding_window(
      self,
      sliding_window: int | None,
  ):
    num_seqs = 5
    num_heads = (4, 4)
    dtype = jnp.float32
    rng = np.random.default_rng(1234)
    q_lens = rng.integers(1, 100, num_seqs)
    kv_lens = q_lens + rng.integers(0, 50, num_seqs)
    seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
    head_dim = 128
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        sliding_window=sliding_window,
    )

  @parameterized.product(
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
      dtype=[jnp.float32, jnp.bfloat16],
      head_dim=[64, 128],
      num_heads=[(6, 2), (4, 4), (5, 1)],
      sliding_window=[None, 128],
  )
  def test_ragged_paged_attention_attention_sink(
      self,
      kv_layout: configs.KVLayout,
      dtype: jnp.dtype,
      head_dim: int,
      num_heads: tuple[int, int],
      sliding_window: int | None,
  ):
    num_seqs = 5
    rng = np.random.default_rng(1234)
    q_lens = rng.integers(1, 300, num_seqs)
    kv_lens = q_lens + rng.integers(0, 300, num_seqs)
    seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
    page_size = 128
    num_pages = 1000
    attention_sink = jnp.asarray(
        head_dim / 4 + (rng.random(num_heads[0], dtype=np.float32) - 0.5) * 16,
        dtype=jnp.float32,
    )

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        sliding_window=sliding_window,
        kv_layout=kv_layout,
        attention_sink=attention_sink,
    )

  @parameterized.product(
      soft_cap=[None, 50.0],
  )
  def test_ragged_paged_attention_logit_soft_capping(
      self,
      soft_cap: float | None,
  ):
    num_heads = (16, 2)
    num_seqs = 2
    dtype = jnp.float32
    rng = np.random.default_rng(1234)
    q_lens = rng.integers(1, 100, num_seqs)
    kv_lens = q_lens + rng.integers(0, 50, num_seqs)
    seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
    head_dim = 128
    page_size = 16
    num_pages = 1000

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        soft_cap=soft_cap,
    )

  @parameterized.product(
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
  )
  def test_ragged_paged_attention_1m_context(self, kv_layout):
    device_kind = jax.devices()[0].device_kind.lower()
    if "lite" in device_kind or "6e" in device_kind or "5e" in device_kind:
      self.skipTest("1M context requires TPU with >32GB HBM.")
    kv_len = 1024 * 1024
    num_seqs = 2
    seq_lens = [(1, kv_len)] * num_seqs
    num_heads = (8, 2)
    head_dim = 256
    page_size = 256
    dtype = jnp.bfloat16
    num_pages = cdiv(kv_len, page_size) * num_seqs + 8
    bq_sz = 1
    bq_csz = 1
    bkv_sz = 2048

    self._test_ragged_paged_attention(
        seq_lens,
        num_heads,
        head_dim,
        page_size,
        dtype,
        dtype,
        num_pages,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_csz=bq_csz,
        max_num_seq=192,
        kv_layout=kv_layout,
        distribution=jnp.array([num_seqs] * 3, dtype=jnp.int32),
    )

  @parameterized.product(kv_dtype=[jnp.bfloat16, jnp.float8_e4m3fn])
  def test_ragged_paged_attention_page_size_4_auto_block_sizes(self, kv_dtype):
    # Heuristic tiles at page_size=4 must cap KV pages per tile and keep the
    # SMEM schedule chunk (held twice by XLA) within SMEM.
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    seq_lens = [(1, 2051), (1, 777), (300, 1800), (64, 2304)]
    page_size = 4
    num_pages = sum(cdiv(kv_len, page_size) for _, kv_len in seq_lens) + 8
    kv_scale = 0.5 if kv_dtype == jnp.float8_e4m3fn else None

    self._test_ragged_paged_attention(
        seq_lens,
        (12, 1),
        256,
        page_size,
        jnp.bfloat16,
        kv_dtype,
        num_pages,
        k_scale=kv_scale,
        v_scale=kv_scale,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        distribution=jnp.array([2, 2, 4], dtype=jnp.int32),
        auto_decode_block_sizes=True,
        auto_prefill_block_sizes=True,
    )

  @parameterized.named_parameters(
      dict(testcase_name="decode_only", decode_only=True),
      dict(testcase_name="explicit_prefill_block_sizes", decode_only=False),
  )
  def test_ragged_paged_attention_page_size_2_skips_unused_prefill_tuning(
      self, decode_only
  ):
    # At page_size=2 no MIXED tile fits SMEM on 256-wide-MXU chips, so the
    # prefill search must be skipped when MIXED doesn't run (`decode_only`) or
    # its block sizes are explicit; decode block sizes are still auto-tuned.
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    if decode_only:
      seq_lens = [(1, 1500), (1, 700), (1, 2100)]
      distribution = jnp.array([3, 3, 3], dtype=jnp.int32)
    else:
      seq_lens = [(1, 1500), (1, 700), (100, 2100), (64, 900)]
      distribution = jnp.array([2, 2, 4], dtype=jnp.int32)
    page_size = 2
    num_pages = sum(cdiv(kv_len, page_size) for _, kv_len in seq_lens) + 8

    self._test_ragged_paged_attention(
        seq_lens,
        (12, 1),
        256,
        page_size,
        jnp.bfloat16,
        jnp.bfloat16,
        num_pages,
        bkv_sz=64,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        distribution=distribution,
        auto_decode_block_sizes=True,
        auto_prefill_block_sizes=decode_only,
        decode_only=decode_only,
    )

  @parameterized.product(sliding_window=[None, 1024])
  def test_page_size_larger_than_mxu_auto_block_sizes(self, sliding_window):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    rng = np.random.default_rng(5)
    page_size, dtype = 512, jnp.bfloat16
    num_kv_heads, num_q_heads, head_dim = 2, 4, 128
    kv_lens = (1500, 700, 2100)
    num_seqs = len(kv_lens)
    pages_per_seq = cdiv(max(kv_lens), page_size) + 1
    total_pages = num_seqs * pages_per_seq
    page_table = jnp.asarray(rng.permutation(total_pages), dtype=jnp.int32)
    cache_shape = wrapper.get_kv_cache_shape(
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        dtype,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
    )
    ks = [
        np.asarray(
            jnp.asarray(
                rng.standard_normal((n, num_kv_heads, head_dim)) * 0.5, dtype
            ).astype(jnp.float32)
        )
        for n in kv_lens
    ]
    vs = [
        np.asarray(
            jnp.asarray(
                rng.standard_normal((n, num_kv_heads, head_dim)) * 0.5, dtype
            ).astype(jnp.float32)
        )
        for n in kv_lens
    ]
    q = np.asarray(
        jnp.asarray(
            rng.standard_normal((num_seqs, num_q_heads, head_dim)) * 0.5, dtype
        ).astype(jnp.float32)
    )
    sm_scale = head_dim**-0.5
    common = dict(
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
    )
    kv_lens_arr = jnp.asarray(kv_lens, jnp.int32)
    _, cache = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        jnp.zeros((sum(kv_lens), num_q_heads, head_dim), dtype),
        jnp.asarray(np.concatenate(ks), dtype),
        jnp.asarray(np.concatenate(vs), dtype),
        jnp.zeros(cache_shape, dtype),
        kv_lens_arr,
        page_table,
        jnp.asarray(np.cumsum((0, *kv_lens)), jnp.int32),
        jnp.array([0, 0, num_seqs], jnp.int32),
        **common,
    )
    out, _ = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        jnp.asarray(q, dtype),
        jnp.asarray(np.stack([k[-1] for k in ks]), dtype),
        jnp.asarray(np.stack([v[-1] for v in vs]), dtype),
        cache,
        kv_lens_arr,
        page_table,
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32),
        **common,
    )
    group = num_q_heads // num_kv_heads
    ref = np.empty_like(q)
    for s, kv_len in enumerate(kv_lens):
      lo = 0 if sliding_window is None else max(0, kv_len - sliding_window)
      k_rep = np.repeat(ks[s][lo:], group, axis=1)
      v_rep = np.repeat(vs[s][lo:], group, axis=1)
      scores = np.einsum("hd,thd->ht", q[s], k_rep) * sm_scale
      scores -= scores.max(axis=-1, keepdims=True)
      probs = np.exp(scores)
      probs /= probs.sum(axis=-1, keepdims=True)
      ref[s] = np.einsum("ht,thd->hd", probs, v_rep)
    out_f32 = np.asarray(out, np.float32)
    self.assertTrue(np.isfinite(out_f32).all())
    np.testing.assert_allclose(out_f32, ref, atol=3e-2, rtol=2e-2)


  @parameterized.named_parameters(
      # (name, q_mode, k_scale, quantize_p, soft_cap, sink, rel_l2_bound,
      #  lse_bound). q_mode: bf16 Q, q_scale=1.0, or calibrated q_scale.
      # Bounds are 1.25x the larger of head's and this kernel's measured error
      # on these inputs (v7). LSE is stored in bf16 (ulp 0.0625 at 8-16).
      ("bf16_q", "bf16", None, False, None, False, 8e-3, 0.12),
      ("bf16_q_kscale_fp8p", "bf16", 0.5, True, None, False, 2.9e-2, 0.12),
      ("qscale1_kscale", "one", 0.5, False, None, False, 6.5e-3, 0.12),
      ("calibrated_q_kscale", "cal", 0.5, False, None, False, 1.3e-2, 0.12),
      (
          "calibrated_q_kscale_fp8p", "cal", 0.5, True, None, False, 3.1e-2,
          0.12,
      ),
      ("soft_cap", "bf16", None, False, 30.0, False, 1.25e-2, 0.12),
      ("attention_sink", "bf16", None, False, None, True, 8.5e-3, 0.12),
      ("qscale1_kscale_soft_cap", "one", 0.5, False, 30.0, False, 7.5e-3, 0.12),
      (
          "qscale1_kscale_attention_sink", "one", 0.5, False, None, True, 7e-3,
          0.12,
      ),
      ("qscale1_kscale_fp8p", "one", 0.5, True, None, False, 3.2e-2, 0.12),
      (
          "qscale1_kscale_fp8p_soft_cap", "one", 0.5, True, 30.0, False,
          3.2e-2, 0.12,
      ),
      (
          "qscale1_kscale_fp8p_attention_sink", "one", 0.5, True, None, True,
          3.2e-2, 0.12,
      ),
      # Sink logit +7.0 puts token probs around exp(-7) = 9.1e-4, which
      # underflow to zero in unscaled float8_e4m3fn but stay normal at 256x.
      (
          "qscale1_kscale_fp8p_strong_sink", "one", 0.5, True, None, 7.0,
          4.5e-2, 0.12,
      ),
  )
  def test_softmax_vs_f32_reference(
      self,
      q_mode,
      k_scale,
      quantize_p,
      soft_cap,
      sink,
      rel_l2_bound,
      lse_bound,
  ):
    """Online softmax vs a dense f32 reference, output and LSE.

    The reference quantizes Q exactly as the kernel does (`q / q_scale`, clip,
    cast to the KV dtype), so the remaining error is the kernel's bf16 softmax
    state and, with quantize_p, FP8 P.
    """
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    seq, num_q_heads, num_kv_heads, head_dim, page_size = 4096, 8, 1, 256, 256
    kv_dtype = jnp.float8_e4m3fn
    sm_scale = head_dim**-0.5
    rng = np.random.default_rng(0)
    q = jnp.array(rng.normal(size=(seq, num_q_heads, head_dim)), jnp.bfloat16)
    k = jnp.array(rng.normal(size=(seq, num_kv_heads, head_dim)), kv_dtype)
    v = jnp.array(rng.normal(size=(seq, num_kv_heads, head_dim)), kv_dtype)
    q_scale = {
        "bf16": None,
        "one": 1.0,
        "cal": float(jnp.max(jnp.abs(q.astype(jnp.float32))))
        / float(jnp.finfo(kv_dtype).max),
    }[q_mode]
    sinks = None
    if isinstance(sink, float):
      sinks = jnp.full((num_q_heads,), sink, jnp.float32)
    elif sink:
      sinks = jnp.array(rng.normal(size=(num_q_heads,)), jnp.float32)
    num_pages = seq // page_size
    kv_cache = jnp.zeros(
        wrapper.get_kv_cache_shape(
            num_pages, page_size, num_kv_heads, head_dim, kv_dtype
        ),
        kv_dtype,
    )
    blocks = configs.BlockSizes(
        bq_sz=512, bq_c_sz=64, bkv_sz=1024, batch_size=2
    )
    out, _, lse = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q,
        k,
        v,
        kv_cache,
        jnp.array([seq], jnp.int32),
        jnp.arange(num_pages, dtype=jnp.int32),
        jnp.array([0, seq], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
        sinks,
        sm_scale=sm_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        soft_cap=soft_cap,
        decode_block_sizes=blocks,
        prefill_block_sizes=blocks,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        return_lse=True,
        quantize_p=quantize_p,
    )

    # Dense f32 reference. Prefill of one sequence: all keys are new tokens.
    q_ref = q.astype(jnp.float32)
    if q_scale is not None:
      info = jnp.finfo(kv_dtype)
      q_ref = jnp.clip(q_ref / q_scale, float(info.min), float(info.max))
      q_ref = q_ref.astype(kv_dtype).astype(jnp.float32) * q_scale
    k_ref = k[:, 0].astype(jnp.float32) * (1.0 if k_scale is None else k_scale)
    scores = jnp.einsum("qhd,kd->hqk", q_ref, k_ref) * sm_scale
    if soft_cap is not None:
      scores = soft_cap * jnp.tanh(scores / soft_cap)
    causal = jnp.arange(seq)[None, :] <= jnp.arange(seq)[:, None]
    scores = jnp.where(causal[None], scores, -jnp.inf)
    if sinks is not None:
      sink_col = jnp.broadcast_to(sinks[:, None, None], (num_q_heads, seq, 1))
      scores = jnp.concatenate([sink_col, scores], axis=-1)
    probs = jax.nn.softmax(scores, axis=-1)
    ref_lse = jax.nn.logsumexp(scores, axis=-1).T  # [q, h]
    if sinks is not None:
      probs = probs[..., 1:]
    ref_out = jnp.einsum("hqk,kd->qhd", probs, v[:, 0].astype(jnp.float32))

    out = out[:seq].astype(jnp.float32)
    rel_l2 = float(jnp.linalg.norm(out - ref_out) / jnp.linalg.norm(ref_out))
    lse_err = float(
        jnp.max(jnp.abs(lse[:seq].astype(jnp.float32) - ref_lse))
    )
    self.assertLess(rel_l2, rel_l2_bound)
    self.assertLess(lse_err, lse_bound)

  @parameterized.product(
      heads_and_dim=[
          ((12, 1), 256, jnp.bfloat16, 4),
          ((12, 1), 256, jnp.bfloat16, 8),
          ((12, 1), 256, jnp.bfloat16, 16),
          ((4, 2), 128, jnp.bfloat16, 8),
          ((12, 1), 256, jnp.float8_e4m3fn, 8),
      ],
  )
  def test_ragged_paged_attention_page_bitmask(self, heads_and_dim):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    num_heads, head_dim, kv_dtype, bq_c_sz = heads_and_dim
    num_q_heads, num_kv_heads = num_heads
    page_size = 4
    bkv_sz = 512
    bq_sz = 16
    batch_size = 2
    sm_scale = head_dim**-0.5

    # Seq 0 spans 3 KV tiles; Seq 1 is a remainder group (q_len 7 < bq_sz);
    # Seq 2 sets every bit, which is plain causal attention; Seq 3 spans 2 Q
    # blocks (q_len 20 > bq_sz), so its second block uses page bits 16..19.
    q_lens = [16, 7, 16, 20]
    kv_lens_list = [1100, 520, 32, 300]
    num_seqs = len(q_lens)
    max_num_seqs = 5
    pages_per_seq = cdiv(max(kv_lens_list), page_size) + 4  # 279

    rng = np.random.default_rng(42)
    kv_cache_pages = max_num_seqs * pages_per_seq
    page_table = rng.permutation(kv_cache_pages).astype(np.int32)
    page_indices = jnp.asarray(page_table, dtype=jnp.int32)

    q_raw = jnp.asarray(
        rng.normal(scale=0.5, size=(sum(q_lens), num_q_heads, head_dim)),
        jnp.bfloat16,
    )
    kv_raw = jnp.asarray(
        rng.normal(
            scale=0.5,
            size=(kv_cache_pages, page_size, num_kv_heads, 2 * head_dim),
        ),
        kv_dtype,
    )
    rpa_kv_cache = _fold_raw_kv_for_rpa(kv_raw, num_kv_heads, head_dim)

    # Query `t` of a sequence sits at KV position `kv_len - q_len + t`. Every
    # query sets the bit of the page it is still filling (the causal mask trims
    # it) plus the bits of its picked pages.
    pm_table = np.zeros((max_num_seqs, pages_per_seq), dtype=np.int32)
    for s, (ql, kvl) in enumerate(zip(q_lens, kv_lens_list)):
      for t in range(ql):
        own_page = (kvl - ql + t) // page_size
        if s == 0 and t < 4:
          # Dense-style queries see every early page.
          pages = list(range(16))
        elif s == 0 and t == 14:
          # KV tile 0 (pages 0..127) completely masked; only later tiles picked.
          pages = [129, 256]
        elif s == 0 and t == 15:
          # Completely masked query (zero selected pages across all KV tiles).
          continue
        elif s == 0:
          # Sparse picks across all 3 KV tiles leave page 3 as a gap page.
          # Page 271 is being filled by q0..3 and is picked only by q4..9.
          pages = [
              p for p in (2, 17, 64, 129, 190, 256, 270) if (p + t) % 2 == 0
          ]
          if t < 10:
            pages.append(271)
        elif s == 1:
          pages = list(range(0, 128, 5))
        elif s == 2:
          pages = list(range(cdiv(kvl, page_size)))
        else:
          pages = list(range(t % 2, 70, 3))
        for p in pages + [own_page]:
          pm_table[s, p] |= np.int32(1 << t)

    cu_q_lens = jnp.asarray(
        np.concatenate([[0], np.cumsum(q_lens), [sum(q_lens)]]), jnp.int32
    )
    kv_lens = jnp.asarray(kv_lens_list + [0], dtype=jnp.int32)
    distribution = jnp.asarray([0, 0, num_seqs], dtype=jnp.int32)

    nan_kv = jnp.full((sum(q_lens), num_kv_heads, head_dim), jnp.nan, kv_dtype)
    blocks = configs.BlockSizes(
        bq_sz=bq_sz, bq_c_sz=bq_c_sz, bkv_sz=bkv_sz, batch_size=batch_size
    )
    decode_blocks = configs.BlockSizes(
        bq_sz=1, bq_c_sz=1, bkv_sz=bkv_sz, batch_size=batch_size
    )
    out, _, lse = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q_raw,
        nan_kv,
        nan_kv,
        rpa_kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        skip_kv_update=True,
        decode_block_sizes=decode_blocks,
        prefill_block_sizes=blocks,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        return_lse=True,
        page_bitmask=jnp.asarray(pm_table.reshape(-1)),
    )

    ref_out, ref_lse = _page_bitmask_reference_attention(
        q_raw,
        kv_raw,
        page_table,
        cu_q_lens,
        kv_lens_list,
        pm_table,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        sm_scale=sm_scale,
    )
    out_f32 = out.astype(jnp.float32)
    lse_f32 = lse.astype(jnp.float32)
    self.assertTrue(jnp.isfinite(out_f32).all())
    np.testing.assert_array_equal(np.asarray(out_f32[15]), 0.0)
    np.testing.assert_array_equal(np.asarray(lse_f32[15]), -np.inf)
    tol = 0.08 if kv_dtype == jnp.float8_e4m3fn else 0.03
    self.assertAllClose(out_f32, ref_out, atol=tol, rtol=tol)
    finite = np.isfinite(np.asarray(ref_lse))
    self.assertAllClose(lse_f32[finite], ref_lse[finite], atol=0.1, rtol=0.1)

  def test_ragged_paged_attention_page_bitmask_mixed_decode_and_prefill(self):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    num_q_heads, num_kv_heads, head_dim = 8, 2, 128
    page_size = 4
    bkv_sz = 512
    bq_sz = 16
    sm_scale = head_dim**-0.5
    rng = np.random.default_rng(7)

    # Seq 0: single-token DECODE (q_len=1, skips page_bitmask even when its
    # mask words are zero); Seq 1..2: MIXED sparse groups using page_bitmask.
    q_lens = [1, 16, 5]
    kv_lens_list = [40, 128, 25]
    num_seqs = 3
    pages_per_seq = cdiv(max(kv_lens_list), page_size) + 2  # 34
    total_pages = num_seqs * pages_per_seq
    page_table = rng.permutation(total_pages).astype(np.int32)

    q_raw = jnp.asarray(
        rng.normal(scale=0.5, size=(sum(q_lens), num_q_heads, head_dim)),
        jnp.bfloat16,
    )
    kv_raw = jnp.asarray(
        rng.normal(
            scale=0.5, size=(total_pages, page_size, num_kv_heads, 2 * head_dim)
        ),
        jnp.bfloat16,
    )
    kv_cache = _fold_raw_kv_for_rpa(kv_raw, num_kv_heads, head_dim)

    pm_table = np.zeros((num_seqs, pages_per_seq), dtype=np.int32)
    for s in range(1, num_seqs):
      ql, kvl = q_lens[s], kv_lens_list[s]
      for t in range(ql):
        own_page = (kvl - ql + t) // page_size
        pages = (
            list(range(0, 28, 2 if t % 2 == 0 else 3)) if s == 1 else [0, 2]
        )
        for p in pages + [own_page]:
          pm_table[s, p] |= np.int32(1 << t)

    cu_q_lens = jnp.asarray([0, 1, 17, 22], dtype=jnp.int32)
    kv_lens = jnp.asarray(kv_lens_list, dtype=jnp.int32)
    distribution = jnp.asarray([1, 1, 3], dtype=jnp.int32)
    nan_kv = jnp.full(
        (sum(q_lens), num_kv_heads, head_dim), jnp.nan, jnp.bfloat16
    )

    out, _ = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q_raw,
        nan_kv,
        nan_kv,
        kv_cache,
        kv_lens,
        jnp.asarray(page_table),
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        skip_kv_update=True,
        decode_block_sizes=configs.BlockSizes(1, 1, bkv_sz, 2),
        prefill_block_sizes=configs.BlockSizes(bq_sz, 8, bkv_sz, 2),
        page_bitmask=jnp.asarray(pm_table.reshape(-1)),
    )

    ref_pm_table = pm_table.copy()
    ref_pm_table[0, :] = 1
    ref_out, _ = _page_bitmask_reference_attention(
        q_raw,
        kv_raw,
        page_table,
        cu_q_lens,
        kv_lens_list,
        ref_pm_table,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        sm_scale=sm_scale,
    )
    self.assertAllClose(out.astype(jnp.float32), ref_out, atol=0.03, rtol=0.03)

  @parameterized.product(
      heads_and_dtype=[
          ((12, 1), 256, jnp.bfloat16),
          ((4, 2), 128, jnp.bfloat16),
      ],
  )
  def test_ragged_paged_attention_page_bitmask_spec_decode(
      self, heads_and_dtype
  ):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    num_heads, head_dim, dtype = heads_and_dtype
    num_q_heads, num_kv_heads = num_heads
    decode_query_size = 4
    page_size = 4
    bkv_sz = 512
    sm_scale = head_dim**-0.5
    rng = np.random.default_rng(11)

    q_lens = [decode_query_size] * 4
    kv_lens_list = [600, 128, 32, 520]
    num_seqs = len(q_lens)
    pages_per_seq = cdiv(max(kv_lens_list), page_size) + 2
    total_pages = num_seqs * pages_per_seq
    page_table = rng.permutation(total_pages).astype(np.int32)

    q_raw = jnp.asarray(
        rng.normal(scale=0.5, size=(sum(q_lens), num_q_heads, head_dim)),
        dtype,
    )
    kv_raw = jnp.asarray(
        rng.normal(
            scale=0.5, size=(total_pages, page_size, num_kv_heads, 2 * head_dim)
        ),
        dtype,
    )
    kv_cache = _fold_raw_kv_for_rpa(kv_raw, num_kv_heads, head_dim)

    pm_table = np.zeros((num_seqs, pages_per_seq), dtype=np.int32)
    for s, (ql, kvl) in enumerate(zip(q_lens, kv_lens_list)):
      for t in range(ql):
        own_page = (kvl - ql + t) // page_size
        pages = list(range(t % 2, own_page, 3))
        for p in pages + [own_page]:
          pm_table[s, p] |= np.int32(1 << t)

    cu_q_lens = jnp.asarray(
        np.concatenate([[0], np.cumsum(q_lens)]), dtype=jnp.int32
    )
    kv_lens = jnp.asarray(kv_lens_list, dtype=jnp.int32)
    distribution = jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
    nan_kv = jnp.full((sum(q_lens), num_kv_heads, head_dim), jnp.nan, dtype)

    out, _ = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q_raw,
        nan_kv,
        nan_kv,
        kv_cache,
        kv_lens,
        jnp.asarray(page_table),
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        skip_kv_update=True,
        decode_query_size=decode_query_size,
        decode_block_sizes=configs.BlockSizes(
            decode_query_size, decode_query_size, bkv_sz, 2
        ),
        page_bitmask=jnp.asarray(pm_table.reshape(-1)),
    )

    ref_out, _ = _page_bitmask_reference_attention(
        q_raw,
        kv_raw,
        page_table,
        cu_q_lens,
        kv_lens_list,
        pm_table,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        sm_scale=sm_scale,
    )
    self.assertAllClose(out.astype(jnp.float32), ref_out, atol=0.03, rtol=0.03)

  @parameterized.named_parameters(
      dict(testcase_name="no_sink", use_sink=False),
      dict(testcase_name="with_sink", use_sink=True),
  )
  def test_bf16_output_with_fp32_softmax(self, use_sink: bool):
    if not jtu.is_device_tpu_at_least(version=5):
      self.skipTest("Expect TPUv5+")
    num_q_heads, num_kv_heads, head_dim = 16, 1, 256
    page_size = 128
    q_len, ctx_len = 64, 16384
    kv_len = q_len + ctx_len
    num_pages = cdiv(kv_len, page_size)
    sm_scale = head_dim**-0.5
    # Force small KV tiles (~128 tiles) to reproduce long-context bf16 softmax
    # accumulator drift without allocating a 128k dense reference.
    prefill_blocks = configs.BlockSizes(
        bq_sz=64, bq_c_sz=64, bkv_sz=128, batch_size=1
    )

    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q = jax.random.normal(
        k1, (q_len, num_q_heads, head_dim), dtype=jnp.bfloat16
    )
    k = jax.random.normal(
        k2, (q_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    v = jax.random.normal(
        k3, (q_len, num_kv_heads, head_dim), dtype=jnp.bfloat16
    )
    kv_init = jax.random.normal(
        k4, (num_pages, page_size, num_kv_heads * 2, head_dim), jnp.bfloat16
    )
    kv_packing = utils.get_dtype_packing(jnp.bfloat16)
    kv_cache = kv_init.reshape(
        num_pages,
        page_size,
        num_kv_heads * 2 // kv_packing,
        kv_packing,
        head_dim,
    )
    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    page_indices = jnp.arange(num_pages, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)
    sink = (
        jnp.linspace(0.1, 3.3, num_q_heads, dtype=jnp.float32)
        if use_sink
        else None
    )
    ref_sink = (
        None if sink is None else sink.astype(jnp.bfloat16).astype(jnp.float32)
    )

    ref_out, _, ref_lse = ref_ragged_paged_attention(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        attention_sink=ref_sink,
        sm_scale=sm_scale,
        out_dtype=jnp.float32,
        return_lse=True,
    )
    out_bf16, _ = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q,
        k,
        v,
        kv_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        attention_sink=sink,
        sm_scale=sm_scale,
        prefill_block_sizes=prefill_blocks,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    out_fp32, _, lse = wrapper.ragged_paged_attention(  # pyrefly: ignore[bad-unpacking] # https://github.com/jax-ml/jax/pull/14688
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        attention_sink=sink,
        sm_scale=sm_scale,
        prefill_block_sizes=prefill_blocks,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        softmax_acc_dtype=jnp.float32,
        return_lse=True,
    )
    self.assertEqual(out_fp32.dtype, jnp.bfloat16)
    self.assertEqual(lse.dtype, jnp.float32)
    self.assertTrue(jnp.all(jnp.isfinite(lse)))
    lse_err = float(jnp.max(jnp.abs(lse - ref_lse)))
    self.assertLess(lse_err, 0.05, msg=f"{lse_err=:.5f}")
    ref_norm = jnp.linalg.norm(ref_out)
    rel_err_bf16 = float(
        jnp.linalg.norm(out_bf16.astype(jnp.float32) - ref_out) / ref_norm
    )
    rel_err_fp32 = float(
        jnp.linalg.norm(out_fp32.astype(jnp.float32) - ref_out) / ref_norm
    )
    msg = f"{rel_err_bf16=:.5f}, {rel_err_fp32=:.5f}"
    self.assertLess(rel_err_fp32, 0.01, msg=msg)
    self.assertLess(rel_err_fp32, rel_err_bf16, msg=msg)
    self.assertGreater(rel_err_bf16, 0.03, msg=msg)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
