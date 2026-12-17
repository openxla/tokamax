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
"""Pure JAX reference implementation for batched ragged paged attention."""

import functools
from typing import Any
import jax
from jax import lax
import jax.numpy as jnp


def _cdiv(
    numerator: int | jax.Array, denominator: int | jax.Array
) -> int | jax.Array:
  return (numerator + denominator - 1) // denominator


def _align_to(val: int, align: int) -> int:
  return (val + align - 1) // align * align


def _is_head_along_sublane(kv_layout: Any) -> bool:
  """Returns whether `kv_layout` selects HEAD_ALONG_SUBLANE (the default)."""
  if kv_layout is None:
    return True
  if isinstance(kv_layout, str):
    return kv_layout.lower() == "head_along_sublane"
  return False


def _unfold_kv_cache_if_needed(
    kv_cache: jax.Array,
    num_kv_heads: int,
    head_dim: int,
    kv_layout: Any,
) -> tuple[jax.Array, int]:
  """Unfolds lane-folded HEAD_ALONG_SUBLANE KV cache to `[..., head_dim_aligned]`."""
  if (
      not _is_head_along_sublane(kv_layout)
      or kv_cache.dtype == jnp.uint8
      or jax.dtypes.itemsize_bits(kv_cache.dtype) > 8
  ):
    return kv_cache, 1
  folded_head_dim = kv_cache.shape[-1]
  if folded_head_dim >= head_dim or head_dim % folded_head_dim != 0:
    return kv_cache, 1
  fold = head_dim // folded_head_dim
  num_pages, page_size, _, kv_packing, _ = kv_cache.shape
  num_kv_heads_x2 = num_kv_heads * 2
  kv = kv_cache.reshape(num_pages, page_size, -1, folded_head_dim)
  kv = kv[:, :, : num_kv_heads_x2 * fold, :folded_head_dim]
  kv = (
      kv.reshape(num_pages, page_size, fold, num_kv_heads_x2, folded_head_dim)
      .transpose(0, 1, 3, 2, 4)
      .reshape(num_pages, page_size, num_kv_heads_x2, head_dim)
  )
  num_kv_heads_x2_aligned = _align_to(num_kv_heads_x2, kv_packing)
  head_dim_aligned = _align_to(head_dim, 128)
  kv = jnp.pad(
      kv,
      (
          (0, 0),
          (0, 0),
          (0, num_kv_heads_x2_aligned - num_kv_heads_x2),
          (0, head_dim_aligned - head_dim),
      ),
      constant_values=0,
  )
  unfolded = kv.reshape(
      num_pages,
      page_size,
      num_kv_heads_x2_aligned // kv_packing,
      kv_packing,
      head_dim_aligned,
  )
  return unfolded, fold


def _refold_kv_cache_if_needed(
    kv_cache: jax.Array,
    orig_shape: tuple[int, ...],
    num_kv_heads: int,
    head_dim: int,
    fold: int,
) -> jax.Array:
  """Re-folds an unfolded HEAD_ALONG_SUBLANE KV cache back to `orig_shape`."""
  if fold <= 1:
    return kv_cache
  num_pages, page_size, orig_stride, kv_packing, folded_head_dim = orig_shape
  sub_head_dim = head_dim // fold
  num_kv_heads_x2 = num_kv_heads * 2
  kv = kv_cache.reshape(num_pages, page_size, -1, kv_cache.shape[-1])
  kv = kv[:, :, :num_kv_heads_x2, :head_dim]
  kv = (
      kv.reshape(num_pages, page_size, num_kv_heads_x2, fold, sub_head_dim)
      .transpose(0, 1, 3, 2, 4)
      .reshape(num_pages, page_size, num_kv_heads_x2 * fold, sub_head_dim)
  )
  kv = jnp.pad(
      kv,
      (
          (0, 0),
          (0, 0),
          (0, orig_stride * kv_packing - num_kv_heads_x2 * fold),
          (0, folded_head_dim - sub_head_dim),
      ),
      constant_values=0,
  )
  return kv.reshape(orig_shape)


def _merge_kv(
    k: jax.Array, val_tensor: jax.Array, kv_packing: int = 1
) -> jax.Array:
  """Concatenate and format key and value tensors into 5D packed VREG slice."""
  max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
  actual_num_kv_heads_x2 = actual_num_kv_heads * 2
  head_dim_aligned = _align_to(actual_head_dim, 128)
  num_kv_heads_x2_aligned = _align_to(actual_num_kv_heads_x2, kv_packing)
  kv_concat = jnp.concatenate([k, val_tensor], axis=-1).reshape(
      max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
  )
  kv_padded = jnp.pad(
      kv_concat,
      (
          (0, 0),
          (0, num_kv_heads_x2_aligned - actual_num_kv_heads_x2),
          (0, head_dim_aligned - actual_head_dim),
      ),
      constant_values=0,
  ).reshape(
      max_num_tokens,
      num_kv_heads_x2_aligned // kv_packing,
      kv_packing,
      head_dim_aligned,
  )
  return kv_padded


def _compute_single_token(
    token_idx: jax.Array,
    sequence_index: jax.Array,
    query_token: jax.Array,
    token_pos: jax.Array,
    all_k: jax.Array,
    all_v: jax.Array,
    kv_lens: jax.Array,
    sm_scale: float,
    soft_cap: float | None,
    use_causal_mask: bool,
    sliding_window: int | None,
    mask_value: float,
    attention_sink: jax.Array | None,
    quantize_p: bool,
    kv_cache_dtype: Any,
    out_dtype: Any,
    max_kv_len: int,
) -> tuple[jax.Array, jax.Array]:
  """Computes attention output and LSE for a single query token."""
  del token_idx
  query_f32 = query_token.astype(jnp.float32)
  key_seq = all_k[sequence_index]
  val_seq = all_v[sequence_index]

  scores = (
      jnp.einsum(
          "hd,khd->hk", query_f32, key_seq, preferred_element_type=jnp.float32
      )
      * sm_scale
  )

  if soft_cap is not None:
    scores = soft_cap * jnp.tanh(scores / soft_cap)

  k_positions = jnp.arange(max_kv_len)
  mask = k_positions < kv_lens[sequence_index]
  if use_causal_mask:
    mask = mask & (k_positions <= token_pos)
    if sliding_window is not None:
      mask = mask & (k_positions > token_pos - sliding_window)

  scores = jnp.where(mask[None, :], scores, mask_value)
  if attention_sink is not None:
    sink = attention_sink.astype(scores.dtype)[:, None]
    scores_with_sink = jnp.concatenate([sink, scores], axis=-1)
    max_score = jnp.max(scores_with_sink, axis=-1, keepdims=True)
    probs = jnp.exp(scores - max_score)
    sum_probs = jnp.sum(probs, axis=-1, keepdims=True) + jnp.exp(
        sink - max_score
    )
  else:
    max_score = jnp.max(scores, axis=-1, keepdims=True)
    probs = jnp.exp(scores - max_score)
    sum_probs = jnp.sum(probs, axis=-1, keepdims=True)
  lse = jnp.squeeze(max_score + jnp.log(sum_probs), axis=-1).astype(jnp.float32)

  if quantize_p:
    kv_dtype = jnp.dtype(kv_cache_dtype)
    if (
        jnp.issubdtype(kv_dtype, jnp.floating)
        and kv_dtype.itemsize == 1
        and float(jnp.finfo(kv_dtype).max) >= 256.0
    ):
      probs = (probs * 256.0).astype(kv_dtype).astype(jnp.float32) / 256.0
    else:
      probs = probs.astype(kv_dtype).astype(jnp.float32)

  token_out = (
      jnp.einsum(
          "hk,khd->hd", probs, val_seq, preferred_element_type=jnp.float32
      )
      / sum_probs
  ).astype(out_dtype)
  return token_out, lse


def _is_full_attention_scope(attention_scope: Any) -> bool:
  """Returns whether `attention_scope` selects FULL (the default)."""
  if attention_scope is None:
    return True
  if isinstance(attention_scope, str):
    return attention_scope.lower() == "full"
  return False


def _scale_queries(
    queries: jax.Array, q_scale: float | None, kv_cache_dtype: Any
) -> jax.Array:
  """Applies static query quantization and dequantization."""
  if q_scale is None:
    return queries
  scaled = queries / q_scale
  if jnp.issubdtype(kv_cache_dtype, jnp.floating):
    dtype_info = jnp.finfo(kv_cache_dtype)
    scaled = jnp.clip(
        scaled, min=float(dtype_info.min), max=float(dtype_info.max)
    )
  return scaled.astype(kv_cache_dtype).astype(jnp.float32) * q_scale


def _validate_unsupported_options(
    *,
    use_causal_mask: bool,
    sliding_window: int | None,
    use_per_token_scale: bool,
    dynamic_k_scale: jax.Array | None,
    dynamic_v_scale: jax.Array | None,
    cp_group_size: int | None,
    cp_rank: jax.Array | None,
    attention_scope: Any,
    kv_layout: Any,
    keys_dtype: Any,
    values_dtype: Any,
    kv_cache_dtype: Any,
) -> None:
  """Raises NotImplementedError for unsupported options."""
  if not use_causal_mask and sliding_window is not None:
    raise NotImplementedError(
        "Non-causal attention does not support sliding window."
    )
  if (
      use_per_token_scale
      or dynamic_k_scale is not None
      or dynamic_v_scale is not None
  ):
    raise NotImplementedError(
        "Per-token scale is not supported in"
        " batched_ragged_paged_attention_reference."
    )
  if (
      cp_group_size is not None
      or cp_rank is not None
      or not _is_full_attention_scope(attention_scope)
  ):
    raise NotImplementedError(
        "Context Parallel is not supported in"
        " batched_ragged_paged_attention_reference."
    )
  if not _is_head_along_sublane(kv_layout):
    raise NotImplementedError(
        f"kv_layout={kv_layout!r} is not supported in"
        " batched_ragged_paged_attention_reference."
    )
  if jnp.uint8 in (keys_dtype, values_dtype, kv_cache_dtype):
    raise NotImplementedError(
        "Packed uint8 KV is not supported in"
        " batched_ragged_paged_attention_reference."
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "use_causal_mask",
        "sliding_window",
        "soft_cap",
        "mask_value",
        "out_dtype",
        "use_per_token_scale",
        "per_token_scale_dtype",
        "q_scale",
        "k_scale",
        "v_scale",
        "decode_query_size",
        "skip_kv_update",
        "kv_layout",
        "cp_group_size",
        "attention_scope",
        "return_lse",
        "quantize_p",
    ),
)
def batched_ragged_paged_attention_reference(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    attention_sink: jax.Array | None = None,
    *,
    use_causal_mask: bool = True,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = None,
    out_dtype: Any = None,
    use_per_token_scale: bool = False,
    per_token_scale_dtype: Any = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    dynamic_k_scale: jax.Array | None = None,
    dynamic_v_scale: jax.Array | None = None,
    decode_query_size: int = 1,
    skip_kv_update: bool = False,
    kv_layout: Any = None,
    cp_group_size: int | None = None,
    cp_rank: jax.Array | None = None,
    attention_scope: Any = None,
    return_lse: bool = False,
    quantize_p: bool = False,
    **unused_kwargs: Any,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Reference multi-head / grouped-query ragged paged attention in pure JAX.

  Args:
    queries: [total_q_tokens, num_q_heads, head_dim]
    keys: [total_q_tokens, num_kv_heads, head_dim]
    values: [total_q_tokens, num_kv_heads, head_dim]
    kv_cache: [total_pages, page_size, num_kv_heads_x2 // kv_packing,
      kv_packing, head_dim_aligned]
    kv_lens: [max_num_seqs] sequence lengths for each request.
    page_indices: [max_num_seqs * pages_per_seq] page allocation mapping.
    cu_q_lens: [max_num_seqs + 1] cumulative query tokens per request.
    distribution: [3] active counts for [prefill, decode, mixed] batch splits.
    attention_sink: Optional [num_q_heads] sink logits included in softmax
      normalization.
    use_causal_mask: Whether to apply lower-triangular causal masking.
    sm_scale: Softmax scaling factor (typically 1 / sqrt(head_dim)).
    sliding_window: Optional local attention window size.
    soft_cap: Optional tanh logit soft-capping factor.
    out_dtype: Desired output data type.
    q_scale: Optional query quantization scale.
    k_scale: Optional key quantization scale.

  Returns:
    outputs: [total_q_tokens, num_q_heads, head_dim] attention outputs.
    updated_kv_cache: Updated KV cache buffer.
  """
  del per_token_scale_dtype
  _validate_unsupported_options(
      use_causal_mask=use_causal_mask,
      sliding_window=sliding_window,
      use_per_token_scale=use_per_token_scale,
      dynamic_k_scale=dynamic_k_scale,
      dynamic_v_scale=dynamic_v_scale,
      cp_group_size=cp_group_size,
      cp_rank=cp_rank,
      attention_scope=attention_scope,
      kv_layout=kv_layout,
      keys_dtype=keys.dtype,
      values_dtype=values.dtype,
      kv_cache_dtype=kv_cache.dtype,
  )
  if out_dtype is None:
    out_dtype = queries.dtype

  actual_head_dim = queries.shape[-1]
  actual_num_q_heads = queries.shape[1]
  actual_num_kv_heads = keys.shape[1]
  actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads

  if kv_cache.ndim != 5:
    raise ValueError(
        "kv_cache must be 5D, matching get_kv_cache_shape. Got"
        f" {kv_cache.ndim}D with shape {kv_cache.shape}"
    )

  orig_kv_cache = kv_cache
  orig_kv_cache_shape = kv_cache.shape
  total_q_tokens = queries.shape[0]
  if total_q_tokens == 0:
    return queries.astype(out_dtype), orig_kv_cache

  kv_cache, lane_fold = _unfold_kv_cache_if_needed(
      kv_cache, actual_num_kv_heads, actual_head_dim, kv_layout
  )

  (
      total_pages,
      page_size,
      num_kv_heads_x2_per_kv_packing,
      kv_packing,
      head_dim_aligned,
  ) = kv_cache.shape
  num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
  merged_kv = _merge_kv(keys, values, kv_packing=kv_packing)
  max_num_seqs = kv_lens.shape[0]
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  max_kv_len = pages_per_seq * page_size

  # Step 1: Map each token t in [0, total_q_tokens) to its sequence index.
  token_indices = jnp.arange(total_q_tokens)
  seq_idx = jnp.searchsorted(cu_q_lens, token_indices, side="right") - 1
  seq_idx = jnp.clip(seq_idx, 0, max_num_seqs - 1)

  q_start = cu_q_lens[seq_idx]
  q_end = cu_q_lens[seq_idx + 1]
  q_len = q_end - q_start
  q_pos = token_indices - q_start
  token_kv_pos = kv_lens[seq_idx] - q_len + q_pos

  # Determine target page and page offset in kv_cache for each token.
  page_num = token_kv_pos // page_size
  page_idx = page_indices[seq_idx * pages_per_seq + page_num]
  page_offset = token_kv_pos % page_size

  # Mask out invalid / padding tokens beyond active sequence count.
  active_count = distribution[-1]
  valid_token = (token_indices < cu_q_lens[active_count]) & (
      seq_idx < active_count
  )

  if not skip_kv_update:
    # Append dummy pages to absorb invalid token writes safely.
    # Allocating total_q_tokens dummy pages guarantees each invalid token writes
    # to a unique (page_idx, offset) slot, avoiding duplicate-index scatter
    # collisions under deterministic GPU execution flags.
    dummy_pages = jnp.zeros(
        (
            total_q_tokens,
            page_size,
            num_kv_heads_x2_per_kv_packing,
            kv_packing,
            head_dim_aligned,
        ),
        dtype=kv_cache.dtype,
    )
    padded_cache = jnp.concatenate([kv_cache, dummy_pages], axis=0)

    safe_page_idx = jnp.where(
        valid_token, page_idx, total_pages + token_indices
    )
    safe_page_offset = jnp.where(valid_token, page_offset, 0)
    padded_cache = padded_cache.at[safe_page_idx, safe_page_offset].set(
        merged_kv
    )
    updated_kv_cache = padded_cache[:total_pages]
  else:
    updated_kv_cache = kv_cache

  # Step 2: Unpage full K and V tensors for each sequence.
  page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
  seq_kv_pages = updated_kv_cache[page_table]
  flat_kv = seq_kv_pages.reshape(
      max_num_seqs, max_kv_len, num_kv_heads_x2, head_dim_aligned
  )[
      :, :, : actual_num_kv_heads * 2
  ]  # Drop the kv_packing padding heads.

  all_k = flat_kv[:, :, 0::2, :actual_head_dim].astype(jnp.float32)
  all_v = flat_kv[:, :, 1::2, :actual_head_dim].astype(jnp.float32)

  all_k = jnp.repeat(all_k, actual_num_q_heads_per_kv_head, axis=2)
  all_v = jnp.repeat(all_v, actual_num_q_heads_per_kv_head, axis=2)

  scaled_queries = _scale_queries(queries, q_scale, kv_cache.dtype)
  if k_scale is not None:
    all_k = all_k * k_scale
  if v_scale is not None:
    all_v = all_v * v_scale

  # Step 3: Compute attention per query token.
  token_fn = functools.partial(
      _compute_single_token,
      all_k=all_k,
      all_v=all_v,
      kv_lens=kv_lens,
      sm_scale=sm_scale,
      soft_cap=soft_cap,
      use_causal_mask=use_causal_mask,
      sliding_window=sliding_window,
      mask_value=-1e30 if mask_value is None else mask_value,
      attention_sink=attention_sink,
      quantize_p=quantize_p,
      kv_cache_dtype=kv_cache.dtype,
      out_dtype=out_dtype,
      max_kv_len=max_kv_len,
  )
  token_outputs, token_lses = jax.vmap(token_fn)(
      token_indices, seq_idx, scaled_queries, token_kv_pos
  )
  outputs = jnp.where(
      valid_token[:, None, None], token_outputs, jnp.zeros_like(token_outputs)
  )

  returned_kv_cache = (
      orig_kv_cache
      if skip_kv_update
      else _refold_kv_cache_if_needed(
          updated_kv_cache,
          orig_kv_cache_shape,
          actual_num_kv_heads,
          actual_head_dim,
          lane_fold,
      )
  )

  if return_lse:
    lse = jnp.where(
        valid_token[:, None], token_lses, jnp.full_like(token_lses, -jnp.inf)
    )
    return outputs, returned_kv_cache, lse

  return outputs, returned_kv_cache
