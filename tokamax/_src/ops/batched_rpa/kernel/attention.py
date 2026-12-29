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
"""Stateless FlashAttention math, QK masking, and online-softmax updates."""

from collections.abc import Sequence

import jax
from jax import lax
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import utils


def _scaled_sink(sink: jax.Array, *, cfgs: configs.RpaConfigs) -> jax.Array:
  """Scales sink into softmax_log_scale units, rounded to the score dtype."""
  # Keep `m_next` representable in `score_dtype` so `m_next.astype(qk.dtype)` in
  # `qk_softmax_step` is lossless and `alpha` and `p` use the exact same shift.
  return (
      (sink * cfgs.softmax_log_scale)
      .astype(cfgs.layout.score_dtype)
      .astype(cfgs.layout.softmax_acc_dtype)
  )


def init_softmax_values(
    sink: jax.Array | None,
    *,
    cfgs: configs.RpaConfigs,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns initial `(m, l, acc)` arrays prior to schedule execution."""
  dtype = cfgs.layout.softmax_acc_dtype
  if sink is None:
    m = jnp.full(cfgs.lm_scratch_shape, -jnp.inf, dtype=dtype)
    l = jnp.zeros(cfgs.lm_scratch_shape, dtype=dtype)
  else:
    m = jnp.concat([_scaled_sink(sink, cfgs=cfgs)] * cfgs.bq_sz, axis=1)
    l = jnp.full(cfgs.lm_scratch_shape, cfgs.fp8_p_scale, dtype=dtype)
  acc = jnp.zeros(cfgs.acc_scratch_shape, dtype=dtype)
  return m, l, acc


def _lane_gather(operand: jax.Array, indices: jax.Array) -> jax.Array:
  """Gathers elements along the minor axis: `operand[..., indices[i]]`."""
  rank = operand.ndim
  lanes = indices.shape[0]
  coords = jnp.broadcast_to(indices, (*operand.shape[:-1], lanes))[..., None]
  batching = tuple(range(rank - 1))
  dimension_numbers = jax.lax.GatherDimensionNumbers(
      offset_dims=(),
      collapsed_slice_dims=(rank - 1,),
      start_index_map=(rank - 1,),
      operand_batching_dims=batching,
      start_indices_batching_dims=batching,
  )
  return lax.gather(
      operand,
      coords,
      dimension_numbers=dimension_numbers,
      slice_sizes=(1,) * rank,
      unique_indices=False,
      mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
  )


def expand_page_bitmask(
    page_bitmask_vref: jax.Ref | jax.Array,
    *,
    cfgs: configs.RpaConfigs,
) -> list[jax.Array]:
  """Expands each lane's page bitmask words from pages to KV tokens.

  Hoist this once per KV tile (before iterating over query subchunks) so the
  per-lane `page_words -> kv_words` gathers are not repeated per subchunk.

  Args:
    page_bitmask_vref: `[batch, num_sublanes, num_lanes]` page words; row 0 of
      each lane holds the `bkv_p` page words of the lane's KV tile.
    cfgs: Configuration of the kernel.

  Returns:
    Per-lane `int32[num_sublanes, bkv_sz]` arrays of KV-token bitmask words.
  """
  assert cfgs.bkv_p <= cfgs.layout.num_lanes
  b = cfgs.batch_size
  s = cfgs.bkv_sz
  num_lanes = cfgs.layout.num_lanes
  num_sublanes = cfgs.layout.num_sublanes
  page_size = cfgs.serve.page_size
  page_shift = cfgs.serve.page_size_log2

  # Map each 128-lane chunk of KV tokens to its page index (pos // page_size).
  page_idx_chunks = []
  if page_size > 1:
    lanes = jnp.arange(num_lanes, dtype=jnp.int32)
    for chunk in range(pl.cdiv(s, num_lanes)):
      kv_pos = chunk * num_lanes + lanes
      page_idx_chunks.append(lax.shift_right_logical(kv_pos, page_shift))

  kv_words_per_lane = []
  for b_idx in range(b):
    # Row 0 holds this lane's page bitmasks; broadcast to a full TPU sublane
    # tile `(num_sublanes, num_lanes)` before gathering across lanes.
    page_words = jnp.broadcast_to(
        page_bitmask_vref[b_idx, 0:1, :], (num_sublanes, num_lanes)
    )
    if page_size == 1:
      kv_words = page_words[:, :s]
    else:
      kv_words = jnp.concatenate(
          [_lane_gather(page_words, idx) for idx in page_idx_chunks], axis=1
      )[:, :s]
    kv_words_per_lane.append(kv_words)
  return kv_words_per_lane


def _build_page_bitmask_qk_mask(
    *,
    b: int,
    bq_start: int,
    tq: int,
    s: int,
    causal_offset: Sequence[jax.Array],
    q_idx_base: Sequence[jax.Array],
    page_bitmask_kv_words: Sequence[jax.Array],
    cfgs: configs.RpaConfigs,
) -> list[jax.Array]:
  """Intersects the causal mask with pre-expanded per-query page bitmasks.

  Bit `t` of a page word lets query `t` of its sequence attend that page; the
  causal mask trims the page each query is still filling. Both masks are built
  once per query token and then repeated across the token's query heads.

  Shape flow (e.g. 8 tokens x 12 heads = 96 rows, 128 pages x 4 = 512 keys):

                   K^T (512 keys = 128 pages x 4 tokens)
                 +---------+---------+-----+---------+
                 | Page 0  | Page 1  | ... | Page127 |
                 +---------+---------+-----+---------+
   page_bitmask: | word 0  | word 1  | ... | word127 | (bit t = Tok t)
                 +---------+---------+-----+---------+
                      |         |               |  stretch x4 tokens/page
   Q (96 rows)        v         v               v
  +------------+ +---------+---------+-----+---------+
  | Tok 0 (12h)| | bit 0 & | bit 0 & | ... | bit 0 & |
  |   H0..H11  | | causal  | causal  |     | causal  |  1) build (8, 512)
  +------------+ +---------+---------+-----+---------+     once per token
  | Tok 1 (12h)| | bit 1 & | bit 1 & | ... | bit 1 & |  2) repeat x12 heads
  |   H0..H11  | | causal  | causal  |     | causal  |     -> bool[1, 96, 512]
  +------------+ +---------+---------+-----+---------+

  Args:
    b: Number of batch lanes.
    bq_start: Offset of this query subchunk within its Q block.
    tq: Query rows in this subchunk (query tokens times aligned q heads).
    s: KV tile size in tokens.
    causal_offset: Per-lane `k_pos - q_pos` of the KV tile and Q block.
    q_idx_base: Per-lane index of the Q block's first query in its sequence.
    page_bitmask_kv_words: Per-lane `int32[num_sublanes, s]` arrays from
      `expand_page_bitmask`.
    cfgs: Configuration of the kernel.

  Returns:
    Per-lane `bool[1, tq, s]` masks.
  """
  num_sublanes = cfgs.layout.num_sublanes
  aligned_g = cfgs.aligned_num_q_heads_per_kv_head
  assert tq % aligned_g == 0
  bq_c = tq // aligned_g

  q_iota = lax.broadcasted_iota(jnp.int32, (bq_c, 1), 0)
  kv_iota = lax.broadcasted_iota(jnp.int32, (1, s), 1)

  masks = []
  for b_idx in range(b):
    kv_words = page_bitmask_kv_words[b_idx]
    assert kv_words.shape == (num_sublanes, s)
    if bq_c <= num_sublanes:
      kv_words = kv_words[:bq_c, :]
    else:
      kv_words = jnp.tile(kv_words, (pl.cdiv(bq_c, num_sublanes), 1))[:bq_c, :]

    q_idx = q_idx_base[b_idx] + bq_start + q_iota
    q_bits = jnp.where(
        (q_idx >= 0) & (q_idx < 32),
        jnp.int32(1) << jnp.clip(q_idx, 0, 31),
        0,
    )
    picked = jnp.bitwise_and(kv_words, q_bits) != 0
    causal = q_iota >= kv_iota + (causal_offset[b_idx] - bq_start)
    mask_q = picked & causal
    if aligned_g > 1:
      # Cast through int32: Mosaic TPU rejects non-noop i1 reshapes from repeat.
      mask_b = (jnp.repeat(mask_q.astype(jnp.int32), aligned_g, axis=0) != 0)[
          None, :, :
      ]
    else:
      mask_b = mask_q[None, :, :]
    masks.append(mask_b)
  return masks


def build_qk_mask(
    shape: tuple[int, int, int, int],
    *,
    bq_start: int,
    causal_offset: Sequence[jax.Array],
    k_min: Sequence[jax.Array] | None = None,
    k_max: Sequence[jax.Array] | None = None,
    q_idx_base: Sequence[jax.Array] | None = None,
    page_bitmask_kv_words: Sequence[jax.Array] | None = None,
    cfgs: configs.RpaConfigs,
) -> list[jax.Array]:
  """Builds the per-batch-lane QK masks.

  Causal attention combines the causal, sliding-window, and `[k_min, k_max)`
  masks. With `has_page_bitmask`, the causal mask is also intersected with
  per-query page bitmasks. Non-causal attention bounds keys by `k_max` only.

  Args:
    shape: `(batch, k_heads, tq, s)` attention tile shape.
    bq_start: Offset of this query subchunk within its Q block.
    causal_offset: Per-lane `k_pos - q_pos` of the KV tile and Q block.
    k_min: Optional per-lane lower KV bound; `None` leaves the start unbounded.
    k_max: Optional per-lane upper KV bound; required for non-causal attention,
      `None` leaves the end unbounded in causal attention.
    q_idx_base: Per-lane index of the Q block's first query in its sequence.
      Required when `cfgs.serve.has_page_bitmask` is `True`; ignored otherwise.
    page_bitmask_kv_words: Per-lane `int32[num_sublanes, s]` KV-token bitmask
      words from `expand_page_bitmask`. Required when
      `cfgs.serve.has_page_bitmask` is `True`; ignored otherwise.
    cfgs: Configuration of the kernel.

  Returns:
    Per-lane `bool[1, tq, s]` masks.
  """
  b, _, tq, s = shape

  if cfgs.serve.has_page_bitmask:
    # `validate_inputs` limits page bitmasks to causal AttentionScope.FULL
    # without a sliding window, where `k_min` and `k_max` are unset.
    assert cfgs.model.causal and cfgs.model.sliding_window is None
    assert cfgs.bkv_p <= cfgs.layout.num_lanes
    assert k_min is None and k_max is None
    assert q_idx_base is not None and page_bitmask_kv_words is not None
    assert len(page_bitmask_kv_words) == b
    return _build_page_bitmask_qk_mask(
        b=b,
        bq_start=bq_start,
        tq=tq,
        s=s,
        causal_offset=causal_offset,
        q_idx_base=q_idx_base,
        page_bitmask_kv_words=page_bitmask_kv_words,
        cfgs=cfgs,
    )

  # Keep iotas as rank-3 tensors with singleton dims to avoid allocating a
  # (k_heads, tq, s) integer tensor for q_iota - kv_iota.
  kv_iota = lax.broadcasted_iota(jnp.int32, (1, 1, s), 2)

  if not cfgs.model.causal:
    # Every query sees its sequence's whole KV range: the scheduler sets `k_max`
    # to the sequence's KV length minus this tile's start. Sliding window and
    # attention scopes are rejected for non-causal in `validate_inputs`.
    assert k_max is not None
    return [
        jnp.broadcast_to(kv_iota < k_max[b_idx], (1, tq, s))
        for b_idx in range(b)
    ]

  q_iota = lax.broadcasted_iota(jnp.int32, (1, tq, 1), 1)
  q_iota //= cfgs.aligned_num_q_heads_per_kv_head

  masks = []
  for b_idx in range(b):
    offset = causal_offset[b_idx] - bq_start
    kv_bound = kv_iota + offset
    mask_b = q_iota >= kv_bound
    if (sliding_window := cfgs.model.sliding_window) is not None:
      mask_b = jnp.logical_and(mask_b, q_iota < kv_bound + sliding_window)
    if k_min is not None:
      mask_b = jnp.logical_and(mask_b, kv_iota >= k_min[b_idx])
    if k_max is not None:
      mask_b = jnp.logical_and(mask_b, kv_iota < k_max[b_idx])
    masks.append(mask_b)

  return masks


def _scale_scores(
    qk: jax.Array,
    k_scale: jax.Array | float | None,
    *,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
  """Scales f32 scores into cfgs.softmax_log_scale units, in the output dtype.

  One static multiply applies every scale. With an 8-bit qk it runs after the
  cast to the output dtype, which is cheaper than an f32 multiply on the full
  score tile; the extra rounding is small next to the 8-bit quantization error.
  """
  score_dtype = cfgs.layout.score_dtype
  if cfgs.serve.per_token_scale and not cfgs.use_mxu_k_scale:
    assert isinstance(k_scale, jax.Array)
    qk *= k_scale
  log_scale = cfgs.softmax_log_scale
  if cfgs.model.soft_cap is not None:
    soft_cap = cfgs.model.soft_cap
    qk = (soft_cap * log_scale) * jnp.tanh(qk * (cfgs.score_scale / soft_cap))
    return qk.astype(score_dtype)
  if cfgs.serve.qk_is_8bit:
    return qk.astype(score_dtype) * (cfgs.score_scale * log_scale)
  return (qk * (cfgs.score_scale * log_scale)).astype(score_dtype)


def _qk_block_scaled_with_k_scale(
    q: jax.Array,
    k: jax.Array,
    k_scale: jax.Array,
) -> jax.Array:
  """Computes `Q @ K^T` with per-token `e8m0` `k_scale` applied on the MXU."""
  b, k_heads, m, d = q.shape
  s = k.shape[-1]
  pad_m = (-m) % 16
  m_padded = m + pad_m
  q_dt = jnp.dtype(q.dtype)
  if q_dt in block_scaled.DTYPES:
    matmul_dtype = q_dt
    x_scale_shape = block_scaled.packed_lhs_scale_shape(
        m_padded, d, dtype=matmul_dtype
    )
    x_scale = pltpu.bitcast(
        jnp.full(x_scale_shape, 127, dtype=jnp.uint8),
        jnp.float8_e8m0fnu,
    )
  else:
    matmul_dtype = jnp.dtype(jnp.float8_e4m3fn)
    x_scale = None
  scale_rows = block_scaled.kernel_scale_rows(d, dtype=matmul_dtype)

  out_b = []
  for b_idx in range(b):
    out_h = []
    for h_idx in range(k_heads):
      q_2d = q[b_idx, h_idx]
      if pad_m:
        q_2d = jnp.pad(q_2d, ((0, pad_m), (0, 0)))
      w_scale = jnp.broadcast_to(k_scale[b_idx, h_idx], (scale_rows, s))
      prod = block_scaled.matmul(
          q_2d,
          k[b_idx, h_idx],
          w_scale,
          matmul_dtype=matmul_dtype,
          acc_dtype=jnp.float32,
          x_scale=x_scale,
      )
      if pad_m:
        prod = prod[:m]
      out_h.append(prod)
    out_b.append(jnp.stack(out_h, axis=0))
  return jnp.stack(out_b, axis=0)


def qk_softmax_step(
    q: jax.Array,  # [B, H_kv, TQ, D]
    k: jax.Array,  # [B, H_kv, D, S] (SEQ) or [B, H_kv, S, D] (HEAD)
    m_prev: jax.Array,  # [H_kv, TQ, 128]
    l_prev: jax.Array,  # [H_kv, TQ, 128]
    is_last_k: Sequence[jax.Array | bool],
    *,
    custom_mask: Sequence[jax.Array] | None,
    cfgs: configs.RpaConfigs,
    k_scale: jax.Array | float | None = None,
    attention_sink: jax.Array | None = None,
) -> tuple[
    jax.Array,
    list[jax.Array],
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Computes `QK^T`, applies masking/scaling, and advances online `(m, l)`."""
  b, k_heads, tq, h_size = q.shape
  softmax_acc_dtype = cfgs.layout.softmax_acc_dtype

  if cfgs.serve.scale_q is not None:
    if float(cfgs.serve.scale_q) != 1.0:
      q = q / cfgs.serve.scale_q
    if jnp.issubdtype(k.dtype, jnp.floating):
      dtype_info = jnp.finfo(k.dtype)
      q = jnp.clip(q, min=float(dtype_info.min), max=float(dtype_info.max))
    q = q.astype(k.dtype)

  if cfgs.use_mxu_k_scale:
    assert isinstance(k_scale, jax.Array)
    qk = _qk_block_scaled_with_k_scale(q, k, k_scale)
  elif cfgs.is_seq_along_lane:
    s = k.shape[-1]
    qk = lax.dot(
        q.reshape(-1, tq, h_size),
        k.reshape(-1, h_size, s),
        dimension_numbers=(([2], [1]), ([0], [0])),
        preferred_element_type=jnp.float32,
    ).reshape(b, k_heads, tq, s)
  else:
    s = k.shape[-2]
    qk = lax.dot(
        q.reshape(-1, tq, h_size),
        k.reshape(-1, s, h_size),
        dimension_numbers=(([2], [2]), ([0], [0])),
        preferred_element_type=jnp.float32,
    ).reshape(b, k_heads, tq, s)

  qk = _scale_scores(qk, k_scale, cfgs=cfgs)
  exp = jnp.exp2 if cfgs.use_base2_softmax else jnp.exp

  mask_stacked = None
  if cfgs.serve.has_page_bitmask and custom_mask is not None:
    # A sparse page bitmask can mask every key in a KV tile (or every tile of a
    # sequence). Using -inf prevents finite `mask_value` from giving p = 1.0 on
    # all-masked rows, while guarding the `exp` inputs avoids `(-inf) - (-inf)`
    # NaNs and keeps `exp` inputs finite on TPU.
    mask_stacked = jnp.stack(custom_mask, axis=0)
    qk = jnp.where(mask_stacked, qk, -jnp.inf)
  elif custom_mask is not None:
    qk_masked = [
        jnp.where(custom_mask[b_idx], qk[b_idx], cfgs.model.mask_value)
        for b_idx in range(cfgs.block.batch_size)
    ]
    qk = jnp.stack(qk_masked, axis=0)

  m_curr = jnp.max(qk, axis=-1, keepdims=True).astype(softmax_acc_dtype)
  alpha_list = []
  m_next_list = []
  m_reset = (
      -jnp.inf
      if attention_sink is None
      else _scaled_sink(attention_sink, cfgs=cfgs)
  )

  for b_idx in range(cfgs.block.batch_size):
    m_curr_b = m_curr[b_idx]
    m_next_b = jnp.maximum(m_prev, m_curr_b)
    if cfgs.serve.has_page_bitmask:
      valid_alpha = (m_prev > -jnp.inf) & (m_next_b > -jnp.inf)
      alpha_b = jnp.where(
          valid_alpha,
          exp(jnp.where(valid_alpha, m_prev - m_next_b, 0.0)),
          0.0,
      )
    else:
      alpha_b = exp(m_prev - m_next_b)
    alpha_list.append(alpha_b)
    m_next_list.append(m_next_b)
    m_prev = jnp.where(is_last_k[b_idx], m_reset, m_next_b)

  m_next = jnp.stack(m_next_list, axis=0)
  # Keep the full [B, H_kv, TQ, S] score tile and its `exp` in `score_dtype`
  # to avoid doubling score-tile VREGs; `m`/`l`/`acc` and `alpha` stay in
  # `softmax_acc_dtype`.
  m_next_score = m_next.astype(qk.dtype)
  if mask_stacked is not None:
    p = jnp.where(
        mask_stacked,
        exp(
            jnp.where(
                mask_stacked,
                qk - utils.broadcast_minor(m_next_score, qk.shape),
                0.0,
            )
        ),
        0.0,
    )
  else:
    p = exp(qk - utils.broadcast_minor(m_next_score, qk.shape))
  if cfgs.use_fp8_p_scaling:
    # Scales P and l by 256x to avoid FP8 underflow; cancels in o / l.
    p = p * jnp.asarray(cfgs.fp8_p_scale, dtype=p.dtype)
  p_rowsum = jnp.sum(p, axis=-1, keepdims=True, dtype=softmax_acc_dtype)

  l_next_list = []
  l_reset = 0.0 if attention_sink is None else cfgs.fp8_p_scale
  for b_idx in range(cfgs.block.batch_size):
    l_next_b = alpha_list[b_idx] * l_prev + p_rowsum[b_idx]
    l_next_list.append(l_next_b)
    if cfgs.fuse_accum or attention_sink is not None:
      l_prev = jnp.where(is_last_k[b_idx], l_reset, l_next_b)
    else:
      l_prev = l_next_b

  l_next = jnp.stack(l_next_list, axis=0)
  return p, alpha_list, m_next, l_next, m_prev, l_prev


def pv_step(
    p: jax.Array,  # [B, H_kv, TQ, S]
    v: jax.Array,  # [B, H_kv, D, S] (SEQ) or [B, H_kv, S, D] (HEAD)
    alpha_list: list[jax.Array],
    o_prev: jax.Array,  # [H_kv, TQ, D]
    is_last_k: Sequence[jax.Array | bool],
    *,
    cfgs: configs.RpaConfigs,
    v_scale: jax.Array | float | None = None,
    attention_sink: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Computes `PV` and rescales/accumulates into `o_prev` across batch lanes."""
  b, k_heads, tq, s = p.shape
  softmax_acc_dtype = cfgs.layout.softmax_acc_dtype

  if cfgs.serve.per_token_scale:
    assert isinstance(v_scale, jax.Array)
    v_sc = v_scale[:, :, jnp.newaxis, :]
    p = p.astype(v_sc.dtype) * v_sc

  if cfgs.serve.quantize_p:
    p = p.astype(v.dtype)

  if cfgs.is_seq_along_lane:
    h_size = v.shape[-2]
    pv = lax.dot(
        p.reshape(-1, tq, s),
        v.reshape(-1, h_size, s),
        dimension_numbers=(([2], [2]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
  else:
    h_size = v.shape[-1]
    pv = lax.dot(
        p.reshape(-1, tq, s),
        v.reshape(-1, s, h_size),
        dimension_numbers=(([2], [1]), ([0], [0])),
        preferred_element_type=jnp.float32,
    )
  pv = pv.astype(softmax_acc_dtype).reshape(b, k_heads, tq, h_size)

  if not cfgs.serve.per_token_scale and cfgs.serve.scale_v is not None:
    pv *= cfgs.serve.scale_v

  o_next_list = []
  for b_idx in range(cfgs.block.batch_size):
    alpha_b = utils.broadcast_minor(alpha_list[b_idx], o_prev.shape)
    o_next_b = alpha_b * o_prev + pv[b_idx]
    o_next_list.append(o_next_b)
    if cfgs.fuse_accum or attention_sink is not None:
      o_prev = jnp.where(is_last_k[b_idx], 0.0, o_next_b)
    else:
      o_prev = o_next_b
  o_next = jnp.stack(o_next_list, axis=0)
  return o_next, o_prev


def normalize_out(
    batch_acc: jax.Array,
    batch_l: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
  """Divides accumulated `PV` sum `batch_acc` by softmax denominator `batch_l`."""
  batch_l_bcast = utils.broadcast_minor(batch_l, batch_acc.shape)
  if cfgs.serve.has_page_bitmask:
    # A query with zero selected pages across all KV tiles has `batch_acc == 0`
    # and `batch_l == 0`; divide by 1 so it returns finite zeros instead of NaN.
    batch_l_bcast = jnp.where(batch_l_bcast > 0.0, batch_l_bcast, 1.0)
  # ~12-bit f32 reciprocal suffices for lower-precision outputs (and
  # `reciprocal(..., approx=True)` only accepts f32).
  if (
      batch_l_bcast.dtype == jnp.float32
      and cfgs.serve.dtype_out != jnp.float32
  ):
    result = batch_acc * pltpu.reciprocal(batch_l_bcast, approx=True)
  else:
    result = lax.div(batch_acc, batch_l_bcast)
  return result.astype(cfgs.serve.dtype_out)


def compute_lse(
    batch_m: jax.Array, batch_l: jax.Array, *, cfgs: configs.RpaConfigs
) -> jax.Array:
  """Natural-log LSE `m + log(max(l, 1e-9))` for partial-attention merges."""
  m = batch_m
  if cfgs.use_base2_softmax:
    m = m / cfgs.softmax_log_scale
  l = batch_l * (1.0 / cfgs.fp8_p_scale) if cfgs.use_fp8_p_scaling else batch_l
  return m + jnp.log(jnp.maximum(l, 1e-9))
