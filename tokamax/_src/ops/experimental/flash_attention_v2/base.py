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
"""Base class and plain-JAX reference for varlen Flash Attention v2."""

from collections.abc import Sequence
import math
from typing import Any, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops import op

type HeadValue = float | int | Float[Array, ""] | Float[Array, "H"]


def _broadcast_head_value(
    value: HeadValue | None,
    num_heads: int,
    *,
    gqa_ratio: int = 1,
    name: str,
) -> jax.Array | None:
  """Broadcasts a scalar or 1D per-head value to shape `[num_heads]`."""
  if value is None:
    return None
  arr = jnp.asarray(value, dtype=jnp.float32)
  if arr.ndim == 0:
    return jnp.full((num_heads,), arr, dtype=jnp.float32)
  expected_kv = num_heads // gqa_ratio
  if arr.ndim == 1 and arr.shape[0] == num_heads:
    return arr
  if gqa_ratio > 1 and arr.ndim == 1 and arr.shape[0] == expected_kv:
    return jnp.repeat(arr, gqa_ratio, axis=0)
  raise ValueError(
      f"{name} must be a scalar or 1D array of length {expected_kv}"
      + (f" or {num_heads}" if gqa_ratio > 1 else "")
      + f", got shape {arr.shape}."
  )


def reference_flash_attention_v2(
    q: Float[Array, "Tq Hq D"],
    k: Float[Array, "Tkv Hkv D"],
    v: Float[Array, "Tkv Hkv D"],
    cu_seqlens_q: Int[Array, "B_plus_1"],
    cu_seqlens_kv: Int[Array, "B_plus_1"],
    *,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    sm_scale: float | None = None,
    logits_soft_cap: float = 0.0,
    mask_value: float | None = None,
    q_scale: HeadValue | None = None,
    k_scale: HeadValue | None = None,
    v_scale: HeadValue | None = None,
    attention_sink: HeadValue | None = None,
) -> Float[Array, "Tq Hq D"]:
  """Pure-JAX reference implementation of packed varlen Flash Attention v2."""
  t_q, num_q_heads, head_dim = q.shape
  t_kv, num_kv_heads, _ = k.shape
  if t_q == 0:
    return jnp.zeros_like(q)

  out_dtype = q.dtype
  gqa_ratio = num_q_heads // num_kv_heads
  qf = q.astype(jnp.float32)
  kf = jnp.repeat(k.astype(jnp.float32), gqa_ratio, axis=1)
  vf = jnp.repeat(v.astype(jnp.float32), gqa_ratio, axis=1)

  scale = (head_dim**-0.5) if sm_scale is None else sm_scale
  scores = jnp.einsum(
      "qhd,khd->hqk", qf, kf, precision=jax.lax.Precision.HIGHEST
  )
  head_scale = jnp.full((num_q_heads,), scale, dtype=jnp.float32)
  qs = _broadcast_head_value(q_scale, num_q_heads, name="q_scale")
  ks = _broadcast_head_value(
      k_scale, num_q_heads, gqa_ratio=gqa_ratio, name="k_scale"
  )
  if qs is not None:
    head_scale = head_scale * qs
  if ks is not None:
    head_scale = head_scale * ks
  scores = scores * head_scale[:, None, None]

  if logits_soft_cap > 0.0:
    scores = logits_soft_cap * jnp.tanh(scores / logits_soft_cap)

  cu_q = cu_seqlens_q.astype(jnp.int32)
  cu_kv = cu_seqlens_kv.astype(jnp.int32)

  # Map each query and key token to its owning non-empty segment.
  q_pos = jnp.arange(t_q, dtype=jnp.int32)
  in_q_seg = (q_pos[:, None] >= cu_q[:-1][None, :]) & (
      q_pos[:, None] < cu_q[1:][None, :]
  )
  q_valid = jnp.any(in_q_seg, axis=-1)
  q_seg = jnp.argmax(in_q_seg, axis=-1)
  q_rel = q_pos - cu_q[q_seg]
  q_len = cu_q[q_seg + 1] - cu_q[q_seg]
  q_kv_len = cu_kv[q_seg + 1] - cu_kv[q_seg]

  kv_pos = jnp.arange(t_kv, dtype=jnp.int32)
  in_kv_seg = (kv_pos[:, None] >= cu_kv[:-1][None, :]) & (
      kv_pos[:, None] < cu_kv[1:][None, :]
  )
  kv_valid = jnp.any(in_kv_seg, axis=-1)
  kv_seg = jnp.argmax(in_kv_seg, axis=-1)
  kv_rel = kv_pos - cu_kv[kv_seg]

  same_seq = q_valid[:, None] & kv_valid[None, :] & (
      q_seg[:, None] == kv_seg[None, :]
  )

  # Bottom-right aligned causal and sliding-window bounds within each sequence.
  center = q_rel[:, None] + (q_kv_len - q_len)[:, None]
  visible = jnp.ones((t_q, t_kv), dtype=jnp.bool_)
  if causal:
    visible = visible & (kv_rel[None, :] <= center)
  window_left, window_right = window_size
  if window_left >= 0:
    visible = visible & (kv_rel[None, :] >= center - window_left)
  if window_right >= 0:
    visible = visible & (kv_rel[None, :] <= center + window_right)

  # Cross-sequence positions are always -inf; intra-sequence masked positions
  # receive `mask_value` (None defaults to -inf).
  fill_value = -math.inf if mask_value is None else mask_value
  masked_scores = jnp.where(
      visible[None, :, :],
      scores,
      jnp.asarray(fill_value, dtype=jnp.float32),
  )
  masked_scores = jnp.where(same_seq[None, :, :], masked_scores, -jnp.inf)

  sink = _broadcast_head_value(
      attention_sink, num_q_heads, name="attention_sink"
  )
  if sink is not None:
    sink_col = jnp.broadcast_to(sink[:, None, None], (num_q_heads, t_q, 1))
    all_scores = jnp.concatenate((masked_scores, sink_col), axis=-1)
    has_any = jnp.any(jnp.isfinite(all_scores), axis=-1, keepdims=True)
    safe_scores = jnp.where(has_any, all_scores, 0.0)
    probs = jax.nn.softmax(safe_scores, axis=-1)[..., :-1]
    probs = jnp.where(has_any, probs, 0.0)
  else:
    has_any = jnp.any(jnp.isfinite(masked_scores), axis=-1, keepdims=True)
    safe_scores = jnp.where(has_any, masked_scores, 0.0)
    probs = jax.nn.softmax(safe_scores, axis=-1)
    probs = jnp.where(has_any, probs, 0.0)

  out = jnp.einsum(
      "hqk,khd->qhd", probs, vf, precision=jax.lax.Precision.HIGHEST
  )
  vs = _broadcast_head_value(
      v_scale, num_q_heads, gqa_ratio=gqa_ratio, name="v_scale"
  )
  if vs is not None:
    out = out * vs[None, :, None]

  out = jnp.where(q_valid[:, None, None], out, 0.0)
  return out.astype(out_dtype)


class FlashAttentionV2[C](
    op.Op[Any, jax.Array, None, C, Any]
):
  """Tokamax operator for Q-block pipelined varlen Flash Attention v2."""

  @jaxtyping.jaxtyped
  def bind(
      self,
      q: Float[Array, "Tq Hq D"],
      k: Float[Array, "Tkv Hkv D"],
      v: Float[Array, "Tkv Hkv D"],
      cu_seqlens_q: Int[Array, "B_plus_1"],
      cu_seqlens_kv: Int[Array, "B_plus_1"],
      *,
      causal: bool = True,
      window_size: Sequence[int] = (-1, -1),
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      q_scale: HeadValue | None = None,
      k_scale: HeadValue | None = None,
      v_scale: HeadValue | None = None,
      attention_sink: HeadValue | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    if k.shape != v.shape:
      raise ValueError(f"k and v must have the same shape, got {k.shape} vs {v.shape}.")
    if q.shape[2] != k.shape[2]:
      raise ValueError(
          f"q and k head dimensions must match, got {q.shape[2]} vs {k.shape[2]}."
      )
    query_heads, kv_heads = q.shape[1], k.shape[1]
    if kv_heads <= 0 or query_heads <= 0 or query_heads % kv_heads != 0:
      raise ValueError(
          f"Query heads ({query_heads}) must be a positive multiple of KV heads"
          f" ({kv_heads})."
      )
    if cu_seqlens_q.shape != cu_seqlens_kv.shape or cu_seqlens_q.ndim != 1:
      raise ValueError(
          "cu_seqlens_q and cu_seqlens_kv must have the same 1D shape, got"
          f" {cu_seqlens_q.shape} and {cu_seqlens_kv.shape}."
      )
    if cu_seqlens_q.shape[0] < 2:
      raise ValueError(
          "cu_seqlens must contain at least 2 entries (at least one sequence),"
          f" got shape {cu_seqlens_q.shape}."
      )
    if cu_seqlens_q.dtype != jnp.int32 or cu_seqlens_kv.dtype != jnp.int32:
      raise ValueError(
          "cu_seqlens_q and cu_seqlens_kv must be int32, got"
          f" {cu_seqlens_q.dtype} and {cu_seqlens_kv.dtype}."
      )
    if len(window_size) != 2 or window_size[0] < -1 or window_size[1] < -1:
      raise ValueError(
          f"window_size must be a 2-tuple of integers >= -1, got {window_size}."
      )
    window_size = (int(window_size[0]), int(window_size[1]))
    if sm_scale is not None and (not math.isfinite(sm_scale) or sm_scale <= 0):
      raise ValueError(f"sm_scale must be finite and positive, got {sm_scale}.")
    if not math.isfinite(logits_soft_cap) or logits_soft_cap < 0:
      raise ValueError(
          f"logits_soft_cap must be finite and nonnegative, got {logits_soft_cap}."
      )
    if mask_value is not None and (
        math.isnan(mask_value) or mask_value == math.inf
    ):
      raise ValueError(
          f"mask_value must be None, finite, or -inf, got {mask_value}."
      )
    if return_residuals:
      raise NotImplementedError("return_residuals=True is not supported.")

    return super().bind(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        causal=causal,
        window_size=window_size,
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_sink=attention_sink,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "Tq Hq D"],
      k: Float[Array, "Tkv Hkv D"],
      v: Float[Array, "Tkv Hkv D"],
      cu_seqlens_q: Int[Array, "B_plus_1"],
      cu_seqlens_kv: Int[Array, "B_plus_1"],
      *,
      causal: bool = True,
      window_size: Sequence[int] = (-1, -1),
      sm_scale: float | None = None,
      logits_soft_cap: float = 0.0,
      mask_value: float | None = None,
      q_scale: HeadValue | None = None,
      k_scale: HeadValue | None = None,
      v_scale: HeadValue | None = None,
      attention_sink: HeadValue | None = None,
      return_residuals: bool = False,
      config: C,
  ) -> tuple[Float[Array, "Tq Hq D"], None]:
    del return_residuals, config
    return (
        reference_flash_attention_v2(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            causal=causal,
            window_size=window_size,
            sm_scale=sm_scale,
            logits_soft_cap=logits_soft_cap,
            mask_value=mask_value,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            attention_sink=attention_sink,
        ),
        None,
    )
