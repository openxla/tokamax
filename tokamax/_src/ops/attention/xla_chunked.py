# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""XLA implementation of chunked scaled dot-product attention (https://arxiv.org/abs/2112.05682).

It allows XLA Attention to use memory linearly wrt the sequence length, plus it
gives more similar numerics to FlashAttention.
"""

import dataclasses
import functools
from typing import override
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src import precision as precision_lib
from tokamax._src import quantization
from tokamax._src import shape as shape_lib
from tokamax._src.ops import op
from tokamax._src.ops.attention import base

Mask = base.Mask
QArray = base.QArray
PagingInfo = base.PagingInfo


@jaxtyping.jaxtyped
def _attend_chunk(
    q: Float[Array, "*B T H D"],
    k: Float[Array, "*B t #H D"],
    v: Float[Array, "*B t #H d"],
    accum: Float[Array, "*B T H d"],
    x_max: Float[Array, "*B H T"],
    denom: Float[Array, "*B H T"],
    *,
    precision: tuple[jax.lax.DotAlgorithmPreset, jax.lax.DotAlgorithmPreset],
    logits_dtype: jnp.dtype,
    logits_scale: float,
    bias: Float[Array, "*#B #H #T #t"] | None,
    logits_soft_cap: float | None,
    mask: Bool[Array, "*#B #H #T #t"] | None,
    dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
    dropout_rate: float,
) -> tuple[
    Float[Array, "*B T H d"], Float[Array, "*B H T"], Float[Array, "*B H T"]
]:
  """Computes a chunk of attention."""
  q_k_dot_precision, weights_v_dot_precision = precision

  # TODO: Can we be more efficient for multi-query attention?
  logits = jnp.einsum(
      "...qhd,...khd->...hqk",
      q,
      k,
      precision=q_k_dot_precision,
      preferred_element_type=q_k_dot_precision.accumulation_type,
  ).astype(logits_dtype)

  logits *= logits_scale

  if bias is not None:
    logits = (logits + bias).astype(logits.dtype)

  if logits_soft_cap is not None:
    logits = logits_soft_cap * jnp.tanh(logits / logits_soft_cap)

  if mask is not None:
    mask_value = -float("inf")
    logits = jnp.where(jnp.asarray(mask), logits, mask_value)

  logits = logits.astype(jnp.promote_types(logits.dtype, jnp.float32))
  loc_x_max = jnp.max(logits, axis=-1)
  new_x_max = jnp.maximum(x_max, loc_x_max)
  safe_new_x_max = jnp.where(jnp.isneginf(new_x_max), 0.0, new_x_max)
  weights = jnp.exp(logits - safe_new_x_max[..., None])
  alpha = jnp.where(
      jnp.isneginf(x_max), 0.0, jnp.exp(x_max - safe_new_x_max)
  )

  x_max = new_x_max
  accum *= alpha.mT[..., None]
  denom = (denom * alpha) + weights.sum(axis=-1)

  if dropout_mask is not None:
    weights *= dropout_mask.astype(weights.dtype) / (1 - dropout_rate)

  accum += jnp.einsum(
      "...hqk,...khd->...qhd",
      weights,
      v,
      precision=weights_v_dot_precision,
      preferred_element_type=weights_v_dot_precision.accumulation_type,
  ).astype(accum.dtype)

  return accum, x_max, denom


@jaxtyping.jaxtyped
def _attend_chunked(
    q: Float[Array, "*B T H D"],
    k: Float[Array, "*B t #H D"],
    v: Float[Array, "*B t #H d"],
    *,
    precision: tuple[jax.lax.DotAlgorithmPreset, jax.lax.DotAlgorithmPreset],
    logits_dtype: jnp.dtype,
    logits_scale: float,
    bias: Float[Array, "*#B #H #T #t"] | None,
    logits_soft_cap: float | None,
    mask: Mask,
    dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
    dropout_rate: float,
    paging_info: PagingInfo | None,
    q_indices: Int[Array, "*#B #H T"] | None,
    k_indices: Int[Array, "*#B #h t"] | None,
    normalize_output: bool,
    return_residuals: bool,
    chunk_size: tuple[int, int],
) -> tuple[Float[Array, "*B T H d"], base.Residuals | None]:
  """Computes chunked attention."""
  if paging_info is not None:
    raise NotImplementedError("Paged attention not supported.")

  *b, seq_q, h, _ = q.shape
  *_, seq_k, _, d_out = v.shape

  q_chunk_size, kv_chunk_size = chunk_size

  if mask:
    _ = jax.eval_shape(
        lambda m, qi, ki: m.as_array(
            seq_q if qi is None else qi, seq_k if ki is None else ki
        ),
        mask,
        q_indices,
        k_indices,
    )

  def get_chunk(x, idx, size, axis):
    if x is None or x.ndim < -axis or x.shape[axis] == 1:
      return x
    return jax.lax.dynamic_slice_in_dim(x, idx, size, axis)

  def q_loop_fn(q_chunk_idx, _, *, q_chunk_size):
    def get_q_chunk(x, axis):
      return get_chunk(x, q_chunk_idx, q_chunk_size, axis)

    q_chunk = get_q_chunk(q, -3)
    bias_chunk = get_q_chunk(bias, -2)
    dropout_mask_chunk = get_q_chunk(dropout_mask, -2)
    q_indices_chunk = get_q_chunk(q_indices, -1)
    q_mask = dataclasses.replace(
        mask,
        bool_mask=get_q_chunk(mask.bool_mask, -2),
        k_start=get_q_chunk(mask.k_start, -1),
        k_end=get_q_chunk(mask.k_end, -1),
    )

    intermediates_shape = (*b, h, q_chunk.shape[-3])
    intermediates_dtype = jnp.promote_types(logits_dtype, jnp.float32)
    acc = jnp.zeros(q_chunk.shape[:-1] + (d_out,), jnp.float32)
    x_max = jnp.full(intermediates_shape, float("-inf"), intermediates_dtype)
    denom = jnp.zeros(intermediates_shape, intermediates_dtype)

    def kv_loop_fn(_, carry, *, kv_chunk_size):
      kv_chunk_idx, accum, x_max, denom = carry

      def get_kv_chunk(x, axis):
        return get_chunk(x, kv_chunk_idx, kv_chunk_size, axis)

      if q_mask:
        kv_mask = dataclasses.replace(
            q_mask,
            bool_mask=get_kv_chunk(q_mask.bool_mask, -1),
            q_start=get_kv_chunk(q_mask.q_start, -1),
            q_end=get_kv_chunk(q_mask.q_end, -1),
        )
        q_idx = (
            jnp.arange(q_chunk_size) + q_chunk_idx
            if q_indices_chunk is None
            else q_indices_chunk
        )
        k_indices_chunk = get_kv_chunk(k_indices, -1)
        k_idx = (
            jnp.arange(kv_chunk_size) + kv_chunk_idx
            if k_indices_chunk is None
            else k_indices_chunk
        )
        mask_chunk = kv_mask.as_array(q_idx, k_idx)
      else:
        mask_chunk = None

      out = _attend_chunk(
          q_chunk,
          get_kv_chunk(k, -3),
          get_kv_chunk(v, -3),
          accum,
          x_max,
          denom,
          bias=get_kv_chunk(bias_chunk, -1),
          mask=mask_chunk,
          dropout_mask=get_kv_chunk(dropout_mask_chunk, -1),
          precision=precision,
          logits_dtype=logits_dtype,
          logits_scale=logits_scale,
          logits_soft_cap=logits_soft_cap,
          dropout_rate=dropout_rate,
      )
      return kv_chunk_idx + kv_chunk_size, *out

    def remat_kv_loop_fn(size):
      return jax.remat(
          functools.partial(kv_loop_fn, kv_chunk_size=size), prevent_cse=False
      )

    even_chunks = seq_k // kv_chunk_size
    carry = (0, acc, x_max, denom)

    # Main kv loop
    if seq_k >= kv_chunk_size:
      carry = jax.lax.fori_loop(
          0, even_chunks, remat_kv_loop_fn(kv_chunk_size), carry
      )

    # Remainder kv loop
    if (k_remainder := (seq_k % kv_chunk_size)) != 0:
      carry = remat_kv_loop_fn(k_remainder)(even_chunks, carry)

    # Final normalization by the denominator.
    _, acc, x_max, denom = carry
    out = (
        acc / jnp.where(denom == 0.0, 1.0, denom).mT[..., None]
        if normalize_output
        else acc
    )
    residuals = (x_max, denom) if return_residuals else None
    return q_chunk_idx + q_chunk_size, (out.astype(q.dtype), residuals)

  def remat_q_loop_fn(size):
    return jax.remat(
        functools.partial(q_loop_fn, q_chunk_size=size), prevent_cse=False
    )

  # Main q loop
  if seq_q >= q_chunk_size:
    length = seq_q // q_chunk_size
    q_chunk_idx, (out, residuals) = jax.lax.scan(
        remat_q_loop_fn(q_chunk_size), init=0, length=length
    )
    out = shape_lib.einshape("q...thd->...(qt)hd")(out)
    if residuals is not None:
      residuals = jax.tree.map(
          shape_lib.einshape("q...ht->...h(qt)"), residuals
      )
  else:
    q_chunk_idx = 0
    out = None
    residuals = None

  # Remainder q loop
  if (q_remainder := (seq_q % q_chunk_size)) != 0:
    _, (rem_out, rem_residuals) = remat_q_loop_fn(q_remainder)(
        q_chunk_idx, None
    )
    out = rem_out if out is None else jnp.concatenate([out, rem_out], axis=-3)
    if rem_residuals is not None:
      if residuals is None:
        residuals = rem_residuals
      else:
        residuals = jax.tree.map(
            lambda a, b: jnp.concatenate([a, b], axis=-1),
            residuals,
            rem_residuals,
        )

  assert out is not None
  return out, residuals


@jaxtyping.jaxtyped
def _attend_paged(
    q: Float[Array, "*B T H D"],
    k: Float[Array, "*b t #H D"],
    v: Float[Array, "*b t #H d"],
    *,
    precision: tuple[jax.lax.DotAlgorithmPreset, jax.lax.DotAlgorithmPreset],
    logits_dtype: jnp.dtype,
    logits_scale: float,
    bias: Float[Array, "*#B #H #T #t"] | None,
    logits_soft_cap: float | None,
    mask: Mask,
    dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
    dropout_rate: float,
    paging_info: PagingInfo | None,
    q_indices: Int[Array, "*#B #H T"] | None,
    k_indices: Int[Array, "*#B #h t"] | None,
    normalize_output: bool,
    return_residuals: bool,
    chunk_size: int,
) -> tuple[Float[Array, "*B T H d"], base.Residuals | None]:
  """Computes paged attention."""
  del q_indices  # Unused.
  assert paging_info is not None

  if mask or any(x is not None for x in (bias, dropout_mask, k_indices)):
    raise NotImplementedError("Paging only supports qkv as inputs.")

  _, seq_q, h, _ = q.shape

  def bq_loop_fn(bidx, q_batch):
    num_pages = paging_info.num_active_pages[bidx]
    page_indices = paging_info.active_page_indices[bidx]

    def sq_loop_fn(_, q_chunk):
      intermediates_shape = (h, q_chunk.shape[0])
      intermediates_dtype = jnp.promote_types(logits_dtype, jnp.float32)
      acc = jnp.zeros(q_chunk.shape[:-1] + (v.shape[-1],), jnp.float32)
      x_max = jnp.full(intermediates_shape, float("-inf"), intermediates_dtype)
      denom = jnp.zeros(intermediates_shape, intermediates_dtype)

      def kv_loop_fn(i, carry):
        accum, x_max, denom = carry
        return _attend_chunk(
            q_chunk,
            k[page_indices[i]],
            v[page_indices[i]],
            accum,
            x_max,
            denom,
            bias=None,
            mask=None,
            dropout_mask=None,
            precision=precision,
            logits_dtype=logits_dtype,
            logits_scale=logits_scale,
            logits_soft_cap=logits_soft_cap,
            dropout_rate=dropout_rate,
        )

      # KV loop
      carry = jax.lax.fori_loop(0, num_pages, kv_loop_fn, (acc, x_max, denom))

      # Final normalization by the denominator.
      acc, x_max, denom = carry
      out = (
          acc / jnp.where(denom == 0.0, 1.0, denom).mT[..., None]
          if normalize_output
          else acc
      )
      residuals = (x_max, denom) if return_residuals else None
      return -1, (out.astype(q.dtype), residuals)

    if seq_q % chunk_size != 0:
      raise NotImplementedError(f"{seq_q=} must be a multiple of {chunk_size}.")

    q_batch = q_batch.reshape(seq_q // chunk_size, chunk_size, h, -1)
    _, (out, residuals) = jax.lax.scan(sq_loop_fn, init=0, xs=q_batch)
    out = out.reshape(seq_q, *out.shape[2:])
    if residuals is not None:
      residuals = jax.tree.map(shape_lib.einshape("qht->h(qt)"), residuals)
    return bidx + 1, (out, residuals)

  _, (out, residuals) = jax.lax.scan(bq_loop_fn, init=0, xs=q)
  return out, residuals


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class XlaChunkedDotProductAttention(
    base.DotProductAttention[op.NullConfig, None]
):
  """XLA chunked dot product attention function."""

  # Single chunk size or tuple of (q, kv) chunk sizes.
  chunk_size: int | tuple[int, int] = 128

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q: Float[Array | QArray, "*B T H D"],
      k: Float[Array | QArray, "*b t h D"],
      v: Float[Array | QArray, "*b t h d"],
      *,
      precision: tuple[base.CanonicalPrecision, base.CanonicalPrecision],
      logits_dtype: jnp.dtype,
      logits_scale: float,
      bias: Float[Array, "*#B #H #T #t"] | None,
      logits_soft_cap: float | None,
      mask: Mask,
      dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
      dropout_rate: float,
      paging_info: PagingInfo | None,
      q_indices: Int[Array, "*#B #H T"] | None,
      k_indices: Int[Array, "*#B #h t"] | None,
      normalize_output: bool,
      return_residuals: bool,
      config: op.NullConfig,
  ) -> tuple[Float[Array, "*B T H d"], base.Residuals | None]:
    q, k, v = map(quantization.as_array, (q, k, v))
    if k.shape[-2] not in (1, q.shape[-2]):
      repeats = q.shape[-2] // k.shape[-2]

      with shape_lib.upcast_broadcast():
        k = jnp.repeat(k, repeats, axis=-2)
        v = jnp.repeat(v, repeats, axis=-2)

    is_paged = paging_info is not None
    single_chunk = isinstance(self.chunk_size, int)
    if is_paged and not single_chunk:
      raise ValueError("Paged attention does not support multiple chunk sizes.")

    q_k_dot_precision, weights_v_dot_precision = precision
    q_k_dot_precision = precision_lib.to_dot_algorithm_preset(
        q.dtype, k.dtype, q_k_dot_precision
    )
    weights_v_dot_precision = precision_lib.to_dot_algorithm_preset(
        v.dtype, v.dtype, weights_v_dot_precision
    )

    if is_paged:
      attn_fn = functools.partial(_attend_paged, chunk_size=self.chunk_size)  # pyrefly: ignore[bad-argument-type]
    else:
      chunk_size = (n, n) if isinstance(n := self.chunk_size, int) else n
      attn_fn = functools.partial(_attend_chunked, chunk_size=chunk_size)

    return attn_fn(
        q,
        k,
        v,
        precision=(q_k_dot_precision, weights_v_dot_precision),
        logits_dtype=logits_dtype,
        logits_scale=logits_scale,
        bias=bias,
        logits_soft_cap=logits_soft_cap,
        mask=mask,
        dropout_mask=dropout_mask,
        dropout_rate=dropout_rate,
        paging_info=paging_info,
        q_indices=q_indices,
        k_indices=k_indices,
        normalize_output=normalize_output,
        return_residuals=return_residuals,
    )
