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
"""Pure JAX reference implementation for Sparse Flash Attention."""

import dataclasses
import enum
import functools
import math
from typing import Any, Final
import jax
import jax.numpy as jnp
from jaxtyping import Array, Int
import numpy as np
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib

MaskInfo = mask_info_lib.MaskInfo


DEFAULT_MASK_VALUE: Final[float] = -0.7 * float(
    np.finfo(np.dtype("float32")).max
)

LOG2E = math.log2(math.e)


class QuantizationStrategy(enum.IntEnum):
  """Quantization strategies for Splash Attention matrix multiplications."""

  UNQUANTIZED = enum.auto()
  CAST = enum.auto()
  PER_TENSOR = enum.auto()
  PER_AXIS = enum.auto()


def _apply_quantization_impl(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    strategy: QuantizationStrategy,
    contract_axis: int,
    apply_log2e_scaling: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Applies quantization to `x` according to `strategy`."""
  if quant_dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2):
    dtype_max = float(jnp.finfo(quant_dtype).max)
    dtype_min = float(jnp.finfo(quant_dtype).min)
  else:
    raise NotImplementedError(
        f"Quantization for dtype {quant_dtype} is not implemented."
    )

  if apply_log2e_scaling:
    x = x * LOG2E

  match strategy:
    case QuantizationStrategy.UNQUANTIZED:
      return x, None
    case QuantizationStrategy.CAST:
      clipped = jnp.clip(x, dtype_min, dtype_max)
      return clipped.astype(quant_dtype), None
    case QuantizationStrategy.PER_TENSOR:
      reduce_axes = (-2, -1) if x.ndim >= 2 else (-1,)
      amax = jnp.max(
          jnp.abs(x).astype(jnp.float32), axis=reduce_axes, keepdims=True
      )
      amax = jnp.maximum(amax, 1e-12)
      scale = dtype_max / amax
      scaled_x = (x.astype(jnp.float32) * scale).astype(quant_dtype)
      return scaled_x, (amax / dtype_max).astype(x.dtype)
    case QuantizationStrategy.PER_AXIS:
      amax = jnp.max(jnp.abs(x), axis=contract_axis, keepdims=True).astype(
          jnp.float32
      )
      amax = jnp.maximum(amax, 1e-12)
      scale = dtype_max / amax
      scaled_x = (x.astype(jnp.float32) * scale).astype(quant_dtype)
      return scaled_x, (amax / dtype_max).astype(x.dtype)
    case _:
      raise ValueError(f"Unknown quantization {strategy}")


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _apply_quantization(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    strategy: QuantizationStrategy,
    contract_axis: int,
    apply_log2e_scaling: bool,
    orig_dtype: jax.typing.DTypeLike,
) -> tuple[jax.Array, jax.Array | None]:
  del orig_dtype
  return _apply_quantization_impl(
      x, quant_dtype, strategy, contract_axis, apply_log2e_scaling
  )


def _apply_quantization_fwd(
    x: jax.custom_derivatives.CustomVJPPrimal,
    quant_dtype: jax.typing.DTypeLike,
    strategy: QuantizationStrategy,
    contract_axis: int,
    apply_log2e_scaling: bool,
    orig_dtype: jax.typing.DTypeLike,
) -> tuple[tuple[jax.Array, jax.Array | None], None]:
  del orig_dtype
  return (
      _apply_quantization_impl(
          x.value, quant_dtype, strategy, contract_axis, apply_log2e_scaling
      ),
      None,
  )


def _apply_quantization_bwd(
    quant_dtype: jax.typing.DTypeLike,
    strategy: QuantizationStrategy,
    contract_axis: int,
    apply_log2e_scaling: bool,
    orig_dtype: jax.typing.DTypeLike,
    res: None,
    grads: tuple[Any, Any],
) -> tuple[jax.Array | None]:
  """Straight-through backward rule for `apply_quantization`."""
  del quant_dtype, strategy, contract_axis, res
  grad_quant_x, _ = grads
  if isinstance(grad_quant_x, jax.custom_derivatives.SymbolicZero):
    return (None,)
  if apply_log2e_scaling:
    grad_quant_x = grad_quant_x.astype(jnp.float32) * LOG2E
  return (grad_quant_x.astype(orig_dtype),)


_apply_quantization.defvjp(
    _apply_quantization_fwd, _apply_quantization_bwd, symbolic_zeros=True
)


def apply_quantization(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    strategy: QuantizationStrategy,
    contract_axis: int,
    apply_log2e_scaling: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
  """Quantizes `x` for Splash Attention matmuls with a straight-through VJP."""
  return _apply_quantization(
      x, quant_dtype, strategy, contract_axis, apply_log2e_scaling, x.dtype
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class SegmentIds:
  """SegmentIds for Q and KV sequences.

  SegmentIds are a mechanism to ensure that there is no cross-attention between
  segments (fraction of a sequence) that have been concatenated together into a
  sequence. Each array is a list of ids (integers). Only tokens with the same
  id are allowed to attend to each other.

  The static mask (e.g. causal) is "and-ed" with the segment id mask to form
  the actual attention mask. It is important that the latter does not have any
  all-zero rows (along dimension kv). Otherwise it would result in a invalid
  softmax (the denominator would be 0).
  This condition holds for causal self-attention because in this case segment
  ids form a block diagonal matrix so at least one element in each row is set.
  It is easy to break this condition with non-self-attention configurations.
  Attributes:
    q: segment ids along the Q sequence
    kv: segment ids along the KV sequence
  """

  q: Int[Array, "*#B T"] | jax.sharding.PartitionSpec
  kv: Int[Array, "*#B t"] | jax.sharding.PartitionSpec


# Return type of SplashAttention function that implements the custom vjp rule.
type SplashCustomReturnType = jax.Array | tuple[jax.Array, dict[str, jax.Array]]
type SplashResidualsType = tuple[
    jax.Array,  # q
    jax.Array,  # k
    jax.Array,  # v
    SegmentIds | None,  # segment_ids
    jax.Array | None,  # sinks
    jax.Array,  # out
    jax.Array,  # logsumexp
    MaskInfo | None,  # dkv_mask_info
    jax.Array | None,  # prng_key
]


def _attention_reference_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    segment_ids: SegmentIds | None,
    sinks: jax.Array | None,
    dropout_mask: jax.Array | None,
    max_logit_value: jax.Array | None,
    mask_value: float,
    save_residuals: bool,
    attn_logits_soft_cap: float | None,
    dropout_rate: float,
    sm_scale: float = 1.0,
) -> SplashCustomReturnType:
  logits = jnp.einsum("sd,td->st", q.astype(jnp.float32), k.astype(jnp.float32))
  if sm_scale != 1.0:
    logits = logits * sm_scale

  if segment_ids is not None:
    mask = jnp.logical_and(
        mask, segment_ids.q[:, None] == segment_ids.kv[None, :]
    )

  if attn_logits_soft_cap is not None:
    logits = jnp.tanh(logits / attn_logits_soft_cap)
    logits = logits * attn_logits_soft_cap

  if sinks is not None:
    assert sinks.shape == ()  # should already be vmapped

  logits = jnp.where(mask, logits, mask_value)
  sinks = None if sinks is None else sinks.astype(logits.dtype)
  if max_logit_value is None:
    m = logits.max(axis=-1)
    m = m if sinks is None else jnp.maximum(m, sinks)
  else:
    m = jnp.broadcast_to(
        jnp.asarray(max_logit_value, dtype=logits.dtype), logits.shape[:-1]
    )
  s = jnp.exp(logits - m[..., None])
  l = s.sum(axis=-1) + (0 if sinks is None else jnp.exp(sinks - m))
  l_safe = jnp.where(l == 0.0, 1.0, l)
  p = jnp.where(l[..., None] == 0.0, 0.0, s / l_safe[..., None])

  if dropout_mask is not None:
    # Applied *after* normalization: the denominator is
    # accumulated from the undropped weights, so the survivors are not
    # renormalized over each other, only rescaled by 1 / (1 - rate).
    p = jnp.where(dropout_mask, 0.0, p) / (1.0 - dropout_rate)

  o = jnp.einsum("st,td->sd", p, v.astype(jnp.float32))

  if save_residuals:
    logsumexp = jnp.where(l == 0.0, -jnp.inf, m + jnp.log(l_safe))
    return o, {"logsumexp": logsumexp, "max_logits": m}
  return o


def _attention_reference_custom_bwd(
    do_dp,
    do_dv,
    q,
    q_dk,
    k,
    k_dq,
    v,
    mask,
    segment_ids,
    sinks,
    o,
    logsumexp,
    dropout_mask=None,
    mask_value: float = DEFAULT_MASK_VALUE,
    backward_impl: str = "vanilla",
    attn_logits_soft_cap: float | None = None,
    dropout_rate: float = 0.0,
    cast_p: bool = False,
    sm_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, None, None, jax.Array | None]:
  uncapped_logits = jnp.einsum(
      "qc,kc->qk", q, k, preferred_element_type=jnp.float32
  )
  if sm_scale != 1.0:
    uncapped_logits = uncapped_logits * sm_scale

  if attn_logits_soft_cap is not None:
    logits = jnp.tanh(uncapped_logits / attn_logits_soft_cap)
    logits = logits * attn_logits_soft_cap
  else:
    logits = uncapped_logits

  if segment_ids is not None:
    mask = jnp.logical_and(
        mask, segment_ids.q[:, None] == segment_ids.kv[None, :]
    )
  logits = jnp.where(mask, logits, mask_value)

  lse_is_neg_inf = jnp.isneginf(logsumexp)
  safe_lse = jnp.where(lse_is_neg_inf, 0.0, logsumexp)
  logits_shifted = jnp.where(
      lse_is_neg_inf[..., None], -jnp.inf, logits - safe_lse[..., None]
  )
  p = jnp.exp(logits_shifted)
  do_dp = do_dp.astype(jnp.float32)
  do_dv = do_dv.astype(jnp.float32)
  # `pr` is the dropped-and-rescaled weight, `p` the undropped one. dv and dp
  # see the mask because the forward's numerator did; `ds` below deliberately
  # keeps the undropped `p`, since `di` already equals rowsum(dp_dropped * p).
  pr = p
  if dropout_mask is not None:
    pr = jnp.where(dropout_mask, 0.0, p) / (1.0 - dropout_rate)
  if cast_p:
    pr = jax.lax.optimization_barrier(pr.astype(jnp.float8_e4m3fn)).astype(
        jnp.float32
    )
  dv = jnp.einsum("pt,pd->td", pr, do_dv).astype(v.dtype)
  dp = jnp.einsum("pd,td->pt", do_dp, v.astype(jnp.float32))
  if dropout_mask is not None:
    dp = jnp.where(dropout_mask, 0.0, dp) / (1.0 - dropout_rate)

  # These two ways of computing ds are mathematically equivalent. The first
  # involves reducing over the head_dim dimension and the second involves
  # reducing over a sequence dimension. They tend to produce slightly different
  # numerics.
  if backward_impl == "flash":
    di = jnp.sum(o.astype(jnp.float32) * do_dp, axis=-1)[..., None]
  else:
    di = jnp.einsum("st,st->s", dp, p)[:, None]
  ds = (dp - di) * p
  if attn_logits_soft_cap is not None:
    normalized = uncapped_logits / attn_logits_soft_cap
    d = jnp.tanh(normalized)
    g = ds * (1 - d)
    ds = g + g * d
  dk = jnp.einsum("sd,st->td", q_dk.astype(jnp.float32), ds)
  dq = jnp.einsum("st,td->sd", ds, k_dq.astype(jnp.float32))
  if sm_scale != 1.0:
    dk = dk * sm_scale
    dq = dq * sm_scale
  dk = dk.astype(k.dtype)
  dq = dq.astype(q.dtype)
  dsinks = None
  if sinks is not None:
    sinks_shifted = jnp.where(
        lse_is_neg_inf[..., None],
        -jnp.inf,
        sinks[..., None, None].astype(jnp.float32)
        - safe_lse[..., None].astype(jnp.float32),
    )
    sinks_exp = jnp.where(
        lse_is_neg_inf[..., None], 0.0, -jnp.exp(sinks_shifted)
    )
    dsinks = jnp.sum(
        sinks_exp * o.astype(jnp.float32) * do_dp.astype(jnp.float32),
        axis=(-1, -2),
    ).astype(sinks.dtype)
  return dq, dk, dv, None, None, dsinks


@functools.partial(
    jax.jit,
    static_argnames=[
        "mask_value",
        "save_residuals",
        "attn_logits_soft_cap",
        "is_mqa",
        "dropout_rate",
        "sm_scale",
    ],
)
def attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    segment_ids: SegmentIds | None = None,
    sinks: jax.Array | None = None,
    dropout_mask: jax.Array | None = None,
    *,
    is_mqa: bool,
    mask_value: float = DEFAULT_MASK_VALUE,
    save_residuals: bool = False,
    attn_logits_soft_cap: float | None = None,
    max_logit_value: float | jax.Array | None = None,
    dropout_rate: float = 0.0,
    sm_scale: float = 1.0,
):
  """A JIT-compiled reference implementation of attention, handles MQA and MHA.

  `dropout_mask` is a [num_q_heads, q_seq_len, kv_seq_len] bool array where True
  means "dropped". It is taken as data rather than generated here so that the
  reference stays independent of the kernel's block sizes: the kernel builds the
  equivalent mask one tile at a time from a key and the tile coordinates.
  """
  if max_logit_value is not None:
    max_logit_value = jnp.broadcast_to(
        jnp.asarray(max_logit_value, dtype=jnp.float32), (q.shape[0],)
    )
  attn_impl = functools.partial(
      _attention_reference_impl,
      mask_value=mask_value,
      save_residuals=save_residuals,
      attn_logits_soft_cap=attn_logits_soft_cap,
      dropout_rate=dropout_rate,
      sm_scale=sm_scale,
  )

  if is_mqa:
    func = jax.vmap(attn_impl, in_axes=(0, None, None, None, None, 0, 0, 0))
  else:
    # In grouped attention (1 < num_kv_heads && num_kv_heads < num_q_heads).
    # We interleave the KV heads across the Q heads.
    # For example: for 8 Q heads and 4 KV heads:
    # Q head [0, 1] see KV head 0
    # Q head [2, 3] see KV head 1
    # Q head [4, 5] see KV head 2
    # Q head [6, 7] see KV head 3

    kv_heads, q_heads = k.shape[0], q.shape[0]
    assert q_heads % kv_heads == 0

    if kv_heads < q_heads:
      # Repeat K and V heads to match the number of Q heads.
      q_heads_per_kv = q_heads // kv_heads
      k = jnp.repeat(k, repeats=q_heads_per_kv, axis=0)
      v = jnp.repeat(v, repeats=q_heads_per_kv, axis=0)

    func = jax.vmap(attn_impl, in_axes=(0, 0, 0, None, None, 0, 0, 0))

  out = func(q, k, v, mask, segment_ids, sinks, dropout_mask, max_logit_value)
  return out


@functools.partial(
    jax.jit,
    static_argnames=[
        "is_mqa",
        "backward_impl",
        "attn_logits_soft_cap",
        "dropout_rate",
        "cast_p",
        "sm_scale",
    ],
)
def attention_reference_vjp(
    do,
    q,
    k,
    v,
    mask,
    segment_ids,
    sinks,
    o,
    logsumexp,
    dropout_mask=None,
    *,
    is_mqa: bool,
    backward_impl: str = "vanilla",
    attn_logits_soft_cap: float | None = None,
    dropout_rate: float = 0.0,
    do_dv=None,
    q_dk=None,
    k_dq=None,
    cast_p: bool = False,
    sm_scale: float = 1.0,
):
  """Wrapper for backward reference that handles GQA/MQA broadcasting and reduction."""
  do_dp = do
  if do_dv is None:
    do_dv = do
  if q_dk is None:
    q_dk = q
  if k_dq is None:
    k_dq = k

  bwd = functools.partial(
      _attention_reference_custom_bwd,
      backward_impl=backward_impl,
      attn_logits_soft_cap=attn_logits_soft_cap,
      dropout_rate=dropout_rate,
      cast_p=cast_p,
      sm_scale=sm_scale,
  )

  num_q_heads = q.shape[0]
  num_kv_heads = 1 if is_mqa else k.shape[0]

  is_grouped = not is_mqa and num_kv_heads < num_q_heads
  assert num_q_heads % num_kv_heads == 0
  head_multiplier = num_q_heads // num_kv_heads
  if is_mqa:
    bwd = jax.vmap(
        bwd, in_axes=(0, 0, 0, 0, None, None, None, None, None, 0, 0, 0, 0)
    )
  else:
    bwd = jax.vmap(bwd, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, 0, 0, 0, 0))
    # Interleave the KV heads to match the corresponding Q heads.
    if is_grouped:
      k = jnp.repeat(k, head_multiplier, axis=0)
      k_dq = jnp.repeat(k_dq, head_multiplier, axis=0)
      v = jnp.repeat(v, head_multiplier, axis=0)

  dq, dk, dv, _, _, dsinks = bwd(
      do_dp,
      do_dv,
      q,
      q_dk,
      k,
      k_dq,
      v,
      mask,
      segment_ids,
      sinks,
      o,
      logsumexp,
      dropout_mask,
  )

  if is_mqa:
    dk, dv = dk.sum(axis=0), dv.sum(axis=0)
  elif is_grouped:
    # Perform the sum reduction across the head_multiplier dimension only.
    # So that the output still has KV heads.
    dk = dk.reshape(num_kv_heads, head_multiplier, *dk.shape[1:])
    dv = dv.reshape(num_kv_heads, head_multiplier, *dv.shape[1:])
    dk, dv = dk.sum(axis=1), dv.sum(axis=1)

  return dq, dk, dv, dsinks
