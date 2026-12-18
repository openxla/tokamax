# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Base classes and XLA reference for jagged HSTU attention ops."""

from collections.abc import Hashable
import dataclasses
import itertools
import math
from typing import Any, TypedDict, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
ArrayLike = jax.Array | np.ndarray | AbstractArray


class JaggedHstuAttentionGrads(TypedDict):
  """Gradients returned by `JaggedHstuAttentionVjp`.

  Attributes:
    q: Query gradient `[T, H, Dqk]`.
    k: Key gradient `[T, H, Dqk]`.
    v: Value gradient `[T, H, Dv]`.
  """

  q: jax.Array
  k: jax.Array
  v: jax.Array


def packed_to_dense(
    x: jax.Array,
    seq_offsets: jax.Array,
    max_seq_len: int,
) -> tuple[jax.Array, jax.Array]:
  """Gathers packed `[T, H, D]` data into dense `[B, H, N, D]`.

  Args:
    x: Packed tensor `[T, H, D]`.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    max_seq_len: Dense sequence dimension `N`.

  Returns:
    Tuple `(dense, lengths)` with shapes `[B, H, N, D]` and `[B]`.
  """
  lengths = seq_offsets[1:] - seq_offsets[:-1]
  if x.shape[0] == 0:
    return (
        jnp.zeros(
            (seq_offsets.shape[0] - 1, x.shape[1], max_seq_len, x.shape[2]),
            dtype=x.dtype,
        ),
        lengths,
    )
  positions = jnp.arange(max_seq_len, dtype=seq_offsets.dtype)
  packed_rows = seq_offsets[:-1, None] + positions[None, :]
  valid = positions[None, :] < lengths[:, None]
  packed_rows = jnp.clip(packed_rows, 0, x.shape[0] - 1)
  dense = jnp.take(x, packed_rows, axis=0).transpose(0, 2, 1, 3)
  return jnp.where(valid[:, None, :, None], dense, 0), lengths


def _packed_row_sources(
    seq_offsets: jax.Array,
    total_length: int,
) -> tuple[jax.Array, jax.Array]:
  """Maps each packed row index to its `(sequence_id, position_in_seq)`."""
  seq_offsets = seq_offsets.astype(jnp.int32)
  packed_rows = jnp.arange(total_length, dtype=seq_offsets.dtype)
  if total_length == 0:
    return packed_rows, packed_rows

  sequence_starts = seq_offsets[:-1]
  valid_starts = sequence_starts < total_length
  start_rows = jnp.minimum(sequence_starts, total_length - 1)
  boundary_counts = jnp.zeros((total_length,), dtype=seq_offsets.dtype)
  boundary_counts = boundary_counts.at[start_rows].add(
      valid_starts.astype(seq_offsets.dtype)
  )
  sequence_ids = jnp.cumsum(boundary_counts) - 1
  positions = packed_rows - seq_offsets[sequence_ids]
  return sequence_ids, positions


def dense_values_to_packed(
    values: tuple[jax.Array, ...],
    seq_offsets: jax.Array,
    total_length: int,
) -> tuple[jax.Array, ...]:
  """Gathers dense `[B, H, N, D]` tensors back into packed `[T, H, D]`.

  Args:
    values: Dense tensors sharing `[B, H, N]` leading dimensions.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    total_length: Output packed row count `T`.

  Returns:
    Tuple of packed `[T, H, D]` tensors matching `values`.
  """
  sequence_ids, positions = _packed_row_sources(seq_offsets, total_length)
  valid = jnp.arange(total_length, dtype=seq_offsets.dtype) < seq_offsets[-1]
  positions = jnp.minimum(positions, values[0].shape[2] - 1)
  feature_sizes = tuple(value.shape[-1] for value in values)
  combined = jnp.concatenate(
      tuple(value.transpose(0, 2, 1, 3) for value in values),
      axis=-1,
  )
  packed = combined[sequence_ids, positions]
  packed = jnp.where(valid[:, None, None], packed, 0)
  split_points = tuple(itertools.accumulate(feature_sizes[:-1]))
  return tuple(jnp.split(packed, split_points, axis=-1))


def _hstu_attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    lengths: jax.Array,
    num_targets: jax.Array,
    alpha: float,
    inv_n: float | jax.Array,
) -> jax.Array:
  """Pure-JAX materialized HSTU attention (batched)."""
  seq_len = q.shape[2]
  scores = (
      jnp.einsum("bhid,bhjd->bhij", q, k, precision=jax.lax.Precision.HIGHEST)
      * alpha
  )
  weights = jax.nn.silu(scores) * inv_n
  pos = jnp.arange(seq_len)
  max_id = (lengths - num_targets)[:, None]  # [B, 1]
  ids = jnp.minimum(pos[None, :], max_id)  # [B, L]
  row = ids[:, :, None]
  col = ids[:, None, :]
  causal = (row - col) > 0
  eye = (pos[:, None] == pos[None, :])[None]  # [1, L, L]
  valid_pos = pos[None, :] < lengths[:, None]  # [B, L]
  in_bounds = valid_pos[:, :, None] & valid_pos[:, None, :]
  valid = ((causal | eye) & in_bounds)[:, None]  # [B, 1, L, L]
  weights = jnp.where(valid, weights, 0.0).astype(v.dtype)
  out = jnp.einsum(
      "bhij,bhjd->bhid", weights, v, precision=jax.lax.Precision.HIGHEST
  )
  return jnp.where(valid_pos[:, None, :, None], out, 0.0)


def jagged_hstu_attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    max_seq_len: int,
    scale: float,
    inv_n: float | jax.Array,
) -> jax.Array:
  """Materialized packed-input reference returning `[B, H, N, Dv]`.

  Args:
    q: Packed queries `[T, H, Dqk]`.
    k: Packed keys `[T, H, Dqk]`.
    v: Packed values `[T, H, Dv]`.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    num_targets: Target counts per sequence `[B]`.
    max_seq_len: Maximum sequence length in the batch.
    scale: Query-key dot-product scale (`alpha`).
    inv_n: Inverse normalization factor.

  Returns:
    Dense attention output `[B, H, N, Dv]`.
  """
  q_dense, lengths = packed_to_dense(q, seq_offsets, max_seq_len)
  k_dense, _ = packed_to_dense(k, seq_offsets, max_seq_len)
  v_dense, _ = packed_to_dense(v, seq_offsets, max_seq_len)
  return _hstu_attention_reference(
      q_dense,
      k_dense,
      v_dense,
      lengths,
      num_targets,
      scale,
      inv_n,
  )


def validate_packed_qkv(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    seq_offsets: ArrayLike,
    num_targets: ArrayLike | None,
    *,
    max_seq_len: int,
) -> int:
  """Validates packed Q/K/V and sequence metadata shapes.

  Args:
    q: Packed queries `[T, H, Dqk]`.
    k: Packed keys `[T, H, Dqk]`.
    v: Packed values `[T, H, Dv]`.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    num_targets: Optional target counts per sequence `[B]`.
    max_seq_len: Maximum sequence length in the batch.

  Returns:
    Batch size `B`.

  Raises:
    ValueError: If any tensor rank, shape, or `max_seq_len` is invalid.
  """
  if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
    raise ValueError("q, k, and v must have shape [T, H, D]")
  if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
    raise ValueError("q, k, and v must share packed-token and head dimensions")
  if q.shape[2] != k.shape[2]:
    raise ValueError("q and k must share their feature dimension")
  if q.shape[1] <= 0 or q.shape[2] <= 0 or v.shape[2] <= 0:
    raise ValueError(
        "q, k, and v head and feature dimensions must be positive"
    )
  if seq_offsets.ndim != 1 or seq_offsets.shape[0] < 2:
    raise ValueError("seq_offsets must have shape [B + 1]")
  if not jnp.issubdtype(seq_offsets.dtype, jnp.integer):
    raise ValueError("seq_offsets must have an integer dtype")
  num_sequences = int(seq_offsets.shape[0]) - 1
  if num_targets is not None:
    if num_targets.shape != (num_sequences,):
      raise ValueError("num_targets must have shape [B]")
    if not jnp.issubdtype(num_targets.dtype, jnp.integer):
      raise ValueError("num_targets must have an integer dtype")
  if max_seq_len <= 0:
    raise ValueError("max_seq_len must be positive")
  return num_sequences


def resolve_num_targets(
    num_targets: jax.Array | None, seq_offsets: jax.Array
) -> jax.Array:
  """Returns `num_targets` or a zero int array of length `B` when `None`."""
  if num_targets is not None:
    return jnp.asarray(num_targets)
  return jnp.zeros((seq_offsets.shape[0] - 1,), dtype=seq_offsets.dtype)


def _canonical_cache_key_args(ba: op.BoundArguments) -> dict[str, Any]:
  """Normalizes scalar constants and index dtypes/None for cache lookups."""
  seq_offsets = ba.arguments["seq_offsets"]
  num_sequences = seq_offsets.shape[0] - 1
  return {
      "seq_offsets": jax.ShapeDtypeStruct(seq_offsets.shape, jnp.int32),
      "num_targets": jax.ShapeDtypeStruct((num_sequences,), jnp.int32),
      "scale": 1.0,
      "inv_n": 1.0,
      "return_residuals": False,
  }


class JaggedHstuAttention[C, K: Hashable](op.Op[Any, jax.Array, None, C, K]):
  """Jagged (packed) HSTU SiLU attention op with XLA reference default.

  Gradients are defined with respect to `(q, k, v)`; `inv_n` is treated as a
  non-differentiable normalization constant.
  """

  supports_symbolic_shapes = False

  @override
  def bind(
      self,
      q: ArrayLike,
      k: ArrayLike,
      v: ArrayLike,
      seq_offsets: ArrayLike,
      num_targets: ArrayLike | None = None,
      *,
      max_seq_len: int,
      scale: float | None = None,
      inv_n: float | ArrayLike | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    validate_packed_qkv(
        q, k, v, seq_offsets, num_targets, max_seq_len=max_seq_len
    )
    if scale is None:
      scale = 1.0 / math.sqrt(q.shape[2])
    if inv_n is None:
      inv_n = 1.0 / max_seq_len
    return super().bind(
        q,
        k,
        v,
        seq_offsets,
        num_targets,
        max_seq_len=max_seq_len,
        scale=scale,
        inv_n=inv_n,
        return_residuals=return_residuals,
    )

  @override
  def _get_autotuning_cache_key(self, ba: op.BoundArguments) -> K:
    ba = dataclasses.replace(
        ba,
        arguments=dict(ba.arguments) | _canonical_cache_key_args(ba),
    )
    return super()._get_autotuning_cache_key(ba)

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q: Float[Array, "T H Dqk"],
      k: Float[Array, "T H Dqk"],
      v: Float[Array, "T H Dv"],
      seq_offsets: Int[Array, "B_plus_1"],
      num_targets: Int[Array, "B"] | None,
      *,
      max_seq_len: int,
      scale: float,
      inv_n: float | Float[Array, ""],
      return_residuals: bool,
      config: C,
  ) -> tuple[Float[Array, "T H Dv"], None]:
    del return_residuals, config
    seq_offsets = jnp.asarray(seq_offsets)
    resolved_targets = resolve_num_targets(num_targets, seq_offsets)
    dense = jagged_hstu_attention_reference(
        q, k, v, seq_offsets, resolved_targets, max_seq_len, scale, inv_n
    )
    out = dense_values_to_packed((dense,), seq_offsets, q.shape[0])[0]
    return out, None


class JaggedHstuAttentionVjp[C, K: Hashable](
    op.Op[Any, JaggedHstuAttentionGrads, None, C, K]
):
  """Jagged (packed) HSTU SiLU attention VJP op with XLA reference default."""

  supports_symbolic_shapes = False

  @override
  def bind(
      self,
      residuals: None,
      out: ArrayLike | None,
      dout: ArrayLike,
      q: ArrayLike,
      k: ArrayLike,
      v: ArrayLike,
      seq_offsets: ArrayLike,
      num_targets: ArrayLike | None = None,
      *,
      max_seq_len: int,
      scale: float | None = None,
      inv_n: float | ArrayLike | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    validate_packed_qkv(
        q, k, v, seq_offsets, num_targets, max_seq_len=max_seq_len
    )
    if dout.shape != v.shape:
      raise ValueError("grad_out must have packed shape [T, H, Dv]")
    if dout.dtype != v.dtype:
      raise ValueError("grad_out and v must have the same dtype")
    if scale is None:
      scale = 1.0 / math.sqrt(q.shape[2])
    if inv_n is None:
      inv_n = 1.0 / max_seq_len
    return super().bind(
        residuals,
        out,
        dout,
        q,
        k,
        v,
        seq_offsets,
        num_targets,
        max_seq_len=max_seq_len,
        scale=scale,
        inv_n=inv_n,
        return_residuals=return_residuals,
    )

  @override
  def _get_autotuning_cache_key(self, ba: op.BoundArguments) -> K:
    # Backward recomputes scores and does not read `out`.
    ba = dataclasses.replace(
        ba,
        arguments=dict(ba.arguments)
        | _canonical_cache_key_args(ba)
        | {"out": None},
    )
    return super()._get_autotuning_cache_key(ba)

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      residuals: None,
      out: Float[Array, "T H Dv"] | None,
      dout: Float[Array, "T H Dv"],
      q: Float[Array, "T H Dqk"],
      k: Float[Array, "T H Dqk"],
      v: Float[Array, "T H Dv"],
      seq_offsets: Int[Array, "B_plus_1"],
      num_targets: Int[Array, "B"] | None,
      *,
      max_seq_len: int,
      scale: float,
      inv_n: float | Float[Array, ""],
      return_residuals: bool,
      config: C,
  ) -> tuple[JaggedHstuAttentionGrads, None]:
    del residuals, out, config
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")
    seq_offsets = jnp.asarray(seq_offsets)
    resolved_targets = resolve_num_targets(num_targets, seq_offsets)

    def fwd_fn(q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
      dense = jagged_hstu_attention_reference(
          q_, k_, v_, seq_offsets, resolved_targets, max_seq_len, scale, inv_n
      )
      return dense_values_to_packed((dense,), seq_offsets, q_.shape[0])[0]

    _, pullback = jax.vjp(fwd_fn, q, k, v)
    dq, dk, dv = pullback(dout)
    return JaggedHstuAttentionGrads(q=dq, k=dk, v=dv), None
