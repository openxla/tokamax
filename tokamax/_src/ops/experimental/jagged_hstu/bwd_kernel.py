# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Native TPU Pallas backward kernel for packed jagged HSTU attention."""

# Dimensions.
#   B       batch (number of packed sequences)
#   T       total packed tokens across all sequences
#   H       attention heads
#   Dqk     query/key head dimension
#   Dv      value head dimension
#   tq, tk  query and key/value tile extents (`block_q`, `block_k`)
#   tc      key chunk extent staged in VMEM (`chunk_rows`)
#   nk      key blocks per chunk (`tc // tk`)
#   tr      raw K/V prefetch extent (`prefetch_blocks * tk`)
#   nq      max query blocks per sequence (`cdiv(max_seq_len, tq)`)

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
import math
from typing import Any, cast

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.jagged_hstu import common

FUSED_BWD_VMEM_HEADROOM_BYTES = 2 * 1024 * 1024
_FUSED_BWD_SCORE_TILES = 4
_FUSED_BWD_PREFETCH_BYTES = 2 * 1024 * 1024
_DIAG_STRIP_ROWS = 256
_TAIL_LOOP_STEP_ROWS = 256


def _diag_query_strips(
    block: int, strip_rows: int = _DIAG_STRIP_ROWS
) -> tuple[tuple[int, int, int], ...]:
  """Returns `(first, rows, keys)` causal strips covering a square diagonal."""
  strips = []
  for first in range(0, block, strip_rows):
    rows = min(strip_rows, block - first)
    keys = min(block, pl.cdiv(first + rows, 128) * 128)
    strips.append((first, rows, keys))
  return tuple(strips)


def _scale_transposed_to_packed(
    acc_t: jax.Array,
    scale: float | jax.Array,
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
  """Scales `[H, D, rows]` f32 accumulators to packed `[rows, H, D]`."""
  casted = (acc_t * scale).astype(dtype)
  return jnp.transpose(casted, (2, 0, 1))


def _fused_backward_tile_updates(
    q_tile: jax.Array,
    do_tile: jax.Array,
    q_t_tile: jax.Array,
    do_t_tile: jax.Array,
    k_tile: jax.Array,
    v_tile: jax.Array,
    valid: jax.Array | None,
    *,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs the five backward matmuls of one (query block, key block) pair.

  Rows outside the sequence must already be zero in all inputs: `valid` only
  removes them from dS and W, and 0 * NaN is NaN.

  Args:
    q_tile: `[H, block_q, D]` queries.
    do_tile: `[H, block_q, Dv]` output gradient, unscaled by `inv_n`.
    q_t_tile: `[H, D, block_q]` transposed queries.
    do_t_tile: `[H, Dv, block_q]` transposed output gradient.
    k_tile: `[H, block_k, D]` keys, unscaled by `alpha`.
    v_tile: `[H, block_k, Dv]` values.
    valid: `[block_q, block_k]` attention mask, or None when every in-sequence
      pair is valid (zeroed out-of-sequence Q/dO rows yield zero W and dS).
    alpha: Score scale applied in f32 after `q_tile @ k_tile^T`.

  Returns:
    Unscaled f32 updates `(dq, dk_t, dv_t)` of shapes `[H, block_q, D]`,
    `[H, D, block_k]`, and `[H, Dv, block_k]`.
  """
  scores = jax.lax.dot(
      q_tile,
      k_tile,
      dimension_numbers=(((2,), (2,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  scores = scores * alpha
  dp = jax.lax.dot(
      do_tile,
      v_tile,
      dimension_numbers=(((2,), (2,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  # One sigmoid gives both SiLU and SiLU'.
  sigmoid = jax.nn.sigmoid(scores)
  silu = scores * sigmoid
  silu_grad = sigmoid + silu * (1.0 - sigmoid)
  weights = silu.astype(do_tile.dtype)
  ds = (dp * silu_grad).astype(k_tile.dtype)
  if valid is not None:
    weights = jnp.where(valid[None, :, :], weights, 0)
    ds = jnp.where(valid[None, :, :], ds, 0)
  dq_update = jax.lax.dot(
      ds,
      k_tile,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  dk_t_update = jax.lax.dot(
      q_t_tile,
      ds,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  dv_t_update = jax.lax.dot(
      do_t_tile,
      weights,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  return dq_update, dk_t_update, dv_t_update


def fused_backward_prefetch_blocks(
    *,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> int:
  """Returns default prefetched key blocks targeting a 2 MiB raw buffer."""
  if block_k <= 0 or num_heads <= 0 or dqk <= 0 or dv_dim <= 0:
    raise ValueError("block_k, num_heads, dqk, and dv_dim must be positive")
  block_bytes = common.vmem_bytes(
      (block_k, num_heads, dqk), dtype
  ) + common.vmem_bytes((block_k, num_heads, dv_dim), dtype)
  return max(_FUSED_BWD_PREFETCH_BYTES // block_bytes, 1)


def _fused_backward_vmem_scratch_specs(
    *,
    chunk_blocks: int,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    dtype: jax.typing.DTypeLike,
    raw_blocks: int,
) -> Mapping[str, Any]:
  """Returns the named VMEM scratch buffers of `_jagged_bwd_fused_kernel`."""
  raw_rows = raw_blocks * block_k
  return {
      "k_t_ref": pltpu.VMEM((chunk_blocks, num_heads, block_k, dqk), dtype),
      "v_t_ref": pltpu.VMEM((chunk_blocks, num_heads, block_k, dv_dim), dtype),
      "dk_acc_ref": pltpu.VMEM(
          (chunk_blocks, num_heads, dqk, block_k), jnp.float32
      ),
      "dv_acc_ref": pltpu.VMEM(
          (chunk_blocks, num_heads, dv_dim, block_k), jnp.float32
      ),
      "q_t_ref": pltpu.VMEM((num_heads, block_q, dqk), dtype),
      "do_t_ref": pltpu.VMEM((num_heads, block_q, dv_dim), dtype),
      "q_tt_ref": pltpu.VMEM((num_heads, dqk, block_q), dtype),
      "do_tt_ref": pltpu.VMEM((num_heads, dv_dim, block_q), dtype),
      "dq_acc_ref": pltpu.VMEM((num_heads, block_q, dqk), jnp.float32),
      "k_raw_ref": pltpu.VMEM((raw_rows, num_heads, dqk), dtype),
      "v_raw_ref": pltpu.VMEM((raw_rows, num_heads, dv_dim), dtype),
      "dk_out_ref": pltpu.VMEM((2, block_k, num_heads, dqk), dtype),
      "dv_out_ref": pltpu.VMEM((2, block_k, num_heads, dv_dim), dtype),
  }


def fused_backward_vmem_bytes(
    chunk_rows: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    prefetch_blocks: int | None = None,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> int:
  """Estimates the fused backward's VMEM use for one key chunk.

  Args:
    chunk_rows: Key chunk size in rows (multiple of `block_k`).
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    prefetch_blocks: Number of raw K/V blocks prefetched ahead (clamped to
      `chunk_rows // block_k`). Defaults to
      `fused_backward_prefetch_blocks(...)` when `None`.
    dtype: Element dtype of Q/K/V and `grad_out`.

  Returns:
    Estimated VMEM usage in bytes.
  """
  if prefetch_blocks is None:
    prefetch_blocks = fused_backward_prefetch_blocks(
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        dtype=dtype,
    )
  chunk_blocks = chunk_rows // block_k
  raw_blocks = min(prefetch_blocks, chunk_blocks)
  scratch_specs = _fused_backward_vmem_scratch_specs(
      chunk_blocks=chunk_blocks,
      block_q=block_q,
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      dtype=dtype,
      raw_blocks=raw_blocks,
  )
  persistent = sum(
      common.vmem_bytes(spec.shape, spec.dtype)
      for spec in scratch_specs.values()
  )
  max_dim = max(dqk, dv_dim)
  kv_f32_temp = max(
      common.vmem_bytes((num_heads, max_dim, block_k), jnp.float32),
      common.vmem_bytes((block_k, num_heads, max_dim), jnp.float32),
  )
  kv_stream = kv_f32_temp
  if raw_blocks < chunk_blocks:
    kv_stream += 2 * (
        common.vmem_bytes((block_k, num_heads, dqk), dtype)
        + common.vmem_bytes((block_k, num_heads, dv_dim), dtype)
    )
  score_temps = _FUSED_BWD_SCORE_TILES * common.vmem_bytes(
      (num_heads, block_q, block_k), jnp.float32
  )
  update_temps = (
      common.vmem_bytes((num_heads, block_q, dqk), jnp.float32)
      + common.vmem_bytes((num_heads, dqk, block_k), jnp.float32)
      + common.vmem_bytes((num_heads, dv_dim, block_k), jnp.float32)
      + common.vmem_bytes((num_heads, block_q, block_k), dtype)
  )
  query_f32_stage = common.vmem_bytes(
      (block_q, num_heads, max_dim), jnp.float32
  )
  query_stream = 2 * (
      2 * common.vmem_bytes((block_q, num_heads, dqk), dtype)
      + common.vmem_bytes((block_q, num_heads, dv_dim), dtype)
  ) + max(score_temps, update_temps, query_f32_stage)
  return persistent + max(kv_stream, query_stream)


def _best_in_linear_range(
    vmem_bytes: Callable[[int], int],
    *,
    lo_k: int,
    hi_k: int,
    unit: int,
    budget: int,
    v_lo: int | None = None,
) -> int:
  """Returns the largest `k` in `[lo_k, hi_k]` whose linear VMEM fits."""
  if lo_k > hi_k:
    return 0
  if v_lo is None:
    v_lo = vmem_bytes(lo_k * unit)
    if v_lo > budget:
      return 0
  if lo_k == hi_k:
    return lo_k
  step = vmem_bytes((lo_k + 1) * unit) - v_lo
  return min(hi_k, lo_k + (budget - v_lo) // step)


def fused_backward_chunk_rows(
    max_seq_len: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    prefetch_blocks: int | None = None,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    vmem_limit_bytes: int | None = None,
) -> int:
  """Returns the largest VMEM-fitting key chunk row count for fused backward.

  Args:
    max_seq_len: Maximum sequence length.
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    prefetch_blocks: Number of raw K/V blocks prefetched ahead. Defaults to
      `fused_backward_prefetch_blocks(...)` when `None`.
    dtype: Element dtype of Q/K/V and `grad_out`.
    vmem_limit_bytes: Optional VMEM limit override in bytes. If `None`, uses
      `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).

  Returns:
    Key chunk row count as a positive multiple of `lcm(block_q, block_k)`.

  Raises:
    ValueError: If a single `lcm(block_q, block_k)` chunk exceeds VMEM budget.
  """
  if max_seq_len <= 0 or num_heads <= 0:
    raise ValueError("max_seq_len and num_heads must be positive")
  if prefetch_blocks is None:
    prefetch_blocks = fused_backward_prefetch_blocks(
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        dtype=dtype,
    )
  limit, budget = common.resolve_vmem_budget(
      vmem_limit_bytes, FUSED_BWD_VMEM_HEADROOM_BYTES
  )
  unit = math.lcm(block_q, block_k)
  unit_blocks = unit // block_k
  hi = pl.cdiv(max_seq_len, unit)
  vmem_bytes = functools.partial(
      fused_backward_vmem_bytes,
      block_q=block_q,
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      prefetch_blocks=prefetch_blocks,
      dtype=dtype,
  )
  v_unit = vmem_bytes(unit)
  if v_unit > budget:
    raise common.vmem_oom_error(
        "backward",
        "key",
        unit,
        v_unit,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        budget=budget,
        limit=limit,
    )

  # `vmem_bytes(k * unit)` is linear for `k <= split_k` (`raw_blocks ==
  # chunk_blocks`) and linear again for `k > split_k` (`raw_blocks` capped).
  split_k = prefetch_blocks // unit_blocks
  if split_k == 0:
    best_k = _best_in_linear_range(
        vmem_bytes, lo_k=1, hi_k=hi, unit=unit, budget=budget, v_lo=v_unit
    )
    return best_k * unit
  best_k = _best_in_linear_range(
      vmem_bytes,
      lo_k=1,
      hi_k=min(hi, split_k),
      unit=unit,
      budget=budget,
      v_lo=v_unit,
  )
  if best_k == split_k:
    best_k = max(
        best_k,
        _best_in_linear_range(
            vmem_bytes, lo_k=split_k + 1, hi_k=hi, unit=unit, budget=budget
        ),
    )
  return best_k * unit


def resolve_backward_tiling(
    max_seq_len: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    chunk_rows: int | None = None,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    vmem_limit_bytes: int | None = None,
) -> tuple[int, int]:
  """Resolves VMEM-fitting `(chunk_rows, prefetch_blocks)` for fused backward.

  When `chunk_rows` is `None`, minimizes the number of key chunks
  `cdiv(max_seq_len, chunk_rows)` first, then picks the largest fitting
  `prefetch_blocks` up to the 2 MiB target. When `chunk_rows` is given, picks
  the largest fitting `prefetch_blocks` for that chunk size.

  Args:
    max_seq_len: Maximum sequence length.
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    chunk_rows: Optional explicit key chunk size in rows.
    dtype: Element dtype of Q/K/V and `grad_out`.
    vmem_limit_bytes: Optional VMEM limit override in bytes. If `None`, uses
      `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).

  Returns:
    Tuple `(chunk_rows, prefetch_blocks)` fitting within the VMEM budget.

  Raises:
    ValueError: If tiling parameters are invalid or exceed TPU VMEM budget.
  """
  if max_seq_len <= 0 or num_heads <= 0:
    raise ValueError("max_seq_len and num_heads must be positive")
  limit, budget = common.resolve_vmem_budget(
      vmem_limit_bytes, FUSED_BWD_VMEM_HEADROOM_BYTES
  )
  default_prefetch = fused_backward_prefetch_blocks(
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      dtype=dtype,
  )
  seq_blocks = pl.cdiv(max_seq_len, block_k)
  unit = math.lcm(block_q, block_k)
  if chunk_rows is not None:
    if chunk_rows <= 0 or chunk_rows % unit:
      raise ValueError(
          "chunk_rows must be a positive multiple of lcm(block_q, block_k)"
      )
    max_prefetch = min(default_prefetch, chunk_rows // block_k, seq_blocks)
    needed = 0
    for candidate in range(max_prefetch, 0, -1):
      needed = fused_backward_vmem_bytes(
          chunk_rows,
          block_q=block_q,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          prefetch_blocks=candidate,
          dtype=dtype,
      )
      if needed <= budget:
        return chunk_rows, candidate
    raise common.vmem_oom_error(
        "backward",
        "key",
        chunk_rows,
        needed,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        budget=budget,
        limit=limit,
    )

  max_chunk_rows = fused_backward_chunk_rows(
      max_seq_len,
      block_q=block_q,
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      prefetch_blocks=1,
      dtype=dtype,
      vmem_limit_bytes=limit,
  )
  min_chunks = pl.cdiv(max_seq_len, max_chunk_rows)
  min_rows = pl.cdiv(pl.cdiv(max_seq_len, min_chunks), unit) * unit
  max_prefetch = min(default_prefetch, max_chunk_rows // block_k, seq_blocks)
  for candidate in range(max_prefetch, 1, -1):
    need_rows = max(min_rows, pl.cdiv(candidate * block_k, unit) * unit)
    if (
        fused_backward_vmem_bytes(
            need_rows,
            block_q=block_q,
            block_k=block_k,
            num_heads=num_heads,
            dqk=dqk,
            dv_dim=dv_dim,
            prefetch_blocks=candidate,
            dtype=dtype,
        )
        <= budget
    ):
      candidate_rows = fused_backward_chunk_rows(
          max_seq_len,
          block_q=block_q,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          prefetch_blocks=candidate,
          dtype=dtype,
          vmem_limit_bytes=limit,
      )
      return candidate_rows, candidate
  return max_chunk_rows, 1


def _key_chunk_extent(
    length: int | jax.Array,
    chunk: int | jax.Array,
    *,
    block_q: int,
    block_k: int,
    chunk_rows: int,
) -> tuple[int | jax.Array, int | jax.Array, int | jax.Array]:
  """Returns `(num_kv_blocks, first_query_block, num_query_blocks)`."""
  chunk_start = chunk * chunk_rows
  num_kv_blocks = jnp.minimum(
      common.cdiv(jnp.maximum(length - chunk_start, 0), block_k),
      chunk_rows // block_k,
  )
  first_query_block = chunk_start // block_q
  num_query_blocks = jnp.maximum(
      common.cdiv(length, block_q) - first_query_block, 0
  )
  return num_kv_blocks, first_query_block, num_query_blocks


def _num_pair_blocks(
    query_block: int | jax.Array,
    length: int | jax.Array,
    chunk: int | jax.Array,
    num_kv_blocks: int | jax.Array,
    *,
    block_q: int,
    block_k: int,
    chunk_rows: int,
) -> int | jax.Array:
  """Returns how many key blocks of `chunk` a `query_block` is paired with."""
  query_end = jnp.minimum((query_block + 1) * block_q, length)
  return jnp.minimum(
      common.cdiv(query_end, block_k) - chunk * (chunk_rows // block_k),
      num_kv_blocks,
  )


def _num_interior_blocks(
    query_block: int | jax.Array,
    max_id: int | jax.Array,
    chunk: int | jax.Array,
    num_pair_blocks: int | jax.Array,
    *,
    block_q: int,
    block_k: int,
    chunk_rows: int,
) -> int | jax.Array:
  """Returns how many leading key blocks of `chunk` need no attention mask."""
  return jnp.clip(
      jnp.minimum(query_block * block_q, max_id) // block_k
      - chunk * (chunk_rows // block_k),
      0,
      num_pair_blocks,
  )


def _is_last_visit(
    query_block: int | jax.Array,
    chunk: int | jax.Array,
    *,
    block_q: int,
    chunk_rows: int,
) -> bool | jax.Array:
  """Returns whether `chunk` is the last key chunk to visit `query_block`."""
  return query_block * block_q < (chunk + 1) * chunk_rows


def _init_dq_accumulator(
    dq_acc_ref,  # [H, tq, Dqk] f32         VMEM accumulator
    dq_partial_hbm_ref,  # [nq, H, tq, Dqk] f32     HBM or None
    *,
    query_block: jax.Array,
    chunk: jax.Array,
) -> None:
  """Initializes `dq_acc_ref` from zeros or a prior key chunk's partial sum."""
  if dq_partial_hbm_ref is None:
    dq_acc_ref[...] = jnp.zeros_like(dq_acc_ref)
    return
  slot_ref = dq_partial_hbm_ref.at[query_block]

  @pl.when(chunk == 0)
  def _zero_dq() -> None:
    dq_acc_ref[...] = jnp.zeros_like(dq_acc_ref)

  @pl.when(chunk > 0)
  def _load_dq_partial() -> None:
    pltpu.sync_copy(slot_ref, dq_acc_ref)


def _make_query_mask_coords(
    query_block: jax.Array,
    max_id: jax.Array,
    block_q: int,
    *,
    row_offset: int | jax.Array = 0,
    num_q_rows: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(q_pos, q_ids)` broadcast vectors for a masked query slice."""
  q_rows = block_q if num_q_rows is None else num_q_rows
  q_pos = (
      query_block * block_q + row_offset + jnp.arange(q_rows, dtype=jnp.int32)
  )[:, None]
  return q_pos, jnp.minimum(q_pos, max_id)


def _step_backward_kv_q_slice(
    # Inputs.
    q_t_ref,  # [H, tq, Dqk] bf16        VMEM head-major
    do_t_ref,  # [H, tq, Dv] bf16         VMEM head-major
    q_tt_ref,  # [H, Dqk, tq] bf16        VMEM transposed
    do_tt_ref,  # [H, Dv, tq] bf16         VMEM transposed
    k_t_ref,  # [nk, H, tk, Dqk] bf16    VMEM head-major
    v_t_ref,  # [nk, H, tk, Dv] bf16     VMEM head-major
    # Outputs.
    dq_acc_ref,  # [H, tq, Dqk] f32         VMEM accumulator
    dk_acc_ref,  # [nk, H, Dqk, tk] f32     VMEM feature-major
    dv_acc_ref,  # [nk, H, Dv, tk] f32      VMEM feature-major
    kv_block: jax.Array,
    *,
    chunk_start: jax.Array,
    alpha: float,
    block_q: int,
    block_k: int,
    row_offset: int | jax.Array = 0,
    num_q_rows: int | None = None,
    num_kv_rows: int | None = None,
    mask_q: tuple[jax.Array, jax.Array] | None = None,
) -> None:
  """Accumulates one `(num_q_rows, num_kv_rows)` tile into `dq`/`dk`/`dv`."""
  q_rows = block_q if num_q_rows is None else num_q_rows
  kv_rows = block_k if num_kv_rows is None else num_kv_rows
  if q_rows == block_q:
    q_tile = q_t_ref[...]
    do_tile = do_t_ref[...]
    q_t_tile = q_tt_ref[...]
    do_t_tile = do_tt_ref[...]
    dq_dst_ref = dq_acc_ref
  else:
    q_slice = (
        slice(row_offset, row_offset + q_rows)
        if isinstance(row_offset, int)
        else pl.ds(pl.multiple_of(row_offset, q_rows), q_rows)
    )
    q_tile = q_t_ref[:, q_slice, :]
    do_tile = do_t_ref[:, q_slice, :]
    q_t_tile = q_tt_ref[:, :, q_slice]
    do_t_tile = do_tt_ref[:, :, q_slice]
    dq_dst_ref = dq_acc_ref.at[:, q_slice, :]

  if kv_rows == block_k:
    k_tile = k_t_ref[kv_block]
    v_tile = v_t_ref[kv_block]
    dk_dst_ref = dk_acc_ref.at[kv_block]
    dv_dst_ref = dv_acc_ref.at[kv_block]
  else:
    k_tile = k_t_ref[kv_block, :, :kv_rows, :]
    v_tile = v_t_ref[kv_block, :, :kv_rows, :]
    dk_dst_ref = dk_acc_ref.at[kv_block, :, :, :kv_rows]
    dv_dst_ref = dv_acc_ref.at[kv_block, :, :, :kv_rows]

  valid = None
  if mask_q is not None:
    q_pos, q_ids = mask_q
    k_pos = (
        chunk_start + kv_block * block_k + jnp.arange(kv_rows, dtype=jnp.int32)
    )[None, :]
    # Staged Q/dO/K/V rows past `length` are zero, so `< length` is redundant.
    valid = (k_pos < q_ids) | (k_pos == q_pos)

  dq_update, dk_t_update, dv_t_update = _fused_backward_tile_updates(
      q_tile,
      do_tile,
      q_t_tile,
      do_t_tile,
      k_tile,
      v_tile,
      valid,
      alpha=alpha,
  )
  dq_dst_ref[...] = dq_dst_ref[...] + dq_update
  dk_dst_ref[...] = dk_dst_ref[...] + dk_t_update
  dv_dst_ref[...] = dv_dst_ref[...] + dv_t_update


def _step_diag_strips(
    step_slice: Callable[..., None],
    make_mask_q: Callable[..., tuple[jax.Array, jax.Array]],
    diag_kv_block: jax.Array,
    diag_strips: tuple[tuple[int, int, int], ...],
    *,
    tile_end: jax.Array,
) -> None:
  """Dispatches the active prefix of diagonal strips for `diag_kv_block`."""
  # Mutually exclusive prefix blocks avoid sequential scf.if barriers between
  # strips (which drain the Mosaic pipeline and cost ~1-3% on TPU7x).
  for count in range(1, len(diag_strips) + 1):

    def _run_prefix(num_strips: int = count) -> None:
      for first, strip_rows, keys in diag_strips[:num_strips]:
        step_slice(
            diag_kv_block,
            row_offset=first,
            num_q_rows=strip_rows,
            num_kv_rows=keys,
            mask_q=make_mask_q(row_offset=first, num_q_rows=strip_rows),
        )

    if len(diag_strips) == 1:
      _run_prefix()
      return
    if count == 1:
      fits = tile_end <= diag_strips[1][0]
    elif count < len(diag_strips):
      fits = (tile_end > diag_strips[count - 1][0]) & (
          tile_end <= diag_strips[count][0]
      )
    else:
      fits = tile_end > diag_strips[count - 1][0]
    pl.when(fits)(_run_prefix)


def _accumulate_kv_range(
    step_slice: Callable[..., None],
    make_mask_q: Callable[..., tuple[jax.Array, jax.Array]],
    num_interior_blocks: int | jax.Array,
    kv_end: int | jax.Array,
    *,
    row_offset: int | jax.Array = 0,
    num_q_rows: int | None = None,
) -> None:
  """Accumulates unmasked and masked key blocks in `[0, kv_end)`."""

  # Keep sibling loops (no lax.cond returning tensors) to avoid VMEM spills.
  @pl.loop(0, num_interior_blocks)
  def _interior(kv_block: jax.Array) -> None:
    step_slice(kv_block, row_offset=row_offset, num_q_rows=num_q_rows)

  @pl.when(num_interior_blocks < kv_end)
  def _masked() -> None:
    mask_q = make_mask_q(row_offset=row_offset, num_q_rows=num_q_rows)

    @pl.loop(num_interior_blocks, kv_end)
    def _body(kv_block: jax.Array) -> None:
      step_slice(
          kv_block,
          row_offset=row_offset,
          num_q_rows=num_q_rows,
          mask_q=mask_q,
      )


def _accumulate_kv_blocks(
    step_slice: Callable[..., None],
    make_mask_q: Callable[..., tuple[jax.Array, jax.Array]],
    num_interior_blocks: int | jax.Array,
    kv_end: int | jax.Array,
    *,
    tile_end: jax.Array,
    max_tail_rows: int,
) -> None:
  """Accumulates key blocks `[0, kv_end)`, splitting partial end-of-seq tails."""
  if max_tail_rows <= 0:
    _accumulate_kv_range(step_slice, make_mask_q, num_interior_blocks, kv_end)
    return

  @pl.when(kv_end > 0)
  def _run() -> None:
    is_partial = tile_end <= max_tail_rows

    @pl.when(jnp.logical_not(is_partial))
    def _full() -> None:
      _accumulate_kv_range(step_slice, make_mask_q, num_interior_blocks, kv_end)

    @pl.when(is_partial)
    def _partial_tail() -> None:
      if max_tail_rows == _TAIL_LOOP_STEP_ROWS:
        # Static 1-step slice for block_q=512 avoids a dynamic loop and pl.ds.
        _accumulate_kv_range(
            step_slice,
            make_mask_q,
            num_interior_blocks,
            kv_end,
            num_q_rows=_TAIL_LOOP_STEP_ROWS,
        )
        return
      num_steps = common.cdiv(tile_end, _TAIL_LOOP_STEP_ROWS)

      @pl.loop(0, num_steps)
      def _tail_step(step_idx: jax.Array) -> None:
        _accumulate_kv_range(
            step_slice,
            make_mask_q,
            num_interior_blocks,
            kv_end,
            row_offset=step_idx * _TAIL_LOOP_STEP_ROWS,
            num_q_rows=_TAIL_LOOP_STEP_ROWS,
        )


def _accumulate_query_block_pairs(
    # Inputs.
    q_t_ref,  # [H, tq, Dqk] bf16        VMEM head-major
    do_t_ref,  # [H, tq, Dv] bf16         VMEM head-major
    q_tt_ref,  # [H, Dqk, tq] bf16        VMEM transposed
    do_tt_ref,  # [H, Dv, tq] bf16         VMEM transposed
    k_t_ref,  # [nk, H, tk, Dqk] bf16    VMEM head-major
    v_t_ref,  # [nk, H, tk, Dv] bf16     VMEM head-major
    # Outputs.
    dq_acc_ref,  # [H, tq, Dqk] f32         VMEM accumulator
    dk_acc_ref,  # [nk, H, Dqk, tk] f32     VMEM feature-major
    dv_acc_ref,  # [nk, H, Dv, tk] f32      VMEM feature-major
    *,
    query_block: jax.Array,
    chunk: jax.Array,
    chunk_start: jax.Array,
    length: jax.Array,
    max_id: jax.Array,
    num_kv_blocks: int | jax.Array,
    num_interior_blocks: int | jax.Array,
    num_pair_blocks: int | jax.Array,
    alpha: float,
    block_q: int,
    block_k: int,
    chunk_rows: int,
    has_off_diag: bool,
) -> None:
  """Accumulates all causal key blocks in the current chunk for one query."""
  diag_strips = (
      _diag_query_strips(block_q)
      if block_q == block_k and block_q >= 512
      else None
  )
  max_tail_rows = (
      ((block_q - 1) // _TAIL_LOOP_STEP_ROWS) * _TAIL_LOOP_STEP_ROWS
      if block_q >= 512
      else 0
  )
  step_slice = functools.partial(
      _step_backward_kv_q_slice,
      q_t_ref,
      do_t_ref,
      q_tt_ref,
      do_tt_ref,
      k_t_ref,
      v_t_ref,
      dq_acc_ref,
      dk_acc_ref,
      dv_acc_ref,
      chunk_start=chunk_start,
      alpha=alpha,
      block_q=block_q,
      block_k=block_k,
  )
  make_mask_q = functools.partial(
      _make_query_mask_coords,
      query_block,
      max_id,
      block_q,
  )
  tile_end = length - query_block * block_q
  if diag_strips is not None and not has_off_diag:
    _step_diag_strips(
        step_slice, make_mask_q, jnp.int32(0), diag_strips, tile_end=tile_end
    )
    return

  if diag_strips is None:
    diag_pair = None
    kv_end = num_pair_blocks
  else:
    diag_kv_block = query_block - chunk * (chunk_rows // block_k)
    has_diag = diag_kv_block < num_kv_blocks
    diag_pair = (diag_kv_block, has_diag)
    kv_end = jnp.where(has_diag, num_pair_blocks - 1, num_pair_blocks)

  _accumulate_kv_blocks(
      step_slice,
      make_mask_q,
      num_interior_blocks,
      kv_end,
      tile_end=tile_end,
      max_tail_rows=max_tail_rows,
  )
  if diag_strips is not None and diag_pair is not None:
    diag_kv_block, has_diag = diag_pair

    @pl.when(has_diag)
    def _diag() -> None:
      _step_diag_strips(
          step_slice, make_mask_q, diag_kv_block, diag_strips, tile_end=tile_end
      )


def _finalize_dq_accumulator(
    dq_acc_ref,  # [H, tq, Dqk] f32         VMEM accumulator
    dq_dst_ref,  # [<=tq, H, Dqk] bf16      VMEM BoundedSlice
    dq_partial_hbm_ref,  # [nq, H, tq, Dqk] f32     HBM or None
    *,
    query_block: jax.Array,
    chunk: jax.Array,
    dq_dk_scale: jax.Array,
    block_q: int,
    chunk_rows: int,
) -> None:
  """Emits final scaled `dQ` or saves a partial sum for later key chunks."""

  def _emit_dq() -> None:
    dq_dst_ref[...] = common.scale_to_packed(
        dq_acc_ref[...], dq_dk_scale, dq_dst_ref.dtype
    )

  if dq_partial_hbm_ref is None:
    _emit_dq()
    return
  is_last_visit = _is_last_visit(
      query_block, chunk, block_q=block_q, chunk_rows=chunk_rows
  )
  pl.when(is_last_visit)(_emit_dq)

  @pl.when(jnp.logical_not(is_last_visit))
  def _store_dq_partial() -> None:
    pltpu.sync_copy(dq_acc_ref, dq_partial_hbm_ref.at[query_block])


def _accumulate_key_chunk_queries(
    # Inputs.
    q_hbm_ref,  # [T, H, Dqk] bf16          full array, HBM
    do_hbm_ref,  # [T, H, Dv] bf16           full array, HBM
    # Outputs.
    dq_hbm_ref,  # [T, H, Dqk] bf16          full array, HBM
    dq_partial_hbm_ref,  # [nq, H, tq, Dqk] f32      HBM or None
    # Scratch.
    k_t_ref,  # [nk, H, tk, Dqk] bf16     VMEM head-major
    v_t_ref,  # [nk, H, tk, Dv] bf16      VMEM head-major
    dk_acc_ref,  # [nk, H, Dqk, tk] f32      VMEM feature-major
    dv_acc_ref,  # [nk, H, Dv, tk] f32       VMEM feature-major
    q_t_ref,  # [H, tq, Dqk] bf16         VMEM head-major
    do_t_ref,  # [H, tq, Dv] bf16          VMEM head-major
    q_tt_ref,  # [H, Dqk, tq] bf16         VMEM transposed
    do_tt_ref,  # [H, Dv, tq] bf16          VMEM transposed
    dq_acc_ref,  # [H, tq, Dqk] f32          VMEM accumulator
    *,
    start: jax.Array,
    length: jax.Array,
    max_id: jax.Array,
    chunk: jax.Array,
    chunk_start: jax.Array,
    first_query_block: int | jax.Array,
    num_query_blocks: int | jax.Array,
    num_kv_blocks: int | jax.Array,
    alpha: float,
    dq_dk_scale: jax.Array,
    block_q: int,
    block_k: int,
    chunk_rows: int,
    has_off_diag: bool,
) -> None:
  """Streams Q/dO blocks from the chunk's diagonal to sequence end."""
  multi_chunk = dq_partial_hbm_ref is not None

  def _accumulate(
      q_step: pltpu.PipelineStep,
      q_stage_ref,  # [<=tq, H, Dqk] bf16  VMEM BoundedSlice
      do_stage_ref,  # [<=tq, H, Dv] bf16   VMEM BoundedSlice
      dq_dst_ref,  # [<=tq, H, Dqk] bf16  VMEM BoundedSlice
  ) -> None:
    (query_step,) = q_step.index
    query_block = first_query_block + query_step
    query_positions = query_block * block_q + jnp.arange(
        block_q, dtype=jnp.int32
    )
    # Zero Q/dO rows past `length` before dK/dV matmuls.
    row_valid = query_positions[None, :, None] < length
    q_tile = common.stage_head_major(q_stage_ref, row_valid, q_t_ref.dtype)
    q_t_ref[...] = q_tile
    q_tt_ref[...] = jnp.swapaxes(q_tile, 1, 2)
    do_tile = common.stage_head_major(do_stage_ref, row_valid, do_t_ref.dtype)
    do_t_ref[...] = do_tile
    do_tt_ref[...] = jnp.swapaxes(do_tile, 1, 2)
    _init_dq_accumulator(
        dq_acc_ref,
        dq_partial_hbm_ref,
        query_block=query_block,
        chunk=chunk,
    )
    num_pair_blocks = _num_pair_blocks(
        query_block,
        length,
        chunk,
        num_kv_blocks,
        block_q=block_q,
        block_k=block_k,
        chunk_rows=chunk_rows,
    )
    num_interior_blocks = _num_interior_blocks(
        query_block,
        max_id,
        chunk,
        num_pair_blocks,
        block_q=block_q,
        block_k=block_k,
        chunk_rows=chunk_rows,
    )
    _accumulate_query_block_pairs(
        q_t_ref,
        do_t_ref,
        q_tt_ref,
        do_tt_ref,
        k_t_ref,
        v_t_ref,
        dq_acc_ref,
        dk_acc_ref,
        dv_acc_ref,
        query_block=query_block,
        chunk=chunk,
        chunk_start=chunk_start,
        length=length,
        max_id=max_id,
        num_kv_blocks=num_kv_blocks,
        num_interior_blocks=num_interior_blocks,
        num_pair_blocks=num_pair_blocks,
        alpha=alpha,
        block_q=block_q,
        block_k=block_k,
        chunk_rows=chunk_rows,
        has_off_diag=has_off_diag,
    )
    _finalize_dq_accumulator(
        dq_acc_ref,
        dq_dst_ref,
        dq_partial_hbm_ref,
        query_block=query_block,
        chunk=chunk,
        dq_dk_scale=dq_dk_scale,
        block_q=block_q,
        chunk_rows=chunk_rows,
    )

  def _query_window(query_step):
    query_block = first_query_block + query_step
    row_start, size = common.clamped_packed_window(
        start,
        query_block * block_q,
        length,
        q_hbm_ref.shape[0],
        block_q,
    )
    return pl.ds(row_start, size), 0, 0

  def _dq_window(query_step):
    query_block = first_query_block + query_step
    row_start, size = common.clamped_packed_window(
        start,
        query_block * block_q,
        length,
        dq_hbm_ref.shape[0],
        block_q,
    )
    if multi_chunk:
      is_last_visit = _is_last_visit(
          query_block, chunk, block_q=block_q, chunk_rows=chunk_rows
      )
      size = jnp.where(is_last_visit, size, 0)
    return pl.ds(row_start, size), 0, 0

  pltpu.emit_pipeline(
      _accumulate,
      grid=(num_query_blocks,),
      in_specs=tuple(
          common.packed_block_spec(ref, block_q, _query_window)
          for ref in (q_hbm_ref, do_hbm_ref)
      ),
      out_specs=(common.packed_block_spec(dq_hbm_ref, block_q, _dq_window),),
      dimension_semantics=(pltpu.ARBITRARY,),
      _explicit_indices=True,
  )(q_hbm_ref, do_hbm_ref, dq_hbm_ref)


@dataclasses.dataclass(frozen=True)
class _BwdRefs:
  """HBM, VMEM, SMEM, and semaphore refs for `_jagged_bwd_fused_kernel`."""

  seq_offsets: Any
  num_targets: Any
  q_hbm: Any
  k_hbm: Any
  v_hbm: Any
  do_hbm: Any
  dq_hbm: Any
  dk_hbm: Any
  dv_hbm: Any
  dq_partial_hbm: Any
  k_t: Any
  v_t: Any
  dk_acc: Any
  dv_acc: Any
  q_t: Any
  do_t: Any
  q_tt: Any
  do_tt: Any
  dq_acc: Any
  k_raw: Any
  v_raw: Any
  dk_out: Any
  dv_out: Any
  raw_kv_sems: Any
  dkv_sems: Any
  dkv_row: Any
  dkv_size: Any


@dataclasses.dataclass(frozen=True)
class _BwdTiling:
  """Static tiling and scaling constants for `_jagged_bwd_fused_kernel`."""

  alpha: float
  inv_n: jax.Array
  dq_dk_scale: jax.Array
  block_q: int
  block_k: int
  chunk_rows: int
  max_seq_len: int
  max_active_blocks: int
  raw_blocks: int
  total_rows: int
  multi_chunk: bool


def _seq_span(
    refs: _BwdRefs, tiling: _BwdTiling, seq: int | jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Returns clamped `(start, length)` for sequence `seq`."""
  start = jnp.clip(refs.seq_offsets[seq], 0, tiling.total_rows)
  end = jnp.clip(refs.seq_offsets[seq + 1], start, tiling.total_rows)
  length = jnp.minimum(end - start, tiling.max_seq_len)
  return start, length


def _next_nonempty(
    refs: _BwdRefs, tiling: _BwdTiling, index: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Advances from `index` to the next non-empty sequence."""
  start, length = _seq_span(refs, tiling, index)
  return jax.lax.while_loop(
      lambda state: state[2] == 0,
      lambda state: (state[0] + 1, *_seq_span(refs, tiling, state[0] + 1)),
      (index, start, length),
  )


def _count_programs(
    refs: _BwdRefs, tiling: _BwdTiling, seq: jax.Array, count: jax.Array
) -> jax.Array:
  """Accumulates the active key-chunk program count for sequence `seq`."""
  _, length = _seq_span(refs, tiling, seq)
  if tiling.multi_chunk:
    return count + common.cdiv(length, tiling.chunk_rows)
  return count + (length > 0).astype(jnp.int32)


def _raw_kv_copies(
    refs: _BwdRefs,
    tiling: _BwdTiling,
    seq_start: jax.Array,
    seq_length: jax.Array,
    chunk_index: jax.Array,
) -> list[Any]:
  """Builds async DMA descriptors for leading raw K/V prefetch blocks."""
  offset = chunk_index * tiling.chunk_rows
  row = seq_start + offset
  size = jnp.minimum(seq_length - offset, refs.k_raw.shape[0])
  return [
      pltpu.make_async_copy(
          hbm_ref.at[pl.ds(row, size)],
          raw_ref.at[pl.ds(0, size)],
          refs.raw_kv_sems.at[idx],
      )
      for idx, (hbm_ref, raw_ref) in enumerate(
          ((refs.k_hbm, refs.k_raw), (refs.v_hbm, refs.v_raw))
      )
  ]


def _stage_kv_block(
    refs: _BwdRefs,
    kv_block: jax.Array,
    k_stage_ref: Any,
    v_stage_ref: Any,
    *,
    chunk_start: jax.Array,
    length: jax.Array,
    block_k: int,
) -> None:
  """Stages one K/V tile into head-major VMEM and zeroes its accumulators."""
  key_positions = (
      chunk_start + kv_block * block_k + jnp.arange(block_k, dtype=jnp.int32)
  )
  # Zero K/V rows past `length` before matmuls (0 * NaN is NaN).
  key_valid = key_positions[None, :, None] < length
  refs.k_t[kv_block] = common.stage_head_major(
      k_stage_ref, key_valid, refs.k_t.dtype
  )
  refs.v_t[kv_block] = common.stage_head_major(
      v_stage_ref, key_valid, refs.v_t.dtype
  )
  refs.dk_acc[kv_block] = jnp.zeros(refs.dk_acc.shape[1:], refs.dk_acc.dtype)
  refs.dv_acc[kv_block] = jnp.zeros(refs.dv_acc.shape[1:], refs.dv_acc.dtype)


def _stage_rest_kv_blocks(
    refs: _BwdRefs,
    tiling: _BwdTiling,
    *,
    start: jax.Array,
    length: jax.Array,
    chunk_start: jax.Array,
    num_kv_blocks: int | jax.Array,
) -> None:
  """Streams key blocks `[raw_blocks, num_kv_blocks)` from HBM to VMEM."""

  def _stage_step(
      kv_step: pltpu.PipelineStep, k_stage_ref: Any, v_stage_ref: Any
  ) -> None:
    (step_idx,) = kv_step.index
    _stage_kv_block(
        refs,
        tiling.raw_blocks + step_idx,
        k_stage_ref,
        v_stage_ref,
        chunk_start=chunk_start,
        length=length,
        block_k=tiling.block_k,
    )

  def _rest_kv_window(kv_step: jax.Array) -> tuple[Any, int, int]:
    offset = chunk_start + (tiling.raw_blocks + kv_step) * tiling.block_k
    size = jnp.minimum(length - offset, tiling.block_k)
    return pl.ds(start + offset, size), 0, 0

  pltpu.emit_pipeline(
      _stage_step,
      grid=(jnp.maximum(num_kv_blocks - tiling.raw_blocks, 0),),
      in_specs=tuple(
          common.packed_block_spec(ref, tiling.block_k, _rest_kv_window)
          for ref in (refs.k_hbm, refs.v_hbm)
      ),
      dimension_semantics=(pltpu.ARBITRARY,),
      _explicit_indices=True,
  )(refs.k_hbm, refs.v_hbm)


def _stage_key_chunk_kv(
    refs: _BwdRefs,
    tiling: _BwdTiling,
    *,
    start: jax.Array,
    length: jax.Array,
    chunk: jax.Array,
    chunk_start: jax.Array,
    num_kv_blocks: int | jax.Array,
    has_next: jax.Array,
    next_start: jax.Array,
    next_length: jax.Array,
    next_chunk: jax.Array,
) -> None:
  """Waits for prefetched K/V, stages them, prefetches next, and streams rest."""
  for copy in _raw_kv_copies(refs, tiling, start, length, chunk):
    copy.wait()

  stage_raw_blocks = (
      num_kv_blocks
      if tiling.raw_blocks >= tiling.max_active_blocks
      else jnp.minimum(num_kv_blocks, tiling.raw_blocks)
  )

  @pl.loop(0, stage_raw_blocks)
  def _stage_raw(kv_block) -> None:
    rows = pl.ds(
        pl.multiple_of(kv_block * tiling.block_k, tiling.block_k),
        tiling.block_k,
    )
    _stage_kv_block(
        refs,
        kv_block,
        refs.k_raw.at[rows],
        refs.v_raw.at[rows],
        chunk_start=chunk_start,
        length=length,
        block_k=tiling.block_k,
    )

  @pl.when(has_next)
  def _prefetch_next_raw_kv() -> None:
    for copy in _raw_kv_copies(
        refs, tiling, next_start, next_length, next_chunk
    ):
      copy.start()

  if tiling.raw_blocks < tiling.max_active_blocks:
    _stage_rest_kv_blocks(
        refs,
        tiling,
        start=start,
        length=length,
        chunk_start=chunk_start,
        num_kv_blocks=num_kv_blocks,
    )


def _dkv_copies(
    refs: _BwdRefs,
    *,
    slot: int | jax.Array,
    row: jax.Array,
    size: jax.Array,
) -> list[Any]:
  """Builds async DMA descriptors for one rotating dK/dV output slot."""
  return [
      pltpu.make_async_copy(
          out_ref.at[slot, pl.ds(0, size)],
          hbm_ref.at[pl.ds(row, size)],
          refs.dkv_sems.at[slot, idx],
      )
      for idx, (out_ref, hbm_ref) in enumerate(
          ((refs.dk_out, refs.dk_hbm), (refs.dv_out, refs.dv_hbm))
      )
  ]


def _wait_dkv_slot(refs: _BwdRefs, *, slot: int | jax.Array) -> None:
  """Waits for an in-flight dK/dV writeback in `slot`, if any."""

  @pl.when(refs.dkv_size[slot] > 0)
  def _wait() -> None:
    for copy in _dkv_copies(
        refs,
        slot=slot,
        row=refs.dkv_row[slot],
        size=refs.dkv_size[slot],
    ):
      copy.wait()
    refs.dkv_size[slot] = 0


def _emit_dkv_chunk(
    refs: _BwdRefs,
    tiling: _BwdTiling,
    *,
    start: jax.Array,
    length: jax.Array,
    chunk_start: jax.Array,
    num_kv_blocks: int | jax.Array,
    dkv_slot: jax.Array,
) -> None:
  """Writes a key chunk's dK/dV blocks via two rotating staging slots."""

  @pl.loop(0, num_kv_blocks)
  def _emit_block(kv_block: jax.Array) -> None:
    slot = (dkv_slot + kv_block) & 1
    _wait_dkv_slot(refs, slot=slot)
    refs.dk_out[slot] = _scale_transposed_to_packed(
        refs.dk_acc[kv_block], tiling.dq_dk_scale, refs.dk_out.dtype
    )
    refs.dv_out[slot] = _scale_transposed_to_packed(
        refs.dv_acc[kv_block], tiling.inv_n, refs.dv_out.dtype
    )
    offset = chunk_start + kv_block * tiling.block_k
    row = start + offset
    size = jnp.minimum(length - offset, tiling.block_k)
    for copy in _dkv_copies(refs, slot=slot, row=row, size=size):
      copy.start()
    refs.dkv_row[slot] = row
    refs.dkv_size[slot] = size


def _run_program(
    refs: _BwdRefs,
    tiling: _BwdTiling,
    list_step: jax.Array,
    state: Any,
    *,
    num_programs: jax.Array,
) -> Any:
  """Executes one active key-chunk program and returns the next carry state."""
  has_next = list_step + 1 < num_programs
  if tiling.multi_chunk:
    sequence, start, length, chunk, dkv_slot = state
    more_chunks = (chunk + 1) * tiling.chunk_rows < length
    advance_seq = has_next & jnp.logical_not(more_chunks)
    next_chunk = jnp.where(more_chunks, chunk + 1, jnp.int32(0))
  else:
    sequence, start, length, dkv_slot = state
    chunk = jnp.int32(0)
    advance_seq = has_next
    next_chunk = jnp.int32(0)
  max_id = length - jnp.clip(refs.num_targets[sequence], 0, length)
  next_seq, next_start, next_length = jax.lax.cond(
      advance_seq,
      lambda: _next_nonempty(refs, tiling, sequence + 1),
      lambda: (sequence, start, length),
  )
  chunk_start = chunk * tiling.chunk_rows
  num_kv_blocks, first_query_block, num_query_blocks = _key_chunk_extent(
      length,
      chunk,
      block_q=tiling.block_q,
      block_k=tiling.block_k,
      chunk_rows=tiling.chunk_rows,
  )

  # 1. Wait for raw K/V rows, stage them, then prefetch next program.
  _stage_key_chunk_kv(
      refs,
      tiling,
      start=start,
      length=length,
      chunk=chunk,
      chunk_start=chunk_start,
      num_kv_blocks=num_kv_blocks,
      has_next=has_next,
      next_start=next_start,
      next_length=next_length,
      next_chunk=next_chunk,
  )

  # 2. Stream Q/dO blocks from the chunk's diagonal to sequence end.
  _accumulate_key_chunk_queries(
      refs.q_hbm,
      refs.do_hbm,
      refs.dq_hbm,
      refs.dq_partial_hbm,
      refs.k_t,
      refs.v_t,
      refs.dk_acc,
      refs.dv_acc,
      refs.q_t,
      refs.do_t,
      refs.q_tt,
      refs.do_tt,
      refs.dq_acc,
      start=start,
      length=length,
      max_id=max_id,
      chunk=chunk,
      chunk_start=chunk_start,
      first_query_block=first_query_block,
      num_query_blocks=num_query_blocks,
      num_kv_blocks=num_kv_blocks,
      alpha=tiling.alpha,
      dq_dk_scale=tiling.dq_dk_scale,
      block_q=tiling.block_q,
      block_k=tiling.block_k,
      chunk_rows=tiling.chunk_rows,
      has_off_diag=tiling.max_seq_len > tiling.block_q,
  )

  # 3. Write the chunk's dK/dV via 2 rotating staging slots.
  _emit_dkv_chunk(
      refs,
      tiling,
      start=start,
      length=length,
      chunk_start=chunk_start,
      num_kv_blocks=num_kv_blocks,
      dkv_slot=dkv_slot,
  )

  next_slot = (dkv_slot + num_kv_blocks) & 1
  if tiling.multi_chunk:
    return next_seq, next_start, next_length, next_chunk, next_slot
  return next_seq, next_start, next_length, next_slot


def _run_programs(
    refs: _BwdRefs, tiling: _BwdTiling, num_programs: jax.Array
) -> None:
  """Runs all active key-chunk programs with overlapped K/V and dK/dV DMAs."""
  first_seq, s0, l0 = _next_nonempty(refs, tiling, jnp.int32(0))
  for slot in range(2):
    refs.dkv_size[slot] = 0
  for copy in _raw_kv_copies(refs, tiling, s0, l0, jnp.int32(0)):
    copy.start()

  init_state: Any = (
      (first_seq, s0, l0, jnp.int32(0), jnp.int32(0))
      if tiling.multi_chunk
      else (first_seq, s0, l0, jnp.int32(0))
  )
  jax.lax.fori_loop(
      0,
      num_programs,
      functools.partial(_run_program, refs, tiling, num_programs=num_programs),
      init_state,
  )
  for slot in range(2):
    _wait_dkv_slot(refs, slot=slot)


def _jagged_bwd_fused_kernel(
    # Inputs.
    seq_offsets_ref,  # [B + 1] i32             SMEM
    num_targets_ref,  # [B] i32                 SMEM
    attn_scale_ref,  # [1] f32                 SMEM
    q_hbm_ref,  # [T, H, Dqk] bf16        full array, HBM
    k_hbm_ref,  # [T, H, Dqk] bf16        full array, HBM
    v_hbm_ref,  # [T, H, Dv] bf16         full array, HBM
    do_hbm_ref,  # [T, H, Dv] bf16         full array, HBM
    # Outputs.
    out_refs,  # dict: dq/dk/dv HBM, dq_partial [nq, H, tq, Dqk] f32
    *,
    # Scratch.
    k_t_ref,  # [nk, H, tk, Dqk] bf16   VMEM head-major
    v_t_ref,  # [nk, H, tk, Dv] bf16    VMEM head-major
    dk_acc_ref,  # [nk, H, Dqk, tk] f32    VMEM feature-major
    dv_acc_ref,  # [nk, H, Dv, tk] f32     VMEM feature-major
    q_t_ref,  # [H, tq, Dqk] bf16       VMEM head-major
    do_t_ref,  # [H, tq, Dv] bf16        VMEM head-major
    q_tt_ref,  # [H, Dqk, tq] bf16       VMEM transposed
    do_tt_ref,  # [H, Dv, tq] bf16        VMEM transposed
    dq_acc_ref,  # [H, tq, Dqk] f32        VMEM accumulator
    k_raw_ref,  # [tr, H, Dqk] bf16       VMEM raw prefetch
    v_raw_ref,  # [tr, H, Dv] bf16        VMEM raw prefetch
    dk_out_ref,  # [2, tk, H, Dqk] bf16    VMEM double-buffered write
    dv_out_ref,  # [2, tk, H, Dv] bf16     VMEM double-buffered write
    raw_kv_sems,  # [2]                     DMA semaphores (K, V)
    dkv_sems,  # [2, 2]                  DMA semaphores (slot x dK/dV)
    dkv_row_ref,  # [2] i32                 SMEM in-flight HBM row per slot
    dkv_size_ref,  # [2] i32                 SMEM in-flight rows (0 = idle)
    alpha: float,
    block_k: int,
    block_q: int,
    chunk_rows: int,
    max_seq_len: int,
) -> None:
  """Computes dQ/dK/dV with overlapped K/V and dK/dV DMAs."""
  inv_n = attn_scale_ref[0]
  refs = _BwdRefs(
      seq_offsets=seq_offsets_ref,
      num_targets=num_targets_ref,
      q_hbm=q_hbm_ref,
      k_hbm=k_hbm_ref,
      v_hbm=v_hbm_ref,
      do_hbm=do_hbm_ref,
      dq_hbm=out_refs["dq"],
      dk_hbm=out_refs["dk"],
      dv_hbm=out_refs["dv"],
      dq_partial_hbm=out_refs["dq_partial"],
      k_t=k_t_ref,
      v_t=v_t_ref,
      dk_acc=dk_acc_ref,
      dv_acc=dv_acc_ref,
      q_t=q_t_ref,
      do_t=do_t_ref,
      q_tt=q_tt_ref,
      do_tt=do_tt_ref,
      dq_acc=dq_acc_ref,
      k_raw=k_raw_ref,
      v_raw=v_raw_ref,
      dk_out=dk_out_ref,
      dv_out=dv_out_ref,
      raw_kv_sems=raw_kv_sems,
      dkv_sems=dkv_sems,
      dkv_row=dkv_row_ref,
      dkv_size=dkv_size_ref,
  )
  chunk_blocks = chunk_rows // block_k
  tiling = _BwdTiling(
      alpha=alpha,
      inv_n=inv_n,
      dq_dk_scale=alpha * inv_n,
      block_q=block_q,
      block_k=block_k,
      chunk_rows=chunk_rows,
      max_seq_len=max_seq_len,
      max_active_blocks=min(chunk_blocks, pl.cdiv(max_seq_len, block_k)),
      raw_blocks=k_raw_ref.shape[0] // block_k,
      total_rows=refs.dq_hbm.shape[0],
      multi_chunk=refs.dq_partial_hbm is not None,
  )

  dk_zero_buf = refs.dk_out.at[0]
  dv_zero_buf = refs.dv_out.at[0]
  common.zero_tail(
      (
          (dk_zero_buf, refs.dq_hbm, refs.dkv_sems.at[0, 0]),
          (dk_zero_buf, refs.dk_hbm, refs.dkv_sems.at[0, 1]),
          (dv_zero_buf, refs.dv_hbm, refs.dkv_sems.at[1, 0]),
      ),
      refs.seq_offsets,
      tile_rows=block_k,
  )

  num_sequences = refs.seq_offsets.shape[0] - 1
  num_programs = jax.lax.fori_loop(
      0,
      num_sequences,
      functools.partial(_count_programs, refs, tiling),
      jnp.int32(0),
  )

  @pl.when(num_programs > 0)
  def _run() -> None:
    _run_programs(refs, tiling, num_programs)


@functools.partial(
    jax.jit,
    static_argnames=(
        "alpha",
        "block_k",
        "block_q",
        "chunk_rows",
        "max_seq_len",
        "prefetch_blocks",
        "vmem_limit_bytes",
    ),
)
def _launch_fused_backward_kernel(
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    grad_out: jax.Array,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    chunk_rows: int,
    max_seq_len: int,
    prefetch_blocks: int,
    vmem_limit_bytes: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs `_jagged_bwd_fused_kernel` under `jax.jit` for SMEM and Refs."""
  total_rows, num_heads, dqk = q.shape
  _, _, dv_dim = v.shape
  chunk_blocks = chunk_rows // block_k
  dq_struct = pltpu.HBM((total_rows, num_heads, dqk), q.dtype)
  dk_struct = pltpu.HBM((total_rows, num_heads, dqk), k.dtype)
  dv_struct = pltpu.HBM((total_rows, num_heads, dv_dim), v.dtype)
  dq_partial_struct = None
  if max_seq_len > chunk_rows:
    # All chunks of one sequence finish before the next starts, so one sequence
    # buffer suffices instead of sizing by total_rows.
    dq_partial_struct = pltpu.HBM(
        (
            pl.cdiv(max_seq_len, block_q),
            num_heads,
            block_q,
            dqk,
        ),
        jnp.float32,
    )
  out_type: dict[str, Any] = {
      "dq": dq_struct,
      "dk": dk_struct,
      "dv": dv_struct,
      "dq_partial": dq_partial_struct,
  }
  scratch_types = {
      **_fused_backward_vmem_scratch_specs(
          chunk_blocks=chunk_blocks,
          block_q=block_q,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          dtype=q.dtype,
          raw_blocks=prefetch_blocks,
      ),
      "raw_kv_sems": pltpu.SemaphoreType.DMA((2,)),
      "dkv_sems": pltpu.SemaphoreType.DMA((2, 2)),
      "dkv_row_ref": pltpu.SMEM((2,), jnp.int32),
      "dkv_size_ref": pltpu.SMEM((2,), jnp.int32),
  }
  kernel = pl.kernel(
      functools.partial(
          _jagged_bwd_fused_kernel,
          alpha=alpha,
          block_k=block_k,
          block_q=block_q,
          chunk_rows=chunk_rows,
          max_seq_len=max_seq_len,
      ),
      out_type=out_type,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types=scratch_types,
      compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit_bytes),
      name="pallas_jagged_hstu_attention_bwd_fused",
  )
  res = kernel(
      pltpu.with_memory_space_constraint(seq_offsets, pltpu.SMEM),
      pltpu.with_memory_space_constraint(num_targets, pltpu.SMEM),
      pltpu.with_memory_space_constraint(attn_scale, pltpu.SMEM),
      pltpu.with_memory_space_constraint(q, pltpu.HBM),
      pltpu.with_memory_space_constraint(k, pltpu.HBM),
      pltpu.with_memory_space_constraint(v, pltpu.HBM),
      pltpu.with_memory_space_constraint(grad_out, pltpu.HBM),
  )
  return (
      cast(jax.Array, res["dq"]),
      cast(jax.Array, res["dk"]),
      cast(jax.Array, res["dv"]),
  )


def native_jagged_hstu_attention_backward(
    grad_out: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
    block_k: int,
    block_q: int,
    chunk_rows: int | None = None,
    prefetch_blocks: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs the single-core fused backward with overlapped K/V and dK/dV DMAs.

  Always launches on 1 TensorCore (`num_cores=1`), including on multi-core TPUs.
  Every sequence must satisfy `length <= max_seq_len`: gradient outputs are
  uninitialized HBM buffers, so rows past `max_seq_len` of an out-of-contract
  sequence are not written (trailing rows `[seq_offsets[-1], T)` are zeroed).

  Args:
    grad_out: Packed output gradient `[T, H, Dv]` in bf16.
    q: Packed queries `[T, H, Dqk]` in bf16.
    k: Packed keys `[T, H, Dqk]` in bf16.
    v: Packed values `[T, H, Dv]` in bf16.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    num_targets: Target counts per sequence `[B]`.
    attn_scale: Scalar inverse normalization factor (`inv_n`).
    max_seq_len: Maximum sequence length in the batch.
    alpha: Query-key dot-product scale.
    block_k: Key/value tile size in rows (multiple of 128).
    block_q: Query tile size in rows (multiple of 128).
    chunk_rows: Optional key chunk size in rows (positive multiple of
      `lcm(block_q, block_k)`). Resolved automatically when `None`.
    prefetch_blocks: Optional raw K/V blocks prefetched ahead (in `[1,
      chunk_rows // block_k]`). Resolved automatically when `None`.
    vmem_limit_bytes: Optional Mosaic VMEM limit override in bytes. If `None`,
      uses `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).

  Returns:
    Packed gradients `(dq, dk, dv)` matching `q, k, v`.

  Raises:
    ValueError: If tiling parameters are invalid or exceed TPU VMEM budget.
  """
  total_rows, num_heads, dqk = q.shape
  if max_seq_len <= 0 or num_heads <= 0:
    raise ValueError("max_seq_len and num_heads must be positive")
  _, _, dv_dim = v.shape
  limit, budget = common.resolve_vmem_budget(
      vmem_limit_bytes, FUSED_BWD_VMEM_HEADROOM_BYTES
  )
  if prefetch_blocks is None:
    chunk_rows, prefetch_blocks = resolve_backward_tiling(
        max_seq_len,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        chunk_rows=chunk_rows,
        dtype=q.dtype,
        vmem_limit_bytes=limit,
    )
  else:
    unit = math.lcm(block_q, block_k)
    if chunk_rows is None:
      chunk_rows = fused_backward_chunk_rows(
          max_seq_len,
          block_q=block_q,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          prefetch_blocks=prefetch_blocks,
          dtype=q.dtype,
          vmem_limit_bytes=limit,
      )
    elif chunk_rows <= 0 or chunk_rows % unit:
      raise ValueError(
          "chunk_rows must be a positive multiple of lcm(block_q, block_k)"
      )
    chunk_blocks = chunk_rows // block_k
    if not 1 <= prefetch_blocks <= chunk_blocks:
      raise ValueError(
          f"prefetch_blocks={prefetch_blocks} must be in [1, {chunk_blocks}]"
      )
    needed = fused_backward_vmem_bytes(
        chunk_rows,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        prefetch_blocks=prefetch_blocks,
        dtype=q.dtype,
    )
    if needed > budget:
      raise common.vmem_oom_error(
          "backward",
          "key",
          chunk_rows,
          needed,
          block_q=block_q,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          budget=budget,
          limit=limit,
      )
  if total_rows == 0:
    return jnp.zeros_like(q), jnp.zeros_like(k), jnp.zeros_like(v)
  return _launch_fused_backward_kernel(
      seq_offsets.astype(jnp.int32),
      num_targets.astype(jnp.int32),
      jnp.asarray(attn_scale, dtype=jnp.float32).reshape((1,)),
      q,
      k,
      v,
      grad_out,
      alpha=alpha,
      block_k=block_k,
      block_q=block_q,
      chunk_rows=chunk_rows,
      max_seq_len=max_seq_len,
      prefetch_blocks=prefetch_blocks,
      vmem_limit_bytes=limit,
  )
