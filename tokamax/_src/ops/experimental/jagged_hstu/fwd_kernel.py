# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Native TPU Pallas forward kernel for packed jagged HSTU attention."""

# Dimensions.
#   B       batch (number of packed sequences)
#   T       total packed tokens across all sequences
#   H       attention heads
#   Dqk     query/key head dimension
#   Dv      value head dimension
#   tq, tk  query and key/value tile extents (`block_q`, `block_k`)
#   tc      query chunk extent staged in VMEM (`chunk_rows`)
#   M       max `(sequence, chunk)` worklist items (`B * max_chunks`)

from __future__ import annotations

from collections.abc import Callable, Mapping
import functools
import math
from typing import Any, cast

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.jagged_hstu import common

# VMEM left free on top of `fused_forward_vmem_bytes`.
_FUSED_FWD_VMEM_HEADROOM_BYTES = 2 * 1024 * 1024
# SMEM left free on top of `check_fused_forward_smem` for Mosaic pipeline state.
_FUSED_FWD_SMEM_HEADROOM_BYTES = 64 * 1024
# `[H, block_q, block_k]` f32 score temporaries.
_FUSED_FWD_SCORE_TILES = 3
_DIAG_STRIP_ROWS = 256
_TAIL_LOOP_STEP_ROWS = 256


def _fused_forward_vmem_scratch_specs(
    *,
    chunk_rows: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    dtype: jax.typing.DTypeLike,
) -> Mapping[str, Any]:
  """Returns the named VMEM scratch buffers of `_jagged_fwd_fused_kernel`."""
  return {
      "q_in_buf_ref": pltpu.VMEM((chunk_rows, num_heads, dqk), dtype),
      "out_buf_ref": pltpu.VMEM((chunk_rows, num_heads, dv_dim), dtype),
      "q_seq_ref": pltpu.VMEM((num_heads, chunk_rows, dqk), dtype),
      "out_acc_seq_ref": pltpu.VMEM(
          (num_heads, chunk_rows, dv_dim), jnp.float32
      ),
      "k_tile_ref": pltpu.VMEM((num_heads, block_k, dqk), dtype),
      "v_tile_ref": pltpu.VMEM((num_heads, block_k, dv_dim), dtype),
  }


def fused_forward_vmem_bytes(
    chunk_rows: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> int:
  """Estimates VMEM bytes used by `_jagged_fwd_fused_kernel`.

  Args:
    chunk_rows: Query chunk size in rows (multiple of `block_q`).
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    dtype: Element dtype of Q/K/V.

  Returns:
    Estimated VMEM usage in bytes.
  """
  scratch_specs = _fused_forward_vmem_scratch_specs(
      chunk_rows=chunk_rows,
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      dtype=dtype,
  )
  scratch = sum(
      common.vmem_bytes(spec.shape, spec.dtype)
      for spec in scratch_specs.values()
  )
  kv_pipe = 2 * (
      common.vmem_bytes((block_k, num_heads, dqk), dtype)
      + common.vmem_bytes((block_k, num_heads, dv_dim), dtype)
  )
  score_temps = _FUSED_FWD_SCORE_TILES * common.vmem_bytes(
      (num_heads, block_q, block_k), jnp.float32
  )
  # Second matmul (`weights @ v_tile`) + accumulator read/modify/write.
  out_update_f32 = 2 * common.vmem_bytes(
      (num_heads, block_q, dv_dim), jnp.float32
  ) + common.vmem_bytes((num_heads, block_q, block_k), dtype)
  # `swap_head_major` on K and `stage_head_major` on V keep f32 tiles live.
  kv_stage_f32 = (
      common.vmem_bytes((block_k, num_heads, dqk), jnp.float32)
      + common.vmem_bytes((block_k, num_heads, dv_dim), jnp.float32)
      + common.vmem_bytes((num_heads, block_k, dqk), jnp.float32)
      + common.vmem_bytes((num_heads, block_k, dv_dim), jnp.float32)
  )
  max_dim = max(dqk, dv_dim)
  q_stage_f32 = common.vmem_bytes(
      (block_q, num_heads, max_dim), jnp.float32
  ) + common.vmem_bytes((num_heads, block_q, max_dim), jnp.float32)
  return (
      scratch
      + kv_pipe
      + max(score_temps, out_update_f32, kv_stage_f32, q_stage_f32)
  )


def check_fused_forward_smem(num_sequences: int, max_chunks: int) -> None:
  """Raises `ValueError` if forward SMEM worklists exceed TPU capacity."""
  max_items = num_sequences * max_chunks
  # Inputs: seq_offsets [B+1], num_targets [B], attn_scale [1].
  # Scratch: active_item [M], kv_block [M+1], cur_work_idx [1].
  smem_bytes = 4 * (2 * num_sequences + 2 * max_items + 4)
  limit = pltpu.get_tpu_info().smem_capacity_bytes
  budget = limit - _FUSED_FWD_SMEM_HEADROOM_BYTES
  if smem_bytes > budget:
    raise ValueError(
        f"the fused forward worklists need {smem_bytes} bytes of SMEM, "
        f"exceeding the {budget} byte budget ({limit} byte limit, "
        f"num_sequences={num_sequences}, max_chunks={max_chunks}); "
        "pass a larger chunk_rows or smaller batch"
    )


def fused_forward_chunk_rows(
    max_seq_len: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    vmem_limit_bytes: int | None = None,
) -> int:
  """Returns balanced query `chunk_rows` fitting within TPU VMEM.

  Args:
    max_seq_len: Maximum sequence length.
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    dtype: Element dtype of Q/K/V.
    vmem_limit_bytes: Optional VMEM limit override in bytes. If `None`, uses
      `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).

  Returns:
    Balanced query chunk size in rows (positive multiple of `block_q`).

  Raises:
    ValueError: If `max_seq_len` or `num_heads` is non-positive, or even a
      single `block_q` chunk exceeds the VMEM budget.
  """
  if max_seq_len <= 0 or num_heads <= 0:
    raise ValueError("max_seq_len and num_heads must be positive")
  limit, budget = common.resolve_vmem_budget(
      vmem_limit_bytes, _FUSED_FWD_VMEM_HEADROOM_BYTES
  )
  num_query_blocks = pl.cdiv(max_seq_len, block_q)
  vmem_fn = functools.partial(
      fused_forward_vmem_bytes,
      block_q=block_q,
      block_k=block_k,
      num_heads=num_heads,
      dqk=dqk,
      dv_dim=dv_dim,
      dtype=dtype,
  )
  fixed = vmem_fn(0)
  per_block = vmem_fn(block_q) - fixed
  max_blocks = (budget - fixed) // per_block
  if max_blocks < 1:
    raise common.vmem_oom_error(
        "forward",
        "query",
        block_q,
        fixed + per_block,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        budget=budget,
        limit=limit,
    )
  max_chunks = pl.cdiv(num_query_blocks, max_blocks)
  return pl.cdiv(num_query_blocks, max_chunks) * block_q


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


def _decode_worklist_item(
    work_id: jax.Array,
    offsets_ref: Any,
    hi: int | jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Maps `work_id` in `[0, offsets_ref[hi])` to `(item, local_idx)`."""
  num_items = offsets_ref.shape[0] - 1
  lo = jnp.int32(0)
  hi = jnp.int32(hi)
  for _ in range((num_items - 1).bit_length()):
    mid = (lo + hi) >> 1
    cond = offsets_ref[mid] <= work_id
    lo = jnp.where(cond, mid, lo)
    hi = jnp.where(cond, hi, mid)
  return lo, work_id - offsets_ref[lo]


def _unpack_work_item(
    packed_item: jax.Array, chunk_bits: int
) -> tuple[jax.Array, jax.Array]:
  """Unpacks `(seq, chunk)` from a bit-packed SMEM worklist entry."""
  return packed_item >> chunk_bits, packed_item & ((1 << chunk_bits) - 1)


def _clamped_seq_bounds(
    seq_offsets_ref,
    seq: int | jax.Array,
    *,
    total_tokens: int,
    max_seq_len: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns clamped `(start, end, length)` within `[0, total_tokens]`."""
  start = jnp.clip(seq_offsets_ref[seq], 0, total_tokens)
  raw_end = jnp.clip(seq_offsets_ref[seq + 1], start, total_tokens)
  length = jnp.minimum(raw_end - start, max_seq_len)
  return start, start + length, length


def _build_forward_worklists(
    # Inputs.
    seq_offsets_ref,    # [B + 1] i32  SMEM
    # Outputs.
    active_item_ref,    # [M] i32      SMEM packed `(seq << chunk_bits) | chunk`
    kv_block_ref,       # [M + 1] i32  SMEM
    *,
    total_tokens: int,
    max_seq_len: int,
    block_k: int,
    chunk_rows: int,
    max_chunks: int,
    chunk_bits: int,
) -> tuple[jax.Array, jax.Array]:
  """Compacts active `(seq, chunk)` items and K/V prefix sums into SMEM."""
  max_items = active_item_ref.shape[0]
  kv_block_ref[0] = jnp.int32(0)

  def _fill_body(
      item: int | jax.Array, carry: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    work_idx, n_blocks = carry
    seq, chunk = item // max_chunks, item % max_chunks
    packed_item = (seq << chunk_bits) | chunk
    _, _, seq_len = _clamped_seq_bounds(
        seq_offsets_ref, seq, total_tokens=total_tokens, max_seq_len=max_seq_len
    )
    chunk_start = chunk * chunk_rows
    is_active = chunk_start < seq_len
    chunk_end = jnp.minimum(chunk_start + chunk_rows, seq_len)
    kv_steps = jnp.where(
        is_active, common.cdiv(chunk_end, block_k), jnp.int32(0)
    )
    n_blocks = n_blocks + kv_steps
    # Inactive items write without advancing `work_idx`, so later active items
    # overwrite the slot and trailing inactive writes stay past `num_active`.
    active_item_ref[work_idx] = packed_item
    kv_block_ref[work_idx + 1] = n_blocks
    return work_idx + is_active.astype(jnp.int32), n_blocks

  return jax.lax.fori_loop(
      0, max_items, _fill_body, (jnp.int32(0), jnp.int32(0))
  )


def _stage_forward_query_chunk(
    # Inputs.
    q_in_buf_ref,       # [tc, H, Dqk] bf16  VMEM packed chunk
    # Outputs.
    q_seq_ref,          # [H, tc, Dqk] bf16  VMEM head-major chunk
    out_acc_seq_ref,    # [H, tc, Dv] f32    VMEM accumulator
    num_active_q_blocks: int | jax.Array,
    *,
    block_q: int,
    zero_acc: bool = True,
) -> None:
  """Transposes staged Q rows to VMEM and optionally zeroes accumulators."""
  num_heads, _, dv_dim = out_acc_seq_ref.shape

  @pl.loop(0, num_active_q_blocks)
  def _stage_q(q_block: jax.Array) -> None:
    q_off = pl.multiple_of(q_block * block_q, block_q)
    q_slice = pl.ds(q_off, block_q)
    q_seq_ref[:, q_slice, :] = common.swap_head_major(
        q_in_buf_ref[q_slice, :, :]
    )
    if zero_acc:
      out_acc_seq_ref[:, q_slice, :] = jnp.zeros(
          (num_heads, block_q, dv_dim),
          dtype=jnp.float32,
      )


def _make_key_mask_coords(
    kv0: jax.Array, eff_max_id: jax.Array, num_kv_rows: int
) -> tuple[jax.Array, jax.Array]:
  """Returns `(k_pos, k_ids)` broadcast vectors for a masked K/V slice."""
  k_pos = (kv0 + jnp.arange(num_kv_rows, dtype=jnp.int32))[None, :]
  return k_pos, jnp.minimum(k_pos, eff_max_id)


def _step_forward_kv_q_slice(
    q_seq_ref,          # [H, tc, Dqk] bf16  VMEM
    k_tile_ref,         # [H, tk, Dqk] bf16  VMEM
    v_tile_ref,         # [H, tk, Dv] bf16   VMEM
    out_acc_seq_ref,    # [H, tc, Dv] f32    VMEM accumulator
    num_kv_rows: int,
    first_q_block: jax.Array,
    *,
    q_block_lo: jax.Array,
    kv0: jax.Array,
    eff_max_id: jax.Array,
    alpha: float,
    block_q: int,
    block_k: int,
    bf16_tanh_silu: bool = False,
    row_offset: int | jax.Array = 0,
    row_align: int | None = None,
    num_q_rows: int | None = None,
    mask_k: tuple[jax.Array, jax.Array] | None = None,
) -> None:
  """Accumulates one `(num_q_rows, num_kv_rows)` tile into `out_acc_seq_ref`.

  Args:
    q_seq_ref: Head-major VMEM query chunk `[H, tc, Dqk]`.
    k_tile_ref: Head-major VMEM key tile `[H, tk, Dqk]`.
    v_tile_ref: Head-major VMEM value tile `[H, tk, Dv]`.
    out_acc_seq_ref: Head-major f32 VMEM output accumulator `[H, tc, Dv]`.
    num_kv_rows: Active key/value rows contracted from `k_tile_ref` and
      `v_tile_ref`.
    first_q_block: Global query block index of the slice base.
    q_block_lo: First global query block index in the current chunk.
    kv0: Global starting row index of the staged K/V tile.
    eff_max_id: Causal boundary `length - num_targets` for the sequence.
    alpha: Score scale applied before SiLU.
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    bf16_tanh_silu: When True, evaluates SiLU in bf16 instead of f32 tanh.
    row_offset: Row offset within `first_q_block`.
    row_align: Alignment for `pl.multiple_of`. When `None`, uses
      `math.gcd(block_q, row_offset)` for non-zero integer `row_offset` or
      `block_q` otherwise.
    num_q_rows: Query rows to process; defaults to `block_q` when `None`.
    mask_k: Optional `(k_pos, k_ids)` broadcast vectors for causal/target
      masking; skips masking when `None`.
  """
  q_rows = block_q if num_q_rows is None else num_q_rows
  local_q_block = first_q_block - q_block_lo
  if row_align is not None:
    align = row_align
  elif isinstance(row_offset, int) and row_offset:
    align = math.gcd(block_q, row_offset)
  else:
    align = block_q
  q_slice = pl.ds(
      pl.multiple_of(local_q_block * block_q + row_offset, align), q_rows
  )
  q_tile = q_seq_ref[:, q_slice, :]
  k_tile = k_tile_ref[:, :num_kv_rows, :]
  scores = jax.lax.dot(
      q_tile,
      k_tile,
      dimension_numbers=(((2,), (2,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  if bf16_tanh_silu:
    half_scores = (scores * (0.5 * alpha)).astype(q_tile.dtype)
    weights = half_scores + half_scores * jnp.tanh(half_scores)
  else:
    # f32 tanh SiLU avoids bf16 cancellation in [-10, -2] while beating
    # logistic `jax.nn.silu` via TPU's hardware tanh + FMA.
    half_scores = scores * (0.5 * alpha)
    weights = (half_scores + half_scores * jnp.tanh(half_scores)).astype(
        q_tile.dtype
    )
  if mask_k is not None:
    k_pos, k_ids = mask_k
    q_pos = (
        first_q_block * block_q
        + row_offset
        + jnp.arange(q_rows, dtype=jnp.int32)
    )[:, None]
    q_ids = jnp.minimum(q_pos, eff_max_id)
    valid = ((q_ids - k_ids) > 0) | (q_pos == k_pos)
    weights = jnp.where(
        valid[None, :, :], weights, jnp.zeros((), weights.dtype)
    )
  v_tile = v_tile_ref[:, :num_kv_rows, :]
  output_update = jax.lax.dot(
      weights,
      v_tile,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  if block_q == block_k:
    # `_stage_forward_query_chunk` skips zeroing `out_acc_seq_ref` when
    # `block_q == block_k` (removing exposed prologue VMEM writes); overwriting
    # on `first_visit` clears stale VMEM under the MXU matmul shadow. When
    # `eff_max_id == 0`, only `q_pos == k_pos` is active, so equal-sized Q/K
    # blocks visit each query block at most once.
    first_visit = (kv0 == 0) | (eff_max_id == 0)
    acc = jnp.where(
        first_visit,
        jnp.zeros((), out_acc_seq_ref.dtype),
        out_acc_seq_ref[:, q_slice, :],
    )
    out_acc_seq_ref[:, q_slice, :] = acc + output_update
  else:
    out_acc_seq_ref[:, q_slice, :] = (
        out_acc_seq_ref[:, q_slice, :] + output_update
    )


def _run_diag_strips(
    step_slice: Callable[..., None],
    q_block: jax.Array,
    diag_strips: tuple[tuple[int, int, int], ...],
    num_strips: int,
    *,
    kv0: jax.Array,
    eff_max_id: jax.Array,
) -> None:
  """Executes the first `num_strips` diagonal query strips for `q_block`."""
  for first, strip_rows, keys in diag_strips[:num_strips]:
    step_slice(
        keys,
        q_block,
        row_offset=first,
        num_q_rows=strip_rows,
        mask_k=_make_key_mask_coords(kv0, eff_max_id, keys),
    )


def _step_diag_strips(
    step_slice: Callable[..., None],
    q_block: jax.Array,
    diag_strips: tuple[tuple[int, int, int], ...],
    *,
    kv0: jax.Array,
    length: jax.Array,
    eff_max_id: jax.Array,
    block_q: int,
) -> None:
  """Dispatches only the active prefix of diagonal strips for `q_block`."""
  tile_end = length - q_block * block_q
  for count in range(1, len(diag_strips) + 1):
    if count == 1:
      fits = tile_end <= diag_strips[1][0]
    elif count < len(diag_strips):
      fits = (tile_end > diag_strips[count - 1][0]) & (
          tile_end <= diag_strips[count][0]
      )
    else:
      fits = tile_end > diag_strips[count - 1][0]

    @pl.when(fits)
    def _run_strips(num_strips: int = count) -> None:
      _run_diag_strips(
          step_slice,
          q_block,
          diag_strips,
          num_strips,
          kv0=kv0,
          eff_max_id=eff_max_id,
      )


def _accumulate_masked_q_blocks(
    step_slice: Callable[..., None],
    q_lo: jax.Array,
    q_hi: jax.Array,
    *,
    kv0: jax.Array,
    eff_max_id: jax.Array,
    block_k: int,
) -> None:
  """Accumulates causal/target-masked query blocks `[q_lo, q_hi)`."""

  @pl.when(q_lo < q_hi)
  def _run() -> None:
    mask_k = _make_key_mask_coords(kv0, eff_max_id, block_k)

    @pl.loop(q_lo, q_hi)
    def _body(q_block: jax.Array) -> None:
      step_slice(block_k, q_block, mask_k=mask_k)


def _accumulate_unmasked_q_blocks(
    step_slice: Callable[..., None],
    q_lo: jax.Array,
    q_hi: jax.Array,
    *,
    length: jax.Array,
    block_q: int,
    block_k: int,
    max_tail_rows: int,
) -> None:
  """Accumulates strictly interior query blocks `[q_lo, q_hi)`."""
  if max_tail_rows <= 0:

    @pl.loop(q_lo, q_hi)
    def _all(q_block: jax.Array) -> None:
      step_slice(block_k, q_block)

    return

  last_q_block = q_hi - 1
  last_tile_end = length - last_q_block * block_q
  has_partial = (q_lo < q_hi) & (last_tile_end <= max_tail_rows)
  full_hi = jnp.where(has_partial, last_q_block, q_hi)

  @pl.loop(q_lo, full_hi)
  def _full(q_block: jax.Array) -> None:
    step_slice(block_k, q_block)

  align = math.gcd(block_q, _TAIL_LOOP_STEP_ROWS)

  @pl.when(has_partial)
  def _partial_tail() -> None:
    num_steps = common.cdiv(last_tile_end, _TAIL_LOOP_STEP_ROWS)

    @pl.loop(0, num_steps)
    def _tail_step(step_idx: jax.Array) -> None:
      step_slice(
          block_k,
          last_q_block,
          row_offset=step_idx * _TAIL_LOOP_STEP_ROWS,
          row_align=align,
          num_q_rows=_TAIL_LOOP_STEP_ROWS,
      )


def _accumulate_forward_query_blocks(
    # Inputs.
    q_seq_ref,          # [H, tc, Dqk] bf16  VMEM
    k_tile_ref,         # [H, tk, Dqk] bf16  VMEM
    v_tile_ref,         # [H, tk, Dv] bf16   VMEM
    # Outputs.
    out_acc_seq_ref,    # [H, tc, Dv] f32    VMEM accumulator
    *,
    kv0: jax.Array,
    q_block_lo: jax.Array,
    q_block_hi: jax.Array,
    length: jax.Array,
    eff_max_id: jax.Array,
    alpha: float,
    block_q: int,
    block_k: int,
    has_interior_q: bool,
    bf16_tanh_silu: bool = False,
) -> None:
  """Accumulates one staged K/V tile across active query blocks."""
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
      _step_forward_kv_q_slice,
      q_seq_ref,
      k_tile_ref,
      v_tile_ref,
      out_acc_seq_ref,
      q_block_lo=q_block_lo,
      kv0=kv0,
      eff_max_id=eff_max_id,
      alpha=alpha,
      block_q=block_q,
      block_k=block_k,
      bf16_tanh_silu=bf16_tanh_silu,
  )

  diag_q_block = kv0 // block_q
  raw_q_hi = jnp.where(
      kv0 < eff_max_id,
      q_block_hi,
      jnp.minimum(common.cdiv(kv0 + block_k, block_q), q_block_hi),
  )
  q_lo = jnp.maximum(diag_q_block, q_block_lo)
  q_hi = jnp.maximum(raw_q_hi, q_lo)
  if not has_interior_q:
    if diag_strips is not None:
      _step_diag_strips(
          step_slice,
          diag_q_block,
          diag_strips,
          kv0=kv0,
          length=length,
          eff_max_id=eff_max_id,
          block_q=block_q,
      )
    else:
      _accumulate_masked_q_blocks(
          step_slice,
          q_lo,
          q_hi,
          kv0=kv0,
          eff_max_id=eff_max_id,
          block_k=block_k,
      )
    return

  kv_end = kv0 + block_k
  unmasked_q_lo = jnp.where(
      kv_end <= eff_max_id,
      jnp.clip(common.cdiv(kv_end, block_q), q_lo, q_hi),
      q_hi,
  )
  masked_lo = q_lo
  unmasked_lo = unmasked_q_lo
  if diag_strips is not None:
    has_diag = (q_lo == diag_q_block) & (q_lo < unmasked_q_lo)
    # Fuse a full diagonal block with a full following unmasked query block
    # into one region to avoid Mosaic pipeline drains.
    next_q_block = diag_q_block + 1
    can_pair = (
        has_diag
        & (next_q_block == unmasked_q_lo)
        & (next_q_block < q_hi)
        & (length - next_q_block * block_q > max_tail_rows)
    )

    @pl.when(can_pair)
    def _run_diag_and_next() -> None:
      _run_diag_strips(
          step_slice,
          diag_q_block,
          diag_strips,
          len(diag_strips),
          kv0=kv0,
          eff_max_id=eff_max_id,
      )
      step_slice(block_k, next_q_block)

    @pl.when(has_diag & ~can_pair)
    def _run_diag_only() -> None:
      _step_diag_strips(
          step_slice,
          diag_q_block,
          diag_strips,
          kv0=kv0,
          length=length,
          eff_max_id=eff_max_id,
          block_q=block_q,
      )

    masked_lo = jnp.where(has_diag, q_lo + 1, q_lo)
    unmasked_lo = jnp.where(can_pair, unmasked_q_lo + 1, unmasked_q_lo)

  _accumulate_masked_q_blocks(
      step_slice,
      masked_lo,
      unmasked_q_lo,
      kv0=kv0,
      eff_max_id=eff_max_id,
      block_k=block_k,
  )
  _accumulate_unmasked_q_blocks(
      step_slice,
      unmasked_lo,
      q_hi,
      length=length,
      block_q=block_q,
      block_k=block_k,
      max_tail_rows=max_tail_rows,
  )


def _pack_forward_output_chunk(
    # Inputs.
    out_acc_seq_ref,    # [H, tc, Dv] f32   VMEM accumulator
    # Outputs.
    out_buf_ref,        # [tc, H, Dv] bf16  VMEM packed staging
    num_active_q_blocks: int | jax.Array,
    *,
    inv_n: jax.Array,
    block_q: int,
) -> None:
  """Scales and transposes head-major accumulators to packed output VMEM."""

  @pl.loop(0, num_active_q_blocks)
  def _pack_out(q_block: jax.Array) -> None:
    q_off = pl.multiple_of(q_block * block_q, block_q)
    q_slice = pl.ds(q_off, block_q)
    out_buf_ref[q_slice, :, :] = common.scale_to_packed(
        out_acc_seq_ref[:, q_slice, :], inv_n, out_buf_ref.dtype
    )


def _active_item_span(
    work_idx: int | jax.Array,
    active_item_ref,
    seq_offsets_ref,
    *,
    total_tokens: int,
    max_seq_len: int,
    chunk_rows: int,
    chunk_bits: int,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(row_start, row_len)` for a compacted `(seq, chunk)` item."""
  seq, chunk = _unpack_work_item(active_item_ref[work_idx], chunk_bits)
  start, end, _ = _clamped_seq_bounds(
      seq_offsets_ref, seq, total_tokens=total_tokens, max_seq_len=max_seq_len
  )
  s_start = start + chunk * chunk_rows
  return s_start, jnp.minimum(end - s_start, chunk_rows)


def _make_packed_dma(
    src_ref,
    dst_ref,
    sem,
    src_start: int | jax.Array,
    dst_start: int | jax.Array,
    size: jax.Array,
) -> Any:
  """Builds an async DMA copy of `size` packed rows between HBM and VMEM."""
  return pltpu.make_async_copy(
      src_ref.at[pl.ds(src_start, size), :, :],
      dst_ref.at[pl.ds(dst_start, size), :, :],
      sem,
  )


def _forward_kv_window(
    step: jax.Array,
    *,
    active_item_ref,
    kv_block_ref,
    seq_offsets_ref,
    num_active: jax.Array,
    total_tokens: int,
    max_seq_len: int,
    block_k: int,
    chunk_rows: int,
    chunk_bits: int,
) -> tuple[Any, int, int]:
  """Returns the HBM BoundedSlice window for a pipelined K/V step."""
  work_idx, kv_block = _decode_worklist_item(step, kv_block_ref, num_active)
  seq, chunk = _unpack_work_item(active_item_ref[work_idx], chunk_bits)
  s_start, _, length = _clamped_seq_bounds(
      seq_offsets_ref,
      seq,
      total_tokens=total_tokens,
      max_seq_len=max_seq_len,
  )
  chunk_end = jnp.minimum((chunk + 1) * chunk_rows, length)
  kv_start = kv_block * block_k
  valid_rows = jnp.minimum(chunk_end - kv_start, block_k)
  return pl.ds(s_start + kv_start, valid_rows), 0, 0


def _begin_forward_item(
    q_hbm_ref,
    q_in_buf_ref,
    q_seq_ref,
    out_acc_seq_ref,
    q_dma_sem,
    active_item_ref,
    seq_offsets_ref,
    *,
    work_idx: jax.Array,
    num_active: jax.Array,
    item_row_start: jax.Array,
    chunk_len: jax.Array,
    num_active_q_blocks: jax.Array,
    total_tokens: int,
    max_seq_len: int,
    block_q: int,
    block_k: int,
    chunk_rows: int,
    chunk_bits: int,
) -> None:
  """Completes Q DMA, stages the query chunk, and prefetches the next item."""
  _make_packed_dma(
      q_hbm_ref, q_in_buf_ref, q_dma_sem, item_row_start, 0, chunk_len
  ).wait()
  _stage_forward_query_chunk(
      q_in_buf_ref,
      q_seq_ref,
      out_acc_seq_ref,
      num_active_q_blocks,
      block_q=block_q,
      zero_acc=(block_q != block_k),
  )

  @pl.when(work_idx + 1 < num_active)
  def _prefetch_next_q() -> None:
    next_start, next_len = _active_item_span(
        work_idx + 1,
        active_item_ref,
        seq_offsets_ref,
        total_tokens=total_tokens,
        max_seq_len=max_seq_len,
        chunk_rows=chunk_rows,
        chunk_bits=chunk_bits,
    )
    _make_packed_dma(
        q_hbm_ref, q_in_buf_ref, q_dma_sem, next_start, 0, next_len
    ).start()


def _finish_forward_item(
    out_acc_seq_ref,
    out_buf_ref,
    out_hbm_ref,
    out_dma_sem,
    active_item_ref,
    seq_offsets_ref,
    cur_work_idx_ref,
    *,
    work_idx: jax.Array,
    item_row_start: jax.Array,
    chunk_len: jax.Array,
    num_active_q_blocks: jax.Array,
    inv_n: jax.Array,
    total_tokens: int,
    max_seq_len: int,
    block_q: int,
    chunk_rows: int,
    chunk_bits: int,
) -> None:
  """Drains the previous output DMA, packs this chunk, and starts its write."""

  @pl.when(work_idx > 0)
  def _wait_prev() -> None:
    prev_start, prev_len = _active_item_span(
        work_idx - 1,
        active_item_ref,
        seq_offsets_ref,
        total_tokens=total_tokens,
        max_seq_len=max_seq_len,
        chunk_rows=chunk_rows,
        chunk_bits=chunk_bits,
    )
    _make_packed_dma(
        out_buf_ref, out_hbm_ref, out_dma_sem, 0, prev_start, prev_len
    ).wait()

  _pack_forward_output_chunk(
      out_acc_seq_ref,
      out_buf_ref,
      num_active_q_blocks,
      inv_n=inv_n,
      block_q=block_q,
  )
  _make_packed_dma(
      out_buf_ref, out_hbm_ref, out_dma_sem, 0, item_row_start, chunk_len
  ).start()
  cur_work_idx_ref[0] = work_idx + 1


def _run_forward_pipeline(
    # Inputs.
    seq_offsets_ref,    # [B + 1] i32        SMEM
    num_targets_ref,    # [B] i32            SMEM
    q_hbm_ref,          # [T, H, Dqk] bf16   full array, HBM
    k_hbm_ref,          # [T, H, Dqk] bf16   full array, HBM
    v_hbm_ref,          # [T, H, Dv] bf16    full array, HBM
    # Outputs.
    out_hbm_ref,        # [T, H, Dv] bf16    full array, HBM
    *,
    # Scratch.
    q_in_buf_ref,       # [tc, H, Dqk] bf16  VMEM DMA staging
    out_buf_ref,        # [tc, H, Dv] bf16   VMEM DMA staging
    q_seq_ref,          # [H, tc, Dqk] bf16  VMEM head-major chunk
    out_acc_seq_ref,    # [H, tc, Dv] f32    VMEM accumulator
    k_tile_ref,         # [H, tk, Dqk] bf16  VMEM head-major tile
    v_tile_ref,         # [H, tk, Dv] bf16   VMEM head-major tile
    q_dma_sem,          # DMA semaphore for Q prefetch
    out_dma_sem,        # DMA semaphore for overlapped output write
    active_item_ref,    # [M] i32            SMEM bit-packed worklist
    kv_block_ref,       # [M + 1] i32        SMEM K/V prefix sums
    cur_work_idx_ref,   # [1] i32            SMEM active-item cursor
    num_active: jax.Array,
    total_kv_blocks: jax.Array,
    inv_n: jax.Array,
    alpha: float,
    block_k: int,
    block_q: int,
    chunk_rows: int,
    max_seq_len: int,
    chunk_bits: int,
    bf16_tanh_silu: bool,
) -> None:
  """Streams K/V tiles across all active `(sequence, query chunk)` items."""
  total_tokens = out_hbm_ref.shape[0]
  chunk_q_blocks = chunk_rows // block_q
  has_interior_q = pl.cdiv(max_seq_len, block_q) > pl.cdiv(block_k, block_q)
  cur_work_idx_ref[0] = jnp.int32(0)
  first_start, first_len = _active_item_span(
      jnp.int32(0),
      active_item_ref,
      seq_offsets_ref,
      total_tokens=total_tokens,
      max_seq_len=max_seq_len,
      chunk_rows=chunk_rows,
      chunk_bits=chunk_bits,
  )
  _make_packed_dma(
      q_hbm_ref, q_in_buf_ref, q_dma_sem, first_start, 0, first_len
  ).start()

  kv_window = functools.partial(
      _forward_kv_window,
      active_item_ref=active_item_ref,
      kv_block_ref=kv_block_ref,
      seq_offsets_ref=seq_offsets_ref,
      num_active=num_active,
      total_tokens=total_tokens,
      max_seq_len=max_seq_len,
      block_k=block_k,
      chunk_rows=chunk_rows,
      chunk_bits=chunk_bits,
  )

  def _kv_step(
      pipe_step: pltpu.PipelineStep,
      k_stage_ref,    # [<=tk, H, Dqk] bf16  VMEM BoundedSlice
      v_stage_ref,    # [<=tk, H, Dv] bf16   VMEM BoundedSlice
  ) -> None:
    (step,) = pipe_step.index
    work_idx = cur_work_idx_ref[0]
    kv_block = step - kv_block_ref[work_idx]
    seq, chunk = _unpack_work_item(active_item_ref[work_idx], chunk_bits)

    start, end, length = _clamped_seq_bounds(
        seq_offsets_ref,
        seq,
        total_tokens=total_tokens,
        max_seq_len=max_seq_len,
    )
    eff_max_id = length - jnp.clip(num_targets_ref[seq], 0, length)
    item_row_start = start + chunk * chunk_rows
    chunk_len = jnp.minimum(end - item_row_start, chunk_rows)
    q_block_lo = chunk * chunk_q_blocks
    num_active_q_blocks = common.cdiv(chunk_len, block_q)
    q_block_hi = q_block_lo + num_active_q_blocks

    @pl.when(kv_block == 0)
    def _begin_item() -> None:
      _begin_forward_item(
          q_hbm_ref,
          q_in_buf_ref,
          q_seq_ref,
          out_acc_seq_ref,
          q_dma_sem,
          active_item_ref,
          seq_offsets_ref,
          work_idx=work_idx,
          num_active=num_active,
          item_row_start=item_row_start,
          chunk_len=chunk_len,
          num_active_q_blocks=num_active_q_blocks,
          total_tokens=total_tokens,
          max_seq_len=max_seq_len,
          block_q=block_q,
          block_k=block_k,
          chunk_rows=chunk_rows,
          chunk_bits=chunk_bits,
      )

    chunk_end = chunk * chunk_rows + chunk_len
    kv0 = kv_block * block_k
    valid_key = (kv0 + jnp.arange(block_k, dtype=jnp.int32))[
        None, :, None
    ] < chunk_end
    # `Q @ K^T` contracts along Dqk and masks keys >= chunk_end, so only V
    # needs tail zeroing (`0 * NaN` in `weights @ V`).
    k_tile_ref[...] = common.swap_head_major(
        k_stage_ref[...], k_tile_ref.dtype
    )
    v_tile_ref[...] = common.stage_head_major(
        v_stage_ref, valid_key, v_tile_ref.dtype
    )
    _accumulate_forward_query_blocks(
        q_seq_ref,
        k_tile_ref,
        v_tile_ref,
        out_acc_seq_ref,
        kv0=kv0,
        q_block_lo=q_block_lo,
        q_block_hi=q_block_hi,
        length=length,
        eff_max_id=eff_max_id,
        alpha=alpha,
        block_q=block_q,
        block_k=block_k,
        has_interior_q=has_interior_q,
        bf16_tanh_silu=bf16_tanh_silu,
    )

    @pl.when(step + 1 == kv_block_ref[work_idx + 1])
    def _finish_item() -> None:
      _finish_forward_item(
          out_acc_seq_ref,
          out_buf_ref,
          out_hbm_ref,
          out_dma_sem,
          active_item_ref,
          seq_offsets_ref,
          cur_work_idx_ref,
          work_idx=work_idx,
          item_row_start=item_row_start,
          chunk_len=chunk_len,
          num_active_q_blocks=num_active_q_blocks,
          inv_n=inv_n,
          total_tokens=total_tokens,
          max_seq_len=max_seq_len,
          block_q=block_q,
          chunk_rows=chunk_rows,
          chunk_bits=chunk_bits,
      )

  kv_input_specs = tuple(
      common.packed_block_spec(ref, block_k, kv_window)
      for ref in (k_hbm_ref, v_hbm_ref)
  )
  pltpu.emit_pipeline(
      _kv_step,
      grid=(total_kv_blocks,),
      in_specs=kv_input_specs,
      dimension_semantics=(pltpu.ARBITRARY,),
      _explicit_indices=True,
  )(k_hbm_ref, v_hbm_ref)

  last_start, last_len = _active_item_span(
      num_active - 1,
      active_item_ref,
      seq_offsets_ref,
      total_tokens=total_tokens,
      max_seq_len=max_seq_len,
      chunk_rows=chunk_rows,
      chunk_bits=chunk_bits,
  )
  _make_packed_dma(
      out_buf_ref, out_hbm_ref, out_dma_sem, 0, last_start, last_len
  ).wait()


def _jagged_fwd_fused_kernel(
    # Inputs.
    seq_offsets_ref,    # [B + 1] i32        SMEM
    num_targets_ref,    # [B] i32            SMEM
    attn_scale_ref,     # [1] f32            SMEM
    q_hbm_ref,          # [T, H, Dqk] bf16   full array, HBM
    k_hbm_ref,          # [T, H, Dqk] bf16   full array, HBM
    v_hbm_ref,          # [T, H, Dv] bf16    full array, HBM
    # Outputs.
    out_hbm_ref,        # [T, H, Dv] bf16    full array, HBM
    *,
    # Scratch.
    q_in_buf_ref,       # [tc, H, Dqk] bf16  VMEM DMA staging
    out_buf_ref,        # [tc, H, Dv] bf16   VMEM DMA staging
    q_seq_ref,          # [H, tc, Dqk] bf16  VMEM head-major chunk
    out_acc_seq_ref,    # [H, tc, Dv] f32    VMEM accumulator
    k_tile_ref,         # [H, tk, Dqk] bf16  VMEM head-major tile
    v_tile_ref,         # [H, tk, Dv] bf16   VMEM head-major tile
    dma_sems,           # [2]                DMA semaphores (Q, out)
    active_item_ref,    # [M] i32            SMEM bit-packed worklist
    kv_block_ref,       # [M + 1] i32        SMEM K/V prefix sums
    cur_work_idx_ref,   # [1] i32            SMEM active-item cursor
    alpha: float,
    block_k: int,
    block_q: int,
    chunk_rows: int,
    max_seq_len: int,
    bf16_tanh_silu: bool,
) -> None:
  """Persistent forward over `(sequence, query chunk)` items."""
  total_tokens = out_hbm_ref.shape[0]
  max_chunks = pl.cdiv(max_seq_len, chunk_rows)
  chunk_bits = (max_chunks - 1).bit_length()
  inv_n = attn_scale_ref[0]

  # DMA protocol:
  # - `q_dma_sem` carries at most one Q load into `q_in_buf_ref`: started before
  #   the pipeline for item 0 and at `kv_block == 0` of item `w` for `w + 1`,
  #   awaited at `kv_block == 0` of its own item before staging Q.
  # - `out_dma_sem` carries at most one output write from `out_buf_ref`: started
  #   on an item's final K/V step and awaited before packing the next item (or
  #   after `emit_pipeline` for the last item).
  q_dma_sem = dma_sems.at[0]
  out_dma_sem = dma_sems.at[1]

  # `zero_tail` completes its DMAs synchronously before `_run_active` reuses
  # `out_dma_sem` for overlapped output writes.
  common.zero_tail(
      ((out_buf_ref, out_hbm_ref, out_dma_sem),),
      seq_offsets_ref,
      tile_rows=min(chunk_rows, block_k),
  )

  num_active, total_kv_blocks = _build_forward_worklists(
      seq_offsets_ref,
      active_item_ref,
      kv_block_ref,
      total_tokens=total_tokens,
      max_seq_len=max_seq_len,
      block_k=block_k,
      chunk_rows=chunk_rows,
      max_chunks=max_chunks,
      chunk_bits=chunk_bits,
  )

  @pl.when(num_active > 0)
  def _run_active() -> None:
    _run_forward_pipeline(
        seq_offsets_ref,
        num_targets_ref,
        q_hbm_ref,
        k_hbm_ref,
        v_hbm_ref,
        out_hbm_ref,
        q_in_buf_ref=q_in_buf_ref,
        out_buf_ref=out_buf_ref,
        q_seq_ref=q_seq_ref,
        out_acc_seq_ref=out_acc_seq_ref,
        k_tile_ref=k_tile_ref,
        v_tile_ref=v_tile_ref,
        q_dma_sem=q_dma_sem,
        out_dma_sem=out_dma_sem,
        active_item_ref=active_item_ref,
        kv_block_ref=kv_block_ref,
        cur_work_idx_ref=cur_work_idx_ref,
        num_active=num_active,
        total_kv_blocks=total_kv_blocks,
        inv_n=inv_n,
        alpha=alpha,
        block_k=block_k,
        block_q=block_q,
        chunk_rows=chunk_rows,
        max_seq_len=max_seq_len,
        chunk_bits=chunk_bits,
        bf16_tanh_silu=bf16_tanh_silu,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "alpha",
        "bf16_tanh_silu",
        "block_k",
        "block_q",
        "chunk_rows",
        "max_seq_len",
        "vmem_limit_bytes",
    ),
)
def _launch_fused_forward_kernel(
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    alpha: float,
    bf16_tanh_silu: bool,
    block_k: int,
    block_q: int,
    chunk_rows: int,
    max_seq_len: int,
    vmem_limit_bytes: int,
) -> jax.Array:
  """Runs `_jagged_fwd_fused_kernel` under `jax.jit` for SMEM and Refs."""
  total_rows, num_heads, dqk = q.shape
  _, _, dv_dim = v.shape
  max_items = (seq_offsets.shape[0] - 1) * pl.cdiv(max_seq_len, chunk_rows)
  scratch_types: dict[str, Any] = {
      **_fused_forward_vmem_scratch_specs(
          chunk_rows=chunk_rows,
          block_k=block_k,
          num_heads=num_heads,
          dqk=dqk,
          dv_dim=dv_dim,
          dtype=q.dtype,
      ),
      "dma_sems": pltpu.SemaphoreType.DMA((2,)),
      "active_item_ref": pltpu.SMEM((max_items,), jnp.int32),
      "kv_block_ref": pltpu.SMEM((max_items + 1,), jnp.int32),
      "cur_work_idx_ref": pltpu.SMEM((1,), jnp.int32),
  }
  out_type = jax.ShapeDtypeStruct((total_rows, num_heads, dv_dim), q.dtype)
  kernel = pl.kernel(
      functools.partial(
          _jagged_fwd_fused_kernel,
          alpha=alpha,
          bf16_tanh_silu=bf16_tanh_silu,
          block_k=block_k,
          block_q=block_q,
          chunk_rows=chunk_rows,
          max_seq_len=max_seq_len,
      ),
      out_type=out_type,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types=scratch_types,
      compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit_bytes),
      name="pallas_jagged_hstu_attention_fwd_fused",
  )
  return cast(
      jax.Array,
      kernel(
          pltpu.with_memory_space_constraint(seq_offsets, pltpu.SMEM),
          pltpu.with_memory_space_constraint(num_targets, pltpu.SMEM),
          pltpu.with_memory_space_constraint(attn_scale, pltpu.SMEM),
          q,
          k,
          v,
      ),
  )


def native_jagged_hstu_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    max_seq_len: int,
    scale: float,
    inv_n: float | jax.Array,
    block_k: int,
    block_q: int,
    chunk_rows: int | None = None,
    bf16_tanh_silu: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """Runs the persistent query-chunked fused forward kernel.

  Always launches on 1 TensorCore (`num_cores=1`), including on multi-core TPUs.

  Args:
    q: Packed bf16 queries `[T, H, Dqk]`.
    k: Packed bf16 keys `[T, H, Dqk]`.
    v: Packed bf16 values `[T, H, Dv]`.
    seq_offsets: Monotonic sequence offsets `[B + 1]` in `[0, T]`.
    num_targets: Per-sequence target counts `[B]` in `[0, length]`.
    max_seq_len: Upper bound on sequence lengths.
    scale: Score scale applied before SiLU.
    inv_n: Scalar attention normalization applied after SiLU.
    block_k: Key/value block size (multiple of 128).
    block_q: Query block size (multiple of 128).
    chunk_rows: Optional query chunk size in rows (positive multiple of
      `block_q`). Auto-sized to fit within TPU VMEM when `None`.
    bf16_tanh_silu: When True, evaluates SiLU in bf16 via `h + h * tanh(h)`
      instead of f32 tanh SiLU.
    vmem_limit_bytes: Optional Mosaic VMEM limit override in bytes. If `None`,
      uses `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).

  Returns:
    Packed attention output `[T, H, Dv]` with the same dtype as `q`.

  Raises:
    ValueError: If `max_seq_len`, `num_heads`, or `chunk_rows` is invalid, or
      `chunk_rows` exceeds TPU VMEM or SMEM budget.
  """
  total_rows, num_heads, dqk = q.shape
  _, _, dv_dim = v.shape
  if max_seq_len <= 0 or num_heads <= 0:
    raise ValueError("max_seq_len and num_heads must be positive")
  limit, budget = common.resolve_vmem_budget(
      vmem_limit_bytes, _FUSED_FWD_VMEM_HEADROOM_BYTES
  )
  if chunk_rows is None:
    chunk_rows = fused_forward_chunk_rows(
        max_seq_len,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        dtype=q.dtype,
        vmem_limit_bytes=limit,
    )
  else:
    if chunk_rows <= 0 or chunk_rows % block_q:
      raise ValueError("chunk_rows must be a positive multiple of block_q")
    needed = fused_forward_vmem_bytes(
        chunk_rows,
        block_q=block_q,
        block_k=block_k,
        num_heads=num_heads,
        dqk=dqk,
        dv_dim=dv_dim,
        dtype=q.dtype,
    )
    if needed > budget:
      raise common.vmem_oom_error(
          "forward",
          "query",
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
  max_chunks = pl.cdiv(max_seq_len, chunk_rows)
  check_fused_forward_smem(seq_offsets.shape[0] - 1, max_chunks)
  if total_rows == 0:
    return jnp.zeros((0, num_heads, dv_dim), dtype=q.dtype)
  return _launch_fused_forward_kernel(
      seq_offsets.astype(jnp.int32),
      num_targets.astype(jnp.int32),
      jnp.asarray(inv_n, dtype=jnp.float32).reshape((1,)),
      q,
      k,
      v,
      alpha=scale,
      bf16_tanh_silu=bf16_tanh_silu,
      block_k=block_k,
      block_q=block_q,
      chunk_rows=chunk_rows,
      max_seq_len=max_seq_len,
      vmem_limit_bytes=limit,
  )
