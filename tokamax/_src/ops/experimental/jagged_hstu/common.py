# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Shared Mosaic TPU helpers for jagged HSTU forward and backward kernels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_TPU_LANE_ALIGN = 128
_TPU_SUBLANE_ALIGN = 8
_TPU_WORD_BYTES = 4
# Leave 10% VMEM headroom by default for XLA memory-space assignment in full
# training graphs (matching Tokamax ops such as `gmm_v2`).
_DEFAULT_VMEM_LIMIT_FRACTION = 0.9


def in_32bit_index_mode(fn: Any) -> Any:
  """Traces Pallas kernels with 32-bit integer defaults."""

  @functools.wraps(fn)
  def wrapper(*args: Any, **kwargs: Any) -> Any:
    with jax.enable_x64(False):
      return fn(*args, **kwargs)

  return wrapper


def cdiv(value: int | jax.Array, divisor: int) -> Any:
  """Returns ceiling division of `value` by `divisor`, matching `value` dtype.

  Args:
    value: Integer or JAX scalar/array numerator.
    divisor: Positive integer divisor.

  Returns:
    Ceiling quotient with the same dtype as `value`.
  """
  if isinstance(value, int):
    return pl.cdiv(value, divisor)
  return pl.cdiv(value, jnp.asarray(divisor, value.dtype))


def vmem_bytes(shape: Sequence[int], dtype: jax.typing.DTypeLike) -> int:
  """Returns Mosaic compact-sublane VMEM bytes for a buffer shape and dtype.

  Args:
    shape: Buffer shape with at least two dimensions `(..., sublanes, lanes)`.
    dtype: Element dtype of the buffer.

  Returns:
    Aligned VMEM footprint in bytes.
  """
  itemsize = jnp.dtype(dtype).itemsize
  try:
    tpu_info = pltpu.get_tpu_info()
    max_sublanes = tpu_info.num_sublanes
    lane_align = tpu_info.num_lanes
  except (ValueError, RuntimeError):
    max_sublanes = _TPU_SUBLANE_ALIGN
    lane_align = _TPU_LANE_ALIGN
  sublane_tile = max(_TPU_WORD_BYTES // itemsize, 1)
  while sublane_tile < min(shape[-2], max_sublanes):
    sublane_tile *= 2
  padded_sublanes = pl.cdiv(shape[-2], sublane_tile) * sublane_tile
  padded_lanes = pl.cdiv(shape[-1], lane_align) * lane_align
  return math.prod(shape[:-2]) * padded_sublanes * padded_lanes * itemsize


def default_vmem_limit_bytes() -> int:
  """Returns the default Mosaic VMEM limit (90% of TPU VMEM capacity)."""
  return int(
      pltpu.get_tpu_info().vmem_capacity_bytes * _DEFAULT_VMEM_LIMIT_FRACTION
  )


def resolve_vmem_budget(
    vmem_limit_bytes: int | None, headroom_bytes: int
) -> tuple[int, int]:
  """Returns `(vmem_limit_bytes, usable_budget_bytes)` for TPU VMEM.

  Args:
    vmem_limit_bytes: Total VMEM limit in bytes. If `None`, uses
      `default_vmem_limit_bytes()` (90% of hardware VMEM capacity).
    headroom_bytes: Bytes reserved as VMEM headroom.

  Returns:
    Tuple `(limit, usable_budget)` in bytes.
  """
  limit = (
      default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  return limit, max(limit - headroom_bytes, 0)


def vmem_oom_error(
    kernel_name: str,
    chunk_kind: str,
    need_rows: int,
    need_bytes: int,
    *,
    block_q: int,
    block_k: int,
    num_heads: int,
    dqk: int,
    dv_dim: int,
    budget: int,
    limit: int,
) -> ValueError:
  """Builds a consistent VMEM capacity ValueError for fused kernels.

  Args:
    kernel_name: Kernel label for the error message (e.g., `"forward"`).
    chunk_kind: Chunk dimension label (e.g., `"query"` or `"key"`).
    need_rows: Chunk size in rows that failed to fit.
    need_bytes: Estimated VMEM bytes required for `need_rows`.
    block_q: Query block size in rows.
    block_k: Key/value block size in rows.
    num_heads: Number of attention heads.
    dqk: Query/key head dimension.
    dv_dim: Value head dimension.
    budget: Usable VMEM budget in bytes after headroom.
    limit: Total TPU VMEM capacity in bytes.

  Returns:
    `ValueError` describing the VMEM shortfall.
  """
  mib = 1024 * 1024
  limit_str = f"{limit / mib:.1f}" if limit % mib else f"{limit // mib}"
  return ValueError(
      f"the fused {kernel_name} does not fit in VMEM: one {chunk_kind} chunk "
      f"of {need_rows} rows needs about {need_bytes / mib:.1f} MiB at "
      f"block_q={block_q}, block_k={block_k}, H={num_heads}, Dqk={dqk}, "
      f"Dv={dv_dim}, and {budget / mib:.1f} of the {limit_str} MiB "
      "limit are available; pass smaller block_q/block_k or chunk_rows"
  )


def packed_block_spec(
    ref: Any,
    block_rows: int,
    index_map: Callable[..., tuple[Any, int, int]],
) -> pl.BlockSpec:
  """Returns a double-buffered VMEM BlockSpec for a packed `[rows, H, D]` slice.

  Args:
    ref: Packed HBM ref with shape `[T, H, D]`.
    block_rows: Maximum runtime slice length along axis 0.
    index_map: Pallas `index_map` returning `(pl.ds(start, size), 0, 0)`.

  Returns:
    Double-buffered VMEM `pl.BlockSpec` for streaming slices of `ref`.
  """
  _, num_heads, head_dim = ref.shape
  return pl.BlockSpec(
      (pl.BoundedSlice(block_rows), num_heads, head_dim),
      index_map,
      memory_space=pltpu.VMEM,
      pipeline_mode=pl.Buffered(buffer_count=2),
  )


def zero_tail(
    targets: Sequence[tuple[Any, Any, Any]],
    seq_offsets_ref: Any,
    *,
    tile_rows: int,
) -> None:
  """Zeroes packed HBM rows `[seq_offsets[-1], T)`.

  Args:
    targets: Non-empty sequence of `(zero_buf_ref, hbm_ref, dma_sem)` triples.
    seq_offsets_ref: SMEM ref of sequence offsets `[B + 1]`.
    tile_rows: Number of zero rows staged per DMA iteration.
  """
  num_sequences = seq_offsets_ref.shape[0] - 1
  total_tokens = targets[0][1].shape[0]
  tail_start = jnp.clip(seq_offsets_ref[num_sequences], 0, total_tokens)

  @pl.when(tail_start < total_tokens)
  def _clear_tail() -> None:
    seen_bufs: set[int] = set()
    for zero_buf_ref, _, _ in targets:
      if id(zero_buf_ref) not in seen_bufs:
        seen_bufs.add(id(zero_buf_ref))
        _, num_heads, head_dim = zero_buf_ref.shape
        zero_buf_ref[:tile_rows, :, :] = jnp.zeros(
            (tile_rows, num_heads, head_dim),
            dtype=zero_buf_ref.dtype,
        )

    @pl.loop(tail_start, total_tokens, step=tile_rows)
    def _zero_chunk(chunk_start: Any) -> None:
      size = jnp.minimum(jnp.int32(tile_rows), total_tokens - chunk_start)
      copies = [
          pltpu.make_async_copy(
              zero_buf_ref.at[pl.ds(0, size), :, :],
              hbm_ref.at[pl.ds(chunk_start, size), :, :],
              dma_sem,
          )
          for zero_buf_ref, hbm_ref, dma_sem in targets
      ]
      for copy in copies:
        copy.start()
      for copy in copies:
        copy.wait()


def causal_target_mask(
    query_positions: jax.Array,
    key_positions: jax.Array,
    length: jax.Array,
    max_id: jax.Array,
) -> jax.Array:
  """Returns the `[block_q, block_k]` causal+target attention mask."""
  query_ids = jnp.minimum(query_positions, max_id)
  key_ids = jnp.minimum(key_positions, max_id)
  causal = (query_ids[:, None] - key_ids[None, :]) > 0
  diagonal = query_positions[:, None] == key_positions[None, :]
  return (
      (causal | diagonal)
      & (query_positions[:, None] < length)
      & (key_positions[None, :] < length)
  )


def swap_head_major(
    rows: jax.Array, dtype: jax.typing.DTypeLike | None = None
) -> jax.Array:
  """Transposes `[rows, H, D]` to `[H, rows, D]` via f32."""
  target_dtype = rows.dtype if dtype is None else dtype
  # Swapping in f32 (exact for bf16) avoids packed bf16 relayouts on TPU.
  return jnp.swapaxes(rows.astype(jnp.float32), 0, 1).astype(target_dtype)


def stage_head_major(
    stage_ref: Any,
    row_valid: jax.Array,
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
  """Transposes a staged ref to zero-masked head-major `[H, rows, D]`."""
  return jnp.where(row_valid, swap_head_major(stage_ref[...], dtype), 0)


def scale_to_packed(
    acc: jax.Array,
    scale: float | jax.Array,
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
  """Scales `[H, rows, D]` f32 accumulators to packed `[rows, H, D]`."""
  return jnp.swapaxes((acc * scale).astype(dtype), 0, 1)


def is_bf16_qkv(q: Any, k: Any, v: Any) -> bool:
  """Returns whether `q`, `k`, and `v` all have `bfloat16` dtype."""
  return (
      q.dtype == jnp.bfloat16
      and k.dtype == jnp.bfloat16
      and v.dtype == jnp.bfloat16
  )


def clamped_packed_window(
    start: jax.Array,
    offset: jax.Array,
    length: jax.Array,
    total_rows: int,
    block_rows: int,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(row_start, size)` clamped to valid rows of a packed buffer.

  Args:
    start: Packed sequence start offset.
    offset: Row offset within the sequence.
    length: Active sequence length.
    total_rows: Total packed rows in the HBM tensor.
    block_rows: Maximum slice height.

  Returns:
    Clamped `(row_start, size)` pair for `pl.ds`.
  """
  raw_start = start + offset
  row_start = jnp.clip(raw_start, 0, max(total_rows - 1, 0))
  in_bounds = (raw_start >= 0) & (raw_start < total_rows)
  size = jnp.where(
      in_bounds,
      jnp.clip(
          jnp.minimum(length - offset, total_rows - raw_start), 0, block_rows
      ),
      jnp.zeros_like(row_start),
  )
  return row_start, size
