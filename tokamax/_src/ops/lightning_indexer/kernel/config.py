# Copyright 2026 Google LLC. All Rights Reserved.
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
"""StreamIndex Top-K Configuration."""

from collections.abc import Sequence
import enum
import itertools
import threading
from typing import Any

import jax
import jax.numpy as jnp


class MlaCase(enum.Enum):
  """Represents the different cases for MLA.

  - DECODE: Sequences are in decode-only mode (q_len = 1).
  - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
  - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
  """

  DECODE = 0
  PREFILL = 1
  MIXED = 2

  @property
  def symbol(self):
    return {
        MlaCase.DECODE: "d",
        MlaCase.PREFILL: "p",
        MlaCase.MIXED: "m",
    }[self]


class KVLayout(enum.StrEnum):
  """Memory layout of the packed FP8 index KV cache.

  - HEAD_ALONG_SUBLANE: `[pages, page_size // packing, packing, width]`.
    Tokens live on the sublane dimension and the `head_dim` features live on
    the lane dimension. Because per-token quantization appends a UE8M0 scale
    byte after the `head_dim` FP8 bytes, `width` must be padded up to a
    multiple of the 128-lane register width. For `head_dim=128` that means 129
    useful bytes are stored in 256, i.e. **half of the HBM traffic is padding**
    and the kernel can never exceed ~0.5 of the HBM roofline.

  - SEQ_ALONG_LANE: `[pages, head_dim // packing + 1, packing, page_size]`.
    The sequence is packed along the lane dimension and `head_dim` lives on the
    sublane dimension, so the per-token scale only needs to grow the *sublane*
    count. One extra packed sublane group (`packing` rows, of which the first
    holds the UE8M0 scale) is enough, giving `head_dim + packing` bytes per
    token (132 instead of 256 for `head_dim=128`).

    This also makes the QK product the MXU-native `[n, d] x [d, m]` form and
    yields the per-token scales directly as a `[1, bkv_sz]` row vector, so the
    lane broadcast of the dequantization scale becomes free.
  """

  HEAD_ALONG_SUBLANE = enum.auto()
  SEQ_ALONG_LANE = enum.auto()

  @classmethod
  def parse(cls, value: "str | KVLayout | None") -> "KVLayout":
    """Parses a `KVLayout` from a case-insensitive string (or passes through)."""
    if value is None:
      return cls.HEAD_ALONG_SUBLANE
    if isinstance(value, cls):
      return value
    normalized = str(value).strip().lower()
    aliases = {
        "head_along_sublane": cls.HEAD_ALONG_SUBLANE,
        "seq_along_lane": cls.SEQ_ALONG_LANE,
        # Tolerate the common typo seen in flags/configs.
        "seq_alone_lane": cls.SEQ_ALONG_LANE,
    }
    if normalized not in aliases:
      raise ValueError(
          f"Unknown kv_layout {value!r}; expected one of {sorted(aliases)}."
      )
    return aliases[normalized]


# Default buffer_count for (DECODE, PREFILL, MIXED) cases.
# Determined from microbenchmarks for 8k/1k and 256k/1k.
DEFAULT_BUFFER_COUNT: tuple[int, int, int] = (4, 3, 3)


def visible_positions(
    pos: Any, compression_ratio: int, complete_blocks_only: bool
) -> Any:
  """Compressed positions visible to the query token at position `pos`.

  By default the block holding `pos` is visible (`pos // ratio + 1`). With
  `complete_blocks_only`, only blocks whose last token is `<= pos` are
  (`(pos + 1) // ratio`), so a token never sees its own open block.

  Only plain arithmetic operators are used, so `pos` may be a Python int or
  an array.

  Args:
    pos: Absolute (uncompressed) query token position(s).
    compression_ratio: KV cache compression ratio.
    complete_blocks_only: Whether to hide the open block holding `pos`.

  Returns:
    The number of visible compressed positions (before clipping to the KV
    length).
  """
  if complete_blocks_only:
    return (pos + 1) // compression_ratio
  return pos // compression_ratio + 1

# Source of `_scheduling_group_id`s for the chunked TensorCore/SparseCore
# pipeline. One counter for the process, because the ids are global to a
# compiled program and a model traces this kernel once per layer: two layers
# sharing an id would be ONE group to XLA, and the legalizer would either
# annotate everything on the path between them or fail the compile.
#
# The ids end up in the HLO, so they are part of the compile cache key. The
# compiler restarts the counter for every program it builds (see
# `reset_scheduling_group_ids`): otherwise the ids, and with them the key,
# depend on which programs this process traced before, and two ranks building
# the same bucket in a different order miss each other's cached executable.
_scheduling_group_ids = itertools.count(1)
_scheduling_group_ids_lock = threading.Lock()


def reserve_scheduling_group_ids(count: int) -> int:
  """Reserves `count` scheduling group ids nobody else in this process gets.

  Args:
    count: Number of ids wanted; a pipeline over `n` chunks uses `n - 1` of them
      (chunk 0's TensorCore compute and the last chunk's SparseCore compute are
      not annotated).

  Returns:
    The first id; the caller owns `[first, first + count)`.
  """
  if count < 1:
    raise ValueError(f"count ({count}) must be positive.")
  with _scheduling_group_ids_lock:
    first = next(_scheduling_group_ids)
    for _ in range(count - 1):
      next(_scheduling_group_ids)
  return first


def reset_scheduling_group_ids() -> None:
  """Restarts the ids at 1, for the start of a new compiled program.

  Ids only need to be unique within one program, so the next program can
  reuse them; resetting makes a program's ids, and so its cache key, the same
  whatever this process compiled before.
  """
  global _scheduling_group_ids
  with _scheduling_group_ids_lock:
    _scheduling_group_ids = itertools.count(1)


def _align_to(x: int, a: int) -> int:
  return (x + a - 1) // a * a


def kv_page_size(cache_kv_shape: Sequence[int], kv_layout: KVLayout) -> int:
  """Returns the number of compressed KV positions per cache page."""
  if kv_layout == KVLayout.SEQ_ALONG_LANE:
    return cache_kv_shape[-1]
  return cache_kv_shape[1] * cache_kv_shape[2]


def is_scaled_kv_cache(dtype: Any) -> bool:
  """Returns whether `cache_kv` holds FP8 keys with per-token UE8M0 scales.

  `uint8` caches pack FP8 (e4m3) keys followed by a UE8M0 scale per token.
  `bfloat16` caches hold unscaled keys.

  Args:
    dtype: The `cache_kv` dtype.

  Raises:
    ValueError: If `dtype` is neither `uint8` nor `bfloat16`.
  """
  dtype = jnp.dtype(dtype)
  if dtype == jnp.uint8:
    return True
  if dtype == jnp.bfloat16:
    return False
  raise ValueError(
      "cache_kv must be uint8 (FP8 keys + UE8M0 scales) or bfloat16, got"
      f" {dtype}."
  )


def get_kv_cache_shape(
    total_num_pages: int,
    page_size: int,
    actual_head_dim: int,
    kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
    cache_dtype: Any = jnp.uint8,
) -> tuple[int, ...]:
  """Returns the index KV cache shape for a given layout and dtype.

  With `D = align_to(actual_head_dim, 128)` and `p` the number of `cache_dtype`
  values per 32-bit word (4 for `uint8`, 2 for `bfloat16`):

  * `uint8` (FP8 keys + UE8M0 scales): `HEAD_ALONG_SUBLANE` is
    `[pages, page_size // 4, 4, align_to(D + D // 128, 128)]` and
    `SEQ_ALONG_LANE` is `[pages, D // 4 + 1, 4, page_size]`.
  * `bfloat16` (unscaled keys): `HEAD_ALONG_SUBLANE` is
    `[pages, page_size // 2, 2, D]` and `SEQ_ALONG_LANE` is
    `[pages, D // 2, 2, page_size]`.

  Args:
    total_num_pages: Number of pages in the cache.
    page_size: Compressed KV positions per page.
    actual_head_dim: Unpadded key head dimension.
    kv_layout: Memory layout of the cache.
    cache_dtype: `uint8` or `bfloat16`.

  Raises:
    ValueError: If any size is non-positive, `cache_dtype` is unsupported, or
      `page_size` does not fit `kv_layout`.
  """
  if total_num_pages <= 0 or page_size <= 0 or actual_head_dim <= 0:
    raise ValueError(
        "total_num_pages, page_size and actual_head_dim must be positive, got"
        f" {total_num_pages=}, {page_size=}, {actual_head_dim=}."
    )
  kv_layout = KVLayout.parse(kv_layout)
  scaled = is_scaled_kv_cache(cache_dtype)
  kv_packing = 32 // jax.dtypes.itemsize_bits(cache_dtype)
  head_dim = _align_to(actual_head_dim, 128)
  if kv_layout == KVLayout.SEQ_ALONG_LANE:
    if page_size % 128 != 0:
      raise ValueError(
          "SEQ_ALONG_LANE requires page_size to be a multiple of the 128-lane"
          f" register width, got {page_size=}."
      )
    return (
        total_num_pages,
        head_dim // kv_packing + (1 if scaled else 0),
        kv_packing,
        page_size,
    )
  if page_size % kv_packing != 0:
    raise ValueError(
        "HEAD_ALONG_SUBLANE requires page_size to be a multiple of"
        f" {kv_packing}, got {page_size=}."
    )
  record_width = head_dim + head_dim // 128 if scaled else head_dim
  return (
      total_num_pages,
      page_size // kv_packing,
      kv_packing,
      _align_to(record_width, 128),
  )


def validate_cache_kv(
    cache_kv: jax.Array, actual_head_dim: int, kv_layout: KVLayout
) -> int:
  """Checks `cache_kv` against `get_kv_cache_shape` and returns `page_size`.

  Args:
    cache_kv: Index cache, `uint8` or `bfloat16`.
    actual_head_dim: Unpadded key head dimension.
    kv_layout: Memory layout of `cache_kv`.

  Returns:
    The number of compressed KV positions per cache page.

  Raises:
    ValueError: If `cache_kv` is not 4-D or its shape does not match
      `get_kv_cache_shape` for its dtype and `kv_layout`.
  """
  if cache_kv.ndim != 4:
    raise ValueError(
        f"cache_kv must be 4-D for {kv_layout.name}, got {cache_kv.shape}."
    )
  page_size = kv_page_size(cache_kv.shape, kv_layout)
  expected_shape = get_kv_cache_shape(
      cache_kv.shape[0], page_size, actual_head_dim, kv_layout, cache_kv.dtype
  )
  if cache_kv.shape != expected_shape:
    raise ValueError(
        f"{kv_layout.name} expects {cache_kv.dtype} cache_kv of shape"
        f" {expected_shape}, got {cache_kv.shape}."
    )
  return page_size
