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
"""Static problem spec, output PyTree, and metadata helpers for group union."""

# Dimensions.
#   G   query groups in the step
#   BQ  queries per group (static group size, at most 32)
#   K   selected block IDs per query (the top-k axis of `blocks`)
#   S   most trailing span blocks one group can have
#   W   static output width (`max_union_blocks`)

import dataclasses
from typing import ClassVar, Self

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GroupUnionOutput[T]:
  """Per-group block list and query bitmask for one grouped attention call.

  Attributes:
    union_blocks: `int32[G, W]` logical block IDs. Each row holds selected
      blocks before the group's first block (ascending, deduplicated), then the
      group's trailing span blocks, then zero padding.
    page_bitmask: `int32[G, W]`. Bit `t` of entry `i` lets query `t` attend
      `union_blocks[i]`. Zero in the padding.
    kv_lens: `int32[G]` virtual KV length placing the group's own tokens last so
      a causal mask trims each query's open block. `0` for empty groups.
    union_counts: `int32[G]` unique blocks before capping at `W`. When this
      exceeds `W`, the highest-ID prefix blocks are dropped (no relevance scores
      are passed here) while the trailing span is preserved; callers needing
      lossless output should size `W` with `GroupUnionSpec.lossless_width` or
      fall back to smaller groups when `union_counts > W`.
  """

  union_blocks: T
  page_bitmask: T
  kv_lens: T
  union_counts: T


@dataclasses.dataclass(frozen=True, kw_only=True)
class GroupUnionSpec:
  """Validated static specification of one QSA group union call."""

  # `page_bitmask` has one bit per query.
  MAX_GROUP_SIZE: ClassVar[int] = 32
  # Sentinel / max signed int32 key; sorts after every real packed key.
  SENTINEL_KEY: ClassVar[int] = 0x7FFFFFFF
  # Exclusive upper bound on block IDs packable below `SENTINEL_KEY` (26 bits).
  PACKABLE_BLOCK_ID_LIMIT: ClassVar[int] = (1 << 26) - 1
  # Alignment of default lossless output widths (`max_union_blocks`).
  WIDTH_ALIGNMENT: ClassVar[int] = 128

  num_groups: int
  group_size: int
  topk: int
  compress_ratio: int
  max_union_blocks: int

  def __post_init__(self) -> None:
    if self.num_groups < 0:
      raise ValueError(f"Expected num_groups >= 0, got {self.num_groups}.")
    if not 1 <= self.group_size <= self.MAX_GROUP_SIZE:
      raise ValueError(
          f"Expected 1 <= group_size <= {self.MAX_GROUP_SIZE}, got"
          f" {self.group_size}."
      )
    if self.topk <= 0:
      raise ValueError(f"Expected topk > 0, got {self.topk}.")
    if self.compress_ratio <= 0:
      raise ValueError(
          f"Expected compress_ratio > 0, got {self.compress_ratio}."
      )
    if self.max_union_blocks < self.max_span_blocks:
      raise ValueError(
          f"Expected max_union_blocks >= {self.max_span_blocks}, got"
          f" {self.max_union_blocks}."
      )
    if self.max_union_blocks * self.compress_ratio > self.SENTINEL_KEY:
      raise ValueError(
          "Expected max_union_blocks * compress_ratio <="
          f" {self.SENTINEL_KEY}, got max_union_blocks={self.max_union_blocks},"
          f" compress_ratio={self.compress_ratio}."
      )

  @staticmethod
  def max_span_for(group_size: int, compress_ratio: int) -> int:
    """Returns the most blocks `group_size` consecutive tokens can span."""
    if group_size <= 0:
      raise ValueError(f"Expected group_size > 0, got {group_size}.")
    if compress_ratio <= 0:
      raise ValueError(f"Expected compress_ratio > 0, got {compress_ratio}.")
    return (group_size + compress_ratio - 2) // compress_ratio + 1

  @staticmethod
  def default_max_union_blocks(
      group_size: int, topk: int, compress_ratio: int
  ) -> int:
    """Returns the smallest 128-aligned width that never drops a block."""
    if topk <= 0:
      raise ValueError(f"Expected topk > 0, got {topk}.")
    width = group_size * topk + GroupUnionSpec.max_span_for(
        group_size, compress_ratio
    )
    align = GroupUnionSpec.WIDTH_ALIGNMENT
    return -(-width // align) * align

  @staticmethod
  def sanitize_group_scalars(
      first_position: int, q_len: int, group_size: int
  ) -> tuple[int, int]:
    """Clamps `q_len` and zeroes groups with out-of-range `first_position`."""
    last_valid_pos = GroupUnionSpec.SENTINEL_KEY - group_size
    clamped_q = min(q_len, group_size)
    if clamped_q <= 0 or not 0 <= first_position <= last_valid_pos:
      return 0, 0
    return first_position, clamped_q

  @property
  def max_span_blocks(self) -> int:
    """Most trailing span blocks one group can span."""
    return self.max_span_for(self.group_size, self.compress_ratio)

  @property
  def lossless_width(self) -> int:
    """Smallest 128-aligned output width that never drops a block."""
    return self.default_max_union_blocks(
        self.group_size, self.topk, self.compress_ratio
    )

  def sanitize_group(self, first_position: int, q_len: int) -> tuple[int, int]:
    """Clamps scalar group metadata against `self.group_size`."""
    return self.sanitize_group_scalars(first_position, q_len, self.group_size)

  @classmethod
  def create(
      cls,
      blocks: jax.Array | np.ndarray,
      first_positions: jax.Array | np.ndarray,
      q_lens: jax.Array | np.ndarray,
      *,
      compress_ratio: int,
      max_union_blocks: int | None = None,
  ) -> Self:
    """Validates input shapes/dtypes and builds a `GroupUnionSpec`."""
    dtypes = (blocks.dtype, first_positions.dtype, q_lens.dtype)
    if any(jnp.dtype(dtype) != jnp.int32 for dtype in dtypes):
      raise ValueError(
          "Expected int32 dtype for blocks, first_positions, and q_lens, got"
          f" {blocks.dtype}, {first_positions.dtype}, {q_lens.dtype}."
      )
    if blocks.ndim != 3:
      raise ValueError(f"Expected 3D blocks [G, BQ, K], got {blocks.shape}.")
    num_groups, group_size, topk = blocks.shape
    if first_positions.shape != (num_groups,):
      raise ValueError(
          f"Expected first_positions shape ({num_groups},), got"
          f" {first_positions.shape}."
      )
    if q_lens.shape != (num_groups,):
      raise ValueError(
          f"Expected q_lens shape ({num_groups},), got {q_lens.shape}."
      )
    if max_union_blocks is None:
      if group_size > 0 and topk > 0 and compress_ratio > 0:
        max_union_blocks = cls.default_max_union_blocks(
            group_size, topk, compress_ratio
        )
      else:
        max_union_blocks = 0
    return cls(
        num_groups=num_groups,
        group_size=group_size,
        topk=topk,
        compress_ratio=compress_ratio,
        max_union_blocks=max_union_blocks,
    )


def sanitize_metadata(
    first_positions: jax.Array, q_lens: jax.Array, group_size: int
) -> tuple[jax.Array, jax.Array]:
  """Clamps `q_lens` to `[0, BQ]` and zeroes groups with invalid positions."""
  last_valid_pos = jnp.int32(GroupUnionSpec.SENTINEL_KEY - group_size)
  is_valid = (first_positions >= 0) & (first_positions <= last_valid_pos)
  q_lens = jnp.clip(q_lens, jnp.int32(0), jnp.int32(group_size))
  zero = jnp.int32(0)
  return (
      jnp.where(is_valid, first_positions, zero),
      jnp.where(is_valid, q_lens, zero),
  )


def floor_div(x: jax.Array, divisor: int) -> jax.Array:
  """Divides non-negative `x` by a positive constant, shifting when possible."""
  assert divisor > 0
  if divisor & (divisor - 1) != 0:
    return lax.div(x, jnp.int32(divisor))
  shift = divisor.bit_length() - 1
  return x if shift == 0 else lax.shift_right_logical(x, jnp.int32(shift))


def group_span_bounds(
    first_positions: jax.Array, q_lens: jax.Array, compress_ratio: int
) -> tuple[jax.Array, jax.Array]:
  """Returns `(first_blocks, span_lens)` for sanitized group metadata."""
  first_blocks = floor_div(first_positions, compress_ratio)
  last_positions = first_positions + jnp.maximum(q_lens - 1, jnp.int32(0))
  last_blocks = floor_div(last_positions, compress_ratio)
  span_lens = jnp.where(
      q_lens > 0, last_blocks - first_blocks + 1, jnp.int32(0)
  )
  return first_blocks, span_lens
