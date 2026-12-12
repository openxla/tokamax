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
"""NumPy reference for the QSA group union, used as the test oracle."""

import collections

import numpy as np
from tokamax._src.ops.experimental.qsa.group_union import spec


def _selected_blocks(
    row: np.ndarray, complete: int, *, group: int, query: int
) -> list[int]:
  """Returns the distinct valid block IDs of a sparse query row."""
  limit = min(complete, spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT)
  selected = row[(row >= 0) & (row < limit)]
  if np.unique(selected).size != selected.size:
    raise ValueError(
        f"Query {query} of group {group} selects a block more than once."
    )
  return selected.tolist()


def _block_masks(
    blocks: np.ndarray,
    first_position: int,
    q_len: int,
    *,
    group: int,
    compress_ratio: int,
) -> tuple[dict[int, int], list[int]]:
  """Collects `(prefix_masks, span_masks)` for one non-empty group."""
  _, topk = blocks.shape
  first_block = first_position // compress_ratio
  last_block = (first_position + q_len - 1) // compress_ratio
  prefix_limit = min(first_block, spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT)
  prefix_masks: dict[int, int] = collections.defaultdict(int)
  span_masks = [0] * (last_block - first_block + 1)

  for query in range(q_len):
    length = first_position + query + 1  # Tokens up to and including the query.
    complete = length // compress_ratio
    query_bit = 1 << query
    if length % compress_ratio != 0:
      span_masks[complete - first_block] |= query_bit  # Open tail block.
    if complete <= topk:
      attended = range(complete)  # Dense: every complete block.
    else:
      attended = _selected_blocks(
          blocks[query], complete, group=group, query=query
      )
    for block in attended:
      if block < prefix_limit:
        prefix_masks[block] |= query_bit
      elif block >= first_block:
        span_masks[block - first_block] |= query_bit
  return prefix_masks, span_masks


def group_union_reference(
    blocks: np.ndarray,
    first_positions: np.ndarray,
    q_lens: np.ndarray,
    *,
    compress_ratio: int,
    max_union_blocks: int | None = None,
) -> spec.GroupUnionOutput[np.ndarray]:
  """Builds the group union one query at a time in NumPy.

  Args:
    blocks: `int32[G, BQ, K]` block IDs selected by each query. Negative IDs,
      IDs at or beyond a query's complete block count, IDs `>= 2^26 - 1`, and
      rows of dense or inactive queries are ignored. Active sparse rows must not
      repeat a kept block ID.
    first_positions: `int32[G]` token position of query 0 of each group.
    q_lens: `int32[G]` active queries per group, clamped to `[0, BQ]`.
    compress_ratio: Tokens per block.
    max_union_blocks: Static output width, or `None` for the lossless default.

  Returns:
    The group union as NumPy arrays in a `GroupUnionOutput`.

  Raises:
    ValueError: If inputs fail `GroupUnionSpec.create`, or if a sparse query
      selects the same kept block more than once.
  """
  blocks = np.asarray(blocks)
  first_positions = np.asarray(first_positions)
  q_lens = np.asarray(q_lens)
  union_spec = spec.GroupUnionSpec.create(
      blocks,
      first_positions,
      q_lens,
      compress_ratio=compress_ratio,
      max_union_blocks=max_union_blocks,
  )
  width = union_spec.max_union_blocks
  union_blocks = np.zeros((union_spec.num_groups, width), np.int32)
  page_bitmask = np.zeros((union_spec.num_groups, width), np.uint32)
  kv_lens = np.zeros((union_spec.num_groups,), np.int32)
  union_counts = np.zeros((union_spec.num_groups,), np.int32)

  for group in range(union_spec.num_groups):
    first_position, q_len = union_spec.sanitize_group(
        int(first_positions[group]), int(q_lens[group])
    )
    if q_len == 0:
      continue
    prefix_masks, span_masks = _block_masks(
        blocks[group],
        first_position,
        q_len,
        group=group,
        compress_ratio=compress_ratio,
    )
    # A narrow output keeps the lowest prefix blocks and the whole span.
    kept = sorted(prefix_masks.items())[: width - len(span_masks)]
    first_block = first_position // compress_ratio
    span = [(first_block + i, mask) for i, mask in enumerate(span_masks)]
    for column, (block, mask) in enumerate(kept + span):
      union_blocks[group, column] = block
      page_bitmask[group, column] = mask
    kv_lens[group] = (
        len(kept) * compress_ratio + first_position % compress_ratio + q_len
    )
    union_counts[group] = len(prefix_masks) + len(span_masks)

  return spec.GroupUnionOutput(
      union_blocks=union_blocks,
      page_bitmask=page_bitmask.view(np.int32),
      kv_lens=kv_lens,
      union_counts=union_counts,
  )
