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
"""Shared generators, causal oracle, and assertions for group union tests."""

import chex
import jax
import numpy as np
from tokamax._src.ops.experimental.qsa.group_union import spec


def make_sparse_blocks(
    rng: np.random.Generator,
    first_positions: np.ndarray,
    q_lens: np.ndarray,
    *,
    group_size: int,
    topk: int,
    compress_ratio: int,
    overlap_pool: int = 0,
) -> np.ndarray:
  """Generates distinct per-query top-k logical block IDs with noisy unused rows.

  Rows of dense queries, inactive queries (`t >= q_lens[g]`), and empty or
  out-of-range groups are populated with non-`-1` block IDs so tests catch
  regressions that stop ignoring them.

  Args:
    rng: NumPy random generator.
    first_positions: `int32[G]` token position of query 0 per group.
    q_lens: `int32[G]` active queries per group.
    group_size: Static group size `BQ`.
    topk: Number of block IDs per query row.
    compress_ratio: Tokens per logical block.
    overlap_pool: Size of a per-group shared block pool to encourage collisions.

  Returns:
    `int32[G, BQ, topk]` array of logical block IDs.
  """
  num_groups = len(first_positions)
  # Fill ignored rows with valid-looking IDs instead of `-1` padding.
  blocks = rng.integers(
      0, max(topk * 2, 16), size=(num_groups, group_size, topk), dtype=np.int32
  )
  for group in range(num_groups):
    first_pos, q_len = spec.GroupUnionSpec.sanitize_group_scalars(
        int(first_positions[group]), int(q_lens[group]), group_size
    )
    if q_len == 0:
      continue
    first_block = first_pos // compress_ratio
    if overlap_pool > 0 and first_block > 0:
      shared = rng.choice(
          first_block, size=min(overlap_pool, first_block), replace=False
      )
    else:
      shared = np.array([], dtype=np.int32)
    for query in range(q_len):
      complete = (first_pos + query + 1) // compress_ratio
      if complete <= topk:
        continue
      if len(shared) > 0 and topk > 1:
        keep_shared = rng.choice(
            shared, size=min(len(shared), topk // 2), replace=False
        )
        rem_pool = np.setdiff1d(
            np.arange(complete, dtype=np.int32),
            keep_shared,
            assume_unique=True,
        )
        rest = rng.choice(rem_pool, size=topk - len(keep_shared), replace=False)
        picked = np.concatenate([keep_shared, rest])
      else:
        picked = rng.choice(complete, size=topk, replace=False)
      if complete > first_block:
        # Force span hits (alternating first_block and latest complete span
        # block, including the closing query's own block).
        span_block = first_block if (query % 2 == 0) else (complete - 1)
        if span_block not in picked:
          picked[0] = span_block
      rng.shuffle(picked)
      blocks[group, query] = picked.astype(np.int32)
  return blocks


def expected_attended_tokens(
    blocks_row: np.ndarray, pos: int, *, topk: int, compress_ratio: int
) -> set[int]:
  """Returns the exact KV token indices one query attends under the QSA rule."""
  length = pos + 1
  complete = length // compress_ratio
  if complete <= topk:
    return set(range(length))
  attended = set(range(complete * compress_ratio, length))
  limit = min(complete, spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT)
  for block_id in blocks_row:
    block_int = int(block_id)
    if 0 <= block_int < limit:
      attended.update(
          range(block_int * compress_ratio, (block_int + 1) * compress_ratio)
      )
  return attended


def actual_attended_tokens(
    union_blocks_row: np.ndarray,
    page_bitmask_row: np.ndarray,
    kv_len: int,
    q_len: int,
    query_idx: int,
    *,
    compress_ratio: int,
) -> list[int]:
  """Simulates causal masking intersected with `page_bitmask` for one query."""
  q_vpos = kv_len - q_len + query_idx
  attended: list[int] = []
  for vpos in range(kv_len):
    if vpos > q_vpos:
      continue
    page_idx = vpos // compress_ratio
    if (int(page_bitmask_row[page_idx]) >> query_idx) & 1:
      attended.append(
          int(union_blocks_row[page_idx]) * compress_ratio
          + (vpos % compress_ratio)
      )
  return attended


def assert_matches_per_token_oracle(
    out: spec.GroupUnionOutput[jax.Array | np.ndarray],
    blocks: np.ndarray,
    first_positions: np.ndarray,
    q_lens: np.ndarray,
    *,
    compress_ratio: int,
    label: str,
) -> None:
  """Verifies lossless group union output against the per-token QSA rule."""
  union_blocks = np.asarray(out.union_blocks)
  page_bitmask = np.asarray(out.page_bitmask)
  kv_lens = np.asarray(out.kv_lens)
  num_groups, group_size, topk = blocks.shape

  for group in range(num_groups):
    first_pos, q_len = spec.GroupUnionSpec.sanitize_group_scalars(
        int(first_positions[group]), int(q_lens[group]), group_size
    )
    if q_len == 0:
      if int(kv_lens[group]) != 0:
        raise AssertionError(
            f"{label} g={group}: expected kv_len 0, got {int(kv_lens[group])}."
        )
      continue
    kv_len = int(kv_lens[group])
    for query_idx in range(q_len):
      expected = expected_attended_tokens(
          blocks[group, query_idx],
          first_pos + query_idx,
          topk=topk,
          compress_ratio=compress_ratio,
      )
      attended = actual_attended_tokens(
          union_blocks[group],
          page_bitmask[group],
          kv_len,
          q_len,
          query_idx,
          compress_ratio=compress_ratio,
      )
      if len(attended) != len(set(attended)):
        raise AssertionError(
            f"{label}: duplicate KV token attended at g={group}, t={query_idx}."
        )
      if set(attended) != expected:
        raise AssertionError(
            f"{label}: attended KV tokens mismatch at g={group}, t={query_idx}."
        )


def assert_group_union_equal(
    actual: spec.GroupUnionOutput[jax.Array | np.ndarray],
    expected: spec.GroupUnionOutput[jax.Array | np.ndarray],
    *,
    label: str = "",
) -> None:
  """Asserts bit-exact equality of shapes, dtypes, and entries via `chex`."""
  actual_np = jax.tree.map(np.asarray, actual)
  expected_np = jax.tree.map(np.asarray, expected)
  try:
    chex.assert_trees_all_equal_shapes_and_dtypes(actual_np, expected_np)
    chex.assert_trees_all_equal(actual_np, expected_np, strict=True)
  except AssertionError as e:
    if label:
      raise AssertionError(f"{label}: {e}") from e
    raise
