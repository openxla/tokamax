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

"""Mini-mask creation library."""

import collections
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib

# mypy: ignore-errors

lax = jax.lax
MaskCallable = Any


def find_bounds(
    arr: jax.Array | np.ndarray,
) -> tuple[jax.Array | np.ndarray | None, jax.Array | np.ndarray | None]:
  # Find the first and last block of a row to determine when to initialize/store
  # the output.

  if arr is None:
    return None, None
  if arr.size == 0:
    empty = jnp.zeros((0,), dtype=jnp.int32)
    return empty, empty

  bounds_start = (arr != jnp.roll(arr, shift=1, axis=-1)).astype(jnp.int32)
  bounds_end = (arr != jnp.roll(arr, shift=-1, axis=-1)).astype(jnp.int32)
  bounds_start = bounds_start.at[0].set(1)
  bounds_end = bounds_end.at[-1].set(1)

  return bounds_start, bounds_end


def dkv_q_blocks_are_contiguous(
    mask_info: 'MaskInfo', q_blocks_per_shard: int
) -> bool:
  """Returns whether the dkv grid visits each q block in one contiguous run.

  In every shard each q block must appear in a single run of consecutive steps.
  Trivially true without a dynamic grid.

  Args:
    mask_info: dKV `MaskInfo` with concrete (non-traced) arrays.
    q_blocks_per_shard: Number of q blocks in each q sequence shard.
  """
  if mask_info.active_cols is None:
    return True
  num_active = np.asarray(mask_info.num_active_blocks).reshape(-1)
  shard_cols = np.asarray(mask_info.active_cols).reshape(num_active.size, -1)
  for cols, n in zip(shard_cols, num_active):
    cols = cols[:n].astype(np.int32)
    run_starts = cols[np.diff(cols, prepend=-1) != 0]
    if not np.array_equal(np.sort(run_starts), np.arange(q_blocks_per_shard)):
      return False
  return True


def dkv_has_unvisited_kv_rows(
    mask_info: 'MaskInfo', kv_blocks_per_shard: int
) -> bool:
  """Returns whether any shard's dKV grid omits at least one KV block row."""
  if mask_info.active_rows is None:
    return False
  num_active = np.asarray(mask_info.num_active_blocks).reshape(-1)
  shard_rows = np.asarray(mask_info.active_rows).reshape(num_active.size, -1)
  for rows, n in zip(shard_rows, num_active):
    if np.unique(rows[:n].astype(np.int32)).size < kv_blocks_per_shard:
      return True
  return False


def zero_unvisited_dkv_rows(
    mask_info: 'MaskInfo', kv_steps: int, bkv: int, *grads: jax.Array
) -> list[jax.Array]:
  """Zeroes the `[..., kv, d]` rows of KV blocks not in the dKV schedule."""
  assert mask_info.active_rows is not None
  assert mask_info.num_active_blocks is not None
  is_active_slot = (
      jnp.arange(mask_info.active_rows.size, dtype=jnp.int32)
      < mask_info.num_active_blocks[0]
  )
  # `active_rows` may be downcast to a dtype that cannot hold `kv_steps`.
  rows = jnp.asarray(mask_info.active_rows, dtype=jnp.int32)
  row_visited = jnp.any(
      is_active_slot[:, None]
      & (rows[:, None] == jnp.arange(kv_steps, dtype=jnp.int32)[None, :]),
      axis=0,
  )
  token_visited = jnp.repeat(
      row_visited, bkv, total_repeat_length=kv_steps * bkv
  )
  return [jnp.where(token_visited[:, None], g, 0) for g in grads]


# Logic for processing NumPy masks for kernels
class MaskInfo(NamedTuple):
  """Contains runtime masking information for the Splash attention kernel.

  The arrays, mask_next and block_mask are placed in TPU
  scalar-memory. This is a scarse resource so the mask creation logic attempts
  to shrink the data-type of these arrays to the smallest possible one.
  This can be: np.int32, np.int16 or np.int8.

  Attributes:
    mask_next: An integer[num_active_blocks] NumPy array where each entry
      contains the next mask block index in `partial_mask_blocks` to prefetch.
    active_rows: An integer[num_active_blocks] NumPy array where each entry
      contains the row index of the corresponding active block in the original
      mask.
    active_cols: An integer[num_active_blocks] NumPy array where each entry
      contains the column index of the corresponding active block in the
      original mask.
    block_mask: An integer[num_active_blocks] NumPy array where each entry is 0,
      1 or 2. 1 means the corresponding block is partially masked (and so the
      mask in `partial_mask_blocks` must be applied), and 2 means the
      corresponding block is full (no mask needs to be applied). 0 means the
      block is entirely masked out; it only appears in a dense (uncompacted)
      `block_mask`, or as a block that is scheduled purely so that its row's
      output gets written.
    num_active_blocks: An integer[1] NumPy array containing the number of
      leading entries of the compacted arrays above that are valid. The
      remaining entries are padding.
    partial_mask_blocks: An int8[num_partial_blocks, block_q, block_kv] NumPy
      array that contains the blocks of the original mask that contained both
      zeros and ones. The entries in `mask_next` point to indices in the first
      axis of this array.
    q_sequence: A i32[q_sequence_length] NumPy array. When using causal masking,
      this contains the list of indices that correspond to q tokens. For plain
      causal this is just np.arange(q_sequence_length).
  """

  mask_next: np.ndarray | jax.Array | None
  active_rows: np.ndarray | jax.Array | None
  active_cols: np.ndarray | jax.Array | None
  block_mask: np.ndarray | jax.Array | None
  num_active_blocks: np.ndarray | jax.Array | None
  partial_mask_blocks: np.ndarray | jax.Array | None
  q_sequence: np.ndarray | None


def _downcast_to_small_type(array: np.ndarray) -> np.ndarray:
  """Downcast numpy array.

  If possible, downcast the data-type of the input array to the smallest numpy
  type (among np.int16 and np.int8) that fits the content of the array.

  Args:
    array: the array to downcast

  Returns:
    The downcasted array.

  Raises:
    ValueError: if the input array is not np.int32 or if its elements are not
    all positive.
  """
  if array.dtype != np.int32:
    raise ValueError(f'Expected int32 input, but got {array.dtype}.')

  if not np.all(array >= -1):
    # Allow -1 for padding.
    raise ValueError('Expected non-negative array.')

  if array.size == 0:
    return array

  max_value = np.max(array)

  if max_value <= np.iinfo(np.int8).max:
    return array.astype(np.int8)
  elif max_value <= np.iinfo(np.int16).max:
    return array.astype(np.int16)
  else:
    return array.astype(np.int32)


def _check_mask(mask: mask_lib.Mask) -> None:
  """Check that the given mask is valid.

  A row of all zeros along the kv dimension would result in a division by zero
  when computing the softmax. This function is meant to protect against that
  case.

  Args:
    mask: the mask to check.

  Raises:
    ValueError: the mask is invalid.
  """

  assert len(mask.shape) == 2

  exception_message = (
      'Some rows of the mask (along the kv dimension) are all zeros.\nThis is'
      ' would result in a division by zero when computing the attention'
      ' softmax.'
  )

  is_row_non_zero = np.zeros(mask.shape[0], dtype=np.bool_)
  for col in range(mask.shape[1]):
    # Mask only supports slice indices.
    is_row_non_zero = np.logical_or(
        is_row_non_zero,
        mask[(slice(0, mask.shape[0]), slice(col, col + 1))][:, 0],
    )
  if not is_row_non_zero.all():
    raise ValueError(exception_message)


class _HashableNDArray:
  """Helper to make a numpy array hashable: can be added associative containers.

  Attributes:
    array: The underlying numpy array.
  """

  __slots__ = ('array', '_hash')
  array: np.ndarray

  def __init__(self, array: np.ndarray):
    self.array = array
    self._hash = hash(array.tobytes())

  def __hash__(self):
    return self._hash

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, _HashableNDArray):
      return NotImplemented
    return np.array_equal(self.array, other.array, equal_nan=True)


def _q_block_stats(
    q_sequence: np.ndarray, q_blocks_count: int, q_block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes per-block min, max, and unit-step monotonicity for `q_sequence`."""
  q_seq = np.asarray(q_sequence).reshape(q_blocks_count, q_block_size)
  q_min = q_seq.min(axis=1).astype(np.int64)
  q_max = q_seq.max(axis=1).astype(np.int64)
  if q_block_size == 1:
    q_contig = np.ones(q_blocks_count, dtype=np.bool_)
  else:
    diff = q_seq[:, 1:] - q_seq[:, :-1]
    q_contig = ((diff >= 0) & (diff <= 1)).all(axis=1)
  return q_min, q_max, q_contig


def _classify_mask_blocks(
    mask: mask_lib.Mask,
    q_blocks_count: int,
    kv_blocks_count: int,
    q_block_size: int,
    kv_block_size: int,
    q_sequence: np.ndarray | None = None,
) -> np.ndarray:
  """Classifies mask blocks as 0 (empty), 1 (partial), 2 (full), or -1."""
  # pylint: disable=unidiomatic-typecheck
  blocked_shape = (q_blocks_count, kv_blocks_count)

  if type(mask) is mask_lib._StackedGQAMask:  # pylint: disable=protected-access
    seq = mask.q_sequence if q_sequence is None else q_sequence
    return _classify_mask_blocks(
        mask.base_mask,
        q_blocks_count,
        kv_blocks_count,
        q_block_size,
        kv_block_size,
        q_sequence=seq,
    )

  if type(mask) is mask_lib.FullMask:
    return np.full(blocked_shape, 2, dtype=np.int32)

  if (
      q_sequence is None
      and type(mask) is mask_lib.NumpyMask
      and mask.array.flags['C_CONTIGUOUS']
  ):
    blocks = mask.array.reshape(
        q_blocks_count, q_block_size, kv_blocks_count, kv_block_size
    ).swapaxes(1, 2)
    return blocks.any(axis=(2, 3)).astype(np.int32) + blocks.all(
        axis=(2, 3)
    ).astype(np.int32)

  if type(mask) is mask_lib.LogicalOr:
    left = _classify_mask_blocks(
        mask.left,
        q_blocks_count,
        kv_blocks_count,
        q_block_size,
        kv_block_size,
        q_sequence=q_sequence,
    )
    right = _classify_mask_blocks(
        mask.right,
        q_blocks_count,
        kv_blocks_count,
        q_block_size,
        kv_block_size,
        q_sequence=q_sequence,
    )
    grid = np.full(blocked_shape, -1, dtype=np.int32)
    grid[(left == 0) & (right == 0)] = 0
    grid[((left == 1) & (right == 0)) | ((left == 0) & (right == 1))] = 1
    grid[(left == 2) | (right == 2)] = 2
    return grid

  if type(mask) is mask_lib.LogicalAnd:
    left = _classify_mask_blocks(
        mask.left,
        q_blocks_count,
        kv_blocks_count,
        q_block_size,
        kv_block_size,
        q_sequence=q_sequence,
    )
    right = _classify_mask_blocks(
        mask.right,
        q_blocks_count,
        kv_blocks_count,
        q_block_size,
        kv_block_size,
        q_sequence=q_sequence,
    )
    grid = np.full(blocked_shape, -1, dtype=np.int32)
    grid[(left == 0) | (right == 0)] = 0
    grid[((left == 1) & (right == 2)) | ((left == 2) & (right == 1))] = 1
    grid[(left == 2) & (right == 2)] = 2
    return grid

  kv_min = np.arange(kv_blocks_count, dtype=np.int64) * kv_block_size
  kv_max = kv_min + (kv_block_size - 1)

  if type(mask) is mask_lib.CausalMask:
    seq = mask.q_sequence if q_sequence is None else q_sequence
    q_min, q_max, _ = _q_block_stats(seq, q_blocks_count, q_block_size)
    offset = int(mask.offset)
    grid = np.ones(blocked_shape, dtype=np.int32)
    grid[(q_max + offset)[:, None] < kv_min[None, :]] = 0
    grid[(q_min + offset)[:, None] >= kv_max[None, :]] = 2
    return grid

  if type(mask) is mask_lib.LocalMask:
    left_w, right_w = mask.window_size
    if left_w is None and right_w is None:
      return np.full(blocked_shape, 2, dtype=np.int32)
    if left_w is not None and right_w is not None and left_w + right_w < 0:
      return np.zeros(blocked_shape, dtype=np.int32)

    seq = mask.q_sequence if q_sequence is None else q_sequence
    q_min, q_max, q_contig = _q_block_stats(seq, q_blocks_count, q_block_size)
    offset = int(mask.offset)

    if left_w is None:
      all_left = True
      empty_left = False
    else:
      all_left = (q_max + offset - left_w)[:, None] <= kv_min[None, :]
      empty_left = (q_min + offset - left_w)[:, None] > kv_max[None, :]

    if right_w is None:
      all_right = True
      empty_right = False
    else:
      all_right = (q_min + offset + right_w)[:, None] >= kv_max[None, :]
      empty_right = (q_max + offset + right_w)[:, None] < kv_min[None, :]

    full = all_left & all_right
    empty = empty_left | empty_right

    grid = np.full(blocked_shape, 1, dtype=np.int32)
    if left_w is not None and right_w is not None and not q_contig.all():
      grid[~q_contig, :] = -1
    grid[empty] = 0
    grid[full] = 2
    return grid

  if type(mask) is mask_lib.ChunkedCausalMask:
    seq = mask.q_sequence if q_sequence is None else q_sequence
    q_min, q_max, q_contig = _q_block_stats(seq, q_blocks_count, q_block_size)
    chunk_size = int(mask.chunk_size)
    q_chunk_min = q_min // chunk_size
    q_chunk_max = q_max // chunk_size
    kv_chunk_min = kv_min // chunk_size
    kv_chunk_max = kv_max // chunk_size

    full = (
        (q_chunk_min == q_chunk_max)[:, None]
        & (kv_chunk_min == kv_chunk_max)[None, :]
        & (q_chunk_min[:, None] == kv_chunk_min[None, :])
        & (q_min[:, None] >= kv_max[None, :])
    )
    empty = (
        (q_max[:, None] < kv_min[None, :])
        | (q_chunk_max[:, None] < kv_chunk_min[None, :])
        | (q_chunk_min[:, None] > kv_chunk_max[None, :])
    )

    grid = np.full(blocked_shape, 1, dtype=np.int32)
    if not q_contig.all():
      grid[~q_contig, :] = -1
    grid[empty] = 0
    grid[full] = 2
    return grid

  return np.full(blocked_shape, -1, dtype=np.int32)


def _generate_shard_metadata(
    block_mask: np.ndarray,
    partial_blocks: np.ndarray,
    is_dkv: bool,
    return_dynamic_grid: bool,
    compute_mask_next: bool = True,
    omit_empty_dkv_rows: bool = False,
):
  if is_dkv:
    block_mask = block_mask.mT
    partial_blocks = partial_blocks.mT

  width = block_mask.shape[1]

  if return_dynamic_grid:
    active_mask = block_mask > 0
    if is_dkv:
      if not omit_empty_dkv_rows:
        # Visit empty KV rows so callers without zero-init overwrite dk/dv.
        active_mask[:, 0] |= ~active_mask.any(axis=1)
      elif block_mask.shape[0] >= 3:
        # Pad non-empty schedules to >= 3 distinct KV rows when `kv_steps >= 3`
        # so `alias_dkv` avoids cross-head RAW hazards in the 2-deep DMA pipe.
        row_has_active = active_mask.any(axis=1)
        num_active_rows = int(row_has_active.sum())
        if 0 < num_active_rows < 3:
          pad_rows = np.flatnonzero(~row_has_active)[: 3 - num_active_rows]
          active_mask[pad_rows, 0] = True
    active_indices = np.argwhere(active_mask)
    active_rows = active_indices[:, 0].astype(np.int32)
    active_cols = active_indices[:, 1].astype(np.int32)
    block_mask = block_mask[active_mask]
    grid_size = active_rows.size
  else:
    active_indices = None
    active_rows = active_cols = grid_size = None

  if not compute_mask_next:
    mask_next = None
  else:
    partial_coords = np.argwhere(partial_blocks != -1)
    if partial_coords.size > 0:
      partial_flat_indices = (
          partial_coords[:, 0].astype(np.int64) * width + partial_coords[:, 1]
      )
      if active_indices is not None:
        active_flat_indices = (
            active_indices[:, 0].astype(np.int64) * width
            + active_indices[:, 1]
        )
      else:
        active_flat_indices = np.arange(block_mask.size, dtype=np.int64)
      next_idx = (
          np.searchsorted(
              partial_flat_indices, active_flat_indices, side='left'
          )
          % partial_flat_indices.size
      )
      mask_next = partial_blocks[
          partial_coords[next_idx, 0], partial_coords[next_idx, 1]
      ].astype(np.int32)
    else:
      mask_next = np.full(block_mask.size, -1, dtype=np.int32)

  flat_block_mask = block_mask.flatten()

  return active_rows, active_cols, mask_next, flat_block_mask, grid_size


def _process_dynamic_mask(
    mask: jax.Array,
    block_shape: tuple[int, int],
    is_dkv: bool,
    *,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
    omit_empty_dkv_rows: bool = False,
) -> MaskInfo:
  """Process a dynamic mask to compute it's local sparsity data.

  Note that this operates on a single shard of the mask.

  Args:
    mask: [q_seq_len, kv_seq_len] jax.Array representing a dense mask to
      process.
    block_shape: A Tuple[int, int] representing the shape of the Pallas grid
      block.
    is_dkv: True if we are processing the dKV mask
    downcast_smem_data: If True, downcast the scalar-memory data of MaskInfo to
      a data type smaller than np.int32 (if possible).
    omit_empty_dkv_rows: If True, omit completely masked-out KV rows in the dKV
      grid instead of scheduling dummy visits to initialize dk/dv.

  Returns:
    `MaskInfo`, a sparse representation of the dense mask.

  Raises:
    ValueError: if the input mask is invalid or the block sizes are not
    compatible with the mask sizes.
  """
  if len(mask.shape) != 2:
    raise ValueError(f'Expected a 2-dim mask, instead got: {mask.shape}.')

  q_seq_len, kv_seq_len = mask.shape
  q_block_size, kv_block_size = block_shape
  q_blocks_count, q_mod = divmod(q_seq_len, q_block_size)
  kv_blocks_count, kv_mod = divmod(kv_seq_len, kv_block_size)

  if q_mod != 0:
    raise ValueError(f'{q_block_size=} should divide {q_seq_len=}.')
  if kv_mod != 0:
    raise ValueError(f'{kv_block_size=} should divide {kv_seq_len=}.')

  # Tile the last 2 dimensions of the mask into 2D tiles of size `block_shape`.
  mask_blocks = (
      mask.reshape(
          q_blocks_count,
          q_block_size,
          kv_blocks_count,
          kv_block_size,
      )
      .swapaxes(-2, -3)
      .astype(partial_mask_blocks_dtype)
  )

  any_mask = jnp.any(mask_blocks, axis=(-1, -2)).astype(np.int32)
  all_mask = jnp.all(mask_blocks, axis=(-1, -2)).astype(np.int32)
  block_mask = any_mask + all_mask

  block_ids = jnp.arange(block_mask.size, dtype=np.int32).reshape(
      block_mask.shape
  )
  if is_dkv:
    block_mask = block_mask.swapaxes(-1, -2)
    block_ids = block_ids.swapaxes(-1, -2)
    mask_blocks = mask_blocks.swapaxes(-1, -2)

  active_mask = block_mask > 0
  if is_dkv:
    first_col = jnp.arange(block_mask.shape[1]) == 0
    if not omit_empty_dkv_rows:
      # Visit empty KV rows so callers without zero-init overwrite dk/dv.
      empty_rows = jnp.all(block_mask == 0, axis=-1)
      active_mask |= empty_rows[:, None] & first_col
    elif block_mask.shape[0] >= 3:
      # Pad non-empty schedules to >= 3 distinct KV rows when `kv_steps >= 3`
      # so `alias_dkv` avoids cross-head RAW hazards in the 2-deep DMA pipe.
      row_has_active = jnp.any(active_mask, axis=-1)
      num_active_rows = jnp.sum(row_has_active)
      need_pad = jnp.maximum(0, 3 - num_active_rows)
      empty_rank = jnp.cumsum(~row_has_active) - 1
      pad_row = (
          (~row_has_active) & (num_active_rows > 0) & (empty_rank < need_pad)
      )
      active_mask |= pad_row[:, None] & first_col

  num_active_blocks = active_mask.flatten().sum(keepdims=True)
  active_indices = jnp.argwhere(
      active_mask, size=active_mask.size, fill_value=-1
  )
  active_rows = active_indices[:, 0].astype(np.int32)
  active_cols = active_indices[:, 1].astype(np.int32)

  block_mask = block_mask[active_rows, active_cols]
  mask_next = block_ids.at[active_rows, active_cols].get(
      wrap_negative_indices=False
  )
  mask_next = jnp.where(block_mask == 1, mask_next, 0)

  # Mask out the blocks that aren't active.
  mask = (jnp.arange(block_mask.size) < num_active_blocks).astype(np.int32)
  block_mask = block_mask * mask

  # Collapsing because the block ids are linearized.
  mask_blocks = lax.collapse(mask_blocks, 0, 2)

  def _downcast(array: jax.Array, max_value: int) -> jax.Array:
    if array.size == 0:
      return array

    if array.dtype != np.int32:
      raise ValueError(f'Expected int32 input, but got {array.dtype}.')

    if max_value <= np.iinfo(np.int8).max:
      return array.astype(np.int8)
    elif max_value <= np.iinfo(np.int16).max:
      return array.astype(np.int16)
    else:
      return array.astype(np.int32)

  if downcast_smem_data:
    block_mask = block_mask.astype(np.int8)  # values are in the range [0, 1, 2]
    mask_next = _downcast(mask_next, q_blocks_count * kv_blocks_count)

  return MaskInfo(
      mask_next=mask_next,
      active_rows=active_rows,
      active_cols=active_cols,
      block_mask=block_mask,
      num_active_blocks=num_active_blocks,
      partial_mask_blocks=mask_blocks,
      q_sequence=None,
  )


# When used in a transformer network with multiple layers, the SplashAttention
# kernel is created several times with the same mask. Cache MaskInfo to avoid
# blowing up compile times. Ideally the size of the cache should be determined
# by the client.
@functools.lru_cache(maxsize=12)
def _process_mask(
    mask: mask_lib.Mask,  # [q_seq_len, kv_seq_len]
    block_shape: tuple[int, int],
    is_dkv: bool,
    *,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
    q_seq_shards: int = 1,
    kv_seq_shards: int = 1,
    return_dynamic_grid: bool = True,
    omit_empty_dkv_rows: bool = False,
) -> tuple[MaskInfo, MaskCallable | None]:
  """Transform a dense mask into a sparse representation.

  The number Q sequence shards are needed to create a MaskInfo
  object that is partitionable (with shard_map) along that dimension.
  Args:
    mask: Dense mask to process.
    block_shape: Shape of the Pallas grid block.
    is_dkv: True if we are processing the dKV mask
    downcast_smem_data: If True, downcast the SMEM data of MaskInfo to a data
      type smaller if possible.
    q_seq_shards: Number of Q sequence shards of the mesh in which the kernel is
      launched.
    omit_empty_dkv_rows: If True, omit completely masked-out KV rows in the dKV
      dynamic grid instead of scheduling dummy visits to initialize dk/dv.

  Returns:
    `MaskInfo`, a sparse representation of the dense mask.
    `MaskCallable`: a callable that, given Q and KV indices, returns
      the value of the mask at those coordinates.

  Raises:
    ValueError: if the input mask is invalid or the block sizes are not
    compatible with the mask sizes.
  """

  if len(mask.shape) != 2:
    raise ValueError(f'Expected a 2-dim mask, instead got: {mask.shape=}')

  q_seq_len, kv_seq_len = mask.shape
  q_block_size, kv_block_size = block_shape
  q_blocks_count, q_mod = divmod(q_seq_len, q_block_size)
  kv_blocks_count, kv_mod = divmod(kv_seq_len, kv_block_size)

  if q_mod != 0:
    raise ValueError(f'{q_block_size=} should divide {q_seq_len=}.')
  if kv_mod != 0:
    raise ValueError(f'{kv_block_size=} should divide {kv_seq_len=}.')

  q_seq_len_per_shard, mod = divmod(q_seq_len, q_seq_shards)
  if mod != 0:
    raise ValueError(f'{q_seq_shards=} should divide {q_seq_len=}.')

  q_blocks_per_shard, mod = divmod(q_seq_len_per_shard, q_block_size)
  if mod != 0:
    raise ValueError(f'{q_block_size=} should divide {q_seq_len_per_shard=}.')

  kv_seq_len_per_shard, mod = divmod(kv_seq_len, kv_seq_shards)
  if mod != 0:
    raise ValueError(f'{kv_seq_shards=} should divide {kv_seq_len=}.')

  kv_blocks_per_shard, mod = divmod(kv_seq_len_per_shard, kv_block_size)
  if mod != 0:
    raise ValueError(f'{kv_block_size=} should divide {kv_seq_len_per_shard=}.')

  # TODO: checking the validity of the masks is slow for large masks.
  # Disable it for now, reevaluate in the future.

  # The mask object either define q_sequence and mask_function or none of
  # them.
  assert hasattr(mask, 'q_sequence') == hasattr(mask, 'mask_function')

  # If the mask object defines a q_sequence and a mask_function, then make use
  # of these in the kernel rather. This is preferable over loading the mask
  # from memory. When using a mask_function, then mask_next and
  # partial_mask_blocks are left undefined and not used in the kernel.
  if hasattr(mask, 'q_sequence') and hasattr(mask, 'mask_function'):
    q_sequence = mask.q_sequence
    mask_function = mask.mask_function
  else:
    q_sequence = mask_function = None

  # Identify the partial mask blocks and the value of the block mask for each
  # block.
  # Partial mask blocks are uniquified. When partitioning, all partial mask
  # blocks are replicated across shards.
  blocked_shape = (q_blocks_count, kv_blocks_count)
  state_grid = _classify_mask_blocks(
      mask, q_blocks_count, kv_blocks_count, q_block_size, kv_block_size
  )
  partial_id_grid = np.full(blocked_shape, -1, dtype=np.int32)

  # Partition the dense mask into blocks and categorize them:
  # 0 = Empty, 1 = Partial (mixed 0s and 1s), 2 = Full (all 1s).
  # Partial blocks are deduplicated and stored in unique_chunks to save memory.
  if mask_function is not None:
    for q_idx, kv_idx in np.argwhere(state_grid == -1):
      q_idx, kv_idx = int(q_idx), int(kv_idx)
      chunk = mask[(
          slice(q_idx * q_block_size, (q_idx + 1) * q_block_size),
          slice(kv_idx * kv_block_size, (kv_idx + 1) * kv_block_size),
      )]
      if chunk.any():
        state_grid[q_idx, kv_idx] = 2 if chunk.all() else 1
      else:
        state_grid[q_idx, kv_idx] = 0
    partial_mask_blocks = None
  else:
    partial_blocks_map = collections.defaultdict(
        lambda: len(partial_blocks_map)
    )
    unique_chunks = []
    for q_idx, kv_idx in np.argwhere((state_grid == -1) | (state_grid == 1)):
      q_idx, kv_idx = int(q_idx), int(kv_idx)
      chunk = mask[(
          slice(q_idx * q_block_size, (q_idx + 1) * q_block_size),
          slice(kv_idx * kv_block_size, (kv_idx + 1) * kv_block_size),
      )]
      if state_grid[q_idx, kv_idx] == -1:
        if not chunk.any():
          state_grid[q_idx, kv_idx] = 0
          continue
        if chunk.all():
          state_grid[q_idx, kv_idx] = 2
          continue
        state_grid[q_idx, kv_idx] = 1
      chunk_id = partial_blocks_map[_HashableNDArray(chunk)]
      partial_id_grid[q_idx, kv_idx] = chunk_id
      if chunk_id == len(unique_chunks):
        unique_chunks.append(chunk)

    if unique_chunks:
      partial_mask_blocks = np.stack(unique_chunks).astype(
          partial_mask_blocks_dtype
      )
      if is_dkv:
        partial_mask_blocks = partial_mask_blocks.mT
    else:
      partial_mask_blocks = None

  full_mask = (state_grid == 2).all()
  if full_mask:
    return (
        MaskInfo(
            mask_next=None,
            active_rows=None,
            active_cols=None,
            block_mask=None,
            num_active_blocks=None,
            partial_mask_blocks=None,
            q_sequence=None,
        ),
        None,
    )

  need_mask_next = mask_function is None and partial_mask_blocks is not None

  # Work on a fraction of the mask at the time to compute the mask. This is
  # needed to compute the correct data indices, which are relative to the
  # current slice of the mask.
  all_shards_metadata = []
  for q_shard_idx in range(q_seq_shards):
    for kv_shard_idx in range(kv_seq_shards):
      q_slice = slice(
          q_shard_idx * q_blocks_per_shard,
          (q_shard_idx + 1) * q_blocks_per_shard,
      )
      kv_slice = slice(
          kv_shard_idx * kv_blocks_per_shard,
          (kv_shard_idx + 1) * kv_blocks_per_shard,
      )
      metadata = _generate_shard_metadata(
          state_grid[q_slice, kv_slice],
          partial_id_grid[q_slice, kv_slice],
          is_dkv,
          return_dynamic_grid,
          compute_mask_next=need_mask_next,
          omit_empty_dkv_rows=omit_empty_dkv_rows,
      )
      all_shards_metadata.append(metadata)

  (
      active_rows_slices,
      active_cols_slices,
      mask_next_slices,
      block_mask_slices,
      num_active_blocks,
  ) = zip(*all_shards_metadata)

  if return_dynamic_grid:
    # Pad each slice to the largest number of active blocks in any shard,
    # keeping >= 1 slot so Mosaic TPU scalar-prefetch operands are never
    # 0-sized when every shard has 0 active blocks.
    max_size = max(max(num_active_blocks), 1)
    pad_slice = lambda arr: np.pad(
        arr, (0, max_size - arr.shape[0]), mode='constant', constant_values=-1
    )
    active_rows_slices = list(map(pad_slice, active_rows_slices))
    active_cols_slices = list(map(pad_slice, active_cols_slices))
    if need_mask_next:
      mask_next_slices = list(map(pad_slice, mask_next_slices))
    block_mask_slices = list(map(pad_slice, block_mask_slices))

    # Concatenate the sequence shards.
    active_rows = np.concatenate(active_rows_slices, axis=0)
    active_cols = np.concatenate(active_cols_slices, axis=0)
    num_active_blocks = np.array(num_active_blocks, dtype=np.int32)

    if downcast_smem_data:
      active_rows = _downcast_to_small_type(active_rows)
      active_cols = _downcast_to_small_type(active_cols)
  else:
    active_rows = active_cols = num_active_blocks = None

  block_mask = np.concatenate(block_mask_slices, axis=0)
  if downcast_smem_data:
    block_mask = _downcast_to_small_type(block_mask)

  if need_mask_next:
    mask_next = np.concatenate(mask_next_slices, axis=0)
    if downcast_smem_data:
      mask_next = _downcast_to_small_type(mask_next)
  else:
    mask_next = None

  assert (mask_function is not None) == (q_sequence is not None)
  # When the mask can be computed inside the kernel with a mask_function,
  # there is no need to load it from memory. So mask_next and
  # partial_mask_blocks are unused.
  return (
      MaskInfo(
          mask_next=mask_next,
          active_rows=active_rows,
          active_cols=active_cols,
          block_mask=block_mask,
          num_active_blocks=num_active_blocks,
          partial_mask_blocks=partial_mask_blocks,
          q_sequence=q_sequence,
      ),
      mask_function,
  )


process_mask = functools.partial(_process_mask, is_dkv=False)
process_mask_dkv = functools.partial(_process_mask, is_dkv=True)

process_dynamic_mask = functools.partial(_process_dynamic_mask, is_dkv=False)
process_dynamic_mask_dkv = functools.partial(_process_dynamic_mask, is_dkv=True)
