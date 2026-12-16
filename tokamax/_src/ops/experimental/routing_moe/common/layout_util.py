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
"""Functions relevant to layouts. See https://openxla.org/xla/tiled_layout."""

from collections.abc import Sequence
import jax
from jax.experimental import hijax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def get_uint_dtype(itemsize: int) -> jnp.dtype:
  match itemsize:
    case 4:
      return jnp.uint32.dtype
    case 2:
      return jnp.uint16.dtype
    case 1:
      return jnp.uint8.dtype
    case _:
      raise NotImplementedError()


def get_packing(dtype: jnp.dtype) -> int:
  """Returns the number of `dtype` elements packed in one 32-bit word."""
  return 4 // jnp.dtype(dtype).itemsize


def to_compact_shape(
    large_shape: Sequence[int], dtype: jax.typing.DTypeLike, lanes: int = 128
) -> tuple[int, int, int, int]:
  """Returns compact layout shape of a given large layout shape."""
  assert len(large_shape) == 2
  rows, cols = large_shape
  packing = 4 // jnp.dtype(dtype).itemsize
  assert (
      cols % lanes == 0
  ), f"cols ({cols}) must be a multiple of lanes ({lanes})."
  chunk_cols = packing * lanes
  chunks = (cols + chunk_cols - 1) // chunk_cols
  return (rows, chunks, packing, lanes)


def to_large_shape(compact_shape: Sequence[int]) -> tuple[int, int]:
  """Returns large layout shape of a given compact layout shape."""
  assert len(compact_shape) == 4
  rows, chunks, packing, lanes = compact_shape

  return (rows, chunks * packing * lanes)


def to_bank_conflict_aware_stride(
    stride: int, bank_size: int = 32, num_steps: int = 8
) -> int:
  """Returns stride value that will not cause bank conflict."""

  assert num_steps <= bank_size

  def _is_power_of_two(n: int) -> bool:
    return n > 0 and n.bit_count() == 1

  assert _is_power_of_two(bank_size)
  assert _is_power_of_two(num_steps)
  # If the last log(threshold) bits of the stride contains the threshold value,
  # it is guaranteed that there will not be any conflict for num_steps.
  threshold = bank_size // num_steps
  # To check if last log(threshold) bits of the stride contains threshold
  # value, we create bitmask (1 << threshold) - 1 and check against stride. This
  # is equivalent to performing stride % (2 * threshold). If this value is zero,
  # we simply add 1 to ensure the condition is satisfied.
  delta = 0 if stride % (2 * threshold) else 1
  return stride + delta


def load_compact_to_large(
    vmem: hijax.TransformedRef, real_cols: int
) -> jax.Array:
  """Strided load a compact layout VMEM into large layout VREG."""
  dtype = vmem.dtype
  itemsize = dtype.itemsize
  uint_dtype = get_uint_dtype(itemsize)
  stride, packing, lanes = map(int, vmem.shape[1:])
  num_chunks = to_compact_shape((1, real_cols), dtype, lanes=lanes)[1]
  words = vmem.bitcast(jnp.uint32).reshape(-1, lanes)

  chunks = []
  for c in range(num_chunks):
    packed = words[c::stride]
    if packing > 1:
      unpacked_list = []
      for p in range(packing):
        shift = p * (itemsize * 8)
        unpacked_shifted = jnp.bitwise_right_shift(packed, shift)
        # .astype groups "packing" number of elements from second last dim,
        # extracts rightmost "itemsize" bits per 32-bits, and compacts them into
        # the same 32-bits. Because we have already performed right shift, and
        # stride load, it is guaranteed that rightmost "itemsize" bits all came
        # from the same row.
        unpacked_list.append(unpacked_shifted.astype(uint_dtype))
      packed = jnp.concat(unpacked_list, axis=-1)
    chunks.append(pltpu.bitcast(packed, dtype))
  return jnp.concat(chunks, axis=-1)[:, :real_cols]


def store_large_to_compact(vmem: hijax.TransformedRef, vreg: jax.Array) -> None:
  """Strided store a large layout VREG into compact layout VMEM."""
  dtype = vmem.dtype
  is_f32_to_bf16 = vreg.dtype == jnp.float32 and dtype == jnp.bfloat16
  if vreg.dtype != dtype and not is_f32_to_bf16:
    raise NotImplementedError(
        "store_large_to_compact only supports matching dtypes or"
        f" float32 -> bfloat16. Got {vreg.dtype} -> {dtype}."
    )
  itemsize = dtype.itemsize
  uint_dtype = get_uint_dtype(itemsize)
  stride, packing, lanes = map(int, vmem.shape[1:])
  blocks = to_compact_shape(vreg.shape, dtype, lanes=lanes)[1]
  pad_cols = blocks * packing * lanes - vreg.shape[-1]
  vreg = jnp.pad(vreg, ((0, 0), (0, pad_cols)))
  words = vmem.bitcast(jnp.uint32).reshape(-1, lanes)

  for i, chunk in enumerate(jnp.split(vreg, blocks, axis=-1)):
    if is_f32_to_bf16:
      # Pack directly from f32 to avoid an astype + shift + repack round-trip.
      words[i::stride] = pltpu.pack_elementwise(
          jnp.split(chunk, packing, axis=-1), packed_dtype=dtype
      )
    elif packing > 1:
      packed_u32 = pltpu.bitcast(chunk, jnp.uint32)
      for p in range(packing):
        shift = p * (itemsize * 8)
        shifted_u32 = jnp.bitwise_right_shift(packed_u32, shift)
        repacked = pltpu.pack_elementwise(
            jnp.split(shifted_u32, packing, axis=-1),
            packed_dtype=uint_dtype,
        )
        words[i + p * stride :: stride * packing] = repacked
    else:
      words[i::stride] = pltpu.bitcast(chunk, jnp.uint32)


def large_interleave_lane(
    left_vreg: jax.Array, right_vreg: jax.Array, chunk_size: int = 128
) -> jax.Array:
  """Interleaves two arrays along lane dim at zero-cost."""

  assert left_vreg.shape == right_vreg.shape
  num_chunks = left_vreg.shape[-1] // chunk_size
  # Because large layout splits a tensor into group of 8x128, both splitting
  # and concatenating them in groups of 128 column is free.
  lhs_chunks = jnp.split(left_vreg, num_chunks, axis=-1)
  rhs_chunks = jnp.split(right_vreg, num_chunks, axis=-1)
  interleaved = []
  for i in range(num_chunks):
    interleaved += [lhs_chunks[i], rhs_chunks[i]]
  return jnp.concat(interleaved, axis=-1)


def large_deinterleave_lane(
    vreg: jax.Array, lanesize: int = 128
) -> tuple[jax.Array, jax.Array]:
  """Deinterleaves an array along lane dim at zero-cost."""
  num_chunks = vreg.shape[-1] // lanesize

  # Because large layout splits a tensor into group of 8x128, both splitting
  # and concatenating them in groups of 128 column is free.
  chunks = jnp.split(vreg, num_chunks, axis=-1)
  lhs = jnp.concat(chunks[0::2], axis=-1)
  rhs = jnp.concat(chunks[1::2], axis=-1)
  return lhs, rhs


def store_compact_chunk(
    vmem: hijax.TransformedRef, first_row: int, chunk: int, words: jax.Array
) -> None:
  """Stores `[rows, lanes]` u32 words into `chunk` starting at `first_row`.

  Chunk `c` of compact row `r` is u32 word `r * vmem.shape[1] + c`, so one
  strided store fills a chunk across consecutive compact rows.

  Args:
    vmem: Destination compact `[rows, chunks, packing, lanes]` VMEM reference.
    first_row: Index of the first compact row to write.
    chunk: Index of the chunk within each row to write.
    words: Packed `u32[rows, lanes]` words, one row per compact output row.
  """
  lanes, stride = vmem.shape[-1], vmem.shape[1]
  flat = vmem.bitcast(jnp.uint32).reshape(-1, lanes)
  start = first_row * stride + chunk
  flat[start : start + words.shape[0] * stride : stride] = words


def concat_along_lane(vregs: list[jax.Array], lanesize: int = 128) -> jax.Array:
  """Concat list of [rows, 1] along lane dimension."""
  num_blocks = len(vregs)
  rows, cols = vregs[0].shape
  assert cols == 1

  uint_dtype = get_uint_dtype(vregs[0].dtype.itemsize)
  lane_iota = jax.lax.broadcasted_iota(uint_dtype, (rows, lanesize), 1)
  new_chunks = []
  for chunk_start in range(0, num_blocks, lanesize):
    chunk_list = vregs[chunk_start : chunk_start + lanesize]
    new_chunk = jnp.broadcast_to(chunk_list[0], lane_iota.shape)
    for lane, chunk in enumerate(chunk_list[1:], start=1):
      assert chunk.shape == (rows, 1)
      bcast_chunk = jnp.broadcast_to(chunk, lane_iota.shape)
      new_chunk = jnp.where(lane_iota == lane, bcast_chunk, new_chunk)
    new_chunks.append(new_chunk)
  return jnp.concat(new_chunks, axis=-1)


def split_along_lane(
    vreg: jax.Array,
    num_split: int,
    *,
    is_replicated: bool,
    broadcast_size: int,
    lanesize: int,
) -> list[jax.Array]:
  """Splits a lane-packed array into `num_split` arrays along lanes.

  Args:
    vreg: Lane-packed array of shape `[rows, num_chunks * lanesize]`.
    num_split: Number of elements to extract from `vreg`.
    is_replicated: Whether `vreg`'s single scale is already replicated across
      all lanes in its first chunk, skipping cross-lane reduction when
      `broadcast_size >= lanesize`.
    broadcast_size: Target width along axis 1 for each split output.
    lanesize: Hardware lane width.

  Returns:
    List of `num_split` arrays each broadcast to `[rows, broadcast_size]`.
  """
  rows, cols = vreg.shape
  assert cols % lanesize == 0
  assert 0 < num_split <= cols
  assert broadcast_size >= 1

  if is_replicated and broadcast_size >= lanesize:
    assert num_split == 1
    chunk = vreg[:, :lanesize]
    num_chunks = (broadcast_size + lanesize - 1) // lanesize
    return [jnp.concatenate([chunk] * num_chunks, axis=1)[:, :broadcast_size]]

  uint_dtype = get_uint_dtype(vreg.dtype.itemsize)
  lane_iota = jax.lax.broadcasted_iota(uint_dtype, (rows, lanesize), 1)
  zero = jnp.zeros((), dtype=vreg.dtype)
  chunks = jnp.split(vreg, cols // lanesize, axis=-1)
  splits = [
      jnp.sum(
          jnp.where(lane_iota == (b % lanesize), chunks[b // lanesize], zero),
          axis=1,
          keepdims=True,
      )
      for b in range(num_split)
  ]
  if broadcast_size == 1:
    return splits
  return [jnp.broadcast_to(s, (rows, broadcast_size)) for s in splits]

