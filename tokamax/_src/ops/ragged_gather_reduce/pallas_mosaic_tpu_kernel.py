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
"""Destination-major SparseCore Pallas/Mosaic kernel for Ragged Gather Reduce.

Ported from vllm-torchtpu's `ragged_gather_reduce_v3`.

Each SparseCore vector subcore owns a column slice of the hidden dimension and
a contiguous range of 64-token destination blocks. Per block, the wrapper
compacts the valid routes to the front (keeping the routes of each token
adjacent), and the kernel gathers every valid route's row slice exactly once,
scatter-adds the weighted rows into a float32 VMEM accumulator, and writes the
block back as full, tile-aligned bf16 tiles. Column slices too wide for the
subcore's VMEM are processed in narrower column chunks.
"""

import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

# Destination tokens per vector op; must equal the SparseCore lane count.
TOKEN_SUBCHUNK = 16
NUM_TOKEN_SUBCHUNKS = 4
# Destination tokens accumulated per pipeline step.
TOKEN_BLOCK = TOKEN_SUBCHUNK * NUM_TOKEN_SUBCHUNKS
# Columns each unrolled inner column-loop iteration processes.
_COL_UNROLL_FACTOR = 4
_COL_UNROLL_STEP = _COL_UNROLL_FACTOR * TOKEN_SUBCHUNK
# A route's metadata word packs `(source_row >> 1)` in bits `[0, 18]`,
# `(~source_row & 1)` in bit `19`, and destination token in bits `[20, 25]`.
ROUTE_INDEX_BITS = 20
ROUTE_PARITY_BIT = ROUTE_INDEX_BITS - 1
ROUTE_GATHER_INDEX_MASK = (1 << ROUTE_PARITY_BIT) - 1
ROUTE_SHIFT_OFFSET = ROUTE_PARITY_BIT - 4
# Most rows of `x` the route metadata can address.
MAX_SOURCE_ROWS = 1 << ROUTE_INDEX_BITS


def default_num_column_partitions(
    hidden_size: int, num_cores: int, num_lanes: int
) -> int:
  """Upstream heuristic for the number of hidden-dimension partitions.

  Args:
    hidden_size: Width of `x`.
    num_cores: Total number of SparseCore vector subcores.
    num_lanes: TensorCore lane count; columns are split in multiples of it.

  Returns:
    The number of column partitions, a power of two dividing `num_cores`.
  """
  preferred_num_stages = 4
  num_column_partitions = 1
  while (
      num_cores % (num_column_partitions * 2) == 0
      and hidden_size % (num_lanes * num_column_partitions * 2) == 0
      and hidden_size // (num_column_partitions * 2 * num_lanes)
      >= preferred_num_stages
  ):
    num_column_partitions *= 2
  # Destination-major accumulation keeps a dense FP32 token block in VMEM.
  # For columns up to 1024, using one fewer column partition amortizes the
  # per-block metadata, clear, and output-DMA overhead while still leaving
  # enough room for the double-buffered indirect gather. Wider columns stay
  # with the conservative partitioning selected above.
  if num_column_partitions >= 2 and hidden_size <= 1024 * (
      num_column_partitions // 2
  ):
    num_column_partitions //= 2
  return num_column_partitions


def num_sparse_cores(tpu_info: Any) -> int:
  """Total number of SparseCore vector subcores on the chip."""
  sc_info = tpu_info.sparse_core
  return sc_info.num_cores * sc_info.num_subcores


def partition_counts(
    hidden_size: int,
    tpu_info: Any,
    num_column_partitions: int | None = None,
) -> tuple[int, int]:
  """Column and row partition counts of the SparseCore subcores for a width."""
  num_cores = num_sparse_cores(tpu_info)
  if num_column_partitions is None:
    num_column_partitions = default_num_column_partitions(
        hidden_size, num_cores, tpu_info.num_lanes
    )
  return num_column_partitions, num_cores // num_column_partitions


def token_block_alignment(
    hidden_size: int,
    tpu_info: Any,
    num_column_partitions: int | None = None,
) -> int:
  """Destination-token granularity: one 64-token block per row partition."""
  _, num_row_partitions = partition_counts(
      hidden_size, tpu_info, num_column_partitions
  )
  return num_row_partitions * TOKEN_BLOCK


def is_valid_num_column_partitions(
    num_column_partitions: int, hidden_size: int, tpu_info: Any
) -> bool:
  """Whether the kernel can split `hidden_size` into that many partitions."""
  return (
      num_column_partitions > 0
      and num_sparse_cores(tpu_info) % num_column_partitions == 0
      and hidden_size % (num_column_partitions * tpu_info.num_lanes) == 0
  )


def subcore_vmem_bytes(
    col_chunk_size: int, reduce_group_size: int, tpu_info: Any
) -> int:
  """Upper bound on the VMEM one vector subcore allocates for the kernel.

  The SparseCore subcores' VMEM is carved out of the SparseCore's shared
  memory, which every subcore allocates the same buffers from, so the kernel
  only fits if this is at most `tpu_info.sparse_core.vmem_capacity_bytes`.

  Args:
    col_chunk_size: Width of the column chunk the buffers hold.
    reduce_group_size: Routes per destination token.
    tpu_info: The TPU info.

  Returns:
    The bytes of the 32-bit scratch and pipeline buffers.
  """
  tile_words = tpu_info.num_sublanes * tpu_info.num_lanes
  round_up_to_tiles = lambda words: pl.cdiv(words, tile_words) * tile_words
  words = (
      # Float32 accumulator of one destination block.
      TOKEN_BLOCK * col_chunk_size
      # Two native bf16 output tiles of 16 rows (two bf16 values per word).
      + 2 * (TOKEN_SUBCHUNK // 2) * col_chunk_size
      # Double-buffered indirect gather of 16 int32 row pairs.
      + 2 * TOKEN_SUBCHUNK * col_chunk_size
      # Double-buffered route metadata, weights and counts of one block;
      # rounded up to whole tiles to bound their padding.
      + 2
      * (
          2 * round_up_to_tiles(TOKEN_BLOCK * reduce_group_size)
          + round_up_to_tiles(TOKEN_SUBCHUNK)
      )
  )
  return 4 * words


def select_col_chunk_size(
    col_size: int, reduce_group_size: int, tpu_info: Any
) -> int | None:
  """Widest column chunk of a `col_size` column slice that fits subcore VMEM.

  Args:
    col_size: Width of a subcore's column slice, a multiple of the TensorCore
      lane count.
    reduce_group_size: Routes per destination token.
    tpu_info: The TPU info.

  Returns:
    The widest divisor of `col_size` that is a multiple of the TensorCore lane
    count and whose buffers fit `tpu_info.sparse_core.vmem_capacity_bytes`, or
    `None` if there is none.
  """
  num_lanes = tpu_info.num_lanes
  vmem_capacity_bytes = tpu_info.sparse_core.vmem_capacity_bytes
  for num_col_chunks in range(1, col_size // num_lanes + 1):
    chunk_size, remainder = divmod(col_size, num_col_chunks)
    if (
        not remainder
        and chunk_size % num_lanes == 0
        and subcore_vmem_bytes(chunk_size, reduce_group_size, tpu_info)
        <= vmem_capacity_bytes
    ):
      return chunk_size
  return None


def get_unsupported_reason(
    num_rows: int,
    hidden_size: int,
    dtype: jax.typing.DTypeLike,
    reduce_group_size: int,
) -> str | None:
  """Returns why the kernel cannot run on `x`, or `None` if it can."""
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  if sc_info is None:
    return "SparseCore is not available."
  if sc_info.num_lanes != TOKEN_SUBCHUNK:
    return (
        f"Expected {TOKEN_SUBCHUNK} SparseCore lanes, got {sc_info.num_lanes}."
    )
  if dtype != jnp.bfloat16:
    return f"Only bfloat16 is supported, got {dtype}."
  if hidden_size % tpu_info.num_lanes:
    return (
        f"hidden_size ({hidden_size}) must be a multiple of"
        f" {tpu_info.num_lanes}."
    )
  # Rows are padded to an even count; see `ragged_gather_reduce`.
  if num_rows + num_rows % 2 > MAX_SOURCE_ROWS:
    return f"At most {MAX_SOURCE_ROWS} rows are supported, got {num_rows}."
  # The narrowest column chunk fits unless the per-block route metadata, which
  # scales with `reduce_group_size`, does not.
  if (
      select_col_chunk_size(tpu_info.num_lanes, reduce_group_size, tpu_info)
      is None
  ):
    return (
        f"reduce_group_size ({reduce_group_size}) is too large for the route"
        " metadata to fit SparseCore VMEM."
    )
  return None


def _tree_sum(vals):
  """Sums a list of vectors pairwise, as a balanced tree."""
  while len(vals) > 1:
    pairs = [a + b for a, b in zip(vals[::2], vals[1::2])]
    vals = pairs + vals[2 * len(pairs) :]
  return vals[0]


def _make_feature_indices(col_offset):
  # TODO: Switch to
  # `col_offset + jnp.arange(_COL_UNROLL_STEP, dtype=jnp.int32)`;
  # workaround for JAX <= 0.12.1 rejecting multi-vreg SC iota.
  base = col_offset + jnp.arange(TOKEN_SUBCHUNK, dtype=jnp.int32)
  slices = [
      (base + sub)[None, :]
      for sub in range(0, _COL_UNROLL_STEP, TOKEN_SUBCHUNK)
  ]
  return jnp.concatenate(slices, axis=0).reshape((_COL_UNROLL_STEP,))


def main_kernel(
    x_hbm_ref: Any,
    route_metadata_hbm_ref: Any,
    route_weights_hbm_ref: Any,
    route_counts_hbm_ref: Any,
    out_hbm_ref: Any,
    accum_vmem_ref: Any,
    out_tile_vmem_ref: Any,
    sem_ref: Any,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_column_partitions: int,
    num_col_chunks: int,
    blocks_per_row_partition: int,
    reduce_group_size: int,
):
  """Reduces `blocks_per_row_partition` destination blocks on one subcore.

  The subcore's column slice is reduced in `num_col_chunks` column chunks as
  wide as the accumulator.
  """
  sc_info = pltpu.get_tpu_info().sparse_core
  assert sc_info is not None
  assert sc_info.num_lanes == TOKEN_SUBCHUNK

  core_id = jax.lax.axis_index((core_axis_name, subcore_axis_name))
  row_partition_id = core_id // num_column_partitions
  col_partition_id = core_id % num_column_partitions
  col_chunk_size = accum_vmem_ref.shape[-1]
  assert col_chunk_size % _COL_UNROLL_STEP == 0
  col_start = col_partition_id * num_col_chunks * col_chunk_size
  metadata_block_size = reduce_group_size * TOKEN_BLOCK
  # bf16 rows 2r and 2r + 1 are the low and high halves of int32 row r.
  x_32b_hbm_ref = x_hbm_ref.bitcast(jnp.int32)

  def metadata_block_index(block_id):
    return (row_partition_id * blocks_per_row_partition + block_id,)

  @functools.partial(
      pltpu.emit_pipeline,
      grid=(blocks_per_row_partition,),
      in_specs=(
          pl.BlockSpec((metadata_block_size,), metadata_block_index),
          pl.BlockSpec((metadata_block_size,), metadata_block_index),
          pl.BlockSpec((TOKEN_SUBCHUNK,), metadata_block_index),
      ),
      out_specs=(),
      _explicit_indices=True,
  )
  def token_block_pipeline(
      outer_step,
      route_metadata_ref,
      route_weights_ref,
      route_counts_ref,
      output_sem_ref,
  ):
    block_id = outer_step.index[0]
    global_block_id = row_partition_id * blocks_per_row_partition + block_id
    # `_route_metadata` negates the count of two-route blocks whose adjacent
    # route pairs do not share a destination.
    raw_route_count = route_counts_ref[...][0]
    valid_route_count = jnp.abs(raw_route_count)
    # A block is "dense" (`dense_routes`) when all `TOKEN_BLOCK * G` routes
    # (`G = reduce_group_size`) are valid with no masked gaps, so routes sit
    # contiguously in token order and each token can be reduced in registers and
    # stored directly without zeroing the accumulator or scatter-adding.
    # `route_pipeline` loads `TOKEN_SUBCHUNK` (16) routes per chunk, so
    # `can_be_dense` checks that `G` divides 16: each chunk then holds an exact
    # whole number of tokens (`16 // G`) without splitting a token across chunk
    # boundaries (e.g., for `G = 3`, routes 0..14 cover tokens 0..4 while route
    # 15 is only the first route of token 5).
    can_be_dense = TOKEN_SUBCHUNK % reduce_group_size == 0
    dense_routes = valid_route_count == reduce_group_size * TOKEN_BLOCK
    # Pair-add scatter fast path: `_route_metadata` leaves the block count at
    # `+2 * TOKEN_BLOCK` only when adjacent route pairs share a destination
    # (else negating it). Only needed for `reduce_group_size > 2`: for `1`
    # it's unreachable, and for `2` it means all routes are valid
    # (`dense_routes`).
    can_be_fixed_two = reduce_group_size > 2
    fixed_two_routes = raw_route_count == 2 * TOKEN_BLOCK
    num_route_chunks = pl.cdiv(valid_route_count, TOKEN_SUBCHUNK)

    def dma_output_tiles(chunk_start, pack_fn=None):
      # Write four complete, tile-aligned 16-row output tiles.
      for token_subchunk_pair in range(NUM_TOKEN_SUBCHUNKS // 2):
        copies = []
        for output_buffer in range(2):
          token_subchunk = token_subchunk_pair * 2 + output_buffer
          if pack_fn is not None:
            pack_fn(output_buffer, token_subchunk * TOKEN_SUBCHUNK)
          output_row = pl.multiple_of(
              global_block_id * TOKEN_BLOCK + token_subchunk * TOKEN_SUBCHUNK,
              TOKEN_SUBCHUNK,
          )
          copy = pltpu.make_async_copy(
              out_tile_vmem_ref.at[output_buffer],
              out_hbm_ref.at[
                  pl.ds(output_row, TOKEN_SUBCHUNK),
                  pl.ds(chunk_start, col_chunk_size),
              ],
              output_sem_ref.at[output_buffer],
          )
          copy.start()
          copies.append(copy)
        for copy in copies:
          copy.wait()

    def reduce_col_chunk(col_chunk_id):
      chunk_start = col_start + col_chunk_id * col_chunk_size

      # Scatter-add reads the accumulator, so zero the dense block first; this
      # also supplies zeros for tokens with no local route.
      def zero_column(col_offset):
        col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
        zero = jnp.zeros((TOKEN_SUBCHUNK,), jnp.float32)
        for token_row in range(TOKEN_BLOCK):
          accum_vmem_ref[token_row, col_slice] = zero

      def route_indices_slice(route_chunk):
        start = route_chunk * TOKEN_SUBCHUNK
        metadata = route_metadata_ref[pl.ds(start, TOKEN_SUBCHUNK)]
        return jnp.bitwise_and(metadata, ROUTE_GATHER_INDEX_MASK)

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(num_route_chunks,),
          in_specs=pl.BlockSpec(
              (pl.Indirect(TOKEN_SUBCHUNK), col_chunk_size),
              lambda route_chunk: (
                  route_indices_slice(route_chunk),
                  col_partition_id * num_col_chunks + col_chunk_id,
              ),
          ),
          out_specs=(),
          _explicit_indices=True,
      )
      def route_pipeline(inner_step, gather_ref):
        route_chunk = inner_step.index[0]
        metadata_start = route_chunk * TOKEN_SUBCHUNK
        metadata_slice = pl.ds(metadata_start, TOKEN_SUBCHUNK)
        route_metadata = route_metadata_ref[metadata_slice]
        route_shifts = jnp.bitwise_and(
            jnp.bitwise_right_shift(route_metadata, ROUTE_SHIFT_OFFSET), 16
        )
        route_weights = route_weights_ref[metadata_slice]

        def weighted_route(route_idx, col_slice):
          # Moves the route's bf16 half of the gathered int32 word into the
          # high bits, which makes it a float32 of the same value.
          value_i32 = gather_ref[route_idx, col_slice]
          shifted = jnp.bitwise_and(
              jnp.left_shift(value_i32, route_shifts[route_idx]),
              jnp.int32(-65536),  # 0xFFFF0000
          )
          value_f32 = jax.lax.bitcast_convert_type(shifted, jnp.float32)
          return value_f32 * route_weights[route_idx]

        # Dense blocks have all `TOKEN_BLOCK * reduce_group_size` routes valid,
        # and `_route_metadata`'s stable sort keeps them in token order, so
        # route `r` belongs to token `r // reduce_group_size`. Because
        # `can_be_dense` ensures `reduce_group_size` divides `TOKEN_SUBCHUNK`,
        # each chunk holds `tokens_per_chunk` complete tokens and overwrites
        # each of the `TOKEN_BLOCK` accumulator rows exactly once (no zeroing or
        # cross-chunk accumulation needed).
        def dense_column_loop(col_offset):
          # Keep 4x16 slicing here; a single 64-wide slice produces a worse
          # schedule.
          col_slices = [
              pl.ds(col_offset + sub, TOKEN_SUBCHUNK)
              for sub in range(0, _COL_UNROLL_STEP, TOKEN_SUBCHUNK)
          ]
          tokens_per_chunk = TOKEN_SUBCHUNK // reduce_group_size
          tokens_per_batch = max(1, 4 // reduce_group_size)
          # Sum at most 8 routes at a time to limit vector register pressure.
          group = min(reduce_group_size, 8)
          for batch_start in range(0, tokens_per_chunk, tokens_per_batch):
            token_batch = range(batch_start, batch_start + tokens_per_batch)
            slice_sums = [[None] * tokens_per_batch for _ in col_slices]
            for group_start in range(0, reduce_group_size, group):
              for token_sums, col_slice in zip(slice_sums, col_slices):
                for i, t in enumerate(token_batch):
                  route_start = t * reduce_group_size + group_start
                  part = _tree_sum([
                      weighted_route(route_idx, col_slice)
                      for route_idx in range(route_start, route_start + group)
                  ])
                  token_sums[i] = (
                      part if group_start == 0 else token_sums[i] + part
                  )
            for col_slice, token_sums in zip(col_slices, slice_sums):
              for t, token_sum in zip(token_batch, token_sums):
                token_row = route_chunk * tokens_per_chunk + t
                accum_vmem_ref[token_row, col_slice] = token_sum

        def run_non_dense_path():
          route_destinations = jnp.bitwise_right_shift(
              route_metadata, ROUTE_INDEX_BITS
          )

          def fixed_two_route_column_loop(col_offset):
            col_slice = pl.ds(col_offset, _COL_UNROLL_STEP)
            feature_indices = _make_feature_indices(col_offset)
            route_batch_size = 8
            # pyformat: disable
            # pylint: disable=line-too-long
            for route_batch_start in range(0, TOKEN_SUBCHUNK, route_batch_size):
              batch_routes = range(route_batch_start, route_batch_start + route_batch_size)
              # pylint: enable=line-too-long
              # pyformat: enable
              weighted_values = [
                  weighted_route(route_idx, col_slice)
                  for route_idx in batch_routes
              ]
              # Routes 2i and 2i + 1 share a destination: add them before the
              # scatter.
              for pair in range(0, route_batch_size, 2):
                destination_indices = jnp.full_like(
                    feature_indices,
                    route_destinations[route_batch_start + pair],
                )
                plsc.addupdate_scatter(
                    accum_vmem_ref,
                    (destination_indices, feature_indices),
                    weighted_values[pair] + weighted_values[pair + 1],
                )

          def generic_column_loop(col_offset, *, masked: bool):
            col_slice = pl.ds(col_offset, _COL_UNROLL_STEP)
            feature_indices = _make_feature_indices(col_offset)
            route_batch_size = 4
            # pyformat: disable
            # pylint: disable=line-too-long
            for route_batch_start in range(0, TOKEN_SUBCHUNK, route_batch_size):
              batch_routes = range(route_batch_start, route_batch_start + route_batch_size)
              # pylint: enable=line-too-long
              # pyformat: enable
              if masked:
                scatter_masks = [
                    jnp.broadcast_to(
                        metadata_start + route_idx < valid_route_count,
                        (_COL_UNROLL_STEP,),
                    )
                    for route_idx in batch_routes
                ]
              else:
                scatter_masks = [None] * route_batch_size
              weighted_values = [
                  weighted_route(route_idx, col_slice)
                  for route_idx in batch_routes
              ]
              for route_idx, weighted_value, scatter_mask in zip(
                  batch_routes, weighted_values, scatter_masks
              ):
                destination_indices = jnp.full_like(
                    feature_indices, route_destinations[route_idx]
                )
                plsc.addupdate_scatter(
                    accum_vmem_ref,
                    (destination_indices, feature_indices),
                    weighted_value,
                    mask=scatter_mask,
                )

          def run_generic_path():
            is_full_chunk = (
                metadata_start + TOKEN_SUBCHUNK <= valid_route_count
            )

            @pl.when(is_full_chunk)
            def _run_unmasked_generic_path():
              plsc.parallel_loop(0, col_chunk_size, step=_COL_UNROLL_STEP)(
                  functools.partial(generic_column_loop, masked=False)
              )

            @pl.when(jnp.logical_not(is_full_chunk))
            def _run_masked_generic_path():
              plsc.parallel_loop(0, col_chunk_size, step=_COL_UNROLL_STEP)(
                  functools.partial(generic_column_loop, masked=True)
              )

          if can_be_fixed_two:

            @pl.when(fixed_two_routes)
            def _run_fixed_two_route_path():
              plsc.parallel_loop(0, col_chunk_size, step=_COL_UNROLL_STEP)(
                  fixed_two_route_column_loop
              )

            @pl.when(jnp.logical_not(fixed_two_routes))
            def _run_generic():
              run_generic_path()

          else:
            run_generic_path()

        if can_be_dense:

          @pl.when(dense_routes)
          def _run_dense_path():
            plsc.parallel_loop(0, col_chunk_size, step=_COL_UNROLL_STEP)(
                dense_column_loop
            )

          @pl.when(jnp.logical_not(dense_routes))
          def _run_non_dense():
            run_non_dense_path()

        else:
          run_non_dense_path()

      if can_be_dense:

        @pl.when(jnp.logical_not(dense_routes))
        def _zero_accum():
          plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(
              zero_column
          )

      else:
        plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(zero_column)
      route_pipeline(x_32b_hbm_ref)

      def pack_tile(output_buffer, accum_row_start):
        def cast_column(col_offset):
          col_slice = pl.ds(col_offset, _COL_UNROLL_STEP)
          out_tile_vmem_ref[output_buffer, :, col_slice] = accum_vmem_ref[
              pl.ds(accum_row_start, TOKEN_SUBCHUNK), col_slice
          ].astype(jnp.bfloat16)

        plsc.parallel_loop(0, col_chunk_size, step=_COL_UNROLL_STEP)(
            cast_column
        )

      dma_output_tiles(chunk_start, pack_fn=pack_tile)

    def zero_empty_chunk(col_chunk_id):
      dma_output_tiles(col_start + col_chunk_id * col_chunk_size)

    def run_chunks(chunk_fn):
      if num_col_chunks == 1:
        chunk_fn(0)
      else:
        # Column chunks reuse the accumulator and output tiles; the output DMAs
        # of a chunk complete before the next chunk clears the accumulator.
        jax.lax.fori_loop(
            0,
            num_col_chunks,
            lambda col_chunk_id, _: chunk_fn(col_chunk_id),
            None,
        )

    @pl.when(valid_route_count > 0)
    def _run_nonempty_block():
      run_chunks(reduce_col_chunk)

    @pl.when(valid_route_count == 0)
    def _run_empty_block():
      def zero_out_tile(col_offset):
        col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
        zero = jnp.zeros((TOKEN_SUBCHUNK, TOKEN_SUBCHUNK), jnp.bfloat16)
        for output_buffer in range(2):
          out_tile_vmem_ref[output_buffer, :, col_slice] = zero

      plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(zero_out_tile)
      run_chunks(zero_empty_chunk)

  token_block_pipeline(
      route_metadata_hbm_ref,
      route_weights_hbm_ref,
      route_counts_hbm_ref,
      scratches=(sem_ref,),
  )


def _route_metadata(
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    *,
    num_tokens: int,
    padded_num_tokens: int,
    reduce_group_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Compacts the valid routes of every 64-token destination block.

  Args:
    indices: `(num_tokens * reduce_group_size,)` source row of each route.
    topk_weights: `(num_tokens * reduce_group_size,)` weight of each route.
    valid_rows_mask: `(num_tokens * reduce_group_size,)` bool route validity.
    num_tokens: Number of destination tokens.
    padded_num_tokens: `num_tokens` rounded up to a whole number of blocks per
      row partition. Padding tokens have no valid route.
    reduce_group_size: Routes per destination token.

  Returns:
    `(route_metadata, route_weights, route_counts)`. `route_metadata` and
    `route_weights` hold `TOKEN_BLOCK * reduce_group_size` entries per block,
    valid routes first: int32 words packing `source_row >> 1`, the inverted
    parity bit `~source_row & 1` at `ROUTE_PARITY_BIT` and `destination <<
    ROUTE_INDEX_BITS`, and float32 weights, both zero for invalid routes.
    `route_counts` holds `TOKEN_SUBCHUNK` int32 copies of the number of valid
    routes in each block, negated for two-route blocks whose adjacent route
    pairs do not share a destination.
  """
  num_blocks = padded_num_tokens // TOKEN_BLOCK
  metadata_block_size = TOKEN_BLOCK * reduce_group_size
  # Only sort blocks with real tokens; all-padding tail blocks are zero-padded
  # afterward so small `num_tokens` avoids sorting full partition padding.
  active_blocks = pl.cdiv(num_tokens, TOKEN_BLOCK)
  active_padding = active_blocks * TOKEN_BLOCK - num_tokens

  indices_2d = indices.astype(jnp.int32).reshape(num_tokens, reduce_group_size)
  weights_2d = topk_weights.astype(jnp.float32).reshape(
      num_tokens, reduce_group_size
  )
  valid_2d = valid_rows_mask.reshape(num_tokens, reduce_group_size)
  if active_padding:
    indices_2d = jnp.pad(indices_2d, ((0, active_padding), (0, 0)))
    weights_2d = jnp.pad(weights_2d, ((0, active_padding), (0, 0)))
    valid_2d = jnp.pad(valid_2d, ((0, active_padding), (0, 0)))

  indices_blocks = indices_2d.reshape(active_blocks, metadata_block_size)
  valid_blocks = valid_2d.reshape(active_blocks, metadata_block_size)
  weights_blocks = weights_2d.reshape(active_blocks, metadata_block_size)
  destination_template = jnp.repeat(
      jnp.arange(TOKEN_BLOCK, dtype=jnp.int32), reduce_group_size
  )
  packed_indices = jnp.bitwise_or(
      jnp.bitwise_right_shift(indices_blocks, 1),
      jnp.left_shift(
          jnp.bitwise_and(jnp.bitwise_not(indices_blocks), 1), ROUTE_PARITY_BIT
      ),
  )
  combined_meta = jnp.bitwise_or(
      packed_indices,
      jnp.left_shift(destination_template[None, :], ROUTE_INDEX_BITS),
  )
  # Zero invalid entries before sorting so compacted tails are already zero.
  combined_meta = jnp.where(valid_blocks, combined_meta, 0)
  weights_blocks = jnp.where(valid_blocks, weights_blocks, 0.0)

  # A single stable co-sort keeps routes for each destination adjacent while
  # placing the exact valid prefix first in every active block.
  _, route_metadata_2d, route_weights_2d = jax.lax.sort(
      (~valid_blocks, combined_meta, weights_blocks),
      dimension=1,
      is_stable=True,
      num_keys=1,
  )

  route_counts = jnp.sum(valid_blocks, axis=1, dtype=jnp.int32)
  if metadata_block_size > 2 * TOKEN_BLOCK:
    full_two_route_blocks = route_counts == 2 * TOKEN_BLOCK
    paired_destinations = jnp.bitwise_right_shift(
        route_metadata_2d[:, : 2 * TOKEN_BLOCK], ROUTE_INDEX_BITS
    ).reshape(active_blocks, TOKEN_BLOCK, 2)
    adjacent_pairs = jnp.all(
        paired_destinations[:, :, 0] == paired_destinations[:, :, 1], axis=1
    )
    # Count 128 selects the adjacent-pair fast path in the SC kernel. If a
    # full two-route block does not actually have adjacent equal
    # destinations, report `-2 * TOKEN_BLOCK` instead: the kernel uses the
    # absolute value as the route count, so the block takes the generic path
    # without colliding with genuine 129-route blocks or adding a sentinel
    # route.
    uneven_pairs = jnp.logical_and(
        full_two_route_blocks, jnp.logical_not(adjacent_pairs)
    )
    route_counts = jnp.where(uneven_pairs, -route_counts, route_counts)

  if active_blocks < num_blocks:
    block_padding = num_blocks - active_blocks
    route_metadata_2d = jnp.pad(route_metadata_2d, ((0, block_padding), (0, 0)))
    route_weights_2d = jnp.pad(route_weights_2d, ((0, block_padding), (0, 0)))
    route_counts = jnp.pad(route_counts, (0, block_padding))

  route_metadata = route_metadata_2d.reshape(-1)
  route_weights = route_weights_2d.reshape(-1)
  route_counts = jnp.broadcast_to(
      route_counts[:, None], (num_blocks, TOKEN_SUBCHUNK)
  ).reshape(-1)
  return route_metadata, route_weights, route_counts


@functools.partial(
    jax.jit, static_argnames=("reduce_group_size", "num_column_partitions")
)
def ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    *,
    num_column_partitions: int | None = None,
) -> jax.Array:
  """Destination-major SparseCore Ragged Gather Reduce.

  See `reference.ragged_gather_reduce` for the semantics.

  Args:
    x: `(num_rows, hidden_size)` bf16 expert outputs. `num_rows` is at most
      `MAX_SOURCE_ROWS` and `hidden_size` a multiple of the TensorCore lane
      count.
    indices: `(input_size,)` int32 row of `x` read by each route.
    topk_weights: `(input_size,)` weight of each route.
    valid_rows_mask: `(input_size,)` bool. Routes with a false entry are
      skipped.
    reduce_group_size: Routes summed into one output token. Must divide
      `input_size`.
    num_column_partitions: Number of hidden-dimension slices the SparseCore
      subcores split `x` into; the remaining factor of the subcore count splits
      the destination tokens. Must divide the subcore count, and `hidden_size`
      must be a multiple of it times the TensorCore lane count. Defaults to
      `default_num_column_partitions`.

  Returns:
    `(input_size // reduce_group_size, hidden_size)` bf16, accumulated in
    float32.

  Raises:
    ValueError: If the inputs or `num_column_partitions` are unsupported.
  """
  num_rows, hidden_size = x.shape
  if reason := get_unsupported_reason(
      num_rows, hidden_size, x.dtype, reduce_group_size
  ):
    raise ValueError(reason)
  input_size = indices.size
  if reduce_group_size <= 0 or input_size % reduce_group_size:
    raise ValueError(
        f"{input_size=} must be divisible by a positive {reduce_group_size=}."
    )
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  if num_column_partitions is not None and not is_valid_num_column_partitions(
      num_column_partitions, hidden_size, tpu_info
  ):
    raise ValueError(
        f"num_column_partitions ({num_column_partitions}) must divide the"
        f" SparseCore subcore count ({num_sparse_cores(tpu_info)}) and"
        f" hidden_size ({hidden_size}) must be a multiple of it times"
        f" {tpu_info.num_lanes}."
    )
  num_column_partitions, num_row_partitions = partition_counts(
      hidden_size, tpu_info, num_column_partitions
  )

  # SparseCore row-packing views BF16 as pairs of rows. Fewer than a tile of
  # row pairs are also padded to one: XLA tiles them more narrowly, and the
  # SparseCore compiler cannot gather a single 128-column block of those.
  padded_num_rows = max(num_rows + num_rows % 2, 2 * tpu_info.num_sublanes)
  if padded_num_rows != num_rows:
    x = jnp.pad(x, ((0, padded_num_rows - num_rows), (0, 0)))

  num_tokens = input_size // reduce_group_size
  token_alignment = num_row_partitions * TOKEN_BLOCK
  padded_num_tokens = pl.cdiv(num_tokens, token_alignment) * token_alignment
  route_metadata, route_weights, route_counts = _route_metadata(
      indices,
      topk_weights,
      valid_rows_mask,
      num_tokens=num_tokens,
      padded_num_tokens=padded_num_tokens,
      reduce_group_size=reduce_group_size,
  )

  col_size = hidden_size // num_column_partitions
  # Wide column slices would overflow the SparseCore memory the subcores'
  # VMEM is allocated from, so they are reduced in narrower chunks.
  col_chunk_size = select_col_chunk_size(col_size, reduce_group_size, tpu_info)
  assert col_chunk_size is not None  # Checked by `get_unsupported_reason`.
  blocks_per_row_partition = padded_num_tokens // token_alignment
  vector_mesh = plsc.VectorSubcoreMesh(
      num_cores=sc_info.num_cores,
      num_subcores=sc_info.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  out = pl.kernel(
      functools.partial(
          main_kernel,
          core_axis_name=vector_mesh.core_axis_name,
          subcore_axis_name=vector_mesh.subcore_axis_name,
          num_column_partitions=num_column_partitions,
          num_col_chunks=col_size // col_chunk_size,
          blocks_per_row_partition=blocks_per_row_partition,
          reduce_group_size=reduce_group_size,
      ),
      out_type=jax.ShapeDtypeStruct(
          (padded_num_tokens, hidden_size), jnp.bfloat16
      ),
      scratch_types=(
          # FP32 accumulator of one destination block.
          pltpu.VMEM((TOKEN_BLOCK, col_chunk_size), jnp.float32),
          # Two bf16 output tiles, double-buffered for the DMA.
          pltpu.VMEM((2, TOKEN_SUBCHUNK, col_chunk_size), jnp.bfloat16),
          pltpu.SemaphoreType.DMA((2,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=True,
          needs_layout_passes=True,
      ),
      mesh=vector_mesh,
      name="sc_ragged_gather_reduce",
  )(x, route_metadata, route_weights, route_counts)
  return out[:num_tokens]
