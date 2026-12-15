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
"""Array-only TPU VREG primitives for the QSA group union Pallas kernel."""

# Dimensions.
#   BQ  queries per group (at most 32)
#   M   total elements per group (`R * 1024`)
#   R   (8, 128) VREG tiles per group, power of two with 1 <= R <= 16
#   S   most trailing span blocks one group can have
#   tg  groups processed in lockstep per kernel step
#   W_tiles  number of (8, 128) output VREG tiles per group

from collections.abc import Sequence
import itertools

import jax
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.group_union import spec
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils

# Every group's flat linear order is `reg * 1024 + sublane * 128 + lane`.
type Vregs = Sequence[jax.Array]
type VregBatch = Sequence[Vregs]


def lanes_2d() -> jax.Array:
  """Returns `(8, 128)` lane indices `0..127`."""
  return lax.broadcasted_iota(
      jnp.int32, (vmem_utils.VREG_SUBLANES, vmem_utils.VREG_LANES), 1
  )


def sublanes_2d() -> jax.Array:
  """Returns `(8, 128)` sublane indices `0..7`."""
  return lax.broadcasted_iota(
      jnp.int32, (vmem_utils.VREG_SUBLANES, vmem_utils.VREG_LANES), 0
  )


def pack_keys(
    blocks: jax.Array, queries: jax.Array, keep: jax.Array
) -> jax.Array:
  """Packs valid `(block, query)` pairs into ascending int32 sort keys."""
  query_shift = jnp.int32(5)
  sentinel = jnp.int32(spec.GroupUnionSpec.SENTINEL_KEY)
  packed = lax.bitwise_or(lax.shift_left(blocks, query_shift), queries)
  return jnp.where(keep, packed, sentinel)


def unpack_keys(keys: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Splits packed sort keys into `(is_valid, blocks, query_bits)`."""
  query_shift = 5
  query_mask = jnp.int32((1 << query_shift) - 1)
  is_valid = keys != jnp.int32(spec.GroupUnionSpec.SENTINEL_KEY)
  blocks = jnp.where(
      is_valid,
      lax.shift_right_logical(keys, jnp.int32(query_shift)),
      jnp.int32(-1),
  )
  query_bits = jnp.where(
      is_valid,
      lax.shift_left(jnp.int32(1), lax.bitwise_and(keys, query_mask)),
      jnp.int32(0),
  )
  return is_valid, blocks, query_bits


def closed_form_span_mask(
    first_pos: jax.Array,
    q_len: jax.Array,
    span_slot: int,
    *,
    compress_ratio: int,
    topk: int,
) -> jax.Array:
  """Computes the scalar int32 open-tail + dense bitmask for one span slot."""
  # Open-tail `[span_slot*cr - rem, (span_slot+1)*cr - 1 - rem)` and dense
  # `[(span_slot+1)*cr - 1 - rem, (topk+1)*cr - 1 - first_pos)` meet at
  # `(span_slot+1)*cr - 1 - rem`, forming one contiguous bit run `[lo, hi)`.
  sentinel = spec.GroupUnionSpec.SENTINEL_KEY
  if (
      span_slot < 0
      or compress_ratio <= 0
      or (span_slot + 1) * compress_ratio > sentinel
      or topk <= 0
  ):
    raise ValueError(
        "Expected span_slot >= 0, 0 < (span_slot + 1) * compress_ratio <="
        f" {sentinel}, and topk > 0, got {span_slot=},"
        f" {compress_ratio=}, {topk=}."
    )
  rem = first_pos % compress_ratio
  lo = jnp.clip(
      jnp.int32(span_slot * compress_ratio) - rem, jnp.int32(0), q_len
  )
  hi_tail = jnp.clip(
      jnp.int32((span_slot + 1) * compress_ratio - 1) - rem,
      jnp.int32(0),
      q_len,
  )
  dense_end = min((topk + 1) * compress_ratio - 1, sentinel)
  hi_dense = jnp.clip(jnp.int32(dense_end) - first_pos, jnp.int32(0), q_len)
  count = jnp.maximum(jnp.maximum(hi_tail, hi_dense) - lo, jnp.int32(0))
  # Clamp shifts into [0, 31] to avoid MLIR shift-by-32 poison when count == 0.
  rshift = jnp.int32(32) - jnp.maximum(count, jnp.int32(1))
  lshift = jnp.minimum(lo, jnp.int32(31))
  ones = lax.shift_right_logical(jnp.int32(-1), rshift)
  return jnp.where(count > 0, lax.shift_left(ones, lshift), jnp.int32(0))


def sort_packed_batch(batch: VregBatch) -> list[list[jax.Array]]:
  """Sorts each group ascending via `tp_sort_16k_tile` (pow2 R <= 16)."""
  # Packs `16 // R` groups per `(128, 128)` tile, `num_merge_stages=log2(R)`.
  sublanes = vmem_utils.VREG_SUBLANES
  lanes = vmem_utils.VREG_LANES
  vregs_per_tile = vmem_utils.TILE_ROWS // sublanes
  num_r = len(batch[0])
  assert 1 <= num_r <= vregs_per_tile and (num_r & (num_r - 1)) == 0, (
      f"Expected power-of-two R in 1..{vregs_per_tile}, got {num_r}."
  )
  log_r = (num_r - 1).bit_length()
  groups_per_tile = vregs_per_tile // num_r
  sentinel_v = jnp.full(
      (sublanes, lanes), spec.GroupUnionSpec.SENTINEL_KEY, jnp.int32
  )
  sorted_batch: list[list[jax.Array]] = []
  for start in range(0, len(batch), groups_per_tile):
    chunk = batch[start : start + groups_per_tile]
    vregs = list(itertools.chain.from_iterable(chunk))
    vregs += [sentinel_v] * (vregs_per_tile - len(vregs))
    tile = transpose_planar_sort.tp_sort_16k_tile(
        jnp.concatenate(vregs, axis=0), num_merge_stages=log_r
    )
    for slot in range(len(chunk)):
      base = slot * num_r
      sorted_batch.append([
          tile[(base + reg) * sublanes : (base + reg + 1) * sublanes, :]
          for reg in range(num_r)
      ])
  return sorted_batch


def shift_right_batch(
    batch: VregBatch, shift: int, fill: int
) -> list[list[jax.Array]]:
  """Lockstep right-shift by `shift` (`1 <= shift < 128`) across `batch`."""
  sublanes_count = vmem_utils.VREG_SUBLANES
  lanes_count = vmem_utils.VREG_LANES
  assert 1 <= shift < lanes_count, (
      f"Expected 1 <= shift < {lanes_count}, got {shift}."
  )
  lanes, sublanes = lanes_2d(), sublanes_2d()
  fill_v = jnp.full(
      (sublanes_count, lanes_count), fill, dtype=batch[0][0].dtype
  )
  # Issue all lane rolls across groups first to share one XLU latency.
  rolled_batch = [[pltpu.roll(x, shift, axis=1) for x in grp] for grp in batch]
  out_batch: list[list[jax.Array]] = []
  for rolled in rolled_batch:
    prev_sub = [pltpu.roll(x, 1, axis=0) for x in rolled]
    out_batch.append([
        jnp.where(
            lanes >= shift,
            rolled[reg],
            jnp.where(
                sublanes > 0,
                prev_sub[reg],
                prev_sub[reg - 1] if reg else fill_v,
            ),
        )
        for reg in range(len(rolled))
    ])
  return out_batch


def shift_left_batch(
    batch: VregBatch, shift: int, fill: int
) -> list[list[jax.Array]]:
  """Lockstep left-shift by a positive power-of-two `shift` across `batch`."""
  sublanes_count = vmem_utils.VREG_SUBLANES
  lanes_count = vmem_utils.VREG_LANES
  vreg_elems = vmem_utils.PAGE_ELEMS
  assert shift > 0 and (shift & (shift - 1)) == 0, (
      f"Expected positive power-of-two shift, got {shift}."
  )
  num_r = len(batch[0])
  fill_v = jnp.full(
      (sublanes_count, lanes_count), fill, dtype=batch[0][0].dtype
  )
  if shift >= vreg_elems:
    reg_step = shift // vreg_elems
    return [
        [
            grp[reg + reg_step] if reg + reg_step < num_r else fill_v
            for reg in range(num_r)
        ]
        for grp in batch
    ]
  sublanes = sublanes_2d()
  if shift >= lanes_count:
    sub_step = shift // lanes_count
    out_batch: list[list[jax.Array]] = []
    for grp in batch:
      rolled = [pltpu.roll(x, sublanes_count - sub_step, axis=0) for x in grp]
      out_batch.append([
          jnp.where(
              sublanes < sublanes_count - sub_step,
              rolled[reg],
              rolled[reg + 1] if reg + 1 < num_r else fill_v,
          )
          for reg in range(num_r)
      ])
    return out_batch
  lanes = lanes_2d()
  rolled_batch = [
      [pltpu.roll(x, lanes_count - shift, axis=1) for x in grp] for grp in batch
  ]
  out_batch = []
  for rolled in rolled_batch:
    next_sub = [pltpu.roll(x, sublanes_count - 1, axis=0) for x in rolled]
    out_batch.append([
        jnp.where(
            lanes < lanes_count - shift,
            rolled[reg],
            jnp.where(
                sublanes < sublanes_count - 1,
                next_sub[reg],
                next_sub[reg + 1] if reg + 1 < num_r else fill_v,
            ),
        )
        for reg in range(num_r)
    ])
  return out_batch


def unpack_and_merge_bits(sorted_packed: VregBatch, group_size: int) -> tuple[
    list[list[jax.Array]],
    list[list[jax.Array]],
    list[list[jax.Array]],
    list[list[jax.Array]],
]:
  """Unpacks sorted keys and runs `ceil(log2(BQ))` lockstep shift-OR merges."""
  # Requires at most one occurrence of each block ID per query so
  # identical-block runs have length at most `BQ`.
  max_group_size = spec.GroupUnionSpec.MAX_GROUP_SIZE
  assert 1 <= group_size <= max_group_size, (
      f"Expected 1 <= group_size <= {max_group_size}, got {group_size}."
  )
  unpacked = [[unpack_keys(k) for k in grp] for grp in sorted_packed]
  sorted_valid = [[entry[0] for entry in grp] for grp in unpacked]
  sorted_blocks = [[entry[1] for entry in grp] for grp in unpacked]
  merged_bits = [[entry[2] for entry in grp] for grp in unpacked]

  # Launch `next_blocks` alongside shift-OR step 0 to overlap XLU latency.
  next_blocks = shift_left_batch(sorted_blocks, 1, -2)
  for step in range((group_size - 1).bit_length()):
    shift = 1 << step
    prev_blocks = shift_right_batch(sorted_blocks, shift, -2)
    prev_bits = shift_right_batch(merged_bits, shift, 0)
    merged_bits = [
        [
            jnp.where(
                is_valid & (blk == prev_blk),
                lax.bitwise_or(bits, prev_bit),
                bits,
            )
            for is_valid, blk, prev_blk, bits, prev_bit in zip(
                val_g, blk_g, pb_g, bits_g, pm_g, strict=True
            )
        ]
        for val_g, blk_g, pb_g, bits_g, pm_g in zip(
            sorted_valid,
            sorted_blocks,
            prev_blocks,
            merged_bits,
            prev_bits,
            strict=True,
        )
    ]
  return sorted_valid, sorted_blocks, merged_bits, next_blocks


def exclusive_cumsum_mxu_batch(
    flags_batch: VregBatch,
    triu_exc_bf16: jax.Array,
    ones_bf16: jax.Array,
) -> tuple[list[list[jax.Array]], list[jax.Array]]:
  """Computes exact exclusive prefix sums on boolean `flags_batch` via MXU."""
  sublanes_count = vmem_utils.VREG_SUBLANES
  lanes_count = vmem_utils.VREG_LANES
  vregs_per_tile = vmem_utils.TILE_ROWS // sublanes_count
  sublanes = sublanes_2d()
  zero_v = jnp.zeros((sublanes_count, lanes_count), jnp.int32)
  num_r = len(flags_batch[0])
  groups_per_tile = max(1, vregs_per_tile // num_r)

  dst_batch: list[list[jax.Array]] = []
  totals: list[jax.Array] = []
  for start in range(0, len(flags_batch), groups_per_tile):
    chunk = flags_batch[start : start + groups_per_tile]
    vregs = [
        flag.astype(jnp.bfloat16)
        for flag in itertools.chain.from_iterable(chunk)
    ]
    tile_bf16 = vregs[0] if len(vregs) == 1 else jnp.concatenate(vregs, axis=0)
    # 0/1 sums across 128 lanes stay <= 128, exact in f32 from bf16.
    tile_exc = lax.dot_general(
        tile_bf16,
        triu_exc_bf16,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    tile_tot = lax.dot_general(
        tile_bf16,
        ones_bf16,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)

    for slot in range(len(chunk)):
      exclusive: list[jax.Array] = []
      carry = zero_v
      for reg in range(num_r):
        row = (slot * num_r + reg) * sublanes_count
        lane_exc = tile_exc[row : row + sublanes_count]
        sub_inc = tile_tot[row : row + sublanes_count]
        for dist in (1, 2, 4):
          sub_inc = sub_inc + jnp.where(
              sublanes >= dist, pltpu.roll(sub_inc, dist, axis=0), zero_v
          )
        sub_exc = jnp.where(
            sublanes > 0, pltpu.roll(sub_inc, 1, axis=0), zero_v
        )
        exclusive.append(lane_exc + sub_exc + carry)
        carry = carry + vmem_utils.bcast_row_8x128(sub_inc, sublanes_count - 1)
      dst_batch.append(exclusive)
      totals.append(carry)
  return dst_batch, totals


def extract_span_masks_mxu(
    sorted_blocks: Vregs,
    merged_bits: Vregs,
    is_span_last: Vregs,
    first_pos: jax.Array,
    q_len: jax.Array,
    first_block: jax.Array,
    ones_bf16: jax.Array,
    *,
    group_size: int,
    topk: int,
    compress_ratio: int,
    max_span: int,
) -> list[jax.Array]:
  """Extracts exact trailing span bitmasks via byte-packed MXU reductions."""
  # Each span block has at most one run-end across all `R * 1024` lanes, so
  # summing each 8-bit slice across 128 lanes in `bf16`->`f32` equals bitwise OR
  # with zero precision loss (every byte <= 255 and at most one lane nonzero).
  sublanes_count = vmem_utils.VREG_SUBLANES
  lanes_count = vmem_utils.VREG_LANES
  sublanes = sublanes_2d()
  zero_v = jnp.zeros((sublanes_count, lanes_count), jnp.int32)
  bytes_per_mask = (group_size + 7) // 8

  byte_rows: list[jax.Array] = []
  for span_slot in range(max_span):
    span_blk = first_block + jnp.int32(span_slot)
    acc = zero_v
    for blk_reg, mask_reg, flag_reg in zip(
        sorted_blocks, merged_bits, is_span_last, strict=True
    ):
      acc = lax.bitwise_or(
          acc, jnp.where(flag_reg & (blk_reg == span_blk), mask_reg, zero_v)
      )
    for dist in (4, 2, 1):
      acc = lax.bitwise_or(acc, pltpu.roll(acc, dist, axis=0))
    for byte_idx in range(bytes_per_mask):
      byte_rows.append(
          lax.bitwise_and(
              lax.shift_right_logical(acc, jnp.int32(byte_idx * 8)),
              jnp.int32(0xFF),
          )
      )

  reduced_bytes: list[jax.Array] = []
  for base in range(0, len(byte_rows), sublanes_count):
    chunk = byte_rows[base : base + sublanes_count]
    packed_v = zero_v
    for slot, byte_row in enumerate(chunk):
      packed_v = jnp.where(sublanes == jnp.int32(slot), byte_row, packed_v)
    summed = lax.dot_general(
        packed_v.astype(jnp.bfloat16),
        ones_bf16,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    reduced_bytes.extend(
        vmem_utils.bcast_row_8x128(summed, slot) for slot in range(len(chunk))
    )

  span_masks: list[jax.Array] = []
  for span_slot in range(max_span):
    det_mask = closed_form_span_mask(
        first_pos, q_len, span_slot, compress_ratio=compress_ratio, topk=topk
    )
    base = span_slot * bytes_per_mask
    sparse_mask = lax.bitwise_and(reduced_bytes[base], jnp.int32(0xFF))
    for byte_idx in range(1, bytes_per_mask):
      byte_part = lax.bitwise_and(
          reduced_bytes[base + byte_idx], jnp.int32(0xFF)
      )
      sparse_mask = lax.bitwise_or(
          sparse_mask, lax.shift_left(byte_part, jnp.int32(byte_idx * 8))
      )
    span_masks.append(lax.bitwise_or(sparse_mask, det_mask))
  return span_masks


def _compact_stage(
    cur_blocks: list[list[jax.Array]],
    cur_ctrl: list[list[jax.Array]],
    cur_masks: list[list[jax.Array]] | None,
    *,
    shift: int,
    out_r: int,
    zero_v: jax.Array,
) -> tuple[
    list[list[jax.Array]],
    list[list[jax.Array]],
    list[list[jax.Array]] | None,
]:
  """Runs one reverse-butterfly compaction stage across all lockstep groups."""
  bit_mask = jnp.int32(shift)
  right_blocks = shift_left_batch(cur_blocks, shift, 0)
  right_ctrl = shift_left_batch(cur_ctrl, shift, 0)
  right_masks = (
      shift_left_batch(cur_masks, shift, 0) if cur_masks is not None else None
  )

  next_blocks: list[list[jax.Array]] = []
  next_ctrl: list[list[jax.Array]] = []
  next_masks: list[list[jax.Array]] | None = (
      [] if cur_masks is not None else None
  )
  for grp_idx, (cb_grp, cc_grp, rb_grp, rc_grp) in enumerate(
      zip(cur_blocks, cur_ctrl, right_blocks, right_ctrl, strict=True)
  ):
    take = [lax.bitwise_and(rc_grp[reg], bit_mask) != 0 for reg in range(out_r)]
    move = [lax.bitwise_and(cc_grp[reg], bit_mask) != 0 for reg in range(out_r)]
    next_blocks.append(
        [jnp.where(take[reg], rb_grp[reg], cb_grp[reg]) for reg in range(out_r)]
    )
    next_ctrl.append([
        jnp.where(
            take[reg], rc_grp[reg], jnp.where(move[reg], zero_v, cc_grp[reg])
        )
        for reg in range(out_r)
    ])
    if next_masks is not None:
      assert cur_masks is not None and right_masks is not None
      next_masks.append([
          jnp.where(
              take[reg],
              right_masks[grp_idx][reg],
              jnp.where(move[reg], zero_v, cur_masks[grp_idx][reg]),
          )
          for reg in range(out_r)
      ])
  return next_blocks, next_ctrl, next_masks


def compact_batch(
    blocks_batch: VregBatch,
    control_batch: VregBatch,
    masks_batch: VregBatch | None = None,
    *,
    num_out_tiles: int,
) -> tuple[
    list[list[jax.Array]],
    list[list[jax.Array]],
    list[list[jax.Array]] | None,
]:
  """Lockstep `O(log M)` reverse-butterfly compaction over blocks and masks.

  Args:
    blocks_batch: Per-group `(8, 128)` block ID VREG tiles.
    control_batch: Per-group move distances (`pos - rank`, or `0` if inactive).
      For `BQ <= 16`, callers pack `(mask << 16) | dist` into `control_batch`
      and pass `masks_batch=None`.
    masks_batch: Optional per-group `(8, 128)` bitmask stream for `BQ > 16`.
      Pass `None` when bitmasks are packed into `control_batch`.
    num_out_tiles: Maximum output tiles to keep after the final stage.

  Returns:
    `(compacted_blocks, compacted_control, compacted_masks)`, where
    `compacted_masks` is `None` iff `masks_batch` is `None`. Vacated slots past
    the active count are zeroed in `compacted_control` and `compacted_masks`,
    while `compacted_blocks` retains stale input values (callers overwrite
    trailing span and padding slots).
  """
  log_vreg_elems = vmem_utils.PAGE_ELEMS.bit_length() - 1
  num_r = len(blocks_batch[0])
  total_stages = log_vreg_elems + (num_r - 1).bit_length()
  cur_blocks = [list(grp) for grp in blocks_batch]
  cur_ctrl = [list(grp) for grp in control_batch]
  cur_masks = (
      [list(grp) for grp in masks_batch] if masks_batch is not None else None
  )
  zero_v = jnp.zeros(
      (vmem_utils.VREG_SUBLANES, vmem_utils.VREG_LANES), jnp.int32
  )

  for stage in range(total_stages):
    out_r = min(num_r, num_out_tiles) if stage == total_stages - 1 else num_r
    cur_blocks, cur_ctrl, cur_masks = _compact_stage(
        cur_blocks,
        cur_ctrl,
        cur_masks,
        shift=1 << stage,
        out_r=out_r,
        zero_v=zero_v,
    )

  return cur_blocks, cur_ctrl, cur_masks
