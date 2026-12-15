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
"""Pallas TPU kernel body and launcher for the QSA group union."""

# Dimensions: G (groups), G_pad (multiple of tg), tg (batch_groups),
# ng = G_pad // tg (num_batches), BQ (<= 32), K (topk),
# R (input (8, 128) VREG tiles/group, power of two in 1..16),
# W (max_union_blocks), W_tiles (ceil(kernel_w / 1024)).

from collections.abc import Sequence
import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_config as config_lib
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_primitives as prim
from tokamax._src.ops.experimental.qsa.group_union import spec


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GroupMeta:
  """Sanitized scalar metadata for one group inside the kernel."""

  first_pos: jax.Array
  q_len: jax.Array
  first_block: jax.Array
  span_len: jax.Array


def _load_and_pack_group(
    blocks_vmem_ref: jax.Ref,  # [tg, R, 8, 128] i32
    group_slot: int,
    meta: _GroupMeta,
    cfg: config_lib.GroupUnionConfig,
) -> list[jax.Array]:
  """Loads one group, expands dense rows, and packs `(blk << 5) | query`."""
  union_spec = cfg.spec
  local = prim.sublanes_2d() * cfg.LANES + prim.lanes_2d()
  log_k = union_spec.topk.bit_length() - 1
  # When topk is a power of two dividing 1024, `col` is independent of `reg`,
  # avoiding a `pos` expression that XLA could CSE across the sort.
  fast_pow2 = (
      union_spec.topk == (1 << log_k) and union_spec.topk <= cfg.VREG_ELEMS
  )
  local_q = lax.shift_right_logical(local, jnp.int32(log_k))
  local_col = lax.bitwise_and(local, jnp.int32(union_spec.topk - 1))

  packed: list[jax.Array] = []
  for reg in range(cfg.num_r):
    raw_blk = blocks_vmem_ref[group_slot, reg]
    if fast_pow2:
      query_idx = jnp.int32(reg * (cfg.VREG_ELEMS >> log_k)) + local_q
      col = local_col
      in_raw = query_idx < jnp.int32(union_spec.group_size)
    else:
      pos = jnp.int32(reg * cfg.VREG_ELEMS) + local
      in_raw = pos < union_spec.group_size * union_spec.topk
      query_idx = jnp.where(in_raw, pos // union_spec.topk, jnp.int32(0))
      col = jnp.where(in_raw, pos % union_spec.topk, jnp.int32(0))

    complete = spec.floor_div(
        meta.first_pos + query_idx + jnp.int32(1), union_spec.compress_ratio
    )
    eff_blk = jnp.where(
        complete <= union_spec.topk,
        jnp.where(col < meta.first_block, col, jnp.int32(-1)),
        raw_blk,
    )
    keep = (
        in_raw
        & (query_idx < meta.q_len)
        & (eff_blk >= 0)
        & (eff_blk < complete)
        & (eff_blk < jnp.int32(spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT))
    )
    packed.append(prim.pack_keys(eff_blk, query_idx, keep))
  return packed


def _prepare_compaction_and_span(
    sorted_valid: prim.VregBatch,
    sorted_blocks: prim.VregBatch,
    merged_bits: prim.VregBatch,
    next_blocks: prim.VregBatch,
    metas: Sequence[_GroupMeta],
    triu_exc_bf16: jax.Array,
    ones_bf16: jax.Array,
    cfg: config_lib.GroupUnionConfig,
) -> tuple[
    list[list[jax.Array]],
    list[jax.Array],
    list[list[jax.Array]],
    list[list[jax.Array]] | None,
]:
  """Extracts span masks, prefix counts, and compaction control/masks."""
  union_spec = cfg.spec
  base_pos = prim.sublanes_2d() * cfg.LANES + prim.lanes_2d()
  zero_v = jnp.zeros((cfg.SUBLANES, cfg.LANES), jnp.int32)
  use_packed = cfg.use_packed_compaction
  packed_shift = jnp.int32(cfg.PACKED_MASK_BITS)

  span_masks_batch: list[list[jax.Array]] = []
  is_prefix_last_batch: list[list[jax.Array]] = []
  for val_g, blk_g, bits_g, nxt_g, meta in zip(
      sorted_valid, sorted_blocks, merged_bits, next_blocks, metas, strict=True
  ):
    run_ends = [
        v & (blk != nb) for v, blk, nb in zip(val_g, blk_g, nxt_g, strict=True)
    ]
    is_prefix_last_batch.append([
        r & (blk < meta.first_block)
        for r, blk in zip(run_ends, blk_g, strict=True)
    ])
    is_span_last = [
        r & (blk >= meta.first_block)
        for r, blk in zip(run_ends, blk_g, strict=True)
    ]
    span_masks_batch.append(
        prim.extract_span_masks_mxu(
            blk_g,
            bits_g,
            is_span_last,
            meta.first_pos,
            meta.q_len,
            meta.first_block,
            ones_bf16,
            group_size=union_spec.group_size,
            topk=union_spec.topk,
            compress_ratio=union_spec.compress_ratio,
            max_span=union_spec.max_span_blocks,
        )
    )

  dst_batch, prefix_counts = prim.exclusive_cumsum_mxu_batch(
      is_prefix_last_batch, triu_exc_bf16, ones_bf16
  )

  control_batch: list[list[jax.Array]] = []
  masks_payload: list[list[jax.Array]] | None = None if use_packed else []
  for bits_g, is_prefix_last, dst_regs in zip(
      merged_bits, is_prefix_last_batch, dst_batch, strict=True
  ):
    dists = [
        (jnp.int32(reg * cfg.VREG_ELEMS) + base_pos) - dst_r
        for reg, dst_r in enumerate(dst_regs)
    ]
    if masks_payload is None:
      control_batch.append([
          jnp.where(
              flag_r,
              lax.bitwise_or(lax.shift_left(bits_r, packed_shift), dist_r),
              zero_v,
          )
          for dist_r, bits_r, flag_r in zip(
              dists, bits_g, is_prefix_last, strict=True
          )
      ])
    else:
      control_batch.append([
          jnp.where(flag_r, dist_r, zero_v)
          for dist_r, flag_r in zip(dists, is_prefix_last, strict=True)
      ])
      masks_payload.append([
          jnp.where(flag_r, bits_r, zero_v)
          for bits_r, flag_r in zip(bits_g, is_prefix_last, strict=True)
      ])

  return span_masks_batch, prefix_counts, control_batch, masks_payload


def _clamp_insert_span_and_store(
    comp_blocks: prim.VregBatch,
    comp_masks: prim.VregBatch,
    span_masks_batch: Sequence[Sequence[jax.Array]],
    prefix_counts: Sequence[jax.Array],
    metas: Sequence[_GroupMeta],
    out_blocks_vmem_ref: jax.Ref,  # [tg, W_tiles, 8, 128] i32
    out_masks_vmem_ref: jax.Ref,  # [tg, W_tiles, 8, 128] i32
    cfg: config_lib.GroupUnionConfig,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Caps prefix, inserts trailing span, stores VMEM outputs, returns meta."""
  cr = cfg.spec.compress_ratio
  max_span = cfg.spec.max_span_blocks
  base_pos = prim.sublanes_2d() * cfg.LANES + prim.lanes_2d()
  zero_v = jnp.zeros((cfg.SUBLANES, cfg.LANES), jnp.int32)
  kernel_w = jnp.int32(cfg.kernel_max_union_blocks)

  kv_lens_batch: list[jax.Array] = []
  union_counts_batch: list[jax.Array] = []
  for slot, (blk_g, msk_g, span_g, total_v, meta) in enumerate(
      zip(
          comp_blocks,
          comp_masks,
          span_masks_batch,
          prefix_counts,
          metas,
          strict=True,
      )
  ):
    kept_prefix = jnp.minimum(total_v, kernel_w - meta.span_len)
    total_valid = kept_prefix + meta.span_len
    for reg in range(cfg.num_out_tiles):
      pos = jnp.int32(reg * cfg.VREG_ELEMS) + base_pos
      is_prefix = pos < kept_prefix
      blk_r = (
          jnp.where(is_prefix, blk_g[reg], zero_v)
          if reg < len(blk_g)
          else zero_v
      )
      msk_r = (
          jnp.where(is_prefix, msk_g[reg], zero_v)
          if reg < len(msk_g)
          else zero_v
      )
      for span_slot in range(max_span):
        is_span = (pos == kept_prefix + span_slot) & (span_slot < meta.span_len)
        blk_r = jnp.where(is_span, meta.first_block + span_slot, blk_r)
        msk_r = jnp.where(is_span, span_g[span_slot], msk_r)
      in_total = pos < total_valid
      out_blocks_vmem_ref[slot, reg] = jnp.where(in_total, blk_r, zero_v)
      out_masks_vmem_ref[slot, reg] = jnp.where(in_total, msk_r, zero_v)

    kv_lens_batch.append(
        jnp.where(
            meta.q_len > 0,
            kept_prefix * cr + (meta.first_pos % cr) + meta.q_len,
            zero_v,
        )
    )
    union_counts_batch.append(
        jnp.where(meta.q_len > 0, total_v + meta.span_len, zero_v)
    )
  return kv_lens_batch, union_counts_batch


def _group_union_kernel(
    first_pos_smem_ref: jax.Ref,  # [G_pad] i32 (scalar prefetch)
    q_len_smem_ref: jax.Ref,  # [G_pad] i32 (scalar prefetch)
    blocks_vmem_ref: jax.Ref,  # [tg, R, 8, 128] i32
    triu_exc_vmem_ref: jax.Ref,  # [128, 128] bf16
    ones_vmem_ref: jax.Ref,  # [128, 128] bf16
    out_blocks_vmem_ref: jax.Ref,  # [tg, W_tiles, 8, 128] i32
    out_masks_vmem_ref: jax.Ref,  # [tg, W_tiles, 8, 128] i32
    out_meta_vmem_ref: jax.Ref,  # [8, 128] i32; row 0=kv_lens, row 1=counts
    *,
    cfg: config_lib.GroupUnionConfig,
) -> None:
  """Runs pack -> sort -> merge -> compact -> emit over `tg` groups."""
  union_spec = cfg.spec
  batch_groups = cfg.batch_groups
  group_base = pl.program_id(0) * batch_groups

  metas: list[_GroupMeta] = []
  for slot in range(batch_groups):
    first_pos, q_len = spec.sanitize_metadata(
        first_pos_smem_ref[group_base + slot],
        q_len_smem_ref[group_base + slot],
        union_spec.group_size,
    )
    first_block, span_len = spec.group_span_bounds(
        first_pos, q_len, union_spec.compress_ratio
    )
    metas.append(
        _GroupMeta(
            first_pos=first_pos,
            q_len=q_len,
            first_block=first_block,
            span_len=span_len,
        )
    )

  packed_batch = [
      _load_and_pack_group(blocks_vmem_ref, slot, meta, cfg)
      for slot, meta in enumerate(metas)
  ]
  sorted_batch = prim.sort_packed_batch(packed_batch)
  sorted_valid, sorted_blocks, merged_bits, next_blocks = (
      prim.unpack_and_merge_bits(sorted_batch, union_spec.group_size)
  )
  span_masks, prefix_counts, control_batch, masks_batch = (
      _prepare_compaction_and_span(
          sorted_valid,
          sorted_blocks,
          merged_bits,
          next_blocks,
          metas,
          triu_exc_vmem_ref[...],
          ones_vmem_ref[...],
          cfg,
      )
  )
  comp_blocks, comp_ctrl, comp_masks_opt = prim.compact_batch(
      sorted_blocks,
      control_batch,
      masks_batch,
      num_out_tiles=cfg.num_out_tiles,
  )
  if cfg.use_packed_compaction:
    packed_shift = jnp.int32(cfg.PACKED_MASK_BITS)
    comp_masks = [
        [lax.shift_right_logical(x, packed_shift) for x in grp]
        for grp in comp_ctrl
    ]
  else:
    assert comp_masks_opt is not None
    comp_masks = comp_masks_opt

  kv_lens_batch, union_counts_batch = _clamp_insert_span_and_store(
      comp_blocks,
      comp_masks,
      span_masks,
      prefix_counts,
      metas,
      out_blocks_vmem_ref,
      out_masks_vmem_ref,
      cfg,
  )

  lanes = prim.lanes_2d()
  kv_out = jnp.zeros((cfg.SUBLANES, cfg.LANES), jnp.int32)
  uc_out = jnp.zeros((cfg.SUBLANES, cfg.LANES), jnp.int32)
  for slot, (kv_v, uc_v) in enumerate(
      zip(kv_lens_batch, union_counts_batch, strict=True)
  ):
    in_slot = lanes == jnp.int32(slot)
    kv_out = jnp.where(in_slot, kv_v, kv_out)
    uc_out = jnp.where(in_slot, uc_v, uc_out)
  out_meta_vmem_ref[...] = jnp.where(
      prim.sublanes_2d() == jnp.int32(1), uc_out, kv_out
  )


def launch_pallas_tc_kernel(
    first_positions: jax.Array,
    q_lens: jax.Array,
    blocks_tiled: jax.Array,
    *,
    cfg: config_lib.GroupUnionConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Launches `_group_union_kernel` over tiled inputs via `pl.pallas_call`."""
  tg = cfg.batch_groups
  triu_exc_bf16 = (
      lax.broadcasted_iota(jnp.int32, (cfg.LANES, cfg.LANES), 0)
      < lax.broadcasted_iota(jnp.int32, (cfg.LANES, cfg.LANES), 1)
  ).astype(jnp.bfloat16)
  ones_bf16 = jnp.ones((cfg.LANES, cfg.LANES), jnp.bfloat16)
  out_tiles = jax.ShapeDtypeStruct(
      (cfg.num_batches, tg, cfg.num_out_tiles, cfg.SUBLANES, cfg.LANES),
      jnp.int32,
  )
  out_tiles_spec = pl.BlockSpec(
      (None, tg, cfg.num_out_tiles, cfg.SUBLANES, cfg.LANES),
      lambda batch_i, *_: (batch_i, 0, 0, 0, 0),
  )
  mxu_spec = pl.BlockSpec((cfg.LANES, cfg.LANES), lambda *_: (0, 0))

  return pl.pallas_call(
      functools.partial(_group_union_kernel, cfg=cfg),
      out_shape=(
          out_tiles,
          out_tiles,
          jax.ShapeDtypeStruct(
              (cfg.num_batches, cfg.SUBLANES, cfg.LANES), jnp.int32
          ),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(cfg.num_batches,),
          in_specs=[
              pl.BlockSpec(
                  (None, tg, cfg.num_r, cfg.SUBLANES, cfg.LANES),
                  lambda batch_i, *_: (batch_i, 0, 0, 0, 0),
              ),
              mxu_spec,
              mxu_spec,
          ],
          out_specs=(
              out_tiles_spec,
              out_tiles_spec,
              pl.BlockSpec(
                  (None, cfg.SUBLANES, cfg.LANES),
                  lambda batch_i, *_: (batch_i, 0, 0),
              ),
          ),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=cfg.vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      interpret=cfg.interpret,
      name=cfg.kernel_name,
      metadata=cfg.xprof_metadata(),
  )(first_positions, q_lens, blocks_tiled, triu_exc_bf16, ones_bf16)
