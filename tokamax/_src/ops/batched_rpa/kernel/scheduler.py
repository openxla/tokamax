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
"""Metadata planner kernel: walks (seq, q_tile, k_tile) into RpaSchedule."""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import typing
from typing import Any, ClassVar

import jax
from jax.experimental import checkify
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import paging
from tokamax._src.ops.batched_rpa.kernel import schedule
from tokamax._src.ops.batched_rpa.kernel import utils


@dataclasses.dataclass(frozen=True)
class BaseScheduler:
  """Customization hooks for sequence-length splitting and CP page striping.

  Subclasses customize planner data without duplicating the traversal loop:
    - `scope`: Which KV positions are attended (`FULL`, `CACHE_ONLY`,
      `NEW_TOKENS_ONLY`).
    - `get_kv_lens`: Host-side split of `kv_lens` into `(kv_cache_lens,
      kv_new_lens, q_offsets)`.
    - `page_ownership`: Kernel-side `paging.PageOwnership(group_size, rank)`
      describing which logical pages reside on this device.
  """

  scope: ClassVar[configs.AttentionScope] = configs.AttentionScope.FULL

  def get_cp_group_size(self) -> int | None:
    return None

  def page_ownership(
      self, extra_refs: Sequence[jax.Ref] = ()
  ) -> paging.PageOwnership:
    del extra_refs
    return paging.PageOwnership()

  def get_kv_lens(
      self,
      kv_lens: jax.Array,
      q_lens: jax.Array,
      page_size: int = 1,
      extra_scalars: Sequence[jax.Array] = (),
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns `(kv_cache_lens, kv_new_lens, q_offsets)` on host."""
    del page_size, extra_scalars
    kv_cache_lens = kv_lens - q_lens
    return kv_cache_lens, q_lens, kv_cache_lens

  def get_q_start(
      self,
      q_idx: jax.Array,
      q_offset: jax.Array,
      cfgs: configs.RpaConfigs,
  ) -> jax.Array:
    """Returns within-sequence logical token position for query block `q_idx`."""
    return q_idx * cfgs.bq_sz + q_offset

  def get_kv_start(
      self,
      k_idx: jax.Array,
      cfgs: configs.RpaConfigs,
      extra_refs: Sequence[jax.Ref] = (),
  ) -> jax.Array:
    """Returns within-sequence logical token position for KV block `k_idx`."""
    del extra_refs
    return k_idx * cfgs.bkv_sz


def generate_rpa_metadata(
    cu_q_lens: jax.Array,
    q_offsets: jax.Array,
    kv_cache_lens: jax.Array,
    kv_new_lens: jax.Array,
    distribution: jax.Array,
    page_indices: jax.Array,
    cfgs: configs.RpaConfigs,
    *,
    scheduler: BaseScheduler,
    extra_scalars: Sequence[jax.Array] = (),
    interpret: bool = False,
) -> schedule.RpaSchedule:
  """Runs the scalar planner kernel and returns the `RpaSchedule` tape in HBM."""
  if pad := cfgs.page_window_slot_len - cfgs.page_window_entries:
    page_indices = jnp.pad(page_indices, (0, pad))

  schedule_smem = schedule.RpaSchedule.create_shape_dtype(cfgs)
  schedule_hbm = schedule.RpaSchedule.create_shape_dtype(
      cfgs, multiplier=schedule.RpaSchedule.num_hbm_chunks(cfgs)
  )
  hbm_bytes = schedule_hbm.data.size * schedule_hbm.data.dtype.itemsize
  budget = cfgs.serve.max_schedule_hbm_bytes
  if budget is not None and hbm_bytes > budget:
    raise ValueError(
        f"The {cfgs.mode.name} schedule needs {hbm_bytes} bytes of HBM, more"
        f" than max_schedule_hbm_bytes={budget}. The schedule is never"
        " truncated to fit, so raise the budget or shrink the batch."
    )
  page_win_smem, page_win_sem = paging.PageWindowBuffer.scratch_shapes(cfgs)
  start_seq, end_seq = cfgs.seq_range(distribution)
  start_seq = jnp.asarray(start_seq)
  end_seq = jnp.asarray(end_seq)
  num_seqs = cfgs.serve.num_seqs
  total_q_tokens = cfgs.serve.total_q_tokens
  checkify.debug_check(
      (start_seq >= 0) & (start_seq <= end_seq) & (end_seq <= num_seqs),
      "distribution sequence range must satisfy 0 <= start <= end <= num_seqs.",
  )
  seq_idx = jnp.arange(num_seqs, dtype=jnp.int32)
  active = (seq_idx >= start_seq) & (seq_idx < end_seq)
  q_starts = cu_q_lens[:num_seqs]
  q_ends = cu_q_lens[1 : num_seqs + 1]
  checkify.debug_check(
      jnp.all(
          jnp.where(
              active,
              (q_starts >= 0)
              & (q_starts <= q_ends)
              & (q_ends <= total_q_tokens),
              True,
          )
      ),
      "active cu_q_lens entries must be non-decreasing within"
      " [0, total_q_tokens].",
  )

  return pl.pallas_call(
      functools.partial(
          rpa_metadata_schedule_kernel,
          cfgs=cfgs,
          scheduler=scheduler,
          interpret=interpret,
      ),
      out_shape=schedule_hbm,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=6,
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=schedule_hbm.out_specs(),
          scratch_shapes=[
              schedule_smem.scratch_shapes(),
              pltpu.SemaphoreType.DMA((1,)),
              page_win_smem,
              page_win_sem,
          ],
      ),
      interpret=interpret,
      name="rpa_metadata_schedule",
  )(
      cu_q_lens,
      q_offsets,
      kv_cache_lens,
      kv_new_lens,
      distribution,
      extra_scalars,
      page_indices,
  )


def rpa_metadata_schedule_kernel(
    cu_q_lens_ref: jax.Ref,
    q_offsets_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    kv_new_lens_ref: jax.Ref,
    distribution_ref: jax.Ref,
    extra_scalars_ref: Sequence[jax.Ref],
    page_indices_hbm_ref: jax.Ref,
    schedule_hbm_ref: schedule.RpaSchedule,
    schedule_ref: schedule.RpaSchedule,
    dma_sem: jax.Ref,
    page_indices_ref: jax.Ref,
    page_indices_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    scheduler: BaseScheduler,
    interpret: bool = False,
) -> None:
  """Builds `RpaSchedule` chunks in SMEM and flushes them to HBM."""
  page_buf = paging.PageWindowBuffer(
      hbm_ref=page_indices_hbm_ref,
      smem_ref=page_indices_ref,
      sem_ref=page_indices_sem,
      cfgs=cfgs,
      ownership=scheduler.page_ownership(extra_scalars_ref),
  )
  carry = _build_schedule(
      cu_q_lens_ref=cu_q_lens_ref,
      q_offsets_ref=q_offsets_ref,
      kv_cache_lens_ref=kv_cache_lens_ref,
      kv_new_lens_ref=kv_new_lens_ref,
      distribution_ref=distribution_ref,
      page_buf=page_buf,
      schedule_ref=schedule_ref,
      schedule_hbm_ref=schedule_hbm_ref,
      dma_sem=dma_sem,
      scheduler=scheduler,
      extra_refs=extra_scalars_ref,
      cfgs=cfgs,
  )
  @pl.when(carry.lane > 0)
  def _write_partial_waits():
    _write_step_waits(schedule_ref, carry.step, carry.tokens, cfgs=cfgs)

  count = (
      carry.step
      if cfgs.batch_size == 1
      else carry.step * cfgs.batch_size + carry.lane
  )
  capacity = schedule_hbm_ref.data.shape[0] // schedule_ref.words_per_step
  raw_steps = pl.cdiv(count, cfgs.batch_size) + carry.hbm_offset
  schedule_ref.actual_steps[0] = jnp.minimum(raw_steps, capacity)

  # Only malformed runtime inputs exceed `num_hbm_chunks`. The schedule is
  # truncated to `capacity` steps, so report it.
  @pl.when(raw_steps > capacity)
  def _report_overflow():
    pl.debug_print(
        "rpa_metadata_schedule: schedule overflow, {} steps truncated to {}",
        raw_steps,
        jnp.int32(capacity),
    )

  @pl.when((count > 0) & (carry.hbm_offset < capacity))
  def _flush_remaining():
    schedule_ref.flush_final_chunk_to_hbm(
        count,
        schedule_hbm_ref,
        carry.hbm_offset,
        dma_sem,
        interpret=interpret,
    )

  schedule_ref.write_actual_steps_to_hbm(schedule_hbm_ref, dma_sem)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _StepTokens:
  """Per-step DMA token counts accumulated across lanes."""

  kv_in: jax.Array | int
  kv_out: jax.Array | int
  q_in: jax.Array | int
  o_out: jax.Array | int

  @classmethod
  def zero(cls) -> "_StepTokens":
    zero = jnp.int32(0)
    return cls(zero, zero, zero, zero)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class LoopCarry:
  """Planner loop state: HBM step offset, SMEM `(step, lane)`, and wait tokens.

  `tokens` accumulates the current step's DMA token counts across lanes and is
  reset to zero whenever a step completes (including on chunk flush).
  """

  hbm_offset: jax.Array | int
  step: jax.Array | int
  lane: jax.Array | int
  tokens: _StepTokens


def _write_step_wait_rows(
    schedule_ref: schedule.RpaSchedule,
    step: Any,
    *,
    kv_in: Any,
    q_in: Any,
    kv_out: Any = 0,
    o_out: Any = 0,
    lse_out: Any = 0,
) -> None:
  """Writes precomputed DMA wait row counts to `schedule_ref.waits[step]`."""
  waits = schedule_ref.waits[step]
  waits.kv_in = kv_in
  waits.kv_out = kv_out
  waits.q_in = q_in
  waits.o_out = o_out
  waits.lse_out = lse_out


def _write_step_waits(
    schedule_ref: schedule.RpaSchedule,
    step: Any,
    tokens: _StepTokens,
    *,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes per-step DMA wait row counts to `schedule_ref.waits[step]`."""
  layout = cfgs.layout
  _write_step_wait_rows(
      schedule_ref,
      step,
      kv_in=layout.tokens_to_wait_rows(
          tokens.kv_in, layout.kv_bytes_per_token
      ),
      kv_out=layout.tokens_to_wait_rows(
          tokens.kv_out, layout.kv_bytes_per_token
      ),
      q_in=layout.tokens_to_wait_rows(tokens.q_in, layout.q_bytes_per_token),
      o_out=layout.tokens_to_wait_rows(tokens.o_out, layout.o_bytes_per_token),
      lse_out=layout.tokens_to_wait_rows(
          tokens.o_out, layout.lse_bytes_per_token
      ),
  )


def _write_tile_meta_and_q(
    schedule_ref: schedule.RpaSchedule,
    *,
    step: Any,
    lane: Any,
    s_idx: Any,
    k_idx: Any,
    q_seq_pos: Any,
    k_seq_pos: Any,
    q_offset: Any,
    kv_end: Any,
    q_hbm_src: Any,
    q_tokens: Any,
    num_cached: jax.Array | int,
    num_new: jax.Array | int,
    is_last_k: jax.Array | bool,
    do_writeback: jax.Array | bool,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes logical tile metadata and the Q fetch descriptor for one lane."""
  causal_offset = k_seq_pos - q_seq_pos
  k_min = q_offset - k_seq_pos
  k_max = kv_end - k_seq_pos
  is_interior = tile_is_interior(
      causal_offset=causal_offset,
      q_tokens=q_tokens,
      num_cached=num_cached,
      num_new=num_new,
      k_min=k_min,
      k_max=k_max,
      is_last_k=is_last_k,
      do_writeback=do_writeback,
      cfgs=cfgs,
  )
  meta = schedule_ref.tile_meta[step, lane]
  meta.s_idx = s_idx
  meta.is_last_k = (
      int(is_last_k)
      if isinstance(is_last_k, bool)
      else jnp.where(is_last_k, 1, 0)
  )
  meta.set_flags(
      int(do_writeback) if isinstance(do_writeback, bool) else do_writeback,
      is_interior,
  )
  meta.causal_offset = causal_offset
  meta.k_min = k_min
  meta.k_max = k_max
  if cfgs.serve.has_page_bitmask:
    typing.cast(
        schedule.PageBitmaskTileMeta | schedule.SeqAlongLanePageBitmaskTileMeta,
        meta,
    ).k_idx = k_idx

  q_dma = schedule_ref.dma_q[step, lane]
  q_dma.src_hbm = q_hbm_src
  q_dma.length = q_tokens


def _maybe_flush_chunk_to_hbm(
    carry: LoopCarry,
    schedule_ref: schedule.RpaSchedule,
    schedule_hbm_ref: schedule.RpaSchedule,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
) -> LoopCarry:
  """Flushes a full SMEM schedule chunk when `carry.step` hits capacity."""
  max_steps_ub = schedule.RpaSchedule.max_steps_ub(cfgs)

  def _flush(flush_carry: LoopCarry) -> LoopCarry:
    schedule_ref.write_chunk_to_hbm(
        schedule_hbm_ref,
        flush_carry.hbm_offset,
        max_steps_ub,
        dma_sem,
    )
    zero = jnp.int32(0)
    return LoopCarry(
        flush_carry.hbm_offset + max_steps_ub, zero, zero, _StepTokens.zero()
    )

  return jax.lax.cond(
      carry.step < max_steps_ub,
      lambda flush_carry: flush_carry,
      _flush,
      carry,
  )


@dataclasses.dataclass(frozen=True)
class _QTileContext:
  """Per-Q-tile state shared by the bulk interior scheduling helpers."""

  s_idx: Any
  q_offset: Any
  q_hbm_src: Any
  q_tokens: Any
  q_seq_pos: Any
  kv_cache_len: Any
  kv_len: Any
  kv_end: Any
  seq_page_offset: Any
  page_buf: paging.PageWindowBuffer
  schedule_ref: schedule.RpaSchedule
  schedule_hbm_ref: schedule.RpaSchedule
  dma_sem: jax.Ref
  cfgs: configs.RpaConfigs


def _write_full_lane(
    ctx: _QTileContext,
    step: Any,
    lane: int,
    k_idx: Any,
) -> None:
  """Writes one full, cached-only, non-final KV tile to `(step, lane)`."""
  cfgs = ctx.cfgs
  bkv_sz = cfgs.bkv_sz
  _write_tile_meta_and_q(
      ctx.schedule_ref,
      step=step,
      lane=lane,
      s_idx=ctx.s_idx,
      k_idx=k_idx,
      q_seq_pos=ctx.q_seq_pos,
      k_seq_pos=k_idx * bkv_sz,
      q_offset=ctx.q_offset,
      kv_end=ctx.kv_end,
      q_hbm_src=ctx.q_hbm_src,
      q_tokens=ctx.q_tokens,
      num_cached=bkv_sz,
      num_new=0,
      is_last_k=False,
      do_writeback=False,
      cfgs=cfgs,
  )
  kv_p_start = k_idx * cfgs.bkv_p
  for i in range(cfgs.bkv_p_cache):
    cache_dma = ctx.schedule_ref.dma_kv_cache[step, lane, i]
    cache_dma.src_hbm = ctx.page_buf.phys_page_unclamped(
        ctx.seq_page_offset, kv_p_start + i
    )
    cache_dma.length = cfgs.serve.page_size
  for i in range(cfgs.bkv_p_new):
    ctx.schedule_ref.dma_kv_new[step, lane, i].clear()


def _schedule_bulk_interior(
    ctx: _QTileContext,
    *,
    start_k_idx: Any,
    end_k_idx: Any,
    q_carry: LoopCarry,
    for_each_k_tile: Callable[[Any, LoopCarry], LoopCarry],
) -> LoopCarry:
  """Schedules `[start_k_idx, end_k_idx)` with a bulk full-step interior loop."""
  cfgs = ctx.cfgs
  batch_size = cfgs.batch_size
  bkv_sz = cfgs.bkv_sz
  bkv_p = cfgs.bkv_p
  assert (
      cfgs.bkv_p_cache == bkv_p and bkv_sz == bkv_p * cfgs.serve.page_size
  ), (
      f"Bulk interior loop requires {cfgs.bkv_p_cache=} == {bkv_p=} and "
      f"{bkv_sz=} == {bkv_p * cfgs.serve.page_size=}."
  )
  max_steps_ub = schedule.RpaSchedule.max_steps_ub(cfgs)

  # Split [start_k_idx, end_k_idx) into guaranteed full cached interior tiles
  # [start_k_idx, full_end_k) and trailing boundary tiles
  # [full_end_k, end_k_idx). Interior tiles also stay inside the sequence's page
  # row: the bulk path reads page ids unclamped, so tiles past the row go
  # through `for_each_k_tile`, which clamps them via `phys_page`.
  cache_avail = ctx.kv_len if cfgs.serve.skip_kv_update else ctx.kv_cache_len
  full_end_k = jnp.maximum(
      start_k_idx,
      jnp.minimum(
          jnp.minimum(end_k_idx - 1, cache_avail // bkv_sz),
          cfgs.serve.pages_per_seq // bkv_p,
      ),
  )

  # 1. Align to lane == 0 for any partial step carried from the previous seq.
  k_cur: Any = jnp.int32(start_k_idx)
  if batch_size > 1:
    k_cur, q_carry = jax.lax.while_loop(
        lambda state: (state[0] < full_end_k) & (state[1].lane != 0),
        lambda state: (state[0] + 1, for_each_k_tile(state[0], state[1])),
        (k_cur, q_carry),
    )

  # 2. Bulk full-step interior loop (lane == 0, chunk-level flush).
  layout = cfgs.layout
  full_kv_in_wait = layout.tokens_to_wait_rows(
      batch_size * bkv_sz, layout.kv_bytes_per_token
  )
  full_q_in_wait = layout.tokens_to_wait_rows(
      batch_size * ctx.q_tokens, layout.q_bytes_per_token
  )

  def _bulk_body(state: tuple[Any, LoopCarry]) -> tuple[Any, LoopCarry]:
    k_start, carry = state
    avail_steps = (full_end_k - k_start) // batch_size
    chunk_steps = jnp.minimum(avail_steps, max_steps_ub - carry.step)

    def _full_step_body(step_offset, k_idx):
      step = carry.step + step_offset
      for lane in range(batch_size):
        _write_full_lane(ctx, step, lane, k_idx + lane)
      _write_step_wait_rows(
          ctx.schedule_ref,
          step,
          kv_in=full_kv_in_wait,
          q_in=full_q_in_wait,
      )
      return k_idx + batch_size

    k_next = jax.lax.fori_loop(0, chunk_steps, _full_step_body, k_start)
    next_carry = LoopCarry(
        carry.hbm_offset,
        carry.step + chunk_steps,
        jnp.int32(0),
        _StepTokens.zero(),
    )
    return k_next, _maybe_flush_chunk_to_hbm(
        next_carry,
        ctx.schedule_ref,
        ctx.schedule_hbm_ref,
        ctx.dma_sem,
        cfgs=cfgs,
    )

  k_cur, q_carry = jax.lax.while_loop(
      lambda state: state[0] + batch_size <= full_end_k,
      _bulk_body,
      (k_cur, q_carry),
  )

  # 3. Remaining (< batch_size) interior tiles + trailing boundary tiles.
  return jax.lax.fori_loop(k_cur, end_k_idx, for_each_k_tile, q_carry)


def _build_schedule(
    *,
    cu_q_lens_ref: jax.Ref,
    q_offsets_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    kv_new_lens_ref: jax.Ref,
    distribution_ref: jax.Ref,
    page_buf: paging.PageWindowBuffer,
    schedule_ref: schedule.RpaSchedule,
    schedule_hbm_ref: schedule.RpaSchedule,
    dma_sem: jax.Ref,
    scheduler: BaseScheduler,
    extra_refs: Sequence[jax.Ref],
    cfgs: configs.RpaConfigs,
) -> LoopCarry:
  """Walks active `(seq, q_tile, k_tile)` tuples and writes each tape slot."""
  start_seq_idx, end_seq_idx = cfgs.seq_range(distribution_ref)
  end_seq_idx = jnp.clip(end_seq_idx, 0, cfgs.serve.num_seqs)
  start_seq_idx = jnp.clip(start_seq_idx, 0, end_seq_idx)
  page_buf.start_window(
      page_buf.window_idx(start_seq_idx), start_seq_idx < end_seq_idx
  )
  max_kv_tokens = schedule.RpaSchedule.max_kv_tokens_per_seq(cfgs)

  @jax.named_scope("seq_loop")
  def for_each_seq(s_idx, seq_carry: LoopCarry) -> LoopCarry:
    q_hbm_start = jnp.clip(cu_q_lens_ref[s_idx], 0, cfgs.serve.total_q_tokens)
    q_hbm_end = jnp.clip(
        cu_q_lens_ref[s_idx + 1], q_hbm_start, cfgs.serve.total_q_tokens
    )
    if cfgs.mode == configs.RpaCase.DECODE:
      q_hbm_end = jnp.minimum(
          q_hbm_end, q_hbm_start + cfgs.serve.decode_query_size
      )
    q_len = q_hbm_end - q_hbm_start
    q_offset = q_offsets_ref[s_idx]
    min_kv_cache_len = -q_len if cfgs.serve.skip_kv_update else 0
    kv_cache_len = jnp.clip(
        kv_cache_lens_ref[s_idx], min_kv_cache_len, max_kv_tokens
    )
    kv_new_len = jnp.clip(kv_new_lens_ref[s_idx], 0, q_len)
    kv_len = jnp.clip(kv_cache_len + kv_new_len, 0, max_kv_tokens)
    num_q = pl.cdiv(q_len, cfgs.bq_sz)
    num_k = pl.cdiv(kv_len, cfgs.bkv_sz)
    seq_page_offset = page_buf.enter_seq(s_idx, start_seq_idx, end_seq_idx)

    @jax.named_scope("q_loop")
    def for_each_q_tile(q_idx, q_carry: LoopCarry) -> LoopCarry:
      q_hbm_src = q_hbm_start + q_idx * cfgs.bq_sz
      q_tokens = jnp.clip(q_hbm_end - q_hbm_src, 0, cfgs.bq_sz)
      start_k_idx, end_k_idx = _k_tile_range(
          q_idx, q_tokens, q_offset, kv_cache_len, num_k, cfgs=cfgs
      )

      @jax.named_scope("k_loop")
      def for_each_k_tile(k_idx, k_carry: LoopCarry) -> LoopCarry:
        step = k_carry.step
        lane = 0 if cfgs.batch_size == 1 else k_carry.lane
        q_seq_pos = scheduler.get_q_start(q_idx, q_offset, cfgs)
        k_seq_pos = scheduler.get_kv_start(k_idx, cfgs, extra_refs)

        # 1. Split KV tile [k_seq_pos, +bkv_sz) into cached prefix + new tokens.
        kv_left = kv_len - k_seq_pos
        kv_left_cache = (
            kv_left
            if cfgs.serve.skip_kv_update
            else jnp.maximum(kv_cache_len - k_seq_pos, 0)
        )
        kv_left_new = kv_left - kv_left_cache
        num_cached = jnp.minimum(kv_left_cache, cfgs.bkv_sz)
        num_new = jnp.minimum(cfgs.bkv_sz - num_cached, kv_left_new)
        first_wb_q_idx = jnp.maximum(0, k_seq_pos - kv_cache_len) // cfgs.bq_sz
        do_writeback = (num_new > 0) & (q_idx == first_wb_q_idx)
        new_kv_row = q_hbm_end - kv_left_new

        # 2. Write logical tile metadata & Q fetch descriptor.
        is_last_k = k_idx == end_k_idx - 1
        # CACHE_ONLY attends to the cached prefix. Non-causal attention (FULL
        # scope only) attends to the whole sequence, so its bound also keeps
        # queries off the stale tail of a partial last tile.
        kv_end = kv_cache_len if cfgs.model.causal else kv_len
        _write_tile_meta_and_q(
            schedule_ref,
            step=step,
            lane=lane,
            s_idx=s_idx,
            k_idx=k_idx,
            q_seq_pos=q_seq_pos,
            k_seq_pos=k_seq_pos,
            q_offset=q_offset,
            kv_end=kv_end,
            q_hbm_src=q_hbm_src,
            q_tokens=q_tokens,
            num_cached=num_cached,
            num_new=num_new,
            is_last_k=is_last_k,
            do_writeback=do_writeback,
            cfgs=cfgs,
        )

        # 3. Write KV cache fetches, new-KV fetch/writebacks, & stitch offsets.
        write_kv_fn = (
            _write_kv_seq_along_lane
            if cfgs.is_seq_along_lane
            else _write_kv_head_along_sublane
        )
        lane_kv_fetch_tokens, lane_kv_wb_tokens = write_kv_fn(
            schedule_ref,
            step=step,
            lane=lane,
            k_idx=k_idx,
            kv_left_cache=kv_left_cache,
            num_cached=num_cached,
            num_new=num_new,
            new_kv_row=new_kv_row,
            seq_page_offset=seq_page_offset,
            page_buf=page_buf,
            cfgs=cfgs,
        )
        lane_kv_wb = jnp.where(do_writeback, lane_kv_wb_tokens, 0)
        lane_o_wb = jnp.where(is_last_k, q_tokens, 0)
        if cfgs.batch_size == 1:
          tokens = _StepTokens(
              lane_kv_fetch_tokens, lane_kv_wb, q_tokens, lane_o_wb
          )
        else:
          tokens = _StepTokens(
              k_carry.tokens.kv_in + lane_kv_fetch_tokens,
              k_carry.tokens.kv_out + lane_kv_wb,
              k_carry.tokens.q_in + q_tokens,
              k_carry.tokens.o_out + lane_o_wb,
          )
        k_carry = LoopCarry(k_carry.hbm_offset, step, lane, tokens)
        return _advance_carry(
            k_carry, schedule_ref, schedule_hbm_ref, dma_sem, cfgs=cfgs
        )

      max_k_tiles = cfgs.serve.pages_per_seq // cfgs.bkv_p
      if cfgs.model.sliding_window is not None:
        max_k_tiles = min(
            max_k_tiles,
            pl.cdiv(cfgs.model.sliding_window, cfgs.bkv_sz),
        )
      uses_default_pos_hooks = (
          type(scheduler).get_q_start is BaseScheduler.get_q_start
          and type(scheduler).get_kv_start is BaseScheduler.get_kv_start
      )
      can_fast_interior = (
          not cfgs.is_seq_along_lane
          and not page_buf.ownership.is_striped
          and cfgs.serve.attention_scope
          != configs.AttentionScope.NEW_TOKENS_ONLY
          and cfgs.bkv_p_cache == cfgs.bkv_p
          and uses_default_pos_hooks
          # Strict `>`: the last K tile is always excluded from the bulk loop.
          and max_k_tiles > cfgs.batch_size
      )
      if not can_fast_interior:
        return jax.lax.fori_loop(
            start_k_idx, end_k_idx, for_each_k_tile, q_carry
        )
      ctx = _QTileContext(
          s_idx=s_idx,
          q_offset=q_offset,
          q_hbm_src=q_hbm_src,
          q_tokens=q_tokens,
          q_seq_pos=q_idx * cfgs.bq_sz + q_offset,
          kv_cache_len=kv_cache_len,
          kv_len=kv_len,
          kv_end=kv_cache_len if cfgs.model.causal else kv_len,
          seq_page_offset=seq_page_offset,
          page_buf=page_buf,
          schedule_ref=schedule_ref,
          schedule_hbm_ref=schedule_hbm_ref,
          dma_sem=dma_sem,
          cfgs=cfgs,
      )
      return _schedule_bulk_interior(
          ctx,
          start_k_idx=start_k_idx,
          end_k_idx=end_k_idx,
          q_carry=q_carry,
          for_each_k_tile=for_each_k_tile,
      )

    return jax.lax.fori_loop(0, num_q, for_each_q_tile, seq_carry)

  zero = jnp.int32(0)
  return jax.lax.fori_loop(
      start_seq_idx,
      end_seq_idx,
      for_each_seq,
      LoopCarry(zero, zero, zero, _StepTokens.zero()),
  )


def tile_is_interior(
    *,
    causal_offset: jax.Array | int,
    q_tokens: jax.Array | int,
    num_cached: jax.Array | int,
    num_new: jax.Array | int,
    k_min: jax.Array | int,
    k_max: jax.Array | int,
    is_last_k: jax.Array | bool,
    do_writeback: jax.Array | bool,
    cfgs: configs.RpaConfigs,
) -> jax.Array | bool:
  """Whether every key is visible with no KV stitch, writeback, or commit."""
  if not cfgs.enable_interior_step:
    return False
  has_boundary: jax.Array | bool = (
      is_last_k | do_writeback | (num_cached + num_new < cfgs.bkv_sz)
  )
  if cfgs.is_seq_along_lane:
    has_boundary = has_boundary | (num_new > 0)
  if not cfgs.model.causal:
    has_boundary = has_boundary | (k_max < cfgs.bkv_sz)
  else:
    # Causal: q >= k + causal_offset for all q >= 0, k < bkv_sz
    # iff causal_offset <= -(bkv_sz - 1).
    has_boundary = has_boundary | (causal_offset > -(cfgs.bkv_sz - 1))
    if (sw := cfgs.model.sliding_window) is not None:
      # Window: q < k + causal_offset + sw for all q < q_tokens, k >= 0
      # iff causal_offset >= q_tokens - sw.
      has_boundary = has_boundary | (causal_offset < q_tokens - sw)
    scope = cfgs.serve.attention_scope
    if scope == configs.AttentionScope.NEW_TOKENS_ONLY:
      has_boundary = has_boundary | (k_min > 0)
    elif scope == configs.AttentionScope.CACHE_ONLY:
      has_boundary = has_boundary | (k_max < cfgs.bkv_sz)
  return (
      not has_boundary
      if isinstance(has_boundary, bool)
      else jnp.logical_not(has_boundary)
  )


def _k_tile_range(
    q_idx: jax.Array,
    q_tokens: jax.Array,
    q_offset: jax.Array,
    kv_cache_len: jax.Array,
    num_k: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
) -> tuple[int | jax.Array, jax.Array]:
  """Returns the active KV block range `[start_k_idx, end_k_idx)` for `q_idx`."""
  start_k_idx: int | jax.Array = 0
  if (sliding_window := cfgs.model.sliding_window) is not None:
    sw_start_idx = q_offset + q_idx * cfgs.bq_sz - sliding_window + 1
    start_k_idx = jnp.maximum(0, sw_start_idx) // cfgs.bkv_sz

  end_k_idx = get_end_k_idx(
      q_offset=q_offset,
      q_idx=q_idx,
      q_tokens=q_tokens,
      num_k=num_k,
      cfgs=cfgs,
  )

  if cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
    start_k_idx = jnp.maximum(start_k_idx, kv_cache_len // cfgs.bkv_sz)

  return start_k_idx, end_k_idx


def get_end_k_idx(
    *,
    q_offset: jax.Array | int,
    q_idx: jax.Array | int,
    q_tokens: jax.Array | int,
    num_k: jax.Array | int,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
  """Returns one past the last KV block a Q block attends to.

  Causal attention stops at the block holding the Q block's last query
  position. Non-causal attention reads all of the sequence's KV blocks.
  """
  if not cfgs.model.causal:
    return jnp.asarray(num_k)
  end_k_idx_causal = (
      q_offset + q_idx * cfgs.bq_sz + q_tokens - 1
  ) // cfgs.bkv_sz + 1
  return jnp.minimum(num_k, end_k_idx_causal)


def _advance_carry(
    carry: LoopCarry,
    schedule_ref: schedule.RpaSchedule,
    schedule_hbm_ref: schedule.RpaSchedule,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
) -> LoopCarry:
  """Writes waits on step end, advances `(step, lane)`, and flushes if full."""
  zero = jnp.int32(0)
  zero_tokens = _StepTokens.zero()
  if cfgs.batch_size == 1:
    _write_step_waits(schedule_ref, carry.step, carry.tokens, cfgs=cfgs)
    next_step = carry.step + 1
    next_lane = zero
    next_tokens = zero_tokens
  else:
    raw_lane = carry.lane + 1
    wrap = raw_lane == cfgs.batch_size

    @pl.when(wrap)
    def _write_waits():
      _write_step_waits(schedule_ref, carry.step, carry.tokens, cfgs=cfgs)

    next_step = jnp.where(wrap, carry.step + 1, carry.step)
    next_lane = jnp.where(wrap, zero, raw_lane)
    next_tokens = jax.tree.map(lambda t: jnp.where(wrap, zero, t), carry.tokens)

  return _maybe_flush_chunk_to_hbm(
      LoopCarry(carry.hbm_offset, next_step, next_lane, next_tokens),
      schedule_ref,
      schedule_hbm_ref,
      dma_sem,
      cfgs=cfgs,
  )


def _new_kv_page_spans(
    num_cached: jax.Array,
    num_new: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
) -> list[tuple[jax.Array, jax.Array]]:
  """Splits new KV tokens `[num_cached, +num_new)` into `(vmem_dst, count)` per page."""
  page_size = cfgs.serve.page_size
  spans = []
  if cfgs.bkv_p_new < cfgs.bkv_p:
    curr_vmem = num_cached
    curr_rem = num_new
    for _ in range(cfgs.bkv_p_new):
      slot_start = (curr_vmem // page_size) * page_size
      slot_end = slot_start + page_size
      dma_sz = jnp.minimum(curr_rem, slot_end - curr_vmem)
      dma_sz = jnp.where(curr_rem > 0, dma_sz, 0)
      spans.append((curr_vmem, dma_sz))
      curr_vmem += dma_sz
      curr_rem = jnp.maximum(0, curr_rem - dma_sz)
  else:
    for i in range(cfgs.bkv_p):
      slot_start = i * page_size
      slot_end = slot_start + page_size
      vmem_dst = jnp.maximum(slot_start, num_cached)
      end_in_slot = jnp.minimum(slot_end, num_cached + num_new)
      dma_sz = jnp.maximum(0, end_in_slot - vmem_dst)
      spans.append((vmem_dst, dma_sz))
  return spans


def _write_kv_seq_along_lane(
    schedule_ref: schedule.RpaSchedule,
    *,
    step: Any,
    lane: Any,
    k_idx: Any,
    kv_left_cache: jax.Array,
    num_cached: jax.Array,
    num_new: jax.Array,
    new_kv_row: jax.Array,
    seq_page_offset: Any,
    page_buf: paging.PageWindowBuffer,
    cfgs: configs.RpaConfigs,
) -> tuple[jax.Array, jax.Array]:
  """Writes `SEQ_ALONG_LANE` cache fetches, new-KV fetch, stitch, & writebacks.

  Returns `(kv_in_tokens, unmasked_kv_wb_tokens)`, where the caller gates the
  second count on `do_writeback`.
  """
  align = cfgs.kv_token_align
  k_seq_pos = k_idx * cfgs.bkv_sz
  kv_p_start = k_idx * cfgs.bkv_p
  staged_vmem = utils.align_to(num_cached, align)

  # 1. Cached page fetches (kept under NEW_TOKENS_ONLY on owned pages for RMW).
  kv_in_tokens = jnp.int32(0)
  for i in range(cfgs.bkv_p_cache):
    vmem_dst = i << cfgs.serve.page_size_log2
    dma_sz = jnp.clip(kv_left_cache - vmem_dst, 0, cfgs.serve.page_size)
    logical_p = kv_p_start + i
    if page_buf.ownership.is_striped:
      dma_sz = jnp.where(page_buf.owns(logical_p), dma_sz, 0)
    aligned_sz = utils.align_to(dma_sz, align)
    cache_dma = schedule_ref.dma_kv_cache[step, lane, i]
    cache_dma.src_hbm = page_buf.phys_page(seq_page_offset, logical_p)
    cache_dma.length = aligned_sz
    kv_in_tokens = kv_in_tokens + aligned_sz

  # 2. Coalesced 128-lane new-token fetch (carried on record 0).
  fetch_src, _, raw_fetch_len = utils.align_span(new_kv_row, num_new, align)
  slot0_fetch_len = jnp.where(num_new > 0, raw_fetch_len, 0)
  kv_in_tokens = kv_in_tokens + slot0_fetch_len

  # 3. Stitch offsets (roll staged new tokens back to `num_cached`).
  meta = typing.cast(
      schedule.SeqAlongLaneTileMeta, schedule_ref.tile_meta[step, lane]
  )
  meta.stitch_dst = num_cached
  meta.stitch_src = staged_vmem + (new_kv_row % align)
  meta.stitch_len = num_new

  # 4. Per-page RMW writebacks (widened to 128-lane tiles).
  kv_out_tokens = jnp.int32(0)
  for i, (vmem_dst, dma_sz) in enumerate(
      _new_kv_page_spans(num_cached, num_new, cfgs=cfgs)
  ):
    dma_entry = schedule_ref.dma_kv_new[step, lane, i]
    # Record 0 carries the coalesced fetch; subsequent records carry 0.
    dma_entry.fetch_hbm = fetch_src if i == 0 else 0
    dma_entry.fetch_vmem = staged_vmem if i == 0 else 0
    fetch_len = slot0_fetch_len if i == 0 else 0

    tok_idx = k_seq_pos + vmem_dst
    logical_p = jnp.minimum(
        tok_idx >> cfgs.serve.page_size_log2, page_buf.max_logical_page
    )
    page_offset = tok_idx & cfgs.serve.page_size_mask
    dst, lead, wb_len = utils.align_span(page_offset, dma_sz, align)
    phys_page = page_buf.phys_page(seq_page_offset, logical_p)
    dma_entry.wb_hbm = (phys_page << cfgs.serve.page_size_log2) | dst
    dma_entry.wb_vmem = vmem_dst - lead
    wb_cond = (dma_sz > 0) & page_buf.owns(logical_p)
    actual_wb = jnp.where(wb_cond, wb_len, 0)
    dma_entry.set_lens(fetch_len, actual_wb)
    kv_out_tokens = kv_out_tokens + actual_wb
  return kv_in_tokens, kv_out_tokens


def _write_kv_head_along_sublane(
    schedule_ref: schedule.RpaSchedule,
    *,
    step: Any,
    lane: Any,
    k_idx: Any,
    kv_left_cache: jax.Array,
    num_cached: jax.Array,
    num_new: jax.Array,
    new_kv_row: jax.Array,
    seq_page_offset: Any,
    page_buf: paging.PageWindowBuffer,
    cfgs: configs.RpaConfigs,
) -> tuple[jax.Array, jax.Array]:
  """Writes `HEAD_ALONG_SUBLANE` cache fetches and token-exact writebacks.

  Returns `(kv_in_tokens, unmasked_kv_wb_tokens)`, where the caller gates the
  second count on `do_writeback`.
  """
  k_seq_pos = k_idx * cfgs.bkv_sz
  kv_p_start = k_idx * cfgs.bkv_p

  # 1. Per-page KV-cache fetches.
  kv_in_tokens = jnp.int32(0)
  for i in range(cfgs.bkv_p_cache):
    vmem_dst = i << cfgs.serve.page_size_log2
    logical_p = kv_p_start + i
    src_hbm = page_buf.phys_page(seq_page_offset, logical_p)
    if cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
      dma_sz = 0
    else:
      dma_sz = jnp.clip(kv_left_cache - vmem_dst, 0, cfgs.serve.page_size)
      if page_buf.ownership.is_striped:
        dma_sz = jnp.where(page_buf.owns(logical_p), dma_sz, 0)
    cache_dma = schedule_ref.dma_kv_cache[step, lane, i]
    cache_dma.src_hbm = src_hbm
    cache_dma.length = dma_sz
    kv_in_tokens = kv_in_tokens + dma_sz

  # 2. Per-page token-exact new-KV fetch & writebacks.
  kv_out_tokens = jnp.int32(0)
  for i, (vmem_dst, dma_sz) in enumerate(
      _new_kv_page_spans(num_cached, num_new, cfgs=cfgs)
  ):
    dma_entry = schedule_ref.dma_kv_new[step, lane, i]
    tok_idx = k_seq_pos + vmem_dst
    logical_p = jnp.minimum(
        tok_idx >> cfgs.serve.page_size_log2, page_buf.max_logical_page
    )
    page_offset = tok_idx & cfgs.serve.page_size_mask
    phys_page = page_buf.phys_page(seq_page_offset, logical_p)
    dst_hbm = (phys_page << cfgs.serve.page_size_log2) | page_offset
    if page_buf.ownership.is_striped:
      wb_len = jnp.where(page_buf.owns(logical_p), dma_sz, jnp.int32(0))
    else:
      wb_len = dma_sz

    dma_entry.fetch_hbm = new_kv_row
    dma_entry.fetch_vmem = vmem_dst
    dma_entry.wb_hbm = dst_hbm
    dma_entry.wb_vmem = vmem_dst
    dma_entry.set_lens(dma_sz, wb_len)
    kv_in_tokens = kv_in_tokens + dma_sz
    kv_out_tokens = kv_out_tokens + wb_len
  return kv_in_tokens, kv_out_tokens
