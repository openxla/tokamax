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
"""Readable CPU reference oracle for `RpaSchedule` generation."""

from collections.abc import Sequence
import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import paging
from tokamax._src.ops.batched_rpa.kernel import schedule
from tokamax._src.ops.batched_rpa.kernel import scheduler as scheduler_lib
from tokamax._src.ops.batched_rpa.kernel import utils


@dataclasses.dataclass(frozen=True)
class _Tile:
  """One active `(seq, q_block, k_block)` unit of attention work."""

  seq_idx: int
  q_block: int
  k_block: int
  is_last_k: bool
  q_start_row: int  # start row of this Q block in packed q_hbm
  q_end_row: int  # exclusive end row of the whole sequence in packed q_hbm
  q_tokens: int
  q_offset: int
  kv_cache_len: int
  kv_len: int


def generate_rpa_metadata_ref(
    cu_q_lens: jax.typing.ArrayLike,
    q_offsets: jax.typing.ArrayLike,
    kv_cache_lens: jax.typing.ArrayLike,
    kv_new_lens: jax.typing.ArrayLike,
    distribution: jax.typing.ArrayLike,
    cfgs: configs.RpaConfigs,
    *,
    scheduler: scheduler_lib.BaseScheduler,
    extra_scalars: Sequence[Any] = (),
) -> schedule.RpaSchedule:
  """Pure-Python CPU oracle producing a bit-exact `RpaSchedule`."""
  cu_q = _to_ints(cu_q_lens)
  q_offs = _to_ints(q_offsets)
  kv_cache = _to_ints(kv_cache_lens)
  kv_new = _to_ints(kv_new_lens)
  ownership = _cpu_ownership(scheduler, extra_scalars)

  tiles = _enumerate_tiles(cu_q, q_offs, kv_cache, kv_new, distribution, cfgs)
  sched = _allocate_schedule(len(tiles), cfgs)
  for slot, tile in enumerate(tiles):
    step, lane = divmod(slot, cfgs.batch_size)
    _fill_tile_slot(
        sched,
        step,
        lane,
        tile,
        ownership,
        scheduler,
        extra_scalars,
        cfgs,
    )
  _fill_step_waits(sched, cfgs)
  _fill_page_prefetch_sources(sched, cfgs)

  return schedule.RpaSchedule.from_buffers(
      jnp.asarray(sched.data, dtype=jnp.int32),
      jnp.asarray(sched.actual_steps, dtype=jnp.int32),
      cfgs,
  )


# ---------------------------------------------------------------------------
# 1. Enumerate active (seq, q_block, k_block) work units
# ---------------------------------------------------------------------------


def _enumerate_tiles(
    cu_q: list[int],
    q_offsets: list[int],
    kv_cache_lens: list[int],
    kv_new_lens: list[int],
    distribution: jax.typing.ArrayLike,
    cfgs: configs.RpaConfigs,
) -> list[_Tile]:
  """Walks active sequences, Q blocks, and K blocks in schedule order."""
  start_seq, end_seq = (
      int(x) for x in cfgs.seq_range(jnp.asarray(distribution, dtype=jnp.int32))
  )
  tiles: list[_Tile] = []
  for s in range(start_seq, end_seq):
    q_seq_start, q_seq_end = cu_q[s], cu_q[s + 1]
    q_len = q_seq_end - q_seq_start
    kv_cache_len = kv_cache_lens[s]
    kv_len = kv_cache_len + kv_new_lens[s]
    num_q = _cdiv(q_len, cfgs.bq_sz)
    num_k = _cdiv(kv_len, cfgs.bkv_sz)
    for q_block in range(num_q):
      q_start_row = q_seq_start + q_block * cfgs.bq_sz
      q_tokens = min(cfgs.bq_sz, max(0, q_seq_end - q_start_row))
      start_k, end_k = _active_k_range(
          q_block, q_tokens, q_offsets[s], kv_cache_len, num_k, cfgs
      )
      for k_block in range(start_k, end_k):
        tiles.append(
            _Tile(
                seq_idx=s,
                q_block=q_block,
                k_block=k_block,
                is_last_k=(k_block == end_k - 1),
                q_start_row=q_start_row,
                q_end_row=q_seq_end,
                q_tokens=q_tokens,
                q_offset=q_offsets[s],
                kv_cache_len=kv_cache_len,
                kv_len=kv_len,
            )
        )
  return tiles


def _active_k_range(
    q_block: int,
    q_tokens: int,
    q_offset: int,
    kv_cache_len: int,
    num_k: int,
    cfgs: configs.RpaConfigs,
) -> tuple[int, int]:
  """Returns `[start_k, end_k)` KV blocks attended by `q_block`."""
  q_first_pos = q_offset + q_block * cfgs.bq_sz
  q_last_pos = q_first_pos + q_tokens - 1

  start_k = 0
  if (window := cfgs.model.sliding_window) is not None:
    start_k = max(0, q_first_pos - window + 1) // cfgs.bkv_sz
  if cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
    start_k = max(start_k, kv_cache_len // cfgs.bkv_sz)

  end_k = (
      min(num_k, q_last_pos // cfgs.bkv_sz + 1) if cfgs.model.causal else num_k
  )
  return start_k, end_k


# ---------------------------------------------------------------------------
# 2. Populate one (step, lane) slot: metadata, Q DMA, page window, KV DMAs
# ---------------------------------------------------------------------------


def _fill_tile_slot(
    sched: schedule.RpaSchedule,
    step: int,
    lane: int,
    tile: _Tile,
    ownership: paging.PageOwnership,
    scheduler: scheduler_lib.BaseScheduler,
    extra_scalars: Sequence[Any],
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes all per-lane descriptors for one `_Tile`."""
  q_pos = _q_start_pos(tile, scheduler, cfgs)
  k_pos = _k_start_pos(tile, scheduler, extra_scalars, cfgs)

  # Split [k_pos, k_pos + bkv_sz) into cached prefix and newly appended tokens.
  kv_left = tile.kv_len - k_pos
  kv_left_cache = (
      kv_left
      if cfgs.serve.skip_kv_update
      else max(tile.kv_cache_len - k_pos, 0)
  )
  kv_left_new = kv_left - kv_left_cache
  num_cached = min(kv_left_cache, cfgs.bkv_sz)
  num_new = min(cfgs.bkv_sz - num_cached, kv_left_new)
  first_wb_q_block = max(0, k_pos - tile.kv_cache_len) // cfgs.bq_sz
  do_writeback = num_new > 0 and tile.q_block == first_wb_q_block
  new_kv_row = tile.q_end_row - kv_left_new

  _fill_meta_and_q(
      sched,
      step,
      lane,
      tile,
      q_pos,
      k_pos,
      num_cached,
      num_new,
      do_writeback,
      cfgs,
  )
  page_src, page_base = _page_window(step, lane, tile, ownership, cfgs)
  sched.dma_page[step, lane].src_hbm = page_src
  _fill_cached_kv_dmas(
      sched, step, lane, tile, kv_left_cache, page_base, ownership, cfgs
  )
  if cfgs.is_seq_along_lane:
    _fill_new_kv_seq_along_lane(
        sched,
        step,
        lane,
        k_pos,
        num_cached,
        num_new,
        new_kv_row,
        page_base,
        ownership,
        cfgs,
    )
  else:
    _fill_new_kv_head_along_sublane(
        sched,
        step,
        lane,
        k_pos,
        num_cached,
        num_new,
        new_kv_row,
        page_base,
        ownership,
        cfgs,
    )


def _fill_meta_and_q(
    sched: schedule.RpaSchedule,
    step: int,
    lane: int,
    tile: _Tile,
    q_pos: int,
    k_pos: int,
    num_cached: int,
    num_new: int,
    do_writeback: bool,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes `TileMeta` and `QFetchDma` for `(step, lane)`."""
  kv_end = tile.kv_cache_len if cfgs.model.causal else tile.kv_len
  causal_offset = k_pos - q_pos
  k_min = tile.q_offset - k_pos
  k_max = kv_end - k_pos
  is_interior = bool(
      scheduler_lib.tile_is_interior(
          causal_offset=causal_offset,
          q_tokens=tile.q_tokens,
          num_cached=num_cached,
          num_new=num_new,
          k_min=k_min,
          k_max=k_max,
          is_last_k=tile.is_last_k,
          do_writeback=do_writeback,
          cfgs=cfgs,
      )
  )
  meta = sched.tile_meta[step, lane]
  meta.s_idx = tile.seq_idx
  meta.is_last_k = int(tile.is_last_k)
  meta.set_flags(do_writeback, is_interior)
  meta.causal_offset = causal_offset
  meta.k_min = k_min
  meta.k_max = k_max
  if cfgs.serve.has_page_bitmask:
    meta.k_idx = tile.k_block

  q_dma = sched.dma_q[step, lane]
  q_dma.src_hbm = tile.q_start_row
  q_dma.length = tile.q_tokens


def _page_window(
    step: int,
    lane: int,
    tile: _Tile,
    ownership: paging.PageOwnership,
    cfgs: configs.RpaConfigs,
) -> tuple[int, int]:
  """Returns the HBM start and SMEM row base of the page window of `tile`.

  The attention kernel streams the window from `page_indices` at the HBM start.
  The SMEM row base is the page buffer index where the sequence's page row would
  start.
  """
  serve = cfgs.serve
  num_lanes = cfgs.layout.num_lanes
  window_len = cfgs.page_window_len
  row_start = tile.seq_idx * serve.pages_per_seq
  first = row_start + _local_page(tile.k_block * cfgs.bkv_p, ownership, serve)
  src_hbm = min(
      first // num_lanes * num_lanes, cfgs.padded_num_page_indices - window_len
  )
  # Page buffer slots rotate with the step inside each schedule chunk.
  chunk_step = step % schedule.RpaSchedule.max_steps_ub(cfgs)
  slot = chunk_step % cfgs.page_buffer_slots
  window_base = (slot * cfgs.batch_size + lane) * window_len
  return src_hbm, window_base + row_start - src_hbm


def _fill_cached_kv_dmas(
    sched: schedule.RpaSchedule,
    step: int,
    lane: int,
    tile: _Tile,
    kv_left_cache: int,
    page_base: int,
    ownership: paging.PageOwnership,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes `CacheFetchDma` entries for cached pages in this KV tile."""
  serve = cfgs.serve
  skip_cache = (
      not cfgs.is_seq_along_lane
      and serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
  )
  for i in range(cfgs.bkv_p_cache):
    vmem_dst = i * serve.page_size
    logical_page = tile.k_block * cfgs.bkv_p + i
    if skip_cache or (
        ownership.is_striped and not ownership.owns(logical_page)
    ):
      length = 0
    else:
      length = min(serve.page_size, max(0, kv_left_cache - vmem_dst))
    if cfgs.is_seq_along_lane:
      length = int(utils.align_to(length, cfgs.kv_token_align))

    dma = sched.dma_kv_cache[step, lane, i]
    dma.page_smem = _page_smem(page_base, logical_page, ownership, serve)
    dma.length = length


def _fill_new_kv_head_along_sublane(
    sched: schedule.RpaSchedule,
    step: int,
    lane: int,
    k_pos: int,
    num_cached: int,
    num_new: int,
    new_kv_row: int,
    page_base: int,
    ownership: paging.PageOwnership,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes token-exact `NewKvDma` entries for `HEAD_ALONG_SUBLANE`."""
  serve = cfgs.serve
  max_page = ownership.max_logical_pages(serve.pages_per_seq) - 1
  for i, (vmem_dst, count) in enumerate(
      _new_kv_spans(num_cached, num_new, cfgs)
  ):
    tok_pos = k_pos + vmem_dst
    logical_page = min(tok_pos // serve.page_size, max_page)
    page_offset = tok_pos % serve.page_size
    page_smem = _page_smem(page_base, logical_page, ownership, serve)
    wb_len = (
        count
        if (not ownership.is_striped or ownership.owns(logical_page))
        else 0
    )

    dma = sched.dma_kv_new[step, lane, i]
    dma.fetch_hbm = new_kv_row
    dma.fetch_vmem = vmem_dst
    dma.wb_page_smem = (page_smem << serve.page_size_log2) | page_offset
    dma.wb_vmem = vmem_dst
    dma.set_lens(count, wb_len)


def _fill_new_kv_seq_along_lane(
    sched: schedule.RpaSchedule,
    step: int,
    lane: int,
    k_pos: int,
    num_cached: int,
    num_new: int,
    new_kv_row: int,
    page_base: int,
    ownership: paging.PageOwnership,
    cfgs: configs.RpaConfigs,
) -> None:
  """Writes lane-aligned `NewKvDma` & VMEM stitch offsets for `SEQ_ALONG_LANE`."""
  serve = cfgs.serve
  align = cfgs.kv_token_align
  max_page = ownership.max_logical_pages(serve.pages_per_seq) - 1

  staged_vmem = int(utils.align_to(num_cached, align))
  fetch_src, _, raw_fetch_len = utils.align_span(new_kv_row, num_new, align)
  fetch_len = int(raw_fetch_len) if num_new > 0 else 0

  meta = sched.tile_meta[step, lane]
  meta.stitch_dst = num_cached
  meta.stitch_src = staged_vmem + (new_kv_row % align)
  meta.stitch_len = num_new

  for i, (vmem_dst, count) in enumerate(
      _new_kv_spans(num_cached, num_new, cfgs)
  ):
    tok_pos = k_pos + vmem_dst
    logical_page = min(tok_pos // serve.page_size, max_page)
    page_offset = tok_pos % serve.page_size
    wb_dst, lead, wb_len = utils.align_span(page_offset, count, align)
    page_smem = _page_smem(page_base, logical_page, ownership, serve)
    wb_ok = count > 0 and bool(ownership.owns(logical_page))

    dma = sched.dma_kv_new[step, lane, i]
    dma.fetch_hbm = int(fetch_src) if i == 0 else 0
    dma.fetch_vmem = staged_vmem if i == 0 else 0
    dma.wb_page_smem = (page_smem << serve.page_size_log2) | int(wb_dst)
    dma.wb_vmem = vmem_dst - int(lead)
    dma.set_lens(fetch_len if i == 0 else 0, int(wb_len) if wb_ok else 0)


# ---------------------------------------------------------------------------
# 3. Per-step DMA wait rows, header & small pure helpers
# ---------------------------------------------------------------------------


def _fill_step_waits(
    sched: schedule.RpaSchedule, cfgs: configs.RpaConfigs
) -> None:
  """Sums DMA tokens across lanes for each step and converts to wait rows."""
  layout = cfgs.layout
  for step in range(int(sched.actual_steps[0])):
    kv_in = kv_out = q_in = o_out = 0
    for lane in range(cfgs.batch_size):
      meta = sched.tile_meta[step, lane]
      kv_in += sum(
          int(sched.dma_kv_cache[step, lane, i].length)
          for i in range(cfgs.bkv_p_cache)
      )
      for i in range(cfgs.bkv_p_new):
        dma = sched.dma_kv_new[step, lane, i]
        kv_in += int(dma.fetch_len)
        if meta.has_writeback:
          kv_out += int(dma.wb_len)
      q_tokens = int(sched.dma_q[step, lane].length)
      q_in += q_tokens
      if meta.is_final_k:
        o_out += q_tokens

    waits = sched.waits[step]
    waits.kv_in = layout.tokens_to_wait_rows(kv_in, layout.kv_bytes_per_token)
    waits.kv_out = layout.tokens_to_wait_rows(kv_out, layout.kv_bytes_per_token)
    waits.q_in = layout.tokens_to_wait_rows(q_in, layout.q_bytes_per_token)
    waits.o_out = layout.tokens_to_wait_rows(o_out, layout.o_bytes_per_token)
    waits.lse_out = layout.tokens_to_wait_rows(
        o_out, layout.lse_bytes_per_token
    )


def _fill_page_prefetch_sources(
    sched: schedule.RpaSchedule, cfgs: configs.RpaConfigs
) -> None:
  """Copies the page window sources of the prefetched steps into the header."""
  steps = min(int(sched.actual_steps[0]), cfgs.page_prefetch_steps)
  for i in range(steps * cfgs.batch_size):
    step, lane = divmod(i, cfgs.batch_size)
    sched.actual_steps[1 + i] = sched.dma_page[step, lane].src_hbm


def _allocate_schedule(
    num_tiles: int, cfgs: configs.RpaConfigs
) -> schedule.RpaSchedule:
  """Allocates a zeroed NumPy `RpaSchedule` and marks unused tail lanes empty."""
  actual_steps = _cdiv(num_tiles, cfgs.batch_size)
  words_per_step = schedule.RpaSchedule.bytes_per_step(cfgs) // 4
  data = np.zeros((actual_steps * words_per_step,), dtype=np.int32)
  header = np.zeros((schedule.RpaSchedule.header_words(cfgs),), dtype=np.int32)
  header[0] = actual_steps
  sched = schedule.RpaSchedule.from_buffers(data, header, cfgs)
  if actual_steps > 0 and (used := num_tiles % cfgs.batch_size) != 0:
    for lane in range(used, cfgs.batch_size):
      sched.clear_slot(actual_steps - 1, lane)
  return sched


def _new_kv_spans(
    num_cached: int, num_new: int, cfgs: configs.RpaConfigs
) -> list[tuple[int, int]]:
  """Splits `[num_cached, num_cached + num_new)` into per-page `(vmem_dst, count)`."""
  page_size = cfgs.serve.page_size
  if cfgs.bkv_p_new == cfgs.bkv_p:
    spans = []
    for i in range(cfgs.bkv_p):
      start = max(i * page_size, num_cached)
      end = min((i + 1) * page_size, num_cached + num_new)
      spans.append((start, max(0, end - start)))
    return spans

  spans = []
  pos, rem = num_cached, num_new
  for _ in range(cfgs.bkv_p_new):
    page_end = (pos // page_size + 1) * page_size
    count = min(rem, page_end - pos) if rem > 0 else 0
    spans.append((pos, count))
    pos += count
    rem -= count
  return spans


def _local_page(
    logical_page: int,
    ownership: paging.PageOwnership,
    serve: configs.ServingConfigs,
) -> int:
  """Maps `logical_page` to its clamped slot in the sequence's page row."""
  return min(int(ownership.local_page(logical_page)), serve.pages_per_seq - 1)


def _page_smem(
    page_base: int,
    logical_page: int,
    ownership: paging.PageOwnership,
    serve: configs.ServingConfigs,
) -> int:
  """Returns the page buffer SMEM index holding `logical_page`'s page ID."""
  return page_base + _local_page(logical_page, ownership, serve)


def _q_start_pos(
    tile: _Tile,
    scheduler: scheduler_lib.BaseScheduler,
    cfgs: configs.RpaConfigs,
) -> int:
  if type(scheduler).get_q_start is scheduler_lib.BaseScheduler.get_q_start:
    return tile.q_block * cfgs.bq_sz + tile.q_offset
  return int(
      scheduler.get_q_start(
          jnp.int32(tile.q_block), jnp.int32(tile.q_offset), cfgs
      )
  )


def _k_start_pos(
    tile: _Tile,
    scheduler: scheduler_lib.BaseScheduler,
    extra_scalars: Sequence[Any],
    cfgs: configs.RpaConfigs,
) -> int:
  if type(scheduler).get_kv_start is scheduler_lib.BaseScheduler.get_kv_start:
    return tile.k_block * cfgs.bkv_sz
  return int(
      scheduler.get_kv_start(jnp.int32(tile.k_block), cfgs, extra_scalars)
  )


def _cpu_ownership(
    scheduler: scheduler_lib.BaseScheduler, extra_scalars: Sequence[Any]
) -> paging.PageOwnership:
  raw = scheduler.page_ownership(extra_scalars)
  return paging.PageOwnership(
      group_size=raw.group_size, rank=int(np.asarray(raw.rank).item())
  )


def _to_ints(arr: jax.typing.ArrayLike) -> list[int]:
  return np.asarray(arr, dtype=np.int32).tolist()


def _cdiv(a: int, b: int) -> int:
  return (a + b - 1) // b
