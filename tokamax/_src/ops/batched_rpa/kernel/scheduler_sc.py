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
"""SparseCore metadata planner kernel producing bit-exact `RpaSchedule` tapes.

Parallelizes `(seq, q_tile, k_tile)` schedule generation across all SparseCore
vector subcores (`core x subcore`). Each subcore:
  1. Pulls sequence metadata directly from HBM (using hardware indirect gather
     for small/unaligned inputs so no TensorCore pre-padding is emitted).
  2. Builds a compact `(seq, q_tile)` prefix-sum table of KV-tile counts in
     VMEM (vectorized 16-lane Kogge-Stone scan for single-Q-block decode).
  3. Processes strided chunks of `chunk_steps` schedule steps in parallel:
     - Phase A computes tile metadata & Q fetch descriptors while overlapping a
       right-sized 3-tier async `page_indices` DMA.
     - Phase B resolves physical pages (via VMEM window gather, with an HBM
       indirect-gather fallback for sparse sequence spans) and scatters
       `CacheFetchDma` / `NewKvDma` records directly into a single flat step
       tape in VMEM.
     - Phase C reduces per-step DMA wait row counts and flushes the entire
       chunk tape to `RpaSchedule.data` in HBM with one contiguous DMA.
"""

from collections.abc import Sequence
import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import schedule
from tokamax._src.ops.batched_rpa.kernel import utils

# TPU SparseCore int32 SIMD width.
SC_LANES = 16
# Minimum contiguous HBM DMA alignment in int32 words (32B on TPU v7x; derived
# dynamically from `sc_info.dma_granule_size_bytes` for Gen 8 64B granules).
_MIN_DMA_ALIGN_WORDS = 8

# Default chunk sizes (in schedule steps) per worker iteration.
_DEFAULT_CHUNK_STEPS_DECODE = 8
_DEFAULT_CHUNK_STEPS_MIXED_FULL = 16
_DEFAULT_CHUNK_STEPS_MIXED_SWA = 8

# Maximum sliding page_indices window in sequences per subcore.
_MAX_WIN_SEQS = 16
# Unroll page loops only up to this page count to keep SC IMEM compact.
_MAX_UNROLL_PAGES = 16
# Fraction of per-subcore VMEM budget allocated to explicit scratch buffers,
# leaving headroom for compiler temporaries and vector registers.
_VMEM_BUDGET_FRACTION = 0.80


def _next_pow2(n: int) -> int:
  return 1 << (max(1, n) - 1).bit_length()


def _sc_dma_align_words(sc_info: Any) -> int:
  """Returns SparseCore HBM DMA alignment in `int32` words."""
  granule_bytes = getattr(sc_info, "dma_granule_size_bytes", 32)
  return max(_MIN_DMA_ALIGN_WORDS, granule_bytes // 4)


def _min_chunk_steps(batch_size: int, dma_align: int) -> int:
  """Minimum valid `chunk_steps` satisfying DMA and 16-lane task alignment."""
  steps = dma_align
  while (steps * batch_size) % SC_LANES != 0:
    steps *= 2
  return steps


def _select_chunk_and_window(
    cfgs: configs.RpaConfigs,
    tpu_info: Any,
) -> tuple[int, int, int, int] | None:
  """Selects `(chunk_steps, win_seqs, max_units, max_units_sq)` fitting VMEM.

  Returns `None` if no valid `(chunk_steps, win_seqs)` fits the SparseCore
  subcore VMEM budget.
  """
  sc_info = tpu_info.sparse_core
  dma_align = _sc_dma_align_words(sc_info)
  vmem_limit = int(sc_info.vmem_capacity_bytes * _VMEM_BUDGET_FRACTION)

  is_decode = cfgs.mode == configs.RpaCase.DECODE
  num_seqs = cfgs.serve.num_seqs
  num_seqs_aligned = utils.align_to(num_seqs, SC_LANES)
  pages_per_seq = cfgs.serve.pages_per_seq
  pages_aligned = (pages_per_seq % dma_align) == 0
  words_per_step = schedule.RpaSchedule.bytes_per_step(cfgs) // 4
  effective_max_steps = (
      schedule.RpaSchedule.max_steps_ub(cfgs) * cfgs.max_schedule_size_multiplier
  )

  if is_decode:
    max_units = _next_pow2(max(SC_LANES, num_seqs))
    max_units_sq = SC_LANES
  else:
    max_units = _next_pow2(
        max(SC_LANES, num_seqs + pl.cdiv(cfgs.serve.total_q_tokens, cfgs.bq_sz))
    )
    max_units_sq = max_units

  min_steps = _min_chunk_steps(cfgs.batch_size, dma_align)
  if effective_max_steps % min_steps != 0:
    return None

  if is_decode:
    pref_steps = max(min_steps, _DEFAULT_CHUNK_STEPS_DECODE)
  elif cfgs.model.sliding_window is not None:
    pref_steps = max(min_steps, _DEFAULT_CHUNK_STEPS_MIXED_SWA)
  else:
    pref_steps = max(min_steps, _DEFAULT_CHUNK_STEPS_MIXED_FULL)

  step_candidates: list[int] = []
  s = pref_steps
  while s >= min_steps:
    if effective_max_steps % s == 0:
      step_candidates.append(s)
    s //= 2
  if not step_candidates:
    step_candidates = [min_steps]

  win_candidates: list[int] = []
  w = min(_MAX_WIN_SEQS, num_seqs)
  while w >= 1:
    win_candidates.append(w)
    if w == 1:
      break
    w = max(1, w // 2)

  # Fixed per-subcore VMEM scratch words (independent of chunk_steps/win_seqs).
  fixed_words = (
      8 * SC_LANES  # small index/scalar/prefix-sum scratch vectors
      + (num_seqs_aligned + SC_LANES)  # cu_q_vmem
      + 3 * num_seqs_aligned  # q_off, kv_cache, kv_new
      + 2 * max_units_sq  # unit_s, unit_q
      + 3 * max_units  # unit_tend, unit_stk, unit_enk
  )

  for chunk_steps in step_candidates:
    chunk_tasks = chunk_steps * cfgs.batch_size
    tape_words = utils.align_to(chunk_steps * words_per_step, SC_LANES)
    chunk_words = tape_words + 7 * chunk_tasks
    for win_seqs in win_candidates:
      t3_len = (
          win_seqs * pages_per_seq
          if pages_aligned
          else utils.align_to(
              win_seqs * pages_per_seq + dma_align - 1, dma_align
          )
      )
      page_words = utils.align_to(t3_len, SC_LANES)
      total_bytes = 4 * (fixed_words + chunk_words + page_words)
      if total_bytes <= vmem_limit:
        return chunk_steps, win_seqs, max_units, max_units_sq

  return None


def should_use_sparsecore(cfgs: configs.RpaConfigs) -> bool:
  """Returns whether SparseCore is expected to outperform the scalar planner.

  In `MIXED` mode, Step 1 scans `(seq, q_tile)` units serially on each subcore.
  When `batch_size == 1` and the maximum KV tiles per query is modest (`<= 32`),
  the scalar SMEM planner avoids SparseCore launch/sync overhead and is faster.
  Long-context `batch_size == 1` prefill (`> 32` KV tiles/query), all
  `batch_size >= 2` `MIXED` passes, and all `DECODE` passes benefit from
  SparseCore.
  """
  if cfgs.mode == configs.RpaCase.MIXED and cfgs.batch_size == 1:
    max_k_tiles = pl.cdiv(cfgs.serve.pages_per_seq, cfgs.bkv_p)
    if max_k_tiles <= 32:
      return False
  return True


def get_unsupported_reason(
    cfgs: configs.RpaConfigs,
    *,
    supports_sparsecore_scheduler: bool,
    extra_scalars: Sequence[jax.Array],
    interpret: bool,
) -> str | None:
  """Returns why the SparseCore scheduler cannot run, or `None` if supported."""
  if interpret:
    return "SparseCore scheduler does not support interpret=True."
  if not supports_sparsecore_scheduler:
    return "Scheduler class does not support SparseCore planning."
  if cfgs.mode not in (configs.RpaCase.DECODE, configs.RpaCase.MIXED):
    return f"Unsupported RPA mode {cfgs.mode}."
  if (
      cfgs.mode == configs.RpaCase.DECODE
      and cfgs.serve.decode_query_size > cfgs.bq_sz
  ):
    return (
        f"DECODE mode requires decode_query_size"
        f" ({cfgs.serve.decode_query_size}) <= bq_sz ({cfgs.bq_sz})."
    )
  if cfgs.serve.page_size & (cfgs.serve.page_size - 1) != 0:
    return f"page_size ({cfgs.serve.page_size}) must be a power of two."
  if cfgs.serve.num_seqs <= 0 or cfgs.serve.pages_per_seq <= 0:
    return "num_seqs and pages_per_seq must be positive."

  is_striped = (
      cfgs.serve.cp_group_size is not None
      and cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
  )
  if is_striped and len(extra_scalars) != 1:
    return "Striped CP SparseCore planner expects exactly one extra scalar."
  if not is_striped and extra_scalars and cfgs.serve.cp_group_size is None:
    return "Unexpected extra_scalars for non-CP scheduler."

  try:
    tpu_info = pltpu.get_tpu_info()
  except Exception as e:  # pylint: disable=broad-exception-caught
    return f"Failed to query TPU info: {e}"
  sc_info = tpu_info.sparse_core
  if sc_info is None:
    return "SparseCore is not available on this TPU."
  if sc_info.num_lanes != SC_LANES:
    return f"Expected {SC_LANES} SparseCore lanes, got {sc_info.num_lanes}."
  granule_bytes = getattr(sc_info, "dma_granule_size_bytes", 32)
  if granule_bytes <= 0 or granule_bytes % 4 != 0:
    return f"Unsupported SparseCore dma_granule_size_bytes={granule_bytes}."
  dma_align = _sc_dma_align_words(sc_info)
  if dma_align & (dma_align - 1) != 0 or dma_align > SC_LANES:
    return (
        f"SparseCore DMA word alignment ({dma_align}) must be a power of two"
        f" <= {SC_LANES}."
    )
  if _select_chunk_and_window(cfgs, tpu_info) is None:
    return "Schedule chunk and page window exceed SparseCore subcore VMEM."
  return None


def _align_to_vec(val: jax.Array, align: int) -> jax.Array:
  if align == 1:
    return val
  return ((val + align - 1) // align) * align


def _align_span_vec(
    start: jax.Array, size: jax.Array, align: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
  if align == 1:
    return start, jnp.zeros_like(start), size
  lead = start % align
  return start - lead, lead, _align_to_vec(lead + size, align)


def _rpa_metadata_schedule_sc_kernel(
    # Inputs (HBM)
    cu_q_lens_hbm: jax.Ref,
    q_offsets_hbm: jax.Ref,
    kv_cache_lens_hbm: jax.Ref,
    kv_new_lens_hbm: jax.Ref,
    distribution_hbm: jax.Ref,
    page_indices_hbm: jax.Ref,
    cp_rank_hbm: jax.Ref,
    # Outputs (HBM)
    schedule_data_hbm: jax.Ref,
    actual_steps_hbm: jax.Ref,
    # Scratch (VMEM per subcore)
    idx_dist_vmem: jax.Ref,
    idx_cuq_tail_vmem: jax.Ref,
    idx_seq_tail_vmem: jax.Ref,
    idx_gather16_vmem: jax.Ref,
    pg_gather16_vmem: jax.Ref,
    dist_vmem: jax.Ref,
    act_vmem: jax.Ref,
    tmp_cs_vmem: jax.Ref,
    cu_q_vmem: jax.Ref,
    q_off_vmem: jax.Ref,
    kv_cache_vmem: jax.Ref,
    kv_new_vmem: jax.Ref,
    unit_s_vmem: jax.Ref,
    unit_q_vmem: jax.Ref,
    unit_tend_vmem: jax.Ref,
    unit_stk_vmem: jax.Ref,
    unit_enk_vmem: jax.Ref,
    page_buf_vmem: jax.Ref,
    tape_vmem: jax.Ref,
    s_out_vmem: jax.Ref,
    k_out_vmem: jax.Ref,
    wb_out_vmem: jax.Ref,
    kv_in_tok_vmem: jax.Ref,
    kv_out_tok_vmem: jax.Ref,
    q_in_tok_vmem: jax.Ref,
    o_out_tok_vmem: jax.Ref,
    sem_dist: jax.Ref,
    sem_meta: jax.Ref,
    sem_page: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    chunk_steps: int,
    max_units: int,
    win_seqs: int,
    dma_align: int,
    total_workers: int,
    num_subcores: int,
    is_striped: bool,
    cp_group_size: int,
) -> None:
  """SparseCore kernel generating `RpaSchedule.data` and `actual_steps`."""
  core_id = jax.lax.axis_index("core")
  subcore_id = jax.lax.axis_index("subcore")
  worker_id = core_id * num_subcores + subcore_id

  num_seqs = cfgs.serve.num_seqs
  n_full = (num_seqs // SC_LANES) * SC_LANES
  seqs_aligned = (num_seqs % SC_LANES) == 0
  pages_per_seq = cfgs.serve.pages_per_seq
  pages_aligned = (pages_per_seq % dma_align) == 0
  page_size = cfgs.serve.page_size
  page_size_log2 = cfgs.serve.page_size_log2
  page_size_mask = cfgs.serve.page_size_mask
  bq_sz = cfgs.bq_sz
  bkv_sz = cfgs.bkv_sz
  bkv_p = cfgs.bkv_p
  bkv_p_cache = cfgs.bkv_p_cache
  bkv_p_new = cfgs.bkv_p_new
  batch_size = cfgs.batch_size
  sliding_window = cfgs.model.sliding_window
  causal = cfgs.model.causal
  skip_kv_update = cfgs.serve.skip_kv_update
  is_seq_along_lane = cfgs.is_seq_along_lane
  has_page_bitmask = cfgs.serve.has_page_bitmask
  is_decode_mode = cfgs.mode == configs.RpaCase.DECODE
  is_new_only = (
      cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
  )
  kv_align = cfgs.kv_token_align
  max_logical_page = pages_per_seq * cp_group_size - 1
  unroll_cache = bkv_p_cache <= _MAX_UNROLL_PAGES
  unroll_new = bkv_p_new <= _MAX_UNROLL_PAGES

  layout = cfgs.layout
  kv_bytes_per_token = layout.kv_bytes_per_token
  q_bytes_per_token = layout.q_bytes_per_token
  o_bytes_per_token = layout.o_bytes_per_token
  lse_bytes_per_token = layout.lse_bytes_per_token
  wait_row_bytes = layout.dma_wait_row_bytes
  wait_row_pow2 = (wait_row_bytes & (wait_row_bytes - 1)) == 0
  wait_row_shift = (wait_row_bytes - 1).bit_length()

  def _tokens_to_wait_rows(tok_vec: jax.Array, bpt: int) -> jax.Array:
    num = tok_vec * bpt
    if wait_row_pow2:
      return num >> wait_row_shift
    return num // wait_row_bytes

  # Extract exact flat tape offsets from `RpaSchedule` to guarantee zero drift.
  sched_tmpl = schedule.RpaSchedule.create_shape_dtype(cfgs)
  words_per_step = sched_tmpl.words_per_step
  meta_cls = sched_tmpl.tile_meta.struct_cls
  meta_words = meta_cls.NUM_WORDS
  tile_meta_off = sched_tmpl.tile_meta.table_offset
  dma_q_off = sched_tmpl.dma_q.table_offset
  dma_kv_cache_off = sched_tmpl.dma_kv_cache.table_offset
  dma_kv_new_off = sched_tmpl.dma_kv_new.table_offset
  waits_off = sched_tmpl.waits.table_offset
  cache_lane_words = bkv_p_cache * schedule.CacheFetchDma.NUM_WORDS
  new_lane_words = bkv_p_new * schedule.NewKvDma.NUM_WORDS

  chunk_tasks = chunk_steps * batch_size
  chunk_tape_words = chunk_steps * words_per_step
  num_vecs = chunk_tasks // SC_LANES
  tier2_seqs = min(4, win_seqs)

  t1_dma_len = (
      pages_per_seq
      if pages_aligned
      else utils.align_to(pages_per_seq + dma_align - 1, dma_align)
  )
  t2_dma_len = (
      tier2_seqs * pages_per_seq
      if pages_aligned
      else utils.align_to(
          tier2_seqs * pages_per_seq + dma_align - 1, dma_align
      )
  )
  t3_dma_len = (
      win_seqs * pages_per_seq
      if pages_aligned
      else utils.align_to(
          win_seqs * pages_per_seq + dma_align - 1, dma_align
      )
  )

  iota16 = jnp.arange(SC_LANES, dtype=jnp.int32)
  zero_vec = jnp.zeros((SC_LANES,), dtype=jnp.int32)

  # Prepare gather indices for unpadded inputs (`distribution`, tail seqs).
  idx_dist_vmem[...] = jnp.minimum(iota16, 2)
  if seqs_aligned:
    idx_cuq_tail_vmem[...] = jnp.full((SC_LANES,), num_seqs, dtype=jnp.int32)
  else:
    idx_cuq_tail_vmem[...] = jnp.minimum(n_full + iota16, num_seqs)
    idx_seq_tail_vmem[...] = jnp.minimum(n_full + iota16, num_seqs - 1)

  # Fused Wave 1+2: Pull distribution + all sequence metadata concurrently.
  p_dist = pltpu.async_copy(
      distribution_hbm.at[idx_dist_vmem], dist_vmem, sem_dist
  )
  meta_copies = []
  if n_full > 0:
    meta_copies.append(
        pltpu.async_copy(
            cu_q_lens_hbm.at[:n_full],
            cu_q_vmem.at[:n_full],
            sem_meta,
        )
    )
    meta_copies.append(
        pltpu.async_copy(
            q_offsets_hbm.at[:n_full],
            q_off_vmem.at[:n_full],
            sem_meta,
        )
    )
    meta_copies.append(
        pltpu.async_copy(
            kv_cache_lens_hbm.at[:n_full],
            kv_cache_vmem.at[:n_full],
            sem_meta,
        )
    )
    meta_copies.append(
        pltpu.async_copy(
            kv_new_lens_hbm.at[:n_full],
            kv_new_vmem.at[:n_full],
            sem_meta,
        )
    )
  meta_copies.append(
      pltpu.async_copy(
          cu_q_lens_hbm.at[idx_cuq_tail_vmem],
          cu_q_vmem.at[pl.ds(n_full, SC_LANES)],
          sem_meta,
      )
  )
  if not seqs_aligned:
    meta_copies.append(
        pltpu.async_copy(
            q_offsets_hbm.at[idx_seq_tail_vmem],
            q_off_vmem.at[pl.ds(n_full, SC_LANES)],
            sem_meta,
        )
    )
    meta_copies.append(
        pltpu.async_copy(
            kv_cache_lens_hbm.at[idx_seq_tail_vmem],
            kv_cache_vmem.at[pl.ds(n_full, SC_LANES)],
            sem_meta,
        )
    )
    meta_copies.append(
        pltpu.async_copy(
            kv_new_lens_hbm.at[idx_seq_tail_vmem],
            kv_new_vmem.at[pl.ds(n_full, SC_LANES)],
            sem_meta,
        )
    )
  if is_striped:
    idx_gather16_vmem[...] = zero_vec
    meta_copies.append(
        pltpu.async_copy(
            cp_rank_hbm.at[idx_gather16_vmem], pg_gather16_vmem, sem_meta
        )
    )

  p_dist.wait()
  dist_vec = dist_vmem[...]
  if is_decode_mode:
    start_seq = jnp.int32(0)
    end_seq = dist_vec[0]
  else:
    start_seq = dist_vec[0]
    end_seq = dist_vec[2]

  has_seqs = start_seq < end_seq

  # Zero-step early exit: overlap actual_steps=0 write with draining sem_meta.
  @pl.when(~has_seqs)
  def _early_exit():
    @pl.when(worker_id == 0)
    def _start_zero():
      act_vmem[...] = zero_vec
      pltpu.make_async_copy(act_vmem, actual_steps_hbm, sem=None).start()

    for c in meta_copies:
      c.wait()

    @pl.when(worker_id == 0)
    def _wait_zero():
      pltpu.make_async_copy(act_vmem, actual_steps_hbm, sem=None).wait()

  @pl.when(has_seqs)
  def _run_schedule():
    for c in meta_copies:
      c.wait()
    cp_rank = pg_gather16_vmem[...][0] if is_striped else jnp.int32(0)

    lane0_mask = iota16 == 0

    def _vmem_get_scalar(ref, idx):
      idx_v = jnp.full((SC_LANES,), idx, dtype=jnp.int32)
      return plsc.load_gather(ref, [idx_v])[0]

    def _vmem_set_scalar(ref, idx, val):
      idx_v = jnp.full((SC_LANES,), idx, dtype=jnp.int32)
      val_v = jnp.full((SC_LANES,), val, dtype=jnp.int32)
      plsc.store_scatter(ref, [idx_v], val_v, mask=lane0_mask)

    # Step 1: Build compact (seq, q_tile) prefix-sum & (st_k, en_k) tables.
    if is_decode_mode:
      n_blk = (end_seq + SC_LANES - 1) // SC_LANES

      def _decode_step1_body(blk, running):
        base = pl.multiple_of(blk * SC_LANES, SC_LANES)
        s_v = base + iota16
        active = (s_v >= start_seq) & (s_v < end_seq)
        q_s = cu_q_vmem[pl.ds(base, SC_LANES)]
        q_e = plsc.load_gather(cu_q_vmem, [s_v + 1])
        q_len = q_e - q_s
        q_off = q_off_vmem[pl.ds(base, SC_LANES)]
        kv_c = kv_cache_vmem[pl.ds(base, SC_LANES)]
        kv_n = kv_new_vmem[pl.ds(base, SC_LANES)]
        k_len = kv_c + kv_n
        num_k = (k_len + bkv_sz - 1) // bkv_sz
        if sliding_window is not None:
          sw_s = q_off - sliding_window + 1
          st_k = jnp.maximum(0, sw_s) // bkv_sz
        else:
          st_k = zero_vec
        if is_new_only:
          st_k = jnp.maximum(st_k, kv_c // bkv_sz)
        q_sz = jnp.clip(q_len, 0, bq_sz)
        if causal:
          en_k_c = (q_off + jnp.maximum(q_sz, 1) - 1) // bkv_sz + 1
          en_k = jnp.minimum(num_k, en_k_c)
        else:
          en_k = num_k
        nk = jnp.where(active & (q_len > 0), jnp.maximum(0, en_k - st_k), 0)
        # 4-step Kogge-Stone 16-lane inclusive prefix sum.
        cs_local = nk
        for shift in (1, 2, 4, 8):
          tmp_cs_vmem[...] = cs_local
          shifted = plsc.load_gather(
              tmp_cs_vmem, [jnp.maximum(iota16 - shift, 0)]
          )
          cs_local = jnp.where(iota16 >= shift, cs_local + shifted, cs_local)
        cs = cs_local + running
        unit_tend_vmem[pl.ds(base, SC_LANES)] = cs
        unit_stk_vmem[pl.ds(base, SC_LANES)] = st_k
        unit_enk_vmem[pl.ds(base, SC_LANES)] = en_k
        return cs[SC_LANES - 1]

      total_tasks = jax.lax.fori_loop(
          0, n_blk, _decode_step1_body, jnp.int32(0)
      )
      n_units = end_seq
    else:
      def _mixed_seq_body(s, carry):
        u_idx, running_tasks = carry
        q_s = _vmem_get_scalar(cu_q_vmem, s)
        q_e = _vmem_get_scalar(cu_q_vmem, s + 1)
        q_len = q_e - q_s
        q_off = _vmem_get_scalar(q_off_vmem, s)
        kv_c = _vmem_get_scalar(kv_cache_vmem, s)
        kv_n = _vmem_get_scalar(kv_new_vmem, s)
        k_len = kv_c + kv_n
        num_q = (q_len + bq_sz - 1) // bq_sz
        num_k = (k_len + bkv_sz - 1) // bkv_sz

        def _mixed_q_body(q, q_carry):
          uu, rt = q_carry
          q_src = q_s + q * bq_sz
          q_sz = jnp.clip(q_e - q_src, 0, bq_sz)
          if sliding_window is not None:
            sw_s = q_off + q * bq_sz - sliding_window + 1
            st_k = jnp.maximum(0, sw_s) // bkv_sz
          else:
            st_k = jnp.int32(0)
          if is_new_only:
            st_k = jnp.maximum(st_k, kv_c // bkv_sz)
          if causal:
            en_k_c = (q_off + q * bq_sz + q_sz - 1) // bkv_sz + 1
            en_k = jnp.minimum(num_k, en_k_c)
          else:
            en_k = num_k
          nk = jnp.maximum(0, en_k - st_k)
          new_rt = rt + nk
          _vmem_set_scalar(unit_s_vmem, uu, s)
          _vmem_set_scalar(unit_q_vmem, uu, q)
          _vmem_set_scalar(unit_tend_vmem, uu, new_rt)
          _vmem_set_scalar(unit_stk_vmem, uu, st_k)
          _vmem_set_scalar(unit_enk_vmem, uu, en_k)
          return (uu + 1, new_rt)

        return jax.lax.fori_loop(
            0, num_q, _mixed_q_body, (u_idx, running_tasks)
        )

      n_units, total_tasks = jax.lax.fori_loop(
          start_seq,
          end_seq,
          _mixed_seq_body,
          (jnp.int32(0), jnp.int32(0)),
      )

    actual_steps = (total_tasks + batch_size - 1) // batch_size

    # Worker 0 starts non-blocking actual_steps HBM write overlapped with work.
    @pl.when(worker_id == 0)
    def _start_actual_steps():
      act_vmem[...] = jnp.full((SC_LANES,), actual_steps, dtype=jnp.int32)
      pltpu.make_async_copy(act_vmem, actual_steps_hbm, sem=None).start()

    @pl.when(actual_steps > 0)
    def _process_chunks():
      search_bits = []
      b = max_units // 2
      while b >= 1:
        search_bits.append(b)
        b //= 2
      search_bits = tuple(search_bits)
      n_units_m1 = jnp.maximum(n_units - 1, 0)

      def _bsearch_vec(tv_safe):
        u = zero_vec
        for bit in search_bits:
          cand = u + bit
          cand_safe = jnp.minimum(cand - 1, n_units_m1)
          t_end_val = plsc.load_gather(unit_tend_vmem, [cand_safe])
          u = jnp.where((cand < n_units) & (t_end_val <= tv_safe), cand, u)
        return u

      batch_is_pow2 = (batch_size & (batch_size - 1)) == 0
      batch_shift = batch_size.bit_length() - 1

      def _step_and_lane(t_local: jax.Array) -> tuple[jax.Array, jax.Array]:
        if batch_is_pow2:
          return t_local >> batch_shift, t_local & (batch_size - 1)
        step_v = t_local // batch_size
        return step_v, t_local - step_v * batch_size

      def _page_dma_params(lo_seq: jax.Array) -> tuple[jax.Array, jax.Array]:
        raw = lo_seq * pages_per_seq
        if pages_aligned:
          return pl.multiple_of(raw, dma_align), jnp.int32(0)
        off = pl.multiple_of((raw // dma_align) * dma_align, dma_align)
        return off, raw - off

      step_stride = total_workers * chunk_steps
      init_win_lo = jnp.int32(-1)
      init_win_hi = jnp.int32(-1)
      init_win_lead = jnp.int32(0)

      def _chunk_cond(state):
        step0, _, _, _ = state
        return step0 < actual_steps

      def _chunk_body(state):
        step0, win_lo, win_hi, win_lead = state
        t0 = step0 * batch_size
        t_last = jnp.minimum(t0 + chunk_tasks - 1, total_tasks - 1)

        # Step A0: Binary search for exact chunk endpoint sequences.
        t_ends = jnp.where(iota16 == 0, t0, t_last)
        u_ends = _bsearch_vec(t_ends)
        if is_decode_mode:
          s_ends = u_ends
        else:
          s_ends = plsc.load_gather(unit_s_vmem, [u_ends])
        chunk_s_lo = s_ends[0]
        chunk_s_hi = s_ends[1]

        # Step A1: Start right-sized 3-tier async page_indices pull BEFORE
        # Phase A compute so the HBM read hides behind Phase A.
        need_load = (chunk_s_lo < win_lo) | (chunk_s_hi > win_hi)
        span = chunk_s_hi - chunk_s_lo
        load_tier = jnp.where(
            ~need_load,
            jnp.int32(0),
            jnp.where(
                span == 0,
                jnp.int32(1),
                jnp.where(span < tier2_seqs, jnp.int32(2), jnp.int32(3)),
            ),
        )
        new_lo_t1 = chunk_s_lo
        new_lo_t2 = jnp.maximum(
            0, jnp.minimum(chunk_s_lo, num_seqs - tier2_seqs)
        )
        new_lo_t3 = jnp.maximum(0, jnp.minimum(chunk_s_lo, num_seqs - win_seqs))
        off_t1, lead_t1 = _page_dma_params(new_lo_t1)
        off_t2, lead_t2 = _page_dma_params(new_lo_t2)
        off_t3, lead_t3 = _page_dma_params(new_lo_t3)

        @pl.when(load_tier == 1)
        def _start_t1():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t1, t1_dma_len)],
              page_buf_vmem.at[:t1_dma_len],
              sem_page,
          ).start()

        @pl.when(load_tier == 2)
        def _start_t2():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t2, t2_dma_len)],
              page_buf_vmem.at[:t2_dma_len],
              sem_page,
          ).start()

        @pl.when(load_tier == 3)
        def _start_t3():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t3, t3_dma_len)],
              page_buf_vmem.at[:t3_dma_len],
              sem_page,
          ).start()

        w_lo = jnp.where(
            load_tier == 0,
            win_lo,
            jnp.where(
                load_tier == 1,
                new_lo_t1,
                jnp.where(load_tier == 2, new_lo_t2, new_lo_t3),
            ),
        )
        w_hi = jnp.where(
            load_tier == 0,
            win_hi,
            jnp.where(
                load_tier == 1,
                new_lo_t1,
                jnp.where(
                    load_tier == 2,
                    new_lo_t2 + tier2_seqs - 1,
                    new_lo_t3 + win_seqs - 1,
                ),
            ),
        )
        w_lead = jnp.where(
            load_tier == 0,
            win_lead,
            jnp.where(
                load_tier == 1,
                lead_t1,
                jnp.where(load_tier == 2, lead_t2, lead_t3),
            ),
        )

        # Step A2: Phase A — compute page-independent TileMeta & QFetchDma
        # directly into `tape_vmem`.
        def _phase_a_body(v, _):
          v_off = pl.multiple_of(v * SC_LANES, SC_LANES)
          t_local = v_off + iota16
          tv = t0 + t_local
          valid = tv < total_tasks
          tv_safe = jnp.minimum(tv, total_tasks - 1)

          u = _bsearch_vec(tv_safe)
          prev_u = jnp.maximum(u - 1, 0)
          t_start = jnp.where(
              u > 0, plsc.load_gather(unit_tend_vmem, [prev_u]), 0
          )

          if is_decode_mode:
            s_vec = u
            q_vec = zero_vec
          else:
            s_vec = plsc.load_gather(unit_s_vmem, [u])
            q_vec = plsc.load_gather(unit_q_vmem, [u])

          st_k_v = plsc.load_gather(unit_stk_vmem, [u])
          en_k_v = plsc.load_gather(unit_enk_vmem, [u])
          k_vec = st_k_v + (tv_safe - t_start)
          is_last_k_v = jnp.where(k_vec == (en_k_v - 1), 1, 0)

          q_start_v = plsc.load_gather(cu_q_vmem, [s_vec])
          q_end_v = plsc.load_gather(cu_q_vmem, [s_vec + 1])
          q_off_v = plsc.load_gather(q_off_vmem, [s_vec])
          kv_c_v = plsc.load_gather(kv_cache_vmem, [s_vec])
          kv_n_v = plsc.load_gather(kv_new_vmem, [s_vec])
          kv_len_v = kv_c_v + kv_n_v

          q_src_v = q_start_v + q_vec * bq_sz
          q_sz_v = jnp.clip(q_end_v - q_src_v, 0, bq_sz)

          q_seq_pos = q_vec * bq_sz + q_off_v
          k_seq_pos = k_vec * bkv_sz
          kv_left = kv_len_v - k_seq_pos
          kv_left_cache = (
              kv_left if skip_kv_update else jnp.maximum(kv_c_v - k_seq_pos, 0)
          )
          kv_left_new = kv_left - kv_left_cache
          num_cached = jnp.minimum(kv_left_cache, bkv_sz)
          num_new = jnp.minimum(bkv_sz - num_cached, kv_left_new)
          first_wb_q_idx = jnp.maximum(0, k_seq_pos - kv_c_v) // bq_sz
          do_wb_v = jnp.where((num_new > 0) & (q_vec == first_wb_q_idx), 1, 0)

          kv_end_v = kv_c_v if causal else kv_len_v
          causal_off_v = k_seq_pos - q_seq_pos
          k_min_v = q_off_v - k_seq_pos
          k_max_v = kv_end_v - k_seq_pos

          s_m = jnp.where(valid, s_vec, schedule.TileMeta.EMPTY_SEQ_IDX)
          last_k_m = jnp.where(valid, is_last_k_v, 0)
          do_wb_m = jnp.where(valid, do_wb_v, 0)
          q_src_m = jnp.where(valid, q_src_v, 0)
          q_sz_m = jnp.where(valid, q_sz_v, 0)

          step_v, lane_v = _step_and_lane(t_local)
          step_base = step_v * words_per_step
          meta_base = step_base + tile_meta_off + lane_v * meta_words

          plsc.store_scatter(
              tape_vmem, [meta_base + schedule.TileMeta.s_idx.offset], s_m
          )
          plsc.store_scatter(
              tape_vmem,
              [meta_base + schedule.TileMeta.is_last_k.offset],
              last_k_m,
          )
          plsc.store_scatter(
              tape_vmem,
              [meta_base + schedule.TileMeta.do_writeback.offset],
              do_wb_m,
          )
          plsc.store_scatter(
              tape_vmem,
              [meta_base + schedule.TileMeta.causal_offset.offset],
              jnp.where(valid, causal_off_v, 0),
          )
          plsc.store_scatter(
              tape_vmem,
              [meta_base + schedule.TileMeta.k_min.offset],
              jnp.where(valid, k_min_v, 0),
          )
          plsc.store_scatter(
              tape_vmem,
              [meta_base + schedule.TileMeta.k_max.offset],
              jnp.where(valid, k_max_v, 0),
          )
          if is_seq_along_lane:
            new_kv_row = q_end_v - kv_left_new
            staged_vmem = _align_to_vec(num_cached, kv_align)
            stitch_src = staged_vmem + (new_kv_row % kv_align)
            plsc.store_scatter(
                tape_vmem,
                [meta_base + schedule.SeqAlongLaneTileMeta.stitch_dst.offset],
                jnp.where(valid, num_cached, 0),
            )
            plsc.store_scatter(
                tape_vmem,
                [meta_base + schedule.SeqAlongLaneTileMeta.stitch_src.offset],
                jnp.where(valid, stitch_src, 0),
            )
            plsc.store_scatter(
                tape_vmem,
                [meta_base + schedule.SeqAlongLaneTileMeta.stitch_len.offset],
                jnp.where(valid, num_new, 0),
            )
          if has_page_bitmask:
            plsc.store_scatter(
                tape_vmem,
                [meta_base + meta_cls.k_idx.offset],
                jnp.where(valid, k_vec, 0),
            )

          q_base = step_base + dma_q_off + lane_v * schedule.QFetchDma.NUM_WORDS
          plsc.store_scatter(
              tape_vmem, [q_base + schedule.QFetchDma.src_hbm.offset], q_src_m
          )
          plsc.store_scatter(
              tape_vmem, [q_base + schedule.QFetchDma.length.offset], q_sz_m
          )

          s_out_vmem[pl.ds(v_off, SC_LANES)] = s_m
          k_out_vmem[pl.ds(v_off, SC_LANES)] = jnp.where(valid, k_vec, 0)
          wb_out_vmem[pl.ds(v_off, SC_LANES)] = do_wb_m
          q_in_tok_vmem[pl.ds(v_off, SC_LANES)] = q_sz_m
          o_out_tok_vmem[pl.ds(v_off, SC_LANES)] = jnp.where(
              last_k_m == 1, q_sz_m, 0
          )
          return None

        jax.lax.fori_loop(0, num_vecs, _phase_a_body, None)

        # Step B0: Complete async page_indices pull (hidden behind Phase A).
        @pl.when(load_tier == 1)
        def _wait_t1():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t1, t1_dma_len)],
              page_buf_vmem.at[:t1_dma_len],
              sem_page,
          ).wait()

        @pl.when(load_tier == 2)
        def _wait_t2():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t2, t2_dma_len)],
              page_buf_vmem.at[:t2_dma_len],
              sem_page,
          ).wait()

        @pl.when(load_tier == 3)
        def _wait_t3():
          pltpu.make_async_copy(
              page_indices_hbm.at[pl.ds(off_t3, t3_dma_len)],
              page_buf_vmem.at[:t3_dma_len],
              sem_page,
          ).wait()

        # Step B1: Phase B — resolve physical pages and scatter KV DMAs into
        # `tape_vmem`.
        def _phase_b_body(v, win_state):
          wl, wh, wld = win_state
          v_off = pl.multiple_of(v * SC_LANES, SC_LANES)
          t_local = v_off + iota16
          s_m = s_out_vmem[pl.ds(v_off, SC_LANES)]
          valid = s_m >= 0
          k_vec = k_out_vmem[pl.ds(v_off, SC_LANES)]
          do_wb_m = wb_out_vmem[pl.ds(v_off, SC_LANES)]

          v0_valid = s_m[0] >= 0
          s_lo_v = jnp.where(v0_valid, s_m[0], wl)
          s_hi_v = jnp.where(
              s_m[SC_LANES - 1] >= 0, s_m[SC_LANES - 1], chunk_s_hi
          )
          fits_win = (s_hi_v - s_lo_v) < win_seqs
          need_slide = v0_valid & fits_win & ((s_lo_v < wl) | (s_hi_v > wh))

          def _slide_win(_):
            sl_lo = jnp.maximum(0, jnp.minimum(s_lo_v, num_seqs - win_seqs))
            sl_off, sl_lead = _page_dma_params(sl_lo)
            pltpu.sync_copy(
                page_indices_hbm.at[pl.ds(sl_off, t3_dma_len)],
                page_buf_vmem.at[:t3_dma_len],
            )
            return (sl_lo, sl_lo + win_seqs - 1, sl_lead)

          wl, wh, wld = jax.lax.cond(
              need_slide, _slide_win, lambda ws: ws, (wl, wh, wld)
          )

          use_vmem_win = (~v0_valid) | ((s_lo_v >= wl) & (s_hi_v <= wh))
          s_safe = jnp.where(valid, s_m, jnp.maximum(wl, 0))
          q_end_v = plsc.load_gather(cu_q_vmem, [s_safe + 1])
          kv_c_v = plsc.load_gather(kv_cache_vmem, [s_safe])
          kv_n_v = plsc.load_gather(kv_new_vmem, [s_safe])

          k_len_v = kv_c_v + kv_n_v
          k_seq_pos = k_vec * bkv_sz
          kv_p_start = k_vec * bkv_p
          kv_left = k_len_v - k_seq_pos
          kv_left_cache = (
              kv_left if skip_kv_update else jnp.maximum(kv_c_v - k_seq_pos, 0)
          )

          row_base_vmem = wld + (s_safe - wl) * pages_per_seq
          row_base_hbm = s_safe * pages_per_seq

          def _load_phys_page(logical_p: jax.Array) -> jax.Array:
            local_p = logical_p // cp_group_size if is_striped else logical_p
            local_p = jnp.minimum(local_p, pages_per_seq - 1)

            def _from_vmem(_):
              return plsc.load_gather(page_buf_vmem, [row_base_vmem + local_p])

            def _from_hbm(_):
              idx_gather16_vmem[...] = row_base_hbm + local_p
              pltpu.async_copy(
                  page_indices_hbm.at[idx_gather16_vmem],
                  pg_gather16_vmem,
                  sem_page,
              ).wait()
              return pg_gather16_vmem[...]

            return jax.lax.cond(use_vmem_win, _from_vmem, _from_hbm, None)

          step_v, lane_v = _step_and_lane(t_local)
          step_base = step_v * words_per_step
          cache_base = step_base + dma_kv_cache_off + lane_v * cache_lane_words
          new_base = step_base + dma_kv_new_off + lane_v * new_lane_words

          # 1. CacheFetchDma records.
          def _cache_page_step(i, kv_in_acc):
            vmem_dst = i << page_size_log2
            logical_p = kv_p_start + i
            src_hbm = _load_phys_page(logical_p)
            if is_seq_along_lane:
              dma_sz = jnp.clip(kv_left_cache - vmem_dst, 0, page_size)
              if is_striped:
                dma_sz = jnp.where(
                    (logical_p % cp_group_size) == cp_rank, dma_sz, 0
                )
              length = _align_to_vec(dma_sz, kv_align)
            else:
              if is_new_only:
                length = zero_vec
              else:
                dma_sz = jnp.clip(kv_left_cache - vmem_dst, 0, page_size)
                if is_striped:
                  dma_sz = jnp.where(
                      (logical_p % cp_group_size) == cp_rank, dma_sz, 0
                  )
                length = dma_sz

            src_m = jnp.where(valid, src_hbm, 0)
            dst_m = jnp.where(valid, vmem_dst, 0)
            len_m = jnp.where(valid, length, 0)

            off_i = cache_base + i * schedule.CacheFetchDma.NUM_WORDS
            plsc.store_scatter(
                tape_vmem, [off_i + schedule.CacheFetchDma.src_hbm.offset], src_m
            )
            plsc.store_scatter(
                tape_vmem,
                [off_i + schedule.CacheFetchDma.dst_vmem.offset],
                dst_m,
            )
            plsc.store_scatter(
                tape_vmem, [off_i + schedule.CacheFetchDma.length.offset], len_m
            )
            return kv_in_acc + len_m

          if bkv_p_cache == 0:
            kv_in_tok = zero_vec
          elif unroll_cache:
            kv_in_tok = zero_vec
            for i in range(bkv_p_cache):
              kv_in_tok = _cache_page_step(i, kv_in_tok)
          else:
            kv_in_tok = jax.lax.fori_loop(
                0, bkv_p_cache, _cache_page_step, zero_vec
            )

          # 2. NewKvDma records (skipped completely when bkv_p_new == 0).
          kv_out_tok = zero_vec
          if bkv_p_new > 0:
            kv_left_new = kv_left - kv_left_cache
            num_cached = jnp.minimum(kv_left_cache, bkv_sz)
            num_new = jnp.minimum(bkv_sz - num_cached, kv_left_new)
            new_kv_row = q_end_v - kv_left_new

            if is_seq_along_lane:
              staged_vmem = _align_to_vec(num_cached, kv_align)
              fetch_src, _, raw_fetch_len = _align_span_vec(
                  new_kv_row, num_new, kv_align
              )
              slot0_fetch_len = jnp.where(num_new > 0, raw_fetch_len, 0)

            def _emit_new_kv(i, vmem_dst, dma_sz, kvi, kvo):
              tok_idx = k_seq_pos + vmem_dst
              logical_p = jnp.minimum(
                  tok_idx >> page_size_log2, max_logical_page
              )
              page_offset = tok_idx & page_size_mask
              phys_page = _load_phys_page(logical_p)
              owns = (
                  ((logical_p % cp_group_size) == cp_rank)
                  if is_striped
                  else True
              )

              if is_seq_along_lane:
                is_first = i == 0
                f_hbm = jnp.where(is_first, fetch_src, 0)
                f_vmem = jnp.where(is_first, staged_vmem, 0)
                f_len = jnp.where(is_first, slot0_fetch_len, 0)
                dst, lead, wb_len_raw = _align_span_vec(
                    page_offset, dma_sz, kv_align
                )
                w_hbm = (phys_page << page_size_log2) | dst
                w_vmem = vmem_dst - lead
                w_len = jnp.where((dma_sz > 0) & owns, wb_len_raw, 0)
              else:
                f_hbm = new_kv_row
                f_vmem = vmem_dst
                f_len = dma_sz
                w_hbm = (phys_page << page_size_log2) | page_offset
                w_vmem = vmem_dst
                w_len = jnp.where(owns, dma_sz, 0) if is_striped else dma_sz

              packed_lens = (f_len & 0xFFFF) | (w_len << 16)
              f_len_m = jnp.where(valid, f_len, 0)
              w_len_m = jnp.where(valid, w_len, 0)

              off_n = new_base + i * schedule.NewKvDma.NUM_WORDS
              plsc.store_scatter(
                  tape_vmem,
                  [off_n + schedule.NewKvDma.fetch_hbm.offset],
                  jnp.where(valid, f_hbm, 0),
              )
              plsc.store_scatter(
                  tape_vmem,
                  [off_n + schedule.NewKvDma.fetch_vmem.offset],
                  jnp.where(valid, f_vmem, 0),
              )
              plsc.store_scatter(
                  tape_vmem,
                  [off_n + schedule.NewKvDma.wb_hbm.offset],
                  jnp.where(valid, w_hbm, 0),
              )
              plsc.store_scatter(
                  tape_vmem,
                  [off_n + schedule.NewKvDma.wb_vmem.offset],
                  jnp.where(valid, w_vmem, 0),
              )
              plsc.store_scatter(
                  tape_vmem,
                  [off_n + schedule.NewKvDma.packed_lens.offset],
                  jnp.where(valid, packed_lens, 0),
              )
              return (
                  kvi + f_len_m,
                  kvo + jnp.where(do_wb_m == 1, w_len_m, 0),
              )

            if bkv_p_new < bkv_p:
              def _new_narrow_step(i, carry):
                curr_vmem, curr_rem, kvi, kvo = carry
                slot_start = (curr_vmem >> page_size_log2) << page_size_log2
                slot_end = slot_start + page_size
                dma_sz = jnp.minimum(curr_rem, slot_end - curr_vmem)
                dma_sz = jnp.where(curr_rem > 0, dma_sz, 0)
                kvi, kvo = _emit_new_kv(i, curr_vmem, dma_sz, kvi, kvo)
                return (
                    curr_vmem + dma_sz,
                    jnp.maximum(0, curr_rem - dma_sz),
                    kvi,
                    kvo,
                )

              init_carry = (num_cached, num_new, kv_in_tok, kv_out_tok)
              if unroll_new:
                carry = init_carry
                for i in range(bkv_p_new):
                  carry = _new_narrow_step(i, carry)
              else:
                carry = jax.lax.fori_loop(
                    0, bkv_p_new, _new_narrow_step, init_carry
                )
              _, _, kv_in_tok, kv_out_tok = carry
            else:
              def _new_full_step(i, tok_acc):
                kvi, kvo = tok_acc
                slot_start = i << page_size_log2
                slot_end = slot_start + page_size
                vmem_dst = jnp.maximum(slot_start, num_cached)
                end_in_slot = jnp.minimum(slot_end, num_cached + num_new)
                dma_sz = jnp.maximum(0, end_in_slot - vmem_dst)
                return _emit_new_kv(i, vmem_dst, dma_sz, kvi, kvo)

              if unroll_new:
                for i in range(bkv_p_new):
                  kv_in_tok, kv_out_tok = _new_full_step(
                      i, (kv_in_tok, kv_out_tok)
                  )
              else:
                kv_in_tok, kv_out_tok = jax.lax.fori_loop(
                    0, bkv_p_new, _new_full_step, (kv_in_tok, kv_out_tok)
                )

          kv_in_tok_vmem[pl.ds(v_off, SC_LANES)] = kv_in_tok
          kv_out_tok_vmem[pl.ds(v_off, SC_LANES)] = kv_out_tok
          return (wl, wh, wld)

        w_lo, w_hi, w_lead = jax.lax.fori_loop(
            0, num_vecs, _phase_b_body, (w_lo, w_hi, w_lead)
        )

        # Step C: Reduce per-step DMA wait rows and scatter into `tape_vmem`.
        num_wait_vecs = pl.cdiv(chunk_steps, SC_LANES)
        for wv in range(num_wait_vecs):
          s_base = wv * SC_LANES
          s_raw = s_base + iota16
          w_valid = s_raw < chunk_steps
          s_idx16 = jnp.minimum(s_raw, chunk_steps - 1)
          sum_kvi = zero_vec
          sum_kvo = zero_vec
          sum_qi = zero_vec
          sum_oo = zero_vec
          for b_lane in range(batch_size):
            g_idx = s_idx16 * batch_size + b_lane
            sum_kvi = sum_kvi + plsc.load_gather(kv_in_tok_vmem, [g_idx])
            sum_kvo = sum_kvo + plsc.load_gather(kv_out_tok_vmem, [g_idx])
            sum_qi = sum_qi + plsc.load_gather(q_in_tok_vmem, [g_idx])
            sum_oo = sum_oo + plsc.load_gather(o_out_tok_vmem, [g_idx])

          wait_base = s_idx16 * words_per_step + waits_off
          plsc.store_scatter(
              tape_vmem,
              [wait_base + schedule.StepWaits.kv_in.offset],
              _tokens_to_wait_rows(sum_kvi, kv_bytes_per_token),
              mask=w_valid,
          )
          plsc.store_scatter(
              tape_vmem,
              [wait_base + schedule.StepWaits.kv_out.offset],
              _tokens_to_wait_rows(sum_kvo, kv_bytes_per_token),
              mask=w_valid,
          )
          plsc.store_scatter(
              tape_vmem,
              [wait_base + schedule.StepWaits.q_in.offset],
              _tokens_to_wait_rows(sum_qi, q_bytes_per_token),
              mask=w_valid,
          )
          plsc.store_scatter(
              tape_vmem,
              [wait_base + schedule.StepWaits.o_out.offset],
              _tokens_to_wait_rows(sum_oo, o_bytes_per_token),
              mask=w_valid,
          )
          plsc.store_scatter(
              tape_vmem,
              [wait_base + schedule.StepWaits.lse_out.offset],
              _tokens_to_wait_rows(sum_oo, lse_bytes_per_token),
              mask=w_valid,
          )

        # Single contiguous VMEM -> HBM DMA for all `chunk_steps` steps.
        step0_a = pl.multiple_of(step0, chunk_steps)
        hbm_off = pl.multiple_of(step0_a * words_per_step, dma_align)
        pltpu.async_copy(
            tape_vmem.at[:chunk_tape_words],
            schedule_data_hbm.at[pl.ds(hbm_off, chunk_tape_words)],
            sem=None,
        ).wait()

        return (step0 + step_stride, w_lo, w_hi, w_lead)

      jax.lax.while_loop(
          _chunk_cond,
          _chunk_body,
          (worker_id * chunk_steps, init_win_lo, init_win_hi, init_win_lead),
      )

    # Complete Worker 0's overlapped actual_steps HBM write.
    @pl.when(worker_id == 0)
    def _wait_actual_steps():
      pltpu.make_async_copy(act_vmem, actual_steps_hbm, sem=None).wait()


def generate_rpa_metadata_sc(
    cu_q_lens: jax.Array,
    q_offsets: jax.Array,
    kv_cache_lens: jax.Array,
    kv_new_lens: jax.Array,
    distribution: jax.Array,
    page_indices: jax.Array,
    cfgs: configs.RpaConfigs,
    *,
    extra_scalars: Sequence[jax.Array] = (),
) -> schedule.RpaSchedule:
  """Runs the SparseCore planner kernel and returns `RpaSchedule` in HBM."""
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  assert sc_info is not None
  dma_align = _sc_dma_align_words(sc_info)
  selection = _select_chunk_and_window(cfgs, tpu_info)
  assert selection is not None
  chunk_steps, win_seqs, max_units, max_units_sq = selection

  num_cores = sc_info.num_cores
  num_subcores = sc_info.num_subcores
  total_workers = num_cores * num_subcores
  mesh = plsc.VectorSubcoreMesh(
      core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores
  )

  num_seqs = cfgs.serve.num_seqs
  num_seqs_aligned = utils.align_to(num_seqs, SC_LANES)
  pages_per_seq = cfgs.serve.pages_per_seq
  pages_aligned = (pages_per_seq % dma_align) == 0
  tier2_seqs = min(4, win_seqs)

  if not pages_aligned:
    t1_len = utils.align_to(pages_per_seq + dma_align - 1, dma_align)
    t2_len = utils.align_to(
        tier2_seqs * pages_per_seq + dma_align - 1, dma_align
    )
    t3_len = utils.align_to(
        win_seqs * pages_per_seq + dma_align - 1, dma_align
    )
    req_len = max(
        (num_seqs - 1) * pages_per_seq + t1_len,
        (num_seqs - tier2_seqs) * pages_per_seq + t2_len,
        (num_seqs - win_seqs) * pages_per_seq + t3_len,
    )
    if req_len > page_indices.shape[0]:
      page_indices = jnp.pad(page_indices, (0, req_len - page_indices.shape[0]))
  else:
    t3_len = win_seqs * pages_per_seq

  is_striped = (
      cfgs.serve.cp_group_size is not None
      and cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
  )
  cp_group_size = cfgs.serve.cp_group_size if is_striped else 1
  cp_rank_arr = (
      jnp.reshape(extra_scalars[0], (1,)).astype(jnp.int32)
      if is_striped
      else distribution
  )

  schedule_hbm = schedule.RpaSchedule.create_shape_dtype(
      cfgs, multiplier=cfgs.max_schedule_size_multiplier
  )
  words_per_step = schedule_hbm.words_per_step
  chunk_tasks = chunk_steps * cfgs.batch_size
  tape_vmem_len = utils.align_to(chunk_steps * words_per_step, SC_LANES)
  page_buf_len = utils.align_to(t3_len, SC_LANES)

  out_types = (
      schedule_hbm.data,
      jax.ShapeDtypeStruct((SC_LANES,), jnp.int32),
  )
  scratch_types = (
      pltpu.VMEM((SC_LANES,), jnp.int32),  # idx_dist_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # idx_cuq_tail_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # idx_seq_tail_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # idx_gather16_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # pg_gather16_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # dist_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # act_vmem
      pltpu.VMEM((SC_LANES,), jnp.int32),  # tmp_cs_vmem
      pltpu.VMEM((num_seqs_aligned + SC_LANES,), jnp.int32),  # cu_q_vmem
      pltpu.VMEM((num_seqs_aligned,), jnp.int32),  # q_off_vmem
      pltpu.VMEM((num_seqs_aligned,), jnp.int32),  # kv_cache_vmem
      pltpu.VMEM((num_seqs_aligned,), jnp.int32),  # kv_new_vmem
      pltpu.VMEM((max_units_sq,), jnp.int32),  # unit_s_vmem
      pltpu.VMEM((max_units_sq,), jnp.int32),  # unit_q_vmem
      pltpu.VMEM((max_units,), jnp.int32),  # unit_tend_vmem
      pltpu.VMEM((max_units,), jnp.int32),  # unit_stk_vmem
      pltpu.VMEM((max_units,), jnp.int32),  # unit_enk_vmem
      pltpu.VMEM((page_buf_len,), jnp.int32),  # page_buf_vmem
      pltpu.VMEM((tape_vmem_len,), jnp.int32),  # tape_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # s_out_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # k_out_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # wb_out_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # kv_in_tok_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # kv_out_tok_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # q_in_tok_vmem
      pltpu.VMEM((chunk_tasks,), jnp.int32),  # o_out_tok_vmem
      pltpu.SemaphoreType.DMA(()),  # sem_dist
      pltpu.SemaphoreType.DMA(()),  # sem_meta
      pltpu.SemaphoreType.DMA(()),  # sem_page
  )

  body = functools.partial(
      _rpa_metadata_schedule_sc_kernel,
      cfgs=cfgs,
      chunk_steps=chunk_steps,
      max_units=max_units,
      win_seqs=win_seqs,
      dma_align=dma_align,
      total_workers=total_workers,
      num_subcores=num_subcores,
      is_striped=is_striped,
      cp_group_size=cp_group_size,
  )
  sc_fn = pl.kernel(
      out_type=out_types,
      mesh=mesh,
      scratch_types=scratch_types,
      name="rpa_metadata_schedule_sc",
  )(body)
  schedule_data, actual_steps_16 = sc_fn(
      cu_q_lens,
      q_offsets,
      kv_cache_lens,
      kv_new_lens,
      distribution,
      page_indices,
      cp_rank_arr,
  )
  return schedule.RpaSchedule._from_buffers(  # pylint: disable=protected-access
      schedule_data, actual_steps_16[:1], cfgs
  )
