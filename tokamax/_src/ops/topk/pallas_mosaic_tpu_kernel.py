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

"""Exact top-k over fp32 score rows on SparseCore.

Single-stage multi-subcore selection with VMEM_SHARED global histogram:
1. For any batch size B and N up to ``num_subcores * max_slice_words``, rows
   are partitioned into P slices across the subcores of one SparseCore.
2. When P == 1, all subcores independently find the top-k on their full row
   in lock-free, single-subcore mode.
3. When P > 1, groups of P subcores on the same SparseCore cooperatively build
   and refine a global radix histogram in ``VMEM_SHARED`` to find the exact
   global threshold, compact candidate elements with a single ``key > lo_b``
   mask into VMEM once ``cnt <= k``, and emit only the final k winners directly
   to HBM in a single stage (plus fused ``sparsecore_topk_dcp_merge`` for DCP).
4. On 256 KB SparseCore tiles when rows exceed the single-subcore resident
   slice limit, a single-pass streaming path (P in {1, 2}) scans fixed tiles
   through VMEM with running monotone-key filtering and periodic pruning.

Output rows are the top-k column indices, ``-1`` suffix-padded, matching an
exact top-k over the given scores as a set. ``-inf`` scores and positions at
or beyond ``row_lengths`` are never selected. NaNs are unsupported.

By default the order of the indices is unspecified and equal boundary scores
may be broken differently. With ``ordered=True`` the indices are ascending, a
tie at the k-th score keeps the lowest columns, and -0.0 ties with +0.0.

Optimization Provenance:
  Single-stage ``VMEM_SHARED`` cooperative radix selection, 64K-word resident
  slices (``MAX_SLICE_WORDS = 64 * 1024``), single-mask (``key > lo_b``) VMEM
  candidate compaction, and fused ``sparsecore_topk_dcp_merge`` developed via
  Jetski Teamwork + Auto evolutionary RSI optimization.
"""

import functools
from typing import Any, cast

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
import numpy as np

LANES = 16
NUM_BUCKETS = 256
# Largest per-subcore resident slice, in 32-bit words (256KB single-buffered or
# 128KB double-buffered by emit_pipeline out of the 512KB tile memory on TPU7x).
MAX_SLICE_WORDS = 64 * 1024
MAX_DOUBLE_BUF_WORDS = 32 * 1024


def _sc_slice_word_limits(k: int = 0) -> tuple[int, int]:
  """Returns `(max_slice_words, max_double_buf_words)` for this SparseCore."""
  sc = pltpu.get_tpu_info().sparse_core
  vmem_bytes = sc.vmem_capacity_bytes if sc is not None else 512 * 1024
  num_subcores = sc.num_subcores if sc is not None else 16
  total_words = vmem_bytes // 4
  # Reserve space for worst-case scratch (histograms, row/key bufs, compaction)
  # plus ~4K words of compiler/pipeline headroom.
  scratch_words = num_subcores * NUM_BUCKETS + 8 * k + 4096
  # Reserve half of tile SPMEM for input slice buffer(s) so scratch buffers
  # (histograms, candidate compaction, peer gather) fit without spilling.
  max_slice_words = max(
      1,
      min(MAX_SLICE_WORDS, vmem_bytes // (2 * 4), total_words - scratch_words),
  )
  max_double_buf_words = max(1, max_slice_words // 2)
  return max_slice_words, max_double_buf_words


# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8

L0_SHIFT = 24
REFINEMENT_LEVELS = ((16, 0xFF), (8, 0xFF), (0, 0xFF))
MONO_MASK = 0x7FFFFFFF
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))

_STREAM_TILE_LEN = 8192
_STREAM_PRUNE_THRESH = 6144
_STREAM_MAX_K = 2048
_STREAM_MIN_GEN = 8
_STREAM_MAX_VMEM_BYTES = 256 * 1024

_STATE_ROW_LEN = 0
_STATE_N_BUF = 1
_STATE_TAU_KEY = 2
_STATE_PEER_COUNT = 3
_NUM_STATE_SLOTS = 4


def _cdiv(a, b):
  return (a + b - 1) // b


def _align_to(x, a):
  return _cdiv(x, a) * a


def _cdiv_dyn(x):
  return jnp.right_shift(x + (LANES - 1), 4)


def _vec_at(ref, idx):
  return ref[pl.ds(idx, LANES)][0]


def _monotone_key(bits):
  m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
  return jnp.bitwise_xor(bits, m)


def _key_window(prefix, shift):
  """Scalar bounds of the key range ``key >> shift == prefix``."""
  neg_inf_key = jnp.int32(KEY_NEG_INF)
  lo = jnp.left_shift(prefix, shift)
  hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
  return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)


def _zero_hist(glob_vmem, bound):
  def body(i):
    glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

  plsc.parallel_loop(0, bound, unroll=8)(body)


def _hist_add(glob_vmem, bucket, mask):
  """Accumulates one chunk's bucket counts into the histogram."""
  dup, last = plsc.scan_count(bucket, mask=mask)
  plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)


def _scan_glob(glob_vmem, bound):
  def body(i, carry):
    c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + carry
    glob_vmem[pl.ds(i * LANES, LANES)] = c
    return c[LANES - 1]

  return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)


def _find_bucket(glob_vmem, bound, thresh):
  def body(i, cnt):
    below = glob_vmem[pl.ds(i * LANES, LANES)] <= thresh
    return cnt + plsc.all_reduce_population_count(below)[0]

  return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)


def _topk_body(
    scores_hbm,  # i32[padded_b * p * slice_len] (fp32 score bits)
    lengths_hbm,  # i32[padded_b * p * LANES]
    out_hbm,  # i32[padded_b * k]
    keys_hbm,  # i32[padded_b * k] | None
    glob_vmem,
    rowbuf_vmem,
    keybuf_vmem,
    peer_hist_vmem,
    peer_idx_vmem,
    peer_key_vmem,
    cand_key_vmem,
    shared_hist_vmem,
    shared_counts_vmem,
    shared_idx_vmem,
    shared_key_vmem,
    *,
    b: int,
    n: int,
    k: int,
    p: int = 1,
    slice_len: int,
    num_waves: int,
    write_empty: bool,
    return_scores: bool,
    num_sc_cores: int,
    num_subcores: int,
    canonicalize_zero: bool = False,
    local_idxs_hbm: Any = None,
):
  dcp_merge = local_idxs_hbm is not None
  use_compact = (not dcp_merge) and (slice_len >= 8 * k)
  core = lax.axis_index("core")
  sub = lax.axis_index("subcore")
  flat = core * num_subcores + sub

  groups_per_core = num_subcores // p
  groups_per_chip = num_sc_cores * groups_per_core
  if p == num_subcores:
    group_id = jnp.int32(0)
    s = sub
    group_base = jnp.int32(0)
  else:
    group_id = jnp.right_shift(sub, int(np.log2(p)))
    s = jnp.bitwise_and(sub, jnp.int32(p - 1))
    group_base = group_id * p
  col_base = s * slice_len

  lane_iota = jnp.arange(LANES, dtype=jnp.int32)
  base_iota = lane_iota if p == 1 else col_base + lane_iota
  neg_inf_key = jnp.int32(KEY_NEG_INF)

  vec_at = _vec_at
  monotone_key = _monotone_key
  key_window = _key_window
  zero_hist = functools.partial(_zero_hist, glob_vmem)
  hist_add = functools.partial(_hist_add, glob_vmem)
  scan_glob = functools.partial(_scan_glob, glob_vmem)
  find_bucket = functools.partial(_find_bucket, glob_vmem)

  def sync_and_reduce_hist(slot: int, active_hist):
    """Synchronizes per-subcore histograms via VMEM_SHARED and reduces across P slices."""
    if p == 1:
      return

    @pl.when(active_hist)
    def _():
      dst_off = pl.multiple_of((slot * num_subcores + sub) * NUM_BUCKETS, LANES)
      pltpu.sync_copy(
          glob_vmem.at[pl.ds(0, NUM_BUCKETS)],
          shared_hist_vmem.at[pl.ds(dst_off, NUM_BUCKETS)],
      )

    plsc.subcore_barrier()

    @pl.when(active_hist)
    def _():
      src_off = pl.multiple_of(
          (slot * num_subcores + group_base) * NUM_BUCKETS, LANES
      )
      pltpu.sync_copy(
          shared_hist_vmem.at[pl.ds(src_off, p * NUM_BUCKETS)],
          peer_hist_vmem.at[pl.ds(0, p * NUM_BUCKETS)],
      )

      def reduce_hist_chunk(i):
        acc = peer_hist_vmem[pl.ds(i * LANES, LANES)]
        for t in range(1, p):
          acc = acc + peer_hist_vmem[pl.ds(t * NUM_BUCKETS + i * LANES, LANES)]
        glob_vmem[pl.ds(i * LANES, LANES)] = acc

      plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(reduce_hist_chunk)

  def _run_step(
      step,
      scores_vmem,
      len_slice_vmem,
      out_vmem: Any = None,
      keys_vmem: Any = None,
      local_idxs_vmem: Any = None,
  ):
    w = step.index[0]
    row = (
        w * (num_sc_cores * num_subcores) + flat
        if p == 1
        else w * groups_per_chip + core * groups_per_core + group_id
    )
    active = row < b
    row_eff_len = (
        jnp.int32(n) if dcp_merge else jnp.minimum(vec_at(len_slice_vmem, 0), n)
    )
    row_eff_len = jnp.where(active, row_eff_len, 0)

    if p == 1:
      i_hi = jnp.where(row_eff_len > 0, jnp.minimum(slice_len, row_eff_len), 0)
    else:
      i_hi = jnp.clip(row_eff_len - col_base, 0, slice_len)
    walk_chunks = _cdiv_dyn(i_hi)

    zero_hist(NUM_BUCKETS // LANES)

    @pl.when(i_hi > 0)
    def _():
      tail = (walk_chunks - 1) * LANES
      scores_vmem[pl.ds(tail, LANES)] = jnp.where(
          tail + lane_iota < i_hi,
          scores_vmem[pl.ds(tail, LANES)],
          jnp.int32(BITS_NEG_INF),
      )

      def hist0_body(i):
        key = monotone_key(scores_vmem[pl.ds(i * LANES, LANES)])
        if canonicalize_zero:
          # -0.0 has key -1 and +0.0 has key 0; merge them so that zeros tie.
          key = jnp.where(key == -1, jnp.int32(0), key)
        scores_vmem[pl.ds(i * LANES, LANES)] = key
        bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
        hist_add(bucket, key > neg_inf_key)

      plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

    sync_and_reduce_hist(0, active)

    total = scan_glob(NUM_BUCKETS // LANES)
    keep_all = total <= k

    b_star = find_bucket(NUM_BUCKETS // LANES, total - k)
    cum_at = vec_at(glob_vmem, b_star)
    cum_lo = jnp.where(
        b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0
    )
    c_hi = total - cum_at
    cnt = cum_at - cum_lo
    quota = k - c_hi

    prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
    shift = jnp.int32(L0_SHIFT)
    done = keep_all | (quota == cnt)

    def fill_body(i):
      rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
      if return_scores:
        keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
            (LANES,), BITS_NEG_INF, jnp.int32
        )

    if p == 1:
      fill_bound = (
          k // LANES if dcp_merge else jnp.where(total < k, k // LANES, 0)
      )
    else:
      fill_bound = jnp.where((s == 0) & (total < k), k // LANES, 0)
    plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

    compacted = jnp.bool_(False)
    n_cand = jnp.int32(0)
    cand_chunks = jnp.int32(0)

    def compact_body(i, coff, *, lo_b):
      key = scores_vmem[pl.ds(i * LANES, LANES)]
      col_offset = base_iota + i * LANES
      sel = key > lo_b
      plsc.store_compressed(
          cand_key_vmem.at[pl.ds(coff, LANES)],
          key,
          mask=sel,
      )
      plsc.store_compressed(
          peer_idx_vmem.at[pl.ds(coff, LANES)],
          col_offset,
          mask=sel,
      )
      return coff + plsc.all_reduce_population_count(sel)[0]

    for lvl_idx, (lvl_shift, lvl_mask) in enumerate(REFINEMENT_LEVELS, start=1):
      hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
      zero_hist(hist_bound)
      lo_excl, hi_incl = key_window(prefix, shift)

      if use_compact and lvl_idx in (1, 2):
        do_compact = (~done) & (~compacted) & (cnt <= k)
        n_cand_new = plsc.parallel_loop(
            0,
            jnp.where(do_compact, walk_chunks, 0),
            unroll=SCAN_UNROLL,
            carry=n_cand,
        )(functools.partial(compact_body, lo_b=lo_excl))
        n_cand = jnp.where(do_compact, n_cand_new, n_cand)
        compacted = compacted | do_compact
        cand_chunks = _cdiv_dyn(n_cand)

        @pl.when(do_compact & (n_cand > 0))
        def _():
          ctail = (cand_chunks - 1) * LANES
          cand_key_vmem[pl.ds(ctail, LANES)] = jnp.where(
              ctail + lane_iota < n_cand,
              cand_key_vmem[pl.ds(ctail, LANES)],
              neg_inf_key,
          )

      def ref_body(
          i,
          *,
          src_vmem,
          lvl_shift=lvl_shift,
          lvl_mask=lvl_mask,
          lo_excl=lo_excl,
          hi_incl=hi_incl,
      ):
        key = src_vmem[pl.ds(i * LANES, LANES)]
        match = (key > lo_excl) & (key <= hi_incl)
        bucket = jnp.bitwise_and(
            jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
        )
        hist_add(bucket, match)

      plsc.parallel_loop(
          0,
          jnp.where(done | compacted, 0, walk_chunks),
          unroll=SCAN_UNROLL,
      )(functools.partial(ref_body, src_vmem=scores_vmem))
      if use_compact:
        plsc.parallel_loop(
            0,
            jnp.where((~done) & compacted, cand_chunks, 0),
            unroll=4,
        )(functools.partial(ref_body, src_vmem=cand_key_vmem))

      sync_and_reduce_hist(lvl_idx % 2, ~done)

      sub_total = scan_glob(hist_bound)
      b2 = find_bucket(hist_bound, sub_total - quota)
      cum_at2 = vec_at(glob_vmem, b2)
      cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
      c_above2 = sub_total - cum_at2
      cnt2 = cum_at2 - cum_lo2
      quota2 = quota - c_above2

      width = shift - lvl_shift
      new_prefix = jnp.left_shift(prefix, width) | b2
      new_done = done | (quota2 == cnt2) | (quota2 == 0)

      prefix = jnp.where(done, prefix, new_prefix)
      shift = jnp.where(done, shift, jnp.int32(lvl_shift))
      c_hi = jnp.where(done, c_hi, c_hi + c_above2)
      quota = jnp.where(done, quota, quota2)
      cnt = jnp.where(done, cnt, cnt2)
      done = new_done

    lo_excl, hi_incl = key_window(prefix, shift)
    if p == 1:
      my_take = jnp.where(keep_all, 0, quota)
      take_all_ties = keep_all | (my_take >= cnt)
      gate = jnp.where(take_all_ties, lo_excl, hi_incl)
      whole_bucket = take_all_ties | (my_take <= 0)
    else:
      last_b = jnp.bitwise_and(prefix, jnp.int32(0xFF))

      def tie_body(t, carry):
        tb, cs = carry
        c_t = vec_at(peer_hist_vmem, t * NUM_BUCKETS + last_b)
        return (
            jnp.where(t < s, tb + c_t, tb),
            jnp.where(t == s, c_t, cs),
        )

      ties_before, cnt_s = plsc.parallel_loop(
          0, p, unroll=1, carry=(jnp.int32(0), jnp.int32(0))
      )(tie_body)

      global_take_all = keep_all | (quota >= cnt)
      global_drop_all = (~keep_all) & (quota <= 0)
      my_take = jnp.where(
          global_take_all,
          cnt_s,
          jnp.where(
              global_drop_all,
              0,
              jnp.clip(quota - ties_before, 0, cnt_s),
          ),
      )
      take_all_ties = global_take_all | ((my_take >= cnt_s) & (cnt_s > 0))
      gate = jnp.where(take_all_ties, lo_excl, hi_incl)
      whole_bucket = take_all_ties | (my_take <= 0)

    if dcp_merge:
      score_chunk_base = vec_at(len_slice_vmem, 0) * (k // LANES)
      emit_chunks = jnp.where(active, k // LANES, 0)

      def count_prior_ties(i, rank):
        key = scores_vmem[pl.ds(i * LANES, LANES)]
        in_set = (key > lo_excl) & (key <= hi_incl)
        return rank + plsc.all_reduce_population_count(in_set)[0]

      prior_ties = plsc.parallel_loop(
          0,
          jnp.where((~whole_bucket) & active, score_chunk_base, 0),
          unroll=4,
          carry=jnp.int32(0),
      )(count_prior_ties)
    else:
      score_chunk_base = 0
      emit_chunks = jnp.where(active, walk_chunks, 0)
      prior_ties = jnp.int32(0)

    def emit(i, woff, key, sel, *, from_cand=False):
      if dcp_merge:
        col_offset = local_idxs_vmem[pl.ds(i * LANES, LANES)]
        sel = sel & (col_offset >= 0)
      elif from_cand:
        col_offset = peer_idx_vmem[pl.ds(i * LANES, LANES)]
      else:
        col_offset = base_iota + i * LANES
      plsc.store_compressed(
          rowbuf_vmem.at[pl.ds(woff, LANES)],
          col_offset,
          mask=sel,
      )
      if return_scores:
        plsc.store_compressed(
            keybuf_vmem.at[pl.ds(woff, LANES)],
            monotone_key(key),
            mask=sel,
        )
      return woff + plsc.all_reduce_population_count(sel)[0]

    def emit_whole(i, woff):
      key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
      return emit(i, woff, key, key > gate)

    m_whole = plsc.parallel_loop(
        0,
        jnp.where(whole_bucket & (~compacted), emit_chunks, 0),
        unroll=SCAN_UNROLL,
        carry=jnp.int32(0),
    )(
        emit_whole
    )  # pytype: disable=bad-argument-type

    if use_compact:

      def emit_whole_cand(i, woff):
        key = cand_key_vmem[pl.ds(i * LANES, LANES)]
        return emit(i, woff, key, key > gate, from_cand=True)

      m_whole_cand = plsc.parallel_loop(
          0,
          jnp.where(whole_bucket & compacted & active, cand_chunks, 0),
          unroll=4,
          carry=jnp.int32(0),
      )(
          emit_whole_cand
      )  # pytype: disable=bad-argument-type
      m_whole = jnp.where(compacted, m_whole_cand, m_whole)

    def emit_ranked(i, carry):
      woff, rank = carry
      key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
      in_set = key > lo_excl
      strict = key > hi_incl
      tie_rank = (
          plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
          + rank
      )
      sel = strict | (in_set & (tie_rank <= my_take))
      return emit(i, woff, key, sel), tie_rank[LANES - 1]

    m_ranked, _ = plsc.parallel_loop(
        0,
        jnp.where((~whole_bucket) & (~compacted), emit_chunks, 0),
        unroll=4,
        carry=(jnp.int32(0), prior_ties),
    )(emit_ranked)

    if use_compact:

      def emit_ranked_cand(i, carry):
        woff, rank = carry
        key = cand_key_vmem[pl.ds(i * LANES, LANES)]
        in_set = key > lo_excl
        strict = key > hi_incl
        tie_rank = (
            plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
            + rank
        )
        sel = strict | (in_set & (tie_rank <= my_take))
        return emit(i, woff, key, sel, from_cand=True), tie_rank[LANES - 1]

      m_ranked_cand, _ = plsc.parallel_loop(
          0,
          jnp.where((~whole_bucket) & compacted & active, cand_chunks, 0),
          unroll=4,
          carry=(jnp.int32(0), jnp.int32(0)),
      )(emit_ranked_cand)
      m_ranked = jnp.where(compacted, m_ranked_cand, m_ranked)

    if p == 1:

      def copy_out(i):
        out_vmem[pl.ds(i * LANES, LANES)] = rowbuf_vmem[pl.ds(i * LANES, LANES)]
        if return_scores:
          keys_vmem[pl.ds(i * LANES, LANES)] = keybuf_vmem[
              pl.ds(i * LANES, LANES)
          ]

      plsc.parallel_loop(0, k // LANES, unroll=4)(copy_out)
    else:
      m_s = jnp.where(whole_bucket, m_whole, m_ranked)
      w_slot = jnp.bitwise_and(w, jnp.int32(1))
      glob_vmem[pl.ds(0, LANES)] = jnp.broadcast_to(m_s, (LANES,))

      @pl.when(active)
      def _():
        cnt_off = pl.multiple_of((w_slot * num_subcores + sub) * LANES, LANES)
        pltpu.sync_copy(
            glob_vmem.at[pl.ds(0, LANES)],
            shared_counts_vmem.at[pl.ds(cnt_off, LANES)],
        )

      chunks_s = _cdiv_dyn(m_s)
      aligned_m_s = pl.multiple_of(chunks_s * LANES, LANES)

      @pl.when(active & (s > 0) & (chunks_s > 0))
      def _():
        base_off = pl.multiple_of((w_slot * num_subcores + sub) * k, LANES)
        pltpu.sync_copy(
            rowbuf_vmem.at[pl.ds(0, aligned_m_s)],
            shared_idx_vmem.at[pl.ds(base_off, aligned_m_s)],
        )
        if return_scores:
          pltpu.sync_copy(
              keybuf_vmem.at[pl.ds(0, aligned_m_s)],
              shared_key_vmem.at[pl.ds(base_off, aligned_m_s)],
          )

      plsc.subcore_barrier()

      should_write = active & (jnp.bool_(write_empty) | (row_eff_len > 0))

      @pl.when((s == 0) & should_write)
      def _():
        grp_cnt_off = pl.multiple_of(
            (w_slot * num_subcores + group_base) * LANES, LANES
        )
        pltpu.sync_copy(
            shared_counts_vmem.at[pl.ds(grp_cnt_off, p * LANES)],
            peer_hist_vmem.at[pl.ds(0, p * LANES)],
        )

        all_true = jnp.ones((LANES,), dtype=jnp.bool_)

        def gather_peer(t, woff):
          m_t = vec_at(peer_hist_vmem, t * LANES)
          chunks_t = _cdiv_dyn(m_t)
          aligned_m_t = pl.multiple_of(chunks_t * LANES, LANES)

          @pl.when(chunks_t > 0)
          def _():
            peer_off = pl.multiple_of(
                (w_slot * num_subcores + group_base + t) * k, LANES
            )
            pltpu.sync_copy(
                shared_idx_vmem.at[pl.ds(peer_off, aligned_m_t)],
                peer_idx_vmem.at[pl.ds(0, aligned_m_t)],
            )
            if return_scores:
              pltpu.sync_copy(
                  shared_key_vmem.at[pl.ds(peer_off, aligned_m_t)],
                  peer_key_vmem.at[pl.ds(0, aligned_m_t)],
              )

            full_chunks = jnp.right_shift(m_t, 4)

            def append_full(c):
              plsc.store_compressed(
                  rowbuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                  peer_idx_vmem[pl.ds(c * LANES, LANES)],
                  mask=all_true,
              )
              if return_scores:
                plsc.store_compressed(
                    keybuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                    peer_key_vmem[pl.ds(c * LANES, LANES)],
                    mask=all_true,
                )

            plsc.parallel_loop(0, full_chunks, unroll=4)(append_full)

            tail_rem = jnp.bitwise_and(m_t, jnp.int32(LANES - 1))
            tail_sel = lane_iota < tail_rem
            tail_off = woff + full_chunks * LANES
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(tail_off, LANES)],
                peer_idx_vmem[pl.ds(full_chunks * LANES, LANES)],
                mask=tail_sel,
            )
            if return_scores:
              plsc.store_compressed(
                  keybuf_vmem.at[pl.ds(tail_off, LANES)],
                  peer_key_vmem[pl.ds(full_chunks * LANES, LANES)],
                  mask=tail_sel,
              )

          return woff + m_t

        plsc.parallel_loop(1, p, unroll=1, carry=m_s)(
            gather_peer
        )  # pytype: disable=bad-argument-type

        out_off = pl.multiple_of(row * k, LANES)
        pltpu.sync_copy(
            rowbuf_vmem.at[pl.ds(0, k)],
            out_hbm.at[pl.ds(out_off, k)],
        )
        if return_scores:
          pltpu.sync_copy(
              keybuf_vmem.at[pl.ds(0, k)],
              keys_hbm.at[pl.ds(out_off, k)],
          )

  cores_per_chip = num_sc_cores * num_subcores
  _, max_double_buf_words = _sc_slice_word_limits(k)
  buf_count = 1 if (num_waves == 1 or slice_len > max_double_buf_words) else 2
  if p == 1:
    in_specs = (
        pl.BlockSpec(
            (slice_len,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
        pl.BlockSpec(
            (LANES,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    if return_scores:

      def pipeline_step_p1_scores(
          step, scores_vmem, len_slice_vmem, out_vmem, keys_vmem
      ):
        _run_step(step, scores_vmem, len_slice_vmem, out_vmem, keys_vmem)

      out_specs = (
          pl.BlockSpec(
              (k,),
              lambda w: (w * cores_per_chip + flat,),
              pipeline_mode=pl.Buffered(buf_count),
          ),
          pl.BlockSpec(
              (k,),
              lambda w: (w * cores_per_chip + flat,),
              pipeline_mode=pl.Buffered(buf_count),
          ),
      )
      pltpu.emit_pipeline(
          pipeline_step_p1_scores,
          grid=(num_waves,),
          in_specs=in_specs,
          out_specs=out_specs,
          _explicit_indices=True,
      )(scores_hbm, lengths_hbm, out_hbm, keys_hbm)
    else:

      def pipeline_step_p1_idx(step, scores_vmem, len_slice_vmem, *rest_vmem):
        _run_step(
            step,
            scores_vmem,
            len_slice_vmem,
            rest_vmem[-1],
            None,
            rest_vmem[0] if dcp_merge else None,
        )

      out_specs = (
          pl.BlockSpec(
              (k,),
              lambda w: (w * cores_per_chip + flat,),
              pipeline_mode=pl.Buffered(buf_count),
          ),
      )
      extra_in = (local_idxs_hbm,) if dcp_merge else ()
      pltpu.emit_pipeline(
          pipeline_step_p1_idx,
          grid=(num_waves,),
          in_specs=(*in_specs, *out_specs) if dcp_merge else in_specs,
          out_specs=out_specs,
          _explicit_indices=True,
      )(scores_hbm, lengths_hbm, *extra_in, out_hbm)
  else:

    def pipeline_step_coop(step, scores_vmem, len_slice_vmem):
      _run_step(step, scores_vmem, len_slice_vmem)

    in_specs = (
        pl.BlockSpec(
            (slice_len,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
        pl.BlockSpec(
            (LANES,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    pltpu.emit_pipeline(
        pipeline_step_coop,
        grid=(num_waves,),
        in_specs=in_specs,
        out_specs=(),
        _explicit_indices=True,
    )(scores_hbm, lengths_hbm)


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n], or any shape holding b * n scores
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    local_idxs: jax.Array | None = None,  # i32[b, k]
    p: int = 1,
    write_empty: bool = True,
    return_scores: bool = True,
    scheduling_group_id: int | None = None,
    shape: tuple[int, int] | None = None,
    canonicalize_zero: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Single-stage SparseCore top-k on all subcores of the chip.

  When ``p == 1``, each subcore processes a full row independently.
  When ``p > 1``, groups of ``p`` subcores on the same SparseCore cooperatively
  process a row using a shared global histogram in ``VMEM_SHARED``.

  ``scores`` may be f32 or the same values already bitcast to i32; the kernel
  compares raw bits either way. With ``shape=(b, n)``, ``scores`` is read as
  those rows in row-major order.

  Returns:
    The i32[b, k] indices, or (indices, i32[b, k] score bits) if
    ``return_scores``.
  """
  b, n = scores.shape if shape is None else shape
  info = pltpu.get_tpu_info()
  sc = info.sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore is not available")

  words = (
      scores
      if scores.dtype == jnp.int32
      else jax.lax.bitcast_convert_type(scores, jnp.int32)
  )
  groups_per_chip = sc.num_cores * (sc.num_subcores // p)
  # Columns past n are padding; row lengths keep the kernel from reading them.
  slice_len = _align_to(_cdiv(n, p), LANES)
  num_waves = _cdiv(b, groups_per_chip)
  padded_b = num_waves * groups_per_chip
  pad_b = padded_b - b
  pad_n = slice_len * p - n
  if pad_b > 0 or pad_n > 0:
    words = jnp.pad(words.reshape(b, n), ((0, pad_b), (0, pad_n)))

  lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
  if p > 1:
    lengths = jnp.repeat(lengths, p)
  lengths_2d = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1)))

  extra_inputs = ()
  if local_idxs is not None:
    local_words = local_idxs.astype(jnp.int32)
    if pad_b > 0:
      local_words = jnp.pad(
          local_words, ((0, pad_b), (0, 0)), constant_values=-1
      )
    extra_inputs = (local_words.reshape(-1),)

  mesh = plsc.VectorSubcoreMesh(
      num_cores=sc.num_cores,
      num_subcores=sc.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  slot_type = jax.ShapeDtypeStruct((padded_b * k,), jnp.int32)
  out_type = (slot_type, slot_type if return_scores else None)

  use_compact = (local_idxs is None) and (slice_len >= 8 * k)
  cand_cap = 2 * k
  scratch_types = (
      pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
      pltpu.VMEM((k + LANES,), jnp.int32),  # rowbuf_vmem
      pltpu.VMEM((k + LANES,), jnp.int32)
      if return_scores
      else None,  # keybuf_vmem
      pltpu.VMEM((p * NUM_BUCKETS + LANES,), jnp.int32)
      if p > 1
      else None,  # peer_hist_vmem
      pltpu.VMEM(((cand_cap if use_compact else k) + LANES,), jnp.int32)
      if (p > 1 or use_compact)
      else None,  # peer_idx_vmem
      pltpu.VMEM((k + LANES,), jnp.int32)
      if (p > 1 and return_scores)
      else None,  # peer_key_vmem
      pltpu.VMEM((cand_cap + LANES,), jnp.int32)
      if use_compact
      else None,  # cand_key_vmem
      pltpu.VMEM_SHARED((2 * sc.num_subcores * NUM_BUCKETS,), jnp.int32)
      if p > 1
      else None,  # shared_hist_vmem
      pltpu.VMEM_SHARED((2 * sc.num_subcores * LANES,), jnp.int32)
      if p > 1
      else None,  # shared_counts_vmem
      pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
      if p > 1
      else None,  # shared_idx_vmem
      pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
      if (p > 1 and return_scores)
      else None,  # shared_key_vmem
  )

  body_fn = functools.partial(
      _topk_body,
      b=b,
      n=n,
      k=k,
      p=p,
      slice_len=slice_len,
      num_waves=num_waves,
      write_empty=write_empty,
      return_scores=return_scores,
      num_sc_cores=sc.num_cores,
      num_subcores=sc.num_subcores,
      canonicalize_zero=canonicalize_zero,
  )
  if local_idxs is not None:
    orig_body = body_fn
    body_fn = lambda s, l, idx, *r: orig_body(s, l, *r, local_idxs_hbm=idx)

  out = pl.kernel(
      body_fn,
      out_type=out_type,
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=True,
          needs_layout_passes=False,
          opt_level=jax.experimental.mosaic.OptLevel.O3,
      ),
      scratch_types=scratch_types,
      mesh=mesh,
      name=f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}",
  )(words.reshape(-1), lengths_2d.reshape(-1), *extra_inputs)
  if scheduling_group_id is not None:
    out = xla_metadata.set_xla_metadata(
        out, _scheduling_group_id=scheduling_group_id
    )
  slots, keys = cast(Any, out)  # pyrefly: ignore[not-iterable]
  slots_2d = slots.reshape(padded_b, k)[:b]
  if return_scores:
    assert keys is not None
    keys_2d = keys.reshape(padded_b, k)[:b]
    return slots_2d, keys_2d
  return slots_2d


def _select_bucket(glob_vmem, bound, target_rank):
  """Scans histogram and returns ``(bucket, total, count_above, count)``."""
  total = _scan_glob(glob_vmem, bound)
  b_star = _find_bucket(glob_vmem, bound, total - target_rank)
  cum_at = _vec_at(glob_vmem, b_star)
  cum_lo = jnp.where(
      b_star > 0, _vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0
  )
  return b_star, total, total - cum_at, cum_at - cum_lo


def _stream_topk_body(
    # Inputs.
    scores_hbm,  # [b * p * slice_len] int32 (fp32 score bits)
    lengths_hbm,  # [b * LANES] int32
    # Outputs.
    out_hbm,  # [b * k] int32
    # Scratch.
    glob_vmem,  # [NUM_BUCKETS + LANES] int32
    tmp_key_vmem,  # [k + LANES] int32
    tmp_idx_vmem,  # [k + LANES] int32
    cand_key_vmem,  # [cand_cap + LANES] int32
    cand_idx_vmem,  # [cand_cap + LANES] int32
    state_vmem,  # [_NUM_STATE_SLOTS * LANES] int32
    shared_key_vmem,  # [num_subcores * k] int32 (p == 2 only; else None)
    shared_idx_vmem,  # [num_subcores * k] int32 (p == 2 only; else None)
    shared_cnt_vmem,  # [num_subcores * LANES] int32 (p == 2 only; else None)
    *,
    b: int,
    n: int,
    k: int,
    p: int,
    tile_len: int,
    num_tiles: int,
    slice_len: int,
    num_waves: int,
    prune_thresh: int,
    num_sc_cores: int,
    num_subcores: int,
):
  """Single-pass continuous-pipeline streaming top-k body (p=1 or p=2)."""
  core = lax.axis_index("core")
  sub = lax.axis_index("subcore")
  groups_per_core = num_subcores // p
  groups_per_chip = num_sc_cores * groups_per_core
  if p == 1:
    group_id = sub
    s = jnp.int32(0)
  else:
    group_id = jnp.right_shift(sub, 1)
    s = jnp.bitwise_and(sub, jnp.int32(1))
  group_flat = core * groups_per_core + group_id
  my_waves = jnp.where(
      group_flat < b,
      (b - 1 - group_flat) // groups_per_chip + 1,
      jnp.int32(0),
  )
  col_base = s * slice_len

  lane_iota = jnp.arange(LANES, dtype=jnp.int32)
  neg_inf_key = jnp.int32(KEY_NEG_INF)

  def state_ref(slot: int):
    return state_vmem.at[slot * LANES : (slot + 1) * LANES]

  def set_state(slot: int, val):
    state_vmem[slot * LANES : (slot + 1) * LANES] = jnp.broadcast_to(
        val, (LANES,)
    )

  def get_state(slot: int):
    return state_vmem[slot * LANES : (slot + 1) * LANES][0]

  def copy_tmp_to_cand(count):
    def body(i):
      cand_key_vmem[pl.ds(i * LANES, LANES)] = tmp_key_vmem[
          pl.ds(i * LANES, LANES)
      ]
      cand_idx_vmem[pl.ds(i * LANES, LANES)] = tmp_idx_vmem[
          pl.ds(i * LANES, LANES)
      ]

    plsc.parallel_loop(0, _cdiv_dyn(count), unroll=4)(body)

  def mask_cand_tail(count):
    @pl.when(count > 0)
    def _():
      tail = (_cdiv_dyn(count) - 1) * LANES
      cand_key_vmem[pl.ds(tail, LANES)] = jnp.where(
          tail + lane_iota < count,
          cand_key_vmem[pl.ds(tail, LANES)],
          neg_inf_key,
      )

  def prune_candidates(
      n_buf, *, write_keys: bool = True, fill_neg1: bool = False
  ):
    buf_chunks = _cdiv_dyn(n_buf)
    mask_cand_tail(n_buf)

    need_radix = n_buf > k
    hist0_bound = jnp.where(need_radix, NUM_BUCKETS // LANES, 0)
    _zero_hist(glob_vmem, hist0_bound)

    def hist0_body(i):
      key = cand_key_vmem[pl.ds(i * LANES, LANES)]
      bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
      _hist_add(glob_vmem, bucket, key > neg_inf_key)

    plsc.parallel_loop(0, jnp.where(need_radix, buf_chunks, 0), unroll=4)(
        hist0_body
    )
    b_star, total, c_hi, cnt = _select_bucket(glob_vmem, hist0_bound, k)
    keep_all = (~need_radix) | (total <= k)
    quota = k - c_hi
    prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
    shift = jnp.int32(L0_SHIFT)
    done = keep_all | (quota == cnt)

    for lvl_shift, lvl_mask in REFINEMENT_LEVELS:
      hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
      _zero_hist(glob_vmem, hist_bound)
      lo_excl, hi_incl = _key_window(prefix, shift)

      def ref_body(
          i,
          *,
          lvl_shift=lvl_shift,
          lvl_mask=lvl_mask,
          lo_excl=lo_excl,
          hi_incl=hi_incl,
      ):
        key = cand_key_vmem[pl.ds(i * LANES, LANES)]
        match = (key > lo_excl) & (key <= hi_incl)
        bucket = jnp.bitwise_and(
            jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
        )
        _hist_add(glob_vmem, bucket, match)

      plsc.parallel_loop(0, jnp.where(done, 0, buf_chunks), unroll=4)(ref_body)
      b2, _, c_above2, cnt2 = _select_bucket(glob_vmem, hist_bound, quota)
      quota2 = quota - c_above2
      width = shift - lvl_shift
      prefix = jnp.where(done, prefix, jnp.left_shift(prefix, width) | b2)
      shift = jnp.where(done, shift, jnp.int32(lvl_shift))
      quota = jnp.where(done, quota, quota2)
      cnt = jnp.where(done, cnt, cnt2)
      done = done | (quota2 == cnt2) | (quota2 == 0)

    lo_excl, hi_incl = _key_window(prefix, shift)
    my_take = jnp.where(keep_all, 0, quota)
    take_all = keep_all | (my_take >= cnt)
    gate = jnp.where(
        keep_all, neg_inf_key, jnp.where(take_all, lo_excl, hi_incl)
    )
    whole_bucket = take_all | (my_take <= 0)

    if fill_neg1:

      def fill_neg1_body(i):
        tmp_idx_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
            (LANES,), -1, jnp.int32
        )

      plsc.parallel_loop(
          0, jnp.where((~need_radix) | (total < k), k // LANES, 0), unroll=4
      )(fill_neg1_body)

    def emit(i, woff, key, sel):
      plsc.store_compressed(
          tmp_idx_vmem.at[pl.ds(woff, LANES)],
          cand_idx_vmem[pl.ds(i * LANES, LANES)],
          mask=sel,
      )
      if write_keys:
        plsc.store_compressed(
            tmp_key_vmem.at[pl.ds(woff, LANES)], key, mask=sel
        )
      return woff + plsc.all_reduce_population_count(sel)[0]

    def emit_whole(i, woff):
      key = cand_key_vmem[pl.ds(i * LANES, LANES)]
      return emit(i, woff, key, key > gate)

    def emit_ranked(i, carry):
      woff, rank = carry
      key = cand_key_vmem[pl.ds(i * LANES, LANES)]
      in_set = key > lo_excl
      strict = key > hi_incl
      tie_rank = (
          plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
          + rank
      )
      sel = strict | (in_set & (tie_rank <= my_take))
      return emit(i, woff, key, sel), tie_rank[LANES - 1]

    m_whole = plsc.parallel_loop(
        0, jnp.where(whole_bucket, buf_chunks, 0), unroll=4, carry=jnp.int32(0)
    )(emit_whole)
    m_ranked, _ = plsc.parallel_loop(
        0,
        jnp.where(~whole_bucket, buf_chunks, 0),
        unroll=4,
        carry=(jnp.int32(0), jnp.int32(0)),
    )(emit_ranked)
    kept = jnp.where(whole_bucket, m_whole, m_ranked)
    # Every kept key is >= (lo_excl + 1) when taking the whole boundary bucket
    # and >= hi_incl otherwise, so future keys <= kth_lb cannot enter.
    has_k_valid = need_radix & (total >= k)
    kth_lb = jnp.where(
        has_k_valid, jnp.where(take_all, lo_excl + 1, hi_incl), neg_inf_key
    )
    return kept, kth_lb

  def tile_step(step, tile_vmem):
    w, t = step.index
    row = w * groups_per_chip + group_flat
    is_last = t == (num_tiles - 1)
    if p == 2:
      # Only s == 1 writes shared_*_vmem, so wave parity double-buffers across
      # the two halves of the num_subcores-sized shared allocation.
      shared_slot = (
          jnp.bitwise_and(w, jnp.int32(1)) * groups_per_core + group_id
      )
      cnt_off = pl.multiple_of(shared_slot * LANES, LANES)
      shared_off = pl.multiple_of(shared_slot * k, LANES)

    @pl.when(t == 0)
    def _():
      len_off = pl.multiple_of(row * LANES, LANES)
      pltpu.sync_copy(
          lengths_hbm.at[pl.ds(len_off, LANES)],
          state_ref(_STATE_ROW_LEN),
      )
      set_state(
          _STATE_ROW_LEN,
          jnp.clip(get_state(_STATE_ROW_LEN), jnp.int32(0), jnp.int32(n)),
      )
      set_state(_STATE_N_BUF, jnp.int32(0))
      set_state(_STATE_TAU_KEY, neg_inf_key)

    row_eff_len = get_state(_STATE_ROW_LEN)
    slice_hi = jnp.clip(row_eff_len - col_base, 0, slice_len)
    t_base = t * tile_len
    t_hi = jnp.clip(slice_hi - t_base, 0, tile_len)
    t_chunks = _cdiv_dyn(t_hi)

    @pl.when((t_hi < tile_len) & (t_hi > 0))
    def _():
      tail = (t_chunks - 1) * LANES
      tile_vmem[pl.ds(tail, LANES)] = jnp.where(
          tail + lane_iota < t_hi,
          tile_vmem[pl.ds(tail, LANES)],
          jnp.int32(BITS_NEG_INF),
      )

    n_buf = get_state(_STATE_N_BUF)
    tau_key = get_state(_STATE_TAU_KEY)
    tile_iota = col_base + t_base + lane_iota

    def filter_tile(i, coff):
      key = _monotone_key(tile_vmem[pl.ds(i * LANES, LANES)])
      sel = key > tau_key
      plsc.store_compressed(
          cand_key_vmem.at[pl.ds(coff, LANES)], key, mask=sel
      )
      plsc.store_compressed(
          cand_idx_vmem.at[pl.ds(coff, LANES)],
          tile_iota + i * LANES,
          mask=sel,
      )
      return coff + plsc.all_reduce_population_count(sel)[0]

    new_n = plsc.parallel_loop(0, t_chunks, unroll=SCAN_UNROLL, carry=n_buf)(
        filter_tile
    )

    @pl.when(~is_last)
    def _():
      set_state(_STATE_N_BUF, new_n)

      @pl.when(new_n > prune_thresh)
      def _():
        kept, kth_lb = prune_candidates(new_n, write_keys=True)
        copy_tmp_to_cand(kept)
        set_state(_STATE_N_BUF, kept)
        set_state(_STATE_TAU_KEY, kth_lb)

    if p == 1:

      @pl.when(is_last)
      def _():
        prune_candidates(new_n, write_keys=False, fill_neg1=True)
        out_off = pl.multiple_of(row * k, LANES)
        pltpu.sync_copy(tmp_idx_vmem.at[:k], out_hbm.at[pl.ds(out_off, k)])

    else:

      @pl.when(is_last)
      def _():
        kept, _ = prune_candidates(new_n, write_keys=True)
        set_state(_STATE_N_BUF, kept)

        @pl.when(s == 0)
        def _():
          copy_tmp_to_cand(kept)
          mask_cand_tail(kept)

        @pl.when(s == 1)
        def _():
          pltpu.sync_copy(
              state_ref(_STATE_N_BUF),
              shared_cnt_vmem.at[pl.ds(cnt_off, LANES)],
          )
          kept_chunks = _cdiv_dyn(kept)
          aligned_kept = pl.multiple_of(kept_chunks * LANES, LANES)

          @pl.when(kept_chunks > 0)
          def _():
            pltpu.sync_copy(
                tmp_key_vmem.at[pl.ds(0, aligned_kept)],
                shared_key_vmem.at[pl.ds(shared_off, aligned_kept)],
            )
            pltpu.sync_copy(
                tmp_idx_vmem.at[pl.ds(0, aligned_kept)],
                shared_idx_vmem.at[pl.ds(shared_off, aligned_kept)],
            )

        plsc.subcore_barrier()

        @pl.when(s == 0)
        def _():
          k0 = get_state(_STATE_N_BUF)
          aligned_k0 = pl.multiple_of(_cdiv_dyn(k0) * LANES, LANES)
          pltpu.sync_copy(
              shared_cnt_vmem.at[pl.ds(cnt_off, LANES)],
              state_ref(_STATE_PEER_COUNT),
          )
          k1 = get_state(_STATE_PEER_COUNT)
          k1_chunks = _cdiv_dyn(k1)
          aligned_k1 = pl.multiple_of(k1_chunks * LANES, LANES)

          @pl.when(k1_chunks > 0)
          def _():
            pltpu.sync_copy(
                shared_key_vmem.at[pl.ds(shared_off, aligned_k1)],
                cand_key_vmem.at[pl.ds(aligned_k0, aligned_k1)],
            )
            pltpu.sync_copy(
                shared_idx_vmem.at[pl.ds(shared_off, aligned_k1)],
                cand_idx_vmem.at[pl.ds(aligned_k0, aligned_k1)],
            )

          prune_candidates(aligned_k0 + k1, write_keys=False, fill_neg1=True)
          out_off = pl.multiple_of(row * k, LANES)
          pltpu.sync_copy(tmp_idx_vmem.at[:k], out_hbm.at[pl.ds(out_off, k)])

  if slice_len % tile_len == 0:
    def idx_map(w, t):
      row = w * groups_per_chip + group_flat
      return ((row * p + s) * num_tiles + t,)

    in_spec = pl.BlockSpec((tile_len,), idx_map, pipeline_mode=pl.Buffered(2))
  else:
    def idx_map(w, t):
      row = w * groups_per_chip + group_flat
      start = pl.multiple_of((row * p + s) * slice_len + t * tile_len, LANES)
      size = pl.multiple_of(
          jnp.minimum(tile_len, slice_len - t * tile_len), LANES
      )
      return (pl.ds(start, size),)

    in_spec = pl.BlockSpec(
        (pl.BoundedSlice(tile_len),), idx_map, pipeline_mode=pl.Buffered(2)
    )

  pltpu.emit_pipeline(
      tile_step,
      grid=(my_waves, num_tiles),
      in_specs=(in_spec,),
      out_specs=(),
      _explicit_indices=True,
  )(scores_hbm)

  if p == 2:
    # Inactive tail groups run fewer pipeline waves than active groups; match
    # the remaining subcore_barrier() count so all subcores stay synchronized.
    @pl.when(my_waves < num_waves)
    def _():
      lax.fori_loop(
          my_waves, num_waves, lambda _, __: plsc.subcore_barrier(), None
      )


def _stream_required_vmem_bytes(
    k: int,
    tile_len: int = _STREAM_TILE_LEN,
    prune_thresh: int = _STREAM_PRUNE_THRESH,
) -> int:
  """Returns minimum per-subcore VMEM bytes required by streaming top-k."""
  cand_cap = max(prune_thresh + tile_len, 2 * k)
  # Double-buffered input tile + glob, tmp_{key,idx}, cand_{key,idx}, state,
  # plus compiler/pipeline headroom.
  words = (
      2 * tile_len
      + (NUM_BUCKETS + LANES)
      + 2 * (k + LANES)
      + 2 * (cand_cap + LANES)
      + _NUM_STATE_SLOTS * LANES
      + 4096
  )
  return words * 4


def _sc_singlepass_stream_topk(
    scores: jax.Array,
    k: int,
    row_lengths: jax.Array,
    *,
    p: int,
    scheduling_group_id: int | None = None,
    shape: tuple[int, int] | None = None,
    tile_len: int = _STREAM_TILE_LEN,
    prune_thresh: int = _STREAM_PRUNE_THRESH,
) -> jax.Array:
  """Single-pass continuous-pipeline streaming exact top-k (p=1 or p=2)."""
  if p not in (1, 2):
    raise ValueError(f"Expected p in (1, 2), got {p}")
  if tile_len <= 0 or tile_len % LANES != 0:
    raise ValueError(
        f"tile_len must be a positive multiple of {LANES}, got {tile_len}"
    )
  if prune_thresh < k:
    raise ValueError(f"prune_thresh ({prune_thresh}) must be >= {k=}")
  b, n = scores.shape if shape is None else shape
  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore is not available")
  if sc.num_subcores % p != 0:
    raise ValueError(f"num_subcores ({sc.num_subcores}) not divisible by {p=}")
  groups_per_core = sc.num_subcores // p
  groups_per_chip = sc.num_cores * groups_per_core
  align = LANES * p
  padded_n = _cdiv(n, align) * align
  slice_len = padded_n // p
  num_tiles = _cdiv(slice_len, tile_len)
  num_waves = _cdiv(b, groups_per_chip)

  words = (
      scores
      if scores.dtype == jnp.int32
      else jax.lax.bitcast_convert_type(scores, jnp.int32)
  )
  if padded_n > n:
    words = jnp.pad(words.reshape(b, n), ((0, 0), (0, padded_n - n)))
  lengths_2d = jnp.pad(
      row_lengths.astype(jnp.int32)[:, None], ((0, 0), (0, LANES - 1))
  )

  # Candidate count never exceeds prune_thresh before a tile and grows by at
  # most tile_len; p=2 final merge holds at most 2 * k candidates.
  cand_cap = max(prune_thresh + tile_len, 2 * k)

  mesh = plsc.VectorSubcoreMesh(
      num_cores=sc.num_cores,
      num_subcores=sc.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  out = pl.kernel(
      functools.partial(
          _stream_topk_body,
          b=b,
          n=n,
          k=k,
          p=p,
          tile_len=tile_len,
          num_tiles=num_tiles,
          slice_len=slice_len,
          num_waves=num_waves,
          prune_thresh=prune_thresh,
          num_sc_cores=sc.num_cores,
          num_subcores=sc.num_subcores,
      ),
      out_type=jax.ShapeDtypeStruct((b * k,), jnp.int32),
      scratch_types=(
          pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
          pltpu.VMEM((k + LANES,), jnp.int32),  # tmp_key_vmem
          pltpu.VMEM((k + LANES,), jnp.int32),  # tmp_idx_vmem
          pltpu.VMEM((cand_cap + LANES,), jnp.int32),  # cand_key_vmem
          pltpu.VMEM((cand_cap + LANES,), jnp.int32),  # cand_idx_vmem
          pltpu.VMEM((_NUM_STATE_SLOTS * LANES,), jnp.int32),  # state_vmem
          pltpu.VMEM_SHARED((sc.num_subcores * k,), jnp.int32)
          if p == 2
          else None,  # shared_key_vmem
          pltpu.VMEM_SHARED((sc.num_subcores * k,), jnp.int32)
          if p == 2
          else None,  # shared_idx_vmem
          pltpu.VMEM_SHARED((sc.num_subcores * LANES,), jnp.int32)
          if p == 2
          else None,  # shared_cnt_vmem
      ),
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=True,
          needs_layout_passes=False,
          opt_level=jax.experimental.mosaic.OptLevel.O3,
      ),
      mesh=mesh,
      name=f"sc_topk_sp_b{b}_n{n}_k{k}_p{p}",
  )(words.reshape(-1), lengths_2d.reshape(-1))
  if scheduling_group_id is not None:
    out = xla_metadata.set_xla_metadata(
        out, _scheduling_group_id=scheduling_group_id
    )
  return cast(jax.Array, out).reshape(b, k)


def _pick_singlepass_stream_p(
    b: int,
    n: int,
    k: int,
    *,
    ordered: bool,
    return_scores: bool,
    write_empty_rows: bool,
) -> int | None:
  """Returns streaming partition factor (1 or 2), or None if ineligible."""
  tpu_info = pltpu.get_tpu_info()
  sc = tpu_info.sparse_core
  if sc is None:
    return None
  max_slice_words, _ = _sc_slice_word_limits(k)
  cores_per_chip = sc.num_cores * sc.num_subcores
  half_chip = cores_per_chip // 2
  required_vmem = _stream_required_vmem_bytes(k)
  eligible = (
      not ordered
      and not return_scores
      and write_empty_rows
      and n > max_slice_words
      and (b >= half_chip or n > sc.num_subcores * max_slice_words)
      and k <= _STREAM_MAX_K
      and tpu_info.generation >= _STREAM_MIN_GEN
      and sc.num_lanes == LANES
      and required_vmem <= sc.vmem_capacity_bytes <= _STREAM_MAX_VMEM_BYTES
  )
  if not eligible:
    return None
  if b > half_chip or sc.num_subcores < 2 or sc.num_subcores % 2 != 0:
    return 1
  return 2


def _pick_partition(b: int, n: int, k: int) -> int:
  """Picks the power-of-two partition factor P (1..num_subcores) per row to

  maximize subcore utilization across subcores while fitting in VMEM and
  VMEM_SHARED.
  """
  sc = pltpu.get_tpu_info().sparse_core
  num_subcores = sc.num_subcores if sc is not None else 16
  cores_per_chip = (sc.num_cores * sc.num_subcores) if sc is not None else 32
  max_slice_words, max_double_buf_words = _sc_slice_word_limits(k)
  max_slice = (
      max_double_buf_words
      if n <= num_subcores * max_double_buf_words
      else max_slice_words
  )
  p_min = _cdiv(n, max_slice)
  p = 1
  while p < p_min:
    p *= 2
  if p > num_subcores or num_subcores % p != 0:
    raise NotImplementedError(
        f"{n=} needs {p} slices of at most {max_slice} scores, which"
        f" does not fit the {num_subcores} subcores of a SparseCore"
    )

  if b <= 0:
    raise ValueError(f"{b=} must be positive")
  max_p = min(num_subcores, cores_per_chip // b) if b < cores_per_chip else 1
  while p * 2 <= max_p and num_subcores % (p * 2) == 0:
    next_np = n // (p * 2)
    if next_np >= k and next_np >= LANES and (n % (p * 2)) == 0:
      p *= 2
    else:
      break
  return p


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "write_empty_rows",
        "scheduling_group_id",
        "stage2_scheduling_group_id",
        "return_scores",
        "ordered",
        "shape",
    ),
)
def sparsecore_topk(
    scores: jax.Array,  # f32[b, n] or i32[b, n] of f32 bits
    k: int,
    row_lengths: jax.Array | None = None,  # i32[b], defaults to n
    *,
    write_empty_rows: bool = True,
    scheduling_group_id: int | None = None,
    stage2_scheduling_group_id: int | None = None,
    return_scores: bool = False,
    ordered: bool = False,
    shape: tuple[int, int] | None = None,
) -> (
    jax.Array | tuple[jax.Array, jax.Array]
):  # i32[b, k] or (i32[b, k], i32[b, k])
  """Exact top-k indices per row, -1 suffix-padded.

  When ``p > 1`` (for small ``b`` or ``n > max_slice_words``), subcores on the
  same SparseCore cooperatively compute a global histogram in ``VMEM_SHARED`` to
  find the exact global threshold in a single stage without writing intermediate
  candidates back to HBM.

  ``scores`` may be f32 or i32 holding those f32 bits; the comparison is on
  raw bits either way.

  With ``ordered=True`` the indices of a row are ascending, a tie at the k-th
  score keeps the lowest columns, and -0.0 ties with +0.0 (and is returned as
  +0.0). Otherwise the order and the tie-breaking are unspecified.

  With ``shape=(b, n)``, ``scores`` may have any shape holding ``b * n``
  elements and is read as those rows in row-major order. ``n`` that is not a
  multiple of ``16 * p`` costs a padded copy of the scores.
  """
  del stage2_scheduling_group_id
  if scores.dtype not in (jnp.float32, jnp.int32):
    raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
  if shape is None:
    if scores.ndim != 2:
      raise ValueError(f"scores must be 2D, got {scores.shape}")
    b, n = scores.shape
  else:
    if (
        len(shape) != 2
        or shape[0] < 0
        or shape[1] < 0
        or scores.size != shape[0] * shape[1]
    ):
      raise ValueError(f"scores of shape {scores.shape} do not hold {shape=}")
    b, n = shape
  if k % LANES != 0 or not 0 < k <= 4096:
    raise ValueError(
        f"{k=} must be a positive multiple of {LANES}, at most 4096"
    )
  if n < k:
    raise ValueError(f"Number of scores per row ({n}) must be >= {k=}")
  if ordered and not write_empty_rows:
    raise ValueError("ordered=True requires write_empty_rows=True")

  if row_lengths is None:
    row_lengths = jnp.full((b,), n, jnp.int32)
  else:
    if row_lengths.shape != (b,):
      raise ValueError(
          f"row_lengths shape {row_lengths.shape} must match ({b},)"
      )
    row_lengths = row_lengths.astype(jnp.int32)
  if b == 0:
    empty = jnp.empty((0, k), jnp.int32)
    return (empty, empty) if return_scores else empty

  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore is not available")
  sp_p = _pick_singlepass_stream_p(
      b,
      n,
      k,
      ordered=ordered,
      return_scores=return_scores,
      write_empty_rows=write_empty_rows,
  )
  if sp_p is not None:
    return _sc_singlepass_stream_topk(
        scores,
        k,
        row_lengths,
        p=sp_p,
        scheduling_group_id=scheduling_group_id,
        shape=(b, n),
    )
  p = _pick_partition(b, n, k)
  return _sc_topk_direct(
      scores,
      k,
      row_lengths,
      p=p,
      write_empty=write_empty_rows,
      return_scores=return_scores,
      scheduling_group_id=scheduling_group_id,
      shape=(b, n),
      canonicalize_zero=ordered,
  )


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "scheduling_group_id"),
)
def sparsecore_topk_dcp_merge(
    scores: jax.Array,  # f32[b, dcp_size * k] or i32[b, dcp_size * k]
    local_idxs: jax.Array,  # i32[b, k]
    k: int,
    *,
    dcp_rank: jax.Array,  # i32[]
    dcp_size: int,
    scheduling_group_id: int | None = None,
) -> jax.Array:  # i32[b, k]
  """Fused global top-k threshold selection, owner filter, and prefix compact."""
  b, n = scores.shape
  if n != dcp_size * k or local_idxs.shape != (b, k):
    raise ValueError(
        f"Expected scores {(b, dcp_size * k)} and local_idxs {(b, k)}, got"
        f" {scores.shape} and {local_idxs.shape}"
    )
  ranks = jnp.full((b,), jnp.reshape(dcp_rank.astype(jnp.int32), ()), jnp.int32)
  out = _sc_topk_direct(
      scores,
      k,
      ranks,
      local_idxs=local_idxs,
      p=1,
      write_empty=True,
      return_scores=False,
      scheduling_group_id=scheduling_group_id,
  )
  assert isinstance(out, jax.Array)
  return out
