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
"""Top-level Batched RPA attention Pallas kernel orchestrator."""

from collections.abc import Callable, Sequence
import dataclasses
import typing

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import attention
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import memory_ref
from tokamax._src.ops.batched_rpa.kernel import paging
from tokamax._src.ops.batched_rpa.kernel import pipeline
from tokamax._src.ops.batched_rpa.kernel import schedule
from tokamax._src.ops.batched_rpa.kernel import vmem_ldst


@dataclasses.dataclass(frozen=True)
class _MaskParams:
  """Per-step QK mask inputs for boundary steps (omitted on interior steps)."""

  causal_offset: Sequence[jax.Array]
  k_min: Sequence[jax.Array] | None = None
  k_max: Sequence[jax.Array] | None = None
  q_idx_base: Sequence[jax.Array] | None = None
  page_bitmask_vref: jax.Ref | None = None


def _attend_subchunks(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    k_scale: jax.Array | float | None,
    v_scale: jax.Array | float | None,
    mask_params: _MaskParams | None = None,
    is_last_k: Sequence[jax.Array | bool],
    m_scratch_ref: jax.Ref,
    l_scratch_ref: jax.Ref,
    acc_scratch_ref: jax.Ref,
    attention_sink_ref: jax.Ref | None = None,
    cfgs: configs.RpaConfigs,
) -> tuple[jax.Array, jax.Array, jax.Array | None] | None:
  """Pipelines `QK[c]` with `PV[c - 1]` across `bq_c_sz` sub-chunks.

  When `mask_params` is `None` (interior step), skips QK masking and returns
  `None` because interior steps never commit O/LSE.
  """
  sink_val = None
  if attention_sink_ref is not None:
    sink_val = jnp.concat([attention_sink_ref[...]] * cfgs.bq_c_sz, axis=1)

  page_bitmask_kv_words = None
  if cfgs.serve.has_page_bitmask and mask_params is not None:
    assert mask_params.page_bitmask_vref is not None
    page_bitmask_kv_words = attention.expand_page_bitmask(
        mask_params.page_bitmask_vref, cfgs=cfgs
    )

  l_new_list = []
  m_new_list = []
  acc_new_list = []

  prev_p = prev_alpha_list = prev_q_slice = None
  for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
    bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
    q_start = bq_start * cfgs.aligned_num_q_heads_per_kv_head
    q_end = bq_end * cfgs.aligned_num_q_heads_per_kv_head
    q_slice = slice(q_start, q_end)

    if mask_params is None:
      custom_mask = None
    else:
      custom_mask = attention.build_qk_mask(
          shape=(
              cfgs.batch_size,
              cfgs.model.num_kv_heads,
              q_end - q_start,
              cfgs.bkv_sz,
          ),
          bq_start=bq_start,
          causal_offset=mask_params.causal_offset,
          k_min=mask_params.k_min,
          k_max=mask_params.k_max,
          q_idx_base=mask_params.q_idx_base,
          page_bitmask_kv_words=page_bitmask_kv_words,
          cfgs=cfgs,
      )

    p, alpha_list, m_next_chunk, l_next_chunk, m_carry, l_carry = (
        attention.qk_softmax_step(
            q[:, :, q_slice],
            k,
            m_scratch_ref[:, q_slice],
            l_scratch_ref[:, q_slice],
            is_last_k,
            custom_mask=custom_mask,
            cfgs=cfgs,
            k_scale=k_scale,
            attention_sink=sink_val,
        )
    )
    m_scratch_ref[:, q_slice] = m_carry
    l_scratch_ref[:, q_slice] = l_carry
    if mask_params is not None:
      if cfgs.serve.return_lse:
        m_new_list.append(m_next_chunk)
      l_new_list.append(l_next_chunk)

    if prev_p is not None:
      assert prev_alpha_list is not None and prev_q_slice is not None
      o_next_chunk, o_carry = attention.pv_step(
          prev_p,
          v,
          prev_alpha_list,
          acc_scratch_ref[:, prev_q_slice],
          is_last_k,
          cfgs=cfgs,
          v_scale=v_scale,
          attention_sink=sink_val,
      )
      acc_scratch_ref[:, prev_q_slice] = o_carry
      if mask_params is not None:
        acc_new_list.append(o_next_chunk)

    prev_p = p
    prev_alpha_list = alpha_list
    prev_q_slice = q_slice

  assert (
      prev_p is not None
      and prev_alpha_list is not None
      and prev_q_slice is not None
  )
  o_next_chunk, o_carry = attention.pv_step(
      prev_p,
      v,
      prev_alpha_list,
      acc_scratch_ref[:, prev_q_slice],
      is_last_k,
      cfgs=cfgs,
      v_scale=v_scale,
      attention_sink=sink_val,
  )
  acc_scratch_ref[:, prev_q_slice] = o_carry
  if mask_params is None:
    return None
  acc_new_list.append(o_next_chunk)

  m_next = (
      jnp.concatenate(m_new_list, axis=2) if cfgs.serve.return_lse else None
  )
  l_next = jnp.concatenate(l_new_list, axis=2)
  acc_next = jnp.concatenate(acc_new_list, axis=2)
  return acc_next, l_next, m_next


def _store_outputs(
    is_last_k_done: Sequence[jax.Array],
    acc_next: jax.Array,
    l_next: jax.Array,
    m_next: jax.Array | None,
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    *,
    cfgs: configs.RpaConfigs,
) -> None:
  """Normalizes and writes completed batch lanes to `o_vref` / `lse_o_vref`."""

  def _store_normalized_out(
      b_idx: int | jax.Array, batch_acc: jax.Array, batch_l: jax.Array
  ):
    out = attention.normalize_out(batch_acc, batch_l, cfgs=cfgs)
    vmem_ldst.store_out_lane(o_vref, b_idx, out, cfgs=cfgs)

  def _store_lse(
      b_idx: int | jax.Array, batch_m: jax.Array, batch_l: jax.Array
  ):
    assert lse_o_vref is not None
    lse_val = attention.compute_lse(batch_m, batch_l, cfgs=cfgs)
    vmem_ldst.store_lse_lane(lse_o_vref, b_idx, lse_val, cfgs=cfgs)

  if cfgs.fuse_accum:
    for b in range(cfgs.batch_size):
      _store_normalized_out(b, acc_next[b], l_next[b])
  else:
    for b in range(cfgs.batch_size):
      accum_named_call = jax.named_call(
          _store_normalized_out, name=f"accum_{b}"
      )
      jax.lax.cond(
          is_last_k_done[b],
          accum_named_call,
          lambda *_: None,
          b,
          acc_next[b],
          l_next[b],
      )

  if cfgs.serve.return_lse:
    assert m_next is not None
    for b in range(cfgs.batch_size):
      jax.lax.cond(
          is_last_k_done[b],
          _store_lse,
          lambda *_: None,
          b,
          m_next[b],
          l_next[b],
      )


def rpa_body(
    step: int | jax.Array,
    slot: int | jax.Array,
    q_vref: jax.Ref,
    kv_in_vref: typing.Any,
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    schedule_ref: schedule.RpaSchedule,
    m_scratch_ref: jax.Ref,
    l_scratch_ref: jax.Ref,
    acc_scratch_ref: jax.Ref,
    *,
    page_bitmask_vref: jax.Ref | None = None,
    attention_sink_ref: jax.Ref | None,
    cfgs: configs.RpaConfigs,
    start_next_fetch: Callable[[], None],
    start_kv_writeback: Callable[[], None],
    is_interior: bool = False,
) -> None:
  """Executes one step of the Batched RPA attention pipeline."""
  del slot
  kv_in_vref = pltpu.annotate(kv_in_vref, no_hazard_no_deps=True)
  if is_interior:
    start_next_fetch()
    q = vmem_ldst.load_q_tile(q_vref, cfgs=cfgs)
    k, v, k_scale, v_scale = vmem_ldst.load_kv_tile(kv_in_vref, cfgs=cfgs)
    _attend_subchunks(
        q,
        k,
        v,
        k_scale=k_scale,
        v_scale=v_scale,
        is_last_k=(False,) * cfgs.batch_size,
        m_scratch_ref=m_scratch_ref,
        l_scratch_ref=l_scratch_ref,
        acc_scratch_ref=acc_scratch_ref,
        cfgs=cfgs,
    )
    return

  metas = [schedule_ref.tile_meta[step, b] for b in range(cfgs.batch_size)]

  # 1. Stitch staged new KV into cache prefix (SEQ_ALONG_LANE) and write back.
  if cfgs.is_seq_along_lane:
    seq_metas = [typing.cast(schedule.SeqAlongLaneTileMeta, m) for m in metas]
    stitch_dst = [m.stitch_dst for m in seq_metas]
    stitch_src = [m.stitch_src for m in seq_metas]
    stitch_len = [m.stitch_len for m in seq_metas]
  else:
    stitch_dst = stitch_src = stitch_len = ()

  always_true = schedule_ref.actual_steps[0] >= 0

  @pl.when(always_true)
  @jax.named_scope("stitch_and_issue_writeback")
  def _kv_store_fence():
    if cfgs.is_seq_along_lane:
      vmem_ldst.stitch_kv_along_lane(
          kv_in_vref, stitch_dst, stitch_src, stitch_len, cfgs=cfgs
      )
    start_kv_writeback()

  # 2. Prefetch Q/KV for step + 2 and load current Q/KV from VMEM into VREGs.
  start_next_fetch()
  causal_offset = [m.causal_offset for m in metas]
  scope = cfgs.serve.attention_scope
  k_min = (
      [m.k_min for m in metas]
      if scope == configs.AttentionScope.NEW_TOKENS_ONLY
      else None
  )
  # Non-causal attention bounds every query by `k_max`, the sequence's KV
  # length minus the tile start, in place of the causal mask.
  k_max = (
      [m.k_max for m in metas]
      if scope == configs.AttentionScope.CACHE_ONLY or not cfgs.model.causal
      else None
  )
  # Page bit `t` belongs to query `t` of its sequence. The scheduler stores
  # `causal_offset = k_pos - q_pos` and `k_min = q_offset - k_pos`, so
  # `-(causal_offset + k_min)` is the index of this Q block's first query.
  q_idx_base = (
      [-(m.causal_offset + m.k_min) for m in metas]
      if cfgs.serve.has_page_bitmask
      else None
  )
  is_last_k_any = [m.is_last_k != 0 for m in metas]
  is_last_k_done = [m.is_final_k for m in metas]

  q = vmem_ldst.load_q_tile(q_vref, cfgs=cfgs)
  k, v, k_scale, v_scale = vmem_ldst.load_kv_tile(kv_in_vref, cfgs=cfgs)

  # 3. Run FlashAttention over the loaded Q/KV tile.
  mask_params = _MaskParams(
      causal_offset=causal_offset,
      k_min=k_min,
      k_max=k_max,
      q_idx_base=q_idx_base,
      page_bitmask_vref=page_bitmask_vref,
  )
  res = _attend_subchunks(
      q,
      k,
      v,
      k_scale=k_scale,
      v_scale=v_scale,
      mask_params=mask_params,
      is_last_k=is_last_k_any,
      m_scratch_ref=m_scratch_ref,
      l_scratch_ref=l_scratch_ref,
      acc_scratch_ref=acc_scratch_ref,
      attention_sink_ref=attention_sink_ref,
      cfgs=cfgs,
  )
  assert res is not None
  acc_next, l_next, m_next = res

  # 4. Normalize and store completed lanes into output VMEM slots.
  _store_outputs(
      is_last_k_done,
      acc_next,
      l_next,
      m_next,
      o_vref,
      lse_o_vref,
      cfgs=cfgs,
  )


def get_kernel_name(cfgs: configs.RpaConfigs) -> str:
  """Returns the XProf/Percale kernel name for `cfgs`."""
  serve = cfgs.serve
  name = f"RPA{cfgs.mode.symbol}-{serve.kv_layout.symbol}-p{serve.page_size}"
  name += f"-b{cfgs.batch_size}-q{cfgs.bq_sz}-k{cfgs.bkv_sz}"
  if cfgs.model.sliding_window:
    name += f"-sw{cfgs.model.sliding_window}"
  if serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
    name += "-new_only"
  elif serve.attention_scope == configs.AttentionScope.CACHE_ONLY:
    name += "-cache_only"
  elif serve.attention_scope == configs.AttentionScope.FULL:
    name += "-full"
  if not cfgs.model.causal:
    name += "-nc"
  if cfgs.serve.has_page_bitmask:
    name += "-pbm"
  return name


def get_kernel_metadata(
    cfgs: configs.RpaConfigs,
) -> dict[str, str | int | float]:
  """Serializes `cfgs` into flat Pallas compiler metadata."""
  cfgs_dict = dataclasses.asdict(cfgs)
  ret = {}
  for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
    key = jax.tree_util.keystr(path, simple=True, separator=".")
    if not isinstance(val, str | int | float):
      val = str(val)
    ret[key] = val
  return ret


def rpa_kernel(
    schedule_hbm: schedule.RpaSchedule,
    q_hbm: jax.Array,
    new_kv_hbm: jax.Array,
    kv_cache_hbm: jax.Array,
    page_indices_hbm: jax.Array,
    lse_hbm: jax.Array | None,
    attention_sink_hbm: jax.Array | None,
    *,
    cfgs: configs.RpaConfigs,
    smem_prefetch: schedule.SmemPrefetch,
    page_bitmask_hbm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Launches the Batched RPA attention Pallas kernel over `schedule_hbm`.

  Args:
    schedule_hbm: Output of `scheduler.generate_rpa_metadata`.
    q_hbm: Packed queries, aliased to the output.
    new_kv_hbm: Packed new KV tokens.
    kv_cache_hbm: Paged KV cache, aliased to the output unless
      `cfgs.serve.skip_kv_update`.
    page_indices_hbm: Page table of `kv_cache`, padded to
      `padded_num_page_indices`. It stays in HBM: each step streams only the
      entries its KV tiles address into SMEM.
    lse_hbm: Log-sum-exp buffer aliased to the output, or `None`.
    attention_sink_hbm: Per q head sink logits, or `None`.
    cfgs: Configuration of the kernel.
    smem_prefetch: Outputs of `schedule.smem_prefetch_start`. Its
      DMAs are started before this kernel and waited on inside it. The schedule
      chunk buffers hold the first schedule chunk on entry and are the kernel's
      only SMEM schedule buffers: later chunks are DMA'd into them in place.
    page_bitmask_hbm: `int32[max_num_seqs, max_k_tiles, num_lanes]` page
      bitmask rows when `cfgs.serve.has_page_bitmask`, else `None`.

  Returns:
    `(o_hbm, kv_cache_hbm, lse_hbm)`; `lse_hbm` is `None` unless
    `cfgs.serve.return_lse`.
  """
  return_lse = cfgs.serve.return_lse
  update_kv = not cfgs.serve.skip_kv_update
  if cfgs.serve.skip_kv_update:
    assert cfgs.bkv_p_new == 0
  has_page_bitmask = cfgs.serve.has_page_bitmask
  if has_page_bitmask:
    assert page_bitmask_hbm is not None

  def ragged_paged_attention_pipeline(
      # Scalar prefetch.
      schedule_smem_ref: schedule.RpaSchedule,
      page_smem_ref: jax.Ref,
      # Inputs.
      schedule_hbm_ref: schedule.RpaSchedule,
      q_hbm_ref: jax.Ref,
      new_kv_hbm_ref: jax.Ref,
      kv_cache_hbm_ref: jax.Ref,
      lse_hbm_ref: jax.Ref | None,
      attention_sink_ref: jax.Ref | None,
      prefetch_sem: jax.Ref,
      page_bitmask_hbm_ref: jax.Ref | None,
      page_indices_hbm_ref: jax.Ref,
      page_prefetch_sem: jax.Ref,
      # Outputs.
      o_hbm_ref: jax.Ref,
      o_kv_cache_hbm_ref: jax.Ref | None,
      o_lse_hbm_ref: jax.Ref | None,
      o_schedule_smem_ref: schedule.RpaSchedule,
      o_page_smem_ref: jax.Ref,
  ):
    # The aliased outputs are the same buffers as their inputs.
    del o_kv_cache_hbm_ref, o_lse_hbm_ref, o_schedule_smem_ref, o_page_smem_ref

    q_alloc, kv_cache_alloc, o_alloc, lse_alloc = memory_ref.create_allocs(
        kv_cache_hbm_ref, q_hbm_ref, lse_hbm_ref, cfgs
    )
    page_bitmask_alloc = (
        memory_ref.create_page_bitmask_alloc(cfgs)
        if has_page_bitmask
        else None
    )

    max_steps_ub = schedule.RpaSchedule.max_steps_ub(cfgs)
    assert max_steps_ub % schedule.RpaSchedule.DMA_STEP_ALIGN == 0
    # Set by `smem_prefetch_start` with a scalar store, so it is valid before
    # the prefetch DMAs are waited on.
    actual_steps = schedule_smem_ref.actual_steps[0]

    @pl.with_scoped(
        final_allocs=(
            q_alloc,
            kv_cache_alloc,
            o_alloc,
            lse_alloc,
            page_bitmask_alloc,
        ),
        dma_sem=pltpu.SemaphoreType.DMA((1,)),
        scratches=vmem_ldst.SoftmaxScratch.scratch_shapes(cfgs),
        page_sem_ref=pltpu.SemaphoreType.DMA((cfgs.page_buffer_slots,)),
    )
    def _run(final_allocs, dma_sem, scratches, page_sem_ref):
      (
          q_alloc,
          kv_cache_alloc,
          o_alloc,
          lse_alloc,
          page_bitmask_alloc,
      ) = final_allocs

      def zero_input_slot(slot: int, is_first):
        @pl.when(is_first)
        def _():
          memory_ref.zero_initialize_slot(
              q_alloc, kv_cache_alloc, slot, num_lanes=cfgs.layout.num_lanes
          )

      def post_init(is_first):
        for slot in range(2, cfgs.num_input_slots):
          zero_input_slot(slot, is_first)

        @pl.when(is_first)
        def _():
          vmem_ldst.SoftmaxScratch.init(
              scratches[0],
              scratches[1],
              scratches[2],
              attention_sink_ref,
              cfgs=cfgs,
          )

      def run_schedule_pipeline(schedule_ref, total_steps, *, is_first):
        page_buf = paging.PageIndexBuffer(
            hbm_ref=page_indices_hbm_ref,
            smem_ref=page_smem_ref,
            sem_ref=page_sem_ref,
            schedule_ref=schedule_ref,
            cfgs=cfgs,
            prefetch_sem_ref=page_prefetch_sem,
            prefetched=is_first,
        )
        kv_refs = (kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref, page_buf)
        kv_bound = kv_cache_alloc.bind(
            src_ref=kv_refs,
            dst_ref=kv_refs if update_kv else None,
        )
        q_bound = q_alloc.bind(src_ref=(q_hbm_ref, schedule_ref))
        o_bound = o_alloc.bind(dst_ref=(o_hbm_ref, schedule_ref))
        lse_bound = (
            lse_alloc.bind(dst_ref=(lse_hbm_ref, schedule_ref))
            if return_lse
            else None
        )
        if page_bitmask_alloc is not None:
          page_bitmask_bound = page_bitmask_alloc.bind(
              src_ref=(page_bitmask_hbm_ref, schedule_ref)
          )
        else:
          page_bitmask_bound = None

        def compute_fn(
            step,
            slot,
            total_steps,
            out_slot,
            start_next_fetch,
            start_kv_writeback,
            *,
            is_interior=False,
        ):
          del total_steps
          rpa_body(
              step,
              slot,
              q_alloc.window_ref.at[slot],
              kv_cache_alloc.window_ref.at[slot],
              o_alloc.window_ref.at[out_slot],
              lse_alloc.window_ref.at[out_slot] if return_lse else None,
              schedule_ref,
              scratches[0],
              scratches[1],
              scratches[2],
              page_bitmask_vref=(
                  page_bitmask_alloc.window_ref.at[slot]
                  if page_bitmask_alloc is not None
                  else None
              ),
              attention_sink_ref=attention_sink_ref,
              cfgs=cfgs,
              start_next_fetch=start_next_fetch,
              start_kv_writeback=start_kv_writeback,
              is_interior=is_interior,
          )

        pipeline.run_manual_triple_buffer(
            total_steps,
            compute_fn,
            q_bound,
            o_bound,
            kv_bound,
            lse_bref=lse_bound,
            page_bitmask_bref=page_bitmask_bound,
            page_buf=page_buf,
            is_interior_step=schedule_ref.step_is_interior,
            init_slot_fn=lambda slot: zero_input_slot(slot, is_first),
            post_init_fn=lambda: post_init(is_first),
        )

      # Wait for the DMAs issued by `smem_prefetch_start` before this kernel
      # started, so by now they should have landed.
      @pl.when(actual_steps > 0)
      def _():
        for copy in schedule.smem_prefetch_copies(
            schedule_hbm_ref,
            schedule_smem_ref,
            prefetch_sem,
            actual_steps=actual_steps,
        ):
          copy.wait()

      @pl.loop(0, pl.cdiv(actual_steps, max_steps_ub))
      def _(chunk_idx):
        start = chunk_idx * max_steps_ub
        size = jnp.minimum(max_steps_ub, actual_steps - start)

        # Chunk 0 was prefetched into `schedule_smem_ref` by
        # `smem_prefetch_start`; later chunks are DMA'd into it in place.
        @pl.when(chunk_idx > 0)
        def _():
          schedule_smem_ref.read_chunk_from_hbm(
              schedule_hbm_ref, start, size, dma_sem
          )

        run_schedule_pipeline(schedule_smem_ref, size, is_first=chunk_idx == 0)

    _run()

  # The SMEM schedule filled by `smem_prefetch_start` is a scalar prefetch
  # operand, used in place with no copy at kernel entry. It is aliased
  # input -> output because the kernel DMAs later schedule chunks into it.
  schedule_smem = smem_prefetch.schedule
  schedule_smem_out_shape = schedule.RpaSchedule.create_shape_dtype(
      cfgs
  ).scratch_shapes()
  page_smem_out_shape = pltpu.SMEM((cfgs.page_buffer_size,), jnp.int32)
  out_shape = [
      q_hbm,
      kv_cache_hbm if update_kv else None,
      lse_hbm if return_lse else None,
      schedule_smem_out_shape,
      page_smem_out_shape,
  ]

  schedule_leaves = len(jax.tree_util.tree_leaves(schedule_hbm))
  schedule_smem_leaves = len(jax.tree_util.tree_leaves(schedule_smem))
  assert schedule_smem_leaves == schedule_leaves
  # Flat input order: SMEM schedule, SMEM page buffer, HBM schedule, q, new_kv,
  # kv_cache, lse.
  q_idx = schedule_smem_leaves + 1 + schedule_leaves
  input_output_aliases = {q_idx: 0}
  next_out_idx = 1
  if update_kv:
    input_output_aliases[q_idx + 2] = next_out_idx
    next_out_idx += 1
  if return_lse:
    input_output_aliases[q_idx + 3] = next_out_idx
    next_out_idx += 1
  # The SMEM schedule and page buffer outputs follow the HBM outputs.
  for j in range(schedule_smem_leaves + 1):
    input_output_aliases[j] = next_out_idx + j

  assert page_indices_hbm.shape[0] == cfgs.padded_num_page_indices

  o_out, kv_out, lse_out, _, _ = pl.pallas_call(
      ragged_paged_attention_pipeline,
      out_shape=out_shape,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[
              # `actual_steps` is read from the SMEM schedule instead, so keep
              # it in HBM to avoid an SMEM copy at kernel entry.
              dataclasses.replace(
                  schedule_hbm.in_specs(),
                  actual_steps=pl.BlockSpec(memory_space=pltpu.HBM),
              ),
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM) if return_lse else None,
              pl.BlockSpec(memory_space=pltpu.VMEM)
              if attention_sink_hbm is not None
              else None,
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),  # prefetch_sem
              pl.BlockSpec(memory_space=pltpu.HBM)
              if has_page_bitmask
              else None,
              pl.BlockSpec(memory_space=pltpu.HBM),  # page_indices
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),  # page_prefetch_sem
          ],
          out_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM) if update_kv else None,
              pl.BlockSpec(memory_space=pltpu.HBM) if return_lse else None,
              jax.tree.map(
                  lambda _: pl.BlockSpec(memory_space=pltpu.SMEM),
                  schedule_smem_out_shape,
              ),
              pl.BlockSpec(memory_space=pltpu.SMEM),  # page buffer
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=cfgs.vmem_limit_bytes,
          disable_bounds_checks=True,
          flags={
              "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
          },
      ),
      input_output_aliases=input_output_aliases,
      name=get_kernel_name(cfgs),
      metadata=typing.cast(typing.Any, get_kernel_metadata(cfgs)),
  )(
      schedule_smem,
      smem_prefetch.page_smem,
      schedule_hbm,
      q_hbm,
      new_kv_hbm,
      kv_cache_hbm,
      lse_hbm if return_lse else None,
      None
      if attention_sink_hbm is None
      else attention_sink_hbm.astype(cfgs.layout.softmax_acc_dtype),
      smem_prefetch.sem,
      page_bitmask_hbm if has_page_bitmask else None,
      page_indices_hbm,
      smem_prefetch.page_sem,
  )
  return o_out, kv_out if update_kv else kv_cache_hbm, lse_out
