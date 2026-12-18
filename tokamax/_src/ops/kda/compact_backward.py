# Copyright 2026 Ant Group. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Ported from primatrix/pallas-kernel dca6a09feec2659f2777a6db02f2ee55560f991e.

import functools
import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array, Float, Int

from tokamax._src.ops.kda.compact_hardware import get_tpu_config
from tokamax._src.ops.kda.compact_cost import (
  kda_bwd_mega_cost,
  resolve_cost_estimate,
)
from tokamax._src.ops.kda.compact_backward_math import (
  _chunk_window_has_valid,
  compute_intra_backward_sequential_to_chunk_refs,
  compute_m1_recompute,
  compute_reverse_cumsum_dg_scan,
  compute_wy_backward,
)
from tokamax._src.ops.kda.compact_segments import (
  same_segment_causal_mask,
  segmented_reverse_sum,
  segmented_suffix_last,
)
from tokamax._src.ops.kda.utils import get_interpret
from tokamax._src.ops.kda.compact_utils import align_up

# Independent input and output ping-pong buffers must not alias live DMA.
KDA_DMA_CHUNK_BATCH = 6
KDA_DMA_INPUT_BUFFER_COUNT = 2
KDA_DMA_OUTPUT_BUFFER_COUNT = 2

# Keep the backward mega-kernel within a portable 64 MiB ceiling.  The
# hardware-specific compiler budget may be smaller (TPU v7 reserves 64 KiB),
# so every Pallas call below must also intersect this ceiling with the detected
# compiler limit.
KDA_BWD_SCOPED_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


@partial(jax.jit, static_argnames=["scale"])
def compute_dav(bdo, bvn, bAqk, scale, segment_ids=None):
  """Compute dAqk/dV, optionally masking a compact segmented chunk."""
  # Forward stores Aqk with its strict upper triangle zeroed, so masking it
  # again before the dV contraction only adds a full-tile VPU select.
  BT = bdo.shape[1]
  m_causal = (
    jnp.arange(BT)[:, None] >= jnp.arange(BT)[None, :]
    if segment_ids is None
    else same_segment_causal_mask(segment_ids)
  )
  bdAqk = jnp.matmul(
    bdo.astype(jnp.float32),
    bvn.transpose(0, 2, 1),
    preferred_element_type=jnp.float32,
  )
  bdAqk = jnp.where(m_causal[None, :, :], bdAqk * scale, 0.0)
  bAqk = jnp.where(m_causal[None], bAqk, 0)
  bdv0 = jnp.matmul(
    bAqk.transpose(0, 2, 1),
    bdo.astype(jnp.float32),
    preferred_element_type=jnp.float32,
  )
  return bdAqk, bdv0


def _bwd_mega_scratch_shapes(
  *,
  MB,
  K,
  V,
  BT,
  BT_PAD,
  CHUNK_BATCH,
  FUSE_GATE_BWD=False,
  dtypes,
):
  """Shared head-group/backward allocations for tracing and tile selection."""
  MB_PAD = align_up(MB, 16)
  DMA_INPUT_BUFFER_COUNT = KDA_DMA_INPUT_BUFFER_COUNT
  DMA_OUTPUT_BUFFER_COUNT = KDA_DMA_OUTPUT_BUFFER_COUNT
  state = {"dh_tmp_ref": pltpu.VMEM((MB, K, V), jnp.float32)}
  backward = {
    "packed_q_buf": pltpu.VMEM(
      (2, 1, BT, MB, K),
      dtypes["q"],
    ),
    "packed_k_buf": pltpu.VMEM(
      (2, 1, BT, MB, K),
      dtypes["k"],
    ),
    "packed_v_buf": pltpu.VMEM(
      (2, 1, BT, MB, V),
      dtypes["v"],
    ),
    "packed_do_buf": pltpu.VMEM(
      (2, 1, BT, MB, V),
      dtypes["do"],
    ),
    "packed_beta_buf": pltpu.VMEM(
      (2, MB, 1, 16, 128),
      dtypes["beta"],
    ),
    "Aqk_buf": pltpu.VMEM(
      (DMA_INPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, BT_PAD),
      dtypes["Aqk"],
    ),
    "Akk_buf": pltpu.VMEM(
      (DMA_INPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, BT_PAD),
      dtypes["Akk"],
    ),
    "g_buf": pltpu.VMEM(
      (DMA_INPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, K), dtypes["g"]
    ),
    "raw_gate_buf": pltpu.VMEM(
      (DMA_INPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, K)
      if FUSE_GATE_BWD
      else (1, 1, 1, 1, 1, 1),
      dtypes.get("raw_gate", dtypes["g"]),
    ),
    "h_buf": pltpu.VMEM(
      (DMA_INPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, K, V), dtypes["h"]
    ),
    # Independent output ping-pong must not alias an in-flight input DMA tile.
    "dq_buf": pltpu.VMEM(
      (DMA_OUTPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, K), dtypes["dq"]
    ),
    "dk_buf": pltpu.VMEM(
      (DMA_OUTPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, K), dtypes["dk"]
    ),
    "dv_buf": pltpu.VMEM(
      (DMA_OUTPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, V), dtypes["dv"]
    ),
    "db_buf": pltpu.VMEM(
      (DMA_OUTPUT_BUFFER_COUNT, CHUNK_BATCH * MB_PAD, 128), dtypes["db"]
    ),
    "dg_buf": pltpu.VMEM(
      (DMA_OUTPUT_BUFFER_COUNT, MB, 1, CHUNK_BATCH, BT, K), dtypes["dg"]
    ),
    "gate_dA_acc": pltpu.VMEM(
      (MB, 128) if FUSE_GATE_BWD else (1, 1), jnp.float32
    ),
    "gate_dbias_acc": pltpu.VMEM(
      (MB, K) if FUSE_GATE_BWD else (1, 1), jnp.float32
    ),
    "gate_A_buf": pltpu.VMEM((MB, K) if FUSE_GATE_BWD else (1, 1), jnp.float32),
    "gate_bias_buf": pltpu.VMEM(
      (MB, K) if FUSE_GATE_BWD else (1, 1), jnp.float32
    ),
  }
  return state, backward


def _bwd_mega_vmem_bytes(state, backward) -> int:
  """Conservative tiled scratch bytes, excluding compiler temporaries.

  Include both the live recurrent carry and the backward DMA buffers.
  """

  def size(spec):
    itemsize = jnp.dtype(spec.dtype).itemsize
    # Include physical padding even for dummy refs and small packed head
    # groups. Narrow elements may pack two rows into one 32-bit sublane.
    rows = align_up(spec.shape[-2], 8 * max(1, 4 // itemsize))
    cols = align_up(spec.shape[-1], 128)
    return math.prod(spec.shape[:-2]) * rows * cols * itemsize

  return sum(size(spec) for spec in (*state.values(), *backward.values()))


def _select_bwd_mega_tiling(
  *,
  B,
  H,
  K,
  V,
  NT,
  BT,
  dtypes,
  chunk_batch,
  mini_batch,
  vmem_limit_bytes,
  fuse_gate_bwd=False,
) -> tuple[int, int]:
  """Choose legal DMA windows/head groups within the scoped VMEM budget.

  chunk_batch is an upper bound. An explicit mini_batch is exact and must fit.
  Automatic head groups shrink when local state, dimensions or dtypes demand it.
  """
  assert NT > 0, f"NT must be positive, got {NT}"
  assert chunk_batch > 0, f"chunk_batch must be positive, got {chunk_batch}"
  assert H > 0, f"H must be positive, got {H}"
  max_mb = 16
  if mini_batch is not None:
    assert mini_batch > 0, f"mini_batch must be positive, got {mini_batch}"
    assert H % mini_batch == 0, (
      f"H={H} must be divisible by mini_batch={mini_batch}"
    )
    assert mini_batch == H or mini_batch % 8 == 0, (
      "packed batch-first DMA requires mini_batch == H or mini_batch % 8 == 0"
    )
    head_groups = (mini_batch,)
  else:
    head_groups = range(min(H, max_mb), 0, -1)

  budget = min(vmem_limit_bytes, KDA_BWD_SCOPED_VMEM_LIMIT_BYTES)
  # Scratch refs are only a lower bound on the compiled live set. Reserve
  # 12.5% for layout conversions, FP32 intermediates and compiler spill slots.
  # The int32 [B, NT, BT] ID tile is live alongside the scoped scratch.
  ids_bytes = B * align_up(NT, 8) * align_up(BT, 128) * jnp.dtype(jnp.int32).itemsize
  scratch_budget = budget * 7 // 8 - ids_bytes
  for MB in head_groups:
    if H % MB or (MB != H and MB % 8):
      continue
    cb_limit = min(chunk_batch, NT)
    for CB in range(cb_limit, 0, -1):
      # Every DMA window must contain a whole number of chunks.
      if NT % CB:
        continue
      state, backward = _bwd_mega_scratch_shapes(
        MB=MB,
        K=K,
        V=V,
        BT=BT,
        BT_PAD=align_up(BT, 128),
        CHUNK_BATCH=CB,
        FUSE_GATE_BWD=fuse_gate_bwd,
        dtypes=dtypes,
      )
      if _bwd_mega_vmem_bytes(state, backward) <= scratch_budget:
        return MB, CB
  raise AssertionError(
    "KDA backward cannot fit its VMEM scratch budget "
    f"({scratch_budget} bytes plus compiler headroom within {budget} bytes): "
    f"H={H}, K={K}, V={V}, "
    f"mini_batch={mini_batch}, chunk_batch={chunk_batch}. "
    "Unset mini_batch to allow automatic head "
    "group sizing, or reduce the local state dimensions."
  )


def _bwd_mega_kernel(
  chunk_seg_ids_ref,
  chunk_metadata_ref,
  original_segment_ids_ref,
  q_ref,
  k_ref,
  v_ref,
  beta_ref,
  Aqk_ref,
  Akk_ref,
  g_ref,
  h_ref,
  do_ref,
  raw_gate_ref,
  gate_A_log_ref,
  gate_dt_bias_ref,
  dq_ref,
  dk_ref,
  dv_ref,
  db_ref,
  dg_ref,
  gate_dA_ref,
  gate_dbias_ref,
  *,
  H,
  B,
  BT,
  BT_PAD,
  K,
  V,
  NT,
  SCALE,
  MB,
  MB_PAD,
  CHUNK_BATCH,
  DMA_INPUT_BUFFER_COUNT,
  DMA_OUTPUT_BUFFER_COUNT,
  FUSE_GATE_BWD,
):
  """Single-program M5 kernel with manual HBM<->VMEM DMA.

  Cross-phase state is allocated inside each batch/head-group iteration with
  pl.run_scoped. The enclosing pallas_call has no externally declared
  temporary VMEM.
  """
  compute_dtype = q_ref.dtype
  precision = (
    None if compute_dtype == jnp.bfloat16 else jax.lax.Precision.HIGHEST
  )
  state_scratch, backward_scratch = _bwd_mega_scratch_shapes(
    MB=MB,
    K=K,
    V=V,
    BT=BT,
    BT_PAD=BT_PAD,
    CHUNK_BATCH=CHUNK_BATCH,
    FUSE_GATE_BWD=FUSE_GATE_BWD,
    dtypes={
      name: ref.dtype
      for name, ref in (
        ("q", q_ref),
        ("k", k_ref),
        ("v", v_ref),
        ("do", do_ref),
        ("beta", beta_ref),
        ("Aqk", Aqk_ref),
        ("Akk", Akk_ref),
        ("g", g_ref),
        ("raw_gate", raw_gate_ref),
        ("h", h_ref),
        ("dq", dq_ref),
        ("dk", dk_ref),
        ("dv", dv_ref),
        ("db", db_ref),
        ("dg", dg_ref),
      )
    },
  )

  @jax.jit
  def _dma_copy(src, dst, sem):
    cp = pltpu.make_async_copy(src, dst, sem)
    cp.start()
    cp.wait()

  def _packed_token_dma_descs(
    buf,
    mb_offset,
    batch,
    chunk,
    q_buf,
    k_buf,
    v_buf,
    do_buf,
    beta_buf,
    sems,
  ):
    # Original-token chunks are always full physical BT-row windows.
    source_start = pl.multiple_of(chunk * BT, 8)
    beta_source_start = pl.multiple_of(chunk - jnp.mod(chunk, 8), 8)
    # Batch-first HBM tiles are 8-head tiled. MB is an 8-aligned packed-path
    # specialization, but the dynamic group index needs an explicit Mosaic
    # alignment annotation before it can be used as a DMA slice offset.
    head_start = pl.multiple_of(mb_offset * MB, 8)

    def _token_desc(src_ref, dst_ref, sem):
      src = src_ref.at[
        pl.ds(batch, 1),
        pl.ds(source_start, BT),
        pl.ds(head_start, MB),
        pl.ds(None),
      ]
      dst = dst_ref.at[buf]
      return pltpu.make_async_copy(
        src,
        dst,
        sem,
      )

    return (
      _token_desc(q_ref, q_buf, sems.at[0, buf]),
      _token_desc(k_ref, k_buf, sems.at[1, buf]),
      _token_desc(v_ref, v_buf, sems.at[2, buf]),
      _token_desc(do_ref, do_buf, sems.at[3, buf]),
      pltpu.make_async_copy(
        beta_ref.at[
          pl.ds(head_start, MB),
          pl.ds(batch, 1),
          pl.ds(beta_source_start, 16),
          pl.ds(None),
        ],
        beta_buf.at[buf],
        sems.at[4, buf],
      ),
    )

  def main_loop_body(
    batch_idx,
    mb_offset,
    dh_tmp_ref,
  ):
    @functools.partial(
      pl.run_scoped,
      **backward_scratch,
      in_sems_bwd=pltpu.SemaphoreType.DMA((5, DMA_INPUT_BUFFER_COUNT)),
      packed_in_sems_bwd=pltpu.SemaphoreType.DMA((5, 2)),
      out_sems_bwd=pltpu.SemaphoreType.DMA((5, DMA_OUTPUT_BUFFER_COUNT)),
      state_sems_bwd=pltpu.SemaphoreType.DMA((2,)),
    )
    def _backward_scoped(
      packed_q_buf,
      packed_k_buf,
      packed_v_buf,
      packed_do_buf,
      packed_beta_buf,
      Aqk_buf,
      Akk_buf,
      g_buf,
      raw_gate_buf,
      h_buf,
      dq_buf,
      dk_buf,
      dv_buf,
      db_buf,
      dg_buf,
      gate_dA_acc,
      gate_dbias_acc,
      gate_A_buf,
      gate_bias_buf,
      in_sems_bwd,
      packed_in_sems_bwd,
      out_sems_bwd,
      state_sems_bwd,
    ):
      gate_dA_acc[:] = jnp.zeros_like(gate_dA_acc[:])
      gate_dbias_acc[:] = jnp.zeros_like(gate_dbias_acc[:])
      if FUSE_GATE_BWD:
        head_start = pl.multiple_of(mb_offset * MB, 8)
        _dma_copy(
          gate_A_log_ref.at[pl.ds(head_start, MB), pl.ds(None)],
          gate_A_buf,
          state_sems_bwd.at[0],
        )
        _dma_copy(
          gate_dt_bias_ref.at[pl.ds(head_start, MB), pl.ds(None)],
          gate_bias_buf,
          state_sems_bwd.at[1],
        )
      # Every positive CHUNK_BATCH uses the contiguous-window path, including CB1.
      # Slots are consumed in reverse order so the cross-chunk dh recurrence
      # remains sequential.

      def start_dmas(descs):
        for desc in descs:
          desc.start()

      def wait_dmas(descs):
        for desc in descs:
          desc.wait()

      def write_gate_parameter_grads():
        if FUSE_GATE_BWD:
          head_start = mb_offset * MB
          _dma_copy(
            gate_dA_acc,
            gate_dA_ref.at[batch_idx, pl.ds(head_start, MB), pl.ds(None)],
            state_sems_bwd.at[0],
          )
          _dma_copy(
            gate_dbias_acc,
            gate_dbias_ref.at[batch_idx, pl.ds(head_start, MB), pl.ds(None)],
            state_sems_bwd.at[1],
          )

      def dma_in_batch_desc(hbm_ref, vmem_ref, sem, buf, start_c):
        src = hbm_ref.at[
          (
            pl.ds(mb_offset * MB, MB),
            pl.ds(batch_idx, 1),
            pl.ds(start_c, CHUNK_BATCH),
            pl.ds(None),
            pl.ds(None),
          )
        ]
        return pltpu.make_async_copy(src, vmem_ref.at[buf], sem)

      def dma_out_batch_desc(vmem_ref, hbm_ref, sem, buf, start_c):
        dst = hbm_ref.at[
          (
            pl.ds(mb_offset * MB, MB),
            pl.ds(batch_idx, 1),
            pl.ds(start_c, CHUNK_BATCH),
            pl.ds(None),
            pl.ds(None),
          )
        ]
        return pltpu.make_async_copy(vmem_ref.at[buf], dst, sem)

      def dma_out_batch_db_desc(buf, start_c):
        db_offset = ((mb_offset * B + batch_idx) * NT + start_c) * MB_PAD
        packed_heads = CHUNK_BATCH * MB_PAD
        dst = db_ref.at[(pl.ds(db_offset, packed_heads), pl.ds(None))]
        return pltpu.make_async_copy(
          db_buf.at[buf], dst, out_sems_bwd.at[3, buf]
        )

      def input_batch_descs(buf, start_c):
        descs = [
          dma_in_batch_desc(
            Aqk_ref, Aqk_buf, in_sems_bwd.at[0, buf], buf, start_c
          ),
          dma_in_batch_desc(
            Akk_ref, Akk_buf, in_sems_bwd.at[1, buf], buf, start_c
          ),
          dma_in_batch_desc(g_ref, g_buf, in_sems_bwd.at[3, buf], buf, start_c),
          dma_in_batch_desc(
            raw_gate_ref, raw_gate_buf, in_sems_bwd.at[4, buf], buf, start_c
          )
          if FUSE_GATE_BWD
          else None,
          dma_in_batch_desc(
            h_ref,
            h_buf,
            in_sems_bwd.at[2, buf],
            buf,
            start_c,
          ),
        ]
        return [desc for desc in descs if desc is not None]

      def output_batch_descs(buf, start_c):
        return (
          dma_out_batch_desc(
            dq_buf, dq_ref, out_sems_bwd.at[0, buf], buf, start_c
          ),
          dma_out_batch_desc(
            dk_buf, dk_ref, out_sems_bwd.at[1, buf], buf, start_c
          ),
          dma_out_batch_desc(
            dv_buf, dv_ref, out_sems_bwd.at[2, buf], buf, start_c
          ),
          dma_out_batch_db_desc(buf, start_c),
          dma_out_batch_desc(
            dg_buf, dg_ref, out_sems_bwd.at[4, buf], buf, start_c
          ),
        )

      def token_descs(buf, chunk_id):
        return _packed_token_dma_descs(
          buf,
          mb_offset,
          batch_idx,
          chunk_id,
          packed_q_buf,
          packed_k_buf,
          packed_v_buf,
          packed_do_buf,
          packed_beta_buf,
          packed_in_sems_bwd,
        )

      def packed_chunk_operands(buf, chunk_id):
        def token_view(ref):
          return ref[buf, 0, :, :, :].transpose(1, 0, 2)

        # A beta DMA starts at a multiple of eight chunks. Each chunk
        # occupies one row padded to 128, so only the row index varies.
        beta = jax.lax.switch(
          jnp.mod(chunk_id, 8),
          tuple(lambda ref, i=i: ref[buf, :, 0, i, :BT] for i in range(8)),
          packed_beta_buf,
        )
        return (
          token_view(packed_q_buf),
          token_view(packed_k_buf),
          token_view(packed_v_buf),
          beta,
          token_view(packed_do_buf),
        )

      def compute_chunk(
        q_chunk_ref,
        k_chunk_ref,
        v_chunk_ref,
        beta_chunk_ref,
        Aqk_chunk_ref,
        Akk_chunk_ref,
        g_chunk_ref,
        raw_gate_chunk_ref,
        h_chunk_ref,
        do_chunk_ref,
        dq_chunk_ref,
        dk_chunk_ref,
        dv_chunk_ref,
        db_chunk_ref,
        dg_chunk_ref,
        chunk_id,
      ):
        is_valid = chunk_seg_ids_ref[batch_idx, chunk_id] != 0

        @pl.when(jnp.logical_not(is_valid))
        def _zero_invalid_slot():
          dq_chunk_ref[:] = jnp.zeros_like(dq_chunk_ref[:])
          dk_chunk_ref[:] = jnp.zeros_like(dk_chunk_ref[:])
          dv_chunk_ref[:] = jnp.zeros_like(dv_chunk_ref[:])
          db_chunk_ref[:] = jnp.zeros_like(db_chunk_ref[:])
          dg_chunk_ref[:] = jnp.zeros_like(dg_chunk_ref[:])

        compact_split = chunk_metadata_ref[batch_idx, 0, chunk_id]
        compact_valid_end = chunk_metadata_ref[batch_idx, 1, chunk_id]
        needs_segment_math = (compact_split < compact_valid_end) | (
          compact_valid_end < BT
        )

        def _compute_valid_chunk(segment_math, full_segment_metadata=False):
          with jax.named_scope("mega_compute_prepare"):
            bq = q_chunk_ref[:].astype(compute_dtype)
            bk = k_chunk_ref[:].astype(compute_dtype)
            bv = v_chunk_ref[:].astype(compute_dtype)
            bg = g_chunk_ref[:].astype(jnp.float32)
            bb = beta_chunk_ref[:].astype(compute_dtype)
            bA = Akk_chunk_ref[:, :, :BT].astype(compute_dtype)
            bdo = do_chunk_ref[:].astype(compute_dtype)
            bh = h_chunk_ref[:].astype(jnp.float32)
            first_segment_id = chunk_seg_ids_ref[batch_idx, chunk_id]
            split = compact_split
            valid_end = compact_valid_end
            last_segment_id = chunk_metadata_ref[batch_idx, 2, chunk_id]
            next_chunk = jnp.minimum(chunk_id + 1, NT - 1)
            next_segment_id = jnp.where(
              chunk_id + 1 < NT,
              chunk_seg_ids_ref[batch_idx, next_chunk],
              jnp.int32(0),
            )
            if segment_math:
              token_idx = jnp.arange(BT, dtype=jnp.int32)
              if full_segment_metadata:
                segment_tile = original_segment_ids_ref[
                  batch_idx, chunk_id, :
                ].astype(jnp.int32)
              else:
                segment_tile = jnp.where(
                  token_idx < split,
                  first_segment_id,
                  jnp.where(
                    token_idx < valid_end, last_segment_id, jnp.int32(0)
                  ),
                )
              segment_rows = jnp.broadcast_to(
                segment_tile[None, :], bq.shape[:2]
              )
            else:
              segment_tile = None
              segment_rows = None
            if segment_math:
              terminal_g = segmented_suffix_last(bg, segment_rows)
              g_exp_last = jnp.exp2(terminal_g[:, 0, :])
              valid_rows = segment_rows != 0
              first_fragment = valid_rows & (
                segment_rows == segment_rows[:, :1]
              )
              last_fragment = valid_rows & (
                segment_rows == last_segment_id
              )
            else:
              g_exp_last = jnp.exp2(bg[:, BT - 1, :])

          with jax.named_scope("mega_compute_m1"):
            bAqk = Aqk_chunk_ref[:, :, :BT].astype(compute_dtype)
            _, w, bvn, bqg, bkg = compute_m1_recompute(
              bq,
              bk,
              bv,
              bb,
              bA,
              bg,
              bh,
              dtype=compute_dtype,
              compute_dtype=compute_dtype,
              segment_ids=segment_rows if segment_math else None,
            )
            bw = w.astype(jnp.float32)
          with jax.named_scope("mega_compute_dav"):
            bdAqk, bdv0 = compute_dav(
              bdo, bvn, bAqk, SCALE, segment_tile if segment_math else None
            )
          del bAqk, w

          # Finish the recurrence before WY/intra so bw/bqg do not
          # remain live across the largest contractions.
          with jax.named_scope("mega_compute_state_dv"):
            dh = dh_tmp_ref[:].astype(jnp.float32)
            continues_to_next = (last_segment_id != 0) & (
              last_segment_id == next_segment_id
            )
            dh = jnp.where(continues_to_next, dh, jnp.zeros_like(dh))
            if segment_math:
              bkg = bkg * last_fragment.astype(bkg.dtype)[..., None]
            bdv = (
              jnp.matmul(
                bkg.astype(jnp.float32),
                dh,
                preferred_element_type=jnp.float32,
              )
              + bdv0
            )
          with jax.named_scope("mega_compute_dh"):
            dh_next = dh * g_exp_last[:, :, None]
            if segment_math:
              same_edge_segment = (segment_tile[0] != 0) & (
                segment_tile[0] == last_segment_id
              )
              dh_next = jnp.where(
                same_edge_segment, dh_next, jnp.zeros_like(dh_next)
              )
              bqg = bqg * first_fragment.astype(bqg.dtype)[..., None]
            dh_next = dh_next + jnp.matmul(
              jnp.concatenate([bqg * SCALE, -bw], axis=1)
              .astype(jnp.float32)
              .transpose(0, 2, 1),
              jnp.concatenate([bdo.astype(jnp.float32), bdv], axis=1),
              preferred_element_type=jnp.float32,
            )
            dh_tmp_ref[:] = dh_next
          del bw, bqg, bkg, bdv0, g_exp_last, dh_next

          with jax.named_scope("mega_compute_wy"):
            (
              dq_acc,
              dk_acc,
              b_dvb,
              db_acc,
              dg_acc,
              dAkk_local,
              b_dgk,
            ) = compute_wy_backward(
              bdo,
              bdv,
              bvn,
              bv,
              bh,
              dh,
              bq,
              bk,
              bg,
              bb,
              bA,
              SCALE,
              precision,
              return_b_dgk=True,
              segment_ids=segment_rows if segment_math else None,
            )
          del bdo, bdv, bvn, bv, bh, dh, bA

          # Consume dV immediately instead of carrying b_dvb through
          # the intra contraction and reverse cumsum.
          with jax.named_scope("mega_compute_output"):
            dv_chunk_ref[:] = (b_dvb * bb[:, :, None]).astype(
              dv_chunk_ref.dtype
            )
          del b_dvb

          with jax.named_scope("mega_compute_intra"):
            db_chunk_ref[:] = jnp.zeros_like(db_chunk_ref[:])
            # Parameter reductions consume FP32 intra cotangents. Keep the
            # existing local token-gradient rounding as a separate path.
            direct_fp32_dg = FUSE_GATE_BWD and dg_chunk_ref.dtype != jnp.float32
            dg_total = compute_intra_backward_sequential_to_chunk_refs(
              bq,
              bk,
              bg,
              bb,
              bdAqk,
              dAkk_local,
              dq_acc,
              dk_acc,
              db_acc,
              dg_acc,
              dq_chunk_ref,
              dk_chunk_ref,
              db_chunk_ref,
              dg_chunk_ref,
              operand_dtype=q_ref.dtype,
              b_dgk=b_dgk,
              return_dg=direct_fp32_dg,
            )
          del dq_acc, dk_acc, db_acc, dg_acc, dAkk_local
          del bq, bk, bg, bb, bdAqk, b_dgk

          with jax.named_scope("mega_compute_cumsum"):
            if not direct_fp32_dg:
              dg_total = dg_chunk_ref[:].astype(jnp.float32)
            if FUSE_GATE_BWD and direct_fp32_dg:
              # Match the former BF16 store/reload for the public dg output.
              dg_chunk_ref[:] = dg_total.astype(dg_chunk_ref.dtype)
              public_dg_total = dg_chunk_ref[:].astype(jnp.float32)
            else:
              public_dg_total = dg_total

            def reverse_cumsum(values):
              if segment_math:
                return segmented_reverse_sum(
                  values,
                  jnp.broadcast_to(segment_tile[None, :], values.shape[:2]),
                )
              return compute_reverse_cumsum_dg_scan(values)

            dg_reverse_cumsum = reverse_cumsum(public_dg_total)
            parameter_dg = (
              reverse_cumsum(dg_total)
              if FUSE_GATE_BWD and direct_fp32_dg
              else dg_reverse_cumsum
            )
          with jax.named_scope("mega_compute_output"):
            if FUSE_GATE_BWD:
              raw_gate = raw_gate_chunk_ref[:].astype(jnp.float32)
              gate_bias = gate_bias_buf[:].reshape(MB, 1, K)
              biased_gate = raw_gate + gate_bias
              gate_A = jnp.exp(gate_A_buf[:, 0])[:, None, None]
              gate_sigmoid = jax.nn.sigmoid(gate_A * biased_gate)
              dg_final = (
                dg_reverse_cumsum
                * (-5.0 * gate_sigmoid * (1.0 - gate_sigmoid))
                * gate_A
              )
              parameter_dg_final = (
                parameter_dg
                * (-5.0 * gate_sigmoid * (1.0 - gate_sigmoid))
                * gate_A
              )
              gate_dA_acc[:] += jnp.sum(
                parameter_dg_final * biased_gate, axis=(1, 2)
              )[:, None]
              gate_dbias_acc[:] += jnp.sum(parameter_dg_final, axis=1)
              dg_chunk_ref[:] = dg_final.astype(dg_chunk_ref.dtype)
            else:
              dg_chunk_ref[:] = dg_reverse_cumsum.astype(dg_chunk_ref.dtype)

        general_segment_math = chunk_metadata_ref[batch_idx, 3, chunk_id] > 2

        @pl.when(is_valid & needs_segment_math & general_segment_math)
        def _compute_general_boundary_chunk():
          _compute_valid_chunk(True, True)

        @pl.when(is_valid & needs_segment_math & ~general_segment_math)
        def _compute_boundary_chunk():
          _compute_valid_chunk(True)

        @pl.when(is_valid & ~needs_segment_math)
        def _compute_full_chunk():
          _compute_valid_chunk(False)

      WINDOW_NUM = NT // CHUNK_BATCH
      first_window_start = NT - CHUNK_BATCH
      first_window_has_valid = _chunk_window_has_valid(
        chunk_seg_ids_ref,
        batch_idx,
        first_window_start,
        CHUNK_BATCH,
      )
      with jax.named_scope("mega_dma_input_start"):

        @pl.when(first_window_has_valid)
        def _prefetch_first_window():
          start_dmas(input_batch_descs(0, first_window_start))

      start_dmas(token_descs(0, NT - 1))

      @pl.loop(0, NT, unroll=False)
      def packed_flat_loop(rev_idx):
        chunk_id = NT - 1 - rev_idx
        window_idx = rev_idx // CHUNK_BATCH
        rev_slot = rev_idx % CHUNK_BATCH
        slot = CHUNK_BATCH - 1 - rev_slot
        input_buf = window_idx % DMA_INPUT_BUFFER_COUNT
        next_input_buf = 1 - input_buf
        output_buf = window_idx % DMA_OUTPUT_BUFFER_COUNT
        packed_buf = rev_idx % 2
        window_start = NT - (window_idx + 1) * CHUNK_BATCH
        is_window_start = rev_slot == 0
        is_window_end = slot == 0
        window_has_valid = _chunk_window_has_valid(
          chunk_seg_ids_ref,
          batch_idx,
          window_start,
          CHUNK_BATCH,
        )

        @pl.when(is_window_start & window_has_valid)
        def _wait_current_window():
          with jax.named_scope("mega_dma_input_wait"):
            wait_dmas(input_batch_descs(input_buf, window_start))

        has_next_window = window_idx + 1 < WINDOW_NUM
        next_window_start = jnp.maximum(window_start - CHUNK_BATCH, 0)
        next_window_has_valid = _chunk_window_has_valid(
          chunk_seg_ids_ref,
          batch_idx,
          next_window_start,
          CHUNK_BATCH,
        )

        @pl.when(is_window_start & has_next_window & next_window_has_valid)
        def _prefetch_next_window():
          with jax.named_scope("mega_dma_input_prefetch"):
            start_dmas(input_batch_descs(next_input_buf, next_window_start))

        @pl.when(is_window_start & (window_idx >= DMA_OUTPUT_BUFFER_COUNT))
        def _wait_reused_output():
          previous_window = window_idx - DMA_OUTPUT_BUFFER_COUNT
          previous_start_c = NT - (previous_window + 1) * CHUNK_BATCH
          with jax.named_scope("mega_dma_output_wait"):
            wait_dmas(output_batch_descs(output_buf, previous_start_c))

        wait_dmas(token_descs(packed_buf, chunk_id))

        @pl.when(rev_idx + 1 < NT)
        def _prefetch_next_packed_chunk():
          start_dmas(token_descs(1 - packed_buf, chunk_id - 1))

        q_chunk, k_chunk, v_chunk, beta_chunk, do_chunk = packed_chunk_operands(
          packed_buf, chunk_id
        )
        compute_chunk(
          q_chunk,
          k_chunk,
          v_chunk,
          beta_chunk,
          Aqk_buf.at[input_buf, :, 0, slot, :, :],
          Akk_buf.at[input_buf, :, 0, slot, :, :],
          g_buf.at[input_buf, :, 0, slot, :, :],
          raw_gate_buf.at[input_buf, :, 0, slot, :, :]
          if FUSE_GATE_BWD
          else g_buf.at[input_buf, :, 0, slot, :, :],
          h_buf.at[input_buf, :, 0, slot, :, :],
          do_chunk,
          dq_buf.at[output_buf, :, 0, slot, :, :],
          dk_buf.at[output_buf, :, 0, slot, :, :],
          dv_buf.at[output_buf, :, 0, slot, :, :],
          db_buf.at[output_buf, pl.ds(slot * MB_PAD, MB_PAD), :],
          dg_buf.at[output_buf, :, 0, slot, :, :],
          chunk_id,
        )

        @pl.when(is_window_end)
        def _launch_window_output():
          with jax.named_scope("mega_dma_output_start"):
            start_dmas(output_batch_descs(output_buf, window_start))

      # Both output slots may still own an in-flight DMA after the loop.
      last_window = WINDOW_NUM - 1
      with jax.named_scope("mega_dma_output_drain"):
        if WINDOW_NUM > 1:
          previous_window = WINDOW_NUM - 2
          previous_buf = previous_window % DMA_OUTPUT_BUFFER_COUNT
          previous_start_c = NT - (previous_window + 1) * CHUNK_BATCH
          wait_dmas(output_batch_descs(previous_buf, previous_start_c))
        last_buf = last_window % DMA_OUTPUT_BUFFER_COUNT
        last_start_c = NT - (last_window + 1) * CHUNK_BATCH
        wait_dmas(output_batch_descs(last_buf, last_start_c))
      write_gate_parameter_grads()

  # Execute the body in batch-major, head-group-minor order. Scratch refs
  # live for exactly one (batch, head-group) iteration.
  @pl.loop(0, B, unroll=False)
  def batch_loop(batch_idx):
    @pl.loop(0, H // MB, unroll=False)
    def head_group_loop(mb_offset):
      @functools.partial(pl.run_scoped, **state_scratch)
      def _head_group_scoped(dh_tmp_ref):
        main_loop_body(batch_idx, mb_offset, dh_tmp_ref)


@partial(
  jax.jit,
  static_argnames=[
    "chunk_size",
    "lower_bound",
    "scale",
    "mini_batch",
    "chunk_batch",
    "cast_dg_to_q_dtype",
    "cost_estimate_flops",
    "fuse_gate_bwd",
  ],
)
def chunk_kda_bwd_fusion(
  q: Float[Array, "B T H K"],
  k: Float[Array, "B T H K"],
  v: Float[Array, "B T H V"],
  beta: Float[Array, "H B T"],
  Aqk: Float[Array, "H B T BT_ALIGN"],
  Akk: Float[Array, "H B T BT_ALIGN"],
  g: Float[Array, "H B T K"],
  h: Float[Array, "H B NT K V"],
  do: Float[Array, "B T H V"],
  scale: float,
  *,
  chunk_size: int = 64,
  lower_bound: float | None = None,
  mini_batch: int | None = None,
  chunk_batch: int = KDA_DMA_CHUNK_BATCH,
  cast_dg_to_q_dtype: bool = False,
  cost_estimate_flops: int = -1,
  original_token_segment_ids: Int[Array, "B T_INPUT"],
  raw_gate: Float[Array, "B T H K"] | None = None,
  gate_A_log: Float[Array, "H"] | None = None,
  gate_dt_bias: Float[Array, "HK"] | None = None,
  fuse_gate_bwd: bool = False,
) -> tuple[
  Float[Array, "B T H K"],  # q
  Float[Array, "B T H K"],  # k
  Float[Array, "B T H V"],  # v
  Float[Array, "H B T"],  # beta
  Float[Array, "B T H K"],  # g
  Float[Array, "H"] | None,
  Float[Array, "HK"] | None,
]:
  """Differentiate the saved compact tape on the original token grid."""
  B, T_INPUT, H, K = q.shape
  V = v.shape[-1]
  BT = chunk_size
  T = Aqk.shape[2]
  NT = T // BT
  BT_pad = pl.cdiv(BT, 128) * 128
  BETA_pad = 128
  # Packed custom-VJP callers can request the final public gate dtype here.
  # Casting in the kernel halves dg write/compaction traffic for BF16 inputs.
  dg_out_dtype = q.dtype if cast_dg_to_q_dtype else g.dtype

  assert chunk_size == 64, f"only chunk_size=64 is supported, got {chunk_size}"
  assert T % BT == 0, f"residual T={T} must be divisible by chunk_size={BT}"
  assert q.dtype == jnp.bfloat16, (
    "native packed backward currently supports BF16 token inputs"
  )
  assert T_INPUT % 8 == 0, (
    f"native packed backward output T={T_INPUT} must be divisible by 8"
  )
  assert K % 128 == 0, f"K={K} must be a multiple of 128"
  assert V % 128 == 0, f"V={V} must be a multiple of 128"
  assert Aqk.shape[-1] in (
    BT,
    BT_pad,
  ), f"Aqk last dimension must be {BT} or {BT_pad}, got {Aqk.shape[-1]}"
  assert Akk.shape[-1] in (
    BT,
    BT_pad,
  ), f"Akk last dimension must be {BT} or {BT_pad}, got {Akk.shape[-1]}"
  assert not fuse_gate_bwd or (
    raw_gate is not None
    and gate_A_log is not None
    and gate_dt_bias is not None
    and lower_bound == -5.0
  ), "fused gate backward requires compact production lower-bound inputs"
  assert original_token_segment_ids.shape == (B, T_INPUT), (
    "original_token_segment_ids must match packed inputs: "
    f"expected {(B, T_INPUT)}, got {original_token_segment_ids.shape}"
  )
  assert T == T_INPUT, (
    "compact residual and input token domains must match: "
    f"T={T}, T_INPUT={T_INPUT}"
  )

  vmem_limit_bytes = min(
    get_tpu_config().vmem_limit_bytes, KDA_BWD_SCOPED_VMEM_LIMIT_BYTES
  )
  MB, chunk_batch = _select_bwd_mega_tiling(
    B=B,
    H=H,
    K=K,
    V=V,
    NT=NT,
    BT=BT,
    dtypes={
      "q": q.dtype,
      "k": k.dtype,
      "v": v.dtype,
      "do": do.dtype,
      "beta": beta.dtype,
      "Aqk": Aqk.dtype,
      "Akk": Akk.dtype,
      "g": g.dtype,
      "h": h.dtype,
      "dq": q.dtype,
      "dk": k.dtype,
      "dv": v.dtype,
      "db": beta.dtype,
      "dg": dg_out_dtype,
      "raw_gate": raw_gate.dtype if raw_gate is not None else q.dtype,
    },
    chunk_batch=chunk_batch,
    mini_batch=mini_batch,
    vmem_limit_bytes=vmem_limit_bytes,
    fuse_gate_bwd=fuse_gate_bwd,
  )
  # The tiler chooses a divisor, so every reverse DMA window is full.
  assert NT % chunk_batch == 0

  # Dynamic chunk-slot indexing into the packed BF16 beta/dbeta tile must
  # advance by a 16-row-aligned stride on TPU. Eight-row padding works only
  # when Mosaic can constant-fold the slot index.
  MB_PAD = align_up(MB, 16)
  N_HG = H // MB
  segment_chunks = original_token_segment_ids.reshape(B, NT, BT)
  valid = segment_chunks != 0
  valid_end = jnp.sum(valid, axis=-1, dtype=jnp.int32)
  token_idx = jnp.arange(BT, dtype=jnp.int32)
  first = jnp.min(jnp.where(valid, token_idx, BT), axis=-1)
  last = jnp.max(jnp.where(valid, token_idx, -1), axis=-1)
  has_valid = last >= 0
  chunk_seg_ids = jnp.take_along_axis(
    segment_chunks, jnp.minimum(first, BT - 1)[..., None], axis=-1
  )[..., 0]
  chunk_seg_ids = jnp.where(has_valid, chunk_seg_ids, 0)
  starts_later_fragment = valid & (segment_chunks != chunk_seg_ids[..., None])
  split = jnp.min(
    jnp.where(starts_later_fragment, token_idx, jnp.int32(BT)), axis=-1
  )
  split = jnp.minimum(split, valid_end)
  last_idx = jnp.maximum(last, 0)[..., None]
  last_segment_id = jnp.take_along_axis(segment_chunks, last_idx, axis=-1)[
    ..., 0
  ]
  fragment_counts = jnp.sum(
    valid
    & jnp.concatenate(
      (
        jnp.ones((B, NT, 1), dtype=jnp.bool_),
        segment_chunks[..., 1:] != segment_chunks[..., :-1],
      ),
      axis=-1,
    ),
    axis=-1,
    dtype=jnp.int32,
  )
  last_segment_id = jnp.where(has_valid, last_segment_id, 0)
  pad_before_valid = jnp.any(valid[..., 1:] & ~valid[..., :-1], axis=-1)
  fragment_counts = jnp.where(
    pad_before_valid, jnp.maximum(fragment_counts, 3), fragment_counts
  )
  # Field-major (B, 4, NT): the scalar-prefetch SMEM tile then pads the
  # 4-wide field axis to 8 instead of padding the chunk axis 4 -> 128.
  # A (B, NT, 4) layout costs NT * 128 * 4 B = 2 MiB of SMEM at 256K and
  # overflows the 1 MiB budget ('prefetched SMEM operand 2').
  chunk_metadata = jnp.stack(
    (split, valid_end, last_segment_id, fragment_counts), axis=1
  )
  # Match the compact PR #463 M4 layout: one 128-wide row per head/chunk,
  # rather than expanding every beta scalar to a 128-wide row.
  beta_T = int(align_up(T_INPUT, 8 * BT)) + 8 * BT
  beta_r = jnp.pad(beta, ((0, 0), (0, 0), (0, beta_T - T_INPUT))).reshape(
    H, B, beta_T // BT, BT
  )
  beta_r = jnp.pad(beta_r, ((0, 0), (0, 0), (0, 0), (0, BETA_pad - BT)))

  h_r = h

  kernel = partial(
    _bwd_mega_kernel,
    H=H,
    B=B,
    SCALE=scale,
    BT=BT,
    BT_PAD=BT_pad,
    K=K,
    V=V,
    NT=NT,
    MB=MB,
    MB_PAD=MB_PAD,
    CHUNK_BATCH=chunk_batch,
    DMA_INPUT_BUFFER_COUNT=KDA_DMA_INPUT_BUFFER_COUNT,
    DMA_OUTPUT_BUFFER_COUNT=KDA_DMA_OUTPUT_BUFFER_COUNT,
    FUSE_GATE_BWD=fuse_gate_bwd,
  )
  out_shape = [
    jax.ShapeDtypeStruct((H, B, NT, BT, K), q.dtype),  # dq
    jax.ShapeDtypeStruct((H, B, NT, BT, K), k.dtype),  # dk
    jax.ShapeDtypeStruct((H, B, NT, BT, V), v.dtype),  # dv
    jax.ShapeDtypeStruct((N_HG * B * NT * MB_PAD, BETA_pad), beta.dtype),  # db
    jax.ShapeDtypeStruct((H, B, NT, BT, K), dg_out_dtype),  # dg
    jax.ShapeDtypeStruct(
      (B, H, 128) if fuse_gate_bwd else (1, 1, 1), jnp.float32
    ),
    jax.ShapeDtypeStruct(
      (B, H, K) if fuse_gate_bwd else (1, 1, 1), jnp.float32
    ),
  ]

  any_spec = pl.BlockSpec(memory_space=pl.ANY)

  q_r = q
  k_r = k
  v_r = v
  g_r = g.reshape(H, B, NT, BT, K)
  raw_gate_r = (
    raw_gate.transpose(2, 0, 1, 3).reshape(H, B, NT, BT, K)
    if fuse_gate_bwd
    else jnp.zeros((1, 1, 1, 1, 1), dtype=q.dtype)
  )
  gate_A_log_r = (
    jnp.broadcast_to(gate_A_log[:, None], (H, K))
    if fuse_gate_bwd
    else jnp.zeros((1, 1), jnp.float32)
  )
  gate_dt_bias_r = (
    gate_dt_bias.reshape(H, K)
    if fuse_gate_bwd
    else jnp.zeros((1, 1), jnp.float32)
  )
  original_segment_ids_r = original_token_segment_ids.reshape(B, NT, BT)

  def _pad_bt_4d(x):
    if x.shape[-1] < BT_pad:
      return jnp.pad(
        x,
        ((0, 0), (0, 0), (0, 0), (0, BT_pad - x.shape[-1])),
      )
    return x

  Aqk_r = _pad_bt_4d(Aqk).reshape(H, B, NT, BT, BT_pad)
  Akk_r = _pad_bt_4d(Akk).reshape(H, B, NT, BT, BT_pad)
  do_r = do
  (
    dq_r,
    dk_r,
    dv_r,
    db_r,
    dg_r,
    gate_dA_r,
    gate_dbias_r,
  ) = pl.pallas_call(
    kernel,
    out_shape=out_shape,
    grid_spec=pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=2,
      grid=(),
      # Segment IDs are indexed directly by the general compact body, so stage
      # this small (B * T * int32) metadata tensor in VMEM. Other large inputs
      # remain in ANY/HBM and use the kernel's explicit DMA pipeline.
      in_specs=(
        [
          pl.BlockSpec(
            block_shape=original_segment_ids_r.shape,
            memory_space=pltpu.VMEM,
          )
        ]
        + [any_spec] * 12
      ),
      out_specs=[any_spec] * 7,
    ),
    compiler_params=pltpu.CompilerParams(
      disable_bounds_checks=True,
      vmem_limit_bytes=vmem_limit_bytes,
    ),
    interpret=get_interpret(),
    cost_estimate=resolve_cost_estimate(
      cost_estimate_flops, kda_bwd_mega_cost(H, B, NT, BT, K, V)
    ),
  )(
    chunk_seg_ids,
    chunk_metadata.astype(jnp.int32),
    original_segment_ids_r,
    q_r,
    k_r,
    v_r,
    beta_r,
    Aqk_r,
    Akk_r,
    g_r,
    h_r,
    do_r,
    raw_gate_r,
    gate_A_log_r,
    gate_dt_bias_r,
  )

  db_r = db_r.reshape(N_HG, B, NT, MB_PAD, BETA_pad)[..., :MB, :BT]
  db_r = db_r.transpose(0, 3, 1, 2, 4).reshape(H, B, T)

  # Feature gradients already occupy the original token grid.
  def batch_first(x):
    return x.reshape(H, B, T, x.shape[-1]).transpose(1, 2, 0, 3)

  outputs = (
    batch_first(dq_r),
    batch_first(dk_r),
    batch_first(dv_r),
    db_r,
    batch_first(dg_r),
  )
  if fuse_gate_bwd:
    return outputs + (
      jnp.sum(gate_dA_r[:, :, 0], axis=0).astype(gate_A_log.dtype),
      jnp.sum(gate_dbias_r, axis=0).reshape(-1).astype(gate_dt_bias.dtype),
    )
  return outputs + (None, None)
