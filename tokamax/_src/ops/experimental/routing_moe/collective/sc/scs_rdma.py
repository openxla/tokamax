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
"""ScalarSubcore remote DMA kernel for SparseCore all-to-all."""

import functools

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import all2all_util
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config
from tokamax._src.ops.experimental.routing_moe.collective.sc import sc_memory


def _emit_work_items(
    dma_refs: all2all_util.RemoteDmaRefs,
    work_smem_ref: hijax.TransformedRef,  # [S * padded_work_size]
    *,
    smem_base: jax.Array | int,
    valid_elems: jax.Array | int,
    tile_row_base: jax.Array,
    dst_row_base: jax.Array,
    cfg: sc_config.ScAll2AllConfig,
) -> None:
  """Issues remote DMAs for valid_elems worklist entries in SMEM."""
  dma_unroll_factor = cfg.dma_unroll_factor

  def _emit_one(idx: jax.Array) -> None:
    local_row, dev = all2all_util.unpack_u16x2(work_smem_ref[smem_base + idx])
    all2all_util.issue_remote_row_dma(
        dma_refs,
        src_row=tile_row_base + local_row,
        dst_row=dst_row_base + local_row,
        dev=dev,
        cfg=cfg.all2all,
    )

  # Step 2.1: Emit full unrolled groups to amortize per-iteration overhead.
  full_groups = jax.lax.div(valid_elems, dma_unroll_factor)
  tail_start = full_groups * dma_unroll_factor

  @pl.loop(0, full_groups)
  @jax.named_scope("emit_group")
  def _emit_group(g):
    base = g * dma_unroll_factor
    for u in range(dma_unroll_factor):
      _emit_one(base + u)

  # Step 2.2: Emit remaining tail entries.
  @pl.loop(tail_start, valid_elems)
  @jax.named_scope("emit_tail")
  def _emit_tail(i):
    _emit_one(i)


def _push_body(
    *,
    work_smem_ref: hijax.TransformedRef,  # [S * padded_work_size]
    counts_smem_ref: hijax.TransformedRef,  # [S * vec_lanes]
    sent_counts_ref: hijax.TransformedRef,  # [ep]
    in_hbm_ref: hijax.TransformedRef,  # [batch, ...]
    out_hbm_ref: hijax.TransformedRef,  # [ep * batch, ...]
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    recv_sem_ref: hijax.TransformedRef,  # [P] DMA
    remote_sem_ref: hijax.TransformedRef,  # [P]
    send_count_sem_ref: hijax.TransformedRef,  # []
    handoff: sc_memory.ScHandoffBuffer,
    core_id: jax.Array,
    shard_row_offset: jax.Array,
    cfg: sc_config.ScAll2AllConfig,
) -> None:
  """Runs the scoped SCS barrier and phased SMEM-streamed RDMA loop."""
  a2a = cfg.all2all
  tile = a2a.tile
  work_size = tile.padded_work_size

  # Step 1.1: Signal the inter-chip barrier and zero per-peer sent counters.
  barrier_sem = pltpu.get_barrier_semaphore()
  all2all_util.signal_barrier_and_init_counts(
      barrier_sem,
      sent_counts_ref,
      ep_size=a2a.spec.ep_size,
      remote_axis=a2a.remote_axis,
  )

  # Step 1.2: Wait for peers while SCV prepares the first tile in parallel.
  pl.semaphore_wait(barrier_sem, a2a.spec.ep_size)

  # Step 1.3: Drain each (phase, tile) pushed into SCS SMEM and signal peers.
  @pl.loop(0, tile.num_phases, init_carry=jnp.int32(0))
  @jax.named_scope("phase_step")
  def total_sent(p: jax.Array, carry: jax.Array) -> jax.Array:
    @pl.when(p > 0)
    @jax.named_scope("reset_sent_counts")
    def _reset_sent_counts():
      all2all_util.zero_sent_counts(sent_counts_ref, a2a.spec.ep_size)

    phase_dma_refs = all2all_util.RemoteDmaRefs(
        in_hbm=in_hbm_ref,
        out_hbm=out_hbm_ref,
        send_sem=send_sem_ref,
        recv_sem=recv_sem_ref.at[p],
        sent_counts=sent_counts_ref,
    )

    @pl.loop(0, tile.tiles_per_vec_subcore)
    @jax.named_scope("tile_step")
    def _tile_step(t):
      handoff.wait_write_done()
      handoff.sync_load_tile(work_smem_ref, counts_smem_ref)

      # Release VMEM_SHARED before emitting so SCV can prepare the next tile
      # while SCS drains private SMEM. Skip on the final tile so
      # read_done_sem ends at zero.
      @pl.when(p * tile.tiles_per_vec_subcore + t + 1 < tile.total_steps)
      def _signal_read_done():
        handoff.signal_read_done()

      @pl.loop(0, cfg.num_subcores)
      @jax.named_scope("subcore_step")
      def _subcore_step(s):
        cnt = counts_smem_ref[s * tile.vec_lanes]

        @pl.when(cnt > 0)
        def _emit():
          vec_subcore_id = core_id * cfg.num_subcores + s
          tile_row_base, _ = all2all_util.tile_row_range(
              vec_subcore_id, t, cfg=a2a
          )
          _emit_work_items(
              phase_dma_refs,
              work_smem_ref,
              smem_base=s * work_size,
              valid_elems=cnt,
              tile_row_base=tile_row_base,
              dst_row_base=shard_row_offset + tile_row_base,
              cfg=cfg,
          )

    return carry + all2all_util.signal_peer_counts(
        sent_counts_ref, remote_sem_ref.at[p], cfg=a2a
    )

  # Step 1.4: Record total sent rows for the deferred send-drain kernel.
  pl.semaphore_signal(send_count_sem_ref, total_sent)


def push_kernel(
    # Activations and routing inputs (routing_hbm_ref unused by SCS).
    in_hbm_ref: hijax.TransformedRef,  # [batch, ...]
    routing_hbm_ref: hijax.TransformedRef,
    out_hbm_ref: hijax.TransformedRef,  # [ep * batch, ...]
    # Remote DMA semaphores.
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    recv_sem_ref: hijax.TransformedRef,  # [P] DMA
    remote_sem_ref: hijax.TransformedRef,  # [P]
    send_count_sem_ref: hijax.TransformedRef,  # []
    # SCV-to-SCS VMEM_SHARED handoff buffers and synchronization semaphores.
    work_shared_ref: hijax.TransformedRef,  # [S * padded_work_size]
    counts_shared_ref: hijax.TransformedRef,  # [S * vec_lanes]
    write_done_sem_ref: hijax.TransformedRef,  # []
    read_done_sem_ref: hijax.TransformedRef,  # []
    *,
    cfg: sc_config.ScAll2AllConfig,
) -> None:
  """Drains per-phase SCV worklists in ScalarSubcore and issues remote DMAs."""
  del routing_hbm_ref
  a2a = cfg.all2all
  core_id = jax.lax.axis_index(cfg.core_axis_name)
  shard_row_offset = jax.lax.axis_index(a2a.remote_axis) * a2a.spec.batch_size
  handoff = sc_memory.ScHandoffBuffer(
      work_shared_ref=work_shared_ref,
      counts_shared_ref=counts_shared_ref,
      write_done_sem_ref=write_done_sem_ref,
      read_done_sem_ref=read_done_sem_ref,
      cfg=cfg,
      core_id=core_id,
  )
  pl.run_scoped(
      functools.partial(
          _push_body,
          in_hbm_ref=in_hbm_ref,
          out_hbm_ref=out_hbm_ref,
          send_sem_ref=send_sem_ref,
          recv_sem_ref=recv_sem_ref,
          remote_sem_ref=remote_sem_ref,
          send_count_sem_ref=send_count_sem_ref,
          handoff=handoff,
          core_id=core_id,
          shard_row_offset=shard_row_offset,
          cfg=cfg,
      ),
      work_smem_ref=pltpu.SMEM((cfg.handoff_work_elems,), jnp.int32),
      counts_smem_ref=pltpu.SMEM((cfg.handoff_counts_elems,), jnp.int32),
      sent_counts_ref=pltpu.SMEM((a2a.spec.ep_size,), jnp.int32),
  )
