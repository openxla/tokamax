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
"""VectorSubcore phased RDMA scheduling kernel for SparseCore all-to-all."""

import functools

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import all2all_util
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config
from tokamax._src.ops.experimental.routing_moe.collective.sc import sc_memory


def schedule_kernel(
    # Activations and routing inputs.
    in_hbm_ref: hijax.TransformedRef,
    routing_hbm_ref: hijax.TransformedRef,  # [W * T * routing_elems_per_tile]
    out_hbm_ref: hijax.TransformedRef,
    # Remote DMA semaphores (unused by SCV).
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    remote_sem_ref: hijax.TransformedRef,
    send_count_sem_ref: hijax.TransformedRef,
    # SCV-to-SCS VMEM_SHARED handoff buffers and synchronization semaphores.
    work_shared_ref: hijax.TransformedRef,  # [S * padded_work_size]
    counts_shared_ref: hijax.TransformedRef,  # [S * vec_lanes]
    write_done_sem_ref: hijax.TransformedRef,  # []
    read_done_sem_ref: hijax.TransformedRef,  # []
    *,
    cfg: sc_config.ScAll2AllConfig,
) -> None:
  """Streams unique (local_row, dev) sends phase by phase into VMEM_SHARED."""
  del in_hbm_ref, out_hbm_ref, send_sem_ref, recv_sem_ref
  del remote_sem_ref, send_count_sem_ref
  a2a = cfg.all2all
  tile = a2a.tile
  core_id = jax.lax.axis_index(cfg.core_axis_name)
  subcore_id = jax.lax.axis_index(cfg.subcore_axis_name)
  vec_subcore_id = core_id * cfg.num_subcores + subcore_id
  handoff = sc_memory.ScHandoffBuffer(
      work_shared_ref=work_shared_ref,
      counts_shared_ref=counts_shared_ref,
      write_done_sem_ref=write_done_sem_ref,
      read_done_sem_ref=read_done_sem_ref,
      cfg=cfg,
      core_id=core_id,
  )

  @functools.partial(
      pl.run_scoped,
      routing_vmem_ref=pltpu.VMEM((tile.routing_elems_per_tile,), jnp.int32),
      work_vmem_ref=pltpu.VMEM((tile.padded_work_size,), jnp.int32),
      count_vmem_ref=pltpu.VMEM((tile.vec_lanes,), jnp.int32),
      count_smem_ref=pltpu.SMEM((1,), jnp.int32),
  )
  def _run(routing_vmem_ref, work_vmem_ref, count_vmem_ref, count_smem_ref):
    @pl.loop(0, tile.num_phases)
    @jax.named_scope("phase_step")
    def _phase_step(p):
      @pl.loop(0, tile.tiles_per_vec_subcore)
      @jax.named_scope("tile_step")
      def _tile_step(t):
        # Step 1: Load and pack active sends for (p, t) into local VMEM.
        count_smem_ref[0] = jnp.int32(0)
        tile_row_start, tile_row_end = all2all_util.tile_row_range(
            vec_subcore_id, t, cfg=a2a
        )

        @pl.when(tile_row_start < tile_row_end)
        @jax.named_scope("schedule_tile")
        def _schedule_tile():
          count_smem_ref[0] = all2all_util.schedule_tile(
              routing_hbm_ref,
              routing_vmem_ref,
              work_vmem_ref,
              phase=p,
              vec_subcore_id=vec_subcore_id,
              tile_idx=t,
              row_start=tile_row_start,
              row_end=tile_row_end,
              cfg=a2a,
          )

        cnt = count_smem_ref[0]
        count_vmem_ref[pl.ds(0, tile.vec_lanes)] = jnp.broadcast_to(
            cnt, (tile.vec_lanes,)
        )

        # Step 2: Wait for SCS to release VMEM_SHARED, then push tile and count.
        @pl.when(jnp.logical_or(p > 0, t > 0))
        def _wait_read_done():
          handoff.wait_read_done()

        handoff.sync_push_tile(
            work_vmem_ref,
            count_vmem_ref,
            subcore_id=subcore_id,
        )
        handoff.signal_write_done()
