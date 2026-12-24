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
"""SparseCore MPMD async ragged all-to-all entry point for activations."""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import all2all_util
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config
from tokamax._src.ops.experimental.routing_moe.collective.sc import scs_rdma
from tokamax._src.ops.experimental.routing_moe.collective.sc import scv_schedule
from tokamax._src.ops.experimental.routing_moe.common import arg


def all2all_activation(
    x_compact: arg.ActivationWrapper[jax.Array],
    topk_indices: jax.Array,  # [batch, topk]
    *,
    cfg: config_lib.InputCollectiveConfig,
) -> arg.ActivationWrapper[jax.Array]:
  """Sends local compact activations to destination shards on SparseCore."""
  # Step 1: Build SC config and pack routing indices for streaming.
  sc_cfg = sc_config.ScAll2AllConfig.create(cfg)
  a2a = sc_cfg.all2all
  routing_hbm = all2all_util.pack_routing_hbm(topk_indices, cfg=a2a)

  # Step 2: Declare MPMD meshes, output types, and flat 1D VMEM_SHARED buffers.
  scalar_mesh = sc_cfg.scalar_mesh
  vector_mesh = sc_cfg.vector_mesh
  out_type = all2all_util.push_out_types(a2a, sender_mesh=scalar_mesh)
  work_shared = pltpu.VMEM_SHARED((sc_cfg.handoff_work_elems,), jnp.int32)
  counts_shared = pltpu.VMEM_SHARED((sc_cfg.handoff_counts_elems,), jnp.int32)
  write_done_sem = pltpu.SemaphoreType.REGULAR(()) @ scalar_mesh
  read_done_sem = pltpu.SemaphoreType.REGULAR(()) @ vector_mesh

  # Step 3: Launch the coupled SCV scheduling and SCS RDMA push kernel.
  # Loop order:
  # SCV (core, subcore): phase -> tile -> vreg(vec_lanes)
  #   for p in range(num_phases):
  #     for t in range(tiles_per_vec_subcore):
  #       t_start, t_end = t * tile_size, (t + 1) * tile_size
  #       for v_start in range(t_start, t_end, vec_lanes):
  #         compute_schedule(start=v_start, end=v_start + vec_lanes, phase=p)
  #       send_schedule(tile=t, phase=p)
  # SCS (core): phase -> tile -> subcore
  #   for p in range(num_phases):
  #     for t in range(tiles_per_vec_subcore):
  #       recv_schedule(tile=t, phase=p)  # all local subcores
  #       for s in range(num_subcores):
  #         do_dma(subcore=s, tile=t, phase=p)
  with xla_metadata.set_xla_metadata(**a2a.push_metadata):
    out, send_sem, recv_sem, remote_sem, send_count_sem = pl.kernel(
        body=[
            functools.partial(scv_schedule.schedule_kernel, cfg=sc_cfg),
            functools.partial(scs_rdma.push_kernel, cfg=sc_cfg),
        ],
        out_type=out_type,
        scratch_types=(
            work_shared,
            counts_shared,
            write_done_sem,
            read_done_sem,
        ),
        mesh=[vector_mesh, scalar_mesh],
        compiler_params=pltpu.CompilerParams(
            collective_id=a2a.collective_id,
            has_side_effects=pltpu.SideEffectType.DATAFLOW_SIDE_EFFECTING,
            needs_layout_passes=False,
        ),
        cost_estimate=a2a.push_cost_estimate,
        name=f"{a2a.kernel_name}_push",
        metadata=sc_cfg.kernel_metadata,
    )(x_compact.data, routing_hbm)
  # Step 4: Drain outgoing sends and return the activation wrapper.
  return all2all_util.finish_activation(
      x_compact.data,
      out,
      send_sem,
      recv_sem,
      remote_sem,
      send_count_sem,
      sender_mesh=scalar_mesh,
      cfg=a2a,
  )
