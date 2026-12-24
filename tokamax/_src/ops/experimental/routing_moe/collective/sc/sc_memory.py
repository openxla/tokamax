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
"""Passive SCV-to-SCS VMEM_SHARED handoff buffer for SparseCore all-to-all."""

import dataclasses

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config


@dataclasses.dataclass(frozen=True, kw_only=True)
class ScHandoffBuffer:
  """Single-slot VMEM_SHARED handoff with write-done/read-done semaphore signaling.

  Attributes:
    work_shared_ref: Flat 1D VMEM_SHARED worklist [S * padded_work_size].
    counts_shared_ref: Flat 1D VMEM_SHARED counts [S * vec_lanes].
    write_done_sem_ref: SCS semaphore signaled by SCV after finishing write.
    read_done_sem_ref: SCV semaphore signaled by SCS after finishing read.
    cfg: Static SparseCore all-to-all configuration.
    core_id: Local SparseCore index along cfg.core_axis_name.
  """

  work_shared_ref: hijax.TransformedRef  # [S * padded_work_size]
  counts_shared_ref: hijax.TransformedRef  # [S * vec_lanes]
  write_done_sem_ref: hijax.TransformedRef  # []
  read_done_sem_ref: hijax.TransformedRef  # []
  cfg: sc_config.ScAll2AllConfig
  core_id: jax.Array

  def sync_push_tile(
      self,
      work_vmem_ref: hijax.TransformedRef,  # [padded_work_size]
      count_vmem_ref: hijax.TransformedRef,  # [vec_lanes]
      *,
      subcore_id: jax.Array,
  ) -> None:
    """Pushes one SCV worklist and count into VMEM_SHARED."""
    tile = self.cfg.all2all.tile
    work_size = tile.padded_work_size
    vec_lanes = tile.vec_lanes
    work_copy = pltpu.async_copy(
        work_vmem_ref,
        self.work_shared_ref.at[pl.ds(subcore_id * work_size, work_size)],
        sem=None,
    )
    count_copy = pltpu.async_copy(
        count_vmem_ref,
        self.counts_shared_ref.at[pl.ds(subcore_id * vec_lanes, vec_lanes)],
        sem=None,
    )
    work_copy.wait()
    count_copy.wait()

  def sync_load_tile(
      self,
      work_smem_ref: hijax.TransformedRef,  # [S * padded_work_size]
      counts_smem_ref: hijax.TransformedRef,  # [S * vec_lanes]
  ) -> None:
    """Copies the active tile's worklists and counts into private SCS SMEM."""
    pltpu.sync_copy(
        (self.work_shared_ref, self.counts_shared_ref),
        (work_smem_ref, counts_smem_ref),
    )

  def signal_write_done(self) -> None:
    """Signals SCS that this SCV finished pushing the active tile."""
    pl.semaphore_signal(
        self.write_done_sem_ref,
        1,
        device_id={self.cfg.core_axis_name: self.core_id},
    )

  def wait_write_done(self) -> None:
    """Blocks SCS until all local SCV finish pushing the active tile."""
    pl.semaphore_wait(self.write_done_sem_ref, self.cfg.num_subcores)

  def signal_read_done(self) -> None:
    """Signals all local SCV that VMEM_SHARED may be overwritten."""
    for s in range(self.cfg.num_subcores):
      pl.semaphore_signal(
          self.read_done_sem_ref,
          1,
          device_id={
              self.cfg.core_axis_name: self.core_id,
              self.cfg.subcore_axis_name: s,
          },
      )

  def wait_read_done(self) -> None:
    """Blocks a SCV until SCS releases VMEM_SHARED for the next tile."""
    pl.semaphore_wait(self.read_done_sem_ref, 1)
