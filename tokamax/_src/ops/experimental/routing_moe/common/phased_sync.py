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
"""TensorCore helpers for awaiting phased async activation transfers."""

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib


def wait_phase(
    out_hbm_ref: hijax.TransformedRef,  # [ep * batch, ...]
    recv_sems_ref: hijax.TransformedRef,  # [P] DMA
    remote_sems_ref: hijax.TransformedRef,  # [P]
    phase: jax.Array | int,  # [] int32
    *,
    sync_spec: spec_lib.PhasedSyncSpec,
    unsafe_no_write_effect: bool = True,
) -> None:
  """Drains remote_sems[phase] and recv_sems[phase] on TensorCore."""
  # Data must be stored in HBM as it is being actively written by in-flight DMA.
  # Explicit pinning prevents compiler MSA from changing memory placement.
  memory_space = jax.typeof(out_hbm_ref).memory_space
  if memory_space != pltpu.HBM:
    raise ValueError(
        "Phased wait_phase requires out_hbm_ref to be bound to pltpu.HBM via"
        " pltpu.with_memory_space_constraint, got"
        f" memory_space={memory_space}."
    )
  remote_sem = remote_sems_ref.at[phase]
  recv_sem = recv_sems_ref.at[phase]
  # Step 1: Wait until every sender has signaled the upper-bit count.
  pl.semaphore_wait(
      remote_sem,
      jnp.int32(sync_spec.num_senders << sync_spec.remote_sem_shift),
  )
  # Step 2: Read and drain the accumulated incoming row count.
  num_recv = pl.semaphore_read(remote_sem)
  pl.semaphore_wait(remote_sem, num_recv)
  # Step 3: Wait for the corresponding remote DMA bytes to land in HBM.
  received = out_hbm_ref.at[pl.ds(0, num_recv)]
  pltpu.make_async_copy(
      src_ref=received,
      dst_ref=received,
      sem=recv_sem,
      _unsafe_no_write_effect=unsafe_no_write_effect,
  ).wait()
