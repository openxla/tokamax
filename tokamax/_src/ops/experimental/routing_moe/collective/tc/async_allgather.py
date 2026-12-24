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
"""TensorCore split async RDMA all-gather for small 2D routing tensors."""

import functools
import itertools
import math

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib


def _push_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],  # each [1, 1, dma_size]
    out_refs: tuple[hijax.TransformedRef, ...],  # each [N, 1, dma_size]
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    recv_sem_ref: hijax.TransformedRef,  # [] DMA
    sync_sem_ref: hijax.TransformedRef,  # []
    *,
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> None:
  """Synchronizes peers and enqueues full-slice HBM-to-HBM remote DMAs."""
  peer_ids = [
      dict(zip(axis_name, coords, strict=True))
      for coords in itertools.product(*map(range, axis_sizes))
  ]

  # Step 1: Synchronize all peers on the entry barrier.
  barrier_sem = pltpu.get_barrier_semaphore()
  for dev_id in peer_ids:
    pl.semaphore_signal(barrier_sem, 1, device_id=dev_id)
  pl.semaphore_wait(barrier_sem, len(peer_ids))

  # Step 2: Signal per-peer completion counters for the wait kernel.
  for dev_id in peer_ids:
    pl.semaphore_signal(sync_sem_ref, 1, device_id=dev_id)

  # Step 3: Compute this shard's linear destination slice index.
  shard_idx = 0
  for axis, size in zip(axis_name, axis_sizes, strict=True):
    shard_idx = shard_idx * size + jax.lax.axis_index(axis)

  # Step 4: Enqueue async remote DMAs for every tensor and peer.
  for in_ref, out_ref in zip(in_refs, out_refs, strict=True):
    dst_slice = out_ref.at[pl.ds(shard_idx, 1)]
    for dev_id in peer_ids:
      pltpu.make_async_remote_copy(
          src_ref=in_ref,
          dst_ref=dst_slice,
          send_sem=send_sem_ref,
          recv_sem=recv_sem_ref,
          device_id=dev_id,
      ).start()


def _wait_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],  # each [1, 1, dma_size]
    out_refs: tuple[hijax.TransformedRef, ...],  # each [N, 1, dma_size]
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    recv_sem_ref: hijax.TransformedRef,  # [] DMA
    sync_sem_ref: hijax.TransformedRef,  # []
    *,
    axis_sizes: tuple[int, ...],
) -> None:
  """Drains send and receive DMA semaphores on TensorCore."""
  # Passing in_refs keeps source HBM buffers live until DMA send is complete.
  del in_refs
  for out_ref in out_refs:
    pltpu.make_async_copy(out_ref, out_ref, send_sem_ref).wait()
    pltpu.make_async_copy(out_ref, out_ref, recv_sem_ref).wait()
  num_devices = math.prod(axis_sizes)
  pl.semaphore_wait(sync_sem_ref, num_devices)


def all_gather_tensors(
    tensors: tuple[jax.Array, ...],  # each [local_rows, cols]
    *,
    cfg: config_lib.InputCollectiveConfig,
) -> tuple[jax.Array, ...]:
  """All-gathers 2D tensors via split send/recv TensorCore remote DMAs."""
  if not tensors:
    return ()
  axis_name = cfg.spec.reduction_axis
  axis_sizes = cfg.spec.reduction_axis_sizes
  num_devices = cfg.spec.num_reduction_shards
  collective_id = cfg.tc_collective_id
  kernel_prefix = cfg.tc_allgather_kernel_name
  metadata = cfg.kernel_metadata
  local_rows, cols = tensors[0].shape
  flat_size = local_rows * cols
  # Workaround for XLA refusing to pin data to HBM when data is effectively a
  # scalar (i.e., 1 element).
  dma_size = max(flat_size, 2)
  pad_size = dma_size - flat_size

  def _to_hbm(x: jax.Array) -> jax.Array:
    flat = x.reshape(1, 1, flat_size)
    flat = jnp.pad(flat, ((0, 0), (0, 0), (0, pad_size)))
    return pltpu.with_memory_space_constraint(flat, pltpu.HBM)

  # Step 1: Flatten and pad tensors into HBM-pinned DMA buffers.
  # Flatten (local_rows, cols) into (1, 1, dma_size) to avoid 128-lane
  # padding per row, and pin inputs and outputs to HBM so source reads stay in
  # place until recv completes.
  in_hbm = jax.tree.map(_to_hbm, tensors)
  out_types = jax.tree.map(
      lambda x: pltpu.HBM((num_devices, 1, dma_size), x.dtype), tensors
  )
  dma_sem = pltpu.SemaphoreType.DMA(())
  sync_sem = pltpu.SemaphoreType.REGULAR

  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  # Step 2: Launch the async push kernel.
  # async_type pairs send ("collective-start") and receive ("collective-done")
  # by dataflow so other ops can be overlapped between them.
  with xla_metadata.set_xla_metadata(**cfg.tc_allgather_start_metadata):
    outs, send_sems, recv_sems, sync_sem = pl.kernel(
        functools.partial(
            _push_kernel, axis_name=axis_name, axis_sizes=axis_sizes
        ),
        out_type=(out_types, dma_sem, dma_sem, sync_sem),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
        ),
        name=f"{kernel_prefix}_push",
        metadata=metadata,
    )(in_hbm)

  # Step 3: Wait for send, receive, and sync semaphores.
  out_refs = jax.tree.map(
      lambda x: jax.new_ref(x, memory_space=pltpu.HBM), outs
  )
  send_sem_ref, recv_sem_ref, sync_sem_ref = jax.tree.map(
      lambda x: jax.new_ref(x, memory_space=pltpu.SEMAPHORE),
      (send_sems, recv_sems, sync_sem),
  )
  with xla_metadata.set_xla_metadata(**cfg.tc_allgather_done_metadata):
    pl.kernel(
        functools.partial(_wait_kernel, axis_sizes=axis_sizes),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            allow_collective_id_without_custom_barrier=True,
        ),
        name=f"{kernel_prefix}_wait",
        metadata=metadata,
    )(in_hbm, out_refs, send_sem_ref, recv_sem_ref, sync_sem_ref)

  # Step 4: Strip padding and restore the gathered 2D shapes.
  def _from_hbm(ref: jax.Ref) -> jax.Array:
    out = jax.freeze(ref)[..., :flat_size]
    return out.reshape(-1, cols)

  return jax.tree.map(_from_hbm, out_refs)
