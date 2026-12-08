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
"""Input collective operations for sequence-parallel MoE execution."""

import dataclasses
import functools
import itertools
import math

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg


def _all_gather_activation(
    x_compact: arg.ActivationWrapper[jax.Array],
    axis_name: tuple[str, ...],
) -> arg.ActivationWrapper[jax.Array]:
  """Performs all-gather with zero-cost compact <-> large layout conversion."""
  x_shape = x_compact.data.shape
  # Because XLA all-gather only supports large layout, we need to perform
  # reshape into large layout first. But since large layout with last dim
  # of 128 has the same data arrangement as compact layout, the reshape is free.
  with xla_metadata.set_xla_metadata(scheduler_hint="force_delay_async"):
    x_large = jax.lax.all_gather(
        x_compact.data.reshape(-1, x_shape[-1]),
        axis_name=axis_name,
        axis=0,
        tiled=True,
    )
  x_new = x_large.reshape(-1, *x_shape[1:])
  spec_new = dataclasses.replace(x_compact.spec, row_size=x_new.shape[0])
  return arg.ActivationWrapper(data=x_new, scale=None, spec=spec_new)


def _rdma_send_topk_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],
    out_refs: tuple[hijax.TransformedRef, ...],
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    sync_sem_ref: hijax.TransformedRef,
    *,
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> None:
  """Synchronizes peers and enqueues full-slice HBM-to-HBM remote DMAs."""
  axis_ranges = tuple(map(range, axis_sizes))

  peer_ids = []
  for coords in itertools.product(*axis_ranges):
    dev_id = {}
    for axis, coord in zip(axis_name, coords, strict=True):
      dev_id[axis] = jnp.int32(coord)
    peer_ids.append(dev_id)

  barrier_sem = pltpu.get_barrier_semaphore()
  for dev_id in peer_ids:
    pl.semaphore_signal(barrier_sem, 1, device_id=dev_id)
  pl.semaphore_wait(barrier_sem, len(peer_ids))

  for dev_id in peer_ids:
    pl.semaphore_signal(sync_sem_ref, 1, device_id=dev_id)

  shard_idx = jnp.int32(0)
  for axis, size in zip(axis_name, axis_sizes, strict=True):
    shard_idx = shard_idx * size + jax.lax.axis_index(axis)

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


def _rdma_recv_topk_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],
    out_refs: tuple[hijax.TransformedRef, ...],
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    sync_sem_ref: hijax.TransformedRef,
    *,
    axis_sizes: tuple[int, ...],
) -> None:
  """Drains send and receive DMA semaphores on TensorCore."""
  # Passing `in_refs` keeps source HBM buffers live until DMA send is complete.
  del in_refs
  for out_ref in out_refs:
    pltpu.make_async_copy(out_ref, out_ref, send_sem_ref).wait()
    pltpu.make_async_copy(out_ref, out_ref, recv_sem_ref).wait()
  num_devices = math.prod(axis_sizes)
  pl.semaphore_wait(sync_sem_ref, num_devices)


def _all_gather_routing(
    tensors: tuple[jax.Array, ...],
    *,
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> tuple[jax.Array, ...]:
  """All-gathers topk tensors via split send/recv TC remote DMAs."""
  if not tensors:
    return ()
  num_devices = math.prod(axis_sizes)
  local_rows, topk = tensors[0].shape
  flat_size = local_rows * topk
  # XLA assigns 1-element arrays to scalar memory (kNone), which conflicts with
  # HBM remote DMA operands. Pad to at least 2 elements so the buffer stays in
  # HBM.
  dma_size = max(flat_size, 2)
  kernel_prefix = f"topk_all_gather_b{local_rows}_k{topk}_n{num_devices}"

  def _to_hbm(x: jax.Array) -> jax.Array:
    flat = x.reshape(1, 1, flat_size)
    if dma_size > flat_size:
      flat = jnp.pad(flat, ((0, 0), (0, 0), (0, dma_size - flat_size)))
    return pltpu.with_memory_space_constraint(flat, pltpu.HBM)

  # Flatten `(local_rows, topk)` into `(1, 1, dma_size)` to avoid 128-lane
  # padding per row, and pin inputs and outputs to HBM so source reads stay in
  # place until recv completes.
  in_hbm = jax.tree.map(_to_hbm, tensors)
  out_types = jax.tree.map(
      lambda x: pltpu.HBM((num_devices, 1, dma_size), x.dtype), tensors
  )
  dma_sem = pltpu.SemaphoreType.DMA(())
  sync_sem = pltpu.SemaphoreType.REGULAR

  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  # Async custom calls require `collective_id` on both send and receive. And
  # matching these values help balance the barrier resources.
  collective_id = 1

  # `async_type` pairs send ("collective-start") and receive ("collective-done")
  # by dataflow so other ops can be overlapped between them.
  with xla_metadata.set_xla_metadata(async_type="collective-start"):
    outs, send_sems, recv_sems, sync_sem = pl.kernel(
        functools.partial(
            _rdma_send_topk_kernel, axis_name=axis_name, axis_sizes=axis_sizes
        ),
        out_type=(out_types, dma_sem, dma_sem, sync_sem),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            collective_id=collective_id,
        ),
        name=f"{kernel_prefix}_send",
    )(in_hbm)

  out_refs = jax.tree.map(
      lambda x: jax.new_ref(x, memory_space=pltpu.HBM), outs
  )
  send_sem_ref, recv_sem_ref, sync_sem_ref = jax.tree.map(
      lambda x: jax.new_ref(x, memory_space=pltpu.SEMAPHORE),
      (send_sems, recv_sems, sync_sem),
  )
  with xla_metadata.set_xla_metadata(async_type="collective-done"):
    pl.kernel(
        functools.partial(_rdma_recv_topk_kernel, axis_sizes=axis_sizes),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            collective_id=collective_id,
            allow_collective_id_without_custom_barrier=True,
        ),
        name=f"{kernel_prefix}_recv",
    )(in_hbm, out_refs, send_sem_ref, recv_sem_ref, sync_sem_ref)

  def _from_hbm(ref: jax.Ref) -> jax.Array:
    out = jax.freeze(ref)
    if dma_size > flat_size:
      out = out[..., :flat_size]
    return out.reshape(-1, topk)

  return jax.tree.map(_from_hbm, out_refs)


def all_gather_data(
    x_compact: arg.ActivationWrapper[jax.Array],
    topk_tensors: tuple[jax.Array, ...],
    *,
    axis_name: tuple[str, ...],
) -> tuple[arg.ActivationWrapper[jax.Array], tuple[jax.Array, ...]]:
  """All-gathers activations on SC and routing tensors via async TC RDMA.

  Args:
    x_compact: Local shard activations in compact layout.
    topk_tensors: Tuple of 2D routing tensors `[local_tokens, topk]` with
      matching shapes to all-gather across `axis_name`.
    axis_name: Mesh axes across which to all-gather.

  Returns:
    `(x_compact, topk_tensors)` with `x_compact` and each tensor in
    `topk_tensors` all-gathered along axis 0 across `axis_name`.
  """
  if x_compact.scale is not None:
    raise NotImplementedError(
        "Separate x_compact.scale is not supported; pass scales inline in"
        " x_compact.data."
    )
  if topk_tensors:
    shape = topk_tensors[0].shape
    if len(shape) != 2 or any(t.shape != shape for t in topk_tensors):
      raise ValueError(
          "All topk tensors must be 2D with matching shapes. Got"
          f" {[t.shape for t in topk_tensors]}."
      )
  axis_sizes = tuple(map(jax.lax.axis_size, axis_name))
  if math.prod(axis_sizes) == 1:
    return x_compact, topk_tensors

  x_compact = _all_gather_activation(x_compact, axis_name=axis_name)
  topk_tensors = _all_gather_routing(
      topk_tensors,
      axis_name=axis_name,
      axis_sizes=axis_sizes,
  )
  return x_compact, topk_tensors
