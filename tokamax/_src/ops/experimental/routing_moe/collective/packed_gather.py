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

from collections.abc import Mapping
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
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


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


def _resolve_topk_memory_spaces(
    tensors: tuple[jax.Array, ...],
    memory_spaces: tuple[pltpu.MemorySpace, ...] | None,
) -> tuple[pltpu.MemorySpace, ...]:
  """Validates and normalizes per-tensor output memory spaces."""
  if memory_spaces is None:
    return (pltpu.HBM,) * len(tensors)
  if len(memory_spaces) != len(tensors):
    raise ValueError(
        f"topk_memory_spaces length ({len(memory_spaces)}) must match"
        f" topk_tensors length ({len(tensors)})."
    )
  supported_spaces = (pltpu.HBM, pltpu.SMEM)
  smem_word_bytes = 4
  for tensor, space in zip(tensors, memory_spaces, strict=True):
    if space not in supported_spaces:
      raise ValueError(
          f"Unsupported topk output memory space {space!r}; expected one of"
          f" {supported_spaces}."
      )
    if space == pltpu.SMEM and not supports_smem_topk():
      raise ValueError(
          f"SMEM topk output is not supported on JAX {jax.__version__};"
          " requires JAX >= 0.12.1."
      )
    if space == pltpu.SMEM and tensor.dtype.itemsize != smem_word_bytes:
      raise ValueError(
          f"SMEM topk output requires 32-bit dtype, got {tensor.dtype}."
      )
    if space == pltpu.SMEM and tensor.size == 0:
      raise ValueError(
          f"SMEM topk output requires non-empty tensors, got {tensor.shape}."
      )
  return memory_spaces


def _build_peer_ids(
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> list[dict[str, jax.Array]]:
  """Returns the list of device-id dicts for all peers across `axis_name`."""
  peer_ids = []
  for coords in itertools.product(*map(range, axis_sizes)):
    peer_ids.append({
        axis: jnp.int32(coord)
        for axis, coord in zip(axis_name, coords, strict=True)
    })
  return peer_ids


def _rdma_send_topk_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],
    out_refs: tuple[hijax.TransformedRef, ...],
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    sync_sem_ref: hijax.TransformedRef,
    *,
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
    memory_spaces: tuple[pltpu.MemorySpace, ...],
) -> None:
  """Synchronizes peers and enqueues full-slice remote DMAs to HBM or SMEM."""
  peer_ids = _build_peer_ids(axis_name, axis_sizes)

  barrier_sem = pltpu.get_barrier_semaphore()
  for dev_id in peer_ids:
    pl.semaphore_signal(barrier_sem, 1, device_id=dev_id)
  pl.semaphore_wait(barrier_sem, len(peer_ids))

  for dev_id in peer_ids:
    pl.semaphore_signal(sync_sem_ref, 1, device_id=dev_id)

  shard_idx = jax.lax.axis_index(axis_name)

  for in_ref, out_ref, space in zip(
      in_refs, out_refs, memory_spaces, strict=True
  ):
    if space == pltpu.SMEM:
      smem_dma_size = in_ref.shape[0]
      dst_slice = out_ref.at[pl.ds(shard_idx * smem_dma_size, smem_dma_size)]
    else:
      dst_slice = out_ref.at[pl.ds(shard_idx, 1)]
    for dev_id in peer_ids:
      pltpu.make_async_remote_copy(
          src_ref=in_ref,
          dst_ref=dst_slice,
          send_sem=send_sem_ref,
          recv_sem=recv_sem_ref,
          device_id=dev_id,
      ).start()


def _wait_smem_shards(
    out_ref: hijax.TransformedRef,
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    *,
    num_devices: int,
    shard_size: int,
) -> None:
  """Drains the DMA semaphores for one SMEM tensor in O(1) static waits."""
  # If total size is 128-word aligned, one wait suffices; otherwise two static
  # slices from offset 0 never reach ref end (since num_devices >= 2), avoiding
  # WaitDMA granule rounding for both even and odd device counts.
  total_words = num_devices * shard_size
  if total_words % 128 == 0:
    wait_slices = (out_ref,)
  else:
    wait_slices = (
        out_ref.at[: (num_devices - 1) * shard_size],
        out_ref.at[:shard_size],
    )
  for wait_slice in wait_slices:
    pltpu.make_async_copy(wait_slice, wait_slice, send_sem_ref).wait()
    pltpu.make_async_copy(wait_slice, wait_slice, recv_sem_ref).wait()


def _copy_smem_block(
    blk: jax.Array,
    _: None,
    *,
    src_ref: hijax.TransformedRef,
    dst_ref: hijax.TransformedRef,
    src_base: jax.Array,
    dst_base: jax.Array,
    unroll: int,
) -> None:
  """Copies one unrolled block of words within SMEM."""
  off = blk * unroll
  for i in range(unroll):
    dst_ref[dst_base + off + i] = src_ref[src_base + off + i]


def _copy_smem_shard(
    shard: jax.Array,
    _: None,
    *,
    src_ref: hijax.TransformedRef,
    dst_ref: hijax.TransformedRef,
    flat_size: int,
    dma_size: int,
) -> None:
  """Compacts one peer shard in SMEM using unrolled blocks."""
  unroll = 16
  full_blocks = flat_size // unroll
  src_base = shard * dma_size
  dst_base = shard * flat_size
  if full_blocks > 0:
    jax.lax.fori_loop(
        0,
        full_blocks,
        functools.partial(
            _copy_smem_block,
            src_ref=src_ref,
            dst_ref=dst_ref,
            src_base=src_base,
            dst_base=dst_base,
            unroll=unroll,
        ),
        None,
    )
  for i in range(full_blocks * unroll, flat_size):
    dst_ref[dst_base + i] = src_ref[src_base + i]


def _compact_smem_shards(
    src_ref: hijax.TransformedRef,
    dst_ref: hijax.TransformedRef,
    *,
    num_devices: int,
    flat_size: int,
    dma_size: int,
) -> None:
  """Strips per-shard SMEM DMA alignment padding in SMEM."""
  if num_devices * flat_size <= 128:
    for shard in range(num_devices):
      src_base = shard * dma_size
      dst_base = shard * flat_size
      for i in range(flat_size):
        dst_ref[dst_base + i] = src_ref[src_base + i]
    return
  jax.lax.fori_loop(
      0,
      num_devices,
      functools.partial(
          _copy_smem_shard,
          src_ref=src_ref,
          dst_ref=dst_ref,
          flat_size=flat_size,
          dma_size=dma_size,
      ),
      None,
  )


def _rdma_recv_topk_kernel(
    in_refs: tuple[hijax.TransformedRef, ...],
    out_refs: tuple[hijax.TransformedRef, ...],
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    sync_sem_ref: hijax.TransformedRef,
    compact_refs: tuple[hijax.TransformedRef, ...],
    *,
    axis_sizes: tuple[int, ...],
    memory_spaces: tuple[pltpu.MemorySpace, ...],
    compact_indices: tuple[int, ...],
    flat_size: int,
    smem_dma_size: int,
) -> None:
  """Drains send/recv DMA semaphores and compacts padded SMEM shards."""
  del in_refs
  num_devices = math.prod(axis_sizes)
  refs = tuple(zip(out_refs, memory_spaces, strict=True))
  # All tensors share the DMA semaphores. Wait on SMEM last so the SMEM memory
  # fence follows every arrival and precedes the SMEM reads below.
  for out_ref, space in refs:
    if space == pltpu.HBM:
      pltpu.make_async_copy(out_ref, out_ref, send_sem_ref).wait()
      pltpu.make_async_copy(out_ref, out_ref, recv_sem_ref).wait()
  for out_ref, space in refs:
    if space == pltpu.SMEM:
      _wait_smem_shards(
          out_ref,
          send_sem_ref,
          recv_sem_ref,
          num_devices=num_devices,
          shard_size=smem_dma_size,
      )
  pl.semaphore_wait(sync_sem_ref, num_devices)
  for idx, compact_ref in zip(compact_indices, compact_refs, strict=True):
    _compact_smem_shards(
        out_refs[idx],
        compact_ref,
        num_devices=num_devices,
        flat_size=flat_size,
        dma_size=smem_dma_size,
    )


def _prepare_topk_input(
    tensor: jax.Array,
    space: pltpu.MemorySpace,
    *,
    flat_size: int,
    hbm_dma_size: int,
    smem_dma_size: int,
) -> jax.Array:
  """Flattens, pads, and pins a routing tensor to HBM for async RDMA send."""
  if space == pltpu.SMEM:
    flat = tensor.reshape(flat_size)
    if smem_dma_size > flat_size:
      flat = jnp.pad(flat, (0, smem_dma_size - flat_size))
  else:
    flat = tensor.reshape(1, 1, flat_size)
    if hbm_dma_size > flat_size:
      flat = jnp.pad(flat, ((0, 0), (0, 0), (0, hbm_dma_size - flat_size)))
  return pltpu.with_memory_space_constraint(flat, pltpu.HBM)


def _topk_out_type(
    tensor: jax.Array,
    space: pltpu.MemorySpace,
    *,
    num_devices: int,
    hbm_dma_size: int,
    smem_dma_size: int,
) -> pl.MemoryRef:
  """Returns the RDMA destination `MemoryRef` type for one routing tensor."""
  if space == pltpu.SMEM:
    return pltpu.SMEM((num_devices * smem_dma_size,), tensor.dtype)
  return pltpu.HBM((num_devices, 1, hbm_dma_size), tensor.dtype)


def _finalize_routing_outputs(
    out_refs: tuple[jax.Ref, ...],
    compacted_by_idx: Mapping[int, jax.Array],
    memory_spaces: tuple[pltpu.MemorySpace, ...],
    *,
    flat_size: int,
    hbm_dma_size: int,
    topk: int,
) -> tuple[jax.Array, ...]:
  """Freezes RDMA destination refs, strips HBM padding, and restores 2D shape."""
  results = []
  for i, (ref, space) in enumerate(zip(out_refs, memory_spaces, strict=True)):
    out = compacted_by_idx.get(i)
    if out is None:
      out = jax.freeze(ref)
      if space == pltpu.HBM and hbm_dma_size > flat_size:
        out = out[..., :flat_size]
    results.append(out.reshape(-1, topk))
  return tuple(results)


def _all_gather_routing(
    tensors: tuple[jax.Array, ...],
    *,
    axis_name: tuple[str, ...],
    axis_sizes: tuple[int, ...],
    # Async custom calls require `collective_id` on both send and receive. And
    # matching these values help balance the barrier resources.
    collective_id: int = 1,
    memory_spaces: tuple[pltpu.MemorySpace, ...],
) -> tuple[jax.Array, ...]:
  """All-gathers topk tensors via split send/recv TC remote DMAs."""
  if not tensors:
    return ()
  num_devices = math.prod(axis_sizes)
  local_rows, topk = tensors[0].shape
  flat_size = local_rows * topk
  smem_dma_granule_words = 8
  if any(space == pltpu.SMEM for space in memory_spaces):
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    if tpu_info.generation < 6:
      raise ValueError(
          "SMEM topk output requires TPU generation >= 6 (32-byte DMA"
          f" granules), got generation {tpu_info.generation}."
      )
  # XLA assigns 1-element arrays to scalar memory, which conflicts with HBM
  # remote DMA operands. Pad HBM buffers to at least 2 elements and SMEM
  # buffers to 32-byte DMA granules (8 32-bit words).
  hbm_dma_size = max(flat_size, 2)
  smem_dma_size = pl.align_to(flat_size, smem_dma_granule_words)
  kernel_prefix = f"topk_all_gather_b{local_rows}_k{topk}_n{num_devices}"

  # Pin inputs to HBM so source reads stay in place until recv completes without
  # holding VMEM across the async overlap window.
  in_hbm = tuple(
      _prepare_topk_input(
          tensor,
          space,
          flat_size=flat_size,
          hbm_dma_size=hbm_dma_size,
          smem_dma_size=smem_dma_size,
      )
      for tensor, space in zip(tensors, memory_spaces, strict=True)
  )
  out_types = tuple(
      _topk_out_type(
          tensor,
          space,
          num_devices=num_devices,
          hbm_dma_size=hbm_dma_size,
          smem_dma_size=smem_dma_size,
      )
      for tensor, space in zip(tensors, memory_spaces, strict=True)
  )
  dma_sem = pltpu.SemaphoreType.DMA(())
  sync_sem = pltpu.SemaphoreType.REGULAR
  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  # `async_type` pairs send ("collective-start") and receive ("collective-done")
  # by dataflow so other ops can be overlapped between them.
  with xla_metadata.set_xla_metadata(async_type="collective-start"):
    outs, send_sems, recv_sems, sync_sem = pl.kernel(
        functools.partial(
            _rdma_send_topk_kernel,
            axis_name=axis_name,
            axis_sizes=axis_sizes,
            memory_spaces=memory_spaces,
        ),
        out_type=(out_types, dma_sem, dma_sem, sync_sem),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            collective_id=collective_id,
        ),
        name=f"{kernel_prefix}_send",
    )(in_hbm)

  out_refs = tuple(
      jax.new_ref(out, memory_space=space)
      for out, space in zip(outs, memory_spaces, strict=True)
  )
  send_sem_ref, recv_sem_ref, sync_sem_ref = jax.tree.map(
      lambda x: jax.new_ref(x, memory_space=pltpu.SEMAPHORE),
      (send_sems, recv_sems, sync_sem),
  )
  compact_indices = tuple(
      index
      for index, space in enumerate(memory_spaces)
      if space == pltpu.SMEM and smem_dma_size > flat_size
  )
  compact_out_types = tuple(
      pltpu.SMEM((num_devices * flat_size,), tensors[index].dtype)
      for index in compact_indices
  )
  recv_fn = functools.partial(
      _rdma_recv_topk_kernel,
      axis_sizes=axis_sizes,
      memory_spaces=memory_spaces,
      compact_indices=compact_indices,
      flat_size=flat_size,
      smem_dma_size=smem_dma_size,
  )
  recv_params = pltpu.CompilerParams(
      disable_bounds_checks=True,
      collective_id=collective_id,
      allow_collective_id_without_custom_barrier=True,
  )
  with xla_metadata.set_xla_metadata(async_type="collective-done"):
    (compacted,) = pl.kernel(
        recv_fn,
        out_type=(compact_out_types,),
        mesh=mesh,
        compiler_params=recv_params,
        name=f"{kernel_prefix}_recv",
    )(in_hbm, out_refs, send_sem_ref, recv_sem_ref, sync_sem_ref)
  compacted_by_idx = dict(zip(compact_indices, compacted, strict=True))
  return _finalize_routing_outputs(
      out_refs,
      compacted_by_idx,
      memory_spaces,
      flat_size=flat_size,
      hbm_dma_size=hbm_dma_size,
      topk=topk,
  )


def supports_smem_topk() -> bool:
  """Returns whether topk tensors can be all-gathered straight into SMEM."""
  # libtpu 0.0.50 (JAX 0.12.0) only accepts HBM DMA slices in 512-byte steps.
  return jax.__version_info__ >= (0, 12, 1)


@jax.jit(static_argnames=("axis_name", "topk_memory_spaces"))
def all_gather_data(
    x_compact: arg.ActivationWrapper[jax.Array],
    topk_tensors: tuple[jax.Array, ...],
    *,
    axis_name: tuple[str, ...],
    topk_memory_spaces: tuple[pltpu.MemorySpace, ...] | None = None,
) -> tuple[arg.ActivationWrapper[jax.Array], tuple[jax.Array, ...]]:
  """All-gathers activations on SC and routing tensors via async TC RDMA.

  Args:
    x_compact: Local shard activations in compact layout.
    topk_tensors: Tuple of 2D routing tensors `[local_tokens, topk]` with
      matching shapes to all-gather across `axis_name`.
    axis_name: Mesh axes across which to all-gather.
    topk_memory_spaces: Optional per-tensor output memory space (`pltpu.HBM` or
      `pltpu.SMEM`) matching `topk_tensors`. Defaults to `pltpu.HBM` for all
      tensors. `pltpu.SMEM` requires 32-bit dtypes and `supports_smem_topk()`.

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
  memory_spaces = _resolve_topk_memory_spaces(topk_tensors, topk_memory_spaces)
  axis_sizes = tuple(map(jax.lax.axis_size, axis_name))
  if math.prod(axis_sizes) == 1:
    return x_compact, topk_tensors

  x_compact = _all_gather_activation(x_compact, axis_name=axis_name)
  topk_tensors = _all_gather_routing(
      topk_tensors,
      axis_name=axis_name,
      axis_sizes=axis_sizes,
      memory_spaces=memory_spaces,
  )
  return x_compact, topk_tensors
