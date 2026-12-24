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
"""Shared helpers for SparseCore and CAE async all-to-all."""

import dataclasses
import functools

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import phased_sync as phased_sync_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


def pack_routing_hbm(
    topk_indices: jax.Array,  # [batch, topk]
    *,
    cfg: config_lib.All2AllConfig,
) -> jax.Array:
  """Packs routing indices as (vec_subcores, tiles, vregs, topk, lanes)."""
  tile = cfg.tile
  batch_size, topk = topk_indices.shape
  invalid_expert = cfg.spec.ep_size * cfg.num_local_experts
  pad_batch = tile.num_vec_subcores * tile.rows_per_vec_subcore - batch_size
  per_vec_subcore = jnp.pad(
      topk_indices.astype(jnp.int32),
      ((0, pad_batch), (0, 0)),
      constant_values=invalid_expert,
  ).reshape(tile.num_vec_subcores, tile.rows_per_vec_subcore, topk)

  padded_rows = tile.tiles_per_vec_subcore * tile.rows_per_tile
  per_tile = jnp.pad(
      per_vec_subcore,
      ((0, 0), (0, padded_rows - tile.rows_per_vec_subcore), (0, 0)),
      constant_values=invalid_expert,
  ).reshape(
      tile.num_vec_subcores,
      tile.tiles_per_vec_subcore,
      tile.rows_per_tile,
      topk,
  )

  pad_tile_rows = tile.vregs_per_tile * tile.vec_lanes - tile.rows_per_tile
  tiled = jnp.pad(
      per_tile,
      ((0, 0), (0, 0), (0, pad_tile_rows), (0, 0)),
      constant_values=invalid_expert,
  ).reshape(
      tile.num_vec_subcores,
      tile.tiles_per_vec_subcore,
      tile.vregs_per_tile,
      tile.vec_lanes,
      topk,
  )
  return jnp.swapaxes(tiled, -2, -1).reshape(-1)


def tile_row_range(
    vec_subcore_id: jax.Array,  # [] int32 scalar
    tile_idx: jax.Array,  # [] int32 scalar
    *,
    cfg: config_lib.All2AllConfig,
) -> tuple[jax.Array, jax.Array]:
  """Returns the half-open [start, end) local row range for a tile."""
  tile = cfg.tile
  row_start = (
      vec_subcore_id * tile.rows_per_vec_subcore + tile_idx * tile.rows_per_tile
  )
  # TODO: Hoist subcore_row_end out of the tile loop if the batch
  # clamp adds measurable overhead when batch_size % num_vec_subcores != 0.
  subcore_row_end = jnp.minimum(
      (vec_subcore_id + 1) * tile.rows_per_vec_subcore, cfg.spec.batch_size
  )
  row_end = jnp.minimum(row_start + tile.rows_per_tile, subcore_row_end)
  return row_start, row_end


def _pack_u16x2(hi: jax.Array, lo: jax.Array) -> jax.Array:
  """Packs (hi, lo) into the high and low 16 bits of an int32."""
  return jnp.bitwise_or(hi.astype(jnp.uint32) << jnp.uint32(16), lo).astype(
      jnp.int32
  )


def unpack_u16x2(word: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Unpacks the high and low 16 bits of an int32 into (hi, lo)."""
  hi = jax.lax.shift_right_logical(word, 16)
  lo = jnp.bitwise_and(word, (1 << 16) - 1)
  return hi, lo


def _load_vreg_experts(
    routing_vmem_ref: hijax.TransformedRef,  # [routing_elems_per_tile]
    *,
    vreg_idx: jax.Array,  # [] int32 scalar
    topk: int,
    vec_lanes: int,
) -> list[jax.Array]:  # len=topk, each [vec_lanes] uint32
  """Loads the topk expert VREGs for one slice of a tile."""
  vreg_vmem_base = vreg_idx * (topk * vec_lanes)
  return [
      routing_vmem_ref[pl.ds(vreg_vmem_base + k * vec_lanes, vec_lanes)].astype(
          jnp.uint32
      )
      for k in range(topk)
  ]


def _store_phase_entries(
    work_vmem_ref: hijax.TransformedRef,  # [padded_work_size]
    *,
    pos: jax.Array,  # [] int32 scalar
    packed: jax.Array,  # [vec_lanes] int32
    mask: jax.Array,  # [vec_lanes] bool
) -> jax.Array:
  """Compresses active packed items into work_vmem_ref and advances pos."""
  vec_lanes = packed.shape[0]
  plsc.store_compressed(
      work_vmem_ref.at[pl.ds(pos, vec_lanes)],
      packed,
      mask=mask,
  )
  return pos + plsc.all_reduce_population_count(mask)[0]


def _find_earliest_phase_per_dev(
    experts_by_k: list[jax.Array],  # len=topk, each [vec_lanes] uint32
    *,
    row_start: jax.Array,  # [] int32 scalar
    row_end: jax.Array,  # [] int32 scalar
    cfg: config_lib.All2AllConfig,  # static
) -> tuple[
    list[jax.Array],  # devs: len=topk, each [vec_lanes] uint32
    list[jax.Array],  # phases: len=topk, each [vec_lanes] uint32
    list[jax.Array],  # earliest: len=topk, each [vec_lanes] bool
]:
  """Maps each expert to (dev, phase) and marks the earliest phase per dev.

  Args:
    experts_by_k: List of topk VREG uint32 expert ID arrays indexed as
      experts_by_k[k][lane], where lane is the token offset from row_start.
    row_start: Starting shard-local row of lane 0 for this VREG.
    row_end: Exclusive shard-local row limit for the current tile.
    cfg: Shared all-to-all configuration.

  Returns:
    Tuple (devs, phases, earliest), each a list of topk [vec_lanes] arrays:
      devs: Destination EP device per (k, lane), including duplicates.
      phases: Delivery phase per (k, lane), unmasked.
      earliest: True only for the valid slot with the smallest phase among
        slots targeting the same dev for that token (ties go to smallest k).
  """
  vec_lanes = experts_by_k[0].shape[0]
  # Step 1: Compute the valid-row mask for this VREG.
  iota = jax.lax.broadcasted_iota(jnp.int32, (vec_lanes,), 0)
  vreg_global_rows = jnp.broadcast_to(row_start, (vec_lanes,)) + iota
  is_valid_row = vreg_global_rows < jnp.broadcast_to(row_end, (vec_lanes,))

  ep_size_vec = jnp.broadcast_to(jnp.uint32(cfg.spec.ep_size), (vec_lanes,))
  num_local_experts_vec = jnp.broadcast_to(
      jnp.uint32(cfg.num_local_experts), (vec_lanes,)
  )
  experts_per_phase_vec = jnp.broadcast_to(
      jnp.uint32(cfg.sync_spec.experts_per_phase), (vec_lanes,)
  )

  # Step 2: Map each expert slot to destination device and delivery phase.
  devs = []
  phases = []
  valids = []
  for experts in experts_by_k:
    dev = jax.lax.div(experts, num_local_experts_vec)
    local_expert = jax.lax.rem(experts, num_local_experts_vec)
    exp_phase = jax.lax.div(local_expert, experts_per_phase_vec)
    is_valid_dev = dev < ep_size_vec
    in_range = jnp.logical_and(is_valid_row, is_valid_dev)
    devs.append(dev)
    phases.append(exp_phase)
    valids.append(in_range)

  # Step 3: Keep only the earliest phase for each (row, dev) pair.
  # NOTE: Annoying thing about topk is that it is not sorted by expert id -
  # it is sorted by router score (obvious). Which means, there is no ordering
  # by expert guaranteed. Therefore, we do an O(k^2) search (avoiding sorting
  # since k is small) to check whether a row's phase & destination pair
  # (extracted from topk) holds the smallest phase value for the same
  # destination value.
  topk = len(experts_by_k)
  earliest = []
  for k in range(topk):
    is_earliest = valids[k]
    # Split around k to avoid k == j and break phase ties toward smaller k.
    for j in range(k):
      is_earlier_phase = phases[k] < phases[j]
      is_same_dev = devs[k] == devs[j]
      should_compare = jnp.logical_and(valids[j], is_same_dev)
      new_is_earliest = jnp.logical_and(is_earlier_phase, is_earliest)
      # The update is skipped if j turned out to be invalid or different dev.
      is_earliest = jnp.where(should_compare, new_is_earliest, is_earliest)

    for j in range(k + 1, topk):
      is_earlier_phase = phases[k] <= phases[j]
      is_same_dev = devs[k] == devs[j]
      should_compare = jnp.logical_and(valids[j], is_same_dev)
      new_is_earliest = jnp.logical_and(is_earlier_phase, is_earliest)
      is_earliest = jnp.where(should_compare, new_is_earliest, is_earliest)
    earliest.append(is_earliest)

  return devs, phases, earliest


def schedule_tile(
    routing_hbm_ref: hijax.TransformedRef,  # [W * T * routing_elems_per_tile]
    routing_vmem_ref: hijax.TransformedRef,  # [routing_elems_per_tile]
    work_vmem_ref: hijax.TransformedRef,  # [padded_work_size]
    *,
    phase: jax.Array,  # [] int32 scalar
    vec_subcore_id: jax.Array,  # [] int32 scalar
    tile_idx: jax.Array,  # [] int32 scalar
    row_start: jax.Array,  # [] int32 scalar
    row_end: jax.Array,  # [] int32 scalar
    cfg: config_lib.All2AllConfig,
) -> jax.Array:
  """Loads one tile and packs active sends for phase into work_vmem."""
  # NOTE: This function is executed num_phases times per tile - performing
  # redundant memory read and compute. However, this tradeoff is worth it as it
  # allows better pipelining with remote DMA for p while computation for p + 1.
  tile = cfg.tile
  tile_off = (
      vec_subcore_id * tile.tiles_per_vec_subcore + tile_idx
  ) * tile.routing_elems_per_tile
  pltpu.sync_copy(
      routing_hbm_ref.at[pl.ds(tile_off, tile.routing_elems_per_tile)],
      routing_vmem_ref,
  )
  iota = jax.lax.broadcasted_iota(jnp.int32, (tile.vec_lanes,), 0)
  phase_vec = jnp.broadcast_to(phase.astype(jnp.uint32), (tile.vec_lanes,))

  @pl.loop(0, tile.vregs_per_tile, init_carry=jnp.int32(0))
  @jax.named_scope("schedule_vreg")
  def count(vreg_idx: jax.Array, pos: jax.Array) -> jax.Array:
    vreg_row_base = vreg_idx * tile.vec_lanes
    # Step 1: Load the topk expert VREGs for this slice.
    experts = _load_vreg_experts(
        routing_vmem_ref,
        vreg_idx=vreg_idx,
        topk=cfg.spec.topk,
        vec_lanes=tile.vec_lanes,
    )
    # Step 2: Map each expert to (dev, phase) and mark earliest phase per dev.
    devs, phases, earliest = _find_earliest_phase_per_dev(
        experts,
        row_start=row_start + vreg_row_base,
        row_end=row_end,
        cfg=cfg,
    )
    # Step 3: Pack (local_row, dev) so row indices survive compressed stores.
    local_rows = iota + jnp.broadcast_to(vreg_row_base, (tile.vec_lanes,))
    packed = [_pack_u16x2(local_rows, dev) for dev in devs]
    # Step 4: Compress active items for phase into work_vmem_ref.
    for k in range(cfg.spec.topk):
      is_correct_phase = phases[k] == phase_vec
      pos = _store_phase_entries(
          work_vmem_ref,
          pos=pos,
          packed=packed[k],
          mask=jnp.logical_and(earliest[k], is_correct_phase),
      )
    return pos

  return count


def signal_barrier_and_init_counts(
    barrier_sem: hijax.TransformedRef,
    sent_counts_ref: hijax.TransformedRef,  # [ep]
    *,
    ep_size: int,
    remote_axis: str,
) -> None:
  """Signals peers on barrier_sem while zeroing sent_counts_ref."""

  @pl.loop(0, ep_size)
  @jax.named_scope("signal_barrier_and_init")
  def _signal_barrier_and_init(i):
    pl.semaphore_signal(barrier_sem, 1, device_id={remote_axis: i})
    sent_counts_ref[i] = 0


def push_out_types(
    cfg: config_lib.All2AllConfig,
    *,
    sender_mesh: plsc.ScalarSubcoreMesh | plsc.VectorSubcoreMesh,
) -> tuple[pl.MemoryRef, ...]:
  """Returns the 5-output (out, send_sem, recv_sem, remote_sem, send_count) types."""
  out_spec = cfg.spec.out_spec
  tc_mesh = cfg.tc_mesh
  return (
      pltpu.HBM(out_spec.physical_compact_shape, out_spec.dtype),
      pltpu.SemaphoreType.DMA(()) @ sender_mesh,
      pltpu.SemaphoreType.DMA((cfg.sync_spec.num_phases,)) @ tc_mesh,
      pltpu.SemaphoreType.REGULAR((cfg.sync_spec.num_phases,)) @ tc_mesh,
      pltpu.SemaphoreType.REGULAR(()) @ sender_mesh,
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class RemoteDmaRefs:
  """Passive bundle of refs required to issue phased remote row DMAs.

  Attributes:
    in_hbm: Local source activation rows in HBM.
    out_hbm: Global destination activation rows in HBM.
    send_sem: Local DMA semaphore tracking outgoing row sends.
    recv_sem: Destination DMA semaphore for the active phase on TensorCore.
    sent_counts: Per-peer SMEM counter buffer for the active phase.
  """

  in_hbm: hijax.TransformedRef  # [batch, ...]
  out_hbm: hijax.TransformedRef  # [ep * batch, ...]
  send_sem: hijax.TransformedRef  # [] DMA
  recv_sem: hijax.TransformedRef  # [] DMA
  sent_counts: hijax.TransformedRef  # [ep]


def issue_remote_row_dma(
    dma_refs: RemoteDmaRefs,
    *,
    src_row: jax.Array,
    dst_row: jax.Array,
    dev: jax.Array,
    cfg: config_lib.All2AllConfig,
) -> None:
  """Starts one remote row DMA and increments its per-peer sent counter."""
  pltpu.make_async_remote_copy(
      src_ref=dma_refs.in_hbm.at[pl.ds(src_row, 1)],
      dst_ref=dma_refs.out_hbm.at[pl.ds(dst_row, 1)],
      send_sem=dma_refs.send_sem,
      recv_sem=dma_refs.recv_sem,
      device_id={cfg.remote_axis: dev, cfg.tc_mesh.axis_name: 0},
  ).start()
  dma_refs.sent_counts[dev] += 1


def signal_peer_counts(
    sent_counts_ref: hijax.TransformedRef,  # [ep]
    remote_sem_ref: hijax.TransformedRef,  # []
    *,
    cfg: config_lib.All2AllConfig,
) -> jax.Array:
  """Signals each peer with its bitpacked sent row count and returns sum."""
  # Matches phased_sync_lib.wait_phase using PhasedSyncSpec.
  peer_bit = 1 << cfg.sync_spec.remote_sem_shift

  @pl.loop(0, cfg.spec.ep_size, init_carry=jnp.int32(0))
  @jax.named_scope("signal_peer")
  def total_sent(i: jax.Array, carry: jax.Array) -> jax.Array:
    cnt = sent_counts_ref[i]
    pl.semaphore_signal(
        remote_sem_ref,
        jnp.bitwise_or(peer_bit, cnt),
        device_id={
            cfg.remote_axis: i,
            cfg.tc_mesh.axis_name: 0,
        },
    )
    return carry + cnt

  return total_sent


def zero_sent_counts(
    sent_counts_ref: hijax.TransformedRef, ep_size: int
) -> None:
  """Resets per-peer sent row counters in SMEM."""

  @pl.loop(0, ep_size)
  def _zero(i):
    sent_counts_ref[i] = 0


def _drain_send_sem(
    in_hbm_ref: hijax.TransformedRef,  # [batch, ...]
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    num_send: jax.Array,  # [] int32 scalar
) -> None:
  """Drains num_send rows from send_sem_ref in in_hbm_ref-sized chunks."""
  max_chunk = in_hbm_ref.shape[0]

  @pl.loop(0, pl.cdiv(num_send, max_chunk))
  def _drain_chunk(i: jax.Array) -> None:
    chunk = jnp.minimum(num_send - i * max_chunk, max_chunk)
    sent = in_hbm_ref.at[pl.ds(0, chunk)]
    pltpu.make_async_copy(
        src_ref=sent,
        dst_ref=sent,
        sem=send_sem_ref,
        _unsafe_no_write_effect=True,
    ).wait()


def _wait_send_kernel(
    in_hbm_ref: hijax.TransformedRef,  # [batch, ...]
    send_sem_ref: hijax.TransformedRef,  # [] DMA
    send_count_sem_ref: hijax.TransformedRef,  # []
) -> None:
  """Drains this sender's send DMA semaphore while keeping source HBM live."""
  num_send = pl.semaphore_read(send_count_sem_ref)
  pl.semaphore_wait(send_count_sem_ref, num_send)
  _drain_send_sem(in_hbm_ref, send_sem_ref, num_send)


def _wait_recv_kernel(
    out_hbm_ref: hijax.TransformedRef,  # [ep * batch, ...]
    recv_sems_ref: hijax.TransformedRef,  # [P] DMA
    remote_sems_ref: hijax.TransformedRef,  # [P]
    out_alias_ref: hijax.TransformedRef,  # [ep * batch, ...]
    *,
    sync_spec: tensor_spec.PhasedSyncSpec,
) -> None:
  """Awaits single-phase receive completion on TensorCore."""
  del out_alias_ref
  phased_sync_lib.wait_phase(
      out_hbm_ref,
      recv_sems_ref,
      remote_sems_ref,
      0,
      sync_spec=sync_spec,
      unsafe_no_write_effect=False,
  )


def finish_activation(
    x_data: jax.Array,  # [batch, ...]
    out: jax.Array,  # [ep * batch, ...]
    send_sem: jax.Array,  # [] DMA
    recv_sem: jax.Array,  # [P] DMA
    remote_sem: jax.Array,  # [P]
    send_count_sem: jax.Array,  # []
    *,
    sender_mesh: plsc.ScalarSubcoreMesh | plsc.VectorSubcoreMesh,
    cfg: config_lib.All2AllConfig,
) -> arg.ActivationWrapper[jax.Array]:
  """Awaits outgoing sends and returns a self-contained or phased wrapper."""
  # Step 1: Drain outgoing sends on the sender mesh.
  send_sem_ref, send_count_sem_ref = jax.tree.map(
      lambda s: jax.new_ref(s, memory_space=pltpu.SEMAPHORE @ sender_mesh),
      (send_sem, send_count_sem),
  )
  suffix = "wait_send" if cfg.return_phased_sync else "wait"
  pl.kernel(
      _wait_send_kernel,
      mesh=sender_mesh,
      compiler_params=pltpu.CompilerParams(
          has_side_effects=pltpu.SideEffectType.SIDE_EFFECTING,
      ),
      cost_estimate=cfg.wait_send_cost_estimate,
      name=f"{cfg.kernel_name}_{suffix}",
      metadata=cfg.kernel_metadata,
  )(x_data, send_sem_ref, send_count_sem_ref)

  # Step 2: Return phased sync handles, or drain receives on TensorCore.
  if cfg.return_phased_sync:
    phased_sync = arg.PhasedActivationSync(
        recv_sems=recv_sem, remote_sems=remote_sem, spec=cfg.sync_spec
    )
  else:
    phased_sync = None
    # TODO: Switch back to pl.kernel once memory coloring is fixed.
    out = pl.pallas_call(
        functools.partial(_wait_recv_kernel, sync_spec=cfg.sync_spec),
        out_shape=pltpu.HBM(out.shape, out.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
            pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        input_output_aliases={0: 0},
        compiler_params=pltpu.CompilerParams(
            has_side_effects=pltpu.SideEffectType.SIDE_EFFECTING,
        ),
        name=f"{cfg.kernel_name}_wait_recv",
        metadata=cfg.kernel_metadata,
    )(out, recv_sem, remote_sem)
  return arg.ActivationWrapper(
      data=out, scale=None, spec=cfg.spec.out_spec, phased_sync=phased_sync
  )
