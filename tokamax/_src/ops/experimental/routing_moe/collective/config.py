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
"""Resolved static configuration of the MoE input collective.

Config is the single source of truth that the kernel reads. It assembles the
problem spec and the resolved plan without applying tuning heuristics.
"""

import dataclasses
import json
import math
from typing import Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.collective import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


def serialize_kernel_metadata(obj: object) -> dict[str, str]:
  """Returns the JSON-serialized XProf metadata dict for a config object."""

  def _to_json(val: object) -> object:
    if isinstance(val, extended_tpu_info.ExtendedTpuInfo):
      return str(val.chip_version)
    if dataclasses.is_dataclass(val):
      return vars(val)
    return str(val)

  return {"xprof_metadata": json.dumps(obj, default=_to_json)}


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class InputCollectiveConfig:
  """Mode-independent coordinator config for the MoE input collective.

  Attributes:
    spec: Validated problem specification for this collective.
    plan: Resolved execution mode (XLA_ALL_GATHER, SC_ALL2ALL, or CAE_ALL2ALL).
    tpu_info: Target TPU hardware info.
    all2all_collective_id: Barrier collective ID for activation all-to-all.
    tc_collective_id: Barrier collective ID for TensorCore routing all-gather.
  """

  spec: spec_lib.InputCollectiveSpec
  plan: plan_lib.ResolvedInputCollectivePlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo
  all2all_collective_id: int
  tc_collective_id: int

  def __post_init__(self) -> None:
    if self.all2all_collective_id == self.tc_collective_id:
      raise ValueError(
          "all2all_collective_id and tc_collective_id must be distinct, both"
          f" got {self.all2all_collective_id}."
      )

  @classmethod
  def create(
      cls,
      *,
      spec: spec_lib.InputCollectiveSpec,
      plan: plan_lib.ResolvedInputCollectivePlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Assembles the config from the spec, resolved plan, and TPU info."""
    return cls(
        spec=spec,
        plan=plan,
        tpu_info=tpu_info,
        # TODO: Make this configurable to avoid potential id conflict.
        all2all_collective_id=1,
        tc_collective_id=2,
    )

  def vmem_budget_words(self, capacity_bytes: int) -> int:
    """Returns the 32-bit VMEM word budget for a per-vec-subcore capacity."""
    fraction = self.plan.vmem_usage_fraction
    if fraction is None:
      raise ValueError(
          "vmem_budget_words requires vmem_usage_fraction to be set."
      )
    return int(fraction * capacity_bytes) // self.tpu_info.word_bytes

  @property
  def skip_collective(self) -> bool:
    """Whether to skip the collective because only one shard participates."""
    return self.spec.num_reduction_shards == 1

  @property
  def tc_allgather_dma_size(self) -> int:
    """Flattened DMA element count per shard for TensorCore all-gather."""
    # Workaround for XLA refusing to pin data to HBM when data is effectively a
    # scalar (i.e., 1 element).
    return max(self.spec.batch_size * self.spec.topk, 2)

  @property
  def tc_allgather_kernel_name(self) -> str:
    """Name prefix for TensorCore routing all-gather Pallas custom calls."""
    return (
        f"tc_all_gather_b{self.spec.batch_size}_c{self.spec.topk}"
        f"_n{self.spec.num_reduction_shards}"
    )

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""
    return serialize_kernel_metadata(self)

  @property
  def xla_allgather_scheduler_metadata(self) -> dict[str, str]:
    """XLA scheduler attributes for the XLA activation all-gather."""
    return {
        "scheduler_hint": "force_delay_async",
        "scheduler_delay_priority": "3",
    }

  @property
  def tc_allgather_start_metadata(self) -> dict[str, str]:
    """XLA scheduler attributes for the TensorCore routing all-gather push."""
    return {
        "async_type": "collective-start",
        "scheduler_hint": "force_delay_async",
        "scheduler_delay_priority": "2",
    }

  @property
  def tc_allgather_done_metadata(self) -> dict[str, str]:
    """XLA scheduler attributes for the TensorCore routing all-gather wait."""
    return {"async_type": "collective-done"}

  @property
  def all2all_push_metadata(self) -> dict[str, str]:
    """XLA scheduler attributes for the SC/CAE activation all-to-all push."""
    return {
        "scheduler_hint": "force_delay_async",
        "scheduler_delay_priority": "1",
    }


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class All2AllTileLayout:
  """Shared single-phase tile and worklist geometry for SC and CAE.

  Attributes:
    batch_size: Shard-local input rows before partitioning across subcores.
    topk: Routed experts selected per token.
    ep_size: Number of expert-parallel shards.
    num_phases: Number of ordered synchronization phases.
    num_vec_subcores: Total parallel vector subcores across the chip.
    vec_lanes: Hardware SIMD width in 32-bit lanes.
    rows_per_tile: Rows per single-subcore tile (<= rows_per_vec_subcore).
  """

  batch_size: int
  topk: int
  ep_size: int
  num_phases: int
  num_vec_subcores: int
  vec_lanes: int
  rows_per_tile: int

  def __post_init__(self) -> None:
    if self.batch_size <= 0:
      raise ValueError(f"batch_size ({self.batch_size}) must be positive.")

  @property
  def rows_per_vec_subcore(self) -> int:
    """Local batch rows assigned to each vector subcore."""
    return pl.cdiv(self.batch_size, self.num_vec_subcores)

  @property
  def tiles_per_vec_subcore(self) -> int:
    """Number of row tiles covering rows_per_vec_subcore."""
    return pl.cdiv(self.rows_per_vec_subcore, self.rows_per_tile)

  @property
  def vregs_per_tile(self) -> int:
    """Vector-register slices covering rows_per_tile."""
    return pl.cdiv(self.rows_per_tile, self.vec_lanes)

  @property
  def routing_elems_per_tile(self) -> int:
    """32-bit packed routing elements stored per tile."""
    return self.vregs_per_tile * self.topk * self.vec_lanes

  @property
  def padded_work_size(self) -> int:
    """Aligned 32-bit single-phase worklist capacity per tile."""
    max_num_dst = max(1, min(self.topk, self.ep_size))
    return pl.align_to(
        self.rows_per_tile * max_num_dst + self.vec_lanes, self.vec_lanes
    )

  @property
  def total_steps(self) -> int:
    """Total (phase, tile) steps executed across all phases."""
    return self.num_phases * self.tiles_per_vec_subcore

  @classmethod
  def create(
      cls,
      *,
      batch_size: int,
      topk: int,
      ep_size: int,
      num_phases: int,
      num_vec_subcores: int,
      vec_lanes: int,
      max_vmem_words: int,
      max_tile_rows: int,
      max_work_words: int | None = None,
  ) -> Self:
    """Computes single-phase per-vec-subcore tile geometry."""
    rows_per_vec_subcore = pl.cdiv(batch_size, num_vec_subcores)
    max_num_dst = max(1, min(topk, ep_size))
    work_budget = (
        max_vmem_words
        if max_work_words is None
        else min(max_vmem_words, max_work_words)
    )

    # Prefer whole-VREG row counts so per-tile padding stays zero when possible.
    max_vregs_vmem = (max_vmem_words // vec_lanes - 1) // (topk + max_num_dst)
    max_vregs_work = (work_budget // vec_lanes - 1) // max_num_dst
    max_vregs = min(max_vregs_vmem, max_vregs_work, max_tile_rows // vec_lanes)
    if max_vregs >= 1:
      row_cap = max_vregs * vec_lanes
    else:
      rem_vmem = max_vmem_words - topk * vec_lanes
      eff_work_cap = (min(work_budget, rem_vmem) // vec_lanes) * vec_lanes
      row_cap = min(max_tile_rows, (eff_work_cap - vec_lanes) // max_num_dst)
      if row_cap < 1:
        raise ValueError(
            "Vector-subcore VMEM or worklist budget cannot fit even one routing"
            f" row (max_vmem_words={max_vmem_words},"
            f" work_budget={work_budget})."
        )

    rows_per_tile = min(rows_per_vec_subcore, row_cap)
    return cls(
        batch_size=batch_size,
        topk=topk,
        ep_size=ep_size,
        num_phases=num_phases,
        num_vec_subcores=num_vec_subcores,
        vec_lanes=vec_lanes,
        rows_per_tile=rows_per_tile,
    )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class All2AllConfig:
  """Shared all-to-all config consumed by SC, CAE, and all2all_util.

  Attributes:
    spec: Validated problem specification for this collective.
    tpu_info: Target TPU hardware info.
    num_local_experts: Experts resident on each EP shard.
    remote_axis: Single EP mesh axis name.
    collective_id: Barrier collective ID for activation all-to-all.
    return_phased_sync: Whether callers await per-phase receive semaphores.
    sync_spec: Static TC receive semaphore bitpacking and phase metadata.
    tile: Single-phase tile geometry across vector subcores.
    kernel_prefix: Name prefix for Pallas custom calls (e.g. sc_all2all).
    push_metadata_items: Hashable XLA scheduler attributes for the push kernel.
  """

  spec: spec_lib.InputCollectiveSpec
  tpu_info: extended_tpu_info.ExtendedTpuInfo
  num_local_experts: int
  remote_axis: str
  collective_id: int
  return_phased_sync: bool
  sync_spec: tensor_spec.PhasedSyncSpec
  tile: All2AllTileLayout
  kernel_prefix: str
  push_metadata_items: tuple[tuple[str, str], ...]

  def __post_init__(self) -> None:
    if self.tpu_info.num_cores != 1:
      raise ValueError(
          "Async all-to-all requires single-core TensorCore, got"
          f" num_cores={self.tpu_info.num_cores}."
      )
    if self.sync_spec.num_phases > self.num_local_experts:
      raise ValueError(
          f"num_phases ({self.sync_spec.num_phases}) must not exceed"
          f" num_local_experts ({self.num_local_experts})."
      )
    max_recv_rows = self.spec.ep_size * self.spec.batch_size
    max_capacity = 1 << self.sync_spec.remote_sem_shift
    if max_recv_rows >= max_capacity:
      raise ValueError(
          f"{self.kernel_prefix} max TC received rows ({max_recv_rows})"
          f" exceeds bitpacked semaphore capacity ({max_capacity})."
      )
    if self.spec.ep_size > self.work_item_index_limit:
      raise ValueError(
          f"{self.kernel_prefix} ep_size ({self.spec.ep_size}) exceeds"
          f" work-item index limit {self.work_item_index_limit}."
      )

  @classmethod
  def create(
      cls,
      base: InputCollectiveConfig,
      *,
      kernel_prefix: str,
      num_senders_per_chip: int,
      num_vec_subcores_per_chip: int,
      vec_lanes: int,
      max_vmem_words: int,
      sent_counts_smem_budget_words: int,
      max_work_words: int | None = None,
  ) -> Self:
    """Builds and validates a shared all-to-all config from backend inputs."""
    mode = base.plan.mode
    if mode == plan_lib.InputCollectiveMode.XLA_ALL_GATHER:
      raise ValueError(
          f"All2AllConfig requires an all-to-all mode, got {mode}."
      )
    if (num_local_experts := base.spec.num_local_experts) is None:
      raise ValueError("num_local_experts is not set on InputCollectiveSpec.")
    if len(base.spec.ep_axis) != 1:
      # TODO: Support for tuple & multi-axis.
      raise ValueError(
          f"{mode.name} requires a single ep_axis, got {base.spec.ep_axis}."
      )
    if base.spec.ep_size > sent_counts_smem_budget_words:
      raise ValueError(
          f"{mode.name} SMEM allocation ({base.spec.ep_size} words)"
          f" exceeds budget ({sent_counts_smem_budget_words} words)."
      )
    num_phases = 1 if base.plan.num_phases is None else base.plan.num_phases
    num_senders = base.spec.ep_size * num_senders_per_chip
    sync_spec = tensor_spec.PhasedSyncSpec(
        num_phases=num_phases,
        experts_per_phase=pl.cdiv(num_local_experts, num_phases),
        num_senders=num_senders,
        remote_sem_shift=31 - num_senders.bit_length(),
    )
    tile = All2AllTileLayout.create(
        batch_size=base.spec.batch_size,
        topk=base.spec.topk,
        ep_size=base.spec.ep_size,
        num_phases=num_phases,
        num_vec_subcores=num_vec_subcores_per_chip,
        vec_lanes=vec_lanes,
        max_vmem_words=max_vmem_words,
        max_tile_rows=1 << 16,
        max_work_words=max_work_words,
    )
    return cls(
        spec=base.spec,
        tpu_info=base.tpu_info,
        num_local_experts=num_local_experts,
        remote_axis=base.spec.ep_axis[0],
        collective_id=base.all2all_collective_id,
        return_phased_sync=base.plan.num_phases is not None,
        sync_spec=sync_spec,
        tile=tile,
        kernel_prefix=kernel_prefix,
        push_metadata_items=tuple(base.all2all_push_metadata.items()),
    )

  @property
  def num_senders_per_chip(self) -> int:
    """Parallel units per chip issuing RDMA and signaling peer semaphores."""
    return self.sync_spec.num_senders // self.spec.ep_size

  @property
  def work_item_index_limit(self) -> int:
    """Exclusive upper bound for each 16-bit index in a packed work item."""
    return 1 << 16

  @property
  def tc_mesh(self) -> pltpu.TensorCoreMesh:
    """Single-core TensorCore mesh owning collective receive semaphores."""
    return pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)

  @property
  def kernel_name(self) -> str:
    """Name prefix for SC or CAE activation all-to-all Pallas custom calls."""
    name = (
        f"{self.kernel_prefix}_b{self.spec.batch_size}_d{self.spec.x.col_size}"
        f"_ep{self.spec.ep_size}"
    )
    if self.return_phased_sync:
      name += f"_p{self.sync_spec.num_phases}"
    if self.spec.x.quant is not None:
      name += f"_q{self.spec.x.dtype}"
    return name

  @property
  def push_metadata(self) -> dict[str, str]:
    """XLA scheduler attributes for the activation all-to-all push kernel."""
    return dict(self.push_metadata_items)

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""
    return serialize_kernel_metadata(self)

  @property
  def _x_row_bytes(self) -> int:
    """Physical HBM bytes per compact activation row, including inline scale."""
    row_elems = math.prod(self.spec.x.physical_compact_shape[1:])
    return row_elems * jax.dtypes.itemsize_bits(self.spec.x.dtype) // 8

  def _expected_sent_and_remote_rows(self) -> tuple[int, int]:
    """Returns expected total and off-shard rows sent under uniform routing."""
    ep = self.spec.ep_size
    p_hit = 1.0 - ((ep - 1) / ep) ** self.spec.topk
    total = max(1, round(self.spec.batch_size * ep * p_hit))
    remote = max(1, round(self.spec.batch_size * (ep - 1) * p_hit))
    return total, remote

  @property
  def push_cost_estimate(self) -> pl.CostEstimate:
    """Cost estimate for push (scheduling, barrier, and DMA enqueue)."""
    total_rows, _ = self._expected_sent_and_remote_rows()
    word_bytes = self.tpu_info.word_bytes
    routing_elems = pl.align_to(
        self.spec.batch_size * self.spec.topk, self.tile.vec_lanes * 8
    )
    routing_bytes = routing_elems * word_bytes * self.sync_spec.num_phases
    worklist_bytes = total_rows * word_bytes
    # Account for inter-chip barrier and per-phase peer semaphore signals so
    # tiny batches do not collapse below XLA's 1-cycle default async latency.
    signal_bytes = self.spec.ep_size * (1 + self.sync_spec.num_phases) * 128
    return pl.CostEstimate(
        flops=(
            self.spec.batch_size * self.spec.topk * self.sync_spec.num_phases
        ),
        transcendentals=0,
        bytes_accessed=routing_bytes + worklist_bytes,
        remote_bytes_transferred=signal_bytes,
    )

  @property
  def wait_send_cost_estimate(self) -> pl.CostEstimate:
    """Cost estimate for draining outgoing activation remote DMAs."""
    total_rows, remote_rows = self._expected_sent_and_remote_rows()
    row_bytes = self._x_row_bytes
    return pl.CostEstimate(
        flops=0,
        transcendentals=0,
        bytes_accessed=total_rows * row_bytes,
        remote_bytes_transferred=remote_rows * row_bytes,
    )
