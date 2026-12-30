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
"""SMEM page_indices windowing and Context Parallel (CP) page ownership."""

import dataclasses
from typing import Any, Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs


@dataclasses.dataclass(frozen=True)
class PageOwnership:
  """Plain-data page striping rule mapping logical pages to local HBM slots."""

  group_size: int = 1
  rank: Any = 0

  @property
  def is_striped(self) -> bool:
    return self.group_size > 1 or not isinstance(self.rank, int)

  def local_page(self, logical_page: Any) -> Any:
    """Maps a logical sequence page index to this rank's local page slot."""
    if self.group_size == 1:
      return logical_page
    return logical_page // self.group_size

  def owns(self, logical_page: Any) -> Any:
    """Returns whether `logical_page` resides in this rank's local KV cache."""
    if not self.is_striped and self.rank == 0:
      return True
    return (logical_page % self.group_size) == self.rank

  def max_logical_pages(self, pages_per_seq: int) -> int:
    """Returns the total logical page capacity across the CP group."""
    return pages_per_seq * self.group_size


def _page_slot(step: Any, cfgs: configs.RpaConfigs) -> Any:
  """Returns the page buffer slot holding the page windows of `step`."""
  slots = cfgs.page_buffer_slots
  assert slots & (slots - 1) == 0, slots
  return step & (slots - 1)


def _local_page(
    logical_page: Any, ownership: PageOwnership, cfgs: configs.RpaConfigs
) -> Any:
  """Maps `logical_page` to its clamped slot in the sequence's page row."""
  return jnp.minimum(
      ownership.local_page(logical_page), cfgs.serve.pages_per_seq - 1
  )


@dataclasses.dataclass(frozen=True)
class PageWindow:
  """Planner-side addresses of the page window of one `(step, lane)` tile."""

  src_hbm: Any
  smem_base: Any
  ownership: PageOwnership
  cfgs: configs.RpaConfigs

  @classmethod
  def create(
      cls,
      *,
      step: Any,
      lane: Any,
      row_start: Any,
      first_logical_page: Any,
      ownership: PageOwnership,
      cfgs: configs.RpaConfigs,
  ) -> Self:
    num_lanes = cfgs.layout.num_lanes
    assert num_lanes & (num_lanes - 1) == 0, num_lanes
    window_len = cfgs.page_window_len
    first = row_start + _local_page(first_logical_page, ownership, cfgs)

    src_hbm = jnp.minimum(
        first & -num_lanes, cfgs.padded_num_page_indices - window_len
    )
    window_base = (_page_slot(step, cfgs) * cfgs.batch_size + lane) * window_len
    return cls(
        src_hbm=src_hbm,
        smem_base=window_base + row_start - src_hbm,
        ownership=ownership,
        cfgs=cfgs,
    )

  @property
  def max_logical_page(self) -> int:
    """Maximum valid logical page index across the CP group."""
    return self.ownership.max_logical_pages(self.cfgs.serve.pages_per_seq) - 1

  def smem_idx(self, logical_page: Any) -> Any:
    """Returns the SMEM index where `logical_page`'s physical page ID lands."""
    return self.smem_base + _local_page(logical_page, self.ownership, self.cfgs)

  def smem_idx_unclamped(self, logical_page: Any) -> Any:
    """Like `smem_idx` without clamping; caller ensures in-bounds."""
    return self.smem_base + self.ownership.local_page(logical_page)

  def owns(self, logical_page: Any) -> Any:
    """Returns whether this rank owns `logical_page`."""
    return self.ownership.owns(logical_page)


@dataclasses.dataclass(frozen=True)
class PageIndexBuffer:
  """Attention-kernel SMEM buffer of page windows fetched from `page_indices`.

  Attributes:
    hbm_ref: HBM `page_indices`, `padded_num_page_indices` entries long.
    smem_ref: SMEM buffer of `page_buffer_size` entries.
    sem_ref: DMA semaphores, one per slot.
    schedule_ref: Schedule whose `dma_page` table holds the window sources.
    cfgs: Configuration of the kernel.
    prefetch_sem_ref: DMA semaphore of the page window DMAs that
      `schedule.smem_prefetch_start` issued for the first
      `page_prefetch_steps` steps, or `None` if there is no prefetch.
    prefetched: Whether those steps of this schedule chunk were prefetched.
  """

  hbm_ref: Any
  smem_ref: Any
  sem_ref: Any
  schedule_ref: Any
  cfgs: configs.RpaConfigs
  prefetch_sem_ref: Any = None
  prefetched: Any = False

  @staticmethod
  def scratch_shapes(cfgs: configs.RpaConfigs) -> tuple[Any, Any]:
    """Returns `(page_buffer_smem, page_buffer_dma_sems)` scratch shapes."""
    return (
        pltpu.SMEM((cfgs.page_buffer_size,), jnp.int32),
        pltpu.SemaphoreType.DMA((cfgs.page_buffer_slots,)),
    )

  @property
  def _slot_len(self) -> int:
    """SMEM entries fetched per step."""
    return self.cfgs.batch_size * self.cfgs.page_window_len

  def copy_in(self, step: Any, total_steps: Any) -> None:
    """Starts the page window DMAs of `step`."""
    num_lanes = self.cfgs.layout.num_lanes
    window_len = self.cfgs.page_window_len
    block_idx = jnp.where(step < total_steps, step, 0)
    slot = _page_slot(step, self.cfgs)
    slot_base = slot * self._slot_len
    for b in range(self.cfgs.batch_size):
      src = self.schedule_ref.dma_page[block_idx, b].src_hbm
      dst = jnp.asarray(slot_base + b * window_len)
      pltpu.make_async_copy(
          self.hbm_ref.at[pl.ds(pl.multiple_of(src, num_lanes), window_len)],
          self.smem_ref.at[pl.ds(pl.multiple_of(dst, num_lanes), window_len)],
          self.sem_ref.at[slot],
      ).start()

  def wait_in(self, step: Any) -> None:
    """Waits for the page window DMAs of `step` to land in SMEM."""
    win = self.smem_ref.at[pl.ds(0, self._slot_len)]
    pltpu.make_async_copy(
        win, win, self.sem_ref.at[_page_slot(step, self.cfgs)]
    ).wait()

  def copy_in_head(self, total_steps: Any) -> None:
    """Starts the page window DMAs of the head steps unless prefetched."""

    def _copy_in():
      for step in range(self.cfgs.page_prefetch_steps):
        self.copy_in(step, total_steps)

    if self.prefetch_sem_ref is None:
      _copy_in()
    else:
      pl.when(jnp.logical_not(self.prefetched))(_copy_in)

  def wait_in_head(self, step: int) -> None:
    """Waits for the page windows of head step `step` to land in SMEM."""
    assert 0 <= step < self.cfgs.page_prefetch_steps
    if self.prefetch_sem_ref is None:
      self.wait_in(step)
      return
    if step == 0:
      @pl.when(self.prefetched)
      def _():
        head_len = self.cfgs.page_prefetch_steps * self._slot_len
        win = self.smem_ref.at[pl.ds(0, head_len)]
        pltpu.make_async_copy(win, win, self.prefetch_sem_ref).wait()

    @pl.when(jnp.logical_not(self.prefetched))
    def _():
      self.wait_in(step)

  def phys_page(self, smem_idx: Any) -> jax.Array:
    """Reads the physical page ID the planner addressed by `smem_idx`."""
    return self.smem_ref[smem_idx]
