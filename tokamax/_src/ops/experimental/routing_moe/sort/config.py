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
"""Resolved static configuration of the routing_sort kernel."""

import dataclasses
from typing import Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def _merge_exchange_stages(
    num_tiles: int,
) -> tuple[tuple[int, int, int, int], ...]:
  """Returns `(p, d, r, num_pairs)` stages for Batcher's merge-exchange sort."""
  # Supports any `num_tiles >= 2`, including non-powers of two (Knuth TAOCP
  # Vol. 3, Section 5.2.2, Algorithm M).
  if num_tiles <= 1:
    return ()
  stages: list[tuple[int, int, int, int]] = []
  top_pow2 = 1 << ((num_tiles - 1).bit_length() - 1)
  p = top_pow2
  while p >= 1:
    q = top_pow2
    r = 0
    d = p
    while True:
      n_pairs = sum(1 for i in range(num_tiles - d) if (i & p) == r)
      if n_pairs > 0:
        stages.append((p, d, r, n_pairs))
      if q == p:
        break
      d = q - p
      q //= 2
      r = p
    p //= 2
  return tuple(stages)


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class RoutingSortConfig:
  """Compile-time static configuration of `routing_sort`."""

  spec: spec_lib.RoutingSortSpec
  plan: plan_lib.ResolvedRoutingSortPlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo | None

  @classmethod
  def create(
      cls,
      *,
      spec: spec_lib.RoutingSortSpec,
      plan: plan_lib.ResolvedRoutingSortPlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
  ) -> Self:
    """Assembles the config from `spec` and the resolved `plan`."""
    return cls(spec=spec, plan=plan, tpu_info=tpu_info)

  @property
  def tp_lanes(self) -> int:
    """Lane width of the TensorCore transpose-planar VREG kernels."""
    return 128

  @property
  def tp_sublanes(self) -> int:
    """Sublane height of one `(8, 128)` transpose-planar VREG block."""
    return 8

  @property
  def tp_lane_bits(self) -> int:
    """Returns `log2(tp_lanes)` for packing row/lane indices."""
    return self.tp_lanes.bit_length() - 1

  @property
  def tp_page_elems(self) -> int:
    """Element count of one `(8, 128)` VREG block."""
    return self.tp_sublanes * self.tp_lanes

  @property
  def tp_tile_rows(self) -> int:
    """Row count of one `(128, 128)` transpose-planar tile."""
    return 128

  @property
  def tp_tile_elems(self) -> int:
    """Element count of one `(128, 128)` transpose-planar tile."""
    return self.tp_tile_rows * self.tp_lanes

  @property
  def tp_pad_i32(self) -> int:
    """Sentinel value placed in padded tail lanes."""
    return 0x7FFFFFFF

  @property
  def tp_is_single_tile(self) -> bool:
    """Whether transpose-planar sort fits inside one `(128, 128)` tile."""
    return self.spec.num_rows <= self.tp_tile_elems

  @property
  def tp_active_blocks(self) -> int:
    """Active `(8, 128)` blocks for single-tile transpose-planar sort."""
    return max(1, pl.cdiv(self.spec.num_rows, self.tp_page_elems))

  @property
  def tp_num_merge_stages(self) -> int:
    """Merge stages (`0..4`) for single-tile transpose-planar sort."""
    return (self.tp_active_blocks - 1).bit_length()

  @property
  def tp_has_merge_stages(self) -> bool:
    """Whether single-tile sort needs at least one block merge stage."""
    return self.tp_num_merge_stages > 0

  @property
  def tp_single_tile_needs_pad(self) -> bool:
    """Whether single-tile sort must right-pad keys to full `(8, 128)` pages."""
    return self.spec.num_rows < self.tp_active_blocks * self.tp_page_elems

  @property
  def tp_single_tile_needs_tail_pad(self) -> bool:
    """Whether single-tile sort must pad sublane rows up to `tp_tile_rows`."""
    return self.tp_active_blocks * self.tp_sublanes < self.tp_tile_rows

  @property
  def tp_num_tiles(self) -> int:
    """Number of `(128, 128)` tiles for merge-exchange transpose-planar sort."""
    return pl.cdiv(self.spec.num_rows, self.tp_tile_elems)

  @property
  def tp_me_needs_pad(self) -> bool:
    """Whether merge-exchange sort must right-pad keys to full 16K tiles."""
    return self.spec.num_rows < self.tp_num_tiles * self.tp_tile_elems

  @property
  def tp_merge_exchange_stages(self) -> tuple[tuple[int, int, int, int], ...]:
    """Batcher odd-even merge-exchange stages for `tp_num_tiles` 16K tiles."""
    return _merge_exchange_stages(self.tp_num_tiles)

  @property
  def tp_untouched_last_stage_tiles(self) -> tuple[int, ...]:
    """Tile indices not touched by the final merge-exchange stage."""
    stages = self.tp_merge_exchange_stages
    if not stages:
      return ()
    p_val, d_val, r_val, n_pairs = stages[-1]
    shift = p_val.bit_length() - 1
    touched: set[int] = set()
    for idx in range(n_pairs):
      i0 = ((idx >> shift) << (shift + 1)) | r_val | (idx & (p_val - 1))
      touched.add(i0)
      touched.add(i0 + d_val)
    return tuple(sorted(set(range(self.tp_num_tiles)) - touched))
