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
  def all_pairs_lanes(self) -> int:
    """Lane width of the TensorCore all-pairs VREG kernels."""
    return 128

  @property
  def all_pairs_sublanes(self) -> int:
    """Sublane height of one `(8, 128)` all-pairs VREG block."""
    return 8

  @property
  def all_pairs_page_elems(self) -> int:
    """Element count of one `(8, 128)` all-pairs VREG block."""
    return self.all_pairs_sublanes * self.all_pairs_lanes

  @property
  def all_pairs_lane_bits(self) -> int:
    """Returns `log2(all_pairs_lanes)` for packing row/lane indices."""
    return self.all_pairs_lanes.bit_length() - 1

  @property
  def all_pairs_use_single_row(self) -> bool:
    """Whether `ALL_PAIRS` fits in the single-row 128-lane kernel."""
    return self.spec.num_rows <= self.all_pairs_lanes

  @property
  def all_pairs_active_rows(self) -> int:
    """Number of 128-lane rows containing valid keys."""
    return max(1, pl.cdiv(self.spec.num_rows, self.all_pairs_lanes))

  @property
  def all_pairs_num_blocks(self) -> int:
    """Number of `(8, 128)` blocks for multi-block all-pairs sort."""
    return pl.cdiv(self.all_pairs_active_rows, self.all_pairs_sublanes)

  @property
  def all_pairs_num_half_blocks(self) -> int:
    """Number of 4-sublane (512-element) destination half-blocks."""
    return pl.cdiv(self.all_pairs_active_rows, self.all_pairs_sublanes // 2)

  @property
  def all_pairs_num_full_blocks(self) -> int:
    """Number of `(8, 128)` blocks receiving both lo and hi half-blocks."""
    return self.all_pairs_num_half_blocks // 2

  @property
  def all_pairs_has_trailing_half_block(self) -> bool:
    """Whether the final destination block only uses its low 4 sublanes."""
    return bool(self.all_pairs_num_half_blocks & 1)

  @property
  def all_pairs_fills_all_blocks(self) -> bool:
    """Whether active rows completely fill `all_pairs_num_blocks` blocks."""
    return (
        self.all_pairs_active_rows
        == self.all_pairs_num_blocks * self.all_pairs_sublanes
    )

  @property
  def all_pairs_single_page(self) -> bool:
    """Whether multi-block `ALL_PAIRS` spans exactly one `(8, 128)` page."""
    return self.all_pairs_num_blocks == 1

  @property
  def all_pairs_padded_rows(self) -> int:
    """Padded element count for all-pairs sort."""
    if self.all_pairs_use_single_row:
      return self.all_pairs_lanes
    return self.all_pairs_num_blocks * self.all_pairs_page_elems

  @property
  def all_pairs_pos_bits(self) -> int:
    """Bit width representing every padded position index."""
    return (self.all_pairs_padded_rows - 1).bit_length()

  @property
  def all_pairs_needs_pad(self) -> bool:
    """Whether `ALL_PAIRS` must right-pad keys to `all_pairs_padded_rows`."""
    return self.spec.num_rows < self.all_pairs_padded_rows

  @property
  def all_pairs_can_pack(self) -> bool:
    """Whether `(key << pos_bits) | pos` fits strictly below `2^31 - 1`."""
    return self.spec.can_pack_key_pos(self.all_pairs_padded_rows)

  @property
  def all_pairs_pad_key(self) -> int:
    """Sentinel padding key appended past `num_rows`."""
    return self.spec.num_experts + 1 if self.all_pairs_can_pack else 0x7FFFFFFF

  @property
  def all_pairs_emit_row_group_in_kernel(self) -> bool:
    """Whether multi-block `ALL_PAIRS` emits `row_group` inside the kernel."""
    return self.spec.need_row_group and self.all_pairs_can_pack

  @property
  def all_pairs_gather_row_group_after_kernel(self) -> bool:
    """Whether multi-block `ALL_PAIRS` gathers `row_group` outside the kernel."""
    return self.spec.need_row_group and not self.all_pairs_can_pack

  @property
  def fuse_histogram(self) -> bool:
    """Whether the expert histogram is fused into the sort kernel."""
    return (
        self.plan.histogram_backend
        == plan_lib.RoutingHistogramBackend.FUSED_MXU
    )

  @property
  def fused_hist_sublanes(self) -> int:
    """Sublane height of the fused `(sublanes, 128)` MXU histogram tile."""
    return plan_lib.fused_mxu_max_experts(self.tpu_info) // self.all_pairs_lanes

  @property
  def fused_hist_tile_factor(self) -> int:
    """Vertical replication factor from 8 sublanes to the histogram tile."""
    return self.fused_hist_sublanes // self.all_pairs_sublanes

  @property
  def fused_hist_needs_tile(self) -> bool:
    """Whether an 8-sublane row must be tiled to match `fused_hist_sublanes`."""
    return self.fused_hist_tile_factor > 1
