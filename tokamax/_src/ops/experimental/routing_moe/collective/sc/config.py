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
"""Static SCV-to-SCS layout configuration for SparseCore all-to-all."""

import dataclasses
from typing import Self

from jax.experimental.pallas import tpu_sc as plsc
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class ScAll2AllConfig:
  """Static SparseCore all-to-all config wrapping the shared all2all contract.

  Handoff buffers are flat 1D int32 arrays shared between VMEM_SHARED and SCS
  SMEM with logical axis S = num_subcores:
    - work_shared / work_smem: [S, padded_work_size], pushed by SCV per (p, t).
    - counts_shared / counts_smem: [S, vec_lanes], holding each count in lane 0.

  Attributes:
    all2all: Shared all-to-all configuration.
    dma_unroll_factor: Number of remote DMAs emitted per unrolled SCS iteration.
  """

  all2all: config_lib.All2AllConfig
  dma_unroll_factor: int

  def __post_init__(self) -> None:
    if self.dma_unroll_factor <= 0:
      raise ValueError(
          f"dma_unroll_factor ({self.dma_unroll_factor}) must be positive."
      )
    tpu_info = self.all2all.tpu_info
    if tpu_info.sparse_core is None:
      raise ValueError(
          f"SC_ALL2ALL requires SparseCore on {tpu_info.chip_version}."
      )

  @property
  def num_cores(self) -> int:
    """Number of SparseCore cores (SCS senders) per chip."""
    assert (sc := self.all2all.tpu_info.sparse_core) is not None
    return sc.num_cores

  @property
  def num_subcores(self) -> int:
    """Number of vector subcores (SCV) per SparseCore core."""
    assert (sc := self.all2all.tpu_info.sparse_core) is not None
    return sc.num_subcores

  @property
  def handoff_work_elems(self) -> int:
    """32-bit worklist words allocated in VMEM_SHARED and SCS SMEM per tile."""
    return self.num_subcores * self.all2all.tile.padded_work_size

  @property
  def handoff_counts_elems(self) -> int:
    """32-bit count words allocated in VMEM_SHARED and SCS SMEM per tile."""
    return self.num_subcores * self.all2all.tile.vec_lanes

  @property
  def core_axis_name(self) -> str:
    """SparseCore core mesh axis name shared by SCS and SCV."""
    return "sc_core"

  @property
  def subcore_axis_name(self) -> str:
    """SparseCore vector-subcore mesh axis name."""
    return "sc_subcore"

  @property
  def scalar_mesh(self) -> plsc.ScalarSubcoreMesh:
    """ScalarSubcore mesh issuing remote DMAs and signaling peers."""
    return plsc.ScalarSubcoreMesh(
        num_cores=self.num_cores, axis_name=self.core_axis_name
    )

  @property
  def vector_mesh(self) -> plsc.VectorSubcoreMesh:
    """VectorSubcore mesh scheduling tiles in parallel."""
    return plsc.VectorSubcoreMesh(
        core_axis_name=self.core_axis_name,
        subcore_axis_name=self.subcore_axis_name,
        num_cores=self.num_cores,
        num_subcores=self.num_subcores,
    )

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""
    return config_lib.serialize_kernel_metadata(self)

  @classmethod
  def create(cls, base: config_lib.InputCollectiveConfig) -> Self:
    """Builds the SparseCore all-to-all config from the coordinator config."""
    if base.plan.mode != plan_lib.InputCollectiveMode.SC_ALL2ALL:
      raise ValueError(
          f"ScAll2AllConfig requires SC_ALL2ALL, got {base.plan.mode}."
      )
    if (sc := base.tpu_info.sparse_core) is None:
      raise ValueError(
          f"SC_ALL2ALL requires SparseCore on {base.tpu_info.chip_version}."
      )

    num_cores = sc.num_cores
    num_subcores = sc.num_subcores
    vec_lanes = sc.num_lanes
    sent_counts_smem_budget_words = 1024
    counts_smem_budget_words = 1024
    work_smem_budget_words = 4096
    counts_smem_words = num_subcores * vec_lanes
    if counts_smem_words > counts_smem_budget_words:
      raise ValueError(
          f"Per-tile counts ({counts_smem_words} words) exceed SCS counts SMEM"
          f" budget ({counts_smem_budget_words} words)."
      )

    max_work_words = work_smem_budget_words // num_subcores
    # VMEM and VMEM_SHARED alias the same physical SRAM pool. Reserve one VREG
    # for the vector-subcore count buffer plus this subcore's slice of work and
    # counts in VMEM_SHARED.
    max_vmem_words = (
        base.vmem_budget_words(sc.vmem_capacity_bytes)
        - max_work_words
        - 2 * vec_lanes
    )
    all2all = config_lib.All2AllConfig.create(
        base,
        kernel_prefix="sc_all2all",
        num_senders_per_chip=num_cores,
        num_vec_subcores_per_chip=num_cores * num_subcores,
        vec_lanes=vec_lanes,
        max_vmem_words=max_vmem_words,
        max_work_words=max_work_words,
        sent_counts_smem_budget_words=sent_counts_smem_budget_words,
    )
    return cls(all2all=all2all, dma_unroll_factor=4)
