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
"""Resolved static configuration of the output_reduce kernel.

Config is the single source of truth that the kernel reads. It assembles the
problem shapes and the resolved plan without applying tuning heuristics.
"""

import dataclasses
import json
from typing import Self

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.combine import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class Config:
  """Static configuration for the output_reduce kernel."""

  spec: spec_lib.OutputReduceSpec
  plan: plan_lib.ResolvedOutputReducePlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo

  @property
  def num_batches(self) -> int:
    return pl.cdiv(self.spec.num_tokens, self.plan.tokens_per_batch)

  @property
  def in_packing(self) -> int:
    return layout_util.get_packing(self.spec.in_dtype)

  @property
  def acc_packing(self) -> int:
    return layout_util.get_packing(self.plan.acc_dtype)

  @property
  def pack_acc_pairs(self) -> bool:
    """Whether to pack two identical `acc_dtype` scalars per 32-bit word."""
    assert self.acc_packing in (1, 2)
    return self.acc_packing == 2

  @property
  def smem_weights_dtype(self) -> jnp.dtype:
    """Dtype kept in SMEM: native for bf16/f32, else `acc_dtype`."""
    if self.spec.weights_dtype in (jnp.bfloat16.dtype, jnp.float32.dtype):
      return self.spec.weights_dtype
    return self.plan.acc_dtype

  @property
  def num_quant_blocks(self) -> int:
    return self.spec.rows.num_scale_chunks

  @property
  def quant_block_in_chunks(self) -> int:
    assert self.spec.is_quantized
    return self.spec.rows.num_logical_chunks // self.num_quant_blocks

  @property
  def quant_block_acc_chunks(self) -> int:
    assert self.spec.is_quantized
    return self.acc_chunks // self.num_quant_blocks

  @property
  def acc_chunks(self) -> int:
    # Unpacking physical input chunks yields `padded_col_size` elements, so size
    # the accumulator to match until `load_compact_to_large` slices it back.
    return layout_util.to_compact_shape(
        (1, self.spec.rows.padded_col_size),
        self.plan.acc_dtype,
        lanes=self.lanes,
    )[1]

  @property
  def lanes(self) -> int:
    return self.tpu_info.num_lanes

  @classmethod
  def create(
      cls,
      *,
      spec: spec_lib.OutputReduceSpec,
      plan: plan_lib.ResolvedOutputReducePlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Assembles the config from the spec and the resolved plan."""
    return cls(spec=spec, plan=plan, tpu_info=tpu_info)

  def __post_init__(self) -> None:
    if self.plan.smem_weights and self.num_batches != 1:
      raise ValueError(
          "smem_weights=True requires a single batch"
          f" (got num_batches={self.num_batches})."
      )
    if self.smem_allocation > self.smem_threshold:
      raise ValueError(
          f"output_reduce SMEM allocation of {self.smem_allocation} bytes is"
          f" over the budget of {self.smem_threshold} bytes. Reduce topk."
      )

  @property
  def vmem_allocation(self) -> int:
    """Bytes of VMEM scratch the kernel allocates."""
    return self.plan.tokens_per_batch * plan_lib.vmem_bytes_per_token(
        self.spec,
        acc_dtype=self.plan.acc_dtype,
        num_input_buffers=self.plan.num_input_buffers,
        tpu_info=self.tpu_info,
    )

  @property
  def pad_tokens(self) -> int:
    return self.num_batches * self.plan.tokens_per_batch - self.spec.num_tokens

  @property
  def stride(self) -> int:
    return layout_util.to_bank_conflict_aware_stride(
        self.acc_chunks,
        bank_size=self.tpu_info.num_vmem_banks,
        num_steps=self.tpu_info.num_sublanes,
    )

  @property
  def num_topk_weights_buffers(self) -> int:
    # `num_input_buffers` batches [b .. b + num_input_buffers - 1] hold live
    # top-k weights in SMEM while 1 extra buffer prefetches the weights of
    # batch b + num_input_buffers from HBM.
    return self.plan.num_input_buffers + 1

  @property
  def topk_weights_record_size(self) -> int:
    return plan_lib.topk_weights_record_size(self.spec.topk)

  @property
  def topk_weights_size(self) -> int:
    return plan_lib.hbm_topk_weights_batch_words(
        self.plan.tokens_per_batch, self.spec.topk, lanes=self.lanes
    )

  @property
  def topk_weights_pad(self) -> int:
    words = self.plan.tokens_per_batch * self.topk_weights_record_size
    return self.topk_weights_size - words

  @property
  def smem_threshold(self) -> int:
    # The ring buffer makes `smem_allocation` independent of `num_batches`, so
    # this only trips for very large `topk` or explicit `smem_weights=True`.
    return self.tpu_info.smem_budget_bytes

  @property
  def smem_allocation(self) -> int:
    return plan_lib.smem_bytes(
        num_tokens=self.spec.num_tokens,
        topk=self.spec.topk,
        has_topk_indices=self.spec.has_topk_indices,
        tokens_per_batch=self.plan.tokens_per_batch,
        num_input_buffers=self.plan.num_input_buffers,
        smem_weights=self.plan.smem_weights,
        tpu_info=self.tpu_info,
    )

  @property
  def kernel_name(self) -> str:
    spec = self.spec
    return (
        f"output_reduce-t_{spec.num_tokens}_k_{spec.topk}-h_{spec.hidden_size}"
    )

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""

    def to_json(obj: object) -> object:
      if isinstance(obj, extended_tpu_info.ExtendedTpuInfo):
        return str(obj.chip_version)
      if dataclasses.is_dataclass(obj):
        return vars(obj)
      return str(obj)

    return {"xprof_metadata": json.dumps(self, default=to_json)}

  def scratch_types(self) -> dict[str, pl.MemoryRef]:
    """Scratch buffers of `kernel._kernel`, keyed by its parameter names."""
    topk_weights_words = (
        self.spec.num_tokens * self.topk_weights_record_size
        if self.plan.smem_weights
        else self.num_topk_weights_buffers * self.topk_weights_size
    )
    scratch: dict[str, pl.MemoryRef] = dict(
        input_buffer=pltpu.VMEM(
            (
                self.plan.num_input_buffers,
                self.plan.tokens_per_batch,
                self.spec.topk,
                self.spec.chunks,
                self.in_packing,
                self.lanes,
            ),
            self.spec.in_dtype,
        ),
        out_buffer=pltpu.VMEM(
            (
                self.plan.num_input_buffers,
                self.plan.tokens_per_batch,
                self.spec.hidden_size,
            ),
            self.spec.out_dtype,
        ),
        relayout_buffer=pltpu.VMEM(
            (
                self.plan.tokens_per_batch,
                self.stride,
                self.acc_packing,
                self.lanes,
            ),
            self.plan.acc_dtype,
        ),
        topk_weights_smem=pltpu.SMEM((topk_weights_words,), jnp.int32),
        num_rows_fetched_smem=pltpu.SMEM(
            (self.plan.num_input_buffers,), jnp.int32
        ),
        input_sems=pltpu.SemaphoreType.DMA((self.plan.num_input_buffers,)),
        out_sems=pltpu.SemaphoreType.DMA((self.plan.num_input_buffers,)),
    )
    if not self.plan.smem_weights:
      scratch["topk_weights_sems"] = pltpu.SemaphoreType.DMA((
          self.num_topk_weights_buffers,
      ))
    return scratch
