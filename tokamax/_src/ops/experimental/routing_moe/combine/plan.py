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
"""Tunable parameters and heuristic planner of the output_reduce kernel.

`OutputReducePlan` exposes optional overrides where `None` delegates to the
heuristic planner, while `ResolvedOutputReducePlan` holds the concrete
parameters consumed by config construction and the kernel.
"""

import dataclasses
import math
from typing import Self

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class OutputReducePlan:
  """User-provided plan where None fields are determined by heuristic."""

  # Tokens reduced per batch. Must be a multiple of 16.
  tokens_per_batch: int | None = None
  # Input VMEM buffers (and matching output buffers): batch b is reduced from
  # buffer b % num_input_buffers while batch b + num_input_buffers - 1 is
  # fetched into its own buffer. Must be at least 2, since the kernel fetches
  # the next batch while it reduces the current one.
  num_input_buffers: int | None = None
  # Accumulator dtype of the weighted sum across a token's top-k picks:
  # bfloat16 or float32.
  acc_dtype: jax.typing.DTypeLike | None = None
  vmem_limit_bytes: int | None = None
  # Keep raw weights (and optional topk_indices) in SMEM and build per-token
  # records on the scalar core instead of running XLA prep and HBM streaming.
  # Only supported for single-batch shapes (`num_tokens <= tokens_per_batch`).
  smem_weights: bool | None = None
  # This field bounds the heuristic search and is omitted once resolved.
  # Fraction of the VMEM limit the scratch buffers may take. The rest is left
  # for what the compiler allocates on its own, such as vector register spills.
  vmem_usage_fraction: float | None = None


def topk_weights_record_size(topk: int) -> int:
  """Words per token record: `[k_lo, span, w[0..topk)]`."""
  return 2 + topk


def hbm_topk_weights_batch_words(
    tokens_per_batch: int, topk: int, *, lanes: int
) -> int:
  """Words per HBM-streamed batch of `TokenWeights` records, lane-padded."""
  words = tokens_per_batch * topk_weights_record_size(topk)
  return pl.cdiv(words, lanes) * lanes


def smem_bytes(
    *,
    num_tokens: int,
    topk: int,
    has_topk_indices: bool,
    tokens_per_batch: int,
    num_input_buffers: int,
    smem_weights: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Bytes of SMEM the kernel allocates for weight inputs and scratch."""
  lanes = tpu_info.num_lanes
  sublanes = tpu_info.num_sublanes
  if smem_weights:
    # Mosaic tiles 2D `[T, K]` SMEM operands to `(tile_rows, lanes)` (using
    # `sublanes` as a 4B upper bound on `tile_rows`) and rounds 1D SMEM buffers
    # up to `lanes` (512 B per granule).
    padded_2d = (
        pl.cdiv(num_tokens, sublanes)
        * sublanes
        * pl.cdiv(topk, lanes)
        * lanes
    )
    input_words = 2 * padded_2d + lanes if has_topk_indices else padded_2d
    topk_weights_words = (
        pl.cdiv(num_tokens * topk_weights_record_size(topk), lanes) * lanes
    )
  else:
    input_words = 0
    topk_weights_words = (num_input_buffers + 1) * hbm_topk_weights_batch_words(
        tokens_per_batch, topk, lanes=lanes
    )
  num_rows_fetched_words = pl.cdiv(num_input_buffers, lanes) * lanes
  # 4 bytes per 32-bit word.
  return (input_words + topk_weights_words + num_rows_fetched_words) * 4


def vmem_bytes_per_token(
    spec: spec_lib.OutputReduceSpec,
    *,
    acc_dtype: jnp.dtype,
    num_input_buffers: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Bytes of VMEM the kernel takes per token of a batch."""
  # Counts the VMEM scratch buffers (see `Config.scratch_types`) plus an
  # allowance for what the compiler spills while a batch is unpacked.
  lanes = tpu_info.num_lanes
  in_packing = layout_util.get_packing(spec.in_dtype)
  acc_packing = layout_util.get_packing(acc_dtype)
  in_chunk_bytes = in_packing * lanes * spec.in_dtype.itemsize
  acc_chunk_bytes = acc_packing * lanes * acc_dtype.itemsize
  acc_chunks = layout_util.to_compact_shape(
      (1, spec.rows.padded_col_size), acc_dtype, lanes=lanes
  )[1]
  stride = layout_util.to_bank_conflict_aware_stride(
      acc_chunks,
      bank_size=tpu_info.num_vmem_banks,
      num_steps=tpu_info.num_sublanes,
  )
  input_bytes = num_input_buffers * spec.topk * spec.chunks * in_chunk_bytes
  out_bytes = num_input_buffers * spec.hidden_size * spec.out_dtype.itemsize
  relayout_bytes = stride * acc_chunk_bytes
  # The compiler spills part of the batch to VMEM while it unpacks
  # relayout_buffer into the output buffer. One more accumulator row per
  # token matches what AOT compiles measure; it is not an exact bound.
  spill_bytes = spec.hidden_size * acc_dtype.itemsize
  return input_bytes + out_bytes + relayout_bytes + spill_bytes


def _resolve_acc_dtype(plan: OutputReducePlan) -> jnp.dtype:
  """Returns the accumulator dtype set on `plan`, or the bfloat16 default."""
  if plan.acc_dtype is None:
    return jnp.dtype(jnp.bfloat16)
  acc_dtype = jnp.dtype(plan.acc_dtype)
  if acc_dtype not in (jnp.bfloat16.dtype, jnp.float32.dtype):
    raise ValueError(f"acc_dtype must be bfloat16 or float32. Got {acc_dtype}.")
  return acc_dtype


def _resolve_tokens_per_batch(
    plan: OutputReducePlan, *, num_tokens: int, tile: int
) -> int:
  """Returns the batch size set on `plan`, or the default for `num_tokens`."""
  if plan.tokens_per_batch is not None:
    if plan.tokens_per_batch <= 0 or plan.tokens_per_batch % tile != 0:
      raise ValueError(
          f"tokens_per_batch ({plan.tokens_per_batch}) must be a positive"
          f" multiple of {tile}."
      )
    return plan.tokens_per_batch
  max_tokens_per_batch = 128
  if num_tokens <= max_tokens_per_batch:
    return pl.cdiv(num_tokens, tile) * tile
  tokens_per_batch = math.gcd(num_tokens, max_tokens_per_batch)
  if tokens_per_batch % tile != 0:
    return max_tokens_per_batch
  return tokens_per_batch


def _input_buffer_candidates(plan: OutputReducePlan) -> list[int]:
  """Returns the input buffer counts to try, most preferred first."""
  min_input_buffers = 2
  if plan.num_input_buffers is None:
    # Prefer more input buffers: a smaller batch keeps the prefetch lookahead.
    return [3, min_input_buffers]
  if plan.num_input_buffers < min_input_buffers:
    raise ValueError(
        f"num_input_buffers ({plan.num_input_buffers}) must be at least"
        f" {min_input_buffers}."
    )
  return [plan.num_input_buffers]


def _resolve_batching(
    plan: OutputReducePlan,
    *,
    spec: spec_lib.OutputReduceSpec,
    acc_dtype: jnp.dtype,
    vmem_limit_bytes: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> tuple[int, int]:
  """Resolves `(tokens_per_batch, num_input_buffers)` that fit in VMEM.

  The default batch size is kept whenever it fits. Otherwise the tokens are
  split evenly over the fewest batches that fit, and input buffers are dropped
  only when even the smallest batch does not fit. Values set on `plan` are
  never changed.

  Args:
    plan: User-provided plan.
    spec: Problem specification of output_reduce.
    acc_dtype: Resolved accumulator dtype.
    vmem_limit_bytes: VMEM budget of the scratch buffers.
    tpu_info: TPU the kernel runs on.

  Returns:
    The resolved `(tokens_per_batch, num_input_buffers)`.

  Raises:
    ValueError: If `plan` is invalid, or no batching fits `vmem_limit_bytes`.
  """
  num_tokens = spec.num_tokens
  # Batches are sized in multiples of `tile` tokens.
  tile = 16
  tokens_per_batch = _resolve_tokens_per_batch(
      plan, num_tokens=num_tokens, tile=tile
  )
  buffer_candidates = _input_buffer_candidates(plan)

  bytes_per_token = 0
  for num_input_buffers in buffer_candidates:
    bytes_per_token = vmem_bytes_per_token(
        spec,
        acc_dtype=acc_dtype,
        num_input_buffers=num_input_buffers,
        tpu_info=tpu_info,
    )
    # Largest batch that fits the budget, in whole tiles.
    max_tokens = vmem_limit_bytes // bytes_per_token
    max_tokens -= max_tokens % tile
    if tokens_per_batch <= max_tokens:
      return tokens_per_batch, num_input_buffers
    if plan.tokens_per_batch is None and max_tokens >= tile:
      # Split the tokens evenly over the fewest batches that fit. Rounding up
      # to a tile stays within `max_tokens`, which is a tile multiple.
      num_batches = pl.cdiv(num_tokens, max_tokens)
      tokens_per_batch = pl.cdiv(num_tokens, num_batches)
      return pl.cdiv(tokens_per_batch, tile) * tile, num_input_buffers

  smallest_batch = plan.tokens_per_batch or tile
  raise ValueError(
      f"output_reduce needs {smallest_batch * bytes_per_token} bytes of VMEM"
      f" for a batch of {smallest_batch} tokens with"
      f" {buffer_candidates[-1]} input buffers"
      f" (hidden_size={spec.hidden_size}, topk={spec.topk},"
      f" in_dtype={spec.in_dtype}), over the budget of"
      f" {vmem_limit_bytes} bytes. Reduce hidden_size or topk."
  )


def _resolve_smem_weights(
    plan: OutputReducePlan,
    *,
    spec: spec_lib.OutputReduceSpec,
    tokens_per_batch: int,
    num_input_buffers: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> bool:
  """Resolves whether raw weights live in SMEM instead of HBM streaming."""
  is_single_batch = spec.num_tokens <= tokens_per_batch
  if plan.smem_weights is not None:
    if plan.smem_weights and not is_single_batch:
      raise ValueError(
          "smem_weights=True requires a single batch"
          f" (num_tokens={spec.num_tokens} <="
          f" tokens_per_batch={tokens_per_batch})."
      )
    return plan.smem_weights
  if not is_single_batch:
    return False
  # Building records on the scalar core skips XLA weight prep floor,
  # but its cost grows with the number of picks.
  # TODO: Empirical cap from TPUv7x sweeps. Revisit on other chips,
  # or prepare weights in-kernel at every size and drop the cap.
  max_smem_elements = 640
  if spec.num_tokens * spec.topk > max_smem_elements:
    return False
  return (
      smem_bytes(
          num_tokens=spec.num_tokens,
          topk=spec.topk,
          has_topk_indices=spec.has_topk_indices,
          tokens_per_batch=tokens_per_batch,
          num_input_buffers=num_input_buffers,
          smem_weights=True,
          tpu_info=tpu_info,
      )
      <= tpu_info.smem_budget_bytes
  )


@dataclass_util.resolves_from(
    OutputReducePlan,
    dropped=("vmem_usage_fraction",),
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedOutputReducePlan:
  """Plan with None fields from `OutputReducePlan` resolved by heuristic."""

  tokens_per_batch: int
  num_input_buffers: int
  acc_dtype: jnp.dtype
  vmem_limit_bytes: int
  smem_weights: bool

  @classmethod
  def create(
      cls,
      plan: OutputReducePlan | None,
      *,
      spec: spec_lib.OutputReduceSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if plan is None:
      plan = OutputReducePlan()
    acc_dtype = _resolve_acc_dtype(plan)

    # Same VMEM limit and planning headroom as routing gmm.
    vmem_usage_fraction = plan.vmem_usage_fraction
    if vmem_usage_fraction is None:
      vmem_usage_fraction = 0.9
    if not 0 < vmem_usage_fraction <= 1:
      raise ValueError(
          f"vmem_usage_fraction ({vmem_usage_fraction}) must be in (0, 1]."
      )
    vmem_budget = tpu_info.vmem_budget_bytes
    vmem_limit_bytes = plan.vmem_limit_bytes
    if vmem_limit_bytes is None:
      vmem_limit_bytes = vmem_budget
    if vmem_limit_bytes <= 0:
      raise ValueError(
          f"vmem_limit_bytes ({vmem_limit_bytes}) must be positive."
      )
    # A limit above what the chip leaves to the kernel cannot be honored.
    vmem_limit_bytes = min(vmem_limit_bytes, vmem_budget)
    tokens_per_batch, num_input_buffers = _resolve_batching(
        plan,
        spec=spec,
        acc_dtype=acc_dtype,
        vmem_limit_bytes=int(vmem_usage_fraction * vmem_limit_bytes),
        tpu_info=tpu_info,
    )
    smem_weights = _resolve_smem_weights(
        plan,
        spec=spec,
        tokens_per_batch=tokens_per_batch,
        num_input_buffers=num_input_buffers,
        tpu_info=tpu_info,
    )
    return cls(
        tokens_per_batch=tokens_per_batch,
        num_input_buffers=num_input_buffers,
        acc_dtype=acc_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
        smem_weights=smem_weights,
    )
