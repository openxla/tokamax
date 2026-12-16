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
"""Cold-path policy and backend plan for small Pallas ICI output collectives."""

import dataclasses
import enum
import math
import typing
from typing import Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmallCollectivePolicy:
  """Calibrated TPU v7x byte thresholds and IDs for small ICI collectives."""

  lanes: int = 128
  sublanes: int = 8
  # All-reduce form crossover thresholds (padded tensor bytes per core).
  ar_oneshot_max_bytes_n8: int = 32 * 1024
  ar_oneshot_max_bytes_n4: int = 96 * 1024
  ar_hier_halves_max_bytes_n8: int = 192 * 1024
  ar_max_bytes_n8: int = 2 * 1024 * 1024
  ar_max_bytes_n4: int = 1024 * 1024
  ar_max_bytes_n2: int = 2 * 1024 * 1024
  # Reduce-scatter and all-gather per-core padded slice byte thresholds.
  rs_max_local_bytes_n8: int = 256 * 1024
  rs_max_local_bytes_n4: int = 256 * 1024
  rs_max_local_bytes_n2: int = 768 * 1024
  ag_max_local_bytes_n8: int = 192 * 1024
  # Distinct barrier groups from routing_gmm (0) and packed_gather (1).
  all_reduce_collective_id: int = 5
  reduce_scatter_collective_id: int = 7
  all_gather_collective_id: int = 8


class OutputCollectiveOp(enum.StrEnum):
  """Output collective operation kind."""

  ALL_REDUCE = "all_reduce"
  REDUCE_SCATTER = "reduce_scatter"
  ALL_GATHER = "all_gather"


class OutputBackend(enum.StrEnum):
  """Execution backend for modular `routing_moe` output collectives."""

  SINGLE_CORE = "single_core"
  PALLAS = "pallas"
  XLA = "xla"


def resolve_axes(axis_name: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
  """Resolves each mesh axis name to its `(name, size)` pair."""
  return tuple((axis, jax.lax.axis_size(axis)) for axis in axis_name)


def _is_eligible_bf16(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
    policy: SmallCollectivePolicy,
) -> bool:
  return (
      tpu_info is not None
      and tpu_info.chip_version == pltpu.ChipVersion.TPU_7X
      and len(shape) == 2
      and jnp.dtype(dtype) == jnp.bfloat16
      and shape[0] >= 1
      and shape[1] % policy.lanes == 0
  )


def _is_small_all_reduce_eligible(
    num_cores: int,
    padded_bytes: int,
    hidden: int,
    policy: SmallCollectivePolicy,
) -> bool:
  """Returns whether a padded bf16 shape fits the Pallas all-reduce regime."""
  if num_cores == 2:
    return padded_bytes <= policy.ar_max_bytes_n2
  if num_cores == 4:
    return padded_bytes <= policy.ar_oneshot_max_bytes_n4 or (
        padded_bytes <= policy.ar_max_bytes_n4
        and hidden % (4 * policy.lanes) == 0
    )
  if num_cores == 8:
    return (
        padded_bytes <= policy.ar_oneshot_max_bytes_n8
        or (
            padded_bytes <= policy.ar_hier_halves_max_bytes_n8
            and hidden % (2 * policy.lanes) == 0
        )
        or (
            padded_bytes <= policy.ar_max_bytes_n8
            and hidden % (8 * policy.lanes) == 0
        )
    )
  return False


@dataclasses.dataclass(frozen=True, kw_only=True)
class OutputCollectivePlan:
  """Resolved backend for modular `routing_moe` output collectives."""

  backend: OutputBackend

  @classmethod
  def create(
      cls,
      op: OutputCollectiveOp,
      *,
      shape: tuple[int, ...],
      dtype: jax.typing.DTypeLike,
      axis_name: tuple[str, ...],
      tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
  ) -> Self:
    """Selects single-core passthrough, Pallas ICI, or XLA fallback."""
    policy = SmallCollectivePolicy()
    n = math.prod(size for _, size in resolve_axes(axis_name))
    if n == 1:
      return cls(backend=OutputBackend.SINGLE_CORE)
    if not _is_eligible_bf16(shape, dtype, tpu_info, policy):
      return cls(backend=OutputBackend.XLA)
    rows, hidden = shape
    match op:
      case OutputCollectiveOp.ALL_REDUCE:
        padded_bytes = (
            pl.cdiv(rows, policy.sublanes) * policy.sublanes * hidden * 2
        )
        eligible = _is_small_all_reduce_eligible(
            n, padded_bytes, hidden, policy
        )
      case OutputCollectiveOp.REDUCE_SCATTER:
        if rows % n != 0 or rows < n:
          eligible = False
        else:
          local_rows = rows // n
          local_bytes = (
              pl.cdiv(local_rows, policy.sublanes)
              * policy.sublanes
              * hidden
              * 2
          )
          max_local_bytes = {
              2: policy.rs_max_local_bytes_n2,
              4: policy.rs_max_local_bytes_n4,
              8: policy.rs_max_local_bytes_n8,
          }.get(n, 0)
          eligible = local_bytes <= max_local_bytes
      case OutputCollectiveOp.ALL_GATHER:
        local_bytes = (
            pl.cdiv(rows, policy.sublanes) * policy.sublanes * hidden * 2
        )
        eligible = n == 8 and local_bytes <= policy.ag_max_local_bytes_n8
      case _:
        typing.assert_never(op)
    return cls(backend=OutputBackend.PALLAS if eligible else OutputBackend.XLA)
