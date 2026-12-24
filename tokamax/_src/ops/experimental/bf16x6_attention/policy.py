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
"""Static scheduling policy and validation for Hopper BF16x6 attention."""

from enum import IntEnum
from math import e, log2
from typing import Final, Literal

import pydantic

from tokamax._src.ops.experimental.bf16x6_common import (
  LIMBS as LIMBS,
)
from tokamax._src.ops.experimental.bf16x6_common import (
  TERMS as TERMS,
)
from tokamax._src.ops.experimental.bf16x6_common import (
  terms as terms,
)
from tokamax._src.ops.experimental.bf16x6_common import (
  validate_producer_registers,
)

HEAD: Final[int] = 64
LOG2E: Final[float] = log2(e)
SCALE: Final[float] = HEAD**-0.5


class Pass(IntEnum):
  FORWARD = 0
  QUERY = 1
  KEY_VALUE = 2
  ORDERED = 3
  BULK = 4


def validate_pipeline(groups: int, stages: int) -> None:
  """Validates warpgroup and pipeline stage counts."""
  if any(type(n) is not int or n not in (1, 2) for n in (groups, stages)):
    raise ValueError("Expected one or two groups and stages.")


def batch_size(heads: int, limit: int | None) -> int:
  """Returns the active head-batch size bounded by total heads."""
  if limit is None:
    return heads
  return min(limit, heads)


def ordered_splits(keys: int, groups: int, heads: int, queries: int) -> int:
  """Computes ordered dQ split count and guards 32-bit workspace indexing."""
  splits = keys // (groups * HEAD)
  if splits * heads * queries * HEAD >= 2**31:
    raise ValueError(
      "Ordered workspace exceeds 32-bit indexing; reduce head_batch."
    )
  return splits


def resolve_reduction(
  deterministic: bool | None, head_batch: int | None, rounds: int
) -> Literal["split", "ordered", "bulk"]:
  """Defaults to split; explicit bool selects ordered or bulk fused backward."""
  terms(rounds)
  if deterministic is not None and type(deterministic) is not bool:
    raise TypeError("deterministic must be a bool or None.")
  reduction = {None: "split", True: "ordered", False: "bulk"}[deterministic]
  if reduction != "split" and rounds != 6:
    raise ValueError("Fused backward requires six products.")
  if head_batch is not None:
    if reduction != "ordered":
      raise ValueError("Head batching requires ordered reduction.")
    if type(head_batch) is not int or head_batch <= 0:
      raise ValueError("head_batch must be a positive integer.")
  return reduction  # pytype: disable=bad-return-type


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Pipeline:
  """Static pipeline geometry for a single Mosaic GPU pass."""

  groups: Literal[1, 2] = 2
  stages: Literal[1, 2] = 2
  memory_registers: Literal[24, 32, 40] = 24
  head_local: pydantic.StrictBool = True
  resident_ctas: pydantic.PositiveInt | None = None

  def __post_init__(self):
    validate_producer_registers(self.groups, self.memory_registers)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """H100 split schedule and optional precision controls."""

  forward: Pipeline = pydantic.Field(default_factory=Pipeline)
  query: Pipeline = pydantic.Field(default_factory=Pipeline)
  key_value: Pipeline = pydantic.Field(default_factory=Pipeline)
  fused: Pipeline = pydantic.Field(default_factory=lambda: Pipeline(groups=1))
  rounds: Literal[4, 5, 6] = 6
  overlap: pydantic.StrictBool = True
  independent: pydantic.StrictBool = False
  ftz: pydantic.StrictBool = False
  conditional: pydantic.StrictBool = False

  def __post_init__(self):
    if self.fused.groups != 1:
      raise ValueError("Fused backward requires one compute group.")
    if self.overlap and (self.forward.stages != 2 or self.independent):
      raise ValueError(
        "Overlap uses two stages and manages its own K/V barriers."
      )
