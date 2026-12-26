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
"""Static policy and SM90 resource validation for BF16x6 frozen linear."""

from typing import Annotated, Final, Literal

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

Backend = Literal["pallas", "jax_x6"]
BACKENDS: Final[tuple[str, ...]] = ("pallas", "jax_x6")
SM90_MAX_SMEM_BYTES: Final[int] = 224 * 1024
_BARRIER_OVERHEAD_BYTES: Final[int] = 256


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Static tile, pipeline, and backend configuration for BF16x6 linear."""

  tile_m: Literal[64, 128] = 64
  tile_n: Literal[64, 128] = 128
  tile_k: Literal[32, 64] = 64
  groups: Literal[1, 2] = 2
  num_stages: Annotated[int, pydantic.Field(ge=1, le=4)] = 2
  epi_tile_m: Annotated[int, pydantic.Field(ge=8, multiple_of=8)] = 64
  epi_tile_n: Literal[16, 32] = 32
  memory_registers: Literal[24, 32, 40] = 24
  grid_tile_width: pydantic.PositiveInt = 4
  resident_ctas: pydantic.PositiveInt | None = None
  rounds: Literal[4, 5, 6] = 6
  backend: Backend = "pallas"

  @property
  def cta_tile_m(self) -> int:
    return self.groups * self.tile_m

  def __post_init__(self):
    if self.backend == "jax_x6" and self.rounds != 6:
      raise ValueError("JAX BF16_BF16_F32_X6 backend requires rounds=6.")
    if self.tile_m % self.epi_tile_m != 0:
      raise ValueError("epi_tile_m must divide tile_m.")
    if self.tile_n % self.epi_tile_n != 0:
      raise ValueError("epi_tile_n must divide tile_n.")
    validate_producer_registers(self.groups, self.memory_registers)
    if self.backend == "pallas" and smem_bytes(self) > SM90_MAX_SMEM_BYTES:
      raise ValueError(
        f"Config requires {smem_bytes(self)} bytes of SMEM, exceeding "
        f"Hopper budget {SM90_MAX_SMEM_BYTES}."
      )


def smem_bytes(config: Config, *, has_bias: bool = True) -> int:
  """Returns the SM90 shared memory footprint in bytes for a linear config."""
  stage_bytes = (
    LIMBS
    * (config.cta_tile_m * config.tile_k + config.tile_n * config.tile_k)
    * 2
  )
  epi_bytes = config.groups * config.epi_tile_m * config.epi_tile_n * 4
  bias_bytes = config.groups * config.tile_n * 4 if has_bias else 0
  return (
    config.num_stages * stage_bytes
    + epi_bytes
    + bias_bytes
    + _BARRIER_OVERHEAD_BYTES
  )


def validate_tile_divisibility(m: int, n: int, k: int, config: Config) -> None:
  """Requires complete CTA tiles along M, N, and K for the Pallas SM90 kernel."""
  if m % config.cta_tile_m != 0:
    raise NotImplementedError(
      f"M={m} must be divisible by cta_tile_m={config.cta_tile_m}."
    )
  if n % config.tile_n != 0:
    raise NotImplementedError(
      f"N={n} must be divisible by tile_n={config.tile_n}."
    )
  if k % config.tile_k != 0:
    raise NotImplementedError(
      f"K={k} must be divisible by tile_k={config.tile_k}."
    )
