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
"""Pallas Mosaic TPU operator implementation for 4.50-bpw LSINT4 MoE."""

from typing import Annotated, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array, Float, Int, Shaped  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.lsint4_moe import base
from tokamax._src.ops.experimental.lsint4_moe import pallas_mosaic_tpu_kernel

_RowCap = Annotated[int, pydantic.Field(ge=8, le=64, multiple_of=8)]
_RingBanks = Annotated[int, pydantic.Field(ge=2, le=4)]
_KSplit = Annotated[int, pydantic.Field(ge=1)]


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Autotuning parameters for Pallas Mosaic TPU LSINT4 MoE.

  Attributes:
    m_cap: Maximum tokens per Pallas invocation (multiple of 8, `8..64`). Larger
      batches are chunked into `m_cap`-row invocations.
    n_ring_banks: Number of async HBM weight-ring VMEM banks (`2..4`).
    gu_ksplit: Optional K-axis split count for `W_gate_up` HBM staging.
    dn_ksplit: Optional K-axis split count for `W_down` HBM staging.
  """

  m_cap: _RowCap = 64
  n_ring_banks: _RingBanks = 2
  gu_ksplit: _KSplit | None = None
  dn_ksplit: _KSplit | None = None


class PallasMosaicTpuLsint4Moe(base.Lsint4Moe[Config]):
  """Tokamax operator wrapper for the Pallas Mosaic TPU LSINT4 MoE kernel."""

  config_cls: ClassVar[type[Config]] = Config

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      hidden: Float[Array, "tokens H"],
      topk_ids: Int[Array, "tokens k"],
      topk_weights: Float[Array, "tokens k"],
      w_gu_packed: Shaped[Array, "E gu_tiles 2 72 128"],
      w_gu_scale: Float[Array, "E two_i"],
      w_dn_packed: Shaped[Array, "E dn_tiles 2 72 128"],
      w_dn_scale: Float[Array, "E H"],
      *,
      s_gu: Float[Array, "*#sgu_e H"] | None = None,
      s_dn: Float[Array, "*#sdn_e I"] | None = None,
      offset_lut: Int[Array, "16"] | None = None,
      expert_start: Int[Array, "*#es"] = 0,
      routed_scale: float = 1.0,
      num_valid_tokens: Int[Array, "*#nv"] | None = None,
      return_residuals: bool = False,
      config: Config | None = None,
  ) -> tuple[jax.Array, None]:
    del return_residuals
    if config is None:
      config = Config()
    out = pallas_mosaic_tpu_kernel.lsint4_moe_pallas(
        hidden=hidden,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w_gu_packed=w_gu_packed,
        w_gu_scale=w_gu_scale,
        w_dn_packed=w_dn_packed,
        w_dn_scale=w_dn_scale,
        s_gu=s_gu,
        s_dn=s_dn,
        offset_lut=offset_lut,
        expert_start=expert_start,
        routed_scale=routed_scale,
        num_valid_tokens=num_valid_tokens,
        m_cap=config.m_cap,
        n_ring_banks=config.n_ring_banks,
        gu_ksplit=config.gu_ksplit,
        dn_ksplit=config.dn_ksplit,
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    tokens = ba.arguments["hidden"].shape[0]
    m_cap = 32 if tokens <= 32 else 64
    return Config(m_cap=m_cap, n_ring_banks=2)

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    del ba
    return {
        Config(m_cap=32, n_ring_banks=2),
        Config(m_cap=64, n_ring_banks=2),
        Config(m_cap=64, n_ring_banks=3),
    }

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 7
