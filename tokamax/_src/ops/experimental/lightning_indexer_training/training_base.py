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
"""Base operator for unpaged (training) Lightning Indexer scores."""

import dataclasses
import math
from typing import Annotated, Any, ClassVar, TypeAlias, override

import jax
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.lightning_indexer_training import training_reference

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray


def _serialize_mask_value(value: float) -> float | str:
  return value if math.isfinite(value) else str(value)


# Pydantic v2 serializes non-finite floats (such as `-inf`) as JSON `null` by
# default, which fails `BOUND_ARGS_ADAPTER.validate_json` on HLO opspecs.
MaskValue: TypeAlias = Annotated[
    float,
    pydantic.PlainSerializer(
        _serialize_mask_value,
        return_type=float | str,
        when_used="json",
    ),
]


@dataclasses.dataclass(frozen=True)
class LightningIndexerScores[C](op.Op[Any, jax.Array, None, C, Any]):
  """Unpaged Lightning Indexer scores, differentiable in `q`, `weights`, `k`.

  The default implementation is plain JAX and gets its gradient from autodiff.
  """

  supports_batched_args_capture: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      q: Float[Array | AbstractArray, "B T H D"],
      weights: Float[Array | AbstractArray, "B T H"],
      k: Float[Array | AbstractArray, "B S D"],
      *,
      q_positions: Int[Array | AbstractArray, "B T"] | None = None,
      q_segment_ids: Int[Array | AbstractArray, "B T"] | None = None,
      kv_segment_ids: Int[Array | AbstractArray, "B S"] | None = None,
      causal: bool = True,
      mask_value: MaskValue = float("-inf"),
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds the arguments."""
    return super().bind(
        q,
        weights,
        k,
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        causal=causal,
        mask_value=mask_value,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "B T H D"],
      weights: Float[Array, "B T H"],
      k: Float[Array, "B S D"],
      *,
      q_positions: Int[Array, "B T"] | None = None,
      q_segment_ids: Int[Array, "B T"] | None = None,
      kv_segment_ids: Int[Array, "B S"] | None = None,
      causal: bool = True,
      mask_value: MaskValue = float("-inf"),
      return_residuals: bool = False,
      config: C,
  ) -> tuple[jax.Array, None]:
    del return_residuals, config
    out = training_reference.indexer_scores(
        q,
        weights,
        k,
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        causal=causal,
        mask_value=mask_value,
    )
    return out, None
