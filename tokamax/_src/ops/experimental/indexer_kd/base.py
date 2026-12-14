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
"""Base classes for the indexer knowledge-distillation (KD) ops."""

import dataclasses
from typing import Any, ClassVar, override

import jax
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.indexer_kd import reference

# `*B` is zero or more leading batch dimensions; see reference.py for the
# other dimension letters.

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray


@dataclasses.dataclass(frozen=True)
class IndexerKdDense[C](op.Op[Any, jax.Array, None, C, Any]):
  """Dense indexer KD loss of every query over its visible keys."""

  supports_batched_args_capture: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      q_abs: Float[Array | AbstractArray, "*B T H C"],
      latents: Float[Array | AbstractArray, "*B S C"],
      qi: Float[Array | AbstractArray, "*B T J D"],
      w: Float[Array | AbstractArray, "*B T J"],
      k: Float[Array | AbstractArray, "*B S D"],
      *,
      q_positions: Int[Array | AbstractArray, "*B T"] | None = None,
      q_segment_ids: Int[Array | AbstractArray, "*B T"] | None = None,
      kv_segment_ids: Int[Array | AbstractArray, "*B S"] | None = None,
      fp32_scores: bool = False,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds the arguments."""
    if (q_segment_ids is None) != (kv_segment_ids is None):
      raise ValueError(
          "q_segment_ids and kv_segment_ids must be given together."
      )
    return super().bind(
        q_abs,
        latents,
        qi,
        w,
        k,
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        fp32_scores=fp32_scores,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q_abs: Float[Array, "*B T H C"],
      latents: Float[Array, "*B S C"],
      qi: Float[Array, "*B T J D"],
      w: Float[Array, "*B T J"],
      k: Float[Array, "*B S D"],
      *,
      q_positions: Int[Array, "*B T"] | None = None,
      q_segment_ids: Int[Array, "*B T"] | None = None,
      kv_segment_ids: Int[Array, "*B S"] | None = None,
      fp32_scores: bool = False,
      return_residuals: bool = False,
      config: C,
  ) -> tuple[Float[Array, "*B T"], None]:
    del return_residuals, config
    out = reference.indexer_kd_dense(
        q_abs,
        latents,
        qi,
        w,
        k,
        q_positions=q_positions,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        fp32_scores=fp32_scores,
    )
    return out, None
