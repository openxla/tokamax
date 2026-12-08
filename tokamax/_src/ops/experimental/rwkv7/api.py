# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Experimental RWKV-7 (DPLR Delta Rule) API."""

# Dimensions.
#   B      batch size
#   T      sequence length
#   H      number of attention heads
#   K      key head dimension
#   V      value head dimension

from collections.abc import Sequence
from typing import Final, Literal, TypeAlias

from jaxtyping import (  # pylint: disable=g-multiple-import,g-importing-member
    Array,
    Float,
    Int,
)
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils

ContextParallelMetadata = cp_utils.ContextParallelMetadata
Implementation: TypeAlias = Literal["xla", "mosaic"]

IMPLEMENTATIONS = {
    "xla": base.Rwkv7(),
}

try:
  from tokamax._src.ops.experimental.rwkv7 import (
      pallas_mosaic_tpu,  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
  )

  IMPLEMENTATIONS["mosaic"] = pallas_mosaic_tpu.PallasMosaicTpuRwkv7()
except ImportError:
  pass

_DEFAULT_IMPLEMENTATIONS: Final[Sequence[Implementation]] = (
    ("mosaic", "xla") if "mosaic" in IMPLEMENTATIONS else ("xla",)
)


@jaxtyping.jaxtyped
def rwkv7_delta_rule(
    q: Float[Array, "B T H K"],
    k: Float[Array, "B T H K"],
    v: Float[Array, "B T H V"],
    alpha: Float[Array, "B T H K"],
    beta: Float[Array, "B T H K"],
    gk: Float[Array, "B T H K"],
    *,
    chunk_size: int = 64,
    scale: float | None = None,
    initial_state: Float[Array, "B H K V"] | None = None,
    output_final_state: bool = False,
    segment_ids: Int[Array, "B T"] | None = None,
    residual_checkpoint_name: str | None = None,
    context_parallel_metadata: ContextParallelMetadata | None = None,
    implementation: Implementation | Sequence[Implementation] | None = None,
) -> tuple[Float[Array, "B T H V"], Float[Array, "B H K V"] | None]:
  """RWKV-7 Diagonal Plus Low-Rank (DPLR) Delta Rule.

  Args:
    q: Query tensor with shape `[B, T, H, K]`.
    k: Key tensor with shape `[B, T, H, K]`.
    v: Value tensor with shape `[B, T, H, V]`.
    alpha: Low-rank removal vector tensor with shape `[B, T, H, K]`.
    beta: Low-rank replacement vector tensor with shape `[B, T, H, K]`.
    gk: Log-space diagonal decay tensor with shape `[B, T, H, K]`.
    chunk_size: Chunk size for chunked execution (power of 2 up to 128 on TPU).
    scale: Query scale. Defaults to `K ** -0.5`.
    initial_state: Optional initial recurrent state, shape `[B, H, K, V]`.
    output_final_state: Whether to return the final recurrent state.
    segment_ids: Optional packed segment IDs, shape `[B, T]`. Non-positive
      entries are padding (freezing state and outputting zero); positive span
      changes reset recurrent state.
    residual_checkpoint_name: Optional `jax.ad_checkpoint.checkpoint_name` tag
      applied to outputs and forward Pallas residuals for custom remat policies.
    context_parallel_metadata: Optional context-parallel mesh and mode metadata.
    implementation: The implementation to use (`"xla"` or `"mosaic"`).

  Returns:
    A pair `(output, final_state)`. The output has shape `[B, T, H, V]`.
    The final state has shape `[B, H, K, V]` when requested, otherwise `None`.
  """
  if implementation is None:
    implementations: Sequence[Implementation] = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str):
    implementations = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")
  else:
    implementations = tuple(implementation)

  errors = []
  for impl in implementations:
    if impl not in IMPLEMENTATIONS:
      raise ValueError(f"Unknown implementation: {impl}")

    try:
      return IMPLEMENTATIONS[impl](
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          chunk_size=chunk_size,
          scale=scale,
          initial_state=initial_state,
          output_final_state=output_final_state,
          segment_ids=segment_ids,
          residual_checkpoint_name=residual_checkpoint_name,
          context_parallel_metadata=context_parallel_metadata,
      )
    except NotImplementedError as e:
      if len(implementations) == 1:
        raise
      errors.append(e)

  if len(errors) == 1:
    raise errors[0]
  raise RuntimeError(f"all implementations failed: {errors}")
