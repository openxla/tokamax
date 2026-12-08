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

from collections.abc import Callable, Sequence
import typing
from typing import Any, Final, Literal

import immutabledict
from jax.extend import backend
from jaxtyping import (  # pylint: disable=g-multiple-import,g-importing-member
    Array,
    Float,
    Int,
)
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils

ContextParallelMetadata = cp_utils.ContextParallelMetadata
type Implementation = Literal["xla", "mosaic"]

_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = dict(
    xla=base.Rwkv7(),
)
_DEFAULT_IMPLEMENTATIONS: tuple[Implementation, ...] = ("xla",)  # pylint: disable=invalid-name

try:
  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_gpu as pl_mgpu  # pyrefly: ignore[missing-module-attribute]
  # pylint: enable=g-import-not-at-top

  _IMPLEMENTATIONS["mosaic_gpu"] = pl_mgpu.PallasMosaicGpuRwkv7()
  _DEFAULT_IMPLEMENTATIONS = ("mosaic",) + _DEFAULT_IMPLEMENTATIONS  # pylint: disable=invalid-name
except ImportError:
  pass

try:
  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu as pl_mtpu  # pyrefly: ignore[missing-module-attribute]
  # pylint: enable=g-import-not-at-top

  _IMPLEMENTATIONS["mosaic_tpu"] = pl_mtpu.PallasMosaicTpuRwkv7()
  if "mosaic" not in _DEFAULT_IMPLEMENTATIONS:
    _DEFAULT_IMPLEMENTATIONS = ("mosaic",) + _DEFAULT_IMPLEMENTATIONS  # pylint: disable=invalid-name
except ImportError:
  pass

IMPLEMENTATIONS: Final[immutabledict.immutabledict[str, Callable[..., Any]]] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
del _IMPLEMENTATIONS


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
    chunk_size: Chunk size for chunked execution (power of 2 up to 128 on TPU;
      64 on Hopper SM90 GPU).
    scale: Query scale. Defaults to `K ** -0.5`.
    initial_state: Optional initial recurrent state, shape `[B, H, K, V]`.
    output_final_state: Whether to return the final recurrent state.
    segment_ids: Optional packed segment IDs, shape `[B, T]`. Non-positive
      entries are padding (freezing state and outputting zero); positive span
      changes reset recurrent state.
    residual_checkpoint_name: Optional `jax.ad_checkpoint.checkpoint_name` tag
      applied to outputs and forward Pallas residuals for custom remat policies.
    context_parallel_metadata: Optional context-parallel mesh and mode metadata.
    implementation: The implementation to use (`"xla"` or `"mosaic"`). On NVIDIA
      GPUs, `"mosaic"` dispatches to the Pallas Mosaic GPU backend; on TPUs,
      `"mosaic"` dispatches to the Pallas Mosaic TPU backend.

  Raises:
    ValueError: if `implementation` is an empty sequence or refers to an
      unregistered backend.
    NotImplementedError: if `implementation` is not supported.
    ExceptionGroup: if all implementations fail.

  Returns:
    A pair `(output, final_state)`. The output has shape `[B, T, H, V]`.
    The final state has shape `[B, H, K, V]` when requested, otherwise `None`.
  """
  is_default = implementation is None
  if is_default:
    implementations: Sequence[Implementation] = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str):
    implementations = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")
  else:
    implementations = tuple(implementation)

  supported_implementations = typing.get_args(Implementation.__value__)
  errors = []
  for impl in implementations:
    if impl not in supported_implementations:
      raise NotImplementedError(f"Implementation '{impl}' is not supported.")
    if impl == "mosaic":
      impl = (
          "mosaic_gpu"
          if "NVIDIA" in backend.get_default_device().device_kind
          else "mosaic_tpu"
      )
    if impl not in IMPLEMENTATIONS:
      if is_default:
        errors.append(
            NotImplementedError(f"Implementation '{impl}' is not registered.")
        )
        continue
      raise ValueError(f"Unknown implementation: {impl}.")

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

  raise ExceptionGroup("all implementations failed", errors)
