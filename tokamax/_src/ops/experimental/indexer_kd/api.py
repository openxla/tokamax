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
"""Indexer knowledge-distillation (KD) loss API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src.ops.experimental.indexer_kd import base

type Implementation = Literal["mosaic", "xla"]

_DENSE: dict[str, base.IndexerKdDense] = dict(xla=base.IndexerKdDense())
_DEFAULT_IMPLEMENTATION: tuple[str, ...] = ("xla",)

try:
  from tokamax._src.ops.experimental.indexer_kd import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _DENSE["mosaic"] = pallas_mosaic_tpu.PallasMosaicTpuIndexerKdDense()
  _DEFAULT_IMPLEMENTATION = ("mosaic",) + _DEFAULT_IMPLEMENTATION
except ImportError:
  pass

DENSE_IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, base.IndexerKdDense]
] = immutabledict.immutabledict(_DENSE)
del _DENSE


def indexer_kd_dense(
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
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> Float[Array, "*B T"]:
  """Dense indexer KD loss of every query over its visible keys.

  Teacher: `P = sum_h softmax(q_abs[h] . latents) / (H + 1e-8)` over the
  visible keys, without gradient. Student: `Q = softmax(score)` with
  `score[s] = sum_j w[j] relu(qi[j] . k[s])`. Returns, per query,
  `sum_s P (log(P + 1e-8) - log(Q + 1e-8))`. Key `s` is visible to query `t`
  if `s <= q_positions[t]` and the segment ids match.

  Args:
    q_abs: Teacher queries `[*B, T, H, C]`, softmax scale folded in.
    latents: Teacher keys `[*B, S, C]`.
    qi: Student queries `[*B, T, J, D]`.
    w: Student head weights `[*B, T, J]`.
    k: Student keys `[*B, S, D]`.
    q_positions: Key-axis position of each query `[*B, T]`. Defaults to
      `arange(T) + S - T`.
    q_segment_ids: Query segment ids `[*B, T]`.
    kv_segment_ids: Key segment ids `[*B, S]`.
    fp32_scores: Computes the student matmuls in f32 at HIGHEST precision.
    implementation: Implementation(s) to try ("mosaic" or "xla"). If None, tries
      the default order.

  Returns:
    The KL of every query, `[*B, T]` f32.
  """
  if implementation is None:
    impls = _DEFAULT_IMPLEMENTATION
  elif isinstance(implementation, str) or callable(implementation):
    impls = (implementation,)
  elif not implementation:
    raise ValueError("The implementation must not be an empty sequence.")
  else:
    impls = tuple(implementation)

  errors = []
  for impl in impls:
    if isinstance(impl, str):
      if impl not in DENSE_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
      impl_fn = DENSE_IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl
    try:
      return impl_fn(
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
    except NotImplementedError as e:
      if len(impls) == 1:
        raise
      errors.append(e)
  raise ExceptionGroup("All implementations failed", errors)
