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
"""Experimental unpaged Lightning Indexer training op API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src.ops.experimental.lightning_indexer_training import training_base
from tokamax._src.ops.experimental.lightning_indexer_training import training_reference
from tokamax._src.ops.topk import api as topk_api

type Implementation = Literal["mosaic", "xla"]

# SparseCore top_k raises ValueError (rather than NotImplementedError) when k
# is not a positive multiple of 16 or exceeds 4096.
_SC_TOPK_LANES = 16
_SC_TOPK_MAX_K = 4096

_SCORES_IMPLEMENTATIONS: dict[str, training_base.LightningIndexerScores] = dict(
    xla=training_base.LightningIndexerScores()
)
_DEFAULT_SCORES_IMPLEMENTATION: tuple[str, ...] = ("xla",)

try:
  from tokamax._src.ops.experimental.lightning_indexer_training import training_pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _SCORES_IMPLEMENTATIONS["mosaic"] = (
      training_pallas_mosaic_tpu.PallasMosaicTpuLightningIndexerScores()
  )
  _DEFAULT_SCORES_IMPLEMENTATION = ("mosaic",) + _DEFAULT_SCORES_IMPLEMENTATION
except ImportError:
  pass

SCORES_IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, training_base.LightningIndexerScores]
] = immutabledict.immutabledict(_SCORES_IMPLEMENTATIONS)
del _SCORES_IMPLEMENTATIONS


def _implementations(implementation, default):
  if implementation is None:
    return default
  if isinstance(implementation, str) or callable(implementation):
    return (implementation,)
  if not implementation:
    raise ValueError("The implementation must not be an empty sequence.")
  return tuple(implementation)


def lightning_indexer_scores(
    q: Float[Array, "B T H D"],
    weights: Float[Array, "B T H"],
    k: Float[Array, "B S D"],
    *,
    q_positions: Int[Array, "B T"] | None = None,
    q_segment_ids: Int[Array, "B T"] | None = None,
    kv_segment_ids: Int[Array, "B S"] | None = None,
    causal: bool = True,
    mask_value: float = float("-inf"),
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> Float[Array, "B T S"]:
  """Unpaged Lightning Indexer scores for training, differentiable.

  `scores[b, t, s] = sum_h weights[b, t, h] * relu(q[b, t, h] . k[b, s])` for
  pairs where key `s` is in the same segment as query `t` and, if `causal`, at
  or before the query position. Other pairs get `mask_value`. Float32 inputs
  use float32 matmuls. Gradients flow to `q`, `weights` and `k`; the cotangent
  of masked pairs is ignored.

  Args:
    q: `[B, T, H, D]` indexer queries.
    weights: `[B, T, H]` per-head weights (including any scaling).
    k: `[B, S, D]` indexer keys, one head shared by all query heads.
    q_positions: `[B, T]` key-space position of each query. Defaults to the
      last `T` of `S` positions.
    q_segment_ids: `[B, T]` segment of each query. Defaults to one segment.
    kv_segment_ids: `[B, S]` segment of each key. Defaults to one segment.
    causal: Mask keys after the query position.
    mask_value: Score of pairs that are not visible.
    implementation: Implementation(s) to try ("mosaic" or "xla"). If None, tries
      the default implementation order.

  Returns:
    Float32 scores of shape `[B, T, S]`.
  """
  kwargs = dict(
      q_positions=q_positions,
      q_segment_ids=q_segment_ids,
      kv_segment_ids=kv_segment_ids,
      causal=causal,
      mask_value=mask_value,
  )
  implementations = _implementations(
      implementation, _DEFAULT_SCORES_IMPLEMENTATION
  )
  errors = []
  for impl in implementations:
    if isinstance(impl, str):
      if impl not in SCORES_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
      impl_fn = SCORES_IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl
    try:
      return impl_fn(q, weights, k, **kwargs)
    except NotImplementedError as e:
      if len(implementations) == 1:
        raise
      errors.append(e)
  raise ExceptionGroup("All implementations failed", errors)


def lightning_indexer_topk(
    q: Float[Array, "B T H D"],
    weights: Float[Array, "B T H"],
    k: Float[Array, "B S D"],
    *,
    topk: int,
    q_positions: Int[Array, "B T"] | None = None,
    q_segment_ids: Int[Array, "B T"] | None = None,
    kv_segment_ids: Int[Array, "B S"] | None = None,
    causal: bool = True,
    q_chunk_size: int | None = None,
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> tuple[Int[Array, "B T K"], Float[Array, "B T K"]]:
  """Selects the top-k keys per query from unpaged Lightning Indexer scores.

  Each query selects every visible key scoring above its k-th largest score,
  then the keys tied with the k-th score in ascending key order. The indices
  are the key-index input of a sparse attention op. The selection takes no
  gradient; train the indexer with a loss on `lightning_indexer_scores`.

  Args:
    q: `[B, T, H, D]` indexer queries.
    weights: `[B, T, H]` per-head weights (including any scaling).
    k: `[B, S, D]` indexer keys, one head shared by all query heads.
    topk: Number of keys to select per query.
    q_positions: `[B, T]` key-space position of each query. Defaults to the last
      `T` of `S` positions.
    q_segment_ids: `[B, T]` segment of each query. Defaults to one segment.
    kv_segment_ids: `[B, S]` segment of each key. Defaults to one segment.
    causal: Mask keys after the query position.
    q_chunk_size: Queries scored per step, bounding the `[B, chunk, S]` scores
      kept live. Must divide `T`. Defaults to `T`.
    implementation: Score implementation(s) to try ("mosaic" or "xla"). When
      restricted to "xla", top-k selection also runs on XLA; otherwise it
      dispatches through `tokamax.ops.top_k(..., ordered=True)` (falling back to
      XLA when SparseCore is unavailable or `topk` is unsupported).

  Returns:
    `(indices, scores)`: int32 `[B, T, topk]` selected key indices in
    ascending order per query, `-1` after the last selected key when fewer
    than `topk` keys are visible, and their float32 scores (`-inf` where the
    index is `-1`).
  """
  if topk <= 0:
    raise ValueError(f"topk must be positive, got {topk}.")
  if q.ndim != 4:
    raise ValueError(f"q must be 4D [B, T, H, D], got shape {q.shape}.")
  b, t, h, d = q.shape
  if weights.shape != (b, t, h):
    raise ValueError(f"weights shape {weights.shape} != {(b, t, h)}.")
  if k.ndim != 3 or k.shape[0] != b or k.shape[2] != d:
    raise ValueError(f"k shape {k.shape} must match ({b}, S, {d}).")
  s = k.shape[1]
  for name, arr, expected in (
      ("q_positions", q_positions, (b, t)),
      ("q_segment_ids", q_segment_ids, (b, t)),
      ("kv_segment_ids", kv_segment_ids, (b, s)),
  ):
    if arr is not None and arr.shape != expected:
      raise ValueError(f"{name} shape {arr.shape} != {expected}.")
  if q_chunk_size is not None and (q_chunk_size <= 0 or t % q_chunk_size):
    raise ValueError(f"q_chunk_size ({q_chunk_size}) must divide q_len ({t}).")
  score_impls = _implementations(implementation, _DEFAULT_SCORES_IMPLEMENTATION)
  if t == 0:
    for impl in score_impls:
      if isinstance(impl, str) and impl not in SCORES_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
    return (
        jnp.empty((b, 0, topk), dtype=jnp.int32),
        jnp.empty((b, 0, topk), dtype=jnp.float32),
    )
  chunk = t if q_chunk_size is None else q_chunk_size
  q_positions, q_segment_ids, kv_segment_ids = (
      training_reference.canonicalize_side_inputs(
          b, t, s, q_positions, q_segment_ids, kv_segment_ids
      )
  )
  q, weights, k = jax.lax.stop_gradient((q, weights, k))
  n = t // chunk

  def split(x):
    return jnp.moveaxis(x.reshape(b, n, chunk, *x.shape[2:]), 1, 0)

  xla_only = all(impl == "xla" for impl in score_impls)
  sc_compatible_k = topk % _SC_TOPK_LANES == 0 and topk <= _SC_TOPK_MAX_K
  topk_impl: topk_api.Implementation | None = (
      "xla" if xla_only or not sc_compatible_k else None
  )
  width = max(s, topk)

  def one(xs):
    qc, wc, pc, sc = xs
    scores = lightning_indexer_scores(
        qc,
        wc,
        k,
        q_positions=pc,
        q_segment_ids=sc,
        kv_segment_ids=kv_segment_ids,
        causal=causal,
        implementation=implementation,
    )
    # SparseCore top_k orders raw IEEE-754 bits, which would rank positive NaN
    # above +inf; normalize NaN to -inf so non-selectable entries stay masked.
    clean_scores = jnp.where(scores > -jnp.inf, scores, -jnp.inf).astype(
        jnp.float32
    )
    if s < topk:
      clean_scores = jnp.pad(
          clean_scores,
          ((0, 0), (0, 0), (0, topk - s)),
          constant_values=-jnp.inf,
      )
    res = topk_api.top_k(
        clean_scores,
        topk,
        return_scores=True,
        ordered=True,
        shape=(b * chunk, width),
        implementation=topk_impl,
    )
    assert isinstance(res, tuple)
    idx, score_bits = res
    idx = idx.reshape(b, chunk, topk)
    picked = jax.lax.bitcast_convert_type(score_bits, jnp.float32).reshape(
        b, chunk, topk
    )
    return idx, picked

  xs = tuple(map(split, (q, weights, q_positions, q_segment_ids)))
  if n == 1:
    return one(jax.tree.map(lambda x: x[0], xs))
  idx, picked = jax.lax.map(one, xs)
  merge = lambda x: jnp.moveaxis(x, 0, 1).reshape(b, t, topk)
  return merge(idx), merge(picked)
