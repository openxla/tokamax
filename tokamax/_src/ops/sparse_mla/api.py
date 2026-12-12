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
"""Sparse Multi-Head Latent Attention (SparseMLA) API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal, overload

import immutabledict
import jax
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src.ops.sparse_mla import base
from tokamax._src.ops.sparse_mla import training_base

type Implementation = Literal["xla", "mosaic_tpu"]
type TrainingImplementation = Literal["xla", "mosaic_tpu"]
type TrainingResiduals = training_base.TrainingResiduals

_IMPLEMENTATIONS = dict(xla=base.SparseMla())
_DEFAULT_IMPLEMENTATIONS = ("xla",)

try:
  from tokamax._src.ops.sparse_mla import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic_tpu"] = pallas_mosaic_tpu.PallasTpuSparseMla()
  _DEFAULT_IMPLEMENTATIONS = ("mosaic_tpu",) + _DEFAULT_IMPLEMENTATIONS
except ImportError:
  pass

IMPLEMENTATIONS: Final[immutabledict.immutabledict[str, Callable[..., Any]]] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
del _IMPLEMENTATIONS


def _normalize_implementations(
    implementation: (
        str | Callable[..., Any] | Sequence[str | Callable[..., Any]] | None
    ),
    default: tuple[str, ...],
) -> tuple[str | Callable[..., Any], ...]:
  """Normalizes an implementation specification into a non-empty tuple."""
  if implementation is None:
    return default
  if isinstance(implementation, str) or callable(implementation):
    return (implementation,)
  if not implementation:
    raise ValueError("implementation must not be an empty sequence.")
  return tuple(implementation)


def _lookup_implementation(
    impl: str | Callable[..., Any],
    registry: immutabledict.immutabledict[str, Callable[..., Any]],
) -> Callable[..., Any]:
  if isinstance(impl, str):
    if impl not in registry:
      raise ValueError(
          f"Unknown implementation: {impl}. You may need to add a dependency"
          " on the corresponding backend."
      )
    return registry[impl]
  return impl


def sparse_mla(
    q: Float[Array, "T H D"],
    cache_kv_nope: Int[Array, "P S 128"],
    cache_kv_rope: Int[Array, "P R 128"],
    topk_indices: Int[Array, "T K"],
    page_indices: Int[Array, "N"],
    cu_q_lens: Int[Array, "B"],
    distribution: Int[Array, "3"],
    attention_sinks: Float[Array, "H"],
    swa_accumution: Float[Array, "T H D"],
    swa_l: Float[Array, "T H"],
    swa_m: Float[Array, "T H"],
    *,
    sm_scale: float = 1.0,
    implementation: (
        Implementation | Sequence[Implementation | Callable[..., Any]] | None
    ) = None,
) -> jax.Array:
  """Computes Sparse Multi-Head Latent Attention using the selected backend.

  Args:
    q: Query tensor
    cache_kv_nope: Quantized NoPE KV cache
    cache_kv_rope: Packed RoPE KV cache
    topk_indices: Selected top-k KV token indices per query token
    page_indices: Flattened page table
    cu_q_lens: Cumulative query token lengths
    distribution: Batch distribution
    attention_sinks: Attention sink logits
    swa_accumution: Sliding window attention numerator accumulator
    swa_l: Sliding window attention denominator sum
    swa_m: Sliding window attention row max
    sm_scale: Softmax scale applied to Q @ K^T
    implementation: The implementation to use. By default, None is used, which
      selects the best available backend. If a sequence is passed, the first
      implementation that doesn't raise a NotImplementedError is used.

  Returns:
    Output attention tensor

  Raises:
    ExceptionGroup: If multiple implementations are provided and all of them
      raise NotImplementedError
  """
  impl_specs = _normalize_implementations(
      implementation, _DEFAULT_IMPLEMENTATIONS
  )
  errors = []
  for impl_spec in impl_specs:
    impl = _lookup_implementation(impl_spec, IMPLEMENTATIONS)
    try:
      return impl(
          q,
          cache_kv_nope,
          cache_kv_rope,
          topk_indices,
          page_indices,
          cu_q_lens,
          distribution,
          attention_sinks,
          swa_accumution,
          swa_l,
          swa_m,
          sm_scale=sm_scale,
      )
    except NotImplementedError as e:
      if len(impl_specs) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("All implementations failed", errors)


_TRAINING_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = dict(
    xla=training_base.SparseMlaTraining()
)
_default_training_implementations: tuple[str, ...] = ("xla",)

try:
  from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _TRAINING_IMPLEMENTATIONS["mosaic_tpu"] = (
      training_pallas_mosaic_tpu.PallasMosaicTpuSparseMlaTraining()
  )
  _default_training_implementations = (
      "mosaic_tpu",
  ) + _default_training_implementations
except ImportError:
  pass

_DEFAULT_TRAINING_IMPLEMENTATIONS: Final[tuple[str, ...]] = (
    _default_training_implementations
)
del _default_training_implementations

TRAINING_IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, Callable[..., Any]]
] = immutabledict.immutabledict(_TRAINING_IMPLEMENTATIONS)
del _TRAINING_IMPLEMENTATIONS


@overload
def sparse_mla_training(
    q: Float[Array, "B T H D_q"],
    k_nope: Float[Array, "B S D_nope"],
    topk_indices: Int[Array, "B T K"],
    *,
    q_rope: Float[Array, "B T H D_rope"] | None = ...,
    k_rope: Float[Array, "B S D_rope"] | None = ...,
    attention_sinks: Float[Array, "H"] | None = ...,
    sm_scale: float = ...,
    topk_is_sorted: bool = ...,
    q_chunk_size: int | None = ...,
    return_residuals: Literal[False] = ...,
    implementation: (
        TrainingImplementation
        | Callable[..., Any]
        | Sequence[TrainingImplementation | Callable[..., Any]]
        | None
    ) = ...,
) -> Float[Array, "B T H D_nope"]:
  ...


@overload
def sparse_mla_training(
    q: Float[Array, "B T H D_q"],
    k_nope: Float[Array, "B S D_nope"],
    topk_indices: Int[Array, "B T K"],
    *,
    q_rope: Float[Array, "B T H D_rope"] | None = ...,
    k_rope: Float[Array, "B S D_rope"] | None = ...,
    attention_sinks: Float[Array, "H"] | None = ...,
    sm_scale: float = ...,
    topk_is_sorted: bool = ...,
    q_chunk_size: int | None = ...,
    return_residuals: Literal[True],
    implementation: (
        TrainingImplementation
        | Callable[..., Any]
        | Sequence[TrainingImplementation | Callable[..., Any]]
        | None
    ) = ...,
) -> tuple[Float[Array, "B T H D_nope"], TrainingResiduals]:
  ...


def sparse_mla_training(
    q: Float[Array, "B T H D_q"],
    k_nope: Float[Array, "B S D_nope"],
    topk_indices: Int[Array, "B T K"],
    *,
    q_rope: Float[Array, "B T H D_rope"] | None = None,
    k_rope: Float[Array, "B S D_rope"] | None = None,
    attention_sinks: Float[Array, "H"] | None = None,
    sm_scale: float = 1.0,
    topk_is_sorted: bool = False,
    q_chunk_size: int | None = None,
    return_residuals: bool = False,
    implementation: (
        TrainingImplementation
        | Callable[..., Any]
        | Sequence[TrainingImplementation | Callable[..., Any]]
        | None
    ) = None,
) -> (
    Float[Array, "B T H D_nope"]
    | tuple[Float[Array, "B T H D_nope"], TrainingResiduals]
):
  """Unpaged differentiable SparseMLA for training.

  Computes attention over the `topk_indices` keys selected per query, using
  absorbed latent KV `k_nope` as both latent keys and values. Supports unified
  `q [B, T, H, D_nope + D_rope]` (`q_rope=None`) or split
  `(q [B, T, H, D_nope], q_rope [B, T, H, D_rope])`.

  Args:
    q: Unified `[B, T, H, D_nope + D_rope]` query, or latent `[B, T, H, D_nope]`
      query when `q_rope` is provided or `k_rope` is `None`.
    k_nope: `[B, S, D_nope]` latent KV (also values).
    topk_indices: `[B, T, K]` int32 selected key indices. Valid indices
      (`0 <= idx < S`) must be distinct within each query row; entries `< 0` or
      `>= S` are masked out (encoding causal and packed-document boundaries
      produced by the upstream indexer/top-k).
    q_rope: Optional `[B, T, H, D_rope]` split RoPE query; `None` expects
      unified `q`.
    k_rope: Optional `[B, S, D_rope]` RoPE keys; `None` sets `D_rope = 0`.
    attention_sinks: Optional `[H]` per-head sink logits entering only the
      softmax denominator; `None` disables sinks.
    sm_scale: Scale applied to `Q @ K^T` logits.
    topk_is_sorted: If True, caller guarantees each query row's valid
      `topk_indices` are ascending with invalid entries at the tail.
    q_chunk_size: Optional query chunk size dividing `T` for the XLA reference;
      `None` runs unchunked.
    return_residuals: If True, also returns `(lse, max_logit)` float32 tensors
      of shape `[B, T, H]`. `lse` is differentiable (for online-softmax / SWA
      merging); `max_logit` is non-differentiable.
    implementation: Backend(s) to try (`"xla"`, `"mosaic_tpu"`), or `None` to
      select the best available backend.

  Returns:
    Attention output `[B, T, H, D_nope]`, or `(out, (lse, max_logit))` when
    `return_residuals=True`.

  Raises:
    ValueError: If `implementation` is empty or names an unknown backend.
    ExceptionGroup: If multiple implementations are provided and all raise
      `NotImplementedError`.
  """
  impl_specs = _normalize_implementations(
      implementation, _DEFAULT_TRAINING_IMPLEMENTATIONS
  )
  errors = []
  for impl_spec in impl_specs:
    impl_fn = _lookup_implementation(impl_spec, TRAINING_IMPLEMENTATIONS)
    try:
      return impl_fn(
          q,
          k_nope,
          topk_indices,
          q_rope=q_rope,
          k_rope=k_rope,
          attention_sinks=attention_sinks,
          sm_scale=sm_scale,
          topk_is_sorted=topk_is_sorted,
          q_chunk_size=q_chunk_size,
          return_residuals=return_residuals,
      )
    except NotImplementedError as e:
      if len(impl_specs) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("All implementations failed", errors)
