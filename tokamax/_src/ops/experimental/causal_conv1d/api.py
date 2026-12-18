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
"""Causal depthwise 1D convolution API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
import jax
from jaxtyping import Array, Bool, Float, Integer  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src.ops.experimental.causal_conv1d import base

type Implementation = Literal["mosaic_tpu", "xla"]

_IMPLEMENTATIONS: dict[str, base.CausalConv1d[Any, Any]] = dict(
    xla=base.CausalConv1d()
)
_default_impls: list[str] = ["xla"]

try:
  from tokamax._src.ops.experimental.causal_conv1d import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic_tpu"] = (
      pallas_mosaic_tpu.PallasMosaicTpuCausalConv1d()
  )
  _default_impls.insert(0, "mosaic_tpu")
except ImportError:
  pass

_DEFAULT_IMPLEMENTATION: Final[tuple[str, ...]] = tuple(_default_impls)
del _default_impls

IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, base.CausalConv1d[Any, Any]]
] = immutabledict.immutabledict(_IMPLEMENTATIONS)
del _IMPLEMENTATIONS


def causal_conv1d(
    x: Float[Array, "B S C"],
    kernel: Float[Array, "K 1 C"],
    *,
    activation: base.Activation = None,
    split_sizes: tuple[int, ...] | None = None,
    mask: Bool[Array, "B S"] | Integer[Array, "B S"] | None = None,
    masked_splits: tuple[bool, ...] | None = None,
    dtype: jax.typing.DTypeLike | None = None,
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> base.Output:
  """Causal depthwise 1D convolution with optional SiLU, channel split, and mask.

  Computes a causal depthwise 1D convolution over sequence axis `S` for
  row-major `[B, S, C]` inputs and `[K, 1, C]` weights, with optional
  post-convolution SiLU activation, channel splitting, and post-convolution
  token masking (`mask != 0`) via `jnp.where` (preventing `0 * inf = NaN` from
  masked outputs or non-finite cotangents; inputs `x` must remain finite).

  Args:
    x: Input activations `[B, S, C]`.
    kernel: Depthwise convolution weights `[K, 1, C]`.
    activation: Optional activation (`"silu"` or `None`).
    split_sizes: Optional tuple of positive channel sizes summing to `C`. When
      provided, returns a tuple of `[B, S, s_i]` arrays; otherwise returns a
      single `[B, S, C]` array.
    mask: Optional valid-token mask `[B, S]` (`bool` or integer; zero entries
      are zeroed post-convolution and in backward cotangents via `jnp.where`).
    masked_splits: Optional boolean tuple matching `split_sizes` selecting which
      splits receive `mask`. Defaults to all `True` when `mask` and
      `split_sizes` are provided.
    dtype: Output and compute dtype. Defaults to `x.dtype`.
    implementation: Implementation(s) to try (`"mosaic_tpu"` or `"xla"`), or a
      callable `Op` instance. If `None`, tries the default order.

  Returns:
    A `[B, S, C]` array if `split_sizes is None`, or a tuple of `[B, S, s_i]`
    arrays otherwise.

  Raises:
    ValueError: If `implementation` is empty or names an unknown backend.
    NotImplementedError: If a single requested implementation is unsupported.
    ExceptionGroup: If every candidate implementation in a sequence raises
      `NotImplementedError`.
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
      if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
      impl_fn = IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl
    try:
      return impl_fn(
          x,
          kernel,
          activation=activation,
          split_sizes=split_sizes,
          mask=mask,
          masked_splits=masked_splits,
          dtype=dtype,
      )
    except NotImplementedError as e:
      if len(impls) == 1:
        raise
      errors.append(e)
  raise ExceptionGroup("All implementations failed", errors)
