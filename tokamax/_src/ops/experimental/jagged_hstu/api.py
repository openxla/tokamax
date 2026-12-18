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
"""Jagged HSTU attention API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental.jagged_hstu import base

type Implementation = Literal["xla", "mosaic", "mosaic_tpu"]

_implementations: dict[str, base.JaggedHstuAttention[Any, Any]] = {
    "xla": base.JaggedHstuAttention(),
}
_default_implementations: tuple[Implementation, ...] = ("xla",)

try:
  from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _implementations["mosaic_tpu"] = (
      pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention()
  )
  _default_implementations = ("mosaic_tpu",) + _default_implementations
except ImportError:
  pass

IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, base.JaggedHstuAttention[Any, Any]]
] = immutabledict.immutabledict(_implementations)
_DEFAULT_IMPLEMENTATIONS: Final[tuple[Implementation, ...]] = (
    _default_implementations
)
del _implementations, _default_implementations


@jaxtyping.jaxtyped
def jagged_hstu_attention(
    q: Float[Array, "T H Dqk"],
    k: Float[Array, "T H Dqk"],
    v: Float[Array, "T H Dv"],
    seq_offsets: Int[Array, "B_plus_1"],
    num_targets: Int[Array, "B"] | None = None,
    *,
    max_seq_len: int,
    scale: float | None = None,
    inv_n: float | Float[Array, ""] | None = None,
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> Float[Array, "T H Dv"]:
  """Computes jagged (packed) HSTU SiLU attention.

  Args:
    q: Packed queries `[T, H, Dqk]`.
    k: Packed keys `[T, H, Dqk]`.
    v: Packed values `[T, H, Dv]`.
    seq_offsets: Cumulative sequence offsets `[B + 1]`.
    num_targets: Optional target counts per sequence `[B]`. When `None`,
      defaults to all zeros (no target tokens).
    max_seq_len: Maximum sequence length in the batch.
    scale: Query-key dot-product scale. Defaults to `Dqk ** -0.5`.
    inv_n: Non-differentiable inverse normalization factor. Defaults to
      `1 / max_seq_len`.
    implementation: The implementation to use. By default, `None` is used,
      which selects the best available backend. If a sequence is passed, the
      first implementation that doesn't raise a `NotImplementedError` is used.

  Returns:
    Packed attention output `[T, H, Dv]`.

  Raises:
    ValueError: If `implementation` is empty or unknown.
    ExceptionGroup: If multiple implementations are given and all raise
      `NotImplementedError`.
  """
  impls: Sequence[Implementation | Callable[..., Any]]
  if implementation is None:
    impls = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str) or callable(implementation):
    impls = (implementation,)
  elif not implementation:
    raise ValueError("implementation must not be an empty sequence.")
  else:
    impls = tuple(implementation)

  errors = []
  for impl in impls:
    if isinstance(impl, str):
      if impl == "mosaic":
        impl = "mosaic_tpu"
      if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
      impl_fn: Callable[..., Any] = IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl

    try:
      return impl_fn(
          q,
          k,
          v,
          seq_offsets,
          num_targets,
          max_seq_len=max_seq_len,
          scale=scale,
          inv_n=inv_n,
      )
    except NotImplementedError as e:
      if len(impls) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("All implementations failed", errors)
