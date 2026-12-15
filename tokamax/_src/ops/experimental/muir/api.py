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
"""Public API for Muir linear attention."""

# Dimensions.
#   B        batch size
#   H        number of attention heads
#   T        sequence length
#   K        key/query head dimension
#   V        value/output head dimension
#   d0 d1 d2 B H T when head_major=True, or B T H when head_major=False

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal, TypeAlias

import immutabledict
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental.muir import base
from tokamax._src.ops.experimental.muir import xla_chunked

Implementation: TypeAlias = Literal["xla", "xla_chunked", "mosaic_tpu"]
_ImplementationArg: TypeAlias = (
    Implementation
    | Callable[..., Any]
    | Sequence[Implementation | Callable[..., Any]]
    | None
)

_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = dict(
    xla=base.MuirAttention(),
    xla_chunked=xla_chunked.XlaChunkedMuirAttention(),
)

try:
  from tokamax._src.ops.experimental.muir import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic_tpu"] = (
      pallas_mosaic_tpu.PallasMosaicTpuMuirAttention()
  )
except ImportError:
  pass

_DEFAULT_IMPLEMENTATIONS: Final[tuple[Implementation, ...]] = (
    ("mosaic_tpu", "xla_chunked", "xla")
    if "mosaic_tpu" in _IMPLEMENTATIONS
    else ("xla_chunked", "xla")
)

IMPLEMENTATIONS: Final[immutabledict.immutabledict[str, Callable[..., Any]]] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
del _IMPLEMENTATIONS


@jaxtyping.jaxtyped
def muir_attention(
    q_hat: Float[Array, "d0 d1 d2 K"],
    k: Float[Array, "d0 d1 d2 K"],
    k_hat: Float[Array, "d0 d1 d2 K"],
    v_hat: Float[Array, "d0 d1 d2 V"],
    log_alpha: Float[Array, "d0 d1 d2 K"],
    *,
    init_state: Float[Array, "B H K V"] | None = None,
    output_final_state: bool = False,
    chunk_size: int | None = None,
    high_prec: bool | None = None,
    rms_scale: Float[Array, "..."] | None = None,
    rms_eps: float = 1e-5,
    out_gate: Float[Array, "d0 d1 d2 V"] | None = None,
    head_major: bool = True,
    implementation: _ImplementationArg = None,
) -> tuple[Float[Array, "d0 d1 d2 V"], Float[Array, "B H K V"] | None]:
  """Evaluates Muir linear attention on premerged recurrence operands.

  Recurrent state accumulation and state retention scaling are always performed
  in ``float32`` so near-unit decays do not snap to ``1.0`` in ``bfloat16``.

  Args:
    q_hat: Gain-modulated queries ``[B, H, T, K]`` (or ``[B, T, H, K]`` when
      ``head_major=False``).
    k: Keys matching ``q_hat.shape``.
    k_hat: Erase-gated keys matching ``q_hat.shape``.
    v_hat: Write-gated values ``[B, H, T, V]`` (or ``[B, T, H, V]`` when
      ``head_major=False``).
    log_alpha: Non-positive per-channel log retention matching ``q_hat.shape``.
    init_state: Optional initial recurrent state ``[B, H, K, V]``. Passing
      ``None`` starts from zeros.
    output_final_state: When ``True``, returns final ``float32`` state;
      otherwise returns ``None``.
    chunk_size: Optional power-of-two chunk length (defaults to ``256`` for
      chunked backends; ignored by ``"xla"``).
    high_prec: Optional precision override for chunked XLA ``dot_general``
      contractions and intermediate buffers (ignored by ``"xla"``). ``None``
      uses ``bfloat16``/``DEFAULT`` when all operands are ``bfloat16``, and
      ``float32``/``HIGHEST`` for ``float32``, ``float16``, and mixed operand
      dtypes.
    rms_scale: Optional per-head RMSNorm scale ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm.
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True``, inputs use ``[B, H, T, D]`` layout; when
      ``False``, ``[B, T, H, D]`` layout.
    implementation: Backend name (``"mosaic_tpu"``, ``"xla_chunked"``, or
      ``"xla"``), a sequence of candidates, an ``Op`` callable, or ``None`` for
      automatic dispatch. ``"mosaic_tpu"`` supports ``chunk_size`` in ``{128,
      256}`` and ``float32``/``bfloat16`` inputs on TPU, falling back to
      ``"xla_chunked"`` otherwise.

  Returns:
    ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and dtype, and
    ``s_final`` is ``[B, H, K, V]`` in ``float32`` when ``output_final_state``
    is ``True``, else ``None``.
  """
  if implementation is None:
    impls: Sequence[Implementation | Callable[..., Any]] = (
        _DEFAULT_IMPLEMENTATIONS
    )
  elif isinstance(implementation, str) or callable(implementation):
    impls = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")
  else:
    impls = implementation

  errors = []
  for impl in impls:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation {impl!r}; expected one of"
            f" {tuple(IMPLEMENTATIONS)}."
        )
      fn = IMPLEMENTATIONS[impl]
    else:
      fn = impl
    try:
      return fn(
          q_hat,
          k,
          k_hat,
          v_hat,
          log_alpha,
          init_state=init_state,
          output_final_state=output_final_state,
          chunk_size=chunk_size,
          high_prec=high_prec,
          rms_scale=rms_scale,
          rms_eps=rms_eps,
          out_gate=out_gate,
          head_major=head_major,
      )
    except NotImplementedError as e:
      if len(impls) == 1:
        raise
      errors.append(e)
  raise ExceptionGroup("All Muir implementations failed", errors)
