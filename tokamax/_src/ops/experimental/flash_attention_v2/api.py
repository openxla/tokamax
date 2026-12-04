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
"""Pipelined variable-length Flash Attention v2 API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
import jax
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental.flash_attention_v2 import base

type Implementation = Literal["xla", "mosaic"]

_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = dict(
    xla=base.FlashAttentionV2()
)
_DEFAULT_IMPLEMENTATIONS: tuple[Implementation, ...] = ("xla",)

try:
  from tokamax._src.ops.experimental.flash_attention_v2 import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic"] = (
      pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2()
  )
  _DEFAULT_IMPLEMENTATIONS = ("mosaic",) + _DEFAULT_IMPLEMENTATIONS
except ImportError:
  pass

IMPLEMENTATIONS: Final[immutabledict.immutabledict[str, Callable[..., Any]]] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
del _IMPLEMENTATIONS


@jaxtyping.jaxtyped
def flash_attention_v2(
    q: Float[Array, "Tq Hq D"],
    k: Float[Array, "Tkv Hkv D"],
    v: Float[Array, "Tkv Hkv D"],
    cu_seqlens_q: Int[Array, "B_plus_1"],
    cu_seqlens_kv: Int[Array, "B_plus_1"],
    *,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    sm_scale: float | None = None,
    logits_soft_cap: float = 0.0,
    mask_value: float | None = None,
    q_scale: base.HeadValue | None = None,
    k_scale: base.HeadValue | None = None,
    v_scale: base.HeadValue | None = None,
    attention_sink: base.HeadValue | None = None,
    implementation: (
        Implementation | Sequence[Implementation | Callable[..., Any]] | None
    ) = None,
) -> Float[Array, "Tq Hq D"]:
  """Computes packed variable-length Flash Attention v2.

  Uses a Q-block software-pipelined Pallas kernel on TPU v7x (BF16,
  `head_dim <= 256`, MHA/GQA) with automatic fallback to the plain-JAX XLA
  reference implementation on unsupported devices or dtypes.

  Args:
    q: Packed query tensor of shape `[Tq, Hq, D]`.
    k: Packed key tensor of shape `[Tkv, Hkv, D]`.
    v: Packed value tensor of shape `[Tkv, Hkv, D]`.
    cu_seqlens_q: Cumulative query sequence lengths of shape `[B + 1]`, int32,
      starting at 0 and non-decreasing.
    cu_seqlens_kv: Cumulative KV sequence lengths of shape `[B + 1]`, int32,
      starting at 0 and non-decreasing.
    causal: Whether to apply bottom-right aligned causal masking.
    window_size: `(left, right)` sliding window radii; `-1` disables a bound.
    sm_scale: Optional softmax scale; defaults to `D ** -0.5`.
    logits_soft_cap: Optional tanh logit soft-cap (`0.0` disables).
    mask_value: Fill value for masked intra-sequence logits (finite or `None`
      for `-inf`).
    q_scale: Optional scalar or per-head query scale multiplier.
    k_scale: Optional scalar or per-head key scale multiplier.
    v_scale: Optional scalar or per-head value scale multiplier.
    attention_sink: Optional scalar or per-head attention sink logit.
    implementation: Backend name (`"mosaic"` or `"xla"`), callable, or fallback
      sequence. Defaults to `("mosaic", "xla")`.

  Returns:
    Output tensor of shape `[Tq, Hq, D]` with rows past `cu_seqlens_q[-1]`
    zeroed.

  Raises:
    ExceptionGroup: If multiple implementations are tried and all raise
      `NotImplementedError`.
  """
  if implementation is None:
    implementation = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str) or callable(implementation):
    implementation = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")

  errors = []
  for impl in implementation:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(f"Unknown implementation: {impl!r}")
      impl = IMPLEMENTATIONS[impl]

    try:
      return impl(
          q,
          k,
          v,
          cu_seqlens_q,
          cu_seqlens_kv,
          causal=causal,
          window_size=window_size,
          sm_scale=sm_scale,
          logits_soft_cap=logits_soft_cap,
          mask_value=mask_value,
          q_scale=q_scale,
          k_scale=k_scale,
          v_scale=v_scale,
          attention_sink=attention_sink,
      )
    except NotImplementedError as e:
      if len(implementation) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("all implementations failed", errors)
