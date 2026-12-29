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
"""Public API for experimental 4.50-bpw LSINT4 MoE."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.lsint4_moe import base

type Implementation = Literal["xla", "mosaic_tpu"]

_IMPLEMENTATIONS: dict[str, base.Lsint4Moe] = dict(xla=base.Lsint4Moe())
_DEFAULT_IMPLEMENTATIONS = ("xla",)  # pylint: disable=invalid-name

try:
  from tokamax._src.ops.experimental.lsint4_moe import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic_tpu"] = (
      pallas_mosaic_tpu.PallasMosaicTpuLsint4Moe()
  )
  _DEFAULT_IMPLEMENTATIONS = ("mosaic_tpu",) + _DEFAULT_IMPLEMENTATIONS  # pylint: disable=invalid-name
except ImportError:
  pallas_mosaic_tpu = None

IMPLEMENTATIONS: Final[
    immutabledict.immutabledict[str, base.Lsint4Moe]
] = immutabledict.immutabledict(_IMPLEMENTATIONS)
del _IMPLEMENTATIONS


def lsint4_moe(
    hidden: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w_gu_packed: jax.Array,
    w_gu_scale: jax.Array,
    w_dn_packed: jax.Array,
    w_dn_scale: jax.Array,
    *,
    s_gu: jax.Array | None = None,
    s_dn: jax.Array | None = None,
    offset_lut: jax.Array | Sequence[int] | None = None,
    expert_start: jax.Array | int = 0,
    routed_scale: float = 1.0,
    num_valid_tokens: jax.Array | int | None = None,
    implementation: (
        Implementation | Sequence[Implementation | Callable[..., Any]] | None
    ) = None,
) -> jax.Array:
  """Runs the 4.50-bpw LSINT4 Mixture-of-Experts operator.

  Args:
    hidden: `[T, H]` BF16 hidden states in natural channel order.
    topk_ids: `[T, k]` int32 global expert indices.
    topk_weights: `[T, k]` router weights.
    w_gu_packed: `[E, (H//256)*(2I//512), 2, 72, 128]` packed LSINT4 gate/up
      weights from `codec.pack_lsint4_moe_weights_np`.
    w_gu_scale: `[E, 2*I]` (or `[E, 1, 2*I]`) per-output-channel scales of
      `w_gu_packed` (in `pi_8`-permuted output order from the packer).
    w_dn_packed: `[E, (I//256)*(H//512), 2, 72, 128]` packed LSINT4 down
      weights.
    w_dn_scale: `[E, H]` (or `[E, 1, H]`) per-output-channel scales of
      `w_dn_packed`.
    s_gu: Optional `[H]` (shared) or `[E, H]` (per-expert) per-channel input
      smoothing scale in natural channel order, applied before dynamic FP8
      quantization.
    s_dn: Optional `[I]` (shared) or `[E, I]` (per-expert) per-channel
      intermediate smoothing scale in natural channel order, applied before
      down-projection FP8 quantization.
    offset_lut: Optional 16-entry FP8 byte-offset table `d[0..15]` (`0 <= d[t]
      <= 47`). Pass a runtime `int32[16]` / `uint8[16]` `jax.Array` for dynamic
      per-layer tables without recompilation, or `None` to use
      `codec.DEFAULT_OFFSET_LUT`.
    expert_start: Global ID of this rank's local expert 0 (for EP).
    routed_scale: Multiplicative scale applied to routed outputs.
    num_valid_tokens: Optional runtime count of valid leading tokens in
      `hidden` (trailing tokens are masked out).
    implementation: Backend (`"mosaic_tpu"`, `"xla"`, a sequence, or `None` to
      pick the best available).

  Returns:
    `[T, H]` BF16 routed MoE output (local rank's expert contribution under EP).
  """
  if implementation is None:
    implementation = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str):
    implementation = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")

  if offset_lut is not None and not isinstance(offset_lut, jax.Array):
    offset_lut = jnp.asarray(offset_lut, dtype=jnp.int32)
  if isinstance(expert_start, int):
    expert_start = jnp.asarray(expert_start, dtype=jnp.int32)
  if isinstance(num_valid_tokens, int):
    num_valid_tokens = jnp.asarray(num_valid_tokens, dtype=jnp.int32)

  errors = []
  for impl in implementation:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(f"Unknown implementation: {impl}.")
      impl = IMPLEMENTATIONS[impl]
    try:
      return impl(
          hidden,
          topk_ids,
          topk_weights,
          w_gu_packed,
          w_gu_scale,
          w_dn_packed,
          w_dn_scale,
          s_gu=s_gu,
          s_dn=s_dn,
          offset_lut=offset_lut,
          expert_start=expert_start,
          routed_scale=routed_scale,
          num_valid_tokens=num_valid_tokens,
      )
    except NotImplementedError as e:
      if len(implementation) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("all implementations failed", errors)
