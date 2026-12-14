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
"""Base Tokamax operator class for Muir linear attention."""

# Dimensions.
#   B        batch size
#   H        number of attention heads
#   T        sequence length
#   K        key/query head dimension
#   V        value/output head dimension
#   d0 d1 d2 B H T when head_major=True, or B T H when head_major=False

from typing import Any, TypeAlias, TypeVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.muir import reference
from typing_extensions import override

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray | np.ndarray
_Config = TypeVar("_Config")
_Key = TypeVar("_Key")
Output: TypeAlias = tuple[jax.Array, jax.Array | None]
Residuals: TypeAlias = Any


class MuirAttention(op.Op[Any, Output, Residuals, _Config, _Key]):
  """Muir linear attention reference operator (exact sequential XLA scan).

  Recurrent state accumulation is always performed in ``float32``.
  """

  supports_symbolic_shapes = False

  @jaxtyping.jaxtyped
  @override
  def bind(
      self,
      q_hat: Float[Array | AbstractArray, "d0 d1 d2 K"],
      k: Float[Array | AbstractArray, "d0 d1 d2 K"],
      k_hat: Float[Array | AbstractArray, "d0 d1 d2 K"],
      v_hat: Float[Array | AbstractArray, "d0 d1 d2 V"],
      log_alpha: Float[Array | AbstractArray, "d0 d1 d2 K"],
      *,
      init_state: Float[Array | AbstractArray, "B H K V"] | None = None,
      output_final_state: bool = False,
      chunk_size: int | None = None,
      high_prec: bool | None = None,
      rms_scale: Float[Array | AbstractArray, "..."] | None = None,
      rms_eps: float = 1e-5,
      out_gate: Float[Array | AbstractArray, "d0 d1 d2 V"] | None = None,
      head_major: bool = True,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Binds and validates Muir attention arguments."""
    if head_major:
      batch, num_heads, _, d_k = q_hat.shape
    else:
      batch, _, num_heads, d_k = q_hat.shape
    d_v = v_hat.shape[-1]

    if init_state is not None and init_state.shape != (
        batch,
        num_heads,
        d_k,
        d_v,
    ):
      raise ValueError(
          f"init_state shape {init_state.shape} must be"
          f" {(batch, num_heads, d_k, d_v)}."
      )
    if rms_scale is not None:
      if rms_scale.shape not in ((d_v,), (num_heads, d_v)):
        raise ValueError(
            f"rms_scale shape {rms_scale.shape} must be {(d_v,)} or"
            f" {(num_heads, d_v)}."
        )
    if rms_eps <= 0:
      raise ValueError(f"rms_eps must be positive, got {rms_eps}.")
    if chunk_size is not None and chunk_size <= 0:
      raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    return super().bind(
        q_hat=q_hat,
        k=k,
        k_hat=k_hat,
        v_hat=v_hat,
        log_alpha=log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        high_prec=high_prec,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
        return_residuals=return_residuals,
    )

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q_hat: Float[Array, "d0 d1 d2 K"],
      k: Float[Array, "d0 d1 d2 K"],
      k_hat: Float[Array, "d0 d1 d2 K"],
      v_hat: Float[Array, "d0 d1 d2 V"],
      log_alpha: Float[Array, "d0 d1 d2 K"],
      *,
      init_state: Float[Array, "B H K V"] | None,
      output_final_state: bool,
      chunk_size: int | None,
      high_prec: bool | None,
      rms_scale: Float[Array, "..."] | None,
      rms_eps: float,
      out_gate: Float[Array, "d0 d1 d2 V"] | None,
      head_major: bool,
      return_residuals: bool,
      config: _Config,
  ) -> tuple[Output, None]:
    del chunk_size, high_prec, return_residuals, config
    out, s_final = reference.muir_sequential(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        accum_dtype=jnp.float32,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
    return (out, s_final), None
