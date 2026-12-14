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
"""Token-sequential JAX reference implementation of Muir linear attention.

Implements the exact token-by-token recurrence from "Muir: Linear Attention
with Sensitivity-Allocated Gating and Matched-Filter Readout"
(https://arxiv.org/abs/2611.08376) in ``accum_dtype`` (``float32`` by default):

  S_t = (I - k_t^T k_hat_t) Diag(alpha_t) S_{t-1} + k_t^T v_hat_t
  o_t = q_hat_t S_t
"""

import jax
import jax.numpy as jnp

Array = jax.Array

# Lower floor for log_alpha in chunkwise prefix sums: exp(-1000.0) == 0.0 in
# both float32 and float64, preventing 0 * (-inf) = NaN in triangular matmuls
# and bounding prefix-sum cancellation on large resets.
MIN_LOG_ALPHA = -1000.0


def clamp_nonpositive(x: Array) -> Array:
  """Clamps ``x <= 0`` with a left-sided derivative of 1.0 at ``x == 0``."""
  zero = jnp.asarray(0.0, dtype=x.dtype)
  return jnp.where(x > zero, zero, x)


def clamp_log_alpha(log_alpha: Array) -> Array:
  """Clamps ``log_alpha`` to ``[MIN_LOG_ALPHA, 0.0]`` with clean gradients."""
  x = log_alpha.astype(jnp.float32)
  x = clamp_nonpositive(x)
  floor = jnp.asarray(MIN_LOG_ALPHA, dtype=jnp.float32)
  return jnp.where(x < floor, floor, x)


def apply_output_epilogue(
    out: Array,
    *,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> Array:
  """Applies optional per-head RMSNorm and canonical SiLU output gating."""
  if rms_scale is None and out_gate is None:
    return out
  orig_dtype = out.dtype
  y_f32 = out.astype(jnp.float32)
  if rms_scale is not None:
    # Prescale rows exceeding 2**50 by 2**-70 so jnp.square never overflows
    # float32; entries below 2**20 contribute < 2**-60 << eps_f32 to RMS.
    row_has_huge = jnp.any(jnp.abs(y_f32) > (2.0**50), axis=-1, keepdims=True)
    pre_scale = jnp.where(row_has_huge, 2.0**-70, 1.0)
    eps_scaled = jnp.where(row_has_huge, 0.0, rms_eps)
    y_scaled = y_f32 * pre_scale
    rstd_scaled = jax.lax.rsqrt(
        jnp.mean(jnp.square(y_scaled), axis=-1, keepdims=True) + eps_scaled
    )
    w_f32 = rms_scale.astype(jnp.float32)
    if w_f32.ndim == 2:
      w_f32 = w_f32[None, :, None, :] if head_major else w_f32[None, None, :, :]
    y_f32 = (y_scaled * rstd_scaled) * w_f32
  if out_gate is not None:
    # Muir canonically applies SiLU gating to the normalized readout.
    y_f32 = y_f32 * jax.nn.silu(out_gate.astype(jnp.float32))
  return y_f32.astype(orig_dtype)


def muir_sequential(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    *,
    init_state: Array | None = None,
    output_final_state: bool = False,
    accum_dtype: jax.typing.DTypeLike = jnp.float32,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> tuple[Array, Array | None]:
  """Evaluates the exact token-sequential Muir recurrence in ``accum_dtype``.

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
    output_final_state: When ``True``, returns the final recurrent state in
      ``accum_dtype``; otherwise returns ``None``.
    accum_dtype: Floating-point dtype for state storage and scan accumulation
      (defaults to ``jnp.float32``; set ``jnp.float64`` for x64 oracle tests).
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm.
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True``, inputs use ``[B, H, T, D]`` layout; when
      ``False``, ``[B, T, H, D]`` layout.

  Returns:
    ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and dtype, and
    ``s_final`` is ``[B, H, K, V]`` in ``accum_dtype`` if
    ``output_final_state`` else ``None``.
  """
  if q_hat.ndim != 4:
    raise ValueError(
        f"Expected 4D sequence inputs, got q_hat.shape={q_hat.shape}."
    )
  if head_major:
    batch, num_heads, seq_len, d_k = q_hat.shape
  else:
    batch, seq_len, num_heads, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  out_dtype = v_hat.dtype

  if init_state is None:
    s_init = jnp.zeros((batch, num_heads, d_k, d_v), dtype=accum_dtype)
  else:
    s_init = init_state.astype(accum_dtype)

  if seq_len == 0:
    empty_shape = (
        (batch, num_heads, 0, d_v) if head_major else (batch, 0, num_heads, d_v)
    )
    empty_out = jnp.zeros(empty_shape, dtype=out_dtype)
    return empty_out, (s_init if output_final_state else None)

  perm_in = (2, 0, 1, 3) if head_major else (1, 0, 2, 3)

  def _to_time_major(x: Array) -> Array:
    return jnp.transpose(x.astype(accum_dtype), perm_in)

  xs = (
      _to_time_major(q_hat),
      _to_time_major(k),
      _to_time_major(k_hat),
      _to_time_major(v_hat),
      _to_time_major(log_alpha),
  )

  # Single token step of the Muir recurrence (Gangavarapu et al., 2026, Eq. 8):
  #   S_dec = Diag(alpha_t) S_{t-1}
  #   S_t   = (I - k_t^T k_hat_t) S_dec + k_t^T v_hat_t
  #         = S_dec + k_t^T (v_hat_t - k_hat_t S_dec)
  #   o_t   = q_hat_t S_t
  def _step(
      s_prev: Array, token_inputs: tuple[Array, ...]
  ) -> tuple[Array, Array]:
    qh_t, k_t, kh_t, vh_t, log_a_t = token_inputs
    alpha_t = jnp.exp(clamp_nonpositive(log_a_t))
    s_dec = alpha_t[..., :, None] * s_prev
    proj = jnp.einsum(
        "bhk,bhkv->bhv",
        kh_t,
        s_dec,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=accum_dtype,
    )
    v_tilde_t = vh_t - proj
    s_next = s_dec + k_t[..., :, None] * v_tilde_t[..., None, :]
    out_t = jnp.einsum(
        "bhk,bhkv->bhv",
        qh_t,
        s_next,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=accum_dtype,
    )
    return s_next, out_t

  s_final, out_tm = jax.lax.scan(_step, s_init, xs)
  perm_out = (1, 2, 0, 3) if head_major else (1, 0, 2, 3)
  out = jnp.transpose(out_tm, perm_out).astype(out_dtype)
  out = apply_output_epilogue(
      out,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
  )
  return out, (s_final if output_final_state else None)
