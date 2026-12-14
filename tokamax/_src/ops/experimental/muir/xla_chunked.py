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
"""Pure-JAX chunkwise parallel solver for Muir linear attention.

Uses division-free boundary pivoting over a binary tree rooted at 8x8 leaves
and recursive 2x2 block-triangular inversion of T = I + L_strict. Recurrent
state updates always stay in float32 with HIGHEST matmul precision.

Large cumulative decays |lam| introduce minor prefix-sum cancellation (~3e-5
at |lam| ~ 1e3); inputs are clamped to [MIN_LOG_ALPHA, 0.0] before chunking.
"""

import dataclasses
from typing import Annotated, Any, ClassVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src import pydantic as pydantic_lib
from tokamax._src.ops import op
from tokamax._src.ops.experimental.muir import base
from tokamax._src.ops.experimental.muir import reference
from tokamax._src.ops.experimental.muir import xla_chunked_tree
from typing_extensions import override

_LEAF_SIZE = xla_chunked_tree.LEAF_SIZE


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Execution configuration for pure-JAX chunked Muir attention.

  Attributes:
    chunk_size: Power-of-two chunk length >= 8 (default 256).
    high_prec: Optional precision override. ``None`` uses float32/HIGHEST for
      float32 inputs and bfloat16/DEFAULT for bfloat16 inputs.
  """

  chunk_size: Annotated[
      pydantic_lib.PowerOfTwo, pydantic.Field(ge=_LEAF_SIZE)
  ] = 256
  high_prec: bool | None = None


def _validate_chunk_size(chunk_size: int) -> None:
  if chunk_size < _LEAF_SIZE or (chunk_size & (chunk_size - 1)) != 0:
    raise NotImplementedError(
        f"xla_chunked requires power-of-two chunk_size >= {_LEAF_SIZE},"
        f" got {chunk_size}."
    )


def muir_xla_chunked(
    q_hat: jax.Array,
    k: jax.Array,
    k_hat: jax.Array,
    v_hat: jax.Array,
    log_alpha: jax.Array,
    *,
    init_state: jax.Array | None = None,
    output_final_state: bool = False,
    chunk_size: int = 256,
    high_prec: bool | None = None,
    rms_scale: jax.Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: jax.Array | None = None,
    head_major: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Evaluates Muir linear attention chunkwise in pure JAX."""
  _validate_chunk_size(chunk_size)

  if head_major:
    batch, num_heads, seq_len, d_k = q_hat.shape
  else:
    batch, seq_len, num_heads, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  out_dtype = v_hat.dtype
  operand_dtype = jnp.result_type(
      q_hat.dtype, k.dtype, k_hat.dtype, v_hat.dtype
  )
  use_high_prec = (
      (operand_dtype != jnp.bfloat16) if high_prec is None else high_prec
  )
  work_dtype = jnp.float32 if use_high_prec else operand_dtype

  s_init = (
      jnp.zeros((batch, num_heads, d_k, d_v), dtype=jnp.float32)
      if init_state is None
      else init_state.astype(jnp.float32)
  )
  if seq_len == 0:
    empty_shape = (
        (batch, num_heads, 0, d_v) if head_major else (batch, 0, num_heads, d_v)
    )
    empty_out = jnp.zeros(empty_shape, dtype=out_dtype)
    return empty_out, (s_init if output_final_state else None)

  rem = seq_len % chunk_size
  pad_t = 0 if rem == 0 else (chunk_size - rem)
  if pad_t > 0:
    pad_spec = (
        ((0, 0), (0, 0), (0, pad_t), (0, 0))
        if head_major
        else ((0, 0), (0, pad_t), (0, 0), (0, 0))
    )
    q_hat = jnp.pad(q_hat, pad_spec)
    k = jnp.pad(k, pad_spec)
    k_hat = jnp.pad(k_hat, pad_spec)
    v_hat = jnp.pad(v_hat, pad_spec)
    log_alpha = jnp.pad(log_alpha, pad_spec)

  padded_len = seq_len + pad_t
  num_chunks = padded_len // chunk_size

  def _to_chunk_major(t: jax.Array) -> jax.Array:
    if head_major:
      return jnp.moveaxis(
          t.reshape(batch, num_heads, num_chunks, chunk_size, t.shape[-1]),
          2,
          0,
      )
    return jnp.transpose(
        t.reshape(batch, num_chunks, chunk_size, num_heads, t.shape[-1]),
        (1, 0, 3, 2, 4),
    )

  qh_c = _to_chunk_major(q_hat)
  k_c = _to_chunk_major(k)
  kh_c = _to_chunk_major(k_hat)
  vh_c = _to_chunk_major(v_hat)
  loga_c = reference.clamp_log_alpha(_to_chunk_major(log_alpha))

  ones_tril = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.float32))
  eye_k = jnp.eye(d_k, dtype=jnp.float32)

  # Evaluate per-chunk triangular solves and intra-chunk operators inside a
  # checkpointed scan so peak intra-chunk matrix memory stays O(B * H * C^2)
  # rather than O(B * H * T * C).
  @jax.checkpoint
  def _scan_step(
      state: jax.Array,
      xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array]:
    qh_i, k_i, kh_i, vh_i, loga_i = xs
    # Lower-triangular matmul runs on the TPU MXU/tensor cores rather than a
    # serial vector-unit prefix scan (jnp.cumsum) along the chunk axis.
    lam = xla_chunked_tree.dot(
        jnp.broadcast_to(ones_tril, (batch, num_heads, chunk_size, chunk_size)),
        loga_i,
        high_prec=True,
        out_dtype=jnp.float32,
    )
    pi = jnp.exp(reference.clamp_nonpositive(lam))
    rhs = jnp.concatenate(
        [
            vh_i.astype(work_dtype),
            (kh_i.astype(jnp.float32) * pi).astype(work_dtype),
        ],
        axis=-1,
    )
    m_mat, z_sol = xla_chunked_tree.build_and_solve(
        qh_i, k_i, kh_i, lam, rhs, work_dtype, use_high_prec
    )

    q_hat_pi = qh_i.astype(jnp.float32) * pi
    pi_end = pi[..., -1, :]
    k_tilde = (
        k_i.astype(jnp.float32)
        * jnp.exp(reference.clamp_nonpositive(lam[..., -1:, :] - lam))
    ).astype(work_dtype)

    prop = xla_chunked_tree.dot(
        jnp.concatenate([m_mat, jnp.swapaxes(k_tilde, -1, -2)], axis=-2),
        z_sol,
        high_prec=use_high_prec,
        out_dtype=jnp.float32,
    )
    mu = prop[..., :chunk_size, :d_v]
    k_tilde_u = prop[..., chunk_size:, :d_v]
    my = prop[..., :chunk_size, d_v:]
    k_tilde_y = prop[..., chunk_size:, d_v:]

    # Keep state propagator a_state and carried state S in float32/HIGHEST so
    # near-unit retentions (e.g. >0.998) do not round to 1.0 in bfloat16.
    a_state = pi_end[..., None] * eye_k - k_tilde_y
    p_read_out = (q_hat_pi - my).astype(work_dtype)

    chunk_out = (
        xla_chunked_tree.dot(
            p_read_out, state, high_prec=use_high_prec, out_dtype=jnp.float32
        )
        + mu
    ).astype(out_dtype)
    next_state = (
        xla_chunked_tree.dot(
            a_state, state, high_prec=True, out_dtype=jnp.float32
        )
        + k_tilde_u
    )
    return next_state, chunk_out

  s_final, out_c = jax.lax.scan(
      _scan_step, s_init, (qh_c, k_c, kh_c, vh_c, loga_c)
  )
  if head_major:
    out = jnp.moveaxis(out_c, 0, 2).reshape(batch, num_heads, padded_len, d_v)[
        :, :, :seq_len, :
    ]
  else:
    out = jnp.transpose(out_c, (1, 0, 3, 2, 4)).reshape(
        batch, padded_len, num_heads, d_v
    )[:, :seq_len, :, :]
  out = reference.apply_output_epilogue(
      out,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
  )
  return out, (s_final if output_final_state else None)


@dataclasses.dataclass(frozen=True)
class XlaChunkedMuirAttention(base.MuirAttention[Config, Any]):
  """Pure-JAX chunkwise parallel Muir attention backend."""

  config_cls: ClassVar[type[Config]] = Config

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    chunk_size = ba.arguments.get("chunk_size")
    high_prec = ba.arguments.get("high_prec")
    resolved_chunk = 256 if chunk_size is None else chunk_size
    _validate_chunk_size(resolved_chunk)
    return Config(
        chunk_size=resolved_chunk,
        high_prec=high_prec,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    return {self._get_heuristics_config(ba)}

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
      config: Config,
  ) -> tuple[base.Output, None]:
    del return_residuals
    resolved_chunk = config.chunk_size if chunk_size is None else chunk_size
    resolved_prec = config.high_prec if high_prec is None else high_prec
    out, s_final = muir_xla_chunked(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=resolved_chunk,
        high_prec=resolved_prec,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
    return (out, s_final), None
