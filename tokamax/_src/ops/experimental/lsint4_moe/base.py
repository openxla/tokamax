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
"""Base operator class and XLA reference for LSINT4 MoE."""

from typing import Any, override

import jax
from jax import lax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, Shaped  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.lsint4_moe import codec

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray | np.ndarray

_TILE_K = 256
_TILE_N = 512


def _reshape(
    x: Array | AbstractArray, new_shape: tuple[int, ...]
) -> Array | AbstractArray:
  if x.shape == new_shape:
    return x
  if isinstance(x, jax.ShapeDtypeStruct):
    return jax.ShapeDtypeStruct(new_shape, x.dtype)
  if isinstance(x, jax.core.ShapedArray):
    return jax.core.ShapedArray(new_shape, x.dtype)
  return x.reshape(new_shape)


def _normalize_row_scale(
    scale: Array | AbstractArray, experts: int, n_dim: int, name: str
) -> Array | AbstractArray:
  if scale.shape == (experts, n_dim):
    return scale
  if scale.shape == (experts, 1, n_dim):
    return _reshape(scale, (experts, n_dim))
  raise ValueError(
      f"Incompatible {name} shape {scale.shape}; expected"
      f" {(experts, n_dim)} or {(experts, 1, n_dim)}."
  )


def lsint4_moe_reference(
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
    offset_lut: jax.Array | None = None,
    expert_start: jax.Array | int = 0,
    routed_scale: float = 1.0,
    num_valid_tokens: jax.Array | int | None = None,
) -> jax.Array:
  """Pure-JAX XLA reference matching the LSINT4 MoE kernel semantics."""
  tokens, h_dim = hidden.shape
  e_local = w_gu_packed.shape[0]
  inter_dim = w_gu_scale.shape[-1] // 2

  est = jnp.asarray(expert_start, dtype=jnp.int32).reshape(())
  lut = (
      jnp.asarray(codec.DEFAULT_OFFSET_LUT, dtype=jnp.int32)
      if offset_lut is None
      else offset_lut.astype(jnp.int32)
  )

  # Decode packed LSINT4 weights dynamically using `offset_lut` to natural order.
  w_gu_f8 = codec.decode_packed_lsint4_jax(
      w_gu_packed, h_dim, 2 * inter_dim, lut, unpermute_gate_up_cols=True
  )
  w_dn_f8 = codec.decode_packed_lsint4_jax(
      w_dn_packed, inter_dim, h_dim, lut, unpermute_gate_up_cols=False
  )
  rs_gu = codec.permute_gate_up_cols_jax(
      w_gu_scale.astype(jnp.float32), codec.GROUP_SIZE, axis=-1, inverse=True
  )
  rs_dn = w_dn_scale.astype(jnp.float32)

  tok_idx = jnp.arange(tokens, dtype=jnp.int32)
  if num_valid_tokens is not None:
    n_valid = jnp.asarray(num_valid_tokens, dtype=jnp.int32).reshape(())
    valid_tok = tok_idx < n_valid
  else:
    valid_tok = jnp.ones((tokens,), dtype=jnp.bool_)

  x_bf = jnp.where(
      valid_tok[:, None], hidden.astype(jnp.bfloat16), jnp.bfloat16(0.0)
  )
  ids_loc = topk_ids.astype(jnp.int32) - est
  ws_f32 = (
      jnp.where(valid_tok[:, None], topk_weights.astype(jnp.float32), 0.0)
      * jnp.float32(routed_scale)
  )

  # Build [E, T] route weights summed across top-k slots.
  e_iota = jnp.arange(e_local, dtype=jnp.int32)[:, None, None]
  route_w = jnp.sum(
      jnp.where(ids_loc[None, :, :] == e_iota, ws_f32[None, :, :], 0.0), axis=-1
  )  # [E, T]

  per_expert_s_gu = s_gu is not None and s_gu.ndim == 2
  if s_gu is not None and s_gu.ndim == 1:
    x_scaled = (x_bf * s_gu.astype(jnp.bfloat16)[None, :]).astype(jnp.bfloat16)
    x_q_shared, x_sc_shared = codec.quantize_activations_fp8_jax(x_scaled)
  elif s_gu is None:
    x_q_shared, x_sc_shared = codec.quantize_activations_fp8_jax(x_bf)
  else:
    x_q_shared, x_sc_shared = None, None

  def _expert_step(e_idx, acc):
    if per_expert_s_gu:
      x_e = (x_bf * s_gu[e_idx].astype(jnp.bfloat16)[None, :]).astype(
          jnp.bfloat16
      )
      x_q, x_sc = codec.quantize_activations_fp8_jax(x_e)
    else:
      x_q, x_sc = x_q_shared, x_sc_shared

    gu_dot = jnp.matmul(
        x_q.astype(jnp.float32),
        w_gu_f8[e_idx].astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    )
    gu_scaled = gu_dot * (rs_gu[e_idx][None, :] * x_sc)
    gate, up = jnp.split(gu_scaled, 2, axis=-1)
    if s_dn is not None:
      sdn_e = s_dn[e_idx] if s_dn.ndim == 2 else s_dn
      up = up * sdn_e.astype(jnp.float32)[None, :]
    h_bf = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    h_q, h_sc = codec.quantize_activations_fp8_jax(h_bf)

    dn_dot = jnp.matmul(
        h_q.astype(jnp.float32),
        w_dn_f8[e_idx].astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    )
    y_e = (dn_dot * (rs_dn[e_idx][None, :] * h_sc)).astype(jnp.bfloat16)
    return acc + y_e.astype(jnp.float32) * route_w[e_idx][:, None]

  out_f32 = lax.fori_loop(
      0, e_local, _expert_step, jnp.zeros((tokens, h_dim), dtype=jnp.float32)
  )
  return out_f32.astype(jnp.bfloat16)


class Lsint4Moe[C](op.Op[Any, jax.Array, None, C, Any]):
  """Base operator interface for 4.50-bpw LSINT4 MoE."""

  @jaxtyping.jaxtyped
  def bind(
      self,
      hidden: Float[Array | AbstractArray, "tokens H"],
      topk_ids: Int[Array | AbstractArray, "tokens k"],
      topk_weights: Float[Array | AbstractArray, "tokens k"],
      w_gu_packed: Shaped[Array | AbstractArray, "E gu_tiles 2 72 128"],
      w_gu_scale: Float[Array | AbstractArray, "E *#s_gu two_i"],
      w_dn_packed: Shaped[Array | AbstractArray, "E dn_tiles 2 72 128"],
      w_dn_scale: Float[Array | AbstractArray, "E *#s_dn H"],
      *,
      s_gu: Float[Array | AbstractArray, "*#sgu_e H"] | None = None,
      s_dn: Float[Array | AbstractArray, "*#sdn_e I"] | None = None,
      offset_lut: Int[Array | AbstractArray, "16"] | None = None,
      expert_start: Int[Array | AbstractArray, "*#es"] | int = 0,
      routed_scale: float = 1.0,
      num_valid_tokens: Int[Array | AbstractArray, "*#nv"] | int | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds arguments for the LSINT4 MoE operator."""
    tokens, h_dim = hidden.shape
    if tokens <= 0:
      raise ValueError(f"tokens must be positive, got {tokens}.")
    if h_dim <= 0 or h_dim % _TILE_N != 0:
      raise ValueError(
          f"hidden size H={h_dim} must be a positive multiple of {_TILE_N}."
      )
    e_local = w_gu_packed.shape[0]
    if w_dn_packed.shape[0] != e_local:
      raise ValueError(
          f"Mismatched expert count: w_gu={e_local}, w_dn={w_dn_packed.shape[0]}."
      )
    if w_gu_packed.dtype not in (jnp.uint32, jnp.int32) or (
        w_dn_packed.dtype != w_gu_packed.dtype
    ):
      raise ValueError(
          "Packed LSINT4 weights must share dtype uint32 or int32, got"
          f" {w_gu_packed.dtype} and {w_dn_packed.dtype}."
      )

    two_i = w_gu_scale.shape[-1]
    if two_i % 2 != 0:
      raise ValueError(f"w_gu_scale last dim must be even, got {two_i}.")
    inter_dim = two_i // 2
    if inter_dim <= 0 or inter_dim % _TILE_N != 0:
      raise ValueError(
          f"inter_dim={inter_dim} must be a positive multiple of {_TILE_N}."
      )

    exp_gu_tiles = (h_dim // _TILE_K) * ((2 * inter_dim) // _TILE_N)
    exp_dn_tiles = (inter_dim // _TILE_K) * (h_dim // _TILE_N)
    if w_gu_packed.shape[1] != exp_gu_tiles:
      raise ValueError(
          f"Expected w_gu_packed tiles={exp_gu_tiles} for (H={h_dim},"
          f" I={inter_dim}), got {w_gu_packed.shape[1]}."
      )
    if w_dn_packed.shape[1] != exp_dn_tiles:
      raise ValueError(
          f"Expected w_dn_packed tiles={exp_dn_tiles} for (I={inter_dim},"
          f" H={h_dim}), got {w_dn_packed.shape[1]}."
      )

    w_gu_scale = _normalize_row_scale(w_gu_scale, e_local, two_i, "w_gu_scale")
    w_dn_scale = _normalize_row_scale(w_dn_scale, e_local, h_dim, "w_dn_scale")

    if s_gu is not None and s_gu.shape not in ((h_dim,), (e_local, h_dim)):
      raise ValueError(
          f"s_gu must have shape {(h_dim,)} or {(e_local, h_dim)}, got"
          f" {s_gu.shape}."
      )
    if s_dn is not None and s_dn.shape not in ((inter_dim,), (e_local, inter_dim)):
      raise ValueError(
          f"s_dn must have shape {(inter_dim,)} or {(e_local, inter_dim)}, got"
          f" {s_dn.shape}."
      )
    if offset_lut is not None and offset_lut.shape != (16,):
      raise ValueError(
          f"offset_lut must have shape (16,), got {offset_lut.shape}."
      )

    if isinstance(expert_start, int):
      expert_start = jnp.asarray(expert_start, dtype=jnp.int32)
    if isinstance(num_valid_tokens, int):
      num_valid_tokens = jnp.asarray(num_valid_tokens, dtype=jnp.int32)

    return super().bind(
        hidden=hidden,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w_gu_packed=w_gu_packed,
        w_gu_scale=w_gu_scale,
        w_dn_packed=w_dn_packed,
        w_dn_scale=w_dn_scale,
        s_gu=s_gu,
        s_dn=s_dn,
        offset_lut=offset_lut,
        expert_start=expert_start,
        routed_scale=routed_scale,
        num_valid_tokens=num_valid_tokens,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      hidden: Float[Array, "tokens H"],
      topk_ids: Int[Array, "tokens k"],
      topk_weights: Float[Array, "tokens k"],
      w_gu_packed: Shaped[Array, "E gu_tiles 2 72 128"],
      w_gu_scale: Float[Array, "E two_i"],
      w_dn_packed: Shaped[Array, "E dn_tiles 2 72 128"],
      w_dn_scale: Float[Array, "E H"],
      *,
      s_gu: Float[Array, "*#sgu_e H"] | None = None,
      s_dn: Float[Array, "*#sdn_e I"] | None = None,
      offset_lut: Int[Array, "16"] | None = None,
      expert_start: Int[Array, "*#es"] = 0,
      routed_scale: float = 1.0,
      num_valid_tokens: Int[Array, "*#nv"] | None = None,
      return_residuals: bool = False,
      config: C | None = None,
  ) -> tuple[jax.Array, None]:
    del config, return_residuals
    return (
        lsint4_moe_reference(
            hidden=hidden,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w_gu_packed=w_gu_packed,
            w_gu_scale=w_gu_scale,
            w_dn_packed=w_dn_packed,
            w_dn_scale=w_dn_scale,
            s_gu=s_gu,
            s_dn=s_dn,
            offset_lut=offset_lut,
            expert_start=expert_start,
            routed_scale=routed_scale,
            num_valid_tokens=num_valid_tokens,
        ),
        None,
    )
