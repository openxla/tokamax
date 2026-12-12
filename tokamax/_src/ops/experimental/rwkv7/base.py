# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Base operator class for RWKV-7 (DPLR Delta Rule)."""

# Dimensions.
#   B      batch size
#   T      sequence length (nt * tt)
#   H      number of attention heads
#   K      key head dimension
#   V      value head dimension
#   tt     sequence chunk tile extent (chunk_size)
#   nt     grid extent over T: nt = T // tt

import dataclasses
import math
from typing import Any, TypeAlias

import jax
from jax import ad_checkpoint
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src import shape
from tokamax._src.ops import op
from tokamax._src.ops.experimental.rwkv7 import cp_utils
from typing_extensions import override

# pylint: disable=invalid-name

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
Output: TypeAlias = tuple[
    Float[Array, "B T H V"], Float[Array, "B H K V"] | None
]
Residuals: TypeAlias = tuple[Array, ...] | None

_CHUNK_SIZE = 64


def call_with_remat_vjp(
    op_self: "Rwkv7[Any]", *args: Any, **kwargs: Any
) -> Output:
  """Calls `op_self` with `optimize_remat=False` so `checkpoint_name` holds."""
  if not op_self.supports_symbolic_shapes and shape.contains_symbolic_shape(
      (args, kwargs)
  ):
    raise NotImplementedError("This op does not support symbolic shapes.")
  bind_kwargs = dict(kwargs)
  bind_kwargs.pop("return_residuals", None)
  ba = op_self.bind(*args, return_residuals=False, **bind_kwargs)
  if not (op_self.bypass_device_check or op.config_lib.cross_compile.value):
    devices = op.infer_devices(ba) or {op.backend.get_default_device()}
    for device in devices:
      if not op_self.supported_on(device):
        raise NotImplementedError(f"Not supported on {device.device_kind}.")
  config = ba.default_config
  args_flat, args_tree = jax.tree.flatten((ba.args, ba.kwargs))
  is_array = lambda x: isinstance(x, (jax.Array, np.ndarray))
  array_idxs = {i for i, x in enumerate(args_flat) if is_array(x)}
  arrays = [x for i, x in enumerate(args_flat) if i in array_idxs]
  other = [x for i, x in enumerate(args_flat) if i not in array_idxs]

  def unflatten_inputs(arrs: tuple[jax.Array, ...]):
    arr_it = iter(arrs)
    oth_it = iter(other)
    merged = [
        next(arr_it) if i in array_idxs else next(oth_it)
        for i in range(len(args_flat))
    ]
    return args_tree.unflatten(merged)

  def f(*arrs: jax.Array) -> Output:
    call_args, call_kwargs = unflatten_inputs(arrs)
    call_kwargs["return_residuals"] = False
    return op_self._fwd(*call_args, config=config, **call_kwargs)[0]  # pylint: disable=protected-access

  def fwd(*arrs: jax.Array):
    call_args, call_kwargs = unflatten_inputs(arrs)
    call_kwargs["return_residuals"] = True
    out, res = op_self._fwd(*call_args, config=config, **call_kwargs)  # pylint: disable=protected-access
    return out, op.Residuals(call_args, call_kwargs, out, res)

  def bwd(full_res: op.Residuals, dout: Output):
    call_args = full_res.args
    call_kwargs = dict(full_res.kwargs)
    call_kwargs.pop("return_residuals", None)
    assert op_self.vjp is not None
    grads = op_self.vjp(
        full_res.residuals, full_res.out, dout, *call_args, **call_kwargs
    )
    grads_ba = ba.signature.bind_partial(**grads)
    in_args = ba.signature.bind_partial(*call_args, **call_kwargs).arguments
    for k_name, v_val in in_args.items():
      if (dv := grads_ba.arguments.get(k_name)) is None:
        zeros_like = lambda x: jnp.zeros_like(x) if is_array(x) else x
        grads_ba.arguments[k_name] = jax.tree.map(zeros_like, v_val)
      else:
        grads_ba.arguments[k_name] = jax.tree.map(lambda _, g: g, v_val, dv)
    dargs = jax.tree.map(lambda _, g: g, call_args, grads_ba.args)
    return tuple(
        x for x in jax.tree.leaves((dargs, grads_ba.kwargs)) if is_array(x)
    )

  f_vjp = jax.custom_vjp(f)
  f_vjp.defvjp(fwd, bwd, optimize_remat=False)
  return f_vjp(*arrays)


def _chunkify(x: jax.Array, B: int, nt: int, tt: int) -> jax.Array:
  # [B, T, H, ...] -> [B, H, nt, tt, ...]
  _, _, H, *rest = x.shape
  x = x.reshape((B, nt, tt, H, *rest))
  perm = (0, 3, 1, 2) + tuple(range(4, x.ndim))
  return jnp.transpose(x, perm)


def _move_nt_front(x: jax.Array) -> jax.Array:
  return jnp.moveaxis(x, 2, 0)


def _mm(x: jax.Array, y: jax.Array) -> jax.Array:
  # Pin HIGHEST precision on f32 contractions so TPU MXU does not downcast
  # reference matmuls to bf16.
  return jnp.matmul(
      x,
      y,
      preferred_element_type=jnp.float32,
      precision=jax.lax.Precision.HIGHEST,
  )


def _scan_body(
    s: jax.Array, chunk_inputs: tuple[Any, ...]
) -> tuple[jax.Array, jax.Array]:
  (
      q_i,
      k_i,
      v_i,
      beta_i,
      gk_cs_i,
      aqk_i,
      aqb_i,
      u_i,
      w_i,
      from_s0_i,
      keep_i,
      s0_keep_i,
  ) = chunk_inputs
  v2_i = u_i + _mm(w_i, s)
  o_1 = _mm(aqk_i, v_i)
  o_2 = _mm(aqb_i, v2_i)
  o_3 = _mm(q_i * jnp.exp(jnp.minimum(gk_cs_i, 0.0)), s) * from_s0_i
  o_i = o_1 + o_2 + o_3
  g_last = gk_cs_i[-1]
  decay_last = jnp.exp(jnp.minimum(g_last[None, :] - gk_cs_i, 0.0)) * keep_i
  s_new = (
      s * (jnp.exp(jnp.minimum(g_last, 0.0))[:, None] * s0_keep_i)
      + _mm((k_i * decay_last).T, v_i)
      + _mm((beta_i * decay_last).T, v2_i)
  )
  return s_new.astype(s.dtype), o_i.astype(u_i.dtype)


def _intra_chunk_one_plain(
    q_i: jax.Array,
    k_i: jax.Array,
    v_i: jax.Array,
    alpha_i: jax.Array,
    beta_i: jax.Array,
    gk_i: jax.Array,
    gk_cs_i: jax.Array,
    rs_i: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  tt, _ = q_i.shape
  _, V = v_i.shape
  row_idx = jnp.arange(tt)[:, None]
  col_idx = jnp.arange(tt)[None, :]
  seg = jnp.cumsum(rs_i.astype(jnp.float32), axis=0)
  same = (seg[:, None] == seg[None, :]).astype(jnp.float32)
  incl_causal = (col_idx <= row_idx).astype(jnp.float32) * same
  strict_causal = (col_idx < row_idx).astype(jnp.float32) * same
  from_s0 = (seg == 0.0).astype(jnp.float32)[:, None]
  seg_last = seg[tt - 1]
  keep = (seg == seg_last).astype(jnp.float32)[:, None]
  s0_keep = (seg_last == 0.0).astype(jnp.float32)

  decay_incl = jnp.exp(
      jnp.minimum(gk_cs_i[:, None, :] - gk_cs_i[None, :, :], 0.0)
  )
  aqk = (
      jnp.sum(q_i[:, None, :] * k_i[None, :, :] * decay_incl, axis=-1)
      * incl_causal
  )
  aqb = (
      jnp.sum(q_i[:, None, :] * beta_i[None, :, :] * decay_incl, axis=-1)
      * incl_causal
  )

  gk_excl = gk_cs_i - gk_i
  decay_excl = jnp.exp(
      jnp.minimum(gk_excl[:, None, :] - gk_cs_i[None, :, :], 0.0)
  )
  a_ab = (
      jnp.sum(alpha_i[:, None, :] * beta_i[None, :, :] * decay_excl, axis=-1)
      * strict_causal
  )
  a_ak = (
      jnp.sum(alpha_i[:, None, :] * k_i[None, :, :] * decay_excl, axis=-1)
      * strict_causal
  )

  eye = jnp.eye(tt, dtype=jnp.float32)
  a_ab_f32 = a_ab.astype(jnp.float32)
  p = eye + a_ab_f32
  curr = a_ab_f32
  num_doubling_steps = max(0, math.ceil(math.log2(tt)) - 1)
  for _ in range(num_doubling_steps):
    curr = _mm(curr, curr)
    p = _mm(p, eye + curr)
  a_ab_inv = p

  ak_v = _mm(a_ak, v_i)
  decayed_alpha = jnp.exp(jnp.minimum(gk_excl, 0.0)) * alpha_i * from_s0
  merged_rhs = jnp.concat([ak_v, decayed_alpha], axis=-1)
  merged_uw = _mm(a_ab_inv, merged_rhs)
  u_i = merged_uw[:, :V]
  w_i = merged_uw[:, V:]

  return (
      aqk.astype(q_i.dtype),
      aqb.astype(q_i.dtype),
      u_i.astype(q_i.dtype),
      w_i.astype(q_i.dtype),
      from_s0,
      keep,
      s0_keep,
  )


def _reference_local(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    gk: jax.Array,
    *,
    chunk_size: int = _CHUNK_SIZE,
    scale: float | None = None,
    initial_state: jax.Array | None = None,
    output_final_state: bool = False,
    segment_ids: jax.Array | None = None,
    reset: jax.Array | None = None,
) -> Output:
  """Local (single-rank) pure-JAX RWKV-7 reference."""
  B, T, H, K = q.shape
  _, _, _, V = v.shape
  tt = chunk_size
  nt = T // tt
  if scale is None:
    scale = float(K**-0.5)

  if segment_ids is not None:
    reset_flags, pad, _ = cp_utils.cp_canonicalize_segment_ids(
        segment_ids, has_initial_state=initial_state is not None
    )
    q, k, v, alpha, beta, gk = cp_utils.mask_padding_inputs(
        q, k, v, alpha, beta, gk, pad
    )
  elif reset is not None:
    reset_flags = reset.astype(jnp.bool_)
  else:
    reset_flags = jnp.zeros((B, T), dtype=jnp.bool_)

  q_c = _chunkify(q, B, nt, tt) * scale
  k_c = _chunkify(k, B, nt, tt)
  v_c = _chunkify(v, B, nt, tt)
  alpha_c = _chunkify(alpha, B, nt, tt)
  beta_c = _chunkify(beta, B, nt, tt)
  gk_c = _chunkify(gk, B, nt, tt)
  gk_cs_c = jnp.cumsum(gk_c, axis=-2)
  rs_c = jnp.broadcast_to(reset_flags.reshape(B, 1, nt, tt), (B, H, nt, tt))

  vmap_intra = jax.vmap(jax.vmap(jax.vmap(_intra_chunk_one_plain)))
  aqk, aqb, u, w, from_s0, keep, s0_keep = vmap_intra(
      q_c, k_c, v_c, alpha_c, beta_c, gk_c, gk_cs_c, rs_c
  )

  (
      q_s,
      k_s,
      v_s,
      beta_s,
      gk_cs_s,
      aqk_s,
      aqb_s,
      u_s,
      w_s,
      from_s0_s,
      keep_s,
      s0_keep_s,
  ) = map(
      _move_nt_front,
      (
          q_c,
          k_c,
          v_c,
          beta_c,
          gk_cs_c,
          aqk,
          aqb,
          u,
          w,
          from_s0,
          keep,
          s0_keep,
      ),
  )

  scan_body_batched = jax.vmap(jax.vmap(_scan_body))

  if initial_state is None:
    s0 = jnp.zeros((B, H, K, V), dtype=jnp.float32)
  else:
    s0 = initial_state.astype(jnp.float32)

  s_final, o_stacked = jax.lax.scan(
      scan_body_batched,
      s0,
      (
          q_s,
          k_s,
          v_s,
          beta_s,
          gk_cs_s,
          aqk_s,
          aqb_s,
          u_s,
          w_s,
          from_s0_s,
          keep_s,
          s0_keep_s,
      ),
  )
  o = jnp.moveaxis(o_stacked, 0, 2)
  o = jnp.transpose(o, (0, 2, 3, 1, 4)).reshape(B, T, H, V).astype(q.dtype)
  final_state = s_final.astype(q.dtype) if output_final_state else None
  return o, final_state


@jaxtyping.jaxtyped
def rwkv7_reference(
    q: Float[Array, "B T H K"],
    k: Float[Array, "B T H K"],
    v: Float[Array, "B T H V"],
    alpha: Float[Array, "B T H K"],
    beta: Float[Array, "B T H K"],
    gk: Float[Array, "B T H K"],
    *,
    chunk_size: int = _CHUNK_SIZE,
    scale: float | None = None,
    initial_state: Float[Array, "B H K V"] | None = None,
    output_final_state: bool = False,
    segment_ids: Int[Array, "B T"] | None = None,
    residual_checkpoint_name: str | None = None,
    context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
) -> tuple[Float[Array, "B T H V"], Float[Array, "B H K V"] | None]:
  """Reference implementation of RWKV-7 DPLR delta rule recurrence."""
  return Rwkv7()(
      q,
      k,
      v,
      alpha,
      beta,
      gk,
      chunk_size=chunk_size,
      scale=scale,
      initial_state=initial_state,
      output_final_state=output_final_state,
      segment_ids=segment_ids,
      residual_checkpoint_name=residual_checkpoint_name,
      context_parallel_metadata=context_parallel_metadata,
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rwkv7Vjp[C](op.Op[Any, dict[str, Any], None, C, None]):
  """Reference VJP operator for RWKV-7."""

  supports_symbolic_shapes = False

  @override
  def _fwd(
      self,
      residuals: Residuals,
      out: Output | Float[Array, "B T H V"],
      dout: Output | Float[Array, "B T H V"],
      q: Float[Array, "B T H K"],
      k: Float[Array, "B T H K"],
      v: Float[Array, "B T H V"],
      alpha: Float[Array, "B T H K"],
      beta: Float[Array, "B T H K"],
      gk: Float[Array, "B T H K"],
      *,
      chunk_size: int = _CHUNK_SIZE,
      scale: float | None = None,
      initial_state: Float[Array, "B H K V"] | None = None,
      output_final_state: bool = False,
      segment_ids: Int[Array, "B T"] | None = None,
      residual_checkpoint_name: str | None = None,
      context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
      return_residuals: bool = False,
      config: C | None = None,
  ) -> tuple[dict[str, Any], None]:
    del residuals, out, residual_checkpoint_name, return_residuals, config
    if isinstance(dout, tuple):
      grad_out, grad_final_state = dout
    else:
      grad_out, grad_final_state = dout, None

    base_op = Rwkv7(vjp=None)
    if initial_state is not None:

      def fwd_with_state(q_, k_, v_, alpha_, beta_, gk_, s0_):
        (o, s_final), _ = base_op._fwd(
            q_,
            k_,
            v_,
            alpha_,
            beta_,
            gk_,
            chunk_size=chunk_size,
            scale=scale,
            initial_state=s0_,
            output_final_state=output_final_state,
            segment_ids=segment_ids,
            context_parallel_metadata=context_parallel_metadata,
            return_residuals=False,
        )
        return o, s_final

      (_, s_final_out), vjp_fn = jax.vjp(
          fwd_with_state, q, k, v, alpha, beta, gk, initial_state
      )
      cotangent_s = (
          grad_final_state
          if (output_final_state and grad_final_state is not None)
          else (jnp.zeros_like(s_final_out) if output_final_state else None)
      )
      dq, dk, dv, dalpha, dbeta, dgk, d_s0 = vjp_fn((grad_out, cotangent_s))
      return {
          "q": dq,
          "k": dk,
          "v": dv,
          "alpha": dalpha,
          "beta": dbeta,
          "gk": dgk,
          "initial_state": d_s0,
      }, None

    def fwd_no_state(q_, k_, v_, alpha_, beta_, gk_):
      (o, s_final), _ = base_op._fwd(
          q_,
          k_,
          v_,
          alpha_,
          beta_,
          gk_,
          chunk_size=chunk_size,
          scale=scale,
          initial_state=None,
          output_final_state=output_final_state,
          segment_ids=segment_ids,
          context_parallel_metadata=context_parallel_metadata,
          return_residuals=False,
      )
      return o, s_final

    (_, s_final_out), vjp_fn = jax.vjp(fwd_no_state, q, k, v, alpha, beta, gk)
    cotangent_s = (
        grad_final_state
        if (output_final_state and grad_final_state is not None)
        else (jnp.zeros_like(s_final_out) if output_final_state else None)
    )
    dq, dk, dv, dalpha, dbeta, dgk = vjp_fn((grad_out, cotangent_s))
    return {
        "q": dq,
        "k": dk,
        "v": dv,
        "alpha": dalpha,
        "beta": dbeta,
        "gk": dgk,
    }, None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rwkv7[C](op.Op[Any, Output, Residuals, C, None]):
  """Tokamax base operator for RWKV-7 (DPLR Delta Rule)."""

  supports_symbolic_shapes = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(self, "vjp", Rwkv7Vjp())

  @override
  def bind(
      self,
      q: Float[Array | AbstractArray, "B T H K"],
      k: Float[Array | AbstractArray, "B T H K"],
      v: Float[Array | AbstractArray, "B T H V"],
      alpha: Float[Array | AbstractArray, "B T H K"],
      beta: Float[Array | AbstractArray, "B T H K"],
      gk: Float[Array | AbstractArray, "B T H K"],
      *,
      chunk_size: int = _CHUNK_SIZE,
      scale: float | None = None,
      initial_state: Float[Array | AbstractArray, "B H K V"] | None = None,
      output_final_state: bool = False,
      segment_ids: Int[Array | AbstractArray, "B T"] | None = None,
      residual_checkpoint_name: str | None = None,
      context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    if q.ndim != 4:
      raise ValueError(f"`q` must be rank 4 [B, T, H, K], got shape {q.shape}.")
    B, T, H, K = q.shape
    for name, tensor in (
        ("k", k),
        ("alpha", alpha),
        ("beta", beta),
        ("gk", gk),
    ):
      if tensor.shape != (B, T, H, K):
        raise ValueError(
            f"`{name}` must have shape {(B, T, H, K)}, got {tensor.shape}."
        )
    if v.ndim != 4 or v.shape[:3] != (B, T, H):
      raise ValueError(
          f"`v` must have shape ({B}, {T}, {H}, V), got {v.shape}."
      )
    _, _, _, V = v.shape
    if initial_state is not None and initial_state.shape != (B, H, K, V):
      raise ValueError(
          f"`initial_state` must have shape {(B, H, K, V)}, got"
          f" {initial_state.shape}."
      )
    if segment_ids is not None and segment_ids.shape != (B, T):
      raise ValueError(
          f"`segment_ids` must have shape {(B, T)}, got {segment_ids.shape}."
      )
    if T <= 0:
      raise ValueError(f"seq_len must be positive, got {T}.")
    eff_t = T
    if (
        context_parallel_metadata is not None
        and context_parallel_metadata.cp_size > 1
    ):
      cp_mode = context_parallel_metadata.cp_mode
      if cp_mode == "head" or (
          cp_mode == "auto" and H % context_parallel_metadata.cp_size == 0
      ):
        eff_t = T * context_parallel_metadata.cp_size
    if chunk_size <= 0 or eff_t % chunk_size != 0:
      raise ValueError(
          f"seq_len ({eff_t}) must be divisible by chunk_size ({chunk_size})."
      )
    if scale is None:
      scale = float(K**-0.5)
    return super().bind(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        segment_ids=segment_ids,
        residual_checkpoint_name=residual_checkpoint_name,
        context_parallel_metadata=context_parallel_metadata,
        return_residuals=return_residuals,
    )

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q: Float[Array, "B T H K"],
      k: Float[Array, "B T H K"],
      v: Float[Array, "B T H V"],
      alpha: Float[Array, "B T H K"],
      beta: Float[Array, "B T H K"],
      gk: Float[Array, "B T H K"],
      *,
      chunk_size: int = _CHUNK_SIZE,
      scale: float | None = None,
      initial_state: Float[Array, "B H K V"] | None = None,
      output_final_state: bool = False,
      segment_ids: Int[Array, "B T"] | None = None,
      residual_checkpoint_name: str | None = None,
      context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
      return_residuals: bool = False,
      config: C | None = None,
  ) -> tuple[Output, Residuals]:
    del config
    B, T, H, K = q.shape
    _, _, _, V = v.shape
    tt = chunk_size
    nt = T // tt
    if context_parallel_metadata is not None:
      o, final_state = cp_utils.apply_context_parallel(
          _reference_local,
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          cp_metadata=context_parallel_metadata,
          initial_state=initial_state,
          output_final_state=output_final_state,
          segment_ids=segment_ids,
          chunk_size=chunk_size,
          scale=scale,
      )
    else:
      o, final_state = _reference_local(
          q,
          k,
          v,
          alpha,
          beta,
          gk,
          chunk_size=chunk_size,
          scale=scale,
          initial_state=initial_state,
          output_final_state=output_final_state,
          segment_ids=segment_ids,
      )

    if residual_checkpoint_name is not None:
      o = ad_checkpoint.checkpoint_name(o, name=residual_checkpoint_name)
      if final_state is not None:
        final_state = ad_checkpoint.checkpoint_name(
            final_state, name=residual_checkpoint_name
        )

    if return_residuals:
      residuals = (
          jnp.zeros((B, H, nt, tt, tt), dtype=q.dtype),
          jnp.zeros((B, H, nt, tt, V), dtype=jnp.float32),
          jnp.zeros((B, H, nt, V, K), dtype=jnp.float32),
      )
      return (o, final_state), residuals
    return (o, final_state), None
