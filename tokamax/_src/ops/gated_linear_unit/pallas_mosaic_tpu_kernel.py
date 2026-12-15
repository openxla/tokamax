# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Pallas Mosaic TPU kernel for the gated linear unit op."""

# Dimensions.
#   B                  leading batch dimensions
#   M                  collapsed batch and row dimension
#   K                  contraction dimension
#   N                  output feature dimension
#   M_hbm              hardware-aligned M extent (tail clamped by cdiv)
#   K_pad, N_pad       tile-aligned K and N extents
#   tm, tk, tn         tile extents along M, K, and N
#   nm, nk, nn         grid extents: cdiv(M_hbm, tm), K_pad // tk, N_pad // tn

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.extend as jex
import jax.numpy as jnp
from tokamax._src.ops.gated_linear_unit import base

_CORE_AXIS_NAME = "core"
_DOT_DIM_NUMS = (
    ((1,), (0,)),
    ((), ()),
)
_DOT_DIM_NUMS_TRANSPOSED_X = (
    ((0,), (0,)),
    ((), ()),
)


def compute_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
  dtype = jnp.dtype(dtype)
  return jnp.dtype(jnp.float32) if dtype == jnp.dtype(jnp.float16) else dtype


def align_up(val: int, alignment: int) -> int:
  return ((val + alignment - 1) // alignment) * alignment


_MAX_BATCHED_TILE_M = 16384
_BATCH_TILE_VMEM_FRACTION = 0.85


def estimate_vmem_bytes(
    tile_m: int,
    tile_k: int,
    tile_n: int,
    itemsize: int,
    *,
    single_k_step: bool,
    return_residuals: bool,
    fused_weights_3d: bool = False,
    cache_fused_w: bool = False,
) -> int:
  """Estimates VMEM bytes required by a tile configuration."""
  x_bytes = 2 * tile_m * tile_k * itemsize
  w_buffers = 4 + (4 if cache_fused_w else 2 if fused_weights_3d else 0)
  w_bytes = w_buffers * tile_k * tile_n * itemsize
  num_out = 3 if return_residuals else 1
  out_bytes = 2 * num_out * tile_m * tile_n * itemsize
  acc_bytes = 0 if single_k_step else (2 * tile_m * tile_n * 4)
  num_f32_values = 5 if return_residuals else 3
  body_bytes = num_f32_values * tile_m * tile_n * 4
  return x_bytes + w_bytes + out_bytes + acc_bytes + body_bytes


def _contract_tile(
    # Inputs.
    x_ref,  # [tm, tk], [tk, tm], or [tb, tk, tm] compute_dtype
    w_refs: tuple[Any, ...],  # ([tk, 2, tn],) or ([tk, tn], [tk, tn])
    *,
    dot_precision: tuple[jax.lax.Precision, jax.lax.Precision],
    transpose_x: bool,
) -> tuple[jax.Array, jax.Array]:
  """Contracts `x_ref` with gate and up weights on the MXU."""
  lhs = x_ref[...]
  if lhs.ndim == 3:
    lhs = jnp.concatenate([lhs[b] for b in range(lhs.shape[0])], axis=1)
  dim_nums = _DOT_DIM_NUMS_TRANSPOSED_X if transpose_x else _DOT_DIM_NUMS
  if len(w_refs) == 1:
    w_t = jnp.transpose(w_refs[0][...], (1, 0, 2))
    w_gate = w_t[0]
    w_up = w_t[1]
  else:
    w_gate = w_refs[0][...]
    w_up = w_refs[1][...]
  gate_prod = jax.lax.dot_general(
      lhs,
      w_gate,
      dimension_numbers=dim_nums,
      precision=dot_precision,
      preferred_element_type=jnp.float32,
  )
  up_prod = jax.lax.dot_general(
      lhs,
      w_up,
      dimension_numbers=dim_nums,
      precision=dot_precision,
      preferred_element_type=jnp.float32,
  )
  return gate_prod, up_prod


def _contains_logistic(jaxpr: jex.core.Jaxpr) -> bool:
  for eqn in jaxpr.eqns:
    if eqn.primitive is jex.core.primitives.logistic_p:
      return True
    if eqn.primitive is jex.core.primitives.jit_p and _contains_logistic(
        eqn.params["jaxpr"].jaxpr
    ):
      return True
  return False


def _read_jaxpr_atom(atom: Any, env: dict[Any, Any]) -> Any:
  return atom.val if isinstance(atom, jex.core.Literal) else env[atom]


def _eval_eqn_with_accurate_logistic(
    eqn: jex.core.JaxprEqn, invals: list[Any]
) -> list[Any]:
  """Evaluates one jaxpr equation, rewriting `logistic_p` accurately."""
  if eqn.primitive is jex.core.primitives.logistic_p:
    # Avoid tpu.logistic's tanh cancellation on negative f32 values.
    return [1.0 / (1.0 + jnp.exp(-invals[0]))]
  if eqn.primitive is jex.core.primitives.jit_p:
    return _eval_with_accurate_logistic(eqn.params["jaxpr"], *invals)
  bind_params = eqn.primitive.get_bind_params(eqn.params)
  with eqn.ctx.manager:
    outvals = eqn.primitive.bind(*invals, **bind_params)
  return outvals if eqn.primitive.multiple_results else [outvals]


def _eval_with_accurate_logistic(
    closed_jaxpr: jex.core.ClosedJaxpr, *args: jax.Array
) -> list[jax.Array]:
  """Evaluates `closed_jaxpr` with `1 / (1 + exp(-x))` for `logistic_p`."""
  env: dict[Any, Any] = dict(
      zip(closed_jaxpr.jaxpr.constvars, closed_jaxpr.consts, strict=True)
  )
  env.update(zip(closed_jaxpr.jaxpr.invars, args, strict=True))
  for eqn in closed_jaxpr.jaxpr.eqns:
    invals = [_read_jaxpr_atom(v, env) for v in eqn.invars]
    outvals = _eval_eqn_with_accurate_logistic(eqn, invals)
    for var, val in zip(eqn.outvars, outvals, strict=True):
      if not isinstance(var, jex.core.DropVar):
        env[var] = val
  return [_read_jaxpr_atom(v, env) for v in closed_jaxpr.jaxpr.outvars]


def _apply_activation(
    gate: jax.Array,
    activation: Callable[[jax.Array], jax.Array] | None,
) -> jax.Array:
  """Applies optional activation to `gate`."""
  if activation is None:
    return gate
  closed_jaxpr = jax.make_jaxpr(activation)(
      jax.ShapeDtypeStruct(gate.shape, gate.dtype)
  )
  if _contains_logistic(closed_jaxpr.jaxpr):
    return _eval_with_accurate_logistic(closed_jaxpr, gate)[0]
  return activation(gate)


def _store_residuals(
    gate: jax.Array,
    up: jax.Array,
    res_ref: Any,
    *,
    tb: int | None,
    tm: int,
) -> None:
  """Stores gate and up pre-activation residuals into `res_ref`."""
  gate_res = gate.astype(res_ref.dtype)
  up_res = up.astype(res_ref.dtype)
  if tb is not None:
    for b in range(tb):
      res_ref[0, b] = gate_res[b * tm : (b + 1) * tm]
      res_ref[1, b] = up_res[b * tm : (b + 1) * tm]
  else:
    res_ref[0] = gate_res
    res_ref[1] = up_res


def _store_glu_outputs(
    gate: jax.Array,
    up: jax.Array,
    *,
    # Outputs.
    out_ref,  # [tm, tn] or [tb, tm, tn] out_dtype
    res_ref: Any | None,
    activation: Callable[[jax.Array], jax.Array] | None,
) -> None:
  """Writes optional residuals, applies gating, and stores the output tile."""
  tb = out_ref.shape[0] if out_ref.ndim == 3 else None
  tm = out_ref.shape[1] if tb is not None else out_ref.shape[0]
  if res_ref is not None:
    _store_residuals(gate, up, res_ref, tb=tb, tm=tm)
  gate = _apply_activation(gate, activation)
  out = (gate * up).astype(out_ref.dtype)
  if tb is not None:
    for b in range(tb):
      out_ref[b] = out[b * tm : (b + 1) * tm]
  else:
    out_ref[...] = out


def use_n_major(
    *,
    nk: int,
    outer_m: int,
    nn: int,
    m_total: int,
    n_pad: int,
    num_cores: int,
    m_tiles: int | None = None,
) -> bool:
  """Returns whether N should be grid[0] (weight-stationary) without skew."""
  if nk != 1 or nn <= 1:
    return False
  if num_cores > 1 and outer_m < num_cores and nn >= num_cores:
    return True
  effective_m_tiles = outer_m if m_tiles is None else m_tiles
  if (nn - 1) * m_total >= (effective_m_tiles - 1) * 2 * n_pad:
    return False
  return nn % num_cores == 0 or outer_m % num_cores != 0


def uses_fused_w_cache(
    *,
    fused_weights_3d: bool,
    nk: int,
    n_major: bool,
    nn: int,
) -> bool:
  """Returns whether 3D fused weights are transposed once into VMEM scratch."""
  return fused_weights_3d and nk == 1 and (n_major or nn == 1)


def _glu_kernel(
    *refs,
    grid: tuple[int, ...],
    in_specs: list[pl.BlockSpec],
    out_specs: tuple[pl.BlockSpec, ...],
    activation: Callable[[jax.Array], jax.Array] | None,
    dot_precision: tuple[jax.lax.Precision, jax.lax.Precision],
    transpose_x: bool,
    cache_fused_w: bool,
    n_major: bool,
) -> None:
  """Pipelines single-K and multi-K GLU tiles between HBM and VMEM."""
  num_in = len(in_specs)
  num_out = len(out_specs)
  in_hbm_refs = refs[:num_in]
  out_hbm_refs = refs[num_in : num_in + num_out]
  scratch_refs = refs[num_in + num_out :]
  if cache_fused_w:
    w_cache = scratch_refs
    w_cache[2][0] = jnp.int32(-1)
    acc_refs = ()
  else:
    w_cache = None
    acc_refs = scratch_refs

  def body(step: pltpu.PipelineStep, *pipe_refs) -> None:
    x_ref = pipe_refs[0]
    w_refs = pipe_refs[1:num_in]
    out_ref, *res_refs = pipe_refs[num_in:]
    res_ref = res_refs[0] if res_refs else None
    store = functools.partial(
        _store_glu_outputs,
        out_ref=out_ref,
        res_ref=res_ref,
        activation=activation,
    )

    if w_cache is not None:
      w_gate_cache, w_up_cache, cached_j_ref = w_cache
      w_fused_ref = w_refs[0]
      j_i = step.index[0] if n_major else jnp.int32(0)

      @pl.when(cached_j_ref[0] != j_i)
      def _():
        w_t = jnp.transpose(w_fused_ref[...], (1, 0, 2))
        w_gate_cache[...] = w_t[0]
        w_up_cache[...] = w_t[1]
        cached_j_ref[0] = j_i

      w_refs = (w_gate_cache, w_up_cache)

    gate_prod, up_prod = _contract_tile(
        x_ref, w_refs, dot_precision=dot_precision, transpose_x=transpose_x
    )
    if not acc_refs:
      store(gate_prod, up_prod)
      return

    k_i = step.index[-1]
    gate_acc_ref, up_acc_ref = acc_refs

    @pl.when(k_i == 0)
    def _():
      gate_acc_ref[...] = gate_prod
      up_acc_ref[...] = up_prod

    @pl.when(k_i != 0)
    def _():
      gate_acc_ref[...] += gate_prod
      up_acc_ref[...] += up_prod

    @pl.when(k_i == grid[-1] - 1)
    def _():
      store(gate_acc_ref[...], up_acc_ref[...])

  dim_semantics = (pltpu.PARALLEL,) * (len(grid) - 1) + (pltpu.ARBITRARY,)
  pltpu.emit_pipeline(
      body,
      grid=grid,
      in_specs=in_specs,
      out_specs=out_specs,
      core_axis_name=_CORE_AXIS_NAME,
      dimension_semantics=dim_semantics,
      _explicit_indices=True,
  )(*in_hbm_refs, *out_hbm_refs)


def _validate_weights_shape(
    x_shape: tuple[int, ...],
    k_orig: int,
    weights: base.FusedWeights | base.UnfusedWeights,
) -> int:
  """Validates `weights` shape against `x` and returns `n_orig`."""
  if isinstance(weights, tuple):
    w_gate, w_up = weights
    n_orig = w_gate.shape[-1]
    if w_gate.shape != (k_orig, n_orig) or w_up.shape != (k_orig, n_orig):
      raise ValueError(
          f"Incompatible shapes: x={x_shape}, weights=({w_gate.shape},"
          f" {w_up.shape})."
      )
    return n_orig

  n_orig = weights.shape[-1]
  if weights.shape != (k_orig, 2, n_orig):
    raise ValueError(
        f"Incompatible shapes: x={x_shape}, weights={weights.shape}."
    )
  return n_orig


MIN_FUSED_3D_WEIGHT_BYTES = 1024 * 1024


def _prepare_weights(
    weights: base.FusedWeights | base.UnfusedWeights,
    *,
    dot_dtype: jnp.dtype,
    k_orig: int,
    k_pad: int,
    n_orig: int,
    n_pad: int,
    nn: int,
    allow_fused_weights_3d: bool,
) -> tuple[tuple[jax.Array, ...], int]:
  """Returns `(w_inputs, up_col_offset)` ready for BlockSpecs."""
  needs_pad = k_pad != k_orig or n_pad != n_orig
  if not isinstance(weights, tuple) and not needs_pad:
    if (
        allow_fused_weights_3d
        and k_orig * n_orig * dot_dtype.itemsize >= MIN_FUSED_3D_WEIGHT_BYTES
    ):
      return (weights.astype(dot_dtype),), 0
    w_2d = jax.lax.collapse(weights, 1, 3).astype(dot_dtype)
    return (w_2d, w_2d), nn

  if isinstance(weights, tuple):
    w_gate, w_up = weights
  else:
    w_gate, w_up = weights[:, 0, :], weights[:, 1, :]
  w_gate = w_gate.astype(dot_dtype)
  w_up = w_up.astype(dot_dtype)
  if needs_pad:
    pad_width = ((0, k_pad - k_orig), (0, n_pad - n_orig))
    w_gate = jnp.pad(w_gate, pad_width)
    w_up = jnp.pad(w_up, pad_width)
  return (w_gate, w_up), 0


def _finalize_outputs(
    kernel_outputs: Any,
    *,
    orig_dtype: jnp.dtype,
    batch_shape: tuple[int, ...],
    m_orig: int,
    m_pad: int,
    n_orig: int,
    n_pad: int,
    return_residuals: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Unpads, casts, and reshapes kernel outputs back to the caller's layout."""
  needs_unpad = m_pad != m_orig or n_pad != n_orig
  if return_residuals:
    out, res = kernel_outputs
    if needs_unpad:
      out = out[..., :m_orig, :n_orig]
      res = res[..., :m_orig, :n_orig]
    # Keep the gate/up axis major in HBM so `unstack(..., axis=-2)` in VJP
    # lowers to zero-copy slices without T(2, 128) sublane bloat.
    res = jnp.moveaxis(
        res.astype(orig_dtype).reshape(2, *batch_shape, n_orig), 0, -2
    )
    return out.astype(orig_dtype).reshape(*batch_shape, n_orig), res

  out = kernel_outputs[..., :m_orig, :n_orig] if needs_unpad else kernel_outputs
  return out.astype(orig_dtype).reshape(*batch_shape, n_orig), None


def _select_batch_tile(
    b_dim: int,
    *,
    tm: int,
    tk: int,
    tn: int,
    itemsize: int,
    nk: int,
    nm: int,
    nn: int,
    num_cores: int,
    vmem_budget: int,
    return_residuals: bool,
    fused_weights_3d: bool,
    m_hbm: int | None = None,
) -> int:
  """Selects the largest batch tile size `tb` fitting in VMEM."""
  m_span = nm * tm if m_hbm is None else m_hbm
  for tb in (16, 8, 4, 2):
    if b_dim % tb != 0 or tb * tm > _MAX_BATCHED_TILE_M:
      continue
    nb = b_dim // tb
    n_major = use_n_major(
        nk=nk,
        outer_m=nb,
        m_tiles=nb * nm,
        nn=nn,
        m_total=b_dim * m_span,
        n_pad=nn * tn,
        num_cores=num_cores,
    )
    if num_cores > 1:
      balanced = (
          nn % num_cores == 0
          if n_major
          else any(d % num_cores == 0 for d in (nb, nm, nn))
      )
      if not balanced:
        continue
    vmem = estimate_vmem_bytes(
        tb * tm,
        tk,
        tn,
        itemsize,
        single_k_step=(nk == 1),
        return_residuals=return_residuals,
        fused_weights_3d=fused_weights_3d,
        cache_fused_w=uses_fused_w_cache(
            fused_weights_3d=fused_weights_3d, nk=nk, n_major=n_major, nn=nn
        ),
    )
    if vmem <= vmem_budget:
      return tb
  return 1


def _build_io_specs(
    *,
    x_block: tuple[int | None, ...],
    tk: int,
    tn: int,
    out_block: tuple[int | None, ...],
    out_shape: tuple[int, ...],
    res_block: tuple[int | None, ...],
    res_shape: tuple[int, ...],
    index_maps: dict[str, Callable[..., tuple[Any, ...]]],
    fused_weights_3d: bool,
    out_dtype: jnp.dtype,
    return_residuals: bool,
) -> tuple[list[pl.BlockSpec], Any, tuple[pl.BlockSpec, ...]]:
  """Builds Pallas input/output BlockSpecs and output ShapeDtypeStructs."""
  x_spec = pl.BlockSpec(x_block, index_maps["x"])
  if fused_weights_3d:
    in_specs = [x_spec, pl.BlockSpec((tk, 2, tn), index_maps["w_fused"])]
  else:
    in_specs = [
        x_spec,
        pl.BlockSpec((tk, tn), index_maps["w_gate"]),
        pl.BlockSpec((tk, tn), index_maps["w_up"]),
    ]

  out_spec = pl.BlockSpec(out_block, index_maps["out"])
  out_struct = jax.ShapeDtypeStruct(out_shape, out_dtype)
  if not return_residuals:
    return in_specs, out_struct, (out_spec,)
  res_spec = pl.BlockSpec(res_block, index_maps["res"])
  res_struct = jax.ShapeDtypeStruct(res_shape, out_dtype)
  return in_specs, (out_struct, res_struct), (out_spec, res_spec)


def _make_batched_grid_and_specs(
    *,
    b_dim: int,
    tb: int,
    tm: int,
    tk: int,
    tn: int,
    m_hbm: int,
    k_pad: int,
    n_pad: int,
    fused_weights_3d: bool,
    up_col_offset: int,
    out_dtype: jnp.dtype,
    return_residuals: bool,
    num_cores: int,
) -> tuple[
    tuple[int, int, int, int],
    list[pl.BlockSpec],
    Any,
    tuple[pl.BlockSpec, ...],
    bool,
]:
  """Builds 4D grid and BlockSpecs for batched `(B, K, M)` inputs."""
  nb, nm, nk, nn = b_dim // tb, pl.cdiv(m_hbm, tm), k_pad // tk, n_pad // tn
  n_major = use_n_major(
      nk=nk,
      outer_m=nb,
      m_tiles=nb * nm,
      nn=nn,
      m_total=b_dim * m_hbm,
      n_pad=n_pad,
      num_cores=num_cores,
  )
  grid = (nn, nb, nm, nk) if n_major else (nb, nm, nn, nk)
  unpack = (
      (lambda a, b, c, k: (b, c, a, k))
      if n_major
      else (lambda a, b, c, k: (a, b, c, k))
  )

  def _map(fn):
    return lambda a, b, c, k: fn(*unpack(a, b, c, k))

  index_maps = {
      "x": _map(lambda b, i, j, k: (b, k, i)),
      "w_gate": _map(lambda b, i, j, k: (k, j)),
      "w_up": _map(lambda b, i, j, k: (k, j + up_col_offset)),
      "w_fused": _map(lambda b, i, j, k: (k, 0, j)),
      "out": _map(lambda b, i, j, k: (b, i, j)),
      "res": _map(lambda b, i, j, k: (0, b, i, j)),
  }
  b_block = None if tb == 1 else tb
  in_specs, out_type, out_specs = _build_io_specs(
      x_block=(b_block, tk, tm),
      tk=tk,
      tn=tn,
      out_block=(b_block, tm, tn),
      out_shape=(b_dim, m_hbm, n_pad),
      res_block=(2, b_block, tm, tn),
      res_shape=(2, b_dim, m_hbm, n_pad),
      index_maps=index_maps,
      fused_weights_3d=fused_weights_3d,
      out_dtype=out_dtype,
      return_residuals=return_residuals,
  )
  return grid, in_specs, out_type, out_specs, n_major


def _make_grid_and_specs(
    *,
    tm: int,
    tk: int,
    tn: int,
    m_hbm: int,
    k_pad: int,
    n_pad: int,
    fused_weights_3d: bool,
    up_col_offset: int,
    transpose_x: bool,
    out_dtype: jnp.dtype,
    return_residuals: bool,
    num_cores: int,
    b_dim: int | None = None,
    tb: int = 1,
) -> tuple[
    tuple[int, ...],
    list[pl.BlockSpec],
    Any,
    tuple[pl.BlockSpec, ...],
    bool,
]:
  """Builds grid, BlockSpecs, and output types for the GLU kernel."""
  if b_dim is not None:
    return _make_batched_grid_and_specs(
        b_dim=b_dim,
        tb=tb,
        tm=tm,
        tk=tk,
        tn=tn,
        m_hbm=m_hbm,
        k_pad=k_pad,
        n_pad=n_pad,
        fused_weights_3d=fused_weights_3d,
        up_col_offset=up_col_offset,
        out_dtype=out_dtype,
        return_residuals=return_residuals,
        num_cores=num_cores,
    )

  nm, nk, nn = pl.cdiv(m_hbm, tm), k_pad // tk, n_pad // tn
  n_major = use_n_major(
      nk=nk,
      outer_m=nm,
      nn=nn,
      m_total=m_hbm,
      n_pad=n_pad,
      num_cores=num_cores,
  )
  grid = (nn, nm, nk) if n_major else (nm, nn, nk)
  unpack = (
      (lambda a, b, k: (b, a, k)) if n_major else (lambda a, b, k: (a, b, k))
  )

  def _map(fn):
    return lambda a, b, k: fn(*unpack(a, b, k))

  index_maps = {
      "x": (
          _map(lambda i, j, k: (k, i))
          if transpose_x
          else _map(lambda i, j, k: (i, k))
      ),
      "w_gate": _map(lambda i, j, k: (k, j)),
      "w_up": _map(lambda i, j, k: (k, j + up_col_offset)),
      "w_fused": _map(lambda i, j, k: (k, 0, j)),
      "out": _map(lambda i, j, k: (i, j)),
      "res": _map(lambda i, j, k: (0, i, j)),
  }
  in_specs, out_type, out_specs = _build_io_specs(
      x_block=(tk, tm) if transpose_x else (tm, tk),
      tk=tk,
      tn=tn,
      out_block=(tm, tn),
      out_shape=(m_hbm, n_pad),
      res_block=(2, tm, tn),
      res_shape=(2, m_hbm, n_pad),
      index_maps=index_maps,
      fused_weights_3d=fused_weights_3d,
      out_dtype=out_dtype,
      return_residuals=return_residuals,
  )
  return grid, in_specs, out_type, out_specs, n_major


def _prepare_x(
    x: jax.Array,
    *,
    out_dtype: jnp.dtype,
    tm: int,
    tk: int,
    transpose_x: bool,
) -> tuple[jax.Array, int | None, int, int, int]:
  """Returns `(x_in, b_dim, m_orig, m_hbm, k_pad)` (`b_dim=None` when 2D)."""
  k_orig = x.shape[-1]
  k_pad = align_up(k_orig, tk)
  if transpose_x and x.ndim >= 3 and x.shape[-2] >= 128:
    # Keep leading batch separate so swapaxes(-2, -1) is a zero-copy bitcast
    # of TPU's default {..., -2, -1, -3} layout for K < 128.
    x_3d = jax.lax.collapse(x, 0, -2).astype(out_dtype)
    b_dim, m_orig, _ = x_3d.shape
    m_hbm = align_up(m_orig, 128)
    x_in = jnp.swapaxes(x_3d, 1, 2)
    if k_pad != k_orig or m_hbm != m_orig:
      x_in = jnp.pad(x_in, ((0, 0), (0, k_pad - k_orig), (0, m_hbm - m_orig)))
    return x_in, b_dim, m_orig, m_hbm, k_pad

  x_2d = jax.lax.collapse(x, 0, -1).astype(out_dtype)
  m_orig = x_2d.shape[0]
  # Pad M only to hardware tile alignment (not tm): emit_pipeline clamps the
  # tail tile DMA natively via pl.cdiv(m_hbm, tm) without HBM pad/unpad copies.
  if transpose_x:
    m_align = 128
  elif out_dtype.itemsize == 2 and tm % 16 == 0:
    m_align = 16
  else:
    m_align = 8
  m_hbm = align_up(m_orig, m_align)
  if m_hbm != m_orig or k_pad != k_orig:
    x_2d = jnp.pad(x_2d, ((0, m_hbm - m_orig), (0, k_pad - k_orig)))
  x_in = x_2d.T if transpose_x else x_2d
  return x_in, None, m_orig, m_hbm, k_pad


def gated_linear_unit_tpu(
    x: jax.Array,
    weights: base.FusedWeights | base.UnfusedWeights,
    *,
    activation: Callable[[jax.Array], jax.Array] | None,
    dot_precision: tuple[jax.lax.Precision, jax.lax.Precision],
    return_residuals: bool,
    tm: int,
    tk: int,
    tn: int,
    num_cores: int,
    vmem_limit_bytes: int,
    allow_fused_weights_3d: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Executes the Pallas Mosaic TPU GatedLinearUnit kernel."""
  orig_dtype = jnp.dtype(x.dtype)
  out_dtype = compute_dtype(orig_dtype)

  batch_shape = x.shape[:-1]
  k_orig = x.shape[-1]
  n_orig = _validate_weights_shape(x.shape, k_orig, weights)
  m_total = 1
  for dim in batch_shape:
    m_total *= dim
  if 0 in (m_total, k_orig, n_orig):
    out = jnp.zeros((*batch_shape, n_orig), dtype=orig_dtype)
    residuals = (
        jnp.zeros((*batch_shape, 2, n_orig), dtype=orig_dtype)
        if return_residuals
        else None
    )
    return out, residuals

  transpose_x = tk < 128
  x_in, b_dim, m_orig, m_hbm, k_pad = _prepare_x(
      x, out_dtype=out_dtype, tm=tm, tk=tk, transpose_x=transpose_x
  )
  n_pad = align_up(n_orig, tn)

  nk = k_pad // tk
  nn = n_pad // tn
  w_inputs, up_col_offset = _prepare_weights(
      weights,
      dot_dtype=out_dtype,
      k_orig=k_orig,
      k_pad=k_pad,
      n_orig=n_orig,
      n_pad=n_pad,
      nn=nn,
      allow_fused_weights_3d=allow_fused_weights_3d,
  )

  fused_weights_3d = len(w_inputs) == 1
  itemsize = out_dtype.itemsize
  tb = 1
  if b_dim is not None:
    tb = _select_batch_tile(
        b_dim,
        tm=tm,
        tk=tk,
        tn=tn,
        itemsize=itemsize,
        nk=nk,
        nm=pl.cdiv(m_hbm, tm),
        nn=nn,
        num_cores=num_cores,
        vmem_budget=int(_BATCH_TILE_VMEM_FRACTION * vmem_limit_bytes),
        return_residuals=return_residuals,
        fused_weights_3d=fused_weights_3d,
        m_hbm=m_hbm,
    )

  grid, in_specs, out_type, out_specs, n_major = _make_grid_and_specs(
      tm=tm,
      tk=tk,
      tn=tn,
      m_hbm=m_hbm,
      k_pad=k_pad,
      n_pad=n_pad,
      fused_weights_3d=fused_weights_3d,
      up_col_offset=up_col_offset,
      transpose_x=transpose_x,
      out_dtype=out_dtype,
      return_residuals=return_residuals,
      num_cores=num_cores,
      b_dim=b_dim,
      tb=tb,
  )

  cache_fused_w = uses_fused_w_cache(
      fused_weights_3d=fused_weights_3d, nk=nk, n_major=n_major, nn=nn
  )
  if cache_fused_w:
    scratch_types = (
        pltpu.VMEM((tk, tn), out_dtype),
        pltpu.VMEM((tk, tn), out_dtype),
        pltpu.SMEM((1,), jnp.int32),
    )
  elif nk == 1:
    scratch_types = ()
  else:
    scratch_types = (pltpu.VMEM((tb * tm, tn), jnp.float32),) * 2
  kernel_fn = functools.partial(
      _glu_kernel,
      grid=grid,
      in_specs=in_specs,
      out_specs=out_specs,
      activation=activation,
      dot_precision=dot_precision,
      transpose_x=transpose_x,
      cache_fused_w=cache_fused_w,
      n_major=n_major,
  )

  num_out_buffers = 3 if return_residuals else 1
  cost_estimate = pl.CostEstimate(
      flops=4 * m_total * k_orig * n_orig + 2 * m_total * n_orig,
      transcendentals=m_total * n_orig if activation is not None else 0,
      bytes_accessed=itemsize
      * (
          m_total * k_orig
          + 2 * k_orig * n_orig
          + num_out_buffers * m_total * n_orig
      ),
  )

  kernel_outputs = pl.kernel(
      kernel_fn,
      out_type=out_type,
      mesh=pltpu.TensorCoreMesh(axis_name=_CORE_AXIS_NAME, num_cores=num_cores),
      scratch_types=scratch_types,
      compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit_bytes),
      cost_estimate=cost_estimate,
      name=(
          "pallas_mosaic_tpu_glu_fwd_res"
          if return_residuals
          else "pallas_mosaic_tpu_glu"
      ),
  )(x_in, *w_inputs)

  return _finalize_outputs(
      kernel_outputs,
      orig_dtype=orig_dtype,
      batch_shape=batch_shape,
      m_orig=m_orig,
      m_pad=m_hbm,
      n_orig=n_orig,
      n_pad=n_pad,
      return_residuals=return_residuals,
  )
