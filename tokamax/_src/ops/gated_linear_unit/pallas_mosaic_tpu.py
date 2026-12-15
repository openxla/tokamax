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
"""Pallas Mosaic TPU implementation of the gated linear unit op."""

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import functools
import itertools
import math
from typing import Annotated, Any, ClassVar, NamedTuple, override

import immutabledict
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-importing-member,g-multiple-import
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.gated_linear_unit import base
from tokamax._src.ops.gated_linear_unit import pallas_mosaic_tpu_kernel as kernel


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tile configuration for Pallas Mosaic TPU GatedLinearUnit.

  Attributes:
    tile_m: Tile size along the collapsed batch/row dimension (multiple of 8).
    tile_k: Tile size along the contraction dimension (multiple of 8; when `<
      128`, `tile_m` must be a multiple of 128).
    tile_n: Tile size along the output dimension (multiple of 128).
  """

  tile_m: Annotated[int, pydantic.Field(gt=0, multiple_of=8)] = 128
  tile_k: Annotated[int, pydantic.Field(gt=0, multiple_of=8)] = 128
  tile_n: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 128

  def __post_init__(self):
    if self.tile_k < 128 and self.tile_m % 128 != 0:
      raise ValueError(
          "tile_m must be a multiple of 128 when tile_k < 128, got"
          f" tile_m={self.tile_m}, tile_k={self.tile_k}."
      )


type Key = immutabledict.immutabledict[str, Any]

_SUPPORTED_DTYPES = frozenset({
    jnp.dtype(jnp.bfloat16),
    jnp.dtype(jnp.float32),
    jnp.dtype(jnp.float16),
})

_VMEM_BUDGET_FRACTION = 0.80
_VMEM_LIMIT_FRACTION = 0.90

_PRESET_TO_TPU_PRECISION = immutabledict.immutabledict({
    jax.lax.DotAlgorithmPreset.DEFAULT: jax.lax.Precision.DEFAULT,
    jax.lax.DotAlgorithmPreset.BF16_BF16_F32: jax.lax.Precision.DEFAULT,
    jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3: jax.lax.Precision.HIGH,
    jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6: jax.lax.Precision.HIGHEST,
})


class _ProblemSpec(NamedTuple):
  m_padded: int
  k_padded: int
  n_padded: int
  itemsize: int
  return_residuals: bool
  fused_weights_3d: bool = False
  b_dim: int = 1


def _infer_array_devices(arrays: Iterable[Any]) -> set[jax.Device]:
  """Extracts concrete devices from arrays, ignoring tracers."""
  devices: set[jax.Device] = set()
  for arr in jax.tree.leaves(arrays):
    if isinstance(arr, jax.Array):
      try:
        devices |= arr.devices()
      except jax.errors.ConcretizationTypeError:
        pass
  return devices


def _get_tpu_info(devices: Iterable[jax.Device] = ()) -> pltpu.TpuInfo:
  """Returns active TPU info, raising `NotImplementedError` off TPU v5+."""
  tpu_device = next((d for d in devices if d.platform == "tpu"), None)
  try:
    if tpu_device is not None:
      with jax.default_device(tpu_device):
        tpu_info = pltpu.get_tpu_info()
    else:
      tpu_info = pltpu.get_tpu_info()
  except ValueError as e:
    raise NotImplementedError(
        "Mosaic TPU GLU requires a TPU target device."
    ) from e
  if tpu_info.generation < 5:
    raise NotImplementedError(
        "Mosaic TPU GLU requires TPU v5+, got generation"
        f" {tpu_info.generation}."
    )
  return tpu_info


def _resolve_tpu_dot_precision(
    precision: base.CanonicalPrecision,
    input_dtype: jnp.dtype,
) -> tuple[jax.lax.Precision, jax.lax.Precision]:
  """Resolves `CanonicalPrecision` to a symmetric TPU precision pair."""
  if isinstance(precision, jax.lax.DotAlgorithmPreset):
    prec = _PRESET_TO_TPU_PRECISION.get(precision)
    if prec is None:
      raise NotImplementedError(
          f"Unsupported DotAlgorithmPreset on Mosaic TPU: {precision}."
      )
  elif isinstance(precision, jax.lax.DotAlgorithm):
    raise NotImplementedError(
        f"Unsupported precision on Mosaic TPU: {precision}."
    )
  else:
    if precision[0] != precision[1]:
      raise NotImplementedError(
          f"Asymmetric operand precision is unsupported: {precision}."
      )
    prec = precision[0]

  # Mosaic TPU only lowers multi-pass contractions (HIGH/HIGHEST) on f32.
  # bf16 fits losslessly in a single MXU pass.
  if kernel.compute_dtype(input_dtype) != jnp.dtype(jnp.float32):
    prec = jax.lax.Precision.DEFAULT
  return (prec, prec)


def _tile_n_major(
    *,
    spec: _ProblemSpec,
    tile_k: int,
    nm: int,
    nn: int,
    num_cores: int,
) -> bool:
  """Returns whether the kernel uses N-major grid order for this tile."""
  outer_m = spec.b_dim if spec.b_dim > 1 else nm
  m_tiles = spec.b_dim * nm if spec.b_dim > 1 else nm
  return kernel.use_n_major(
      nk=spec.k_padded // tile_k,
      outer_m=outer_m,
      m_tiles=m_tiles,
      nn=nn,
      m_total=spec.b_dim * spec.m_padded,
      n_pad=spec.n_padded,
      num_cores=num_cores,
  )


def _is_core_balanced(
    *,
    spec: _ProblemSpec,
    tile_k: int,
    nm: int,
    nn: int,
    num_cores: int,
) -> bool:
  """Returns whether the core-sharded grid axis divides by `num_cores`."""
  if num_cores <= 1:
    return True
  n_major = _tile_n_major(
      spec=spec, tile_k=tile_k, nm=nm, nn=nn, num_cores=num_cores
  )
  if n_major:
    return nn % num_cores == 0
  outer_m = spec.b_dim if spec.b_dim > 1 else nm
  return any(d % num_cores == 0 for d in (outer_m, nm, nn))


def _tile_fits(
    tile_m: int,
    tile_k: int,
    tile_n: int,
    *,
    spec: _ProblemSpec,
    vmem_budget: int,
    min_grid_tiles: int,
    require_exact_m: bool,
    require_even_cores: bool,
) -> bool:
  """Returns whether `(tile_m, tile_k, tile_n)` fits shape and VMEM bounds."""
  if (
      tile_m > spec.m_padded
      or tile_n > spec.n_padded
      or spec.n_padded % tile_n != 0
  ):
    return False
  padded_m = kernel.align_up(spec.m_padded, tile_m)
  if require_exact_m and padded_m != spec.m_padded:
    return False
  # Skip tiles whose cdiv tail wastes more than 25% compute over m_padded.
  if padded_m - spec.m_padded > spec.m_padded // 4:
    return False
  nm = padded_m // tile_m
  nn = spec.n_padded // tile_n
  if spec.b_dim * nm * nn < min_grid_tiles and (tile_m > 128 or tile_n > 128):
    return False
  if require_even_cores and not _is_core_balanced(
      spec=spec,
      tile_k=tile_k,
      nm=nm,
      nn=nn,
      num_cores=min_grid_tiles,
  ):
    return False
  n_major = _tile_n_major(
      spec=spec, tile_k=tile_k, nm=nm, nn=nn, num_cores=min_grid_tiles
  )
  nk = spec.k_padded // tile_k
  vmem = kernel.estimate_vmem_bytes(
      tile_m,
      tile_k,
      tile_n,
      spec.itemsize,
      single_k_step=(nk == 1),
      return_residuals=spec.return_residuals,
      fused_weights_3d=spec.fused_weights_3d,
      cache_fused_w=kernel.uses_fused_w_cache(
          fused_weights_3d=spec.fused_weights_3d,
          nk=nk,
          n_major=n_major,
          nn=nn,
      ),
  )
  return vmem <= vmem_budget


def _first_fitting_config(
    mn_candidates: Sequence[tuple[int, int]],
    *,
    tile_k: int,
    spec: _ProblemSpec,
    vmem_budget: int,
    min_grid_tiles: int = 1,
) -> Config | None:
  """Returns the first `(tile_m, tile_n)` fitting in VMEM, or `None`."""
  for require_exact_m, require_even_cores, min_tile_m in (
      (True, True, 384),
      (False, True, 512),
      (True, True, 128),
      (True, False, 128),
      (False, False, 128),
  ):
    for tile_m, tile_n in mn_candidates:
      if tile_m < min_tile_m:
        continue
      if _tile_fits(
          tile_m,
          tile_k,
          tile_n,
          spec=spec,
          vmem_budget=vmem_budget,
          min_grid_tiles=min_grid_tiles,
          require_exact_m=require_exact_m,
          require_even_cores=require_even_cores,
      ):
        return Config(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n)
  return None


def _select_heuristic_config(
    spec: _ProblemSpec,
    tpu_info: pltpu.TpuInfo,
) -> Config:
  """Selects tile sizes for TPU v5+."""
  vmem_budget = int(_VMEM_BUDGET_FRACTION * tpu_info.vmem_capacity_bytes)

  if spec.k_padded <= 4096:
    general_mn = (
        (768, 768),
        (512, 1024),
        (1024, 512),
        (512, 768),
        (512, 512),
        (384, 768),
        (256, 768),
        (128, 768),
        (256, 512),
        (512, 256),
        (384, 512),
        (384, 384),
        (256, 384),
        (256, 256),
        (256, 128),
        (128, 256),
        (128, 128),
    )
    if spec.n_padded <= 1024:
      # Keep full N in one tile when it fits so weights stay stationary in VMEM.
      full_n_mn = tuple(
          (tm, spec.n_padded) for tm in (1024, 768, 512, 384, 256, 128)
      )
      mn_candidates = full_n_mn + general_mn
    else:
      mn_candidates = general_mn
    cfg = _first_fitting_config(
        mn_candidates,
        tile_k=spec.k_padded,
        spec=spec,
        vmem_budget=vmem_budget,
        min_grid_tiles=tpu_info.num_cores,
    )
    if cfg is not None:
      return cfg

  multi_k_mn = (
      (512, 512),
      (256, 512),
      (512, 256),
      (256, 256),
      (128, 256),
      (256, 128),
      (128, 128),
  )
  for tile_k in (2048, 1024, 512, 256, 128):
    if tile_k > spec.k_padded or spec.k_padded % tile_k != 0:
      continue
    cfg = _first_fitting_config(
        multi_k_mn,
        tile_k=tile_k,
        spec=spec,
        vmem_budget=vmem_budget,
        min_grid_tiles=tpu_info.num_cores,
    )
    if cfg is not None:
      return cfg

  return Config(tile_m=128, tile_k=128, tile_n=128)


def _use_fused_weights_3d(
    weights: Any,
    *,
    k_dim: int,
    k_padded: int,
    n_dim: int,
    n_padded: int,
    itemsize: int,
    tpu_generation: int,
) -> bool:
  """Whether to pass fused `(K, 2, N)` weights directly as a 3D BlockSpec."""
  return (
      tpu_generation >= 6
      and not isinstance(weights, tuple)
      and k_dim == k_padded
      and n_dim == n_padded
      and k_dim * n_dim * itemsize >= kernel.MIN_FUSED_3D_WEIGHT_BYTES
  )


def _unbatched_weights_x_shape(x: Any, weights: Any) -> tuple[Any, ...]:
  """Returns effective `x` shape after collapsing unbatched-weights vmap axes."""
  x_vmap_axes = getattr(x, "vmap_axes", ())
  if not x_vmap_axes:
    return x.shape
  w_leaves = jax.tree.leaves(weights)
  shape = list(x.shape)
  for i in range(len(x_vmap_axes) - 1, -1, -1):
    x_axis = x_vmap_axes[i]
    w_batched = any(
        i < len(w_axes := getattr(w, "vmap_axes", ())) and w_axes[i] is not None
        for w in w_leaves
    )
    if x_axis is not None and not w_batched:
      shape.insert(*x_axis)
  return tuple(shape)


def _extract_problem_spec(
    ba: op.BoundArguments,
    *,
    num_lanes: int = 128,
    tpu_generation: int = 6,
) -> _ProblemSpec:
  """Extracts padded dimensions and VMEM metadata from `ba`."""
  x = ba.arguments["x"]
  weights = ba.arguments["weights"]
  if isinstance(weights, tuple) and len(weights) != 2:
    raise ValueError(f"Expected 2 tuple weight arrays, got {len(weights)}.")
  x_shape = _unbatched_weights_x_shape(x, weights)
  k_dim = x_shape[-1]
  n_dim = (
      weights[0].shape[-1] if isinstance(weights, tuple) else weights.shape[-1]
  )
  itemsize = kernel.compute_dtype(x.dtype).itemsize
  k_padded = max(
      8,
      kernel.align_up(k_dim, 8)
      if k_dim < num_lanes
      else kernel.align_up(k_dim, num_lanes),
  )
  n_padded = max(num_lanes, kernel.align_up(n_dim, num_lanes))
  if (
      k_padded < num_lanes
      and len(x_shape) >= 3
      and x_shape[-2] >= num_lanes
      and (b_prod := math.prod(x_shape[:-2])) > 0
  ):
    b_dim = b_prod
    m_padded = kernel.align_up(x_shape[-2], num_lanes)
  else:
    b_dim = 1
    m_padded = max(
        num_lanes, kernel.align_up(math.prod(x_shape[:-1]), num_lanes)
    )
  return _ProblemSpec(
      m_padded=m_padded,
      k_padded=k_padded,
      n_padded=n_padded,
      itemsize=itemsize,
      return_residuals=bool(ba.arguments.get("return_residuals", False)),
      fused_weights_3d=_use_fused_weights_3d(
          weights,
          k_dim=k_dim,
          k_padded=k_padded,
          n_dim=n_dim,
          n_padded=n_padded,
          itemsize=itemsize,
          tpu_generation=tpu_generation,
      ),
      b_dim=b_dim,
  )


def _sum_unmapped(leaf: jax.Array) -> jax.Array:
  acc_dtype = jnp.promote_types(leaf.dtype, jnp.float32)
  return jnp.sum(leaf.astype(acc_dtype), axis=0).astype(leaf.dtype)


def _broadcast_unbatched(
    t: jax.Array, is_batched: bool, axis_size: int
) -> jax.Array:
  if is_batched:
    return t
  return jnp.broadcast_to(jnp.expand_dims(t, 0), (axis_size, *t.shape))


def _vmap_axis(is_batched: bool) -> int | None:
  return 0 if is_batched else None


def _use_f32_dx_accumulation(precision: base.CanonicalPrecision) -> bool:
  """Whether to accumulate unpacked `dx` halves in f32 before casting."""
  if isinstance(precision, tuple):
    return any(p != jax.lax.Precision.DEFAULT for p in precision)
  return precision not in (
      jax.lax.DotAlgorithmPreset.DEFAULT,
      jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
  )


def _glu_vjp_tpu_fused(
    residuals: base.Residuals,
    dout: Float[Array, "*B M N"],
    x: Float[Array, "*B M K"],
    weights: base.FusedWeights,
    *,
    activation: Callable[[jax.Array], jax.Array] | None,
    precision: base.CanonicalPrecision,
) -> base.Grads:
  """Computes TPU VJP for fused `(K, 2, N)` weights without relayout copies."""
  # Unpacking fused (K, 2, N) weights avoids 4D-conv relayout copies on
  # residuals/dout. Keep bf16 dx halves under default precision to avoid
  # doubling HBM for dx, and accumulate in f32 under higher precision.
  epilogue_dtype = jnp.promote_types(x.dtype, jnp.float32)
  dx_acc_dtype = (
      precision.accumulation_type
      if isinstance(precision, jax.lax.DotAlgorithm)
      else epilogue_dtype
  )

  def epilogue(gate_in, proj_in):
    gate_f32 = gate_in.astype(epilogue_dtype)
    proj_f32 = proj_in.astype(epilogue_dtype)
    if activation is not None:
      gate_f32 = activation(gate_f32)
    return (gate_f32 * proj_f32).astype(x.dtype)

  gate_res, proj_res = jnp.unstack(residuals, axis=-2)
  _, epilogue_vjp = jax.vjp(epilogue, gate_res, proj_res)
  dgate, dproj = epilogue_vjp(dout)
  w_gate, w_up = weights[:, 0, :], weights[:, 1, :]
  dx_dtype = dx_acc_dtype if _use_f32_dx_accumulation(precision) else x.dtype
  dx_gate = jnp.matmul(
      dgate, w_gate.T, precision=precision, preferred_element_type=dx_dtype
  )
  dx_up = jnp.matmul(
      dproj, w_up.T, precision=precision, preferred_element_type=dx_dtype
  )
  dx = (dx_gate + dx_up).astype(x.dtype)
  batch_axes = tuple(range(x.ndim - 1))
  dw_dims = ((batch_axes, batch_axes), ((), ()))
  dw_in_dtype = jnp.promote_types(x.dtype, dgate.dtype)
  x_dw = x.astype(dw_in_dtype)
  dw_gate = jax.lax.dot_general(
      x_dw, dgate.astype(dw_in_dtype), dw_dims, precision=precision
  )
  dw_up = jax.lax.dot_general(
      x_dw, dproj.astype(dw_in_dtype), dw_dims, precision=precision
  )
  return dx, jnp.stack((dw_gate, dw_up), axis=1).astype(weights.dtype)


def _make_tpu_fused_vjp(
    activation: Callable[[jax.Array], jax.Array] | None,
    precision: base.CanonicalPrecision,
):
  """Returns a `custom_vmap`-wrapped fused-weight TPU GLU VJP."""
  vjp_core = functools.partial(
      _glu_vjp_tpu_fused, activation=activation, precision=precision
  )
  vjp_vmap = jax.custom_batching.custom_vmap(vjp_core)

  @vjp_vmap.def_vmap
  def _vmap_rule(axis_size, in_batched, residuals, dout, x, weights):
    res_b, dout_b, x_b, w_b = in_batched
    if not w_b:
      dx, dw = vjp_vmap(
          _broadcast_unbatched(residuals, res_b, axis_size),
          _broadcast_unbatched(dout, dout_b, axis_size),
          _broadcast_unbatched(x, x_b, axis_size),
          weights,
      )
      if not x_b:
        dx = _sum_unmapped(dx)
      return (dx, dw), (x_b, False)

    in_axes = (
        _vmap_axis(res_b),
        _vmap_axis(dout_b),
        _vmap_axis(x_b),
        0,
    )
    dx, dw = jax.vmap(vjp_core, in_axes=in_axes, axis_size=axis_size)(
        residuals, dout, x, weights
    )
    if not x_b:
      dx = _sum_unmapped(dx)
    return (dx, dw), (x_b, True)

  return vjp_vmap


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuGatedLinearUnitVjp(
    base.GatedLinearUnitVjp[op.NullConfig, None]
):
  """TPU VJP for GLU that unpacks fused `(K, 2, N)` weights."""

  @override
  def _fwd(
      self,
      residuals: base.Residuals,
      out: Float[Array, "*B M N"],
      dout: Float[Array, "*B M N"],
      x: Float[Array, "*B M K"],
      weights: base.FusedWeights | base.UnfusedWeights,
      *,
      activation: Callable[[jax.Array], jax.Array] | None,
      precision: base.CanonicalPrecision,
      return_residuals: bool,
      config: op.NullConfig,
  ) -> tuple[base.Grads, None]:
    if isinstance(weights, tuple):
      return super()._fwd(
          residuals,
          out,
          dout,
          x,
          weights,
          activation=activation,
          precision=precision,
          return_residuals=return_residuals,
          config=config,
      )
    del out, config  # Unused.
    if return_residuals:
      raise NotImplementedError("`return_residuals=True` is not supported.")
    return (
        _make_tpu_fused_vjp(activation, precision)(residuals, dout, x, weights),
        None,
    )


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuGatedLinearUnit(base.GatedLinearUnit[Config, Key]):
  """Pallas-Mosaic-TPU gated linear unit implementation."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(self, "vjp", PallasMosaicTpuGatedLinearUnitVjp())
    super().__post_init__()

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    try:
      _get_tpu_info((device,))
      return True
    except NotImplementedError:
      return False

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      x: Float[Array, "*B M K"],
      weights: base.FusedWeights | base.UnfusedWeights,
      *,
      activation: Callable[[jax.Array], jax.Array] | None,
      precision: base.CanonicalPrecision,
      return_residuals: bool,
      config: Config,
  ) -> tuple[Float[Array, "*B M N"], base.Residuals | None]:
    x_dtype = jnp.dtype(x.dtype)
    if isinstance(weights, tuple):
      if len(weights) != 2:
        raise ValueError(f"Expected 2 tuple weight arrays, got {len(weights)}.")
      w_dtype = jnp.dtype(weights[0].dtype)
      if jnp.dtype(weights[1].dtype) != w_dtype:
        raise NotImplementedError(
            "Tuple weights must have identical dtypes, got"
            f" {weights[0].dtype} and {weights[1].dtype}."
        )
    else:
      w_dtype = jnp.dtype(weights.dtype)

    if x_dtype not in _SUPPORTED_DTYPES:
      raise NotImplementedError(
          f"Mosaic TPU GLU only supports {_SUPPORTED_DTYPES}, got {x_dtype}."
      )
    if x_dtype != w_dtype:
      raise NotImplementedError(
          "Mosaic TPU GLU requires matching x and weights dtypes, got"
          f" {x_dtype} and {w_dtype}."
      )

    dot_precision = _resolve_tpu_dot_precision(precision, x_dtype)
    tpu_info = _get_tpu_info(_infer_array_devices((x, weights)))
    vmem_limit_bytes = int(_VMEM_LIMIT_FRACTION * tpu_info.vmem_capacity_bytes)
    fn = functools.partial(
        kernel.gated_linear_unit_tpu,
        activation=activation,
        dot_precision=dot_precision,
        return_residuals=return_residuals,
        tm=config.tile_m,
        tk=config.tile_k,
        tn=config.tile_n,
        num_cores=tpu_info.num_cores,
        vmem_limit_bytes=vmem_limit_bytes,
        allow_fused_weights_3d=tpu_info.generation >= 6,
    )
    return self._with_vmap(fn, fallback_to_sequential=False)(x, weights)

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    tpu_info = _get_tpu_info(op.infer_devices(ba))
    return _select_heuristic_config(
        _extract_problem_spec(
            ba,
            num_lanes=tpu_info.num_lanes,
            tpu_generation=tpu_info.generation,
        ),
        tpu_info,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    tpu_info = _get_tpu_info(op.infer_devices(ba))
    spec = _extract_problem_spec(
        ba,
        num_lanes=tpu_info.num_lanes,
        tpu_generation=tpu_info.generation,
    )
    vmem_budget = int(_VMEM_BUDGET_FRACTION * tpu_info.vmem_capacity_bytes)

    configs: set[Config] = set()
    valid_m = tuple(
        t for t in (128, 256, 384, 512, 768, 1024) if t <= spec.m_padded
    )
    n_candidates = (128, 256, 384, 512, 768, 1024)
    if spec.n_padded <= 1024 and spec.n_padded not in n_candidates:
      n_candidates = (*n_candidates, spec.n_padded)
    valid_n = tuple(
        t for t in n_candidates if t <= spec.n_padded and spec.n_padded % t == 0
    )
    if spec.k_padded < 128:
      k_candidates = (spec.k_padded,)
    else:
      k_candidates = (128, 256, 384, 512, 768, 1024, 2048, 4096)
      if spec.k_padded <= 4096 and spec.k_padded not in k_candidates:
        k_candidates = (*k_candidates, spec.k_padded)
    valid_k = tuple(
        t for t in k_candidates if t <= spec.k_padded and spec.k_padded % t == 0
    )
    for tile_m, tile_n, tile_k in itertools.product(valid_m, valid_n, valid_k):
      nm = kernel.align_up(spec.m_padded, tile_m) // tile_m
      nn = spec.n_padded // tile_n
      nk = spec.k_padded // tile_k
      n_major = _tile_n_major(
          spec=spec,
          tile_k=tile_k,
          nm=nm,
          nn=nn,
          num_cores=tpu_info.num_cores,
      )
      vmem = kernel.estimate_vmem_bytes(
          tile_m,
          tile_k,
          tile_n,
          spec.itemsize,
          single_k_step=(nk == 1),
          return_residuals=spec.return_residuals,
          fused_weights_3d=spec.fused_weights_3d,
          cache_fused_w=kernel.uses_fused_w_cache(
              fused_weights_3d=spec.fused_weights_3d,
              nk=nk,
              n_major=n_major,
              nn=nn,
          ),
      )
      if vmem <= vmem_budget:
        configs.add(Config(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n))
    return configs
