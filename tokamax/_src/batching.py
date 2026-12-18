# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""Batching (a.k.a. `vmap`) utilities."""

from collections.abc import Callable, Sequence
import contextlib
import contextvars
import copy
import functools
from typing import Any, Self, override

import jax
from jax.experimental import hijax
import jax.numpy as jnp


def _broadcast_prefix(prefix_tree, full_tree):
  result = []
  num_leaves = lambda t: jax.tree.structure(t).num_leaves
  add_leaves = lambda x, subtree: result.extend([x] * num_leaves(subtree))
  jax.tree.map(add_leaves, prefix_tree, full_tree, is_leaf=lambda x: x is None)
  return result


def vmap_maybe_bcast[*Ts, R](
    f: Callable[[*Ts], R], in_axes: Any
) -> Callable[[*Ts], R]:
  """`vmap`s `f` over (possibly broadcast) axes of its arguments."""

  @functools.wraps(f)
  def vmapped(*args: *tuple[*Ts]) -> R:  # pylint: disable=g-one-element-tuple
    in_axes_flat = _broadcast_prefix(in_axes, args)
    args_flat, args_tree = jax.tree.flatten(args)

    def arg_axis(x, axis):
      if axis is None:
        return x, None
      return (jnp.squeeze(x, axis), None) if x.shape[axis] == 1 else (x, axis)

    args_flat, in_axes_flat = zip(*map(arg_axis, args_flat, in_axes_flat))
    args = args_tree.unflatten(args_flat)

    if all(axis is None for axis in in_axes_flat):  # i.e. axis size is 1
      return jax.tree.map(lambda x: jnp.expand_dims(x, 0), f(*args))

    return jax.vmap(f, args_tree.unflatten(in_axes_flat))(*args)

  return vmapped


def _split_dim(x, axis, num_parts):
  shape = list(x.shape)
  if shape[axis] == 1:
    shape[axis : axis + 1] = (1, 1)
  elif shape[axis] % num_parts == 0:
    shape[axis : axis + 1] = (num_parts, shape[axis] // num_parts)
  else:
    raise ValueError('dim not divisible by `num_parts`')
  return x.reshape(shape)


def vmap_split[*Ts, R](
    f: Callable[[*Ts], R], in_axes: Any, *, num_parts: int
) -> Callable[[*Ts], R]:
  """`vmap`s `f` over (possibly broadcast) parts of axes of its arguments."""

  @functools.wraps(f)
  def vmapped(*args: *tuple[*Ts]) -> R:  # pylint: disable=g-one-element-tuple
    in_axes_flat = _broadcast_prefix(in_axes, args)
    args_flat, args_tree = jax.tree.flatten(args)

    def arg_axis(x, axis):
      if axis is None:
        return x, None
      axis = axis if axis >= 0 else (axis + x.ndim)
      return _split_dim(x, axis, num_parts), axis

    args_flat, in_axes_flat = zip(*map(arg_axis, args_flat, in_axes_flat))
    args = args_tree.unflatten(args_flat)
    return vmap_maybe_bcast(f, args_tree.unflatten(in_axes_flat))(*args)

  return vmapped


class BatchedShapeDtype(jax.ShapeDtypeStruct):
  """A container for the shape, dtype, and vmap axes of an array."""

  __slots__ = ('vmap_axes',)

  # `(axis, axis_size)` pairs (or `None` when the value is broadcast).
  vmap_axes: tuple[tuple[int, int] | None, ...]

  def __init__(self, shape, dtype, vmap_axes: Sequence[tuple[int, int] | None]):
    super().__init__(shape, dtype)
    self.vmap_axes = tuple(vmap_axes)

  @property
  def vmap_shape(self) -> tuple[int, ...]:
    """Returns the shape of the array with the `vmap` axes added."""
    shape = list(self.shape)
    for axis_size in reversed(self.vmap_axes):
      if axis_size is not None:
        shape.insert(*axis_size)
    return tuple(shape)

  @property
  def vmap_axis_sizes(self) -> tuple[int | None, ...]:
    return tuple(
        None if axis_size is None else axis_size[1]
        for axis_size in self.vmap_axes
    )

  def __repr__(self):
    return f'{super().__repr__()[:-1]}, vmap_axes={self.vmap_axes})'

  __str__ = __repr__

  def __eq__(self, other):
    if not isinstance(other, jax.ShapeDtypeStruct):
      return False
    if isinstance(other, BatchedShapeDtype):
      return super().__eq__(other) and (self.vmap_axes == other.vmap_axes)
    return super().__eq__(other) and not self.vmap_axes

  def __hash__(self):
    sds_hash = super().__hash__()
    return hash((sds_hash, self.vmap_axes)) if self.vmap_axes else sds_hash


def get_vmap_axis_sizes(values) -> tuple[int, ...]:
  values_flat = jax.tree.leaves(values)
  arrays = tuple(a for a in values_flat if isinstance(a, BatchedShapeDtype))
  if not arrays:
    return ()
  array_axis_sizes = (a.vmap_axis_sizes for a in arrays)
  return tuple(map(_unique_not_none_value, *array_axis_sizes))


def _unique_not_none_value(*args):
  (value,) = {arg for arg in args if arg is not None}
  return value


def is_zero(x: Any) -> bool:
  """Returns whether `x` is a `hijax.Zero`."""
  return isinstance(x, hijax.Zero)


def _is_zero_tangent(x: Any) -> bool:
  return is_zero(x) or getattr(x, 'dtype', None) == jax.dtypes.float0


def _aval_to_spec(a: Any) -> jax.ShapeDtypeStruct:
  """Converts a JAX abstract value to a `ShapeDtypeStruct`."""
  if isinstance(a, jax.core.ShapedArray):
    sharding = None if a.sharding.mesh.empty else a.sharding
    manual_axis_type = None if a.mat.empty else a.mat
    return jax.ShapeDtypeStruct(
        a.shape,
        a.dtype,
        sharding=sharding,
        weak_type=a.weak_type,
        manual_axis_type=manual_axis_type,
        _memory_space=a.memory_space,
    )
  return jax.ShapeDtypeStruct(a.shape, a.dtype)


def _leaf_to_array(x: Any) -> Any:
  if is_zero(x):
    return hijax.instantiate_zeros(x)
  if getattr(x, 'dtype', None) == jax.dtypes.float0:
    return x
  return jnp.asarray(x)


def to_array(tree: Any) -> Any:
  """Converts pytree leaves to arrays, instantiating `hijax.Zero` leaves."""
  return jax.tree.map(_leaf_to_array, tree, is_leaf=is_zero)


def _is_axis_spec(x: Any) -> bool:
  return (
      x is None
      or type(x) in {int, *jax._src.interpreters.batching.spec_types}  # pylint: disable=protected-access
      or isinstance(x, hijax.MappingSpec)
  )


def _flatten_prefix(
    prefix: Any,
    treedef: jax.tree_util.PyTreeDef,
    is_leaf: Callable[[Any], bool],
) -> list[Any]:
  """Expands a (possibly tuple-tree) prefix to match `treedef` leaves."""
  if is_leaf(prefix):
    return [prefix] * treedef.num_leaves
  children, _ = jax.tree_util.flatten_one_level(prefix)
  children = list(children)
  if (node_data := treedef.node_data()) is None:
    raise ValueError(
        f'Prefix {prefix!r} is a container where a leaf was expected.'
    )
  td_children = treedef.children()
  if len(children) != len(td_children):
    raise ValueError(
        f'Prefix {prefix!r} has {len(children)} children, expected'
        f' {len(td_children)} to match {treedef}.'
    )
  if (
      type(prefix) is dict  # pylint: disable=unidiomatic-typecheck
      and node_data[0] is dict
      and (keys := sorted(prefix)) != list(node_data[1])
  ):
    raise ValueError(
        f'Prefix dict keys {keys!r} do not match expected keys'
        f' {list(node_data[1])!r}.'
    )
  out = []
  for child, td_child in zip(children, td_children, strict=True):
    out.extend(_flatten_prefix(child, td_child, is_leaf))
  return out


def _axes_map(f, tree, *axes, is_leaf=None):
  flat, treedef = jax.tree.flatten(tree, is_leaf=is_leaf)
  axes_flat = [_flatten_prefix(a, treedef, _is_axis_spec) for a in axes]
  return jax.tree.unflatten(treedef, map(f, flat, *axes_flat))


def _vmap_rule(axis_data, fn, in_axes, out_axes, *, sum_match=False):
  """Applies `hijax.vmap_rule`, squeezing unit axes and f32-summing unmapped."""
  if (
      isinstance(axis_data.size, int)
      and axis_data.size == 1
      and axis_data.explicit_mesh_axis is None
  ):

    def squeeze(x, d):
      if d is None:
        return x
      if is_zero(x):
        return hijax.Zero(jax._src.core.mapped_aval(1, d, x.aval))  # pylint: disable=protected-access
      return x.squeeze(axis=d)

    def expand(x, d):
      if d is None or d is jax._src.interpreters.batching.sum_axis:  # pylint: disable=protected-access
        return x
      if is_zero(x):
        return hijax.Zero(hijax.unmap_avals(axis_data, x.aval, d))
      if getattr(x, 'dtype', None) == jax.dtypes.float0:
        shape = list(x.shape)
        shape.insert(d if d >= 0 else d + x.ndim + 1, 1)
        return x.reshape(shape)
      return jnp.expand_dims(x, d)

    def squeezed(*args):
      args = _axes_map(squeeze, args, in_axes, is_leaf=is_zero)
      return _axes_map(expand, fn(*args), out_axes, is_leaf=is_zero)

    return squeezed

  if sum_match:
    infer = jax._src.interpreters.batching.infer  # pylint: disable=protected-access
    infer_out_axes = jax.tree.map(
        lambda d: infer if d is None else d,
        out_axes,
        is_leaf=lambda x: x is None,
    )
    if any(d is infer for d in jax.tree.leaves(infer_out_axes)):
      vmapped = hijax.vmap_rule(axis_data, fn, in_axes, infer_out_axes)

      def sum_unmapped(x, target_dim, inferred_dim):
        if target_dim is not None or inferred_dim is None:
          return x
        if jnp.issubdtype(x.dtype, jnp.inexact):
          acc_dtype = jnp.promote_types(x.dtype, jnp.float32)
          if acc_dtype != x.dtype:
            return jnp.sum(x, axis=inferred_dim, dtype=acc_dtype).astype(
                x.dtype
            )
        return x.sum(inferred_dim)

      def batched(*args):
        out, inferred = vmapped(*args)
        # `Zero` is a 0-leaf container in `out` and `inferred`, so it passes
        # through untouched without `is_leaf=is_zero`.
        return _axes_map(sum_unmapped, out, out_axes, inferred)

      return batched

  return hijax.vmap_rule(axis_data, fn, in_axes, out_axes, sum_match=sum_match)


class AbstractExpandFallbackError(Exception):
  """Raised when abstract expansion cannot infer exact output batch dims."""


class ExpandWithVmapData(hijax.HiPrim):
  """Primitive to make `vmap` data available when `expand`ing."""

  vmap_data: tuple[tuple[Any, Any], ...] = ()
  _vmap_out_dims: tuple[Any, ...] = ()
  _vmap_out_dims_flat: tuple[tuple[Any, ...], ...] = ()

  def _context(self) -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()

  def _pin_for_abstract_expand(self, outer_vmap_data) -> Self:
    """Returns a copy pinned to the config resolved by `_abstract_expand`."""
    del outer_vmap_data
    return self

  @override
  def expand(self, *args):
    # JAX 0.12.0's `ShardMapTrace` has `requires_low=True` and expands HiPrims
    # directly under eager `shard_map`; trace under `jit` like JAX >= 0.12.1.
    if isinstance(
        jax._src.core.trace_ctx.trace, jax._src.shard_map.ShardMapTrace  # pylint: disable=protected-access
    ):
      with jax.disable_jit(False):
        return jax.jit(lambda *xs: self._expand((), *xs))(*args)
    return self._expand((), *args)

  def _expand(self, outer_vmap_data, *args):
    fn = functools.partial(
        self.expand_with_vmap_data, (*outer_vmap_data, *self.vmap_data)
    )
    for (axis_data, in_dims), out_dim in reversed(
        tuple(zip(self.vmap_data, self._vmap_out_dims, strict=True))
    ):
      fn = _vmap_rule(axis_data, fn, in_dims, out_dim)
    return fn(*to_array(args))

  def _abstract_expand(self, outer_vmap_data, *args):
    fn = functools.partial(
        self._abstract_expand_with_vmap_data,
        (*outer_vmap_data, *self.vmap_data),
    )
    for (axis_data, in_dims), out_dim in reversed(
        tuple(zip(self.vmap_data, self._vmap_out_dims, strict=True))
    ):
      fn = _vmap_rule(axis_data, fn, in_dims, out_dim)
    return fn(*to_array(args))

  def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
    """Side-effect-free expansion for abstract shape and batch-dim inference."""
    del vmap_data, args
    raise AbstractExpandFallbackError

  def expand_with_vmap_data(self, vmap_data, /, *args):
    """Expands the primitive with the given `vmap` data."""
    raise NotImplementedError(
        f'subclass {type(self)} must implement `expand_with_vmap_data`'
    )

  @override
  def vjp_bwd_retval(self, res, outgrad):
    fn = functools.partial(self.vjp_bwd_retval_with_vmap_data, self.vmap_data)
    for (axis_data, in_dims), out_dim in reversed(
        tuple(zip(self.vmap_data, self._vmap_out_dims, strict=True))
    ):
      res_dim = self.res_batch_dim_rule(axis_data, in_dims)
      fn = _vmap_rule(
          axis_data, fn, (res_dim, out_dim), in_dims, sum_match=True
      )
    return fn(to_array(res), outgrad)

  def vjp_bwd_retval_with_vmap_data(self, vmap_data, res, outgrad):
    raise NotImplementedError(
        f'subclass {type(self)} must implement `vjp_bwd_retval` or'
        ' `vjp_bwd_retval_with_vmap_data`'
    )

  @override
  def batch(self, axis_data, args, dims):
    prim, out_dim = self.batch_prim(axis_data, dims)
    return prim(*args), out_dim

  def _make_batched_prim(self, axis_data, in_dims, out_dim) -> Self:
    out_dim_flat = tuple(_flatten_prefix(out_dim, self.out_tree, _is_axis_spec))
    prim = copy.copy(self)
    prim.in_avals = hijax.unmap_avals(axis_data, self.in_avals, in_dims)
    prim.out_aval = hijax.unmap_avals(axis_data, self.out_aval, out_dim)
    prim.vmap_data = ((axis_data, in_dims), *self.vmap_data)
    prim._vmap_out_dims = (out_dim, *self._vmap_out_dims)  # pylint: disable=protected-access
    prim._vmap_out_dims_flat = (out_dim_flat, *self._vmap_out_dims_flat)  # pylint: disable=protected-access
    prim.params = dict(
        self.params,
        vmap_data=prim.vmap_data,
        _vmap_out_dims_flat=prim._vmap_out_dims_flat,  # pylint: disable=protected-access
    )
    hijax.HiPrim.__init__(prim)
    return prim

  def batch_prim(self, axis_data, in_dims) -> tuple[Self, Any]:
    out_dim = self.batch_dim_rule(axis_data, in_dims)
    return self._make_batched_prim(axis_data, in_dims, out_dim), out_dim

  def batch_dim_rule(self, axis_data, dims):
    raise NotImplementedError(
        f'for vmap support, subclass {type(self)} must implement `batch` or'
        ' `batch_dim_rule`'
    )

  def res_batch_dim_rule(self, axis_data, dims):
    raise NotImplementedError(
        f'for vmap + vjp support, subclass {type(self)} must implement'
        ' `vjp_bwd_retval` or `res_batch_dim_rule`'
    )


def jvp_from_expand(prim: ExpandWithVmapData, primals, tangents):
  """Computes JVP via `prim.expand`, keeping input symbolic/float0 zeros."""
  primals_flat = prim.in_tree.flatten_up_to(primals)
  tangents_flat = prim.in_tree.flatten_up_to(tangents)
  active_mask = [not _is_zero_tangent(t) for t in tangents_flat]
  if not any(active_mask):
    out_primals = prim(*to_array(primals))
    out_tangents = jax.tree.unflatten(
        prim.out_tree,
        [hijax.Zero(a.to_tangent_aval()) for a in prim.out_avals_flat],
    )
    return out_primals, out_tangents

  primals_arr = [_leaf_to_array(p) for p in primals_flat]
  active_primals = tuple(
      p for p, act in zip(primals_arr, active_mask, strict=True) if act
  )
  active_tangents = tuple(
      _leaf_to_array(t)
      for t, act in zip(tangents_flat, active_mask, strict=True)
      if act
  )

  def active_expand(*active_p):
    it = iter(active_p)
    full_p = [
        next(it) if act else p
        for p, act in zip(primals_arr, active_mask, strict=True)
    ]
    return prim.expand(*jax.tree.unflatten(prim.in_tree, full_p))

  out_primals, out_tangents = jax.jvp(
      active_expand, active_primals, active_tangents
  )
  out_tangents_flat = [
      hijax.Zero(a.to_tangent_aval()) if _is_zero_tangent(t) else t
      for a, t in zip(
          prim.out_avals_flat,
          prim.out_tree.flatten_up_to(out_tangents),
          strict=True,
      )
  ]
  return out_primals, jax.tree.unflatten(prim.out_tree, out_tangents_flat)


def transpose_from_expand(prim: ExpandWithVmapData, out_ct, *args):
  """Computes transpose of `prim` via `prim.expand`."""
  out_ct_flat = prim.out_tree.flatten_up_to(out_ct)
  out_ct_mask = [not _is_zero_tangent(c) for c in out_ct_flat]
  if not any(out_ct_mask):
    return
  active_out_cts = tuple(
      _leaf_to_array(c)
      for c, m in zip(out_ct_flat, out_ct_mask, strict=True)
      if m
  )
  args_flat = prim.in_tree.flatten_up_to(args)
  int_out_cts = all(
      jnp.issubdtype(c.dtype, jnp.integer) for c in active_out_cts
  )
  is_lin = [
      isinstance(x, hijax.GradAccum)
      and (
          jnp.issubdtype(a.dtype, jnp.integer)
          if int_out_cts
          else a.to_ct_aval().dtype != jax.dtypes.float0
      )
      for x, a in zip(args_flat, prim.in_avals_flat, strict=True)
  ]
  if not any(is_lin):
    return
  vals = [
      hijax.instantiate_zeros(hijax.Zero(a))
      if isinstance(x, hijax.GradAccum)
      else _leaf_to_array(x)
      for x, a, lin in zip(args_flat, prim.in_avals_flat, is_lin, strict=True)
      if not lin
  ]

  def lin_map(*lin_flat):
    lin_it = iter(lin_flat)
    val_it = iter(vals)
    full = [next(lin_it) if lin else next(val_it) for lin in is_lin]
    outs = prim.expand(*jax.tree.unflatten(prim.in_tree, full))
    outs_flat = prim.out_tree.flatten_up_to(outs)
    return tuple(o for o, m in zip(outs_flat, out_ct_mask, strict=True) if m)

  dummies = tuple(
      a for a, lin in zip(prim.in_avals_flat, is_lin, strict=True) if lin
  )
  cts = iter(jax.linear_transpose(lin_map, *dummies)(active_out_cts))
  for x, lin in zip(args_flat, is_lin, strict=True):
    if lin:
      x.accum(next(cts))


def _vjp_bwd_from_expand(prim: ExpandWithVmapData, res, outgrad):
  """Computes VJP backward of `prim` via an `ExpandWithVmapData` primitive."""
  primals, nzs_in = res
  nzs_flat = _flatten_prefix(
      nzs_in, prim.in_tree, lambda x: isinstance(x, bool)
  )
  active_mask = tuple(
      nz and a.to_ct_aval().dtype != jax.dtypes.float0
      for a, nz in zip(prim.in_avals_flat, nzs_flat, strict=True)
  )
  outgrad_flat = prim.out_tree.flatten_up_to(outgrad)
  outgrad_mask = tuple(not _is_zero_tangent(g) for g in outgrad_flat)
  if not any(active_mask) or not any(outgrad_mask):
    return jax.tree.unflatten(
        prim.in_tree,
        [hijax.Zero(a.to_ct_aval()) for a in prim.in_avals_flat],
    )
  active_outgrads = tuple(
      _leaf_to_array(g)
      for g, m in zip(outgrad_flat, outgrad_mask, strict=True)
      if m
  )
  bwd_prim = _VjpBwdPrimitive(
      prim,
      active_mask,
      outgrad_mask,
      tuple(jax.typeof(g) for g in active_outgrads),
  )
  active_cts = iter(bwd_prim(primals, active_outgrads))
  in_cts_flat = [
      next(active_cts) if act else hijax.Zero(a.to_ct_aval())
      for a, act in zip(prim.in_avals_flat, active_mask, strict=True)
  ]
  return jax.tree.unflatten(prim.in_tree, in_cts_flat)


def _filter_primal_vmap_data(vmap_data):
  return tuple(
      (axis_data, primal_dims)
      for axis_data, (primal_dims, _) in vmap_data
      if any(d is not None for d in jax.tree.leaves(primal_dims))
  )


def _has_abstract_expand(prim: ExpandWithVmapData) -> bool:
  while isinstance(prim, _VjpBwdPrimitive):
    prim = prim.prim
  return (
      type(prim)._abstract_expand_with_vmap_data  # pylint: disable=protected-access
      is not ExpandWithVmapData._abstract_expand_with_vmap_data  # pylint: disable=protected-access
  )


def _propagate_mapped_vars(
    jaxpr,
    invar_mapped: Sequence[bool],
    constvar_mapped: Sequence[bool] = (),
) -> list[bool]:
  """Propagates conservative mapped-input reachability through `jaxpr`."""
  var_cls = jax._src.core.Var  # pylint: disable=protected-access
  drop_var_cls = jax._src.core.DropVar  # pylint: disable=protected-access
  mapped_vars = {
      v for v, m in zip(jaxpr.invars, invar_mapped, strict=True) if m
  }
  if constvar_mapped:
    mapped_vars.update(
        v for v, m in zip(jaxpr.constvars, constvar_mapped, strict=True) if m
    )

  def is_mapped(v) -> bool:
    return isinstance(v, var_cls) and v in mapped_vars

  for eqn in jaxpr.eqns:
    eqn_in = [is_mapped(v) for v in eqn.invars]
    name = eqn.primitive.name
    out_mapped: list[bool] | None = None
    if not any(eqn_in):
      out_mapped = [False] * len(eqn.outvars)
    else:
      try:
        if name in ('jit', 'pjit') and 'jaxpr' in eqn.params:
          sub = eqn.params['jaxpr'].jaxpr
          if len(sub.invars) == len(eqn_in) and len(sub.outvars) == len(
              eqn.outvars
          ):
            out_mapped = _propagate_mapped_vars(sub, eqn_in)
        elif name == 'remat2' and 'jaxpr' in eqn.params:
          sub = eqn.params['jaxpr']
          nc = len(sub.constvars)
          if nc + len(sub.invars) == len(eqn_in) and len(sub.outvars) == len(
              eqn.outvars
          ):
            out_mapped = _propagate_mapped_vars(sub, eqn_in[nc:], eqn_in[:nc])
        elif name == 'cond' and 'branches' in eqn.params and not eqn_in[0]:
          branches = eqn.params['branches']
          op_in = eqn_in[1:]
          if branches and all(
              len(b.jaxpr.invars) == len(op_in)
              and len(b.jaxpr.outvars) == len(eqn.outvars)
              for b in branches
          ):
            out_mapped = [False] * len(eqn.outvars)
            for b in branches:
              for i, m in enumerate(_propagate_mapped_vars(b.jaxpr, op_in)):
                out_mapped[i] |= m
        elif name == 'scan' and 'jaxpr' in eqn.params:
          sub = eqn.params['jaxpr'].jaxpr
          if 'ft_in' in eqn.params:
            nc, n_carry, _ = (len(x) for x in eqn.params['ft_in'].unpack())
          elif 'num_consts' in eqn.params and 'num_carry' in eqn.params:
            nc = eqn.params['num_consts']
            n_carry = eqn.params['num_carry']
          else:
            nc = n_carry = -1
          if (
              nc >= 0
              and len(sub.invars) == len(eqn_in)
              and len(sub.outvars) == len(eqn.outvars)
          ):
            consts_m = eqn_in[:nc]
            carry_m = list(eqn_in[nc : nc + n_carry])
            xs_m = eqn_in[nc + n_carry :]
            while True:
              body_out = _propagate_mapped_vars(
                  sub, [*consts_m, *carry_m, *xs_m]
              )
              next_carry = [
                  c or oc
                  for c, oc in zip(carry_m, body_out[:n_carry], strict=True)
              ]
              if next_carry == carry_m:
                out_mapped = [*carry_m, *body_out[n_carry:]]
                break
              carry_m = next_carry
      except (AttributeError, KeyError, TypeError, ValueError):
        out_mapped = None
    if out_mapped is None:
      out_mapped = [True] * len(eqn.outvars)
    for v, m in zip(eqn.outvars, out_mapped, strict=True):
      if m and not isinstance(v, drop_var_cls):
        mapped_vars.add(v)
  return [is_mapped(v) for v in jaxpr.outvars]


_NESTED_PIN_FLAG: contextvars.ContextVar[list[bool] | None] = (
    contextvars.ContextVar('_NESTED_PIN_FLAG', default=None)
)


class _VjpBwdPrimitive(ExpandWithVmapData):
  """`ExpandWithVmapData` wrapper for the backward pass of `prim`."""

  skip_linearization_on_zero_tangents = True
  prim: ExpandWithVmapData
  active_mask: tuple[bool, ...]
  outgrad_mask: tuple[bool, ...]

  def __init__(
      self,
      prim: ExpandWithVmapData,
      active_mask: tuple[bool, ...],
      outgrad_mask: tuple[bool, ...],
      outgrad_avals: tuple[Any, ...],
  ):
    self.in_avals = (prim.in_avals, outgrad_avals)
    self.out_aval = tuple(
        a.to_ct_aval()
        for a, act in zip(prim.in_avals_flat, active_mask, strict=True)
        if act
    )
    self.params = dict(
        prim=prim, active_mask=active_mask, outgrad_mask=outgrad_mask
    )
    super().__init__()

  @override
  def _context(self) -> contextlib.AbstractContextManager[None]:
    return self.prim._context()  # pylint: disable=protected-access

  @override
  def _pin_for_abstract_expand(self, outer_vmap_data) -> Self:
    vmap_data = (*outer_vmap_data, *self.vmap_data)
    primal_vmap_data = _filter_primal_vmap_data(vmap_data)
    pinned = self.prim._pin_for_abstract_expand(primal_vmap_data)  # pylint: disable=protected-access
    if pinned is self.prim:
      return self
    prim = copy.copy(self)
    prim.params = dict(self.params, prim=pinned)
    hijax.HiPrim.__init__(prim)
    return prim

  def _expand_bwd(self, expand_prim, primals, outgrads):
    primals_flat = self.prim.in_tree.flatten_up_to(primals)
    active_primals = [
        p for p, act in zip(primals_flat, self.active_mask, strict=True) if act
    ]

    def primal_fn(*active_p):
      it = iter(active_p)
      all_p = [
          next(it) if act else p
          for p, act in zip(primals_flat, self.active_mask, strict=True)
      ]
      outs = expand_prim(*jax.tree.unflatten(self.prim.in_tree, all_p))
      outs_flat = self.prim.out_tree.flatten_up_to(outs)
      return tuple(
          o for o, m in zip(outs_flat, self.outgrad_mask, strict=True) if m
      )

    with self._context():
      _, vjp_fn = jax.vjp(primal_fn, *active_primals)
      return tuple(map(jnp.asarray, vjp_fn(outgrads)))

  @override
  def expand_with_vmap_data(self, vmap_data, /, *args):
    primals, outgrads = args
    outer_vmap_data = _filter_primal_vmap_data(vmap_data)
    return self._expand_bwd(
        functools.partial(self.prim._expand, outer_vmap_data),  # pylint: disable=protected-access
        primals,
        outgrads,
    )

  @override
  def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
    primals, outgrads = args
    outer_vmap_data = _filter_primal_vmap_data(vmap_data)
    return self._expand_bwd(
        functools.partial(self.prim._abstract_expand, outer_vmap_data),  # pylint: disable=protected-access
        primals,
        outgrads,
    )

  def _unit_axis_batch_dim_rule(self, outer_vmap_data, dims):
    in_avals_flat = self.in_avals_flat
    dims_flat = _flatten_prefix(dims, self.in_tree, _is_axis_spec)
    is_float0 = [a.dtype == jax.dtypes.float0 for a in in_avals_flat]
    non_float0_specs = [
        _aval_to_spec(a)
        for a, f0 in zip(in_avals_flat, is_float0, strict=True)
        if not f0
    ]
    mapped_non_float0 = [
        d is not None
        for d, f0 in zip(dims_flat, is_float0, strict=True)
        if not f0
    ]

    def trace_unbatched(*non_float0_args):
      it = iter(non_float0_args)
      full_args = [
          hijax.instantiate_zeros(hijax.Zero(a)) if f0 else next(it)
          for a, f0 in zip(in_avals_flat, is_float0, strict=True)
      ]
      args = self.in_tree.unflatten(full_args)
      return self._abstract_expand(outer_vmap_data, *args)

    try:
      with self._context():
        jaxpr = jax.make_jaxpr(trace_unbatched)(*non_float0_specs).jaxpr
    except AbstractExpandFallbackError:
      return tuple(0 for _ in self.out_aval)

    return tuple(
        0 if m else None
        for m in _propagate_mapped_vars(jaxpr, mapped_non_float0)
    )

  def _infer_batch_dims(
      self, axis_data, dims
  ) -> tuple[tuple[int | None, ...], Self]:
    if all(d is None for d in jax.tree.leaves(dims)):
      return tuple(None for _ in self.out_aval), self
    if not _has_abstract_expand(self.prim):
      return tuple(0 for _ in self.out_aval), self
    outer_vmap_data = ((axis_data, dims),)
    try:
      with self._context():
        pinned = self._pin_for_abstract_expand(outer_vmap_data)
    except AbstractExpandFallbackError:
      return tuple(0 for _ in self.out_aval), self
    if (
        isinstance(axis_data.size, int)
        and axis_data.size == 1
        and axis_data.explicit_mesh_axis is None
    ):
      nested_pinned = [False]
      token = _NESTED_PIN_FLAG.set(nested_pinned)
      try:
        out_dims = pinned._unit_axis_batch_dim_rule(outer_vmap_data, dims)  # pylint: disable=protected-access
      finally:
        _NESTED_PIN_FLAG.reset(token)
      if nested_pinned[0]:
        return tuple(0 for _ in self.out_aval), self
      return out_dims, pinned
    infer = jax._src.interpreters.batching.infer  # pylint: disable=protected-access
    in_avals = hijax.unmap_avals(axis_data, self.in_avals, dims)
    in_avals_flat, in_tree = jax.tree.flatten(in_avals)
    is_float0 = [a.dtype == jax.dtypes.float0 for a in in_avals_flat]
    non_float0_specs = [
        _aval_to_spec(a)
        for a, f0 in zip(in_avals_flat, is_float0, strict=True)
        if not f0
    ]
    inferred_dims: list[Any] = []

    def trace_vmap(*non_float0_args):
      it = iter(non_float0_args)
      full_args = [
          hijax.instantiate_zeros(hijax.Zero(a)) if f0 else next(it)
          for a, f0 in zip(in_avals_flat, is_float0, strict=True)
      ]
      args = in_tree.unflatten(full_args)
      out, out_dims = hijax.vmap_rule(
          axis_data,
          functools.partial(pinned._abstract_expand, outer_vmap_data),  # pylint: disable=protected-access
          dims,
          infer,
      )(*args)
      inferred_dims.append(out_dims)
      return out

    nested_pinned = [False]
    token = _NESTED_PIN_FLAG.set(nested_pinned)
    try:
      with self._context():
        jax.eval_shape(trace_vmap, *non_float0_specs)
    except AbstractExpandFallbackError:
      return tuple(0 for _ in self.out_aval), self
    finally:
      _NESTED_PIN_FLAG.reset(token)
    if nested_pinned[0]:
      return tuple(0 for _ in self.out_aval), self
    assert len(inferred_dims) == 1
    out_dims = inferred_dims[0]
    return tuple(None if d is None else 0 for d in out_dims), pinned

  @override
  def batch_dim_rule(self, axis_data, dims):
    return self._infer_batch_dims(axis_data, dims)[0]

  @override
  def batch_prim(self, axis_data, in_dims) -> tuple[Self, Any]:
    out_dim, pinned = self._infer_batch_dims(axis_data, in_dims)
    # Pin the inferred config when keeping an unbatched output so replay and
    # any enclosing vmap use the same config that justified `None`.
    if any(d is None for d in out_dim):
      if pinned is not self and (flag := _NESTED_PIN_FLAG.get()) is not None:
        flag[0] = True
      base = pinned
    else:
      base = self
    return base._make_batched_prim(axis_data, in_dims, out_dim), out_dim  # pylint: disable=protected-access

  @override
  def jvp(self, primals, tangents):
    with self._context():
      return jvp_from_expand(self, primals, tangents)

  lin, linearized = hijax.linearize_from_jvp

  @override
  def transpose(self, out_ct, *args):
    with self._context():
      transpose_from_expand(self, out_ct, *args)

  vjp_fwd = hijax.vjp_from_jvp[0]
  vjp_bwd_retval = _vjp_bwd_from_expand


vjp_from_expand = (hijax.vjp_from_jvp[0], _vjp_bwd_from_expand)
