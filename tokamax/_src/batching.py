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


class ExpandWithVmapData(hijax.HiPrim):
  """Primitive to make `vmap` data available when `expand`ing."""

  vmap_data: tuple[tuple[Any, Any], ...] = ()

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
    for axis_data, in_dims in reversed(self.vmap_data):
      out_dim = self.batch_dim_rule(axis_data, in_dims)
      fn = _vmap_rule(axis_data, fn, in_dims, out_dim)
    return fn(*to_array(args))

  def expand_with_vmap_data(self, vmap_data, /, *args):
    """Expands the primitive with the given `vmap` data."""
    raise NotImplementedError(
        f'subclass {type(self)} must implement `expand_with_vmap_data`'
    )

  @override
  def vjp_bwd_retval(self, res, outgrad):
    fn = functools.partial(self.vjp_bwd_retval_with_vmap_data, self.vmap_data)
    for axis_data, in_dims in reversed(self.vmap_data):
      res_dim = self.res_batch_dim_rule(axis_data, in_dims)
      out_dim = self.batch_dim_rule(axis_data, in_dims)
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

  def batch_prim(self, axis_data, in_dims) -> tuple[Self, Any]:
    out_dim = self.batch_dim_rule(axis_data, in_dims)
    prim = copy.copy(self)
    prim.in_avals = hijax.unmap_avals(axis_data, self.in_avals, in_dims)
    prim.out_aval = hijax.unmap_avals(axis_data, self.out_aval, out_dim)
    prim.vmap_data = ((axis_data, in_dims), *self.vmap_data)
    prim.params = dict(self.params, vmap_data=prim.vmap_data)
    hijax.HiPrim.__init__(prim)
    return prim, out_dim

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
  if not any(active_mask):
    return jax.tree.unflatten(
        prim.in_tree,
        [hijax.Zero(a.to_ct_aval()) for a in prim.in_avals_flat],
    )
  outgrad = to_array(outgrad)
  bwd_prim = _VjpBwdPrimitive(
      prim, active_mask, jax.tree.map(jax.typeof, outgrad)
  )
  active_cts = iter(bwd_prim(primals, outgrad))
  in_cts_flat = [
      next(active_cts) if act else hijax.Zero(a.to_ct_aval())
      for a, act in zip(prim.in_avals_flat, active_mask, strict=True)
  ]
  return jax.tree.unflatten(prim.in_tree, in_cts_flat)


class _VjpBwdPrimitive(ExpandWithVmapData):
  """`ExpandWithVmapData` wrapper for the backward pass of `prim`."""

  prim: ExpandWithVmapData
  active_mask: tuple[bool, ...]

  def __init__(
      self,
      prim: ExpandWithVmapData,
      active_mask: tuple[bool, ...],
      outgrad_avals: Any,
  ):
    self.in_avals = (prim.in_avals, outgrad_avals)
    self.out_aval = tuple(
        a.to_ct_aval()
        for a, act in zip(prim.in_avals_flat, active_mask, strict=True)
        if act
    )
    self.params = dict(prim=prim, active_mask=active_mask)
    super().__init__()

  @override
  def expand_with_vmap_data(self, vmap_data, /, *args):
    primals, outgrad = args
    outer_vmap_data = tuple(
        (axis_data, primal_dims) for axis_data, (primal_dims, _) in vmap_data
    )
    primals_flat = jax.tree.leaves(primals)
    active_primals = [
        p for p, act in zip(primals_flat, self.active_mask, strict=True) if act
    ]

    def primal_fn(*active_p):
      it = iter(active_p)
      all_p = [
          next(it) if act else p
          for p, act in zip(primals_flat, self.active_mask, strict=True)
      ]
      return self.prim._expand(  # pylint: disable=protected-access
          outer_vmap_data, *jax.tree.unflatten(self.prim.in_tree, all_p)
      )

    _, vjp_fn = jax.vjp(primal_fn, *active_primals)
    return tuple(map(jnp.asarray, vjp_fn(outgrad)))

  @override
  def batch_dim_rule(self, axis_data, dims):
    del axis_data
    out_dim = None if all(d is None for d in jax.tree.leaves(dims)) else 0
    return tuple(out_dim for _ in self.out_aval)

  @override
  def jvp(self, primals, tangents):
    return jax.jvp(self.expand, to_array(primals), to_array(tangents))

  vjp_fwd = hijax.vjp_from_jvp[0]
  vjp_bwd_retval = _vjp_bwd_from_expand


vjp_from_expand = (hijax.vjp_from_jvp[0], _vjp_bwd_from_expand)
