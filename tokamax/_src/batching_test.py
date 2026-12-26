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
"""Batching utility tests."""

from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import hijax
import jax.numpy as jnp
import numpy as np
from tokamax._src import batching


class _RecordVmapPrimitive(batching.ExpandWithVmapData):
  """Test primitive that records the captured vmap stack upon expansion."""

  def __init__(self, in_aval, recorder):
    self.in_avals = (in_aval,)
    self.out_aval = in_aval
    self.params = {}
    self._recorder = recorder
    super().__init__()

  def expand_with_vmap_data(self, vmap_data, *args):
    (x,) = args
    self._recorder.append(
        tuple(
            (
                axis_data.size,
                axis_data.name if isinstance(axis_data.name, str) else None,
                in_dims,
            )
            for axis_data, in_dims in vmap_data
        )
    )
    return x * 2.0

  def batch_dim_rule(self, axis_data, in_dims):
    return in_dims[0]

  def jvp(self, primals, tangents):
    return jax.jvp(self.expand, primals, tangents)

  vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand


class BatchingTest(absltest.TestCase):

  def test_expand_with_vmap_data_squeezes_unit_axes(self):
    """Checks that `ExpandWithVmapData` squeezes a vmap axis of size 1."""

    class _StrictBatchMul(hijax.HiPrim):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand(self, *args):
        a_val, b_val = args
        return a_val * b_val.astype(a_val.dtype)

      def batch(self, axis_data, args, dims):
        del axis_data, args, dims  # Unused.
        raise AssertionError('inner vmap rule must not run for a unit axis')

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

      vjp_fwd, vjp_bwd_retval = hijax.vjp_from_jvp

    def inner(a_val, b_val):
      return _StrictBatchMul(jax.typeof(a_val), jax.typeof(b_val))(a_val, b_val)

    seen_batched_args = []

    class _UnitSqueezePrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, *args):
        a_val, b_val = args
        batched = tuple(
            batching.BatchedShapeDtype(x.shape, x.dtype, ())
            for x in (a_val, b_val)
        )
        for axis_data, dims in vmap_data:
          batched = tuple(
              batching.BatchedShapeDtype(
                  x.shape,
                  x.dtype,
                  (*x.vmap_axes, None if d is None else (d, axis_data.size)),
              )
              for x, d in zip(batched, dims, strict=True)
          )
        seen_batched_args.append(batched)
        return inner(a_val, b_val)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in in_dims) else 0

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def f(a_in, b_in):
      return _UnitSqueezePrim(jax.typeof(a_in), jax.typeof(b_in))(a_in, b_in)

    a = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    b = jnp.flip(a)
    expected = a * b

    def expected_batched_args(vmap_axes):
      return tuple(
          batching.BatchedShapeDtype(x.shape, x.dtype, vmap_axes)
          for x in (a, b)
      )

    with self.subTest('unit_axis'):
      out = jax.vmap(f)(a[None], b[None])
      np.testing.assert_array_equal(out, expected[None])
      self.assertEqual(seen_batched_args[-1], expected_batched_args(((0, 1),)))

    with self.subTest('unit_axis_with_unbatched_arg'):
      out = jax.vmap(f, in_axes=(0, None))(a[None], b)
      np.testing.assert_array_equal(out, expected[None])
      self.assertEqual(
          seen_batched_args[-1],
          (
              batching.BatchedShapeDtype(a.shape, a.dtype, ((0, 1),)),
              batching.BatchedShapeDtype(b.shape, b.dtype, (None,)),
          ),
      )

    with self.subTest('unit_axis_vmap_grad'):
      grad_ab = jax.grad(lambda x, y: jnp.sum(f(x, y)), argnums=(0, 1))
      da, db = jax.vmap(grad_ab)(a[None], b[None])
      np.testing.assert_array_equal(da, b[None])
      np.testing.assert_array_equal(db, a[None])
      self.assertEqual(seen_batched_args[-1], expected_batched_args(((0, 1),)))
      da_only = jax.vmap(jax.grad(lambda x, y: jnp.sum(f(x, y)), argnums=0))(
          a[None], b[None]
      )
      np.testing.assert_array_equal(da_only, b[None])
      b_i32 = jnp.ones((1, 3, 4), dtype=jnp.int32)
      da_with_int = jax.vmap(
          jax.grad(lambda x, idx: jnp.sum(f(x, idx)), argnums=0)
      )(a[None], b_i32)
      np.testing.assert_array_equal(da_with_int, jnp.ones_like(a[None]))

    with self.subTest('axis_of_size_2_still_batches'):
      with self.assertRaisesRegex(
          AssertionError, 'inner vmap rule must not run for a unit axis'
      ):
        jax.vmap(f)(jnp.stack([a, b]), jnp.stack([b, a]))

    with self.subTest('nested_unit_axes'):
      out = jax.vmap(jax.vmap(f))(a[None, None], b[None, None])
      np.testing.assert_array_equal(out, expected[None, None])
      self.assertEqual(
          seen_batched_args[-1], expected_batched_args(((0, 1), (0, 1)))
      )

    with self.subTest('nested_axis_of_size_2_still_batches'):
      stacked = (jnp.stack([a, b]), jnp.stack([b, a]))
      for unit_axis in (0, 1):
        args = tuple(jnp.expand_dims(x, unit_axis) for x in stacked)
        with self.assertRaisesRegex(
            AssertionError, 'inner vmap rule must not run for a unit axis'
        ):
          jax.vmap(jax.vmap(f))(*args)

  def test_batched_shape_dtype_equality(self):
    x = jax.ShapeDtypeStruct((3, 4), jnp.float32)
    x_batched = batching.BatchedShapeDtype((3, 4), jnp.float32, vmap_axes=())
    x_batched_vmap = batching.BatchedShapeDtype(
        (4,), jnp.float32, vmap_axes=((0, 3),)
    )

    self.assertEqual(x_batched, x_batched)
    self.assertEqual(x_batched_vmap, x_batched_vmap)
    self.assertEqual(x_batched, x)
    self.assertEqual(x, x_batched)
    self.assertNotEqual(x_batched, x_batched_vmap)
    self.assertNotEqual(x_batched_vmap, x_batched)
    self.assertNotEqual(x, x_batched_vmap)
    self.assertNotEqual(x_batched_vmap, x)

  def test_vmap_stack(self):
    with self.subTest('no_vmap'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      np.testing.assert_allclose(prim(x), x * 2.0)
      self.assertEqual(recorded, [()])

    with self.subTest('single_vmap'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      out = jax.vmap(prim, in_axes=0)(x)
      np.testing.assert_allclose(out, x * 2.0)
      self.assertEqual(recorded, [((4, None, (0,)),)])

    with self.subTest('nested_vmap'):
      recorded = []
      x = jnp.ones((2, 3, 4), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      out = jax.vmap(jax.vmap(prim, in_axes=0), in_axes=1)(x)
      self.assertEqual(out.shape, (3, 2, 4))
      np.testing.assert_allclose(out, jnp.transpose(x * 2.0, (1, 0, 2)))
      self.assertEqual(recorded, [((3, None, (1,)), (2, None, (0,)))])

    with self.subTest('jvp'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      x_dot = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      primals_out, tangents_out = jax.jvp(
          jax.vmap(prim, in_axes=0), (x,), (x_dot,)
      )
      np.testing.assert_allclose(primals_out, x * 2.0)
      np.testing.assert_allclose(tangents_out, x_dot * 2.0)
      self.assertEqual(recorded, [((4, None, (0,)),)])

    with self.subTest('vjp'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      primals_out, vjp_fn = jax.vjp(jax.vmap(prim, in_axes=0), x)
      (grad,) = vjp_fn(jnp.ones((4, 8), jnp.float32))
      np.testing.assert_allclose(primals_out, x * 2.0)
      np.testing.assert_allclose(grad, jnp.full((4, 8), 2.0))
      self.assertEqual(recorded, [((4, None, (0,)),), ((4, None, (0,)),)])

    with self.subTest('named_axes'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      out = jax.vmap(prim, in_axes=0, axis_name='i')(x)
      np.testing.assert_allclose(out, x * 2.0)
      self.assertEqual(recorded, [((4, 'i', (0,)),)])

  def test_vmap_stack_vmap_of_grad(self):
    with self.subTest('nested_vmap_around_grad'):
      recorded = []
      x = jnp.ones((2, 3, 4), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      loss = lambda y: jnp.sum(jax.vmap(prim, in_axes=0)(y))
      grad = jax.vmap(jax.grad(loss), in_axes=1)(x)
      np.testing.assert_allclose(grad, jnp.full((3, 2, 4), 2.0))
      expected_stack = ((3, None, (1,)), (2, None, (0,)))
      self.assertEqual(recorded, [expected_stack, expected_stack])

    with self.subTest('higher_order_grad'):
      recorded = []
      x = jnp.arange(4, dtype=jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((), jnp.float32), recorded
      )
      d2 = jax.vmap(jax.grad(jax.grad(lambda y: prim(y) ** 2)))(x)
      np.testing.assert_allclose(d2, jnp.full((4,), 8.0))
      self.assertNotEmpty(recorded)
      for entry in recorded:
        self.assertEqual(entry, ((4, None, (0,)),))

    with self.subTest('nested_grad'):
      recorded = []
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
      inner_grad = jax.vmap(jax.grad(lambda z: jnp.sum(prim(z) ** 2)))
      outer_grad = jax.vmap(jax.grad(lambda y: jnp.sum(inner_grad(y))))(x)
      np.testing.assert_allclose(outer_grad, jnp.full((2, 3, 4), 8.0))
      self.assertNotEmpty(recorded)
      for entry in recorded:
        self.assertEqual(entry, ((2, None, (0,)), (3, None, (0,))))

    with self.subTest('non_diff_output_cotangent'):

      class _TupleOutPrim(batching.ExpandWithVmapData):

        def __init__(self, in_aval):
          self.in_avals = (in_aval,)
          self.out_aval = (
              in_aval,
              jax.core.ShapedArray(in_aval.shape, jnp.int32),
          )
          self.params = {}
          super().__init__()

        def expand_with_vmap_data(self, vmap_data, *args):
          del vmap_data
          (x,) = args
          return x * 2.0, jnp.zeros(x.shape, jnp.int32)

        def batch_dim_rule(self, axis_data, in_dims):
          del axis_data
          return (in_dims[0], in_dims[0])

        vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

      for batch_size in (1, 4):
        x = jnp.ones((batch_size, 3), jnp.float32)
        fn = lambda a: _TupleOutPrim(jax.typeof(a))(a)[0].sum()
        g = jax.jit(jax.vmap(jax.grad(fn)))(x)
        np.testing.assert_allclose(g, jnp.full_like(x, 2.0))

  def test_shard_map_with_closed_over_const(self):
    recorded = []
    const = jnp.ones((4,), jnp.float32)
    x = jnp.ones((jax.device_count(), 4), jnp.float32)
    prim = _RecordVmapPrimitive(
        jax.core.ShapedArray((1, 4), jnp.float32), recorded
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ('i',))
    spec = jax.sharding.PartitionSpec('i')

    @jax.jit
    def fn(arr):
      return jax.shard_map(
          lambda a: prim(a) + const,
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
      )(arr)

    np.testing.assert_allclose(fn(x), x * 2.0 + 1.0)

  def test_vjp_unmapped_bfloat16_accumulates_in_float32(self):

    class _MulPrim(batching.ExpandWithVmapData):
      """Test primitive with custom VJP and optional `hijax.Zero` grads."""

      zero_x: bool = False
      zero_w: bool = False

      def __init__(self, x_aval, w_aval, *, zero_x=False, zero_w=False):
        self.in_avals = (x_aval, w_aval)
        self.out_aval = x_aval
        self.params = dict(zero_x=zero_x, zero_w=zero_w)
        self.zero_x = zero_x
        self.zero_w = zero_w
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, *args):
        del vmap_data
        x, w = args
        return x * w

      def vjp_fwd(self, nzs_in, *args):
        del nzs_in
        return self(*args), args

      def vjp_bwd_retval_with_vmap_data(self, vmap_data, res, outgrad):
        del vmap_data
        x, w = res
        if self.zero_x:
          dx = hijax.Zero(jax.typeof(x).to_ct_aval())
        else:
          dx = outgrad * w
        if self.zero_w:
          dw = hijax.Zero(jax.typeof(w).to_ct_aval())
        else:
          dw = outgrad * x
        return (dx, dw)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in jax.tree.leaves(in_dims)) else 0

      def res_batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return in_dims

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

    def prim(x, w, *, zero_x=False, zero_w=False):
      return _MulPrim(
          jax.typeof(x), jax.typeof(w), zero_x=zero_x, zero_w=zero_w
      )(x, w)

    with self.subTest('single_vmap'):
      x = jnp.concatenate(
          [
              jnp.full((1, 4), 256.0, jnp.bfloat16),
              jnp.full((512, 4), 0.5, jnp.bfloat16),
          ],
          axis=0,
      )
      w = jnp.ones((4,), jnp.bfloat16)
      dout = jnp.ones_like(x)

      _, vjp_fn = jax.vjp(jax.vmap(prim, in_axes=(0, None)), x, w)
      dx, dw = jax.jit(vjp_fn)(dout)
      self.assertEqual(dw.dtype, jnp.bfloat16)
      np.testing.assert_array_equal(dx, jnp.ones_like(x))
      np.testing.assert_array_equal(dw, jnp.full((4,), 512.0, jnp.bfloat16))

      jaxpr = jax.make_jaxpr(
          lambda a, b, g: jax.vjp(jax.vmap(prim, in_axes=(0, None)), a, b)[1](g)
      )(x, w, dout)
      reduce_eqns = [
          eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == 'reduce_sum'
      ]
      self.assertNotEmpty(reduce_eqns)
      for eqn in reduce_eqns:
        aval = eqn.outvars[0].aval
        self.assertIsInstance(aval, jax.core.ShapedArray)
        assert isinstance(aval, jax.core.ShapedArray)
        self.assertEqual(aval.dtype, jnp.float32)

    with self.subTest('nested_vmap'):
      x = jnp.concatenate(
          [
              jnp.full((2, 1, 4), 256.0, jnp.bfloat16),
              jnp.full((2, 512, 4), 0.5, jnp.bfloat16),
          ],
          axis=1,
      )
      w = jnp.ones((4,), jnp.bfloat16)
      dout = jnp.ones_like(x)

      fn = jax.vmap(jax.vmap(prim, in_axes=(0, None)), in_axes=(0, None))
      _, vjp_fn = jax.vjp(fn, x, w)
      dx, dw = jax.jit(vjp_fn)(dout)
      self.assertEqual(dw.dtype, jnp.bfloat16)
      np.testing.assert_array_equal(dx, jnp.ones_like(x))
      np.testing.assert_array_equal(dw, jnp.full((4,), 1024.0, jnp.bfloat16))

      jaxpr = jax.make_jaxpr(lambda a, b, g: jax.vjp(fn, a, b)[1](g))(
          x, w, dout
      )
      reduce_eqns = [
          eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == 'reduce_sum'
      ]
      self.assertNotEmpty(reduce_eqns)
      for eqn in reduce_eqns:
        aval = eqn.outvars[0].aval
        self.assertIsInstance(aval, jax.core.ShapedArray)
        assert isinstance(aval, jax.core.ShapedArray)
        self.assertEqual(aval.dtype, jnp.float32)

    with self.subTest('symbolic_zero_unmapped'):
      x = jnp.ones((4, 3), jnp.bfloat16)
      w = jnp.ones((3,), jnp.bfloat16)
      dout = jnp.ones_like(x)
      _, vjp_fn = jax.vjp(
          jax.vmap(lambda a, b: prim(a, b, zero_w=True), in_axes=(0, None)),
          x,
          w,
      )
      dx, dw = jax.jit(vjp_fn)(dout)
      np.testing.assert_array_equal(dx, jnp.ones_like(x))
      np.testing.assert_array_equal(dw, jnp.zeros_like(w))

    with self.subTest('symbolic_zero_mapped'):
      x = jnp.ones((4, 3), jnp.bfloat16)
      w = jnp.ones((3,), jnp.bfloat16)
      dout = jnp.ones_like(x)
      _, vjp_fn = jax.vjp(
          jax.vmap(lambda a, b: prim(a, b, zero_x=True), in_axes=(0, None)),
          x,
          w,
      )
      dx, dw = jax.jit(vjp_fn)(dout)
      np.testing.assert_array_equal(dx, jnp.zeros_like(x))
      np.testing.assert_array_equal(dw, jnp.full((3,), 4.0, jnp.bfloat16))

  def test_axes_map(self):

    class _Pair(NamedTuple):
      x: Any
      y: Any

    with self.subTest('namedtuple_with_tuple_prefix'):
      tree = (_Pair(1, 2),)
      out = batching._axes_map(lambda v, d: (v, d), tree, ((0, None),))
      self.assertEqual(out, (_Pair((1, 0), (2, None)),))

    with self.subTest('dict_prefix_and_tuple_prefix'):
      tree = {'b': 2, 'a': 1}
      out_dict = batching._axes_map(
          lambda v, d: (v, d), tree, {'a': 0, 'b': None}
      )
      self.assertEqual(out_dict, {'a': (1, 0), 'b': (2, None)})
      out_tup = batching._axes_map(lambda v, d: (v, d), tree, (0, None))
      self.assertEqual(out_tup, {'a': (1, 0), 'b': (2, None)})

    with self.subTest('broadcast_none_prefix'):
      tree = {'x': (1, [2, 3]), 'y': 4}
      out = batching._axes_map(lambda v, d: (v, d), tree, None)
      self.assertEqual(
          out, {'x': ((1, None), [(2, None), (3, None)]), 'y': (4, None)}
      )

      zero = hijax.Zero(jax.core.ShapedArray((4,), jnp.float32))
      out_zero = batching._axes_map(
          lambda v, d: (v, d), (zero, 1), None, is_leaf=batching.is_zero
      )
      self.assertEqual(out_zero, ((zero, None), (1, None)))

    with self.subTest('hijax_zero_handling'):
      zero = hijax.Zero(jax.core.ShapedArray((4,), jnp.float32))
      out_leaf = batching._axes_map(
          lambda v, d, s: (batching.is_zero(v), d, s),
          (zero, 1),
          (0, None),
          (1, None),
          is_leaf=batching.is_zero,
      )
      self.assertEqual(out_leaf, ((True, 0, 1), (False, None, None)))

      for inferred_zero in ((), zero, None):
        out_container = batching._axes_map(
            lambda v, d, s: (v, d, s),
            (zero, 1),
            (0, None),
            (inferred_zero, None),
        )
        self.assertIsInstance(out_container[0], hijax.Zero)
        self.assertEqual(out_container[0].aval, zero.aval)
        self.assertEqual(out_container[1], (1, None, None))

    with self.subTest('invalid_prefixes'):
      with self.assertRaises(ValueError):
        batching._axes_map(lambda v, d: v, 1, ())
      with self.assertRaises(ValueError):
        batching._axes_map(lambda v, d: v, (1, 2), (0,))
      with self.assertRaises(ValueError):
        batching._axes_map(lambda v, d: v, {'a': 1, 'b': 2}, {'a': 0, 'c': 1})
      with self.assertRaises(ValueError):
        batching._axes_map(lambda v, d: v, 1, 'bad')

    with self.subTest('namedtuple_expand_with_vmap_data'):

      class _PairAddPrim(batching.ExpandWithVmapData):

        def __init__(self, pair_aval):
          self.in_avals = (pair_aval,)
          self.out_aval = pair_aval.x
          self.params = {}
          super().__init__()

        def expand_with_vmap_data(self, vmap_data, /, *args):
          del vmap_data
          (pair,) = args
          return pair.x + pair.y

        def batch_dim_rule(self, axis_data, in_dims):
          del axis_data
          return in_dims[0][0]

        def jvp(self, primals, tangents):
          return jax.jvp(
              self.expand,
              jax.tree.map(jnp.asarray, primals),
              batching.to_array(tangents),
          )

        vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

      def fn(pair):
        return _PairAddPrim(jax.tree.map(jax.typeof, pair))(pair)

      for batch_size in (1, 3):
        a = jnp.arange(batch_size * 4, dtype=jnp.float32).reshape(batch_size, 4)
        b = a * 2.0
        out = jax.vmap(fn)(_Pair(a, b))
        np.testing.assert_allclose(out, a + b)
        grad = jax.vmap(jax.grad(lambda p: fn(p).sum()))(_Pair(a, b))
        np.testing.assert_allclose(grad.x, jnp.ones_like(a))
        np.testing.assert_allclose(grad.y, jnp.ones_like(b))

  def test_eager_shard_map_symbolic_zeros_custom_vjp(self):

    @jax.custom_vjp
    def _sym_zero_scale(x):
      return x * 3.0

    def _sym_zero_scale_fwd(x):
      return _sym_zero_scale(x.value), None

    def _sym_zero_scale_bwd(res, g):
      del res
      if isinstance(g, jax.custom_derivatives.SymbolicZero):
        return (None,)
      return (g * 3.0,)

    _sym_zero_scale.defvjp(
        _sym_zero_scale_fwd, _sym_zero_scale_bwd, symbolic_zeros=True
    )

    class _SymZeroPrim(batching.ExpandWithVmapData):

      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        (x,) = args
        return _sym_zero_scale(x) + jax.lax.axis_index('i').astype(x.dtype)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return in_dims[0]

      def jvp(self, primals, tangents):
        return jax.jvp(self.expand, primals, tangents)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    class _NestedSymZeroPrim(batching.ExpandWithVmapData):

      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        (x,) = args
        return _SymZeroPrim(jax.typeof(x))(x)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return in_dims[0]

      def jvp(self, primals, tangents):
        return jax.jvp(self.expand, primals, tangents)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ('i',))
    spec = jax.sharding.PartitionSpec('i')
    x = jnp.arange(jax.device_count() * 4, dtype=jnp.float32).reshape(
        jax.device_count(), 4
    )
    dy = jnp.ones_like(x) * 2.0
    expected = (
        x * 3.0 + jnp.arange(jax.device_count(), dtype=jnp.float32)[:, None]
    )

    orig_init = jax._src.shard_map.ShardMapTrace.__init__

    def _init_with_requires_low(trace_self, *args, **kwargs):
      orig_init(trace_self, *args, **kwargs)
      trace_self.requires_low = True

    with mock.patch.object(
        jax._src.shard_map.ShardMapTrace, '__init__', _init_with_requires_low
    ):
      for check_vma in (False, True):
        for prim_cls in (_SymZeroPrim, _NestedSymZeroPrim):
          sharded_fn = jax.shard_map(
              lambda a, cls=prim_cls: cls(jax.typeof(a))(a),
              mesh=mesh,
              in_specs=spec,
              out_specs=spec,
              check_vma=check_vma,
          )
          np.testing.assert_allclose(sharded_fn(x), expected)

          out, vjp_fn = jax.vjp(sharded_fn, x)
          np.testing.assert_allclose(out, expected)
          (grad_x,) = vjp_fn(dy)
          np.testing.assert_allclose(grad_x, dy * 3.0)

        vmapped_sharded = jax.shard_map(
            jax.vmap(lambda a: _SymZeroPrim(jax.typeof(a))(a)),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=check_vma,
        )
        np.testing.assert_allclose(
            vmapped_sharded(x[:, None]), expected[:, None]
        )

      with jax.disable_jit():
        sharded_disabled = jax.shard_map(
            lambda a: _SymZeroPrim(jax.typeof(a))(a),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )
        np.testing.assert_allclose(sharded_disabled(x), expected)

  def test_jvp_from_expand_preserves_symbolic_zeros(self):
    seen_symbolic_zeros = []

    @jax.custom_jvp
    def _inner_mul(a, b):
      return a * b

    def _inner_mul_jvp(primals, tangents):
      a, b = primals
      ta, tb = tangents
      seen_symbolic_zeros.append((
          isinstance(ta, jax.custom_derivatives.SymbolicZero),
          isinstance(tb, jax.custom_derivatives.SymbolicZero),
      ))
      out = a * b
      ta_val = (
          0.0
          if isinstance(ta, jax.custom_derivatives.SymbolicZero)
          else ta * b
      )
      tb_val = (
          0.0
          if isinstance(tb, jax.custom_derivatives.SymbolicZero)
          else a * tb
      )
      return out, ta_val + tb_val

    _inner_mul.defjvp(_inner_mul_jvp, symbolic_zeros=True)

    expand_calls = []
    jvp_calls = []

    class _BilinearPrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        expand_calls.append(True)
        return _inner_mul(*args)

      def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        return _inner_mul(*args)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in in_dims) else 0

      def jvp(self, primals, tangents):
        jvp_calls.append(True)
        return batching.jvp_from_expand(self, primals, tangents)

      lin, linearized = hijax.linearize_from_jvp

      def transpose(self, out_ct, *args):
        batching.transpose_from_expand(self, out_ct, *args)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def fn(a, b):
      return _BilinearPrim(jax.typeof(a), jax.typeof(b))(a, b)

    a = jnp.array([2.0, 3.0], jnp.float32)
    b = jnp.array([5.0, 7.0], jnp.float32)
    ta = jnp.array([1.0, -1.0], jnp.float32)

    # Differentiating only w.r.t. `a` keeps `b`'s tangent as a SymbolicZero.
    out, out_t = jax.jvp(lambda x: fn(x, b), (a,), (ta,))
    np.testing.assert_allclose(out, a * b)
    np.testing.assert_allclose(out_t, ta * b)
    self.assertEqual(seen_symbolic_zeros[-1], (False, True))

    # All-zero / float0 tangents short-circuit inside `jvp_from_expand`.
    class _IntFloatPrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = b_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        a_int, b_val = args
        return _inner_mul(a_int.astype(b_val.dtype), b_val)

      def jvp(self, primals, tangents):
        jvp_calls.append(True)
        return batching.jvp_from_expand(self, primals, tangents)

      lin, linearized = hijax.linearize_from_jvp

    def int_float_fn(a_int, b_val):
      return _IntFloatPrim(jax.typeof(a_int), jax.typeof(b_val))(a_int, b_val)

    a_int = jnp.array([2, 3], jnp.int32)
    seen_symbolic_zeros.clear()
    jvp_calls.clear()
    out0, lin0 = jax.linearize(lambda x: int_float_fn(x, b), a_int)
    np.testing.assert_allclose(out0, a_int.astype(b.dtype) * b)
    np.testing.assert_allclose(
        lin0(np.zeros(a_int.shape, jax.dtypes.float0)), jnp.zeros_like(b)
    )
    self.assertLen(jvp_calls, 1)
    self.assertEmpty(seen_symbolic_zeros)

    # `jax.linearize` on both primal and VJP backward, plus `linear_transpose`.
    prim_out, lin_fn = jax.linearize(fn, a, b)
    np.testing.assert_allclose(prim_out, a * b)
    np.testing.assert_allclose(lin_fn(ta, jnp.zeros_like(b)), ta * b)

    bwd_out, bwd_lin = jax.linearize(
        lambda x, y, g: jax.vjp(fn, x, y)[1](g), a, b, ta
    )
    np.testing.assert_allclose(bwd_out[0], b * ta)
    np.testing.assert_allclose(bwd_out[1], a * ta)
    db_a, db_b = bwd_lin(ta, jnp.zeros_like(b), jnp.zeros_like(ta))
    np.testing.assert_allclose(db_a, jnp.zeros_like(a))
    np.testing.assert_allclose(db_b, ta * ta)

    (transposed_a,) = jax.linear_transpose(lambda x: fn(x, b), a)(ta)
    np.testing.assert_allclose(transposed_a, ta * b)

    # Mixed-batch `vmap` over `vjp` with `out_axes=(None, 0)`, incl. batch=0.
    for batch in (3, 1, 0):
      a_b = jnp.ones((batch, 2), jnp.float32) * 2.0

      def vjp_one(x_i, y_i, g_i):
        return jax.vjp(fn, x_i, y_i)[1](g_i)

      expand_calls.clear()
      jax.eval_shape(
          jax.vmap(vjp_one, in_axes=(0, None, None), out_axes=(None, 0)),
          a_b,
          b,
          ta,
      )
      self.assertEmpty(expand_calls)

      da, db = jax.jit(
          jax.vmap(vjp_one, in_axes=(0, None, None), out_axes=(None, 0))
      )(a_b, b, ta)
      self.assertEqual(da.shape, (2,))
      self.assertEqual(db.shape, (batch, 2))
      np.testing.assert_allclose(da, b * ta)
      np.testing.assert_allclose(db, a_b * ta)

  def test_vjp_bwd_unit_axis_does_not_call_inner_batch(self):

    class _StrictBatchMul(hijax.HiPrim):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand(self, *args):
        a_val, b_val = args
        return a_val * b_val

      def batch(self, axis_data, args, dims):
        del axis_data, args, dims
        raise AssertionError('inner vmap rule must not run for a unit axis')

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

      vjp_fwd, vjp_bwd_retval = hijax.vjp_from_jvp

    class _StrictPrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        a_val, b_val = args
        return _StrictBatchMul(jax.typeof(a_val), jax.typeof(b_val))(
            a_val, b_val
        )

      def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
        return self.expand_with_vmap_data(vmap_data, *args)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in in_dims) else 0

      def jvp(self, primals, tangents):
        return batching.jvp_from_expand(self, primals, tangents)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def fn(a_val, b_val):
      return _StrictPrim(jax.typeof(a_val), jax.typeof(b_val))(a_val, b_val)

    a_1 = jnp.array([[2.0, 3.0]], jnp.float32)
    b = jnp.array([5.0, 7.0], jnp.float32)
    g = jnp.array([1.0, -2.0], jnp.float32)

    def vjp_one(x_i, y_i, g_i):
      return jax.vjp(fn, x_i, y_i)[1](g_i)

    da, db = jax.jit(
        jax.vmap(vjp_one, in_axes=(0, None, None), out_axes=(None, 0))
    )(a_1, b, g)
    self.assertEqual(da.shape, (2,))
    self.assertEqual(db.shape, (1, 2))
    np.testing.assert_allclose(da, b * g)
    np.testing.assert_allclose(db, a_1 * g)

    # Genuine `NotImplementedError` inside `_abstract_expand_with_vmap_data`
    # must propagate rather than silently falling back in `batch_dim_rule`.
    class _BrokenAbstractPrim(_StrictPrim):

      def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data, args
        raise NotImplementedError('unsupported abstract op')

    def broken_vjp(x_i, y_i, g_i):
      return jax.vjp(
          lambda u, v: _BrokenAbstractPrim(jax.typeof(u), jax.typeof(v))(u, v),
          x_i,
          y_i,
      )[1](g_i)

    with self.assertRaisesRegex(NotImplementedError, 'unsupported abstract op'):
      jax.eval_shape(
          jax.vmap(broken_vjp, in_axes=(0, None, None)),
          jnp.ones((3, 2), jnp.float32),
          b,
          g,
      )

  def test_vjp_from_expand_partial_and_all_zero_outgrads(self):
    expand_calls = []

    class _MultiOutPrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = (a_aval, a_aval)
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        expand_calls.append(True)
        a_val, b_val = args
        return a_val * b_val, a_val + b_val * 2.0

      def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
        a_val, b_val = args
        return a_val * b_val, a_val + b_val * 2.0

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        d = None if all(x is None for x in in_dims) else 0
        return (d, d)

      def jvp(self, primals, tangents):
        return batching.jvp_from_expand(self, primals, tangents)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def fn(a_val, b_val):
      return _MultiOutPrim(jax.typeof(a_val), jax.typeof(b_val))(a_val, b_val)

    a = jnp.array([2.0, 3.0], jnp.float32)
    b = jnp.array([5.0, 7.0], jnp.float32)

    # Partial float outgrad: only the first output gets a non-zero cotangent.
    partial_grad = jax.grad(lambda u, v: fn(u, v)[0].sum(), argnums=(0, 1))
    jaxpr_partial = jax.make_jaxpr(partial_grad)(a, b).jaxpr
    bwd_prims = [
        eqn.params['_prim']
        for eqn in jaxpr_partial.eqns
        if isinstance(eqn.params.get('_prim'), batching._VjpBwdPrimitive)
    ]
    self.assertLen(bwd_prims, 1)
    self.assertEqual(bwd_prims[0].outgrad_mask, (True, False))
    da, db = jax.jit(partial_grad)(a, b)
    np.testing.assert_allclose(da, b)
    np.testing.assert_allclose(db, a)

    a_b = jnp.ones((3, 2), jnp.float32) * 2.0
    da_v, db_v = jax.jit(
        jax.vmap(partial_grad, in_axes=(0, None), out_axes=(None, 0))
    )(a_b, b)
    self.assertEqual(da_v.shape, (2,))
    self.assertEqual(db_v.shape, (3, 2))
    np.testing.assert_allclose(da_v, b)
    np.testing.assert_allclose(db_v, a_b)

    # Direct rule call with all-zero outgrads or all-False `nzs_in`
    # short-circuits and returns symbolic `hijax.Zero` input cotangents.
    a_aval = jax.typeof(a)
    prim = _MultiOutPrim(a_aval, jax.typeof(b))
    zero_ct = hijax.Zero(a_aval.to_ct_aval())
    expand_calls.clear()
    cts_zero_out = batching.vjp_from_expand[1](
        prim, ((a, b), (True, True)), (zero_ct, zero_ct)
    )
    self.assertLen(cts_zero_out, 2)
    for ct in cts_zero_out:
      self.assertIsInstance(ct, hijax.Zero)
      self.assertEqual(ct.aval, a_aval.to_ct_aval())
    self.assertEmpty(expand_calls)

    cts_inactive = batching.vjp_from_expand[1](
        prim, ((a, b), (False, False)), (jnp.ones_like(a), jnp.ones_like(a))
    )
    self.assertLen(cts_inactive, 2)
    for ct in cts_inactive:
      self.assertIsInstance(ct, hijax.Zero)
      self.assertEqual(ct.aval, a_aval.to_ct_aval())
    self.assertEmpty(expand_calls)

  def test_transpose_from_expand_int_to_int(self):

    class _IntScalePrim(batching.ExpandWithVmapData):

      def __init__(self, x_aval, y_aval):
        self.in_avals = (x_aval, y_aval)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        x_int, y_float = args
        del y_float
        return x_int * jnp.int32(3)

      def transpose(self, out_ct, *args):
        batching.transpose_from_expand(self, out_ct, *args)

    x_int = jnp.array([1, 2, 3], jnp.int32)
    y_float = jnp.array([1.0], jnp.float32)
    ct_int = jnp.array([4, -5, 6], jnp.int32)

    def fn(x):
      return _IntScalePrim(jax.typeof(x), jax.typeof(y_float))(x, y_float)

    (tx,) = jax.jit(jax.linear_transpose(fn, x_int))(ct_int)
    self.assertEqual(tx.dtype, jnp.int32)
    np.testing.assert_array_equal(tx, ct_int * jnp.int32(3))

  def test_vjp_from_expand_float0_primal_under_vmap(self):

    class _Float0PrimalPrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval, f0_aval):
        self.in_avals = (a_aval, b_aval, f0_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, /, *args):
        del vmap_data
        a_val, b_val, _ = args
        return a_val * b_val

      def _abstract_expand_with_vmap_data(self, vmap_data, /, *args):
        return self.expand_with_vmap_data(vmap_data, *args)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in in_dims) else 0

      def jvp(self, primals, tangents):
        return batching.jvp_from_expand(self, primals, tangents)

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def fn(a_val, b_val, f0_val):
      return _Float0PrimalPrim(
          jax.typeof(a_val), jax.typeof(b_val), jax.typeof(f0_val)
      )(a_val, b_val, f0_val)

    b = jnp.array([5.0, 7.0], jnp.float32)
    g = jnp.array([1.0, -2.0], jnp.float32)

    def vjp_one(a_i, b_i, f0_i, g_i):
      da, db, _ = jax.vjp(fn, a_i, b_i, f0_i)[1](g_i)
      return da, db

    for batch in (3, 1, 0):
      a_b = jnp.ones((batch, 2), jnp.float32) * 2.0
      for f0_axis in (None, 0):
        f0_shape = (2,) if f0_axis is None else (batch, 2)
        f0 = np.zeros(f0_shape, jax.dtypes.float0)
        da, db = jax.jit(
            jax.vmap(
                vjp_one, in_axes=(0, None, f0_axis, None), out_axes=(None, 0)
            )
        )(a_b, b, f0, g)
        self.assertEqual(da.shape, (2,))
        self.assertEqual(db.shape, (batch, 2))
        np.testing.assert_allclose(da, b * g)
        np.testing.assert_allclose(db, a_b * g)

  def test_jacrev_filters_unmapped_primal_vmap_axes(self):
    recorded = []
    x = jnp.array([1.0, 2.0, 3.0], jnp.float32)

    def fn(a):
      return _RecordVmapPrimitive(jax.typeof(a), recorded)(a)

    jac = jax.jit(jax.jacrev(fn))(x)
    np.testing.assert_allclose(jac, jnp.eye(3, dtype=jnp.float32) * 2.0)
    self.assertEqual(recorded, [()])


if __name__ == '__main__':
  absltest.main()
