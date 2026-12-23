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
"""Tests for ArgSpec, ShardMapSpec, and mesh concretization."""

from typing import Any, ClassVar

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmarking
from tokamax._src import numerics
from tokamax._src.autotuning import arg_spec
from tokamax._src.ops import op as op_lib

P = jax.sharding.PartitionSpec


class _ShardedArrayInitializer(numerics.ArrayInitializer):

  def __init__(self, shape, dtype, sharding=None):
    self._shape = shape
    self._dtype = jnp.dtype(dtype)
    self.sharding = sharding

  @property
  def shape(self):
    return self._shape

  @property
  def dtype(self):
    return self._dtype

  def __call__(self, rng):
    del rng
    return jnp.zeros(self._shape, dtype=self._dtype)

  def with_sharding(self, sharding):
    return _ShardedArrayInitializer(self._shape, self._dtype, sharding=sharding)


class _ShardMapOp(op_lib.Op[Any, jax.Array, None, op_lib.NullConfig, Any]):
  """Simple op that expects to run inside `jax.shard_map`."""

  config_cls: ClassVar[type[op_lib.NullConfig]] = op_lib.NullConfig

  def _fwd(
      self,
      x: jax.Array,
      w: jax.Array,
      *,
      scale: float = 1.0,
      axis_name: str = 'd',
      return_residuals: bool = False,
      config: op_lib.NullConfig,
  ) -> tuple[jax.Array, None]:
    del return_residuals, config
    idx = jax.lax.axis_index(axis_name)
    return (x + w) * scale + idx, None


class ArgSpecTest(absltest.TestCase):

  def test_num_devices_from_shard_map(self):
    mesh = jax.sharding.AbstractMesh((8,), ('d',))
    spec = arg_spec.ArgSpec(
        args={'x': jax.ShapeDtypeStruct((4, 8), jnp.float32)},
        shard_map=arg_spec.ShardMapSpec(mesh=mesh, in_specs={'x': P('d')}),
    )
    self.assertEqual(spec.num_devices, 8)

  def test_concretize_meshes(self):
    devices = jax.devices()
    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sharding = jax.sharding.NamedSharding(mesh, P('d'))
    args = {
        'mesh': mesh,
        'x': jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=sharding),
        'init': _ShardedArrayInitializer(
            (4, 8), jnp.float32, sharding=sharding
        ),
        'idx': numerics.RangedArrayInitializer(
            (4,), jnp.int32, 0, 10, sharding=sharding
        ),
    }
    concrete = arg_spec.concretize_meshes(args, devices=devices)
    self.assertIsInstance(concrete['mesh'], jax.sharding.Mesh)
    self.assertEqual(concrete['x'].sharding.mesh, concrete['mesh'])
    self.assertIsInstance(concrete['init'], _ShardedArrayInitializer)
    self.assertIsInstance(concrete['init'].sharding, jax.NamedSharding)
    self.assertEqual(concrete['init'].sharding.mesh, concrete['mesh'])
    self.assertEqual(concrete['idx'].sharding.mesh, concrete['mesh'])

  def test_concretize_mesh_raises_when_insufficient_devices(self):
    mesh = jax.sharding.AbstractMesh((len(jax.devices()) + 1,), ('d',))
    with self.assertRaisesRegex(ValueError, 'requires'):
      arg_spec.concretize_mesh(mesh)

  def test_lift_shard_map_args_scales_sharded_dims(self):
    devices = [jax.devices()[0]] * 2
    mesh = jax.sharding.AbstractMesh((2,), ('d',))
    sm = arg_spec.ShardMapSpec(
        mesh=mesh,
        in_specs={'x': P('d'), 'w': P(), 'ids': P('d')},
        out_specs=P('d'),
    )
    local_args = {
        'x': jax.ShapeDtypeStruct((4, 8), jnp.float32),
        'w': jax.ShapeDtypeStruct((4, 8), jnp.float32),
        'ids': numerics.RangedArrayInitializer((4, 2), jnp.int32, 0, 16),
        'scale': 2.0,
    }
    lifted = arg_spec.lift_shard_map_args(local_args, sm, devices=devices)
    self.assertEqual(lifted['x'].shape, (8, 8))
    self.assertEqual(lifted['x'].sharding.spec, P('d'))
    self.assertEqual(lifted['w'].shape, (4, 8))
    self.assertEqual(lifted['w'].sharding.spec, P())
    self.assertEqual(lifted['ids'].shape, (8, 2))
    self.assertEqual(lifted['ids'].sharding.spec, P('d'))
    self.assertEqual(lifted['scale'], 2.0)

  def test_wrap_shard_map_executes_and_standardizes(self):
    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sm = arg_spec.ShardMapSpec(
        mesh=mesh,
        in_specs={'x': P('d'), 'w': P()},
        out_specs=P('d'),
        check_vma=False,
    )
    local_args = {
        'x': jax.ShapeDtypeStruct((4, 8), jnp.float32),
        'w': jax.ShapeDtypeStruct((4, 8), jnp.float32),
        'scale': 2.0,
        'axis_name': 'd',
    }
    op = _ShardMapOp()
    lifted = arg_spec.lift_shard_map_args(local_args, sm)
    wrapped = arg_spec.wrap_shard_map(op, sm)
    fn, arrays = benchmarking.standardize_function(wrapped, kwargs=lifted)
    out = jax.jit(fn)(arrays)
    self.assertEqual(out.shape, (4, 8))  # pyrefly: ignore[missing-attribute]
    np.testing.assert_allclose(
        np.asarray(out), (np.asarray(arrays[0]) + np.asarray(arrays[1])) * 2.0
    )

  def test_wrap_shard_map_positional_only_and_abstract_lower(self):
    def f(x, /, scale=1.0):
      return x * scale + jax.lax.axis_index('d')

    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sm = arg_spec.ShardMapSpec(
        mesh=mesh, in_specs={'x': P('d')}, out_specs=P('d')
    )
    lifted = arg_spec.lift_shard_map_args(
        {
            'x': numerics.RangedArrayInitializer((4,), jnp.int32, 1, 5),
            'scale': 3,
        },
        sm,
    )
    wrapped = arg_spec.wrap_shard_map(f, sm)
    fn, abstract_args = benchmarking.standardize_function(
        wrapped, lifted['x'], kwargs={'scale': lifted['scale']}, seed=None
    )
    compiled = jax.jit(fn).lower(abstract_args).compile()
    concrete_args = numerics.random_initialize(abstract_args)
    np.testing.assert_array_equal(
        np.asarray(compiled(concrete_args)), np.asarray(concrete_args[0]) * 3
    )

  def test_lift_shard_map_args_rejects_over_ranked_pspec(self):
    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sm = arg_spec.ShardMapSpec(mesh=mesh, in_specs={'x': P(None, 'd')})
    with self.assertRaisesRegex(ValueError, 'beyond local shape'):
      arg_spec.lift_shard_map_args(
          {'x': jax.ShapeDtypeStruct((4,), jnp.float32)}, sm
      )

  def test_bind_arg_spec_sets_manual_mesh_matching_shard_map(self):
    seen_meshes = []

    class _TopologyOp(op_lib.Op[Any, jax.Array, None, op_lib.NullConfig, Any]):
      config_cls: ClassVar[type[op_lib.NullConfig]] = op_lib.NullConfig

      def bind(
          self,
          x: jax.Array,
          *,
          axis_names: tuple[str, ...] = ('d',),
          mesh_shape: tuple[int, ...] | None = None,
          return_residuals: bool = False,
      ) -> op_lib.BoundArguments:
        if mesh_shape is None:
          amesh = jax.sharding.get_abstract_mesh()
          seen_meshes.append(amesh)
          mesh_shape = tuple(amesh.shape[a] for a in axis_names)
        return super().bind(
            x,
            axis_names=axis_names,
            mesh_shape=mesh_shape,
            return_residuals=return_residuals,
        )

      def _fwd(
          self,
          x: jax.Array,
          *,
          axis_names: tuple[str, ...] = ('d',),
          mesh_shape: tuple[int, ...] | None = None,
          return_residuals: bool = False,
          config: op_lib.NullConfig,
      ) -> tuple[jax.Array, None]:
        del axis_names, mesh_shape, return_residuals, config
        return x, None

    op = _TopologyOp()
    local_x = jax.ShapeDtypeStruct((4, 8), jnp.float32)
    spec_1d = arg_spec.ArgSpec(
        args={'x': local_x, 'axis_names': ('d',)},
        shard_map=arg_spec.ShardMapSpec(
            mesh=jax.sharding.AbstractMesh((8,), ('d',)),
            in_specs={'x': P('d')},
            out_specs=P('d'),
        ),
    )
    spec_2d = arg_spec.ArgSpec(
        args={'x': local_x, 'axis_names': ('x', 'y')},
        shard_map=arg_spec.ShardMapSpec(
            mesh=jax.sharding.AbstractMesh((2, 4), ('x', 'y')),
            in_specs={'x': P('x', 'y')},
            out_specs=P('x', 'y'),
        ),
    )

    ba_1d = arg_spec.bind_arg_spec(op, spec_1d)
    ba_2d = arg_spec.bind_arg_spec(op, spec_2d)
    self.assertEqual(ba_1d.arguments['mesh_shape'], (8,))
    self.assertEqual(ba_2d.arguments['mesh_shape'], (2, 4))
    self.assertNotEqual(ba_1d.autotuning_cache_key, ba_2d.autotuning_cache_key)
    self.assertEqual(seen_meshes[0].axis_types, (jax.sharding.AxisType.Manual,))
    self.assertEqual(
        seen_meshes[1].axis_types,
        (jax.sharding.AxisType.Manual, jax.sharding.AxisType.Manual),
    )

    sm_1 = arg_spec.ShardMapSpec(
        mesh=jax.sharding.AbstractMesh((1,), ('d',)),
        in_specs={'x': P('d')},
        out_specs=P('d'),
    )
    spec_1 = arg_spec.ArgSpec(
        args={'x': local_x, 'axis_names': ('d',)},
        shard_map=sm_1,
    )
    offline_ba = arg_spec.bind_arg_spec(op, spec_1)
    runtime_keys = []

    def _record_bind(x, *, axis_names=('d',)):
      runtime_keys.append(
          op.bind(x, axis_names=axis_names).autotuning_cache_key
      )
      return x

    wrapped = arg_spec.wrap_shard_map(_record_bind, sm_1)
    lifted = arg_spec.lift_shard_map_args(spec_1.args, sm_1)
    jax.jit(wrapped, static_argnames=('axis_names',))(
        **numerics.random_initialize(lifted)
    )
    self.assertEqual(runtime_keys, [offline_ba.autotuning_cache_key])

  def test_wrap_shard_map_pytree_args_and_check_vma(self):
    def f(pair):
      x, scale = pair
      return x * scale

    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sm = arg_spec.ShardMapSpec(
        mesh=mesh, in_specs={'pair': P('d')}, out_specs=P('d'), check_vma=True
    )
    local_args = {
        'pair': (numerics.RangedArrayInitializer((4,), jnp.int32, 1, 5), 2)
    }
    lifted = arg_spec.lift_shard_map_args(local_args, sm)
    wrapped = arg_spec.wrap_shard_map(f, sm)
    fn, args = benchmarking.standardize_function(wrapped, kwargs=lifted)
    np.testing.assert_array_equal(
        np.asarray(jax.jit(fn)(args)), np.asarray(args[0]) * 2
    )

  def test_wrap_shard_map_unpacks_var_keyword_in_specs(self):
    seen_vmas: dict[str, frozenset[str]] = {}
    bind_calls: list[set[str]] = []

    class _VarKwOp(op_lib.Op[Any, jax.Array, None, op_lib.NullConfig, Any]):
      config_cls: ClassVar[type[op_lib.NullConfig]] = op_lib.NullConfig

      def bind(self, *args: Any, **kwargs: Any) -> op_lib.BoundArguments:
        bind_calls.append(set(kwargs))
        return super().bind(*args, **kwargs)

      def _fwd(
          self,
          x: jax.Array,
          w: tuple[jax.Array, int],
          u: jax.Array,
          *,
          scale: float = 1.0,
          return_residuals: bool = False,
          config: op_lib.NullConfig,
      ) -> tuple[jax.Array, None]:
        del return_residuals, config
        seen_vmas['x'] = jax.typeof(x).manual_axis_type.varying
        seen_vmas['w'] = jax.typeof(w[0]).manual_axis_type.varying
        seen_vmas['u'] = jax.typeof(u).manual_axis_type.varying
        return (x + w[0] * w[1] + u) * scale, None

    mesh = jax.sharding.AbstractMesh((1,), ('d',))
    sm = arg_spec.ShardMapSpec(
        mesh=mesh,
        in_specs={'x': P('d'), 'w': P('d')},
        out_specs=P('d'),
        check_vma=True,
    )
    local_args = {
        'x': jax.ShapeDtypeStruct((4,), jnp.float32),
        'w': (jax.ShapeDtypeStruct((4,), jnp.float32), 2),
        'u': jax.ShapeDtypeStruct((4,), jnp.float32),
        'scale': 3.0,
    }
    lifted = arg_spec.lift_shard_map_args(local_args, sm)
    concrete = numerics.random_initialize(lifted, seed=0)
    wrapped = arg_spec.wrap_shard_map(_VarKwOp(), sm)
    fn, arrays = benchmarking.standardize_function(wrapped, kwargs=concrete)
    out = jax.jit(fn)(arrays)
    self.assertEqual(
        bind_calls[0] - {'return_residuals'}, {'x', 'w', 'u', 'scale'}
    )
    self.assertEqual(
        seen_vmas,
        {'x': frozenset({'d'}), 'w': frozenset({'d'}), 'u': frozenset()},
    )
    expected = (
        np.asarray(concrete['x'])
        + np.asarray(concrete['w'][0]) * 2
        + np.asarray(concrete['u'])
    ) * 3.0
    np.testing.assert_allclose(np.asarray(out), expected)

    # Empty **kwargs and positional-only name collision stay intact.
    kw_vma: list[frozenset[str]] = []

    def f(x, /, **kw):
      if kw:
        kw_vma.append(jax.typeof(kw['x']).manual_axis_type.varying)
        return x + kw['x']
      return x

    sm_f = arg_spec.ShardMapSpec(
        mesh=mesh, in_specs={'x': P('d')}, out_specs=P('d'), check_vma=True
    )
    wrapped_empty = arg_spec.wrap_shard_map(f, sm_f)
    concrete_mesh = arg_spec.concretize_mesh(mesh)
    x_arr = jax.device_put(
        jnp.arange(4, dtype=jnp.float32),
        jax.NamedSharding(concrete_mesh, P('d')),
    )
    x_kw = x_arr * 10
    np.testing.assert_array_equal(
        np.asarray(jax.jit(wrapped_empty)(x_arr)), x_arr
    )
    np.testing.assert_array_equal(
        np.asarray(wrapped_empty(x_arr, x=x_kw)), x_arr + x_kw
    )
    self.assertEqual(kw_vma, [frozenset({'d'})])

    # Regular dict-typed parameters are not unpacked as VAR_KEYWORD.
    dict_vma: list[frozenset[str]] = []

    def g(extra):
      dict_vma.append(jax.typeof(extra['x']).manual_axis_type.varying)
      return extra['x']

    wrapped_dict = arg_spec.wrap_shard_map(
        g,
        arg_spec.ShardMapSpec(
            mesh=mesh, in_specs={'x': P('d')}, out_specs=P(), check_vma=True
        ),
    )
    rep_x = jax.device_put(
        jnp.arange(4, dtype=jnp.float32), jax.NamedSharding(concrete_mesh, P())
    )
    jax.jit(wrapped_dict)(extra={'x': rep_x})
    self.assertEqual(dict_vma, [frozenset()])


if __name__ == '__main__':
  absltest.main()
