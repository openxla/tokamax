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
import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental import layout
import jax.numpy as jnp
import numpy as np
import qwix
from tokamax._src import batching
from tokamax._src import numerics


class _ShardedCustomArrayInitializer(numerics.ArrayInitializer):

  def __init__(
      self,
      shape: tuple[int, ...],
      dtype: jax.typing.DTypeLike,
      sharding: jax.sharding.Sharding | None = None,
      custom_attr: str = 'test_value',
  ):
    self._shape = shape
    self._dtype = jnp.dtype(dtype)
    self.sharding = sharding
    self.custom_attr = custom_attr

  @property
  def shape(self) -> tuple[int, ...]:
    return self._shape

  @property
  def dtype(self) -> jnp.dtype:
    return self._dtype

  def __call__(self, rng: np.random.Generator) -> np.ndarray:
    del rng
    return np.ones(self.shape, dtype=self.dtype)

  def with_sharding(
      self, sharding: jax.sharding.Sharding
  ) -> '_ShardedCustomArrayInitializer':
    return _ShardedCustomArrayInitializer(
        self._shape,
        self._dtype,
        sharding=sharding,
        custom_attr=self.custom_attr,
    )


class _ShardedShapeDtypeInitializer(
    jax.ShapeDtypeStruct, numerics.ArrayInitializer
):

  def __init__(
      self,
      shape: tuple[int, ...],
      dtype: jax.typing.DTypeLike,
      sharding: jax.sharding.Sharding | None = None,
  ):
    super().__init__(shape, dtype, sharding=sharding)

  def __call__(self, rng: np.random.Generator) -> np.ndarray:
    del rng
    return np.ones(self.shape, dtype=self.dtype)

  def with_sharding(
      self, sharding: jax.sharding.Sharding
  ) -> '_ShardedShapeDtypeInitializer':
    return _ShardedShapeDtypeInitializer(
        self.shape, self.dtype, sharding=sharding
    )


class NumericsTest(parameterized.TestCase):

  def test_initializer_consistency(self):
    kwargs = {
        'u': 'test',
        'x': batching.BatchedShapeDtype((4,), jnp.float32, vmap_axes=((0, 3),)),
        'y': 3.4,
        'z': jax.ShapeDtypeStruct((4,), jnp.bool_),
    }
    kwargs_random = numerics.random_initialize(kwargs)
    chex.assert_trees_all_equal_structs(kwargs, kwargs_random)

  @parameterized.parameters([True, False])
  def test_numeric_summary(self, equal_nan):
    x = jnp.array([[1.2, -2.3], [jnp.nan, 3.4]], dtype=jnp.float32)
    y = np.array([[1.2, -2.3], [np.nan, -20.0]], dtype=np.float32)

    summary_diff = numerics.array_diff_summary(x, y, equal_nan=equal_nan)
    expected = (3.4, -20.0) if equal_nan else (np.nan, np.nan)

    chex.assert_trees_all_close(
        summary_diff.max_absolute_diff_values,
        expected,
    )

    expected = 3.4 + 20.0 if equal_nan else np.nan
    chex.assert_trees_all_close(summary_diff.max_absolute_diff, expected)
    self.assertFalse(summary_diff.allclose)
    self.assertTrue(np.isnan(summary_diff.l2_diff))

    summary = numerics.array_numeric_summary(x)

    self.assertEqual(summary.has_inf, False)
    self.assertEqual(summary.has_nan, True)
    self.assertLess(abs(summary.max - 3.4), 0.0001)

  def test_array_diff_summary_no_nan(self):
    x = jnp.array([2.0, 2.0], dtype=jnp.float32)
    y = np.array([-1.0, -2.0], dtype=np.float32)

    summary_diff = numerics.array_diff_summary(x, y)
    self.assertEqual(summary_diff.max_absolute_diff_values, (2.0, -2.0))
    self.assertEqual(summary_diff.max_absolute_diff, 4.0)
    self.assertEqual(summary_diff.l2_diff, 5.0)

  @parameterized.product(
      equal_nan=(True, False), chunk_size=(1, 2, 4), use_jax=(True, False)
  )
  def test_array_diff_summary_chunked_matches_unchunked(
      self, equal_nan, chunk_size, use_jax
  ):
    # Small chunks put NaNs and infs on both sides of chunk boundaries, and with
    # chunks of 1 or 2 the first chunk is all NaN.
    x = np.array(
        [[np.nan, np.nan, 1.0], [10.0, np.inf, 2.0], [3.0, np.nan, 4.0]],
        dtype=np.float32,
    )
    y = np.array(
        [[np.nan, np.nan, 1.0], [7.0, 0.0, 6.0], [3.0, 1.0, 4.0]],
        dtype=np.float32,
    )
    if use_jax:
      x, y = jnp.asarray(x), jnp.asarray(y)
    unchunked = numerics.array_diff_summary(x, y, equal_nan=equal_nan)
    with mock.patch.object(numerics, '_DIFF_CHUNK_SIZE', chunk_size):
      chunked = numerics.array_diff_summary(x, y, equal_nan=equal_nan)
    chex.assert_trees_all_close(
        dataclasses.asdict(chunked), dataclasses.asdict(unchunked)
    )

  def test_random_initialize_consistency(self):
    # To allow numerics comparisons over time, the random initializer should
    # always produce the same results.

    dtypes = (
        jnp.bool_,
        jnp.bfloat16,
        jnp.float16,
        jnp.float32,
        jnp.float8_e4m3fn,
        jnp.int4,
        jnp.int8,
        jnp.int32,
        jnp.int64,
        jnp.uint4,
        jnp.uint8,
        jnp.uint32,
        jnp.uint64,
    )
    shape = (50,)
    kwargs = {d.dtype.name: jax.ShapeDtypeStruct(shape, d) for d in dtypes}
    kwargs = numerics.random_initialize(kwargs)
    kwargs = jax.tree.map(
        lambda x: np.sum(np.array(x).astype(np.float64)), kwargs
    )

    kwargs_expected = {
        'bfloat16': np.float64(9.586051940917969),
        'bool': np.float64(31.0),
        'float16': np.float64(3.045166015625),
        'float32': np.float64(3.760611795121804),
        'float8_e4m3fn': np.float64(-3.7890625),
        'int32': np.float64(-86.0),
        'int4': np.float64(-87.0),
        'int64': np.float64(-10.0),
        'int8': np.float64(-637.0),
        'uint32': np.float64(3459.0),
        'uint4': np.float64(363.0),
        'uint64': np.float64(2976.0),
        'uint8': np.float64(3060.0),
    }

    chex.assert_trees_all_close(kwargs, kwargs_expected)

  @parameterized.product(
      dtype=(jnp.bool_, jnp.float32, jnp.int32, jnp.uint8),
      shape=((2, 3, 4), (64, 128, 128)),
  )
  def test_random_initialize_layout(self, dtype, shape):
    if jax.default_backend() == 'tpu':
      self.skipTest('Test broken on TPU')

    no_sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    format_ = layout.Format(layout.Layout((1, 2, 0), ()), no_sharding)
    spec_with_layout = jax.ShapeDtypeStruct(shape, dtype, sharding=format_)
    actual = numerics.random_initialize(spec_with_layout)
    expected = numerics.random_initialize(jax.ShapeDtypeStruct(shape, dtype))
    chex.assert_trees_all_close(actual, expected)
    self.assertEqual(actual.format, format_)

  @parameterized.product(
      qtype=(jnp.float8_e4m3fn, jnp.int8, jnp.int4),
      shape=((256, 256), (1024, 1024)),
      scale=(
          jax.ShapeDtypeStruct((1, 128), jnp.bfloat16),
          jax.ShapeDtypeStruct((128, 1), jnp.bfloat16),
          jax.ShapeDtypeStruct((32, 32), jnp.float32),
      ),
      explicit_qtype=(True, False),
  )
  def test_random_initialize_qarray(self, qtype, shape, scale, explicit_qtype):
    qvalue = jax.ShapeDtypeStruct(shape, qtype)
    kwargs = dict(qtype=qtype) if explicit_qtype else {}
    q = qwix.QArray(qvalue, scale, **kwargs)  # pyrefly: ignore[bad-argument-type]
    q = numerics.random_initialize(q)
    self.assertEqual(q.qvalue.shape, qvalue.shape)
    self.assertEqual(q.scale.shape, scale.shape)
    self.assertEqual(q.qvalue.dtype, qtype)
    self.assertEqual(q.scale.dtype, scale.dtype)
    self.assertIs(q.qtype, qtype if explicit_qtype else jnp.dtype(qtype))
    q_rms = jnp.sqrt(jnp.mean(qwix.dequantize(q) ** 2))
    self.assertGreater(q_rms, 0.8)
    self.assertLess(q_rms, 1.2)

  @parameterized.parameters(((128, 128), 1), ((1024, 1024), 0))
  def test_ranged_array_initializer(self, shape, expected_device_puts):
    x = numerics.RangedArrayInitializer(shape, jnp.int32, 3, 7)
    with mock.patch.object(
        jax, 'device_put', wraps=jax.device_put
    ) as mock_device_put:
      x = numerics.random_initialize(x)
    self.assertEqual(mock_device_put.call_count, expected_device_puts)
    self.assertEqual(x.shape, shape)
    self.assertEqual(x.dtype, jnp.int32)
    self.assertGreaterEqual(int(jnp.min(x)), 3)
    self.assertLess(int(jnp.max(x)), 7)

  @parameterized.parameters(((128, 128), 1), ((1024, 1024), 0))
  def test_float_ranged_array_initializer(self, shape, expected_device_puts):
    x = numerics.FloatRangedArrayInitializer(shape, jnp.float32, 0.5, 2.0)
    with mock.patch.object(
        jax, 'device_put', wraps=jax.device_put
    ) as mock_device_put:
      x = numerics.random_initialize(x)
    self.assertEqual(mock_device_put.call_count, expected_device_puts)
    self.assertEqual(x.shape, shape)
    self.assertEqual(x.dtype, jnp.float32)
    self.assertGreaterEqual(float(jnp.min(x)), 0.5)
    self.assertLess(float(jnp.max(x)), 2.0)

  @parameterized.parameters(((16, 16), 2), ((1024, 1024), 0))
  def test_host_vs_device_initialization(self, shape, expected_device_puts):
    qvalue = jax.ShapeDtypeStruct(shape, jnp.int4)
    scale = jax.ShapeDtypeStruct((shape[0], 4), jnp.bfloat16)
    spec = {
        'a': qvalue,
        'q': qwix.QArray(qvalue, scale),  # pyrefly: ignore[bad-argument-type]
    }
    with mock.patch.object(
        jax, 'device_put', wraps=jax.device_put
    ) as mock_device_put:
      numerics.random_initialize(spec)
    self.assertEqual(mock_device_put.call_count, expected_device_puts)

  @parameterized.parameters(16, 1024)
  def test_seed(self, n):
    a = batching.BatchedShapeDtype((n,), jnp.int4, vmap_axes=((0, n),))
    b = jax.ShapeDtypeStruct((n, n), jnp.int4)

    a_random = numerics.random_initialize(a)
    b_random = numerics.random_initialize(b)
    chex.assert_trees_all_equal(a_random, b_random)

    a_random_2 = numerics.random_initialize(a, seed=8)
    b_random_2 = numerics.random_initialize(b, seed=8)
    chex.assert_trees_all_equal(a_random_2, b_random_2)

    self.assertFalse(jnp.array_equal(a_random, a_random_2))

  def test_random_initialize_multi_process(self):
    spec = {
        'a': jax.ShapeDtypeStruct((16,), jnp.float32),
        'b': jax.ShapeDtypeStruct((16,), jnp.int32),
    }
    expected = numerics.random_initialize(spec, seed=0)
    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(numerics.futures, 'ThreadPoolExecutor') as mock_pool,
    ):
      actual = numerics.random_initialize(spec, seed=0)
    mock_pool.assert_not_called()
    chex.assert_trees_all_equal(actual, expected)

  def test_random_initialize_sharded_custom_array_initializer(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    sharded_init = _ShardedCustomArrayInitializer(
        (8, 16), jnp.float32, sharding=sharding, custom_attr='custom_field'
    )
    resharded_init = sharded_init.with_sharding(sharding)
    self.assertEqual(resharded_init.custom_attr, 'custom_field')
    self.assertEqual(resharded_init.sharding, sharding)

    out_sharded = numerics.random_initialize(sharded_init)
    self.assertEqual(out_sharded.sharding, sharding)
    self.assertEqual(out_sharded.shape, (8, 16))
    self.assertTrue((np.array(out_sharded) == 1.0).all())

    unsharded_init = _ShardedCustomArrayInitializer(
        (8, 16), jnp.float32, custom_attr='custom_field'
    )
    out_unsharded = numerics.random_initialize(unsharded_init)
    self.assertIsNone(unsharded_init.sharding)
    self.assertEqual(out_unsharded.shape, (8, 16))
    self.assertTrue((np.array(out_unsharded) == 1.0).all())

  def test_random_initialize_sharded_shape_dtype_initializer(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    init = _ShardedShapeDtypeInitializer(
        (8, 16), jnp.float32, sharding=sharding
    )
    out = numerics.random_initialize(init)
    self.assertEqual(out.sharding, sharding)
    self.assertEqual(out.shape, (8, 16))
    self.assertTrue((np.array(out) == 1.0).all())

  def test_ranged_initializers_with_shape_and_sharding(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    int_init = numerics.RangedArrayInitializer((4,), jnp.int32, 0, 10)
    lifted_int = int_init.with_shape_and_sharding((8,), sharding)
    out_int = numerics.random_initialize(lifted_int)
    self.assertEqual(out_int.shape, (8,))
    self.assertEqual(out_int.sharding, sharding)
    arr_int = np.asarray(out_int)
    self.assertTrue(((arr_int >= 0) & (arr_int < 10)).all())

    flt_init = numerics.FloatRangedArrayInitializer((4,), jnp.float32, 1.0, 2.0)
    lifted_flt = flt_init.with_shape_and_sharding((8,), sharding)
    out_flt = numerics.random_initialize(lifted_flt)
    self.assertEqual(out_flt.shape, (8,))
    self.assertEqual(out_flt.sharding, sharding)
    arr_flt = np.asarray(out_flt)
    self.assertTrue(((arr_flt >= 1.0) & (arr_flt < 2.0)).all())

    with (
        mock.patch.object(numerics, '_DEVICE_INIT_THRESHOLD', 1),
        mock.patch.object(jax, 'device_put', wraps=jax.device_put) as mock_put,
    ):
      dev_int = numerics.random_initialize(lifted_int)
      dev_flt = numerics.random_initialize(lifted_flt)
      mock_put.assert_not_called()
    self.assertIsInstance(dev_int, jax.Array)
    self.assertIsInstance(dev_flt, jax.Array)
    self.assertEqual(dev_int.sharding, sharding)
    self.assertEqual(dev_flt.sharding, sharding)

  def test_array_initializer_with_shape_and_sharding_default(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    init = _ShardedCustomArrayInitializer((4, 8), jnp.float32)
    resharded = init.with_shape_and_sharding((4, 8), sharding)
    self.assertEqual(resharded.sharding, sharding)
    with self.assertRaisesRegex(NotImplementedError, 'with_shape_and_sharding'):
      init.with_shape_and_sharding((8, 8), sharding)


if __name__ == '__main__':
  absltest.main()
