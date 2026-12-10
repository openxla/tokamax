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
"""TPU unit tests for `packed_gather.all_gather_data`."""

import dataclasses
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


def _make_mesh(
    mesh_shape: tuple[int, ...], axis_names: tuple[str, ...]
) -> sharding.Mesh:
  num_devices = math.prod(mesh_shape)
  devices = helper_inputs.mesh_devices(jax.devices()[:num_devices])
  return sharding.Mesh(np.array(devices).reshape(mesh_shape), axis_names)


def _make_compact_activation(
    global_rows: int,
    cols: int,
    act_format: out_format.ActivationFormatLike | None = None,
    *,
    seed: int,
) -> arg.ActivationWrapper[jax.Array]:
  """Generates a compact-layout activation via `reference_input_pack`."""
  in_dtype = (
      jnp.float32
      if act_format is not None and act_format.dtype == jnp.float32
      else jnp.bfloat16
  )
  x = jax.random.normal(
      jax.random.key(seed), (global_rows, cols), dtype=in_dtype
  )
  return helper_reference.reference_input_pack(x, act_format)


def _make_routing_tensor(
    shape: tuple[int, int],
    dtype: jnp.dtype,
    *,
    seed: int,
) -> jax.Array:
  """Generates a routing tensor with distinct entries per `(row, k)` slot."""
  size = math.prod(shape)
  if jnp.issubdtype(dtype, jnp.integer):
    info = jnp.iinfo(dtype)
    key = jax.random.key(seed)
    return jax.random.randint(
        key,
        shape,
        minval=max(info.min, -10000),
        maxval=min(info.max, 10000),
        dtype=dtype,
    )
  key = jax.random.key(seed)
  values = jax.random.normal(key, shape, dtype=jnp.float32).astype(dtype)
  # Embed special float values (signed zeros, infinities) in the first row.
  special = jnp.array([0.0, -0.0, 1.0, -3.5, jnp.inf, -jnp.inf], dtype=dtype)
  n_special = min(size, special.size)
  return (
      values.reshape(-1).at[:n_special].set(special[:n_special]).reshape(shape)
  )


def _assert_bit_exact(actual: jax.Array, expected: jax.Array) -> None:
  """Asserts exact dtype, shape, and bit-pattern equality."""
  assert actual.shape == expected.shape, f"{actual.shape} != {expected.shape}"
  assert actual.dtype == expected.dtype, f"{actual.dtype} != {expected.dtype}"
  bits_dtypes = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}
  if actual.dtype.itemsize in bits_dtypes:
    bits_dtype = bits_dtypes[actual.dtype.itemsize]
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(actual, bits_dtype)),
        np.asarray(jax.lax.bitcast_convert_type(expected, bits_dtype)),
    )
  else:
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _run_xla_all_gather(
    tensors: tuple[jax.Array, ...],
    *,
    mesh: sharding.Mesh,
    gather_axes: tuple[str, ...],
) -> tuple[jax.Array, ...]:
  """Runs `jax.lax.all_gather` over `gather_axes` as a reference."""
  in_pspec = sharding.PartitionSpec(gather_axes)
  out_pspec = sharding.PartitionSpec()
  in_sharding = sharding.NamedSharding(mesh, in_pspec)
  sharded = tuple(jax.device_put(t, in_sharding) for t in tensors)
  fn = jax.jit(
      jax.shard_map(
          lambda ts: tuple(
              jax.lax.all_gather(t, axis_name=gather_axes, axis=0, tiled=True)
              for t in ts
          ),
          mesh=mesh,
          in_specs=((in_pspec,) * len(tensors),),
          out_specs=(out_pspec,) * len(tensors),
          check_vma=False,
      )
  )
  return jax.block_until_ready(fn(sharded))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _GatheredActivation:
  """Shard-map return wrapper without global-vs-local shape validation."""

  data: jax.Array
  scale: jax.Array | None
  spec: spec_lib.ActivationSpec = dataclasses.field(metadata=dict(static=True))


def _run_all_gather(
    x_data: jax.Array,
    topk_tensors: tuple[jax.Array, ...],
    *,
    local_spec: spec_lib.ActivationSpec,
    mesh: sharding.Mesh,
    gather_axes: tuple[str, ...],
    in_axis_spec: tuple[str, ...] | str | None = None,
    out_axis_spec: tuple[str, ...] | str | None = None,
    topk_memory_spaces: tuple[pltpu.MemorySpace, ...] | None = None,
) -> tuple[_GatheredActivation, tuple[jax.Array, ...]]:
  """Shards inputs on `mesh`, runs `all_gather_data`, and returns outputs."""
  if in_axis_spec is None:
    in_axis_spec = gather_axes
  in_pspec = sharding.PartitionSpec(in_axis_spec)
  out_pspec = sharding.PartitionSpec(out_axis_spec)
  in_sharding = sharding.NamedSharding(mesh, in_pspec)

  x_sharded = jax.device_put(x_data, in_sharding)
  topk_sharded = tuple(jax.device_put(t, in_sharding) for t in topk_tensors)

  def _body(
      x_local: jax.Array, topk_local: tuple[jax.Array, ...]
  ) -> tuple[_GatheredActivation, tuple[jax.Array, ...]]:
    x_compact = arg.ActivationWrapper(data=x_local, scale=None, spec=local_spec)
    out_act, out_topk = packed_gather.all_gather_data(
        x_compact,
        topk_local,
        axis_name=gather_axes,
        topk_memory_spaces=topk_memory_spaces,
    )
    return (
        _GatheredActivation(
            data=out_act.data, scale=out_act.scale, spec=out_act.spec
        ),
        out_topk,
    )

  fn = jax.jit(
      jax.shard_map(
          _body,
          mesh=mesh,
          in_specs=(in_pspec, (in_pspec,) * len(topk_tensors)),
          out_specs=(out_pspec, (out_pspec,) * len(topk_tensors)),
          check_vma=False,
      )
  )
  return jax.block_until_ready(fn(x_sharded, topk_sharded))


class PackedGatherUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((4,), ("ep",)),
          ((8,), ("ep",)),
          ((2, 2), ("ep", "tp")),
          ((4, 2), ("ep", "tp")),
      ],
      topk_dtypes=[
          (),
          (jnp.int32.dtype,),
          (jnp.int32.dtype, jnp.float32.dtype),
          (jnp.int32.dtype, jnp.bfloat16.dtype),
      ],
  )
  def test_all_gather_data_meshes_and_topk_counts(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      topk_dtypes: tuple[jnp.dtype, ...],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)

    local_rows, topk = 16, 8
    global_rows = local_rows * num_devices
    x_expected = _make_compact_activation(global_rows, 512, seed=0)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=i + 1)
        for i, dtype in enumerate(topk_dtypes)
    )

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=axis_names,
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    self.assertIsNone(out_act.scale)
    _assert_bit_exact(out_act.data, x_expected.data)
    self.assertLen(out_topk, len(topk_expected))
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  @parameterized.product(
      shape=[
          (1, 2),
          (2, 8),
          (3, 5),
          (7, 10),
          (16, 8),
          (16, 10),
          (32, 8),
          (128, 64),
      ],
      topk_dtypes=[
          (jnp.int32.dtype, jnp.float32.dtype),
          (jnp.int32.dtype, jnp.bfloat16.dtype),
      ],
  )
  def test_all_gather_data_edge_shapes(
      self,
      shape: tuple[int, int],
      topk_dtypes: tuple[jnp.dtype, ...],
  ):
    helper_util.skip_unless_supported(self, min_devices=8)
    mesh = _make_mesh((4, 2), ("ep", "tp"))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, 512, seed=3)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=i + 4)
        for i, dtype in enumerate(topk_dtypes)
    )

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  @parameterized.parameters(
      ((jnp.int32.dtype, jnp.float32.dtype),),
      ((jnp.int32.dtype, jnp.bfloat16.dtype),),
  )
  def test_single_element_routing_shape(
      self, topk_dtypes: tuple[jnp.dtype, ...]
  ):
    """Verifies `(1, 1)` routing shards avoid effective-scalar HBM conflicts."""
    helper_util.skip_unless_supported(self, min_devices=8)
    mesh = _make_mesh((4, 2), ("ep", "tp"))
    local_rows, topk = 1, 1
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, 512, seed=3)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=i + 4)
        for i, dtype in enumerate(topk_dtypes)
    )

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )
    # XLA:TPU canonicalizes -0.0 to +0.0 on 1-element float shard inputs, so
    # verify exact numeric values against `topk_expected` and bit-exact parity
    # against `jax.lax.all_gather`.
    ref_topk = _run_xla_all_gather(
        topk_expected, mesh=mesh, gather_axes=("ep", "tp")
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected, ref in zip(
        out_topk, topk_expected, ref_topk, strict=True
    ):
      self.assertEqual(actual.dtype, expected.dtype)
      np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
      _assert_bit_exact(actual, ref)

  @parameterized.product(
      act_format=[
          out_format.ActivationFormat(dtype=jnp.bfloat16),
          out_format.ActivationFormat(dtype=jnp.float32),
          out_format.ActivationFormat(dtype=jnp.float8_e4m3fn),
          out_format.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format.LaneStrided(block_col_size=out_format.tile_size),
          ),
          out_format.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format.Subchannel(block_size=out_format.tile_size),
          ),
      ],
      cols=[512, 2048],
  )
  def test_activation_formats_and_embedded_scales(
      self,
      act_format: out_format.ActivationFormat,
      cols: int,
  ):
    helper_util.skip_unless_supported(self, min_devices=4)
    mesh = _make_mesh((2, 2), ("ep", "tp"))
    local_rows = 16
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, cols, act_format, seed=7)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = (
        _make_routing_tensor((global_rows, 8), jnp.int32.dtype, seed=8),
        _make_routing_tensor((global_rows, 8), jnp.float32.dtype, seed=9),
    )

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  @parameterized.product(
      topk_dtypes=[
          (jnp.uint32.dtype, jnp.float32.dtype),
          (jnp.int16.dtype, jnp.bfloat16.dtype),
          (jnp.int32.dtype, jnp.float32.dtype, jnp.bfloat16.dtype),
      ],
      shape=[(3, 5), (16, 10)],
  )
  def test_routing_dtypes_and_odd_flat_sizes(
      self,
      topk_dtypes: tuple[jnp.dtype, ...],
      shape: tuple[int, int],
  ):
    helper_util.skip_unless_supported(self, min_devices=4)
    mesh = _make_mesh((4,), ("ep",))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, 512, seed=11)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=20 + i)
        for i, dtype in enumerate(topk_dtypes)
    )

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep",),
    )

    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  def test_submesh_gather_preserves_other_mesh_axes(self):
    """Gathering over `ep` on a `(dp, ep)` mesh isolates each `dp` replica."""
    helper_util.skip_unless_supported(self, min_devices=4)
    dp_size, ep_size = 2, 2
    mesh = _make_mesh((dp_size, ep_size), ("dp", "ep"))
    local_rows, topk = 8, 6
    per_dp_rows = local_rows * ep_size
    total_rows = per_dp_rows * dp_size

    x_expected = _make_compact_activation(total_rows, 512, seed=31)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = (
        _make_routing_tensor((total_rows, topk), jnp.int32.dtype, seed=32),
        _make_routing_tensor((total_rows, topk), jnp.float32.dtype, seed=33),
    )

    # Sharding axis 0 across `(dp, ep)` and gathering only over `ep` leaves
    # axis 0 sharded across `dp`, reconstructing the exact global array.
    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep",),
        in_axis_spec=("dp", "ep"),
        out_axis_spec="dp",
    )

    self.assertEqual(
        out_act.spec, dataclasses.replace(local_spec, row_size=per_dp_rows)
    )
    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="hbm",
          shape=(16, 8),
          specs_a=(
              (jnp.int32.dtype, pltpu.HBM),
              (jnp.float32.dtype, pltpu.HBM),
          ),
          specs_b=(
              (jnp.int32.dtype, pltpu.HBM),
              (jnp.bfloat16.dtype, pltpu.HBM),
          ),
      ),
      dict(
          testcase_name="smem",
          shape=(1, 10),
          specs_a=(
              (jnp.int32.dtype, pltpu.SMEM),
              (jnp.bfloat16.dtype, pltpu.HBM),
          ),
          specs_b=((jnp.int32.dtype, pltpu.SMEM),),
      ),
  )
  def test_back_to_back_calls_leave_semaphores_clean(
      self,
      shape: tuple[int, int],
      specs_a: tuple[tuple[jnp.dtype, pltpu.MemorySpace], ...],
      specs_b: tuple[tuple[jnp.dtype, pltpu.MemorySpace], ...],
  ):
    """Consecutive calls inside and across JITs reuse semaphores cleanly."""
    helper_util.skip_unless_supported(self, min_devices=4)
    spaces = tuple(space for _, space in specs_a + specs_b)
    if pltpu.SMEM in spaces and not packed_gather.supports_smem_topk():
      self.skipTest("SMEM topk all-gather is not supported.")
    mesh = _make_mesh((4,), ("ep",))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    x_a = _make_compact_activation(global_rows, 512, seed=41)
    x_b = _make_compact_activation(global_rows, 512, seed=42)
    local_spec = dataclasses.replace(x_a.spec, row_size=local_rows)
    topk_a = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=43 + i)
        for i, (dtype, _) in enumerate(specs_a)
    )
    topk_b = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=45 + i)
        for i, (dtype, _) in enumerate(specs_b)
    )

    in_pspec = sharding.PartitionSpec("ep")
    out_pspec = sharding.PartitionSpec()
    in_sharding = sharding.NamedSharding(mesh, in_pspec)

    def _two_layer_body(x1, t1, x2, t2):
      act1, out_t1 = packed_gather.all_gather_data(
          arg.ActivationWrapper(data=x1, scale=None, spec=local_spec),
          t1,
          axis_name=("ep",),
          topk_memory_spaces=tuple(space for _, space in specs_a),
      )
      act2, out_t2 = packed_gather.all_gather_data(
          arg.ActivationWrapper(data=x2, scale=None, spec=local_spec),
          t2,
          axis_name=("ep",),
          topk_memory_spaces=tuple(space for _, space in specs_b),
      )
      return act1.data, out_t1, act2.data, out_t2

    fn = jax.jit(
        jax.shard_map(
            _two_layer_body,
            mesh=mesh,
            in_specs=(
                in_pspec,
                (in_pspec,) * len(specs_a),
                in_pspec,
                (in_pspec,) * len(specs_b),
            ),
            out_specs=(
                out_pspec,
                (out_pspec,) * len(specs_a),
                out_pspec,
                (out_pspec,) * len(specs_b),
            ),
            check_vma=False,
        )
    )

    x_a_s = jax.device_put(x_a.data, in_sharding)
    x_b_s = jax.device_put(x_b.data, in_sharding)
    t_a_s = tuple(jax.device_put(t, in_sharding) for t in topk_a)
    t_b_s = tuple(jax.device_put(t, in_sharding) for t in topk_b)

    for _ in range(3):
      out_x1, out_t1, out_x2, out_t2 = jax.block_until_ready(
          fn(x_a_s, t_a_s, x_b_s, t_b_s)
      )
      _assert_bit_exact(out_x1, x_a.data)
      _assert_bit_exact(out_x2, x_b.data)
      for actual, expected in zip(out_t1, topk_a, strict=True):
        _assert_bit_exact(actual, expected)
      for actual, expected in zip(out_t2, topk_b, strict=True):
        _assert_bit_exact(actual, expected)

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((4,), ("ep",)),
          ((2, 2), ("ep", "tp")),
          ((4, 2), ("ep", "tp")),
      ],
      shape=[(1, 10), (2, 8), (3, 5), (16, 8), (16, 10), (17, 5)],
      topk_specs=[
          ((jnp.int32.dtype, pltpu.SMEM),),
          ((jnp.int32.dtype, pltpu.SMEM), (jnp.bfloat16.dtype, pltpu.HBM)),
          ((jnp.bfloat16.dtype, pltpu.HBM), (jnp.int32.dtype, pltpu.SMEM)),
          ((jnp.int32.dtype, pltpu.SMEM), (jnp.float32.dtype, pltpu.SMEM)),
      ],
  )
  def test_all_gather_data_smem_output(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      shape: tuple[int, int],
      topk_specs: tuple[tuple[jnp.dtype, pltpu.MemorySpace], ...],
  ):
    if not packed_gather.supports_smem_topk():
      self.skipTest("SMEM topk all-gather is not supported.")
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    local_rows, topk = shape
    global_rows = local_rows * num_devices
    x_expected = _make_compact_activation(global_rows, 512, seed=51)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_expected = tuple(
        _make_routing_tensor((global_rows, topk), dtype, seed=60 + i)
        for i, (dtype, _) in enumerate(topk_specs)
    )
    topk_memory_spaces = tuple(space for _, space in topk_specs)

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=axis_names,
        topk_memory_spaces=topk_memory_spaces,
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    _assert_bit_exact(out_act.data, x_expected.data)
    self.assertLen(out_topk, len(topk_expected))
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      _assert_bit_exact(actual, expected)

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((2, 2), ("ep", "tp")),
      ],
      topk_specs=[
          ((jnp.int32.dtype, pltpu.SMEM),),
          ((jnp.int32.dtype, pltpu.SMEM), (jnp.float32.dtype, pltpu.SMEM)),
          ((jnp.bfloat16.dtype, pltpu.HBM), (jnp.int32.dtype, pltpu.SMEM)),
      ],
  )
  def test_single_element_smem_output(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      topk_specs: tuple[tuple[jnp.dtype, pltpu.MemorySpace], ...],
  ):
    if not packed_gather.supports_smem_topk():
      self.skipTest("SMEM topk all-gather is not supported.")
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    x_expected = _make_compact_activation(num_devices, 512, seed=55)
    local_spec = dataclasses.replace(x_expected.spec, row_size=1)
    topk_expected = tuple(
        _make_routing_tensor((num_devices, 1), dtype, seed=65 + i)
        for i, (dtype, _) in enumerate(topk_specs)
    )
    topk_memory_spaces = tuple(space for _, space in topk_specs)

    out_act, out_topk = _run_all_gather(
        x_expected.data,
        topk_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=axis_names,
        topk_memory_spaces=topk_memory_spaces,
    )
    self.assertEqual(out_act.spec, x_expected.spec)
    _assert_bit_exact(out_act.data, x_expected.data)
    for actual, expected in zip(out_topk, topk_expected, strict=True):
      if jnp.issubdtype(expected.dtype, jnp.floating):
        # XLA:TPU may canonicalize -0.0 to +0.0 on 1-element float shards.
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
      else:
        _assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="aligned_2x8", shape=(2, 8)),
      dict(testcase_name="compacted_1x10", shape=(1, 10)),
  )
  def test_smem_all_gather_hands_off_to_routing_sort(
      self, shape: tuple[int, int]
  ):
    if not packed_gather.supports_smem_topk():
      self.skipTest("SMEM topk all-gather is not supported.")
    helper_util.skip_unless_supported(self, min_devices=4)
    mesh = _make_mesh((4,), ("ep",))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    num_experts = 64
    size_local_groups = num_experts // mesh.size
    tile_m = 8

    x_expected = _make_compact_activation(global_rows, 512, seed=70)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    topk_indices = jax.random.randint(
        jax.random.key(71),
        (global_rows, topk),
        0,
        num_experts,
        dtype=jnp.int32,
    )
    ep_pspec = sharding.PartitionSpec("ep")
    in_sharding = sharding.NamedSharding(mesh, ep_pspec)
    x_sharded = jax.device_put(x_expected.data, in_sharding)
    idx_sharded = jax.device_put(topk_indices, in_sharding)

    def _run(space: pltpu.MemorySpace):
      def _body(x_local, idx_local):
        x_compact = arg.ActivationWrapper(
            data=x_local, scale=None, spec=local_spec
        )
        _, (gathered_idx,) = packed_gather.all_gather_data(
            x_compact,
            (idx_local,),
            axis_name=("ep",),
            topk_memory_spaces=(space,),
        )
        group_offset = jnp.array(
            [jax.lax.axis_index("ep") * size_local_groups], dtype=jnp.int32
        )
        res = route_kernel.routing_sort(
            gathered_idx,
            num_global_groups=num_experts,
            size_local_groups=size_local_groups,
            tile_m=tile_m,
            group_offset=group_offset,
            plan=route_plan_lib.RoutePlan(
                method=route_plan_lib.RouteMethod.TC_SMEM
            ),
        )
        if res.tile_metadata is None:
          self.fail("Expected tile_metadata from TC_SMEM routing_sort.")
        return (
            res.gather.indices[None],
            res.scatter.indices[None],
            res.tile_metadata.gm_id_to_group_id[None],
            res.tile_metadata.gm_id_to_m_offset[None],
            res.tile_metadata.gm_id_to_num_rows[None],
            res.tile_metadata.num_gm,
        )

      fn = jax.jit(
          jax.shard_map(
              _body,
              mesh=mesh,
              in_specs=(ep_pspec, ep_pspec),
              out_specs=(ep_pspec,) * 6,
              check_vma=False,
          )
      )
      return jax.block_until_ready(fn(x_sharded, idx_sharded))

    (
        smem_gather,
        smem_scatter,
        smem_group_ids,
        smem_m_offsets,
        smem_rows,
        smem_num_gm,
    ) = _run(pltpu.SMEM)
    (
        hbm_gather,
        hbm_scatter,
        hbm_group_ids,
        hbm_m_offsets,
        hbm_rows,
        hbm_num_gm,
    ) = _run(pltpu.HBM)
    _assert_bit_exact(smem_num_gm, hbm_num_gm)
    num_rows = global_rows * topk
    for shard in range(mesh.size):
      num_gm = int(smem_num_gm[shard])
      _assert_bit_exact(
          smem_group_ids[shard, :num_gm], hbm_group_ids[shard, :num_gm]
      )
      _assert_bit_exact(
          smem_m_offsets[shard, :num_gm], hbm_m_offsets[shard, :num_gm]
      )
      _assert_bit_exact(smem_rows[shard, :num_gm], hbm_rows[shard, :num_gm])
      num_local_rows = int(jnp.sum(smem_rows[shard, :num_gm]))
      tail_end = min(num_local_rows + tile_m, num_rows)
      _assert_bit_exact(
          smem_gather[shard, :tail_end], hbm_gather[shard, :tail_end]
      )
      _assert_bit_exact(
          smem_scatter[shard, :tail_end], hbm_scatter[shard, :tail_end]
      )


if __name__ == "__main__":
  absltest.main()
