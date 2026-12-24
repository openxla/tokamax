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
"""TPU unit tests for collective.collect_inputs."""

import dataclasses
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import kernel as collective_kernel
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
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
  """Generates a compact-layout activation via reference_input_pack."""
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
  """Generates a routing tensor with distinct entries per (row, k) slot."""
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


def _run_xla_all_gather(
    tensors: tuple[jax.Array, ...],
    *,
    mesh: sharding.Mesh,
    gather_axes: tuple[str, ...],
) -> tuple[jax.Array, ...]:
  """Runs jax.lax.all_gather over gather_axes as a reference."""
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


def _run_collect_inputs(
    x_data: jax.Array,
    topk_indices: jax.Array,
    topk_weights: jax.Array | None = None,
    *,
    local_spec: spec_lib.ActivationSpec,
    mesh: sharding.Mesh,
    gather_axes: tuple[str, ...],
    in_axis_spec: tuple[str, ...] | str | None = None,
    out_axis_spec: tuple[str, ...] | str | None = None,
) -> tuple[_GatheredActivation, jax.Array, jax.Array | None]:
  """Shards inputs on mesh, runs collect_inputs, and returns outputs."""
  if in_axis_spec is None:
    in_axis_spec = gather_axes
  in_pspec = sharding.PartitionSpec(in_axis_spec)
  out_pspec = sharding.PartitionSpec(out_axis_spec)
  in_sharding = sharding.NamedSharding(mesh, in_pspec)

  x_sharded = jax.device_put(x_data, in_sharding)
  indices_sharded = jax.device_put(topk_indices, in_sharding)
  weights_sharded = (
      None
      if topk_weights is None
      else jax.device_put(topk_weights, in_sharding)
  )

  def _body(
      x_local: jax.Array,
      indices_local: jax.Array,
      weights_local: jax.Array | None,
  ) -> tuple[_GatheredActivation, jax.Array, jax.Array | None]:
    x_compact = arg.ActivationWrapper(data=x_local, scale=None, spec=local_spec)
    out_act, out_indices, out_weights = collective_kernel.collect_inputs(
        x_compact, indices_local, weights_local, ep_axis=gather_axes
    )
    return (
        _GatheredActivation(
            data=out_act.data, scale=out_act.scale, spec=out_act.spec
        ),
        out_indices,
        out_weights,
    )

  weights_in_pspec = None if topk_weights is None else in_pspec
  weights_out_pspec = None if topk_weights is None else out_pspec
  fn = jax.jit(
      jax.shard_map(
          _body,
          mesh=mesh,
          in_specs=(in_pspec, in_pspec, weights_in_pspec),
          out_specs=(out_pspec, out_pspec, weights_out_pspec),
          check_vma=False,
      )
  )
  return jax.block_until_ready(fn(x_sharded, indices_sharded, weights_sharded))


class CollectiveUnitTest(parameterized.TestCase):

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
      weight_dtype=[None, jnp.float32.dtype, jnp.bfloat16.dtype],
  )
  def test_collect_inputs_meshes_and_optional_weights(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      weight_dtype: jnp.dtype | None,
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)

    local_rows, topk = 16, 8
    global_rows = local_rows * num_devices
    x_expected = _make_compact_activation(global_rows, 512, seed=0)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    indices_expected = _make_routing_tensor(
        (global_rows, topk), jnp.int32.dtype, seed=1
    )
    weights_expected = (
        None
        if weight_dtype is None
        else _make_routing_tensor((global_rows, topk), weight_dtype, seed=2)
    )

    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=axis_names,
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    self.assertIsNone(out_act.scale)
    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    if weights_expected is None:
      self.assertIsNone(out_weights)
    else:
      assert out_weights is not None
      helper_assert.assert_bit_exact(out_weights, weights_expected)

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
      weight_dtype=[jnp.float32.dtype, jnp.bfloat16.dtype],
  )
  def test_collect_inputs_edge_shapes(
      self,
      shape: tuple[int, int],
      weight_dtype: jnp.dtype,
  ):
    helper_util.skip_unless_supported(self, min_devices=8)
    mesh = _make_mesh((4, 2), ("ep", "tp"))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, 512, seed=3)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    indices_expected = _make_routing_tensor(
        (global_rows, topk), jnp.int32.dtype, seed=4
    )
    weights_expected = _make_routing_tensor(
        (global_rows, topk), weight_dtype, seed=5
    )

    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    assert out_weights is not None
    helper_assert.assert_bit_exact(out_weights, weights_expected)

  @parameterized.parameters(jnp.float32.dtype, jnp.bfloat16.dtype)
  def test_single_element_routing_shape(self, weight_dtype: jnp.dtype):
    """Verifies (1, 1) routing shards avoid effective-scalar HBM conflicts."""
    helper_util.skip_unless_supported(self, min_devices=8)
    mesh = _make_mesh((4, 2), ("ep", "tp"))
    local_rows, topk = 1, 1
    global_rows = local_rows * mesh.size
    x_expected = _make_compact_activation(global_rows, 512, seed=3)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    indices_expected = _make_routing_tensor(
        (global_rows, topk), jnp.int32.dtype, seed=4
    )
    weights_expected = _make_routing_tensor(
        (global_rows, topk), weight_dtype, seed=5
    )

    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )
    # XLA:TPU canonicalizes -0.0 to +0.0 on 1-element float shard inputs, so
    # verify exact numeric values against weights_expected and bit-exact
    # parity against jax.lax.all_gather.
    ref_indices, ref_weights = _run_xla_all_gather(
        (indices_expected, weights_expected),
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    helper_assert.assert_bit_exact(out_indices, ref_indices)
    assert out_weights is not None
    helper_assert.assert_close(
        out_weights, weights_expected, rtol=0.0, atol=0.0
    )
    helper_assert.assert_bit_exact(out_weights, ref_weights)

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
    indices_expected = _make_routing_tensor(
        (global_rows, 8), jnp.int32.dtype, seed=8
    )
    weights_expected = _make_routing_tensor(
        (global_rows, 8), jnp.float32.dtype, seed=9
    )

    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep", "tp"),
    )

    self.assertEqual(out_act.spec, x_expected.spec)
    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    assert out_weights is not None
    helper_assert.assert_bit_exact(out_weights, weights_expected)

  @parameterized.product(
      routing_dtypes=[
          (jnp.uint32.dtype, jnp.float32.dtype),
          (jnp.int16.dtype, jnp.bfloat16.dtype),
      ],
      shape=[(3, 5), (16, 10)],
  )
  def test_routing_dtypes_and_odd_flat_sizes(
      self,
      routing_dtypes: tuple[jnp.dtype, jnp.dtype],
      shape: tuple[int, int],
  ):
    helper_util.skip_unless_supported(self, min_devices=4)
    mesh = _make_mesh((4,), ("ep",))
    local_rows, topk = shape
    global_rows = local_rows * mesh.size
    indices_dtype, weights_dtype = routing_dtypes
    x_expected = _make_compact_activation(global_rows, 512, seed=11)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    indices_expected = _make_routing_tensor(
        (global_rows, topk), indices_dtype, seed=20
    )
    weights_expected = _make_routing_tensor(
        (global_rows, topk), weights_dtype, seed=21
    )

    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep",),
    )

    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    assert out_weights is not None
    helper_assert.assert_bit_exact(out_weights, weights_expected)

  def test_submesh_gather_preserves_other_mesh_axes(self):
    """Gathering over ep on a (dp, ep) mesh isolates each dp replica."""
    helper_util.skip_unless_supported(self, min_devices=4)
    dp_size, ep_size = 2, 2
    mesh = _make_mesh((dp_size, ep_size), ("dp", "ep"))
    local_rows, topk = 8, 6
    per_dp_rows = local_rows * ep_size
    total_rows = per_dp_rows * dp_size

    x_expected = _make_compact_activation(total_rows, 512, seed=31)
    local_spec = dataclasses.replace(x_expected.spec, row_size=local_rows)
    indices_expected = _make_routing_tensor(
        (total_rows, topk), jnp.int32.dtype, seed=32
    )
    weights_expected = _make_routing_tensor(
        (total_rows, topk), jnp.float32.dtype, seed=33
    )

    # Sharding axis 0 across (dp, ep) and gathering only over ep leaves
    # axis 0 sharded across dp, reconstructing the exact global array.
    out_act, out_indices, out_weights = _run_collect_inputs(
        x_expected.data,
        indices_expected,
        weights_expected,
        local_spec=local_spec,
        mesh=mesh,
        gather_axes=("ep",),
        in_axis_spec=("dp", "ep"),
        out_axis_spec="dp",
    )

    self.assertEqual(
        out_act.spec, dataclasses.replace(local_spec, row_size=per_dp_rows)
    )
    helper_assert.assert_bit_exact(out_act.data, x_expected.data)
    helper_assert.assert_bit_exact(out_indices, indices_expected)
    assert out_weights is not None
    helper_assert.assert_bit_exact(out_weights, weights_expected)

  def test_back_to_back_calls_leave_semaphores_clean(self):
    """Consecutive calls inside and across JITs reuse semaphores cleanly."""
    helper_util.skip_unless_supported(self, min_devices=4)
    mesh = _make_mesh((4,), ("ep",))
    local_rows, topk = 16, 8
    global_rows = local_rows * mesh.size
    x_a = _make_compact_activation(global_rows, 512, seed=41)
    x_b = _make_compact_activation(global_rows, 512, seed=42)
    local_spec = dataclasses.replace(x_a.spec, row_size=local_rows)
    idx_a = _make_routing_tensor((global_rows, topk), jnp.int32.dtype, seed=43)
    wt_a = _make_routing_tensor((global_rows, topk), jnp.float32.dtype, seed=44)
    idx_b = _make_routing_tensor((global_rows, topk), jnp.int32.dtype, seed=45)
    wt_b = _make_routing_tensor(
        (global_rows, topk), jnp.bfloat16.dtype, seed=46
    )

    in_pspec = sharding.PartitionSpec("ep")
    out_pspec = sharding.PartitionSpec()
    in_sharding = sharding.NamedSharding(mesh, in_pspec)

    def _two_layer_body(x1, i1, w1, x2, i2, w2):
      act1, out_i1, out_w1 = collective_kernel.collect_inputs(
          arg.ActivationWrapper(data=x1, scale=None, spec=local_spec),
          i1,
          w1,
          ep_axis=("ep",),
      )
      act2, out_i2, out_w2 = collective_kernel.collect_inputs(
          arg.ActivationWrapper(data=x2, scale=None, spec=local_spec),
          i2,
          w2,
          ep_axis=("ep",),
      )
      return act1.data, out_i1, out_w1, act2.data, out_i2, out_w2

    fn = jax.jit(
        jax.shard_map(
            _two_layer_body,
            mesh=mesh,
            in_specs=(in_pspec,) * 6,
            out_specs=(out_pspec,) * 6,
            check_vma=False,
        )
    )

    x_a_s = jax.device_put(x_a.data, in_sharding)
    x_b_s = jax.device_put(x_b.data, in_sharding)
    i_a_s = jax.device_put(idx_a, in_sharding)
    w_a_s = jax.device_put(wt_a, in_sharding)
    i_b_s = jax.device_put(idx_b, in_sharding)
    w_b_s = jax.device_put(wt_b, in_sharding)

    for _ in range(3):
      out_x1, out_i1, out_w1, out_x2, out_i2, out_w2 = jax.block_until_ready(
          fn(x_a_s, i_a_s, w_a_s, x_b_s, i_b_s, w_b_s)
      )
      helper_assert.assert_bit_exact(out_x1, x_a.data)
      helper_assert.assert_bit_exact(out_x2, x_b.data)
      helper_assert.assert_bit_exact(out_i1, idx_a)
      helper_assert.assert_bit_exact(out_w1, wt_a)
      helper_assert.assert_bit_exact(out_i2, idx_b)
      helper_assert.assert_bit_exact(out_w2, wt_b)


if __name__ == "__main__":
  absltest.main()
