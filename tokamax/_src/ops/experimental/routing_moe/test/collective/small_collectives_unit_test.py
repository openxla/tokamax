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
"""TPU correctness unit tests for `small_collectives`."""

import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import small_collectives
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


def _make_mesh(
    mesh_shape: tuple[int, ...], axis_names: tuple[str, ...]
) -> sharding.Mesh:
  num_devices = math.prod(mesh_shape)
  devices = helper_inputs.mesh_devices(jax.devices()[:num_devices])
  return sharding.Mesh(np.array(devices).reshape(mesh_shape), axis_names)


def _make_sharded_blocks(
    shape: tuple[int, ...],
    *,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    seed: int = 0,
) -> jax.Array:
  """Generates per-core inputs with distinct scale/sign structure per core."""
  return jax.random.normal(
      jax.random.key(seed), shape, dtype=jnp.float32
  ).astype(dtype)


class SmallCollectivesUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      form=["oneshot_xor", "hier_halves", "twoshot", "hier_2stage"],
      shape=[
          (1, 2048),
          (4, 2048),
          (8, 4096),
          (12, 2048),
          (24, 4096),
          (64, 6144),
      ],
      mesh_case=[
          ((8,), ("ep",)),
          ((4, 2), ("ep", "tp")),
      ],
  )
  def test_small_all_reduce_8core_forms(
      self,
      form: str,
      shape: tuple[int, int],
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    rows, hidden = shape

    blocks = _make_sharded_blocks((num_devices, rows, hidden), seed=1)
    expected = (
        jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    )
    in_pspec = sharding.PartitionSpec(axis_names)
    out_pspec = sharding.PartitionSpec(axis_names)
    sharded = jax.device_put(
        blocks.reshape(num_devices, rows, hidden),
        sharding.NamedSharding(mesh, in_pspec),
    )

    def _body(x_block: jax.Array) -> jax.Array:
      return small_collectives.small_all_reduce(
          x_block[0], axis_name=axis_names, form=form
      )[None]

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=out_pspec,
                check_vma=False,
            )
        )(sharded)
    )
    for c in range(num_devices):
      helper_assert.assert_close(actual[c], expected, atol=4e-2, rtol=2e-2)

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((4,), ("ep",)),
          ((2, 2), ("ep", "tp")),
      ],
      shape=[(1, 2560), (4, 2560), (8, 3072), (64, 3072)],
  )
  def test_small_all_reduce_auto_2_and_4_cores(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      shape: tuple[int, int],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    rows, hidden = shape

    blocks = _make_sharded_blocks((num_devices, rows, hidden), seed=2)
    expected = jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    in_pspec = sharding.PartitionSpec(axis_names)
    sharded = jax.device_put(blocks, sharding.NamedSharding(mesh, in_pspec))

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lambda x: small_collectives.small_all_reduce(
                    x[0], axis_name=axis_names
                )[None],
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=in_pspec,
                check_vma=False,
            )
        )(sharded)
    )
    for c in range(num_devices):
      helper_assert.assert_close(actual[c], expected, atol=3e-2, rtol=2e-2)

  @parameterized.product(
      form=["flat", "hier"],
      local_rows=[1, 3, 4, 8, 12, 32, 64],
      hidden=[2048, 4096, 6144],
      mesh_case=[
          ((8,), ("ep",)),
          ((4, 2), ("ep", "tp")),
      ],
  )
  def test_small_reduce_scatter_8core(
      self,
      form: str,
      local_rows: int,
      hidden: int,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    total_rows = num_devices * local_rows

    blocks = _make_sharded_blocks((num_devices, total_rows, hidden), seed=3)
    expected = jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    in_pspec = sharding.PartitionSpec(axis_names)
    out_pspec = sharding.PartitionSpec(axis_names)
    sharded = jax.device_put(blocks, sharding.NamedSharding(mesh, in_pspec))

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lambda x: small_collectives.small_reduce_scatter(
                    x[0], axis_name=axis_names, form=form
                ),
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=out_pspec,
                check_vma=False,
            )
        )(sharded)
    )
    helper_assert.assert_close(actual, expected, atol=4e-2, rtol=2e-2)

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((4,), ("ep",)),
          ((2, 2), ("ep", "tp")),
      ],
      shape=[(1, 2560), (3, 2560), (8, 3072), (32, 3072)],
  )
  def test_small_reduce_scatter_2_and_4_cores(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      shape: tuple[int, int],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    local_rows, hidden = shape

    blocks = _make_sharded_blocks(
        (num_devices, num_devices * local_rows, hidden), seed=4
    )
    expected = jnp.sum(blocks.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    in_pspec = sharding.PartitionSpec(axis_names)
    sharded = jax.device_put(blocks, sharding.NamedSharding(mesh, in_pspec))

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lambda x: small_collectives.small_reduce_scatter(
                    x[0], axis_name=axis_names
                ),
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=in_pspec,
                check_vma=False,
            )
        )(sharded)
    )
    helper_assert.assert_close(actual, expected, atol=3e-2, rtol=2e-2)

  @parameterized.product(
      form=["flat", "hier"],
      local_rows=[1, 3, 4, 8, 12, 32],
      hidden=[2048, 4096, 6144],
      mesh_case=[
          ((8,), ("ep",)),
          ((4, 2), ("ep", "tp")),
      ],
  )
  def test_small_all_gather_8core_bit_exact(
      self,
      form: str,
      local_rows: int,
      hidden: int,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)

    expected = _make_sharded_blocks((num_devices * local_rows, hidden), seed=5)
    # Include special bit patterns (signed zeros, infinities) to confirm exact
    # data movement with zero arithmetic.
    special = jnp.array(
        [0.0, -0.0, 1.0, -3.5, jnp.inf, -jnp.inf], dtype=jnp.bfloat16
    )
    expected = expected.at[0, : special.size].set(special)

    in_pspec = sharding.PartitionSpec(axis_names)
    out_pspec = sharding.PartitionSpec()
    sharded = jax.device_put(expected, sharding.NamedSharding(mesh, in_pspec))

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                functools.partial(
                    small_collectives.small_all_gather,
                    axis_name=axis_names,
                    form=form,
                ),
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=out_pspec,
                check_vma=False,
            )
        )(sharded)
    )
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.product(
      mesh_case=[
          ((2,), ("ep",)),
          ((4,), ("ep",)),
          ((2, 2), ("ep", "tp")),
      ],
      shape=[(1, 2560), (2, 2560), (3, 2560), (8, 2560), (32, 2560)],
  )
  def test_small_all_gather_2_and_4_cores_bit_exact(
      self,
      mesh_case: tuple[tuple[int, ...], tuple[str, ...]],
      shape: tuple[int, int],
  ):
    mesh_shape, axis_names = mesh_case
    num_devices = math.prod(mesh_shape)
    helper_util.skip_unless_supported(self, min_devices=num_devices)
    mesh = _make_mesh(mesh_shape, axis_names)
    local_rows, hidden = shape

    expected = _make_sharded_blocks((num_devices * local_rows, hidden), seed=6)
    in_pspec = sharding.PartitionSpec(axis_names)
    sharded = jax.device_put(expected, sharding.NamedSharding(mesh, in_pspec))

    actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                functools.partial(
                    small_collectives.small_all_gather, axis_name=axis_names
                ),
                mesh=mesh,
                in_specs=in_pspec,
                out_specs=sharding.PartitionSpec(),
                check_vma=False,
            )
        )(sharded)
    )
    helper_assert.assert_bit_exact(actual, expected)

  def test_submesh_isolation_preserves_other_mesh_axes(self):
    """Collectives over `ep` on `(dp, ep)` isolate each `dp` replica."""
    helper_util.skip_unless_supported(self, min_devices=8)
    dp_size, ep_size = 2, 4
    mesh = _make_mesh((dp_size, ep_size), ("dp", "ep"))
    local_rows, hidden = 4, 2048
    total_ep_rows = ep_size * local_rows

    # 1) All-gather over `ep`, isolated across `dp`.
    ag_expected = _make_sharded_blocks(
        (dp_size * total_ep_rows, hidden), seed=11
    )
    ag_sharded = jax.device_put(
        ag_expected,
        sharding.NamedSharding(mesh, sharding.PartitionSpec(("dp", "ep"))),
    )
    ag_actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                functools.partial(
                    small_collectives.small_all_gather, axis_name=("ep",)
                ),
                mesh=mesh,
                in_specs=sharding.PartitionSpec(("dp", "ep")),
                out_specs=sharding.PartitionSpec("dp"),
                check_vma=False,
            )
        )(ag_sharded)
    )
    helper_assert.assert_bit_exact(ag_actual, ag_expected)

    # 2) Reduce-scatter over `ep`, isolated across `dp`.
    rs_blocks = _make_sharded_blocks(
        (dp_size, ep_size, total_ep_rows, hidden), seed=12
    )
    rs_expected = (
        jnp.sum(rs_blocks.astype(jnp.float32), axis=1)
        .astype(jnp.bfloat16)
        .reshape(dp_size * total_ep_rows, hidden)
    )
    rs_sharded = jax.device_put(
        rs_blocks,
        sharding.NamedSharding(mesh, sharding.PartitionSpec("dp", "ep")),
    )
    rs_actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lambda x: small_collectives.small_reduce_scatter(
                    x[0, 0], axis_name=("ep",)
                ),
                mesh=mesh,
                in_specs=sharding.PartitionSpec("dp", "ep"),
                out_specs=sharding.PartitionSpec(("dp", "ep")),
                check_vma=False,
            )
        )(rs_sharded)
    )
    helper_assert.assert_close(rs_actual, rs_expected, atol=3e-2, rtol=2e-2)

    # 3) All-reduce over `ep`, isolated across `dp`.
    ar_blocks = _make_sharded_blocks((dp_size, ep_size, 16, hidden), seed=13)
    ar_expected = jnp.sum(ar_blocks.astype(jnp.float32), axis=1).astype(
        jnp.bfloat16
    )
    ar_sharded = jax.device_put(
        ar_blocks,
        sharding.NamedSharding(mesh, sharding.PartitionSpec("dp", "ep")),
    )
    ar_actual = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lambda x: small_collectives.small_all_reduce(
                    x[0, 0], axis_name=("ep",)
                )[None, None],
                mesh=mesh,
                in_specs=sharding.PartitionSpec("dp", "ep"),
                out_specs=sharding.PartitionSpec("dp", "ep"),
                check_vma=False,
            )
        )(ar_sharded)
    )
    for d in range(dp_size):
      for e in range(ep_size):
        helper_assert.assert_close(
            ar_actual[d, e], ar_expected[d], atol=3e-2, rtol=2e-2
        )

  def test_back_to_back_mixed_collectives_leave_semaphores_clean(self):
    """Back-to-back AR, RS, and AG calls reuse barriers cleanly."""
    helper_util.skip_unless_supported(self, min_devices=8)
    mesh = _make_mesh((8,), ("ep",))
    n = 8
    rows, hidden = 8, 2048

    x_ar = _make_sharded_blocks((n, rows, hidden), seed=21)
    x_rs = _make_sharded_blocks((n, n * rows, hidden), seed=22)
    x_ag = _make_sharded_blocks((n * rows, hidden), seed=23)

    exp_ar = jnp.sum(x_ar.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    exp_rs = jnp.sum(x_rs.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    exp_ag = x_ag

    pspec = sharding.PartitionSpec("ep")
    s_ar = jax.device_put(x_ar, sharding.NamedSharding(mesh, pspec))
    s_rs = jax.device_put(x_rs, sharding.NamedSharding(mesh, pspec))
    s_ag = jax.device_put(x_ag, sharding.NamedSharding(mesh, pspec))

    def _body(a, r, g):
      o_ar1 = small_collectives.small_all_reduce(a[0], axis_name=("ep",))
      o_rs1 = small_collectives.small_reduce_scatter(r[0], axis_name=("ep",))
      o_ag1 = small_collectives.small_all_gather(g, axis_name=("ep",))
      o_ar2 = small_collectives.small_all_reduce(a[0], axis_name=("ep",))
      o_rs2 = small_collectives.small_reduce_scatter(r[0], axis_name=("ep",))
      o_ag2 = small_collectives.small_all_gather(g, axis_name=("ep",))
      return o_ar1[None], o_rs1, o_ag1, o_ar2[None], o_rs2, o_ag2

    fn = jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(pspec, pspec, pspec),
            out_specs=(
                pspec,
                pspec,
                sharding.PartitionSpec(),
                pspec,
                pspec,
                sharding.PartitionSpec(),
            ),
            check_vma=False,
        )
    )
    for _ in range(3):
      o_ar1, o_rs1, o_ag1, o_ar2, o_rs2, o_ag2 = jax.block_until_ready(
          fn(s_ar, s_rs, s_ag)
      )
      helper_assert.assert_close(o_ar1[0], exp_ar, atol=4e-2, rtol=2e-2)
      helper_assert.assert_close(o_ar2[0], exp_ar, atol=4e-2, rtol=2e-2)
      helper_assert.assert_close(o_rs1, exp_rs, atol=4e-2, rtol=2e-2)
      helper_assert.assert_close(o_rs2, exp_rs, atol=4e-2, rtol=2e-2)
      helper_assert.assert_bit_exact(o_ag1, exp_ag)
      helper_assert.assert_bit_exact(o_ag2, exp_ag)


if __name__ == "__main__":
  absltest.main()
