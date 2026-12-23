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
import dataclasses
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp

from tokamax._src.ops.ragged_dot import base
from tokamax._src.ops.ragged_dot import pallas_mosaic_gpu_common as common


@jax.tree_util.register_pytree_node_class
class _CustomGroupInfo(common.GroupInfo):
  pass


class GroupInfoTest(parameterized.TestCase):

  @parameterized.parameters(3, 5, 100)
  def test_create_aligned(self, tid_size):
    group_sizes = jnp.array([17, 31, 24])
    actual = common.GroupInfo.create_aligned(
        group_sizes=group_sizes, tile=32, tid_size=tid_size, align_tile=8
    )
    block_start_tail = [48 + 32 * (i + 1) for i in range(tid_size - 3)]
    expected = dict(
        group_id=jnp.array([0, 1, 2] + [2] * (tid_size - 3)),
        block_start=jnp.array([0, 16, 48] + block_start_tail),
        actual_start=jnp.array([0, 17, 48] + block_start_tail),
        actual_end=jnp.array([17, 48, 72] + [72] * (tid_size - 3)),
        start_within_block=jnp.array([0, 1, 0] + [0] * (tid_size - 3)),
        actual_size=jnp.array([17, 31, 24] + [0] * (tid_size - 3)),
    )
    chex.assert_trees_all_equal(dataclasses.asdict(actual), expected)

  def test_create_aligned_empty_groups(self):
    actual = common.GroupInfo.create_aligned(
        group_sizes=jnp.array([17, 0, 31]), tile=32, tid_size=5, align_tile=8
    )
    expected = dict(
        group_id=jnp.array([0, 2, 2, 2, 2]),
        block_start=jnp.array([0, 16, 48, 80, 112]),
        actual_start=jnp.array([0, 17, 48, 80, 112]),
        actual_end=jnp.array([17, 48, 48, 48, 48]),
        start_within_block=jnp.array([0, 1, 0, 0, 0]),
        actual_size=jnp.array([17, 31, 0, 0, 0]),
    )
    chex.assert_trees_all_equal(dataclasses.asdict(actual), expected)

  def test_create_aligned_multiple_blocks_per_group(self):
    actual = common.GroupInfo.create_aligned(
        group_sizes=jnp.array([41, 32, 33]), tile=32, tid_size=6, align_tile=8
    )
    expected = dict(
        group_id=jnp.array([0, 0, 1, 1, 2, 2]),
        block_start=jnp.array([0, 32, 40, 72, 72, 104]),
        actual_start=jnp.array([0, 32, 41, 72, 73, 104]),
        actual_end=jnp.array([32, 41, 72, 73, 104, 106]),
        start_within_block=jnp.array([0, 0, 1, 0, 1, 0]),
        actual_size=jnp.array([32, 9, 31, 1, 31, 2]),
    )
    chex.assert_trees_all_equal(dataclasses.asdict(actual), expected)

  def test_create_aligned_multiple_blocks_per_group_aligned(self):
    actual = common.GroupInfo.create_aligned(
        group_sizes=jnp.array([40, 32, 33]), tile=32, tid_size=6, align_tile=8
    )
    expected = dict(
        group_id=jnp.array([0, 0, 1, 2, 2, 2]),
        block_start=jnp.array([0, 32, 40, 72, 104, 136]),
        actual_start=jnp.array([0, 32, 40, 72, 104, 136]),
        actual_end=jnp.array([32, 40, 72, 104, 105, 105]),
        start_within_block=jnp.array([0, 0, 0, 0, 0, 0]),
        actual_size=jnp.array([32, 8, 32, 32, 1, 0]),
    )
    chex.assert_trees_all_equal(dataclasses.asdict(actual), expected)

  @parameterized.named_parameters(
      dict(testcase_name="without_blocks", num_blocks=None, expected_leaves=6),
      dict(testcase_name="with_blocks", num_blocks=3, expected_leaves=7),
  )
  def test_group_info_pytree_round_trip(self, num_blocks, expected_leaves):
    ref = common.GroupInfo.create_aligned(
        group_sizes=jnp.array([17, 31, 24], dtype=jnp.int32),
        tile=32,
        tid_size=5,
        align_tile=8,
    )
    blocks = (
        None if num_blocks is None else jnp.array([num_blocks], dtype=jnp.int32)
    )
    gi = common.GroupInfo(
        *dataclasses.astuple(ref), precomputed_num_non_empty_blocks=blocks
    )
    self.assertLen(dataclasses.astuple(gi), 6)
    self.assertLen(dataclasses.asdict(gi), 6)

    leaves, treedef = jax.tree.flatten(gi)
    self.assertLen(leaves, expected_leaves)
    restored = jax.tree.unflatten(treedef, leaves)
    self.assertIs(type(restored), common.GroupInfo)
    chex.assert_trees_all_equal(
        dataclasses.asdict(restored), dataclasses.asdict(ref)
    )
    chex.assert_trees_all_equal(restored.cached_num_non_empty_blocks, blocks)

    abstract_leaves = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in leaves]
    restored_abstract = jax.tree.unflatten(treedef, abstract_leaves)
    self.assertIs(type(restored_abstract), common.GroupInfo)
    self.assertEqual(
        restored_abstract.cached_num_non_empty_blocks,
        jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), blocks),
    )

    jitted = jax.jit(lambda x: x)(gi)
    self.assertIs(type(jitted), common.GroupInfo)
    self.assertLen(dataclasses.astuple(jitted), 6)
    self.assertLen(dataclasses.asdict(jitted), 6)
    chex.assert_trees_all_equal(
        dataclasses.asdict(jitted), dataclasses.asdict(ref)
    )
    chex.assert_trees_all_equal(jitted.cached_num_non_empty_blocks, blocks)

  def test_group_info_subclass_pytree_and_resolve(self):
    group_sizes = jnp.array([17, 31, 24], dtype=jnp.int32)
    ref = common.GroupInfo.create_aligned(
        group_sizes=group_sizes, tile=32, tid_size=5, align_tile=8
    )
    num_blocks = jnp.array([3], dtype=jnp.int32)
    custom_gi = _CustomGroupInfo(
        *dataclasses.astuple(ref), precomputed_num_non_empty_blocks=num_blocks
    )
    entry = common.PrecomputedGroupInfo(
        custom_gi, tile=32, tid_size=5, align_tile=8
    )
    pgs = common.PallasMosaicGpuGroupSizes(
        group_sizes, 72, precomputed_group_info=(entry,)
    )

    leaves, treedef = jax.tree.flatten(pgs)
    self.assertLen(leaves, 8)
    restored = jax.tree.unflatten(treedef, leaves)
    restored_gi = restored.precomputed_group_info[0].group_info
    self.assertIsInstance(restored_gi, _CustomGroupInfo)
    chex.assert_trees_all_equal(
        restored_gi.cached_num_non_empty_blocks, num_blocks
    )

    jitted = jax.jit(lambda x: x)(pgs)
    jitted_gi = jitted.precomputed_group_info[0].group_info
    self.assertIsInstance(jitted_gi, _CustomGroupInfo)
    chex.assert_trees_all_equal(
        jitted_gi.cached_num_non_empty_blocks, num_blocks
    )

    resolved = common.resolve_group_info(
        group_sizes, 32, 5, 8, precomputed=jitted.precomputed_group_info
    )
    self.assertIs(resolved, jitted_gi)

  def test_precomputed_group_info_pytree_and_resolve(self):
    group_sizes = jnp.array([17, 31, 24], dtype=jnp.int32)
    ref = common.GroupInfo.create_aligned(
        group_sizes=group_sizes, tile=32, tid_size=5, align_tile=8
    )
    num_blocks = jnp.array([3], dtype=jnp.int32)
    gi_with_blocks = common.GroupInfo(
        *dataclasses.astuple(ref), precomputed_num_non_empty_blocks=num_blocks
    )
    entry = common.PrecomputedGroupInfo(
        gi_with_blocks, tile=32, tid_size=5, align_tile=8
    )
    base_gs = base.GroupSizes(group_sizes, 72)
    pgs = common.PallasMosaicGpuGroupSizes(
        group_sizes, 72, precomputed_group_info=(entry,)
    )
    self.assertEqual(pgs, base_gs)
    self.assertEqual(hash(pgs), hash(base_gs))

    leaves, treedef = jax.tree.flatten(pgs)
    self.assertLen(leaves, 8)
    restored = jax.tree.unflatten(treedef, leaves)
    self.assertIsInstance(restored, common.PallasMosaicGpuGroupSizes)
    chex.assert_trees_all_equal(restored.value, group_sizes)
    restored_gi = restored.precomputed_group_info[0].group_info
    chex.assert_trees_all_equal(
        restored_gi.cached_num_non_empty_blocks, num_blocks
    )

    # Abstract ShapeDtypeStruct inputs (used by online autotuning's
    # `ba_batched`) synthesize representative group sizes and must drop
    # precomputed tables so autotuning never random-initializes them.
    abstract_leaves = [
        jax.ShapeDtypeStruct(x.shape, x.dtype) for x in leaves
    ]
    restored_abstract = jax.tree.unflatten(treedef, abstract_leaves)
    self.assertIsInstance(restored_abstract, common.PallasMosaicGpuGroupSizes)
    self.assertEmpty(restored_abstract.precomputed_group_info)
    self.assertEqual(restored_abstract, base_gs)
    self.assertEqual(hash(restored_abstract), hash(base_gs))

    with mock.patch.object(
        common.GroupInfo,
        "create_aligned",
        side_effect=AssertionError("create_aligned should not be called"),
    ):
      resolved = common.resolve_group_info(
          group_sizes, 32, 5, 8, precomputed=restored.precomputed_group_info
      )
    self.assertIs(resolved, restored.precomputed_group_info[0].group_info)
    self.assertIsNotNone(resolved.cached_num_non_empty_blocks)
    chex.assert_trees_all_equal(
        dataclasses.asdict(resolved), dataclasses.asdict(ref)
    )
    chex.assert_trees_all_equal(
        resolved.num_non_empty_blocks, jnp.array(3, dtype=jnp.int32)
    )

    with self.assertLogs(level="WARNING") as logs:
      fallback = common.resolve_group_info(
          group_sizes, 64, 5, 8, precomputed=restored.precomputed_group_info
      )
    self.assertTrue(
        any(
            "Precomputed GroupInfo geometry mismatch" in msg
            for msg in logs.output
        )
    )
    expected_fallback = common.GroupInfo.create_aligned(
        group_sizes=group_sizes, tile=64, tid_size=5, align_tile=8
    )
    chex.assert_trees_all_equal(
        dataclasses.asdict(fallback), dataclasses.asdict(expected_fallback)
    )

    # A malformed entry whose non-`group_id` array shape disagrees with
    # `tid_size` must also warn and fall back cleanly.
    bad_entry = dataclasses.replace(
        entry,
        group_info=dataclasses.replace(
            entry.group_info,
            block_start=jnp.zeros((4,), dtype=jnp.int32),
            precomputed_num_non_empty_blocks=num_blocks,
        ),
    )
    with self.assertLogs(level="WARNING"):
      bad_fallback = common.resolve_group_info(
          group_sizes, 32, 5, 8, precomputed=(bad_entry,)
      )
    chex.assert_trees_all_equal(
        dataclasses.asdict(bad_fallback), dataclasses.asdict(ref)
    )

    # A malformed `precomputed_num_non_empty_blocks` shape (not `()` or `(1,)`)
    # must warn and fall back cleanly instead of failing on `.reshape(())`.
    bad_blocks_entry = dataclasses.replace(
        entry,
        group_info=dataclasses.replace(
            entry.group_info,
            precomputed_num_non_empty_blocks=jnp.zeros((2,), dtype=jnp.int32),
        ),
    )
    with self.assertLogs(level="WARNING"):
      bad_blocks_fallback = common.resolve_group_info(
          group_sizes, 32, 5, 8, precomputed=(bad_blocks_entry,)
      )
    chex.assert_trees_all_equal(
        dataclasses.asdict(bad_blocks_fallback), dataclasses.asdict(ref)
    )

    # `base.vjp` strips precomputed GroupInfo so backward calls receive plain
    # `base.GroupSizes` rather than `PallasMosaicGpuGroupSizes`.
    lhs = jnp.ones((72, 16), dtype=jnp.bfloat16)
    rhs = jnp.ones((3, 16, 16), dtype=jnp.bfloat16)
    seen_vjp_group_sizes: list[type[object]] = []
    base_op = base.RaggedDot()

    def recording_bwd(*args, **kwargs):
      seen_vjp_group_sizes.append(type(kwargs["group_sizes"]))
      return base_op(*args, **kwargs)

    op_with_vjp = base.RaggedDot(
        vjp=functools.partial(
            base.vjp,
            dlhs_ragged_dot=recording_bwd,
            drhs_ragged_dot=recording_bwd,
        )
    )
    dlhs, drhs = jax.grad(
        lambda a, b: op_with_vjp(a, b, group_sizes=pgs).sum(),
        argnums=(0, 1),
    )(lhs, rhs)
    self.assertEqual(dlhs.shape, lhs.shape)
    self.assertEqual(drhs.shape, rhs.shape)
    self.assertEqual(
        seen_vjp_group_sizes, [base.GroupSizes, base.GroupSizes]
    )


if __name__ == "__main__":
  absltest.main()
