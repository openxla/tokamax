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
"""Unit tests for the QSA group union Pallas TensorCore kernel and wrapper."""

import dataclasses
import json

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_config
from tokamax._src.ops.experimental.qsa.group_union import spec
from tokamax._src.ops.experimental.qsa.test.group_union import reference
from tokamax._src.ops.experimental.qsa.test.group_union import test_utils

jax.config.parse_flags_with_absl()


def _is_tpu() -> bool:
  return jax.default_backend() == "tpu"


class PallasTcKernelTest(parameterized.TestCase):
  """End-to-end tests of `group_union_pallas_tc`."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() == "gpu":
      self.skipTest("Pallas Mosaic TPU kernels are not supported on GPU.")

  def _run_and_check_tc(
      self,
      blocks: np.ndarray,
      first_positions: np.ndarray,
      q_lens: np.ndarray,
      *,
      compress_ratio: int,
      max_union_blocks: int | None = None,
      check_oracle: bool = False,
  ) -> spec.GroupUnionOutput[np.ndarray]:
    if not _is_tpu():
      self.skipTest("Pallas TPU kernel requires a TPU backend.")
    ref = reference.group_union_reference(
        blocks,
        first_positions,
        q_lens,
        compress_ratio=compress_ratio,
        max_union_blocks=max_union_blocks,
    )
    if check_oracle:
      test_utils.assert_matches_per_token_oracle(
          ref,
          blocks,
          first_positions,
          q_lens,
          compress_ratio=compress_ratio,
          label="reference",
      )
    out = pallas_tc.group_union_pallas_tc(
        jnp.asarray(blocks, dtype=jnp.int32),
        jnp.asarray(first_positions, dtype=jnp.int32),
        jnp.asarray(q_lens, dtype=jnp.int32),
        compress_ratio=compress_ratio,
        max_union_blocks=max_union_blocks,
        interpret=False,
    )
    test_utils.assert_group_union_equal(out, ref, label="pallas_tc")
    return ref

  @parameterized.named_parameters(
      ("prefill_bq16", 16, 64, 4, (1000, 1016, 1033, 2002), (16, 16, 9, 0)),
      ("verify_bq4_unaligned", 4, 64, 4, (600, 601, 602, 603), (4, 4, 4, 3)),
      ("bq32_sign_bit_31", 32, 32, 4, (400, 405), (32, 32)),
      ("dense_zero_start", 16, 64, 4, (0, 16, 102, 240), (16, 16, 11, 16)),
      ("dense_to_sparse", 16, 64, 4, (248, 252, 255, 256), (16, 16, 16, 16)),
      ("decode_bq1", 1, 64, 4, (0, 10, 256, 801), (1, 1, 1, 1)),
      ("non_pow2_topk_and_cr", 6, 20, 3, (200, 201, 202), (6, 5, 0)),
      (
          "non_multiple_groups",
          16,
          64,
          4,
          (1000, 1003, 1016, 2000, 2005),
          (16, 11, 16, 0, 7),
      ),
      (
          "out_of_range_metadata",
          4,
          16,
          4,
          (-4, 1000, 1016, 0x7FFFFFFF),
          (4, 99, -2, 4),
      ),
  )
  def test_matches_reference_single_vreg(
      self,
      group_size: int,
      topk: int,
      compress_ratio: int,
      first_positions: tuple[int, ...],
      q_lens: tuple[int, ...],
  ):
    fp = np.array(first_positions, dtype=np.int32)
    ql = np.array(q_lens, dtype=np.int32)
    blocks = test_utils.make_sparse_blocks(
        np.random.default_rng(42),
        fp,
        ql,
        group_size=group_size,
        topk=topk,
        compress_ratio=compress_ratio,
        overlap_pool=topk,
    )
    self._run_and_check_tc(
        blocks, fp, ql, compress_ratio=compress_ratio, check_oracle=True
    )

  def test_span_padding_and_unpackable_block_edges(self):
    # Span blocks picked by later queries stay in the trailing span only.
    blocks = np.broadcast_to(np.arange(16, dtype=np.int32), (1, 8, 16)).copy()
    blocks[0, 4, 0], blocks[0, 7, 1], blocks[0, 7, 2] = 25, 25, 26
    self._run_and_check_tc(
        blocks,
        np.array([100], np.int32),
        np.array([8], np.int32),
        compress_ratio=4,
        check_oracle=True,
    )
    # Negative/out-of-range block IDs and inactive rows are ignored.
    edge_blocks = np.array(
        [[[2, 10, 11, -1], [3, 10, 12, -1], [0, 1, 4, 5], [6, 7, 8, 9]]],
        dtype=np.int32,
    )
    self._run_and_check_tc(
        edge_blocks,
        np.array([40], np.int32),
        np.array([2], np.int32),
        compress_ratio=4,
        max_union_blocks=6,
        check_oracle=True,
    )
    # Block IDs >= PACKABLE_BLOCK_ID_LIMIT are dropped while span is kept.
    limit = spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT
    first_block = limit + 1
    big_blocks = np.full((1, 8, 8), -1, dtype=np.int32)
    big_blocks[0, 0, :2] = [limit - 1, limit]
    big_blocks[0, 4, :2] = [limit - 1, first_block]
    self._run_and_check_tc(
        big_blocks,
        np.array([first_block * 4], np.int32),
        np.array([8], np.int32),
        compress_ratio=4,
        check_oracle=True,
    )

  @parameterized.parameters(2, 4, 6, 128, 512)
  def test_tight_max_union_blocks_preserves_span(self, max_union_blocks: int):
    fp = np.array([1000, 1002], dtype=np.int32)
    ql = np.array([4, 4], dtype=np.int32)
    blocks = test_utils.make_sparse_blocks(
        np.random.default_rng(7),
        fp,
        ql,
        group_size=4,
        topk=64,
        compress_ratio=4,
    )
    self._run_and_check_tc(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=max_union_blocks
    )

  def test_empty_batch_zero_groups(self):
    blocks = np.zeros((0, 4, 16), dtype=np.int32)
    fp = np.zeros((0,), dtype=np.int32)
    ql = np.zeros((0,), dtype=np.int32)
    ref = reference.group_union_reference(blocks, fp, ql, compress_ratio=4)
    out = pallas_tc.group_union_pallas_tc(
        jnp.asarray(blocks),
        jnp.asarray(fp),
        jnp.asarray(ql),
        compress_ratio=4,
        interpret=(not _is_tpu()),
    )
    test_utils.assert_group_union_equal(out, ref, label="pallas_tc_empty")

  @parameterized.named_parameters(
      ("r2_verify_bq4_k512", 16, 4, 512, 2176),
      ("r2_prefill_bq16_k128", 4, 16, 128, None),
      ("r2_non_pow2_bq16_k100", 4, 16, 100, None),
      ("r4_prefill_bq16_k256", 4, 16, 256, None),
      ("r8_prefill_bq16_k512_capped", 16, 16, 512, 2048, True),
      ("r8_prefill_bq16_k512_non_multiple_groups", 5, 16, 512, 4096),
      ("r8_pow2_bq4_k2048", 4, 4, 2048, None),
      ("r16_prefill_bq16_k1024_packed", 4, 16, 1024, 4096),
      ("r16_bq32_k512_3stream", 4, 32, 512, 4096),
  )
  def test_tpu_multi_vreg_shapes(
      self,
      num_groups: int,
      group_size: int,
      topk: int,
      max_union_blocks: int | None,
      capped: bool = False,
  ):
    if not _is_tpu():
      self.skipTest("Multi-VREG Pallas shapes require a TPU backend.")
    rng = np.random.default_rng(123 + group_size + topk + num_groups)
    fp = np.arange(num_groups, dtype=np.int32) * group_size + 16384
    ql = np.full((num_groups,), group_size, dtype=np.int32)
    ql[-1] = max(1, group_size - 5)
    blocks = test_utils.make_sparse_blocks(
        rng,
        fp,
        ql,
        group_size=group_size,
        topk=topk,
        compress_ratio=4,
        overlap_pool=topk + topk // 2,
    )
    ref = self._run_and_check_tc(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=max_union_blocks
    )
    if capped and max_union_blocks is not None:
      self.assertGreater(int(np.max(ref.union_counts)), max_union_blocks)

  def test_hardware_and_limit_guards(self):
    with self.assertRaisesRegex(NotImplementedError, "R <= 16"):
      pallas_tc.group_union_pallas_tc(
          jnp.zeros((2, 32, 513), dtype=jnp.int32),
          jnp.array([16384, 16417], dtype=jnp.int32),
          jnp.array([32, 29], dtype=jnp.int32),
          compress_ratio=4,
          max_union_blocks=4096,
          interpret=(not _is_tpu()),
      )
    if not _is_tpu():
      with self.assertRaisesRegex(
          NotImplementedError, "requires a TPU backend"
      ):
        pallas_tc.group_union_pallas_tc(
            jnp.zeros((2, 4, 16), dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.ones((2,), dtype=jnp.int32),
            compress_ratio=4,
            interpret=False,
        )
    bad_tiling = dataclasses.replace(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
        num_sublanes=16,
    )
    small_spec = spec.GroupUnionSpec(
        num_groups=2,
        group_size=4,
        topk=16,
        compress_ratio=4,
        max_union_blocks=128,
    )
    with self.assertRaisesRegex(NotImplementedError, "int32 tiling"):
      pallas_tc_config.GroupUnionConfig.create(
          union_spec=small_spec, tpu_info=bad_tiling
      )

  def test_config_plan_and_metadata(self):
    tpu_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    union_spec = spec.GroupUnionSpec(
        num_groups=16,
        group_size=16,
        topk=512,
        compress_ratio=4,
        max_union_blocks=4096,
    )
    cfg = pallas_tc_config.GroupUnionConfig.create(
        union_spec=union_spec, tpu_info=tpu_info
    )
    self.assertEqual(
        cfg.kernel_name, "qsa_group_union_tc_g16_bq16_k512_cr4_w4096_b8"
    )
    parsed = json.loads(cfg.xprof_metadata()["xprof_metadata"])
    self.assertEqual(parsed["spec"]["max_union_blocks"], 4096)
    self.assertEqual(parsed["batch_groups"], 8)

    custom = pallas_tc_config.GroupUnionConfig.create(
        union_spec=union_spec,
        plan=pallas_tc_config.GroupUnionPlan(
            batch_groups=4, vmem_limit_bytes=16 * 1024 * 1024
        ),
        tpu_info=tpu_info,
    )
    self.assertEqual(custom.batch_groups, 4)
    self.assertEqual(custom.vmem_limit_bytes, 16 * 1024 * 1024)

    for bad_plan, regex in (
        (pallas_tc_config.GroupUnionPlan(batch_groups=3), "power-of-two"),
        (pallas_tc_config.GroupUnionPlan(vmem_limit_bytes=0), "vmem_limit"),
    ):
      with self.assertRaisesRegex(ValueError, regex):
        pallas_tc_config.GroupUnionConfig.create(
            union_spec=union_spec, plan=bad_plan, tpu_info=tpu_info
        )

  @parameterized.named_parameters(
      ("verify_bq4_k512", 16, 4, 512, 2176, None, 16),
      ("prefill_bq16_k512", 16, 16, 512, 4096, None, 8),
      ("three_stream_bq32_k512", 4, 32, 512, 4096, None, 4),
      (
          "custom_plan_batch_groups",
          16,
          16,
          512,
          4096,
          pallas_tc_config.GroupUnionPlan(batch_groups=2),
          2,
      ),
  )
  def test_aot_lowering_under_abstract_tpu_mesh(
      self,
      num_groups: int,
      group_size: int,
      topk: int,
      max_union_blocks: int,
      plan: pallas_tc_config.GroupUnionPlan | None,
      expected_batch_groups: int,
  ):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu")
    )
    blocks_sds = jax.ShapeDtypeStruct((num_groups, group_size, topk), jnp.int32)
    fp_sds = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    ql_sds = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      lowered = (
          jax.jit(
              lambda b, fp, ql: pallas_tc.group_union_pallas_tc(
                  b,
                  fp,
                  ql,
                  compress_ratio=4,
                  max_union_blocks=max_union_blocks,
                  plan=plan,
              )
          )
          .trace(blocks_sds, fp_sds, ql_sds)
          .lower(lowering_platforms=("tpu",))
      )
    hlo_text = lowered.as_text()
    expected_name = (
        f"qsa_group_union_tc_g{num_groups}_bq{group_size}_k{topk}"
        f"_cr4_w{max_union_blocks}_b{expected_batch_groups}"
    )
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn(expected_name, hlo_text)

  def test_aligned_shape_skips_zero_width_pads(self):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu")
    )
    num_groups, group_size, topk, max_union_blocks = 128, 16, 512, 4096
    blocks_sds = jax.ShapeDtypeStruct((num_groups, group_size, topk), jnp.int32)
    fp_sds = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    ql_sds = jax.ShapeDtypeStruct((num_groups,), jnp.int32)

    def _collect_outer_primitives(jaxpr):
      prims = []
      for eqn in jaxpr.eqns:
        prims.append(eqn.primitive.name)
        if eqn.primitive.name in ("jit", "pjit") and "jaxpr" in eqn.params:
          prims.extend(_collect_outer_primitives(eqn.params["jaxpr"].jaxpr))
      return prims

    with jax.sharding.use_abstract_mesh(abstract_mesh):
      aligned_jaxpr = jax.make_jaxpr(
          lambda b, fp, ql: pallas_tc.group_union_pallas_tc(
              b,
              fp,
              ql,
              compress_ratio=4,
              max_union_blocks=max_union_blocks,
          )
      )(blocks_sds, fp_sds, ql_sds)
      padded_jaxpr = jax.make_jaxpr(
          lambda b, fp, ql: pallas_tc.group_union_pallas_tc(
              b,
              fp,
              ql,
              compress_ratio=4,
              max_union_blocks=max_union_blocks,
          )
      )(
          jax.ShapeDtypeStruct((num_groups + 1, group_size, topk), jnp.int32),
          jax.ShapeDtypeStruct((num_groups + 1,), jnp.int32),
          jax.ShapeDtypeStruct((num_groups + 1,), jnp.int32),
      )
    aligned_prims = _collect_outer_primitives(aligned_jaxpr.jaxpr)
    padded_prims = _collect_outer_primitives(padded_jaxpr.jaxpr)
    self.assertIn("pallas_call", aligned_prims)
    self.assertNotIn("pad", aligned_prims)
    self.assertIn("pad", padded_prims)


if __name__ == "__main__":
  absltest.main()
