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
"""Tests for how output_reduce sizes its batches to fit VMEM.

The planner and `Config` only do arithmetic on shapes and TPU info, so
everything here runs on CPU. `combine_aot_unit_test` compiles the shapes that
need a smaller batch.
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import config
from tokamax._src.ops.experimental.routing_moe.combine import kernel
from tokamax._src.ops.experimental.routing_moe.combine import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.combine import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec

jax.config.parse_flags_with_absl()


def _spec(
    num_tokens: int,
    hidden_size: int,
    topk: int,
    *,
    weights_shape: tuple[int, int] | None = None,
    weights_dtype: jax.typing.DTypeLike = jnp.float32,
    in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    num_local_experts: int | None = None,
) -> spec_lib.OutputReduceSpec:
  """Returns the spec for unquantized compact rows, as made by routing_gmm."""
  rows = tensor_spec.ActivationSpec(
      num_tokens * topk, hidden_size, jnp.dtype(in_dtype), None
  )
  weights_num_tokens, weights_topk = weights_shape or (num_tokens, topk)
  return spec_lib.OutputReduceSpec(
      rows=rows,
      num_tokens=weights_num_tokens,
      topk=weights_topk,
      weights_dtype=jnp.dtype(weights_dtype),
      out_dtype=jnp.dtype(jnp.bfloat16),
      num_local_experts=num_local_experts,
  )


def _create_config(
    num_tokens: int,
    hidden_size: int,
    topk: int,
    plan: plan_lib.OutputReducePlan | None = None,
    *,
    weights_dtype: jax.typing.DTypeLike = jnp.float32,
    num_local_experts: int | None = None,
) -> config.Config:
  """Plans and builds the config of bf16 rows for a 64 MiB VMEM TPU."""
  spec = _spec(
      num_tokens,
      hidden_size,
      topk,
      weights_dtype=weights_dtype,
      num_local_experts=num_local_experts,
  )
  tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
      pltpu.ChipVersion.TPU_7X
  )
  resolved_plan = plan_lib.ResolvedOutputReducePlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  return config.Config.create(spec=spec, plan=resolved_plan, tpu_info=tpu_info)


def _vmem_budget(cfg: config.Config) -> int:
  """Returns the bytes the planner lets the scratch buffers take by default."""
  return int(0.9 * cfg.plan.vmem_limit_bytes)


class ConfigBatchingTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="one_batch",
          num_tokens=128,
          hidden_size=4096,
          topk=10,
          tokens_per_batch=128,
          num_batches=1,
      ),
      dict(
          testcase_name="many_batches",
          num_tokens=512,
          hidden_size=4096,
          topk=10,
          tokens_per_batch=128,
          num_batches=4,
      ),
      dict(
          testcase_name="largest_prod_shape",
          num_tokens=128,
          hidden_size=6144,
          topk=8,
          tokens_per_batch=128,
          num_batches=1,
      ),
  )
  def test_default_batching_is_kept_when_it_fits(
      self,
      num_tokens: int,
      hidden_size: int,
      topk: int,
      tokens_per_batch: int,
      num_batches: int,
  ):
    cfg = _create_config(num_tokens, hidden_size, topk)
    self.assertEqual(cfg.plan.tokens_per_batch, tokens_per_batch)
    self.assertEqual(cfg.num_batches, num_batches)
    self.assertEqual(cfg.plan.num_input_buffers, 3)

  @parameterized.named_parameters(
      dict(
          testcase_name="large_hidden_size",
          num_tokens=128,
          hidden_size=16384,
          topk=4,
          tokens_per_batch=64,
          num_batches=2,
      ),
      dict(
          testcase_name="non_pow2_tokens",
          num_tokens=200,
          hidden_size=8192,
          topk=10,
          tokens_per_batch=80,
          num_batches=3,
      ),
  )
  def test_batch_shrinks_to_fit_vmem(
      self,
      num_tokens: int,
      hidden_size: int,
      topk: int,
      tokens_per_batch: int,
      num_batches: int,
  ):
    cfg = _create_config(num_tokens, hidden_size, topk)
    self.assertEqual(cfg.plan.tokens_per_batch, tokens_per_batch)
    self.assertEqual(cfg.num_batches, num_batches)
    self.assertEqual(cfg.plan.num_input_buffers, 3)
    self.assertLessEqual(cfg.vmem_allocation, _vmem_budget(cfg))

  def test_input_buffers_drop_when_smallest_batch_does_not_fit(self):
    cfg = _create_config(num_tokens=144, hidden_size=32768, topk=20)
    self.assertEqual(cfg.plan.tokens_per_batch, 16)
    self.assertEqual(cfg.num_batches, 9)
    self.assertEqual(cfg.plan.num_input_buffers, 2)
    self.assertLessEqual(cfg.vmem_allocation, _vmem_budget(cfg))

  def test_vmem_allocation_counts_scratch_buffers_and_spill(self):
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10)
    # 3 input buffers of 128 tokens x 10 picks x 16 chunks of 512 bytes, 3
    # bf16 output buffers of 128 x 4096, a relayout buffer of 128 tokens x
    # 17 chunks (16 rounded up to a bank-conflict-free stride), and the spill
    # allowance of one bf16 row of 4096 per token.
    expected = (
        3 * 128 * 10 * 16 * 512
        + 3 * 128 * 4096 * 2
        + 128 * 17 * 512
        + 128 * 4096 * 2
    )
    self.assertEqual(cfg.vmem_allocation, expected)

  def test_shape_too_large_for_vmem_raises(self):
    with self.assertRaisesRegex(ValueError, "over the budget of"):
      _create_config(num_tokens=128, hidden_size=32768, topk=64)

  def test_explicit_plan_is_kept(self):
    plan = plan_lib.OutputReducePlan(tokens_per_batch=32, num_input_buffers=2)
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)
    self.assertEqual(cfg.plan.tokens_per_batch, 32)
    self.assertEqual(cfg.num_batches, 4)
    self.assertEqual(cfg.plan.num_input_buffers, 2)

  def test_explicit_batch_drops_input_buffers_to_fit(self):
    # The planner would split this shape into 2 batches of 64 tokens. With the
    # batch pinned to 128 tokens, only 2 input buffers fit.
    plan = plan_lib.OutputReducePlan(tokens_per_batch=128)
    cfg = _create_config(num_tokens=128, hidden_size=16384, topk=4, plan=plan)
    self.assertEqual(cfg.plan.tokens_per_batch, 128)
    self.assertEqual(cfg.plan.num_input_buffers, 2)

  def test_explicit_plan_over_vmem_raises(self):
    plan = plan_lib.OutputReducePlan(tokens_per_batch=128, num_input_buffers=3)
    with self.assertRaisesRegex(ValueError, "over the budget of"):
      _create_config(num_tokens=128, hidden_size=16384, topk=4, plan=plan)

  def test_explicit_input_buffers_shrink_batch_to_fit(self):
    # With 2 input buffers a 128-token batch still overflows VMEM, so the
    # planner keeps the 2 buffers and splits the batch.
    plan = plan_lib.OutputReducePlan(num_input_buffers=2)
    cfg = _create_config(num_tokens=128, hidden_size=16384, topk=8, plan=plan)
    self.assertEqual(cfg.plan.tokens_per_batch, 64)
    self.assertEqual(cfg.num_batches, 2)
    self.assertEqual(cfg.plan.num_input_buffers, 2)

  def test_lower_vmem_limit_shrinks_batch(self):
    vmem_limit_bytes = 32 * 1024 * 1024
    plan = plan_lib.OutputReducePlan(vmem_limit_bytes=vmem_limit_bytes)
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)
    self.assertEqual(cfg.plan.vmem_limit_bytes, vmem_limit_bytes)
    self.assertEqual(cfg.plan.tokens_per_batch, 64)
    self.assertEqual(cfg.num_batches, 2)
    self.assertEqual(cfg.plan.num_input_buffers, 3)
    self.assertLessEqual(cfg.vmem_allocation, _vmem_budget(cfg))

  def test_vmem_limit_over_chip_budget_is_clamped(self):
    default = _create_config(num_tokens=128, hidden_size=4096, topk=10)
    plan = plan_lib.OutputReducePlan(vmem_limit_bytes=1 << 40)
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)
    self.assertEqual(cfg.plan, default.plan)

  @parameterized.named_parameters(
      dict(
          testcase_name="unaligned_tokens_per_batch",
          plan=plan_lib.OutputReducePlan(tokens_per_batch=24),
          regex="tokens_per_batch",
      ),
      dict(
          testcase_name="single_input_buffer",
          plan=plan_lib.OutputReducePlan(num_input_buffers=1),
          regex="num_input_buffers",
      ),
      dict(
          testcase_name="vmem_usage_fraction_over_one",
          plan=plan_lib.OutputReducePlan(vmem_usage_fraction=1.5),
          regex="vmem_usage_fraction",
      ),
      dict(
          testcase_name="zero_vmem_usage_fraction",
          plan=plan_lib.OutputReducePlan(vmem_usage_fraction=0.0),
          regex="vmem_usage_fraction",
      ),
      dict(
          testcase_name="zero_vmem_limit",
          plan=plan_lib.OutputReducePlan(vmem_limit_bytes=0),
          regex="vmem_limit_bytes",
      ),
  )
  def test_invalid_plan_raises(
      self, plan: plan_lib.OutputReducePlan, regex: str
  ):
    with self.assertRaisesRegex(ValueError, regex):
      _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)

  def test_default_acc_dtype_is_bfloat16(self):
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10)
    self.assertEqual(cfg.plan.acc_dtype, jnp.bfloat16)

  def test_float32_acc_dtype_is_kept(self):
    plan = plan_lib.OutputReducePlan(acc_dtype=jnp.float32)
    cfg = _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)
    self.assertEqual(cfg.plan.acc_dtype, jnp.float32)
    self.assertEqual(cfg.acc_packing, 1)
    self.assertEqual(cfg.acc_chunks, 32)
    self.assertLessEqual(cfg.vmem_allocation, _vmem_budget(cfg))

  def test_unsupported_acc_dtype_raises(self):
    plan = plan_lib.OutputReducePlan(acc_dtype=jnp.float16)
    with self.assertRaisesRegex(
        ValueError, "acc_dtype must be bfloat16 or float32"
    ):
      _create_config(num_tokens=128, hidden_size=4096, topk=10, plan=plan)

  def test_smem_over_budget_raises(self):
    with self.assertRaisesRegex(ValueError, "SMEM allocation"):
      _create_config(num_tokens=16, hidden_size=256, topk=3200)

  def test_padded_128_aligned_hidden_size(self):
    cfg_bf16 = _create_config(num_tokens=32, hidden_size=128, topk=4)
    self.assertEqual(cfg_bf16.acc_chunks, 1)
    self.assertEqual(cfg_bf16.stride, 1)

    cfg_384 = _create_config(num_tokens=32, hidden_size=384, topk=4)
    self.assertEqual(cfg_384.acc_chunks, 2)

    fp8_spec = _spec(32, 128, 4, in_dtype=jnp.float8_e4m3fn)
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    fp8_plan = plan_lib.ResolvedOutputReducePlan.create(
        None, spec=fp8_spec, tpu_info=tpu_info
    )
    cfg_fp8 = config.Config.create(
        spec=fp8_spec, plan=fp8_plan, tpu_info=tpu_info
    )
    self.assertEqual(cfg_fp8.acc_chunks, 2)

  def test_unaligned_hidden_size_raises(self):
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      _create_config(num_tokens=16, hidden_size=192, topk=4)

  def test_smem_weights_heuristic(self):
    small = _create_config(2, 4096, 10, num_local_experts=64)
    self.assertTrue(small.plan.smem_weights)
    self.assertEqual(small.scratch_types()["topk_weights_smem"].shape, (24,))
    self.assertNotIn("topk_weights_sems", small.scratch_types())

    self.assertTrue(
        _create_config(64, 4096, 10, num_local_experts=64).plan.smem_weights
    )

    large = _create_config(128, 4096, 10, num_local_experts=64)
    self.assertFalse(large.plan.smem_weights)
    self.assertIn("topk_weights_sems", large.scratch_types())

    # Multi-batch shapes fall back to HBM even within the 640-pick cap.
    self.assertFalse(_create_config(256, 4096, 1).plan.smem_weights)
    self.assertFalse(_create_config(64, 32768, 10).plan.smem_weights)

    # Single-batch within the 640-pick cap falls back to HBM when 2D 128-lane
    # SMEM padding exceeds the SMEM budget.
    self.assertFalse(
        _create_config(
            640,
            4096,
            1,
            plan_lib.OutputReducePlan(tokens_per_batch=640),
            num_local_experts=64,
        ).plan.smem_weights
    )

  def test_explicit_smem_weights(self):
    self.assertFalse(
        _create_config(
            2, 4096, 10, plan_lib.OutputReducePlan(smem_weights=False)
        ).plan.smem_weights
    )
    self.assertTrue(
        _create_config(
            128,
            4096,
            10,
            plan_lib.OutputReducePlan(smem_weights=True),
            num_local_experts=64,
        ).plan.smem_weights
    )
    for num_tokens, plan in (
        (256, plan_lib.OutputReducePlan(smem_weights=True)),
        (64, plan_lib.OutputReducePlan(tokens_per_batch=32, smem_weights=True)),
    ):
      with self.assertRaisesRegex(ValueError, "requires a single batch"):
        _create_config(num_tokens, 4096, 10, plan)

    # Fits in SMEM with HBM streaming, but overflows with 2D-tiled SMEM inputs.
    self.assertFalse(
        _create_config(
            128,
            128,
            385,
            plan_lib.OutputReducePlan(num_input_buffers=2, smem_weights=False),
            num_local_experts=64,
        ).plan.smem_weights
    )
    with self.assertRaisesRegex(ValueError, "SMEM allocation"):
      _create_config(
          128,
          128,
          385,
          plan_lib.OutputReducePlan(num_input_buffers=2, smem_weights=True),
          num_local_experts=64,
      )

  def test_smem_allocation_counts_padded_buffers(self):
    hbm = _create_config(128, 4096, 10)
    self.assertEqual(hbm.smem_allocation, (4 * 128 * 12 + 128) * 4)

    smem_dense = _create_config(16, 4096, 10)
    self.assertEqual(smem_dense.smem_allocation, (16 * 128 + 256 + 128) * 4)

    smem_ragged = _create_config(
        128,
        4096,
        10,
        plan_lib.OutputReducePlan(smem_weights=True),
        num_local_experts=64,
    )
    self.assertEqual(
        smem_ragged.smem_allocation,
        (2 * 128 * 128 + 128 + 128 * 12 + 128) * 4,
    )

  def test_smem_weights_dtype(self):
    f32_plan = plan_lib.OutputReducePlan(acc_dtype=jnp.float32)
    for weights_dtype, expected_bf16_acc, expected_f32_acc in (
        (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
        (jnp.float32, jnp.float32, jnp.float32),
        (jnp.float16, jnp.bfloat16, jnp.float32),
    ):
      self.assertEqual(
          _create_config(
              16, 4096, 10, weights_dtype=weights_dtype
          ).smem_weights_dtype,
          expected_bf16_acc,
      )
      self.assertEqual(
          _create_config(
              16, 4096, 10, f32_plan, weights_dtype=weights_dtype
          ).smem_weights_dtype,
          expected_f32_acc,
      )

  def test_hbm_topk_weights_batch_words_lane_boundary(self):
    # Record size is 2 + topk, so topk=126 gives 128 words and topk=127 gives
    # 129 words (one past the 128-lane boundary).
    self.assertEqual(
        plan_lib.hbm_topk_weights_batch_words(1, 126, lanes=128), 128
    )
    self.assertEqual(
        plan_lib.hbm_topk_weights_batch_words(1, 127, lanes=128), 256
    )


class SpecTest(parameterized.TestCase):

  def test_valid_spec(self):
    spec = _spec(16, 4096, 10)
    self.assertEqual(spec.hidden_size, 4096)
    self.assertFalse(spec.is_quantized)
    self.assertFalse(spec.has_topk_indices)

  def test_non_positive_num_local_experts_raises(self):
    with self.assertRaisesRegex(
        ValueError, "num_local_experts must be positive"
    ):
      _spec(16, 4096, 10, num_local_experts=0)

  @parameterized.named_parameters(
      dict(
          testcase_name="no_tokens",
          weights_shape=(0, 10),
          regex="weights must not be empty",
      ),
      dict(
          testcase_name="row_count_mismatch",
          weights_shape=(8, 10),
          regex="weights must be \\[T, K\\] with T \\* K == 160",
      ),
  )
  def test_invalid_weights_shape_raises(
      self, weights_shape: tuple[int, int], regex: str
  ):
    with self.assertRaisesRegex(ValueError, regex):
      _spec(16, 4096, 10, weights_shape=weights_shape)

  def test_unsupported_rows_dtype_raises(self):
    with self.assertRaisesRegex(ValueError, "rows dtype must be"):
      _spec(16, 4096, 10, in_dtype=jnp.int8)

  def test_weights_not_2d_raises(self):
    rows_spec = _spec(16, 4096, 10).rows
    rows = arg.ActivationWrapper(
        jnp.zeros(rows_spec.physical_compact_shape, rows_spec.dtype),
        scale=None,
        spec=rows_spec,
    )
    with self.assertRaisesRegex(ValueError, "weights must be 2D"):
      kernel.output_reduce_unpack(rows, jnp.zeros((16, 10, 1), jnp.float32))


if __name__ == "__main__":
  absltest.main()
