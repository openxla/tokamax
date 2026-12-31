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
"""Unit tests for output_reduce_unpack against the XLA reference."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import kernel
from tokamax._src.ops.experimental.routing_moe.combine import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.test.combine import combine_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


class OutputReduceUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  def _assert_matches_reference(
      self,
      case_spec: helper_cases.Case,
      out_dtype: jax.typing.DTypeLike,
      *,
      in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      weight_dtype: jax.typing.DTypeLike | None = None,
      plan: plan_lib.OutputReducePlan | None = None,
  ) -> None:
    helper_util.check_reference_hbm(case_spec)
    case = combine_test_lib.ReduceCase.make_case(
        case_spec, in_dtype=in_dtype, seed=42
    )
    if weight_dtype is not None:
      case = dataclasses.replace(
          case, topk_weights=case.topk_weights.astype(weight_dtype)
      )
    if case_spec.sharding.ep == 1:
      actual = kernel.output_reduce_unpack(
          case.rows_compact,
          case.topk_weights,
          out_dtype=out_dtype,
          plan=plan,
      )
    else:
      actual = kernel.output_reduce_unpack(
          case.rows_compact,
          case.topk_weights,
          case.topk_indices,
          case.group_offset,
          case.num_local_experts,
          out_dtype=out_dtype,
          plan=plan,
      )
    case.assert_close(actual, plan)

  @parameterized.product(
      case_spec=helper_cases.UNIT_CASES,
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      out_dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_unit_cases(
      self,
      case_spec: helper_cases.Case,
      in_dtype: jax.typing.DTypeLike,
      out_dtype: jax.typing.DTypeLike,
  ):
    self._assert_matches_reference(case_spec, out_dtype, in_dtype=in_dtype)

  @parameterized.product(
      num_tokens=[48, 128, 300, 512],
      top_k=[1, 2, 4, 10],
      ep_size=[1, 8],
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      out_dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_matches_reference(
      self,
      num_tokens: int,
      top_k: int,
      ep_size: int,
      in_dtype: jax.typing.DTypeLike,
      out_dtype: jax.typing.DTypeLike,
  ):
    shape = dataclasses.replace(helper_shapes.BASIC, top_k=top_k)
    case_spec = helper_cases.Case(
        "edge", shape, num_tokens, helper_cases.MoESharding(ep=ep_size)
    )
    self._assert_matches_reference(case_spec, out_dtype, in_dtype=in_dtype)

  @parameterized.product(
      num_tokens=[48, 300],
      top_k=[1, 4, 10],
      ep_size=[1, 8],
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      out_dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_float32_acc_dtype_matches_reference(
      self,
      num_tokens: int,
      top_k: int,
      ep_size: int,
      in_dtype: jax.typing.DTypeLike,
      out_dtype: jax.typing.DTypeLike,
  ):
    shape = dataclasses.replace(helper_shapes.BASIC, top_k=top_k)
    case_spec = helper_cases.Case(
        "edge", shape, num_tokens, helper_cases.MoESharding(ep=ep_size)
    )
    self._assert_matches_reference(
        case_spec,
        out_dtype,
        in_dtype=in_dtype,
        plan=plan_lib.OutputReducePlan(acc_dtype=jnp.float32),
    )

  @parameterized.product(
      num_tokens=[512, 16384],
      top_k=[11, 16],
      ep_size=[1, 8],
  )
  def test_stress_high_topk_and_large_tokens(
      self, num_tokens: int, top_k: int, ep_size: int
  ):
    """Top-k > 10 and many tokens: the SMEM ring must not overflow or spill."""
    shape = helper_shapes.MoEShape("stress", 512, top_k, 1024, 1024)
    case_spec = helper_cases.Case(
        "stress", shape, num_tokens, helper_cases.MoESharding(ep=ep_size)
    )
    self._assert_matches_reference(case_spec, jnp.bfloat16)

  @parameterized.named_parameters(
      # The default 128-token batch overflows VMEM, so it is split in two.
      dict(
          testcase_name="split_batches",
          num_tokens=128,
          top_k=4,
          hidden_size=16384,
      ),
      # 2 input buffers: even a 16-token batch overflows VMEM with the default
      # 3 input buffers, so the kernel runs 3 batches through 2 input buffers.
      dict(
          testcase_name="two_input_buffers",
          num_tokens=48,
          top_k=20,
          hidden_size=32768,
      ),
  )
  def test_shapes_over_default_batching(
      self, num_tokens: int, top_k: int, hidden_size: int
  ):
    shape = helper_shapes.MoEShape("large", 512, top_k, hidden_size, 1024)
    case_spec = helper_cases.Case("large", shape, num_tokens)
    self._assert_matches_reference(case_spec, jnp.bfloat16)

  @parameterized.product(
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      smem_weights=[False, True],
  )
  def test_ragged_sum(
      self, in_dtype: jax.typing.DTypeLike, smem_weights: bool
  ):
    """Each shard reduces only its picks, so the shard outputs sum to all."""
    in_dtype = jnp.dtype(in_dtype)
    ep_size = 8
    num_tokens = 64 if smem_weights else 256
    shape = helper_shapes.MoEShape("ep", 512, 10, 128, 1024)
    case = combine_test_lib.ReduceCase.make_case(
        helper_cases.Case(
            "ep",
            shape,
            num_tokens=num_tokens,
            sharding=helper_cases.MoESharding(ep=ep_size),
        ),
        in_dtype=in_dtype,
        seed=99,
    )
    local = case.num_local_experts

    clean = case.rows_clean_compact
    shard_sum = jnp.zeros((num_tokens, shape.hidden_size), dtype=jnp.float32)
    for shard in range(ep_size):
      w_shard = helper_reference.local_pick_weights(
          case.topk_weights, case.topk_indices, shard * local, local
      )
      rows_shard = combine_test_lib.poison_invalid_rows(
          clean, w_shard.reshape(-1) != 0
      )
      out_shard = kernel.output_reduce_unpack(
          rows_shard,
          case.topk_weights,
          case.topk_indices,
          shard * local,
          local,
          out_dtype=jnp.float32,
          plan=plan_lib.OutputReducePlan(smem_weights=smem_weights),
      )
      self.assertFalse(bool(jnp.isnan(out_shard).any()))
      shard_sum = shard_sum + out_shard

    dense = helper_reference.reference_output_reduce_unpack(
        clean, case.topk_weights, out_dtype=jnp.float32
    )
    atol = 2e-2 * max(float(jnp.abs(dense).max()), 1e-3)
    helper_assert.assert_close(shard_sum, dense, rtol=2e-2, atol=atol)

  @parameterized.parameters(512, 1024)
  def test_sub_row_lane_strided(self, block_col_size: int):
    shape = helper_shapes.MoEShape("tiled", 512, 10, 2048, 1024)
    case = combine_test_lib.ReduceCase.make_case(
        helper_cases.Case("tiled", shape, num_tokens=256),
        in_dtype=jnp.float8_e4m3fn,
        seed=77,
    )
    rows = helper_reference.reference_input_pack(
        case.rows,
        out_format.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format.LaneStrided(block_col_size=block_col_size),
        ),
    )
    actual = kernel.output_reduce_unpack(
        rows, case.topk_weights, out_dtype=jnp.bfloat16
    )
    expected = helper_reference.reference_output_reduce_unpack(
        rows, case.topk_weights, out_dtype=jnp.bfloat16
    )
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.parameters(512, 1024)
  def test_sub_row_lane_strided_float32_acc_dtype(self, block_col_size: int):
    shape = helper_shapes.MoEShape("tiled", 512, 10, 2048, 1024)
    case = combine_test_lib.ReduceCase.make_case(
        helper_cases.Case("tiled", shape, num_tokens=256),
        in_dtype=jnp.float8_e4m3fn,
        seed=77,
    )
    rows = helper_reference.reference_input_pack(
        case.rows,
        out_format.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format.LaneStrided(block_col_size=block_col_size),
        ),
    )
    plan = plan_lib.OutputReducePlan(acc_dtype=jnp.float32)
    actual = kernel.output_reduce_unpack(
        rows, case.topk_weights, out_dtype=jnp.float32, plan=plan
    )
    expected = helper_reference.reference_output_reduce_unpack(
        rows, case.topk_weights, out_dtype=jnp.float32, plan=plan
    )
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.parameters(512, 1024)
  def test_sub_row_lane_strided_ragged(self, block_col_size: int):
    shape = helper_shapes.MoEShape("tiled", 512, 10, 2048, 1024)
    case = combine_test_lib.ReduceCase.make_case(
        helper_cases.Case(
            "tiled",
            shape,
            num_tokens=256,
            sharding=helper_cases.MoESharding(ep=8),
        ),
        in_dtype=jnp.float8_e4m3fn,
        seed=77,
    )
    local = case.num_local_experts
    w_local = helper_reference.local_pick_weights(
        case.topk_weights, case.topk_indices, 0, local
    )
    clean_rows = helper_reference.reference_input_pack(
        case.rows,
        out_format.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format.LaneStrided(block_col_size=block_col_size),
        ),
    )
    rows = combine_test_lib.poison_invalid_rows(
        clean_rows, w_local.reshape(-1) != 0
    )
    actual = kernel.output_reduce_unpack(
        rows,
        case.topk_weights,
        case.topk_indices,
        0,
        local,
        out_dtype=jnp.bfloat16,
    )
    expected = helper_reference.reference_output_reduce_unpack(
        rows,
        case.topk_weights,
        case.topk_indices,
        0,
        local,
        out_dtype=jnp.bfloat16,
    )
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.product(
      num_tokens=[1, 2, 16, 17, 64, 128],
      top_k=[1, 10],
      ep_size=[1, 8],
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      weight_dtype=[jnp.bfloat16, jnp.float32, jnp.float16],
  )
  def test_smem_weights_matches_reference(
      self,
      num_tokens: int,
      top_k: int,
      ep_size: int,
      in_dtype: jax.typing.DTypeLike,
      weight_dtype: jax.typing.DTypeLike,
  ):
    shape = dataclasses.replace(helper_shapes.BASIC, top_k=top_k)
    case_spec = helper_cases.Case(
        "smem_weights", shape, num_tokens, helper_cases.MoESharding(ep=ep_size)
    )
    self._assert_matches_reference(
        case_spec,
        jnp.bfloat16,
        in_dtype=in_dtype,
        weight_dtype=weight_dtype,
        plan=plan_lib.OutputReducePlan(smem_weights=True),
    )

  @parameterized.product(
      num_tokens=[16, 64],
      top_k=[1, 10],
      ep_size=[1, 8],
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      out_dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_smem_weights_float32_acc_dtype_matches_reference(
      self,
      num_tokens: int,
      top_k: int,
      ep_size: int,
      in_dtype: jax.typing.DTypeLike,
      out_dtype: jax.typing.DTypeLike,
  ):
    shape = dataclasses.replace(helper_shapes.BASIC, top_k=top_k)
    case_spec = helper_cases.Case(
        "smem_weights_f32_acc",
        shape,
        num_tokens,
        helper_cases.MoESharding(ep=ep_size),
    )
    self._assert_matches_reference(
        case_spec,
        out_dtype,
        in_dtype=in_dtype,
        plan=plan_lib.OutputReducePlan(
            acc_dtype=jnp.float32, smem_weights=True
        ),
    )

  @parameterized.product(
      in_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
      weight_dtype=[jnp.bfloat16, jnp.float32],
      smem_weights=[True, False],
  )
  def test_all_zero_weights(
      self,
      in_dtype: jax.typing.DTypeLike,
      weight_dtype: jax.typing.DTypeLike,
      smem_weights: bool,
  ):
    """Zero weights (including -0.0) produce zeros without reading NaN rows."""
    num_tokens = 128 if smem_weights else 256
    top_k, hidden_size = 10, 2048
    in_dtype = jnp.dtype(in_dtype)
    in_format = None
    if in_dtype.itemsize == 1:
      in_format = out_format.ActivationFormat(
          dtype=in_dtype,
          quant=out_format.LaneStrided(block_col_size=out_format.tile_size),
      )
    rows_clean = helper_reference.reference_input_pack(
        jnp.zeros((num_tokens * top_k, hidden_size), dtype=jnp.bfloat16),
        in_format,
    )
    rows_nan = combine_test_lib.poison_invalid_rows(
        rows_clean, jnp.zeros((num_tokens * top_k,), dtype=bool)
    )
    w_zero = jnp.zeros((num_tokens, top_k), dtype=weight_dtype)
    w_zero = w_zero.at[0, 0].set(jnp.asarray(-0.0, dtype=weight_dtype))
    out = kernel.output_reduce_unpack(
        rows_nan,
        w_zero,
        plan=plan_lib.OutputReducePlan(smem_weights=smem_weights),
    )
    helper_assert.assert_bit_exact(
        out, jnp.zeros((num_tokens, hidden_size), dtype=jnp.bfloat16)
    )

  def test_unsupported_rows_dtype_raises(self):
    num_tokens, top_k, hidden_size = 16, 4, 512
    rows_i8 = helper_reference.reference_input_pack(
        jnp.zeros((num_tokens * top_k, hidden_size), dtype=jnp.int8)
    )
    weights = jnp.ones((num_tokens, top_k), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "rows dtype must be"):
      kernel.output_reduce_unpack(rows_i8, weights)

  def test_non_strided_activation_quant_raises(self):
    num_tokens, top_k, hidden_size = 16, 4, 512
    rows = helper_reference.reference_input_pack(
        jnp.zeros((num_tokens * top_k, hidden_size), dtype=jnp.bfloat16),
        out_format.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format.Subchannel(block_size=hidden_size),
        ),
    )
    weights = jnp.ones((num_tokens, top_k), dtype=jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, "LaneStridedQuantSpec"):
      kernel.output_reduce_unpack(rows, weights)


if __name__ == "__main__":
  absltest.main()
