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
"""Unit tests for routing_gmm against the grouped matmul reference."""

import dataclasses

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.test.gmm import gmm_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()

_FP8_OUT_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn, quant=out_format.LaneStrided()
)


def _assert_close_to_max(
    actual: np.ndarray, expected: np.ndarray, tol: float
) -> None:
  """Asserts elementwise error is within `tol * max(|expected|, 1e-6)`."""
  atol = tol * max(float(np.abs(expected).max()), 1e-6)
  helper_assert.assert_close(actual, expected, rtol=0.0, atol=atol)


class RoutingGmmUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      case_spec=helper_cases.UNIT_CASES,
      tile_n=[None, 512],
  )
  def test_gather_gmm(self, case_spec: helper_cases.Case, tile_n: int | None):
    case = gmm_test_lib.GmmCase.make_case(case_spec, quant_w1=True)
    routing = case.routing
    kwargs = dict(
        gather=routing.gather, fuse_act="silu", **routing.kernel_kwargs
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.parameters("situ:4.0:none", "situ:4.0:25.0")
  def test_gather_gmm_situ(self, fuse_act: str):
    case = gmm_test_lib.GmmCase.make_case(helper_cases.BASIC_256)
    routing = case.routing
    kwargs = dict(
        gather=routing.gather, fuse_act=fuse_act, **routing.kernel_kwargs
    )
    actual = kernel.routing_gmm(case.x_compact, case.w1, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.product(
      case_spec=helper_cases.UNIT_CASES,
      tile_n=[None, 512],
  )
  def test_gmm_scatter(self, case_spec: helper_cases.Case, tile_n: int | None):
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    kwargs = dict(scatter=routing.scatter, **routing.kernel_kwargs)
    actual = kernel.routing_gmm(
        case.x_sorted_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_sorted_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=2e-2,
        atol=1e-2,
    )

  @parameterized.named_parameters(
      ("basic_256", helper_cases.BASIC_256, 0),
      ("top1_200", helper_cases.TOP1_200, 0),
      ("decode_16", helper_cases.DECODE_16, 0),
      ("decode_64_ep8", helper_cases.DECODE_64_EP8, 128),
  )
  def test_gmm_scatter_bias(
      self, case_spec: helper_cases.Case, group_offset: int
  ):
    # gmm_scatter has no activation (fuse_act).
    # We test whether the bias is fetched and added at all.
    case = gmm_test_lib.GmmCase.make_case(
        case_spec, has_bias=True, group_offset=group_offset
    )
    routing = case.routing
    kwargs = dict(scatter=routing.scatter, **routing.kernel_kwargs)
    actual = kernel.routing_gmm(
        case.x_sorted_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_sorted_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=2e-2,
        atol=1e-2,
    )

  @parameterized.product(
      case_spec=[
          helper_cases.BASIC_256,
          helper_cases.TOP1_200,
          helper_cases.DECODE_16,
      ],
      tile_n=[None, 512],
  )
  def test_gather_gmm_bias(
      self, case_spec: helper_cases.Case, tile_n: int | None
  ):
    # The test ensures the bias must be interleaved like the gate/up weight.
    case = gmm_test_lib.GmmCase.make_case(case_spec, has_bias=True)
    # At ×1 the bias is too small to detect a gate/up mix-up error.
    assert case.w1.bias is not None
    w1 = arg.SingleWeightWrapper.create(
        case.w1.weight, case.w1.scale, case.w1.bias * 10, fused_gate_up=True
    )
    routing = case.routing
    kwargs = dict(
        gather=routing.gather, fuse_act="silu", **routing.kernel_kwargs
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=2e-2,
        atol=1e-2,
    )

  @parameterized.product(
      case_spec=[helper_cases.TOP1_200, helper_cases.DECODE_16],
      fuse_up_and_down=[None, True, False],
  )
  def test_gather_gmm_gmm_scatter_bias(
      self, case_spec: helper_cases.Case, fuse_up_and_down: bool | None
  ):
    # Checks the w2 bias in both the fused kernel and the two-call fallback.
    case = gmm_test_lib.GmmCase.make_case(case_spec, has_bias=True)
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=2e-2,
        atol=1e-2,
    )

  @parameterized.product(case_spec=helper_cases.UNIT_CASES)
  def test_gmm_scatter_fp8(self, case_spec: helper_cases.Case):
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    kwargs = dict(scatter=routing.scatter, **routing.kernel_kwargs)
    actual = kernel.routing_gmm(
        case.x_sorted_compact,
        case.w1,
        out_format=_FP8_OUT_FORMAT,
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    ).data
    self.assertEqual(actual.dtype, jnp.float8_e4m3fn)
    expected = helper_reference.reference_routing_gmm(
        case.x_sorted_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    deq = np.asarray(gmm_test_lib.dequantize_rows(actual))[rows]
    expected = np.asarray(
        gmm_test_lib.to_large_layout(expected)[rows], np.float32
    )
    _assert_close_to_max(deq, expected, 2**-4)
    # Each lane's largest value lands on the fp8 max.
    payload, _ = gmm_test_lib.split_scaled_rows(actual)
    payload = np.asarray(payload, np.float32)[rows]
    lane_max = np.abs(payload.reshape(len(rows), -1, 128)).max(axis=1)
    np.testing.assert_array_equal(
        lane_max, float(jnp.finfo(jnp.float8_e4m3fn).max)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="top1_odd_num_gm_tile_n_512",
          case_spec=helper_cases.TOP1_200,
          tile_n=512,
          tile_m=80,
      ),
      dict(
          testcase_name="top1_even_num_gm_tile_n_1024",
          case_spec=helper_cases.TOP1_200,
          tile_n=1024,
          tile_m=64,
      ),
      dict(
          testcase_name="prefill_16e_tile_n_512",
          case_spec=helper_cases.PREFILL_16E,
          tile_n=512,
          tile_m=None,
      ),
  )
  def test_gmm_scatter_fp8_n_tiled(
      self,
      case_spec: helper_cases.Case,
      tile_n: int,
      tile_m: int | None,
  ):
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    out = kernel.routing_gmm(
        case.x_sorted_compact,
        case.w1,
        scatter=routing.scatter,
        out_format=_FP8_OUT_FORMAT,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n, tile_m=tile_m),
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    num_blocks = case.w1.spec.out_size // tile_n
    self.assertEqual(out.spec.dtype, jnp.float8_e4m3fn)
    self.assertEqual(
        out.spec.quant, spec.LaneStridedQuantSpec(block_col_size=tile_n)
    )
    self.assertEqual(out.spec.num_scale_chunks, num_blocks)
    expected = helper_reference.reference_routing_gmm(
        case.x_sorted_compact,
        case.w1,
        scatter=routing.scatter,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    deq = np.asarray(
        gmm_test_lib.dequantize_rows(out.data, num_blocks=num_blocks)
    )[rows]
    expected = np.asarray(
        gmm_test_lib.to_large_layout(expected)[rows], np.float32
    )
    _assert_close_to_max(deq, expected, 2**-4)
    # Each block's lane max lands on the fp8 max.
    payload, _ = gmm_test_lib.split_scaled_rows(out.data, num_blocks=num_blocks)
    payload = np.asarray(payload, np.float32)[rows]
    lane_max = np.abs(payload.reshape(len(rows), num_blocks, -1, 128)).max(
        axis=2
    )
    np.testing.assert_array_equal(
        lane_max, float(jnp.finfo(jnp.float8_e4m3fn).max)
    )

  def test_gmm_scatter_fp8_zero_row_has_zero_scale(self):
    # A zero row has a zero absmax, so its scales and payload are all 0.
    case = gmm_test_lib.GmmCase.make_case(helper_cases.TOP1_200)
    routing = case.routing
    zeros = 4
    actual = kernel.routing_gmm(
        helper_reference.reference_input_pack(case.x_sorted.at[:zeros].set(0)),
        case.w1,
        scatter=routing.scatter,
        out_format=_FP8_OUT_FORMAT,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    ).data
    rows = np.asarray(routing.scattered_rows[:zeros])
    _, scales = gmm_test_lib.split_scaled_rows(actual)
    np.testing.assert_array_equal(np.asarray(scales)[rows], 0.0)
    np.testing.assert_array_equal(
        np.asarray(gmm_test_lib.dequantize_rows(actual))[rows], 0
    )

  def test_gmm_scatter_fp8_large_values(self):
    # Outputs far above the fp8 max need scales above 1, so `1 / scale` is
    # below 1 and any error in it is a large relative error.
    case = gmm_test_lib.GmmCase.make_case(helper_cases.TOP1_200)
    routing = case.routing
    x_compact = helper_reference.reference_input_pack(case.x_sorted * 2**13)
    kwargs = dict(scatter=routing.scatter, **routing.kernel_kwargs)
    actual = kernel.routing_gmm(
        x_compact,
        case.w1,
        out_format=_FP8_OUT_FORMAT,
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    ).data
    expected = helper_reference.reference_routing_gmm(
        x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    expected = np.asarray(
        gmm_test_lib.to_large_layout(expected)[rows], np.float32
    )
    _, scales = gmm_test_lib.split_scaled_rows(actual)
    self.assertGreater(float(np.asarray(scales)[rows].min()), 1.0)
    deq = np.asarray(gmm_test_lib.dequantize_rows(actual))[rows]
    _assert_close_to_max(deq, expected, 2**-4)

  def test_gmm_scatter_fp8_topk_sum(self):
    case_spec = helper_cases.PREFILL_16E
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    num_tokens, topk = case_spec.num_tokens, routing.topk
    self.assertEqual(routing.row_end - routing.row_start, num_tokens * topk)
    kwargs = dict(scatter=routing.scatter, **routing.kernel_kwargs)
    # Output row `t * topk + k` is token t's k-th expert.
    expected = helper_reference.reference_routing_gmm(
        case.x_sorted_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    want = np.asarray(gmm_test_lib.to_large_layout(expected), np.float32)
    actual = kernel.routing_gmm(
        case.x_sorted_compact,
        case.w1,
        out_format=_FP8_OUT_FORMAT,
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    ).data
    got = np.asarray(gmm_test_lib.dequantize_rows(actual))
    want = want.reshape(num_tokens, topk, -1).sum(axis=1)
    got = got.reshape(num_tokens, topk, -1).sum(axis=1)
    err = np.abs(got - want)
    max_rel = float(err.max() / np.abs(want).max())
    mean_rel = float(err.mean() / np.abs(want).mean())
    logging.info("fp8 topk sum: max rel %.4f, mean rel %.4f", max_rel, mean_rel)
    _assert_close_to_max(got, want, 2**-4)

  @parameterized.product(
      case_spec=helper_cases.PREFILL_CASES,
      quant=[(True, True), (False, False), (True, False)],
      fuse_up_and_down=[None, True, False],
  )
  def test_gather_gmm_gmm_scatter(
      self,
      case_spec: helper_cases.Case,
      quant: tuple[bool, bool],
      fuse_up_and_down: bool | None,
  ):
    quant_w1, quant_w2 = quant
    if quant == (True, False) and fuse_up_and_down is not None:
      self.skipTest("Mixed precision is only checked with the default plan.")
    case = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=quant_w1, quant_w2=quant_w2
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=6e-2,
        atol=6e-2,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="w_lt_x",
          size_k=4096,
          size_n=2048,
          w_q_block_size=256,
          x_q_block_size=512,
      ),
      dict(
          testcase_name="w_eq_x",
          size_k=4096,
          size_n=2048,
          w_q_block_size=512,
          x_q_block_size=512,
      ),
      dict(
          testcase_name="w_gt_x",
          size_k=4096,
          size_n=2048,
          w_q_block_size=1024,
          x_q_block_size=512,
      ),
      # DeepSeek-V4 gate/up and down weights: hidden=7168, intermediate=2048.
      dict(
          testcase_name="dsv4_w1",
          size_k=7168,
          size_n=2 * 2048,
          w_q_block_size=512,
          x_q_block_size=512,
      ),
      dict(
          testcase_name="dsv4_w2",
          size_k=2048,
          size_n=7168,
          w_q_block_size=512,
          x_q_block_size=512,
      ),
      # Per-channel weights whose K is not a multiple of the x block size.
      dict(
          testcase_name="per_channel_k_not_multiple_of_x",
          size_k=768,
          size_n=2048,
          w_q_block_size=None,
          x_q_block_size=512,
      ),
  )
  def test_sub_channel_numerics(
      self,
      size_k: int,
      size_n: int,
      w_q_block_size: int | None,
      x_q_block_size: int,
  ):
    # size_n is the fused gate/up width, i.e. 2 * intermediate_size.
    shape = helper_shapes.MoEShape(
        "sub_channel",
        num_experts=8,
        top_k=2,
        hidden_size=size_k,
        intermediate_size=size_n // 2,
        w_quant_block_size=w_q_block_size,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("sub_channel_256", shape, 256), quant_w1=True
    )
    routing = case.routing
    kwargs = dict(
        gather=routing.gather, fuse_act="silu", **routing.kernel_kwargs
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(x_quant_block_size=x_q_block_size),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.product(
      w_q_block_size=[256, 1024],
      fuse_up_and_down=[None, True, False],
  )
  def test_sub_channel_gather_gmm_gmm_scatter(
      self, w_q_block_size: int, fuse_up_and_down: bool | None
  ):
    # Covers sub-channel scales on both w1 (K=hidden) and w2 (K=intermediate).
    case_spec = helper_cases.PREFILL_8K
    shape = dataclasses.replace(
        case_spec.shape, w_quant_block_size=w_q_block_size
    )
    case = gmm_test_lib.GmmCase.make_case(
        dataclasses.replace(case_spec, shape=shape),
        quant_w1=True,
        quant_w2=True,
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            x_quant_block_size=512, fuse_up_and_down=fuse_up_and_down
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=6e-2,
        atol=6e-2,
    )

  @parameterized.named_parameters(
      dict(testcase_name="no_quant", tile_k2=512),
      dict(testcase_name="quant", tile_k2=512, quant=True),
      dict(
          testcase_name="quant_block_256",
          tile_k2=512,
          quant=True,
          w_q_block_size=256,
      ),
      dict(
          testcase_name="quant_fp8_out", tile_k2=512, quant=True, fp8_out=True
      ),
      # 4 k2 slices, so the middle (neither first nor last) slices run too.
      dict(
          testcase_name="quant_fp8_out_4_slices",
          tile_k2=256,
          quant=True,
          fp8_out=True,
      ),
      # Each k2 slice must add its own columns of the w1 bias.
      dict(testcase_name="bias_4_slices", tile_k2=256, has_bias=True),
      # x stays unquantized, so each k2 slice must apply its own w scales.
      dict(
          testcase_name="weight_only_4_slices",
          tile_k2=256,
          quant=True,
          weight_only=True,
      ),
      dict(
          testcase_name="weight_only_block_128_4_slices",
          tile_k2=256,
          quant=True,
          w_q_block_size=128,
          weight_only=True,
      ),
  )
  def test_fused_split_k2_gather_gmm_gmm_scatter(
      self,
      tile_k2: int,
      quant: bool = False,
      w_q_block_size: int | None = None,
      fp8_out: bool = False,
      has_bias: bool = False,
      weight_only: bool = False,
  ):
    """Forces the fused kernel to slice the intermediate (k2) dim."""
    case_spec = helper_cases.PREFILL_8K
    size_k2 = case_spec.shape.intermediate_size
    self.assertLess(tile_k2, size_k2, "tile_k2 must slice the k2 dim.")
    case_spec = dataclasses.replace(
        case_spec,
        shape=dataclasses.replace(
            case_spec.shape, w_quant_block_size=w_q_block_size
        ),
    )
    case = gmm_test_lib.GmmCase.make_case(
        case_spec,
        quant_w1=quant,
        quant_w2=quant,
        has_bias=has_bias,
        weight_only=weight_only,
    )
    w1 = case.w1
    if has_bias:
      # At ×1 the bias is too small to detect a slice mix-up.
      assert w1.bias is not None
      w1 = arg.SingleWeightWrapper.create(
          w1.weight, w1.scale, w1.bias * 10, fused_gate_up=True
      )
    routing = case.routing
    # Matching x's dtype keeps x unquantized. Otherwise, keep the dynamic
    # quantization blocks of the intermediate within a k2 slice, so the sliced
    # and unsliced kernels quantize identically.
    x_quant = quant and not weight_only
    plan_kwargs = dict(
        fuse_up_and_down=True,
        matmul_dtype=case.x.dtype if weight_only else None,
        x_quant_block_size=min(512, tile_k2) if x_quant else None,
    )
    ref_kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    kwargs = dict(
        out_format=_FP8_OUT_FORMAT if fp8_out else None,
        **ref_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_k2=tile_k2, **plan_kwargs),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    # Against the reference.
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, w1, **ref_kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    if fp8_out:
      self.assertEqual(actual.data.dtype, jnp.float8_e4m3fn)
      deq = np.asarray(gmm_test_lib.dequantize_rows(actual.data))[rows]
      expected = np.asarray(
          gmm_test_lib.to_large_layout(expected)[rows], np.float32
      )
      _assert_close_to_max(deq, expected, 2**-3)
    else:
      actual = gmm_test_lib.to_large_layout(actual)[rows]
      expected = gmm_test_lib.to_large_layout(expected)[rows]
      # The ×10 bias widens the output range, so allow a bit more rounding.
      atol = 8e-2 if has_bias else 6e-2
      helper_assert.assert_close(actual, expected, rtol=6e-2, atol=atol)
    # Benchmark and capture an XProf trace (with Percale link) of the kernel.
    timed = helper_util.Timed.create(
        kernel.routing_gmm,
        case.x_compact,
        w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_k2=tile_k2, **plan_kwargs),
        **kwargs,
    )
    logging.info(
        "%s tile_k2=%d: %.1f us %s",
        self._testMethodName,
        tile_k2,
        timed.latency_us(),
        timed.trace(),
    )

  @parameterized.product(
      fuse_up_and_down=[None, False],
      w_dtype=[jnp.float4_e2m1fn, jnp.int4],
  )
  def test_w4a8(
      self,
      fuse_up_and_down: bool | None,
      w_dtype: jax.typing.DTypeLike,
  ):
    # We pass bf16 activations to the kernel. The kernel sees that matmul_dtype
    # != x.dtype and quantizes the activations to matmul_dtype dynamically.
    shape = helper_shapes.MoEShape(
        "dsv4_w4",
        num_experts=8,
        top_k=2,
        hidden_size=7168,
        intermediate_size=2048,
        w_dtype=jnp.dtype(w_dtype),
        w_quant_block_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("dsv4_w4_256", shape, 256)
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=1.5e-1,
        atol=1.5e-1,
    )

  @parameterized.product(
      w_dtype=[jnp.float4_e2m1fn, jnp.int4],
      case_cfg=[
          # tp=2 pads 640->384/shard -> derives 384 (1 block).
          (640, helper_cases.MoESharding(tp=2), 1),
          # Unsharded 768 -> gcd(768, 512)=256 -> derives 256 (3 blocks).
          (768, helper_cases.MoESharding(), 3),
      ],
  )
  def test_w4a8_resolved_w2_block_size(
      self,
      w_dtype: jax.typing.DTypeLike,
      case_cfg: tuple[int, helper_cases.MoESharding, int],
  ):
    """Checks `routing_gmm` when `w2` derives its quantization block size."""
    intermediate_size, sharding, expected_w2_blocks = case_cfg
    shape = helper_shapes.MoEShape(
        "w4a8_resolved_w2",
        num_experts=8,
        top_k=2,
        hidden_size=2048,
        intermediate_size=intermediate_size,
        w_dtype=jnp.dtype(w_dtype),
        w_quant_block_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("w4a8_resolved_w2_256", shape, 256, sharding),
    )
    self.assertIsNotNone(case.w2.scale)
    self.assertEqual(case.w2.scale.shape[1], expected_w2_blocks)
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    np.testing.assert_allclose(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=1.5e-1,
        atol=1.5e-1,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="fp4_fused",
          carrier_dtype=jnp.float4_e2m1fn,
          fuse_up_and_down=None,
      ),
      dict(
          testcase_name="fp4_unfused",
          carrier_dtype=jnp.float4_e2m1fn,
          fuse_up_and_down=False,
      ),
      dict(
          testcase_name="int8_fused",
          carrier_dtype=jnp.int8,
          fuse_up_and_down=None,
      ),
  )
  def test_carrier_weight_bitcast(
      self,
      carrier_dtype: jax.typing.DTypeLike,
      fuse_up_and_down: bool | None,
  ):
    def _pack_carrier(w: jax.Array) -> jax.Array:
      packing = jax.dtypes.itemsize_bits(carrier_dtype) // (
          jax.dtypes.itemsize_bits(w.dtype)
      )
      if packing > 1:
        w = w.reshape(w.shape[0], w.shape[1] // packing, packing, w.shape[2])
        w = w.swapaxes(-1, -2)
      return jax.lax.bitcast_convert_type(w, carrier_dtype)

    shape = helper_shapes.MoEShape(
        "bitcast_int4",
        num_experts=8,
        top_k=2,
        hidden_size=2560,
        intermediate_size=1024,
        w_dtype=jnp.dtype(jnp.int4),
        w_quant_block_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("bitcast_int4_64", shape, 64)
    )
    assert case.w2 is not None
    w1_carrier = arg.SingleWeightWrapper.create(
        _pack_carrier(case.w1.weight),
        case.w1.scale,
        case.w1.bias,
        fused_gate_up=True,
        logical_weight_dtype=jnp.int4,
    )
    w2_carrier = arg.SingleWeightWrapper.create(
        _pack_carrier(case.w2.weight),
        case.w2.scale,
        case.w2.bias,
        logical_weight_dtype=jnp.int4,
    )
    routing = case.routing
    plan = gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down)
    actual = kernel.routing_gmm(
        case.x_compact,
        w1_carrier,
        w2=w2_carrier,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        custom_plan=plan,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        custom_plan=plan,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    np.testing.assert_array_equal(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  @parameterized.product(fuse_up_and_down=[None, False])
  def test_w8a8_int8(self, fuse_up_and_down: bool | None):
    # Setting matmul_dtype=int8 explicitly tests dynamic int8 activation
    # quantization and int32 accumulation across TPU generations.
    shape = helper_shapes.MoEShape(
        "int8",
        num_experts=8,
        top_k=2,
        hidden_size=7168,
        intermediate_size=2048,
        w_dtype=jnp.dtype(jnp.int8),
        w_quant_block_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("int8_256", shape, 256)
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=fuse_up_and_down,
            matmul_dtype=jnp.int8,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=1e-1,
        atol=1e-1,
    )

  @parameterized.product(
      w_dtype=[jnp.float8_e4m3fn, jnp.int8, jnp.float4_e2m1fn],
      # None is per-channel; 128 is below the MXU column size.
      w_q_block_size=[None, 128, 512],
      fuse_up_and_down=[None, False],
  )
  def test_weight_only_quant(
      self,
      w_dtype: jnp.dtype,
      w_q_block_size: int | None,
      fuse_up_and_down: bool | None,
  ):
    # Setting matmul_dtype to x's dtype keeps x unquantized, so only the
    # weights are quantized and their scales must be applied per block.
    shape = helper_shapes.MoEShape(
        "weight_only",
        num_experts=8,
        top_k=2,
        hidden_size=2048,
        intermediate_size=1024,
        w_dtype=jnp.dtype(w_dtype),
        w_quant_block_size=w_q_block_size,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("weight_only_256", shape, num_tokens=256),
        weight_only=True,
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            matmul_dtype=case.x.dtype, fuse_up_and_down=fuse_up_and_down
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.named_parameters(
      dict(testcase_name="fused", fuse_up_and_down=True),
      dict(testcase_name="unfused", fuse_up_and_down=False),
  )
  def test_bf16_scale(self, fuse_up_and_down: bool):
    shape = helper_shapes.MoEShape(
        "bf16_scale",
        num_experts=8,
        top_k=2,
        hidden_size=2048,
        intermediate_size=1024,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_quant_block_size=128,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("bf16_scale_256", shape, num_tokens=256),
        weight_only=True,
    )

    def bf16_scale(
        w: arg.SingleWeightWrapper[jax.Array], fused_gate_up: bool
    ) -> arg.SingleWeightWrapper[jax.Array]:
      # [g, num_blocks, 1, n] f32 -> [g, num_blocks // 2, 2, n] bf16.
      assert w.scale is not None
      g, num_blocks, _, n = w.scale.shape
      scale = w.scale.astype(jnp.bfloat16).reshape(g, num_blocks // 2, 2, n)
      return arg.SingleWeightWrapper.create(
          w.weight, scale, fused_gate_up=fused_gate_up
      )

    case = dataclasses.replace(
        case, w1=bf16_scale(case.w1, True), w2=bf16_scale(case.w2, False)
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            matmul_dtype=case.x.dtype, fuse_up_and_down=fuse_up_and_down
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  def _nvfp4_case(self) -> gmm_test_lib.GmmCase:
    """Returns a case with NVFP4 w1 and w2 and per-channel global scales."""
    shape = helper_shapes.MoEShape(
        "nvfp4",
        num_experts=8,
        top_k=2,
        hidden_size=2048,
        intermediate_size=1024,
    )
    case_spec = helper_cases.Case("nvfp4_256", shape, num_tokens=256)
    helper_util.check_gmm_supported(
        case_spec, w_dtype=jnp.float4_e2m1fn, weight_only=True
    )
    case = gmm_test_lib.GmmCase.make_case(case_spec)

    def nvfp4(
        w: arg.SingleWeightWrapper[jax.Array], fused_gate_up: bool
    ) -> arg.SingleWeightWrapper[jax.Array]:
      q, scale, global_scale = helper_inputs.nvfp4_quantize(w.weight)
      return arg.SingleWeightWrapper.create(
          q, scale, global_scale=global_scale, fused_gate_up=fused_gate_up
      )

    return dataclasses.replace(
        case, w1=nvfp4(case.w1, True), w2=nvfp4(case.w2, False)
    )

  @parameterized.named_parameters(
      # One N tile over the whole output: gate and up weights are fetched
      # together.
      dict(testcase_name="contiguous_gate_up", tile_n=1024),
      # Four N tiles: gate and up weights are fetched as separate tiles.
      dict(testcase_name="split_gate_up", tile_n=256),
  )
  def test_nvfp4_e4m3_scale_gather_gmm(self, tile_n: int):
    case = self._nvfp4_case()
    routing = case.routing
    kwargs = dict(
        gather=routing.gather, fuse_act="silu", **routing.kernel_kwargs
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.named_parameters(
      # Fused with the whole k2 dim in one slice.
      dict(testcase_name="fused", fuse_up_and_down=True, tile_k2=1024),
      # Two separate gmm calls; k2 is not tiled.
      dict(testcase_name="unfused", fuse_up_and_down=False, tile_k2=None),
      # Two k2 slices of 32 block scale rows each.
      dict(testcase_name="split_k2", fuse_up_and_down=True, tile_k2=512),
  )
  def test_nvfp4_e4m3_scale_gather_gmm_gmm_scatter(
      self, fuse_up_and_down: bool, tile_k2: int | None
  ):
    case = self._nvfp4_case()
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=fuse_up_and_down, tile_k2=tile_k2
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.product(
      case_spec=(
          helper_cases.DECODE_1,
          helper_cases.DECODE_16,
          helper_cases.QWEN_38_FLASH_NEXT_8,
      ),
      out_dtype=[None, jnp.float8_e4m3fn],
  )
  def test_decode_gather_gmm_gmm_scatter(
      self,
      case_spec: helper_cases.Case,
      out_dtype: jax.typing.DTypeLike | None,
  ):
    case = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=True, quant_w2=True
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        out_format=None if out_dtype is None else _FP8_OUT_FORMAT,
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    expected_large = gmm_test_lib.to_large_layout(expected)[rows]
    if out_dtype is None:
      helper_assert.assert_close(
          gmm_test_lib.to_large_layout(actual)[rows],
          expected_large,
          rtol=6e-2,
          atol=6e-2,
      )
    else:
      deq = np.asarray(
          gmm_test_lib.dequantize_rows(
              actual.data, col_size=actual.spec.col_size
          )
      )[rows]
      _assert_close_to_max(deq, np.asarray(expected_large, np.float32), 2**-3)

  @parameterized.parameters(
      gmm_plan.RoutingGmmPlan(tile_m=4),
      gmm_plan.RoutingGmmPlan(tile_m=16, bucket_base=4),
  )
  def test_misaligned_tile_m_or_bucket_base_raises(
      self, custom_plan: gmm_plan.RoutingGmmPlan
  ):
    case = gmm_test_lib.GmmCase.make_case(helper_cases.DECODE_16)
    with self.assertRaisesRegex(ValueError, "must be multiples of"):
      kernel.routing_gmm(
          case.x_compact,
          case.w1,
          gather=case.routing.gather,
          fuse_act="silu",
          custom_plan=custom_plan,
          **case.routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  def test_fuse_up_and_down_without_w2_raises(self):
    case = gmm_test_lib.GmmCase.make_case(helper_cases.DECODE_16)
    with self.assertRaisesRegex(ValueError, "fuse_up_and_down"):
      kernel.routing_gmm(
          case.x_compact,
          case.w1,
          gather=case.routing.gather,
          fuse_act="silu",
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
          **case.routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  def test_tile_k2_without_fusion_raises(self):
    case = gmm_test_lib.GmmCase.make_case(helper_cases.DECODE_16)
    with self.assertRaisesRegex(ValueError, "tile_k2"):
      kernel.routing_gmm(
          case.x_compact,
          case.w1,
          gather=case.routing.gather,
          fuse_act="silu",
          custom_plan=gmm_plan.RoutingGmmPlan(tile_k2=512),
          **case.routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
    with self.assertRaisesRegex(ValueError, "tile_k2"):
      kernel.routing_gmm(
          case.x_compact,
          case.w1,
          w2=case.w2,
          gather=case.routing.gather,
          scatter=case.routing.scatter,
          fuse_act="silu",
          custom_plan=gmm_plan.RoutingGmmPlan(
              tile_k2=512, fuse_up_and_down=False
          ),
          **case.routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  @parameterized.named_parameters(
      ("live_group_walk", gmm_plan.RoutingGmmPlan(live_group_walk=True)),
      ("sorted_walk", gmm_plan.RoutingGmmPlan(live_group_walk=False)),
  )
  def test_metadata_plan_matches_default(
      self, custom_plan: gmm_plan.RoutingGmmPlan
  ):
    # The walks themselves are checked in gmm_metadata_unit_test. This checks
    # that the kernel plumbs row_group and the plan through to the same output.
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_64_EP8, group_offset=128
    )
    calls = (
        (case.x_compact, dict(gather=case.routing.gather, fuse_act="silu")),
        (case.x_sorted_compact, dict(scatter=case.routing.scatter)),
    )
    rows = (case.routing.sorted_rows, case.routing.scattered_rows)
    for (x, kwargs), written in zip(calls, rows, strict=True):
      # Pass a 0-D uint32 group_offset to exercise scalar/dtype normalization.
      kwargs = (
          kwargs
          | case.routing.kernel_kwargs
          | dict(group_offset=jnp.uint32(case.routing.group_offset))
      )
      expected = kernel.routing_gmm(x, case.w1, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      actual = kernel.routing_gmm(x, case.w1, custom_plan=custom_plan, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      helper_assert.assert_bit_exact(
          gmm_test_lib.to_large_layout(actual)[written],
          gmm_test_lib.to_large_layout(expected)[written],
      )

  @parameterized.parameters(True, False)
  def test_gather_gmm_gmm_scatter_fp8(self, fuse_up_and_down: bool):
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_16, quant_w1=True, quant_w2=True
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        out_format=_FP8_OUT_FORMAT,
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.data.dtype, jnp.float8_e4m3fn)
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    deq = np.asarray(
        gmm_test_lib.dequantize_rows(actual.data, col_size=actual.spec.col_size)
    )[rows]
    expected = np.asarray(
        gmm_test_lib.to_large_layout(expected)[rows], np.float32
    )
    _assert_close_to_max(deq, expected, 2**-3)

  @parameterized.parameters(None, 256)
  def test_decode_mixed_precision_w2_matches_reference(
      self, w_q_block_size: int | None
  ) -> None:
    case_spec = helper_cases.DECODE_16
    if w_q_block_size is not None:
      shape = dataclasses.replace(
          case_spec.shape,
          hidden_size=512,
          w_quant_block_size=w_q_block_size,
      )
      case_spec = dataclasses.replace(case_spec, shape=shape)
    case = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=True, quant_w2=True
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    mixed_w2 = kernel.routing_gmm(case.x_compact, case.w1, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    quant_w2 = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float8_e4m3fn),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(mixed_w2)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(mixed_w2)[rows],
        gmm_test_lib.to_large_layout(quant_w2)[rows],
        rtol=6e-2,
        atol=6e-2,
    )

  @parameterized.parameters((False, True), (True, False))
  def test_contiguous_fused_w_matches_split_tiles(
      self, quant_w1: bool, has_bias: bool
  ) -> None:
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_16, quant_w1=quant_w1, has_bias=has_bias
    )
    routing = case.routing
    contiguous = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        gather=routing.gather,
        fuse_act="silu",
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=None),
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    split = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        gather=routing.gather,
        fuse_act="silu",
        # Two N tiles, so the gate/up halves are fetched as separate tiles.
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=256),
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(contiguous)[rows],
        gmm_test_lib.to_large_layout(split)[rows],
    )

  @parameterized.product(
      case_spec=(helper_cases.DECODE_1, helper_cases.BASIC_256),
      tile_n=[None, 512],
  )
  def test_smem_indices_matches_buffered_indices(
      self, case_spec: helper_cases.Case, tile_n: int | None
  ):
    # DECODE_1 has 10 routed rows across tile_m=8 tiles, exercising dead-row
    # index clamping on unpadded SMEM index tables as well as num_n > 1.
    case = gmm_test_lib.GmmCase.make_case(case_spec, quant_w1=True)
    routing = case.routing
    calls = (
        (
            case.x_compact,
            dict(gather=routing.gather, fuse_act="silu"),
            routing.sorted_rows,
        ),
        (
            case.x_sorted_compact,
            dict(scatter=routing.scatter),
            routing.scattered_rows,
        ),
    )
    for x, kwargs, written in calls:
      kwargs = kwargs | routing.kernel_kwargs
      expected = kernel.routing_gmm(
          x,
          case.w1,
          custom_plan=gmm_plan.RoutingGmmPlan(
              tile_n=tile_n, smem_indices=False
          ),
          **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      actual = kernel.routing_gmm(
          x,
          case.w1,
          custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n, smem_indices=True),
          **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      helper_assert.assert_bit_exact(
          gmm_test_lib.to_large_layout(actual)[written],
          gmm_test_lib.to_large_layout(expected)[written],
      )

  def test_smem_indices_unfused_two_projection_matches_buffered(self):
    # Both unfused stages are routed: gate/up gathers and down scatters.
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_16, quant_w1=True, quant_w2=True
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    expected = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=False, smem_indices=False
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=False, smem_indices=True
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
    )

  def test_unfused_default_plan_with_unrouted_down_stage(self):
    # Mixed w1/w2 quantization keeps the default plan unfused, and without
    # scatter the down stage is unrouted while custom_plan stays None.
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_16, quant_w1=True, quant_w2=False
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual = kernel.routing_gmm(case.x_compact, case.w1, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    expected = helper_reference.reference_routing_gmm(
        case.x_compact, case.w1, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=6e-2,
        atol=6e-2,
    )

  @parameterized.parameters(
      (1, False, None),
      (1, True, None),
      (9, False, 256),
      (9, True, None),
      (16, False, None),
      (16, True, 256),
  )
  def test_prefetched_x_matches_streaming(
      self, num_tokens: int, quant_w1: bool, tile_n: int | None
  ) -> None:
    shape = helper_shapes.MoEShape(
        "prefetched_x",
        num_experts=16,
        top_k=4,
        hidden_size=1024,
        intermediate_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case(f"prefetched_{num_tokens}", shape, num_tokens),
        quant_w1=quant_w1,
    )
    routing = case.routing
    kwargs = dict(
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    streaming = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n, prefetched_x=False),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    prefetched = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n, prefetched_x=True),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    actual = np.asarray(gmm_test_lib.to_large_layout(prefetched)[rows])
    expected = np.asarray(gmm_test_lib.to_large_layout(streaming)[rows])
    self.assertNotEmpty(rows)
    self.assertGreater(np.count_nonzero(actual), 0)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.product(
      num_tokens=[1, 16],
      x_quant_block_size=[256, 1024],
  )
  def test_prefetched_x_fp8_matmul_matches_streaming(
      self, num_tokens: int, x_quant_block_size: int
  ) -> None:
    shape = helper_shapes.MoEShape(
        "prefetched_x_fp8",
        num_experts=16,
        top_k=4,
        hidden_size=1024,
        intermediate_size=512,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case(f"prefetched_fp8_{num_tokens}", shape, num_tokens),
        quant_w1=True,
    )
    routing = case.routing
    plan_kwargs = dict(
        matmul_dtype=jnp.float8_e4m3fn, x_quant_block_size=x_quant_block_size
    )
    kwargs = dict(
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    streaming = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=False, **plan_kwargs),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    prefetched = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=True, **plan_kwargs),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.sorted_rows
    actual = np.asarray(gmm_test_lib.to_large_layout(prefetched)[rows])
    expected = np.asarray(gmm_test_lib.to_large_layout(streaming)[rows])
    self.assertNotEmpty(rows)
    self.assertGreater(np.count_nonzero(actual), 0)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.parameters(True, False)
  def test_prefetched_x_two_projection_matches_streaming(
      self, fuse_up_and_down: bool
  ) -> None:
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.DECODE_16, quant_w1=True, quant_w2=True
    )
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    streaming = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=fuse_up_and_down, prefetched_x=False
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    prefetched = kernel.routing_gmm(
        case.x_compact,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=fuse_up_and_down, prefetched_x=True
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = np.asarray(routing.scattered_rows)
    actual = np.asarray(gmm_test_lib.to_large_layout(prefetched)[rows])
    expected = np.asarray(gmm_test_lib.to_large_layout(streaming)[rows])
    self.assertNotEmpty(rows)
    self.assertGreater(np.count_nonzero(actual), 0)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.parameters(True, False)
  def test_prefetched_x_empty_local_shard(self, live_group_walk: bool) -> None:
    # Shard at group_offset=4 owns experts 4..7, which are skipped so
    # num_gm == 0 before the active shard (group_offset=0, owning all 16
    # routed rows) executes.
    shape = helper_shapes.MoEShape(
        "empty_ep",
        num_experts=8,
        top_k=2,
        hidden_size=1024,
        intermediate_size=512,
    )
    case_spec = helper_cases.Case(
        "empty_ep_8", shape, 8, sharding=helper_cases.MoESharding(ep=2)
    )
    empty_shard = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=True, group_offset=4, num_skipped=4
    )
    active_shard = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=True, group_offset=0, num_skipped=4
    )
    streaming_plan = gmm_plan.RoutingGmmPlan(
        prefetched_x=False, live_group_walk=live_group_walk
    )
    prefetched_plan = gmm_plan.RoutingGmmPlan(
        prefetched_x=True, live_group_walk=live_group_walk
    )
    empty_kwargs = dict(
        gather=empty_shard.routing.gather,
        scatter=empty_shard.routing.scatter,
        fuse_act="silu",
        **empty_shard.routing.kernel_kwargs,
    )
    active_kwargs = dict(
        gather=active_shard.routing.gather,
        scatter=active_shard.routing.scatter,
        fuse_act="silu",
        **active_shard.routing.kernel_kwargs,
    )

    empty_streaming = kernel.routing_gmm(
        empty_shard.x_compact,
        empty_shard.w1,
        custom_plan=streaming_plan,
        **empty_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    empty_prefetched = kernel.routing_gmm(
        empty_shard.x_compact,
        empty_shard.w1,
        custom_plan=prefetched_plan,
        **empty_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    jax.block_until_ready(empty_prefetched.data)
    streaming = kernel.routing_gmm(
        active_shard.x_compact,
        active_shard.w1,
        custom_plan=streaming_plan,
        **active_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    prefetched = kernel.routing_gmm(
        active_shard.x_compact,
        active_shard.w1,
        custom_plan=prefetched_plan,
        **active_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )

    empty_rows = np.asarray(empty_shard.routing.scattered_rows)
    self.assertEmpty(empty_rows)
    self.assertEqual(empty_prefetched.spec, empty_streaming.spec)
    helper_assert.assert_bit_exact(
        gmm_test_lib.to_large_layout(empty_prefetched)[empty_rows],
        gmm_test_lib.to_large_layout(empty_streaming)[empty_rows],
    )
    rows = np.asarray(active_shard.routing.scattered_rows)
    actual = np.asarray(gmm_test_lib.to_large_layout(prefetched)[rows])
    expected = np.asarray(gmm_test_lib.to_large_layout(streaming)[rows])
    self.assertNotEmpty(rows)
    self.assertGreater(np.count_nonzero(actual), 0)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="streaming_single",
          num_tokens=128,
          with_w2=False,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
      ),
      dict(
          testcase_name="direct_single",
          num_tokens=64,
          with_w2=False,
          fuse_up_and_down=False,
          routed=False,
          prefetched_x=False,
      ),
      dict(
          testcase_name="prefetched_fused_decode",
          num_tokens=8,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=True,
      ),
      dict(
          testcase_name="streaming_fused_prefill",
          num_tokens=128,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=False,
      ),
      dict(
          testcase_name="streaming_unfused",
          num_tokens=64,
          with_w2=True,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
          x_quant_block_size=512,
      ),
      dict(
          testcase_name="streaming_single_int8",
          num_tokens=128,
          with_w2=False,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
          x_dtype=jnp.int8,
      ),
  )
  def test_per_row_prequantized_x_matches_dynamic_quant(
      self,
      num_tokens: int,
      with_w2: bool,
      fuse_up_and_down: bool,
      routed: bool,
      prefetched_x: bool,
      x_quant_block_size: int | None = None,
      x_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
  ) -> None:
    hidden_size = 1024
    x_dtype = jnp.dtype(x_dtype)
    shape = helper_shapes.MoEShape(
        "prequant_x",
        num_experts=16,
        top_k=4,
        hidden_size=hidden_size,
        intermediate_size=512,
        w_dtype=x_dtype,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case(f"prequant_{num_tokens}", shape, num_tokens),
        quant_w1=True,
        quant_w2=with_w2,
    )
    routing = case.routing
    x_raw = case.x if routed else case.x_sorted
    x_prequant = helper_reference.reference_input_pack(
        x_raw,
        out_format.ActivationFormat(
            dtype=x_dtype,
            quant=out_format.Subchannel(block_size=hidden_size),
        ),
    )
    x_bf16 = case.x_compact if routed else case.x_sorted_compact
    kwargs = dict(
        w2=case.w2 if with_w2 else None,
        gather=routing.gather if routed else None,
        scatter=routing.scatter if routed else None,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    actual_out = kernel.routing_gmm(
        x_prequant,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            prefetched_x=prefetched_x,
            x_quant_block_size=x_quant_block_size,
            fuse_up_and_down=fuse_up_and_down if with_w2 else None,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    # Dynamic quantization with one block per row quantizes `x` the same way.
    expected_out = kernel.routing_gmm(
        x_bf16,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            matmul_dtype=(
                x_dtype if jnp.issubdtype(x_dtype, jnp.integer) else None
            ),
            prefetched_x=prefetched_x,
            x_quant_block_size=hidden_size,
            fuse_up_and_down=fuse_up_and_down if with_w2 else None,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = (
        np.asarray(routing.scattered_rows)
        if routed
        else slice(routing.row_start, routing.row_end)
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(actual_out)[rows])
    expected = np.asarray(gmm_test_lib.to_large_layout(expected_out)[rows])
    self.assertGreater(np.count_nonzero(actual), 0)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="streaming_fused_prefill",
          num_tokens=128,
          hidden_size=4096,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=False,
          w_q_block_size=512,
      ),
      dict(
          testcase_name="prefetched_fused_decode",
          num_tokens=8,
          hidden_size=4096,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=True,
          w_q_block_size=None,
      ),
      dict(
          testcase_name="streaming_fused_fp8_out",
          num_tokens=128,
          hidden_size=2048,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=False,
          w_q_block_size=512,
          fp8_out=True,
      ),
      dict(
          testcase_name="streaming_fused_fp4_w",
          num_tokens=64,
          hidden_size=3072,
          with_w2=True,
          fuse_up_and_down=True,
          routed=True,
          prefetched_x=False,
          w_dtype=jnp.float4_e2m1fn,
          w_q_block_size=512,
          has_bias=True,
      ),
      dict(
          testcase_name="streaming_unfused_w_lt_x",
          num_tokens=64,
          hidden_size=2048,
          with_w2=True,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
          w_q_block_size=256,
      ),
      dict(
          testcase_name="streaming_single_w_gt_x",
          num_tokens=64,
          hidden_size=2048,
          with_w2=False,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
          w_q_block_size=1024,
      ),
      dict(
          testcase_name="direct_single",
          num_tokens=64,
          hidden_size=2048,
          with_w2=False,
          fuse_up_and_down=False,
          routed=False,
          prefetched_x=False,
          w_q_block_size=512,
      ),
      dict(
          testcase_name="streaming_single_int8",
          num_tokens=128,
          hidden_size=2048,
          with_w2=False,
          fuse_up_and_down=False,
          routed=True,
          prefetched_x=False,
          x_dtype=jnp.int8,
          w_dtype=jnp.int8,
          w_q_block_size=512,
      ),
  )
  def test_subchannel_prequantized_x_matches_dynamic_quant(
      self,
      num_tokens: int,
      hidden_size: int,
      with_w2: bool,
      fuse_up_and_down: bool,
      routed: bool,
      prefetched_x: bool,
      w_q_block_size: int | None = None,
      x_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
      w_dtype: jax.typing.DTypeLike | None = None,
      has_bias: bool = False,
      fp8_out: bool = False,
  ) -> None:
    block_size = 512
    x_dtype = jnp.dtype(x_dtype)
    eff_w_dtype = x_dtype if w_dtype is None else jnp.dtype(w_dtype)
    shape = helper_shapes.MoEShape(
        "prequant_subchannel_x",
        num_experts=16,
        top_k=4,
        hidden_size=hidden_size,
        intermediate_size=max(512, w_q_block_size or 512),
        w_dtype=eff_w_dtype,
        w_quant_block_size=w_q_block_size,
        has_bias=has_bias,
    )
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case(f"prequant_sc_{num_tokens}", shape, num_tokens),
        quant_w1=True,
        quant_w2=with_w2,
        has_bias=has_bias,
    )
    routing = case.routing
    # Scale each 512-column block by a distinct factor so lane mix-ups fail.
    num_blocks = hidden_size // block_size
    block_gains = jnp.asarray(
        [2.0 ** ((b % 5) - 2) for b in range(num_blocks)], dtype=case.x.dtype
    )
    x_raw = case.x if routed else case.x_sorted
    x_raw = (
        x_raw.reshape(-1, num_blocks, block_size) * block_gains[None, :, None]
    ).reshape(x_raw.shape)
    x_prequant = helper_reference.reference_input_pack(
        x_raw,
        out_format.ActivationFormat(
            dtype=x_dtype,
            quant=out_format.Subchannel(block_size=block_size),
        ),
    )
    x_bf16 = helper_reference.reference_input_pack(x_raw)
    ref_kwargs = dict(
        w2=case.w2 if with_w2 else None,
        gather=routing.gather if routed else None,
        scatter=routing.scatter if routed else None,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    kwargs = dict(
        out_format=_FP8_OUT_FORMAT if fp8_out else None,
        **ref_kwargs,
    )
    actual_out = kernel.routing_gmm(
        x_prequant,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            prefetched_x=prefetched_x,
            fuse_up_and_down=fuse_up_and_down if with_w2 else None,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    # Dynamic quantization with block_size=512 quantizes `x` the same way.
    expected_out = kernel.routing_gmm(
        x_bf16,
        case.w1,
        custom_plan=gmm_plan.RoutingGmmPlan(
            matmul_dtype=(
                x_dtype if jnp.issubdtype(x_dtype, jnp.integer) else None
            ),
            prefetched_x=prefetched_x,
            x_quant_block_size=block_size,
            fuse_up_and_down=fuse_up_and_down if with_w2 else None,
        ),
        **kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref_out = helper_reference.reference_routing_gmm(
        x_bf16, case.w1, **ref_kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = (
        np.asarray(routing.scattered_rows)
        if routed
        else slice(routing.row_start, routing.row_end)
    )
    # Check if baseline and test kernel is bitexact.
    if fp8_out:
      self.assertEqual(actual_out.data.dtype, jnp.float8_e4m3fn)
      helper_assert.assert_bit_exact(
          np.asarray(actual_out.data)[rows],
          np.asarray(expected_out.data)[rows],
      )
      actual = np.asarray(gmm_test_lib.dequantize_rows(actual_out.data))[rows]
    else:
      actual = np.asarray(gmm_test_lib.to_large_layout(actual_out)[rows])
      expected = np.asarray(gmm_test_lib.to_large_layout(expected_out)[rows])
      helper_assert.assert_bit_exact(actual, expected)
    # Check if kernel matches with XLA baseline within threshold.
    ref = np.asarray(gmm_test_lib.to_large_layout(ref_out)[rows], np.float32)
    self.assertGreater(np.count_nonzero(actual), 0)
    ref_tol = 1.5e-1 if eff_w_dtype == jnp.float4_e2m1fn or fp8_out else 1e-1
    _assert_close_to_max(actual.astype(np.float32), ref, ref_tol)

  @parameterized.named_parameters(
      dict(testcase_name="fused_w1_w2"),
      dict(testcase_name="fused_w1_only", prefetch_w2=False),
      dict(testcase_name="fused_quant_and_bias", quant=True, has_bias=True),
      dict(testcase_name="fused_k2_sliced", tile_k2=512),
      dict(testcase_name="unfused_two_kernel", fused=False),
      dict(testcase_name="weight_lookahead_false", weight_lookahead=False),
      dict(testcase_name="empty_local_shard", shard_mode="empty"),
      dict(testcase_name="single_step", shard_mode="single"),
  )
  def test_prefetched_w(
      self,
      *,
      fused: bool = True,
      prefetch_w2: bool | None = None,
      quant: bool = False,
      has_bias: bool = False,
      tile_k2: int | None = None,
      weight_lookahead: bool | None = None,
      shard_mode: str = "full",
  ):
    shape = dataclasses.replace(
        helper_shapes.BASIC,
        has_bias=has_bias,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn) if quant else None,
        w_quant_block_size=512 if quant else None,
    )
    case_spec = helper_cases.Case("prefetched_w", shape, 256)
    case = gmm_test_lib.GmmCase.make_case(
        case_spec, quant_w1=quant, quant_w2=quant
    )
    routing = case.routing
    group_sizes = routing.group_sizes
    row_group = routing.row_group
    group_offset = None
    w1, w2 = case.w1, case.w2
    if shard_mode == "empty":
      # Route all tokens outside this shard's local expert window (num_gm == 0).
      group_sizes = jnp.zeros_like(group_sizes).at[0].set(case_spec.num_rows)
      row_group = jnp.zeros_like(row_group)
      group_offset = jnp.array([1], dtype=jnp.int32)
      w1 = arg.SingleWeightWrapper.create(
          case.w1.weight[1:], fused_gate_up=case.w1.spec.fused_gate_up
      )
      w2 = arg.SingleWeightWrapper.create(case.w2.weight[1:])
    elif shard_mode == "single":
      # Route 1 row into this shard's local window (num_gm == 1).
      group_sizes = (
          jnp.zeros_like(group_sizes)
          .at[0]
          .set(case_spec.num_rows - 1)
          .at[1]
          .set(1)
      )
      row_group = jnp.zeros_like(row_group).at[-1].set(1)
      group_offset = jnp.array([1], dtype=jnp.int32)
      w1 = arg.SingleWeightWrapper.create(
          case.w1.weight[1:], fused_gate_up=case.w1.spec.fused_gate_up
      )
      w2 = arg.SingleWeightWrapper.create(case.w2.weight[1:])

    base_plan = gmm_plan.RoutingGmmPlan(
        fuse_up_and_down=fused,
        tile_k2=tile_k2,
        weight_lookahead=weight_lookahead,
        prefetched_w=False,
    )
    prefetch_plan = gmm_plan.RoutingGmmPlan(
        fuse_up_and_down=fused,
        tile_k2=tile_k2,
        weight_lookahead=weight_lookahead,
        prefetched_w=True,
        prefetch_w2=prefetch_w2,
    )
    kwargs = dict(
        w2=w2,
        group_sizes=group_sizes,
        row_group=row_group,
        group_offset=group_offset,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act=shape.activation,
    )
    expected = kernel.routing_gmm(
        case.x_compact, w1, custom_plan=base_plan, **kwargs
    )
    actual = kernel.routing_gmm(
        case.x_compact, w1, custom_plan=prefetch_plan, **kwargs
    )
    if shard_mode == "empty":
      jax.block_until_ready(actual.data)
      self.assertEqual(actual.data.shape, expected.data.shape)
      self.assertEqual(actual.data.dtype, expected.data.dtype)
      return
    rows = (
        np.asarray(routing.scatter.indices[-1:])
        if shard_mode == "single"
        else np.asarray(routing.scattered_rows)
    )
    actual_rows = np.asarray(gmm_test_lib.to_large_layout(actual))[rows]
    expected_rows = np.asarray(gmm_test_lib.to_large_layout(expected))[rows]
    self.assertGreater(np.count_nonzero(actual_rows), 0)
    helper_assert.assert_bit_exact(actual_rows, expected_rows)


class RemoteRoutingGmmUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self, min_devices=2)
    super().setUp()

  @parameterized.product(
      sharding=[
          helper_cases.MoESharding(ep=4),
          helper_cases.MoESharding(dp=2, ep=2),
      ],
      num_tokens_topk=[(256, 2), (1024, 4)],
      skip_last_shard=[False, True],
      out_dtype=[None, jnp.float8_e4m3fn],
  )
  def test_remote_scatter_matches_single_device(
      self,
      sharding: helper_cases.MoESharding,
      num_tokens_topk: tuple[int, int],
      skip_last_shard: bool,
      out_dtype: jnp.dtype | None,
  ):
    helper_util.skip_unless_supported(self, min_devices=sharding.num_cores)
    num_tokens, topk = num_tokens_topk
    shape = helper_shapes.MoEShape("remote", 16, topk, 1024, 256)
    mesh = helper_inputs.make_mesh(sharding)
    num_local = shape.num_experts // sharding.ep
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("remote", shape, num_tokens),
        num_skipped=num_local if skip_last_shard else 0,
    )
    w = case.w1.weight
    expected = kernel.routing_gmm(
        case.x_sorted_compact,
        arg.SingleWeightWrapper.create(w),
        case.routing.group_sizes,
        scatter=case.routing.scatter,
        out_format=None if out_dtype is None else _FP8_OUT_FORMAT,
    ).data
    actual = gmm_test_lib.sharded_gmm_unpermute(
        case.x_sorted_compact,
        w,
        case.routing.group_sizes,
        case.routing.sorted_to_flat,
        mesh=mesh,
        remote_scatter=True,
        out_dtype=out_dtype,
    )
    # Bytes, not values: an fp8 scale chunk is f32 bits, some of them fp8 NaNs.
    helper_assert.assert_bit_exact(actual, expected)

  def test_remote_scatter_smem_vs_buffered_indices(self):
    helper_util.skip_unless_supported(self, min_devices=4)
    shape = helper_shapes.MoEShape("remote_smem", 16, 2, 1024, 256)
    mesh = helper_inputs.make_mesh(helper_cases.MoESharding(ep=4))
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("remote_smem", shape, 256)
    )
    w = case.w1.weight
    buffered = gmm_test_lib.sharded_gmm_unpermute(
        case.x_sorted_compact,
        w,
        case.routing.group_sizes,
        case.routing.sorted_to_flat,
        mesh=mesh,
        remote_scatter=True,
        custom_plan=gmm_plan.RoutingGmmPlan(smem_indices=False),
    )
    smem = gmm_test_lib.sharded_gmm_unpermute(
        case.x_sorted_compact,
        w,
        case.routing.group_sizes,
        case.routing.sorted_to_flat,
        mesh=mesh,
        remote_scatter=True,
        custom_plan=gmm_plan.RoutingGmmPlan(smem_indices=True),
    )
    helper_assert.assert_bit_exact(smem, buffered)

  def _pack_padded_inputs(
      self,
      x: jax.Array,
      active_tokens: jax.Array,
      routing: helper_inputs.Routing,
      *,
      with_gather: bool,
  ) -> tuple[
      arg.ActivationWrapper[jax.Array],
      arg.ActivationWrapper[jax.Array],
      arg.RoutingWrapper[jax.Array] | None,
      jax.Array | None,
  ]:
    x_poisoned = helper_inputs.poison_inactive_rows(x, active_tokens)
    if with_gather:
      return (
          helper_reference.reference_input_pack(x),
          helper_reference.reference_input_pack(x_poisoned),
          routing.gather,
          routing.gather_indices,
      )
    return (
        helper_reference.reference_input_pack(x[routing.gather_indices]),
        helper_reference.reference_input_pack(
            x_poisoned[routing.gather_indices]
        ),
        None,
        None,
    )

  def _assert_active_rows_match(
      self,
      candidate: jax.Array,
      expected: jax.Array,
      active_slots: np.ndarray,
      *,
      out_dtype: jnp.dtype | None,
      num_blocks: int,
  ) -> None:
    values = (
        gmm_test_lib.dequantize_rows(candidate, num_blocks=num_blocks)
        if out_dtype is not None
        else candidate
    )
    self.assertFalse(bool(jnp.isnan(values[active_slots]).any()))
    helper_assert.assert_bit_exact(
        np.asarray(candidate)[active_slots],
        np.asarray(expected)[active_slots],
    )

  @parameterized.product(
      padded_ratio=[0.5, 1.0],
      out_dtype=[None, jnp.float8_e4m3fn],
      tile_n=[None, 512],
      with_gather=[False, True],
  )
  def test_remote_scatter_padded_rows(
      self,
      padded_ratio: float,
      out_dtype: jnp.dtype | None,
      tile_n: int | None,
      with_gather: bool,
  ):
    num_tokens, topk = 256, 4
    ep = 2
    shape = helper_shapes.MoEShape("remote_padded", 16, topk, 1024, 512)
    mesh = helper_inputs.make_mesh(helper_cases.MoESharding(ep=ep))
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("remote_padded", shape, num_tokens),
        num_skipped=shape.num_experts // ep,
    )
    # Contiguous active prefix leaves trailing EP shards receiving zero rows,
    # while padded_ratio=1.0 leaves every shard sending and receiving zero rows.
    active_tokens = helper_inputs.active_token_mask(
        num_tokens, padded_ratio, prefix=True
    )
    topk_indices = jnp.where(
        active_tokens[:, None], case.routing.topk_indices, shape.num_experts
    )
    routing = helper_inputs.Routing.make_routing(
        topk_indices, shape.num_experts
    )
    x_clean_in, x_poisoned_in, gather_arg, gather_indices = (
        self._pack_padded_inputs(
            case.x, active_tokens, routing, with_gather=with_gather
        )
    )
    w = case.w1.weight
    custom_plan = (
        None if tile_n is None else gmm_plan.RoutingGmmPlan(tile_n=tile_n)
    )
    out_format_arg = None if out_dtype is None else _FP8_OUT_FORMAT
    local_kwargs = dict(
        group_sizes=routing.group_sizes,
        row_group=routing.row_group,
        gather=gather_arg,
        scatter=routing.scatter,
        out_format=out_format_arg,
        custom_plan=custom_plan,
    )
    expected = kernel.routing_gmm(
        x_clean_in, arg.SingleWeightWrapper.create(w), **local_kwargs
    ).data
    local_poisoned = kernel.routing_gmm(
        x_poisoned_in, arg.SingleWeightWrapper.create(w), **local_kwargs
    ).data
    actual = gmm_test_lib.sharded_gmm_unpermute(
        x_poisoned_in,
        w,
        routing.group_sizes,
        routing.sorted_to_flat,
        gather_indices=gather_indices,
        row_group=routing.row_group,
        mesh=mesh,
        remote_scatter=True,
        out_dtype=out_dtype,
        custom_plan=custom_plan,
    )
    self.assertEqual(actual.dtype, expected.dtype)
    active_slots = np.asarray(routing.scattered_rows)
    if active_slots.size == 0:
      return
    num_blocks = 1 if tile_n is None else w.shape[-1] // tile_n
    for candidate in (local_poisoned, actual):
      self._assert_active_rows_match(
          candidate,
          expected,
          active_slots,
          out_dtype=out_dtype,
          num_blocks=num_blocks,
      )


if __name__ == "__main__":
  absltest.main()
