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
"""Block-scaled FP8 numerical tests for routing_gmm on TPU_8T."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack_kernel
from tokamax._src.ops.experimental.routing_moe.test.gmm import gmm_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()

_FP8_OUT_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn, quant=out_format.LaneStrided()
)


def _assert_close(actual: np.ndarray, expected: np.ndarray, tol: float) -> None:
  atol = tol * max(float(np.abs(expected).max()), 1e-6)
  helper_assert.assert_close(actual, expected, rtol=0.0, atol=atol)


def _block_scaled_weight(
    w: jax.Array,
    dtype: jax.typing.DTypeLike,
    *,
    bias: jax.Array | None = None,
    fused_gate_up: bool = False,
    prepare_scales: bool = False,
) -> arg.SingleWeightWrapper[jax.Array]:
  lhs_dtype = helper_inputs.default_block_scaled_lhs_dtype(dtype)
  w_q, w_scale = block_scaled.quantize(w, dtype, lhs_dtype=lhs_dtype)
  if prepare_scales:
    w_scale = block_scaled.prepare_scales(w_scale, w.shape[1], dtype=lhs_dtype)
  return arg.SingleWeightWrapper.create(
      w_q, w_scale, bias, fused_gate_up=fused_gate_up
  )


def _make_block_scaled_inputs(
    num_tokens: int,
    *,
    hidden_size: int = 512,
    intermediate_size: int = 256,
    w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    has_bias: bool = False,
    prepare_scales: bool = False,
) -> tuple[
    jax.Array,
    arg.SingleWeightWrapper[jax.Array],
    arg.SingleWeightWrapper[jax.Array],
    helper_inputs.Routing,
]:
  shape = helper_shapes.MoEShape(
      name="block_scaled",
      num_experts=4,
      top_k=2,
      hidden_size=hidden_size,
      intermediate_size=intermediate_size,
      has_bias=has_bias,
  )
  inputs = helper_inputs.MoEInputs.generate(
      shape, num_tokens, force_expert=0, has_bias=has_bias
  )
  _, topk_indices = helper_inputs.top_k(inputs.gating_output, shape.top_k)
  routing = helper_inputs.Routing.make_routing(topk_indices, shape.num_experts)
  w1 = _block_scaled_weight(
      inputs.w1,
      w_dtype,
      bias=inputs.w1_bias,
      fused_gate_up=True,
      prepare_scales=prepare_scales,
  )
  w2 = _block_scaled_weight(
      inputs.w2, w_dtype, bias=inputs.w2_bias, prepare_scales=prepare_scales
  )
  return inputs.hidden_states, w1, w2, routing


class RoutingGmmBlockScaledTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_util.skip_unless_block_scaled_supported(self)

  @parameterized.product(
      num_tokens=[1, 16, 64],
      dtype_and_tol=[
          (jnp.float8_e4m3fn, 0.06),
          (jnp.float8_e5m2, 0.12),
          (jnp.float4_e2m1fn, 0.08),
      ],
  )
  def test_gather_gmm_fused_act(
      self, num_tokens: int, dtype_and_tol: tuple[jax.typing.DTypeLike, float]
  ):
    w_dtype, tol = dtype_and_tol
    x, w1, _, routing = _make_block_scaled_inputs(num_tokens, w_dtype=w_dtype)
    x_compact = helper_reference.reference_input_pack(x)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out)[routing.sorted_rows])
    expected = np.asarray(
        gmm_test_lib.to_large_layout(ref)[routing.sorted_rows]
    )
    _assert_close(actual, expected, tol)

  def test_gather_gmm_fused_act_bias(self):
    x, w1, _, routing = _make_block_scaled_inputs(16, has_bias=True)
    assert w1.bias is not None
    w1 = dataclasses.replace(w1, bias=w1.bias * 10)
    x_compact = helper_reference.reference_input_pack(x)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out)[routing.sorted_rows])
    expected = np.asarray(
        gmm_test_lib.to_large_layout(ref)[routing.sorted_rows]
    )
    _assert_close(actual, expected, 0.06)

  def test_gather_gmm_mixed_dtypes_f32_acc_and_large_tokens(self):
    x, w1, _, routing = _make_block_scaled_inputs(160, w_dtype=jnp.float8_e5m2)
    x_compact = helper_reference.reference_input_pack(x)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        custom_plan=gmm_plan.RoutingGmmPlan(
            matmul_dtype=jnp.float8_e4m3fn, acc_dtype=jnp.float32
        ),
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out)[routing.sorted_rows])
    expected = np.asarray(
        gmm_test_lib.to_large_layout(ref)[routing.sorted_rows]
    )
    _assert_close(actual, expected, 0.12)

  def test_gmm_scatter_bf16(self):
    x, _, w2, routing = _make_block_scaled_inputs(
        16, hidden_size=512, intermediate_size=512
    )
    x_sorted_compact = helper_reference.reference_input_pack(
        x[routing.gather_indices]
    )
    out = kernel.routing_gmm(
        x_sorted_compact,
        w2,
        scatter=routing.scatter,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_sorted_compact,
        w2,
        scatter=routing.scatter,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out))
    expected = np.asarray(gmm_test_lib.to_large_layout(ref))
    rows = routing.scattered_rows
    _assert_close(actual[rows], expected[rows], 0.08)

  def test_gmm_scatter_fp8(self):
    x, _, w2, routing = _make_block_scaled_inputs(
        16, hidden_size=512, intermediate_size=512
    )
    x_sorted_compact = helper_reference.reference_input_pack(
        x[routing.gather_indices]
    )
    out = kernel.routing_gmm(
        x_sorted_compact,
        w2,
        scatter=routing.scatter,
        out_format=_FP8_OUT_FORMAT,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(out.data.dtype, jnp.float8_e4m3fn)
    ref = helper_reference.reference_routing_gmm(
        x_sorted_compact,
        w2,
        scatter=routing.scatter,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.dequantize_rows(out.data))
    expected = np.asarray(gmm_test_lib.to_large_layout(ref))
    rows = routing.scattered_rows
    _assert_close(actual[rows], expected[rows], 0.08)

  @parameterized.named_parameters(
      dict(testcase_name="default_512", hidden_size=512, custom_plan=None),
      dict(testcase_name="default_1024", hidden_size=1024, custom_plan=None),
      dict(
          testcase_name="fused_512",
          hidden_size=512,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
      ),
      dict(
          testcase_name="fused_1024",
          hidden_size=1024,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
      ),
      dict(
          testcase_name="unfused_512",
          hidden_size=512,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
      ),
      dict(
          testcase_name="unfused_1024",
          hidden_size=1024,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
      ),
      dict(
          testcase_name="fused_with_bias",
          hidden_size=512,
          has_bias=True,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
      ),
      dict(
          testcase_name="unfused_multi_tile_n_with_bias",
          hidden_size=512,
          intermediate_size=512,
          has_bias=True,
          custom_plan=gmm_plan.RoutingGmmPlan(
              fuse_up_and_down=False, tile_n=256
          ),
      ),
      dict(
          testcase_name="large_hidden_and_prepared_scales",
          hidden_size=1536,
          prepare_scales=True,
          custom_plan=None,
      ),
      dict(
          testcase_name="large_hidden_compact_scales",
          hidden_size=1536,
          prepare_scales=False,
          custom_plan=None,
      ),
      dict(
          testcase_name="fp4_fused_512",
          hidden_size=512,
          w_dtype=jnp.float4_e2m1fn,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=True),
      ),
      dict(
          testcase_name="fp4_unfused_512",
          hidden_size=512,
          w_dtype=jnp.float4_e2m1fn,
          custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=False),
      ),
      dict(
          testcase_name="fp4_large_hidden_prepared_scales",
          hidden_size=1536,
          w_dtype=jnp.float4_e2m1fn,
          prepare_scales=True,
          custom_plan=None,
      ),
      dict(
          testcase_name="fp4_e5m2_lhs",
          hidden_size=512,
          w_dtype=jnp.float4_e2m1fn,
          custom_plan=gmm_plan.RoutingGmmPlan(
              matmul_dtype=jnp.float8_e5m2, w2_matmul_dtype=jnp.float8_e5m2
          ),
          tol=0.14,
      ),
  )
  def test_gather_gmm_gmm_scatter(
      self,
      *,
      hidden_size: int,
      intermediate_size: int = 256,
      w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
      has_bias: bool = False,
      prepare_scales: bool = False,
      custom_plan: gmm_plan.RoutingGmmPlan | None,
      tol: float = 0.08,
  ):
    x, w1, w2, routing = _make_block_scaled_inputs(
        16,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w_dtype=w_dtype,
        has_bias=has_bias,
        prepare_scales=prepare_scales,
    )
    x_compact = helper_reference.reference_input_pack(x)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        custom_plan=custom_plan,
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out))
    expected = np.asarray(gmm_test_lib.to_large_layout(ref))
    rows = routing.scattered_rows
    _assert_close(actual[rows], expected[rows], tol)

  @parameterized.named_parameters(
      dict(testcase_name="int4", carrier_dtype=jnp.int4),
      dict(testcase_name="uint8", carrier_dtype=jnp.uint8),
  )
  def test_gather_gmm_fp4_carrier_matches_native(
      self, carrier_dtype: jax.typing.DTypeLike
  ):
    def _pack(w: jax.Array) -> jax.Array:
      packing = jax.dtypes.itemsize_bits(carrier_dtype) // (
          jax.dtypes.itemsize_bits(w.dtype)
      )
      if packing > 1:
        w = w.reshape(w.shape[0], w.shape[1] // packing, packing, w.shape[2])
        w = w.swapaxes(-1, -2)
      return jax.lax.bitcast_convert_type(w, carrier_dtype)

    x, w1, w2, routing = _make_block_scaled_inputs(
        16, hidden_size=512, intermediate_size=256, w_dtype=jnp.float4_e2m1fn
    )
    w1_carrier = arg.SingleWeightWrapper.create(
        _pack(w1.weight),
        w1.scale,
        fused_gate_up=True,
        logical_weight_dtype=jnp.float4_e2m1fn,
    )
    w2_carrier = arg.SingleWeightWrapper.create(
        _pack(w2.weight),
        w2.scale,
        logical_weight_dtype=jnp.float4_e2m1fn,
    )
    x_compact = helper_reference.reference_input_pack(x)
    native = kernel.routing_gmm(
        x_compact,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    carrier = kernel.routing_gmm(
        x_compact,
        w1_carrier,
        w2=w2_carrier,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    helper_assert.assert_bit_exact(native.data, carrier.data)

  @parameterized.product(prepare_scales=[False, True])
  def test_decontiguize_gather_gmm_fused_act(self, prepare_scales: bool):
    dtype = jnp.float8_e4m3fn
    shape = helper_shapes.MoEShape(
        name="block_scaled_decontig",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=256,
    )
    inputs = helper_inputs.MoEInputs.generate(shape, 16, force_expert=0)
    _, topk_indices = helper_inputs.top_k(inputs.gating_output, shape.top_k)
    routing = helper_inputs.Routing.make_routing(
        topk_indices, shape.num_experts
    )
    w1_q_c, w1_s_c, w1_deq = helper_inputs.block_scaled_quantize_contiguous(
        inputs.w1, dtype
    )
    w1_q, w1_s = helper_inputs.block_scaled_decontiguize_weight(
        w1_q_c, w1_s_c, lhs_dtype=dtype
    )
    if prepare_scales:
      w1_s = block_scaled.prepare_scales(w1_s, shape.hidden_size, dtype=dtype)
    w1 = arg.SingleWeightWrapper.create(
        w1_q, w1_s, decontiguize=True, fused_gate_up=True
    )
    w1_no_decontig = arg.SingleWeightWrapper.create(
        w1_q, w1_s, decontiguize=False, fused_gate_up=True
    )
    w1_ref = arg.SingleWeightWrapper.create(
        w1_deq.astype(jnp.bfloat16), fused_gate_up=True
    )
    x_compact = helper_reference.reference_input_pack(inputs.hidden_states)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    out_wrong = kernel.routing_gmm(
        x_compact,
        w1_no_decontig,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1_ref,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref_from_wrapper = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        gather=routing.gather,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = np.asarray(gmm_test_lib.to_large_layout(out)[routing.sorted_rows])
    wrong = np.asarray(
        gmm_test_lib.to_large_layout(out_wrong)[routing.sorted_rows]
    )
    expected = np.asarray(
        gmm_test_lib.to_large_layout(ref)[routing.sorted_rows]
    )
    expected_wrap = np.asarray(
        gmm_test_lib.to_large_layout(ref_from_wrapper)[routing.sorted_rows]
    )
    np.testing.assert_array_equal(expected_wrap, expected)
    _assert_close(actual, expected, 0.06)
    atol = 0.06 * max(float(np.abs(expected).max()), 1e-6)
    self.assertFalse(np.allclose(wrong, expected, rtol=0.0, atol=atol))

  @parameterized.product(
      fuse_up_and_down=[True, False],
      prefuse_w1_output=[True, False],
  )
  def test_decontiguize_up_down_prefused(
      self, fuse_up_and_down: bool, prefuse_w1_output: bool
  ):
    dtype = jnp.float8_e4m3fn
    shape = helper_shapes.MoEShape(
        name="block_scaled_decontig_up_down",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=256,
    )
    inputs = helper_inputs.MoEInputs.generate(shape, 16, force_expert=0)
    _, topk_indices = helper_inputs.top_k(inputs.gating_output, shape.top_k)
    routing = helper_inputs.Routing.make_routing(
        topk_indices, shape.num_experts
    )
    w1_q_c, w1_s_c, w1_deq = helper_inputs.block_scaled_quantize_contiguous(
        inputs.w1, dtype
    )
    w2_q_c, w2_s_c, w2_deq = helper_inputs.block_scaled_quantize_contiguous(
        inputs.w2, dtype
    )
    w1_q, w1_s = helper_inputs.block_scaled_decontiguize_weight(
        w1_q_c,
        w1_s_c,
        lhs_dtype=dtype,
        fused_gate_up=True,
        permute_output=prefuse_w1_output,
    )
    w2_q, w2_s = helper_inputs.block_scaled_decontiguize_weight(
        w2_q_c, w2_s_c, lhs_dtype=dtype
    )
    w1 = arg.SingleWeightWrapper.create(
        w1_q, w1_s, decontiguize=True, fused_gate_up=True
    )
    w2 = arg.SingleWeightWrapper.create(
        w2_q, w2_s, decontiguize=not prefuse_w1_output
    )
    w1_ref = arg.SingleWeightWrapper.create(
        w1_deq.astype(jnp.bfloat16), fused_gate_up=True
    )
    w2_ref = arg.SingleWeightWrapper.create(w2_deq.astype(jnp.bfloat16))
    x_compact = helper_reference.reference_input_pack(inputs.hidden_states)
    out = kernel.routing_gmm(
        x_compact,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        custom_plan=gmm_plan.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down),
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    ref = helper_reference.reference_routing_gmm(
        x_compact,
        w1_ref,
        w2=w2_ref,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    _assert_close(
        np.asarray(gmm_test_lib.to_large_layout(out))[rows],
        np.asarray(gmm_test_lib.to_large_layout(ref))[rows],
        0.08,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="m16_k512_e4m3_strided",
          num_tokens=16,
          hidden_size=512,
          dtype=jnp.float8_e4m3fn,
          decontiguize=False,
      ),
      dict(
          testcase_name="m96_k2560_e4m3_decontig",
          num_tokens=96,
          hidden_size=2560,
          dtype=jnp.float8_e4m3fn,
          decontiguize=True,
      ),
      dict(
          testcase_name="m512_k8704_e5m2_strided",
          num_tokens=512,
          hidden_size=8704,
          dtype=jnp.float8_e5m2,
          decontiguize=False,
      ),
      dict(
          testcase_name="m256_k5120_e4m3_decontig",
          num_tokens=256,
          hidden_size=5120,
          dtype=jnp.float8_e4m3fn,
          decontiguize=True,
      ),
      dict(
          testcase_name="m576_k1536_e4m3_padded_stride",
          num_tokens=576,
          hidden_size=1536,
          dtype=jnp.float8_e4m3fn,
          decontiguize=False,
      ),
  )
  def test_input_pack_block_scaled_bit_exact(
      self,
      *,
      num_tokens: int,
      hidden_size: int,
      dtype: jax.typing.DTypeLike,
      decontiguize: bool,
  ):
    x = jax.random.normal(
        jax.random.key(num_tokens + hidden_size),
        (num_tokens, hidden_size),
        dtype=jnp.bfloat16,
    )
    preq = pack_kernel.input_pack(
        x,
        out_format.ActivationFormat(
            dtype=dtype,
            quant=out_format.BlockScaled(decontiguize=decontiguize),
        ),
    )
    scale_cols = block_scaled.lhs_scale_cols(hidden_size, dtype=dtype)

    def _quantize_kernel(x_ref, x_q_ref, x_scale_ref):
      x_q_ref[...], x_scale_ref[...] = block_scaled.quantize_lhs(
          x_ref[...], matmul_dtype=dtype, decontiguize=decontiguize
      )

    x_q, x_scale = pl.pallas_call(
        _quantize_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_tokens, hidden_size), dtype),
            jax.ShapeDtypeStruct((num_tokens, scale_cols), jnp.float8_e8m0fnu),
        ),
    )(x)
    packed = np.asarray(preq.data).view(np.uint8).reshape(num_tokens, -1)
    np.testing.assert_array_equal(
        packed[:, :hidden_size], np.asarray(x_q).view(np.uint8)
    )
    # Scale lanes past the last coarse block are unused.
    cols = np.arange(scale_cols)
    used = cols[8 * (cols // 128) + cols % 8 < hidden_size // 256]
    np.testing.assert_array_equal(
        packed[:, hidden_size + used],
        np.asarray(x_scale).view(np.uint8)[:, used],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_e4m3_strided",
          w_dtype=jnp.float8_e4m3fn,
          matmul_dtype=jnp.float8_e4m3fn,
          decontiguize=False,
          hidden_size=512,
      ),
      dict(
          testcase_name="fp8_e4m3_decontiguize",
          w_dtype=jnp.float8_e4m3fn,
          matmul_dtype=jnp.float8_e4m3fn,
          decontiguize=True,
          hidden_size=512,
      ),
      dict(
          testcase_name="fp4_strided",
          w_dtype=jnp.float4_e2m1fn,
          matmul_dtype=jnp.float8_e4m3fn,
          decontiguize=False,
          hidden_size=512,
      ),
      dict(
          testcase_name="fp4_decontiguize",
          w_dtype=jnp.float4_e2m1fn,
          matmul_dtype=jnp.float8_e4m3fn,
          decontiguize=True,
          hidden_size=512,
      ),
      dict(
          testcase_name="fp8_e5m2_k1536_padded_stride",
          w_dtype=jnp.float8_e5m2,
          matmul_dtype=jnp.float8_e5m2,
          decontiguize=False,
          hidden_size=1536,
      ),
  )
  def test_prequantized_block_scaled_gmm_matches_dynamic(
      self,
      *,
      w_dtype: jax.typing.DTypeLike,
      matmul_dtype: jax.typing.DTypeLike,
      decontiguize: bool,
      hidden_size: int,
  ):
    shape = helper_shapes.MoEShape(
        "bs_prequant_gmm",
        num_experts=4,
        top_k=2,
        hidden_size=hidden_size,
        intermediate_size=256,
    )
    inputs = helper_inputs.MoEInputs.generate(shape, 80)
    _, topk_indices = helper_inputs.top_k(inputs.gating_output, shape.top_k)
    routing = helper_inputs.Routing.make_routing(
        topk_indices, shape.num_experts
    )
    if decontiguize:
      w1_q_c, w1_s_c, _ = helper_inputs.block_scaled_quantize_contiguous(
          inputs.w1, w_dtype
      )
      w1_q, w1_s = helper_inputs.block_scaled_decontiguize_weight(
          w1_q_c,
          w1_s_c,
          lhs_dtype=matmul_dtype,
          fused_gate_up=True,
          permute_output=True,
      )
      w2_q_c, w2_s_c, _ = helper_inputs.block_scaled_quantize_contiguous(
          inputs.w2, w_dtype
      )
      w2_q, w2_s = helper_inputs.block_scaled_decontiguize_weight(
          w2_q_c, w2_s_c, lhs_dtype=matmul_dtype
      )
    else:
      w1_q, w1_s = block_scaled.quantize(
          inputs.w1, w_dtype, lhs_dtype=matmul_dtype
      )
      w2_q, w2_s = block_scaled.quantize(
          inputs.w2, w_dtype, lhs_dtype=matmul_dtype
      )
    w1 = arg.SingleWeightWrapper.create(
        w1_q, w1_s, decontiguize=decontiguize, fused_gate_up=True
    )
    w2 = arg.SingleWeightWrapper.create(w2_q, w2_s, decontiguize=False)
    x_bf16 = pack_kernel.input_pack(inputs.hidden_states)
    x_fp8 = pack_kernel.input_pack(
        inputs.hidden_states,
        out_format.ActivationFormat(
            dtype=matmul_dtype,
            quant=out_format.BlockScaled(decontiguize=decontiguize),
        ),
    )
    out_preq = kernel.routing_gmm(
        x_fp8,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    out_dyn = kernel.routing_gmm(
        x_bf16,
        w1,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    rows = routing.scattered_rows
    np.testing.assert_array_equal(
        np.asarray(gmm_test_lib.to_large_layout(out_preq))[rows],
        np.asarray(gmm_test_lib.to_large_layout(out_dyn))[rows],
    )


if __name__ == "__main__":
  absltest.main()
