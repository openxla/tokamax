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
"""Tests for helper_inputs and helper_reference."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes


def _rows_per_expert(gating: jax.Array, topk: int) -> np.ndarray:
  """Returns the rows each expert receives from top-k routing of `gating`."""
  _, indices = helper_inputs.top_k(gating, topk)
  routing = helper_inputs.Routing.make_routing(indices, gating.shape[1])
  return np.asarray(routing.group_sizes)


class RandomGatingTest(parameterized.TestCase):

  def test_default_is_uniform(self):
    key = jax.random.key(0)
    k_logits, _ = jax.random.split(key)
    np.testing.assert_array_equal(
        helper_inputs.random_gating(key, 16, 8),
        jax.random.uniform(k_logits, (16, 8), dtype=jnp.bfloat16),
    )

  @parameterized.product(
      num_experts=[256, 512], max_to_mean_load=[1.67, 2.0, 4.0]
  )
  def test_skewed_load_follows_target(
      self, num_experts: int, max_to_mean_load: float
  ):
    gating = helper_inputs.random_gating(
        jax.random.key(0),
        8192,
        num_experts,
        max_to_mean_load=max_to_mean_load,
    )
    rows = _rows_per_expert(gating, topk=8)
    self.assertBetween(
        rows.max() / rows.mean(),
        0.8 * max_to_mean_load,
        1.2 * max_to_mean_load,
    )
    # The lognormal tail also leaves some experts well below the mean.
    self.assertLess(rows.min(), 0.8 * rows.mean())

  def test_skewed_keeps_skipped_and_forced_experts(self):
    num_experts, num_skipped, forced = 64, 4, 10
    gating = helper_inputs.random_gating(
        jax.random.key(0),
        1024,
        num_experts,
        max_to_mean_load=4.0,
        num_skipped=num_skipped,
        force_expert=forced,
    )
    _, indices = helper_inputs.top_k(gating, 8)
    self.assertLess(int(indices.max()), num_experts - num_skipped)
    self.assertEqual(int(indices[0, 0]), forced)

  @parameterized.named_parameters(
      dict(testcase_name="_below_one", max_to_mean_load=0.5),
      dict(testcase_name="_unreachable", max_to_mean_load=1e6),
  )
  def test_invalid_max_to_mean_load_raises(self, max_to_mean_load: float):
    with self.assertRaisesRegex(ValueError, "max_to_mean_load must be in"):
      helper_inputs.random_gating(
          jax.random.key(0), 16, 8, max_to_mean_load=max_to_mean_load
      )


class HelperReferenceBlockScaledTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")

  def test_reference_routing_gmm_block_scaled_compact_and_prepared_scales_match(
      self,
  ):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(0), 5)
    x_sorted = helper_reference.reference_input_pack(
        jax.random.normal(k1, (12, 512), dtype=jnp.bfloat16)
    )
    group_sizes = jnp.array([5, 7], dtype=jnp.int32)
    w1_f32 = jax.random.normal(k2, (2, 512, 256), dtype=jnp.float32) / 10
    w2_f32 = jax.random.normal(k3, (2, 128, 512), dtype=jnp.float32) / 10
    b1 = jax.random.normal(k4, (2, 1, 256), dtype=jnp.bfloat16) / 10
    b2 = jax.random.normal(k5, (2, 1, 512), dtype=jnp.bfloat16) / 10

    w1_q, s1 = block_scaled.quantize(w1_f32, jnp.float8_e4m3fn)
    w2_q, s2 = block_scaled.quantize(w2_f32, jnp.float8_e5m2)
    s1_pad = block_scaled.prepare_scales(s1, 512)
    s2_pad = block_scaled.prepare_scales(s2, 128)

    out_compact = helper_reference.reference_routing_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w1_q, s1, b1, fused_gate_up=True),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_q, s2, b2),
        fuse_act="silu",
    ).data
    out_padded = helper_reference.reference_routing_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w1_q, s1_pad, b1, fused_gate_up=True),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_q, s2_pad, b2),
        fuse_act="silu",
    ).data
    out_unquant = helper_reference.reference_routing_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(
            w1_f32.astype(jnp.bfloat16), bias=b1, fused_gate_up=True
        ),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_f32.astype(jnp.bfloat16), bias=b2),
        fuse_act="silu",
    ).data
    helper_assert.assert_bit_exact(out_compact, out_padded)
    helper_assert.assert_close(
        out_compact,
        out_unquant,
        rtol=0.0,
        atol=0.12 * float(np.abs(out_unquant).max()),
    )

  def test_shared_expert_block_scaled_matches_dequantized(self):
    k1, k2, k3, k4 = jax.random.split(jax.random.key(1), 4)
    x = jax.random.normal(k1, (8, 512), dtype=jnp.bfloat16)
    w1_f32 = jax.random.normal(k2, (1, 512, 256), dtype=jnp.float32) / 10
    w2_f32 = jax.random.normal(k3, (1, 128, 512), dtype=jnp.float32) / 10
    w_gate = jax.random.normal(k4, (512, 1), dtype=jnp.bfloat16) / 10

    w1_q, s1 = block_scaled.quantize(w1_f32, jnp.float8_e4m3fn)
    w2_q, s2 = block_scaled.quantize(w2_f32, jnp.float8_e4m3fn)
    s1_pad = block_scaled.prepare_scales(s1, 512)
    s2_pad = block_scaled.prepare_scales(s2, 128)

    out_compact = helper_reference.shared_expert(
        x, w1_q, w2_q, s1, s2, w_gate, activation="silu"
    )
    out_padded = helper_reference.shared_expert(
        x, w1_q, w2_q, s1_pad, s2_pad, w_gate, activation="silu"
    )
    out_unquant = helper_reference.shared_expert(
        x,
        w1_f32.astype(jnp.bfloat16),
        w2_f32.astype(jnp.bfloat16),
        None,
        None,
        w_gate,
        activation="silu",
    )
    helper_assert.assert_bit_exact(out_compact, out_padded)
    helper_assert.assert_close(
        out_compact,
        out_unquant,
        rtol=0.0,
        atol=0.06 * float(np.abs(out_unquant).max()),
    )

  def test_block_scaled_quantize_per_k_shard_validates_each_shard(self):
    w = jax.random.normal(jax.random.key(2), (2, 768, 512), dtype=jnp.bfloat16)
    w_q, w_scale = helper_inputs.block_scaled_quantize(
        w, jnp.float8_e4m3fn, k_shards=2
    )
    self.assertEqual(w_q.shape, (2, 768, 512))
    self.assertEqual(w_scale.dtype, jnp.float8_e8m0fnu)
    for q_part, s_part in zip(
        jnp.split(w_q, 2, axis=1), jnp.split(w_scale, 2, axis=1), strict=True
    ):
      wrapped = arg.SingleWeightWrapper.create(q_part, s_part)
      assert wrapped.scale is not None
      self.assertEqual(q_part.shape, (2, 384, 512))
      self.assertEqual(
          wrapped.scale.shape, (2, block_scaled.scale_rows(384), 512)
      )

  def test_moe_inputs_quantize_block_scaled_and_validation(self):
    shape = helper_shapes.MoEShape(
        "bs",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_block_scaled=True,
        has_shared_expert=True,
    )
    inputs = helper_inputs.MoEInputs.generate(shape, 8)
    with self.assertRaisesRegex(ValueError, "block_size cannot be set"):
      inputs.quantize(
          jnp.dtype(jnp.float8_e4m3fn), block_size=256, block_scaled=True
      )
    with self.assertRaisesRegex(ValueError, "k_shards=3"):
      helper_inputs.block_scaled_quantize(
          inputs.w2, jnp.float8_e4m3fn, k_shards=3
      )
    quantized = inputs.quantize(
        jnp.dtype(jnp.float8_e4m3fn),
        block_scaled=True,
        w2_k_shards=2,
        shared_w2_k_shards=2,
    )
    assert quantized.w1_scale is not None and quantized.w2_scale is not None
    assert quantized.w1_shared_scale is not None
    assert quantized.w2_shared_scale is not None
    rows_512 = block_scaled.scale_rows(512)
    rows_256 = block_scaled.scale_rows(256)
    self.assertEqual(quantized.w1_scale.shape, (4, rows_512, 1024))
    self.assertEqual(quantized.w2_scale.shape, (4, 2 * rows_256, 512))
    self.assertEqual(quantized.w1_shared_scale.shape, (1, rows_512, 1024))
    self.assertEqual(quantized.w2_shared_scale.shape, (1, 2 * rows_256, 512))

  def test_block_scaled_fp4_quantize_and_reference(self):
    k1, k2 = jax.random.split(jax.random.key(3), 2)
    x_sorted = helper_reference.reference_input_pack(
        jax.random.normal(k1, (12, 512), dtype=jnp.bfloat16)
    )
    group_sizes = jnp.array([5, 7], dtype=jnp.int32)
    w_f32 = jax.random.normal(k2, (2, 512, 256), dtype=jnp.float32) / 10
    with self.assertRaisesRegex(
        ValueError, "lhs_dtype is required when quantizing FP4 weights"
    ):
      helper_inputs.block_scaled_quantize(w_f32, jnp.float4_e2m1fn)
    w_q, s_compact = helper_inputs.block_scaled_quantize(
        w_f32, jnp.float4_e2m1fn, k_shards=2, lhs_dtype=jnp.float8_e4m3fn
    )
    self.assertEqual(w_q.dtype, jnp.dtype(jnp.float4_e2m1fn))
    self.assertEqual(
        s_compact.shape, (2, 2 * block_scaled.scale_rows(256), 256)
    )
    w_q1, s1 = helper_inputs.block_scaled_quantize(
        w_f32, jnp.float4_e2m1fn, lhs_dtype=jnp.float8_e4m3fn
    )
    s1_pad = block_scaled.prepare_scales(s1, 512, dtype=jnp.float8_e4m3fn)
    out_compact = helper_reference.reference_routing_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w_q1, s1, fused_gate_up=True),
        group_sizes,
        fuse_act="silu",
    ).data
    out_padded = helper_reference.reference_routing_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w_q1, s1_pad, fused_gate_up=True),
        group_sizes,
        fuse_act="silu",
    ).data
    helper_assert.assert_bit_exact(out_compact, out_padded)


class MoEInputsQuantizeTest(parameterized.TestCase):

  def _scale_shape(self, scale: jax.Array | None) -> tuple[int, ...]:
    self.assertIsNotNone(scale)
    return scale.shape

  @parameterized.named_parameters(
      dict(
          testcase_name="per_channel",
          block_size=None,
          input_size=640,
          k_shards=1,
          expected=None,
      ),
      dict(
          testcase_name="divisible_unsharded",
          block_size=512,
          input_size=1024,
          k_shards=1,
          expected=512,
      ),
      dict(
          testcase_name="divisible_b128",
          block_size=128,
          input_size=640,
          k_shards=1,
          expected=128,
      ),
      dict(
          testcase_name="small_block_uses_gcd",
          block_size=128,
          input_size=640,
          k_shards=2,
          expected=64,
      ),
      dict(
          testcase_name="small_block_non_pow2_uses_gcd",
          block_size=192,
          input_size=512,
          k_shards=1,
          expected=64,
      ),
      dict(
          testcase_name="large_block_uses_gcd_256_on_768",
          block_size=512,
          input_size=768,
          k_shards=1,
          expected=256,
      ),
      dict(
          testcase_name="large_block_uses_gcd_256_on_1280",
          block_size=512,
          input_size=2560,
          k_shards=2,
          expected=256,
      ),
      dict(
          testcase_name="large_block_uses_gcd_512_on_1536",
          block_size=1024,
          input_size=1536,
          k_shards=1,
          expected=512,
      ),
      dict(
          testcase_name="tp2_padded_384",
          block_size=512,
          input_size=768,
          k_shards=2,
          expected=384,
      ),
      dict(
          testcase_name="local_384",
          block_size=512,
          input_size=384,
          k_shards=1,
          expected=384,
      ),
      dict(
          testcase_name="ep2_unpadded_640",
          block_size=512,
          input_size=640,
          k_shards=1,
          expected=640,
      ),
      dict(
          testcase_name="ep2_shared_320",
          block_size=512,
          input_size=640,
          k_shards=2,
          expected=320,
      ),
      dict(
          testcase_name="tp4_padded_256",
          block_size=512,
          input_size=1024,
          k_shards=4,
          expected=256,
      ),
      dict(
          testcase_name="tp8_narrow_128",
          block_size=512,
          input_size=1024,
          k_shards=8,
          expected=128,
      ),
      dict(
          testcase_name="custom_min_block_size_128",
          block_size=256,
          input_size=384,
          k_shards=1,
          min_block_size=128,
          expected=128,
      ),
  )
  def test_resolve_quant_block_size(
      self,
      *,
      block_size: int | None,
      input_size: int,
      k_shards: int,
      expected: int | None,
      min_block_size: int = 256,
  ):
    self.assertEqual(
        helper_inputs.resolve_quant_block_size(
            block_size,
            input_size,
            k_shards=k_shards,
            min_block_size=min_block_size,
        ),
        expected,
    )

  def test_resolve_quant_block_size_validation(self):
    with self.assertRaisesRegex(ValueError, "k_shards=0"):
      helper_inputs.resolve_quant_block_size(512, 640, k_shards=0)
    with self.assertRaisesRegex(ValueError, "k_shards=3"):
      helper_inputs.resolve_quant_block_size(512, 640, k_shards=3)
    with self.assertRaisesRegex(ValueError, "block_size must be positive"):
      helper_inputs.resolve_quant_block_size(0, 640)
    with self.assertRaisesRegex(ValueError, "min_block_size must be positive"):
      helper_inputs.resolve_quant_block_size(512, 640, min_block_size=0)

  def test_w2_block_size_derived_per_shard(self):
    tp2_shape = helper_shapes.MoEShape(
        "tp2_padded",
        num_experts=4,
        top_k=2,
        hidden_size=1024,
        intermediate_size=768,
        w_dtype=jnp.dtype(jnp.int4),
        w_quant_block_size=512,
        has_shared_expert=True,
    )
    inputs = helper_inputs.MoEInputs.generate(tp2_shape, 8)
    quantized = inputs.quantize(
        jnp.dtype(jnp.int4), 512, w2_k_shards=2, shared_w2_k_shards=2
    )
    self.assertEqual(self._scale_shape(quantized.w1_scale), (4, 2, 1, 1536))
    self.assertEqual(self._scale_shape(quantized.w2_scale), (4, 2, 1, 1024))
    self.assertEqual(
        self._scale_shape(quantized.w1_shared_scale), (1, 2, 1, 1536)
    )
    self.assertEqual(
        self._scale_shape(quantized.w2_shared_scale), (1, 2, 1, 1024)
    )

    # Unsharded 768 with b=512 uses gcd(768, 512)=256 (3 blocks).
    gcd_quantized = inputs.quantize(jnp.dtype(jnp.float8_e4m3fn), 512)
    self.assertEqual(self._scale_shape(gcd_quantized.w2_scale), (4, 3, 1, 1024))

    ep2_shape = dataclasses.replace(
        tp2_shape, name="ep2_unpadded", intermediate_size=640
    )
    ep2_inputs = helper_inputs.MoEInputs.generate(ep2_shape, 8)
    ep2_quantized = ep2_inputs.quantize(
        jnp.dtype(jnp.int4), 512, w2_k_shards=1, shared_w2_k_shards=2
    )
    self.assertEqual(self._scale_shape(ep2_quantized.w2_scale), (4, 1, 1, 1024))
    self.assertEqual(
        self._scale_shape(ep2_quantized.w2_shared_scale), (1, 2, 1, 1024)
    )

    # Small block (< 256) on shared_w2 per_shard=320 uses gcd(320, 128)=64.
    small_quantized = ep2_inputs.quantize(
        jnp.dtype(jnp.float4_e2m1fn), 128, w2_k_shards=1, shared_w2_k_shards=2
    )
    self.assertEqual(
        self._scale_shape(small_quantized.w2_scale), (4, 5, 1, 1024)
    )
    self.assertEqual(
        self._scale_shape(small_quantized.w2_shared_scale), (1, 10, 1, 1024)
    )


class AbstractInputsParityTest(parameterized.TestCase):

  def _assert_trees_match(self, abstract, concrete):
    abs_leaves, abs_treedef = jax.tree.flatten(abstract)
    con_leaves, con_treedef = jax.tree.flatten(concrete)
    self.assertEqual(abs_treedef, con_treedef)
    for a, c in zip(abs_leaves, con_leaves, strict=True):
      self.assertIsInstance(a, jax.ShapeDtypeStruct)
      self.assertEqual(a.shape, c.shape)
      self.assertEqual(a.dtype, c.dtype)

  @parameterized.named_parameters(
      ("bf16", None, None, 512, 1, 1, False, False, False),
      (
          "fp8_per_channel",
          jnp.float8_e4m3fn,
          None,
          512,
          1,
          1,
          False,
          True,
          False,
      ),
      (
          "fp8_subchannel",
          jnp.float8_e4m3fn,
          256,
          512,
          1,
          1,
          False,
          False,
          True,
      ),
      (
          "fp4_bias_shared",
          jnp.float4_e2m1fn,
          256,
          512,
          1,
          1,
          False,
          True,
          True,
      ),
      ("int4_derived_w2", jnp.int4, 512, 768, 2, 2, False, False, True),
      ("int4_derived_shared_w2", jnp.int4, 512, 640, 1, 2, False, False, True),
      ("block_scaled", jnp.float8_e4m3fn, None, 512, 2, 2, True, True, True),
      (
          "block_scaled_fp4",
          jnp.float4_e2m1fn,
          None,
          512,
          2,
          2,
          True,
          True,
          True,
      ),
  )
  def test_moe_inputs_abstract_matches_concrete(
      self,
      w_dtype,
      block_size,
      intermediate_size,
      w2_k_shards,
      shared_w2_k_shards,
      is_block_scaled,
      has_bias,
      has_shared,
  ):
    if is_block_scaled and not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    shape = helper_shapes.MoEShape(
        "parity",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=intermediate_size,
        w_dtype=None if w_dtype is None else jnp.dtype(w_dtype),
        w_quant_block_size=block_size,
        w_block_scaled=is_block_scaled,
        has_bias=has_bias,
        has_shared_expert=has_shared,
    )
    abstract = helper_inputs.MoEInputs.generate_abstract(shape, 8)
    concrete = helper_inputs.MoEInputs.generate(shape, 8)
    self._assert_trees_match(abstract, concrete)

    if w_dtype is not None:
      w_dtype = jnp.dtype(w_dtype)
      abstract_q = helper_inputs.MoEInputs.generate_abstract(
          shape,
          8,
          quantize=True,
          w2_k_shards=w2_k_shards,
          shared_w2_k_shards=shared_w2_k_shards,
      )
      lhs_dtype = None
      if is_block_scaled:
        lhs_dtype = helper_inputs.default_block_scaled_lhs_dtype(w_dtype)
      concrete_q = concrete.quantize(
          w_dtype,
          block_size,
          block_scaled=is_block_scaled,
          w2_k_shards=w2_k_shards,
          shared_w2_k_shards=shared_w2_k_shards,
          block_scaled_lhs_dtype=lhs_dtype,
      )
      self._assert_trees_match(abstract_q, concrete_q)

    if has_shared:
      self._assert_trees_match(
          helper_inputs.MoEInputs.generate_abstract(shape, 8, fold_shared=True),
          concrete.fold_shared_expert(),
      )

  def test_routing_abstract_matches_concrete(self):
    gating = helper_inputs.random_gating(jax.random.key(0), 16, 8)
    _, topk_indices = helper_inputs.top_k(gating, 2)
    concrete = helper_inputs.Routing.make_routing(
        topk_indices, 8, group_offset=2, num_local_experts=4
    )
    abstract = helper_inputs.Routing.make_abstract(
        16, 2, 8, group_offset=2, num_local_experts=4
    )
    self._assert_trees_match(abstract, concrete)


def _unpack_scales(
    packed: arg.ActivationWrapper[jax.Array],
) -> tuple[np.ndarray, np.ndarray]:
  """Splits compact `packed` into 2D payload and 2D f32 scale chunks."""
  raw = np.asarray(packed.data)
  n_logical = packed.spec.num_logical_chunks
  payload = raw[:, :n_logical]
  rows, cols = packed.spec.large_shape
  data = payload.reshape(rows, -1)[:, :cols]
  scale_chunks = raw[:, n_logical:]
  scales = np.ascontiguousarray(scale_chunks.transpose(0, 1, 3, 2)).view(
      np.float32
  )
  return data, scales.reshape(data.shape[0], -1)


def _dequantize_lane_strided(
    packed: arg.ActivationWrapper[jax.Array],
) -> np.ndarray:
  """Dequantizes lane-strided compact `packed` to 2D float32."""
  rows, cols = packed.spec.large_shape
  data, scales = _unpack_scales(packed)
  return (
      data.astype(np.float32).reshape(rows, -1, 128) * scales[:, None, :]
  ).reshape(rows, cols)


class ReferenceOfTest(absltest.TestCase):

  def test_accepts_jitted_match_and_test_fields(self):
    @jax.jit(static_argnames=("flag",))
    def my_op(x: jax.Array, *, flag: bool = False) -> jax.Array:
      return x if flag else x + 1

    @helper_reference.reference_of(my_op, test_fields={"bias"})
    @jax.jit(static_argnames=("flag", "bias"))
    def reference_my_op(
        x: jax.Array, *, flag: bool = False, bias: int = 0
    ) -> jax.Array:
      return (x if flag else x + 1) + bias

    np.testing.assert_array_equal(
        reference_my_op(jnp.array([1]), flag=True, bias=2), jnp.array([3])
    )

  def test_rejects_name_and_return_annotation_mismatches(self):
    def op_a(x: int) -> int:
      return x

    def xla_op_a(x: int) -> int:
      return x

    with self.assertRaisesRegex(ValueError, "must be named 'reference_op_a'"):
      helper_reference.reference_of(op_a)(xla_op_a)

    def reference_op_a(x: int) -> float:
      return float(x)

    with self.assertRaisesRegex(ValueError, "return annotation"):
      helper_reference.reference_of(op_a)(reference_op_a)

  def test_rejects_mismatched_parameters(self):
    def op_order(a: int, b: int = 1, *, flag: bool = False) -> int:
      return a + b + int(flag)

    def reference_op_order(
        b: int = 1, a: int = 0, *, flag: bool = False
    ) -> int:
      return a + b + int(flag)

    with self.assertRaisesRegex(ValueError, "must match op_order signature"):
      helper_reference.reference_of(op_order)(reference_op_order)

    def op_kind(a: int, *, flag: bool = False) -> int:
      return a + int(flag)

    def reference_op_kind(a: int, flag: bool = False) -> int:
      return a + int(flag)

    with self.assertRaisesRegex(ValueError, "must match op_kind signature"):
      helper_reference.reference_of(op_kind)(reference_op_kind)

    def op_default(a: int, b: int = 1) -> int:
      return a + b

    def reference_op_default(a: int, b: int = True) -> int:
      return a + int(b)

    with self.assertRaisesRegex(ValueError, "must match op_default signature"):
      helper_reference.reference_of(op_default)(reference_op_default)

    def op_type(a: int) -> int:
      return a

    def reference_op_type(a: float) -> int:
      return int(a)

    with self.assertRaisesRegex(ValueError, "must match op_type signature"):
      helper_reference.reference_of(op_type)(reference_op_type)

  def test_rejects_invalid_test_fields(self):
    def op_a(a: int, *, scale: int = 1) -> int:
      return a * scale

    with self.assertRaisesRegex(ValueError, "Duplicate test_fields"):
      helper_reference.reference_of(op_a, test_fields=("extra", "extra"))

    with self.assertRaisesRegex(ValueError, "already exist on op_a"):
      helper_reference.reference_of(op_a, test_fields={"scale"})

    def reference_op_a(a: int, *, scale: int = 1) -> int:
      return a * scale

    with self.assertRaisesRegex(ValueError, "Unknown test_fields"):
      helper_reference.reference_of(op_a, test_fields={"missing"})(
          reference_op_a
      )

    def op_pos(a: int, *, scale: int = 1) -> int:
      return a * scale

    def reference_op_pos(a: int, *, extra: int = 0, scale: int = 1) -> int:
      return a * scale + extra

    with self.assertRaisesRegex(ValueError, "must appear at the end"):
      helper_reference.reference_of(op_pos, test_fields={"extra"})(
          reference_op_pos
      )

    def op_kw(a: int) -> int:
      return a

    def reference_op_kw(a: int, extra: int = 0) -> int:
      return a + extra

    with self.assertRaisesRegex(ValueError, "must be keyword-only"):
      helper_reference.reference_of(op_kw, test_fields={"extra"})(
          reference_op_kw
      )

    def op_req(a: int, *, scale: int = 1) -> int:
      return a * scale

    def reference_op_req(a: int, *, scale: int = 1, extra: int) -> int:
      return a * scale + extra

    with self.assertRaisesRegex(ValueError, "must have a default value"):
      helper_reference.reference_of(op_req, test_fields={"extra"})(
          reference_op_req
      )


class ReferenceInputPackTest(parameterized.TestCase):

  @parameterized.product(
      shape=[(5, 512), (32, 1024)],
      dtype=[jnp.bfloat16, jnp.float32, jnp.int8, jnp.float8_e4m3fn],
  )
  def test_unquantized_matches_reshape(
      self, shape: tuple[int, int], dtype: jnp.dtype
  ):
    if jnp.issubdtype(dtype, jnp.integer):
      info = jnp.iinfo(dtype)
      x = jax.random.randint(
          jax.random.key(0), shape, info.min, info.max, dtype=dtype
      )
    else:
      x = jax.random.normal(jax.random.key(0), shape, jnp.float32).astype(dtype)
    packed = helper_reference.reference_input_pack(
        x, plan=pack_plan.InputPackPlan(tile_rows=16)
    )
    expected_shape = layout_util.to_compact_shape(shape, x.dtype)
    self.assertEqual(packed.data.shape, expected_shape)
    self.assertEqual(packed.data.dtype, x.dtype)
    self.assertIsNone(packed.scale)
    self.assertEqual(
        packed.spec,
        spec.ActivationSpec(shape[0], shape[1], x.dtype, quant=None),
    )
    helper_assert.assert_bit_exact(packed.data, x.reshape(expected_shape))

  @parameterized.named_parameters(
      dict(testcase_name="rowwise", cols=1024, block_size=1024),
      dict(testcase_name="block_256", cols=1536, block_size=256),
      dict(testcase_name="non_dividing_block", cols=1536, block_size=1024),
      dict(testcase_name="multi_scale_chunk", cols=16896, block_size=128),
  )
  def test_subchannel_quantized(self, cols: int, block_size: int):
    rows = 8
    x = jax.random.normal(jax.random.key(1), (rows, cols), dtype=jnp.float32)
    x = x.at[0].set(0)
    # Float32 max 3.49 gives raw scale 3.49 / 448 with byte 2 == 0xFF (fp8 NaN).
    x = x.at[1].multiply(0.5).at[1, 0].set(3.49)
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=block_size),
    )
    packed = helper_reference.reference_input_pack(x, fmt)
    expected_quant = spec.SubchannelQuantSpec(
        block_size=block_size,
        is_replicated_scale=block_size == cols,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    self.assertEqual(packed.spec.quant, expected_quant)
    data, scales = _unpack_scales(packed)
    expected_nan_byte_scale = np.float32(3.49) / np.float32(448.0)
    self.assertIn(
        0xFF, np.array([scales[1, 0]], dtype=np.float32).view(np.uint8)
    )
    helper_assert.assert_close(
        scales[1, 0], expected_nan_byte_scale, rtol=1e-6, atol=0.0
    )
    num_blocks = (cols + block_size - 1) // block_size
    if expected_quant.is_replicated_scale:
      helper_assert.assert_bit_exact(
          scales, np.broadcast_to(scales[:, :1], scales.shape)
      )
    col_scales = np.repeat(scales[:, :num_blocks], block_size, axis=1)[:, :cols]
    dequant = data.astype(np.float32) * col_scales
    helper_assert.assert_close(
        dequant, np.asarray(x, np.float32), rtol=0.07, atol=1e-4
    )

  @parameterized.parameters(1024, 512)
  def test_lane_strided_quantized(self, block_col_size: int):
    rows, cols = 8, 1024
    num_blocks = cols // block_col_size
    x = jax.random.normal(jax.random.key(2), (rows, cols), dtype=jnp.float32)
    x = x.at[0].set(0)
    x = x.at[1].multiply(0.5).at[1, 0].set(3.49)
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.LaneStrided(block_col_size=block_col_size),
    )
    packed = helper_reference.reference_input_pack(x, fmt)
    self.assertEqual(
        packed.spec.quant,
        spec.LaneStridedQuantSpec(block_col_size=block_col_size),
    )
    self.assertEqual(packed.spec.num_scale_chunks, num_blocks)
    raw_u = helper_bitcast.bitcast(packed.data, jnp.uint8)
    blocks = raw_u.reshape(rows, num_blocks, -1, 4, 128)
    scale_bytes = blocks[:, :, -1]
    scales = np.asarray(
        helper_bitcast.bitcast(jnp.swapaxes(scale_bytes, 2, 3), jnp.float32)
    )
    self.assertEqual(scales.shape, (rows, num_blocks, 128))
    expected_nan_byte_scale = np.float32(3.49) / np.float32(448.0)
    self.assertIn(
        0xFF, np.array([scales[1, 0, 0]], dtype=np.float32).view(np.uint8)
    )
    helper_assert.assert_close(
        scales[1, 0, 0], expected_nan_byte_scale, rtol=1e-6, atol=0.0
    )
    data = np.asarray(
        helper_bitcast.bitcast(blocks[:, :, :-1], packed.data.dtype), np.float32
    ).reshape(rows, num_blocks, -1, 128)
    dequant = (data * scales[:, :, None, :]).reshape(rows, cols)
    helper_assert.assert_close(
        dequant, np.asarray(x, np.float32), rtol=0.07, atol=1e-4
    )


class ReferenceOutputReduceUnpackTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bf16_sharded", None, True, jnp.float32),
      ("fp8_rowwise_sharded", 1024, True, jnp.bfloat16),
      ("fp8_sub_row", 512, False, jnp.float32),
  )
  def test_reduces_and_ignores_inactive_nan_rows(
      self,
      block_col_size: int | None,
      sharded: bool,
      out_dtype: jax.typing.DTypeLike,
  ):
    num_tokens, topk, hidden_size, num_experts = 12, 4, 1024, 8
    k_gate, k_rows = jax.random.split(jax.random.key(3))
    gating = helper_inputs.random_gating(k_gate, num_tokens, num_experts)
    weights, indices = helper_inputs.top_k(gating, topk)
    rows = jax.random.normal(
        k_rows, (num_tokens * topk, hidden_size), jnp.bfloat16
    )

    fmt = None
    if block_col_size is not None:
      fmt = out_format_lib.ActivationFormat(
          dtype=jnp.float8_e4m3fn,
          quant=out_format_lib.LaneStrided(block_col_size=block_col_size),
      )
    clean = helper_reference.reference_input_pack(rows, fmt)

    if sharded:
      group_offset, num_local = jnp.array([4], dtype=jnp.int32), 4
      w_local = helper_reference.local_pick_weights(
          weights, indices, group_offset, num_local
      )
      valid = w_local.reshape(-1) != 0
      rows_in = arg.ActivationWrapper(
          data=helper_inputs.poison_inactive_rows(clean.data, valid),
          scale=None,
          spec=clean.spec,
      )
      actual = helper_reference.reference_output_reduce_unpack(
          rows_in,
          weights,
          indices,
          group_offset,
          num_local,
          out_dtype=out_dtype,
          plan=combine_plan.OutputReducePlan(),
      )
      eff_weights = np.asarray(w_local, np.float32)
    else:
      actual = helper_reference.reference_output_reduce_unpack(
          clean, weights, out_dtype=out_dtype
      )
      eff_weights = np.asarray(weights, np.float32)

    expected = (
        np.asarray(rows, np.float32).reshape(num_tokens, topk, hidden_size)
        * eff_weights[:, :, None]
    ).sum(axis=1)
    expected = jnp.asarray(expected, dtype=out_dtype)
    self.assertEqual(actual.dtype, jnp.dtype(out_dtype))
    rtol = 0.07 if block_col_size is not None else 1e-2
    atol = rtol * max(float(np.abs(expected).max()), 1e-2)
    helper_assert.assert_close(actual, expected, rtol=rtol, atol=atol)


class ReferenceRoutingGmmTest(parameterized.TestCase):

  def _make_problem(
      self,
      *,
      num_tokens: int = 16,
      num_experts: int = 8,
      topk: int = 2,
      hidden_size: int = 512,
      intermediate_size: int = 512,
      num_skipped: int = 0,
  ):
    shape = helper_shapes.MoEShape(
        "ref_gmm",
        num_experts=num_experts,
        top_k=topk,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        has_bias=True,
    )
    inputs = helper_inputs.MoEInputs.generate(
        shape, num_tokens, num_skipped=num_skipped, has_bias=True
    )
    _, topk_indices = helper_inputs.top_k(inputs.gating_output, topk)
    routing = helper_inputs.Routing.make_routing(topk_indices, num_experts)
    w1 = arg.SingleWeightWrapper.create(
        inputs.w1, bias=inputs.w1_bias, fused_gate_up=True
    )
    w2 = arg.SingleWeightWrapper.create(inputs.w2, bias=inputs.w2_bias)
    return inputs.hidden_states, w1, w2, routing

  @parameterized.named_parameters(
      ("direct_w1", False, False, False, 0),
      ("gather_w1_offset", True, False, False, 4),
      ("scatter_w2", False, True, True, 0),
      ("gather_scatter_w2_offset", True, True, True, 4),
  )
  def test_direct_and_local_modes_match_full_reference(
      self,
      use_gather: bool,
      use_scatter: bool,
      with_w2: bool,
      group_offset: int,
  ):
    x, w1_all, w2_all, full_routing = self._make_problem()
    num_local = 4
    shard_routing = helper_inputs.Routing.make_routing(
        full_routing.topk_indices,
        num_experts=8,
        group_offset=group_offset,
        num_local_experts=num_local,
    )
    s = slice(group_offset, group_offset + num_local)
    assert w1_all.bias is not None and w2_all.bias is not None
    w1_local = arg.SingleWeightWrapper.create(
        w1_all.weight[s], bias=w1_all.bias[s], fused_gate_up=True
    )
    w2_local = None
    if with_w2:
      w2_local = arg.SingleWeightWrapper.create(
          w2_all.weight[s], bias=w2_all.bias[s]
      )

    x_sorted = x[full_routing.gather_indices]
    full_out = helper_reference.reference_routing_gmm(
        helper_reference.reference_input_pack(x_sorted),
        w1_all,
        full_routing.group_sizes,
        w2=w2_all if with_w2 else None,
        fuse_act="silu",
        custom_plan=gmm_plan.RoutingGmmPlan(),
    )
    full_large = full_out.data.reshape(full_out.spec.large_shape)

    x_in = helper_reference.reference_input_pack(x if use_gather else x_sorted)
    shard_out = helper_reference.reference_routing_gmm(
        x_in,
        w1_local,
        w2=w2_local,
        gather=shard_routing.gather if use_gather else None,
        scatter=shard_routing.scatter if use_scatter else None,
        fuse_act="silu",
        **shard_routing.kernel_kwargs,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    shard_large = shard_out.data.reshape(shard_out.spec.large_shape)
    written = (
        shard_routing.scattered_rows
        if use_scatter
        else shard_routing.sorted_rows
    )
    helper_assert.assert_close(
        shard_large[written],
        full_large[shard_routing.sorted_rows],
        rtol=1e-3,
        atol=1e-3,
    )
    # Rows outside this shard's local experts remain zero.
    mask = np.ones(shard_large.shape[0], dtype=bool)
    mask[np.asarray(written)] = False
    np.testing.assert_array_equal(np.asarray(shard_large)[mask], 0)

  def test_prequantized_x_and_quantized_out_format(self):
    x, w1, w2, routing = self._make_problem()
    x_bf16 = helper_reference.reference_input_pack(x)
    x_fp8 = helper_reference.reference_input_pack(
        x,
        out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn,
            quant=out_format_lib.Subchannel(block_size=256),
        ),
    )
    fp8_out_fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
    )
    out_bf16 = helper_reference.reference_routing_gmm(
        x_bf16,
        w1,
        routing.group_sizes,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
    )
    out_fp8 = helper_reference.reference_routing_gmm(
        x_fp8,
        w1,
        routing.group_sizes,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        out_format=fp8_out_fmt,
    )
    self.assertEqual(out_fp8.spec.dtype, jnp.float8_e4m3fn)
    self.assertEqual(
        out_fp8.spec.quant, spec.LaneStridedQuantSpec(block_col_size=512)
    )
    deq = _dequantize_lane_strided(out_fp8)
    expected = np.asarray(
        out_bf16.data.reshape(out_bf16.spec.large_shape), np.float32
    )
    helper_assert.assert_close(
        deq, expected, rtol=1e-1, atol=1e-1 * float(np.abs(expected).max())
    )

  @parameterized.named_parameters(
      ("bf16_empty_shard", False, True),
      ("fp8_out", True, False),
  )
  def test_remote_scatter_matches_local_scatter(
      self, quant_out: bool, skip_last_shard: bool
  ):
    ep = min(4, jax.device_count())
    mesh = sharding.Mesh(np.array(jax.devices()[:ep]), ("ep",))
    x, w1, w2, routing = self._make_problem(
        num_tokens=16,
        num_experts=8,
        topk=2,
        num_skipped=(8 // ep) if skip_last_shard and ep > 1 else 0,
    )
    x_compact = helper_reference.reference_input_pack(x)
    out_fmt = None
    if quant_out:
      out_fmt = out_format_lib.ActivationFormat(
          dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
      )
    expected = helper_reference.reference_routing_gmm(
        x_compact,
        w1,
        routing.group_sizes,
        w2=w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        out_format=out_fmt,
    )

    group_offsets = jnp.arange(0, 8, 8 // ep, dtype=jnp.int32)
    pspec = sharding.PartitionSpec

    def run_shard(
        x_in,
        w1_w,
        w1_b,
        w2_w,
        w2_b,
        group_sizes,
        offset,
        gather_idx,
        scatter_idx,
    ):
      return helper_reference.reference_routing_gmm(
          x_in,
          arg.SingleWeightWrapper.create(w1_w, bias=w1_b, fused_gate_up=True),
          group_sizes,
          w2=arg.SingleWeightWrapper.create(w2_w, bias=w2_b),
          group_offset=offset,
          gather=arg.RoutingWrapper.create(gather_idx),
          scatter=arg.RoutingWrapper.create(scatter_idx, remote_axis="ep"),
          fuse_act="silu",
          out_format=out_fmt,
      ).data

    actual = jax.jit(
        jax.shard_map(
            run_shard,
            mesh=mesh,
            in_specs=(
                pspec(),
                pspec("ep"),
                pspec("ep"),
                pspec("ep"),
                pspec("ep"),
                pspec(),
                pspec("ep"),
                pspec(),
                pspec(),
            ),
            out_specs=pspec("ep"),
            check_vma=False,
        )
    )(
        x_compact,
        w1.weight,
        w1.bias,
        w2.weight,
        w2.bias,
        routing.group_sizes,
        group_offsets,
        routing.gather_indices,
        routing.sorted_to_flat,
    )
    self.assertEqual(actual.shape, expected.data.shape)
    self.assertEqual(actual.dtype, expected.data.dtype)
    if quant_out:
      actual_wrapped = arg.ActivationWrapper(
          data=actual, scale=None, spec=expected.spec
      )
      _, actual_scales = _unpack_scales(actual_wrapped)
      _, expected_scales = _unpack_scales(expected)
      helper_assert.assert_close(
          actual_scales, expected_scales, rtol=5e-3, atol=1e-6
      )
      # Sharded vs. unsharded f32 sums can straddle an fp8_e4m3fn midpoint,
      # differing by up to 1 fp8 ULP (12.5%).
      helper_assert.assert_close(
          _dequantize_lane_strided(actual_wrapped),
          _dequantize_lane_strided(expected),
          rtol=0.13,
          atol=1e-3,
      )
    else:
      helper_assert.assert_close(
          actual.reshape(expected.spec.large_shape),
          expected.data.reshape(expected.spec.large_shape),
          rtol=1e-2,
          atol=1e-3,
      )

  def test_remote_gather_raises(self):
    x, w1, _, routing = self._make_problem()
    with self.assertRaisesRegex(NotImplementedError, "Remote gather"):
      helper_reference.reference_routing_gmm(
          helper_reference.reference_input_pack(x),
          w1,
          routing.group_sizes,
          gather=arg.RoutingWrapper.create(
              routing.gather_indices, remote_axis="ep"
          ),
      )

  @parameterized.product(
      with_w2=[False, True],
      carrier_dtype=[jnp.float4_e2m1fn, jnp.int8],
  )
  def test_carrier_weight_bitcast_matches_native(
      self, with_w2: bool, carrier_dtype: jax.typing.DTypeLike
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
        "ref_gmm_int4",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
        w_dtype=jnp.dtype(jnp.int4),
        w_quant_block_size=128,
    )
    inputs = helper_inputs.MoEInputs.generate(shape, 8).quantize(
        jnp.dtype(jnp.int4), 128
    )
    _, topk_indices = helper_inputs.top_k(inputs.gating_output, 2)
    routing = helper_inputs.Routing.make_routing(topk_indices, 4)
    x_packed = helper_reference.reference_input_pack(inputs.hidden_states)

    w1_native = arg.SingleWeightWrapper.create(
        inputs.w1, inputs.w1_scale, fused_gate_up=with_w2
    )
    w1_carrier = arg.SingleWeightWrapper.create(
        _pack_carrier(inputs.w1),
        inputs.w1_scale,
        fused_gate_up=with_w2,
        logical_weight_dtype=jnp.int4,
    )
    w2_native = None
    w2_carrier = None
    if with_w2:
      w2_native = arg.SingleWeightWrapper.create(inputs.w2, inputs.w2_scale)
      w2_carrier = arg.SingleWeightWrapper.create(
          _pack_carrier(inputs.w2),
          inputs.w2_scale,
          logical_weight_dtype=jnp.int4,
      )
    kwargs = dict(
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu" if with_w2 else None,
    )
    expected = helper_reference.reference_routing_gmm(
        x_packed, w1_native, routing.group_sizes, w2=w2_native, **kwargs
    )
    actual = helper_reference.reference_routing_gmm(
        x_packed, w1_carrier, routing.group_sizes, w2=w2_carrier, **kwargs
    )
    np.testing.assert_array_equal(actual.data, expected.data)


if __name__ == "__main__":
  jax.config.update("jax_num_cpu_devices", 4)
  absltest.main()
