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

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import spec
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

  def test_reference_gmm_block_scaled_compact_and_prepared_scales_match(self):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(0), 5)
    x_sorted = jax.random.normal(k1, (12, 512), dtype=jnp.bfloat16)
    group_sizes = jnp.array([5, 7], dtype=jnp.int32)
    w1_f32 = jax.random.normal(k2, (2, 512, 256), dtype=jnp.float32) / 10
    w2_f32 = jax.random.normal(k3, (2, 128, 512), dtype=jnp.float32) / 10
    b1 = jax.random.normal(k4, (2, 1, 256), dtype=jnp.bfloat16) / 10
    b2 = jax.random.normal(k5, (2, 1, 512), dtype=jnp.bfloat16) / 10

    w1_q, s1 = block_scaled.quantize(w1_f32, jnp.float8_e4m3fn)
    w2_q, s2 = block_scaled.quantize(w2_f32, jnp.float8_e5m2)
    s1_pad = block_scaled.prepare_scales(s1, 512)
    s2_pad = block_scaled.prepare_scales(s2, 128)

    out_compact = helper_reference.reference_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w1_q, s1, b1, fused_gate_up=True),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_q, s2, b2),
        fuse_act="silu",
    )
    out_padded = helper_reference.reference_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(w1_q, s1_pad, b1, fused_gate_up=True),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_q, s2_pad, b2),
        fuse_act="silu",
    )
    out_unquant = helper_reference.reference_gmm(
        x_sorted,
        arg.SingleWeightWrapper.create(
            w1_f32.astype(jnp.bfloat16), bias=b1, fused_gate_up=True
        ),
        group_sizes,
        w2=arg.SingleWeightWrapper.create(w2_f32.astype(jnp.bfloat16), bias=b2),
        fuse_act="silu",
    )
    np.testing.assert_array_equal(out_compact, out_padded)
    np.testing.assert_allclose(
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
    np.testing.assert_array_equal(out_compact, out_padded)
    np.testing.assert_allclose(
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
      ("bf16", None, None, False, False, False),
      ("fp8_per_channel", jnp.float8_e4m3fn, None, False, True, False),
      ("fp8_subchannel", jnp.float8_e4m3fn, 256, False, False, True),
      ("fp4_bias_shared", jnp.float4_e2m1fn, 256, False, True, True),
      ("block_scaled", jnp.float8_e4m3fn, None, True, True, True),
  )
  def test_moe_inputs_abstract_matches_concrete(
      self, w_dtype, block_size, is_block_scaled, has_bias, has_shared
  ):
    if is_block_scaled and not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    shape = helper_shapes.MoEShape(
        "parity",
        num_experts=4,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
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
      w2_k_shards = 2 if is_block_scaled else 1
      abstract_q = helper_inputs.MoEInputs.generate_abstract(
          shape, 8, quantize=True, w2_k_shards=w2_k_shards
      )
      concrete_q = concrete.quantize(
          w_dtype,
          block_size,
          block_scaled=is_block_scaled,
          w2_k_shards=w2_k_shards,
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
  data = payload.reshape(layout_util.to_large_shape(payload.shape))
  scale_chunks = raw[:, n_logical:]
  scales = np.ascontiguousarray(scale_chunks.transpose(0, 1, 3, 2)).view(
      np.float32
  )
  return data, scales.reshape(data.shape[0], -1)


class XlaInputPackTest(parameterized.TestCase):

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
    packed = helper_reference.xla_input_pack(x)
    expected_shape = layout_util.to_compact_shape(shape, x.dtype)
    self.assertEqual(packed.data.shape, expected_shape)
    self.assertEqual(packed.data.dtype, x.dtype)
    self.assertIsNone(packed.scale)
    self.assertEqual(
        packed.spec,
        spec.ActivationSpec(shape[0], shape[1], x.dtype, quant=None),
    )
    uint_dtype = np.dtype(f"uint{x.dtype.itemsize * 8}")
    np.testing.assert_array_equal(
        np.asarray(packed.data).view(uint_dtype),
        np.asarray(x.reshape(expected_shape)).view(uint_dtype),
    )

  @parameterized.named_parameters(
      dict(testcase_name="rowwise", cols=1024, block_size=1024),
      dict(testcase_name="block_256", cols=1536, block_size=256),
      dict(testcase_name="non_dividing_block", cols=1536, block_size=1024),
      dict(testcase_name="multi_scale_chunk", cols=16896, block_size=128),
  )
  def test_subchannel_quantized(self, cols: int, block_size: int):
    rows = 8
    x = jax.random.normal(jax.random.key(1), (rows, cols), dtype=jnp.bfloat16)
    x = x.at[0].set(0)
    # Row max 3.49 yields an f32 scale containing a 0xFF (fp8 NaN) byte.
    x = x.at[1].multiply(0.5).at[1, 0].set(3.49)
    quant = spec.SubchannelQuantSpec(
        block_size=block_size, is_replicated_scale=block_size == cols
    )
    packed = helper_reference.xla_input_pack(
        x, out_dtype=jnp.float8_e4m3fn, quant=quant
    )
    data, scales = _unpack_scales(packed)
    num_blocks = (cols + block_size - 1) // block_size
    if quant.is_replicated_scale:
      np.testing.assert_array_equal(
          scales, np.broadcast_to(scales[:, :1], scales.shape)
      )
    col_scales = np.repeat(scales[:, :num_blocks], block_size, axis=1)[:, :cols]
    dequant = data.astype(np.float32) * col_scales
    np.testing.assert_allclose(
        dequant, np.asarray(x, np.float32), rtol=0.07, atol=1e-4
    )

  @parameterized.parameters(1024, 512)
  def test_lane_strided_quantized(self, block_col_size: int):
    rows, cols = 8, 1024
    num_blocks = cols // block_col_size
    x = jax.random.normal(jax.random.key(2), (rows, cols), dtype=jnp.bfloat16)
    x = x.at[0].set(0)
    quant = spec.LaneStridedQuantSpec(block_col_size=block_col_size)
    packed = helper_reference.xla_input_pack(
        x, out_dtype=jnp.float8_e4m3fn, quant=quant
    )
    self.assertEqual(packed.spec.quant, quant)
    self.assertEqual(packed.spec.num_scale_chunks, num_blocks)
    blocks = packed.data.reshape(rows, num_blocks, -1, 4, 128)
    scale_bytes = jax.lax.bitcast_convert_type(blocks, jnp.uint8)[:, :, -1]
    scales = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.swapaxes(scale_bytes, 2, 3), jnp.float32
        )
    )
    self.assertEqual(scales.shape, (rows, num_blocks, 128))
    data = np.asarray(blocks[:, :, :-1], np.float32).reshape(
        rows, num_blocks, -1, 128
    )
    dequant = (data * scales[:, :, None, :]).reshape(rows, cols)
    np.testing.assert_allclose(
        dequant, np.asarray(x, np.float32), rtol=0.07, atol=1e-4
    )


if __name__ == "__main__":
  absltest.main()
