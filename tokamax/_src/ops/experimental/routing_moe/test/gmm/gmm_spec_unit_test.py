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
"""Unit tests for RoutingGmmSpec."""

import dataclasses

from absl.testing import absltest
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


def _make_spec(
    num_tokens: int,
    *,
    with_down: bool = False,
) -> gmm_spec_lib.RoutingGmmSpec:
  """Builds a RoutingGmmSpec for a 512-expert, top-10 MoE layer."""
  num_experts, ep_size, top_k, size_k = 512, 4, 10, 2560
  size_n = 1536 if with_down else 1280
  x = spec.ActivationSpec(
      row_size=num_tokens,
      col_size=size_k,
      dtype=jnp.dtype(jnp.bfloat16),
      quant=None,
  )

  def weight_spec(
      in_size: int, out_size: int, *, fused_gate_up: bool = False
  ) -> spec.WeightSpec:
    return spec.WeightSpec(
        group_size=num_experts // ep_size,
        in_size=in_size,
        out_size=out_size,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec.SubchannelQuantSpec(
            block_size=in_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=fused_gate_up,
    )

  w = weight_spec(size_k, size_n, fused_gate_up=with_down)
  w2 = weight_spec(size_n // 2, size_k) if with_down else None
  routed_rows = num_tokens * top_k
  return gmm_spec_lib.RoutingGmmSpec(
      x=x,
      w=w,
      w2=w2,
      gather=spec.RoutingSpec(num_indices=routed_rows, remote_axis=None),
      scatter=spec.RoutingSpec(num_indices=routed_rows, remote_axis=None),
      num_global_groups=num_experts,
      fuse_act="silu" if with_down else None,
      size_ep=1,
      size_row_group=routed_rows,
  )


class RoutingGmmSpecTest(absltest.TestCase):

  def test_derived_sizes_single_and_two_stage(self):
    single = _make_spec(8, with_down=False)
    self.assertEqual(single.size_k, 2560)
    self.assertIsNone(single.size_k2)
    self.assertEqual(single.size_out_m, 80)
    self.assertEqual(single.size_out_n, 1280)
    self.assertEqual(single.size_local_groups, 128)
    self.assertFalse(single.is_fused_act)

    fused = _make_spec(8, with_down=True)
    self.assertEqual(fused.size_k, 2560)
    self.assertEqual(fused.size_k2, 768)
    self.assertEqual(fused.size_out_m, 80)
    self.assertEqual(fused.size_out_n, 2560)
    self.assertTrue(fused.is_fused_act)

  def test_has_routed_io_reflects_gather_and_scatter(self):
    routed = _make_spec(8)
    self.assertTrue(routed.has_routed_io)
    self.assertTrue(dataclasses.replace(routed, scatter=None).has_routed_io)
    scatter_only = dataclasses.replace(
        routed,
        gather=None,
        scatter=spec.RoutingSpec(num_indices=8, remote_axis=None),
    )
    self.assertTrue(scatter_only.has_routed_io)
    direct = dataclasses.replace(routed, gather=None, scatter=None)
    self.assertFalse(direct.has_routed_io)

  def test_validation_rejects_mismatched_specs(self):
    base = _make_spec(8, with_down=True)
    bad_x = dataclasses.replace(base.x, col_size=512)
    with self.assertRaisesRegex(ValueError, "must match w in_size"):
      dataclasses.replace(base, x=bad_x)

    with self.assertRaisesRegex(ValueError, "requires a remote scatter"):
      dataclasses.replace(base, size_ep=2)

    bad_scatter = spec.RoutingSpec(num_indices=79, remote_axis=None)
    with self.assertRaisesRegex(ValueError, "scatter must map every computed"):
      dataclasses.replace(base, scatter=bad_scatter)

  def test_subchannel_weight_spec_scale_dtype(self):
    subchannel = _make_spec(8, with_down=False).w
    self.assertEqual(subchannel.scale_dtype, jnp.dtype(jnp.float32))


class SubchannelQuantSpecTest(absltest.TestCase):

  def test_rejects_unvalidated_scale_dtype(self):
    with self.assertRaisesRegex(ValueError, "scale_dtype"):
      spec.SubchannelQuantSpec(
          block_size=16,
          is_replicated_scale=False,
          scale_dtype=jnp.dtype(jnp.float16),
      )

  def test_activation_rejects_non_f32_scale_dtype(self):
    quant = spec.SubchannelQuantSpec(
        block_size=128,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    with self.assertRaisesRegex(ValueError, "scale_dtype"):
      spec.ActivationSpec(
          row_size=8, col_size=256, dtype=jnp.dtype(jnp.bfloat16), quant=quant
      )

  def test_weight_rejects_global_scale_without_subchannel_quant(self):
    for quant in (
        None,
        spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False),
    ):
      with self.assertRaisesRegex(ValueError, "has_global_scale"):
        spec.WeightSpec(
            group_size=4,
            in_size=512,
            out_size=64,
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=quant,
            has_bias=False,
            has_global_scale=True,
            fused_gate_up=False,
        )


def _block_scaled_weight_spec(
    *,
    in_size: int = 512,
    scale_rows: int = 32,
    dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> spec.WeightSpec:
  return spec.WeightSpec(
      group_size=4,
      in_size=in_size,
      out_size=64,
      dtype=jnp.dtype(dtype),
      quant=spec.BlockScaledQuantSpec(
          scale_rows=scale_rows, decontiguize=False
      ),
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=False,
  )


def _e8m0(shape: tuple[int, ...]) -> jax.Array:
  return jax.lax.bitcast_convert_type(
      jnp.full(shape, 127, jnp.uint8), jnp.float8_e8m0fnu
  )


class BlockScaledWeightSpecTest(absltest.TestCase):

  def test_scale_shape_and_dtype(self):
    w = _block_scaled_weight_spec(scale_rows=64, dtype=jnp.float8_e5m2)
    self.assertEqual(w.scale_dtype, jnp.dtype(jnp.float8_e8m0fnu))
    self.assertEqual(w.scale_shape, (4, 64, 64))

  def test_rejects_non_positive_scale_rows(self):
    for bad_rows in (0, -4):
      with self.assertRaisesRegex(ValueError, "scale_rows must be positive"):
        spec.BlockScaledQuantSpec(scale_rows=bad_rows, decontiguize=False)

  def test_rejects_unsupported_dtype(self):
    for bad_dtype in (jnp.bfloat16, jnp.int4, jnp.int8):
      with self.assertRaisesRegex(ValueError, "requires dtype in"):
        _block_scaled_weight_spec(dtype=bad_dtype)

  def test_accepts_float4_e2m1fn_and_carrier(self):
    w = _block_scaled_weight_spec(scale_rows=32, dtype=jnp.float4_e2m1fn)
    self.assertEqual(w.scale_dtype, jnp.dtype(jnp.float8_e8m0fnu))
    self.assertEqual(w.scale_shape, (4, 32, 64))
    scale = _e8m0((4, 32, 64))
    native = arg.SingleWeightWrapper.create(
        jnp.zeros((4, 512, 64), dtype=jnp.float4_e2m1fn), scale
    )
    self.assertEqual(native.spec.dtype, jnp.dtype(jnp.float4_e2m1fn))
    self.assertEqual(native.spec.in_size, 512)
    packed = arg.SingleWeightWrapper.create(
        jnp.zeros((4, 256, 64), dtype=jnp.uint8),
        scale,
        logical_weight_dtype=jnp.float4_e2m1fn,
    )
    self.assertEqual(packed.spec.dtype, jnp.dtype(jnp.float4_e2m1fn))
    self.assertEqual(packed.spec.in_size, 512)

  def test_wrapper_infers_spec_from_3d_scales(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    for rows in (32, 64):
      scale = _e8m0((4, rows, 64))
      wrapped = arg.SingleWeightWrapper.create(weight, scale)
      self.assertEqual(
          wrapped.spec.quant,
          spec.BlockScaledQuantSpec(scale_rows=rows, decontiguize=False),
      )
      self.assertEqual(wrapped.spec.scale_shape, (4, rows, 64))

  def test_wrapper_create_with_explicit_quant_validates_shape(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    explicit_quant = spec.BlockScaledQuantSpec(
        scale_rows=32, decontiguize=False
    )
    wrapped = arg.SingleWeightWrapper.create(
        weight, _e8m0((4, 32, 64)), quant=explicit_quant
    )
    self.assertEqual(wrapped.spec.quant, explicit_quant)
    with self.assertRaisesRegex(ValueError, "Weight scale must have shape"):
      arg.SingleWeightWrapper.create(
          weight, _e8m0((4, 64, 64)), quant=explicit_quant
      )

  def test_wrapper_rejects_non_e8m0_3d_scale(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    with self.assertRaisesRegex(ValueError, "must have dtype float8_e8m0fnu"):
      arg.SingleWeightWrapper.create(
          weight, jnp.ones((4, 32, 64), dtype=jnp.float32)
      )

  def test_wrapper_rejects_invalid_scale_rank(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    with self.assertRaisesRegex(ValueError, "must be 3D .* or 4D"):
      arg.SingleWeightWrapper.create(weight, _e8m0((4, 64)))

  def test_wrapper_decontiguize_validation(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    wrapped = arg.SingleWeightWrapper.create(
        weight, _e8m0((4, 32, 64)), decontiguize=True
    )
    self.assertEqual(
        wrapped.spec.quant,
        spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=True),
    )
    with self.assertRaisesRegex(ValueError, "3D block-scaled scales"):
      arg.SingleWeightWrapper.create(weight, decontiguize=True)
    with self.assertRaisesRegex(ValueError, "3D block-scaled scales"):
      arg.SingleWeightWrapper.create(
          weight, jnp.ones((4, 4, 1, 64), jnp.float32), decontiguize=True
      )
    with self.assertRaisesRegex(ValueError, "cannot be set when quant"):
      arg.SingleWeightWrapper.create(
          weight,
          _e8m0((4, 32, 64)),
          quant=spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False),
          decontiguize=True,
      )


def _e4m3_quant() -> spec.SubchannelQuantSpec:
  return spec.SubchannelQuantSpec(
      block_size=16,
      is_replicated_scale=False,
      scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
  )


def _e4m3_weight_spec() -> spec.WeightSpec:
  return spec.WeightSpec(
      group_size=4,
      in_size=512,
      out_size=64,
      dtype=jnp.dtype(jnp.float4_e2m1fn),
      quant=_e4m3_quant(),
      has_bias=False,
      has_global_scale=True,
      fused_gate_up=False,
  )


class E4m3SubchannelWeightSpecTest(absltest.TestCase):

  def test_scale_and_global_scale_shapes_and_dtypes(self):
    w = _e4m3_weight_spec()
    self.assertEqual(w.scale_dtype, jnp.dtype(jnp.float8_e4m3fn))
    # 512 / 16 = 32 blocks, packed 4 per 32-bit word: [4, 32 // 4, 4, 64].
    self.assertEqual(w.scale_shape, (4, 8, 4, 64))
    self.assertTrue(w.has_global_scale)
    self.assertEqual(w.global_scale_dtype, jnp.dtype(jnp.float32))
    self.assertEqual(w.global_scale_shape, (4, 1, 64))

  def test_other_quant_specs_have_no_global_scale(self):
    self.assertFalse(_make_spec(8).w.has_global_scale)
    self.assertFalse(_block_scaled_weight_spec().has_global_scale)

  def test_rejects_num_blocks_not_multiple_of_packing(self):
    # 48 / 16 = 3 blocks, which can't be packed 4 per 32-bit word.
    with self.assertRaisesRegex(ValueError, r"num_blocks \(3\).*4"):
      dataclasses.replace(_e4m3_weight_spec(), in_size=48)


def _e2m1_weight() -> jax.Array:
  return jnp.zeros((4, 512, 64), dtype=jnp.float4_e2m1fn)


def _e4m3_scale() -> jax.Array:
  return jnp.ones((4, 8, 4, 64), dtype=jnp.float8_e4m3fn)


def _global_scale(shape: tuple[int, ...] = (4, 1, 64)) -> jax.Array:
  return jnp.ones(shape, dtype=jnp.float32)


class E4m3SubchannelWeightWrapperTest(absltest.TestCase):

  def test_create_infers_spec_from_4d_e4m3_scale(self):
    wrapped = arg.SingleWeightWrapper.create(
        _e2m1_weight(), _e4m3_scale(), global_scale=_global_scale()
    )
    self.assertEqual(wrapped.spec.quant, _e4m3_quant())
    self.assertTrue(wrapped.spec.has_global_scale)

  def test_rejects_missing_global_scale(self):
    with self.assertRaisesRegex(ValueError, "global scale"):
      arg.SingleWeightWrapper(
          weight=_e2m1_weight(),
          scale=_e4m3_scale(),
          bias=None,
          spec=_e4m3_weight_spec(),
      )

  def test_allows_global_scale_with_f32_subchannel_scale(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float8_e4m3fn)
    wrapped = arg.SingleWeightWrapper.create(
        weight,
        jnp.ones((4, 4, 1, 64), dtype=jnp.float32),
        global_scale=_global_scale(),
    )
    self.assertTrue(wrapped.spec.has_global_scale)

  def test_rejects_global_scale_with_wrong_shape(self):
    with self.assertRaisesRegex(ValueError, r"\(4, 1, 64\).*\(4, 64\)"):
      arg.SingleWeightWrapper.create(
          _e2m1_weight(), _e4m3_scale(), global_scale=_global_scale((4, 64))
      )

  def test_rejects_global_scale_with_wrong_dtype(self):
    with self.assertRaisesRegex(ValueError, "float32.*bfloat16"):
      arg.SingleWeightWrapper.create(
          _e2m1_weight(),
          _e4m3_scale(),
          global_scale=jnp.ones((4, 1, 64), dtype=jnp.bfloat16),
      )

  def test_rejects_non_e4m3_scale_with_explicit_quant(self):
    # If the caller says the scales are e4m3, they have to be e4m3.
    quant = _e4m3_quant()
    with self.assertRaisesRegex(ValueError, "float8_e4m3fn.*float32"):
      arg.SingleWeightWrapper.create(
          _e2m1_weight(),
          jnp.ones((4, 8, 4, 64), dtype=jnp.float32),
          global_scale=_global_scale(),
          quant=quant,
      )


class CarrierWeightWrapperTest(absltest.TestCase):

  def test_carrier_weight_logical_weight_dtype_overrides_spec_dtype(self):
    weight = jnp.zeros((4, 512, 64), dtype=jnp.float4_e2m1fn)
    native_int4 = jnp.zeros((4, 512, 64), dtype=jnp.int4)
    scale = jnp.ones((4, 1, 1, 64), dtype=jnp.float32)
    wrapped = arg.SingleWeightWrapper.create(
        weight, scale, logical_weight_dtype=jnp.int4
    )
    native = arg.SingleWeightWrapper.create(native_int4, scale)
    self.assertEqual(wrapped.weight.dtype, jnp.dtype(jnp.float4_e2m1fn))
    self.assertEqual(wrapped.spec, native.spec)

    packed_int8 = jnp.zeros((4, 256, 64), dtype=jnp.int8)
    packed_wrapped = arg.SingleWeightWrapper.create(
        packed_int8, scale, logical_weight_dtype=jnp.int4
    )
    self.assertEqual(packed_wrapped.weight.dtype, jnp.dtype(jnp.int8))
    self.assertEqual(packed_wrapped.weight.shape, (4, 256, 64))
    self.assertEqual(packed_wrapped.spec, native.spec)

    packed_int32 = jnp.zeros((4, 64, 64), dtype=jnp.int32)
    packed32_wrapped = arg.SingleWeightWrapper.create(
        packed_int32, scale, logical_weight_dtype=jnp.int4
    )
    self.assertEqual(packed32_wrapped.spec, native.spec)

    default_wrapped = arg.SingleWeightWrapper.create(
        weight, scale, logical_weight_dtype=None
    )
    self.assertEqual(default_wrapped.spec.dtype, jnp.dtype(jnp.float4_e2m1fn))

    uint8_weight = jnp.zeros((4, 256, 64), dtype=jnp.uint8)
    fp4_wrapped = arg.SingleWeightWrapper.create(
        uint8_weight, scale, logical_weight_dtype=jnp.float4_e2m1fn
    )
    self.assertEqual(fp4_wrapped.weight.dtype, jnp.dtype(jnp.uint8))
    self.assertEqual(fp4_wrapped.spec.dtype, jnp.dtype(jnp.float4_e2m1fn))
    self.assertEqual(fp4_wrapped.spec.in_size, 512)

    int8_fp8 = arg.SingleWeightWrapper.create(
        jnp.zeros((4, 512, 64), dtype=jnp.int8),
        scale,
        logical_weight_dtype=jnp.float8_e4m3fn,
    )
    self.assertEqual(int8_fp8.spec.dtype, jnp.dtype(jnp.float8_e4m3fn))
    self.assertEqual(int8_fp8.spec.in_size, 512)

    bf16_weight = jnp.zeros((4, 512, 64), dtype=jnp.bfloat16)
    bf16_same = arg.SingleWeightWrapper.create(
        bf16_weight, logical_weight_dtype=jnp.bfloat16
    )
    self.assertEqual(bf16_same.spec.dtype, jnp.dtype(jnp.bfloat16))
    self.assertEqual(
        arg.carrier_packing_factor(
            jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)
        ),
        1,
    )
    self.assertEqual(
        arg.carrier_packing_factor(
            jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.int8)
        ),
        1,
    )
    self.assertEqual(
        arg.carrier_packing_factor(
            jnp.dtype(jnp.int32), jnp.dtype(jnp.float8_e4m3fn)
        ),
        4,
    )
    self.assertEqual(
        arg.carrier_packing_factor(
            jnp.dtype(jnp.float32), jnp.dtype(jnp.float16)
        ),
        2,
    )
    self.assertEqual(
        arg.carrier_packing_factor(jnp.dtype(jnp.int8), jnp.dtype(jnp.int2)), 4
    )
    self.assertEqual(
        arg.carrier_packing_factor(jnp.dtype(jnp.int32), jnp.dtype(jnp.uint2)),
        16,
    )
    self.assertEqual(
        arg.carrier_packing_factor(jnp.dtype(jnp.int8), jnp.dtype(jnp.int1)), 8
    )

    replaced = dataclasses.replace(
        wrapped,
        spec=dataclasses.replace(wrapped.spec, dtype=jnp.dtype(jnp.uint4)),
    )
    self.assertEqual(replaced.spec.dtype, jnp.dtype(jnp.uint4))

  def test_carrier_weight_rejects_invalid_dtypes_packing_or_shape(self):
    scale = jnp.ones((4, 1, 1, 64), dtype=jnp.float32)

    # Narrower carrier than logical dtype is rejected.
    for storage_dtype, logical_weight_dtype in (
        (jnp.bfloat16, jnp.float32),
        (jnp.int8, jnp.float16),
        (jnp.int4, jnp.int8),
        (jnp.int2, jnp.int4),
    ):
      w = jnp.zeros((4, 512, 64), dtype=storage_dtype)
      with self.assertRaisesRegex(ValueError, "not validated"):
        arg.SingleWeightWrapper.create(
            w, scale, logical_weight_dtype=logical_weight_dtype
        )

    # Non-power-of-2 bitwidths (6-bit) are rejected.
    for bad_fp6 in (jnp.float6_e2m3fn, jnp.float6_e3m2fn):
      with self.assertRaisesRegex(ValueError, "not validated"):
        arg.carrier_packing_factor(jnp.dtype(jnp.int8), jnp.dtype(bad_fp6))

    # Carriers wider than TPU's 32-bit packing word are rejected.
    with self.assertRaisesRegex(ValueError, "not validated"):
      arg.carrier_packing_factor(jnp.dtype("int64"), jnp.dtype(jnp.int4))

    int4_weight = jnp.zeros((4, 512, 64), dtype=jnp.int4)
    int4_spec = arg.SingleWeightWrapper.create(int4_weight, scale).spec
    wrong_shape_int8 = jnp.zeros((4, 512, 64), dtype=jnp.int8)
    with self.assertRaisesRegex(ValueError, r"\(4, 256, 64\)"):
      arg.SingleWeightWrapper(
          weight=wrong_shape_int8, scale=scale, bias=None, spec=int4_spec
      )

    odd_int4_spec = dataclasses.replace(int4_spec, in_size=513, quant=None)
    with self.assertRaisesRegex(ValueError, "divisible by packing factor"):
      arg.SingleWeightWrapper(
          weight=jnp.zeros((4, 256, 64), dtype=jnp.int8),
          scale=None,
          bias=None,
          spec=odd_int4_spec,
      )

if __name__ == "__main__":
  absltest.main()
