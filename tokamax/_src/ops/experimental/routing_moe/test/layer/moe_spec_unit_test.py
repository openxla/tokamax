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
"""Unit tests for RoutingMoESpec and common axis normalization."""

import dataclasses
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
from jax import sharding
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib

P = sharding.PartitionSpec


def _quant_from_scale_shape(
    scale_shape: tuple[int, ...] | None, *, in_size: int
) -> tensor_spec.WeightQuantSpec | None:
  if scale_shape is None:
    return None
  if len(scale_shape) == 3:
    return tensor_spec.BlockScaledQuantSpec(scale_rows=scale_shape[1])
  if len(scale_shape) == 4:
    return tensor_spec.SubchannelQuantSpec(
        block_size=in_size // scale_shape[1],
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float32),
    )
  raise ValueError(f"Unexpected scale_shape {scale_shape}.")


def _make_spec(
    *,
    num_tokens: int = 16,
    hidden_size: int = 512,
    intermediate_size: int = 128,
    num_experts: int = 8,
    topk: int = 2,
    ep_axis: tensor_spec.AxisSpec = "ep",
    tp_axis: tensor_spec.AxisSpec = "tp",
    mesh_shape: tuple[int, ...] = (2, 2),
    axis_names: tuple[str, ...] = ("ep", "tp"),
    use_sp: bool = False,
    reduce_output: bool = True,
    w1_quant: tensor_spec.WeightQuantSpec | None = None,
    w2_quant: tensor_spec.WeightQuantSpec | None = None,
    w_dtype: jnp.dtype = jnp.dtype(jnp.bfloat16),
) -> moe_spec_lib.RoutingMoESpec:
  mesh = sharding.AbstractMesh(mesh_shape, axis_names)
  x = tensor_spec.ActivationSpec(
      row_size=num_tokens,
      col_size=hidden_size,
      dtype=jnp.dtype(jnp.bfloat16),
      quant=None,
  )
  w1 = tensor_spec.WeightSpec(
      group_size=num_experts,
      in_size=hidden_size,
      out_size=intermediate_size * 2,
      dtype=w_dtype,
      quant=w1_quant,
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=True,
  )
  w2 = tensor_spec.WeightSpec(
      group_size=num_experts,
      in_size=intermediate_size,
      out_size=hidden_size,
      dtype=w_dtype,
      quant=w2_quant,
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=False,
  )
  return moe_spec_lib.RoutingMoESpec.create(
      x=x,
      topk=topk,
      w1=w1,
      w2=w2,
      activation="silu",
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
  )


class AxisNormalizationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="none", axis=None, expected=()),
      dict(testcase_name="empty_tuple", axis=(), expected=()),
      dict(testcase_name="single_str", axis="ep", expected=("ep",)),
      dict(testcase_name="single_tuple", axis=("ep",), expected=("ep",)),
      dict(
          testcase_name="multi_tuple",
          axis=("ep0", "ep1"),
          expected=("ep0", "ep1"),
      ),
  )
  def test_normalize_axis(
      self, axis: tensor_spec.AxisSpec, expected: tuple[str, ...]
  ):
    self.assertEqual(tensor_spec.normalize_axis(axis), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="nested_tuple",
          axis=(("a", "b"), "c"),
          exc=TypeError,
          regex="Axis tuple elements must be str",
      ),
      dict(
          testcase_name="none_inside_tuple",
          axis=("a", None),
          exc=TypeError,
          regex="Axis tuple elements must be str",
      ),
      dict(
          testcase_name="list_rejected",
          axis=["a", "b"],
          exc=TypeError,
          regex="Axis spec must be str",
      ),
      dict(
          testcase_name="duplicate_axes",
          axis=("a", "b", "a"),
          exc=ValueError,
          regex="duplicate names",
      ),
  )
  def test_normalize_axis_rejects_invalid(
      self, axis: Any, exc: type[Exception], regex: str
  ):
    with self.assertRaisesRegex(exc, regex):
      tensor_spec.normalize_axis(axis)

  def test_routing_spec_validates_remote_axis(self):
    self.assertIsNone(
        tensor_spec.RoutingSpec(num_indices=8, remote_axis=None).remote_axis
    )
    self.assertEqual(
        tensor_spec.RoutingSpec(
            num_indices=8, remote_axis=("ep0", "ep1")
        ).remote_axis,
        ("ep0", "ep1"),
    )
    with self.assertRaisesRegex(ValueError, "must be non-empty or None"):
      tensor_spec.RoutingSpec(num_indices=8, remote_axis=())
    with self.assertRaisesRegex(TypeError, "remote_axis must be tuple"):
      tensor_spec.RoutingSpec(num_indices=8, remote_axis=cast(Any, "ep"))
    with self.assertRaisesRegex(ValueError, "duplicate names"):
      tensor_spec.RoutingSpec(num_indices=8, remote_axis=("ep", "ep"))


class RoutingMoESpecTest(parameterized.TestCase):

  def test_normalizes_str_tuple_and_none_axes(self):
    spec = _make_spec(
        ep_axis=("ep0", "ep1"),
        tp_axis=("tp0", "tp1"),
        mesh_shape=(2, 2, 2, 2),
        axis_names=("tp0", "ep0", "tp1", "ep1"),
        use_sp=True,
        num_tokens=32,
        num_experts=8,
    )
    self.assertEqual(spec.ep_axis, ("ep0", "ep1"))
    self.assertEqual(spec.tp_axis, ("tp0", "tp1"))
    self.assertEqual(spec.reduction_axis, ("ep0", "ep1", "tp0", "tp1"))
    self.assertEqual(spec.ep_size, 4)
    self.assertEqual(spec.tp_size, 4)
    self.assertEqual(spec.num_reduction_shards, 16)
    self.assertEqual(spec.num_gather_shards, 16)
    self.assertEqual(spec.local_num_tokens, 2)

  def test_empty_and_none_axes_are_equivalent(self):
    spec_none = _make_spec(ep_axis=None, tp_axis=None, use_sp=True)
    spec_empty = _make_spec(ep_axis=(), tp_axis=(), use_sp=True)
    self.assertEqual(spec_none, spec_empty)
    self.assertEqual(spec_none.ep_axis, ())
    self.assertEqual(spec_none.tp_axis, ())
    self.assertEqual(spec_none.reduction_axis, ())
    self.assertEqual(spec_none.ep_size, 1)
    self.assertEqual(spec_none.tp_size, 1)
    self.assertEqual(spec_none.num_gather_shards, 1)
    self.assertEqual(spec_none.local_num_tokens, 16)

  def test_allows_size_one_mesh_axes(self):
    spec = _make_spec(
        ep_axis=("ep0", "ep1"),
        tp_axis=("tp0",),
        mesh_shape=(1, 4, 1),
        axis_names=("ep0", "ep1", "tp0"),
        use_sp=True,
        num_tokens=16,
    )
    self.assertEqual(spec.ep_size, 4)
    self.assertEqual(spec.tp_size, 1)
    self.assertEqual(spec.num_gather_shards, 4)
    self.assertEqual(spec.local_num_tokens, 4)

  def test_weight_and_bias_pspecs(self):
    spec = _make_spec()
    self.assertEqual(spec.act_pspec, P(None))
    self.assertEqual(spec.out_pspec, P(None))
    self.assertEqual(spec.w1_pspec, P("ep", None, "tp"))
    self.assertEqual(spec.w2_pspec, P("ep", "tp", None))
    self.assertEqual(spec.w1_bias_pspec, P("ep", None, "tp"))
    self.assertEqual(spec.w2_bias_pspec, P("ep", None, None))
    self.assertEqual(spec.ep_shard_idx_pspec, P("ep"))

    unreduced = _make_spec(use_sp=False, reduce_output=False)
    self.assertEqual(unreduced.act_pspec, P(None))
    self.assertEqual(unreduced.out_pspec, P(("ep", "tp")))

  def test_multi_axis_tuple_pspecs_and_interleaved_mesh(self):
    spec = _make_spec(
        ep_axis=("ep0", "ep1"),
        tp_axis=("tp0", "tp1"),
        mesh_shape=(2, 2, 2, 2),
        axis_names=("tp0", "ep0", "tp1", "ep1"),
        use_sp=True,
        num_tokens=32,
        w1_quant=_quant_from_scale_shape((8, 2, 1, 256), in_size=512),
        w2_quant=_quant_from_scale_shape((8, 4, 1, 512), in_size=128),
    )
    self.assertEqual(spec.reduction_axis, ("ep0", "ep1", "tp0", "tp1"))
    self.assertEqual(spec.act_pspec, P(("ep0", "ep1", "tp0", "tp1")))
    self.assertEqual(spec.out_pspec, P(("ep0", "ep1", "tp0", "tp1")))
    self.assertEqual(spec.w1_pspec, P(("ep0", "ep1"), None, ("tp0", "tp1")))
    self.assertEqual(spec.w2_pspec, P(("ep0", "ep1"), ("tp0", "tp1"), None))
    self.assertEqual(
        spec.w1_scale_pspec, P(("ep0", "ep1"), None, None, ("tp0", "tp1"))
    )
    self.assertEqual(
        spec.w2_scale_pspec, P(("ep0", "ep1"), ("tp0", "tp1"), None, None)
    )
    self.assertEqual(spec.ep_shard_idx_pspec, P(("ep0", "ep1")))

  def test_tp_before_ep_in_hybrid_mesh_pspecs(self):
    spec = _make_spec(axis_names=("tp", "ep"), use_sp=True)
    self.assertEqual(spec.reduction_axis, ("ep", "tp"))
    self.assertEqual(spec.act_pspec, P(("ep", "tp")))
    self.assertEqual(spec.w1_pspec, P("ep", None, "tp"))

  @parameterized.named_parameters(
      dict(
          testcase_name="unquantized",
          w1_scale_shape=None,
          w2_scale_shape=None,
          expected_w1=P("ep", None, None, "tp"),
          expected_w2=P("ep", None, None, None),
      ),
      dict(
          testcase_name="per_channel_4d",
          w1_scale_shape=(8, 1, 1, 256),
          w2_scale_shape=(8, 1, 1, 512),
          expected_w1=P("ep", None, None, "tp"),
          expected_w2=P("ep", None, None, None),
      ),
      dict(
          testcase_name="subchannel_4d",
          w1_scale_shape=(8, 2, 1, 256),
          w2_scale_shape=(8, 2, 1, 512),
          expected_w1=P("ep", None, None, "tp"),
          expected_w2=P("ep", "tp", None, None),
      ),
      dict(
          testcase_name="block_scaled_3d",
          w1_scale_shape=(8, 16, 256),
          w2_scale_shape=(8, 16, 512),
          expected_w1=P("ep", None, "tp"),
          expected_w2=P("ep", "tp", None),
      ),
  )
  def test_scale_pspecs(
      self,
      *,
      w1_scale_shape: tuple[int, ...] | None,
      w2_scale_shape: tuple[int, ...] | None,
      expected_w1: sharding.PartitionSpec,
      expected_w2: sharding.PartitionSpec,
  ):
    w1_quant = _quant_from_scale_shape(w1_scale_shape, in_size=512)
    w2_quant = _quant_from_scale_shape(w2_scale_shape, in_size=128)
    w_dtype = jnp.dtype(
        jnp.float8_e4m3fn
        if isinstance(w1_quant, tensor_spec.BlockScaledQuantSpec)
        else jnp.bfloat16
    )
    spec = _make_spec(w1_quant=w1_quant, w2_quant=w2_quant, w_dtype=w_dtype)
    self.assertEqual(spec.w1_scale_pspec, expected_w1)
    self.assertEqual(spec.w2_scale_pspec, expected_w2)

  def test_e4m3_subchannel_scale_and_global_scale_pspecs(self):
    quant = tensor_spec.SubchannelQuantSpec(
        block_size=16,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    spec = _make_spec(
        w1_quant=quant, w2_quant=quant, w_dtype=jnp.dtype(jnp.float4_e2m1fn)
    )
    # Packed [G, nb // 4, 4, N] block scales: shard like the weight they scale.
    self.assertEqual(spec.w1_scale_pspec, P("ep", None, None, "tp"))
    self.assertEqual(spec.w2_scale_pspec, P("ep", "tp", None, None))
    # [G, 1, N] global scales: shard like the bias.
    self.assertEqual(spec.w1_global_scale_pspec, spec.w1_bias_pspec)
    self.assertEqual(spec.w2_global_scale_pspec, spec.w2_bias_pspec)

  def test_rejects_packed_e4m3_w2_scale_not_divisible_across_tp(self):
    # 128 / 32 = 4 blocks = 1 packed word, which can't be split across tp=2.
    with self.assertRaisesRegex(ValueError, r"\(1\).*tp_size \(2\)"):
      _make_spec(
          intermediate_size=128,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=16,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
          ),
          w2_quant=tensor_spec.SubchannelQuantSpec(
              block_size=32,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
          ),
          w_dtype=jnp.dtype(jnp.float4_e2m1fn),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="bad_w1_scale_rank",
          fn=moe_spec_lib.w1_scale_pspec,
          scale_shape=(4, 256),
          expected_regex="Expected w1_scale to have rank 3 or 4",
      ),
      dict(
          testcase_name="bad_w2_scale_rank",
          fn=moe_spec_lib.w2_scale_pspec,
          scale_shape=(4, 1, 1, 1, 512),
          expected_regex="Expected w2_scale to have rank 3 or 4",
      ),
  )
  def test_invalid_scale_rank_raises_value_error(
      self,
      *,
      fn: Any,
      scale_shape: tuple[int, ...],
      expected_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      fn(scale_shape, ep_axis="ep", tp_axis="tp")

  @parameterized.named_parameters(
      dict(
          testcase_name="unknown_ep_axis",
          kwargs=dict(ep_axis=("ep", "missing")),
          exc=ValueError,
          regex="ep_axis 'missing' is not present",
      ),
      dict(
          testcase_name="unknown_tp_axis",
          kwargs=dict(tp_axis=("missing",)),
          exc=ValueError,
          regex="tp_axis 'missing' is not present",
      ),
      dict(
          testcase_name="overlapping_ep_and_tp",
          kwargs=dict(
              ep_axis=("a", "b"),
              tp_axis=("b", "c"),
              mesh_shape=(2, 2, 2),
              axis_names=("a", "b", "c"),
          ),
          exc=ValueError,
          regex="overlap on axes",
      ),
      dict(
          testcase_name="duplicate_within_ep",
          kwargs=dict(ep_axis=("ep", "ep")),
          exc=ValueError,
          regex="duplicate names",
      ),
      dict(
          testcase_name="nested_tuple_ep",
          kwargs=dict(ep_axis=(("ep",),)),
          exc=TypeError,
          regex="Axis tuple elements must be str",
      ),
      dict(
          testcase_name="experts_not_divisible_by_ep",
          kwargs=dict(
              num_experts=6,
              ep_axis=("ep0", "ep1"),
              tp_axis=None,
              mesh_shape=(2, 2),
              axis_names=("ep0", "ep1"),
          ),
          exc=ValueError,
          regex="num_experts .* must divide evenly across ep_size",
      ),
      dict(
          testcase_name="inter_not_divisible_by_tp",
          kwargs=dict(
              intermediate_size=126,
              ep_axis=None,
              tp_axis=("tp0", "tp1"),
              mesh_shape=(2, 2),
              axis_names=("tp0", "tp1"),
          ),
          exc=ValueError,
          regex="intermediate_size .* must divide evenly across tp_size",
      ),
      dict(
          testcase_name="tokens_not_divisible_by_gather_shards",
          kwargs=dict(num_tokens=6, use_sp=True),
          exc=ValueError,
          regex="num_tokens .* must divide evenly across num_gather_shards",
      ),
      dict(
          testcase_name="w2_subchannel_blocks_not_divisible_by_tp",
          kwargs=dict(
              intermediate_size=128,
              ep_axis=None,
              tp_axis=("tp0", "tp1"),
              mesh_shape=(2, 2),
              axis_names=("tp0", "tp1"),
              w2_quant=tensor_spec.SubchannelQuantSpec(
                  block_size=64,
                  is_replicated_scale=False,
                  scale_dtype=jnp.dtype(jnp.float32),
              ),
          ),
          exc=ValueError,
          regex="w2 scale num_blocks .* must divide evenly across tp_size",
      ),
      dict(
          testcase_name="w2_block_scaled_rows_not_divisible_by_tp",
          kwargs=dict(
              intermediate_size=128,
              ep_axis=None,
              tp_axis=("tp0", "tp1"),
              mesh_shape=(2, 2),
              axis_names=("tp0", "tp1"),
              w_dtype=jnp.dtype(jnp.float8_e4m3fn),
              w2_quant=tensor_spec.BlockScaledQuantSpec(scale_rows=6),
          ),
          exc=ValueError,
          regex="w2 block scale_rows .* must divide evenly across tp_size",
      ),
      dict(
          testcase_name="non_positive_topk",
          kwargs=dict(topk=0),
          exc=ValueError,
          regex="topk must be positive",
      ),
  )
  def test_rejects_invalid_spec(
      self, kwargs: dict[str, Any], exc: type[Exception], regex: str
  ):
    with self.assertRaisesRegex(exc, regex):
      _make_spec(**kwargs)

  def test_replace_validates_in_post_init(self):
    spec = _make_spec()
    with self.assertRaisesRegex(ValueError, "overlap on axes"):
      dataclasses.replace(spec, tp_axis=("ep",))
    with self.assertRaisesRegex(TypeError, "ep_axis must be tuple"):
      dataclasses.replace(spec, ep_axis=cast(Any, "ep"))
    with self.assertRaisesRegex(ValueError, "w1 must have fused_gate_up=True"):
      dataclasses.replace(
          spec, w1=dataclasses.replace(spec.w1, fused_gate_up=False)
      )
    with self.assertRaisesRegex(ValueError, "must be unquantized"):
      dataclasses.replace(
          spec,
          x=dataclasses.replace(
              spec.x,
              quant=tensor_spec.SubchannelQuantSpec(
                  block_size=128,
                  is_replicated_scale=False,
                  scale_dtype=jnp.dtype(jnp.float32),
              ),
          ),
      )
    with self.assertRaisesRegex(ValueError, "x row_size must be non-negative"):
      _make_spec(num_tokens=-1)
    with self.assertRaisesRegex(ValueError, "x col_size must be positive"):
      _make_spec(hidden_size=0)
    with self.assertRaisesRegex(
        ValueError, "w2 cannot have fused_gate_up=True"
    ):
      dataclasses.replace(
          spec, w2=dataclasses.replace(spec.w2, fused_gate_up=True)
      )
    with self.assertRaisesRegex(
        ValueError, "x col_size .* must match w1 in_size"
    ):
      dataclasses.replace(
          spec, x=dataclasses.replace(spec.x, col_size=spec.x.col_size + 1)
      )
    with self.assertRaisesRegex(
        ValueError, "w1 in_size .* must match w2 out_size"
    ):
      dataclasses.replace(
          spec, w2=dataclasses.replace(spec.w2, out_size=spec.w2.out_size + 1)
      )
    with self.assertRaisesRegex(
        ValueError, r"w1 out_size .* must be 2 \* w2 in_size"
    ):
      dataclasses.replace(
          spec, w1=dataclasses.replace(spec.w1, out_size=spec.w1.out_size + 2)
      )
    with self.assertRaisesRegex(
        ValueError, "w1 group_size .* must match w2 group_size"
    ):
      dataclasses.replace(
          spec,
          w2=dataclasses.replace(spec.w2, group_size=spec.w2.group_size + 1),
      )

  def test_rotation_validation(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    unquant = _make_spec(hidden_size=512, intermediate_size=1024)
    with self.assertRaisesRegex(ValueError, "BlockScaledQuantSpec"):
      dataclasses.replace(unquant, w1_rotation="had32")
    bs_q = tensor_spec.BlockScaledQuantSpec(scale_rows=64)
    # With tp_size=2 and intermediate_size=512, local w2.in_size is 256.
    bad_tp = _make_spec(
        hidden_size=512,
        intermediate_size=512,
        w1_quant=bs_q,
        w2_quant=bs_q,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    with self.assertRaisesRegex(ValueError, "positive multiple of 512"):
      dataclasses.replace(bad_tp, w2_rotation="had32")
    ok_tp = _make_spec(
        hidden_size=512,
        intermediate_size=1024,
        w1_quant=bs_q,
        w2_quant=bs_q,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    self.assertEqual(
        dataclasses.replace(
            ok_tp, w1_rotation="had32", w2_rotation="octahad32"
        ).w2_rotation,
        "octahad32",
    )


if __name__ == "__main__":
  absltest.main()
