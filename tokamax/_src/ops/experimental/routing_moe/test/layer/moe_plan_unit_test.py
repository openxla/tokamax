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
"""Unit tests for the routing MoE layer planner."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import plan as collective_plan
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan

_DEFAULT_SUBCHANNEL = tensor_spec.SubchannelQuantSpec(
    block_size=512,
    is_replicated_scale=False,
    scale_dtype=jnp.dtype(jnp.float32),
)


def _tpu_info(
    chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_8I,
) -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(chip)


def _make_spec(
    *,
    x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    hidden_size: int = 4096,
    local_num_tokens: int = 512,
    num_gather_shards: int = 1,
    w1_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w1_quant: tensor_spec.WeightQuantSpec | None = None,
    w2_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w2_quant: tensor_spec.WeightQuantSpec | None = None,
) -> moe_spec_lib.RoutingMoESpec:
  ep_axis = "ep" if num_gather_shards > 1 else None
  mesh = sharding.AbstractMesh((num_gather_shards,), ("ep",))
  return moe_spec_lib.RoutingMoESpec.create(
      x=tensor_spec.ActivationSpec(
          row_size=local_num_tokens * num_gather_shards,
          col_size=hidden_size,
          dtype=jnp.dtype(x_dtype),
          quant=None,
      ),
      topk=2,
      w1=tensor_spec.WeightSpec(
          group_size=64,
          in_size=hidden_size,
          out_size=2048,
          dtype=jnp.dtype(w1_dtype),
          quant=w1_quant,
          has_bias=False,
          has_global_scale=False,
          fused_gate_up=True,
      ),
      w2=tensor_spec.WeightSpec(
          group_size=64,
          in_size=1024,
          out_size=hidden_size,
          dtype=jnp.dtype(w2_dtype),
          quant=w2_quant,
          has_bias=False,
          has_global_scale=False,
          fused_gate_up=False,
      ),
      activation="silu",
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=None,
      use_sp=num_gather_shards > 1,
      reduce_output=True,
  )


_FP8_GATHER = out_format_lib.ResolvedActivationFormat(
    dtype=jnp.dtype(jnp.float8_e4m3fn),
    quant=out_format_lib.ResolvedSubchannel(
        block_size=gmm_plan.GmmPlanDefaults.create().x_quant_block_size
    ),
)
_FP8_SCATTER = out_format_lib.ResolvedActivationFormat(
    dtype=jnp.dtype(jnp.float8_e4m3fn),
    quant=out_format_lib.ResolvedLaneStrided(
        block_col_size=out_format_lib.tile_size
    ),
)
_BF16_SCATTER = out_format_lib.ResolvedActivationFormat(
    dtype=jnp.dtype(jnp.bfloat16), quant=None
)
_FP32_SCATTER = out_format_lib.ResolvedActivationFormat(
    dtype=jnp.dtype(jnp.float32), quant=None
)
_FP8_UNQUANTIZED_SCATTER = out_format_lib.ResolvedActivationFormat(
    dtype=jnp.dtype(jnp.float8_e4m3fn), quant=None
)


class MoEPlanTest(parameterized.TestCase):

  def test_resolved_moe_plan_populates_formats(self):
    spec = _make_spec(x_dtype=jnp.bfloat16)
    resolved = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gather_format=out_format_lib.ActivationFormat(),
            scatter_format=out_format_lib.ActivationFormat(
                dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
            ),
        ),
        spec=spec,
    )
    self.assertEqual(
        resolved.gather_format,
        out_format_lib.ResolvedActivationFormat(
            dtype=jnp.dtype(jnp.bfloat16), quant=None
        ),
    )
    self.assertEqual(
        resolved.scatter_format,
        out_format_lib.ResolvedActivationFormat(
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=out_format_lib.ResolvedLaneStrided(
                block_col_size=out_format_lib.tile_size
            ),
        ),
    )
    resolved_quant_gather = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gather_format=out_format_lib.ActivationFormat(
                dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
            )
        ),
        spec=spec,
    )
    self.assertEqual(
        resolved_quant_gather.gather_format,
        _FP8_GATHER,
    )
    resolved_per_row_gather = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gather_format=out_format_lib.ActivationFormat(
                dtype=jnp.float8_e4m3fn,
                quant=out_format_lib.Subchannel(
                    block_size=out_format_lib.tile_size
                ),
            )
        ),
        spec=spec,
    )
    self.assertEqual(
        resolved_per_row_gather.gather_format,
        out_format_lib.ResolvedActivationFormat(
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=out_format_lib.ResolvedSubchannel(
                block_size=out_format_lib.tile_size
            ),
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_8i_boundary_tokens",
          local_num_tokens=128,
          expected_fp8=True,
      ),
      dict(
          testcase_name="large_ep_low_local_tokens",
          local_num_tokens=32,
          num_gather_shards=32,
          expected_fp8=True,
      ),
      dict(
          testcase_name="tpu_7x_subchannel_w",
          chip=pltpu.ChipVersion.TPU_7X,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=512,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          expected_fp8=True,
      ),
      dict(
          testcase_name="fp8_e5m2_weights",
          w1_dtype=jnp.float8_e5m2,
          expected_fp8=True,
      ),
      dict(
          testcase_name="fp4_weights",
          w1_dtype=jnp.float4_e2m1fn,
          expected_fp8=True,
      ),
      dict(
          testcase_name="matmul_dtype_fp8_override",
          matmul_dtype=jnp.float8_e4m3fn,
          expected_fp8=True,
      ),
      dict(
          testcase_name="empty_activation_format_delegates",
          gather_format=out_format_lib.ActivationFormat(),
          expected_fp8=True,
      ),
      dict(
          testcase_name="custom_min_tokens_enables_fp8",
          local_num_tokens=64,
          quant_gather_min_global_tokens=512,
          expected_fp8=True,
      ),
      dict(
          testcase_name="custom_min_tokens_disables_fp8",
          local_num_tokens=512,
          quant_gather_min_global_tokens=8192,
          expected_fp8=False,
      ),
      dict(
          testcase_name="float32_input",
          x_dtype=jnp.float32,
          expected_fp8=False,
      ),
      dict(
          testcase_name="matmul_dtype_bf16_override",
          matmul_dtype=jnp.bfloat16,
          expected_fp8=False,
      ),
      dict(
          testcase_name="x_quant_block_size_override",
          x_quant_block_size=512,
          expected_fp8=False,
      ),
      dict(
          testcase_name="below_token_threshold",
          local_num_tokens=127,
          expected_fp8=False,
      ),
      dict(
          testcase_name="decode_batch",
          local_num_tokens=16,
          expected_fp8=False,
      ),
      dict(
          testcase_name="single_gather_shard",
          local_num_tokens=1024,
          num_gather_shards=1,
          expected_fp8=False,
      ),
      dict(
          testcase_name="unquantized_weights",
          w1_dtype=jnp.bfloat16,
          w1_quant=None,
          expected_fp8=False,
      ),
      dict(
          testcase_name="mxfp8_block_scaled_unsupported_chip",
          w1_quant=tensor_spec.BlockScaledQuantSpec(
              scale_rows=32, decontiguize=False
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="int8_weights",
          w1_dtype=jnp.int8,
          expected_fp8=False,
      ),
      dict(
          testcase_name="small_weight_quant_block",
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=64,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="small_weight_quant_block_fp8_override",
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=64,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          matmul_dtype=jnp.float8_e4m3fn,
          expected_fp8=True,
      ),
      dict(
          testcase_name="unaligned_hidden_size",
          hidden_size=768,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=256,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="non_dividing_weight_quant_block",
          hidden_size=3072,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=384,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="per_channel_non_dividing_weight_block",
          hidden_size=3072,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=3072,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
          expected_fp8=True,
      ),
      dict(
          testcase_name="already_fp8_input",
          x_dtype=jnp.float8_e4m3fn,
          expected_fp8=False,
      ),
      dict(
          testcase_name="v6e_unsupported_fp8_mxu",
          chip=pltpu.ChipVersion.TPU_V6E,
          expected_fp8=False,
      ),
      dict(
          testcase_name="v6e_fp8_fnuz_weights",
          chip=pltpu.ChipVersion.TPU_V6E,
          w1_dtype=jnp.float8_e4m3b11fnuz,
          expected_fp8=False,
      ),
      dict(
          testcase_name="missing_tpu_info",
          chip=None,
          expected_fp8=False,
      ),
      dict(
          testcase_name="explicit_bf16_override",
          gather_format=out_format_lib.ActivationFormat(dtype=jnp.bfloat16),
          expected_fp8=False,
      ),
      dict(
          testcase_name="explicit_unquantized_fp8_override",
          gather_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn
          ),
          expected_fp8=False,
          expected_dtype=jnp.float8_e4m3fn,
      ),
  )
  def test_auto_fp8_gather_format(
      self,
      *,
      x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      hidden_size: int = 4096,
      local_num_tokens: int = 512,
      w1_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
      w1_quant: tensor_spec.WeightQuantSpec | None = _DEFAULT_SUBCHANNEL,
      num_gather_shards: int = 8,
      matmul_dtype: jax.typing.DTypeLike | None = None,
      x_quant_block_size: int | None = None,
      chip: pltpu.ChipVersion | None = pltpu.ChipVersion.TPU_8I,
      gather_format: out_format_lib.ActivationFormat | None = None,
      quant_gather_min_global_tokens: int | None = None,
      expected_fp8: bool,
      expected_dtype: jax.typing.DTypeLike | None = None,
  ):
    if matmul_dtype is None and x_quant_block_size is None:
      user_gmm_plan = None
    else:
      user_gmm_plan = gmm_plan.RoutingGmmPlan(
          matmul_dtype=matmul_dtype,
          x_quant_block_size=x_quant_block_size,
      )
    if (
        gather_format is None
        and quant_gather_min_global_tokens is None
        and user_gmm_plan is None
    ):
      plan = None
    else:
      plan = moe_plan.RoutingMoEPlan(
          gather_format=gather_format,
          gmm_plan=user_gmm_plan,
          quant_gather_min_global_tokens=quant_gather_min_global_tokens,
      )
    spec = _make_spec(
        x_dtype=x_dtype,
        hidden_size=hidden_size,
        local_num_tokens=local_num_tokens,
        num_gather_shards=num_gather_shards,
        w1_dtype=w1_dtype,
        w1_quant=w1_quant,
    )
    resolved = moe_plan.ResolvedMoEPlan.create(
        plan,
        spec=spec,
        tpu_info=None if chip is None else _tpu_info(chip),
    )
    if expected_fp8:
      expected = _FP8_GATHER
    else:
      resolved_dtype = x_dtype if expected_dtype is None else expected_dtype
      expected = out_format_lib.ResolvedActivationFormat(
          dtype=jnp.dtype(resolved_dtype), quant=None
      )
    self.assertEqual(resolved.gather_format, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_strided",
          w1_dtype=jnp.float8_e4m3fn,
          decontiguize=False,
          expected_dtype=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="e5m2_strided",
          w1_dtype=jnp.float8_e5m2,
          decontiguize=False,
          expected_dtype=jnp.float8_e5m2,
      ),
      dict(
          testcase_name="fp4_w4a8_decontiguize",
          w1_dtype=jnp.float4_e2m1fn,
          decontiguize=True,
          expected_dtype=jnp.float8_e4m3fn,
      ),
  )
  def test_auto_fp8_gather_format_block_scaled_8t(
      self,
      *,
      w1_dtype: jax.typing.DTypeLike,
      decontiguize: bool,
      expected_dtype: jax.typing.DTypeLike,
  ):
    spec = _make_spec(
        hidden_size=5120,
        local_num_tokens=256,
        num_gather_shards=4,
        w1_dtype=w1_dtype,
        w1_quant=tensor_spec.BlockScaledQuantSpec(
            scale_rows=320, decontiguize=decontiguize
        ),
    )
    resolved = moe_plan.ResolvedMoEPlan.create(
        None, spec=spec, tpu_info=_tpu_info(pltpu.ChipVersion.TPU_8T)
    )
    self.assertEqual(
        resolved.gather_format,
        out_format_lib.ResolvedActivationFormat(
            dtype=jnp.dtype(expected_dtype),
            quant=out_format_lib.ResolvedBlockScaled(decontiguize=decontiguize),
        ),
    )
    # Below the 1024 global token threshold stays unquantized.
    small_spec = _make_spec(
        hidden_size=5120,
        local_num_tokens=64,
        num_gather_shards=4,
        w1_dtype=w1_dtype,
        w1_quant=tensor_spec.BlockScaledQuantSpec(
            scale_rows=320, decontiguize=decontiguize
        ),
    )
    small_resolved = moe_plan.ResolvedMoEPlan.create(
        None, spec=small_spec, tpu_info=_tpu_info(pltpu.ChipVersion.TPU_8T)
    )
    self.assertIsNone(small_resolved.gather_format.quant)

  def test_invalid_quant_gather_min_global_tokens_raises(self):
    with self.assertRaisesRegex(
        ValueError, "quant_gather_min_global_tokens must be non-negative"
    ):
      moe_plan.RoutingMoEPlan(quant_gather_min_global_tokens=-1)

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_8i_subchannel_fp8",
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="tpu_7x_fp8_e5m2",
          chip=pltpu.ChipVersion.TPU_7X,
          w2_dtype=jnp.float8_e5m2,
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="mxfp8_block_scaled",
          w2_quant=tensor_spec.BlockScaledQuantSpec(
              scale_rows=32, decontiguize=False
          ),
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="tpu_8i_fp4_weights",
          w2_dtype=jnp.float4_e2m1fn,
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="tpu_7x_fp4_weights",
          chip=pltpu.ChipVersion.TPU_7X,
          w2_dtype=jnp.float4_e2m1fn,
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="empty_activation_format_delegates",
          scatter_format=out_format_lib.ActivationFormat(),
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="local_scatter",
          remote_scatter=False,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="unquantized_weights",
          w2_dtype=jnp.bfloat16,
          w2_quant=None,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="unscaled_fp8_weights",
          w2_quant=None,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="int8_weights",
          w2_dtype=jnp.int8,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="float32_input",
          x_dtype=jnp.float32,
          expected=_FP32_SCATTER,
      ),
      dict(
          testcase_name="unaligned_hidden_size",
          hidden_size=768,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="unaligned_gmm_tile_n",
          hidden_size=1024,
          gmm_tile_n=256,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="aligned_gmm_tile_n",
          hidden_size=1024,
          gmm_tile_n=512,
          expected=_FP8_SCATTER,
      ),
      dict(
          testcase_name="v6e_fp8_weights",
          chip=pltpu.ChipVersion.TPU_V6E,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="v6e_fp4_weights",
          chip=pltpu.ChipVersion.TPU_V6E,
          w2_dtype=jnp.float4_e2m1fn,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="missing_tpu_info",
          chip=None,
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="explicit_bf16_override",
          scatter_format=out_format_lib.ActivationFormat(dtype=jnp.bfloat16),
          expected=_BF16_SCATTER,
      ),
      dict(
          testcase_name="explicit_unquantized_fp8_override",
          scatter_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn
          ),
          expected=_FP8_UNQUANTIZED_SCATTER,
      ),
  )
  def test_auto_fp8_scatter_format(
      self,
      *,
      remote_scatter: bool = True,
      x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      hidden_size: int = 4096,
      w2_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
      w2_quant: tensor_spec.WeightQuantSpec | None = _DEFAULT_SUBCHANNEL,
      chip: pltpu.ChipVersion | None = pltpu.ChipVersion.TPU_8I,
      gmm_tile_n: int | None = None,
      scatter_format: out_format_lib.ActivationFormat | None = None,
      expected: out_format_lib.ResolvedActivationFormat,
  ):
    user_gmm_plan = (
        None
        if gmm_tile_n is None
        else gmm_plan.RoutingGmmPlan(tile_n=gmm_tile_n)
    )
    plan = moe_plan.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        scatter_format=scatter_format,
        gmm_plan=user_gmm_plan,
    )
    spec = _make_spec(
        x_dtype=x_dtype,
        hidden_size=hidden_size,
        w2_dtype=w2_dtype,
        w2_quant=w2_quant,
    )
    resolved = moe_plan.ResolvedMoEPlan.create(
        plan,
        spec=spec,
        tpu_info=None if chip is None else _tpu_info(chip),
    )
    self.assertEqual(resolved.scatter_format, expected)

  def test_resolved_moe_plan_preserves_unresolved_kernel_plans(self):
    spec = _make_spec(x_dtype=jnp.bfloat16)
    default_resolved = moe_plan.ResolvedMoEPlan.create(None, spec=spec)
    self.assertIsNone(default_resolved.gmm_plan)
    self.assertIsNone(default_resolved.pack_plan)
    self.assertIsNone(default_resolved.combine_plan)

    user_gmm_plan = gmm_plan.RoutingGmmPlan(tile_m=32)
    user_pack_plan = pack_plan.InputPackPlan(tile_rows=16)
    user_combine_plan = combine_plan.OutputReducePlan(tokens_per_batch=16)
    resolved = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gmm_plan=user_gmm_plan,
            pack_plan=user_pack_plan,
            combine_plan=user_combine_plan,
        ),
        spec=spec,
    )
    self.assertIs(resolved.gmm_plan, user_gmm_plan)
    self.assertIs(resolved.pack_plan, user_pack_plan)
    self.assertIs(resolved.combine_plan, user_combine_plan)

  def test_phased_collective_plan_raises(self):
    spec = _make_spec(x_dtype=jnp.bfloat16)
    plan = moe_plan.RoutingMoEPlan(
        collective_plan=collective_plan.InputCollectivePlan(
            mode=collective_plan.InputCollectiveMode.ALL2ALL, num_phases=2
        )
    )
    with self.assertRaisesRegex(NotImplementedError, "Phased input collective"):
      moe_plan.ResolvedMoEPlan.create(plan, spec=spec)


if __name__ == "__main__":
  absltest.main()
