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

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan

_DEFAULT_SUBCHANNEL = tensor_spec.SubchannelQuantSpec(
    block_size=512, is_replicated_scale=False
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
    experts: int = 64,
    topk: int = 2,
    inter: int = 1024,
    ep_size: int | None = None,
    tp_size: int = 1,
    use_sp: bool | None = None,
    reduce_output: bool = True,
    w1_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w1_quant: tensor_spec.WeightQuantSpec | None = None,
    w2_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w2_quant: tensor_spec.WeightQuantSpec | None = None,
) -> moe_spec_lib.RoutingMoESpec:
  resolved_ep = num_gather_shards if ep_size is None else ep_size
  resolved_sp = (resolved_ep * tp_size > 1) if use_sp is None else use_sp
  gather_shards = resolved_ep * tp_size if resolved_sp else 1
  mesh = sharding.AbstractMesh((resolved_ep, tp_size), ("ep", "tp"))
  return moe_spec_lib.RoutingMoESpec.create(
      x=tensor_spec.ActivationSpec(
          row_size=local_num_tokens * gather_shards,
          col_size=hidden_size,
          dtype=jnp.dtype(x_dtype),
          quant=None,
      ),
      topk=topk,
      w1=tensor_spec.WeightSpec(
          group_size=experts,
          in_size=hidden_size,
          out_size=2 * inter,
          dtype=jnp.dtype(w1_dtype),
          quant=w1_quant,
          has_bias=False,
          fused_gate_up=True,
      ),
      w2=tensor_spec.WeightSpec(
          group_size=experts,
          in_size=inter,
          out_size=hidden_size,
          dtype=jnp.dtype(w2_dtype),
          quant=w2_quant,
          has_bias=False,
          fused_gate_up=False,
      ),
      activation="silu",
      mesh=mesh,
      ep_axis="ep" if resolved_ep > 1 else None,
      tp_axis="tp" if tp_size > 1 else None,
      use_sp=resolved_sp,
      reduce_output=reduce_output,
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
          local_num_tokens=256,
          expected_fp8=True,
      ),
      dict(
          testcase_name="tpu_7x_subchannel_w",
          chip=pltpu.ChipVersion.TPU_7X,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=512, is_replicated_scale=False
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
          local_num_tokens=128,
          quant_gather_min_local_tokens=128,
          expected_fp8=True,
      ),
      dict(
          testcase_name="custom_min_tokens_disables_fp8",
          local_num_tokens=512,
          quant_gather_min_local_tokens=1024,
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
          local_num_tokens=255,
          expected_fp8=False,
      ),
      dict(
          testcase_name="decode_batch",
          local_num_tokens=16,
          expected_fp8=False,
      ),
      dict(
          testcase_name="single_gather_shard",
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
          testcase_name="mxfp8_block_scaled_weights",
          w1_quant=tensor_spec.BlockScaledQuantSpec(scale_rows=32),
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
              block_size=64, is_replicated_scale=False
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="small_weight_quant_block_fp8_override",
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=64, is_replicated_scale=False
          ),
          matmul_dtype=jnp.float8_e4m3fn,
          expected_fp8=True,
      ),
      dict(
          testcase_name="unaligned_hidden_size",
          hidden_size=768,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=256, is_replicated_scale=False
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="non_dividing_weight_quant_block",
          hidden_size=3072,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=384, is_replicated_scale=False
          ),
          expected_fp8=False,
      ),
      dict(
          testcase_name="per_channel_non_dividing_weight_block",
          hidden_size=3072,
          w1_quant=tensor_spec.SubchannelQuantSpec(
              block_size=3072, is_replicated_scale=False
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
      quant_gather_min_local_tokens: int | None = None,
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
        and quant_gather_min_local_tokens is None
        and user_gmm_plan is None
    ):
      plan = None
    else:
      plan = moe_plan.RoutingMoEPlan(
          gather_format=gather_format,
          gmm_plan=user_gmm_plan,
          quant_gather_min_local_tokens=quant_gather_min_local_tokens,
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

  def test_invalid_quant_gather_min_local_tokens_raises(self):
    with self.assertRaisesRegex(
        ValueError, "quant_gather_min_local_tokens must be non-negative"
    ):
      moe_plan.RoutingMoEPlan(quant_gather_min_local_tokens=-1)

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
          w2_quant=tensor_spec.BlockScaledQuantSpec(scale_rows=32),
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
    self.assertIsNone(resolved.token_chunk_size)

  def test_token_chunk_size_validation_and_quant_gather(self):
    with self.assertRaisesRegex(
        ValueError, "token_chunk_size must be non-negative"
    ):
      moe_plan.RoutingMoEPlan(token_chunk_size=-16)

    spec_512 = _make_spec(
        local_num_tokens=512,
        num_gather_shards=8,
        w1_dtype=jnp.float8_e4m3fn,
        w1_quant=_DEFAULT_SUBCHANNEL,
    )
    # 512 local tokens x 8 shards = 4096 global tokens. Chunking to 1024 global
    # tokens reduces each pack call to 128 local tokens (< default 256).
    resolved_small_chunk = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(token_chunk_size=1024),
        spec=spec_512,
        tpu_info=_tpu_info(),
    )
    self.assertEqual(resolved_small_chunk.token_chunk_size, 1024)
    self.assertEqual(resolved_small_chunk.gather_format.dtype, jnp.bfloat16)

    resolved_large_chunk = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(token_chunk_size=2048),
        spec=spec_512,
        tpu_info=_tpu_info(),
    )
    self.assertEqual(resolved_large_chunk.token_chunk_size, 2048)
    self.assertEqual(resolved_large_chunk.gather_format, _FP8_GATHER)

    # Chunk larger than global tokens does not inflate effective local tokens.
    spec_128 = _make_spec(
        local_num_tokens=128,
        num_gather_shards=8,
        w1_dtype=jnp.float8_e4m3fn,
        w1_quant=_DEFAULT_SUBCHANNEL,
    )
    resolved_oversized_chunk = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(token_chunk_size=8192),
        spec=spec_128,
        tpu_info=_tpu_info(),
    )
    self.assertEqual(resolved_oversized_chunk.gather_format.dtype, jnp.bfloat16)

    with self.assertRaisesRegex(
        ValueError, "token_chunk_size must be positive"
    ):
      dataclasses.replace(resolved_large_chunk, token_chunk_size=0)

  @parameterized.named_parameters(
      dict(
          testcase_name="compute_bound_fp8_ep8_picks_c4",
          total_tokens=32768,
          experts=128,
          topk=4,
          hidden=7168,
          inter=4096,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=8,
          tp_size=1,
          remote_scatter=False,
          expected_chunk=8192,
      ),
      dict(
          testcase_name="compute_bound_fp8_tp8_picks_c4",
          total_tokens=32768,
          experts=128,
          topk=4,
          hidden=7168,
          inter=4096,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=1,
          tp_size=8,
          remote_scatter=False,
          expected_chunk=8192,
      ),
      dict(
          testcase_name="weight_bw_bound_512e_8k_stays_unchunked",
          total_tokens=8192,
          experts=512,
          topk=10,
          hidden=4096,
          inter=1024,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=8,
          tp_size=1,
          remote_scatter=False,
          expected_chunk=None,
      ),
      dict(
          testcase_name="large_batch_512e_32k_chunks",
          total_tokens=32768,
          experts=512,
          topk=10,
          hidden=4096,
          inter=1024,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=8,
          tp_size=1,
          remote_scatter=False,
          expected_chunk=16384,
      ),
      dict(
          testcase_name="large_batch_512e_32k_remote_stays_unchunked",
          total_tokens=32768,
          experts=512,
          topk=10,
          hidden=4096,
          inter=1024,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=8,
          tp_size=1,
          remote_scatter=True,
          expected_chunk=None,
      ),
      dict(
          testcase_name="large_batch_bf16_32k_remote_picks_c2",
          total_tokens=32768,
          experts=128,
          topk=8,
          hidden=4096,
          inter=1536,
          w_dtype=jnp.bfloat16,
          quant=None,
          ep_size=8,
          tp_size=1,
          remote_scatter=True,
          expected_chunk=16384,
      ),
      dict(
          testcase_name="hybrid_ep4_tp2_16k_picks_c2",
          total_tokens=16384,
          experts=160,
          topk=8,
          hidden=6144,
          inter=2560,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=4,
          tp_size=2,
          remote_scatter=False,
          expected_chunk=8192,
      ),
      dict(
          testcase_name="narrow_tp8_8k_stays_unchunked",
          total_tokens=8192,
          experts=160,
          topk=8,
          hidden=6144,
          inter=2560,
          w_dtype=jnp.float8_e4m3fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=1,
          tp_size=8,
          remote_scatter=False,
          expected_chunk=None,
      ),
      dict(
          testcase_name="bf16_weights_8k_picks_c2",
          total_tokens=8192,
          experts=128,
          topk=8,
          hidden=4096,
          inter=1536,
          w_dtype=jnp.bfloat16,
          quant=None,
          ep_size=8,
          tp_size=1,
          remote_scatter=False,
          expected_chunk=4096,
      ),
      dict(
          testcase_name="fp4_weights_8k_picks_c2",
          total_tokens=8192,
          experts=128,
          topk=4,
          hidden=3072,
          inter=3072,
          w_dtype=jnp.float4_e2m1fn,
          quant=_DEFAULT_SUBCHANNEL,
          ep_size=8,
          tp_size=1,
          remote_scatter=False,
          expected_chunk=4096,
      ),
  )
  def test_auto_token_chunk_size_heuristic(
      self,
      *,
      total_tokens: int,
      experts: int,
      topk: int,
      hidden: int,
      inter: int,
      w_dtype: jax.typing.DTypeLike,
      quant: tensor_spec.WeightQuantSpec | None,
      ep_size: int,
      tp_size: int,
      remote_scatter: bool,
      expected_chunk: int | None,
  ):
    w2_quant = quant
    if (
        isinstance(quant, tensor_spec.SubchannelQuantSpec)
        and (inter // quant.block_size) % tp_size != 0
    ):
      w2_quant = tensor_spec.SubchannelQuantSpec(
          block_size=inter, is_replicated_scale=False
      )
    spec = _make_spec(
        hidden_size=hidden,
        local_num_tokens=total_tokens // (ep_size * tp_size),
        experts=experts,
        topk=topk,
        inter=inter,
        ep_size=ep_size,
        tp_size=tp_size,
        use_sp=True,
        w1_dtype=w_dtype,
        w1_quant=quant,
        w2_dtype=w_dtype,
        w2_quant=w2_quant,
    )
    resolved = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(remote_scatter=remote_scatter),
        spec=spec,
        tpu_info=_tpu_info(pltpu.ChipVersion.TPU_7X),
    )
    self.assertEqual(resolved.token_chunk_size, expected_chunk)

  def test_auto_token_chunk_size_guards_and_override(self):
    tpu_info = _tpu_info(pltpu.ChipVersion.TPU_7X)
    spec_kwargs = dict(
        hidden_size=7168,
        local_num_tokens=4096,
        experts=128,
        topk=4,
        inter=4096,
        ep_size=8,
        tp_size=1,
        use_sp=True,
        reduce_output=True,
        w1_dtype=jnp.float8_e4m3fn,
        w1_quant=_DEFAULT_SUBCHANNEL,
        w2_dtype=jnp.float8_e4m3fn,
        w2_quant=_DEFAULT_SUBCHANNEL,
    )
    base_spec = _make_spec(**spec_kwargs)
    # token_chunk_size=0 explicitly disables auto-chunking.
    disabled = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(token_chunk_size=0),
        spec=base_spec,
        tpu_info=tpu_info,
    )
    self.assertIsNone(disabled.token_chunk_size)

    # Missing tpu_info disables auto-chunking even on compute-bound SP shapes.
    self.assertIsNone(
        moe_plan.ResolvedMoEPlan.create(
            None, spec=base_spec, tpu_info=None
        ).token_chunk_size
    )

    # Non-SP or unreduced outputs do not auto-chunk.
    non_sp = moe_plan.ResolvedMoEPlan.create(
        None,
        spec=_make_spec(**{**spec_kwargs, "use_sp": False}),
        tpu_info=tpu_info,
    )
    self.assertIsNone(non_sp.token_chunk_size)
    unreduced = moe_plan.ResolvedMoEPlan.create(
        None,
        spec=_make_spec(**{**spec_kwargs, "reduce_output": False}),
        tpu_info=tpu_info,
    )
    self.assertIsNone(unreduced.token_chunk_size)

    # Auto-chunking does not pick a chunk size that disables FP8 quant-gather.
    small_sp = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(quant_gather_min_local_tokens=3000),
        spec=base_spec,
        tpu_info=tpu_info,
    )
    self.assertIsNone(small_sp.token_chunk_size)
    self.assertEqual(small_sp.gather_format, _FP8_GATHER)

    # Zero/odd local_num_tokens do not crash or emit invalid chunk sizes.
    self.assertIsNone(
        moe_plan.ResolvedMoEPlan.create(
            None,
            spec=_make_spec(**{**spec_kwargs, "local_num_tokens": 0}),
            tpu_info=tpu_info,
        ).token_chunk_size
    )
    self.assertIsNone(
        moe_plan.ResolvedMoEPlan.create(
            None,
            spec=_make_spec(**{**spec_kwargs, "local_num_tokens": 4095}),
            tpu_info=tpu_info,
        ).token_chunk_size
    )
    # 2 * odd local_num_tokens can pick C=2 while skipping indivisible C=4.
    even_only = moe_plan.ResolvedMoEPlan.create(
        None,
        spec=_make_spec(**{**spec_kwargs, "local_num_tokens": 2 * 2047}),
        tpu_info=tpu_info,
    )
    self.assertEqual(even_only.token_chunk_size, 2047 * 8)

    # Explicit gmm_plan.matmul_dtype and w2_matmul_dtype overrides are
    # respected by the roofline model: a shape that stays unchunked under FP8
    # MXU rates chunks when matmul_dtype or w2_matmul_dtype drops to BF16.
    bf16_sensitive_spec = _make_spec(
        hidden_size=4096,
        local_num_tokens=1024,
        experts=256,
        topk=8,
        inter=1024,
        ep_size=8,
        tp_size=1,
        use_sp=True,
        w1_dtype=jnp.float8_e4m3fn,
        w1_quant=_DEFAULT_SUBCHANNEL,
        w2_dtype=jnp.float8_e4m3fn,
        w2_quant=_DEFAULT_SUBCHANNEL,
    )
    self.assertIsNone(
        moe_plan.ResolvedMoEPlan.create(
            None, spec=bf16_sensitive_spec, tpu_info=tpu_info
        ).token_chunk_size
    )
    bf16_override = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gmm_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16)
        ),
        spec=bf16_sensitive_spec,
        tpu_info=tpu_info,
    )
    self.assertIsNotNone(bf16_override.token_chunk_size)

    w2_bf16_override = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gmm_plan=gmm_plan.RoutingGmmPlan(w2_matmul_dtype=jnp.bfloat16)
        ),
        spec=bf16_sensitive_spec,
        tpu_info=tpu_info,
    )
    self.assertIsNotNone(w2_bf16_override.token_chunk_size)

    # Explicit gather_format=FP8 does not apply the auto quant-gather floor.
    explicit_fp8 = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gather_format=out_format_lib.ActivationFormat(
                dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
            ),
            quant_gather_min_local_tokens=3000,
        ),
        spec=base_spec,
        tpu_info=tpu_info,
    )
    self.assertEqual(explicit_fp8.token_chunk_size, 8192)

  def test_chunk_pipeline_schedule_and_remote_scatter_contention(self):
    defaults = moe_plan.MoEPlanDefaults.create()
    # Pick rates where gmm_time_s = 1.0 s, ag = 1.2 s, rs = 1.2 s.
    # For C=2: ag/2=0.6, rs/2=0.6, gmm=1.0 -> AG and RS do not overlap each
    # other, so pipeline = 0.6 + 1.0 + 1.0 + 0.6 = 3.2 (not 3.4).
    inputs = moe_plan._ChunkCostInputs(
        total_tokens=16384,
        topk=8,
        global_experts=128,
        ep_size=8,
        hidden_size=4096,
        local_intermediate=1024,
        mxu_ops=1e30,
        intermediate_pad_efficiency=1.0,
        tile_pad=0.0,
        hbm_time_s=1.0,
        all_gather_time_s=1.2,
        reduce_scatter_time_s=1.2,
        remote_scatter_ici_time_s=0.0,
        defaults=defaults,
    )
    self.assertAlmostEqual(
        moe_plan._estimate_chunked_latency_s(1, inputs),
        3.4 + defaults.chunk_launch_overhead_s,
    )
    self.assertAlmostEqual(
        moe_plan._estimate_chunked_latency_s(2, inputs),
        3.2 + 2 * defaults.chunk_launch_overhead_s,
    )
    # For C=4: ag/4=0.3, rs/4=0.3, ag/4+rs/4=0.6 < gmm=1.0 ->
    # 0.3 + 1.0 + 2*1.0 + 1.0 + 0.3 = 4.6.
    self.assertAlmostEqual(
        moe_plan._estimate_chunked_latency_s(4, inputs),
        4.6 + 4 * defaults.chunk_launch_overhead_s,
    )

    # With remote_scatter=True (rs=0, rem_ici=1.2, ag=1.2), step 0 has
    # ag/2 + rem/2 = 1.2 > gmm=1.0, so ICI contention raises C=2 latency.
    remote_no_cont = dataclasses.replace(
        inputs, reduce_scatter_time_s=0.0, remote_scatter_ici_time_s=0.0
    )
    remote_cont = dataclasses.replace(
        inputs, reduce_scatter_time_s=0.0, remote_scatter_ici_time_s=1.2
    )
    self.assertAlmostEqual(
        moe_plan._estimate_chunked_latency_s(2, remote_no_cont),
        2.6 + 2 * defaults.chunk_launch_overhead_s,
    )
    self.assertAlmostEqual(
        moe_plan._estimate_chunked_latency_s(2, remote_cont),
        2.8 + 2 * defaults.chunk_launch_overhead_s,
    )

  def test_auto_token_chunk_size_across_tpu_generations(self):
    # TPU_8T with BlockScaledQuantSpec FP8 exercises block-scaled scale bytes
    # and TPU_8T FP8 MXU throughput.
    tpu_8t = _tpu_info(pltpu.ChipVersion.TPU_8T)
    block_scaled_spec = _make_spec(
        hidden_size=4096,
        local_num_tokens=4096,
        experts=128,
        topk=8,
        inter=2048,
        ep_size=8,
        tp_size=1,
        use_sp=True,
        w1_dtype=jnp.float8_e4m3fn,
        w1_quant=tensor_spec.BlockScaledQuantSpec(scale_rows=128),
        w2_dtype=jnp.float8_e4m3fn,
        w2_quant=tensor_spec.BlockScaledQuantSpec(scale_rows=64),
    )
    resolved_8t_bs = moe_plan.ResolvedMoEPlan.create(
        None, spec=block_scaled_spec, tpu_info=tpu_8t
    )
    self.assertIsNotNone(resolved_8t_bs.token_chunk_size)

    # TPU_8T with FP4 matmul uses 4-bit MXU throughput (12x BF16), so a
    # compute-light FP4 shape that chunks under BF16 stays unchunked under FP4.
    fp4_spec = _make_spec(
        hidden_size=4096,
        local_num_tokens=2048,
        experts=128,
        topk=4,
        inter=2048,
        ep_size=8,
        tp_size=1,
        use_sp=True,
        w1_dtype=jnp.float4_e2m1fn,
        w1_quant=_DEFAULT_SUBCHANNEL,
        w2_dtype=jnp.float4_e2m1fn,
        w2_quant=_DEFAULT_SUBCHANNEL,
    )
    resolved_8t_fp4 = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gmm_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float4_e2m1fn)
        ),
        spec=fp4_spec,
        tpu_info=tpu_8t,
    )
    resolved_8t_bf16 = moe_plan.ResolvedMoEPlan.create(
        moe_plan.RoutingMoEPlan(
            gmm_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16)
        ),
        spec=fp4_spec,
        tpu_info=tpu_8t,
    )
    self.assertIsNone(resolved_8t_fp4.token_chunk_size)
    self.assertIsNotNone(resolved_8t_bf16.token_chunk_size)

    # TPU_V5P Megacore (num_cores=2) scales both HBM BW and MXU throughput by
    # num_cores cleanly without error.
    tpu_v5p_2c = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V5P, num_cores=2
    )
    v5p_spec = _make_spec(
        hidden_size=4096,
        local_num_tokens=2048,
        experts=128,
        topk=8,
        inter=1536,
        ep_size=8,
        tp_size=1,
        use_sp=True,
        w1_dtype=jnp.bfloat16,
        w2_dtype=jnp.bfloat16,
    )
    resolved_v5p = moe_plan.ResolvedMoEPlan.create(
        None, spec=v5p_spec, tpu_info=tpu_v5p_2c
    )
    self.assertIsNotNone(resolved_v5p.token_chunk_size)

    # TPU_V6E auto-chunks compute-bound BF16 prefill cleanly.
    tpu_v6e = _tpu_info(pltpu.ChipVersion.TPU_V6E)
    resolved_v6e = moe_plan.ResolvedMoEPlan.create(
        None, spec=v5p_spec, tpu_info=tpu_v6e
    )
    self.assertIsNotNone(resolved_v6e.token_chunk_size)


if __name__ == "__main__":
  absltest.main()
