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
"""Unit tests for RoutingGmmConfig."""

import dataclasses
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm.memory import data_ref
from tokamax._src.ops.experimental.routing_moe.gmm.memory import sram_io


def _tpu_info() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)


def _make_config(
    num_tokens: int,
    custom_plan: gmm_plan.RoutingGmmPlan | None = None,
    *,
    x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_format: out_format_lib.ActivationFormat | None = None,
    size_ep: int = 1,
    size_k: int = 2560,
    size_n: int = 1280,
    quantize_w: bool = True,
    w_dtype: jax.typing.DTypeLike | None = None,
    w_q_block_size: int | None = None,
    fuse_act: str | None = None,
    with_w2: bool = False,
    routed: bool = True,
    top_k: int = 10,
    e4m3_scale: bool = False,
) -> gmm_config.RoutingGmmConfig:
  """Builds a RoutingGmmConfig for a 512-expert, top-`top_k` MoE layer."""
  num_experts, ep_size = 512, 4
  w_q_block_size = w_q_block_size if w_q_block_size is not None else size_k
  resolved_x_dtype = jnp.dtype(x_dtype)
  x = spec.ActivationSpec(
      row_size=num_tokens,
      col_size=size_k,
      dtype=resolved_x_dtype,
      quant=None,
  )
  w_quant = None
  if quantize_w:
    w_quant = spec.SubchannelQuantSpec(
        block_size=w_q_block_size,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float8_e4m3fn if e4m3_scale else jnp.float32),
    )
  default_w_dtype = (
      jnp.dtype(jnp.float4_e2m1fn)
      if quantize_w and e4m3_scale
      else (jnp.dtype(jnp.float8_e4m3fn) if quantize_w else resolved_x_dtype)
  )
  resolved_w_dtype = (
      jnp.dtype(w_dtype) if w_dtype is not None else default_w_dtype
  )
  w = spec.WeightSpec(
      group_size=num_experts // ep_size,
      in_size=size_k,
      out_size=size_n,
      dtype=resolved_w_dtype,
      quant=w_quant,
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=fuse_act is not None,
  )
  w2 = None
  if with_w2:
    assert fuse_act is not None
    w2 = spec.WeightSpec(
        group_size=num_experts // ep_size,
        in_size=size_n // 2,
        out_size=size_k,
        dtype=resolved_w_dtype,
        quant=w_quant,
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
  routed_rows = num_tokens * top_k
  gather = scatter = None
  if routed:
    gather = spec.RoutingSpec(num_indices=routed_rows, remote_axis=None)
    scatter = spec.RoutingSpec(
        num_indices=routed_rows,
        remote_axis=None if size_ep == 1 else ("ep",),
    )
  resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=x.dtype,
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  gmm_spec = gmm_spec_lib.RoutingGmmSpec(
      x=x,
      w=w,
      w2=w2,
      gather=gather,
      scatter=scatter,
      num_global_groups=num_experts,
      fuse_act=fuse_act,
      size_ep=size_ep,
      size_row_group=routed_rows,
  )
  tpu_info = _tpu_info()
  resolved_plan = gmm_plan.ResolvedGmmPlan.create(
      custom_plan,
      spec=gmm_spec,
      out_format=resolved_out_format,
      tpu_info=tpu_info,
  )
  return gmm_config.RoutingGmmConfig.create(
      spec=gmm_spec,
      out_format=resolved_out_format,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )


class OutSpecAndValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="unquantized",
          quantize_w=False,
          custom_plan=None,
          expected=gmm_config.MatmulMode.UNQUANTIZED,
      ),
      dict(
          testcase_name="quantized",
          quantize_w=True,
          custom_plan=None,
          expected=gmm_config.MatmulMode.QUANTIZED,
      ),
      dict(
          testcase_name="weight_only",
          quantize_w=True,
          custom_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16),
          expected=gmm_config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER,
      ),
      dict(
          testcase_name="small_w_block",
          quantize_w=True,
          custom_plan=None,
          w_q_block_size=128,
          expected=gmm_config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE,
      ),
      dict(
          testcase_name="small_w_block_quantized_x",
          quantize_w=True,
          custom_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.float8_e4m3fn),
          w_q_block_size=128,
          expected=gmm_config.MatmulMode.QUANTIZED,
      ),
  )
  def test_matmul_mode(
      self,
      quantize_w: bool,
      custom_plan: gmm_plan.RoutingGmmPlan | None,
      expected: gmm_config.MatmulMode,
      w_q_block_size: int | None = None,
  ):
    cfg = _make_config(
        8, custom_plan, quantize_w=quantize_w, w_q_block_size=w_q_block_size
    )
    self.assertEqual(cfg.compute.matmul_mode, expected)

  def test_default_out_format_uses_input_dtype_and_unquantized(self):
    cfg = _make_config(8)
    self.assertFalse(cfg.defer_out_to_stash)
    self.assertEqual(
        cfg.out.spec,
        spec.ActivationSpec(
            row_size=80,
            col_size=1280,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
        ),
    )

  def test_quantized_out_enables_defer_out_to_stash(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    self.assertTrue(
        _make_config(8, out_format=fmt, size_n=1024).defer_out_to_stash
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="single_eager",
          tile_k2=1536,
          delay_copy_out=False,
          expected_steps=(("first", True, True, True),),
      ),
      dict(
          testcase_name="single_delayed",
          tile_k2=1536,
          delay_copy_out=True,
          expected_steps=(("first", True, True, True),),
      ),
      dict(
          testcase_name="pair_eager",
          tile_k2=768,
          delay_copy_out=False,
          expected_steps=(
              ("first", True, False, True),
              ("last", False, True, False),
          ),
      ),
      dict(
          testcase_name="pair_delayed",
          tile_k2=768,
          delay_copy_out=True,
          expected_steps=(
              ("first", True, False, False),
              ("last", False, True, True),
          ),
      ),
      dict(
          testcase_name="triple_delayed",
          tile_k2=512,
          delay_copy_out=True,
          expected_steps=(
              ("first", True, False, False),
              ("second", False, False, True),
              ("last", False, True, False),
          ),
      ),
      dict(
          testcase_name="triple_eager",
          tile_k2=512,
          delay_copy_out=False,
          expected_steps=(
              ("first", True, False, True),
              ("mid", False, False, False),
              ("last", False, True, False),
          ),
      ),
      dict(
          testcase_name="quad_delayed",
          tile_k2=384,
          delay_copy_out=True,
          expected_steps=(
              ("first", True, False, False),
              ("second", False, False, True),
              ("mid", False, False, False),
              ("last", False, True, False),
          ),
      ),
      dict(
          testcase_name="quad_eager",
          tile_k2=384,
          delay_copy_out=False,
          expected_steps=(
              ("first", True, False, True),
              ("mid", False, False, False),
              ("last", False, True, False),
          ),
      ),
  )
  def test_k2_steps(
      self,
      tile_k2: int,
      delay_copy_out: bool,
      expected_steps: tuple[tuple[str, bool, bool, bool], ...],
  ):
    cfg = _make_config(
        8,
        gmm_plan.RoutingGmmPlan(
            tile_m=16,
            bucket_base=16,
            tile_k2=tile_k2,
            tile_n=1024,
            fuse_up_and_down=True,
            delay_copy_out=delay_copy_out,
        ),
        size_k=1024,
        size_n=3072,
        quantize_w=False,
        fuse_act="silu",
        with_w2=True,
    )
    self.assertEqual(
        tuple(
            (s.name, s.is_first, s.is_last, s.copy_out) for s in cfg.k2_steps
        ),
        expected_steps,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="single",
          tile_k2=1536,
          expected=gmm_config.K2DispatchMode.SINGLE,
      ),
      dict(
          testcase_name="binary",
          tile_k2=768,
          expected=gmm_config.K2DispatchMode.BINARY,
      ),
      dict(
          testcase_name="triple",
          tile_k2=512,
          expected=gmm_config.K2DispatchMode.SWITCH,
      ),
      dict(
          testcase_name="quad",
          tile_k2=384,
          expected=gmm_config.K2DispatchMode.SWITCH,
      ),
  )
  def test_k2_dispatch(self, tile_k2: int, expected: gmm_config.K2DispatchMode):
    cfg = _make_config(
        8,
        gmm_plan.RoutingGmmPlan(
            tile_m=16,
            bucket_base=16,
            tile_k2=tile_k2,
            tile_n=1024,
            fuse_up_and_down=True,
        ),
        size_k=1024,
        size_n=3072,
        quantize_w=False,
        fuse_act="silu",
        with_w2=True,
    )
    self.assertEqual(cfg.k2_dispatch, expected)

  def test_remote_scatter_divides_out_rows_by_size_ep(self):
    out_spec = _make_config(8, size_ep=4).out.spec
    self.assertEqual(out_spec.row_size, 20)
    self.assertEqual(out_spec.col_size, 1280)

  @parameterized.parameters(1024, 1536)
  def test_tile_size_quant_format_resolves_to_tile_n(self, size_n: int):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    out_spec = _make_config(8, out_format=fmt, size_n=size_n).out.spec
    self.assertEqual(out_spec.dtype, jnp.dtype(jnp.float8_e4m3fn))
    self.assertEqual(
        out_spec.quant,
        spec.LaneStridedQuantSpec(block_col_size=size_n),
    )

  def test_n_tiled_quantized_output_resolves_per_tile_scales(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    cfg = _make_config(
        8,
        gmm_plan.RoutingGmmPlan(tile_n=512),
        out_format=fmt,
        size_n=1536,
    )
    self.assertEqual(cfg.num_n, 3)
    self.assertEqual(
        cfg.out.spec.quant, spec.LaneStridedQuantSpec(block_col_size=512)
    )
    self.assertEqual(cfg.out.spec.num_logical_chunks, 3)
    self.assertEqual(cfg.out.spec.num_scale_chunks, 3)
    self.assertEqual(cfg.out.spec.num_physical_chunks, 6)

  def test_explicit_quant_block_col_size_matching_tile_n_is_preserved(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.LaneStrided(block_col_size=1024),
    )
    out_spec = _make_config(8, out_format=fmt, size_n=1024).out.spec
    self.assertEqual(
        out_spec.quant,
        spec.LaneStridedQuantSpec(block_col_size=1024),
    )

  def test_explicit_quant_block_col_size_mismatching_tile_n_raises(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.LaneStrided(block_col_size=512),
    )
    with self.assertRaisesRegex(
        ValueError, "Output quantization block_col_size"
    ):
      _make_config(8, out_format=fmt, size_n=1024)

  def test_subchannel_out_quant_on_gmm_raises_not_implemented(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=512),
    )
    with self.assertRaisesRegex(NotImplementedError, "Only LaneStrided"):
      _make_config(8, out_format=fmt, size_n=1024)

  @parameterized.named_parameters(
      dict(
          testcase_name="num_stash_buffers",
          custom_plan=gmm_plan.RoutingGmmPlan(num_stash_buffers=2),
      ),
      dict(
          testcase_name="stash_dtype",
          custom_plan=gmm_plan.RoutingGmmPlan(stash_dtype=jnp.bfloat16),
      ),
  )
  def test_stash_fields_on_unquantized_out_raise_value_error(
      self, custom_plan: gmm_plan.RoutingGmmPlan
  ):
    with self.assertRaisesRegex(
        ValueError, "has no effect when output is not quantized"
    ):
      _make_config(8, custom_plan)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_buffers",
          custom_plan=gmm_plan.RoutingGmmPlan(num_stash_buffers=0),
          expected_regex="num_stash_buffers other than 2",
      ),
      dict(
          testcase_name="one_buffer",
          custom_plan=gmm_plan.RoutingGmmPlan(num_stash_buffers=1),
          expected_regex="num_stash_buffers other than 2",
      ),
      dict(
          testcase_name="three_buffers",
          custom_plan=gmm_plan.RoutingGmmPlan(num_stash_buffers=3),
          expected_regex="num_stash_buffers other than 2",
      ),
      dict(
          testcase_name="float32_stash_dtype",
          custom_plan=gmm_plan.RoutingGmmPlan(stash_dtype=jnp.float32),
          expected_regex="stash_dtype other than bfloat16",
      ),
  )
  def test_unsupported_stash_fields_on_quantized_out_raise_not_implemented(
      self, custom_plan: gmm_plan.RoutingGmmPlan, expected_regex: str
  ):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    with self.assertRaisesRegex(NotImplementedError, expected_regex):
      _make_config(8, custom_plan, out_format=fmt, size_n=1024)

  def test_unquantized_f32_default_plan_promotes_acc_dtype_to_f32(self):
    cfg = _make_config(8, x_dtype=jnp.float32, quantize_w=False)
    self.assertEqual(cfg.out.spec.dtype, jnp.dtype(jnp.float32))
    self.assertEqual(cfg.plan.acc_dtype, jnp.dtype(jnp.float32))

  def test_acc_dtype_narrower_than_unquantized_out_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r"acc_dtype \(bfloat16\) must not be narrower than output dtype"
        r" \(float32\)",
    ):
      _make_config(
          8,
          gmm_plan.RoutingGmmPlan(acc_dtype=jnp.bfloat16),
          x_dtype=jnp.float32,
          quantize_w=False,
      )

  def test_unsupported_unquantized_out_dtype_raises(self):
    with self.assertRaisesRegex(
        NotImplementedError,
        "Unquantized output dtype must be bfloat16 or float32",
    ):
      _make_config(8, x_dtype=jnp.float16, quantize_w=False)

  @parameterized.named_parameters(
      dict(
          testcase_name="untiled_fused",
          fuse_act="silu",
          tile_n=None,
          expected=True,
      ),
      dict(
          testcase_name="unfused",
          fuse_act=None,
          tile_n=None,
          expected=False,
      ),
      dict(
          testcase_name="tiled_fused",
          fuse_act="silu",
          tile_n=256,
          expected=False,
      ),
      dict(
          testcase_name="untiled_fused_w2",
          fuse_act="silu",
          with_w2=True,
          tile_n=None,
          expected=True,
      ),
      dict(
          testcase_name="tiled_k2_fused_w2",
          fuse_act="silu",
          with_w2=True,
          tile_n=None,
          tile_k2=512,
          expected=False,
      ),
  )
  def test_fetch_contiguous_fused_w(
      self,
      fuse_act: str | None,
      tile_n: int | None,
      expected: bool,
      with_w2: bool = False,
      tile_k2: int | None = None,
  ):
    cfg = _make_config(
        8,
        gmm_plan.RoutingGmmPlan(
            tile_n=tile_n,
            tile_k2=tile_k2,
            fuse_up_and_down=True if with_w2 else None,
        ),
        size_n=2048 if with_w2 else 1536,
        w_q_block_size=512 if with_w2 else None,
        fuse_act=fuse_act,
        with_w2=with_w2,
    )
    self.assertEqual(cfg.fetch_contiguous_fused_w, expected)

  def test_explicit_tile_k2_must_hold_whole_e4m3_scale_words(self):
    def make(tile_k2: int) -> gmm_config.RoutingGmmConfig:
      # k2 = 1024 has 16 blocks of 64 rows, packed 4 per 32-bit word.
      return _make_config(
          8,
          gmm_plan.RoutingGmmPlan(tile_k2=tile_k2, fuse_up_and_down=True),
          size_n=2048,
          w_q_block_size=64,
          fuse_act="silu",
          with_w2=True,
          e4m3_scale=True,
      )

    self.assertEqual(make(256).plan.tile_k2, 256)
    # 128 / 64 = 2 blocks per slice, not a multiple of 4.
    with self.assertRaisesRegex(
        ValueError, r"tile_k2 \(128\) holds 2 .* multiple of 4"
    ):
      make(128)

  def _block_scaled_fixture(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    x = spec.ActivationSpec(
        row_size=16,
        col_size=1024,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
    )
    w = spec.WeightSpec(
        group_size=8,
        in_size=1024,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    gmm_spec = gmm_spec_lib.RoutingGmmSpec(
        x=x,
        w=w,
        w2=None,
        gather=None,
        scatter=None,
        num_global_groups=8,
        fuse_act=None,
        size_ep=1,
        size_row_group=0,
    )
    resolved_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    plan_8t = gmm_plan.ResolvedGmmPlan.create(
        None, spec=gmm_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    return gmm_spec, resolved_fmt, plan_8t, tpu_8t

  def test_block_scaled_config_resolves_w_quant(self):
    gmm_spec, resolved_fmt, plan_8t, tpu_8t = self._block_scaled_fixture()
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=gmm_spec, out_format=resolved_fmt, plan=plan_8t, tpu_info=tpu_8t
    )
    self.assertEqual(
        cfg.compute.matmul_mode, gmm_config.MatmulMode.BLOCK_SCALED
    )
    self.assertIsNone(cfg.compute.dynamic_quant)
    self.assertEqual(
        cfg.compute.w_quant,
        spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
    )
    self.assertIsNone(cfg.compute2)
    self.assertEqual(cfg.compute.matmul_dtype, jnp.dtype(jnp.float8_e5m2))
    self.assertIsNone(cfg.plan.x_quant_block_size)

    w1 = dataclasses.replace(gmm_spec.w, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=512,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    up_down_spec = dataclasses.replace(gmm_spec, w=w1, w2=w2, fuse_act="silu")
    up_down_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=up_down_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    up_down_cfg = gmm_config.RoutingGmmConfig.create(
        spec=up_down_spec,
        out_format=resolved_fmt,
        plan=up_down_plan,
        tpu_info=tpu_8t,
    )
    self.assertEqual(
        up_down_cfg.compute.matmul_mode, gmm_config.MatmulMode.BLOCK_SCALED
    )
    self.assertIsNone(up_down_cfg.compute.dynamic_quant)
    self.assertEqual(
        up_down_cfg.compute.w_quant,
        spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
    )
    assert up_down_cfg.compute2 is not None
    self.assertEqual(
        up_down_cfg.compute2.matmul_mode, gmm_config.MatmulMode.BLOCK_SCALED
    )
    self.assertIsNone(up_down_cfg.compute2.dynamic_quant)
    self.assertEqual(
        up_down_cfg.compute2.w_quant,
        spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False),
    )

  @parameterized.named_parameters(
      dict(testcase_name="tpu_7x", bad_chip=pltpu.ChipVersion.TPU_7X),
      dict(testcase_name="tpu_8i", bad_chip=pltpu.ChipVersion.TPU_8I),
  )
  def test_block_scaled_config_rejects_unsupported_chip(
      self, bad_chip: pltpu.ChipVersion
  ):
    gmm_spec, resolved_fmt, plan_8t, _ = self._block_scaled_fixture()
    with self.assertRaisesRegex(NotImplementedError, "requires TPU_8T"):
      gmm_config.RoutingGmmConfig.create(
          spec=gmm_spec,
          out_format=resolved_fmt,
          plan=plan_8t,
          tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(bad_chip),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="x_quant_block_size_set",
          overrides=dict(x_quant_block_size=512),
          exc=ValueError,
          err="not supported with BlockScaledQuantSpec",
      ),
      dict(
          testcase_name="invalid_matmul_dtype",
          overrides=dict(matmul_dtype=jnp.dtype(jnp.bfloat16)),
          exc=ValueError,
          err="Block-scaled matmul_dtype must be in",
      ),
      dict(
          testcase_name="invalid_matmul_dtype_fp4",
          overrides=dict(matmul_dtype=jnp.dtype(jnp.float4_e2m1fn)),
          w_dtype=jnp.dtype(jnp.float4_e2m1fn),
          exc=ValueError,
          err="Block-scaled matmul_dtype must be in",
      ),
  )
  def test_block_scaled_config_rejects_invalid_plan_options(
      self,
      overrides: dict[str, Any],
      exc: type[Exception],
      err: str,
      w_dtype: jnp.dtype | None = None,
  ):
    gmm_spec, resolved_fmt, plan_8t, tpu_8t = self._block_scaled_fixture()
    if w_dtype is not None:
      gmm_spec = dataclasses.replace(
          gmm_spec, w=dataclasses.replace(gmm_spec.w, dtype=w_dtype)
      )
    bad_plan = dataclasses.replace(plan_8t, **overrides)
    with self.assertRaisesRegex(exc, err):
      gmm_config.RoutingGmmConfig.create(
          spec=gmm_spec, out_format=resolved_fmt, plan=bad_plan, tpu_info=tpu_8t
      )

  def test_block_scaled_config_rejects_non_bf16_x(self):
    gmm_spec, _, plan_8t, tpu_8t = self._block_scaled_fixture()
    f32_x = dataclasses.replace(gmm_spec.x, dtype=jnp.dtype(jnp.float32))
    f32_spec = dataclasses.replace(gmm_spec, x=f32_x)
    f32_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=f32_x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    with self.assertRaisesRegex(NotImplementedError, "requires bfloat16 x"):
      gmm_config.RoutingGmmConfig.create(
          spec=f32_spec, out_format=f32_fmt, plan=plan_8t, tpu_info=tpu_8t
      )

  @parameterized.named_parameters(
      dict(testcase_name="w2_unquantized", w2_quant=None),
      dict(
          testcase_name="w2_subchannel",
          w2_quant=spec.SubchannelQuantSpec(
              block_size=512,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
      ),
  )
  def test_block_scaled_config_rejects_mismatched_w2_quant(
      self, w2_quant: spec.WeightQuantSpec | None
  ):
    gmm_spec, resolved_fmt, _, tpu_8t = self._block_scaled_fixture()
    w1 = dataclasses.replace(gmm_spec.w, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=512,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=w2_quant,
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    mismatch_spec = dataclasses.replace(gmm_spec, w=w1, w2=w2, fuse_act="silu")
    mismatch_plan = gmm_plan.ResolvedGmmPlan.create(
        None,
        spec=mismatch_spec,
        out_format=resolved_fmt,
        tpu_info=tpu_8t,
    )
    with self.assertRaisesRegex(
        NotImplementedError, "w2 must match the precision of w"
    ):
      gmm_config.RoutingGmmConfig.create(
          spec=mismatch_spec,
          out_format=resolved_fmt,
          plan=mismatch_plan,
          tpu_info=tpu_8t,
      )

  def test_block_scaled_config_rejects_unaligned_tile_k_and_tile_k2(self):
    gmm_spec, resolved_fmt, plan_8t, tpu_8t = self._block_scaled_fixture()
    unaligned_k_spec = dataclasses.replace(
        gmm_spec,
        x=dataclasses.replace(gmm_spec.x, col_size=192),
        w=dataclasses.replace(
            gmm_spec.w,
            in_size=192,
            quant=spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
        ),
    )
    unaligned_k_plan = dataclasses.replace(plan_8t, tile_k=192)
    with self.assertRaisesRegex(ValueError, "tile_k .* multiple of 128"):
      gmm_config.RoutingGmmConfig.create(
          spec=unaligned_k_spec,
          out_format=resolved_fmt,
          plan=unaligned_k_plan,
          tpu_info=tpu_8t,
      )

    w1 = dataclasses.replace(gmm_spec.w, out_size=384, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=192,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    unaligned_k2_spec = dataclasses.replace(
        gmm_spec, w=w1, w2=w2, fuse_act="silu"
    )
    unaligned_k2_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=unaligned_k2_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "tile_k2 .* multiple of 128"):
      gmm_config.RoutingGmmConfig.create(
          spec=unaligned_k2_spec,
          out_format=resolved_fmt,
          plan=unaligned_k2_plan,
          tpu_info=tpu_8t,
      )

  def test_block_scaled_config_rejects_invalid_scale_rows(self):
    gmm_spec, resolved_fmt, plan_8t, tpu_8t = self._block_scaled_fixture()
    bad_w_spec = dataclasses.replace(
        gmm_spec,
        x=dataclasses.replace(gmm_spec.x, col_size=1536),
        w=dataclasses.replace(
            gmm_spec.w,
            in_size=1536,
            quant=spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
        ),
    )
    bad_w_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bad_w_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "scale_rows must be 96 or 128"):
      gmm_config.RoutingGmmConfig.create(
          spec=bad_w_spec,
          out_format=resolved_fmt,
          plan=bad_w_plan,
          tpu_info=tpu_8t,
      )

    w1 = dataclasses.replace(gmm_spec.w, out_size=3072, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=1536,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=False),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    bad_w2_spec = dataclasses.replace(gmm_spec, w=w1, w2=w2, fuse_act="silu")
    bad_w2_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bad_w2_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "scale_rows must be 96 or 128"):
      gmm_config.RoutingGmmConfig.create(
          spec=bad_w2_spec,
          out_format=resolved_fmt,
          plan=bad_w2_plan,
          tpu_info=tpu_8t,
      )

    bad_k_spec = dataclasses.replace(
        gmm_spec,
        x=dataclasses.replace(gmm_spec.x, col_size=8),
        w=dataclasses.replace(gmm_spec.w, in_size=8),
    )
    bad_k_plan = dataclasses.replace(plan_8t, tile_k=8)
    with self.assertRaisesRegex(ValueError, "contracting size"):
      gmm_config.RoutingGmmConfig.create(
          spec=bad_k_spec,
          out_format=resolved_fmt,
          plan=bad_k_plan,
          tpu_info=tpu_8t,
      )

  def test_block_scaled_config_decontiguize_mixed_and_alignment(self):
    gmm_spec, resolved_fmt, _, tpu_8t = self._block_scaled_fixture()
    w1_quant = spec.BlockScaledQuantSpec(scale_rows=64, decontiguize=True)
    w2_quant = spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False)
    w1 = dataclasses.replace(gmm_spec.w, quant=w1_quant, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=512,
        out_size=1024,
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant=w2_quant,
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    mixed_spec = dataclasses.replace(gmm_spec, w=w1, w2=w2, fuse_act="silu")
    mixed_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=mixed_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=mixed_spec,
        out_format=resolved_fmt,
        plan=mixed_plan,
        tpu_info=tpu_8t,
    )
    self.assertEqual(cfg.compute.w_quant, w1_quant)
    assert cfg.compute2 is not None
    self.assertEqual(cfg.compute2.w_quant, w2_quant)

    bad_w_spec = dataclasses.replace(
        gmm_spec,
        x=dataclasses.replace(gmm_spec.x, col_size=128),
        w=dataclasses.replace(
            gmm_spec.w,
            in_size=128,
            quant=spec.BlockScaledQuantSpec(scale_rows=16, decontiguize=True),
        ),
    )
    bad_w_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bad_w_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "multiple of 256"):
      gmm_config.RoutingGmmConfig.create(
          spec=bad_w_spec,
          out_format=resolved_fmt,
          plan=bad_w_plan,
          tpu_info=tpu_8t,
      )

    bad_w2_spec = dataclasses.replace(
        mixed_spec,
        w=dataclasses.replace(w1, out_size=256),
        w2=dataclasses.replace(
            w2,
            in_size=128,
            quant=spec.BlockScaledQuantSpec(scale_rows=16, decontiguize=True),
        ),
    )
    bad_w2_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bad_w2_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "multiple of 256"):
      gmm_config.RoutingGmmConfig.create(
          spec=bad_w2_spec,
          out_format=resolved_fmt,
          plan=bad_w2_plan,
          tpu_info=tpu_8t,
      )

  def test_subchannel_config_rejects_missing_x_quant_block_size(self):
    cfg = _make_config(8)
    bad_plan = dataclasses.replace(cfg.plan, x_quant_block_size=None)
    resolved_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=cfg.spec.x.dtype,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    with self.assertRaisesRegex(
        ValueError, "x_quant_block_size is required for subchannel"
    ):
      gmm_config.RoutingGmmConfig.create(
          spec=cfg.spec,
          out_format=resolved_fmt,
          plan=bad_plan,
          tpu_info=_tpu_info(),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="without_routing",
          num_tokens=8,
          routed=False,
          top_k=10,
          expected_regex="smem_indices=True requires gather or scatter",
      ),
      dict(
          testcase_name="zero_rows",
          num_tokens=8,
          routed=True,
          top_k=0,
          expected_regex="size_out_m > 0",
      ),
      dict(
          testcase_name="smem_overflow",
          num_tokens=65536,
          routed=True,
          top_k=10,
          expected_regex="SMEM allocation",
      ),
  )
  def test_invalid_smem_indices_raises_value_error(
      self,
      num_tokens: int,
      routed: bool,
      top_k: int,
      expected_regex: str,
  ):
    custom_plan = gmm_plan.RoutingGmmPlan(smem_indices=True)
    with self.assertRaisesRegex(ValueError, expected_regex):
      _make_config(num_tokens, custom_plan, routed=routed, top_k=top_k)

  @parameterized.parameters(
      (512, 32),
      (512, 64),
      (1536, 96),
      (1536, 128),
  )
  def test_block_scaled_scale_block_spec_uses_3d_shape(
      self, in_size: int, scale_rows: int
  ):
    gmm_spec, resolved_fmt, _, tpu_8t = self._block_scaled_fixture()
    w_spec = dataclasses.replace(
        gmm_spec.w,
        in_size=in_size,
        quant=spec.BlockScaledQuantSpec(
            scale_rows=scale_rows, decontiguize=False
        ),
    )
    x_spec = dataclasses.replace(gmm_spec.x, col_size=in_size)
    cur_spec = dataclasses.replace(gmm_spec, x=x_spec, w=w_spec)
    cur_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=cur_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=cur_spec, out_format=resolved_fmt, plan=cur_plan, tpu_info=tpu_8t
    )
    index_maps = sram_io.PipelineIndexMaps(cast(Any, None), cfg)
    block_specs = sram_io.PipelineBlockSpecs(cfg, index_maps)
    scale_spec = block_specs.get_scale_spec(w_spec, tile_k=in_size, tile_n=256)
    weight_spec = block_specs.get_weight_spec(tile_k=in_size, tile_n=256)
    self.assertEqual(scale_spec.block_shape, (None, scale_rows, 256))
    self.assertEqual(scale_spec.index_map, weight_spec.index_map)

  def test_block_scaled_config_rejects_k_tiling(self):
    gmm_spec, resolved_fmt, _, tpu_8t = self._block_scaled_fixture()
    w_spec = dataclasses.replace(
        gmm_spec.w,
        in_size=1536,
        quant=spec.BlockScaledQuantSpec(scale_rows=96, decontiguize=False),
    )
    x_spec = dataclasses.replace(gmm_spec.x, col_size=1536)
    cur_spec = dataclasses.replace(gmm_spec, x=x_spec, w=w_spec)
    cur_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=cur_spec, out_format=resolved_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(NotImplementedError, "K dim tiling"):
      gmm_config.RoutingGmmConfig.create(
          spec=cur_spec,
          out_format=resolved_fmt,
          plan=dataclasses.replace(cur_plan, tile_k=1024),
          tpu_info=tpu_8t,
      )

  def test_block_scaled_fp4_config_and_scale_block_spec(self):
    gmm_spec, resolved_fmt, _, tpu_8t = self._block_scaled_fixture()
    fp4 = jnp.dtype(jnp.float4_e2m1fn)
    w1 = dataclasses.replace(gmm_spec.w, dtype=fp4, fused_gate_up=True)
    w2 = spec.WeightSpec(
        group_size=8,
        in_size=512,
        out_size=1024,
        dtype=fp4,
        quant=spec.BlockScaledQuantSpec(scale_rows=32, decontiguize=False),
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=False,
    )
    cur_spec = dataclasses.replace(gmm_spec, w=w1, w2=w2, fuse_act="silu")
    cur_plan = gmm_plan.ResolvedGmmPlan.create(
        gmm_plan.RoutingGmmPlan(w2_matmul_dtype=jnp.float8_e5m2),
        spec=cur_spec,
        out_format=resolved_fmt,
        tpu_info=tpu_8t,
    )
    cfg = gmm_config.RoutingGmmConfig.create(
        spec=cur_spec, out_format=resolved_fmt, plan=cur_plan, tpu_info=tpu_8t
    )
    self.assertEqual(cfg.compute.matmul_dtype, jnp.dtype(jnp.float8_e4m3fn))
    assert cfg.compute2 is not None
    self.assertEqual(cfg.compute2.matmul_dtype, jnp.dtype(jnp.float8_e5m2))
    index_maps = sram_io.PipelineIndexMaps(cast(Any, None), cfg)
    block_specs = sram_io.PipelineBlockSpecs(cfg, index_maps)
    self.assertEqual(
        block_specs.get_scale_spec(w1, tile_k=1024, tile_n=256).block_shape,
        (None, 64, 256),
    )
    self.assertEqual(
        block_specs.get_scale_spec(
            w2, tile_k=512, tile_n=256, is_w2=True
        ).block_shape,
        (None, 32, 256),
    )
    for bad_w2_dtype in (jnp.dtype(jnp.bfloat16), fp4):
      with self.assertRaisesRegex(
          ValueError, "Block-scaled w2_matmul_dtype must be in"
      ):
        gmm_config.RoutingGmmConfig.create(
            spec=cur_spec,
            out_format=resolved_fmt,
            plan=dataclasses.replace(cur_plan, w2_matmul_dtype=bad_w2_dtype),
            tpu_info=tpu_8t,
        )


class PrefetchedXConfigTest(parameterized.TestCase):

  def test_prefetched_x_places_input_in_vmem(self):
    vmem_cfg = _make_config(8, gmm_plan.RoutingGmmPlan(prefetched_x=True))
    self.assertEqual(vmem_cfg.x.mode, gmm_config.RoutingMode.LOCAL)
    self.assertEqual(vmem_cfg.x.memory_space, pltpu.VMEM)

    local_cfg = _make_config(8, gmm_plan.RoutingGmmPlan(prefetched_x=False))
    self.assertEqual(local_cfg.x.mode, gmm_config.RoutingMode.LOCAL)
    self.assertEqual(local_cfg.x.memory_space, pltpu.HBM)


class IndexWindowTest(parameterized.TestCase):

  def test_smem_indices_window_is_whole_table(self):
    custom_plan = gmm_plan.RoutingGmmPlan(smem_indices=True)
    cfg = _make_config(8, custom_plan)
    # 8 tokens * top-10 = 80 routed rows in one unbuffered window.
    self.assertEqual(
        cfg.idx_window,
        gmm_config.IndexWindow(num_buffers=1, buffer_size=0, ring_size=80),
    )

  def test_streamed_indices_window_uses_ring_buffers(self):
    custom_plan = gmm_plan.RoutingGmmPlan(smem_indices=False)
    cfg = _make_config(8, custom_plan)
    self.assertEqual(
        cfg.idx_window,
        gmm_config.IndexWindow(
            num_buffers=2,
            buffer_size=cfg.plan.idx_buffer_size,
            ring_size=cfg.plan.idx_ring_size,
        ),
    )


class PostInitValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="num_xo_buffers_too_small",
          plan_updates=dict(num_xo_buffers=2),
          exc=ValueError,
          expected_regex="activation buffer counts must be at least 3",
      ),
      dict(
          testcase_name="bucket_base_exceeds_tile_m",
          plan_updates=dict(bucket_base=16, tile_m=8),
          exc=ValueError,
          expected_regex="bucket_base",
      ),
      dict(
          testcase_name="unsupported_acc_dtype",
          plan_updates=dict(acc_dtype=jnp.dtype(jnp.float16)),
          exc=ValueError,
          expected_regex="acc_dtype must be bfloat16 or float32",
      ),
      dict(
          testcase_name="smem_overflow",
          plan_updates=dict(num_xo_buffers=10_000, smem_indices=False),
          exc=ValueError,
          expected_regex="SMEM allocations",
      ),
  )
  def test_replace_plan_validates_in_post_init(
      self,
      plan_updates: dict[str, Any],
      exc: type[Exception],
      expected_regex: str,
  ):
    cfg = _make_config(8, gmm_plan.RoutingGmmPlan(prefetched_x=False))
    bad_plan = dataclasses.replace(cfg.plan, **plan_updates)
    with self.assertRaisesRegex(exc, expected_regex):
      dataclasses.replace(cfg, plan=bad_plan)

  def test_replace_prequantized_x_validates_in_post_init(self):
    cfg = _make_config(8)
    quant_x = dataclasses.replace(
        cfg.spec.x,
        quant=spec.SubchannelQuantSpec(
            block_size=256,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    bad_spec = dataclasses.replace(cfg.spec, x=quant_x)
    with self.assertRaisesRegex(ValueError, "compute.static_quant"):
      dataclasses.replace(cfg, spec=bad_spec)

  @parameterized.named_parameters(
      dict(
          testcase_name="unsupported_acc_dtype",
          updates=dict(acc_dtype=jnp.dtype(jnp.float16)),
          exc=ValueError,
          expected_regex="acc_dtype must be bfloat16 or float32",
      ),
      dict(
          testcase_name="both_dynamic_and_static_quant",
          updates=dict(
              dynamic_quant=spec.SubchannelQuantSpec(
                  block_size=512,
                  is_replicated_scale=False,
                  scale_dtype=jnp.dtype(jnp.float32),
              ),
          ),
          exc=ValueError,
          expected_regex="dynamic_quant and static_quant cannot both be set",
      ),
      dict(
          testcase_name="static_quant_wrong_mode",
          updates=dict(matmul_mode=gmm_config.MatmulMode.UNQUANTIZED),
          exc=ValueError,
          expected_regex="static_quant requires MatmulMode.QUANTIZED",
      ),
      dict(
          testcase_name="static_quant_non_subchannel_w",
          updates=dict(w_quant=None),
          exc=NotImplementedError,
          expected_regex="SubchannelQuantSpec weights",
      ),
      dict(
          testcase_name="compact_block_scaled_wrong_mode",
          updates=dict(
              static_quant=spec.CompactBlockScaledQuantSpec(decontiguize=False),
              w_quant=spec.BlockScaledQuantSpec(
                  scale_rows=32, decontiguize=False
              ),
          ),
          exc=ValueError,
          expected_regex=(
              "CompactBlockScaledQuantSpec requires MatmulMode.BLOCK_SCALED"
          ),
      ),
      dict(
          testcase_name="compact_block_scaled_non_block_scaled_w",
          updates=dict(
              matmul_mode=gmm_config.MatmulMode.BLOCK_SCALED,
              static_quant=spec.CompactBlockScaledQuantSpec(decontiguize=False),
              w_quant=None,
          ),
          exc=ValueError,
          expected_regex=(
              "CompactBlockScaledQuantSpec x requires BlockScaledQuantSpec w"
          ),
      ),
      dict(
          testcase_name="static_quant_unaligned_block_size",
          updates=dict(
              static_quant=spec.SubchannelQuantSpec(
                  block_size=64,
                  is_replicated_scale=False,
                  scale_dtype=jnp.dtype(jnp.float32),
              ),
          ),
          exc=ValueError,
          expected_regex="multiple of num_lanes",
      ),
      dict(
          testcase_name="lhs_narrower_than_w",
          updates=dict(
              static_quant=None,
              matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
              w_dtype=jnp.dtype(jnp.bfloat16),
          ),
          exc=ValueError,
          expected_regex="must not be narrower than w dtype",
      ),
  )
  def test_compute_config_validates_in_post_init(
      self,
      updates: dict[str, Any],
      exc: type[Exception],
      expected_regex: str,
  ):
    base = gmm_config.ComputeConfig(
        matmul_mode=gmm_config.MatmulMode.QUANTIZED,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=_tpu_info(),
        dynamic_quant=None,
        static_quant=spec.SubchannelQuantSpec(
            block_size=512,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
        w_quant=spec.SubchannelQuantSpec(
            block_size=512,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    with self.assertRaisesRegex(exc, expected_regex):
      dataclasses.replace(base, **updates)


# One scale per row of the 2560-wide pre-quantized x.
_PER_ROW_X_QUANT = spec.SubchannelQuantSpec(
    block_size=2560,
    is_replicated_scale=True,
    scale_dtype=jnp.dtype(jnp.float32),
)


class PrequantizedXConfigTest(parameterized.TestCase):

  def _make_prequant_spec(
      self,
      num_tokens: int,
      *,
      with_w2: bool = False,
      w_quantized: bool = True,
      x_quant: spec.QuantSpec | None = _PER_ROW_X_QUANT,
  ) -> gmm_spec_lib.RoutingGmmSpec:
    x = spec.ActivationSpec(
        row_size=num_tokens,
        col_size=2560,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=x_quant,
    )
    w_dtype = jnp.dtype(jnp.float8_e4m3fn if w_quantized else jnp.bfloat16)
    w_quant = None
    if w_quantized:
      w_quant = spec.SubchannelQuantSpec(
          block_size=2560,
          is_replicated_scale=False,
          scale_dtype=jnp.dtype(jnp.float32),
      )
    w = spec.WeightSpec(
        group_size=128,
        in_size=2560,
        out_size=2048,
        dtype=w_dtype,
        quant=w_quant,
        has_bias=False,
        has_global_scale=False,
        fused_gate_up=with_w2,
    )
    w2 = None
    if with_w2:
      w2_quant = None
      if w_quantized:
        w2_quant = spec.SubchannelQuantSpec(
            block_size=1024,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        )
      w2 = spec.WeightSpec(
          group_size=128,
          in_size=1024,
          out_size=2560,
          dtype=w_dtype,
          quant=w2_quant,
          has_bias=False,
          has_global_scale=False,
          fused_gate_up=False,
      )
    routed = num_tokens * 10
    return gmm_spec_lib.RoutingGmmSpec(
        x=x,
        w=w,
        w2=w2,
        gather=spec.RoutingSpec(num_indices=routed, remote_axis=None),
        scatter=spec.RoutingSpec(num_indices=routed, remote_axis=None),
        num_global_groups=512,
        fuse_act="silu" if with_w2 else None,
        size_ep=1,
        size_row_group=routed,
    )

  def test_prequant_config_single_and_fused_w2(self):
    tpu = _tpu_info()
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=jnp.bfloat16,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )

    single_spec = self._make_prequant_spec(64)
    single_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=single_spec, out_format=out_fmt, tpu_info=tpu
    )
    single_cfg = gmm_config.RoutingGmmConfig.create(
        spec=single_spec, out_format=out_fmt, plan=single_plan, tpu_info=tpu
    )
    self.assertEqual(
        single_cfg.compute.matmul_mode, gmm_config.MatmulMode.QUANTIZED
    )
    self.assertIsNone(single_cfg.compute.dynamic_quant)
    self.assertEqual(single_cfg.compute.static_quant, _PER_ROW_X_QUANT)
    self.assertEqual(single_cfg.inter_dtype, jnp.dtype(jnp.bfloat16))
    self.assertEqual(single_cfg.out.spec.dtype, jnp.dtype(jnp.bfloat16))

    decode_spec = self._make_prequant_spec(8, with_w2=True)
    decode_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=decode_spec, out_format=out_fmt, tpu_info=tpu
    )
    decode_cfg = gmm_config.RoutingGmmConfig.create(
        spec=decode_spec, out_format=out_fmt, plan=decode_plan, tpu_info=tpu
    )
    assert decode_cfg.compute2 is not None
    self.assertEqual(decode_cfg.x.mode, gmm_config.RoutingMode.LOCAL)
    self.assertEqual(decode_cfg.x.memory_space, pltpu.VMEM)
    self.assertEqual(
        decode_cfg.compute2.matmul_mode,
        gmm_config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER,
    )
    self.assertIsNone(decode_cfg.compute2.dynamic_quant)
    self.assertIsNone(decode_cfg.compute2.static_quant)

    prefill_spec = self._make_prequant_spec(128, with_w2=True)
    prefill_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=prefill_spec, out_format=out_fmt, tpu_info=tpu
    )
    prefill_cfg = gmm_config.RoutingGmmConfig.create(
        spec=prefill_spec, out_format=out_fmt, plan=prefill_plan, tpu_info=tpu
    )
    assert prefill_cfg.compute2 is not None
    self.assertEqual(prefill_cfg.x.mode, gmm_config.RoutingMode.LOCAL)
    self.assertEqual(prefill_cfg.x.memory_space, pltpu.HBM)
    self.assertEqual(
        prefill_cfg.compute2.matmul_mode, gmm_config.MatmulMode.QUANTIZED
    )
    self.assertEqual(
        prefill_cfg.compute2.dynamic_quant,
        spec.SubchannelQuantSpec(
            block_size=512,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

    sub_row_quant = spec.SubchannelQuantSpec(
        block_size=512,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    sub_row_spec = self._make_prequant_spec(
        64, with_w2=True, x_quant=sub_row_quant
    )
    sub_row_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=sub_row_spec, out_format=out_fmt, tpu_info=tpu
    )
    sub_row_cfg = gmm_config.RoutingGmmConfig.create(
        spec=sub_row_spec,
        out_format=out_fmt,
        plan=sub_row_plan,
        tpu_info=tpu,
    )
    self.assertEqual(sub_row_cfg.compute.static_quant, sub_row_quant)
    self.assertIsNone(sub_row_cfg.compute.dynamic_quant)

  def test_compact_block_scaled_prequant_config(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=jnp.bfloat16,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    bs_x_quant = spec.CompactBlockScaledQuantSpec(decontiguize=True)
    with self.assertRaisesRegex(ValueError, "requires BlockScaledQuantSpec w"):
      bad_spec = self._make_prequant_spec(16, x_quant=bs_x_quant)
      gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu_8t
      )
    bs_spec = dataclasses.replace(
        self._make_prequant_spec(64, x_quant=bs_x_quant),
        w=dataclasses.replace(
            self._make_prequant_spec(64).w,
            dtype=jnp.dtype(jnp.float4_e2m1fn),
            quant=spec.BlockScaledQuantSpec(scale_rows=160, decontiguize=True),
        ),
    )
    bs_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=bs_spec, out_format=out_fmt, tpu_info=tpu_8t
    )
    bs_cfg = gmm_config.RoutingGmmConfig.create(
        spec=bs_spec, out_format=out_fmt, plan=bs_plan, tpu_info=tpu_8t
    )
    self.assertEqual(
        bs_cfg.compute.matmul_mode, gmm_config.MatmulMode.BLOCK_SCALED
    )
    self.assertEqual(bs_cfg.compute.static_quant, bs_x_quant)
    self.assertIsNone(bs_cfg.compute.lhs_quant)
    mismatch_spec = dataclasses.replace(
        bs_spec,
        w=dataclasses.replace(
            bs_spec.w,
            quant=spec.BlockScaledQuantSpec(scale_rows=160, decontiguize=False),
        ),
    )
    mismatch_plan = gmm_plan.ResolvedGmmPlan.create(
        None, spec=mismatch_spec, out_format=out_fmt, tpu_info=tpu_8t
    )
    with self.assertRaisesRegex(ValueError, "must match weight decontiguize"):
      gmm_config.RoutingGmmConfig.create(
          spec=mismatch_spec,
          out_format=out_fmt,
          plan=mismatch_plan,
          tpu_info=tpu_8t,
      )
    with self.assertRaisesRegex(ValueError, "must match pre-quantized x dtype"):
      dataclasses.replace(
          bs_cfg,
          plan=dataclasses.replace(
              bs_cfg.plan, matmul_dtype=jnp.dtype(jnp.float8_e5m2)
          ),
      )
    with self.assertRaisesRegex(ValueError, "must match weight decontiguize"):
      dataclasses.replace(bs_cfg, spec=mismatch_spec)
    with self.assertRaisesRegex(ValueError, "requires BlockScaledQuantSpec w"):
      dataclasses.replace(
          bs_cfg,
          spec=dataclasses.replace(
              bs_spec, w=dataclasses.replace(bs_spec.w, quant=None)
          ),
      )

  def test_invalid_prequant_configs_raise(self):
    tpu = _tpu_info()
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=jnp.bfloat16,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    with self.assertRaisesRegex(NotImplementedError, "requires a quantized w"):
      bad_spec = self._make_prequant_spec(16, w_quantized=False)
      gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
    with self.assertRaisesRegex(NotImplementedError, "BlockScaledQuantSpec"):
      bad_spec = self._make_prequant_spec(16)
      bad_spec = dataclasses.replace(
          bad_spec,
          w=dataclasses.replace(
              bad_spec.w,
              quant=spec.BlockScaledQuantSpec(
                  scale_rows=128, decontiguize=False
              ),
          ),
      )
      gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
    with self.assertRaisesRegex(NotImplementedError, "LaneStrided"):
      bad_spec = self._make_prequant_spec(
          16, x_quant=spec.LaneStridedQuantSpec(block_col_size=2560)
      )
      gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
    with self.assertRaisesRegex(ValueError, "multiple of num_lanes"):
      bad_spec = self._make_prequant_spec(
          16,
          x_quant=spec.SubchannelQuantSpec(
              block_size=64,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
      )
      bad_plan = gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
      gmm_config.RoutingGmmConfig.create(
          spec=bad_spec, out_format=out_fmt, plan=bad_plan, tpu_info=tpu
      )
    with self.assertRaisesRegex(ValueError, "is_replicated_scale=True"):
      bad_spec = self._make_prequant_spec(
          16,
          x_quant=spec.SubchannelQuantSpec(
              block_size=512,
              is_replicated_scale=True,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
      )
      bad_plan = gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
      gmm_config.RoutingGmmConfig.create(
          spec=bad_spec, out_format=out_fmt, plan=bad_plan, tpu_info=tpu
      )
    with self.assertRaisesRegex(ValueError, "must divide one another"):
      bad_spec = self._make_prequant_spec(
          16,
          x_quant=spec.SubchannelQuantSpec(
              block_size=512,
              is_replicated_scale=False,
              scale_dtype=jnp.dtype(jnp.float32),
          ),
      )
      bad_spec = dataclasses.replace(
          bad_spec,
          w=dataclasses.replace(
              bad_spec.w,
              quant=spec.SubchannelQuantSpec(
                  block_size=640,
                  is_replicated_scale=False,
                  scale_dtype=jnp.dtype(jnp.float32),
              ),
          ),
      )
      bad_plan = gmm_plan.ResolvedGmmPlan.create(
          None, spec=bad_spec, out_format=out_fmt, tpu_info=tpu
      )
      gmm_config.RoutingGmmConfig.create(
          spec=bad_spec, out_format=out_fmt, plan=bad_plan, tpu_info=tpu
      )
    with self.assertRaisesRegex(ValueError, "must match pre-quantized x dtype"):
      good_spec = self._make_prequant_spec(16)
      bad_plan = gmm_plan.ResolvedGmmPlan.create(
          gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16),
          spec=good_spec,
          out_format=out_fmt,
          tpu_info=tpu,
      )
      gmm_config.RoutingGmmConfig.create(
          spec=good_spec, out_format=out_fmt, plan=bad_plan, tpu_info=tpu
      )
    for block_size in (256, 2560):
      with self.assertRaisesRegex(ValueError, "has no effect"):
        good_spec = self._make_prequant_spec(16)
        bad_plan = gmm_plan.ResolvedGmmPlan.create(
            gmm_plan.RoutingGmmPlan(x_quant_block_size=block_size),
            spec=good_spec,
            out_format=out_fmt,
            tpu_info=tpu,
        )
        gmm_config.RoutingGmmConfig.create(
            spec=good_spec, out_format=out_fmt, plan=bad_plan, tpu_info=tpu
        )
    with self.assertRaisesRegex(NotImplementedError, "output dtype conversion"):
      good_spec = self._make_prequant_spec(16)
      f32_fmt = out_format_lib.ResolvedActivationFormat.create(
          out_format_lib.ActivationFormat(dtype=jnp.float32, quant=None),
          default_dtype=jnp.bfloat16,
          default_quant=out_format_lib.ResolvedLaneStrided(
              block_col_size=out_format_lib.tile_size
          ),
      )
      bad_plan = gmm_plan.ResolvedGmmPlan.create(
          None, spec=good_spec, out_format=f32_fmt, tpu_info=tpu
      )
      gmm_config.RoutingGmmConfig.create(
          spec=good_spec, out_format=f32_fmt, plan=bad_plan, tpu_info=tpu
      )

  def test_separate_x_scale_raises(self):
    good_spec = self._make_prequant_spec(16)
    x = arg.ActivationWrapper(
        data=jnp.zeros(
            good_spec.x.physical_compact_shape, good_spec.x.dtype
        ),
        scale=jnp.ones((16, 1), jnp.float32),
        spec=good_spec.x,
    )
    w = arg.SingleWeightWrapper(
        weight=jnp.zeros(good_spec.w.shape, good_spec.w.dtype),
        scale=jnp.ones(good_spec.w.scale_shape, jnp.float32),
        bias=None,
        spec=good_spec.w,
    )
    with self.assertRaisesRegex(NotImplementedError, "Separate x.scale"):
      kernel.routing_gmm(
          x, w, jnp.zeros((good_spec.num_global_groups,), jnp.int32)
      )

  def test_phased_sync_x_raises(self):
    good_spec = self._make_prequant_spec(16)
    sync = arg.PhasedActivationSync(
        recv_sems=jnp.zeros((2,), jnp.int32),
        remote_sems=jnp.zeros((2,), jnp.int32),
        spec=spec.PhasedSyncSpec(
            num_phases=2,
            experts_per_phase=4,
            num_senders=4,
            remote_sem_shift=20,
        ),
    )
    x = arg.ActivationWrapper(
        data=jnp.zeros(good_spec.x.physical_compact_shape, good_spec.x.dtype),
        scale=None,
        spec=good_spec.x,
        phased_sync=sync,
    )
    w = arg.SingleWeightWrapper(
        weight=jnp.zeros(good_spec.w.shape, good_spec.w.dtype),
        scale=jnp.ones(good_spec.w.scale_shape, jnp.float32),
        bias=None,
        spec=good_spec.w,
    )
    with self.assertRaisesRegex(NotImplementedError, "Phased activation sync"):
      kernel.routing_gmm(
          x, w, jnp.zeros((good_spec.num_global_groups,), jnp.int32)
      )

  def test_mismatched_and_unsupported_prequant_dtypes(self):
    tpu_7x = _tpu_info()
    tpu_v6e = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V6E
    )
    out_fmt = out_format_lib.ResolvedActivationFormat.create(
        None,
        default_dtype=jnp.bfloat16,
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )

    def make_cfg(
        x_dtype: jax.typing.DTypeLike,
        w_dtype: jax.typing.DTypeLike,
        tpu: extended_tpu_info.ExtendedTpuInfo,
    ) -> gmm_config.RoutingGmmConfig:
      base = self._make_prequant_spec(16)
      spec_pair = dataclasses.replace(
          base,
          x=dataclasses.replace(base.x, dtype=jnp.dtype(x_dtype)),
          w=dataclasses.replace(base.w, dtype=jnp.dtype(w_dtype)),
      )
      plan = gmm_plan.ResolvedGmmPlan.create(
          None, spec=spec_pair, out_format=out_fmt, tpu_info=tpu
      )
      return gmm_config.RoutingGmmConfig.create(
          spec=spec_pair, out_format=out_fmt, plan=plan, tpu_info=tpu
      )

    with self.assertRaisesRegex(
        ValueError, "both be floating-point or both be integer"
    ):
      make_cfg(jnp.int8, jnp.float8_e4m3fn, tpu_7x)
    with self.assertRaisesRegex(
        ValueError, "both be floating-point or both be integer"
    ):
      make_cfg(jnp.float8_e4m3fn, jnp.int8, tpu_7x)
    with self.assertRaisesRegex(
        ValueError, "both be floating-point or both be integer"
    ):
      make_cfg(jnp.bool_, jnp.int8, tpu_7x)
    for x_dtype, w_dtype in (
        (jnp.bfloat16, jnp.float8_e4m3fn),
        (jnp.int4, jnp.int4),
    ):
      with self.assertRaisesRegex(ValueError, "8 bits"):
        make_cfg(x_dtype, w_dtype, tpu_7x)
    for x_dtype, w_dtype, tpu in (
        (jnp.float8_e4m3fn, jnp.float8_e4m3fn, tpu_v6e),
        (jnp.float8_e4m3b11fnuz, jnp.float8_e4m3fn, tpu_v6e),
        (jnp.int8, jnp.uint8, tpu_7x),
        (jnp.uint8, jnp.int8, tpu_7x),
    ):
      with self.assertRaisesRegex(ValueError, "not supported"):
        make_cfg(x_dtype, w_dtype, tpu)
    with self.assertRaisesRegex(NotImplementedError, "not supported"):
      make_cfg(jnp.float8_e4m3fn, jnp.float4_e2m1fn, tpu_v6e)

    fp4_cfg = make_cfg(jnp.float8_e4m3fn, jnp.float4_e2m1fn, tpu_7x)
    self.assertEqual(
        fp4_cfg.compute.matmul_mode, gmm_config.MatmulMode.QUANTIZED
    )
    for tpu in (tpu_v6e, tpu_7x):
      int8_cfg = make_cfg(jnp.int8, jnp.int8, tpu)
      self.assertEqual(
          int8_cfg.compute.matmul_mode, gmm_config.MatmulMode.QUANTIZED
      )

  def test_remote_scatter_sem_shift(self):
    remote_cfg = _make_config(16, size_ep=8)
    self.assertEqual(remote_cfg.remote_sem_shift, 31 - (8).bit_length())

  def test_remote_scatter_sem_overflow_raises(self):
    # size_ep=4 leaves 28 bits for received rows; row_size = 1 << 28 overflows.
    with self.assertRaisesRegex(ValueError, "Remote scatter semaphore"):
      _make_config(num_tokens=1 << 27, top_k=8, size_ep=4)

  def test_padded_compact_128_aligned_dims(self):
    cfg = _make_config(8, size_k=128, size_n=128)
    self.assertEqual(cfg.x.spec.col_size, 128)
    self.assertEqual(cfg.x.spec.padded_col_size, 256)
    self.assertEqual(cfg.x.spec.logical_compact_shape, (8, 1, 2, 128))
    self.assertEqual(cfg.x.spec.physical_compact_shape, (8, 1, 2, 128))
    self.assertEqual(cfg.x.spec.large_shape, (8, 128))
    self.assertEqual(cfg.out.spec.col_size, 128)
    self.assertEqual(cfg.out.spec.padded_col_size, 256)
    self.assertEqual(cfg.out.spec.physical_compact_shape, (80, 1, 2, 128))
    self.assertEqual(cfg.plan.tile_k, 128)
    self.assertEqual(cfg.plan.tile_n, 128)

    cfg_384 = _make_config(8, size_k=384, size_n=384)
    self.assertEqual(cfg_384.x.spec.padded_col_size, 512)
    self.assertEqual(cfg_384.x.spec.physical_compact_shape, (8, 2, 2, 128))
    self.assertEqual(cfg_384.out.spec.physical_compact_shape, (80, 2, 2, 128))

    quant_spec = spec.ActivationSpec(
        row_size=8,
        col_size=128,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant=spec.SubchannelQuantSpec(
            block_size=128,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    self.assertEqual(quant_spec.padded_col_size, 512)
    self.assertEqual(quant_spec.num_logical_chunks, 1)
    self.assertEqual(quant_spec.num_scale_chunks, 1)
    self.assertEqual(quant_spec.physical_compact_shape, (8, 2, 4, 128))

    # Multi-tile N must still align to compact chunk width.
    with self.assertRaisesRegex(ValueError, "compact chunk width"):
      _make_config(8, gmm_plan.RoutingGmmPlan(tile_n=128), size_n=384)
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      _make_config(8, size_n=192)


class CarrierWeightMemoryRefTest(parameterized.TestCase):

  def _make_fake_ref(self, dtype: jax.typing.DTypeLike) -> Any:
    class _FakeAt:

      def __init__(self, ref: Any):
        self._ref = ref

      def __getitem__(self, key: Any) -> Any:
        return _FakeRef(self._ref.dtype, slice_key=key)

    class _FakeRef:

      def __init__(
          self, ref_dtype: jax.typing.DTypeLike, slice_key: Any = None
      ):
        self.dtype = jnp.dtype(ref_dtype)
        self.slice_key = slice_key

      def bitcast(self, target_dtype: jax.typing.DTypeLike) -> "_FakeRef":
        return _FakeRef(target_dtype, slice_key=self.slice_key)

      @property
      def at(self) -> _FakeAt:
        return _FakeAt(self)

    return _FakeRef(dtype)

  def _make_weight_inputs(
      self,
      storage_dtype: jax.typing.DTypeLike,
      *,
      quantize_w: bool,
      with_w2: bool,
  ) -> sram_io.PipelineInputs[Any]:
    def _weight_ref() -> data_ref.SingleWeightRef[Any]:
      return data_ref.SingleWeightRef(
          weight=self._make_fake_ref(storage_dtype),
          scale=self._make_fake_ref(jnp.float32) if quantize_w else None,
          bias=None,
      )

    return sram_io.PipelineInputs(
        x=self._make_fake_ref(jnp.bfloat16),
        w=_weight_ref(),
        w2=_weight_ref() if with_w2 else None,
        gather_idx=self._make_fake_ref(jnp.int32),
        scatter_idx=self._make_fake_ref(jnp.int32),
    )

  @parameterized.product(
      weight_case=[
          # Native JAX cases (storage_dtype == logical_dtype).
          ("jax_bf16", jnp.bfloat16, jnp.bfloat16, False),
          ("jax_fp8", jnp.float8_e4m3fn, jnp.float8_e4m3fn, True),
          ("jax_int8", jnp.int8, jnp.int8, True),
          ("jax_fp4", jnp.float4_e2m1fn, jnp.float4_e2m1fn, True),
          ("jax_int4", jnp.int4, jnp.int4, True),
          # Torch carrier cases (storage_dtype != logical_dtype).
          ("torch_fp4_to_int4", jnp.float4_e2m1fn, jnp.int4, True),
          ("torch_int8_to_int4", jnp.int8, jnp.int4, True),
      ],
      mode=["unfused", "contiguous_fused", "split_fused"],
  )
  def test_transform_for_pipeline_bitcasts_weights(
      self,
      weight_case: tuple[str, jax.typing.DTypeLike, jax.typing.DTypeLike, bool],
      mode: str,
  ):
    _, storage_dtype, logical_dtype, quantize_w = weight_case
    expected_dtype = jnp.dtype(logical_dtype)
    with_w2 = mode != "unfused"
    custom_plan = (
        gmm_plan.RoutingGmmPlan(tile_k2=512) if mode == "split_fused" else None
    )
    cfg = _make_config(
        8,
        custom_plan=custom_plan,
        size_n=2048,
        quantize_w=quantize_w,
        w_dtype=logical_dtype,
        w_q_block_size=128 if quantize_w else None,
        fuse_act="silu" if with_w2 else None,
        with_w2=with_w2,
    )
    inputs = self._make_weight_inputs(
        storage_dtype, quantize_w=quantize_w, with_w2=with_w2
    )
    transformed = inputs.transform_for_pipeline(cfg)
    self.assertIs(transformed.x, inputs.x)
    self.assertIs(transformed.gather_idx, inputs.gather_idx)
    self.assertIs(transformed.scatter_idx, inputs.scatter_idx)
    assert isinstance(inputs.w, data_ref.SingleWeightRef)

    if mode == "unfused":
      self.assertIsInstance(transformed.w, data_ref.SingleWeightRef)
      assert isinstance(transformed.w, data_ref.SingleWeightRef)
      self.assertEqual(transformed.w.weight.dtype, expected_dtype)
      self.assertIs(transformed.w.scale, inputs.w.scale)
      self.assertIsNone(transformed.w2)
    elif mode == "contiguous_fused":
      self.assertTrue(cfg.fetch_contiguous_fused_w)
      self.assertIsInstance(transformed.w, data_ref.ContiguousFusedWeightRef)
      assert isinstance(transformed.w, data_ref.ContiguousFusedWeightRef)
      self.assertEqual(transformed.w.weight.dtype, expected_dtype)
      self.assertIs(transformed.w.scale, inputs.w.scale)
      assert isinstance(transformed.w2, data_ref.SingleWeightRef)
      assert isinstance(inputs.w2, data_ref.SingleWeightRef)
      self.assertEqual(transformed.w2.weight.dtype, expected_dtype)
      self.assertIs(transformed.w2.scale, inputs.w2.scale)
    else:
      self.assertFalse(cfg.fetch_contiguous_fused_w)
      self.assertIsInstance(transformed.w, data_ref.FusedWeightRef)
      assert isinstance(transformed.w, data_ref.FusedWeightRef)
      expected_slice = (Ellipsis, slice(cfg.spec.w.out_size // 2, None))
      self.assertEqual(transformed.w.gate.weight.dtype, expected_dtype)
      self.assertEqual(transformed.w.up.weight.dtype, expected_dtype)
      self.assertEqual(transformed.w.up.weight.slice_key, expected_slice)
      self.assertIs(transformed.w.gate.scale, inputs.w.scale)
      if quantize_w:
        self.assertIsNotNone(transformed.w.up.scale)
        self.assertEqual(transformed.w.up.scale.dtype, jnp.dtype(jnp.float32))
        self.assertEqual(transformed.w.up.scale.slice_key, expected_slice)
      else:
        self.assertIsNone(transformed.w.up.scale)
      assert isinstance(transformed.w2, data_ref.SingleWeightRef)
      assert isinstance(inputs.w2, data_ref.SingleWeightRef)
      self.assertEqual(transformed.w2.weight.dtype, expected_dtype)
      self.assertIs(transformed.w2.scale, inputs.w2.scale)

  @parameterized.product(
      weight_case=[
          ("jax_bf16", jnp.bfloat16, jnp.bfloat16, False),
          ("jax_fp8", jnp.float8_e4m3fn, jnp.float8_e4m3fn, True),
          ("jax_int8", jnp.int8, jnp.int8, True),
          ("jax_fp4", jnp.float4_e2m1fn, jnp.float4_e2m1fn, True),
          ("jax_int4", jnp.int4, jnp.int4, True),
          ("torch_fp4_to_int4", jnp.float4_e2m1fn, jnp.int4, True),
          ("torch_int8_to_int4", jnp.int8, jnp.int4, True),
      ],
      with_w2=[False, True],
  )
  def test_pipeline_allocs_use_logical_weight_dtype(
      self,
      weight_case: tuple[str, jax.typing.DTypeLike, jax.typing.DTypeLike, bool],
      with_w2: bool,
  ):
    _, storage_dtype, logical_dtype, quantize_w = weight_case
    expected_dtype = jnp.dtype(logical_dtype)
    cfg = _make_config(
        8,
        quantize_w=quantize_w,
        w_dtype=logical_dtype,
        w_q_block_size=128 if quantize_w else None,
        fuse_act="silu" if with_w2 else None,
        with_w2=with_w2,
    )
    inputs = self._make_weight_inputs(
        storage_dtype, quantize_w=quantize_w, with_w2=with_w2
    )
    allocs = sram_io.PipelineAllocs.create(inputs, cast(Any, None), cfg)
    assert isinstance(
        allocs.inputs.w,
        (data_ref.SingleWeightRef, data_ref.ContiguousFusedWeightRef),
    )
    assert allocs.inputs.w.weight.window_ref is not None
    self.assertEqual(allocs.inputs.w.weight.window_ref.dtype, expected_dtype)
    if quantize_w:
      self.assertIsNotNone(allocs.inputs.w.scale)
      assert allocs.inputs.w.scale is not None
      assert allocs.inputs.w.scale.window_ref is not None
      self.assertEqual(
          allocs.inputs.w.scale.window_ref.dtype, jnp.dtype(jnp.float32)
      )
    else:
      self.assertIsNone(allocs.inputs.w.scale)
    if with_w2:
      assert isinstance(allocs.inputs.w2, data_ref.SingleWeightRef)
      assert allocs.inputs.w2.weight.window_ref is not None
      self.assertEqual(allocs.inputs.w2.weight.window_ref.dtype, expected_dtype)


if __name__ == "__main__":
  absltest.main()
