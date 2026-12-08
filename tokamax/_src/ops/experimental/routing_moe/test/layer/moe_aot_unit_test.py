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
"""CPU-only AOT compilation tests for routing MoE layer helpers."""

import dataclasses
import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu
from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan_lib
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.layer import monolithic
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

jax.config.parse_flags_with_absl()

_BASIC_SHARED = dataclasses.replace(helper_shapes.BASIC, has_shared_expert=True)


def _compile_moe_entry_lines(
    case: helper_cases.Case,
    layout: moe_test_lib.WeightLayout,
    *,
    topology: str = "tpu7x=2x2x1",
    reduce_output: bool = True,
    plan: moe_plan_lib.RoutingMoEPlan | None = None,
) -> list[str]:
  """AOT-compiles `case` via `moe_test_lib` and returns its ENTRY HLO lines."""
  topo = topologies.get_topology_desc(topology, platform="tpu")
  moe_case = moe_test_lib.MoECase.make_abstract(
      case, layout, devices=topo.devices
  )
  hlo_text = (
      moe_case.lower("modular", reduce_output=reduce_output, plan=plan)
      .compile()
      .as_text()
  )
  assert hlo_text is not None
  return hlo_text[hlo_text.rfind("ENTRY ") :].splitlines()


class MoEAotUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  def _make_ep_aot_inputs(
      self,
      *,
      topology_name: str,
      local_num_tokens: int,
      hidden: int = 512,
  ) -> tuple[
      sharding.Mesh,
      sharding.NamedSharding,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
      jax.ShapeDtypeStruct,
  ]:
    topo = topologies.get_topology_desc(topology_name, platform="tpu")
    num_ep = len(topo.devices)
    mesh = sharding.Mesh(
        mesh_utils.create_device_mesh((num_ep,), topo.devices),
        ("ep",),
        (sharding.AxisType.Auto,),
    )
    global_tokens = local_num_tokens * num_ep
    num_experts, topk, inter = num_ep * 2, 2, 256
    ep_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("ep"))
    w_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec("ep", None, None)
    )
    scale_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec("ep", None, None, None)
    )

    hidden_states = jax.ShapeDtypeStruct(
        (global_tokens, hidden), jnp.bfloat16, sharding=ep_sharding
    )
    topk_weights = jax.ShapeDtypeStruct(
        (global_tokens, topk), jnp.float32, sharding=ep_sharding
    )
    topk_indices = jax.ShapeDtypeStruct(
        (global_tokens, topk), jnp.int32, sharding=ep_sharding
    )
    w1 = jax.ShapeDtypeStruct(
        (num_experts, hidden, inter * 2), jnp.float8_e4m3fn, sharding=w_sharding
    )
    w2 = jax.ShapeDtypeStruct(
        (num_experts, inter, hidden), jnp.float8_e4m3fn, sharding=w_sharding
    )
    w1_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, inter * 2), jnp.float32, sharding=scale_sharding
    )
    w2_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, hidden), jnp.float32, sharding=scale_sharding
    )
    return (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="prefill_auto_fp8_gather",
          local_num_tokens=256,
          hidden=1024,
          expected_hlo_dtype="f8e4m3fn",
      ),
      dict(
          testcase_name="decode_stays_bf16_gather",
          local_num_tokens=64,
          hidden=1024,
          expected_hlo_dtype="bf16",
      ),
  )
  def test_routing_moe_auto_fp8_gather_aot(
      self,
      *,
      local_num_tokens: int,
      hidden: int,
      expected_hlo_dtype: str,
  ):
    (
        mesh,
        _,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    ) = self._make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1",
        local_num_tokens=local_num_tokens,
        hidden=hidden,
    )

    lowered = modular.routing_moe.lower(
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        mesh=mesh,
        activation="silu",
        tp_axis=None,
        ep_axis="ep",
        use_sp=True,
    )
    hlo_text = lowered.as_text("hlo")
    all_gather_lines = [
        line for line in hlo_text.splitlines() if "all-gather(" in line
    ]
    self.assertTrue(
        any(f"{expected_hlo_dtype}[" in line for line in all_gather_lines),
        msg="\n".join(all_gather_lines) or hlo_text,
    )

  def test_mosaic_tpu_fp8_rejects_v6e_mesh_aot(self):
    (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    ) = self._make_ep_aot_inputs(topology_name="v6e=2x2", local_num_tokens=128)
    mosaic_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe()
    fn = jax.jit(
        lambda x, tw, ti, w1_arg, w2_arg, w1s, w2s: mosaic_op(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1_arg,
            w2=w2_arg,
            w1_scale=w1s,
            w2_scale=w2s,
            mesh=mesh,
            ep_axis="ep",
            use_sp=True,
        ),
        out_shardings=ep_sharding,
    )
    with config_lib.cross_compile(True), self.assertRaisesRegex(
        NotImplementedError, "generation >= 7 for FP8"
    ):
      fn.lower(
          hidden_states,
          topk_weights,
          topk_indices,
          w1,
          w2,
          w1_scale,
          w2_scale,
      )

  def _find_hlo_line(self, entry_lines: list[str], pattern: str) -> int:
    matches = [
        i for i, line in enumerate(entry_lines) if re.search(pattern, line)
    ]
    summary = "\n".join(f"{i}: {l[:160]}" for i, l in enumerate(entry_lines))
    self.assertNotEmpty(
        matches, msg=f"Missing {pattern} in ENTRY HLO:\n{summary}"
    )
    return matches[0]

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_decode_remote_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8,
          remote_scatter=True,
      ),
      dict(
          testcase_name="bf16_decode_local_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8,
          remote_scatter=False,
      ),
      dict(
          testcase_name="bf16_prefill_remote_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8192,
          remote_scatter=True,
      ),
      dict(
          testcase_name="qwen_35_397b_fp8_decode",
          shape=helper_shapes.QWEN_35_397B,
          num_tokens=8,
          remote_scatter=True,
      ),
  )
  def test_routing_moe_overlaps_topk_all_gather_with_shared_expert_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
  ):
    ep_sharding = helper_cases.MoESharding(ep=8)
    case = helper_cases.Case(
        f"{shape.name}_{num_tokens}_ep8", shape, num_tokens, ep_sharding
    )
    layout = moe_test_lib.WeightLayout(ep_sharding, use_sp=True)
    entry_lines = _compile_moe_entry_lines(
        case,
        layout,
        reduce_output=remote_scatter,
        plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter),
    )

    ag_start = self._find_hlo_line(
        entry_lines, r"%all-gather\S*(call-update|all-gather-start)"
    )
    topk_send = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_send\b")
    shared_expert = self._find_hlo_line(
        entry_lines, r"=\s*\S+\s+(fusion|dot|convolution)\(.*shared_expert/"
    )
    topk_recv = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_recv\b")
    ag_done = self._find_hlo_line(
        entry_lines, r"%all-gather\S*(call-done|all-gather-done)"
    )
    routing_gmm = self._find_hlo_line(entry_lines, r"%routing_gmm-")

    summary = "\n".join(f"{i}: {l[:160]}" for i, l in enumerate(entry_lines))
    self.assertLess(ag_start, topk_send, msg=summary)
    self.assertLess(topk_send, shared_expert, msg=summary)
    self.assertLess(shared_expert, topk_recv, msg=summary)
    self.assertLess(topk_recv, ag_done, msg=summary)
    self.assertLess(ag_done, routing_gmm, msg=summary)

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_decode_remote_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8,
          remote_scatter=True,
      ),
      dict(
          testcase_name="bf16_decode_local_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8,
          remote_scatter=False,
      ),
      dict(
          testcase_name="qwen_35_397b_fp8_decode",
          shape=helper_shapes.QWEN_35_397B,
          num_tokens=8,
          remote_scatter=True,
      ),
  )
  def test_routing_moe_sp_smem_handoff_to_routing_sort_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
  ):
    ep_sharding = helper_cases.MoESharding(ep=8)
    case = helper_cases.Case(
        f"{shape.name}_{num_tokens}_ep8", shape, num_tokens, ep_sharding
    )
    layout = moe_test_lib.WeightLayout(ep_sharding, use_sp=True)
    entry_lines = _compile_moe_entry_lines(
        case,
        layout,
        reduce_output=remote_scatter,
        plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter),
    )

    topk_recv_idx = self._find_hlo_line(
        entry_lines, r"%topk_all_gather_\S+_recv\b"
    )
    routing_sort_idx = self._find_hlo_line(
        entry_lines, r"%routing_sort_tc_smem-"
    )
    summary = "\n".join(
        f"{i}: {line[:160]}" for i, line in enumerate(entry_lines)
    )
    self.assertIn("S(4)", entry_lines[topk_recv_idx], msg=summary)
    self.assertLess(topk_recv_idx, routing_sort_idx, msg=summary)
    # The first operand of routing_sort_tc_smem must come straight from the
    # SMEM output of topk_all_gather_recv (no HBM copy in between).
    sort_line = entry_lines[routing_sort_idx]
    match = re.search(r"custom-call\((%\S+?)(?:,|\))", sort_line)
    if match is None:
      self.fail(f"Expected custom-call operand in: {sort_line}")
    topk_operand = match.group(1)
    producer_lines = [
        line
        for line in entry_lines
        if line.lstrip().startswith(f"{topk_operand} =")
    ]
    self.assertLen(producer_lines, 1, msg=summary)
    self.assertIn("S(4)", producer_lines[0], msg=summary)
    self.assertRegex(
        producer_lines[0], r"topk_all_gather_\S+_recv\b", msg=summary
    )

  def test_routing_moe_sp_large_prefill_uses_hbm_all_gather_aot(self):
    ep_sharding = helper_cases.MoESharding(ep=8)
    case = helper_cases.Case(
        "basic_shared_8192_ep8", _BASIC_SHARED, 8192, ep_sharding
    )
    layout = moe_test_lib.WeightLayout(ep_sharding, use_sp=True)
    entry_lines = _compile_moe_entry_lines(
        case,
        layout,
        reduce_output=True,
        plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=True),
    )
    topk_send = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_send\b")
    topk_recv = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_recv\b")
    self.assertNotIn("S(4)", entry_lines[topk_send])
    self.assertNotIn("S(4)", entry_lines[topk_recv])

  def test_routing_moe_sp_without_smem_topk_support_uses_hbm_aot(self):
    jax.clear_caches()
    self.addCleanup(jax.clear_caches)
    ep_sharding = helper_cases.MoESharding(ep=8)
    case = helper_cases.Case(
        "basic_shared_16_ep8", _BASIC_SHARED, 16, ep_sharding
    )
    layout = moe_test_lib.WeightLayout(ep_sharding, use_sp=True)
    with mock.patch.object(
        packed_gather, "supports_smem_topk", autospec=True, return_value=False
    ):
      entry_lines = _compile_moe_entry_lines(
          case,
          layout,
          reduce_output=True,
          plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=True),
      )
    self._find_hlo_line(entry_lines, r"%routing_sort_tc_smem-")
    topk_recv = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_recv\b")
    self.assertNotIn("S(4)", entry_lines[topk_recv])

  def test_routing_moe_sp_non_int32_topk_uses_hbm_aot(self):
    (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    ) = self._make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1",
        local_num_tokens=1,
        hidden=512,
    )
    topk_uint32 = jax.ShapeDtypeStruct(
        topk_indices.shape, jnp.uint32, sharding=ep_sharding
    )
    hlo_text = (
        modular.routing_moe.lower(
            hidden_states,
            topk_weights,
            topk_uint32,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            mesh=mesh,
            activation="silu",
            tp_axis=None,
            ep_axis="ep",
            use_sp=True,
            plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=True),
        )
        .compile()
        .as_text()
    )
    if hlo_text is None:
      self.fail("Expected compiled HLO text.")
    entry_lines = hlo_text[hlo_text.rfind("ENTRY ") :].splitlines()
    self._find_hlo_line(entry_lines, r"%routing_sort_tc_smem-")
    topk_recv = self._find_hlo_line(entry_lines, r"%topk_all_gather_\S+_recv\b")
    self.assertNotIn("S(4)", entry_lines[topk_recv])

  @parameterized.named_parameters(
      dict(
          testcase_name="fused_remote_scatter_uses_fp8",
          hidden=1024,
          intermediate=512,
          remote_scatter=True,
          gmm_plan=None,
          min_scale_blocks=1,
      ),
      dict(
          testcase_name="tight_vmem_unfused_n_tiled_uses_fp8",
          hidden=4096,
          intermediate=4096,
          remote_scatter=True,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(
              tile_m=256, vmem_limit_bytes=16 * 1024 * 1024
          ),
          min_scale_blocks=2,
      ),
      dict(
          testcase_name="explicit_unfused_uses_fp8",
          hidden=1024,
          intermediate=512,
          remote_scatter=True,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(fuse_up_and_down=False),
          min_scale_blocks=1,
      ),
      dict(
          testcase_name="unaligned_tile_n_uses_bf16",
          hidden=1024,
          intermediate=512,
          remote_scatter=True,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_n=256),
          min_scale_blocks=0,
      ),
      dict(
          testcase_name="fp4_weights_uses_fp8",
          hidden=1024,
          intermediate=512,
          remote_scatter=True,
          gmm_plan=None,
          min_scale_blocks=1,
          w_dtype=jnp.float4_e2m1fn,
      ),
      dict(
          testcase_name="local_scatter_uses_bf16",
          hidden=1024,
          intermediate=512,
          remote_scatter=False,
          gmm_plan=None,
          min_scale_blocks=0,
      ),
  )
  def test_routing_moe_auto_fp8_scatter_aot(
      self,
      *,
      hidden: int,
      intermediate: int,
      remote_scatter: bool,
      gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
      min_scale_blocks: int,
      w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
  ):
    """Verifies CPU AOT lowering of auto-FP8 scatter across fused and N-tiled."""
    topo = topologies.get_topology_desc("tpu7x=2x2x1", platform="tpu")
    ep_size = len(topo.devices)
    mesh = sharding.Mesh(
        mesh_utils.create_device_mesh((ep_size,), topo.devices),
        ("ep",),
        (sharding.AxisType.Auto,),
    )
    num_tokens = 64
    num_experts = 16
    topk = 2

    act_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("ep"))
    w_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec("ep", None, None)
    )
    scale_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec("ep", None, None, None)
    )

    hidden_states = jax.ShapeDtypeStruct(
        (num_tokens, hidden), jnp.bfloat16, sharding=act_sharding
    )
    topk_weights = jax.ShapeDtypeStruct(
        (num_tokens, topk), jnp.bfloat16, sharding=act_sharding
    )
    topk_indices = jax.ShapeDtypeStruct(
        (num_tokens, topk), jnp.int32, sharding=act_sharding
    )
    w1 = jax.ShapeDtypeStruct(
        (num_experts, hidden, intermediate * 2),
        w_dtype,
        sharding=w_sharding,
    )
    w2 = jax.ShapeDtypeStruct(
        (num_experts, intermediate, hidden),
        w_dtype,
        sharding=w_sharding,
    )
    w1_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, intermediate * 2),
        jnp.float32,
        sharding=scale_sharding,
    )
    w2_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, hidden), jnp.float32, sharding=scale_sharding
    )

    lowered = modular.routing_moe.lower(
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        mesh=mesh,
        activation="silu",
        tp_axis=None,
        ep_axis="ep",
        use_sp=True,
        plan=moe_plan_lib.RoutingMoEPlan(
            remote_scatter=remote_scatter,
            gmm_plan=gmm_plan,
        ),
    )
    hlo_text = lowered.as_text("hlo")
    local_routed_rows = (
        num_tokens * topk // ep_size if remote_scatter else num_tokens * topk
    )
    match = re.search(rf"f8e4m3fn\[{local_routed_rows},(\d+),4,128\]", hlo_text)
    if min_scale_blocks > 0:
      self.assertIsNotNone(match, msg=hlo_text)
      assert match is not None
      self.assertGreaterEqual(
          int(match.group(1)), hidden // 512 + min_scale_blocks
      )
    else:
      self.assertIsNone(match, msg=hlo_text)

  @parameterized.product(
      mode=["modular", "monolithic"],
      remote_scatter=[False, True],
  )
  def test_routing_moe_forwards_kernel_plans_aot(
      self,
      mode: str,
      remote_scatter: bool,
  ):
    """Verifies pack, gmm, and combine plans are forwarded to each kernel."""
    (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    ) = self._make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1",
        local_num_tokens=64,
        hidden=512,
    )
    gating_output = jax.ShapeDtypeStruct(
        (hidden_states.shape[0], w1.shape[0]),
        jnp.bfloat16,
        sharding=ep_sharding,
    )

    def _lower(plan: moe_plan_lib.RoutingMoEPlan):
      if mode == "modular":
        return modular.routing_moe.lower(
            hidden_states,
            topk_weights,
            topk_indices,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            mesh=mesh,
            activation="silu",
            tp_axis=None,
            ep_axis="ep",
            use_sp=True,
            plan=plan,
        )
      return monolithic.gated_routing_moe.lower(
          hidden_states,
          gating_output,
          w1,
          w2,
          w1_scale,
          w2_scale,
          None,
          None,
          topk=topk_indices.shape[-1],
          renormalize=True,
          mesh=mesh,
          activation="silu",
          scoring_fn="softmax",
          tp_axis=None,
          ep_axis="ep",
          use_sp=True,
          plan=plan,
      )

    lowered = _lower(
        moe_plan_lib.RoutingMoEPlan(
            remote_scatter=remote_scatter,
            gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=32),
            pack_plan=pack_plan_lib.InputPackPlan(tile_rows=16),
            combine_plan=combine_plan_lib.OutputReducePlan(tokens_per_batch=16),
        )
    )
    self.assertIn("tpu_custom_call", lowered.as_text("hlo"))

    with self.assertRaisesRegex(ValueError, "num_buffers .* must be positive"):
      _lower(
          moe_plan_lib.RoutingMoEPlan(
              remote_scatter=remote_scatter,
              pack_plan=pack_plan_lib.InputPackPlan(num_buffers=0),
          )
      )

    with self.assertRaisesRegex(
        ValueError, "num_input_buffers .* must be at least 2"
    ):
      _lower(
          moe_plan_lib.RoutingMoEPlan(
              remote_scatter=remote_scatter,
              combine_plan=combine_plan_lib.OutputReducePlan(
                  num_input_buffers=1
              ),
          )
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="tuple_ep_local_modular",
          mode="modular",
          mesh_shape=(2, 2, 2),
          axis_names=("ep0", "ep1", "dp"),
          ep_axis=("ep0", "ep1"),
          tp_axis=None,
          remote_scatter=False,
      ),
      dict(
          testcase_name="tuple_ep_remote_modular",
          mode="modular",
          mesh_shape=(2, 2, 2),
          axis_names=("ep0", "ep1", "dp"),
          ep_axis=("ep0", "ep1"),
          tp_axis=None,
          remote_scatter=True,
      ),
      dict(
          testcase_name="tuple_ep_remote_monolithic",
          mode="monolithic",
          mesh_shape=(2, 2, 2),
          axis_names=("ep0", "ep1", "dp"),
          ep_axis=("ep0", "ep1"),
          tp_axis=None,
          remote_scatter=True,
      ),
      dict(
          testcase_name="hybrid_interleaved_tuples_modular",
          mode="modular",
          mesh_shape=(2, 2, 2, 1),
          axis_names=("tp0", "ep0", "ep1", "tp1"),
          ep_axis=("ep0", "ep1"),
          tp_axis=("tp0", "tp1"),
          remote_scatter=False,
      ),
      dict(
          testcase_name="hybrid_tp_before_ep_monolithic",
          mode="monolithic",
          mesh_shape=(2, 2, 2),
          axis_names=("tp", "ep0", "ep1"),
          ep_axis=("ep0", "ep1"),
          tp_axis="tp",
          remote_scatter=False,
      ),
      dict(
          testcase_name="empty_tuple_axes_modular",
          mode="modular",
          mesh_shape=(2, 2, 2),
          axis_names=("a", "b", "c"),
          ep_axis=(),
          tp_axis=(),
          remote_scatter=False,
      ),
  )
  def test_multi_axis_routing_moe_aot(
      self,
      *,
      mode: str,
      mesh_shape: tuple[int, ...],
      axis_names: tuple[str, ...],
      ep_axis: spec.AxisSpec,
      tp_axis: spec.AxisSpec,
      remote_scatter: bool,
  ):
    """Verifies modular and monolithic MoE lower cleanly with tuple axes."""
    topology = topologies.get_topology_desc("tpu7x=2x2x1")
    devices = mesh_utils.create_device_mesh(
        mesh_shape, devices=topology.devices
    )
    mesh = sharding.Mesh(devices, axis_names=axis_names)
    ep = spec.normalize_axis(ep_axis)
    tp = spec.normalize_axis(tp_axis)
    red = (*ep, *tp)

    num_tokens = 256
    hidden = 512
    intermediate = 512
    num_experts = 8
    topk = 2

    act_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec(red))
    w1_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(ep, None, tp)
    )
    w2_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(ep, tp, None)
    )
    w1_scale_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(ep, None, None, tp)
    )
    w2_scale_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(ep, None, None, None)
    )

    hidden_states = jax.ShapeDtypeStruct(
        (num_tokens, hidden), jnp.bfloat16, sharding=act_sharding
    )
    topk_weights = jax.ShapeDtypeStruct(
        (num_tokens, topk), jnp.float32, sharding=act_sharding
    )
    topk_indices = jax.ShapeDtypeStruct(
        (num_tokens, topk), jnp.int32, sharding=act_sharding
    )
    gating_output = jax.ShapeDtypeStruct(
        (num_tokens, num_experts), jnp.bfloat16, sharding=act_sharding
    )
    w1 = jax.ShapeDtypeStruct(
        (num_experts, hidden, intermediate * 2),
        jnp.float8_e4m3fn,
        sharding=w1_sharding,
    )
    w2 = jax.ShapeDtypeStruct(
        (num_experts, intermediate, hidden),
        jnp.float8_e4m3fn,
        sharding=w2_sharding,
    )
    w1_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, intermediate * 2),
        jnp.float32,
        sharding=w1_scale_sharding,
    )
    w2_scale = jax.ShapeDtypeStruct(
        (num_experts, 1, 1, hidden),
        jnp.float32,
        sharding=w2_scale_sharding,
    )
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter)
    if mode == "modular":
      lowered = modular.routing_moe.lower(
          hidden_states,
          topk_weights,
          topk_indices,
          w1,
          w2,
          w1_scale,
          w2_scale,
          None,
          None,
          mesh=mesh,
          activation="silu",
          tp_axis=tp_axis,
          ep_axis=ep_axis,
          use_sp=True,
          plan=plan,
      )
    else:
      lowered = monolithic.gated_routing_moe.lower(
          hidden_states,
          gating_output,
          w1,
          w2,
          w1_scale,
          w2_scale,
          None,
          None,
          topk=topk,
          renormalize=True,
          mesh=mesh,
          activation="silu",
          scoring_fn="softmax",
          tp_axis=tp_axis,
          ep_axis=ep_axis,
          use_sp=True,
          plan=plan,
      )
    self.assertIn("tpu_custom_call", lowered.as_text("hlo"))


if __name__ == "__main__":
  absltest.main()
