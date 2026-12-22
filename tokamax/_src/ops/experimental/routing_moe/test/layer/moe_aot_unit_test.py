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

from collections.abc import Sequence
import dataclasses
import itertools
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu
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
_BASIC_FP8 = dataclasses.replace(
    helper_shapes.BASIC,
    name="basic_fp8",
    w_dtype=jnp.dtype(jnp.float8_e4m3fn),
)

_HLO_AG_START = r"%all-gather(?:\S*call-update|-start\b)"
_HLO_AG_DONE = r"%all-gather(?:\S*call-done|-done\b)"
_HLO_TOPK_SEND = r"%topk_all_gather_\S+_send\b"
_HLO_TOPK_RECV = r"%topk_all_gather_\S+_recv\b"
_HLO_SHARED_EXPERT = r"=\s*\S+\s+(fusion|dot|convolution)\(.*shared_expert/"
_HLO_GMM_METADATA = r"%routing_gmm_metadata-"
_HLO_ROUTING_GMM = r"%routing_gmm-"
_TRANSPARENT_HLO_OPS = frozenset({"kBitcast", "kGetTupleElement"})


def _is_all_gather_done(inst: Any) -> bool:
  return inst.opcode.name == "kAllGatherDone" or (
      inst.opcode.name == "kAsyncDone" and inst.name.startswith("all-gather")
  )


def _forward_consumers(root: Any) -> list[Any]:
  """Returns non-transparent HLO consumers reachable from `root`."""
  consumers = []
  visited = {root}
  stack = list(root.users())
  while stack:
    user = stack.pop()
    if user in visited:
      continue
    visited.add(user)
    if user.opcode.name in _TRANSPARENT_HLO_OPS:
      stack.extend(user.users())
    else:
      consumers.append(user)
  return consumers


def _compile_moe(
    case: helper_cases.Case,
    layout: moe_test_lib.WeightLayout,
    *,
    topology: str = "tpu7x=2x2x1",
    reduce_output: bool = True,
    plan: moe_plan_lib.RoutingMoEPlan | None = None,
) -> jax.stages.Compiled:
  """AOT-compiles `case` via `moe_test_lib`."""
  topo = topologies.get_topology_desc(topology, platform="tpu")
  moe_case = moe_test_lib.MoECase.make_abstract(
      case, layout, devices=topo.devices
  )
  return moe_case.lower(
      "modular", reduce_output=reduce_output, plan=plan
  ).compile()


def _entry_lines(compiled: jax.stages.Compiled) -> list[str]:
  hlo_text = compiled.as_text()
  assert hlo_text is not None
  return hlo_text[hlo_text.rfind("ENTRY ") :].splitlines()


def _compile_ep8_sp(
    shape: helper_shapes.MoEShape,
    num_tokens: int,
    *,
    remote_scatter: bool,
    gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None,
) -> jax.stages.Compiled:
  """AOT-compiles an EP=8 SP modular MoE case."""
  ep_sharding = helper_cases.MoESharding(ep=8)
  case = helper_cases.Case(
      f"{shape.name}_{num_tokens}_ep8", shape, num_tokens, ep_sharding
  )
  layout = moe_test_lib.WeightLayout(ep_sharding, use_sp=True)
  return _compile_moe(
      case,
      layout,
      reduce_output=remote_scatter,
      plan=moe_plan_lib.RoutingMoEPlan(
          remote_scatter=remote_scatter, gmm_plan=gmm_plan
      ),
  )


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
          topology_name="tpu7x=2x2x1",
          local_num_tokens=256,
          hidden=1024,
          expected_hlo_dtype="f8e4m3fn",
      ),
      dict(
          testcase_name="large_ep_auto_fp8_gather",
          topology_name="tpu7x=2x2x4",
          local_num_tokens=32,
          hidden=1024,
          expected_hlo_dtype="f8e4m3fn",
      ),
      dict(
          testcase_name="decode_stays_bf16_gather",
          topology_name="tpu7x=2x2x1",
          local_num_tokens=64,
          hidden=1024,
          expected_hlo_dtype="bf16",
      ),
  )
  def test_routing_moe_auto_fp8_gather_aot(
      self,
      *,
      topology_name: str,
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
        topology_name=topology_name,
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

  def _assert_hlo_order(
      self, entry_lines: list[str], patterns: Sequence[str]
  ) -> None:
    """Asserts ENTRY HLO matches `patterns` in strictly increasing order."""
    indices = [self._find_hlo_line(entry_lines, p) for p in patterns]
    summary = "\n".join(f"{i}: {l[:160]}" for i, l in enumerate(entry_lines))
    for prev, curr in itertools.pairwise(indices):
      self.assertLess(prev, curr, msg=summary)

  def _assert_prefetched_x_from_all_gather(
      self, compiled: jax.stages.Compiled
  ) -> None:
    """Asserts all-gather flows straight to metadata HBM input without MSA copy."""
    modules = helper_hlo.hlo_modules(compiled)
    ag_dones = [
        inst
        for inst, _ in helper_hlo.instructions(modules)
        if _is_all_gather_done(inst)
    ]
    self.assertNotEmpty(ag_dones)
    for ag_done in ag_dones:
      bad_copies = [
          u.to_string()
          for u in _forward_consumers(ag_done)
          if u.opcode.name in ("kCopyStart", "kCopy")
      ]
      self.assertEmpty(
          bad_copies,
          msg=f"Unexpected MSA copy consuming {ag_done.name}: {bad_copies}",
      )
    custom_calls = helper_hlo.tpu_custom_calls(modules)
    meta_calls = [
        c for c in custom_calls if c.name.startswith("routing_gmm_metadata-")
    ]
    gmm_calls = [c for c in custom_calls if c.name.startswith("routing_gmm-")]
    self.assertLen(meta_calls, 1, msg=[c.name for c in meta_calls])
    self.assertLen(gmm_calls, 1, msg=[c.name for c in gmm_calls])
    meta_inst, gmm_inst = meta_calls[0], gmm_calls[0]
    self.assertIn("-prefetch_x", meta_inst.name)
    meta_operands = meta_inst.operands()
    self.assertIn(
        "S(1)",
        helper_hlo.output_shape(meta_operands[0]),
        msg=f"Expected VMEM group_sizes, got: {meta_operands[0].to_string()}",
    )
    if "-live-" in meta_inst.name:
      self.assertIn(
          "S(1)",
          helper_hlo.output_shape(meta_operands[2]),
          msg=f"Expected VMEM row_group, got: {meta_operands[2].to_string()}",
      )
    x_in = meta_operands[-1]
    self.assertNotRegex(
        helper_hlo.output_shape(x_in),
        r"S\((?!0\))\d+\)",
        msg=f"Expected HBM x input to metadata kernel, got: {x_in.to_string()}",
    )
    producer = x_in
    while producer.opcode.name in _TRANSPARENT_HLO_OPS:
      producer = producer.operands()[0]
    self.assertTrue(
        _is_all_gather_done(producer),
        msg=(
            "Expected all-gather-done feeding metadata x, got:"
            f" {producer.to_string()}"
        ),
    )
    x_vmem = gmm_inst.operands()[4]
    self.assertEqual(x_vmem.opcode.name, "kGetTupleElement")
    self.assertEqual(x_vmem.operands()[0], meta_inst)
    self.assertIn(
        "S(1)", helper_hlo.output_shape(x_vmem), msg=x_vmem.to_string()
    )
    self.assertRegex(x_vmem.to_string(), r"\bindex=4\b")

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_prefill_remote_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8192,
          remote_scatter=True,
          gmm_plan=None,
      ),
      dict(
          testcase_name="bf16_decode_streaming_x_remote_scatter",
          shape=_BASIC_SHARED,
          num_tokens=8,
          remote_scatter=True,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(prefetched_x=False),
      ),
  )
  def test_routing_moe_overlaps_topk_all_gather_with_shared_expert_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
      gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
  ):
    compiled = _compile_ep8_sp(
        shape, num_tokens, remote_scatter=remote_scatter, gmm_plan=gmm_plan
    )
    self._assert_hlo_order(
        _entry_lines(compiled),
        (
            _HLO_AG_START,
            _HLO_TOPK_SEND,
            _HLO_SHARED_EXPERT,
            _HLO_TOPK_RECV,
            _HLO_GMM_METADATA,
            _HLO_AG_DONE,
            _HLO_ROUTING_GMM,
        ),
    )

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
  def test_routing_moe_decode_shared_expert_prefetches_x_in_metadata_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
  ):
    compiled = _compile_ep8_sp(shape, num_tokens, remote_scatter=remote_scatter)
    self._assert_hlo_order(
        _entry_lines(compiled),
        (
            _HLO_AG_START,
            _HLO_TOPK_SEND,
            _HLO_SHARED_EXPERT,
            _HLO_TOPK_RECV,
            _HLO_AG_DONE,
            _HLO_GMM_METADATA,
            _HLO_ROUTING_GMM,
        ),
    )
    self._assert_prefetched_x_from_all_gather(compiled)

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_decode_streaming_x_remote_scatter",
          shape=helper_shapes.BASIC,
          num_tokens=8,
          remote_scatter=True,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(prefetched_x=False),
      ),
      dict(
          testcase_name="bf16_prefill_remote_scatter",
          shape=helper_shapes.BASIC,
          num_tokens=8192,
          remote_scatter=True,
          gmm_plan=None,
      ),
      dict(
          testcase_name="fp8_prefill_remote_scatter",
          shape=_BASIC_FP8,
          num_tokens=2048,
          remote_scatter=True,
          gmm_plan=None,
      ),
  )
  def test_routing_moe_overlaps_gmm_metadata_with_activation_all_gather_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
      gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
  ):
    """Verifies GMM metadata runs before activation all-gather completes."""
    compiled = _compile_ep8_sp(
        shape, num_tokens, remote_scatter=remote_scatter, gmm_plan=gmm_plan
    )
    self._assert_hlo_order(
        _entry_lines(compiled),
        (
            _HLO_AG_START,
            _HLO_TOPK_RECV,
            _HLO_GMM_METADATA,
            _HLO_AG_DONE,
            _HLO_ROUTING_GMM,
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_decode_remote_scatter",
          shape=helper_shapes.BASIC,
          num_tokens=8,
          remote_scatter=True,
      ),
      dict(
          testcase_name="bf16_decode_local_scatter",
          shape=helper_shapes.BASIC,
          num_tokens=8,
          remote_scatter=False,
      ),
  )
  def test_routing_moe_decode_prefetches_x_in_metadata_aot(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      remote_scatter: bool,
  ):
    compiled = _compile_ep8_sp(shape, num_tokens, remote_scatter=remote_scatter)
    self._assert_hlo_order(
        _entry_lines(compiled),
        (
            _HLO_AG_START,
            _HLO_TOPK_RECV,
            _HLO_AG_DONE,
            _HLO_GMM_METADATA,
            _HLO_ROUTING_GMM,
        ),
    )
    self._assert_prefetched_x_from_all_gather(compiled)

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

  @parameterized.product(
      mode=["modular", "monolithic"],
      fuse_up_and_down=[True, False],
  )
  def test_routing_moe_weight_bitcast_aot(
      self, mode: str, fuse_up_and_down: bool
  ):
    """Verifies logical_weight_dtype bitcasts carrier weights without a copy."""
    (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1_fp8,
        w2_fp8,
        w1_scale,
        w2_scale,
    ) = self._make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1",
        local_num_tokens=64,
        hidden=512,
    )
    w1_fp4 = jax.ShapeDtypeStruct(
        w1_fp8.shape, jnp.float4_e2m1fn, sharding=w1_fp8.sharding
    )
    w2_fp4 = jax.ShapeDtypeStruct(
        w2_fp8.shape, jnp.float4_e2m1fn, sharding=w2_fp8.sharding
    )
    w1_packed_int8 = jax.ShapeDtypeStruct(
        (w1_fp8.shape[0], w1_fp8.shape[1] // 2, w1_fp8.shape[2]),
        jnp.int8,
        sharding=w1_fp8.sharding,
    )
    w2_packed_int8 = jax.ShapeDtypeStruct(
        (w2_fp8.shape[0], w2_fp8.shape[1] // 2, w2_fp8.shape[2]),
        jnp.int8,
        sharding=w2_fp8.sharding,
    )
    gating_output = jax.ShapeDtypeStruct(
        (hidden_states.shape[0], w1_fp4.shape[0]),
        jnp.bfloat16,
        sharding=ep_sharding,
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(
            fuse_up_and_down=fuse_up_and_down,
        )
    )

    def _lower(w1, w2, logical_weight_dtype):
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
            logical_weight_dtype=logical_weight_dtype,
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
          logical_weight_dtype=logical_weight_dtype,
      )

    w1_int4 = jax.ShapeDtypeStruct(
        w1_fp8.shape, jnp.int4, sharding=w1_fp8.sharding
    )
    w2_int4 = jax.ShapeDtypeStruct(
        w2_fp8.shape, jnp.int4, sharding=w2_fp8.sharding
    )
    for w1_native, w2_native, native_dtype, forbidden in (
        (w1_fp8, w2_fp8, jnp.float8_e4m3fn, "int4"),
        (w1_fp4, w2_fp4, jnp.float4_e2m1fn, "int4"),
        (w1_int4, w2_int4, jnp.int4, "f4e2m1fn"),
    ):
      baseline_hlo = _lower(w1_native, w2_native, None).as_text("hlo")
      same_dtype_hlo = _lower(w1_native, w2_native, native_dtype).as_text("hlo")
      self.assertEqual(same_dtype_hlo, baseline_hlo)
      self.assertNotIn(forbidden, baseline_hlo)

    for w1_carrier, w2_carrier, hlo_carrier in (
        (w1_fp4, w2_fp4, "f4e2m1fn["),
        (w1_packed_int8, w2_packed_int8, "s8["),
    ):
      hlo_text = _lower(w1_carrier, w2_carrier, jnp.int4).as_text("hlo")
      self.assertIn("tpu_custom_call", hlo_text)
      self.assertIn(hlo_carrier, hlo_text)
      self.assertIn("int4", hlo_text)
      bitcast_lines = [
          line
          for line in hlo_text.splitlines()
          if "bitcast-convert(" in line
          and ("f4e2m1fn" in line or "s4[" in line or "s8[" in line)
      ]
      self.assertEmpty(bitcast_lines, msg="\n".join(bitcast_lines))

    with self.assertRaisesRegex(ValueError, "not validated"):
      _lower(w1_fp4, w2_fp4, jnp.int8)


if __name__ == "__main__":
  absltest.main()
