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
import functools
import math
import re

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
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.layer import monolithic
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


@dataclasses.dataclass(frozen=True)
class _MeshSpec:
  topology_name: str
  axis_name: tuple[str, ...]
  mesh_shape: tuple[int, ...]

  def __post_init__(self) -> None:
    assert len(self.axis_name) == len(self.mesh_shape)


def _call_all_gather_activation(
    x_data: jax.Array,
    *,
    local_spec: spec.ActivationSpec,
    mesh: sharding.Mesh,
    axis_name: tuple[str, ...],
) -> arg.ActivationWrapper[jax.Array]:
  """Shards `x_data` across `axis_name` and runs `_all_gather_activation`."""

  def _body(x_local: jax.Array) -> arg.ActivationWrapper[jax.Array]:
    x_compact = arg.ActivationWrapper(data=x_local, scale=None, spec=local_spec)
    # pylint: disable-next=protected-access  # Unit testing private helper.
    return modular._all_gather_activation(x_compact, axis_name=axis_name)

  return jax.shard_map(
      _body,
      mesh=mesh,
      in_specs=sharding.PartitionSpec(axis_name),
      out_specs=sharding.PartitionSpec(),
      check_vma=False,
  )(x_data)


def _call_all_gather_routing_metadata(
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    *,
    mesh: sharding.Mesh,
    axis_name: tuple[str, ...],
) -> tuple[jax.Array, jax.Array]:
  """Shards routing metadata and runs `_all_gather_routing_metadata`."""

  def _body(
      weights_local: jax.Array, indices_local: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    # pylint: disable-next=protected-access  # Unit testing private helper.
    return modular._all_gather_routing_metadata(
        weights_local, indices_local, axis_name=axis_name
    )

  in_pspec = sharding.PartitionSpec(axis_name)
  out_pspec = sharding.PartitionSpec()
  return jax.shard_map(
      _body,
      mesh=mesh,
      in_specs=(in_pspec, in_pspec),
      out_specs=(out_pspec, out_pspec),
      check_vma=False,
  )(topk_weights, topk_indices)


class MoEAotUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  @parameterized.product(
      shape=[(2, 512), (128, 4096)],
      act_format=[
          out_format.ResolvedActivationFormat(
              dtype=jnp.bfloat16.dtype, quant=None
          ),
          out_format.ResolvedActivationFormat(
              dtype=jnp.float8_e4m3fn.dtype, quant=None
          ),
          out_format.ResolvedActivationFormat(
              dtype=jnp.float8_e4m3fn.dtype,
              quant=out_format.ResolvedLaneStrided(
                  block_col_size=out_format.tile_size
              ),
          ),
          out_format.ResolvedActivationFormat(
              dtype=jnp.float8_e4m3fn.dtype,
              quant=out_format.ResolvedSubchannel(
                  block_size=out_format.tile_size
              ),
          ),
          out_format.ResolvedActivationFormat(
              dtype=jnp.float32.dtype, quant=None
          ),
      ],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("x",), (4,)),
          _MeshSpec("v6e=2x2", ("x", "y"), (2, 2)),
          _MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("x", "y"), (4, 2)),
      ],
  )
  def test_all_gather_activation_has_no_reshape(
      self,
      shape: tuple[int, int],
      act_format: out_format.ResolvedActivationFormat,
      mesh_spec: _MeshSpec,
  ):
    local_rows, cols = shape
    topo = topologies.get_topology_desc(mesh_spec.topology_name, platform="tpu")
    mesh = sharding.Mesh(
        mesh_utils.create_device_mesh(mesh_spec.mesh_shape, topo.devices),
        mesh_spec.axis_name,
        (sharding.AxisType.Auto,) * len(mesh_spec.axis_name),
    )

    dtype = act_format.dtype
    quant = out_format.to_quant_spec(act_format.quant, tile_col_size=cols)
    local_spec = spec.ActivationSpec(local_rows, cols, dtype, quant)
    global_rows = local_rows * len(topo.devices)
    global_shape = (global_rows, *local_spec.physical_compact_shape[1:])
    x_data = jax.ShapeDtypeStruct(
        global_shape,
        dtype,
        sharding=sharding.NamedSharding(
            mesh, sharding.PartitionSpec(mesh_spec.axis_name)
        ),
    )

    lowered = jax.jit(
        functools.partial(
            _call_all_gather_activation,
            local_spec=local_spec,
            mesh=mesh,
            axis_name=mesh_spec.axis_name,
        )
    ).lower(x_data)
    expected_spec = dataclasses.replace(local_spec, row_size=global_rows)
    self.assertEqual(lowered.out_info.spec, expected_spec)
    self.assertEqual(lowered.out_info.data.shape, global_shape)

    compiled = lowered.compile()
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()

    # Compact and 128-lane large layouts share the same physical arrangement,
    # so XLA lowers both reshapes around all-gather to zero-cost bitcasts.
    entries = helper_hlo.instructions(modules)
    opcodes = [inst.opcode.name for inst, _ in entries]
    non_root_opcodes = [
        inst.opcode.name for inst, is_root in entries if not is_root
    ]
    all_gather_insts = [
        inst for inst, _ in entries if inst.opcode.name.startswith("kAllGather")
    ]
    self.assertLen(all_gather_insts, 1, msg=hlo_text)
    expected_large_dims = (math.prod(global_shape[:-1]), global_shape[-1])
    ag_shape = all_gather_insts[0].shape
    ag_dims = (
        [s.dimensions() for s in ag_shape.tuple_shapes()]
        if ag_shape.is_tuple()
        else [ag_shape.dimensions()]
    )
    self.assertIn(expected_large_dims, ag_dims, msg=hlo_text)
    self.assertIn("kBitcast", opcodes, msg=hlo_text)
    self.assertNotIn("kReshape", opcodes, msg=hlo_text)
    self.assertNotIn("kTranspose", opcodes, msg=hlo_text)
    self.assertNotIn("kCopy", non_root_opcodes, msg=hlo_text)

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
    ) = self._make_ep_aot_inputs(
        topology_name="v6e=2x2", local_num_tokens=128
    )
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

  def _assert_single_packed_all_gather(
      self,
      *,
      shape: tuple[int, int],
      weights_dtype: jnp.dtype,
      indices_dtype: jnp.dtype,
      mesh_spec: _MeshSpec,
  ):
    local_rows, topk = shape
    topo = topologies.get_topology_desc(mesh_spec.topology_name, platform="tpu")
    mesh = sharding.Mesh(
        mesh_utils.create_device_mesh(mesh_spec.mesh_shape, topo.devices),
        mesh_spec.axis_name,
        (sharding.AxisType.Auto,) * len(mesh_spec.axis_name),
    )

    global_rows = local_rows * len(topo.devices)
    global_shape = (global_rows, topk)
    in_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(mesh_spec.axis_name)
    )
    topk_weights = jax.ShapeDtypeStruct(
        global_shape, weights_dtype, sharding=in_sharding
    )
    topk_indices = jax.ShapeDtypeStruct(
        global_shape, indices_dtype, sharding=in_sharding
    )

    lowered = jax.jit(
        functools.partial(
            _call_all_gather_routing_metadata,
            mesh=mesh,
            axis_name=mesh_spec.axis_name,
        )
    ).lower(topk_weights, topk_indices)
    out_weights, out_indices = lowered.out_info
    self.assertEqual(out_weights.shape, global_shape)
    self.assertEqual(out_weights.dtype, weights_dtype)
    self.assertEqual(out_indices.shape, global_shape)
    self.assertEqual(out_indices.dtype, indices_dtype)

    compiled = lowered.compile()
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()

    entries = helper_hlo.instructions(modules)
    all_gather_insts = [
        inst for inst, _ in entries if inst.opcode.name.startswith("kAllGather")
    ]
    self.assertLen(all_gather_insts, 1, msg=hlo_text)
    ag_shape = all_gather_insts[0].shape
    ag_dims = (
        [s.dimensions() for s in ag_shape.tuple_shapes()]
        if ag_shape.is_tuple()
        else [ag_shape.dimensions()]
    )
    self.assertTrue(
        any(
            math.prod(dims[:-1]) == global_rows and dims[-1] == 2 * topk
            for dims in ag_dims
        ),
        msg=(
            f"Expected packed (..., {2 * topk}) all-gather, got {ag_dims}\n"
            f"{hlo_text}"
        ),
    )

  @parameterized.product(
      shape=[(2, 8), (16, 10), (128, 64)],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("x",), (4,)),
          _MeshSpec("v6e=2x2", ("x", "y"), (2, 2)),
          _MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("x", "y"), (4, 2)),
      ],
  )
  def test_all_gather_routing_metadata_uses_single_all_gather(
      self,
      shape: tuple[int, int],
      mesh_spec: _MeshSpec,
  ):
    self._assert_single_packed_all_gather(
        shape=shape,
        weights_dtype=jnp.float32.dtype,
        indices_dtype=jnp.int32.dtype,
        mesh_spec=mesh_spec,
    )

  @parameterized.product(
      weights_dtype=[jnp.bfloat16.dtype, jnp.float32.dtype],
      indices_dtype=[jnp.int32.dtype, jnp.uint32.dtype, jnp.int16.dtype],
  )
  def test_all_gather_routing_metadata_packs_dtypes(
      self,
      weights_dtype: jnp.dtype,
      indices_dtype: jnp.dtype,
  ):
    self._assert_single_packed_all_gather(
        shape=(16, 10),
        weights_dtype=weights_dtype,
        indices_dtype=indices_dtype,
        mesh_spec=_MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
    )

  def test_all_gather_routing_metadata_packs_x64(self):
    with jax.enable_x64():
      self._assert_single_packed_all_gather(
          shape=(16, 8),
          weights_dtype=jnp.float64.dtype,
          indices_dtype=jnp.int64.dtype,
          mesh_spec=_MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
      )

  @parameterized.product(
      weights_case=[
          (
              jnp.bfloat16.dtype,
              (0.0, -0.0, 1e-4, 0.25, -3.5, jnp.inf, -jnp.inf, 1.0),
          ),
          (
              jnp.float16.dtype,
              (0.0, -0.0, 1e-4, 0.25, -3.5, jnp.inf, -jnp.inf, 1.0),
          ),
          (
              jnp.float32.dtype,
              (0.0, -0.0, 1e-40, 0.25, -3.5, jnp.inf, -jnp.inf, 1.0),
          ),
      ],
      indices_case=[
          (jnp.int32.dtype, (0, 1, 127, 511, 1024, 4095, -1, 7)),
          (
              jnp.uint32.dtype,
              (0, 1, 127, 511, 65535, 2**31 - 1, 2**31 + 7, 2**32 - 1),
          ),
          (jnp.int16.dtype, (0, 1, 127, 511, 1024, 4095, -1, 7)),
      ],
  )
  def test_all_gather_routing_metadata_round_trip_bit_exact(
      self,
      weights_case: tuple[jnp.dtype, tuple[float, ...]],
      indices_case: tuple[jnp.dtype, tuple[int, ...]],
  ):
    weights_dtype, weight_values = weights_case
    indices_dtype, index_values = indices_case
    mesh = sharding.Mesh(jax.devices()[:1], ("x",))
    weights = jnp.array([weight_values], dtype=weights_dtype)
    indices = jnp.array([index_values], dtype=indices_dtype)
    out_weights, out_indices = _call_all_gather_routing_metadata(
        weights, indices, mesh=mesh, axis_name=("x",)
    )
    self.assertEqual(out_weights.dtype, weights_dtype)
    self.assertEqual(out_indices.dtype, indices_dtype)
    bits_dtype = jnp.uint32 if weights_dtype.itemsize == 4 else jnp.uint16
    self.assertEqual(
        jax.lax.bitcast_convert_type(out_weights, bits_dtype).tolist(),
        jax.lax.bitcast_convert_type(weights, bits_dtype).tolist(),
    )
    self.assertEqual(out_indices.tolist(), indices.tolist())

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
    match = re.search(
        rf"f8e4m3fn\[{local_routed_rows},(\d+),4,128\]", hlo_text
    )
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


if __name__ == "__main__":
  absltest.main()
