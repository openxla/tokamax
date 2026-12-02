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

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.layer import modular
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


if __name__ == "__main__":
  absltest.main()
