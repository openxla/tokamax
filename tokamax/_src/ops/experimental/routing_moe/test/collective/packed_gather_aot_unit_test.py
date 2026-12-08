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
"""CPU-only AOT compilation and validation tests for packed_gather."""

import dataclasses
import functools
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


@dataclasses.dataclass(frozen=True)
class _MeshSpec:
  topology_name: str
  axis_name: tuple[str, ...]
  mesh_shape: tuple[int, ...]

  def __post_init__(self) -> None:
    assert len(self.axis_name) == len(self.mesh_shape)


def _make_aot_mesh(mesh_spec: _MeshSpec) -> sharding.Mesh:
  topo = topologies.get_topology_desc(mesh_spec.topology_name, platform="tpu")
  num_devices = math.prod(mesh_spec.mesh_shape)
  if num_devices == len(topo.devices):
    devices = mesh_utils.create_device_mesh(mesh_spec.mesh_shape, topo.devices)
  else:
    devices = np.array(topo.devices[:num_devices]).reshape(mesh_spec.mesh_shape)
  return sharding.Mesh(
      devices,
      mesh_spec.axis_name,
      (sharding.AxisType.Auto,) * len(mesh_spec.axis_name),
  )


def _call_all_gather_data(
    x_data: jax.Array,
    topk_tensors: tuple[jax.Array, ...],
    *,
    local_spec: spec.ActivationSpec,
    mesh: sharding.Mesh,
    axis_name: tuple[str, ...],
    x_scale: jax.Array | None = None,
    topk_memory_spaces: tuple[pltpu.MemorySpace, ...] | None = None,
) -> tuple[arg.ActivationWrapper[jax.Array], tuple[jax.Array, ...]]:
  """Shards inputs across `axis_name` and calls `all_gather_data`."""

  def _body(
      x_local: jax.Array,
      scale_local: jax.Array | None,
      topk_local: tuple[jax.Array, ...],
  ) -> tuple[arg.ActivationWrapper[jax.Array], tuple[jax.Array, ...]]:
    x_compact = arg.ActivationWrapper(
        data=x_local, scale=scale_local, spec=local_spec
    )
    return packed_gather.all_gather_data(
        x_compact,
        topk_local,
        axis_name=axis_name,
        topk_memory_spaces=topk_memory_spaces,
    )

  in_pspec = sharding.PartitionSpec(axis_name)
  out_pspec = sharding.PartitionSpec()
  scale_pspec = None if x_scale is None else in_pspec
  return jax.shard_map(
      _body,
      mesh=mesh,
      in_specs=(in_pspec, scale_pspec, (in_pspec,) * len(topk_tensors)),
      out_specs=(out_pspec, (out_pspec,) * len(topk_tensors)),
      check_vma=False,
  )(x_data, x_scale, topk_tensors)


class PackedGatherAotUnitTest(parameterized.TestCase):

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
    mesh = _make_aot_mesh(mesh_spec)

    dtype = act_format.dtype
    quant = out_format.to_quant_spec(act_format.quant, tile_col_size=cols)
    local_spec = spec.ActivationSpec(local_rows, cols, dtype, quant)
    global_rows = local_rows * mesh.size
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
            _call_all_gather_data,
            local_spec=local_spec,
            mesh=mesh,
            axis_name=mesh_spec.axis_name,
        )
    ).lower(x_data, ())
    out_act, out_topk = lowered.out_info
    expected_spec = dataclasses.replace(local_spec, row_size=global_rows)
    self.assertEqual(out_act.spec, expected_spec)
    self.assertEqual(out_act.data.shape, global_shape)
    self.assertEqual(out_topk, ())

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
    self.assertEqual(
        all_gather_insts[0].get_frontend_attribute("scheduler_hint"),
        "force_delay_async",
        msg=hlo_text,
    )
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

  @parameterized.product(
      shape=[(1, 1), (2, 8), (16, 10), (128, 64)],
      topk_dtypes=[
          (jnp.int32.dtype,),
          (jnp.int32.dtype, jnp.float32.dtype),
          (jnp.int32.dtype, jnp.bfloat16.dtype),
      ],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("x",), (4,)),
          _MeshSpec("v6e=2x2", ("x", "y"), (2, 2)),
          _MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("x", "y"), (4, 2)),
      ],
  )
  def test_all_gather_data_emits_async_rdma_send_and_recv(
      self,
      shape: tuple[int, int],
      topk_dtypes: tuple[jnp.dtype, ...],
      mesh_spec: _MeshSpec,
  ):
    local_rows, topk = shape
    mesh = _make_aot_mesh(mesh_spec)
    in_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(mesh_spec.axis_name)
    )
    local_spec = spec.ActivationSpec(
        local_rows, 512, jnp.bfloat16.dtype, quant=None
    )
    global_rows = local_rows * mesh.size
    global_x_shape = (global_rows, *local_spec.physical_compact_shape[1:])
    x_data = jax.ShapeDtypeStruct(
        global_x_shape, jnp.bfloat16, sharding=in_sharding
    )
    topk_tensors = tuple(
        jax.ShapeDtypeStruct((global_rows, topk), dtype, sharding=in_sharding)
        for dtype in topk_dtypes
    )

    lowered = jax.jit(
        functools.partial(
            _call_all_gather_data,
            local_spec=local_spec,
            mesh=mesh,
            axis_name=mesh_spec.axis_name,
        )
    ).lower(x_data, topk_tensors)

    out_act, out_topk = lowered.out_info
    self.assertEqual(
        out_act.spec, dataclasses.replace(local_spec, row_size=global_rows)
    )
    self.assertEqual(out_act.data.shape, global_x_shape)
    self.assertLen(out_topk, len(topk_dtypes))
    for out_t, expected_dtype in zip(out_topk, topk_dtypes, strict=True):
      self.assertEqual(out_t.shape, (global_rows, topk))
      self.assertEqual(out_t.dtype, expected_dtype)

    compiled = lowered.compile()
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()
    entries = helper_hlo.instructions(modules)

    # Only the activation uses XLA all-gather, while routing uses TC RDMA
    # kernels.
    all_gather_insts = [
        inst for inst, _ in entries if inst.opcode.name.startswith("kAllGather")
    ]
    self.assertLen(all_gather_insts, 1, msg=hlo_text)
    ag_inst = all_gather_insts[0]
    self.assertEqual(
        ag_inst.get_frontend_attribute("scheduler_hint"),
        "force_delay_async",
        msg=hlo_text,
    )

    custom_calls = [
        inst
        for inst, _ in entries
        if inst.opcode.name == "kCustomCall"
        and 'custom_call_target="tpu_custom_call"' in inst.to_string()
    ]
    self.assertLen(custom_calls, 2, msg=hlo_text)
    starts = [
        inst
        for inst in custom_calls
        if inst.get_frontend_attribute("async_type") == "collective-start"
    ]
    dones = [
        inst
        for inst in custom_calls
        if inst.get_frontend_attribute("async_type") == "collective-done"
    ]
    self.assertLen(starts, 1, msg=hlo_text)
    self.assertLen(dones, 1, msg=hlo_text)
    send_op, recv_op = starts[0], dones[0]
    # Send and recv must be paired by dataflow so XLA can schedule work between
    # them while keeping source and semaphore buffers live.
    recv_producers = {
        op.operands()[0] if op.opcode.name == "kGetTupleElement" else op
        for op in recv_op.operands()
    }
    self.assertIn(send_op, recv_producers, msg=hlo_text)

  @parameterized.named_parameters(
      dict(testcase_name="empty_axis", axis_name=(), num_topk=2),
      dict(
          testcase_name="singleton_axis_zero_topk", axis_name=("x",), num_topk=0
      ),
      dict(
          testcase_name="singleton_axis_one_topk", axis_name=("x",), num_topk=1
      ),
      dict(
          testcase_name="singleton_axis_two_topk", axis_name=("x",), num_topk=2
      ),
  )
  def test_single_device_returns_inputs_unchanged(
      self, axis_name: tuple[str, ...], num_topk: int
  ):
    mesh = sharding.Mesh(jax.devices()[:1], ("x",))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jnp.arange(
        math.prod(local_spec.physical_compact_shape), dtype=jnp.bfloat16
    ).reshape(local_spec.physical_compact_shape)
    all_topk = (
        jnp.arange(32, dtype=jnp.int32).reshape(4, 8),
        jnp.linspace(0.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8),
    )
    topk_tensors = all_topk[:num_topk]

    out_act, out_topk = _call_all_gather_data(
        x_data,
        topk_tensors,
        local_spec=local_spec,
        mesh=mesh,
        axis_name=axis_name,
    )
    self.assertEqual(out_act.spec, local_spec)
    self.assertIsNone(out_act.scale)
    self.assertEqual(out_act.data.tolist(), x_data.tolist())
    self.assertLen(out_topk, num_topk)
    for actual, expected in zip(out_topk, topk_tensors, strict=True):
      self.assertEqual(actual.dtype, expected.dtype)
      self.assertEqual(actual.tolist(), expected.tolist())

  def test_separate_activation_scale_raises(self):
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (8,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(
        4,
        512,
        jnp.float8_e4m3fn.dtype,
        quant=spec.SubchannelQuantSpec(
            block_size=512, is_replicated_scale=False
        ),
    )
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.float8_e4m3fn,
        sharding=in_sharding,
    )
    x_scale = jax.ShapeDtypeStruct((32, 1), jnp.float32, sharding=in_sharding)

    with self.assertRaisesRegex(
        NotImplementedError, "Separate x_compact.scale is not supported"
    ):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
          )
      ).lower(x_data, (), x_scale=x_scale)

  @parameterized.named_parameters(
      dict(testcase_name="non_2d_tensor", shapes=((32,),)),
      dict(testcase_name="mismatched_shapes", shapes=((32, 8), (32, 4))),
  )
  def test_invalid_topk_tensor_shapes_raise(
      self, shapes: tuple[tuple[int, ...], ...]
  ):
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (8,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_tensors = tuple(
        jax.ShapeDtypeStruct(shape, jnp.int32, sharding=in_sharding)
        for shape in shapes
    )

    with self.assertRaisesRegex(ValueError, "must be 2D with matching shapes"):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
          )
      ).lower(x_data, topk_tensors)

  @parameterized.product(
      shape=[(1, 1), (1, 10), (2, 8), (16, 10), (17, 5)],
      topk_specs=[
          ((jnp.int32.dtype, pltpu.SMEM),),
          ((jnp.int32.dtype, pltpu.SMEM), (jnp.float32.dtype, pltpu.HBM)),
          ((jnp.bfloat16.dtype, pltpu.HBM), (jnp.int32.dtype, pltpu.SMEM)),
          ((jnp.int32.dtype, pltpu.SMEM), (jnp.float32.dtype, pltpu.SMEM)),
      ],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("x",), (3,)),
          _MeshSpec("v6e=2x2", ("x",), (4,)),
          _MeshSpec("v6e=2x2", ("x", "y"), (2, 2)),
          _MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("x", "y"), (4, 2)),
      ],
  )
  def test_all_gather_data_smem_output_aot(
      self,
      shape: tuple[int, int],
      topk_specs: tuple[tuple[jnp.dtype, pltpu.MemorySpace], ...],
      mesh_spec: _MeshSpec,
  ):
    local_rows, topk = shape
    mesh = _make_aot_mesh(mesh_spec)
    in_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(mesh_spec.axis_name)
    )
    local_spec = spec.ActivationSpec(
        local_rows, 512, jnp.bfloat16.dtype, quant=None
    )
    global_rows = local_rows * mesh.size
    x_data = jax.ShapeDtypeStruct(
        (global_rows, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_tensors = tuple(
        jax.ShapeDtypeStruct((global_rows, topk), dtype, sharding=in_sharding)
        for dtype, _ in topk_specs
    )
    topk_memory_spaces = tuple(space for _, space in topk_specs)

    compiled = (
        jax.jit(
            functools.partial(
                _call_all_gather_data,
                local_spec=local_spec,
                mesh=mesh,
                axis_name=mesh_spec.axis_name,
                topk_memory_spaces=topk_memory_spaces,
            )
        )
        .lower(x_data, topk_tensors)
        .compile()
    )
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()
    entries = helper_hlo.instructions(modules)
    custom_calls = [
        inst
        for inst, _ in entries
        if inst.opcode.name == "kCustomCall"
        and 'custom_call_target="tpu_custom_call"' in inst.to_string()
    ]
    self.assertLen(custom_calls, 2, msg=hlo_text)
    dones = [
        inst
        for inst in custom_calls
        if inst.get_frontend_attribute("async_type") == "collective-done"
    ]
    self.assertLen(dones, 1, msg=hlo_text)
    done_str = dones[0].to_string()
    done_output_shape = done_str.split("=", maxsplit=1)[1].split(
        "custom-call", maxsplit=1
    )[0]
    # Padded SMEM shards come back twice: the DMA buffer and its compacted copy.
    num_smem = topk_memory_spaces.count(pltpu.SMEM)
    outputs_per_smem = 2 if (local_rows * topk) % 8 else 1
    self.assertEqual(
        done_output_shape.count("S(4)"),
        num_smem * outputs_per_smem,
        msg=hlo_text,
    )

  @parameterized.product(
      shape=[(1, 8), (1, 10), (16, 10)],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("ep",), (4,)),
          _MeshSpec("tpu7x=2x2x1", ("ep",), (8,)),
      ],
  )
  def test_smem_all_gather_hands_off_directly_to_routing_sort_aot(
      self, shape: tuple[int, int], mesh_spec: _MeshSpec
  ):
    local_rows, topk = shape
    mesh = _make_aot_mesh(mesh_spec)
    ep_pspec = sharding.PartitionSpec("ep")
    in_sharding = sharding.NamedSharding(mesh, ep_pspec)
    local_spec = spec.ActivationSpec(
        local_rows, 512, jnp.bfloat16.dtype, quant=None
    )
    global_rows = local_rows * mesh.size
    x_data = jax.ShapeDtypeStruct(
        (global_rows, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_indices = jax.ShapeDtypeStruct(
        (global_rows, topk), jnp.int32, sharding=in_sharding
    )

    def _body(x_local, idx_local):
      x_compact = arg.ActivationWrapper(
          data=x_local, scale=None, spec=local_spec
      )
      _, (gathered_idx,) = packed_gather.all_gather_data(
          x_compact,
          (idx_local,),
          axis_name=("ep",),
          topk_memory_spaces=(pltpu.SMEM,),
      )
      res = route_kernel.routing_sort(
          gathered_idx,
          num_global_groups=64,
          size_local_groups=64 // mesh.size,
          tile_m=8,
          group_offset=jnp.array([0], dtype=jnp.int32),
          plan=route_plan_lib.RoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM
          ),
      )
      return res.gather.indices, res.scatter.indices

    compiled = (
        jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(ep_pspec, ep_pspec),
                out_specs=(ep_pspec, ep_pspec),
                check_vma=False,
            )
        )
        .lower(x_data, topk_indices)
        .compile()
    )
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()
    entries = helper_hlo.instructions(modules)
    sort_calls = [
        inst
        for inst, _ in entries
        if inst.opcode.name == "kCustomCall"
        and "routing_sort_tc_smem" in inst.to_string()
    ]
    self.assertLen(sort_calls, 1, msg=hlo_text)
    topk_operand = sort_calls[0].operands()[0]
    self.assertIn("S(4)", topk_operand.to_string(), msg=hlo_text)
    if topk_operand.opcode.name == "kGetTupleElement":
      producer = topk_operand.operands()[0]
    else:
      producer = topk_operand
    self.assertEqual(
        producer.get_frontend_attribute("async_type"),
        "collective-done",
        msg=hlo_text,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="length_mismatch",
          dtypes=(jnp.int32.dtype,),
          spaces=(pltpu.SMEM, pltpu.HBM),
          error_regex="topk_memory_spaces length",
      ),
      dict(
          testcase_name="unsupported_space",
          dtypes=(jnp.int32.dtype,),
          spaces=(pltpu.VMEM,),
          error_regex="Unsupported topk output memory space",
      ),
      dict(
          testcase_name="non_32bit_smem",
          dtypes=(jnp.bfloat16.dtype,),
          spaces=(pltpu.SMEM,),
          error_regex="SMEM topk output requires 32-bit dtype",
      ),
  )
  def test_invalid_topk_memory_spaces_raise(
      self,
      dtypes: tuple[jnp.dtype, ...],
      spaces: tuple[pltpu.MemorySpace, ...],
      error_regex: str,
  ):
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (8,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_tensors = tuple(
        jax.ShapeDtypeStruct((32, 8), dtype, sharding=in_sharding)
        for dtype in dtypes
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
              topk_memory_spaces=spaces,
          )
      ).lower(x_data, topk_tensors)

  def test_smem_topk_unsupported_version_raises(self):
    jax.clear_caches()
    self.addCleanup(jax.clear_caches)
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (8,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_idx = jax.ShapeDtypeStruct((32, 8), jnp.int32, sharding=in_sharding)
    with (
        mock.patch.object(
            packed_gather,
            "supports_smem_topk",
            autospec=True,
            return_value=False,
        ),
        self.assertRaisesRegex(ValueError, "SMEM topk output is not supported"),
    ):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
              topk_memory_spaces=(pltpu.SMEM,),
          )
      ).lower(x_data, (topk_idx,))

  def test_single_device_accepts_smem_space(self):
    mesh = sharding.Mesh(jax.devices()[:1], ("x",))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jnp.zeros(local_spec.physical_compact_shape, dtype=jnp.bfloat16)
    topk_idx = jnp.arange(32, dtype=jnp.int32).reshape(4, 8)

    _, (out_idx,) = _call_all_gather_data(
        x_data,
        (topk_idx,),
        local_spec=local_spec,
        mesh=mesh,
        axis_name=("x",),
        topk_memory_spaces=(pltpu.SMEM,),
    )
    self.assertEqual(out_idx.tolist(), topk_idx.tolist())

  def test_single_device_non_32bit_smem_raises(self):
    mesh = sharding.Mesh(jax.devices()[:1], ("x",))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jnp.zeros(local_spec.physical_compact_shape, dtype=jnp.bfloat16)
    topk_idx = jnp.arange(32, dtype=jnp.int16).reshape(4, 8)

    with self.assertRaisesRegex(ValueError, "32-bit dtype"):
      _call_all_gather_data(
          x_data,
          (topk_idx,),
          local_spec=local_spec,
          mesh=mesh,
          axis_name=("x",),
          topk_memory_spaces=(pltpu.SMEM,),
      )

  def test_empty_smem_tensor_raises(self):
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (8,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(0, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jax.ShapeDtypeStruct(
        (0, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_idx = jax.ShapeDtypeStruct((0, 8), jnp.int32, sharding=in_sharding)
    with self.assertRaisesRegex(ValueError, "non-empty tensors"):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
              topk_memory_spaces=(pltpu.SMEM,),
          )
      ).lower(x_data, (topk_idx,))

  def test_smem_topk_rejects_pre_gen6_tpu(self):
    mesh = _make_aot_mesh(_MeshSpec("v5p=2x2x1", ("x",), (4,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(4, 512, jnp.bfloat16.dtype, quant=None)
    x_data = jax.ShapeDtypeStruct(
        (16, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_idx = jax.ShapeDtypeStruct((16, 8), jnp.int32, sharding=in_sharding)
    with self.assertRaisesRegex(ValueError, "generation >= 6"):
      jax.jit(
          functools.partial(
              _call_all_gather_data,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
              topk_memory_spaces=(pltpu.SMEM,),
          )
      ).lower(x_data, (topk_idx,))


if __name__ == "__main__":
  absltest.main()
