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
"""CPU-only AOT compilation and validation tests for collective.collect_inputs."""

import dataclasses
import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import config as collective_config
from tokamax._src.ops.experimental.routing_moe.collective import kernel as collective_kernel
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.collective import spec as collective_spec
from tokamax._src.ops.experimental.routing_moe.collective import xla_allgather
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import phased_sync as phased_sync_lib
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.test.collective import collective_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


@dataclasses.dataclass(frozen=True)
class _MeshSpec:
  topology_name: str
  axis_name: tuple[str, ...]
  mesh_shape: tuple[int, ...]


def _make_mesh(mesh_spec: _MeshSpec) -> sharding.Mesh:
  return collective_test_lib.make_aot_mesh(
      mesh_spec.topology_name,
      mesh_spec.mesh_shape,
      mesh_spec.axis_name,
      auto_axis=True,
  )


def _make_xla_allgather_cfg(
    x_wrap: arg.ActivationWrapper[jax.Array], axis_name: tuple[str, ...]
) -> collective_config.InputCollectiveConfig:
  dummy_idx = jnp.zeros((x_wrap.spec.row_size, 1), dtype=jnp.int32)
  c_spec = collective_spec.InputCollectiveSpec.create(
      x=x_wrap, topk_indices=dummy_idx, ep_axis=axis_name
  )
  resolved = plan_lib.ResolvedInputCollectivePlan.create(
      plan_lib.InputCollectivePlan(
          mode=plan_lib.InputCollectiveMode.XLA_ALL_GATHER
      ),
      spec=c_spec,
  )
  return collective_config.InputCollectiveConfig.create(
      spec=c_spec,
      plan=resolved,
      tpu_info=extended_tpu_info.get_extended_tpu_info(),
  )


def _call_collect_inputs(
    x_data: jax.Array,
    topk_indices: jax.Array,
    topk_weights: jax.Array | None = None,
    *,
    local_spec: spec.ActivationSpec,
    mesh: sharding.Mesh,
    axis_name: tuple[str, ...],
    x_scale: jax.Array | None = None,
) -> tuple[arg.ActivationWrapper[jax.Array], jax.Array, jax.Array | None]:
  """Shards inputs across axis_name and calls collect_inputs."""

  def _body(x_local, scale_local, indices_local, weights_local):
    x_compact = arg.ActivationWrapper(
        data=x_local, scale=scale_local, spec=local_spec
    )
    return collective_kernel.collect_inputs(
        x_compact, indices_local, weights_local, ep_axis=axis_name
    )

  in_pspec = sharding.PartitionSpec(axis_name)
  out_pspec = sharding.PartitionSpec()
  return jax.shard_map(
      _body,
      mesh=mesh,
      in_specs=(
          in_pspec,
          None if x_scale is None else in_pspec,
          in_pspec,
          None if topk_weights is None else in_pspec,
      ),
      out_specs=(
          out_pspec,
          out_pspec,
          None if topk_weights is None else out_pspec,
      ),
      check_vma=False,
  )(x_data, x_scale, topk_indices, topk_weights)


def _abstract_ep_inputs(
    mesh: sharding.Mesh,
    *,
    local_spec: spec.ActivationSpec,
    topk: int,
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]:
  ep_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("ep"))
  global_rows = mesh.size * local_spec.row_size
  x_struct = jax.ShapeDtypeStruct(
      (global_rows, *local_spec.physical_compact_shape[1:]),
      local_spec.dtype,
      sharding=ep_sharding,
  )
  idx_struct = jax.ShapeDtypeStruct(
      (global_rows, topk), jnp.int32, sharding=ep_sharding
  )
  return x_struct, idx_struct


class CollectiveAotUnitTest(parameterized.TestCase):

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
    mesh = _make_mesh(mesh_spec)
    quant = out_format.to_quant_spec(act_format.quant, tile_col_size=cols)
    local_spec = spec.ActivationSpec(local_rows, cols, act_format.dtype, quant)
    global_rows = local_rows * mesh.size
    global_shape = (global_rows, *local_spec.physical_compact_shape[1:])
    x_data = jax.ShapeDtypeStruct(
        global_shape,
        act_format.dtype,
        sharding=sharding.NamedSharding(
            mesh, sharding.PartitionSpec(mesh_spec.axis_name)
        ),
    )

    def _call_xla_allgather(x_in):
      def _body(x_local):
        x_wrap = arg.ActivationWrapper(
            data=x_local, scale=None, spec=local_spec
        )
        return xla_allgather.all_gather_activation(
            x_wrap, cfg=_make_xla_allgather_cfg(x_wrap, mesh_spec.axis_name)
        )

      return jax.shard_map(
          _body,
          mesh=mesh,
          in_specs=sharding.PartitionSpec(mesh_spec.axis_name),
          out_specs=sharding.PartitionSpec(),
          check_vma=False,
      )(x_in)

    lowered = jax.jit(_call_xla_allgather).lower(x_data)
    self.assertEqual(
        lowered.out_info.spec,
        dataclasses.replace(local_spec, row_size=global_rows),
    )
    self.assertEqual(lowered.out_info.data.shape, global_shape)

    compiled = lowered.compile()
    hlo_text = compiled.as_text()
    entries = helper_hlo.instructions(helper_hlo.hlo_modules(compiled))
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
    # Compact and 128-lane large layouts share the same physical layout, so XLA
    # lowers both reshapes around all-gather to zero-cost bitcasts.
    self.assertIn(expected_large_dims, ag_dims, msg=hlo_text)
    self.assertIn("kBitcast", opcodes, msg=hlo_text)
    self.assertNotIn("kReshape", opcodes, msg=hlo_text)
    self.assertNotIn("kTranspose", opcodes, msg=hlo_text)
    self.assertNotIn("kCopy", non_root_opcodes, msg=hlo_text)

  @parameterized.product(
      shape=[(1, 1), (2, 8), (16, 10), (128, 64)],
      weight_dtype=[None, jnp.float32.dtype, jnp.bfloat16.dtype],
      mesh_spec=[
          _MeshSpec("v6e=2x2", ("x",), (4,)),
          _MeshSpec("v6e=2x2", ("x", "y"), (2, 2)),
          _MeshSpec("tpu7x=2x2x1", ("x",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("x", "y"), (4, 2)),
      ],
  )
  def test_collect_inputs_emits_async_rdma_send_and_recv(
      self,
      shape: tuple[int, int],
      weight_dtype: jnp.dtype | None,
      mesh_spec: _MeshSpec,
  ):
    local_rows, topk = shape
    mesh = _make_mesh(mesh_spec)
    in_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(mesh_spec.axis_name)
    )
    local_spec = collective_test_lib.make_local_spec(local_rows, 512)
    global_rows = local_rows * mesh.size
    global_x_shape = (global_rows, *local_spec.physical_compact_shape[1:])
    x_data = jax.ShapeDtypeStruct(
        global_x_shape, jnp.bfloat16, sharding=in_sharding
    )
    topk_indices = jax.ShapeDtypeStruct(
        (global_rows, topk), jnp.int32, sharding=in_sharding
    )
    topk_weights = None
    if weight_dtype is not None:
      topk_weights = jax.ShapeDtypeStruct(
          (global_rows, topk), weight_dtype, sharding=in_sharding
      )

    lowered = jax.jit(
        functools.partial(
            _call_collect_inputs,
            local_spec=local_spec,
            mesh=mesh,
            axis_name=mesh_spec.axis_name,
        )
    ).lower(x_data, topk_indices, topk_weights)

    out_act, out_indices, out_weights = lowered.out_info
    self.assertEqual(
        out_act.spec, dataclasses.replace(local_spec, row_size=global_rows)
    )
    self.assertEqual(out_act.data.shape, global_x_shape)
    self.assertEqual(out_indices.shape, (global_rows, topk))
    self.assertEqual(out_indices.dtype, jnp.int32)
    if weight_dtype is None:
      self.assertIsNone(out_weights)
    else:
      self.assertEqual(out_weights.shape, (global_rows, topk))
      self.assertEqual(out_weights.dtype, weight_dtype)

    compiled = lowered.compile()
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()
    all_gather_insts = [
        inst
        for inst, _ in helper_hlo.instructions(modules)
        if inst.opcode.name.startswith("kAllGather")
    ]
    self.assertLen(all_gather_insts, 1, msg=hlo_text)
    self.assertEqual(
        all_gather_insts[0].get_frontend_attribute("scheduler_hint"),
        "force_delay_async",
        msg=hlo_text,
    )

    custom_calls = helper_hlo.tpu_custom_calls(modules)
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
    # Send and recv must be paired by dataflow so XLA can schedule work between
    # them while keeping source and semaphore buffers live.
    recv_producers = {
        op.operands()[0] if op.opcode.name == "kGetTupleElement" else op
        for op in dones[0].operands()
    }
    self.assertIn(starts[0], recv_producers, msg=hlo_text)

  @parameterized.named_parameters(
      ("empty_axis", (), True),
      ("singleton_axis_indices_only", ("x",), False),
      ("singleton_axis_with_weights", ("x",), True),
  )
  def test_single_device_returns_inputs_unchanged(
      self, axis_name: tuple[str, ...], with_weights: bool
  ):
    mesh = _make_mesh(_MeshSpec("tpu7x=2x2x1", ("x",), (1,)))
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec())
    local_spec = collective_test_lib.make_local_spec(4, 512)
    x_data = jax.ShapeDtypeStruct(
        local_spec.physical_compact_shape, jnp.bfloat16, sharding=in_sharding
    )
    topk_indices = jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=in_sharding)
    topk_weights = (
        jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=in_sharding)
        if with_weights
        else None
    )

    lowered = jax.jit(
        functools.partial(
            _call_collect_inputs,
            local_spec=local_spec,
            mesh=mesh,
            axis_name=axis_name,
        )
    ).lower(x_data, topk_indices, topk_weights)
    out_act, out_indices, out_weights = lowered.out_info
    self.assertEqual(out_act.spec, local_spec)
    self.assertIsNone(out_act.scale)
    self.assertEqual(out_act.data.shape, local_spec.physical_compact_shape)
    self.assertEqual(out_act.data.dtype, jnp.bfloat16)
    self.assertEqual(out_indices.shape, (4, 8))
    self.assertEqual(out_indices.dtype, jnp.int32)
    if with_weights:
      self.assertEqual(out_weights.shape, (4, 8))
      self.assertEqual(out_weights.dtype, jnp.float32)
    else:
      self.assertIsNone(out_weights)

    compiled = lowered.compile()
    modules = helper_hlo.hlo_modules(compiled)
    hlo_text = compiled.as_text()
    self.assertEmpty(helper_hlo.tpu_custom_calls(modules), msg=hlo_text)
    all_gather_insts = [
        inst
        for inst, _ in helper_hlo.instructions(modules)
        if inst.opcode.name.startswith("kAllGather")
    ]
    self.assertEmpty(all_gather_insts, msg=hlo_text)

  def test_separate_activation_scale_raises(self):
    mesh = collective_test_lib.make_aot_mesh(
        "tpu7x=2x2x1", (8,), ("x",), auto_axis=True
    )
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = spec.ActivationSpec(
        4,
        512,
        jnp.float8_e4m3fn.dtype,
        quant=spec.SubchannelQuantSpec(
            block_size=512,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.float8_e4m3fn,
        sharding=in_sharding,
    )
    x_scale = jax.ShapeDtypeStruct((32, 1), jnp.float32, sharding=in_sharding)
    topk_indices = jax.ShapeDtypeStruct(
        (32, 8), jnp.int32, sharding=in_sharding
    )

    with self.assertRaisesRegex(
        NotImplementedError, "Separate x_compact.scale is not supported"
    ):
      jax.jit(
          functools.partial(
              _call_collect_inputs,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
          )
      ).lower(x_data, topk_indices, x_scale=x_scale)

  def test_phased_activation_sync_raises(self):
    local_spec = collective_test_lib.make_local_spec(4, 512)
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
    x_compact = arg.ActivationWrapper(
        data=jnp.zeros(local_spec.physical_compact_shape, local_spec.dtype),
        scale=None,
        spec=local_spec,
        phased_sync=sync,
    )
    topk_indices = jnp.zeros((4, 8), jnp.int32)
    with self.assertRaisesRegex(ValueError, "x.phased_sync must be None"):
      collective_kernel.collect_inputs(x_compact, topk_indices, ep_axis=("x",))

  @parameterized.named_parameters(
      ("non_2d_indices", (32,), jnp.int32, None, "Expected 2D topk_indices"),
      ("non_int_indices", (32, 8), jnp.float32, None, "integer dtype"),
      (
          "mismatched_row_count",
          (64, 8),
          jnp.int32,
          None,
          "topk_indices row count",
      ),
      (
          "mismatched_weights_shape",
          (32, 8),
          jnp.int32,
          (32, 4),
          "topk_weights shape",
      ),
  )
  def test_invalid_topk_inputs_raise(
      self,
      indices_shape: tuple[int, ...],
      indices_dtype: jax.typing.DTypeLike,
      weights_shape: tuple[int, ...] | None,
      error_regex: str,
  ):
    mesh = collective_test_lib.make_aot_mesh(
        "tpu7x=2x2x1", (8,), ("x",), auto_axis=True
    )
    in_sharding = sharding.NamedSharding(mesh, sharding.PartitionSpec("x"))
    local_spec = collective_test_lib.make_local_spec(4, 512)
    x_data = jax.ShapeDtypeStruct(
        (32, *local_spec.physical_compact_shape[1:]),
        jnp.bfloat16,
        sharding=in_sharding,
    )
    topk_indices = jax.ShapeDtypeStruct(
        indices_shape, indices_dtype, sharding=in_sharding
    )
    topk_weights = None
    if weights_shape is not None:
      topk_weights = jax.ShapeDtypeStruct(
          weights_shape, jnp.float32, sharding=in_sharding
      )

    with self.assertRaisesRegex(ValueError, error_regex):
      jax.jit(
          functools.partial(
              _call_collect_inputs,
              local_spec=local_spec,
              mesh=mesh,
              axis_name=("x",),
          )
      ).lower(x_data, topk_indices, topk_weights)

  @parameterized.named_parameters(
      ("v6e_sc", "v6e=2x2", 16, "sc_all2all_"),
      ("tpu7x_sc_64", "tpu7x=2x4x4", 16, "sc_all2all_"),
  )
  def test_all2all_aot(
      self, topology_name: str, local_batch: int, expected_prefix: str
  ):
    mesh = collective_test_lib.make_aot_mesh(topology_name)
    ep = mesh.size
    dim_size, topk, num_local_experts = 1024, 8, 16
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    x_struct, idx_struct = _abstract_ep_inputs(
        mesh, local_spec=local_spec, topk=topk
    )
    pspec = sharding.PartitionSpec("ep")

    def _fn(x_in, idx_in):
      def _local(x_s, idx_s):
        dispatched, idx_out, _ = collective_kernel.collect_inputs(
            arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec),
            idx_s,
            ep_axis="ep",
            num_local_experts=num_local_experts,
            plan=plan_lib.InputCollectivePlan(
                mode=plan_lib.InputCollectiveMode.ALL2ALL
            ),
        )
        return dispatched.data[None], idx_out[None]

      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(pspec, pspec),
          out_specs=(pspec, pspec),
          check_vma=False,
      )(x_in, idx_in)

    hlo_text = jax.jit(_fn).lower(x_struct, idx_struct).compile().as_text()
    assert hlo_text is not None
    self.assertIn(
        f"{expected_prefix}b{local_batch}_d{dim_size}_ep{ep}_push", hlo_text
    )
    self.assertIn(
        f"{expected_prefix}b{local_batch}_d{dim_size}_ep{ep}_wait", hlo_text
    )
    self.assertIn("tc_all_gather_", hlo_text)

  @parameterized.named_parameters(
      ("tpu7x_sc", "tpu7x=2x2x1", 64, 1024, 2, "sc_all2all_"),
      ("tpu7x_sc_large_batch", "tpu7x=2x2x1", 131072, 128, 8, "sc_all2all_"),
  )
  def test_phased_all2all_with_tc_receiver_aot(
      self,
      topology_name: str,
      local_batch: int,
      dim_size: int,
      num_phases: int,
      expected_prefix: str,
  ):
    mesh = collective_test_lib.make_aot_mesh(topology_name)
    ep = mesh.size
    topk, num_local_experts = 4, 8
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    x_struct, idx_struct = _abstract_ep_inputs(
        mesh, local_spec=local_spec, topk=topk
    )
    pspec = sharding.PartitionSpec("ep")

    def _fn(x_in, idx_in):
      def _local(x_s, idx_s):
        dispatched, idx_out, _ = collective_kernel.collect_inputs(
            arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec),
            idx_s,
            ep_axis="ep",
            num_local_experts=num_local_experts,
            plan=plan_lib.InputCollectivePlan(
                mode=plan_lib.InputCollectiveMode.ALL2ALL, num_phases=num_phases
            ),
        )
        assert dispatched.phased_sync is not None
        sync_spec = dispatched.phased_sync.spec
        tc_mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

        def _tc_wait(in_hbm_ref, s_ref, out_ref):
          del out_ref
          for p in range(sync_spec.num_phases):
            phased_sync_lib.wait_phase(
                in_hbm_ref,
                s_ref.recv_sems,
                s_ref.remote_sems,
                p,
                sync_spec=sync_spec,
            )

        done = pl.kernel(
            _tc_wait,
            mesh=tc_mesh,
            out_type=pltpu.HBM((1,), jnp.int32),
            name="tc_phased_wait_receiver",
        )(
            pltpu.with_memory_space_constraint(dispatched.data, pltpu.HBM),
            collective_test_lib.make_phased_sync_refs(
                dispatched.phased_sync, tc_mesh
            ),
        )
        return done[None], idx_out[None]

      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(pspec, pspec),
          out_specs=(pspec, pspec),
          check_vma=False,
      )(x_in, idx_in)

    hlo_text = jax.jit(_fn).lower(x_struct, idx_struct).compile().as_text()
    assert hlo_text is not None
    tag = f"{expected_prefix}b{local_batch}_d{dim_size}_ep{ep}_p{num_phases}"
    self.assertIn(f"{tag}_push", hlo_text)
    self.assertIn(f"{tag}_wait_send", hlo_text)
    self.assertIn("tc_phased_wait_receiver", hlo_text)


if __name__ == "__main__":
  absltest.main()
