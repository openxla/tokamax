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
"""TPU unit tests for SC and CAE async all-to-all in collect_inputs."""

import functools
import time

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.collective import kernel as collective_kernel
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import phased_sync as phased_sync_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.collective import collective_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


def _skip_unless_all2all_supported(test_case: absltest.TestCase) -> None:
  # TODO: Remove once minimum JAX >= 0.12.1.
  if jax.__version_info__ < (0, 12, 1):
    test_case.skipTest(
        f"ALL2ALL requires JAX >= 0.12.1 (got {jax.__version__})."
    )


def _run_sharded_all2all(
    x_global: jax.Array,
    topk_indices: jax.Array,
    *,
    local_spec: spec_lib.ActivationSpec,
    mesh: jax.sharding.Mesh,
    num_local_experts: int,
    plan: plan_lib.InputCollectivePlan | None = None,
) -> tuple[jax.Array, spec_lib.ActivationSpec]:
  """Shards compact x_global and topk_indices over ep and calls collect_inputs."""
  pspec = jax.sharding.PartitionSpec("ep")
  sharding = jax.sharding.NamedSharding(mesh, pspec)
  x_sharded = jax.device_put(x_global, sharding)
  idx_sharded = jax.device_put(topk_indices, sharding)
  out_spec_box: list[spec_lib.ActivationSpec] = []
  resolved_plan = (
      plan_lib.InputCollectivePlan(mode=plan_lib.InputCollectiveMode.ALL2ALL)
      if plan is None
      else plan
  )

  def _local(x_s: jax.Array, idx_s: jax.Array) -> jax.Array:
    x_wrap = arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec)
    dispatched, _, _ = collective_kernel.collect_inputs(
        x_wrap,
        idx_s,
        ep_axis="ep",
        num_local_experts=num_local_experts,
        plan=resolved_plan,
    )
    out_spec_box.append(dispatched.spec)
    return dispatched.data[None]

  per_shard = jax.shard_map(
      _local,
      mesh=mesh,
      in_specs=(pspec, pspec),
      out_specs=pspec,
      check_vma=False,
  )(x_sharded, idx_sharded)
  return per_shard, out_spec_box[0]


def _build_phase_row_tables(
    topk_indices: jax.Array,
    *,
    ep: int,
    num_local_experts: int,
    num_phases: int,
) -> tuple[jax.Array, jax.Array]:
  """Builds padded per-shard (phase_rows, phase_counts) receiver tables."""
  idx_np = np.asarray(topk_indices)
  global_batch = idx_np.shape[0]
  experts_per_phase = pl.cdiv(num_local_experts, num_phases)
  phase_rows = np.zeros((ep, num_phases, global_batch), dtype=np.int32)
  phase_counts = np.zeros((ep, num_phases), dtype=np.int32)
  for shard in range(ep):
    base = shard * num_local_experts
    for p in range(num_phases):
      lo = base + p * experts_per_phase
      hi = min(base + (p + 1) * experts_per_phase, base + num_local_experts)
      routed = np.nonzero(np.any((idx_np >= lo) & (idx_np < hi), axis=-1))[0]
      phase_counts[shard, p] = routed.size
      phase_rows[shard, p, : routed.size] = routed
  # Pad the last axis to a multiple of 128 for SMEM chunk copies in the kernel.
  pad_rows = pl.align_to(phase_rows.shape[-1], 128) - phase_rows.shape[-1]
  pad_counts = pl.align_to(phase_counts.shape[-1], 128) - phase_counts.shape[-1]
  return (
      jnp.pad(phase_rows, ((0, 0), (0, 0), (0, pad_rows))),
      jnp.pad(phase_counts, ((0, 0), (0, pad_counts))),
  )


def _phased_copy_receiver_kernel(
    in_hbm_ref: hijax.TransformedRef,
    sync_ref: arg.PhasedActivationSync[hijax.TransformedRef],
    phase_rows_hbm_ref: hijax.TransformedRef,
    phase_counts_hbm_ref: hijax.TransformedRef,
    out_hbm_ref: hijax.TransformedRef,
) -> None:
  """TC kernel that waits per phase and copies that phase's rows to HBM."""
  sync_spec = sync_ref.spec
  global_batch = in_hbm_ref.shape[0]
  idx_chunk = 128
  counts_len = int(phase_counts_hbm_ref.shape[0])
  row_shape = (1, *(int(d) for d in in_hbm_ref.shape[1:]))

  @functools.partial(
      pl.run_scoped,
      row_vmem_ref=pltpu.VMEM(row_shape, in_hbm_ref.dtype),
      idx_smem_ref=pltpu.SMEM((idx_chunk,), jnp.int32),
      counts_smem_ref=pltpu.SMEM((counts_len,), jnp.int32),
      dma_sem=pltpu.SemaphoreType.DMA(()),
  )
  def _body(row_vmem_ref, idx_smem_ref, counts_smem_ref, dma_sem):
    pltpu.sync_copy(phase_counts_hbm_ref, counts_smem_ref)
    for p in range(sync_spec.num_phases):
      phased_sync_lib.wait_phase(
          in_hbm_ref,
          sync_ref.recv_sems,
          sync_ref.remote_sems,
          p,
          sync_spec=sync_spec,
      )
      count = counts_smem_ref[p]

      @pl.loop(0, pl.cdiv(count, idx_chunk))
      def copy_chunk(c: jax.Array, phase: int = p, total: jax.Array = count):
        base = c * jnp.int32(idx_chunk)
        pltpu.sync_copy(
            phase_rows_hbm_ref.at[phase, pl.ds(base, idx_chunk)],
            idx_smem_ref,
        )

        @pl.loop(0, jnp.minimum(jnp.int32(idx_chunk), total - base))
        def copy_row(i: jax.Array):
          row = jnp.minimum(idx_smem_ref[i], jnp.int32(global_batch - 1))
          pltpu.async_copy(
              in_hbm_ref.at[pl.ds(row, 1)], row_vmem_ref, dma_sem
          ).wait()
          pltpu.async_copy(
              row_vmem_ref, out_hbm_ref.at[pl.ds(row, 1)], dma_sem
          ).wait()


def _phased_delay_receiver_kernel(
    in_hbm_ref: hijax.TransformedRef,
    sync_ref: arg.PhasedActivationSync[hijax.TransformedRef],
    out_hbm_ref: hijax.TransformedRef,
    *,
    work_delay_ns: int,
) -> None:
  """TC kernel that waits per phase and simulates per-phase GMM compute."""
  del out_hbm_ref
  sync_spec = sync_ref.spec
  for p in range(sync_spec.num_phases):
    phased_sync_lib.wait_phase(
        in_hbm_ref,
        sync_ref.recv_sems,
        sync_ref.remote_sems,
        p,
        sync_spec=sync_spec,
    )
    if work_delay_ns > 0:
      pl.delay(work_delay_ns)


def _run_sharded_phased_all2all(
    x_global: jax.Array,
    topk_indices: jax.Array,
    *,
    local_spec: spec_lib.ActivationSpec,
    mesh: jax.sharding.Mesh,
    num_local_experts: int,
    num_phases: int,
) -> jax.Array:
  """Runs phased collect_inputs followed by a standalone TC copy receiver."""
  pspec = jax.sharding.PartitionSpec("ep")
  sharding = jax.sharding.NamedSharding(mesh, pspec)
  phase_rows, phase_counts = _build_phase_row_tables(
      topk_indices,
      ep=mesh.shape["ep"],
      num_local_experts=num_local_experts,
      num_phases=num_phases,
  )
  args = tuple(
      jax.device_put(a, sharding)
      for a in (x_global, topk_indices, phase_rows, phase_counts)
  )

  def _local(x_s, idx_s, rows_s, counts_s):
    dispatched, _, _ = collective_kernel.collect_inputs(
        arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec),
        idx_s,
        ep_axis="ep",
        num_local_experts=num_local_experts,
        plan=plan_lib.InputCollectivePlan(
            mode=plan_lib.InputCollectiveMode.ALL2ALL, num_phases=num_phases
        ),
    )
    assert dispatched.phased_sync is not None
    tc_mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
    out = pl.kernel(
        _phased_copy_receiver_kernel,
        mesh=tc_mesh,
        out_type=pltpu.HBM(
            dispatched.spec.physical_compact_shape, dispatched.spec.dtype
        ),
        name=f"test_phased_copy_receiver_p{num_phases}",
    )(
        pltpu.with_memory_space_constraint(dispatched.data, pltpu.HBM),
        collective_test_lib.make_phased_sync_refs(
            dispatched.phased_sync, tc_mesh
        ),
        pltpu.with_memory_space_constraint(rows_s[0], pltpu.HBM),
        pltpu.with_memory_space_constraint(counts_s[0], pltpu.HBM),
    )
    return out[None]

  compiled = (
      jax.jit(
          jax.shard_map(
              _local,
              mesh=mesh,
              in_specs=(pspec,) * 4,
              out_specs=pspec,
              check_vma=False,
          )
      )
      .lower(*args)
      .compile()
  )
  return jax.block_until_ready(compiled(*args))


class CollectiveAll2AllUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_all2all_supported(self)

  @parameterized.named_parameters(
      ("bf16_ep2_b1_k1", 2, 1, 1, jnp.bfloat16),
      ("bf16_ep2_b5_k8", 2, 5, 8, jnp.bfloat16),
      ("bf16_ep8_b1_k8", 8, 1, 8, jnp.bfloat16),
      ("bf16_ep8_b64_k8", 8, 64, 8, jnp.bfloat16),
      ("bf16_ep4_b257_k3", 4, 257, 3, jnp.bfloat16),
      ("bf16_ep4_b1024_k8", 4, 1024, 8, jnp.bfloat16),
      ("bf16_ep4_b1025_k3", 4, 1025, 3, jnp.bfloat16),
      ("bf16_ep8_b1025_k8", 8, 1025, 8, jnp.bfloat16),
      ("f32_ep2_b5_k8", 2, 5, 8, jnp.float32),
      ("f32_ep8_b64_k1", 8, 64, 1, jnp.float32),
      ("fp8_ep2_b1_k8", 2, 1, 8, jnp.float8_e4m3fn),
      ("fp8_ep4_b64_k8", 4, 64, 8, jnp.float8_e4m3fn),
      ("fp8_ep8_b5_k8", 8, 5, 8, jnp.float8_e4m3fn),
      ("fp8_ep8_b257_k8", 8, 257, 8, jnp.float8_e4m3fn),
      ("bf16_ep4_b513_k4_sub_vreg", 4, 513, 4, jnp.bfloat16, True),
  )
  def test_all2all_bit_exact(
      self,
      ep: int,
      local_batch: int,
      topk: int,
      dtype: jax.typing.DTypeLike,
      sub_vreg: bool = False,
  ):
    helper_util.skip_unless_supported(self, min_devices=ep)
    plan = None
    if sub_vreg:
      tpu_info = extended_tpu_info.get_extended_tpu_info()
      if (sc := tpu_info.sparse_core) is None:
        self.skipTest("ALL2ALL requires SparseCore.")
      # Leave (topk + 2) * num_lanes words after shared-VMEM reserve so
      # rows_per_tile < vec_lanes and multiple tiles run per subcore.
      budget_words = 4096 // sc.num_subcores + (topk + 4) * sc.num_lanes + 1
      plan = plan_lib.InputCollectivePlan(
          mode=plan_lib.InputCollectiveMode.ALL2ALL,
          vmem_usage_fraction=(
              budget_words * tpu_info.word_bytes / sc.vmem_capacity_bytes
          ),
      )
    dim_size, num_local_experts = 1024, 16
    global_batch = ep * local_batch
    local_spec = collective_test_lib.make_local_spec(
        local_batch, dim_size, dtype
    )
    kx, ki = jax.random.split(jax.random.key(23))
    x_global = collective_test_lib.make_global_compact(
        kx, ep=ep, local_spec=local_spec
    )
    topk_indices = jax.random.randint(
        ki, (global_batch, topk), 0, ep * num_local_experts, dtype=jnp.int32
    )

    per_shard, out_spec = _run_sharded_all2all(
        x_global,
        topk_indices,
        local_spec=local_spec,
        mesh=collective_test_lib.make_ep_mesh(ep),
        num_local_experts=num_local_experts,
        plan=plan,
    )

    self.assertEqual(out_spec.row_size, global_batch)
    self.assertEqual(out_spec.col_size, dim_size)
    collective_test_lib.assert_routed_rows_bit_exact(
        per_shard, x_global, topk_indices, num_local_experts=num_local_experts
    )

  def test_all_gather_equivalent(self):
    helper_util.skip_unless_supported(self, min_devices=2)
    ep = min(8, jax.device_count())
    local_batch, dim_size, num_local_experts = 16, 1024, 1
    global_batch = ep * local_batch
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    x_global = collective_test_lib.make_global_compact(
        jax.random.key(0), ep=ep, local_spec=local_spec
    )
    topk_indices = jnp.broadcast_to(
        jnp.arange(ep, dtype=jnp.int32), (global_batch, ep)
    )

    actual, out_spec = _run_sharded_all2all(
        x_global,
        topk_indices,
        local_spec=local_spec,
        mesh=collective_test_lib.make_ep_mesh(ep),
        num_local_experts=num_local_experts,
    )

    self.assertEqual(out_spec.row_size, global_batch)
    self.assertEqual(out_spec.col_size, dim_size)
    helper_assert.assert_bit_exact(
        actual, np.broadcast_to(np.asarray(x_global), (ep, *x_global.shape))
    )

  @parameterized.named_parameters(
      ("single_expert", 8, 16, 1),
      ("skewed_random", 4, 96, 16),
  )
  def test_single_target_shard_repeated(
      self, max_ep: int, local_batch: int, num_local_experts: int
  ):
    helper_util.skip_unless_supported(self, min_devices=min(max_ep, 2))
    ep = min(max_ep, jax.device_count())
    dim_size, topk = 1024, 8
    target_shard = min(2, ep - 1)
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    kx, ki = jax.random.split(jax.random.key(31))
    x_global = collective_test_lib.make_global_compact(
        kx, ep=ep, local_spec=local_spec
    )
    lo = target_shard * num_local_experts
    topk_indices = jax.random.randint(
        ki,
        (ep * local_batch, topk),
        lo,
        lo + num_local_experts,
        dtype=jnp.int32,
    )
    mesh = collective_test_lib.make_ep_mesh(ep)

    for _ in range(2):
      per_shard, _ = _run_sharded_all2all(
          x_global,
          topk_indices,
          local_spec=local_spec,
          mesh=mesh,
          num_local_experts=num_local_experts,
      )
      helper_assert.assert_bit_exact(
          np.asarray(per_shard)[target_shard], x_global
      )

  def test_skips_padded_sentinel_tokens(self):
    helper_util.skip_unless_supported(self, min_devices=2)
    ep = min(4, jax.device_count())
    local_batch, dim_size, topk, num_local_experts = 32, 1024, 4, 8
    global_batch = ep * local_batch
    global_num_experts = ep * num_local_experts
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    kx, ki, km = jax.random.split(jax.random.key(43), 3)
    x_global = collective_test_lib.make_global_compact(
        kx, ep=ep, local_spec=local_spec
    )
    topk_indices = jax.random.randint(
        ki, (global_batch, topk), 0, global_num_experts, dtype=jnp.int32
    )
    # Mix partially-padded slots and fully-padded rows using the sentinel
    # index global_num_experts emitted by modular.py when topk_weights is 0.
    pad_mask = jax.random.bernoulli(km, 0.3, shape=(global_batch, topk))
    pad_mask = pad_mask.at[::5].set(True)
    topk_indices = jnp.where(pad_mask, global_num_experts, topk_indices)

    per_shard, _ = _run_sharded_all2all(
        x_global,
        topk_indices,
        local_spec=local_spec,
        mesh=collective_test_lib.make_ep_mesh(ep),
        num_local_experts=num_local_experts,
    )
    collective_test_lib.assert_routed_rows_bit_exact(
        per_shard, x_global, topk_indices, num_local_experts=num_local_experts
    )


class PhasedAll2AllTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_all2all_supported(self)

  @parameterized.named_parameters(
      ("p1_bf16_b17", 1, jnp.bfloat16, 17, 1024, 6),
      ("p2_bf16_b64", 2, jnp.bfloat16, 64, 1024, 6),
      ("p4_bf16_b17", 4, jnp.bfloat16, 17, 1024, 6),
      ("p4_e5_bf16_b64", 4, jnp.bfloat16, 64, 1024, 6, 5),
      ("p1_fp8_b64", 1, jnp.float8_e4m3fn, 64, 1024, 6),
      ("p2_fp8_b17", 2, jnp.float8_e4m3fn, 17, 1024, 6),
      ("p4_fp8_b64", 4, jnp.float8_e4m3fn, 64, 1024, 6),
      ("p8_bf16_hbm_tiled", 8, jnp.bfloat16, 98304, 128, 4),
  )
  def test_phased_standalone_receiver_bit_exact(
      self,
      num_phases: int,
      dtype: jax.typing.DTypeLike,
      local_batch: int,
      dim_size: int,
      topk: int,
      num_local_experts: int = 8,
  ):
    helper_util.skip_unless_supported(self, min_devices=2)
    ep = min(4, jax.device_count())
    local_spec = collective_test_lib.make_local_spec(
        local_batch, dim_size, dtype
    )
    kx, ki = jax.random.split(jax.random.key(61))
    x_global = collective_test_lib.make_global_compact(
        kx, ep=ep, local_spec=local_spec
    )
    topk_indices = jax.random.randint(
        ki, (ep * local_batch, topk), 0, ep * num_local_experts, dtype=jnp.int32
    )

    per_shard = _run_sharded_phased_all2all(
        x_global,
        topk_indices,
        local_spec=local_spec,
        mesh=collective_test_lib.make_ep_mesh(ep),
        num_local_experts=num_local_experts,
        num_phases=num_phases,
    )
    collective_test_lib.assert_routed_rows_bit_exact(
        per_shard, x_global, topk_indices, num_local_experts=num_local_experts
    )

  @parameterized.named_parameters(
      ("empty_phase_0", (4, 5)),
      ("empty_last_phase", (0, 1)),
      ("empty_middle_phase", (0, 5)),
  )
  def test_phased_empty_phases_leave_semaphores_clean(
      self, active_local_experts: tuple[int, ...]
  ):
    helper_util.skip_unless_supported(self, min_devices=2)
    ep = min(4, jax.device_count())
    local_batch, dim_size, num_local_experts, num_phases = 24, 1024, 6, 3
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    x_global = collective_test_lib.make_global_compact(
        jax.random.key(67), ep=ep, local_spec=local_spec
    )
    target_shard = min(1, ep - 1)
    active = np.asarray(active_local_experts, dtype=np.int32)
    topk_indices = jnp.asarray(
        np.broadcast_to(
            target_shard * num_local_experts + active[None, :],
            (ep * local_batch, len(active_local_experts)),
        )
    )
    mesh = collective_test_lib.make_ep_mesh(ep)

    for _ in range(2):
      per_shard = _run_sharded_phased_all2all(
          x_global,
          topk_indices,
          local_spec=local_spec,
          mesh=mesh,
          num_local_experts=num_local_experts,
          num_phases=num_phases,
      )
      helper_assert.assert_bit_exact(
          np.asarray(per_shard)[target_shard], x_global
      )

  def test_phased_overlap_timing(self):
    # Require 4 devices for cross-chip transfer.
    helper_util.skip_unless_supported(self, min_devices=4)
    ep = min(4, jax.device_count())
    local_batch, dim_size, num_local_experts, num_reps = 2048, 8192, 4, 16
    mesh = collective_test_lib.make_ep_mesh(ep)
    pspec = jax.sharding.PartitionSpec("ep")
    sharding = jax.sharding.NamedSharding(mesh, pspec)
    local_spec = collective_test_lib.make_local_spec(local_batch, dim_size)
    x_sharded = jax.device_put(
        collective_test_lib.make_global_compact(
            jax.random.key(71), ep=ep, local_spec=local_spec
        ),
        sharding,
    )
    phase_expert = np.where(
        np.arange(local_batch, dtype=np.int32) % 2 == 0, 0, 2
    )
    peer_offsets = np.arange(ep, dtype=np.int32) * num_local_experts
    local_topk = phase_expert[:, None] + peer_offsets[None, :]
    topk_sharded = jax.device_put(
        jnp.asarray(np.tile(local_topk, (ep, 1))), sharding
    )

    def _compile_runner(num_phases: int, work_delay_ns: int):
      def _local(x_s: jax.Array, idx_s: jax.Array) -> jax.Array:
        x_wrap = arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec)

        def _step(_, carry):
          dispatched, _, _ = collective_kernel.collect_inputs(
              x_wrap,
              idx_s,
              ep_axis="ep",
              num_local_experts=num_local_experts,
              plan=plan_lib.InputCollectivePlan(
                  mode=plan_lib.InputCollectiveMode.ALL2ALL,
                  num_phases=num_phases,
              ),
          )
          assert dispatched.phased_sync is not None
          tc_mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
          done = pl.kernel(
              functools.partial(
                  _phased_delay_receiver_kernel, work_delay_ns=work_delay_ns
              ),
              mesh=tc_mesh,
              out_type=pltpu.HBM((1,), jnp.int32),
              name=f"test_phased_delay_receiver_p{num_phases}",
          )(
              pltpu.with_memory_space_constraint(dispatched.data, pltpu.HBM),
              collective_test_lib.make_phased_sync_refs(
                  dispatched.phased_sync, tc_mesh
              ),
          )
          return carry + done

        return jax.lax.fori_loop(
            0, num_reps, _step, jnp.zeros((1,), dtype=jnp.int32)
        )

      return (
          jax.jit(
              jax.shard_map(
                  _local,
                  mesh=mesh,
                  in_specs=(pspec, pspec),
                  out_specs=pspec,
                  check_vma=False,
              )
          )
          .lower(x_sharded, topk_sharded)
          .compile()
      )

    def _measure_iter_ns(compiled, num_evals: int = 5) -> float:
      jax.block_until_ready(compiled(x_sharded, topk_sharded))
      times = []
      for _ in range(num_evals):
        t0 = time.perf_counter_ns()
        jax.block_until_ready(compiled(x_sharded, topk_sharded))
        times.append((time.perf_counter_ns() - t0) / num_reps)
      return float(np.median(times))

    base_ns = _measure_iter_ns(_compile_runner(num_phases=1, work_delay_ns=0))
    total_work_ns = max(int(base_ns), 200_000)
    one_phase_ns = _measure_iter_ns(
        _compile_runner(num_phases=1, work_delay_ns=total_work_ns)
    )
    two_phase_ns = _measure_iter_ns(
        _compile_runner(num_phases=2, work_delay_ns=total_work_ns // 2)
    )
    overlap_saved_ns = one_phase_ns - two_phase_ns
    logging.info(
        "Phased overlap timing (ep=%d, batch=%d, dim=%d): base=%.3f ms,"
        " work=%.3f ms, 1-phase=%.3f ms, 2-phase=%.3f ms, saved=%.3f ms",
        ep,
        ep * local_batch,
        dim_size,
        base_ns / 1e6,
        total_work_ns / 1e6,
        one_phase_ns / 1e6,
        two_phase_ns / 1e6,
        overlap_saved_ns / 1e6,
    )
    expected_overlap_ns = 0.5 * min(base_ns, float(total_work_ns))
    self.assertGreater(
        overlap_saved_ns,
        0.4 * expected_overlap_ns,
        msg=(
            "2-phase receiver did not overlap phase-0 compute with phase-1"
            f" transfer: base={base_ns / 1e6:.3f}ms,"
            f" 1-phase={one_phase_ns / 1e6:.3f}ms,"
            f" 2-phase={two_phase_ns / 1e6:.3f}ms,"
            f" saved={overlap_saved_ns / 1e6:.3f}ms"
        ),
    )


if __name__ == "__main__":
  absltest.main()
