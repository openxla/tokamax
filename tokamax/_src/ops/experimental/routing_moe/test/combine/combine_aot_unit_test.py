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
"""Ahead-of-time compile tests for output_reduce_unpack.

The tests compile for a compile-only TPU topology, so they run on CPU. They
also check the planner's VMEM estimate against what the compiler allocates.
Reference: https://docs.jax.dev/en/latest/aot.html
"""

import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
from jax.extend import core as jax_core
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import config
from tokamax._src.ops.experimental.routing_moe.combine import kernel
from tokamax._src.ops.experimental.routing_moe.combine import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.combine import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()

_BF16_FORMAT = out_format.ResolvedActivationFormat(
    dtype=jnp.bfloat16.dtype, quant=None
)
_FP8_FORMAT = out_format.ResolvedActivationFormat(
    dtype=jnp.float8_e4m3fn.dtype,
    quant=out_format.ResolvedLaneStrided(block_col_size=out_format.tile_size),
)
# NOTE: Empirically chosen value based on tracing and compilation overhead.
# Runtime performance implications have not been considered.
_MAX_JAXPR_EQNS = 60_000
# Allowed error of the planner's VMEM estimate against the measured usage.
_MAX_VMEM_UNDERESTIMATE = 0.10
_MAX_VMEM_OVERESTIMATE = 0.10


def _count_jaxpr_eqns(jaxpr: jax_core.Jaxpr) -> int:
  """Counts equations recursively across nested Jaxprs."""
  return len(jaxpr.eqns) + sum(
      _count_jaxpr_eqns(sub) for sub in jax_core.subjaxprs(jaxpr)
  )


def _make_rows(
    rows: int,
    cols: int,
    topk: int,
    act_format: out_format.ResolvedActivationFormat,
) -> arg.ActivationWrapper[Any]:
  """Returns shape-only compact rows, as produced by routing_gmm."""
  dtype = act_format.dtype
  quant = out_format.to_quant_spec(act_format.quant, tile_col_size=cols)
  act_spec = spec.ActivationSpec(rows * topk, cols, dtype, quant)
  data = jax.ShapeDtypeStruct(act_spec.physical_compact_shape, dtype)
  return arg.ActivationWrapper(data, scale=None, spec=act_spec)


def _resolve_config(
    rows: spec.ActivationSpec,
    *,
    num_tokens: int,
    topk: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    weights_dtype: jax.typing.DTypeLike = jnp.float32,
    num_local_experts: int | None = None,
    plan: plan_lib.OutputReducePlan | None = None,
) -> config.Config:
  """Resolves the `Config` that `output_reduce_unpack` compiles for `plan`."""
  reduce_spec = spec_lib.OutputReduceSpec(
      rows=rows,
      num_tokens=num_tokens,
      topk=topk,
      weights_dtype=jnp.dtype(weights_dtype),
      out_dtype=jnp.dtype(jnp.bfloat16),
      num_local_experts=num_local_experts,
  )
  resolved_plan = plan_lib.ResolvedOutputReducePlan.create(
      plan, spec=reduce_spec, tpu_info=tpu_info
  )
  return config.Config.create(
      spec=reduce_spec, plan=resolved_plan, tpu_info=tpu_info
  )


@jax.jit(static_argnames=("mesh", "num_local_experts", "plan"))
def called_with_shard_map(
    data: Any,
    weight: Any,
    topk_indices: Any = None,
    group_offset: Any = None,
    num_local_experts: int | None = None,
    *,
    mesh: sharding.Mesh,
    plan: plan_lib.OutputReducePlan | None = None,
) -> jax.Array:
  replicated = sharding.PartitionSpec()

  return jax.shard_map(
      functools.partial(
          kernel.output_reduce_unpack,
          num_local_experts=num_local_experts,
          plan=plan,
      ),
      in_specs=(
          jax.tree.map(lambda _: replicated, data),
          replicated,
          replicated,
          replicated,
      ),
      out_specs=(replicated),
      mesh=mesh,
      check_vma=False,
  )(data, weight, topk_indices, group_offset)


class OutputReduceAotTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  def _make_mesh(self, topology_name: str) -> sharding.Mesh:
    """Returns a mesh over the devices of a compile-only TPU topology."""
    try:
      topo = topologies.get_topology_desc(topology_name, platform="tpu")
    except jax.errors.JaxRuntimeError as e:
      if "Invalid TPU external name" not in str(e):
        raise
      # The open-source TPU runtime does not know every chip.
      self.skipTest(f"{topology_name} is not supported by this TPU runtime.")
    return sharding.Mesh(
        mesh_utils.create_device_mesh((len(topo.devices),), topo.devices),
        ("x",),
        (sharding.AxisType.Auto,),
    )

  def _compile_and_check_vmem(
      self,
      rows: int,
      cols: int,
      topk: int,
      act_format: out_format.ResolvedActivationFormat,
      topology_name: str,
      plan: plan_lib.OutputReducePlan | None = None,
  ) -> None:
    """Compiles the dense kernel and checks the planner's VMEM estimate."""
    mesh = self._make_mesh(topology_name)
    data = _make_rows(rows, cols, topk, act_format)
    weight = jax.ShapeDtypeStruct((rows, topk), jnp.float32)

    with jax.set_mesh(mesh):
      cfg = _resolve_config(
          data.spec,
          num_tokens=rows,
          topk=topk,
          tpu_info=extended_tpu_info.get_extended_tpu_info(),
          plan=plan,
      )
      # The compile raises RESOURCE_EXHAUSTED if the planned batching does not
      # fit in VMEM.
      compiled = (
          jax.jit(
              functools.partial(called_with_shard_map, mesh=mesh, plan=plan)
          )
          .lower(data, weight)
          .compile()
      )

    helper_hlo.skip_unless_supported(self)
    vmem_bytes_tuple = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(vmem_bytes_tuple, 1)
    hlo_name, measured_bytes = vmem_bytes_tuple[0]
    self.assertStartsWith(hlo_name, cfg.kernel_name)
    estimated_bytes = cfg.vmem_allocation
    self.assertBetween(
        estimated_bytes,
        measured_bytes * (1 - _MAX_VMEM_UNDERESTIMATE),
        measured_bytes * (1 + _MAX_VMEM_OVERESTIMATE),
        msg=f"{cfg.kernel_name}: est={estimated_bytes} meas={measured_bytes}",
    )
    # The planner leaves headroom below the limit for the bytes it does not
    # count; the measured usage must stay within the limit itself.
    self.assertLessEqual(measured_bytes, cfg.plan.vmem_limit_bytes)

  @parameterized.product(
      rows=[16, 128],
      cols=[4096, 4224],
      topk=[10],
      act_format=[_BF16_FORMAT, _FP8_FORMAT],
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_dense_cases(
      self,
      rows: int,
      cols: int,
      topk: int,
      act_format: out_format.ResolvedActivationFormat,
      topology_name: str,
  ):
    self._compile_and_check_vmem(rows, cols, topk, act_format, topology_name)

  @parameterized.product(
      cols=[4096, 4224],
      act_format=[_BF16_FORMAT, _FP8_FORMAT],
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_float32_acc_dtype(
      self,
      cols: int,
      act_format: out_format.ResolvedActivationFormat,
      topology_name: str,
  ):
    self._compile_and_check_vmem(
        128,
        cols,
        10,
        act_format,
        topology_name,
        plan=plan_lib.OutputReducePlan(acc_dtype=jnp.float32),
    )

  @parameterized.product(
      cols=[2048, 4096],
      block_col_size=[512, 1024],
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_sub_row_lane_strided(
      self,
      cols: int,
      block_col_size: int,
      topology_name: str,
  ):
    act_format = out_format.ResolvedActivationFormat(
        dtype=jnp.float8_e4m3fn.dtype,
        quant=out_format.ResolvedLaneStrided(block_col_size=block_col_size),
    )
    self._compile_and_check_vmem(128, cols, 10, act_format, topology_name)

  @parameterized.product(
      rows=[2, 128],
      cols=[4096],
      topk=[10],
      num_local_experts=[64],
      act_format=[_BF16_FORMAT, _FP8_FORMAT],
      weight_dtype=[jnp.bfloat16, jnp.float32],
      smem_weights=[True, False],
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_ragged_cases(
      self,
      rows: int,
      cols: int,
      topk: int,
      num_local_experts: int,
      act_format: out_format.ResolvedActivationFormat,
      weight_dtype: jnp.dtype,
      smem_weights: bool,
      topology_name: str,
  ):
    mesh = self._make_mesh(topology_name)
    data = _make_rows(rows, cols, topk, act_format)
    weight = jax.ShapeDtypeStruct((rows, topk), weight_dtype)
    topk_indices = jax.ShapeDtypeStruct((rows, topk), jnp.int32)
    group_offset = jax.ShapeDtypeStruct((1,), jnp.int32)

    jax.jit(
        functools.partial(
            called_with_shard_map,
            mesh=mesh,
            num_local_experts=num_local_experts,
            plan=plan_lib.OutputReducePlan(smem_weights=smem_weights),
        )
    ).lower(data, weight, topk_indices, group_offset).compile()

  @parameterized.product(
      weight_dtype=[jnp.bfloat16, jnp.float32, jnp.float16],
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_smem_weights_dtype_handling(
      self,
      weight_dtype: jnp.dtype,
      topology_name: str,
  ):
    mesh = self._make_mesh(topology_name)
    rows, cols, topk = 16, 4096, 10
    data = _make_rows(rows, cols, topk, _BF16_FORMAT)
    weight = jax.ShapeDtypeStruct((rows, topk), weight_dtype)

    compiled = (
        jax.jit(
            functools.partial(
                called_with_shard_map,
                mesh=mesh,
                plan=plan_lib.OutputReducePlan(smem_weights=True),
            )
        )
        .lower(data, weight)
        .compile()
    )
    helper_hlo.skip_unless_supported(self)
    has_convert = any(
        inst.opcode.name == "kConvert"
        for inst, _ in helper_hlo.instructions(helper_hlo.hlo_modules(compiled))
    )
    self.assertEqual(has_convert, weight_dtype == jnp.float16)

  @parameterized.product(
      topology_name=["tpu7x=1x1x1", "tpu8t=1x1x1"],
  )
  def test_aot_invalid_dtype_raises_error(self, topology_name: str):
    mesh = self._make_mesh(topology_name)
    rows, cols, topk, num_local_experts = 128, 4096, 16, 16
    data = _make_rows(rows, cols, topk, _BF16_FORMAT)
    weight = jax.ShapeDtypeStruct((rows, topk), jnp.float32)
    topk_indices = jax.ShapeDtypeStruct((rows, topk), jnp.float32)
    group_offset = jax.ShapeDtypeStruct((1,), jnp.int32)

    with self.assertRaisesRegex(
        ValueError, expected_regex="topk_indices.dtype must be int32"
    ):
      jax.jit(
          functools.partial(
              called_with_shard_map,
              mesh=mesh,
              num_local_experts=num_local_experts,
          )
      ).lower(data, weight, topk_indices, group_offset).compile()

  @parameterized.named_parameters(
      dict(
          testcase_name="large_hidden_size_tpu7x_bf16",
          rows=128,
          cols=16384,
          topk=4,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="large_hidden_size_tpu7x_fp8",
          rows=128,
          cols=16384,
          topk=8,
          act_format=_FP8_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="large_topk_tpu7x_bf16",
          rows=128,
          cols=4096,
          topk=19,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="spill_induced_tpu7x_bf16",
          rows=128,
          cols=8192,
          topk=9,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="batch_cliff_non_pow2_rows_tpu7x_bf16",
          rows=200,
          cols=8192,
          topk=10,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="min_batch_large_hidden_tpu7x_bf16",
          rows=144,
          cols=32768,
          topk=20,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="single_topk_large_hidden_tpu7x_bf16",
          rows=128,
          cols=40960,
          topk=1,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="large_hidden_size_tpu8t_bf16",
          rows=128,
          cols=16384,
          topk=16,
          act_format=_BF16_FORMAT,
          topology_name="tpu8t=1x1x1",
      ),
      dict(
          testcase_name="large_hidden_size_tpu8t_fp8",
          rows=128,
          cols=32768,
          topk=18,
          act_format=_FP8_FORMAT,
          topology_name="tpu8t=1x1x1",
      ),
  )
  def test_aot_shapes_over_default_batching_fit_vmem(
      self,
      rows: int,
      cols: int,
      topk: int,
      act_format: out_format.ResolvedActivationFormat,
      topology_name: str,
  ):
    # These shapes overflow VMEM with the default 128-token batch and 3 input
    # buffers, so the planner has to pick a smaller batching for them.
    self._compile_and_check_vmem(rows, cols, topk, act_format, topology_name)

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_non_multiple_of_128",
          cols=64,
          dtype=jnp.bfloat16,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="fp8_non_multiple_of_128",
          cols=192,
          dtype=jnp.float8_e4m3fn,
          topology_name="tpu7x=1x1x1",
      ),
  )
  def test_aot_issue_unaligned_cols_raises_error(
      self,
      cols: int,
      dtype: jax.typing.DTypeLike,
      topology_name: str,
  ):
    mesh = self._make_mesh(topology_name)
    rows, topk = 128, 10
    dtype = jnp.dtype(dtype)
    packing = 4 // dtype.itemsize
    act_spec = spec.ActivationSpec(rows * topk, cols, dtype, quant=None)
    data = arg.ActivationWrapper(
        jax.ShapeDtypeStruct((rows * topk, 1, packing, 128), dtype),
        scale=None,
        spec=act_spec,
    )
    weight = jax.ShapeDtypeStruct((rows, topk), jnp.float32)

    with self.assertRaisesRegex(
        AssertionError,
        expected_regex=r"must be a multiple of lanes",
    ):
      jax.jit(functools.partial(called_with_shard_map, mesh=mesh)).lower(
          data, weight
      ).compile()

  @parameterized.named_parameters(
      dict(
          testcase_name="large_topk_bf16",
          rows=128,
          cols=512,
          topk=64,
          act_format=_BF16_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="large_topk_fp8",
          rows=128,
          cols=512,
          topk=32,
          act_format=_FP8_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
      dict(
          testcase_name="small_batch_large_topk_fp8",
          rows=16,
          cols=512,
          topk=256,
          act_format=_FP8_FORMAT,
          topology_name="tpu7x=1x1x1",
      ),
  )
  def test_aot_issue_excessive_jaxpr_eqns(
      self,
      rows: int,
      cols: int,
      topk: int,
      act_format: out_format.ResolvedActivationFormat,
      topology_name: str,
  ):
    mesh = self._make_mesh(topology_name)
    data = _make_rows(rows, cols, topk, act_format)
    weight = jax.ShapeDtypeStruct((rows, topk), jnp.float32)

    closed_jaxpr = jax.make_jaxpr(
        functools.partial(called_with_shard_map, mesh=mesh)
    )(data, weight)
    num_eqns = _count_jaxpr_eqns(closed_jaxpr.jaxpr)
    # This assertion tracks the unrolled IR size regression. Replace it with
    # assertLess once the kernel loops over tokens or caps topk.
    self.assertGreater(num_eqns, _MAX_JAXPR_EQNS)


if __name__ == "__main__":
  absltest.main()
