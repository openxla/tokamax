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
"""CPU-only AOT compilation and policy tests for `small_collectives`."""

import dataclasses
import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import small_collectives
from tokamax._src.ops.experimental.routing_moe.collective.small_output import config as small_config
from tokamax._src.ops.experimental.routing_moe.collective.small_output import plan as small_plan
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


@dataclasses.dataclass(frozen=True)
class _MeshSpec:
  topology_name: str
  axis_name: tuple[str, ...]
  mesh_shape: tuple[int, ...]
  collective_axes: tuple[str, ...] | None = None

  @property
  def axes(self) -> tuple[str, ...]:
    return (
        self.axis_name
        if self.collective_axes is None
        else self.collective_axes
    )


def _make_aot_mesh(mesh_spec: _MeshSpec) -> sharding.Mesh:
  topo = topologies.get_topology_desc(mesh_spec.topology_name, platform="tpu")
  return sharding.Mesh(
      mesh_utils.create_device_mesh(mesh_spec.mesh_shape, topo.devices),
      mesh_spec.axis_name,
      (sharding.AxisType.Auto,) * len(mesh_spec.axis_name),
  )


class SmallCollectivesAotUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  @parameterized.product(
      form=["oneshot_xor", "hier_halves", "twoshot", "hier_2stage"],
      rows=[1, 8, 24, 64],
      mesh_spec=[
          _MeshSpec("tpu7x=2x2x1", ("ep",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("ep", "tp"), (4, 2)),
      ],
  )
  def test_all_reduce_forms_compile_aot(
      self, form: str, rows: int, mesh_spec: _MeshSpec
  ):
    mesh = _make_aot_mesh(mesh_spec)
    x = jax.ShapeDtypeStruct(
        (rows, 2048),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    )
    fn = jax.jit(
        jax.shard_map(
            functools.partial(
                small_collectives.small_all_reduce,
                axis_name=mesh_spec.axes,
                form=form,
            ),
            mesh=mesh,
            in_specs=sharding.PartitionSpec(),
            out_specs=sharding.PartitionSpec(),
            check_vma=False,
        )
    )
    hlo_text = fn.lower(x).compile().as_text()
    assert hlo_text is not None
    expected_padded = ((rows + 7) // 8) * 8
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn(f"small_all_reduce_{form}_r{expected_padded}", hlo_text)

  @parameterized.product(
      form=["flat", "hier"],
      local_rows=[1, 4, 8, 64],
      mesh_spec=[
          _MeshSpec("tpu7x=2x2x1", ("ep",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("ep", "tp"), (4, 2)),
      ],
  )
  def test_reduce_scatter_forms_compile_aot(
      self, form: str, local_rows: int, mesh_spec: _MeshSpec
  ):
    mesh = _make_aot_mesh(mesh_spec)
    n = math.prod(mesh_spec.mesh_shape)
    x = jax.ShapeDtypeStruct(
        (n * local_rows, 2048),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    )
    fn = jax.jit(
        jax.shard_map(
            functools.partial(
                small_collectives.small_reduce_scatter,
                axis_name=mesh_spec.axes,
                form=form,
            ),
            mesh=mesh,
            in_specs=sharding.PartitionSpec(),
            out_specs=sharding.PartitionSpec(mesh_spec.axes),
            check_vma=False,
        )
    )
    hlo_text = fn.lower(x).compile().as_text()
    assert hlo_text is not None
    expected_padded = ((local_rows + 7) // 8) * 8
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn(f"small_reduce_scatter_{form}_r{expected_padded}", hlo_text)

  @parameterized.product(
      form=["flat", "hier"],
      local_rows=[1, 4, 8, 9, 32],
      mesh_spec=[
          _MeshSpec("tpu7x=2x2x1", ("ep",), (8,)),
          _MeshSpec("tpu7x=2x2x1", ("ep", "tp"), (4, 2)),
      ],
  )
  def test_all_gather_forms_compile_aot(
      self, form: str, local_rows: int, mesh_spec: _MeshSpec
  ):
    mesh = _make_aot_mesh(mesh_spec)
    n = math.prod(mesh_spec.mesh_shape)
    x = jax.ShapeDtypeStruct(
        (n * local_rows, 2048),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(
            mesh, sharding.PartitionSpec(mesh_spec.axes)
        ),
    )
    fn = jax.jit(
        jax.shard_map(
            functools.partial(
                small_collectives.small_all_gather,
                axis_name=mesh_spec.axes,
                form=form,
            ),
            mesh=mesh,
            in_specs=sharding.PartitionSpec(mesh_spec.axes),
            out_specs=sharding.PartitionSpec(),
            check_vma=False,
        )
    )
    hlo_text = fn.lower(x).compile().as_text()
    assert hlo_text is not None
    expected_padded = ((local_rows + 7) // 8) * 8
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn(f"small_all_gather_{form}_r{expected_padded}", hlo_text)

  def test_submesh_compiles_with_orthogonal_axis(self):
    mesh_spec = _MeshSpec("tpu7x=2x2x1", ("dp", "ep"), (2, 4), ("ep",))
    mesh = _make_aot_mesh(mesh_spec)
    x = jax.ShapeDtypeStruct(
        (2 * 32, 2048),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(mesh, sharding.PartitionSpec("dp")),
    )
    fn = jax.jit(
        jax.shard_map(
            functools.partial(
                small_collectives.small_reduce_scatter,
                axis_name=("ep",),
            ),
            mesh=mesh,
            in_specs=sharding.PartitionSpec("dp"),
            out_specs=sharding.PartitionSpec(("dp", "ep")),
            check_vma=False,
        )
    )
    hlo_text = fn.lower(x).compile().as_text()
    assert hlo_text is not None
    self.assertIn("small_reduce_scatter_flat_", hlo_text)

  @parameterized.named_parameters(
      dict(
          testcase_name="v7x_small_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=64,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_2mib_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=512,
          hidden=2048,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_above_2mib_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=520,
          hidden=2048,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_4mib_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=512,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n8_oneshot_unaligned_hidden_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=128,
          hidden=128,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n8_above_oneshot_unaligned_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=136,
          hidden=128,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n8_hier_halves_unaligned_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=384,
          hidden=256,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n8_above_hier_halves_unaligned_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=392,
          hidden=256,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n4_1mib_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=128,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n4_above_1mib_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=136,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n4_small_unaligned_hidden_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=16,
          hidden=256,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n4_above_oneshot_unaligned_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=256,
          hidden=256,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n2_2mib_ar_uses_pallas",
          op="all_reduce",
          topology="tpu7x=1x1x1",
          mesh_shape=(2,),
          rows=256,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n2_above_2mib_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=1x1x1",
          mesh_shape=(2,),
          rows=264,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v6e_ar_falls_back_to_xla",
          op="all_reduce",
          topology="v6e=2x2",
          mesh_shape=(4,),
          rows=64,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="f32_ar_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=16,
          hidden=4096,
          dtype=jnp.float32,
          expect_pallas=False,
      ),
      dict(
          testcase_name="unaligned_hidden_falls_back_to_xla",
          op="all_reduce",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=16,
          hidden=192,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_small_rs_uses_pallas",
          op="reduce_scatter",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=64,
          hidden=6144,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_256k_rs_uses_pallas",
          op="reduce_scatter",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=512,
          hidden=2048,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_512k_rs_falls_back_to_xla",
          op="reduce_scatter",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=512,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n4_256k_rs_uses_pallas",
          op="reduce_scatter",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=128,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n4_above_256k_rs_falls_back_to_xla",
          op="reduce_scatter",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=160,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n2_768k_rs_uses_pallas",
          op="reduce_scatter",
          topology="tpu7x=1x1x1",
          mesh_shape=(2,),
          rows=192,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
      ),
      dict(
          testcase_name="v7x_n2_above_768k_rs_falls_back_to_xla",
          op="reduce_scatter",
          topology="tpu7x=1x1x1",
          mesh_shape=(2,),
          rows=208,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_small_ag_uses_pallas",
          op="all_gather",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=8,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
          expected_kernel="small_all_gather_hier_r8",
      ),
      dict(
          testcase_name="v7x_192k_ag_uses_pallas",
          op="all_gather",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=192,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=True,
          expected_kernel="small_all_gather_hier_r24",
      ),
      dict(
          testcase_name="v7x_256k_ag_falls_back_to_xla",
          op="all_gather",
          topology="tpu7x=2x2x1",
          mesh_shape=(8,),
          rows=256,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n4_ag_falls_back_to_xla",
          op="all_gather",
          topology="tpu7x=2x2x1",
          mesh_shape=(2, 4),
          rows=32,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
      dict(
          testcase_name="v7x_n2_ag_falls_back_to_xla",
          op="all_gather",
          topology="tpu7x=1x1x1",
          mesh_shape=(2,),
          rows=16,
          hidden=4096,
          dtype=jnp.bfloat16,
          expect_pallas=False,
      ),
  )
  def test_output_collective_dispatch_policy_aot(
      self,
      *,
      op: str,
      topology: str,
      mesh_shape: tuple[int, ...],
      rows: int,
      hidden: int,
      dtype: jax.typing.DTypeLike,
      expect_pallas: bool,
      expected_kernel: str | None = None,
  ):
    axis_name = ("ep",) if len(mesh_shape) == 1 else ("dp", "ep")
    mesh_spec = _MeshSpec(topology, axis_name, mesh_shape, ("ep",))
    mesh = _make_aot_mesh(mesh_spec)
    tpu_info = extended_tpu_info.get_extended_tpu_info(mesh=mesh)

    if op == "all_reduce":
      in_pspec = out_pspec = sharding.PartitionSpec()
      body = functools.partial(
          small_collectives.output_all_reduce,
          axis_name=("ep",),
          tpu_info=tpu_info,
      )
      xla_token = "all-reduce("
    elif op == "reduce_scatter":
      in_pspec = sharding.PartitionSpec()
      out_pspec = sharding.PartitionSpec("ep")
      body = functools.partial(
          small_collectives.output_reduce_scatter,
          axis_name=("ep",),
          tpu_info=tpu_info,
      )
      xla_token = "reduce-scatter("
    else:
      in_pspec = sharding.PartitionSpec("ep")
      out_pspec = sharding.PartitionSpec()
      body = functools.partial(
          small_collectives.output_all_gather,
          axis_name=("ep",),
          tpu_info=tpu_info,
      )
      xla_token = "all-gather("

    x = jax.ShapeDtypeStruct(
        (rows, hidden),
        dtype,
        sharding=sharding.NamedSharding(mesh, in_pspec),
    )
    lowered = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=in_pspec,
            out_specs=out_pspec,
            check_vma=False,
        )
    ).lower(x)
    hlo_text = (
        lowered.compile().as_text()
        if expected_kernel is not None
        else lowered.as_text("hlo")
    )
    assert hlo_text is not None
    if expect_pallas:
      self.assertIn("tpu_custom_call", hlo_text)
      self.assertNotIn(xla_token, hlo_text)
      if expected_kernel is not None:
        self.assertIn(expected_kernel, hlo_text)
    else:
      self.assertNotIn("tpu_custom_call", hlo_text)
      self.assertIn(xla_token, hlo_text)

  def test_dispatch_form_selection(self):
    self.assertEqual(
        small_config.dispatch_all_reduce_form(64, 3072, 2, 2),
        "oneshot_xor",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(8, 2560, 2, 4),
        "oneshot_xor",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(64, 4096, 2, 4),
        "twoshot",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(8, 2048, 2, 8),
        "oneshot_xor",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(16, 4096, 2, 8),
        "hier_halves",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(64, 6144, 2, 8),
        "hier_2stage",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(256, 512, 2, 8),
        "hier_halves",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(128, 384, 2, 8),
        "oneshot_xor",
    )
    self.assertEqual(
        small_config.dispatch_all_reduce_form(
            64, 6144, 2, 8, dual_core_chips=False
        ),
        "twoshot",
    )

  def test_policy_threshold_invariants(self):
    policy = small_plan.SmallCollectivePolicy()
    tile_bytes = policy.sublanes * policy.lanes * 2
    for threshold in (
        policy.ar_oneshot_max_bytes_n8,
        policy.ar_oneshot_max_bytes_n4,
        policy.ar_hier_halves_max_bytes_n8,
        policy.ar_max_bytes_n8,
        policy.ar_max_bytes_n4,
        policy.ar_max_bytes_n2,
        policy.rs_max_local_bytes_n8,
        policy.rs_max_local_bytes_n4,
        policy.rs_max_local_bytes_n2,
        policy.ag_max_local_bytes_n8,
    ):
      self.assertGreater(threshold, 0)
      self.assertEqual(threshold % tile_bytes, 0)
    self.assertEqual(policy.ar_max_bytes_n8 % (8 * tile_bytes), 0)
    self.assertEqual(policy.ar_max_bytes_n4 % (4 * tile_bytes), 0)
    self.assertLess(
        policy.ar_oneshot_max_bytes_n8, policy.ar_hier_halves_max_bytes_n8
    )
    self.assertLess(policy.ar_hier_halves_max_bytes_n8, policy.ar_max_bytes_n8)
    self.assertLess(policy.ar_oneshot_max_bytes_n4, policy.ar_max_bytes_n4)
    collective_ids = {
        policy.all_reduce_collective_id,
        policy.reduce_scatter_collective_id,
        policy.all_gather_collective_id,
    }
    self.assertLen(collective_ids, 3)
    self.assertTrue(collective_ids.isdisjoint({0, 1}))

  def test_single_device_returns_input_unchanged(self):
    mesh = sharding.Mesh(jax.devices()[:1], ("ep",))
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    x = jnp.arange(8 * 128, dtype=jnp.bfloat16).reshape(8, 128)
    for fn in (
        functools.partial(
            small_collectives.output_all_reduce,
            axis_name=("ep",),
            tpu_info=tpu_info,
        ),
        functools.partial(
            small_collectives.output_reduce_scatter,
            axis_name=("ep",),
            tpu_info=tpu_info,
        ),
        functools.partial(
            small_collectives.output_all_gather,
            axis_name=("ep",),
            tpu_info=tpu_info,
        ),
        functools.partial(
            small_collectives.small_all_reduce, axis_name=("ep",)
        ),
        functools.partial(
            small_collectives.small_reduce_scatter, axis_name=("ep",)
        ),
        functools.partial(
            small_collectives.small_all_gather, axis_name=("ep",)
        ),
    ):
      out = jax.shard_map(
          fn,
          mesh=mesh,
          in_specs=sharding.PartitionSpec(),
          out_specs=sharding.PartitionSpec(),
          check_vma=False,
      )(x)
      self.assertEqual(out.tolist(), x.tolist())

  def test_invalid_arguments_raise(self):
    mesh = _make_aot_mesh(_MeshSpec("tpu7x=2x2x1", ("ep",), (8,)))
    x = jax.ShapeDtypeStruct(
        (8, 192),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    )
    with self.assertRaisesRegex(ValueError, "multiple of 128 lanes"):
      jax.jit(
          jax.shard_map(
              functools.partial(
                  small_collectives.small_all_reduce, axis_name=("ep",)
              ),
              mesh=mesh,
              in_specs=sharding.PartitionSpec(),
              out_specs=sharding.PartitionSpec(),
              check_vma=False,
          )
      ).lower(x)

    x_ok = jax.ShapeDtypeStruct(
        (8, 2048),
        jnp.bfloat16,
        sharding=sharding.NamedSharding(mesh, sharding.PartitionSpec()),
    )
    with self.assertRaisesRegex(ValueError, "Unknown all-reduce form"):
      jax.jit(
          jax.shard_map(
              functools.partial(
                  small_collectives.small_all_reduce,
                  axis_name=("ep",),
                  form="bogus",
              ),
              mesh=mesh,
              in_specs=sharding.PartitionSpec(),
              out_specs=sharding.PartitionSpec(),
              check_vma=False,
          )
      ).lower(x_ok)


if __name__ == "__main__":
  absltest.main()
