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
"""CPU-only AOT compilation and HLO verification tests for routing_sort."""

import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import kernel
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo

jax.config.parse_flags_with_absl()


def _compile_on_topology(
    topology_name: str,
    num_rows: int,
    num_experts: int,
    *,
    need_row_group: bool = True,
    plan: plan_lib.RoutingSortPlan | None = None,
) -> jax.stages.Compiled:
  """AOT-compiles `routing_sort` on a single abstract device."""
  try:
    device = topologies.get_topology_desc(
        topology_name, platform="tpu"
    ).devices[0]
  except jax.errors.JaxRuntimeError as e:
    if "Invalid TPU external name" not in str(e):
      raise
    raise absltest.SkipTest(
        f"{topology_name} is not supported by this TPU runtime."
    ) from e
  keys = jax.ShapeDtypeStruct(
      (num_rows,), jnp.int32, sharding=sharding.SingleDeviceSharding(device)
  )
  with jax.set_mesh(sharding.Mesh([device], ("x",))):
    return (
        jax.jit(
            lambda k: kernel.routing_sort(
                k, num_experts, need_row_group=need_row_group, plan=plan
            )
        )
        .lower(keys)
        .compile()
    )


def _entry_hlo(compiled: jax.stages.Compiled) -> str:
  """Returns the ENTRY computation text from `compiled`."""
  hlo_text = compiled.as_text() or ""
  match = re.search(r"ENTRY\s+.*?\n\}", hlo_text, flags=re.DOTALL)
  if match is None:
    raise AssertionError(f"Missing ENTRY computation in HLO:\n{hlo_text[:400]}")
  return match.group(0)


def _root_tuple_arity(entry_hlo: str) -> int:
  """Returns the number of operands in ENTRY's `ROOT ... tuple(...)`."""
  match = re.search(r"ROOT\s+%\S+\s*=.*?tuple\(([^)]*)\)", entry_hlo)
  if match is None:
    raise AssertionError(f"Missing ROOT tuple in ENTRY HLO:\n{entry_hlo}")
  body = match.group(1).strip()
  return 0 if not body else len(body.split(","))


class RoutingSortAotTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)
    if jax.default_backend() not in ("cpu", "tpu"):
      self.skipTest("TPU AOT compilation requires CPU or TPU backend.")

  @parameterized.named_parameters(
      (
          "tpu7x_512_explicit",
          "tpu7x=1x1x1",
          pltpu.ChipVersion.TPU_7X,
          512,
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
          ),
          "routing_sort_tp_16k_1k",
      ),
      (
          "tpu7x_40960_default",
          "tpu7x=1x1x1",
          pltpu.ChipVersion.TPU_7X,
          40_960,
          None,
          "routing_sort_tp_me_3x16k",
      ),
      (
          "v6e_131072_default",
          "v6e=1x1",
          pltpu.ChipVersion.TPU_V6E,
          131_072,
          None,
          "routing_sort_tp_me_8x16k",
      ),
      (
          "v5e_393216_past_256k",
          "v5e=1x1",
          pltpu.ChipVersion.TPU_V5E,
          393_216,
          None,
          "routing_sort_tp_me_24x16k",
      ),
      (
          "tpu8t_40960_default",
          "tpu8t=1x1x1",
          pltpu.ChipVersion.TPU_8T,
          40_960,
          None,
          "routing_sort_tp_me_3x16k",
      ),
  )
  def test_transpose_planar_custom_call_and_vmem(
      self,
      topology: str,
      chip: pltpu.ChipVersion,
      num_rows: int,
      sort_plan: plan_lib.RoutingSortPlan | None,
      expected_call_name: str,
  ):
    compiled = _compile_on_topology(
        topology, num_rows, 512, need_row_group=False, plan=sort_plan
    )
    entry = _entry_hlo(compiled)
    calls = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(calls, 1, msg=entry)
    self.assertIn(expected_call_name, calls[0][0], msg=entry)
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertLessEqual(calls[0][1], info.vmem_budget_bytes)
    self.assertEqual(_root_tuple_arity(entry), 2)

  @parameterized.named_parameters(
      ("tpu7x_2048_small", "tpu7x=1x1x1", 2048, False),
      ("tpu8t_2048_small", "tpu8t=1x1x1", 2048, False),
      ("tpu7x_131072_sc", "tpu7x=1x1x1", 131_072, True),
      ("v6e_262144_sc", "v6e=1x1", 262_144, True),
  )
  def test_small_and_sparsecore_ranges_stay_xla(
      self, topology: str, num_rows: int, expect_sparsecore: bool
  ):
    compiled = _compile_on_topology(topology, num_rows, 512, plan=None)
    entry = _entry_hlo(compiled)
    calls = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertEmpty(calls, msg=entry)
    if (
        expect_sparsecore
        and jax.__version_info__ < (0, 12, 2)
        and "call-start" not in entry
    ):
      # Default SparseCore 1D sort offloading and the 128K TPU7x cutoff require
      # libtpu bundled with JAX >= 0.12.2; verify the XLA sort shape here.
      layout = r"(?:\{[^}]*\})?"
      elem = rf"s32\[{num_rows}\]{layout}"
      self.assertRegex(entry, rf"\({elem},\s*{elem}\)\s*sort\(")
      return
    self.assertEqual("call-start" in entry, expect_sparsecore, msg=entry)

  def test_need_row_group_false_elides_sorted_keys_output(self):
    compiled_with = _compile_on_topology(
        "tpu7x=1x1x1", 40_960, 512, need_row_group=True
    )
    compiled_without = _compile_on_topology(
        "tpu7x=1x1x1", 40_960, 512, need_row_group=False
    )
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_with)), 3)
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_without)), 2)


if __name__ == "__main__":
  absltest.main()
