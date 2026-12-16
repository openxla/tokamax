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
import jax.numpy as jnp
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
      ("v6e_640", "v6e=1x1", 640, 512, True, "routing_sort_all_pairs_5x128"),
      ("tpu7x_80", "tpu7x=1x1x1", 80, 512, True, "routing_sort_all_pairs_128"),
      (
          "tpu7x_1024_no_rg",
          "tpu7x=1x1x1",
          1024,
          512,
          False,
          "routing_sort_all_pairs_8x128",
      ),
      (
          "tpu7x_2048_no_rg",
          "tpu7x=1x1x1",
          2048,
          512,
          False,
          "routing_sort_all_pairs_16x128",
      ),
      ("tpu8t_80", "tpu8t=1x1x1", 80, 2048, True, "routing_sort_all_pairs_128"),
      (
          "tpu8t_2048_e2048",
          "tpu8t=1x1x1",
          2048,
          2048,
          False,
          "routing_sort_all_pairs_16x128",
      ),
  )
  def test_all_pairs_emits_single_custom_call(
      self,
      topology: str,
      num_rows: int,
      num_experts: int,
      need_row_group: bool,
      expected_call_name: str,
  ):
    compiled = _compile_on_topology(
        topology, num_rows, num_experts, need_row_group=need_row_group
    )
    entry = _entry_hlo(compiled)
    calls = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(calls, 1, msg=entry)
    self.assertIn(expected_call_name, calls[0][0], msg=entry)
    expected_arity = 3 if need_row_group else 2
    self.assertEqual(_root_tuple_arity(entry), expected_arity)

  @parameterized.named_parameters(
      ("tpu7x_2049", "tpu7x=1x1x1", 2049),
      ("tpu8t_2049", "tpu8t=1x1x1", 2049),
      ("tpu7x_131072", "tpu7x=1x1x1", 131_072),
  )
  def test_above_all_pairs_stays_xla(self, topology: str, num_rows: int):
    compiled = _compile_on_topology(topology, num_rows, 512, plan=None)
    calls = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertEmpty(calls)

  def test_need_row_group_false_elides_sorted_keys_output(self):
    compiled_with = _compile_on_topology(
        "tpu7x=1x1x1", 4096, 512, need_row_group=True
    )
    compiled_without = _compile_on_topology(
        "tpu7x=1x1x1", 4096, 512, need_row_group=False
    )
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_with)), 3)
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_without)), 2)


if __name__ == "__main__":
  absltest.main()
