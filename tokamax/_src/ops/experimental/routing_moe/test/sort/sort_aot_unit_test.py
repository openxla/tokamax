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

  def _assert_sparsecore_offload(
      self,
      topology: str,
      num_rows: int,
      entry: str,
      *,
      expect_sparsecore: bool,
  ) -> None:
    if (
        expect_sparsecore
        and jax.__version_info__ < (0, 12, 2)
        and "call-start" not in entry
    ):
      # Default SparseCore 1D sort offloading and the 128K TPU7x cutoff require
      # libtpu bundled with JAX >= 0.12.2; verify the aligned sort length here.
      sc_align = 16 if topology.startswith(("tpu7x", "tpu8t")) else 8
      padded = ((num_rows + sc_align - 1) // sc_align) * sc_align
      layout = r"(?:\{[^}]*\})?"
      self.assertRegex(
          entry,
          rf"\(s32\[{padded}\]{layout},\s*s32\[{padded}\]{layout}\)\s*sort\(",
      )
      return
    self.assertEqual("call-start" in entry, expect_sparsecore, msg=entry)

  @parameterized.named_parameters(
      ("v5e_262144_no_sc", "v5e=1x1", 262_144, "xla", False),
      ("v5p_131072_tc", "v5p=1x1x1", 131_072, "xla", False),
      ("v5p_262144_sc", "v5p=1x1x1", 262_144, "xla", True),
      ("v6e_131072_tc", "v6e=1x1", 131_072, "xla", False),
      ("v6e_262144_sc", "v6e=1x1", 262_144, "xla", True),
      ("tpu7x_131072_sc", "tpu7x=1x1x1", 131_072, "xla", True),
      ("tpu7x_131075_raw_tc", "tpu7x=1x1x1", 131_075, "xla", False),
      (
          "tpu7x_131075_aligned_sc",
          "tpu7x=1x1x1",
          131_075,
          "sparsecore_aligned",
          True,
      ),
      ("tpu8t_131072_sc", "tpu8t=1x1x1", 131_072, "xla", True),
      (
          "tpu8t_131075_aligned_sc",
          "tpu8t=1x1x1",
          131_075,
          "sparsecore_aligned",
          True,
      ),
  )
  def test_sparsecore_offload_matches_threshold(
      self,
      topology: str,
      num_rows: int,
      sort_name: str,
      expect_sparsecore: bool,
  ):
    compiled = _compile_on_topology(
        topology,
        num_rows,
        512,
        plan=plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend(sort_name)
        ),
    )
    entry = _entry_hlo(compiled)
    self._assert_sparsecore_offload(
        topology, num_rows, entry, expect_sparsecore=expect_sparsecore
    )

  @parameterized.named_parameters(
      ("tpu7x_131071_tc", "tpu7x=1x1x1", 131_071, False),
      ("tpu7x_131075_sc", "tpu7x=1x1x1", 131_075, True),
      ("tpu8t_131075_sc", "tpu8t=1x1x1", 131_075, True),
      ("v6e_131075_tc", "v6e=1x1", 131_075, False),
      ("v6e_262148_sc", "v6e=1x1", 262_148, True),
  )
  def test_default_sparsecore_offload(
      self,
      topology: str,
      num_rows: int,
      expect_sparsecore: bool,
  ):
    compiled = _compile_on_topology(topology, num_rows, 512, plan=None)
    entry = _entry_hlo(compiled)
    self._assert_sparsecore_offload(
        topology, num_rows, entry, expect_sparsecore=expect_sparsecore
    )

  @parameterized.named_parameters(
      ("tpu7x_2048_e2048_one_hot", "tpu7x=1x1x1", 2048, 2048, False),
      ("tpu7x_2049_e512_mxu", "tpu7x=1x1x1", 2049, 512, True),
      ("tpu7x_4096_e32_one_hot", "tpu7x=1x1x1", 4096, 32, False),
      ("tpu8t_4096_e512_one_hot", "tpu8t=1x1x1", 4096, 512, False),
      ("tpu8t_4097_e512_mxu", "tpu8t=1x1x1", 4097, 512, True),
  )
  def test_default_histogram_lowering(
      self,
      topology: str,
      num_rows: int,
      num_experts: int,
      expect_mxu: bool,
  ):
    compiled = _compile_on_topology(topology, num_rows, num_experts, plan=None)
    opcodes = {
        inst.opcode.name
        for inst, _ in helper_hlo.instructions(helper_hlo.hlo_modules(compiled))
    }
    entry = _entry_hlo(compiled)
    # XLA TPU canonicalizes dot_general into convolution during compilation.
    has_mxu = bool(opcodes & {"kDot", "kConvolution"})
    self.assertEqual(has_mxu, expect_mxu, msg=entry)
    self.assertEqual("kReduce" in opcodes, not expect_mxu, msg=entry)

  def test_need_row_group_false_elides_sorted_keys_output(self):
    compiled_with = _compile_on_topology(
        "tpu7x=1x1x1", 163_840, 512, need_row_group=True
    )
    compiled_without = _compile_on_topology(
        "tpu7x=1x1x1", 163_840, 512, need_row_group=False
    )
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_with)), 3)
    self.assertEqual(_root_tuple_arity(_entry_hlo(compiled_without)), 2)


if __name__ == "__main__":
  absltest.main()
