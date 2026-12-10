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
"""HLO inspection helpers shared across routing_moe AOT tests."""

from collections.abc import Sequence
import json
import re
from typing import Any

from absl.testing import absltest
import jax

_USED_SCOPED_MEMORY_RE = re.compile(
    r'"used_scoped_memory_configs":(\[[^\]]*\])'
)


def skip_unless_supported(test_case: absltest.TestCase) -> None:
  """Skips `test_case` if JAX lacks `HloComputation.root_instruction`."""
  if jax.__version_info__ < (0, 12, 1):
    test_case.skipTest(
        f"HLO inspection requires JAX >= 0.12.1 (got {jax.__version__})."
    )


def hlo_modules(compiled: jax.stages.Compiled) -> list[Any]:
  """Returns the compiled `HloModule`s, raising if unavailable."""
  executable = compiled.runtime_executable()
  if executable is None:
    raise ValueError("Expected compiled runtime executable.")
  return list(executable.hlo_modules())


def instructions(modules: Sequence[Any]) -> list[tuple[Any, bool]]:
  """Returns `(instruction, is_root)` for every instruction in `modules`."""
  result = []
  for module in modules:
    for comp in module.computations():
      root = comp.root_instruction()
      for inst in comp.instructions():
        result.append((inst, inst == root))
  return result


def extract_tpu_custom_call_vmem_bytes(
    modules: Sequence[Any],
) -> list[tuple[str, int]]:
  """Returns `(hlo_name, vmem_bytes)` for every `tpu_custom_call`."""
  results = []
  for inst, _ in instructions(modules):
    if inst.opcode.name != "kCustomCall":
      continue
    inst_str = inst.to_string()
    if 'custom_call_target="tpu_custom_call"' not in inst_str:
      continue
    match = _USED_SCOPED_MEMORY_RE.search(inst_str)
    if match is None:
      raise ValueError(f"Missing used_scoped_memory_configs on {inst.name}.")
    configs = json.loads(match.group(1))
    vmem_bytes = sum(
        int(entry["size"])
        for entry in configs
        if str(entry.get("memory_space")) == "1"
    )
    results.append((inst.name, vmem_bytes))
  return results
