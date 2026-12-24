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
import itertools
import json
import re
from typing import Any

from absl.testing import absltest
import jax

_USED_SCOPED_MEMORY_RE = re.compile(
    r'"used_scoped_memory_configs":(\[[^\]]*\])'
)
_SCOPED_MEMORY_RE = re.compile(r'"scoped_memory_configs":(\[[^\]]*\])')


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


def entry_lines(compiled: jax.stages.Compiled) -> list[str]:
  """Returns the ENTRY computation lines from a compiled executable."""
  hlo_text = compiled.as_text()
  if hlo_text is None:
    raise ValueError("Expected compiled HLO text.")
  start = hlo_text.rfind("ENTRY ")
  if start < 0:
    raise ValueError("Missing ENTRY computation in compiled HLO text.")
  return hlo_text[start:].splitlines()


def _format_entry_summary(lines: Sequence[str]) -> str:
  return "\n".join(f"{i}: {line[:160]}" for i, line in enumerate(lines))


def find_line(lines: Sequence[str], pattern: str, *, last: bool = False) -> int:
  """Returns the first or last index in lines matching regex pattern."""
  matches = [i for i, line in enumerate(lines) if re.search(pattern, line)]
  if not matches:
    raise AssertionError(
        f"Missing {pattern} in ENTRY HLO:\n{_format_entry_summary(lines)}"
    )
  return matches[-1] if last else matches[0]


def assert_order(lines: Sequence[str], patterns: Sequence[str]) -> None:
  """Asserts that lines match each regex in patterns in increasing order."""
  indices = [find_line(lines, pattern) for pattern in patterns]
  for prev, curr in itertools.pairwise(indices):
    if prev >= curr:
      raise AssertionError(
          f"Expected {prev} < {curr} for {patterns} in ENTRY HLO:\n"
          f"{_format_entry_summary(lines)}"
      )


def instructions(modules: Sequence[Any]) -> list[tuple[Any, bool]]:
  """Returns `(instruction, is_root)` for every instruction in `modules`."""
  result = []
  for module in modules:
    for comp in module.computations():
      root = comp.root_instruction()
      for inst in comp.instructions():
        result.append((inst, inst == root))
  return result


def tpu_custom_calls(modules: Sequence[Any]) -> list[Any]:
  """Returns every `tpu_custom_call` instruction in `modules`."""
  return [
      inst
      for inst, _ in instructions(modules)
      if inst.opcode.name == "kCustomCall"
      and 'custom_call_target="tpu_custom_call"' in inst.to_string()
  ]


def _extract_scoped_vmem_bytes(
    modules: Sequence[Any], pattern: re.Pattern[str], field_name: str
) -> list[tuple[str, int]]:
  """Extracts per-call VMEM bytes matching `pattern` from `tpu_custom_call`s."""
  results = []
  for inst in tpu_custom_calls(modules):
    match = pattern.search(inst.to_string())
    if match is None:
      raise ValueError(f"Missing {field_name} on {inst.name}.")
    configs = json.loads(match.group(1))
    vmem_bytes = sum(
        int(entry["size"])
        for entry in configs
        if str(entry.get("memory_space")) == "1"
    )
    results.append((inst.name, vmem_bytes))
  return results


def extract_tpu_custom_call_vmem_bytes(
    modules: Sequence[Any],
) -> list[tuple[str, int]]:
  """Returns `(hlo_name, vmem_bytes)` for every `tpu_custom_call`."""
  return _extract_scoped_vmem_bytes(
      modules, _USED_SCOPED_MEMORY_RE, "used_scoped_memory_configs"
  )


def extract_tpu_custom_call_scoped_vmem_bytes(
    modules: Sequence[Any],
) -> list[tuple[str, int]]:
  """Returns `(hlo_name, reserved_vmem_bytes)` for every `tpu_custom_call`."""
  return _extract_scoped_vmem_bytes(
      modules, _SCOPED_MEMORY_RE, "scoped_memory_configs"
  )
