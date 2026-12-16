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
"""Shared source discovery and AST helpers for routing_moe AST unit tests."""

import ast
from collections.abc import Sequence
import pathlib

from absl.testing import absltest

PACKAGES = (
    "collective",
    "collective/sc",
    "collective/small_output",
    "collective/tc",
    "combine",
    "common",
    "gmm",
    "gmm/memory",
    "layer",
    "pack",
)


def load_routing_moe_sources(
    test_case: absltest.TestCase,
) -> Sequence[tuple[str, str]]:
  """Loads `(rel_path, source)` for all `.py` modules in scanned packages."""
  # Use `.absolute()` rather than `.resolve()` because test runfiles symlink
  # leaf files into a flat CAS directory outside the package tree.
  routing_moe_dir = pathlib.Path(__file__).absolute().parents[2]
  # `adaptor/` follows Tokamax op-framework conventions (e.g. IMPLEMENTATIONS,
  # ARG_SPECS, conditional backend imports).
  unexpected_dirs = sorted(
      str(p.relative_to(routing_moe_dir))
      for p in routing_moe_dir.rglob("*")
      if p.is_dir()
      and p.name != "__pycache__"
      and p.relative_to(routing_moe_dir).parts[0] not in ("adaptor", "test")
      and str(p.relative_to(routing_moe_dir)) not in PACKAGES
      and any(p.glob("*.py"))
  )
  test_case.assertEmpty(
      unexpected_dirs,
      msg=(
          f"Add {unexpected_dirs} `:py_srcs` to `ast_test_lib` data and"
          " `ast_test_lib.PACKAGES`."
      ),
  )

  sources: list[tuple[str, str]] = []
  for pkg in PACKAGES:
    py_files = sorted((routing_moe_dir / pkg).glob("*.py"))
    test_case.assertNotEmpty(py_files, msg=f"No .py files staged for {pkg}/.")
    for path in py_files:
      sources.append((f"{pkg}/{path.name}", path.read_text()))
  return sources


def is_dataclass_decorator(node: ast.expr) -> bool:
  """Returns whether `node` is a `@dataclass` or `@dataclass(...)` decorator."""
  target = node.func if isinstance(node, ast.Call) else node
  return (isinstance(target, ast.Name) and target.id == "dataclass") or (
      isinstance(target, ast.Attribute) and target.attr == "dataclass"
  )


def first_source_line(source: str, node: ast.AST, fallback: str) -> str:
  """Returns the first source line for `node`, or `fallback` if unavailable."""
  segment = ast.get_source_segment(source, node) or ""
  return segment.splitlines()[0] if segment else fallback
