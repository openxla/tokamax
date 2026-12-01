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
"""Verifies that routing_moe dataclass factories return `cls(...)` directly.

Any validation or mutation performed after `cls(...)` in a `@classmethod`
factory is bypassed by direct construction and `dataclasses.replace`. Moving
post-construction checks into `__post_init__` and computing all field values
before `return cls(...)` ensures every instance upholds the same invariants.
"""

import ast
from collections.abc import Sequence

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src.ops.experimental.routing_moe.test.ast import ast_test_lib


def _is_dataclass(node: ast.ClassDef) -> bool:
  """Returns whether `node` is decorated with `@dataclass`."""
  return any(
      ast_test_lib.is_dataclass_decorator(dec) for dec in node.decorator_list
  )


def _is_classmethod(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
  """Returns whether `node` is decorated with `@classmethod`."""
  return any(
      isinstance(dec, ast.Name) and dec.id == "classmethod"
      for dec in node.decorator_list
  )


def _direct_return_call_ids(expr: ast.expr | None) -> set[int]:
  """Returns `id(call)` for calls returned directly by `expr`."""
  match expr:
    case ast.Call():
      return {id(expr)}
    case ast.IfExp():
      return _direct_return_call_ids(expr.body) | _direct_return_call_ids(
          expr.orelse
      )
    case _:
      return set()


def _collect_direct_return_calls(stmts: Sequence[ast.stmt]) -> set[int]:
  """Collects `id(call)` for direct `return <call>` statements in `stmts`."""
  allowed: set[int] = set()
  for stmt in stmts:
    match stmt:
      case ast.Return(value=value):
        allowed.update(_direct_return_call_ids(value))
      case ast.If() | ast.For() | ast.AsyncFor() | ast.While():
        allowed.update(_collect_direct_return_calls(stmt.body))
        allowed.update(_collect_direct_return_calls(stmt.orelse))
      case ast.With() | ast.AsyncWith():
        allowed.update(_collect_direct_return_calls(stmt.body))
      case ast.Match():
        for case in stmt.cases:
          allowed.update(_collect_direct_return_calls(case.body))
      case ast.Try() | ast.TryStar():
        if stmt.finalbody:
          allowed.update(_collect_direct_return_calls(stmt.finalbody))
        else:
          allowed.update(_collect_direct_return_calls(stmt.body))
          for handler in stmt.handlers:
            allowed.update(_collect_direct_return_calls(handler.body))
          allowed.update(_collect_direct_return_calls(stmt.orelse))
  return allowed


def _iter_calls(stmts: Sequence[ast.stmt]) -> Sequence[ast.Call]:
  """Collects `ast.Call` nodes in `stmts`, excluding nested class bodies."""
  calls: list[ast.Call] = []
  stack: list[ast.AST] = list(stmts)
  while stack:
    node = stack.pop()
    if isinstance(node, ast.ClassDef):
      continue
    if isinstance(node, ast.Call):
      calls.append(node)
    stack.extend(ast.iter_child_nodes(node))
  calls.sort(key=lambda call: (call.lineno, call.col_offset))
  return calls


def _find_classmethod_violations(
    source: str,
    class_name: str,
    func_def: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[tuple[int, str, str]]:
  """Returns violations for non-returned constructor calls in `func_def`."""
  target_names = {class_name}
  params = [*func_def.args.posonlyargs, *func_def.args.args]
  if params:
    target_names.add(params[0].arg)
  allowed = _collect_direct_return_calls(func_def.body)
  qualname = f"{class_name}.{func_def.name}"
  violations: list[tuple[int, str, str]] = []
  for call in _iter_calls(func_def.body):
    if (
        isinstance(call.func, ast.Name)
        and call.func.id in target_names
        and id(call) not in allowed
    ):
      first_line = ast_test_lib.first_source_line(
          source, call, fallback=call.func.id
      )
      violations.append((call.lineno, qualname, first_line))
  return violations


def find_post_construction_violations(
    source: str,
) -> list[tuple[int, str, str]]:
  """Returns `(lineno, qualname, first_line)` for non-returned `cls(...)`."""
  tree = ast.parse(source)
  class_defs = sorted(
      (
          node
          for node in ast.walk(tree)
          if isinstance(node, ast.ClassDef) and _is_dataclass(node)
      ),
      key=lambda node: node.lineno,
  )
  violations: list[tuple[int, str, str]] = []
  for class_def in class_defs:
    for stmt in class_def.body:
      if isinstance(
          stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
      ) and _is_classmethod(stmt):
        violations.extend(
            _find_classmethod_violations(source, class_def.name, stmt)
        )
  return violations


class DataclassCreateTest(parameterized.TestCase):

  def test_routing_moe_modules_have_no_post_construction_logic(self):
    violations: list[str] = []
    for rel_path, source in ast_test_lib.load_routing_moe_sources(self):
      for lineno, qualname, line in find_post_construction_violations(source):
        violations.append(f"{rel_path}:{lineno} ({qualname}): {line}")

    self.assertEmpty(
        violations,
        msg=(
            "Post-construction logic found in dataclass `@classmethod` factory"
            " methods:\n  "
            + "\n  ".join(violations)
            + "\nHow to fix:\n"
            "  - Move post-construction validation and assertions into"
            " `__post_init__` so direct construction and `dataclasses.replace`"
            " uphold the same invariants.\n"
            "  - Compute all field values before `return cls(...)` so the"
            " factory returns the constructed instance directly."
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="direct_return",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    return cls(x=x)\n"
          ),
      ),
      dict(
          testcase_name="branched_direct_return",
          source=(
              "from dataclasses import dataclass\n"
              "@dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int | None):\n"
              "    if x is None:\n"
              "      return cls(x=0)\n"
              "    return cls(x=x)\n"
          ),
      ),
      dict(
          testcase_name="isinstance_and_sibling_construction",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Plan:\n"
              "  x: int | None = None\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class ResolvedPlan:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, plan):\n"
              "    if isinstance(plan, cls):\n"
              "      return plan\n"
              "    if plan is None:\n"
              "      plan = Plan()\n"
              "    return cls(x=plan.x or 1)\n"
          ),
      ),
      dict(
          testcase_name="nested_field_dataclass_in_return",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Inner:\n"
              "  x: int\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Outer:\n"
              "  inner: Inner\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    return cls(inner=Inner(x=x))\n"
          ),
      ),
      dict(
          testcase_name="non_dataclass_classmethod",
          source=(
              "class Helper:\n"
              "  @classmethod\n"
              "  def create(cls):\n"
              "    obj = cls()\n"
              "    obj.check()\n"
              "    return obj\n"
          ),
      ),
  )
  def test_allows_direct_return_construction(self, source: str):
    self.assertEmpty(find_post_construction_violations(source))

  @parameterized.named_parameters(
      dict(
          testcase_name="assign_and_validate",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    cfg = cls(x=x)\n"
              "    cfg._validate()\n"
              "    return cfg\n"
          ),
      ),
      dict(
          testcase_name="assign_and_property_check",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    cfg = cls(x=x)\n"
              "    _ = cfg.derived\n"
              "    return cfg\n"
          ),
      ),
      dict(
          testcase_name="assign_and_replace",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Plan:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    resolved = cls(x=x)\n"
              "    return dataclasses.replace(resolved, x=x + 1)\n"
          ),
      ),
      dict(
          testcase_name="wrapped_return_call",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    return validate(cls(x=x))\n"
          ),
      ),
      dict(
          testcase_name="direct_class_name_call",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    cfg = Config(x=x)\n"
              "    cfg._validate()\n"
              "    return cfg\n"
          ),
      ),
      dict(
          testcase_name="return_inside_try_finally",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    try:\n"
              "      return cls(x=x)\n"
              "    finally:\n"
              "      check()\n"
          ),
      ),
      dict(
          testcase_name="nested_helper_constructing_cls",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    def _make():\n"
              "      return cls(x=x)\n"
              "    cfg = _make()\n"
              "    cfg._validate()\n"
              "    return cfg\n"
          ),
      ),
      dict(
          testcase_name="walrus_operator_construction",
          source=(
              "import dataclasses\n"
              "@dataclasses.dataclass(frozen=True)\n"
              "class Config:\n"
              "  x: int\n"
              "  @classmethod\n"
              "  def create(cls, x: int):\n"
              "    if (cfg := cls(x=x)):\n"
              "      cfg._validate()\n"
              "    return cfg\n"
          ),
      ),
  )
  def test_rejects_post_construction_logic(self, source: str):
    self.assertLen(find_post_construction_violations(source), 1)


if __name__ == "__main__":
  absltest.main()
