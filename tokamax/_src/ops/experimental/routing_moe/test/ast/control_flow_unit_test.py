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
"""Verifies compile-time control flow in routing_moe against a whitelist.

Because JAX routes runtime branches through `lax`, `jnp`, and `pl` primitives,
Python control flow in hot modules is compile-time and must dispatch only on
decisions already resolved in cold code.
"""

import ast
import collections
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
import dataclasses
import enum
import pathlib
import textwrap
import typing
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src.ops.experimental.routing_moe.test.ast import ast_test_lib
from tokamax._src.ops.experimental.routing_moe.test.ast import control_flow_policy

type _Violation = tuple[int, str, str, str]  # (lineno, qualname, cat, line)
type _RatchetKey = tuple[str, str, str]  # (rel_path, qualname, category)
type _FullViolation = tuple[str, int, str, str, str]
type _SymbolKey = tuple[str, str]  # (module, qualname)
type _EntryKey = tuple[str, str, str | None]  # (module, name, attr)
type _ModuleImports = dict[str, tuple[str, str | None]]

_ROUTING_MOE_PREFIX = "tokamax._src.ops.experimental.routing_moe."
_TRIVIAL_LITERALS = frozenset({0, 1})


class _Role(enum.StrEnum):
  """Submodule cold-entry roles matching child module names."""

  SPEC = enum.auto()
  PLAN = enum.auto()
  CONFIG = enum.auto()


class _Category(enum.StrEnum):
  """All hot-path control-flow violation categories."""

  IF_COMPARE = "if_compare"
  IF_COMPARE_VAR = "if_compare_var"
  IF_CALL = "if_call"
  IF_OTHER = "if_other"
  IF_RAISE = "if_raise"
  MATCH_GUARD_COMPARE = "match_guard_compare"
  MATCH_GUARD_COMPARE_VAR = "match_guard_compare_var"
  MATCH_GUARD_CALL = "match_guard_call"
  MATCH_GUARD_OTHER = "match_guard_other"
  MATCH_COMPARE_VAR = "match_compare_var"
  MATCH_NOT_EXHAUSTIVE = "match_not_exhaustive"
  MATCH_WILDCARD = "match_wildcard"
  MATCH_PATTERN = "match_pattern"
  ASSIGN_COMPARE_LITERAL = "assign_compare_literal"
  BOOL_OP_COMPARE_VAR = "bool_op_compare_var"
  MINMAX_LITERAL = "minmax_literal"
  PYTHON_WHILE = "python_while"
  COMP_IF = "comp_if"
  TRY_EXCEPT = "try_except"
  COLD_METHOD_CALL = "cold_method_call"


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CondCategories:
  """Category mapping for an `if` or `match` guard condition."""

  compare: _Category
  compare_var: _Category
  call: _Category
  other: _Category


_IF_CATS = _CondCategories(
    compare=_Category.IF_COMPARE,
    compare_var=_Category.IF_COMPARE_VAR,
    call=_Category.IF_CALL,
    other=_Category.IF_OTHER,
)
_MATCH_GUARD_CATS = _CondCategories(
    compare=_Category.MATCH_GUARD_COMPARE,
    compare_var=_Category.MATCH_GUARD_COMPARE_VAR,
    call=_Category.MATCH_GUARD_CALL,
    other=_Category.MATCH_GUARD_OTHER,
)


_HOT_HEADER = """\
Hot-path control-flow violations. Who owns this decision?
  - Runtime tensor or loop index      -> lax.cond / jnp.where / jnp.logical_*
  - Tuning choice or caller override  -> plan.py (*Plan / Resolved*Plan.create)
  - Forced by shape, dtype, HW, plan  -> config.py (bool or Enum field)
  - Invalid input or unsupported case -> __post_init__ / _validate_* (cold)"""

_HOT_FOOTER = """\
Circumventing this check is forbidden. Raising HOT_DEBT/HOT_WONT_FIX or adding
COLD_ENTRIES/SHARED_COLD_ENTRIES in test/ast/control_flow_policy.py needs a
rationale and reviewer approval. If no fix above applies, consult a reviewer."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HelpCard:
  """Self-contained remediation guidance for a violation group."""

  why: str
  fix: tuple[str, ...]


_HELP_COMPARE = _HelpCard(
    why="Branching on a comparison hides a tuning or structural decision.",
    fix=(
        "Tuning threshold (`tile_m >= 64`): add `bool | None` in `plan.py`.",
        (
            "Structural fact (`num_k2 > 1`): add an action-named `bool` on"
            " `Config` (imperative verb, e.g. `allocate_out_acc`)."
        ),
        "Enum check (`mode == Mode.A`): use an exhaustive `match`.",
        "Runtime (`k == 0`): `lax.cond`, `jnp.where`, or `jnp.logical_*`.",
    ),
)

_HELP_ASSIGN_LITERAL = _HelpCard(
    why="Comparing to a literal outside `{0, 1}` embeds a threshold.",
    fix=(
        "Tuning threshold (`tile_m >= 64`): add a field in `plan.py`.",
        "Fixed HW constant: put it on `Config` or `tpu_info`.",
    ),
)

_HELP_CALL = _HelpCard(
    why=(
        "Predicate calls hide type or capability checks without exhaustiveness."
    ),
    fix=(
        "`isinstance(x, ...)`: use exhaustive `match` + `assert_never`.",
        "Dtype or HW check: precompute a `bool` in `config.py` or `plan.py`.",
    ),
)

_HELP_MATCH_EXHAUSTIVE = _HelpCard(
    why="Open matches silently absorb newly added enum or union variants.",
    fix=(
        "Handle every variant and end with `case _: typing.assert_never(x)`.",
        "Tuple match `(a, b)`: end with `case _: raise NotImplementedError`.",
    ),
)

_HELP_MATCH_PATTERN = _HelpCard(
    why="Raw strings or integers cannot be checked for exhaustiveness.",
    fix=(
        'Replace `"silu"` or `2` with an `Enum`/`StrEnum` or dataclass.',
        "Map external strings once in `spec.py`, `plan.py`, or `config.py`.",
    ),
)

_HELP_IF_RAISE = _HelpCard(
    why="Input validation belongs at the cold boundary, not inside hot code.",
    fix=(
        "Move to `__post_init__` or `_validate_*` in `spec`/`plan`/`config`.",
        (
            "Reserve `assert` for unreachable internal invariants, not caller"
            " validation."
        ),
    ),
)

_HELP_MINMAX = _HelpCard(
    why="Literal caps or floors in `min`/`max` silently override plan knobs.",
    fix=(
        "Clamp in `Resolved*Plan.create`, or reject in `_validate_*`.",
        "Keep only variable clamps (`min(start + block, n)`) or `{0, 1}`.",
    ),
)

_HELP_WHILE = _HelpCard(
    why="Python `while` hides a search heuristic or unrolls an unbounded loop.",
    fix=(
        "Tile or buffer search heuristic: move the loop into `plan.py`.",
        "Runtime loop: use `lax.while_loop`.",
        "Static unroll: use `for _ in range(...)` with a fixed bound.",
    ),
)

_HELP_COMP_IF = _HelpCard(
    why="Comprehension filters hide compile-time branches in expressions.",
    fix=(
        "Build the filtered tuple once in `config.py`.",
        "Branch on a `cfg.<bool>` inside a plain loop.",
    ),
)

_HELP_TRY_EXCEPT = _HelpCard(
    why="Catching exceptions masks preconditions and fallback paths.",
    fix=(
        (
            "Validate preconditions explicitly in `spec.py`, `plan.py`, or"
            " `config.py`."
        ),
    ),
)

_HELP_OTHER = _HelpCard(
    why=(
        "Conditions only allow names, attributes, `is [not] None`, or bool ops."
    ),
    fix=(
        "Static (`n % 2`, `flags[i]`): precompute a `bool` in `config`/`plan`.",
        "Runtime condition: use `lax.cond`, `jnp.where`, or `jnp.logical_*`.",
        "Literal (`if True:` / `if False:`): delete the dead branch.",
    ),
)

_HELP_COLD_METHOD_CALL = _HelpCard(
    why=(
        "Calling a parameterized method on a cold class runs a decision on"
        " hot-path arguments after construction."
    ),
    fix=(
        "Compute the value once in `plan.py` or `config.py` and store a field.",
        "Expose a zero-argument `@property` if it depends only on `self`.",
    ),
)

_HELP_GROUPS: tuple[tuple[tuple[_Category, ...], _HelpCard], ...] = (
    (
        (
            _Category.IF_COMPARE,
            _Category.MATCH_GUARD_COMPARE,
            _Category.IF_COMPARE_VAR,
            _Category.MATCH_GUARD_COMPARE_VAR,
            _Category.MATCH_COMPARE_VAR,
            _Category.BOOL_OP_COMPARE_VAR,
        ),
        _HELP_COMPARE,
    ),
    ((_Category.ASSIGN_COMPARE_LITERAL,), _HELP_ASSIGN_LITERAL),
    ((_Category.IF_CALL, _Category.MATCH_GUARD_CALL), _HELP_CALL),
    (
        (_Category.MATCH_NOT_EXHAUSTIVE, _Category.MATCH_WILDCARD),
        _HELP_MATCH_EXHAUSTIVE,
    ),
    ((_Category.MATCH_PATTERN,), _HELP_MATCH_PATTERN),
    ((_Category.IF_RAISE,), _HELP_IF_RAISE),
    ((_Category.MINMAX_LITERAL,), _HELP_MINMAX),
    ((_Category.PYTHON_WHILE,), _HELP_WHILE),
    ((_Category.COMP_IF,), _HELP_COMP_IF),
    ((_Category.TRY_EXCEPT,), _HELP_TRY_EXCEPT),
    ((_Category.IF_OTHER, _Category.MATCH_GUARD_OTHER), _HELP_OTHER),
    ((_Category.COLD_METHOD_CALL,), _HELP_COLD_METHOD_CALL),
)


def _numeric_literal(node: ast.AST) -> int | float | None:
  """Returns a numeric or signed numeric literal's value, or `None`."""
  if isinstance(node, ast.Constant):
    if isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
      return node.value
    return None
  if isinstance(node, ast.UnaryOp) and isinstance(
      node.op, (ast.UAdd, ast.USub)
  ):
    inner = _numeric_literal(node.operand)
    if inner is not None:
      return -inner if isinstance(node.op, ast.USub) else inner
  return None


def _has_nontrivial_literal(node: ast.AST) -> bool:
  """Returns whether `node` has a numeric literal outside `{0, 1}`."""
  return any(
      (val := _numeric_literal(cur)) is not None
      and val not in _TRIVIAL_LITERALS
      for cur in ast.walk(node)
  )


def _has_nontrivial_minmax_arg(call: ast.Call) -> bool:
  """Returns whether `call` is `min`/`max` with a nontrivial literal."""
  return (
      isinstance(call.func, ast.Name)
      and call.func.id in ("min", "max")
      and any(
          _has_nontrivial_literal(arg)
          for arg in (*call.args, *(kw.value for kw in call.keywords))
      )
  )


def _is_none_check(node: ast.Compare) -> bool:
  """Returns whether `node` is `x is None` or `x is not None`."""
  return (
      len(node.ops) == 1
      and isinstance(node.ops[0], (ast.Is, ast.IsNot))
      and isinstance(node.comparators[0], ast.Constant)
      and node.comparators[0].value is None
  )


def _is_allowed_pattern(
    pattern: ast.pattern, *, allow_bind: bool = False
) -> bool:
  """Returns whether `pattern` matches only enums, classes, or `None`."""
  match pattern:
    case ast.MatchClass(patterns=pats, kwd_patterns=kw_pats):
      return all(
          _is_allowed_pattern(p, allow_bind=True) for p in (*pats, *kw_pats)
      )
    case ast.MatchValue(value=ast.Attribute()) | ast.MatchSingleton(value=None):
      return True
    case ast.MatchOr(patterns=pats) | ast.MatchSequence(patterns=pats):
      return all(_is_allowed_pattern(p, allow_bind=allow_bind) for p in pats)
    case ast.MatchAs(pattern=inner):
      return (
          allow_bind
          if inner is None
          else _is_allowed_pattern(inner, allow_bind=allow_bind)
      )
    case _:
      return False


def _is_bare_wildcard(pattern: ast.pattern) -> bool:
  return (
      isinstance(pattern, ast.MatchAs)
      and pattern.pattern is None
      and (pattern.name is None)
  )


def _is_assert_never_case(case: ast.match_case, subject: ast.expr) -> bool:
  """Returns whether `case` is a wildcard arm ending in `assert_never`."""
  if case.guard is not None or len(case.body) != 1:
    return False
  stmt = case.body[0]
  call = stmt.value if isinstance(stmt, (ast.Expr, ast.Return)) else None
  if not isinstance(call, ast.Call) or call.keywords or len(call.args) != 1:
    return False
  is_assert_never = (
      isinstance(call.func, ast.Name) and call.func.id == "assert_never"
  ) or (
      isinstance(call.func, ast.Attribute) and call.func.attr == "assert_never"
  )
  if not is_assert_never:
    return False
  arg = call.args[0]
  pat = case.pattern
  if _is_bare_wildcard(pat):
    return ast.dump(arg) == ast.dump(subject)
  if (
      isinstance(pat, ast.MatchAs)
      and pat.name is not None
      and (pat.pattern is None or _is_bare_wildcard(pat.pattern))
  ):
    return isinstance(arg, ast.Name) and arg.id == pat.name
  return False


def _is_raise_wildcard_case(case: ast.match_case) -> bool:
  return (
      case.guard is None
      and len(case.body) == 1
      and isinstance(case.body[0], ast.Raise)
      and _is_bare_wildcard(case.pattern)
  )


def _has_exhaustive_tail(node: ast.Match) -> bool:
  if not node.cases:
    return False
  tail = node.cases[-1]
  return _is_assert_never_case(tail, node.subject) or (
      isinstance(node.subject, ast.Tuple) and _is_raise_wildcard_case(tail)
  )


def _is_validation_func(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
  return node.name == "__post_init__" or node.name.startswith("_validate")


def _assigned_names(target: ast.AST) -> list[str]:
  return [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]


def _param_names(args: ast.arguments) -> set[str]:
  names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
  if args.vararg is not None:
    names.add(args.vararg.arg)
  if args.kwarg is not None:
    names.add(args.kwarg.arg)
  return names


class _HotControlFlowVisitor(ast.NodeVisitor):
  """Collects disallowed compile-time branches in a hot module.

  Allows boolean names or attributes, `is [not] None`, non-literal `min`/`max`
  clamps, and exhaustive `match` statements ending in `assert_never` (or
  `case _: raise` for tuple subjects).
  """

  def __init__(
      self,
      source: str,
      *,
      skip_qualnames: frozenset[str] = frozenset(),
      param_cold_methods: Mapping[str, str | None] | None = None,
  ) -> None:
    self._source = source
    self._skip_qualnames = skip_qualnames
    self._param_cold_methods: Mapping[str, str | None] = (
        {} if param_cold_methods is None else param_cold_methods
    )
    self._scope: list[str] = []
    # Tracks locals assigned from non-`None` comparisons so `flag = x >= 64`
    # cannot flow into `if`, `match` guards, or Python `not`/`and`/`or`.
    self._compare_vars: set[str] = set()
    self._checked_bool_nodes: set[int] = set()
    self.violations: list[_Violation] = []

  def _add(
      self, node: ast.expr | ast.stmt | ast.pattern, category: _Category
  ) -> None:
    qualname = ".".join(self._scope) if self._scope else "<module>"
    line = ast_test_lib.first_source_line(
        self._source, node, fallback=type(node).__name__
    )
    self.violations.append((node.lineno, qualname, category.value, line))

  def _is_compare_derived(self, expr: ast.expr) -> bool:
    match expr:
      case ast.Compare():
        return not _is_none_check(expr)
      case ast.Name(id=name):
        return name in self._compare_vars
      case ast.UnaryOp(op=ast.Not(), operand=inner):
        return self._is_compare_derived(inner)
      case ast.BoolOp(values=vals):
        return any(self._is_compare_derived(v) for v in vals)
      case _:
        return False

  def _check_cond(self, expr: ast.expr, *, cats: _CondCategories) -> None:
    match expr:
      case ast.Name(id=name):
        if name in self._compare_vars:
          self._add(expr, cats.compare_var)
      case ast.Attribute():
        pass
      case ast.Compare():
        if not _is_none_check(expr):
          self._add(expr, cats.compare)
      case ast.UnaryOp(op=ast.Not(), operand=inner):
        self._checked_bool_nodes.add(id(expr))
        self._check_cond(inner, cats=cats)
      case ast.BoolOp(values=vals):
        self._checked_bool_nodes.add(id(expr))
        for val in vals:
          self._check_cond(val, cats=cats)
      case ast.Call():
        self._add(expr, cats.call)
      case _:
        self._add(expr, cats.other)

  def _visit_scoped(
      self,
      args: ast.arguments,
      nodes: Sequence[ast.AST],
      name: str | None = None,
  ) -> None:
    saved = self._compare_vars
    self._compare_vars = saved - _param_names(args)
    if name is not None:
      self._scope.append(name)
    for child in nodes:
      self.visit(child)
    if name is not None:
      self._scope.pop()
    self._compare_vars = saved

  def _check_assign(
      self, node: ast.stmt, targets: Sequence[ast.AST], value: ast.expr
  ) -> None:
    self.visit(value)
    if (
        isinstance(value, ast.Compare)
        and not _is_none_check(value)
        and _has_nontrivial_literal(value)
    ):
      self._add(node, _Category.ASSIGN_COMPARE_LITERAL)
    derived = self._is_compare_derived(value)
    for target in targets:
      names = _assigned_names(target)
      if derived:
        self._compare_vars.update(names)
      else:
        self._compare_vars.difference_update(names)

  def _check_match_case(
      self, case: ast.match_case, *, is_trailing: bool
  ) -> None:
    is_wild = (
        isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None
    )
    if is_wild and case.guard is None:
      if not is_trailing:
        self._add(case.pattern, _Category.MATCH_WILDCARD)
    elif not is_wild and not _is_allowed_pattern(case.pattern):
      self._add(case.pattern, _Category.MATCH_PATTERN)
    if case.guard is not None:
      self._check_cond(case.guard, cats=_MATCH_GUARD_CATS)
      self.visit(case.guard)
    for stmt in case.body:
      self.visit(stmt)

  # pylint: disable=invalid-name  # Required by ast.NodeVisitor dispatch.
  def visit_Assert(self, node: ast.Assert) -> None:
    del node

  def visit_ClassDef(self, node: ast.ClassDef) -> None:
    self._scope.append(node.name)
    for stmt in node.body:
      self.visit(stmt)
    self._scope.pop()

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    qualname = ".".join((*self._scope, node.name))
    if not _is_validation_func(node) and qualname not in self._skip_qualnames:
      self._visit_scoped(node.args, node.body, name=node.name)

  def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
    qualname = ".".join((*self._scope, node.name))
    if not _is_validation_func(node) and qualname not in self._skip_qualnames:
      self._visit_scoped(node.args, node.body, name=node.name)

  def visit_Lambda(self, node: ast.Lambda) -> None:
    self._visit_scoped(node.args, (node.body,))

  def visit_Assign(self, node: ast.Assign) -> None:
    self._check_assign(node, node.targets, node.value)

  def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
    if node.value is not None:
      self._check_assign(node, (node.target,), node.value)

  def visit_If(self, node: ast.If) -> None:
    if (
        not node.orelse
        and len(node.body) == 1
        and isinstance(node.body[0], ast.Raise)
    ):
      self._add(node, _Category.IF_RAISE)
      return
    self._check_cond(node.test, cats=_IF_CATS)
    self.visit(node.test)
    for stmt in (*node.body, *node.orelse):
      self.visit(stmt)

  def visit_IfExp(self, node: ast.IfExp) -> None:
    self._check_cond(node.test, cats=_IF_CATS)
    self.generic_visit(node)

  def visit_Match(self, node: ast.Match) -> None:
    if (
        isinstance(node.subject, ast.Name)
        and node.subject.id in self._compare_vars
    ):
      self._add(node, _Category.MATCH_COMPARE_VAR)
    self.visit(node.subject)
    has_exhaust = _has_exhaustive_tail(node)
    if not has_exhaust:
      self._add(node, _Category.MATCH_NOT_EXHAUSTIVE)
    checked = node.cases[:-1] if has_exhaust else node.cases
    for idx, case in enumerate(checked):
      self._check_match_case(case, is_trailing=idx == len(checked) - 1)

  def visit_Call(self, node: ast.Call) -> None:
    if _has_nontrivial_minmax_arg(node):
      self._add(node, _Category.MINMAX_LITERAL)
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in self._param_cold_methods
        and self._param_cold_methods[node.func.attr]
        != ".".join(self._scope[:2])
    ):
      self._add(node, _Category.COLD_METHOD_CALL)
    self.generic_visit(node)

  def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
    # JAX tracers require `jnp.logical_not`, so Python `not` on a comparison
    # variable marks a Python-bool branch input (e.g. `copy_out=not flag`).
    if (
        id(node) not in self._checked_bool_nodes
        and isinstance(node.op, ast.Not)
        and self._is_compare_derived(node.operand)
    ):
      self._add(node, _Category.BOOL_OP_COMPARE_VAR)
      return
    self.generic_visit(node)

  def visit_BoolOp(self, node: ast.BoolOp) -> None:
    if id(node) not in self._checked_bool_nodes and any(
        self._is_compare_derived(v) for v in node.values
    ):
      self._add(node, _Category.BOOL_OP_COMPARE_VAR)
      return
    self.generic_visit(node)

  def visit_While(self, node: ast.While) -> None:
    self._add(node, _Category.PYTHON_WHILE)
    self.generic_visit(node)

  def visit_comprehension(self, node: ast.comprehension) -> None:
    if node.ifs:
      self._add(node.ifs[0], _Category.COMP_IF)
    self.generic_visit(node)

  def visit_Try(self, node: ast.Try) -> None:
    self._add(node, _Category.TRY_EXCEPT)
    self.generic_visit(node)

  def visit_TryStar(self, node: ast.TryStar) -> None:
    self._add(node, _Category.TRY_EXCEPT)
    self.generic_visit(node)

  # pylint: enable=invalid-name


def find_hot_violations(
    source: str,
    *,
    tree: ast.Module | None = None,
    skip_qualnames: frozenset[str] = frozenset(),
    param_cold_methods: Mapping[str, str | None] | None = None,
) -> list[_Violation]:
  """Returns sorted `(lineno, qualname, category, line)` for a module."""
  visitor = _HotControlFlowVisitor(
      source,
      skip_qualnames=skip_qualnames,
      param_cold_methods=param_cold_methods,
  )
  visitor.visit(ast.parse(source) if tree is None else tree)
  return sorted(visitor.violations)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CallGraph:
  """Parsed definitions and static reverse caller/constructor edges."""

  trees: dict[str, ast.Module]
  functions: dict[_SymbolKey, ast.FunctionDef]
  classes: dict[_SymbolKey, ast.ClassDef]
  class_methods: dict[_SymbolKey, dict[str, ast.FunctionDef]]
  method_owners: dict[str, set[_SymbolKey]]
  fn_callers: dict[_SymbolKey, set[_SymbolKey]]
  cls_ctors: dict[_SymbolKey, set[_SymbolKey]]
  attr_calls: dict[str, set[_SymbolKey]]


def _has_decorator(node: ast.FunctionDef, *kinds: type[Any]) -> bool:
  names = {kind.__name__ for kind in kinds}
  return any(
      isinstance(dec, ast.Name) and dec.id in names
      for dec in node.decorator_list
  )


def _is_frozen_dataclass(node: ast.ClassDef) -> bool:
  for dec in node.decorator_list:
    if isinstance(dec, ast.Call) and ast_test_lib.is_dataclass_decorator(dec):
      if any(
          kw.arg == "frozen"
          and isinstance(kw.value, ast.Constant)
          and isinstance(kw.value.value, bool)
          and kw.value.value
          for kw in dec.keywords
      ):
        return True
  return False


def _extra_param_count(node: ast.FunctionDef) -> int:
  args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
  return (
      sum(arg.arg not in ("self", "cls") for arg in args)
      + int(node.args.vararg is not None)
      + int(node.args.kwarg is not None)
  )


def _module_name(rel_path: str) -> str:
  """Converts a package-relative file path to a dotted module name."""
  return ".".join(pathlib.PurePosixPath(rel_path).with_suffix("").parts)


def _add_import_from(
    stmt: ast.ImportFrom,
    known: Collection[str],
    prefix: str,
    out: _ModuleImports,
) -> None:
  root = prefix.removesuffix(".")
  mod = stmt.module or ""
  if mod != root and not mod.startswith(prefix):
    return
  base = "" if mod == root else mod.removeprefix(prefix)
  for alias in stmt.names:
    cand = f"{base}.{alias.name}" if base else alias.name
    if cand in known:
      out[alias.asname or alias.name] = (cand, None)
    elif base and base in known:
      out[alias.asname or alias.name] = (base, alias.name)


def _parse_imports(
    tree: ast.Module, known: Collection[str], prefix: str
) -> _ModuleImports:
  """Maps local import names to `(module, sym_or_none)` within `prefix`."""
  out: _ModuleImports = {}
  for stmt in tree.body:
    if isinstance(stmt, ast.ImportFrom):
      _add_import_from(stmt, known, prefix, out)
  return out


def _walk_runtime(node: ast.AST) -> Iterator[ast.AST]:
  """Yields runtime AST nodes under `node`, skipping type annotations."""
  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
    for stmt in node.body:
      yield from _walk_runtime(stmt)
    return
  yield node
  for field, val in ast.iter_fields(node):
    if field in ("annotation", "returns"):
      continue
    for item in val if isinstance(val, list) else (val,):
      if isinstance(item, ast.AST):
        yield from _walk_runtime(item)


def _resolve_attr(
    graph: _CallGraph,
    imports: _ModuleImports,
    mod: str,
    cur_cls: str | None,
    name: str,
    attr: str,
) -> tuple[_SymbolKey | None, tuple[_SymbolKey, str] | None]:
  if name in ("cls", "self") and cur_cls is not None:
    return None, ((mod, cur_cls), attr)
  if name in imports:
    tm, sym = imports[name]
    return ((tm, attr), None) if sym is None else (None, ((tm, sym), attr))
  if (mod, name) in graph.classes:
    return None, ((mod, name), attr)
  return None, None


def _lookup_symbol(
    graph: _CallGraph, ref: _SymbolKey, *, is_call: bool
) -> tuple[_SymbolKey | None, _SymbolKey | None]:
  if is_call and ref in graph.classes:
    post = (ref[0], f"{ref[1]}.__post_init__")
    return (post if post in graph.functions else None), ref
  return (ref if ref in graph.functions else None), None


def _lookup_member(
    graph: _CallGraph, cls_key: _SymbolKey, attr: str, *, is_call: bool
) -> tuple[_SymbolKey | None, _SymbolKey | None]:
  method = graph.class_methods.get(cls_key, {}).get(attr)
  if method is None:
    return None, None
  cls = cls_key if is_call and _has_decorator(method, classmethod) else None
  return (cls_key[0], f"{cls_key[1]}.{attr}"), cls


def _resolve_target(
    graph: _CallGraph,
    imports: _ModuleImports,
    mod: str,
    cur_cls: str | None,
    expr: ast.expr,
    *,
    is_call: bool,
) -> tuple[_SymbolKey | None, _SymbolKey | None]:
  """Resolves `expr` to at most one `(fn_key, constructed_cls_key)`."""
  sym_ref, member_ref = None, None
  match expr:
    case ast.Name(id=name):
      tm, sym = (
          (mod, cur_cls)
          if name in ("cls", "self") and cur_cls is not None
          else imports.get(name, (mod, name))
      )
      sym_ref = None if sym is None else (tm, sym)
    case ast.Attribute(value=ast.Name(id=name), attr=attr):
      sym_ref, member_ref = _resolve_attr(
          graph, imports, mod, cur_cls, name, attr
      )
    case ast.Attribute(
        value=ast.Attribute(value=ast.Name(id=name), attr=mid), attr=attr
    ):
      imported = imports.get(name)
      if imported is not None and imported[1] is None:
        member_ref = ((imported[0], mid), attr)
  if sym_ref is not None:
    return _lookup_symbol(graph, sym_ref, is_call=is_call)
  if member_ref is not None:
    return _lookup_member(graph, member_ref[0], member_ref[1], is_call=is_call)
  return None, None


def _build_call_graph(
    module_sources: Sequence[tuple[str, str]], package_prefix: str
) -> _CallGraph:
  """Builds parsed definitions and reverse caller/constructor edges."""
  known = {mod for mod, _ in module_sources}
  trees = {mod: ast.parse(src) for mod, src in module_sources}
  imports: dict[str, _ModuleImports] = {
      mod: _parse_imports(tree, known, package_prefix)
      for mod, tree in trees.items()
  }
  graph = _CallGraph(
      trees=trees,
      functions={},
      classes={},
      class_methods={},
      method_owners=collections.defaultdict(set),
      fn_callers=collections.defaultdict(set),
      cls_ctors=collections.defaultdict(set),
      attr_calls=collections.defaultdict(set),
  )
  for mod, tree in trees.items():
    for stmt in tree.body:
      if isinstance(stmt, ast.FunctionDef):
        graph.functions[(mod, stmt.name)] = stmt
      elif isinstance(stmt, ast.ClassDef):
        cls_key = (mod, stmt.name)
        graph.classes[cls_key] = stmt
        methods = {
            item.name: item
            for item in stmt.body
            if isinstance(item, ast.FunctionDef)
        }
        graph.class_methods[cls_key] = methods
        for name, item in methods.items():
          graph.functions[(mod, f"{stmt.name}.{name}")] = item
          graph.method_owners[name].add(cls_key)
  for fn_key, node in graph.functions.items():
    _record_function_edges(graph, imports[fn_key[0]], fn_key, node)
  return graph


def _record_node_edge(
    graph: _CallGraph,
    imports: _ModuleImports,
    fn_key: _SymbolKey,
    cur_cls: str | None,
    sub: ast.AST,
) -> None:
  is_call = isinstance(sub, ast.Call)
  expr = sub.func if is_call else sub
  if not isinstance(expr, (ast.Name, ast.Attribute)):
    return
  mod = fn_key[0]
  fn_t, cls_t = _resolve_target(
      graph, imports, mod, cur_cls, expr, is_call=is_call
  )
  if fn_t is not None and fn_t != fn_key:
    graph.fn_callers[fn_t].add(fn_key)
  if cls_t is not None and cls_t != (mod, cur_cls):
    graph.cls_ctors[cls_t].add(fn_key)
  if is_call and isinstance(expr, ast.Attribute):
    graph.attr_calls[expr.attr].add(fn_key)


def _record_function_edges(
    graph: _CallGraph,
    imports: _ModuleImports,
    fn_key: _SymbolKey,
    node: ast.FunctionDef,
) -> None:
  qualname = fn_key[1]
  cur_cls = qualname.partition(".")[0] if "." in qualname else None
  for sub in _walk_runtime(node):
    _record_node_edge(graph, imports, fn_key, cur_cls, sub)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PolicyScope:
  """Scanned package layout used to validate a `ColdEntries` tree."""

  roles_by_pkg: Mapping[str, frozenset[_Role]]
  shared_pkg: str | None
  package_prefix: str


def _relative_module(entry: Callable[..., Any], package_prefix: str) -> str:
  mod = entry.__module__
  if not mod.startswith(package_prefix):
    raise ValueError(f"Cold entry {entry!r} is outside {package_prefix}.")
  return mod.removeprefix(package_prefix)


def _entry_key(
    entry: Callable[..., Any],
    *,
    package_prefix: str = _ROUTING_MOE_PREFIX,
) -> _EntryKey:
  rel_mod = _relative_module(entry, package_prefix)
  name, sep, attr = entry.__qualname__.partition(".")
  return (rel_mod, name, attr if sep else None)


def _nearest_registered_ancestor(
    pkg: str, registered: Collection[str]
) -> str | None:
  ancestor = pkg.rpartition(".")[0]
  while ancestor:
    if ancestor in registered:
      return ancestor
    ancestor = ancestor.rpartition(".")[0]
  return None


def _parse_role_entry(
    role: _Role, entry: Callable[..., Any], scope: _PolicyScope
) -> tuple[str, _EntryKey]:
  rel_mod = _relative_module(entry, scope.package_prefix)
  pkg, has_pkg, mod_name = rel_mod.rpartition(".")
  if not has_pkg:
    raise ValueError(f"Cold entry {rel_mod!r} must live inside a package.")
  if pkg == scope.shared_pkg:
    raise ValueError(
        f"Cold entry {rel_mod!r} from shared package {pkg!r} belongs in"
        " SHARED_COLD_ENTRIES."
    )
  if mod_name != role.value:
    raise ValueError(
        f"Role {role.value!r} entry {rel_mod!r} must be defined in module"
        f" {role.value!r}."
    )
  return pkg, _entry_key(entry, package_prefix=scope.package_prefix)


def _resolve_node_roles(
    node: control_flow_policy.ColdEntries,
    *,
    parent_pkg: str | None,
    scope: _PolicyScope,
) -> tuple[str, dict[_Role, _EntryKey]]:
  role_entries = (
      (_Role.SPEC, node.spec),
      (_Role.PLAN, node.plan),
      (_Role.CONFIG, node.config),
  )
  own_roles: dict[_Role, _EntryKey] = {}
  own_packages: set[str] = set()
  for role, entry in role_entries:
    if entry is None:
      continue
    pkg, key = _parse_role_entry(role, entry, scope)
    own_roles[role] = key
    own_packages.add(pkg)

  if not own_roles:
    location = (
        f"under {parent_pkg!r}" if parent_pkg is not None else "at top level"
    )
    role_list = ", ".join(role.value for role in _Role)
    raise ValueError(
        f"ColdEntries {location} must set at least one of: {role_list}."
    )
  if len(own_packages) > 1:
    raise ValueError(
        f"ColdEntries roles span multiple packages: {sorted(own_packages)}."
    )
  return next(iter(own_packages)), own_roles


def _collect_policy_node(
    node: control_flow_policy.ColdEntries,
    *,
    parent_pkg: str | None,
    inherited_roles: frozenset[_Role],
    scope: _PolicyScope,
    parent_by_pkg: dict[str, str | None],
    entries: list[_EntryKey],
) -> None:
  pkg, own_roles = _resolve_node_roles(node, parent_pkg=parent_pkg, scope=scope)
  if pkg in parent_by_pkg:
    raise ValueError(f"Duplicate ColdEntries for package {pkg!r}.")

  is_top_level = "." not in pkg
  if parent_pkg is None and not is_top_level:
    raise ValueError(
        f"Nested package {pkg!r} must be listed under its ancestor's children,"
        " not at top level."
    )
  is_strict_descendant = parent_pkg is not None and pkg.startswith(
      f"{parent_pkg}."
  )
  if parent_pkg is not None and not is_strict_descendant:
    raise ValueError(
        f"Package {pkg!r} is not nested under parent package {parent_pkg!r}."
    )

  expected_roles = scope.roles_by_pkg.get(pkg, frozenset())
  missing_modules = sorted(
      role.value for role in expected_roles - own_roles.keys()
  )
  if missing_modules:
    raise ValueError(
        f"Package {pkg!r} must declare ColdEntries for existing modules:"
        f" {missing_modules}."
    )
  unexpected_modules = sorted(
      role.value for role in own_roles.keys() - expected_roles
  )
  if unexpected_modules:
    raise ValueError(
        f"Package {pkg!r} declares ColdEntries for missing modules:"
        f" {unexpected_modules}."
    )

  # Roots start with empty `inherited_roles`, so requiring all three effective
  # roles enforces a complete triplet at the root without a separate rule.
  effective_roles = inherited_roles | own_roles.keys()
  missing_roles = [role.value for role in _Role if role not in effective_roles]
  if missing_roles:
    raise ValueError(
        f"Package {pkg!r} is missing required roles (not defined or inherited):"
        f" {missing_roles}."
    )

  parent_by_pkg[pkg] = parent_pkg
  entries.extend(own_roles.values())
  for child in node.children:
    _collect_policy_node(
        child,
        parent_pkg=pkg,
        inherited_roles=frozenset(effective_roles),
        scope=scope,
        parent_by_pkg=parent_by_pkg,
        entries=entries,
    )


def _collect_shared_entries(
    shared: Sequence[Callable[..., Any]],
    *,
    known_modules: Collection[str],
    package_prefix: str,
) -> tuple[str | None, list[_EntryKey]]:
  entries: list[_EntryKey] = []
  seen: set[_EntryKey] = set()
  shared_packages: set[str] = set()
  for entry in shared:
    rel_mod = _relative_module(entry, package_prefix)
    pkg, has_pkg, _ = rel_mod.rpartition(".")
    is_top_level = bool(has_pkg) and "." not in pkg
    if not is_top_level:
      raise ValueError(
          f"Shared cold entry {rel_mod!r} must live in a top-level package."
      )
    if rel_mod not in known_modules:
      raise ValueError(
          f"Shared cold entry {entry!r} references unknown module {rel_mod!r}."
      )
    key = _entry_key(entry, package_prefix=package_prefix)
    if key in seen:
      raise ValueError(f"Duplicate shared cold entry {key}.")
    seen.add(key)
    shared_packages.add(pkg)
    entries.append(key)
  if len(shared_packages) > 1:
    raise ValueError(
        "SHARED_COLD_ENTRIES span multiple packages:"
        f" {sorted(shared_packages)}."
    )
  return next(iter(shared_packages), None), entries


def resolve_cold_entries(
    roots: Sequence[control_flow_policy.ColdEntries],
    shared: Sequence[Callable[..., Any]],
    modules: Iterable[str],
    *,
    package_prefix: str = _ROUTING_MOE_PREFIX,
) -> tuple[_EntryKey, ...]:
  """Validates `ColdEntries` trees and `shared` entries, returning flat keys."""
  known_modules = frozenset(modules)
  role_by_name = {role.value: role for role in _Role}
  roles_mutable: dict[str, set[_Role]] = collections.defaultdict(set)
  for rel_mod in known_modules:
    pkg, has_pkg, mod_name = rel_mod.rpartition(".")
    if not has_pkg:
      raise ValueError(f"Module {rel_mod!r} must live inside a package.")
    role = role_by_name.get(mod_name)
    if role is not None:
      roles_mutable[pkg].add(role)

  shared_pkg, shared_entries = _collect_shared_entries(
      shared, known_modules=known_modules, package_prefix=package_prefix
  )
  scope = _PolicyScope(
      roles_by_pkg={
          pkg: frozenset(roles) for pkg, roles in roles_mutable.items()
      },
      shared_pkg=shared_pkg,
      package_prefix=package_prefix,
  )
  parent_by_pkg: dict[str, str | None] = {}
  entries: list[_EntryKey] = []
  for root in roots:
    _collect_policy_node(
        root,
        parent_pkg=None,
        inherited_roles=frozenset(),
        scope=scope,
        parent_by_pkg=parent_by_pkg,
        entries=entries,
    )

  for pkg, declared_parent in parent_by_pkg.items():
    nearest_ancestor = _nearest_registered_ancestor(pkg, parent_by_pkg)
    if nearest_ancestor != declared_parent:
      raise ValueError(
          f"Package {pkg!r} is nested under {declared_parent!r}, expected"
          f" nearest registered ancestor {nearest_ancestor!r}."
      )

  expected_packages = {
      pkg for pkg in scope.roles_by_pkg if pkg != scope.shared_pkg
  }
  missing_packages = sorted(expected_packages - parent_by_pkg.keys())
  if missing_packages:
    role_names = "/".join(role.value for role in _Role)
    raise ValueError(
        f"Packages with {role_names} modules missing from COLD_ENTRIES:"
        f" {missing_packages}."
    )

  entries.extend(shared_entries)
  return tuple(entries)


def _activate_class(
    graph: _CallGraph,
    cls_key: _SymbolKey,
    entry_attr: str | None,
    cold_classes: set[_SymbolKey],
    cold_fns: set[_SymbolKey],
) -> None:
  if not _is_frozen_dataclass(graph.classes[cls_key]):
    raise ValueError(f"Cold class {cls_key} must be `@dataclass(frozen=True)`.")
  cold_classes.add(cls_key)
  mod, cls_name = cls_key
  for attr in ("__post_init__", entry_attr):
    if attr is None:
      continue
    target = (mod, f"{cls_name}.{attr}")
    if target in graph.functions:
      cold_fns.add(target)
    elif attr == entry_attr and attr != object.__init__.__name__:
      raise ValueError(f"Missing entry method {target}.")
  for name, method in graph.class_methods[cls_key].items():
    if _has_decorator(method, property):
      cold_fns.add((mod, f"{cls_name}.{name}"))


def _collect_param_cold_methods(
    graph: _CallGraph, cold_classes: set[_SymbolKey]
) -> dict[str, _SymbolKey]:
  result: dict[str, _SymbolKey] = {}
  for cls_key in cold_classes:
    for name, method in graph.class_methods[cls_key].items():
      if (
          name.startswith("_")
          or _has_decorator(method, property, classmethod, staticmethod)
          or _extra_param_count(method) == 0
      ):
        continue
      if graph.method_owners[name] != {cls_key}:
        raise ValueError(
            f"Parameterized cold method `{name}` collides across"
            f" {sorted(graph.method_owners[name])}."
        )
      result[name] = (cls_key[0], f"{cls_key[1]}.{name}")
  return result


def _is_cold_fn(
    graph: _CallGraph,
    fn_key: _SymbolKey,
    cold_fns: set[_SymbolKey],
    param_cold: Mapping[str, _SymbolKey],
) -> bool:
  name = fn_key[1].rpartition(".")[2] if "." in fn_key[1] else ""
  extra = (
      graph.attr_calls.get(name, frozenset()) - {fn_key}
      if param_cold.get(name) == fn_key
      else frozenset()
  )
  callers = graph.fn_callers.get(fn_key, set()) | extra
  return bool(callers) and callers <= cold_fns


def _seed_entries(
    graph: _CallGraph, entries: Sequence[_EntryKey]
) -> tuple[set[_SymbolKey], set[_SymbolKey]]:
  cold_fns: set[_SymbolKey] = set()
  cold_classes: set[_SymbolKey] = set()
  for mod, name, attr in entries:
    key = (mod, name)
    if attr is None and key in graph.functions:
      cold_fns.add(key)
    elif attr is not None and key in graph.classes:
      _activate_class(graph, key, attr, cold_classes, cold_fns)
    else:
      raise ValueError(f"Missing cold entry {(mod, name, attr)}.")
  return cold_fns, cold_classes


def find_cold_symbols(
    module_sources: Sequence[tuple[str, str]],
    entries: Sequence[_EntryKey],
    *,
    package_prefix: str = _ROUTING_MOE_PREFIX,
) -> tuple[dict[str, ast.Module], set[_SymbolKey], dict[str, _SymbolKey]]:
  """Propagates coldness from `entries` to exclusively cold helpers/classes."""
  graph = _build_call_graph(module_sources, package_prefix)
  cold_fns, cold_classes = _seed_entries(graph, entries)

  while True:
    param_cold = _collect_param_cold_methods(graph, cold_classes)
    new_fns = {
        fn for fn in graph.functions
        if fn not in cold_fns and _is_cold_fn(graph, fn, cold_fns, param_cold)
    }
    cold_fns |= new_fns
    new_classes = [
        cls for cls, node in graph.classes.items()
        if cls not in cold_classes
        and _is_frozen_dataclass(node)
        and (ctors := graph.cls_ctors.get(cls))
        and ctors <= cold_fns
    ]
    for cls in new_classes:
      _activate_class(graph, cls, None, cold_classes, cold_fns)
    if not new_fns and not new_classes:
      return graph.trees, cold_fns, param_cold


def diff_ratchet(
    violations: Sequence[_FullViolation],
    baseline: Mapping[_RatchetKey, int],
) -> tuple[
    dict[_RatchetKey, tuple[int, int, list[_FullViolation]]],
    list[tuple[_RatchetKey, int, int]],
]:
  """Returns `baseline` increases and stale entries for `violations`."""
  by_key: dict[_RatchetKey, list[_FullViolation]] = collections.defaultdict(
      list
  )
  for entry in violations:
    by_key[(entry[0], entry[2], entry[3])].append(entry)
  excess = {
      key: (len(entries), baseline.get(key, 0), entries)
      for key, entries in sorted(by_key.items())
      if len(entries) > baseline.get(key, 0)
  }
  stale = sorted(
      (key, expected, len(by_key.get(key, ())))
      for key, expected in baseline.items()
      if expected <= 0 or len(by_key.get(key, ())) < expected
  )
  return excess, stale


def _format_category_help(categories: Iterable[str]) -> list[str]:
  """Formats deduplicated guidance cards for triggered categories."""
  active = set(categories)
  lines = ["", "How to fix:"]
  for group, card in _HELP_GROUPS:
    matched = [cat.value for cat in group if cat.value in active]
    if not matched:
      continue
    lines.append(f"  [{', '.join(matched)}]")
    lines.append(f"  Why: {card.why}")
    lines.append("  Fix:")
    lines.extend(f"    - {item}" for item in card.fix)
    lines.append("")
  return lines


def _format_excess_errors(
    excess: Mapping[_RatchetKey, tuple[int, int, list[_FullViolation]]],
) -> list[str]:
  """Formats hot-path ratchet increases with triggered remediation cards."""
  lines = [_HOT_HEADER, ""]
  for key, (actual, expected, entries) in excess.items():
    lines.append(f"  {key}: {actual} (baseline {expected})")
    lines.extend(
        f"    {rel}:{lineno}: {line}" for rel, lineno, _, _, line in entries
    )
  lines.extend(_format_category_help(cat for _, _, cat in excess))
  lines.append(_HOT_FOOTER)
  return lines


def _format_stale_errors(
    stale: Sequence[tuple[_RatchetKey, int, int]],
) -> list[str]:
  """Formats stale policy entries that can be lowered or removed."""
  lines = [
      "Stale HOT_WONT_FIX/HOT_DEBT entries in test/ast/control_flow_policy.py"
      " (lower or remove to keep the ratchet tight):"
  ]
  for key, expected, actual in stale:
    action = "remove entry" if actual == 0 else f"lower to {actual}"
    lines.append(f"  {key}: baseline {expected}, actual {actual} ({action})")
  return lines


class _SampleMode(enum.StrEnum):
  A = "a"
  B = "b"


def _fake_entry(module: str) -> Callable[..., Any]:
  def _fn():
    pass

  _fn.__module__ = module
  _fn.__qualname__ = "C.create"
  return _fn


class ControlFlowTest(parameterized.TestCase):

  def _collect_hot_violations(
      self,
      sources: Sequence[tuple[str, str]],
      entries: Sequence[_EntryKey],
      *,
      package_prefix: str = _ROUTING_MOE_PREFIX,
  ) -> list[_FullViolation]:
    module_sources = [(_module_name(rel), src) for rel, src in sources]
    trees, cold_fns, param_cold = find_cold_symbols(
        module_sources, entries, package_prefix=package_prefix
    )
    violations: list[_FullViolation] = []
    for (rel_path, source), (mod_name, _) in zip(
        sources, module_sources, strict=True
    ):
      skip = frozenset(qn for mod, qn in cold_fns if mod == mod_name)
      local_param_targets = {
          name: qn if mod == mod_name else None
          for name, (mod, qn) in param_cold.items()
      }
      for lineno, qualname, category, line in find_hot_violations(
          source,
          tree=trees[mod_name],
          skip_qualnames=skip,
          param_cold_methods=local_param_targets,
      ):
        violations.append((rel_path, lineno, qualname, category, line))
    return violations

  def test_hot_modules_follow_control_flow_ratchet(self):
    sources = ast_test_lib.load_routing_moe_sources(self)
    entries = resolve_cold_entries(
        control_flow_policy.COLD_ENTRIES,
        control_flow_policy.SHARED_COLD_ENTRIES,
        (_module_name(rel) for rel, _ in sources),
    )
    violations = self._collect_hot_violations(sources, entries)
    wont_fix = control_flow_policy.HOT_WONT_FIX
    debt = control_flow_policy.HOT_DEBT
    overlap = sorted(wont_fix.keys() & debt.keys())
    self.assertEmpty(
        overlap, msg=f"Keys in both HOT_WONT_FIX and HOT_DEBT: {overlap}"
    )
    excess, stale = diff_ratchet(violations, {**wont_fix, **debt})
    sections: list[str] = []
    if excess:
      sections.append("\n".join(_format_excess_errors(excess)))
    if stale:
      sections.append("\n".join(_format_stale_errors(stale)))
    if sections:
      self.fail("\n" + "\n\n".join(sections))

  def test_pyrefly_accepts_assert_never_forms(self):
    mode: _SampleMode = _SampleMode.A
    match mode:
      case _SampleMode.A:
        res1 = 1
      case _SampleMode.B:
        res1 = 2
      case _:
        typing.assert_never(mode)
    match mode:
      case _SampleMode.A:
        res2 = 1
      case _SampleMode.B:
        res2 = 2
      case _ as unreachable:
        typing.assert_never(unreachable)
    self.assertEqual((res1, res2), (1, 1))

  @parameterized.named_parameters(
      ("bool_attr", "def f(cfg):\n  if cfg.flag: return 1\n"),
      (
          "bool_ops_and_none",
          "def f(c, x):\n  return 1 if (not c.a and x is not None) else 0\n",
      ),
      (
          "assert_never_subject",
          "def f(cfg):\n  match cfg.mode:\n"
          + "    case Mode.A | Mode.B: return 1\n"
          + "    case _: typing.assert_never(cfg.mode)\n",
      ),
      (
          "assert_never_wildcard_as",
          "def f(mode):\n  match mode:\n"
          + "    case Mode.A: return 1\n    case _ as u: assert_never(u)\n",
      ),
      (
          "assert_never_bind_with_field",
          "def f(q):\n  match q:\n    case SubSpec(block_size=bs): return bs\n"
          + "    case None: return 0\n    case u: assert_never(u)\n",
      ),
      (
          "tuple_match_with_raise",
          "def f(a, b):\n  match (a, b):\n"
          + "    case (Mode.A, Space.HBM): return 1\n"
          + "    case _: raise NotImplementedError()\n",
      ),
      ("safe_minmax", "def f(x, y):\n  return min(x, y) + max(0, x - 1)\n"),
      (
          "runtime_jax_compare",
          "def f(k):\n  is_first = k == 0\n"
          + "  return lax.cond(is_first, lambda: 1, lambda: 0)\n",
      ),
      (
          "assert_and_validate",
          "def f(x):\n  assert x >= 64\n"
          + "def _validate(x):\n  if x >= 64: raise ValueError()\n"
          + "class C:\n  def __post_init__(self):\n"
          + "    if self.x > 1: raise ValueError()\n",
      ),
  )
  def test_allows_permitted_hot_constructs(self, source: str):
    self.assertEmpty(find_hot_violations(source))

  @parameterized.named_parameters(
      ("if_compare", "def f(x):\n  if x >= 64: pass\n", "if_compare"),
      ("if_call", "def f(x):\n  if isinstance(x, int): pass\n", "if_call"),
      (
          "if_raise",
          "def f(x):\n  if x.ndim != 2: raise ValueError()\n",
          "if_raise",
      ),
      (
          "temp_var_to_if",
          "def f(x):\n  big = x > 1\n  if big: pass\n",
          "if_compare_var",
      ),
      (
          "temp_var_to_not",
          "def f(x):\n  big = x > 1\n  g(flag=not big)\n",
          "bool_op_compare_var",
      ),
      (
          "assign_negative_one_compare",
          "def f(x):\n  flag = x == -1\n",
          "assign_compare_literal",
      ),
      (
          "assign_literal_compare",
          "def f(x):\n  delay = x >= 64\n",
          "assign_compare_literal",
      ),
      (
          "match_missing_assert_never",
          "def f(m):\n  match m:\n    case Mode.A: pass\n",
          "match_not_exhaustive",
      ),
      (
          "single_match_raise_rejected",
          "def f(m):\n  match m:\n    case Mode.A: pass\n"
          + "    case _: raise ValueError()\n",
          "match_not_exhaustive",
      ),
      (
          "assert_never_wrong_arg",
          "def f(m, other):\n  match m:\n    case Mode.A: pass\n"
          + "    case _: assert_never(other)\n",
          "match_not_exhaustive",
      ),
      (
          "match_literal_pattern",
          "def f(n):\n  match n:\n    case 1: pass\n"
          + "    case _ as u: assert_never(u)\n",
          "match_pattern",
      ),
      ("minmax_literal", "def f(x):\n  return max(x, 2)\n", "minmax_literal"),
      ("python_while", "def f(n):\n  while n: pass\n", "python_while"),
      ("comp_if", "def f(xs):\n  return [x for x in xs if x]\n", "comp_if"),
      (
          "try_except",
          "def f():\n  try:\n    pass\n  except Exception:\n    pass\n",
          "try_except",
      ),
      ("if_other", "def f(n):\n  if n % 2: pass\n", "if_other"),
      (
          "match_guard_compare",
          "def f(m, x):\n  match m:\n    case Mode.A if x > 1: pass\n"
          + "    case _: assert_never(m)\n",
          "match_guard_compare",
      ),
      (
          "match_guard_compare_var",
          "def f(m, x):\n  flag = x > 1\n  match m:\n"
          + "    case Mode.A if flag: pass\n    case _: assert_never(m)\n",
          "match_guard_compare_var",
      ),
      (
          "match_guard_call",
          "def f(m, x):\n  match m:\n    case Mode.A if isinstance(x, int):"
          " pass\n"
          + "    case _: assert_never(m)\n",
          "match_guard_call",
      ),
      (
          "match_guard_other",
          "def f(m, n):\n  match m:\n    case Mode.A if n % 2: pass\n"
          + "    case _: assert_never(m)\n",
          "match_guard_other",
      ),
      (
          "match_compare_var",
          "def f(x):\n  flag = x > 1\n  match flag:\n"
          + "    case _: assert_never(flag)\n",
          "match_compare_var",
      ),
  )
  def test_rejects_disallowed_hot_constructs(self, source: str, cat: str):
    cats = [c for _, _, c, _ in find_hot_violations(source)]
    self.assertIn(cat, cats)

  def test_cold_propagation_follows_exclusive_callers(self):
    sources = (
        (
            "plan.py",
            textwrap.dedent("""\
                import dataclasses
                from pkg import helper
                @dataclasses.dataclass(frozen=True)
                class Plan:
                  x: int
                  def __post_init__(self): helper.only_post_init()
                  @classmethod
                  def create(cls):
                    if helper.only_cold() > 1: return cls(x=1)
                    return cls(x=helper.shared())
            """),
        ),
        (
            "helper.py",
            textwrap.dedent("""\
                def only_post_init(): return 1 if 2 > 1 else 0
                def only_cold(): return 1 if 3 > 1 else 0
                def shared(): return 1 if 4 > 1 else 0
                def unused(): return 1 if 5 > 1 else 0
            """),
        ),
        (
            "kernel.py",
            "from pkg import helper, plan\n"
            + "def run(p: plan.Plan) -> int: return helper.shared()\n",
        ),
    )
    hits = self._collect_hot_violations(
        sources, (("plan", "Plan", "create"),), package_prefix="pkg."
    )
    self.assertEqual(
        [(m, qn, cat) for m, _, qn, cat, _ in hits],
        [
            ("helper.py", "shared", "if_compare"),
            ("helper.py", "unused", "if_compare"),
        ],
    )

  def test_cold_propagation_promotes_frozen_dataclass(self):
    sources = (
        (
            "plan.py",
            textwrap.dedent("""\
                import dataclasses
                @dataclasses.dataclass(frozen=True)
                class ColdInner:
                  x: int
                  @property
                  def big(self): return 1 if self.x > 4 else 0
                @dataclasses.dataclass(frozen=True)
                class SharedInner:
                  x: int
                  @property
                  def big(self): return 1 if self.x > 4 else 0
                @dataclasses.dataclass(frozen=True)
                class Plan:
                  a: ColdInner
                  b: SharedInner
                  @classmethod
                  def create(cls): return cls(a=ColdInner(1), b=SharedInner(2))
            """),
        ),
        (
            "kernel.py",
            "from pkg import plan\ndef run(): return plan.SharedInner(3)\n",
        ),
    )
    hits = self._collect_hot_violations(
        sources, (("plan", "Plan", "create"),), package_prefix="pkg."
    )
    self.assertEqual(
        [(m, qn, cat) for m, _, qn, cat, _ in hits],
        [("plan.py", "SharedInner.big", "if_compare")],
    )

  def test_cold_propagation_tracks_parameterized_methods(self):
    sources = (
        (
            "cfg.py",
            textwrap.dedent("""\
                import dataclasses
                @dataclasses.dataclass(frozen=True)
                class Cfg:
                  inner: object
                  def cold_query(self, n): return 1 if n > 2 else 0
                  def hot_query(self, n): return self.inner.hot_query(n)
            """),
        ),
        (
            "plan.py",
            textwrap.dedent("""\
                import dataclasses
                from pkg import cfg
                @dataclasses.dataclass(frozen=True)
                class Plan:
                  x: int
                  @classmethod
                  def create(cls, c: cfg.Cfg): return cls(x=c.cold_query(3))
            """),
        ),
        (
            "kernel.py",
            "from pkg import cfg\ndef run(c: cfg.Cfg): return c.hot_query(3)\n",
        ),
    )
    hits = self._collect_hot_violations(
        sources,
        (("cfg", "Cfg", "__init__"), ("plan", "Plan", "create")),
        package_prefix="pkg.",
    )
    self.assertEqual(
        [(m, qn, cat) for m, _, qn, cat, _ in hits],
        [("kernel.py", "run", "cold_method_call")],
    )

  def test_cold_entry_rejects_unfrozen_dataclass(self):
    src = "import dataclasses\n@dataclasses.dataclass\nclass M:\n  x: int\n"
    with self.assertRaisesRegex(ValueError, "frozen=True"):
      find_cold_symbols(
          (("plan", src),),
          (("plan", "M", "__init__"),),
          package_prefix="pkg.",
      )

  def test_ratchet_detects_excess_and_stale_entries(self):
    k1 = ("a.py", "f", "if_compare")
    k2 = ("b.py", "g", "if_raise")
    violations: list[_FullViolation] = [
        ("a.py", 10, "f", "if_compare", "x > 1"),
        ("a.py", 12, "f", "if_compare", "y > 1"),
    ]
    excess, stale = diff_ratchet(violations, {k1: 1, k2: 1})
    self.assertEqual(list(excess), [k1])
    self.assertEqual(stale, [(k2, 1, 0)])
    self.assertEqual(diff_ratchet(violations, {k1: 2}), ({}, []))

  def test_every_category_has_help_card(self):
    listed: list[_Category] = []
    for group, _ in _HELP_GROUPS:
      listed.extend(group)
    self.assertLen(listed, len(set(listed)), msg="Duplicate category in help.")
    self.assertEqual(set(listed), set(_Category))

  def test_format_category_help_deduplicates_groups(self):
    rendered = "\n".join(
        _format_category_help(
            [_Category.IF_COMPARE.value, _Category.BOOL_OP_COMPARE_VAR.value]
        )
    )
    self.assertEqual(rendered.count("Why:"), 1)
    self.assertIn("[if_compare, bool_op_compare_var]", rendered)
    self.assertNotIn("match_guard_compare", rendered)

  def test_format_ratchet_errors(self):
    key = ("a.py", "f", "if_compare")
    excess = {key: (2, 1, [("a.py", 10, "f", "if_compare", "x > 1")])}
    excess_text = "\n".join(_format_excess_errors(excess))
    self.assertIn(_HOT_HEADER, excess_text)
    self.assertIn(f"{key}: 2 (baseline 1)", excess_text)
    self.assertIn("a.py:10: x > 1", excess_text)
    self.assertIn("[if_compare]", excess_text)
    self.assertIn(_HOT_FOOTER, excess_text)

    stale_text = "\n".join(
        _format_stale_errors([
            (("a.py", "f", "if_compare"), 2, 0),
            (("b.py", "g", "if_raise"), 3, 1),
        ])
    )
    self.assertIn("baseline 2, actual 0 (remove entry)", stale_text)
    self.assertIn("baseline 3, actual 1 (lower to 1)", stale_text)

  @parameterized.named_parameters(
      (
          "root_missing_role",
          (
              control_flow_policy.ColdEntries(
                  spec=_fake_entry("pkg.a.spec"), plan=_fake_entry("pkg.a.plan")
              ),
          ),
          ("a.spec", "a.plan"),
          "missing required roles.*config",
      ),
      (
          "child_repeats_parent",
          (
              control_flow_policy.ColdEntries(
                  spec=_fake_entry("pkg.a.spec"),
                  plan=_fake_entry("pkg.a.plan"),
                  config=_fake_entry("pkg.a.config"),
                  children=(
                      control_flow_policy.ColdEntries(
                          spec=_fake_entry("pkg.a.spec"),
                          config=_fake_entry("pkg.a.sub.config"),
                      ),
                  ),
              ),
          ),
          ("a.spec", "a.plan", "a.config", "a.sub.config"),
          "span multiple packages",
      ),
      (
          "skips_registered_ancestor",
          (
              control_flow_policy.ColdEntries(
                  spec=_fake_entry("pkg.a.spec"),
                  plan=_fake_entry("pkg.a.plan"),
                  config=_fake_entry("pkg.a.config"),
                  children=(
                      control_flow_policy.ColdEntries(
                          plan=_fake_entry("pkg.a.b.plan")
                      ),
                      control_flow_policy.ColdEntries(
                          config=_fake_entry("pkg.a.b.c.config")
                      ),
                  ),
              ),
          ),
          ("a.spec", "a.plan", "a.config", "a.b.plan", "a.b.c.config"),
          "nearest registered ancestor 'a.b'",
      ),
      (
          "missing_existing_module",
          (
              control_flow_policy.ColdEntries(
                  spec=_fake_entry("pkg.a.spec"),
                  plan=_fake_entry("pkg.a.plan"),
                  config=_fake_entry("pkg.a.config"),
                  children=(
                      control_flow_policy.ColdEntries(
                          config=_fake_entry("pkg.a.sub.config")
                      ),
                  ),
              ),
          ),
          ("a.spec", "a.plan", "a.config", "a.sub.plan", "a.sub.config"),
          "existing modules.*plan",
      ),
  )
  def test_resolve_cold_entries_rejects_invalid(
      self,
      roots: tuple[control_flow_policy.ColdEntries, ...],
      modules: tuple[str, ...],
      pattern: str,
  ):
    with self.assertRaisesRegex(ValueError, pattern):
      resolve_cold_entries(roots, (), modules, package_prefix="pkg.")


if __name__ == "__main__":
  absltest.main()
