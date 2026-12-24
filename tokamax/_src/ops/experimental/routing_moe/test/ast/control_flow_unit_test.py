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
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import enum
import pathlib
import typing

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src.ops.experimental.routing_moe.test.ast import ast_test_lib

type _Violation = tuple[int, str, str, str]  # (lineno, qualname, cat, line)
type _RatchetKey = tuple[str, str, str]  # (rel_path, qualname, category)
type _FullViolation = tuple[str, int, str, str, str]

_COLD_BASENAMES = frozenset({"plan.py", "spec.py"})
_TRIVIAL_LITERALS = frozenset({0, 1})


class _Category(enum.StrEnum):
  """All control-flow and config-literal violation categories."""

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
  CONFIG_COMPARE_LITERAL = "config_compare_literal"
  CONFIG_MATCH_LITERAL = "config_match_literal"
  CONFIG_MINMAX_LITERAL = "config_minmax_literal"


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
Do not raise _HOT_BASELINE for new code (only lower or remove legacy entries).
Genuine XLA/HW workarounds require an inline comment and review."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HelpCard:
  """Self-contained remediation guidance for a violation group."""

  why: str
  fix: tuple[str, ...]
  avoid: tuple[str, ...]


_HELP_COMPARE = _HelpCard(
    why="Branching on a comparison hides a tuning or structural decision.",
    fix=(
        "Tuning threshold (`tile_m >= 64`): add `bool | None` in `plan.py`.",
        "Structural fact (`num_n == 1`): precompute a `bool` on `Config`.",
        "Enum check (`mode == Mode.A`): use an exhaustive `match`.",
        "Runtime (`k == 0`): `lax.cond`, `jnp.where`, or `jnp.logical_*`.",
    ),
    avoid=(
        "Moving a tuning threshold into `config.py` or `common/`.",
        "Wrapping a static decision in `jnp.where` or a local helper.",
    ),
)

_HELP_ASSIGN_LITERAL = _HelpCard(
    why="Comparing to a literal outside `{0, 1}` embeds a threshold.",
    fix=(
        "Tuning threshold (`tile_m >= 64`): add a field in `plan.py`.",
        "Fixed HW constant: put it on `Config` or `tpu_info`.",
    ),
    avoid=(
        "Copying the threshold into `config.py` or `common/`.",
        "Obfuscating it (e.g. `8 * 8`) or returning it from a local helper.",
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
    avoid=(
        "Wrapping a check in a local helper (e.g. `if _should_delay(cfg):`).",
        "Moving the decision into `common/`.",
    ),
)

_HELP_MATCH_EXHAUSTIVE = _HelpCard(
    why="Open matches silently absorb newly added enum or union variants.",
    fix=(
        "Handle every variant and end with `case _: typing.assert_never(x)`.",
        "Tuple match `(a, b)`: end with `case _: raise NotImplementedError`.",
    ),
    avoid=("`case _: pass` or `case _: return default`.",),
)

_HELP_MATCH_PATTERN = _HelpCard(
    why="Raw strings or integers cannot be checked for exhaustiveness.",
    fix=(
        'Replace `"silu"` or `2` with an `Enum`/`StrEnum` or dataclass.',
        "Map external strings once in `spec.py`, `plan.py`, or `config.py`.",
    ),
    avoid=('Switching to `if s == "silu":` chains.',),
)

_HELP_IF_RAISE = _HelpCard(
    why="Input validation belongs at the cold boundary, not inside hot code.",
    fix=(
        "Move to `__post_init__` or `_validate_*` in `spec`/`plan`/`config`.",
        "Reserve `assert` for unreachable internal invariants.",
    ),
    avoid=(
        "Turning a `ValueError` into `assert` (stripped by `python -O`).",
        "Silently clamping an invalid input.",
    ),
)

_HELP_MINMAX = _HelpCard(
    why="Literal caps or floors in `min`/`max` silently override plan knobs.",
    fix=(
        "Clamp in `Resolved*Plan.create`, or reject in `_validate_*`.",
        "Keep only variable clamps (`min(start + block, n)`) or `{0, 1}`.",
    ),
    avoid=("Silently capping `cfg.plan.*` inside hot code.",),
)

_HELP_WHILE = _HelpCard(
    why="Python `while` hides a search heuristic or unrolls an unbounded loop.",
    fix=(
        "Tile or buffer search heuristic: move the loop into `plan.py`.",
        "Runtime loop: use `lax.while_loop`.",
        "Static unroll: use `for _ in range(...)` with a fixed bound.",
    ),
    avoid=(
        "Keeping a `while` search or flag loop in hot code.",
        "Moving a `while` heuristic into `config.py` or `common/`.",
    ),
)

_HELP_COMP_IF = _HelpCard(
    why="Comprehension filters hide compile-time branches in expressions.",
    fix=(
        "Build the filtered tuple once in `config.py`.",
        "Branch on a `cfg.<bool>` inside a plain loop.",
    ),
    avoid=("Replacing with `filter(...)` in hot code.",),
)

_HELP_TRY_EXCEPT = _HelpCard(
    why="Catching exceptions masks preconditions and fallback paths.",
    fix=(
        (
            "Validate preconditions explicitly in `spec.py`, `plan.py`, or"
            " `config.py`."
        ),
    ),
    avoid=("Catching an exception to pick a fallback path inside a kernel.",),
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
    avoid=("Assigning `n % 2` or `flags[i]` to a local just to pass `if`.",),
)

_HELP_CONFIG_LITERAL = _HelpCard(
    why="`config.py` holds structural facts (`{0, 1}`), not tuning thresholds.",
    fix=(
        "Tuning threshold: add a field to `*Plan` and resolve in `plan.py`.",
        "Validation check: move into `__post_init__` or `_validate_*`.",
        "HW property: read from `tpu_info` instead of hardcoding.",
    ),
    avoid=("Moving a tuning threshold into `config.py` or `common/`.",),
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
    (
        (
            _Category.CONFIG_COMPARE_LITERAL,
            _Category.CONFIG_MATCH_LITERAL,
            _Category.CONFIG_MINMAX_LITERAL,
        ),
        _HELP_CONFIG_LITERAL,
    ),
)


# Two-way ratchet keyed by `(rel_path, qualname, category)` so counts survive
# line-number shifts while preventing regressions in one function from hiding
# behind fixes in another. Lower or remove entries as violations are fixed.
_HOT_BASELINE: Mapping[_RatchetKey, int] = {
    # Simple: lift structural, dtype, or capability checks to config or assert.
    ("collective/kernel.py", "collect_inputs", "if_compare"): 1,
    ("combine/kernel.py", "_unpack_quant_scale", "if_compare"): 1,
    ("combine/kernel.py", "_unpack_quantized_row", "if_compare"): 1,
    ("combine/kernel.py", "output_reduce_unpack", "if_compare"): 1,
    ("gmm/compute.py", "_quantized_block_matmul", "if_call"): 1,
    ("gmm/compute.py", "_quantized_block_matmul", "if_compare"): 1,
    ("gmm/compute.py", "_quantized_matmul", "if_call"): 1,
    ("gmm/compute.py", "_quantized_matmul", "if_compare"): 1,
    ("gmm/memory/sram_io.py", "PipelineAllocs.create", "if_compare"): 1,
    ("gmm/memory/sram_io.py", "PipelineIndexMaps.scale_index", "if_compare"): 1,
    (
        "gmm/memory/sram_io.py",
        "RemoteBranchlessBufferedRef.epilogue.send_remote_signal",
        "if_compare",
    ): 1,
    ("gmm/metadata.py", "MetadataRef.resolve", "if_compare"): 1,
    ("gmm/metadata.py", "_walk_all_groups", "if_compare"): 1,
    ("gmm/metadata.py", "_walk_live_groups", "if_compare"): 1,
    ("layer/modular.py", "_prepare_inputs", "if_call"): 1,
    ("pack/kernel.py", "_input_pack_kernel.num_dma_rows", "if_compare"): 1,
    ("pack/kernel.py", "_kernel_metadata.to_json", "if_call"): 2,
    # Simple: replace binary enum checks with a config bool or exhaustive match.
    ("gmm/compute.py", "matmul", "if_compare"): 1,
    ("gmm/kernel.py", "routing_gmm", "if_compare_var"): 1,
    ("gmm/memory/reg_io.py", "_upcast_subchannel_scale", "if_compare"): 1,
    # Simple: end closed enum or union matches with `typing.assert_never`.
    ("collective/kernel.py", "collect_inputs", "match_not_exhaustive"): 1,
    ("gmm/compute.py", "matmul", "match_not_exhaustive"): 1,
    ("gmm/memory/reg_io.py", "load_weight", "match_not_exhaustive"): 1,
    ("gmm/memory/reg_io.py", "load_weight_bias", "match_not_exhaustive"): 1,
    (
        "gmm/memory/reg_io.py",
        "load_weight_global_scale",
        "match_not_exhaustive",
    ): 1,
    ("gmm/memory/reg_io.py", "load_weight_scale", "match_not_exhaustive"): 1,
    (
        "gmm/memory/sram_io.py",
        "PipelineBlockSpecs.get_scale_spec",
        "match_not_exhaustive",
    ): 1,
    ("layer/modular.py", "_routing_moe_local", "match_not_exhaustive"): 1,
    # Planned: move `delay_copy_out` to plan.py and `k2` schedule to config.
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn",
        "assign_compare_literal",
    ): 1,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn",
        "match_guard_compare_var",
    ): 2,
    ("gmm/pipeline.py", "_inner_pipeline.bucket_fn", "match_not_exhaustive"): 1,
    ("gmm/pipeline.py", "_inner_pipeline.bucket_fn", "match_pattern"): 3,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn.bucket_fn_first",
        "bool_op_compare_var",
    ): 1,
    (
        "gmm/pipeline.py",
        "_inner_pipeline.bucket_fn.bucket_fn_last",
        "bool_op_compare_var",
    ): 1,
    # Planned: replace stringly-typed activation and scoring dispatch.
    ("gmm/compute.py", "apply_act_fn", "if_compare"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_guard_call"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_not_exhaustive"): 1,
    ("gmm/compute.py", "apply_act_fn", "match_pattern"): 5,
    ("layer/monolithic.py", "apply_scoring_fn", "match_not_exhaustive"): 1,
    ("layer/monolithic.py", "apply_scoring_fn", "match_pattern"): 2,
    # Planned: offload input validation raises into spec.py or config.py.
    ("combine/kernel.py", "output_reduce_unpack", "if_raise"): 4,
    ("gmm/compute.py", "matmul", "if_raise"): 2,
    ("gmm/kernel.py", "routing_gmm", "if_raise"): 2,
    (
        "gmm/memory/sram_io.py",
        "PipelineBlockSpecs.get_scale_spec",
        "if_raise",
    ): 1,
    ("gmm/metadata.py", "_prepare_metadata_inputs", "if_raise"): 1,
    ("layer/modular.py", "routing_moe", "if_raise"): 3,
    ("pack/kernel.py", "input_pack", "if_raise"): 1,
    # Planned: replace sign-encoded offset and `pl.pad_ref` pre-pad workaround.
    ("gmm/memory/sram_io.py", "IndexBufferedRef.wait_in", "if_compare"): 1,
    ("pack/kernel.py", "input_pack", "if_compare"): 1,
    # Known external workarounds (XLA scalar HBM pin, strip-mine stride).
    (
        "collective/tc/async_allgather.py",
        "all_gather_tensors",
        "minmax_literal",
    ): 1,
    (
        "gmm/pipeline.py",
        "_deferred_stash_vmem_to_out_vmem._preprocess",
        "if_compare",
    ): 1,
}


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

  def __init__(self, source: str) -> None:
    self._source = source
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
    if not _is_validation_func(node):
      self._visit_scoped(node.args, node.body, name=node.name)

  def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
    if not _is_validation_func(node):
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


def find_hot_violations(source: str) -> list[_Violation]:
  """Returns sorted `(lineno, qualname, category, line)` for a hot module."""
  visitor = _HotControlFlowVisitor(source)
  visitor.visit(ast.parse(source))
  return sorted(visitor.violations)


class _ConfigLiteralVisitor(ast.NodeVisitor):
  """Rejects literals outside `{0, 1}` in non-validation `config.py` checks."""

  def __init__(self, source: str) -> None:
    self._source = source
    self.violations: list[tuple[int, str, str]] = []

  def _add(self, node: ast.expr | ast.pattern, category: _Category) -> None:
    line = ast_test_lib.first_source_line(
        self._source, node, fallback=type(node).__name__
    )
    self.violations.append((node.lineno, category.value, line))

  # pylint: disable=invalid-name  # Required by ast.NodeVisitor dispatch.
  def visit_Assert(self, node: ast.Assert) -> None:
    del node

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    if not _is_validation_func(node):
      self.generic_visit(node)

  def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
    if not _is_validation_func(node):
      self.generic_visit(node)

  def visit_Compare(self, node: ast.Compare) -> None:
    if not _is_none_check(node) and _has_nontrivial_literal(node):
      self._add(node, _Category.CONFIG_COMPARE_LITERAL)
    self.generic_visit(node)

  def visit_MatchValue(self, node: ast.MatchValue) -> None:
    if _has_nontrivial_literal(node.value):
      self._add(node, _Category.CONFIG_MATCH_LITERAL)

  def visit_Call(self, node: ast.Call) -> None:
    if _has_nontrivial_minmax_arg(node):
      self._add(node, _Category.CONFIG_MINMAX_LITERAL)
    self.generic_visit(node)

  # pylint: enable=invalid-name


def find_config_literal_violations(source: str) -> list[tuple[int, str, str]]:
  """Returns sorted `(lineno, category, line)` for a `config.py` module."""
  visitor = _ConfigLiteralVisitor(source)
  visitor.visit(ast.parse(source))
  return sorted(visitor.violations)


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
    lines.append("  Avoid:")
    lines.extend(f"    - {item}" for item in card.avoid)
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
  """Formats stale `_HOT_BASELINE` entries that can be lowered or removed."""
  lines = [
      "Stale `_HOT_BASELINE` entries (lower or remove to keep the ratchet"
      " tight):"
  ]
  for key, expected, actual in stale:
    action = "remove entry" if actual == 0 else f"lower to {actual}"
    lines.append(f"  {key}: baseline {expected}, actual {actual} ({action})")
  return lines


class _SampleMode(enum.StrEnum):
  A = "a"
  B = "b"


class ControlFlowTest(parameterized.TestCase):

  def _collect_hot_violations(self) -> list[_FullViolation]:
    violations: list[_FullViolation] = []
    for rel_path, source in ast_test_lib.load_routing_moe_sources(self):
      path = pathlib.PurePosixPath(rel_path)
      # Shared utilities in common/ are exempt. Cold config.py is checked below.
      if (
          path.parts[0] == "common"
          or path.name in _COLD_BASENAMES
          or path.name == "config.py"
      ):
        continue
      for lineno, qualname, category, line in find_hot_violations(source):
        violations.append((rel_path, lineno, qualname, category, line))
    return violations

  def test_hot_modules_follow_control_flow_ratchet(self):
    violations = self._collect_hot_violations()
    excess, stale = diff_ratchet(violations, _HOT_BASELINE)
    sections: list[str] = []
    if excess:
      sections.append("\n".join(_format_excess_errors(excess)))
    if stale:
      sections.append("\n".join(_format_stale_errors(stale)))
    if sections:
      self.fail("\n" + "\n\n".join(sections))

  def test_config_modules_avoid_nontrivial_literals(self):
    lines: list[str] = []
    categories: list[str] = []
    for rel_path, source in ast_test_lib.load_routing_moe_sources(self):
      if pathlib.PurePosixPath(rel_path).name != "config.py":
        continue
      for lineno, category, line in find_config_literal_violations(source):
        lines.append(f"  [{category}] {rel_path}:{lineno}: {line}")
        categories.append(category)
    if lines:
      msg = [
          "Nontrivial decision literals in config.py:",
          *lines,
          *_format_category_help(categories),
      ]
      self.fail("\n" + "\n".join(msg).rstrip())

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
      dict(
          testcase_name="bool_attr",
          source="def f(cfg):\n  if cfg.flag: return 1\n",
      ),
      dict(
          testcase_name="bool_ops_and_none",
          source=(
              "def f(cfg, x):\n"
              "  return 1 if (not cfg.a and x is not None) else 0\n"
          ),
      ),
      dict(
          testcase_name="assert_never_subject",
          source=(
              "def f(cfg):\n"
              "  match cfg.mode:\n"
              "    case Mode.A | Mode.B: return 1\n"
              "    case _: typing.assert_never(cfg.mode)\n"
          ),
      ),
      dict(
          testcase_name="assert_never_wildcard_as",
          source=(
              "def f(mode):\n"
              "  match mode:\n"
              "    case Mode.A: return 1\n"
              "    case _ as u: assert_never(u)\n"
          ),
      ),
      dict(
          testcase_name="assert_never_bind_with_field",
          source=(
              "def f(q):\n"
              "  match q:\n"
              "    case SubSpec(block_size=bs): return bs\n"
              "    case None: return 0\n"
              "    case u: assert_never(u)\n"
          ),
      ),
      dict(
          testcase_name="tuple_match_with_raise",
          source=(
              "def f(a, b):\n"
              "  match (a, b):\n"
              "    case (Mode.A, Space.HBM): return 1\n"
              "    case _: raise NotImplementedError()\n"
          ),
      ),
      dict(
          testcase_name="safe_minmax",
          source="def f(x, y):\n  return min(x, y) + max(0, x - 1)\n",
      ),
      dict(
          testcase_name="runtime_jax_compare",
          source=(
              "def f(k):\n"
              "  is_first = k == 0\n"
              "  return lax.cond(is_first, lambda: 1, lambda: 0)\n"
          ),
      ),
      dict(
          testcase_name="assert_and_validate",
          source=(
              "def f(x):\n  assert x >= 64\n"
              "def _validate(x):\n  if x >= 64: raise ValueError()\n"
              "class C:\n"
              "  def __post_init__(self):\n"
              "    if self.x > 1: raise ValueError()\n"
          ),
      ),
  )
  def test_allows_permitted_hot_constructs(self, source: str):
    self.assertEmpty(find_hot_violations(source))

  @parameterized.named_parameters(
      dict(
          testcase_name="if_compare",
          source="def f(x):\n  if x >= 64: pass\n",
          cat="if_compare",
      ),
      dict(
          testcase_name="enum_eq",
          source="def f(m):\n  if m != Mode.A: pass\n",
          cat="if_compare",
      ),
      dict(
          testcase_name="if_call",
          source="def f(x):\n  if isinstance(x, int): pass\n",
          cat="if_call",
      ),
      dict(
          testcase_name="if_raise",
          source="def f(x):\n  if x.ndim != 2:\n    raise ValueError()\n",
          cat="if_raise",
      ),
      dict(
          testcase_name="temp_var_to_if",
          source="def f(x):\n  big = x > 1\n  if big: pass\n",
          cat="if_compare_var",
      ),
      dict(
          testcase_name="temp_var_to_not",
          source="def f(x):\n  big = x > 1\n  g(flag=not big)\n",
          cat="bool_op_compare_var",
      ),
      dict(
          testcase_name="assign_negative_one_compare",
          source="def f(x):\n  flag = x == -1\n",
          cat="assign_compare_literal",
      ),
      dict(
          testcase_name="assign_literal_compare",
          source="def f(x):\n  delay = x >= 64\n",
          cat="assign_compare_literal",
      ),
      dict(
          testcase_name="match_missing_assert_never",
          source="def f(m):\n  match m:\n    case Mode.A: pass\n",
          cat="match_not_exhaustive",
      ),
      dict(
          testcase_name="single_match_raise_rejected",
          source=(
              "def f(m):\n"
              "  match m:\n"
              "    case Mode.A: pass\n"
              "    case _: raise ValueError()\n"
          ),
          cat="match_not_exhaustive",
      ),
      dict(
          testcase_name="assert_never_wrong_arg",
          source=(
              "def f(m, other):\n"
              "  match m:\n"
              "    case Mode.A: pass\n"
              "    case _: assert_never(other)\n"
          ),
          cat="match_not_exhaustive",
      ),
      dict(
          testcase_name="match_literal_pattern",
          source=(
              "def f(n):\n"
              "  match n:\n"
              "    case 1: pass\n"
              "    case _ as u: assert_never(u)\n"
          ),
          cat="match_pattern",
      ),
      dict(
          testcase_name="minmax_literal",
          source="def f(x):\n  return max(x, 2)\n",
          cat="minmax_literal",
      ),
      dict(
          testcase_name="python_while",
          source="def f(n):\n  while n: pass\n",
          cat="python_while",
      ),
      dict(
          testcase_name="comp_if",
          source="def f(xs):\n  return [x for x in xs if x]\n",
          cat="comp_if",
      ),
      dict(
          testcase_name="try_except",
          source="def f():\n  try:\n    pass\n  except Exception:\n    pass\n",
          cat="try_except",
      ),
      dict(
          testcase_name="if_other",
          source="def f(n):\n  if n % 2: pass\n",
          cat="if_other",
      ),
      dict(
          testcase_name="match_guard_compare",
          source=(
              "def f(m, x):\n"
              "  match m:\n"
              "    case Mode.A if x > 1: pass\n"
              "    case _: assert_never(m)\n"
          ),
          cat="match_guard_compare",
      ),
      dict(
          testcase_name="match_guard_compare_var",
          source=(
              "def f(m, x):\n"
              "  flag = x > 1\n"
              "  match m:\n"
              "    case Mode.A if flag: pass\n"
              "    case _: assert_never(m)\n"
          ),
          cat="match_guard_compare_var",
      ),
      dict(
          testcase_name="match_guard_call",
          source=(
              "def f(m, x):\n"
              "  match m:\n"
              "    case Mode.A if isinstance(x, int): pass\n"
              "    case _: assert_never(m)\n"
          ),
          cat="match_guard_call",
      ),
      dict(
          testcase_name="match_guard_other",
          source=(
              "def f(m, n):\n"
              "  match m:\n"
              "    case Mode.A if n % 2: pass\n"
              "    case _: assert_never(m)\n"
          ),
          cat="match_guard_other",
      ),
      dict(
          testcase_name="match_compare_var",
          source=(
              "def f(x):\n"
              "  flag = x > 1\n"
              "  match flag:\n"
              "    case _: assert_never(flag)\n"
          ),
          cat="match_compare_var",
      ),
  )
  def test_rejects_disallowed_hot_constructs(self, source: str, cat: str):
    cats = [c for _, _, c, _ in find_hot_violations(source)]
    self.assertIn(cat, cats)

  def test_config_literal_rules(self):
    self.assertEmpty(
        find_config_literal_violations(
            "def f(x, y):\n  return x > 1 and min(x, y)\n"
        )
    )
    cats = [
        c
        for _, c, _ in find_config_literal_violations(
            "def f(x):\n"
            "  a = x >= 64\n"
            "  b = max(x, 2)\n"
            "  match x:\n"
            "    case 3: pass\n"
        )
    ]
    self.assertEqual(
        cats,
        [
            "config_compare_literal",
            "config_minmax_literal",
            "config_match_literal",
        ],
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


if __name__ == "__main__":
  absltest.main()
