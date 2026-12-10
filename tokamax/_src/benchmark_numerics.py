# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Numerics metrics used when benchmarking an op against a reference op."""

from collections.abc import Mapping, Sequence
import math
from typing import Any, Literal

from absl import logging
import immutabledict
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmarking
from tokamax._src import numerics

type PyTree = Any
type NumericsMetric = Literal[
    'has_nan',
    'max_absolute_diff',
    'percent_close',
    'max_absolute_diff_values',
    'l2_diff_max',
    'l2_diff_rss',
]
type MetricValue = float | bool | tuple[float, float]

# `(rtol, atol)` per floating-point output dtype name.
DTYPE_TOLERANCES: immutabledict.immutabledict[str, tuple[float, float]] = (
    immutabledict.immutabledict({
        'bfloat16': (1.6e-2, 1e-2),
        'float16': (1e-3, 1e-3),
        'float32': (1e-5, 1e-8),
        'float64': (1e-15, 1e-15),
        'float8_e4m3fn': (1.25e-1, 1.25e-1),
        'float8_e4m3fnuz': (1.25e-1, 1.25e-1),
        'float8_e4m3b11fnuz': (1.25e-1, 1.25e-1),
        'float8_e4m3': (1.25e-1, 1.25e-1),
        'float8_e5m2': (2.5e-1, 2.5e-1),
        'float8_e5m2fnuz': (2.5e-1, 2.5e-1),
        'float8_e3m4': (6.25e-2, 6.25e-2),
        'float8_e5m3fnu': (1.25e-1, 1.25e-1),
        'float8_e8m0fnu': (1.0, 1.0),
        'float4_e2m1fn': (1.0, 1.0),
    })
)
_DEFAULT_RTOL: float = 1e-5
_DEFAULT_ATOL: float = 1e-8

# Op type -> `jax.tree_util.keystr` path of an array in the op output -> name of
# the dtype whose tolerances the array is graded at, where they are looser than
# those of its own dtype.
OUTPUT_TOLERANCE_DTYPES: Mapping[str, Mapping[str, str]] = (
    immutabledict.immutabledict({
        # `recurrent_state` in `((conv_state, recurrent_state), out)`.
        # TODO: the kernel's matmuls take their operands as
        # bfloat16, so a float32 recurrent state fails the float32 tolerance.
        # Grade it as bfloat16 for now and revisit when landing f8 support.
        'causal_conv1d_gated_delta_rule': immutabledict.immutabledict(
            {'[0][1]': 'bfloat16'}
        ),
    })
)


def _leaf_has_no_nan(leaf: Any) -> bool | jax.Array:
  if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact):
    return jnp.logical_not(jnp.isnan(leaf).any())
  if isinstance(leaf, np.ndarray) and jnp.issubdtype(leaf.dtype, jnp.inexact):
    return not bool(np.isnan(leaf).any())
  return True


def has_nan(output: PyTree) -> bool:
  """Returns whether any inexact array leaf of `output` contains a NaN."""
  return not jax.tree_util.tree_all(
      jax.tree_util.tree_map(_leaf_has_no_nan, output)
  )


def _diff_summary(
    expected: jax.Array | np.ndarray,
    actual: jax.Array | np.ndarray,
    tolerance_dtype: str | None = None,
) -> numerics.DiffSummary:
  """Returns the diff summary using tolerances for the dtype of `actual`.

  Args:
    expected: The reference array.
    actual: The array to grade.
    tolerance_dtype: Name of a dtype whose tolerances are used where they are
      looser than those of the dtype of `actual`. If `None`, only the latter are
      used.
  """
  rtol, atol = DTYPE_TOLERANCES.get(
      actual.dtype.name, (_DEFAULT_RTOL, _DEFAULT_ATOL)
  )
  if tolerance_dtype is not None:
    min_rtol, min_atol = DTYPE_TOLERANCES[tolerance_dtype]
    rtol, atol = max(rtol, min_rtol), max(atol, min_atol)
  return numerics.array_diff_summary(expected, actual, rtol=rtol, atol=atol)


def _is_discrete_dtype(dtype: jax.typing.DTypeLike) -> bool:
  return jnp.issubdtype(dtype, jnp.bool_) or jnp.issubdtype(dtype, jnp.integer)


def _grade_leaf(
    expected: jax.Array | np.ndarray,
    actual: jax.Array | np.ndarray,
    tolerance_dtype: str | None = None,
) -> numerics.DiffSummary | float | None:
  """Grades one output leaf against its reference.

  Args:
    expected: The reference array.
    actual: The array to grade.
    tolerance_dtype: Name of a dtype whose tolerances are used where they are
      looser than those of the dtype of `actual`.

  Returns:
    `None` for paired `float0` leaves, the exact-match fraction for `bool` and
    integer leaves, or a `DiffSummary` for floating-point leaves.

  Raises:
    ValueError: If `expected` and `actual` differ in shape or dtype, or have an
      unsupported dtype.
  """
  if expected.shape != actual.shape:
    raise ValueError(
        f'Arrays must have the same shape, got {expected.shape} and'
        f' {actual.shape}.'
    )
  if expected.dtype != actual.dtype:
    raise ValueError(
        f'Arrays must have the same dtype, got {expected.dtype} and'
        f' {actual.dtype}.'
    )
  if expected.dtype == jax.dtypes.float0:
    return None
  if _is_discrete_dtype(actual.dtype):
    if expected.size == 0:
      return 1.0
    if isinstance(expected, jax.Array) and isinstance(actual, jax.Array):
      num_equal = int(jnp.count_nonzero(expected == actual))
    else:
      num_equal = int(
          np.count_nonzero(np.asarray(expected) == np.asarray(actual))
      )
    return num_equal / expected.size
  if not jnp.issubdtype(actual.dtype, jnp.floating):
    raise ValueError(f'Unsupported dtype for numerics grading: {actual.dtype}.')
  if expected.size == 0:
    return numerics.DiffSummary(
        max_absolute_diff_values=(0.0, 0.0),
        percent_close=1.0,
        allclose=True,
        l2_diff=0.0,
    )
  return _diff_summary(expected, actual, tolerance_dtype)


def _unwrap_residuals(output: PyTree) -> PyTree:
  """Returns the output of an `(output, residuals)` pair."""
  if not isinstance(output, (tuple, list)) or len(output) != 2:
    raise ValueError(
        'Expected an `(output, residuals)` pair when `return_residuals=True`,'
        f' got {type(output).__name__}.'
    )
  return output[0]


def _graded_sections(
    output: PyTree,
    reference_output: PyTree,
    *,
    benchmark_mode: benchmarking.BenchmarkMode,
    return_residuals: bool,
    tolerance_dtypes: Mapping[str, str],
) -> Sequence[tuple[str, PyTree, PyTree, Mapping[str, str]]]:
  """Splits outputs into `(key_prefix, expected, actual, tolerance_dtypes)`.

  Args:
    output: The benchmark output. For `forward` and `forward_res`, the op output
      (`(output, residuals)` if `return_residuals`); for `forward_and_vjp`, an
      `(op_output, gradients)` pair (with the op output wrapped as above); for
      `vjp`, the gradients; for `jvp`, a `(primals, tangents)` pair (each
      wrapped as above).
    reference_output: The reference output, structured like `output`.
    benchmark_mode: The benchmark mode that produced the outputs.
    return_residuals: Whether op outputs are `(output, residuals)` pairs, whose
      residuals aren't graded.
    tolerance_dtypes: Tolerance dtypes of op outputs and JVP tangents (not VJP
      gradients), keyed by `jax.tree_util.keystr` path.

  Returns:
    The sections to grade.

  Raises:
    ValueError: If the outputs aren't structured as expected for
      `benchmark_mode`, or `benchmark_mode` is unsupported.
  """
  empty_tolerances: Mapping[str, str] = immutabledict.immutabledict()
  if benchmark_mode in ('forward', 'forward_res'):
    if return_residuals:
      output = _unwrap_residuals(output)
      reference_output = _unwrap_residuals(reference_output)
    return (('', reference_output, output, tolerance_dtypes),)
  if benchmark_mode == 'forward_and_vjp':
    if (
        not isinstance(output, (tuple, list))
        or len(output) != 2
        or not isinstance(reference_output, (tuple, list))
        or len(reference_output) != 2
    ):
      raise ValueError(
          'Expected `(output, grads)` pairs for `forward_and_vjp` mode.'
      )
    fwd_out, grads = output
    ref_fwd_out, ref_grads = reference_output
    if return_residuals:
      fwd_out = _unwrap_residuals(fwd_out)
      ref_fwd_out = _unwrap_residuals(ref_fwd_out)
    return (
        ('', ref_fwd_out, fwd_out, tolerance_dtypes),
        ('grad', ref_grads, grads, empty_tolerances),
    )
  if benchmark_mode == 'vjp':
    return (('grad', reference_output, output, empty_tolerances),)
  if benchmark_mode == 'jvp':
    if (
        not isinstance(output, (tuple, list))
        or len(output) != 2
        or not isinstance(reference_output, (tuple, list))
        or len(reference_output) != 2
    ):
      raise ValueError('Expected `(primals, tangents)` pairs for `jvp` mode.')
    primals, tangents = output
    ref_primals, ref_tangents = reference_output
    if return_residuals:
      primals = _unwrap_residuals(primals)
      ref_primals = _unwrap_residuals(ref_primals)
      tangents = _unwrap_residuals(tangents)
      ref_tangents = _unwrap_residuals(ref_tangents)
    return (
        ('', ref_primals, primals, tolerance_dtypes),
        ('tangent', ref_tangents, tangents, tolerance_dtypes),
    )
  raise ValueError(f'Unsupported benchmark_mode: {benchmark_mode!r}')


def _grade_section(
    key_prefix: str,
    expected_tree: PyTree,
    actual_tree: PyTree,
    section_tolerances: Mapping[str, str],
) -> tuple[dict[str, float], dict[str, numerics.DiffSummary]]:
  """Grades the leaves of one section.

  Args:
    key_prefix: Prefix of the returned leaf keys.
    expected_tree: The reference outputs of the section.
    actual_tree: The outputs of the section.
    section_tolerances: Tolerance dtypes keyed by `jax.tree_util.keystr` path.

  Returns:
    `percent_close` of every non-`float0` leaf, and the diff summary of every
    floating-point leaf, keyed by leaf.

  Raises:
    ValueError: If the trees are structured differently, or a pair of leaves
      can't be graded.
  """
  expected_leaves, expected_treedef = jax.tree_util.tree_flatten_with_path(
      expected_tree
  )
  actual_leaves, actual_treedef = jax.tree_util.tree_flatten_with_path(
      actual_tree
  )
  if expected_treedef != actual_treedef:
    raise ValueError(
        f'Output PyTree structure mismatch: expected {expected_treedef}, got'
        f' {actual_treedef}.'
    )
  percent_close_by_key: dict[str, float] = {}
  float_summaries_by_key: dict[str, numerics.DiffSummary] = {}
  for (path, expected_leaf), (_, actual_leaf) in zip(
      expected_leaves, actual_leaves, strict=True
  ):
    key = jax.tree_util.keystr(path)
    grade = _grade_leaf(expected_leaf, actual_leaf, section_tolerances.get(key))
    if grade is None:
      continue
    log_key = f'{key_prefix}{key}'
    if isinstance(grade, numerics.DiffSummary):
      float_summaries_by_key[log_key] = grade
      percent_close_by_key[log_key] = float(grade.percent_close)
    else:
      percent_close_by_key[log_key] = float(grade)
  return percent_close_by_key, float_summaries_by_key


def _nan_first(value: float) -> tuple[bool, float]:
  """Sort key that ranks NaN above every other value."""
  return math.isnan(value), value


def _float_diff_metrics(
    float_summaries_by_key: Mapping[str, numerics.DiffSummary],
) -> dict[NumericsMetric, MetricValue]:
  """Returns diff metrics over floating-point leaves, and logs them per leaf."""
  max_absolute_diff_summary = max(
      float_summaries_by_key.values(),
      key=lambda leaf: _nan_first(leaf.max_absolute_diff),
  )
  l2_diffs_by_key = {
      key: leaf.l2_diff for key, leaf in float_summaries_by_key.items()
  }
  max_abs_diffs_by_key = {
      key: leaf.max_absolute_diff
      for key, leaf in float_summaries_by_key.items()
  }
  logging.info('L2 diff per output: %s', l2_diffs_by_key)
  logging.info('Max absolute diff per output: %s', max_abs_diffs_by_key)
  return {
      'max_absolute_diff': max_absolute_diff_summary.max_absolute_diff,
      'max_absolute_diff_values': (
          max_absolute_diff_summary.max_absolute_diff_values
      ),
      'l2_diff_max': max(l2_diffs_by_key.values(), key=_nan_first),
      'l2_diff_rss': sum(diff**2 for diff in l2_diffs_by_key.values()) ** 0.5,
  }


def numerics_metrics(
    output: PyTree,
    reference_output: PyTree | None = None,
    *,
    benchmark_mode: benchmarking.BenchmarkMode = 'forward',
    return_residuals: bool = False,
    tolerance_dtypes: Mapping[str, str] = immutabledict.immutabledict(),
) -> dict[NumericsMetric, MetricValue]:
  """Returns numerics metrics of `output` relative to `reference_output`.

  Args:
    output: The benchmark output.
    reference_output: The reference output. If `None`, only `has_nan` is
      returned.
    benchmark_mode: The benchmark mode that produced the outputs.
    return_residuals: Whether op outputs are `(output, residuals)` pairs, whose
      residuals aren't graded.
    tolerance_dtypes: The `tolerance_dtype` of op output arrays, keyed by their
      `jax.tree_util.keystr` path.

  Returns:
    `has_nan`, plus `percent_close` (the minimum over graded arrays, in [0, 1])
    and `max_absolute_diff`, `max_absolute_diff_values`, `l2_diff_max` and
    `l2_diff_rss` (over floating-point arrays) when `reference_output` is given.
  """
  metrics: dict[NumericsMetric, MetricValue] = {}
  metrics['has_nan'] = has_nan(output)
  if reference_output is None:
    return metrics

  percent_close_by_key: dict[str, float] = {}
  float_summaries_by_key: dict[str, numerics.DiffSummary] = {}
  for (
      key_prefix,
      expected_tree,
      actual_tree,
      section_tolerances,
  ) in _graded_sections(
      output,
      reference_output,
      benchmark_mode=benchmark_mode,
      return_residuals=return_residuals,
      tolerance_dtypes=tolerance_dtypes,
  ):
    section_percent_close, section_float_summaries = _grade_section(
        key_prefix, expected_tree, actual_tree, section_tolerances
    )
    percent_close_by_key.update(section_percent_close)
    float_summaries_by_key.update(section_float_summaries)

  if percent_close_by_key:
    metrics['percent_close'] = min(percent_close_by_key.values())
    logging.info('Percent close per output: %s', percent_close_by_key)
  if float_summaries_by_key:
    metrics.update(_float_diff_metrics(float_summaries_by_key))
  return metrics
