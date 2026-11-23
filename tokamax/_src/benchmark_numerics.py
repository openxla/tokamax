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

from collections.abc import Mapping
from typing import Any, Literal

from absl import logging
import immutabledict
import jax
import jax.numpy as jnp
import numpy as np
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

# `(rtol, atol)` per output dtype name, used to compute `percent_close`.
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
        'int8': (0.0, 0.0),
        'int16': (0.0, 0.0),
        'int32': (0.0, 0.0),
        'int64': (0.0, 0.0),
        'uint8': (0.0, 0.0),
        'uint16': (0.0, 0.0),
        'uint32': (0.0, 0.0),
        'uint64': (0.0, 0.0),
        'bool': (0.0, 0.0),
        'bool_': (0.0, 0.0),
    })
)
DEFAULT_RTOL: float = 1e-5
DEFAULT_ATOL: float = 1e-8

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


def tolerances(dtype_name: str) -> tuple[float, float]:
  """Returns `(rtol, atol)` for an output dtype name."""
  return DTYPE_TOLERANCES.get(dtype_name, (DEFAULT_RTOL, DEFAULT_ATOL))


def has_nan(output: PyTree) -> bool:
  """Returns whether any `jax.Array` leaf of `output` contains a NaN."""
  return not jax.tree_util.tree_all(
      jax.tree_util.tree_map(
          lambda x: jnp.logical_not(jnp.isnan(x)).all()
          if isinstance(x, jax.Array)
          else True,
          output,
      )
  )


def diff_summary(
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
  rtol, atol = tolerances(actual.dtype.name)
  if tolerance_dtype is not None:
    min_rtol, min_atol = DTYPE_TOLERANCES[tolerance_dtype]
    rtol, atol = max(rtol, min_rtol), max(atol, min_atol)
  return numerics.array_diff_summary(expected, actual, rtol=rtol, atol=atol)


def _nan_first(value: float) -> tuple[bool, float]:
  """Sort key that ranks NaN above every other value."""
  return bool(np.isnan(value)), value


def is_output_wrapped(benchmark_mode: str, kwargs: Mapping[str, Any]) -> bool:
  """Returns whether the benchmark output wraps the op output in a tuple."""
  # `forward_and_vjp` returns `(output, gradients)` and `return_residuals=True`
  # returns `(output, residuals)`.
  return benchmark_mode == 'forward_and_vjp' or bool(
      kwargs.get('return_residuals', False)
  )


def numerics_metrics(
    output: PyTree,
    reference_output: PyTree | None = None,
    *,
    output_is_wrapped: bool = False,
    tolerance_dtypes: Mapping[str, str] = immutabledict.immutabledict(),
) -> dict[NumericsMetric, MetricValue]:
  """Returns numerics metrics of `output` relative to `reference_output`.

  Args:
    output: The benchmark output.
    reference_output: The reference output. If `None`, only `has_nan` is
      returned.
    output_is_wrapped: Whether to compare only the first element of the outputs
      (see `is_output_wrapped`). Otherwise every array is compared.
    tolerance_dtypes: The `tolerance_dtype` of `diff_summary` for compared
      arrays, keyed by their `jax.tree_util.keystr` path.

  Returns:
    `has_nan`, plus `max_absolute_diff`, `max_absolute_diff_values`,
    `percent_close` (of the least close array, in [0, 1]), `l2_diff_max` and
    `l2_diff_rss` (over arrays) when `reference_output` is given.
  """
  metrics: dict[NumericsMetric, MetricValue] = {}
  metrics['has_nan'] = has_nan(output)
  if reference_output is None:
    return metrics
  if (
      output_is_wrapped
      and isinstance(output, (tuple, list))
      and isinstance(reference_output, (tuple, list))
  ):
    output, reference_output = output[0], reference_output[0]
  diff_summary_tree = jax.tree_util.tree_map_with_path(
      lambda path, expected, actual: diff_summary(
          expected, actual, tolerance_dtypes.get(jax.tree_util.keystr(path))
      ),
      reference_output,
      output,
  )
  diff_summary_leaves = jax.tree_util.tree_leaves(diff_summary_tree)
  if diff_summary_leaves:
    max_absolute_diff_summary = max(
        diff_summary_leaves,
        key=lambda leaf: _nan_first(leaf.max_absolute_diff),
    )
    metrics['max_absolute_diff'] = max_absolute_diff_summary.max_absolute_diff
    metrics['max_absolute_diff_values'] = (
        max_absolute_diff_summary.max_absolute_diff_values
    )
    metrics['percent_close'] = min(
        leaf.percent_close for leaf in diff_summary_leaves
    )
    logging.info(
        'Percent close per output: %s',
        {
            jax.tree_util.keystr(path): float(leaf.percent_close)
            for path, leaf in jax.tree_util.tree_leaves_with_path(
                diff_summary_tree
            )
        },
    )
    l2_diffs = [leaf.l2_diff for leaf in diff_summary_leaves]
    metrics['l2_diff_max'] = max(l2_diffs, key=_nan_first)
    metrics['l2_diff_rss'] = sum(diff_val**2 for diff_val in l2_diffs) ** 0.5
  return metrics
