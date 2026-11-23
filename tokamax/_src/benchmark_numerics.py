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

from typing import Any, Literal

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
# Larger outputs are compared in chunks of this many elements, as
# `numerics.array_diff_summary` makes several float64 copies of its inputs.
_CHUNK_ELEMENTS = 2**24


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
    expected: jax.Array | np.ndarray, actual: jax.Array | np.ndarray
) -> numerics.DiffSummary:
  """Returns the diff summary using tolerances for the dtype of `actual`."""
  dtype_name = (
      actual.dtype.name
      if isinstance(actual, (jax.Array, np.ndarray))
      else np.asarray(actual).dtype.name
  )
  rtol, atol = tolerances(dtype_name)
  if np.size(actual) <= _CHUNK_ELEMENTS:
    return numerics.array_diff_summary(expected, actual, rtol=rtol, atol=atol)
  return _chunked_diff_summary(expected, actual, rtol=rtol, atol=atol)


def _chunked_diff_summary(
    expected: jax.Array | np.ndarray,
    actual: jax.Array | np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> numerics.DiffSummary:
  """Returns `numerics.array_diff_summary`, computed in chunks."""
  if expected.shape != actual.shape:
    raise ValueError('Arrays x and y must have the same shape.')
  expected, actual = expected.reshape(-1), actual.reshape(-1)
  bounds = [
      (start, min(start + _CHUNK_ELEMENTS, actual.shape[0]))
      for start in range(0, actual.shape[0], _CHUNK_ELEMENTS)
  ]
  chunks = [
      numerics.array_diff_summary(
          expected[start:stop], actual[start:stop], rtol=rtol, atol=atol
      )
      for start, stop in bounds
  ]
  # Like `np.argmax`, use the first maximum, where NaN is the maximum.
  max_chunk = chunks[0]
  for chunk in chunks[1:]:
    max_is_nan = np.isnan(max_chunk.max_absolute_diff)
    if not max_is_nan and (
        np.isnan(chunk.max_absolute_diff)
        or chunk.max_absolute_diff > max_chunk.max_absolute_diff
    ):
      max_chunk = chunk
  num_close = sum(
      round(chunk.percent_close * (stop - start))
      for chunk, (start, stop) in zip(chunks, bounds, strict=True)
  )
  return numerics.DiffSummary(
      max_absolute_diff_values=max_chunk.max_absolute_diff_values,
      percent_close=num_close / actual.shape[0],
      allclose=num_close == actual.shape[0],
      l2_diff=sum(chunk.l2_diff**2 for chunk in chunks) ** 0.5,
  )


def numerics_metrics(
    output: PyTree, reference_output: PyTree | None = None
) -> dict[NumericsMetric, MetricValue]:
  """Returns numerics metrics of `output` relative to `reference_output`.

  If both outputs are tuples or lists, only the first elements are compared.

  Args:
    output: The output of the op being benchmarked.
    reference_output: The output of the reference op. If `None`, only `has_nan`
      is returned.

  Returns:
    `has_nan`, plus `max_absolute_diff`, `max_absolute_diff_values`,
    `percent_close` (max over leaves, in [0, 1]), `l2_diff_max` and
    `l2_diff_rss` (over leaves) when `reference_output` is given.
  """
  metrics: dict[NumericsMetric, MetricValue] = {}
  metrics['has_nan'] = has_nan(output)
  if reference_output is None:
    return metrics
  if isinstance(output, (tuple, list)) and isinstance(
      reference_output, (tuple, list)
  ):
    output, reference_output = output[0], reference_output[0]
  diff_summary_tree = jax.tree_util.tree_map(
      diff_summary, reference_output, output
  )
  diff_summary_leaves = jax.tree_util.tree_leaves(diff_summary_tree)
  if diff_summary_leaves:
    max_absolute_diff_summary = max(
        diff_summary_leaves, key=lambda leaf: leaf.max_absolute_diff
    )
    metrics['max_absolute_diff'] = max_absolute_diff_summary.max_absolute_diff
    metrics['max_absolute_diff_values'] = (
        max_absolute_diff_summary.max_absolute_diff_values
    )
    metrics['percent_close'] = max(
        leaf.percent_close for leaf in diff_summary_leaves
    )
    l2_diffs = [leaf.l2_diff for leaf in diff_summary_leaves]
    metrics['l2_diff_max'] = max(l2_diffs)
    metrics['l2_diff_rss'] = sum(diff_val**2 for diff_val in l2_diffs) ** 0.5
  return metrics
