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
"""Compares two Tokamax benchmark runs (base vs. change) and renders reports.

A run is saved as a JSON results file (`write_results`, `read_results`) with a
`Record` per device, op implementation and arg spec. `compare_records` matches
the records of two runs by `Record.key` and classifies each arg spec (see
`Status`). The `render_*` functions render the comparison:

- `render_summary`: a short markdown summary for a PR or CL description.
- `render_markdown_report`: the summary plus a table per device and
  implementation in collapsible sections, sized to fit a GitHub comment.
- `render_html`: the full report as a self-contained HTML page.
"""

import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import enum
import functools
import html
import json
import logging
import re
import statistics
from typing import Any
import urllib.parse

SCHEMA_VERSION = 1
TIME_THRESHOLD = 0.03  # Relative time changes below this are noise.
# Numerics are measured against the XLA reference output, with two metrics:
# - % close: the fraction of output elements that are close to the reference
#   (`np.isclose`). It says how many elements are off, so it's readable on its
#   own. The change's numerics regressed if it dropped by more than
#   `PERCENT_CLOSE_THRESHOLD` (absolute).
# - L2 error: the L2 norm of the difference to the reference. It says how far
#   off the elements are, but its absolute value depends on the output's shape
#   and scale, so it's only compared to base: the change's numerics regressed if
#   it grew by more than `L2_THRESHOLD`, plus `L2_EPSILON` of slack for outputs
#   that match the reference (almost) exactly on base.
PERCENT_CLOSE_THRESHOLD = 0.01
L2_THRESHOLD = 0.1
L2_EPSILON = 1e-6
GITHUB_COMMENT_MAX_LENGTH = 65536
# Errors with this message are NaN outputs, not failures.
NAN_ERROR_MESSAGE = 'NaNs found in output'
_EXCEPTION_RE = re.compile(r'[\w.]*(Error|Exception)\b')
_MARKDOWN_SPECIAL_RE = re.compile(r'([\\`*_\[\]|~])')
_MISSING = '—'
_STYLE = (
    'body{font-family:sans-serif;margin:2em}'
    'table{border-collapse:collapse}'
    'td,th{border:1px solid #ccc;padding:2px 8px;text-align:right}'
    'td:first-child,td:last-child{text-align:left}'
    '.faster{background:#e0f5e0}.failed{color:#888}'
    '.slower,.new_failure,.numerics{background:#fde0e0}'
    'td.regressed{background:#f4a6a6;font-weight:bold}'
    '.legend{color:#555;max-width:60em}'
)


class Status(enum.StrEnum):
  """How an arg spec changed, in the order of the summary table's columns."""

  FASTER = 'faster'
  SLOWER = 'slower'
  SAME = 'same'
  NUMERICS = 'numerics'  # NaN in the change's output only.
  NEW_FAILURE = 'new_failure'
  FIXED = 'fixed'
  MISSING = 'missing'  # No result on one side.
  FAILED = 'failed'  # Fails on both sides.


_STATUS_NAMES = {
    Status.FASTER: 'faster',
    Status.SLOWER: 'slower',
    Status.SAME: '~same',
    Status.NUMERICS: 'numerics regressions',
    Status.NEW_FAILURE: 'new failures',
    Status.FIXED: 'fixed',
    Status.MISSING: 'missing',
    Status.FAILED: 'failed',
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Result:
  """The result of benchmarking one arg spec of an op implementation.

  This is what `compare` works on. `Record.to_result` converts a results file
  record.
  """

  time_us: float | None = None
  xprof_url: str | None = None
  # Numerics vs. the XLA reference output (see above).
  percent_close: float | None = None  # In [0, 1].
  l2_diff: float | None = None
  has_nan: bool = False
  error: str | None = None  # `<error type>: <exception line>`.


@dataclasses.dataclass(frozen=True, kw_only=True)
class Diff:
  """The comparison of one arg spec between base and change."""

  impl: str  # `Impl (op)`.
  spec: str
  base: Result
  change: Result
  status: Status
  speedup: float | None = None  # Base time / change time.
  numerics: str | None = None  # Why the numerics regressed, if they did.


# `Impl (op)` -> diffs, per device.
DiffsByDevice = Mapping[str, Mapping[str, Sequence[Diff]]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunInfo:
  """What was run, for the report header.

  The header lists `params`, the devices, the base and change, `links`, the
  command and `warnings`, in that order. Header values are markdown.
  """

  target: str  # What was benchmarked, e.g. an op name.
  devices: Sequence[str]
  base: str  # What the base side ran, e.g. a git ref and commit.
  change: str  # What the change side ran.
  command: str
  change_label: str = 'PR'  # What to call the change side, e.g. `PR`.
  params: Sequence[tuple[str, str]] = ()  # E.g. `('Mode', '`forward`')`.
  links: Sequence[tuple[str, str]] = ()
  warnings: Sequence[tuple[str, str]] = ()
  # Where to look for why results are missing, e.g. `the logs`.
  missing_hint: str = 'the logs'
  time_legend: str = 'Time: mean µs.'


@dataclasses.dataclass(frozen=True, kw_only=True)
class Metadata:
  """What a results file was produced by."""

  git_sha: str = ''
  git_ref: str = ''
  git_dirty: bool = False  # Whether the checkout had uncommitted changes.
  devices: tuple[str, ...] = ()
  mode: str = ''
  jax_version: str = ''
  jaxlib_version: str = ''
  tokamax_version: str = ''
  command: str = ''
  timestamp: str = ''  # ISO 8601.


@dataclasses.dataclass(frozen=True, kw_only=True)
class Record:
  """One arg spec of an op implementation in a results file."""

  device: str  # E.g. `jax.devices()[0].device_kind`.
  op: str
  impl: str  # The implementation's class name.
  spec: str  # `ArgSpec.full_name`.
  time_us: float | None = None  # Mean time.
  xprof_url: str | None = None
  percent_close: float | None = None  # In [0, 1].
  l2_diff_max: float | None = None
  has_nan: bool = False
  error_type: str | None = None  # E.g. `compile`, `run` or `ValueError`.
  error_message: str | None = None

  @property
  def key(self) -> str:
    """The name the record is matched by across runs: `op|impl|spec`."""
    return f'{self.op}|{self.impl}|{self.spec}'

  def to_result(self) -> Result:
    """Returns the result to compare. Failed arg specs have no time."""
    error = format_error(self.error_type, self.error_message)
    return Result(
        time_us=None if error else self.time_us,
        xprof_url=None if error else self.xprof_url,
        percent_close=self.percent_close,
        l2_diff=self.l2_diff_max,
        has_nan=self.has_nan or NAN_ERROR_MESSAGE in (self.error_message or ''),
        error=error,
    )


def format_error(error_type: str | None, message: str | None) -> str | None:
  """Returns `<error type>: <exception line>`, or None if there's no error."""
  if not error_type:
    return None
  lines = [line.strip() for line in (message or '').splitlines()]
  lines = [line for line in lines if line]
  # XLA and JAX append details after the exception line, so look for it.
  exceptions = [line for line in lines if _EXCEPTION_RE.match(line)]
  line = (exceptions or lines or [''])[-1]
  return f'{error_type}: {line[:120]}' if line else error_type


def to_json(metadata: Metadata, records: Iterable[Record]) -> dict[str, Any]:
  """Returns a results file's JSON object."""
  results = []
  for record in records:
    numerics = None
    if (
        record.percent_close is not None
        or record.l2_diff_max is not None
        or record.has_nan
    ):
      numerics = {
          'percent_close': record.percent_close,
          'l2_diff_max': record.l2_diff_max,
          'has_nan': record.has_nan,
      }
    error = None
    if record.error_type is not None:
      error = {'type': record.error_type, 'message': record.error_message or ''}
    results.append({
        'device': record.device,
        'op': record.op,
        'impl': record.impl,
        'spec': record.spec,
        'time_us': record.time_us,
        'xprof_url': record.xprof_url,
        'numerics': numerics,
        'error': error,
    })
  return {
      'schema_version': SCHEMA_VERSION,
      'metadata': {
          **dataclasses.asdict(metadata),
          'devices': list(metadata.devices),
      },
      'results': results,
  }


def from_json(obj: Mapping[str, Any]) -> tuple[Metadata, list[Record]]:
  """Parses a results file's JSON object.

  Args:
    obj: The JSON object, as written by `to_json`. Unknown fields are ignored.

  Returns:
    The metadata and records.

  Raises:
    ValueError: If the object isn't a supported results file.
  """
  version = obj.get('schema_version')
  if version != SCHEMA_VERSION:
    raise ValueError(
        f'Unsupported results schema version {version!r}, expected'
        f' {SCHEMA_VERSION}.'
    )
  fields = {f.name for f in dataclasses.fields(Metadata)}
  metadata_json = obj.get('metadata') or {}
  metadata = {k: v for k, v in metadata_json.items() if k in fields}
  metadata['devices'] = tuple(metadata.get('devices', ()))
  records = []
  for i, result in enumerate(obj.get('results', [])):
    try:
      numerics = result.get('numerics') or {}
      error = result.get('error') or {}
      records.append(
          Record(
              device=result['device'],
              op=result['op'],
              impl=result['impl'],
              spec=result['spec'],
              time_us=result.get('time_us'),
              xprof_url=result.get('xprof_url'),
              percent_close=numerics.get('percent_close'),
              l2_diff_max=numerics.get('l2_diff_max'),
              has_nan=bool(numerics.get('has_nan')),
              error_type=error.get('type'),
              error_message=error.get('message'),
          )
      )
    except KeyError as e:
      raise ValueError(f'Result {i} has no {e} field.') from e
  return Metadata(**metadata), records


def write_results(
    path: str, metadata: Metadata, records: Iterable[Record]
) -> None:
  """Writes a results file."""
  with open(path, 'w') as f:
    json.dump(to_json(metadata, records), f, indent=1)
    f.write('\n')


def read_results(path: str) -> tuple[Metadata, list[Record]]:
  """Reads a results file written by `write_results`."""
  with open(path) as f:
    return from_json(json.load(f))


def _base_to_change(base: str | None, change: str | None) -> str:
  """Returns `base → change`, or `—` if both are missing."""
  if base is None and change is None:
    return _MISSING
  return f'{base or _MISSING} → {change or _MISSING}'


def _percent_close(base: Result, change: Result) -> str:
  """Returns % close on base and change, e.g. `99.99% → 95.00%`."""
  return _base_to_change(*(
      None if r.percent_close is None else f'{r.percent_close:.2%}'
      for r in (base, change)
  ))


def _format_l2(l2: float) -> str:
  """Formats an L2 error, e.g. `1445.41`, `0.0123` or `0`."""
  if l2 == 0:
    return '0'
  return f'{l2:.2f}' if abs(l2) >= 1 else f'{l2:.3g}'


def _l2(base: Result, change: Result) -> str:
  """Returns the L2 error on base and change, e.g. `5.10 → 6.80 (+33.3%)`."""
  text = _base_to_change(*(
      None if r.l2_diff is None else _format_l2(r.l2_diff)
      for r in (base, change)
  ))
  if (
      base.l2_diff
      and change.l2_diff is not None
      and change.l2_diff != base.l2_diff
  ):
    text += f' ({change.l2_diff / base.l2_diff - 1:+.1%})'
  return text


def _close_regressed(base: Result, change: Result) -> bool:
  """Returns whether % close dropped by more than the threshold."""
  return (
      base.percent_close is not None
      and change.percent_close is not None
      and change.percent_close < base.percent_close - PERCENT_CLOSE_THRESHOLD
  )


def _l2_regressed(base: Result, change: Result) -> bool:
  """Returns whether the L2 error grew by more than the threshold."""
  return (
      base.l2_diff is not None
      and change.l2_diff is not None
      and change.l2_diff > (1 + L2_THRESHOLD) * base.l2_diff + L2_EPSILON
  )


def _numerics_regression(base: Result, change: Result) -> str | None:
  """Returns why the change's numerics regressed, or None if they didn't."""
  reasons = []
  if _close_regressed(base, change):
    reasons.append(f'% close {_percent_close(base, change)}')
  if _l2_regressed(base, change):
    reasons.append(f'L2 error {_l2(base, change)}')
  return ', '.join(reasons) or None


def _compare(impl: str, spec: str, base: Result, change: Result) -> Diff:
  """Compares the base and change results of one arg spec."""
  diff = functools.partial(Diff, impl=impl, spec=spec, base=base, change=change)
  if change.has_nan and not (base.has_nan or base.error):
    return diff(status=Status.NUMERICS, numerics='NaN in the output')
  if base.error and change.error:
    return diff(status=Status.FAILED)
  if change.error:
    return diff(status=Status.NEW_FAILURE)
  if base.error:
    return diff(status=Status.FIXED)
  if not (base.time_us and change.time_us):
    return diff(status=Status.MISSING)
  numerics = _numerics_regression(base, change)
  speedup = base.time_us / change.time_us
  if abs(1 / speedup - 1) < TIME_THRESHOLD:
    status = Status.SAME
  else:
    status = Status.FASTER if speedup > 1 else Status.SLOWER
  return diff(status=status, speedup=speedup, numerics=numerics)


def compare(
    base: Mapping[str, Result], change: Mapping[str, Result]
) -> dict[str, list[Diff]]:
  """Compares the results of one device, keyed by `op|impl|spec`.

  Args:
    base: The base results.
    change: The change results.

  Returns:
    The `Diff`s of all arg specs, grouped by `Impl (op)`.
  """
  diffs = collections.defaultdict(list)
  for name in sorted(base.keys() | change.keys()):
    op, impl, spec = name.split('|', 2)
    impl = f'{impl} ({op})'
    # A spec can be missing on one side, e.g. if a run crashed.
    diffs[impl].append(
        _compare(
            impl, spec, base.get(name, Result()), change.get(name, Result())
        )
    )
  return dict(diffs)


def _results_by_device(
    records: Iterable[Record],
    *,
    side: str = '',
) -> dict[str, dict[str, Result]]:
  """Returns the records' results by device and key."""
  results = collections.defaultdict(dict)
  duplicates = collections.Counter()
  for record in records:
    device_results = results[record.device]
    if record.key in device_results:
      duplicates[(record.device, record.key)] += 1
    device_results[record.key] = record.to_result()
  if duplicates:
    samples = ', '.join(
        f'{device}:{key} ({count + 1}x)'
        for (device, key), count in duplicates.most_common(5)
    )
    side_prefix = f'{side} ' if side else ''
    logging.warning(
        'Overwrote %d duplicate %sbenchmark record(s) across %d key(s)'
        ' (e.g. %s).',
        sum(duplicates.values()),
        side_prefix,
        len(duplicates),
        samples,
    )
  return results


def compare_records(
    base: Iterable[Record], change: Iterable[Record]
) -> DiffsByDevice:
  """Returns the `compare` results per device, in order of appearance."""
  base_results = _results_by_device(base, side='base')
  change_results = _results_by_device(change, side='change')
  devices = dict.fromkeys([*base_results, *change_results])
  return {
      device: compare(
          base_results.get(device, {}), change_results.get(device, {})
      )
      for device in devices
  }


def _git_md(metadata: Metadata, repo_url: str) -> str:
  """Returns a git checkout, e.g. `` `main` (`0123456789ab`) ``."""
  parts = [f'`{metadata.git_ref}`'] if metadata.git_ref else []
  if sha := metadata.git_sha:
    commit = f'`{sha[:12]}`'
    if repo_url:
      commit = f'[{commit}]({repo_url.rstrip("/")}/commit/{sha})'
    parts.append(f'({commit})' if parts else commit)
  text = ' '.join(parts) or 'unknown'
  return text + ' + uncommitted changes' if metadata.git_dirty else text


def _versions_md(base: Metadata, change: Metadata) -> str:
  """Returns the package versions, e.g. `` jax `0.7.0` → `0.7.1` ``."""
  parts = []
  for name in ('jax', 'jaxlib', 'tokamax'):
    base_version = getattr(base, f'{name}_version')
    change_version = getattr(change, f'{name}_version')
    if base_version == change_version:
      if base_version:
        parts.append(f'{name} `{base_version}`')
    else:
      parts.append(
          f'{name} `{base_version or "?"}` → `{change_version or "?"}`'
      )
  return ', '.join(parts)


def run_info(
    base: Metadata,
    change: Metadata,
    devices: Sequence[str],
    *,
    target: str,
    command: str,
    repo_url: str = '',
    change_label: str = 'PR',
) -> RunInfo:
  """Returns the report header for two results files.

  Args:
    base: The base results file's metadata.
    change: The change results file's metadata.
    devices: The devices to report on.
    target: What was benchmarked, e.g. an op name.
    command: The command to reproduce the report.
    repo_url: The git repository's URL, to link commits, e.g.
      `https://github.com/openxla/tokamax`.
    change_label: What to call the change side.
  """
  params = []
  mismatches = []
  if base.mode == change.mode:
    if base.mode:
      params.append(('Mode', f'`{base.mode}`'))
  else:
    params.append(('Mode', f'`{base.mode}` → `{change.mode}`'))
    mismatches.append('base and change ran in different modes')
  if base.devices and change.devices and base.devices != change.devices:
    mismatches.append(
        'base ran on '
        + ', '.join(f'`{d}`' for d in base.devices)
        + ', change on '
        + ', '.join(f'`{d}`' for d in change.devices)
    )
  for name in ('jax', 'jaxlib'):
    base_version = getattr(base, f'{name}_version')
    change_version = getattr(change, f'{name}_version')
    if base_version and change_version and base_version != change_version:
      mismatches.append(f'base and change ran with different {name} versions')
  if versions := _versions_md(base, change):
    params.append(('Versions', versions))
  return RunInfo(
      target=target,
      devices=devices,
      base=_git_md(base, repo_url),
      change=_git_md(change, repo_url),
      command=command,
      change_label=change_label,
      params=params,
      warnings=[('⚠️ Mismatch', m) for m in mismatches],
  )


def copy_snippet(
    markdown: str, destination: str = 'PR description', note: str = ''
) -> str:
  """Wraps `markdown` in markers saying where to paste it.

  Args:
    markdown: The markdown to paste.
    destination: Where to paste it.
    note: A note for the start marker, e.g. how to enable markdown.

  Returns:
    The markdown between the markers.
  """
  note = f' ({note})' if note else ''
  return (
      f'======== Copy below into your {destination}{note} ========\n'
      + markdown
      + f'======== End of {destination} snippet ========\n'
  )


def _supported(diffs: Sequence[Diff]) -> bool:
  """Returns whether any arg spec ran on either side."""
  return any(not (d.base.error and d.change.error) for d in diffs)


def _missing_reason(
    info: RunInfo, by_impl: Mapping[str, Sequence[Diff]]
) -> str:
  """Returns why a device has no supported implementation."""
  # No results at all means the run failed, not that the op is unsupported on
  # the device.
  if by_impl:
    return 'not supported'
  return f'no results (check {info.missing_hint})'


def _time_change(diff: Diff) -> str:
  """Returns the relative time change, e.g. `+5.0%`."""
  return f'{1 / diff.speedup - 1:+.1%}' if diff.speedup else _MISSING


def _header_lines(info: RunInfo) -> list[tuple[str, str]]:
  """Returns the header as (label, markdown) pairs."""
  return [
      *info.params,
      ('Devices', ', '.join(f'`{d}`' for d in info.devices)),
      ('Base', info.base),
      (info.change_label, info.change),
      *info.links,
      ('Command', f'`{info.command}`'),
      *info.warnings,
  ]


def _counts(diffs: Sequence[Diff]) -> collections.Counter[Status]:
  """Returns the number of arg specs per status, plus numerics regressions."""
  counts = collections.Counter(d.status for d in diffs)
  counts[Status.NUMERICS] += sum(
      1 for d in diffs if d.numerics and d.status != Status.NUMERICS
  )
  return counts


def _geomean(diffs: Sequence[Diff]) -> str:
  """Returns the geometric mean speedup, e.g. `1.010x`."""
  ratios = [d.speedup for d in diffs if d.speedup]
  return f'{statistics.geometric_mean(ratios):.3f}x' if ratios else _MISSING


def _supported_by_impl(
    diffs: DiffsByDevice, device: str
) -> dict[str, Sequence[Diff]]:
  """Returns the diffs of the implementations that ran on `device`."""
  return {i: d for i, d in diffs.get(device, {}).items() if _supported(d)}


def _summary_lines(
    info: RunInfo, diffs: DiffsByDevice, report: str
) -> list[str]:
  """Returns the summary's header and table, without the legend."""
  lines = [f'### Tokamax benchmark diff: `{info.target}`', '']
  lines += [f'- {label}: {value}' for label, value in _header_lines(info)]
  if report:
    lines.append(f'- Full report: {report}')
  lines += [
      '',
      (
          '| Device | Impl | Speedup (geomean) | Faster | Slower | ~Same |'
          ' Numerics regressions | New failures | Fixed | Missing | Failed |'
      ),
      '|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|',
  ]
  for device in info.devices:
    by_impl = _supported_by_impl(diffs, device)
    if not by_impl:
      reason = _missing_reason(info, diffs.get(device, {}))
      lines.append(f'| `{device}` | {reason} |' + ' |' * (len(Status) + 1))
    for impl, impl_diffs in by_impl.items():
      counts = _counts(impl_diffs)
      lines.append(
          f'| `{device}` | `{impl}` | {_geomean(impl_diffs)}'
          + ''.join(f' | {counts[s]}' for s in Status)
          + ' |'
      )
  return lines


def render_summary(
    info: RunInfo,
    diffs: DiffsByDevice,
    report: str = '',
) -> str:
  """Renders the markdown summary for a PR or CL description.

  Args:
    info: What was run.
    diffs: `compare` results per device.
    report: Link to the full report, if any.

  Returns:
    The markdown summary.
  """
  lines = _summary_lines(info, diffs, report)
  lines += ['', f'_{" ".join(_definitions(info))}_']
  return '\n'.join(lines) + '\n'


def _definitions(info: RunInfo) -> list[str]:
  """Returns what the statuses and metrics mean, one sentence group each."""
  return [
      f'🟢 faster / 🔴 slower: time changed by more than {TIME_THRESHOLD:.0%}.',
      (
          '% close: share of output elements within `np.isclose` of the XLA'
          ' reference. L2 error: ‖out − ref‖.'
      ),
      (
          '⚠️ Numerics regression: NaN, % close down more than'
          f' {PERCENT_CLOSE_THRESHOLD * 100:g} point, or L2 error up more than'
          f' {L2_THRESHOLD:.0%}.'
      ),
      (
          'Fixed: fails only on base. Missing: no result on one side (see'
          f' {info.missing_hint}). Failed: fails on both.'
      ),
  ]


def _legend(info: RunInfo) -> list[str]:
  """Returns the full report's legend, in markdown."""
  perf, metrics, regression, statuses = _definitions(info)
  return [
      f'{info.time_legend} {perf}',
      (
          f'Numerics columns show base → {info.change_label}. {metrics} The %'
          ' in parentheses is its change.'
      ),
      f'{regression} The cell is highlighted.',
      statuses,
  ]


def _status_text(diff: Diff) -> str:
  """Returns the status, e.g. `🔴 slower (+5.0%) ⚠️ L2 error 1 → 2`."""
  status = {
      Status.FASTER: f'🟢 faster ({_time_change(diff)})',
      Status.SLOWER: f'🔴 slower ({_time_change(diff)})',
      Status.SAME: f'~same ({_time_change(diff)})',
      Status.NEW_FAILURE: f'❌ new failure: {diff.change.error}',
      Status.FAILED: f'failed: {diff.change.error}',
      Status.FIXED: '✅ fixed',
      Status.MISSING: 'missing',
  }.get(diff.status, '')
  if diff.numerics:
    status = f'{status} ⚠️ {diff.numerics}'.strip()
  return status


def _md_escape(text: str) -> str:
  """Escapes text for a markdown table cell."""
  text = html.escape(' '.join(text.split()), quote=False)
  return _MARKDOWN_SPECIAL_RE.sub(r'\\\1', text)


def _time_md(result: Result) -> str:
  """Returns a time cell, linked to the profile if there is one."""
  if result.time_us is None:
    return 'failed' if result.error else _MISSING
  time = f'{result.time_us:.1f}'
  return f'[{time}](<{result.xprof_url}>)' if result.xprof_url else time


def _numerics_md(text: str, regressed: bool) -> str:
  """Returns a numerics cell, in bold if the metric regressed."""
  text = _md_escape(text)
  return f'**{text}**' if regressed else text


def _is_notable(diff: Diff) -> bool:
  """Returns whether to keep the arg spec in a size-limited report."""
  return diff.status != Status.SAME or diff.numerics is not None


def _impl_md(
    info: RunInfo, impl: str, diffs: Sequence[Diff], notable_only: bool
) -> list[str]:
  """Returns a collapsible table of one implementation's arg specs."""
  counts = _counts(diffs)
  stats = ', '.join(
      f'{name}: {counts[status]}'
      for status, name in _STATUS_NAMES.items()
      if counts[status]
  )
  label = info.change_label
  lines = [
      '<details>',
      (
          f'<summary><code>{html.escape(impl)}</code>: {len(diffs)} specs,'
          f' speedup {_geomean(diffs)} ({html.escape(stats)})</summary>'
      ),
      '',
      (
          f'| Spec | Base (µs) | {label} (µs) | % elements close to XLA (base'
          f' → {label}) | L2 error vs. XLA (base → {label}) | Status |'
      ),
      '|---|--:|--:|--:|--:|---|',
  ]
  shown = [d for d in diffs if _is_notable(d)] if notable_only else diffs
  lines += [
      f'| {_md_escape(d.spec)} | {_time_md(d.base)} | {_time_md(d.change)} | '
      + _numerics_md(
          _percent_close(d.base, d.change), _close_regressed(d.base, d.change)
      )
      + ' | '
      + _numerics_md(_l2(d.base, d.change), _l2_regressed(d.base, d.change))
      + f' | {_md_escape(_status_text(d))} |'
      for d in shown
  ]
  if omitted := len(diffs) - len(shown):
    lines += ['', f'_{omitted} ~same arg specs omitted to fit the size limit._']
  lines += ['', '</details>', '']
  return lines


def _markdown_report(
    info: RunInfo, diffs: DiffsByDevice, report: str, notable_only: bool
) -> str:
  """Returns the markdown report, optionally without the ~same arg specs."""
  lines = _summary_lines(info, diffs, report)
  lines += ['']
  lines += [f'- {item}' for item in _legend(info)]
  for device in info.devices:
    lines += ['', f'#### `{device}`', '']
    by_impl = _supported_by_impl(diffs, device)
    if not by_impl:
      reason = _missing_reason(info, diffs.get(device, {}))
      lines += [f'_{reason[0].upper() + reason[1:]}._']
    for impl, impl_diffs in by_impl.items():
      lines += _impl_md(info, impl, impl_diffs, notable_only)
  return '\n'.join(lines).rstrip('\n') + '\n'


def render_markdown_report(
    info: RunInfo,
    diffs: DiffsByDevice,
    report: str = '',
    max_length: int | None = GITHUB_COMMENT_MAX_LENGTH,
) -> str:
  """Renders the full report in markdown, e.g. for a GitHub PR comment.

  Args:
    info: What was run.
    diffs: `compare` results per device.
    report: Link to the full report, if any.
    max_length: The maximum length of the report. If the report is longer, ~same
      arg specs are left out, and then the report is truncated.

  Returns:
    The summary followed by a collapsible table per device and implementation.
  """
  text = _markdown_report(info, diffs, report, notable_only=False)
  if max_length is None or len(text) <= max_length:
    return text
  text = _markdown_report(info, diffs, report, notable_only=True)
  if len(text) <= max_length:
    return text
  note = '\n_Truncated to fit the size limit; see the full report._\n'
  closing = '\n</details>\n'
  text = text[: max_length - len(note) - len(closing)].rsplit('\n', 1)[0]
  if text.count('<details>') > text.count('</details>'):
    text += '\n' + closing
  return text + note


def _is_http_url(url: str) -> bool:
  """Returns whether `url` uses an http or https scheme."""
  try:
    return urllib.parse.urlsplit(url).scheme in ('http', 'https')
  except ValueError:
    return False


def _md_to_html(text: str) -> str:
  """Converts the header's markdown (code spans and links) to HTML."""
  text = re.sub(
      r'`([^`]*)`', r'<code>\1</code>', html.escape(text, quote=True)
  )
  return re.sub(
      r'\[([^]]*)\]\(([^)]*)\)',
      lambda m: f'<a href="{m[2]}">{m[1]}</a>' if _is_http_url(m[2]) else m[1],
      text,
  )


def _time_html(result: Result) -> str:
  """Returns a time cell's content, linked to the profile if there is one."""
  if result.time_us is None:
    return 'failed' if result.error else _MISSING
  time = f'{result.time_us:.1f}'
  if not result.xprof_url or not _is_http_url(result.xprof_url):
    return time
  return f'<a href="{html.escape(result.xprof_url)}">{time}</a>'


def _numerics_html(text: str, regressed: bool) -> str:
  """Returns a numerics cell, highlighted if the metric regressed."""
  return (
      f'<td class="regressed">{html.escape(text)}</td>'
      if regressed
      else f'<td>{html.escape(text)}</td>'
  )


def _impl_html(info: RunInfo, impl: str, diffs: Sequence[Diff]) -> list[str]:
  """Returns a table of one implementation's arg specs."""
  label = html.escape(info.change_label)
  lines = [
      f'<h3>{html.escape(impl)}</h3>',
      (
          '<table><tr><th>Spec</th><th>Base (µs)</th>'
          f'<th>{label} (µs)</th>'
          f'<th>% elements close to XLA (base → {label})</th>'
          f'<th>L2 error vs. XLA (base → {label})</th>'
          '<th>Status</th></tr>'
      ),
  ]
  lines += [
      f'<tr class="{d.status}{" numerics" if d.numerics else ""}">'
      f'<td>{html.escape(d.spec)}</td>'
      f'<td>{_time_html(d.base)}</td><td>{_time_html(d.change)}</td>'
      + _numerics_html(
          _percent_close(d.base, d.change), _close_regressed(d.base, d.change)
      )
      + _numerics_html(_l2(d.base, d.change), _l2_regressed(d.base, d.change))
      + f'<td>{html.escape(_status_text(d))}</td></tr>'
      for d in diffs
  ]
  lines.append('</table>')
  return lines


def render_html(info: RunInfo, diffs: DiffsByDevice) -> str:
  """Renders the full report: a table per device and implementation."""
  body = [
      f'<h1>Tokamax benchmark diff: {html.escape(info.target)}</h1>',
      '<ul>',
  ]
  body += [
      f'<li>{html.escape(name)}: {_md_to_html(value)}</li>'
      for name, value in _header_lines(info)
  ]
  body.append('</ul>')
  body.append(
      '<ul class="legend">'
      + ''.join(f'<li>{_md_to_html(item)}</li>' for item in _legend(info))
      + '</ul>'
  )
  for device in info.devices:
    body.append(f'<h2>{html.escape(device)}</h2>')
    by_impl = _supported_by_impl(diffs, device)
    if not by_impl:
      reason = _missing_reason(info, diffs.get(device, {}))
      body.append(f'<p>{html.escape(reason[0].upper() + reason[1:])}.</p>')
    for impl, impl_diffs in by_impl.items():
      body += _impl_html(info, impl, impl_diffs)
  return (
      '<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
      f'<title>Tokamax benchmark diff: {html.escape(info.target)}</title>'
      f'<style>{_STYLE}</style></head><body>\n'
      + '\n'.join(body)
      + '\n</body></html>\n'
  )
