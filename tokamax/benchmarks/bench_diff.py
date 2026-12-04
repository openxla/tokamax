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
r"""Benchmarks a Tokamax op on base and PR commits and reports the difference.

Benchmarks every implementation of an op that is supported on the local device
on all of the op's arg specs, and checks numerics against the op's reference
implementation. Two runs are then compared into a report for a pull request.

Run on the base commit and on your change, then compare:

  python -m tokamax.benchmarks.bench_diff run --op=ragged_dot \
      --output=base.json
  python -m tokamax.benchmarks.bench_diff run --op=ragged_dot --output=pr.json
  python -m tokamax.benchmarks.bench_diff compare --base=base.json \
      --pr=pr.json --output_dir=bench_diff

Or let the tool check out the base commit in a temporary `git worktree`:

  python -m tokamax.benchmarks.bench_diff diff --op=ragged_dot \
      --base_ref=main --output_dir=bench_diff

`compare` and `diff` write `summary.md` (paste it into the PR description),
`report.md` (post it as a PR comment) and `report.html`.

Times are the mean over `--iterations` runs with the backend's default timing
method, so compare runs from the same machine and treat ratios, not absolute
times, as the result. Only the op's `ARG_SPECS` are swept.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import importlib
import importlib.metadata
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import traceback
import typing
from typing import Any

from absl import app
from absl import flags
from absl import logging
import jax
import numpy as np
from tokamax._src import bench_diff_lib
from tokamax._src import benchmark_numerics
from tokamax._src import benchmarking
from tokamax._src import version
from tokamax._src.autotuning import arg_spec as arg_spec_lib
from tokamax._src.ops import op as op_lib


_MODULE = 'tokamax.benchmarks.bench_diff'
_COMMANDS = ('run', 'compare', 'diff')

_OP = flags.DEFINE_string(
    'op', '', 'Op to benchmark, e.g. `ragged_dot` (`run` and `diff`).'
)
_IMPLS = flags.DEFINE_list(
    'impls',
    [],
    'Implementations to benchmark, as names (e.g. `xla,triton`) or class'
    ' names (e.g. `PallasMosaicGpuRaggedDot`). Defaults to all implementations'
    ' supported on the local device.',
)
_SPEC_REGEX = flags.DEFINE_string(
    'spec_regex', '', 'Only benchmark arg specs whose full name matches this.'
)
_TAG = flags.DEFINE_string(
    'tag', '', 'Only benchmark arg specs with this tag, e.g. `primary`.'
)
_MODE = flags.DEFINE_enum(
    'mode',
    'forward',
    ['forward', 'forward_res', 'vjp', 'forward_and_vjp'],
    'Benchmark mode. Use `vjp` or `forward_and_vjp` if the change touches the'
    ' backward pass.',
)
_METHOD = flags.DEFINE_enum(
    'method',
    '',
    ['', 'wallclock', 'cupti', 'xprof', 'hermetic_xprof'],
    'Timing method. Defaults to the recommended method for the backend.',
)
_ITERATIONS = flags.DEFINE_integer(
    'iterations', 10, 'Number of timed iterations per benchmark.'
)
_OUTPUT = flags.DEFINE_string('output', '', 'Results JSON file (`run`).')
_BASE = flags.DEFINE_string('base', '', 'Base results JSON file (`compare`).')
_PR = flags.DEFINE_string('pr', '', 'PR results JSON file (`compare`).')
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir', 'bench_diff', 'Report directory (`compare` and `diff`).'
)
_BASE_REF = flags.DEFINE_string(
    'base_ref', 'main', 'Git ref to compare the working tree to (`diff`).'
)
_REPO_URL = flags.DEFINE_string(
    'repo_url',
    'https://github.com/openxla/tokamax',
    'Repository URL used to link commits in the report.',
)
_GIT_REF = flags.DEFINE_string(
    'git_ref',
    '',
    'Git ref recorded in the results instead of the checked-out one (`run`;'
    ' set by `diff` for the base).',
)
_REPORT_URL = flags.DEFINE_string(
    'report_url', '', 'URL of the full report, linked from the summary.'
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class OpSource:
  """Where an op's implementations and arg specs are defined.

  Attributes:
    package: Package under `tokamax._src.ops` with `api` and `arg_specs`
      modules.
    implementations: Name of the implementations mapping in `api`.
    arg_specs: Name of the arg specs tuple in `arg_specs`.
    reference: Name of the reference implementation used to check numerics.
      Defaults to the op's base (XLA) implementation.
  """

  package: str
  implementations: str = 'IMPLEMENTATIONS'
  arg_specs: str = 'ARG_SPECS'
  reference: str = ''


# Ops whose sources don't follow the default layout (see `op_source`).
_OP_SOURCES: Mapping[str, OpSource] = {
    'attention': OpSource(package='attention', reference='xla_chunked'),
    'gated_delta_net': OpSource(
        package='kda',
        implementations='GDN_IMPLEMENTATIONS',
        arg_specs='GDN_ARG_SPECS',
    ),
    'kda': OpSource(package='kda', reference='xla_chunked'),
    'mhc_fused_post_pre': OpSource(
        package='mhc',
        implementations='FUSED_POST_PRE_IMPLEMENTATIONS',
        arg_specs='FUSED_POST_PRE_ARG_SPECS',
    ),
    'mhc_lite_post': OpSource(
        package='experimental.mhc_lite',
        implementations='POST_IMPLEMENTATIONS',
        arg_specs='POST_ARG_SPECS',
    ),
    'mhc_lite_post_and_pre': OpSource(
        package='experimental.mhc_lite',
        implementations='POST_AND_PRE_IMPLEMENTATIONS',
        arg_specs='POST_AND_PRE_ARG_SPECS',
    ),
    'mhc_lite_pre': OpSource(
        package='experimental.mhc_lite',
        implementations='PRE_IMPLEMENTATIONS',
        arg_specs='PRE_ARG_SPECS',
    ),
    'mhc_post': OpSource(
        package='mhc',
        implementations='POST_IMPLEMENTATIONS',
        arg_specs='POST_ARG_SPECS',
    ),
    'mhc_pre': OpSource(
        package='mhc',
        implementations='PRE_IMPLEMENTATIONS',
        arg_specs='PRE_ARG_SPECS',
    ),
}


def op_source(op: str) -> OpSource:
  """Returns the source of `op`.

  By default, `op` is defined in `tokamax._src.ops.<op>` or
  `tokamax._src.ops.experimental.<op>`.

  Args:
    op: The op name, e.g. `ragged_dot`.
  """
  return _OP_SOURCES.get(op, OpSource(package=op))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Benchmark:
  """A single op implementation and arg spec to benchmark.

  Attributes:
    op: The op name, e.g. `ragged_dot`.
    impl: The op implementation.
    reference: The implementation used to check numerics, if any.
    arg_spec: The arguments.
  """

  op: str
  impl: op_lib.Op
  reference: op_lib.Op | None
  arg_spec: arg_spec_lib.ArgSpec


def load_op(
    op: str,
) -> tuple[Mapping[str, op_lib.Op], Sequence[arg_spec_lib.ArgSpec]]:
  """Returns the implementations (by name) and arg specs of `op`."""
  source = op_source(op)
  for package in (source.package, f'experimental.{source.package}'):
    prefix = f'tokamax._src.ops.{package}'
    try:
      api = importlib.import_module(f'{prefix}.api')
      arg_specs = importlib.import_module(f'{prefix}.arg_specs')
    except ModuleNotFoundError as e:
      # Missing dependencies of the op's modules are real errors.
      if e.name not in (prefix, f'{prefix}.api', f'{prefix}.arg_specs'):
        raise
      continue
    return getattr(api, source.implementations), getattr(
        arg_specs, source.arg_specs
    )
  raise ValueError(f'Unknown op {op!r}.')


def _reference_impl(
    op: str, impls: Mapping[str, op_lib.Op]
) -> op_lib.Op | None:
  """Returns the implementation used to check numerics of `op`."""
  if reference := op_source(op).reference:
    return impls[reference]
  # The base implementation is defined in `tokamax._src.ops.<op>.base`.
  for impl in impls.values():
    if type(impl).__module__.endswith('.base'):
      return impl
  return impls.get('xla')


def _select_impls(
    impls: Mapping[str, op_lib.Op], names: Sequence[str], device: jax.Device
) -> Sequence[op_lib.Op]:
  """Returns the implementations matching `names` and supported on `device`."""
  if not names:
    return [impl for impl in impls.values() if impl.supported_on(device)]
  selected = []
  for name in names:
    matches = [
        impl
        for key, impl in impls.items()
        if name in (key, type(impl).__name__)
    ]
    if not matches:
      choices = sorted({*impls, *(type(i).__name__ for i in impls.values())})
      raise ValueError(f'Unknown implementation {name!r}, choose: {choices}')
    selected.extend(matches)
  return selected


def _spec_selected(
    spec: arg_spec_lib.ArgSpec,
    *,
    device: jax.Device,
    spec_regex: str,
    tag: str,
    mode: benchmarking.BenchmarkMode,
) -> bool:
  """Returns whether `spec` is benchmarked on `device` in `mode`."""
  return (
      not spec.is_excluded_on(device)
      and (not spec_regex or re.search(spec_regex, spec.full_name) is not None)
      and (not tag or tag in spec.tags)
      and not ('forward_only' in spec.tags and mode != 'forward')
      and spec.num_devices == 1
  )


def resolve_benchmarks(
    op: str,
    *,
    impls: Sequence[str] = (),
    spec_regex: str = '',
    tag: str = '',
    mode: benchmarking.BenchmarkMode = 'forward',
    arg_specs: Sequence[arg_spec_lib.ArgSpec] | None = None,
    device: jax.Device | None = None,
) -> Sequence[Benchmark]:
  """Returns the benchmarks for `op` on `device`.

  Args:
    op: The op name, e.g. `ragged_dot`.
    impls: Implementation names or class names. Defaults to all implementations
      supported on `device`.
    spec_regex: Only arg specs whose full name matches this are included.
    tag: Only arg specs with this tag are included.
    mode: The benchmark mode. Arg specs tagged `forward_only` are only included
      in `forward` mode.
    arg_specs: The arg specs. If `None`, the op's arg specs are used.
    device: The device. If `None`, the default device is used.
  """
  device = jax.devices()[0] if device is None else device
  all_impls, op_arg_specs = load_op(op)
  arg_specs = op_arg_specs if arg_specs is None else arg_specs
  reference = _reference_impl(op, all_impls)
  specs = [
      spec
      for spec in arg_specs
      if _spec_selected(
          spec, device=device, spec_regex=spec_regex, tag=tag, mode=mode
      )
  ]
  benchmarks = []
  for impl in _select_impls(all_impls, impls, device):
    for spec in specs:
      benchmarks.append(
          Benchmark(op=op, impl=impl, reference=reference, arg_spec=spec)
      )
  return benchmarks


def _numerics(
    benchmark: Benchmark,
    output: Any,
    args: Any,
    mode: benchmarking.BenchmarkMode,
) -> Mapping[benchmark_numerics.NumericsMetric, benchmark_numerics.MetricValue]:
  """Returns numerics metrics of `output` relative to the reference.

  If the reference fails, only `has_nan` is returned, so that the timing of the
  implementation is still reported.

  Args:
    benchmark: The benchmark.
    output: The output of the implementation on `args`.
    args: The standardized arguments.
    mode: The benchmark mode.
  """
  if benchmark.reference is None:
    return benchmark_numerics.numerics_metrics(output)
  try:
    # `vjp` mode bakes the forward inputs into the function, so the reference
    # needs the same inputs.
    ref_fn, _ = benchmarking.standardize_function(
        benchmark.reference,
        kwargs=benchmark.arg_spec.args,
        mode=mode,
        seed=0 if mode == 'vjp' else None,
    )
    reference_output = jax.jit(ref_fn)(args)
    return benchmark_numerics.numerics_metrics(output, reference_output)
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception(
        'Reference %s failed on %s, skipping its numerics check.',
        type(benchmark.reference).__name__,
        benchmark.arg_spec.full_name,
    )
    return benchmark_numerics.numerics_metrics(output)


def run_benchmark(
    benchmark: Benchmark,
    *,
    device_kind: str,
    mode: benchmarking.BenchmarkMode = 'forward',
    method: benchmarking.TimingMethod | None = None,
    iterations: int = 10,
) -> bench_diff_lib.Record:
  """Times `benchmark` and checks its numerics.

  Errors are recorded in the returned record rather than raised, so that one
  failing arg spec doesn't stop a sweep.

  Args:
    benchmark: The benchmark.
    device_kind: The device kind recorded in the result.
    mode: The benchmark mode.
    method: The timing method. If `None`, the backend default is used.
    iterations: The number of timed iterations.

  Returns:
    The result, keyed by op, implementation class name and arg spec full name.
  """
  record = bench_diff_lib.Record(
      device=device_kind,
      op=benchmark.op,
      impl=type(benchmark.impl).__name__,
      spec=benchmark.arg_spec.full_name,
  )
  try:
    fn, args = benchmarking.standardize_function(
        benchmark.impl, kwargs=benchmark.arg_spec.args, mode=mode, seed=0
    )
    fn = jax.jit(fn)
    data = benchmarking.benchmark(
        fn, args, iterations=iterations, method=method
    )
    output = fn(args)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception('Benchmark %s failed.', record.key)
    message = ''.join(traceback.format_exception_only(e)).strip()
    return dataclasses.replace(
        record, error_type='benchmark', error_message=message
    )
  metrics = _numerics(benchmark, output, args, mode)
  return dataclasses.replace(
      record,
      time_us=float(np.mean(data.evaluation_times_ms)) * 1e3,
      percent_close=_float_metric(metrics, 'percent_close'),
      l2_diff_max=_float_metric(metrics, 'l2_diff_max'),
      has_nan=bool(metrics['has_nan']),
  )


def _float_metric(
    metrics: Mapping[
        benchmark_numerics.NumericsMetric, benchmark_numerics.MetricValue
    ],
    name: benchmark_numerics.NumericsMetric,
) -> float | None:
  value = metrics.get(name)
  return None if value is None else float(typing.cast(float, value))


def _git(*args: str, cwd: str | os.PathLike[str]) -> str:
  """Returns the stripped output of a git command, or '' if it fails."""
  try:
    result = subprocess.run(
        ['git', *args], cwd=cwd, capture_output=True, text=True, check=True
    )
  except (OSError, subprocess.CalledProcessError):
    # Not a git checkout (e.g. a pip install) or git isn't installed.
    return ''
  return result.stdout.strip()


def _package_version(package: str) -> str:
  try:
    return importlib.metadata.version(package)
  except importlib.metadata.PackageNotFoundError:
    return ''


def _tokamax_dir() -> pathlib.Path:
  return pathlib.Path(version.__file__).resolve().parent.parent


def run_metadata(
    *, mode: str, devices: Sequence[str], command: str, git_ref: str = ''
) -> bench_diff_lib.Metadata:
  """Returns metadata describing the current checkout and environment.

  Args:
    mode: The benchmark mode.
    devices: The device kinds.
    command: The command line.
    git_ref: The git ref to record. Defaults to the checked-out branch.
  """
  cwd = _tokamax_dir()
  git_sha = _git('rev-parse', 'HEAD', cwd=cwd)
  return bench_diff_lib.Metadata(
      git_sha=git_sha or version.TOKAMAX_GIT_REVISION,
      git_ref=git_ref or _git('rev-parse', '--abbrev-ref', 'HEAD', cwd=cwd),
      git_dirty=bool(
          _git('status', '--porcelain', '--untracked-files=no', cwd=cwd)
      ),
      devices=tuple(devices),
      mode=mode,
      jax_version=jax.__version__,
      jaxlib_version=_package_version('jaxlib'),
      tokamax_version=version.TOKAMAX_VERSION,
      command=command,
      timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(
          timespec='seconds'
      ),
  )


def run(
    op: str,
    output: str,
    *,
    impls: Sequence[str] = (),
    spec_regex: str = '',
    tag: str = '',
    mode: benchmarking.BenchmarkMode = 'forward',
    method: benchmarking.TimingMethod | None = None,
    iterations: int = 10,
    arg_specs: Sequence[arg_spec_lib.ArgSpec] | None = None,
    command: str = '',
    git_ref: str = '',
) -> Sequence[bench_diff_lib.Record]:
  """Benchmarks `op` on the default device and writes the results to `output`.

  Args:
    op: The op name, e.g. `ragged_dot`.
    output: Path of the results JSON file.
    impls: Implementation names or class names. Defaults to all implementations
      supported on the device.
    spec_regex: Only arg specs whose full name matches this are benchmarked.
    tag: Only arg specs with this tag are benchmarked.
    mode: The benchmark mode.
    method: The timing method. If `None`, the backend default is used.
    iterations: The number of timed iterations per benchmark.
    arg_specs: The arg specs. If `None`, the op's arg specs are used.
    command: The command line recorded in the results.
    git_ref: The git ref recorded in the results. Defaults to the checked-out
      branch.

  Returns:
    The results.
  """
  device = jax.devices()[0]
  benchmarks = resolve_benchmarks(
      op,
      impls=impls,
      spec_regex=spec_regex,
      tag=tag,
      mode=mode,
      arg_specs=arg_specs,
      device=device,
  )
  if not benchmarks:
    raise ValueError(f'No benchmarks for op {op!r} on {device.device_kind}.')
  metadata = run_metadata(
      mode=mode,
      devices=(device.device_kind,),
      command=command,
      git_ref=git_ref,
  )
  pathlib.Path(output).parent.mkdir(parents=True, exist_ok=True)
  records = []
  for i, benchmark in enumerate(benchmarks):
    record = run_benchmark(
        benchmark,
        device_kind=device.device_kind,
        mode=mode,
        method=method,
        iterations=iterations,
    )
    logging.info(
        '[%d/%d] %s: %s',
        i + 1,
        len(benchmarks),
        record.key,
        record.error_type or f'{record.time_us:.1f} us',
    )
    records.append(record)
    # Written after every benchmark to keep partial results if the run dies.
    bench_diff_lib.write_results(output, metadata, records)
  return records


@dataclasses.dataclass(frozen=True, kw_only=True)
class Report:
  """Paths of the files written by `compare`.

  Attributes:
    summary: Markdown summary to paste into the PR description.
    markdown: Full markdown report to post as a PR comment.
    html: Self-contained HTML report.
  """

  summary: pathlib.Path
  markdown: pathlib.Path
  html: pathlib.Path


def compare(
    base: str,
    pr: str,
    output_dir: str,
    *,
    repo_url: str = '',
    report_url: str = '',
    command: str = '',
) -> Report:
  """Compares two results files and writes the reports to `output_dir`.

  Args:
    base: Path of the base results JSON file.
    pr: Path of the PR results JSON file.
    output_dir: The report directory.
    repo_url: Repository URL used to link commits.
    report_url: URL of the full report, linked from the summary.
    command: The command line shown in the report. Defaults to the PR run's.

  Returns:
    The paths of the written reports.
  """
  base_metadata, base_records = bench_diff_lib.read_results(base)
  pr_metadata, pr_records = bench_diff_lib.read_results(pr)
  records = [*base_records, *pr_records]
  devices = sorted({r.device for r in records})
  diffs = bench_diff_lib.compare_records(base_records, pr_records)
  info = bench_diff_lib.run_info(
      base_metadata,
      pr_metadata,
      devices,
      target=', '.join(sorted({r.op for r in records})),
      command=command or pr_metadata.command,
      repo_url=repo_url,
  )
  out = pathlib.Path(output_dir)
  out.mkdir(parents=True, exist_ok=True)
  report = Report(
      summary=out / 'summary.md',
      markdown=out / 'report.md',
      html=out / 'report.html',
  )
  report.summary.write_text(
      bench_diff_lib.render_summary(info, diffs, report_url)
  )
  report.markdown.write_text(bench_diff_lib.render_markdown_report(info, diffs))
  report.html.write_text(bench_diff_lib.render_html(info, diffs))
  return report


def _run_args(output: str, *, git_ref: str = '') -> list[str]:
  """Returns `run` arguments matching the current flags."""
  args = ['run', f'--op={_OP.value}', f'--output={output}']
  args += [f'--mode={_MODE.value}', f'--iterations={_ITERATIONS.value}']
  for flag in (_IMPLS, _SPEC_REGEX, _TAG, _METHOD):
    if flag.value:
      value = flag.value
      value = ','.join(value) if isinstance(value, list) else value
      args.append(f'--{flag.name}={value}')
  if git_ref:
    args.append(f'--git_ref={git_ref}')
  return args


def _run_in_checkout(
    checkout: pathlib.Path, args: Sequence[str], *, module: str = _MODULE
) -> None:
  """Runs `python -m <module> <args>` with packages imported from `checkout`."""
  env = dict(os.environ)
  env['PYTHONPATH'] = os.pathsep.join(
      filter(None, (str(checkout), env.get('PYTHONPATH')))
  )
  cmd = [sys.executable or 'python3', '-m', module, *args]
  logging.info('Running %s in %s', shlex.join(cmd), checkout)
  # `python -m` puts the working directory first on `sys.path`, ahead of
  # `PYTHONPATH`, so run from `checkout` to import its packages.
  subprocess.run(cmd, env=env, cwd=checkout, check=True)


def _run_base_and_pr(
    repo: pathlib.Path,
    base_sha: str,
    base_args: Sequence[str],
    pr_args: Sequence[str],
    *,
    module: str = _MODULE,
) -> None:
  """Runs `module` on `base_sha` in a temporary worktree, then on `repo`."""
  with tempfile.TemporaryDirectory() as tmp_dir:
    worktree = pathlib.Path(tmp_dir) / 'base'
    subprocess.run(
        ['git', 'worktree', 'add', '--detach', str(worktree), base_sha],
        cwd=repo,
        check=True,
    )
    try:
      _run_in_checkout(worktree, base_args, module=module)
    finally:
      subprocess.run(
          ['git', 'worktree', 'remove', '--force', str(worktree)],
          cwd=repo,
          check=True,
      )
  _run_in_checkout(repo, pr_args, module=module)


def _check_git_sha(results: pathlib.Path, expected_sha: str, side: str) -> None:
  """Raises if `results` weren't produced at `expected_sha`."""
  metadata, _ = bench_diff_lib.read_results(str(results))
  if metadata.git_sha != expected_sha:
    raise RuntimeError(
        f'The {side} run benchmarked commit {metadata.git_sha[:12]!r}, not'
        f' {expected_sha[:12]!r}.'
    )


def diff(base_ref: str, output_dir: str) -> Report:
  """Benchmarks `base_ref` and the working tree, and compares them.

  The base is checked out in a temporary `git worktree`; `base_ref` must
  include this tool. Each side runs in its own process.

  Args:
    base_ref: The git ref of the base commit, e.g. `main`.
    output_dir: The report directory, which also receives the results files.

  Returns:
    The paths of the written reports.

  Raises:
    ValueError: If not run from a git checkout, or `base_ref` is unknown.
    RuntimeError: If a side didn't benchmark the expected commit.
  """
  repo_dir = _git('rev-parse', '--show-toplevel', cwd=_tokamax_dir())
  if not repo_dir:
    raise ValueError('`diff` must be run from a git checkout of Tokamax.')
  repo = pathlib.Path(repo_dir)
  base_sha = _git('rev-parse', '--verify', f'{base_ref}^{{commit}}', cwd=repo)
  if not base_sha:
    raise ValueError(f'Unknown git ref {base_ref!r}.')
  pr_sha = _git('rev-parse', 'HEAD', cwd=repo)
  out = pathlib.Path(output_dir).resolve()
  out.mkdir(parents=True, exist_ok=True)
  base_json, pr_json = out / 'base.json', out / 'pr.json'
  _run_base_and_pr(
      repo,
      base_sha,
      _run_args(str(base_json), git_ref=base_ref),
      _run_args(str(pr_json)),
  )
  _check_git_sha(base_json, base_sha, 'base')
  _check_git_sha(pr_json, pr_sha, 'PR')
  return compare(
      str(base_json),
      str(pr_json),
      str(out),
      repo_url=_REPO_URL.value,
      report_url=_REPORT_URL.value,
      command=_command_line(sys.argv),
  )


def _command_line(argv: Sequence[str]) -> str:
  """Returns the command line, with flags, that ran this tool."""
  return shlex.join(['python', '-m', _MODULE, *argv[1:]])


def _require(*flag_holders: flags.FlagHolder[str]) -> None:
  for flag in flag_holders:
    if not flag.value:
      raise app.UsageError(f'--{flag.name} is required.')


def _print_report(report: Report) -> None:
  print(bench_diff_lib.copy_snippet(report.summary.read_text()))
  print(f'Full report: {report.markdown} and {report.html}')


def _run_from_flags() -> None:
  _require(_OP, _OUTPUT)
  run(
      _OP.value,
      _OUTPUT.value,
      impls=_IMPLS.value,
      spec_regex=_SPEC_REGEX.value,
      tag=_TAG.value,
      mode=typing.cast(benchmarking.BenchmarkMode, _MODE.value),
      method=typing.cast(benchmarking.TimingMethod, _METHOD.value or None),
      iterations=_ITERATIONS.value,
      command=_command_line(sys.argv),
      git_ref=_GIT_REF.value,
  )


def _compare_from_flags() -> Report:
  _require(_BASE, _PR, _OUTPUT_DIR)
  return compare(
      _BASE.value,
      _PR.value,
      _OUTPUT_DIR.value,
      repo_url=_REPO_URL.value,
      report_url=_REPORT_URL.value,
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2 or argv[1] not in _COMMANDS:
    raise app.UsageError(f'Expected one command: {", ".join(_COMMANDS)}.')
  if argv[1] == 'run':
    _run_from_flags()
  elif argv[1] == 'compare':
    _print_report(_compare_from_flags())
  else:
    _require(_OP, _BASE_REF, _OUTPUT_DIR)
    _print_report(diff(_BASE_REF.value, _OUTPUT_DIR.value))


if __name__ == '__main__':
  app.run(main)
