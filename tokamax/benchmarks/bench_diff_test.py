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
import contextlib
import dataclasses
import importlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import typing
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
import jax
import jax.numpy as jnp
from tokamax._src import bench_diff_lib
from tokamax._src import benchmarking
from tokamax._src.autotuning import arg_spec as arg_spec_lib
from tokamax._src.ops import op as op_lib
from tokamax.benchmarks import bench_diff


def _norm_spec(name, scale_size=8, **kwargs):
  return arg_spec_lib.ArgSpec(
      args={
          'x': jax.ShapeDtypeStruct((4, 8), jnp.float32),
          'scale': jax.ShapeDtypeStruct((scale_size,), jnp.float32),
          'offset': jax.ShapeDtypeStruct((8,), jnp.float32),
      },
      project='test',
      name=name,
      **kwargs,
  )


class BenchDiffTest(absltest.TestCase):

  def test_resolve_benchmarks_uses_op_arg_specs(self):
    benchmarks = bench_diff.resolve_benchmarks(
        'ragged_dot', impls=('xla',), spec_regex='compute_bound'
    )
    self.assertNotEmpty(benchmarks)
    for benchmark in benchmarks:
      self.assertEqual(type(benchmark.impl).__name__, 'RaggedDot')
      self.assertEqual(
          [type(r).__name__ for r in benchmark.references], ['RaggedDot']
      )
      self.assertIn('compute_bound', benchmark.arg_spec.full_name)

  def test_resolve_benchmarks_selects_impl_by_class_name(self):
    benchmarks = bench_diff.resolve_benchmarks(
        'normalization',
        impls=('Normalization',),
        arg_specs=(_norm_spec('a'),),
    )
    self.assertLen(benchmarks, 1)
    self.assertEqual(type(benchmarks[0].impl).__name__, 'Normalization')

  def test_resolve_benchmarks_filters_arg_specs(self):
    specs = (
        _norm_spec('primary', tags=('primary',)),
        _norm_spec('forward_only', tags=('primary', 'forward_only')),
        _norm_spec('other'),
        _norm_spec(
            'excluded',
            tags=('primary',),
            excluded_platforms=(jax.devices()[0].platform,),
        ),
        arg_spec_lib.ArgSpec(
            args={'mesh': jax.sharding.AbstractMesh((2,), ('d',))},
            project='test',
            name='two_devices',
        ),
    )

    def names(**kwargs):
      benchmarks = bench_diff.resolve_benchmarks(
          'normalization', impls=('xla',), arg_specs=specs, **kwargs
      )
      return [b.arg_spec.full_name for b in benchmarks]

    self.assertEqual(
        names(), ['test_primary', 'test_forward_only', 'test_other']
    )
    self.assertEqual(
        names(tag='primary'), ['test_primary', 'test_forward_only']
    )
    self.assertEqual(
        names(mode='forward_and_vjp'), ['test_primary', 'test_other']
    )
    self.assertEqual(names(spec_regex='^test_o'), ['test_other'])

  def test_resolves_experimental_ops(self):
    benchmarks = bench_diff.resolve_benchmarks('mla', impls=('xla',))
    self.assertNotEmpty(benchmarks)
    self.assertEqual(
        type(benchmarks[0].impl).__name__, 'MultiHeadLatentAttention'
    )

  def test_unknown_op_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown op'):
      bench_diff.resolve_benchmarks('not_an_op')

  def test_load_op_reraises_missing_dependency(self):
    error = ModuleNotFoundError('No module named dep', name='dep')
    with mock.patch.object(importlib, 'import_module', side_effect=error):
      with self.assertRaisesRegex(ModuleNotFoundError, 'dep'):
        bench_diff.load_op('normalization')

  def test_unknown_impl_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown implementation'):
      bench_diff.resolve_benchmarks('normalization', impls=('nope',))

  def test_impls_are_deduplicated(self):
    benchmarks = bench_diff.resolve_benchmarks(
        'normalization',
        impls=('xla', 'Normalization'),
        arg_specs=(_norm_spec('a'),),
    )
    self.assertLen(benchmarks, 1)

  def test_unsupported_impl_raises(self):
    impls, _ = bench_diff.load_op('normalization')
    with mock.patch.object(
        type(impls['xla']), 'supported_on', return_value=False
    ):
      with self.assertRaisesRegex(ValueError, 'not supported'):
        bench_diff.resolve_benchmarks('normalization', impls=('xla',))

  def test_reference_impls(self):
    impls, _ = bench_diff.load_op('kda')
    benchmark, *_ = bench_diff.resolve_benchmarks('kda', impls=('xla',))
    self.assertEqual(benchmark.references, [impls['xla_chunked'], impls['xla']])
    # The base implementation is found when it isn't named `xla`.
    impls, _ = bench_diff.load_op('normalization')
    self.assertEqual(
        bench_diff._reference_impls('normalization', {'ref': impls['xla']}),
        [impls['xla']],
    )

  def test_spec_name(self):
    spec = _norm_spec('tiny')
    self.assertEqual(bench_diff.spec_name(spec), 'test_tiny')
    self.assertEqual(
        bench_diff.spec_name(dataclasses.replace(spec, name='')),
        'test_x_4x8_float32_scale_8_float32_offset_8_float32',
    )
    unnamed = dataclasses.replace(spec, name='', args={'x': spec.args['x']})
    names = [
        bench_diff.spec_name(
            dataclasses.replace(unnamed, args={**unnamed.args, 'mode': mode})
        )
        for mode in ('mean', 'sum')
    ]
    self.assertEqual(
        names, ['test_x_4x8_float32_mode_mean', 'test_x_4x8_float32_mode_sum']
    )

  def test_unnamed_spec_names_are_unique(self):
    for op in ('linear_softmax_cross_entropy_loss', 'triangle_multiplication'):
      with self.subTest(op):
        _, specs = bench_diff.load_op(op)
        names = [bench_diff.spec_name(s) for s in specs]
        self.assertLen(set(names), len(names))

  def test_run_benchmark_reports_mean_time_in_us(self):
    (benchmark,) = bench_diff.resolve_benchmarks(
        'normalization', impls=('xla',), arg_specs=(_norm_spec('tiny'),)
    )
    data = mock.Mock(evaluation_times_ms=[1.0, 3.0])
    with mock.patch.object(benchmarking, 'benchmark', return_value=data):
      record = bench_diff.run_benchmark(benchmark, device_kind='cpu')
    self.assertEqual(record.time_us, 2000.0)

  def test_run_benchmark_backward_modes(self):
    (benchmark,) = bench_diff.resolve_benchmarks(
        'normalization', impls=('xla',), arg_specs=(_norm_spec('tiny'),)
    )
    for mode in ('vjp', 'forward_and_vjp'):
      with self.subTest(mode):
        record = bench_diff.run_benchmark(
            benchmark,
            device_kind='cpu',
            mode=mode,
            method='wallclock',
            iterations=2,
        )
        self.assertIsNone(record.error_type)
        self.assertEqual(record.percent_close, 1.0)

  def test_run_and_compare(self):
    tmp_dir = self.create_tempdir().full_path
    results_path = f'{tmp_dir}/results.json'
    bench_diff.run(
        'normalization',
        results_path,
        impls=('xla',),
        arg_specs=(_norm_spec('tiny'), _norm_spec('bad_scale', scale_size=5)),
        method='wallclock',
        iterations=2,
        command='bench_diff run',
    )
    metadata, records = bench_diff_lib.read_results(results_path)
    self.assertEqual(metadata.devices, (jax.devices()[0].device_kind,))
    self.assertEqual(metadata.mode, 'forward')
    self.assertEqual(metadata.jax_version, jax.__version__)
    self.assertEqual(metadata.command, 'bench_diff run')
    self.assertNotEmpty(metadata.timestamp)
    by_spec = {r.spec: r for r in records}
    self.assertCountEqual(by_spec, ['test_tiny', 'test_bad_scale'])
    self.assertIsNone(by_spec['test_tiny'].error_type)
    self.assertEqual(by_spec['test_tiny'].percent_close, 1.0)
    self.assertIsNone(by_spec['test_bad_scale'].time_us)
    self.assertEqual(by_spec['test_bad_scale'].error_type, 'benchmark')

    output_dir = f'{tmp_dir}/report'
    stdout = io.StringIO()
    with flagsaver.flagsaver(
        base=results_path, pr=results_path, output_dir=output_dir
    ):
      with contextlib.redirect_stdout(stdout):
        bench_diff.main(['bench_diff', 'compare'])
    for name in ('summary.md', 'report.md', 'report.html'):
      self.assertTrue(os.path.exists(f'{output_dir}/{name}'))
    with open(f'{output_dir}/summary.md') as f:
      self.assertIn(f.read().strip(), stdout.getvalue())

  def test_failed_write_keeps_previous_results(self):
    path = f'{self.create_tempdir().full_path}/results.json'
    metadata = bench_diff_lib.Metadata(git_sha='abc')
    bench_diff.write_results(path, metadata, [])
    with open(path) as f:
      previous = f.read()

    def partial_write(tmp, *_):
      with open(tmp, 'w') as f:
        f.write('{')
      raise KeyboardInterrupt

    with mock.patch.object(
        bench_diff_lib, 'write_results', side_effect=partial_write
    ):
      with self.assertRaises(KeyboardInterrupt):
        bench_diff.write_results(path, metadata, [])
    with open(path) as f:
      self.assertEqual(f.read(), previous)
    self.assertFalse(os.path.exists(f'{path}.tmp'))

  def test_reference_failure_keeps_timing(self):
    def failing_reference(x, scale, offset):
      del x, scale, offset  # Unused.
      raise ValueError('reference failed')

    (benchmark,) = bench_diff.resolve_benchmarks(
        'normalization', impls=('xla',), arg_specs=(_norm_spec('tiny'),)
    )
    benchmark = dataclasses.replace(
        benchmark, references=(typing.cast(op_lib.Op, failing_reference),)
    )
    record = bench_diff.run_benchmark(
        benchmark, device_kind='cpu', method='wallclock', iterations=2
    )
    self.assertIsNone(record.error_type)
    self.assertIsNotNone(record.time_us)
    self.assertGreater(typing.cast(float, record.time_us), 0)
    self.assertIsNone(record.percent_close)
    self.assertIsNone(record.l2_diff_max)
    self.assertFalse(record.has_nan)

  def test_unsupported_reference_falls_back_to_the_next(self):
    def unsupported_reference(x, scale, offset):
      del x, scale, offset  # Unused.
      raise NotImplementedError('unsupported')

    (benchmark,) = bench_diff.resolve_benchmarks(
        'normalization', impls=('xla',), arg_specs=(_norm_spec('tiny'),)
    )
    benchmark = dataclasses.replace(
        benchmark,
        references=(
            typing.cast(op_lib.Op, unsupported_reference),
            *benchmark.references,
        ),
    )
    record = bench_diff.run_benchmark(
        benchmark, device_kind='cpu', method='wallclock', iterations=2
    )
    self.assertEqual(record.percent_close, 1.0)

  def _fake_diff_subprocesses(self, calls, pr_sha='prsha'):
    """Returns a fake `subprocess.run` for `diff` that records its calls."""

    def fake_run(cmd, **kwargs):
      calls.append((cmd, kwargs))
      if cmd[:2] == ['git', 'rev-parse']:
        stdout = {'--show-toplevel': '/repo', 'HEAD': 'prsha'}.get(
            cmd[-1], 'basesha'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout + '\n')
      if '-m' in cmd:
        output = next(a for a in cmd if a.startswith('--output='))
        is_base = kwargs['cwd'] != pathlib.Path('/repo')
        record = bench_diff_lib.Record(
            device='cpu', op='normalization', impl='Normalization', spec='s'
        )
        bench_diff_lib.write_results(
            output.removeprefix('--output='),
            bench_diff_lib.Metadata(
                git_sha='basesha' if is_base else pr_sha, git_ref='HEAD'
            ),
            [record],
        )
      return subprocess.CompletedProcess(cmd, 0, stdout='')

    return fake_run

  def test_diff_runs_base_in_git_worktree(self):
    output_dir = self.create_tempdir().full_path
    calls = []
    fake_run = self._fake_diff_subprocesses(calls)
    with flagsaver.flagsaver(
        op='normalization', base_ref='v1', output_dir=output_dir, tag='primary'
    ):
      with mock.patch.object(
          subprocess, 'run', autospec=True, side_effect=fake_run
      ):
        # Some test runners leave `sys.executable` unset.
        with mock.patch.object(sys, 'executable', 'python3'):
          bench_diff.main(['bench_diff', 'diff'])

    worktree_add = next(c for c, _ in calls if c[1:3] == ['worktree', 'add'])
    self.assertEqual(worktree_add[-1], 'basesha')
    runs = [(cmd, kwargs) for cmd, kwargs in calls if '-m' in cmd]
    self.assertLen(runs, 2)
    (base_cmd, base_kwargs), (pr_cmd, pr_kwargs) = runs
    for cmd in (base_cmd, pr_cmd):
      self.assertIn('--op=normalization', cmd)
      self.assertIn('--tag=primary', cmd)
    self.assertIn(f'--output={output_dir}/base.json', base_cmd)
    self.assertIn(f'--output={output_dir}/pr.json', pr_cmd)
    self.assertEqual(base_kwargs['cwd'], pathlib.Path(worktree_add[-2]))
    self.assertEqual(pr_kwargs['cwd'], pathlib.Path('/repo'))
    self.assertStartsWith(base_kwargs['env']['PYTHONPATH'], worktree_add[-2])
    self.assertStartsWith(pr_kwargs['env']['PYTHONPATH'], '/repo')
    base_metadata, _ = bench_diff_lib.read_results(f'{output_dir}/base.json')
    self.assertEqual(base_metadata.git_ref, 'v1')

  def test_diff_raises_if_a_side_ran_the_wrong_commit(self):
    calls = []
    fake_run = self._fake_diff_subprocesses(calls, pr_sha='basesha')
    with flagsaver.flagsaver(
        op='normalization', output_dir=self.create_tempdir().full_path
    ):
      with mock.patch.object(
          subprocess, 'run', autospec=True, side_effect=fake_run
      ):
        with mock.patch.object(sys, 'executable', 'python3'):
          with self.assertRaisesRegex(RuntimeError, "pr.json .*'basesha'"):
            bench_diff.main(['bench_diff', 'diff'])

  def test_diff_raises_if_head_is_unresolved(self):
    calls = []
    fake_run = self._fake_diff_subprocesses(calls, pr_sha='')

    def no_head(cmd, **kwargs):
      if cmd[:2] == ['git', 'rev-parse'] and cmd[-1] == 'HEAD':
        return subprocess.CompletedProcess(cmd, 0, stdout='')
      return fake_run(cmd, **kwargs)

    with flagsaver.flagsaver(
        op='normalization', output_dir=self.create_tempdir().full_path
    ):
      with mock.patch.object(
          subprocess, 'run', autospec=True, side_effect=no_head
      ):
        with self.assertRaisesRegex(ValueError, 'HEAD'):
          bench_diff.main(['bench_diff', 'diff'])
    self.assertEmpty([cmd for cmd, _ in calls if '-m' in cmd])

  def test_diff_removes_worktree_when_base_run_fails(self):
    calls = []
    fake_run = self._fake_diff_subprocesses(calls)

    def fail_base_run(cmd, **kwargs):
      if '-m' in cmd and kwargs['cwd'] != pathlib.Path('/repo'):
        calls.append((cmd, kwargs))
        raise subprocess.CalledProcessError(1, cmd)
      return fake_run(cmd, **kwargs)

    with flagsaver.flagsaver(
        op='normalization', output_dir=self.create_tempdir().full_path
    ):
      with mock.patch.object(
          subprocess, 'run', autospec=True, side_effect=fail_base_run
      ):
        with mock.patch.object(sys, 'executable', 'python3'):
          with self.assertRaises(subprocess.CalledProcessError):
            bench_diff.main(['bench_diff', 'diff'])
    self.assertIn(['worktree', 'remove'], [cmd[1:3] for cmd, _ in calls])
    runs = [kwargs['cwd'] for cmd, kwargs in calls if '-m' in cmd]
    self.assertLen(runs, 1)  # Only the base ran.
    self.assertNotEqual(runs[0], pathlib.Path('/repo'))

  def test_diff_outside_git_checkout_raises(self):
    error = subprocess.CalledProcessError(128, ['git'], stderr='not a repo')
    with flagsaver.flagsaver(op='normalization'):
      with mock.patch.object(
          subprocess, 'run', autospec=True, side_effect=error
      ):
        with self.assertRaisesRegex(ValueError, 'git checkout'):
          bench_diff.main(['bench_diff', 'diff'])

  def test_base_and_pr_import_from_their_own_checkouts(self):
    if not sys.executable or not shutil.which('git'):
      self.skipTest('Needs a Python interpreter and git to run subprocesses.')
    repo = pathlib.Path(self.create_tempdir('repo').full_path)
    main_py = repo / 'fakepkg' / 'main.py'
    main_py.parent.mkdir()
    (repo / 'fakepkg' / '__init__.py').write_text('')

    def git(*args):
      return subprocess.run(
          ['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
          cwd=repo,
          check=True,
          capture_output=True,
          text=True,
      ).stdout.strip()

    marker_writer = (
        'import pathlib, sys\npathlib.Path(sys.argv[1]).write_text({!r})\n'
    )
    git('init', '-q')
    main_py.write_text(marker_writer.format('base'))
    git('add', '-A')
    git('commit', '-qm', 'base')
    base_sha = git('rev-parse', 'HEAD')
    main_py.write_text(marker_writer.format('pr'))
    git('commit', '-qam', 'pr')
    out_dir = pathlib.Path(self.create_tempdir('out').full_path)

    # Run from the repo root, whose `fakepkg` must not shadow the base's.
    with contextlib.chdir(repo):
      bench_diff._run_base_and_pr(
          repo,
          base_sha,
          [str(out_dir / 'base')],
          [str(out_dir / 'pr')],
          module='fakepkg.main',
      )
    self.assertEqual((out_dir / 'base').read_text(), 'base')
    self.assertEqual((out_dir / 'pr').read_text(), 'pr')

  def test_main_requires_a_command(self):
    with self.assertRaisesRegex(app.UsageError, 'Expected one command'):
      bench_diff.main(['bench_diff'])


if __name__ == '__main__':
  absltest.main()
