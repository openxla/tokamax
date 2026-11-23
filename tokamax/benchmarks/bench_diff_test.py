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
import io
import json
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
      self.assertIsNotNone(benchmark.reference)
      self.assertEqual(type(benchmark.reference).__name__, 'RaggedDot')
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

  def test_unknown_impl_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown implementation'):
      bench_diff.resolve_benchmarks('normalization', impls=('nope',))

  def test_run_twice_and_compare(self):
    tmp_dir = self.create_tempdir()
    specs = (_norm_spec('tiny'), _norm_spec('bad_scale', scale_size=5))
    paths = {}
    for side in ('base', 'pr'):
      paths[side] = tmp_dir.full_path + f'/{side}.json'
      bench_diff.run(
          'normalization',
          paths[side],
          impls=('xla',),
          arg_specs=specs,
          method='wallclock',
          iterations=2,
          command=f'bench_diff run {side}',
      )

    with open(paths['pr']) as f:
      results = json.load(f)
    self.assertEqual(results['metadata']['mode'], 'forward')
    self.assertEqual(results['metadata']['command'], 'bench_diff run pr')
    self.assertEqual(
        results['metadata']['devices'], [jax.devices()[0].device_kind]
    )
    by_spec = {r['spec']: r for r in results['results']}
    self.assertCountEqual(by_spec, ['test_tiny', 'test_bad_scale'])
    tiny = by_spec['test_tiny']
    self.assertEqual(tiny['op'], 'normalization')
    self.assertEqual(tiny['impl'], 'Normalization')
    self.assertGreater(tiny['time_us'], 0)
    self.assertEqual(tiny['numerics']['percent_close'], 1.0)
    self.assertEqual(tiny['numerics']['l2_diff_max'], 0.0)
    self.assertFalse(tiny['numerics']['has_nan'])
    self.assertIsNone(tiny['error'])
    bad = by_spec['test_bad_scale']
    self.assertIsNone(bad['time_us'])
    self.assertEqual(bad['error']['type'], 'benchmark')
    self.assertStartsWith(bad['error']['message'], 'ValueError: ')

    output_dir = tmp_dir.full_path + '/report'
    stdout = io.StringIO()
    with flagsaver.flagsaver(
        base=paths['base'], pr=paths['pr'], output_dir=output_dir
    ):
      with contextlib.redirect_stdout(stdout):
        bench_diff.main(['bench_diff', 'compare'])

    with open(output_dir + '/summary.md') as f:
      summary = f.read()
    self.assertIn('### Tokamax benchmark diff', summary)
    self.assertIn('Normalization', summary)
    self.assertIn(summary.strip(), stdout.getvalue())
    self.assertIn('========', stdout.getvalue())
    with open(output_dir + '/report.md') as f:
      report = f.read()
    self.assertIn('<details>', report)
    self.assertIn(r'test\_tiny', report)
    self.assertIn('benchmark: ValueError: ', report)
    with open(output_dir + '/report.html') as f:
      self.assertIn('test_tiny', f.read())

  def test_reference_failure_keeps_timing(self):
    def failing_reference(x, scale, offset):
      del x, scale, offset  # Unused.
      raise ValueError('reference failed')

    (benchmark,) = bench_diff.resolve_benchmarks(
        'normalization', impls=('xla',), arg_specs=(_norm_spec('tiny'),)
    )
    benchmark = dataclasses.replace(
        benchmark, reference=typing.cast(op_lib.Op, failing_reference)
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

  def _fake_git_and_runs(self, calls, *, pr_sha='prsha'):
    """Returns a fake `subprocess.run` for `diff`, recording calls."""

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
            device='cpu',
            op='normalization',
            impl='Normalization',
            spec='s',
            time_us=10.0,
        )
        bench_diff_lib.write_results(
            output.removeprefix('--output='),
            bench_diff_lib.Metadata(git_sha='basesha' if is_base else pr_sha),
            [record],
        )
      return subprocess.CompletedProcess(cmd, 0, stdout='')

    return fake_run

  def test_diff_runs_base_in_git_worktree(self):
    output_dir = self.create_tempdir().full_path
    calls = []
    with flagsaver.flagsaver(
        op='normalization', base_ref='v1', output_dir=output_dir, tag='primary'
    ):
      with mock.patch.object(
          subprocess, 'run', side_effect=self._fake_git_and_runs(calls)
      ):
        report = bench_diff.diff('v1', output_dir)

    git_cmds = [cmd[1:3] for cmd, _ in calls if cmd[0] == 'git']
    self.assertEqual(
        git_cmds,
        [
            ['rev-parse', '--show-toplevel'],
            ['rev-parse', '--verify'],
            ['rev-parse', 'HEAD'],
            ['worktree', 'add'],
            ['worktree', 'remove'],
        ],
    )
    worktree_add = next(
        cmd for cmd, _ in calls if cmd[1:3] == ['worktree', 'add']
    )
    self.assertEqual(worktree_add[-1], 'basesha')
    worktree = pathlib.Path(worktree_add[-2])
    runs = [(cmd, kwargs) for cmd, kwargs in calls if '-m' in cmd]
    self.assertLen(runs, 2)
    (base_cmd, base_kwargs), (pr_cmd, pr_kwargs) = runs
    self.assertIn('--op=normalization', base_cmd)
    self.assertIn('--tag=primary', base_cmd)
    self.assertIn('--git_ref=v1', base_cmd)
    self.assertNotIn('--git_ref=v1', pr_cmd)
    self.assertIn(f'--output={output_dir}/base.json', base_cmd)
    self.assertIn(f'--output={output_dir}/pr.json', pr_cmd)
    self.assertEqual(base_kwargs['cwd'], worktree)
    self.assertEqual(pr_kwargs['cwd'], pathlib.Path('/repo'))
    self.assertStartsWith(base_kwargs['env']['PYTHONPATH'], str(worktree))
    self.assertStartsWith(pr_kwargs['env']['PYTHONPATH'], '/repo')
    self.assertIn('Normalization', report.summary.read_text())

  def test_diff_raises_if_a_side_ran_the_wrong_commit(self):
    output_dir = self.create_tempdir().full_path
    calls = []
    fake_run = self._fake_git_and_runs(calls, pr_sha='basesha')
    with flagsaver.flagsaver(op='normalization', output_dir=output_dir):
      with mock.patch.object(subprocess, 'run', side_effect=fake_run):
        with self.assertRaisesRegex(RuntimeError, "PR run .*'basesha'"):
          bench_diff.diff('v1', output_dir)

  def test_base_and_pr_import_from_their_own_checkouts(self):
    if not (sys.executable or shutil.which('python3')):
      self.skipTest('No Python interpreter to run subprocesses with.')
    if not shutil.which('git'):
      self.skipTest('git is not installed.')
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

    git('init', '-q')
    marker_writer = (
        'import pathlib, sys\npathlib.Path(sys.argv[1]).write_text({!r})\n'
    )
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
