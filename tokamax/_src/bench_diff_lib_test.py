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

import dataclasses
import json
import os

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src import bench_diff_lib

Status = bench_diff_lib.Status

_GPU = 'NVIDIA H100'
_TPU = 'TPU v6 lite'
_INFO = bench_diff_lib.RunInfo(
    target='my_op',
    devices=(_GPU, _TPU),
    base='`main` (`0123456789ab`)',
    change='`my-branch` (`ba9876543210`)',
    command='python -m tokamax.benchmarks.bench_diff compare',
    params=(('Mode', '`forward`'),),
)


def _record(spec, time_us=None, l2=None, close=None, device=_GPU, **kwargs):
  """Returns a record of `Impl (op)` on `spec`."""
  return bench_diff_lib.Record(
      device=device,
      op='op',
      impl='Impl',
      spec=spec,
      time_us=time_us,
      l2_diff_max=l2,
      percent_close=close,
      **kwargs,
  )


def _diffs():
  """Returns diffs with one arg spec per status on `_GPU`, none on `_TPU`."""
  base = [
      _record('faster', 100.0, 1e-3, 1.0, xprof_url='http://x/b'),
      _record('same', 50.0, 0.5),
      _record('slower', 10.0, 0.5, 0.99),
      _record('broken', 10.0),
      _record('nan', 10.0, 0.5),
      _record('unsupported', error_type='compile', error_message='Nope'),
      _record('repaired', error_type='compile', error_message='Old bug'),
      _record('preempted', 10.0),  # No change result, e.g. the run crashed.
      _record('unsupported', device=_TPU, error_type='compile'),
  ]
  change = [
      _record('faster', 80.0, 1e-3, 1.0, xprof_url='http://x/c'),
      _record('same', 50.5, 0.6),  # L2 error regressed.
      _record('slower', 12.0, 0.5, 0.95),  # % close regressed.
      _record('broken', error_type='compile', error_message='Boom'),
      _record('nan', 10.0, has_nan=True),
      _record('unsupported', error_type='compile', error_message='Nope'),
      _record('repaired', 5.0),
      _record('unsupported', device=_TPU, error_type='compile'),
  ]
  return bench_diff_lib.compare_records(base, change)


def _compare_one(base, change):
  """Returns the diff of a single arg spec."""
  (diff,) = bench_diff_lib.compare_records([base], [change])[_GPU]['Impl (op)']
  return diff


class BenchDiffLibTest(parameterized.TestCase):

  def test_record_to_result(self):
    self.assertEqual(
        _record('ok', 10.0, 1e-3, xprof_url='http://x').to_result(),
        bench_diff_lib.Result(time_us=10.0, xprof_url='http://x', l2_diff=1e-3),
    )
    self.assertEqual(
        _record(
            'bad',
            12.0,
            xprof_url='http://x',
            error_type='run',
            error_message='Traceback...\nValueError: VMEM OOM\n}}, meta={..}',
        ).to_result(),
        bench_diff_lib.Result(error='run: ValueError: VMEM OOM'),
    )

  def test_nan_error_message_is_a_nan(self):
    nan = _record(
        'nan',
        error_type='run',
        error_message='AssertionError: NaNs found in output.',
    )
    self.assertTrue(nan.to_result().has_nan)
    diff = _compare_one(_record('nan', 1.0, 0.5), nan)
    self.assertEqual(diff.status, Status.NUMERICS)
    self.assertEqual(diff.numerics, 'NaN in the output')

  @parameterized.parameters(
      (None, 'Boom', None),
      ('', 'Boom', None),
      ('compile', '', 'compile'),
      ('run', 'first\n\nlast line\n', 'run: last line'),
      ('run', 'x.y.FooError: a\ndetails', 'run: x.y.FooError: a'),
      ('run', 'a' * 200, 'run: ' + 'a' * 120),
  )
  def test_format_error(self, error_type, message, expected):
    self.assertEqual(bench_diff_lib.format_error(error_type, message), expected)

  def test_statuses(self):
    diffs = {d.spec: d for d in _diffs()[_GPU]['Impl (op)']}
    self.assertEqual(
        {spec: d.status for spec, d in diffs.items()},
        {
            'broken': Status.NEW_FAILURE,
            'faster': Status.FASTER,
            'nan': Status.NUMERICS,
            'preempted': Status.MISSING,
            'repaired': Status.FIXED,
            'same': Status.SAME,
            'slower': Status.SLOWER,
            'unsupported': Status.FAILED,
        },
    )
    self.assertAlmostEqual(diffs['faster'].speedup, 1.25)
    self.assertIsNone(diffs['broken'].speedup)

  @parameterized.parameters(
      (102.9, Status.SAME),
      (97.1, Status.SAME),
      (103.1, Status.SLOWER),
      (96.9, Status.FASTER),
  )
  def test_time_threshold(self, change_time, status):
    diff = _compare_one(_record('s', 100.0), _record('s', change_time))
    self.assertEqual(diff.status, status)

  def test_nan_on_both_sides_is_not_a_regression(self):
    diff = _compare_one(
        _record('s', 1.0, has_nan=True), _record('s', 1.0, has_nan=True)
    )
    self.assertEqual(diff.status, Status.SAME)
    self.assertIsNone(diff.numerics)

  def test_numerics_regressions(self):
    diffs = {d.spec: d for d in _diffs()[_GPU]['Impl (op)']}
    self.assertEqual(diffs['same'].numerics, 'L2 error 0.5 → 0.6 (+20.0%)')
    self.assertEqual(diffs['slower'].numerics, '% close 99.00% → 95.00%')
    self.assertEqual(diffs['nan'].numerics, 'NaN in the output')

  @parameterized.named_parameters(
      ('l2_within_threshold', (0.5, None), (0.54, None)),
      ('l2_within_epsilon_of_zero', (0.0, None), (1e-7, None)),
      ('percent_close_within_threshold', (None, 0.99), (None, 0.985)),
  )
  def test_numerics_within_thresholds(self, base_numerics, change_numerics):
    diff = _compare_one(
        _record('s', 1.0, *base_numerics), _record('s', 1.0, *change_numerics)
    )
    self.assertIsNone(diff.numerics)

  @parameterized.parameters(
      (
          (0.5, 0.9),
          (0.2, 0.9),
          '<td>90.00% → 90.00%</td><td>0.5 → 0.2 (-60.0%)</td>',
      ),
      (
          (0.0, 1.0),
          (0.0, 0.5),
          '<td class="regressed">100.00% → 50.00%</td><td>0 → 0</td>',
      ),
      (
          (2.0, None),
          (3.0, None),
          '<td>—</td><td class="regressed">2.00 → 3.00 (+50.0%)</td>',
      ),
      ((0.0, None), (1e-7, None), '<td>—</td><td>0 → 1e-07</td>'),
      ((None, None), (0.5, 1.0), '<td>— → 100.00%</td><td>— → 0.5</td>'),
  )
  def test_numerics_html(self, base_numerics, change_numerics, cells):
    diffs = bench_diff_lib.compare_records(
        [_record('s', 1.0, *base_numerics)],
        [_record('s', 1.0, *change_numerics)],
    )
    page = bench_diff_lib.render_html(_INFO, diffs)
    self.assertIn(f'<td>1.0</td><td>1.0</td>{cells}', page)

  def test_render_summary(self):
    md = bench_diff_lib.render_summary(_INFO, _diffs(), report='report.html')
    self.assertStartsWith(md, '### Tokamax benchmark diff: `my_op`\n\n')
    for line in (
        '- Mode: `forward`',
        '- Devices: `NVIDIA H100`, `TPU v6 lite`',
        '- Base: `main` (`0123456789ab`)',
        '- PR: `my-branch` (`ba9876543210`)',
        '- Command: `python -m tokamax.benchmarks.bench_diff compare`',
        '- Full report: report.html',
        (
            '| Device | Impl | Speedup (geomean) | Faster | Slower | ~Same |'
            ' Numerics regressions | New failures | Fixed | Missing | Failed |'
        ),
        # Geomean over faster/same/slower: (1.25 * 50/50.5 * 10/12) ** (1/3).
        (
            '| `NVIDIA H100` | `Impl (op)` | 1.010x | 1 | 1 | 1 | 3 | 1 | 1 | 1'
            ' | 1 |'
        ),
        '| `TPU v6 lite` | not supported | | | | | | | | | |',
    ):
      self.assertIn(line + '\n', md)
    self.assertEndsWith(
        md,
        '\n\n_🟢 faster / 🔴 slower: time changed by more than 3%. % close:'
        ' share of output elements within `np.isclose` of the XLA reference.'
        ' L2 error: ‖out − ref‖. ⚠️ Numerics regression: NaN, % close down'
        ' more than 1 point, or L2 error up more than 10%. Fixed: fails only'
        ' on base. Missing: no result on one side (see the logs). Failed:'
        ' fails on both._\n',
    )
    self.assertNotIn('<table', md)
    self.assertNotIn('Full report', bench_diff_lib.render_summary(_INFO, {}))

  def test_header_order(self):
    info = dataclasses.replace(
        _INFO,
        change_label='CL',
        links=(('Logs', '[run](http://logs)'),),
        warnings=(('⚠️ Note', 'flaky'),),
    )
    md = bench_diff_lib.render_summary(info, {}, report='r')
    labels = [
        line[2:].split(':')[0] for line in md.splitlines() if line[:2] == '- '
    ]
    self.assertEqual(
        labels,
        [
            'Mode',
            'Devices',
            'Base',
            'CL',
            'Logs',
            'Command',
            '⚠️ Note',
            'Full report',
        ],
    )

  def test_no_results(self):
    # E.g. both runs failed, so there are no results to compare.
    md = bench_diff_lib.render_summary(_INFO, {})
    self.assertIn('| `NVIDIA H100` | no results (check the logs) |', md)
    page = bench_diff_lib.render_html(_INFO, {})
    self.assertIn(
        '<h2>NVIDIA H100</h2>\n<p>No results (check the logs).</p>', page
    )
    report = bench_diff_lib.render_markdown_report(_INFO, {})
    self.assertIn(
        '#### `NVIDIA H100`\n\n_No results (check the logs)._', report
    )

  def test_render_html(self):
    page = bench_diff_lib.render_html(_INFO, _diffs())
    self.assertStartsWith(page, '<!DOCTYPE html>')
    for snippet in (
        '<title>Tokamax benchmark diff: my_op</title>',
        '<li>Mode: <code>forward</code></li>',
        '<li>PR: <code>my-branch</code> (<code>ba9876543210</code>)</li>',
        '<h2>NVIDIA H100</h2>\n<h3>Impl (op)</h3>',
        (
            '<tr class="faster"><td>faster</td>'
            '<td><a href="http://x/b">100.0</a></td>'
            '<td><a href="http://x/c">80.0</a></td>'
            '<td>100.00% → 100.00%</td><td>0.001 → 0.001</td>'
            '<td>🟢 faster (-20.0%)</td></tr>'
        ),
        '<td>~same (+1.0%) ⚠️ L2 error 0.5 → 0.6 (+20.0%)</td>',
        (
            '<tr class="slower numerics"><td>slower</td>'
            '<td>10.0</td><td>12.0</td>'
            '<td class="regressed">99.00% → 95.00%</td>'
        ),
        '<th>PR (µs)</th>',
        '<th>% elements close to XLA (base → PR)</th>',
        '<th>L2 error vs. XLA (base → PR)</th>',
        '<td>❌ new failure: compile: Boom</td>',
        '<td>failed: compile: Nope</td>',
        '<td>✅ fixed</td>',
        '<td>missing</td>',
        '<td>⚠️ NaN in the output</td>',
        '<h2>TPU v6 lite</h2>\n<p>Not supported.</p>',
        '<ul class="legend"><li>Time: mean µs. 🟢 faster',
        '<li>Numerics columns show base → PR.',
    ):
      self.assertIn(snippet, page)

  def test_render_html_escapes(self):
    diffs = bench_diff_lib.compare_records(
        [_record('a<b>', 1.0, xprof_url='javascript:alert(1)')],
        [
            _record(
                'a<b>',
                error_type='run',
                error_message='Bad <x> & y',
            ),
            _record('c', 2.0, xprof_url='https://x/c?q="1"'),
        ],
    )
    info = dataclasses.replace(
        _INFO,
        base='[x](" onclick="x) [y](javascript:x)',
        change='[z](https://example.com/" onclick="x)',
        links=(('Bad', '[b](http://[invalid)'),),
    )
    page = bench_diff_lib.render_html(info, diffs)
    self.assertIn('<td>a&lt;b&gt;</td>', page)
    self.assertIn('new failure: run: Bad &lt;x&gt; &amp; y', page)
    self.assertIn('<li>Base: x y</li>', page)
    self.assertIn(
        '<li>PR: <a href="https://example.com/&quot;'
        ' onclick=&quot;x">z</a></li>',
        page,
    )
    self.assertIn('<li>Bad: b</li>', page)
    self.assertIn('<td>1.0</td>', page)
    self.assertIn(
        '<td><a href="https://x/c?q=&quot;1&quot;">2.0</a></td>', page
    )
    self.assertNotIn('javascript:', page)
    self.assertNotIn('onclick="', page)

  def test_render_markdown_report(self):
    report = bench_diff_lib.render_markdown_report(_INFO, _diffs())
    summary = bench_diff_lib.render_summary(_INFO, _diffs())
    self.assertStartsWith(report, summary.split('\n_🟢')[0])
    for snippet in (
        '- Time: mean µs. 🟢 faster / 🔴 slower:',
        '#### `NVIDIA H100`\n\n<details>\n',
        (
            '<summary><code>Impl (op)</code>: 8 specs, speedup 1.010x'
            ' (faster: 1, slower: 1, ~same: 1, numerics regressions: 3, new'
            ' failures: 1, fixed: 1, missing: 1, failed: 1)</summary>\n\n'
        ),
        (
            '| Spec | Base (µs) | PR (µs) | % elements close to XLA (base →'
            ' PR) | L2 error vs. XLA (base → PR) | Status |\n'
            '|---|--:|--:|--:|--:|---|\n'
        ),
        (
            '| faster | [100.0](<http://x/b>) | [80.0](<http://x/c>) |'
            ' 100.00% → 100.00% | 0.001 → 0.001 | 🟢 faster (-20.0%) |\n'
        ),
        (
            '| slower | 10.0 | 12.0 | **99.00% → 95.00%** | 0.5 → 0.5 |'
            ' 🔴 slower (+20.0%) ⚠️ % close 99.00% → 95.00% |\n'
        ),
        '| broken | 10.0 | failed |',
        '\n\n</details>\n',
        '#### `TPU v6 lite`\n\n_Not supported._',
    ):
      self.assertIn(snippet, report)
    self.assertNotIn('omitted', report)

  def test_render_markdown_report_escapes(self):
    diffs = bench_diff_lib.compare_records(
        [_record('x|y*_z', 1.0)],
        [
            _record(
                'x|y*_z',
                error_type='run',
                error_message='ValueError: a | <b>\ndetails',
            )
        ],
    )
    report = bench_diff_lib.render_markdown_report(_INFO, diffs)
    self.assertIn('| x\\|y\\*\\_z | 1.0 | failed |', report)
    self.assertIn('❌ new failure: run: ValueError: a \\| &lt;b&gt; |', report)

  def test_render_markdown_report_max_length(self):
    base = [_record(f'spec{i}', 10.0) for i in range(200)]
    change = [_record(f'spec{i}', 10.0) for i in range(199)]
    change.append(_record('spec199', 20.0))
    diffs = bench_diff_lib.compare_records(base, change)
    full = bench_diff_lib.render_markdown_report(_INFO, diffs)
    self.assertIn('| spec0 |', full)

    short = bench_diff_lib.render_markdown_report(
        _INFO, diffs, max_length=len(full) - 1
    )
    self.assertLess(len(short), len(full))
    self.assertNotIn('| spec0 |', short)
    self.assertIn('| spec199 | 10.0 | 20.0 |', short)
    self.assertIn('_199 ~same arg specs omitted to fit the size limit._', short)

    max_length = len(short) - 1
    truncated = bench_diff_lib.render_markdown_report(
        _INFO, diffs, max_length=max_length
    )
    self.assertLessEqual(len(truncated), max_length)
    self.assertIn('<details>', truncated)
    self.assertEndsWith(
        truncated, '_Truncated to fit the size limit; see the full report._\n'
    )
    self.assertEqual(
        truncated.count('<details>'), truncated.count('</details>')
    )

  def test_copy_snippet(self):
    self.assertEqual(
        bench_diff_lib.copy_snippet('md\n'),
        '======== Copy below into your PR description ========\nmd\n'
        '======== End of PR description snippet ========\n',
    )
    self.assertEqual(
        bench_diff_lib.copy_snippet('md\n', 'CL description', 'MARKDOWN=true'),
        '======== Copy below into your CL description (MARKDOWN=true)'
        ' ========\nmd\n======== End of CL description snippet ========\n',
    )

  def test_json_round_trip(self):
    metadata = bench_diff_lib.Metadata(
        git_sha='0123456789abcdef',
        git_ref='main',
        git_dirty=True,
        devices=(_GPU,),
        mode='forward',
        jax_version='0.7.0',
        jaxlib_version='0.7.0',
        tokamax_version='0.1.0',
        command='bench_diff run --op=op',
        timestamp='2026-01-01T00:00:00+00:00',
    )
    records = [
        _record('ok', 10.0, 1e-3, 0.99, xprof_url='http://x'),
        _record('nan', 10.0, has_nan=True),
        _record('bad', error_type='run', error_message='Boom\nmore'),
        _record('bare'),
    ]
    path = os.path.join(self.create_tempdir().full_path, 'results.json')
    bench_diff_lib.write_results(path, metadata, records)
    self.assertEqual(bench_diff_lib.read_results(path), (metadata, records))

    with open(path) as f:
      obj = json.load(f)
    self.assertEqual(obj['schema_version'], 1)
    self.assertEqual(obj['metadata']['devices'], [_GPU])
    self.assertEqual(
        obj['results'][0],
        {
            'device': _GPU,
            'op': 'op',
            'impl': 'Impl',
            'spec': 'ok',
            'time_us': 10.0,
            'xprof_url': 'http://x',
            'numerics': {
                'percent_close': 0.99,
                'l2_diff_max': 1e-3,
                'has_nan': False,
            },
            'error': None,
        },
    )
    self.assertEqual(
        obj['results'][2]['error'], {'type': 'run', 'message': 'Boom\nmore'}
    )
    self.assertIsNone(obj['results'][3]['numerics'])

  def test_from_json_minimal_and_unknown_fields(self):
    metadata, records = bench_diff_lib.from_json({
        'schema_version': 1,
        'metadata': {'git_sha': 'abc', 'future_field': 1},
        'results': [{
            'device': _GPU,
            'op': 'op',
            'impl': 'Impl',
            'spec': 's',
            'time_us': 1.0,
            'future_field': 2,
        }],
    })
    self.assertEqual(metadata, bench_diff_lib.Metadata(git_sha='abc'))
    self.assertEqual(records, [_record('s', 1.0)])
    self.assertEqual(records[0].key, 'op|Impl|s')

  def test_from_json_errors(self):
    with self.assertRaisesRegex(ValueError, 'schema version 2'):
      bench_diff_lib.from_json({'schema_version': 2})
    with self.assertRaisesRegex(ValueError, "Result 0 has no 'spec' field"):
      bench_diff_lib.from_json({
          'schema_version': 1,
          'results': [{'device': _GPU, 'op': 'op', 'impl': 'Impl'}],
      })

  def test_compare_records_devices(self):
    diffs = bench_diff_lib.compare_records(
        [_record('s', 1.0, device=_TPU)], [_record('s', 1.0, device=_GPU)]
    )
    self.assertEqual(list(diffs), [_TPU, _GPU])
    for device in diffs:
      (diff,) = diffs[device]['Impl (op)']
      self.assertEqual(diff.status, 'missing')

  def test_run_info(self):
    base = bench_diff_lib.Metadata(
        git_sha='0123456789abcdef',
        git_ref='main',
        devices=(_GPU,),
        mode='forward',
        jax_version='0.7.0',
        tokamax_version='0.1.0',
    )
    change = dataclasses.replace(
        base, git_sha='fedcba9876543210', git_ref='', git_dirty=True
    )
    info = bench_diff_lib.run_info(
        base,
        change,
        [_GPU],
        target='my_op',
        command='cmd',
        repo_url='https://github.com/openxla/tokamax/',
    )
    md = bench_diff_lib.render_summary(info, {})
    for line in (
        '- Mode: `forward`',
        '- Versions: jax `0.7.0`, tokamax `0.1.0`',
        (
            '- Base: `main`'
            ' ([`0123456789ab`](https://github.com/openxla/tokamax/commit/'
            '0123456789abcdef))'
        ),
        (
            '- PR: [`fedcba987654`](https://github.com/openxla/tokamax/commit/'
            'fedcba9876543210) + uncommitted changes'
        ),
        '- Command: `cmd`',
    ):
      self.assertIn(line + '\n', md)
    self.assertNotIn('Mismatch', md)

  def test_run_info_mismatch(self):
    base = bench_diff_lib.Metadata(
        mode='forward', jax_version='0.7.0', devices=(_GPU,)
    )
    change = bench_diff_lib.Metadata(
        mode='forward_and_backward',
        git_sha='abc',
        jax_version='0.7.1',
        devices=(_TPU,),
    )
    info = bench_diff_lib.run_info(
        base, change, [_GPU], target='my_op', command='cmd'
    )
    md = bench_diff_lib.render_summary(info, {})
    for line in (
        '- Mode: `forward` → `forward_and_backward`',
        '- Versions: jax `0.7.0` → `0.7.1`',
        '- Base: unknown',
        '- PR: `abc`',
        '- ⚠️ Mismatch: base and change ran in different modes',
        '- ⚠️ Mismatch: base ran on `NVIDIA H100`, change on `TPU v6 lite`',
        '- ⚠️ Mismatch: base and change ran with different jax versions',
    ):
      self.assertIn(line + '\n', md)

  def test_compare_records_warns_on_duplicate_keys(self):
    with self.assertLogs(level='WARNING') as logs:
      diffs = bench_diff_lib.compare_records(
          [_record('dup', 10.0), _record('dup', 20.0)],
          [_record('dup', 20.0)],
      )
    self.assertIn(
        'Overwrote 1 duplicate base benchmark record(s)', '\n'.join(logs.output)
    )
    (diff,) = diffs[_GPU]['Impl (op)']
    self.assertEqual(diff.base.time_us, 20.0)


if __name__ == '__main__':
  absltest.main()
