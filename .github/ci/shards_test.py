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
"""Tests for `shards.py`: table consistency, matrix generation, and selection."""

from __future__ import annotations

import ast
import collections
from collections.abc import Collection, Iterable, Iterator, Mapping
import contextlib
import io
import os
import re
import shlex
import subprocess
import tempfile
import textwrap
import types
from typing import NoReturn
import unittest
from unittest import mock

import deps
import shards

# pylint: disable=protected-access
CATCH_ALL = shards._CATCH_ALL_SHARD
assigns_shards = shards._assigns_shards
matches = shards._matches
split_shards_table = shards._split_shards_table
# pylint: enable=protected-access


# Fake tree with base_test.py split by node ID.
FILES = (
    'pkg/base_test.py',
    'pkg/api_test.py',
    'pkg/slow_test.py',
    'pkg/test_base.py',  # matched by IGNORED_GLOBS
)
CLASSES = {'pkg/base_test.py': ['MaskTest', 'DpaTest', 'VjpTest']}


def is_noise(error: str, noise: Iterable[str]) -> bool:
  """Returns whether an error is about the fixture, not the case under test.

  Args:
    error: Error string from `check_consistency`.
    noise: Substrings that mark an error as fixture-related.

  Returns:
    True if `error` contains any of `noise`.
  """
  return any(n in error for n in noise)


def raise_on_read(path: str) -> NoReturn:
  """Stands in for class_reader where it must not be called.

  Args:
    path: File path `check_consistency` attempted to read.

  Raises:
    AssertionError: Always.
  """
  raise AssertionError(f'should not have read {path}')


def check(
    shard_map: Mapping[str, tuple[str, ...] | shards.Spec],
    files: Collection[str] = FILES,
    classes: Mapping[str, list[str]] | None = None,
    pyproject: str | None = None,
) -> list[str]:
  """Runs `check_consistency` over a fake tree, filtering fixture noise.

  Args:
    shard_map: Shard name to either a full spec or just its paths.
    files: Fake tree files, defaulting to FILES.
    classes: Mapping from file to declared test class names, or None.
    pyproject: Path to pyproject.toml to check JAX floor, or None.

  Returns:
    Filtered error strings from `check_consistency`.
  """
  spec = {
      n: dict(p) if isinstance(p, dict) else dict(paths=p)
      for n, p in shard_map.items()
  }
  ignored = matches(files, shards.IGNORED_GLOBS)
  # list() pins the return type when type-checked without .github/ci in path.
  errors = list(
      shards.check_consistency(
          spec,
          files,
          set(),
          ignored,
          class_reader=(classes or CLASSES).get,
          pyproject=pyproject,
      )
  )
  # Filter out theme and excluded-test errors provoked by fixture names.
  noise = ('EXCLUDED_TESTS', 'no theme in THEMES')
  return [e for e in errors if not is_noise(e, noise)]


class NodeIdSplitTest(unittest.TestCase):
  """Tests for splitting test files across shards by node ID."""

  FULL = {
      's1': ('pkg/base_test.py::MaskTest', 'pkg/base_test.py::DpaTest'),
      's2': ('pkg/base_test.py::VjpTest',),
      's3': ('pkg/api_test.py', 'pkg/slow_test.py'),
  }

  def test_a_complete_split_is_clean(self) -> None:
    self.assertEqual(check(self.FULL), [])

  def test_new_class_in_a_split_file_is_caught(self) -> None:
    classes = {'pkg/base_test.py': [*CLASSES['pkg/base_test.py'], 'NewTest']}
    errors = check(self.FULL, classes=classes)
    self.assertEqual(len(errors), 1, errors)
    self.assertIn('no shard names NewTest', errors[0])

  def test_renamed_class_is_caught_from_both_sides(self) -> None:
    classes = {'pkg/base_test.py': ['MaskTest', 'DpaTest', 'VjpTestRenamed']}
    errors = ' | '.join(check(self.FULL, classes=classes))
    self.assertIn('no shard names VjpTestRenamed', errors)
    self.assertIn('does not declare: VjpTest', errors)

  def test_deleted_class_is_caught(self) -> None:
    classes = {'pkg/base_test.py': ['MaskTest', 'DpaTest']}
    errors = check(self.FULL, classes=classes)
    self.assertIn('does not declare: VjpTest', ' '.join(errors))

  def test_whole_file_and_node_id_double_runs(self) -> None:
    errors = check({
        's1': ('pkg/base_test.py',),
        's2': ('pkg/base_test.py::MaskTest',),
        's3': ('pkg/api_test.py', 'pkg/slow_test.py'),
    })
    self.assertIn('claimed both whole and by node ID', ' '.join(errors))

  def test_same_node_id_in_two_shards(self) -> None:
    shard_map = dict(self.FULL)
    shard_map['s2'] = ('pkg/base_test.py::VjpTest', 'pkg/base_test.py::DpaTest')
    self.assertIn('claimed more than once', ' '.join(check(shard_map)))

  def test_same_file_in_two_shards(self) -> None:
    errors = check({
        's1': ('pkg/api_test.py',),
        's2': ('pkg/api_test.py',),
        's3': ('pkg/base_test.py', 'pkg/slow_test.py'),
    })
    self.assertIn('run by more than one shard', ' '.join(errors))

  def test_unsplit_file_never_reads_source(self) -> None:
    shards.check_consistency(
        {
            's': dict(
                paths=(
                    'pkg/api_test.py',
                    'pkg/base_test.py',
                    'pkg/slow_test.py',
                )
            )
        },
        FILES,
        set(),
        matches(FILES, shards.IGNORED_GLOBS),
        class_reader=raise_on_read,
    )


class ShardTableTest(unittest.TestCase):
  """Tests for shard table validation and matrix entry generation."""

  def test_new_test_file_lands_in_the_catch_all(self) -> None:
    table = {
        's1': dict(paths=('pkg/api_test.py',)),
        CATCH_ALL: dict(paths=None),
    }
    with mock.patch.dict(shards.SHARDS, table, clear=True):
      resolved, catch_all, _, _ = shards.resolve_shards(
          [*FILES, 'pkg/brand_new_test.py']
      )
    self.assertIn('pkg/brand_new_test.py', catch_all)
    self.assertIn(CATCH_ALL, resolved)

  def test_empty_catch_all_is_dropped_not_emitted(self) -> None:
    # An empty catch-all is omitted so pytest is not called without paths.
    table = {'s1': dict(paths=FILES[:3]), CATCH_ALL: dict(paths=None)}
    with mock.patch.dict(shards.SHARDS, table, clear=True):
      resolved, catch_all, _, _ = shards.resolve_shards(FILES)
    self.assertEqual(catch_all, [])
    self.assertNotIn(CATCH_ALL, resolved)

  def test_directory_target_is_rejected(self) -> None:
    errors = check({'s1': ('pkg/',), 's2': FILES[:3]})
    self.assertIn('not test files: pkg/', ' '.join(errors))

  def test_selection_flag_in_paths_is_rejected(self) -> None:
    errors = check({
        's1': ('pkg/api_test.py', '-k', 'foo'),
        's2': ('pkg/base_test.py', 'pkg/slow_test.py'),
    })
    self.assertIn('passes flags in paths', ' '.join(errors))

  def test_renamed_target_fails_loudly(self) -> None:
    errors = ' '.join(check({'s1': ('pkg/gone_test.py',), 's2': FILES[:3]}))
    self.assertIn('not test files: pkg/gone_test.py', errors)
    self.assertIn('collects no test files', errors)

  def test_unclaimed_file_is_reported(self) -> None:
    errors = check({'s1': ('pkg/api_test.py',)})
    self.assertIn('test files no shard runs', ' '.join(errors))

  def test_leftover_devices_key_is_rejected(self) -> None:
    # Routing comes from ops_list.py, so a stale devices key must fail.
    errors = check({'s1': dict(paths=FILES[:3], devices=('tpu',))})
    self.assertIn('has a `devices` key', ' '.join(errors))

  def _jobs_on_latest_jax(
      self, table: Mapping[str, shards.Spec]
  ) -> list[shards.MatrixEntry]:
    return [
        c
        for c in shards.build_matrix(table)
        if c['jax_pin'] == shards.latest_jax()
    ]

  def test_matrix_is_one_job_per_shard_and_runner(self) -> None:
    table = {'s1': dict(paths=FILES[:2]), 's2': dict(paths=FILES[2:3])}
    combos = self._jobs_on_latest_jax(table)
    self.assertEqual(len(combos), 2 * len(shards.RUNNERS))
    self.assertTrue(all(c['test_paths'] for c in combos))

  def test_matrix_covers_every_runner_once_per_shard(self) -> None:
    combos = self._jobs_on_latest_jax({'s1': dict(paths=FILES[:2])})
    self.assertCountEqual([c['runner'] for c in combos], list(shards.RUNNERS))
    self.assertCountEqual(
        [c['device'] for c in combos],
        [device for device, _ in shards.RUNNERS.values()],
    )


class DeclaredTestClassesTest(unittest.TestCase):
  """Tests for AST-based discovery of test classes in a file."""

  def classes(self, source: str) -> list[str]:
    """Returns declared test classes found in dedented source.

    Args:
      source: Python source code string to dedent and write out.

    Returns:
      Test class names found by `declared_test_classes`.
    """
    with tempfile.NamedTemporaryFile(
        'w', suffix='_test.py', delete=False, encoding='utf-8'
    ) as f:
      f.write(textwrap.dedent(source))
      path = f.name
    self.addCleanup(os.unlink, path)
    return shards.declared_test_classes(path)

  def test_plain_and_prefixed_classes(self) -> None:
    self.assertEqual(
        self.classes("""
            class MaskTest(absltest.TestCase): pass
            class TestSomething: pass
            class Bare: pass
        """),
        ['MaskTest', 'TestSomething', 'Bare'],
    )

  def test_private_helper_is_exempt(self) -> None:
    self.assertEqual(self.classes('class _Helper: pass\n'), [])

  def test_private_test_case_is_not_exempt(self) -> None:
    # pytest collects TestCase subclasses regardless of leading underscores.
    self.assertEqual(
        self.classes("""
            class _Sneaky(parameterized.TestCase): pass
            class _AlsoSneaky(test_base.AttentionTestBase): pass
        """),
        ['_Sneaky', '_AlsoSneaky'],
    )

  def test_class_under_a_backend_guard_counts(self) -> None:
    self.assertEqual(
        self.classes("""
            if backend == 'tpu':
              class TpuTest(absltest.TestCase): pass
            else:
              class FallbackTest(absltest.TestCase): pass
        """),
        ['TpuTest', 'FallbackTest'],
    )

  def test_class_in_a_function_does_not_count(self) -> None:
    self.assertEqual(
        self.classes("""
            def f():
              class LocalTest(absltest.TestCase): pass
        """),
        [],
    )


class ThemeTest(unittest.TestCase):
  """Tests for shard theme extraction and ordering."""

  def test_theme_is_the_prefix(self) -> None:
    self.assertEqual(shards.shard_theme('attention-base-vjp')[1], 'attention')
    self.assertEqual(shards.shard_theme('ragged-dot-misc')[1], 'ragged-dot')

  def test_a_theme_can_be_a_whole_name(self) -> None:
    self.assertEqual(shards.shard_theme('catch-all')[1], 'catch-all')

  def test_prefix_must_end_at_a_hyphen(self) -> None:
    self.assertIsNone(shards.shard_theme('opsomething'))

  def test_untethered_name_is_an_error(self) -> None:
    errors = check({'s1': FILES[:3]})
    joined = ' '.join(
        shards.check_consistency(
            {'s1': dict(paths=FILES[:3])},
            FILES,
            set(),
            matches(FILES, shards.IGNORED_GLOBS),
            class_reader=CLASSES.get,
        )
    )
    self.assertNotIn('no theme', ' '.join(errors))
    self.assertIn('no theme in THEMES: s1', joined)

  def test_order_is_longest_first_across_themes(self) -> None:
    table = {
        'core-utils': dict(paths=(), minutes=2),
        'attention-slow': dict(paths=(), minutes=30),
        'attention-unmeasured': dict(paths=()),
        'attention-fast': dict(paths=(), minutes=1),
    }
    self.assertEqual(
        [n for n, _ in sorted(table.items(), key=shards.shard_order)],
        # Unmeasured shards sort by UNMEASURED_MINUTES.
        [
            'attention-slow',
            'attention-unmeasured',
            'core-utils',
            'attention-fast',
        ],
    )

  def test_unmeasured_sorts_as_unmeasured_minutes(self) -> None:
    table = {
        'core-longer': dict(paths=(), minutes=shards.UNMEASURED_MINUTES + 1),
        'core-same': dict(paths=(), minutes=shards.UNMEASURED_MINUTES),
        'core-shorter': dict(paths=(), minutes=shards.UNMEASURED_MINUTES - 1),
        'core-unmeasured': dict(paths=()),
    }
    self.assertEqual(
        [n for n, _ in sorted(table.items(), key=shards.shard_order)],
        # A tie with a measured shard falls through to theme, then name.
        ['core-longer', 'core-same', 'core-unmeasured', 'core-shorter'],
    )

  def test_theme_breaks_ties_between_equal_length_shards(self) -> None:
    table = {
        'gmm-a': dict(paths=(), minutes=5),
        'splash-b': dict(paths=(), minutes=5),
    }
    self.assertEqual(
        [n for n, _ in sorted(table.items(), key=shards.shard_order)],
        ['splash-b', 'gmm-a'],  # splash precedes gmm in THEMES
    )

  def test_catch_all_always_sorts_first(self) -> None:
    table = {
        'core-utils': dict(paths=(), minutes=2),
        'attention-slow': dict(paths=(), minutes=30),
        'catch-all': dict(paths=(), minutes=100),
    }
    self.assertEqual(
        [n for n, _ in sorted(table.items(), key=shards.shard_order)],
        ['catch-all', 'attention-slow', 'core-utils'],
    )
    # catch-all still sorts first even if another shard has more minutes
    table_other = {
        'attention-longest': dict(paths=(), minutes=200),
        'catch-all': dict(paths=(), minutes=100),
    }
    self.assertEqual(
        [n for n, _ in sorted(table_other.items(), key=shards.shard_order)],
        ['catch-all', 'attention-longest'],
    )

  def test_every_real_shard_has_a_theme(self) -> None:
    strays = [n for n in shards.SHARDS if shards.shard_theme(n) is None]
    self.assertEqual(strays, [])


class JaxFloorTest(unittest.TestCase):

  def _jax_floor(self, body: str) -> str:
    with tempfile.NamedTemporaryFile(
        'w', suffix='.toml', delete=False, encoding='utf-8'
    ) as f:
      f.write(textwrap.dedent(body))
      path = f.name
    self.addCleanup(os.unlink, path)
    return shards.jax_floor(path)

  def test_disagreeing_floors_raise(self) -> None:
    with self.assertRaisesRegex(ValueError, 'more than one JAX floor'):
      self._jax_floor("""
          [project]
          dependencies = ["jax>=0.11.1"]
          [project.optional-dependencies]
          tpu = ["jax[tpu]>=0.11.0"]
      """)

  def test_no_jax_requirement_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, 'no .jax>=. requirement'):
      self._jax_floor("""
          [project]
          dependencies = ["numpy>=2.1"]
      """)

  def test_floor_extracted_from_dependencies_and_extras(self) -> None:
    floor = self._jax_floor("""
        [project]
        dependencies = [
            "jax>=0.11.0",
            "jaxlib>=0.11.0",
            "jaxtyping>=0.3",
        ]
        [project.optional-dependencies]
        tpu = ["jax[tpu]>=0.11.0"]
        cuda = ["jax[cuda13]>=0.11.0"]
    """)
    self.assertEqual(floor, '0.11.0')

  def test_unrelated_packages_with_jax_name_not_matched(self) -> None:
    floor = self._jax_floor("""
        [project]
        dependencies = [
            "jax>=0.11.0",
            "cuequivariance-jax>=0.10.0",
        ]
    """)
    self.assertEqual(floor, '0.11.0')


class JaxVersionTest(unittest.TestCase):

  def test_version_sorting_is_numerical(self) -> None:
    versions = ('0.11.2', '0.11.10', '0.12.0', '0.11.0')
    with mock.patch.object(shards, 'JAX_VERSIONS', versions):
      self.assertEqual(
          shards.sorted_jax_versions(),
          ('0.12.0', '0.11.10', '0.11.2', '0.11.0'),
      )
      self.assertEqual(shards.latest_jax(), '0.12.0')
      self.assertEqual(shards.older_jaxs(), ('0.11.10', '0.11.2', '0.11.0'))
      self.assertEqual(shards.oldest_jax(), '0.11.0')

  def test_bench_jax_pin_matches_latest_jax(self) -> None:
    pyproject_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 'pyproject.toml'
    )
    with open(pyproject_path, 'rb') as f:
      bench_deps = shards.tomllib.load(f)['project']['optional-dependencies'][
          'bench'
      ]
    self.assertIn(
        f'jax=={shards.latest_jax()}',
        bench_deps,
        msg=(
            '[project.optional-dependencies].bench in pyproject.toml is out of'
            ' sync with JAX_VERSIONS in shards.py. Update `jax==...` under'
            ' `bench` in pyproject.toml to match `shards.latest_jax()`.'
        ),
    )


class CompatMatrixTest(unittest.TestCase):

  def resolved(self) -> shards.ShardMap:
    resolved, *_ = shards.resolve_shards()
    return resolved

  def test_primary_jobs_are_on_the_latest_jax_only(self) -> None:
    pins = {e['jax_pin'] for e in shards.build_matrix(self.resolved())}
    self.assertEqual(pins, {shards.latest_jax()})

  def test_every_older_version_runs_every_bin_on_every_compat_runner(
      self,
  ) -> None:
    resolved = self.resolved()
    jobs = shards.build_compat_matrix(resolved)
    expected = []
    for runner in shards.COMPAT_RUNNERS:
      bins = shards.compat_bins(
          resolved, platforms={shards.RUNNER_PLATFORMS[runner]}
      )
      for version in shards.older_jaxs():
        for i in range(1, len(bins) + 1):
          expected.append((runner, version, f'compat-{i}'))
    self.assertCountEqual(
        [(j['runner'], j['jax_pin'], j['shard_name']) for j in jobs], expected
    )

  def test_every_shard_is_in_exactly_one_bin(self) -> None:
    resolved = self.resolved()
    all_binned = sum(
        shards.compat_bins(resolved, platforms={'gpu', 'tpu'}), []
    )
    self.assertCountEqual(all_binned, list(resolved))

    compat_platforms = {
        shards.RUNNER_PLATFORMS[r] for r in shards.COMPAT_RUNNERS
    }
    eligible = shards._eligible_shard_platforms(resolved, None)
    expected_compat = [
        name for name, plats in eligible.items() if plats & compat_platforms
    ]
    binned = sum(shards.compat_bins(resolved), [])
    self.assertCountEqual(binned, expected_compat)

  def test_a_bin_runs_all_of_its_shards_paths(self) -> None:
    resolved = self.resolved()
    for job in shards.build_compat_matrix(resolved):
      expected = [
          p for n in job['shards'].split() for p in resolved[n]['paths']
      ]
      self.assertEqual(shlex.split(job['test_paths']), expected)

  def test_job_names_are_unique(self) -> None:
    resolved = self.resolved()
    jobs = [
        (prefix, e['runner_short'], e['shard_name'])
        for prefix, matrix in (
            ('shard-tests', shards.build_matrix(resolved)),
            ('compat-tests', shards.build_compat_matrix(resolved)),
        )
        for e in matrix
    ]
    duplicates = [
        job for job, count in collections.Counter(jobs).items() if count > 1
    ]
    self.assertEqual(duplicates, [])

  def test_every_job_preserves_runner_device(self) -> None:
    resolved = self.resolved()
    for entry in [
        *shards.build_matrix(resolved),
        *shards.build_compat_matrix(resolved),
    ]:
      expected_device = shards.RUNNERS[entry['runner']][0]
      self.assertEqual(entry['device'], expected_device)

  def test_total_matrix_job_count(self) -> None:
    resolved = self.resolved()
    eligible = shards._eligible_shard_platforms(resolved, None)
    expected_primary = 0
    for runner in shards.RUNNERS:
      platform = shards.RUNNER_PLATFORMS[runner]
      expected_primary += sum(
          platform in plats for plats in eligible.values()
      )
    self.assertEqual(len(shards.build_matrix(resolved)), expected_primary)
    self.assertLess(expected_primary, len(resolved) * len(shards.RUNNERS))
    expected_compat = sum(
        len(
            shards.compat_bins(
                resolved, platforms={shards.RUNNER_PLATFORMS[runner]}
            )
        )
        for runner in shards.COMPAT_RUNNERS
    ) * len(shards.older_jaxs())
    self.assertEqual(len(shards.build_compat_matrix(resolved)), expected_compat)

  def test_matrix_with_only_filters_all_versions(self) -> None:
    resolved = self.resolved()
    only = {'core-api'}
    jobs = shards.build_matrix(resolved, only=only)
    self.assertTrue(all(j['shard_name'] == 'core-api' for j in jobs))
    self.assertEqual(len(jobs), len(shards.RUNNERS))
    compat = shards.build_compat_matrix(resolved, only=only)
    self.assertTrue(all(j['shards'] == 'core-api' for j in compat))
    self.assertEqual(
        len(compat), len(shards.older_jaxs()) * len(shards.COMPAT_RUNNERS)
    )


class CompatBinTest(unittest.TestCase):
  """Tests for packing shards into compatibility bins."""

  def bins(self, **sizes: float | None) -> list[list[str]]:
    table = {
        name: (
            dict(paths=(f'tokamax/{name}_test.py',))
            | ({} if minutes is None else dict(minutes=minutes))
        )
        for name, minutes in sizes.items()
    }
    return shards.compat_bins(table)

  def test_small_shards_share_a_bin(self) -> None:
    with mock.patch.object(shards, 'COMPAT_BIN_MINUTES', 20):
      self.assertEqual(self.bins(a=5, b=5, c=5), [['a', 'b', 'c']])

  def test_no_bin_exceeds_the_budget_unless_one_shard_does(self) -> None:
    with mock.patch.object(shards, 'COMPAT_BIN_MINUTES', 20):
      bins = self.bins(big=45, a=12, b=9, c=8, d=7, e=3)
    self.assertEqual(bins[0], ['big'])
    sizes = dict(big=45, a=12, b=9, c=8, d=7, e=3)
    for names in bins[1:]:
      self.assertLessEqual(sum(sizes[n] for n in names), 20)

  def test_an_unmeasured_shard_runs_alone(self) -> None:
    # Unmeasured shards run alone to prevent unknown runtime overruns.
    with mock.patch.object(shards, 'COMPAT_BIN_MINUTES', 20):
      bins = self.bins(unknown=None, a=1, b=1)
    self.assertIn(['unknown'], bins)

  def test_compat_minutes_wins_over_minutes(self) -> None:
    table = {
        'slow': dict(
            paths=('tokamax/slow_test.py',), minutes=40, compat_minutes=2
        ),
        'fast': dict(paths=('tokamax/fast_test.py',), minutes=3),
    }
    with mock.patch.object(shards, 'COMPAT_BIN_MINUTES', 20):
      self.assertEqual(shards.compat_bins(table), [['fast', 'slow']])

  def test_fullest_bin_comes_first(self) -> None:
    with mock.patch.object(shards, 'COMPAT_BIN_MINUTES', 20):
      bins = self.bins(a=4, b=18, c=19)
    self.assertEqual(bins[0], ['c'])

  def test_bad_compat_minutes_is_rejected(self) -> None:
    errors = check({'s1': dict(paths=FILES, compat_minutes=0)})
    self.assertIn('compat_minutes=0', ' '.join(errors))


class JaxConsistencyTest(unittest.TestCase):

  def test_support_floor_mismatch_is_caught(self) -> None:
    with tempfile.NamedTemporaryFile(
        'w', suffix='.toml', delete=False, encoding='utf-8'
    ) as f:
      f.write(textwrap.dedent("""
          [project]
          dependencies = ["jax>=0.11.1"]
      """))
      path = f.name
    self.addCleanup(os.unlink, path)

    with mock.patch.object(shards, 'JAX_VERSIONS', ('0.11.1', '0.11.0')):
      errors = check(
          {'s1': ('pkg/api_test.py',)},
          files=('pkg/api_test.py',),
          pyproject=path,
      )
      self.assertTrue(
          any(
              'the JAX lower bound and the oldest JAX version the CI tests'
              ' against have to be the same.'
              in e
              for e in errors
          )
      )

  def test_not_equal_to_two_jax_versions_is_caught(self) -> None:
    with mock.patch.object(shards, 'JAX_VERSIONS', ('0.11.0',)):
      errors = check({'s1': ('pkg/api_test.py',)}, files=('pkg/api_test.py',))
      self.assertTrue(
          any(
              'tokamax supports 2 latest JAX versions for backward'
              ' compatibility.'
              in e
              for e in errors
          )
      )

  def test_duplicated_jax_version_is_caught(self) -> None:
    with mock.patch.object(shards, 'JAX_VERSIONS', ('0.11.0', '0.11.0')):
      errors = check({'s1': ('pkg/api_test.py',)}, files=('pkg/api_test.py',))
      self.assertTrue(any('Duplicated JAX version found' in e for e in errors))

  def test_invalid_jax_version_format_is_caught(self) -> None:
    with mock.patch.object(
        shards, 'JAX_VERSIONS', ('0.11.1', 'invalid-version')
    ):
      errors = check({'s1': ('pkg/api_test.py',)}, files=('pkg/api_test.py',))
      self.assertTrue(
          any('Invalid JAX version found in JAX_VERSIONS' in e for e in errors)
      )

  def test_unknown_compat_runner_is_caught(self) -> None:
    with mock.patch.object(shards, 'COMPAT_RUNNERS', ('non-existent-runner',)):
      errors = check({'s1': ('pkg/api_test.py',)}, files=('pkg/api_test.py',))
      self.assertTrue(
          any(
              "COMPAT_RUNNERS 'non-existent-runner' is not in RUNNERS" in e
              for e in errors
          )
      )


class RealRepositoryTest(unittest.TestCase):
  """Tests validating the repository's actual SHARDS table."""

  def test_check_passes(self) -> None:
    files = shards.all_test_files()
    resolved, _, excluded, ignored = shards.resolve_shards(files)
    self.assertEqual(
        shards.check_consistency(resolved, files, excluded, ignored), []
    )

  def test_a_new_test_file_needs_no_edit_to_run(self) -> None:
    # Catch-all receives new test files so adding a test does not break CI.
    files = [*shards.all_test_files(), 'tokamax/_src/ops/new_thing_test.py']
    resolved, catch_all, excluded, ignored = shards.resolve_shards(files)
    self.assertIn('tokamax/_src/ops/new_thing_test.py', catch_all)
    self.assertEqual(
        shards.check_consistency(resolved, files, excluded, ignored), []
    )

  def test_every_matrix_entry_has_paths(self) -> None:
    resolved, *_ = shards.resolve_shards()
    for combo in [
        *shards.build_matrix(resolved),
        *shards.build_compat_matrix(resolved),
    ]:
      self.assertTrue(combo['test_paths'], combo)

  def test_whole_matrix_fits_githubs_job_limit(self) -> None:
    # GitHub Actions limits matrix jobs to 256.
    resolved, *_ = shards.resolve_shards()
    self.assertLessEqual(len(shards.build_matrix(resolved)), 256)
    self.assertLessEqual(len(shards.build_compat_matrix(resolved)), 256)


class SelectionTest(unittest.TestCase):
  """Tests for narrowing the matrix to shards affected by changed files."""

  def _changed(self, *paths: str) -> str:
    """Writes a NUL-separated change list and returns its path."""
    handle, name = tempfile.mkstemp()
    with os.fdopen(handle, 'w') as f:
      f.write(''.join(f'{p}\0' for p in paths))
    self.addCleanup(os.unlink, name)
    return name

  def test_no_list_runs_everything(self) -> None:
    resolved, *_ = shards.resolve_shards()
    only, reason = shards.select(resolved, shards.all_test_files(), None)
    self.assertIsNone(only)
    self.assertIn('every shard runs', reason)

  def test_empty_list_runs_everything(self) -> None:
    # An empty diff fails open to running all shards.
    resolved, *_ = shards.resolve_shards()
    only, reason = shards.select(
        resolved, shards.all_test_files(), self._changed()
    )
    self.assertIsNone(only)
    self.assertIn('empty', reason)

  def test_a_change_no_shard_owns_runs_everything(self) -> None:
    # Configuration changes outside shard ownership trigger a full run.
    resolved, *_ = shards.resolve_shards()
    files = shards.all_test_files()
    for path in ('tokamax/conftest.py', 'pyproject.toml'):
      with self.subTest(path=path):
        only, _ = shards.select(resolved, files, self._changed(path))
        self.assertIsNone(only)

  def test_documentation_selects_nothing(self) -> None:
    resolved, *_ = shards.resolve_shards()
    for path in ('README.md', 'docs/tokamax_ops.ipynb'):
      with self.subTest(path=path):
        only, _ = shards.select(
            resolved, shards.all_test_files(), self._changed(path)
        )
        self.assertEqual(only, set())

  def test_a_test_file_selects_its_own_shard(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    target = 'tokamax/_src/ops/attention/base_test.py'
    self.assertIn(target, files)
    only, _ = shards.select(resolved, files, self._changed(target))
    self.assertTrue(only)
    for name in only:
      self.assertIn(name, resolved)
    owning = {
        n
        for n, s in resolved.items()
        if target in shards.collected_by(s['paths'], files)
    }
    self.assertEqual(only & owning, owning)

  def test_selection_covers_every_affected_file(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    affected, reason = deps.affected_tests(['tokamax/_src/config.py'])
    self.assertIsNone(reason)
    only = shards.shards_for_tests(resolved, files, affected)
    ran = set()
    for name in only:
      ran |= shards.collected_by(resolved[name]['paths'], files)
    # Exclude non-collected helper files matching IGNORED_GLOBS and tests
    # excluded by design in EXCLUDED_TESTS.
    deliberate = shards.IGNORED_GLOBS + shards.EXCLUDED_TESTS
    self.assertEqual(affected - ran - matches(affected, deliberate), set())

  def test_an_unclaimed_affected_file_forces_a_full_run(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    stripped = {n: dict(s) for n, s in resolved.items()}
    victim = 'tokamax/_src/ops/attention/base_test.py'
    for spec in stripped.values():
      spec['paths'] = tuple(
          p for p in spec['paths'] if shards.split_node_id(p)[0] != victim
      )
    only, reason = shards.select(stripped, files, self._changed(victim))
    self.assertIsNone(only)
    self.assertIn('no shard', reason)

  def test_ignored_files_do_not_force_a_full_run(self) -> None:
    # Ignored files matching IGNORED_GLOBS do not count as unclaimed tests.
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    self.assertEqual(
        shards.unclaimed_tests(
            resolved, files, {'tokamax/_src/ops/attention/test_base.py'}
        ),
        set(),
    )

  def _without(self, resolved: shards.ShardMap, victim: str) -> shards.ShardMap:
    """Returns the shard table with `victim` removed from all paths."""
    stripped = {}
    for name, spec in resolved.items():
      stripped[name] = dict(spec)
      stripped[name]['paths'] = tuple(
          p for p in spec['paths'] if shards.split_node_id(p)[0] != victim
      )
    return stripped

  def test_excluded_files_do_not_force_a_full_run(self) -> None:
    files = shards.all_test_files()
    victim = files[0]
    stripped = self._without(shards.resolve_shards(files)[0], victim)
    self.assertEqual(
        shards.unclaimed_tests(stripped, files, {victim}), {victim}
    )
    with mock.patch.object(shards, 'EXCLUDED_TESTS', (victim,)):
      self.assertEqual(shards.resolve_shards(files)[2], {victim})
      self.assertEqual(shards.unclaimed_tests(stripped, files, {victim}), set())

  def test_an_excluded_file_is_labelled_in_the_explanation(self) -> None:
    files = shards.all_test_files()
    victim = files[0]
    changed = self._changed(victim)
    stripped = self._without(shards.resolve_shards(files)[0], victim)
    with mock.patch.object(shards, 'EXCLUDED_TESTS', (victim,)):
      out = '\n'.join(shards.explain(stripped, files, changed))
    self.assertIn('in EXCLUDED_TESTS, selects nothing', out)
    self.assertNotIn('NO SHARD', out)

  def test_matrix_narrows_to_the_named_shards(self) -> None:
    resolved, *_ = shards.resolve_shards()
    picked = ['core-api', 'core-utils']
    combos = shards.build_matrix(resolved, only=picked)
    self.assertEqual({c['shard_name'] for c in combos}, set(picked))
    self.assertEqual(len(combos), len(picked) * len(shards.RUNNERS))
    binned = {
        name
        for names in shards.compat_bins(resolved, only=picked)
        for name in names
    }
    self.assertEqual(binned, set(picked))

  def test_matrix_with_no_shards_is_empty_not_everything(self) -> None:
    resolved, *_ = shards.resolve_shards()
    self.assertEqual(shards.build_matrix(resolved, only=set()), [])
    self.assertNotEqual(shards.build_matrix(resolved, only=None), [])
    self.assertEqual(shards.build_compat_matrix(resolved, only=set()), [])
    self.assertNotEqual(shards.build_compat_matrix(resolved, only=None), [])

  def test_reading_a_change_list_drops_the_trailing_empty(self) -> None:
    self.assertEqual(
        shards.read_changed(self._changed('a.py', 'b.py')), ['a.py', 'b.py']
    )


class ExplainTest(unittest.TestCase):
  """Tests for explaining why shards were selected."""

  def _changed(self, *paths: str) -> str:
    handle, name = tempfile.mkstemp()
    with os.fdopen(handle, 'w') as f:
      f.write(''.join(f'{p}\0' for p in paths))
    self.addCleanup(os.unlink, name)
    return name

  def test_a_node_id_split_file_says_what_each_shard_runs(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    target = 'tokamax/_src/ops/attention/base_test.py'
    body = '\n'.join(shards.explain(resolved, files, self._changed(target)))

    split = [ln for ln in body.splitlines() if '[runs ::' in ln]
    self.assertEqual(len(split), 2, body)
    self.assertTrue(
        any('::DotProductAttentionWithExplicitVjpTest' in l for l in split)
    )
    self.assertTrue(any('::MaskTest' in l for l in split))
    for line in body.splitlines():
      if 'tokamax_test.py' in line:
        self.assertNotIn('[runs ::', line)

  def test_the_shard_clock_is_reported_next_to_the_file_count(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    target = 'tokamax/_src/ops/attention/base_test.py'
    body = '\n'.join(shards.explain(resolved, files, self._changed(target)))
    minutes = resolved['attention-base-vjp']['minutes']
    header = f'  {"attention-base-vjp":32s} {f"{minutes}m":>4}'
    self.assertIn(header, body)

  def test_names_every_selected_shard_and_no_other(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    target = 'tokamax/_src/ops/attention/base_test.py'
    body = '\n'.join(shards.explain(resolved, files, self._changed(target)))

    affected, _ = deps.affected_tests([target])
    picked = shards.shards_for_tests(resolved, files, affected)
    self.assertTrue(picked)
    self.assertNotEqual(picked, set(resolved))
    for name in picked:
      self.assertIn(f'  {name:32s} ', body)
    for name in set(resolved) - picked:
      self.assertNotIn(f'  {name:32s} ', body)
    self.assertIn(f'      {target}', body)

  def test_separates_the_edited_tests_from_the_fallout(self) -> None:
    source = 'tokamax/_src/ops/attention/base.py'
    test = 'tokamax/_src/ops/attention/base_test.py'
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    changed = self._changed(source, test)
    body = '\n'.join(shards.explain(resolved, files, changed))

    self.assertIn(f'      edited  {test}', body)
    self.assertNotIn(f'      import  {test}', body)
    self.assertIn(f'      {source}', body)
    self.assertIn('2 changed file(s), 1 of them a test file:', body)
    self.assertIn('      import  ', body)

  def test_a_never_collected_file_is_labelled_not_orphaned(self) -> None:
    files = shards.all_test_files()
    resolved, *_ = shards.resolve_shards(files)
    body = '\n'.join(
        shards.explain(
            resolved,
            files,
            self._changed('tokamax/_src/ops/attention/test_base.py'),
        )
    )
    self.assertIn('never collected, selects nothing', body)
    self.assertNotIn('NO SHARD', body)

  def test_an_empty_change_list_says_every_shard_runs(self) -> None:
    resolved, *_ = shards.resolve_shards()
    self.assertEqual(
        shards.explain(resolved, shards.all_test_files(), self._changed()),
        ['changed-file list is empty: every shard runs'],
    )


def _find_resplit(table: shards.ShardMap) -> tuple[str, str, str] | None:
  """Finds `(src, node_id, dst)` for a file split by node ID across shards."""
  split = collections.defaultdict(list)
  for name, spec in sorted(table.items()):
    if name == CATCH_ALL:
      continue
    for path in spec['paths']:
      file, selector = shards.split_node_id(path)
      if selector is not None:
        split[file].append((name, path))
  for entries in split.values():
    names = sorted({n for n, _ in entries})
    for src in names:
      held = [p for n, p in entries if n == src]
      dst = next((n for n in names if n != src), None)
      if dst is not None and len(held) > 1 and len(table[src]['paths']) > 1:
        return src, held[0], dst
  return None


class TableDiffTest(unittest.TestCase):
  """Tests for shard selection when `shards.py` itself is modified.

  Tests synthesize edits against the live table without invoking git.
  """

  # Synthetic test file that falls into the catch-all.
  UNCLAIMED = 'tokamax/_src/zz_unclaimed_test.py'

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    with open(shards.__file__, encoding='utf-8') as f:
      cls.base = f.read()
    cls.files = shards.all_test_files()
    cls.resolved = shards.resolve_shards(cls.files)[0]
    cls.table = split_shards_table(cls.base)[1]
    # Files excluding live catch-all contents.
    caught = set(cls.resolved.get(CATCH_ALL, {}).get('paths', ()))
    cls.claimed = [f for f in cls.files if f not in caught]

    files = set(cls.files)
    # Shards whose paths are all whole test files without node-ID splits.
    plain = sorted(
        name
        for name, spec in cls.table.items()
        if name != CATCH_ALL
        and all('::' not in p and p in files for p in spec['paths'])
    )
    sources = [n for n in plain if len(cls.table[n]['paths']) > 1]
    if not sources or len(plain) < 3:
      raise AssertionError('SHARDS needs three whole-file shards, one with 2+')
    cls.move_from = sources[0]
    cls.move_to = next(n for n in plain if n != cls.move_from)
    cls.moved = cls.table[cls.move_from]['paths'][-1]
    cls.other = next(n for n in plain if n not in (cls.move_from, cls.move_to))
    cls.resplit = _find_resplit(cls.table)

  def entries(self, source: str) -> dict[str, tuple[int, int]]:
    """Returns each shard's `[first, last)` line span in `source`."""
    tree = ast.parse(source)
    (statement,) = [node for node in tree.body if assigns_shards(node)]
    assert isinstance(statement.value, ast.Dict)
    return {
        ast.literal_eval(key): (key.lineno - 1, value.end_lineno)
        for key, value in zip(
            statement.value.keys, statement.value.values, strict=True
        )
    }

  def replace(
      self, name: str, entry: str | None, source: str | None = None
  ) -> str:
    """Returns `source` with shard `name`'s entry replaced, or dropped."""
    source = self.base if source is None else source
    first, last = self.entries(source)[name]
    lines = source.splitlines(keepends=True)
    lines[first:last] = [] if entry is None else [f'    {entry},\n']
    return ''.join(lines)

  def respec(
      self,
      name: str,
      source: str | None = None,
      rename: str | None = None,
      **changes: object,
  ) -> str:
    """Returns `source` with shard `name`'s spec updated by `changes`."""
    source = self.base if source is None else source
    spec = {**split_shards_table(source)[1][name], **changes}
    keywords = ', '.join(f'{k}={v!r}' for k, v in spec.items())
    return self.replace(name, f'{rename or name!r}: Spec({keywords})', source)

  def move(self, source: str | None = None) -> str:
    """Returns `source` with `moved` taken from `move_from` to `move_to`."""
    source = self.base if source is None else source
    table = split_shards_table(source)[1]
    head = self.respec(
        self.move_from,
        source,
        paths=tuple(
            p for p in table[self.move_from]['paths'] if p != self.moved
        ),
    )
    return self.respec(
        self.move_to,
        head,
        paths=(*table[self.move_to]['paths'], self.moved),
    )

  def edit(self, *pairs: tuple[str, str], source: str | None = None) -> str:
    """Returns the file with each `(old, new)` replaced, each exactly once."""
    head = self.base if source is None else source
    for old, new in pairs:
      self.assertEqual(head.count(old), 1, old)
      head = head.replace(old, new)
    return head

  def diff(
      self,
      head: str,
      base: str | None = None,
      files: Collection[str] | None = None,
      class_reader: shards.Callable[[str], list[str]] = (
          shards.declared_test_classes
      ),
  ) -> tuple[set[str] | None, str]:
    """Runs `shards_from_table_diff` against `self.files` and `self.base`."""
    return shards.shards_from_table_diff(
        self.files if files is None else files,
        self.base if base is None else base,
        head,
        class_reader=class_reader,
    )

  def _changed(self, *paths: str) -> str:
    handle, name = tempfile.mkstemp()
    with os.fdopen(handle, 'w') as f:
      f.write(''.join(f'{p}\0' for p in paths))
    self.addCleanup(os.unlink, name)
    return name

  @contextlib.contextmanager
  def versions(self, head: str, base: str | None = None) -> Iterator[None]:
    """Patches the readers `select` and `explain` go through."""
    with (
        mock.patch.object(
            shards,
            'read_base_shards',
            autospec=True,
            spec_set=True,
            return_value=self.base if base is None else base,
        ),
        mock.patch.object(
            shards,
            'read_head_shards',
            autospec=True,
            spec_set=True,
            return_value=head,
        ),
    ):
      yield

  def test_respec_round_trips(self) -> None:
    head = self.respec(self.other)
    self.assertNotEqual(head, self.base)
    self.assertEqual(split_shards_table(head), split_shards_table(self.base))

  def test_entries_accepts_an_unannotated_shards_assignment(self) -> None:
    plain = self.edit(('SHARDS: ShardMap = {', 'SHARDS = {'))
    self.assertEqual(
        split_shards_table(plain)[1], split_shards_table(self.base)[1]
    )
    self.assertEqual(set(self.entries(plain)), set(self.table))

  def test_find_resplit_skips_single_shard_node_ids(self) -> None:
    # Files split within a single shard should not trigger resplit detection.
    only_one = {
        'a': {'paths': ('pkg/t_test.py::A', 'pkg/t_test.py::B')},
        CATCH_ALL: {'paths': None},
    }
    self.assertIsNone(_find_resplit(only_one))

  def test_no_edit_selects_nothing(self) -> None:
    names, reason = self.diff(self.base)
    self.assertEqual(names, set())
    self.assertIn('table-only change; 0 of', reason)

  def test_a_minutes_only_edit_selects_nothing(self) -> None:
    spec = self.table[self.other]
    head = self.respec(
        self.other,
        minutes=spec.get('minutes', 1) + 1,
        compat_minutes=spec.get('compat_minutes', 1) + 1,
    )
    self.assertEqual(self.diff(head)[0], set())

  def test_a_renamed_shard_with_the_same_paths_selects_nothing(self) -> None:
    head = self.respec(self.other, rename=f'{self.other}-renamed')
    self.assertEqual(self.diff(head)[0], set())

  def test_a_comment_or_formatting_edit_selects_nothing(self) -> None:
    # Comment and formatting edits are ignored by AST comparison.
    head = self.edit(
        ('# Sibling module, same directory', '# Sibling module, same dir'),
        (
            "    if '__pycache__' in dirpath:\n",
            "    if '__pycache__' in dirpath:  # bytecode\n",
        ),
    )
    self.assertEqual(self.diff(head)[0], set())

  def test_moving_a_file_selects_both_shards(self) -> None:
    names, reason = self.diff(self.move())
    self.assertEqual(names, {self.move_from, self.move_to})
    self.assertIn('table-only change; 2 of', reason)

  def test_move_preserves_earlier_edits_in_source(self) -> None:
    dropped = self.replace(self.other, None)
    names, _ = self.diff(self.move(dropped), files=self.claimed)
    self.assertEqual(names, {self.move_from, self.move_to, CATCH_ALL})

  def test_a_new_shard_selects_it(self) -> None:
    # A new shard claiming all catch-all files leaves the catch-all empty.
    names, _ = self.diff(
        self.base, base=self.replace(self.other, None), files=self.claimed
    )
    self.assertEqual(names, {self.other})

  def test_a_new_shard_selects_a_catch_all_it_leaves_nonempty(self) -> None:
    # If the catch-all retains other files, both it and the new shard are
    # selected.
    files = [*self.claimed, self.UNCLAIMED]
    names, _ = self.diff(
        self.base, base=self.replace(self.other, None), files=files
    )
    self.assertEqual(names, {self.other, CATCH_ALL})

  def test_an_unchanged_nonempty_catch_all_selects_nothing(self) -> None:
    files = [*self.claimed, self.UNCLAIMED]
    self.assertEqual(self.diff(self.base, files=files)[0], set())

  def test_dropping_a_shard_selects_the_catch_all(self) -> None:
    # Dropped shard files move to the catch-all, selecting it.
    names, _ = self.diff(self.replace(self.other, None), files=self.claimed)
    self.assertEqual(names, {CATCH_ALL})

  def test_a_head_table_without_a_proper_catch_all_runs_everything(
      self,
  ) -> None:
    edits = {
        'missing': self.replace(CATCH_ALL, None),
        'with paths': self.respec(CATCH_ALL, paths=(self.moved,)),
    }
    for what, head in edits.items():
      with self.subTest(what=what):
        names, reason = self.diff(head)
        self.assertIsNone(names)
        self.assertIn('could not resolve the SHARDS table', reason)
        self.assertIn('paths=None', reason)

  def test_a_class_resplit_selects_both_sides(self) -> None:
    kept = tuple(
        p for p in self.table[self.move_from]['paths'] if p != self.moved
    )
    head = self.respec(
        self.move_from, paths=(*kept, f'{self.moved}::FirstTest')
    )
    head = self.respec(
        self.move_to,
        head,
        paths=(*self.table[self.move_to]['paths'], f'{self.moved}::SecondTest'),
    )
    reader = lambda f: (
        ['FirstTest', 'SecondTest']
        if f == self.moved
        else shards.declared_test_classes(f)
    )
    names, _ = self.diff(head, class_reader=reader)
    self.assertEqual(names, {self.move_from, self.move_to})

    if self.resplit is not None:
      src, path, dst = self.resplit
      head = self.respec(
          src, paths=tuple(p for p in self.table[src]['paths'] if p != path)
      )
      head = self.respec(dst, head, paths=(*self.table[dst]['paths'], path))
      names, _ = self.diff(head)
      self.assertEqual(names, {src, dst})

  def test_a_diff_over_max_diff_shards_runs_everything(self) -> None:
    with mock.patch.object(shards, 'MAX_DIFF_SHARDS', 1):
      names, reason = self.diff(self.move())
    self.assertIsNone(names)
    self.assertIn(
        f'table diff touches 2 of {len(self.resolved)} shards, over the'
        ' diff-aware bound',
        reason,
    )

  def test_a_diff_over_max_diff_fraction_runs_everything(self) -> None:
    with mock.patch.object(
        shards, 'MAX_DIFF_FRACTION', 1.5 / len(self.resolved)
    ):
      names, reason = self.diff(self.move())
    self.assertIsNone(names)
    self.assertIn('over the diff-aware bound', reason)

  def test_the_bound_is_inclusive(self) -> None:
    with (
        mock.patch.object(shards, 'MAX_DIFF_SHARDS', 2),
        mock.patch.object(shards, 'MAX_DIFF_FRACTION', 2 / len(self.resolved)),
    ):
      self.assertEqual(
          self.diff(self.move())[0], {self.move_from, self.move_to}
      )

  def test_an_edit_outside_the_table_runs_everything(self) -> None:
    minutes = shards.COMPAT_BIN_MINUTES
    runner = next(iter(shards.RUNNERS.values()))
    edits = {
        'function': (
            "    if '__pycache__' in dirpath:\n",
            "    if '__pycache__' in dirpath or '.git' in dirpath:\n",
        ),
        'selection flag': (
            "    '--ignore-glob=*/test_utils.py',\n",
            "    '--ignore-glob=*/test_utils.py',\n    '-x',\n",
        ),
        'constant': (
            f'COMPAT_BIN_MINUTES = {minutes}',
            f'COMPAT_BIN_MINUTES = {minutes + 10}',
        ),
        'runner': (repr(runner), repr((runner[0], f'{runner[1]}-renamed'))),
    }
    for what, pair in edits.items():
      with self.subTest(what=what):
        names, reason = self.diff(self.edit(pair))
        self.assertIsNone(names)
        self.assertIn('changes outside the SHARDS table', reason)

  def test_a_table_edit_with_a_function_edit_runs_everything(self) -> None:
    head = self.edit(
        ('return sorted_jax_versions()[0]', 'return sorted_jax_versions()[-1]'),
        source=self.move(),
    )
    self.assertIsNone(self.diff(head)[0])

  def test_read_base_shards_queries_the_merge_base(self) -> None:
    def fake_run(
        cmd: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
      out = 'abc123\n' if cmd[1] == 'merge-base' else self.base
      return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr='')

    cases = (
        ({'BASE_REF': 'release', 'GITHUB_BASE_REF': 'pr-base'}, 'release'),
        ({'BASE_REF': '', 'GITHUB_BASE_REF': 'pr-base'}, 'pr-base'),
        ({'BASE_REF': '', 'GITHUB_BASE_REF': ''}, 'main'),
    )
    for env, branch in cases:
      with self.subTest(branch=branch):
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(
                shards.subprocess,
                'run',
                autospec=True,
                spec_set=True,
                side_effect=fake_run,
            ) as run,
        ):
          self.assertEqual(shards.read_base_shards(), self.base)
        self.assertEqual(
            [c.args[0] for c in run.call_args_list],
            [
                ['git', 'merge-base', f'origin/{branch}', 'HEAD'],
                ['git', 'show', f'abc123:{shards.SHARDS_PATH}'],
            ],
        )

  def test_a_base_version_that_fails_to_load_runs_everything(self) -> None:
    error = subprocess.CalledProcessError(128, ['git', 'show'])
    with mock.patch.object(
        shards,
        'read_base_shards',
        autospec=True,
        spec_set=True,
        side_effect=error,
    ):
      names, reason = shards.shards_from_table_diff(
          self.files, head_source=self.base
      )
    self.assertIsNone(names)
    self.assertIn('could not load the base version', reason)

  def test_a_head_version_that_fails_to_load_runs_everything(self) -> None:
    with mock.patch.object(
        shards,
        'read_head_shards',
        autospec=True,
        spec_set=True,
        side_effect=OSError('unreadable'),
    ):
      names, reason = shards.shards_from_table_diff(
          self.files, base_source=self.base
      )
    self.assertIsNone(names)
    self.assertIn('could not load the head version', reason)

  def test_a_missing_git_runs_everything(self) -> None:
    with mock.patch.object(
        shards.subprocess,
        'run',
        autospec=True,
        spec_set=True,
        side_effect=FileNotFoundError('git'),
    ):
      names, reason = shards.shards_from_table_diff(
          self.files, head_source=self.base
      )
    self.assertIsNone(names)
    self.assertIn('could not load the base version', reason)

  def test_a_base_version_that_does_not_parse_runs_everything(self) -> None:
    cases = {
        'syntax error': ('SHARDS = {', 'could not read the SHARDS table'),
        'missing SHARDS': ('X = 1\n', '0 assignments to SHARDS, expected 1'),
        'not a dict display': (
            'SHARDS = dict(a=1)\n',
            'SHARDS is not a dict display',
        ),
        'dict unpacking': (
            'SHARDS = {**OTHER}\n',
            'SHARDS unpacks another mapping',
        ),
        'non-string key': (
            "SHARDS = {1: Spec(paths=('a_test.py',))}\n",
            'shard name is not a string',
        ),
        'unhashable key': (
            "SHARDS = {['a']: Spec(paths=('a_test.py',))}\n",
            'shard name is not a string',
        ),
        'repeated keyword': (
            (
                "SHARDS = {'a': Spec(paths=('a_test.py',), minutes=1,"
                ' minutes=2)}\n'
            ),
            'a shard spec repeats a keyword',
        ),
        'unhashable spec literal': (
            "SHARDS = {'a': Spec(paths=({['x']: 1},))}\n",
            'not a literal shard spec',
        ),
        'missing paths': (
            "SHARDS = {'a': Spec(minutes=1)}\n",
            'shard spec has no paths',
        ),
        'non-tuple paths': (
            "SHARDS = {'a': Spec(paths=['a_test.py'])}\n",
            'shard paths is not a tuple of strings',
        ),
        'non-catch-all paths=None': (
            "SHARDS = {'a': Spec(paths=None), 'catch-all': Spec(paths=None)}\n",
            "shard 'a' must not have paths=None",
        ),
    }
    for what, (base, expected) in cases.items():
      with self.subTest(what=what):
        names, reason = self.diff(self.base, base=base)
        self.assertIsNone(names)
        self.assertIn(expected, reason)

  def test_a_shard_declared_twice_runs_everything(self) -> None:
    # Duplicate shard definitions in the AST must be rejected.
    head = self.respec(self.other, rename=self.move_to)
    names, reason = self.diff(head)
    self.assertIsNone(names)
    self.assertIn('declared twice', reason)

  def test_a_spec_that_is_not_a_literal_runs_everything(self) -> None:
    paths = self.table[self.other]['paths']
    head = self.replace(
        self.other, f'{self.other!r}: Spec(paths={paths!r}, minutes=max(1, 2))'
    )
    names, reason = self.diff(head)
    self.assertIsNone(names)
    self.assertIn('could not read the SHARDS table', reason)

  def test_a_head_table_failing_check_consistency_runs_everything(
      self,
  ) -> None:
    gone = 'tokamax/_src/gone_test.py'
    head = self.respec(
        self.other, paths=(*self.table[self.other]['paths'], gone)
    )
    names, reason = self.diff(head)
    self.assertIsNone(names)
    self.assertIn('head table fails check_consistency', reason)
    self.assertIn(gone, reason)

  def test_select_runs_only_the_table_diff(self) -> None:
    with self.versions(self.move()):
      only, reason = shards.select(
          self.resolved, self.files, self._changed(shards.SHARDS_PATH)
      )
    self.assertEqual(only, {self.move_from, self.move_to})
    self.assertIn('table-only change; 2 of', reason)

  def test_select_after_a_minutes_only_edit_runs_nothing(self) -> None:
    minutes = self.table[self.other].get('minutes', 1) + 1
    with self.versions(self.respec(self.other, minutes=minutes)):
      only, _ = shards.select(
          self.resolved, self.files, self._changed(shards.SHARDS_PATH)
      )
    self.assertEqual(only, set())

  def test_select_fails_open_with_the_reason(self) -> None:
    error = subprocess.CalledProcessError(128, ['git', 'show'])
    with mock.patch.object(
        shards,
        'read_base_shards',
        autospec=True,
        spec_set=True,
        side_effect=error,
    ):
      only, reason = shards.select(
          self.resolved, self.files, self._changed(shards.SHARDS_PATH)
      )
    self.assertIsNone(only)
    self.assertEqual(
        reason, 'every shard runs: shards.py: could not load the base version'
    )

  def test_select_fails_open_when_table_diff_names_an_unknown_shard(
      self,
  ) -> None:
    without_move_to = {
        k: v for k, v in self.resolved.items() if k != self.move_to
    }
    with self.versions(self.move()):
      only, reason = shards.select(
          without_move_to, self.files, self._changed(shards.SHARDS_PATH)
      )
    self.assertIsNone(only)
    self.assertEqual(
        reason,
        'every shard runs: shards.py: table diff names unknown shard'
        f' {self.move_to}',
    )

  def test_select_unions_the_table_diff_with_the_rest_of_the_change(
      self,
  ) -> None:
    test = 'tokamax/tokamax_test.py'
    reached, _ = shards.select(self.resolved, self.files, self._changed(test))
    self.assertTrue(reached)
    with self.versions(self.move()):
      only, _ = shards.select(
          self.resolved, self.files, self._changed(shards.SHARDS_PATH, test)
      )
    self.assertEqual(only, {self.move_from, self.move_to} | reached)

  def test_any_other_path_outside_the_package_still_runs_everything(
      self,
  ) -> None:
    for other in ('.github/ci/deps.py', 'pyproject.toml'):
      with self.subTest(other=other):
        with self.versions(self.move()):
          only, reason = shards.select(
              self.resolved,
              self.files,
              self._changed(shards.SHARDS_PATH, other),
          )
        self.assertIsNone(only)
        self.assertIn(f'{other} is outside tokamax/', reason)

  def test_explain_says_why(self) -> None:
    with self.versions(self.move()):
      body = '\n'.join(
          shards.explain(
              self.resolved, self.files, self._changed(shards.SHARDS_PATH)
          )
      )
    self.assertIn(
        f"shards.py: table-only change; 2 of {len(self.resolved)} shards'"
        ' test paths changed',
        body,
    )
    for name in (self.move_from, self.move_to):
      self.assertRegex(
          body,
          rf'(?m)^  {re.escape(name)}\s+.*\n'
          r'      table   test paths changed in \.github/ci/shards\.py$',
      )
    self.assertNotIn(f'  {self.other:32s} ', body)

  def test_explain_fails_open_with_the_reason(self) -> None:
    minutes = shards.COMPAT_BIN_MINUTES
    with self.versions(
        self.edit((
            f'COMPAT_BIN_MINUTES = {minutes}',
            f'COMPAT_BIN_MINUTES = {minutes + 10}',
        ))
    ):
      body = shards.explain(
          self.resolved, self.files, self._changed(shards.SHARDS_PATH)
      )
    self.assertEqual(
        body, ['every shard runs: shards.py: changes outside the SHARDS table']
    )


class DryRunTest(unittest.TestCase):
  """Tests for `--dry-run`, which logs shard selection without narrowing."""

  def _matrix(self, *argv: str) -> tuple[dict[str, str], str]:
    """Runs `matrix` and returns its `key=value` outputs and its stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
      shards.main(['matrix', *argv])
    outputs = dict(
        line.split('=', 1)
        for line in out.getvalue().splitlines()
        if '=' in line
    )
    return outputs, err.getvalue()

  def _changed(self, *paths: str) -> str:
    handle, name = tempfile.mkstemp()
    with os.fdopen(handle, 'w') as f:
      f.write(''.join(f'{p}\0' for p in paths))
    self.addCleanup(os.unlink, name)
    return name

  def test_dry_run_reports_the_selection_and_still_runs_everything(
      self,
  ) -> None:
    changed = self._changed('tokamax/_src/ops/attention/base_test.py')
    live, _ = self._matrix('--changed-from', changed)
    dry, log = self._matrix('--changed-from', changed, '--dry-run')
    full, _ = self._matrix()

    # Verify selection would narrow before asserting dry-run ignores it.
    self.assertNotEqual(live['include'], full['include'])
    self.assertEqual(dry['include'], full['include'])
    self.assertNotEqual(live['compat_include'], full['compat_include'])
    self.assertEqual(dry['compat_include'], full['compat_include'])
    self.assertIn('DRY RUN', log.partition('\n')[0])
    self.assertIn('would select', log)

  def test_dry_run_without_a_change_list_changes_nothing(self) -> None:
    dry, log = self._matrix('--dry-run')
    full, _ = self._matrix()
    self.assertEqual(dry['include'], full['include'])
    self.assertNotIn('DRY RUN', log)

  def test_dry_run_leaves_the_other_outputs_alone(self) -> None:
    changed = self._changed('README.md')
    dry, _ = self._matrix('--changed-from', changed, '--dry-run')
    full, _ = self._matrix()
    self.assertEqual(dry['pytest_flags'], full['pytest_flags'])
    self.assertEqual(dry['catch_all'], full['catch_all'])
    # Dry-run must not emit an empty matrix for docs-only changes.
    self.assertNotEqual(dry['include'], '[]')
    self.assertNotEqual(dry['compat_include'], '[]')

  def test_documentation_selects_no_compat_bin_either(self) -> None:
    live, _ = self._matrix('--changed-from', self._changed('README.md'))
    self.assertEqual(live['include'], '[]')
    self.assertEqual(live['compat_include'], '[]')


class OpRoutingTest(unittest.TestCase):
  """Tests for routing op tests to runners using the ops list."""

  def _changed(self, *paths: str) -> str:
    handle, file_path = tempfile.mkstemp()
    with os.fdopen(handle, 'w') as file_obj:
      file_obj.write(''.join(f'{path}\0' for path in paths))
    self.addCleanup(os.unlink, file_path)
    return file_path

  def test_single_backend_op_tags_to_its_platform(self) -> None:
    ops_list = shards._load_ops_list()
    op_dir = 'tokamax/_src/ops/foo_tpu'
    base_py, helper_py, api_py, tpu_py = (
        f'{op_dir}/{n}.py'
        for n in ('base', 'helper', 'api', 'pallas_mosaic_tpu')
    )
    base_test, api_test, tpu_test = (
        f'{op_dir}/{n}_test.py' for n in ('base', 'api', 'pallas_mosaic_tpu')
    )
    xla_base = 'tokamax/_src/ops/foo_xla/base.py'
    xla_api = 'tokamax/_src/ops/foo_xla/api.py'
    xla_base_test = 'tokamax/_src/ops/foo_xla/base_test.py'
    init_py, top_test = 'tokamax/__init__.py', 'tokamax/tokamax_test.py'
    files = [
        base_py,
        helper_py,
        api_py,
        tpu_py,
        base_test,
        api_test,
        tpu_test,
        xla_base,
        xla_api,
        xla_base_test,
        init_py,
        top_test,
    ]
    edges = {
        base_py: {helper_py},
        api_py: {base_py, tpu_py},
        tpu_py: {base_py},
        base_test: {base_py},
        api_test: {api_py},
        tpu_test: {tpu_py},
        xla_api: {xla_base},
        xla_base_test: {xla_base},
        init_py: {api_py},
        top_test: {init_py},
    }
    fake_ops = types.SimpleNamespace(
        OPS=(
            ops_list.Op(
                name='foo_tpu',
                apis=('foo_tpu',),
                impls=(
                    ops_list.Impl(
                        name='mosaic',
                        backend=ops_list.MOSAIC_TPU,
                        module='_src/ops/foo_tpu/pallas_mosaic_tpu.py',
                    ),
                ),
            ),
            ops_list.Op(
                name='foo_xla',
                apis=(),
                impls=(
                    ops_list.Impl(
                        name='xla',
                        backend=ops_list.XLA,
                        module='_src/ops/foo_xla/base.py',
                    ),
                ),
            ),
        )
    )
    platforms = shards.get_file_platforms_map(fake_ops, files, edges)
    for tpu_only_file in (
        base_py,
        helper_py,
        api_py,
        base_test,
        api_test,
        tpu_py,
        tpu_test,
    ):
      self.assertEqual(platforms[tpu_only_file], {'tpu'}, tpu_only_file)
    self.assertEqual(platforms[xla_api], {'gpu', 'tpu'})
    self.assertEqual(platforms[xla_base_test], {'gpu', 'tpu'})
    reached, reason = shards.reached_tests_by_platform(
        [api_py], platforms, edges, (), files
    )
    self.assertIsNone(reason)
    self.assertIsNotNone(reached)
    self.assertEqual(reached['tpu'], {api_test, top_test})
    self.assertEqual(reached['gpu'], set())
    for changed_file in (base_py, tpu_py):
      reached, reason = shards.reached_tests_by_platform(
          [changed_file], platforms, edges, (), files
      )
      self.assertIsNone(reason)
      self.assertIsNotNone(reached)
      self.assertEqual(reached['gpu'], set())

  def test_shared_op_kernel_isolation_and_api_helpers(self) -> None:
    ops_list = shards._load_ops_list()
    op_dir = 'tokamax/_src/ops/baz_shared'
    base_py, api_py, api_helper, tpu_helper = (
        f'{op_dir}/{n}.py' for n in ('base', 'api', 'api_helper', 'tpu_helper')
    )
    triton_py, tpu_py = f'{op_dir}/triton.py', f'{op_dir}/pallas_mosaic_tpu.py'
    api_test = f'{op_dir}/api_test.py'
    tpu_test = f'{op_dir}/pallas_mosaic_tpu_test.py'
    tpu_helper_test = f'{op_dir}/tpu_helper_test.py'
    triton_test = f'{op_dir}/triton_test.py'
    files = [
        base_py,
        api_py,
        api_helper,
        tpu_helper,
        triton_py,
        tpu_py,
        api_test,
        tpu_test,
        tpu_helper_test,
        triton_test,
    ]
    edges = {
        api_py: {base_py, api_helper, triton_py, tpu_py},
        triton_py: {base_py},
        tpu_py: {base_py, api_helper, tpu_helper},
        api_test: {api_py},
        tpu_test: {tpu_py},
        tpu_helper_test: {tpu_helper},
        triton_test: {triton_py},
    }
    fake_ops = types.SimpleNamespace(
        OPS=(
            ops_list.Op(
                name='baz_shared',
                apis=('baz_shared',),
                impls=(
                    ops_list.Impl(
                        name='triton',
                        backend=ops_list.TRITON,
                        module='_src/ops/baz_shared/triton.py',
                    ),
                    ops_list.Impl(
                        name='mosaic_tpu',
                        backend=ops_list.MOSAIC_TPU,
                        module='_src/ops/baz_shared/pallas_mosaic_tpu.py',
                    ),
                ),
            ),
        )
    )
    platforms = shards.get_file_platforms_map(fake_ops, files, edges)
    # Helper imported by api.py stays shared; helper private to tpu_py narrows.
    self.assertEqual(platforms[api_helper], {'gpu', 'tpu'})
    self.assertEqual(platforms[tpu_helper], {'tpu'})
    self.assertEqual(platforms[tpu_helper_test], {'tpu'})
    self.assertEqual(platforms[tpu_py], {'tpu'})
    self.assertEqual(platforms[triton_py], {'gpu'})
    reached_tpu, reason = shards.reached_tests_by_platform(
        [tpu_helper], platforms, edges, (), files
    )
    self.assertIsNone(reason)
    self.assertIsNotNone(reached_tpu)
    self.assertEqual(reached_tpu['gpu'], set())
    self.assertEqual(reached_tpu['tpu'], {tpu_helper_test, tpu_test, api_test})
    reached_helper, reason = shards.reached_tests_by_platform(
        [api_helper], platforms, edges, (), files
    )
    self.assertIsNone(reason)
    self.assertIsNotNone(reached_helper)
    self.assertEqual(reached_helper['gpu'], {api_test})

  def test_impl_kernel_dirs_take_impl_platforms(self) -> None:
    ops_list = shards._load_ops_list()
    op_file = 'tokamax/_src/ops/experimental/foo_op/pallas_mosaic_tpu.py'
    triton_file = 'tokamax/_src/ops/experimental/foo_op/triton.py'
    kernel = 'tokamax/_src/ops/experimental/foo/layer/kernel.py'
    kernel_test = 'tokamax/_src/ops/experimental/foo/test/kernel_test.py'
    files = [op_file, triton_file, kernel, kernel_test]
    edges = {op_file: {kernel}, kernel_test: {kernel}}
    tpu_impl = ops_list.Impl(
        name='mosaic_tpu',
        backend=ops_list.MOSAIC_TPU,
        module=op_file.removeprefix('tokamax/'),
        kernel_dirs=('experimental/foo',),
    )
    triton_impl = ops_list.Impl(
        name='triton',
        backend=ops_list.TRITON,
        module=triton_file.removeprefix('tokamax/'),
    )
    for label, impls in (
        ('tpu_only_op', (tpu_impl,)),
        ('shared_op', (tpu_impl, triton_impl)),
    ):
      with self.subTest(label):
        fake_ops = types.SimpleNamespace(
            OPS=(ops_list.Op(name='foo', apis=(), impls=impls),)
        )
        platforms = shards.get_file_platforms_map(fake_ops, files, edges)
        self.assertEqual(platforms[kernel], {'tpu'})
        self.assertEqual(platforms[kernel_test], {'tpu'})
        reached, reason = shards.reached_tests_by_platform(
            [kernel], platforms, edges, (), files
        )
        self.assertIsNone(reason)
        self.assertIsNotNone(reached)
        self.assertEqual(reached['tpu'], {kernel_test})
        self.assertEqual(reached['gpu'], set())
        if label == 'shared_op':
          self.assertEqual(platforms[triton_file], {'gpu'})

    # Two ops sharing a kernel_dir union directory platforms; a helper imported
    # only by the TPU impl still narrows to TPU.
    bar_gpu_impl = ops_list.Impl(
        name='triton',
        backend=ops_list.TRITON,
        module='_src/ops/experimental/bar_op/triton.py',
        kernel_dirs=('experimental/foo',),
    )
    shared_kernel_ops = types.SimpleNamespace(
        OPS=(
            ops_list.Op(name='foo', apis=(), impls=(tpu_impl,)),
            ops_list.Op(name='bar', apis=(), impls=(bar_gpu_impl,)),
        )
    )
    shared_platforms = shards.get_file_platforms_map(
        shared_kernel_ops, files, edges
    )
    self.assertEqual(shared_platforms[kernel_test], {'gpu', 'tpu'})
    self.assertEqual(shared_platforms[kernel], {'tpu'})

  def test_dependent_platforms_broadens_shared_files_only(self) -> None:
    ops_list = shards._load_ops_list()
    op_dir = 'tokamax/_src/ops/op_a'
    base_py, api_py, triton_py = (
        f'{op_dir}/{n}.py' for n in ('base', 'api', 'triton')
    )
    base_test, triton_test = (
        f'{op_dir}/base_test.py',
        f'{op_dir}/triton_test.py',
    )
    files = [base_py, api_py, triton_py, base_test, triton_test]
    edges = {
        api_py: {base_py, triton_py},
        triton_py: {base_py},
        base_test: {base_py},
        triton_test: {triton_py},
    }
    fake_ops = types.SimpleNamespace(
        OPS=(
            ops_list.Op(
                name='op_a',
                apis=(),
                impls=(
                    ops_list.Impl(
                        name='xla',
                        backend=ops_list.XLA,
                        module='_src/ops/op_a/base.py',
                    ),
                    ops_list.Impl(
                        name='triton',
                        backend=ops_list.TRITON,
                        module='_src/ops/op_a/triton.py',
                    ),
                ),
                dependent_platforms=frozenset({ops_list.Platform.TPU}),
            ),
        )
    )
    platforms = shards.get_file_platforms_map(fake_ops, files, edges)
    for shared_file in (base_py, api_py, base_test):
      self.assertEqual(platforms[shared_file], {'gpu', 'tpu'}, shared_file)
    self.assertEqual(platforms[triton_py], {'gpu'})
    self.assertEqual(platforms[triton_test], {'gpu'})

  def test_narrowed_module_test_longest_stem_wins(self) -> None:
    ops_list = shards._load_ops_list()
    op_dir = 'tokamax/_src/ops/foo_shared'
    base_py = f'{op_dir}/base.py'
    gpu_py, tpu_py = f'{op_dir}/mosaic.py', f'{op_dir}/mosaic_tpu.py'
    gpu_test = f'{op_dir}/mosaic_test.py'
    gpu_sub_test = f'{op_dir}/mosaic_sm90_test.py'
    tpu_test = f'{op_dir}/mosaic_tpu_test.py'
    files = [base_py, gpu_py, tpu_py, gpu_test, gpu_sub_test, tpu_test]
    edges = {
        gpu_py: {base_py},
        tpu_py: {base_py},
        gpu_test: {gpu_py},
        gpu_sub_test: {gpu_py},
        tpu_test: {tpu_py},
    }
    fake_ops = types.SimpleNamespace(
        OPS=(
            ops_list.Op(
                name='foo_shared',
                apis=('foo_shared',),
                impls=(
                    ops_list.Impl(
                        name='mosaic_gpu',
                        backend=ops_list.MOSAIC_GPU,
                        module='_src/ops/foo_shared/mosaic.py',
                    ),
                    ops_list.Impl(
                        name='mosaic_tpu',
                        backend=ops_list.MOSAIC_TPU,
                        module='_src/ops/foo_shared/mosaic_tpu.py',
                    ),
                ),
            ),
        )
    )
    platforms = shards.get_file_platforms_map(fake_ops, files, edges)
    self.assertEqual(platforms[gpu_test], {'gpu'})
    self.assertEqual(platforms[gpu_sub_test], {'gpu'})
    self.assertEqual(platforms[tpu_test], {'tpu'})

  def test_build_matrix_and_compat_honor_changed_files_when_only_is_none(
      self,
  ) -> None:
    resolved, *_ = shards.resolve_shards()
    tpu_file = 'tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py'
    jobs = shards.build_matrix(resolved, changed_files=[tpu_file])
    self.assertTrue(jobs)
    self.assertEqual({job['device'] for job in jobs}, {'tpu'})
    self.assertEqual(
        shards.compat_bins(
            resolved,
            only=None,
            changed_files=[tpu_file],
            platforms={'gpu'},
        ),
        [],
    )

  def test_multi_runner_compat_matrix_isolates_platforms(self) -> None:
    resolved, *_ = shards.resolve_shards()
    multi_runners = (
        'linux-x86-a3-8g-h100-1gpu',
        'linux-x86-tpu7x-56-1tpu',
    )
    with mock.patch.object(shards, 'COMPAT_RUNNERS', multi_runners):
      compat_jobs = shards.build_compat_matrix(
          resolved,
          only={'attention-triton', 'splash-kernel'},
      )
      gpu_shards: set[str] = set()
      tpu_shards: set[str] = set()
      for job in compat_jobs:
        target = gpu_shards if job['device'] == 'cuda' else tpu_shards
        target.update(job['shards'].split())
      self.assertEqual(gpu_shards, {'attention-triton'})
      self.assertEqual(tpu_shards, {'splash-kernel'})

      gpu_edit = ['tokamax/_src/ops/ragged_dot/triton.py']
      selected, _ = shards.select(
          resolved, shards.all_test_files(), self._changed(*gpu_edit)
      )
      edit_jobs = shards.build_compat_matrix(
          resolved,
          only=selected,
          changed_files=gpu_edit,
      )
      self.assertEqual({j['device'] for j in edit_jobs}, {'cuda'})

  def test_fail_open_runs_all_shards_on_matching_platforms(self) -> None:
    resolved, *_ = shards.resolve_shards()
    test_files = shards.all_test_files()
    for trigger in ('pyproject.toml', 'tokamax/_src/ops/ops_list.py'):
      with self.subTest(trigger=trigger):
        selected, _ = shards.select(
            resolved, test_files, self._changed(trigger)
        )
        self.assertIsNone(selected)
        jobs = shards.build_matrix(
            resolved,
            only=selected,
            changed_files=[trigger],
        )
        tpu = {j['shard_name'] for j in jobs if j['device'] == 'tpu'}
        cuda = {j['shard_name'] for j in jobs if j['device'] == 'cuda'}
        self.assertIn('splash-kernel', tpu)
        self.assertNotIn('splash-kernel', cuda)
        self.assertIn('attention-triton', cuda)
        self.assertNotIn('attention-triton', tpu)

    # Unknown autotuning table fails open even when paired with a GPU edit.
    jobs = shards.build_matrix(
        resolved,
        only={'ragged-dot-api'},
        changed_files=[
            'tokamax/data/autotuning/tpu7x/pallas_mosaic_tpu_nonexistent_op.json',
            'tokamax/_src/ops/ragged_dot/triton.py',
        ],
    )
    self.assertEqual({j['device'] for j in jobs}, {'cuda', 'tpu'})

  def test_real_repo_smoke_routing(self) -> None:
    resolved, *_ = shards.resolve_shards()
    test_files = shards.all_test_files()
    cases = (
        ('tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py', {'tpu'}),
        ('tokamax/_src/ops/ragged_dot/triton.py', {'cuda'}),
        ('tokamax/_src/ops/normalization/triton.py', {'cuda'}),
        ('tokamax/_src/ops/normalization/api.py', {'cuda', 'tpu'}),
        ('tokamax/_src/ops/attention/pallas_mosaic_tpu.py', {'tpu'}),
    )
    for changed_file, expected_devices in cases:
      with self.subTest(changed_file=changed_file):
        selected, _ = shards.select(
            resolved, test_files, self._changed(changed_file)
        )
        self.assertIsNotNone(selected)
        jobs = shards.build_matrix(
            resolved, only=selected, changed_files=[changed_file]
        )
        self.assertEqual({j['device'] for j in jobs}, expected_devices)
        self.assertEqual(selected, {j['shard_name'] for j in jobs})

  def test_explain_reports_platforms(self) -> None:
    resolved, *_ = shards.resolve_shards()
    test_files = shards.all_test_files()
    cases = (
        (
            'tokamax/_src/ops/normalization/triton.py',
            'ops-normalization',
            '[gpu]',
        ),
        (
            'tokamax/_src/ops/normalization/api.py',
            'ops-normalization',
            '[gpu, tpu]',
        ),
        (
            'tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py',
            'ragged-dot-misc',
            '[tpu]',
        ),
    )
    for changed_file, shard_name, expected_tag in cases:
      with self.subTest(changed_file=changed_file):
        lines = shards.explain(
            resolved, test_files, self._changed(changed_file)
        )
        header = next(
            (ln for ln in lines if ln.startswith(f'  {shard_name:32s} ')), None
        )
        self.assertIsNotNone(header, '\n'.join(lines))
        self.assertIn(expected_tag, header)
        self.assertNotIn('[none]', '\n'.join(lines))

  def test_table_diff_with_op_edit_routes_each_shard_independently(
      self,
  ) -> None:
    resolved, catch_all, excluded, _ = shards.resolve_shards()
    test_files = shards.all_test_files()
    changed = self._changed(
        shards.SHARDS_PATH, 'tokamax/_src/ops/normalization/triton.py'
    )
    with mock.patch.object(
        shards,
        'shards_from_table_diff',
        return_value=({'splash-kernel'}, 'shards.py: table-only change'),
    ):
      out, err = io.StringIO(), io.StringIO()
      with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        shards._emit_matrix(
            resolved, test_files, catch_all, excluded, changed, dry_run=False
        )
    outputs = dict(
        line.split('=', 1)
        for line in out.getvalue().splitlines()
        if '=' in line
    )
    combos = shards.json.loads(outputs['include'])
    by_shard: dict[str, set[str]] = collections.defaultdict(set)
    for job in combos:
      by_shard[job['shard_name']].add(job['device'])
    self.assertEqual(by_shard['splash-kernel'], {'tpu'})
    self.assertEqual(by_shard['ops-normalization'], {'cuda'})

  def test_list_prints_compat_bins_to_current_stdout(self) -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      self.assertEqual(shards.main(['list']), 0)
    self.assertIn('compat-1', out.getvalue())
    self.assertIn('nightly-1', out.getvalue())


class NightlyBinTest(unittest.TestCase):
  """Tests for packing shards into platform-routed nightly bins."""

  def _make_table(self, **sizes: float | None) -> shards.ShardMap:
    return {
        name: (
            dict(paths=(f'tokamax/{name}_test.py',))
            | ({} if minutes is None else dict(minutes=minutes))
        )
        for name, minutes in sizes.items()
    }

  def test_small_shards_share_a_bin(self) -> None:
    table = self._make_table(a=20, b=30, c=40)
    eligible = {name: {'tpu'} for name in table}
    with mock.patch.object(shards, 'NIGHTLY_BIN_MINUTES', 90):
      self.assertEqual(
          shards.nightly_bins(table, platforms={'tpu'}, eligible=eligible),
          [['c', 'b', 'a']],
      )

  def test_no_bin_exceeds_the_budget_unless_one_shard_does(self) -> None:
    sizes = dict(big=110, a=50, b=40, c=35, d=30, e=20)
    table = self._make_table(**sizes)
    eligible = {name: {'tpu'} for name in table}
    with mock.patch.object(shards, 'NIGHTLY_BIN_MINUTES', 90):
      bins = shards.nightly_bins(table, platforms={'tpu'}, eligible=eligible)
    self.assertEqual(bins[0], ['big'])
    for names in bins[1:]:
      self.assertLessEqual(sum(sizes[n] for n in names), 90)

  def test_an_unmeasured_shard_runs_alone(self) -> None:
    table = self._make_table(unknown=None, a=1, b=1)
    eligible = {name: {'tpu'} for name in table}
    with mock.patch.object(shards, 'NIGHTLY_BIN_MINUTES', 90):
      bins = shards.nightly_bins(table, platforms={'tpu'}, eligible=eligible)
    self.assertIn(['unknown'], bins)

  def test_uses_minutes_rather_than_compat_minutes(self) -> None:
    table = {
        'slow': dict(
            paths=('tokamax/slow_test.py',), minutes=60, compat_minutes=2
        ),
        'mid': dict(
            paths=('tokamax/mid_test.py',), minutes=50, compat_minutes=2
        ),
    }
    eligible = {'slow': {'tpu'}, 'mid': {'tpu'}}
    with mock.patch.object(shards, 'NIGHTLY_BIN_MINUTES', 90):
      self.assertEqual(
          shards.nightly_bins(table, platforms={'tpu'}, eligible=eligible),
          [['slow'], ['mid']],
      )

  def test_nightly_matrix_routes_platforms_and_covers_eligible_shards(
      self,
  ) -> None:
    resolved, *_ = shards.resolve_shards()
    eligible = shards._eligible_shard_platforms(resolved, None)
    jobs = shards.build_nightly_matrix(resolved, eligible=eligible)

    self.assertLessEqual(len(jobs), 256)
    seen_names = [(j['runner_short'], j['shard_name']) for j in jobs]
    self.assertEqual(len(seen_names), len(set(seen_names)))

    by_runner: dict[str, list[str]] = collections.defaultdict(list)
    for job in jobs:
      self.assertEqual(job['jax_pin'], shards.latest_jax())
      self.assertEqual(job['device'], shards.RUNNERS[job['runner']][0])
      shard_names = job['shards'].split()
      by_runner[job['runner']].extend(shard_names)
      expected_paths: list[str] = []
      for name in shard_names:
        expected_paths.extend(resolved[name]['paths'] or ())
      self.assertEqual(shlex.split(job['test_paths']), expected_paths)

    for runner, platform in shards.RUNNER_PLATFORMS.items():
      expected_shards = [
          name for name, plats in eligible.items() if platform in plats
      ]
      self.assertCountEqual(by_runner[runner], expected_shards)

    gpu_shards: set[str] = set()
    tpu_shards: set[str] = set()
    for job in jobs:
      target = gpu_shards if job['device'] == 'cuda' else tpu_shards
      target.update(job['shards'].split())
    self.assertNotIn('splash-kernel', gpu_shards)
    self.assertNotIn('experimental-sorting-hbm', gpu_shards)
    self.assertIn('experimental-sorting-hbm', tpu_shards)
    self.assertIn('attention-triton', gpu_shards)
    self.assertNotIn('attention-triton', tpu_shards)

  def test_nightly_cli_keeps_long_tests_and_drops_excluded_tests(self) -> None:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
      self.assertEqual(shards.main(['nightly']), 0)
    outputs = dict(
        line.split('=', 1)
        for line in out.getvalue().splitlines()
        if '=' in line
    )
    flags = shlex.split(outputs['pytest_flags'])
    self.assertEqual(tuple(flags), shards.PYTEST_IGNORE_FLAGS)
    self.assertNotIn('-m', flags)
    self.assertNotIn('not long', flags)

    jobs = shards.json.loads(outputs['include'])
    self.assertTrue(jobs)
    scheduled_files: set[str] = set()
    for job in jobs:
      for path in shlex.split(job['test_paths']):
        scheduled_files.add(shards.split_node_id(path)[0])
    for excluded in shards.EXCLUDED_TESTS:
      self.assertNotIn(excluded, scheduled_files)

  def test_emit_nightly_fails_loud_on_empty_matrix(self) -> None:
    with self.assertRaisesRegex(SystemExit, 'nightly matrix is empty'):
      shards._emit_nightly({}, ())

  def test_catch_all_empty_omitted_and_nonempty_packed(self) -> None:
    table: shards.ShardMap = {
        'core-api': dict(paths=('tokamax/tokamax_test.py',), minutes=1),
        'catch-all': dict(paths=(), minutes=1),
    }
    eligible = {'core-api': {'gpu', 'tpu'}}
    jobs = shards.build_nightly_matrix(table, eligible=eligible)
    for job in jobs:
      self.assertNotIn('catch-all', job['shards'].split())
      self.assertTrue(job['test_paths'])

    table['catch-all'] = dict(
        paths=('tokamax/_src/ops/new_op/pallas_mosaic_tpu_test.py',), minutes=1
    )
    eligible['catch-all'] = {'tpu'}
    jobs = shards.build_nightly_matrix(table, eligible=eligible)
    for job in jobs:
      if job['device'] == 'tpu':
        self.assertIn('catch-all', job['shards'].split())
      else:
        self.assertNotIn('catch-all', job['shards'].split())


if __name__ == '__main__':
  unittest.main()
