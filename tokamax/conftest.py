# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

"""Pytest configuration for Tokamax."""

import inspect
import os
import sys
from absl import flags
import jax
import pytest

# Compat smoke mode runs at most one executed case per test function to
# quickly catch breaking JAX changes. Evaluated dynamically so skipped cases
# yield to the next parameterized case.
_COMPAT_SMOKE = os.environ.get('TOKAMAX_COMPAT_SMOKE') == '1'

# Test function -> node ID of the case that ran it.
_smoke_ran: dict[tuple[object, object], str] = {}


def _smoke_key(item: pytest.Item) -> tuple[object, object]:
  """Identifies the test function a collected case was generated from.

  Unwraps functools.wraps wrappers and pairs with item.cls/module to group
  cases.

  Args:
    item: A collected test case.

  Returns:
    A key equal for every case of the same test function in the same class.
  """
  if not isinstance(item, pytest.Function):
    # Not a Python test function (a doctest, say): nothing to group it with.
    return (item.nodeid, None)
  return (item.cls or item.module, inspect.unwrap(item.function))


def pytest_runtest_setup(item: pytest.Item) -> None:
  if _COMPAT_SMOKE and (ran := _smoke_ran.get(_smoke_key(item))):
    pytest.skip(f'compat smoke: {ran} already ran this test function')


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
  report = yield
  # Record the test function as run only after a completed or failed call phase.
  if _COMPAT_SMOKE and call.when == 'call' and not report.skipped:
    _smoke_ran.setdefault(_smoke_key(item), item.nodeid)
  return report


def pytest_configure(config: pytest.Config) -> None:
  del config  # Unused.
  # XLA reads XLA_FLAGS once, when the first backend is created, and some test
  # classes query the devices while they are collected. A session fixture runs
  # after collection, so the flags must be set here.
  os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + (
      ' --xla_gpu_deterministic_ops=True '
      ' --xla_gpu_exclude_nondeterministic_ops=True'
      ' --xla_gpu_enable_triton_gemm=False'
  )


@pytest.fixture(scope='session', autouse=True)
def tokamax_testing_setup():
  """Parse absl flags and disable x64 for JAX."""
  # TODO: Remove this once x64 is supported.
  jax.config.update('jax_enable_x64', False)
  flags.FLAGS(sys.argv[:1])
  yield
