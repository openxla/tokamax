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
"""Tests and XProf benchmarks for Large-Scale HBM Sort (1B to 10B Elements).

This module verifies correctness (on-device monotonicity and multiset checksum
preservation) and measures end-to-end device runtime for both `jax.lax.sort`
(XLA baseline) and `hbm_sample_sort` across massive scales:
- 1B (`2^30 = 1,073,741,824` elements, 4.0 GiB)
- 2B (`2 * 10^9 = 2,000,000,000` elements, 7.45 GiB)
- 4B (`4 * 10^9 = 4,000,000,000` elements, 14.90 GiB)
- 10B (`10^10 = 10,000,000,000` elements, 37.25 GiB)
"""

import gc

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from tokamax._src.ops.experimental.sorting import hbm_sample_sort
from tokamax._src.ops.experimental.sorting import test_utils


class HbmSampleSortLargeTest(parameterized.TestCase):
  """Large-scale (1B to 10B) scaling benchmarks on TPU."""

  def _skip_unless_large_tpu_supported(self, n_elems: int) -> None:
    """Skips when running off-TPU or on TPUs without enough HBM."""
    if not test_utils.is_tpu():
      self.skipTest("Large-scale HBM sort requires a TPU backend.")
    mem_stats = jax.devices()[0].memory_stats() or {}
    bytes_limit = mem_stats.get("bytes_limit")
    # Input + output + partitioned bucket buffer peak at ~2.4x input payload.
    required_bytes = int(n_elems * 4 * 2.4)
    if bytes_limit is not None and bytes_limit < required_bytes:
      self.skipTest(
          f"Scale N={n_elems} requires ~{required_bytes / (1 << 30):.1f} GiB"
          f" HBM (device limit {bytes_limit / (1 << 30):.1f} GiB)."
      )

  def tearDown(self):
    super().tearDown()
    gc.collect()

  @parameterized.named_parameters(
      ("1b_unstable", "1B", 1073741824, False),
      ("1b_stable", "1B", 1073741824, True),
      ("2b_unstable", "2B", 2000000000, False),
      ("2b_stable", "2B", 2000000000, True),
      ("4b_unstable", "4B", 4000000000, False),
      ("4b_stable", "4B", 4000000000, True),
      ("10b_unstable", "10B", 10000000000, False),
      ("10b_stable", "10B", 10000000000, True),
  )
  def test_xla_large_scaling(
      self, scale_label: str, n_elems: int, is_stable: bool
  ):
    """Benchmarks XLA jax.lax.sort baseline from 1B to 10B."""
    self._skip_unless_large_tpu_supported(n_elems)
    num_rows = n_elems // 128

    if is_stable and n_elems > 2147483647:
      print(
          f"[large_xla_sort] scale={scale_label} | stable={is_stable} |"
          " status=FAILS | duration_s=FAILS (UNIMPLEMENTED, > 2^31-1) |"
          " ms=—",
          flush=True,
      )
      return

    x = None
    compiled_xla = None
    try:
      x = test_utils.make_stateless_10b_input(num_rows, is_stable=is_stable)
      jax.block_until_ready(x)
      xla_fn = jax.jit(
          lambda arr: jax.lax.sort(arr, dimension=-1, is_stable=is_stable)
      )
      compiled_xla = xla_fn.lower(x).compile()
      xla_total_us = test_utils.measure_xprof_median_us(
          compiled_xla, x, event_filter_regex=None, iterations=1
      )
      xla_s = xla_total_us / 1e6
      xla_ms = xla_total_us / 1e3
      print(
          f"[large_xla_sort] scale={scale_label} | stable={is_stable} |"
          f" status=PASS | duration_s={xla_s:.3f} |"
          f" ms={xla_ms:.2f}",
          flush=True,
      )
    except Exception as e:  # pylint: disable=broad-except  # XLA >2^31-1 fail.
      err_str = str(e)
      if n_elems <= 2147483647 or (
          "UNIMPLEMENTED" not in err_str and "RESOURCE_EXHAUSTED" not in err_str
      ):
        raise
      if "UNIMPLEMENTED" in err_str:
        status_msg = "FAILS (UNIMPLEMENTED, > 2^31-1)"
      else:
        status_msg = f"FAILS ({err_str[:40]})"
      print(
          f"[large_xla_sort] scale={scale_label} | stable={is_stable} |"
          f" status=FAILS | duration_s={status_msg} | ms=—",
          flush=True,
      )
    finally:
      x = None
      compiled_xla = None
      gc.collect()

  @parameterized.named_parameters(
      ("1b_unstable", "1B", 1073741824, False),
      ("1b_stable", "1B", 1073741824, True),
      ("2b_unstable", "2B", 2000000000, False),
      ("2b_stable", "2B", 2000000000, True),
      ("4b_unstable", "4B", 4000000000, False),
      ("4b_stable", "4B", 4000000000, True),
      ("10b_unstable", "10B", 10000000000, False),
      ("10b_stable", "10B", 10000000000, True),
  )
  def test_ours_large_scaling(
      self, scale_label: str, n_elems: int, is_stable: bool
  ):
    """Verifies and benchmarks hbm_sample_sort from 1B to 10B."""
    self._skip_unless_large_tpu_supported(n_elems)
    num_rows = n_elems // 128

    x = None
    out = None
    compiled_ours = None
    try:
      x = test_utils.make_stateless_10b_input(num_rows, is_stable=is_stable)
      jax.block_until_ready(x)
      in_checksum = np.asarray(test_utils.compute_large_checksum_on_device(x))
      ours_fn = jax.jit(
          lambda arr: hbm_sample_sort.hbm_sample_sort(
              arr, dimension=-1, is_stable=is_stable
          )
      )
      compiled_ours = ours_fn.lower(x).compile()
      out, ours_total_us = test_utils.measure_xprof_once_with_output(
          compiled_ours, x, event_filter_regex=None
      )
      # Release input buffer before streaming output verification at 10B scale.
      x = None
      compiled_ours = None
      gc.collect()
      inv_cnt, out_checksum = test_utils.verify_large_sorted_on_device(
          out, is_stable=is_stable
      )
      out_chk_np = np.asarray(out_checksum)
      inv_int = int(inv_cnt)
      print(
          f"[large_ours_verify] scale={scale_label} | stable={is_stable} |"
          f" inv_cnt={inv_int} | in_chk={in_checksum.tolist()} |"
          f" out_chk={out_chk_np.tolist()}",
          flush=True,
      )
      np.testing.assert_array_equal(in_checksum, out_chk_np)
      self.assertEqual(inv_int, 0)
      ours_s = ours_total_us / 1e6
      ours_ms = ours_total_us / 1e3
      print(
          f"[large_ours_sort] scale={scale_label} | stable={is_stable} |"
          f" status=PASS | duration_s={ours_s:.3f} |"
          f" ms={ours_ms:.2f}",
          flush=True,
      )
    finally:
      x = None
      out = None
      compiled_ours = None
      gc.collect()


if __name__ == "__main__":
  absltest.main()
