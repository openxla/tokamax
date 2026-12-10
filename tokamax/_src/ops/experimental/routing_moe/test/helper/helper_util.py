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
"""Shared setup, profiling, and timing helpers for the routing_moe tests."""

from collections.abc import Callable, Sequence
import dataclasses
import datetime
from typing import Any, Self

from absl import logging
from absl.testing import absltest
import jax
from jax.experimental import topologies
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmarking
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases


def _tpu_info_and_device_count(
    test_case: absltest.TestCase, topology: str | None
) -> tuple[extended_tpu_info.ExtendedTpuInfo, int]:
  """Returns `(tpu_info, device_count)` for live TPU or AOT `topology`."""
  if topology is None:
    if jax.default_backend() != "tpu":
      test_case.skipTest("Only supported on TPUs.")
    return extended_tpu_info.get_extended_tpu_info(), jax.device_count()
  if jax.default_backend() not in ("cpu", "tpu"):
    test_case.skipTest("TPU AOT compilation requires CPU or TPU backend.")
  devices = topologies.get_topology_desc(topology, platform="tpu").devices
  with jax.set_mesh(jax.sharding.Mesh(np.asarray(devices), ("x",))):
    return extended_tpu_info.get_extended_tpu_info(), len(devices)


def skip_unless_supported(
    test_case: absltest.TestCase,
    *,
    min_devices: int = 1,
    topology: str | None = None,
    case: helper_cases.Case | None = None,
) -> None:
  """Skips `test_case` unless platform, TPU, devices, and `case` match."""
  block_scaled_case = case is not None and case.shape.w_block_scaled
  if block_scaled_case and not block_scaled.is_available():
    test_case.skipTest("Block-scaled matmul is not available in OSS.")
  tpu_info, device_count = _tpu_info_and_device_count(test_case, topology)
  if tpu_info.generation < 6:
    test_case.skipTest("Only validated on TPU generation >= 6.")
  if device_count < min_devices:
    test_case.skipTest(f"Requires at least {min_devices} devices.")
  if block_scaled_case and not tpu_info.supports_block_scaled:
    test_case.skipTest("Block-scaled matmul requires TPU_8T or newer.")


def skip_unless_block_scaled_supported(
    test_case: absltest.TestCase, *, min_devices: int = 1
) -> None:
  """Skips `test_case` unless block-scaled matmul and TPU_8T+ are available."""
  if not block_scaled.is_available():
    test_case.skipTest("Block-scaled matmul is not available in OSS.")
  skip_unless_supported(test_case, min_devices=min_devices)
  if not extended_tpu_info.get_extended_tpu_info().supports_block_scaled:
    test_case.skipTest("Block-scaled matmul requires TPU_8T or newer.")


def check_reference_hbm(case: helper_cases.Case) -> None:
  """Skips the test if the unsharded reference exceeds per-core HBM."""
  # Unsharded references materialize several f32 copies of `[num_rows, hidden]`
  # temporaries on a single core.
  est_ref_bytes = 4 * 4 * case.num_rows * case.shape.hidden_size
  hbm_bytes = extended_tpu_info.get_extended_tpu_info().hbm_capacity_bytes
  if est_ref_bytes > hbm_bytes:
    raise absltest.SkipTest(
        f"Unsharded reference for {case.name} needs ~{est_ref_bytes / 1e9:.1f}"
        f" GB HBM, exceeding {hbm_bytes / 1e9:.1f} GB available."
    )


def _check_weight_dtype_supported(
    w_dtype: jnp.dtype | None,
    *,
    block_size: int | None,
    weight_only: bool,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> None:
  """Skips the test if `w_dtype` is unsupported on `tpu_info`."""
  if w_dtype is None:
    return
  if not tpu_info.is_dtype_supported(w_dtype):
    raise absltest.SkipTest(
        f"{w_dtype} weights are not supported on {tpu_info.chip_version}."
    )
  if weight_only or (
      block_size is not None and block_size < tpu_info.mxu_column_size
  ):
    return
  # TODO: Remove this skip once quantized-FP8 activation tests skip
  # directly.
  if (
      not jnp.issubdtype(w_dtype, jnp.integer)
      and tpu_info.preferred_quantized_matmul_dtype(w_dtype) is None
  ):
    raise absltest.SkipTest(
        f"{w_dtype} matmul is not supported on {tpu_info.chip_version}."
    )


def check_gmm_supported(
    case: helper_cases.Case,
    *,
    fused_up_and_down: bool = False,
    w_dtype: jax.typing.DTypeLike | None = None,
    weight_only: bool = False,
) -> None:
  """Skips the test if `case` uses features unsupported by `routing_gmm`.

  Args:
    case: The test case.
    fused_up_and_down: Whether the test only runs gate/up and down fused, which
      supports intermediate sizes that aren't a multiple of 256.
    w_dtype: Effective weight dtype when quantized, overriding `case.shape`.
    weight_only: Whether activations stay unquantized (`matmul_dtype=x.dtype`).
  """
  if case.local_intermediate_size % 256 != 0 and not fused_up_and_down:
    raise absltest.SkipTest(
        "TODO: Fix gmm/plan.py raising error if intermediate is not"
        " multiple of 256 even when up & down can be fused."
    )
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  if case.shape.w_block_scaled:
    if not block_scaled.is_available():
      raise absltest.SkipTest("Block-scaled matmul is not available in OSS.")
    if not tpu_info.supports_block_scaled:
      raise absltest.SkipTest("Block-scaled matmul requires TPU_8T or newer.")
  _check_weight_dtype_supported(
      case.shape.w_dtype if w_dtype is None else jnp.dtype(w_dtype),
      block_size=case.shape.w_quant_block_size,
      weight_only=weight_only,
      tpu_info=tpu_info,
  )


def check_moe_supported(
    case: helper_cases.Case,
    *,
    remote_scatter: bool = False,
    fused_up_and_down: bool = True,
) -> None:
  """Skips the test if `case` or the mesh layout is unsupported.

  Args:
    case: The test case.
    remote_scatter: Whether the test uses remote scatter, which is not yet
      supported with hybrid EP+TP sharding.
    fused_up_and_down: Whether the MoE layer runs gate/up and down fused, which
      supports intermediate sizes that aren't a multiple of 256. Defaults to
      True because MoE always supplies `w2` and fuses up/down by default.
  """
  check_gmm_supported(case, fused_up_and_down=fused_up_and_down)
  check_reference_hbm(case)
  if remote_scatter and case.sharding.ep > 1 and case.sharding.tp > 1:
    raise absltest.SkipTest(
        "TODO: Support remote_scatter with hybrid parallelism."
    )


def log_expert_load(
    name: str, group_sizes: jax.Array | np.ndarray, *, ep: int = 1
) -> None:
  """Logs the rows each expert receives, overall and per EP shard.

  Logs the max-to-mean rows per expert, then per shard its total rows and the
  min, 10th percentile, median, and max rows per expert.

  Args:
    name: Name of the test case.
    group_sizes: Rows routed to each global expert.
    ep: Number of EP shards, each serving a contiguous range of experts.
  """
  rows = np.asarray(group_sizes)
  parts = [f"max/mean rows per expert {rows.max() / rows.mean():.2f}x"]
  for shard, local in enumerate(np.split(rows, ep)):
    p10, p50 = np.percentile(local, [10, 50])
    parts.append(
        f"shard {shard}: {local.sum()} rows, per expert min {local.min()}"
        f" p10 {p10:.0f} p50 {p50:.0f} max {local.max()}"
    )
  logging.info("%s expert load: %s", name, "; ".join(parts))


class XprofTrace:
  """Context manager that captures an XProf session and logs trace links.

  Attributes:
    links: Markdown links to XProf and Percale populated on context exit.
  """

  links: str = ""

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
    del exc_type, exc_value, traceback


@dataclasses.dataclass(frozen=True)
class Timed:
  """Standardized function and arguments for XProf benchmarking.

  Attributes:
    fn: Standardized callable taking `args`.
    args: Positional device array arguments for `fn`.
  """

  fn: Callable[[Sequence[jax.Array]], Any]
  args: Sequence[jax.Array]

  @classmethod
  def create(cls, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Self:
    """Standardizes `fn(*args, **kwargs)` into a `Timed` instance."""
    return cls(*benchmarking.standardize_function(fn, *args, kwargs=kwargs))

  def latency_us(self) -> float:
    """Benchmarks `fn(args)` and returns the median latency in microseconds."""
    result = benchmarking.benchmark(self.fn, self.args, method="hermetic_xprof")
    return 1e3 * result.median_evaluation_time_ms

  def profile(self, *, trace: bool = True) -> tuple[Any, float]:
    """Runs `fn(args)` once under XProf for both numerics and latency.

    Args:
      trace: Whether to upload the XProf session and log its links.

    Returns:
      The output of `fn(args)`, to check numerics on, and its device time in
      microseconds.
    """
    compiled = jax.jit(self.fn).lower(self.args).compile()
    with benchmarking.XprofProfileSession(hermetic=not trace) as profile:
      out = jax.block_until_ready(compiled(self.args))
    return out, profile.total_op_time / datetime.timedelta(microseconds=1)

  def trace(self) -> str:
    """Runs `fn(args)` once under XProf and returns the trace links."""
    with XprofTrace() as xprof:
      jax.block_until_ready(jax.jit(self.fn)(self.args))
    return xprof.links
