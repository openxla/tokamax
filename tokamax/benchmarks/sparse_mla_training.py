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
"""Benchmarks for unpaged training SparseMLA."""

from typing import Literal, cast

from absl import flags
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import tokamax
from tokamax._src.ops.sparse_mla import api as sparse_mla_api
from tokamax._src.ops.sparse_mla import training_arg_specs
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu as tpu_op
from tokamax.benchmarks import common

_TENSORBOARD_OUTPUT_ENV_VAR = flags.DEFINE_string(
    "tensorboard_output_env_var",
    "TENSORBOARD_OUTPUT_DIR",
    "Environment variable to use to retrieve TensorBoard output directory.",
)
_SKIP_IMPLEMENTATIONS = flags.DEFINE_list(
    "skip_implementations",
    [],
    "A comma-separated list of implementations to skip.",
)
_TIMING_METHOD = flags.DEFINE_enum(
    "timing_method",
    "hermetic_xprof",
    ("hermetic_xprof", "xprof", "wallclock"),
    "Timing method passed to `tokamax.benchmark` (`xprof` uploads traces).",
)

EXAMPLES = immutabledict.immutabledict({
    spec.name: spec.args
    for spec in training_arg_specs.ARG_SPECS
    if "primary" in spec.tags
})


class SparseMlaTrainingBenchmark(parameterized.TestCase):
  """Performance benchmarks for unpaged training SparseMLA."""

  def tearDown(self):
    super().tearDown()
    for arr in jax.live_arrays():
      arr.delete()
    jax.clear_caches()

  @parameterized.product(
      implementation=("mosaic_tpu",),
      benchmark_mode=("forward", "forward_and_vjp"),
      args_spec_name=tuple(EXAMPLES.keys()),
  )
  def test_sparse_mla_training(
      self, implementation, benchmark_mode, args_spec_name
  ):
    """Benchmarks training SparseMLA on TPU7x for a primary ArgSpec."""
    logging.info("device_kind=%s", jax.devices()[0].device_kind)

    if str(implementation) in _SKIP_IMPLEMENTATIONS.value:
      self.skipTest(
          f"Skipping implementation '{implementation}' as per"
          " --skip_implementations flag."
      )
    if (
        implementation == "mosaic_tpu"
        and not tpu_op.PallasMosaicTpuSparseMlaTraining().supported_on(
            jax.devices()[0]
        )
    ):
      self.skipTest("PallasMosaicTpuSparseMlaTraining requires TPU7x.")

    example = EXAMPLES[args_spec_name] | {"implementation": implementation}
    fn, args = tokamax.standardize_function(
        sparse_mla_api.sparse_mla_training,
        kwargs=example,
        mode=benchmark_mode,
    )
    fn = jax.jit(fn)
    method = cast(
        Literal["hermetic_xprof", "xprof", "wallclock"], _TIMING_METHOD.value
    )
    res = tokamax.benchmark(fn, args, method=method)

    if method == "wallclock":
      logging.info(
          "benchmark=%s/%s/%s wallclock_median_ms=%.3f",
          args_spec_name,
          implementation,
          benchmark_mode,
          res.median_evaluation_time_ms,
      )
    else:
      res_wallclock = tokamax.benchmark(fn, args, method="wallclock")
      logging.info(
          "benchmark=%s/%s/%s %s_median_ms=%.3f wallclock_median_ms=%.3f"
          " xprof_url=%s",
          args_spec_name,
          implementation,
          benchmark_mode,
          method,
          res.median_evaluation_time_ms,
          res_wallclock.median_evaluation_time_ms,
          res.metadata.get("xprof_url"),
      )

    common.write_tensorboard_logs(
        tensorboard_output=_TENSORBOARD_OUTPUT_ENV_VAR.value,
        value=res.evaluation_times_ms,
        metric_tag=(
            f"sparse_mla_training/{args_spec_name}/{implementation}"
            f"/{benchmark_mode}"
        ),
    )


if __name__ == "__main__":
  absltest.main()
