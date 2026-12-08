# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Benchmarks for experimental RWKV-7 (DPLR Delta Rule)."""

# Dimensions.
#   B      batch size
#   T      sequence length
#   H      number of attention heads
#   K      key head dimension
#   V      value head dimension

from absl import flags
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import tokamax
from tokamax._src import numerics
from tokamax._src.ops.experimental.rwkv7 import api as rwkv7_api
from tokamax._src.ops.experimental.rwkv7 import arg_specs as rwkv7_specs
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
_CHUNK_SIZE_OVERRIDE = flags.DEFINE_integer(
    "chunk_size_override",
    0,
    "If positive, overrides chunk_size across all benchmarked specs.",
)

EXAMPLES = immutabledict.immutabledict({
    spec.name: spec.args
    for spec in rwkv7_specs.ARG_SPECS
    if "primary" in spec.tags
})


def _make_example(args_spec_name: str, implementation: str):
  """Initializes one valid RWKV-7 benchmark input."""
  example = dict(EXAMPLES[args_spec_name])
  if _CHUNK_SIZE_OVERRIDE.value > 0:
    example["chunk_size"] = _CHUNK_SIZE_OVERRIDE.value
  example["implementation"] = implementation
  return numerics.random_initialize(example)


class Rwkv7Benchmark(parameterized.TestCase):
  """Performance benchmarks for RWKV-7 XLA and Mosaic implementations."""

  @parameterized.product(
      implementation=("xla", "mosaic"),
      benchmark_mode=("forward", "forward_and_vjp"),
      args_spec_name=tuple(EXAMPLES.keys()),
  )
  def test_rwkv7(self, implementation, benchmark_mode, args_spec_name):
    """Benchmarks one RWKV-7 implementation and training workload."""
    device_kind = jax.devices()[0].device_kind
    logging.info("device_kind=%s", device_kind)

    if implementation in _SKIP_IMPLEMENTATIONS.value:
      self.skipTest(
          f"Skipping implementation '{implementation}' as per"
          " --skip_implementations flag."
      )
    if jax.default_backend() != "tpu" and implementation == "mosaic":
      self.skipTest("Mosaic TPU implementation is only supported on TPU.")

    example = _make_example(args_spec_name, implementation)
    chunk_size = example["chunk_size"]
    try:
      fn, args = tokamax.standardize_function(
          rwkv7_api.rwkv7_delta_rule,
          kwargs=example,
          mode=benchmark_mode,
      )
      fn = jax.jit(fn)
      result = tokamax.benchmark(fn, args)
    except NotImplementedError as exc:
      self.skipTest(str(exc))

    median_ms = result.median_evaluation_time_ms
    logging.info(
        "BENCH device=%s spec=%s chunk_size=%d impl=%s mode=%s"
        " median_time_ms=%.4f",
        device_kind,
        args_spec_name,
        chunk_size,
        implementation,
        benchmark_mode,
        median_ms,
    )
    common.write_tensorboard_logs(
        tensorboard_output=_TENSORBOARD_OUTPUT_ENV_VAR.value,
        value=result.evaluation_times_ms,
        metric_tag=(
            f"rwkv7/{args_spec_name}/{implementation}/{benchmark_mode}"
        ),
    )


if __name__ == "__main__":
  absltest.main()
