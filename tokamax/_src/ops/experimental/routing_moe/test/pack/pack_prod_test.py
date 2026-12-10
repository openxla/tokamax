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
"""Production-shape numerics and benchmarks for input_pack."""

import inspect

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.pack import pack_test_lib

jax.config.parse_flags_with_absl()


def _gbps(total_bytes: int, latency_us: float) -> float:
  """Returns achieved memory bandwidth in GB/s."""
  return (total_bytes / (latency_us * 1e-6)) / 1e9


class InputPackProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      batch_size=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_benchmark_input_pack_sweep(
      self, batch_size: int, dtype: jax.typing.DTypeLike
  ):
    dim_size = 4096
    tile_sizes = [None, 64, 128, 256, 512]
    dtype_obj = jnp.dtype(dtype)
    total_bytes = 2 * batch_size * dim_size * dtype_obj.itemsize

    # Input in XLA's default layout, as for a jit parameter.
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype_obj, seed=0
    )

    # Unwrap top-level compiler options so it can be re-wrapped in jax.jit.
    xla = helper_util.Timed.create(
        inspect.unwrap(helper_reference.reference_input_pack), case.x
    )
    xla_us = xla.latency_us()

    timed_by_tile = {
        tile_size: helper_util.Timed.create(
            kernel.input_pack,
            case.x,
            plan=pack_plan.InputPackPlan(tile_rows=tile_size),
        )
        for tile_size in tile_sizes
    }
    case.assert_close(timed_by_tile[None].fn(timed_by_tile[None].args))
    tile_us = {
        tile_size: timed.latency_us()
        for tile_size, timed in timed_by_tile.items()
    }

    logging.info(
        "BENCHMARK dtype=%s batch=%4d dim=%4d | xla_reshape=%.2f us"
        " (%.1f GB/s) | auto=%.2f us (%.1f GB/s) %s | ts64=%.2f us"
        " (%.1f GB/s) | ts128=%.2f us (%.1f GB/s) | ts256=%.2f us"
        " (%.1f GB/s) | ts512=%.2f us (%.1f GB/s)",
        dtype_obj.name,
        batch_size,
        dim_size,
        xla_us,
        _gbps(total_bytes, xla_us),
        tile_us[None],
        _gbps(total_bytes, tile_us[None]),
        timed_by_tile[None].trace(),
        tile_us[64],
        _gbps(total_bytes, tile_us[64]),
        tile_us[128],
        _gbps(total_bytes, tile_us[128]),
        tile_us[256],
        _gbps(total_bytes, tile_us[256]),
        tile_us[512],
        _gbps(total_bytes, tile_us[512]),
    )

  @parameterized.product(
      batch_size=[100, 257, 500, 777, 1000, 1500, 2050, 4100, 8200],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_benchmark_input_pack_ragged(
      self, batch_size: int, dtype: jax.typing.DTypeLike
  ):
    # Batches that are not a multiple of the tile size. The measured time is
    # the total device time of the jitted function, so it includes any XLA
    # pad/slice/relayout ops around the kernel. The input is in XLA's default
    # layout.
    dim_size = 4096
    dtype_obj = jnp.dtype(dtype)
    total_bytes = 2 * batch_size * dim_size * dtype_obj.itemsize
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype_obj, seed=0
    )

    # Unwrap top-level compiler options so it can be re-wrapped in jax.jit.
    xla = helper_util.Timed.create(
        inspect.unwrap(helper_reference.reference_input_pack), case.x
    )
    pack = helper_util.Timed.create(kernel.input_pack, case.x)
    case.assert_close(pack.fn(pack.args))

    xla_us = xla.latency_us()
    pack_us = pack.latency_us()
    logging.info(
        "BENCHMARK_RAGGED dtype=%s batch=%4d dim=%4d | xla_reshape=%.2f us"
        " (%.1f GB/s) | input_pack=%.2f us (%.1f GB/s) %s",
        dtype_obj.name,
        batch_size,
        dim_size,
        xla_us,
        _gbps(total_bytes, xla_us),
        pack_us,
        _gbps(total_bytes, pack_us),
        pack.trace(),
    )
    # Both can tie at integer-microsecond timer resolution on tiny batches.
    self.assertLessEqual(pack_us, xla_us)

  @parameterized.product(
      batch_size=[
          *[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
          *[100, 257, 500, 777, 1000, 1500, 2050, 4100, 8200],
      ],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_benchmark_input_pack_quantized(
      self, batch_size: int, dtype: jax.typing.DTypeLike
  ):
    # Same aligned and ragged batches as the unquantized benchmarks. The
    # unquantized `input_pack` of the same input is the baseline.
    dim_size = 4096
    block_sizes = (256, 512, 1024, 4096)
    dtype_obj = jnp.dtype(dtype)
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype_obj, seed=0
    )

    pack = helper_util.Timed.create(kernel.input_pack, case.x)
    _, pack_us = pack.profile(trace=False)

    quant_us = {}
    for block_size in block_sizes:
      out_fmt = out_format_lib.ActivationFormat(
          dtype=jnp.float8_e4m3fn,
          quant=out_format_lib.Subchannel(block_size=block_size),
      )
      timed = helper_util.Timed.create(kernel.input_pack, case.x, out_fmt)
      actual, quant_us[block_size] = timed.profile(trace=block_size == 4096)
      pack_test_lib.PackCase(case.x, out_fmt).assert_close(actual)
    logging.info(
        "BENCHMARK_QUANT dtype=%s batch=%4d dim=%4d | input_pack=%.2f us"
        " | bs256=%.2f us (%.2fx) | bs512=%.2f us (%.2fx)"
        " | bs1024=%.2f us (%.2fx) | bs4096=%.2f us (%.2fx)",
        dtype_obj.name,
        batch_size,
        dim_size,
        pack_us,
        quant_us[256],
        quant_us[256] / pack_us,
        quant_us[512],
        quant_us[512] / pack_us,
        quant_us[1024],
        quant_us[1024] / pack_us,
        quant_us[4096],
        quant_us[4096] / pack_us,
    )


if __name__ == "__main__":
  absltest.main()
