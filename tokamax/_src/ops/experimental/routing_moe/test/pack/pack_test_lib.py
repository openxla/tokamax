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
"""Input preparation and reference validation for input_pack tests."""

import dataclasses
from typing import Self

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import test_utils
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference

QUANT_OUT_FORMAT = out_format_lib.ActivationFormat(
    dtype=jnp.float8_e4m3fn,
    quant=out_format_lib.Subchannel(block_size=out_format_lib.tile_size),
)


def random_input(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
  """Returns a random array of `dtype`, including integer and fp8 dtypes."""
  dtype = jnp.dtype(dtype)
  if jnp.issubdtype(dtype, jnp.integer):
    info = jnp.iinfo(dtype)
    return jax.random.randint(key, shape, info.min, info.max, dtype=dtype)
  return jax.random.normal(key, shape, jnp.float32).astype(dtype)


def _as_uint(x: jax.Array) -> np.ndarray:
  """Returns a same-width unsigned integer view of `x` on the host."""
  arr = np.asarray(x)
  uint_dtype = np.dtype(layout_util.get_uint_dtype(arr.dtype.itemsize))
  return arr.view(uint_dtype)


def assert_bitwise_equal(actual: jax.Array, expected: jax.Array) -> None:
  """Asserts that `actual` and `expected` have identical shapes and bits."""
  test_utils.assert_trees_all_close(
      _as_uint(actual), _as_uint(expected), rtol=0.0, atol=0.0
  )


def split_data_and_scales(
    actual: arg.ActivationWrapper[jax.Array],
) -> tuple[np.ndarray, np.ndarray]:
  """Splits compact `actual` into 2D data and 2D f32 block scales."""
  # Scales are read on the host because a device-side bitcast of the fp8 array
  # rewrites f32 scale bytes that match the fp8 NaN bit pattern.
  actual_np = np.asarray(actual.data)
  num_logical_chunks = actual.spec.num_logical_chunks
  payload = actual_np[:, :num_logical_chunks]
  data = payload.reshape(layout_util.to_large_shape(payload.shape))
  scale_chunks = actual_np[:, num_logical_chunks:]
  # Each lane across the trailing scale chunks stores one block's f32 scale,
  # packed along the `packing` axis.
  scales = np.ascontiguousarray(scale_chunks.transpose(0, 1, 3, 2)).view(
      np.float32
  )
  return data, scales.reshape(data.shape[0], -1)


@dataclasses.dataclass(frozen=True)
class PackCase:
  """Prepared input and reference checks for one `input_pack` test case.

  Attributes:
    x: `[batch_size, dim_size]` 2D activation input.
    out_format: Optional target output format for `input_pack`.
  """

  x: jax.Array
  out_format: out_format_lib.ActivationFormat | None = None

  @property
  def expected_spec(self) -> spec_lib.ActivationSpec:
    """Expected `ActivationSpec` of the packed output."""
    rows, cols = self.x.shape
    resolved = out_format_lib.ResolvedActivationFormat.create(
        self.out_format,
        default_dtype=self.x.dtype,
        default_quant=out_format_lib.ResolvedSubchannel(
            block_size=out_format_lib.tile_size
        ),
    )
    quant = out_format_lib.to_quant_spec(resolved.quant, tile_col_size=cols)
    return spec_lib.ActivationSpec(
        row_size=rows, col_size=cols, dtype=resolved.dtype, quant=quant
    )

  @property
  def expected(self) -> arg.ActivationWrapper[jax.Array]:
    """Reference packed activation in pure XLA."""
    spec = self.expected_spec
    return helper_reference.xla_input_pack(
        self.x, out_dtype=spec.dtype, quant=spec.quant
    )

  def assert_close(self, actual: arg.ActivationWrapper[jax.Array]) -> None:
    """Asserts that `actual` matches the XLA reference for `out_format`."""
    spec = self.expected_spec
    if actual.scale is not None:
      raise AssertionError(f"Expected scale=None, got {actual.scale!r}.")
    if actual.spec != spec:
      raise AssertionError(f"Expected spec {spec}, got {actual.spec}.")
    match spec.quant:
      case None:
        assert_bitwise_equal(actual.data, self.expected.data)
      case spec_lib.SubchannelQuantSpec() as quant:
        data, scales = split_data_and_scales(actual)
        if quant.is_replicated_scale:
          scale_u32 = np.ascontiguousarray(scales).view(np.uint32)
          expected_u32 = np.broadcast_to(
              scale_u32[:, :1], (self.x.shape[0], 128)
          )
          test_utils.assert_trees_all_close(
              scale_u32, expected_u32, rtol=0.0, atol=0.0
          )
        _, cols = self.x.shape
        num_blocks = (cols + quant.block_size - 1) // quant.block_size
        col_scales = np.repeat(
            scales[:, :num_blocks], quant.block_size, axis=1
        )[:, :cols]
        dequant = data.astype(np.float32) * col_scales
        test_utils.assert_trees_all_close(
            dequant, np.asarray(self.x, np.float32), rtol=0.07, atol=1e-4
        )
      case _:
        raise NotImplementedError(f"Unsupported quant spec: {spec.quant}")

  @classmethod
  def make_case(
      cls,
      batch_size: int,
      dim_size: int,
      *,
      dtype: jax.typing.DTypeLike = jnp.bfloat16,
      out_format: out_format_lib.ActivationFormat | None = None,
      seed: int = 0,
  ) -> Self:
    """Generates random `(batch_size, dim_size)` input of `dtype`."""
    x = random_input(
        jax.random.key(seed), (batch_size, dim_size), jnp.dtype(dtype)
    )
    return cls(x=x, out_format=out_format)
