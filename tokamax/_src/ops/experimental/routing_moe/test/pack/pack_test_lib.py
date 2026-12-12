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
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast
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


def split_data_and_scales(
    actual: arg.ActivationWrapper[jax.Array],
) -> tuple[np.ndarray, np.ndarray]:
  """Splits compact `actual` into 2D data and 2D f32 block scales."""
  uint_dtype = layout_util.get_uint_dtype(actual.data.dtype.itemsize)
  raw_u = helper_bitcast.bitcast(actual.data, uint_dtype)
  num_logical_chunks = actual.spec.num_logical_chunks
  payload = helper_bitcast.bitcast(
      raw_u[:, :num_logical_chunks], actual.data.dtype
  )
  rows, cols = actual.spec.large_shape
  data = payload.reshape(rows, -1)[:, :cols]
  scale_chunks = raw_u[:, num_logical_chunks:]
  # Each lane across the trailing scale chunks stores one block's f32 scale,
  # packed along the `packing` axis.
  scales = helper_bitcast.bitcast(scale_chunks.swapaxes(-2, -1), jnp.float32)
  return np.asarray(data), np.asarray(scales).reshape(data.shape[0], -1)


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
    return helper_reference.reference_input_pack(self.x, self.out_format)

  def assert_close(self, actual: arg.ActivationWrapper[jax.Array]) -> None:
    """Asserts that `actual` matches the XLA reference for `out_format`."""
    spec = self.expected_spec
    if actual.scale is not None:
      raise AssertionError(f"Expected scale=None, got {actual.scale!r}.")
    if actual.spec != spec:
      raise AssertionError(f"Expected spec {spec}, got {actual.spec}.")
    match spec.quant:
      case None:
        helper_assert.assert_bit_exact(actual.data, self.expected.data)
      case spec_lib.SubchannelQuantSpec() as quant:
        helper_assert.assert_bit_exact(actual.data, self.expected.data)
        data, scales = split_data_and_scales(actual)
        if quant.is_replicated_scale:
          expected_scales = np.broadcast_to(
              scales[:, :1], (self.x.shape[0], 128)
          )
          helper_assert.assert_bit_exact(scales, expected_scales)
        _, cols = self.x.shape
        num_blocks = (cols + quant.block_size - 1) // quant.block_size
        col_scales = np.repeat(
            scales[:, :num_blocks], quant.block_size, axis=1
        )[:, :cols]
        dequant = data.astype(np.float32) * col_scales
        helper_assert.assert_close(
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
