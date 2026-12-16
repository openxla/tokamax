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
"""Unit tests for VMEM compact/large layout conversions in layout_util."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()

_LANES = 128


def _random_bits(shape: tuple[int, ...], dtype: jnp.dtype) -> jax.Array:
  """Returns an array of `dtype` with random bit patterns."""
  uint_dtype = layout_util.get_uint_dtype(dtype.itemsize)
  bits = np.random.default_rng(0).integers(
      0, np.iinfo(uint_dtype).max, size=shape, dtype=uint_dtype, endpoint=True
  )
  return helper_bitcast.bitcast(jnp.asarray(bits), dtype)


def _store_and_load(
    x: jax.Array, stride: int, *, out_dtype: jnp.dtype | None = None
) -> tuple[jax.Array, jax.Array]:
  """Stores `x` in compact layout with `stride` chunks, then loads it back."""
  rows, cols = x.shape
  target_dtype = x.dtype if out_dtype is None else out_dtype
  packing = layout_util.get_packing(target_dtype)

  def _kernel(
      x_ref: hijax.TransformedRef,
      compact_ref: hijax.TransformedRef,
      large_ref: hijax.TransformedRef,
  ) -> None:
    layout_util.store_large_to_compact(compact_ref, x_ref[...])
    large_ref[...] = layout_util.load_compact_to_large(compact_ref, cols)

  return pl.kernel(
      _kernel,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      out_type=(
          pltpu.VMEM((rows, stride, packing, _LANES), target_dtype),
          pltpu.VMEM((rows, cols), target_dtype),
      ),
  )(pltpu.with_memory_space_constraint(x, pltpu.VMEM))


class CompactLayoutTest(parameterized.TestCase):

  def setUp(self) -> None:
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn],
      rows=[8, 16],
      extra_stride=[0, 1],
  )
  def test_store_matches_layout_and_load_round_trips(
      self, dtype: jax.typing.DTypeLike, rows: int, extra_stride: int
  ):
    dtype = jnp.dtype(dtype)
    packing = layout_util.get_packing(dtype)
    blocks = 2
    x = _random_bits((rows, blocks * packing * _LANES), dtype)

    compact, large = jax.jit(_store_and_load, static_argnums=1)(
        x, blocks + extra_stride
    )

    # Element (r, (i * packing + p) * lanes + l) lives at compact[r, i, p, l].
    expected = np.asarray(x).reshape(rows, blocks, packing, _LANES)
    helper_assert.assert_bit_exact(np.asarray(compact)[:, :blocks], expected)
    helper_assert.assert_bit_exact(large, x)

  @parameterized.named_parameters(
      dict(testcase_name="bf16_384", dtype=jnp.bfloat16, cols=384),
      dict(testcase_name="fp8_128", dtype=jnp.float8_e4m3fn, cols=128),
  )
  def test_store_and_load_padded_compact_round_trips(
      self, dtype: jax.typing.DTypeLike, cols: int
  ):
    dtype = jnp.dtype(dtype)
    rows = 8
    packing = layout_util.get_packing(dtype)
    chunk_cols = packing * _LANES
    blocks = (cols + chunk_cols - 1) // chunk_cols
    x = _random_bits((rows, cols), dtype)

    compact, large = jax.jit(_store_and_load, static_argnums=1)(x, blocks + 1)

    pad_cols = blocks * chunk_cols - cols
    padded = np.pad(np.asarray(x), ((0, 0), (0, pad_cols)))
    expected = padded.reshape(rows, blocks, packing, _LANES)
    helper_assert.assert_bit_exact(np.asarray(compact)[:, :blocks], expected)
    helper_assert.assert_bit_exact(large, x)

  @parameterized.named_parameters(
      dict(testcase_name="rows8_exact", rows=8, cols=512),
      dict(testcase_name="rows16_padded", rows=16, cols=384),
  )
  def test_store_f32_to_bf16_matches_cast(self, rows: int, cols: int):
    x = jax.random.normal(jax.random.key(0), (rows, cols), jnp.float32)
    dst_dtype = jnp.dtype(jnp.bfloat16)
    packing = layout_util.get_packing(dst_dtype)
    chunk_cols = packing * _LANES
    blocks = (cols + chunk_cols - 1) // chunk_cols

    compact, large = jax.jit(
        lambda a: _store_and_load(a, blocks + 1, out_dtype=dst_dtype)
    )(x)

    expected_large = x.astype(dst_dtype)
    pad_cols = blocks * chunk_cols - cols
    padded = np.pad(np.asarray(expected_large), ((0, 0), (0, pad_cols)))
    expected_compact = padded.reshape(rows, blocks, packing, _LANES)
    helper_assert.assert_bit_exact(
        np.asarray(compact)[:, :blocks], expected_compact
    )
    helper_assert.assert_bit_exact(large, expected_large)

  @parameterized.named_parameters(
      dict(
          testcase_name="s32_to_s8",
          src_dtype=jnp.int32,
          dst_dtype=jnp.int8,
          cols=512,
      ),
      dict(
          testcase_name="bf16_to_f32",
          src_dtype=jnp.bfloat16,
          dst_dtype=jnp.float32,
          cols=256,
      ),
      dict(
          testcase_name="f32_to_fp8",
          src_dtype=jnp.float32,
          dst_dtype=jnp.float8_e4m3fn,
          cols=512,
      ),
  )
  def test_store_unsupported_dtype_conversion_raises(
      self,
      src_dtype: jax.typing.DTypeLike,
      dst_dtype: jax.typing.DTypeLike,
      cols: int,
  ):
    src_dtype, dst_dtype = jnp.dtype(src_dtype), jnp.dtype(dst_dtype)
    x = jnp.zeros((8, cols), src_dtype)
    packing = layout_util.get_packing(dst_dtype)
    blocks = (cols + packing * _LANES - 1) // (packing * _LANES)
    with self.assertRaisesRegex(
        NotImplementedError,
        "store_large_to_compact only supports matching dtypes",
    ):
      jax.jit(lambda a: _store_and_load(a, blocks, out_dtype=dst_dtype))(x)


class LanePackingTest(parameterized.TestCase):

  @parameterized.product(
      num_split=[1, 5, 130],
      broadcast_size=[1, 256],
  )
  def test_concat_and_split_along_lane_round_trip(
      self, num_split: int, broadcast_size: int
  ):
    rows = 8
    inputs = [
        jax.random.normal(jax.random.key(i), (rows, 1), jnp.float32)
        for i in range(num_split)
    ]

    def _round_trip(vals):
      packed = layout_util.concat_along_lane(vals, lanesize=_LANES)
      return layout_util.split_along_lane(
          packed,
          num_split,
          is_replicated=False,
          broadcast_size=broadcast_size,
          lanesize=_LANES,
      )

    outputs = jax.jit(_round_trip)(inputs)
    for expected, actual in zip(inputs, outputs, strict=True):
      self.assertEqual(actual.shape, (rows, broadcast_size))
      helper_assert.assert_bit_exact(
          actual,
          np.broadcast_to(np.asarray(expected), (rows, broadcast_size)),
      )

  @parameterized.parameters(1, 128, 256)
  def test_split_along_lane_replicated(self, broadcast_size: int):
    rows = 8
    scale = jax.random.normal(jax.random.key(0), (rows, 1), jnp.float32)
    packed = jnp.broadcast_to(scale, (rows, _LANES))
    outputs = jax.jit(
        lambda x: layout_util.split_along_lane(
            x,
            1,
            is_replicated=True,
            broadcast_size=broadcast_size,
            lanesize=_LANES,
        )
    )(packed)
    self.assertLen(outputs, 1)
    self.assertEqual(outputs[0].shape, (rows, broadcast_size))
    helper_assert.assert_bit_exact(
        outputs[0],
        np.broadcast_to(np.asarray(scale), (rows, broadcast_size)),
    )

  def test_split_along_lane_masks_other_lanes(self):
    rows = 8
    scale = jax.random.normal(jax.random.key(0), (rows, 1), jnp.float32)
    packed = (
        jnp.full((rows, _LANES), 99.0, dtype=jnp.float32).at[:, :1].set(scale)
    )
    outputs = jax.jit(
        lambda x: layout_util.split_along_lane(
            x, 1, is_replicated=False, broadcast_size=256, lanesize=_LANES
        )
    )(packed)
    self.assertLen(outputs, 1)
    self.assertEqual(outputs[0].shape, (rows, 256))
    helper_assert.assert_bit_exact(
        outputs[0],
        np.broadcast_to(np.asarray(scale), (rows, 256)),
    )


if __name__ == "__main__":
  absltest.main()
