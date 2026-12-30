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
"""Unit tests for InputPackSpec."""

import dataclasses

from absl.testing import absltest
import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.pack import spec as pack_spec_lib


def _make_spec(
    batch_size: int = 128,
    dim_size: int = 1024,
    *,
    in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_format: out_format_lib.ActivationFormat | None = None,
) -> pack_spec_lib.InputPackSpec:
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=in_dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  return pack_spec_lib.InputPackSpec.create(
      batch_size=batch_size,
      dim_size=dim_size,
      in_dtype=in_dtype,
      out_format=resolved_format,
  )


class InputPackSpecTest(absltest.TestCase):

  def test_unquantized_spec(self):
    pack_spec = _make_spec(128, 1024, in_dtype=jnp.bfloat16)
    self.assertEqual(pack_spec.batch_size, 128)
    self.assertEqual(pack_spec.dim_size, 1024)
    self.assertEqual(pack_spec.in_dtype, jnp.dtype(jnp.bfloat16))
    self.assertEqual(pack_spec.out_dtype, jnp.dtype(jnp.bfloat16))
    self.assertIsNone(pack_spec.out_quant)
    self.assertEqual(
        pack_spec.out_spec,
        tensor_spec.ActivationSpec(
            row_size=128,
            col_size=1024,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
        ),
    )

  def test_quantized_spec(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=256),
    )
    pack_spec = _make_spec(64, 1024, in_dtype=jnp.bfloat16, out_format=fmt)
    self.assertEqual(pack_spec.out_dtype, jnp.dtype(jnp.float8_e4m3fn))
    self.assertEqual(
        pack_spec.out_quant,
        tensor_spec.SubchannelQuantSpec(
            block_size=256,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

  def test_auto_quant_resolves_to_per_row_replicated_scale(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    pack_spec = _make_spec(32, 2048, in_dtype=jnp.float32, out_format=fmt)
    self.assertEqual(
        pack_spec.out_quant,
        tensor_spec.SubchannelQuantSpec(
            block_size=2048,
            is_replicated_scale=True,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

  def test_rejects_invalid_shapes(self):
    base = _make_spec(32, 1024)
    with self.assertRaisesRegex(ValueError, "batch_size must be non-negative"):
      _make_spec(-1, 1024)
    with self.assertRaisesRegex(ValueError, "dim_size must be positive"):
      _make_spec(32, 0)
    with self.assertRaisesRegex(ValueError, "must match input shape"):
      dataclasses.replace(
          base,
          out_spec=dataclasses.replace(base.out_spec, row_size=16),
      )
    with self.assertRaisesRegex(ValueError, "must match input shape"):
      dataclasses.replace(
          base,
          out_spec=dataclasses.replace(base.out_spec, col_size=512),
      )

  def test_rejects_unsupported_dtype_and_quant(self):
    with self.assertRaisesRegex(
        NotImplementedError, "dtype conversion without quantization"
    ):
      _make_spec(
          32,
          1024,
          in_dtype=jnp.bfloat16,
          out_format=out_format_lib.ActivationFormat(dtype=jnp.float32),
      )
    with self.assertRaisesRegex(
        NotImplementedError,
        "only quantizes bfloat16 or float32 to float8_e4m3fn",
    ):
      _make_spec(
          32,
          1024,
          in_dtype=jnp.int8,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
          ),
      )
    with self.assertRaisesRegex(
        NotImplementedError,
        "only quantizes bfloat16 or float32 to float8_e4m3fn",
    ):
      _make_spec(
          32,
          1024,
          in_dtype=jnp.bfloat16,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.int8, quant=out_format_lib.auto_quant
          ),
      )
    with self.assertRaisesRegex(
        NotImplementedError,
        "no output quantization, SubchannelQuantSpec, or"
        " CompactBlockScaledQuantSpec",
    ):
      _make_spec(
          32,
          1024,
          in_dtype=jnp.bfloat16,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.LaneStrided(block_col_size=1024),
          ),
      )

  def test_block_scaled_spec_validation(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    for decontiguize in (False, True):
      pack_spec = _make_spec(
          64,
          5120,
          in_dtype=jnp.bfloat16,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.BlockScaled(decontiguize=decontiguize),
          ),
      )
      self.assertEqual(
          pack_spec.out_quant,
          tensor_spec.CompactBlockScaledQuantSpec(decontiguize=decontiguize),
      )
      self.assertEqual(pack_spec.out_spec.num_logical_chunks, 10)
      self.assertEqual(pack_spec.out_spec.num_scale_chunks, 1)
    with self.assertRaisesRegex(NotImplementedError, "block-scale quantizes"):
      _make_spec(
          64,
          512,
          in_dtype=jnp.float32,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.BlockScaled(decontiguize=False),
          ),
      )
    with self.assertRaisesRegex(ValueError, "multiple of 512"):
      _make_spec(
          64,
          768,
          in_dtype=jnp.bfloat16,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.BlockScaled(decontiguize=False),
          ),
      )


if __name__ == "__main__":
  absltest.main()
