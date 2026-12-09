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
"""Unit tests for Pallas Mosaic TPU Splash Attention common utilities."""

import types

from absl.testing import absltest
from absl.testing import parameterized
from tokamax._src.ops.splash_attention import base
from tokamax._src.ops.splash_attention import pallas_mosaic_tpu_common as common
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib


class PallasMosaicTpuCommonTest(parameterized.TestCase):

  @parameterized.parameters(
      (8192, 2048, 128, 2048),
      (1536, 1024, 128, 768),
      (1152, 1024, 128, 384),
      (896, 1024, 128, 896),
      (640, 1024, 128, 640),
      (384, 1024, 128, 384),
      (384, 512, 256, 128),
      (1032, 1024, 128, 128),
      (64, 1024, 128, 128),
  )
  def test_largest_divisor_tile(self, seq_len, max_tile, step, expected):
    self.assertEqual(
        common.largest_divisor_tile(seq_len, max_tile, step=step), expected
    )

  @parameterized.parameters(
      (mask_lib.CausalMask(shape=(128, 128), offset=0), True),
      (mask_lib.CausalMask(shape=(128, 128), offset=16), False),
      (mask_lib.FullMask(_shape=(128, 128)), False),
      (base.CAUSAL_MASK, True),
      (base.Mask(is_causal=True, offset=1), False),
      (base.FULL_MASK, False),
  )
  def test_is_causal_zero_offset(self, mask, expected):
    self.assertEqual(common.is_causal_zero_offset(mask), expected)


if __name__ == "__main__":
  absltest.main()
