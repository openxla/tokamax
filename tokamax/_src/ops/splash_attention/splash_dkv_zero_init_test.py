# Copyright 2026 The Tokamax Authors.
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
"""Tests for SplashAttention dKV schedules that omit empty KV rows."""

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib

_B = 128  # Block size and head dim.


def _num_active(info: mask_info_lib.MaskInfo) -> int:
  assert info.num_active_blocks is not None
  return int(info.num_active_blocks[0])


class SplashDkvZeroInitTest(parameterized.TestCase):
  """Tests active-only dKV MaskInfo schedules."""

  def test_static_mask_omits_empty_kv_rows_in_dkv(self):
    mask_np = np.zeros((512, 1024), dtype=bool)
    mask_np[:, :384] = True
    mask = mask_lib.NumpyMask(mask_np)
    # Default `omit_empty_dkv_rows=False` visits every KV row.
    legacy, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True
    )
    self.assertEqual(_num_active(legacy), 17)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:17]), range(8))
    z, p = np.zeros((2, 4), np.int32), np.full((2, 4), -1, np.int32)
    # pylint: disable=protected-access
    rows0, *_, n0 = mask_info_lib._generate_shard_metadata(z, p, True, True)
    # pylint: enable=protected-access
    assert rows0 is not None
    self.assertEqual((n0, set(rows0.tolist())), (4, set(range(4))))
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    n = _num_active(dkv_info)
    self.assertEqual(n, 12)
    self.assertCountEqual(set(np.asarray(dkv_info.active_rows)[:n]), {0, 1, 2})
    self.assertTrue(np.all(np.asarray(dkv_info.block_mask)[:n] > 0))
    # 2 of 4 KV rows active: 1 empty row is padded for 3-row DMA spacing.
    mask_m2 = mask_lib.NumpyMask(
        np.pad(np.ones((512, 256), bool), ((0, 0), (0, 256)))
    )
    dkv_m2, _ = mask_info_lib.process_mask_dkv(
        mask_m2, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(_num_active(dkv_m2), 2 * 4 + 1)

  def test_dynamic_mask_omits_empty_kv_rows_in_dkv(self):
    dyn_dkv = mask_info_lib.process_dynamic_mask_dkv
    mask_np = np.zeros((256, 1024), dtype=bool)
    for kv_blk in (1, 3, 5):
      mask_np[:, kv_blk * _B : (kv_blk + 1) * _B] = True
    legacy = dyn_dkv(jnp.asarray(mask_np), (_B, _B))
    self.assertEqual(_num_active(legacy), 11)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:11]), range(8))
    z1 = jnp.zeros((256, _B), dtype=bool)
    self.assertEqual(_num_active(dyn_dkv(z1, (_B, _B))), 1)
    dkv_info = dyn_dkv(jnp.asarray(mask_np), (_B, _B), omit_empty_dkv_rows=True)
    n = _num_active(dkv_info)
    self.assertEqual(n, 6)
    rows = np.asarray(dkv_info.active_rows)[:n]
    cols = np.asarray(dkv_info.active_cols)[:n]
    np.testing.assert_array_equal(rows, [1, 1, 3, 3, 5, 5])
    np.testing.assert_array_equal(cols, [0, 1, 0, 1, 0, 1])
    m4 = jnp.zeros((256, 512), dtype=bool).at[:, :_B].set(True)
    dkv_1of4 = dyn_dkv(m4, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1of4), 4)
    self.assertCountEqual(set(np.asarray(dkv_1of4.active_rows)[:4]), {0, 1, 2})
    m2 = jnp.zeros((256, 256), dtype=bool).at[:, :_B].set(True)
    dkv_2blk = dyn_dkv(m2, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_2blk), 2)
    np.testing.assert_array_equal(np.asarray(dkv_2blk.active_rows)[:2], [0, 0])
    dkv_1blk = dyn_dkv(z1, (_B, _B), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1blk), 0)

  def test_dkv_q_blocks_are_contiguous_with_empty_kv_rows(self):
    mask_np = np.zeros((256, 1024), dtype=bool)
    mask_np[:128, :256] = True
    mask_np[128:256, 256:384] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertTrue(mask_info_lib.dkv_q_blocks_are_contiguous(dkv_info, 2))
    self.assertTrue(mask_info_lib.dkv_has_unvisited_kv_rows(dkv_info, 8))

  def test_zero_unvisited_kv_rows_with_int8_active_rows(self):
    mask_np = np.zeros((_B, 258 * _B), dtype=bool)
    mask_np[:, :_B] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (_B, _B), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(np.asarray(dkv_info.active_rows).dtype, np.int8)
    dk = jnp.ones((2, 258 * _B, 4), jnp.float32)
    (out,) = mask_info_lib.zero_unvisited_dkv_rows(dkv_info, 258, _B, dk)
    np.testing.assert_array_equal(out[:, : 3 * _B], 1.0)
    np.testing.assert_array_equal(out[:, 3 * _B :], 0.0)


if __name__ == "__main__":
  absltest.main()
