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
"""Unit tests for static SRAM footprint estimators in `sram_estimate.py`."""

from absl.testing import absltest
from absl.testing import parameterized
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.gmm import sram_estimate


def _tpu_7x() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)


class SramEstimateUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tpu_info = _tpu_7x()

  def test_metadata_smem_bytes_live_group_walk(self):
    base = sram_estimate.metadata_smem_bytes(
        num_global_groups=32,
        size_local_groups=8,
        size_out_m=300,
        tile_m=128,
        live_group_walk=False,
        size_row_group=600,
    )
    live = sram_estimate.metadata_smem_bytes(
        num_global_groups=32,
        size_local_groups=8,
        size_out_m=300,
        tile_m=128,
        live_group_walk=True,
        size_row_group=600,
    )
    # 8 local groups + ceil(300 / 128) = 11 group-tile entries.
    self.assertEqual(base["group_sizes"], 4 * 32)
    self.assertEqual(base["group_offset"], 4)
    self.assertEqual(base["gm_id_to_group_id"], 4 * 11)
    self.assertEqual(base["gm_id_to_m_offset"], 4 * 11)
    self.assertEqual(base["gm_id_to_num_rows"], 4 * 11)
    self.assertEqual(base["num_gm"], 4)
    self.assertNotIn("row_group", base)
    self.assertEqual(live["row_group"], 4 * 600)
    self.assertEqual(sum(live.values()) - sum(base.values()), 4 * 600)

  def test_kernel_smem_bytes_indices_and_remote_scatter(self):
    in_smem = sram_estimate.kernel_smem_bytes(
        size_local_groups=4,
        size_out_m=256,
        tile_m=128,
        smem_indices=True,
        num_sent_slots=3,
        gather_num_indices=512,
        scatter_num_indices=None,
        is_remote_scatter=True,
        size_ep=8,
    )
    streamed = sram_estimate.kernel_smem_bytes(
        size_local_groups=4,
        size_out_m=256,
        tile_m=128,
        smem_indices=False,
        num_sent_slots=3,
        gather_num_indices=512,
        scatter_num_indices=256,
        is_remote_scatter=False,
        num_idx_buffers=2,
        idx_buffer_size=128,
    )
    self.assertEqual(in_smem["gather_idx"], 4 * 512)
    self.assertNotIn("scatter_idx", in_smem)
    self.assertEqual(in_smem["sent_counts"], 4 * 3 * 8)
    self.assertEqual(streamed["gather_idx_buffers"], 4 * 2 * 128)
    self.assertEqual(streamed["scatter_idx_buffers"], 4 * 2 * 128)
    self.assertNotIn("sent_counts", streamed)

  @parameterized.named_parameters(
      dict(
          testcase_name="row_group_hint",
          key="row_group",
          expected_hint="live_group_walk=False",
      ),
      dict(
          testcase_name="gather_idx_hint",
          key="gather_idx",
          expected_hint="smem_indices=False",
      ),
      dict(
          testcase_name="scatter_idx_hint",
          key="scatter_idx",
          expected_hint="smem_indices=False",
      ),
      dict(
          testcase_name="generic_hint",
          key="group_sizes",
          expected_hint=r"Reduce the tokens\.",
      ),
  )
  def test_check_smem_boundary_and_hints(self, key: str, expected_hint: str):
    budget = self._tpu_info.smem_budget_bytes
    sram_estimate.check_smem({key: budget}, tpu_info=self._tpu_info)
    with self.assertRaisesRegex(ValueError, expected_hint):
      sram_estimate.check_smem(
          {key: budget + 4}, tpu_info=self._tpu_info, kernel_name="Test gmm"
      )

  def test_prefetched_x_vmem_limit_bytes_pads_and_aligns(self):
    tpu_info = self._tpu_info
    # Non-multiple of num_sublanes rounds up before reserving double-buffered x.
    x_row_size = tpu_info.num_sublanes + 1
    padded_m = 2 * tpu_info.num_sublanes
    num_chunks = 5
    expected = (
        tpu_info.vmem_budget_bytes
        - 2 * padded_m * num_chunks * tpu_info.sublane_bytes
    ) & ~4095
    actual = sram_estimate.prefetched_x_vmem_limit_bytes(
        x_row_size=x_row_size,
        x_num_physical_chunks=num_chunks,
        tpu_info=tpu_info,
    )
    self.assertEqual(actual, expected)
    self.assertEqual(actual % 4096, 0)

  def test_x_vmem_bytes_uses_bank_conflict_stride(self):
    tpu_info = self._tpu_info
    num_chunks = 8
    stride = layout_util.to_bank_conflict_aware_stride(
        num_chunks,
        bank_size=tpu_info.num_vmem_banks,
        num_steps=tpu_info.num_sublanes,
    )
    actual = sram_estimate.x_vmem_bytes(
        tile_m=128,
        x_num_physical_chunks=num_chunks,
        num_xo_buffers=2,
        tpu_info=tpu_info,
    )
    self.assertEqual(actual, 2 * 128 * stride * tpu_info.sublane_bytes)

  def test_out_vmem_bytes_unquantized_and_quantized(self):
    tpu_info = self._tpu_info
    tile_m = 128
    tile_n = 1024
    unquant = sram_estimate.out_vmem_bytes(
        tile_m=tile_m,
        tile_n=tile_n,
        out_dtype=jnp.dtype(jnp.bfloat16),
        has_out_quant=False,
        num_xo_buffers=2,
        num_stash_buffers=None,
        stash_dtype=None,
        tpu_info=tpu_info,
    )
    bf16_chunks = layout_util.to_bank_conflict_aware_stride(
        4, bank_size=tpu_info.num_vmem_banks, num_steps=tpu_info.num_sublanes
    )
    self.assertEqual(unquant, 2 * tile_m * bf16_chunks * tpu_info.sublane_bytes)

    quant = sram_estimate.out_vmem_bytes(
        tile_m=tile_m,
        tile_n=tile_n,
        out_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_out_quant=True,
        num_xo_buffers=2,
        num_stash_buffers=3,
        stash_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=tpu_info,
    )
    # 1024 fp8 cols = 2 logical chunks on TPU 7x, plus 1 scale chunk.
    fp8_chunks = layout_util.to_bank_conflict_aware_stride(
        3, bank_size=tpu_info.num_vmem_banks, num_steps=tpu_info.num_sublanes
    )
    out_bufs = 2 * tile_m * fp8_chunks * tpu_info.sublane_bytes
    stash_data = 3 * tile_m * tile_n * 2
    stash_scale = 3 * (1 + 2) * tile_m * tpu_info.sublane_bytes
    self.assertEqual(quant, out_bufs + stash_data + stash_scale)

  def test_matmul_vmem_bytes_rejects_conflicting_quant_specs(self):
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      sram_estimate.matmul_vmem_bytes(
          w_dtype=jnp.dtype(jnp.float8_e4m3fn),
          x_dtype=jnp.dtype(jnp.bfloat16),
          lhs_dtype=jnp.dtype(jnp.bfloat16),
          acc_dtype=jnp.dtype(jnp.bfloat16),
          tile_m=128,
          k_tile=1024,
          n_tile=512,
          num_w_buffers=2,
          num_w_refs=1,
          tpu_info=self._tpu_info,
          w_quant_block_size=128,
          w_scale_dtype=jnp.dtype(jnp.float32),
          w_is_block_scaled=True,
      )

  def test_matmul_vmem_bytes_terms_and_acc_cap(self):
    tpu_info = self._tpu_info
    mxu = tpu_info.mxu_column_size
    tile_m = 128
    k_tile = 1024
    common = dict(
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tile_m=tile_m,
        k_tile=k_tile,
        num_w_buffers=2,
        num_w_refs=1,
        tpu_info=tpu_info,
    )
    # Accumulator caps at `mxu_column_size`, so doubling n_tile adds weights
    # only.
    at_mxu = sram_estimate.matmul_vmem_bytes(
        x_dtype=jnp.dtype(jnp.float8_e4m3fn),
        lhs_dtype=jnp.dtype(jnp.float8_e4m3fn),
        n_tile=mxu,
        **common,
    )
    wide = sram_estimate.matmul_vmem_bytes(
        x_dtype=jnp.dtype(jnp.float8_e4m3fn),
        lhs_dtype=jnp.dtype(jnp.float8_e4m3fn),
        n_tile=2 * mxu,
        **common,
    )
    self.assertEqual(wide - at_mxu, 2 * k_tile * mxu)

    # bf16 -> fp8 keeps bf16-sized x VREG spill.
    dyn_quant = sram_estimate.matmul_vmem_bytes(
        x_dtype=jnp.dtype(jnp.bfloat16),
        lhs_dtype=jnp.dtype(jnp.float8_e4m3fn),
        n_tile=mxu,
        **common,
    )
    self.assertEqual(dyn_quant - at_mxu, tile_m * k_tile)

    # Pre-quantized x adds ceil(k_tile / block) lane-broadcast scales.
    prequant = sram_estimate.matmul_vmem_bytes(
        x_dtype=jnp.dtype(jnp.float8_e4m3fn),
        lhs_dtype=jnp.dtype(jnp.float8_e4m3fn),
        n_tile=mxu,
        x_quant_block_size=256,
        **common,
    )
    self.assertEqual(prequant - at_mxu, 4 * tile_m * tpu_info.num_lanes * 2)

    # Subchannel weight scale, global scale, and bias add cleanly.
    full = sram_estimate.matmul_vmem_bytes(
        x_dtype=jnp.dtype(jnp.float8_e4m3fn),
        lhs_dtype=jnp.dtype(jnp.float8_e4m3fn),
        n_tile=mxu,
        w_quant_block_size=256,
        w_scale_dtype=jnp.dtype(jnp.float32),
        w_has_global_scale=True,
        w_has_bias=True,
        **common,
    )
    expected_extra = 2 * (4 * mxu * 4 + mxu * 4 + mxu * 4)
    self.assertEqual(full - at_mxu, expected_extra)

  def test_matmul_vmem_bytes_block_scaled(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in OSS.")
    tpu_info = self._tpu_info
    tile_m = 128
    k_tile = 1024
    n_tile = tpu_info.mxu_column_size
    lhs_dtype = jnp.dtype(jnp.float8_e4m3fn)
    base = sram_estimate.matmul_vmem_bytes(
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        x_dtype=lhs_dtype,
        lhs_dtype=lhs_dtype,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tile_m=tile_m,
        k_tile=k_tile,
        n_tile=n_tile,
        num_w_buffers=2,
        num_w_refs=1,
        tpu_info=tpu_info,
    )
    bs_same = sram_estimate.matmul_vmem_bytes(
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        x_dtype=lhs_dtype,
        lhs_dtype=lhs_dtype,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tile_m=tile_m,
        k_tile=k_tile,
        n_tile=n_tile,
        num_w_buffers=2,
        num_w_refs=1,
        tpu_info=tpu_info,
        w_is_block_scaled=True,
    )
    # Activation scales are counted whether `x` is pre-quantized or not.
    self.assertEqual(
        bs_same - base,
        2 * block_scaled.kernel_scale_rows(k_tile, dtype=lhs_dtype) * n_tile
        + block_scaled.activation_scale_vmem_bytes(tile_m, k_tile, lhs_dtype),
    )
    bs_dyn = sram_estimate.matmul_vmem_bytes(
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        x_dtype=jnp.dtype(jnp.bfloat16),
        lhs_dtype=lhs_dtype,
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tile_m=tile_m,
        k_tile=k_tile,
        n_tile=n_tile,
        num_w_buffers=2,
        num_w_refs=1,
        tpu_info=tpu_info,
        w_is_block_scaled=True,
    )
    self.assertEqual(bs_dyn - bs_same, tile_m * k_tile)

  def test_fused_out_acc_vmem_bytes(self):
    self.assertEqual(
        sram_estimate.fused_out_acc_vmem_bytes(
            tile_m=128,
            tile_k2=512,
            w2_in_size=512,
            tile_n=2048,
            acc_dtype=jnp.dtype(jnp.bfloat16),
        ),
        0,
    )
    self.assertEqual(
        sram_estimate.fused_out_acc_vmem_bytes(
            tile_m=128,
            tile_k2=1024,
            w2_in_size=512,
            tile_n=2048,
            acc_dtype=jnp.dtype(jnp.bfloat16),
        ),
        0,
    )
    self.assertEqual(
        sram_estimate.fused_out_acc_vmem_bytes(
            tile_m=128,
            tile_k2=256,
            w2_in_size=512,
            tile_n=2048,
            acc_dtype=jnp.dtype(jnp.float32),
        ),
        128 * 2048 * 4,
    )


if __name__ == "__main__":
  absltest.main()
