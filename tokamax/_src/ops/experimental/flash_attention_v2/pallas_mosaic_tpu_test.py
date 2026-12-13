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
"""Tests for the Pallas/Mosaic TPU v7x Flash Attention v2 backend."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend import backend
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
import numpy as np
from tokamax._src.ops.experimental.flash_attention_v2 import base
from tokamax._src.ops.experimental.flash_attention_v2 import pallas_mosaic_tpu
from tokamax._src.ops.experimental.flash_attention_v2 import test_base
from tokamax._src.ops.experimental.flash_attention_v2.kernel import api as kernel_api
from tokamax._src.ops.experimental.flash_attention_v2.kernel import config as kernel_config


class PallasMosaicTpuFlashAttentionV2Test(test_base.FlashAttentionV2TestBase):

  def __init__(self, *args):
    super().__init__(
        *args,
        attention_fn=pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2(),
    )

  def setUp(self):
    super().setUp()
    if backend.get_default_device().device_kind != "TPU7x":
      self.skipTest("Only tested on TPU7x.")

  @parameterized.named_parameters(
      dict(testcase_name="forced_recovery", mode="forced"),
      dict(testcase_name="mixed_recovery", mode="mixed"),
  )
  def test_fixed_anchor_recovery(self, mode: str):
    lengths = (1024,)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths, num_q_heads=32, num_kv_heads=32, head_dim=256
    )
    force = jnp.arange(32) % 2 if mode == "mixed" else True
    actual = jax.jit(
        lambda q, k, v, cq, ck: kernel_api.flash_attention(
            q, k, v, cq, ck, causal=True, force_recovery=force
        )
    )(q, k, v, cu_q, cu_kv)
    expected = test_base.naive_reference(q, k, v, lengths, causal=True)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32), expected, atol=0.015, rtol=0.015
    )

  def test_wide_q_residency_and_ring_buffer(self):
    lengths = (2048,)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths, num_q_heads=16, num_kv_heads=16, head_dim=256
    )
    cfg = pallas_mosaic_tpu.Config(
        q_residency=1024, kv_ring_buffers=5, kv_cache_tiles=0
    )
    op_impl = pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2(config=cfg)
    actual = jax.jit(lambda q, k, v, cq, ck: op_impl(q, k, v, cq, ck, causal=True))(
        q, k, v, cu_q, cu_kv
    )
    expected = test_base.naive_reference(q, k, v, lengths, causal=True)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32), expected, atol=0.015, rtol=0.015
    )

  def test_multi_image_order_invariance_and_padding_isolation(self):
    lengths = (513, 1025, 1521)
    root_key = jax.random.key(7)
    segs = []
    for i, length in enumerate(lengths):
      k0, k1, k2 = jax.random.split(jax.random.fold_in(root_key, i), 3)
      segs.append(
          tuple(
              jax.random.normal(k, (length, 16, 64), jnp.bfloat16)
              for k in (k0, k1, k2)
          )
      )

    op_impl = pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2()

    def run_packed(ordered_segs, total_capacity):
      q = jnp.concatenate([s[0] for s in ordered_segs], axis=0)
      k = jnp.concatenate([s[1] for s in ordered_segs], axis=0)
      v = jnp.concatenate([s[2] for s in ordered_segs], axis=0)
      lens = [s[0].shape[0] for s in ordered_segs]
      pad = total_capacity - sum(lens)
      q, k, v = (jnp.pad(x, ((0, pad), (0, 0), (0, 0))) for x in (q, k, v))
      cu = jnp.asarray([0, *np.cumsum(lens), sum(lens), sum(lens)], jnp.int32)
      out = jax.jit(lambda q, k, v, cu: op_impl(q, k, v, cu, cu, causal=False))(
          q, k, v, cu
      )
      pieces = []
      off = 0
      for length in lens:
        pieces.append(np.asarray(out[off : off + length], np.float32))
        off += length
      return pieces

    fwd = run_packed(segs, total_capacity=4096)
    rev = list(reversed(run_packed(list(reversed(segs)), total_capacity=6144)))
    for a, b in zip(fwd, rev, strict=True):
      np.testing.assert_array_equal(a, b)

  def test_native_ring_recovery(self):
    lengths = (1521, 1600, 3025)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths, num_q_heads=16, num_kv_heads=16, head_dim=64
    )
    actual = jax.jit(
        lambda q, k, v, cq, ck: kernel_api.flash_attention(
            q, k, v, cq, ck, causal=False, force_recovery=True
        )
    )(q, k, v, cu_q, cu_kv)
    expected = test_base.naive_reference(q, k, v, lengths, causal=False)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32), expected, atol=0.015, rtol=0.015
    )

  @parameterized.named_parameters(
      dict(testcase_name="non_causal", causal=False),
      dict(testcase_name="causal", causal=True),
  )
  def test_native_d256_folds2(self, causal: bool):
    lengths = (512, 1024, 1024)
    q, k, v, cu_q, cu_kv = test_base.make_inputs(
        lengths=lengths, num_q_heads=16, num_kv_heads=16, head_dim=256
    )
    cfg = pallas_mosaic_tpu.Config(io_layout="native")
    op_impl = pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2(config=cfg)
    actual = jax.jit(
        lambda q, k, v, cq, ck: op_impl(q, k, v, cq, ck, causal=causal)
    )(q, k, v, cu_q, cu_kv)
    expected = test_base.naive_reference(q, k, v, lengths, causal=causal)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32), expected, atol=0.015, rtol=0.015
    )

  def test_unequal_q_kv_and_empty_kv(self):
    q_lengths = (128, 700, 128)
    kv_lengths = (384, 150, 0)
    keys = jax.random.split(jax.random.key(42), 3)
    q = jax.random.normal(keys[0], (sum(q_lengths), 16, 128), jnp.bfloat16)
    k = jax.random.normal(keys[1], (sum(kv_lengths), 16, 128), jnp.bfloat16)
    v = jax.random.normal(keys[2], (sum(kv_lengths), 16, 128), jnp.bfloat16)
    cu_q = jnp.asarray([0, *np.cumsum(q_lengths)], dtype=jnp.int32)
    cu_kv = jnp.asarray([0, *np.cumsum(kv_lengths)], dtype=jnp.int32)
    op_impl = pallas_mosaic_tpu.PallasMosaicTpuFlashAttentionV2()
    actual = jax.jit(lambda q, k, v, cq, ck: op_impl(q, k, v, cq, ck, causal=True))(
        q, k, v, cu_q, cu_kv
    )
    expected = base.reference_flash_attention_v2(
        q, k, v, cu_q, cu_kv, causal=True
    )
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        atol=0.015,
        rtol=0.015,
    )


class FlashAttentionV2ConfigAndTargetTest(parameterized.TestCase):
  """Host/CPU-runnable config validation and abstract target checks."""

  def test_config_rejects_small_ring_buffers(self):
    with self.assertRaisesRegex(ValueError, "kv_ring_buffers"):
      pallas_mosaic_tpu.Config(kv_lookahead=4, kv_ring_buffers=5)

  def test_native_folds2_vmem_budget_leaves_compiler_headroom(self):
    plan = kernel_config.IOPlan.create(
        8192,
        16,
        kernel_config.TuningConfig(io_layout="native"),
        q_staging_bytes=512 * 16 * 256 * kernel_config.BF16_BYTES,
        kv_tile_bytes=(
            kernel_config.KV_STREAMS
            * kernel_config.KV_ROWS
            * 16
            * 256
            * kernel_config.BF16_BYTES
        ),
        output_staging_bytes=512 * 16 * 256 * kernel_config.BF16_BYTES,
        vmem_budget_bytes=(
            kernel_config.EXPLICIT_VMEM_BYTES
            - kernel_config.NATIVE_FOLDS2_VMEM_MARGIN_BYTES
        ),
    )
    self.assertEqual(plan.kv.slot_count, 5)

  def test_is_supported_by_flash_attention_v2(self):
    self.assertTrue(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16, num_kv_heads=16, head_dim=64, q_dtype=jnp.bfloat16
        )
    )
    self.assertTrue(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16,
            num_kv_heads=4,
            head_dim=256,
            q_dtype=jnp.dtype(jnp.bfloat16),
        )
    )
    self.assertFalse(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16, num_kv_heads=16, head_dim=64, q_dtype="bfloat16"
        )
    )
    self.assertFalse(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16, num_kv_heads=16, head_dim=64, q_dtype=None
        )
    )
    self.assertFalse(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16, num_kv_heads=16, head_dim=257, q_dtype=jnp.bfloat16
        )
    )
    self.assertFalse(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=16,
            num_kv_heads=16,
            head_dim=64,
            q_dtype=jnp.bfloat16,
            k_dtype=jnp.float32,
        )
    )
    self.assertFalse(
        kernel_api.is_supported_by_flash_attention_v2(
            num_heads=15, num_kv_heads=4, head_dim=64, q_dtype=jnp.bfloat16
        )
    )

  @parameterized.parameters("cpu", "TPU v6e", "TPU7x")
  def test_abstract_device_target(self, kind: str):
    device = AbstractDevice(
        kind, num_cores=1, platform="cpu" if kind == "cpu" else "tpu"
    )
    qkv = jax.ShapeDtypeStruct((0, 16, 64), jnp.bfloat16)
    cu = jax.ShapeDtypeStruct((2,), jnp.int32)
    with use_abstract_mesh(AbstractMesh((), (), abstract_device=device)):
      if kind == "TPU7x":
        out = jax.eval_shape(kernel_api.flash_attention, qkv, qkv, qkv, cu, cu)
        self.assertEqual(out.shape, qkv.shape)
      else:
        with self.assertRaisesRegex(ValueError, "requires a TPU v7x target"):
          jax.eval_shape(kernel_api.flash_attention, qkv, qkv, qkv, cu, cu)


if __name__ == "__main__":
  absltest.main()
