# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for the SM100 Flash Attention VJP schedules."""

import functools
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import pydantic
from tokamax._src import batching
from tokamax._src import config as config_lib
from tokamax._src import gpu_utils
from tokamax._src import test_utils
from tokamax._src.autotuning import autotuner
from tokamax._src.autotuning import cache as autotuning_cache
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_gpu as fa
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp as fa_vjp
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_common as vjp_common
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_kernel_sm100 as sm100
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_kernel_sm100_cached_ds as cached_ds

_BF16 = jnp.bfloat16
_F16 = jnp.float16
_CACHED_DS_KERNEL = "sm100_vjp_cached_ds_dkv"


def _random_inputs(seed, batch, sq, skv, hq, hkv, d, dv, dtype=_BF16):
  kq, kk, kv, kd = jax.random.split(jax.random.PRNGKey(seed), 4)
  normal = lambda key, *shape: jax.random.normal(key, shape, jnp.float32)
  q = (normal(kq, batch, sq, hq, d) * d**-0.5).astype(dtype)
  k = normal(kk, batch, skv, hkv, d).astype(dtype)
  v = normal(kv, batch, skv, hkv, dv).astype(dtype)
  dout = normal(kd, batch, sq, hq, dv).astype(dtype)
  return q, k, v, dout


def _reference_fwd_and_vjp(q, k, v, dout, **kwargs):
  """Returns `(out, residuals, (dq, dk, dv))` from the float32 reference."""
  f32 = lambda x: x.astype(jnp.float32)
  precision = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
  ref_op = base.DotProductAttention()
  out, residuals = jax.jit(
      functools.partial(
          ref_op, precision=precision, return_residuals=True, **kwargs
      )
  )(f32(q), f32(k), f32(v))
  fwd = functools.partial(ref_op, precision=precision, **kwargs)
  _, vjp_fn = jax.jit(lambda *args: jax.vjp(fwd, *args))(f32(q), f32(k), f32(v))
  refs = jax.jit(vjp_fn)(f32(dout))
  return out.astype(q.dtype), residuals, refs


def _reference_vjp(q, k, v, dout, **kwargs):
  """Returns the float32 VJP of the reference implementation."""
  f32 = lambda x: x.astype(jnp.float32)
  precision = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
  fwd = functools.partial(
      base.DotProductAttention(), precision=precision, **kwargs
  )
  _, vjp_fn = jax.vjp(fwd, f32(q), f32(k), f32(v))
  return vjp_fn(f32(dout))


class Sm100VjpTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not gpu_utils.is_sm100():
      self.skipTest("Requires SM100 GPU.")
    self._attn = fa.PallasMosaicGpuFlashAttention()

  def _assert_matches_reference(
      self, grads, q, k, v, dout, *, rtol, atol, **kwargs
  ):
    refs = jax.jit(functools.partial(_reference_vjp, **kwargs))(q, k, v, dout)
    for got, ref in zip(grads, refs):
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32), ref, rtol=rtol, atol=atol
      )

  def _check_vjp(
      self,
      q,
      k,
      v,
      dout,
      *,
      attn=None,
      rtol,
      atol,
      expect_cached_ds: bool | None = None,
      **kwargs,
  ):
    attn = self._attn if attn is None else attn
    fwd = functools.partial(attn, **kwargs)
    out, vjp_fn = jax.jit(lambda *args: jax.vjp(fwd, *args))(q, k, v)
    vjp_jit = jax.jit(vjp_fn)
    dout_cast = dout.astype(out.dtype)
    if expect_cached_ds is not None:
      hlo = vjp_jit.lower(dout_cast).as_text()
      if expect_cached_ds:
        self.assertIn(_CACHED_DS_KERNEL, hlo)
      else:
        self.assertNotIn(_CACHED_DS_KERNEL, hlo)
    grads = vjp_jit(dout_cast)
    self._assert_matches_reference(
        grads, q, k, v, dout, rtol=rtol, atol=atol, **kwargs
    )
    return grads

  def _run_direct_vjp(
      self,
      q,
      k,
      v,
      dout,
      *,
      vjp_op=None,
      mask,
      ref_mask=None,
      logits_scale=1.0,
      logits_soft_cap=None,
      expect_cached_ds: bool = True,
  ):
    """Runs `PallasMosaicGpuFlashAttentionVjp` using reference forward state."""
    vjp_op = (
        fa_vjp.PallasMosaicGpuFlashAttentionVjp() if vjp_op is None else vjp_op
    )
    out, residuals, refs = _reference_fwd_and_vjp(
        q,
        k,
        v,
        dout,
        mask=mask if ref_mask is None else ref_mask,
        logits_scale=logits_scale,
        logits_soft_cap=logits_soft_cap,
    )
    default_prec = (
        jax.lax.DotAlgorithmPreset.DEFAULT,
        jax.lax.DotAlgorithmPreset.DEFAULT,
    )
    call_vjp = jax.jit(
        lambda r, o, do, q_, k_, v_, m: vjp_op(
            r,
            o,
            do,
            q_,
            k_,
            v_,
            precision=default_prec,
            logits_dtype=jnp.dtype(jnp.float32),
            logits_scale=logits_scale,
            bias=None,
            logits_soft_cap=logits_soft_cap,
            mask=m,
            dropout_mask=None,
            dropout_rate=0.0,
            paging_info=None,
            q_indices=None,
            k_indices=None,
            normalize_output=True,
        )
    )
    hlo = call_vjp.lower(residuals, out, dout, q, k, v, mask).as_text()
    if expect_cached_ds:
      self.assertIn(_CACHED_DS_KERNEL, hlo)
    else:
      self.assertNotIn(_CACHED_DS_KERNEL, hlo)
    grads_struct = call_vjp(residuals, out, dout, q, k, v, mask)
    return (grads_struct["q"], grads_struct["k"], grads_struct["v"]), refs

  @parameterized.named_parameters(
      # name, batch, sq, skv, hq, hkv, d, dv, dtype, causal, scale, soft_cap
      ("d256_mqa_soft_cap", 1, 512, 512, 16, 1, 256, 256, _BF16, True, 0.0625, 50.0),
      ("d256_unaligned_lengths", 1, 300, 400, 8, 2, 256, 256, _BF16, True, 1.0, None),
      ("d256_sq_gt_skv_noncausal", 1, 512, 300, 8, 2, 256, 256, _BF16, False, 0.0625, None),
      ("d256_sq_gt_skv_causal", 1, 512, 300, 8, 2, 256, 256, _BF16, True, 0.0625, None),
      ("d256_f16_batched", 2, 512, 512, 8, 4, 256, 256, _F16, False, 0.0625, None),
  )  # pyformat: disable
  def test_matches_reference(
      self, batch, sq, skv, hq, hkv, d, dv, dtype, causal, scale, soft_cap
  ):
    inputs = _random_inputs(13, batch, sq, skv, hq, hkv, d, dv, dtype)
    atol = (
        {0.99: 2e-2, 1.0: 0.15} if dtype == _BF16 else {0.99: 5e-3, 1.0: 3e-2}
    )
    rtol = 2e-2 if dtype == _BF16 else 1e-2
    expect_cached_ds = (d > 192 and d <= 256) and (dv > 192 and dv <= 256)
    self._check_vjp(
        *inputs,
        mask=base.Mask(is_causal=causal),
        logits_scale=scale,
        logits_soft_cap=soft_cap,
        rtol=rtol,
        atol=atol,
        expect_cached_ds=expect_cached_ds,
    )

  def test_heuristics_and_autotuning_configs(self):
    def bind_vjp(
        d,
        dv=None,
        dtype=_BF16,
        t=256,
        tkv=None,
        hq=8,
        hkv=2,
        batch_size=1,
        mask=None,
        max_workspace_bytes=sm100.DEFAULT_MAX_WORKSPACE_BYTES,
    ):
      dv = d if dv is None else dv
      tkv = t if tkv is None else tkv
      q = jax.ShapeDtypeStruct((batch_size, t, hq, d), dtype)
      k = jax.ShapeDtypeStruct((batch_size, tkv, hkv, d), dtype)
      v = jax.ShapeDtypeStruct((batch_size, tkv, hkv, dv), dtype)
      out = jax.ShapeDtypeStruct((batch_size, t, hq, dv), dtype)
      vjp = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
          max_workspace_bytes=max_workspace_bytes
      )
      res = (
          jax.ShapeDtypeStruct((batch_size, hq, t), jnp.float32),
          jax.ShapeDtypeStruct((batch_size, hq, t), jnp.float32),
      )
      return vjp.bind(
          res,
          out,
          out,
          q,
          k,
          v,
          precision=(
              jax.lax.DotAlgorithmPreset.DEFAULT,
              jax.lax.DotAlgorithmPreset.DEFAULT,
          ),
          logits_dtype=jnp.dtype(jnp.float32),
          logits_scale=1.0,
          bias=None,
          logits_soft_cap=None,
          mask=base.Mask() if mask is None else mask,
          dropout_mask=None,
          dropout_rate=0.0,
          paging_info=None,
          q_indices=None,
          k_indices=None,
          normalize_output=True,
      )

    heuristics = lambda ba: sm100.get_heuristics_config(
        ba, max_workspace_bytes=ba.op.max_workspace_bytes
    )
    autotuning = lambda ba: sm100.get_autotuning_configs(
        ba, max_workspace_bytes=ba.op.max_workspace_bytes
    )

    cfg256 = heuristics(bind_vjp(256))
    self.assertEqual(cfg256.schedule, "cached_ds")
    self.assertEqual(cfg256.num_stages, 3)
    self.assertEqual(cfg256.q_heads_per_chunk, 8)
    # Also exercise PallasMosaicGpuFlashAttentionVjp dispatch directly.
    self.assertEqual(bind_vjp(256).heuristics_config, cfg256)

    # Autotuning offers both cached_ds (num_stages 2 and 3) and split_dq_dkv.
    cfgs256 = autotuning(bind_vjp(256))
    schedules = {c.schedule for c in cfgs256}
    self.assertEqual(schedules, {"cached_ds", "split_dq_dkv"})
    cached_stages = {c.num_stages for c in cfgs256 if c.schedule == "cached_ds"}
    self.assertEqual(cached_stages, {2, 3})

    # Autotuning emits the primary chunk plus halved whole-KV-head divisors when
    # the full sequence fits unsplit (no hardcoded L2 byte size).
    chunks_gqa = {
        c.q_heads_per_chunk
        for c in autotuning(bind_vjp(256, t=2048))
        if c.schedule == "cached_ds"
    }
    self.assertEqual(chunks_gqa, {8, 4})
    chunks_mha = {
        c.q_heads_per_chunk
        for c in autotuning(bind_vjp(256, t=2048, hq=8, hkv=8))
        if c.schedule == "cached_ds"
    }
    self.assertEqual(chunks_mha, {8, 4, 2})

    # O(1) 2D macro-tiling keeps cached_ds within 2 GiB even at large batch*seq;
    # only budgets below batch_size * 64 KiB (one 256x128 tile) fall back.
    self.assertEqual(
        heuristics(bind_vjp(256, t=32768, batch_size=8)).schedule,
        "cached_ds",
    )
    self.assertEqual(
        heuristics(
            bind_vjp(
                256,
                t=32768,
                batch_size=8,
                max_workspace_bytes=8 * 64 * 1024 - 1,
            )
        ).schedule,
        "split_dq_dkv",
    )
    win_mask = base.Mask(causal_mask=base.CausalMask(window_size=1024))
    self.assertEqual(
        heuristics(
            bind_vjp(256, t=32768, batch_size=8, mask=win_mask)
        ).schedule,
        "cached_ds",
    )
    # Broadcast window mask counts 1 range head, not hkv=32.
    self.assertEqual(
        heuristics(
            bind_vjp(
                256,
                t=262144,
                hq=32,
                hkv=32,
                mask=win_mask,
                max_workspace_bytes=2 * 1024**3,
            )
        ).schedule,
        "cached_ds",
    )
    # Per-KV-head window uses slabbed bound transposition, preserving ring
    # wrapping even at 256K tokens across 32 KV heads within 2 GiB.
    per_kv_win_mask = base.Mask(
        k_start=jnp.zeros((1, 32, 1), jnp.int32),
        causal_mask=base.CausalMask(window_size=1024),
    )
    self.assertEqual(
        heuristics(
            bind_vjp(
                256,
                t=262144,
                hq=32,
                hkv=32,
                mask=per_kv_win_mask,
                max_workspace_bytes=2 * 1024**3,
            )
        ).schedule,
        "cached_ds",
    )

    # Outer jax.vmap axes are not folded into batch_size, matching _fwd.
    vmapped_budget = 256 * 1024  # Fits B=1 (64 KiB/tile), not B*16 (1 MiB).
    vmap_axes = ((0, 16),)
    q_v = batching.BatchedShapeDtype((1, 256, 8, 256), _BF16, vmap_axes)
    k_v = batching.BatchedShapeDtype((1, 256, 2, 256), _BF16, vmap_axes)
    v_v = batching.BatchedShapeDtype((1, 256, 2, 256), _BF16, vmap_axes)
    res_v = (
        batching.BatchedShapeDtype((1, 8, 256), jnp.float32, vmap_axes),
        batching.BatchedShapeDtype((1, 8, 256), jnp.float32, vmap_axes),
    )
    vjp_v = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
        max_workspace_bytes=vmapped_budget
    )
    ba_v = vjp_v.bind(
        res_v,
        q_v,
        q_v,
        q_v,
        k_v,
        v_v,
        precision=(
            jax.lax.DotAlgorithmPreset.DEFAULT,
            jax.lax.DotAlgorithmPreset.DEFAULT,
        ),
        logits_dtype=jnp.dtype(jnp.float32),
        logits_scale=1.0,
        bias=None,
        logits_soft_cap=None,
        mask=base.Mask(),
        dropout_mask=None,
        dropout_rate=0.0,
        paging_info=None,
        q_indices=None,
        k_indices=None,
        normalize_output=True,
    )
    self.assertEqual(
        heuristics(ba_v),
        heuristics(bind_vjp(256, max_workspace_bytes=vmapped_budget)),
    )
    self.assertEqual(heuristics(ba_v).schedule, "cached_ds")

    # Minimum supported sequence length thresholds (seq_q >= 64, seq_kv >= 128).
    self.assertEqual(
        heuristics(bind_vjp(256, t=64, tkv=128)).schedule,
        "cached_ds",
    )
    self.assertEqual(
        heuristics(bind_vjp(256, t=63, tkv=128)).schedule,
        "split_dq_dkv",
    )
    self.assertEqual(
        heuristics(bind_vjp(256, t=64, tkv=127)).schedule,
        "split_dq_dkv",
    )

    # Non-256 head dims and invalid combinations.
    self.assertEqual(heuristics(bind_vjp(192)).schedule, "split_dq_dkv")
    self.assertEqual(heuristics(bind_vjp(128)).schedule, "split_dq_dkv")
    self.assertEqual(heuristics(bind_vjp(64)).schedule, "split_dq_dkv")
    self.assertEqual(heuristics(bind_vjp(256, dv=128)).schedule, "split_dq_dkv")
    self.assertEqual(
        heuristics(bind_vjp(128, dtype=jnp.float32)).schedule,
        "split_dq_dkv",
    )

    # Zero-sized leading batch dim must not divide by zero in config selection.
    self.assertEqual(
        heuristics(bind_vjp(256, batch_size=0)).schedule,
        "cached_ds",
    )

  def test_custom_workspace_bypasses_on_disk_autotuning_cache(self):
    cached_cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=256,
        block_kv_dq=128,
        num_stages=3,
        schedule="cached_ds",
        q_heads_per_chunk=32,
    )
    dummy_entry = autotuner.AutotuningData({cached_cfg: mock.sentinel.bench})
    fake_file = mock.Mock()
    fake_file.read_text.return_value = "{}"
    fake_root = mock.Mock()
    fake_root.joinpath.return_value = fake_file
    fake_adapter = mock.Mock()
    fake_adapter.validate_json.return_value.items.return_value = [
        ({}, dummy_entry)
    ]
    fake_ba = mock.Mock()
    fake_ba.autotuning_cache_key = "k_disk"

    internal_caches = getattr(op_lib, "_INTERNAL_AUTOTUNING_CACHE", None)
    saved_ext = dict(op_lib._AUTOTUNING_CACHE)
    saved_int = None if internal_caches is None else dict(internal_caches)
    try:
      op_lib._AUTOTUNING_CACHE.clear()
      if internal_caches is not None:
        internal_caches.clear()

      with (
          mock.patch.object(
              autotuning_cache.resources, "files", return_value=fake_root
          ) as mock_files,
          mock.patch.object(
              autotuning_cache, "_get_cache_adapter", return_value=fake_adapter
          ),
          mock.patch.object(op_lib.Op, "bind", return_value=fake_ba),
      ):
        default_op = fa_vjp.PallasMosaicGpuFlashAttentionVjp()
        self.assertIn("k_disk", default_op.get_autotuning_cache("test_sm100"))
        self.assertGreater(mock_files.call_count, 0)

        for budget in (128 * 1024**2, 4 * 1024**3):
          mock_files.reset_mock()
          custom_op = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
              max_workspace_bytes=budget
          )
          # First call with ignore_autotuning_cache=True must not latch.
          with config_lib.ignore_autotuning_cache(True):
            self.assertEqual(custom_op.get_autotuning_cache("test_sm100"), {})

          cache = cast(
              dict[Any, Any], custom_op.get_autotuning_cache("test_sm100")
          )
          self.assertEqual(cache, {})
          mock_files.assert_not_called()

          # In-memory autotune writes persist across calls for this budget.
          cache["k_online"] = dummy_entry
          self.assertIs(
              cast(
                  dict[Any, Any], custom_op.get_autotuning_cache("test_sm100")
              )["k_online"],
              dummy_entry,
          )
          # Toggling ignore_autotuning_cache=True dynamically hides the cache,
          # and restoring it to False exposes the in-memory write again.
          with config_lib.ignore_autotuning_cache(True):
            self.assertNotIn(
                "k_online", custom_op.get_autotuning_cache("test_sm100")
            )
          self.assertIs(
              cast(
                  dict[Any, Any], custom_op.get_autotuning_cache("test_sm100")
              )["k_online"],
              dummy_entry,
          )
          # Clearing op_lib._AUTOTUNING_CACHE removes entries cleanly.
          op_lib._AUTOTUNING_CACHE.clear()
          if internal_caches is not None:
            internal_caches.clear()
          self.assertEqual(custom_op.get_autotuning_cache("test_sm100"), {})
    finally:
      op_lib._AUTOTUNING_CACHE.clear()
      op_lib._AUTOTUNING_CACHE.update(saved_ext)
      if internal_caches is not None and saved_int is not None:
        internal_caches.clear()
        internal_caches.update(saved_int)

  def test_dual_tile_bounds_slabbed_matches_unslabbed(self):
    # Exercises the lax.scan slabbing branch (including non-divisible tail
    # slice, per-KV-head ranges, empty tiles, and jax.vmap).
    q_len, kv_len = 256 * 5, 128 * 7  # nq=5, nkv=7 (non-divisible by slab=3)
    hkv, hq = 3, 6
    q_pos = jnp.arange(q_len, dtype=jnp.int32)
    ks_0 = jnp.maximum(0, q_pos - 256)
    ke_0 = jnp.minimum(kv_len, q_pos + 1)
    # Head 1: narrow offset window; Head 2: completely empty (ks >= ke).
    ks_1 = jnp.where(q_pos >= 512, 300, 0)
    ke_1 = jnp.where(q_pos >= 512, 700, 120)
    ks_2 = jnp.full((q_len,), kv_len, jnp.int32)
    ke_2 = jnp.zeros((q_len,), jnp.int32)
    k_start = jnp.stack([ks_0, ks_1, ks_2], axis=0)  # [hkv, T]
    k_end = jnp.stack([ke_0, ke_1, ke_2], axis=0)

    kwargs = dict(
        q_padded_len=q_len,
        kv_padded_len=kv_len,
        num_q_heads=hq,
        num_kv_heads=hkv,
        is_causal=True,
    )
    ref = cached_ds._compute_dual_tile_bounds(k_start, k_end, **kwargs)
    # h*nq = 15, so _BOUNDS_SLAB_MAX_ELEMENTS = 45 gives slab=3, num_slabs=3
    # with a 1-tile tail (7 = 3 + 3 + 1).
    with mock.patch.object(cached_ds, "_BOUNDS_SLAB_MAX_ELEMENTS", 45):
      got = cached_ds._compute_dual_tile_bounds(k_start, k_end, **kwargs)
      for a, b in zip(got, ref):
        assert a is not None and b is not None
        self.assertTrue(jnp.array_equal(a, b))

      # Also verify under jax.vmap over a batch dimension.
      k_start_b = jnp.stack([k_start, k_start[:, ::-1]], axis=0)
      k_end_b = jnp.stack([k_end, k_end[:, ::-1]], axis=0)
      vmapped_slab = jax.vmap(
          lambda ks, ke: cached_ds._compute_dual_tile_bounds(ks, ke, **kwargs)
      )(k_start_b, k_end_b)
    vmapped_ref = jax.vmap(
        lambda ks, ke: cached_ds._compute_dual_tile_bounds(ks, ke, **kwargs)
    )(k_start_b, k_end_b)
    for a, b in zip(vmapped_slab, vmapped_ref):
      assert a is not None and b is not None
      self.assertTrue(jnp.array_equal(a, b))

  def test_config_validation_and_json_round_trip(self):
    with self.assertRaisesRegex(ValueError, "compute_wgs=2"):
      sm100.Config(
          block_q_dkv=128,
          block_kv_dkv=128,
          block_q_dq=256,
          block_kv_dq=128,
          schedule="cached_ds",
          compute_wgs=1,
      )
    with self.assertRaisesRegex(ValueError, "residual_stages=2"):
      sm100.Config(
          block_q_dkv=128,
          block_kv_dkv=128,
          block_q_dq=256,
          block_kv_dq=128,
          schedule="cached_ds",
          residual_stages=1,
      )
    with self.assertRaisesRegex(ValueError, "num_stages"):
      sm100.Config(
          block_q_dkv=128,
          block_kv_dkv=128,
          block_q_dq=256,
          block_kv_dq=128,
          num_stages=4,
          schedule="cached_ds",
      )
    with self.assertRaisesRegex(ValueError, "q_heads_per_chunk"):
      sm100.Config(
          block_q_dkv=128,
          block_kv_dkv=128,
          block_q_dq=128,
          block_kv_dq=128,
          schedule="split_dq_dkv",
          q_heads_per_chunk=2,
      )

    adapter = pydantic.TypeAdapter(
        fa_vjp.PallasMosaicGpuFlashAttentionVjp.config_cls
    )
    base_cfg = vjp_common.Config(
        block_q_dkv=128, block_kv_dkv=128, block_q_dq=128, block_kv_dq=128
    )
    self.assertEqual(
        adapter.validate_json(adapter.dump_json(base_cfg)), base_cfg
    )
    sm100_cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=256,
        block_kv_dq=128,
        num_stages=3,
        schedule="cached_ds",
        q_heads_per_chunk=4,
    )
    round_tripped = adapter.validate_json(adapter.dump_json(sm100_cfg))
    self.assertIsInstance(round_tripped, sm100.Config)
    self.assertEqual(round_tripped, sm100_cfg)

  def test_max_workspace_bytes_validation_cache_key_and_enforcement(self):
    for bad in (0, -1, True):
      with self.assertRaisesRegex(ValueError, "positive int"):
        fa_vjp.PallasMosaicGpuFlashAttentionVjp(max_workspace_bytes=bad)

    op_default = fa_vjp.PallasMosaicGpuFlashAttentionVjp()
    op_large = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
        max_workspace_bytes=2 * sm100.DEFAULT_MAX_WORKSPACE_BYTES
    )
    op_small = fa_vjp.PallasMosaicGpuFlashAttentionVjp(max_workspace_bytes=1024)
    # Distinct workspace budgets never alias in the autotuning cache.
    self.assertNotEqual(op_default._cache_key_op(), op_large._cache_key_op())  # pylint: disable=protected-access
    self.assertNotEqual(op_default._cache_key_op(), op_small._cache_key_op())  # pylint: disable=protected-access

    # Autotuning emits halved whole-KV-head divisors when full sequence fits,
    # and only the primary chunk once sequence macro-tiling is active.
    self.assertEqual(
        sm100.cached_ds.autotuning_q_head_chunks(
            8, 2, seq_q=2048, seq_kv=2048, batch_size=2
        ),
        (8, 4),
    )
    self.assertEqual(
        sm100.cached_ds.autotuning_q_head_chunks(
            32, 2, seq_q=65536, seq_kv=65536, batch_size=1, num_clusters=80
        ),
        (16,),
    )

    # Explicit q_heads_per_chunk whose minimum macro-tile (4 * 64 KiB = 256 KiB)
    # exceeds max_workspace_bytes must raise.
    q, k, v, dout = _random_inputs(19, 1, 512, 512, 8, 2, 256, 256)
    cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=256,
        block_kv_dq=128,
        num_stages=3,
        schedule="cached_ds",
        q_heads_per_chunk=4,
    )
    causal_mask = base.Mask(is_causal=True)
    vjp_capped = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
        config=cfg, max_workspace_bytes=128 * 1024
    )
    with self.assertRaisesRegex(NotImplementedError, "max_workspace_bytes"):
      self._run_direct_vjp(q, k, v, dout, vjp_op=vjp_capped, mask=causal_mask)

  @parameterized.named_parameters(
      ("split_kv_head_stages3", 2, 2, 3),
      ("whole_kv_heads_stages2", 4, 2, 2),
      ("multi_kv_heads_per_chunk", 4, 4, 3),
  )
  def test_d256_explicit_chunk_and_stages_config(
      self, hkv, q_heads_per_chunk, num_stages
  ):
    # batch=2 exercises lax.fori_loop + jax.new_ref under jax.vmap.
    q, k, v, dout = _random_inputs(23, 2, 512, 512, 8, hkv, 256, 256)
    cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=256,
        block_kv_dq=128,
        num_stages=num_stages,
        schedule="cached_ds",
        q_heads_per_chunk=q_heads_per_chunk,
    )
    attn = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp(config=cfg)
    )
    kwargs = dict(mask=base.Mask(is_causal=True), logits_scale=0.0625)
    fwd = functools.partial(attn, **kwargs)
    out, vjp_fn = jax.jit(lambda *args: jax.vjp(fwd, *args))(q, k, v)
    vjp_jit = jax.jit(vjp_fn)
    dout_cast = dout.astype(out.dtype)
    self.assertIn(_CACHED_DS_KERNEL, vjp_jit.lower(dout_cast).as_text())
    grads = vjp_jit(dout_cast)
    # Each dK/dV element has one writer per launch, so reruns are bit-identical.
    rerun = vjp_jit(dout_cast)
    for got, again in zip(grads, rerun):
      self.assertTrue(jnp.array_equal(got, again))
    self._assert_matches_reference(
        grads, q, k, v, dout, rtol=2e-2, atol={0.99: 2e-2, 1.0: 0.15}, **kwargs
    )

  @parameterized.named_parameters(
      ("per_kv_head", 2, 2),
      ("per_q_head", 8, 8),
      ("mixed_kv_and_q_head", 2, 8),
  )
  def test_d256_per_head_ranges_and_active_all_masked(self, ks_heads, ke_heads):
    q, k, v, dout = _random_inputs(43, 1, 512, 512, 8, 2, 256, 256)
    ks = jnp.zeros((1, ks_heads, 512), jnp.int32)
    ke = jnp.full((1, ke_heads, 512), 512, jnp.int32)
    for hi in range(ks_heads):
      ks = ks.at[0, hi, :].set((hi * 32) % 128)
    for hi in range(ke_heads):
      ke = ke.at[0, hi, :].set(512 - (hi * 24) % 128)
    # Fully masked rows inside active 256-row Q-tile 0 (k_start >= k_end).
    ks = ks.at[0, :, 64:128].set(300)
    ke = ke.at[0, :, 64:128].set(100)
    mask = base.Mask(k_start=ks, k_end=ke, is_causal=False)
    ks_ref = ks if ks_heads == 8 else jnp.repeat(ks, 4, axis=1)
    ke_ref = ke if ke_heads == 8 else jnp.repeat(ke, 4, axis=1)
    ref_mask = base.Mask(k_start=ks_ref, k_end=ke_ref, is_causal=False)
    grads, refs = self._run_direct_vjp(
        q, k, v, dout, mask=mask, ref_mask=ref_mask, logits_scale=0.0625
    )
    for got, ref in zip(grads, refs):
      self.assertTrue(jnp.all(jnp.isfinite(got)))
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )
    self.assertFalse(jnp.any(grads[0][:, 64:128]))

  @parameterized.named_parameters(
      ("per_kv_head", 2, 2),
      ("mixed_kv_and_q_head", 2, 8),
  )
  def test_split_dq_dkv_per_kv_head_k_range(self, ks_heads, ke_heads):
    q, k, v, dout = _random_inputs(47, 1, 512, 512, 8, 2, 128, 128)
    ks = jnp.zeros((1, ks_heads, 512), jnp.int32)
    ke = jnp.full((1, ke_heads, 512), 512, jnp.int32)
    for hi in range(ks_heads):
      ks = ks.at[0, hi, :].set((hi * 40 + 16) % 160)
    for hi in range(ke_heads):
      ke = ke.at[0, hi, :].set(512 - (hi * 28 + 20) % 160)
    mask = base.Mask(k_start=ks, k_end=ke, is_causal=False)
    ks_ref = ks if ks_heads == 8 else jnp.repeat(ks, 4, axis=1)
    ke_ref = ke if ke_heads == 8 else jnp.repeat(ke, 4, axis=1)
    ref_mask = base.Mask(k_start=ks_ref, k_end=ke_ref, is_causal=False)
    cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=128,
        block_kv_dq=128,
        schedule="split_dq_dkv",
    )
    vjp_op = fa_vjp.PallasMosaicGpuFlashAttentionVjp(config=cfg)
    grads, refs = self._run_direct_vjp(
        q,
        k,
        v,
        dout,
        vjp_op=vjp_op,
        mask=mask,
        ref_mask=ref_mask,
        logits_scale=0.0625,
        expect_cached_ds=False,
    )
    for got, ref in zip(grads, refs):
      self.assertTrue(jnp.all(jnp.isfinite(got)))
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )

  @parameterized.named_parameters(
      ("scale_zero", 0.0),
      ("scale_negative", -0.1),
  )
  def test_d256_nonpositive_logits_scale(self, logits_scale):
    q, k, v, dout = _random_inputs(53, 1, 300, 400, 8, 2, 256, 256)
    grads, refs = self._run_direct_vjp(
        q,
        k,
        v,
        dout,
        mask=base.Mask(is_causal=True),
        logits_scale=logits_scale,
    )
    for got, ref in zip(grads, refs):
      self.assertTrue(jnp.all(jnp.isfinite(got)))
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )
    if logits_scale == 0.0:
      self.assertFalse(jnp.any(grads[0]))
      self.assertFalse(jnp.any(grads[1]))

  @parameterized.named_parameters(
      ("d200_dv240", 200, 240),
      ("d224_dv224", 224, 224),
  )
  def test_d256_padded_head_dim(self, d, dv):
    # Pre-existing SM100 forward heuristics pick num_tma_splits=2 for d > 192,
    # which cannot tile/swizzle 193..255, so exercise the VJP directly.
    q, k, v, dout = _random_inputs(59, 1, 512, 512, 8, 2, d, dv)
    grads, refs = self._run_direct_vjp(
        q,
        k,
        v,
        dout,
        mask=base.Mask(is_causal=True),
        logits_scale=0.0625,
    )
    for got, ref in zip(grads, refs):
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )

  def test_d256_over_budget_uses_split_dq_dkv(self):
    inputs = _random_inputs(37, 1, 512, 512, 4, 2, 256, 256)
    attn = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp(max_workspace_bytes=1)
    )
    self._check_vjp(
        *inputs,
        attn=attn,
        mask=base.Mask(is_causal=True),
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=False,
    )

  def test_d256_zero_batch_size(self):
    q, k, v, dout = _random_inputs(41, 1, 512, 512, 4, 2, 256, 256)
    kwargs = dict(mask=base.Mask(is_causal=True), logits_scale=0.0625)
    out, residuals = self._attn(q, k, v, return_residuals=True, **kwargs)
    cfg = sm100.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_q_dq=256,
        block_kv_dq=128,
        num_stages=3,
        schedule="cached_ds",
    )
    dq, dk, dv, _ = jax.jit(
        lambda: sm100.flash_attention_vjp_kernel(
            q[0],
            k[0],
            v[0],
            (residuals[0][0], residuals[1][0]),
            out[0],
            dout[0],
            None,
            None,
            None,
            None,
            logits_scale=0.0625,
            logits_soft_cap=None,
            is_causal=True,
            ds_dtype=None,
            config=cfg,
            batch_size=0,
        )
    )()
    self._assert_matches_reference(
        (dq[None], dk[None], dv[None]),
        q,
        k,
        v,
        dout,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        **kwargs,
    )

  def test_d256_disjoint_key_ranges(self):
    q, k, v, dout = _random_inputs(29, 1, 512, 640, 4, 2, 256, 256)
    # Populate the allocator pool with non-zero outputs of the same shape first.
    warm_grads = self._check_vjp(
        q,
        k,
        v,
        dout,
        mask=base.Mask(is_causal=False),
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )
    del warm_grads
    k_start = jnp.zeros((1, 1, 512), jnp.int32).at[0, 0, 128:256].set(384)
    k_end = jnp.full((1, 1, 512), 128, jnp.int32)
    k_end = k_end.at[0, 0, 128:256].set(512).at[0, 0, 256:].set(0)
    mask = base.Mask(k_start=k_start, k_end=k_end, is_causal=False)
    dq, dk, dv = self._check_vjp(
        q,
        k,
        v,
        dout,
        mask=mask,
        logits_scale=1.0,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )
    # Queries from 256 see no key and keys from 512 are seen by no query.
    self.assertFalse(jnp.any(dq[:, 256:]))
    self.assertFalse(jnp.any(dk[:, 512:]))
    self.assertFalse(jnp.any(dv[:, 512:]))

  @parameterized.named_parameters(("offset_0", 0), ("offset_37", 37))
  def test_d256_sliding_window_wraps_workspace(self, offset):
    q, k, v, dout = _random_inputs(31, 1, 1024, 1024, 8, 4, 256, 256)
    # 1 unwrapped head is 1024 * 1024 * 2 = 2 MiB; 5 wrapped KV tiles take
    # 1024 * 640 * 2 = 1.25 MiB, so 1.5 MB fits 1 head with ring wrapping.
    attn = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp(
            max_workspace_bytes=1_500_000
        )
    )
    k_start = jnp.zeros((1, 1, 1024), jnp.int32)
    k_start = k_start.at[0, 0, 300:700].set(300).at[0, 0, 700:].set(700)
    causal_mask = base.CausalMask(offset=offset, window_size=256)
    mask = base.Mask(k_start=k_start, causal_mask=causal_mask)
    plan = sm100.cached_ds.choose_chunk_plan(
        8,
        4,
        seq_q=1024,
        seq_kv=1024,
        max_workspace_bytes=1_500_000,
        max_kv_window=256,
    )
    self.assertEqual(plan.kv_tiles_per_chunk, 8)
    self.assertEqual(plan.workspace_kv_tiles, 5)
    self._check_vjp(
        q,
        k,
        v,
        dout,
        attn=attn,
        mask=mask,
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )
    # Verify lowered HLO allocates the wrapped 5-slot ring buffer, not 8 slots.
    lowered = jax.jit(
        lambda q_, k_, v_, do_: jax.vjp(
            lambda qq, kk, vv: attn(qq, kk, vv, mask=mask, logits_scale=0.0625),
            q_,
            k_,
            v_,
        )[1](do_)
    ).lower(q, k, v, dout)
    hlo_text = lowered.as_text()
    self.assertIn("1x4x5x256x128xbf16", hlo_text)
    self.assertNotIn("1x4x8x256x128xbf16", hlo_text)

  def test_chunk_plan_enforces_o1_budget_up_to_1m(self):
    # Verify O(1) <= 2 GiB invariant across 512 to 1M tokens and SM100 SKUs.
    budget = sm100.cached_ds.DEFAULT_MAX_WORKSPACE_BYTES
    self.assertEqual(budget, 2 * 1024**3)
    for num_clusters in (74, 80):
      for seq_len in (512, 4096, 16384, 32768, 65536, 131072, 1048576):
        for hq, hkv in ((16, 1), (16, 16), (8, 8), (32, 2)):
          for fixed_hc in (None, 1, hq):
            plan = sm100.cached_ds.choose_chunk_plan(
                hq,
                hkv,
                seq_q=seq_len,
                seq_kv=seq_len,
                q_heads_per_chunk=fixed_hc,
                max_workspace_bytes=budget,
                num_clusters=num_clusters,
            )
            ds_bytes = (
                plan.q_heads_per_chunk
                * plan.q_tiles_per_chunk
                * plan.workspace_kv_tiles
                * 256
                * 128
                * 2
            )
            self.assertLessEqual(ds_bytes, budget)
            self.assertGreaterEqual(plan.q_tiles_per_chunk, 1)
            self.assertGreaterEqual(plan.kv_tiles_per_chunk, 1)

    # Sliding window ring buffer preserved when ws_kv <= kv_tiles_per_chunk.
    win_plan = sm100.cached_ds.choose_chunk_plan(
        16,
        4,
        seq_q=32768,
        seq_kv=32768,
        max_workspace_bytes=budget,
        max_kv_window=1024,
    )
    self.assertEqual(win_plan.kv_tiles_per_chunk, 32768 // 128)
    self.assertLess(win_plan.workspace_kv_tiles, win_plan.kv_tiles_per_chunk)

  @parameterized.named_parameters(
      # name, sq, skv, hq, hkv, causal, hc, qt, kvt
      ("1d_q_causal_div", 1024, 1024, 8, 2, True, 8, 2, 8),
      ("1d_q_full_nondiv", 700, 900, 8, 2, False, 8, 2, 8),
      ("1d_kv_causal_div", 1024, 1024, 8, 2, True, 8, 4, 3),
      ("1d_kv_full_nondiv", 700, 900, 8, 2, False, 8, 3, 3),
      ("2d_mqa_causal_div", 1024, 1024, 16, 1, True, 16, 2, 4),
      ("2d_mqa_causal_nondiv", 700, 900, 16, 1, True, 8, 2, 3),
      ("2d_gqa_full_nondiv", 700, 900, 8, 2, False, 4, 2, 3),
      ("2d_sq_gt_skv_causal", 1024, 400, 8, 2, True, 8, 2, 2),
  )
  def test_d256_macro_tiling_modes_and_determinism(
      self, sq, skv, hq, hkv, causal, hc, qt, kvt
  ):
    q, k, v, dout = _random_inputs(61, 1, sq, skv, hq, hkv, 256, 256)
    mask = base.Mask(is_causal=causal)
    out, residuals, refs = _reference_fwd_and_vjp(
        q, k, v, dout, mask=mask, logits_scale=0.0625
    )
    run_kernel = jax.jit(
        lambda: sm100.cached_ds.flash_attention_vjp_kernel(
            q[0],
            k[0],
            v[0],
            (residuals[0][0], residuals[1][0]),
            out[0],
            dout[0],
            None,
            None,
            logits_scale=0.0625,
            logits_soft_cap=None,
            is_causal=causal,
            q_heads_per_chunk=hc,
            q_tiles_per_chunk=qt,
            kv_tiles_per_chunk=kvt,
        )
    )
    dq, dk, dv, _ = run_kernel()
    dq2, dk2, dv2, _ = run_kernel()
    # Sequential macro-tile accumulation is bit-identical across reruns.
    for a, b in ((dq, dq2), (dk, dk2), (dv, dv2)):
      self.assertTrue(jnp.array_equal(a, b))
    for got, ref in zip((dq[None], dk[None], dv[None]), refs):
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )

  @parameterized.named_parameters(
      ("budget_512k_forces_2d", 512 * 1024, True),
      ("budget_32k_falls_back", 32 * 1024, False),
  )
  def test_d256_tight_budget_macro_tiling_vs_fallback(
      self, budget, expect_cached
  ):
    # Full dS for sq=1024, skv=1024, H=8 is 16 MiB (2 MiB/head); 512 KiB forces
    # 2D (Q, KV) macro-tiling instead of falling back, while 32 KiB < 64 KiB
    # falls back cleanly to split_dq_dkv.
    q, k, v, dout = _random_inputs(67, 2, 1024, 1024, 8, 2, 256, 256)
    attn = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp(
            max_workspace_bytes=budget * 2
        )
    )
    self._check_vjp(
        q,
        k,
        v,
        dout,
        attn=attn,
        mask=base.Mask(is_causal=True),
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=expect_cached,
    )

  def test_d256_macro_tiling_packed_k_range_and_sliding_window(self):
    # Packed k_start/k_end with disjoint ranges and fully masked rows under
    # tight 256 KiB budget (forces 2D macro-tiling on non-divisible lengths).
    q, k, v, dout = _random_inputs(71, 1, 700, 900, 8, 2, 256, 256)
    ks = jnp.zeros((1, 2, 700), jnp.int32)
    ke = jnp.full((1, 2, 700), 900, jnp.int32)
    ks = ks.at[0, 0, 200:500].set(300).at[0, 1, 300:].set(500)
    ke = ke.at[0, 0, :200].set(300).at[0, :, 500:564].set(100)
    ks = ks.at[0, :, 500:564].set(600)
    mask = base.Mask(k_start=ks, k_end=ke, is_causal=False)
    ref_mask = base.Mask(
        k_start=jnp.repeat(ks, 4, axis=1),
        k_end=jnp.repeat(ke, 4, axis=1),
        is_causal=False,
    )
    vjp_op = fa_vjp.PallasMosaicGpuFlashAttentionVjp(
        max_workspace_bytes=256 * 1024
    )
    grads, refs = self._run_direct_vjp(
        q,
        k,
        v,
        dout,
        vjp_op=vjp_op,
        mask=mask,
        ref_mask=ref_mask,
        logits_scale=0.0625,
        expect_cached_ds=True,
    )
    for got, ref in zip(grads, refs):
      self.assertTrue(jnp.all(jnp.isfinite(got)))
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )
    self.assertFalse(jnp.any(grads[0][:, 500:564]))

    # Sliding window under tight 256 KiB budget (tighter than ring buffer).
    q2, k2, v2, dout2 = _random_inputs(73, 1, 1024, 1024, 8, 4, 256, 256)
    win_mask = base.Mask(causal_mask=base.CausalMask(window_size=256))
    attn_tight = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp(
            max_workspace_bytes=256 * 1024
        )
    )
    self._check_vjp(
        q2,
        k2,
        v2,
        dout2,
        attn=attn_tight,
        mask=win_mask,
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )

  def test_d256_min_seq_q_indices_and_vmap(self):
    # 1. Minimum supported sequence lengths (seq_q=64, seq_kv=128).
    q_min, k_min, v_min, dout_min = _random_inputs(
        81, 1, 64, 128, 4, 2, 256, 256
    )
    self._check_vjp(
        q_min,
        k_min,
        v_min,
        dout_min,
        mask=base.Mask(is_causal=True),
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )

    # 2. Explicit q_indices disables static sliding-window ring wrapping.
    q_idx_in, k_idx_in, v_idx_in, dout_idx_in = _random_inputs(
        83, 1, 512, 512, 4, 2, 256, 256
    )
    q_indices = jnp.arange(512, dtype=jnp.int32)[None, :]
    win_mask = base.Mask(causal_mask=base.CausalMask(window_size=128))
    self.assertIsNone(sm100.static_kv_window(win_mask, q_indices, None))
    self._check_vjp(
        q_idx_in,
        k_idx_in,
        v_idx_in,
        dout_idx_in,
        mask=win_mask,
        q_indices=q_indices,
        logits_scale=0.0625,
        rtol=2e-2,
        atol={0.99: 2e-2, 1.0: 0.15},
        expect_cached_ds=True,
    )

    # 3. Outer jax.vmap over batch axis executes cached_ds accurately.
    q_vm, k_vm, v_vm, dout_vm = _random_inputs(85, 3, 512, 512, 4, 2, 256, 256)
    causal_mask = base.Mask(is_causal=True)
    _, _, refs = _reference_fwd_and_vjp(
        q_vm, k_vm, v_vm, dout_vm, mask=causal_mask, logits_scale=0.0625
    )
    attn = fa.PallasMosaicGpuFlashAttention(
        vjp=fa_vjp.PallasMosaicGpuFlashAttentionVjp()
    )

    def single_vjp(q_, k_, v_, do_):
      _, bwd = jax.vjp(
          lambda qq, kk, vv: attn(
              qq, kk, vv, mask=causal_mask, logits_scale=0.0625
          ),
          q_,
          k_,
          v_,
      )
      return bwd(do_)

    vmapped = jax.jit(jax.vmap(single_vjp))
    self.assertIn(
        _CACHED_DS_KERNEL, vmapped.lower(q_vm, k_vm, v_vm, dout_vm).as_text()
    )
    grads = vmapped(q_vm, k_vm, v_vm, dout_vm)
    for got, ref in zip(grads, refs):
      test_utils.assert_trees_all_close(
          got.astype(jnp.float32),
          ref,
          rtol=2e-2,
          atol={0.99: 2e-2, 1.0: 0.15},
      )


if __name__ == "__main__":
  absltest.main()
