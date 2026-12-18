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
"""Bit-exactness tests for the SparseCore Batched RPA metadata scheduler."""

import dataclasses
import os
from unittest import mock

_LIBTPU_FLAG = "--xla_tpu_use_dynamic_smem_negotiation=true"
if _LIBTPU_FLAG not in os.environ.get("LIBTPU_INIT_ARGS", ""):
  os.environ["LIBTPU_INIT_ARGS"] = (
      os.environ.get("LIBTPU_INIT_ARGS", "") + f" {_LIBTPU_FLAG}"
  ).strip()

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import scheduler as scheduler_lib
from tokamax._src.ops.batched_rpa.kernel import scheduler_cp
from tokamax._src.ops.batched_rpa.kernel import scheduler_sc

jax.config.parse_flags_with_absl()


def _make_cfgs(
    *,
    mode: configs.RpaCase,
    num_seqs: int,
    pages_per_seq: int,
    total_q_tokens: int,
    page_size: int = 128,
    bq_sz: int = 1,
    bkv_sz: int = 512,
    batch_size: int = 8,
    sliding_window: int | None = None,
    causal: bool = True,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    decode_query_size: int = 1,
    skip_kv_update: bool = False,
    has_page_bitmask: bool = False,
    cp_group_size: int | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
) -> configs.RpaConfigs:
  tpu_info = pltpu.get_tpu_info()
  model_cfgs = configs.ModelConfigs(
      num_q_heads=16,
      num_kv_heads=2,
      head_dim=128,
      mask_value=float(jnp.finfo(jnp.bfloat16).min),
      sm_scale=float(128**-0.5),
      sliding_window=sliding_window,
      causal=causal,
  )
  serve_cfgs = configs.ServingConfigs(
      num_seqs=num_seqs,
      page_size=page_size,
      total_q_tokens=total_q_tokens,
      num_page_indices=num_seqs * pages_per_seq,
      dtype_q=jnp.bfloat16,
      dtype_kv=jnp.bfloat16,
      dtype_out=jnp.bfloat16,
      kv_layout=kv_layout,
      decode_query_size=decode_query_size,
      cp_group_size=cp_group_size,
      attention_scope=attention_scope,
      skip_kv_update=skip_kv_update,
      has_page_bitmask=has_page_bitmask,
  )
  block = configs.BlockSizes(
      bq_sz=bq_sz,
      bq_c_sz=bq_sz,
      bkv_sz=bkv_sz,
      batch_size=batch_size,
  )
  return configs.RpaConfigs(
      block=block,
      model=model_cfgs,
      serve=serve_cfgs,
      mode=mode,
      vmem_limit_bytes=int(tpu_info.vmem_capacity_bytes),
  )


class SchedulerScTest(parameterized.TestCase):

  def _require_sparsecore(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      sc_info = pltpu.get_tpu_info().sparse_core
    except Exception:  # pylint: disable=broad-exception-caught
      self.skipTest("Failed to query TPU info.")
    if sc_info is None:
      self.skipTest("Requires TPU with SparseCore.")

  def _assert_sc_matches_scalar(
      self,
      *,
      q_lens: list[int],
      kv_lens: list[int],
      distribution: list[int],
      mode: configs.RpaCase,
      pages_per_seq: int,
      page_size: int = 128,
      bq_sz: int = 1,
      bkv_sz: int = 512,
      batch_size: int = 8,
      sliding_window: int | None = None,
      causal: bool = True,
      kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
      decode_query_size: int = 1,
      skip_kv_update: bool = False,
      has_page_bitmask: bool = False,
      scheduler: scheduler_lib.BaseScheduler | None = None,
      extra_scalars: tuple[jax.Array, ...] = (),
      seed: int = 42,
  ):
    self._require_sparsecore()
    if scheduler is None:
      scheduler = scheduler_lib.BaseScheduler()

    num_seqs = len(kv_lens)
    cu_q_lens_np = np.zeros(num_seqs + 1, dtype=np.int32)
    np.cumsum(q_lens, out=cu_q_lens_np[1:])
    total_q_tokens = max(1, int(cu_q_lens_np[-1]))

    rng = np.random.default_rng(seed)
    page_indices_np = rng.integers(
        0, max(16, num_seqs * pages_per_seq * 2),
        size=(num_seqs * pages_per_seq,),
        dtype=np.int32,
    )
    cu_q_lens = jnp.asarray(cu_q_lens_np)
    kv_lens_arr = jnp.asarray(kv_lens, dtype=jnp.int32)
    q_lens_arr = cu_q_lens[1:] - cu_q_lens[:-1]
    kv_cache_lens, kv_new_lens, q_offsets = scheduler.get_kv_lens(
        kv_lens_arr, q_lens_arr, page_size, extra_scalars=extra_scalars
    )
    dist_arr = jnp.asarray(distribution, dtype=jnp.int32)
    page_indices = jnp.asarray(page_indices_np)

    cfgs = _make_cfgs(
        mode=mode,
        num_seqs=num_seqs,
        pages_per_seq=pages_per_seq,
        total_q_tokens=total_q_tokens,
        page_size=page_size,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        batch_size=batch_size,
        sliding_window=sliding_window,
        causal=causal,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        skip_kv_update=skip_kv_update,
        has_page_bitmask=has_page_bitmask,
        cp_group_size=scheduler.get_cp_group_size(),
        attention_scope=scheduler.scope,
    )

    ref_fn = jax.jit(
        lambda *args: scheduler_lib.generate_rpa_metadata(
            *args,
            cfgs=cfgs,
            scheduler=scheduler,
            extra_scalars=extra_scalars,
            use_sparsecore=False,
        )
    )
    sc_fn = jax.jit(
        lambda *args: scheduler_lib.generate_rpa_metadata(
            *args,
            cfgs=cfgs,
            scheduler=scheduler,
            extra_scalars=extra_scalars,
            use_sparsecore=True,
        )
    )

    ref = ref_fn(
        cu_q_lens, q_offsets, kv_cache_lens, kv_new_lens, dist_arr, page_indices
    )
    sc = sc_fn(
        cu_q_lens, q_offsets, kv_cache_lens, kv_new_lens, dist_arr, page_indices
    )
    ref_steps = int(np.asarray(ref.actual_steps)[0])
    sc_steps = int(np.asarray(sc.actual_steps)[0])
    self.assertEqual(sc_steps, ref_steps, "actual_steps mismatch")

    if ref_steps > 0:
      n_words = ref_steps * ref.words_per_step
      ref_data = np.asarray(ref.data)[:n_words]
      sc_data = np.asarray(sc.data)[:n_words]
      np.testing.assert_array_equal(sc_data, ref_data)

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_full_head_along_sublane",
          mode=configs.RpaCase.DECODE,
          num_seqs=128,
          active_decode=32,
          active_mixed=0,
          pages_per_seq=256,
          bq_sz=1,
          bkv_sz=1280,
          batch_size=8,
      ),
      dict(
          testcase_name="decode_swa_head_along_sublane",
          mode=configs.RpaCase.DECODE,
          num_seqs=128,
          active_decode=32,
          active_mixed=0,
          pages_per_seq=256,
          bq_sz=1,
          bkv_sz=1024,
          batch_size=8,
          sliding_window=4097,
      ),
      dict(
          testcase_name="decode_full_seq_along_lane",
          mode=configs.RpaCase.DECODE,
          num_seqs=64,
          active_decode=24,
          active_mixed=0,
          pages_per_seq=64,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
      ),
      dict(
          testcase_name="decode_mtp_q4_seq_along_lane",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=19,
          active_mixed=0,
          pages_per_seq=32,
          bq_sz=4,
          bkv_sz=512,
          batch_size=4,
          decode_query_size=4,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
      ),
      dict(
          testcase_name="decode_non_causal_head_along_sublane",
          mode=configs.RpaCase.DECODE,
          num_seqs=16,
          active_decode=11,
          active_mixed=0,
          pages_per_seq=32,
          page_size=16,
          bq_sz=8,
          bkv_sz=128,
          batch_size=4,
          decode_query_size=8,
          causal=False,
      ),
      dict(
          testcase_name="decode_skip_kv_update_head",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=16,
          active_mixed=0,
          pages_per_seq=32,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
          skip_kv_update=True,
      ),
      dict(
          testcase_name="decode_skip_kv_update_seq",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=16,
          active_mixed=0,
          pages_per_seq=32,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
          skip_kv_update=True,
      ),
      dict(
          testcase_name="decode_page_bitmask_head",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=17,
          active_mixed=0,
          pages_per_seq=32,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
          has_page_bitmask=True,
      ),
      dict(
          testcase_name="decode_page_bitmask_seq",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=17,
          active_mixed=0,
          pages_per_seq=32,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
          has_page_bitmask=True,
      ),
      dict(
          testcase_name="decode_unaligned_seqs_pages_odd_batch",
          mode=configs.RpaCase.DECODE,
          num_seqs=7,
          active_decode=5,
          active_mixed=0,
          pages_per_seq=5,
          bq_sz=1,
          bkv_sz=256,
          batch_size=3,
      ),
      dict(
          testcase_name="decode_empty",
          mode=configs.RpaCase.DECODE,
          num_seqs=32,
          active_decode=0,
          active_mixed=0,
          pages_per_seq=16,
          bq_sz=1,
          bkv_sz=512,
          batch_size=8,
      ),
      dict(
          testcase_name="mixed_full_head_along_sublane",
          mode=configs.RpaCase.MIXED,
          num_seqs=32,
          active_decode=4,
          active_mixed=6,
          pages_per_seq=128,
          bq_sz=512,
          bkv_sz=512,
          batch_size=2,
      ),
      dict(
          testcase_name="mixed_swa_head_along_sublane",
          mode=configs.RpaCase.MIXED,
          num_seqs=32,
          active_decode=2,
          active_mixed=6,
          pages_per_seq=128,
          bq_sz=512,
          bkv_sz=512,
          batch_size=2,
          sliding_window=4097,
      ),
      dict(
          testcase_name="mixed_full_seq_along_lane",
          mode=configs.RpaCase.MIXED,
          num_seqs=16,
          active_decode=2,
          active_mixed=5,
          pages_per_seq=64,
          bq_sz=256,
          bkv_sz=512,
          batch_size=2,
          kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
      ),
      dict(
          testcase_name="mixed_non_causal_non_pow2_blocks",
          mode=configs.RpaCase.MIXED,
          num_seqs=10,
          active_decode=2,
          active_mixed=4,
          pages_per_seq=32,
          page_size=16,
          bq_sz=60,
          bkv_sz=48,
          batch_size=2,
          causal=False,
      ),
      dict(
          testcase_name="mixed_many_pages_fori_loop",
          mode=configs.RpaCase.MIXED,
          num_seqs=8,
          active_decode=2,
          active_mixed=4,
          pages_per_seq=256,
          page_size=4,
          bq_sz=16,
          bkv_sz=128,
          batch_size=2,
      ),
      dict(
          testcase_name="mixed_empty",
          mode=configs.RpaCase.MIXED,
          num_seqs=32,
          active_decode=8,
          active_mixed=0,
          pages_per_seq=16,
          bq_sz=128,
          bkv_sz=512,
          batch_size=2,
      ),
  )
  def test_bit_exact_against_scalar(
      self,
      *,
      mode,
      num_seqs,
      active_decode,
      active_mixed,
      pages_per_seq,
      page_size=128,
      bq_sz=1,
      bkv_sz=512,
      batch_size=8,
      sliding_window=None,
      causal=True,
      kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
      decode_query_size=1,
      skip_kv_update=False,
      has_page_bitmask=False,
  ):
    rng = np.random.default_rng(123)
    max_kv = pages_per_seq * page_size
    q_lens = [0] * num_seqs
    kv_lens = [0] * num_seqs

    for i in range(active_decode):
      ql = int(rng.integers(1, decode_query_size + 1))
      kvl = int(rng.integers(ql, max_kv + 1))
      q_lens[i] = ql
      kv_lens[i] = kvl

    for i in range(active_decode, active_decode + active_mixed):
      kvl = int(rng.integers(1, max_kv + 1))
      ql = int(rng.integers(1, min(kvl, bq_sz * 3) + 1))
      q_lens[i] = ql
      kv_lens[i] = kvl

    total_active = active_decode + active_mixed
    distribution = [active_decode, active_decode, total_active]
    self._assert_sc_matches_scalar(
        q_lens=q_lens,
        kv_lens=kv_lens,
        distribution=distribution,
        mode=mode,
        pages_per_seq=pages_per_seq,
        page_size=page_size,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        batch_size=batch_size,
        sliding_window=sliding_window,
        causal=causal,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        skip_kv_update=skip_kv_update,
        has_page_bitmask=has_page_bitmask,
    )

  def test_sparse_sequence_gaps_fallback_gather(self):
    # Exercises the HBM indirect-gather fallback when active sequences within a
    # single 16-lane vector span > 16 sequence indices due to empty gaps.
    num_seqs = 64
    q_lens = [0] * num_seqs
    kv_lens = [0] * num_seqs
    for idx in (0, 20, 45, 63):
      q_lens[idx] = 1
      kv_lens[idx] = 300
    self._assert_sc_matches_scalar(
        q_lens=q_lens,
        kv_lens=kv_lens,
        distribution=[num_seqs, num_seqs, num_seqs],
        mode=configs.RpaCase.DECODE,
        pages_per_seq=8,
        page_size=128,
        bq_sz=1,
        bkv_sz=256,
        batch_size=8,
    )

  @parameterized.product(
      kv_layout=[
          configs.KVLayout.HEAD_ALONG_SUBLANE,
          configs.KVLayout.SEQ_ALONG_LANE,
      ],
      cp_rank=[0, 1, 2, 3],
      scheduler_kind=["cache", "new_tokens"],
  )
  def test_context_parallel_schedulers_bit_exact(
      self, kv_layout, cp_rank, scheduler_kind
  ):
    cp_group_size = 4
    if scheduler_kind == "cache":
      sched = scheduler_cp.StripedCacheScheduler(cp_group_size=cp_group_size)
    else:
      sched = scheduler_cp.StripedNewTokensScheduler(
          cp_group_size=cp_group_size
      )
    extra_scalars = (jnp.array([cp_rank], dtype=jnp.int32),)
    q_lens = [1, 1, 200, 512, 0, 0, 0, 0]
    kv_lens = [1000, 2048, 1500, 1024, 0, 0, 0, 0]
    self._assert_sc_matches_scalar(
        q_lens=q_lens,
        kv_lens=kv_lens,
        distribution=[2, 2, 4],
        mode=configs.RpaCase.MIXED,
        pages_per_seq=16,
        page_size=128,
        bq_sz=128,
        bkv_sz=512,
        batch_size=2,
        kv_layout=kv_layout,
        scheduler=sched,
        extra_scalars=extra_scalars,
    )

  def test_custom_scheduler_disables_sparsecore(self):
    class CustomScheduler(scheduler_lib.BaseScheduler):
      pass

    self.assertTrue(scheduler_lib.BaseScheduler().supports_sparsecore())
    self.assertTrue(
        scheduler_cp.StripedCacheScheduler(cp_group_size=2).supports_sparsecore()
    )
    self.assertTrue(
        scheduler_cp.StripedNewTokensScheduler(
            cp_group_size=2
        ).supports_sparsecore()
    )
    self.assertFalse(CustomScheduler().supports_sparsecore())

  def test_should_use_sparsecore_heuristic(self):
    self._require_sparsecore()
    short_mixed_bs1 = _make_cfgs(
        mode=configs.RpaCase.MIXED,
        num_seqs=2,
        pages_per_seq=32,
        total_q_tokens=2048,
        page_size=256,
        bq_sz=256,
        bkv_sz=512,
        batch_size=1,
    )
    self.assertFalse(scheduler_sc.should_use_sparsecore(short_mixed_bs1))

    long_mixed_bs1 = _make_cfgs(
        mode=configs.RpaCase.MIXED,
        num_seqs=2,
        pages_per_seq=256,
        total_q_tokens=2048,
        page_size=256,
        bq_sz=256,
        bkv_sz=512,
        batch_size=1,
    )
    self.assertTrue(scheduler_sc.should_use_sparsecore(long_mixed_bs1))

    short_mixed_bs2 = _make_cfgs(
        mode=configs.RpaCase.MIXED,
        num_seqs=2,
        pages_per_seq=32,
        total_q_tokens=2048,
        page_size=256,
        bq_sz=256,
        bkv_sz=512,
        batch_size=2,
    )
    self.assertTrue(scheduler_sc.should_use_sparsecore(short_mixed_bs2))

    decode_bs1 = _make_cfgs(
        mode=configs.RpaCase.DECODE,
        num_seqs=2,
        pages_per_seq=32,
        total_q_tokens=2,
        page_size=256,
        bq_sz=1,
        bkv_sz=512,
        batch_size=1,
    )
    self.assertTrue(scheduler_sc.should_use_sparsecore(decode_bs1))

  def test_decode_query_size_gt_bq_sz_falls_back(self):
    self._require_sparsecore()
    cfgs = _make_cfgs(
        mode=configs.RpaCase.DECODE,
        num_seqs=16,
        pages_per_seq=8,
        total_q_tokens=64,
        page_size=128,
        bq_sz=2,
        bkv_sz=256,
        batch_size=4,
        decode_query_size=4,
    )
    reason = scheduler_sc.get_unsupported_reason(
        cfgs,
        supports_sparsecore_scheduler=True,
        extra_scalars=(),
        interpret=False,
    )
    self.assertIsNotNone(reason)
    self.assertIn("decode_query_size", reason)

    sched = scheduler_lib.BaseScheduler()
    cu_q_lens = jnp.arange(17, dtype=jnp.int32) * 4
    kv_lens = jnp.full((16,), 200, dtype=jnp.int32)
    kv_c, kv_n, q_off = sched.get_kv_lens(
        kv_lens, cu_q_lens[1:] - cu_q_lens[:-1], 128
    )
    dist = jnp.array([16, 16, 16], dtype=jnp.int32)
    pages = jnp.arange(128, dtype=jnp.int32)
    with self.assertRaises(NotImplementedError):
      scheduler_lib.generate_rpa_metadata(
          cu_q_lens, q_off, kv_c, kv_n, dist, pages,
          cfgs=cfgs, scheduler=sched, use_sparsecore=True,
      )
    # Default auto mode falls back cleanly to scalar SMEM with bit-exact output.
    ref = jax.jit(
        lambda *a: scheduler_lib.generate_rpa_metadata(
            *a, cfgs=cfgs, scheduler=sched, use_sparsecore=False
        )
    )(cu_q_lens, q_off, kv_c, kv_n, dist, pages)
    auto = jax.jit(
        lambda *a: scheduler_lib.generate_rpa_metadata(
            *a, cfgs=cfgs, scheduler=sched, use_sparsecore=None
        )
    )(cu_q_lens, q_off, kv_c, kv_n, dist, pages)
    np.testing.assert_array_equal(
        np.asarray(auto.actual_steps), np.asarray(ref.actual_steps)
    )
    n_words = int(np.asarray(ref.actual_steps)[0]) * ref.words_per_step
    np.testing.assert_array_equal(
        np.asarray(auto.data)[:n_words], np.asarray(ref.data)[:n_words]
    )

  def test_gen8_64b_dma_granule_alignment(self):
    self._require_sparsecore()
    # Exercises pages_per_seq=8 (32B, unaligned to 64B) and odd words_per_step
    # under a 64B (16-word) SparseCore DMA granule (Gen 8 TPUs).
    cfgs = _make_cfgs(
        mode=configs.RpaCase.DECODE,
        num_seqs=32,
        pages_per_seq=8,
        total_q_tokens=32,
        page_size=128,
        bq_sz=1,
        bkv_sz=256,
        batch_size=2,
    )
    real_tpu = pltpu.get_tpu_info()
    assert real_tpu.sparse_core is not None
    gen8_sc = dataclasses.replace(
        real_tpu.sparse_core, dma_granule_size_bytes=64
    )
    gen8_tpu = dataclasses.replace(real_tpu, sparse_core=gen8_sc)
    selection = scheduler_sc._select_chunk_and_window(cfgs, gen8_tpu)
    self.assertIsNotNone(selection)
    chunk_steps, _, _, _ = selection
    # 64B granule = 16 int32 words => chunk_steps must be a multiple of 16.
    self.assertEqual(chunk_steps % 16, 0)

    sched = scheduler_lib.BaseScheduler()
    cu_q_lens = jnp.arange(33, dtype=jnp.int32)
    kv_lens = jnp.full((32,), 700, dtype=jnp.int32)
    kv_c, kv_n, q_off = sched.get_kv_lens(
        kv_lens, cu_q_lens[1:] - cu_q_lens[:-1], 128
    )
    dist = jnp.array([32, 32, 32], dtype=jnp.int32)
    pages = jnp.arange(32 * 8, dtype=jnp.int32)

    ref = jax.jit(
        lambda *a: scheduler_lib.generate_rpa_metadata(
            *a, cfgs=cfgs, scheduler=sched, use_sparsecore=False
        )
    )(cu_q_lens, q_off, kv_c, kv_n, dist, pages)
    with mock.patch.object(pltpu, "get_tpu_info", return_value=gen8_tpu):
      self.assertIsNone(
          scheduler_sc.get_unsupported_reason(
              cfgs,
              supports_sparsecore_scheduler=True,
              extra_scalars=(),
              interpret=False,
          )
      )
      sc = jax.jit(
          lambda *a: scheduler_lib.generate_rpa_metadata(
              *a, cfgs=cfgs, scheduler=sched, use_sparsecore=True
          )
      )(cu_q_lens, q_off, kv_c, kv_n, dist, pages)
    np.testing.assert_array_equal(
        np.asarray(sc.actual_steps), np.asarray(ref.actual_steps)
    )
    n_words = int(np.asarray(ref.actual_steps)[0]) * ref.words_per_step
    np.testing.assert_array_equal(
        np.asarray(sc.data)[:n_words], np.asarray(ref.data)[:n_words]
    )


if __name__ == "__main__":
  absltest.main()
