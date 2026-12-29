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
"""Tests for base Lightning Indexer operator and argument specs."""

import collections
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import benchmarking
from tokamax._src.ops.lightning_indexer import api
from tokamax._src.ops.lightning_indexer import arg_specs
from tokamax._src.ops.lightning_indexer import base
from tokamax._src.ops.lightning_indexer import pallas_mosaic_tpu
from tokamax._src.ops.lightning_indexer import reference
from tokamax._src.ops.lightning_indexer import test_base
from tokamax._src.ops.lightning_indexer.kernel import config as kernel_config
from tokamax._src.ops.lightning_indexer.kernel import metadata
from tokamax._src.ops.lightning_indexer.kernel import streamindex_topk as kernel_lib

KVLayout = kernel_config.KVLayout


class LightningIndexerBaseTest(test_base.LightningIndexerTestBase):

  def __init__(self, *args):
    super().__init__(*args, topk_fn=base.LightningIndexer())

  def test_validation_errors(self):
    op = base.LightningIndexer()
    inputs = test_base.make_test_inputs([1, 2], [128, 256], seed=0)

    with self.assertRaisesRegex(ValueError, "k must be positive"):
      op.bind(**inputs, k=0)

    with self.assertRaisesRegex(ValueError, "compression_ratio must be a"):
      op.bind(**inputs, k=16, compression_ratio=3)

    bad_cu_q: dict[str, Any] = {
        **inputs,
        "cu_q_lens": jnp.zeros((5,), dtype=jnp.int32),
    }
    with self.assertRaisesRegex(ValueError, "cu_q_lens length"):
      op.bind(**bad_cu_q, k=16)

    bad_pages: dict[str, Any] = {
        **inputs,
        "page_indices": jnp.zeros((5,), dtype=jnp.int32),
    }
    with self.assertRaisesRegex(ValueError, "page_indices length"):
      op.bind(**bad_pages, k=16)

  def test_complete_blocks_only_hides_open_block(self):
    # Block `g` scores `g + 1`, so a token's own open block `pos // 4` would
    # always be its best block.
    cr, num_tokens, k = 4, 32, 4
    q = jnp.ones((num_tokens, 4, 128), jnp.bfloat16)
    groups = jnp.arange(1, num_tokens // cr + 1, dtype=jnp.float32)
    keys = jnp.broadcast_to(groups[:, None] / 512, (num_tokens // cr, 128))
    cache_kv = test_base.pack_bf16_cache(keys[None])
    args = dict(
        q=q,
        indexer_weights=None,
        cache_kv=cache_kv,
        seq_lens=jnp.asarray([num_tokens], jnp.int32),
        page_indices=jnp.asarray([0], jnp.int32),
        cu_q_lens=jnp.asarray([0, num_tokens], jnp.int32),
        distribution=jnp.asarray([0, 0, 1], jnp.int32),
        k=k,
        compression_ratio=cr,
    )
    op = base.LightningIndexer()
    inclusive = np.asarray(op(**args))
    complete = np.asarray(op(**args, complete_blocks_only=True))
    for pos in range(num_tokens):
      last_incl, last_comp = pos // cr, (pos + 1) // cr - 1
      want_incl = list(range(last_incl, max(-1, last_incl - k), -1))
      want_comp = list(range(last_comp, max(-1, last_comp - k), -1))
      np.testing.assert_array_equal(
          inclusive[pos], want_incl + [-1] * (k - len(want_incl))
      )
      np.testing.assert_array_equal(
          complete[pos], want_comp + [-1] * (k - len(want_comp))
      )
      if pos % cr != cr - 1:
        self.assertNotIn(pos // cr, complete[pos].tolist())

  @parameterized.parameters(
      KVLayout.HEAD_ALONG_SUBLANE, KVLayout.SEQ_ALONG_LANE
  )
  def test_bf16_kv_uniform_weights_matches_numpy(self, kv_layout):
    q_lens = [1, 1, 3]
    seq_lens = [2048, 200, 1024]
    page_size, pages_per_seq, compression_ratio, k = 128, 4, 4, 128
    inputs = test_base.make_test_inputs(
        q_lens,
        seq_lens,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        kv_layout=kv_layout,
        seed=5,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
    )
    self.assertIsNone(inputs["indexer_weights"])
    self.assertEqual(
        inputs["cache_kv"].shape,
        kernel_lib.get_kv_cache_shape(
            inputs["cache_kv"].shape[0],
            page_size,
            128,
            kv_layout,
            cache_dtype=jnp.bfloat16,
        ),
    )
    idxs, bits = base.LightningIndexer()(
        **inputs,
        k=k,
        compression_ratio=compression_ratio,
        kv_layout=kv_layout,
        return_scores=True,
    )
    idxs, scores = np.asarray(idxs), np.asarray(bits).view(np.float32)

    # Independent float64 recomputation of the documented score.
    q = np.asarray(inputs["q"].astype(jnp.float32), np.float64)
    cache = np.asarray(inputs["cache_kv"].astype(jnp.float32), np.float64)
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
      keys = cache.reshape(cache.shape[0], -1, page_size).swapaxes(1, 2)
    else:
      keys = cache.reshape(cache.shape[0], page_size, -1)
    pages = np.asarray(inputs["page_indices"]).reshape(len(q_lens), -1)
    cu = np.concatenate([[0], np.cumsum(q_lens)])
    for s, (q_len, seq_len) in enumerate(zip(q_lens, seq_lens)):
      seq_keys = keys[pages[s]].reshape(-1, 128)
      for i in range(q_len):
        t = cu[s] + i
        visible = min(
            seq_len // compression_ratio,
            (seq_len - q_len + i) // compression_ratio + 1,
        )
        want = np.maximum(q[t] @ seq_keys[:visible].T, 0).sum(0)
        # Highest score first, then lowest index.
        order = np.lexsort((np.arange(visible), -want))[:k]
        num_valid = min(k, visible)
        np.testing.assert_array_equal(idxs[t, :num_valid], order)
        np.testing.assert_array_equal(idxs[t, num_valid:], -1)
        np.testing.assert_allclose(
            scores[t, :num_valid], want[order], rtol=1e-5, atol=1e-6
        )
        self.assertTrue(np.all(np.isneginf(scores[t, num_valid:])))

  def test_unsorted_reference_is_index_ordered(self):
    inputs = test_base.make_test_inputs(
        [1, 1, 8], [512, 40, 512], seed=4, uniform_weights=True
    )
    op = base.LightningIndexer()
    kwargs = dict(k=64, compression_ratio=1, return_scores=True)
    s_idx, s_bits = map(np.asarray, op(**inputs, **kwargs))
    u_idx, u_bits = map(np.asarray, op(**inputs, **kwargs, sorted=False))
    for row in range(s_idx.shape[0]):
      n = int(np.sum(s_idx[row] >= 0))
      order = np.argsort(s_idx[row][:n])
      np.testing.assert_array_equal(u_idx[row][:n], s_idx[row][:n][order])
      np.testing.assert_array_equal(u_bits[row][:n], s_bits[row][:n][order])
      np.testing.assert_array_equal(u_idx[row][n:], -1)
      np.testing.assert_array_equal(u_bits[row][n:], test_base.BITS_NEG_INF)

  def test_uniform_weights_equal_explicit_unit_weights(self):
    inputs = test_base.make_test_inputs(
        [1, 1, 4], [512, 300, 512], seed=3, uniform_weights=True
    )
    op = base.LightningIndexer()
    kwargs = dict(k=32, compression_ratio=1, return_scores=True)
    uniform = op(**inputs, **kwargs)
    explicit = op(
        **dict(
            inputs, indexer_weights=jnp.ones(inputs["q"].shape[:2], jnp.float32)
        ),
        **kwargs,
    )
    for a, b in zip(uniform, explicit, strict=True):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  @parameterized.named_parameters(
      (
          "unsupported_dtype",
          (8, 32, 4, 256),
          jnp.float32,
          "uint8 .* or bfloat16",
      ),
      # The uint8 record width must be `align_to(128 + 1, 128) = 256` bytes.
      ("malformed_shape", (8, 32, 4, 128), jnp.uint8, "expects uint8"),
      ("non_4d", (8, 128, 256), jnp.uint8, "must be 4-D"),
  )
  def test_reference_rejects_bad_cache(self, shape, dtype, regex):
    inputs = test_base.make_test_inputs([1, 2], [128, 256], seed=0)
    inputs["cache_kv"] = jnp.zeros(shape, dtype)
    with self.assertRaisesRegex(ValueError, regex):
      reference.lightning_indexer(**inputs, k=16)

  def test_relu_ties_break_by_lowest_index(self):
    inputs = test_base.make_test_inputs(
        [1, 1],
        [2048, 2048],
        page_size=128,
        pages_per_seq=4,
        seed=9,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
        relu_ties=True,
    )
    idxs, bits = base.LightningIndexer()(
        **inputs, k=256, compression_ratio=4, return_scores=True
    )
    idxs, scores = np.asarray(idxs), np.asarray(bits).view(np.float32)
    for row in range(idxs.shape[0]):
      zero = scores[row] == 0
      self.assertGreater(np.sum(zero), 0)
      self.assertTrue(np.all(scores[row][~zero] > 0))
      # The zero-score slots hold the lowest zero-score indices, ascending.
      positive = set(idxs[row][~zero].tolist())
      expected_zero = [i for i in range(512) if i not in positive][
          : np.sum(zero)
      ]
      zero_idxs = idxs[row][zero]
      np.testing.assert_array_equal(zero_idxs, expected_zero)

  @parameterized.parameters(2, 8)
  def test_context_parallel_reconstructs_global_topk(self, cp_size: int):
    rng = np.random.default_rng(123 + cp_size)
    compression_ratio = 4
    interleave_size = 4
    interleave_c = interleave_size // compression_ratio
    seq_len = 1024
    global_c = seq_len // compression_ratio
    local_page_size = global_c // cp_size
    k = 16

    keys_full = jnp.asarray(
        rng.standard_normal((1, global_c, 128), dtype=np.float32)
    )
    q = jnp.asarray(rng.standard_normal((2, 4, 128), dtype=np.float32))
    weights = jnp.asarray(
        rng.uniform(0.25, 1.75, size=(2, 4)).astype(np.float32)
    )
    seq_lens = jnp.asarray([seq_len], dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 2], dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

    op = base.LightningIndexer()
    global_cache = test_base.quantize_and_pack_cache(keys_full)
    expected_idxs, expected_bits = op(
        q=q,
        indexer_weights=weights,
        cache_kv=global_cache,
        seq_lens=seq_lens,
        page_indices=jnp.asarray([0], dtype=jnp.int32),
        cu_q_lens=cu_q_lens,
        distribution=dist,
        k=k,
        compression_ratio=compression_ratio,
        return_scores=True,
    )

    owner = (np.arange(global_c) // interleave_c) % cp_size
    cand_global_idxs = []
    cand_scores = []
    for r in range(cp_size):
      owned = np.flatnonzero(owner == r)
      padded = np.zeros((1, local_page_size, 128), dtype=np.float32)
      padded[0, : len(owned)] = np.asarray(keys_full[0, owned])
      rank_cache = test_base.quantize_and_pack_cache(jnp.asarray(padded))
      rank_idxs, rank_bits = op(
          q=q,
          indexer_weights=weights,
          cache_kv=rank_cache,
          seq_lens=seq_lens,
          page_indices=jnp.asarray([0], dtype=jnp.int32),
          cu_q_lens=cu_q_lens,
          distribution=dist,
          k=k,
          compression_ratio=compression_ratio,
          cp_size=cp_size,
          cp_rank=r,
          interleave_size=interleave_size,
          return_scores=True,
      )
      rank_scores = np.asarray(
          jax.lax.bitcast_convert_type(rank_bits, jnp.float32)
      )
      rank_global = np.asarray(
          metadata.cp_local_to_global(rank_idxs, r, cp_size, interleave_c)
      )
      rank_global = np.where(np.isfinite(rank_scores), rank_global, -1)
      cand_global_idxs.append(rank_global)
      cand_scores.append(rank_scores)

    all_idxs = np.concatenate(cand_global_idxs, axis=1)
    all_scores = np.concatenate(cand_scores, axis=1)
    top_order = np.argsort(-all_scores, axis=1)[:, :k]
    merged_idxs = np.take_along_axis(all_idxs, top_order, axis=1)
    merged_scores = np.take_along_axis(all_scores, top_order, axis=1)

    np.testing.assert_array_equal(
        np.sort(merged_idxs, axis=-1),
        np.sort(np.asarray(expected_idxs), axis=-1),
    )
    expected_scores = np.asarray(
        jax.lax.bitcast_convert_type(expected_bits, jnp.float32)
    )
    np.testing.assert_allclose(merged_scores, expected_scores, rtol=1e-5)

  def test_api_dispatch_errors_and_fallback(self):
    inputs = test_base.make_test_inputs([1, 2], [128, 256], seed=0)
    expected = np.asarray(
        api.lightning_indexer(**inputs, k=16, implementation="xla")
    )

    def _fail(**_):
      raise NotImplementedError("nope")

    np.testing.assert_array_equal(
        np.asarray(
            api.lightning_indexer(**inputs, k=16, implementation=(_fail, "xla"))
        ),
        expected,
    )
    unsupported = mock.Mock(
        side_effect=NotImplementedError("unsupported device")
    )
    with (
        mock.patch.object(
            api,
            "IMPLEMENTATIONS",
            immutabledict.immutabledict(
                mosaic=unsupported,
                xla=api.IMPLEMENTATIONS["xla"],
            ),
        ),
        mock.patch.object(api, "_DEFAULT_IMPLEMENTATION", ("mosaic", "xla")),
    ):
      np.testing.assert_array_equal(
          np.asarray(
              api.lightning_indexer(**inputs, k=16, implementation=None)
          ),
          expected,
      )
    unsupported.assert_called_once()
    np.testing.assert_array_equal(
        np.sort(
            np.asarray(
                api.lightning_indexer(**inputs, k=16, implementation=None)
            ),
            axis=-1,
        ),
        np.sort(expected, axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(
            api.lightning_indexer(
                **inputs, k=16, implementation=base.LightningIndexer()
            )
        ),
        expected,
    )

    with self.assertRaisesRegex(ValueError, "Unknown implementation: unknown"):
      api.lightning_indexer(
          **inputs,
          k=16,
          # pyrefly: ignore[bad-argument-type] - intentionally invalid name.
          implementation="unknown",
      )
    with self.assertRaisesRegex(ValueError, "Unknown implementation: unknown"):
      api.lightning_indexer(
          **inputs,
          k=16,
          # pyrefly: ignore[bad-argument-type] - intentionally invalid name.
          implementation=("unknown", "xla"),
      )
    with self.assertRaisesRegex(ValueError, "must not be an empty sequence"):
      api.lightning_indexer(**inputs, k=16, implementation=())
    with self.assertRaisesRegex(NotImplementedError, "nope"):
      api.lightning_indexer(**inputs, k=16, implementation=_fail)
    with self.assertRaisesRegex(NotImplementedError, "nope"):
      api.lightning_indexer(**inputs, k=16, implementation=(_fail,))
    with self.assertRaisesRegex(
        ExceptionGroup, "All implementations failed"
    ) as cm:
      api.lightning_indexer(**inputs, k=16, implementation=(_fail, _fail))
    self.assertLen(cm.exception.exceptions, 2)


class LightningIndexerArgSpecsTest(parameterized.TestCase):

  def test_arg_specs_unique_and_hashable(self):
    specs = arg_specs.ARG_SPECS
    self.assertGreaterEqual(len(specs), 51)

    names = [s.name for s in specs]
    duplicates = [k for k, v in collections.Counter(names).items() if v > 1]
    self.assertEmpty(duplicates)

    full_names = [s.full_name for s in specs]
    self.assertLen(set(full_names), len(specs))

    for spec in specs:
      self.assertIn("forward_only", spec.tags, spec.name)

    primary_specs = [s for s in specs if "primary" in s.tags]
    self.assertNotEmpty(primary_specs)
    self.assertLess(len(primary_specs), len(specs))

    args_set = {immutabledict.immutabledict(s.args) for s in specs}
    self.assertLen(args_set, len(specs))

  def test_all_arg_specs_bind_and_standardize(self):
    base_op = base.LightningIndexer()
    tpu_op = pallas_mosaic_tpu.PallasTpuLightningIndexer()
    for spec in arg_specs.ARG_SPECS:
      with self.subTest(spec.name):
        abstract_args: dict[str, Any] = {
            k: (
                jax.ShapeDtypeStruct(v.shape, v.dtype)
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in spec.args.items()
        }
        base_op.bind(**abstract_args)
        tpu_op.bind(**abstract_args)
        fn, args = benchmarking.standardize_function(
            api.lightning_indexer,
            kwargs=dict(spec.args, implementation="xla"),
            seed=None,
        )
        self.assertIsNotNone(jax.jit(fn).lower(args))

  def test_make_argspec_features_and_validation(self):
    # pylint: disable=protected-access
    make_spec = arg_specs._make_argspec

    default_spec = make_spec(name="default_test", batch_size=2, kv_len=1024)
    for optional_key in (
        "cp_size",
        "cp_rank",
        "interleave_size",
        "return_scores",
        "uniform_q_len",
    ):
      self.assertNotIn(optional_key, default_spec.args)

    s_base = [1024] * 4 + [2048] * 4
    unshuffled = make_spec(name="unshuffled", batch_size=8, s_list=s_base)
    shuffled = make_spec(
        name="shuffled", batch_size=8, s_list=s_base, shuffle_s_list=True
    )
    self.assertFalse(
        np.array_equal(unshuffled.args["seq_lens"], shuffled.args["seq_lens"])
    )
    np.testing.assert_array_equal(
        np.sort(unshuffled.args["seq_lens"]),
        np.sort(shuffled.args["seq_lens"]),
    )

    frag = make_spec(
        name="frag", batch_size=4, kv_len=2048, shuffle_page_indices=True
    )
    self.assertFalse(
        np.array_equal(frag.args["page_indices"], np.arange(8, dtype=np.int32))
    )
    np.testing.assert_array_equal(
        np.sort(frag.args["page_indices"]), np.arange(8, dtype=np.int32)
    )

    explicit = make_spec(
        name="explicit",
        batch_size=2,
        kv_len=1024,
        page_indices=[5, 2],
    )
    np.testing.assert_array_equal(
        explicit.args["page_indices"], np.array([5, 2], dtype=np.int32)
    )
    self.assertEqual(explicit.args["cache_kv"].shape[0], 6)

    spec_verify = make_spec(
        name="spec_verify",
        batch_size=5,
        t_list=[1, 1, 6, 6, 32],
        kv_len=2048,
        uniform_q_len=6,
    )
    np.testing.assert_array_equal(
        spec_verify.args["distribution"], np.array([2, 4, 5], dtype=np.int32)
    )
    self.assertEqual(spec_verify.args["uniform_q_len"], 6)

    cp_spec = make_spec(
        name="cp8",
        batch_size=4,
        kv_len=32768,
        page_size=1024,
        cp_size=8,
        cp_rank=3,
        interleave_size=4,
        return_scores=True,
    )
    self.assertEqual(cp_spec.args["cp_size"], 8)
    self.assertEqual(cp_spec.args["cp_rank"], 3)
    self.assertEqual(cp_spec.args["interleave_size"], 4)
    self.assertTrue(cp_spec.args["return_scores"])
    # 32768 / 4 = 8192 global compressed tokens -> 1024 per rank -> 4 pages/seq.
    self.assertEqual(cp_spec.args["page_indices"].shape, (16,))

    with self.assertRaisesRegex(ValueError, "batch_size must be positive"):
      make_spec(name="bad_b", batch_size=0)
    with self.assertRaisesRegex(ValueError, "must match batch_size"):
      make_spec(name="bad_t", batch_size=2, t_list=[1])
    with self.assertRaisesRegex(ValueError, "power of 2"):
      make_spec(name="bad_cr", compression_ratio=3)
    with self.assertRaisesRegex(ValueError, "cp_rank"):
      make_spec(name="bad_rank", cp_size=4, cp_rank=4, interleave_size=4)
    with self.assertRaisesRegex(ValueError, "multiple of compression_ratio"):
      make_spec(name="bad_il", cp_size=4, interleave_size=2)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      make_spec(name="bad_neg_page", batch_size=1, page_indices=[-1])
    with self.assertRaisesRegex(ValueError, "Cannot specify both"):
      make_spec(
          name="bad_both_pages",
          batch_size=1,
          page_indices=[0],
          shuffle_page_indices=True,
      )
    with self.assertRaisesRegex(ValueError, "uniform_q_len must be positive"):
      make_spec(name="bad_u", uniform_q_len=0)
    with self.assertRaisesRegex(ValueError, "multiple of the 128-lane"):
      make_spec(
          name="bad_sal_page",
          page_size=256,
          compression_ratio=4,
          kv_layout=KVLayout.SEQ_ALONG_LANE,
      )
    # pylint: enable=protected-access


if __name__ == "__main__":
  absltest.main()
