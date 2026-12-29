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
"""End-to-end TPU tests of `qsa_attention` against the float32 reference."""

from collections.abc import Mapping
import dataclasses
import inspect
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import wrapper
from tokamax._src.ops.experimental.qsa import reference
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.index_cache import update
from tokamax._src.ops.experimental.qsa.layer import qsa

# pylint: disable-next=protected-access  # Seeds the cache history.
_write_main_kv = qsa._write_main_kv

_PAGE_SIZE = 64
_HEAD_DIM = 256
# Raw-key ring entries per request: the open block plus up to 3 rejected
# speculative tokens.
_RING_SIZE = 8
_SCALES = immutabledict.immutabledict({"k_scale": 0.02, "v_scale": 0.02})

# Each case lists `(history_len, q_len)` per active request. With
# `topk_blocks = 512` and `compress_ratio = 4`, causal lengths up to 2051 are
# dense.
_CASES = (
    dict(testcase_name="decode_dense", requests=((0, 1), (516, 1), (2050, 1))),
    dict(
        testcase_name="decode_sparse",
        requests=((2051, 1), (3000, 1), (4095, 1)),
    ),
    dict(testcase_name="prefill", requests=((0, 64), (2020, 48))),
    dict(
        testcase_name="mixed_with_padding",
        requests=((100, 1), (2999, 1), (0, 40), (2040, 24)),
        num_tokens=80,
        num_decode=2,
    ),
    dict(
        testcase_name="multi_chunk",
        requests=((1500, 1000), (3000, 1)),
        num_tokens=1024,
    ),
    # Explicit per-token indexer weights and pooled-key RMSNorm weight.
    dict(
        testcase_name="weighted",
        requests=((2600, 1), (1000, 30), (2040, 20)),
        weighted=True,
    ),
    # `distribution[2] < max_num_seqs`: zero-padded inactive request slots.
    dict(
        testcase_name="inactive_slots",
        requests=((300, 1), (2500, 1), (0, 20)),
        num_tokens=32,
        num_decode=2,
        num_inactive=2,
    ),
)

_VARIANTS = (
    ("bf16_k1", jnp.bfloat16, 1),
    ("bf16_k2", jnp.bfloat16, 2),
    ("fp8_k1", jnp.float8_e4m3fn, 1),
    ("fp8_k2", jnp.float8_e4m3fn, 2),
)


def _build_test_params() -> tuple[dict[str, Any], ...]:
  """Crosses every case with every pool variant."""
  params = []
  for case in _CASES:
    for name, kv_dtype, num_kv_heads in _VARIANTS:
      params.append(
          dict(
              case,
              testcase_name=f"{case['testcase_name']}_{name}",
              kv_dtype=kv_dtype,
              num_kv_heads=num_kv_heads,
          )
      )
  return tuple(params)


def _dequantize(x: jax.Array, scale: float, dtype) -> jax.Array:
  info = jnp.finfo(dtype)
  y = jnp.clip(x.astype(jnp.float32) / scale, float(info.min), float(info.max))
  return y.astype(dtype).astype(jnp.float32) * scale


@dataclasses.dataclass(frozen=True)
class _Case:
  """Inputs of one `qsa_attention` step plus dense per-request histories.

  Request slots `[num_seqs, max_num_seqs)` are inactive and zero-padded.
  """

  q: jax.Array
  k: jax.Array
  v: jax.Array
  index_q: jax.Array
  index_k: jax.Array
  seq_k: jax.Array
  seq_v: jax.Array
  seq_index_k: jax.Array
  seq_lens: jax.Array
  query_start_loc: jax.Array
  block_tables: jax.Array
  hist: np.ndarray
  num_seqs: int
  num_pages: int
  num_real_tokens: int
  index_weights: jax.Array | None
  index_norm_weight: jax.Array | None
  # Index pool geometry: separate index page tables when not `None`.
  index_block_tables: jax.Array | None
  index_tables: jax.Array
  num_index_pages: int
  index_blocks_per_page: int
  raw_ring_indices: jax.Array | None
  num_ring_slots: int


def _make_case(
    config: config_lib.QsaConfig,
    requests: tuple[tuple[int, int], ...],
    num_tokens: int | None,
    *,
    num_inactive: int = 0,
    weighted: bool = False,
    index_blocks_per_page: int | None = None,
    permute_ring: bool = False,
    seed: int = 0,
) -> _Case:
  """Builds random histories and this step's token-major inputs.

  Args:
    config: Static `QsaConfig`.
    requests: `(history_len, q_len)` per active request.
    num_tokens: Padded number of token rows (`None`: no padding).
    num_inactive: Number of zero-padded inactive request slots.
    weighted: Whether to use explicit indexer and RMSNorm weights.
    index_blocks_per_page: Compressed keys per index page under separate index
      page tables. `None` shares the main block tables.
    permute_ring: Whether to assign shuffled ring slots (with spares).
    seed: Random seed.

  Returns:
    The case.
  """
  rng = np.random.default_rng(seed)
  num_seqs = len(requests)
  pad = (0, num_inactive)
  hist = np.array([h for h, _ in requests], np.int32)
  q_lens = np.array([n for _, n in requests], np.int32)
  seq_lens = np.pad(hist + q_lens, pad)
  pages_per_seq = -(-int(seq_lens.max()) // _PAGE_SIZE) + 1
  max_len = pages_per_seq * _PAGE_SIZE
  num_pages = num_seqs * pages_per_seq + 3
  tables = rng.permutation(num_pages)[: num_seqs * pages_per_seq]
  tables = tables.reshape(num_seqs, pages_per_seq).astype(np.int32)
  tables = np.pad(tables, (pad, (0, 0)))
  if index_blocks_per_page is None:
    blocks_per_page = _PAGE_SIZE // config.compress_ratio
    index_tables, index_block_tables = tables, None
    num_index_pages = num_pages
  else:
    blocks_per_page = index_blocks_per_page
    index_pages = -(-max_len // (blocks_per_page * config.compress_ratio))
    num_index_pages = num_seqs * index_pages + 2
    index_tables = rng.permutation(num_index_pages)[: num_seqs * index_pages]
    index_tables = index_tables.reshape(num_seqs, index_pages).astype(np.int32)
    index_tables = np.pad(index_tables, (pad, (0, 0)))
    index_block_tables = jnp.asarray(index_tables)
  num_ring_slots = num_seqs + num_inactive
  raw_ring_indices = None
  if permute_ring:
    num_ring_slots += 3
    raw_ring_indices = jnp.asarray(
        rng.permutation(num_ring_slots)[: num_seqs + num_inactive], jnp.int32
    )

  max_num_seqs = num_seqs + num_inactive
  kv_shape = (max_num_seqs, max_len, config.num_kv_heads, config.head_dim)
  seq_k = jnp.asarray(rng.normal(size=kv_shape), jnp.bfloat16)
  seq_v = jnp.asarray(rng.normal(size=kv_shape), jnp.bfloat16)
  seq_index_k = jnp.asarray(
      rng.normal(size=(max_num_seqs, max_len, config.index_head_dim)),
      jnp.bfloat16,
  )

  num_real = int(q_lens.sum())
  num_tokens = num_tokens or num_real
  query_start_loc = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
  query_start_loc = np.pad(query_start_loc, pad)
  tokens = batch_lib.token_metadata(
      jnp.asarray(query_start_loc), jnp.asarray(seq_lens), num_tokens, num_seqs
  )
  req, pos = tokens.req_ids, jnp.maximum(tokens.positions, 0)
  mask = tokens.valid[:, None, None]
  q = jnp.asarray(
      rng.normal(size=(num_tokens, config.num_q_heads, config.head_dim)),
      jnp.bfloat16,
  )
  index_q = jnp.asarray(
      rng.normal(
          size=(num_tokens, config.index_num_heads, config.index_head_dim)
      ),
      jnp.bfloat16,
  )
  index_weights = index_norm_weight = None
  if weighted:
    index_weights = jnp.asarray(
        rng.uniform(0.05, 0.2, size=(num_tokens, config.index_num_heads)),
        jnp.float32,
    )
    index_norm_weight = jnp.asarray(
        rng.uniform(0.5, 1.5, size=(config.index_head_dim,)), jnp.float32
    )
  return _Case(
      q=q,
      k=jnp.where(mask, seq_k[req, pos], 0),
      v=jnp.where(mask, seq_v[req, pos], 0),
      index_q=index_q,
      index_k=jnp.where(tokens.valid[:, None], seq_index_k[req, pos], 0),
      seq_k=seq_k,
      seq_v=seq_v,
      seq_index_k=seq_index_k,
      seq_lens=jnp.asarray(seq_lens),
      query_start_loc=jnp.asarray(query_start_loc),
      block_tables=jnp.asarray(tables),
      hist=hist,
      num_seqs=num_seqs,
      num_pages=num_pages,
      num_real_tokens=num_real,
      index_weights=index_weights,
      index_norm_weight=index_norm_weight,
      index_block_tables=index_block_tables,
      index_tables=jnp.asarray(index_tables),
      num_index_pages=num_index_pages,
      index_blocks_per_page=blocks_per_page,
      raw_ring_indices=raw_ring_indices,
      num_ring_slots=num_ring_slots,
  )


def _step_inputs(
    case: _Case,
    config: config_lib.QsaConfig,
    starts: np.ndarray,
    q_lens: np.ndarray,
    seed: int = 1,
) -> dict[str, jax.Array]:
  """Inputs of a step writing positions `starts[r] + [0, q_lens[r])`."""
  rng = np.random.default_rng(seed)
  num_tokens = int(q_lens.sum())
  qsl = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
  seq_lens = jnp.asarray(starts + q_lens, jnp.int32)
  tokens = batch_lib.token_metadata(qsl, seq_lens, num_tokens)
  req, pos = tokens.req_ids, tokens.positions
  return dict(
      q=jnp.asarray(
          rng.normal(size=(num_tokens, config.num_q_heads, config.head_dim)),
          jnp.bfloat16,
      ),
      k=case.seq_k[req, pos],
      v=case.seq_v[req, pos],
      index_q=jnp.asarray(
          rng.normal(
              size=(num_tokens, config.index_num_heads, config.index_head_dim)
          ),
          jnp.bfloat16,
      ),
      index_k=case.seq_index_k[req, pos],
      seq_lens=seq_lens,
      query_start_loc=qsl,
  )


def _seed_pools(
    case: _Case,
    config: config_lib.QsaConfig,
    kv_dtype,
    scales: Mapping[str, float],
    hist: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Writes `hist` tokens of each active request into fresh caches."""
  shape = wrapper.get_kv_cache_shape(
      case.num_pages,
      _PAGE_SIZE,
      config.num_kv_heads,
      config.head_dim,
      kv_dtype,
  )
  main_pool = jnp.zeros(shape, kv_dtype)
  index_pool = jnp.zeros(
      update.index_pool_shape(
          case.num_index_pages,
          case.index_blocks_per_page,
          config.index_head_dim,
      ),
      jnp.bfloat16,
  )
  raw_ring = jnp.zeros(
      (case.num_ring_slots, _RING_SIZE, config.index_head_dim), jnp.bfloat16
  )
  num_hist = int(hist.sum())
  if num_hist == 0:
    return main_pool, index_pool, raw_ring
  hist_start_loc = jnp.asarray(
      np.concatenate([[0], np.cumsum(hist)]).astype(np.int32)
  )
  tokens = batch_lib.token_metadata(hist_start_loc, jnp.asarray(hist), num_hist)
  req, pos = tokens.req_ids, tokens.positions
  tables = case.block_tables[: case.num_seqs]
  ring_indices = case.raw_ring_indices
  if ring_indices is not None:
    ring_indices = ring_indices[: case.num_seqs]

  @jax.jit
  def seed(main_pool, index_pool, raw_ring):
    main_pool = _write_main_kv(
        main_pool,
        case.seq_k[req, pos],
        case.seq_v[req, pos],
        tables,
        tokens,
        config=config,
        **scales,
    )
    index_pool, raw_ring = update.update_index_pool(
        index_pool,
        raw_ring,
        case.seq_index_k[req, pos],
        case.index_tables[: case.num_seqs],
        tokens,
        config=config,
        raw_ring_indices=ring_indices,
        norm_weight=case.index_norm_weight,
    )
    return main_pool, index_pool, raw_ring

  return seed(main_pool, index_pool, raw_ring)


class QsaLayerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.named_parameters(*_build_test_params())
  def test_matches_reference(
      self,
      requests: tuple[tuple[int, int], ...],
      kv_dtype: jnp.dtype,
      num_kv_heads: int,
      num_tokens: int | None = None,
      num_decode: int | None = None,
      num_inactive: int = 0,
      weighted: bool = False,
  ):
    self._run_case(
        requests,
        kv_dtype,
        num_kv_heads,
        num_tokens=num_tokens,
        num_decode=num_decode,
        num_inactive=num_inactive,
        weighted=weighted,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_sparse_fp8_k1",
          requests=((2051, 1), (3000, 1), (4095, 1)),
          num_kv_heads=1,
      ),
      dict(
          testcase_name="prefill_fp8_k2",
          requests=((0, 64), (2020, 48)),
          num_kv_heads=2,
      ),
  )
  def test_fp8_queries_and_probabilities(self, requests, num_kv_heads):
    # FP8 queries (`q_scale`) and FP8 probabilities (`quantize_p`) on an FP8
    # pool. The reference sees the same quantized queries; the remaining error
    # comes from quantizing the probabilities.
    self._run_case(
        requests,
        jnp.float8_e4m3fn,
        num_kv_heads,
        q_scale=0.5,
        quantize_p=True,
        rel_l2_bound=8e-2,
        abs_tol=1e-1,
    )

  @parameterized.named_parameters(
      ("bf16_k1", jnp.bfloat16), ("fp8_k1", jnp.float8_e4m3fn)
  )
  def test_decoupled_index_tables_and_ring_slots(self, kv_dtype):
    # 64-block index pages (vs. 16 blocks per main page) under their own page
    # tables, with shuffled ring slots.
    self._run_case(
        ((2051, 1), (100, 1), (2020, 48), (0, 30)),
        kv_dtype,
        1,
        num_decode=2,
        index_blocks_per_page=64,
        permute_ring=True,
    )

  @parameterized.named_parameters(
      ("bf16_k1", jnp.bfloat16), ("fp8_k2", jnp.float8_e4m3fn)
  )
  def test_multi_step_continuity(self, kv_dtype):
    # The last 5 and 6 history tokens are written by a preceding
    # `qsa_attention` step. Blocks straddle both step boundaries: the warm
    # step closes blocks from seeded ring keys, and the final step closes
    # blocks from keys the warm step left in the ring. Rows stay dense so the
    # check is not sensitive to near-ties in top-k scoring.
    self._run_case(
        ((1001, 3), (2041, 3)),
        kv_dtype,
        2 if jnp.dtype(kv_dtype).itemsize == 1 else 1,
        index_blocks_per_page=8,
        permute_ring=True,
        warm=(5, 6),
    )

  @parameterized.named_parameters(
      ("bf16_k1", jnp.bfloat16, 1),
      ("fp8_k1", jnp.float8_e4m3fn, 1),
      ("bf16_k1_grouped", jnp.bfloat16, 16),
  )
  def test_empty_trailing_chunk(self, kv_dtype, prefill_group_size):
    # 300 real rows padded to 1024 leave trailing RPA chunks with only padding
    # rows, whose per-chunk distribution is `[0, 0, 0]`: the second 512-row
    # chunk on the per-token path, and the second group chunk when grouped.
    self._run_case(
        ((1500, 299), (3000, 1)),
        kv_dtype,
        1,
        num_tokens=1024,
        prefill_group_size=prefill_group_size,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="verify_bq4_bf16",
          requests=((2051, 4), (3000, 4), (100, 4), (2049, 4)),
          kv_dtype=jnp.bfloat16,
          num_kv_heads=1,
          prefill_group_size=4,
      ),
      dict(
          testcase_name="verify_bq4_fp8",
          requests=((2051, 4), (3000, 4), (100, 4), (2049, 4)),
          kv_dtype=jnp.float8_e4m3fn,
          num_kv_heads=2,
          prefill_group_size=4,
      ),
      dict(
          testcase_name="verify_in_decode_distribution",
          requests=((2051, 1), (3000, 4), (4095, 4)),
          kv_dtype=jnp.bfloat16,
          num_kv_heads=1,
          num_decode=3,
          prefill_group_size=4,
      ),
      dict(
          testcase_name="mixed_multi_chunk_grouped",
          requests=((100, 1), (2999, 1), (2040, 35), (3000, 20)),
          kv_dtype=jnp.bfloat16,
          num_kv_heads=1,
          num_tokens=64,
          num_decode=2,
          prefill_group_size=16,
          prefill_chunk_groups=2,
      ),
      dict(
          testcase_name="ungrouped_bq1_multi_chunk",
          requests=((1500, 1000), (3000, 1)),
          kv_dtype=jnp.bfloat16,
          num_kv_heads=1,
          prefill_group_size=1,
      ),
  )
  def test_grouped_prefill_and_verify(
      self,
      requests,
      kv_dtype,
      num_kv_heads,
      prefill_group_size,
      num_tokens=None,
      num_decode=None,
      prefill_chunk_groups=None,
  ):
    self._run_case(
        requests,
        kv_dtype,
        num_kv_heads,
        num_tokens=num_tokens,
        num_decode=num_decode,
        prefill_group_size=prefill_group_size,
        prefill_chunk_groups=prefill_chunk_groups,
    )

  def test_sequential_qsa_attention_does_not_copy_main_pool(self):
    config = config_lib.QsaConfig(
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=_HEAD_DIM,
        index_num_heads=4,
        index_head_dim=128,
        rope_dim=64,
        compress_ratio=4,
        topk_blocks=16,
        prefill_group_size=16,
    )
    case = _make_case(config, ((10, 2), (20, 2)), num_tokens=4)
    main_pool, index_pool, raw_ring = _seed_pools(
        case, config, jnp.bfloat16, {}, case.hist
    )
    s1 = _step_inputs(case, config, case.hist, np.array([1, 1]), seed=1)
    s2 = _step_inputs(case, config, case.hist + 1, np.array([1, 1]), seed=2)
    dist = jnp.array([2, 2, 2], dtype=jnp.int32)
    raw_qsa = inspect.unwrap(qsa.qsa_attention)

    ref_out1, ref_mp, ref_ip, ref_rr = qsa.qsa_attention(
        s1["q"],
        s1["k"],
        s1["v"],
        s1["index_q"],
        s1["index_k"],
        jnp.array(main_pool, copy=True),
        jnp.array(index_pool, copy=True),
        jnp.array(raw_ring, copy=True),
        s1["seq_lens"],
        s1["query_start_loc"],
        case.block_tables,
        dist,
        config=config,
    )
    ref_out2, ref_mp, _, _ = qsa.qsa_attention(
        s2["q"] + ref_out1 * 0.01,
        s2["k"] + ref_out1[:, :1] * 0.01,
        s2["v"] + ref_out1[:, :1] * 0.01,
        s2["index_q"],
        s2["index_k"],
        ref_mp,
        ref_ip,
        ref_rr,
        s2["seq_lens"],
        s2["query_start_loc"],
        case.block_tables,
        dist,
        config=config,
    )

    @jax.jit(donate_argnums=(0, 1, 2))
    def two_step(
        mp,
        ip,
        rr,
        q1,
        k1,
        v1,
        iq1,
        ik1,
        sl1,
        qsl1,
        q2,
        k2,
        v2,
        iq2,
        ik2,
        sl2,
        qsl2,
        bt,
        dist_in,
    ):
      out1, mp, ip, rr = raw_qsa(
          q1, k1, v1, iq1, ik1, mp, ip, rr, sl1, qsl1, bt, dist_in,
          config=config,
      )
      out2, mp, ip, rr = raw_qsa(
          q2 + out1 * 0.01,
          k2 + out1[:, :1] * 0.01,
          v2 + out1[:, :1] * 0.01,
          iq2,
          ik2,
          mp,
          ip,
          rr,
          sl2,
          qsl2,
          bt,
          dist_in,
          config=config,
      )
      return out1, out2, mp, ip, rr

    args = (
        main_pool,
        index_pool,
        raw_ring,
        s1["q"],
        s1["k"],
        s1["v"],
        s1["index_q"],
        s1["index_k"],
        s1["seq_lens"],
        s1["query_start_loc"],
        s2["q"],
        s2["k"],
        s2["v"],
        s2["index_q"],
        s2["index_k"],
        s2["seq_lens"],
        s2["query_start_loc"],
        case.block_tables,
        dist,
    )
    compiled = two_step.lower(*args).compile()
    hlo = compiled.as_text()
    assert hlo is not None
    lines = hlo.splitlines()
    cond_lines = [line for line in lines if " conditional(" in line]
    q_tag = f"[{','.join(str(d) for d in s1['q'].shape)}]"
    dispatch_conds = [
        line for line in cond_lines if q_tag in line.split(" conditional(")[0]
    ]
    self.assertLen(dispatch_conds, 2)
    virt_pages = case.num_pages * (_PAGE_SIZE // config.compress_ratio)
    main_tag = f"[{','.join(str(d) for d in main_pool.shape)}]"
    self.assertIn(main_tag, hlo)
    virt_tag = (
        f"[{virt_pages},{config.compress_ratio},"
        f"{','.join(str(d) for d in main_pool.shape[2:])}]"
    )
    for line in cond_lines:
      lhs = line.split(" conditional(")[0]
      self.assertNotIn(main_tag, lhs)
      self.assertNotIn(virt_tag, lhs)
    for line in lines:
      if " copy(" in line:
        self.assertNotIn(main_tag, line)
        self.assertNotIn(virt_tag, line)

    out1, out2, out_mp, _, _ = compiled(*args)
    for got, ref in ((out1, ref_out1), (out2, ref_out2), (out_mp, ref_mp)):
      np.testing.assert_allclose(
          np.asarray(got, np.float32),
          np.asarray(ref, np.float32),
          rtol=1e-2,
          atol=2e-2,
          equal_nan=False,
      )

  def _run_case(
      self,
      requests: tuple[tuple[int, int], ...],
      kv_dtype: jax.typing.DTypeLike,
      num_kv_heads: int,
      *,
      num_tokens: int | None = None,
      num_decode: int | None = None,
      num_inactive: int = 0,
      weighted: bool = False,
      q_scale: float | None = None,
      quantize_p: bool = False,
      rel_l2_bound: float = 2e-2,
      abs_tol: float = 3e-2,
      index_blocks_per_page: int | None = None,
      permute_ring: bool = False,
      warm: tuple[int, ...] | None = None,
      prefill_group_size: int = 16,
      prefill_chunk_groups: int | None = None,
  ):
    """Runs one `qsa_attention` step and checks it against the reference.

    Args:
      requests: `(history_len, q_len)` per active request.
      kv_dtype: Main pool dtype.
      num_kv_heads: Number of KV heads.
      num_tokens: Padded number of token rows.
      num_decode: Decode requests in `distribution` (`None`: no distribution).
      num_inactive: Number of zero-padded inactive request slots.
      weighted: Whether to use explicit indexer and RMSNorm weights.
      q_scale: Optional FP8 query scale.
      quantize_p: Whether to quantize attention probabilities.
      rel_l2_bound: Bound on the relative L2 error of the output.
      abs_tol: Absolute and relative element tolerance of the output.
      index_blocks_per_page: Compressed keys per index page under separate index
        page tables (`None`: shared main block tables).
      permute_ring: Whether to use shuffled ring slots.
      warm: Per request, how many of the last history tokens are written by a
        preceding `qsa_attention` step instead of being seeded directly.
      prefill_group_size: Grouped prefill width (`1` disables grouping).
      prefill_chunk_groups: Optional override for groups per RPA chunk.
    """
    config = config_lib.QsaConfig(
        num_q_heads=4 * num_kv_heads,
        num_kv_heads=num_kv_heads,
        head_dim=_HEAD_DIM,
        index_num_heads=4,
        index_head_dim=128,
        rope_dim=64,
        compress_ratio=4,
        topk_blocks=512,
        prefill_group_size=prefill_group_size,
        prefill_chunk_groups=prefill_chunk_groups,
    )
    is_8bit = jnp.dtype(kv_dtype).itemsize == 1
    scales = _SCALES if is_8bit else immutabledict.immutabledict()
    case = _make_case(
        config,
        requests,
        num_tokens,
        num_inactive=num_inactive,
        weighted=weighted,
        index_blocks_per_page=index_blocks_per_page,
        permute_ring=permute_ring,
    )
    index_kwargs = dict(
        index_block_tables=case.index_block_tables,
        raw_ring_indices=case.raw_ring_indices,
    )
    warm_lens = np.zeros_like(case.hist) if warm is None else np.array(warm)
    main_pool, index_pool, raw_ring = _seed_pools(
        case, config, kv_dtype, scales, case.hist - warm_lens
    )
    if warm is not None:
      step = _step_inputs(case, config, case.hist - warm_lens, warm_lens)
      _, main_pool, index_pool, raw_ring = qsa.qsa_attention(
          step["q"],
          step["k"],
          step["v"],
          step["index_q"],
          step["index_k"],
          main_pool,
          index_pool,
          raw_ring,
          step["seq_lens"],
          step["query_start_loc"],
          case.block_tables,
          config=config,
          **index_kwargs,
          **scales,
      )
    distribution = None
    if num_decode is not None or num_inactive:
      num_decode = num_decode or 0
      distribution = jnp.array(
          [num_decode, num_decode, case.num_seqs], jnp.int32
      )

    out, main_pool, index_pool, raw_ring = qsa.qsa_attention(
        case.q,
        case.k,
        case.v,
        case.index_q,
        case.index_k,
        main_pool,
        index_pool,
        raw_ring,
        case.seq_lens,
        case.query_start_loc,
        case.block_tables,
        distribution,
        case.index_weights,
        case.index_norm_weight,
        config=config,
        q_scale=q_scale,
        quantize_p=quantize_p,
        **index_kwargs,
        **scales,
    )

    seq_k, seq_v = case.seq_k, case.seq_v
    if is_8bit:
      seq_k = _dequantize(seq_k, _SCALES["k_scale"], kv_dtype)
      seq_v = _dequantize(seq_v, _SCALES["v_scale"], kv_dtype)
    q_ref = case.q
    if q_scale is not None:
      # The kernel quantizes queries to the KV dtype as `clip(q / q_scale)`.
      q_ref = _dequantize(case.q, q_scale, kv_dtype)
    # Match `select_blocks` casting rotated `index_q` to its input dtype
    # before `lightning_indexer` scores blocks.
    expected = reference.qsa_reference(
        q_ref,
        case.index_q,
        seq_k,
        seq_v,
        case.seq_index_k,
        case.seq_lens,
        case.query_start_loc,
        num_seqs=case.num_seqs,
        index_weights=case.index_weights,
        index_norm_weight=case.index_norm_weight,
        config=config,
        index_q_dtype=case.index_q.dtype,
    )

    num_real = case.num_real_tokens
    self.assertEqual(out.shape, case.q.shape)
    self.assertEqual(main_pool.dtype, kv_dtype)
    self.assertEqual(index_pool.dtype, jnp.bfloat16)
    self._check_pools(
        case, config, main_pool, index_pool, raw_ring, seq_k, seq_v
    )
    np.testing.assert_array_equal(out[num_real:], 0)
    got = np.asarray(out[:num_real], np.float32)
    want = np.asarray(expected[:num_real])
    self.assertTrue(np.all(np.isfinite(got)))
    rel_l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    row_err = np.linalg.norm((got - want).reshape(num_real, -1), axis=-1)
    row_err /= np.linalg.norm(want.reshape(num_real, -1), axis=-1)
    tokens = batch_lib.token_metadata(
        case.query_start_loc, case.seq_lens, num_real, case.num_seqs
    )
    worst = np.argsort(-row_err)[:8]
    detail = [
        (int(t), int(tokens.req_ids[t]), int(tokens.positions[t]),
         float(row_err[t]))
        for t in worst
    ]
    self.assertLess(
        rel_l2,
        rel_l2_bound,
        msg=f"{rel_l2=}; worst rows: {detail}",
    )
    np.testing.assert_allclose(got, want, atol=abs_tol, rtol=abs_tol)

  def _check_pools(
      self,
      case: _Case,
      config: config_lib.QsaConfig,
      main_pool: jax.Array,
      index_pool: jax.Array,
      raw_ring: jax.Array,
      seq_k: jax.Array,
      seq_v: jax.Array,
  ):
    """Checks every request's full history in the main and index caches."""
    tables = np.asarray(case.block_tables)[: case.num_seqs]
    seq_lens = np.asarray(case.seq_lens)[: case.num_seqs]
    num_kv_heads, head_dim = config.num_kv_heads, config.head_dim
    unfolded = wrapper.unfold_kv_cache_head_dim(
        main_pool, num_kv_heads, head_dim
    )
    kv = unfolded.reshape(*unfolded.shape[:2], -1, unfolded.shape[-1])
    kv = kv[:, :, : 2 * num_kv_heads, :head_dim].astype(jnp.float32)
    kv = kv[tables].reshape(case.num_seqs, -1, 2 * num_kv_heads, head_dim)
    k_scale = _SCALES["k_scale"] if main_pool.dtype.itemsize == 1 else 1.0
    v_scale = _SCALES["v_scale"] if main_pool.dtype.itemsize == 1 else 1.0

    for s, length in enumerate(seq_lens):
      np.testing.assert_array_equal(
          kv[s, :length, 0::2] * k_scale, seq_k[s, :length], err_msg="K"
      )
      np.testing.assert_array_equal(
          kv[s, :length, 1::2] * v_scale, seq_v[s, :length], err_msg="V"
      )

    # Compressed keys of every completed block, in the compact bfloat16 pool.
    num_seqs = case.num_seqs
    expected = reference.expected_index_pool(
        case.seq_index_k[:num_seqs],
        case.seq_lens[:num_seqs],
        case.index_tables[:num_seqs],
        num_index_pages=case.num_index_pages,
        blocks_per_page=case.index_blocks_per_page,
        config=config,
        norm_weight=case.index_norm_weight,
    )
    np.testing.assert_allclose(
        update.compressed_key_pages(index_pool, config=config).astype(
            jnp.float32
        ),
        expected,
        atol=1e-2,
        rtol=1e-2,
        err_msg="compressed index keys",
    )
    # The last `_RING_SIZE` raw keys of each request, in its ring slot.
    ring_indices = case.raw_ring_indices
    if ring_indices is None:
      ring_indices = jnp.arange(num_seqs, dtype=jnp.int32)
    np.testing.assert_array_equal(
        raw_ring.astype(jnp.float32),
        reference.expected_raw_ring(
            case.seq_index_k[:num_seqs],
            case.seq_lens[:num_seqs],
            ring_indices[:num_seqs],
            num_ring_slots=case.num_ring_slots,
            ring_size=_RING_SIZE,
        ),
        err_msg="raw-key ring",
    )


if __name__ == "__main__":
  absltest.main()
