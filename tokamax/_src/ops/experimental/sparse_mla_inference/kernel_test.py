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
"""Standalone sparse-attention tests for both physical cache layouts."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sparse_mla_inference import kernel as sparse_mla
from tokamax._src.ops.experimental.sparse_mla_inference import native_sc_cache_layout
from tokamax._src.ops.experimental.sparse_mla_inference import native_sc_gather

NOPE_DIM = 512
ROPE_DIM = 64
HEAD_DIM = NOPE_DIM + ROPE_DIM


def _optimized_hlo(fn, *args) -> str:
    """Post-optimization HLO text of `fn(*args)`.

    `Compiled.as_text()` re-parses the module proto and trips on async ops on
    this jaxlib (RET_CHECK "async-update ... 1 operands"), so read the
    executable's modules directly, else the XLA dump (`--xla_dump_to`).
    """
    import glob
    import os

    compiled = fn.lower(*args).compile()
    try:
        return "\n".join(
            m.to_string() for m in compiled.runtime_executable().hlo_modules()
        )
    except Exception:  # noqa: BLE001, S110 - fall back to the dump below
        pass
    flags = os.environ.get("XLA_FLAGS", "")
    dump = next(
        (f.split("=", 1)[1] for f in flags.split() if f.startswith("--xla_dump_to=")),
        None,
    )
    if dump is None:
        raise RuntimeError("no HLO text: set XLA_FLAGS=--xla_dump_to=<dir>")
    files = sorted(
        glob.glob(os.path.join(dump, "*jit_layers*after_optimizations.txt")),
        key=os.path.getmtime,
    )
    return open(files[-1]).read()


def _build_problem(rng, *, k_scale, query_tokens=128, topk=256, num_heads=8):
    page_size = 256
    cache_tokens = 8192
    pages = cache_tokens // page_size

    def quantized_bytes(dim):
        values = rng.random((pages, page_size, dim), dtype=np.float32) * 2 - 1
        fp8 = jnp.asarray(values / k_scale).astype(jnp.float8_e4m3fn)
        return np.asarray(jax.lax.bitcast_convert_type(fp8, jnp.uint8))

    nope_bytes = quantized_bytes(NOPE_DIM)
    rope_bytes = quantized_bytes(ROPE_DIM)
    tensorcore_nope = nope_bytes.reshape(pages, page_size, 4, 128)
    tensorcore_rope = np.pad(rope_bytes, ((0, 0), (0, 0), (0, ROPE_DIM))).reshape(
        pages, page_size // 4, 4, 128
    )

    page_table = rng.permutation(pages).astype(np.int32)
    inverse_page_table = np.argsort(page_table)
    physical = np.stack(
        [
            rng.choice(cache_tokens, size=topk, replace=False)
            for _ in range(query_tokens)
        ]
    ).astype(np.int32)
    logical = (
        inverse_page_table[physical // page_size] * page_size + physical % page_size
    ).astype(np.int32)
    q = jnp.asarray(
        rng.normal(size=(query_tokens, num_heads, HEAD_DIM)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    return {
        "q": q,
        "tensorcore_nope": jnp.asarray(tensorcore_nope),
        "tensorcore_rope": jnp.asarray(tensorcore_rope),
        "sparsecore_nope": jnp.asarray(
            native_sc_cache_layout.pack_nope(tensorcore_nope)
        ),
        "sparsecore_rope": jnp.asarray(
            native_sc_cache_layout.pack_rope_banded(tensorcore_rope)
        ),
        "topk": jnp.asarray(logical),
        "physical_topk": jnp.asarray(physical),
        "page_table": jnp.asarray(page_table),
        "cu_q_lens": jnp.array([0, query_tokens], jnp.int32),
        "distribution": jnp.array([0, 1, 1], jnp.int32),
    }


class SparseMlaCacheLayoutsTest(parameterized.TestCase):
    @parameterized.product(k_scale=(0.75, 1.0), return_lse=(False, True))
    def test_sparsecore_layout_matches_tensorcore_layout(self, k_scale, return_lse):
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(np.random.default_rng(20260830), k_scale=k_scale)
        kwargs = {
            "return_lse": return_lse,
            "sm_scale": 0.125,
            "k_scale": k_scale,
            "gather_and_attention_chunk_size": 128,
            "attention_kernel_batch_size": 16,
        }

        tensorcore_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            problem["topk"],
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            **kwargs,
        )
        sparsecore_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            problem["topk"],
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            sparsecore_atoms_per_batch=16,
            **kwargs,
        )
        tensorcore_out, sparsecore_out = jax.block_until_ready(
            (tensorcore_out, sparsecore_out)
        )

        if return_lse:
            tensorcore_out, tensorcore_lse = tensorcore_out
            sparsecore_out, sparsecore_lse = sparsecore_out
            np.testing.assert_allclose(
                np.asarray(sparsecore_lse),
                np.asarray(tensorcore_lse),
                rtol=2e-2,
                atol=2e-2,
            )

        np.testing.assert_allclose(
            np.asarray(sparsecore_out, dtype=np.float32),
            np.asarray(tensorcore_out, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

    def test_cache_layouts_support_physical_indices_and_padding(self):
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(np.random.default_rng(20260831), k_scale=1.0)
        logical_topk = problem["topk"].at[:, 200:].set(-1)
        physical_topk = problem["physical_topk"].at[:, 200:].set(-1)
        kwargs = {
            "sm_scale": 0.125,
            "gather_and_attention_chunk_size": 128,
            "attention_kernel_batch_size": 16,
        }

        paged_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            logical_topk,
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            **kwargs,
        )
        tensorcore_physical_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            physical_topk,
            None,
            problem["cu_q_lens"],
            problem["distribution"],
            **kwargs,
        )
        sparsecore_physical_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            physical_topk,
            None,
            problem["cu_q_lens"],
            problem["distribution"],
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            **kwargs,
        )
        paged_out, tensorcore_physical_out, sparsecore_physical_out = (
            jax.block_until_ready(
                (paged_out, tensorcore_physical_out, sparsecore_physical_out)
            )
        )

        for physical_out in (tensorcore_physical_out, sparsecore_physical_out):
            np.testing.assert_allclose(
                np.asarray(physical_out, dtype=np.float32),
                np.asarray(paged_out, dtype=np.float32),
                rtol=2e-2,
                atol=2e-2,
            )

    def test_sparsecore_layout_supports_short_query_chunk(self):
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(
            np.random.default_rng(20260903), k_scale=1.0, query_tokens=16, topk=2048
        )
        kwargs = {
            "sm_scale": 0.125,
            "gather_and_attention_chunk_size": 64,
            "attention_kernel_batch_size": 16,
        }

        tensorcore_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            problem["topk"],
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            **kwargs,
        )
        sparsecore_out = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            problem["topk"],
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            **kwargs,
        )
        tensorcore_out, sparsecore_out = jax.block_until_ready(
            (tensorcore_out, sparsecore_out)
        )

        np.testing.assert_allclose(
            np.asarray(sparsecore_out, dtype=np.float32),
            np.asarray(tensorcore_out, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

    @parameterized.product(real_tokens=(1, 5, 16), return_lse=(False, True))
    def test_decode_bucket_real_rows_match_reference(self, real_tokens, return_lse):
        """The decode bucket (T=16, topk=2048) with only `real_tokens` live.

        Chunks of <= `small_chunk_tokens` tokens default to a 1-token attention
        grid step and a SparseCore gather bounded to the live rows, so padding
        rows are neither gathered nor attended. The real rows must match both
        the TensorCore layout and the SparseCore path with that bound disabled.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(
            np.random.default_rng(20260925), k_scale=0.75, query_tokens=16, topk=2048
        )
        cu_q_lens = jnp.array([0, real_tokens], jnp.int32)
        # One sequence: decode-only for a single token, prefill-only otherwise.
        distribution = (
            jnp.array([1, 1, 1], jnp.int32)
            if real_tokens == 1
            else jnp.array([0, 1, 1], jnp.int32)
        )
        kwargs = {
            "sm_scale": 0.125,
            "k_scale": 0.75,
            "return_lse": return_lse,
            "gather_and_attention_chunk_size": 64,
            "attention_kernel_batch_size": 16,
        }

        def run(nope, rope, **extra):
            return sparse_mla.sparse_ragged_paged_attention(
                problem["q"],
                nope,
                rope,
                problem["topk"],
                problem["page_table"],
                cu_q_lens,
                distribution,
                **kwargs,
                **extra,
            )

        tensorcore_out = run(problem["tensorcore_nope"], problem["tensorcore_rope"])
        sparsecore_nope = problem["sparsecore_nope"]
        sparsecore_rope = problem["sparsecore_rope"]
        bounded_out = run(
            sparsecore_nope,
            sparsecore_rope,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
        )
        unbounded_out = run(
            sparsecore_nope,
            sparsecore_rope,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            small_chunk_tokens=0,
        )
        tensorcore_out, bounded_out, unbounded_out = jax.block_until_ready(
            (tensorcore_out, bounded_out, unbounded_out)
        )
        if return_lse:
            (tensorcore_out, tensorcore_lse) = tensorcore_out
            (bounded_out, bounded_lse) = bounded_out
            (unbounded_out, unbounded_lse) = unbounded_out
            for lse in (bounded_lse, unbounded_lse):
                np.testing.assert_allclose(
                    np.asarray(lse)[:real_tokens],
                    np.asarray(tensorcore_lse)[:real_tokens],
                    rtol=2e-2,
                    atol=2e-2,
                )

        real = np.asarray(bounded_out, dtype=np.float32)[:real_tokens]
        for reference in (tensorcore_out, unbounded_out):
            np.testing.assert_allclose(
                real,
                np.asarray(reference, dtype=np.float32)[:real_tokens],
                rtol=2e-2,
                atol=2e-2,
            )
        # Positive control: the comparison must be able to fail.
        self.assertGreater(
            np.abs(real - np.asarray(problem["q"], np.float32)[:real_tokens]).max(),
            2e-2,
        )

    @parameterized.parameters(1, 100)
    def test_mixed_step_bucket_real_rows_match_reference(self, real_tokens):
        """A DP-padded mixed step: the T=1024 bucket with `real_tokens` live.

        Chunks larger than `small_chunk_tokens` also bound the SparseCore
        gather to the live rows by default (`live_gather_all_chunks`), so fully
        dead chunks issue no gather. The real rows must match both the
        TensorCore layout and the SparseCore path with that bound disabled.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(
            np.random.default_rng(20260927),
            k_scale=0.75,
            query_tokens=1024,
            topk=2048,
        )
        cu_q_lens = jnp.array([0, real_tokens], jnp.int32)
        distribution = (
            jnp.array([1, 1, 1], jnp.int32)
            if real_tokens == 1
            else jnp.array([0, 1, 1], jnp.int32)
        )
        kwargs = {
            "sm_scale": 0.125,
            "k_scale": 0.75,
            "gather_and_attention_chunk_size": 64,
            "attention_kernel_batch_size": 16,
        }

        def run(nope, rope, **extra):
            return sparse_mla.sparse_ragged_paged_attention(
                problem["q"],
                nope,
                rope,
                problem["topk"],
                problem["page_table"],
                cu_q_lens,
                distribution,
                **kwargs,
                **extra,
            )

        tensorcore_out = run(problem["tensorcore_nope"], problem["tensorcore_rope"])
        sc = {"cache_layout": sparse_mla.SPARSECORE_CACHE_LAYOUT}
        bounded_out = run(problem["sparsecore_nope"], problem["sparsecore_rope"], **sc)
        unbounded_out = run(
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            live_gather_all_chunks=False,
            **sc,
        )
        tensorcore_out, bounded_out, unbounded_out = jax.block_until_ready(
            (tensorcore_out, bounded_out, unbounded_out)
        )

        real = np.asarray(bounded_out, dtype=np.float32)[:real_tokens]
        for reference in (tensorcore_out, unbounded_out):
            np.testing.assert_allclose(
                real,
                np.asarray(reference, dtype=np.float32)[:real_tokens],
                rtol=2e-2,
                atol=2e-2,
            )
        # Positive control: the comparison must be able to fail.
        self.assertGreater(
            np.abs(real - np.asarray(problem["q"], np.float32)[:real_tokens]).max(),
            2e-2,
        )

    def test_decode_bucket_zero_real_tokens_then_decode(self):
        """An idle rank's dummy step: T=16, no real token, all top-k `-1`.

        The attention grid has zero steps and the bounded gather takes its
        zero-trip path. Outputs are don't-care, but the launch must complete,
        and a normal decode afterwards in the same process -- twice -- must
        still be right: an unwaited DMA would halt the core and fail it.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(
            np.random.default_rng(20260926), k_scale=1.0, query_tokens=16, topk=2048
        )
        kwargs = {
            "sm_scale": 0.125,
            "gather_and_attention_chunk_size": 64,
            "attention_kernel_batch_size": 16,
        }
        sc = {
            "cache_layout": sparse_mla.SPARSECORE_CACHE_LAYOUT,
            **kwargs,
        }

        idle = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            jnp.full_like(problem["topk"], -1),
            problem["page_table"],
            jnp.array([0, 0], jnp.int32),
            jnp.array([0, 0, 0], jnp.int32),
            **sc,
        )
        jax.block_until_ready(idle)

        cu_q_lens = jnp.array([0, 1], jnp.int32)
        distribution = jnp.array([1, 1, 1], jnp.int32)
        reference = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            problem["topk"],
            problem["page_table"],
            cu_q_lens,
            distribution,
            **kwargs,
        )
        reference = np.asarray(jax.block_until_ready(reference), np.float32)[:1]
        for _ in range(2):
            out = sparse_mla.sparse_ragged_paged_attention(
                problem["q"],
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                problem["topk"],
                problem["page_table"],
                cu_q_lens,
                distribution,
                **sc,
            )
            np.testing.assert_allclose(
                np.asarray(jax.block_until_ready(out), np.float32)[:1],
                reference,
                rtol=2e-2,
                atol=2e-2,
            )

    @parameterized.product(
        (
            {"query_tokens": 16, "real_tokens": 13, "chunk": 64, "late": False},
            {"query_tokens": 128, "real_tokens": 100, "chunk": 64, "late": False},
            {"query_tokens": 128, "real_tokens": 128, "chunk": 128, "late": False},
            # Only the last chunk overflows the cap.
            {"query_tokens": 128, "real_tokens": 128, "chunk": 64, "late": True},
        ),
        topk_cap=(256, 512),
    )
    def test_topk_cap_matches_uncapped(
        self, query_tokens, real_tokens, chunk, topk_cap, late
    ):
        """`topk_cap` against the uncapped SparseCore path, per real row.

        Counts span 1 to topk, so chunks hold rows within the cap, rows one
        past it, and rows reaching every window (2048), i.e. the in-kernel
        multi-window fix-up and the window-major live bound. `late` caps every
        row before the last chunk, so earlier chunks gather fewer windows than
        the once-per-call window prep (`capped_window_indices`) translates.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        topk = 2048
        rng = np.random.default_rng(20261003)
        problem = _build_problem(
            rng, k_scale=0.75, query_tokens=query_tokens, topk=topk
        )
        counts = np.resize(
            np.array([1, 63, 255, 256, 257, 511, 512, 513, 700, 1024, 1025, 2048, 130]),
            query_tokens,
        )
        rng.shuffle(counts)
        if late:
            counts[: query_tokens - chunk] = np.minimum(
                counts[: query_tokens - chunk], topk_cap
            )
        live = np.arange(topk)[None, :] < counts[:, None]
        topk_idx = jnp.where(jnp.asarray(live), problem["topk"], -1)
        cu_q_lens = jnp.array([0, real_tokens], jnp.int32)
        distribution = jnp.array([0, 1, 1], jnp.int32)

        def run(**extra):
            return sparse_mla.sparse_ragged_paged_attention(
                problem["q"],
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_idx,
                problem["page_table"],
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=chunk,
                attention_kernel_batch_size=16,
                **extra,
            )

        # The capped run takes the window prep, not the full-width fallback.
        capped_jaxpr = str(jax.make_jaxpr(lambda: run(topk_cap=topk_cap))())
        self.assertIn("capped_window_indices", capped_jaxpr)
        (ref, ref_lse), (out, lse) = jax.block_until_ready(
            (run(), run(topk_cap=topk_cap))
        )
        real = np.asarray(out, np.float32)[:real_tokens]
        np.testing.assert_allclose(
            real, np.asarray(ref, np.float32)[:real_tokens], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            np.asarray(lse)[:real_tokens],
            np.asarray(ref_lse)[:real_tokens],
            rtol=1e-4,
            atol=1e-4,
        )
        # Positive control: the comparison must be able to fail.
        self.assertGreater(
            np.abs(real - np.asarray(problem["q"], np.float32)[:real_tokens]).max(),
            2e-2,
        )

    def _capped_live_problem(self, query_tokens, real_tokens, seed, counts=None):
        topk = 2048
        rng = np.random.default_rng(seed)
        problem = _build_problem(
            rng, k_scale=0.75, query_tokens=query_tokens, topk=topk
        )
        if counts is None:
            # 0 / 1 live, atom boundaries (64, 128), the cap and one past it
            # (window 2), every window (2048).
            counts = np.resize(
                np.array(
                    [0, 1, 63, 64, 65, 128, 255, 256, 257, 511, 512, 513, 1025, 2048]
                ),
                query_tokens,
            )
            rng.shuffle(counts)
        counts = np.asarray(counts)
        assert counts.shape == (query_tokens,)
        live = np.arange(topk)[None, :] < counts[:, None]
        topk_idx = jnp.where(jnp.asarray(live), problem["topk"], -1)

        def run(jit=True, **extra):
            fn = functools.partial(sparse_mla.sparse_ragged_paged_attention, **extra)
            if not jit:
                # Fresh trace, so a patched gather is picked up.
                impl = sparse_mla.sparse_ragged_paged_attention.__wrapped__  # pyrefly: ignore[missing-attribute]
                fn = jax.jit(functools.partial(impl, **extra))
            return fn(
                problem["q"],
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_idx,
                problem["page_table"],
                jnp.array([0, real_tokens], jnp.int32),
                jnp.array([0, 1, 1], jnp.int32),
            )

        base = dict(
            sm_scale=0.125,
            k_scale=0.75,
            return_lse=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            attention_kernel_batch_size=16,
        )
        return run, base, counts

    @parameterized.parameters(
        {"query_tokens": 128, "real_tokens": 100, "chunk": 64, "topk_cap": 512},
        {"query_tokens": 128, "real_tokens": 128, "chunk": 128, "topk_cap": 256},
        {"query_tokens": 16, "real_tokens": 13, "chunk": 64, "topk_cap": 512},
    )
    def test_capped_live_rows_matches_capped(
        self, query_tokens, real_tokens, chunk, topk_cap
    ):
        """`capped_live_rows` only skips slots past `kv_len`: bit-exact vs off."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        run, base, _ = self._capped_live_problem(query_tokens, real_tokens, 20261014)
        kw = dict(base, gather_and_attention_chunk_size=chunk)
        live_jaxpr = str(
            jax.make_jaxpr(
                lambda: run(topk_cap=topk_cap, capped_live_rows=True, **kw)
            )()
        )
        self.assertIn("rowlive", live_jaxpr)
        (ref, ref_lse), (off, off_lse), (on, on_lse) = jax.block_until_ready(
            (
                run(**kw),
                run(topk_cap=topk_cap, **kw),
                run(topk_cap=topk_cap, capped_live_rows=True, **kw),
            )
        )
        n = real_tokens
        np.testing.assert_array_equal(
            np.asarray(on, np.float32)[:n], np.asarray(off, np.float32)[:n]
        )
        np.testing.assert_array_equal(np.asarray(on_lse)[:n], np.asarray(off_lse)[:n])
        np.testing.assert_allclose(
            np.asarray(on, np.float32)[:n],
            np.asarray(ref, np.float32)[:n],
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(on_lse)[:n], np.asarray(ref_lse)[:n], rtol=1e-4, atol=1e-4
        )

    def test_capped_live_rows_skipped_destinations_never_reach_output(self):
        """Skipped gather rows NaN-poisoned (fp8 0xFF) in place: output unchanged.
        A positive control poisons one live slot."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        query_tokens = real_tokens = 128
        cap, atom = 512, sparse_mla.GATHER_ATOM_ROWS
        run, base, counts = self._capped_live_problem(query_tokens, real_tokens, 7)
        kw = dict(base, gather_and_attention_chunk_size=64, topk_cap=cap)
        gather = sparse_mla.native_sc_gather.dsa_gather_native_sc
        poison_live_row = []

        def poisoned(nope_c, rope_c, idx, *, row_live_atoms=None, **k):
            nope, rope = gather(nope_c, rope_c, idx, row_live_atoms=row_live_atoms, **k)
            assert row_live_atoms is not None
            slot = jnp.arange(idx.shape[1])[None, :]
            dead = (slot >= row_live_atoms[:, None] * atom).reshape(-1)
            if poison_live_row:
                dead = dead.at[poison_live_row[0]].set(True)
            nan = jnp.uint32(0xFFFFFFFF)
            nope = jnp.where(dead[:, None], nan, nope)
            rope = jnp.where(dead[::4, None], nan, rope)
            return nope, rope

        ref, ref_lse = jax.block_until_ready(run(**kw))
        with mock.patch.object(
            sparse_mla.native_sc_gather, "dsa_gather_native_sc", poisoned
        ):
            out, lse = jax.block_until_ready(
                run(jit=False, capped_live_rows=True, **kw)
            )
            # Control: poison slot 0 of a token with live rows in window 0 (row 0
            # of chunk 0 is token 0); its output must turn NaN.
            token = int(np.argmax(counts[:64] > 0))
            poison_live_row.append(token * cap)
            ctl, _ = jax.block_until_ready(run(jit=False, capped_live_rows=True, **kw))
        np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))
        np.testing.assert_array_equal(np.asarray(lse), np.asarray(ref_lse))
        self.assertTrue(np.isnan(np.asarray(ctl, np.float32)[token]).any())
        self.assertFalse(np.isnan(np.asarray(out, np.float32)).any())

    def test_capped_live_rows_with_dcp_mode_slice_rungs(self):
        """`capped_live_rows` under `is_dcp_mode`: the slice rungs read rows the
        live gather left unwritten (rung >= the batch max, > shorter rows' live
        atoms). Those rows NaN-poisoned must not reach the output; one batch per
        rung, an all-empty batch and two overflow batches. Positive control as above.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        query_tokens = real_tokens = 128
        cap, atom, bsz = 512, sparse_mla.GATHER_ATOM_ROWS, 16
        batches = [
            [1, 5, 17, 33, 40, 50, 63, 64, 2, 9, 30, 44, 60, 61, 62, 0],  # rung 64
            [65, 70, 1, 0, 100, 127, 128, 3, 90, 66, 64, 2, 110, 120, 80, 5],  # 128
            [129, 1, 200, 30, 150, 64, 65, 0, 199, 2, 170, 128, 7, 140, 9, 180],  # 256
            [256, 0, 1, 255, 63, 64, 65, 127, 128, 129, 191, 192, 193, 2, 3, 4],  # 256
            [0] * bsz,  # all-empty batch: zero-batch bypass
            [513, 1, 64, 100, 0, 130, 257, 300, 2, 65, 400, 511, 512, 10, 20, 30],
            [2048, 1025, 0, 1, 64, 600, 700, 129, 2, 3, 511, 512, 513, 256, 5, 6],
            [65, 66, 127, 128, 129, 64, 63, 65, 66, 67, 70, 80, 90, 100, 110, 129],
        ]
        counts = np.concatenate([np.asarray(b) for b in batches])
        run, base, _ = self._capped_live_problem(
            query_tokens, real_tokens, 11, counts=counts
        )
        kw = dict(
            base,
            gather_and_attention_chunk_size=64,
            topk_cap=cap,
            is_dcp_mode=True,
            attention_kernel_batch_size=bsz,
        )
        gather = sparse_mla.native_sc_gather.dsa_gather_native_sc
        poison_live_row = []

        def poisoned(nope_c, rope_c, idx, *, row_live_atoms=None, **k):
            nope, rope = gather(nope_c, rope_c, idx, row_live_atoms=row_live_atoms, **k)
            assert row_live_atoms is not None
            slot = jnp.arange(idx.shape[1])[None, :]
            dead = (slot >= row_live_atoms[:, None] * atom).reshape(-1)
            if poison_live_row:
                dead = dead.at[poison_live_row[0]].set(True)
            nan = jnp.uint32(0xFFFFFFFF)
            nope = jnp.where(dead[:, None], nan, nope)
            rope = jnp.where(dead[::4, None], nan, rope)
            return nope, rope

        ref, ref_lse = jax.block_until_ready(run(**kw))
        with mock.patch.object(
            sparse_mla.native_sc_gather, "dsa_gather_native_sc", poisoned
        ):
            out, lse = jax.block_until_ready(
                run(jit=False, capped_live_rows=True, **kw)
            )
            # Control: slot 0 of token 1 (batch 0, rung 64, 5 live rows).
            token = 1
            poison_live_row.append(token * cap)
            ctl, _ = jax.block_until_ready(run(jit=False, capped_live_rows=True, **kw))
        np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))
        np.testing.assert_array_equal(np.asarray(lse), np.asarray(ref_lse))
        self.assertFalse(np.isnan(np.asarray(out, np.float32)).any())
        self.assertTrue(np.isnan(np.asarray(ctl, np.float32)[token]).any())
        # The all-empty batch is the bypass: zeros and a -inf lse.
        empty = slice(4 * bsz, 5 * bsz)
        np.testing.assert_array_equal(np.asarray(out, np.float32)[empty], 0)
        self.assertTrue(np.all(np.isneginf(np.asarray(lse)[empty])))

    @parameterized.product(
        (
            {"page_size": 256, "total_pages": 2085, "pages_per_seq": 256},
            {"page_size": 96, "total_pages": 1001, "pages_per_seq": 300},
        ),
        (
            {"num_tokens": 16, "chunk": 16, "topk": 2048, "cap": 512},
            {"num_tokens": 512, "chunk": 256, "topk": 2048, "cap": 512},
            {"num_tokens": 128, "chunk": 64, "topk": 512, "cap": 128},
        ),
        block_tokens=(None, 8),
    )
    def test_capped_window_indices_match_reference(
        self,
        page_size,
        total_pages,
        pages_per_seq,
        num_tokens,
        chunk,
        topk,
        cap,
        block_tokens,
    ):
        """`prepare_capped_window_indices` == window-major `prepare_gather_indices`.

        Every live window, bit for bit, incl. the `-1` scatter (non-power-of-2
        page counts and page sizes take the in-kernel f32 divmod).
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Mosaic kernel requires a TPU")
        rng = np.random.default_rng(num_tokens + topk + page_size)
        num_seqs = 3
        page_table = jnp.asarray(
            rng.integers(0, total_pages, size=num_seqs * pages_per_seq), jnp.int32
        )
        cu_q_lens = jnp.array(
            [0, num_tokens // 4, num_tokens // 2, num_tokens], jnp.int32
        )
        counts = rng.integers(0, topk + 1, size=num_tokens)
        logical = rng.integers(0, pages_per_seq * page_size, size=(num_tokens, topk))
        topk_idx = jnp.asarray(
            np.where(np.arange(topk)[None] < counts[:, None], logical, -1), jnp.int32
        )
        _, phys = sparse_mla.prepare_gather_indices(
            topk_idx,
            page_table,
            cu_q_lens,
            page_size=page_size,
            total_num_pages=total_pages,
        )
        windows = topk // cap
        want = (
            np.asarray(phys)
            .reshape(num_tokens // chunk, chunk, windows, cap)
            .transpose(0, 2, 1, 3)
        )

        def got(lw, total=total_pages):
            out = sparse_mla.prepare_capped_window_indices(
                topk_idx,
                page_table,
                cu_q_lens,
                jnp.int32(lw),
                chunk_size=chunk,
                topk_cap=cap,
                page_size=page_size,
                total_num_pages=total,
                block_tokens=block_tokens,
            )
            return np.asarray(out).reshape(num_tokens // chunk, windows, chunk, cap)

        for lw in range(1, windows + 1):
            np.testing.assert_array_equal(got(lw)[:, :lw], want[:, :lw])
        # Positive control: a different scatter modulus moves the padding rows.
        self.assertFalse(np.array_equal(got(windows, total_pages + 1), want))

    @parameterized.product(
        (
            # Decode buckets (MTP 3: q=4 per request) and a mixed step.
            {"query_tokens": 16, "seq_q": (4, 4)},
            {"query_tokens": 512, "seq_q": (4, 4, 492)},
        ),
        cache_layout=(
            sparse_mla.SPARSECORE_CACHE_LAYOUT,
            sparse_mla.TENSORCORE_CACHE_LAYOUT,
        ),
    )
    def test_split_q_lse_matches_concat(self, query_tokens, seq_q, cache_layout):
        """TPU_MLA_SPARSE_SPLIT_Q on (`q_pe=`, `lse_lane_dense=True`) == off.

        DCP-shaped: 64 heads, per-row live counts incl. empty rows and rows
        past the 512 cap. Out and lse must match bit for bit.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Sparse MLA attention requires a TPU")
        rng = np.random.default_rng(20261006)
        topk = 2048
        problem = _build_problem(
            rng, k_scale=0.75, query_tokens=query_tokens, topk=topk, num_heads=64
        )
        counts = rng.integers(0, topk + 1, size=query_tokens)
        counts[0], counts[1] = 0, 1025  # an empty row and an overflow row
        live = np.arange(topk)[None, :] < counts[:, None]
        topk_idx = jnp.where(jnp.asarray(live), problem["topk"], -1)
        # As `sparse_mla_attention_dcp`: a row owning none of its top-k gets
        # key 0, and `owns` masks its lse afterwards.
        owns = jnp.any(topk_idx >= 0, axis=-1)
        topk_idx = topk_idx.at[:, 0].set(jnp.where(owns, topk_idx[:, 0], 0))
        num_seqs = len(seq_q)
        page_table = jnp.tile(problem["page_table"], num_seqs)
        cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(seq_q)]), jnp.int32)
        num_decode = sum(1 for n in seq_q if n == 4)
        distribution = jnp.array([num_decode, num_decode, num_seqs], jnp.int32)
        sparsecore = cache_layout == sparse_mla.SPARSECORE_CACHE_LAYOUT
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]

        def run(split):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope if split else problem["q"],
                problem[f"{cache_layout}_nope"],
                problem[f"{cache_layout}_rope"],
                topk_idx,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=cache_layout,
                **({"topk_cap": 512} if sparsecore else {}),
                **({"q_pe": q_pe, "lse_lane_dense": True} if split else {}),
            )
            return out[..., :NOPE_DIM], jnp.where(owns[:, None], lse, -jnp.inf)

        (ref, ref_lse), (out, lse) = jax.block_until_ready((run(False), run(True)))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16)),
        )
        np.testing.assert_array_equal(
            np.asarray(lse).view(np.uint32), np.asarray(ref_lse).view(np.uint32)
        )

    def _split_q_lse_case(self, query_tokens, seq_q, rng):
        """A DCP-shaped problem: 64 heads, per-row live counts incl. empty rows.

        Returns the problem, the glued top-k (a rank owning none of a row's
        top-k is handed key 0, as `sparse_mla_attention_dcp` does), `owns`,
        `counts`, the page table, cu_q_lens and the distribution.
        """
        topk = 2048
        problem = _build_problem(
            rng, k_scale=0.75, query_tokens=query_tokens, topk=topk, num_heads=64
        )
        # 0 = the rank owns none of the row (lse = -inf contract); 513+ rows
        # overflow the 512 cap into later windows.
        pool = np.array(
            [
                0,
                1,
                63,
                64,
                127,
                128,
                129,
                255,
                256,
                257,
                511,
                512,
                513,
                700,
                1024,
                1025,
                2048,
                0,
                130,
            ]
        )
        counts = np.resize(pool, query_tokens)
        rng.shuffle(counts)
        counts[0] = 0  # an empty row in every bucket
        counts[1] = 1025  # and an overflow row
        live = np.arange(topk)[None, :] < counts[:, None]
        topk_idx = jnp.where(jnp.asarray(live), problem["topk"], -1)
        owns = jnp.any(topk_idx >= 0, axis=-1)
        topk_idx = topk_idx.at[:, 0].set(jnp.where(owns, topk_idx[:, 0], jnp.int32(0)))
        num_seqs = len(seq_q)
        page_table = jnp.concatenate(
            [problem["page_table"]]
            + [
                jnp.asarray(rng.permutation(problem["page_table"].shape[0]), jnp.int32)
                for _ in range(num_seqs - 1)
            ]
        )
        cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(seq_q)]), jnp.int32)
        num_decode = sum(1 for n in seq_q if n == 4)
        distribution = jnp.array([num_decode, num_decode, num_seqs], jnp.int32)
        return problem, topk_idx, owns, counts, page_table, cu_q_lens, distribution

    @parameterized.product(
        seq_q=((4,) * 5, (4,) * 7, (4,) * 8, (4, 4, 4, 4, 13)),
        topk_cap=(512, None),
    )
    def test_decode_bucket_32_small_chunk_matches_large_chunk(self, seq_q, topk_cap):
        """The 32-token MTP decode bucket on the small-chunk path.

        TPU_DCP_MLA_SMALL_CHUNK_TOKENS=32 (`small_chunk_tokens=32`) moves the
        bucket of 5-8 decode requests x 4 tokens from the large-chunk path
        (bz 16, full-atom gather) onto the decode path (bz =
        small_chunk_batch_size, one-atom live-bounded gather). Production
        arguments (DCP split q / lane-dense lse, capped windows, chunk 256,
        small_chunk_batch_size 4). Every real row must match the incumbent
        (`small_chunk_tokens=16`) and the DCP empty-row contract must hold.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        query_tokens = 32
        rng = np.random.default_rng(20261010)
        problem, topk_idx, owns, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, small_chunk_tokens):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=topk_cap,
                q_pe=q_pe,
                lse_lane_dense=True,
                small_chunk_tokens=small_chunk_tokens,
                small_chunk_batch_size=4,
            )
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            return out[..., :NOPE_DIM], lse

        # The bucket takes the bz-4 kernel at 32 and the bz-16 one at 16.
        small_jaxpr = str(jax.make_jaxpr(lambda: run(topk_idx, 32))())
        large_jaxpr = str(jax.make_jaxpr(lambda: run(topk_idx, 16))())
        self.assertIn("-bz_4-", small_jaxpr)
        self.assertNotIn("-bz_16-", small_jaxpr)
        self.assertIn("-bz_16-", large_jaxpr)

        (ref, ref_lse), (out, lse) = jax.block_until_ready(
            (run(topk_idx, 16), run(topk_idx, 32))
        )
        real_out = np.asarray(out, np.float32)[:real_tokens]
        np.testing.assert_allclose(
            real_out,
            np.asarray(ref, np.float32)[:real_tokens],
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(lse)[:real_tokens],
            np.asarray(ref_lse)[:real_tokens],
            rtol=1e-4,
            atol=1e-4,
        )
        empty = ~np.asarray(owns)[:real_tokens]
        self.assertTrue(empty.any())
        self.assertTrue(np.all(np.asarray(lse)[:real_tokens][empty] == -np.inf))
        self.assertTrue(np.isfinite(real_out[empty]).all())
        # Positive controls: the output is attention, not the aliased q_nope ...
        self.assertGreater(
            np.abs(real_out - np.asarray(q_nope, np.float32)[:real_tokens]).max(),
            2e-2,
        )
        # ... and one moved live entry of an overflow row moves that row.
        row = int(np.argmax(counts[:real_tokens]))
        moved = topk_idx.at[row, 0].set((topk_idx[row, 0] + 1) % 8192)
        _, bad_lse = jax.block_until_ready(run(moved, 32))
        self.assertGreater(
            np.abs(np.asarray(bad_lse)[row] - np.asarray(ref_lse)[row]).max(), 1e-4
        )

    @parameterized.parameters(
        (16, (4,)), (16, (4, 4)), (16, (4, 4, 4, 1)), (32, (4, 4, 4, 4, 4))
    )
    def test_mask_in_kernel_and_fused_prep_bit_identical(self, query_tokens, seq_q):
        """TPU_DCP_MLA_MASK_IN_KERNEL / TPU_DCP_MLA_FUSED_PREP (decode buckets).

        `lse_mask_empty` takes the raw top-k (no dummy key, no owns mask) and
        `fused_window_prep` builds the window indices + gather live bound in
        one call. Both must match the production DCP glue bit for bit on every
        owning real row, and keep the empty-row contract (lse == -inf, out
        finite) by themselves.
        """
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        rng = np.random.default_rng(20261010)
        problem, topk_glued, owns, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        topk_raw = jnp.where(owns[:, None], topk_glued, -1)
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, **kw):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=512,
                small_chunk_batch_size=4,
                # TPU_DCP_MLA_SMALL_CHUNK_TOKENS=32: the 32 bucket on the
                # decode path too.
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                **kw,
            )
            return out[..., :NOPE_DIM], lse

        ref, ref_lse = run(topk_glued)
        ref_lse = jnp.where(owns[:, None], ref_lse, -jnp.inf)
        own = np.asarray(owns)[:real_tokens]
        self.assertTrue((~own).any() and own.any())

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        for fused in (False, True):
            out, lse = jax.block_until_ready(
                run(topk_raw, lse_mask_empty=True, fused_window_prep=fused)
            )
            arm = f"fused={fused}"
            np.testing.assert_array_equal(
                bits(out)[:real_tokens][own], bits(ref)[:real_tokens][own], err_msg=arm
            )
            np.testing.assert_array_equal(
                np.asarray(lse)[:real_tokens][own].view(np.uint32),
                np.asarray(ref_lse)[:real_tokens][own].view(np.uint32),
                err_msg=arm,
            )
            self.assertTrue(np.all(np.asarray(lse)[:real_tokens][~own] == -np.inf), arm)
            self.assertTrue(
                np.isfinite(np.asarray(out, np.float32)[:real_tokens]).all(), arm
            )
        # Positive control: one moved live entry of the overflow row moves it.
        row = int(np.argmax(counts[:real_tokens]))
        moved = topk_raw.at[row, 0].set((topk_raw[row, 0] + 1) % 8192)
        bad, _ = jax.block_until_ready(
            run(moved, lse_mask_empty=True, fused_window_prep=True)
        )
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))

    @parameterized.product(
        (
            {"query_tokens": 64, "seq_q": (4, 4, 49)},
            {"query_tokens": 512, "seq_q": (4, 4, 300)},
            {"query_tokens": 1024, "seq_q": (4, 4, 1000)},
        ),
        overflow=(False, True),
    )
    def test_mixed_live_gather_bit_identical(self, query_tokens, seq_q, overflow):
        """TPU_DCP_MLA_MIXED_LIVE (+ _WIDTHS): mixed buckets gather and attend
        only each grid step's live atom blocks (and size the body to them);
        every owning real row matches the token-major path bit for bit."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        rng = np.random.default_rng(20261011 + query_tokens + int(overflow))
        problem, topk_glued, owns, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        if not overflow:
            # DCP16-like ownership: ~128 live rows per token, no overflow, so
            # the live-group layout is taken on every chunk.
            counts = np.clip(rng.normal(128, 30, size=query_tokens), 0, 400).astype(int)
            counts[0] = 0
            live = np.arange(2048)[None, :] < counts[:, None]
            topk_glued = jnp.where(jnp.asarray(live), problem["topk"], -1)
            owns = jnp.any(topk_glued >= 0, axis=-1)
            topk_glued = topk_glued.at[:, 0].set(
                jnp.where(owns, topk_glued[:, 0], jnp.int32(0))
            )
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, **kw):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                **kw,
            )
            return out[..., :NOPE_DIM], lse

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        ref, ref_lse = jax.block_until_ready(run(topk_glued))
        own = np.asarray(owns)[:real_tokens]
        for kw in (
            {"mixed_live_gather": True},
            {"mixed_live_gather": True, "mixed_live_widths": (256,)},
            {"mixed_live_gather": True, "mixed_live_widths": (128, 256)},
            # TPU_DCP_MLA_MIXED_BODY: each body lever alone and the default set.
            *(
                {
                    "mixed_live_gather": True,
                    "mixed_live_widths": (256, 384),
                    "mixed_body_levers": levers,
                }
                for levers in (
                    ("tr",),
                    ("zu", "pv512"),
                    ("pv512",),
                    ("noinf",),
                    ("pbf16",),
                    sparse_mla.MIXED_BODY_DEFAULT,
                    # TPU_DCP_MLA_MIXED_KERNEL_V2 stage-A levers (exact).
                    ("fxskip",),
                    ("pair",),
                    sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS,
                )
            ),
            {
                "mixed_live_gather": True,
                "mixed_body_levers": sparse_mla.MIXED_BODY_DEFAULT,
            },
            # TPU_DCP_MLA_MIXED_BODY_SMALL: the levers on buckets of <= 64
            # tokens, which take no mixed_body_levers.
            *(
                {
                    "mixed_live_gather": True,
                    "mixed_live_widths": (256, 384),
                    "mixed_body_levers": sparse_mla.MIXED_BODY_DEFAULT,
                    "mixed_body_small_levers": levers,
                }
                for levers in (
                    sparse_mla.MIXED_BODY_SMALL_DEFAULT,
                    sparse_mla.MIXED_BODY_SMALL_DEFAULT + ("pair",),
                    sparse_mla.MIXED_BODY_SMALL_DEFAULT + ("quad",),
                )
            ),
        ):
            out, lse = jax.block_until_ready(run(topk_glued, **kw))
            active_levers = (
                kw.get("mixed_body_small_levers", ())
                if query_tokens <= sparse_mla.MIXED_BODY_MAX_SKIP_TOKENS
                else kw.get("mixed_body_levers", ())
            )
            if (
                isinstance(active_levers, tuple)
                and "zu" in active_levers
                and "pair" in active_levers
            ):
                # TODO: Investigate 1-3 ULP float32 lse diff on
                # zu + pair under HEAD Mosaic TPU and restore bit-exact check.
                np.testing.assert_allclose(
                    np.asarray(out, dtype=np.float32)[:real_tokens][own],
                    np.asarray(ref, dtype=np.float32)[:real_tokens][own],
                    rtol=1e-2,
                    atol=2e-3,
                    err_msg=str(kw),
                )
                np.testing.assert_allclose(
                    np.asarray(lse, dtype=np.float32)[:real_tokens][own],
                    np.asarray(ref_lse, dtype=np.float32)[:real_tokens][own],
                    rtol=1e-6,
                    atol=2e-6,
                    err_msg=str(kw),
                )
            else:
                np.testing.assert_array_equal(
                    bits(out)[:real_tokens][own],
                    bits(ref)[:real_tokens][own],
                    err_msg=str(kw),
                )
                np.testing.assert_array_equal(
                    np.asarray(lse)[:real_tokens][own].view(np.uint32),
                    np.asarray(ref_lse)[:real_tokens][own].view(np.uint32),
                    err_msg=str(kw),
                )
        # Positive control: one moved live entry of the longest row moves it.
        row = int(np.argmax(np.where(own, counts[:real_tokens], -1)))
        moved = topk_glued.at[row, 0].set((topk_glued[row, 0] + 1) % 8192)
        bad, _ = jax.block_until_ready(run(moved, mixed_live_gather=True))
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))
        bad, _ = jax.block_until_ready(
            run(
                moved,
                mixed_live_gather=True,
                mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT,
            )
        )
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))

    @parameterized.product(
        (
            {"query_tokens": 64, "seq_q": (4, 4, 49)},
            {"query_tokens": 512, "seq_q": (4, 4, 300)},
            {"query_tokens": 1024, "seq_q": (4, 4, 1000)},
        ),
        overflow=(False, True),
    )
    def test_mixed_mask_in_kernel_bit_identical(self, query_tokens, seq_q, overflow):
        """TPU_DCP_MLA_MIXED_MASK_IN_KERNEL (mixed buckets): the raw top-k with
        `lse_mask_empty` matches the production DCP glue (dummy key 0 + owns
        lse mask) bit for bit on every owning real row, on the served mixed
        configuration (live gather, widths, body levers) and the plain capped
        path; empty rows get lse == -inf and a finite output by themselves,
        including a 16-token grid step whose tokens all own nothing."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        rng = np.random.default_rng(20261012 + query_tokens + int(overflow))
        problem, topk_glued, owns, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        if not overflow:
            counts = np.clip(rng.normal(128, 30, size=query_tokens), 0, 400).astype(int)
        counts[0] = 0
        counts[16:32] = 0  # one whole grid step owns nothing (0 live atoms)
        live = np.arange(2048)[None, :] < counts[:, None]
        topk_raw = jnp.where(jnp.asarray(live), problem["topk"], -1)
        owns = jnp.any(topk_raw >= 0, axis=-1)
        topk_glued = topk_raw.at[:, 0].set(
            jnp.where(owns, topk_raw[:, 0], jnp.int32(0))
        )
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, **kw):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                **kw,
            )
            return out[..., :NOPE_DIM], lse

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        own = np.asarray(owns)[:real_tokens]
        self.assertTrue((~own).any() and own.any())
        served = {
            "mixed_live_gather": True,
            "mixed_live_widths": (256, 384),
            "mixed_body_levers": sparse_mla.MIXED_BODY_DEFAULT,
        }
        for kw in ({}, {"mixed_live_gather": True}, served):
            ref, ref_lse = jax.block_until_ready(run(topk_glued, **kw))
            ref_lse = jnp.where(owns[:, None], ref_lse, -jnp.inf)
            out, lse = jax.block_until_ready(run(topk_raw, lse_mask_empty=True, **kw))
            np.testing.assert_array_equal(
                bits(out)[:real_tokens][own],
                bits(ref)[:real_tokens][own],
                err_msg=str(kw),
            )
            np.testing.assert_array_equal(
                np.asarray(lse)[:real_tokens][own].view(np.uint32),
                np.asarray(ref_lse)[:real_tokens][own].view(np.uint32),
                err_msg=str(kw),
            )
            self.assertTrue(
                np.all(np.asarray(lse)[:real_tokens][~own] == -np.inf), str(kw)
            )
            self.assertTrue(
                np.isfinite(np.asarray(out, np.float32)[:real_tokens]).all(), str(kw)
            )
        # Positive control 1: without the in-kernel mask the raw top-k leaves
        # finite lse on the empty rows (the merge would weight them in).
        _, bad_lse = jax.block_until_ready(run(topk_raw, **served))
        self.assertFalse(np.all(np.asarray(bad_lse)[:real_tokens][~own] == -np.inf))
        # Positive control 2: one moved live entry of the longest row moves it.
        row = int(np.argmax(np.where(own, counts[:real_tokens], -1)))
        moved = topk_raw.at[row, 0].set((topk_raw[row, 0] + 1) % 8192)
        bad, _ = jax.block_until_ready(run(moved, lse_mask_empty=True, **served))
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))

    @parameterized.parameters((512, 300), (1024, 1000), (1024, 77))
    def test_capped_window_live_matches_reference(self, num_tokens, real):
        """`prepare_capped_window_live`: per chunk, window 0 is a permutation of
        `prepare_capped_window_indices`'s (16-token x 64-slot) blocks with
        group g's live blocks at off(g) + a; windows >= 1 are unchanged."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Mosaic kernel requires a TPU")
        rng = np.random.default_rng(num_tokens + real)
        page_size, total_pages, pps, topk, cap, chunk, bz = (
            256,
            2085,
            256,
            2048,
            512,
            256,
            16,
        )
        page_table = jnp.asarray(rng.integers(0, total_pages, size=8 * pps), jnp.int32)
        cu_q_lens = jnp.asarray([0] + [real] * 8, jnp.int32)
        token_end = jnp.int32(real)
        for counts in (
            rng.integers(1, 300, size=num_tokens),
            np.r_[rng.integers(1, 300, size=num_tokens - 1), 1500],
        ):
            counts[real - 1] = max(counts[real - 1], 1)
            logical = rng.integers(0, pps * page_size, size=(num_tokens, topk))
            topk_idx = jnp.asarray(
                np.where(np.arange(topk)[None] < counts[:, None], logical, -1),
                jnp.int32,
            )
            kv = jnp.sum(topk_idx != -1, axis=-1)
            lw = sparse_mla.capped_live_windows(
                kv,
                token_end,
                chunk_size=chunk,
                kernel_batch_size=bz,
                topk_cap=cap,
                num_windows=topk // cap,
            )
            tab, num_live = sparse_mla.live_group_table(
                kv,
                token_end,
                chunk_size=chunk,
                kernel_batch_size=bz,
                topk_cap=cap,
                num_windows=topk // cap,
            )
            rows = sparse_mla.prepare_capped_window_live(
                topk_idx,
                page_table,
                cu_q_lens,
                lw,
                tab,
                chunk_size=chunk,
                kernel_batch_size=bz,
                topk_cap=cap,
                page_size=page_size,
                total_num_pages=total_pages,
            )
            want = sparse_mla.prepare_capped_window_indices(
                topk_idx,
                page_table,
                cu_q_lens,
                lw,
                chunk_size=chunk,
                topk_cap=cap,
                page_size=page_size,
                total_num_pages=total_pages,
            )
            lw, tab, num_live = int(lw), np.asarray(tab), np.asarray(num_live)
            nc, gpc, ng = num_tokens // chunk, chunk // bz, num_tokens // bz
            got = np.asarray(rows).reshape(nc, 4, chunk * cap)
            ref = np.asarray(want).reshape(nc, 4, chunk, cap)
            for c in range(nc):
                np.testing.assert_array_equal(
                    got[c, 1:lw].reshape(-1), ref[c, 1:lw].reshape(-1)
                )
                blocks = got[c, 0].reshape(gpc * 8, bz * 64)
                ref_blocks = ref[c, 0].reshape(gpc, bz, 8, 64).transpose(0, 2, 1, 3)
                ref_blocks = ref_blocks.reshape(gpc * 8, bz * 64)
                self.assertEqual(
                    sorted(map(bytes, blocks)), sorted(map(bytes, ref_blocks))
                )
                for tb in range(gpc):
                    g = c * gpc + tb
                    a_live, off = int(tab[g]), int(tab[ng + g])
                    for a in range(a_live):
                        np.testing.assert_array_equal(
                            blocks[off + a], ref_blocks[tb * 8 + a]
                        )
                if lw == 1:
                    self.assertEqual(
                        num_live[c], tab[c * gpc : (c + 1) * gpc].sum() * bz * 64
                    )

    def _live_fused_case(self, rng, num_tokens, real, overflow, pps=256):
        page_size, total_pages, topk = 256, 2085, 2048
        page_table = jnp.asarray(rng.integers(0, total_pages, size=8 * pps), jnp.int32)
        # Ragged: several short sequences then one long one (a mixed step).
        seq = [4, 4, 4, 4]
        seq.append(real - sum(seq))
        seq += [0] * (8 - len(seq))
        cu_q_lens = jnp.asarray(np.r_[0, np.cumsum(seq)], jnp.int32)
        counts = rng.integers(0, 300, size=num_tokens)
        counts[0] = 0  # an empty row
        counts[16:32] = 0  # a whole 16-token group owns nothing
        counts[32:48] = 512  # a whole group with every atom live
        counts[48] = 64  # exact atom edge
        if overflow:
            counts[min(real, num_tokens) - 1] = 1500  # last gridded token overflows
            counts[50] = 513
        else:
            counts = np.minimum(counts, 512)
        logical = rng.integers(0, pps * page_size, size=(num_tokens, topk))
        topk_idx = jnp.asarray(
            np.where(np.arange(topk)[None] < counts[:, None], logical, -1), jnp.int32
        )
        return page_table, cu_q_lens, jnp.int32(real), topk_idx, page_size, total_pages

    def _live_fused_check(self, num_tokens, real, overflow, fault=None):
        rng = np.random.default_rng(7 * num_tokens + real + int(overflow))
        page_table, cu_q_lens, token_end, topk_idx, page_size, total_pages = (
            self._live_fused_case(rng, num_tokens, real, overflow)
        )
        topk, cap, bz = 2048, 512, 16
        chunk = min(256, num_tokens)
        kw = dict(chunk_size=chunk, kernel_batch_size=bz, topk_cap=cap)
        kv = jnp.sum(topk_idx != -1, axis=-1)
        lw = sparse_mla.capped_live_windows(
            kv, token_end, num_windows=topk // cap, **kw
        )
        tab, num_live = sparse_mla.live_group_table(
            kv, token_end, num_windows=topk // cap, **kw
        )
        want = sparse_mla.prepare_capped_window_live(
            topk_idx,
            page_table,
            cu_q_lens,
            lw,
            tab,
            page_size=page_size,
            total_num_pages=total_pages,
            **kw,
        )
        rows, got_kv, got_tab, got_live = sparse_mla.prepare_capped_window_live_fused(
            topk_idx,
            page_table,
            cu_q_lens,
            token_end,
            page_size=page_size,
            total_num_pages=total_pages,
            _fault=fault,
            **kw,
        )
        np.testing.assert_array_equal(np.asarray(got_kv), np.asarray(kv))
        np.testing.assert_array_equal(np.asarray(got_tab), np.asarray(tab))
        np.testing.assert_array_equal(np.asarray(got_live), np.asarray(num_live))
        nc = num_tokens // chunk
        region = chunk * cap // 128
        want = np.asarray(want).reshape(nc, 4 * region, 128)
        kv_np, te = np.asarray(kv), int(token_end)
        overflowed = 0
        for c in range(nc):
            got = np.asarray(rows[c])
            self.assertEqual(got.shape, (4 * region, 128))
            # The chunk's own window bound, as its gather reads it.
            grid = min(max(te - c * chunk, 0), chunk)
            grid = -(-grid // bz) * bz
            tw = np.where(
                np.arange(chunk) < grid,
                -(-np.maximum(kv_np[c * chunk : (c + 1) * chunk], 1) // cap),
                1,
            )
            cw = int(np.clip(tw.max(), 1, 4))
            overflowed += cw > 1
            np.testing.assert_array_equal(
                got[: cw * region], want[c, : cw * region], err_msg=f"chunk {c} cw {cw}"
            )
        if overflow:
            self.assertGreater(overflowed, 0)
        return topk_idx

    @parameterized.product(
        shape=(
            (128, 100),
            (256, 200),
            (512, 300),
            (1024, 1000),
            (1024, 77),
            (2048, 2048),
            (4096, 3000),
        ),
        overflow=(False, True),
    )
    def test_capped_window_live_fused_matches_live(self, shape, overflow):
        """TPU_DCP_MLA_MIXED_FUSED_PREP: `prepare_capped_window_live_fused` ==
        kv_lens + `live_group_table` + `prepare_capped_window_live` bit for bit:
        kv_lens, the group table, the gather bound, window 0 of every chunk and
        every window < W(c) the chunk's gather reads."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Mosaic kernel requires a TPU")
        num_tokens, real = shape
        self._live_fused_check(num_tokens, real, overflow)

    def test_capped_window_live_fused_faults_caught(self):
        """Positive controls: each injected fault fails the bitwise check."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Mosaic kernel requires a TPU")
        for fault in ("kv", "off", "win1"):
            with self.assertRaises(AssertionError, msg=fault):
                self._live_fused_check(1024, 1000, True, fault=fault)

    @parameterized.parameters(
        {"query_tokens": 64, "seq_q": (4, 4, 49)},
        {"query_tokens": 512, "seq_q": (4, 4, 300)},
        {"query_tokens": 1024, "seq_q": (4, 4, 1000)},
        {"query_tokens": 2048, "seq_q": (4, 4, 2040)},
    )
    def test_mixed_fused_prep_bit_identical(self, query_tokens, seq_q):
        """TPU_DCP_MLA_MIXED_FUSED_PREP through `sparse_ragged_paged_attention`
        on the served mixed config (raw top-k, in-kernel mask, live gather,
        widths, body levers): every real row's output and lse bit for bit."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        rng = np.random.default_rng(20261013 + query_tokens)
        problem, _, _, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        counts[16:32] = 0
        live = np.arange(2048)[None, :] < counts[:, None]
        topk_raw = jnp.where(jnp.asarray(live), problem["topk"], -1)
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, **kw):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                lse_mask_empty=True,
                mixed_live_gather=True,
                mixed_live_widths=(256, 384),
                mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT,
                **kw,
            )
            return out[..., :NOPE_DIM], lse

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        ref, ref_lse = jax.block_until_ready(run(topk_raw))
        out, lse = jax.block_until_ready(run(topk_raw, mixed_fused_prep=True))
        np.testing.assert_array_equal(bits(out)[:real_tokens], bits(ref)[:real_tokens])
        np.testing.assert_array_equal(
            np.asarray(lse)[:real_tokens].view(np.uint32),
            np.asarray(ref_lse)[:real_tokens].view(np.uint32),
        )
        # Positive control: one moved live entry of the longest row moves it.
        row = int(np.argmax(counts[:real_tokens]))
        moved = topk_raw.at[row, 0].set((topk_raw[row, 0] + 1) % 8192)
        bad, _ = jax.block_until_ready(run(moved, mixed_fused_prep=True))
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))

    @parameterized.product(
        (
            {"query_tokens": 1024, "seq_q": (4, 4, 1000)},
            {"query_tokens": 2048, "seq_q": (4, 4, 2040)},
        ),
        pieces=(0, 2),
    )
    def test_mixed_chunk_512_bit_identical(self, query_tokens, seq_q, pieces):
        """TPU_DCP_MLA_TOPK_CAP_CHUNK=512 vs the served 256 on the served
        mixed config (raw top-k, fused prep, live gather, widths 256/384, in-
        kernel mask, split q, merge pieces): every real row's output and lse
        bit for bit. The chunk only regroups whole 16-token grid steps into
        gather calls; each grid step's rows, widths and softmax are the same."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        rng = np.random.default_rng(20261018 + query_tokens + pieces)
        problem, _, _, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        counts[16:32] = 0
        live = np.arange(2048)[None, :] < counts[:, None]
        topk_raw = jnp.where(jnp.asarray(live), problem["topk"], -1)
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]
        real_tokens = int(sum(seq_q))

        def run(topk_in, chunk):
            out, lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_in,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=chunk,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                lse_mask_empty=True,
                mixed_live_gather=True,
                mixed_live_widths=(256, 384),
                mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT,
                mixed_fused_prep=True,
                out_pieces=pieces,
            )
            return out[..., :NOPE_DIM], lse

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        self.assertGreater(int((counts[:real_tokens] > 512).sum()), 0)  # overflow rows
        ref, ref_lse = jax.block_until_ready(run(topk_raw, 256))
        out, lse = jax.block_until_ready(run(topk_raw, 512))
        np.testing.assert_array_equal(bits(out)[:real_tokens], bits(ref)[:real_tokens])
        np.testing.assert_array_equal(
            np.asarray(lse)[:real_tokens].view(np.uint32),
            np.asarray(ref_lse)[:real_tokens].view(np.uint32),
        )
        # Positive control: one moved live entry of the longest row moves it.
        row = int(np.argmax(counts[:real_tokens]))
        moved = topk_raw.at[row, 0].set((topk_raw[row, 0] + 1) % 8192)
        bad, _ = jax.block_until_ready(run(moved, 512))
        self.assertFalse(np.array_equal(bits(bad)[row], bits(ref)[row]))

    def _merge_pieces_run(self, query_tokens, seq_q):
        """The served mixed config (fused prep, live gather, widths, levers,
        in-kernel mask) at `query_tokens`; returns (run, counts, real)."""
        rng = np.random.default_rng(20261012 + query_tokens)
        problem, _, _, counts, page_table, cu_q_lens, distribution = (
            self._split_q_lse_case(query_tokens, seq_q, rng)
        )
        counts[16:32] = 0
        live = np.arange(2048)[None, :] < counts[:, None]
        topk_raw = jnp.where(jnp.asarray(live), problem["topk"], -1)
        q_nope = problem["q"][..., :NOPE_DIM]
        q_pe = problem["q"][..., NOPE_DIM:]

        def run(**kw):
            return sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                problem["sparsecore_nope"],
                problem["sparsecore_rope"],
                topk_raw,
                page_table,
                cu_q_lens,
                distribution,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=256,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                lse_mask_empty=True,
                mixed_live_gather=True,
                mixed_live_widths=(256, 384),
                mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT,
                mixed_fused_prep=True,
                **kw,
            )

        return run, counts, int(sum(seq_q))

    @parameterized.parameters(
        # The served mixed buckets: c1k (merge chunk 128 < attention chunk
        # 256), c2k (one chunk per piece), c8k (two chunks per piece).
        {"query_tokens": 1024, "seq_q": (4, 4, 1000)},
        {"query_tokens": 2048, "seq_q": (4, 4, 2040)},
        {"query_tokens": 4096, "seq_q": (4, 4, 3500)},
    )
    def test_merge_pieces_bit_identical(self, query_tokens, seq_q):
        """TPU_DCP_MLA_MERGE_PIECES (`out_pieces=8`): every real row's output
        and every row's lse bit for bit, and the rows past the real tokens
        weighted 0 by any merge (lse -inf) on both paths."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        run, _, real = self._merge_pieces_run(query_tokens, seq_q)

        def bits(x):
            return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))

        ref, ref_lse = jax.block_until_ready(run())
        out, lse = jax.block_until_ready(run(out_pieces=8))
        # Gathers first (TPU_DCP_MLA_MERGE_PIECES=3): the same buffers.
        out_gf, lse_gf = jax.block_until_ready(
            run(out_pieces=8, out_pieces_gather_first=True)
        )
        w = np.isfinite(np.asarray(lse)).any(axis=-1)
        np.testing.assert_array_equal(bits(out_gf)[w], bits(out)[w])
        np.testing.assert_array_equal(
            np.asarray(lse_gf).view(np.uint32), np.asarray(lse).view(np.uint32)
        )
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(lse.shape, ref_lse.shape)
        np.testing.assert_array_equal(bits(out)[:real], bits(ref)[:real])
        np.testing.assert_array_equal(
            np.asarray(lse).view(np.uint32), np.asarray(ref_lse).view(np.uint32)
        )
        # Every row a merge can weight above 0 (any finite lse) matches bit for
        # bit, padding rows the grid wrote included; the rest have lse -inf on
        # both paths, weight 0 in the merge's `where` whatever they hold.
        weighted = np.isfinite(np.asarray(lse)).any(axis=-1)
        np.testing.assert_array_equal(bits(out)[weighted], bits(ref)[weighted])
        self.assertTrue(np.all(np.asarray(lse)[~weighted] == -np.inf))
        self.assertGreater(int((~weighted).sum()), 0)
        # Positive control: swapping two pieces is caught.
        bad, _ = jax.block_until_ready(run(out_pieces=8, out_pieces_fault="swap"))
        self.assertFalse(np.array_equal(bits(bad)[:real], bits(ref)[:real]))

    @parameterized.parameters((2048, 1), (4096, 2))
    def test_merge_pieces_cut_the_dependency(self, query_tokens, calls):
        """Piece 0 alone needs only its own attention chunks: with
        `out_pieces=8`, a program reading rows [0, T/8) keeps `calls` MLA
        kernel calls; the threaded incumbent keeps all T/256 of them."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        run, _, _ = self._merge_pieces_run(query_tokens, (4, 4, query_tokens - 8))
        rows = query_tokens // 8

        # Named `layers` for `_optimized_hlo`'s XLA-dump fallback glob.
        def layers(dummy, *, pieces):
            out, lse = run(out_pieces=pieces)
            return out[:rows].astype(jnp.float32).sum() + lse[:rows].sum() + dummy

        counts = {}
        for pieces in (0, 8):
            fn = jax.jit(functools.partial(layers, pieces=pieces))
            hlo = _optimized_hlo(fn, jnp.float32(0))
            counts[pieces] = sum(
                "custom-call(" in line and "MLA-sparsecore" in line
                for line in hlo.splitlines()
            )
        # Positive control: the threaded buffer keeps every chunk.
        self.assertEqual(counts[0], query_tokens // 256, counts)
        self.assertEqual(counts[8], calls, counts)

    def test_merge_pieces_supported(self):
        ok = sparse_mla.merge_pieces_supported
        self.assertTrue(ok(4096, 256, 8))
        self.assertTrue(ok(2048, 256, 8))
        self.assertTrue(ok(1024, 256, 8))
        self.assertFalse(ok(256, 256, 8))  # one chunk: nothing to split
        self.assertFalse(ok(1024, 256, 1))
        self.assertFalse(ok(3072, 256, 8))  # 384-row pieces straddle chunks
        self.assertFalse(ok(1000, 256, 8))

    @parameterized.parameters((16, 4, 1), (32, 4, 1), (32, 16, 16))
    def test_fused_window_prep_matches_reference(self, num_tokens, bz, atoms):
        """`prepare_capped_window_fused` rows == `prepare_capped_window_indices`
        on every live window, and the live vector in its trailing tile == the
        gather's own bound."""
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("Mosaic kernel requires a TPU")

        rng = np.random.default_rng(num_tokens)
        page_size, total_pages, pps, topk, cap = 256, 2085, 256, 2048, 512
        page_table = jnp.asarray(rng.integers(0, total_pages, size=8 * pps), jnp.int32)
        cu_q_lens = jnp.asarray(np.minimum(np.arange(9) * 4, num_tokens - 3), jnp.int32)
        token_end = int(cu_q_lens[-1])
        for counts in (
            rng.integers(0, 300, size=num_tokens),
            np.r_[rng.integers(0, 300, size=num_tokens - 1), 1500],
        ):
            logical = rng.integers(0, pps * page_size, size=(num_tokens, topk))
            topk_idx = jnp.asarray(
                np.where(np.arange(topk)[None] < counts[:, None], logical, -1),
                jnp.int32,
            )
            rows = sparse_mla.prepare_capped_window_fused(
                topk_idx,
                page_table,
                cu_q_lens,
                jnp.int32(token_end),
                topk_cap=cap,
                page_size=page_size,
                total_num_pages=total_pages,
                kernel_batch_size=bz,
                gather_atoms=atoms,
            )
            grid = -(-token_end // bz) * bz
            lw = int(
                min(max(1, max(-(-max(int(c), 1) // cap) for c in counts[:grid])), 4)
            )
            want = sparse_mla.prepare_capped_window_indices(
                topk_idx,
                page_table,
                cu_q_lens,
                jnp.int32(lw),
                chunk_size=num_tokens,
                topk_cap=cap,
                page_size=page_size,
                total_num_pages=total_pages,
            )
            window_rows = 4 * num_tokens * cap // 128
            self.assertEqual(
                rows.shape, (window_rows + sparse_mla.FUSED_PREP_META_ROWS, 128)
            )
            got = np.asarray(rows)[:window_rows].reshape(4, num_tokens, cap)[:lw]
            np.testing.assert_array_equal(
                got, np.asarray(want).reshape(4, num_tokens, cap)[:lw]
            )
            _, _, a, occ, nb = native_sc_gather.live_vec_geometry(
                num_tokens * topk, atoms
            )
            num_live = (lw - 1) * num_tokens * cap + grid * cap
            live_b = min(-(-num_live // occ), nb)
            live_vec = np.asarray(rows).reshape(-1)[num_tokens * topk :][:32]
            np.testing.assert_array_equal(
                live_vec, [live_b] * 16 + [-(-live_b // 32)] * 16
            )

    def test_topk_cap_validation(self):
        q = jnp.zeros((16, 8, HEAD_DIM), jnp.bfloat16)
        nope = jnp.zeros((16, 256, 128), jnp.uint32)
        rope = jnp.zeros((16, 64, 128), jnp.uint32)
        topk_idx = jnp.zeros((16, 256), jnp.int32)
        for bad_cap in (96, 192):
            with self.assertRaisesRegex(ValueError, "topk_cap"):
                sparse_mla.sparse_ragged_paged_attention(
                    q,
                    nope,
                    rope,
                    topk_idx,
                    jnp.arange(16, dtype=jnp.int32),
                    jnp.array([0, 16], jnp.int32),
                    jnp.array([0, 1, 1], jnp.int32),
                    cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                    topk_cap=bad_cap,
                )

    def test_mixed_body_small_levers_validation(self):
        q = jnp.zeros((64, 8, HEAD_DIM), jnp.bfloat16)
        nope = jnp.zeros((16, 256, 128), jnp.uint32)
        rope = jnp.zeros((16, 64, 128), jnp.uint32)
        topk_idx = jnp.zeros((64, 2048), jnp.int32)
        for bad, message in (
            (("zu",), "'zu' needs 'pv512'"),
            (("zu", "pv512"), "split_q"),
            (("pair", "quad"), "alternatives"),
            (("lrows",), "not in"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                sparse_mla.sparse_ragged_paged_attention(
                    q,
                    nope,
                    rope,
                    topk_idx,
                    jnp.arange(16, dtype=jnp.int32),
                    jnp.array([0, 64], jnp.int32),
                    jnp.array([0, 1, 1], jnp.int32),
                    cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                    topk_cap=512,
                    mixed_live_gather=True,
                    mixed_body_small_levers=bad,
                )

    def test_zu_and_send_exchange_validation(self):
        nope = jnp.zeros((16, 256, 128), jnp.uint32)
        rope = jnp.zeros((16, 64, 128), jnp.uint32)
        pages = jnp.arange(16, dtype=jnp.int32)
        dist = jnp.array([0, 1, 1], jnp.int32)

        # mixed_body_levers and decode_body_levers require pv512 and q_pe for zu.
        q_full = jnp.zeros((64, 8, HEAD_DIM), jnp.bfloat16)
        q_nope = jnp.zeros((64, 8, NOPE_DIM), jnp.bfloat16)
        q_pe = jnp.zeros((64, 8, ROPE_DIM), jnp.bfloat16)
        topk_64 = jnp.zeros((64, 2048), jnp.int32)
        cu_64 = jnp.array([0, 64], jnp.int32)
        for kw in (
            {"mixed_body_levers": ("zu",), "q_pe": q_pe},
            {"mixed_body_levers": ("zu", "pv512")},
            {"decode_body_levers": ("zu", "pv512")},
        ):
            with self.assertRaisesRegex(ValueError, "'zu' needs 'pv512'"):
                sparse_mla.sparse_ragged_paged_attention(
                    q_nope if "q_pe" in kw else q_full,
                    nope,
                    rope,
                    topk_64,
                    pages,
                    cu_64,
                    dist,
                    cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                    topk_cap=512,
                    **kw,
                )

        # send_exchange merge rejects send_rows > 128.
        with self.assertRaisesRegex(ValueError, "send_rows <= 128"):
            sparse_mla.sparse_ragged_paged_attention(
                jnp.zeros((64, 64, NOPE_DIM), jnp.bfloat16),
                nope,
                rope,
                topk_64,
                pages,
                cu_64,
                dist,
                q_pe=jnp.zeros((64, 64, ROPE_DIM), jnp.bfloat16),
                return_lse=True,
                lse_lane_dense=True,
                lse_in_kernel=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=64,
                attention_kernel_batch_size=16,
                send_world=16,
                send_exchange=("dcp", 16, 16 * 1024 * 1024, True, True),
                send_peer=jnp.zeros((3,), jnp.int32),
            )

        # Multi-step send_exchange merge rejects send_world > 64.
        with self.assertRaisesRegex(ValueError, "merge_sender_rows"):
            sparse_mla.sparse_ragged_paged_attention(
                jnp.zeros((64, 128, NOPE_DIM), jnp.bfloat16),
                nope,
                rope,
                topk_64,
                pages,
                cu_64,
                dist,
                q_pe=jnp.zeros((64, 128, ROPE_DIM), jnp.bfloat16),
                return_lse=True,
                lse_lane_dense=True,
                lse_in_kernel=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=64,
                attention_kernel_batch_size=16,
                send_world=128,
                send_exchange=("dcp", 128, 16 * 1024 * 1024, True, True),
                send_peer=jnp.zeros((3,), jnp.int32),
            )

        # decode_body_levers step8 override is validated against send_layout.
        with self.assertRaisesRegex(ValueError, "send layout unsupported"):
            sparse_mla.sparse_ragged_paged_attention(
                jnp.zeros((16, 16, NOPE_DIM), jnp.bfloat16),
                nope,
                rope,
                jnp.zeros((16, 2048), jnp.int32),
                pages,
                jnp.array([0, 16], jnp.int32),
                dist,
                q_pe=jnp.zeros((16, 16, ROPE_DIM), jnp.bfloat16),
                return_lse=True,
                lse_lane_dense=True,
                lse_mask_empty=True,
                lse_in_kernel=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=16,
                small_chunk_tokens=32,
                small_chunk_batch_size=16,
                topk_cap=512,
                fused_window_prep=True,
                decode_row_widths=(128,),
                decode_body_levers=("step8",),
                send_world=16,
            )

        # Direct dcp_merge validation checks.
        dummy_recv = jax.ShapeDtypeStruct((1, 16, NOPE_DIM), jnp.int16)
        with self.assertRaisesRegex(ValueError, "merge_sender_rows"):
            sparse_mla.small_all_to_all.merge_weights(
                dummy_recv, None, num_cores=72, word_row=15, tl=64
            )
        with self.assertRaisesRegex(ValueError, "tl <= 128"):
            sparse_mla.small_all_to_all.merge_weights(
                dummy_recv, None, num_cores=16, word_row=15, tl=256
            )
        with self.assertRaisesRegex(ValueError, "merge_sender_rows"):
            sparse_mla.small_all_to_all.merge_chunk(
                dummy_recv, None, 0, 64, num_cores=72, part_row=16
            )

    def test_uncapped_dcp_sparsecore_clamped_atoms_matches_tensorcore(self):
        if (
            backend.get_default_device().platform != "tpu"
            or pltpu.get_tpu_info().sparse_core is None
        ):
            self.skipTest("SparseCore cache-layout attention requires a TPU")
        problem = _build_problem(
            np.random.default_rng(20261209),
            k_scale=0.75,
            query_tokens=6,
            topk=2048,
        )
        # Token 0 has kv_len=500 so uncapped DCP writes SKIP_INDEX past the
        # first window; chunk_size=6 forces atoms_per_batch below 16 on TPU7x.
        topk = problem["topk"].at[0, 500:].set(-1)
        common = dict(
            sm_scale=0.125,
            k_scale=0.75,
            return_lse=True,
            is_dcp_mode=True,
            gather_and_attention_chunk_size=6,
            attention_kernel_batch_size=2,
            small_chunk_tokens=0,
            sparsecore_atoms_per_batch=16,
        )
        tc_out, tc_lse = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["tensorcore_nope"],
            problem["tensorcore_rope"],
            topk,
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            cache_layout=sparse_mla.TENSORCORE_CACHE_LAYOUT,
            **common,
        )
        sc_out, sc_lse = sparse_mla.sparse_ragged_paged_attention(
            problem["q"],
            problem["sparsecore_nope"],
            problem["sparsecore_rope"],
            topk,
            problem["page_table"],
            problem["cu_q_lens"],
            problem["distribution"],
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            **common,
        )
        np.testing.assert_array_equal(np.asarray(sc_out), np.asarray(tc_out))
        np.testing.assert_array_equal(np.asarray(sc_lse), np.asarray(tc_lse))

    def test_sparsecore_layout_validation(self):
        q = jnp.zeros((128, 8, HEAD_DIM), jnp.bfloat16)
        nope = jnp.zeros((16, 256, 128), jnp.uint32)
        rope = jnp.zeros((16, 64, 128), jnp.uint32)
        indices = jnp.zeros((128, 256), jnp.int32)
        cu_q_lens = jnp.array([0, 128], jnp.int32)
        distribution = jnp.array([0, 1, 1], jnp.int32)

        with self.assertRaisesRegex(ValueError, "sparsecore NOPE"):
            sparse_mla.sparse_ragged_paged_attention(
                q,
                nope.astype(jnp.uint8),
                rope,
                indices,
                None,
                cu_q_lens,
                distribution,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            )
        with self.assertRaisesRegex(ValueError, "sparsecore ROPE"):
            sparse_mla.sparse_ragged_paged_attention(
                q,
                nope,
                rope.astype(jnp.uint8),
                indices,
                None,
                cu_q_lens,
                distribution,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            )
        with self.assertRaisesRegex(ValueError, "4 \\* ROPE cache size"):
            sparse_mla.sparse_ragged_paged_attention(
                q,
                nope[:8],
                rope,
                indices,
                None,
                cu_q_lens,
                distribution,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            )
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            sparse_mla.sparse_ragged_paged_attention(
                q,
                nope,
                rope,
                indices[:, :-1],
                None,
                cu_q_lens,
                distribution,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            )


if __name__ == "__main__":
    absltest.main()
