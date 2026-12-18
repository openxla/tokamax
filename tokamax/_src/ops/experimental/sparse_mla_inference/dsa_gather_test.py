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
"""Byte-exact tests for the SparseCore dsa_gather kernel.

The gather is content-agnostic byte transport, so the host-side oracle is
direct indexing into the source byte arrays and every comparison is exact.
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.masked_dense_mla import kv_cache_utils
from tokamax._src.ops.experimental.sparse_mla_inference import dsa_gather

LKV_DIM = 512
PAGE_SIZE = 32


class CsaGatherTest(parameterized.TestCase):
    def setUp(self):
        super().setUp()
        if backend.get_default_device().platform != "tpu" or pltpu.get_tpu_info().sparse_core is None:
            self.skipTest("dsa_gather requires a TPU (SparseCore).")
        self.rng = np.random.default_rng(42)

    def _make_caches(self, pages):
        """Random caches plus the plain arrays the oracle indexes into."""
        num_tokens = pages * PAGE_SIZE
        nope_bytes = self.rng.integers(0, 256, (num_tokens, LKV_DIM), np.uint8)
        rope_bytes = self.rng.integers(
            0, 256, (num_tokens, kv_cache_utils.TILE_LANE_BYTES), np.uint8
        )

        nope_cache = jnp.asarray(nope_bytes).reshape(
            pages, PAGE_SIZE, kv_cache_utils.WORD_BYTES, kv_cache_utils.TILE_LANE_BYTES
        )
        rope_cache = jnp.asarray(rope_bytes).reshape(
            pages,
            PAGE_SIZE // kv_cache_utils.WORD_BYTES,
            kv_cache_utils.WORD_BYTES,
            kv_cache_utils.TILE_LANE_BYTES,
        )
        return nope_cache, rope_cache, nope_bytes, rope_bytes

    def _check(self, nope_cache, rope_cache, nope_bytes, rope_bytes, indices):
        nope_out, rope_out = dsa_gather.dsa_gather(
            nope_cache, rope_cache, jnp.asarray(indices)
        )
        np.testing.assert_array_equal(
            np.asarray(nope_out).reshape(len(indices), -1), nope_bytes[indices]
        )
        np.testing.assert_array_equal(np.asarray(rope_out), rope_bytes[indices])

    @parameterized.named_parameters(
        # Odd count exercises the internal padding to the SC block size;
        # sampling with replacement exercises duplicate indices.
        dict(testcase_name="random_with_duplicates", pages=8, n=1000),
        dict(testcase_name="small_odd", pages=2, n=17),
        dict(testcase_name="large", pages=16, n=8192),
    )
    def test_gather_matches_direct_indexing(self, pages, n):
        nope_cache, rope_cache, nope_bytes, rope_bytes = self._make_caches(pages)
        indices = self.rng.integers(0, pages * PAGE_SIZE, n).astype(np.int32)
        self._check(nope_cache, rope_cache, nope_bytes, rope_bytes, indices)

    def test_all_byte_lanes(self):
        """Every position of every page: covers all four rope byte lanes and
        every tile row, in permuted (non-contiguous) order."""
        pages = 4
        nope_cache, rope_cache, nope_bytes, rope_bytes = self._make_caches(pages)
        indices = self.rng.permutation(pages * PAGE_SIZE).astype(np.int32)
        self._check(nope_cache, rope_cache, nope_bytes, rope_bytes, indices)

    def test_single_repeated_index(self):
        """Maximal duplication: the gather-hotspot access pattern."""
        pages = 4
        nope_cache, rope_cache, nope_bytes, rope_bytes = self._make_caches(pages)
        indices = np.full(512, 77, np.int32)
        self._check(nope_cache, rope_cache, nope_bytes, rope_bytes, indices)

    def test_dcp_mode_skip_and_clamped_negative_indices(self):
        """DCP mode skips whole padding windows and clamps stray SKIP_INDEX."""
        pages = 4
        nope_cache, rope_cache, nope_bytes, rope_bytes = self._make_caches(pages)
        # num_row_subchunks=16 -> row_chunk_size=256 (16 lanes * 16 subchunks).
        # Window 0 has valid indices in [0, 128) and SKIP_INDEX in [128, 256);
        # Window 1 is a whole SKIP_INDEX window.
        indices = self.rng.integers(0, pages * PAGE_SIZE, 512).astype(np.int32)
        indices[128:] = dsa_gather.SKIP_INDEX
        nope_out, rope_out = dsa_gather.dsa_gather(
            nope_cache,
            rope_cache,
            jnp.asarray(indices),
            num_valid_indices=jnp.int32(256),
            num_row_subchunks=16,
            is_dcp_mode=True,
        )
        np.testing.assert_array_equal(
            np.asarray(nope_out)[:128].reshape(128, -1),
            nope_bytes[indices[:128]],
        )
        np.testing.assert_array_equal(
            np.asarray(rope_out)[:128], rope_bytes[indices[:128]]
        )
        # Clamped SKIP_INDEX lanes in the live window safely gather row 0.
        np.testing.assert_array_equal(
            np.asarray(nope_out)[128:256].reshape(128, -1),
            nope_bytes[np.zeros(128, np.int32)],
        )
        np.testing.assert_array_equal(
            np.asarray(rope_out)[128:256], rope_bytes[np.zeros(128, np.int32)]
        )


if __name__ == "__main__":
    absltest.main()
