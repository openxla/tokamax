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
"""Direct unit tests for array-only QSA group union TPU VREG primitives."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_primitives as prim
from tokamax._src.ops.experimental.qsa.group_union import spec

jax.config.parse_flags_with_absl()


def _is_tpu() -> bool:
  return jax.default_backend() == "tpu"


def _make_mxu_constants() -> tuple[jax.Array, jax.Array]:
  triu_exc = (
      lax.broadcasted_iota(jnp.int32, (128, 128), 0)
      < lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  ).astype(jnp.bfloat16)
  return triu_exc, jnp.ones((128, 128), jnp.bfloat16)


def _run_batch_op(
    raw: np.ndarray, fn, *, eager_on_cpu: bool = False
) -> np.ndarray:
  num_groups, num_r = raw.shape[:2]
  if eager_on_cpu and not _is_tpu():
    batch = [
        [jnp.asarray(raw[g, r]) for r in range(num_r)]
        for g in range(num_groups)
    ]
    return np.asarray([[np.asarray(v) for v in grp] for grp in fn(batch)])

  def _kernel(in_ref, out_ref):
    out = fn([[in_ref[g, r] for r in range(num_r)] for g in range(num_groups)])
    for g in range(num_groups):
      for r in range(num_r):
        out_ref[g, r] = out[g][r]

  return np.asarray(
      pl.pallas_call(
          _kernel,
          out_shape=jax.ShapeDtypeStruct(raw.shape, jnp.int32),
          interpret=(not _is_tpu()),
      )(jnp.asarray(raw))
  )


def _make_sorted_key_groups(
    rng: np.random.Generator, num_groups: int, num_r: int, group_size: int
) -> tuple[np.ndarray, list[list[int]]]:
  """Builds sorted packed-key groups with runs up to `group_size`."""
  num_elems = num_r * 1024
  sentinel = spec.GroupUnionSpec.SENTINEL_KEY
  arr = np.full((num_groups, num_r, 8, 128), sentinel, np.int32)
  all_pairs: list[list[int]] = []
  for g in range(num_groups):
    pairs: list[int] = []
    blk = 0
    while len(pairs) < num_elems:
      remaining = num_elems - len(pairs)
      target = (
          group_size if blk % 7 == 0 else int(rng.integers(1, group_size + 1))
      )
      for q in rng.choice(
          group_size, size=min(target, remaining), replace=False
      ):
        pairs.append((blk << 5) | int(q))
      blk += 1
    if g == 1:
      pairs = pairs[: num_elems - 5] + [sentinel] * 5
    pairs.sort()
    all_pairs.append(pairs)
    arr[g] = np.array(pairs, dtype=np.int32).reshape(num_r, 8, 128)
  return arr, all_pairs


def _expected_block_masks(pairs: list[int]) -> dict[int, int]:
  sentinel = spec.GroupUnionSpec.SENTINEL_KEY
  masks: dict[int, int] = {}
  for key in pairs:
    if key != sentinel:
      blk = key >> 5
      masks[blk] = masks.get(blk, 0) | (1 << (key & 31))
  return masks


def _make_compaction_inputs(
    rng: np.random.Generator,
    num_groups: int,
    num_r: int,
    packed: bool,
    density: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Builds random compaction keep masks, blocks, bitmasks, and control VREGs."""
  num_elems = num_r * 1024
  keep = rng.random((num_groups, num_elems)) < density
  blocks = rng.integers(1, 50000, (num_groups, num_elems), dtype=np.int32)
  masks = rng.integers(
      1, (1 << 16) if packed else (1 << 31), (num_groups, num_elems), np.int32
  )
  if not packed:
    masks[:, ::5] |= np.int32(-1 << 31)
  ctrl_np = np.zeros((num_groups, num_r, 8, 128), dtype=np.int32)
  mask_np = np.zeros((num_groups, num_r, 8, 128), dtype=np.int32)
  for g in range(num_groups):
    ranks = np.cumsum(keep[g], dtype=np.int32) - 1
    dists = np.where(keep[g], np.arange(num_elems, dtype=np.int32) - ranks, 0)
    if packed:
      ctrl_np[g] = (
          np.where(keep[g], (masks[g] << 16) | dists, 0)
          .astype(np.int32)
          .reshape(num_r, 8, 128)
      )
    else:
      ctrl_np[g] = dists.reshape(num_r, 8, 128)
      mask_np[g] = (
          np.where(keep[g], masks[g], 0).astype(np.int32).reshape(num_r, 8, 128)
      )
  return keep, blocks, masks, ctrl_np, mask_np


def _run_compact_batch(
    blocks: np.ndarray,
    ctrl_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    out_tiles: int,
    packed: bool,
) -> tuple[jax.Array, jax.Array]:
  """Runs `compact_batch` inside `pl.pallas_call` and unpacks output masks."""
  num_groups, num_r = ctrl_np.shape[:2]
  kept_tiles = min(num_r, out_tiles)

  def _kernel(b_ref, c_ref, m_ref, out_b_ref, out_m_ref):
    b_batch = [[b_ref[g, r] for r in range(num_r)] for g in range(num_groups)]
    c_batch = [[c_ref[g, r] for r in range(num_r)] for g in range(num_groups)]
    m_batch = (
        None
        if packed
        else [[m_ref[g, r] for r in range(num_r)] for g in range(num_groups)]
    )
    out_b, out_c, out_m = prim.compact_batch(
        b_batch, c_batch, m_batch, num_out_tiles=out_tiles
    )
    for g in range(num_groups):
      for r in range(kept_tiles):
        out_b_ref[g, r] = out_b[g][r]
        if packed:
          out_m_ref[g, r] = lax.shift_right_logical(out_c[g][r], jnp.int32(16))
        else:
          assert out_m is not None
          out_m_ref[g, r] = out_m[g][r]

  out_spec = jax.ShapeDtypeStruct((num_groups, kept_tiles, 8, 128), jnp.int32)
  return pl.pallas_call(
      _kernel, out_shape=(out_spec, out_spec), interpret=(not _is_tpu())
  )(
      jnp.asarray(blocks.reshape(num_groups, num_r, 8, 128)),
      jnp.asarray(ctrl_np),
      jnp.asarray(mask_np),
  )


class PallasTcPrimitivesTest(parameterized.TestCase):
  """Direct unit tests of VREG primitives across all `R <= 16`."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() == "gpu":
      self.skipTest("Pallas Mosaic TPU kernels are not supported on GPU.")

  @parameterized.parameters(1, 2, 4, 8, 16)
  def test_sort_packed_batch_matches_numpy(self, num_r: int):
    rng = np.random.default_rng(100 + num_r)
    num_groups = 2 if num_r == 16 else 3
    raw = rng.integers(0, 1 << 20, (num_groups, num_r, 8, 128), dtype=np.int32)
    raw[:, :, ::3, ::7] = spec.GroupUnionSpec.SENTINEL_KEY
    # CPU interpret over tp_sort_16k_tile compiles slowly; run eager on CPU.
    got = _run_batch_op(raw, prim.sort_packed_batch, eager_on_cpu=True)
    for g in range(num_groups):
      np.testing.assert_array_equal(
          got[g].reshape(-1), np.sort(raw[g].reshape(-1))
      )

  @parameterized.parameters(
      (1, 1),
      (1, 3),
      (2, 3),
      (4, 5),
      (8, 3),
      (16, 2),
  )
  def test_exclusive_cumsum_mxu_batch_matches_numpy(
      self, num_r: int, num_groups: int
  ):
    rng = np.random.default_rng(200 + num_r * 17 + num_groups)
    flags_np = rng.integers(0, 2, (num_groups, num_r, 8, 128), dtype=np.int32)
    triu_exc, ones = _make_mxu_constants()

    def _kernel(flags_ref, triu_ref, ones_ref, exc_ref, tot_ref):
      flags_batch = [
          [flags_ref[g, r] != 0 for r in range(num_r)]
          for g in range(num_groups)
      ]
      exc_batch, totals = prim.exclusive_cumsum_mxu_batch(
          flags_batch,
          triu_ref[...],
          ones_ref[...],
      )
      for g in range(num_groups):
        for r, reg_val in enumerate(exc_batch[g]):
          exc_ref[g, r] = reg_val
        tot_ref[g] = totals[g]

    exc_out, total_out = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_groups, num_r, 8, 128), jnp.int32),
            jax.ShapeDtypeStruct((num_groups, 8, 128), jnp.int32),
        ),
        interpret=(not _is_tpu()),
    )(jnp.asarray(flags_np), triu_exc, ones)

    for g in range(num_groups):
      flat = flags_np[g].reshape(-1)
      np.testing.assert_array_equal(
          np.asarray(exc_out[g]).reshape(-1),
          np.cumsum(flat, dtype=np.int32) - flat,
      )
      np.testing.assert_array_equal(
          np.asarray(total_out[g]),
          np.full((8, 128), int(flat.sum()), np.int32),
      )

  @parameterized.named_parameters(
      ("r1_shift1", 1, 1),
      ("r2_shift16", 2, 16),
      ("r4_shift128", 4, 128),
      ("r4_shift512", 4, 512),
      ("r4_shift1024", 4, 1024),
      ("r4_shift2048", 4, 2048),
  )
  def test_shift_left_and_right_match_numpy(self, num_r: int, shift: int):
    rng = np.random.default_rng(300 + num_r + shift)
    raw = rng.integers(0, 10000, (2, num_r, 8, 128), dtype=np.int32)
    got_left = _run_batch_op(
        raw, lambda b: prim.shift_left_batch(b, shift, fill=-7)
    )
    for g in range(2):
      flat = raw[g].reshape(-1)
      expected = np.concatenate([flat[shift:], np.full((shift,), -7, np.int32)])
      np.testing.assert_array_equal(got_left[g].reshape(-1), expected)

    if shift < 128:
      got_right = _run_batch_op(
          raw, lambda b: prim.shift_right_batch(b, shift, fill=-9)
      )
      for g in range(2):
        flat = raw[g].reshape(-1)
        expected = np.concatenate(
            [np.full((shift,), -9, np.int32), flat[:-shift]]
        )
        np.testing.assert_array_equal(got_right[g].reshape(-1), expected)

  @parameterized.parameters((1, 1), (1, 16), (2, 32))
  def test_unpack_and_merge_bits_matches_numpy(
      self, num_r: int, group_size: int
  ):
    rng = np.random.default_rng(500 + num_r + group_size)
    num_groups = 2
    arr, all_pairs = _make_sorted_key_groups(rng, num_groups, num_r, group_size)

    def _kernel(keys_ref, run_end_ref, blks_ref, bits_ref):
      valid, blks, bits, nxt = prim.unpack_and_merge_bits(
          [[keys_ref[g, r] for r in range(num_r)] for g in range(num_groups)],
          group_size,
      )
      for g in range(num_groups):
        for r in range(num_r):
          run_end_ref[g, r] = (valid[g][r] & (blks[g][r] != nxt[g][r])).astype(
              jnp.int32
          )
          blks_ref[g, r] = blks[g][r]
          bits_ref[g, r] = bits[g][r]

    out_spec = jax.ShapeDtypeStruct((num_groups, num_r, 8, 128), jnp.int32)
    run_ends, got_blks, got_bits = pl.pallas_call(
        _kernel,
        out_shape=(out_spec, out_spec, out_spec),
        interpret=(not _is_tpu()),
    )(jnp.asarray(arr))

    for g in range(num_groups):
      flat_re = np.asarray(run_ends[g]).reshape(-1) != 0
      got_masks = {
          int(b): int(m) & 0xFFFFFFFF
          for b, m in zip(
              np.asarray(got_blks[g]).reshape(-1)[flat_re],
              np.asarray(got_bits[g]).reshape(-1)[flat_re],
              strict=True,
          )
      }
      self.assertEqual(
          got_masks, _expected_block_masks(all_pairs[g]), msg=f"group={g}"
      )

  @parameterized.named_parameters(
      ("packed_r1_full", 1, True, 1, 0.2),
      ("packed_r1_all_false", 1, True, 1, 0.0),
      ("packed_r1_all_true", 1, True, 1, 1.0),
      ("packed_r4_trunc_overflow", 4, True, 2, 0.75),
      ("packed_r16_trunc_overflow", 16, True, 4, 0.4),
      ("three_stream_r2", 2, False, 2, 0.2),
      ("three_stream_r16_trunc_overflow", 16, False, 4, 0.4),
  )
  def test_compact_batch_matches_numpy(
      self, num_r: int, packed: bool, out_tiles: int, density: float
  ):
    rng = np.random.default_rng(400 + num_r + int(packed) + int(density * 100))
    num_groups, kept_tiles = 2, min(num_r, out_tiles)
    keep, blocks, masks, ctrl_np, mask_np = _make_compaction_inputs(
        rng, num_groups, num_r, packed, density
    )

    got_b, got_m = _run_compact_batch(
        blocks, ctrl_np, mask_np, out_tiles=out_tiles, packed=packed
    )

    out_elems = kept_tiles * 1024
    for g in range(num_groups):
      kept_b, kept_m = blocks[g, keep[g]], masks[g, keep[g]]
      if out_tiles < num_r and density > 0.3:
        self.assertGreater(len(kept_b), out_elems)
      n_check = min(len(kept_b), out_elems)
      got_m_flat = np.asarray(got_m[g]).reshape(-1)
      np.testing.assert_array_equal(
          np.asarray(got_b[g]).reshape(-1)[:n_check], kept_b[:n_check]
      )
      np.testing.assert_array_equal(got_m_flat[:n_check], kept_m[:n_check])
      np.testing.assert_array_equal(got_m_flat[n_check:], 0)

  @parameterized.parameters(
      (0, 16, 4, 8),
      (0, 32, 4, 32),
      (25, 16, 4, 8),
      (34, 4, 4, 4),
      (100, 32, 4, 32),
      (101, 32, 4, 32),
      (10, 5, 1, 4),
      (20, 6, 3, 5),
      (100, 0, 4, 8),
      (spec.GroupUnionSpec.SENTINEL_KEY - 16, 16, 4, 1 << 30),
  )
  def test_closed_form_span_mask_matches_brute_force(
      self, first_pos: int, q_len: int, compress_ratio: int, topk: int
  ):
    max_span = spec.GroupUnionSpec.max_span_for(max(q_len, 1), compress_ratio)
    first_block = first_pos // compress_ratio
    for span_slot in range(max_span):
      got = int(
          prim.closed_form_span_mask(
              jnp.int32(first_pos),
              jnp.int32(q_len),
              span_slot,
              compress_ratio=compress_ratio,
              topk=topk,
          )
      )
      expected = 0
      span_block = first_block + span_slot
      for t in range(q_len):
        length = first_pos + t + 1
        complete = length // compress_ratio
        if (length % compress_ratio != 0 and complete == span_block) or (
            complete <= topk and span_block < complete
        ):
          expected |= 1 << t
      self.assertEqual(
          got & 0xFFFFFFFF,
          expected & 0xFFFFFFFF,
          msg=f"first_pos={first_pos}, q_len={q_len}, slot={span_slot}",
      )

  @parameterized.parameters(
      (4, {0: 0x0B, 1: 0x05}),
      (16, {0: 0x00FF, 1: 0xCAFE, 4: 0xFF01}),
      (32, {0: 0x000000FF, 1: 0x9ABCDEF1, 8: 0xFF00AA55}),
  )
  def test_extract_span_masks_mxu_combines_sparse_and_closed_form(
      self, group_size: int, slot_sparse_bits: dict[int, int]
  ):
    _, ones = _make_mxu_constants()
    first_pos, first_block = 1002, 250  # block 250, offset 2
    max_span = spec.GroupUnionSpec.max_span_for(group_size, 4)
    sorted_blks = np.full((2, 8, 128), -1, dtype=np.int32)
    merged_bits = np.zeros((2, 8, 128), dtype=np.int32)
    is_span_last = np.zeros((2, 8, 128), dtype=np.int32)
    for idx, (slot, bits) in enumerate(slot_sparse_bits.items()):
      reg, sub, lane = idx % 2, (idx * 3 + 1) % 8, (idx * 37 + 19) % 128
      sorted_blks[reg, sub, lane] = first_block + slot
      merged_bits[reg, sub, lane] = np.uint32(bits).view(np.int32)
      is_span_last[reg, sub, lane] = 1
      # Non-run-end noise on the same span block must be filtered out.
      noise_lane = (lane + 1) % 128
      sorted_blks[reg, sub, noise_lane] = first_block + slot
      merged_bits[reg, sub, noise_lane] = np.uint32(0xFFFFFFFF).view(np.int32)

    meta = jnp.array([first_pos, group_size, first_block], dtype=jnp.int32)

    def _kernel(meta_ref, blks_ref, bits_ref, flag_ref, ones_ref, out_ref):
      masks = prim.extract_span_masks_mxu(
          [blks_ref[0], blks_ref[1]],
          [bits_ref[0], bits_ref[1]],
          [flag_ref[0] != 0, flag_ref[1] != 0],
          meta_ref[0],
          meta_ref[1],
          meta_ref[2],
          ones_ref[...],
          group_size=group_size,
          topk=64,
          compress_ratio=4,
          max_span=max_span,
      )
      for slot in range(max_span):
        out_ref[slot] = masks[slot]

    got_vregs = np.asarray(
        pl.pallas_call(
            _kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1),
            out_shape=jax.ShapeDtypeStruct((max_span, 8, 128), jnp.int32),
            interpret=(not _is_tpu()),
        )(
            meta,
            jnp.asarray(sorted_blks),
            jnp.asarray(merged_bits),
            jnp.asarray(is_span_last),
            ones,
        )
    )
    for slot in range(max_span):
      det = int(
          prim.closed_form_span_mask(
              jnp.int32(first_pos),
              jnp.int32(group_size),
              slot,
              compress_ratio=4,
              topk=64,
          )
      )
      expected = np.uint32(
          (det | slot_sparse_bits.get(slot, 0)) & 0xFFFFFFFF
      ).view(np.int32)
      np.testing.assert_array_equal(
          got_vregs[slot],
          np.full((8, 128), expected, dtype=np.int32),
          err_msg=f"group_size={group_size}, slot={slot}",
      )

  def test_pack_and_unpack_keys(self):
    limit = spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT
    sentinel = spec.GroupUnionSpec.SENTINEL_KEY
    blocks = jnp.array([0, 5, 5, limit - 1, 9], dtype=jnp.int32)
    queries = jnp.array([0, 0, 31, 31, 3], dtype=jnp.int32)
    keep = jnp.array([True, True, True, True, False])
    keys = prim.pack_keys(blocks, queries, keep)
    keys_np = np.asarray(keys)
    self.assertEqual(keys_np.dtype, np.int32)
    self.assertTrue(np.all(keys_np[:4] < sentinel))
    self.assertTrue(np.all(keys_np[:3] < keys_np[1:4]))
    self.assertEqual(int(keys_np[4]), sentinel)

    is_valid, out_blocks, out_bits = prim.unpack_keys(keys)
    np.testing.assert_array_equal(
        np.asarray(is_valid),
        np.array([True, True, True, True, False], dtype=np.bool_),
        strict=True,
    )
    np.testing.assert_array_equal(
        np.asarray(out_blocks),
        np.array([0, 5, 5, limit - 1, -1], dtype=np.int32),
        strict=True,
    )
    sign_bit = np.int32(-1 << 31)
    np.testing.assert_array_equal(
        np.asarray(out_bits),
        np.array([1, 1, sign_bit, sign_bit, 0], dtype=np.int32),
        strict=True,
    )

  def test_closed_form_span_mask_validation_errors(self):
    with self.assertRaisesRegex(ValueError, "span_slot >= 0"):
      prim.closed_form_span_mask(
          jnp.int32(0), jnp.int32(4), -1, compress_ratio=4, topk=8
      )
    with self.assertRaisesRegex(ValueError, "compress_ratio"):
      prim.closed_form_span_mask(
          jnp.int32(0),
          jnp.int32(4),
          1,
          compress_ratio=spec.GroupUnionSpec.SENTINEL_KEY // 2 + 1,
          topk=8,
      )


if __name__ == "__main__":
  absltest.main()
