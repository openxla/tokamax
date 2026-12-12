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
"""Base tests for GDN attention."""

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_gdn
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config
from tokamax._src.ops.causal_conv1d_gated_delta_rule import reference
from tokamax._src.ops.causal_conv1d_gated_delta_rule import test_base
from tokamax._src.ops.causal_conv1d_gated_delta_rule import wrapper


def _fused_conv1d_gdn_tuple(*, conv_state, recurrent_state, **kwargs):
  return wrapper.fused_conv1d_gdn(
      states=(conv_state, recurrent_state),
      **kwargs,
  )


class GDNAttentionTest(test_base.CausalConv1dGatedDeltaRuleTestBase):

  def __init__(self, *args):
    # `wrapper.fused_conv1d_gdn` disables buffer donation.
    super().__init__(*args, gdn_fn=_fused_conv1d_gdn_tuple)


class GDNSecurityTest(test_base.CausalConv1dGatedDeltaRuleSecurityTestBase):

  def __init__(self, *args):
    super().__init__(*args, gdn_fn=_fused_conv1d_gdn_tuple)


class GDNReferenceL2NormTest(parameterized.TestCase):
  """Tests for the GDN l2norm helpers.

  These are implementation-independent, so they live here rather than in the
  shared suite in `test_base.py`.
  """

  def setUp(self):
    super().setUp()
    test_base.skip_if_unsupported(self)

  @parameterized.named_parameters(
      dict(testcase_name="chunked", l2norm_fn=reference.l2norm_chunked),
      dict(testcase_name="ref", l2norm_fn=reference.l2_normalize_ref),
      dict(testcase_name="compute_gdn", l2norm_fn=compute_gdn.l2_norm),
  )
  def test_l2norm_fp32_internal_more_precise_than_bf16(self, l2norm_fn):
    """The l2norm helper must accumulate in fp32 even for bf16 input."""
    rng = jax.random.key(13)
    x_f32 = jax.random.normal(rng, (32, 256)) * 5.0
    x_bf16 = x_f32.astype(jnp.bfloat16)

    x_fp64 = x_bf16.astype(jnp.float64)
    sq_sum_fp64 = (x_fp64 * x_fp64).sum(axis=-1, keepdims=True)
    ref = (x_fp64 / jnp.sqrt(sq_sum_fp64 + 1e-6)).astype(jnp.float32)

    if l2norm_fn is reference.l2norm_chunked:
      test_out = l2norm_fn(x_bf16, dim=-1, eps=1e-6)
    else:
      test_out = l2norm_fn(x_bf16, eps=1e-6)
    bf16_only = x_bf16 * jax.lax.rsqrt(
        (x_bf16 * x_bf16).sum(axis=-1, keepdims=True)
        + jnp.array(1e-6, dtype=jnp.bfloat16)
    )

    test_err = float(jnp.max(jnp.abs(test_out.astype(jnp.float32) - ref)))
    bf16_err = float(jnp.max(jnp.abs(bf16_only.astype(jnp.float32) - ref)))

    self.assertLess(
        test_err,
        bf16_err / 2.0,
        f"fp32 l2norm err {test_err:.4g} is not at "
        f"least 2× tighter than bf16 err {bf16_err:.4g}",
    )

  @parameterized.named_parameters(
      dict(testcase_name="chunked", l2norm_fn=reference.l2norm_chunked),
      dict(testcase_name="ref", l2norm_fn=reference.l2_normalize_ref),
      dict(testcase_name="compute_gdn", l2norm_fn=compute_gdn.l2_norm),
  )
  def test_l2norm_returns_input_dtype(self, l2norm_fn):
    """The l2norm helpers must return the input dtype unchanged."""
    x = jax.random.normal(jax.random.key(17), (4, 128)).astype(jnp.bfloat16)
    if l2norm_fn is reference.l2norm_chunked:
      out = l2norm_fn(x, dim=-1)
    else:
      out = l2norm_fn(x)
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_recurrent_step_fp32_internal_more_precise_than_bf16(self):
    """Recurrent step contractions must use fp32 precision rather than bf16."""
    k0, k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(29), 6)
    shape_qk = (2, 4, 1, 128)
    shape_v = (2, 4, 1, 128)
    shape_bg = (2, 4, 1)
    shape_state = (2, 4, 128, 128)

    q = jax.random.normal(k0, shape_qk, dtype=jnp.float32)
    k = jax.random.normal(k1, shape_qk, dtype=jnp.float32)
    v = jax.random.normal(k2, shape_v, dtype=jnp.float32)
    g = -jnp.abs(jax.random.normal(k3, shape_bg, dtype=jnp.float32)) * 0.1
    beta = jax.nn.sigmoid(jax.random.normal(k4, shape_bg, dtype=jnp.float32))
    state = jax.random.normal(k5, shape_state, dtype=jnp.float32)

    test_out, test_state = reference._recurrent_gated_delta_rule_step(
        q, k, v, g, beta, state=state
    )

    with jax.enable_x64():
      q64 = q.astype(jnp.float64)[:, :, 0] * (128**-0.5)
      k64 = k.astype(jnp.float64)[:, :, 0]
      v64 = v.astype(jnp.float64)[:, :, 0]
      g64 = g.astype(jnp.float64)[:, :, 0]
      beta64 = beta.astype(jnp.float64)[:, :, 0]
      s64 = state.astype(jnp.float64)
      k_state64 = jnp.einsum(
          "bhd, bhdm -> bhm", k64, s64, precision=jax.lax.Precision.HIGHEST
      )
      v_new64 = beta64[..., None] * (v64 - jnp.exp(g64)[..., None] * k_state64)
      q_state64 = jnp.einsum(
          "bhd, bhdm -> bhm", q64, s64, precision=jax.lax.Precision.HIGHEST
      )
      q_k64 = jnp.sum(q64 * k64, axis=-1, keepdims=True)
      ref_out = (jnp.exp(g64)[..., None] * q_state64 + q_k64 * v_new64)[
          :, :, None, :
      ].astype(jnp.float32)
      ref_state = (
          s64 * jnp.exp(g64)[..., None, None]
          + jnp.einsum(
              "bhd, bhm -> bhdm",
              k64,
              v_new64,
              precision=jax.lax.Precision.HIGHEST,
          )
      ).astype(jnp.float32)

    q_bf16 = (q[:, :, 0] * (128**-0.5)).astype(jnp.bfloat16)
    k_bf16 = k[:, :, 0].astype(jnp.bfloat16)
    s_bf16 = state.astype(jnp.bfloat16)
    k_state_bf16 = jnp.einsum(
        "bhd, bhdm -> bhm",
        k_bf16,
        s_bf16,
        preferred_element_type=jnp.float32,
    )
    v_new_bf16 = beta[:, :, 0, None] * (
        v[:, :, 0] - jnp.exp(g[:, :, 0])[..., None] * k_state_bf16
    )
    q_state_bf16 = jnp.einsum(
        "bhd, bhdm -> bhm",
        q_bf16,
        s_bf16,
        preferred_element_type=jnp.float32,
    )
    q_k_bf16 = jnp.sum(
        (q[:, :, 0] * (128**-0.5)) * k[:, :, 0], axis=-1, keepdims=True
    )
    bf16_out = (
        jnp.exp(g[:, :, 0])[..., None] * q_state_bf16 + q_k_bf16 * v_new_bf16
    )[:, :, None, :]

    test_out_err = float(jnp.max(jnp.abs(test_out - ref_out)))
    bf16_out_err = float(jnp.max(jnp.abs(bf16_out - ref_out)))
    test_state_err = float(jnp.max(jnp.abs(test_state - ref_state)))

    self.assertLess(
        test_out_err,
        bf16_out_err / 10.0,
        f"fp32 recurrent step out err {test_out_err:.4g} is not at "
        f"least 10× tighter than bf16 MXU err {bf16_out_err:.4g}",
    )
    self.assertLess(test_state_err, 1e-4)

  @parameterized.named_parameters(
      dict(testcase_name="ratio_1", n_kq=2, n_v=2, valid_len=16),
      dict(testcase_name="ratio_2", n_kq=2, n_v=4, valid_len=16),
      dict(testcase_name="ratio_4", n_kq=2, n_v=8, valid_len=16),
      dict(testcase_name="even_v_per_kq_paired", n_kq=2, n_v=16, valid_len=16),
      dict(testcase_name="odd_v_per_kq_unpaired", n_kq=2, n_v=6, valid_len=16),
      dict(
          testcase_name="partial_chunk_zero_trailing_beta",
          n_kq=2,
          n_v=16,
          valid_len=11,
      ),
  )
  def test_chunked_gdn_per_seq_shared_kq_heads_matches_recurrent_ref(
      self, n_kq: int, n_v: int, valid_len: int
  ):
    chunk, d = 16, 128
    k0, k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(41), 6)
    q_norm = compute_gdn.l2_norm(jax.random.normal(k0, (n_kq, chunk, d)))
    q = q_norm * d**-0.5
    k = compute_gdn.l2_norm(jax.random.normal(k1, (n_kq, chunk, d)))
    v = jax.random.normal(k2, (n_v, chunk, d))
    gating_log = -jnp.abs(jax.random.normal(k3, (1, chunk, n_v))) * 0.1
    beta = jax.nn.sigmoid(jax.random.normal(k4, (1, chunk, n_v)))
    if valid_len < chunk:
      valid_mask = (jnp.arange(chunk) < valid_len)[None, :, None]
      gating_log = jnp.where(valid_mask, gating_log, 0.0)
      beta = jnp.where(valid_mask, beta, 0.0)
    state_prev = jax.random.normal(k5, (n_v, d, d))
    f32 = jnp.dtype(jnp.float32)
    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(f32, f32, f32, f32, f32),
        batch_size=chunk,
        dim_size=(2 * n_kq + n_v) * d,
        kernel_size=4,
        tile_size=chunk,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d,
        v_head_dim=d,
    )

    with jax.default_matmul_precision("float32"):
      out, state = compute_gdn.chunked_gdn_per_seq(
          q, k, v, gating_log, beta, state_prev, cfg
      )
      v_per_kq = n_v // n_kq
      q_rep = jnp.repeat(q_norm, v_per_kq, axis=0)
      k_rep = jnp.repeat(k, v_per_kq, axis=0)
      ref_state = state_prev[None]
      ref_outs = []
      for t in range(chunk):
        step_out, ref_state = reference._recurrent_gated_delta_rule_step(
            q_rep[None, :, t : t + 1, :],
            k_rep[None, :, t : t + 1, :],
            v[None, :, t : t + 1, :],
            gating_log[:, t : t + 1, :].swapaxes(1, 2),
            beta[:, t : t + 1, :].swapaxes(1, 2),
            ref_state,
        )
        ref_outs.append(step_out[0, :, 0, :])
      ref_out = jnp.stack(ref_outs, axis=0)

    self.assertLess(float(jnp.max(jnp.abs(out - ref_out.swapaxes(0, 1)))), 1e-4)
    self.assertLess(float(jnp.max(jnp.abs(state - ref_state[0]))), 1e-4)

  @parameterized.named_parameters(
      dict(testcase_name="kq8_v64", n_kq=8, n_v=64),
      dict(testcase_name="kq1_v2", n_kq=1, n_v=2),
  )
  def test_pack_unpack_v_head_pairs_roundtrip(self, n_kq: int, n_v: int):
    """Packing pairs sibling V heads per KQ group and unpacks bit-exactly."""
    d_k, d_v = 128, 128
    v_per_kq = n_v // n_kq
    half_v = v_per_kq // 2
    x = jax.random.normal(jax.random.key(53), (n_v, d_k, d_v))
    packed = compute_gdn._pack_v_head_pairs(x, v_per_kq)
    self.assertEqual(packed.shape, (n_v // 2, d_k, 2 * d_v))
    for group_idx in range(n_kq):
      for j in range(half_v):
        pair_idx = group_idx * half_v + j
        self.assertTrue(
            bool(
                jnp.array_equal(
                    packed[pair_idx, :, :d_v], x[group_idx * v_per_kq + j]
                )
            )
        )
        self.assertTrue(
            bool(
                jnp.array_equal(
                    packed[pair_idx, :, d_v:],
                    x[group_idx * v_per_kq + half_v + j],
                )
            )
        )
    unpacked = compute_gdn._unpack_v_head_pairs(packed, v_per_kq)
    self.assertEqual(unpacked.shape, x.shape)
    self.assertEqual(float(jnp.max(jnp.abs(unpacked - x))), 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="even_d128_mxu256_paired",
          n_kq=2,
          n_v=16,
          d_v=128,
          mxu_cols=256,
          expect_paired=True,
      ),
      dict(
          testcase_name="odd_v_per_kq_unpaired",
          n_kq=2,
          n_v=6,
          d_v=128,
          mxu_cols=256,
          expect_paired=False,
      ),
      dict(
          testcase_name="unaligned_d64_unpaired",
          n_kq=2,
          n_v=4,
          d_v=64,
          mxu_cols=256,
          expect_paired=False,
      ),
      dict(
          testcase_name="wide_d256_mxu256_unpaired",
          n_kq=2,
          n_v=4,
          d_v=256,
          mxu_cols=256,
          expect_paired=False,
      ),
      dict(
          testcase_name="narrow_mxu128_unpaired",
          n_kq=2,
          n_v=16,
          d_v=128,
          mxu_cols=128,
          expect_paired=False,
      ),
  )
  def test_dot_kq_with_v_heads_pairing_gate_and_jaxpr_shape(
      self,
      n_kq: int,
      n_v: int,
      d_v: int,
      mxu_cols: int,
      expect_paired: bool,
  ):
    """`pair_v_heads` controls traced dot RHS width and preserves exact math."""
    chunk, d_k = 16, 128
    f32 = jnp.dtype(jnp.float32)
    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(f32, f32, f32, f32, f32),
        batch_size=chunk,
        dim_size=(2 * n_kq) * d_k + n_v * d_v,
        kernel_size=4,
        tile_size=chunk,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
    )
    fake_info = types.SimpleNamespace(num_lanes=128, mxu_column_size=mxu_cols)
    with mock.patch.object(
        config.pltpu, "get_tpu_info", return_value=fake_info
    ):
      paired = cfg.pair_v_heads
    self.assertEqual(paired, expect_paired)

    k0, k1 = jax.random.split(jax.random.key(71), 2)
    kq_op = jax.random.normal(k0, (n_kq, 2 * chunk, d_k))
    state_prev = jax.random.normal(k1, (n_v, d_k, d_v))
    dim_nums = (((2,), (1,)), ((0,), (0,)))

    def fn(lhs, rhs):
      return compute_gdn._dot_kq_with_v_heads(
          lhs, rhs, dim_nums, pair_v_heads=paired
      )

    jaxpr = jax.make_jaxpr(fn)(kq_op, state_prev)
    dot_eqns = [
        eqn for eqn in jaxpr.eqns if eqn.primitive.name == "dot_general"
    ]
    self.assertLen(dot_eqns, 1)
    expected_rhs_shape = (
        (n_v // 2, d_k, 2 * d_v) if expect_paired else (n_v, d_k, d_v)
    )
    rhs_aval = dot_eqns[0].invars[1].aval
    self.assertIsInstance(rhs_aval, jax.core.ShapedArray)
    self.assertEqual(rhs_aval.shape, expected_rhs_shape)

    with jax.default_matmul_precision("float32"):
      actual = fn(kq_op, state_prev)
      ref = jax.lax.dot(
          jnp.repeat(kq_op, n_v // n_kq, axis=0),
          state_prev,
          dimension_numbers=dim_nums,
          preferred_element_type=jnp.float32,
      )
    self.assertLess(float(jnp.max(jnp.abs(actual - ref))), 1e-4)


class GDNReferencePaddingTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_only",
          lengths=[1, 1],
          num_decodes=2,
          padding_slots=[3, 4],
      ),
      dict(
          testcase_name="prefill",
          lengths=[3, 2],
          num_decodes=0,
          padding_slots=[3, 4],
      ),
      dict(
          testcase_name="prefill_with_padding_on_null_block",
          lengths=[3, 2],
          num_decodes=0,
          padding_slots=[0, 0],
      ),
  )
  def test_padding_sequences_keep_their_state(
      self, lengths, num_decodes, padding_slots
  ):
    n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 8, 8, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    num_seqs = len(lengths)
    num_tokens = sum(lengths)
    # Slot 0 is the null block; slots 1 and 2 belong to the real sequences.
    num_blocks = 5
    keys = iter(jax.random.split(jax.random.key(0), 9))
    normal = lambda *shape: jax.random.normal(next(keys), shape)
    conv_state = normal(num_blocks, kernel_size - 1, dim)
    recurrent_state = normal(num_blocks, n_v, d_k, d_v)

    (new_conv_state, new_recurrent_state), _ = (
        reference.run_jax_gdn_attention_local_ref(
            qkv=normal(num_tokens, dim),
            b=normal(num_tokens, n_v),
            a=normal(num_tokens, n_v),
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            conv_weight=normal(dim, 1, kernel_size),
            conv_bias=normal(dim),
            a_log=normal(n_v),
            dt_bias=normal(n_v),
            # Two padding sequences follow the real ones.
            query_start_loc=jnp.cumsum(jnp.array([0] + lengths + [0, 0])),
            state_indices=jnp.array([1, 2] + padding_slots),
            distribution=jnp.array([num_decodes, num_seqs, num_seqs]),
            # No prior context, so the real sequences start from zero state.
            seq_lens=jnp.array(lengths + [0, 0]),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
    )

    untouched = np.array([0, 3, 4])
    np.testing.assert_array_equal(
        new_recurrent_state[untouched], recurrent_state[untouched]
    )
    np.testing.assert_array_equal(
        new_conv_state[untouched], conv_state[untouched]
    )
    self.assertFalse(np.array_equal(new_recurrent_state[1], recurrent_state[1]))


if __name__ == "__main__":
  absltest.main()
