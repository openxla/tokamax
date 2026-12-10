# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Multi-device context parallelism tests for experimental RWKV-7."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu


def _make_inputs(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    key_dim: int,
    val_dim: int,
):
  k0, k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 9)
  q = jax.random.normal(
      k0, (batch_size, seq_len, num_heads, key_dim), jnp.float32
  ) * (key_dim**-0.5)
  k = jax.random.normal(
      k1, (batch_size, seq_len, num_heads, key_dim), jnp.float32
  )
  k = k / jnp.linalg.norm(k, axis=-1, keepdims=True)
  v = jax.random.normal(
      k2, (batch_size, seq_len, num_heads, val_dim), jnp.float32
  )
  alpha = jax.random.normal(
      k3, (batch_size, seq_len, num_heads, key_dim), jnp.float32
  ) * (key_dim**-0.5)
  beta = jax.random.normal(
      k4, (batch_size, seq_len, num_heads, key_dim), jnp.float32
  ) * (key_dim**-0.5)
  gk = -jax.nn.sigmoid(
      jax.random.normal(
          k5, (batch_size, seq_len, num_heads, key_dim), jnp.float32
      )
  )
  grad_out = jax.random.normal(
      k6, (batch_size, seq_len, num_heads, val_dim), jnp.float32
  )
  s0 = (
      jax.random.normal(
          k7, (batch_size, num_heads, key_dim, val_dim), jnp.float32
      )
      * 0.25
  )
  grad_final_state = jax.random.normal(
      k8, (batch_size, num_heads, key_dim, val_dim), jnp.float32
  )
  return q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state


class Rwkv7ContextParallelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() == "gpu":
      self.skipTest("Pallas Mosaic TPU CP tests are not supported on GPU.")
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 JAX devices for cp_size=4 tests.")
    self.mesh = Mesh(np.asarray(jax.devices()[:4]), ("context",))

  @parameterized.named_parameters(
      dict(
          testcase_name="head_cp_xla_unpacked",
          cp_mode="head",
          use_pallas=False,
          packed=False,
          num_heads=4,
          key_dim=16,
          val_dim=16,
      ),
      dict(
          testcase_name="seq_cp_xla_unpacked",
          cp_mode="seq",
          use_pallas=False,
          packed=False,
          num_heads=4,
          key_dim=16,
          val_dim=16,
      ),
      dict(
          testcase_name="head_cp_pallas_packed",
          cp_mode="head",
          use_pallas=True,
          packed=True,
          num_heads=4,
          key_dim=16,
          val_dim=16,
      ),
      dict(
          testcase_name="seq_cp_pallas_packed",
          cp_mode="seq",
          use_pallas=True,
          packed=True,
          num_heads=4,
          key_dim=16,
          val_dim=16,
      ),
      dict(
          testcase_name="auto_fallback_seq_rectangular",
          cp_mode="auto",
          use_pallas=True,
          packed=True,
          num_heads=2,
          key_dim=16,
          val_dim=32,
      ),
  )
  def test_cp_matches_single_device_fwd_bwd(
      self,
      cp_mode: cp_utils.CpMode,
      use_pallas: bool,
      packed: bool,
      num_heads: int,
      key_dim: int,
      val_dim: int,
  ):
    batch_size, seq_len, chunk_size = 1, 256, 32
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(101),
        batch_size,
        seq_len,
        num_heads,
        key_dim,
        val_dim,
    )
    if packed:
      # Rank 0: [0..63] doc 1 (ending with pad [56..63])
      # Rank 1: [64..127] ALL PADDING (tests multi-rank carry across empty rank)
      # Rank 2: [128..191] continues doc 1 [128..159], then doc 2 [160..191]
      # Rank 3: [192..255] doc 2 [192..219], neg pad [220..223], reused doc 1
      seg = np.zeros((batch_size, seq_len), dtype=np.int32)
      seg[0, 0:56] = 1
      seg[0, 56:128] = 0
      seg[0, 128:160] = 1
      seg[0, 160:220] = 2
      seg[0, 220:224] = -1
      seg[0, 224:256] = 1
      segment_ids = jnp.asarray(seg)
    else:
      segment_ids = None

    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=self.mesh,
        axis_name="context",
        cp_mode=cp_mode,
        cp_residual_checkpoint_name="rwkv7_cp_res",
    )
    if use_pallas:
      op_inst = pallas_mosaic_tpu.PallasMosaicTpuRwkv7(
          precision="highest", bypass_device_check=True
      )
    else:
      op_inst = base.Rwkv7()

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_r, s_r = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=segment_ids,
      )
      return jnp.sum(out_r * grad_out) + jnp.sum(s_r * grad_final_state), (
          out_r,
          s_r,
      )

    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    seq_spec = P(None, "context", None, None)
    rep_spec = P(None, None, None, None)
    seg_spec = P(None, "context") if packed else None

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            rep_spec,
            seg_spec,
        ),
        out_specs=(seq_spec, rep_spec),
        check_vma=False,
    )
    def sharded_op(q_, k_, v_, a_, b_, gk_, s0_, seg_):
      return op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=seg_,
          context_parallel_metadata=cp_meta,
      )

    def cp_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_c, s_c = sharded_op(q_, k_, v_, a_, b_, gk_, s0_, segment_ids)
      return jnp.sum(out_c * grad_out) + jnp.sum(s_c * grad_final_state), (
          out_c,
          s_c,
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        cp_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      np.testing.assert_allclose(
          actual_g, expected_g, rtol=1e-3, atol=1e-3, err_msg=name
      )

  def test_seq_cp_leading_padding_preserves_initial_state(self):
    q, k, v, alpha, beta, gk, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(303), 1, 256, 4, 16, 16
    )
    # Entire rank 0 (tokens 0..63) is padding; rank 1 starts doc 1 and must
    # continue from s0 instead of resetting to zero.
    seg = np.zeros((1, 256), dtype=np.int32)
    seg[0, 64:192] = 1
    seg[0, 192:256] = 2
    segment_ids = jnp.asarray(seg)

    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=self.mesh, axis_name="context", cp_mode="seq"
    )
    op_inst = base.Rwkv7()

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_r, s_r = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=32,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=segment_ids,
      )
      return jnp.sum(out_r * grad_out) + jnp.sum(s_r * grad_final_state), (
          out_r,
          s_r,
      )

    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    seq_spec = P(None, "context", None, None)
    seg_spec = P(None, "context")

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            P(),
            seg_spec,
        ),
        out_specs=(seq_spec, P()),
        check_vma=False,
    )
    def sharded_op(q_, k_, v_, a_, b_, gk_, s0_, seg_):
      return op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=32,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          segment_ids=seg_,
          context_parallel_metadata=cp_meta,
      )

    def cp_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_c, s_c = sharded_op(q_, k_, v_, a_, b_, gk_, s0_, segment_ids)
      return jnp.sum(out_c * grad_out) + jnp.sum(s_c * grad_final_state), (
          out_c,
          s_c,
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        cp_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      np.testing.assert_allclose(
          actual_g, expected_g, rtol=1e-3, atol=1e-3, err_msg=name
      )

  @parameterized.parameters(("seq", 64), ("head", 128))
  def test_seq_cp_strong_decay_and_head_cp_short_local_seq(
      self, cp_mode: str, chunk_size: int
  ):
    # Strong decay gk in [-5.0, 0.0] must not overflow to NaN in affine summary.
    q, k, v, alpha, beta, _, grad_out, s0, grad_final_state = _make_inputs(
        jax.random.PRNGKey(404), 1, 256, 4, 16, 16
    )
    gk = jax.random.uniform(
        jax.random.PRNGKey(405), (1, 256, 4, 16), minval=-5.0, maxval=0.0
    )
    op_inst = base.Rwkv7()
    seq_spec = P(None, "context", None, None)
    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=self.mesh, axis_name="context", cp_mode=cp_mode
    )

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            P(),
        ),
        out_specs=(seq_spec, P()),
        check_vma=False,
    )
    def sharded_op(q_, k_, v_, a_, b_, gk_, s0_):
      return op_inst(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          scale=1.0,
          initial_state=s0_,
          output_final_state=True,
          context_parallel_metadata=cp_meta,
      )

    def cp_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_c, s_c = sharded_op(q_, k_, v_, a_, b_, gk_, s0_)
      return jnp.sum(out_c * grad_out) + jnp.sum(s_c * grad_final_state), (
          out_c,
          s_c,
      )

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        cp_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)
    expected_out, expected_s = base.rwkv7_reference(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=1.0,
        initial_state=s0,
        output_final_state=True,
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(actual_out))))
    self.assertTrue(np.all(np.isfinite(np.asarray(actual_s))))
    for g in actual_grads:
      self.assertTrue(np.all(np.isfinite(np.asarray(g))))
    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)

  def test_context_parallel_metadata_validation(self):
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("context",))
    with self.assertRaisesRegex(ValueError, "Unsupported cp_mode"):
      cp_utils.ContextParallelMetadata(mesh=mesh, cp_mode="invalid")  # pytype: disable=wrong-arg-types
    with self.assertRaisesRegex(ValueError, "axis_name=.*not in mesh.axis_names"):
      cp_utils.ContextParallelMetadata(mesh=mesh, axis_name="missing_axis")

  def test_head_cp_indivisible_heads_raises(self):
    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=self.mesh, axis_name="context", cp_mode="head"
    )
    q, k, v, alpha, beta, gk, _, _, _ = _make_inputs(
        jax.random.PRNGKey(1), 1, 64, 3, 16, 16
    )
    seq_spec = P(None, "context", None, None)

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(seq_spec,) * 6,
        out_specs=(seq_spec, P()),
        check_vma=False,
    )
    def sharded_op(q_, k_, v_, a_, b_, gk_):
      return cp_utils.apply_context_parallel(
          base.rwkv7_reference,
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          cp_metadata=cp_meta,
          chunk_size=16,
      )

    with self.assertRaisesRegex(
        ValueError, "requires H .* divisible by cp_size"
    ):
      sharded_op(q, k, v, alpha, beta, gk)

  def test_segment_canonicalization_non_power_of_two_cp_size(self):
    mesh3 = Mesh(np.asarray(jax.devices()[:3]), ("context",))
    # Rank 0 ends on segment 5; rank 1 is all padding; rank 2 continues seg 5
    # then starts seg 6.
    seg_global = jnp.asarray(
        [[1, 1, 5, 0, 0, 0, 0, 0, 0, 5, 5, 6]], dtype=jnp.int32
    )
    expected_reset, expected_pad, _ = cp_utils.cp_canonicalize_segment_ids(
        seg_global, has_initial_state=False
    )
    seg_spec = P(None, "context")

    @functools.partial(
        jax.shard_map,
        mesh=mesh3,
        in_specs=(seg_spec,),
        out_specs=(seg_spec, seg_spec),
        check_vma=False,
    )
    def sharded_canon(seg_local):
      reset, pad, _ = cp_utils.cp_canonicalize_segment_ids(
          seg_local, cp_axis="context", has_initial_state=False
      )
      return reset, pad

    actual_reset, actual_pad = sharded_canon(seg_global)
    np.testing.assert_array_equal(
        np.asarray(actual_reset), np.asarray(expected_reset)
    )
    np.testing.assert_array_equal(
        np.asarray(actual_pad), np.asarray(expected_pad)
    )

  @parameterized.parameters(36, 40)
  def test_seq_cp_non_multiple_of_16_chunk_size_fwd_bwd(self, chunk_size: int):
    # Regression test: sub-blocking in `_chunk_affine_summary` must handle
    # chunk_size >= 32 not divisible by 16 without out-of-bounds midpoint slice.
    cp_meta = cp_utils.ContextParallelMetadata(
        mesh=self.mesh, axis_name="context", cp_mode="seq"
    )
    seq_len = chunk_size * 4
    q, k, v, alpha, beta, gk, grad_out, s0, d_s_final = _make_inputs(
        jax.random.key(100 + chunk_size),
        batch_size=1,
        seq_len=seq_len,
        num_heads=2,
        key_dim=8,
        val_dim=8,
    )
    ref_op = base.Rwkv7()

    def ref_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_r, s_r = base.rwkv7_reference(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          initial_state=s0_,
          output_final_state=True,
      )
      return jnp.sum(out_r * grad_out) + jnp.sum(s_r * d_s_final), (out_r, s_r)

    (_, (expected_out, expected_s)), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    seq_spec = P(None, "context", None, None)
    rep_spec = P(None, None, None, None)

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            seq_spec,
            rep_spec,
        ),
        out_specs=(seq_spec, rep_spec),
        check_vma=False,
    )
    def sharded_op(q_, k_, v_, a_, b_, gk_, s0_):
      return ref_op(
          q_,
          k_,
          v_,
          a_,
          b_,
          gk_,
          chunk_size=chunk_size,
          initial_state=s0_,
          output_final_state=True,
          context_parallel_metadata=cp_meta,
      )

    def cp_loss(q_, k_, v_, a_, b_, gk_, s0_):
      out_c, s_c = sharded_op(q_, k_, v_, a_, b_, gk_, s0_)
      return jnp.sum(out_c * grad_out) + jnp.sum(s_c * d_s_final), (out_c, s_c)

    (_, (actual_out, actual_s)), actual_grads = jax.value_and_grad(
        cp_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True
    )(q, k, v, alpha, beta, gk, s0)

    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_s, expected_s, rtol=1e-3, atol=1e-3)
    for name, actual_g, expected_g in zip(
        ("q", "k", "v", "alpha", "beta", "gk", "initial_state"),
        actual_grads,
        expected_grads,
    ):
      np.testing.assert_allclose(
          actual_g, expected_g, rtol=1e-3, atol=1e-3, err_msg=name
      )


if __name__ == "__main__":
  absltest.main()
