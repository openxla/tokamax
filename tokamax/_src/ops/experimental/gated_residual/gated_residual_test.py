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
"""Unit and TPU tests for gated-residual hyper-connection kernels."""

import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops.experimental import gated_residual as gr
from tokamax._src.ops.experimental.gated_residual import gated_residual as gr_impl


def _sigmoid(x: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-x))


def _numpy_oracle(
    x: jax.Array,
    block_output: jax.Array | None,
    hc_norm: jax.Array,
    w_down: jax.Array,
    w_up: jax.Array,
    w_inject: jax.Array | None,
    *,
    hc_count: int,
    rms_norm_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
  """Independent float64 NumPy oracle matching checkpoint `GatedResidual`."""
  f64 = lambda a: np.asarray(a.astype(jnp.float32), dtype=np.float64)
  x_np = f64(x)
  t, sd = x_np.shape
  d = sd // hc_count
  x_3d = x_np.reshape(t, hc_count, d)
  var = np.mean(x_3d * x_3d, axis=-1, keepdims=True)
  scale = 1.0 + f64(hc_norm).reshape(1, hc_count, d)
  x_norm = (x_3d / np.sqrt(var + rms_norm_eps) * scale).reshape(t, sd)

  down = (x_norm @ f64(w_down).T) / hc_count
  z = down * _sigmoid(down)
  gate = _sigmoid(z @ f64(w_up).T).reshape(t, hc_count, d)
  block_in = np.mean(gate * x_norm.reshape(t, hc_count, d), axis=1)

  if w_inject is None:
    return block_in, None, None
  inj = 2.0 * _sigmoid((x_norm @ f64(w_inject).T) / hc_count)
  if block_output is None:
    return block_in, inj, None
  out = (x_3d + f64(block_output)[:, None, :] * inj[:, :, None]).reshape(t, sd)
  return block_in, inj, out


def _make_inputs(
    num_tokens: int,
    *,
    hc_count: int = 4,
    hidden_size: int = 2560,
    rank: int = 320,
    use_combine: bool = True,
    seed: int = 0,
):
  sd = hc_count * hidden_size
  keys = jax.random.split(jax.random.key(seed), 6)
  x = jax.random.normal(keys[0], (num_tokens, sd), jnp.float32).astype(
      jnp.bfloat16
  )
  block_out = jax.random.normal(
      keys[1], (num_tokens, hidden_size), jnp.float32
  ).astype(jnp.bfloat16)
  hc_norm = (jax.random.normal(keys[2], (sd,), jnp.float32) * 0.1).astype(
      jnp.bfloat16
  )
  w_down = (
      jax.random.normal(keys[3], (rank, sd), jnp.float32) * (sd**-0.5)
  ).astype(jnp.bfloat16)
  w_up = (
      jax.random.normal(keys[4], (sd, rank), jnp.float32) * (rank**-0.5)
  ).astype(jnp.bfloat16)
  w_inject = None
  if use_combine:
    w_inject = (
        jax.random.normal(keys[5], (hc_count, sd), jnp.float32) * (sd**-0.5)
    ).astype(jnp.bfloat16)
  return x, block_out, hc_norm, w_down, w_up, w_inject


class GatedResidualReferenceAndConfigTest(parameterized.TestCase):

  @parameterized.parameters(True, False)
  def test_jax_reference_matches_numpy_oracle(self, use_combine):
    x, block_out, hc_norm, w_down, w_up, w_inject = _make_inputs(
        5,
        hc_count=4,
        hidden_size=128,
        rank=32,
        use_combine=use_combine,
        seed=1,
    )
    blk_in, inj = gr.gated_residual_mix_jax(
        x, hc_norm, w_down, w_up.T, w_inject, hc_count=4
    )
    ref_in, ref_inj, ref_out = _numpy_oracle(
        x, block_out, hc_norm, w_down, w_up, w_inject, hc_count=4
    )
    self.assertEqual(blk_in.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(blk_in.astype(jnp.float32)), ref_in, rtol=2e-2, atol=2e-2
    )
    if not use_combine:
      self.assertIsNone(inj)
      return
    assert inj is not None and ref_inj is not None and ref_out is not None
    self.assertEqual(inj.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(inj), ref_inj, rtol=1e-2, atol=1e-2)
    out = gr.gated_residual_combine_jax(block_out, x, inj)
    self.assertEqual(out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)), ref_out, rtol=2e-2, atol=2e-2
    )

  def test_prepare_weights_layout(self):
    _, _, hc_norm, w_down, w_up, w_inject = _make_inputs(
        4, hc_count=4, hidden_size=128, rank=32, seed=2
    )
    weights = gr.GatedResidualWeights.prepare(
        hc_norm, w_down, w_up, w_inject, hc_count=4
    )
    self.assertEqual(weights.w_norm.shape, (1, 512))
    self.assertEqual(weights.w_norm.dtype, jnp.float32)
    self.assertEqual(weights.w_up_t.shape, (32, 512))
    np.testing.assert_array_equal(
        np.asarray(weights.w_up_t), np.asarray(w_up.T)
    )
    expected_norm = np.asarray(hc_norm.astype(jnp.float32)).reshape(1, 512) + 1
    np.testing.assert_allclose(np.asarray(weights.w_norm), expected_norm)

  def test_prepare_validation_errors(self):
    _, _, hc_norm, w_down, w_up, w_inject = _make_inputs(
        4, hc_count=4, hidden_size=128, rank=32
    )
    with self.assertRaisesRegex(ValueError, "hc_count"):
      gr.GatedResidualWeights.prepare(hc_norm, w_down, w_up, hc_count=0)
    with self.assertRaisesRegex(ValueError, "w_up"):
      gr.GatedResidualWeights.prepare(hc_norm, w_down, w_up.T, hc_count=4)
    with self.assertRaisesRegex(ValueError, "w_inject"):
      gr.GatedResidualWeights.prepare(
          hc_norm, w_down, w_up, w_inject[:2], hc_count=4
      )
    with self.assertRaisesRegex(ValueError, "hc_norm"):
      gr.GatedResidualWeights.prepare(
          jnp.zeros((7,), jnp.bfloat16), w_down, w_up, hc_count=4
      )

  def test_kernel_validation_errors(self):
    x, block_out, hc_norm, w_down, w_up, w_inject = _make_inputs(
        4, hc_count=4, hidden_size=128, rank=32
    )
    weights = gr.GatedResidualWeights.prepare(
        hc_norm, w_down, w_up, w_inject, hc_count=4
    )
    tpu_info = gr_impl.pltpu.get_tpu_info_for_chip(
        gr_impl.pltpu.ChipVersion.TPU_7X, 1
    )
    with mock.patch.object(
        gr_impl.pltpu, "get_tpu_info", return_value=tpu_info
    ):
      with self.assertRaisesRegex(NotImplementedError, "bfloat16"):
        gr.gated_residual_mix_pallas(x.astype(jnp.float32), weights, hc_count=4)
      with self.assertRaisesRegex(ValueError, "token_block_size"):
        gr.gated_residual_mix_pallas(
            x, weights, hc_count=4, token_block_size=10
        )
      with self.assertRaisesRegex(NotImplementedError, "hidden_size"):
        x_bad, _, n_bad, d_bad, u_bad, _ = _make_inputs(
            4, hc_count=4, hidden_size=64, rank=16, use_combine=False
        )
        w_bad = gr.GatedResidualWeights.prepare(n_bad, d_bad, u_bad, hc_count=4)
        gr.gated_residual_mix_pallas(x_bad, w_bad, hc_count=4)
      with self.assertRaisesRegex(NotImplementedError, "rank"):
        x_bad, _, n_bad, d_bad, u_bad, _ = _make_inputs(
            4, hc_count=4, hidden_size=128, rank=12, use_combine=False
        )
        w_bad = gr.GatedResidualWeights.prepare(n_bad, d_bad, u_bad, hc_count=4)
        gr.gated_residual_mix_pallas(x_bad, w_bad, hc_count=4)
      with self.assertRaisesRegex(ValueError, "x must have shape"):
        gr.gated_residual_combine_pallas(
            block_out, x[:, :256], jnp.ones((4, 4), jnp.float32)
        )
      with jaxtyping.disable_jaxtyping():
        for bad_tokens in (2, 6):
          bad_inj = jnp.ones((bad_tokens, 4), jnp.float32)
          with self.assertRaisesRegex(
              ValueError, "inject_weight must have shape"
          ):
            gr.gated_residual_combine_pallas(block_out, x, bad_inj)
          with self.assertRaisesRegex(
              ValueError, "inject_weight must have shape"
          ):
            gr.gated_residual_combine_jax(block_out, x, bad_inj)
        with self.assertRaisesRegex(ValueError, "hc_norm"):
          gr.gated_residual_mix_jax(
              x, hc_norm[:7], w_down, w_up.T, w_inject, hc_count=4
          )
        with self.assertRaisesRegex(ValueError, "w_up_t"):
          gr.gated_residual_mix_jax(
              x, hc_norm, w_down, w_up, w_inject, hc_count=4
          )
      with self.assertRaisesRegex(NotImplementedError, "bfloat16"):
        gr.gated_residual_combine_pallas(
            block_out.astype(jnp.float32), x, jnp.ones((4, 4), jnp.float32)
        )
      with self.assertRaisesRegex(NotImplementedError, "float32"):
        gr.gated_residual_combine_pallas(
            block_out, x, jnp.ones((4, 4), jnp.bfloat16)
        )

  def test_select_token_block_respects_vmem_and_alignment(self):
    tb, padded, vmem = gr_impl._select_token_block(
        200,
        default_block=256,
        token_block_size=None,
        sublane=16,
        num_cores=1,
        vmem_limit_bytes=1000,
        vmem_need=lambda b: b * 20,
    )
    self.assertEqual(tb, 32)
    self.assertEqual(padded, 224)
    self.assertLessEqual(vmem, 1000)

    mib = 1024 * 1024
    tb_small, padded_small, vmem_small = gr_impl._select_token_block(
        4,
        default_block=256,
        token_block_size=None,
        sublane=16,
        num_cores=2,
        vmem_limit_bytes=56 * mib,
        vmem_need=lambda b: b * 128 * 1024,
    )
    self.assertEqual((tb_small, padded_small), (4, 4))
    self.assertLess(vmem_small, 56 * mib)

    with self.assertRaisesRegex(NotImplementedError, "exceeding VMEM limit"):
      gr_impl._select_token_block(
          64,
          default_block=256,
          token_block_size=None,
          sublane=16,
          num_cores=1,
          vmem_limit_bytes=100,
          vmem_need=lambda b: b * 20,
      )


class GatedResidualPallasTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Pallas Mosaic TPU tests require a TPU backend.")

  def _assert_matches_reference(
      self,
      num_tokens: int,
      *,
      hc_count: int = 4,
      hidden_size: int = 2560,
      rank: int = 320,
      use_combine: bool = True,
      token_block_size: int | None = None,
      seed: int = 0,
  ):
    x, block_out, hc_norm, w_down, w_up, w_inject = _make_inputs(
        num_tokens,
        hc_count=hc_count,
        hidden_size=hidden_size,
        rank=rank,
        use_combine=use_combine,
        seed=seed,
    )
    weights = gr.GatedResidualWeights.prepare(
        hc_norm, w_down, w_up, w_inject, hc_count=hc_count
    )
    mix_fn = jax.jit(
        lambda x_, w_: gr.gated_residual_mix_pallas(
            x_, w_, hc_count=hc_count, token_block_size=token_block_size
        )
    )
    got_in, got_inj = mix_fn(x, weights)
    ref_in, ref_inj = gr.gated_residual_mix_jax(
        x, hc_norm, w_down, weights.w_up_t, w_inject, hc_count=hc_count
    )

    self.assertEqual(got_in.shape, (num_tokens, hidden_size))
    self.assertEqual(got_in.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(got_in.astype(jnp.float32)),
        np.asarray(ref_in.astype(jnp.float32)),
        rtol=1.5e-2,
        atol=1.5e-2,
    )

    if not use_combine:
      self.assertIsNone(got_inj)
      return

    assert got_inj is not None and ref_inj is not None
    self.assertEqual(got_inj.shape, (num_tokens, hc_count))
    self.assertEqual(got_inj.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(got_inj), np.asarray(ref_inj), rtol=5e-3, atol=5e-3
    )

    combine_fn = jax.jit(
        lambda b_, x_, i_: gr.gated_residual_combine_pallas(
            b_, x_, i_, token_block_size=token_block_size
        )
    )
    got_out = combine_fn(block_out, x, got_inj)
    ref_out = gr.gated_residual_combine_jax(block_out, x, ref_inj)
    self.assertEqual(got_out.shape, (num_tokens, hc_count * hidden_size))
    self.assertEqual(got_out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(got_out.astype(jnp.float32)),
        np.asarray(ref_out.astype(jnp.float32)),
        rtol=1.5e-2,
        atol=1.5e-2,
    )

  @parameterized.named_parameters(
      ("t1", 1),
      ("t4", 4),
      ("t7_unaligned", 7),
      ("t16", 16),
      ("t64", 64),
      ("t128", 128),
      ("t130_unaligned", 130),
      ("t256", 256),
      ("t512", 512),
      ("t515_unaligned", 515),
      ("t1024", 1024),
      ("t4096", 4096),
  )
  def test_qwen38_shapes(self, num_tokens):
    self._assert_matches_reference(num_tokens, seed=num_tokens)

  @parameterized.named_parameters(
      ("no_inject_t4", 4),
      ("no_inject_t256", 256),
  )
  def test_qwen38_no_inject(self, num_tokens):
    self._assert_matches_reference(
        num_tokens, use_combine=False, seed=100 + num_tokens
    )

  @parameterized.named_parameters(
      ("s2_d256_r64", 33, 2, 256, 64, 32),
      ("s4_d512_r128", 128, 4, 512, 128, 64),
      ("s4_d256_r24", 19, 4, 256, 24, None),
  )
  def test_alternate_shapes(self, t, s, d, r, tb):
    self._assert_matches_reference(
        t,
        hc_count=s,
        hidden_size=d,
        rank=r,
        token_block_size=tb,
        seed=200 + t,
    )

  def test_matches_float64_oracle_as_closely_as_jax(self):
    x, block_out, hc_norm, w_down, w_up, w_inject = _make_inputs(
        32, hc_count=4, hidden_size=2560, rank=320, seed=7
    )
    weights = gr.GatedResidualWeights.prepare(
        hc_norm, w_down, w_up, w_inject, hc_count=4
    )
    got_in, got_inj = gr.gated_residual_mix_pallas(x, weights, hc_count=4)
    assert got_inj is not None
    got_out = gr.gated_residual_combine_pallas(block_out, x, got_inj)
    ref_in, ref_inj, ref_out = _numpy_oracle(
        x, block_out, hc_norm, w_down, w_up, w_inject, hc_count=4
    )
    assert ref_inj is not None and ref_out is not None
    np.testing.assert_allclose(
        np.asarray(got_in.astype(jnp.float32)), ref_in, rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(got_inj), ref_inj, rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(got_out.astype(jnp.float32)), ref_out, rtol=2e-2, atol=2e-2
    )

  def test_hlo_uses_mosaic_without_weight_relayout_copy(self):
    x, block_out, hc_norm, w_down, w_up, w_inject = _make_inputs(
        256, hc_count=4, hidden_size=2560, rank=320, seed=9
    )
    weights = jax.block_until_ready(
        gr.GatedResidualWeights.prepare(
            hc_norm, w_down, w_up, w_inject, hc_count=4
        )
    )
    mix_compiled = (
        jax.jit(lambda x_, w_: gr.gated_residual_mix_pallas(x_, w_, hc_count=4))
        .lower(x, weights)
        .compile()
    )
    mix_hlo = mix_compiled.as_text()
    assert mix_hlo is not None
    self.assertIn("tpu_custom_call", mix_hlo)
    self.assertIn("gated_residual_mix_", mix_hlo)
    # Prepared [320, 10240] weights should not incur a {0,1} -> {1,0} copy.
    self.assertIsNone(
        re.search(r"bf16\[320,10240\]\{[^}]*\}\s+copy\(", mix_hlo)
    )
    self.assertNotIn("bf16[10240,320]", mix_hlo)

    inj = jnp.ones((256, 4), jnp.float32)
    combine_compiled = (
        jax.jit(gr.gated_residual_combine_pallas)
        .lower(block_out, x, inj)
        .compile()
    )
    combine_hlo = combine_compiled.as_text()
    assert combine_hlo is not None
    self.assertIn("tpu_custom_call", combine_hlo)
    self.assertIn("gated_residual_combine_", combine_hlo)


if __name__ == "__main__":
  absltest.main()
