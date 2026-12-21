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
"""API and parity tests for 4.50-bpw LSINT4 MoE."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.lsint4_moe import api
from tokamax._src.ops.experimental.lsint4_moe import base
from tokamax._src.ops.experimental.lsint4_moe import codec


def _make_problem(
    *,
    tokens: int = 16,
    h_dim: int = 512,
    inter_dim: int = 512,
    e_local: int = 8,
    top_k: int = 2,
    s_gu_mode: str = "shared",
    s_dn_mode: str = "per_expert",
    offset_lut=None,
    expert_start: int = 0,
    seed: int = 42,
):
  rng = np.random.default_rng(seed)
  hidden = jnp.asarray(
      rng.standard_normal((tokens, h_dim), dtype=np.float32) * 0.5,
      dtype=jnp.bfloat16,
  )
  w_gu_f32 = (
      rng.standard_normal((e_local, h_dim, 2 * inter_dim), dtype=np.float32)
      * 0.03
  )
  w_dn_f32 = (
      rng.standard_normal((e_local, inter_dim, h_dim), dtype=np.float32) * 0.03
  )

  if s_gu_mode == "shared":
    s_gu = rng.uniform(0.5, 2.0, size=(h_dim,)).astype(np.float32)
  elif s_gu_mode == "per_expert":
    s_gu = rng.uniform(0.5, 2.0, size=(e_local, h_dim)).astype(np.float32)
  else:
    s_gu = None

  if s_dn_mode == "shared":
    s_dn = rng.uniform(0.5, 2.0, size=(inter_dim,)).astype(np.float32)
  elif s_dn_mode == "per_expert":
    s_dn = rng.uniform(0.5, 2.0, size=(e_local, inter_dim)).astype(np.float32)
  else:
    s_dn = None

  packed = codec.pack_lsint4_moe_weights_np(
      w_gu_f32,
      w_dn_f32,
      s_gu=s_gu,
      s_dn=s_dn,
      offset_lut=offset_lut,
      scale_search="amax",
  )
  topk_ids = jnp.asarray(
      np.stack([
          rng.choice(e_local, top_k, replace=False) + expert_start
          for _ in range(tokens)
      ]),
      dtype=jnp.int32,
  )
  topk_weights = jnp.asarray(
      rng.dirichlet(np.ones(top_k), size=tokens), dtype=jnp.float32
  )
  return dict(
      hidden=hidden,
      topk_ids=topk_ids,
      topk_weights=topk_weights,
      w_gu_packed=jnp.asarray(packed.w_gu_packed),
      w_gu_scale=jnp.asarray(packed.w_gu_scale),
      w_dn_packed=jnp.asarray(packed.w_dn_packed),
      w_dn_scale=jnp.asarray(packed.w_dn_scale),
      s_gu=None if s_gu is None else jnp.asarray(s_gu, dtype=jnp.bfloat16),
      s_dn=None if s_dn is None else jnp.asarray(s_dn, dtype=jnp.bfloat16),
      offset_lut=jnp.asarray(packed.offset_lut, dtype=jnp.int32),
      expert_start=expert_start,
  )


class Lsint4MoeApiTest(parameterized.TestCase):

  @parameterized.parameters(
      ("none", "none"),
      ("shared", "shared"),
      ("shared", "per_expert"),
      ("per_expert", "per_expert"),
  )
  def test_xla_reference_and_scaling_modes(self, s_gu_mode, s_dn_mode):
    prob = _make_problem(s_gu_mode=s_gu_mode, s_dn_mode=s_dn_mode)
    out = api.lsint4_moe(**prob, routed_scale=1.5, implementation="xla")
    self.assertEqual(out.shape, prob["hidden"].shape)
    self.assertEqual(out.dtype, jnp.bfloat16)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))

    # Default offset_lut=None matches explicit DEFAULT_OFFSET_LUT.
    prob_default = dict(prob, offset_lut=None)
    out_default = api.lsint4_moe(
        **prob_default, routed_scale=1.5, implementation="xla"
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(out_default))

  def test_dynamic_per_layer_offset_lut_changes_output_without_retracing(self):
    lut_a = (0, 8, 12, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
    lut_b = (0, 5, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 38)
    prob_a = _make_problem(offset_lut=lut_a, seed=7)
    prob_b = _make_problem(offset_lut=lut_b, seed=7)

    trace_count = 0

    @jax.jit
    def run_layer(
        hidden, ids, ws, wgu, sgu_r, wdn, sdn_r, s_gu, s_dn, offset_lut
    ):
      nonlocal trace_count
      trace_count += 1
      return api.lsint4_moe(
          hidden,
          ids,
          ws,
          wgu,
          sgu_r,
          wdn,
          sdn_r,
          s_gu=s_gu,
          s_dn=s_dn,
          offset_lut=offset_lut,
          implementation="xla",
      )

    out_a = run_layer(
        prob_a["hidden"],
        prob_a["topk_ids"],
        prob_a["topk_weights"],
        prob_a["w_gu_packed"],
        prob_a["w_gu_scale"],
        prob_a["w_dn_packed"],
        prob_a["w_dn_scale"],
        prob_a["s_gu"],
        prob_a["s_dn"],
        prob_a["offset_lut"],
    )
    out_b = run_layer(
        prob_b["hidden"],
        prob_b["topk_ids"],
        prob_b["topk_weights"],
        prob_b["w_gu_packed"],
        prob_b["w_gu_scale"],
        prob_b["w_dn_packed"],
        prob_b["w_dn_scale"],
        prob_b["s_gu"],
        prob_b["s_dn"],
        prob_b["offset_lut"],
    )
    self.assertEqual(trace_count, 1)
    self.assertEqual(out_a.shape, out_b.shape)
    # Using the wrong offset_lut on layer A's weights produces a different result.
    out_mismatch = run_layer(
        prob_a["hidden"],
        prob_a["topk_ids"],
        prob_a["topk_weights"],
        prob_a["w_gu_packed"],
        prob_a["w_gu_scale"],
        prob_a["w_dn_packed"],
        prob_a["w_dn_scale"],
        prob_a["s_gu"],
        prob_a["s_dn"],
        prob_b["offset_lut"],
    )
    self.assertEqual(trace_count, 1)
    self.assertGreater(
        float(jnp.max(jnp.abs(out_a.astype(jnp.float32) - out_mismatch.astype(jnp.float32)))),
        0.0,
    )

  def test_num_valid_tokens_masks_trailing_rows(self):
    prob = _make_problem(tokens=16, expert_start=8)
    out = api.lsint4_moe(**prob, num_valid_tokens=5, implementation="xla")
    np.testing.assert_array_equal(
        np.asarray(out[5:], dtype=np.float32), np.zeros((11, 512))
    )

  @parameterized.parameters(
      ("shared", "per_expert", 16),
      ("per_expert", "per_expert", 16),
      ("none", "none", 80),
  )
  def test_mosaic_tpu_matches_xla_reference(self, s_gu_mode, s_dn_mode, tokens):
    mosaic_supported = (
        "mosaic_tpu" in api.IMPLEMENTATIONS
        and api.IMPLEMENTATIONS["mosaic_tpu"].supported_on(jax.devices()[0])
    )
    if not mosaic_supported:
      self.skipTest("mosaic_tpu requires TPU v7+.")
    custom_lut = (0, 5, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 38)
    prob = _make_problem(
        tokens=tokens,
        s_gu_mode=s_gu_mode,
        s_dn_mode=s_dn_mode,
        offset_lut=custom_lut,
    )
    got = np.asarray(
        jax.jit(lambda: api.lsint4_moe(**prob, implementation="mosaic_tpu"))(),
        dtype=np.float32,
    )
    want = np.asarray(
        base.lsint4_moe_reference(**prob), dtype=np.float32
    )
    rel_l2 = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-6)
    self.assertLess(rel_l2, 2e-2)

  def test_invalid_inputs_raise(self):
    prob = _make_problem()
    with self.assertRaises(ValueError):
      api.lsint4_moe(**prob, implementation="unknown_backend")
    with self.assertRaises(ValueError):
      api.lsint4_moe(**prob, implementation=())


if __name__ == "__main__":
  absltest.main()
