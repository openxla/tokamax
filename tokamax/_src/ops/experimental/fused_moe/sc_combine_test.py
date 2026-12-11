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
"""Tests for SparseCore combine row gather (sc_combine.py)."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from tokamax._src.ops.experimental.fused_moe import host
from tokamax._src.ops.experimental.fused_moe import kernel
from tokamax._src.ops.experimental.fused_moe import layer
from tokamax._src.ops.experimental.fused_moe import sc_combine
from tokamax._src.ops.experimental.fused_moe import sc_routing

_HIDDEN = 512
_INTER = 256
_G_LOCAL = 8
_TOPK = 8


def _mesh():
  """A 1-D EP mesh over the largest power of two of the devices, <= 8."""
  devices = jax.devices()
  ep = 1
  while ep * 2 <= min(len(devices), 8):
    ep *= 2
  return Mesh(np.asarray(devices[:ep]), axis_names=(kernel.AXIS,))


def _inputs(ep, t_local, weight_format):
  e_total = ep * _G_LOCAL
  tokens = ep * t_local
  keys = jax.random.split(jax.random.key(0), 6)
  x = (jax.random.normal(keys[0], (tokens, _HIDDEN)) * 0.2).astype(jnp.bfloat16)
  gating = jax.random.normal(keys[1], (tokens, e_total), jnp.float32)
  w1 = jax.random.normal(keys[2], (e_total, _HIDDEN, 2 * _INTER)) / np.sqrt(
      _HIDDEN
  )
  w2 = jax.random.normal(keys[3], (e_total, _INTER, _HIDDEN)) / np.sqrt(_INTER)
  if weight_format == host.WeightFormat.BF16:
    w1, w2 = w1.astype(jnp.bfloat16), w2.astype(jnp.bfloat16)
    return x, w1, w2, None, None, gating

  def fp8(w):
    fmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
    scale = jnp.maximum(jnp.max(jnp.abs(w), axis=1) / fmax, 1e-12)
    return (w / scale[:, None, :]).astype(jnp.float8_e4m3fn), scale

  w1, s1 = fp8(w1)
  w2, s2 = fp8(w2)
  return x, w1, w2, s1, s2, gating


class ScCombineGatherModeTest(parameterized.TestCase):

  def test_explicit_bool_wins_over_env(self):
    with mock.patch.dict(os.environ, {layer.SC_COMBINE_GATHER_ENV_VAR: "1"}):
      self.assertFalse(layer.sc_combine_gather_enabled(False))
    with mock.patch.dict(os.environ, {layer.SC_COMBINE_GATHER_ENV_VAR: "0"}):
      self.assertTrue(layer.sc_combine_gather_enabled(True))

  @parameterized.parameters(("1", True), ("0", False))
  def test_none_reads_env(self, env_val, expected):
    with mock.patch.dict(
        os.environ, {layer.SC_COMBINE_GATHER_ENV_VAR: env_val}
    ):
      self.assertEqual(layer.sc_combine_gather_enabled(None), expected)

  def test_default_is_false(self):
    with mock.patch.dict(os.environ, clear=True):
      self.assertFalse(layer.sc_combine_gather_enabled(None))

  def test_gather_rows_rejects_unaligned_lane_blocks(self):
    with self.assertRaisesRegex(ValueError, "lane_blocks"):
      sc_combine.sc_gather_rows(
          jnp.zeros((8, 6, 128), jnp.float8_e4m3fn),
          jnp.zeros((4,), jnp.int32),
      )

  def test_gather_rows_handles_empty_rows_and_rejects_empty_arrivals(self):
    out = sc_combine.sc_gather_rows(
        jnp.zeros((0, 4, 128), jnp.float8_e4m3fn),
        jnp.zeros((0,), jnp.int32),
    )
    self.assertEqual(out.shape, (0, 4, 128))
    with self.assertRaisesRegex(ValueError, "non-empty"):
      sc_combine.sc_gather_rows(
          jnp.zeros((0, 4, 128), jnp.float8_e4m3fn),
          jnp.zeros((4,), jnp.int32),
      )


class ScCombineGatherTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("SparseCore row gather runs on TPU only.")
    if not sc_routing.supports_hbm4b_sc():
      self.skipTest("Requires a TPU with HBM4B SparseCore support.")

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8_decode",
          recv_rows=1024,
          lane_blocks=64,
          n=160,
          dtype=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="fp8_non_subcore_multiple",
          recv_rows=384,
          lane_blocks=16,
          n=73,
          dtype=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="bf16_decode",
          recv_rows=512,
          lane_blocks=16,
          n=160,
          dtype=jnp.bfloat16,
      ),
  )
  def test_gather_rows_matches_tc_gather(
      self, recv_rows, lane_blocks, n, dtype
  ):
    """sc_gather_rows matches arrivals[rows] bit-for-bit."""
    rng = np.random.default_rng(11)
    arrivals = jnp.asarray(
        rng.normal(size=(recv_rows, lane_blocks, 128)), dtype=dtype
    )
    rows = jnp.asarray(rng.integers(0, recv_rows, size=(n,), dtype=np.int32))
    got = jax.jit(sc_combine.sc_gather_rows)(arrivals, rows)
    want = arrivals[rows]
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  @parameterized.product(
      weight_format=(host.WeightFormat.FP8, host.WeightFormat.BF16),
      sharded_plan=(True, False),
  )
  def test_layer_sc_combine_gather_matches_tc_bitwise(
      self, weight_format, sharded_plan
  ):
    """End-to-end fused_ep_moe_v2 with sc_combine_gather=True is bit-exact."""
    mesh = _mesh()
    ep = mesh.shape[kernel.AXIS]
    # Small decode t_local hits the XLA combine path where sc_gather_rows runs.
    t_local = 16
    inputs = _inputs(ep, t_local, weight_format)

    def run(sc_combine_gather):
      def fn(x, w1, w2, s1, s2, gating):
        return layer.fused_ep_moe_v2(
            x,
            w1,
            w2,
            s1,
            s2,
            gating,
            topk=_TOPK,
            renormalize=True,
            mesh=mesh,
            capacity=128,
            weight_format=weight_format,
            sharded_plan=sharded_plan,
            sc_combine_gather=sc_combine_gather,
        )

      out = jax.block_until_ready(jax.jit(fn)(*inputs))
      if jax.process_count() > 1:
        return np.asarray(multihost_utils.process_allgather(out, tiled=True))
      return np.asarray(out)

    want = run(False)
    got = run(True)
    self.assertTrue(np.isfinite(want.astype(np.float32)).all())
    self.assertGreater(np.linalg.norm(want.astype(np.float32)), 0.0)
    np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
  absltest.main()
