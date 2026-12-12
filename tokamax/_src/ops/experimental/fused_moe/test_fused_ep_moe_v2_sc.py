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
"""fused_ep_moe_v2 with slab_scatter="sc" is bit-identical to "scatter".

The SparseCore path (sc_routing.py) replaces the slab-table scatters, the
combine's per-pair scale gather and, at prefill sizes under sharded_plan, the
plan's per-pair lookups and slab-row ranking. None of it changes a value the
kernel or the combine reads, so the layer output must match bit for bit:
above the host.py thresholds (every SparseCore op runs) and below them
(decode sizes, where the plan keeps the TensorCore passes).
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from tokamax._src.ops.experimental.fused_moe import host
from tokamax._src.ops.experimental.fused_moe import sc_routing
from tokamax._src.ops.experimental.fused_moe.kernel import AXIS
from tokamax._src.ops.experimental.fused_moe.layer import fused_ep_moe_v2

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
  return Mesh(np.asarray(devices[:ep]), axis_names=(AXIS,))


def _prefill_t_local(ep):
  # Enough pairs for the SparseCore plan paths in host.py, without exceeding the
  # combine kernel's 1 MB SMEM budget (pos + coef = 8 * t_local * topk bytes).
  # Reaching SC_SLAB_ROWS_MIN_PAIRS (262144) within that budget requires ep >= 4
  # (on 1-chip slices with ep <= 2, t_local=16384 uses 1.00 MB of SMEM alone).
  lookup_min = host.SC_PAIR_LOOKUP_MIN_PAIRS // _TOPK
  if ep < 4:
    return lookup_min
  return max(lookup_min, host.SC_SLAB_ROWS_MIN_PAIRS // (ep * _TOPK))


def _inputs(ep, t_local, weight_format):
  e_total = ep * _G_LOCAL
  tokens = ep * t_local
  keys = jax.random.split(jax.random.key(0), 6)
  x = (jax.random.normal(keys[0], (tokens, _HIDDEN)) * 0.2).astype(
      jnp.bfloat16
  )
  gating = jax.random.normal(keys[1], (tokens, e_total), jnp.float32)
  w1 = jax.random.normal(keys[2], (e_total, _HIDDEN, 2 * _INTER)) / np.sqrt(
      _HIDDEN
  )
  w2 = jax.random.normal(keys[3], (e_total, _INTER, _HIDDEN)) / np.sqrt(
      _INTER
  )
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


def _run(mesh, inputs, weight_format, sharded_plan, slab_scatter):
  """The layer output for one slab_scatter mode, as numpy."""

  def run(x, w1, w2, s1, s2, gating):
    return fused_ep_moe_v2(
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
        slab_scatter=slab_scatter,
    )

  out = jax.block_until_ready(jax.jit(run)(*inputs))
  if jax.process_count() > 1:
    # Multi-host slices (e.g. a TPU v8t 2x2x2 slice is 4 hosts x 2 chips): the
    # output spans other hosts' devices, so gather it before comparing.
    return np.asarray(multihost_utils.process_allgather(out, tiled=True))
  return np.asarray(out)


class FusedEpMoeV2ScTest(parameterized.TestCase):
  """slab_scatter="sc" against "scatter" at the layer boundary."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("fused_ep_moe_v2 runs on TPU only.")
    if not sc_routing.supports_hbm4b_sc():
      self.skipTest("Requires a TPU with HBM4B SparseCore support.")

  @parameterized.product(
      size=("prefill", "decode"),
      weight_format=(host.WeightFormat.FP8, host.WeightFormat.BF16),
      sharded_plan=(True, False),
  )
  def test_sc_matches_scatter_bitwise(self, size, weight_format, sharded_plan):
    mesh = _mesh()
    ep = mesh.shape[AXIS]
    t_local = _prefill_t_local(ep) if size == "prefill" else 64
    if size == "prefill":
      self.assertGreaterEqual(t_local * _TOPK, host.SC_PAIR_LOOKUP_MIN_PAIRS)
      if ep >= 4:
        self.assertGreaterEqual(
            ep * t_local * _TOPK, host.SC_SLAB_ROWS_MIN_PAIRS
        )
    else:
      self.assertLess(t_local * _TOPK, host.SC_PAIR_LOOKUP_MIN_PAIRS)
    inputs = _inputs(ep, t_local, weight_format)

    want = _run(mesh, inputs, weight_format, sharded_plan, "scatter")
    got = _run(mesh, inputs, weight_format, sharded_plan, "sc")

    self.assertTrue(np.isfinite(want.astype(np.float32)).all())
    self.assertGreater(np.linalg.norm(want.astype(np.float32)), 0.0)
    np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
  absltest.main()
