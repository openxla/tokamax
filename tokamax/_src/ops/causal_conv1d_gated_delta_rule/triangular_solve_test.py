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
"""CPU unit tests for GDN triangular solvers."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.causal_conv1d_gated_delta_rule import triangular_solve

# TPU7x's chip table (8 sublanes: 32-row FP8 and 16-row bfloat16 tiles) stands
# in for the device. A 16-sublane variant (64- and 32-row tiles) is built from
# it by overriding `num_sublanes`.
_TPU_7X = pltpu.ChipVersion.TPU_7X


def _tpu_info(num_sublanes: int = 8, **overrides) -> pltpu.TpuInfo:
  """TPU7x chip table with `num_sublanes`; `overrides` build invalid cases."""
  info = pltpu.get_tpu_info_for_chip(_TPU_7X, 1)
  return dataclasses.replace(info, num_sublanes=num_sublanes, **overrides)


def _rel_l2(ref: jax.Array, got: jax.Array) -> float:
  r = np.asarray(ref, dtype=np.float32)
  y = np.asarray(got, dtype=np.float32)
  return float(np.linalg.norm(r - y) / (np.linalg.norm(r) + 1e-12))


class TriangularSolveTest(parameterized.TestCase):

  def _solve_block_doubling(
      self,
      solver: triangular_solve.BlockDoublingSolver,
      strict_lower_map: dict[int, jax.Array],
      rhs_map: dict[int, jax.Array],
      *,
      zero_lw: bool = False,
      use_jit: bool = False,
  ) -> dict[int, jax.Array]:
    """Runs the whole block-doubling pipeline; returns per-head `u`."""
    heads = list(strict_lower_map)

    def solve(sl_map, r_map, *, drop_lw: bool):
      d_init, cs_map, lw_map, rhs_bf16_map = {}, {}, {}, {}
      for v in heads:
        strict_lower = sl_map[v]
        coef = solver.select_block_diag(strict_lower)
        d_init[v] = solver.invert_base_blocks(coef)
        l_s = (strict_lower * jnp.float32(triangular_solve.S_L)).astype(
            jnp.bfloat16
        )
        cs_map[v], lw = solver.slice_coupling(l_s)
        # drop_lw is a control: without cross-block coupling the solve must
        # miss the reference.
        lw_map[v] = (
            None if lw is None else (jnp.zeros_like(lw) if drop_lw else lw)
        )
        rhs_bf16_map[v] = r_map[v].astype(jnp.bfloat16)
      d_inv_map = solver.double_inverses(d_init, cs_map, heads)
      solved = solver.solve_blocks(d_inv_map, lw_map, rhs_bf16_map, heads)
      out = {}
      for v in heads:
        u_scaled = sum(
            limb.astype(jnp.float32) for limb in solved.pop_u_limbs(v)
        )
        out[v] = u_scaled / jnp.float32(triangular_solve.S_D)
      return out

    if use_jit:
      solve = jax.jit(solve, static_argnames="drop_lw")
    return solve(strict_lower_map, rhs_map, drop_lw=zero_lw)

  def _run_block_doubling_case(
      self,
      *,
      chunk: int,
      dtype,
      num_sublanes: int = 8,
      target_block_size: int = 64,
      seed: int = 31,
      check_zero_lw_fails: bool = False,
      use_jit: bool = False,
  ):
    rng = np.random.default_rng(seed + chunk)
    heads = [0, 1]
    v_dim = 64
    dt = jnp.dtype(dtype)
    # Built outside any jit on purpose: with `use_jit`, the pipeline below runs
    # under jax.jit, so the solver must not hold device buffers.
    solver = triangular_solve.BlockDoublingSolver(
        chunk,
        dt,
        tpu_info=_tpu_info(num_sublanes),
        target_block_size=target_block_size,
    )

    strict_lower_map: dict[int, jax.Array] = {}
    rhs_map: dict[int, jax.Array] = {}
    refs: dict[int, jax.Array] = {}
    eye = jnp.eye(chunk, dtype=jnp.float32)
    row = np.arange(chunk)[:, None]
    col = np.arange(chunk)[None, :]
    # Slow decay keeps cross-block coupling strong across full 64/128-token spans.
    decay = np.exp(-0.03 * np.maximum(0, row - col)).astype(np.float32)
    for v in heads:
      raw = rng.standard_normal((chunk, chunk)).astype(np.float32) * 0.06
      strict_lower_map[v] = jnp.tril(jnp.asarray(raw * decay), k=-1)
      rhs_map[v] = jnp.asarray(
          rng.standard_normal((chunk, v_dim)), dtype=jnp.float32
      )
      refs[v] = jnp.linalg.solve(eye + strict_lower_map[v], rhs_map[v])

    if check_zero_lw_fails and chunk > solver.tb:
      bad = self._solve_block_doubling(
          solver, strict_lower_map, rhs_map, zero_lw=True, use_jit=use_jit
      )
      self.assertGreater(_rel_l2(refs[0], bad[0]), 0.05)

    got = self._solve_block_doubling(
        solver, strict_lower_map, rhs_map, zero_lw=False, use_jit=use_jit
    )
    if dt == jnp.bfloat16:
      max_rel = 5e-3
    elif dt == jnp.float8_e4m3fn:
      max_rel = 1.5e-2
    else:
      max_rel = 2.5e-2
    for v in heads:
      self.assertLessEqual(_rel_l2(refs[v], got[v]), max_rel)

  @parameterized.product(
      chunk=(32, 64, 128, 256),
      dtype=(jnp.bfloat16, jnp.float8_e4m3fn, jnp.float8_e5m2),
  )
  def test_block_doubling_matches_linalg_solve(self, chunk: int, dtype):
    self._run_block_doubling_case(
        chunk=chunk,
        dtype=dtype,
        check_zero_lw_fails=(dtype == jnp.bfloat16 and chunk >= 128),
    )

  @parameterized.parameters(jnp.bfloat16, jnp.float8_e4m3fn)
  def test_block_doubling_solver_built_outside_jit_runs_inside_jit(self, dtype):
    self._run_block_doubling_case(
        chunk=128, dtype=dtype, check_zero_lw_fails=True, use_jit=True
    )

  def test_block_doubling_init_traces_no_jax_ops(self):
    def construct(x):
      triangular_solve.BlockDoublingSolver(
          128,
          jnp.dtype(jnp.float8_e4m3fn),
          tpu_info=_tpu_info(),
          target_block_size=64,
      )
      return x

    # Any array built in __init__ would show up as an equation here.
    jaxpr = jax.make_jaxpr(construct)(jnp.float32(0))
    self.assertEmpty(jaxpr.jaxpr.eqns)

  @parameterized.product(
      geometry=((64, 32), (128, 128)),
      dtype=(jnp.bfloat16, jnp.float8_e4m3fn),
  )
  def test_block_doubling_non_default_target_block_size(
      self, geometry: tuple[int, int], dtype
  ):
    chunk, target_block_size = geometry
    self._run_block_doubling_case(
        chunk=chunk,
        dtype=dtype,
        target_block_size=target_block_size,
        seed=53,
    )

  @parameterized.product(
      geometry=((64, 64), (128, 64), (256, 64), (128, 128), (256, 128)),
      dtype=(jnp.bfloat16, jnp.float8_e4m3fn),
  )
  def test_block_doubling_16_sublane_matches_linalg_solve(
      self, geometry: tuple[int, int], dtype
  ):
    # 16 sublanes double the tile height, so each geometry mirrors an
    # 8-sublane case at twice the chunk and target block size.
    chunk, target_block_size = geometry
    self._run_block_doubling_case(
        chunk=chunk,
        dtype=dtype,
        num_sublanes=16,
        target_block_size=target_block_size,
        check_zero_lw_fails=(dtype == jnp.bfloat16 and chunk >= 128),
    )

  @parameterized.parameters(
      # 8 sublanes: 32-row FP8 tiles set the chunk rule for both storage dtypes.
      dict(chunk=16, want=False),
      dict(chunk=32, want=True),
      dict(chunk=48, want=False),
      dict(chunk=64, want=True),
      dict(chunk=96, want=False),
      dict(chunk=96, target_block_size=128, want=False),
      dict(chunk=128, want=True),
      dict(chunk=160, want=False),
      dict(chunk=192, want=False),
      dict(chunk=256, want=True),
      dict(chunk=384, target_block_size=512, want=False),
      dict(chunk=128, target_block_size=8, want=False),
      dict(chunk=128, target_block_size=48, want=False),
      dict(chunk=16, dtype=jnp.bfloat16, want=False),
      dict(chunk=32, dtype=jnp.bfloat16, want=True),
      # Invalid hardware sizes.
      dict(chunk=128, num_sublanes=1, want=False),
      dict(chunk=128, num_sublanes=6, want=False),
      dict(chunk=128, num_lanes=96, want=False),
      dict(chunk=32, num_sublanes=32, want=False),
      # 16 sublanes: 64-row FP8 tiles.
      dict(chunk=32, num_sublanes=16, want=False),
      dict(chunk=64, num_sublanes=16, want=True),
      dict(chunk=96, num_sublanes=16, want=False),
      dict(chunk=128, num_sublanes=16, want=True),
      dict(chunk=32, num_sublanes=16, dtype=jnp.bfloat16, want=False),
  )
  def test_block_doubling_geometry_admission(
      self,
      chunk: int,
      want: bool,
      target_block_size: int = 64,
      dtype=jnp.float8_e4m3fn,
      **info_overrides,
  ):
    info = _tpu_info(**info_overrides)
    dt = jnp.dtype(dtype)
    self.assertEqual(
        triangular_solve.supports_block_doubling_chunk(
            chunk, tpu_info=info, target_block_size=target_block_size
        ),
        want,
    )
    if not want:
      with self.assertRaises(ValueError):
        triangular_solve.BlockDoublingSolver(
            chunk, dt, tpu_info=info, target_block_size=target_block_size
        )
    else:
      solver = triangular_solve.BlockDoublingSolver(
          chunk, dt, tpu_info=info, target_block_size=target_block_size
      )
      self.assertEqual(solver.tb, min(target_block_size, chunk))
      self.assertEqual(solver.base_block_size, info.num_sublanes)
      self.assertEqual(solver.tile_rows, info.get_sublane_tiling(dt))

  @parameterized.parameters(
      jnp.float32, jnp.float16, jnp.float8_e8m0fnu, jnp.int8, jnp.uint8
  )
  def test_block_doubling_invalid_dtype_raises(self, bad_dtype):
    with self.assertRaisesRegex(ValueError, "dtype must be bfloat16"):
      triangular_solve.BlockDoublingSolver(
          64,
          jnp.dtype(bad_dtype),
          tpu_info=_tpu_info(),
          target_block_size=64,
      )

  @parameterized.product(
      chunk=(64, 128, 256),
      dtype=(jnp.float8_e4m3fn, jnp.float8_e5m2),
  )
  def test_block_doubling_fp8_clamps_overflow_without_nan(
      self, chunk: int, dtype
  ):
    dt = jnp.dtype(dtype)
    fp8_max = float(jnp.finfo(dt).max)
    max_u = fp8_max / triangular_solve.S_D
    solver = triangular_solve.BlockDoublingSolver(
        chunk, dt, tpu_info=_tpu_info(), target_block_size=64
    )
    strict_lower = jnp.zeros((chunk, chunk), dtype=jnp.float32)
    # Column 0 fits in FP8 as an input but overflows S_D * u; column 1
    # overflows both the input split and S_D * u; columns 2-3 stay in range.
    col_vals = jnp.asarray([0.15 * fp8_max, -2.0 * fp8_max, 1.0, -1.0])
    rhs = jnp.broadcast_to(col_vals[None, :], (chunk, 4))
    got = np.asarray(
        self._solve_block_doubling(solver, {0: strict_lower}, {0: rhs})[0]
    )
    self.assertTrue(np.all(np.isfinite(got)))
    np.testing.assert_allclose(got[:, 0], max_u, rtol=1e-2)
    np.testing.assert_allclose(got[:, 1], -max_u, rtol=1e-2)
    np.testing.assert_allclose(got[:, 2], 1.0, rtol=1e-2)
    np.testing.assert_allclose(got[:, 3], -1.0, rtol=1e-2)

  @parameterized.parameters(64, 128, 256)
  def test_block_doubling_e4m3_coupling_overflow_stays_finite(self, chunk: int):
    dt = jnp.dtype(jnp.float8_e4m3fn)
    fp8_max = float(jnp.finfo(dt).max)
    max_u = fp8_max / triangular_solve.S_D
    solver = triangular_solve.BlockDoublingSolver(
        chunk, dt, tpu_info=_tpu_info(), target_block_size=64
    )

    # 63 mutually orthogonal unit keys followed by their normalized sum yield
    # |L| <= 1 and |rhs| = 8, yet amplify row 63 to S_D * u ~= 572 > 448.
    keys = np.zeros((chunk, 128), dtype=np.float32)
    keys[:63, :63] = np.eye(63, dtype=np.float32)
    keys[63:, :63] = 1.0 / np.sqrt(63.0)
    strict_lower = jnp.tril(jnp.asarray(keys @ keys.T), k=-1)
    rhs_np = np.full((chunk, 4), 8.0, dtype=np.float32)
    rhs_np[:63, :] = -8.0
    rhs = jnp.asarray(rhs_np)
    ref = np.asarray(
        jnp.linalg.solve(jnp.eye(chunk, dtype=jnp.float32) + strict_lower, rhs)
    )
    self.assertGreater(abs(float(ref[63, 0])) * triangular_solve.S_D, fp8_max)

    got = np.asarray(
        self._solve_block_doubling(solver, {0: strict_lower}, {0: rhs})[0]
    )
    self.assertTrue(np.all(np.isfinite(got)))
    np.testing.assert_allclose(got[:63], -8.0, rtol=2e-2)
    np.testing.assert_allclose(got[63], max_u, rtol=2e-2)

    if chunk > 64:
      # Block 0 stays in range (S_D * u0 = 320 <= 448), while cross-block
      # coupling pushes the block-1 residual to +640 > 448.
      res_l = np.zeros((chunk, chunk), dtype=np.float32)
      res_l[64:, :16] = -1.0
      res_rhs = np.zeros((chunk, 4), dtype=np.float32)
      res_rhs[:64, :] = 40.0
      got_res = np.asarray(
          self._solve_block_doubling(
              solver, {0: jnp.asarray(res_l)}, {0: jnp.asarray(res_rhs)}
          )[0]
      )
      self.assertTrue(np.all(np.isfinite(got_res)))
      np.testing.assert_allclose(got_res[:64], 40.0, rtol=2e-2)
      np.testing.assert_allclose(got_res[64:], max_u, rtol=2e-2)

  def test_block_doubling_bf16_does_not_clamp_at_e4m3_max(self):
    chunk = 128
    solver = triangular_solve.BlockDoublingSolver(
        chunk,
        jnp.dtype(jnp.bfloat16),
        tpu_info=_tpu_info(),
        target_block_size=64,
    )
    strict_lower = jnp.zeros((chunk, chunk), dtype=jnp.float32)
    # S_D * u = 480 > 448, which saturates at 56 in e4m3fn but stays 60 in bf16.
    rhs = jnp.full((chunk, 4), 60.0, dtype=jnp.float32)
    got = np.asarray(
        self._solve_block_doubling(solver, {0: strict_lower}, {0: rhs})[0]
    )
    np.testing.assert_allclose(got, 60.0, rtol=1e-2)

  @parameterized.parameters(64, 128)
  def test_block_doubling_fp8_preserves_nan_inputs(self, chunk: int):
    solver = triangular_solve.BlockDoublingSolver(
        chunk,
        jnp.dtype(jnp.float8_e4m3fn),
        tpu_info=_tpu_info(),
        target_block_size=64,
    )
    strict_lower = jnp.zeros((chunk, chunk), dtype=jnp.float32)
    rhs_np = np.ones((chunk, 2), dtype=np.float32)
    rhs_np[0, 0] = np.nan
    if chunk > 64:
      rhs_np[64, 0] = np.nan
    got = np.asarray(
        self._solve_block_doubling(
            solver, {0: strict_lower}, {0: jnp.asarray(rhs_np)}
        )[0]
    )
    self.assertTrue(np.isnan(got[0, 0]))
    if chunk > 64:
      self.assertTrue(np.isnan(got[64, 0]))
    self.assertTrue(np.all(np.isfinite(got[:, 1])))
    np.testing.assert_allclose(got[:, 1], 1.0, rtol=1e-2)


if __name__ == "__main__":
  absltest.main()
