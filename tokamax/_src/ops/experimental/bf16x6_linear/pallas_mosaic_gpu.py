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
"""Hopper SM90 Pallas Mosaic GPU kernel for BF16x6 frozen linear projections."""

# Dimensions.
#   M       collapsed leading batch/sequence extent
#   N       output feature extent of the current GEMM
#   K       contraction extent of the current GEMM
#   tm, tn  per-warpgroup output tile extents along M and N
#   cta_tm  per-CTA M extent (groups * tm)
#   tk      contraction tile extent along K
#   nm, nn  grid extents: nm = M // cta_tm, nn = N // tn
#   nk      K-loop steps: nk = K // tk
#   epi_tm, epi_tn  epilogue TMA store tile extents along M and N

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import mosaic_gpu as gpu

from tokamax._src.ops.experimental.bf16x6_common import (
  LIMBS,
  matmul_bf16_schedule,
  split_bf16_limbs,
  terms,
  tma_swizzle_transforms,
)
from tokamax._src.ops.experimental.bf16x6_linear import policy


class PackedWeight(NamedTuple):
  """Immutable three-limb BF16 representation of a row-major FP32 [N, K] weight."""

  hi: jax.Array
  mid: jax.Array
  lo: jax.Array

  @property
  def shape(self) -> tuple[int, int]:
    return self.hi.shape


@jax.jit
def pack_matrix(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Splits a 2D FP32 matrix into three BF16 residual limb arrays."""
  return split_bf16_limbs(x, explicit=True)


@jax.jit
def pack_weight(weight: jax.Array) -> PackedWeight:
  """Pre-packs a frozen FP32 [N, K] weight into three BF16 limb planes."""
  if weight.ndim != 2 or min(weight.shape) <= 0 or weight.dtype != jnp.float32:
    raise ValueError("Expected a positive 2D FP32 [N, K] weight.")
  return PackedWeight(*split_bf16_limbs(weight, explicit=True))


def linear_gemm(
  a_limbs: tuple[jax.Array, jax.Array, jax.Array],
  b_limbs: tuple[jax.Array, jax.Array, jax.Array],
  bias: jax.Array | None,
  *,
  transpose_rhs: bool,
  config: policy.Config,
) -> jax.Array:
  """Computes FP32 A @ B^T (+ bias) or A @ B from 3-limb BF16 matrices on SM90."""
  M, K = a_limbs[0].shape
  if transpose_rhs:
    N, _ = b_limbs[0].shape
  else:
    _, N = b_limbs[0].shape
  policy.validate_tile_divisibility(M, N, K, config)

  tm = config.tile_m
  tn = config.tile_n
  tk = config.tile_k
  cta_tm = config.cta_tile_m
  epi_tm = config.epi_tile_m
  epi_tn = config.epi_tile_n
  groups = config.groups
  nm = M // cta_tm
  nn = N // tn
  nk = K // tk
  eff_stages = min(config.num_stages, nk)
  schedule = terms(config.rounds)

  lhs_transforms = tma_swizzle_transforms(tk, itemsize=2)
  rhs_minor = tk if transpose_rhs else tn
  rhs_transforms = tma_swizzle_transforms(rhs_minor, itemsize=2)
  out_transforms = tma_swizzle_transforms(epi_tn, itemsize=4)

  lhs_spec = gpu.BlockSpec(
    block_shape=(cta_tm, tk),
    index_map=lambda k_i: (0, k_i),
    transforms=lhs_transforms,
  )
  rhs_spec = gpu.BlockSpec(
    block_shape=(tn, tk) if transpose_rhs else (tk, tn),
    index_map=(lambda k_i: (0, k_i))
    if transpose_rhs
    else (lambda k_i: (k_i, 0)),
    transforms=rhs_transforms,
  )
  in_specs = [lhs_spec] * LIMBS + [rhs_spec] * LIMBS

  out_smem_spec = gpu.SMEM(
    (groups, epi_tm, epi_tn), jnp.float32, transforms=out_transforms
  )
  has_bias = bias is not None
  scratch: list[object] = [out_smem_spec]
  if has_bias:
    # One bias slot/barrier per compute warpgroup avoids cross-WG sync hazards.
    scratch.extend(
      [
        gpu.SMEM((groups, tn), jnp.float32),
        gpu.Barrier(num_barriers=groups),
      ]
    )

  def run_tile(lin_i, *args):
    # Inputs.
    a_hbm_refs = args[:LIMBS]  # 3x [M, K] bf16  full arrays
    b_hbm_refs = args[
      LIMBS : 2 * LIMBS
    ]  # 3x [N, K] or [K, N] bf16  full arrays
    cursor = 2 * LIMBS
    bias_hbm_ref = args[cursor] if has_bias else None  # [N] f32  full array
    if has_bias:
      cursor += 1
    # Outputs.
    out_hbm_ref = args[cursor]  # [M, N] f32  full array
    # Scratch.
    out_smem_ref = args[cursor + 1]  # [groups, epi_tm, epi_tn] f32  SMEM
    bias_smem_ref = args[cursor + 2] if has_bias else None  # [groups, tn] f32
    bias_bar = args[cursor + 3] if has_bias else None

    m_i, n_i = gpu.planar_snake(
      lin_i, (nm, nn), minor_dim=0, tile_width=config.grid_tile_width
    )
    wg_i = lax.axis_index("wg")
    m_cta = pl.ds(m_i * cta_tm, cta_tm)
    n_cta = pl.ds(n_i * tn, tn)

    def context(eval_pipeline):
      if has_bias:
        # Overlap the 1D bias TMA fetch with the entire K reduction pipeline.
        gpu.copy_gmem_to_smem(
          bias_hbm_ref.at[n_cta], bias_smem_ref.at[wg_i], bias_bar.at[wg_i]
        )
      zero = gpu.layout_cast(jnp.zeros((tm, tn), jnp.float32), gpu.Layout.WGMMA)
      acc = eval_pipeline(zero)
      if has_bias:
        gpu.barrier_wait(bias_bar.at[wg_i])
        b_vec = gpu.load(
          bias_smem_ref.at[wg_i], layout=gpu.Layout.WGMMA.reduce(0)
        )
        acc = acc + lax.broadcast_in_dim(b_vec, (tm, tn), (1,))

      m_base = m_i * cta_tm + wg_i * tm
      n_base = n_i * tn
      for epi_mi in range(tm // epi_tm):
        m_slice = slice(epi_mi * epi_tm, (epi_mi + 1) * epi_tm)
        m_dst = pl.ds(m_base + epi_mi * epi_tm, epi_tm)
        for epi_ni in range(tn // epi_tn):
          n_slice = slice(epi_ni * epi_tn, (epi_ni + 1) * epi_tn)
          n_dst = pl.ds(n_base + epi_ni * epi_tn, epi_tn)
          out_smem_ref.at[wg_i][...] = acc[m_slice, n_slice]
          gpu.commit_smem()
          gpu.copy_smem_to_gmem(
            out_smem_ref.at[wg_i], out_hbm_ref.at[m_dst, n_dst]
          )
          gpu.wait_smem_to_gmem(0)

    def step(
      indices,
      # Inputs (SMEM pipeline slots + register carry).
      *smem_and_carry,  # 3x [cta_tm, tk] bf16, 3x [tn|tk, tk|tn] bf16, [tm, tn] f32
    ):
      del indices
      a_smem_refs = smem_and_carry[:LIMBS]
      b_smem_refs = smem_and_carry[LIMBS : 2 * LIMBS]
      carry = smem_and_carry[2 * LIMBS]
      wg_m = pl.ds(wg_i * tm, tm)
      a_wg_refs = tuple(ref.at[wg_m, :] for ref in a_smem_refs)
      # Each K-tile accumulates its 6 BF16 products from zero FP32 before outer sum.
      partial = matmul_bf16_schedule(
        a_wg_refs, b_smem_refs, (tm, tn), schedule, transpose_rhs=transpose_rhs
      )
      return carry + partial

    pipeline = gpu.emit_pipeline_warp_specialized(
      step,
      grid=(nk,),
      max_concurrent_steps=eff_stages,
      num_compute_wgs=groups,
      memory_registers=config.memory_registers,
      wg_axis="wg",
      compute_context=context,
      in_specs=in_specs,
    )
    a_slices = tuple(ref.at[m_cta, :] for ref in a_hbm_refs)
    b_slices = tuple(
      ref.at[n_cta, :] if transpose_rhs else ref.at[:, n_cta]
      for ref in b_hbm_refs
    )
    pipeline(*a_slices, *b_slices)

  total_tiles = nm * nn
  if config.resident_ctas is None:

    def kernel(*args):
      run_tile(lax.axis_index("tile"), *args)

    mesh = {"grid": (total_tiles,), "grid_names": ("tile",)}
  else:

    def kernel(*args):
      @gpu.nd_loop((total_tiles,), collective_axes="worker")
      def _jobs(info):
        (lin_i,) = info.index
        run_tile(lin_i, *args)

    mesh = {
      "grid": (min(config.resident_ctas, total_tiles),),
      "grid_names": ("worker",),
    }
  mesh.update(num_threads=groups + 1, thread_name="wg")
  params = gpu.CompilerParams(approx_math=False)
  inputs = (*a_limbs, *b_limbs, *((bias,) if has_bias else ()))
  return gpu.kernel(
    kernel,
    out_type=jax.ShapeDtypeStruct((M, N), jnp.float32),
    scratch_types=scratch,
    compiler_params=params,
    **mesh,
  )(*inputs)
