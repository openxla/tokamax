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
import collections
import dataclasses
import inspect
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src import config
from tokamax._src import mosaic_tpu
from tokamax._src import test_utils
from tokamax._src.ops.gmm_v2 import gmm_v2
from tokamax._src.ops.gmm_v2 import tgmm_v2
from tokamax._src.ops.gmm_v2 import util

import pytest

jax.config.parse_flags_with_absl()


_GroupConfig = collections.namedtuple(
    "_GroupConfig", ["num_groups", "group_offset", "num_local_groups"]
)

get_group_sizes = util.get_group_sizes
quantize_tensor = util.quantize_tensor


def reference_gmm(
    lhs: jax.Array,  # [m, k]
    rhs: jax.Array,  # [num_groups, k, n]
    group_sizes: jax.Array,  # [num_groups]
    rhs_scale: jax.Array | None = None,
    rhs_bias: jax.Array | None = None,
    partial_sum: jax.Array | None = None,  # [m, n]
    group_offset: jax.Array | None = None,  # int32[1]
    lhs_scale: jax.Array | None = None,
    rhs_contract_scale: jax.Array | None = None,  # [num_groups, 1, k]
):
  num_tokens = lhs.shape[0]
  num_groups, in_size, out_size = rhs.shape
  assert num_groups > 0, f"rhs must have at least 1 group, got {num_groups}"
  assert lhs.shape[1] == in_size

  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  elif jnp.isscalar(group_offset):
    assert group_offset.size == 1
    if jnp.isscalar(group_offset):
      group_offset = group_offset[None]

  if rhs_scale is not None:
    num_blocks = rhs_scale.shape[1]
  else:
    num_blocks = 1
  block_size = in_size // num_blocks

  start = 0
  gmm_out = []
  for global_group in range(group_sizes.size):
    group_size = group_sizes[global_group]

    group = global_group - group_offset[0]
    end = min(start + group_size, num_tokens)
    group_size = end - start
    if 0 <= group and group < num_groups:
      lhs_slice = lhs[start:end]
      rhs_slice = rhs[group]

      out = jnp.array(0.0, dtype=jnp.float32)
      for block in range(num_blocks):
        block_start = block * block_size
        block_end = block_start + block_size
        lhs_block = lhs_slice[:, block_start:block_end].astype(jnp.float32)
        if rhs_contract_scale is not None:
          cs = rhs_contract_scale.reshape(num_groups, 1, in_size)
          lhs_block = lhs_block * cs[group, :, block_start:block_end].astype(
              jnp.float32
          )
        rhs_block = rhs_slice[block_start:block_end, :].astype(jnp.float32)

        acc = jnp.einsum("bd,dh->bh", lhs_block, rhs_block)
        if rhs_scale is not None:
          acc *= rhs_scale[group][block]
        out += acc
      if lhs_scale is not None and group_size > 0:
        lhs_s = (
            lhs_scale
            if lhs_scale.shape == (1, 1)
            else lhs_scale[start:end].reshape(int(group_size), -1)[:, :1]
        )
        out *= lhs_s
      if rhs_bias is not None:
        out = out + rhs_bias[group]
      if partial_sum is not None:
        out = out + partial_sum[start:end]
    else:
      out = jnp.zeros((group_size, out_size), dtype=lhs.dtype)

    gmm_out.append(out.astype(lhs.dtype))
    start = end

  return jnp.concat(gmm_out, axis=0)


# For TGMM quantized case, we want the reference to use the most accurate
# computation of what the kernel is asked to compute
# (f32 and highest precision) as opposed to the hardware-mirroring way
# (reference also does native fp8 dot_general) which we measure noise against
# noise.
def reference_tgmm(
    lhs,  # [k, m]
    rhs,  # [m, n]
    group_sizes,  # [num_groups]
    # num_actual_groups comes from weights.shape[0]
    num_actual_groups,  # int32
    rhs_scale: jax.Array | None = None,
    # group_offset is obtained from
    # jnp.arange(0, num_experts, num_experts_per_shard)
    group_offset=None,
    out_dtype: jnp.dtype | None = None,
    lhs_scale: jax.Array | None = None,
):  # [num_groups, k, n]
  # Compute lhs[:, sizes[i-1]:sizes[i]] @ rhs[sizes[i-1]:sizes[i], :]
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  elif jnp.isscalar(group_offset):
    assert group_offset.size == 1
    if jnp.isscalar(group_offset):
      group_offset = group_offset[None]

  assert group_sizes.size >= int(group_offset[0]) + num_actual_groups, (
      f"group_sizes.size ({group_sizes.size}) must be >= "
      f"group_offset ({int(group_offset[0])}) + num_actual_groups "
      f"({num_actual_groups})"
  )

  start = 0
  out = []
  for global_group in range(group_sizes.size):
    group_size = group_sizes[global_group]
    group = global_group - group_offset[0]
    end = start + group_size
    if 0 <= group and group < num_actual_groups:
      if rhs_scale is None and lhs_scale is None:
        out.append(lhs[:, start:end] @ rhs[start:end, :])
      else:
        partial = jax.lax.dot_general(
            lhs[:, start:end].astype(jnp.float32),
            rhs[start:end, :].astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
        )
        if lhs_scale is not None:
          # lhs_scale.shape is (1, 1, K) (pooled) or (num_actual_groups, 1, K).
          lhs_scale_idx = 0 if lhs_scale.shape[0] == 1 else group
          partial *= lhs_scale[lhs_scale_idx].reshape(-1, 1)  # shape [K, 1]
        if rhs_scale is not None:
          # rhs_scale.shape is (1, 1, N) (pooled) or (num_actual_groups, 1, N).
          rhs_scale_idx = 0 if rhs_scale.shape[0] == 1 else group
          partial *= rhs_scale[rhs_scale_idx]  # shape [1, N]
        output_dtype = out_dtype if out_dtype is not None else lhs.dtype
        out.append(partial.astype(output_dtype))
    start = end
  return jnp.stack(out)


# Default per-dtype tolerances, mirroring
# jax._src.public_test_util._default_tolerance. Extend this map if a new output
# dtype is introduced into a default-tolerance assertion.
_DTYPE_TOL = {
    jnp.dtype(jnp.bfloat16): 1e-1,
    jnp.dtype(jnp.float32): 5e-1,
}


def _lookup_tol(dtype):
  key = jnp.dtype(dtype)
  if key not in _DTYPE_TOL:
    raise KeyError(
        f"No default tolerance for dtype {key!r}. "
        "Add it to _DTYPE_TOL or pass explicit atol/rtol."
    )
  return _DTYPE_TOL[key]


def assert_arrays_all_close(actual, desired, *, atol=None, rtol=None):
  if atol is None:
    atol = max(_lookup_tol(actual.dtype), _lookup_tol(desired.dtype))
  if rtol is None:
    rtol = max(_lookup_tol(actual.dtype), _lookup_tol(desired.dtype))
  chex.assert_trees_all_close(actual, desired, atol=atol, rtol=rtol)


def _poison_vmem_all_cores(num_rows: int = 8192) -> None:
  """Fills VMEM scratch across all cores with NaNs to expose stale reads."""
  num_cores = pltpu.get_tpu_info().num_cores

  def _kernel(out_ref, scratch_ref):
    scratch_ref[...] = jnp.full(scratch_ref.shape, jnp.nan, jnp.float32)
    core_id = jax.lax.axis_index("core")
    pltpu.sync_copy(scratch_ref.at[:8, :], out_ref.at[core_id])

  out = pl.kernel(
      _kernel,
      out_type=pltpu.HBM((num_cores, 8, 128), jnp.float32),
      scratch_types=[pltpu.VMEM((num_rows, 128), jnp.float32)],
      mesh=pltpu.TensorCoreMesh(axis_name="core"),
  )()
  jax.block_until_ready(out)


def _reference_fill_metadata(
    group_sizes, group_offset, size_group, tile_m, sublane, max_num_gm
):
  """Python copy of fill_metadata's walk over every group from group 0."""
  group_ids = [-1] * max_num_gm
  m_offsets = [-1] * (max_num_gm + 1)
  m_offsets[0] = 0
  num_gm = 0
  start = 0
  for lhs_group_id in range(group_offset + size_group):
    size = int(group_sizes[lhs_group_id])
    end = start + size
    if size > 0 and lhs_group_id >= group_offset:
      curr_num_gm = math.ceil((size + start % sublane) / tile_m)
      curr = start
      for tm_id in range(num_gm, num_gm + curr_num_gm):
        tm_size = min(tile_m - curr % sublane, end - curr)
        group_ids[tm_id] = lhs_group_id - group_offset
        m_offsets[tm_id] = curr
        m_offsets[tm_id + 1] = curr + tm_size
        curr += tm_size
      num_gm += curr_num_gm
    start = end
  return num_gm, group_ids, m_offsets


def _run_fill_metadata(group_sizes, group_offset, cfgs, max_num_gm):
  """Runs gmm_v2.fill_metadata in a kernel and returns its outputs."""

  def kernel(
      group_sizes_ref, group_offset_ref, num_gm_ref, group_id_ref, m_offset_ref
  ):
    # Sentinels, so that a stray or missing write shows up in the comparison.
    for i in range(max_num_gm):
      group_id_ref[i] = -1
    for i in range(max_num_gm + 1):
      m_offset_ref[i] = -1
    metadata_ref = gmm_v2.MetadataRef(
        gm_id_to_group_id=group_id_ref, gm_id_to_m_offset=m_offset_ref
    )
    num_gm_ref[0] = gmm_v2.fill_metadata(
        group_sizes_ref, group_offset_ref, metadata_ref, cfgs=cfgs
    )

  smem = pl.BlockSpec(memory_space=pltpu.SMEM)
  return pl.pallas_call(
      kernel,
      out_shape=(
          jax.ShapeDtypeStruct((1,), jnp.int32),
          jax.ShapeDtypeStruct((max_num_gm,), jnp.int32),
          jax.ShapeDtypeStruct((max_num_gm + 1,), jnp.int32),
      ),
      in_specs=[smem, smem],
      out_specs=(smem, smem, smem),
  )(group_sizes, group_offset)


class GmmTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[16, 32],
      has_bias=[True],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_basic(
      self, batch_size, in_size, out_size, num_groups, has_bias, group_offset
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    k0, k1, k2 = jax.random.split(key, 3)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          k2, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs, group_sizes, rhs_bias=rhs_bias, group_offset=group_offset
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    assert_arrays_all_close(actual, expected)

  def test_group_offset_python_int(self):
    # Under `jax.disable_jit()` the kernel entry runs untraced and can receive
    # `group_offset` as a Python int. Reproduce that by tracing the unwrapped
    # body inside an outer jit, then compare with an int32[1].
    batch_size, in_size, out_size, num_groups = 128, 512, 512, 4
    group_offset = 1
    num_local_groups = num_groups - group_offset
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    out_grad = jax.random.normal(k2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)

    def run(lhs, rhs, out_grad, group_offset):
      out = inspect.unwrap(gmm_v2.gmm_v2)(
          lhs, rhs, group_sizes, group_offset=group_offset
      )
      drhs = inspect.unwrap(tgmm_v2.tgmm_v2)(
          lhs,
          out_grad,
          group_sizes,
          num_local_groups,
          group_offset=group_offset,
          preferred_element_type=jnp.bfloat16,
      )
      return out, drhs

    def run_with_python_int(lhs, rhs, out_grad):
      return run(lhs, rhs, out_grad, group_offset)

    expected = jax.jit(run)(
        lhs, rhs, out_grad, jnp.array([group_offset], dtype=jnp.int32)
    )
    actual = jax.jit(run_with_python_int)(lhs, rhs, out_grad)
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.product(
      batch_size=[73, 117],
      disable_multi_core_mode=[False, True],
  )
  def test_gmm_unaligned_m(self, batch_size, disable_multi_core_mode):
    in_size = 512
    out_size = 512
    num_groups = 16

    key = jax.random.key(0)
    k0, k1 = jax.random.split(key, 2)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    expected = reference_gmm(lhs, rhs, group_sizes)

    with config.disable_multi_core_mode(disable_multi_core_mode):
      actual = gmm_v2.gmm_v2(lhs, rhs, group_sizes)

    self.assertEqual(actual.shape, (batch_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[16],
      has_bias=[True],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_partial_sum(
      self, batch_size, in_size, out_size, num_groups, has_bias, group_offset
  ):
    """Tests the fused residual add, including its interaction with bias."""
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    k0, k1, k2, k3 = jax.random.split(key, 4)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          k2, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )
    partial_sum = jax.random.normal(
        k3, (batch_size, out_size), dtype=jnp.bfloat16
    )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        partial_sum=partial_sum,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        partial_sum=partial_sum,
        group_offset=group_offset,
    )

    assert_arrays_all_close(actual, expected)

  def test_gmm_partial_sum_matches_unfused_add(self):
    """A partial sum must be equivalent to adding it after an unfused GMM."""
    batch_size, in_size, out_size, num_groups = 128, 512, 512, 16
    key = jax.random.key(0)
    k0, k1, k2 = jax.random.split(key, 3)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    partial_sum = jax.random.normal(
        k2, (batch_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    fused = gmm_v2.gmm_v2(lhs, rhs, group_sizes, partial_sum=partial_sum)
    unfused = gmm_v2.gmm_v2(lhs, rhs, group_sizes) + partial_sum

    assert_arrays_all_close(fused, unfused)

  @parameterized.parameters(False, True)
  def test_gmm_tile_fn_receives_tiling_request(self, use_partial_sum):
    """A custom `tile_info` callback is called with a `TilingRequest`."""
    batch_size, in_size, out_size, num_groups = 128, 512, 512, 16
    key = jax.random.key(0)
    k0, k1, k2 = jax.random.split(key, 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    partial_sum = None
    if use_partial_sum:
      partial_sum = jax.random.normal(
          k2, (batch_size, out_size), dtype=jnp.bfloat16
      )
    group_sizes = get_group_sizes(batch_size, num_groups)
    vmem_limit_bytes = 32 * 1024 * 1024

    requests = []

    def tile_fn(req):
      requests.append(req)
      return gmm_v2.calculate_tiling_from_request(req)

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        partial_sum=partial_sum,
        tile_info=tile_fn,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    self.assertNotEmpty(requests)
    req = requests[0]
    self.assertIsInstance(req, gmm_v2.TilingRequest)
    self.assertEqual(req.dims.size_k, in_size)
    self.assertEqual(req.dims.size_n, out_size)
    self.assertEqual(req.vmem_limit_bytes, vmem_limit_bytes)
    self.assertIsNone(req.fuse_act)
    self.assertEqual(req.has_partial_sum, use_partial_sum)
    expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes, partial_sum=partial_sum)
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[73, 117],
      out_size=[255, 512],
  )
  def test_gmm_partial_sum_unaligned(self, batch_size, out_size):
    """Covers padding of the partial sum."""
    in_size, num_groups = 512, 16
    key = jax.random.key(0)
    k0, k1, k2 = jax.random.split(key, 3)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    partial_sum = jax.random.normal(
        k2, (batch_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = reference_gmm(lhs, rhs, group_sizes, partial_sum=partial_sum)
    actual = gmm_v2.gmm_v2(lhs, rhs, group_sizes, partial_sum=partial_sum)

    self.assertEqual(actual.shape, (batch_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      weight_dtype=[jnp.int8],
      block_size=[256],
      group_offset=[0],
  )
  def test_gmm_activation_weight_quantized_partial_sum(
      self, weight_dtype, block_size, group_offset
  ):
    """Quantized weights and lhs, with a bf16 partial sum carried in."""
    batch_size, in_size, out_size, num_groups = 256, 1024, 512, 16
    num_local_groups = num_groups - group_offset
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        k1, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    partial_sum = jax.random.uniform(
        k2, (batch_size, out_size), jnp.bfloat16, -1, 1
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    # Rows of non-local groups are zero, with or without a partial sum.
    first_local_row = int(jnp.sum(group_sizes[:group_offset]))
    is_local_row = jnp.arange(batch_size)[:, None] >= first_local_row
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    kwargs = dict(
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.bfloat16,
    )
    fused = gmm_v2.gmm_v2(
        lhs, rhs_q, group_sizes, partial_sum=partial_sum, **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    unfused = gmm_v2.gmm_v2(lhs, rhs_q, group_sizes, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    expected = jnp.where(is_local_row, unfused + partial_sum, 0)

    assert_arrays_all_close(fused, expected)

  def test_gmm_partial_sum_unsupported(self):
    lhs = jnp.zeros((128, 512), jnp.bfloat16)
    rhs = jnp.zeros((16, 512, 512), jnp.bfloat16)
    group_sizes = get_group_sizes(128, 16)
    partial_sum = jnp.zeros((128, 512), jnp.bfloat16)

    with self.assertRaisesRegex(NotImplementedError, "fuse_act"):
      gmm_v2.gmm_v2(
          lhs,
          jnp.zeros((16, 512, 1024), jnp.bfloat16),
          group_sizes,
          partial_sum=partial_sum,
          fuse_act="silu",
      )
    with config.disable_multi_core_mode(True):
      with self.assertRaisesRegex(
          NotImplementedError, "disable_multi_core_mode"
      ):
        gmm_v2.gmm_v2(lhs, rhs, group_sizes, partial_sum=partial_sum)
    with self.assertRaisesRegex(ValueError, "must match output dtype"):
      gmm_v2.gmm_v2(
          lhs, rhs, group_sizes, partial_sum=partial_sum.astype(jnp.float32)
      )

  @parameterized.parameters(500, 512)
  def test_partial_sum_is_accumulated_in_place(self, n):
    """The partial sum must be aliased to the output rather than copied.

    Removing the extra HBM round-trip is the point of the feature. If the
    aliasing silently stops being emitted the numerics still pass, so assert it
    directly.
    """
    m, k, num_groups = 512, 512, 8
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (m, k), dtype=jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(m, num_groups)
    partial_sum = jnp.zeros((m, n), jnp.bfloat16)

    plain = jax.jit(gmm_v2.gmm_v2)
    plain_text = plain.lower(lhs, rhs, group_sizes).compile().as_text()
    # `as_text` is typed as optional; an empty program would make the control
    # below pass vacuously, so fail loudly instead of defaulting to "".
    assert plain_text is not None
    self.assertEqual(
        plain_text.count("output_to_operand_aliasing"),
        0,
        "control failed: a GMM with no partial sum has nothing to alias, so "
        "the counter is not measuring what this test claims",
    )

    for has_pad_ref in sorted({gmm_v2.HAS_PAD_REF, False}):
      jax.clear_caches()
      with mock.patch.object(gmm_v2, "HAS_PAD_REF", has_pad_ref):
        fused = jax.jit(
            lambda l, r, g, p: gmm_v2.gmm_v2(l, r, g, partial_sum=p)
        )
        fused_text = (
            fused.lower(lhs, rhs, group_sizes, partial_sum).compile().as_text()
        )
      assert fused_text is not None
      self.assertGreater(
          fused_text.count("output_to_operand_aliasing"),
          0,
          "the partial sum was not aliased to the output",
      )
      if has_pad_ref:
        self.assertNotIn("pad(", fused_text)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[16],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_transpose_rhs(
      self, batch_size, in_size, out_size, num_groups, group_offset
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    k0, k1 = jax.random.split(key, 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    # When transpose_rhs=True, rhs shape is
    # (num_local_groups, out_size, in_size)
    rhs = jax.random.normal(
        k1, (num_local_groups, out_size, in_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array(group_offset, dtype=jnp.int32)

    # Reference expects un-transposed RHS (num_local_groups, in_size, out_size)
    rhs_ref = jnp.swapaxes(rhs, 1, 2)
    expected = reference_gmm(
        lhs, rhs_ref, group_sizes, group_offset=group_offset_arr
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        group_offset=group_offset_arr,
        transpose_rhs=True,
    )

    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[1024],
      out_size=[512],
      num_groups=[8],
      tile_k=[256],
      transpose_rhs=[False, True],
      group_offset=[0],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  @pytest.mark.long
  def test_gmm_multi_k_partial_bucket(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      tile_k,
      transpose_rhs,
      group_offset,
      dtype,
  ):
    """Tests multi-K contraction (num_k > 1) with partial M-buckets."""
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    k0, k1 = jax.random.split(key, 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=dtype)
    if transpose_rhs:
      rhs = jax.random.normal(
          k1, (num_local_groups, out_size, in_size), dtype=dtype
      )
      rhs_ref = jnp.swapaxes(rhs, 1, 2)
    else:
      rhs = jax.random.normal(
          k1, (num_local_groups, in_size, out_size), dtype=dtype
      )
      rhs_ref = rhs

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs_ref, group_sizes, group_offset=group_offset_arr
    )

    tile_info = gmm_v2.TileSizes(
        tile_m=256,
        tile_k=tile_k,
        tile_n=min(out_size, 512),
        bucket_base=64,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        group_offset=group_offset_arr,
        tile_info=tile_info,
        transpose_rhs=transpose_rhs,
    )

    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      bucket_base=[64, 128],
      num_buckets=[1, 2, 4],
  )
  def test_select_bucket_idx_exact_multiple(self, bucket_base, num_buckets):
    """Row counts that are exact multiples of bucket_base select their bucket.

    Bucket i covers bucket_base * (i + 1) rows, so a group of `rows` rows must
    select bucket ceil(rows / bucket_base) - 1, not the next larger one.

    Args:
      bucket_base: Number of rows in the smallest bucket.
      num_buckets: Number of buckets, i.e. tile_m // bucket_base.
    """
    branches = [lambda i=i: jnp.int32(i) for i in range(num_buckets)]

    @jax.jit
    def selected_bucket(m_end_local):
      # Mirrors inner_kernel: the index feeds lax.switch over the buckets.
      bucket_idx = gmm_v2.select_bucket_idx(m_end_local, bucket_base)
      return bucket_idx, jax.lax.switch(bucket_idx, branches)

    for multiple in range(1, num_buckets + 1):
      rows = multiple * bucket_base
      expected = math.ceil(rows / bucket_base) - 1
      with self.subTest(rows=rows):
        bucket_idx, selected = selected_bucket(jnp.int32(rows))
        self.assertEqual(int(bucket_idx), expected)
        self.assertEqual(int(selected), expected)

  def test_select_bucket_idx_not_multiple(self):
    bucket_base = 64
    for rows in (1, 63, 65, 127, 129, 255):
      expected = math.ceil(rows / bucket_base) - 1
      with self.subTest(rows=rows):
        self.assertEqual(
            int(gmm_v2.select_bucket_idx(jnp.int32(rows), bucket_base)),
            expected,
        )

  @parameterized.named_parameters(
      # name, num_groups, size_group, group_offset, tile_m, sublane, pattern
      ("offset_0", 16, 16, 0, 128, 16, "random"),
      ("offset_1", 64, 8, 1, 128, 16, "random"),
      ("offset_7", 64, 8, 7, 32, 8, "random"),
      ("offset_8", 64, 8, 8, 128, 16, "random"),
      ("offset_13", 64, 8, 13, 32, 16, "random"),
      ("last_shard", 64, 8, 56, 128, 16, "random"),
      ("empty_before_offset", 64, 8, 21, 32, 16, "empty_before"),
      ("empty_local_groups", 64, 8, 21, 32, 16, "empty_local"),
      ("ep16_384_last_shard", 384, 24, 360, 128, 16, "random"),
      ("ep8_512_last_shard", 512, 64, 448, 256, 16, "random"),
      ("offset_451", 512, 61, 451, 32, 8, "random"),
  )
  def test_fill_metadata_matches_reference(
      self, num_groups, size_group, group_offset, tile_m, sublane, pattern
  ):
    """The metadata matches a walk over every group from group 0.

    Covers small, large and odd offsets, and empty groups before the offset and
    in the local groups, whose sizes still leave the next group's start off a
    sublane boundary.

    Args:
      num_groups: Number of lhs groups.
      size_group: Number of local groups.
      group_offset: First local group.
      tile_m: Rows per gm tile.
      sublane: Rows per lhs sublane.
      pattern: How group sizes are drawn.
    """
    rng = np.random.default_rng(num_groups + group_offset)
    group_sizes = rng.integers(1, 3 * tile_m, num_groups)
    group_sizes[rng.random(num_groups) < 0.3] = 0
    if pattern == "empty_before":
      group_sizes[:group_offset] = 0
    elif pattern == "empty_local":
      group_sizes[group_offset : group_offset + size_group] = 0
    group_sizes = group_sizes.astype(np.int32)

    size_m = max(math.ceil(int(group_sizes.sum()) / sublane), 1) * sublane
    max_num_gm = size_group + math.ceil(size_m / tile_m) - 1
    input_cfgs = gmm_v2.InputConfigs(
        quant_dtype=None,
        quant_block_size=None,
        dtype=jnp.dtype(jnp.bfloat16),
    )
    cfgs = gmm_v2.GmmConfigs(
        tiles=gmm_v2.TileSizes(
            tile_m=tile_m, tile_k=128, tile_n=128, bucket_base=tile_m
        ),
        dims=gmm_v2.Dimensions(
            size_m=size_m,
            size_k=128,
            size_n=128,
            size_group=size_group,
            size_lhs_group=num_groups,
            size_lhs_sublane=sublane,
        ),
        lhs_cfgs=input_cfgs,
        rhs_cfgs=input_cfgs,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=jnp.dtype(jnp.float32),
        zero_init=False,
        fuse_act=None,
    )

    num_gm, group_ids, m_offsets = _run_fill_metadata(
        jnp.asarray(group_sizes),
        jnp.array([group_offset], jnp.int32),
        cfgs,
        max_num_gm,
    )
    exp_num_gm, exp_group_ids, exp_m_offsets = _reference_fill_metadata(
        group_sizes, group_offset, size_group, tile_m, sublane, max_num_gm
    )
    self.assertEqual(int(num_gm[0]), exp_num_gm)
    np.testing.assert_array_equal(np.asarray(group_ids), exp_group_ids)
    np.testing.assert_array_equal(np.asarray(m_offsets), exp_m_offsets)

  @parameterized.parameters(False, True)
  def test_tgmm_tile_fn_receives_tiling_request(self, use_partial_sum):
    """A custom `tile_info` callback is called with a `TgmmTilingRequest`."""
    batch_size, in_size, out_size, num_groups = 256, 1024, 1024, 16
    key = jax.random.key(0)
    key1, key2, key3 = jax.random.split(key, 3)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    partial_sum = None
    if use_partial_sum:
      partial_sum = jax.random.normal(
          key3, (num_groups, in_size, out_size), dtype=jnp.bfloat16
      )
    group_sizes = get_group_sizes(batch_size, num_groups)
    vmem_limit_bytes = 32 * 1024 * 1024

    requests = []

    def tile_fn(req):
      requests.append(req)
      return tgmm_v2.calculate_tgmm_tiling_from_request(req)

    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_groups,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=tile_fn,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    self.assertNotEmpty(requests)
    req = requests[0]
    self.assertIsInstance(req, tgmm_v2.TgmmTilingRequest)
    self.assertEqual(req.dims.size_k, in_size)
    self.assertEqual(req.dims.size_n, out_size)
    self.assertEqual(req.vmem_limit_bytes, vmem_limit_bytes)
    self.assertEqual(req.out_dtype, jnp.bfloat16)
    self.assertEqual(req.acc_dtype, jnp.float32)
    self.assertEqual(req.has_partial_sum, use_partial_sum)
    expected = reference_tgmm(
        lhs.swapaxes(0, 1), grad, group_sizes, num_groups
    )
    if use_partial_sum:
      expected = expected + partial_sum
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      rows_per_group=[64, 128, 192, 256],
      transpose_rhs=[False, True],
  )
  def test_gmm_equal_groups_exact_bucket_multiple(
      self, rows_per_group, transpose_rhs
  ):
    """Equal group sizes that are exact multiples of bucket_base."""
    num_groups = 8
    in_size = 512
    out_size = 512
    batch_size = rows_per_group * num_groups
    key = jax.random.key(0)
    k0, k1 = jax.random.split(key, 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = jnp.full((num_groups,), rows_per_group, dtype=jnp.int32)
    expected = reference_gmm(lhs, rhs, group_sizes)

    if transpose_rhs:
      rhs = jnp.swapaxes(rhs, 1, 2)
    tile_info = gmm_v2.TileSizes(
        tile_m=256,
        tile_k=in_size,
        tile_n=out_size,
        bucket_base=64,
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        tile_info=tile_info,
        transpose_rhs=transpose_rhs,
    )

    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[5, 16],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_tgmm_basic(
      self, batch_size, in_size, out_size, num_groups, group_offset
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    )  # [m, k]
    grad = jax.random.normal(
        key2, (batch_size, out_size), dtype=jnp.bfloat16
    )  # [m, n]
    group_sizes = get_group_sizes(batch_size, num_groups)
    # if batch_size=128, num_groups=3, an example group_size is
    # group_sizes=Array([14, 14, ..., 7]).
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)  # [k, m]
    expected = reference_tgmm(
        lhs_t, grad, group_sizes, num_local_groups, group_offset=group_offset
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_local_groups, group_offset)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    # diff = jnp.abs(expected - actual)
    # max_diff_idx = jnp.unravel_index(jnp.argmax(diff), diff.shape)
    # print(f"Output max diff: {jnp.max(diff)} at index {max_diff_idx}")
    # print(f"Output mean diff: {jnp.mean(jnp.abs(expected - actual))}")
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128, 256],
      in_size=[255],
      out_size=[255],
      num_groups=[16],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_tgmm_implicit_padding(
      self, batch_size, in_size, out_size, num_groups, group_offset
  ):
    # Test the case where there is implicit padding in the dim size_k (in_size)
    # and size_n (out_size).
    # Notice that tile_n and tile_k are aligned to the num_lanes in
    # calculate_tgmm_tiling.
    # The output shape is [num_groups, size_k, aligned_n] but there is implicit
    # padding on the k-dim to a multiple of sublanes. So the kernel is able to
    # write the full [i, aligned_tile_k, aligned_tile_n] to hbm with no problem
    # at the last k block.
    # Within the kernel, because k is not the contracting dim, so the padded k
    # is also not a problem.
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)
    expected = reference_tgmm(
        lhs_t, grad, group_sizes, num_local_groups, group_offset=group_offset
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_local_groups, group_offset)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_multi_bucket_mixed_group_sizes(self) -> None:
    # Exercises all buckets (256, 512, 768) across single-tile, 2-tile,
    # 3+-tile, empty, and sublane-unaligned groups.
    group_sizes_list = [103, 0, 389, 768, 913, 1280, 1751, 256]
    batch_size = sum(group_sizes_list)
    # Pad batch_size to a multiple of 16 (TPU7 bf16 sublane tiling).
    pad_m = (-batch_size) % 16
    if pad_m:
      group_sizes_list[-1] += pad_m
      batch_size += pad_m
    in_size, out_size = 512, 512
    num_groups = len(group_sizes_list)

    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = jnp.array(group_sizes_list, dtype=jnp.int32)

    expected = reference_tgmm(lhs.swapaxes(0, 1), grad, group_sizes, num_groups)
    tile_info = gmm_v2.TileSizes(
        tile_m=768, tile_k=512, tile_n=512, bucket_base=256
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_groups,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=tile_info,
    )
    self.assertEqual(actual.shape, (num_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[256],
      in_size=[1024],
      out_size=[1024],
      num_groups=[16],
      group_offset=[0],
      tile_k=[256, 512],
      tile_n=[256, 512],
  )
  @pytest.mark.long
  def test_tgmm_with_tile_info(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      group_offset,
      tile_k,
      tile_n,
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)
    expected = reference_tgmm(
        lhs_t, grad, group_sizes, num_local_groups, group_offset=group_offset
    )

    tile_m = 256
    tile_info = gmm_v2.TileSizes(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_local_groups, group_offset)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=tile_info,
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[4],
      group_offset=[0],
      tile_k=[256, 512],
      tile_n=[256, 512],
      bucket_base=[64, 256],
  )
  @pytest.mark.long
  def test_tgmm_bucketing(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      group_offset,
      tile_k,
      tile_n,
      bucket_base,
  ):
    """Verifies TGMM dynamic M-bucketing with num_buckets==1 and >1 across num_k=1,2 and num_n=1,2."""
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array(group_offset, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)
    expected = reference_tgmm(
        lhs_t,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset_arr,
    )

    tile_m = 256
    tile_info = gmm_v2.TileSizes(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=bucket_base
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset_arr,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=tile_info,
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[4],
      group_offset=[0],
      empty_group_index=[0, 1],
  )
  @pytest.mark.long
  def test_tgmm_empty_group(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      group_offset,
      empty_group_index,
  ):
    """Test that TGMM correctly zeros output for empty groups."""
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)

    group_sizes = get_group_sizes(batch_size, num_groups)
    # Redistribute the empty group's tokens to the last group.
    group_sizes = group_sizes.at[-1].add(group_sizes[empty_group_index])
    group_sizes = group_sizes.at[empty_group_index].set(0)

    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)
    expected = reference_tgmm(
        lhs_t, grad, group_sizes, num_local_groups, group_offset=group_offset
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_local_groups, group_offset)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_explicitly_exercises_all_branches(self):
    # Group 0 (size 4*tile_m, 4 gm tiles): matmul_new_group, matmul, matmul,
    # matmul_group_changing.
    # Group 1 (size 64, 1 gm tile): matmul_new_group_and_changing.

    tile_m = tile_k = tile_n = 256
    in_size = out_size = 256
    num_local_groups = 2
    g0, g1 = 4 * tile_m, 64
    batch_size = g0 + g1

    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = jnp.array([g0, g1], dtype=jnp.int32)
    group_offset = jnp.array(0, dtype=jnp.int32)

    lhs_t = lhs.swapaxes(0, 1)
    expected = reference_tgmm(
        lhs_t, grad, group_sizes, num_local_groups, group_offset=group_offset
    )
    tile_info = gmm_v2.TileSizes(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=tile_info,
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_multi_tile(self):
    """num_k>1 and num_n>1 combined with multi-gm groups.
    """
    batch_size, in_size, out_size = 128, 256, 256
    group_sizes = jnp.array([8, 10, 50, 2, 3, 47, 8], dtype=jnp.int32)
    num_groups = group_sizes.size
    num_local_groups = num_groups
    assert jnp.sum(group_sizes) == batch_size

    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_offset = jnp.array(0, dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=gmm_v2.TileSizes(
            tile_m=32, tile_k=128, tile_n=128, bucket_base=32
        ),
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_with_group_offset_and_empties(self):
    """group_offset>0 with empty groups both inside and outside the window.
    """
    batch_size, in_size, out_size = 128, 128, 128
    group_sizes = jnp.array([10, 0, 8, 0, 50, 2, 58, 0], dtype=jnp.int32)
    num_groups = group_sizes.size
    group_offset_val = 2
    num_local_groups = num_groups - group_offset_val
    assert jnp.sum(group_sizes) == batch_size

    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.bfloat16)
    group_offset = jnp.array(group_offset_val, dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=gmm_v2.TileSizes(
            tile_m=32, tile_k=128, tile_n=128, bucket_base=32
        ),
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[256],
      out_size=[256],
      num_groups=[16],
      group_offset=[0],
      dtype_pair=[
          (jnp.float8_e4m3fn, jnp.float8_e5m2),       # production
          (jnp.float8_e4m3fn, jnp.float8_e4m3fn),     # symmetric fp8
      ],
  )
  @pytest.mark.long
  def test_tgmm_with_rhs_scale(
      self, batch_size, in_size, out_size, num_groups, group_offset, dtype_pair
  ):
    lhs_dtype, rhs_quant_dtype = dtype_pair
    num_local_groups = num_groups - group_offset

    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(lhs_dtype)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)

    grad_q, grad_scale = quantize_tensor(
        grad,
        rhs_quant_dtype,
        axis=0,
        block_size=batch_size,
    )
    grad_scale = jnp.expand_dims(grad_scale, axis=1)  # [1, 1, N]
    assert grad_scale.shape == (1, 1, out_size)

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad_q,
        group_sizes,
        num_local_groups,
        rhs_scale=grad_scale,
        group_offset=group_offset_arr,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type]
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad_q,
        group_sizes,
        num_local_groups,
        rhs_scale=grad_scale,
        group_offset=group_offset_arr,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  @pytest.mark.long
  def test_tgmm_with_rhs_scale_n_padding(self):
    # Test the case where there is implicit padding in the dim size_n (out_size)
    # Pins tile_n=128 with out_size=300 so the kernel runs 3 n-tiles over an
    # aligned width of 384; the last tile (n_id=2) reads scale[..., 256:384]
    # where columns 300..383 are pad.

    batch_size, in_size, out_size = 128, 256, 300
    num_groups = 4
    rhs_quant_dtype = jnp.float8_e5m2

    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)

    grad_q, grad_scale = quantize_tensor(
        grad,
        rhs_quant_dtype,  # pyrefly: ignore[bad-argument-type]
        axis=0,
        block_size=batch_size,
    )
    grad_scale = jnp.expand_dims(grad_scale, axis=1)  # [1, 1, N]
    assert grad_scale.shape == (1, 1, out_size)

    group_sizes = get_group_sizes(batch_size, num_groups)
    tile_m = 128
    tile_info = gmm_v2.TileSizes(
        tile_m=tile_m, tile_k=256, tile_n=128, bucket_base=tile_m
    )

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad_q,
        group_sizes,
        num_groups,
        rhs_scale=grad_scale,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type]
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_groups)
    for has_pad_ref in sorted({gmm_v2.HAS_PAD_REF, False}):
      jax.clear_caches()
      with mock.patch.object(gmm_v2, "HAS_PAD_REF", has_pad_ref):
        actual = tgmm_v2.tgmm_v2(
            lhs,
            grad_q,
            group_sizes,
            num_groups,
            rhs_scale=grad_scale,
            tile_info=tile_info,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
      self.assertEqual(actual.shape, (num_groups, in_size, out_size))
      chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  @parameterized.product(
      batch_size=[128, 512],
      in_size=[256],
      out_size=[256],
      num_groups=[16],
      group_offset=[0, 2],
      dtype_pair=[
          (jnp.float8_e4m3fn, jnp.float8_e5m2),
          (jnp.float8_e4m3fn, jnp.float8_e4m3fn),
      ],
  )
  def test_tgmm_with_per_group_rhs_scale(
      self, batch_size, in_size, out_size, num_groups, group_offset, dtype_pair
  ):
    lhs_dtype, rhs_quant_dtype = dtype_pair
    num_local_groups = num_groups - group_offset

    key1, key2, key3 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(lhs_dtype)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)
    grad_q, base_scale = quantize_tensor(
        grad,
        rhs_quant_dtype,
        axis=0,
        block_size=batch_size,
    )
    grad_scale = base_scale[None, :, :] * jax.random.uniform(
        key3, (num_local_groups, 1, out_size), dtype=jnp.float32, minval=0.5, maxval=1.5
    )

    group_sizes = get_group_sizes(batch_size, num_groups)
    # Ensure at least one empty local group when num_local_groups > 1.
    if num_local_groups > 1:
      moved = group_sizes[group_offset]
      group_sizes = group_sizes.at[group_offset].set(0)
      group_sizes = group_sizes.at[group_offset + 1].add(moved)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad_q,
        group_sizes,
        num_local_groups,
        rhs_scale=grad_scale,
        group_offset=group_offset_arr,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad_q,
        group_sizes,
        num_local_groups,
        rhs_scale=grad_scale,
        group_offset=group_offset_arr,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  def test_tgmm_with_per_group_rhs_scale_n_padding(self):
    batch_size, in_size, out_size = 128, 256, 300
    num_groups = 4
    key1, key2, key3 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    grad = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)
    grad_q, base_scale = quantize_tensor(
        grad, jnp.dtype(jnp.float8_e5m2), axis=0, block_size=batch_size
    )
    grad_scale = base_scale[None, :, :] * jax.random.uniform(
        key3, (num_groups, 1, out_size), dtype=jnp.float32, minval=0.5, maxval=1.5
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )
    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad_q,
        group_sizes,
        num_groups,
        rhs_scale=grad_scale,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    tgmm_v2.validate_tgmm_inputs(group_sizes, num_groups)
    for has_pad_ref in sorted({gmm_v2.HAS_PAD_REF, False}):
      jax.clear_caches()
      with mock.patch.object(gmm_v2, "HAS_PAD_REF", has_pad_ref):
        actual = tgmm_v2.tgmm_v2(
            lhs,
            grad_q,
            group_sizes,
            num_groups,
            rhs_scale=grad_scale,
            tile_info=tile_info,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
      self.assertEqual(actual.shape, (num_groups, in_size, out_size))
      chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  def test_tgmm_with_per_group_rhs_scale_matches_pooled_bitwise(self):
    batch_size, in_size, out_size = 128, 256, 300
    num_groups, group_offset = 6, 2
    num_local_groups = num_groups - group_offset
    key1, key2, key3 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    rhs = jax.random.normal(
        key2, (batch_size, out_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e5m2)
    rhs_scale = 10.0 ** jax.random.uniform(
        key3,
        (num_local_groups, 1, out_size),
        dtype=jnp.float32,
        minval=-3.0,
        maxval=3.0,
    )
    # Nonzero group_offset with an empty group in the middle (local group 1).
    group_sizes = jnp.array([10, 10, 40, 0, 48, 20], dtype=jnp.int32)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)
    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )
    kwargs = dict(
        group_sizes=group_sizes,
        num_actual_groups=num_local_groups,
        group_offset=group_offset_arr,
        tile_info=tile_info,
        preferred_element_type=jnp.bfloat16,
    )
    out_per_group = tgmm_v2.tgmm_v2(lhs, rhs, rhs_scale=rhs_scale, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    for g in range(num_local_groups):
      out_pooled = tgmm_v2.tgmm_v2(
          lhs, rhs, rhs_scale=rhs_scale[g : g + 1], **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      chex.assert_trees_all_equal(out_per_group[g], out_pooled[g])

  @parameterized.parameters(
      (5, 1, 256),  # mismatched leading dim (num_groups=4)
      (4, 2, 256),  # non-unit middle dim
      (4, 1, 255),  # mismatched size_n
      (1, 256),     # wrong ndim
  )
  def test_tgmm_with_invalid_rhs_scale_shape(self, *scale_shape):
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 4
    lhs = jnp.ones((batch_size, in_size), dtype=jnp.float8_e4m3fn)
    rhs = jnp.ones((batch_size, out_size), dtype=jnp.float8_e5m2)
    group_sizes = get_group_sizes(batch_size, num_groups)
    rhs_scale = jnp.ones(scale_shape, dtype=jnp.float32)
    with self.assertRaises((ValueError, NotImplementedError)):
      tgmm_v2.tgmm_v2(
          lhs,
          rhs,
          group_sizes,
          num_groups,
          rhs_scale=rhs_scale,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  @parameterized.product(
      lhs_scale_mode=["pooled", "per_group"],
      rhs_scale_mode=[None, "pooled", "per_group"],
      in_size=[256, 300],
      group_offset=[0, 2],
  )
  def test_tgmm_with_lhs_scale(
      self, lhs_scale_mode, rhs_scale_mode, in_size, group_offset
  ):
    batch_size, out_size, num_groups = 128, 256, 6
    num_local_groups = num_groups - group_offset
    key1, key2, key3, key4 = jax.random.split(jax.random.key(0), 4)
    lhs_f = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.float32)
    lhs_q, lhs_base_scale = quantize_tensor(
        lhs_f,
        jnp.dtype(jnp.float8_e4m3fn),
        axis=0,
        block_size=batch_size,
    )
    if lhs_scale_mode == "pooled":
      lhs_scale = jnp.expand_dims(lhs_base_scale, axis=1)
    else:
      lhs_scale = lhs_base_scale[None, :, :] * jax.random.uniform(
          key3,
          (num_local_groups, 1, in_size),
          dtype=jnp.float32,
          minval=0.5,
          maxval=1.5,
      )

    if rhs_scale_mode is None:
      rhs_q = jax.random.normal(
          key2, (batch_size, out_size), dtype=jnp.bfloat16
      ).astype(jnp.float8_e5m2)
      rhs_scale = None
    else:
      rhs_f = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)
      rhs_q, rhs_base_scale = quantize_tensor(
          rhs_f,
          jnp.dtype(jnp.float8_e5m2),
          axis=0,
          block_size=batch_size,
      )
      if rhs_scale_mode == "pooled":
        rhs_scale = jnp.expand_dims(rhs_base_scale, axis=1)
      else:
        rhs_scale = rhs_base_scale[None, :, :] * jax.random.uniform(
            key4,
            (num_local_groups, 1, out_size),
            dtype=jnp.float32,
            minval=0.5,
            maxval=1.5,
        )

    group_sizes = get_group_sizes(batch_size, num_groups)
    # Ensure at least one empty local group.
    moved = group_sizes[group_offset]
    group_sizes = group_sizes.at[group_offset].set(0)
    group_sizes = group_sizes.at[group_offset + 1].add(moved)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    expected = reference_tgmm(
        lhs_q.swapaxes(0, 1),
        rhs_q,
        group_sizes,
        num_local_groups,
        rhs_scale=rhs_scale,
        group_offset=group_offset_arr,
        out_dtype=jnp.dtype(jnp.bfloat16),
        lhs_scale=lhs_scale,
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )

    if in_size == 300:
      # tile_k=256 does not divide align_to(300, 128)=384.
      tile_info = gmm_v2.TileSizes(
          tile_m=128, tile_k=256, tile_n=128, bucket_base=128
      )
      for has_pad_ref in sorted({gmm_v2.HAS_PAD_REF, False}):
        jax.clear_caches()
        with mock.patch.object(gmm_v2, "HAS_PAD_REF", has_pad_ref):
          actual = tgmm_v2.tgmm_v2(
              lhs_q,
              rhs_q,
              group_sizes,
              num_local_groups,
              rhs_scale=rhs_scale,
              group_offset=group_offset_arr,
              lhs_scale=lhs_scale,
              tile_info=tile_info,
              preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          )
        self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
        chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)
      return

    actual = tgmm_v2.tgmm_v2(
        lhs_q,
        rhs_q,
        group_sizes,
        num_local_groups,
        rhs_scale=rhs_scale,
        group_offset=group_offset_arr,
        lhs_scale=lhs_scale,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  @parameterized.product(
      with_rhs_scale=[False, True],
      transpose_out=[False, True],
  )
  def test_tgmm_with_lhs_scale_int8_int32_acc(
      self, with_rhs_scale, transpose_out
  ):
    """Fractional float32 lhs_scale is preserved when acc_dtype=int32."""
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 4
    key1, key2 = jax.random.split(jax.random.key(11), 2)
    lhs_f = jax.random.normal(key1, (batch_size, in_size), dtype=jnp.float32)
    rhs_f = jax.random.normal(key2, (batch_size, out_size), dtype=jnp.float32)
    lhs_q, lhs_base_scale = quantize_tensor(
        lhs_f, jnp.dtype(jnp.int8), axis=0, block_size=batch_size
    )
    rhs_q, rhs_base_scale = quantize_tensor(
        rhs_f, jnp.dtype(jnp.int8), axis=0, block_size=batch_size
    )
    lhs_scale = jnp.expand_dims(lhs_base_scale, axis=1)
    rhs_scale = (
        jnp.expand_dims(rhs_base_scale, axis=1) if with_rhs_scale else None
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    expected = reference_tgmm(
        lhs_q.swapaxes(0, 1),
        rhs_q,
        group_sizes,
        num_groups,
        rhs_scale=rhs_scale,
        out_dtype=jnp.dtype(jnp.bfloat16),
        lhs_scale=lhs_scale,
    )
    if transpose_out:
      expected = jnp.swapaxes(expected, 1, 2)
    actual = tgmm_v2.tgmm_v2(
        lhs_q,
        rhs_q,
        group_sizes,
        num_groups,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        acc_dtype=jnp.int32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=transpose_out,
    )
    self.assertGreater(float(jnp.max(jnp.abs(actual))), 0.0)
    chex.assert_trees_all_close(actual, expected, rtol=2e-2, atol=2e-1)

  def test_tgmm_with_per_group_lhs_scale_matches_pooled_bitwise(self):
    batch_size, in_size, out_size = 128, 300, 256
    num_groups, group_offset = 6, 2
    num_local_groups = num_groups - group_offset
    key1, key2, key3 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(
        key1, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    rhs = jax.random.normal(
        key2, (batch_size, out_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e5m2)
    lhs_scale = 10.0 ** jax.random.uniform(
        key3,
        (num_local_groups, 1, in_size),
        dtype=jnp.float32,
        minval=-3.0,
        maxval=3.0,
    )
    # Nonzero group_offset with an empty group in the middle (local group 1).
    group_sizes = jnp.array([10, 10, 40, 0, 48, 20], dtype=jnp.int32)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)
    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )
    tgmm_v2.validate_tgmm_inputs(
        group_sizes, num_local_groups, group_offset_arr
    )
    kwargs = dict(
        group_sizes=group_sizes,
        num_actual_groups=num_local_groups,
        group_offset=group_offset_arr,
        tile_info=tile_info,
        preferred_element_type=jnp.bfloat16,
    )
    out_per_group = tgmm_v2.tgmm_v2(lhs, rhs, lhs_scale=lhs_scale, **kwargs)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    for g in range(num_local_groups):
      out_pooled = tgmm_v2.tgmm_v2(
          lhs, rhs, lhs_scale=lhs_scale[g : g + 1], **kwargs  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      chex.assert_trees_all_equal(out_per_group[g], out_pooled[g])

  @parameterized.parameters(
      (5, 1, 256),  # mismatched leading dim (num_groups=4)
      (4, 2, 256),  # non-unit middle dim
      (4, 1, 255),  # mismatched size_k
      (1, 256),     # wrong ndim
  )
  def test_tgmm_with_invalid_lhs_scale_shape(self, *scale_shape):
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 4
    lhs = jnp.ones((batch_size, in_size), dtype=jnp.float8_e4m3fn)
    rhs = jnp.ones((batch_size, out_size), dtype=jnp.float8_e5m2)
    group_sizes = get_group_sizes(batch_size, num_groups)
    lhs_scale = jnp.ones(scale_shape, dtype=jnp.float32)
    with self.assertRaises((ValueError, NotImplementedError)):
      tgmm_v2.tgmm_v2(
          lhs,
          rhs,
          group_sizes,
          num_groups,
          lhs_scale=lhs_scale,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  @parameterized.product(
      batch_size=[128, 512],
      in_size=[256, 512],
      out_size=[256, 512],
      group_offset=[0, 2],
  )
  def test_tgmm_partial_sum(self, batch_size, in_size, out_size, group_offset):
    """Tests the fused partial-sum add into the TGMM output."""
    num_groups = 16
    num_local_groups = num_groups - group_offset
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    partial_sum = jax.random.normal(
        k2, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
    ) + partial_sum
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_local_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_partial_sum_matches_unfused_add(self):
    """A partial sum must be equivalent to adding it after an unfused TGMM."""
    batch_size, in_size, out_size, num_groups = 256, 512, 512, 8
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    partial_sum = jax.random.normal(
        k2, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    fused = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_groups,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    unfused = (
        tgmm_v2.tgmm_v2(
            lhs, grad, group_sizes, num_groups,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
        + partial_sum
    )
    assert_arrays_all_close(fused, unfused)

  def test_tgmm_partial_sum_empty_groups(self):
    """Groups with no rows must return their partial sum unchanged."""
    batch_size, in_size, out_size = 128, 128, 128
    group_sizes = jnp.array([10, 0, 8, 0, 50, 2, 58, 0], dtype=jnp.int32)
    num_groups = group_sizes.size
    group_offset_val = 2
    num_local_groups = num_groups - group_offset_val
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    partial_sum = jax.random.normal(
        k2, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_offset = jnp.array(group_offset_val, dtype=jnp.int32)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
    ) + partial_sum
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_local_groups,
        group_offset=group_offset,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=gmm_v2.TileSizes(
            tile_m=32, tile_k=128, tile_n=128, bucket_base=32
        ),
    )
    assert_arrays_all_close(actual, expected)
    # Local groups 1 and 5 (global groups 3 and 7) are empty: exact passthrough.
    for local_group in (1, 5):
      chex.assert_trees_all_equal(
          actual[local_group], partial_sum[local_group]
      )

  @parameterized.product(
      in_size=[255, 500],
      out_size=[255, 500],
  )
  def test_tgmm_partial_sum_unaligned(self, in_size, out_size):
    """Covers padding of the partial sum along k and n."""
    batch_size, num_groups = 128, 16
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    partial_sum = jax.random.normal(
        k2, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = (
        reference_tgmm(lhs.swapaxes(0, 1), grad, group_sizes, num_groups)
        + partial_sum
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        group_sizes,
        num_groups,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (num_groups, in_size, out_size))
    assert_arrays_all_close(actual, expected)

  def test_tgmm_partial_sum_with_rhs_scale(self):
    """The partial sum is added after the per-N rhs scale is applied."""
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 16
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(
        k0, (batch_size, in_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e4m3fn)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.float32)
    grad_q, grad_scale = quantize_tensor(
        grad,
        jnp.float8_e5m2,  # pyrefly: ignore[bad-argument-type]
        axis=0,
        block_size=batch_size,
    )
    grad_scale = jnp.expand_dims(grad_scale, axis=1)  # [1, 1, N]
    partial_sum = jax.random.normal(
        k2, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad_q,
        group_sizes,
        num_groups,
        rhs_scale=grad_scale,
        out_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type]
    ) + partial_sum
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad_q,
        group_sizes,
        num_groups,
        rhs_scale=grad_scale,
        partial_sum=partial_sum,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  def test_tgmm_partial_sum_with_lhs_scale(self):
    """The partial sum is added after the per-K lhs scale is applied."""
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 16
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs_f = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.float32)
    lhs_q, lhs_scale = quantize_tensor(
        lhs_f,
        jnp.dtype(jnp.float8_e4m3fn),
        axis=0,
        block_size=batch_size,
    )
    lhs_scale = jnp.expand_dims(lhs_scale, axis=1)  # [1, 1, K]
    grad = jax.random.normal(
        k1, (batch_size, out_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e5m2)
    partial_sum = jax.random.normal(
        k2, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = (
        reference_tgmm(
            lhs_q.swapaxes(0, 1),
            grad,
            group_sizes,
            num_groups,
            out_dtype=jnp.dtype(jnp.bfloat16),
            lhs_scale=lhs_scale,
        )
        + partial_sum
    )
    actual = tgmm_v2.tgmm_v2(
        lhs_q,
        grad,
        group_sizes,
        num_groups,
        partial_sum=partial_sum,
        lhs_scale=lhs_scale,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  def test_tgmm_partial_sum_unsupported(self):
    lhs = jnp.zeros((128, 256), jnp.bfloat16)
    grad = jnp.zeros((128, 256), jnp.bfloat16)
    group_sizes = get_group_sizes(128, 4)
    partial_sum = jnp.zeros((4, 256, 256), jnp.bfloat16)

    with config.disable_multi_core_mode(True):
      with self.assertRaisesRegex(
          NotImplementedError, "disable_multi_core_mode"
      ):
        tgmm_v2.tgmm_v2(
            lhs,
            grad,
            group_sizes,
            4,
            partial_sum=partial_sum,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
    with self.assertRaisesRegex(ValueError, "must match output dtype"):
      tgmm_v2.tgmm_v2(
          lhs,
          grad,
          group_sizes,
          4,
          partial_sum=partial_sum.astype(jnp.float32),
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  @parameterized.parameters(500, 512)
  def test_tgmm_partial_sum_is_accumulated_in_place(self, n):
    """The partial sum must be aliased to the output rather than copied."""
    m, k, num_groups = 512, 512, 8
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (m, k), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (m, n), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(m, num_groups)
    partial_sum = jnp.zeros((num_groups, k, n), jnp.bfloat16)

    plain = jax.jit(
        lambda l, g, gs: tgmm_v2.tgmm_v2(
            l, g, gs, num_groups, preferred_element_type=jnp.bfloat16  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
    )
    plain_text = plain.lower(lhs, grad, group_sizes).compile().as_text()
    assert plain_text is not None
    self.assertEqual(
        plain_text.count("output_to_operand_aliasing"),
        0,
        "control failed: a TGMM with no partial sum has nothing to alias, so "
        "the counter is not measuring what this test claims",
    )

    for has_pad_ref in sorted({gmm_v2.HAS_PAD_REF, False}):
      jax.clear_caches()
      with mock.patch.object(gmm_v2, "HAS_PAD_REF", has_pad_ref):
        fused = jax.jit(
            lambda l, g, gs, p: tgmm_v2.tgmm_v2(
                l,
                g,
                gs,
                num_groups,
                partial_sum=p,
                preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
            )
        )
        fused_text = (
            fused.lower(lhs, grad, group_sizes, partial_sum).compile().as_text()
        )
      assert fused_text is not None
      self.assertGreater(
          fused_text.count("output_to_operand_aliasing"),
          0,
          "the partial sum was not aliased to the output",
      )
      if has_pad_ref:
        self.assertNotIn("pad(", fused_text)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[16],
      has_bias=[True],
      weight_dtype=[jnp.int8, jnp.float8_e4m3fn, jnp.float4_e2m1fn],
      block_size=[64],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_weight_quantized(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      has_bias,
      weight_dtype,
      block_size,
      group_offset,
  ):
    if weight_dtype == jnp.float4_e2m1fn and test_utils.get_tpu_version() < 7:
      self.skipTest("Expect TPUv7+")
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        rhs_bias=rhs_bias,
        maybe_quantize_lhs=False,
    ).astype(lhs.dtype)

    chex.assert_trees_all_close(actual, expected, atol=3e-1, rtol=3e-1)

  def test_gmm_security_isolation(self):
    """Verifies that sequences (experts) are isolated from each other.

    This test checks that NaNs or extreme values in one expert group do not
    pollute the output of other expert groups, even if they share the same
    sublane tile.
    """
    batch_size = 128
    in_size = 512
    out_size = 512
    num_groups = 4
    key = jax.random.key(42)

    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )

    # We use very small group sizes to force expert groups to share tiles.
    # sublane_size is typically 8 or 16.
    group_sizes = jnp.array([4, 4, 4, batch_size - 12], dtype=jnp.int32)

    # 1. Run baseline
    actual_clean = gmm_v2.gmm_v2(lhs, rhs, group_sizes)

    # 2. Inject NaNs into all experts except the first one.
    # If isolation fails, the NaNs will leak into the first expert's output.
    rhs_malicious = rhs.at[1:].set(jnp.nan)
    actual_malicious = gmm_v2.gmm_v2(lhs, rhs_malicious, group_sizes)

    # Verify that the first expert's output is identical and NaN-free.
    first_expert_size = group_sizes[0]
    chex.assert_trees_all_close(
        actual_malicious[:first_expert_size],
        actual_clean[:first_expert_size],
        atol=0.0,
        rtol=0.0,
    )
    self.assertFalse(jnp.any(jnp.isnan(actual_malicious[:first_expert_size])))

  def test_gmm_uninitialized_memory_robustness(self):
    """Verifies that the kernel is robust against uninitialized scratchpads.

    This test intentionally poisons TPU VMEM/SMEM with NaNs before running the
    GMM kernel. This ensures that  no stale data from previous sessions can leak
    into the output.
    """
    # 1. Poison TPU memory with NaNs
    mosaic_tpu.poison_tpu_memory()

    # 2. Run GMM kernel
    batch_size = 128
    in_size = 512
    out_size = 512
    num_groups = 4
    key = jax.random.key(0)
    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes = jnp.array([batch_size // 4] * 4, dtype=jnp.int32)

    actual = gmm_v2.gmm_v2(lhs, rhs, group_sizes)

    # 3. Verify that the output is NaN-free
    self.assertFalse(jnp.any(jnp.isnan(actual)))

  @parameterized.parameters(64, 129, 160)
  def test_gmm_unaligned_k_to_tpu_num_lanes_with_nans(self, k: int):
    """The last k tile requires proper masking when `% num_lanes !=0` especially with NaNs."""
    num_lanes = pltpu.get_tpu_info().num_lanes
    self.assertNotEqual(k % num_lanes, 0)

    batch_size = 128
    out_size = 512
    num_groups = 4
    key = jax.random.key(10)
    k0, k1, k2 = jax.random.split(key, 3)

    # Mark half of the tokens as paddings to stress-test GMM
    is_padding = jax.random.bernoulli(k2, p=0.5, shape=(batch_size, 1))

    aligned_k = pl.cdiv(k, num_lanes) * num_lanes
    # On the k-dimension, we allocate `num_lanes`-aligned array so that we can
    # fill `[k:aligned_k]` as `jnp.nan`s and TPU will load those `[k:aligned_k]`
    # nans into VMEM.
    lhs_padded = jax.random.normal(
        k0, (batch_size, aligned_k), dtype=jnp.bfloat16
    )
    lhs_padded = jnp.where(is_padding, jnp.nan, lhs_padded)
    lhs_padded = lhs_padded.at[:, k:].set(jnp.nan)

    lhs = lhs_padded[:, :k]

    rhs = jax.random.normal(
        k1, (num_groups, k, out_size), dtype=jnp.bfloat16
    )
    group_sizes = jnp.array(
        [batch_size // num_groups] * num_groups, dtype=jnp.int32
    )

    # Re-masking because we only care about the output values on non-paddings
    # across different implementations.
    expected = reference_gmm(lhs, rhs, group_sizes)
    expected = jnp.where(is_padding, jnp.nan, expected)

    actual = gmm_v2.gmm_v2(lhs, rhs, group_sizes)
    actual = jnp.where(is_padding, jnp.nan, actual)

    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[1024],
      out_size=[512],
      num_groups=[16],
      weight_dtype=[jnp.int8],
      block_size=[1024],
      tile_k=[128, 256],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_weight_quantized_block_larger_than_tile_k(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      weight_dtype,
      block_size,
      tile_k,
      group_offset,
  ):
    """Test that quant_block_size > tile_k is handled correctly."""
    if weight_dtype == jnp.float4_e2m1fn and test_utils.get_tpu_version() < 7:
      self.skipTest("Expect TPUv7+")
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=tile_k, tile_n=out_size, bucket_base=128
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        tile_info=tile_info,
        maybe_quantize_lhs=False,
    ).astype(lhs.dtype)

    chex.assert_trees_all_close(actual, expected, atol=3e-1, rtol=3e-1)

  @parameterized.product(
      batch_size=[128],
      in_size=[1024],
      out_size=[512],
      num_groups=[16],
      weight_dtype=[jnp.int4, jnp.int8],
      block_size=[1024],
      tile_k=[128, 256],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_activation_weight_quantized_block_larger_than_tile_k(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      weight_dtype,
      block_size,
      tile_k,
      group_offset,
  ):
    """Test activation+weight quantized path with quant_block_size > tile_k."""
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=tile_k, tile_n=out_size, bucket_base=128
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        tile_info=tile_info,
        maybe_quantize_lhs=True,
    ).astype(lhs.dtype)

    chex.assert_trees_all_close(actual, expected, atol=1.2, rtol=1.2)

  @parameterized.product(
      batch_size=[128],
      in_size=[1024],
      out_size=[1024],
      num_groups=[16, 32],
      weight_dtype=[jnp.int4, jnp.int8, jnp.float8_e4m3fn],
      activation_dtype=[
          None,
          jnp.int8,
          jnp.float8_e4m3fn,
          jnp.float8_e5m2
      ],
      block_size=[1024],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_activation_weight_quantized(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      weight_dtype,
      activation_dtype,
      block_size,
      group_offset,
  ):
    if weight_dtype == jnp.float4_e2m1fn and test_utils.get_tpu_version() < 7:
      self.skipTest("Expect TPUv7+")
    if block_size > in_size:
      self.skipTest("block_size must be <= in_size")
    if activation_dtype is not None:
      tpu_info = pltpu.get_tpu_info()
      if not (
          tpu_info.is_matmul_supported(activation_dtype, weight_dtype)
      ) and not gmm_v2.is_manually_cast_matmul_dtype_combo(
          activation_dtype, weight_dtype
      ):
        self.skipTest(
            f"Combination {activation_dtype} and {weight_dtype} not supported"
            " by the kernel."
        )
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=activation_dtype,
    ).astype(lhs.dtype)

    # e5m2 introduces increased rounding error compared to e4m3
    if activation_dtype == jnp.float8_e5m2:
      atol, rtol = 2.25, 1.1
    else:
      atol, rtol = 1.1, 1.1

    chex.assert_trees_all_close(actual, expected, atol=atol, rtol=rtol)

  @parameterized.product(
      batch_size=[128],
      in_size=[768],
      out_size=[512],
      num_groups=[16],
      weight_dtype=[jnp.int8, jnp.float8_e4m3fn],
      activation_dtype=[
          None,
          jnp.int8,
          jnp.float8_e4m3fn,
      ],
      block_size=[256, 768],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_activation_weight_quantized_misaligned_block_sizes(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      weight_dtype,
      activation_dtype,
      block_size,
      group_offset,
  ):
    """Tests activation and weight quantization with misaligned block sizes."""
    if weight_dtype == jnp.float4_e2m1fn and test_utils.get_tpu_version() < 7:
      self.skipTest("Expect TPUv7+")
    if block_size > in_size:
      self.skipTest("block_size must be <= in_size")
    if in_size % block_size != 0:
      self.skipTest("in_size must be divisible by block_size")
    if activation_dtype is not None:
      tpu_info = pltpu.get_tpu_info()
      if not (
          tpu_info.is_matmul_supported(activation_dtype, weight_dtype)
      ) and not gmm_v2.is_manually_cast_matmul_dtype_combo(
          activation_dtype, weight_dtype
      ):
        self.skipTest(
            f"Combination {activation_dtype} and {weight_dtype} not supported"
            " by the kernel."
        )
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=activation_dtype,
    ).astype(lhs.dtype)

    # e5m2 introduces increased rounding error compared to e4m3
    if activation_dtype == jnp.float8_e5m2:
      atol, rtol = 2.25, 1.1
    else:
      atol, rtol = 1.1, 1.1

    chex.assert_trees_all_close(actual, expected, atol=atol, rtol=rtol)

  @parameterized.product(
      batch_size=[128],
      in_size=[1024],
      out_size=[1024],
      num_groups=[16, 32],
      block_size=[1024],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_quantize_lhs_with_lhs_scale(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      block_size,
      group_offset,
  ):
    """LHS quantized with a user provided lhs_scale."""
    if block_size > in_size:
      self.skipTest("block_size must be <= in_size")
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 is only supported after TPU generation 6")

    # Per-tensor fp8 quant scale (bound / finfo(fp8).max = 224 / 448),
    # matching qwix's "fixed,-224,224" act calibration.
    lhs_scale = jnp.full((1, 1), 224.0 / 448.0, dtype=jnp.float32)

    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    # Pin fp8 weights so rhs is dequantized after the matmul, which is the only
    # path that enables lhs quantization.
    rhs_q, rhs_scale = quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    # The kernel quantizes LHS to fp8 internally (constant fixed scale,
    # clip-before-cast), which perturbs every LHS value before the matmul. We
    # apply the identical quantize->dequantize round-trip to the reference's LHS
    # so both sides carry the same quantization error. Otherwise the comparison
    # would measure fp8 quantization noise itself (large for fp8_e4m3fn) rather
    # than whether the kernel computes the correct grouped matmul. Because the
    # fixed scale is data-independent (not per-block absmax), the quantized
    # values are identical regardless of how the kernel slices K, so this
    # whole-tensor simulation is faithful; only accumulation order /
    # intermediate-dtype differences remain, within the tolerance below.
    scale = lhs_scale.item()
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    lhs_q = jnp.clip(lhs.astype(jnp.float32) / scale, -fp8_max, fp8_max).astype(
        jnp.float8_e4m3fn
    )
    lhs_simulated = (lhs_q.astype(jnp.float32) * scale).astype(lhs.dtype)

    expected = reference_gmm(
        lhs_simulated,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=True,
        lhs_scale=lhs_scale,
    ).astype(lhs.dtype)

    chex.assert_trees_all_close(actual, expected, atol=0.75, rtol=3e-2)

  @parameterized.product(
      batch_size=[128, 256],
      in_size=[255],
      out_size=[255],
      num_groups=[16],
      has_bias=[True, False],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_implicit_padding(
      self, batch_size, in_size, out_size, num_groups, has_bias, group_offset
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    self.assertEqual(actual.shape, (batch_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[500],
      num_groups=[16],
      has_bias=[True, False],
      weight_dtype=[jnp.int8],
      block_size=[512],
      group_offset=[0],
  )
  @pytest.mark.long
  def test_gmm_weight_quantized_padding(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      has_bias,
      weight_dtype,
      block_size,
      group_offset,
  ):
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_q, rhs_scale = quantize_tensor(
        rhs, weight_dtype, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        rhs_bias=rhs_bias,
        maybe_quantize_lhs=False,
    ).astype(lhs.dtype)

    self.assertEqual(actual.shape, (batch_size, out_size))
    chex.assert_trees_all_close(actual, expected, atol=3e-1, rtol=3e-1)

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      # group_config: (num_groups, group_offset, num_local_groups)
      group_config=[
          # groups 0-1: group<0, groups 2-5: local and active,
          # groups 6-15: group>=num_local_groups
          _GroupConfig(num_groups=16, group_offset=2, num_local_groups=4),
          # no negative groups, groups 0-7: local and active,
          # groups 8-15: group>=num_local_groups
          _GroupConfig(num_groups=16, group_offset=0, num_local_groups=8),
          # groups 0-3: group<0, groups 4-7: local and active,
          # groups 8-31: group>=num_local_groups
          _GroupConfig(num_groups=32, group_offset=4, num_local_groups=4),
      ],
  )
  def test_gmm_nonlocal_groups_produce_zeros(
      self, batch_size, in_size, out_size, group_config
  ):
    num_groups, group_offset, num_local_groups = group_config
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = jax.random.normal(
        key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
    )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    self.assertEqual(actual.shape, (batch_size, out_size))
    assert_arrays_all_close(actual, expected)

  @parameterized.parameters([None, 25.0])
  def test_situ_and_mul(self, linear_beta):
    gate = jnp.asarray([-3.0, 0.5, 7.0])
    up = jnp.asarray([-30.0, 2.0, 40.0])
    expected_gate = 4.0 * jnp.tanh(gate / 4.0) * jax.nn.sigmoid(gate)
    expected_up = (
        up if linear_beta is None else linear_beta * jnp.tanh(up / linear_beta)
    )

    chex.assert_trees_all_close(
        gmm_v2.situ_and_mul(gate, up, 4.0, linear_beta),
        expected_gate * expected_up,
    )

  @parameterized.product(
      batch_size=[128],
      in_size=[512],
      out_size=[512],
      num_groups=[16],
      has_bias=[True, False],
      use_weight_scale=[True, False],
      maybe_quantize_lhs=[True, False],
      fuse_act=["silu", "swigluoai", "gelu", "situ:4.0:none", "situ:4.0:25.0"],
      group_offset=[0, 2],
      block_size=[256, 512],
  )
  def test_gmm_fused_activation(
      self,
      batch_size,
      in_size,
      out_size,
      num_groups,
      has_bias,
      use_weight_scale,
      maybe_quantize_lhs,
      fuse_act,
      group_offset,
      block_size,
  ):
    if maybe_quantize_lhs and not use_weight_scale:
      self.skipTest(
          "LHS quantization requires RHS quantization/scale in this config."
      )
    if block_size > in_size:
      self.skipTest("block_size must be <= in_size")
    key = jax.random.key(0)
    final_out_size = out_size // 2
    num_local_groups = num_groups - group_offset

    # 1. Generate Inputs
    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )

    rhs_q = rhs
    rhs_scale = None
    if use_weight_scale:
      rhs_q, rhs_scale = quantize_tensor(
          rhs, jnp.int8, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
      )
      rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.normal(
          key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
      )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array([group_offset], dtype=jnp.int32)

    # 2. Simulate LHS Quantization Noise
    lhs_simulated = lhs
    # because the kernel quantizes LHS in blocks, while reference does it at the
    # whole tensor level, and output is casted down we need to simulate that
    # quantization noise in the reference as well for a fair comparison
    if maybe_quantize_lhs:
      lhs_block_size = min(512, in_size)
      lhs_q, lhs_scale_factor = quantize_tensor(
          lhs, jnp.int8, axis=1, block_size=lhs_block_size  # pyrefly: ignore[bad-argument-type]
      )
      lhs_q_blocked = lhs_q.reshape(batch_size, -1, lhs_block_size).astype(
          jnp.float32
      )
      lhs_scale_expanded = jnp.expand_dims(lhs_scale_factor, axis=2)
      lhs_simulated = (
          (lhs_q_blocked * lhs_scale_expanded)
          .reshape(lhs.shape)
          .astype(lhs.dtype)
      )

    # 3. Compute Reference Output
    raw_expected = reference_gmm(
        lhs_simulated,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    # Slice the reference and apply the activation function
    if fuse_act is not None:
      raw_gate, raw_up = jnp.split(raw_expected, 2, axis=-1)
      raw_expected = gmm_v2.interleave_lane(raw_gate, raw_up)
    expected = gmm_v2.apply_act_fn(
        raw_expected.astype(jnp.float32), fuse_act
    ).astype(lhs.dtype)

    # 4. Compute Actual Kernel Output
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
        maybe_quantize_lhs=maybe_quantize_lhs,
        fuse_act=fuse_act,
    ).astype(lhs.dtype)

    # 5. Compare Results
    self.assertEqual(actual.shape, (batch_size, final_out_size))

    # tolerances based quantization noise difference between reference and
    # gmm_v2
    if maybe_quantize_lhs:
      atol, rtol = 4.0, 2.0  # Act + Weight Quantization
    elif use_weight_scale:
      atol, rtol = 3e-1, 3e-1  # Weight Quantization Only
    else:
      atol, rtol = 5e-2, 5e-2  # Unquantized Path (bfloat16 precision diffs)

    chex.assert_trees_all_close(actual, expected, atol=atol, rtol=rtol)

  def test_gmm_v2_int4_packed_matches_reference(self):
    batch_size = 128
    logical_k = 512
    storage_k = logical_k // 8
    out_size = 256
    num_groups = 4
    block_size = 64
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, logical_k), jnp.bfloat16, -1, 1)

    weight_key, _ = jax.random.split(key)
    rhs = jax.random.uniform(
        weight_key,
        (num_groups, logical_k, out_size),
        minval=-1.0,
        maxval=1.0,
        dtype=jnp.bfloat16,
    )
    rhs_int4, rhs_scale = quantize_tensor(
        rhs,
        jnp.int4,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=block_size,
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = reference_gmm(
        lhs,
        rhs_int4,
        group_sizes,
        rhs_scale=rhs_scale,
    )

    # We simulate packing uint4 weights since checkpoints are stored as packed
    # uint4 values
    rhs_uint4 = (rhs_int4.astype(jnp.uint32) + 8) & 0x0F

    packing_factor = gmm_v2.get_packing_factor(jnp.int32, jnp.int4)  # 8  # pyrefly: ignore[bad-argument-type]
    rhs_reshaped = rhs_uint4.reshape(
        num_groups, storage_k, packing_factor, out_size
    )

    # We pack 8 (packing factor) uint4 values into a single uint32
    shifts = jnp.arange(packing_factor, dtype=jnp.int32) * 4
    shifted = rhs_reshaped << shifts[None, None, :, None]
    rhs_packed_uint32 = jnp.sum(shifted, axis=2).astype(jnp.int32)

    # We use -2004318072 because this converts the packed uint4 back to int4.
    # In decimal -2004318072 is 0x88888888 which when XOR-ed with the uint4
    # values gives the corresponding packed int4 values.
    INT4_SIGN_XOR = -2004318072
    rhs_packed_int32_xor = (rhs_packed_uint32 ^ INT4_SIGN_XOR).astype(jnp.int32)

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_packed_int32_xor,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_quant_dtype=jnp.int4,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )

    assert actual.shape == (batch_size, out_size)
    chex.assert_trees_all_close(actual, expected, atol=3e-1, rtol=3e-1)

  @parameterized.product(
      rhs_dtype=[jnp.int8, jnp.float8_e4m3fn],
      in_size_and_blocks=[(1536, 3), (1280, 5)],
      maybe_quantize_lhs=[False, True],
  )
  def test_partial_k_tile_skips_stale_rhs_scale(
      self, rhs_dtype, in_size_and_blocks, maybe_quantize_lhs
  ):
    """Partial K tail tiles skip uninitialized rhs_scale blocks (b/576348326)."""
    if (
        rhs_dtype == jnp.float8_e4m3fn
        and pltpu.get_tpu_info().generation <= 5
    ):
      self.skipTest("FP8 is only supported after TPU generation 5")
    in_size, num_scale_blocks = in_size_and_blocks
    batch_size, out_size, num_groups = 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(42), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), jnp.bfloat16)
    rhs = (
        jax.random.normal(k1, (num_groups, in_size, out_size), jnp.float32)
        * 4.0
    ).astype(rhs_dtype)
    rhs_scale = (
        jnp.abs(
            jax.random.normal(
                k2, (num_groups, num_scale_blocks, 1, out_size), jnp.float32
            )
        )
        * 0.02
    )
    group_sizes = jnp.array([64, 64, 64, 64], dtype=jnp.int32)
    # tile_k=1024 does not divide in_size (valid_k=512 or 256 on final K step),
    # leaving trailing sub-blocks in rhs_scale VMEM uninitialized on step 1.
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=1024, tile_n=256, bucket_base=128
    )

    _poison_vmem_all_cores()
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        maybe_quantize_lhs=maybe_quantize_lhs,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    expected = reference_gmm(
        lhs, rhs, group_sizes, rhs_scale=rhs_scale
    ).astype(jnp.bfloat16)
    if maybe_quantize_lhs:
      chex.assert_trees_all_close(actual, expected, atol=6e-1, rtol=6e-1)
    else:
      assert_arrays_all_close(actual, expected)

  @parameterized.product(
      has_rhs_scale=[False, True],
      has_bias=[False, True],
      group_offset=[0, 2],
  )
  def test_gmm_prequantized_lhs_with_lhs_scale(
      self, has_rhs_scale, has_bias, group_offset
  ):
    """Pre-quantized int8 lhs with per-tensor post-matmul lhs_scale."""
    batch_size, in_size, out_size, num_groups = 256, 512, 256, 8
    num_local_groups = num_groups - group_offset
    k0, k1, k2 = jax.random.split(jax.random.key(7), 3)
    lhs_f = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs_f = jax.random.uniform(
        k1, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    lhs_q, lhs_scale = quantize_tensor(
        lhs_f.reshape(1, -1),
        jnp.dtype(jnp.int8),
        axis=1,
        block_size=lhs_f.size,
    )
    lhs_q = lhs_q.reshape(lhs_f.shape)
    lhs_scale = lhs_scale.reshape(1, 1)

    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.int8), axis=1, block_size=256
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2) if has_rhs_scale else None

    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.uniform(
          k2, (num_local_groups, 1, out_size), jnp.float32, -1, 1
      )
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array(group_offset, dtype=jnp.int32)

    actual = gmm_v2.gmm_v2(
        lhs_q,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset_arr,
        lhs_scale=lhs_scale,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = reference_gmm(
        lhs_q.astype(jnp.float32),
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset_arr,
        lhs_scale=lhs_scale,
    )
    assert_arrays_all_close(actual, expected)

  def test_int8_lhs_rejects_pre_matmul_rhs_dequant(self):
    """Integer lhs with sub-MXU rhs quant blocks raises ValueError."""
    batch_size, in_size, out_size, num_groups = 128, 256, 256, 4
    lhs = jnp.zeros((batch_size, in_size), dtype=jnp.int8)
    rhs = jnp.zeros((num_groups, in_size, out_size), dtype=jnp.int8)
    # quant_block_size = 256 // 8 = 32 < mxu_column_size (128 or 256).
    rhs_scale = jnp.ones((num_groups, 8, 1, out_size), dtype=jnp.float32)
    group_sizes = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "integer lhs"):
      gmm_v2.gmm_v2(
          lhs,
          rhs,
          group_sizes,
          rhs_scale=rhs_scale,
          maybe_quantize_lhs=False,
          preferred_element_type=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

  @parameterized.product(
      has_rhs_scale=[False, True],
      group_offset=[0, 2],
  )
  def test_tgmm_int8(self, has_rhs_scale, group_offset):
    """tgmm_v2 uses int32 accumulation for int8 x int8 dots."""
    batch_size, in_size, out_size, num_groups = 256, 256, 256, 8
    num_local_groups = num_groups - group_offset
    key1, key2 = jax.random.split(jax.random.key(0), 2)
    lhs_f = jax.random.uniform(key1, (batch_size, in_size), jnp.float32, -1, 1)
    grad_f = jax.random.uniform(
        key2, (batch_size, out_size), jnp.float32, -1, 1
    )
    lhs_q, lhs_scale = quantize_tensor(
        lhs_f, jnp.dtype(jnp.int8), axis=1, block_size=in_size
    )
    # Fold per-token lhs_scale into grad before quantizing grad per-channel
    # along out_size (matching how MaxText prepares tgmm_v2 inputs).
    grad_q, grad_scale = quantize_tensor(
        grad_f * lhs_scale,
        jnp.dtype(jnp.int8),
        axis=0,
        block_size=batch_size,
    )
    grad_scale = jnp.expand_dims(grad_scale, axis=1)  # [1, 1, out_size]
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    expected = reference_tgmm(
        lhs_f.swapaxes(0, 1),
        grad_f,
        group_sizes,
        num_local_groups,
        group_offset=group_offset_arr,
    )
    actual = tgmm_v2.tgmm_v2(
        lhs_q,
        grad_q,
        group_sizes,
        num_local_groups,
        rhs_scale=grad_scale if has_rhs_scale else None,
        group_offset=group_offset_arr,
        preferred_element_type=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    if not has_rhs_scale:
      actual = actual * grad_scale
    chex.assert_trees_all_close(actual, expected, atol=2e-1, rtol=5e-2)

  @parameterized.product(
      out_size=[300, 384],
      group_offset=[0, 2],
  )
  def test_tgmm_transpose_out_unscaled(self, out_size, group_offset):
    """tgmm_v2(transpose_out=True) matches transposed unscaled reference."""
    _poison_vmem_all_cores()
    batch_size, in_size, num_groups = 256, 256, 6
    num_local_groups = num_groups - group_offset
    k0, k1 = jax.random.split(jax.random.key(504), 2)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    gs = jnp.array([0, 19, 0, 33, 65, 139], dtype=jnp.int32)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=128, tile_n=128, bucket_base=128
    )

    ref_untransposed = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        gs,
        num_local_groups,
        group_offset=group_offset_arr,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    expected = jnp.swapaxes(ref_untransposed, 1, 2)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        gs,
        num_local_groups,
        group_offset=group_offset_arr,
        tile_info=tiles,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=True,
    )
    self.assertEqual(actual.shape, (num_local_groups, out_size, in_size))
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      scale_mode=["pooled", "per_group"],
      use_lhs_scale=[False, True],
      out_size=[300, 384],
      group_offset=[0, 2],
  )
  def test_tgmm_transpose_out_with_scales(
      self, scale_mode, use_lhs_scale, out_size, group_offset
  ):
    """tgmm_v2(transpose_out=True) supports pooled/per-group scales."""
    _poison_vmem_all_cores()
    batch_size, in_size, num_groups = 256, 256, 6
    num_local_groups = num_groups - group_offset
    k0, k1, k2, k3 = jax.random.split(jax.random.key(505), 4)

    lhs_f = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.float32)
    if use_lhs_scale:
      lhs, base_lhs_scale = quantize_tensor(
          lhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=0, block_size=batch_size
      )
      if scale_mode == "pooled":
        lhs_scale = jnp.expand_dims(base_lhs_scale, axis=1)
      else:
        lhs_scale = base_lhs_scale[None, :, :] * jax.random.uniform(
            k2,
            (num_local_groups, 1, in_size),
            dtype=jnp.float32,
            minval=0.5,
            maxval=1.5,
        )
    else:
      lhs = lhs_f.astype(jnp.float8_e4m3fn)
      lhs_scale = None

    grad_f = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.float32)
    grad, base_scale = quantize_tensor(
        grad_f, jnp.dtype(jnp.float8_e5m2), axis=0, block_size=batch_size
    )
    if scale_mode == "pooled":
      rhs_scale = jnp.expand_dims(base_scale, axis=1)
    else:
      rhs_scale = base_scale[None, :, :] * jax.random.uniform(
          k3,
          (num_local_groups, 1, out_size),
          dtype=jnp.float32,
          minval=0.5,
          maxval=1.5,
      )

    gs = jnp.array([0, 19, 0, 33, 65, 139], dtype=jnp.int32)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=128, tile_n=128, bucket_base=128
    )

    ref_untransposed = reference_tgmm(
        lhs.swapaxes(0, 1),
        grad,
        gs,
        num_local_groups,
        rhs_scale=rhs_scale,
        group_offset=group_offset_arr,
        out_dtype=jnp.dtype(jnp.bfloat16),
        lhs_scale=lhs_scale,
    )
    expected = jnp.swapaxes(ref_untransposed, 1, 2)
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        gs,
        num_local_groups,
        rhs_scale=rhs_scale,
        group_offset=group_offset_arr,
        lhs_scale=lhs_scale,
        tile_info=tiles,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=True,
    )
    self.assertEqual(actual.shape, (num_local_groups, out_size, in_size))
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=4e-1)

  def test_tgmm_transpose_out_matches_swapped_call(self):
    """transpose_out=True matches the swapped call and scales bitwise."""
    batch_size, in_size, out_size, num_groups = 256, 256, 300, 6
    group_offset = 2
    num_local_groups = num_groups - group_offset
    k0, k1, k2, k3 = jax.random.split(jax.random.key(506), 4)
    x = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16).astype(
        jnp.float8_e4m3fn
    )
    dy = jax.random.normal(
        k1, (batch_size, out_size), dtype=jnp.bfloat16
    ).astype(jnp.float8_e5m2)
    a = 10.0 ** jax.random.uniform(
        k2,
        (num_local_groups, 1, in_size),
        dtype=jnp.float32,
        minval=-2.0,
        maxval=2.0,
    )
    b = 10.0 ** jax.random.uniform(
        k3,
        (num_local_groups, 1, out_size),
        dtype=jnp.float32,
        minval=-2.0,
        maxval=2.0,
    )
    gs = jnp.array([10, 10, 40, 0, 60, 136], dtype=jnp.int32)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    transposed = tgmm_v2.tgmm_v2(
        x,
        dy,
        gs,
        num_local_groups,
        rhs_scale=b,
        group_offset=group_offset_arr,
        lhs_scale=a,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=True,
    )
    swapped = tgmm_v2.tgmm_v2(
        dy,
        x,
        gs,
        num_local_groups,
        rhs_scale=a,
        group_offset=group_offset_arr,
        lhs_scale=b,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(transposed, swapped)

  @parameterized.product(
      use_rhs_scale=[False, True],
      out_size=[300, 384],
  )
  def test_tgmm_transpose_out_partial_sum(self, use_rhs_scale, out_size):
    """transpose_out=True accumulates [G, N, K] partial_sum accurately."""
    batch_size, in_size, num_groups = 208, 256, 6
    gs = jnp.array([0, 1, 7, 15, 33, 129], dtype=jnp.int32)
    k0, k1, k2, k3 = jax.random.split(jax.random.key(606), 4)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    rhs_scale = None
    if use_rhs_scale:
      rhs_scale = (
          jnp.abs(jax.random.normal(k2, (1, 1, out_size), dtype=jnp.float32))
          * 0.1
          + 0.05
      )
    ps = (
        jax.random.normal(k3, (num_groups, in_size, out_size), jnp.float32)
        * 0.1
    ).astype(jnp.bfloat16)
    ps_t = jnp.swapaxes(ps, 1, 2)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=128, tile_n=256, bucket_base=128
    )

    ref = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        gs,
        num_groups,
        rhs_scale=rhs_scale,
        partial_sum=ps,
        tile_info=tiles,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=False,
    )
    actual = tgmm_v2.tgmm_v2(
        lhs,
        grad,
        gs,
        num_groups,
        rhs_scale=rhs_scale,
        partial_sum=ps_t,
        tile_info=tiles,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        transpose_out=True,
    )
    self.assertEqual(actual.shape, (num_groups, out_size, in_size))
    # Empty group 0 preserves its partial_sum slice bit-for-bit.
    chex.assert_trees_all_equal(actual[0], ps_t[0])
    chex.assert_trees_all_close(
        actual, jnp.swapaxes(ref, 1, 2), rtol=1e-2, atol=2e-2
    )

  def test_tgmm_transpose_out_partial_sum_aliases_in_place(self):
    """Tile-aligned [G, N, K] partial_sum aliases output without padding."""
    batch_size, in_size, out_size, num_groups = 256, 256, 384, 4
    gs = get_group_sizes(batch_size, num_groups)
    k0, k1, k2 = jax.random.split(jax.random.key(607), 3)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    grad = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    ps_t = jax.random.normal(
        k2, (num_groups, out_size, in_size), dtype=jnp.bfloat16
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=128, tile_n=128, bucket_base=128
    )

    plain = jax.jit(
        lambda l, g, s: tgmm_v2.tgmm_v2(
            l,
            g,
            s,
            num_groups,
            tile_info=tiles,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
            transpose_out=True,
        )
    )
    plain_text = plain.lower(lhs, grad, gs).compile().as_text()
    assert plain_text is not None
    self.assertEqual(plain_text.count("output_to_operand_aliasing"), 0)

    fused = jax.jit(
        lambda l, g, s, p: tgmm_v2.tgmm_v2(
            l,
            g,
            s,
            num_groups,
            partial_sum=p,
            tile_info=tiles,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
            transpose_out=True,
        )
    )
    fused_text = fused.lower(lhs, grad, gs, ps_t).compile().as_text()
    assert fused_text is not None
    self.assertGreater(fused_text.count("output_to_operand_aliasing"), 0)
    self.assertNotIn("pad(", fused_text)

  def test_tgmm_transpose_out_validation_errors(self):
    """Validates partial_sum shape and dtype when transpose_out=True."""
    lhs = jnp.zeros((128, 256), dtype=jnp.bfloat16)
    grad = jnp.zeros((128, 384), dtype=jnp.bfloat16)
    gs = get_group_sizes(128, 4)

    # Unswapped [G, K, N] partial_sum when transpose_out=True expects [G, N, K].
    with self.assertRaisesRegex(AssertionError, "partial_sum shape"):
      tgmm_v2.tgmm_v2(
          lhs,
          grad,
          gs,
          4,
          partial_sum=jnp.zeros((4, 256, 384), dtype=jnp.bfloat16),
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          transpose_out=True,
      )
    # Wrong partial_sum dtype.
    with self.assertRaisesRegex(ValueError, "must match output dtype"):
      tgmm_v2.tgmm_v2(
          lhs,
          grad,
          gs,
          4,
          partial_sum=jnp.zeros((4, 384, 256), dtype=jnp.float32),
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          transpose_out=True,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="unsupported_leading_dim",
          bad_shape=(5, 1, 384),
          exc_type=NotImplementedError,
          err_regex=r"lhs_scale\.shape|lhs_scale;",
      ),
      dict(
          testcase_name="invalid_middle_dim",
          bad_shape=(1, 2, 384),
          exc_type=ValueError,
          err_regex=r"lhs_scale\.shape|lhs_scale;",
      ),
      dict(
          testcase_name="mismatched_channel_dim",
          bad_shape=(1, 1, 255),
          exc_type=ValueError,
          err_regex=r"lhs_scale\.shape|lhs_scale;",
      ),
      dict(
          testcase_name="rank_2_scale",
          bad_shape=(1, 384),
          exc_type=ValueError,
          err_regex=r"lhs_scale\.shape|lhs_scale;",
      ),
  )
  def test_tgmm_transpose_out_invalid_rhs_scale_shape(
      self, bad_shape, exc_type, err_regex
  ):
    """Rejects unsupported rhs_scale (-> lhs_scale) shapes cleanly."""
    lhs = jnp.zeros((128, 256), dtype=jnp.bfloat16)
    grad = jnp.zeros((128, 384), dtype=jnp.bfloat16)
    gs = get_group_sizes(128, 4)
    with self.assertRaisesRegex(exc_type, err_regex):
      tgmm_v2.tgmm_v2(
          lhs,
          grad,
          gs,
          4,
          rhs_scale=jnp.ones(bad_shape, dtype=jnp.float32),
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          transpose_out=True,
      )

  @parameterized.product(
      dtype=[jnp.bfloat16, jnp.int8, jnp.float8_e4m3fn],
      has_scale=[False, True],
      has_bias=[False, True],
      fuse_act=[None, "silu"],
  )
  def test_transpose_rhs_with_scale_bias_and_fuse_act(
      self, dtype, has_scale, has_bias, fuse_act
  ):
    """Native transpose_rhs matches swapped-axes 2D gmm_v2 across epilogues.

    This test sets maybe_quantize_lhs=False, so lhs must already be in a dtype
    compatible with rhs (`dtype`) for the TPU MXU.
    """
    if dtype == jnp.float8_e4m3fn and pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 is only supported after TPU generation 5")
    if dtype == jnp.bfloat16 and has_scale:
      self.skipTest("rhs_scale only applies to quantized rhs")

    batch_size, in_size, out_size, num_groups = 256, 512, 256, 4
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    k0, k1, k2 = jax.random.split(jax.random.key(11), 3)
    lhs_f = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, rhs_n), jnp.bfloat16, -1, 1
    )
    lhs_scale = None
    rhs_scale = None
    if dtype == jnp.bfloat16:
      lhs = lhs_f
      rhs = rhs_f
    elif dtype == jnp.float8_e4m3fn:
      lhs = lhs_f.astype(jnp.float8_e4m3fn)
      if has_scale:
        rhs, rhs_scale_q = quantize_tensor(
            rhs_f, jnp.dtype(dtype), axis=1, block_size=256
        )
        rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
      else:
        rhs = rhs_f.astype(jnp.float8_e4m3fn)
    else:
      lhs, lhs_scale_q = quantize_tensor(
          lhs_f.reshape(1, -1),
          jnp.dtype(dtype),
          axis=1,
          block_size=lhs_f.size,
      )
      lhs = lhs.reshape(lhs_f.shape)
      lhs_scale = lhs_scale_q.reshape(1, 1)
      rhs, rhs_scale_q = quantize_tensor(
          rhs_f, jnp.dtype(dtype), axis=1, block_size=256
      )
      rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2) if has_scale else None
    rhs_t = jnp.swapaxes(rhs, 1, 2)

    rhs_bias = None
    if has_bias:
      rhs_bias = jax.random.uniform(
          k2, (num_groups, 1, rhs_n), jnp.bfloat16, -1, 1
      )
    group_sizes = jnp.array([60, 0, 100, 50], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    common = dict(
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        lhs_scale=lhs_scale,
        tile_info=tiles,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.float32,
    )
    expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes, **common)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    actual = gmm_v2.gmm_v2(
        lhs, rhs_t, group_sizes, transpose_rhs=True, **common  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      rhs_dtype=[jnp.int8, jnp.float8_e4m3fn],
      fuse_act=[None, "silu"],
  )
  def test_transpose_rhs_with_lhs_quantization(self, rhs_dtype, fuse_act):
    """Native transpose_rhs matches 2D gmm_v2 with in-kernel lhs quantization."""
    if rhs_dtype == jnp.float8_e4m3fn and pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 is only supported after TPU generation 5")

    batch_size, in_size, out_size, num_groups = 256, 512, 256, 4
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    k0, k1 = jax.random.split(jax.random.key(13), 2)
    lhs = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, rhs_n), jnp.bfloat16, -1, 1
    )
    rhs, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(rhs_dtype), axis=1, block_size=256
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_t = jnp.swapaxes(rhs, 1, 2)
    group_sizes = jnp.array([60, 0, 100, 50], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    common = dict(
        rhs_scale=rhs_scale,
        tile_info=tiles,
        fuse_act=fuse_act,
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.float32,
    )
    expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes, **common)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    actual = gmm_v2.gmm_v2(
        lhs, rhs_t, group_sizes, transpose_rhs=True, **common  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      fuse_act=[None, "silu"],
  )
  def test_transpose_rhs_pre_matmul_dequant(self, fuse_act):
    """Native transpose_rhs matches 2D gmm_v2 for sub-MXU rhs quant blocks."""
    batch_size, in_size, out_size, num_groups = 256, 512, 256, 4
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    k0, k1 = jax.random.split(jax.random.key(15), 2)
    lhs = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, rhs_n), jnp.bfloat16, -1, 1
    )
    # block_size=64 < mxu_column_size (128 or 256) triggers pre-matmul dequant.
    rhs, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.int8), axis=1, block_size=64
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_t = jnp.swapaxes(rhs, 1, 2)
    group_sizes = jnp.array([60, 0, 100, 50], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    common = dict(
        rhs_scale=rhs_scale,
        tile_info=tiles,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.float32,
    )
    expected = gmm_v2.gmm_v2(lhs, rhs, group_sizes, **common)  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    actual = gmm_v2.gmm_v2(
        lhs, rhs_t, group_sizes, transpose_rhs=True, **common  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    assert_arrays_all_close(actual, expected)

  @parameterized.product(
      transpose_rhs=[False, True],
  )
  def test_pre_matmul_dequant_sub_mxu_single_k_block(self, transpose_rhs):
    """Pre-matmul dequant handles size_k=quant_block_size < tile_k."""
    batch_size, in_size, out_size, num_groups = 128, 64, 256, 4
    k0, k1 = jax.random.split(jax.random.key(17), 2)
    lhs = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    # quant_block_size=64 == size_k < mxu_column_size triggers
    # should_dequantize_before_matmul with num_quant_blocks_per_tile_k=1 and
    # padded tile_k=128.
    rhs, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.int8), axis=1, block_size=in_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_in = jnp.swapaxes(rhs, 1, 2) if transpose_rhs else rhs
    group_sizes = jnp.array([32, 0, 64, 32], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=128, tile_n=128, bucket_base=128
    )

    expected = reference_gmm(lhs, rhs, group_sizes, rhs_scale=rhs_scale)
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        group_sizes,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    assert_arrays_all_close(actual, expected)

  def test_transpose_rhs_shape_mismatch_raises(self):
    """validate_inputs raises ValueError when rhs K disagrees with lhs K."""
    lhs = jnp.zeros((128, 256), dtype=jnp.bfloat16)
    rhs_wrong_k = jnp.zeros((4, 128, 512), dtype=jnp.bfloat16)
    group_sizes = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "rhs shape mismatch"):
      gmm_v2.gmm_v2(lhs, rhs_wrong_k, group_sizes, transpose_rhs=True)
    with self.assertRaisesRegex(ValueError, "rhs shape mismatch"):
      gmm_v2.gmm_v2(lhs, rhs_wrong_k, group_sizes, transpose_rhs=False)

  @parameterized.product(
      transpose_rhs=[False, True],
      fuse_act=[None, "silu"],
  )
  def test_gmm_rhs_buffer_count_on_tpu(self, transpose_rhs, fuse_act):
    """Explicit rhs_buffer_count=2 matches default output bit-for-bit."""
    m_rows, in_size, out_size = 256, 256, 256
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    gs = jnp.array([31, 0, 129, 64], dtype=jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(404), 2)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_shape = (4, rhs_n, in_size) if transpose_rhs else (4, in_size, rhs_n)
    rhs = (jax.random.normal(k1, rhs_shape, dtype=jnp.float32) * 0.1).astype(
        jnp.bfloat16
    )

    base_tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )
    expected = gmm_v2.gmm_v2(
        lhs,
        rhs,
        gs,
        tile_info=base_tiles,
        transpose_rhs=transpose_rhs,
        fuse_act=fuse_act,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    opt_tiles = gmm_v2.TileSizes(
        tile_m=128,
        tile_k=256,
        tile_n=128,
        bucket_base=128,
        rhs_buffer_count=2,
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        gs,
        tile_info=opt_tiles,
        transpose_rhs=transpose_rhs,
        fuse_act=fuse_act,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  def test_gmm_rhs_buffer_count_metadata_and_scope(self):
    """Default TileSizes uses 3 RHS buffers (-rhsbuf_3); 2 emits -rhsbuf_2."""
    lhs = jnp.zeros((256, 256), dtype=jnp.bfloat16)
    rhs = jnp.zeros((4, 256, 512), dtype=jnp.bfloat16)
    gs = jnp.array([64, 64, 64, 64], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=256, bucket_base=128
    )
    dummy_meta = gmm_v2.MetadataRef(
        gm_id_to_group_id=jnp.zeros((8,), dtype=jnp.int32),
        gm_id_to_m_offset=jnp.zeros((9,), dtype=jnp.int32),
    )

    base_cfgs = gmm_v2.make_gmm_configs(
        lhs,
        rhs,
        None,
        None,
        None,
        gs,
        off,
        tile_info=tiles,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    (_, base_rhs_spec, _, _), _ = gmm_v2.generate_block_specs(
        dummy_meta, base_cfgs, num_gm=jnp.int32(4)
    )
    self.assertEqual(base_cfgs.tiles.rhs_buffer_count, 3)
    self.assertEqual(base_rhs_spec.weight.pipeline_mode.buffer_count, 3)
    base_meta = gmm_v2.get_metadata(base_cfgs)
    self.assertEqual(base_meta.pop("tiles.rhs_buffer_count"), 3)
    base_scope = gmm_v2.get_scope_name(base_cfgs)
    self.assertIn("-rhsbuf_3", base_scope)

    opt_tiles = dataclasses.replace(tiles, rhs_buffer_count=2)
    opt_cfgs = dataclasses.replace(base_cfgs, tiles=opt_tiles)
    (_, opt_rhs_spec, _, _), _ = gmm_v2.generate_block_specs(
        dummy_meta, opt_cfgs, num_gm=jnp.int32(4)
    )
    self.assertEqual(opt_cfgs.tiles.rhs_buffer_count, 2)
    self.assertEqual(opt_rhs_spec.weight.pipeline_mode.buffer_count, 2)
    opt_meta = gmm_v2.get_metadata(opt_cfgs)
    self.assertEqual(opt_meta.pop("tiles.rhs_buffer_count"), 2)
    self.assertEqual(opt_meta, base_meta)
    opt_scope = gmm_v2.get_scope_name(opt_cfgs)
    self.assertIn("-rhsbuf_2", opt_scope)
    self.assertEqual(opt_scope, base_scope.replace("-rhsbuf_3", "-rhsbuf_2"))

  @parameterized.parameters(1, 0, -1)
  def test_rejects_invalid_rhs_buffer_count(self, invalid_count):
    with self.assertRaisesRegex(ValueError, "rhs_buffer_count must be >= 2"):
      gmm_v2.TileSizes(
          tile_m=128,
          tile_k=256,
          tile_n=256,
          bucket_base=128,
          rhs_buffer_count=invalid_count,
      )


_VMEM_LIMIT_BYTES = int(64 * 1024 * 1024 * 0.9)


def _make_dims(size_m: int, size_k: int, size_n: int) -> gmm_v2.Dimensions:
  return gmm_v2.Dimensions(
      size_m=size_m,
      size_k=size_k,
      size_n=size_n,
      size_group=128,
      size_lhs_group=128,
      size_lhs_sublane=8,
  )


def _bf16_input_configs(is_transposed: bool = False) -> gmm_v2.InputConfigs:
  return gmm_v2.InputConfigs(
      dtype=jnp.dtype(jnp.bfloat16),
      quant_dtype=None,
      has_scale=False,
      has_bias=False,
      quant_block_size=None,
      is_transposed=is_transposed,
  )


def _mock_tpu_info(
    num_cores: int,
    generation: int = 5,
    chip_version: gmm_v2.pltpu.ChipVersion | None = None,
    mxu_column_size: int = 128,
    num_sublanes: int = 8,
) -> mock.Mock:
  mock_tpu_info = mock.create_autospec(
      gmm_v2.pltpu.TpuInfo, instance=True, spec_set=False
  )
  mock_tpu_info.num_lanes = 128
  mock_tpu_info.num_sublanes = num_sublanes
  mock_tpu_info.mxu_column_size = mxu_column_size
  mock_tpu_info.generation = generation
  mock_tpu_info.num_cores = num_cores
  mock_tpu_info.chip_version = chip_version
  mock.seal(mock_tpu_info)
  return mock_tpu_info


class GmmV2CalculateTilingTest(parameterized.TestCase):
  """Tests for calculate_tiling edge cases regarding vmem floor limits."""

  @parameterized.named_parameters(
      dict(
          testcase_name="tile_n_floor_overshoot_memory_fits",
          # tile_n shrinks to limit, but actually goes slightly below it due to
          # alignment/math. The memory actually fits. We expect tile_n to step
          # back up to the limit (or its aligned nearest above limit) and tile_k
          # should not shrink because memory fits.
          vmem_limit=3000000,
          expected_tile_n_less_than_limit=False,
      ),
      dict(
          testcase_name="tile_n_floor_overshoot_memory_exceeded",
          # tile_n shrinks to limit, memory is still exceeded. tile_n steps back
          # up and then tile_k shrinks to fit.
          vmem_limit=1000000,
          expected_tile_n_less_than_limit=False,
      ),
  )
  @mock.patch("tokamax._src.ops.gmm_v2.gmm_v2.pltpu.get_tpu_info")
  def test_calculate_tiling_edge_cases(
      self, mock_get_tpu_info, vmem_limit, expected_tile_n_less_than_limit
  ):
    mock_tpu_info = mock.MagicMock()
    mock_tpu_info.num_lanes = 128
    mock_tpu_info.num_sublanes = 8
    mock_tpu_info.mxu_column_size = 128
    mock_get_tpu_info.return_value = mock_tpu_info

    dims = gmm_v2.Dimensions(
        size_m=512,
        size_k=4096,
        size_n=4096,
        size_group=1,
        size_lhs_group=1,
        size_lhs_sublane=8,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
        is_transposed=False,
    )

    tiles = gmm_v2.calculate_tiling(
        dims=dims,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        vmem_limit_bytes=vmem_limit,
    )

    tile_n_limit = mock_tpu_info.mxu_column_size * 2
    if not expected_tile_n_less_than_limit:
      self.assertGreaterEqual(tiles.tile_n, tile_n_limit)

  @mock.patch.object(gmm_v2.pltpu, "get_tpu_info")
  def test_lhs_buffer_count_fallback(self, mock_get_tpu_info):
    mock_tpu_info = mock.create_autospec(
        gmm_v2.pltpu.TpuInfo, instance=True, spec_set=False
    )
    mock_tpu_info.num_lanes = 128
    mock_tpu_info.num_sublanes = 8
    mock_tpu_info.mxu_column_size = 128
    mock.seal(mock_tpu_info)
    mock_get_tpu_info.return_value = mock_tpu_info

    dims = gmm_v2.Dimensions(
        size_m=256,
        size_k=1024,
        size_n=1024,
        size_group=1,
        size_lhs_group=1,
        size_lhs_sublane=8,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
        is_transposed=False,
    )

    # Test with very large memory limit -> should use 3 buffers
    tiles_large = gmm_v2.calculate_tiling(
        dims=dims,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        vmem_limit_bytes=100000000,
    )
    self.assertEqual(tiles_large.lhs_buffer_count, 3)

    # Calculate memory for a 3-buffer tile vs 2-buffer tile to find the threshold
    # Instead of guessing, we can try a limit that allows the exact tiles_large sizes
    # for 2 buffers, but rejects it for 3 buffers.
    # LHS vmem = lhs_buffer_count * tm * tk * 2 bytes.
    # RHS weight vmem = 3 * tk * tn * 2 bytes (always 3 buffers).
    tk, tn, tm = tiles_large.tile_k, tiles_large.tile_n, tiles_large.tile_m
    rhs_weight_size = tk * tn * 2
    lhs_tile_size = tm * tk * 2
    acc_vmem = tm * tn * 4
    out_vmem = 2 * tm * tn * 2
    base_vmem = acc_vmem + out_vmem + 3 * rhs_weight_size

    # Limit to enough memory for 2 buffers but not 3 buffers
    tight_limit = base_vmem + 2 * lhs_tile_size

    tiles_tight = gmm_v2.calculate_tiling(
        dims=dims,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        vmem_limit_bytes=tight_limit,
    )
    self.assertEqual(tiles_tight.lhs_buffer_count, 2)

    # Ensure tiles_tight was able to preserve the same tile sizes as tiles_large
    # (since the whole point of falling back to 2 is to avoid shrinking tiles)
    self.assertEqual(tiles_tight.tile_m, tiles_large.tile_m)
    self.assertEqual(tiles_tight.tile_n, tiles_large.tile_n)
    self.assertEqual(tiles_tight.tile_k, tiles_large.tile_k)

  @mock.patch.object(gmm_v2.pltpu, "get_tpu_info")
  def test_calculate_tiling_tpu_gen8(self, mock_get_tpu_info):
    mock_tpu_info = mock.create_autospec(
        gmm_v2.pltpu.TpuInfo, instance=True, spec_set=False
    )
    mock_tpu_info.num_lanes = 128
    mock_tpu_info.num_sublanes = 8
    mock_tpu_info.mxu_column_size = 128
    mock_tpu_info.generation = 8
    mock.seal(mock_tpu_info)
    mock_get_tpu_info.return_value = mock_tpu_info

    # 1. qwen_3_5_prefill_down: 81920 tokens, 64 groups of 1280
    dims_down = gmm_v2.Dimensions(
        size_m=81920,
        size_k=1024,
        size_n=4096,
        size_group=64,
        size_lhs_group=1,
        size_lhs_sublane=8,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs_down = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=True,
        has_bias=False,
        quant_block_size=1024,
        is_transposed=False,
    )
    vmem_limit_bytes = int(192 * 1024 * 1024 * 0.9)
    tiles_down = gmm_v2.calculate_tiling(
        dims=dims_down,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs_down,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    # At most 2 buckets on TPU8, to stay within instruction memory.
    self.assertEqual(tiles_down.tile_m, 512)
    self.assertEqual(tiles_down.bucket_base, 256)

    # 2. qwen_3_5_prefill_conc8_gate_up: 163840 tokens, 64 groups of 2560
    dims_conc8 = gmm_v2.Dimensions(
        size_m=163840,
        size_k=4096,
        size_n=2048,
        size_group=64,
        size_lhs_group=1,
        size_lhs_sublane=8,
    )
    rhs_cfgs_gateup = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=True,
        has_bias=False,
        quant_block_size=4096,
        is_transposed=False,
    )
    tiles_conc8 = gmm_v2.calculate_tiling(
        dims=dims_conc8,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs_gateup,
        vmem_limit_bytes=vmem_limit_bytes,
        fuse_act="silu",
    )
    self.assertEqual(tiles_conc8.tile_m, 512)
    self.assertEqual(tiles_conc8.bucket_base, 256)
    self.assertGreaterEqual(tiles_conc8.lhs_buffer_count, 3)

  @parameterized.named_parameters(
      dict(
          testcase_name="fwd",
          size_k=2048,
          size_n=1280,
          is_transposed=False,
          fuse_act=None,
          expected_tile_n=640,
      ),
      dict(
          testcase_name="fwd_fused_act",
          size_k=2048,
          size_n=2 * 1280,
          is_transposed=False,
          fuse_act="silu",
          expected_tile_n=640,
      ),
      dict(
          testcase_name="dlhs",
          size_k=1280,
          size_n=2048,
          is_transposed=True,
          fuse_act=None,
          expected_tile_n=1024,
      ),
      dict(
          testcase_name="odd_lane_multiple_fwd",
          size_k=1408,
          size_n=1664,
          is_transposed=False,
          fuse_act=None,
          expected_tile_n=896,
      ),
      dict(
          testcase_name="odd_lane_multiple_dlhs",
          size_k=1664,
          size_n=1408,
          is_transposed=True,
          fuse_act=None,
          expected_tile_n=768,
      ),
  )
  def test_calculate_tiling_megacore_splits_n(
      self,
      size_k: int,
      size_n: int,
      is_transposed: bool,
      fuse_act: str | None,
      expected_tile_n: int,
  ) -> None:
    # With MegaCore, only the n grid dimension is split across TensorCores, so
    # the n tiles must be a multiple of num_cores even when a single n tile
    # fits in VMEM.
    dims = _make_dims(size_m=98304, size_k=size_k, size_n=size_n)
    rhs_cfgs = _bf16_input_configs(is_transposed=is_transposed)
    size_n_per_rhs = size_n // 2 if fuse_act else size_n

    for num_cores, disable_multi_core_mode, want_tile_n in (
        (1, False, size_n_per_rhs),
        (2, True, size_n_per_rhs),
        (2, False, expected_tile_n),
    ):
      with self.subTest(
          num_cores=num_cores, disable_multi_core_mode=disable_multi_core_mode
      ):
        with (
            mock.patch.object(
                gmm_v2.pltpu,
                "get_tpu_info",
                return_value=_mock_tpu_info(num_cores=num_cores),
            ),
            config.disable_multi_core_mode(disable_multi_core_mode),
        ):
          tiles = gmm_v2.calculate_tiling(
              dims=dims,
              lhs_cfgs=_bf16_input_configs(),
              rhs_cfgs=rhs_cfgs,
              vmem_limit_bytes=_VMEM_LIMIT_BYTES,
              fuse_act=fuse_act,
          )
        self.assertEqual(tiles.tile_n, want_tile_n)
        self.assertEqual(tiles.tile_k, size_k)
        self.assertEqual(tiles.tile_n % 128, 0)
        if num_cores > 1 and not disable_multi_core_mode:
          self.assertEqual(pl.cdiv(size_n_per_rhs, tiles.tile_n) % num_cores, 0)

  @parameterized.named_parameters(
      # Tiles of 128 would be below the MXU-stall floor of 256.
      dict(testcase_name="below_tile_n_floor", size_n=256, is_out_fused=False),
      # Fused outputs require exact tile_n divisibility, so odd lane multiples
      # cannot use a padded MegaCore split.
      dict(testcase_name="fused_output_odd_lanes", size_n=384, is_out_fused=True),
  )
  def test_calculate_tiling_megacore_keeps_unsplittable_n(
      self, size_n: int, is_out_fused: bool
  ) -> None:
    dims = _make_dims(size_m=4096, size_k=1024, size_n=size_n)
    with (
        mock.patch.object(
            gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(2)
        ),
        config.disable_multi_core_mode(False),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=False),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          is_out_fused=is_out_fused,
      )
    self.assertEqual(tiles.tile_n, size_n)

  def test_calculate_tiling_megacore_rounds_up_vmem_split(self) -> None:
    # VMEM pressure alone yields 3 n tiles; MegaCore rounds that up to 4.
    dims = _make_dims(size_m=4096, size_k=4096, size_n=4096)
    vmem_limit_bytes = 48 * 1024 * 1024
    with mock.patch.object(
        gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(1)
    ):
      single_core_tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=False),
          vmem_limit_bytes=vmem_limit_bytes,
      )
    with (
        mock.patch.object(
            gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(2)
        ),
        config.disable_multi_core_mode(False),
    ):
      megacore_tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=False),
          vmem_limit_bytes=vmem_limit_bytes,
      )
    self.assertEqual(pl.cdiv(4096, single_core_tiles.tile_n), 3)
    self.assertEqual(megacore_tiles.tile_n, 1024)

  @parameterized.named_parameters(
      dict(testcase_name="avg_32_clamped_to_base", size_m=4096, want_tile_m=256),
      dict(testcase_name="avg_256", size_m=32768, want_tile_m=256),
      dict(testcase_name="avg_768", size_m=98304, want_tile_m=768),
      dict(testcase_name="avg_1024", size_m=131072, want_tile_m=1024),
  )
  def test_calculate_tiling_transposed_caps_tile_m_at_avg_group_size(
      self, size_m: int, want_tile_m: int
  ) -> None:
    dims = _make_dims(size_m=size_m, size_k=1280, size_n=2048)
    with (
        mock.patch.object(
            gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(2)
        ),
        config.disable_multi_core_mode(False),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=True),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      )
    self.assertEqual(tiles.tile_m, want_tile_m)
    self.assertEqual(tiles.bucket_base, 256)
    self.assertEqual(tiles.tile_n, 1024)

  def test_calculate_tiling_transposed_uses_global_group_count_for_ep(
      self,
  ) -> None:
    # Under expert parallelism `size_lhs_group` holds the global group count
    # across which `size_m` rows are routed (`131072 // 512 == 256`).
    dims = gmm_v2.Dimensions(
        size_m=131072,
        size_k=1280,
        size_n=2048,
        size_group=64,
        size_lhs_group=512,
        size_lhs_sublane=8,
    )
    with (
        mock.patch.object(
            gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(2)
        ),
        config.disable_multi_core_mode(False),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=True),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      )
    self.assertEqual(tiles.tile_m, 256)

  @parameterized.parameters(2048, 4096, 16384, 32768)
  def test_calculate_tiling_forward_preserves_tile_m_on_small_m(
      self, size_m: int
  ) -> None:
    dims = _make_dims(size_m=size_m, size_k=2048, size_n=1280)
    with (
        mock.patch.object(
            gmm_v2.pltpu, "get_tpu_info", return_value=_mock_tpu_info(2)
        ),
        config.disable_multi_core_mode(False),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(is_transposed=False),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      )
    self.assertEqual(tiles.tile_m, 512)
    self.assertEqual(tiles.bucket_base, 128)
    self.assertEqual(tiles.tile_n, 640)

  @parameterized.named_parameters(
      dict(
          testcase_name="megacore_384_no_padded_n",
          size_k=384,
          size_n=384,
          num_cores=2,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          want_tile_k=384,
          want_tile_n=384,
      ),
      dict(
          testcase_name="tight_vmem_384_skips_256_k",
          size_k=384,
          size_n=384,
          num_cores=2,
          vmem_limit_bytes=1000 * 1024,
          want_tile_k=128,
          want_tile_n=384,
      ),
      dict(
          testcase_name="tight_vmem_1152_n_finds_exact_384",
          size_k=384,
          size_n=1152,
          num_cores=2,
          vmem_limit_bytes=3000 * 1024,
          want_tile_k=384,
          want_tile_n=384,
      ),
      dict(
          testcase_name="tight_vmem_640_n_reverts_indivisible_limit",
          size_k=384,
          size_n=640,
          num_cores=2,
          vmem_limit_bytes=2000 * 1024,
          want_tile_k=128,
          want_tile_n=640,
      ),
  )
  def test_calculate_tiling_rhs_contract_scale_exact_divisibility(
      self,
      size_k: int,
      size_n: int,
      num_cores: int,
      vmem_limit_bytes: int,
      want_tile_k: int,
      want_tile_n: int,
  ) -> None:
    dims = _make_dims(size_m=256, size_k=size_k, size_n=size_n)
    rhs_cfgs = gmm_v2.InputConfigs(
        quant_dtype=None,
        quant_block_size=None,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        is_transposed=True,
    )
    with (
        mock.patch.object(
            gmm_v2.pltpu,
            "get_tpu_info",
            return_value=_mock_tpu_info(num_cores=num_cores),
        ),
        config.disable_multi_core_mode(False),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=vmem_limit_bytes,
          rhs_dequant_dtype=jnp.dtype(jnp.bfloat16),
          contract_scale_mode=gmm_v2.ContractScaleMode.RHS_DEQUANT,
      )
    self.assertEqual(tiles.tile_k, want_tile_k)
    self.assertEqual(tiles.tile_n, want_tile_n)
    self.assertEqual(size_k % tiles.tile_k, 0)
    self.assertEqual(size_n % tiles.tile_n, 0)

  @parameterized.parameters(8, 16)
  def test_calculate_tiling_lhs_contract_scale_uses_f32_acc_vmem(
      self, num_sublanes: int
  ) -> None:
    tm, tk, tn = 128, 512, 1024
    dims = _make_dims(size_m=tm, size_k=tk, size_n=tn)
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.float8_e5m2),
        quant_block_size=tk,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.float8_e5m2),
        quant_dtype=None,
        quant_block_size=tk,
        is_transposed=False,
    )
    tpu_info = _mock_tpu_info(
        num_cores=1, generation=7, num_sublanes=num_sublanes
    )
    # Exact VMEM estimate for (tm=128, tn=1024, tk=512) with lhs_buffer_count=2.
    lhs_vmem = 2 * tm * tk * 2 + tm * tk * 1
    rhs_weight_vmem = 3 * tk * tn * 1
    rhs_scale_vmem = 2 * (tpu_info.num_sublanes * tk * 4)
    out_vmem = 2 * tm * tn * 2
    vmem_with_bf16_acc = (
        lhs_vmem + rhs_weight_vmem + rhs_scale_vmem + tm * tn * 2 + out_vmem
    )
    vmem_with_f32_acc = vmem_with_bf16_acc + tm * tn * 2
    # Strictly above the 2-byte-acc + scale budget so only the 4-byte acc
    # surcharge forces tile_n to shrink.
    tight_limit = vmem_with_f32_acc - 1
    self.assertGreater(tight_limit, vmem_with_bf16_acc)

    with mock.patch.object(
        gmm_v2.pltpu,
        "get_tpu_info",
        return_value=tpu_info,
    ):
      tiles_none = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=tight_limit,
          contract_scale_mode=gmm_v2.ContractScaleMode.NONE,
      )
      tiles_lhs_scale_tight = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=tight_limit,
          contract_scale_mode=gmm_v2.ContractScaleMode.LHS_SCALE,
      )
      tiles_lhs_scale_exact = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=vmem_with_f32_acc,
          contract_scale_mode=gmm_v2.ContractScaleMode.LHS_SCALE,
      )
    self.assertEqual((tiles_none.tile_k, tiles_none.tile_n), (tk, tn))
    self.assertEqual(
        (tiles_lhs_scale_tight.tile_k, tiles_lhs_scale_tight.tile_n),
        (tk, tn // 2),
    )
    self.assertEqual(
        (tiles_lhs_scale_exact.tile_k, tiles_lhs_scale_exact.tile_n), (tk, tn)
    )

  @parameterized.product(
      size_m=(512, 4096, 16384),
      chip_version=(None, gmm_v2.pltpu.ChipVersion.TPU_V5E),
  )
  def test_calculate_tiling_v5e_caps_tile_m(
      self, size_m: int, chip_version: gmm_v2.pltpu.ChipVersion | None
  ) -> None:
    # MoE forward call with int8 weights and online int8 LHS quantization.
    dims = gmm_v2.Dimensions(
        size_m=size_m,
        size_k=4096,
        size_n=2048,
        size_group=64,
        size_lhs_group=64,
        size_lhs_sublane=32,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.int8),
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.int8),
        quant_dtype=jnp.dtype(jnp.int8),
        has_scale=True,
        has_bias=False,
        quant_block_size=4096,
        is_transposed=False,
    )
    with mock.patch.object(
        gmm_v2.pltpu,
        "get_tpu_info",
        return_value=_mock_tpu_info(1, chip_version=chip_version),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      )
    self.assertEqual(tiles.bucket_base, 128)
    self.assertEqual(tiles.tile_m, 256 if chip_version else 512)

  @parameterized.product(
      shape=(
          # (size_k, size_n, rhs dtype, v5e tile_m)
          (1408, 1664, jnp.float32, 512),
          (2048, 2048, jnp.bfloat16, 512),
          (2176, 2048, jnp.bfloat16, 256),
      ),
      chip_version=(None, gmm_v2.pltpu.ChipVersion.TPU_V5E),
  )
  def test_calculate_tiling_v5e_weight_tile_size(
      self,
      shape: tuple[int, int, jax.typing.DTypeLike, int],
      chip_version: gmm_v2.pltpu.ChipVersion | None,
  ) -> None:
    # MoE forward call with bf16 LHS, ~1k rows per group. On v5e, tile_m is
    # capped at 256 only when tile_k * tile_n is above 2**22.
    size_k, size_n, rhs_dtype, v5e_tile_m = shape
    dims = gmm_v2.Dimensions(
        size_m=65536,
        size_k=size_k,
        size_n=size_n,
        size_group=64,
        size_lhs_group=64,
        size_lhs_sublane=16,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(rhs_dtype),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
        is_transposed=False,
    )
    with mock.patch.object(
        gmm_v2.pltpu,
        "get_tpu_info",
        return_value=_mock_tpu_info(1, chip_version=chip_version),
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      )
    self.assertEqual((tiles.tile_k, tiles.tile_n), (size_k, size_n))
    self.assertEqual(tiles.bucket_base, 128)
    self.assertEqual(tiles.tile_m, v5e_tile_m if chip_version else 512)

  @parameterized.parameters(8, 16)
  def test_calculate_tiling_rhs_scale_sublane_padding(
      self, num_sublanes: int
  ) -> None:
    dims = gmm_v2.Dimensions(
        size_m=98304,
        size_k=7168,
        size_n=6144,
        size_group=24,
        size_lhs_group=24,
        size_lhs_sublane=8,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=True,
        has_bias=False,
        quant_block_size=512,
        is_transposed=False,
    )
    tpu_info = _mock_tpu_info(
        num_cores=1,
        generation=7,
        mxu_column_size=256,
        num_sublanes=num_sublanes,
    )
    # Exact VMEM estimate for (tm=256, tk=7168, tn=1024, lhs_buffer_count=3)
    # with 14 f32 scale blocks padded to tpu_info.num_sublanes sublanes each.
    tm, tk, tn = 256, 7168, 1024
    num_blocks = tk // 512
    vmem_3buf_padded = (
        (3 * tm * tk * 2 + tm * tk)
        + 2 * (3 * tk * tn + 2 * num_blocks * tpu_info.num_sublanes * tn * 4)
        + tm * (2 * tn) * 2
        + 2 * tm * tn * 2
    )
    with mock.patch.object(
        gmm_v2.pltpu,
        "get_tpu_info",
        return_value=tpu_info,
    ):
      tiles = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          fuse_act="silu",
      )
      tiles_below_3buf = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=vmem_3buf_padded - 1,
          fuse_act="silu",
      )
      tiles_exact_3buf = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=vmem_3buf_padded,
          fuse_act="silu",
      )
    self.assertEqual((tiles.tile_m, tiles.tile_k, tiles.tile_n), (tm, tk, tn))
    self.assertEqual(tiles.lhs_buffer_count, 2)
    self.assertEqual(
        (
            tiles_below_3buf.tile_m,
            tiles_below_3buf.tile_k,
            tiles_below_3buf.tile_n,
        ),
        (tm, tk, tn),
    )
    self.assertEqual(tiles_below_3buf.lhs_buffer_count, 2)
    self.assertEqual(
        (
            tiles_exact_3buf.tile_m,
            tiles_exact_3buf.tile_k,
            tiles_exact_3buf.tile_n,
        ),
        (tm, tk, tn),
    )
    self.assertEqual(tiles_exact_3buf.lhs_buffer_count, 3)


class SplitForCoresTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(size=1280, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 640)),
      dict(size=2048, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 1024)),
      dict(size=4096, num_tiles=3, min_tile=256, allow_padding=True, expected=(4, 1024)),
      # 1536 / 2 = 768 is lane-aligned.
      dict(size=1536, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 768)),
      # Odd multiples of 128 lanes fall back to the fewest padded lane-aligned
      # tiles when allow_padding=True, and return None when allow_padding=False.
      dict(size=1408, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 768)),
      dict(size=1664, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 896)),
      dict(size=640, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 384)),
      dict(size=384, num_tiles=1, min_tile=256, allow_padding=True, expected=(2, 256)),
      dict(size=1408, num_tiles=1, min_tile=256, allow_padding=False, expected=None),
      dict(size=640, num_tiles=1, min_tile=256, allow_padding=False, expected=None),
      dict(size=640, num_tiles=1, min_tile=128, allow_padding=False, expected=None),
      dict(size=384, num_tiles=1, min_tile=128, allow_padding=False, expected=None),
      # Guard against cand where cdiv(size, tile) != cand (640 / 256 -> 3 != 4).
      dict(size=640, num_tiles=3, min_tile=256, allow_padding=True, expected=None),
      dict(size=256, num_tiles=1, min_tile=256, allow_padding=True, expected=None),
      dict(size=100, num_tiles=1, min_tile=100, allow_padding=True, expected=None),
  )
  def test_split_for_cores(
      self,
      size: int,
      num_tiles: int,
      min_tile: int,
      allow_padding: bool,
      expected: tuple[int, int] | None,
  ) -> None:
    self.assertEqual(
        gmm_v2.split_for_cores(
            size,
            num_tiles,
            num_cores=2,
            num_lanes=128,
            min_tile=min_tile,
            allow_padding=allow_padding,
        ),
        expected,
    )


class TgmmV2CalculateTilingTest(parameterized.TestCase):

  def _calculate_tgmm_tiling(
      self,
      size_k: int,
      size_n: int,
      num_cores: int,
      size_m: int = 98304,
      is_out_fused: bool = False,
      generation: int = 5,
  ) -> gmm_v2.TileSizes:
    dims = _make_dims(size_m=size_m, size_k=size_k, size_n=size_n)
    with (
        mock.patch.object(
            gmm_v2.pltpu,
            "get_tpu_info",
            return_value=_mock_tpu_info(
                num_cores=num_cores, generation=generation
            ),
        ),
        config.disable_multi_core_mode(False),
    ):
      return tgmm_v2.calculate_tgmm_tiling(
          dims=dims,
          lhs_cfgs=_bf16_input_configs(),
          rhs_cfgs=_bf16_input_configs(),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=jnp.dtype(jnp.bfloat16),
          acc_dtype=jnp.dtype(jnp.float32),
          target_zero_ref_bytes=2 * 1024 * 1024,
          is_out_fused=is_out_fused,
      )

  @parameterized.named_parameters(
      # Split the larger dimension so each core re-reads only the smaller
      # operand.
      dict(
          testcase_name="split_k",
          size_k=2048,
          size_n=1280,
          expected_tile_k=1024,
          expected_tile_n=1280,
      ),
      dict(
          testcase_name="split_n",
          size_k=1280,
          size_n=2048,
          expected_tile_k=1280,
          expected_tile_n=1024,
      ),
      # 640 cannot be split evenly, so prefer the exact split on n (512 -> 256).
      dict(
          testcase_name="split_n_when_k_is_unsplittable",
          size_k=640,
          size_n=512,
          expected_tile_k=640,
          expected_tile_n=256,
      ),
      # When both dims are odd multiples of 128, fall back to a padded split on
      # n, which avoids padding the output along k.
      dict(
          testcase_name="padded_split_n_odd_lanes",
          size_k=1408,
          size_n=1664,
          expected_tile_k=1408,
          expected_tile_n=896,
      ),
      dict(
          testcase_name="padded_split_n_odd_lanes_larger_k",
          size_k=1664,
          size_n=1408,
          expected_tile_k=1664,
          expected_tile_n=768,
      ),
      # n is too small to split, so fall back to a padded split on k.
      dict(
          testcase_name="padded_split_k_when_n_is_unsplittable",
          size_k=1408,
          size_n=128,
          expected_tile_k=768,
          expected_tile_n=128,
      ),
  )
  def test_calculate_tgmm_tiling_megacore(
      self,
      size_k: int,
      size_n: int,
      expected_tile_k: int,
      expected_tile_n: int,
  ) -> None:
    single_core_tiles = self._calculate_tgmm_tiling(size_k, size_n, 1)
    self.assertEqual(single_core_tiles.tile_k, size_k)
    self.assertEqual(single_core_tiles.tile_n, size_n)

    tiles = self._calculate_tgmm_tiling(size_k, size_n, 2)
    self.assertEqual(tiles.tile_k, expected_tile_k)
    self.assertEqual(tiles.tile_n, expected_tile_n)
    num_parallel_tiles = pl.cdiv(size_k, tiles.tile_k) * pl.cdiv(
        size_n, tiles.tile_n
    )
    self.assertEqual(num_parallel_tiles % 2, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="below_floor",
          size_k=256,
          size_n=256,
          is_out_fused=False,
      ),
      dict(
          testcase_name="fused_output_odd_lanes",
          size_k=1408,
          size_n=1664,
          is_out_fused=True,
      ),
  )
  def test_calculate_tgmm_tiling_megacore_keeps_unsplittable(
      self, size_k: int, size_n: int, is_out_fused: bool
  ) -> None:
    tiles = self._calculate_tgmm_tiling(
        size_k, size_n, 2, is_out_fused=is_out_fused
    )
    self.assertEqual(tiles.tile_k, size_k)
    self.assertEqual(tiles.tile_n, size_n)

  @parameterized.named_parameters(
      dict(testcase_name="avg_32_clamped_to_base", size_m=4096, want_tile_m=256),
      dict(testcase_name="avg_256", size_m=32768, want_tile_m=256),
      dict(testcase_name="avg_768_capped_at_512", size_m=98304, want_tile_m=512),
      dict(
          testcase_name="avg_1024_capped_at_512", size_m=131072, want_tile_m=512
      ),
  )
  def test_calculate_tgmm_tiling_caps_tile_m(
      self, size_m: int, want_tile_m: int
  ) -> None:
    tiles = self._calculate_tgmm_tiling(2048, 1280, num_cores=2, size_m=size_m)
    self.assertEqual(tiles.tile_m, want_tile_m)
    self.assertEqual(tiles.bucket_base, 256)

  @parameterized.named_parameters(
      dict(testcase_name="tpu5", generation=5, num_cores=2, expected_buckets=2),
      dict(testcase_name="tpu6", generation=6, num_cores=1, expected_buckets=2),
      dict(testcase_name="tpu7", generation=7, num_cores=1, expected_buckets=3),
      dict(testcase_name="tpu8", generation=8, num_cores=1, expected_buckets=2),
  )
  def test_calculate_tgmm_tiling_max_num_buckets(
      self, generation: int, num_cores: int, expected_buckets: int
  ) -> None:
    tiles = self._calculate_tgmm_tiling(
        2048, 1280, num_cores=num_cores, size_m=131072, generation=generation
    )
    self.assertEqual(tiles.tile_m, tiles.bucket_base * expected_buckets)
    self.assertEqual(tiles.bucket_base, 256)

  @parameterized.named_parameters(
      dict(testcase_name="tpu7", generation=7, expected_num_buckets=4),
      # TPU8 has enough VMEM for tiles whose unrolled buckets would exceed
      # instruction memory, so it uses fewer buckets.
      dict(testcase_name="tpu8", generation=8, expected_num_buckets=2),
  )
  @mock.patch.object(gmm_v2.pltpu, "get_tpu_info")
  def test_calculate_tiling_max_num_buckets(
      self, mock_get_tpu_info, generation, expected_num_buckets
  ):
    mock_tpu_info = mock.MagicMock()
    mock_tpu_info.generation = generation
    mock_tpu_info.num_lanes = 128
    mock_tpu_info.num_sublanes = 8
    mock_tpu_info.mxu_column_size = 256
    mock_get_tpu_info.return_value = mock_tpu_info

    # DeepSeek-V3-like FFI: fp8 weights, bf16 activations, fused gate and up.
    dims = gmm_v2.Dimensions(
        size_m=8192,
        size_k=7168,
        size_n=2048,
        size_group=1,
        size_lhs_group=1,
        size_lhs_sublane=8,
    )
    lhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.bfloat16),
        quant_dtype=None,
        has_scale=False,
        has_bias=False,
        quant_block_size=None,
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=True,
        has_bias=False,
        quant_block_size=256,
        is_transposed=False,
    )

    # VMEM and size_m are large enough that only the bucket cap limits tile_m.
    tiles = gmm_v2.calculate_tiling(
        dims=dims,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        vmem_limit_bytes=1 << 34,
        fuse_act="silu",
    )

    self.assertEqual(tiles.tile_m, tiles.bucket_base * expected_num_buckets)


class GmmV2GroupOffsetNormalizationTest(parameterized.TestCase):
  """Tests for group_offset normalization in gmm_v2 and tgmm_v2."""

  def test_validate_tgmm_inputs(self):
    group_sizes = jnp.array([32, 32, 32], dtype=jnp.int32)
    for offset in (None, 0, 1, jnp.int32(1), jnp.array([1], jnp.int32)):
      tgmm_v2.validate_tgmm_inputs(
          group_sizes, num_actual_groups=2, group_offset=offset
      )
    with self.assertRaises(ValueError):
      tgmm_v2.validate_tgmm_inputs(
          group_sizes, num_actual_groups=2, group_offset=2
      )

  @parameterized.named_parameters(
      ("none", lambda: None, 0),
      ("zero_int", lambda: 0, 0),
      ("pos_int", lambda: 1, 1),
      ("scalar_array", lambda: jnp.int32(1), 1),
      ("1d_array", lambda: jnp.array([1], dtype=jnp.int32), 1),
  )
  def test_normalize_group_offset(self, make_offset, expected):
    actual = gmm_v2.normalize_group_offset(make_offset())
    self.assertEqual(actual.shape, (1,))
    self.assertEqual(actual.dtype, jnp.int32)
    self.assertEqual(int(actual[0]), expected)


class GmmV2VmemStressTest(parameterized.TestCase):
  """AOT compilation and VMEM stress tests for GMM v2.

  Verifies that large model shapes and DLHS transpose_rhs configurations compile
  ahead-of-time and fit within TPU VMEM capacity without triggering
  RESOURCE_EXHAUSTED errors.
  """

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="vmem_stress_transpose_rhs",
          batch_size=65536,
          num_groups=128,
          in_size=3072,
          out_size=2048,
          transpose_rhs=True,
          tile_info=gmm_v2.TileSizes(
              tile_m=512, tile_k=3072, tile_n=2048, bucket_base=256
          ),
      ),
      dict(
          testcase_name="vmem_stress_normal_rhs",
          batch_size=65536,
          num_groups=128,
          in_size=3072,
          out_size=2048,
          transpose_rhs=False,
      ),
      dict(
          testcase_name="megablox_yt_moe_dlhs",
          batch_size=65536,
          num_groups=64,
          in_size=1536,
          out_size=1280,
          transpose_rhs=True,
      ),
  )
  def test_aot_compile_vmem_stress(
      self,
      batch_size,
      num_groups,
      in_size,
      out_size,
      transpose_rhs,
      tile_info=gmm_v2.calculate_tiling_from_request,
  ):
    group_sizes = get_group_sizes(batch_size, num_groups)
    lhs_spec = jax.ShapeDtypeStruct((batch_size, in_size), jnp.bfloat16)
    if transpose_rhs:
      rhs_spec = jax.ShapeDtypeStruct(
          (num_groups, out_size, in_size), jnp.bfloat16
      )
    else:
      rhs_spec = jax.ShapeDtypeStruct(
          (num_groups, in_size, out_size), jnp.bfloat16
      )

    def gmm_fn(lhs, rhs, sizes):
      return gmm_v2.gmm_v2(
          lhs, rhs, sizes, transpose_rhs=transpose_rhs, tile_info=tile_info
      )

    lowered = jax.jit(gmm_fn).lower(lhs_spec, rhs_spec, group_sizes)
    compiled = lowered.compile()
    self.assertIsNotNone(compiled)


class GmmV2VmapTest(parameterized.TestCase):
  """Tests verifying jax.vmap compatibility for GMM and TGMM v2."""

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  @parameterized.named_parameters(
      ("multi_core_mode", False),
      ("single_core_fallback", True),
  )
  def test_gmm_vmap(self, disable_multi_core_mode: bool):
    if not disable_multi_core_mode and jax.__version_info__ <= (0, 11, 2):
      self.skipTest("Multi-core vmap requires JAX > 0.11.2.")
    # Tests jax.vmap on gmm_v2 with batched LHS and group_sizes.
    batch_size = 128
    in_size = 256
    out_size = 256
    num_groups = 4
    vmap_size = 2

    key = jax.random.key(42)
    k0, k1 = jax.random.split(key, 2)
    lhs = jax.random.normal(
        k0, (vmap_size, batch_size, in_size), dtype=jnp.bfloat16
    )
    rhs = jax.random.normal(
        k1, (num_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes_list = [
        get_group_sizes(batch_size, num_groups) for _ in range(vmap_size)
    ]
    group_sizes = jnp.stack(group_sizes_list)

    def gmm_fn(x, w, gs):
      return gmm_v2.gmm_v2(x, w, gs)

    with config.disable_multi_core_mode(disable_multi_core_mode):
      vmapped_fn = jax.jit(jax.vmap(gmm_fn, in_axes=(0, None, 0)))
      actual = vmapped_fn(lhs, rhs, group_sizes)

    # Verify numerical equivalence with batched reference.
    expected = jnp.stack([
        reference_gmm(lhs[i], rhs, group_sizes_list[i])
        for i in range(vmap_size)
    ])
    assert_arrays_all_close(actual, expected)

  @parameterized.named_parameters(
      ("multi_core_mode", False),
      ("single_core_fallback", True),
  )
  def test_tgmm_vmap(self, disable_multi_core_mode: bool):
    if not disable_multi_core_mode and jax.__version_info__ <= (0, 11, 2):
      self.skipTest("Multi-core vmap requires JAX > 0.11.2.")
    # Tests jax.vmap on tgmm_v2 with batched LHS, RHS, and group_sizes.
    batch_size = 128
    in_size = 256
    out_size = 256
    num_groups = 4
    vmap_size = 2

    key = jax.random.key(42)
    k0, k1 = jax.random.split(key, 2)
    lhs = jax.random.normal(
        k0, (vmap_size, batch_size, in_size), dtype=jnp.bfloat16
    )
    rhs = jax.random.normal(
        k1, (vmap_size, batch_size, out_size), dtype=jnp.bfloat16
    )
    group_sizes_list = [
        get_group_sizes(batch_size, num_groups) for _ in range(vmap_size)
    ]
    group_sizes = jnp.stack(group_sizes_list)

    def tgmm_fn(x, y, gs):
      return tgmm_v2.tgmm_v2(
          x,
          y,
          gs,
          num_actual_groups=num_groups,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )

    with config.disable_multi_core_mode(disable_multi_core_mode):
      vmapped_fn = jax.jit(jax.vmap(tgmm_fn, in_axes=(0, 0, 0)))
      actual = vmapped_fn(lhs, rhs, group_sizes)

    # Verify numerical equivalence with batched reference.
    expected = jnp.stack([
        reference_tgmm(
            lhs[i].swapaxes(0, 1), rhs[i], group_sizes_list[i], num_groups
        )
        for i in range(vmap_size)
    ])
    assert_arrays_all_close(actual, expected)


class GmmV2OddLaneMultipleMegaCoreTest(parameterized.TestCase):
  """Hardware tests for odd-lane-multiple dimensions under MegaCore splitting."""

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="fwd_1408x1664_f32_rhs",
          in_size=1408,
          out_size=1664,
          transpose_rhs=False,
          rhs_dtype=jnp.float32,
          tile_n=896,
      ),
      dict(
          testcase_name="fwd_1664x1408_f32_rhs",
          in_size=1664,
          out_size=1408,
          transpose_rhs=False,
          rhs_dtype=jnp.float32,
          tile_n=768,
      ),
      dict(
          testcase_name="dlhs_1664x1408_f32_rhs",
          in_size=1664,
          out_size=1408,
          transpose_rhs=True,
          rhs_dtype=jnp.float32,
          tile_n=768,
      ),
      dict(
          testcase_name="dlhs_1408x1664_f32_rhs",
          in_size=1408,
          out_size=1664,
          transpose_rhs=True,
          rhs_dtype=jnp.float32,
          tile_n=896,
      ),
      dict(
          testcase_name="fwd_1408x1664_bf16_rhs",
          in_size=1408,
          out_size=1664,
          transpose_rhs=False,
          rhs_dtype=jnp.bfloat16,
          tile_n=896,
      ),
  )
  def test_gmm_odd_lane_multiple_padded_tile_n(
      self,
      in_size: int,
      out_size: int,
      transpose_rhs: bool,
      rhs_dtype: jnp.dtype,
      tile_n: int,
  ):
    batch_size = 512
    num_groups = 8
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs_shape = (
        (num_groups, out_size, in_size)
        if transpose_rhs
        else (num_groups, in_size, out_size)
    )
    rhs = jax.random.normal(k1, rhs_shape, dtype=rhs_dtype)
    group_sizes = get_group_sizes(batch_size, num_groups)

    rhs_ref = rhs.swapaxes(1, 2) if transpose_rhs else rhs
    expected = reference_gmm(lhs, rhs_ref, group_sizes)

    # Test both explicit padded tile_n and the default MegaCore heuristic.
    for tile_info in (
        gmm_v2.TileSizes(
            tile_m=256, tile_k=in_size, tile_n=tile_n, bucket_base=128
        ),
        gmm_v2.calculate_tiling_from_request,
    ):
      with self.subTest(tile_info=tile_info):
        actual = gmm_v2.gmm_v2(
            lhs,
            rhs,
            group_sizes,
            transpose_rhs=transpose_rhs,
            tile_info=tile_info,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
        self.assertEqual(actual.shape, (batch_size, out_size))
        assert_arrays_all_close(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="split_n_1408x1664",
          in_size=1408,
          out_size=1664,
          tile_k=1408,
          tile_n=896,
      ),
      dict(
          testcase_name="split_k_1408x1664",
          in_size=1408,
          out_size=1664,
          tile_k=768,
          tile_n=1664,
      ),
      dict(
          testcase_name="split_k_1664x1408",
          in_size=1664,
          out_size=1408,
          tile_k=896,
          tile_n=1408,
      ),
      dict(
          testcase_name="split_n_1664x1408",
          in_size=1664,
          out_size=1408,
          tile_k=1664,
          tile_n=768,
      ),
      dict(
          testcase_name="split_k_1408x128",
          in_size=1408,
          out_size=128,
          tile_k=768,
          tile_n=128,
      ),
  )
  def test_tgmm_odd_lane_multiple_padded_tiles(
      self, in_size: int, out_size: int, tile_k: int, tile_n: int
  ):
    batch_size = 512
    num_groups = 8
    k0, k1 = jax.random.split(jax.random.key(1), 2)
    lhs = jax.random.normal(k0, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(k1, (batch_size, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = reference_tgmm(lhs.swapaxes(0, 1), rhs, group_sizes, num_groups)

    for tile_info in (
        gmm_v2.TileSizes(
            tile_m=256, tile_k=tile_k, tile_n=tile_n, bucket_base=256
        ),
        tgmm_v2.calculate_tgmm_tiling_from_request,
    ):
      with self.subTest(tile_info=tile_info):
        actual = tgmm_v2.tgmm_v2(
            lhs,
            rhs,
            group_sizes,
            num_actual_groups=num_groups,
            tile_info=tile_info,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
        self.assertEqual(actual.shape, (num_groups, in_size, out_size))
        assert_arrays_all_close(actual, expected)


class GmmV2Fp8AndRowScaleTest(parameterized.TestCase):
  """Tests per-row lhs_scale support in gmm_v2."""

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation <= 5:
      self.skipTest("FP8 tests require TPU gen 6+.")
    super().setUp()

  @parameterized.product(
      lhs_dtype=[jnp.float8_e4m3fn, jnp.float8_e5m2],
      scale_mode=["1d", "2d_col1"],
      fuse_act=[None, "silu"],
  )
  def test_prequantized_fp8_lhs_with_row_scale(
      self, lhs_dtype, scale_mode, fuse_act
  ):
    _poison_vmem_all_cores()
    m_rows, in_size, out_size, num_groups = 100, 512, 256, 5
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    gs = jnp.array([0, 19, 13, 45, 23], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(801), 3)

    lhs_f = jax.random.uniform(k0, (m_rows, in_size), jnp.float32, -1.0, 1.0)
    lhs_q, row_scale_2d = quantize_tensor(
        lhs_f, jnp.dtype(lhs_dtype), axis=1, block_size=in_size
    )
    if scale_mode == "1d":
      lhs_scale = row_scale_2d.reshape(m_rows)
    else:
      lhs_scale = row_scale_2d.reshape(m_rows, 1)

    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, rhs_n), jnp.float32, -0.1, 0.1
    )
    tpu_info = pltpu.get_tpu_info()
    weight_dtype = (
        jnp.float8_e4m3fn
        if tpu_info.is_matmul_supported(lhs_dtype, jnp.float8_e4m3fn)
        else lhs_dtype
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(weight_dtype), axis=1, block_size=256
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_bias = jax.random.uniform(
        k2, (num_groups, 1, rhs_n), jnp.bfloat16, -0.1, 0.1
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    actual = gmm_v2.gmm_v2(
        lhs_q,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        lhs_scale=lhs_scale,
        tile_info=tiles,
        acc_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        maybe_quantize_lhs=True,
        fuse_act=fuse_act,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    raw_ref = reference_gmm(
        lhs_q.astype(jnp.float32),
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        lhs_scale=row_scale_2d.reshape(m_rows, 1),
    )
    if fuse_act is not None:
      ref_gate, ref_up = jnp.split(raw_ref, 2, axis=-1)
      raw_ref = gmm_v2.interleave_lane(ref_gate, ref_up)
    expected = gmm_v2.apply_act_fn(raw_ref, fuse_act).astype(jnp.bfloat16)

    self.assertEqual(actual.shape, (m_rows, out_size))
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    assert_arrays_all_close(actual, expected)

    # Uniform per-row `lhs_scale` must match per-tensor `(1, 1)` `lhs_scale`
    # bit-for-bit on the same TPU hardware path (including `fuse_act`).
    scalar_val = row_scale_2d.reshape(-1)[0]
    uniform_row_scale = jnp.full_like(lhs_scale, scalar_val)
    scalar_scale = jnp.full((1, 1), scalar_val, dtype=jnp.float32)
    common_kw = dict(
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        tile_info=tiles,
        acc_dtype=jnp.float32,
        maybe_quantize_lhs=True,
        fuse_act=fuse_act,
        preferred_element_type=jnp.bfloat16,
    )
    out_row = gmm_v2.gmm_v2(
        lhs_q, rhs_q, gs, lhs_scale=uniform_row_scale, **common_kw  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    out_scalar = gmm_v2.gmm_v2(
        lhs_q, rhs_q, gs, lhs_scale=scalar_scale, **common_kw  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(out_row, out_scalar)

  @parameterized.product(scale_1d=[False, True])
  def test_online_quantized_lhs_with_row_scale_and_zero_scale(self, scale_1d):
    _poison_vmem_all_cores()
    m_rows, in_size, out_size, num_groups = 108, 512, 256, 4
    gs = jnp.array([25, 0, 51, 32], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(802), 3)

    lhs = jax.random.uniform(k0, (m_rows, in_size), jnp.bfloat16, -1.0, 1.0)
    lhs = lhs.at[0].set(0)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    row_scale = (
        jax.random.uniform(k1, (m_rows, 1), jnp.float32, 0.2, 1.5) / fp8_max
    )
    row_scale = row_scale.at[0].set(0.0)
    lhs_scale = row_scale.reshape(m_rows) if scale_1d else row_scale

    rhs_f = jax.random.uniform(
        k2, (num_groups, in_size, out_size), jnp.bfloat16, -0.5, 0.5
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=256
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
        tile_info=tiles,
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    # Match `test_gmm_quantize_lhs_with_lhs_scale`: simulate the fp8 round-trip
    # and allow bf16 in-kernel accumulation vs f32 reference accumulation.
    scale_bf16 = row_scale.astype(jnp.bfloat16)
    inv_scale = jnp.where(scale_bf16 == 0, 0, 1.0 / scale_bf16)
    lhs_q = jnp.clip(lhs * inv_scale, -fp8_max, fp8_max).astype(
        jnp.float8_e4m3fn
    )
    lhs_sim = (
        lhs_q.astype(jnp.float32) * scale_bf16.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    expected = reference_gmm(lhs_sim, rhs_q, gs, rhs_scale=rhs_scale).astype(
        jnp.bfloat16
    )

    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    chex.assert_trees_all_equal(actual[0], jnp.zeros_like(actual[0]))
    chex.assert_trees_all_close(actual, expected, rtol=3e-2, atol=0.75)

  def test_row_lhs_scale_validation_and_metadata(self):
    lhs = jnp.zeros((100, 512), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.zeros((4, 512, 256), dtype=jnp.bfloat16)
    rhs_fp8 = jnp.zeros((4, 512, 256), dtype=jnp.float8_e4m3fn)
    rhs_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
    gs = jnp.array([25, 25, 25, 25], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)

    # Padded size_m=112 and (size_m, num_lanes) must not be accepted when
    # unpadded lhs has 100 rows.
    with self.assertRaisesRegex(ValueError, "lhs_scale must have shape"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=jnp.ones((112, 1), dtype=jnp.float32),
      )
    num_lanes = pltpu.get_tpu_info().num_lanes
    with self.assertRaisesRegex(ValueError, "lhs_scale must have shape"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=jnp.ones((100, num_lanes), dtype=jnp.float32),
      )
    # Empty (0, 1) lhs_scale must not silently pad to (1, 1) when size_m=15->16.
    with self.assertRaisesRegex(ValueError, "lhs_scale must have shape"):
      gmm_v2.gmm_v2(
          jnp.zeros((15, 512), dtype=jnp.bfloat16),
          rhs_fp8,
          jnp.array([15, 0, 0, 0], dtype=jnp.int32),
          rhs_scale=rhs_scale,
          lhs_scale=jnp.ones((0, 1), dtype=jnp.float32),
      )
    with self.assertRaisesRegex(
        ValueError, "lhs_scale with unquantized lhs requires lhs quantization"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_bf16,
          gs,
          lhs_scale=jnp.ones((100, 1), dtype=jnp.float32),
      )

    lhs_aligned = jnp.zeros((128, 512), dtype=jnp.bfloat16)
    gs_128 = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    # `lhs_quant_dtype` without `rhs_scale` must not quantize `lhs`
    # (preserving `ragged_dot` `dlhs` `AsQArray` behavior).
    no_scale_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        jnp.zeros((4, 512, 256), dtype=jnp.bfloat16),
        None,
        None,
        None,
        gs_128,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        lhs_quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
    )
    self.assertIsNone(no_scale_cfgs.lhs_cfgs.quant_dtype)
    k0, k1 = jax.random.split(jax.random.key(809), 2)
    bf16_lhs = jax.random.normal(k0, (128, 512), dtype=jnp.bfloat16)
    bf16_rhs = jax.random.normal(k1, (4, 512, 256), dtype=jnp.bfloat16)
    chex.assert_trees_all_equal(
        gmm_v2.gmm_v2(
            bf16_lhs,
            bf16_rhs,
            gs_128,
            lhs_quant_dtype=jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
            maybe_quantize_lhs=True,
        ),
        gmm_v2.gmm_v2(bf16_lhs, bf16_rhs, gs_128),
    )
    with self.assertRaisesRegex(
        ValueError, "lhs_scale with unquantized lhs requires lhs quantization"
    ):
      gmm_v2.make_gmm_configs(
          lhs_aligned,
          jnp.zeros((4, 512, 256), dtype=jnp.bfloat16),
          None,
          None,
          None,
          gs_128,
          off,
          tile_info=gmm_v2.calculate_tiling_from_request,
          vmem_limit_bytes=32 * 1024 * 1024,
          out_dtype=jnp.dtype(jnp.bfloat16),
          acc_dtype=None,
          maybe_quantize_lhs=True,
          zero_initialize=True,
          lhs_scale=jnp.ones((128, 1), dtype=jnp.float32),
          lhs_quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
      )

    default_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8,
        rhs_scale,
        None,
        None,
        gs_128,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    self.assertNotIn("lhs_cfgs.is_row_scale", gmm_v2.get_metadata(default_cfgs))

    row_scale_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8,
        rhs_scale,
        None,
        None,
        gs_128,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        lhs_scale=jnp.ones((128, 1), dtype=jnp.float32),
    )
    self.assertTrue(
        gmm_v2.get_metadata(row_scale_cfgs)["lhs_cfgs.is_row_scale"]
    )
    self.assertEqual(
        gmm_v2.get_cost_estimate(row_scale_cfgs).bytes_accessed
        - gmm_v2.get_cost_estimate(default_cfgs).bytes_accessed,
        128 * 4,
    )

  def test_prequantized_8bit_lhs_default_tiling_and_acc_dtype(self):
    tpu_info = pltpu.get_tpu_info()
    vmem_limit = int(tpu_info.vmem_capacity_bytes * 0.9)
    m_rows, in_size, out_size, num_groups = 8192, 1024, 4096, 64
    gs = jnp.full((num_groups,), m_rows // num_groups, dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)

    lhs_fp8 = jnp.zeros((m_rows, in_size), dtype=jnp.float8_e4m3fn)
    lhs_bf16 = jnp.zeros((m_rows, in_size), dtype=jnp.bfloat16)
    rhs_fp8 = jnp.zeros(
        (num_groups, in_size, out_size), dtype=jnp.float8_e4m3fn
    )
    rhs_scale = jnp.ones((num_groups, 1, 1, out_size), dtype=jnp.float32)

    def _cfg(
        lhs_arr,
        rhs_arr,
        *,
        lhs_scale_arr=None,
        maybe_quantize_lhs=True,
        acc_dtype=None,
    ):
      return gmm_v2.make_gmm_configs(
          lhs_arr,
          rhs_arr,
          rhs_scale,
          None,
          None,
          gs,
          off,
          tile_info=gmm_v2.calculate_tiling_from_request,
          vmem_limit_bytes=vmem_limit,
          out_dtype=jnp.dtype(jnp.bfloat16),
          acc_dtype=acc_dtype,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=True,
          lhs_scale=lhs_scale_arr,
      )

    bf16_no_q = _cfg(lhs_bf16, rhs_fp8, maybe_quantize_lhs=False)
    for scale_arr in (
        None,
        jnp.ones((1, 1), dtype=jnp.float32),
        jnp.ones((m_rows, 1), dtype=jnp.float32),
    ):
      cfgs = _cfg(lhs_fp8, rhs_fp8, lhs_scale_arr=scale_arr)
      no_q_cfgs = _cfg(
          lhs_fp8,
          rhs_fp8,
          lhs_scale_arr=scale_arr,
          maybe_quantize_lhs=False,
      )
      self.assertIsNone(no_q_cfgs.lhs_cfgs.quant_dtype)
      self.assertEqual(no_q_cfgs.acc_dtype, jnp.dtype(jnp.float32))
      self.assertEqual(cfgs.tiles, no_q_cfgs.tiles)
      if tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn):
        self.assertEqual(no_q_cfgs.tiles.tile_m, 2 * bf16_no_q.tiles.tile_m)
      if tpu_info.fp8_ops_per_second > 0:
        dyn_cfgs = _cfg(lhs_bf16, rhs_fp8, lhs_scale_arr=None)
        self.assertEqual(
            cfgs.lhs_cfgs.quant_dtype, jnp.dtype(jnp.float8_e4m3fn)
        )
        self.assertFalse(cfgs.lhs_cfgs.should_quantize)
        self.assertEqual(cfgs.acc_dtype, jnp.dtype(jnp.bfloat16))
        if tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn):
          self.assertEqual(cfgs.tiles.bucket_base, dyn_cfgs.tiles.bucket_base)
          self.assertEqual(cfgs.tiles.tile_m, dyn_cfgs.tiles.tile_m)
        self.assertEqual(
            gmm_v2.get_metadata(cfgs)["lhs_cfgs.quant_dtype"],
            "float8_e4m3fn",
        )
      else:
        self.assertIsNone(cfgs.lhs_cfgs.quant_dtype)
        self.assertEqual(cfgs.acc_dtype, jnp.dtype(jnp.float32))

    # Native fp8_e5m2 x fp8_e5m2 (supported on both TPU v6e and v7x).
    lhs_e5m2 = jnp.zeros((m_rows, in_size), dtype=jnp.float8_e5m2)
    rhs_e5m2 = jnp.zeros(
        (num_groups, in_size, out_size), dtype=jnp.float8_e5m2
    )
    e5m2_q = _cfg(lhs_e5m2, rhs_e5m2, maybe_quantize_lhs=True)
    e5m2_no_q = _cfg(lhs_e5m2, rhs_e5m2, maybe_quantize_lhs=False)
    self.assertEqual(e5m2_q.tiles, e5m2_no_q.tiles)
    if tpu_info.is_matmul_supported(jnp.float8_e5m2, jnp.float8_e5m2):
      bf16_e5m2_no_q = _cfg(lhs_bf16, rhs_e5m2, maybe_quantize_lhs=False)
      self.assertEqual(
          e5m2_no_q.tiles.tile_m, 2 * bf16_e5m2_no_q.tiles.tile_m
      )

    explicit_f32_cfgs = _cfg(
        lhs_fp8,
        rhs_fp8,
        lhs_scale_arr=jnp.ones((m_rows, 1), dtype=jnp.float32),
        acc_dtype=jnp.dtype(jnp.float32),
    )
    self.assertEqual(explicit_f32_cfgs.acc_dtype, jnp.dtype(jnp.float32))

    # A4+: int8 lhs x int8 rhs (+ rhs_scale) preserves HEAD parity.
    lhs_int8 = jnp.zeros((m_rows, in_size), dtype=jnp.int8)
    rhs_int8 = jnp.zeros((num_groups, in_size, out_size), dtype=jnp.int8)
    int8_no_q = _cfg(lhs_int8, rhs_int8, maybe_quantize_lhs=False)
    self.assertIsNone(int8_no_q.lhs_cfgs.quant_dtype)
    self.assertEqual(int8_no_q.acc_dtype, jnp.dtype(jnp.float32))
    int8_q = _cfg(lhs_int8, rhs_int8, maybe_quantize_lhs=True)
    self.assertEqual(int8_q.tiles, int8_no_q.tiles)
    if tpu_info.is_matmul_supported(jnp.int8, jnp.int8):
      self.assertEqual(int8_q.lhs_cfgs.quant_dtype, jnp.dtype(jnp.int8))
      self.assertFalse(int8_q.lhs_cfgs.should_quantize)
      self.assertEqual(int8_q.acc_dtype, jnp.dtype(jnp.bfloat16))
      bf16_int8_no_q = _cfg(lhs_bf16, rhs_int8, maybe_quantize_lhs=False)
      self.assertEqual(int8_no_q.tiles.tile_m, 2 * bf16_int8_no_q.tiles.tile_m)
    else:
      self.assertIsNone(int8_q.lhs_cfgs.quant_dtype)
      self.assertEqual(int8_q.acc_dtype, jnp.dtype(jnp.float32))

    # Numerics: end-to-end pre-quantized fp8 lhs + (M, 1) lhs_scale at defaults.
    num_m, num_k, num_n, num_g = 640, 512, 256, 4
    num_gs = jnp.array([150, 170, 140, 180], dtype=jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(812), 2)
    lhs_f = jax.random.normal(k0, (num_m, num_k), dtype=jnp.float32)
    lhs_q, row_scale = quantize_tensor(
        lhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=num_k
    )
    rhs_f = jax.random.normal(
        k1, (num_g, num_k, num_n), dtype=jnp.float32
    ) * 0.1
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=num_k
    )
    actual = gmm_v2.gmm_v2(
        lhs_q,
        rhs_q,
        num_gs,
        rhs_scale=jnp.expand_dims(rhs_scale_q, axis=2),
        lhs_scale=row_scale.reshape(num_m, 1),
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = reference_gmm(
        lhs_q.astype(jnp.float32),
        rhs_q,
        num_gs,
        rhs_scale=jnp.expand_dims(rhs_scale_q, axis=2),
        lhs_scale=row_scale.reshape(num_m, 1),
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    rel_l2 = float(
        jnp.linalg.norm(actual.astype(jnp.float32) - expected)
        / jnp.linalg.norm(expected)
    )
    self.assertLess(rel_l2, 2e-2)

  @parameterized.product(
      size_m=[1, 7, 17, 100],
      lhs_mode=["bf16_online", "fp8_prequant"],
      scale_1d=[False, True],
  )
  def test_row_lhs_scale_small_unaligned_m(self, size_m, lhs_mode, scale_1d):
    _poison_vmem_all_cores()
    in_size, out_size, num_groups = 512, 256, 4
    gs = jnp.array([size_m // 2, 0, size_m - size_m // 2, 0], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(814 + size_m), 3)

    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    if lhs_mode == "bf16_online":
      lhs = jax.random.uniform(k0, (size_m, in_size), jnp.bfloat16, -1.0, 1.0)
      row_scale = (
          jax.random.uniform(k1, (size_m, 1), jnp.float32, 0.2, 1.5) / fp8_max
      )
    else:
      lhs_f = jax.random.uniform(k0, (size_m, in_size), jnp.float32, -1.0, 1.0)
      lhs, row_scale = quantize_tensor(
          lhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=in_size
      )
      row_scale = row_scale.reshape(size_m, 1)

    lhs_scale = row_scale.reshape(size_m) if scale_1d else row_scale

    rhs_f = jax.random.uniform(
        k2, (num_groups, in_size, out_size), jnp.float32, -0.5, 0.5
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=256
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(actual.shape, (size_m, out_size))
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))

    if lhs_mode == "bf16_online":
      scale_bf16 = row_scale.astype(jnp.bfloat16)
      inv_scale = jnp.where(scale_bf16 == 0, 0, 1.0 / scale_bf16)
      lhs_q = jnp.clip(lhs * inv_scale, -fp8_max, fp8_max).astype(
          jnp.float8_e4m3fn
      )
      lhs_sim = (
          lhs_q.astype(jnp.float32) * scale_bf16.astype(jnp.float32)
      ).astype(jnp.bfloat16)
      expected = reference_gmm(
          lhs_sim, rhs_q, gs, rhs_scale=rhs_scale
      ).astype(jnp.bfloat16)
      chex.assert_trees_all_close(actual, expected, rtol=3e-2, atol=0.75)
    else:
      expected = reference_gmm(
          lhs.astype(jnp.float32),
          rhs_q,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=row_scale,
      ).astype(jnp.bfloat16)
      assert_arrays_all_close(actual, expected)

  @parameterized.product(
      maybe_quantize_lhs=[False, True],
      use_lhs_scale=[False, True],
  )
  def test_fp8_lhs_bf16_rhs_no_silent_downcast(
      self, maybe_quantize_lhs, use_lhs_scale
  ):
    m_rows, in_size, out_size, num_groups = 128, 256, 256, 4
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    k0, k1, k2, k3 = jax.random.split(jax.random.key(813), 4)

    lhs_left = jax.random.uniform(
        k0, (m_rows, in_size // 2), jnp.float32, -0.05, 0.05
    ).astype(jnp.float8_e4m3fn)
    lhs_right = jax.random.uniform(
        k1, (m_rows, in_size // 2), jnp.float32, 64.0, 128.0
    ).astype(jnp.float8_e4m3fn)
    lhs = jnp.concatenate([lhs_left, lhs_right], axis=1)

    rhs_high = (
        jax.random.uniform(
            k2,
            (num_groups, in_size // 2, out_size // 2),
            jnp.bfloat16,
            -1.0,
            1.0,
        )
        * 1000.0
    )
    rhs_low = jax.random.uniform(
        k3,
        (num_groups, in_size // 2, out_size // 2),
        jnp.bfloat16,
        2.0**-12,
        2.0**-10,
    )
    rhs = jnp.zeros((num_groups, in_size, out_size), dtype=jnp.bfloat16)
    rhs = rhs.at[:, : in_size // 2, : out_size // 2].set(rhs_high)
    rhs = rhs.at[:, in_size // 2 :, out_size // 2 :].set(rhs_low)

    lhs_scale = (
        jax.random.uniform(k0, (m_rows, 1), jnp.float32, 0.5, 1.5)
        if use_lhs_scale
        else None
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs,
        gs,
        lhs_scale=lhs_scale,
        maybe_quantize_lhs=maybe_quantize_lhs,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = reference_gmm(
        lhs.astype(jnp.float32), rhs, gs, lhs_scale=lhs_scale
    ).astype(jnp.bfloat16)
    assert_arrays_all_close(actual, expected)

  def test_fp8_lhs_int4_rhs_upcast(self):
    m_rows, logical_k, out_size, num_groups = 128, 512, 256, 4
    block_size = 256
    storage_k = logical_k // 8
    gs = get_group_sizes(m_rows, num_groups)
    k0, k1 = jax.random.split(jax.random.key(815), 2)

    lhs_f = jax.random.uniform(k0, (m_rows, logical_k), jnp.float32, -1.0, 1.0)
    lhs_q, row_scale = quantize_tensor(
        lhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=logical_k
    )
    rhs_f = jax.random.uniform(
        k1, (num_groups, logical_k, out_size), jnp.bfloat16, -1.0, 1.0
    )
    rhs_int4, rhs_scale = quantize_tensor(
        rhs_f,
        jnp.int4,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=block_size,
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    rhs_uint4 = (rhs_int4.astype(jnp.uint32) + 8) & 0x0F
    packing_factor = gmm_v2.get_packing_factor(jnp.int32, jnp.int4)  # pyrefly: ignore[bad-argument-type]
    rhs_reshaped = rhs_uint4.reshape(
        num_groups, storage_k, packing_factor, out_size
    )
    shifts = jnp.arange(packing_factor, dtype=jnp.int32) * 4
    rhs_packed_uint32 = jnp.sum(
        rhs_reshaped << shifts[None, None, :, None], axis=2
    ).astype(jnp.int32)
    rhs_packed_int32 = (rhs_packed_uint32 ^ -2004318072).astype(jnp.int32)

    lhs_scale = row_scale.reshape(m_rows, 1)
    actual = gmm_v2.gmm_v2(
        lhs_q,
        rhs_packed_int32,
        gs,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
        rhs_quant_dtype=jnp.int4,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        maybe_quantize_lhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    expected = reference_gmm(
        lhs_q.astype(jnp.float32),
        rhs_int4,
        gs,
        rhs_scale=rhs_scale,
        lhs_scale=lhs_scale,
    ).astype(jnp.bfloat16)
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    chex.assert_trees_all_close(actual, expected, atol=3e-1, rtol=3e-1)

  @parameterized.product(
      lhs_quant_block_size=[0, 256],
      lhs_f32_scale=[False, True],
  )
  def test_dynamic_lhs_quant_options(self, lhs_quant_block_size, lhs_f32_scale):
    m_rows, in_size, out_size, num_groups = 128, 1024, 512, 4
    gs = get_group_sizes(m_rows, num_groups)
    k0, k1 = jax.random.split(jax.random.key(803), 2)
    lhs = jax.random.uniform(k0, (m_rows, in_size), jnp.bfloat16, -1.0, 1.0)
    lhs = lhs.at[3].set(0)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, out_size), jnp.bfloat16, -0.25, 0.25
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f, jnp.dtype(jnp.float8_e4m3fn), axis=1, block_size=512
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=in_size, tile_n=256, bucket_base=128
    )

    unhoisted = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        acc_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        maybe_quantize_lhs=True,
        lhs_quant_block_size=lhs_quant_block_size,
        lhs_f32_scale=lhs_f32_scale,
        lhs_hoist_quant=False,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    hoisted = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        acc_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        maybe_quantize_lhs=True,
        lhs_quant_block_size=lhs_quant_block_size,
        lhs_f32_scale=lhs_f32_scale,
        lhs_hoist_quant=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(unhoisted))))
    chex.assert_trees_all_equal(hoisted, unhoisted)
    chex.assert_trees_all_equal(unhoisted[3], jnp.zeros_like(unhoisted[3]))

    # Simulate exact blockwise dynamic LHS quantization (`q_block_size` and
    # `lhs_f32_scale` vs `bf16` reciprocal) to verify block-size & scale math.
    qbs = in_size if lhs_quant_block_size == 0 else lhs_quant_block_size
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    lhs_blocks = lhs.reshape(m_rows, in_size // qbs, qbs)
    if lhs_f32_scale:
      x_f32 = lhs_blocks.astype(jnp.float32)
      b_amax = jnp.max(jnp.abs(x_f32), axis=2, keepdims=True)
      b_scale = jnp.maximum(b_amax, 1e-12) / fp8_max
      lhs_q_sim = (x_f32 / b_scale).astype(jnp.float8_e4m3fn)
      lhs_sim = (lhs_q_sim.astype(jnp.float32) * b_scale).reshape(lhs.shape)
    else:
      b_scale = jnp.max(jnp.abs(lhs_blocks), axis=2, keepdims=True) / fp8_max
      b_inv = jnp.where(b_scale == 0, 0, 1 / b_scale)
      lhs_q_sim = (lhs_blocks * b_inv).astype(jnp.float8_e4m3fn)
      lhs_sim = (
          lhs_q_sim.astype(jnp.float32) * b_scale.astype(jnp.float32)
      ).reshape(lhs.shape)
    if lhs_quant_block_size == 0:
      prequant_tpu = gmm_v2.gmm_v2(
          lhs_q_sim.reshape(lhs.shape),
          rhs_q,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=b_scale.reshape(m_rows, 1),
          tile_info=tiles,
          acc_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          maybe_quantize_lhs=False,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      chex.assert_trees_all_close(
          unhoisted, prequant_tpu, rtol=1.5e-2, atol=2e-2
      )
    expected = reference_gmm(lhs_sim, rhs_q, gs, rhs_scale=rhs_scale).astype(
        jnp.bfloat16
    )
    assert_arrays_all_close(unhoisted, expected)

  def test_dynamic_lhs_quant_validation_and_metadata(self):
    lhs = jnp.zeros((100, 512), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.zeros((4, 512, 256), dtype=jnp.bfloat16)
    rhs_fp8 = jnp.zeros((4, 512, 256), dtype=jnp.float8_e4m3fn)
    rhs_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
    gs = jnp.array([25, 25, 25, 25], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)

    with self.assertRaisesRegex(ValueError, "lhs_quant_block_size"):
      gmm_v2.gmm_v2(lhs, rhs_bf16, gs, lhs_quant_block_size=-1)
    with self.assertRaisesRegex(ValueError, "lhs_quant_block_size"):
      gmm_v2.gmm_v2(lhs, rhs_bf16, gs, lhs_quant_block_size=False)
    with self.assertRaisesRegex(ValueError, "lhs_quant_block_size"):
      gmm_v2.gmm_v2(lhs, rhs_bf16, gs, lhs_quant_block_size=True)
    with self.assertRaisesRegex(ValueError, "multiple of"):
      gmm_v2.gmm_v2(lhs, rhs_bf16, gs, lhs_quant_block_size=192)
    with self.assertRaisesRegex(NotImplementedError, "single K tile"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          lhs_quant_block_size=0,
          tile_info=gmm_v2.TileSizes(128, 256, 256, 128),
      )
    with self.assertRaisesRegex(NotImplementedError, "exceeds tile_k"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          lhs_quant_block_size=512,
          tile_info=gmm_v2.TileSizes(128, 256, 256, 128),
      )

    lhs_aligned = jnp.zeros((128, 512), dtype=jnp.bfloat16)
    gs_aligned = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    default_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8,
        rhs_scale,
        None,
        None,
        gs_aligned,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    default_scope = gmm_v2.get_scope_name(default_cfgs)
    self.assertNotIn("-lqbs_", default_scope)
    self.assertNotIn("-lf32s", default_scope)
    self.assertNotIn("-lhoist", default_scope)
    default_meta = gmm_v2.get_metadata(default_cfgs)
    self.assertNotIn("lhs_f32_scale", default_meta)
    self.assertNotIn("lhs_hoist_quant", default_meta)

    active_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8,
        rhs_scale,
        None,
        None,
        gs_aligned,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        lhs_quant_block_size=256,
        lhs_f32_scale=True,
        lhs_hoist_quant=True,
    )
    active_scope = gmm_v2.get_scope_name(active_cfgs)
    self.assertIn("-lqbs_256", active_scope)
    self.assertIn("-lf32s", active_scope)
    self.assertIn("-lhoist", active_scope)
    active_meta = gmm_v2.get_metadata(active_cfgs)
    self.assertTrue(active_meta["lhs_f32_scale"])
    self.assertTrue(active_meta["lhs_hoist_quant"])
    self.assertEqual(active_meta["lhs_cfgs.quant_block_size"], 256)

  @parameterized.product(
      rhs_dtype=[jnp.float8_e4m3fn, jnp.float8_e5m2],
      num_k=[1, 2, 3],
      disable_multi_core_mode=[False, True],
  )
  def test_rhs_contract_scale_cached_and_uncached(
      self, rhs_dtype, num_k, disable_multi_core_mode
  ):
    _poison_vmem_all_cores()
    tile_k = 256
    in_size = tile_k * num_k
    m_rows, out_size, num_groups = 300, 512, 4
    # Group 1 spans > 2 M-tiles (`180 > 128`) so `rhs_dequant_cache` hits on
    # consecutive gm steps, then misses on group transitions and N-tiles.
    gs = jnp.array([25, 180, 0, 95], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(804), 3)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_codes = jax.random.normal(
        k1, (num_groups, out_size, in_size), dtype=jnp.float32
    ).astype(rhs_dtype)
    contract_scale = (
        jnp.abs(jax.random.normal(k2, (num_groups, 1, in_size), jnp.float32))
        * 0.05
        + 0.01
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=tile_k, tile_n=256, bucket_base=128
    )
    rhs_dequant = gmm_v2.dequantize_fp8_codes(
        rhs_codes, contract_scale, jnp.bfloat16
    )

    with config.disable_multi_core_mode(disable_multi_core_mode):
      expected = gmm_v2.gmm_v2(
          lhs,
          rhs_dequant,
          gs,
          tile_info=tiles,
          transpose_rhs=True,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
      actual = gmm_v2.gmm_v2(
          lhs,
          rhs_codes,
          gs,
          tile_info=tiles,
          transpose_rhs=True,
          rhs_contract_scale=contract_scale,
          preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      )
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    chex.assert_trees_all_equal(actual, expected)

  def test_rhs_contract_scale_4d_and_f32_dequant_dtype(self):
    m_rows, in_size, out_size, num_groups = 256, 256, 256, 3
    gs = jnp.array([150, 40, 66], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(805), 3)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_codes = jax.random.normal(
        k1, (num_groups, out_size, in_size), dtype=jnp.float32
    ).astype(jnp.float8_e4m3fn)
    scale_4d = (
        jnp.abs(jax.random.normal(k2, (num_groups, 1, 1, in_size), jnp.float32))
        * 0.05
        + 0.01
    )
    rhs_f32 = gmm_v2.dequantize_fp8_codes(
        rhs_codes, scale_4d.reshape(num_groups, 1, in_size), jnp.float32
    )
    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_f32,
        gs,
        transpose_rhs=True,
        preferred_element_type=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_codes,
        gs,
        transpose_rhs=True,
        rhs_contract_scale=scale_4d,
        rhs_dequant_dtype=jnp.float32,
        preferred_element_type=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.product(
      fuse_act=[None, "silu"],
      num_blocks=[1, 2],
      tile_k=[256, 512],
  )
  def test_dequant_rhs_in_vmem_forward(self, fuse_act, num_blocks, tile_k):
    m_rows, in_size, out_size, num_groups = 140, 512, 256, 4
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    gs = jnp.array([19, 0, 77, 44], dtype=jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(806), 2)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, rhs_n), jnp.float32, -0.5, 0.5
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f,
        jnp.dtype(jnp.float8_e4m3fn),
        axis=1,
        block_size=in_size // num_blocks,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_deq = (
        (
            rhs_q.astype(jnp.float32).reshape(
                num_groups, num_blocks, in_size // num_blocks, rhs_n
            )
            * rhs_scale
        )
        .reshape(num_groups, in_size, rhs_n)
        .astype(jnp.bfloat16)
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=tile_k, tile_n=128, bucket_base=128
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq,
        gs,
        tile_info=tiles,
        fuse_act=fuse_act,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        fuse_act=fuse_act,
        dequant_rhs_in_vmem=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="per_n_multi_k_rect",
          in_size=512,
          out_size=256,
          num_blocks=1,
          fuse_act=None,
      ),
      dict(
          testcase_name="per_n_square_no_ambiguity",
          in_size=256,
          out_size=256,
          num_blocks=1,
          fuse_act=None,
      ),
      dict(
          testcase_name="per_n_square_fuse_act",
          in_size=512,
          out_size=256,
          num_blocks=1,
          fuse_act="silu",
      ),
      dict(
          testcase_name="subchannel_along_n",
          in_size=512,
          out_size=256,
          num_blocks=2,
          fuse_act=None,
      ),
      dict(
          testcase_name="subchannel_two_blocks_per_tile",
          in_size=512,
          out_size=256,
          num_blocks=4,
          fuse_act=None,
      ),
      dict(
          testcase_name="subchannel_fuse_act",
          in_size=512,
          out_size=256,
          num_blocks=2,
          fuse_act="silu",
      ),
  )
  def test_dequant_rhs_in_vmem_transposed(
      self, in_size, out_size, num_blocks, fuse_act
  ):
    m_rows, num_groups = 140, 4
    rhs_n = out_size * 2 if fuse_act is not None else out_size
    gs = jnp.array([33, 65, 0, 42], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(807), 3)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_codes = jax.random.normal(
        k1, (num_groups, rhs_n, in_size), dtype=jnp.float32
    ).astype(jnp.float8_e4m3fn)
    rhs_scale = (
        jnp.abs(
            jax.random.normal(
                k2, (num_groups, num_blocks, 1, rhs_n), jnp.float32
            )
        )
        * 0.05
        + 0.01
    )
    rhs_deq = (
        (
            rhs_codes.astype(jnp.float32).reshape(
                num_groups, rhs_n, num_blocks, in_size // num_blocks
            )
            * jnp.moveaxis(rhs_scale, -1, 1)
        )
        .reshape(num_groups, rhs_n, in_size)
        .astype(jnp.bfloat16)
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq,
        gs,
        tile_info=tiles,
        fuse_act=fuse_act,
        transpose_rhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_codes,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        fuse_act=fuse_act,
        transpose_rhs=True,
        dequant_rhs_in_vmem=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_block_sub_tile_k_fwd",
          in_size=96,
          num_blocks=1,
          transpose_rhs=False,
      ),
      dict(
          testcase_name="single_block_sub_tile_k_transposed",
          in_size=96,
          num_blocks=1,
          transpose_rhs=True,
      ),
      dict(
          testcase_name="multi_block_sub_tile_k_fwd",
          in_size=192,
          num_blocks=3,
          transpose_rhs=False,
      ),
      dict(
          testcase_name="multi_block_sub_tile_k_transposed",
          in_size=192,
          num_blocks=3,
          transpose_rhs=True,
      ),
      dict(
          testcase_name="multi_tile_partial_tail_blocks_fwd",
          in_size=448,
          num_blocks=7,
          transpose_rhs=False,
      ),
      dict(
          testcase_name="multi_tile_partial_tail_blocks_transposed",
          in_size=448,
          num_blocks=7,
          transpose_rhs=True,
      ),
  )
  def test_dequant_rhs_in_vmem_sub_tile_k(
      self, in_size, num_blocks, transpose_rhs
  ):
    _poison_vmem_all_cores()
    m_rows, out_size, num_groups = 140, 256, 4
    gs = jnp.array([29, 0, 67, 44], dtype=jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(808), 2)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_f = jax.random.uniform(
        k1, (num_groups, in_size, out_size), jnp.float32, -0.5, 0.5
    )
    rhs_q, rhs_scale_q = quantize_tensor(
        rhs_f,
        jnp.dtype(jnp.float8_e4m3fn),
        axis=1,
        block_size=in_size // num_blocks,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    rhs_deq = (
        (
            rhs_q.astype(jnp.float32).reshape(
                num_groups, num_blocks, in_size // num_blocks, out_size
            )
            * rhs_scale
        )
        .reshape(num_groups, in_size, out_size)
        .astype(jnp.bfloat16)
    )
    if transpose_rhs:
      rhs_q_in = jnp.swapaxes(rhs_q, 1, 2)
      rhs_deq_in = jnp.swapaxes(rhs_deq, 1, 2)
    else:
      rhs_q_in = rhs_q
      rhs_deq_in = rhs_deq
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq_in,
        gs,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q_in,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        dequant_rhs_in_vmem=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(actual))))
    chex.assert_trees_all_close(actual, expected, rtol=1e-2, atol=1e-4)

  def test_vmem_rhs_dequant_validation_metadata_and_tiling(self):
    lhs = jnp.zeros((100, 512), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.zeros((4, 512, 256), dtype=jnp.bfloat16)
    rhs_fp8_t = jnp.zeros((4, 256, 512), dtype=jnp.float8_e4m3fn)
    rhs_fp8 = jnp.zeros((4, 512, 256), dtype=jnp.float8_e4m3fn)
    rhs_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
    contract_scale = jnp.ones((4, 1, 512), dtype=jnp.float32)
    gs = jnp.array([25, 25, 25, 25], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)

    with self.assertRaisesRegex(ValueError, "Cannot specify both"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_t,
          gs,
          rhs_scale=rhs_scale,
          transpose_rhs=True,
          dequant_rhs_in_vmem=True,
          rhs_contract_scale=contract_scale,
      )
    with self.assertRaisesRegex(ValueError, "multiple or divisor"):
      gmm_v2.gmm_v2(
          jnp.zeros((128, 768), dtype=jnp.bfloat16),
          jnp.zeros((4, 768, 256), dtype=jnp.float8_e4m3fn),
          jnp.array([32, 32, 32, 32], dtype=jnp.int32),
          rhs_scale=jnp.ones((4, 2, 1, 256), dtype=jnp.float32),
          dequant_rhs_in_vmem=True,
          tile_info=gmm_v2.TileSizes(128, 256, 256, 128),
      )
    with self.assertRaisesRegex(ValueError, "multiple or divisor"):
      gmm_v2.gmm_v2(
          jnp.zeros((128, 192), dtype=jnp.bfloat16),
          jnp.zeros((4, 192, 128), dtype=jnp.float8_e4m3fn),
          jnp.array([32, 32, 32, 32], dtype=jnp.int32),
          rhs_scale=jnp.ones((4, 2, 1, 128), dtype=jnp.float32),
          dequant_rhs_in_vmem=False,
          tile_info=gmm_v2.TileSizes(128, 128, 128, 128),
      )
    with self.assertRaisesRegex(ValueError, "requires rhs_scale"):
      gmm_v2.gmm_v2(lhs, rhs_fp8, gs, dequant_rhs_in_vmem=True)
    with self.assertRaisesRegex(ValueError, "rhs_scale must be 4D"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=contract_scale,
      )
    with self.assertRaisesRegex(
        ValueError, "lhs_scale with unquantized lhs requires lhs quantization"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=jnp.ones((100, 1), dtype=jnp.float32),
          dequant_rhs_in_vmem=True,
      )
    with self.assertRaisesRegex(ValueError, "integer lhs dtypes"):
      gmm_v2.gmm_v2(
          jnp.zeros((100, 512), dtype=jnp.int8),
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          dequant_rhs_in_vmem=True,
      )
    with self.assertRaisesRegex(ValueError, "quantized or <=8-bit lhs"):
      gmm_v2.gmm_v2(
          jnp.zeros((100, 512), dtype=jnp.float8_e4m3fn),
          rhs_fp8,
          gs,
          rhs_scale=rhs_scale,
          dequant_rhs_in_vmem=True,
          rhs_dequant_dtype=jnp.bfloat16,
      )
    rhs_fp8_e5m2 = jnp.zeros((4, 512, 256), dtype=jnp.float8_e5m2)
    with self.assertRaisesRegex(
        ValueError, "lhs_scale with unquantized lhs requires lhs quantization"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_e5m2,
          gs,
          rhs_scale=rhs_scale,
          lhs_scale=jnp.ones((100, 1), dtype=jnp.float32),
          lhs_quant_dtype=jnp.float8_e5m2,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          dequant_rhs_in_vmem=True,
      )
    with self.assertRaisesRegex(
        ValueError, "quantized or <=8-bit lhs.*float8_e5m2"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_e5m2,
          gs,
          rhs_scale=rhs_scale,
          lhs_quant_dtype=jnp.float8_e5m2,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          dequant_rhs_in_vmem=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "transpose_rhs=True"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          rhs_contract_scale=contract_scale,
          rhs_dequant_dtype=jnp.bfloat16,
      )
    with self.assertRaisesRegex(
        NotImplementedError, "unscaled, unquantized lhs"
    ):
      gmm_v2.gmm_v2(
          lhs,
          jnp.swapaxes(rhs_fp8_e5m2, 1, 2),
          gs,
          lhs_quant_dtype=jnp.float8_e5m2,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          transpose_rhs=True,
          rhs_contract_scale=contract_scale,
          rhs_dequant_dtype=jnp.bfloat16,
      )
    with self.assertRaisesRegex(
        NotImplementedError, "unscaled, unquantized lhs"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_t,
          gs,
          lhs_scale=jnp.ones((1, 1), dtype=jnp.float32),
          transpose_rhs=True,
          rhs_contract_scale=contract_scale,
      )
    for lhs_8bit_dtype in (jnp.float8_e4m3fn, jnp.int8):
      with self.assertRaisesRegex(
          NotImplementedError, "unscaled, unquantized lhs"
      ):
        gmm_v2.gmm_v2(
            jnp.zeros((100, 512), dtype=lhs_8bit_dtype),
            rhs_fp8_t,
            gs,
            transpose_rhs=True,
            rhs_contract_scale=contract_scale,
        )
    with self.assertRaisesRegex(ValueError, "float8 rhs codes"):
      gmm_v2.gmm_v2(
          lhs,
          jnp.swapaxes(rhs_bf16, 1, 2),
          gs,
          transpose_rhs=True,
          rhs_contract_scale=contract_scale,
          rhs_dequant_dtype=jnp.bfloat16,
      )
    with self.assertRaisesRegex(ValueError, "rhs_contract_scale must have"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_t,
          gs,
          transpose_rhs=True,
          rhs_contract_scale=jnp.ones((4, 2, 512), dtype=jnp.float32),
      )
    with self.assertRaisesRegex(ValueError, "rhs_dequant_dtype requires"):
      gmm_v2.gmm_v2(lhs, rhs_bf16, gs, rhs_dequant_dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "floating-point dtype"):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_t,
          gs,
          transpose_rhs=True,
          rhs_contract_scale=contract_scale,
          rhs_dequant_dtype=jnp.int8,
      )
    with self.assertRaisesRegex(NotImplementedError, "whole tiles"):
      gmm_v2.gmm_v2(
          jnp.zeros((128, 384), dtype=jnp.bfloat16),
          jnp.zeros((4, 256, 384), dtype=jnp.float8_e4m3fn),
          jnp.array([32, 32, 32, 32], dtype=jnp.int32),
          transpose_rhs=True,
          rhs_contract_scale=jnp.ones((4, 1, 384), dtype=jnp.float32),
          tile_info=gmm_v2.TileSizes(128, 256, 256, 128),
      )

    # Verify scope/metadata emit active flags and omit defaults.
    lhs_aligned = jnp.zeros((128, 512), dtype=jnp.bfloat16)
    gs_aligned = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    default_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8_t,
        None,
        None,
        None,
        gs_aligned,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        transpose_rhs=True,
    )
    default_meta = gmm_v2.get_metadata(default_cfgs)
    self.assertNotIn("dequant_rhs_in_vmem", default_meta)
    self.assertNotIn("contract_scale_mode", default_meta)
    self.assertNotIn("rhs_contract_dequant", default_meta)
    self.assertNotIn("rhs_dequant_dtype", default_meta)
    self.assertNotIn("rhs_cfgs.dequant_in_vmem", default_meta)

    cdq_cfgs = gmm_v2.make_gmm_configs(
        lhs_aligned,
        rhs_fp8_t,
        None,
        None,
        None,
        gs_aligned,
        off,
        tile_info=gmm_v2.calculate_tiling_from_request,
        vmem_limit_bytes=32 * 1024 * 1024,
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        transpose_rhs=True,
        rhs_contract_scale=contract_scale,
    )
    self.assertIs(
        cdq_cfgs.contract_scale_mode, gmm_v2.ContractScaleMode.RHS_DEQUANT
    )
    self.assertTrue(cdq_cfgs.rhs_dequant_cache)
    self.assertIn("-rhs_cdq", gmm_v2.get_scope_name(cdq_cfgs))
    cdq_meta = gmm_v2.get_metadata(cdq_cfgs)
    self.assertEqual(cdq_meta["contract_scale_mode"], "rhs_dequant")
    self.assertTrue(cdq_meta["rhs_contract_dequant"])
    self.assertEqual(cdq_meta["rhs_dequant_dtype"], "bfloat16")

    # Under tight VMEM, `ContractScaleMode.RHS_DEQUANT` accounts for the VMEM
    # cache tile and shrinks `tile_n` relative to plain 1-byte FP8 weights.
    dims_large = gmm_v2.Dimensions(
        size_m=512,
        size_k=2048,
        size_n=4096,
        size_group=4,
        size_lhs_group=4,
        size_lhs_sublane=16,
    )
    lhs_c = gmm_v2.InputConfigs(
        quant_dtype=None, quant_block_size=512, dtype=jnp.dtype(jnp.bfloat16)
    )
    rhs_c = gmm_v2.InputConfigs(
        quant_dtype=None,
        quant_block_size=2048,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        is_transposed=True,
    )
    tiles_no_cache = gmm_v2.calculate_tiling(
        dims_large, lhs_c, rhs_c, vmem_limit_bytes=36 * 1024 * 1024
    )
    tiles_with_cache = gmm_v2.calculate_tiling(
        dims_large,
        lhs_c,
        rhs_c,
        vmem_limit_bytes=36 * 1024 * 1024,
        rhs_dequant_dtype=jnp.dtype(jnp.bfloat16),
        contract_scale_mode=gmm_v2.ContractScaleMode.RHS_DEQUANT,
    )
    self.assertLess(tiles_with_cache.tile_n, tiles_no_cache.tile_n)

    # Per-N-strip `dequant_in_vmem` surcharge does not shrink forward `tile_n`
    # below `dequant_in_vmem=False` on `silu` shapes with 57 MiB VMEM.
    dims_fwd_silu = gmm_v2.Dimensions(
        size_m=4096,
        size_k=4096,
        size_n=2048,
        size_group=4,
        size_lhs_group=4,
        size_lhs_sublane=16,
    )
    rhs_fwd_c = gmm_v2.InputConfigs(
        quant_dtype=None,
        quant_block_size=256,
        dtype=jnp.dtype(jnp.float8_e4m3fn),
        has_scale=True,
        is_transposed=False,
    )
    rhs_fwd_dq_c = dataclasses.replace(rhs_fwd_c, dequant_in_vmem=True)
    tiles_fwd_no_dq = gmm_v2.calculate_tiling(
        dims_fwd_silu,
        lhs_c,
        rhs_fwd_c,
        vmem_limit_bytes=57 * 1024 * 1024,
        fuse_act="silu",
    )
    tiles_fwd_dq = gmm_v2.calculate_tiling(
        dims_fwd_silu,
        lhs_c,
        rhs_fwd_dq_c,
        vmem_limit_bytes=57 * 1024 * 1024,
        fuse_act="silu",
        rhs_dequant_dtype=jnp.dtype(jnp.bfloat16),
    )
    self.assertEqual(tiles_fwd_dq.tile_n, tiles_fwd_no_dq.tile_n)

  @parameterized.named_parameters(
      dict(
          testcase_name="default_vmem_384x384",
          out_size=384,
          vmem_limit_bytes=None,
      ),
      dict(
          testcase_name="tight_vmem_384x384",
          out_size=384,
          vmem_limit_bytes=1000 * 1024,
      ),
      dict(
          testcase_name="tight_vmem_384x640",
          out_size=640,
          vmem_limit_bytes=1500 * 1024,
      ),
  )
  def test_rhs_contract_scale_default_tiling_non_pow2(
      self, out_size, vmem_limit_bytes
  ):
    m_rows, in_size, num_groups = 128, 384, 3
    gs = jnp.array([50, 30, 48], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(810), 3)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_codes = jax.random.normal(
        k1, (num_groups, out_size, in_size), dtype=jnp.float32
    ).astype(jnp.float8_e4m3fn)
    contract_scale = (
        jnp.abs(jax.random.normal(k2, (num_groups, 1, in_size), jnp.float32))
        * 0.05
        + 0.01
    )
    rhs_deq = gmm_v2.dequantize_fp8_codes(
        rhs_codes, contract_scale, jnp.bfloat16
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq,
        gs,
        transpose_rhs=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_codes,
        gs,
        transpose_rhs=True,
        vmem_limit_bytes=vmem_limit_bytes,
        rhs_contract_scale=contract_scale,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    if vmem_limit_bytes is None:
      chex.assert_trees_all_equal(actual, expected)
    else:
      chex.assert_trees_all_close(actual, expected, atol=1e-2, rtol=1e-2)

  @parameterized.product(
      num_k=[1, 2, 3],
      transpose_rhs=[False, True],
  )
  def test_dequant_rhs_in_vmem_num_k_dispatch(self, num_k, transpose_rhs):
    tile_k = 256
    in_size = tile_k * num_k
    num_blocks = num_k * 2
    m_rows, out_size, num_groups = 140, 256, 4
    gs = jnp.array([33, 65, 0, 42], dtype=jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(813), 3)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_shape = (
        (num_groups, out_size, in_size)
        if transpose_rhs
        else (num_groups, in_size, out_size)
    )
    rhs_codes = jax.random.normal(k1, rhs_shape, dtype=jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    rhs_scale = (
        jnp.abs(
            jax.random.normal(
                k2, (num_groups, num_blocks, 1, out_size), jnp.float32
            )
        )
        * 0.05
        + 0.01
    )
    if transpose_rhs:
      rhs_deq = (
          (
              rhs_codes.astype(jnp.float32).reshape(
                  num_groups, out_size, num_blocks, in_size // num_blocks
              )
              * jnp.moveaxis(rhs_scale, -1, 1)
          )
          .reshape(num_groups, out_size, in_size)
          .astype(jnp.bfloat16)
      )
    else:
      rhs_deq = (
          (
              rhs_codes.astype(jnp.float32).reshape(
                  num_groups, num_blocks, in_size // num_blocks, out_size
              )
              * rhs_scale
          )
          .reshape(num_groups, in_size, out_size)
          .astype(jnp.bfloat16)
      )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=tile_k, tile_n=128, bucket_base=128
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq,
        gs,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_codes,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        dequant_rhs_in_vmem=True,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)

  @parameterized.product(
      transpose_rhs=[False, True],
      rhs_dequant_dtype=[jnp.bfloat16, jnp.float32],
      with_partial_sum=[False, True],
  )
  def test_dequant_rhs_in_vmem_f32_and_partial_sum(
      self, transpose_rhs, rhs_dequant_dtype, with_partial_sum
  ):
    m_rows, in_size, out_size, num_groups = 140, 512, 256, 4
    num_blocks = 4
    gs = jnp.array([29, 0, 67, 44], dtype=jnp.int32)
    k0, k1, k2, k3 = jax.random.split(jax.random.key(814), 4)
    lhs = jax.random.normal(k0, (m_rows, in_size), dtype=jnp.bfloat16)
    rhs_shape = (
        (num_groups, out_size, in_size)
        if transpose_rhs
        else (num_groups, in_size, out_size)
    )
    rhs_codes = jax.random.normal(k1, rhs_shape, dtype=jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    rhs_scale = (
        jnp.abs(
            jax.random.normal(
                k2, (num_groups, num_blocks, 1, out_size), jnp.float32
            )
        )
        * 0.05
        + 0.01
    )
    if transpose_rhs:
      rhs_deq = (
          (
              rhs_codes.astype(jnp.float32).reshape(
                  num_groups, out_size, num_blocks, in_size // num_blocks
              )
              * jnp.moveaxis(rhs_scale, -1, 1)
          )
          .reshape(num_groups, out_size, in_size)
          .astype(rhs_dequant_dtype)
      )
    else:
      rhs_deq = (
          (
              rhs_codes.astype(jnp.float32).reshape(
                  num_groups, num_blocks, in_size // num_blocks, out_size
              )
              * rhs_scale
          )
          .reshape(num_groups, in_size, out_size)
          .astype(rhs_dequant_dtype)
      )
    out_dtype = (
        jnp.float32
        if rhs_dequant_dtype == jnp.float32
        else jnp.bfloat16
    )
    partial_sum = (
        jax.random.normal(k3, (m_rows, out_size), dtype=out_dtype)
        if with_partial_sum
        else None
    )
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=128, bucket_base=128
    )

    expected = gmm_v2.gmm_v2(
        lhs,
        rhs_deq,
        gs,
        partial_sum=partial_sum,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        preferred_element_type=out_dtype,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_codes,
        gs,
        rhs_scale=rhs_scale,
        partial_sum=partial_sum,
        tile_info=tiles,
        transpose_rhs=transpose_rhs,
        dequant_rhs_in_vmem=True,
        rhs_dequant_dtype=rhs_dequant_dtype,
        preferred_element_type=out_dtype,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_equal(actual, expected)


class GmmV2ContractScaleTest(parameterized.TestCase):
  """Tests for LHS-side contracting-axis `rhs_contract_scale` in `gmm_v2`."""

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @staticmethod
  def _supported_fp8_dtype() -> jnp.dtype | None:
    tpu_info = pltpu.get_tpu_info()
    if tpu_info.fp8_ops_per_second == 0:
      return None
    return jnp.dtype(
        jnp.float8_e4m3fn
        if tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn)
        else jnp.float8_e5m2
    )

  def _require_fp8_dtype(
      self, lhs_quant_dtype: jax.typing.DTypeLike | None = None
  ) -> jnp.dtype:
    rhs_dtype = self._supported_fp8_dtype()
    if rhs_dtype is None:
      self.skipTest("FP8 contract_scale test requires an FP8-capable TPU.")
    if (
        lhs_quant_dtype is not None
        and not pltpu.get_tpu_info().is_matmul_supported(
            lhs_quant_dtype, rhs_dtype
        )
    ):
      self.skipTest(
          f"Unsupported fp8 matmul dtypes on this TPU: {lhs_quant_dtype},"
          f" {rhs_dtype}"
      )
    return rhs_dtype

  @parameterized.product(
      shape=[(8, 512, 2048), (8, 2048, 512)],
      quant_cfg=[
          ("bf16_unquant", False, None),
          ("default_w8a16", True, None),
          ("fp8_e4m3", True, jnp.float8_e4m3fn),
          ("fp8_e5m2", True, jnp.float8_e5m2),
      ],
      transpose_rhs=[False, True],
  )
  def test_contract_scale_parity_and_mutation(
      self, shape, quant_cfg, transpose_rhs
  ):
    _, maybe_quantize_lhs, lhs_quant_dtype = quant_cfg
    rhs_dtype = self._require_fp8_dtype(lhs_quant_dtype)

    num_groups, size_k, size_n = shape
    batch_size = 512
    k0, k1, k2 = jax.random.split(jax.random.key(17), 3)
    lhs = (
        jax.random.normal(k0, (batch_size, size_k), jnp.float32) * 0.25
    ).astype(jnp.bfloat16)
    rhs_f = (
        jax.random.normal(k1, (num_groups, size_n, size_k), jnp.float32) * 0.5
    )
    rhs_q = rhs_f.astype(rhs_dtype)
    rhs_in = rhs_q if transpose_rhs else rhs_q.swapaxes(1, 2)
    rhs_ref = rhs_q.swapaxes(1, 2)
    c_scale = jnp.exp(
        jnp.clip(
            2.0 * jax.random.normal(k2, (num_groups, 1, size_k)), -3.0, 3.0
        )
    ).astype(jnp.float32)
    group_sizes = jnp.array([64, 0, 128, 37, 91, 64, 80, 48], dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs_ref, group_sizes, rhs_contract_scale=c_scale
    ).astype(jnp.float32)

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        group_sizes,
        rhs_contract_scale=c_scale,
        maybe_quantize_lhs=maybe_quantize_lhs,
        lhs_quant_dtype=(
            None if lhs_quant_dtype is None else jnp.dtype(lhs_quant_dtype)
        ),
        transpose_rhs=transpose_rhs,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)

    self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
    diff = jnp.abs(actual - expected)
    max_ref = float(jnp.max(jnp.abs(expected)))
    rel_l2 = float(jnp.linalg.norm(diff) / (jnp.linalg.norm(expected) + 1e-8))
    if lhs_quant_dtype is None:
      self.assertLess(rel_l2, 1e-2)
      self.assertLess(float(jnp.max(diff)), 2e-2 * max_ref)
    elif lhs_quant_dtype == jnp.float8_e5m2:
      self.assertLess(rel_l2, 1.5e-1)
    else:
      self.assertLess(rel_l2, 8e-2)

    c_scale_swap_expert = jnp.roll(c_scale, shift=1, axis=0)
    ref_bad_expert = reference_gmm(
        lhs, rhs_ref, group_sizes, rhs_contract_scale=c_scale_swap_expert
    ).astype(jnp.float32)
    self.assertGreater(
        float(
            jnp.linalg.norm(actual - ref_bad_expert)
            / (jnp.linalg.norm(expected) + 1e-8)
        ),
        0.5,
    )
    c_scale_swap_chan = jnp.roll(c_scale, shift=1, axis=2)
    ref_bad_chan = reference_gmm(
        lhs, rhs_ref, group_sizes, rhs_contract_scale=c_scale_swap_chan
    ).astype(jnp.float32)
    self.assertGreater(
        float(
            jnp.linalg.norm(actual - ref_bad_chan)
            / (jnp.linalg.norm(expected) + 1e-8)
        ),
        0.5,
    )

  def test_validation_errors(self):
    lhs = jnp.ones((128, 256), dtype=jnp.bfloat16)
    rhs = jnp.ones((4, 256, 256), dtype=jnp.bfloat16)
    group_sizes = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    c_scale = jnp.ones((4, 1, 256), dtype=jnp.float32)
    r_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
    r_bias = jnp.ones((4, 1, 256), dtype=jnp.float32)
    lhs_scale = jnp.ones((1, 1), dtype=jnp.float32)

    with self.assertRaisesRegex(NotImplementedError, "rhs_scale"):
      gmm_v2.gmm_v2(
          lhs, rhs, group_sizes, rhs_scale=r_scale, rhs_contract_scale=c_scale
      )
    with self.assertRaisesRegex(NotImplementedError, "rhs_bias"):
      gmm_v2.gmm_v2(
          lhs, rhs, group_sizes, rhs_bias=r_bias, rhs_contract_scale=c_scale
      )
    with self.assertRaisesRegex(NotImplementedError, "fuse_act"):
      gmm_v2.gmm_v2(
          lhs, rhs, group_sizes, rhs_contract_scale=c_scale, fuse_act="silu"
      )
    for maybe_quantize_lhs in (True, False):
      with self.subTest(maybe_quantize_lhs=maybe_quantize_lhs):
        with self.assertRaisesRegex(
            NotImplementedError, "does not support lhs_scale"
        ):
          gmm_v2.gmm_v2(
              lhs,
              rhs,
              group_sizes,
              lhs_scale=lhs_scale,
              maybe_quantize_lhs=maybe_quantize_lhs,
              rhs_contract_scale=c_scale,
          )
    fp8_dtype = self._supported_fp8_dtype()
    if fp8_dtype is not None:
      with self.assertRaisesRegex(
          NotImplementedError, "does not support lhs_scale"
      ):
        gmm_v2.gmm_v2(
            lhs,
            jnp.ones((4, 256, 256), dtype=fp8_dtype),
            group_sizes,
            lhs_scale=lhs_scale,
            lhs_quant_dtype=fp8_dtype,
            rhs_contract_scale=c_scale,
        )
    for bad_shape in ((4, 256), (3, 1, 256), (4, 1, 128), (4, 2, 256)):
      with self.subTest(bad_shape=bad_shape):
        with self.assertRaisesRegex(ValueError, "rhs_contract_scale must have"):
          gmm_v2.gmm_v2(
              lhs,
              rhs,
              group_sizes,
              rhs_contract_scale=jnp.ones(bad_shape, dtype=jnp.float32),
          )
    for bad_dtype in (jnp.float8_e4m3fn, jnp.int8, jnp.int32):
      with self.subTest(bad_dtype=bad_dtype):
        with self.assertRaisesRegex(NotImplementedError, "at least 16 bits"):
          gmm_v2.gmm_v2(
              jnp.ones((128, 256), dtype=bad_dtype),
              rhs,
              group_sizes,
              rhs_contract_scale=c_scale,
          )

  def test_dispatch_config_cost_scope_and_metadata(self):
    lhs = jnp.ones((256, 512), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.ones((8, 512, 256), dtype=jnp.bfloat16)
    group_sizes = jnp.full((8,), 32, dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    c_scale = jnp.ones((8, 1, 512), dtype=jnp.float32)
    tile_info = gmm_v2.TileSizes(
        tile_m=128, tile_k=512, tile_n=256, bucket_base=128
    )

    cfgs_bf16 = gmm_v2.make_gmm_configs(
        lhs,
        rhs_bf16,
        None,
        None,
        None,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        rhs_contract_scale=c_scale,
    )
    self.assertIs(
        cfgs_bf16.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
    )
    self.assertIsNone(cfgs_bf16.lhs_cfgs.quant_dtype)
    self.assertFalse(cfgs_bf16.lhs_f32_scale)
    self.assertEqual(cfgs_bf16.acc_dtype, jnp.dtype(jnp.float32))
    self.assertIn("-rhs_cs", gmm_v2.get_scope_name(cfgs_bf16))
    self.assertNotIn("-lf32s", gmm_v2.get_scope_name(cfgs_bf16))
    bf16_meta = gmm_v2.get_metadata(cfgs_bf16)
    self.assertEqual(bf16_meta["contract_scale_mode"], "lhs_scale")
    self.assertNotIn("rhs_contract_dequant", bf16_meta)
    self.assertNotIn("lhs_f32_scale", bf16_meta)

    cfgs_bf16_t = gmm_v2.make_gmm_configs(
        lhs,
        rhs_bf16.swapaxes(1, 2),
        None,
        None,
        None,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=None,
        zero_initialize=True,
        transpose_rhs=True,
        rhs_contract_scale=c_scale,
        rhs_dequant_dtype=None,
    )
    self.assertIs(
        cfgs_bf16_t.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
    )
    self.assertFalse(cfgs_bf16_t.lhs_f32_scale)

    cfgs_plain = gmm_v2.make_gmm_configs(
        lhs,
        rhs_bf16,
        None,
        None,
        None,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=True,
    )
    self.assertIs(cfgs_plain.contract_scale_mode, gmm_v2.ContractScaleMode.NONE)
    self.assertNotIn("-rhs_cs", gmm_v2.get_scope_name(cfgs_plain))
    plain_meta = gmm_v2.get_metadata(cfgs_plain)
    self.assertNotIn("contract_scale_mode", plain_meta)
    self.assertNotIn("rhs_contract_dequant", plain_meta)
    self.assertEqual(
        gmm_v2.get_cost_estimate(cfgs_bf16).bytes_accessed
        - gmm_v2.get_cost_estimate(cfgs_plain).bytes_accessed,
        8 * 512 * 4,
    )

    cfgs_int8 = gmm_v2.make_gmm_configs(
        lhs,
        jnp.ones((8, 256, 512), dtype=jnp.int8),
        None,
        None,
        None,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=None,
        zero_initialize=True,
        transpose_rhs=True,
        rhs_contract_scale=c_scale,
    )
    self.assertIs(
        cfgs_int8.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
    )

    fp8_dtype = self._supported_fp8_dtype()
    if fp8_dtype is not None:
      rhs_fp8_t = jnp.ones((8, 256, 512), dtype=fp8_dtype)
      rhs_fp8 = jnp.ones((8, 512, 256), dtype=fp8_dtype)
      # Aligned transposed FP8 with no lhs_quant_dtype uses VMEM RHS dequant.
      cfgs_cdq = gmm_v2.make_gmm_configs(
          lhs,
          rhs_fp8_t,
          None,
          None,
          None,
          group_sizes,
          group_offset,
          tile_info=tile_info,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          zero_initialize=True,
          transpose_rhs=True,
          rhs_contract_scale=c_scale,
      )
      self.assertIs(
          cfgs_cdq.contract_scale_mode, gmm_v2.ContractScaleMode.RHS_DEQUANT
      )
      self.assertIsNone(cfgs_cdq.lhs_cfgs.quant_dtype)
      self.assertFalse(cfgs_cdq.lhs_f32_scale)
      self.assertIn("-rhs_cdq", gmm_v2.get_scope_name(cfgs_cdq))

      # Explicit lhs_quant_dtype routes to LHS-side contract scaling (W8A8).
      cfgs_w8a8 = gmm_v2.make_gmm_configs(
          lhs,
          rhs_fp8_t,
          None,
          None,
          None,
          group_sizes,
          group_offset,
          tile_info=tile_info,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=jnp.dtype(fp8_dtype),
          zero_initialize=True,
          transpose_rhs=True,
          rhs_contract_scale=c_scale,
      )
      self.assertIs(
          cfgs_w8a8.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
      )
      self.assertEqual(cfgs_w8a8.lhs_cfgs.quant_dtype, fp8_dtype)
      self.assertTrue(cfgs_w8a8.lhs_f32_scale)
      self.assertEqual(cfgs_w8a8.acc_dtype, jnp.dtype(jnp.float32))
      w8a8_scope = gmm_v2.get_scope_name(cfgs_w8a8)
      self.assertIn("-rhs_cs", w8a8_scope)
      self.assertIn("-lf32s", w8a8_scope)
      self.assertTrue(gmm_v2.get_metadata(cfgs_w8a8)["lhs_f32_scale"])

      # transpose_rhs=False routes to LHS-side contract scaling without
      # unexpectedly quantizing lhs when lhs_quant_dtype is omitted.
      cfgs_nt = gmm_v2.make_gmm_configs(
          lhs,
          rhs_fp8,
          None,
          None,
          None,
          group_sizes,
          group_offset,
          tile_info=tile_info,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          zero_initialize=True,
          transpose_rhs=False,
          rhs_contract_scale=c_scale,
      )
      self.assertIs(
          cfgs_nt.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
      )
      self.assertIsNone(cfgs_nt.lhs_cfgs.quant_dtype)
      self.assertFalse(cfgs_nt.lhs_f32_scale)

      # Unaligned K routes to LHS-side contract scaling.
      cfgs_unaligned = gmm_v2.make_gmm_configs(
          jnp.ones((256, 300), dtype=jnp.bfloat16),
          jnp.ones((8, 256, 300), dtype=fp8_dtype),
          None,
          None,
          None,
          group_sizes,
          group_offset,
          tile_info=gmm_v2.calculate_tiling_from_request,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          zero_initialize=True,
          transpose_rhs=True,
          rhs_contract_scale=jnp.ones((8, 1, 300), dtype=jnp.float32),
      )
      self.assertIs(
          cfgs_unaligned.contract_scale_mode,
          gmm_v2.ContractScaleMode.LHS_SCALE,
      )

      # Unaligned N (multiple of 32, not num_lanes) routes to LHS-side
      # contract scaling.
      cfgs_unaligned_n = gmm_v2.make_gmm_configs(
          lhs,
          jnp.ones((8, 160, 512), dtype=fp8_dtype),
          None,
          None,
          None,
          group_sizes,
          group_offset,
          tile_info=gmm_v2.calculate_tiling_from_request,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=None,
          zero_initialize=True,
          transpose_rhs=True,
          rhs_contract_scale=c_scale,
      )
      self.assertIs(
          cfgs_unaligned_n.contract_scale_mode,
          gmm_v2.ContractScaleMode.LHS_SCALE,
      )

  def test_contract_scale_bf16_rhs_and_4d_scale(self):
    num_groups, batch_size, size_k, size_n = 4, 256, 512, 256
    k0, k1, k2 = jax.random.split(jax.random.key(23), 3)
    lhs = jax.random.normal(k0, (batch_size, size_k), jnp.bfloat16) * 0.25
    rhs = (
        jax.random.normal(k1, (num_groups, size_n, size_k), jnp.bfloat16) * 0.25
    )
    c_scale = jnp.exp(
        jax.random.normal(k2, (num_groups, 1, size_k), jnp.float32)
    )
    group_sizes = jnp.array([50, 0, 110, 96], dtype=jnp.int32)
    expected = reference_gmm(
        lhs, rhs.swapaxes(1, 2), group_sizes, rhs_contract_scale=c_scale
    )
    for scale_in in (c_scale, c_scale.reshape(num_groups, 1, 1, size_k)):
      with self.subTest(scale_shape=scale_in.shape):
        actual = gmm_v2.gmm_v2(
            lhs,
            rhs,
            group_sizes,
            rhs_contract_scale=scale_in,
            transpose_rhs=True,
            maybe_quantize_lhs=True,
            preferred_element_type=jnp.dtype(jnp.bfloat16),
        )
        rel_l2 = float(
            jnp.linalg.norm(
                actual.astype(jnp.float32) - expected.astype(jnp.float32)
            )
            / jnp.linalg.norm(expected.astype(jnp.float32))
        )
        self.assertLess(rel_l2, 1e-2)

  @parameterized.parameters(False, True)
  def test_contract_scale_int8_rhs_fallback_cast(self, transpose_rhs):
    num_groups, batch_size, size_k, size_n = 4, 256, 512, 256
    k0, k1, k2 = jax.random.split(jax.random.key(29), 3)
    lhs = jax.random.normal(k0, (batch_size, size_k), jnp.bfloat16) * 0.25
    rhs = jax.random.randint(
        k1, (num_groups, size_n, size_k), -8, 8, dtype=jnp.int8
    )
    rhs_in = rhs if transpose_rhs else rhs.swapaxes(1, 2)
    c_scale = jnp.exp(
        jax.random.normal(k2, (num_groups, 1, size_k), jnp.float32)
    )
    group_sizes = jnp.array([50, 0, 110, 96], dtype=jnp.int32)
    expected = reference_gmm(
        lhs, rhs.swapaxes(1, 2), group_sizes, rhs_contract_scale=c_scale
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        group_sizes,
        rhs_contract_scale=c_scale,
        transpose_rhs=transpose_rhs,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
    rel_l2 = float(
        jnp.linalg.norm(
            actual.astype(jnp.float32) - expected.astype(jnp.float32)
        )
        / jnp.linalg.norm(expected.astype(jnp.float32))
    )
    self.assertLess(rel_l2, 1e-2)

  @parameterized.product(
      lhs_quant_dtype=[None, jnp.float8_e5m2, jnp.float8_e4m3fn],
      transpose_rhs=[False, True],
  )
  def test_contract_scale_group_offset_and_partial_sum(
      self, lhs_quant_dtype, transpose_rhs
  ):
    rhs_dtype = self._require_fp8_dtype(lhs_quant_dtype)
    local_groups = 8
    group_offset = jnp.array([4], dtype=jnp.int32)
    batch_size, size_k, size_n = 512, 512, 512
    k0, k1, k2, k3 = jax.random.split(jax.random.key(31), 4)
    lhs = (
        jax.random.normal(k0, (batch_size, size_k), jnp.float32) * 0.25
    ).astype(jnp.bfloat16)
    rhs_q = (
        jax.random.normal(k1, (local_groups, size_n, size_k), jnp.float32) * 0.5
    ).astype(rhs_dtype)
    rhs_in = rhs_q if transpose_rhs else rhs_q.swapaxes(1, 2)
    c_scale = jnp.exp(
        jnp.clip(
            1.5 * jax.random.normal(k2, (local_groups, 1, size_k)), -2.5, 2.5
        )
    ).astype(jnp.float32)
    partial_sum = (
        jax.random.normal(k3, (batch_size, size_n), jnp.float32) * 0.5
    ).astype(jnp.bfloat16)
    group_sizes = jnp.array(
        [32, 16, 48, 24, 40, 0, 55, 19, 36, 44, 28, 34, 40, 32, 32, 32],
        dtype=jnp.int32,
    )
    expected = reference_gmm(
        lhs,
        rhs_q.swapaxes(1, 2),
        group_sizes,
        partial_sum=partial_sum,
        group_offset=group_offset,
        rhs_contract_scale=c_scale,
    ).astype(jnp.float32)
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        group_sizes,
        group_offset=group_offset,
        partial_sum=partial_sum,
        rhs_contract_scale=c_scale,
        maybe_quantize_lhs=lhs_quant_dtype is not None,
        lhs_quant_dtype=(
            None if lhs_quant_dtype is None else jnp.dtype(lhs_quant_dtype)
        ),
        transpose_rhs=transpose_rhs,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)
    local_start = int(jnp.sum(group_sizes[:4]))
    local_end = int(jnp.sum(group_sizes[: 4 + local_groups]))
    np.testing.assert_array_equal(actual[:local_start], 0.0)
    np.testing.assert_array_equal(actual[local_end:], 0.0)
    loc_act = actual[local_start:local_end]
    loc_exp = expected[local_start:local_end]
    rel_l2 = float(
        jnp.linalg.norm(loc_act - loc_exp) / jnp.linalg.norm(loc_exp)
    )
    self.assertLess(rel_l2, 1.5e-1 if lhs_quant_dtype is not None else 1e-2)

  @parameterized.parameters(jnp.float8_e4m3fn, jnp.float8_e5m2)
  def test_contract_scale_edge_rows_zero_tiny_and_tail_k(self, lhs_quant_dtype):
    rhs_dtype = self._require_fp8_dtype(lhs_quant_dtype)
    _poison_vmem_all_cores()
    num_groups, batch_size, size_k, size_n = 4, 128, 384, 256
    k0, k1, k2 = jax.random.split(jax.random.key(41), 3)
    lhs = (
        jax.random.normal(k0, (batch_size, size_k), jnp.float32) * 0.25
    ).astype(jnp.bfloat16)
    lhs = lhs.at[0].set(0.0).at[1].set(jnp.bfloat16(1e-35))
    rhs_q = (
        jax.random.normal(k1, (num_groups, size_n, size_k), jnp.float32) * 0.5
    ).astype(rhs_dtype)
    c_scale = jnp.exp(
        jax.random.uniform(k2, (num_groups, 1, size_k), jnp.float32, -1.0, 1.0)
    )
    group_sizes = jnp.array([32, 0, 48, 48], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=256, bucket_base=128
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_contract_scale=c_scale,
        tile_info=tiles,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=jnp.dtype(lhs_quant_dtype),
        transpose_rhs=True,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
    np.testing.assert_array_equal(actual[0], 0.0)
    np.testing.assert_allclose(actual[1], 0.0, atol=1e-30)

    expected = reference_gmm(
        lhs, rhs_q.swapaxes(1, 2), group_sizes, rhs_contract_scale=c_scale
    ).astype(jnp.float32)
    rel_l2 = float(
        jnp.linalg.norm(actual[2:] - expected[2:])
        / jnp.linalg.norm(expected[2:])
    )
    self.assertLess(rel_l2, 1.5e-1)

  def test_contract_scale_unaligned_k_with_nans(self):
    rhs_dtype = self._require_fp8_dtype(jnp.float8_e5m2)
    num_lanes = pltpu.get_tpu_info().num_lanes
    size_k = 2 * num_lanes + 44
    num_groups, batch_size, size_n = 4, 128, 256
    k0, k1, k2 = jax.random.split(jax.random.key(53), 3)

    lhs = jax.random.normal(k0, (batch_size, size_k), jnp.bfloat16) * 0.25
    c_scale = jnp.exp(
        jax.random.uniform(k2, (num_groups, 1, size_k), jnp.float32, -1.0, 1.0)
    )
    rhs_q = (
        jax.random.normal(k1, (num_groups, size_n, size_k), jnp.float32) * 0.5
    ).astype(rhs_dtype)
    group_sizes = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    expected = reference_gmm(
        lhs, rhs_q.swapaxes(1, 2), group_sizes, rhs_contract_scale=c_scale
    ).astype(jnp.float32)
    for lhs_q_dtype in (None, jnp.float8_e5m2):
      with self.subTest(lhs_quant_dtype=lhs_q_dtype):
        _poison_vmem_all_cores()
        actual = gmm_v2.gmm_v2(
            lhs,
            rhs_q,
            group_sizes,
            rhs_contract_scale=c_scale,
            maybe_quantize_lhs=lhs_q_dtype is not None,
            lhs_quant_dtype=(
                None if lhs_q_dtype is None else jnp.dtype(lhs_q_dtype)
            ),
            transpose_rhs=True,
            preferred_element_type=jnp.dtype(jnp.bfloat16),
        ).astype(jnp.float32)
        self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
        rel_l2 = float(
            jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)
        )
        self.assertLess(rel_l2, 1.5e-1 if lhs_q_dtype is not None else 1e-2)

  @parameterized.product(
      scales=[(1e3, 2e2), (1e-2, 1e-6)],
      lhs_hoist_quant=[False, True],
  )
  def test_contract_scale_float16_lhs_w8a8_range(
      self, scales, lhs_hoist_quant
  ):
    if jax.__version_info__ <= (0, 12, 1):
      self.skipTest("TPU float16 lhs loads require JAX > 0.12.1.")
    fp8_dtype = self._require_fp8_dtype()
    lhs_mag, scale_mag = scales
    num_groups, batch_size, size_k, size_n = 4, 128, 512, 256
    k0, k1, k2 = jax.random.split(jax.random.key(57), 3)
    lhs = (
        jax.random.uniform(k0, (batch_size, size_k), jnp.float32, -1.0, 1.0)
        * lhs_mag
    ).astype(jnp.float16)
    rhs_q = (
        jax.random.normal(k1, (num_groups, size_n, size_k), jnp.float32) * 0.5
    ).astype(fp8_dtype)
    c_scale = (
        jax.random.uniform(k2, (num_groups, 1, size_k), jnp.float32, 0.5, 1.5)
        * scale_mag
    )
    group_sizes = jnp.array([32, 0, 48, 48], dtype=jnp.int32)
    # Pass float32 lhs so reference_gmm does not downcast its output to float16.
    expected = reference_gmm(
        lhs.astype(jnp.float32),
        rhs_q.swapaxes(1, 2),
        group_sizes,
        rhs_contract_scale=c_scale,
    )
    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_contract_scale=c_scale,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=fp8_dtype,
        lhs_quant_block_size=256,
        lhs_hoist_quant=lhs_hoist_quant,
        transpose_rhs=True,
        preferred_element_type=jnp.dtype(jnp.float32),
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
    rel_l2 = float(
        jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)
    )
    self.assertLess(rel_l2, 1.5e-1 if fp8_dtype == jnp.float8_e5m2 else 8e-2)


class GmmV2OutScaleTest(parameterized.TestCase):
  """Tests for dedicated post-matmul `out_scale` in `gmm_v2`."""

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @staticmethod
  def _supported_fp8_dtype() -> jnp.dtype:
    tpu_info = pltpu.get_tpu_info()
    return jnp.dtype(
        jnp.float8_e4m3fn
        if tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn)
        else jnp.float8_e5m2
    )

  @parameterized.parameters("none", "scalar", "row")
  def test_out_scale_config_scope_metadata_and_cost(self, scale_kind):
    size_m = 128
    lhs = jnp.ones((size_m, 512), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.ones((4, 512, 256), dtype=jnp.bfloat16)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=512, tile_n=256, bucket_base=128
    )
    if scale_kind == "none":
      out_scale = None
    elif scale_kind == "scalar":
      out_scale = jnp.ones((1, 1), dtype=jnp.float32)
    else:
      out_scale = jnp.ones((size_m, 1), dtype=jnp.float32)

    base_cfgs = gmm_v2.make_gmm_configs(
        lhs,
        rhs_bf16,
        None,
        None,
        None,
        gs,
        off,
        tile_info=tiles,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    cfgs = gmm_v2.make_gmm_configs(
        lhs,
        rhs_bf16,
        None,
        None,
        None,
        gs,
        off,
        tile_info=tiles,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        out_scale=out_scale,
    )
    expect_has = scale_kind != "none"
    expect_row = scale_kind == "row"
    self.assertEqual(cfgs.has_out_scale, expect_has)
    self.assertEqual(cfgs.is_row_out_scale, expect_row)
    self.assertFalse(cfgs.lhs_cfgs.should_use_external_scale)
    scope = gmm_v2.get_scope_name(cfgs)
    meta = gmm_v2.get_metadata(cfgs)
    if expect_has:
      self.assertIn("-os", scope)
      self.assertTrue(meta["has_out_scale"])
    else:
      self.assertNotIn("-os", scope)
      self.assertNotIn("has_out_scale", meta)
    if expect_row:
      self.assertTrue(meta["is_row_out_scale"])
    else:
      self.assertNotIn("is_row_out_scale", meta)
    cost_delta = (
        gmm_v2.get_cost_estimate(cfgs).bytes_accessed
        - gmm_v2.get_cost_estimate(base_cfgs).bytes_accessed
    )
    self.assertEqual(cost_delta, size_m * 4 if expect_row else 0)

    if pltpu.get_tpu_info().fp8_ops_per_second > 0:
      fp8_dtype = self._supported_fp8_dtype()
      rhs_fp8 = jnp.ones((4, 512, 256), dtype=fp8_dtype)
      rhs_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
      q_cfgs = gmm_v2.make_gmm_configs(
          lhs,
          rhs_fp8,
          rhs_scale,
          None,
          None,
          gs,
          off,
          tile_info=tiles,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=fp8_dtype,
          out_scale=out_scale,
          zero_initialize=True,
      )
      self.assertTrue(q_cfgs.lhs_cfgs.should_quantize)
      self.assertFalse(q_cfgs.lhs_cfgs.should_use_external_scale)
      self.assertEqual(q_cfgs.has_out_scale, expect_has)
      self.assertEqual(q_cfgs.is_row_out_scale, expect_row)

  def test_out_scale_row_vmem_tiling(self):
    tm, tk, tn = 128, 512, 1024
    num_lanes = pltpu.get_tpu_info().num_lanes
    # Exact VMEM estimate for bf16 (128, 1024, 512) with lhs_buffer_count=2.
    base_vmem = (
        2 * tm * tk * 2 + 3 * tk * tn * 2 + tm * tn * 4 + 2 * tm * tn * 2
    )
    row_scale_vmem = 2 * tm * num_lanes * 4
    exact_limit = base_vmem + row_scale_vmem
    tight_limit = exact_limit - 1

    dims = _make_dims(size_m=tm, size_k=tk, size_n=tn)
    lhs_cfgs = _bf16_input_configs()
    rhs_cfgs = _bf16_input_configs()
    lhs = jnp.ones((tm, tk), dtype=jnp.bfloat16)
    rhs = jnp.ones((4, tk, tn), dtype=jnp.bfloat16)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)

    def _make_cfgs(out_scale, vmem_limit_bytes):
      return gmm_v2.make_gmm_configs(
          lhs,
          rhs,
          None,
          None,
          None,
          gs,
          off,
          tile_info=gmm_v2.calculate_tiling_from_request,
          vmem_limit_bytes=vmem_limit_bytes,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=False,
          zero_initialize=True,
          out_scale=out_scale,
      )

    with config.disable_multi_core_mode(True):
      tiles_no_row = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=tight_limit,
          has_row_out_scale=False,
      )
      tiles_row_tight = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=tight_limit,
          has_row_out_scale=True,
      )
      tiles_row_exact = gmm_v2.calculate_tiling(
          dims=dims,
          lhs_cfgs=lhs_cfgs,
          rhs_cfgs=rhs_cfgs,
          vmem_limit_bytes=exact_limit,
          has_row_out_scale=True,
      )
      cfgs_none = _make_cfgs(None, tight_limit)
      cfgs_scalar = _make_cfgs(jnp.ones((1, 1), jnp.float32), tight_limit)
      cfgs_row_tight = _make_cfgs(jnp.ones((tm, 1), jnp.float32), tight_limit)
      cfgs_row_exact = _make_cfgs(jnp.ones((tm, 1), jnp.float32), exact_limit)

    self.assertEqual((tiles_no_row.tile_k, tiles_no_row.tile_n), (tk, tn))
    self.assertEqual(
        (tiles_row_tight.tile_k, tiles_row_tight.tile_n), (tk, tn // 2)
    )
    self.assertEqual((tiles_row_exact.tile_k, tiles_row_exact.tile_n), (tk, tn))
    self.assertEqual(cfgs_none.tiles, tiles_no_row)
    self.assertEqual(cfgs_scalar.tiles, cfgs_none.tiles)
    self.assertEqual(cfgs_row_tight.tiles, tiles_row_tight)
    self.assertEqual(cfgs_row_exact.tiles, tiles_row_exact)

  @parameterized.product(bad_shape=[(), (2, 2), (127, 1), (128, 2)])
  def test_out_scale_invalid_shape_raises(self, bad_shape):
    lhs = jnp.ones((128, 256), dtype=jnp.bfloat16)
    rhs = jnp.ones((4, 256, 256), dtype=jnp.bfloat16)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "out_scale must have shape"):
      gmm_v2.gmm_v2(
          lhs, rhs, gs, out_scale=jnp.ones(bad_shape, dtype=jnp.float32)
      )

  def test_out_scale_preserves_dynamic_lhs_quant_block_size_check(self):
    if pltpu.get_tpu_info().fp8_ops_per_second == 0:
      self.skipTest("FP8 dynamic lhs quant check requires fp8 TPU.")
    fp8_dtype = self._supported_fp8_dtype()
    lhs = jnp.ones((128, 512), dtype=jnp.bfloat16)
    rhs_fp8 = jnp.ones((4, 512, 256), dtype=fp8_dtype)
    rhs_scale = jnp.ones((4, 1, 1, 256), dtype=jnp.float32)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)
    with self.assertRaisesRegex(
        NotImplementedError, "full-K dynamic lhs quantization"
    ):
      gmm_v2.make_gmm_configs(
          lhs,
          rhs_fp8,
          rhs_scale,
          None,
          None,
          gs,
          off,
          tile_info=gmm_v2.TileSizes(128, 256, 256, 128),
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=fp8_dtype,
          lhs_quant_block_size=0,
          out_scale=jnp.ones((1, 1), dtype=jnp.float32),
          zero_initialize=True,
      )

  def test_out_scale_with_rhs_contract_scale_routing(self):
    lhs = jnp.ones((128, 512), dtype=jnp.bfloat16)
    rhs_fp8_t = jnp.ones((4, 256, 512), dtype=jnp.float8_e4m3fn)
    rhs_fp8 = jnp.ones((4, 512, 256), dtype=jnp.float8_e4m3fn)
    c_scale = jnp.ones((4, 1, 512), dtype=jnp.float32)
    scalar_s = jnp.ones((1, 1), dtype=jnp.float32)
    row_s = jnp.ones((128, 1), dtype=jnp.float32)
    gs = jnp.array([32, 32, 32, 32], dtype=jnp.int32)
    off = jnp.array([0], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=512, tile_n=256, bucket_base=128
    )

    for deq_dt in (None, jnp.dtype(jnp.bfloat16)):
      with self.subTest(w8a16_dequant_dtype=deq_dt):
        cfgs = gmm_v2.make_gmm_configs(
            lhs,
            rhs_fp8_t,
            None,
            None,
            None,
            gs,
            off,
            tile_info=tiles,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            out_dtype=None,
            acc_dtype=None,
            maybe_quantize_lhs=True,
            transpose_rhs=True,
            out_scale=row_s,
            rhs_contract_scale=c_scale,
            rhs_dequant_dtype=deq_dt,
            zero_initialize=True,
        )
        self.assertIs(
            cfgs.contract_scale_mode, gmm_v2.ContractScaleMode.RHS_DEQUANT
        )
        self.assertTrue(cfgs.has_out_scale)
        self.assertTrue(cfgs.is_row_out_scale)

    cfgs_nt = gmm_v2.make_gmm_configs(
        lhs,
        rhs_fp8,
        None,
        None,
        None,
        gs,
        off,
        tile_info=tiles,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        transpose_rhs=False,
        out_scale=scalar_s,
        rhs_contract_scale=c_scale,
        zero_initialize=True,
    )
    self.assertIs(
        cfgs_nt.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
    )
    self.assertTrue(cfgs_nt.has_out_scale)
    self.assertFalse(cfgs_nt.is_row_out_scale)

    if pltpu.get_tpu_info().fp8_ops_per_second > 0:
      fp8_dtype = self._supported_fp8_dtype()
      cfgs_q = gmm_v2.make_gmm_configs(
          lhs,
          jnp.ones((4, 256, 512), dtype=fp8_dtype),
          None,
          None,
          None,
          gs,
          off,
          tile_info=tiles,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=None,
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=fp8_dtype,
          transpose_rhs=True,
          out_scale=row_s,
          rhs_contract_scale=c_scale,
          zero_initialize=True,
      )
      self.assertIs(
          cfgs_q.contract_scale_mode, gmm_v2.ContractScaleMode.LHS_SCALE
      )
      self.assertTrue(cfgs_q.lhs_cfgs.should_quantize)
      self.assertTrue(cfgs_q.has_out_scale)

    with self.assertRaisesRegex(
        NotImplementedError, "unscaled, unquantized lhs"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8_t,
          gs,
          lhs_scale=scalar_s,
          transpose_rhs=True,
          out_scale=row_s,
          rhs_contract_scale=c_scale,
      )
    with self.assertRaisesRegex(
        NotImplementedError, "does not support lhs_scale"
    ):
      gmm_v2.gmm_v2(
          lhs,
          rhs_fp8,
          gs,
          lhs_scale=scalar_s,
          transpose_rhs=False,
          out_scale=row_s,
          rhs_contract_scale=c_scale,
      )

  def test_out_scale_bf16_parity_epilogue_and_disable_multi_core(self):
    m, k, n, num_groups = 133, 256, 256, 4
    k0, k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.key(59), 7)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16) * 0.5
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16) * 0.5
    rhs_bias = jax.random.normal(k2, (num_groups, 1, n), jnp.bfloat16) * 0.5
    partial_sum = jax.random.normal(k3, (m, n), jnp.bfloat16) * 0.5
    gs = jnp.array([29, 0, 57, 47], dtype=jnp.int32)
    row_scale = jax.random.uniform(k4, (m, 1), jnp.float32, 2.0, 5.0)

    unscaled_ref = reference_gmm(
        lhs, rhs, gs, rhs_bias=rhs_bias, partial_sum=partial_sum
    ).astype(jnp.float32)
    scale_cases = (
        ("scalar", jnp.array([[3.5]], dtype=jnp.float32)),
        ("row", row_scale),
        ("row_1d", row_scale[:, 0]),
    )
    for scale_kind, out_scale in scale_cases:
      with self.subTest(scale_kind=scale_kind):
        actual = gmm_v2.gmm_v2(
            lhs,
            rhs,
            gs,
            rhs_bias=rhs_bias,
            partial_sum=partial_sum,
            out_scale=out_scale,
            preferred_element_type=jnp.dtype(jnp.bfloat16),
        ).astype(jnp.float32)
        expected = reference_gmm(
            lhs,
            rhs,
            gs,
            rhs_bias=rhs_bias,
            partial_sum=partial_sum,
            lhs_scale=out_scale,
        ).astype(jnp.float32)
        rel_l2 = float(
            jnp.linalg.norm(actual - expected)
            / (jnp.linalg.norm(expected) + 1e-8)
        )
        self.assertLess(rel_l2, 2e-2)
        unscaled_diff = float(
            jnp.linalg.norm(actual - unscaled_ref)
            / (jnp.linalg.norm(expected) + 1e-8)
        )
        self.assertGreater(unscaled_diff, 0.5)

    with self.subTest(fuse_act="silu"):
      rhs_act = (
          jax.random.normal(k5, (num_groups, k, 2 * n), jnp.bfloat16) * 0.25
      )
      rhs_bias_act = (
          jax.random.normal(k6, (num_groups, 1, 2 * n), jnp.bfloat16) * 0.5
      )
      actual_act = gmm_v2.gmm_v2(
          lhs,
          rhs_act,
          gs,
          rhs_bias=rhs_bias_act,
          fuse_act="silu",
          out_scale=row_scale,
          preferred_element_type=jnp.dtype(jnp.bfloat16),
      ).astype(jnp.float32)
      gate_ref = reference_gmm(
          lhs,
          rhs_act[:, :, :n],
          gs,
          rhs_bias=rhs_bias_act[:, :, :n],
          lhs_scale=row_scale,
      ).astype(jnp.float32)
      up_ref = reference_gmm(
          lhs,
          rhs_act[:, :, n:],
          gs,
          rhs_bias=rhs_bias_act[:, :, n:],
          lhs_scale=row_scale,
      ).astype(jnp.float32)
      expected_act = jax.nn.silu(gate_ref) * up_ref
      rel_l2 = float(
          jnp.linalg.norm(actual_act - expected_act)
          / (jnp.linalg.norm(expected_act) + 1e-8)
      )
      self.assertLess(rel_l2, 2e-2)

    with config.disable_multi_core_mode(True):
      for label, opt_scale in (("none", None), ("row", row_scale)):
        with self.subTest(disable_multi_core_scale=label):
          actual_sc = gmm_v2.gmm_v2(
              lhs,
              rhs,
              gs,
              rhs_bias=rhs_bias,
              out_scale=opt_scale,
              preferred_element_type=jnp.dtype(jnp.bfloat16),
          ).astype(jnp.float32)
          expected_sc = reference_gmm(
              lhs, rhs, gs, rhs_bias=rhs_bias, lhs_scale=opt_scale
          ).astype(jnp.float32)
          rel_l2 = float(
              jnp.linalg.norm(actual_sc - expected_sc)
              / (jnp.linalg.norm(expected_sc) + 1e-8)
          )
          self.assertLess(rel_l2, 2e-2)

    with self.subTest(n_tiling="multi_n"):
      tiles_n = gmm_v2.TileSizes(
          tile_m=128, tile_k=256, tile_n=256, bucket_base=128
      )
      rhs_n = (
          jax.random.normal(
              jax.random.key(60), (num_groups, k, 512), jnp.bfloat16
          )
          * 0.5
      )
      actual_n = gmm_v2.gmm_v2(
          lhs,
          rhs_n,
          gs,
          tile_info=tiles_n,
          out_scale=row_scale,
          preferred_element_type=jnp.dtype(jnp.bfloat16),
      ).astype(jnp.float32)
      expected_n = reference_gmm(lhs, rhs_n, gs, lhs_scale=row_scale).astype(
          jnp.float32
      )
      self.assertTrue(bool(jnp.all(jnp.isfinite(actual_n))))
      rel_l2 = float(
          jnp.linalg.norm(actual_n - expected_n)
          / (jnp.linalg.norm(expected_n) + 1e-8)
      )
      self.assertLess(rel_l2, 2e-2)

    with self.subTest(m_tiling="multi_bucket"):
      tiles_mb = gmm_v2.TileSizes(
          tile_m=256, tile_k=256, tile_n=256, bucket_base=128
      )
      m_mb = 506
      k_lhs_mb, k_scale_mb = jax.random.split(jax.random.key(62), 2)
      lhs_mb = jax.random.normal(k_lhs_mb, (m_mb, k), jnp.bfloat16) * 0.5
      group_sizes_mb = jnp.array([29, 0, 187, 290], dtype=jnp.int32)
      row_scale_mb = jax.random.uniform(
          k_scale_mb, (m_mb, 1), jnp.float32, 2.0, 5.0
      )
      actual_mb = gmm_v2.gmm_v2(
          lhs_mb,
          rhs,
          group_sizes_mb,
          tile_info=tiles_mb,
          out_scale=row_scale_mb,
          preferred_element_type=jnp.dtype(jnp.bfloat16),
      ).astype(jnp.float32)
      expected_mb = reference_gmm(
          lhs_mb, rhs, group_sizes_mb, lhs_scale=row_scale_mb
      ).astype(jnp.float32)
      self.assertTrue(bool(jnp.all(jnp.isfinite(actual_mb))))
      rel_l2 = float(
          jnp.linalg.norm(actual_mb - expected_mb)
          / (jnp.linalg.norm(expected_mb) + 1e-8)
      )
      self.assertLess(rel_l2, 2e-2)

  @parameterized.product(
      scale_kind=["scalar", "row", "row_1d"],
      lhs_quant_dtype=[jnp.float8_e4m3fn, jnp.float8_e5m2],
      acc_dtype=[jnp.float32, None],
  )
  def test_out_scale_online_quant_and_combined_lhs_scale(
      self, scale_kind, lhs_quant_dtype, acc_dtype
  ):
    if test_utils.get_tpu_version() < 7:
      self.skipTest("FP8 out_scale test expects TPUv7+")
    m, k, n, num_groups = 128, 512, 256, 4
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(61), 5)
    lhs = (jax.random.normal(k0, (m, k), jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    rhs_f = jax.random.uniform(k1, (num_groups, k, n), jnp.float32, -0.5, 0.5)
    rhs_q, rhs_scale_q = util.quantize_tensor(
        rhs_f,
        # `util.quantize_tensor` accepts float8 dtype classes at runtime.
        jnp.float8_e4m3fn,  # pyrefly: ignore[bad-argument-type]
        axis=1,
        block_size=k,
    )
    rhs_scale = jnp.expand_dims(rhs_scale_q, axis=2)
    # Use a large scale so external quantization scaling would clip heavily.
    if scale_kind == "scalar":
      out_scale = jnp.array([[20.3]], dtype=jnp.float32)
      scale_bc = out_scale
    elif scale_kind == "row":
      out_scale = jax.random.uniform(k2, (m, 1), jnp.float32, 0.5, 25.0)
      scale_bc = out_scale
    else:
      out_scale = jax.random.uniform(k2, (m,), jnp.float32, 0.5, 25.0)
      scale_bc = out_scale[:, None]
    rhs_bias = jax.random.normal(k3, (num_groups, 1, n), jnp.bfloat16) * 0.5
    partial_sum = jax.random.normal(k4, (m, n), jnp.bfloat16) * 0.5
    gs = jnp.array([32, 0, 48, 48], dtype=jnp.int32)
    q_dtype = jnp.dtype(lhs_quant_dtype)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=256, bucket_base=128
    )
    bias_rows = jnp.repeat(
        rhs_bias[:, 0, :].astype(jnp.float32), gs, axis=0, total_repeat_length=m
    )

    resolved_acc_dtype = None if acc_dtype is None else jnp.dtype(acc_dtype)
    if resolved_acc_dtype is None:
      cfgs = gmm_v2.make_gmm_configs(
          lhs,
          rhs_q,
          rhs_scale,
          rhs_bias,
          partial_sum,
          gs,
          jnp.array([0], dtype=jnp.int32),
          tile_info=tiles,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
          out_dtype=jnp.dtype(jnp.bfloat16),
          acc_dtype=None,
          maybe_quantize_lhs=True,
          lhs_quant_dtype=q_dtype,
          out_scale=out_scale,
          zero_initialize=True,
      )
      self.assertEqual(cfgs.acc_dtype, jnp.dtype(jnp.bfloat16))
    tol = 3e-2 if resolved_acc_dtype is None else 2e-2

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        partial_sum=partial_sum,
        tile_info=tiles,
        acc_dtype=resolved_acc_dtype,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        out_scale=out_scale,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)
    unscaled = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        tile_info=tiles,
        acc_dtype=jnp.dtype(jnp.float32),
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        preferred_element_type=jnp.dtype(jnp.float32),
    )
    expected = (
        (unscaled * scale_bc + bias_rows + partial_sum.astype(jnp.float32))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    rel_l2 = float(
        jnp.linalg.norm(actual - expected) / (jnp.linalg.norm(expected) + 1e-8)
    )
    self.assertLess(rel_l2, tol)

    # Combine external `lhs_scale` quantization with `out_scale` simultaneously.
    dtype_max = float(jnp.finfo(q_dtype).max)
    ext_lhs_scale = (
        jnp.max(jnp.abs(lhs.astype(jnp.float32)), axis=1, keepdims=True)
        / dtype_max
    )
    actual_both = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        lhs_scale=ext_lhs_scale,
        partial_sum=partial_sum,
        tile_info=tiles,
        acc_dtype=resolved_acc_dtype,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        out_scale=out_scale,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)
    ext_unscaled = gmm_v2.gmm_v2(
        lhs,
        rhs_q,
        gs,
        rhs_scale=rhs_scale,
        lhs_scale=ext_lhs_scale,
        tile_info=tiles,
        acc_dtype=resolved_acc_dtype,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        preferred_element_type=jnp.dtype(jnp.float32),
    )
    expected_both = (
        (ext_unscaled * scale_bc + bias_rows + partial_sum.astype(jnp.float32))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    rel_l2_both = float(
        jnp.linalg.norm(actual_both - expected_both)
        / (jnp.linalg.norm(expected_both) + 1e-8)
    )
    self.assertLess(rel_l2_both, tol)

  @parameterized.product(
      scale_kind=["scalar", "row"],
      transpose_rhs=[False, True],
      lhs_quant_dtype=[None, jnp.float8_e5m2, jnp.float8_e4m3fn],
  )
  def test_out_scale_with_rhs_contract_scale(
      self, scale_kind, transpose_rhs, lhs_quant_dtype
  ):
    if test_utils.get_tpu_version() < 7:
      self.skipTest("FP8 out_scale test expects TPUv7+")
    local_groups = 4
    group_offset = jnp.array([2], dtype=jnp.int32)
    m, k, n = 256, 512, 256
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(67), 5)
    lhs = (jax.random.normal(k0, (m, k), jnp.float32) * 0.25).astype(
        jnp.bfloat16
    )
    rhs_q = (
        jax.random.normal(k1, (local_groups, n, k), jnp.float32) * 0.5
    ).astype(jnp.float8_e4m3fn)
    rhs_in = rhs_q if transpose_rhs else rhs_q.swapaxes(1, 2)
    c_scale = jnp.exp(
        jnp.clip(
            1.5 * jax.random.normal(k2, (local_groups, 1, k)), -2.5, 2.5
        )
    ).astype(jnp.float32)
    if scale_kind == "scalar":
      out_scale = jnp.array([[7.5]], dtype=jnp.float32)
    else:
      out_scale = jax.random.uniform(k3, (m, 1), jnp.float32, 0.25, 10.0)
    partial_sum = (jax.random.normal(k4, (m, n), jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    gs = jnp.array([32, 16, 40, 0, 56, 48, 32, 32], dtype=jnp.int32)
    tiles = gmm_v2.TileSizes(
        tile_m=128, tile_k=256, tile_n=256, bucket_base=128
    )
    q_dtype = None if lhs_quant_dtype is None else jnp.dtype(lhs_quant_dtype)

    actual = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        gs,
        group_offset=group_offset,
        partial_sum=partial_sum,
        tile_info=tiles,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        transpose_rhs=transpose_rhs,
        out_scale=out_scale,
        rhs_contract_scale=c_scale,
        preferred_element_type=jnp.dtype(jnp.bfloat16),
    ).astype(jnp.float32)
    expected = reference_gmm(
        lhs,
        rhs_q.swapaxes(1, 2),
        gs,
        partial_sum=partial_sum,
        group_offset=group_offset,
        lhs_scale=out_scale,
        rhs_contract_scale=c_scale,
    ).astype(jnp.float32)
    unscaled = gmm_v2.gmm_v2(
        lhs,
        rhs_in,
        gs,
        group_offset=group_offset,
        tile_info=tiles,
        maybe_quantize_lhs=True,
        lhs_quant_dtype=q_dtype,
        transpose_rhs=transpose_rhs,
        rhs_contract_scale=c_scale,
        preferred_element_type=jnp.dtype(jnp.float32),
    )

    local_start = int(jnp.sum(gs[:2]))
    local_end = int(jnp.sum(gs[: 2 + local_groups]))
    np.testing.assert_array_equal(actual[:local_start], 0.0)
    np.testing.assert_array_equal(actual[local_end:], 0.0)
    loc_act = actual[local_start:local_end]
    loc_exp = expected[local_start:local_end]
    ref_tol = 2e-2 if q_dtype is None else 1.5e-1
    self.assertLess(
        float(jnp.linalg.norm(loc_act - loc_exp) / jnp.linalg.norm(loc_exp)),
        ref_tol,
    )
    loc_scale = (
        out_scale
        if scale_kind == "scalar"
        else out_scale[local_start:local_end]
    )
    loc_ref_scaled = (
        unscaled[local_start:local_end] * loc_scale
        + partial_sum[local_start:local_end].astype(jnp.float32)
    )
    self.assertLess(
        float(
            jnp.linalg.norm(loc_act - loc_ref_scaled)
            / jnp.linalg.norm(loc_ref_scaled)
        ),
        2e-2,
    )


if __name__ == "__main__":
  absltest.main()
