# Copyright 2026 Ant Group. All Rights Reserved.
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
"""Saved-state backward fusion and staged fallback comparisons."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tokamax._src.ops.kda import api
from tokamax._src.ops.kda import pallas_mosaic_tpu as mosaic
from tokamax._src.ops.kda import pallas_mosaic_tpu_bwd_optimized as kernels
from tokamax._src.ops.kda import pallas_mosaic_tpu_bwd_kernel as staged_kernels
from tokamax._src.ops.kda import pallas_mosaic_tpu_fwd_fused_test as forward_tests

interpret_on_cpu = forward_tests.interpret_on_cpu


def test_absent_state_has_no_capacity_sized_zero_buffer():
  q = jnp.zeros((2, 2, 64, 128), jnp.bfloat16)
  matrix = jnp.zeros((2, 2, 64, 64), q.dtype)
  h = jnp.zeros((2, 2, 1, 128, 128), q.dtype)

  def run(q, matrix, h):
    return kernels._fused_dhu_wy_intra_cumsum_pallas_jit(
        q,
        q,
        q,
        q,
        q,
        q,
        q,
        q,
        q[..., 0],
        matrix,
        h,
        q,
        q,
        matrix,
        None,
        128**-0.5,
        segment_ids=jnp.ones((2, 64), jnp.int32),
        max_num_segments=8192,
        return_dh0=False,
    )

  traced = jax.make_jaxpr(run)(q, matrix, h)
  text = str(traced)
  assert "2,2,8192,128,128" not in text
  assert jax.eval_shape(run, q, matrix, h)[-1] is None


@pytest.mark.parametrize("fuse_backward", [False, True])
@pytest.mark.parametrize("rematerialize", [False, True])
@pytest.mark.parametrize("lower_bound", [None, -1.0])
@pytest.mark.parametrize("output_final_state", [False, True])
def test_packed_padding_and_empty_state_gradients(
    fuse_backward, rematerialize, lower_bound, output_final_state
):
  args, kwargs = forward_tests._inputs(jnp.float32, True)
  kwargs.update(lower_bound=lower_bound, output_final_state=output_final_state)
  if lower_bound is None:
    # Upstream requires bounded raw gates. Exercise the supported preactivated
    # log-gate contract here; keep bounded raw gate/parameter gradients below.
    args = (*args[:3], -jax.nn.softplus(args[3]), *args[4:6], None, None)
    kwargs["use_gate_in_kernel"] = False
  op = mosaic.PallasMosaicTpuKimiDeltaAttention(
      config=mosaic.Config(
          fuse_forward=True,
          fuse_backward=fuse_backward,
          rematerialize_for_backward=rematerialize,
      )
  )
  results = []
  for implementation in (
      op,
      functools.partial(api.kimi_delta_attention, implementation="xla"),
  ):
    output, pullback = jax.vjp(
        functools.partial(forward_tests._call, implementation, kwargs), *args
    )
    results.append(
        pullback(jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, output))
    )
  forward_tests._assert_close(
      results[0], results[1], tolerance=0.002, bf16_internal=True
  )
  for gradient in results[0][:5]:
    np.testing.assert_array_equal(np.asarray(gradient[:, :, 96:]), 0)
  np.testing.assert_allclose(
      np.asarray(results[0][5][:, 2]), 0.1 if output_final_state else 0
  )


@pytest.mark.parametrize("fuse_backward", [False, True])
def test_unbounded_raw_gate_is_rejected(fuse_backward):
  args, kwargs = forward_tests._inputs(jnp.float32, True)
  kwargs["lower_bound"] = None
  op = mosaic.PallasMosaicTpuKimiDeltaAttention(
      config=mosaic.Config(fuse_forward=True, fuse_backward=fuse_backward)
  )
  with pytest.raises(NotImplementedError, match="requires `lower_bound`"):
    forward_tests._call(op, kwargs, *args)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("fuse_forward", [False, True])
@pytest.mark.parametrize("has_initial_state", [False, True])
def test_saved_state_backward(dtype, packed, fuse_forward, has_initial_state):
  args, kwargs = forward_tests._inputs(dtype, packed)
  # Cover pre-activated gates separately from the raw-gate regression above.
  args = (*args[:3], -jnp.ones_like(args[3]) * 0.01, *args[4:6], None, None)
  kwargs.update(use_gate_in_kernel=False, lower_bound=None)
  if not has_initial_state:
    if packed:
      kwargs["max_num_segments"] = args[5].shape[1]
    args = (*args[:5], None, *args[6:])
  results = []
  for fuse_backward in (False, True):
    op = mosaic.PallasMosaicTpuKimiDeltaAttention(
        config=mosaic.Config(
            fuse_forward=fuse_forward, fuse_backward=fuse_backward
        ),
    )
    call = functools.partial(forward_tests._call, op, kwargs)
    output, pullback = jax.vjp(call, *args)
    grads = pullback(jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, output))
    results.append((output, grads))
  forward_tests._assert_close(results[1][0], results[0][0], tolerance=1e-5)
  for actual, expected in zip(
      results[1][1][:6], results[0][1][:6], strict=True
  ):
    forward_tests._assert_close(
        actual,
        expected,
        tolerance=0.002 if dtype == jnp.bfloat16 else 1e-5,
        bf16_internal=True,
    )


@pytest.mark.parametrize("rematerialize", [False, True])
def test_backward_gate_gradients_against_autodiff(rematerialize):
  args, kwargs = forward_tests._inputs(jnp.bfloat16, True)
  args = (*args[:5], args[5][:, :1], *args[6:])
  kwargs["segment_ids"] = None
  gradients = []
  for implementation in ("staged", "fused", "xla"):
    op = (
        functools.partial(api.kimi_delta_attention, implementation="xla")
        if implementation == "xla"
        else mosaic.PallasMosaicTpuKimiDeltaAttention(
            config=mosaic.Config(
                fuse_forward=True,
                fuse_backward=implementation == "fused",
                rematerialize_for_backward=rematerialize,
            )
        )
    )
    output, pullback = jax.vjp(
        functools.partial(forward_tests._call, op, kwargs), *args
    )
    gradients.append(
        pullback(jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, output))
    )
  forward_tests._assert_close(
      gradients[1], gradients[0], tolerance=0.002, bf16_internal=True
  )
  forward_tests._assert_close(gradients[1][3], gradients[2][3], tolerance=0.05)
  forward_tests._assert_close(
      gradients[1][6:], gradients[2][6:], tolerance=0.05
  )


def test_rematerialization_keeps_staged_path(monkeypatch):
  args, kwargs = forward_tests._inputs(jnp.float32, False)

  def unexpected_fusion(*args, **kwargs):
    raise AssertionError("State-rematerialization must retain its staged path")

  monkeypatch.setattr(
      kernels, "_saved_state_backward_kernel", unexpected_fusion
  )
  op = mosaic.PallasMosaicTpuKimiDeltaAttention(
      config=mosaic.Config(
          fuse_forward=True, fuse_backward=True, rematerialize_for_backward=True
      ),
  )
  output, pullback = jax.vjp(
      functools.partial(forward_tests._call, op, kwargs), *args
  )
  grads = pullback(jax.tree.map(jnp.ones_like, output))
  forward_tests._assert_close(grads, grads, tolerance=0.0)


def test_backward_config_is_forwarded_to_vjp():
  config = mosaic.Config(fuse_forward=True, fuse_backward=False)
  attention = mosaic.PallasMosaicTpuKimiDeltaAttention(config=config)
  assert attention.vjp.config == config


@pytest.mark.parametrize("key_dim,value_dim", [(128, 256), (256, 128)])
def test_multiple_heads_batches_without_state(key_dim, value_dim):
  keys = jax.random.split(jax.random.key(91), 3)
  q = (jax.random.normal(keys[0], (2, 2, 64, key_dim)) * 0.05).astype(
      jnp.bfloat16
  )
  k = (jax.random.normal(keys[1], q.shape) * 0.05).astype(q.dtype)
  v = jax.random.normal(keys[2], (2, 2, 64, value_dim)).astype(q.dtype)
  inputs = (
      q,
      k,
      v,
      jnp.full_like(q, -0.01),
      jnp.full(q.shape[:-1], 0.5, q.dtype),
  )
  results = []
  for fuse in (False, True):
    op = mosaic.PallasMosaicTpuKimiDeltaAttention(
        config=mosaic.Config(fuse_forward=True, fuse_backward=fuse)
    )
    output, pullback = jax.vjp(op, *inputs)
    results.append(pullback(jax.tree.map(jnp.ones_like, output)))
  forward_tests._assert_close(
      results[1], results[0], tolerance=0.002, bf16_internal=True
  )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_local_backward_clears_unwritten_chunks(dtype):
  args, kwargs = forward_tests._inputs(dtype, True, heads=2)
  # This fault-injection test consumes the underlying aligned kernel tape.
  op = mosaic.PallasMosaicTpuKimiDeltaAttention(
      config=mosaic.Config(canonicalize_packed_inputs=False)
  )
  _, r = forward_tests._call(op, dict(kwargs, return_residuals=True), *args)
  live_chunks = r.aligned_segment_ids[:, ::64] != 0
  h = jnp.where(live_chunks[None, :, :, None, None], r.h, jnp.nan)
  do = jnp.where(
      (r.aligned_segment_ids != 0)[None, :, :, None], jnp.ones_like(r.v), 0
  )
  dAqk, dv0 = staged_kernels.chunk_kda_bwd_dAv_kernel(
      q=r.q, k=r.k, v=r.v_new, do=do, A=r.aqk, scale=128**-0.5, chunk_size=64
  )
  grads = staged_kernels._fused_dhu_wy_intra_cumsum_pallas_jit(
      q=r.q,
      k=r.k,
      v=r.v,
      v_new=r.v_new,
      qg=None,
      kg=None,
      w=None,
      g=r.g_cumsum,
      beta=r.beta,
      A=r.akk,
      h=h,
      do=do,
      dv0=dv0,
      dAqk=dAqk,
      dht=None,
      scale=128**-0.5,
      segment_ids=r.aligned_segment_ids,
      return_dh0=False,
      max_num_segments=3,
  )
  live = jnp.repeat(live_chunks, 64, axis=1)[None]
  for grad in grads[:5]:
    values = np.asarray(grad)
    assert np.isfinite(values).all()
    mask = live[..., None] if grad.ndim == 4 else live
    np.testing.assert_array_equal(np.asarray(jnp.where(mask, 0, grad)), 0)

def test_compact_tiling_reserves_aligned_segment_ids(monkeypatch):
  from tokamax._src.ops.kda import compact_backward as kernel

  # 2 batches x 9 chunks x 64 tokens pad to 2 x 16 x 128 int32s.
  monkeypatch.setattr(
      kernel, "_bwd_mega_scratch_shapes", lambda **kw: (kw["CHUNK_BATCH"], {})
  )
  monkeypatch.setattr(kernel, "_bwd_mega_vmem_bytes", lambda cb, _: cb * 2000)
  kwargs = dict(
      H=8, K=128, V=128, NT=9, BT=64, dtypes={}, chunk_batch=3,
      mini_batch=8, vmem_limit_bytes=24 * 1024,
  )
  assert kernel._select_bwd_mega_tiling(B=1, **kwargs) == (8, 3)
  assert kernel._select_bwd_mega_tiling(B=2, **kwargs) == (8, 1)


@pytest.mark.parametrize("labels", [(1, 1, 1), (1, 2, 2)])
def test_wy_terminal_gate_ignores_trailing_padding(labels):
  from tokamax._src.ops.kda.compact_backward_math import compute_wy_backward

  def run(pad):
    ids = jnp.array([labels + (0,) * pad], jnp.int32)
    t = ids.shape[1]
    x = jnp.broadcast_to((ids > 0)[..., None], (1, t, 4)).astype(jnp.float32)
    h = jnp.ones((1, 4, 4), jnp.float32)
    g = jnp.where(ids[..., None] > 0, -jnp.cumsum(x, axis=1), -200.0)
    result = compute_wy_backward(
        x, x, x, x, h, h, x, x, g, x[..., 0], jnp.eye(t)[None],
        0.5, None, segment_ids=ids,
    )
    return tuple(a[:, :3] for a in result[:5])

  for actual, expected in zip(run(2), run(0), strict=True):
    assert jnp.isfinite(actual).all()
    assert jnp.array_equal(actual, expected)


@pytest.mark.parametrize("layout", ["short", "inplace", "permuted"])
def test_backward_dispatch_respects_forward_tape(layout):
  # Configure forward and VJP independently to exercise the residual ABI.
  args, _ = forward_tests._inputs(jnp.float32, False)
  xs = args[:5]
  ids = jnp.array([[1] * 17 + [2] * 79 + [0] * 32], jnp.int32)
  options = dict(
      scale=128**-0.5, initial_state=None, output_final_state=False,
      use_qk_l2norm=False, use_gate_in_kernel=False, per_channel_gate=True,
      chunk_size=64, segment_ids=None if layout == "short" else ids,
      max_num_segments=None if layout == "short" else 2, lower_bound=None,
      a_log=None, delta_time_bias=None, context_parallel_metadata=None,
      return_residuals=True,
  )
  op = mosaic.PallasMosaicTpuKimiDeltaAttention()
  if layout == "permuted":
    order = jnp.roll(jnp.arange(128)[None], 23, axis=1)
    options["_packing_order"] = jnp.stack([order, jnp.argsort(order, axis=1)])
  out, tape = op._fwd(*xs, config=mosaic.Config(), **options)
  if layout == "inplace":
    assert tape.cu_seqlens is None and tape.segment_ids is not None
  if layout == "permuted":
    assert tape.token_unpermute is not None and tape.cu_seqlens is not None
  dout = jax.random.normal(jax.random.key(42), out[0].shape)
  if layout == "short":
    # A 128-token padded tape with only 65 public cotangents.
    dout = dout[:, :, :65]
    xs = tuple(x[:, :, :65] for x in xs)
  results = []
  for fuse in (False, True):
    cfg = mosaic.Config(
        fuse_backward=fuse, packed_backward=fuse, packed_gradients=fuse
    )
    grads, _ = op.vjp._fwd(tape, out, (dout, None), *xs, config=cfg, **options)
    results.append(grads)
    for name, x in zip(("query", "key", "value", "gate", "beta"), xs):
      assert grads[name].shape == x.shape
  forward_tests._assert_close(results[1], results[0], tolerance=1e-5)
