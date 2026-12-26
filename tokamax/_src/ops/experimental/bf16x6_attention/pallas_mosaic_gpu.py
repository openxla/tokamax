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
"""Hopper SM90 Pallas Mosaic GPU kernels for BF16x6 dense FP32 attention."""

# Dimensions.
#   H_flat  flattened batch * head extent
#   Q_pad   padded query sequence length (multiple of groups * D)
#   K_pad   padded key/value sequence length (multiple of groups * D)
#   D       head dimension (64)
#   ROWS    packed tile rows across three BF16 limbs (3 * D = 192)

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import mosaic_gpu as gpu

from tokamax._src.ops.experimental.bf16x6_attention.policy import (
  HEAD as D,
)
from tokamax._src.ops.experimental.bf16x6_attention.policy import (
  LIMBS,
  LOG2E,
  Pass,
  batch_size,
  ordered_splits,
  resolve_reduction,
  terms,
)
from tokamax._src.ops.experimental.bf16x6_common import (
  compute_wg_registers,
  issue_wgmma_schedule,
  matmul_bf16_schedule,
  split_bf16_limbs,
  tma_swizzle_transforms,
)

TILE = (D, D)
ROWS = D * LIMBS
PACKET = (ROWS, D)
LAYOUT = tma_swizzle_transforms(D, itemsize=2)


def _split(x, explicit: bool = False):
  return split_bf16_limbs(x, explicit=explicit)


def _pack(x):
  heads, seq_len, _ = x.shape
  return jnp.stack(
    _split(x.reshape(heads, -1, D, D), explicit=True), axis=2
  ).reshape(heads, seq_len * LIMBS, D)


@jax.jit
def pack_qkv(q, k, v):
  return tuple(map(_pack, (q, k, v)))


def _limbs(packet):
  return tuple(packet.at[pl.ds(j * D, D), :] for j in range(LIMBS))


def _issue(acc, a, b, schedule, transposed):
  issue_wgmma_schedule(acc, a, b, schedule, transpose_rhs=transposed)


def _matmul(a, b, schedule, transposed):
  return matmul_bf16_schedule(a, b, TILE, schedule, transpose_rhs=transposed)


def _scores(product, tile_i, scale, valid_keys):
  scores = product * scale
  if valid_keys is None:
    return scores
  # Padded keys must contribute exact zero even if every valid logit is negative.
  cols = gpu.broadcasted_iota(jnp.int32, TILE, 1, layout=gpu.Layout.WGMMA)
  return jnp.where(cols + tile_i * D < valid_keys, scores, -jnp.inf)


def _softmax(scores, row_max, row_sum, conditional):
  new_max = jnp.maximum(row_max, scores.max(axis=1))
  if conditional:
    new_max = jnp.where((row_max - new_max) * LOG2E >= -1.0, row_max, new_max)
  alpha = jnp.exp2((row_max - new_max) * LOG2E)
  probs = jnp.exp2((scores - lax.broadcast_in_dim(new_max, TILE, (0,))) * LOG2E)
  return (
    probs,
    new_max,
    row_sum * alpha + probs.sum(axis=1),
    lax.broadcast_in_dim(alpha, TILE, (0,)),
  )


def _overlap(
  context,
  flow,
  head_i,
  wg_i,
  stationary_a,
  slots,
  groups,
  stages,
  schedule,
  conditional,
  memory_registers,
  scale,
  valid_keys,
):
  packets, ready, free = slots
  steps = flow[0].shape[1] // ROWS
  compute_regs = compute_wg_registers(groups, memory_registers)

  # K and V are consumed one iteration apart and need independent free slots.
  def producer():
    gpu.set_max_registers(memory_registers, action="decrease")

    def load(step_i, wait):
      slot = step_i % stages
      for src, buf, ready_bar, free_bar in zip(
        flow, packets, ready, free, strict=True
      ):
        if wait:
          gpu.barrier_wait(free_bar.at[slot])
        gpu.copy_gmem_to_smem(
          src.at[head_i, pl.ds(step_i * ROWS, ROWS), :],
          buf.at[slot],
          ready_bar.at[slot],
        )

    for step_i in range(stages):
      load(step_i, False)

    @pl.loop(stages, steps)
    def _refill(step_i):
      load(step_i, True)

    for step_i in range(stages):
      for free_bar in free:
        gpu.barrier_wait(free_bar.at[step_i])

  def compute():
    gpu.set_max_registers(compute_regs, action="increase")

    def loop(init):
      acc, row_max, row_sum = init

      def read(which, step_i):
        gpu.barrier_wait(ready[which].at[step_i % stages])
        return _limbs(packets[which].at[step_i % stages])

      def release(which, step_i):
        gpu.barrier_arrive(free[which].at[step_i % stages])

      scores = _matmul(stationary_a, read(0, 0), schedule, True)
      release(0, 0)
      probs, row_max, row_sum, _ = _softmax(
        _scores(scores, 0, scale, valid_keys), row_max, row_sum, conditional
      )

      def step(step_i, carry):
        acc, probs, row_max, row_sum = carry
        next_k = read(0, step_i + 1)
        curr_v = read(1, step_i)

        def pair(qk, pv):
          _issue(qk, stationary_a, next_k, schedule, True)
          _issue(pv, _split(probs), curr_v, schedule, False)
          # Reading an accumulator waits for WGMMA; issue both products first.
          return qk[...], pv[...]

        frag = gpu.ACC(TILE, jnp.float32)
        scores, pv = pl.run_scoped(pair, frag, frag)
        release(0, step_i + 1)
        release(1, step_i)
        new_p, new_max, new_sum, alpha = _softmax(
          _scores(scores, step_i + 1, scale, valid_keys),
          row_max,
          row_sum,
          conditional,
        )
        return (acc + pv) * alpha, new_p, new_max, new_sum

      acc, probs, row_max, row_sum = lax.fori_loop(
        0, steps - 1, step, (acc, probs, row_max, row_sum)
      )
      acc = acc + _matmul(_split(probs), read(1, steps - 1), schedule, False)
      release(1, steps - 1)
      return acc, row_max, row_sum

    context(loop)

  lax.cond(wg_i == groups, producer, compute)


def _attention(
  mode,
  groups,
  stages,
  schedule,
  fixed,
  stream,
  stats,
  *,
  conditional,
  ftz,
  independent,
  memory_registers,
  head_local,
  overlap,
  resident_ctas,
  scale,
  valid_keys,
):
  fwd = mode == Pass.FORWARD
  kv = mode >= Pass.KEY_VALUE
  fused = mode >= Pass.ORDERED
  bulk = mode == Pass.BULK
  heads, packed_owned, _ = fixed[0].shape
  _, packed_streamed, _ = stream[0].shape
  owned_len = packed_owned // LIMBS
  streamed_len = packed_streamed // LIMBS
  if kv or valid_keys == streamed_len:
    valid_keys = None
  if owned_len % (groups * D) or streamed_len // D < stages:
    raise NotImplementedError(
      "Mosaic requires full CTA tiles and at least one tile per stage."
    )
  out_shape = jax.ShapeDtypeStruct((heads, owned_len, D), jnp.float32)
  stat_shape = jax.ShapeDtypeStruct((heads, owned_len), jnp.float32)
  outputs = (
    (out_shape, stat_shape, stat_shape)
    if fwd
    else (out_shape, out_shape)
    if kv
    else (out_shape,)
  )
  if fused:
    if bulk:
      outputs += (out_shape,)
    else:
      splits = ordered_splits(owned_len, groups, heads, streamed_len)
      outputs += (
        jax.ShapeDtypeStruct((heads, splits, streamed_len, D), jnp.float32),
      )
  local_count = len(fixed)
  vectors = 2 if fwd else 0 if kv else 3
  shared = gpu.SMEM((groups, *PACKET), jnp.bfloat16, transforms=LAYOUT)
  row_smem = gpu.SMEM((groups, D), jnp.float32)
  # Two half-width stores let the output buffer fit beside both backward stages.
  width = D // 2 if groups == 2 and stages == 2 and not fwd else D
  out_transforms = tma_swizzle_transforms(D // 2, itemsize=4)
  result = gpu.SMEM((groups, D, width), jnp.float32, transforms=out_transforms)
  matrix_spec = gpu.BlockSpec(
    block_shape=PACKET, index_map=lambda i: (i, 0), transforms=LAYOUT
  )
  vector_spec = gpu.BlockSpec(block_shape=(D,), index_map=lambda i: (i,))
  specs = [matrix_spec] * 2 + [vector_spec] * (3 if kv else 0)
  scratch = [
    (shared,) * (local_count + int(fused)),
    (row_smem,) * vectors,
    result,
    (gpu.Barrier(num_barriers=groups),)
    * (local_count + (3 if mode == Pass.QUERY else 0)),
  ]

  if fwd and overlap:
    scratch.append(
      (
        (gpu.SMEM((stages, *PACKET), jnp.bfloat16, transforms=LAYOUT),) * 2,
        (gpu.Barrier(num_barriers=stages),) * 2,
        (gpu.Barrier(num_arrivals=groups, num_barriers=stages),) * 2,
      )
    )

  def tile(head_i, tile_i, *args):
    if fwd and overlap:
      args, slots = args[:-1], args[-1]
    # Inputs.
    stationary_hbm_refs = args[:local_count]  # [H_flat, owned*3, D] bf16
    flow_hbm_refs = args[local_count : local_count + 2]  # [H_flat, stream*3, D]
    aux_hbm_refs = args[local_count + 2 : local_count + 2 + len(stats)]
    # Outputs.
    dst_hbm_refs = args[-len(outputs) - 4 : -4]
    # Scratch.
    local_smem, row_buf_smem, out_smem, barriers = args[-4:]
    wg_i = lax.axis_index("wg")
    tile_index = tile_i * groups + wg_i
    row_slice = pl.ds(tile_index * D, D)
    stationary_a = _limbs(local_smem[0].at[wg_i])
    if not fwd:
      stationary_b = _limbs(local_smem[1].at[wg_i])

    def write(value, dst_ref, slice_rows, reduce=False):
      for col_offset in range(0, D, width):
        out_smem.at[wg_i][...] = value[:, col_offset : col_offset + width]
        gpu.commit_smem()
        gpu.copy_smem_to_gmem(
          out_smem.at[wg_i],
          dst_ref.at[slice_rows, pl.ds(col_offset, width)],
          reduction_op="add" if reduce else None,
        )
        gpu.wait_smem_to_gmem(0)

    def context(callback):
      for src, target, bar in zip(stationary_hbm_refs, local_smem, barriers):
        gpu.copy_gmem_to_smem(
          src.at[head_i, pl.ds(tile_index * ROWS, ROWS), :],
          target.at[wg_i],
          bar.at[wg_i],
        )
      if mode == Pass.QUERY:
        for src, target, bar in zip(
          aux_hbm_refs, row_buf_smem, barriers[local_count:], strict=True
        ):
          gpu.copy_gmem_to_smem(
            src.at[head_i, row_slice], target.at[wg_i], bar.at[wg_i]
          )
      for bar in barriers:
        gpu.barrier_wait(bar.at[wg_i])
      zero = gpu.layout_cast(jnp.zeros(TILE, jnp.float32), gpu.Layout.WGMMA)
      if fwd:
        row_max, row_sum = (
          gpu.layout_cast(
            jnp.full((D,), init_val, jnp.float32),
            gpu.Layout.WGMMA.reduce(1),
          )
          for init_val in (-jnp.inf, 0.0)
        )
        acc, row_max, row_sum = callback((zero, row_max, row_sum))
        recip = 1.0 / row_sum
        acc = acc * lax.broadcast_in_dim(recip, TILE, (0,))
        for target, val, dst_ref in zip(
          row_buf_smem, (row_max, recip), dst_hbm_refs[1:], strict=True
        ):
          target.at[wg_i][...] = val
          gpu.commit_smem()
          gpu.copy_smem_to_gmem(target.at[wg_i], dst_ref.at[head_i, row_slice])
        values = (acc,)
      elif kv:
        dk, dv = callback((zero, zero))
        values = (dk * scale, dv)
      else:
        vec = tuple(
          gpu.load(x.at[wg_i], layout=gpu.Layout.WGMMA.reduce(1))
          for x in row_buf_smem
        )
        dq, *_ = callback((zero, *vec))
        values = (dq * scale,)
      for value, dst_ref in zip(values, dst_hbm_refs):
        write(value, dst_ref.at[head_i], row_slice)

    def step(indices, left_smem, right_smem, *extra):
      carry = extra[-1]
      lhs_x, rhs_y = _limbs(left_smem), _limbs(right_smem)
      scores = _scores(
        _matmul(stationary_a, lhs_x, schedule, True),
        indices[0],
        scale,
        valid_keys,
      )

      def broadcast(vec):
        return lax.broadcast_in_dim(vec, TILE, (1 if kv else 0,))

      if fwd:
        acc, row_max, row_sum = carry
        if independent:
          gpu.barrier_arrive(extra[0])
        probs, new_max, new_sum, alpha = _softmax(
          scores, row_max, row_sum, conditional
        )
        acc = acc * alpha + _matmul(_split(probs), rhs_y, schedule, False)
        if independent:
          gpu.barrier_arrive(extra[1])
        return acc, new_max, new_sum
      if kv:
        row_max, inv, delta = (
          gpu.load(r, layout=gpu.Layout.WGMMA.reduce(0)) for r in extra[:-1]
        )
      else:
        _, row_max, inv, delta = carry
      probs = jnp.exp2((scores - broadcast(row_max)) * LOG2E) * broadcast(inv)
      if kv:
        dv = carry[1] + _matmul(_split(probs), rhs_y, schedule, False)
      ds = probs * (
        _matmul(stationary_b, rhs_y, schedule, True) - broadcast(delta)
      )
      parts = _split(ds)
      acc = carry[0] + _matmul(parts, lhs_x, schedule, False)
      if fused:
        # Reuse the dS limbs through a transposed shared-memory view for dQ.
        staged = _limbs(local_smem[-1].at[wg_i])
        for target, part in zip(staged, parts, strict=True):
          target[...] = part
        gpu.commit_smem()
        transposed = tuple(t.transpose((1, 0)) for t in staged)
        dq = _matmul(transposed, stationary_a, schedule, False)
        dst_ref = (
          dst_hbm_refs[2].at[head_i]
          if bulk
          else dst_hbm_refs[2].at[head_i, tile_index]
        )
        write(dq * scale, dst_ref, pl.ds(indices[0] * D, D), bulk)
      return (acc, dv) if kv else (acc, row_max, inv, delta)

    if fwd and overlap:
      _overlap(
        context,
        flow_hbm_refs,
        head_i,
        wg_i,
        stationary_a,
        slots,
        groups,
        stages,
        schedule,
        conditional,
        memory_registers,
        scale,
        valid_keys,
      )
      return
    pipeline = gpu.emit_pipeline_warp_specialized(
      step,
      grid=(streamed_len // D,),
      max_concurrent_steps=stages,
      num_compute_wgs=groups,
      memory_registers=memory_registers,
      manual_consumed_barriers=fwd and independent,
      wg_axis="wg",
      compute_context=context,
      in_specs=specs,
    )
    sources = flow_hbm_refs + aux_hbm_refs if kv else flow_hbm_refs
    pipeline(*(src.at[head_i, ...] for src in sources))

  grid = (heads, owned_len // (groups * D))
  names = ("head", "tile")
  if head_local:
    grid, names = grid[::-1], names[::-1]
  if resident_ctas is None:

    def kernel(*args):
      tile(lax.axis_index("head"), lax.axis_index("tile"), *args)

    mesh = {"grid": grid, "grid_names": names}
  else:

    def kernel(*args):
      @gpu.nd_loop(grid, collective_axes="worker")
      def _jobs(info):
        indices = info.index
        tile(*(indices[::-1] if head_local else indices), *args)

    mesh = {
      "grid": (min(resident_ctas, heads * (owned_len // (groups * D))),),
      "grid_names": ("worker",),
    }
  mesh.update(num_threads=groups + 1, thread_name="wg")
  params = gpu.CompilerParams(approx_math=ftz if fwd else True)
  inputs = (*fixed, *stream, *stats)
  if bulk:

    def stateful(refs):
      operands, results = refs

      def _body():
        pl.run_scoped(
          lambda *scratch_refs: kernel(*operands, *results, *scratch_refs),
          *scratch,
          collective_axes="wg",
        )

      pl.kernel(_body, mesh=gpu.Mesh(**mesh), compiler_params=params)()

    blank = jnp.zeros(out_shape.shape, out_shape.dtype)
    return pl.run_state(stateful)((inputs, (blank, blank, blank)))[1]
  return gpu.kernel(
    kernel,
    out_type=outputs,
    scratch_types=scratch,
    compiler_params=params,
    **mesh,
  )(*inputs)


def make_passes(
  *, scale, valid_keys, config, deterministic=None, head_batch=None
):
  """Constructs forward and backward Mosaic GPU pass callables for config."""
  reduction = resolve_reduction(deterministic, head_batch, config.rounds)
  schedule = terms(config.rounds)

  def run(mode, *, fixed, stream, stats):
    plan = (
      config.forward,
      config.query,
      config.key_value,
      config.fused,
      config.fused,
    )[mode]
    return _attention(
      mode,
      plan.groups,
      plan.stages,
      schedule,
      fixed,
      stream,
      stats,
      ftz=config.ftz,
      conditional=config.conditional,
      independent=config.independent,
      memory_registers=plan.memory_registers,
      head_local=plan.head_local,
      overlap=config.overlap,
      resident_ctas=plan.resident_ctas,
      scale=scale,
      valid_keys=valid_keys,
    )

  def forward(q, k, v):
    q, k, v = pack_qkv(q, k, v)
    out, row_max, row_inv = run(
      Pass.FORWARD, fixed=(q,), stream=(k, v), stats=()
    )
    return out, (q, k, v, row_max, row_inv)

  def backward(out, ctx, grad):
    q, k, v, row_max, row_inv = ctx
    delta = (out * grad).sum(axis=-1)
    g = _pack(grad)
    stats = (row_max, row_inv, delta)
    if reduction != "split":

      def fused(xs):
        q_b, k_b, v_b, g_b, *stats_b = xs
        dk, dv, parts = run(
          Pass.BULK if reduction == "bulk" else Pass.ORDERED,
          fixed=(k_b, v_b),
          stream=(q_b, g_b),
          stats=tuple(stats_b),
        )
        if reduction == "bulk":
          return parts, dk, dv
        # Fixed key-block order makes dQ independent of CTA completion order.
        dq = lax.fori_loop(
          1, parts.shape[1], lambda i, total: total + parts[:, i], parts[:, 0]
        )
        return dq, dk, dv

      xs = (q, k, v, g, *stats)
      heads = q.shape[0]
      batch = batch_size(heads, head_batch)
      if batch == heads:
        return fused(xs)
      end = (heads // batch) * batch
      chunks = tuple(t[:end].reshape(-1, batch, *t.shape[1:]) for t in xs)
      full = tuple(
        t.reshape(end, *out.shape[1:]) for t in lax.map(fused, chunks)
      )
      if end == heads:
        return full
      tail = fused(tuple(t[end:] for t in xs))
      return tuple(
        jnp.concatenate((a, b)) for a, b in zip(full, tail, strict=True)
      )
    (dq,) = run(Pass.QUERY, fixed=(q, g), stream=(k, v), stats=stats)
    dk, dv = run(Pass.KEY_VALUE, fixed=(k, v), stream=(q, g), stats=stats)
    return dq, dk, dv

  return forward, backward
