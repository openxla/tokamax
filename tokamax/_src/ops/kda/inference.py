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
"""Inference-only Kimi Delta Attention forward operator.

The Mosaic op and the batch-first convenience wrapper share this kernel.
Differentiation through the inference entry raises NotImplementedError.
"""

from __future__ import annotations

import functools

import numpy as np

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int
from tokamax._src import jaxtyping
from tokamax._src.ops.kda.utils import canonicalize_packed_segment_ids

from tokamax._src.ops.kda.pallas_mosaic_tpu_inference_kernel import _chunk_kda_fwd_native_segids


@jaxtyping.jaxtyped
def _inference(
    q: Float[Array, "B T H K"],
    k: Float[Array, "B T H K"],
    v: Float[Array, "B T H V"],
    g: Float[Array, "B T H K"],
    beta: Float[Array, "B T H"],
    *,
    segment_ids: Int[Array, "B T"] | Int[Array, "T"],
    a_log: Float[Array, "H"] | None = None,
    delta_time_bias: Float[Array, "H*K"] | None = None,
    scale: float | None = None,
    initial_state: (
        Float[Array, "B N H K V"] | Float[Array, "N H K V"] | None
    ) = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    max_num_segments: int | None = None,
    mini_batch: int | None = None,
) -> tuple[Float[Array, "B T H V"], Float[Array, "B N H K V"] | None]:
  """Run the standalone KDA inference forward kernel.

  Args:
    q: Query tensor ``[B, T, H, K]`` in BF16.
    k: Key tensor ``[B, T, H, K]`` with the same dtype as ``q``.
    v: Value tensor ``[B, T, H, V]`` with the same dtype as ``q``.
    g: Raw gate tensor ``[B, T, H, K]`` when
      ``use_gate_in_kernel=True``; otherwise an activated log-space gate.
    beta: Update coefficient ``[B, T, H]``.
    segment_ids: One-indexed packed-sequence IDs ``[B, T]`` or ``[T]``;
      zero denotes padding. In the standalone entry each positive label must
      occupy one contiguous run per batch row after ignoring padding.
    a_log: Per-head log decay ``[H]``. Required for fused gate activation.
    delta_time_bias: Flattened gate bias ``[H*K]``. Required for fused gate activation.
    scale: Attention scale. Defaults to ``K**-0.5``.
    initial_state: Optional FP32 state ``[B, N, H, K, V]`` or
      ``[N, H, K, V]``.
    output_final_state: Return FP32 final state ``[B, N, H, K, V]``.
    use_qk_l2norm_in_kernel: Must be True. Normalization bounds the
      triangular-solve coefficients.
    use_gate_in_kernel: Must be True so gate decay is bounded in the kernel.
    safe_gate: Must be True.
    lower_bound: Sigmoid-gate lower bound in the safe range ``[-5, 0)``.
    max_num_segments: Static maximum number of packed segments.

  Returns:
    A pair ``(output, final_state)``. Output is ``[B, T, H, V]`` and has
    the input dtype. ``final_state`` is FP32 when requested, otherwise None.

  Raises:
    ValueError: If shapes, dtypes, or static inference options are invalid.
  """
  if any(d <= 0 for d in q.shape) or v.shape[-1] <= 0:
    raise ValueError("tensor dimensions must be positive")
  if q.dtype != jnp.bfloat16:
    raise ValueError(
        f"kimi_delta_attention_inference currently requires BF16, got {q.dtype}"
    )
  if not (q.dtype == k.dtype == v.dtype == g.dtype):
    raise ValueError("q, k, v, and g must have the same dtype")
  if beta.dtype != q.dtype:
    raise ValueError("beta must have the same dtype as q")
  if q.shape[:3] != k.shape[:3] or q.shape != g.shape:
    raise ValueError("q, k, and g must agree on [B, T, H, K]")
  if q.shape[:3] != v.shape[:3] or q.shape[:3] != beta.shape:
    raise ValueError("v and beta must agree with q on [B, T, H]")
  if q.shape[-1] != k.shape[-1]:
    raise ValueError("q and k must have the same key dimension")
  if q.shape[1] % 64:
    raise ValueError("T must be padded to a multiple of 64")
  if segment_ids.ndim == 1:
    # A shared [T] segment map covers every batch element, so broadcast it
    # to the documented [B, T] form. The native kernel already accepts this
    # broadcast semantics for a 1D map; only the shape check rejected it.
    segment_ids = jnp.broadcast_to(
        segment_ids[None, :], (q.shape[0], segment_ids.shape[0])
    )
  if segment_ids.shape != q.shape[:2]:
    raise ValueError(
        f"segment_ids must have shape {q.shape[:2]}, got {segment_ids.shape}"
    )
  if segment_ids.dtype != jnp.int32:
    raise ValueError(f"segment_ids must use int32, got {segment_ids.dtype}")
  if use_gate_in_kernel and (a_log is None or delta_time_bias is None):
    raise ValueError("fused gate activation requires a_log and delta_time_bias")
  if not use_qk_l2norm_in_kernel:
    raise ValueError(
        "standalone inference requires in-kernel Q/K L2 normalization "
        "to bound the triangular solve"
    )
  if not use_gate_in_kernel or not safe_gate:
    raise ValueError("standalone inference requires safe fused gate activation")
  if lower_bound is None or not (-5 <= lower_bound < 0):
    raise ValueError(
        "safe fused gate activation requires lower_bound in [-5, 0)"
    )
  if max_num_segments is None:
    if initial_state is not None:
      max_num_segments = initial_state.shape[-4]
    else:
      raise ValueError(
          "max_num_segments is required when initial_state is None"
      )
  if max_num_segments <= 0:
    raise ValueError("max_num_segments must be positive")
  if a_log.shape != (q.shape[2],) or delta_time_bias.shape != (
      q.shape[2] * q.shape[-1],
  ):
    raise ValueError("gate parameters must match the head and key dimensions")
  if initial_state is not None and initial_state.shape not in (
      (q.shape[0], max_num_segments, q.shape[2], q.shape[-1], v.shape[-1]),
      (max_num_segments, q.shape[2], q.shape[-1], v.shape[-1]),
  ):
    raise ValueError(
        "initial_state shape must match batch, segments, heads, K and V"
    )
  if initial_state is not None and initial_state.dtype != jnp.float32:
    raise ValueError("initial_state must use float32")

  # The native inference kernel clips beta before the Stage 2 solve. Keeping
  # the batch-first tensor here avoids a separate head-first layout module.
  # exp(80) is finite in FP32 and already far beyond the sigmoid saturation
  # point. This preserves valid model values while preventing exp(a_log) from
  # becoming inf before gate activation.
  a_log = jnp.minimum(a_log, jnp.asarray(80.0, dtype=a_log.dtype))

  actual_scale = q.shape[-1] ** -0.5 if scale is None else scale

  def run(xs, ids_i, state_i, capacity):
    q_i, k_i, v_i, g_i, beta_i = xs
    output, final_state, *_ = _chunk_kda_fwd_native_segids(
        q=q_i,
        k=k_i,
        v=v_i,
        g=g_i,
        beta=beta_i,
        segment_ids=ids_i,
        initial_state=state_i,
        output_final_state=output_final_state,
        scale=actual_scale,
        chunk_size=64,
        store_h=False,
        store_v_new=False,
        disable_recompute=False,
        only_fwd=True,
        safe_gate=safe_gate,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=a_log,
        dt_bias=delta_time_bias,
        lower_bound=lower_bound,
        mini_batch=mini_batch,
        N_max=capacity,
        residual_chunk_layout=False,
        batch_first=True,
    )
    return output, final_state

  operands = (q, k, v, g, beta)
  state = initial_state
  if state is not None and state.ndim == 4:
    state = jnp.broadcast_to(state[None], (q.shape[0],) + state.shape)
  return _dispatch_logical_sequences(
      run, operands, segment_ids, state, output_final_state, max_num_segments
  )


def _dispatch_logical_sequences(run, operands, segment_ids, state,
                                output_final_state, max_num_segments):
  """Translate public labels to ordered logical sequences at the API boundary."""
  valid = (segment_ids > 0) & (segment_ids <= max_num_segments)
  ids = jnp.where(valid, segment_ids, 0)
  keys = jnp.where(
      valid,
      ids.astype(jnp.uint32),
      jnp.asarray(jnp.iinfo(jnp.uint32).max, jnp.uint32),
  )
  previous = jax.lax.associative_scan(jnp.maximum, ids, axis=1)
  needs = jnp.any(valid & (ids < previous)) | jnp.any(ids != segment_ids)

  def direct(xs):
    return run(xs, segment_ids, state, max_num_segments)

  if state is None and not output_final_state:
    def rolling_spans(xs):
      spans, _, _ = canonicalize_packed_segment_ids(ids)
      return run(xs, spans, None, ids.shape[1])

    return jax.lax.cond(needs, rolling_spans, direct, operands)

  def group_state_slots(xs):
    batch, tokens = ids.shape
    order = jnp.argsort(keys, axis=1, stable=True).astype(jnp.int32)
    inverse = (
        jnp.zeros_like(order)
        .at[jnp.arange(batch)[:, None], order]
        .set(jnp.arange(tokens)[None])
    )
    packed = jnp.take_along_axis(ids, order, axis=1)
    positive = packed > 0
    starts = positive & (packed != jnp.pad(packed[:, :-1], ((0, 0), (1, 0))))
    canonical = jnp.where(positive, jnp.cumsum(starts, axis=1), 0)
    capacity = min(max_num_segments, tokens)
    positions = jax.vmap(
        lambda row: jnp.nonzero(row, size=capacity, fill_value=tokens)[0]
    )(starts)
    labels = jnp.where(
        positions < tokens,
        jnp.take_along_axis(packed, jnp.minimum(positions, tokens - 1), axis=1),
        0,
    )
    compact_state = None
    if state is not None:
      compact_state = jnp.take_along_axis(
          state, jnp.maximum(labels - 1, 0)[..., None, None, None], axis=1
      )
      compact_state = jnp.where(
          (labels > 0)[..., None, None, None], compact_state, 0
      )

    def take(x, index):
      return jnp.take_along_axis(
          x, index.reshape(index.shape + (1,) * (x.ndim - 2)), axis=1
      )

    output, final = run(
        tuple(take(x, order) for x in xs), canonical, compact_state, capacity
    )
    output = jnp.where(valid[..., None, None], take(output, inverse), 0)
    if final is not None:
      logical = (
          jnp.zeros((batch, max_num_segments) + final.shape[2:], final.dtype)
          if state is None
          else state
      )
      destination = jnp.where(labels > 0, labels - 1, max_num_segments)
      final = logical.at[jnp.arange(batch)[:, None], destination].set(
          final, mode="drop"
      )
    return output, final

  return jax.lax.cond(
      needs,
      group_state_slots,
      direct,
      operands,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(9, 10, 11, 12, 13, 14, 15, 16))
def _forward_only(q, k, v, g, beta, segment_ids, a_log, delta_time_bias,
                  initial_state, scale, output_final_state, use_qk_l2norm_in_kernel,
                  use_gate_in_kernel, safe_gate, lower_bound, max_num_segments, mini_batch):
  return _inference(q, k, v, g, beta, segment_ids=segment_ids, a_log=a_log,
                    delta_time_bias=delta_time_bias, initial_state=initial_state,
                    scale=scale, output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=use_gate_in_kernel, safe_gate=safe_gate,
                    lower_bound=lower_bound, max_num_segments=max_num_segments,
                    mini_batch=mini_batch)


def _reject_vjp(*args):
  raise NotImplementedError("Native KDA inference is forward-only")


_forward_only.defvjp(_reject_vjp, _reject_vjp)


@functools.wraps(_inference)
def _compatible_inference(q, k, v, g, beta, *, segment_ids, a_log=None,
                                  delta_time_bias=None, initial_state=None, scale=None,
                                  output_final_state=False, use_qk_l2norm_in_kernel=False,
                                  use_gate_in_kernel=False, safe_gate=True, lower_bound=None,
                                  max_num_segments=None, mini_batch=None):
  return _forward_only(q, k, v, g, beta, segment_ids, a_log, delta_time_bias,
                       initial_state, scale, output_final_state, use_qk_l2norm_in_kernel,
                       use_gate_in_kernel, safe_gate, lower_bound, max_num_segments, mini_batch)

_LAYOUT_ERROR = (
    "Native KDA prefill requires each positive segment ID to occur in one "
    "contiguous run per batch row after ignoring padding."
)


@jax.tree_util.register_pytree_node_class
class _PreparedSegments:
  """Host-validated layout; the device array stays dynamic across batches."""

  def __init__(self, ids, capacity):
    self.ids = ids
    self.capacity = capacity

  def tree_flatten(self):
    return (self.ids,), self.capacity

  @classmethod
  def tree_unflatten(cls, capacity, children):
    return cls(children[0], capacity)


def prepare_inference_segments(segment_ids, max_num_segments):
  """Validate host int32 [B,T] or [T] labels before device transfer.

  Pass the returned layout to the standalone entry with the same capacity.
  Distinct prepared batches with the same shapes reuse a compiled executable.
  """
  rows = np.asarray(segment_ids)
  if rows.ndim not in (1, 2) or rows.dtype != np.int32 or not rows.size:
    raise ValueError("Expected nonempty int32 segment IDs with shape [B,T] or [T]")
  if max_num_segments <= 0:
    raise ValueError("max_num_segments must be positive")
  # Own the array so later edits to the caller's host batch cannot invalidate it.
  rows = rows.copy()
  for row in np.atleast_2d(rows):
    active = row[(row > 0) & (row <= max_num_segments)]
    if active.size:
      starts = active[np.r_[True, active[1:] != active[:-1]]]
      if np.unique(starts).size != starts.size:
        raise ValueError(_LAYOUT_ERROR)
  return _PreparedSegments(jnp.asarray(rows), max_num_segments)


def _grouped_layout(segment_ids, capacity):
  """Each valid label starts at most one run per row, ignoring padding."""
  rows = jnp.atleast_2d(segment_ids)
  ids = jnp.where((rows > 0) & (rows <= capacity), rows, 0)
  previous_max = jax.lax.associative_scan(jnp.maximum, ids, axis=1)

  def check_runs(ids):
    _, _, starts = canonicalize_packed_segment_ids(ids)
    labels = jnp.sort(jnp.where(starts, ids, 0), axis=1)
    return ~jnp.any((labels[:, 1:] > 0) & (labels[:, 1:] == labels[:, :-1]))

  return jax.lax.cond(
      jnp.any((ids > 0) & (ids < previous_max)), check_runs,
      lambda _: jnp.bool_(True), ids,
  )


def _layout_ok(segment_ids, options):
  state = options.get("initial_state")
  capacity = options.get("max_num_segments")
  if capacity is None and state is not None:
    capacity = state.shape[-4]
  # The operator reports missing capacity and invalid shapes separately.
  if capacity is None or segment_ids.ndim not in (1, 2) or not segment_ids.size:
    return jnp.bool_(True)
  return _grouped_layout(segment_ids, capacity)


def _require_grouped(valid):
  if not bool(valid):
    raise ValueError(_LAYOUT_ERROR)


@functools.wraps(_inference)
def kimi_delta_attention_inference(q, k, v, g, beta, *, segment_ids, **options):
  if isinstance(segment_ids, _PreparedSegments):
    capacity = options.get("max_num_segments")
    state = options.get("initial_state")
    if capacity is None and state is not None:
      capacity = state.shape[-4]
    if capacity != segment_ids.capacity:
      raise ValueError("Prepared layout must use its validated segment capacity")
    return _compatible_inference(q, k, v, g, beta, segment_ids=segment_ids.ids, **options)
  valid = _layout_ok(segment_ids, options)
  if isinstance(valid, jax.core.Tracer):
    # Keep the effect even when the caller consumes only part of the result.
    def report(value):
      jax.experimental.io_callback(_require_grouped, None, value)
    jax.lax.cond(valid, lambda _: None, report, valid)
  else:
    _require_grouped(valid)
  return _compatible_inference(q, k, v, g, beta, segment_ids=segment_ids, **options)


def checked_kimi_delta_attention_inference(q, k, v, g, beta, *, segment_ids, **options):
  """Exportable standalone ABI returning (checkify.Error, (output, state)).

  Call err.throw() on the host before consuming the returned tensors.
  """
  from jax.experimental import checkify

  def checked(ids):
    checkify.check(_layout_ok(ids, options), _LAYOUT_ERROR)
    return _compatible_inference(q, k, v, g, beta, segment_ids=ids, **options)

  return checkify.checkify(checked)(segment_ids)
