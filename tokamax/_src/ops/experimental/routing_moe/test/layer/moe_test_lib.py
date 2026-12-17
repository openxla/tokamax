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
"""Layouts, input sharding, and runner for the MoE layer tests."""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import math
from typing import Any, Literal, Self

import jax
from jax import sharding
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.layer import monolithic
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as layer_spec
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

P = sharding.PartitionSpec
NamedSharding = sharding.NamedSharding
Mesh = sharding.Mesh

Mode = Literal["modular", "monolithic"]
AxisSpec = str | tuple[str, ...] | None


@dataclasses.dataclass(frozen=True)
class WeightLayout:
  """How one layer's weights and activations are sharded across a mesh.

  Attributes:
    sharding: Data-, expert-, and tensor-parallel shard counts.
    use_sp: Whether tokens are sharded on input and output (sequence parallel).
      The shared expert weights are replicated under SP and TP-sharded over the
      reduction axis otherwise.
    fold_shared_expert: Whether to append the shared expert to the routed
      experts and route to it with a sigmoid gate. Only valid when `sharding.ep
      == 1` and for entries that take an external top-k.
  """

  sharding: helper_cases.MoESharding = helper_cases.MoESharding()
  use_sp: bool = False
  fold_shared_expert: bool = False


def _interleave_gate_up(w: jax.Array, n_shards: int) -> jax.Array:
  """Reorders `[.., gate | up]` columns so each TP shard gets both halves."""
  gate, up = jnp.split(w, 2, axis=-1)
  shards = w.shape[:-1] + (n_shards, -1)
  interleaved = jnp.concat([gate.reshape(shards), up.reshape(shards)], axis=-1)
  return interleaved.reshape(w.shape)


def _maybe_interleave(w: jax.Array | None, n_shards: int) -> jax.Array | None:
  return None if w is None else _interleave_gate_up(w, n_shards)


def _scale_shape(scale: jax.Array | None) -> tuple[int, ...] | None:
  return None if scale is None else scale.shape


def _split_scale_blocks(
    scale: jax.Array | None, w: jax.Array | None, num_shards: int
) -> jax.Array | None:
  """Repeats block scales so the block axis divides evenly across shards.

  `w2` is sharded along its contracting dim, so each shard must own a whole
  number of quantization blocks. When it does not (e.g. 4 blocks of 512 over 8
  shards), each block scale is repeated so that the finer blocks still tile
  the shard. `test_reference._dequantize` derives the block size from
  `rows / num_blocks`, so the result dequantizes identically.

  Args:
    scale: Optional block scale tensor with block count in axis 1.
    w: Optional weight tensor whose contracting dimension is axis 1.
    num_shards: Number of shards along the contracting dimension.

  Returns:
    The scale tensor with its block axis repeated to divide `num_shards`, or
    `scale` unchanged when `scale` or `w` is None or already divisible.

  Raises:
    ValueError: If `w`'s contracting dimension is not divisible by the refined
      block count.
  """
  if scale is None or w is None or scale.ndim != 4:
    return scale
  num_blocks = scale.shape[1]
  if num_blocks == 1 or num_blocks % num_shards == 0:
    return scale
  new_num_blocks = math.lcm(num_blocks, num_shards)
  rows = w.shape[1]
  if rows % new_num_blocks != 0:
    raise ValueError(
        f"Cannot split {num_blocks} scale blocks of {rows} rows across"
        f" {num_shards} shards."
    )
  return jnp.repeat(scale, new_num_blocks // num_blocks, axis=1)


def _prepare_for_shard(
    moe_in: helper_inputs.MoEInputs, layout: WeightLayout
) -> helper_inputs.MoEInputs:
  """Interleaves gate/up columns and splits scale blocks to match `layout`."""
  sharding_spec = layout.sharding
  if sharding_spec.tp > 1:
    moe_in = dataclasses.replace(
        moe_in,
        w1=_interleave_gate_up(moe_in.w1, sharding_spec.tp),
        w1_scale=_maybe_interleave(moe_in.w1_scale, sharding_spec.tp),
        w1_bias=_maybe_interleave(moe_in.w1_bias, sharding_spec.tp),
    )
  if (
      moe_in.w1_shared is not None
      and sharding_spec.num_cores > 1
      and not layout.use_sp
  ):
    moe_in = dataclasses.replace(
        moe_in,
        w1_shared=_interleave_gate_up(
            moe_in.w1_shared, sharding_spec.num_cores
        ),
        w1_shared_scale=_maybe_interleave(
            moe_in.w1_shared_scale, sharding_spec.num_cores
        ),
        w2_shared_scale=_split_scale_blocks(
            moe_in.w2_shared_scale,
            moe_in.w2_shared,
            sharding_spec.ep * sharding_spec.tp,
        ),
    )
  return moe_in


def _place_inputs(
    moe_in: helper_inputs.MoEInputs,
    mesh: Mesh,
    layout: WeightLayout,
    place: Callable[[Any, NamedSharding], Any],
) -> helper_inputs.MoEInputs:
  """Applies `place(leaf, NamedSharding(mesh, pspec))` to each input field."""

  def _maybe_place[T](x: T, pspec: sharding.PartitionSpec) -> T:
    named = NamedSharding(mesh, pspec)
    return jax.tree.map(lambda v: place(v, named), x)

  ep = layout.sharding.ep_axis
  tp = layout.sharding.tp_axis
  red = layout.sharding.reduction_axis
  shared = None if layout.use_sp else red
  act = P(red, None) if layout.use_sp else P(None, None)

  return helper_inputs.MoEInputs(
      hidden_states=_maybe_place(moe_in.hidden_states, act),
      gating_output=_maybe_place(moe_in.gating_output, act),
      w1=_maybe_place(moe_in.w1, P(ep, None, tp)),
      w2=_maybe_place(moe_in.w2, P(ep, tp, None)),
      w1_scale=_maybe_place(
          moe_in.w1_scale,
          layer_spec.w1_scale_pspec(
              _scale_shape(moe_in.w1_scale), ep_axis=ep, tp_axis=tp
          ),
      ),
      w2_scale=_maybe_place(
          moe_in.w2_scale,
          layer_spec.w2_scale_pspec(
              _scale_shape(moe_in.w2_scale), ep_axis=ep, tp_axis=tp
          ),
      ),
      w1_bias=_maybe_place(moe_in.w1_bias, P(ep, None, tp)),
      w2_bias=_maybe_place(moe_in.w2_bias, P(ep, None, None)),
      w1_shared=_maybe_place(moe_in.w1_shared, P(None, None, shared)),
      w2_shared=_maybe_place(moe_in.w2_shared, P(None, shared, None)),
      w1_shared_scale=_maybe_place(
          moe_in.w1_shared_scale,
          layer_spec.w1_scale_pspec(
              _scale_shape(moe_in.w1_shared_scale), ep_axis=None, tp_axis=shared
          ),
      ),
      w2_shared_scale=_maybe_place(
          moe_in.w2_shared_scale,
          layer_spec.w2_scale_pspec(
              _scale_shape(moe_in.w2_shared_scale), ep_axis=None, tp_axis=shared
          ),
      ),
      w_shared_gate=_maybe_place(moe_in.w_shared_gate, P(None, None)),
  )


def _shard_inputs(
    moe_in: helper_inputs.MoEInputs, mesh: Mesh, layout: WeightLayout
) -> helper_inputs.MoEInputs:
  """Places `moe_in` on `mesh` as the layer expects for `layout`."""
  return _place_inputs(
      _prepare_for_shard(moe_in, layout), mesh, layout, jax.device_put
  )


def _shard_abstract_inputs(
    moe_in: helper_inputs.MoEInputs, mesh: Mesh, layout: WeightLayout
) -> helper_inputs.MoEInputs:
  """Attaches `mesh` shardings to abstract `moe_in` for AOT compilation."""
  prepared = jax.eval_shape(
      functools.partial(_prepare_for_shard, layout=layout), moe_in
  )
  return _place_inputs(
      prepared,
      mesh,
      layout,
      lambda v, s: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=s),
  )


def _block_scaled_lhs_dtypes(
    shape: helper_shapes.MoEShape, plan: moe_plan_lib.RoutingMoEPlan | None
) -> tuple[jnp.dtype | None, jnp.dtype | None]:
  """Extracts `(w1_lhs_dtype, w2_lhs_dtype)` for block-scaled FP4 weights."""
  if not shape.w_block_scaled or shape.w_dtype != jnp.dtype(jnp.float4_e2m1fn):
    return None, None
  gmm_plan = None if plan is None else plan.gmm_plan
  if gmm_plan is None:
    return None, None
  w1_lhs = (
      None
      if gmm_plan.matmul_dtype is None
      else jnp.dtype(gmm_plan.matmul_dtype)
  )
  w2_lhs = (
      None
      if gmm_plan.w2_matmul_dtype is None
      else jnp.dtype(gmm_plan.w2_matmul_dtype)
  )
  return w1_lhs, w2_lhs


def _make_case_inputs(
    shape: helper_shapes.MoEShape,
    num_tokens: int,
    layout: WeightLayout,
    *,
    seed: int,
    max_to_mean_load: float = 1.0,
    w1_lhs_dtype: jnp.dtype | None = None,
    w2_lhs_dtype: jnp.dtype | None = None,
) -> tuple[helper_inputs.MoEInputs, helper_inputs.MoEInputs]:
  """Generates `(raw, for_shard)` layer inputs for `shape` and `layout`."""
  if layout.fold_shared_expert and (
      not shape.has_shared_expert or layout.sharding.ep > 1
  ):
    raise ValueError(
        "fold_shared_expert requires has_shared_expert and sharding.ep == 1."
    )
  base = helper_inputs.MoEInputs.generate(
      shape, num_tokens, seed=seed, max_to_mean_load=max_to_mean_load
  )
  if layout.fold_shared_expert:
    base = base.fold_shared_expert()
  if shape.w_dtype is None:
    return base, base
  w2_shards = layout.sharding.tp
  shared_shards = (
      layout.sharding.num_cores
      if base.w2_shared is not None and not layout.use_sp
      else 1
  )
  if not shape.w_block_scaled:
    quantized = base.quantize(
        shape.w_dtype,
        shape.w_quant_block_size,
        w2_k_shards=w2_shards,
        shared_w2_k_shards=shared_shards,
    )
    return quantized, quantized

  raw = base.quantize(
      shape.w_dtype,
      block_scaled=True,
      w1_lhs_dtype=w1_lhs_dtype,
      w2_lhs_dtype=w2_lhs_dtype,
  )
  # Each TP shard of w2 quantizes and pads its K-dimension scale rows locally.
  if w2_shards == 1 and shared_shards == 1:
    return raw, raw
  for_shard = base.quantize(
      shape.w_dtype,
      block_scaled=True,
      w2_k_shards=w2_shards,
      shared_w2_k_shards=shared_shards,
      w1_lhs_dtype=w1_lhs_dtype,
      w2_lhs_dtype=w2_lhs_dtype,
  )
  return raw, for_shard


@jax.named_scope("shared_expert")
def _shared_expert_local(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w_gate: jax.Array,
    *,
    axis: AxisSpec,
    use_sp: bool,
    activation: str,
    reduce_output: bool,
    w1_lhs_dtype: jnp.dtype | None = None,
    w2_lhs_dtype: jnp.dtype | None = None,
) -> jax.Array:
  """Computes the shared expert on one shard and optionally reduces it."""
  # Under SP, the weights are replicated, so `out` is final for local tokens.
  # Otherwise, they are TP-sharded and `out` is partial over all tokens.
  out = helper_reference.shared_expert(
      x,
      w1,
      w2,
      w1_scale,
      w2_scale,
      w_gate,
      activation=activation,
      w1_lhs_dtype=w1_lhs_dtype,
      w2_lhs_dtype=w2_lhs_dtype,
  )
  if use_sp or not reduce_output:
    return out
  return jax.lax.psum(out, axis_name=axis)


def _shared_expert(
    moe: helper_inputs.MoEInputs,
    *,
    mesh: Mesh,
    layout: WeightLayout,
    activation: str,
    reduce_output: bool,
    w1_lhs_dtype: jnp.dtype | None = None,
    w2_lhs_dtype: jnp.dtype | None = None,
) -> jax.Array:
  """Computes the shared expert output on `mesh`."""
  assert moe.w1_shared is not None
  assert moe.w2_shared is not None
  assert moe.w_shared_gate is not None
  axis = layout.sharding.reduction_axis
  if layout.use_sp:
    w_axis = None
    act_spec = out_spec = P(axis, None)
  else:
    w_axis = axis
    act_spec = P(None, None)
    out_spec = P(None, None) if reduce_output else P(axis, None)

  w1_scale_spec = None
  if moe.w1_shared_scale is not None:
    w1_scale_spec = layer_spec.w1_scale_pspec(
        moe.w1_shared_scale.shape, ep_axis=None, tp_axis=w_axis
    )
  w2_scale_spec = None
  if moe.w2_shared_scale is not None:
    w2_scale_spec = layer_spec.w2_scale_pspec(
        moe.w2_shared_scale.shape, ep_axis=None, tp_axis=w_axis
    )

  return jax.shard_map(
      functools.partial(
          _shared_expert_local,
          axis=axis,
          use_sp=layout.use_sp,
          activation=activation,
          reduce_output=reduce_output,
          w1_lhs_dtype=w1_lhs_dtype,
          w2_lhs_dtype=w2_lhs_dtype,
      ),
      mesh=mesh,
      in_specs=(
          act_spec,
          P(None, None, w_axis),
          P(None, w_axis, None),
          w1_scale_spec,
          w2_scale_spec,
          P(None, None),
      ),
      out_specs=out_spec,
      check_vma=False,
  )(
      moe.hidden_states,
      moe.w1_shared,
      moe.w2_shared,
      moe.w1_shared_scale,
      moe.w2_shared_scale,
      moe.w_shared_gate,
  )


def _reduce(out: jax.Array, *, mesh: Mesh, layout: WeightLayout) -> jax.Array:
  """Sums the per-shard partial outputs, scattered by token under SP."""
  axis = layout.sharding.reduction_axis
  if layout.use_sp:
    reduce_fn = functools.partial(
        jax.lax.psum_scatter, axis_name=axis, scatter_dimension=0, tiled=True
    )
    out_spec = P(axis)
  else:
    reduce_fn = functools.partial(jax.lax.psum, axis_name=axis)
    out_spec = P(None)
  return jax.shard_map(
      reduce_fn, mesh=mesh, in_specs=P(axis), out_specs=out_spec
  )(out)


def _run_routed_moe(
    moe: helper_inputs.MoEInputs,
    *,
    mode: Mode,
    shape: helper_shapes.MoEShape,
    layout: WeightLayout,
    mesh: Mesh,
    reduce_output: bool,
    plan: moe_plan_lib.RoutingMoEPlan | None,
    padded_ratio: float,
    padded_prefix: bool,
    poison_padded: bool,
) -> jax.Array:
  """Dispatches the routed MoE kernel for `mode`."""
  routed_kwargs = dict(
      w1=moe.w1,
      w2=moe.w2,
      w1_scale=moe.w1_scale,
      w2_scale=moe.w2_scale,
      w1_bias=moe.w1_bias,
      w2_bias=moe.w2_bias,
      mesh=mesh,
      activation=shape.activation,
      tp_axis=layout.sharding.tp_axis,
      ep_axis=layout.sharding.ep_axis,
      use_sp=layout.use_sp,
      reduce_output=reduce_output,
      plan=plan,
  )
  match mode:
    case "monolithic":
      assert not layout.fold_shared_expert
      assert padded_ratio == 0.0
      return monolithic.gated_routing_moe(
          moe.hidden_states,
          moe.gating_output,
          topk=shape.top_k,
          renormalize=shape.renormalize,
          scoring_fn="softmax",
          **routed_kwargs,
      )
    case "modular":
      topk_weights, topk_indices = helper_reference.compute_topk(
          moe,
          shape,
          fold_shared_expert=layout.fold_shared_expert,
          padded_ratio=padded_ratio,
          padded_prefix=padded_prefix,
      )
      hidden_states = moe.hidden_states
      if poison_padded and padded_ratio > 0.0:
        active = helper_inputs.active_token_mask(
            hidden_states.shape[0], padded_ratio, prefix=padded_prefix
        )
        hidden_states = helper_inputs.poison_inactive_rows(
            hidden_states, active
        )
      return modular.routing_moe(
          hidden_states,
          topk_weights,
          topk_indices,
          **routed_kwargs,
      )


@jax.jit(
    static_argnames=(
        "mode",
        "shape",
        "layout",
        "mesh",
        "reduce_output",
        "plan",
        "padded_ratio",
        "padded_prefix",
        "poison_padded",
    )
)
def _run_moe(
    moe: helper_inputs.MoEInputs,
    *,
    mode: Mode,
    shape: helper_shapes.MoEShape,
    layout: WeightLayout,
    mesh: Mesh,
    reduce_output: bool = True,
    plan: moe_plan_lib.RoutingMoEPlan | None = None,
    padded_ratio: float = 0.0,
    padded_prefix: bool = False,
    poison_padded: bool = False,
) -> jax.Array:
  """Runs execution mode on routed and optional shared experts, then reduces."""
  if poison_padded and moe.w1_shared is not None:
    raise ValueError("poison_padded is only valid without a shared expert.")
  out = _run_routed_moe(
      moe,
      mode=mode,
      shape=shape,
      layout=layout,
      mesh=mesh,
      reduce_output=reduce_output,
      plan=plan,
      padded_ratio=padded_ratio,
      padded_prefix=padded_prefix,
      poison_padded=poison_padded,
  )

  shared_out = None
  if moe.w1_shared is not None:
    w1_lhs_dtype, w2_lhs_dtype = _block_scaled_lhs_dtypes(shape, plan)
    shared_out = _shared_expert(
        moe,
        mesh=mesh,
        layout=layout,
        activation=shape.activation,
        reduce_output=reduce_output,
        w1_lhs_dtype=w1_lhs_dtype,
        w2_lhs_dtype=w2_lhs_dtype,
    )
  # Under SP, the shared output is already final, so add it after reducing the
  # routed output. Otherwise, add it before `_reduce` so unreduced outputs
  # share one reduction.
  if shared_out is not None and not layout.use_sp:
    out += shared_out
  if not reduce_output:
    out = _reduce(out, mesh=mesh, layout=layout)
  if shared_out is not None and layout.use_sp:
    out += shared_out
  return out


@dataclasses.dataclass(frozen=True)
class MoECase:
  """Prepared inputs, mesh, and runner for one MoE layer test case.

  Attributes:
    raw: Unsharded layer inputs for the XLA reference.
    sharded: Mesh-sharded layer inputs for `_run_moe`.
    shape: Model shape with `intermediate_size` aligned per TP shard.
    layout: Sharding layout of the layer weights and activations.
    mesh: Device mesh for `sharded`.
  """

  raw: helper_inputs.MoEInputs
  sharded: helper_inputs.MoEInputs
  shape: helper_shapes.MoEShape
  layout: WeightLayout
  mesh: Mesh

  def lower(
      self,
      mode: Mode,
      *,
      reduce_output: bool = True,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
  ) -> jax.stages.Lowered:
    """Lowers `mode` on `sharded` for AOT compilation."""
    return _run_moe.lower(
        self.sharded,
        mode=mode,
        shape=self.shape,
        layout=self.layout,
        mesh=self.mesh,
        reduce_output=reduce_output,
        plan=plan,
    )

  def run(
      self,
      mode: Mode,
      *,
      reduce_output: bool = True,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      padded_ratio: float = 0.0,
      padded_prefix: bool = False,
      poison_padded: bool = False,
  ) -> jax.Array:
    """Runs `mode` on `sharded` and blocks until the output is ready."""
    out = _run_moe(
        self.sharded,
        mode=mode,
        shape=self.shape,
        layout=self.layout,
        mesh=self.mesh,
        reduce_output=reduce_output,
        plan=plan,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        poison_padded=poison_padded,
    )
    return jax.block_until_ready(out)

  def profile(
      self,
      mode: Mode,
      *,
      reduce_output: bool = True,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      padded_ratio: float = 0.0,
      padded_prefix: bool = False,
      trace: bool = True,
  ) -> tuple[jax.Array, float]:
    """Profiles `mode` under XProf and returns `(output, latency_us)`."""
    timed = helper_util.Timed.create(
        _run_moe,
        self.sharded,
        mode=mode,
        shape=self.shape,
        layout=self.layout,
        mesh=self.mesh,
        reduce_output=reduce_output,
        plan=plan,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
    )
    return timed.profile(trace=trace)

  def assert_close(
      self,
      actual: jax.Array,
      *,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      padded_ratio: float = 0.0,
      padded_prefix: bool = False,
  ) -> None:
    """Asserts that `actual` matches `reference_moe` on `raw`."""
    assert not bool(jnp.isnan(actual).any())
    if padded_ratio > 0.0 and self.raw.w1_shared is None:
      active = helper_inputs.active_token_mask(
          actual.shape[0], padded_ratio, prefix=padded_prefix
      )
      assert bool(jnp.all(actual[~active] == 0))
    w1_lhs_dtype, w2_lhs_dtype = _block_scaled_lhs_dtypes(self.shape, plan)
    expected = helper_reference.reference_moe(
        self.raw,
        self.shape,
        fold_shared_expert=self.layout.fold_shared_expert,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        w1_lhs_dtype=w1_lhs_dtype,
        w2_lhs_dtype=w2_lhs_dtype,
    )
    is_scatter_quant = (
        plan is not None
        and plan.scatter_format is not None
        and plan.scatter_format.quant is not None
    )
    is_quant = self.shape.w_dtype is not None or is_scatter_quant
    if self.shape.w_block_scaled and self.shape.w_dtype == jnp.dtype(
        jnp.float4_e2m1fn
    ):
      fp4 = jnp.dtype(jnp.float4_e2m1fn)
      rtol = 0.35 if fp4 in (w1_lhs_dtype, w2_lhs_dtype) else 0.15
    elif self.shape.w_block_scaled and self.shape.w_dtype == jnp.dtype(
        jnp.float8_e5m2
    ):
      rtol = 1.2e-1
    elif self.shape.w_block_scaled:
      rtol = 8e-2
    elif is_quant:
      rtol = 5e-2
    else:
      rtol = 2e-2
    atol = rtol * float(jnp.abs(expected).max())
    helper_assert.assert_close(actual, expected, atol=atol, rtol=rtol)

  @classmethod
  def make_case(
      cls,
      case: helper_cases.Case,
      layout: WeightLayout | None = None,
      *,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      seed: int = 1234,
  ) -> Self:
    """Builds and shards the layer inputs of `case` for `layout`."""
    if layout is None:
      layout = WeightLayout(case.sharding)
    else:
      case = dataclasses.replace(case, sharding=layout.sharding)
    remote_scatter = plan is not None and bool(plan.remote_scatter)
    helper_util.check_moe_supported(
        case,
        remote_scatter=remote_scatter,
    )
    aligned = dataclasses.replace(
        case.shape,
        intermediate_size=case.local_intermediate_size * layout.sharding.tp,
    )
    mesh = helper_inputs.make_mesh(layout.sharding)
    w1_lhs_dtype, w2_lhs_dtype = _block_scaled_lhs_dtypes(aligned, plan)
    raw, for_shard = _make_case_inputs(
        aligned,
        case.num_tokens,
        layout,
        seed=seed,
        max_to_mean_load=case.max_to_mean_load,
        w1_lhs_dtype=w1_lhs_dtype,
        w2_lhs_dtype=w2_lhs_dtype,
    )
    sharded = jax.block_until_ready(_shard_inputs(for_shard, mesh, layout))
    return cls(
        raw=raw, sharded=sharded, shape=aligned, layout=layout, mesh=mesh
    )

  @classmethod
  def make_abstract(
      cls,
      case: helper_cases.Case,
      layout: WeightLayout | None = None,
      *,
      devices: Sequence[jax.Device] | None = None,
  ) -> Self:
    """Builds abstract sharded inputs of `case` for AOT compilation."""
    if layout is None:
      layout = WeightLayout(case.sharding)
    else:
      case = dataclasses.replace(case, sharding=layout.sharding)
    if layout.fold_shared_expert and (
        not case.shape.has_shared_expert or layout.sharding.ep > 1
    ):
      raise ValueError(
          "fold_shared_expert requires has_shared_expert and sharding.ep == 1."
      )
    aligned = dataclasses.replace(
        case.shape,
        intermediate_size=case.local_intermediate_size * layout.sharding.tp,
    )
    mesh = helper_inputs.make_mesh(layout.sharding, devices=devices)
    if (
        aligned.has_shared_expert
        and not layout.fold_shared_expert
        and not layout.use_sp
    ):
      shared_shards = layout.sharding.num_cores
    else:
      shared_shards = 1
    raw = helper_inputs.MoEInputs.generate_abstract(
        aligned,
        case.num_tokens,
        quantize=True,
        fold_shared=layout.fold_shared_expert,
    )
    if aligned.w_block_scaled and (layout.sharding.tp > 1 or shared_shards > 1):
      for_shard = helper_inputs.MoEInputs.generate_abstract(
          aligned,
          case.num_tokens,
          quantize=True,
          fold_shared=layout.fold_shared_expert,
          w2_k_shards=layout.sharding.tp,
          shared_w2_k_shards=shared_shards,
      )
    else:
      for_shard = raw
    sharded = _shard_abstract_inputs(for_shard, mesh, layout)
    return cls(
        raw=raw, sharded=sharded, shape=aligned, layout=layout, mesh=mesh
    )
