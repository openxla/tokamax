# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""B200 FlexAttention with Mosaic GPU."""

import dataclasses
import functools
import itertools
import math
from typing import Annotated, Any, Literal, cast

import jax
from jax import lax
from jax.experimental.mosaic import gpu as mgpu
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float  # pylint: disable=g-multiple-import,g-importing-member
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith
from jaxlib.mlir.dialects import nvvm
from jaxlib.mlir.dialects import vector
import pydantic
from tokamax._src import jaxtyping
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src import quantization
from tokamax._src import shape as shape_lib
from tokamax._src.ops import op
from tokamax._src.ops.attention import pallas_mosaic_gpu_common as attn_common
from tokamax._src.ops.experimental.flex_attention import base
from tokamax._src.ops.experimental.flex_attention import pallas_mosaic_gpu_common as common

# pylint: disable=cell-var-from-loop

MaskMod = base.MaskMod
Residuals = base.Residuals
ScoreMod = base.ScoreMod

_TMEM = plgpu.Layout.TCGEN05_TMEM_NATIVE
_TMEM_ROW = _TMEM.reduce(1)
_TCGEN05 = plgpu.Layout.TCGEN05
_TCGEN05_ROW = _TCGEN05.reduce(1)
_WG_SPLAT = plgpu.Layout.WG_SPLAT

_MMA_TMA_WG = 0
_SOFTMAX_WG = 1
_SCALE_WG = 2
_MMA_WARP = 0
_TMA_LOAD_K_WARP = 1
_TMA_LOAD_V_WARP = 2
_L_PRODUCED = 4
_L_CONSUMED = 5
_ALPHA_PRODUCED = 6  # There are two barriers for alpha.

_load_bcast = attn_common.load_bcast
_FORBID_EXTRA = pydantic.ConfigDict(extra="forbid")
_MAX_SMEM = 227 * 1024


@pydantic.dataclasses.dataclass(
    frozen=True, kw_only=True, slots=True, config=_FORBID_EXTRA
)
class Config:
  """Configuration parameters for Pallas-Mosaic-GPU kernels on SM100 GPUs.

  Attributes:
    block_q: Block size along Q sequence length.
    block_kv: Block size along K/V sequence length.
    num_stages: Number of TMA stages for loading KV.
    num_tma_splits: Number of chunks to load each K/V to better hide GMEM load
      latencies.
    collective: If True, 2-CTA MMA will be run with M=256, N=128.
    persistent: Persistent kernel scheduling mode.
  """

  block_q: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] = 128
  block_kv: Annotated[int, pydantic.Field(multiple_of=64, gt=0)] = 128
  num_stages: pydantic.PositiveInt = 2
  num_tma_splits: pydantic.PositiveInt = 1
  collective: pydantic.StrictBool = False
  persistent: pydantic.StrictBool | Literal["static"] = False

  def __post_init__(self):
    if self.collective:
      block_q_per_cta = self.block_q // 2
    else:
      block_q_per_cta = self.block_q
    if block_q_per_cta != 128:
      raise ValueError(
          "For SM100 FlexAttention, block_q per CTA must be 128. Got"
          f" block_q={self.block_q} with collective={self.collective}."
      )


def _pad_qkv(q, k, v, *, block_kv: int, collective: bool):
  q = shape_lib.pad_to_next_multiple_of(q, 8, -3)
  k = shape_lib.pad_to_next_multiple_of(k, block_kv, -3)
  v = shape_lib.pad_to_next_multiple_of(v, block_kv, -3)
  pad_head_dim = attn_common.pad_head_dim_to_next_multiple_of_min_swizzle
  q, k, v = map(pad_head_dim, (q, k, v))
  if collective:
    m = 2 * 8 * attn_common.MIN_SWIZZLE // mgpu_lib.num_bits(v.dtype)
    v = shape_lib.pad_to_next_multiple_of(v, m, -1)  # Need >=32 bytes per CTA.
  return q, k, v


def _get_scratch_types(
    q, k, v, out_dtype, config: Config, *, normalize_output: bool
) -> dict[str, Any]:
  """Returns the scratch types for the kernel."""
  q, k, v = jax.eval_shape(
      functools.partial(
          _pad_qkv, block_kv=config.block_kv, collective=config.collective
      ),
      q,
      k,
      v,
  )
  head_dim = q.shape[-1]
  head_dim_out = v.shape[-1]

  block_kv = config.block_kv
  num_stages = config.num_stages
  num_tma_splits = config.num_tma_splits
  softmax_slots = 2

  if collective := config.collective:
    tile_q = config.block_q // 2
    tile_k = config.block_kv // 2
    maybe_cluster_barrier = functools.partial(
        plgpu.ClusterBarrier, collective_axes=("cluster",), leader_tracked=True
    )
  else:
    tile_q = config.block_q
    tile_k = config.block_kv
    maybe_cluster_barrier = plgpu.Barrier

  epi_tile_d = 1024 // mgpu_lib.num_bits(out_dtype)
  if head_dim_out % epi_tile_d != 0:
    epi_tile_d = head_dim_out
  num_epi_slots = min(2, head_dim_out // epi_tile_d)

  block_d = head_dim // num_tma_splits
  k_block_shape = (num_stages, num_tma_splits, tile_k, block_d)
  tile_d = head_dim_out // num_tma_splits // (2 if collective else 1)
  v_block_shape = (num_stages, num_tma_splits, block_kv, tile_d)

  kv_produced = plgpu.Barrier(
      num_barriers=num_stages, num_arrivals=num_tma_splits
  )
  kv_consumed = plgpu.Barrier(
      num_barriers=(num_stages, num_tma_splits), orders_tensor_core=True
  )

  tiled_smem = mgpu_lib.tiled_swizzled_smem

  def tmem(shape, dtype=jnp.float32, **kwargs):
    return plgpu.TMEM(shape, dtype, collective=collective, **kwargs)

  q_scratch = tiled_smem((tile_q, head_dim), q.dtype, "q")
  k_scratch = tiled_smem(k_block_shape, k.dtype, "k")
  v_scratch = tiled_smem(v_block_shape, v.dtype, "v")
  o_scratch = tiled_smem((num_epi_slots, tile_q, epi_tile_d), out_dtype, "o")

  if config.persistent:
    qkvo_scratch = ((q_scratch, k_scratch, v_scratch), o_scratch)
  else:
    qkvo_scratch = mgpu_lib.RefUnion(
        (q_scratch, k_scratch, v_scratch), o_scratch
    )

  scratch: dict[str, Any] = dict(
      qkvo_smems=qkvo_scratch,
      alpha_smem=plgpu.SMEM((softmax_slots, tile_q), jnp.float32),
      s_tmem=tmem((tile_q, block_kv)),
      p_tmem=tmem((softmax_slots, tile_q, block_kv), v.dtype, packed=True),
      acc_tmem=tmem((tile_q, head_dim_out)),
      q_produced=plgpu.Barrier(),
      k_produced=kv_produced,
      k_consumed=kv_consumed,
      v_produced=kv_produced,
      v_consumed=kv_consumed,
      s_produced=plgpu.Barrier(orders_tensor_core=True),
      s_consumed=maybe_cluster_barrier(),
      pv_mma_produced=plgpu.Barrier(orders_tensor_core=True),
      p_produced=maybe_cluster_barrier(num_barriers=2),
      acc_produced=maybe_cluster_barrier(num_barriers=num_tma_splits),
  )

  if config.persistent:
    scratch["q_consumed"] = plgpu.Barrier(orders_tensor_core=True)

  if normalize_output:
    scratch["li_smem"] = plgpu.SMEM((tile_q,), jnp.float32)

  return scratch


def get_heuristics_config(ba: op.BoundArguments) -> Config:
  """Returns a heuristic configuration for FlexAttention on SM100 GPUs."""
  q, k, v = jax.eval_shape(
      functools.partial(common.prepare_qkv, precision=ba.kwargs["precision"]),
      *ba.args,
  )
  out_dtype = jax.eval_shape(quantization.as_array, ba.args[0]).dtype
  norm = ba.kwargs["normalize_output"]
  collective = False
  block_kv = 128
  q, k, v = jax.eval_shape(
      functools.partial(_pad_qkv, block_kv=block_kv, collective=collective),
      q,
      k,
      v,
  )
  head_dim = q.shape[-1]
  head_dim_out = v.shape[-1]
  max_d = pl.cdiv(max(head_dim, head_dim_out), 64) * 64
  if max_d >= 256 and head_dim % 128 == 0 and head_dim_out % 128 == 0:
    num_tma_splits = 2
  else:
    num_tma_splits = 1
  cluster_size = 2 if collective else 1
  num_stages = max(256 // max_d, 1) * cluster_size
  block_q = 128 * cluster_size

  config = Config(
      block_q=block_q,
      block_kv=block_kv,
      collective=collective,
      num_stages=num_stages + 1,  # We pre-decrement below.
      num_tma_splits=num_tma_splits,
      persistent=True,
  )
  while config.num_stages > 1:
    config = dataclasses.replace(config, num_stages=config.num_stages - 1)
    scratch = _get_scratch_types(
        q, k, v, out_dtype, config, normalize_output=norm
    )
    smem_bytes = mgpu_lib.estimate_smem_bytes(
        scratch, uses_dynamic_scheduling_loop=config.persistent is True  # pylint: disable=g-bool-id-comparison
    )
    if smem_bytes <= _MAX_SMEM:
      return config

  return dataclasses.replace(config, persistent=False)


def get_autotuning_configs(ba: op.BoundArguments) -> set[Config]:
  """Returns a set of configs for autotuning FlexAttention on SM100 GPUs."""
  out_dtype = jax.eval_shape(quantization.as_array, ba.args[0]).dtype
  norm = ba.kwargs.get("normalize_output", True)
  q, k, v = jax.eval_shape(
      functools.partial(common.prepare_qkv, precision=ba.kwargs["precision"]),
      *ba.args,
  )

  configs = set()
  for block_kv in [64, 128]:
    for num_stages in [1, 2, 3, 4]:
      for num_tma_splits in [1, 2, 3, 4]:
        for collective in [False, True]:
          if not collective and block_kv < 128:
            continue
          for persistent in [False, True, "static"]:
            q_pad, k_pad, v_pad = jax.eval_shape(
                functools.partial(
                    _pad_qkv, block_kv=block_kv, collective=collective
                ),
                q,
                k,
                v,
            )
            if k_pad.shape[-1] % (num_tma_splits * 64) != 0:
              continue
            v_split_factor = num_tma_splits * (2 if collective else 1) * 64
            if v_pad.shape[-1] % v_split_factor != 0:
              continue

            config = Config(
                block_q=256 if collective else 128,
                block_kv=block_kv,
                num_stages=num_stages,
                num_tma_splits=num_tma_splits,
                collective=collective,
                persistent=persistent,
            )
            scratch = _get_scratch_types(
                q_pad, k_pad, v_pad, out_dtype, config, normalize_output=norm
            )
            smem_bytes = mgpu_lib.estimate_smem_bytes(
                scratch, uses_dynamic_scheduling_loop=persistent is True  # pylint: disable=g-bool-id-comparison
            )
            if smem_bytes <= _MAX_SMEM:
              configs.add(config)
  return configs


@jaxtyping.jaxtyped
def flex_attention_kernel(
    q: Float[Array, "*B T H D"],
    k: Float[Array, "*B t h D"],
    v: Float[Array, "*B t h d"],
    *,
    score_mod: ScoreMod | None,
    mask_mod: MaskMod | None,
    dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
    dropout_rate: float,
    out_dtype: jnp.dtype,
    normalize_output: bool,
    return_residuals: bool,
    use_base2: bool,
    use_stable_softmax: bool,
    rescale_threshold: float,
    config: Config,
) -> tuple[Float[Array, "*B T H d"], Residuals | None]:
  """FlexAttention with Mosaic GPU on SM100."""
  *batch, orig_q_seq_len, num_q_heads, _ = q.shape
  *_, orig_kv_seq_len, num_kv_heads, orig_head_dim_out = v.shape

  if k.shape[:-3] != q.shape[:-3] or v.shape[:-3] != q.shape[:-3]:
    raise ValueError("`k` and `v` batch sizes must be the same as `q`.")
  if num_q_heads % num_kv_heads != 0:
    raise ValueError(f"{num_q_heads=} must be divisible by {num_kv_heads=}")
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  if jnp.dtype(q.dtype) not in map(jnp.dtype, [jnp.float16, jnp.bfloat16]):
    raise NotImplementedError(
        f"Only f16 and bf16 are supported, got dtype: {q.dtype}"
    )

  if not config.collective and config.block_kv < 128:
    raise NotImplementedError(  # TODO
        "This config has been found to cause intermittent invalid instruction"
        " errors. Possible cause is barrier state at the end of the kernel."
    )

  block_q = config.block_q
  block_kv = config.block_kv
  num_stages = config.num_stages
  num_tma_splits = config.num_tma_splits

  if collective := config.collective:
    tile_q = block_q // 2
    collective_axis = "cluster"
  else:
    tile_q = block_q
    collective_axis = None

  scores_shape = (*batch, num_q_heads, orig_q_seq_len, orig_kv_seq_len)
  score_mod_fn, score_mod_values, score_mod_specs = common.tile_score_mod(
      score_mod, scores_shape, tile_q, block_kv, layout=_TMEM
  )
  mask_mod_fn, mask_mod_values, mask_mod_specs = common.tile_mask_mod(
      mask_mod, scores_shape, tile_q, block_kv, layout=_TMEM
  )
  score_mod_values = common.pad_mod_values(
      score_mod_values, score_mod_specs, block_q, block_kv
  )
  mask_mod_values = common.pad_mod_values(
      mask_mod_values, mask_mod_specs, block_q, block_kv
  )

  q, k, v = _pad_qkv(q, k, v, block_kv=block_kv, collective=collective)
  *_, q_seq_len, _, head_dim = q.shape
  *_, kv_seq_len, _, head_dim_out = v.shape
  num_q_tiles = pl.cdiv(q_seq_len, block_q)
  use_mask_k = orig_kv_seq_len % block_kv != 0
  has_mask = (
      (score_mod_fn is not None) or (mask_mod_fn is not None) or use_mask_k
  )

  if dropout_mask is not None:
    dropout_mask = jax.lax.broadcast_to_rank(dropout_mask, len(scores_shape))
    if dropout_mask.shape[-2] > 1:
      dropout_mask = shape_lib.pad_to_next_multiple_of(
          dropout_mask, block_q, -2
      )
    if dropout_mask.shape[-1] > 1:
      dropout_mask = shape_lib.pad_to_next_multiple_of(
          dropout_mask, block_kv, -1
      )
    dropout_mask = dropout_mask.astype(jnp.int8)

  def kernel(
      grid_loop,
      *,
      qkvo_smems,
      alpha_smem,
      li_smem=None,
      s_tmem,
      p_tmem,
      acc_tmem,
      q_produced,
      q_consumed=None,
      k_produced,
      k_consumed,
      v_produced,
      v_consumed,
      s_produced,
      s_consumed,
      pv_mma_produced,
      p_produced,
      acc_produced,
  ):
    (q_smem, k_smem, v_smem), o_smem = qkvo_smems
    wg = lax.axis_index("wg")
    cluster_idx = lax.axis_index("cluster")

    @grid_loop(init_carry=0)
    def grid_loop_body(gmems, loop_info: plgpu.NDLoopInfo, carry):
      is_first_grid_iter = jnp.asarray(loop_info.local_index == 0)
      prev_iters = carry
      (
          q_gmem,
          k_gmem,
          v_gmem,
          score_mod_value_refs,
          mask_mod_value_refs,
          dropout_mask_gmem,
          o_gmem,
          *residual_gmems,
      ) = gmems
      *batch_pids, hi, qi = loop_info.index

      if collective:
        qi_cta = 2 * qi + cluster_idx
      else:
        qi_cta = qi
      q_base_cluster = qi * block_q
      q_base = q_base_cluster + cluster_idx * tile_q
      qs = cast(pl.Slice, pl.ds(q_base, tile_q))

      lb = 0
      ub = kv_seq_len // block_kv

      @pl.when(wg == _MMA_TMA_WG)
      def mma_tma_wg():
        plgpu.set_max_registers(80, action="decrease")

        qs_cluster = pl.ds(q_base_cluster, block_q)
        if collective:
          q_leader_tracked = plgpu.CopyPartition.PARTITIONED(0)
        else:
          q_leader_tracked = None

        def tma_load_kv_warp(gmem, smem, produced, consumed, partition_axis):
          kv_head = lax.div(hi, q_heads_per_kv_head)
          block_d = gmem.shape[-1] // num_tma_splits
          if collective:
            leader_tracked = plgpu.CopyPartition.PARTITIONED(partition_axis)
          else:
            leader_tracked = None

          @pl.when(loop_info.local_index == 0)
          def prologue():
            for si in range(num_stages):
              for i in range(num_tma_splits):
                plgpu.barrier_arrive(consumed.at[si, i])

          @pl.loop(lb, ub)
          def kv_loop(ki):
            si = lax.rem(prev_iters + ki - lb, num_stages)
            ks = pl.ds(ki * block_kv, block_kv)

            for i in range(num_tma_splits):
              ds = pl.ds(i * block_d, block_d)
              plgpu.barrier_wait(consumed.at[si, i])
              plgpu.copy_gmem_to_smem(
                  gmem.at[*batch_pids, ks, kv_head, ds],
                  smem.at[si, i],
                  barrier=produced.at[si],
                  collective_axes=collective_axis,
                  leader_tracked=leader_tracked,
              )

        def qk_mma(ki):
          block_d = head_dim // num_tma_splits
          si = lax.rem(prev_iters + ki - lb, num_stages)

          with jax.named_scope("wait_k"):
            plgpu.barrier_wait(s_consumed)
            plgpu.barrier_wait(k_produced.at[si])
            mgpu_lib.tcgen05_fence_after_thread_sync()

          for i in range(num_tma_splits):
            ds = pl.ds(i * block_d, block_d)
            with jax.named_scope("issuing Q@K.T"):
              plgpu.tcgen05_mma(
                  s_tmem,
                  q_smem.at[:, ds],
                  k_smem.at[si, i].T,
                  k_consumed.at[si, i],
                  accumulate=i > 0,
                  collective_axis=collective_axis,
              )

          plgpu.tcgen05_commit_arrive(s_produced, collective_axis)

        def pv_mma(ki):
          block_d = head_dim_out // num_tma_splits
          v_si = lax.rem(prev_iters + ki - lb, num_stages)
          p_si = lax.rem(prev_iters + ki - lb, 2)

          with jax.named_scope("wait_v"):
            plgpu.barrier_wait(v_produced.at[v_si])
            plgpu.barrier_wait(p_produced.at[p_si])

          for i in range(num_tma_splits):
            ds = pl.ds(i * block_d, block_d)
            plgpu.barrier_wait(acc_produced.at[i])
            mgpu_lib.tcgen05_fence_after_thread_sync()
            with jax.named_scope("issuing P@V"):
              plgpu.tcgen05_mma(
                  acc_tmem.at[:, ds],
                  p_tmem.at[p_si],
                  v_smem.at[v_si, i],
                  v_consumed.at[v_si, i],
                  accumulate=(ki != lb),
                  collective_axis=collective_axis,
              )

          plgpu.tcgen05_commit_arrive(pv_mma_produced, collective_axis)

        @plgpu.warp_map
        def per_warp(warp_id):

          @pl.when(warp_id == _TMA_LOAD_K_WARP)
          def tma_load_k_warp():
            if not config.persistent:
              plgpu.copy_gmem_to_smem(
                  q_gmem.at[*batch_pids, qs_cluster, hi],
                  q_smem,
                  barrier=q_produced,
                  collective_axes=collective_axis,
                  leader_tracked=q_leader_tracked,
                  predicate=jnp.asarray(ub > lb),
              )

            tma_load_kv_warp(k_gmem, k_smem, k_produced, k_consumed, 0)

          @pl.when(warp_id == _TMA_LOAD_V_WARP)
          def tma_load_v_warp():
            tma_load_kv_warp(v_gmem, v_smem, v_produced, v_consumed, 1)

          if config.persistent:

            @pl.when(warp_id == _MMA_WARP)
            def tma_load_q_mma_warp():
              assert q_consumed is not None
              plgpu.barrier_arrive(q_consumed, predicate=is_first_grid_iter)
              plgpu.async_prefetch(
                  q_gmem.at[*batch_pids, qs_cluster, hi],
                  collective_axes=collective_axis,
                  leader_tracked=q_leader_tracked,
              )

              @pl.when(ub > lb)
              def do_block():
                plgpu.barrier_wait(q_consumed)
                plgpu.copy_gmem_to_smem(
                    q_gmem.at[*batch_pids, qs_cluster, hi],
                    q_smem,
                    barrier=q_produced,
                    collective_axes=collective_axis,
                    leader_tracked=q_leader_tracked,
                )

                @pl.when(cluster_idx == 0)
                def do_mma():
                  plgpu.barrier_wait(q_produced)
                  qk_mma(lb)

                  @pl.loop(lb, ub - 1)
                  def kv_loop(ki):
                    qk_mma(ki + 1)
                    pv_mma(ki)

                  plgpu.tcgen05_commit_arrive(q_consumed, collective_axis)
                  pv_mma(ub - 1)

          else:

            @pl.when((warp_id == _MMA_WARP) & (cluster_idx == 0) & (ub > lb))
            def mma_warp():
              plgpu.barrier_wait(q_produced)
              qk_mma(lb)

              @pl.loop(lb, ub - 1)
              def kv_loop(ki):
                qk_mma(ki + 1)
                pv_mma(ki)

              pv_mma(ub - 1)

      @pl.when(wg == _SOFTMAX_WG)
      def softmax_wg():
        plgpu.set_max_registers(256, action="increase")
        plgpu.barrier_arrive(s_consumed, predicate=is_first_grid_iter)

        @pl.when(ub > lb)
        def compute():
          m_init = -jnp.inf if use_stable_softmax else 0.0
          m_i = plgpu.layout_cast(
              jnp.full((tile_q,), m_init, jnp.float32), _TMEM_ROW
          )
          l_i = plgpu.layout_cast(jnp.zeros_like(m_i), _TMEM_ROW)

          pre_pids = (*batch_pids, hi, qi_cta, 0)
          preloaded_score_vals = []
          for ref, spec in zip(
              score_mod_value_refs, score_mod_specs, strict=True
          ):
            if spec.is_ki_invariant:
              preloaded_score_vals.append(
                  common.load_mod_value(ref, spec, pre_pids)
              )
            else:
              preloaded_score_vals.append(None)

          preloaded_mask_vals = []
          for ref, spec in zip(
              mask_mod_value_refs, mask_mod_specs, strict=True
          ):
            if spec.is_ki_invariant:
              preloaded_mask_vals.append(
                  common.load_mod_value(ref, spec, pre_pids)
              )
            else:
              preloaded_mask_vals.append(None)

          def kv_loop(ki, carry):
            m_scale, m_i, l_i = carry
            si = lax.rem(prev_iters + ki - lb, 2)
            k_base = ki * block_kv
            ks = cast(pl.Slice, pl.ds(k_base, block_kv))

            with jax.named_scope("Q@K"):
              plgpu.barrier_wait(s_produced)
            with jax.named_scope("load_qk"):
              s = plgpu.async_load_tmem(s_tmem, layout=_TMEM)
              mgpu_lib.tcgen05_wait_ld()
              mgpu_lib.tcgen05_fence_before_thread_sync()
              if collective:  # Not all threads arrive on the barrier.
                mgpu_lib.warpgroup_barrier()
              plgpu.barrier_arrive(s_consumed)

            mod_fn_pids = (*batch_pids, hi, qi_cta, ki)
            if score_mod_fn is not None:
              score_vals = []
              for pre_val, ref, spec in zip(
                  preloaded_score_vals,
                  score_mod_value_refs,
                  score_mod_specs,
                  strict=True,
              ):
                if spec.is_ki_invariant:
                  score_vals.append(pre_val)
                else:
                  score_vals.append(
                      common.load_mod_value(ref, spec, mod_fn_pids)
                  )
              s = score_mod_fn(mod_fn_pids, (), tuple(score_vals), s)

            if mask_mod_fn is not None:
              mask_vals = []
              for pre_val, ref, spec in zip(
                  preloaded_mask_vals,
                  mask_mod_value_refs,
                  mask_mod_specs,
                  strict=True,
              ):
                if spec.is_ki_invariant:
                  mask_vals.append(pre_val)
                else:
                  mask_vals.append(
                      common.load_mod_value(ref, spec, mod_fn_pids)
                  )
              mask = mask_mod_fn(mod_fn_pids, (), tuple(mask_vals), s)
              s = jnp.where(mask, s, -jnp.inf)

            if use_mask_k:
              iota_k = plgpu.broadcasted_iota(
                  jnp.int32, (tile_q, block_kv), dimension=1, layout=_TMEM
              )
              s = jnp.where(k_base + iota_k < orig_kv_seq_len, s, -jnp.inf)

            with jax.named_scope("softmax"):
              scale = math.log2(math.e) if use_base2 else 1.0
              exp = jnp.exp2 if use_base2 else jnp.exp
              bcast = lambda x: lax.broadcast_in_dim(x, s.shape, [0])

              if use_stable_softmax:
                m_i = jnp.maximum(m_i, s.max(axis=1) * scale)
                m_valid = (not has_mask) | (m_i != -jnp.inf)
                alpha = jnp.where(m_valid, exp(m_scale - m_i), 1.0)

                @pl.when(ki > lb)
                def write_alpha_to_smem():
                  alpha_smem[si] = alpha
                  mgpu_lib.bar_arrive(_ALPHA_PRODUCED + si, num_threads=256)

                needs_rescale = (
                    (rescale_threshold == 1.0)
                    | (alpha < rescale_threshold)
                    | ((not normalize_output) & (ki == ub - 1))
                )
                m_scale = jnp.where(needs_rescale, m_i, m_scale)
                p = exp(s * scale - bcast(jnp.where(m_valid, m_scale, 0.0)))
                l_i = jnp.where(needs_rescale, l_i * alpha, l_i) + p.sum(axis=1)
              else:
                p = exp(s * scale)
                l_i += p.sum(axis=1)

              if dropout_mask_gmem is not None:
                dmask = _load_bcast(
                    dropout_mask_gmem, (*batch_pids, hi, qs, ks), layout=_TMEM
                )
                p_dropped = p * (dmask.astype(p.dtype) / (1.0 - dropout_rate))
              else:
                p_dropped = p

              with jax.named_scope("write qk_tmem"):
                plgpu.async_store_tmem(
                    p_tmem.at[si], p_dropped.astype(p_tmem.dtype)
                )
                mgpu_lib.tcgen05_wait_st()
                mgpu_lib.tcgen05_fence_before_thread_sync()
                if collective:  # Not all threads arrive on the barrier.
                  mgpu_lib.warpgroup_barrier()
                plgpu.barrier_arrive(p_produced.at[si])
            return m_scale, m_i, l_i

          m_scale, m_i, l_i = lax.fori_loop(lb, ub, kv_loop, (m_i, m_i, l_i))

          if li_smem is not None:
            mgpu_lib.bar_sync(_L_CONSUMED, num_threads=256)
            li_smem[...] = l_i
            mgpu_lib.bar_arrive(_L_PRODUCED, num_threads=256)

          if return_residuals:
            if (
                use_stable_softmax
                and normalize_output
                and (rescale_threshold != 1.0)
            ):
              exp = jnp.exp2 if use_base2 else jnp.exp
              m_valid = (not has_mask) | (m_i != -jnp.inf)
              alpha = jnp.where(m_valid, exp(m_scale - m_i), 1.0)
              l_i *= alpha
            if use_base2:
              m_i *= 1 / math.log2(math.e)
            for residual, gmem_ref in zip(
                (m_i, l_i), residual_gmems, strict=True
            ):
              if jax.__version_info__ >= (0, 11, 3):
                plgpu.store(
                    gmem_ref.at[*batch_pids, hi, qs],
                    residual.astype(gmem_ref.dtype),
                    optimized=False,
                )
              else:
                gmem_ref.at[*batch_pids, hi, qs].set(
                    residual.astype(gmem_ref.dtype)
                )

      @pl.when(wg == _SCALE_WG)
      def scale_wg():
        plgpu.set_max_registers(160, action="decrease")

        @pl.when(loop_info.local_index == 0)
        def prologue():
          mgpu_lib.bar_arrive(_L_CONSUMED, num_threads=256)

        for i in range(num_tma_splits):
          plgpu.barrier_arrive(
              acc_produced.at[i], predicate=jnp.asarray(ub > lb)
          )

        def two_in_flight(iterable):
          for a, _ in itertools.pairwise(itertools.chain(iterable, [None])):
            yield a

        @pl.loop(lb + 1, ub)
        def kv_loop(ki):
          si = lax.rem(prev_iters + ki - lb, alpha_smem.shape[0])
          plgpu.barrier_wait(pv_mma_produced)

          def no_rescale():
            for i in range(num_tma_splits):
              if collective:
                mgpu_lib.warpgroup_barrier()
              plgpu.barrier_arrive(acc_produced.at[i])

          if not use_stable_softmax:
            no_rescale()
            return

          mgpu_lib.bar_sync(_ALPHA_PRODUCED + si, num_threads=256)
          alpha = plgpu.load(alpha_smem.at[si], layout=_TMEM_ROW)
          needs_rescale = (
              (rescale_threshold == 1.0)
              | (alpha < rescale_threshold)
              | ((not normalize_output) & (ki == ub - 1))
          )

          per_warp_type = plgpu.ShapeDtypeStruct((), jnp.bool_, _WG_SPLAT)  # pyrefly: ignore[bad-argument-type]

          @plgpu.inline_mgpu(arg_types=(_TMEM_ROW,), return_type=per_warp_type)
          def warp_any(_, needs_rescale):
            regs_flat = needs_rescale.registers.flat
            thread_val = functools.reduce(arith.ori, regs_flat)
            thread_val = vector.extract(thread_val, [], [0])
            i32 = ir.IntegerType.get_signless(32)
            mask = arith.constant(i32, 0xFFFFFFFF)
            warp_val = nvvm.vote_sync(mask, thread_val, "any")
            return mgpu.FragmentedArray.splat(warp_val, (), is_signed=False)

          def rescale_acc():
            tile_d = 32

            def load_acc_tiles():
              for d_base in range(0, head_dim_out, tile_d):
                ds = pl.ds(d_base, min(tile_d, head_dim_out - d_base))
                yield ds, plgpu.async_load_tmem(
                    acc_tmem.at[:, ds], layout=_TMEM
                )

            acc_tiles = two_in_flight(load_acc_tiles())
            ds, acc = next(acc_tiles)
            for i in range(num_tma_splits):
              for _ in range(0, head_dim_out // num_tma_splits, tile_d):
                acc = jnp.where(
                    lax.broadcast_in_dim(needs_rescale, acc.shape, [0]),
                    acc * lax.broadcast_in_dim(alpha, acc.shape, [0]),
                    acc,
                )
                plgpu.async_store_tmem(acc_tmem.at[:, ds], acc)
                try:
                  ds, acc = next(acc_tiles)
                except StopIteration:
                  break

              mgpu_lib.tcgen05_wait_ld()
              mgpu_lib.tcgen05_wait_st()
              mgpu_lib.tcgen05_fence_before_thread_sync()
              if collective:  # Not all threads arrive on the barrier.
                mgpu_lib.warpgroup_barrier()
              plgpu.barrier_arrive(acc_produced.at[i])

          with jax.named_scope("rescale_acc"):
            rescale_warp = (rescale_threshold == 1.0) or warp_any(needs_rescale)
            lax.cond(rescale_warp, rescale_acc, no_rescale)

        with jax.named_scope("epilogue"):
          num_epi_slots, _, epi_tile_d = o_smem.shape
          num_d_tiles = head_dim_out // epi_tile_d
          o_gmem_ = o_gmem.at[*batch_pids, qs, hi]
          epi_slot_offset = loop_info.local_index * num_d_tiles

          def write_acc():
            if li_smem is None:
              l_rcp = lax.broadcast_in_dim(1.0, acc_tmem.shape, [])
            else:
              mgpu_lib.bar_sync(_L_PRODUCED, num_threads=256)
              l_i = plgpu.load(li_smem, layout=_TCGEN05_ROW)
              mgpu_lib.bar_arrive(_L_CONSUMED, num_threads=256)
              l_rcp = 1.0 / (l_i + float(jnp.finfo(jnp.float32).tiny))
              l_rcp = lax.broadcast_in_dim(l_rcp, acc_tmem.shape, [0])
            plgpu.barrier_wait(pv_mma_produced)

            def load_acc_tiles():
              for di in range(num_d_tiles):
                si = lax.rem(epi_slot_offset + di, num_epi_slots)
                ds = slice(di * epi_tile_d, (di + 1) * epi_tile_d)
                acc = plgpu.async_load_tmem(acc_tmem.at[:, ds], layout=_TCGEN05)
                yield ds, si, acc

            for ds, si, acc in two_in_flight(load_acc_tiles()):
              acc = (acc * l_rcp[:, ds]).astype(o_smem.dtype)
              plgpu.wait_smem_to_gmem(num_epi_slots - 1, wait_read_only=True)
              o_smem[si] = acc
              plgpu.commit_smem()
              plgpu.copy_smem_to_gmem(o_smem.at[si], o_gmem_.at[:, ds])

            mgpu_lib.tcgen05_wait_ld()
            mgpu_lib.tcgen05_fence_before_thread_sync()
            if collective:  # Not all threads arrive on the barrier.
              mgpu_lib.warpgroup_barrier()

          def write_zeros():
            if return_residuals:
              m_gmem, l_gmem = residual_gmems
              m_init = -jnp.inf if use_stable_softmax else 0.0
              m_gmem[*batch_pids, hi, qs] = jnp.full_like(
                  m_gmem.at[*batch_pids, hi, qs], m_init
              )
              l_gmem[*batch_pids, hi, qs] = jnp.zeros_like(
                  l_gmem.at[*batch_pids, hi, qs]
              )

            si = lax.rem(epi_slot_offset, num_epi_slots)
            plgpu.wait_smem_to_gmem(num_epi_slots - 1, wait_read_only=True)
            o_smem[si] = jnp.zeros_like(o_smem.at[si])
            plgpu.commit_smem()

            for di in range(num_d_tiles):
              ds = slice(di * epi_tile_d, (di + 1) * epi_tile_d)
              plgpu.copy_smem_to_gmem(
                  o_smem.at[si], o_gmem_.at[:, ds], commit_group=False
              )
            plgpu.commit_smem_to_gmem_group()

          lax.cond(ub > lb, write_acc, write_zeros)

      return prev_iters + lax.max(0, ub - lb)

    plgpu.wait_smem_to_gmem(0, wait_read_only=True)

  out_shape = [jax.ShapeDtypeStruct((*q.shape[:-1], head_dim_out), out_dtype)]
  if return_residuals:
    residuals_shape = (*batch, num_q_heads, num_q_tiles * block_q)
    out_shape += [jax.ShapeDtypeStruct(residuals_shape, jnp.float32)] * 2

  scratch_types = _get_scratch_types(
      q, k, v, out_dtype, config, normalize_output=normalize_output
  )

  compiler_params = plgpu.CompilerParams(
      approx_math=True,
      unsafe_no_auto_barriers=True,
      reduction_scratch_bytes=0,
  )

  if config.persistent == "static":
    maybe_persistent_kernel = mgpu_lib.static_scheduling_persistent_kernel
  elif not isinstance(config.persistent, bool):
    raise ValueError("config.persistent must be 'static' or True/False")
  elif config.persistent:
    maybe_persistent_kernel = mgpu_lib.dynamic_scheduling_persistent_kernel
  else:
    maybe_persistent_kernel = mgpu_lib.not_persistent_grid_loop_kernel

  grid = (*batch, num_q_heads, num_q_tiles)
  grid_names = (
      *(f"batch_{i}" for i in range(len(batch))),
      "heads",
      "q_tiles",
  )

  out, *residuals = maybe_persistent_kernel(
      kernel,
      out_type=out_shape,
      scratch_types=scratch_types,
      grid=grid,
      grid_names=grid_names,
      num_threads=3,
      thread_name="wg",
      cluster=(1 + collective,),
      cluster_names=("cluster",),
      compiler_params=compiler_params,
      kernel_name="flex_attention_sm100",
  )(q, k, v, score_mod_values, mask_mod_values, dropout_mask)

  out = out[..., :orig_q_seq_len, :, :orig_head_dim_out]
  residuals = tuple(res[..., :orig_q_seq_len] for res in residuals)
  return (out, residuals if residuals else None)
