# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""Native Pallas Mosaic TPU FlashAttention VJP."""

import dataclasses
import itertools
import math
from typing import Annotated, Any, ClassVar, override

import immutabledict
import jax
import jax.numpy as jnp
# pylint: disable=g-multiple-import,g-importing-member
from jaxtyping import Array, Bool, Float, Int

# pylint: enable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src import mosaic_tpu
from tokamax._src.ops import op
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_tpu_common as common
from tokamax._src.ops.attention import pallas_mosaic_tpu_vjp_kernel as kernel

QArray = base.QArray
QKVLayout = common.QKVLayout
Residuals = base.Residuals
PagingInfo = base.PagingInfo
type Key = immutabledict.immutabledict[str, Any]

_MAX_AUTOTUNING_CONFIGS = 20
_VJP_TILE_TRIPLES = (
    (2048, 2048, 512),
    (1024, 2048, 512),
    (1024, 4096, 512),
    (1024, 2048, 1024),
    (1024, 1024, 1024),
    (2048, 4096, 512),
    (512, 2048, 512),
    (1024, 1024, 512),
    (512, 1024, 512),
    (1024, 512, 512),
    (512, 512, 512),
    (768, 768, 768),
    (768, 768, 384),
    (384, 384, 384),
    (256, 512, 256),
    (256, 256, 256),
    (128, 128, 128),
)


def _cast_opt(x: jax.Array | None, dt: jnp.dtype | None) -> jax.Array | None:
  if x is None or dt is None or x.dtype == dt:
    return x
  return x.astype(dt)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Configuration for native Pallas Mosaic TPU FlashAttention VJP."""

  block_q_dkv: Annotated[
      int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)
  ] = 512
  block_kv_dkv: Annotated[
      int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)
  ] = 512
  block_kv_dkv_compute: (
      Annotated[int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)] | None
  ) = None
  block_b: Annotated[int, pydantic.Field(gt=0)] = 1
  q_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  k_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  v_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  use_experimental_scheduler: bool = False
  use_base2_exp: bool = True

  @pydantic.field_validator("q_layout", "k_layout", "v_layout", mode="before")
  @classmethod
  def _coerce_layout(cls, value: Any) -> Any:
    if isinstance(value, bool):
      raise ValueError(f"Expected QKVLayout or int, got bool {value!r}.")
    if isinstance(value, int):
      return QKVLayout(value)
    return value

  def __post_init__(self):
    bkv_c = (
        self.block_kv_dkv
        if self.block_kv_dkv_compute is None
        else self.block_kv_dkv_compute
    )
    if self.block_kv_dkv % bkv_c:
      raise ValueError(
          f"block_kv_dkv={self.block_kv_dkv} must be a multiple of"
          f" block_kv_dkv_compute={bkv_c}."
      )

  @property
  def effective_block_kv_compute(self) -> int:
    if self.block_kv_dkv_compute is None:
      return min(self.block_kv_dkv, 512)
    return self.block_kv_dkv_compute


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PallasMosaicTpuFlashAttentionVjp(
    base.DotProductAttentionVjp[Config, Key]
):
  """Native Pallas Mosaic TPU FlashAttention VJP implementation."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      residuals: Residuals,
      out: Float[Array, "*B T H d"],
      dout: Float[Array, "*B T H d"],
      q: Float[Array, "*B T H D"],
      k: Float[Array, "*b t h D"],
      v: Float[Array, "*b t h d"],
      *,
      precision: tuple[base.CanonicalPrecision, base.CanonicalPrecision],
      logits_dtype: jnp.dtype,
      logits_scale: float,
      bias: Float[Array, "*#B #H #T #t"] | None,
      logits_soft_cap: float | None,
      mask: base.Mask,
      dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
      dropout_rate: float,
      paging_info: PagingInfo | None,
      q_indices: Int[Array, "*#B #H T"] | None,
      k_indices: Int[Array, "*#b #h t"] | None,
      normalize_output: bool,
      return_residuals: bool,
      config: Config,
  ) -> tuple[base.DotProductAttentionGrads, None]:
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")
    if not normalize_output:
      raise NotImplementedError(
          "`normalize_output=False` is not supported in VJP."
      )
    if any(isinstance(x, QArray) for x in (q, k, v)):
      raise NotImplementedError("Quantized `QArray` is not supported in VJP.")

    common.validate_inputs(
        q,
        k,
        v,
        bias=bias,
        logits_dtype=logits_dtype,
        dropout_mask=dropout_mask,
        dropout_rate=dropout_rate,
        paging_info=paging_info,
        mask=mask,
        q_indices=q_indices,
        k_indices=k_indices,
    )
    q_dt, k_dt, v_dt = (
        jnp.dtype(q.dtype),
        jnp.dtype(k.dtype),
        jnp.dtype(v.dtype),
    )
    b_dt = None if bias is None else jnp.dtype(bias.dtype)
    grads = kernel.flash_attention_vjp(
        residuals=residuals,
        out=common.upcast_f16_if_needed(out),
        dout=common.upcast_f16_if_needed(dout),
        q=common.upcast_f16_if_needed(q),
        k=common.upcast_f16_if_needed(k),
        v=common.upcast_f16_if_needed(v),
        precision=precision,
        logits_scale=logits_scale,
        bias=common.upcast_f16_if_needed(bias),
        logits_soft_cap=logits_soft_cap,
        mask=mask,
        q_indices=q_indices,
        k_indices=k_indices,
        block_q=config.block_q_dkv,
        block_kv=config.block_kv_dkv,
        block_kv_compute=config.effective_block_kv_compute,
        block_b=config.block_b,
        q_layout=QKVLayout(config.q_layout),
        k_layout=QKVLayout(config.k_layout),
        v_layout=QKVLayout(config.v_layout),
        use_experimental_scheduler=config.use_experimental_scheduler,
        use_base2_exp=config.use_base2_exp,
    )
    dq = _cast_opt(grads["q"], q_dt)
    dk = _cast_opt(grads["k"], k_dt)
    dv = _cast_opt(grads["v"], v_dt)
    assert dq is not None and dk is not None and dv is not None
    return (
        base.DotProductAttentionGrads(
            q=dq, k=dk, v=dv, bias=_cast_opt(grads.get("bias"), b_dt)
        ),
        None,
    )

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q, k, v = ba.arguments["q"], ba.arguments["k"], ba.arguments["v"]
    dout = ba.arguments["dout"]
    bias, mask = ba.arguments.get("bias"), ba.arguments.get("mask")
    tpu_spec = common.get_tpu_spec()

    q_seq_len, num_q_heads, d_qk = q.shape[-3:]
    kv_seq_len, num_kv_heads, d_out = v.shape[-3:]
    group_size = num_q_heads // num_kv_heads
    fold_gqa = kernel.can_fold_vjp_gqa(
        q.shape,
        v.shape,
        bias=bias,
        mask=mask,
        k_indices=ba.arguments.get("k_indices"),
    )
    eff_g = group_size if fold_gqa else 1
    b_total = max(1, math.prod(q.shape[:-3]))
    fq_pad = common.align_up(q_seq_len * eff_g, common.NUM_LANES)
    kv_pad = common.align_up(kv_seq_len, common.NUM_LANES)
    hm = QKVLayout.HEAD_DIM_MINOR
    _, _, _, d_qk_pad, d_out_pad = common.resolve_vjp_layouts_and_d_pad(
        orig_d_qk=d_qk,
        orig_d_out=d_out,
        eff_group_size=eff_g,
        q_layout=hm,
        k_layout=hm,
        v_layout=hm,
        tpu_spec=tpu_spec,
    )
    q_b, k_b, v_b, do_b = (
        common.kernel_elem_bytes(x.dtype) for x in (q, k, v, dout)
    )
    has_2d_bias = common.is_2d_aux(bias, eff_g)
    bool_mask = getattr(mask, "bool_mask", None) if mask is not None else None
    bq_init = common.pick_tile(fq_pad, 128 if q_b == 4 else 512)
    bkv_init = common.pick_tile(kv_pad, 1024)
    bkv_c_init = bkv_init if q_b == 4 else min(bkv_init, 512)
    bq, bkv, bkv_c, _ = kernel.clamp_vjp_tiling(
        bq=bq_init,
        bkv=bkv_init,
        bkv_c=bkv_c_init,
        block_b=1,
        b_total=b_total,
        folded_q_len=q_seq_len * eff_g,
        orig_kv_len=kv_seq_len,
        d_qk_pad=d_qk_pad,
        d_out_pad=d_out_pad,
        q_bytes=q_b,
        k_bytes=k_b,
        v_bytes=v_b,
        do_bytes=do_b,
        has_2d_bias=has_2d_bias,
        bias_bytes=4 if bias is None else common.kernel_elem_bytes(bias.dtype),
        has_1d_bias=bias is not None and not has_2d_bias,
        has_2d_mask=common.is_2d_aux(bool_mask, eff_g),
        vmem_bytes=tpu_spec.vmem_bytes,
    )
    return Config(
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv_c,
        use_experimental_scheduler=False,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q, k, v = ba.arguments["q"], ba.arguments["k"], ba.arguments["v"]
    dout = ba.arguments["dout"]
    bias, mask = ba.arguments.get("bias"), ba.arguments.get("mask")
    tpu_spec = common.get_tpu_spec()
    budget = int(tpu_spec.vmem_bytes * 0.68)

    heur = self._get_heuristics_config(ba)
    fold_gqa = kernel.can_fold_vjp_gqa(
        q.shape,
        v.shape,
        bias=bias,
        mask=mask,
        k_indices=ba.arguments.get("k_indices"),
    )
    eff_group = (q.shape[-2] // k.shape[-2]) if fold_gqa else 1
    fq_pad = common.align_up(q.shape[-3] * eff_group, common.NUM_LANES)
    kv_pad = common.align_up(k.shape[-3], common.NUM_LANES)
    b_total = max(1, math.prod(q.shape[:-3]))
    orig_d_qk, orig_d_out = q.shape[-1], v.shape[-1]
    max_d = max(orig_d_qk, orig_d_out)

    has_2d_bias = common.is_2d_aux(bias, eff_group)
    has_1d_bias = bias is not None and not has_2d_bias
    bias_bytes = 4 if bias is None else common.kernel_elem_bytes(bias.dtype)
    bool_mask = getattr(mask, "bool_mask", None) if mask is not None else None
    has_2d_mask = common.is_2d_aux(bool_mask, eff_group)
    has_bcast_bias = (
        bias is not None
        and has_2d_bias
        and b_total > 1
        and (bias.ndim < q.ndim or math.prod(bias.shape[:-3]) == 1)
    )
    b_cands = (
        [c for c in (16, 8, 4, 2, 1) if b_total % c == 0]
        if has_bcast_bias
        else [1]
    )
    q_bytes, k_bytes, v_bytes, do_bytes = (
        common.kernel_elem_bytes(x.dtype) for x in (q, k, v, dout)
    )
    is_f32_q = q_bytes == 4
    cand_sched = tpu_spec.generation >= 6 and not is_f32_q

    def _fits(
        bq_v: int,
        bkv_v: int,
        bkv_c_v: int,
        bb_v: int,
        d_qk_v: int,
        d_out_v: int,
    ) -> bool:
      if bb_v > 1 and bb_v > common.max_block_b(
          bq=bq_v,
          bkv=bkv_v,
          bkv_c=bkv_c_v,
          max_d=max_d,
          vmem_bytes=tpu_spec.vmem_bytes,
          is_vjp=True,
      ):
        return False
      return (
          kernel.estimate_vjp_vmem_bytes(
              bq=bq_v,
              bkv=bkv_v,
              bkv_c=bkv_c_v,
              block_b=bb_v,
              d_qk_pad=d_qk_v,
              d_out_pad=d_out_v,
              q_bytes=q_bytes,
              k_bytes=k_bytes,
              v_bytes=v_bytes,
              do_bytes=do_bytes,
              has_2d_bias=has_2d_bias,
              bias_bytes=bias_bytes,
              has_1d_bias=has_1d_bias,
              bias_b_bcast=has_bcast_bias,
              has_2d_mask=has_2d_mask,
              single_tile=(bq_v == fq_pad and bkv_v == kv_pad),
          )
          <= budget
      )

    configs: list[Config] = [heur]

    triples = list(_VJP_TILE_TRIPLES)
    if tpu_spec.generation < 6:
      triples = [
          (1024, 2048, 256),
          (1024, 1024, 256),
          (512, 2048, 256),
          (2048, 2048, 256),
      ] + triples
    if fq_pad <= 1024 and kv_pad <= 1024:
      sub_c = (
          kv_pad if kv_pad <= 512 else common.pick_div(kv_pad, (512, 256, 128))
      )
      triples.insert(0, (fq_pad, kv_pad, sub_c))

    hm, sm = QKVLayout.HEAD_DIM_MINOR, QKVLayout.SEQ_MINOR
    can_unpad_sm_qk, can_unpad_sm_vo, _, _ = common.seq_minor_eligibility(
        orig_d_qk=orig_d_qk, orig_d_out=orig_d_out, tpu_spec=tpu_spec
    )
    layout_triples = [(hm, hm, hm)]
    if (
        can_unpad_sm_qk
        and eff_group == 1
        and (orig_d_qk > common.NUM_LANES or not is_f32_q)
    ):
      v_lay = (
          sm
          if (can_unpad_sm_vo and not is_f32_q and q.shape[-2] == k.shape[-2])
          else hm
      )
      layout_triples.insert(0, (sm, sm, v_lay))
    layout_opts = []
    for lay in layout_triples:
      _, _, _, d_qk_v, d_out_v = common.resolve_vjp_layouts_and_d_pad(
          orig_d_qk=orig_d_qk,
          orig_d_out=orig_d_out,
          eff_group_size=eff_group,
          q_layout=lay[0],
          k_layout=lay[1],
          v_layout=lay[2],
          tpu_spec=tpu_spec,
      )
      layout_opts.append((lay, d_qk_v, d_out_v))

    cands: list[Config] = []
    for (bq, bkv, bkv_c), bb, (lay, d_qk_v, d_out_v) in itertools.product(
        triples, b_cands, layout_opts
    ):
      if bq > fq_pad or bkv > kv_pad or bkv_c > bkv or bkv % bkv_c != 0:
        continue
      if (fq_pad % bq != 0 and fq_pad < 1280) or (
          kv_pad % bkv != 0 and kv_pad < 1280
      ):
        continue
      if (fq_pad >= 1024 and bq < 256) or (kv_pad >= 1024 and bkv < 256):
        continue
      if bb > 1 and (
          (fq_pad >= 256 and bq < 256) or (kv_pad >= 256 and bkv < 256)
      ):
        continue
      if not _fits(bq, bkv, bkv_c, bb, d_qk_v, d_out_v):
        continue
      cands.append(
          Config(
              block_q_dkv=bq,
              block_kv_dkv=bkv,
              block_kv_dkv_compute=bkv_c,
              block_b=bb,
              q_layout=lay[0],
              k_layout=lay[1],
              v_layout=lay[2],
              use_experimental_scheduler=cand_sched,
          )
      )

    primary_cap = _MAX_AUTOTUNING_CONFIGS - (4 if cand_sched else 0)
    for cfg in cands:
      if cfg not in configs:
        configs.append(cfg)
        if len(configs) >= primary_cap:
          break
    if cand_sched:
      for cfg in list(configs)[:4]:
        alt = dataclasses.replace(
            cfg, use_experimental_scheduler=not cfg.use_experimental_scheduler
        )
        if alt not in configs and len(configs) < _MAX_AUTOTUNING_CONFIGS:
          configs.append(alt)
    for cfg in cands:
      if cfg not in configs and len(configs) < _MAX_AUTOTUNING_CONFIGS:
        configs.append(cfg)
    return set(configs)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return mosaic_tpu.has_mosaic_tpu_support(device)
