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
"""Native Pallas Mosaic TPU FlashAttention."""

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
from tokamax._src.ops.attention import pallas_mosaic_tpu_kernel as fwd_kernel
from tokamax._src.ops.attention import pallas_mosaic_tpu_vjp

QArray = base.QArray
Residuals = base.Residuals
PagingInfo = base.PagingInfo
QKVLayout = common.QKVLayout
type Key = immutabledict.immutabledict[str, Any]

_MAX_AUTOTUNING_CONFIGS = 32
_FWD_TILE_TRIPLES = (
    (2048, 2048, 512),
    (2048, 2048, 256),
    (1024, 1024, 512),
    (1024, 1024, 256),
    (1024, 2048, 512),
    (1024, 2048, 256),
    (2048, 1024, 512),
    (1024, 512, 512),
    (512, 1024, 512),
    (512, 512, 512),
    (768, 768, 768),
    (512, 768, 768),
    (768, 768, 384),
    (384, 384, 384),
    (256, 256, 256),
    (128, 128, 128),
)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Configuration for native Pallas Mosaic TPU FlashAttention."""

  block_q: Annotated[
      int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)
  ] = 512
  block_kv: Annotated[
      int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)
  ] = 512
  block_kv_compute: (
      Annotated[int, pydantic.Field(multiple_of=common.NUM_LANES, gt=0)] | None
  ) = None
  block_b: Annotated[int, pydantic.Field(gt=0)] = 1
  q_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  k_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  v_layout: QKVLayout | int = QKVLayout.HEAD_DIM_MINOR
  fold_q_seq_len: bool | None = None
  use_experimental_scheduler: bool = True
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
        self.block_kv
        if self.block_kv_compute is None
        else self.block_kv_compute
    )
    if self.block_kv % bkv_c:
      raise ValueError(
          f"block_kv={self.block_kv} must be a multiple of"
          f" block_kv_compute={bkv_c}."
      )

  @property
  def effective_block_kv_compute(self) -> int:
    if self.block_kv_compute is None:
      return min(self.block_kv, 512)
    return self.block_kv_compute


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuFlashAttention(base.DotProductAttention[Config, Key]):
  """Native FlashAttention with Pallas Mosaic TPU."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          pallas_mosaic_tpu_vjp.PallasMosaicTpuFlashAttentionVjp(),
      )

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q: Float[Array | QArray, "*B T H D"],
      k: Float[Array | QArray, "*b t h D"],
      v: Float[Array | QArray, "*b t h d"],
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
  ) -> tuple[Float[Array, "*B T H d"], Residuals | None]:
    """Performs dot-product attention on TPU, optionally returning `(m, l)`."""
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
    orig_out_dtype = jnp.dtype(q.dtype)
    out, residuals = fwd_kernel.flash_attention_fwd(
        common.upcast_f16_if_needed(q),
        common.upcast_f16_if_needed(k),
        common.upcast_f16_if_needed(v),
        precision=precision,
        logits_scale=logits_scale,
        bias=common.upcast_f16_if_needed(bias),
        logits_soft_cap=logits_soft_cap,
        mask=mask,
        q_indices=q_indices,
        k_indices=k_indices,
        normalize_output=normalize_output,
        return_residuals=return_residuals,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_kv_compute=config.effective_block_kv_compute,
        block_b=config.block_b,
        q_layout=QKVLayout(config.q_layout),
        k_layout=QKVLayout(config.k_layout),
        v_layout=QKVLayout(config.v_layout),
        fold_q_seq_len=config.fold_q_seq_len,
        use_experimental_scheduler=config.use_experimental_scheduler,
        use_base2_exp=config.use_base2_exp,
    )
    if out.dtype != orig_out_dtype:
      out = out.astype(orig_out_dtype)
    return out, residuals

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q, k, v = ba.arguments["q"], ba.arguments["k"], ba.arguments["v"]
    bias, mask = ba.arguments.get("bias"), ba.arguments.get("mask")
    k_indices = ba.arguments.get("k_indices")
    norm_out = bool(ba.arguments.get("normalize_output", True))
    tpu_spec = common.get_tpu_spec()

    q_seq_len, num_q_heads, d_qk = q.shape[-3:]
    kv_seq_len, num_kv_heads, d_out = v.shape[-3:]
    group_size = num_q_heads // num_kv_heads
    b_total = max(1, math.prod(q.shape[:-3]))
    q_b, k_b, v_b = (
        1 if common.is_quantized(x) else common.kernel_elem_bytes(x.dtype)
        for x in (q, k, v)
    )
    out_b = common.kernel_elem_bytes(q.dtype)
    can_fold = mask is not None and common.can_fold_gqa(
        group_size,
        num_kv_heads=num_kv_heads,
        mask=mask,
        k_indices=k_indices,
        orig_q_len=q_seq_len,
        bias=bias,
    )
    fold_q = can_fold and q_seq_len < 512
    eff_g = group_size if fold_q else 1
    fq_pad = common.align_up(q_seq_len * eff_g, common.NUM_LANES)
    kv_pad = common.align_up(kv_seq_len, common.NUM_LANES)
    hm = QKVLayout.HEAD_DIM_MINOR
    _, _, d_qk_pad, d_out_pad = common.resolve_fwd_d_pad(
        q,
        k,
        v,
        orig_d_qk=d_qk,
        orig_d_out=d_out,
        eff_group_size=eff_g,
        q_layout=hm,
        k_layout=hm,
        v_layout=hm,
        tpu_spec=tpu_spec,
        normalize_output=norm_out,
    )
    bool_mask = getattr(mask, "bool_mask", None) if mask is not None else None
    bq_init = common.pick_tile(fq_pad, 128 if out_b == 4 else 512)
    bkv_init = common.pick_tile(kv_pad, 1024)
    bkv_c_init = bkv_init if out_b == 4 else min(bkv_init, 512)
    bq, bkv, bkv_c, _, _ = fwd_kernel.clamp_fwd_tiling(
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
        out_bytes=out_b,
        has_2d_bias=common.is_2d_aux(bias, eff_g),
        has_2d_mask=common.is_2d_aux(bool_mask, eff_g),
        bias_bytes=4 if bias is None else common.kernel_elem_bytes(bias.dtype),
        has_q_scale=common.is_quantized(q),
        has_k_scale=common.is_quantized(k),
        has_v_scale=common.is_quantized(v),
        return_residuals=bool(ba.arguments.get("return_residuals", False)),
        tpu_spec=tpu_spec,
    )
    return Config(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv_c,
        fold_q_seq_len=fold_q if group_size > 1 else None,
        use_experimental_scheduler=False,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q, k, v = ba.arguments["q"], ba.arguments["k"], ba.arguments["v"]
    bias, mask = ba.arguments.get("bias"), ba.arguments.get("mask")
    k_indices = ba.arguments.get("k_indices")
    norm_out = bool(ba.arguments.get("normalize_output", True))
    tpu_spec = common.get_tpu_spec()
    budget = int(tpu_spec.vmem_bytes * 0.78)

    heur = self._get_heuristics_config(ba)
    group_size = q.shape[-2] // k.shape[-2]
    b_total = max(1, math.prod(q.shape[:-3]))
    orig_d_qk, orig_d_out = q.shape[-1], v.shape[-1]
    max_d = max(orig_d_qk, orig_d_out)
    q_quant, k_quant, v_quant = (common.is_quantized(x) for x in (q, k, v))
    q_elem_b = 1 if q_quant else common.kernel_elem_bytes(q.dtype)
    k_elem_b = 1 if k_quant else common.kernel_elem_bytes(k.dtype)
    v_elem_b = 1 if v_quant else common.kernel_elem_bytes(v.dtype)
    out_elem_b = common.kernel_elem_bytes(q.dtype)
    is_f32_q = out_elem_b == 4

    can_fold = mask is not None and common.can_fold_gqa(
        group_size,
        num_kv_heads=k.shape[-2],
        mask=mask,
        k_indices=k_indices,
        orig_q_len=q.shape[-3],
        bias=bias,
    )
    can_unpad_sm_qk, can_unpad_sm_vo, can_sm_q, can_sm_v = (
        common.seq_minor_eligibility(
            orig_d_qk=orig_d_qk,
            orig_d_out=orig_d_out,
            tpu_spec=tpu_spec,
            normalize_output=norm_out,
            q_quant=q_quant,
            k_quant=k_quant,
            v_quant=v_quant,
        )
    )
    has_causal = (
        mask is not None and getattr(mask, "causal_mask", None) is not None
    )
    bool_mask = getattr(mask, "bool_mask", None) if mask is not None else None
    has_bcast_bias = bias is not None and (
        bias.ndim < q.ndim or math.prod(bias.shape[:-3]) == 1
    )
    bias_bytes = 4 if bias is None else common.kernel_elem_bytes(bias.dtype)
    ret_res = bool(ba.arguments.get("return_residuals", False))
    kv_pad = common.align_up(k.shape[-3], common.NUM_LANES)
    hm, sm = QKVLayout.HEAD_DIM_MINOR, QKVLayout.SEQ_MINOR
    cand_sched = not is_f32_q and (tpu_spec.generation >= 6 or not has_causal)

    def _fits(cand: Config) -> bool:
      bq_v, bkv_v = cand.block_q, cand.block_kv
      bkv_c_v, bb_v = cand.effective_block_kv_compute, cand.block_b
      if bb_v > 1 and bb_v > common.max_block_b(
          bq=bq_v,
          bkv=bkv_v,
          bkv_c=bkv_c_v,
          max_d=max_d,
          vmem_bytes=tpu_spec.vmem_bytes,
      ):
        return False
      eff_g = group_size if cand.fold_q_seq_len else 1
      _, _, d_qk_eff, d_out_eff = common.resolve_fwd_d_pad(
          q,
          k,
          v,
          orig_d_qk=orig_d_qk,
          orig_d_out=orig_d_out,
          eff_group_size=eff_g,
          q_layout=QKVLayout(cand.q_layout),
          k_layout=QKVLayout(cand.k_layout),
          v_layout=QKVLayout(cand.v_layout),
          tpu_spec=tpu_spec,
          normalize_output=norm_out,
      )
      has_scratch = (
          kv_pad > bkv_v
          or bkv_c_v < bkv_v
          or (tpu_spec.generation < 6 and bq_v * bkv_c_v >= 1024 * 1024)
      )
      return (
          fwd_kernel.estimate_fwd_vmem_bytes(
              bq=bq_v,
              bkv=bkv_v,
              bkv_c=bkv_c_v,
              block_b=bb_v,
              d_qk_pad=d_qk_eff,
              d_out_pad=d_out_eff,
              q_bytes=q_elem_b,
              k_bytes=k_elem_b,
              v_bytes=v_elem_b,
              out_bytes=out_elem_b,
              has_2d_bias=common.is_2d_aux(bias, eff_g),
              has_2d_mask=common.is_2d_aux(bool_mask, eff_g),
              bias_bytes=bias_bytes,
              bias_b_bcast=has_bcast_bias,
              has_q_scale=q_quant,
              has_k_scale=k_quant,
              has_v_scale=v_quant,
              return_residuals=ret_res,
              has_scratch=has_scratch,
          )
          <= budget
      )

    ordered: list[Config] = [heur]

    def _try_add(cand: Config, limit: int = _MAX_AUTOTUNING_CONFIGS) -> None:
      if len(ordered) < limit and cand not in ordered and _fits(cand):
        ordered.append(cand)

    fold_opts: tuple[bool | None, ...] = (
        ((True, False) if heur.fold_q_seq_len else (False, True))
        if (can_fold and q.shape[-3] >= 512)
        else (heur.fold_q_seq_len,)
    )
    cands_per_fold: list[list[Config]] = []
    for fold_opt in fold_opts:
      eff_g = group_size if fold_opt else 1
      fq_pad = common.align_up(q.shape[-3] * eff_g, common.NUM_LANES)
      has_2d_bias = common.is_2d_aux(bias, eff_g)
      b_cands = (
          [c for c in (16, 8, 4, 2, 1) if b_total % c == 0]
          if (has_2d_bias and has_bcast_bias and b_total > 1)
          else [1]
      )
      if can_unpad_sm_qk and eff_g == 1:
        v_sm = sm if (can_unpad_sm_vo or can_sm_v) else hm
        qkv_layouts = [(sm, sm, v_sm), (hm, hm, hm), (hm, sm, v_sm)]
      elif (
          norm_out
          and not has_2d_bias
          and orig_d_qk % common.NUM_LANES == 0
          and orig_d_out % common.NUM_LANES == 0
      ):
        qkv_layouts = (
            [(hm, sm, hm), (hm, hm, hm)]
            if tpu_spec.mxu_column_size >= 256
            else [(hm, hm, hm), (hm, sm, hm)]
        )
        if eff_g == 1 and can_sm_q:
          qkv_layouts.append((sm, hm, hm))
      else:
        qkv_layouts = [(hm, hm, hm)]

      triples = list(_FWD_TILE_TRIPLES)
      if not has_causal and kv_pad % 4096 == 0:
        triples = [
            (4096, 4096, 256),
            (2048, 4096, 512),
            (1024, 4096, 512),
        ] + triples
      if 1024 < fq_pad < 2048 and fq_pad == kv_pad:
        half, sub_c = fq_pad // 2, common.pick_div(kv_pad, (512, 256, 128))
        extra = [
            t
            for t in (
                (half, kv_pad, sub_c),
                (fq_pad, kv_pad, 256),
                (512, kv_pad, 512),
                (half, half, half),
            )
            if t[0] % common.NUM_LANES == 0 and t[1] % t[2] == 0
        ]
        triples = extra + triples
      elif fq_pad <= 1024 and kv_pad <= 2048:
        sub_c = (
            kv_pad
            if kv_pad <= 512
            else common.pick_div(kv_pad, (512, 256, 128))
        )
        triples.insert(0, (fq_pad, kv_pad, sub_c))
        if kv_pad <= 1024:
          if not has_causal and kv_pad > 512:
            triples.insert(1, (fq_pad, kv_pad, kv_pad))
          if has_causal and (kv_pad // 2) % common.NUM_LANES == 0:
            triples.insert(1, (fq_pad, kv_pad, kv_pad // 2))

      fold_cands: list[Config] = []
      for (bq, bkv, bkv_c), bb, (q_l, k_l, v_l) in itertools.product(
          triples, b_cands, qkv_layouts
      ):
        if bq > fq_pad or bkv > kv_pad or bkv_c > bkv or bkv % bkv_c != 0:
          continue
        if (fq_pad % bq != 0 and fq_pad < 1280) or (
            kv_pad % bkv != 0 and kv_pad < 1280
        ):
          continue
        if (fq_pad >= 1024 and bq < 256) or (kv_pad >= 1024 and bkv < 256):
          continue
        if (
            tpu_spec.generation == 5
            and bkv_c >= 1024
            and (q_l, k_l, v_l) == (hm, hm, hm)
        ):
          continue
        fold_cands.append(
            Config(
                block_q=bq,
                block_kv=bkv,
                block_kv_compute=bkv_c,
                block_b=bb,
                q_layout=q_l,
                k_layout=k_l,
                v_layout=v_l,
                fold_q_seq_len=fold_opt,
                use_experimental_scheduler=cand_sched,
            )
        )
      cands_per_fold.append(fold_cands)

    flat_cands = [
        cand
        for cand in itertools.chain.from_iterable(
            itertools.zip_longest(*cands_per_fold)
        )
        if cand is not None
    ]
    primary_cap = _MAX_AUTOTUNING_CONFIGS - (4 if not is_f32_q else 0)
    for cand in flat_cands:
      _try_add(cand, primary_cap)
      if len(ordered) >= primary_cap:
        break
    if not is_f32_q:
      for cand in list(ordered)[:6]:
        _try_add(
            dataclasses.replace(
                cand,
                use_experimental_scheduler=not cand.use_experimental_scheduler,
            )
        )
    for cand in flat_cands:
      _try_add(cand)
      if len(ordered) >= _MAX_AUTOTUNING_CONFIGS:
        break
    return set(ordered)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return mosaic_tpu.has_mosaic_tpu_support(device)
