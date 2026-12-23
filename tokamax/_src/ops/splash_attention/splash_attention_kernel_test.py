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

from collections.abc import Callable
import dataclasses
import functools
import math
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis as hp
import hypothesis.strategies as hps
import jax
from jax import random
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import base
from tokamax._src.ops.splash_attention import splash_attention_kernel as splash
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib
from tokamax._src.ops.splash_attention import splash_attention_test_utils as test_utils

jax.config.parse_flags_with_absl()


hp.settings.register_profile(
    name="deterministic",
    database=None,
    derandomize=True,
    deadline=None,
    max_examples=15,
    print_blob=False,
    verbosity=hp.Verbosity.normal,
)
hp.settings.load_profile(name="deterministic")

partial = functools.partial
type Draw = hps.DrawFn

ALL_QUANT_STRATEGIES = (
    base.QuantizationStrategy.UNQUANTIZED,
    base.QuantizationStrategy.CAST,
    base.QuantizationStrategy.PER_TENSOR,
    base.QuantizationStrategy.PER_AXIS,
)


@dataclasses.dataclass
class ModelConfig:
  q_seq_len: int
  kv_seq_len: int
  num_q_heads: int
  num_kv_heads: int
  head_dim_qk: int
  head_dim_v: int
  dtype: np.dtype


@hps.composite
def segment_ids_strategy(draw, seq_len: int) -> base.SegmentIds:
  boundaries = hps.sets(hps.integers(1, seq_len - 1), min_size=1, max_size=4)
  bounds = sorted(draw(boundaries))
  ids_array = np.empty((seq_len,), dtype=np.int32)
  for i, (start, end) in enumerate(zip((0, *bounds), (*bounds, seq_len))):
    # Not sure why, but short segments can trip things up
    if end - start < 2:
      end = start + 2
    ids_array[start:end] = i
  return base.SegmentIds(jnp.asarray(ids_array), jnp.asarray(ids_array))


def seed_strategy() -> hps.SearchStrategy[int]:
  return hps.integers(min_value=0, max_value=4)


def quant_mode_strategy() -> hps.SearchStrategy[base.QuantizationStrategy]:
  """Draws a quantization strategy, rather than sweeping all of them."""
  return hps.sampled_from(ALL_QUANT_STRATEGIES)


class Mask:

  def get_mask(self) -> mask_lib.Mask:
    raise NotImplementedError()


def full_mask_strategy(
    q_seq_len: int, kv_seq_len: int
) -> hps.SearchStrategy[Mask]:
  return hps.just(FullMask(q_seq_len, kv_seq_len))


@dataclasses.dataclass
class SplitMask(Mask):
  q_seq_len: int
  kv_seq_len: int

  def get_mask(self) -> mask_lib.Mask:
    mask = np.ones((self.q_seq_len, self.kv_seq_len)).astype(np.bool_)
    mask[:, mask.shape[1] // 2 :] = False
    return mask_lib.NumpyMask(mask)


def split_mask_strategy(
    q_seq_len: int, kv_seq_len: int
) -> hps.SearchStrategy[Mask]:
  return hps.just(SplitMask(q_seq_len, kv_seq_len))


@dataclasses.dataclass
class FullMask(Mask):
  q_seq_len: int
  kv_seq_len: int

  def get_mask(self) -> mask_lib.Mask:
    return mask_lib.FullMask((self.q_seq_len, self.kv_seq_len))


def causal_mask_strategy(
    q_seq_len: int, kv_seq_len: int
) -> hps.SearchStrategy[Mask]:
  return hps.just(CausalMask(q_seq_len, kv_seq_len))


@dataclasses.dataclass
class CausalMask(Mask):
  q_seq_len: int
  kv_seq_len: int

  def get_mask(self) -> mask_lib.Mask:
    return mask_lib.CausalMask((self.q_seq_len, self.kv_seq_len))


@dataclasses.dataclass
class LocalAttentionMask(Mask):
  seq_len: int
  left: int | None
  right: int | None
  offset: int

  def get_mask(self) -> mask_lib.Mask:
    mask = mask_lib.LocalMask(
        (self.seq_len, self.seq_len),
        (self.left, self.right),
        offset=self.offset,
    )
    # Make sure that no row is full of zeros as this is leads to undefined
    # softmax.
    diagonal = mask_lib.NumpyMask(np.identity(self.seq_len, dtype=np.bool_))
    return mask | diagonal


@hps.composite
def local_attention_mask_strategy(draw: Draw, seq_len: int) -> Mask:
  left_window = draw(
      hps.one_of(hps.none(), hps.integers(min_value=0, max_value=seq_len))
  )
  right_window = draw(
      hps.one_of(hps.none(), hps.integers(min_value=0, max_value=seq_len))
  )
  offset = draw(hps.integers(min_value=-seq_len, max_value=seq_len - 1))
  return LocalAttentionMask(seq_len, left_window, right_window, offset=offset)


@dataclasses.dataclass
class RandomMask(Mask):
  q_seq_len: int
  kv_seq_len: int
  sparsity: float
  seed: int

  def get_mask(self) -> mask_lib.Mask:
    mask = mask_lib.make_random_mask(
        (self.q_seq_len, self.kv_seq_len), self.sparsity, self.seed
    )
    # Make sure that no row is full of zeros as this is leads to undefined
    # softmax.
    mask[:, 0] = True

    return mask_lib.NumpyMask(mask)


@hps.composite
def random_mask_strategy(draw: Draw, q_seq_len: int, kv_seq_len: int) -> Mask:
  rand = draw(hps.randoms())
  seed = rand.randint(0, 2**32 - 1)
  sparsity = rand.uniform(0.01, 0.5)
  return RandomMask(q_seq_len, kv_seq_len, sparsity, seed)


@dataclasses.dataclass
class ComposeMask(Mask):
  left: Mask
  right: Mask
  op: Callable[[mask_lib.Mask, mask_lib.Mask], mask_lib.Mask]

  def get_mask(self) -> mask_lib.Mask:
    return self.op(self.left.get_mask(), self.right.get_mask())


@hps.composite
def compose_mask_strategy(draw: Draw, q_seq_len: int, kv_seq_len: int) -> Mask:
  mask1 = draw(mask_strategy(q_seq_len, kv_seq_len))
  mask2 = draw(mask_strategy(q_seq_len, kv_seq_len))
  op = draw(
      hps.one_of(hps.just(mask_lib.LogicalOr), hps.just(mask_lib.LogicalAnd))
  )
  return ComposeMask(mask1, mask2, op)


@hps.composite
def mask_strategy(draw: Draw, q_seq_len: int, kv_seq_len: int) -> Mask:
  oneof = [
      causal_mask_strategy(q_seq_len, kv_seq_len),
      full_mask_strategy(q_seq_len, kv_seq_len),
      split_mask_strategy(q_seq_len, kv_seq_len),
      random_mask_strategy(q_seq_len, kv_seq_len),
      # TODO Composing masks creates masks that produce minor numerical
      # differences. We should investigate this in the future.
      # compose_mask_strategy(q_seq_len, kv_seq_len),
  ]

  if q_seq_len == kv_seq_len:
    oneof.append(local_attention_mask_strategy(q_seq_len))

  return draw(hps.one_of(oneof))


@hps.composite
def model_config_strategy(draw: Draw) -> ModelConfig:
  q_seq_len = draw(hps.sampled_from([1024, 2048, 4096]))
  kv_seq_len = draw(hps.sampled_from([1024, 2048, 4096]))
  head_dim_qk, head_dim_v = draw(
      hps.sampled_from(
          [(64, 128), (64, 64), (128, 128), (256, 256), (192, 128)]
      )
  )
  if q_seq_len >= 4096 and kv_seq_len >= 4096:
    dtype = np.dtype("float32")
  else:
    dtype = draw(
        hps.sampled_from([np.dtype("float32"), np.dtype(jnp.bfloat16)])
    )

  num_q_heads, num_kv_heads = draw(
      hps.sampled_from([(1, 1), (2, 2), (4, 1), (8, 4), (6, 2)])
  )
  return ModelConfig(
      q_seq_len,
      kv_seq_len,
      num_q_heads,
      num_kv_heads,
      head_dim_qk,
      head_dim_v,
      dtype,
  )


def check_mask_no_empty_rows(
    mask: mask_lib.Mask, segment_ids: splash.SegmentIds | None
):
  effective_mask = np.array(mask[:, :])

  if segment_ids is not None:
    segment_mask = segment_ids.q[:, None] == segment_ids.kv[None, :]
    effective_mask = effective_mask & segment_mask

  hp.assume(np.all(np.any(effective_mask, axis=1)))


@hps.composite
def block_sizes_strategy(
    draw: Draw,
    q_seq_len: int,
    kv_seq_len: int,
    include_bwd_blocks: bool = False,
) -> splash.SplashConfig:
  all_block_shapes = [128, 256, 512]
  q_layout = draw(hps.sampled_from(splash.QKVLayout))
  k_layout = draw(hps.sampled_from(splash.QKVLayout))
  v_layout = draw(hps.sampled_from(splash.QKVLayout))
  layouts = dict(q_layout=q_layout, k_layout=k_layout, v_layout=v_layout)
  q_valid_block_shapes = [bs for bs in all_block_shapes if bs <= q_seq_len]
  kv_valid_block_shapes = [bs for bs in all_block_shapes if bs <= kv_seq_len]
  bq, bkv = (
      draw(hps.sampled_from(q_valid_block_shapes)),
      draw(hps.sampled_from(kv_valid_block_shapes)),
  )
  bkv_compute = draw(
      hps.sampled_from([None, *[b for b in kv_valid_block_shapes if b <= bkv]])
  )
  if not include_bwd_blocks:
    return splash.SplashConfig(
        block_q=bq, block_kv=bkv, block_kv_compute=bkv_compute, **layouts
    )
  all_block_shapes = [128, 256]
  q_valid_block_shapes = [bs for bs in all_block_shapes if bs <= q_seq_len]
  kv_valid_block_shapes = [bs for bs in all_block_shapes if bs <= kv_seq_len]
  bq_dkv, bkv_dkv = (
      draw(hps.sampled_from(q_valid_block_shapes)),
      draw(hps.sampled_from(kv_valid_block_shapes)),
  )
  block_kv_dkv_compute = draw(
      hps.sampled_from(
          [None, *[b for b in kv_valid_block_shapes if b <= bkv_dkv]]
      )
  )
  return splash.SplashConfig(
      block_q=bq,
      block_kv=bkv,
      block_kv_compute=bkv_compute,
      block_q_dkv=bq_dkv,
      block_kv_dkv=bkv_dkv,
      block_kv_dkv_compute=block_kv_dkv_compute,
      **layouts,
  )


def _generate_inputs(
    data,
    config: ModelConfig,
    is_mqa: bool,
    is_segmented: bool,
    use_sinks: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    splash.SegmentIds | None,
    jax.Array,
]:
  seed = data.draw(seed_strategy())
  key = random.key(seed)
  k1, k2, k3, k_sinks, k_do = random.split(key, 5)

  q_shape = (config.num_q_heads, config.q_seq_len, config.head_dim_qk)
  if is_mqa:
    k_shape = (config.kv_seq_len, config.head_dim_qk)
    v_shape = (config.kv_seq_len, config.head_dim_v)
  else:
    k_shape = (config.num_kv_heads, config.kv_seq_len, config.head_dim_qk)
    v_shape = (config.num_kv_heads, config.kv_seq_len, config.head_dim_v)

  q = random.uniform(k1, q_shape, dtype=config.dtype)
  k = random.uniform(k2, k_shape, dtype=config.dtype)
  v = random.uniform(k3, v_shape, dtype=config.dtype)

  sinks = None
  if use_sinks:
    sinks = random.uniform(k_sinks, (config.num_q_heads,), dtype=config.dtype)

  segment_ids = None
  if is_segmented:
    hp.assume(config.q_seq_len == config.kv_seq_len)
    segment_ids = data.draw(segment_ids_strategy(config.q_seq_len))

  o_shape = (config.num_q_heads, config.q_seq_len, config.head_dim_v)
  do = random.uniform(k_do, o_shape, dtype=config.dtype)
  return (q, k, v, sinks, segment_ids, do)


def compute_nmse(actual: jax.Array, desired: jax.Array) -> jax.Array:
  actual_f32 = actual.astype(jnp.float32)
  desired_f32 = desired.astype(jnp.float32)
  error_energy = jnp.sum((actual_f32 - desired_f32) ** 2)
  ref_energy = jnp.sum(desired_f32**2)
  return error_energy / (ref_energy + 1e-12)


def attn_logits_soft_cap_strategy() -> hps.SearchStrategy[float | None]:
  return hps.one_of(hps.just(None), hps.floats(min_value=1.0, max_value=50.0))


def _dequantize(x: jax.Array, scales: jax.Array | None) -> jax.Array:
  x_f32 = x.astype(jnp.float32)
  return x_f32 * scales.astype(jnp.float32) if scales is not None else x_f32


def _run_bwd_quantized_case(
    test_case: test_utils.SplashAttentionTestCase,
    *,
    is_mqa: bool,
    q_quant_mode: base.QuantizationStrategy,
    k_quant_mode: base.QuantizationStrategy,
    v_quant_mode: base.QuantizationStrategy,
    p_fwd_quant_mode: base.QuantizationStrategy = base.QuantizationStrategy.UNQUANTIZED,
    p_bwd_quant_mode: base.QuantizationStrategy = (
        base.QuantizationStrategy.UNQUANTIZED
    ),
    do_dp_quant_mode: base.QuantizationStrategy = (
        base.QuantizationStrategy.UNQUANTIZED
    ),
    do_dv_quant_mode: base.QuantizationStrategy = (
        base.QuantizationStrategy.UNQUANTIZED
    ),
    ds_dq_quant_mode: base.QuantizationStrategy = (
        base.QuantizationStrategy.UNQUANTIZED
    ),
    ds_dk_quant_mode: base.QuantizationStrategy = (
        base.QuantizationStrategy.UNQUANTIZED
    ),
    q_layout: splash.QKVLayout = splash.QKVLayout.HEAD_DIM_MINOR,
    k_layout: splash.QKVLayout = splash.QKVLayout.HEAD_DIM_MINOR,
    v_layout: splash.QKVLayout = splash.QKVLayout.HEAD_DIM_MINOR,
    head_dim_qk: int = 128,
    head_dim_v: int = 128,
    use_base2_exp: bool = False,
    save_residuals: bool = False,
    dq_reduction_steps: int | None = None,
    diag_band_skip: bool = False,
    is_dynamic_mask: bool = False,
    is_segmented: bool = False,
    reuse_q_for_dk: bool = False,
    o_tol: float = 1e-2,
    bwd_tol: float = 2e-2,
):
  seq_len = 512
  block = 256 if diag_band_skip else 128
  num_q_heads = 4
  num_kv_heads = 1 if is_mqa else 2

  k1, k2, k3, k4 = random.split(random.key(0), 4)
  q = (
      random.normal(k1, (num_q_heads, seq_len, head_dim_qk))
      / np.sqrt(head_dim_qk)
  ).astype(jnp.bfloat16)
  k_shape = (
      (seq_len, head_dim_qk) if is_mqa else (num_kv_heads, seq_len, head_dim_qk)
  )
  v_shape = (
      (seq_len, head_dim_v) if is_mqa else (num_kv_heads, seq_len, head_dim_v)
  )
  k = random.normal(k2, k_shape).astype(jnp.bfloat16)
  v = random.normal(k3, v_shape).astype(jnp.bfloat16)
  do = random.normal(k4, (num_q_heads, seq_len, head_dim_v)).astype(
      jnp.bfloat16
  )

  def _quantize_inputs(q_in, k_in, v_in):
    if reuse_q_for_dk:
      q_dk, q_dk_scales = None, None
    else:
      q_dk, q_dk_scales = base.apply_quantization(
          q_in,
          quant_dtype=jnp.float8_e4m3fn,
          strategy=q_quant_mode,
          contract_axis=-2,
      )
    q_fwd, q_scales = base.apply_quantization(
        q_in,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=q_quant_mode,
        contract_axis=-1,
        apply_log2e_scaling=use_base2_exp,
    )
    k_dq, k_dq_scales = base.apply_quantization(
        k_in,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=k_quant_mode,
        contract_axis=-2,
    )
    k_fwd, k_scales = base.apply_quantization(
        k_in,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=k_quant_mode,
        contract_axis=-1,
    )
    v_dp, v_dp_scales = base.apply_quantization(
        v_in,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=v_quant_mode,
        contract_axis=-1,
    )
    v_fwd, v_scales = base.apply_quantization(
        v_in,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=v_quant_mode,
        contract_axis=-2,
    )
    return (
        q_fwd,
        q_scales,
        q_dk,
        q_dk_scales,
        k_fwd,
        k_scales,
        k_dq,
        k_dq_scales,
        v_fwd,
        v_scales,
        v_dp,
        v_dp_scales,
    )

  mask: Any = mask_lib.CausalMask(shape=(seq_len, seq_len))
  mask_arr = jnp.array(mask[:, :])
  if is_dynamic_mask:
    mask = mask_arr

  segment_ids = None
  if is_segmented:
    seg = jnp.concatenate([
        jnp.zeros(200, dtype=jnp.int32),
        jnp.ones(seq_len - 200, dtype=jnp.int32),
    ])
    segment_ids = splash.SegmentIds(q=seg, kv=seg)

  config = splash.SplashConfig(
      block_q=block,
      block_kv=block,
      block_kv_compute=block,
      block_q_dkv=block,
      block_kv_dkv=block,
      block_kv_dkv_compute=block,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      use_fused_bwd_kernel=True,
      use_base2_exp=use_base2_exp,
      q_prescaled_log2e=use_base2_exp,
      dq_reduction_steps=dq_reduction_steps,
      qk_diag_skip=diag_band_skip,
      diag_band_skip=diag_band_skip,
      qk_diag_grid=2,
      quant_config=splash.SplashQuantConfig(
          p_fwd=p_fwd_quant_mode,
          p_bwd=p_bwd_quant_mode,
          do_dp=do_dp_quant_mode,
          do_dv=do_dv_quant_mode,
          ds_dq=ds_dq_quant_mode,
          ds_dk=ds_dk_quant_mode,
      ),
      interpret=test_case.INTERPRET,
  )
  if is_mqa:
    make_mask_fn: Callable[..., Any] = (
        splash.make_dynamic_splash_mqa
        if is_dynamic_mask
        else splash.make_splash_mqa_single_device
    )
  else:
    make_mask_fn = (
        splash.make_dynamic_splash_mha
        if is_dynamic_mask
        else splash.make_splash_mha_single_device
    )
  attn = make_mask_fn(mask, config=config, save_residuals=save_residuals)

  def attn_fn(q_in, k_in, v_in, seg_ids, sinks):
    (
        q_fwd,
        q_scales,
        q_dk,
        q_dk_scales,
        k_fwd,
        k_scales,
        k_dq,
        k_dq_scales,
        v_fwd,
        v_scales,
        v_dp,
        v_dp_scales,
    ) = _quantize_inputs(q_in, k_in, v_in)
    return attn(
        q_fwd,
        k_fwd,
        v_fwd,
        seg_ids,
        sinks,
        q_scales=q_scales,
        k_scales=k_scales,
        v_scales=v_scales,
        q_dk=q_dk,
        q_dk_scales=q_dk_scales,
        k_dq=k_dq,
        k_dq_scales=k_dq_scales,
        v_dp=v_dp,
        v_dp_scales=v_dp_scales,
    )

  stats = None
  if save_residuals:
    (o, stats), attn_vjp = jax.vjp(attn_fn, q, k, v, segment_ids, None)
    do_bwd = do.astype(o.dtype)
    cotangents: Any = (do_bwd, jax.tree.map(jnp.zeros_like, stats))
  else:
    o, attn_vjp = jax.vjp(attn_fn, q, k, v, segment_ids, None)
    do_bwd = do.astype(o.dtype)
    cotangents = do_bwd
  dq, dk, dv, _, _ = attn_vjp(cotangents)

  (
      q_fwd,
      q_scales,
      q_dk,
      q_dk_scales,
      k_fwd,
      k_scales,
      k_dq,
      k_dq_scales,
      v_fwd,
      v_scales,
      v_dp,
      v_dp_scales,
  ) = _quantize_inputs(q, k, v)
  do_dp, do_dp_scales = base.apply_quantization(
      do_bwd,
      quant_dtype=jnp.float8_e4m3fn,
      strategy=do_dp_quant_mode,
      contract_axis=-1,
  )
  do_dv, do_dv_scales = base.apply_quantization(
      do_bwd,
      quant_dtype=jnp.float8_e4m3fn,
      strategy=do_dv_quant_mode,
      contract_axis=-2,
  )
  # Divide by LOG2E to undo the pre-scaling on q_fwd; base.attention_reference
  # uses natural exp and does not apply log2e scaling.
  q_dequant = _dequantize(q_fwd, q_scales) / (
      splash.LOG2E if use_base2_exp else 1.0
  )
  k_dequant = _dequantize(k_fwd, k_scales)
  v_dequant = _dequantize(v_fwd, v_scales)
  o_ref, stats_ref = base.attention_reference(
      q_dequant,
      k_dequant,
      v_dequant,
      mask_arr,
      segment_ids,
      None,
      is_mqa=is_mqa,
      save_residuals=True,
  )
  dq_ref, dk_ref, dv_ref, _ = base.attention_reference_vjp(
      _dequantize(do_dp, do_dp_scales),
      q_dequant,
      k_dequant,
      _dequantize(v_dp, v_dp_scales),
      mask_arr,
      segment_ids,
      None,
      o.astype(jnp.float32),
      stats_ref["logsumexp"],
      is_mqa=is_mqa,
      backward_impl="flash",
      q_dk=q_dequant if q_dk is None else _dequantize(q_dk, q_dk_scales),
      k_dq=_dequantize(k_dq, k_dq_scales),
      do_dv=_dequantize(do_dv, do_dv_scales),
      cast_p=p_bwd_quant_mode == base.QuantizationStrategy.CAST,
  )

  test_case.assertLess(compute_nmse(o, o_ref), o_tol)
  if stats is not None:
    test_case.assertLess(
        compute_nmse(stats["logsumexp"], stats_ref["logsumexp"]), o_tol
    )
  test_case.assertLess(compute_nmse(dq, dq_ref), bwd_tol)
  test_case.assertLess(compute_nmse(dk, dk_ref), bwd_tol)
  test_case.assertLess(compute_nmse(dv, dv_ref), bwd_tol)


@test_utils.thread_unsafe_test_class()  # hypothesis is not thread safe
class SplashAttentionTest(test_utils.SplashAttentionTestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @parameterized.product(
      is_mqa=(False, True),
      is_segmented=(False, True),
      is_dynamic_mask=(False, True),
  )
  @hp.given(hps.data())
  def test_splash_attention(self, is_mqa, is_segmented, is_dynamic_mask, data):
    model_config = data.draw(model_config_strategy())
    q_seq_len, kv_seq_len = model_config.q_seq_len, model_config.kv_seq_len
    q, k, v, _, segment_ids, _ = _generate_inputs(
        data, model_config, is_mqa, is_segmented
    )
    attn_logits_soft_cap = data.draw(attn_logits_soft_cap_strategy())
    mask = data.draw(mask_strategy(q_seq_len, kv_seq_len)).get_mask()
    check_mask_no_empty_rows(mask, segment_ids)
    if is_dynamic_mask:
      mask = jnp.array(mask[:, :])
    config = data.draw(block_sizes_strategy(q_seq_len, kv_seq_len))
    config = dataclasses.replace(
        config,
        attn_logits_soft_cap=attn_logits_soft_cap,
        interpret=self.INTERPRET,
    )

    attn_ref = partial(base.attention_reference, is_mqa=is_mqa)
    if is_mqa:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mqa_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mqa
    else:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mha_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mha

    attn = make_mask_fn(mask, config=config)

    o = attn(q, k, v, segment_ids)
    o_ref = attn_ref(
        q.astype(np.float32),
        k.astype(np.float32),
        v.astype(np.float32),
        jnp.array(mask[:, :]),
        segment_ids,
        attn_logits_soft_cap=attn_logits_soft_cap,
    )
    self._assert_allclose(o, o_ref, atol=6e-3, rtol=3e-3)

  @parameterized.product(
      is_mqa=(False, True),
      is_segmented=(False, True),
      is_dynamic_mask=(False, True),
      use_base2_exp=(False, True),
      use_max_logit_estimate=(None, "const", "value_1d", "value_2d"),
      fuse_reciprocal=(True, False),
      use_sinks=(False, True),
  )
  @hp.given(hps.data())
  def test_splash_attention_fwd(self, is_mqa, is_segmented, is_dynamic_mask,
                                use_base2_exp, use_max_logit_estimate,
                                fuse_reciprocal, use_sinks, data):
    model_config = data.draw(model_config_strategy())
    q_seq_len, kv_seq_len = model_config.q_seq_len, model_config.kv_seq_len
    q, k, v, sinks, segment_ids, _ = _generate_inputs(
        data, model_config, is_mqa, is_segmented, use_sinks
    )
    attn_logits_soft_cap = data.draw(attn_logits_soft_cap_strategy())
    mask = data.draw(mask_strategy(q_seq_len, kv_seq_len)).get_mask()
    check_mask_no_empty_rows(mask, segment_ids)
    if is_dynamic_mask:
      mask = jnp.array(mask[:, :])
    config = data.draw(block_sizes_strategy(q_seq_len, kv_seq_len))
    if is_mqa:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mqa_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mqa
    else:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mha_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mha

    q_heads_per_kv_head = model_config.num_q_heads // model_config.num_kv_heads
    if (
        sinks is None
        and use_max_logit_estimate is None
        and q_heads_per_kv_head % 2 == 0
    ):
      num_stacked_q_heads = 2
    else:
      num_stacked_q_heads = 1

    config = dataclasses.replace(
        config,
        fuse_reciprocal=fuse_reciprocal,
        attn_logits_soft_cap=attn_logits_soft_cap,
        use_base2_exp=use_base2_exp,
        interpret=self.INTERPRET,
        num_stacked_q_heads=num_stacked_q_heads,
    )

    max_logit_value, max_val = None, 30.0
    if use_max_logit_estimate == "const":
      config = dataclasses.replace(config, max_logit_const=max_val)
    elif use_max_logit_estimate == "value_1d":
      max_logit_value = max_val * jnp.ones((1,), dtype=jnp.bfloat16)
    elif use_max_logit_estimate == "value_2d":
      max_logit_value = max_val * jnp.ones(
          (model_config.num_q_heads,), dtype=jnp.bfloat16
      )
    attn = make_mask_fn(mask, config=config, save_residuals=True)
    attn_ref = partial(
        base.attention_reference,
        is_mqa=is_mqa,
        save_residuals=True,
        attn_logits_soft_cap=attn_logits_soft_cap,
    )

    o, stats = attn(
        q, k, v, segment_ids, sinks, max_logit_value=max_logit_value
    )

    o_ref, stats_ref = attn_ref(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        jnp.array(mask[:, :]),
        segment_ids,
        sinks,
    )

    lse_tol = dict(atol=1e-3, rtol=3e-3)
    max_logits_tol = dict(atol=1e-3, rtol=4e-3)
    if use_sinks:
      o_tol = dict(atol=8e-3, rtol=5e-3)
      lse_tol["rtol"] = 5e-3
    elif (use_base2_exp or use_max_logit_estimate is not None
          or not fuse_reciprocal):
      o_tol = dict(atol=8e-3, rtol=3e-3)
    else:
      o_tol = dict(atol=4e-3, rtol=3e-3)

    self._assert_allclose(o, o_ref, **o_tol)
    self._assert_allclose(stats["logsumexp"],
                          stats_ref["logsumexp"], **lse_tol)
    if use_max_logit_estimate is None:
      self._assert_allclose(stats["max_logits"],
                            stats_ref["max_logits"], **max_logits_tol)

  @parameterized.product(
      is_mqa=(False, True),
      attn_logits_soft_cap=(None,),
      use_base2_exp=(False, True),
  )
  @hp.given(hps.data())
  def test_splash_attention_fwd_quantized(
      self,
      is_mqa,
      use_base2_exp,
      attn_logits_soft_cap,
      data,
  ):
    model_config = data.draw(model_config_strategy())
    q_seq_len, kv_seq_len = model_config.q_seq_len, model_config.kv_seq_len
    is_segmented = False
    use_sinks = False
    is_dynamic_mask = False
    q, k, v, sinks, segment_ids, _ = _generate_inputs(
        data, model_config, is_mqa, is_segmented, use_sinks
    )
    q = q / np.sqrt(model_config.head_dim_qk).astype(q.dtype)
    q_quant_mode = data.draw(quant_mode_strategy(), label="q_quant_mode")
    q, q_scales = base.apply_quantization(
        q,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=q_quant_mode,
        contract_axis=-1,
        apply_log2e_scaling=use_base2_exp,
    )
    if q_quant_mode in (
        base.QuantizationStrategy.PER_TENSOR,
        base.QuantizationStrategy.PER_AXIS,
    ):
      self.assertIsNotNone(q_scales)
      self.assertEqual(q_scales.dtype, model_config.dtype)
    else:
      self.assertIsNone(q_scales)

    k_quant_mode = data.draw(quant_mode_strategy(), label="k_quant_mode")
    k, k_scales = base.apply_quantization(
        k,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=k_quant_mode,
        contract_axis=-1,
    )
    if k_quant_mode in (
        base.QuantizationStrategy.PER_TENSOR,
        base.QuantizationStrategy.PER_AXIS,
    ):
      self.assertIsNotNone(k_scales)
      self.assertEqual(k_scales.dtype, model_config.dtype)
    else:
      self.assertIsNone(k_scales)

    v_quant_mode = data.draw(quant_mode_strategy(), label="v_quant_mode")
    v, v_scales = base.apply_quantization(
        v,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=v_quant_mode,
        contract_axis=-2,
    )
    if v_quant_mode in (
        base.QuantizationStrategy.PER_TENSOR,
        base.QuantizationStrategy.PER_AXIS,
    ):
      self.assertIsNotNone(v_scales)
      self.assertEqual(v_scales.dtype, model_config.dtype)
    else:
      self.assertIsNone(v_scales)

    p_fwd_quant_mode = data.draw(
        quant_mode_strategy(), label="p_fwd_quant_mode"
    )
    mask = data.draw(mask_strategy(q_seq_len, kv_seq_len)).get_mask()
    check_mask_no_empty_rows(mask, segment_ids)
    if is_dynamic_mask:
      mask = jnp.array(mask[:, :])
    config = data.draw(block_sizes_strategy(q_seq_len, kv_seq_len))
    if is_mqa:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mqa_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mqa
    else:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mha_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mha

    q_heads_per_kv_head = model_config.num_q_heads // model_config.num_kv_heads
    if sinks is None and q_heads_per_kv_head % 2 == 0:
      num_stacked_q_heads = 2
    else:
      num_stacked_q_heads = 1

    config = dataclasses.replace(
        config,
        attn_logits_soft_cap=attn_logits_soft_cap,
        use_base2_exp=use_base2_exp,
        q_prescaled_log2e=use_base2_exp,
        interpret=self.INTERPRET,
        num_stacked_q_heads=num_stacked_q_heads,
        quant_config=splash.SplashQuantConfig(p_fwd=p_fwd_quant_mode),
    )

    attn = make_mask_fn(mask, config=config, save_residuals=True)
    attn_ref = partial(
        base.attention_reference,
        is_mqa=is_mqa,
        save_residuals=True,
        attn_logits_soft_cap=attn_logits_soft_cap,
    )

    o, stats = attn(
        q,
        k,
        v,
        segment_ids,
        sinks,
        q_scales=q_scales,
        k_scales=k_scales,
        v_scales=v_scales,
    )

    # Divide by LOG2E to undo the pre-scaling on q; base.attention_reference
    # uses natural exp and does not apply log2e scaling.
    q_dequant = (
        q.astype(jnp.float32) * q_scales.astype(jnp.float32)
        if q_scales is not None
        else q.astype(jnp.float32)
    ) / (splash.LOG2E if use_base2_exp else 1.0)
    k_dequant = (
        k.astype(jnp.float32) * k_scales.astype(jnp.float32)
        if k_scales is not None
        else k.astype(jnp.float32)
    )
    v_dequant = (
        v.astype(jnp.float32) * v_scales.astype(jnp.float32)
        if v_scales is not None
        else v.astype(jnp.float32)
    )

    o_ref, stats_ref = attn_ref(
        q_dequant,
        k_dequant,
        v_dequant,
        jnp.array(mask[:, :]),
        segment_ids,
        sinks,
    )

    o_nmse = compute_nmse(o, o_ref)
    o_tol = 0.01
    self.assertLess(
        o_nmse,
        o_tol,
        f"Forward output O NMSE {o_nmse:.6f} exceeded threshold {o_tol}",
    )

    lse_nmse = compute_nmse(stats["logsumexp"], stats_ref["logsumexp"])
    lse_tol = 0.01
    self.assertLess(
        lse_nmse, lse_tol, f"Forward LSE NMSE exceeded threshold {lse_tol}"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="gqa_per_axis_diag_skip",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.PER_AXIS,
          k_quant_mode=base.QuantizationStrategy.PER_AXIS,
          v_quant_mode=base.QuantizationStrategy.PER_AXIS,
          p_fwd_quant_mode=base.QuantizationStrategy.PER_AXIS,
          use_base2_exp=True,
          save_residuals=True,
          dq_reduction_steps=3,
          diag_band_skip=True,
      ),
      dict(
          testcase_name="mqa_per_axis_seq_minor",
          is_mqa=True,
          q_quant_mode=base.QuantizationStrategy.PER_AXIS,
          k_quant_mode=base.QuantizationStrategy.PER_AXIS,
          v_quant_mode=base.QuantizationStrategy.PER_AXIS,
          p_fwd_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          q_layout=splash.QKVLayout.SEQ_MINOR,
          k_layout=splash.QKVLayout.SEQ_MINOR,
          v_layout=splash.QKVLayout.SEQ_MINOR,
          head_dim_qk=192,
          head_dim_v=128,
      ),
      dict(
          testcase_name="gqa_per_tensor_dynamic_segmented",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          k_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          v_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          use_base2_exp=True,
          is_dynamic_mask=True,
          is_segmented=True,
      ),
      dict(
          testcase_name="mqa_per_tensor_dynamic",
          is_mqa=True,
          q_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          k_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          v_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          p_fwd_quant_mode=base.QuantizationStrategy.CAST,
          use_base2_exp=True,
          save_residuals=True,
          dq_reduction_steps=3,
          is_dynamic_mask=True,
          reuse_q_for_dk=True,
      ),
      dict(
          testcase_name="gqa_cast",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.CAST,
          k_quant_mode=base.QuantizationStrategy.CAST,
          v_quant_mode=base.QuantizationStrategy.CAST,
          p_fwd_quant_mode=base.QuantizationStrategy.CAST,
          use_base2_exp=True,
          save_residuals=True,
      ),
      dict(
          testcase_name="gqa_mixed_unquantized_per_axis",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.PER_AXIS,
          k_quant_mode=base.QuantizationStrategy.UNQUANTIZED,
          v_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          q_layout=splash.QKVLayout.SEQ_MINOR,
          dq_reduction_steps=3,
          is_segmented=True,
      ),
  )
  def test_splash_attention_bwd_static_quantized(self, **kwargs):
    _run_bwd_quantized_case(self, **kwargs)

  @parameterized.named_parameters(
      dict(
          testcase_name="gqa_all_per_axis_diag_skip",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.PER_AXIS,
          k_quant_mode=base.QuantizationStrategy.PER_AXIS,
          v_quant_mode=base.QuantizationStrategy.PER_AXIS,
          p_fwd_quant_mode=base.QuantizationStrategy.PER_AXIS,
          p_bwd_quant_mode=base.QuantizationStrategy.PER_AXIS,
          do_dp_quant_mode=base.QuantizationStrategy.PER_AXIS,
          do_dv_quant_mode=base.QuantizationStrategy.PER_AXIS,
          ds_dq_quant_mode=base.QuantizationStrategy.PER_AXIS,
          ds_dk_quant_mode=base.QuantizationStrategy.PER_AXIS,
          use_base2_exp=True,
          save_residuals=True,
          dq_reduction_steps=3,
          diag_band_skip=True,
      ),
      dict(
          testcase_name="mqa_all_per_tensor_seq_minor",
          is_mqa=True,
          q_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          k_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          v_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          p_fwd_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          p_bwd_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          do_dp_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          do_dv_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          ds_dq_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          ds_dk_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          q_layout=splash.QKVLayout.SEQ_MINOR,
          k_layout=splash.QKVLayout.SEQ_MINOR,
          v_layout=splash.QKVLayout.SEQ_MINOR,
          head_dim_qk=192,
          head_dim_v=128,
      ),
      dict(
          testcase_name="gqa_all_cast",
          is_mqa=False,
          q_quant_mode=base.QuantizationStrategy.CAST,
          k_quant_mode=base.QuantizationStrategy.CAST,
          v_quant_mode=base.QuantizationStrategy.CAST,
          p_fwd_quant_mode=base.QuantizationStrategy.CAST,
          p_bwd_quant_mode=base.QuantizationStrategy.CAST,
          do_dp_quant_mode=base.QuantizationStrategy.CAST,
          do_dv_quant_mode=base.QuantizationStrategy.CAST,
          ds_dq_quant_mode=base.QuantizationStrategy.CAST,
          ds_dk_quant_mode=base.QuantizationStrategy.CAST,
          save_residuals=True,
      ),
      dict(
          testcase_name="mqa_mixed_dynamic_segmented",
          is_mqa=True,
          q_quant_mode=base.QuantizationStrategy.PER_AXIS,
          k_quant_mode=base.QuantizationStrategy.PER_AXIS,
          v_quant_mode=base.QuantizationStrategy.PER_AXIS,
          p_fwd_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          p_bwd_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          do_dp_quant_mode=base.QuantizationStrategy.PER_AXIS,
          do_dv_quant_mode=base.QuantizationStrategy.UNQUANTIZED,
          ds_dq_quant_mode=base.QuantizationStrategy.PER_AXIS,
          ds_dk_quant_mode=base.QuantizationStrategy.PER_TENSOR,
          use_base2_exp=True,
          is_dynamic_mask=True,
          is_segmented=True,
      ),
  )
  def test_splash_attention_bwd_dynamic_quantized(self, **kwargs):
    _run_bwd_quantized_case(self, **kwargs)

  @parameterized.product(
      recipe=("dq_dk_dv", "dv_only", "dk_only", "dq_only"),
      diag_band_skip=(False, True),
  )
  def test_decoupled_bwd_quant_modes(
      self,
      recipe: str,
      diag_band_skip: bool,
  ):
    seq_len, block, head_dim = 512, 256, 128
    q_heads, kv_heads = 4, 2
    kq, kk, kv, kdo = random.split(random.key(7), 4)
    q = random.normal(kq, (q_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    q = q / jnp.sqrt(jnp.array(head_dim, dtype=jnp.bfloat16))
    k = random.normal(kk, (kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = random.normal(kv, (kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    do = random.normal(kdo, (q_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    unq = base.QuantizationStrategy.UNQUANTIZED
    pa = base.QuantizationStrategy.PER_AXIS
    quant_dv = recipe in ("dq_dk_dv", "dv_only")
    quant_dk = recipe in ("dq_dk_dv", "dk_only")
    quant_dq = recipe in ("dq_dk_dv", "dq_only")

    cfg = splash.SplashConfig(
        block_q=block,
        block_kv=block,
        block_kv_compute=block,
        block_q_dkv=block,
        block_kv_dkv=block,
        block_kv_dkv_compute=block,
        use_fused_bwd_kernel=True,
        dq_reduction_steps=3,
        use_base2_exp=True,
        qk_diag_skip=diag_band_skip,
        diag_band_skip=diag_band_skip,
        qk_diag_grid=2,
        interpret=self.INTERPRET,
        quant_config=splash.SplashQuantConfig(
            p_fwd=unq,
            do_dp=unq,
            p_bwd=pa if quant_dv else unq,
            do_dv=pa if quant_dv else unq,
            ds_dq=pa if quant_dq else unq,
            ds_dk=pa if quant_dk else unq,
        ),
    )
    if quant_dk:
      q_dk, q_dk_scales = base.apply_quantization(
          q,
          quant_dtype=jnp.float8_e4m3fn,
          strategy=pa,
          contract_axis=-2,
      )
    else:
      q_dk = q_dk_scales = None
    if quant_dq:
      k_dq, k_dq_scales = base.apply_quantization(
          k,
          quant_dtype=jnp.float8_e4m3fn,
          strategy=pa,
          contract_axis=-2,
      )
    else:
      k_dq = k_dq_scales = None

    attn = splash.make_splash_mha_single_device(
        mask, config=cfg, save_residuals=True
    )

    def _run(q_in, k_in, v_in, do_in):
      (o, stats), vjp_fn = jax.vjp(
          functools.partial(
              attn,
              q_dk=q_dk,
              q_dk_scales=q_dk_scales,
              k_dq=k_dq,
              k_dq_scales=k_dq_scales,
          ),
          q_in,
          k_in,
          v_in,
          None,
          None,
      )
      cotangents = (do_in, jax.tree.map(jnp.zeros_like, stats))
      dq, dk, dv, _, _ = vjp_fn(cotangents)
      return o, dq, dk, dv

    o, dq, dk, dv = jax.jit(_run)(q, k, v, do)
    o_ref, stats_ref = base.attention_reference(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        jnp.array(mask[:, :]),
        None,
        None,
        is_mqa=False,
        save_residuals=True,
    )
    dq_ref, dk_ref, dv_ref, _ = base.attention_reference_vjp(
        do.astype(jnp.float32),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        jnp.array(mask[:, :]),
        None,
        None,
        o_ref.astype(jnp.float32),
        stats_ref["logsumexp"],
        is_mqa=False,
        backward_impl="flash",
    )
    self.assertLess(compute_nmse(o, o_ref), 1e-3)
    self.assertLess(compute_nmse(dq, dq_ref), 5e-3)
    self.assertLess(compute_nmse(dk, dk_ref), 5e-3)
    self.assertLess(compute_nmse(dv, dv_ref), 5e-3)

  @parameterized.product(
      is_mqa=(False, True),
      is_segmented=(False, True),
      is_dynamic_mask=(False, True),
      # use_max_logit_estimate=(None, "const", "value_1d", "value_2d"),
      use_max_logit_estimate=(None,),
      use_sinks=(False, True),
      dq_reduction_steps=(None, 3),
      save_residuals=(False, True),
  )
  @hp.given(hps.data())
  def test_splash_attention_bwd(
      self,
      is_mqa,
      is_segmented,
      is_dynamic_mask,
      use_max_logit_estimate,
      dq_reduction_steps,
      use_sinks,
      save_residuals,
      data,
  ):
    downcast_smem_data = data.draw(hp.strategies.booleans())
    fuse_reciprocal = data.draw(hp.strategies.booleans())
    use_base2_exp = data.draw(hp.strategies.booleans())
    dkv_reuse_scaled_q = data.draw(hp.strategies.booleans())
    q_prescaled_log2e = data.draw(hp.strategies.booleans()) and use_base2_exp

    model_config = data.draw(model_config_strategy())
    q_seq_len, kv_seq_len = model_config.q_seq_len, model_config.kv_seq_len
    q, k, v, sinks, segment_ids, do = _generate_inputs(
        data, model_config, is_mqa, is_segmented, use_sinks=use_sinks
    )
    q = q / np.sqrt(model_config.head_dim_qk).astype(q.dtype)

    # The reference kernel does the LOG2(E) scaling inside the kernel, so if
    # q_prescaled_log2e is on we make a prescaled copy for the kernel.
    q_in = q * math.log2(math.e) if q_prescaled_log2e else q
    attn_logits_soft_cap = data.draw(attn_logits_soft_cap_strategy())
    mask = data.draw(mask_strategy(q_seq_len, kv_seq_len)).get_mask()
    check_mask_no_empty_rows(mask, segment_ids)
    if is_dynamic_mask:
      mask = jnp.array(mask[:, :])
    config = data.draw(
        block_sizes_strategy(q_seq_len, kv_seq_len, include_bwd_blocks=True)
    )

    config = dataclasses.replace(
        config,
        fuse_reciprocal=fuse_reciprocal,
        attn_logits_soft_cap=attn_logits_soft_cap,
        interpret=self.INTERPRET,
        use_base2_exp=use_base2_exp,
        dq_reduction_steps=dq_reduction_steps,
        dkv_reuse_scaled_q=dkv_reuse_scaled_q,
        q_prescaled_log2e=q_prescaled_log2e,
    )
    if is_mqa:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mqa_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mqa
    else:
      if not is_dynamic_mask:
        make_mask_fn = splash.make_splash_mha_single_device
      else:
        make_mask_fn = splash.make_dynamic_splash_mha

    max_logit_value, max_val = None, 4.0
    if use_max_logit_estimate == "const":
      config = dataclasses.replace(config, max_logit_const=max_val)
    elif use_max_logit_estimate == "value_1d":
      max_logit_value = max_val * jnp.ones((1,), dtype=jnp.bfloat16)
    elif use_max_logit_estimate == "value_2d":
      max_logit_value = max_val * jnp.ones(
          (model_config.num_q_heads,), dtype=jnp.bfloat16
      )

    attn = make_mask_fn(
        mask,
        config=config,
        downcast_smem_data=downcast_smem_data,
        save_residuals=save_residuals,
    )

    if save_residuals:
      (o, stats), attn_vjp = jax.vjp(
          partial(attn, max_logit_value=max_logit_value),
          q_in,
          k,
          v,
          segment_ids,
          sinks,
      )
      cotangents = (do.astype(o.dtype), jax.tree.map(jnp.zeros_like, stats))
    else:
      o, attn_vjp = jax.vjp(
          partial(attn, max_logit_value=max_logit_value),
          q_in,
          k,
          v,
          segment_ids,
          sinks,
      )
      cotangents = do.astype(o.dtype)
    q32, k32, v32 = jax.tree.map(lambda x: x.astype(jnp.float32), (q, k, v))
    o_ref, stats_ref = base.attention_reference(
        q32,
        k32,
        v32,
        jnp.array(mask[:, :]),
        segment_ids,
        sinks,
        is_mqa=is_mqa,
        save_residuals=True,
        attn_logits_soft_cap=attn_logits_soft_cap,
    )
    if use_sinks:
      o_tol = dict(atol=1e-2, rtol=1e-2)
    elif (use_base2_exp or use_max_logit_estimate is not None
          or not fuse_reciprocal):
      o_tol = dict(atol=8e-3, rtol=1e-2)
    else:
      o_tol = dict(atol=4e-3, rtol=3e-3)
    self._assert_allclose(o, o_ref, **o_tol)

    dq, dk, dv, _, dsinks = attn_vjp(cotangents)
    dq_ref, dk_ref, dv_ref, dsinks_ref = base.attention_reference_vjp(
        do.astype(jnp.float32),
        q32,
        k32,
        v32,
        jnp.array(mask[:, :]),
        segment_ids,
        sinks,
        o.astype(jnp.float32),
        stats_ref["logsumexp"],
        is_mqa=is_mqa,
        backward_impl="flash",
        attn_logits_soft_cap=attn_logits_soft_cap,
    )
    # If q_prescaled_log2e is True, we differentiate w.r.t Q * LOG2(E). In the
    # reference kernel, dQ is differentiated w.r.t Q, so we need to account for
    # this factor to compares the outputs.
    if q_prescaled_log2e:
      dq *= math.log2(math.e)

    dq_atol = 8e-2 if use_base2_exp else 2e-2
    dk_atol = 7e-2 if use_base2_exp else 2e-2
    dv_atol = 2e-2
    dq_rtol = 3e-2
    dk_rtol = 3e-2
    dv_rtol = 3e-2
    self._assert_allclose(dq, dq_ref, atol=dq_atol, rtol=dq_rtol)
    self._assert_allclose(dk, dk_ref, atol=dk_atol, rtol=dk_rtol)
    self._assert_allclose(dv, dv_ref, atol=dv_atol, rtol=dv_rtol)
    if use_sinks:
      self._assert_allclose(dsinks, dsinks_ref, atol=4e-3, rtol=2e-2)

  @parameterized.product(
      mode=("forward", "backward"),
      qk_diag_grid=(2, 4),
      head_dim_qk=(128, 192),
      q_layout=(splash.QKVLayout.HEAD_DIM_MINOR, splash.QKVLayout.SEQ_MINOR),
      k_layout=(splash.QKVLayout.HEAD_DIM_MINOR, splash.QKVLayout.SEQ_MINOR),
  )
  def test_qk_diag_skip_bit_exact(
      self, mode, qk_diag_grid, head_dim_qk, q_layout, k_layout
  ):
    """`qk_diag_skip` must be BIT-EXACT vs the stock (`qk_diag_skip=False`) path.

    The skip fills `mask_value` on fully-masked (kv > q) diagonal sub-tiles, which the
    softmax's `jnp.where` overwrites — so the output is identical for any `qk_diag_grid`.
    Covers forward `O` and backward `dQ/dK/dV` on a causal mask with square, power-of-2
    blocks, at two head dims (incl. the DS-v3 192/128 shape), for both q and k
    layouts. The kernels keep q and k in their configured layouts rather than
    transposing, so `SEQ_MINOR` moves the sequence axis and the diagonal
    sub-tiles must be sliced along the axis that actually carries it.
    """
    seq_len, num_heads, block = 512, 2, 256
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = (random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(jnp.bfloat16)
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(jnp.bfloat16)
    v = (random.normal(k3, (num_heads, seq_len, 128)) * 0.5).astype(jnp.bfloat16)
    do = (random.normal(k4, (num_heads, seq_len, 128)) * 0.5).astype(jnp.bfloat16)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    def build(qk_diag_skip):
      config = splash.SplashConfig(
          block_q=block, block_kv=block, block_kv_compute=block,
          block_q_dkv=block, block_kv_dkv=block, block_kv_dkv_compute=block,
          use_fused_bwd_kernel=True, residual_checkpoint_name="context",
          qk_diag_skip=qk_diag_skip, qk_diag_grid=qk_diag_grid,
          q_layout=q_layout, k_layout=k_layout,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      if mode == "forward":
        return jax.jit(lambda q, k, v: attn(q, k, v))

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(lambda q, k, v: attn(q, k, v), q, k, v)
        return vjp(do)

      return jax.jit(bwd)

    args = (q, k, v) if mode == "forward" else (q, k, v, do)
    ref = jax.tree.leaves(build(False)(*args))
    opt = jax.tree.leaves(build(True)(*args))
    for r, o in zip(ref, opt):
      # Bit-exact: the skip removes matmul work but must not change a single bit.
      np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  def test_qk_diag_skip_preconditions_raise(self):
    """`qk_diag_skip` must fail loud (never silently corrupt) on unsupported configs."""
    block = 256
    square = dict(
        block_q=block, block_kv=block, block_kv_compute=block,
        block_q_dkv=block, block_kv_dkv=block, block_kv_dkv_compute=block,
        use_fused_bwd_kernel=True, residual_checkpoint_name="context",
        interpret=self.INTERPRET,
    )
    # Misaligned forward blocks (block_q != block_kv) -> raises in
    # __post_init__.
    with self.assertRaisesRegex(ValueError, "block_q == block_kv"):
      splash.SplashConfig(
          **{**square, "block_kv": block // 2, "block_kv_compute": block // 2},
          qk_diag_skip=True,
      )
    # Non-square dkv blocks -> raises.
    with self.assertRaisesRegex(ValueError, "square backward blocks"):
      splash.SplashConfig(
          **{**square, "block_kv_dkv_compute": block // 2}, qk_diag_skip=True
      )
    # block_kv_compute must divide block_kv -> raises in __post_init__.
    with self.assertRaisesRegex(ValueError, "to divide block_kv"):
      splash.SplashConfig(
          **{**square, "block_kv_compute": block + block // 2},
          qk_diag_skip=True,
      )
    # Non-power-of-2 grid (in either form, in either phase) -> raises in
    # __post_init__.
    for grid in (3, (2, 3)):
      with self.assertRaisesRegex(ValueError, "qk_diag_grid entries"):
        splash.SplashConfig(**square, qk_diag_skip=True, qk_diag_grid=grid)
      with self.assertRaisesRegex(ValueError, "qk_diag_grid_dkv entries"):
        splash.SplashConfig(**square, qk_diag_skip=True, qk_diag_grid_dkv=grid)
    # Grids that do not divide the blocks -> raise.
    with self.assertRaisesRegex(ValueError, "must divide block_kv_compute"):
      splash.SplashConfig(
          **square, qk_diag_skip=True, qk_diag_grid=(2, 2 * block)
      )
    with self.assertRaisesRegex(ValueError, "must divide the dkv blocks"):
      splash.SplashConfig(
          **square, qk_diag_skip=True, qk_diag_grid_dkv=(2 * block, 2)
      )
    # Dynamic masks can have off-diagonal partial blocks -> raises.
    with self.assertRaisesRegex(ValueError, "dynamic masks"):
      splash.make_dynamic_splash_mha(
          jnp.tril(jnp.ones((512, 512), dtype=jnp.bool_)),
          config=splash.SplashConfig(**square, qk_diag_skip=True),
      )
    # A causal mask with an offset admits kv > q entries -> raises.
    seq_len = 512
    config = splash.SplashConfig(**square, qk_diag_skip=True)
    with self.assertRaisesRegex(ValueError, "offset 0"):
      splash.make_splash_mha_single_device(
          mask_lib.CausalMask(shape=(seq_len, seq_len), offset=128),
          config=config,
      )
    # Non-causal mask -> raises in make_splash_mha (the skip assumes kv > q is masked).
    local = mask_lib.LocalMask(
        shape=(seq_len, seq_len), window_size=(128, 0), offset=0
    )
    with self.assertRaisesRegex(ValueError, "CausalMask"):
      splash.make_splash_mha_single_device(local, config=config)

  @parameterized.product(
      mode=("forward", "backward"),
      is_segmented=(False, True),
      # (qk_diag_grid, qk_diag_grid_dkv)
      grids=((2, None), (4, None), ((4, 2), None), ((2, 2), (4, 4))),
  )
  def test_qk_diag_skip_non_square_forward(self, mode, is_segmented, grids):
    """`qk_diag_skip` with block_kv_compute < block_kv in the forward is bit-exact.

    Production forward tilings have `block_kv_compute < block_kv` (DeepSeek V3:
    1024/1024/512) while the dkv tiles are square. The forward skips the q rows
    that see none of a compute tile and the triangle sub-tiles; the dkv skips
    the triangle sub-tiles. Output and dQ/dK/dV must match the stock kernel bit
    for bit, with and without segment ids, for every grid form.
    """
    qk_diag_grid, qk_diag_grid_dkv = grids
    seq_len, num_heads, block, block_compute = 2048, 2, 1024, 512
    head_dim_qk, head_dim_v = 192, 128
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = (random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    v = (random.normal(k3, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    do = (random.normal(k4, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    segment_ids = None
    if is_segmented:
      ids = jnp.concatenate([
          jnp.zeros((seq_len // 2 + 128,), jnp.int32),
          jnp.ones((seq_len // 2 - 128,), jnp.int32),
      ])
      segment_ids = splash.SegmentIds(q=ids, kv=ids)

    def build(qk_diag_skip):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block_compute,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          use_fused_bwd_kernel=True,
          residual_checkpoint_name="context",
          qk_diag_skip=qk_diag_skip,
          qk_diag_grid=qk_diag_grid,
          qk_diag_grid_dkv=qk_diag_grid_dkv,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      fwd = lambda q, k, v: attn(q, k, v, segment_ids)
      if mode == "forward":
        return jax.jit(fwd)

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(fwd, q, k, v)
        return vjp(do)

      return jax.jit(bwd)

    args = (q, k, v) if mode == "forward" else (q, k, v, do)
    ref = jax.tree.leaves(build(False)(*args))
    opt = jax.tree.leaves(build(True)(*args))
    self.assertNotEmpty(ref)
    for r, o in zip(ref, opt):
      np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  @parameterized.parameters("forward", "backward")
  def test_qk_diag_skip_with_dropout(self, mode):
    """`qk_diag_skip` on non-square forward tiles is bit-exact under dropout.

    The forward diagonal path builds its own dropout tile for the causal
    triangle; it must apply the same mask and scale as the stock kernel.
    """
    seq_len, num_heads, block, block_compute = 2048, 2, 1024, 512
    head_dim_qk, head_dim_v = 192, 128
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = (random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    v = (random.normal(k3, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    do = (random.normal(k4, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    prng_key = random.key(1234)

    def build(qk_diag_skip):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block_compute,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          use_fused_bwd_kernel=True,
          residual_checkpoint_name="context",
          dropout_rate=0.1,
          dropout_block_q=256,
          dropout_block_kv=256,
          qk_diag_skip=qk_diag_skip,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      fwd = lambda q, k, v: attn(q, k, v, prng_key=prng_key)
      if mode == "forward":
        return jax.jit(fwd)

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(fwd, q, k, v)
        return vjp(do)

      return jax.jit(bwd)

    args = (q, k, v) if mode == "forward" else (q, k, v, do)
    ref = jax.tree.leaves(build(False)(*args))
    opt = jax.tree.leaves(build(True)(*args))
    self.assertNotEmpty(ref)
    for r, o in zip(ref, opt):
      np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  def test_qk_diag_grid_forms(self):
    """The diagonal-skip grids take an int or a (q, kv) pair.

    `qk_diag_grid_dkv=None` follows `qk_diag_grid`, also through
    `dataclasses.replace` from a default config, which is how the op wrappers
    apply their configs.
    """
    square = dict(
        block_q=512,
        block_kv=512,
        block_kv_compute=512,
        block_q_dkv=512,
        block_kv_dkv=512,
        block_kv_dkv_compute=512,
        use_fused_bwd_kernel=True,
        qk_diag_skip=True,
    )
    config = splash.SplashConfig(**square)
    self.assertEqual((config.qk_diag_grid, config.qk_diag_grid_dkv), (2, None))
    self.assertEqual(config.active_qk_diag_grid_dkv, 2)
    for grid in (4, (4, 2), (4, 1)):  # 1 = no split along that dimension.
      with self.subTest(grid=grid):
        replaced = dataclasses.replace(config, qk_diag_grid=grid)
        self.assertEqual(replaced.active_qk_diag_grid_dkv, grid)
    config = splash.SplashConfig(
        **square, qk_diag_grid=(2, 4), qk_diag_grid_dkv=(8, 4)
    )
    self.assertEqual(config.active_qk_diag_grid_dkv, (8, 4))
    replaced = dataclasses.replace(config, qk_diag_grid=4)
    self.assertEqual(replaced.active_qk_diag_grid_dkv, (8, 4))
    hash(config)  # A static jit argument.
    # The validation of the dkv grid follows qk_diag_grid as well.
    small_dkv = dict(
        block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128
    )
    with self.assertRaisesRegex(ValueError, "must divide the dkv blocks"):
      dataclasses.replace(
          splash.SplashConfig(**{**square, **small_dkv}), qk_diag_grid=(256, 2)
      )

  @parameterized.named_parameters(
      dict(testcase_name="grid2", qk_diag_grid=2, head_dim_qk=128),
      dict(testcase_name="grid4", qk_diag_grid=4, head_dim_qk=192),
  )
  def test_sv_diag_skip_equivalence(self, qk_diag_grid, head_dim_qk):
    """`sv_diag_skip` must be equivalent to the stock (`sv_diag_skip=False`) path."""
    seq_len, num_heads, block = 512, 2, 256
    k1, k2, k3 = random.split(random.key(0), 3)
    q = (random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    v = (random.normal(k3, (num_heads, seq_len, 128)) * 0.5).astype(
        jnp.bfloat16
    )
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    def build(sv_diag_skip):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          use_fused_bwd_kernel=True,
          residual_checkpoint_name="context",
          sv_diag_skip=sv_diag_skip,
          qk_diag_grid=qk_diag_grid,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      return jax.jit(attn)

    ref = jax.tree.leaves(build(False)(q, k, v))
    opt = jax.tree.leaves(build(True)(q, k, v))
    for r, o in zip(ref, opt):
      self._assert_allclose(np.asarray(o), np.asarray(r), atol=3e-3, rtol=1e-2)

  def test_sv_diag_skip_preconditions_raise(self):
    """`sv_diag_skip` must fail loud (never silently corrupt) on unsupported configs."""
    block = 256
    square = dict(
        block_q=block,
        block_kv=block,
        block_kv_compute=block,
        block_q_dkv=block,
        block_kv_dkv=block,
        block_kv_dkv_compute=block,
        use_fused_bwd_kernel=True,
        residual_checkpoint_name="context",
        interpret=self.INTERPRET,
    )
    # Non-square forward blocks -> raises in SplashConfig.__post_init__.
    with self.assertRaisesRegex(ValueError, "square forward blocks"):
      splash.SplashConfig(
          **{**square, "block_kv": block // 2, "block_kv_compute": block // 2},
          sv_diag_skip=True,
      )
    # Non-power-of-2 grid -> raises in __post_init__.
    with self.assertRaisesRegex(ValueError, "power of 2"):
      splash.SplashConfig(**square, sv_diag_skip=True, qk_diag_grid=3)
    # Forward grid that does not divide block_kv_compute -> raises.
    with self.assertRaisesRegex(ValueError, "must divide"):
      splash.SplashConfig(
          **square, sv_diag_skip=True, qk_diag_grid=(2, 2 * block)
      )
    # Non-causal mask -> raises in make_splash_mha (the skip assumes kv > q
    # is masked).
    seq_len = 512
    config = splash.SplashConfig(**square, sv_diag_skip=True)
    local = mask_lib.LocalMask(
        shape=(seq_len, seq_len), window_size=(128, 0), offset=0
    )
    with self.assertRaisesRegex(ValueError, "CausalMask"):
      splash.make_splash_mha_single_device(local, config=config)

  @parameterized.product(
      # (block, block_kv_compute, sliding window); the window's left side is
      # window - 1 <= block, as in sliding-window causal attention.
      tiling=(
          (512, 256, 512),
          (512, 256, 300),
          (1024, 512, 1024),
          (1024, 512, 700),
      ),
      use_segments=(False, True),
      # (q heads, kv heads): MHA and GQA.
      heads=((2, 2), (4, 2)),
      standalone_local=(False, True),
  )
  def test_local_band_skip_bit_exact(
      self, tiling, use_segments, heads, standalone_local
  ):
    """Aligned local band skip is bit-identical to the unskipped kernel."""
    block, block_kv_compute, window = tiling
    num_q_heads, num_kv_heads = heads
    seq_len, head_dim = 4 * block, 128
    k1, k2, k3, k4 = random.split(random.key(3), 4)
    q_shape = (num_q_heads, seq_len, head_dim)
    kv_shape = (num_kv_heads, seq_len, head_dim)
    q = (random.normal(k1, q_shape) * 0.5).astype(jnp.bfloat16)
    k = (random.normal(k2, kv_shape) * 0.5).astype(jnp.bfloat16)
    v = (random.normal(k3, kv_shape) * 0.5).astype(jnp.bfloat16)
    do = (random.normal(k4, q_shape) * 0.5).astype(jnp.bfloat16)
    segment_ids = None
    if use_segments:
      # Document boundaries inside q blocks and inside compute tiles.
      seg = jnp.searchsorted(
          jnp.array([block // 2 + 100, 2 * block + 300]),
          jnp.arange(seq_len),
          side="right",
      ).astype(jnp.int32)
      segment_ids = splash.SegmentIds(q=seg, kv=seg)
    if standalone_local:
      mask = mask_lib.LocalMask(
          shape=(seq_len, seq_len), window_size=(window - 1, 0), offset=0
      )
    else:
      mask = mask_lib.CausalMask(shape=(seq_len, seq_len)) & mask_lib.LocalMask(
          shape=(seq_len, seq_len), window_size=(window - 1, window), offset=0
      )

    config = splash.SplashConfig(
        block_q=block,
        block_kv=block,
        block_kv_compute=block_kv_compute,
        block_q_dkv=block,
        block_kv_dkv=block,
        block_kv_dkv_compute=block,
        use_fused_bwd_kernel=True,
        use_base2_exp=True,
        interpret=self.INTERPRET,
    )

    attn = splash.make_splash_mha_single_device(mask, config=config)
    self.assertTrue(attn.kwargs["local_band_skip"])

    def build(local_band_skip):
      def fwd_and_bwd(q, k, v, do):
        out, vjp = jax.vjp(
            lambda q_, k_, v_: attn(
                q_,
                k_,
                v_,
                segment_ids=segment_ids,
                local_band_skip=local_band_skip,
            ),
            q,
            k,
            v,
        )
        return out, *vjp(do)

      return jax.jit(fwd_and_bwd)

    def num_dots(jaxpr):
      n = 0
      for e in jaxpr.eqns:
        n += e.primitive.name == "dot_general"
        for p in e.params.values():
          for sub in p if isinstance(p, (tuple, list)) else (p,):
            sub = getattr(sub, "jaxpr", sub)
            if hasattr(sub, "eqns"):
              n += num_dots(sub)
      return n

    ref_fn, opt_fn = build(False), build(True)
    # The band path splits the partial blocks' tiles into sub-tile dots, so
    # its forward kernel has more dots than the unskipped one.
    self.assertGreater(
        num_dots(jax.make_jaxpr(opt_fn)(q, k, v, do).jaxpr),
        num_dots(jax.make_jaxpr(ref_fn)(q, k, v, do).jaxpr),
    )
    for name, r, o in zip(
        ("out", "dq", "dk", "dv"), ref_fn(q, k, v, do), opt_fn(q, k, v, do)
    ):
      with self.subTest(name):
        np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  @parameterized.named_parameters(
      dict(
          testcase_name="window_wider_than_block",
          left=640,
          right=641,
          local_offset=0,
          block_kv=512,
          with_causal=True,
      ),
      dict(
          testcase_name="local_offset",
          left=255,
          right=256,
          local_offset=128,
          block_kv=512,
          with_causal=True,
      ),
      dict(
          testcase_name="block_q_ne_block_kv",
          left=511,
          right=512,
          local_offset=0,
          block_kv=1024,
          with_causal=True,
      ),
      dict(
          testcase_name="non_causal_local",
          left=255,
          right=1,
          local_offset=0,
          block_kv=512,
          with_causal=False,
      ),
  )
  def test_local_band_skip_unaligned_window_unchanged(
      self, left, right, local_offset, block_kv, with_causal
  ):
    """Unaligned or non-causal local masks do not enable local band skip."""
    block_q, block_kv_compute = 512, 256
    num_q_heads, num_kv_heads, seq_len, head_dim = 4, 2, 4096, 128
    k1, k2, k3, k4 = random.split(random.key(5), 4)
    q_shape = (num_q_heads, seq_len, head_dim)
    kv_shape = (num_kv_heads, seq_len, head_dim)
    q = (random.normal(k1, q_shape) * 0.5).astype(jnp.bfloat16)
    k = (random.normal(k2, kv_shape) * 0.5).astype(jnp.bfloat16)
    v = (random.normal(k3, kv_shape) * 0.5).astype(jnp.bfloat16)
    do = (random.normal(k4, q_shape) * 0.5).astype(jnp.bfloat16)
    local = mask_lib.LocalMask(
        shape=(seq_len, seq_len),
        window_size=(left, right),
        offset=local_offset,
    )
    mask = (
        mask_lib.CausalMask(shape=(seq_len, seq_len)) & local
        if with_causal
        else local
    )

    config = splash.SplashConfig(
        block_q=block_q,
        block_kv=block_kv,
        block_kv_compute=block_kv_compute,
        block_q_dkv=block_q,
        block_kv_dkv=block_kv,
        block_kv_dkv_compute=block_kv,
        use_fused_bwd_kernel=True,
        use_base2_exp=True,
        interpret=self.INTERPRET,
    )

    attn = splash.make_splash_mha_single_device(mask, config=config)
    self.assertFalse(attn.kwargs["local_band_skip"])

    @jax.jit
    def fwd_and_bwd(q, k, v, do):
      out, vjp = jax.vjp(attn, q, k, v)
      return out, *vjp(do)

    out_and_grads = fwd_and_bwd(q, k, v, do)
    dense = jnp.asarray(mask[:, :])
    ref_attn = functools.partial(
        base.attention_reference, mask=dense, is_mqa=False
    )
    f32 = lambda x: x.astype(jnp.float32)
    exp_out, exp_vjp = jax.vjp(ref_attn, f32(q), f32(k), f32(v))
    expected = (exp_out, *exp_vjp(f32(do)))
    for name, e, o in zip(("out", "dq", "dk", "dv"), expected, out_and_grads):
      with self.subTest(f"{name}_vs_reference"):
        self.assertLess(_rel_l2(f32(o), e), 2e-2)


def _rel_l2(x: jax.Array, y: jax.Array) -> float:
  """Relative L2 error ‖x - y‖ / ‖y‖."""
  x_np = np.asarray(x, np.float64)
  y_np = np.asarray(y, np.float64)
  return float(np.linalg.norm(x_np - y_np) / (np.linalg.norm(y_np) + 1e-12))


def _get_dropout_mask_kernel(
    prng_key_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    q_seq_len: int,
    kv_seq_len: int,
    bq: int,
    bkv_compute: int,
    canonical_q: int,
    canonical_kv: int,
    dropout_rate: float,
):
  n_q_blocks = (q_seq_len + canonical_q - 1) // canonical_q
  n_kv_blocks = (kv_seq_len + canonical_kv - 1) // canonical_kv
  # pylint: disable-next=protected-access
  scaled_mask = splash._dropout_mask_tile(
      prng_key_ref,
      head_idx=pl.program_id(0),
      q_block_idx=pl.program_id(1),
      kv_block_idx=pl.program_id(2),
      q_block_size=bq,
      kv_block_size=bkv_compute,
      canonical_q=canonical_q,
      canonical_kv=canonical_kv,
      dropout_rate=dropout_rate,
      n_q_blocks=n_q_blocks,
      n_kv_blocks=n_kv_blocks,
  )
  # out_ref is a boolean dropout mask.
  out_ref[...] = scaled_mask == 0.0


def _get_dropout_mask(
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    config: splash.SplashConfig,
    prng_key: jax.Array,
    bq: int | None = None,
    bkv_compute: int | None = None,
) -> jax.Array:
  """Materializes the dropout mask the attention kernels generate internally.

  Test-only: the attention kernels never build this array, they regenerate one
  (bq, block_kv_compute) tile at a time. The `prng_key` must be the same one
  passed to the kernel, and `config` the same config, or the masks will not
  correspond.

  `bq`/`bkv_compute` choose the tiling this materialization walks the matrix
  with, defaulting to the canonical dropout grid. The result must not depend on
  them --- that is the whole point of keying the mask on canonical coordinates
  --- so passing them is how the tiling-invariance is tested.

  Returns:
    A [num_heads, q_seq_len, kv_seq_len] bool array; True means "dropped".
  """
  prng_key = pltpu.to_pallas_key(prng_key)
  canonical_q, canonical_kv = config.dropout_block_q, config.dropout_block_kv
  assert canonical_q is not None and canonical_kv is not None
  bq = canonical_q if bq is None else bq
  bkv_compute = canonical_kv if bkv_compute is None else bkv_compute
  grid = (num_heads, q_seq_len // bq, kv_seq_len // bkv_compute)

  kernel_name = "get_dropout_mask"
  with jax.named_scope(kernel_name):
    return pl.pallas_call(
        partial(
            _get_dropout_mask_kernel,
            q_seq_len=q_seq_len,
            kv_seq_len=kv_seq_len,
            bq=bq,
            bkv_compute=bkv_compute,
            canonical_q=canonical_q,
            canonical_kv=canonical_kv,
            dropout_rate=config.dropout_rate,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[],
            out_specs=pl.BlockSpec(
                (None, bq, bkv_compute), lambda h, i, j, *_: (h, i, j)
            ),
            grid=grid,
        ),
        out_shape=jax.ShapeDtypeStruct(
            (num_heads, q_seq_len, kv_seq_len), jnp.bool_
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel")
        ),
        name=kernel_name,
        interpret=config.interpret,
    )(prng_key)


def _restated_dropout_mask_kernel(
    prng_key_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    bq: int,
    bkv: int,
    dropout_rate: float,
):
  """Restates the derivation `_generate_blockwise_dropout_mask` implements."""
  head_idx = pl.program_id(0)
  threshold = np.uint32(dropout_rate * (2**32))
  n_q_blocks = (out_ref.shape[0] + bq - 1) // bq
  n_kv_blocks = (out_ref.shape[1] + bkv - 1) // bkv
  for i in range(n_q_blocks):
    for j in range(n_kv_blocks):
      tile_id = (head_idx * n_q_blocks + i) * n_kv_blocks + j
      sub_key = random.fold_in(prng_key_ref[...], tile_id)
      bits = random.bits(sub_key, (bq, bkv), dtype=jnp.uint32)
      out_ref[i * bq : (i + 1) * bq, j * bkv : (j + 1) * bkv] = bits < threshold


def _restated_dropout_mask(
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    config: splash.SplashConfig,
    prng_key: jax.Array,
) -> jax.Array:
  """Second statement of the dropout derivation, for `_get_dropout_mask`.

  `_get_dropout_mask` calls the kernel's own `_generate_blockwise_dropout_mask`,
  so on its own it can only show that the forward and backward passes agree with
  each other --- it cannot show that they agree with the *intended* scheme. This
  spells the scheme out a second time: pack head, canonical q block, and
  canonical kv block into a single integer tile_id, fold into the key, and
  compare random uint32 bits against the threshold.

  The two differ structurally on purpose. Here the grid is over heads alone and
  the block loop is unrolled inside the kernel with Python ints, so the block
  coordinates never come from `pl.program_id` and never pass through a
  `BlockSpec` index map. A q/kv transposition in either of those --- which both
  sides of a same-grid comparison would make identically --- shows up as a
  mismatch.

  Returns:
    A [num_heads, q_seq_len, kv_seq_len] bool array; True means "dropped".
  """
  prng_key = pltpu.to_pallas_key(prng_key)
  bq, bkv = config.dropout_block_q, config.dropout_block_kv
  assert bq is not None and bkv is not None

  return pl.pallas_call(
      partial(
          _restated_dropout_mask_kernel,
          bq=bq,
          bkv=bkv,
          dropout_rate=config.dropout_rate,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          in_specs=[],
          out_specs=pl.BlockSpec(
              (None, q_seq_len, kv_seq_len), lambda h, *_: (h, 0, 0)
          ),
          grid=(num_heads,),
      ),
      out_shape=jax.ShapeDtypeStruct(
          (num_heads, q_seq_len, kv_seq_len), jnp.bool_
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      name="restated_dropout_mask",
      interpret=config.interpret,
  )(prng_key)


@test_utils.thread_unsafe_test_class()
class SplashAttentionDropoutTest(test_utils.SplashAttentionTestCase):
  """Attention dropout: the mask is generated in-kernel, never materialized.

  The kernel regenerates each (head, q block, kv block) tile of the mask from
  `prng_key`, in both the forward and the backward pass. These tests pin that
  down against a dense reference fed with the same mask, obtained from the
  test-only `_get_dropout_mask` above.
  """

  NUM_HEADS = 2
  SEQ_LEN = 512
  HEAD_DIM = 128
  BLOCK = 128

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def _config(self, dropout_rate: float, **kwargs) -> splash.SplashConfig:
    block = self.BLOCK
    if dropout_rate > 0:
      kwargs.setdefault("dropout_block_q", block)
      kwargs.setdefault("dropout_block_kv", block)
    return splash.SplashConfig(
        block_q=block,
        block_kv=block,
        block_kv_compute=block,
        block_q_dkv=block,
        block_kv_dkv=block,
        block_kv_dkv_compute=block,
        dropout_rate=dropout_rate,
        use_base2_exp=False,
        interpret=self.INTERPRET,
        **kwargs,
    )

  def _inputs(self, is_mqa: bool = False, seed: int = 0):
    k1, k2, k3, k4 = random.split(random.key(seed), 4)
    seq_len, head_dim = self.SEQ_LEN, self.HEAD_DIM
    q_shape = (self.NUM_HEADS, seq_len, head_dim)
    kv_shape = (seq_len, head_dim) if is_mqa else q_shape
    return (
        random.uniform(k1, q_shape, dtype=jnp.float32),
        random.uniform(k2, kv_shape, dtype=jnp.float32),
        random.uniform(k3, kv_shape, dtype=jnp.float32),
        random.uniform(k4, q_shape, dtype=jnp.float32),  # do
    )

  def _mask(self, is_causal: bool) -> mask_lib.Mask:
    shape = (self.SEQ_LEN, self.SEQ_LEN)
    return mask_lib.CausalMask(shape) if is_causal else mask_lib.FullMask(shape)

  def _attn(self, mask, config, is_mqa, is_dynamic_mask=False):
    if is_dynamic_mask:
      make_fn = (
          splash.make_dynamic_splash_mqa
          if is_mqa
          else splash.make_dynamic_splash_mha
      )
      return make_fn(jnp.array(mask[:, :]), config=config)
    make_fn = (
        splash.make_splash_mqa_single_device
        if is_mqa
        else splash.make_splash_mha_single_device
    )
    return make_fn(mask, config=config)

  @parameterized.product(
      dropout_rate=(0.1, 0.5),
      is_mqa=(False, True),
      is_causal=(False, True),
      is_dynamic_mask=(False, True),
  )
  def test_dropout_fwd(self, dropout_rate, is_mqa, is_causal, is_dynamic_mask):
    q, k, v, _ = self._inputs(is_mqa)
    mask = self._mask(is_causal)
    config = self._config(dropout_rate)
    attn = self._attn(mask, config, is_mqa, is_dynamic_mask)
    prng_key = random.key(1234)

    o = jax.jit(partial(attn, prng_key=prng_key))(q, k, v)
    dropout_mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            config,
        )
    )(prng_key)
    o_ref = base.attention_reference(
        q,
        k,
        v,
        jnp.array(mask[:, :]),
        dropout_mask=dropout_mask,
        is_mqa=is_mqa,
        dropout_rate=dropout_rate,
    )
    self._assert_allclose(o, o_ref, atol=2e-2, rtol=2e-2)

    # The mask is a Bernoulli draw per element, so over 2 * 512 * 512 elements
    # the realized rate is within a fraction of a percent of the target.
    self.assertAlmostEqual(
        float(jnp.mean(dropout_mask)), dropout_rate, delta=5e-3
    )

  @parameterized.product(is_mqa=(False, True), is_dynamic_mask=(False, True))
  def test_dropout_bwd(self, is_mqa, is_dynamic_mask):
    """dq/dk/dv against autodiff of the dense reference under the same mask.

    Compared with a relative L2 norm rather than elementwise `allclose`: the
    kernel recomputes `ds = (dp - di) * p` from the saved logsumexp, so it
    disagrees with dense autodiff by a large *relative* amount on the handful
    of dq/dk entries that are near zero. A rate=0 run of this same comparison
    already shows such outliers (~1% of entries beyond atol=rtol=5e-2), so an
    elementwise bound here would be measuring the kernel's flash-vs-dense
    error, not dropout. The thresholds below sit ~2x above the measured
    error, which is itself the same order as the rate=0 kernel's.
    """
    dropout_rate = 0.25
    q, k, v, do = self._inputs(is_mqa)
    mask = self._mask(is_causal=True)
    dense_mask = jnp.array(mask[:, :])
    config = self._config(dropout_rate)
    attn = self._attn(mask, config, is_mqa, is_dynamic_mask)
    prng_key = random.key(1234)
    dropout_mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            config,
        )
    )(prng_key)

    def loss(fn):
      return lambda q, k, v: jnp.sum(fn(q, k, v) * do)

    grads = jax.jit(
        jax.grad(loss(partial(attn, prng_key=prng_key)), argnums=(0, 1, 2))
    )(q, k, v)
    grads_ref = jax.jit(
        jax.grad(
            loss(
                lambda q, k, v: base.attention_reference(
                    q,
                    k,
                    v,
                    dense_mask,
                    dropout_mask=dropout_mask,
                    is_mqa=is_mqa,
                    dropout_rate=dropout_rate,
                )
            ),
            argnums=(0, 1, 2),
        )
    )(q, k, v)
    # dv is exactly linear in the dropout mask, so it is held to a much tighter
    # bound than dq/dk: any disagreement about *which* weights were dropped
    # shows up here first.
    tolerances = dict(dq=2e-2, dk=2e-2, dv=1e-3)
    for name, g, g_ref in zip(("dq", "dk", "dv"), grads, grads_ref):
      with self.subTest(name):
        self.assertTrue(jnp.isfinite(g).all())
        self.assertTupleEqual(g.shape, g_ref.shape)
        self.assertLess(_rel_l2(g, g_ref), tolerances[name])

  def test_dropout_rate_zero_is_a_no_op(self):
    """rate=0 must leave the kernel bit-identical, key or no key."""
    q, k, v, _ = self._inputs()
    mask = self._mask(is_causal=True)
    attn = self._attn(mask, self._config(0.0), is_mqa=False)
    o_no_key = jax.jit(attn)(q, k, v)
    o_with_key = jax.jit(partial(attn, prng_key=random.key(1234)))(q, k, v)
    self._assert_array_equal(o_no_key, o_with_key)

    # ... and it must differ from a run that actually drops.
    dropout_attn = self._attn(mask, self._config(0.25), is_mqa=False)
    o_dropout = jax.jit(partial(dropout_attn, prng_key=random.key(1234)))(
        q, k, v
    )
    self.assertGreater(float(jnp.abs(o_dropout - o_no_key).max()), 1e-2)

  def test_dropout_is_deterministic_in_the_key(self):
    """Same key -> bit-identical; different key -> a different mask."""
    q, k, v, _ = self._inputs()
    attn = self._attn(self._mask(is_causal=True), self._config(0.25), False)
    run = lambda key: jax.jit(partial(attn, prng_key=key))(q, k, v)
    self._assert_array_equal(run(random.key(1234)), run(random.key(1234)))
    self.assertGreater(
        float(jnp.abs(run(random.key(1234)) - run(random.key(4321))).max()),
        1e-2,
    )

  def test_dropout_fwd_and_bwd_use_the_same_mask(self):
    """dv is the cleanest probe: dv = sum_i pr_ij do_i uses the dropped weights.

    If the backward regenerated a different mask than the forward, dv would be
    wrong by O(rate) while still looking plausible, so compare it against the
    reference at a tight tolerance.
    """
    dropout_rate = 0.5
    q, k, v, do = self._inputs()
    mask = self._mask(is_causal=True)
    config = self._config(dropout_rate)
    attn = self._attn(mask, config, is_mqa=False)
    prng_key = random.key(7)
    dropout_mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            config,
        )
    )(prng_key)

    _, vjp = jax.vjp(partial(attn, prng_key=prng_key), q, k, v)
    _, _, dv = vjp(do)
    dense_mask = jnp.array(mask[:, :])
    _, vjp_ref = jax.vjp(
        lambda q, k, v: base.attention_reference(
            q,
            k,
            v,
            dense_mask,
            dropout_mask=dropout_mask,
            is_mqa=False,
            dropout_rate=dropout_rate,
        ),
        q,
        k,
        v,
    )
    _, _, dv_ref = vjp_ref(do)
    self._assert_allclose(dv, dv_ref, atol=5e-3, rtol=5e-3)

  def test_dropout_without_a_key_raises(self):
    q, k, v, _ = self._inputs()
    attn = self._attn(self._mask(is_causal=True), self._config(0.25), False)
    with self.assertRaisesRegex(ValueError, "prng_key is required"):
      jax.jit(attn)(q, k, v)

  def test_invalid_dropout_rate_raises(self):
    for rate in (-0.1, 1.0, 1.5):
      with self.assertRaisesRegex(ValueError, "dropout_rate must be in"):
        self._config(rate)

  def _mismatched_config(self, dropout_rate, fwd_mult, bwd_mult, **kwargs):
    block = self.BLOCK
    if dropout_rate > 0:
      default_canonical = min(fwd_mult, bwd_mult) * block
      kwargs.setdefault("dropout_block_q", default_canonical)
      kwargs.setdefault("dropout_block_kv", default_canonical)
    return splash.SplashConfig(
        block_q=fwd_mult * block,
        block_kv=fwd_mult * block,
        block_kv_compute=fwd_mult * block,
        block_q_dkv=bwd_mult * block,
        block_kv_dkv=bwd_mult * block,
        block_kv_dkv_compute=bwd_mult * block,
        dropout_rate=dropout_rate,
        use_base2_exp=False,
        interpret=self.INTERPRET,
        **kwargs,
    )

  def test_dropout_mask_is_invariant_to_the_tiling(self):
    """The same (head, q, kv) element draws the same bit at any tile size.

    This is the property that lets the two passes disagree about block sizes:
    the mask lives on the canonical grid, and a tile is only ever an assembly of
    whole canonical blocks. Walked here at four tilings coarser than the
    canonical 128x128 grid --- two of them non-square, so a q/kv transposition
    in the assembly shows up --- against the canonical walk. Bit-exact: the
    draws are literally the same draws, just grouped differently.

    Materialized over 4x the test's sequence length rather than over SEQ_LEN.
    The extent is independent of any attention shape here, and at SEQ_LEN the
    coarsest tiling would be a single tile spanning the whole matrix: both
    block indices are then 0, so scaling them into canonical units is a no-op
    and that tiling cannot tell a correct scaling from a missing one.
    """
    config = self._config(0.5)
    extent = 4 * self.SEQ_LEN
    args = (self.NUM_HEADS, extent, extent, config)
    key = random.key(3)
    reference = jax.jit(partial(_get_dropout_mask, *args))(key)
    block = self.BLOCK
    for bq_mult, bkv_mult in ((2, 1), (1, 2), (2, 2), (4, 4)):
      with self.subTest(f"{bq_mult}x{bkv_mult}"):
        tiled = jax.jit(
            partial(
                _get_dropout_mask,
                *args,
                bq=bq_mult * block,
                bkv_compute=bkv_mult * block,
            )
        )(key)
        self._assert_array_equal(tiled, reference)

  @parameterized.parameters((1, 2), (2, 1), (2, 4), (4, 2))
  def test_mismatched_fwd_bwd_blocks_agree(self, fwd_mult, bwd_mult):
    """End-to-end: fwd and bwd tiled differently still drop the same weights.

    Same dv probe as `test_dropout_fwd_and_bwd_use_the_same_mask` --- dv is
    exactly linear in the mask, so a backward that regenerated a *different*
    realization would be wrong by O(rate) here --- but with the two passes
    deliberately tiled 2x apart in both directions.
    """
    dropout_rate = 0.5
    q, k, v, do = self._inputs()
    mask = self._mask(is_causal=True)
    config = self._mismatched_config(dropout_rate, fwd_mult, bwd_mult)
    attn = self._attn(mask, config, is_mqa=False)
    prng_key = random.key(7)
    dropout_mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            config,
        )
    )(prng_key)

    _, vjp = jax.vjp(partial(attn, prng_key=prng_key), q, k, v)
    _, _, dv = vjp(do)
    dense_mask = jnp.array(mask[:, :])
    _, vjp_ref = jax.vjp(
        lambda q, k, v: base.attention_reference(
            q,
            k,
            v,
            dense_mask,
            dropout_mask=dropout_mask,
            is_mqa=False,
            dropout_rate=dropout_rate,
        ),
        q,
        k,
        v,
    )
    _, _, dv_ref = vjp_ref(do)
    self._assert_allclose(dv, dv_ref, atol=5e-3, rtol=5e-3)

  # Forward and backward block sizes from the tuned sweep, which picks them
  # per pass and never lands on the same ones: (block_q, block_kv,
  # block_kv_compute) forward, then the dkv trio. Under the old scheme every
  # one of these was un-runnable with dropout on.
  TUNED_BLOCKS = (
      ("s4k_to_s32k", (512, 1024, 512), (2048, 2048, 512)),
      ("s128k_d128", (512, 1024, 512), (1024, 4096, 512)),
      ("s128k_d192", (512, 1024, 512), (2048, 1024, 1024)),
      ("s128k_d256", (512, 1024, 512), (1024, 2048, 256)),
  )

  def test_tuned_block_sizes_are_expressible_with_dropout(self):
    """The shipped block-size pairs must all admit a canonical dropout grid."""
    for label, (bq, bkv, bkv_c), (bq_d, bkv_d, bkv_dc) in self.TUNED_BLOCKS:
      with self.subTest(label):
        gq = min(bq, bq_d)
        gkv = min(bkv_c, bkv_dc)
        # If this does not raise ValueError, they are valid multiples
        splash.SplashConfig(
            block_q=bq,
            block_kv=bkv,
            block_kv_compute=bkv_c,
            block_q_dkv=bq_d,
            block_kv_dkv=bkv_d,
            block_kv_dkv_compute=bkv_dc,
            dropout_rate=0.1,
            dropout_block_q=gq,
            dropout_block_kv=gkv,
        )

  def test_tiles_not_a_multiple_of_the_dropout_grid_raise(self):
    """A tile that splits a canonical block would break the invariance."""
    block = self.BLOCK
    with self.assertRaisesRegex(
        ValueError, "block_q_dkv=192 must be a multiple"
    ):
      splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block,
          block_q_dkv=block + block // 2,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          dropout_rate=0.25,
          dropout_block_q=block,
          dropout_block_kv=block,
      )
    with self.assertRaisesRegex(
        ValueError, "block_kv_compute=128 must be a multiple"
    ):
      self._mismatched_config(0.25, 1, 1, dropout_block_kv=48)
    with self.assertRaisesRegex(ValueError, "dropout_block_q must be positive"):
      self._mismatched_config(0.25, 1, 1, dropout_block_q=0)

  def test_get_dropout_mask_is_blockwise_and_head_dependent(self):
    """Different (head, q block, kv block) tiles must get independent draws."""
    config = self._config(0.5)
    mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            config,
        )
    )(random.key(0))
    self.assertEqual(mask.shape, (self.NUM_HEADS, self.SEQ_LEN, self.SEQ_LEN))
    self.assertEqual(mask.dtype, jnp.bool_)
    block = self.BLOCK
    tile = lambda h, i, j: mask[
        h, i * block : (i + 1) * block, j * block : (j + 1) * block
    ]
    self.assertFalse(bool(jnp.array_equal(tile(0, 0, 0), tile(1, 0, 0))))
    self.assertFalse(bool(jnp.array_equal(tile(0, 0, 0), tile(0, 1, 0))))
    self.assertFalse(bool(jnp.array_equal(tile(0, 0, 0), tile(0, 0, 1))))

  def test_dropout_mask_matches_a_restated_derivation(self):
    """The mask is the documented function of the key and block coordinates.

    Pins the derivation itself against `_restated_dropout_mask`: bit-exact,
    since both draw from the same key with the same rate. Changing the order
    the coordinates are folded in, or the shape of a tile, breaks this test
    without breaking any of the ones above, which only require the forward and
    backward passes to agree with each other.
    """
    for rate in (0.25, 0.5):
      with self.subTest(rate=rate):
        config = self._config(rate)
        args = (self.NUM_HEADS, self.SEQ_LEN, self.SEQ_LEN, config)
        key = random.key(7)
        actual = jax.jit(partial(_get_dropout_mask, *args))(key)
        expected = jax.jit(partial(_restated_dropout_mask, *args))(key)
        self._assert_array_equal(actual, expected)

  def test_reference_vjp_matches_autodiff_under_dropout(self):
    """Covers the hand-written backward in `base.attention_reference_vjp`.

    Reference against reference, no kernel involved: a manual backward has to
    agree with autodiff of the forward it claims to differentiate, so the bound
    here is float32 reassociation noise rather than flash-vs-dense error.

    Matmul precision is pinned to "highest" because the manual backward
    *recomputes* the logits. Under TPU's default bf16-pass f32 matmul the two
    q@k products differ by ~1e-3 relative, which propagates into `p` and swamps
    the thing being tested; the alternative --- a 1e-2 tolerance --- would pass
    for a backward that had the dropout rescaling wrong.
    """
    dropout_rate = 0.25
    q, k, v, do = self._inputs()
    dense_mask = jnp.array(self._mask(is_causal=True)[:, :])
    dropout_mask = jax.jit(
        partial(
            _get_dropout_mask,
            self.NUM_HEADS,
            self.SEQ_LEN,
            self.SEQ_LEN,
            self._config(dropout_rate),
        )
    )(random.key(11))

    fwd = lambda q, k, v: base.attention_reference(
        q,
        k,
        v,
        dense_mask,
        dropout_mask=dropout_mask,
        is_mqa=False,
        dropout_rate=dropout_rate,
        save_residuals=True,
    )
    with jax.default_matmul_precision("highest"):
      o, stats = fwd(q, k, v)
      dq_ref, dk_ref, dv_ref, _ = base.attention_reference_vjp(
          do,
          q,
          k,
          v,
          dense_mask,
          None,
          None,
          o,
          stats["logsumexp"],
          dropout_mask,
          is_mqa=False,
          backward_impl="flash",
          dropout_rate=dropout_rate,
      )

      grads = jax.grad(
          lambda q, k, v: jnp.sum(fwd(q, k, v)[0] * do), argnums=(0, 1, 2)
      )(q, k, v)
    for name, g, g_ref in zip(
        ("dq", "dk", "dv"), grads, (dq_ref, dk_ref, dv_ref)
    ):
      with self.subTest(name):
        self.assertLess(_rel_l2(g, g_ref), 3e-5)

  @parameterized.product(
      band_and_dq=((False, 1), (True, 1), (True, None), (True, 3)),
      scaled_q=(False, True),
      qk_dtype=("bfloat16", "float8_e4m3fn"),
  )
  def test_diag_band_skip_and_vmem_dq_reduction(
      self, band_and_dq, scaled_q, qk_dtype
  ):
    """Row-band diagonal skip and VMEM dq reduction match the stock bwd."""
    diag_band_skip, dq_reduction_steps = band_and_dq
    seq_len, num_heads, head_dim_qk, block = 2048, 2, 192, 512
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = (random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        qk_dtype
    )
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        qk_dtype
    )
    v = (random.normal(k3, (num_heads, seq_len, 128)) * 0.5).astype(
        jnp.bfloat16
    )
    do = (random.normal(k4, (num_heads, seq_len, 128)) * 0.5).astype(
        jnp.bfloat16
    )
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    def grads(optimized: bool):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          use_fused_bwd_kernel=True,
          residual_checkpoint_name="context",
          qk_diag_grid=4,
          interpret=self.INTERPRET,
          use_base2_exp=scaled_q,
          dkv_reuse_scaled_q=scaled_q,
          q_prescaled_log2e=scaled_q,
          qk_diag_skip=optimized,
          diag_band_skip=optimized and diag_band_skip,
          dq_reduction_steps=dq_reduction_steps if optimized else None,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(attn, q, k, v)
        return vjp(do)

      return jax.jit(bwd)(q, k, v, do)

    for r, g in zip(grads(False), grads(True)):
      self._assert_allclose(g, r, atol=2e-2, rtol=2e-2)

  @parameterized.parameters(False, True)
  def test_sublane_residuals_bit_exact(self, fuse_reciprocal):
    """Residual rows (block_q % 128 == 0) match lane-broadcast residuals.

    block_q=64 keeps the forward residuals lane-broadcast; 128 stores them as
    sublane rows. The output, stats, dq, dk and dv are bit-identical.
    """
    seq_len, num_heads = 1024, 2
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = random.normal(k1, (num_heads, seq_len, 128), jnp.bfloat16)
    k = random.normal(k2, (num_heads, seq_len, 128), jnp.bfloat16)
    v = random.normal(k3, (num_heads, seq_len, 128), jnp.bfloat16)
    do = random.normal(k4, (num_heads, seq_len, 128), jnp.bfloat16)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    def run(bq):
      config = splash.SplashConfig(
          block_q=bq,
          block_kv=256,
          block_kv_compute=256,
          block_q_dkv=256,
          block_kv_dkv=256,
          block_kv_dkv_compute=256,
          use_fused_bwd_kernel=True,
          residual_checkpoint_name="context",
          fuse_reciprocal=fuse_reciprocal,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      attn_stats = splash.make_splash_mha_single_device(
          mask, config=config, save_residuals=True
      )

      def fwd_bwd(q, k, v, do):
        out, vjp = jax.vjp(attn, q, k, v)
        _, stats = attn_stats(q, k, v)
        return out, stats["logsumexp"], stats["max_logits"], *vjp(do)

      # The forward kernel's residual outputs (logsumexp or l, and max logits)
      # use the row layout only when bq is a multiple of 128.
      jaxpr = jax.make_jaxpr(lambda q, k, v: jax.vjp(attn, q, k, v)[0])(q, k, v)
      pallas_eqns = [
          sub_e
          for e in jaxpr.jaxpr.eqns
          if e.primitive.name == "jit"
          for sub_e in e.params["jaxpr"].eqns
          if sub_e.primitive.name == "pallas_call"
      ]
      expected_residual_shape = (
          (num_heads, splash.NUM_SUBLANES, seq_len)
          if bq % splash.NUM_LANES == 0
          else (num_heads, seq_len, splash.NUM_LANES)
      )
      self.assertEqual(
          [x.aval.shape for x in pallas_eqns[0].outvars[1:]],
          [expected_residual_shape, expected_residual_shape],
      )

      return jax.jit(fwd_bwd)(q, k, v, do)

    for r, o in zip(run(64), run(128)):
      np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

  @parameterized.product(
      mask_kind=("causal", "local", "full"),
      is_mqa=(False, True),
      bkv_compute_div=(1, 2),
      dtype=("bfloat16", "float32"),
  )
  def test_dq_reduction_steps_1_non_contiguous_grid(
      self, mask_kind, is_mqa, bkv_compute_div, dtype
  ):
    """dq_reduction_steps=1 uses a 1x dq buffer on non-contiguous dkv grids."""
    seq_len, num_q_heads, num_kv_heads, head_dim, block = 1024, 4, 2, 128, 256
    bkv_compute = block // bkv_compute_div
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    kv_shape = (
        (seq_len, head_dim) if is_mqa else (num_kv_heads, seq_len, head_dim)
    )
    q = (random.normal(k1, (num_q_heads, seq_len, head_dim)) * 0.5).astype(
        dtype
    )
    k = (random.normal(k2, kv_shape) * 0.5).astype(dtype)
    v = (random.normal(k3, kv_shape) * 0.5).astype(dtype)
    do = (random.normal(k4, (num_q_heads, seq_len, head_dim)) * 0.5).astype(
        dtype
    )

    if mask_kind == "causal":
      mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    elif mask_kind == "local":
      mask = mask_lib.LocalMask(
          shape=(seq_len, seq_len), window_size=(2 * block, 0), offset=0
      )
    else:
      mask = mask_lib.FullMask(_shape=(seq_len, seq_len))

    make_fn = (
        splash.make_splash_mqa_single_device
        if is_mqa
        else splash.make_splash_mha_single_device
    )
    layout = (
        splash.QKVLayout.SEQ_MINOR
        if bkv_compute_div == 2 and dtype == "bfloat16"
        else splash.QKVLayout.HEAD_DIM_MINOR
    )
    segment_ids = None
    if mask_kind == "causal" and is_mqa and bkv_compute_div == 1:
      # Last q block has segment_id=2 while kv has only {0, 1}, so
      # _refine_mask_info_with_segments prunes all tiles for the last q block;
      # dq for that block must remain zero-initialized in HBM.
      q_seg = jnp.concatenate([
          jnp.zeros(seq_len - block, dtype=jnp.int32),
          jnp.full(block, 2, dtype=jnp.int32),
      ])
      kv_seg = jnp.concatenate([
          jnp.zeros(seq_len - block, dtype=jnp.int32),
          jnp.ones(block, dtype=jnp.int32),
      ])
      segment_ids = base.SegmentIds(q=q_seg, kv=kv_seg)

    def run_bwd(dq_reduction_steps, mask_arg=mask, seg_ids=segment_ids):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=bkv_compute,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=bkv_compute,
          q_layout=layout,
          k_layout=layout,
          v_layout=layout,
          use_fused_bwd_kernel=True,
          dq_reduction_steps=dq_reduction_steps,
          interpret=self.INTERPRET,
      )
      attn = make_fn(mask_arg, config=config)

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(
            lambda q_, k_, v_: attn(q_, k_, v_, segment_ids=seg_ids), q, k, v
        )
        return vjp(do)

      return bwd

    bwd_1 = run_bwd(1)
    jaxpr = jax.make_jaxpr(bwd_1)(q, k, v, do)
    pallas_eqns = [
        sub_e
        for e in jaxpr.jaxpr.eqns
        if e.primitive.name == "jit"
        for sub_e in e.params["jaxpr"].eqns
        if sub_e.primitive.name == "pallas_call"
    ]
    self.assertLen(pallas_eqns, 2)
    self.assertEqual(
        getattr(pallas_eqns[-1].outvars[0].aval, "shape", None), q.shape
    )
    self.assertIn(
        0, dict(pallas_eqns[-1].params["input_output_aliases"]).values()
    )

    atol = 2e-2 if dtype == "bfloat16" else 1e-3
    grads_ref = jax.jit(run_bwd(3))(q, k, v, do)
    grads_1 = jax.jit(bwd_1)(q, k, v, do)
    for r, g in zip(grads_ref, grads_1):
      self._assert_allclose(g, r, atol=atol, rtol=atol)

    if (
        mask_kind == "causal"
        and not is_mqa
        and bkv_compute_div == 1
        and dtype == "bfloat16"
    ):
      dyn_config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=bkv_compute,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=bkv_compute,
          use_fused_bwd_kernel=True,
          dq_reduction_steps=1,
          interpret=self.INTERPRET,
      )
      dyn_attn = splash.make_dynamic_splash_mha(
          jnp.asarray(mask[:, :]), config=dyn_config
      )
      grads_dyn = jax.jit(
          lambda q, k, v, do: jax.vjp(dyn_attn, q, k, v)[1](do)
      )(q, k, v, do)
      for r, g in zip(grads_ref, grads_dyn):
        self._assert_allclose(g, r, atol=atol, rtol=atol)

    if mask_kind == "full" and not is_mqa and dtype == "bfloat16":
      # Single Q head and single Q block (q_steps=1, num_q_heads=1, kv_steps=4)
      # on the static 3D grid: consecutive KV steps target the same (h=0, i=0)
      # output block and must accumulate across all KV steps in VMEM.
      q_single = q[:1, :block, :]
      do_single = do[:1, :block, :]
      k_single = k[:1, :, :]
      v_single = v[:1, :, :]
      single_mask = mask_lib.FullMask(_shape=(block, seq_len))
      grads_single_ref = jax.jit(run_bwd(3, single_mask, None))(
          q_single, k_single, v_single, do_single
      )
      bwd_single_1 = run_bwd(1, single_mask, None)
      single_jaxpr = jax.make_jaxpr(bwd_single_1)(
          q_single, k_single, v_single, do_single
      )
      single_pallas_eqns = [
          sub_e
          for e in single_jaxpr.jaxpr.eqns
          if e.primitive.name == "jit"
          for sub_e in e.params["jaxpr"].eqns
          if sub_e.primitive.name == "pallas_call"
      ]
      self.assertNotIn(
          0,
          dict(single_pallas_eqns[-1].params["input_output_aliases"]).values(),
      )
      grads_single_1 = jax.jit(bwd_single_1)(
          q_single, k_single, v_single, do_single
      )
      for r, g in zip(grads_single_ref, grads_single_1):
        self._assert_allclose(g, r, atol=atol, rtol=atol)

    if (
        mask_kind == "local"
        and not is_mqa
        and bkv_compute_div == 1
        and dtype == "bfloat16"
    ):
      contig_mask = mask_lib.LocalMask(
          shape=(seq_len, seq_len), window_size=(block, 0), offset=0
      )
      bwd_contig_1 = run_bwd(1, contig_mask, None)
      contig_jaxpr = jax.make_jaxpr(bwd_contig_1)(q, k, v, do)
      contig_pallas_eqns = [
          sub_e
          for e in contig_jaxpr.jaxpr.eqns
          if e.primitive.name == "jit"
          for sub_e in e.params["jaxpr"].eqns
          if sub_e.primitive.name == "pallas_call"
      ]
      self.assertNotIn(
          0,
          dict(contig_pallas_eqns[-1].params["input_output_aliases"]).values(),
      )
      grads_contig_ref = jax.jit(run_bwd(3, contig_mask, None))(q, k, v, do)
      grads_contig_1 = jax.jit(bwd_contig_1)(q, k, v, do)
      for r, g in zip(grads_contig_ref, grads_contig_1):
        self._assert_allclose(g, r, atol=atol, rtol=atol)

  @parameterized.product(
      dq_reduction_steps=(None, 3),
      qk_diag_grid=(2, 4),
      q_layout=(
          splash.QKVLayout.HEAD_DIM_MINOR,
          splash.QKVLayout.SEQ_MINOR,
      ),
      is_mqa=(False, True),
      use_segments=(False, True),
  )
  def test_diag_band_skip_multi_block_without_vmem_dq(
      self, dq_reduction_steps, qk_diag_grid, q_layout, is_mqa, use_segments
  ):
    """Row-band diagonal skip matches stock bwd when q_steps > 2."""
    seq_len, num_q_heads, block = 2048, 2, 512
    head_dim_qk, head_dim_v = 192, 128
    k1, k2, k3, k4 = random.split(random.key(1), 4)
    q = (random.normal(k1, (num_q_heads, seq_len, head_dim_qk)) * 0.5).astype(
        jnp.bfloat16
    )
    kv_shape = (
        (seq_len, head_dim_qk)
        if is_mqa
        else (num_q_heads, seq_len, head_dim_qk)
    )
    v_shape = (
        (seq_len, head_dim_v) if is_mqa else (num_q_heads, seq_len, head_dim_v)
    )
    k = (random.normal(k2, kv_shape) * 0.5).astype(jnp.bfloat16)
    v = (random.normal(k3, v_shape) * 0.5).astype(jnp.bfloat16)
    do = (random.normal(k4, (num_q_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    segment_ids = None
    if use_segments:
      seg = jnp.concatenate([
          jnp.zeros(700, dtype=jnp.int32),
          jnp.ones(seq_len - 700, dtype=jnp.int32),
      ])
      segment_ids = splash.SegmentIds(q=seg, kv=seg)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    make_fn = (
        splash.make_splash_mqa_single_device
        if is_mqa
        else splash.make_splash_mha_single_device
    )

    def grads(optimized: bool):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          q_layout=q_layout,
          use_fused_bwd_kernel=True,
          use_base2_exp=True,
          qk_diag_grid=qk_diag_grid,
          interpret=self.INTERPRET,
          qk_diag_skip=optimized,
          diag_band_skip=optimized,
          dq_reduction_steps=dq_reduction_steps if optimized else None,
      )
      attn = make_fn(mask, config=config)

      def bwd(q, k, v, do):
        _, vjp = jax.vjp(
            lambda q_, k_, v_: attn(q_, k_, v_, segment_ids=segment_ids),
            q,
            k,
            v,
        )
        return vjp(do)

      return jax.jit(bwd)(q, k, v, do)

    for r, g in zip(grads(False), grads(True)):
      self._assert_allclose(g, r, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      qk_diag_grid=(2, 4),
      q_layout=(
          splash.QKVLayout.HEAD_DIM_MINOR,
          splash.QKVLayout.SEQ_MINOR,
      ),
      kv_layout=(
          splash.QKVLayout.HEAD_DIM_MINOR,
          splash.QKVLayout.SEQ_MINOR,
      ),
      qk_dtype=("bfloat16", "float8_e4m3fn"),
      extra=("none", "segments", "sinks_and_softcap"),
  )
  def test_diag_band_skip_square_forward(
      self, qk_diag_grid, q_layout, kv_layout, qk_dtype, extra
  ):
    """Row-band diagonal skip matches stock on square forward causal blocks."""
    seq_len, num_heads, block = 1024, 2, 512
    head_dim_qk, head_dim_v = 192, 128
    k1, k2, k3, k4 = random.split(random.key(2), 4)
    is_fp8 = qk_dtype == "float8_e4m3fn"
    q_f32 = random.normal(k1, (num_heads, seq_len, head_dim_qk)) * 0.5
    if is_fp8:
      q_f32 = q_f32 * math.log2(math.e)
    q = q_f32.astype(qk_dtype)
    k = (random.normal(k2, (num_heads, seq_len, head_dim_qk)) * 0.5).astype(
        qk_dtype
    )
    v = (random.normal(k3, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    do = (random.normal(k4, (num_heads, seq_len, head_dim_v)) * 0.5).astype(
        jnp.bfloat16
    )
    segment_ids = None
    if extra == "segments":
      seg = jnp.concatenate([
          jnp.zeros(300, dtype=jnp.int32),
          jnp.ones(seq_len - 300, dtype=jnp.int32),
      ])
      segment_ids = splash.SegmentIds(q=seg, kv=seg)
    sinks = (
        jnp.array([0.3, -0.4], dtype=jnp.float32)
        if extra == "sinks_and_softcap"
        else None
    )
    soft_cap = 15.0 if extra == "sinks_and_softcap" else None
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))

    def run(optimized: bool):
      config = splash.SplashConfig(
          block_q=block,
          block_kv=block,
          block_kv_compute=block,
          block_q_dkv=block,
          block_kv_dkv=block,
          block_kv_dkv_compute=block,
          q_layout=q_layout,
          k_layout=kv_layout,
          v_layout=kv_layout,
          use_fused_bwd_kernel=True,
          use_base2_exp=True,
          q_prescaled_log2e=is_fp8,
          attn_logits_soft_cap=soft_cap,
          qk_diag_grid=qk_diag_grid,
          interpret=self.INTERPRET,
          qk_diag_skip=optimized,
          diag_band_skip=optimized,
          dq_reduction_steps=3 if optimized else None,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)

      def fwd_and_bwd(q, k, v, do):
        out, vjp = jax.vjp(
            lambda q_, k_, v_: attn(
                q_, k_, v_, segment_ids=segment_ids, sinks=sinks
            ),
            q,
            k,
            v,
        )
        return out, *vjp(do)

      return jax.jit(fwd_and_bwd)(q, k, v, do)

    ref_vals = run(False)
    opt_vals = run(True)
    for r, g in zip(ref_vals, opt_vals):
      self._assert_allclose(g, r, atol=2e-2, rtol=2e-2)

  @parameterized.parameters(
      (512, 1024, 128, jnp.bfloat16, True),
      (1024, 1024, 256, jnp.bfloat16, True),
      (512, 1024, 256, jnp.bfloat16, False),
      (512, 1024, 256, jnp.float32, True),
      (1024, 256, 256, jnp.bfloat16, False),
      (128, 128, 128, jnp.bfloat16, False),
      (256, 2048, 192, jnp.bfloat16, False),
      (1024, 1024, 512, jnp.bfloat16, False),
      (2048, 2048, 512, jnp.bfloat16, True),
      (128, 128, 32, jnp.float32, True),
      (512, 512, 128, jnp.float8_e4m3fn, False),
      (512, 512, 128, jnp.float8_e5m2, False),
      (512, 512, 124, jnp.bfloat16, False),
  )
  def test_use_transposed_dq_matmul(
      self, k_rows, q_cols, head_dim, k_dtype, expected
  ):
    self.assertEqual(
        splash._use_transposed_dq_matmul(k_rows, q_cols, head_dim, k_dtype),
        expected,
    )

  @parameterized.parameters(jnp.float8_e4m3fn, jnp.float8_e5m2)
  def test_dq_matmul_sub16bit_avoids_8bit_transpose(self, k_dtype):
    ds = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    ds_lo = jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((512, 128), k_dtype)
    jaxpr = jax.make_jaxpr(splash._dq_matmul)(ds, ds_lo, k)
    transposes = [
        e for e in jaxpr.jaxpr.eqns if e.primitive.name == "transpose"
    ]
    self.assertNotEmpty(transposes)
    for eqn in transposes:
      aval = eqn.invars[0].aval
      assert isinstance(aval, jax.core.ShapedArray)
      self.assertGreaterEqual(aval.dtype.itemsize, 2)

  @parameterized.named_parameters(
      dict(
          testcase_name="d64_bf16_transposed",
          head_dim=64,
          seq_len=512,
          bq=256,
          bkv=256,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d128_bf16_small_direct",
          head_dim=128,
          seq_len=256,
          bq=128,
          bkv=128,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d128_bf16_transposed",
          head_dim=128,
          seq_len=1024,
          bq=512,
          bkv=512,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d128_bf16_band_skip",
          head_dim=128,
          seq_len=1024,
          bq=512,
          bkv=512,
          dtype=jnp.bfloat16,
          diag_band_skip=True,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d128_bf16_seq_minor",
          head_dim=128,
          seq_len=1024,
          bq=512,
          bkv=512,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.SEQ_MINOR,
      ),
      dict(
          testcase_name="d256_bf16_direct",
          head_dim=256,
          seq_len=512,
          bq=256,
          bkv=256,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d256_bf16_transposed_band_skip",
          head_dim=256,
          seq_len=2048,
          bq=1024,
          bkv=1024,
          dtype=jnp.bfloat16,
          diag_band_skip=True,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d256_bf16_narrow_q_direct",
          head_dim=256,
          seq_len=1024,
          bq=256,
          bkv=1024,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d256_f32_transposed",
          head_dim=256,
          seq_len=1024,
          bq=1024,
          bkv=512,
          dtype=jnp.float32,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d512_bf16_direct",
          head_dim=512,
          seq_len=512,
          bq=256,
          bkv=256,
          dtype=jnp.bfloat16,
          diag_band_skip=False,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="d512_bf16_band_skip",
          head_dim=512,
          seq_len=512,
          bq=256,
          bkv=256,
          dtype=jnp.bfloat16,
          diag_band_skip=True,
          k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
      ),
  )
  def test_dkv_dq_matmul_equivalence(
      self, head_dim, seq_len, bq, bkv, dtype, diag_band_skip, k_layout
  ):
    """Fused dkv with reused cast ds and byte-cost dq matmul matches f32 ref."""
    num_q_heads, num_kv_heads = 2, 1
    k1, k2, k3, k4 = random.split(random.key(11), 4)
    scale = head_dim**-0.5
    q = (
        random.normal(k1, (num_q_heads, seq_len, head_dim), jnp.float32) * scale
    ).astype(dtype)
    k = random.normal(k2, (num_kv_heads, seq_len, head_dim), dtype)
    v = random.normal(k3, (num_kv_heads, seq_len, head_dim), dtype)
    do = random.normal(k4, (num_q_heads, seq_len, head_dim), dtype)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    config = splash.SplashConfig(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv,
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv,
        k_layout=k_layout,
        use_fused_bwd_kernel=True,
        use_base2_exp=True,
        qk_diag_skip=diag_band_skip,
        qk_diag_grid=2,
        diag_band_skip=diag_band_skip,
        dq_reduction_steps=3 if diag_band_skip else None,
        interpret=self.INTERPRET,
    )
    attn = splash.make_splash_mha_single_device(mask, config=config)
    out, vjp = jax.vjp(attn, q, k, v)
    dq, dk, dv = vjp(do)
    ref_out, ref_vjp = jax.vjp(
        lambda q_, k_, v_: base.attention_reference(
            q_, k_, v_, mask[:, :], is_mqa=False
        ),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
    )
    ref_dq, ref_dk, ref_dv = ref_vjp(do.astype(jnp.float32))
    for g, r in zip((out, dq, dk, dv), (ref_out, ref_dq, ref_dk, ref_dv)):
      self.assertTrue(jnp.isfinite(g).all())
      self.assertLess(_rel_l2(g, r), 1e-2)

  def test_sinks_grad_preserves_dtype(self):
    seq_len, num_heads, head_dim = 128, 4, 128
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = random.uniform(k1, (num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = random.uniform(k2, (num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = random.uniform(k3, (num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    sinks = random.uniform(k4, (num_heads,), dtype=jnp.float32)
    mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
    config = splash.SplashConfig(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        interpret=self.INTERPRET,
    )
    attn = splash.make_splash_mha_single_device(mask, config=config)

    # Second cotangent path (sinks * 0.0) exercises JAX add_tangents dtype.
    def loss_fn(q_, k_, v_, sinks_):
      out = attn(q_, k_, v_, sinks=sinks_)
      return jnp.sum(out.astype(jnp.float32)) + jnp.sum(sinks_ * 0.0)

    dq, dk, dv, dsinks = jax.grad(loss_fn, argnums=(0, 1, 2, 3))(q, k, v, sinks)
    self.assertEqual(dsinks.dtype, jnp.float32)
    self.assertTrue(jnp.isfinite(dsinks).all())
    self.assertEqual(dq.dtype, jnp.bfloat16)
    self.assertEqual(dk.dtype, jnp.bfloat16)
    self.assertEqual(dv.dtype, jnp.bfloat16)

  @parameterized.parameters((1, 3), (2, 2), (3, 1), (4, 1), (8, 1))
  def test_dq_ring_slots(self, revisit_stride, expected):
    self.assertEqual(splash._dq_ring_slots(revisit_stride), expected)

  def test_dq_ring_slots_invalid(self):
    for bad in (0, -1):
      with self.assertRaises(ValueError):
        splash._dq_ring_slots(bad)

  def _dkv_pallas_eqn(self, fn, *args):
    jaxpr = jax.make_jaxpr(fn)(*args)
    pallas_eqns = []
    for eqn in jaxpr.jaxpr.eqns:
      if eqn.primitive.name != "jit":
        continue
      for sub_eqn in eqn.params["jaxpr"].eqns:
        if sub_eqn.primitive.name == "pallas_call":
          pallas_eqns.append(sub_eqn)
    self.assertLen(pallas_eqns, 2)
    return pallas_eqns[-1]

  def _check_dq_ring_sizing(
      self,
      *,
      num_q_heads,
      num_kv_heads,
      dq_reduction_steps,
      expected_slots,
      expected_buf,
      q_seq_len=1024,
      kv_seq_len=1024,
      is_mqa=False,
      bkv=256,
      bkv_compute=256,
      mask_kind="causal",
      diag_band_skip=False,
      use_segments=False,
      dynamic_mask=False,
      expect_dkv_in_vmem=False,
  ):
    """Checks the dkv kernel's dq ring shape and buffering, and its numerics."""
    bq, head_dim = 256, 128
    k1, k2, k3, k4 = random.split(random.key(19), 4)
    kv_shape = (
        (kv_seq_len, head_dim)
        if is_mqa
        else (num_kv_heads, kv_seq_len, head_dim)
    )
    q = (
        random.normal(k1, (num_q_heads, q_seq_len, head_dim), jnp.float32)
        * head_dim**-0.5
    ).astype(jnp.bfloat16)
    k = random.normal(k2, kv_shape, jnp.bfloat16)
    v = random.normal(k3, kv_shape, jnp.bfloat16)
    do = random.normal(k4, (num_q_heads, q_seq_len, head_dim), jnp.bfloat16)
    if mask_kind == "causal":
      mask = mask_lib.CausalMask(shape=(q_seq_len, kv_seq_len))
    elif mask_kind == "almost_full":
      # One masked entry forces a dynamic grid (`active_rows is not None`)
      # while keeping all `kv_steps` blocks active on the single `q_block=0`.
      arr = np.ones((q_seq_len, kv_seq_len), dtype=np.bool_)
      arr[0, -1] = False
      mask = mask_lib.NumpyMask(arr)
    else:
      mask = mask_lib.FullMask(_shape=(q_seq_len, kv_seq_len))
    segment_ids = None
    if use_segments:
      seg = jnp.concatenate([
          jnp.zeros(384, dtype=jnp.int32),
          jnp.ones(q_seq_len - 384, dtype=jnp.int32),
      ])
      segment_ids = base.SegmentIds(q=seg, kv=seg)

    config = splash.SplashConfig(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv_compute,
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv_compute,
        use_fused_bwd_kernel=True,
        use_base2_exp=True,
        qk_diag_skip=diag_band_skip,
        diag_band_skip=diag_band_skip,
        dq_reduction_steps=dq_reduction_steps,
        interpret=self.INTERPRET,
    )
    if dynamic_mask:
      attn = splash.make_dynamic_splash_mha(
          jnp.asarray(mask[:, :]), config=config
      )
    elif is_mqa:
      attn = splash.make_splash_mqa_single_device(mask, config=config)
    else:
      attn = splash.make_splash_mha_single_device(mask, config=config)

    def bwd(q_, k_, v_, do_):
      out_, vjp_ = jax.vjp(
          lambda qq, kk, vv: attn(qq, kk, vv, segment_ids=segment_ids),
          q_,
          k_,
          v_,
      )
      return (out_, *vjp_(do_))

    dkv_eqn = self._dkv_pallas_eqn(bwd, q, k, v, do)
    dq_aval = dkv_eqn.outvars[0].aval
    assert isinstance(dq_aval, jax.core.ShapedArray)
    expected_dq_shape = (
        q.shape if expected_slots == 1 else (expected_slots, *q.shape)
    )
    self.assertEqual(dq_aval.shape, expected_dq_shape)
    aliases = dict(dkv_eqn.params["input_output_aliases"])
    self.assertIn(0, aliases.values())
    if expect_dkv_in_vmem:
      self.assertNotIn(1, aliases.values())
      self.assertNotIn(2, aliases.values())
    gm = dkv_eqn.params["grid_mapping"]
    dq_out_bm = gm.block_mappings[gm.num_inputs]
    self.assertEqual(dq_out_bm.pipeline_mode.buffer_count, expected_buf)

    out, dq, dk, dv = jax.jit(bwd)(q, k, v, do)
    ref_out, ref_vjp = jax.vjp(
        lambda q_, k_, v_: base.attention_reference(
            q_, k_, v_, mask[:, :], segment_ids=segment_ids, is_mqa=is_mqa
        ),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
    )
    ref_dq, ref_dk, ref_dv = ref_vjp(do.astype(jnp.float32))
    for g, r in zip((out, dq, dk, dv), (ref_out, ref_dq, ref_dk, ref_dv)):
      self.assertTrue(jnp.isfinite(g).all())
      self.assertLess(_rel_l2(g, r), 1e-2)

  @parameterized.product(
      q_heads_per_kv_head=(1, 2, 3, 4),
      dq_reduction_steps=(1, 3),
  )
  def test_grouped_dkv_dq_ring_sizing(
      self, q_heads_per_kv_head, dq_reduction_steps
  ):
    """Head-grouped dkv sizes dq slots by GQA ratio and matches reference."""
    self._check_dq_ring_sizing(
        num_q_heads=2 * q_heads_per_kv_head,
        num_kv_heads=2,
        dq_reduction_steps=dq_reduction_steps,
        expected_slots=(
            1
            if dq_reduction_steps == 1
            else splash._dq_ring_slots(q_heads_per_kv_head)
        ),
        expected_buf=(
            1 if dq_reduction_steps == 1 and q_heads_per_kv_head < 3 else 2
        ),
        expect_dkv_in_vmem=q_heads_per_kv_head >= 3,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="g3_q_steps_1_dynamic_grid_dq3",
          num_q_heads=3,
          num_kv_heads=1,
          dq_reduction_steps=3,
          expected_slots=1,
          expected_buf=2,
          q_seq_len=256,
          mask_kind="almost_full",
      ),
      dict(
          testcase_name="g3_q_steps_1_dynamic_grid_dq1",
          num_q_heads=3,
          num_kv_heads=1,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=2,
          q_seq_len=256,
          mask_kind="almost_full",
      ),
      dict(
          testcase_name="g2_q_steps_1_dynamic_grid_dq3",
          num_q_heads=2,
          num_kv_heads=1,
          dq_reduction_steps=3,
          expected_slots=2,
          expected_buf=2,
          q_seq_len=256,
          mask_kind="almost_full",
      ),
      dict(
          testcase_name="mqa_g3_causal_dq1",
          num_q_heads=3,
          num_kv_heads=1,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=2,
          is_mqa=True,
      ),
      dict(
          testcase_name="g3_bkv_ne_bkv_compute_dq3",
          num_q_heads=6,
          num_kv_heads=2,
          dq_reduction_steps=3,
          expected_slots=1,
          expected_buf=2,
          bkv=512,
      ),
      dict(
          testcase_name="g4_diag_band_skip_dq1",
          num_q_heads=4,
          num_kv_heads=1,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=2,
          diag_band_skip=True,
      ),
      dict(
          testcase_name="g3_segments_dq1",
          num_q_heads=3,
          num_kv_heads=1,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=2,
          use_segments=True,
      ),
      dict(
          testcase_name="dyn_mask_g3_dq3",
          num_q_heads=3,
          num_kv_heads=1,
          dq_reduction_steps=3,
          expected_slots=1,
          expected_buf=2,
          dynamic_mask=True,
      ),
      dict(
          testcase_name="dyn_mask_g2_dq3",
          num_q_heads=4,
          num_kv_heads=2,
          dq_reduction_steps=3,
          expected_slots=2,
          expected_buf=2,
          dynamic_mask=True,
      ),
      dict(
          testcase_name="static_full_mha_stride8_dq3",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=3,
          expected_slots=1,
          expected_buf=2,
          mask_kind="full",
      ),
      dict(
          testcase_name="static_full_mha_stride8_dq1",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=2,
          mask_kind="full",
      ),
      dict(
          testcase_name="static_full_mha_stride2_dq3",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=3,
          expected_slots=2,
          expected_buf=2,
          q_seq_len=256,
          mask_kind="full",
      ),
      dict(
          testcase_name="static_full_mha_stride2_dq1",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=1,
          expected_slots=1,
          expected_buf=1,
          q_seq_len=256,
          mask_kind="full",
      ),
      dict(
          testcase_name="static_full_mha_stride1_dq3",
          num_q_heads=1,
          num_kv_heads=1,
          dq_reduction_steps=3,
          expected_slots=3,
          expected_buf=2,
          q_seq_len=256,
          mask_kind="full",
      ),
  )
  def test_dq_ring_sizing_edge_cases(self, **kwargs):
    """Verifies dq ring sizing across G=3, q_steps=1, MQA, segments, static."""
    self._check_dq_ring_sizing(**kwargs)

  @parameterized.named_parameters(
      dict(
          testcase_name="mha_dq3_segments",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=3,
          mask_kind="full",
          use_segments=True,
          expected_slots=3,
      ),
      dict(
          testcase_name="gqa4_dq3_causal",
          num_q_heads=4,
          num_kv_heads=1,
          dq_reduction_steps=3,
          mask_kind="causal",
          use_segments=False,
          expected_slots=1,
      ),
      dict(
          testcase_name="mha_dq1_causal",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=1,
          mask_kind="causal",
          use_segments=False,
          expected_slots=1,
      ),
      dict(
          testcase_name="gqa4_dq1_causal",
          num_q_heads=4,
          num_kv_heads=1,
          dq_reduction_steps=1,
          mask_kind="causal",
          use_segments=False,
          expected_slots=1,
      ),
      dict(
          testcase_name="static_short_dq_none",
          num_q_heads=2,
          num_kv_heads=2,
          dq_reduction_steps=None,
          mask_kind="full",
          use_segments=False,
          expected_slots=4,
      ),
  )
  def test_dq_accum_float32(
      self,
      num_q_heads,
      num_kv_heads,
      dq_reduction_steps,
      mask_kind,
      use_segments,
      expected_slots,
  ):
    seq_len, bq, bkv, head_dim = 1024, 256, 256, 128
    k1, k2, k3, k4 = random.split(random.key(23), 4)
    q = (
        random.normal(k1, (num_q_heads, seq_len, head_dim), jnp.float32)
        * head_dim**-0.5
    ).astype(jnp.bfloat16)
    k = random.normal(k2, (num_kv_heads, seq_len, head_dim), jnp.bfloat16)
    v = random.normal(k3, (num_kv_heads, seq_len, head_dim), jnp.bfloat16)
    do = random.normal(k4, (num_q_heads, seq_len, head_dim), jnp.bfloat16)
    mask = (
        mask_lib.CausalMask(shape=(seq_len, seq_len))
        if mask_kind == "causal"
        else mask_lib.FullMask(_shape=(seq_len, seq_len))
    )
    segment_ids = None
    if use_segments:
      seg = jnp.concatenate([
          jnp.zeros(384, dtype=jnp.int32),
          jnp.ones(seq_len - 384, dtype=jnp.int32),
      ])
      segment_ids = base.SegmentIds(q=seg, kv=seg)

    def make_bwd(dq_accum_float32):
      config = splash.SplashConfig(
          block_q=bq,
          block_kv=bkv,
          block_kv_compute=bkv,
          block_q_dkv=bq,
          block_kv_dkv=bkv,
          block_kv_dkv_compute=bkv,
          use_fused_bwd_kernel=True,
          dq_reduction_steps=dq_reduction_steps,
          dq_accum_float32=dq_accum_float32,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)

      def bwd(q_, k_, v_, do_):
        out_, vjp_ = jax.vjp(
            lambda qq, kk, vv: attn(qq, kk, vv, segment_ids=segment_ids),
            q_,
            k_,
            v_,
        )
        return (out_, *vjp_(do_))

      return bwd

    bwd_bf16 = make_bwd(False)
    bwd_f32 = make_bwd(True)

    eqn_bf16 = self._dkv_pallas_eqn(bwd_bf16, q, k, v, do)
    eqn_f32 = self._dkv_pallas_eqn(bwd_f32, q, k, v, do)
    aval_bf16 = eqn_bf16.outvars[0].aval
    aval_f32 = eqn_f32.outvars[0].aval
    self.assertIsInstance(aval_bf16, jax.core.ShapedArray)
    self.assertIsInstance(aval_f32, jax.core.ShapedArray)
    expected_shape = (
        q.shape if expected_slots == 1 else (expected_slots, *q.shape)
    )
    self.assertEqual(aval_bf16.shape, expected_shape)
    self.assertEqual(aval_f32.shape, expected_shape)
    self.assertEqual(aval_bf16.dtype, jnp.bfloat16)
    self.assertEqual(aval_f32.dtype, jnp.float32)
    aliases_bf16 = dict(eqn_bf16.params["input_output_aliases"])
    aliases_f32 = dict(eqn_f32.params["input_output_aliases"])
    self.assertEqual(aliases_bf16, aliases_f32)
    if dq_reduction_steps is None:
      self.assertNotIn(0, aliases_f32.values())
    else:
      self.assertIn(0, aliases_f32.values())

    out_bf16, dq_bf16, dk_bf16, dv_bf16 = jax.jit(bwd_bf16)(q, k, v, do)
    out_f32, dq_f32, dk_f32, dv_f32 = jax.jit(bwd_f32)(q, k, v, do)
    self.assertEqual(dq_bf16.dtype, jnp.bfloat16)
    self.assertEqual(dq_f32.dtype, jnp.bfloat16)
    for actual, expected in (
        (out_f32, out_bf16),
        (dk_f32, dk_bf16),
        (dv_f32, dv_bf16),
    ):
      self.assertEqual(actual.dtype, expected.dtype)
      self._assert_array_equal(actual, expected)

    _, ref_vjp = jax.vjp(
        lambda q_, k_, v_: base.attention_reference(
            q_, k_, v_, mask[:, :], segment_ids=segment_ids, is_mqa=False
        ),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
    )
    ref_dq, _, _ = ref_vjp(do.astype(jnp.float32))
    self.assertLess(_rel_l2(dq_f32, ref_dq), 1e-2)

  def test_dq_accum_float32_matches_unreduced_fp32_on_long_kv(self):
    seq_len, bq, bkv, head_dim = 8192, 256, 256, 128
    k1, k2, k3, k4 = random.split(random.key(29), 4)
    q = (
        random.normal(k1, (1, seq_len, head_dim), jnp.float32) * head_dim**-0.5
    ).astype(jnp.bfloat16)
    k = random.normal(k2, (1, seq_len, head_dim), jnp.bfloat16)
    v = random.normal(k3, (1, seq_len, head_dim), jnp.bfloat16)
    do = random.normal(k4, (1, seq_len, head_dim), jnp.bfloat16)
    mask = mask_lib.FullMask(_shape=(seq_len, seq_len))
    seg = jnp.zeros(seq_len, dtype=jnp.int32)
    segment_ids = base.SegmentIds(q=seg, kv=seg)

    def run_dq(dq_reduction_steps, dq_accum_float32, seg_ids):
      config = splash.SplashConfig(
          block_q=bq,
          block_kv=bkv,
          block_kv_compute=bkv,
          block_q_dkv=bq,
          block_kv_dkv=bkv,
          block_kv_dkv_compute=bkv,
          use_fused_bwd_kernel=True,
          dq_reduction_steps=dq_reduction_steps,
          dq_accum_float32=dq_accum_float32,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)
      return jax.jit(
          lambda q_, k_, v_, do_: jax.vjp(
              lambda qq, kk, vv: attn(qq, kk, vv, segment_ids=seg_ids),
              q_,
              k_,
              v_,
          )[1](do_)[0]
      )(q, k, v, do)

    # Static grid with kv_steps=32 > 4 accumulates dQ in float32 without
    # ring-buffer bf16 rounding, providing a kernel-level reference that
    # isolates HBM accumulation rounding from matmul/softmax precision.
    dq_static_f32 = run_dq(None, False, None)
    dq_ring_bf16 = run_dq(3, False, segment_ids)
    dq_ring_f32 = run_dq(3, True, segment_ids)

    err_bf16 = _rel_l2(dq_ring_bf16, dq_static_f32)
    err_f32 = _rel_l2(dq_ring_f32, dq_static_f32)
    self.assertLess(err_f32, err_bf16 / 10.0)
    self.assertLess(err_f32, 1e-4)

  def test_dq_accum_float32_fp8_static(self):
    seq_len, bq, bkv, head_dim = 1280, 256, 256, 128  # kv_steps=5 > 4
    k1, k2, k3, k4 = random.split(random.key(31), 4)
    q_bf16 = (
        random.normal(k1, (2, seq_len, head_dim), jnp.float32) * head_dim**-0.5
    ).astype(jnp.bfloat16)
    q_fp8, _ = base.apply_quantization(
        q_bf16,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=base.QuantizationStrategy.CAST,
        contract_axis=-1,
        apply_log2e_scaling=False,
    )
    k = random.normal(k2, (2, seq_len, head_dim), jnp.bfloat16)
    v = random.normal(k3, (2, seq_len, head_dim), jnp.bfloat16)
    do = random.normal(k4, (2, seq_len, head_dim), jnp.bfloat16)
    mask = mask_lib.FullMask(_shape=(seq_len, seq_len))

    def make_bwd(dq_accum_float32):
      config = splash.SplashConfig(
          block_q=bq,
          block_kv=bkv,
          block_kv_compute=bkv,
          block_q_dkv=bq,
          block_kv_dkv=bkv,
          block_kv_dkv_compute=bkv,
          use_fused_bwd_kernel=True,
          use_base2_exp=False,
          dq_reduction_steps=None,
          dq_accum_float32=dq_accum_float32,
          interpret=self.INTERPRET,
      )
      attn = splash.make_splash_mha_single_device(mask, config=config)

      def bwd(q_, k_, v_, do_):
        out_, vjp_ = jax.vjp(attn, q_, k_, v_)
        return (out_, *vjp_(do_))

      return bwd

    bwd_bf16 = make_bwd(False)
    bwd_f32 = make_bwd(True)

    eqn_bf16 = self._dkv_pallas_eqn(bwd_bf16, q_fp8, k, v, do)
    eqn_f32 = self._dkv_pallas_eqn(bwd_f32, q_fp8, k, v, do)
    aval_bf16 = eqn_bf16.outvars[0].aval
    aval_f32 = eqn_f32.outvars[0].aval
    self.assertIsInstance(aval_bf16, jax.core.ShapedArray)
    self.assertIsInstance(aval_f32, jax.core.ShapedArray)
    self.assertEqual(aval_bf16.shape, (5, *q_fp8.shape))
    self.assertEqual(aval_f32.shape, (5, *q_fp8.shape))
    self.assertEqual(aval_bf16.dtype, jnp.bfloat16)
    self.assertEqual(aval_f32.dtype, jnp.float32)

    out_bf16, dq_bf16, dk_bf16, dv_bf16 = jax.jit(bwd_bf16)(q_fp8, k, v, do)
    out_f32, dq_f32, dk_f32, dv_f32 = jax.jit(bwd_f32)(q_fp8, k, v, do)
    self.assertEqual(dq_bf16.dtype, jnp.bfloat16)
    self.assertEqual(dq_f32.dtype, jnp.bfloat16)
    self.assertTrue(jnp.isfinite(dq_bf16).all())
    self.assertTrue(jnp.isfinite(dq_f32).all())
    for actual, expected in (
        (out_f32, out_bf16),
        (dk_f32, dk_bf16),
        (dv_f32, dv_bf16),
    ):
      self.assertEqual(actual.dtype, expected.dtype)
      self._assert_array_equal(actual, expected)


_B = 128  # Block size and head dim for dKV zero-init tests.


def _num_active_blocks(info: mask_info_lib.MaskInfo) -> int:
  assert info.num_active_blocks is not None
  return int(info.num_active_blocks[0])


def _dkv_zero_init_inputs(seed, qh, kvh, is_mqa, s_q, s_kv):
  keys = jax.random.split(jax.random.key(seed), 4)
  kv_sh = (s_kv, _B) if is_mqa else (kvh, s_kv, _B)
  shs = (
      (qh, s_q, _B),
      kv_sh,
      kv_sh,
      (qh, s_q, _B),
  )
  return tuple(
      jax.random.normal(r, s, jnp.bfloat16) * jnp.bfloat16(c)
      for r, s, c in zip(keys, shs, (_B**-0.5, 0.5, 0.5, 0.5))
  )


def _vjp_with_dirty_pool(fn, do, *primals):
  """Runs `jax.vjp(fn, *primals)` next to dead non-zero buffers shaped like k."""

  @jax.jit
  def run(do, *primals):
    d = [jnp.sin(p.astype(jnp.float32) * 13 + 7.5) * 25 for p in primals[1:3]]
    d = jax.lax.optimization_barrier([*d, *(x.astype(jnp.bfloat16) for x in d)])
    o, vjp_fn = jax.vjp(fn, *primals)
    z = (
        jnp.sum(jnp.stack([x.reshape(-1)[0].astype(jnp.float32) for x in d]))
        * 0.0
    )
    return o, vjp_fn(do + z.astype(do.dtype))

  return run(do, *primals)


def _structured_dkv_case(kind):
  """Returns `(s_kv, mask, segment_ids, empty KV slices)` for `s_q=256`."""
  if kind == "local":
    m = mask_lib.LocalMask((256, 768), (128, 0), 256)
    return 768, m, None, (slice(0, 128), slice(512, 768))
  if kind == "empty_seg":
    m = mask_lib.NumpyMask(np.zeros((256, 128), dtype=bool))
    seg = base.SegmentIds(jnp.zeros(256, jnp.int32), jnp.zeros(128, jnp.int32))
    return 128, m, seg, (slice(0, 128),)
  mask_np = np.zeros((256, 512), dtype=bool)
  mask_np[:, 128:] = True
  kv_ids = jnp.array([0] * 256 + [9] * 256, jnp.int32)
  seg = base.SegmentIds(jnp.zeros(256, jnp.int32), kv_ids)
  return 512, mask_lib.NumpyMask(mask_np), seg, (slice(0, 128), slice(256, 512))


@test_utils.thread_unsafe_test_class()
class SplashAttentionDkvZeroInitTest(test_utils.SplashAttentionTestCase):
  """Tests active-only dKV MaskInfo schedules and zero-initialized dK/dV."""

  def _make_attn(self, mask, is_mqa, is_dyn, cfg):
    p, s = ("dynamic_", "") if is_dyn else ("", "_single_device")
    return getattr(splash, f"make_{p}splash_{'mqa' if is_mqa else 'mha'}{s}")(
        mask, config=cfg
    )

  def _run_and_verify(
      self, fn, q, k, v, do, mask, slices, is_mqa, seg=None, sinks=None
  ):
    primals = (q, k, v) if sinks is None else (q, k, v, sinks)
    o, grads = _vjp_with_dirty_pool(fn, do, *primals)
    for x in (o, *grads):
      self.assertTrue(np.isfinite(np.asarray(x)).all())
    for sl in slices:
      np.testing.assert_array_equal(np.asarray(grads[1][..., sl, :]), 0.0)
      np.testing.assert_array_equal(np.asarray(grads[2][..., sl, :]), 0.0)
    if not np.any(np.asarray(mask)):
      np.testing.assert_array_equal(np.asarray(grads[0]), 0.0)
      return
    f32 = lambda x: None if x is None else x.astype(jnp.float32)
    args = (f32(q), f32(k), f32(v), mask, seg, f32(sinks))
    o_ref, st = base.attention_reference(
        *args, is_mqa=is_mqa, save_residuals=True
    )
    grads_ref = base.attention_reference_vjp(
        do.astype(jnp.float32), *args, o_ref, st["logsumexp"], is_mqa=is_mqa
    )
    np.testing.assert_allclose(o, o_ref, atol=2e-2, rtol=2e-2)
    for g, g_ref in zip(grads, grads_ref):
      assert g_ref is not None
      np.testing.assert_allclose(g, g_ref, atol=8e-2, rtol=8e-2)

  def test_full_kv_static_mask_skips_zeroing_unless_segmented(self):
    mask = mask_lib.CausalMask((512, 512))
    q, k, v, do = _dkv_zero_init_inputs(3, 4, 2, False, 512, 512)
    orig_zeros = jnp.zeros

    def forbid_dk(shape, dtype=None, **kw):
      assert not (shape == k.shape and dtype == jnp.float32)
      return orig_zeros(shape, dtype=dtype, **kw)

    seg = base.SegmentIds(
        jnp.zeros(512, jnp.int32), jnp.array([0] * 384 + [1] * 128, jnp.int32)
    )
    for dq_steps in (1, 3):
      attn = self._make_attn(
          mask, False, False, self._config(dq_reduction_steps=dq_steps)
      )
      self.assertFalse(attn.kwargs["dkv_has_unvisited_kv_rows"])
      jax.clear_caches()
      try:
        with (
            mock.patch.object(splash.jnp, "zeros", forbid_dk),
            mock.patch.object(
                mask_info_lib,
                "zero_unvisited_dkv_rows",
                side_effect=AssertionError("unexpected"),
            ),
        ):
          jax.block_until_ready(jax.vjp(attn, q, k, v)[1](do))
      finally:
        jax.clear_caches()
      fn = lambda q_, k_, v_, a=attn: a(q_, k_, v_, seg)
      m_arr = jnp.asarray(mask[:, :])
      self._run_and_verify(
          fn, q, k, v, do, m_arr, (slice(384, None),), False, seg
      )

  @parameterized.named_parameters(
      ("mha_dq3_zero_where", 2, 2, False, 3),
      ("mqa_dq1_alias_zeros", 2, 1, True, 1),
  )
  def test_dynamic_mask_sets_dkv_has_unvisited_kv_rows(
      self, qh, kvh, is_mqa, dq_steps
  ):
    cfg = self._config(dq_reduction_steps=dq_steps)
    static_attn = self._make_attn(
        mask_lib.FullMask((256, 256)), False, False, cfg
    )
    self.assertFalse(static_attn.kwargs["dkv_has_unvisited_kv_rows"])
    mask_np = np.zeros((256, 512), dtype=bool)
    mask_np[:, :256] = True
    attn = self._make_attn(jnp.asarray(mask_np), is_mqa, True, cfg)
    self.assertTrue(attn.kwargs["dkv_has_unvisited_kv_rows"])
    q, k, v, do = _dkv_zero_init_inputs(7, qh, kvh, is_mqa, 256, 512)
    self._run_and_verify(
        attn, q, k, v, do, jnp.asarray(mask_np), (slice(256, None),), is_mqa
    )

  def _config(self, **kwargs):
    if jax.default_backend() not in ("cpu", "tpu"):
      self.skipTest("Requires CPU interpret or TPU.")
    return splash.SplashConfig(
        block_q=_B,
        block_kv=_B,
        block_q_dkv=_B,
        block_kv_dkv=_B,
        interpret=jax.default_backend() != "tpu",
        **kwargs,
    )

  def _check_empty_kv_tail(self, qh, kvh, is_mqa, s_kv, is_dyn, dq_steps):
    cfg = self._config(dq_reduction_steps=dq_steps)
    q, k, v, do = _dkv_zero_init_inputs(0, qh, kvh, is_mqa, 256, s_kv)
    active = 0 if s_kv == _B else (_B if s_kv >= 1024 else s_kv // 2)
    mask_np = np.zeros((256, s_kv), dtype=bool)
    if active:
      mask_np[:, :active] = np.tril(np.ones((256, active), bool), active - 256)
      mask_np[:, 0] = True
    mask_in = jnp.asarray(mask_np) if is_dyn else mask_lib.NumpyMask(mask_np)
    attn = self._make_attn(mask_in, is_mqa, is_dyn, cfg)
    self.assertTrue(np.isfinite(attn.kwargs["dkv_mask_sparsity"]))
    if not active and not is_dyn:
      self.assertEqual(attn.kwargs["dkv_mask_sparsity"], 0.0)
    if dq_steps is not None:
      assert attn.dkv_mask_info is not None
      n = _num_active_blocks(attn.dkv_mask_info)
      rows = np.asarray(attn.dkv_mask_info.active_rows)[:n]
      self.assertLess(np.unique(rows).size, s_kv // _B)
    self._run_and_verify(
        attn, q, k, v, do, jnp.asarray(mask_np), (slice(active, None),), is_mqa
    )

  @parameterized.named_parameters(
      ("mqa_1of8_dynamic_dq1", 2, 1, True, 1024, True, 1),
      ("gqa_static_dq3", 4, 2, False, 512, False, 3),
      ("gqa_static_dq1", 4, 2, False, 512, False, 1),
      ("gqa_static_dense_grid", 4, 2, False, 512, False, None),
      ("gqa_2step_static_dq1", 4, 2, False, 256, False, 1),
      ("mha_static_dq1", 2, 2, False, 512, False, 1),
      ("mqa_1step_dynamic_dq1", 2, 1, True, 128, True, 1),
      ("gqa_1step_dynamic_dq3", 4, 2, False, 128, True, 3),
      ("mqa_1step_static_dq1", 2, 1, True, 128, False, 1),
      ("gqa_1step_static_dq3", 4, 2, False, 128, False, 3),
  )
  def test_bwd_numerics_with_empty_kv_blocks(
      self, qh, kvh, is_mqa, s_kv, is_dyn, dq_steps
  ):
    self._check_empty_kv_tail(qh, kvh, is_mqa, s_kv, is_dyn, dq_steps)

  @parameterized.named_parameters(
      ("local_mqa_dq3_sinks", "local", 4, 1, 3, False, True, False),
      ("local_gqa_seq_sinks_max_logit", "local", 4, 2, 1, True, True, True),
      ("row0_seg_gqa_dq1", "row0_seg", 4, 2, 1, False, False, False),
      ("row0_seg_gqa_dq3", "row0_seg", 4, 2, 3, False, False, False),
      ("empty_seg_gqa_dq1", "empty_seg", 4, 2, 1, False, False, False),
      ("empty_seg_mqa_dq3", "empty_seg", 2, 1, 3, False, False, False),
  )
  def test_structured_masks_layouts_segments_sinks_and_max_logit(
      self, kind, qh, kvh, dq_steps, seq_minor, use_sinks, use_max_logit
  ):
    lay = (
        splash.QKVLayout.SEQ_MINOR
        if seq_minor
        else splash.QKVLayout.HEAD_DIM_MINOR
    )
    cfg = self._config(
        dq_reduction_steps=dq_steps, q_layout=lay, k_layout=lay, v_layout=lay
    )
    is_mqa = kvh == 1
    s_kv, mask, seg_ids, slices = _structured_dkv_case(kind)
    q, k, v, do = _dkv_zero_init_inputs(17, qh, kvh, is_mqa, 256, s_kv)
    sinks = jax.random.normal(jax.random.key(5), (qh,), jnp.bfloat16)
    sinks = (sinks * jnp.bfloat16(0.5)) if use_sinks else None
    max_l = (
        jnp.linspace(3.5, 4.5, qh, dtype=jnp.float32) if use_max_logit else None
    )
    attn = self._make_attn(mask, is_mqa, False, cfg)
    fn = lambda q_, k_, v_, *s: attn(
        q_, k_, v_, seg_ids, *(s or (None,)), max_logit_value=max_l
    )
    m_arr = jnp.asarray(mask[:, :])
    self._run_and_verify(fn, q, k, v, do, m_arr, slices, is_mqa, seg_ids, sinks)

  def _assert_each_fails(self, target, name, fake, cases, expected_re):
    jax.clear_caches()
    try:
      with mock.patch.object(target, name, side_effect=fake):
        for case in cases:
          with (
              self.subTest(case=case),
              self.assertRaisesRegex(AssertionError, expected_re),
          ):
            self._check_empty_kv_tail(*case)
    finally:
      jax.clear_caches()

  def test_negative_control_without_jnp_zeros_fails(self):
    orig_zeros, shapes = jnp.zeros, {
        (512, _B),
        (2, 512, _B),
    }
    unzeroed = (
        lambda shape, dtype=None, **kw: jnp.full(shape, 7.25, dtype=dtype)
        if (dtype == jnp.float32 and shape in shapes)
        else orig_zeros(shape, dtype=dtype, **kw)
    )
    self._assert_each_fails(
        splash.jnp,
        "zeros",
        unzeroed,
        ((2, 1, True, 512, True, 1), (4, 2, False, 512, False, 1)),
        r"7\.25",
    )

  def test_negative_control_without_jnp_where_fails(self):
    orig_where, shapes = jnp.where, {
        (512, _B),
        (2, 512, _B),
        (2, 256, _B),
    }

    def unmasked(cond, *args, **kw):
      x = args[0] if args else kw.get("x")
      y = args[1] if len(args) > 1 else kw.get("y")
      if (
          x is not None
          and isinstance(y, int)
          and y == 0
          and getattr(x, "shape", None) in shapes
      ):
        return orig_where(cond, x, jnp.full_like(x, 2.875))
      return orig_where(cond, *args, **kw)

    self._assert_each_fails(
        mask_info_lib.jnp,
        "where",
        unmasked,
        (
            (2, 2, False, 512, True, 3),
            (4, 2, False, 512, True, 3),
            (4, 2, False, 256, True, 1),
        ),
        r"2\.875",
    )


if __name__ == "__main__":
  absltest.main()
