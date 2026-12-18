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
"""Pallas Mosaic TPU unpaged (training) Lightning Indexer scores."""

import dataclasses
import itertools
from typing import Annotated, Any, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.lightning_indexer_training import training_base
from tokamax._src.ops.experimental.lightning_indexer_training import training_reference
from tokamax._src.ops.experimental.lightning_indexer_training import training_scores

_BLOCK_Q_CANDIDATES = (512, 256, 128, 64, 32, 16, 8)
_BLOCK_KV_CANDIDATES = (1024, 512, 256, 128)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Block sizes of the unpaged Lightning Indexer score kernels."""

  block_q: Annotated[int, pydantic.Field(gt=0, multiple_of=8)] = 256
  block_kv: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 512
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None


def _largest_divisor(n: int, candidates: tuple[int, ...]) -> int | None:
  return next((c for c in candidates if n % c == 0), None)


def _fits_vmem(
    q,
    block_q: int,
    block_kv: int,
    vmem_limit_bytes: int,
    *,
    w=None,
    dscores=None,
) -> bool:
  """Returns whether fwd, dk, and (optionally halved) dq fit in VMEM."""
  _, _, h, d = q.shape
  if not h * d:
    return False
  q_dtype = q.dtype
  w_dtype = w.dtype if w is not None else jnp.float32
  ds_dtype = dscores.dtype if dscores is not None else jnp.float32
  q_itemsize = jnp.dtype(q_dtype).itemsize
  w_itemsize = jnp.dtype(w_dtype).itemsize
  ds_itemsize = jnp.dtype(ds_dtype).itemsize
  if (
      max(
          training_scores.fwd_vmem_bytes(
              block_q, block_kv, h, d, q_itemsize, w_itemsize
          ),
          training_scores.dk_vmem_bytes(
              block_q, block_kv, h, d, q_itemsize, w_itemsize, ds_itemsize
          ),
      )
      > vmem_limit_bytes
  ):
    return False
  tq_dq = training_scores.fit_dq_block_q(
      block_q,
      block_q,
      block_kv,
      h,
      d,
      q_dtype,
      w_dtype,
      ds_dtype,
      vmem_limit_bytes,
  )
  return (
      tq_dq >= block_q // 2
      and training_scores.dq_vmem_bytes(
          tq_dq, block_kv, h, d, q_itemsize, w_itemsize, ds_itemsize
      )
      <= vmem_limit_bytes
  )


def _block_q_candidates(
    q, w, vmem_limit_bytes: int, dscores=None
) -> tuple[int, ...]:
  """Returns `block_q` candidates satisfying sublane and VMEM constraints."""
  _, _, h, d = q.shape
  if not h * d:
    return ()
  min_bq = max(
      training_scores.min_block_q(q.dtype), training_scores.min_block_q(w.dtype)
  )
  if dscores is not None:
    min_bq = max(min_bq, training_scores.min_block_q(dscores.dtype))
  return tuple(
      c
      for c in _BLOCK_Q_CANDIDATES
      if c >= min_bq
      and _fits_vmem(q, c, 128, vmem_limit_bytes, w=w, dscores=dscores)
  )


def _heuristics_config(ba: op.BoundArguments) -> Config:
  """Picks block sizes that fit in VMEM, preferring the largest divisors."""
  q, w, k = ba.arguments["q"], ba.arguments["weights"], ba.arguments["k"]
  dout = ba.arguments.get("dout")
  t, s = q.shape[1], k.shape[1]
  vmem_limit_bytes = training_scores.default_vmem_limit_bytes()
  candidates = _block_q_candidates(q, w, vmem_limit_bytes, dscores=dout)
  if not candidates:
    raise NotImplementedError(
        f"No block_q fits {q.shape[2]} heads x head_dim {q.shape[3]} in"
        f" {vmem_limit_bytes} bytes of VMEM."
    )
  bq = _largest_divisor(t, candidates) or candidates[-1]
  bkv_candidates = tuple(
      c
      for c in (512, 256, 128)
      if _fits_vmem(q, bq, c, vmem_limit_bytes, w=w, dscores=dout)
  )
  bkv = _largest_divisor(s, bkv_candidates) or bkv_candidates[-1]
  return Config(
      block_q=bq,
      block_kv=bkv,
      vmem_limit_bytes=vmem_limit_bytes,
  )


def _autotuning_configs(ba: op.BoundArguments) -> set[Config]:
  q, w, k = ba.arguments["q"], ba.arguments["weights"], ba.arguments["k"]
  dout = ba.arguments.get("dout")
  t, s = q.shape[1], k.shape[1]
  vmem_limit_bytes = training_scores.default_vmem_limit_bytes()
  configs = {_heuristics_config(ba)}
  for bq, bkv in itertools.product(
      _block_q_candidates(q, w, vmem_limit_bytes, dscores=dout),
      _BLOCK_KV_CANDIDATES,
  ):
    if (
        t % bq == 0
        and s % bkv == 0
        and _fits_vmem(q, bq, bkv, vmem_limit_bytes, w=w, dscores=dout)
    ):
      configs.add(
          Config(block_q=bq, block_kv=bkv, vmem_limit_bytes=vmem_limit_bytes)
      )
  return configs


def _side_inputs(q, k, q_positions, q_segment_ids, kv_segment_ids):
  b, t = q.shape[:2]
  s = k.shape[1]
  return training_reference.canonicalize_side_inputs(
      b, t, s, q_positions, q_segment_ids, kv_segment_ids
  )


def _supported_on(device: jax.Device) -> bool:
  if device.platform != "tpu":
    return False
  try:
    with jax.default_device(device):
      return pltpu.get_tpu_info().generation >= 5
  except (ValueError, RuntimeError):
    return True


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuLightningIndexerScores(
    training_base.LightningIndexerScores[Config]
):
  """Pallas Mosaic TPU unpaged Lightning Indexer scores with a Pallas VJP."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          PallasMosaicTpuLightningIndexerScoresVjp(),
      )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "B T H D"],
      weights: Float[Array, "B T H"],
      k: Float[Array, "B S D"],
      *,
      q_positions: Int[Array, "B T"] | None = None,
      q_segment_ids: Int[Array, "B T"] | None = None,
      kv_segment_ids: Int[Array, "B S"] | None = None,
      causal: bool = True,
      mask_value: training_base.MaskValue = float("-inf"),
      return_residuals: bool = False,
      config: Config,
  ) -> tuple[jax.Array, None]:
    del return_residuals
    qpos, qseg, kseg = _side_inputs(
        q, k, q_positions, q_segment_ids, kv_segment_ids
    )
    out = training_scores.scores_fwd(
        q,
        weights,
        k,
        qpos,
        qseg,
        kseg,
        causal=causal,
        mask_value=mask_value,
        block_q=config.block_q,
        block_kv=config.block_kv,
        vmem_limit_bytes=config.vmem_limit_bytes,
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    return _heuristics_config(ba)

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    return _autotuning_configs(ba)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return _supported_on(device)


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuLightningIndexerScoresVjp(
    op.Op[Any, Any, None, Config, Any]
):
  """Pallas Mosaic TPU VJP of the unpaged Lightning Indexer scores."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False
  supports_batched_args_capture: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      residuals: None,
      out: jax.Array,
      dout: Float[Array, "B T S"],
      q: Float[Array, "B T H D"],
      weights: Float[Array, "B T H"],
      k: Float[Array, "B S D"],
      *,
      q_positions: Int[Array, "B T"] | None = None,
      q_segment_ids: Int[Array, "B T"] | None = None,
      kv_segment_ids: Int[Array, "B S"] | None = None,
      causal: bool = True,
      mask_value: training_base.MaskValue = float("-inf"),
      return_residuals: bool = False,
      config: Config,
  ) -> tuple[dict[str, Any], None]:
    del residuals, out, mask_value, return_residuals
    qpos, qseg, kseg = _side_inputs(
        q, k, q_positions, q_segment_ids, kv_segment_ids
    )
    dq, dw, dk = training_scores.scores_bwd(
        q,
        weights,
        k,
        qpos,
        qseg,
        kseg,
        dout,
        causal=causal,
        block_q=config.block_q,
        block_kv=config.block_kv,
        vmem_limit_bytes=config.vmem_limit_bytes,
    )
    grads: dict[str, Any] = {"q": dq, "weights": dw, "k": dk}
    for name, arr in (
        ("q_positions", q_positions),
        ("q_segment_ids", q_segment_ids),
        ("kv_segment_ids", kv_segment_ids),
    ):
      if arr is not None:
        grads[name] = jnp.zeros(arr.shape, jax.dtypes.float0)
    return grads, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    return _heuristics_config(ba)

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    return _autotuning_configs(ba)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return _supported_on(device)
