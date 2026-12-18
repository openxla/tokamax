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
"""Passive reference PyTree schemas shared between `sram_io` and `reg_io`."""

import dataclasses

import jax
from jax.experimental import hijax


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SingleWeightRef[T]:
  """Weight, optional scale, and optional bias references for one projection.

  Attributes:
    weight: Expert weight tensor, BlockSpec, BufferedRef, or VMEM ref.
    scale: Optional quantization scale reference, or None when unquantized.
    bias: Optional bias reference, or None when unbiased.
    global_scale: Optional `[group, 1, out]` global scale reference, or None.
  """

  weight: T
  scale: T | None
  bias: T | None
  global_scale: T | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightRef[T]:
  """Separate gate and up weight references for a fused gated activation.

  Attributes:
    gate: Reference bundle for the gate projection.
    up: Reference bundle for the up projection.
  """

  gate: SingleWeightRef[T]
  up: SingleWeightRef[T]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ContiguousFusedWeightRef[T]:
  """Fused gate and up weights fetched together in one `[K, 2*N]` buffer.

  Attributes:
    weight: Concatenated `[gate | up]` weight reference.
    scale: Optional concatenated quantization scale reference, or None.
    bias: Optional concatenated bias reference, or None.
    global_scale: Optional concatenated global scale reference, or None.
  """

  weight: T
  scale: T | None
  bias: T | None
  global_scale: T | None = None


type WeightRef[T] = (
    SingleWeightRef[T] | FusedWeightRef[T] | ContiguousFusedWeightRef[T]
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class QuantStashSlotRef:
  """Resolved VMEM references for one ring slot of `QuantStash`.

  Attributes:
    stash: VMEM ref `[num_chunks, tile_m, ratio, stash_packing, lanes]` of
      stashed results, one compact tile per chunk.
    scale: VMEM ref `f32[tile_m, lanes]` of per-lane quantization scales.
    inv_scale: VMEM ref `[out_packing * tile_m, lanes]` of replicated
      reciprocal scales in `stash_dtype`.
    ratio: Number of u32 words of `stash_dtype` per u32 word of output dtype.
  """

  stash: hijax.TransformedRef
  scale: hijax.TransformedRef
  inv_scale: hijax.TransformedRef
  ratio: int = dataclasses.field(metadata=dict(static=True))
