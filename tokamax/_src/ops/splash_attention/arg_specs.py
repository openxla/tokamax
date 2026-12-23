# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Splash Attention argument specifications."""

from collections.abc import Sequence
from typing import Any, Final, cast
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import numerics
from tokamax._src.autotuning import arg_spec
from tokamax._src.ops.splash_attention import base

ShapeDtype = jax.ShapeDtypeStruct
Mask = base.Mask


class _PackedDocumentSegmentIds(
    jax.ShapeDtypeStruct, numerics.ArrayInitializer
):
  """Segment ids of documents packed back to back, shape `(*batch, seq_len)`.

  Splash Attention prunes `(q, kv)` tiles whose segment ids are disjoint
  (`_prune_mask_info_for_segment_ids`). A plain `ShapeDtype` would fill `q` and
  `kv` with independent random ints (pruning almost everything), whereas
  constant segment ids never cross document boundaries and cause autotuning to
  pick oversized block sizes relative to packed-document training data.

  Document lengths are drawn from an exponential distribution with mean
  `mean_doc_len` (at least 16 tokens); document `i` of each row gets id `i`.
  The ids depend only on `seed`, not on the initializer's `rng`, so the same
  object can be used for both `SegmentIds.q` and `SegmentIds.kv`.
  """

  def __init__(self, shape: Sequence[int], mean_doc_len: float, seed: int = 0):
    """Initializes the packed-document segment ID initializer.

    Args:
      shape: Output array shape `(*batch, seq_len)`.
      mean_doc_len: Mean document length for exponential sampling.
      seed: Random seed controlling the generated segment IDs.
    """
    jax.ShapeDtypeStruct.__init__(self, shape, jnp.int32)
    self.mean_doc_len = mean_doc_len
    self.seed = seed

  def __call__(self, rng: np.random.Generator) -> np.ndarray:
    del rng  # Unused: q and kv must get the same ids.
    *batch_shape, seq_len = self.shape
    rows = np.random.default_rng(self.seed).spawn(int(np.prod(batch_shape)))
    ids = []
    for row in rows:
      lengths = np.clip(row.exponential(self.mean_doc_len, seq_len), 16, None)
      ends = np.cumsum(lengths.astype(np.int64))
      ids.append(np.searchsorted(ends, np.arange(seq_len), side="right"))
    return np.asarray(ids, np.int32).reshape(self.shape)


def _packed_document_segment_ids(
    seq_len: int, mean_doc_len: float, seed: int = 0
) -> base.SegmentIds:
  """Creates shared packed-document `SegmentIds` for self-attention."""
  ids = cast(
      jax.Array,
      _PackedDocumentSegmentIds((seq_len,), mean_doc_len, seed=seed),
  )
  return base.SegmentIds(q=ids, kv=ids)


def _create_spec(
    name: str,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    head_dim_qk: int,
    head_dim_v: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
    mask: base.Mask = base.CAUSAL_MASK,
    segment_ids: base.SegmentIds | None = None,
    is_mqa: bool = False,
    attn_logits_soft_cap: float | None = None,
    dropout_rate: float = 0.0,
    prng_key: jax.Array | ShapeDtype | None = None,
    project: str = "",
    tags: tuple[arg_spec.Tag, ...] = (),
) -> arg_spec.ArgSpec:
  """Helper to construct an ArgSpec for Splash Attention."""
  q = ShapeDtype((num_q_heads, q_seq_len, head_dim_qk), dtype)
  if is_mqa:
    k = ShapeDtype((kv_seq_len, head_dim_qk), dtype)
    v = ShapeDtype((kv_seq_len, head_dim_v), dtype)
  else:
    k = ShapeDtype((num_kv_heads, kv_seq_len, head_dim_qk), dtype)
    v = ShapeDtype((num_kv_heads, kv_seq_len, head_dim_v), dtype)

  args: dict[str, Any] = {
      "q": q,
      "k": k,
      "v": v,
      "mask": mask,
      "dropout_rate": dropout_rate,
      "prng_key": prng_key,
      "is_mqa": is_mqa,
  }

  if attn_logits_soft_cap is not None:
    args["attn_logits_soft_cap"] = attn_logits_soft_cap

  if segment_ids is not None:
    args["segment_ids"] = segment_ids

  if dropout_rate > 0.0 and prng_key is None:
    args["prng_key"] = ShapeDtype((2,), jnp.uint32)

  return arg_spec.ArgSpec(
      args=args,
      project=project,
      name=name,
      tags=tags,
  )


def _splash_attention_arg_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """Create Splash Attention argument specs."""
  num_q_heads = 32
  num_kv_heads = 8
  head_dim_sizes = [(128, 128), (192, 128), (256, 256)]
  seq_lens = [1024, 1152, 1536, 2048, 4096, 8192, 32768, 131072]
  dropout_rates = [0.0, 0.1]
  specs = []

  for seq_len in seq_lens:
    for head_dim_qk, head_dim_v in head_dim_sizes:
      for dropout_rate in dropout_rates:
        name = f"q32_kv8_s{seq_len}_dqk{head_dim_qk}_dv{head_dim_v}"
        prng_key = None
        if dropout_rate > 0.0:
          name = f"{name}_do{dropout_rate}"
          prng_key = ShapeDtype((2,), jnp.uint32)
        spec = _create_spec(
            name=name,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            q_seq_len=seq_len,
            kv_seq_len=seq_len,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            dtype=jnp.bfloat16,
            mask=base.CAUSAL_MASK,
            is_mqa=False,
            dropout_rate=dropout_rate,
            prng_key=prng_key,
        )
        specs.append(spec)
  return tuple(specs)


def _additional_arg_specs() -> tuple[arg_spec.ArgSpec, ...]:
  """Creates additional causal Splash Attention argument specs."""
  existing = {(128, 128, 4096, 192, 128)}
  shape_groups = (
      # MLA (`d_qk=192, d_v=128`, `H_q == H_kv`).
      (((16, 16),), (4096, 8192), (192, 128)),
      (((32, 32), (64, 64), (128, 128)), (4096, 8192, 32768), (192, 128)),
      # `d=512` causal GQA (e.g. Gemma 4 global layers).
      (((32, 4), (16, 2)), (4096, 8192), (512, 512)),
      # `d=256` causal GQA (e.g. Gemma 3, Qwen 3.5 / 3.8).
      (((64, 4), (32, 2), (16, 8)), (4096, 8192), (256, 256)),
      # `d=128` causal GQA (e.g. Qwen 3).
      (((64, 4), (32, 4)), (8192,), (128, 128)),
  )
  specs = []
  for head_pairs, seq_lens, (d_qk, d_v) in shape_groups:
    for num_q_heads, num_kv_heads in head_pairs:
      for seq_len in seq_lens:
        if (num_q_heads, num_kv_heads, seq_len, d_qk, d_v) in existing:
          continue
        specs.append(
            _create_spec(
                name=(
                    f"q{num_q_heads}_kv{num_kv_heads}_s{seq_len}"
                    f"_dqk{d_qk}_dv{d_v}"
                ),
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                q_seq_len=seq_len,
                kv_seq_len=seq_len,
                head_dim_qk=d_qk,
                head_dim_v=d_v,
            )
        )
  return tuple(specs)


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    (
        _create_spec(
            name="q64_kv8_s8192_dqk128_dv128",
            num_q_heads=64,
            num_kv_heads=8,
            q_seq_len=8192,
            kv_seq_len=8192,
            head_dim_qk=128,
            head_dim_v=128,
            dtype=jnp.bfloat16,
            mask=base.CAUSAL_MASK,
            is_mqa=False,
            tags=("primary",),
        ),
        _create_spec(
            name="q64_kv8_sq16384_skv131072_dqk128_dv128",
            num_q_heads=64,
            num_kv_heads=8,
            q_seq_len=16384,
            kv_seq_len=131072,
            head_dim_qk=128,
            head_dim_v=128,
            dtype=jnp.bfloat16,
            mask=base.CAUSAL_MASK,
            is_mqa=False,
            tags=("primary",),
        ),
        _create_spec(
            name="q128_kv8_s8192_dqk128_dv128",
            num_q_heads=128,
            num_kv_heads=8,
            q_seq_len=8192,
            kv_seq_len=8192,
            head_dim_qk=128,
            head_dim_v=128,
            dtype=jnp.bfloat16,
            mask=base.CAUSAL_MASK,
            is_mqa=False,
            tags=("primary",),
        ),
        _create_spec(
            name="q128_kv128_s4096_dqk192_dv128",
            num_q_heads=128,
            num_kv_heads=128,
            q_seq_len=4096,
            kv_seq_len=4096,
            head_dim_qk=192,
            head_dim_v=128,
            dtype=jnp.bfloat16,
            mask=base.CAUSAL_MASK,
            is_mqa=False,
            tags=("primary",),
        ),
    )
    + _additional_arg_specs()
    + _splash_attention_arg_specs()
    + (
        # Gemma 4 26B training shapes: 8192 tokens of packed documents (mean
        # length 2000), 16 q heads. Global layers are causal; local layers use
        # a 1024-token causal sliding window (`Mask(window_size=(1023, 0))`,
        # matching `base._canonicalize_mask(CausalMask & LocalMask)`).
        _create_spec(
            name="gemma4_26b_global_q16_kv2_s8192_dqk512_dv512",
            num_q_heads=16,
            num_kv_heads=2,
            q_seq_len=8192,
            kv_seq_len=8192,
            head_dim_qk=512,
            head_dim_v=512,
            segment_ids=_packed_document_segment_ids(8192, mean_doc_len=2000),
            tags=("primary",),
        ),
        _create_spec(
            name="gemma4_26b_local_q16_kv8_s8192_dqk256_dv256",
            num_q_heads=16,
            num_kv_heads=8,
            q_seq_len=8192,
            kv_seq_len=8192,
            head_dim_qk=256,
            head_dim_v=256,
            mask=base.Mask(window_size=(1023, 0)),
            segment_ids=_packed_document_segment_ids(8192, mean_doc_len=2000),
            tags=("primary",),
        ),
    )
)
