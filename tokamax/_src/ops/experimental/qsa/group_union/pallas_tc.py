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
"""TensorCore Pallas TPU entry point for the QSA group union."""

import functools

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_config as config_lib
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_kernel
from tokamax._src.ops.experimental.qsa.group_union import spec


def _resolve_tpu_info(interpret: bool) -> pltpu.TpuInfo | None:
  """Returns active TPU info for live or abstract TPU meshes, else `None`."""
  if interpret:
    return None
  try:
    return pltpu.get_tpu_info()
  except ValueError as err:
    raise NotImplementedError(
        "group_union_pallas_tc requires a TPU backend or an active abstract"
        " TPU mesh unless interpret=True."
    ) from err


@functools.partial(jax.jit, static_argnames=("cfg",))
def _run_pallas_tc(
    blocks: jax.Array,
    first_positions: jax.Array,
    q_lens: jax.Array,
    *,
    cfg: config_lib.GroupUnionConfig,
) -> spec.GroupUnionOutput[jax.Array]:
  """Pads to whole `(tg, R)` tiles, launches the kernel, and slices outputs."""
  num_groups = cfg.spec.num_groups
  tg = cfg.batch_groups
  padded_g = cfg.padded_groups
  pad_g = padded_g - num_groups
  blocks = blocks.reshape(num_groups, -1)
  pad_col = cfg.num_r * cfg.VREG_ELEMS - blocks.shape[1]
  if pad_g > 0 or pad_col > 0:
    blocks = jnp.pad(
        blocks,
        ((0, pad_g), (0, pad_col)),
        constant_values=-1,
    )
  if pad_g > 0:
    first_positions = jnp.pad(first_positions, (0, pad_g))
    q_lens = jnp.pad(q_lens, (0, pad_g))
  out_blocks, out_masks, out_meta = pallas_tc_kernel.launch_pallas_tc_kernel(
      first_positions,
      q_lens,
      blocks.reshape(-1, tg, cfg.num_r, cfg.SUBLANES, cfg.LANES),
      cfg=cfg,
  )
  # The kernel stops at the lossless width; columns past it are always zero.
  kernel_w = cfg.kernel_max_union_blocks
  union_blocks = out_blocks.reshape(padded_g, -1)[:num_groups, :kernel_w]
  page_bitmask = out_masks.reshape(padded_g, -1)[:num_groups, :kernel_w]
  pad_w_cols = cfg.spec.max_union_blocks - kernel_w
  if pad_w_cols > 0:
    pad_w = ((0, 0), (0, pad_w_cols))
    union_blocks = jnp.pad(union_blocks, pad_w)
    page_bitmask = jnp.pad(page_bitmask, pad_w)
  return spec.GroupUnionOutput(
      union_blocks=union_blocks,
      page_bitmask=page_bitmask,
      kv_lens=out_meta[:, 0, :tg].reshape(-1)[:num_groups],
      union_counts=out_meta[:, 1, :tg].reshape(-1)[:num_groups],
  )


def group_union_pallas_tc(
    blocks: jax.Array,  # [G, BQ, K] i32
    first_positions: jax.Array,  # [G] i32
    q_lens: jax.Array,  # [G] i32
    *,
    compress_ratio: int,
    max_union_blocks: int | None = None,
    plan: config_lib.GroupUnionPlan | None = None,
    interpret: bool = False,
) -> spec.GroupUnionOutput[jax.Array]:
  """Builds per-group deduplicated logical block unions and query bitmasks.

  Consumer contract for `batched_rpa`: map `union_blocks` to physical page IDs,
  flatten mapped `page_indices` and `page_bitmask` to 1D `[G * W]` with
  `pages_per_seq == W`, and pass each group as one sequence of
  `clip(q_lens[g], 0, BQ)` queries (zero when `kv_lens[g] == 0`) with causal
  masking, no sliding window, and `AttentionScope.FULL`.

  Args:
    blocks: `int32[G, BQ, K]` block IDs per query (no duplicate kept IDs within
      an active sparse row; ignored/out-of-range slots are filtered).
    first_positions: `int32[G]` token position of query 0 of each group.
    q_lens: `int32[G]` active queries per group, clamped to `[0, BQ]`.
    compress_ratio: Tokens per logical block.
    max_union_blocks: Static output width `W`, or `None` for lossless default.
    plan: Optional `GroupUnionPlan` overrides, or `None` for heuristics.
    interpret: Whether to run Pallas in CPU interpret mode.

  Returns:
    `GroupUnionOutput` containing `union_blocks`, `page_bitmask`, `kv_lens`, and
    `union_counts`.

  Raises:
    ValueError: On invalid dtypes, shapes, or plan overrides.
    NotImplementedError: If `R > 16` or called without a `(8, 128)`-tiled TPU
      backend / active abstract TPU mesh when `interpret=False`.
  """
  union_spec = spec.GroupUnionSpec.create(
      blocks,
      first_positions,
      q_lens,
      compress_ratio=compress_ratio,
      max_union_blocks=max_union_blocks,
  )
  cfg = config_lib.GroupUnionConfig.create(
      union_spec=union_spec,
      plan=plan,
      tpu_info=_resolve_tpu_info(interpret),
      interpret=interpret,
  )
  if union_spec.num_groups == 0:
    empty_2d = jnp.zeros((0, union_spec.max_union_blocks), dtype=jnp.int32)
    empty_1d = jnp.zeros((0,), dtype=jnp.int32)
    return spec.GroupUnionOutput(
        union_blocks=empty_2d,
        page_bitmask=empty_2d,
        kv_lens=empty_1d,
        union_counts=empty_1d,
    )
  return _run_pallas_tc(blocks, first_positions, q_lens, cfg=cfg)
