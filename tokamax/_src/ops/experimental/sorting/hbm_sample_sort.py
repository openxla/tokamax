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
"""Out-of-core HBM Sample Sort orchestrator (`N <= 32B` elements).

Production backend for `implementation="mosaic_tpu_hbm"` (1D `float32`/`int32`,
requiring `>= 20 MiB` usable VMEM). Scales across three regimes depending on
input size `N` and `max_single_level = min(2^30, vmem_cap)`:
  - `N <= 1M` (or `(8, 128)`): Delegates to in-VMEM
    `pallas_transpose_planar_sort_vmem`.
  - `1M < N <= max_single_level` (up to `2^30 = 1.07B` on `>= 38 MiB` usable
    VMEM; lower on smaller-VMEM TPUs): 1-level 3-pass HBM sample sort (~3.4x
    peak HBM):
      1. Sample stratified `(key, arrival_rank)` pairs and pick quantile pivots
         (`hbm_pivots.extract_flat_pivots` for `N <= 97.6M`, or
         `extract_cascaded_pivots` above `97.6M`).
      2. Partition into `1M`-cap HBM buckets via 1-stage direct ping-pong
         (`hbm_partition.run_direct_bucket_pass1` for `B <= 128`, `N <= 97.6M`)
         or a 2-stage coarse-to-fine VMEM cascade (`run_cascaded_bucket_pass1`).
      3. Sort each `<= 1M` bucket in VMEM with pipelined prefetch and
         `1,024`-element remainder stitching (`hbm_leaf_pass`).
      On bucket overflow or `float32` stable subnormals/non-canonical NaNs,
      falls back to `vmem_utils.exact_fallback_sort`.
  - `N > max_single_level` (up to `min(32B, max_hbm_sort_elems_for_vmem())`):
    2-level super-bucket cascade (`S = 32`, ~2.2x peak HBM) placing
    super-buckets `0..27` directly in `out_2d` and `28..31` in `slack_hbm`,
    then reusing one `fine_buckets_hbm` workspace (`<= 4.75 GiB`) across
    `s = 0..31`. Because `jax.lax.sort` cannot run stable past `2^31 - 1` or
    fit in HBM, overflow recovers via zero-extra-HBM exact parallel binary
    search (`find_exact_*_pivots`), and `float32` stable special floats re-run
    with `use_zero_gap=0` and patch `±0.0`/`NaN` spans in place via
    `patch_zero_and_nan_stability_pallas`.

Stability without an `O(N)` HBM rank array:
  Pass 0/1 pivots pair keys with arrival ranks so equal keys split across
  buckets in arrival order. For `int32`, equal keys are bit-identical so
  unstable kernels are already stable; for `float32`, normal inputs use 1-word
  zero-gap arrival tags in VREGs (falling back / patching only on subnormals or
  non-canonical NaNs).
"""

import functools

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import hbm_leaf_pass
from tokamax._src.ops.experimental.sorting import hbm_partition
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils

PAGE_ROWS = hbm_pivots.PAGE_ROWS
PAGE_LANES = hbm_pivots.PAGE_LANES
PAGE_ELEMS = hbm_pivots.PAGE_ELEMS
TILE_ROWS = hbm_pivots.TILE_ROWS
TILE_ELEMS = hbm_pivots.TILE_ELEMS
FINE_BUCKETS_PER_GROUP = hbm_pivots.FINE_BUCKETS_PER_GROUP
BUCKET_CAP_ELEMS = hbm_pivots.BUCKET_CAP_ELEMS
BUCKET_CAP_ROWS = hbm_pivots.BUCKET_CAP_ROWS
TARGET_BUCKET_ELEMS = hbm_pivots.TARGET_BUCKET_ELEMS
SINGLE_LEVEL_MAX_ELEMS = hbm_pivots.SINGLE_LEVEL_MAX_ELEMS
MAX_SUPER_CASCADE_ELEMS = hbm_pivots.MAX_SUPER_CASCADE_ELEMS
SUPER_BUCKETS = hbm_pivots.SUPER_BUCKETS
SUPER_IN_OUT = hbm_pivots.SUPER_IN_OUT
SUPER_MACRO_PAGES = hbm_pivots.SUPER_MACRO_PAGES
SUB_MAX_COARSE_GROUPS = hbm_pivots.SUB_MAX_COARSE_GROUPS
STATE_FLUSHED_MACROS = hbm_pivots.STATE_FLUSHED_MACROS
STATE_ELEM_COUNT = hbm_pivots.STATE_ELEM_COUNT

# Fixed VMEM scratch (~2 MiB, covering ~616 KiB input/split/tail buffers plus
# `coarse_groups_padded` round-up and compiler temps) plus ~784 KiB per coarse
# group in cascaded Pass 1 (128 KiB coarse buffer + 4 KiB coarse partial +
# 128 KiB fine partial + 512 KiB fine macro at 4-page min + 8 KiB pivots =
# 780 KiB, rounded up to 784 KiB).
_CASCADED_PASS1_FIXED_VMEM_BYTES = 2 * 1024 * 1024
_CASCADED_PASS1_BYTES_PER_COARSE_GROUP = 784 * 1024
# Per-fine-bucket headroom (`64K`) reserved below `BUCKET_CAP_ELEMS` so Level-2
# exact-pivot retry absorbs Stage 1B's coarse flush-rank shifts (`t_idx << 14`)
# and `<= 1,024` duplicate-span skip tolerance on a full `super_cap_elems`
# super-bucket.
_EXACT_FINE_BUCKET_HEADROOM_ELEMS = 65_536


def _max_cascaded_coarse_groups_for_vmem() -> int:
  """Returns the largest coarse-group count fitting the active TPU's VMEM."""
  avail_bytes = (
      hbm_pivots.get_vmem_limit_bytes() - _CASCADED_PASS1_FIXED_VMEM_BYTES
  )
  return max(2, avail_bytes // _CASCADED_PASS1_BYTES_PER_COARSE_GROUP)


def max_hbm_sort_elems_for_vmem() -> int:
  """Returns the largest 1D element count supported on the active TPU's VMEM."""
  max_coarse = min(
      SUB_MAX_COARSE_GROUPS, _max_cascaded_coarse_groups_for_vmem()
  )
  max_fine = max_coarse * FINE_BUCKETS_PER_GROUP
  max_super_cap = max_fine * (
      BUCKET_CAP_ELEMS - _EXACT_FINE_BUCKET_HEADROOM_ELEMS
  )
  return min(MAX_SUPER_CASCADE_ELEMS, max_super_cap * SUPER_IN_OUT)


def _select_l2_sample_pages(super_cap_elems: int, sub_fine_buckets: int) -> int:
  """Selects Level-2 single-row sample pages (`1,024` or `2,048`) for `M, B`.

  Picks `1,024` pages (`8,192` strata) when worst-case monotonic bucket size
  `M / B + 2 * M / S + 2 * TILE_ELEMS` fits inside `BUCKET_CAP_ELEMS`, and
  `2,048` pages (`16,384` strata) otherwise (including small-VMEM chips where
  coarse-group clamping reduces `B` relative to `M`).

  Args:
    super_cap_elems: Maximum elements in a Level-1 super-bucket (`M`).
    sub_fine_buckets: Number of Level-2 fine buckets (`B = G * 32`).

  Returns:
    Power-of-two sample page count (`1024` or `2048`).
  """
  strata_1024 = 1024 * PAGE_ROWS
  worst_monotonic_1024 = (
      super_cap_elems / sub_fine_buckets
      + 2 * super_cap_elems / strata_1024
      + 2 * TILE_ELEMS
  )
  return 1024 if worst_monotonic_1024 <= BUCKET_CAP_ELEMS else 2048


def _check_overflow_or_raise(
    overflow: jax.Array, result: jax.Array, n_elems: int
) -> jax.Array:
  """Raises `RuntimeError` via ordered host callback if `overflow` is True."""

  def _raise_on_overflow(res: jax.Array) -> jax.Array:
    def _fail() -> None:
      raise RuntimeError(
          f"hbm_sample_sort bucket capacity overflowed on N={n_elems};"
          " refusing to return truncated output."
      )

    jax.debug.callback(_fail, ordered=True)
    return res

  return jax.lax.cond(overflow, _raise_on_overflow, lambda res: res, result)


def _prepare_hbm_2d_view_and_tail(
    x: jax.Array,
) -> tuple[jax.Array, jax.Array | None, bool]:
  """Builds a 2D HBM view `(rows, 128)` and optional `64 KiB` padded tail tile.

  At `10B` elements (`37.25 GiB`), materializing a full padded copy of `x`
  would exhaust single-device HBM. Handles three alignment regimes:
    - `n_elems % 1,024 == 0`: Zero-copy reshape of all `x`, `tail_tile_2d=None`,
      `dma_tail_from_hbm=True`.
    - `n_elems % 128 == 0` (not `% 1,024`): Zero-copy reshape of all `x` plus a
      `64 KiB` padded `tail_tile_2d`, `dma_tail_from_hbm=False`.
    - `n_elems % 128 != 0`: Slices full `16K` tiles (`x[:num_full_tiles * 16K]`)
      plus a `64 KiB` padded `tail_tile_2d` (note: unaligned prefix/output
      slices may materialize an extra HBM copy if XLA cannot alias them).

  Args:
    x: 1D HBM input array.

  Returns:
    A tuple `(x_2d, tail_tile_2d, dma_tail_from_hbm)` where `dma_tail_from_hbm`
    is True when `x.shape[0]` is a multiple of `1,024` (`PAGE_ELEMS`).
  """
  n_elems = x.shape[0]
  orig_dtype = jnp.dtype(x.dtype)
  pad_val = vmem_utils.pad_value_for_dtype(orig_dtype)
  num_full_tiles = n_elems // TILE_ELEMS
  rem_elems = n_elems - num_full_tiles * TILE_ELEMS
  dma_tail_from_hbm = n_elems % PAGE_ELEMS == 0

  if dma_tail_from_hbm:
    return x.reshape((n_elems // PAGE_LANES, PAGE_LANES)), None, True

  if n_elems % PAGE_LANES == 0:
    x_2d = x.reshape((n_elems // PAGE_LANES, PAGE_LANES))
    rem_rows = rem_elems // PAGE_LANES
    tail_tile_2d = jnp.pad(
        x_2d[num_full_tiles * TILE_ROWS :],
        ((0, TILE_ROWS - rem_rows), (0, 0)),
        constant_values=pad_val,
    )
    return x_2d, tail_tile_2d, False

  tail_1d = jnp.pad(
      x[num_full_tiles * TILE_ELEMS :],
      (0, TILE_ELEMS - rem_elems),
      constant_values=pad_val,
  )
  tail_tile_2d = tail_1d.reshape((TILE_ROWS, PAGE_LANES))
  x_2d = x[: num_full_tiles * TILE_ELEMS].reshape(
      (num_full_tiles * TILE_ROWS, PAGE_LANES)
  )
  return x_2d, tail_tile_2d, False


@functools.partial(jax.jit, static_argnames=("is_stable",))
def sort_two_level_super_cascade(
    x: jax.Array,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts 1D `x` (up to `min(32B, max_hbm_sort_elems_for_vmem())`) in 2 levels.

  Places super-buckets `0..27` directly inside `out_2d` (each given
  `super_cap_elems <= N / 28`, providing up to `+14.3%` slack above the `1/32`
  expected mean) and super-buckets `28..31` in `slack_hbm`. As Level 2 replays
  `s = 0..31` in order, super-bucket `s` is fully partitioned into
  `fine_buckets_hbm` before Pass 2 writes back to `out_2d`, partial `< 1,024`
  remainders stay in `rem_vmem`, and non-overflow guarantees
  `sum_{j <= s} count(j) <= (s + 1) * super_cap_elems` (so the output block
  cursor never overtakes unread super-buckets `s + 1 .. 27`).

  If Pass 0 stratified sampling ever overflows a super-bucket or fine bucket,
  zero-extra-HBM exact parallel binary search (`hbm_pivots.find_exact_*_pivots`)
  recomputes exact quantile boundaries and retries in place. When `is_stable`
  encounters `float32` subnormals or non-canonical NaN payloads, flips the
  runtime SMEM flag `use_zero_gap_smem=0` on the same compiled `is_stable=True`
  kernels (switching to raw signed-sortable keys that preserve subnormals
  bit-exact), re-runs Level 1 in place, runs Level 2 with `use_zero_gap_smem=0`,
  and patches `±0.0` and `NaN` spans in place via
  `patch_zero_and_nan_stability_pallas` with zero extra HBM.

  Args:
    x: 1D `float32` or `int32` array in HBM (large enough that
      `super_cap_elems >= max(ceil(N / 32) + 32K, 32K)`, which holds for all
      `N >= ~13.8M`; smaller inputs may raise `ValueError`).
    is_stable: Whether equal keys preserve their input arrival order.

  Returns:
    1D sorted array of the same shape and dtype as `x`.
  """
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.ndim != 1:
    raise ValueError(
        f"sort_two_level_super_cascade expects 1D input, got shape {x.shape}."
    )
  hbm_pivots.validate_hbm_vmem_capacity()
  n_elems = x.shape[0]
  max_n = max_hbm_sort_elems_for_vmem()
  if n_elems > max_n:
    raise NotImplementedError(
        f"sort_two_level_super_cascade supports at most {max_n} elements on"
        f" this device's VMEM, got {n_elems}."
    )
  pad_val = vmem_utils.pad_value_for_dtype(orig_dtype)
  x_2d, tail_tile_2d, dma_tail_from_hbm = _prepare_hbm_2d_view_and_tail(x)

  num_super = SUPER_BUCKETS
  super_in_out = SUPER_IN_OUT
  total_out_blocks = (n_elems + PAGE_ELEMS - 1) // PAGE_ELEMS
  total_out_rows = total_out_blocks * PAGE_ROWS
  super_cap_blocks = (
      (total_out_blocks // super_in_out) // SUPER_MACRO_PAGES
  ) * SUPER_MACRO_PAGES
  super_cap_elems = super_cap_blocks * PAGE_ELEMS
  min_super_elems = (n_elems + num_super - 1) // num_super
  min_cap = max(
      min_super_elems + 2 * TILE_ELEMS, SUPER_MACRO_PAGES * PAGE_ELEMS
  )
  if super_cap_blocks < SUPER_MACRO_PAGES or super_cap_elems < min_cap:
    raise ValueError(
        f"sort_two_level_super_cascade requires at least {min_cap} elements per"
        f" super-bucket, got super_cap_elems={super_cap_elems} for N={n_elems}."
    )
  super_cap_rows = super_cap_blocks * PAGE_ROWS
  super_cap_macros = super_cap_blocks // SUPER_MACRO_PAGES

  sub_target_elems = min_super_elems
  max_vmem_coarse_groups = min(
      SUB_MAX_COARSE_GROUPS, _max_cascaded_coarse_groups_for_vmem()
  )
  # Targeting `20M` elements per coarse group keeps full-capacity (`32/28`
  # slack) super-buckets at `<= ~714K` mean elements per fine bucket while
  # `sub_coarse_groups < max_vmem_coarse_groups` (`N <= 24.3B` at `G=38`);
  # above that, `G` clamps and relies on the `64K` headroom + exact-pivot retry.
  sub_coarse_groups = min(
      max_vmem_coarse_groups,
      max(2, (sub_target_elems + 20_000_000 - 1) // 20_000_000),
  )
  sub_fine_buckets = sub_coarse_groups * FINE_BUCKETS_PER_GROUP
  max_safe_super_elems = sub_fine_buckets * (
      BUCKET_CAP_ELEMS - _EXACT_FINE_BUCKET_HEADROOM_ELEMS
  )
  if super_cap_elems > max_safe_super_elems:
    raise NotImplementedError(
        "sort_two_level_super_cascade cannot fit super_cap_elems="
        f"{super_cap_elems} across {sub_fine_buckets} fine buckets on this"
        f" device's VMEM (max N={max_n})."
    )
  static_info_smem = jnp.zeros((1, 4), dtype=jnp.int32)

  def _super_overflow_flag(super_state: jax.Array) -> jax.Array:
    # Check both `counts` and `flushed`: past `2^31` elements, a badly skewed
    # super-bucket can wrap signed `int32` `counts` modulo `2^32`, whereas
    # `flushed` counts `32K`-element macros (`<= 976K << 2^31`) and never wraps.
    counts = super_state[STATE_ELEM_COUNT, :num_super]
    flushed = super_state[STATE_FLUSHED_MACROS, :num_super]
    return jnp.any(
        (counts < jnp.int32(0))
        | (counts > jnp.int32(super_cap_elems))
        | (flushed > jnp.int32(super_cap_macros))
    )

  # 2,048 pages (`2M` samples = `65,536`/super-bucket) gives a >35-sigma margin
  # on the +14.3% super-bucket slack for i.i.d. inputs (correlated inputs fall
  # back to `_l1_body`'s exact-pivot retry).
  super_pivots_2d = hbm_pivots.extract_super_pivots(
      x_2d, n_elems, num_super=num_super, num_sample_pages=2048
  )
  # For `is_stable=True` on `float32`, run Attempt 0 with 1-word zero-gap
  # encoding at full speed while checking for subnormals / non-canonical NaNs.
  # Only when special bits appear does the same compiled kernel re-run with
  # `use_zero_gap=0` and patch `±0.0` / `NaN` spans in place at the end.
  track_stability = is_stable and (orig_dtype == jnp.float32)
  slack_rows = (num_super - super_in_out) * super_cap_rows
  init_out_2d = jax.lax.empty((total_out_rows, PAGE_LANES), dtype=orig_dtype)
  init_slack_hbm = jax.lax.empty((slack_rows, PAGE_LANES), dtype=orig_dtype)
  init_super_state = jnp.zeros((4, num_super), dtype=jnp.int32)
  zeros_smem = jnp.zeros((1, 4), dtype=jnp.int32)
  ones_smem = jnp.ones((1, 4), dtype=jnp.int32)

  # Runs at most 3 iterations: (0) sampled pivots + zero-gap -> (1) sampled
  # pivots + raw keys (if special `float32` bits found) -> (2) exact pivots
  # (if overflow persists).
  def _l1_cond(state):
    _, _, _, _, _, done = state
    return ~done

  def _l1_body(state):
    o_buf, s_buf, _, has_sp, use_exact, _ = state
    piv = jax.lax.cond(
        use_exact,
        lambda: hbm_pivots.find_exact_flat_pivots(
            x_2d,
            None,
            static_info_smem,
            num_buckets=num_super,
            use_scaled_rank=True,
            n_elems_static=n_elems,
            tail_tile_2d=tail_tile_2d,
            dma_tail_from_hbm=dma_tail_from_hbm,
        ),
        lambda: super_pivots_2d,
    )
    if track_stability:
      zg_smem = jnp.where(has_sp, zeros_smem, ones_smem)
      next_o, next_s, next_st, flag_smem = (
          hbm_partition.run_super_bucket_pass1_with_flag(
              x_2d,
              tail_tile_2d,
              piv,
              n_elems=n_elems,
              total_out_rows=total_out_rows,
              num_super=num_super,
              super_in_out=super_in_out,
              super_cap_blocks=super_cap_blocks,
              is_stable=True,
              dma_tail_from_hbm=dma_tail_from_hbm,
              use_zero_gap_smem=zg_smem,
              out_2d_alias=o_buf,
              slack_hbm_alias=s_buf,
          )
      )
      sp_now = flag_smem[0, 0] != jnp.int32(0)
    else:
      next_o, next_s, next_st = hbm_partition.run_super_bucket_pass1(
          x_2d,
          tail_tile_2d,
          piv,
          n_elems=n_elems,
          total_out_rows=total_out_rows,
          num_super=num_super,
          super_in_out=super_in_out,
          super_cap_blocks=super_cap_blocks,
          is_stable=False,
          dma_tail_from_hbm=dma_tail_from_hbm,
          out_2d_alias=o_buf,
          slack_hbm_alias=s_buf,
      )
      sp_now = jnp.bool_(False)
    ovf = _super_overflow_flag(next_st)
    next_has_sp = has_sp | sp_now
    need_switch_raw = (~has_sp) & sp_now
    need_exact_retry = ovf & (~use_exact)
    next_done = (~need_switch_raw) & (~need_exact_retry)
    # When switching to raw keys after detecting subnormals or non-canonical
    # NaNs, retry with sampled pivots first: positive subnormals collide with
    # zero-gap tags `[0, 0x00800000)` on Attempt 0, so an Attempt 0 overflow
    # can be spurious and vanish once `use_zero_gap=0` restores raw keys.
    return (
        next_o,
        next_s,
        next_st,
        next_has_sp,
        use_exact | (ovf & (~need_switch_raw)),
        next_done,
    )

  out_2d, slack_hbm, super_state, has_special, _, _ = jax.lax.while_loop(
      _l1_cond,
      _l1_body,
      (
          init_out_2d,
          init_slack_hbm,
          init_super_state,
          jnp.bool_(False),
          jnp.bool_(False),
          jnp.bool_(False),
      ),
  )
  super_ovf = _super_overflow_flag(super_state)
  l2_zg_smem = (
      jnp.where(has_special, zeros_smem, ones_smem) if track_stability else None
  )

  fine_buckets_hbm = jax.lax.empty(
      (sub_fine_buckets * BUCKET_CAP_ROWS, PAGE_LANES), dtype=orig_dtype
  )
  init_rem_vmem = jnp.full((PAGE_ROWS, PAGE_LANES), pad_val, dtype=orig_dtype)
  init_pass2_info = jnp.zeros((1, 4), dtype=jnp.int32)
  init_fine_state = jnp.zeros((4, sub_fine_buckets), dtype=jnp.int32)

  def _level2_super_body(s_idx, carry):
    cur_out_2d, cur_fine_hbm, cur_rem_vmem, cur_p2_info, any_ovf = carry
    valid_elems_s = jnp.minimum(
        jnp.maximum(super_state[STATE_ELEM_COUNT, s_idx], jnp.int32(0)),
        jnp.int32(super_cap_elems),
    )
    use_slack = jnp.where(
        s_idx < jnp.int32(super_in_out), jnp.int32(0), jnp.int32(1)
    )
    local_s = jnp.where(
        s_idx < jnp.int32(super_in_out),
        s_idx,
        s_idx - jnp.int32(super_in_out),
    )
    base_row_s = local_s * jnp.int32(super_cap_rows)
    slice_info_smem = jnp.stack(
        [use_slack, base_row_s, valid_elems_s, jnp.int32(0)], axis=0
    ).reshape((1, 4))

    # Sample independent jittered `128`-element rows (`8,192` or `16,384` strata
    # sized from `super_cap_elems` and `sub_fine_buckets`) so monotonic inputs
    # stay below `1M` without falling back to exact-pivot search.
    l2_sample_pages = _select_l2_sample_pages(super_cap_elems, sub_fine_buckets)
    piv_sub_2d = hbm_pivots.extract_cascaded_pivots(
        cur_out_2d,
        slack_hbm,
        slice_info_smem,
        num_coarse_groups=sub_coarse_groups,
        num_sample_pages=l2_sample_pages,
        sample_single_row=True,
    )

    def _l2_p1_cond(st_p1):
      attempt, _, _, needs_retry = st_p1
      return (attempt == jnp.int32(0)) | (
          (attempt == jnp.int32(1)) & needs_retry
      )

    def _l2_p1_body(st_p1):
      attempt, f_hbm, _, _ = st_p1
      piv = jax.lax.cond(
          attempt == jnp.int32(0),
          lambda: piv_sub_2d,
          lambda: hbm_pivots.find_exact_cascaded_pivots(
              cur_out_2d,
              slack_hbm,
              slice_info_smem,
              num_coarse_groups=sub_coarse_groups,
          ),
      )
      next_f, next_st = hbm_partition.run_cascaded_bucket_pass1(
          cur_out_2d,
          slack_hbm,
          piv,
          f_hbm,
          slice_info_smem,
          num_coarse_groups=sub_coarse_groups,
          is_stable=track_stability,
          use_zero_gap_smem=l2_zg_smem,
      )
      cnts = next_st[STATE_ELEM_COUNT, :sub_fine_buckets]
      ovf = jnp.any(
          (cnts < jnp.int32(0)) | (cnts > jnp.int32(BUCKET_CAP_ELEMS))
      )
      return (attempt + jnp.int32(1), next_f, next_st, ovf)

    _, cur_fine_hbm, fine_state, sub_ovf = jax.lax.while_loop(
        _l2_p1_cond,
        _l2_p1_body,
        (jnp.int32(0), cur_fine_hbm, init_fine_state, jnp.bool_(False)),
    )
    is_last = jnp.where(
        s_idx == jnp.int32(num_super - 1), jnp.int32(1), jnp.int32(0)
    )
    p2_info_in = cur_p2_info.at[0, 1].set(is_last)
    cur_out_2d, next_rem_vmem, next_p2_info = (
        hbm_leaf_pass.run_bucket_leaf_pass2(
            cur_fine_hbm,
            fine_state,
            num_fine_buckets=sub_fine_buckets,
            is_stable=track_stability,
            out_2d=cur_out_2d,
            rem_vmem=cur_rem_vmem,
            pass2_info_smem=p2_info_in,
            use_zero_gap_smem=l2_zg_smem,
        )
    )
    return (
        cur_out_2d,
        cur_fine_hbm,
        next_rem_vmem,
        next_p2_info,
        any_ovf | sub_ovf,
    )

  final_out_2d, _, _, _, fine_ovf = jax.lax.fori_loop(
      0,
      num_super,
      _level2_super_body,
      (
          out_2d,
          fine_buckets_hbm,
          init_rem_vmem,
          init_pass2_info,
          jnp.bool_(False),
      ),
  )
  if track_stability:
    final_out_2d = jax.lax.cond(
        has_special,
        lambda: hbm_partition.patch_zero_and_nan_stability_pallas(
            x_2d,
            tail_tile_2d,
            final_out_2d,
            n_elems,
            dma_tail_from_hbm=dma_tail_from_hbm,
        ),
        lambda: final_out_2d,
    )

  out_1d = final_out_2d.reshape(-1)
  sorted_res = out_1d if (n_elems % PAGE_ELEMS == 0) else out_1d[:n_elems]
  return _check_overflow_or_raise(super_ovf | fine_ovf, sorted_res, n_elems)


def _sort_single_level_hbm(x: jax.Array, *, is_stable: bool) -> jax.Array:
  """Sorts 1D `x` (`1M < N <= max_single_level`) via 1-level HBM sample sort."""
  orig_dtype = vmem_utils.validate_vmem_sort_dtype(x.dtype)
  n_elems = x.shape[0]
  total_out_rows = ((n_elems + PAGE_ELEMS - 1) // PAGE_ELEMS) * PAGE_ROWS
  x_2d, tail_tile_2d, dma_tail_from_hbm = _prepare_hbm_2d_view_and_tail(x)
  check_special = is_stable and (orig_dtype == jnp.float32)

  # When `<= 128` fine buckets suffice (`N <= 97.6M`), all `B - 1` `(key, rank)`
  # pivots fit in one `(8, 128)` VREG pair, so `run_direct_bucket_pass1` sorts
  # and compacts each `16K` tile once (1-stage direct ping-pong) instead of
  # twice (2-stage coarse-to-fine VMEM cascade).
  raw_buckets = (n_elems + TARGET_BUCKET_ELEMS - 1) // TARGET_BUCKET_ELEMS
  direct_buckets = max(4, ((raw_buckets + 3) // 4) * 4)
  if direct_buckets <= PAGE_LANES:
    num_fine_buckets = direct_buckets
    pivots_2d = hbm_pivots.extract_flat_pivots(
        x_2d, n_elems, num_buckets=num_fine_buckets
    )
    if check_special:
      hbm_buckets, fine_state, special_flag_smem = (
          hbm_partition.run_direct_bucket_pass1_with_flag(
              x_2d,
              pivots_2d,
              n_elems,
              num_fine_buckets=num_fine_buckets,
              is_stable=True,
              tail_tile_2d=tail_tile_2d,
              dma_tail_from_hbm=dma_tail_from_hbm,
          )
      )
      has_special = special_flag_smem[0, 0] != jnp.int32(0)
    else:
      hbm_buckets, fine_state = hbm_partition.run_direct_bucket_pass1(
          x_2d,
          pivots_2d,
          n_elems,
          num_fine_buckets=num_fine_buckets,
          is_stable=is_stable,
          tail_tile_2d=tail_tile_2d,
          dma_tail_from_hbm=dma_tail_from_hbm,
      )
      has_special = jnp.bool_(False)
  else:
    elems_per_coarse_group = FINE_BUCKETS_PER_GROUP * TARGET_BUCKET_ELEMS
    num_coarse_groups = max(
        2, (n_elems + elems_per_coarse_group - 1) // elems_per_coarse_group
    )
    num_fine_buckets = num_coarse_groups * FINE_BUCKETS_PER_GROUP
    slice_info_smem = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)
    pivots_2d = hbm_pivots.extract_cascaded_pivots(
        x_2d,
        None,
        slice_info_smem,
        num_coarse_groups=num_coarse_groups,
        n_elems_static=n_elems,
    )
    if check_special:
      hbm_buckets, fine_state, special_flag_smem = (
          hbm_partition.run_cascaded_bucket_pass1_with_flag(
              x_2d,
              None,
              pivots_2d,
              None,
              slice_info_smem,
              num_coarse_groups=num_coarse_groups,
              is_stable=True,
              n_elems_static=n_elems,
              tail_tile_2d=tail_tile_2d,
              dma_tail_from_hbm=dma_tail_from_hbm,
          )
      )
      has_special = special_flag_smem[0, 0] != jnp.int32(0)
    else:
      hbm_buckets, fine_state = hbm_partition.run_cascaded_bucket_pass1(
          x_2d,
          None,
          pivots_2d,
          None,
          slice_info_smem,
          num_coarse_groups=num_coarse_groups,
          is_stable=is_stable,
          n_elems_static=n_elems,
          tail_tile_2d=tail_tile_2d,
          dma_tail_from_hbm=dma_tail_from_hbm,
      )
      has_special = jnp.bool_(False)

  # Guard against pathological sampling luck exceeding `+37.5%` bucket slack,
  # and dispatch to exact bit-preserving sort if special float32 bits appear.
  fine_counts = fine_state[STATE_ELEM_COUNT, :num_fine_buckets]
  bucket_overflow = jnp.any(
      (fine_counts < jnp.int32(0)) | (fine_counts > jnp.int32(BUCKET_CAP_ELEMS))
  )

  def _finish_pass2():
    out_2d, _, _ = hbm_leaf_pass.run_bucket_leaf_pass2(
        hbm_buckets,
        fine_state,
        num_fine_buckets=num_fine_buckets,
        is_stable=is_stable,
        out_rows=total_out_rows,
    )
    out_1d = out_2d.reshape(-1)
    return out_1d if (n_elems % PAGE_ELEMS == 0) else out_1d[:n_elems]

  return jax.lax.cond(
      bucket_overflow | has_special,
      lambda: vmem_utils.exact_fallback_sort(
          x, dimension=-1, is_stable=is_stable
      ),
      _finish_pass2,
  )


@functools.partial(jax.jit, static_argnames=("dimension", "is_stable"))
def hbm_sample_sort(
    x: jax.Array,
    dimension: int = -1,
    is_stable: bool = False,
) -> jax.Array:
  """Sorts 1D `x` (`N <= min(32B, vmem_cap)`) or `(8, 128)` (`f32`/`i32`)."""
  vmem_utils.validate_vmem_sort_dtype(x.dtype)
  if x.shape == (PAGE_ROWS, PAGE_LANES) and dimension in (-1, 1):
    return transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, dimension=dimension, is_stable=is_stable
    )
  if x.ndim != 1 or dimension not in (-1, 0):
    raise ValueError(f"Unsupported shape={x.shape} and axis={dimension}.")
  if x.shape[0] <= BUCKET_CAP_ELEMS:
    return transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, dimension=dimension, is_stable=is_stable
    )
  hbm_pivots.validate_hbm_vmem_capacity()
  max_n = max_hbm_sort_elems_for_vmem()
  if x.shape[0] > max_n:
    raise NotImplementedError(
        f"hbm_sample_sort supports at most {max_n} elements on this device's"
        f" VMEM, got {x.shape[0]}."
    )
  # On smaller-VMEM TPUs, 1-level cascaded Pass 1 exceeds VMEM above ~35 coarse
  # groups (~850M elems), whereas 2-level super-cascade splits into 32
  # super-buckets (shrinking `G` to `2` at `1B`) and stays well under budget.
  max_single_level_elems = min(
      SINGLE_LEVEL_MAX_ELEMS,
      _max_cascaded_coarse_groups_for_vmem()
      * FINE_BUCKETS_PER_GROUP
      * TARGET_BUCKET_ELEMS,
  )
  if x.shape[0] > max_single_level_elems:
    return sort_two_level_super_cascade(x, is_stable=is_stable)
  return _sort_single_level_hbm(x, is_stable=is_stable)
