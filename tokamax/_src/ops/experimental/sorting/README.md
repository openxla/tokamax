# High-Performance TPU Sorting Operators (`tokamax._src.ops.experimental.sorting`)

This package implements custom Pallas/Mosaic sorting operators and kernels for
Google TPUs, scaling from small in-VMEM vectors (`N >= 1`) up to
multi-billion-element out-of-core arrays (verified to `N = 10^10` `float32`
elements, `37.25 GiB`). Throughout this document, memory capacities use binary
units (`KiB`, `MiB`, `GiB`); element counts use `1K = 1,024`, `1M = 2^20`, and
`1B = 2^30`, while `10B = 10^10` and `32B = 3.2 * 10^10` denote decimal scales.

## 1. Target ML Workloads & Use Cases

Sorting arises across several core LLM, multimodal, and post-training workloads
where `jax.lax.sort` can become either a latency bottleneck (at VMEM scales) or
a memory/index-width bottleneck (at multi-billion-element HBM scales):

-   **LLM Vocabulary `top-p` (Nucleus) Sampling**: Sorting vocabulary logits
    (`128K`–`256K` tokens per sequence, single-stream or batched) to compute
    cumulative probability thresholds during autoregressive decoding.
-   **Mixture-of-Experts (MoE) Token Routing**: Sorting routed token-expert
    assignments (`256K`–`1M` active pairs per step) so tokens targeting the same
    expert are contiguous before grouped matrix multiplication (`ragged_dot`).
-   **Sparse Attention & KV-Cache Index Ordering**: Sorting selected top-k KV
    block or page indices (`128`–`16K`) into ascending memory order for
    coalesced DMA gathers.
-   **Candidate Reranking & Non-Maximum Suppression (NMS)**: Sorting
    bounding-box confidence scores and retrieval candidates in vision and
    recommendation models.
-   **Large-Scale Quantile Calibration, RL Replay & Deduplication**: Out-of-core
    HBM sorting (`32M` to `10B+` elements) for post-training quantization (PTQ)
    activation percentile estimation, prioritized replay buffers, and dataset
    deduplication, including stable sorting past `2^31 - 1` elements where
    `jax.lax.sort` fails with 32-bit index overflow.

## 2. Hardware Background

Sorting on tensor accelerators is shaped by hardware specialized for 2D vector
registers (`VPU`) rather than scalar pointer indirection or data-dependent
branching:

-   **TPU Vector Hardware**: On modern Google TPUs, the Vector Processing Unit
    operates natively on 2D vector registers (`VREGs`) of shape `(8, 128)` for
    32-bit types (`float32` and `int32`; `bfloat16` widens losslessly into the
    top 16 bits of `float32`), representing 8 sublanes of 128 SIMD lanes
    (`1,024` elements = `4 KiB` per VREG).
-   **Physical Memory Hierarchy**:
    -   **VMEM (Vector Memory)**: On-chip scratchpad SRAM per TensorCore
        (`16 MiB` to `128 MiB` across TPU generations; queried dynamically via
        `pltpu.get_tpu_info()`).
    -   **HBM (High Bandwidth Memory)**: Off-chip global memory accessed via
        asynchronous DMA transfers.
-   **Scaling Beyond Bitonic Networks**: Compiler-generated bitonic sorting
    networks stage data in on-chip memory and hit a physical VMEM ceiling above
    `N = 1M` elements (`4 MiB` payload plus working state). To scale past `1M`
    elements, `hbm_sample_sort` uses stratified `(key, arrival_rank)`
    oversampling and multi-pass aligned DMA streaming between HBM and VMEM.

## 3. How the Algorithms Work

### 3.1 In-VMEM Transpose-Planar Sort (`transpose_planar_sort`, `N <= 1M`)

Cross-lane shuffles across 128 SIMD lanes are expensive on TPU, whereas
elementwise `min`/`max` between separate `(8, 128)` VREGs is shuffle-free.
Transpose-planar sorting transposes a `(128, 128)` (`16K`) tile so each
128-element row stands vertically across `16` VREGs x `8` sublanes, sorts
columns vertically via a 63-comparator plane network, `transpose_8x8_sublanes`,
and vertical bitonic merges, and reuses the same transpose-and-clean pattern on
each subsequent sublane/block merge stage so horizontal cross-lane shuffles are
avoided. Inputs dispatch across four size tiers:

-   **Tier 0 (`N <= 1K`, plus packed 8-row batched `n <= 128`)**: Uses VPU
    all-pairs rank sort (`all_pairs_sort`) with antisymmetric `(128, 128)`
    comparisons, 4-row byte-packed rank inversion, and raw-bit payload
    permutation (bit-exact on subnormals and NaN payloads with zero fallback).
-   **Tier 1 (`1K < N <= 16K`)**: Streams only active `1K` blocks into a single
    `(128, 128)` transpose-planar tile and runs `1`–`4` merge stages.
-   **Tier 2A (`16K < N <= 256K`)**: Sorts `2`–`16` `16K` tiles and merges them
    in place via a zero-scratch Batcher odd-even merge-exchange network with
    fused final-stage decode.
-   **Tier 2B (`256K < N <= 1M`)**: Stripes `64K` strata pseudorandomly across
    `64` `16K` tiles via a 64-way Feistel bijection, routes `2K` quantile slices
    through `2`–`8` `128K` super-buckets into `64` `16K` sub-buckets, and runs
    an exact converging odd-even seam cleanup (`1` sweep on normal inputs;
    guaranteed `<= 32` sweeps worst-case).
-   **1-Word Stability & Special-Float Safety**: `float32` values map
    bijectively onto signed `int32` order (`to_signed_sortable_i32`). When
    `is_stable=True`, Tiers 1–2B pack `(arrival_idx << 1) | sign` (`< 2^20`)
    into unused subnormal and NaN bit gaps; a fused `(8, 128)` VMEM detection
    mask triggers `exact_fallback_sort` only when real `float32` subnormals or
    non-canonical NaNs are present. When `is_stable=False` and `N > 1,024`
    (including `hbm_sample_sort`), plain forward calls canonicalize NaN bit
    patterns (`-NaN`, signaling, and custom payloads) to quiet `+NaN`
    (`0x7FC00000` for `float32`, `0x7FC0` for `bfloat16`), except `float32`
    `0x7FFFFFFF` (which shares the padding sentinel bit pattern and stays
    intact at the NaN tail); ordering and subnormals remain exact, and
    `is_stable=True`, Tier 0 (`N <= 1,024` or batched `n <= 128`), and
    `jax.vjp`/`jax.grad` primals preserve raw NaN bits end-to-end.

### 3.2 Out-of-Core HBM Sample Sort (`hbm_sample_sort`, `1M < N <= 32B`)

Above `1M` elements, `hbm_sample_sort` partitions HBM data into `<= 1M` buckets
in three aligned streaming passes:

1.  **Pass 0 — Stratified Sampling & Pivots (`hbm_pivots`)**: Gathers jittered
    stratified `4 KiB` HBM pages and sorts `(key, arrival_rank)` pairs to pick
    quantile pivots so heavily duplicated keys split evenly across buckets in
    arrival order.
2.  **Pass 1 — Aligned Streaming Partition (`hbm_partition`)**: Streams
    double-buffered `16K` tiles, sorts each tile once, finds all bucket spans in
    parallel via vectorized 7-step binary search, and compacts slices into
    `4 KiB` pages and `16-32 KiB` (or `128 KiB`) macro-DMAs. Uses 1-stage direct
    ping-pong when `B <= 128` (`N <= 97.6M`) so each tile is sorted once, or a
    2-stage coarse-to-fine VMEM cascade (`B > 128`).
3.  **Pass 2 — Leaf Sort & Remainder Stitching (`hbm_leaf_pass`)**: Streams each
    bucket into VMEM using pipelined single-buffer prefetch (`~16 MiB` VMEM
    workspace), sorts it with `transpose_planar_sort` (`<= 16K`, `<= 256K`
    merge-exchange, or `<= 1M` striped engine), and barrel-rotates across
    `4 KiB` page boundaries to stitch variable-length buckets into contiguous
    HBM output.

To stay within VMEM and HBM budgets across scales, the orchestrator selects
between two regimes based on `max_single_level = min(2^30, vmem_cap)`:

-   **1-Level (`N <= max_single_level`)**: Partitions directly into fine buckets
    (`~3.4x` peak HBM); if bucket overflow or `float32` stable special floats
    occur, falls back to XLA `exact_fallback_sort`.
-   **2-Level Super-Bucket Cascade (`N > max_single_level`, up to
    `min(32B, max_hbm_sort_elems_for_vmem())`)**: First partitions into `32`
    super-buckets—placing `0..27` directly in the output buffer (`+14.3%` slack)
    and `28..31` in a small slack buffer—then replays `s = 0..31` sequentially
    reusing one fine-bucket workspace (`~2.2x` peak HBM, never overwriting
    unread super-buckets). Level 2 samples independent jittered `128`-element
    rows (`8,192` or `16,384` strata, chosen from `super_cap_elems` and fine
    bucket count) so sorted and reverse-sorted inputs stay below the `1M`
    bucket cap without retrying across both small- and large-VMEM TPUs. On
    adversarial overflow, recomputes exact pivots with zero extra HBM via
    parallel binary search (`find_exact_*_pivots`); on `float32` stable
    subnormals or non-canonical NaNs, re-runs with raw keys (`use_zero_gap=0`)
    and patches `±0.0` and `NaN` spans in place via
    `patch_zero_and_nan_stability_pallas`.

## 4. Module Architecture

In the complexity column below, `N` is the input length, `S` is the Pass 0
sample count, `B` is the number of buckets, `M <= 1M` is the maximum bucket
size, and `P = 3` is the number of radix passes.

| Module | Scope | Memory | Complexity | Role in `sort()` |
| :--- | :---: | :---: | :---: | :--- |
| `vmem_utils.py` | Shared | VREG / VMEM | `O(N)` | VREG layout constants, `(8 * K, 128)` padding, IEEE-754 `float32 <-> int32` order bijections, lossless FTZ/DAZ-free `bfloat16` bitcast/shift conversions, special-float detection, VPU reductions, and `1K` barrel shifts |
| `transpose_planar_sort.py` | `N <= 1M` | In-VMEM | `O(N log N)` | Production `"mosaic_tpu_vmem"` backend (Tiers 0, 1, 2A, 2B, packed 8-row batched `n <= 128`, and exact fallback for `float32` stable subnormals/non-canonical NaNs) |
| `hbm_sample_sort.py` | `N > 1M` (up to `32B`) | Out-of-Core HBM | `O(N log N)` | Production `"mosaic_tpu_hbm"` 1-level and 2-level orchestrator (standalone `hbm_sample_sort()` also delegates `N <= 1M` to `transpose_planar_sort`) |
| `hbm_pivots.py` | `N > 1M` | HBM / VMEM | `O(S log S)` | Pass 0 stratified sampling, quantile `(key, rank)` pivots, `16K`-tile binary split search, and zero-extra-HBM exact parallel binary-search pivot fallback |
| `hbm_partition.py` | `N > 1M` | HBM / VMEM | `O(N log B)` | Pass 1 direct ping-pong (`B <= 128`), 32-way super-bucket, and 2-stage coarse-to-fine compaction, plus in-place `±0.0`/`NaN` stability patching (`patch_zero_and_nan_stability_pallas`) |
| `hbm_leaf_pass.py` | `N > 1M` | HBM / VMEM | `O(N log M)` | Pass 2 pipelined bucket sorting (`<= 16K`, `<= 256K`, `<= 1M`), `1K`-element remainder stitching, and tiered aligned HBM output DMAs |
| `all_pairs_sort.py` | `N <= 8K` | In-VMEM | `O(N^2)` | Shared Tier 0 (`<= 1K` & batched `n <= 128`) primitives used by `transpose_planar_sort`, plus standalone `pallas_all_pairs_sort_vmem` reference kernel |
| `radix_sort.py` | `N <= 8K` | In-VMEM | `O(P * N)` | Reference 3-pass (`11/11/10`-bit) MXU radix sort (all-pairs digit sort for `<= 1K`; 4-block MXU scatter up to `8K`), not used by `sort()` |
| `bitonic_sort.py` | `N <= 1M` | In-VMEM | `O(N log^2 N)` | Reference Batcher bitonic network in VREGs (`<= 16K`) and tiled VMEM (`<= 1M`), not used by `sort()` |

## 5. High-Level Tokamax API

`sort()` supports `jax.jit`, `jax.vmap` (`"mosaic_tpu_vmem"` forwards mapped
axes straight into its ND path; `"mosaic_tpu_hbm"` executes mapped rows
sequentially via `jax.lax.map`, including under `jax.vmap(jax.jit(...))`; direct
ND inputs with `n > 1M` still fall back to `"xla"`), and `jax.vjp` / `jax.grad`
(`float32`/`bfloat16` gradients run on XLA via a 3-operand DAZ-free
`jax.lax.sort` + `scatter_add`; `int32` returns a `float0` cotangent). Default
dispatch selects:

-   `"mosaic_tpu_vmem"` for 1D `N <= 1M` and batched ND (`x.ndim > 1`, or
    directly `vmap`-traced) with `2,048 < n <= 1M` on TPU (`float32`,
    `bfloat16`, `int32`).
-   `"mosaic_tpu_hbm"` for 1D `N >= 3M` (stable) or `N >= 6M` (unstable) on TPU
    with `>= 20 MiB` usable VMEM, up to
    `min(32B, max_hbm_sort_elems_for_vmem())` (verified to `10B` = `37.25 GiB`
    on a single TPU7x TensorCore).
-   `"xla"` for batched ND inputs (`x.ndim > 1`, or directly `vmap`-traced) with
    `n <= 2,048`, direct ND inputs with `n > 1M`, 1D inputs in the HBM crossover
    gap (`1M < N < 3M` stable or `1M < N < 6M` unstable), non-TPU devices,
    symbolic shapes, or other `Real | Bool` dtypes.

```python
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.sorting import sort

# Default dispatch (selects fastest TPU kernel for shape/dtype with XLA fallback)
x = jax.random.normal(jax.random.key(0), (262_144,), dtype=jnp.float32)
sorted_x = sort(x)

# Stable sort (preserves relative arrival order of equal keys, -0.0 / +0.0,
# subnormals, and NaN payloads)
sorted_stable = sort(x, is_stable=True)

# Differentiable sort via jax.grad / jax.vjp
grad_x = jax.grad(lambda a: jnp.sum(sort(a) * jnp.arange(a.size)))(x)

# Explicit backend selection
sorted_xla = sort(x, implementation="xla")
sorted_vmem = sort(x, implementation="mosaic_tpu_vmem")
sorted_hbm = sort(
    jax.random.normal(jax.random.key(1), (67_108_864,), dtype=jnp.float32),
    implementation="mosaic_tpu_hbm",
)
```

## 6. Benchmarking

Benchmarks compare each implementation against `jax.lax.sort` on TPU via
`tokamax._src.benchmarking.XprofProfileSession`. VMEM-to-VMEM and end-to-end
HBM-to-HBM workloads are measured separately so HBM DMA staging overhead does
not obscure in-VMEM kernel latency:

-   **VMEM-to-VMEM (`128` to `1M`)**:
    `test_utils.verify_and_benchmark_vmem_sort` stages inputs and outputs in TPU
    VMEM via `stage_to_vmem` / `stage_from_vmem`, verifies via compiled HLO that
    no HBM spills occur inside the sort region (including keeping stable
    `jax.lax.sort`'s auxiliary `iota` buffer in VMEM), and excludes only the two
    staging DMAs from XProf timing.
-   **End-to-End HBM-to-HBM (`128` to `64M`)**:
    `test_utils.verify_and_benchmark_sort` profiles full HBM-to-HBM execution
    (`event_filter_regex=None`) against a live `jax.lax.sort` baseline.
    Representative workloads spanning small 1D vectors, LLM vocabulary `top-p`
    (`128K`–`256K`), batched decoding, MoE routing (`1M`), and out-of-core HBM
    (`32M`–`1B`) are defined in `arg_specs.ARG_SPECS`.
-   **Multi-Billion-Element HBM (`1B` to `10B`)**:
    `hbm_sample_sort_large_test.py` profiles large arrays via
    `test_utils.measure_xprof_once_with_output` and validates zero inversions
    plus 64-bit multiset checksum on device via
    `test_utils.verify_large_sorted_on_device` (without requiring a full-size
    XLA reference copy in HBM).

### Performance Characteristics

-   **In-VMEM (`"mosaic_tpu_vmem"`)**: Accelerates 1D `float32`, `bfloat16`, and
    `int32` sorts up to `1M` elements as well as batched ND shapes with
    `n > 2,048`, with the largest relative gains on small/medium VMEM shapes and
    stable sorts. Short-row batches (`n <= 2,048`) dispatch to `"xla"` by
    default.
-   **Out-of-Core HBM (`"mosaic_tpu_hbm"`)**: Accelerates 1D `float32`,
    `bfloat16`, and `int32` sorts above the HBM crossover thresholds (`3M`
    stable / `6M` unstable) up to `32B` elements (verified to `10B`), and
    supports stable sorting beyond `2^31 - 1` elements where `jax.lax.sort`
    fails with 32-bit index overflow (`UNIMPLEMENTED`).

## 7. Assumptions & Limitations

-   **Ascending, single-key, trailing axis**: Only ascending sort along
    `dimension=-1` with `num_keys=1` is currently supported (`sort()` validates
    `x.ndim >= 1` and `x.shape[-1] > 0`).
-   **Pallas dtype & `bfloat16` widening**: TPU Pallas kernels operate natively
    on 32-bit `float32` and `int32`. `bfloat16` is widened losslessly to
    `float32` before sorting (2x working memory, and 1D inputs `> 1B` use
    chunked `jnp.concatenate` conversion). Other `Real | Bool` dtypes and
    symbolic shapes fall back to `"xla"`.
-   **Single-TensorCore execution & memory floors**:
    -   `"mosaic_tpu_vmem"` Tier 2B (`256K < N <= 1M`) allocates `12 MiB` of
        VMEM (`in`, `out`, `scratch`), which may be tight on `16 MiB`-VMEM TPUs.
    -   `"mosaic_tpu_hbm"` accepts 1D direct inputs (direct `x.ndim > 1` falls
        back to `"xla"`; `jax.vmap` maps row-by-row via `jax.lax.map`), requires
        `>= 20 MiB` usable VMEM (`90%` of physical VMEM; smaller chips fall back
        to `"xla"`), and needs `~2.2x` (2-level) to `~3.4x` (1-level) input HBM
        headroom (`4`-byte working size).
    -   **2-level residual overflow guard**: Unlike the 1-level path (which
        falls back to `exact_fallback_sort`), the 2-level cascade cannot stage a
        full XLA fallback without exceeding `~2.2x` HBM headroom or hitting
        XLA's `2^31 - 1` stable-sort limit. After its exact-pivot retry (sized
        with `>= 2 * 16K` Level-1 tile slack and `>= 64K` Level-2 slack), any
        residual overflow raises `RuntimeError` via an ordered
        `jax.debug.callback`, which requires host callback delivery and blocking
        on the returned array (it cannot abort inside runtimes that drop host
        callbacks, such as `jax.export`).
-   **Differentiation (`jax.vjp` / `jax.grad`)**: Gradients run on XLA rather
    than Pallas. Default TPU ops execute a 3-operand DAZ-free `jax.lax.sort`
    (`[keys, raw_bits, iota]`) + `scatter_add` (capped at `N <= 2^31 - 1` for
    stable TPU VJP; requires `jax_enable_x64=True` for unstable VJP above
    `2^32`). Explicit `implementation="xla"` uses a 2-operand `jax.lax.sort`
    (`[x, iota]`), which avoids carrying `raw_bits` when subnormal DAZ is
    acceptable. Unstable VJP routes cotangents arbitrarily within equal-key
    groups, and second-order derivatives are zero.
-   **NaN & subnormal semantics across backends**: `"mosaic_tpu_vmem"` and
    `"mosaic_tpu_hbm"` preserve and order `float32`/`bfloat16` subnormals
    bit-exact, whereas `"xla"` fallback uses `jax.lax.sort` (subject to TPU
    floating-point compare DAZ). For plain `is_stable=False` with `N > 1,024`,
    TPU Pallas kernels canonicalize NaN bit patterns to `+qNaN` (`0x7FC00000` /
    `0x7FC0`), except `float32` `0x7FFFFFFF` (kept intact at the NaN tail);
    `is_stable=True`, Tier 0, and `jax.vjp`/`jax.grad` primals (which run on
    XLA) preserve raw NaN bits.

## 8. Future Work

-   **Key-value (`argsort`) & native Pallas VJP**: Carry 32-/64-bit payload
    indices alongside keys in `transpose_planar_sort` and `hbm_sample_sort` to
    enable `argsort`, multi-array key-value sorting, and Pallas-accelerated VJP
    past `2^31 - 1` elements.
-   **Native 16-bit & additional dtypes**: Add native `bfloat16`/`float16`
    kernels (halving HBM bandwidth and doubling VMEM capacity to `2M` elements)
    plus `uint32` and 64-bit support.
-   **Batched HBM, short-row batched VMEM, & crossover gap**: Support native
    batched HBM sorting without sequential `jax.lax.map`, packed multi-row VMEM
    kernels for `128 < n <= 2,048`, and lower-overhead partitioning in the
    `1M < N < 6M` crossover gap.
-   **Faster exact-pivot recovery**: Repair only overflowing coarse groups (and
    batch 2 coarse groups per 64-bucket pass) in `find_exact_cascaded_pivots`,
    and pre-screen Pass 0 samples for special `float32` bits before 2-level
    Attempt 0.
-   **Descending order, arbitrary axes, & multi-core scaling**: Expose
    `descending=True` and non-trailing `dimension`, shard super-buckets across
    multiple TensorCores/chips, and add `int32` benchmark `ArgSpec`s and a
    PyTorch TPU wrapper.
