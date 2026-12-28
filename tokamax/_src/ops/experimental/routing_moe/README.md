# Routing MoE

## High-Level Summary

- E2E MoE solution that can handle complex permutations of routing use cases.
- Leverages the "Functional Core, Imperative Shell" design pattern.
  - Abstracts complex memory transfer logic away from core computational logic.
  - Maximizes extensibility to support complex data transfer strategies.
- Provides helper functions for any data movement happening outside gmm.

## Features

- `gmm/kernel.py`: Overlaps gather/scatter DMA descriptor compute with matmul.
  - Supports optional remote scatter and quantized gather/scatter.
  - Supports subchannel-quantized weights and dynamic activation quantization.
  - Fuses gate/up, activation, and down projections when tiled weights fit in VMEM.
- `pack/kernel.py`: Performs layout conversion for efficient per-row DMA.
  - Supports optional subchannel-quantization.
- `collective/kernel.py`: Overlaps SC and TC collectives for SP inputs.
  - Defaults to XLA all-gather and supports explicit SC async all-to-all.
  - Overlaps async TC RDMA all-gather for top-k routing metadata.
- `combine/kernel.py`: Performs top-k reduction and layout unpacking.
  - Supports ragged reduction and optional per-lane dequantization.
- All kernels provide heuristics to find optimal tiling configurations at compile time.
- Exposes a Tokamax op wrapper in `adaptor/` for benchmarking, autotuning, and XLA fallback.

## Roadmap

- More exhaustive compile-time heuristics for near-optimal OOTB strategies.
- Optimizations for low-batch decode.

## Folder Structure

```text
routing_moe/
├── adaptor/
│   ├── api.py: Tokamax functional API and backend dispatch.
│   ├── arg_specs.py: Benchmark and autotuning argument specs.
│   ├── base.py: Tokamax `RoutingMoe` op base class.
│   ├── pallas_mosaic_tpu.py: Mosaic TPU op implementation and autotuning config.
│   └── reference.py: Unsharded XLA reference implementation.
├── collective/
│   ├── all2all_util.py: Shared helpers for SC async all-to-all.
│   ├── config.py: Compile-time static configuration object.
│   ├── kernel.py: Overlapping SC and TC input collective dispatcher.
│   ├── plan.py: Tunable mode overrides for the input collective.
│   ├── spec.py: Validated problem specification of the input collective.
│   ├── xla_allgather.py: XLA activation all-gather.
│   ├── sc/
│   │   ├── async_all2all.py: SC MPMD async ragged activation all-to-all entry point.
│   │   ├── sc_memory.py: Shared SCV/SCS buffer containers and load/store primitives.
│   │   ├── scs_rdma.py: ScalarSubcore remote DMA kernels.
│   │   └── scv_schedule.py: VectorSubcore phased RDMA scheduling kernel.
│   └── tc/
│       └── async_allgather.py: TC split async RDMA routing all-gather.
├── {combine, pack}/
│   ├── config.py: Compile-time static configuration object.
│   ├── kernel.py: Relayout kernels (large <-> compact) and top-k reduction.
│   ├── plan.py: Tunable execution parameters and heuristics.
│   └── spec.py: Validated problem specification of the kernel.
├── common/
│   ├── arg.py: PyTree wrappers pairing tensor data with static specs.
│   ├── dataclass_util.py: Invariant decorators for unresolved/resolved classes.
│   ├── extended_tpu_info.py: Extended TPU hardware info, budgets, and capabilities.
│   ├── layout_util.py: Utility for compact and large layout transformation.
│   ├── out_format.py: Target representation formats for kernel outputs.
│   ├── quant_util.py: Dynamic activation quantization helpers.
│   ├── spec.py: Static specs of materialized kernel inputs and outputs.
├── gmm/
│   ├── compute.py: Stateless matrix multiplication logic.
│   ├── config.py: Compile-time static configuration object.
│   ├── kernel.py: GMM entry point expecting a compact layout for activations.
│   ├── memory/
│   │   ├── data_ref.py: Passive ref PyTree schemas shared between sram_io and reg_io.
│   │   ├── reg_io.py: On-chip SRAM <-> register loads, stores, and layout transforms.
│   │   └── sram_io.py: On-chip SRAM buffer ownership, BlockSpecs, and operand transfers.
│   ├── metadata.py: Per-step metadata for pipeline and memory modules.
│   ├── pipeline.py: Main orchestrator for stateful DMA and stateless compute.
│   ├── plan.py: Tunable execution parameters with no impact on outputs.
│   ├── spec.py: Validated problem specification of the routing GMM kernel.
│   └── sram_estimate.py: Static VMEM and SMEM footprint estimators.
├── layer/
│   ├── config.py: Compile-time static configuration object for the MoE layer.
│   ├── modular.py: Modular MoE entry point for pre-computed top-k routing.
│   ├── monolithic.py: Monolithic MoE entry point computing routing + MoE.
│   └── plan.py: Tunable MoE execution parameters with no impact on outputs.
├── sort/
│   ├── config.py: Compile-time static configuration object.
│   ├── kernel.py: JIT-compiled routing sort dispatcher.
│   ├── plan.py: Tunable execution parameters and hardware-derived heuristics.
│   ├── sort_util.py: Shared array clamping, padding, and histogram helpers.
│   ├── spec.py: Validated problem specification of routing_sort.
│   ├── xla_sort.py: Pure-XLA and trivial-shape routing sort fallback.
│   └── tc/
│       ├── transpose_planar_16k.py: Single-tile 16K transpose-planar kernel.
│       ├── transpose_planar_merge.py: Multi-tile merge-exchange sort kernel.
│       └── transpose_planar_util.py: Shared VREG transpose-planar helpers.
└── test/
    ├── ast/
    │   ├── ast_test_lib.py: Shared source discovery and AST helpers.
    │   └── *_unit_test.py: Repo-wide static AST invariant checks.
    ├── helper/
    │   ├── helper_assert.py: Bit-exact and tolerance assertions built on chex.
    │   ├── helper_bitcast.py: Bit-exact Pallas bitcast kernel for TPU and CPU.
    │   ├── helper_shapes.py: Static model configs (dims, experts, top-k).
    │   ├── helper_cases.py: Serving-time cases (model config + token/shard).
    │   ├── helper_inputs.py: Shared input and routing tensor generators.
    │   ├── helper_reference.py: Pure-XLA reference implementations.
    │   ├── helper_util.py: Feature-support checks and benchmarking helpers.
    │   └── *_unit_test.py: Unit tests for shared test helpers.
    └── {adaptor, collective, combine, common, gmm, layer, pack}/
        ├── *_test_lib.py: Case generation and reference validation helpers.
        ├── *_unit_test.py: Synthetic edge-case and stress tests.
        ├── *_prod_test.py: Production model shapes and benchmarks.
        └── *_test.py: Block-scaled and Tokamax op interface/parity tests.
```

## Numeric Test Structure

```text
Check:    [bit] Bit-exact  |  [tol] Tolerance
Baseline: gt (ground truth: NumPy / raw input)  |  xla (XLA ref)  |  kern (baseline kernel)

routing_moe/
├── helper/
│   ├── bitcast:        [bit] vs gt     cross-dtype bitcast, sharding
│   ├── assert:         [bit] vs gt     signed zero, NaN bits, slices, pytrees
│   │                   [tol] vs gt     scalar, rtol/atol tolerances
│   └── reference:      [bit] vs gt     unquantized pack, scale packing
│                       [tol] vs gt     pack, combine, gmm references
├── common/
│   ├── layout_util:    [bit] vs gt     compact <-> large, lane concat/split
│   └── quant_util:     [tol] vs gt     scale accuracy, quant/dequant
├── pack/
│   ├── unquantized:    [bit] vs xla    unit, prod
│   └── quantized:      [bit] vs xla    unit, prod
│                       [tol] vs gt     dequantized output
├── collective/
│   └── collective:     [bit] vs gt     multi-axis all-gather, SC all2all, embedded scales
├── combine/
│   ├── unit & prod:    [bit] vs xla    unquantized, quantized reduce-unpack
│   └── ragged sum:     [tol] vs xla    sharded sum vs dense
├── gmm/
│   ├── memory:         [bit] vs xla    routing, w1/w2 DMA, pre/postquant, skipping, remote scatter
│   ├── metadata:       [bit] vs gt     tile walk, shard boundaries
│   ├── compute:        [bit] vs kern   prequant vs dynamic
│   │                   [tol] vs xla    matmul, quant stages
│   ├── unit:           [bit] vs kern   tiling, prefetch, prequant, metadata, remote scatter, skipping
│   │                   [tol] vs xla    general numerics
│   ├── block-scaled:   [tol] vs xla    block-scaled kernels
│   └── prod:           [bit] vs kern   metadata walk, remote scatter
│                       [tol] vs xla    prod shapes, remote unpermute
└── layer/
    └── unit & prod:    [tol] vs xla    end-to-end MoE
```
