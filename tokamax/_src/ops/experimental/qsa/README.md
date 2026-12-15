# Query-Selected Sparse Attention (QSA)

## High-Level Summary

- Model-agnostic composite attention layer: each query attends to top-k selected
  KV blocks plus its own open tail block.
- Composes existing Tokamax kernels instead of forking them:
  - Attention runs on `batched_rpa` over a `compress_ratio`-token virtual-page
    view of the main KV pool.
  - Block selection sits behind `select_blocks`, making it easy to swap in a
    fused indexer kernel.
- Parameterized via `QsaConfig` (head counts/dims, `compress_ratio`,
  `topk_blocks`, RoPE/norm params, KV layout).

## Status & Roadmap

- **v1 (current):** `q_len = 1` per query token (dense + sparse in one
  `batched_rpa` path), pure-JAX `select_blocks` placeholder, XLA scatter
  writebacks, bfloat16 and FP8 main pools, float32 reference.
- **Next:** swap `select_blocks` to fused `lightning_indexer` once
  QSA-compatible, cross-layer schedule reuse, and wiring v2 grouped query blocks
  (`BQ = 16` prefill / `BQ = 4` verify) via `group_union/` and `batched_rpa`
  `page_bitmask`.

## Folder Structure

```text
qsa/
├── common/
│   ├── batch.py: Ragged batch -> per-token request IDs and positions.
│   └── config.py: `QsaConfig`, main-pool row layout, and input validation.
├── group_union/
│   ├── pallas_tc.py: Public TensorCore Pallas TPU entry point for grouped union.
│   ├── pallas_tc_config.py: `GroupUnionPlan` and `GroupUnionConfig`.
│   ├── pallas_tc_kernel.py: Pallas TPU kernel body and launcher.
│   ├── pallas_tc_primitives.py: Array-only TPU VREG sort, shift, MXU, and compaction helpers.
│   └── spec.py: `GroupUnionSpec`, `GroupUnionOutput`, and metadata helpers.
├── index_cache/
│   └── update.py: RoPE, RMSNorm, block pooling, and paged index pool updates.
├── layer/
│   └── qsa.py: `qsa_attention` entry point, KV write, and `select_blocks`.
├── page_table/
│   └── virtual_pages.py: Dense + sparse virtual page table construction.
├── reference.py: Float32 pure-JAX reference implementation.
└── test/
    ├── group_union/
    │   ├── pallas_tc_primitives_test.py: Direct CPU/TPU unit tests for VREG primitives.
    │   ├── pallas_tc_test.py: End-to-end TPU tests for `group_union_pallas_tc`.
    │   ├── reference.py: NumPy test oracle for grouped block union and bitmasks.
    │   ├── spec_test.py: Unit tests for spec validation, metadata, and oracle.
    │   └── test_utils.py: Shared generators, causal oracle, and assertions.
    ├── index_cache_test.py: Index cache, block selection, and reference.
    ├── kv_write_test.py: Main-pool layout parity and token chunking.
    ├── page_table_test.py: Config, batch metadata, and virtual page tables.
    └── qsa_layer_test.py: End-to-end TPU tests against the reference.
```
