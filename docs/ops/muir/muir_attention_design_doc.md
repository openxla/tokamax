<!--
 Copyright 2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# Muir Linear Attention Design Document

This document describes the Tokamax operator API, boundary-pivoted chunkwise algorithm, VMEM-fused Pallas/Mosaic TPU kernel architecture, and TPU performance/accuracy benchmarks for [**Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout**](https://arxiv.org/abs/2611.08376) (Gangavarapu, Tabak, and Schaefer, 2026).

## 1. Overview and Recurrence

Muir executes a channel-wise gated delta-rule recurrence over premerged operands $(\hat{\mathbf{q}}_t, \mathbf{k}_t, \hat{\mathbf{k}}_t, \hat{\mathbf{v}}_t, \log\boldsymbol{\alpha}_t)$:

$$
\mathbf{S}_t = \big(\mathbf{I} - \mathbf{k}_t^\top \hat{\mathbf{k}}_t\big)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \mathbf{k}_t^\top \hat{\mathbf{v}}_t,
\qquad
\mathbf{o}_t = \hat{\mathbf{q}}_t \mathbf{S}_t,
$$

with optional per-head VMEM-fused readout normalization and output gating $\operatorname{RMSNorm}(\mathbf{o}_t; \mathbf{w}_{\mathrm{rms}}) \odot \operatorname{SiLU}(\mathbf{g}_t)$.

- **Premerged Operands:** Upstream layers (such as MaxText `MuirAttention`) fuse gain-modulated queries $\hat{\mathbf{q}}_t = \boldsymbol{\gamma}_t \odot \mathbf{q}_t$, erase-gated keys $\hat{\mathbf{k}}_t = \mathbf{b}_t \odot \mathbf{k}_t$ (or contractive symmetric keys $\mathbf{k}_t = \hat{\mathbf{k}}_t = \sqrt{\mathbf{b}_t} \odot \mathbf{k}_{\mathrm{norm}}$), and write-gated values $\hat{\mathbf{v}}_t = \mathbf{w}_t \odot \mathbf{v}_t$ before entering the kernel.
- **State Precision:** Recurrent state accumulation $\mathbf{S}_t \in \mathbb{R}^{K \times V}$ and cumulative log-retention are always maintained in `float32`.

## 2. Public API and Backends

Tokamax exposes `tokamax.ops.experimental.muir_attention` alongside the configurable TPU op `tokamax.ops.experimental.tpu.MuirAttention` and `tokamax.ops.experimental.tpu.MuirAttentionConfig`:

```python
import tokamax

out, final_state = tokamax.ops.experimental.muir_attention(
    q_hat,
    k,
    k_hat,
    v_hat,
    log_alpha,
    init_state=init_state,
    output_final_state=True,
    chunk_size=256,
    rms_scale=w_rms,
    out_gate=z_g,
    head_major=True,
    implementation="mosaic_tpu",  # or "xla_chunked", "xla", or None (auto)
)
```

To configure TPU-specific options such as `mini_batch` or backward `rematerialize`:

```python
from tokamax.ops.experimental import tpu as tokamax_experimental_tpu

op = tokamax_experimental_tpu.MuirAttention(
    config=tokamax_experimental_tpu.MuirAttentionConfig(
        chunk_size=256,
        rematerialize=True,
    )
)
out, final_state = tokamax.ops.experimental.muir_attention(
    q_hat, k, k_hat, v_hat, log_alpha, implementation=op
)
```

| Implementation | Module | Target Hardware | Description |
| :--- | :--- | :--- | :--- |
| `"mosaic_tpu"` | `pallas_mosaic_tpu.py`, `pallas_mosaic_tpu_kernel.py` | **TPU** *(default on TPU)* | VMEM-fused Pallas/Mosaic TPU forward and reverse-chunk backward kernels with optional fused `RMSNorm * SiLU` epilogue and backward rematerialization. |
| `"xla_chunked"` | `xla_chunked.py` | **CPU / GPU / TPU** *(default fallback)* | Pure-JAX boundary-pivoted chunkwise solver with analytic `jax.custom_vjp`. |
| `"xla"` | `base.py`, `reference.py` | **Reference Oracle** | Exact token-sequential recurrence (`jax.lax.scan`, `float32` state carry). |

All implementations accept `head_major=True` (`[B, H, T, D]`, zero-copy into the Pallas TPU grid when `T` and `D` are tile-aligned) or `head_major=False` (`[B, T, H, D]`), streaming state carry (`init_state`, `output_final_state=True`), and `log_alpha` clamped once to `[-1000, 0]` via `jnp.where` (preserving left-sided derivatives at `0` while keeping `-inf` document-boundary resets finite).

## 3. Pallas/Mosaic TPU Kernel Architecture

`pallas_mosaic_tpu_kernel.py` launches a 2D Pallas grid `(NG, NC)` over the head-major 5D layout `[NG, MB, NC, C, D]` aligned to TPU `(8, 128)` vector tiles and `256 x 256` MXUs:

- **Dynamic VMEM Sizing (`MB = 2` vs. `MB = 1`):** Head mini-batch `MB` and explicit `CompilerParams(vmem_limit_bytes=...)` are derived from `pltpu.get_tpu_info().vmem_capacity_bytes`. The kernel packs `MB = 2` heads per program (with double-buffered HBM DMA overlap) when all of the following hold: `vmem_capacity_bytes >= 32 MiB`, `bfloat16` work dtype, `(B * H) % 2 == 0`, non-interpret mode, `K, V <= 128`, and `C <= 256`; otherwise it falls back to `MB = 1`.
- **Boundary-Pivoted MXU Tree and Block Doubling:** Within each chunk of length `C` (128 or 256), the kernel avoids division-based prefix decay (which overflows `float32` at `C = 256`) in three steps:
  - *Tree construction:* Builds the causal readout matrix `M` and strict-lower erasure matrix `L` over `log2(C)` binary merge levels on the MXU, scaling each left/right half relative to the level's midpoint pivot (splitting the top `n = 128` level into `128 x 128` tiles at `C = 256`).
  - *Block-doubling inverse:* Inverts the `8 x 8` diagonal leaves of `T = I + L` exactly via two `float32` Neumann squarings, then merges off-diagonal blocks bottom-up via `2 x 2` block doubling to form `T^-1`.
  - *Packed MXU solve:* Computes `[U, Y] = T^-1 [V_hat, K_hat_pi]` in a single `256 x 256` MXU contraction at 100% tile occupancy.
- **Clamped Base-2 Decay:** Scales `log_alpha` by `log2(e)` so cumulative log-decays (`lam2`, short for base-2 $\Lambda_2 = \mathrm{cumsum}(\log_2 \alpha)$) feed directly into single-instruction VPU `exp2` clamped to `[-125, 0]`, avoiding underflow `NaN`s on arbitrarily fast-decaying channels.
- **Tiered Precision (Split-`bfloat16` State and Exact 3-Part Exponents):** Because TPU MXUs execute `bfloat16` much faster than native `float32`, each contraction uses the minimum precision needed for numerical stability (with `float32` accumulation throughout):
  - *Exact 3-part `(hi, mid, lo)` `bfloat16` split (24-bit `float32` exact):* Exponent-space MXU prefix sums (`lam2`, `lam2_last_bcast`) and chunk-end retention broadcasts (`pi_end_kv`), where rounding error would amplify exponentially under `exp2`.
  - *Native `float32` (`Precision.HIGHEST`):* Small `8 x 8` diagonal leaf Neumann inverses that seed all subsequent block-doubling merges.
  - *2-part `(hi, lo)` `bfloat16` split (~16-bit mantissa):* Contractions against the persistent `float32` recurrent state `S_0` and backward cotangent `dS`, preventing long-horizon drift.
  - *Native `bfloat16`:* Bounded intra-chunk Gram products (`M`, `L`), block-doubling merges, and `[M; K_tilde^T] V_tilde` (promoted to `float32` when `high_prec=True`).
- **Associative State-Adjusted Evaluation:** Keeps `S` (and reverse-time `dS`) resident in VMEM across chunks, evaluates `[Y; Q_hat_pi] S_0`, forms `V_tilde = U - Y S_0` in VMEM, and evaluates `[M; K_tilde^T] V_tilde` in one packed MXU contraction, omitting `M Y`, `K_tilde^T Y`, and `P_read` (cutting Stage-(iii) cross-chunk MXU FLOPs by 33% forward and 27% backward).
- **Fused Epilogue and Rematerialization:** Optionally fuses `RMSNorm(o) * SiLU(out_gate)` and its analytic VJP into the Pallas kernel (keeping intermediate outputs in VMEM without extra HBM round-trips) using exact `2^-70` overflow-safe prescaling and a compact 8-sublane `rms_scale` HBM/VMEM tile (`[MB, 8, V]`). Setting `rematerialize=True` recomputes `(M, T^-1, Z)` during the reverse-chunk backward pass so only chunk-boundary states `S_0` are saved to HBM.

## 4. TPU7x Latency and Numerical Parity

### Standalone Kernel Latency (Single TPU7x TensorCore)

Measured (`TRACE_ONLY_XLA`, `B = 2, H = 16, K = V = 128, C = 256, bfloat16`) comparing sequential scan (`xla`), pure-JAX chunkwise (`xla_chunked`), and the Pallas TPU kernel (`mosaic_tpu`) in token-major (`head_major=False`) and head-major (`head_major=True`) layouts:

| `T` | `xla` Fwd (us) | `xla_chunked` Fwd (us) | **Pallas Fwd (us)** | `xla_chunked` Fwd+Bwd (us) | Pallas Fwd+Bwd (`head_major=False`, us) | **Pallas Fwd+Bwd (`head_major=True`, us)** | **Pallas Fwd+Bwd (`us/tok`)** | Fwd+Bwd Speedup vs. `xla_chunked` |
| ----: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4,719.0 | 367.4 | **294.0** | 1,946.7 | 619.1 | **577.9** | **0.56** | **3.37x** |
| 1,024 | 11,310.5 | 906.5 | **576.7** | 4,207.0 | 1,291.8 | **1,155.7** | **0.56** | **3.64x** |
| 2,048 | 22,742.1 | 1,792.5 | **1,135.3** | 6,535.6 | 2,439.6 | **2,285.7** | **0.56** | **2.86x** |
| 4,096 | 45,590.9 | 3,778.7 | **2,274.3** | 13,505.5 | 4,936.4 | **4,578.9** | **0.56** | **2.95x** |
| 8,192 | 91,022.5 | 8,608.2 | **4,502.4** | 25,511.0 | 9,748.0 | **9,069.3** | **0.55** | **2.81x** |
| 16,384 | OOM | 59,574.8 | **9,057.6** | 120,765.8 | 19,553.2 | **18,211.4** | **0.56** | **6.63x** |
| 32,768 | OOM | 23,669.6 | **18,150.4** | 77,237.3 | 39,168.1 | **36,500.3** | **0.56** | **2.12x** |

*Notes:* `Pallas Fwd+Bwd (us/tok)` normalizes head-major Fwd+Bwd latency by `B * T`, showing constant per-token latency (`0.55-0.56 us/tok`). The non-monotonic `xla_chunked` spike at `T = 16,384` (`120.8 ms`, `6.63x` speedup) reflects an XLA VMEM-to-HBM spill cliff before XLA switches memory schedules at `T = 32,768` (`77.2 ms`).

To reproduce on TPU, time a compiled Fwd+Bwd step with `tokamax.ops.experimental.muir_attention(..., chunk_size=256, head_major=True, implementation="mosaic_tpu")` vs. `implementation="xla_chunked"`:

```python
import time, jax, jax.numpy as jnp, tokamax

B, H, T, D = 2, 16, 4096, 128
k = jax.random.PRNGKey(0)
q_hat, kk, k_hat, v_hat = [
    jax.random.normal(jax.random.fold_in(k, i), (B, H, T, D), jnp.bfloat16)
    for i in range(4)
]
log_alpha = -jax.nn.softplus(
    jax.random.normal(jax.random.fold_in(k, 4), (B, H, T, D), jnp.float32)
)

for impl in ("mosaic_tpu", "xla_chunked"):
  fn = jax.jit(jax.value_and_grad(
      lambda *xs: tokamax.ops.experimental.muir_attention(
          *xs, chunk_size=256, head_major=True, implementation=impl
      )[0].sum()
  ))
  jax.block_until_ready(fn(q_hat, kk, k_hat, v_hat, log_alpha))  # warmup
  t0 = time.perf_counter()
  for _ in range(20):
    jax.block_until_ready(fn(q_hat, kk, k_hat, v_hat, log_alpha))
  print(f"{impl}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us")
```

### Numerical Parity vs. `float32` Sequential Oracle (TPU7x, `bfloat16`)

Measured at `B = 2, H = 16, K = V = 128, C = 256, head_major=True` against `xla` (`Precision.HIGHEST`):

| Implementation | `T` | `out` Rel L2 | `out` `1 - cos` | `dq_hat` Rel L2 | `dk` Rel L2 | `dv_hat` Rel L2 | `d_log_alpha` Rel L2 |
| :--- | ----: | ---: | ---: | ---: | ---: | ---: | ---: |
| `xla_chunked` | 512-32,768 | `3.52e-3` | `6.19e-6` | `3.70e-3` | `3.74e-3` | `3.57e-3` | `2.79e-3` |
| **`mosaic_tpu`** | 512 | `3.79e-3` | `7.18e-6` | `3.48e-3` | `3.61e-3` | `3.32e-3` | `2.81e-3` |
| **`mosaic_tpu`** | 4,096 | `3.81e-3` | `7.25e-6` | `3.50e-3` | `3.66e-3` | `3.32e-3` | `2.93e-3` |
| **`mosaic_tpu`** | 32,768 | `3.81e-3` | `7.25e-6` | `3.50e-3` | `3.66e-3` | `3.32e-3` | `2.94e-3` |

## 5. Files and Tests

- `tokamax/_src/ops/experimental/muir/`: `reference.py`, `base.py`, `xla_chunked.py`, `xla_chunked_tree.py`, `arg_specs.py`, `pallas_mosaic_tpu.py`, `pallas_mosaic_tpu_kernel.py`, `api.py`, `test_base.py`
- `tokamax/ops/experimental/__init__.py` (`muir_attention`) and `tokamax/ops/experimental/tpu.py` (`MuirAttention`, `MuirAttentionConfig`)
- Unit tests: `tokamax/_src/ops/experimental/muir/xla_chunked_test.py`, `tokamax/_src/ops/experimental/muir/pallas_mosaic_tpu_test.py`, `tokamax/_src/ops/ops_list_test.py`

## Citation

```bibtex
@article{gangavarapu2026muir,
  title   = {Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout},
  author  = {Gangavarapu, Tushaar and Tabak, Gil and Schaefer, Clemens JS},
  journal = {arXiv preprint arXiv:2611.08376},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.08376}
}
```
