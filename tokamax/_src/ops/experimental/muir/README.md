<!--
 Copyright 2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Muir Linear Attention (`tokamax.ops.experimental.muir_attention`)

Implementation of the gated channel-wise delta-rule recurrence and fused output epilogue from [**Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout**](https://arxiv.org/abs/2611.08376) (Gangavarapu, Tabak, and Schaefer, 2026).

For the mathematical derivation, boundary-pivoted decay tree, VMEM layout, numerical precision, and hardware benchmarks, see [Muir Attention Design Doc](https://github.com/openxla/tokamax/blob/main/docs/ops/muir/muir_attention_design_doc.md).

## Recurrence

Given gate-folded ("premerged") operands $`(\hat{q}_t, k_t, \hat{k}_t, \hat{v}_t, \log \alpha_t)`$ with $`\log \alpha_t \le 0`$, where the caller has already multiplied the per-step query, erase, and write gates into $`\hat{q}_t = \gamma_t \odot q_t`$, $`\hat{k}_t = b_t \odot k_t`$ (or contractive symmetric $`k_t = \hat{k}_t = \sqrt{b_t} \odot k_{\mathrm{norm}}`$), and $`\hat{v}_t = w_t \odot v_t`$:

$$
S_t = (I - k_t^\top \hat{k}_t)\,\mathrm{Diag}(\alpha_t)\,S_{t-1} + k_t^\top \hat{v}_t, \qquad o_t = \hat{q}_t S_t
$$

When `rms_scale` and/or `out_gate` are supplied, the optional per-head `RMSNorm(o) * SiLU(out_gate)` epilogue is fused directly into the Pallas TPU kernel (registered under Tokamax's standard `"mosaic_tpu"` backend name), keeping intermediate chunk outputs resident in VMEM without extra HBM round-trips (and matching `reference.apply_output_epilogue` in `xla` / `xla_chunked`).

## Numerical Precision (Pallas TPU)

To keep recurrent dynamics accurate without slow native `float32` MXU passes, `pallas_mosaic_tpu_kernel.py` tiers matmul precision by numerical sensitivity (with `float32` accumulation throughout):

| Operation | Precision (`bfloat16` mode) | Why |
| :--- | :--- | :--- |
| Exponent prefix sums (`lam2`, `lam2_last_bcast`) & chunk-end retention broadcasts | **Exact 3-part `bf16` split** (full 24-bit `f32` mantissa) | Small rounding errors in $`\sum \log_2 \alpha_t`$ exponentiate into large relative decay errors across a chunk. |
| `8x8` diagonal leaf Neumann inverses (`t_inv_f32`) | **`float32` (`Precision.HIGHEST`)** | Small $8 \times 8$ leaves seed the full $256 \times 256$ block-doubling inverse $T^{-1}$. |
| Cross-chunk state contractions (`[Y; Q_hat_pi] S_0`, `dS` updates) | **2-part `bf16` split** (~16-bit mantissa) | Recurrent state $`S_t`$ and cotangent $`dS_t`$ accumulate across all chunks; plain `bf16` (7-bit mantissa) drifts over long sequences. |
| Intra-chunk tree Gram products (`M`, `L`), block doubling, & `[M; K_tilde^T] V_tilde` | **Native `bfloat16` MXU** | Bounded local intra-chunk contractions; `high_prec=True` promotes all intermediates to `float32`. |

## Backends and Files

| File | Role |
| :--- | :--- |
| `api.py` | Public `tokamax.ops.experimental.muir_attention` dispatch (`mosaic_tpu` -> `xla_chunked` -> `xla`) |
| `base.py` | `MuirAttention` `Op` base class and input shape/dtype validation |
| `reference.py` | Exact token-sequential `xla` oracle, `clamp_nonpositive` / `clamp_log_alpha`, and output epilogue |
| `xla_chunked.py` | Pure-JAX chunkwise solver (`xla_chunked`) and `Op` wrapper for CPU/GPU/TPU |
| `xla_chunked_tree.py` | Boundary-pivoted binary tree and custom-VJP triangular solve helpers for `xla_chunked` |
| `arg_specs.py` | Representative Muir pretraining shapes for Tokamax benchmarking and autotuning |
| `pallas_mosaic_tpu.py` | `tokamax.ops.experimental.tpu.MuirAttention` `Op` wrapper and `MuirAttentionConfig` |
| `pallas_mosaic_tpu_kernel.py` | VMEM-fused Pallas/Mosaic TPU forward and backward kernels (`mosaic_tpu`) |
| `test_base.py` | Shared forward/backward parity test suite against `reference.muir_sequential` |
| `xla_chunked_test.py` | Unit tests for `xla`, `xla_chunked`, API dispatch, and validation |
| `pallas_mosaic_tpu_test.py` | Unit and TPU hardware tests for `mosaic_tpu`, rematerialization, and VMEM sizing |

## Quick Usage

```python
from tokamax.ops import experimental as tokamax_experimental
from tokamax.ops.experimental import tpu as tokamax_experimental_tpu

# Automatic dispatch (mosaic_tpu on TPU, xla_chunked elsewhere)
out, s_final = tokamax_experimental.muir_attention(
    q_hat,
    k,
    k_hat,
    v_hat,
    log_alpha,
    init_state=s0,
    output_final_state=True,
    chunk_size=256,
    rms_scale=w_rms,
    out_gate=z_g,
)

# Explicit Pallas/Mosaic TPU configuration with backward rematerialization
op = tokamax_experimental_tpu.MuirAttention(
    config=tokamax_experimental_tpu.MuirAttentionConfig(
        chunk_size=256, rematerialize=True
    )
)
out, s_final = tokamax_experimental.muir_attention(
    q_hat,
    k,
    k_hat,
    v_hat,
    log_alpha,
    rms_scale=w_rms,
    out_gate=z_g,
    implementation=op,
)
```
