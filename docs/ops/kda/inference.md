# Standalone native KDA inference

The experimental `inference.kimi_delta_attention_inference` entry point ports
`tops/ops/kda/forward_inference{,_kernel}.py` from primatrix/pallas-kernel
`c82625a2bdadd5881b12f1ab37ec3fa2004c9780`. Inputs and output are batch-first
[B,T,H,D], as in that standalone source API. Existing training APIs and VJPs
use their existing training VJP. For head-first inputs use
`PallasMosaicTpuKimiDeltaAttention(config=Config(native_inference=True))`.
The forward-only configuration rejects training residuals and unsupported
features. Its batch-first wrapper also rejects differentiation.

Standalone prefill accepts one run per positive label within each batch row,
ignoring zero padding. Standalone IDs must lie in `[0, max_num_segments]`.
Runs may be in descending label order: `[2, 2, 1, 1]`
and `[2, 0, 2]` are supported. Both state modes reject `[2, 1, 2]` and
`[2, 0, 1, 2]`. Eager calls raise ValueError on invalid input.
For serving, call `prepare_inference_segments(ids, capacity)` in the host
packer and pass that layout to the standalone entry. Validation runs once
per layout, outside the timed operator. IDs are dynamic device operands, so
a compiled call can be reused with another valid batch of the same shape
and capacity. For JIT or export with raw dynamic IDs, use `checked_kimi_delta_attention_inference`; its result
is `(err, (output, state))`. Check `err.throw()` before consuming output.

Validated standalone layouts go directly to one native kernel even when
labels descend. The checked entry masks out-of-range labels to zero after
recording the error, before any state access. An omitted `delta_time_bias`
uses zero bias.

The head-first configured public operator retains the XLA-compatible adapter
for arbitrary public IDs. For `[2, 1, 2]`, it supplies three logical spans
in rolling mode, or stably groups tokens by state slot and restores public
order in slot mode. In both cases the kernel sees grouped logical sequences.
Reusing a state slot across separate decode calls is independent of this
within-row constraint.

This is one native segment-ID Pallas call, with in-kernel Q/K normalization,
safe gate activation, intra-chunk solve, recurrence and output. It creates no
aligned token buffers and stores no Aqk/Akk/gate-prefix/hidden-state residual
tape. Logical K/V dimensions may be padded for TPU alignment. Final states
are optional FP32 [B,N,H,K,V]; empty slots retain h0 or zero.

The port retains the BF16-only contract, T divisible by 64, one positive label per run
with zero padding allowed between active tokens, explicit max_num_segments,
safe raw gates with lower_bound in [-5,0), and in-kernel Q/K normalization.
Beta is clipped to [0,1] and a_log capped at 80, matching the inference source.
It does not support CP. Tuning uses Tokamax hardware limits rather than source
environment overrides; source training/aligned alternatives are not enabled.

Stateless boundary tiles use a block-diagonal solve. Masking both the
query/key products and the triangular system isolates each logical span.
Only the first span can consume incoming state and only the last contributes
to the next tile. Padding holes in one span preserve the incoming state.
Full tiles and partially padded single spans keep their original fast paths.
Tiles with explicit initial or returned state still use a token recurrence
to load and store every affected slot.

Run inference_test.py for comparison against Tokamax's independent XLA
recurrence, including in-block boundaries, padding, initial/final states and
empty slots. CPU interpretation is not TPU compilation or performance proof.
Run `python -m tokamax.benchmarks.kda_inference` on TPU to compare the native
entry with existing Mosaic forward using the device timer.

## Choosing a prefill path

For stateless prefill, the solve handles multiple spans in a tile without a
per-token loop. For explicit slots, benchmark the target length distribution
because boundary tiles still run sequentially. The [PR measurements](https://github.com/openxla/tokamax/pull/1691)
include wall and device times and the cost boundaries of the comparison.

Token selection in the boundary recurrence uses mask/reduce, and output
updates use select. JAX 0.11.1 TPU lowering does not support dynamic_slice or
dynamic_update_slice even when the interpreter accepts them. The loop remains
rolled. Six inference_lowering_test.py cases export to an abstract TPU7x
target with interpretation disabled, including both manual state DMAs at N=7.
These check Pallas lowering, not device execution or performance. Chunk size
and head grouping are not public API tuning arguments.
