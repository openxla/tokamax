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
ignoring padding. Runs may be in descending label order: `[2, 2, 1, 1]`
and `[2, 0, 2]` are supported. Both state modes reject `[2, 1, 2]` and
`[2, 0, 1, 2]`. In eager execution invalid input raises a ValueError; under
JIT the host callback reports the error during execution/synchronization.
For serving, call `prepare_inference_segments(ids, capacity)` in the host
packer and pass that layout to the standalone entry. Validation runs once
per layout, outside the timed operator. IDs are dynamic device operands, so
a compiled call can be reused with another valid batch of the same shape
and capacity. Raw dynamic IDs incur the runtime-check cost.
For standalone export with raw dynamic IDs, use `checked_kimi_delta_attention_inference`; its result
is `(err, (output, state))`. Check `err.throw()` before consuming output.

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

The source boundary solve assumed at most two segments in a token block. A
three-segment test exposed omitted outputs and corrupted carried states.
Boundary blocks now use a token recurrence for arbitrary segment counts;
full and single-segment partial blocks retain the source fused fast paths.
This correctness change can affect boundary-heavy workloads and must be timed.

Run inference_test.py for comparison against Tokamax's independent XLA
recurrence, including in-block boundaries, padding, initial/final states and
empty slots. CPU interpretation is not TPU compilation or performance proof.
Run `python -m tokamax.benchmarks.kda_inference` on TPU to compare the native
entry with existing Mosaic forward using the device timer.

Recorded TPU validation: 12 native numerical cases, six unsupported-entry
checks and four abstract exports passed. Numerical comparisons retain relative
L2 error <=2%. The scope cleanup reruns 22 local interpretation/contract/export
checks; these are not counted as new native device passes. Both benchmark
entry points share one tuple-callable input builder and return batch-first
outputs. Current latency measurements and the H32/N25 regression are documented in
[Pinned inference benchmark report](https://github.com/antgroup/tokamax/blob/08193ce4f054e034537f9974cdba656e3a691fda/docs/ops/kda/review_validation_20261116.md).

Token selection in the boundary recurrence uses mask/reduce, and output
updates use select. JAX 0.11.1 TPU lowering does not support dynamic_slice or
dynamic_update_slice even when the interpreter accepts them. The loop remains
rolled. Four inference_lowering_test.py cases export to an abstract TPU7x
target with interpretation disabled, covering both initial/final-state options.
These check Pallas lowering, not device execution or performance. Chunk size
and head grouping are not public API tuning arguments.
