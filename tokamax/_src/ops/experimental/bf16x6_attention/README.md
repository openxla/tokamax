# Hopper BF16x6 attention

Use the experimental entry point for dense, unmasked FP32 attention on SM90.
In VLA, world-model, and embodied-AI training (such as continuous-control or
latent-dynamics backbones), TF32's 10-bit mantissa causes training divergence
where IEEE FP32 is required; BF16x6 decomposes each FP32 operand into three
BF16 limbs and sums the six leading products on Hopper Tensor Cores to match
FP32 accuracy at Tensor Core throughput.

Q has shape [B, H, Sq, 64]. K and V have shape [B, H, Sk, 64].
All arguments after V are static configuration in the differentiable API.

```python
import jax
from tokamax.experimental import bf16x6_attention as fa

out, pullback = jax.vjp(fa.attention, q, k, v)
dq, dk, dv = pullback(dout)

out, stats = fa.forward(q, k, v, scale=0.125, save_stats=True)
dq, dk, dv = fa.backward(dout, q, k, v, out, stats, scale=0.125)
```

The explicit calls support both single-plane and paired row-statistics
conventions. The default state is FP32 natural-log LSE [B, H, Sq]. Paired
state stacks a row reference and reciprocal sum on axis zero. Use the same
scale in both calls. Paired state and fused backward require Sq = Sk divisible
by 128. The split path pads each length independently and excludes padded keys
from softmax.

| deterministic | Backward | Workspace |
|---|---|---|
| None | Separate dQ and dK/dV | No partial dQ tensors |
| True | Five contractions and ordered FP32 reduction | One dQ partial per 64 keys. Set head_batch to bound live heads |
| False | Five contractions and TMA reduce-add | Unordered dQ updates |

The default Config carries the H100 schedule selected for [14, 16, 1024, 64].
It uses two compute groups, a 24-register producer, two stages and head-local
ordering. The forward pass overlaps QK and PV with separate K/V barriers.
The fused pass uses one compute group. Supply a Pipeline for each pass to
change its schedule. Set overlap=False to try independent consumption
barriers with independent=True. The optional ftz flag enables Mosaic
approximate forward math. The conditional flag retains the row reference
for small changes in the maximum. Four and five products are experimental
split-only controls and have a different error budget.

Run the contract and FP64 gradient checks on Hopper with
`python -m unittest tokamax._src.ops.experimental.bf16x6_attention.api_test`
(requires a `ptxas` supporting Hopper Mosaic TMA instructions).
