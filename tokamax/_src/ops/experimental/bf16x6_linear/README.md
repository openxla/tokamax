# Hopper BF16x6 frozen linear

Use the experimental entry point for dense FP32 linear projections with frozen
weights and optional bias on SM90 (or the JAX `BF16_BF16_F32_X6` baseline).
In VLA, world-model, and embodied-AI workloads where TF32's 10-bit mantissa
cannot replace FP32 training, BF16x6 preserves FP32 accuracy (`~1e-7` relative
L2 vs FP64) while running on Hopper BF16 Tensor Cores.

- `x` has shape `[M, K]` or `[B, S, K]` (FP32).
- `weight` has row-major shape `[N, K]` (FP32) or a pre-packed `PackedWeight`.
- `bias` is `None` or FP32 `[N]`.
- Forward computes `X @ W.T + bias`. Input gradient computes `dY @ W` without
  materializing `W.T` or concatenating `K * 6` operands in HBM.

```python
import jax
from tokamax.experimental import bf16x6_linear as lin

y, pullback = jax.vjp(lambda x_: lin.linear(x_, w, b), x)
(dx,) = pullback(dy)

pw = lin.pack_weight(w)
y = lin.forward(x, pw, b)
dx = lin.dx(dy, pw)
```

`linear` differentiates only with respect to `x` and saves only the weight
representation (not `x` or `bias`). Pass an optional `dx_config` to tune
backward tiling independently of forward. Differentiating with respect to
`weight` or `bias` raises `ValueError`.

## Backends and tiling

| `Config.backend` | Implementation | Constraints |
|---|---|---|
| `"pallas"` (default) | SM90 Mosaic GPU warp-specialized TMA + SS WGMMA (`6` BF16 products per K-tile into a zero-initialized FP32 tile, accumulated in FP32) | Hopper SM90; `M % (groups * tile_m) == 0`, `N % tile_n == 0`, `K % tile_k == 0` |
| `"jax_x6"` | `jnp.matmul(..., precision=DotAlgorithmPreset.BF16_BF16_F32_X6, preferred_element_type=jnp.float32)` | `rounds == 6`; FP32 `[N, K]` weight |

The default `Config` uses `tile_m=64, tile_n=128, tile_k=64, groups=2, num_stages=2`
(`128x128` CTA tile, 128B TMA swizzle, 24-register producer, 208 KiB SMEM).
To match the `BK=32` 3-stage schedules, pass:
- `Config(tile_m=64, tile_n=128, tile_k=32, groups=2, num_stages=3)` (`128x128x32`)
- `Config(tile_m=64, tile_n=64, tile_k=32, groups=2, num_stages=3)` (`128x64x32`)

Run the contract and FP64 gradient checks on Hopper with:
`python -m unittest tokamax._src.ops.experimental.bf16x6_linear.api_test`
