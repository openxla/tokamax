# LSINT4 MoE Kernel (Experimental)

A standalone, minimal 4.50-bit-per-weight (`LSINT4`) Mixture-of-Experts (MoE)
operator for TPU v7 (Mosaic Pallas) with an exact XLA reference implementation.

## Format Overview (`LSINT4`, 4.50 bpw)

Each expert weight matrix is represented in bilinear scaled form
`W ≈ diag(S) * C * diag(F)`, where:

- `S` (`[K]` or `[E, K]` in `bfloat16`, optional) is a per-channel input
  smoothing scale applied to activations before dynamic FP8 quantization.
- `F` (`[E, N]` in `bfloat16` or `float32`) is a per-output-channel row scale
  applied after MXU accumulation.
- `C` (`[E, K, N]`) is stored in `LSINT4` with group size `g = 8` along the
  contraction axis `K`:
  - Eight 4-bit symmetric half-integer codes (`code = q - 8 in [-8, 7]`,
    representing `FP8_E4M3FN(code + 0.5) in {-7.5, -6.5, ..., +7.5}`), plus
  - One 4-bit group selector `t in {0..15}` (`36 bits / 8 weights = 4.50 bpw`)
    indexing a 16-entry FP8 byte-offset table `d[0..15]`.

On TPU v7, `tpu.dynamic_gather` decodes both the 16-entry `d[0..15]` table and
the 16 fixed half-integer FP8 bytes from a single `(32, 128)` VMEM LUT, and
4-way `uint32` byte addition adds `d[t]` carry-free whenever `0 <= d[t] <= 47`.

### Dynamic Per-Layer Offset Table `d[0..15]`

`offset_lut` defaults to
`DEFAULT_OFFSET_LUT = (0, 8, 12, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)`,
but may also be passed at runtime as a dynamic `int32[16]` (or `uint8[16]`)
JAX array (e.g., a per-layer buffer). Because `d[0..15]` is loaded into the
kernel via a VMEM input operand rather than compiled as a constant, different
layers can use distinct `d` tables without recompilation.

### Contraction-Axis Tile Alignment (`pi_8`)

Within each 256-element `K`-tile, an offline bijection `pi_8` transposes
`(32, 8) <-> (8, 32)` so every 8-weight group aligns along the 8-sublane vector
axis (zero runtime cross-sublane shuffles). Gate/up output columns are permuted
with the matching `pi_8` bijection so SwiGLU intermediates align directly with
`W_down`. Callers pass `hidden`, `s_gu`, `s_dn`, and `w_dn_scale` in natural
(unpermuted) channel order.

## API

```python
from tokamax._src.ops.experimental.lsint4_moe import api, codec

packed = codec.pack_lsint4_moe_weights_np(
    w_gu_f32,          # [E, H, 2 * I]
    w_dn_f32,          # [E, I, H]
    s_gu=s_gu_f32,     # optional [H] or [E, H]
    s_dn=s_dn_f32,     # optional [I] or [E, I]
    offset_lut=d_lut,  # optional 16-entry int table (0 <= d[t] <= 47)
)

out = api.lsint4_moe(
    hidden,            # [T, H] bf16
    topk_ids,          # [T, k] int32
    topk_weights,      # [T, k] float32 / bf16
    packed.w_gu_packed,
    packed.w_gu_scale,
    packed.w_dn_packed,
    packed.w_dn_scale,
    s_gu=s_gu,         # optional [H] or [E, H] bf16 (natural order)
    s_dn=s_dn,         # optional [I] or [E, I] bf16 (natural order)
    offset_lut=d_lut,  # optional runtime [16] int32/uint8 JAX array
    expert_start=0,    # global id of local expert 0 (EP)
    routed_scale=1.0,
)
```
