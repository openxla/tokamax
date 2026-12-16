# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import os

from absl import app
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tokamax._src.ops.experimental.fused_moe import host
from tokamax._src.ops.experimental.fused_moe import kernel
from tokamax._src.ops.experimental.fused_moe import layer

BIG = dict(g_local=8, capacity=128, hidden=7168, inter=2048)
SMALL = dict(g_local=32, capacity=128, hidden=512, inter=256)
SHAPES = [pytest.param(BIG, id="dsv4_pro"), pytest.param(SMALL, id="small")]

FORMATS = [
    pytest.param(host.WeightFormat.FP4, id="fp4"),
    pytest.param(host.WeightFormat.FP8, id="fp8"),
]


class _FakeChip:
    """The fields the VMEM accounting reads off a device record.

    The sublane tiling is the 32-byte rule the real chips report -- f32 tiles
    to 8 sublanes, bf16 to 16, eight-bit to 32 -- so the byte figures here are
    the shape of the real ones, not just self-consistent.
    """

    num_lanes = 128
    generation = host.MIN_GENERATION

    def __init__(self, vmem_capacity_bytes=128 * 2**20):
        self.vmem_capacity_bytes = vmem_capacity_bytes

    def get_sublane_tiling(self, dtype):
        return 32 // jnp.dtype(dtype).itemsize


@pytest.fixture
def chip():
    return _FakeChip()


def _estimate(shape, nbuf, chip, weight_format=host.WeightFormat.FP8, **kw):
    """One candidate's cost, at `fit_weight_slots`'s own defaults."""
    return host.vmem_estimate_bytes(
        **shape, nbuf=nbuf, weight_format=weight_format, info=chip, **kw
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("weight_format", FORMATS)
def test_scale_tables_are_slot_deep_not_expert_deep(shape, weight_format):
    """A scale table is staged with the slab it scales, so it is nbuf deep.

    While they were `g_local` deep they were fixed cost, and giving a weight
    slot back bought proportionally less -- on the four-bit path, where the
    block-scale tables are some of the largest buffers, it bought almost
    nothing.
    """
    nbuf = 2
    assert nbuf != shape["g_local"]
    arrays = dict(
        (name, s)
        for name, s, _ in host.vmem_scratch_arrays(
            **shape, nbuf=nbuf, weight_format=weight_format
        )
    )
    for name in ("w1_vm", "w2_vm", "w1s_vm", "w2s_vm"):
        assert arrays[name][0] == nbuf, f"{name} is not slot deep"


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("weight_format", FORMATS)
def test_a_shallower_schedule_costs_strictly_less(shape, weight_format, chip):
    """What the descent trades on: fewer slots, fewer bytes, monotonically."""
    costs = [
        _estimate(shape, host.nbuf_for(d), chip, weight_format)
        for d in range(host.MAX_WEIGHT_PREFETCH_DISTANCE + 1)
    ]
    assert costs == sorted(costs)
    assert len(set(costs)) == len(costs)


@pytest.mark.parametrize("shape", SHAPES)
def test_room_at_the_ceiling_is_taken(shape, chip):
    """No descent when the full runway fits: the ceiling is the default."""
    ceiling = _estimate(shape, host.MAX_NBUF, chip)
    slots = host.fit_weight_slots(**shape, info=chip, limit=ceiling)
    assert slots.fits
    assert slots.distance == host.MAX_WEIGHT_PREFETCH_DISTANCE
    assert slots.nbuf == host.MAX_NBUF
    assert (slots.vmem_bytes, slots.limit) == (ceiling, ceiling)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("distance", range(host.MAX_WEIGHT_PREFETCH_DISTANCE + 1))
def test_the_descent_stops_at_the_first_depth_that_fits(shape, distance, chip):
    """One slot at a time, and it stops the moment it clears.

    The budget is a byte under what the next depth up costs, so the deepest
    schedule that fits is exactly `distance` -- a descent that skipped a rung,
    or dropped straight to zero, lands somewhere else.
    """
    want = _estimate(shape, host.nbuf_for(distance), chip)
    over = (
        _estimate(shape, host.nbuf_for(distance + 1), chip)
        if distance < host.MAX_WEIGHT_PREFETCH_DISTANCE
        else want + 1
    )

    slots = host.fit_weight_slots(**shape, info=chip, limit=over - 1)

    assert slots.fits
    assert slots.distance == distance
    assert slots.nbuf == host.nbuf_for(distance)
    assert slots.vmem_bytes == want


@pytest.mark.parametrize("shape", SHAPES)
def test_over_budget_at_distance_zero_is_reported_not_raised(shape, chip):
    """The builder owns the refusal, so the walk hands back the bottom rung.

    Its figures are the ones the build quotes by name: the cost with the
    runway already given up, which is what says no further shortening helps.
    """
    slots = host.fit_weight_slots(**shape, info=chip, limit=1)

    assert not slots.fits
    assert (slots.distance, slots.nbuf) == (0, 1)
    assert slots.vmem_bytes == _estimate(shape, 1, chip)
    assert slots.limit == 1


# tile_m, and a rows_alloc small enough that the ladder is buildable at all:
# the ladder is for shards whose routed experts fit inside one tile.
TILE_M = 512
ROWS_ALLOC = 1024
LADDER_ARGS = (TILE_M, ROWS_ALLOC, 8, 8)


@pytest.mark.parametrize(
    "override,want",
    [
        (None, tuple(range(128, 513, 128))),
        ("0", tuple(range(128, 513, 128))),
        ("2", (256, 512)),
        ("8", tuple(range(64, 513, 64))),
        ("1", (TILE_M,)),
        ("3", (TILE_M,)),
        ("512", (TILE_M,)),
        ("-1", (TILE_M,)),
    ],
)
def test_the_height_ladder_override(monkeypatch, override, want):
    """The override is a request the ladder still has to be able to honour.

    Unset and zero leave the built-in count. One is the ladder off, by the same
    path a count that cannot be built takes: a step that is not whole row
    blocks, or that does not divide the tile height into equal rungs, or a
    nonsense count. All of them fall back to the single full height rather than
    emitting a ladder whose rungs do not cover the tile.
    """
    monkeypatch.delenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", raising=False)
    if override is not None:
        monkeypatch.setenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", override)

    rungs = kernel.tile_height_rungs(*LADDER_ARGS)

    assert rungs == want
    # Whatever the count, the top rung is the full tile: a full tile's body is
    # never the short one.
    assert rungs[-1] == TILE_M
    assert all(step % host.ROWBLK == 0 for step in rungs)


def test_weight_form_has_wire_scales_and_scratch_omission(chip):
    """BF16 omits `oscl_vm`; FP8, FP4, and INT8 keep it."""
    assert not host.weight_form(host.WeightFormat.BF16).has_wire_scales
    fp8_dtype_form = host.WeightForm(
        host.WeightFormat.BF16,
        jnp.bfloat16,
        jnp.bfloat16,
        None,
        "none",
        jnp.dtype(jnp.float8_e4m3fn),
    )
    assert fp8_dtype_form.has_wire_scales
    for fmt in (host.WeightFormat.FP8, host.WeightFormat.FP4, host.WeightFormat.INT8):
        assert host.weight_form(fmt).has_wire_scales
        scratch = {
            n: (shape, dtype)
            for n, shape, dtype in host.vmem_scratch_arrays(
                **SMALL, nbuf=2, weight_format=fmt
            )
        }
        assert scratch["oscl_vm"] == (
            (host.OUT_PARITIES, 1, SMALL["capacity"]),
            jnp.float32,
        )
    bf16_names = [
        n
        for n, _, _ in host.vmem_scratch_arrays(
            **SMALL, nbuf=2, weight_format=host.WeightFormat.BF16
        )
    ]
    assert "oscl_vm" not in bf16_names
    oscl_bytes = host.array_vmem_bytes(
        (host.OUT_PARITIES, 1, SMALL["capacity"]), jnp.float32, chip
    )
    assert oscl_bytes > 0
    bf16_scratch_bytes = sum(
        host.array_vmem_bytes(shape, dtype, chip)
        for _, shape, dtype in host.vmem_scratch_arrays(
            **SMALL, nbuf=2, weight_format=host.WeightFormat.BF16
        )
    )
    bf16_body_bytes = sum(
        host.array_vmem_bytes(shape, dtype, chip)
        for _, shape, dtype in host.vmem_tile_body_arrays(
            SMALL["capacity"],
            SMALL["hidden"],
            SMALL["inter"],
            weight_format=host.WeightFormat.BF16,
        )
    )
    assert _estimate(SMALL, 2, chip, host.WeightFormat.BF16) == (
        bf16_scratch_bytes + bf16_body_bytes
    )


@pytest.mark.parametrize(
    ("push_from_vmem", "ragged_rows_alloc"),
    [(True, 512), (False, 4 * 8 * 128 + 128)],
)
def test_bf16_kernel_omits_wire_scale_outputs_and_semaphores(
    monkeypatch, chip, push_from_vmem, ragged_rows_alloc
):
    """BF16 builds 2 outputs, drops scale semaphores, and traces cleanly."""
    captured_by_fmt = {}
    monkeypatch.setattr(host.pltpu, "get_tpu_info", lambda: chip)
    monkeypatch.setattr(kernel.pltpu, "get_tpu_info", lambda: chip)
    orig_pallas_call = kernel.pl.pallas_call

    def _make_fake_pallas_call(cap):
        def fake_pallas_call(fn, *, grid_spec, out_shape, compiler_params, name):
            del compiler_params, name
            cap["fn"] = fn
            cap["grid_spec"] = grid_spec
            cap["out_shape"] = out_shape
            return lambda *_args: tuple(
                jnp.zeros(s.shape, s.dtype) for s in out_shape
            )

        return fake_pallas_call

    for fmt in (host.WeightFormat.BF16, host.WeightFormat.INT8):
        captured = {}
        monkeypatch.setattr(
            kernel.pl, "pallas_call", _make_fake_pallas_call(captured)
        )
        kfn = kernel._build_fused_ep_moe_kernel(
            g_local=8,
            capacity=128,
            hidden=512,
            inter=512,
            ep=4,
            weight_format=fmt,
            ragged_rows_alloc=ragged_rows_alloc,
        )
        z_i32 = jnp.zeros((1,), dtype=jnp.int32)
        z_act = jnp.zeros((1, 4, host.HIDDEN_LANE_BLOCK), dtype=jnp.bfloat16)
        w_dtype = host.weight_form(fmt).weight_dtype
        z_w1 = jnp.zeros((8, 512, 1024), dtype=w_dtype)
        z_w2 = jnp.zeros((8, 512, 512), dtype=w_dtype)
        w1s = (
            jnp.ones((8, 1024), dtype=jnp.float32)
            if fmt != host.WeightFormat.BF16
            else None
        )
        w2s = (
            jnp.ones((8, 512), dtype=jnp.float32)
            if fmt != host.WeightFormat.BF16
            else None
        )
        recv, rscl = kfn(
            (z_i32,) * 5,
            z_i32,
            z_i32,
            z_i32,
            z_act,
            None,
            z_w1,
            z_w2,
            w1s,
            w2s,
            recv_rows=512,
            visit=z_i32,
            counts=z_i32,
            rank=z_i32,
        )
        captured["recv"] = recv
        captured["rscl"] = rscl
        captured_by_fmt[fmt] = captured

    bf16 = captured_by_fmt[host.WeightFormat.BF16]
    int8 = captured_by_fmt[host.WeightFormat.INT8]
    assert len(bf16["out_shape"]) == 2
    assert len(bf16["grid_spec"].out_specs) == 2
    assert bf16["rscl"] is None
    assert len(int8["out_shape"]) == 4
    assert int8["rscl"] is not None

    # INT8 has 2 extra weight-scale VMEM buffers + 1 oscl_vm + 2 weight-scale
    # semaphores + (2 if push_from_vmem else 4) wire-scale semaphores.
    expected_scratch_delta = 3 + 2 + (2 if push_from_vmem else 4)
    assert (
        len(int8["grid_spec"].scratch_shapes)
        - len(bf16["grid_spec"].scratch_shapes)
        == expected_scratch_delta
    )

    # Lower the BF16 kernel jaxpr via `jax.eval_shape` to verify `next(it)`
    # operand/output/scratch alignment and zero NoneType dereferences across
    # both `push_from_vmem=True` and two-hop (`push_from_vmem=False`) modes.
    monkeypatch.setattr(kernel.pl, "pallas_call", orig_pallas_call)
    bf16_kfn = kernel._build_fused_ep_moe_kernel(
        g_local=8,
        capacity=128,
        hidden=512,
        inter=256,
        ep=4,
        weight_format=host.WeightFormat.BF16,
        ragged_rows_alloc=ragged_rows_alloc,
    )
    tbl = (
        jax.ShapeDtypeStruct((8, 4), jnp.int32),
        jax.ShapeDtypeStruct((8, 4), jnp.int32),
        jax.ShapeDtypeStruct((8, 4), jnp.int32),
        jax.ShapeDtypeStruct((8, 4), jnp.int32),
        jax.ShapeDtypeStruct((8, 4), jnp.int32),
    )
    out_recv, out_rscl = jax.eval_shape(
        lambda *a: bf16_kfn(
            a[:5],
            a[5],
            a[6],
            a[7],
            a[8],
            None,
            a[9],
            a[10],
            None,
            None,
            recv_rows=512,
            visit=a[11],
            counts=a[12],
            rank=a[13],
        ),
        *tbl,
        jax.ShapeDtypeStruct((ragged_rows_alloc,), jnp.int32),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct(
            (ragged_rows_alloc, 4, host.HIDDEN_LANE_BLOCK), jnp.bfloat16
        ),
        jax.ShapeDtypeStruct((8, 512, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 256, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct((host.N_COUNTS, 4), jnp.int32),
        jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )
    assert out_recv.shape == (512, 4, host.HIDDEN_LANE_BLOCK)
    assert out_recv.dtype == jnp.bfloat16
    assert out_rscl is None


@pytest.mark.parametrize("use_sc", [False, True])
def test_combine_arrivals_none_scales_matches_unit_scales_and_validates(
    monkeypatch, use_sc
):
    """`arrival_scales=None` matches unit scales bit-for-bit on BF16 and validates."""
    if use_sc:
        # Verify the SparseCore scale gather is never invoked when
        # `arrival_scales is None`.
        def _fail_sc(*_args, **_kwargs):
            raise AssertionError("sc_gather_scales must not run for BF16")

        monkeypatch.setattr(layer.sc_routing, "sc_gather_scales", _fail_sc)

    rng = np.random.default_rng(13)
    t_local, topk, lane_blocks, lanes, tile_m = 8, 4, 2, 128, 128
    recv_rows = 32
    arrivals_np = rng.normal(size=(recv_rows, lane_blocks, lanes)).astype(np.float32)
    arrivals_np[0] = -0.0
    arrivals_np[24:] = np.nan
    arrivals = jnp.asarray(arrivals_np, dtype=jnp.bfloat16)
    pos = jnp.asarray(
        rng.integers(0, 24, size=(t_local, topk), dtype=np.int32)
    )
    pos = pos.at[6:].set(jnp.arange(24, 32, dtype=jnp.int32).reshape(2, topk))
    mirror_pos = pos
    weights = jnp.asarray(
        rng.uniform(0.05, 0.5, size=(t_local, topk)).astype(np.float32)
    )
    weights = weights.at[6:].set(0.0)
    row_routes = jnp.asarray([[True]] * 6 + [[False]] * 2)
    unit_scales = jnp.ones((4, tile_m), dtype=jnp.float32)

    ref = layer._combine_arrivals(
        arrivals, unit_scales, pos, mirror_pos, weights, jnp.bfloat16
    )
    got = layer._combine_arrivals(
        arrivals, None, pos, None, weights, jnp.bfloat16, use_sc=use_sc
    )
    ref_masked = jnp.where(row_routes, ref, jnp.zeros_like(ref))
    got_masked = jnp.where(row_routes, got, jnp.zeros_like(got))
    np.testing.assert_array_equal(
        np.asarray(got_masked.view(jnp.uint16)),
        np.asarray(ref_masked.view(jnp.uint16)),
    )

    for ok_dtype in (jnp.float16, jnp.float32):
        ok_arrivals = jnp.asarray(arrivals_np, dtype=ok_dtype)
        ok_ref = layer._combine_arrivals(
            ok_arrivals, unit_scales, pos, mirror_pos, weights, ok_dtype
        )
        ok_got = layer._combine_arrivals(
            ok_arrivals, None, pos, None, weights, ok_dtype, use_sc=use_sc
        )
        np.testing.assert_array_equal(
            np.asarray(jnp.where(row_routes, ok_got, 0)),
            np.asarray(jnp.where(row_routes, ok_ref, 0)),
        )

    for bad_dtype in (jnp.float8_e4m3fn, jnp.int8):
        bad_arrivals = jnp.zeros((recv_rows, lane_blocks, lanes), dtype=bad_dtype)
        with pytest.raises(ValueError, match="arrival_scales is required"):
            layer._combine_arrivals(
                bad_arrivals, None, pos, None, weights, jnp.bfloat16, use_sc=use_sc
            )

    if not use_sc:
        with pytest.raises(ValueError, match="mirror_pos is required"):
            layer._combine_arrivals(
                arrivals, unit_scales, pos, None, weights, jnp.bfloat16
            )


def test_combine_arrivals_scales_and_clamps_out_of_range_mirror_pos():
    """`arrival_scales` multiplies rows by each mirror slot and clamps OOB indices."""
    lane_blocks, lanes, tile_m = 2, 128, 16
    mirror_sublanes = 3
    recv_rows = 8
    rng = np.random.default_rng(29)
    arrivals = jnp.asarray(
        rng.normal(size=(recv_rows, lane_blocks, lanes)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    # Distinct scales so wrapping past the last lane reads a different value.
    arrival_scales = (
        jnp.arange(1, mirror_sublanes * tile_m + 1, dtype=jnp.float32).reshape(
            mirror_sublanes, tile_m
        )
        * 0.1
    )
    pos = jnp.asarray([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=jnp.int32)
    oob_start = mirror_sublanes * tile_m
    mirror_pos = jnp.asarray(
        [
            [0, tile_m + 3],
            [2 * tile_m - 1, oob_start - 1],
            [oob_start, oob_start + 5],
            [7, 2 * tile_m],
        ],
        dtype=jnp.int32,
    )
    weights = jnp.asarray(
        [[0.25, 0.75], [0.4, 0.6], [0.3, 0.7], [0.5, 0.5]], dtype=jnp.float32
    )

    got = layer._combine_arrivals(
        arrivals, arrival_scales, pos, mirror_pos, weights, jnp.float32
    )

    flat_scales = np.asarray(arrival_scales).reshape(-1)
    clamped = np.minimum(np.asarray(mirror_pos), oob_start - 1)
    expected_coef = flat_scales[clamped] * np.asarray(weights)
    arrivals_f32 = np.asarray(arrivals, dtype=np.float32).reshape(recv_rows, -1)
    expected = np.sum(
        arrivals_f32[np.asarray(pos)] * expected_coef[:, :, None], axis=1
    )
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-5)


def _main(argv):
    args = [__file__, "-v", *argv[1:]]
    if cache_dir := os.environ.get("TEST_TMPDIR"):
        args.extend(["-o", f"cache_dir={cache_dir}"])
    if test_filter := os.environ.get("TESTBRIDGE_TEST_ONLY"):
        args.extend(["-k", test_filter])
    if os.environ.get("TESTBRIDGE_TEST_RUNNER_FAIL_FAST") == "1":
        args.append("-x")
    if xml_out := os.environ.get("XML_OUTPUT_FILE"):
        args.append(f"--junitxml={xml_out}")
    raise SystemExit(pytest.main(args))


if __name__ == "__main__":
    app.run(_main)
