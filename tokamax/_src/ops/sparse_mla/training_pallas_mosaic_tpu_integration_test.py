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
"""Integration, CostEstimate, rotating gather slot, and autotuning tests."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
from jax.experimental import pallas as pl
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
import tokamax
from tokamax._src import numerics
from tokamax._src.ops.sparse_mla import api
from tokamax._src.ops.sparse_mla import training_arg_specs
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu as tpu_op
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp as vjp_op
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp_kernel as vjp_kernel
from tokamax._src.ops.sparse_mla import training_reference


def _interpret() -> bool:
  return jax.default_backend() != "tpu"


def _make_distinct_topk(
    rng: np.random.Generator, t: int, s: int, k: int
) -> jax.Array:
  rows = np.empty((t, k), dtype=np.int32)
  for i in range(t):
    rows[i] = rng.choice(s, size=k, replace=False).astype(np.int32)
  return jnp.asarray(rows, dtype=jnp.int32)


class CostEstimateTest(absltest.TestCase):

  def test_estimate_tc_cost_enforces_3ms_floor(self):
    min_flops = fwd_kernel.estimate_tc_cost(1, us_per_seg=1.0).flops
    cost_small = fwd_kernel.estimate_tc_cost(1, us_per_seg=20.0)
    self.assertEqual(cost_small.flops, min_flops)
    self.assertEqual(
        cost_small.flops,
        int(
            fwd_kernel.MIN_TC_COST_US
            * 1e-6
            * fwd_kernel._TPU_PEAK_FLOPS_PER_SEC
        ),
    )
    self.assertEqual(cost_small.transcendentals, 0)
    self.assertEqual(cost_small.bytes_accessed, 0)

    # Above the 3 ms floor (500 * 20 us = 10 ms), scales linearly.
    cost_large = fwd_kernel.estimate_tc_cost(500, us_per_seg=20.0)
    self.assertEqual(
        cost_large.flops,
        int(10000.0 * 1e-6 * fwd_kernel._TPU_PEAK_FLOPS_PER_SEC),
    )
    self.assertGreater(cost_large.flops, min_flops)

    with self.assertRaisesRegex(ValueError, "positive"):
      fwd_kernel.estimate_tc_cost(0, us_per_seg=20.0)
    with self.assertRaisesRegex(ValueError, "positive"):
      fwd_kernel.estimate_tc_cost(8, us_per_seg=0.0)
    with self.assertRaisesRegex(ValueError, "positive"):
      fwd_kernel.estimate_tc_cost(8, us_per_seg=20.0, min_us=-1.0)

  def test_hlo_emits_cost_estimate_on_tpu(self):
    if jax.default_backend() != "tpu":
      self.skipTest("CostEstimate custom-call inspection requires TPU.")

    rng = np.random.default_rng(901)
    t, s, h, k, qb, seg = 8, 64, 8, 16, 4, 128
    q = jnp.asarray(rng.standard_normal((t, h, 320)) * 0.25, jnp.bfloat16)
    kn = jnp.asarray(rng.standard_normal((s, 256)) * 0.25, jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((s, 64)) * 0.25, jnp.bfloat16)
    do = jnp.asarray(rng.standard_normal((t, h, 256)) * 0.25, jnp.bfloat16)
    topk = _make_distinct_topk(rng, t, s, k)
    metas, _, _ = fwd_kernel.build_chunk_metas_fwd(topk, s, qb=qb, seg=seg)
    meta = metas[0]
    packed = fwd_kernel.pack_latent_padded(kn, kr)
    staged = fwd_kernel.stage_latent_rows(
        packed, meta.x_rows, meta.num_seg * seg
    )
    min_flops_str = str(fwd_kernel.estimate_tc_cost(1, us_per_seg=1.0).flops)

    fwd_ir = jax.jit(
        lambda q_, st_: fwd_kernel.fwd_staged(
            q_, st_, meta, d_nope=256, d_rope=64
        )
    ).lower(q, staged).as_text("stablehlo")
    self.assertIn(min_flops_str, fwd_ir)

    custom_cost = pl.CostEstimate(
        flops=123_456_789, transcendentals=0, bytes_accessed=0
    )
    fwd_custom_ir = jax.jit(
        lambda q_, st_: fwd_kernel.fwd_staged(
            q_, st_, meta, d_nope=256, d_rope=64, cost_estimate=custom_cost
        )
    ).lower(q, staged).as_text("stablehlo")
    self.assertIn("123456789", fwd_custom_ir)

    lse = jnp.zeros((t, h), jnp.float32)
    delta = jnp.zeros((t, h), jnp.float32)
    bwd_ir = jax.jit(
        lambda q_, st_, l_, d_, do_: vjp_kernel.bwd_staged(
            q_, st_, meta, l_, d_, do_, d_nope=256, d_rope=64, subt=1
        )
    ).lower(q, staged, lse, delta, do).as_text("stablehlo")
    self.assertIn(min_flops_str, bwd_ir)
    bwd_custom_ir = jax.jit(
        lambda q_, st_, l_, d_, do_: vjp_kernel.bwd_staged(
            q_,
            st_,
            meta,
            l_,
            d_,
            do_,
            d_nope=256,
            d_rope=64,
            subt=1,
            cost_estimate=custom_cost,
        )
    ).lower(q, staged, lse, delta, do).as_text("stablehlo")
    self.assertIn("123456789", bwd_custom_ir)

    q_blk = q.reshape(t // qb, qb * h, 320)
    lns_blk = jnp.zeros((t // qb, qb * h, 1), jnp.float32)
    kd_ir = jax.jit(
        lambda qb_, st_, ln_: vjp_kernel.kd_teacher_staged(
            qb_, st_, ln_, meta, heads=h, d_nope=256, d_rope=64
        )
    ).lower(q_blk, staged, lns_blk).as_text("stablehlo")
    self.assertIn(min_flops_str, kd_ir)
    kd_custom_ir = jax.jit(
        lambda qb_, st_, ln_: vjp_kernel.kd_teacher_staged(
            qb_,
            st_,
            ln_,
            meta,
            heads=h,
            d_nope=256,
            d_rope=64,
            cost_estimate=custom_cost,
        )
    ).lower(q_blk, staged, lns_blk).as_text("stablehlo")
    self.assertIn("123456789", kd_custom_ir)


class ForwardSlotsAndAutotuningTest(parameterized.TestCase):

  def test_fwd_rotating_gather_slots_and_inflight_gating(self):
    rng = np.random.default_rng(902)
    t, s, h, k = 16, 64, 8, 16
    q = jnp.asarray(rng.standard_normal((1, t, h, 320)) * 0.25, jnp.bfloat16)
    kn = jnp.asarray(rng.standard_normal((1, s, 256)) * 0.25, jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((1, s, 64)) * 0.25, jnp.bfloat16)
    topk = _make_distinct_topk(rng, t, s, k)[None]
    sinks = jnp.asarray(rng.standard_normal((h,)) * 0.5, jnp.float32)

    out_ref, (lse_ref, mx_ref) = (
        training_reference.sparse_mla_training_reference(
            q, kn, topk, k_rope=kr, attention_sinks=sinks
        )
    )
    out_gate, (lse_gate, mx_gate) = fwd_kernel.sparse_mla_fwd_single(
        q[0],
        kn[0],
        kr[0],
        topk[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        num_chunks=2,
        inflight=1,
        use_gather_slots=False,
        interpret=_interpret(),
    )
    out_slot, (lse_slot, mx_slot) = fwd_kernel.sparse_mla_fwd_single(
        q[0],
        kn[0],
        kr[0],
        topk[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        num_chunks=2,
        inflight=1,
        use_gather_slots=True,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(out_gate.astype(jnp.float32)),
        np.asarray(out_slot.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(lse_gate), np.asarray(lse_slot))
    np.testing.assert_array_equal(np.asarray(mx_gate), np.asarray(mx_slot))
    out_multi, (lse_multi, mx_multi) = fwd_kernel.sparse_mla_fwd_single(
        q[0],
        kn[0],
        kr[0],
        topk[0],
        attention_sinks=sinks,
        qb=4,
        seg=128,
        num_chunks=4,
        inflight=2,
        use_gather_slots=True,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(
        np.asarray(out_gate.astype(jnp.float32)),
        np.asarray(out_multi.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(lse_gate), np.asarray(lse_multi))
    np.testing.assert_array_equal(np.asarray(mx_gate), np.asarray(mx_multi))
    np.testing.assert_allclose(
        np.asarray(out_slot.astype(jnp.float32)),
        np.asarray(out_ref[0].astype(jnp.float32)),
        rtol=3e-2,
        atol=3e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse_slot), np.asarray(lse_ref[0]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(mx_slot), np.asarray(mx_ref[0]), rtol=2e-2, atol=2e-2
    )

  def test_autotuning_configs_and_arg_specs(self):
    self.assertNotEmpty(training_arg_specs.ARG_SPECS)
    fwd_op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    bwd_op = vjp_op.PallasMosaicTpuSparseMlaTrainingVjp()

    # Verify small and large _DistinctTopKInitializer paths produce distinct
    # valid indices in [0, num_keys) and support hashing/equality.
    init_small = training_arg_specs._DistinctTopKInitializer(
        (1, 8, 16), 64, sorted_rows=True
    )
    init_small_eq = training_arg_specs._DistinctTopKInitializer(
        (1, 8, 16), 64, sorted_rows=True
    )
    self.assertEqual(init_small, init_small_eq)
    self.assertEqual(hash(init_small), hash(init_small_eq))
    arr_small = init_small(np.random.default_rng(1))
    self.assertEqual(arr_small.shape, (1, 8, 16))
    for row in arr_small[0]:
      self.assertLen(set(row.tolist()), 16)
      self.assertTrue(np.all(row[:-1] < row[1:]))

    with self.assertRaisesRegex(ValueError, "num_keys"):
      training_arg_specs._DistinctTopKInitializer((1, 4, 16), num_keys=8)
    init_large = training_arg_specs._DistinctTopKInitializer(
        (1, 1024, 1024), 4096, sorted_rows=True
    )
    arr_large = init_large(np.random.default_rng(2))
    self.assertEqual(arr_large.shape, (1, 1024, 1024))
    self.assertGreaterEqual(int(arr_large.min()), 0)
    self.assertLess(int(arr_large.max()), 4096)
    self.assertTrue(np.all(arr_large[..., :-1] < arr_large[..., 1:]))
    init_large_gcd = training_arg_specs._DistinctTopKInitializer(
        (1, 1024, 1024), 5120, sorted_rows=False
    )
    arr_gcd = init_large_gcd(np.random.default_rng(3))
    self.assertEqual(arr_gcd.shape, (1, 1024, 1024))
    self.assertGreaterEqual(int(arr_gcd.min()), 0)
    self.assertLess(int(arr_gcd.max()), 5120)
    self.assertTrue(
        all(np.unique(row).size == 1024 for row in arr_gcd[0, :8])
    )

    # Validate autotuning config generation on every registered ArgSpec.
    for spec in training_arg_specs.ARG_SPECS:
      with self.subTest(spec=spec.name):
        ba_fwd = fwd_op.bind(**spec.args)
        heur_fwd = fwd_op._get_heuristics_config(ba_fwd)
        cfgs_fwd = fwd_op._get_autotuning_configs(ba_fwd)
        self.assertIn(heur_fwd, cfgs_fwd)
        self.assertNotEmpty(cfgs_fwd)
        self.assertTrue(all(c.vmem_limit_bytes is None for c in cfgs_fwd))
        if any(c.num_chunks > 2 for c in cfgs_fwd):
          self.assertEqual(
              {c.use_gather_slots for c in cfgs_fwd if c.num_chunks > 2},
              {True, False},
          )

        q_sds = spec.args["q"]
        kn_sds = spec.args["k_nope"]
        b, t, h, _ = q_sds.shape
        d_nope = kn_sds.shape[-1]
        out_sds = jax.ShapeDtypeStruct((b, t, h, d_nope), q_sds.dtype)
        res_sds = (
            jax.ShapeDtypeStruct((b, t, h), jnp.float32),
            jax.ShapeDtypeStruct((b, t, h), jnp.float32),
        )
        ba_bwd = bwd_op.bind(res_sds, out_sds, out_sds, **spec.args)
        heur_bwd = bwd_op._get_heuristics_config(ba_bwd)
        cfgs_bwd = bwd_op._get_autotuning_configs(ba_bwd)
        self.assertIn(heur_bwd, cfgs_bwd)
        self.assertNotEmpty(cfgs_bwd)
        self.assertTrue(all(c.vmem_limit_bytes is None for c in cfgs_bwd))
        if any(c.num_chunks > 2 for c in cfgs_bwd):
          self.assertEqual(
              {c.use_gather_slots for c in cfgs_bwd if c.num_chunks > 2},
              {True, False},
          )

  @parameterized.named_parameters(
      ("unified_d256", 0),
      ("split_d512", 1),
      ("nope_only_d256", 2),
  )
  def test_end_to_end_value_and_grad_on_tpu(self, spec_idx: int):
    fwd_op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    if not fwd_op.supported_on(backend.get_default_device()):
      self.skipTest("Requires TPU7x with SparseCore.")

    spec = training_arg_specs.ARG_SPECS[spec_idx]
    args = numerics.random_initialize(spec.args, seed=903 + spec_idx)
    q = args["q"]
    kn = args["k_nope"]
    kr = args["k_rope"]
    topk = args["topk_indices"]
    qr = args["q_rope"]
    sinks = args["attention_sinks"]
    sm_scale = args["sm_scale"]
    topk_is_sorted = args["topk_is_sorted"]

    def _make_loss(fn):
      def _loss(q_, kn_, kr_, qr_, sinks_):
        out = fn(
            q_,
            kn_,
            topk,
            q_rope=qr_,
            k_rope=kr_,
            attention_sinks=sinks_,
            sm_scale=sm_scale,
            topk_is_sorted=topk_is_sorted,
        )
        return jnp.sum(out.astype(jnp.float32) ** 2) * 0.5

      return _loss

    argnums = tuple(
        i for i, v in enumerate((q, kn, kr, qr, sinks)) if v is not None
    )
    val_tpu, grads_tpu = jax.jit(
        jax.value_and_grad(
            _make_loss(
                lambda *a, **kw: tokamax.ops.sparse_mla_training(
                    *a, implementation="mosaic_tpu", **kw
                )
            ),
            argnums=argnums,
        )
    )(q, kn, kr, qr, sinks)

    # Also exercise rotating gather slots (num_chunks=2, inflight=1,
    # use_gather_slots=True) end-to-end on both forward and VJP configs.
    slots_op = tpu_op.PallasMosaicTpuSparseMlaTraining(
        config=tpu_op.Config(
            qb=4, seg=128, num_chunks=2, inflight=1, use_gather_slots=True
        ),
        vjp=vjp_op.PallasMosaicTpuSparseMlaTrainingVjp(
            config=vjp_op.Config(
                qb=4,
                seg=128,
                num_chunks=2,
                subt_bwd=1,
                inflight=1,
                use_gather_slots=True,
            )
        ),
    )
    val_slots, grads_slots = jax.jit(
        jax.value_and_grad(_make_loss(slots_op), argnums=argnums)
    )(q, kn, kr, qr, sinks)

    val_xla, grads_xla = jax.jit(
        jax.value_and_grad(
            _make_loss(
                lambda *a, **kw: api.sparse_mla_training(
                    *a, implementation="xla", **kw
                )
            ),
            argnums=argnums,
        )
    )(q, kn, kr, qr, sinks)

    for val_got, grads_got in (
        (val_tpu, grads_tpu),
        (val_slots, grads_slots),
    ):
      np.testing.assert_allclose(
          np.asarray(val_got), np.asarray(val_xla), rtol=5e-2, atol=5e-2
      )
      for g_t, g_x in zip(grads_got, grads_xla, strict=True):
        np.testing.assert_allclose(
            np.asarray(g_t.astype(jnp.float32)),
            np.asarray(g_x.astype(jnp.float32)),
            rtol=6e-2,
            atol=6e-2,
        )

    # Also verify differentiable lse (return_residuals=True) end-to-end on TPU.
    lse_w = jnp.asarray(
        np.random.default_rng(910 + spec_idx).uniform(
            -4.0, 4.0, size=q.shape[:3]
        ),
        dtype=jnp.float32,
    )

    def _lse_loss(impl, q_, kn_, kr_, qr_, sinks_, stop_lse: bool = False):
      out, (lse, _) = tokamax.ops.sparse_mla_training(
          q_,
          kn_,
          topk,
          q_rope=qr_,
          k_rope=kr_,
          attention_sinks=sinks_,
          sm_scale=sm_scale,
          topk_is_sorted=topk_is_sorted,
          return_residuals=True,
          implementation=impl,
      )
      if stop_lse:
        lse = jax.lax.stop_gradient(lse)
      return jnp.sum(out.astype(jnp.float32) ** 2) * 0.5 + jnp.sum(lse * lse_w)

    lse_argnums = tuple(i + 1 for i in argnums)
    val_lse_tpu, grads_lse_tpu = jax.jit(
        jax.value_and_grad(_lse_loss, argnums=lse_argnums), static_argnums=0
    )("mosaic_tpu", q, kn, kr, qr, sinks)
    val_lse_xla, grads_lse_xla = jax.jit(
        jax.value_and_grad(_lse_loss, argnums=lse_argnums), static_argnums=0
    )("xla", q, kn, kr, qr, sinks)
    _, grads_no_lse = jax.jit(
        jax.value_and_grad(
            lambda *a: _lse_loss(*a, stop_lse=True), argnums=lse_argnums
        ),
        static_argnums=0,
    )("xla", q, kn, kr, qr, sinks)
    np.testing.assert_allclose(
        np.asarray(val_lse_tpu), np.asarray(val_lse_xla), rtol=5e-2, atol=5e-2
    )
    for g_t, g_x, g_no in zip(
        grads_lse_tpu, grads_lse_xla, grads_no_lse, strict=True
    ):
      self.assertGreater(
          float(
              jnp.max(
                  jnp.abs(g_x.astype(jnp.float32) - g_no.astype(jnp.float32))
              )
          ),
          0.1,
      )
      np.testing.assert_allclose(
          np.asarray(g_t.astype(jnp.float32)),
          np.asarray(g_x.astype(jnp.float32)),
          rtol=6e-2,
          atol=6e-2,
      )

  def test_jax_export_roundtrip_on_tpu(self):
    fwd_op = tpu_op.PallasMosaicTpuSparseMlaTraining()
    if not fwd_op.supported_on(backend.get_default_device()):
      self.skipTest("Requires TPU7x with SparseCore.")

    # Verify jax.export round-trip on the unified smoke spec.
    args0 = numerics.random_initialize(
        training_arg_specs.ARG_SPECS[0].args, seed=904
    )

    def _export_fn(q_, kn_, kr_, idx_, sinks_):
      out = tokamax.ops.sparse_mla_training(
          q_,
          kn_,
          idx_,
          k_rope=kr_,
          attention_sinks=sinks_,
          sm_scale=args0["sm_scale"],
          topk_is_sorted=args0["topk_is_sorted"],
          implementation="mosaic_tpu",
      )
      return jnp.sum(out.astype(jnp.float32))

    f_grad = jax.jit(jax.grad(_export_fn, argnums=(0, 1, 2, 4)))
    exp = export.export(
        f_grad, disabled_checks=tokamax.DISABLE_JAX_EXPORT_CHECKS
    )(
        jax.ShapeDtypeStruct(args0["q"].shape, args0["q"].dtype),
        jax.ShapeDtypeStruct(args0["k_nope"].shape, args0["k_nope"].dtype),
        jax.ShapeDtypeStruct(args0["k_rope"].shape, args0["k_rope"].dtype),
        jax.ShapeDtypeStruct(
            args0["topk_indices"].shape, args0["topk_indices"].dtype
        ),
        jax.ShapeDtypeStruct(
            args0["attention_sinks"].shape, args0["attention_sinks"].dtype
        ),
    )
    rt_fn = export.deserialize(exp.serialize())
    g_direct = f_grad(
        args0["q"],
        args0["k_nope"],
        args0["k_rope"],
        args0["topk_indices"],
        args0["attention_sinks"],
    )
    g_rt = jax.jit(rt_fn.call)(
        args0["q"],
        args0["k_nope"],
        args0["k_rope"],
        args0["topk_indices"],
        args0["attention_sinks"],
    )
    for g1, g2 in zip(g_direct, g_rt, strict=True):
      np.testing.assert_allclose(
          np.asarray(g1.astype(jnp.float32)),
          np.asarray(g2.astype(jnp.float32)),
          rtol=1e-4,
          atol=1e-4,
      )


if __name__ == "__main__":
  absltest.main()
