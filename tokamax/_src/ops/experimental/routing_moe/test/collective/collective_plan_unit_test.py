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
"""CPU unit tests for collective spec, plan, and config."""

from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.collective import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.collective.sc import config as sc_config_lib
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.test.collective import collective_test_lib

jax.config.parse_flags_with_absl()

_Chip = pltpu.ChipVersion
_Mode = plan_lib.InputCollectiveMode


def _chip(version: _Chip) -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(version)


def _make_spec(
    *,
    batch_size: int = 256,
    col_size: int = 4096,
    ep_axis: tuple[str, ...] = ("ep",),
    tp_axis: tuple[str, ...] = (),
    ep_axis_sizes: tuple[int, ...] = (8,),
    tp_axis_sizes: tuple[int, ...] = (),
    topk: int = 2,
    num_local_experts: int | None = 16,
) -> spec_lib.InputCollectiveSpec:
  return spec_lib.InputCollectiveSpec(
      x=collective_test_lib.make_local_spec(batch_size, col_size),
      topk=topk,
      num_local_experts=num_local_experts,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      ep_axis_sizes=ep_axis_sizes,
      tp_axis_sizes=tp_axis_sizes,
  )


def _resolve(
    spec: spec_lib.InputCollectiveSpec | None = None,
    *,
    mode: _Mode | None = None,
    chip: _Chip | None = None,
    num_phases: int | None = None,
    vmem_usage_fraction: float | None = None,
) -> plan_lib.ResolvedInputCollectivePlan:
  user_plan = None
  if any(v is not None for v in (mode, num_phases, vmem_usage_fraction)):
    user_plan = plan_lib.InputCollectivePlan(
        mode=mode,
        num_phases=num_phases,
        vmem_usage_fraction=vmem_usage_fraction,
    )
  return plan_lib.ResolvedInputCollectivePlan.create(
      user_plan,
      spec=_make_spec() if spec is None else spec,
      tpu_info=None if chip is None else _chip(chip),
  )


def _cfg(
    spec: spec_lib.InputCollectiveSpec,
    *,
    mode: _Mode,
    chip: _Chip,
    num_phases: int | None = None,
    vmem_usage_fraction: float | None = None,
) -> config_lib.InputCollectiveConfig:
  resolved = _resolve(
      spec,
      mode=mode,
      chip=chip,
      num_phases=num_phases,
      vmem_usage_fraction=vmem_usage_fraction,
  )
  return config_lib.InputCollectiveConfig.create(
      spec=spec, plan=resolved, tpu_info=_chip(chip)
  )


def _a2a_cfg(
    spec: spec_lib.InputCollectiveSpec,
    *,
    mode: _Mode,
    chip: _Chip,
    num_phases: int | None = None,
    vmem_usage_fraction: float | None = None,
) -> config_lib.All2AllConfig:
  base = _cfg(
      spec,
      mode=mode,
      chip=chip,
      num_phases=num_phases,
      vmem_usage_fraction=vmem_usage_fraction,
  )
  match base.plan.mode:
    case _Mode.SC_ALL2ALL:
      return sc_config_lib.ScAll2AllConfig.create(base).all2all
    case _:
      raise ValueError(f"Expected all-to-all mode, got {base.plan.mode}.")


class CollectivePlanUnitTest(parameterized.TestCase):

  def _skip_unless_all2all_supported(self):
    # TODO: Remove once minimum JAX >= 0.12.1.
    if jax.__version_info__ < (0, 12, 1):
      self.skipTest(f"ALL2ALL requires JAX >= 0.12.1 (got {jax.__version__}).")

  def test_spec_validates_axis_sizes(self):
    spec = _make_spec(
        ep_axis=("e0", "e1"),
        ep_axis_sizes=(4, 2),
        tp_axis=("tp",),
        tp_axis_sizes=(2,),
    )
    self.assertEqual(spec.ep_size, 8)
    self.assertEqual(spec.tp_size, 2)
    self.assertEqual(spec.reduction_axis, ("e0", "e1", "tp"))
    self.assertEqual(spec.reduction_axis_sizes, (4, 2, 2))
    self.assertEqual(spec.num_reduction_shards, 16)

    with self.assertRaisesRegex(ValueError, "ep_axis_sizes .* must match"):
      _make_spec(ep_axis=("e0", "e1"), ep_axis_sizes=(8,))
    with self.assertRaisesRegex(ValueError, "tp_axis_sizes .* must be pos"):
      _make_spec(tp_axis=("tp",), tp_axis_sizes=(0,))

  def test_spec_and_all2all_validate_row_size(self):
    with self.assertRaisesRegex(ValueError, "x.row_size .* must be non-neg"):
      _make_spec(batch_size=-1)
    zero_spec = _make_spec(batch_size=0)
    self.assertEqual(zero_spec.batch_size, 0)
    self.assertEqual(zero_spec.out_spec.row_size, 0)
    self._skip_unless_all2all_supported()
    with self.assertRaisesRegex(ValueError, "batch_size .* must be positive"):
      _a2a_cfg(zero_spec, mode=_Mode.SC_ALL2ALL, chip=_Chip.TPU_7X)

  @parameterized.named_parameters(
      ("no_chip", None, dict(ep_axis_sizes=(8,), topk=1)),
      ("v5e", _Chip.TPU_V5E, dict(ep_axis_sizes=(8,), topk=1)),
      ("tpu7x_sparse", _Chip.TPU_7X, dict(ep_axis_sizes=(64,), topk=1)),
      ("tpu8i", _Chip.TPU_8I, dict(ep_axis_sizes=(8,), topk=1)),
  )
  def test_default_mode_is_all_gather(
      self, chip: _Chip | None, spec_kwargs: dict[str, Any]
  ):
    resolved = _resolve(_make_spec(**spec_kwargs), chip=chip)
    self.assertEqual(resolved.mode, _Mode.XLA_ALL_GATHER)

  @parameterized.named_parameters(
      ("tpu_7x_sc", _Chip.TPU_7X, _Mode.SC_ALL2ALL),
      ("tpu_8t_sc", _Chip.TPU_8T, _Mode.SC_ALL2ALL),
  )
  def test_auto_all2all_selects_hardware_backend(
      self, chip: _Chip, expected: _Mode
  ):
    self._skip_unless_all2all_supported()
    self.assertEqual(_resolve(mode=_Mode.ALL2ALL, chip=chip).mode, expected)

  @parameterized.named_parameters(
      (
          "auto_missing_tpu_info",
          _Mode.ALL2ALL,
          None,
          dict(topk=1),
          "requires target tpu_info",
      ),
      (
          "auto_v5e",
          _Mode.ALL2ALL,
          _Chip.TPU_V5E,
          dict(topk=1),
          "requires SparseCore",
      ),
      (
          "auto_tpu8i",
          _Mode.ALL2ALL,
          _Chip.TPU_8I,
          dict(topk=1),
          "requires SparseCore",
      ),
      (
          "v5e_no_sc",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_V5E,
          dict(topk=1),
          "requires SparseCore",
      ),
      (
          "tpu8i_no_sc",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_8I,
          dict(topk=1),
          "requires SparseCore",
      ),
      (
          "hybrid_tp",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_7X,
          dict(ep_axis_sizes=(4,), tp_axis=("tp",), tp_axis_sizes=(2,), topk=1),
          "hybrid TP",
      ),
      (
          "multi_ep_axis",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_7X,
          dict(ep_axis=("e0", "e1"), ep_axis_sizes=(4, 2), topk=1),
          "multi-axis EP is not implemented",
      ),
      (
          "single_ep_shard",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_7X,
          dict(ep_axis_sizes=(1,), topk=1),
          "ep_size > 1",
      ),
      (
          "missing_num_local_experts",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_7X,
          dict(num_local_experts=None),
          "num_local_experts",
      ),
  )
  def test_explicit_all2all_fails_fast_when_unsupported(
      self,
      mode: _Mode,
      chip: _Chip | None,
      spec_kwargs: dict[str, Any],
      error_regex: str,
  ):
    with self.assertRaisesRegex(NotImplementedError, error_regex):
      _resolve(_make_spec(**spec_kwargs), mode=mode, chip=chip)

  def test_explicit_all2all_rejects_multicore_tensorcore(self):
    tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
        _Chip.TPU_V5P, num_cores=2
    )
    with self.assertRaisesRegex(
        NotImplementedError, "multi-core TensorCore is not implemented"
    ):
      plan_lib.ResolvedInputCollectivePlan.create(
          plan_lib.InputCollectivePlan(mode=_Mode.ALL2ALL),
          spec=_make_spec(),
          tpu_info=tpu_info,
      )

  def test_cae_all2all_raises_not_implemented(self):
    with self.assertRaisesRegex(NotImplementedError, "CAE_ALL2ALL"):
      _resolve(mode=_Mode.CAE_ALL2ALL, chip=_Chip.TPU_8I)

  @parameterized.parameters(_Mode.ALL2ALL, _Mode.SC_ALL2ALL)
  def test_explicit_all2all_rejects_old_jax(self, mode: _Mode):
    with (
        mock.patch.object(jax, "__version_info__", (0, 12, 0)),
        mock.patch.object(jax, "__version__", "0.12.0"),
    ):
      with self.assertRaisesRegex(NotImplementedError, r"JAX >= 0\.12\.1"):
        _resolve(mode=mode, chip=_Chip.TPU_7X)
      self.assertEqual(_resolve(chip=_Chip.TPU_7X).mode, _Mode.XLA_ALL_GATHER)

  @parameterized.named_parameters(
      ("tpu_7x_sc", _Mode.SC_ALL2ALL, _Chip.TPU_7X, 2, "sc_all2all_"),
      ("tpu_8t_sc", _Mode.SC_ALL2ALL, _Chip.TPU_8T, 2, "sc_all2all_"),
  )
  def test_config_sender_counts_and_names(
      self, mode: _Mode, chip: _Chip, expected_senders: int, prefix: str
  ):
    self._skip_unless_all2all_supported()
    base = _cfg(_make_spec(ep_axis_sizes=(4,)), mode=mode, chip=chip)
    sc_cfg = sc_config_lib.ScAll2AllConfig.create(base)
    a2a = sc_cfg.all2all
    self.assertEqual(a2a.num_senders_per_chip, expected_senders)
    self.assertEqual(
        a2a.tile.num_vec_subcores, sc_cfg.num_cores * sc_cfg.num_subcores
    )
    self.assertNotEqual(base.all2all_collective_id, base.tc_collective_id)
    self.assertIn("xprof_metadata", base.kernel_metadata)
    self.assertIn("xprof_metadata", a2a.kernel_metadata)
    self.assertStartsWith(a2a.kernel_name, prefix)

  def test_config_smem_overflow_fails_fast(self):
    self._skip_unless_all2all_supported()
    # 1024-word budget = 1024 EP shards max for SC.
    _a2a_cfg(
        _make_spec(ep_axis_sizes=(1024,), topk=8),
        mode=_Mode.SC_ALL2ALL,
        chip=_Chip.TPU_7X,
    )
    with self.assertRaisesRegex(ValueError, "SMEM allocation"):
      _a2a_cfg(
          _make_spec(ep_axis_sizes=(1025,), topk=8),
          mode=_Mode.SC_ALL2ALL,
          chip=_Chip.TPU_7X,
      )

  @parameterized.named_parameters(
      ("tpu_7x_default", _Mode.SC_ALL2ALL, _Chip.TPU_7X, None, 0.75, 96 * 1024),
      (
          "tpu_v6e_default",
          _Mode.SC_ALL2ALL,
          _Chip.TPU_V6E,
          None,
          0.75,
          48 * 1024,
      ),
      ("tpu_8t_default", _Mode.SC_ALL2ALL, _Chip.TPU_8T, None, 0.75, 48 * 1024),
      ("tpu_7x_half", _Mode.SC_ALL2ALL, _Chip.TPU_7X, 0.5, 0.5, 64 * 1024),
  )
  def test_vmem_budget_and_fraction_defaults(
      self,
      mode: _Mode,
      chip: _Chip,
      fraction: float | None,
      expected_fraction: float,
      expected_words: int,
  ):
    self._skip_unless_all2all_supported()
    spec = _make_spec(topk=8, num_local_experts=8)
    resolved = _resolve(
        spec, mode=mode, chip=chip, vmem_usage_fraction=fraction
    )
    self.assertEqual(resolved.vmem_usage_fraction, expected_fraction)
    tpu = _chip(chip)
    base = config_lib.InputCollectiveConfig.create(
        spec=spec, plan=resolved, tpu_info=tpu
    )
    assert tpu.sparse_core is not None
    self.assertEqual(
        base.vmem_budget_words(tpu.sparse_core.vmem_capacity_bytes),
        expected_words,
    )

  def test_all_gather_vmem_fraction_defaults_to_none(self):
    resolved = _resolve(mode=_Mode.XLA_ALL_GATHER, chip=_Chip.TPU_7X)
    self.assertIsNone(resolved.vmem_usage_fraction)

  @parameterized.named_parameters(
      ("zero", _Mode.SC_ALL2ALL, 0.0, "must be in"),
      ("negative", _Mode.SC_ALL2ALL, -0.1, "must be in"),
      ("above_one", _Mode.SC_ALL2ALL, 1.5, "must be in"),
      ("nan", _Mode.SC_ALL2ALL, float("nan"), "must be in"),
      (
          "all_gather_mode",
          _Mode.XLA_ALL_GATHER,
          0.5,
          "requires SC_ALL2ALL or CAE",
      ),
  )
  def test_vmem_usage_fraction_rejects_invalid_values(
      self, mode: _Mode, fraction: float, error_regex: str
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      _resolve(mode=mode, chip=_Chip.TPU_7X, vmem_usage_fraction=fraction)

  def test_resolved_plan_rejects_missing_vmem_fraction(self):
    with self.assertRaisesRegex(ValueError, "must be set"):
      plan_lib.ResolvedInputCollectivePlan(
          mode=_Mode.SC_ALL2ALL, num_phases=None, vmem_usage_fraction=None
      )

  @parameterized.named_parameters(
      ("tpu_v6e", _Chip.TPU_V6E),
      ("tpu_8t", _Chip.TPU_8T),
  )
  def test_small_sram_chip_tiles_within_smem_budget(self, chip: _Chip):
    self._skip_unless_all2all_supported()
    spec = _make_spec(
        batch_size=16384, col_size=128, topk=8, num_local_experts=8
    )
    base = _cfg(spec, mode=_Mode.SC_ALL2ALL, chip=chip, num_phases=8)
    sc_cfg = sc_config_lib.ScAll2AllConfig.create(base)
    self.assertLessEqual(sc_cfg.handoff_work_elems, 4096)

  def test_phased_plan_and_config_validation(self):
    self._skip_unless_all2all_supported()
    spec = _make_spec(ep_axis_sizes=(4,), num_local_experts=8)
    base = _cfg(spec, mode=_Mode.SC_ALL2ALL, chip=_Chip.TPU_7X, num_phases=2)
    a2a = sc_config_lib.ScAll2AllConfig.create(base).all2all
    self.assertEqual(base.plan.num_phases, 2)
    self.assertTrue(a2a.return_phased_sync)
    self.assertEqual(a2a.sync_spec.num_phases, 2)
    self.assertEqual(a2a.sync_spec.experts_per_phase, 4)
    self.assertEqual(a2a.sync_spec.num_senders, 4 * a2a.num_senders_per_chip)
    self.assertIn("_p2", a2a.kernel_name)

  @parameterized.named_parameters(
      ("zero", _Mode.SC_ALL2ALL, 0, "num_phases .* must be positive"),
      ("exceeds_experts", _Mode.SC_ALL2ALL, 9, "must not exceed"),
      (
          "all_gather_mode",
          _Mode.XLA_ALL_GATHER,
          2,
          "requires SC_ALL2ALL or CAE",
      ),
  )
  def test_invalid_num_phases_raises(
      self, mode: _Mode, num_phases: int, error_regex: str
  ):
    spec = _make_spec(ep_axis_sizes=(4,), num_local_experts=8)
    with self.assertRaisesRegex(ValueError, error_regex):
      _resolve(spec, mode=mode, chip=_Chip.TPU_7X, num_phases=num_phases)

  @parameterized.named_parameters(
      ("small_single_tile", 64, False),
      ("96k_tiled", 98304, True),
      ("128k_tiled", 131072, True),
      ("1m_tiled", 1048576, True),
  )
  def test_sc_plan_layout_scales_within_smem_budget(
      self, batch_size: int, expect_multi_tile: bool
  ):
    self._skip_unless_all2all_supported()
    spec = _make_spec(
        batch_size=batch_size,
        col_size=128,
        ep_axis_sizes=(4,),
        topk=4,
        num_local_experts=8,
    )
    base = _cfg(spec, mode=_Mode.SC_ALL2ALL, chip=_Chip.TPU_7X, num_phases=8)
    sc_cfg = sc_config_lib.ScAll2AllConfig.create(base)
    tile = sc_cfg.all2all.tile
    self.assertLessEqual(sc_cfg.handoff_work_elems, 4096)
    self.assertLessEqual(sc_cfg.handoff_counts_elems, 1024)
    if expect_multi_tile:
      sc = base.tpu_info.sparse_core
      assert sc is not None
      self.assertGreater(tile.tiles_per_vec_subcore, 1)
      self.assertLessEqual(tile.rows_per_tile, 65536)
      self.assertLessEqual(
          tile.routing_elems_per_tile + tile.padded_work_size + tile.vec_lanes,
          base.vmem_budget_words(sc.vmem_capacity_bytes),
      )
    else:
      self.assertEqual(tile.tiles_per_vec_subcore, 1)

  @parameterized.parameters(64, 2048, 32768)
  def test_sc_plan_layout_bounds_work_smem_for_large_topk(
      self, batch_size: int
  ):
    self._skip_unless_all2all_supported()
    # topk=16, ep=16 cannot fit a full 16-row VREG in 256 words per vector
    # subcore, so rows_per_tile drops below vec_lanes while keeping
    # SMEM in budget.
    spec = _make_spec(
        batch_size=batch_size,
        col_size=128,
        ep_axis_sizes=(16,),
        topk=16,
        num_local_experts=8,
    )
    sc_cfg = sc_config_lib.ScAll2AllConfig.create(
        _cfg(spec, mode=_Mode.SC_ALL2ALL, chip=_Chip.TPU_7X, num_phases=8)
    )
    self.assertLessEqual(sc_cfg.all2all.tile.rows_per_tile, 15)
    self.assertEqual(sc_cfg.all2all.tile.vregs_per_tile, 1)
    self.assertLessEqual(sc_cfg.handoff_work_elems, 4096)

  def test_resolved_plan_rejects_unresolved_all2all_mode(self):
    unresolved_mode: Any = _Mode.ALL2ALL
    with self.assertRaisesRegex(ValueError, "concrete mode"):
      plan_lib.ResolvedInputCollectivePlan(
          mode=unresolved_mode, num_phases=None, vmem_usage_fraction=0.75
      )


if __name__ == "__main__":
  absltest.main()
