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
"""Unit tests for dataclass_util."""

import dataclasses

from absl.testing import absltest
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util


class DataclassUtilTest(absltest.TestCase):

  def test_require_none_default_rejects_missing_or_non_none_default(self):
    with self.assertRaisesRegex(ValueError, "must default to None"):

      @dataclass_util.require_none_default
      @dataclasses.dataclass(frozen=True, kw_only=True)
      class _BadUnresolved:  # pylint: disable=unused-variable
        x: int

  def test_require_no_default_rejects_inherited_default(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Base:
      x: int | None = None

    with self.assertRaisesRegex(ValueError, "must not have a default value"):

      @dataclass_util.require_no_default
      @dataclasses.dataclass(frozen=True, kw_only=True)
      class _BadResolved(_Base):  # pylint: disable=unused-variable
        x: int

  def test_resolves_from_accepts_matching_order_and_trailing_dropped(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      a: int | None = None
      b: str | None = None
      hint: float | None = None

    @dataclass_util.resolves_from(_Unresolved, dropped=("hint",))
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Resolved:
      a: int
      b: str

    self.assertEqual(_Resolved(a=1, b="ok"), _Resolved(a=1, b="ok"))

  def test_resolves_from_rejects_reordered_or_mismatched_fields(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      a: int | None = None
      b: str | None = None

    with self.assertRaisesRegex(ValueError, "must match _Unresolved fields"):

      @dataclass_util.resolves_from(_Unresolved)
      @dataclasses.dataclass(frozen=True, kw_only=True)
      class _Reordered:  # pylint: disable=unused-variable
        b: str
        a: int

    with self.assertRaisesRegex(ValueError, "must match _Unresolved fields"):

      @dataclass_util.resolves_from(_Unresolved)
      @dataclasses.dataclass(frozen=True, kw_only=True)
      class _MissingField:  # pylint: disable=unused-variable
        a: int

  def test_resolves_from_rejects_unknown_or_non_trailing_dropped(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      hint: float | None = None
      a: int | None = None

    with self.assertRaisesRegex(ValueError, "Unknown dropped fields"):
      dataclass_util.resolves_from(_Unresolved, dropped=("nonexistent",))

    with self.assertRaisesRegex(ValueError, "must appear at the end"):
      dataclass_util.resolves_from(_Unresolved, dropped=("hint",))

  def test_resolves_from_enforces_default_invariants_on_both_classes(self):
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _BadUnresolved:
      a: int = 1

    with self.assertRaisesRegex(ValueError, "must default to None"):
      dataclass_util.resolves_from(_BadUnresolved)

    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _GoodUnresolved:
      a: int | None = None

    with self.assertRaisesRegex(ValueError, "must not have a default value"):

      @dataclass_util.resolves_from(_GoodUnresolved)
      @dataclasses.dataclass(frozen=True, kw_only=True)
      class _BadResolved:  # pylint: disable=unused-variable
        a: int = 1

  def test_defaults_for_accepts_partition_in_order(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      tile_m: int | None = None
      acc_dtype: str | None = None
      tile_n: int | None = None
      max_tile_m: int | None = None

    @dataclass_util.defaults_for(_Unresolved, heuristic=("tile_m", "tile_n"))
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Defaults:
      acc_dtype: str
      max_tile_m: int

    self.assertEqual(
        _Defaults(acc_dtype="bf16", max_tile_m=256),
        _Defaults(acc_dtype="bf16", max_tile_m=256),
    )

  def test_defaults_for_rejects_mismatched_or_reordered_fields(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      a: int | None = None
      b: str | None = None
      c: float | None = None

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Reordered:
      c: float
      a: int

    with self.assertRaisesRegex(ValueError, "non-heuristic fields"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("b",))(_Reordered)

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _MissingField:
      a: int

    with self.assertRaisesRegex(ValueError, "non-heuristic fields"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("b",))(_MissingField)

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _OverlappingField:
      a: int
      b: str
      c: float

    with self.assertRaisesRegex(ValueError, "non-heuristic fields"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("b",))(
          _OverlappingField
      )

  def test_defaults_for_rejects_invalid_heuristic_entries(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      a: int | None = None
      b: str | None = None

    with self.assertRaisesRegex(ValueError, "Unknown heuristic fields"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("nonexistent",))

    with self.assertRaisesRegex(ValueError, "Duplicate heuristic fields"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("a", "a"))

    with self.assertRaisesRegex(ValueError, "must match _Unresolved field"):
      dataclass_util.defaults_for(_Unresolved, heuristic=("b", "a"))

  def test_defaults_for_enforces_default_invariants_on_both_classes(self):
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _BadUnresolved:
      a: int = 1

    with self.assertRaisesRegex(ValueError, "must default to None"):
      dataclass_util.defaults_for(_BadUnresolved)

    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _GoodUnresolved:
      a: int | None = None

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _BadDefaults:
      a: int = 1

    with self.assertRaisesRegex(ValueError, "must not have a default value"):
      dataclass_util.defaults_for(_GoodUnresolved)(_BadDefaults)

  def test_defaults_for_accepts_trailing_internal_fields(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      tile_m: int | None = None
      acc_dtype: str | None = None

    @dataclass_util.defaults_for(
        _Unresolved,
        heuristic=("tile_m",),
        internal=("base_num_buffers",),
    )
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Defaults:
      acc_dtype: str
      base_num_buffers: int

    self.assertEqual(
        _Defaults(acc_dtype="bf16", base_num_buffers=2),
        _Defaults(acc_dtype="bf16", base_num_buffers=2),
    )

  def test_defaults_for_rejects_invalid_internal_fields(self):
    @dataclass_util.require_none_default
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _Unresolved:
      a: int | None = None
      b: str | None = None

    with self.assertRaisesRegex(ValueError, "Duplicate internal fields"):
      dataclass_util.defaults_for(_Unresolved, internal=("x", "x"))

    with self.assertRaisesRegex(ValueError, "must not exist on _Unresolved"):
      dataclass_util.defaults_for(_Unresolved, internal=("a",))

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _NonTrailingInternal:
      x: int
      a: int

    with self.assertRaisesRegex(ValueError, "must appear at the end"):
      dataclass_util.defaults_for(
          _Unresolved, heuristic=("b",), internal=("x",)
      )(_NonTrailingInternal)

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _MissingInternal:
      a: int

    with self.assertRaisesRegex(ValueError, "must appear at the end"):
      dataclass_util.defaults_for(
          _Unresolved, heuristic=("b",), internal=("x",)
      )(_MissingInternal)

  def test_require_positive(self):
    dataclass_util.require_positive(None, "x")
    dataclass_util.require_positive(1, "x")
    dataclass_util.require_positive(0.5, "x")
    for bad in (0, -1, 0.0, -0.1):
      with self.assertRaisesRegex(ValueError, "x must be positive"):
        dataclass_util.require_positive(bad, "x")


if __name__ == "__main__":
  absltest.main()
