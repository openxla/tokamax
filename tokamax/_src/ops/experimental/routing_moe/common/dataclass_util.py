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
"""Decorators enforcing invariants on unresolved and companion dataclasses."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any


def require_positive(value: int | float | None, name: str) -> None:
  """Raises `ValueError` if `value` is set and not positive."""
  if value is not None and value <= 0:
    raise ValueError(f"{name} must be positive, got {value}.")


def require_none_default[T: type[Any]](cls: T) -> T:
  """Verifies that every field of a dataclass defaults to None."""
  for f in dataclasses.fields(cls):
    if f.default is not None or f.default_factory is not dataclasses.MISSING:
      raise ValueError(
          f"{cls.__name__}.{f.name} must default to None so unset fields can"
          " be distinguished from explicit user overrides."
      )
  return cls


def require_no_default[T: type[Any]](cls: T) -> T:
  """Verifies that no field of a dataclass has a default value."""
  for f in dataclasses.fields(cls):
    if (
        f.default is not dataclasses.MISSING
        or f.default_factory is not dataclasses.MISSING
    ):
      raise ValueError(
          f"{cls.__name__}.{f.name} must not have a default value so every"
          " field is populated explicitly."
      )
  return cls


def resolves_from[T: type[Any]](
    unresolved_cls: type[Any],
    *,
    dropped: Sequence[str] = (),
) -> Callable[[T], T]:
  """Verifies that a resolved dataclass mirrors `unresolved_cls` in order.

  Args:
    unresolved_cls: Unresolved dataclass whose unset fields default to `None`.
    dropped: Trailing field names on `unresolved_cls` omitted once resolved.

  Returns:
    Class decorator enforcing default, membership, and field-order invariants.

  Raises:
    ValueError: If defaults, `dropped` placement, or field order are invalid.
  """
  require_none_default(unresolved_cls)
  unresolved_names = tuple(f.name for f in dataclasses.fields(unresolved_cls))
  dropped_names = tuple(dropped)

  unknown = [name for name in dropped_names if name not in unresolved_names]
  if unknown:
    raise ValueError(
        f"Unknown dropped fields {unknown} not on {unresolved_cls.__name__}."
    )
  if dropped_names and unresolved_names[-len(dropped_names) :] != dropped_names:
    raise ValueError(
        f"Dropped fields {dropped_names} must appear at the end of"
        f" {unresolved_cls.__name__}, got {unresolved_names}."
    )
  expected_names = unresolved_names[
      : len(unresolved_names) - len(dropped_names)
  ]

  def decorator(resolved_cls: T) -> T:
    require_no_default(resolved_cls)
    resolved_names = tuple(f.name for f in dataclasses.fields(resolved_cls))
    if resolved_names != expected_names:
      raise ValueError(
          f"{resolved_cls.__name__} fields {resolved_names} must match"
          f" {unresolved_cls.__name__} fields {expected_names} in exact order."
      )
    return resolved_cls

  return decorator


def defaults_for[T: type[Any]](
    unresolved_cls: type[Any],
    *,
    heuristic: Sequence[str] = (),
    internal: Sequence[str] = (),
) -> Callable[[T], T]:
  """Verifies that a defaults dataclass aligns with `unresolved_cls` in order.

  Args:
    unresolved_cls: Unresolved dataclass whose unset fields default to `None`.
    heuristic: Field names on `unresolved_cls` resolved by heuristic instead of
      having a static or hardware-only default, listed in `unresolved_cls` field
      order.
    internal: Trailing field names on the defaults dataclass that hold planner
      baselines not exposed on `unresolved_cls`.

  Returns:
    Class decorator enforcing default, partition, and field-order invariants.

  Raises:
    ValueError: If defaults, `heuristic`/`internal` entries, or field order are
      invalid.
  """
  require_none_default(unresolved_cls)
  unresolved_names = tuple(f.name for f in dataclasses.fields(unresolved_cls))
  heuristic_names = tuple(heuristic)
  internal_names = tuple(internal)

  unknown = [name for name in heuristic_names if name not in unresolved_names]
  if unknown:
    raise ValueError(
        f"Unknown heuristic fields {unknown} not on {unresolved_cls.__name__}."
    )
  heuristic_set = set(heuristic_names)
  if len(heuristic_set) != len(heuristic_names):
    raise ValueError(
        f"Duplicate heuristic fields {heuristic_names} for"
        f" {unresolved_cls.__name__}."
    )
  expected_heuristic = tuple(
      name for name in unresolved_names if name in heuristic_set
  )
  if heuristic_names != expected_heuristic:
    raise ValueError(
        f"Heuristic fields {heuristic_names} must match"
        f" {unresolved_cls.__name__} field order {expected_heuristic}."
    )
  if len(set(internal_names)) != len(internal_names):
    raise ValueError(
        f"Duplicate internal fields {internal_names} for"
        f" {unresolved_cls.__name__}."
    )
  overlapping_internal = [
      name for name in internal_names if name in unresolved_names
  ]
  if overlapping_internal:
    raise ValueError(
        f"Internal fields {overlapping_internal} must not exist on"
        f" {unresolved_cls.__name__}."
    )
  expected_plan_names = tuple(
      name for name in unresolved_names if name not in heuristic_set
  )

  def decorator(defaults_cls: T) -> T:
    require_no_default(defaults_cls)
    defaults_names = tuple(f.name for f in dataclasses.fields(defaults_cls))
    if (
        internal_names
        and defaults_names[-len(internal_names) :] != internal_names
    ):
      raise ValueError(
          f"Internal fields {internal_names} must appear at the end of"
          f" {defaults_cls.__name__}, got {defaults_names}."
      )
    non_internal_names = defaults_names[
        : len(defaults_names) - len(internal_names)
    ]
    if non_internal_names != expected_plan_names:
      raise ValueError(
          f"{defaults_cls.__name__} fields {non_internal_names} must match"
          f" {unresolved_cls.__name__} non-heuristic fields"
          f" {expected_plan_names} in exact order."
      )
    return defaults_cls

  return decorator
