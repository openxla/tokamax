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
"""Cold-path static configurations for small Pallas ICI output collectives."""

import dataclasses
import enum
import math
import typing
from typing import Literal, Self

from jax.experimental import pallas as pl
from tokamax._src.ops.experimental.routing_moe.collective.small_output import plan as small_plan


class AllReduceForm(enum.StrEnum):
  """Supported small Pallas ICI all-reduce kernel algorithms."""

  ONESHOT_XOR = "oneshot_xor"
  HIER_HALVES = "hier_halves"
  TWOSHOT = "twoshot"
  HIER_2STAGE = "hier_2stage"


class CollectiveForm(enum.StrEnum):
  """Supported small Pallas ICI reduce-scatter and all-gather algorithms."""

  FLAT = "flat"
  HIER = "hier"


def _dispatch_all_reduce_n8_dual_core(
    hidden: int, block_bytes: int, policy: small_plan.SmallCollectivePolicy
) -> AllReduceForm:
  """Selects the all-reduce form for 8 dual-core TPU shards."""
  if block_bytes <= policy.ar_oneshot_max_bytes_n8:
    return AllReduceForm.ONESHOT_XOR
  if (
      block_bytes <= policy.ar_hier_halves_max_bytes_n8
      and hidden % (2 * policy.lanes) == 0
  ):
    return AllReduceForm.HIER_HALVES
  if hidden % (8 * policy.lanes) == 0:
    return AllReduceForm.HIER_2STAGE
  if hidden % (2 * policy.lanes) == 0:
    return AllReduceForm.HIER_HALVES
  return AllReduceForm.ONESHOT_XOR


def dispatch_all_reduce_form(
    rows: int,
    hidden: int,
    itemsize: int,
    num_cores: int,
    *,
    dual_core_chips: bool = True,
) -> str:
  """Selects the lowest-latency all-reduce algorithm for `(rows, hidden)`."""
  policy = small_plan.SmallCollectivePolicy()
  padded_rows = pl.cdiv(rows, policy.sublanes) * policy.sublanes
  block_bytes = padded_rows * hidden * itemsize
  if num_cores == 2:
    return AllReduceForm.ONESHOT_XOR
  if num_cores == 8 and dual_core_chips:
    return _dispatch_all_reduce_n8_dual_core(hidden, block_bytes, policy)
  oneshot_max = (
      policy.ar_oneshot_max_bytes_n4
      if num_cores == 4
      else policy.ar_oneshot_max_bytes_n8
  )
  if block_bytes <= oneshot_max:
    return AllReduceForm.ONESHOT_XOR
  return (
      AllReduceForm.TWOSHOT
      if hidden % (num_cores * policy.lanes) == 0
      else AllReduceForm.ONESHOT_XOR
  )


def _parse_all_reduce_form(raw_form: str) -> AllReduceForm:
  valid = {member.value: member for member in AllReduceForm}
  if raw_form not in valid:
    raise ValueError(f"Unknown all-reduce form {raw_form!r}.")
  return valid[raw_form]


def _validate_all_reduce_form(
    form: AllReduceForm,
    *,
    num_cores: int,
    hidden: int,
    policy: small_plan.SmallCollectivePolicy,
) -> None:
  match form:
    case AllReduceForm.ONESHOT_XOR:
      if num_cores & (num_cores - 1):
        raise ValueError(
            "form='oneshot_xor' requires a power-of-two core count, got"
            f" {num_cores}."
        )
    case AllReduceForm.HIER_HALVES:
      if num_cores != 8 or hidden % (2 * policy.lanes):
        raise ValueError(
            "form='hier_halves' requires 8 cores and hidden % 256 == 0, got"
            f" n={num_cores}, hidden={hidden}."
        )
    case AllReduceForm.TWOSHOT:
      if hidden % (num_cores * policy.lanes):
        raise ValueError(
            "form='twoshot' requires hidden % (n * 128) == 0, got"
            f" n={num_cores}, hidden={hidden}."
        )
    case AllReduceForm.HIER_2STAGE:
      if num_cores != 8 or hidden % (8 * policy.lanes):
        raise ValueError(
            "form='hier_2stage' requires 8 cores and hidden % 1024 == 0, got"
            f" n={num_cores}, hidden={hidden}."
        )
    case _:
      typing.assert_never(form)


def _resolve_hier_or_flat_form(
    form: str | None,
    *,
    num_cores: int,
    dual_core_chips: bool,
    op_name: str,
) -> CollectiveForm:
  """Resolves and validates a `'hier'` or `'flat'` collective form."""
  if form is None:
    return (
        CollectiveForm.HIER
        if (num_cores == 8 and dual_core_chips)
        else CollectiveForm.FLAT
    )
  valid = {member.value: member for member in CollectiveForm}
  if form not in valid:
    raise ValueError(
        f"Unknown {op_name} form {form!r}; expected 'hier' or 'flat'."
    )
  resolved = valid[form]
  if resolved is CollectiveForm.HIER and num_cores != 8:
    raise ValueError(f"form='hier' requires 8 cores, got {num_cores}.")
  return resolved


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmallAllReduceConfig:
  """Resolved static configuration for `small_all_reduce`."""

  axes: tuple[tuple[str, int], ...]
  is_single_axis: bool
  is_single_core: bool
  rows: int
  padded_rows: int
  needs_pad: bool
  form: AllReduceForm
  collective_id: int

  @classmethod
  def create(
      cls,
      *,
      shape: tuple[int, ...],
      itemsize: int,
      axis_name: tuple[str, ...],
      form: str | None = None,
      dual_core_chips: bool = True,
      collective_id: int | None = None,
  ) -> Self:
    """Validates inputs and resolves padding and form for `small_all_reduce`."""
    policy = small_plan.SmallCollectivePolicy()
    axes = small_plan.resolve_axes(axis_name)
    is_single_axis = len(axes) == 1
    n = math.prod(size for _, size in axes)
    if n == 1:
      return cls(
          axes=axes,
          is_single_axis=is_single_axis,
          is_single_core=True,
          rows=0,
          padded_rows=0,
          needs_pad=False,
          form=AllReduceForm.ONESHOT_XOR,
          collective_id=policy.all_reduce_collective_id,
      )
    rows, hidden = shape
    if rows < 1:
      raise ValueError(f"rows must be >= 1, got {rows}.")
    if hidden % policy.lanes:
      raise ValueError(
          f"hidden ({hidden}) must be a multiple of {policy.lanes} lanes."
      )
    resolved_id = (
        policy.all_reduce_collective_id
        if collective_id is None
        else collective_id
    )
    padded_rows = pl.cdiv(rows, policy.sublanes) * policy.sublanes
    if form is None:
      raw_form = dispatch_all_reduce_form(
          padded_rows,
          hidden,
          itemsize,
          n,
          dual_core_chips=dual_core_chips,
      )
    else:
      raw_form = form
    resolved_form = _parse_all_reduce_form(raw_form)
    _validate_all_reduce_form(
        resolved_form, num_cores=n, hidden=hidden, policy=policy
    )
    return cls(
        axes=axes,
        is_single_axis=is_single_axis,
        is_single_core=False,
        rows=rows,
        padded_rows=padded_rows,
        needs_pad=padded_rows != rows,
        form=resolved_form,
        collective_id=resolved_id,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmallReduceScatterConfig:
  """Resolved static configuration for `small_reduce_scatter`."""

  axes: tuple[tuple[str, int], ...]
  is_single_axis: bool
  is_single_core: bool
  rows: int
  padded_rows: int
  needs_pad: bool
  form: CollectiveForm
  collective_id: int

  @classmethod
  def create(
      cls,
      *,
      shape: tuple[int, ...],
      axis_name: tuple[str, ...],
      form: str | None = None,
      dual_core_chips: bool = True,
      collective_id: int | None = None,
  ) -> Self:
    """Validates inputs and resolves config for `small_reduce_scatter`."""
    policy = small_plan.SmallCollectivePolicy()
    axes = small_plan.resolve_axes(axis_name)
    is_single_axis = len(axes) == 1
    n = math.prod(size for _, size in axes)
    if n == 1:
      return cls(
          axes=axes,
          is_single_axis=is_single_axis,
          is_single_core=True,
          rows=0,
          padded_rows=0,
          needs_pad=False,
          form=CollectiveForm.FLAT,
          collective_id=policy.reduce_scatter_collective_id,
      )
    total, hidden = shape
    if hidden % policy.lanes:
      raise ValueError(
          f"hidden ({hidden}) must be a multiple of {policy.lanes} lanes."
      )
    if total % n:
      raise ValueError(f"total rows ({total}) must divide evenly across {n}.")
    rows = total // n
    if rows < 1:
      raise ValueError(f"rows per core must be >= 1, got {rows}.")
    resolved_id = (
        policy.reduce_scatter_collective_id
        if collective_id is None
        else collective_id
    )
    resolved_form = _resolve_hier_or_flat_form(
        form,
        num_cores=n,
        dual_core_chips=dual_core_chips,
        op_name="reduce-scatter",
    )
    padded_rows = pl.cdiv(rows, policy.sublanes) * policy.sublanes
    return cls(
        axes=axes,
        is_single_axis=is_single_axis,
        is_single_core=False,
        rows=rows,
        padded_rows=padded_rows,
        needs_pad=padded_rows != rows,
        form=resolved_form,
        collective_id=resolved_id,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmallAllGatherConfig:
  """Resolved static configuration for `small_all_gather`."""

  axes: tuple[tuple[str, int], ...]
  is_single_axis: bool
  is_single_core: bool
  rows: int
  padded_rows: int
  form: CollectiveForm
  collective_id: int
  peer_cores: tuple[tuple[int, ...], ...]
  peer_chips: tuple[tuple[int, ...], ...]

  @classmethod
  def create(
      cls,
      *,
      shape: tuple[int, ...],
      axis_name: tuple[str, ...],
      form: str | None = None,
      dual_core_chips: bool = True,
      collective_id: int | None = None,
  ) -> Self:
    """Validates inputs and resolves config for `small_all_gather`."""
    policy = small_plan.SmallCollectivePolicy()
    axes = small_plan.resolve_axes(axis_name)
    is_single_axis = len(axes) == 1
    n = math.prod(size for _, size in axes)
    if n == 1:
      return cls(
          axes=axes,
          is_single_axis=is_single_axis,
          is_single_core=True,
          rows=0,
          padded_rows=0,
          form=CollectiveForm.FLAT,
          collective_id=policy.all_gather_collective_id,
          peer_cores=(),
          peer_chips=(),
      )
    rows, hidden = shape
    if rows < 1:
      raise ValueError(f"rows must be >= 1, got {rows}.")
    if hidden % policy.lanes:
      raise ValueError(
          f"hidden ({hidden}) must be a multiple of {policy.lanes} lanes."
      )
    resolved_id = (
        policy.all_gather_collective_id
        if collective_id is None
        else collective_id
    )
    resolved_form = _resolve_hier_or_flat_form(
        form,
        num_cores=n,
        dual_core_chips=dual_core_chips,
        op_name="all-gather",
    )
    padded_rows = pl.cdiv(rows, policy.sublanes) * policy.sublanes
    peer_cores = tuple(tuple(j for j in range(n) if j != c) for c in range(n))
    peer_chips = tuple(
        tuple(p for p in range(4) if p != chip) for chip in range(4)
    )
    return cls(
        axes=axes,
        is_single_axis=is_single_axis,
        is_single_core=False,
        rows=rows,
        padded_rows=padded_rows,
        form=resolved_form,
        collective_id=resolved_id,
        peer_cores=peer_cores,
        peer_chips=peer_chips,
    )


@typing.overload
def create_config(
    op: Literal[small_plan.OutputCollectiveOp.ALL_REDUCE],
    *,
    shape: tuple[int, ...],
    axis_name: tuple[str, ...],
    itemsize: int,
    form: str | None = ...,
    dual_core_chips: bool = ...,
    collective_id: int | None = ...,
) -> SmallAllReduceConfig:
  ...


@typing.overload
def create_config(
    op: Literal[small_plan.OutputCollectiveOp.REDUCE_SCATTER],
    *,
    shape: tuple[int, ...],
    axis_name: tuple[str, ...],
    itemsize: int | None = ...,
    form: str | None = ...,
    dual_core_chips: bool = ...,
    collective_id: int | None = ...,
) -> SmallReduceScatterConfig:
  ...


@typing.overload
def create_config(
    op: Literal[small_plan.OutputCollectiveOp.ALL_GATHER],
    *,
    shape: tuple[int, ...],
    axis_name: tuple[str, ...],
    itemsize: int | None = ...,
    form: str | None = ...,
    dual_core_chips: bool = ...,
    collective_id: int | None = ...,
) -> SmallAllGatherConfig:
  ...


def create_config(
    op: small_plan.OutputCollectiveOp,
    *,
    shape: tuple[int, ...],
    axis_name: tuple[str, ...],
    itemsize: int | None = None,
    form: str | None = None,
    dual_core_chips: bool = True,
    collective_id: int | None = None,
) -> SmallAllReduceConfig | SmallReduceScatterConfig | SmallAllGatherConfig:
  """Resolves the static configuration for a small Pallas ICI collective."""
  match op:
    case small_plan.OutputCollectiveOp.ALL_REDUCE:
      if itemsize is None:
        raise ValueError("itemsize is required for ALL_REDUCE.")
      return SmallAllReduceConfig.create(
          shape=shape,
          itemsize=itemsize,
          axis_name=axis_name,
          form=form,
          dual_core_chips=dual_core_chips,
          collective_id=collective_id,
      )
    case small_plan.OutputCollectiveOp.REDUCE_SCATTER:
      return SmallReduceScatterConfig.create(
          shape=shape,
          axis_name=axis_name,
          form=form,
          dual_core_chips=dual_core_chips,
          collective_id=collective_id,
      )
    case small_plan.OutputCollectiveOp.ALL_GATHER:
      return SmallAllGatherConfig.create(
          shape=shape,
          axis_name=axis_name,
          form=form,
          dual_core_chips=dual_core_chips,
          collective_id=collective_id,
      )
    case _:
      typing.assert_never(op)
