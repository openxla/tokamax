# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""Gated linear unit API."""

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import immutabledict
import jax
from jax.extend import backend
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src.ops.gated_linear_unit import base
from tokamax._src.ops.gated_linear_unit.base import FusedWeights, UnfusedWeights  # pylint: disable=g-importing-member,g-multiple-import

type Implementation = Literal[
    'cutedsl', 'mosaic', 'mosaic_gpu', 'mosaic_tpu', 'triton', 'xla'
]

_IMPLEMENTATIONS = dict(xla=base.GatedLinearUnit())
_default_implementations: tuple[Implementation, ...] = ('xla',)


try:
  from tokamax._src.ops.gated_linear_unit import triton  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS['triton'] = triton.TritonGatedLinearUnit()
  _default_implementations = ('triton',) + _default_implementations
except ImportError:
  pass


try:
  from tokamax._src.ops.gated_linear_unit import pallas_mosaic_gpu as pallas_mgpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS['mosaic_gpu'] = pallas_mgpu.PallasMosaicGpuGatedLinearUnit()
  _default_implementations = ('mosaic',) + _default_implementations
except ImportError:
  pass


try:
  from tokamax._src.ops.gated_linear_unit import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS['mosaic_tpu'] = (
      pallas_mosaic_tpu.PallasMosaicTpuGatedLinearUnit()
  )
  if 'mosaic' not in _default_implementations:
    _default_implementations = ('mosaic',) + _default_implementations
except ImportError:
  pass


try:
  from tokamax._src.ops.gated_linear_unit import cutedsl  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS['cutedsl'] = cutedsl.CuteDslGatedLinearUnit()
except ImportError:
  pass


IMPLEMENTATIONS: Final[immutabledict.immutabledict[str, Callable[..., Any]]] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
_DEFAULT_IMPLEMENTATIONS: Final[tuple[Implementation, ...]] = (
    _default_implementations
)
del _IMPLEMENTATIONS, _default_implementations


def _resolve_implementation(
    impl: str, *, allow_missing_mosaic: bool
) -> Callable[..., Any] | None:
  """Resolves an implementation name to an op, or `None` if skippable."""
  if impl == 'mosaic':
    impl = (
        'mosaic_gpu'
        if 'NVIDIA' in backend.get_default_device().device_kind
        else 'mosaic_tpu'
    )
    if allow_missing_mosaic and impl not in IMPLEMENTATIONS:
      return None
  if impl not in IMPLEMENTATIONS:
    raise ValueError(f'Unknown implementation: {impl}')
  return IMPLEMENTATIONS[impl]


def gated_linear_unit(
    x: Float[Array, '*B M K'],
    weights: FusedWeights | UnfusedWeights,
    *,
    activation: Callable[[jax.Array], jax.Array] | None = None,
    precision: jax.lax.PrecisionLike = None,
    implementation: Implementation | Sequence[Implementation] | None = None,
) -> Float[Array, '*B M N']:
  """Applies a gated linear unit (https://arxiv.org/abs/1612.08083).

  Computes `activation(x @ w_gate) * (x @ w_up)`.

  This is SwiGLU when `activation=jax.nn.swish`, GEGLU when
  `activation=jax.nn.gelu`, REGLU when `activation=jax.nn.relu`, and GLU when
  `activation=jax.nn.sigmoid` (https://arxiv.org/abs/2002.05202).

  Args:
    x: the input array.
    weights: the weights for the linear transformations. Can be a single fused
      array of shape `(K, 2, N)`, or a tuple of unfused arrays, each of shape
      `(K, N)`.
    activation: optional activation function.
    precision: specifies the matrix multiplication precision. Either `None`
      (default), which means the default precision for the backend, or
      `jax.lax.Precision` or `jax.lax.DotAlgorithmPreset` to specify the
      precision.
    implementation: if `None` (default), an implementation is automatically
      chosen and will work on any platform. `'xla'` will use an XLA-only
      implementation and work on any platform, `'triton'` will use a fused
      Triton GPU kernel, `'mosaic'` dispatches to `'mosaic_gpu'` on NVIDIA GPUs
      and `'mosaic_tpu'` otherwise, and `'cutedsl'` will use a CuTeDSL kernel.
      Only a subset of data types, shapes, and devices are supported by
      `'triton'`, `'mosaic'`, `'mosaic_gpu'`, `'mosaic_tpu'`, and `'cutedsl'`,
      with an exception thrown if the input falls outside of these supported
      cases.

  Raises:
    ExceptionGroup: if all implementations fail. This will contain the errors
    from each implementation.

  Returns:
    The output array.
  """

  if implementation is None:
    implementation = _DEFAULT_IMPLEMENTATIONS
  elif isinstance(implementation, str):
    implementation = (implementation,)
  elif not implementation:
    raise ValueError('`implementation` must not be an empty sequence.')

  errors = []
  for impl in implementation:
    if isinstance(impl, str):
      fn = _resolve_implementation(
          impl, allow_missing_mosaic=len(implementation) > 1
      )
      if fn is None:
        errors.append(
            NotImplementedError(f'Implementation {impl!r} is not available.')
        )
        continue
    else:
      fn = impl

    try:
      return fn(x, weights, activation=activation, precision=precision)
    except NotImplementedError as e:
      errors.append(e)

  raise ExceptionGroup('all implementations failed', errors)
