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

"""The Linear Softmax Cross-Entropy Loss Op API."""

from collections.abc import Callable, Sequence
from typing import Literal
import jax
from jaxtyping import Array, Integer, Real  # pylint: disable=g-multiple-import, g-importing-member
from tokamax._src.ops.linear_softmax_cross_entropy_loss import base


type Implementation = Literal["mosaic_tpu", "xla"]

IMPLEMENTATIONS = dict(
    xla=base.LinearSoftmaxCrossEntropyLoss(),
)
_DEFAULT_IMPLEMENTATION = ("xla",)

try:
  from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  IMPLEMENTATIONS["mosaic_tpu"] = (
      pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
  )

  _DEFAULT_IMPLEMENTATION = ("mosaic_tpu",) + _DEFAULT_IMPLEMENTATION
except ImportError:
  pass


def linear_softmax_cross_entropy_loss(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    weights: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
    implementation: (
        Implementation
        | Sequence[Implementation | Callable[..., jax.Array]]
        | None
    ) = None,
) -> Real[Array, "*"]:
  """The linear softmax cross-entropy loss op.

  The Linear Softmax Cross-Entropy Loss Op is a tokamax Op that performs a
  linear projection and cross entropy loss calculation
  `loss = -reduction(labels * log(softmax(X@W)))`
  where reduction is sum, mean, or none.
  This op uses the regular (unsafe) Cross-Entropy loss function
  (Like `optax.softmax_cross_entropy()`) so the logits `X@W` cannot be `-inf`

  Args:
    x: The last layer output in the dimension of (B, H) where B is batch size
      and H is the hidden dimension.
    labels: The ground truth labels index in the dimension of (B,).
    weights: The linear projection weight matrix in the dimension of (H, V)
      where V is the dimension of the output logits aka vocabulary size.
    reduction: The reduction method for the cross entropy loss. Can be set to
      "sum", "mean", or "none" explicitly.
    precision: The precision used for jax.lax.dot_general for the linear
      projection and gradient calculation.
    num_valid_rows: Optional runtime integer scalar (or shape `(1,)` array)
      giving the count of valid leading rows in `[0, num_valid_rows)`. Changing
      its array value does not recompile. Trailing padded rows `>=
      num_valid_rows` are masked out (producing exact zero per-row loss and
      gradients, and skipped in the Mosaic TPU kernel), and `reduction="mean"`
      averages over `num_valid_rows` (returning `0.0` when `num_valid_rows <=
      0`). `None` or a value `>= B` produces the full result.
    implementation: By default `None` will be used to pick the best available
      backend. Can be set to `"mosaic_tpu"` or `"xla"` explicitly, or a sequence
      of implementations/callables to try in order. Both implementations chunk
      over batch and vocabulary dimensions to avoid materializing the full `(B,
      V)` logits matrix.

  Returns:
    The Cross-Entropy loss. If reduction is "none", returns loss of shape (B,).
    Otherwise, returns a scalar loss.

  Raises:
    ValueError: If an unknown implementation or empty sequence is passed.
    NotImplementedError: If the implementation is not supported.
    ExceptionGroup: If all implementations failed.
  """

  if implementation is None:
    implementation = _DEFAULT_IMPLEMENTATION
  elif isinstance(implementation, str):
    implementation = (implementation,)
  elif not implementation:
    raise ValueError("`implementation` must not be an empty sequence.")

  errors = []
  for impl in implementation:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(f"Unsupported implementation: {impl}")
      impl = IMPLEMENTATIONS[impl]

    try:
      kwargs = (
          {"num_valid_rows": num_valid_rows}
          if num_valid_rows is not None
          else {}
      )
      return impl(
          x,
          labels,
          weights,
          reduction=reduction,
          precision=precision,
          **kwargs,
      )
    except NotImplementedError as e:
      if len(implementation) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("all implementations failed", errors)
