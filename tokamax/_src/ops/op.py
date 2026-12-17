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
"""Base class for ops."""

import abc
import collections
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import re
from typing import Any, ClassVar, Concatenate, Final, Literal, Self, cast, final, overload

from absl import logging
import immutabledict
import jax
from jax.experimental import xla_metadata
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
import pydantic
from pydantic_core import core_schema as cs
from tokamax._src import batching
from tokamax._src import benchmarking
from tokamax._src import config as config_lib
from tokamax._src import device_context
from tokamax._src import pydantic as pydantic_lib
from tokamax._src import shape
from tokamax._src import utils
from tokamax._src.autotuning import autotuner as autotuner_lib
from tokamax._src.autotuning import cache as autotuning_cache
from tokamax._src.ops import fuser_adapter

AutotuningCacheMissFallback = config_lib.AutotuningCacheMissFallback
AutotuningData = autotuner_lib.AutotuningData
DeviceKind = autotuning_cache.DeviceKind


@dataclasses.dataclass(frozen=True)  # Make it serializable with pydantic.
class NullConfig:
  ...


_NULL_CONFIG: Final[NullConfig] = NullConfig()
_CAMEL_TO_SNAKE_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?!^)([A-Z])")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _FlatTree:
  values: list[jax.Array]
  tree: jax.tree_util.PyTreeDef = dataclasses.field(metadata=dict(static=True))


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True, slots=True)
class Residuals[T, R]:
  """Complete arguments and residual values passed to VJP."""

  args: tuple[Any, ...]
  kwargs: dict[str, Any]
  out: T
  residuals: R

  def tree_flatten(self) -> tuple[Any, Any]:  # pylint: disable=missing-function-docstring
    args_flat, args_tree = jax.tree.flatten((self.args, self.kwargs))
    arrays = []
    array_idxs = []
    other = []
    for i, arg in enumerate(args_flat):
      if isinstance(arg, jax.Array):
        array_idxs.append(i)
        arrays.append(arg)
      else:
        other.append(arg)
    aux = (args_tree, tuple(array_idxs), tuple(other))
    return (arrays, self.out, self.residuals), aux

  @classmethod
  def tree_unflatten(cls, aux_data, children) -> Self:
    args_tree, array_idxs, other = aux_data
    arrays, out, residuals = children
    arrays, other = map(lambda x: list(reversed(x)), (arrays, other))
    args, kwargs = args_tree.unflatten(
        arrays.pop() if i in array_idxs else other.pop()
        for i in range(len(array_idxs) + len(other))
    )
    return cls(args, kwargs, out, residuals)


_ACTIVE_TOKAMAX_PAYLOAD: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tokamax_payload", default=""
)


@contextlib.contextmanager
def _tokamax_metadata(json_data: str):
  """Sets the Tokamax payload, stacking onto an enclosing one outermost-first."""
  prev = _ACTIVE_TOKAMAX_PAYLOAD.get()
  payload = f"{prev}/tokamax:{json_data}" if prev else f"tokamax:{json_data}"
  reset = _ACTIVE_TOKAMAX_PAYLOAD.set(payload)
  try:
    with xla_metadata.set_xla_metadata(xla_metadata_payload=payload):
      yield
  finally:
    _ACTIVE_TOKAMAX_PAYLOAD.reset(reset)


_BYPASS_DEVICE_CHECK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_BYPASS_DEVICE_CHECK", default=False
)


def is_bypass_device_check_enabled() -> bool:
  """Returns whether `bypass_device_check_context()` is active."""
  return _BYPASS_DEVICE_CHECK.get()


@contextlib.contextmanager
def bypass_device_check_context() -> Iterator[None]:
  """Propagates `bypass_device_check=True` to nested ops.

  Unlike toggling `config_lib.cross_compile`, this only suppresses device
  support checks without altering backend capability probes.
  """
  token = _BYPASS_DEVICE_CHECK.set(True)
  try:
    yield
  finally:
    _BYPASS_DEVICE_CHECK.reset(token)


def _maybe_bypass_context(
    enabled: bool,
) -> contextlib.AbstractContextManager[None]:
  return bypass_device_check_context() if enabled else contextlib.nullcontext()


@dataclasses.dataclass(frozen=True)
class Op[**P, T, R, C, K: Hashable](abc.ABC):
  """Base class for operations.

  `Op`s are callable. The `__call__` method will perform the following steps:
    - `bind` the arguments, in order to validate and canonicalize them.
    - If the `Op` is configurable (i.e. `_Config` != `NullConfig`), capture the
      `vmap` environment for the call (as this may affect the choice of config).
      The arguments, including `vmap` axes, are also recorded in the HLO,
      allowing for offline autotuning.
    - Retrieve a config for the `Op`.
      - The config is retrieved using `op.bind(...).default_config`. This can be
        configured via `op.autotuning_cache_miss_fallback` or the
        `tokamax_autotuning_cache_miss_fallback` config option (see
        `BoundArguments.default_config`).
    - Call `_fwd` with the canonicalized arguments and config. If `op.vjp` is
      not `None`, it will be used to compute the gradients.

  The `bind` method binds a set of arguments to the `Op`. The `BoundArguments`
  object returned by `bind` can then be used to retrieve a config for the `Op`.
  For example, to retrieve a config from the autotuning cache:
  ```python
  config = op.bind(*args, **kwargs).cached_autotuning_data.fastest_config
  op = op.replace(config=config)
  ```

  Implementors of new ops should do the following:
    - Create a base class that inherits from `Op`, e.g. `RaggedDot`.
    - Implement the `bind` method, performing any necessary validation and
      canonicalization of the arguments.
    - Implement the `_fwd` method, providing a default XLA implementation.

  Implementors of new op backends should do the following:
    - Create a subclass of the base class, e.g. `PallasMosaicGpuRaggedDot`.
    - Optionally, define a config class for the backend.
    - Override the `_fwd` method, providing a backend-specific implementation.
    - Optionally, override `_get_heuristics_config` and
      `_get_autotuning_configs`.
    - Optionally, override `supported_on` to specify which devices the backend
      supports.
    - Optionally, set a default `vjp` function.
  """

  config_cls: ClassVar[type[Any]] = NullConfig  # `type[_Config]` not supported.
  # Whether an op allows abstract inputs with `jax.export.symbolic_shape`
  # instances in array shapes.
  supports_symbolic_shapes: ClassVar[bool] = True
  supports_batched_args_capture: ClassVar[bool] = True
  fusible_argnames: ClassVar[tuple[str, ...] | None] = None

  config: C | None = None
  _: dataclasses.KW_ONLY
  bypass_device_check: bool = False
  # Per-op override for `tokamax.config.autotuning_cache_miss_fallback`
  # ('heuristics', 'autotune', or 'error'). When `None`, defers to the global
  # config (which defaults to 'heuristics').
  autotuning_cache_miss_fallback: AutotuningCacheMissFallback | None = None
  # Optional `jax.ad_checkpoint.checkpoint_name` tag applied to array leaves of
  # the forward output and VJP residuals. When `None`, no checkpoint name is
  # applied and `optimize_remat=True` is used on `custom_vjp`.
  residual_checkpoint_name: str | None = None
  # VJP function for the op. `vjp` will be passed the residuals and the output
  # of the op, the output gradients, then all arguments passed to the op.
  # The VJP function must return a tuple of gradients for each positional
  # argument, or a dict `{"argname": gradient, ...}`. If a dict is returned, any
  # input array arguments not in the dict will have gradients set to zeros.
  vjp: Callable[Concatenate[R, T, T, P], Any] | None = None

  def __init_subclass__(cls, *args, **kwargs):
    super().__init_subclass__(*args, **kwargs)
    # Pydantic fails to infer the type of `config`, so give it some help.
    cls.__annotations__["config"] = cls.config_cls | None

  @overload
  def __call__(
      self,
      *args: P.args,
      return_residuals: Literal[False] = ...,  # pyrefly: ignore[bad-function-definition]
      **kwargs: P.kwargs,
  ) -> T:
    ...

  @overload
  def __call__(
      self,
      *args: P.args,
      return_residuals: Literal[True],  # pyrefly: ignore[bad-function-definition]
      **kwargs: P.kwargs,
  ) -> tuple[T, R]:
    ...

  def __call__(
      self,
      *args: P.args,
      return_residuals: bool = False,  # pyrefly: ignore[bad-function-definition]
      **kwargs: P.kwargs,
  ) -> T | tuple[T, R]:
    """Applies the operation with the given arguments."""

    if not self.supports_symbolic_shapes and shape.contains_symbolic_shape(
        (args, kwargs)
    ):
      raise NotImplementedError("This op does not support symbolic shapes.")

    bind = cast(Callable[P, Any], self.bind)  # Work around pytype bug.
    ba = bind(*args, **kwargs)

    target_devices = _resolve_target_devices(ba)
    propagate_bypass = self.bypass_device_check or _BYPASS_DEVICE_CHECK.get()
    bypass = propagate_bypass or config_lib.cross_compile.value
    if not bypass:
      with device_context.abstract_device_context(
          target_devices, allow_explicit_mesh_override=True
      ):
        for device in target_devices:
          if not self.supported_on(cast(jax.Device, device)):
            raise NotImplementedError(f"Not supported on {device.device_kind}.")

    if fuser_adapter.in_op_fusion_context():
      if self.residual_checkpoint_name is not None:
        raise NotImplementedError(
            "`residual_checkpoint_name` is not supported inside"
            " `@op_fusion.fuse`."
        )
      if type(self)._fusible_fwd is Op._fusible_fwd:
        raise NotImplementedError(
            f"{type(self).__name__} does not support kernel fusion"
            " (@op_fusion.fuse)."
        )
      return fuser_adapter.call_fusible_op(
          self,
          ba,
          return_residuals=return_residuals,
          extra_context=(
              bypass_device_check_context if propagate_bypass else None
          ),
          device_ctx=lambda: device_context.abstract_device_context(
              target_devices
          ),
      )

    args_flat, args_tree = jax.tree.flatten((ba.args, ba.kwargs))
    is_array = lambda x: isinstance(x, (jax.Array, np.ndarray))
    arrays, other, merge = utils.split_merge(is_array, args_flat)

    @self._capture_batched_args
    def fwd(*arrays, batched_args, fwd_res=True):
      with device_context.abstract_device_context(target_devices):
        args, kwargs = args_tree.unflatten(merge(arrays, other))
        kwargs["return_residuals"] = fwd_res or return_residuals
        ba = self.bind(*args, **kwargs)
        if batched_args is not None:
          bargs, bkwargs = args_tree.unflatten(merge(batched_args.args, other))
          bkwargs["return_residuals"] = fwd_res or return_residuals
          arguments = self._fwd_signature.bind(*bargs, **bkwargs).arguments
          ba = BoundArguments(self, arguments)

        config = ba.default_config

        # Serialize args into the HLO to allow for, e.g., offline autotuning.
        with (
            ba._tokamax_metadata(config),  # pylint: disable=protected-access
            _maybe_bypass_context(propagate_bypass),
        ):
          if fwd_res and self.vjp is None and batched_args is not None:

            def fwd_flat(*arrays):
              args, kwargs = args_tree.unflatten(merge(arrays, other))
              kwargs["return_residuals"] = return_residuals
              return self._fwd(*args, config=config, **kwargs)

            try:
              out, f_vjp, residuals = jax.vjp(fwd_flat, *arrays, has_aux=True)
              f_vjp.fun = _AlwaysEqual(f_vjp.fun)  # type: ignore
            except Exception as e:  # pylint: disable=broad-except
              out, residuals = fwd_flat(*arrays)

              def f_vjp(_, e=e):
                raise NotImplementedError("vjp not implemented") from e

              f_vjp = jax.tree_util.Partial(_AlwaysEqual(f_vjp))

            ret = (out, residuals) if return_residuals else out
            return ret, f_vjp

          out, residuals = self._fwd(*args, config=config, **kwargs)

        ret = (out, residuals) if return_residuals else out
        if self.vjp is None:
          full_residuals = Residuals(args, kwargs, out, residuals)
          return ret, _FlatTree(*jax.tree.flatten(full_residuals))
        return ret, (out, residuals)

    def f(*arrays):
      return fwd(*arrays, fwd_res=False)[0]

    checkpoint_name = self.residual_checkpoint_name
    if self.vjp is None:
      if checkpoint_name is not None:
        raise NotImplementedError(
            "`residual_checkpoint_name` requires `vjp` to be set."
        )
      if not self.supports_batched_args_capture:
        return f(*arrays)

      # We must wrap the op in a `custom_vjp`, even if no `vjp` function is
      # provided, as we use `custom_batching` to capture the batched arguments,
      # and `custom_batching` doesn't support `jax.vjp`.
      fwd_vjp = fwd

      @self._capture_batched_args
      def bwd(f_vjp, dout, batched_args):
        del batched_args  # Unused.
        with (
            device_context.abstract_device_context(target_devices),
            _maybe_bypass_context(propagate_bypass),
        ):
          return f_vjp(dout[0] if return_residuals else dout)
    else:

      def fwd_vjp(*arrays):
        ret, (out, residuals) = fwd(*arrays, fwd_res=True)
        if checkpoint_name is not None:

          def tag(x):
            if is_array(x):
              return jax.ad_checkpoint.checkpoint_name(x, name=checkpoint_name)
            return x

          out = jax.tree.map(tag, out)
          residuals = jax.tree.map(tag, residuals)
          ret = (out, residuals) if return_residuals else out
        args, kwargs = args_tree.unflatten(merge(arrays, other))
        kwargs["return_residuals"] = True
        full_residuals = Residuals(args, kwargs, out, residuals)
        return ret, _FlatTree(*jax.tree.flatten(full_residuals))

      def bwd(residuals, dout):  # pylint: disable=function-redefined
        with device_context.abstract_device_context(target_devices):
          residuals = residuals.tree.unflatten(residuals.values)
          args = residuals.args
          kwargs = residuals.kwargs
          kwargs.pop("return_residuals")
          out = residuals.out
          residuals = residuals.residuals
          dout = dout[0] if return_residuals else dout
          assert self.vjp is not None
          if self.autotuning_cache_miss_fallback is not None:
            fallback_ctx = config_lib.autotuning_cache_miss_fallback(
                self.autotuning_cache_miss_fallback
            )
          else:
            fallback_ctx = contextlib.nullcontext()
          with fallback_ctx, _maybe_bypass_context(propagate_bypass):
            grads = self.vjp(residuals, out, dout, *args, **kwargs)

          if isinstance(grads, dict):
            grads_ba = ba.signature.bind_partial(**grads)
            in_args = ba.signature.bind_partial(*args, **kwargs).arguments
          else:
            grads_ba = ba.signature.bind_partial(*grads)
            in_args = kwargs

          for k, v in in_args.items():
            if (dv := grads_ba.arguments.get(k)) is None:
              # Set any missing grads to zeros.
              zeros_like = lambda x: jnp.zeros_like(x) if is_array(x) else x
              grads_ba.arguments[k] = jax.tree.map(zeros_like, v)
            else:
              # Check that grads is tree with same structure as arg/kwarg value.
              grads_ba.arguments[k] = jax.tree.map(lambda _, g: g, v, dv)

          # Check that grads is tree with same structure as args.
          dargs = jax.tree.map(lambda _, g: g, args, grads_ba.args)

          return list(
              filter(is_array, jax.tree.leaves((dargs, grads_ba.kwargs)))
          )

    f = jax.custom_vjp(f)
    f.defvjp(fwd_vjp, bwd, optimize_remat=checkpoint_name is None)
    return f(*arrays)

  def bind(
      self, *args: P.args, return_residuals: bool = False, **kwargs: P.kwargs  # pyrefly: ignore[bad-function-definition]
  ) -> "BoundArguments":
    """Binds the op to the given arguments."""
    sig = self._fwd_signature
    ba = sig.bind(*args, return_residuals=return_residuals, **kwargs)
    ba.apply_defaults()
    return BoundArguments(self, ba.arguments)

  def replace(self, **kwargs) -> Self:
    new_op = dataclasses.replace(self, **kwargs)
    # NOTE: We cannot just use `dataclasses.replace(self, vjp=vjp)` when `vjp`
    # is `None`, as many ops will set a default VJP in `__post_init__`.
    if "vjp" in kwargs:
      object.__setattr__(new_op, "vjp", kwargs["vjp"])
    return new_op

  def _cache_key_op(self) -> Self:
    return self.replace(
        config=None,
        vjp=None,
        bypass_device_check=False,
        autotuning_cache_miss_fallback=None,
        residual_checkpoint_name=None,
    )

  @property
  def _use_on_disk_autotuning_cache(self) -> bool:
    """Whether on-disk JSON autotuning caches apply to this op instance."""
    return True

  def get_autotuning_cache(
      self, device_kind: DeviceKind | None = None
  ) -> dict[K, AutotuningData[C]]:
    cache_op = self._cache_key_op()
    final_cache = {}
    if device_kind is None:
      device_kind = backend.get_default_device().device_kind
    if not config_lib.ignore_autotuning_cache.value:
      if (cache := _AUTOTUNING_CACHE.get(cache_op)) is None:
        cache = autotuning_cache.AutotuningCache(
            cache_op, paths=[autotuning_cache.CACHE_PATH]
        )
        _AUTOTUNING_CACHE[cache_op] = cache

      final_cache = cache[device_kind]
      logging.info("Loaded autotuning cache for %s", cache_op)
    else:
      logging.warning("Ignoring autotuning cache for %s", cache_op)

    return final_cache

  def _fusible_fwd(
      self,
      *args,
      out_fusions: fuser_adapter.OutputFusion | None = None,
      config: C,
      **kwargs,
  ) -> T:
    """Fusible forward pass invoked inside `@op_fusion.fuse`."""
    del args, out_fusions, config, kwargs
    raise NotImplementedError(
        f"{type(self).__name__} does not support kernel fusion"
        " (@op_fusion.fuse)."
    )

  @abc.abstractmethod
  def _fwd(self, *args, **kwargs) -> tuple[T, R | None]:
    ...

  def _get_heuristics_config(self, ba: "BoundArguments") -> C:
    """Returns a config based on heuristics."""
    del ba  # Unused.
    if type(self).config_cls is NullConfig:
      return cast(C, _NULL_CONFIG)
    raise NotImplementedError("`_get_heuristics_config` not implemented.")

  def _get_autotuning_cache_key(self, ba: "BoundArguments") -> K:
    """Returns a key for autotuning cache lookup."""
    pos_arg_names = tuple(
        name
        for name, param in ba.signature.parameters.items()
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    )
    key = immutabledict.immutabledict((
        *zip(pos_arg_names, _abstractify(ba.args), strict=True),
        *_abstractify(ba.kwargs).items(),
    ))
    return cast(K, key)

  def _get_autotuning_configs(self, ba: "BoundArguments") -> set[C]:
    """Returns configs to autotune."""
    del ba  # Unused.
    return set()

  def _capture_batched_args[_T2](
      self, fn: Callable[..., _T2]
  ) -> Callable[..., _T2]:
    if self.supports_batched_args_capture:
      return batching.capture_batched_args(fn)
    return lambda *args, **kwargs: fn(*args, batched_args=None, **kwargs)

  @property
  def signature(self) -> inspect.Signature:
    """Infers signature of the op."""
    # Use `bind` if available (to get default values), otherwise use `_fwd` and
    # infer the signature.
    if self.bind.__func__ is not Op.bind:
      return inspect.signature(self.bind)
    return self._fwd_signature

  @property
  def _fwd_signature(self) -> inspect.Signature:
    sig = inspect.signature(self._fwd)
    params = sig.parameters.copy()
    del params["config"]
    return sig.replace(parameters=tuple(params.values()))

  __pydantic_config__ = pydantic.ConfigDict(
      arbitrary_types_allowed=True, extra="forbid"
  )

  def supported_on(self, device: jax.Device) -> bool:
    """Returns whether this op runs on the given device.

    Args:
      device: Target concrete `jax.Device` or (during AOT lowering)
        `jax.sharding.AbstractDevice`. Subclasses must guard concrete-only
        attributes such as `.compute_capability` or `.id`.
    """
    del device  # Unused.
    return True


def snake_case_name(op: type[Op] | Op) -> str:  # pylint: disable=g-bare-generic
  """Returns the snake_case name of the op implementation."""
  cls = op if isinstance(op, type) else type(op)
  return _CAMEL_TO_SNAKE_PATTERN.sub(r"_\1", cls.__name__).lower()


type AutotuningCache = dict[DeviceKind, dict[Any, AutotuningData[Any]]]

_AUTOTUNING_CACHE: dict[Op, AutotuningCache] = {}  # pylint: disable=g-bare-generic

AUTOTUNING_CACHE_OVERLAY_STACK: Final[
    contextvars.ContextVar[tuple[dict[Op, AutotuningCache], ...]]  # pylint: disable=g-bare-generic
] = contextvars.ContextVar("AUTOTUNING_CACHE_OVERLAY_STACK", default=())
AUTOTUNING_CACHE_OVERLAY_JAX_CONFIG: Final[Any] = jax.make_user_context(())


@final
class AUTO:
  ...


@dataclasses.dataclass(frozen=True, slots=True)
class BoundArguments[C, K: Hashable]:
  """Bound arguments for an op's `__call__` method."""

  op: Op[..., Any, Any, C, K]
  arguments: Mapping[str, Any]

  def __post_init__(self):
    immutable_args = immutabledict.immutabledict(self.arguments)
    object.__setattr__(self, "arguments", immutable_args)

  @property
  def signature(self) -> inspect.Signature:
    return self.op._fwd_signature  # pylint: disable=protected-access

  @property
  def args(self) -> tuple[Any, ...]:
    return self._bound_args.args

  @property
  def kwargs(self) -> dict[str, Any]:
    return self._bound_args.kwargs

  @property
  def _bound_args(self) -> inspect.BoundArguments:
    arguments = collections.OrderedDict(self.arguments)
    return inspect.BoundArguments(self.signature, arguments)

  @property
  def vmap_axis_sizes(self) -> tuple[int, ...]:
    return batching.get_vmap_axis_sizes(dict(self.arguments))

  def _tokamax_metadata(
      self, config: C
  ) -> contextlib.AbstractContextManager[None]:
    json_op = self.op.replace(
        config=config, vjp=None, residual_checkpoint_name=None
    )
    json_ba = BoundArguments(json_op, _abstractify(dict(self.arguments)))
    return _tokamax_metadata(
        str(BOUND_ARGS_ADAPTER.dump_json(json_ba), "utf-8")
    )

  @property
  def default_config(self) -> C:
    """Returns the default config for the op.

    The default config is determined as follows:
      1. If `op.config` is not `None`, return it.
      2. If `cached_autotuning_data` is not `None`, return the fastest config.
      3. If `op.autotuning_cache_miss_fallback` is not `None`, apply its
         cache-miss fallback policy.
      4. Otherwise, apply the `tokamax_autotuning_cache_miss_fallback` config
         option.

    Cache-miss fallback policies:
      - 'autotune': call `autotune` and return the fastest config.
      - 'heuristics': return `heuristics_config`.
      - 'error': raise a `ValueError`.

    Returns:
      The default config for the op.
    """
    cache_miss_fallback = (
        self.op.autotuning_cache_miss_fallback
        if self.op.autotuning_cache_miss_fallback is not None
        else config_lib.autotuning_cache_miss_fallback.value
    )
    if cache_miss_fallback not in config_lib.AUTOTUNING_CACHE_MISS_FALLBACKS:
      raise ValueError(
          "Invalid `autotuning_cache_miss_fallback`:"
          f" {cache_miss_fallback!r}. Expected one of"
          f" {config_lib.AUTOTUNING_CACHE_MISS_FALLBACKS} or None."
      )
    return self.get_config(
        autotune_configs=AUTO if cache_miss_fallback == "autotune" else None,
        allow_heuristics=cache_miss_fallback != "error",
    )

  def get_config(
      self,
      check_autotuning_cache: bool = True,
      autotune_configs: set[C] | type[AUTO] | None = None,
      cache_autotuning_results: bool = True,
      allow_heuristics: bool = True,
  ) -> C:
    """Returns a config.

    Args:
      check_autotuning_cache: Whether to check the autotuning cache.
      autotune_configs: The configs to autotune. If `AUTO`, the configs from
        `autotuning_configs` will be used. If `None`, no autotuning will be
        performed.
      cache_autotuning_results: Whether to cache the results of autotuning.
      allow_heuristics: Whether to allow heuristics to be used.

    Returns:
      A config for the op.
    """
    # TODO: Add logging.
    if (config := self.op.config) is not None:
      return config

    if (heuristics_config := self.heuristics_config) is _NULL_CONFIG:
      return heuristics_config

    if check_autotuning_cache:
      if (data := self.cached_autotuning_data) is not None and data.items():
        return data.fastest_config

    if autotune_configs is not None:
      device_kind = self._device_kind() if check_autotuning_cache else None
      key = self.autotuning_cache_key if check_autotuning_cache else None
      if check_autotuning_cache:
        logging.warning(
            "Falling back to online autotuning for %s on %s (key: %r)."
            " Online autotuning should only be used in experimentation and not"
            " in production, as it degrades start-up time and autotuning"
            " results are not persisted.",
            self.op,
            device_kind,
            key,
        )
      config = self.autotune(
          autotune_configs, cache_results=cache_autotuning_results
      ).fastest_config
      if check_autotuning_cache:
        logging.warning(
            "Online autotuning completed for %s on %s; selected config: %s"
            " (not persisted). Key: %r",
            self.op,
            device_kind,
            config,
            key,
        )
      return config

    if allow_heuristics:
      if check_autotuning_cache:
        logging.warning(
            "Falling back to heuristics config (%s) for %s on %s; no matching"
            " autotuning entry for key: %r",
            heuristics_config,
            self.op,
            self._device_kind(),
            self.autotuning_cache_key,
        )
      return heuristics_config

    raise ValueError(
        f"No config found for {self} (device={self._device_kind()},"
        f" key={self.autotuning_cache_key!r})."
    )

  def _device_kind(self) -> DeviceKind:
    device_kind = infer_device_kind(self)
    if device_kind is None:
      device_kind = backend.get_default_device().device_kind
    return device_kind

  @property
  def heuristics_config(self) -> C:
    """Returns a config based on heuristics."""
    return self.op._get_heuristics_config(self)  # pylint: disable=protected-access

  @property
  def autotuning_cache_key(self) -> K:
    """Returns a key for autotuning cache lookup."""
    return self.op._get_autotuning_cache_key(self)  # pylint: disable=protected-access

  @property
  def cached_autotuning_data(self) -> AutotuningData[C] | None:
    """Returns autotuning data from the cache, if available."""
    if (
        config_lib.ignore_autotuning_cache.value
    ):
      return None

    device_kind = self._device_kind()
    key = self.autotuning_cache_key

    cache_op = self.op._cache_key_op()  # pylint: disable=protected-access
    for overlay in reversed(AUTOTUNING_CACHE_OVERLAY_STACK.get()):
      data = overlay.get(cache_op, {}).get(device_kind, {}).get(key)
      if data is not None:
        return data

    try:
      return self.op.get_autotuning_cache(device_kind)[key]
    except KeyError:
      key = cast(Mapping[str, Any], key)
      json_key_bytes = _get_arg_spec_adapter(self.op).dump_json(dict(key))

      logging.warning(
          "Autotuning cache miss for %s on %s with key %s",
          self.op,
          device_kind,
          str(json_key_bytes, "utf-8"),
      )
      return None

  @property
  def autotuning_configs(self) -> set[C]:
    """Returns the configs used for autotuning when `AUTO` is specified."""
    return {self.heuristics_config} | self.op._get_autotuning_configs(self)  # pylint: disable=protected-access

  def benchmark(
      self, mode: benchmarking.BenchmarkMode = "forward"
  ) -> benchmarking.BenchmarkData:
    """Benchmarks the op with the bound arguments.

    Args:
      mode: The benchmarking mode to use. Defaults to `forward`.

    Returns:
      A `BenchmarkData` object containing the benchmark results.
    """
    f, x = benchmarking.standardize_function(
        self.op, *self.args, kwargs=self.kwargs, mode=mode
    )
    return benchmarking.compile_benchmark(f, x)(x)

  def autotune(
      self,
      configs: set[C] | type[AUTO] = AUTO,
      autotuner: autotuner_lib.Autotuner = autotuner_lib.Autotuner(),
      cache_results: bool = True,
      timeout: float | None = None,
  ) -> AutotuningData[C]:
    """Autotunes the op with the bound arguments."""
    if configs is AUTO:
      configs = self.autotuning_configs
    configs = cast(set[C], configs)

    logging.debug("Autotuning %s(%s)", self.op, self.arguments)
    op_fn = lambda config: self.op.replace(config=config)
    data = autotuner.autotune(
        op_fn,
        configs,
        *self.args,
        timeout=timeout,
        **self.kwargs,
    )
    if cache_results:
      d = self.op.get_autotuning_cache()
      d[self.autotuning_cache_key] = data
    return data

  @property
  def vjp_arg_spec(self) -> dict[str, Any]:
    """Returns VJP arg specification for this op and arguments."""
    kwargs = self.kwargs | dict(return_residuals=True)
    f, x = benchmarking.standardize_function(
        self.op, *self.args, kwargs=kwargs, seed=None
    )
    out, residuals = jax.eval_shape(f, x)
    has_batched = any(
        isinstance(a, batching.BatchedShapeDtype)
        for a in jax.tree.leaves(dict(self.arguments))
    )
    if has_batched:
      vmap_axis_sizes = self.vmap_axis_sizes
      vmap_axes = tuple((0, s) for s in vmap_axis_sizes)
      n = len(vmap_axis_sizes)

      def to_batched(leaf: Any) -> Any:
        if isinstance(leaf, jax.ShapeDtypeStruct):
          return batching.BatchedShapeDtype(
              leaf.shape[n:], leaf.dtype, vmap_axes=vmap_axes
          )
        return leaf

      out = jax.tree.map(to_batched, out)
      residuals = jax.tree.map(to_batched, residuals)
    vjp_arg_spec = dict(self.arguments)
    vjp_arg_spec["residuals"] = residuals
    vjp_arg_spec["out"] = vjp_arg_spec["dout"] = out
    vjp_arg_spec["return_residuals"] = False
    return vjp_arg_spec

  @classmethod
  def __get_pydantic_core_schema__(cls, source, handler):
    assert source is cls
    op_schema = handler.generate_schema(pydantic_lib.AnyInstanceOf[Op])
    dict_fields = dict(
        op=cs.typed_dict_field(op_schema),
        arguments=cs.typed_dict_field(cs.any_schema()),
    )
    dict_schema = cs.typed_dict_schema(dict_fields, extra_behavior="forbid")

    def serialize(value, handler, info) -> dict[str, Any]:
      arg_spec_adapter = _get_arg_spec_adapter(value.op)
      arguments = arg_spec_adapter.dump_python(dict(value.arguments), info)
      return dict(op=handler(value.op), arguments=arguments)

    def validate(value: dict[str, Any]) -> Any:
      op = value["op"]
      arguments = _get_arg_spec_adapter(op).validate_python(value["arguments"])
      return BoundArguments(op, arguments)

    to_cls_schema = cs.no_info_plain_validator_function(validate)
    from_dict_schema = cs.chain_schema([dict_schema, to_cls_schema])
    return cs.union_schema(
        [cs.is_instance_schema(cls), from_dict_schema],
        serialization=cs.wrap_serializer_function_ser_schema(
            serialize, info_arg=True, schema=op_schema
        ),
    )

  replace = dataclasses.replace


@dataclasses.dataclass(frozen=True, slots=True)
class _AlwaysEqual:
  """A class that is always equal to another instance of itself."""

  value: Any

  def __call__(self, *args, **kwargs) -> Any:
    return self.value(*args, **kwargs)

  def __eq__(self, other):
    return isinstance(other, _AlwaysEqual)


@functools.lru_cache
def _get_arg_spec_adapter(op: Op) -> pydantic_lib.TypeAdapter[dict[str, Any]]:
  spec = pydantic_lib.get_arg_spec_model(f"{type(op).__name__}Spec", op._fwd_signature)  # pylint: disable=protected-access
  return pydantic_lib.get_adapter(spec)  # pyrefly: ignore[bad-return]


BOUND_ARGS_ADAPTER = pydantic.TypeAdapter(BoundArguments)


@dataclasses.dataclass(frozen=True, slots=True)
class _PytreeDeviceSignals:
  """Device and sharding signals collected from a pytree's leaves."""

  concrete_devices: set[jax.Device]
  has_abstract_or_sharding: bool
  explicit_mesh_devices: set[jax.Device]
  explicit_abstract_devices: set[jax.sharding.AbstractDevice]


def _add_sharding_devices(
    sharding: jax.sharding.Sharding,
    explicit_mesh_devices: set[jax.Device],
    explicit_abstract_devices: set[jax.sharding.AbstractDevice],
) -> None:
  """Records concrete or abstract devices attached to `sharding`."""
  if isinstance(sharding, jax.sharding.NamedSharding):
    mesh = sharding.mesh
    if isinstance(mesh, jax.sharding.AbstractMesh):
      if isinstance(mesh.abstract_device, jax.sharding.AbstractDevice):
        explicit_abstract_devices.add(mesh.abstract_device)
      return
    if isinstance(mesh, jax.sharding.Mesh) and not mesh.empty:
      explicit_mesh_devices.update(mesh.devices.flat)
    return
  mesh = getattr(sharding, "mesh", None)
  abstract_device = getattr(mesh, "abstract_device", None)
  if isinstance(abstract_device, jax.sharding.AbstractDevice):
    explicit_abstract_devices.add(abstract_device)
  try:
    explicit_mesh_devices.update(sharding.device_set)
  except (AttributeError, TypeError, ValueError):
    pass


def _infer_active_mesh_targets() -> (
    set[jax.Device | jax.sharding.AbstractDevice]
):
  """Returns devices from active `set_mesh` or `use_abstract_mesh`."""
  abstract_device = jax.sharding.get_abstract_mesh().abstract_device
  try:
    mesh = jax.sharding.get_mesh()
  except ValueError:
    mesh = None
  if isinstance(mesh, jax.sharding.Mesh) and not mesh.empty:
    if (
        abstract_device is None
        or abstract_device == mesh.abstract_mesh.abstract_device
    ):
      return set(mesh.devices.flat)

  if isinstance(abstract_device, jax.sharding.AbstractDevice):
    return {abstract_device}

  return set()


def _infer_pytree_device_signals(
    pytree: Any, *, concrete_only: bool = False
) -> _PytreeDeviceSignals:
  """Collects concrete devices, abstract flags, and explicit leaf shardings."""
  concrete_devices: set[jax.Device] = set()
  has_abstract_or_sharding = False
  explicit_mesh_devices: set[jax.Device] = set()
  explicit_abstract_devices: set[jax.sharding.AbstractDevice] = set()

  for x in jax.tree.leaves(pytree):
    if isinstance(x, jax.core.Tracer):
      if concrete_only:
        continue
      has_abstract_or_sharding = True
      sharding = getattr(jax.typeof(x), "sharding", None)
    elif isinstance(x, jax.Array):
      try:
        concrete_devices.update(x.devices())
        continue
      except jax.errors.ConcretizationTypeError:
        if concrete_only:
          continue
        has_abstract_or_sharding = True
        sharding = getattr(jax.typeof(x), "sharding", None)
    elif isinstance(x, jax.sharding.Mesh):
      if not x.empty:
        if concrete_only:
          concrete_devices.update(x.devices.flat)
        else:
          explicit_mesh_devices.update(x.devices.flat)
      continue
    elif concrete_only:
      continue
    elif isinstance(x, jax.sharding.AbstractMesh):
      has_abstract_or_sharding = True
      if isinstance(x.abstract_device, jax.sharding.AbstractDevice):
        explicit_abstract_devices.add(x.abstract_device)
      continue
    elif isinstance(x, jax.sharding.Sharding):
      has_abstract_or_sharding = True
      sharding = x
    elif isinstance(x, jax.ShapeDtypeStruct):
      has_abstract_or_sharding = True
      sharding = x.sharding
    else:
      sharding = getattr(x, "sharding", None)

    if isinstance(sharding, jax.sharding.Sharding):
      _add_sharding_devices(
          sharding, explicit_mesh_devices, explicit_abstract_devices
      )

  return _PytreeDeviceSignals(
      concrete_devices=concrete_devices,
      has_abstract_or_sharding=has_abstract_or_sharding,
      explicit_mesh_devices=explicit_mesh_devices,
      explicit_abstract_devices=explicit_abstract_devices,
  )


def _resolve_devices_from_pytree(
    pytree: Any,
) -> set[jax.Device | jax.sharding.AbstractDevice]:
  """Resolves target concrete, virtual, or abstract devices from args/meshes."""
  signals = _infer_pytree_device_signals(pytree)

  # Explicit leaf shardings take precedence over ambient mesh context managers.
  if signals.explicit_mesh_devices or signals.explicit_abstract_devices:
    concrete_chips = {
        (d.platform, d.device_kind) for d in signals.explicit_mesh_devices
    }
    mesh_or_abstract_targets: set[
        jax.Device | jax.sharding.AbstractDevice
    ] = set(signals.explicit_mesh_devices) | {
        d
        for d in signals.explicit_abstract_devices
        if (d.platform, d.device_kind) not in concrete_chips
    }
  else:
    mesh_or_abstract_targets = _infer_active_mesh_targets()

  if signals.concrete_devices:
    # Closed-over host-CPU constants must not shadow non-CPU mesh/abstract
    # targets when tracing or sharding onto a virtual TPU/GPU mesh.
    if (
        (
            signals.has_abstract_or_sharding
            or signals.explicit_mesh_devices
            or signals.explicit_abstract_devices
        )
        and all(d.platform == "cpu" for d in signals.concrete_devices)
        and any(d.platform != "cpu" for d in mesh_or_abstract_targets)
    ):
      return mesh_or_abstract_targets
    return set(signals.concrete_devices)

  return mesh_or_abstract_targets


def _resolve_target_devices(
    ba: BoundArguments[Any, Any],
) -> Collection[jax.Device | jax.sharding.AbstractDevice]:
  """Resolves target concrete, virtual, or abstract devices for an op call."""
  devices = _resolve_devices_from_pytree(dict(ba.arguments))
  if not devices:
    return {backend.get_default_device()}

  if all(isinstance(d, jax.sharding.AbstractDevice) for d in devices):
    chips = {(d.platform, d.device_kind) for d in devices}
    core_counts = {d.num_cores for d in devices if isinstance(d.num_cores, int)}
    if len(chips) == 1 and len(core_counts) <= 1:
      platform, device_kind = next(iter(chips))
      default_device = backend.get_default_device()
      default_cores = getattr(
          default_device,
          "core_count" if default_device.platform == "gpu" else "num_cores",
          None,
      )
      if (
          default_device.platform == platform
          and default_device.device_kind == device_kind
          and (not core_counts or next(iter(core_counts)) == default_cores)
      ):
        return {default_device}
  return devices


def infer_devices(ba: BoundArguments[Any, Any]) -> set[jax.Device]:
  """Infers the devices from bound arguments."""
  return _infer_pytree_device_signals(
      dict(ba.arguments), concrete_only=True
  ).concrete_devices


def infer_device_kind_from_args(pytree: Any) -> DeviceKind | None:
  """Infers the target device kind from arguments or active mesh context."""
  devices = _resolve_devices_from_pytree(pytree)
  device_kinds = {d.device_kind for d in devices}
  if not device_kinds:
    return None
  if len(device_kinds) == 1:
    return device_kinds.pop()
  raise ValueError(f"Multiple device kinds found: {device_kinds}")


def infer_device_kind(ba: BoundArguments) -> DeviceKind | None:
  """Infers the device kind from bound arguments."""
  return infer_device_kind_from_args(dict(ba.arguments))


def _abstractify_leaf(x):
  if isinstance(x, batching.BatchedShapeDtype):
    return batching.BatchedShapeDtype(x.shape, x.dtype, vmap_axes=x.vmap_axes)
  if isinstance(x, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
    return jax.ShapeDtypeStruct(x.shape, x.dtype)
  if isinstance(x, (jax.sharding.Mesh, jax.sharding.AbstractMesh)):
    return jax.sharding.AbstractMesh(
        x.axis_sizes, x.axis_names, axis_types=x.axis_types
    )
  return x


def _abstractify(pytree):
  """Canonicalizes concrete arrays, sharded shapes, and meshes for cache keys."""
  return jax.tree.map(_abstractify_leaf, pytree)
