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
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
import contextlib
import contextvars
import copy
import dataclasses
import functools
import inspect
import re
import types
from typing import Any, ClassVar, Concatenate, Final, Literal, Self, cast, final, overload, override

from absl import logging
import immutabledict
import jax
from jax.experimental import hijax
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


@contextlib.contextmanager
def _maybe_abstract_mesh_context(
    abstract_mesh: jax.sharding.AbstractMesh | None,
) -> Iterator[None]:
  """Enters `abstract_mesh` if it sets a different non-empty mesh or device."""
  if (
      abstract_mesh is None
      or (abstract_mesh.empty and abstract_mesh.abstract_device is None)
      or jax.sharding.get_abstract_mesh() == abstract_mesh
  ):
    yield
    return
  with jax.sharding.use_abstract_mesh(abstract_mesh):
    yield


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
  fusible_argnames: ClassVar[tuple[str, ...] | None] = None

  config: C | None = None
  _: dataclasses.KW_ONLY
  bypass_device_check: bool = False
  # Per-op override for `tokamax.config.autotuning_cache_miss_fallback`
  # ('heuristics', 'autotune', or 'error'). When `None`, defers to the global
  # config (which defaults to 'heuristics').
  autotuning_cache_miss_fallback: AutotuningCacheMissFallback | None = None
  # Optional `jax.ad_checkpoint.checkpoint_name` tag applied to array leaves of
  # the forward output and VJP residuals.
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

    if not self.supports_symbolic_shapes:
      if shape.contains_symbolic_shape((args, kwargs)):
        raise NotImplementedError("This op does not support symbolic shapes.")

    ba = self.bind(*args, return_residuals=return_residuals, **kwargs)  # pyrefly: ignore[unexpected-keyword]

    devices = frozenset(infer_devices(ba))
    target_devices = frozenset(_resolve_target_devices(ba))
    propagate_bypass = self.bypass_device_check or _BYPASS_DEVICE_CHECK.get()
    if not (propagate_bypass or config_lib.cross_compile.value):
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

    if self.residual_checkpoint_name is not None and self.vjp is None:
      raise NotImplementedError(
          "`residual_checkpoint_name` requires `vjp` to be set."
      )
    restorer, arrays = _BoundArgumentsRestorer.from_bound_args(
        ba, exclude_kwargs=("return_residuals",)
    )
    prim = _OpPrimitive(
        self,
        tuple(map(jax.typeof, arrays)),
        restorer,
        return_residuals=bool(ba.kwargs["return_residuals"]),
        cache_miss_fallback=config_lib.autotuning_cache_miss_fallback.context_value,
        devices=devices,
        target_devices=target_devices,
        abstract_mesh=jax.sharding.get_abstract_mesh(),
        bypass_device_check=propagate_bypass,
    )
    out, residuals = prim(*arrays)
    return (out, residuals) if return_residuals else out

  def bind(
      self, *args: P.args, return_residuals: bool = False, **kwargs: P.kwargs  # pyrefly: ignore[bad-function-definition]
  ) -> "BoundArguments":
    """Binds the op to the given arguments."""
    sig = self._fwd_signature
    ba = sig.bind(*args, return_residuals=return_residuals, **kwargs)  # pyrefly: ignore[unexpected-keyword]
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

  def _abstract_eval(self, ba: "BoundArguments") -> Any:
    """Returns output shapes of the op."""
    restorer, array_avals = _BoundArgumentsRestorer.from_bound_args(
        ba, is_array=_is_abstract_array
    )
    arrays = tuple(map(_to_shape_dtype_struct, array_avals))

    def fwd_flat(arrays):
      ba_ = restorer(self, arrays)
      config = ba_.get_config(check_autotuning_cache=False)
      return self._fwd(*ba_.args, config=config, **ba_.kwargs)

    return jax.jit(fwd_flat).trace(arrays).out_avals

  def supported_on(self, device: jax.Device) -> bool:
    """Returns whether this op runs on the given device.

    Args:
      device: Target concrete `jax.Device` or (during AOT lowering)
        `jax.sharding.AbstractDevice`. Subclasses must guard concrete-only
        attributes such as `.compute_capability` or `.id`.
    """
    del device  # Unused.
    return True

  __pydantic_config__ = pydantic.ConfigDict(
      arbitrary_types_allowed=True, extra="forbid"
  )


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
    json_op = _strip_vjps(self.op.replace(config=config))
    json_ba = BoundArguments(json_op, _abstractify(dict(self.arguments)))
    return _tokamax_metadata(
        str(BOUND_ARGS_ADAPTER.dump_json(json_ba), "utf-8")
    )

  def _get_cache_miss_fallback(self) -> str:
    """Returns the validated autotuning cache-miss fallback policy."""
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
    return cache_miss_fallback

  def _lookup_config(
      self, *, check_autotuning_cache: bool = True
  ) -> tuple[C | None, C]:
    """Returns `(resolved_config, heuristics_config)` without autotuning."""
    if (config := self.op.config) is not None:
      return config, config

    if (heuristics_config := self.heuristics_config) is _NULL_CONFIG:
      return heuristics_config, heuristics_config

    if check_autotuning_cache:
      if (data := self.cached_autotuning_data) is not None and data.items():
        return data.fastest_config, heuristics_config

    return None, heuristics_config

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
    cache_miss_fallback = self._get_cache_miss_fallback()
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
    config, heuristics_config = self._lookup_config(
        check_autotuning_cache=check_autotuning_cache
    )
    if config is not None:
      return config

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
class _BoundArgumentsRestorer:
  """Restores arguments from a flattened list."""

  args_tree: jax.tree_util.PyTreeDef
  other_args: tuple[Any, ...]
  is_array_mask: tuple[bool, ...]

  @classmethod
  def from_bound_args(
      cls,
      ba: BoundArguments[Any, Any],
      is_array: Callable[[Any], bool] | None = None,
      *,
      exclude_kwargs: Sequence[str] = (),
  ) -> tuple["_BoundArgumentsRestorer", tuple[Any, ...]]:
    """Splits bound arguments into a restorer and a tuple of array leaves."""
    is_array = _is_array if is_array is None else is_array
    kwargs = ba.kwargs
    if exclude_kwargs:
      kwargs = {k: v for k, v in kwargs.items() if k not in exclude_kwargs}
    args_flat, args_tree = jax.tree.flatten((ba.args, kwargs))
    mask = tuple(map(is_array, args_flat))
    arrays = tuple(x for x, m in zip(args_flat, mask) if m)
    other = tuple(x for x, m in zip(args_flat, mask) if not m)
    return cls(args_tree, other, mask), arrays

  def __call__[C, K](
      self,
      op: Op[..., Any, Any, C, K],
      arrays: Sequence[Any],
      **extra_kwargs: Any,
  ) -> BoundArguments[C, K]:
    arrays_iter = iter(arrays)
    other_iter = iter(self.other_args)
    flat = [
        next(arrays_iter) if is_arr else next(other_iter)
        for is_arr in self.is_array_mask
    ]
    args, kwargs = self.args_tree.unflatten(flat)
    ba = op._fwd_signature.bind(*args, **(kwargs | extra_kwargs))
    return BoundArguments(op, ba.arguments)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ConvertedClosure[**P, T]:
  """A closure converted to a pure function and closed arguments."""

  f: Callable[..., T] = dataclasses.field(metadata=dict(static=True))
  closure_args: tuple[Any, ...] | None
  default_args: tuple[Any, ...] | None
  default_kwarg_names: tuple[str, ...] | None = dataclasses.field(
      metadata=dict(static=True)
  )
  default_kwarg_values: tuple[Any, ...] | None

  @property
  def __wrapped__(self) -> Callable[..., T]:
    return self.f

  def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
    assert inspect.isfunction(self.f)

    if (closure := self.closure_args) is not None:
      closure = tuple(types.CellType(v) for v in self.closure_args)

    f_closure = types.FunctionType(
        self.f.__code__,
        self.f.__globals__,
        self.f.__name__,
        self.default_args,
        closure=closure,
    )
    if self.default_kwarg_names is not None:
      assert self.default_kwarg_values is not None
      f_closure.__kwdefaults__ = dict(
          zip(self.default_kwarg_names, self.default_kwarg_values, strict=True)
      )
    return f_closure(*args, **kwargs)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ConvertedPartial[**P, T]:
  """A `functools.partial` converted to a PyTree including `func`."""

  func: Callable[..., T]
  args: tuple[Any, ...]
  keyword_names: tuple[str, ...] = dataclasses.field(metadata=dict(static=True))
  keyword_values: tuple[Any, ...]

  @property
  def __wrapped__(self) -> Callable[..., T]:
    return self.func

  def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
    keywords = dict(zip(self.keyword_names, self.keyword_values, strict=True))
    return self.func(*self.args, *args, **(keywords | kwargs))


def _convert_nested(x: Any, seen: frozenset[int]) -> Any:
  def convert_leaf(leaf: Any) -> Any:
    if isinstance(leaf, functools.partial) or inspect.isfunction(leaf):
      return _convert_closure(leaf, seen)
    return leaf

  return jax.tree.map(
      convert_leaf, x, is_leaf=lambda v: isinstance(v, functools.partial)
  )


def _convert_closure(f: Any, seen: frozenset[int]) -> Any:
  """Recursively converts `f` and any nested closures/partials."""
  if id(f) in seen:
    return f
  seen = seen | {id(f)}
  if isinstance(f, functools.partial):
    keywords = _convert_nested(f.keywords or {}, seen)
    return _ConvertedPartial(
        _convert_closure(f.func, seen),
        _convert_nested(f.args, seen),
        tuple(keywords.keys()),
        tuple(keywords.values()),
    )
  if not inspect.isfunction(f):
    return f

  if f.__closure__ is None:
    if f.__defaults__ is None and f.__kwdefaults__ is None:
      return f
    closure_args = ()
  else:
    closure_args = _convert_nested(
        tuple(cell.cell_contents for cell in f.__closure__), seen
    )

  default_args = _convert_nested(f.__defaults__, seen)
  if f.__kwdefaults__ is None:
    default_kwarg_names = None
    default_kwarg_values = None
  else:
    default_kwarg_names = tuple(f.__kwdefaults__.keys())
    default_kwarg_values = _convert_nested(
        tuple(f.__kwdefaults__.values()), seen
    )

  return _ConvertedClosure(
      f, closure_args, default_args, default_kwarg_names, default_kwarg_values
  )


def convert_closure[**P, T](f: Callable[P, T]) -> Callable[P, T]:
  """Converts a closure to a `_ConvertedClosure` with explicit arguments."""
  return _convert_closure(f, frozenset())


def _strip_vjps(x: Any) -> Any:
  if isinstance(x, Op):
    kwargs = {}
    if x.vjp is not None:
      kwargs["vjp"] = None
    if x.residual_checkpoint_name is not None:
      kwargs["residual_checkpoint_name"] = None
    if hasattr(x, "impl") and x.impl is not None:
      kwargs["impl"] = _strip_vjps(x.impl)
    return x.replace(**kwargs) if kwargs else x
  return x


def _fallback_context(
    op: Op[..., Any, Any, Any, Any], cache_miss_fallback: str | None
) -> contextlib.AbstractContextManager[None]:
  fallback = op.autotuning_cache_miss_fallback or cache_miss_fallback
  if fallback is None:
    return contextlib.nullcontext()
  return config_lib.autotuning_cache_miss_fallback(fallback)


@contextlib.contextmanager
def _op_context(
    op: Op[..., Any, Any, Any, Any],
    cache_miss_fallback: str | None,
    devices: frozenset[jax.Device],
    target_devices: frozenset[jax.Device | jax.sharding.AbstractDevice],
    abstract_mesh: jax.sharding.AbstractMesh | None,
    bypass_device_check: bool,
) -> Iterator[None]:
  """Enters fallback, device, abstract-mesh, and bypass contexts."""
  with (
      _fallback_context(op, cache_miss_fallback),
      _with_inferred_devices(devices),
      _with_target_devices(target_devices),
      _maybe_abstract_mesh_context(abstract_mesh),
      device_context.abstract_device_context(target_devices),
      _maybe_bypass_context(bypass_device_check),
  ):
    yield


def _canonicalize_grad_leaf(arg: Any, grad: Any) -> Any:
  if (
      _is_array(arg)
      and jax.typeof(arg).to_ct_aval().dtype == jax.dtypes.float0
  ):
    return hijax.Zero(jax.typeof(arg).to_ct_aval())
  return grad


def _arg_grads_leaves(arg: Any, grad: Any) -> list[Any]:
  """Extracts flat cotangent leaves for `arg`, validating `grad`'s structure."""
  arg_leaves, arg_tree = jax.tree.flatten(arg)
  if grad is None:
    return [
        hijax.Zero(jax.typeof(x).to_ct_aval())
        for x in arg_leaves
        if _is_array(x)
    ]
  grad_leaves, grad_tree = jax.tree.flatten(grad, is_leaf=batching.is_zero)
  if grad_tree != arg_tree:
    raise ValueError(
        f"VJP gradient pytree structure {grad_tree} does not match argument"
        f" pytree structure {arg_tree}."
    )
  return [
      _canonicalize_grad_leaf(a, g)
      for a, g in zip(arg_leaves, grad_leaves, strict=True)
      if _is_array(a)
  ]


def _get_abstract_config(ba: BoundArguments[Any, Any]) -> Any:
  """Resolves the op config without running online autotuning."""
  config, heuristics_config = ba._lookup_config()  # pylint: disable=protected-access
  if config is not None:
    return config
  if ba._get_cache_miss_fallback() == "heuristics":  # pylint: disable=protected-access
    return heuristics_config
  raise batching.AbstractExpandFallbackError


class _OpPrimitive[T, R](batching.ExpandWithVmapData):
  """`Op` primitive to capture the batch environment and handle VJPs."""

  skip_linearization_on_zero_tangents = True
  op: Op[..., T, R, Any, Any]
  restorer: _BoundArgumentsRestorer
  return_residuals: bool
  cache_miss_fallback: str | None
  devices: frozenset[jax.Device]
  target_devices: frozenset[jax.Device | jax.sharding.AbstractDevice]
  abstract_mesh: jax.sharding.AbstractMesh | None
  bypass_device_check: bool

  def __init__(
      self,
      op: Op[..., T, R, Any, Any],
      in_avals: tuple[Any, ...],
      restorer: _BoundArgumentsRestorer,
      *,
      return_residuals: bool = False,
      cache_miss_fallback: str | None = None,
      devices: frozenset[jax.Device] = frozenset(),
      target_devices: frozenset[
          jax.Device | jax.sharding.AbstractDevice
      ] = frozenset(),
      abstract_mesh: jax.sharding.AbstractMesh | None = None,
      bypass_device_check: bool = False,
  ):
    self.in_avals = in_avals
    self.params = dict(
        op=op,
        restorer=restorer,
        return_residuals=return_residuals,
        cache_miss_fallback=cache_miss_fallback,
        devices=devices,
        target_devices=target_devices,
        abstract_mesh=abstract_mesh,
        bypass_device_check=bypass_device_check,
    )
    with _op_context(
        op,
        cache_miss_fallback,
        devices,
        target_devices,
        abstract_mesh,
        bypass_device_check,
    ):
      ba = restorer(op, in_avals, return_residuals=return_residuals)
      self.out_aval = op._abstract_eval(ba)  # pylint: disable=protected-access
    super().__init__()

  def _bind_args(self, arrays: Sequence[Any]) -> BoundArguments[Any, Any]:
    return self.restorer(
        self.op, arrays, return_residuals=self.return_residuals
    )

  def _bind_batched_args(
      self, vmap_data, args: Sequence[Any]
  ) -> BoundArguments[Any, Any]:
    batched_args = tuple(
        batching.BatchedShapeDtype(x.shape, x.dtype, ()) for x in args
    )
    for axis_data, dims in vmap_data:
      if all(d is None for d in dims):
        continue
      size = axis_data.size
      batched_args = tuple(
          batching.BatchedShapeDtype(
              x.shape, x.dtype, (*x.vmap_axes, None if d is None else (d, size))
          )
          for x, d in zip(batched_args, dims, strict=True)
      )
    return self._bind_args(batched_args)

  @override
  def _context(self) -> contextlib.AbstractContextManager[None]:
    return _op_context(
        self.op,
        self.cache_miss_fallback,
        self.devices,
        self.target_devices,
        self.abstract_mesh,
        self.bypass_device_check,
    )

  @override
  def _pin_for_abstract_expand(self, outer_vmap_data) -> Self:
    if self.op.config is not None:
      return self
    vmap_data = (*outer_vmap_data, *self.vmap_data)
    unbatched_avals = self.in_avals
    for axis_data, dims in self.vmap_data:
      map_aval = functools.partial(jax._src.core.mapped_aval, axis_data.size)  # pylint: disable=protected-access
      unbatched_avals = tuple(
          a if d is None else map_aval(d, a)
          for a, d in zip(unbatched_avals, dims, strict=True)
      )
    ba_batched = self._bind_batched_args(vmap_data, unbatched_avals)
    with self._context():
      config = _get_abstract_config(ba_batched)
    if config is _NULL_CONFIG:
      return self
    prim = copy.copy(self)
    prim.params = dict(
        self.params, op=self.op.replace(config=config, vjp=self.op.vjp)
    )
    hijax.HiPrim.__init__(prim)
    return prim

  @override
  def expand_with_vmap_data(self, vmap_data, *args) -> tuple[T, R | None]:
    # We first bind the batched args to get the config (as we need vmap axes).
    ba_batched = self._bind_batched_args(vmap_data, args)
    ba = self._bind_args(args)
    with self._context():
      config = ba_batched.default_config
      with ba_batched._tokamax_metadata(config):  # pylint: disable=protected-access
        out, residuals = self.op._fwd(*ba.args, config=config, **ba.kwargs)  # pylint: disable=protected-access
    return out, (None if self.out_aval[1] is None else residuals)

  @override
  def _abstract_expand_with_vmap_data(
      self, vmap_data, *args
  ) -> tuple[T, R | None]:
    ba_batched = self._bind_batched_args(vmap_data, args)
    ba = self._bind_args(args)
    with self._context():
      config = _get_abstract_config(ba_batched)
      out, residuals = self.op._fwd(*ba.args, config=config, **ba.kwargs)  # pylint: disable=protected-access
    return out, (None if self.out_aval[1] is None else residuals)

  @override
  def vjp_fwd(self, nzs_in, *args) -> tuple[tuple[T, R], Any]:
    if self.op.vjp is None:
      return batching.vjp_from_expand[0](self, nzs_in, *args)

    out, residuals = self._as_fwd_prim()(*args)
    if self.return_residuals:
      ret = (out, residuals)
    else:
      ret = (out, jax.tree.map(jnp.zeros_like, self.out_aval[1]))
    if (name := self.op.residual_checkpoint_name) is not None:

      def tag(x):
        if _is_array(x):
          return jax.ad_checkpoint.checkpoint_name(x, name=name)
        return x

      out = jax.tree.map(tag, out)
      residuals = jax.tree.map(tag, residuals)
      if self.return_residuals:
        ret = (out, residuals)
      else:
        ret = (out, ret[1])
    return ret, (args, out, residuals)

  @override
  def remat(self, trace, *args):
    if (
        not trace.custom_vjp_rules
        or self.op.vjp is None
        or self.op.residual_checkpoint_name is None
    ):
      return super().remat(trace, *args)
    nzs_in = jax.tree.unflatten(self.in_tree, [True] * self.in_tree.num_leaves)
    fwd = functools.partial(self.vjp_fwd, nzs_in)
    (out, _), rem_ = jax._src.interpreters.remat.remat_transform(  # pylint: disable=protected-access
        trace.policy, fwd, *args, custom_vjp_rules=False
    )
    res, rem_fn = tuple(rem_.args[0]), rem_.func

    @jax.custom_vjp
    def rem(r, *a):
      del r
      return self(*a)

    def rem_fwd(r, *a):
      rem_out, vjp_res = rem_fn(r, *a)
      return rem_out, (r, vjp_res)

    def rem_bwd(res_pair, outgrad):
      r, vjp_res = res_pair

      def zero_like(x):
        if jnp.issubdtype(x.dtype, jnp.inexact):
          return jnp.zeros_like(x)
        return np.zeros(x.shape, jax.dtypes.float0)

      res_zeros = jax.tree.map(zero_like, r)
      in_cts = batching.to_array(self.vjp_bwd_retval(vjp_res, outgrad))
      return (res_zeros, *in_cts)

    rem.defvjp(rem_fwd, rem_bwd)
    return out, res, rem

  @override
  def vjp_bwd_retval(self, res, outgrad) -> tuple[Any, ...]:
    if self.op.vjp is None:
      with self._context():
        return batching.vjp_from_expand[1](self, res, outgrad)
    return super().vjp_bwd_retval(res, outgrad)

  @override
  def vjp_bwd_retval_with_vmap_data(
      self, vmap_data, res, outgrad
  ) -> tuple[Any, ...]:
    del vmap_data
    assert self.op.vjp is not None
    args, out, residuals = res
    dout = batching.to_array(outgrad[0])
    ba = self._bind_args(args)
    kwargs = ba.kwargs
    kwargs.pop("return_residuals")
    with self._context():
      grads = self.op.vjp(residuals, out, dout, *ba.args, **kwargs)

    # We allow the VJP function to return either a tuple of gradients for
    # the positional args, or a dict mapping arg names to gradients.
    sig = self.op._fwd_signature  # pylint: disable=protected-access
    if isinstance(grads, dict):
      grads_ba = sig.bind_partial(**grads)
      in_ba = sig.bind_partial(*ba.args, **kwargs)
      for k, param in sig.parameters.items():
        if k in in_ba.arguments and k not in grads_ba.arguments:
          if param.kind == inspect.Parameter.VAR_KEYWORD:
            grads_ba.arguments[k] = {}
          elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            grads_ba.arguments[k] = (None,) * len(in_ba.arguments[k])
          else:
            grads_ba.arguments[k] = None
    else:
      grads_ba = sig.bind_partial(*grads)

    dargs = [
        _arg_grads_leaves(a, g)
        for a, g in zip(ba.args, grads_ba.args, strict=True)
    ]
    dkwargs = {
        k: _arg_grads_leaves(v, grads_ba.kwargs.get(k))
        for k, v in kwargs.items()
    }
    return tuple(jax.tree.leaves((dargs, dkwargs), is_leaf=batching.is_zero))

  @override
  def batch_dim_rule(self, axis_data, in_dims):
    out_dim = None if all(d is None for d in jax.tree.leaves(in_dims)) else 0
    return jax.tree.map(lambda _: out_dim, self.out_aval)

  @override
  def res_batch_dim_rule(self, axis_data, in_dims):
    out_dim = None if all(d is None for d in jax.tree.leaves(in_dims)) else 0
    return (in_dims, out_dim, out_dim)

  @override
  def jvp(self, primals, tangents) -> tuple[tuple[T, R], tuple[T, R]]:
    if self.op.vjp is None:
      with self._context():
        return batching.jvp_from_expand(self, primals, tangents)
    primals = batching.to_array(primals)

    def to_tangent(aval, tangent):
      if (
          batching.is_zero(tangent)
          or getattr(tangent, "dtype", None) == jax.dtypes.float0
      ):
        return hijax.Zero(aval.to_tangent_aval())
      return tangent

    tangents_flat = [
        to_tangent(a, t)
        for a, t in zip(
            self.in_avals_flat,
            self.in_tree.flatten_up_to(tangents),
            strict=True,
        )
    ]
    nzs_in_flat = [not batching.is_zero(t) for t in tangents_flat]
    if not any(nzs_in_flat):
      primals_out = self(*primals)
      tangents_out_flat = [
          hijax.Zero(a.to_tangent_aval()) for a in self.out_avals_flat
      ]
      return primals_out, jax.tree.unflatten(self.out_tree, tangents_out_flat)
    nzs_in = jax.tree.unflatten(self.in_tree, nzs_in_flat)
    primals_out, residuals = self.vjp_fwd(nzs_in, *primals)
    nzs_out_flat = [
        a.to_tangent_aval().dtype != jax.dtypes.float0
        for a in self.out_avals_flat
    ]
    tangents_out_flat = jax._src.hijax.fake_linear_op(  # pylint: disable=protected-access
        self, nzs_in_flat, nzs_out_flat, residuals, None, *tangents_flat
    )
    return primals_out, jax.tree.unflatten(self.out_tree, tangents_out_flat)

  lin, linearized = hijax.linearize_from_jvp

  @override
  def transpose(self, out_ct, *args):
    if self.op.vjp is None:
      with self._context():
        batching.transpose_from_expand(self, out_ct, *args)
      return
    super().transpose(out_ct, *args)

  @override
  def dce(self, used_outs, live_ins):
    del live_ins
    used_primals, used_res = used_outs
    if any(jax.tree.leaves(used_res)):
      return True, (True, True), self
    elif any(jax.tree.leaves(used_primals)):
      if self.out_aval[1] is None:
        return True, (True, False), self
      prim = copy.copy(self)
      prim.params = dict(self.params, return_residuals=False)
      prim.out_aval = (self.out_aval[0], None)
      if self._vmap_out_dims:
        prim._vmap_out_dims = tuple((d[0], None) for d in self._vmap_out_dims)  # pylint: disable=protected-access
        n = jax.tree.structure(self.out_aval[0]).num_leaves
        prim._vmap_out_dims_flat = tuple(  # pylint: disable=protected-access
            d[:n] for d in self._vmap_out_dims_flat
        )
        prim.params["_vmap_out_dims_flat"] = prim._vmap_out_dims_flat  # pylint: disable=protected-access
      hijax.HiPrim.__init__(prim)
      return True, (True, False), prim
    else:
      return False, (False, False), None

  def _as_fwd_prim(self) -> "_OpPrimitive[T, R]":
    fwd_op = self.op.replace(vjp=None, residual_checkpoint_name=None)
    if self.return_residuals:
      prim = copy.copy(self)
      prim.params = dict(self.params, op=fwd_op)
      hijax.HiPrim.__init__(prim)
      return prim
    in_avals = self.in_avals
    for axis_data, dims in self.vmap_data:
      map_aval = functools.partial(jax._src.core.mapped_aval, axis_data.size)  # pylint: disable=protected-access
      in_avals = tuple(
          a if d is None else map_aval(d, a)
          for a, d in zip(in_avals, dims, strict=True)
      )
    prim = _OpPrimitive(
        fwd_op,
        in_avals,
        self.restorer,
        return_residuals=True,
        cache_miss_fallback=self.cache_miss_fallback,
        devices=self.devices,
        target_devices=self.target_devices,
        abstract_mesh=self.abstract_mesh,
        bypass_device_check=self.bypass_device_check,
    )
    for axis_data, dims in reversed(self.vmap_data):
      prim, _ = prim.batch_prim(axis_data, dims)
    return prim


@functools.lru_cache
def _get_arg_spec_adapter(op: Op) -> pydantic_lib.TypeAdapter[dict[str, Any]]:
  spec = pydantic_lib.get_arg_spec_model(f"{type(op).__name__}Spec", op._fwd_signature)  # pylint: disable=protected-access
  return pydantic_lib.get_adapter(spec)  # pyrefly: ignore[bad-return]


BOUND_ARGS_ADAPTER = pydantic.TypeAdapter(BoundArguments)


_INFERRED_DEVICES: contextvars.ContextVar[frozenset[jax.Device] | None] = (
    contextvars.ContextVar("_INFERRED_DEVICES", default=None)
)
_TARGET_DEVICES: contextvars.ContextVar[
    frozenset[jax.Device | jax.sharding.AbstractDevice] | None
] = contextvars.ContextVar("_TARGET_DEVICES", default=None)


@contextlib.contextmanager
def _with_inferred_devices(devices: frozenset[jax.Device]):
  if not devices:
    yield
    return
  token = _INFERRED_DEVICES.set(devices)
  try:
    yield
  finally:
    _INFERRED_DEVICES.reset(token)


@contextlib.contextmanager
def _with_target_devices(
    devices: frozenset[jax.Device | jax.sharding.AbstractDevice],
):
  if not devices:
    yield
    return
  token = _TARGET_DEVICES.set(devices)
  try:
    yield
  finally:
    _TARGET_DEVICES.reset(token)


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

  if mesh_or_abstract_targets:
    return mesh_or_abstract_targets
  if ctx_devices := _TARGET_DEVICES.get():
    return set(ctx_devices)
  return set()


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
  devices = _infer_pytree_device_signals(
      dict(ba.arguments), concrete_only=True
  ).concrete_devices
  if not devices and (ctx_devices := _INFERRED_DEVICES.get()):
    devices = set(ctx_devices)
  return devices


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


def _to_shape_dtype_struct(x: Any) -> jax.ShapeDtypeStruct:
  """Converts a `ShapedArray` or array-like to `ShapeDtypeStruct`."""
  if type(x) is jax.ShapeDtypeStruct:  # pylint: disable=unidiomatic-typecheck
    return x
  if isinstance(x, jax.ShapeDtypeStruct):
    return jax.ShapeDtypeStruct(
        x.shape,
        x.dtype,
        sharding=x.sharding,
        weak_type=x.weak_type,
        manual_axis_type=x.manual_axis_type,
    )
  if isinstance(x, jax.Array):
    x = jax.typeof(x)
  if isinstance(x, jax.core.ShapedArray):
    sharding = None if x.sharding.mesh.empty else x.sharding
    manual_axis_type = None if x.mat.empty else x.mat
    return jax.ShapeDtypeStruct(
        x.shape,
        x.dtype,
        sharding=sharding,
        weak_type=x.weak_type,
        manual_axis_type=manual_axis_type,
        _memory_space=x.memory_space,
    )
  return jax.ShapeDtypeStruct(x.shape, x.dtype)


def _is_abstract_array(x: Any) -> bool:
  return isinstance(
      x, (jax.core.ShapedArray, jax.ShapeDtypeStruct, jax.Array, np.ndarray)
  )


def _is_array(x: Any) -> bool:
  return isinstance(x, (jax.Array, np.ndarray))


def _abstractify_leaf(x):
  if isinstance(x, batching.BatchedShapeDtype):
    return batching.BatchedShapeDtype(x.shape, x.dtype, vmap_axes=x.vmap_axes)
  if isinstance(
      x, (jax.Array, np.ndarray, jax.ShapeDtypeStruct, jax.core.ShapedArray)
  ):
    return jax.ShapeDtypeStruct(x.shape, x.dtype)
  if isinstance(x, (jax.sharding.Mesh, jax.sharding.AbstractMesh)):
    return jax.sharding.AbstractMesh(
        x.axis_sizes, x.axis_names, axis_types=x.axis_types
    )
  return x


def _abstractify(pytree):
  """Canonicalizes concrete arrays, sharded shapes, and meshes for cache keys."""
  return jax.tree.map(_abstractify_leaf, pytree)
