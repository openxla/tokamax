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
"""Pydantic types and utilities."""
from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import enum
import functools
import inspect
import re
import types
import typing
from typing import Annotated, Any, TypeAliasType, TypedDict, Union

import immutabledict
import jax
from jax.experimental.pallas import fuser
import jaxtyping
import ml_dtypes
import numpy as np
import pydantic
import pydantic_core
from pydantic_core import core_schema as cs
from tokamax._src import batching


def _int_power_of_two(n: int) -> int:
  if (n & (n - 1)) != 0:
    raise ValueError(f'Integer is not a power of two: {n}')
  return n


PowerOfTwo = Annotated[
    pydantic.PositiveInt, pydantic.AfterValidator(_int_power_of_two)
]


def _validate_np_dtype(x) -> np.dtype:
  return x if isinstance(x, np.dtype) else np.dtype(x)


def _serialize_np_dtype(dtype) -> str:
  try:
    return dtype.name
  except AttributeError:
    return getattr(dtype, '__name__', str(dtype))


type NumpyDtype = Annotated[
    np.dtype,
    pydantic.PlainValidator(_validate_np_dtype),
    pydantic.PlainSerializer(_serialize_np_dtype),
]


if not typing.TYPE_CHECKING:
  # `ImportString._serialize` has a bug where it returns `None` for
  # types that have a `.name` attribute, so we patch it here
  # (https://github.com/pydantic/pydantic/issues/12218).
  _ORIG_IMPORT_STRING_SERIALIZE = pydantic.ImportString._serialize  # pylint: disable=protected-access

  def _serialize(v: Any) -> str:
    while True:
      if (fun := getattr(v, '_fun', None)) is not None:
        v = fun
      elif (wrapped := getattr(v, '__wrapped__', None)) is not None:
        v = wrapped
      elif isinstance(v, functools.partial):
        v = v.func
      elif not isinstance(v, type) and hasattr(v, '__getstate__'):
        state = v.__getstate__()
        if isinstance(state, dict) and (fun := state.get('fun')) is not None:
          v = fun
        else:
          break
      else:
        break
    if isinstance((data := _ORIG_IMPORT_STRING_SERIALIZE(v)), str):
      return data
    if (module := getattr(v, '__module__', None)) is not None:
      if name := getattr(v, '__qualname__', getattr(v, '__name__', None)):
        return f'{module}.{name}'
    return str(v)

  pydantic.ImportString._serialize = _serialize  # pylint: disable=protected-access


def annotate(ty: Any) -> Any:
  """Annotates types with serializers and validators, as necessary."""
  # Move `str` to the end of the union.
  if ty == jax.typing.DTypeLike:
    ty = type[Any] | np.dtype | str
  elif ty == jax.typing.DTypeLike | None:
    ty = type[Any] | np.dtype | str | None

  if isinstance(ty, type):
    if issubclass(ty, jaxtyping.AbstractArray):
      ty = ty.array_type
    if issubclass(
        ty, (jax.Array, np.ndarray, jax.ShapeDtypeStruct, jax.core.ShapedArray)
    ):
      return Annotated[ty, ShapeDtype]
    if issubclass(ty, enum.Enum):
      return Annotated[ty, EnumByName]
    if issubclass(ty, np.dtype):
      return NumpyDtype
    if issubclass(ty, (jax.sharding.Mesh, jax.sharding.AbstractMesh)):
      return Annotated[ty, MeshShape]

  origin = typing.get_origin(ty) or ty
  if hasattr(origin, '__get_pydantic_core_schema__'):
    return ty
  if isinstance(ty, TypeAliasType):
    return TypeAliasType(
        ty.__name__, annotate(ty.__value__), type_params=ty.__type_params__
    )
  if origin is Annotated:
    return Annotated[annotate(ty.__origin__), *ty.__metadata__]  # pyrefly: ignore[invalid-annotation]
  if origin is Union or isinstance(ty, types.UnionType):
    return Union[tuple(map(annotate, typing.get_args(ty)))]  # pyrefly: ignore[invalid-annotation]
  if origin is tuple:
    return tuple[tuple(map(annotate, typing.get_args(ty)))]  # pyrefly: ignore[invalid-annotation]
  if origin in (type, Callable):
    return pydantic.ImportString[ty]
  if origin is Mapping:
    # Allow `immutabledict` to be serialized as a `Mapping`.
    return Annotated[
        ty,
        pydantic.AfterValidator(lambda d: immutabledict.immutabledict(d)),  # pylint: disable=unnecessary-lambda
        pydantic.WrapSerializer(lambda d, handler: handler(dict(d))),
    ]
  if origin is Sequence:
    return Annotated[ty, pydantic.AfterValidator(tuple)]
  if origin is Collection:
    seq_ty = Sequence[tuple(map(annotate, typing.get_args(ty)))]  # pyrefly: ignore[invalid-annotation]
    return Annotated[
        ty,
        pydantic.GetPydanticSchema(lambda _, h: h(seq_ty)),
        pydantic.AfterValidator(tuple),
    ]
  if origin is fuser.Fusion:
    # TODO: Add support for serializing `Fusion`s.
    return Annotated[ty, pydantic.PlainSerializer(str, return_type=str)]
  if origin is jax.sharding.ManualAxisType:
    def _parse_manual_axis_type(v: Any) -> Any:
      if isinstance(v, jax.sharding.ManualAxisType):
        return v
      if isinstance(v, dict):
        v = {k: frozenset(val) for k, val in v.items()}
        return jax.sharding.ManualAxisType(**v)  # pyrefly: ignore[bad-argument-type]
      return v

    return Annotated[
        ty,
        pydantic.PlainSerializer(
            lambda x: dict(
                varying=list(x.varying),
                unreduced=list(x.unreduced),
                reduced=list(x.reduced),
            ),
            return_type=dict,
        ),
        pydantic.BeforeValidator(_parse_manual_axis_type),
    ]
  if dataclasses.is_dataclass(origin):
    return Annotated[ty, Dataclass]

  return ty


class TypeAdapter[T]:
  """`TypeAdapter` where serialization info is be passed to `dump_python`.

  The `mode` and `round_trip` attributes from the `SerializationInfo` are
  forwarded to the `dump_python` method of the underlying `TypeAdapter`.
  """

  def __init__(self, type: type[T]):
    self._impl = pydantic.TypeAdapter(type)

  def dump_json(self, instance: T, /, **kwargs) -> bytes:
    return self._impl.dump_json(instance, **kwargs)

  def dump_python(
      self, instance: T, /, info: pydantic.SerializationInfo, **kwargs
  ) -> Any:
    kwargs.setdefault('mode', info.mode)
    kwargs.setdefault('round_trip', info.round_trip)
    return self._impl.dump_python(instance, **kwargs)

  def validate_python(self, object: Any, /) -> T:
    return self._impl.validate_python(object)

  def validate_json(
      self, data: str | bytes | bytearray, /, **kwargs
  ) -> T:
    return self._impl.validate_json(data, **kwargs)


get_adapter = functools.lru_cache(TypeAdapter)


class AnyInstanceOf[T]:
  """Annotates a type, allowing serialization of any instance of the given type.

  The value is serialized with the type name, allowing it to be deserialized
  as the corresponding type.
  """

  def __class_getitem__(cls, item: type[T]) -> type[T]:
    return typing.cast(type[T], Annotated[item, cls()])

  @classmethod
  def __get_pydantic_core_schema__(cls, source, handler):
    assert source is not cls
    type_schema = handler.generate_schema(pydantic.ImportString[type])
    dict_schema = cs.typed_dict_schema(
        dict(__type=cs.typed_dict_field(type_schema)), extra_behavior='allow'
    )

    def serialize(value, handler, info) -> dict[str, Any]:
      data = get_adapter(annotate(type(value))).dump_python(value, info)
      return dict(__type=handler(type(value))) | data

    def validate(value: dict[str, Any]) -> Any:
      return get_adapter(annotate(value.pop('__type'))).validate_python(value)

    to_cls_schema = cs.no_info_plain_validator_function(validate)
    from_dict_schema = cs.chain_schema([dict_schema, to_cls_schema])
    return cs.union_schema(
        [cs.is_instance_schema(source), from_dict_schema],
        serialization=cs.wrap_serializer_function_ser_schema(
            serialize, info_arg=True, schema=type_schema
        ),
    )


class Dataclass:
  """Annotates the fields of a dataclass."""

  @classmethod
  def __get_pydantic_core_schema__(cls, source, handler):
    schema = handler.resolve_ref_schema(handler(source))
    assert schema['type'] == 'dataclass'
    args_schema = schema['schema']
    assert args_schema['type'] == 'dataclass-args'
    args_schema['extra_behavior'] = 'forbid'

    origin = typing.get_origin(source) or source
    hints = typing.get_type_hints(origin, include_extras=True)
    for field in args_schema['fields']:
      assert field['type'] == 'dataclass-field'
      ty = hints[field['name']]
      if (annotated_ty := annotate(ty)) != ty:
        if field['schema']['type'] == 'default':  # Retain default values.
          field = field['schema']
        field['schema'] = handler.generate_schema(annotated_ty)
    return schema


# Use the enum name, rather than the value, for serialization. This improves the
# readability of the JSON, and disambiguates enums within a union.
EnumByName = pydantic.GetPydanticSchema(
    lambda ty, _handler: cs.no_info_wrap_validator_function(
        lambda v, handler: (v if isinstance(v, ty) else ty[handler(v)]),
        cs.literal_schema(list(ty.__members__)),
        serialization=cs.plain_serializer_function_ser_schema(
            lambda e: e.name, when_used='json'
        ),
    )
)


class MeshShape:
  """Serializes `jax.sharding.Mesh`es to their abstract shape.

  Only the axis names, sizes and types are serialized, so (like arrays, which
  deserialize to `jax.ShapeDtypeStruct`s) meshes deserialize to
  `jax.sharding.AbstractMesh`es.
  """

  @classmethod
  def __get_pydantic_core_schema__(cls, source, handler):
    del handler  # Unused.
    assert issubclass(source, (jax.sharding.Mesh, jax.sharding.AbstractMesh))

    def serialize(mesh, info) -> Any:
      if info.mode == 'python':
        return mesh
      return dict(
          axis_names=list(mesh.axis_names),
          axis_sizes=list(mesh.axis_sizes),
          axis_types=[t.name for t in mesh.axis_types],
      )

    def to_abstract_mesh(value: dict[str, Any]) -> jax.sharding.AbstractMesh:
      axis_types = tuple(jax.sharding.AxisType[t] for t in value['axis_types'])
      return jax.sharding.AbstractMesh(
          tuple(value['axis_sizes']),
          tuple(value['axis_names']),
          axis_types=axis_types,
      )

    list_field = lambda s: cs.typed_dict_field(cs.list_schema(s))
    dict_schema = cs.typed_dict_schema(
        dict(
            axis_names=list_field(cs.str_schema()),
            axis_sizes=list_field(cs.int_schema()),
            axis_types=list_field(cs.str_schema()),
        ),
        extra_behavior='forbid',
    )
    from_dict_schema = cs.chain_schema(
        [dict_schema, cs.no_info_plain_validator_function(to_abstract_mesh)]
    )
    return cs.json_or_python_schema(
        json_schema=from_dict_schema,
        python_schema=cs.union_schema([
            cs.is_instance_schema(jax.sharding.Mesh),
            cs.is_instance_schema(jax.sharding.AbstractMesh),
            from_dict_schema,
        ]),
        serialization=cs.plain_serializer_function_ser_schema(
            serialize, info_arg=True
        ),
    )


class ShapeDtype:
  """Serializes `jax.Array`-like types to an abstract representation."""

  PATTERN = re.compile(r'(.*?)(\[.*?\])(\{vmap_axes=(\[.*\])\})?$')
  SHORT_DTYPE_NAMES_MAP = immutabledict.immutabledict(
      bool=bool,
      **(dict(i1=ml_dtypes.int1) if hasattr(ml_dtypes, 'int1') else {}),
      i2=ml_dtypes.int2,
      i4=ml_dtypes.int4,
      i8=np.int8,
      i16=np.int16,
      i32=np.int32,
      i64=np.int64,
      **(dict(u1=ml_dtypes.uint1) if hasattr(ml_dtypes, 'uint1') else {}),
      u2=ml_dtypes.uint2,
      u4=ml_dtypes.uint4,
      u8=np.uint8,
      u16=np.uint16,
      u32=np.uint32,
      u64=np.uint64,
      f16=np.float16,
      f32=np.float32,
      f64=np.float64,
      bf16=ml_dtypes.bfloat16,
      f4_e2m1fn=ml_dtypes.float4_e2m1fn,
      f6_e2m3fn=ml_dtypes.float6_e2m3fn,
      f6_e3m2fn=ml_dtypes.float6_e3m2fn,
      f8_e3m4=ml_dtypes.float8_e3m4,
      f8_e4m3=ml_dtypes.float8_e4m3,
      f8_e8m0fnu=ml_dtypes.float8_e8m0fnu,
      f8_e4m3b11fnuz=ml_dtypes.float8_e4m3b11fnuz,
      f8_e4m3fn=ml_dtypes.float8_e4m3fn,
      f8_e4m3fnuz=ml_dtypes.float8_e4m3fnuz,
      f8_e5m2=ml_dtypes.float8_e5m2,
      f8_e5m2fnuz=ml_dtypes.float8_e5m2fnuz,
      **(
          dict(f8_e5m3fnu=ml_dtypes.float8_e5m3fnu)
          if hasattr(ml_dtypes, 'float8_e5m3fnu')
          else {}
      ),
      **(
          dict(c32=ml_dtypes.complex32)
          if hasattr(ml_dtypes, 'complex32')
          else {}
      ),
      **(
          dict(bc32=ml_dtypes.bcomplex32)
          if hasattr(ml_dtypes, 'bcomplex32')
          else {}
      ),
      c64=np.complex64,
      c128=np.complex128,
  )

  @classmethod
  def __get_pydantic_core_schema__(cls, source, handler):
    del handler  # Unused.
    assert issubclass(source, (np.ndarray, jax.Array, jax.ShapeDtypeStruct))
    tuple_schema = lambda s: cs.tuple_schema([s], variadic_item_index=0)
    int_pair_schema = cs.tuple_schema([cs.int_schema(), cs.int_schema()])
    vmap_axes_schema = tuple_schema(cs.nullable_schema(int_pair_schema))
    vmap_axes_serializer = pydantic_core.SchemaSerializer(vmap_axes_schema)

    def serialize(x, info) -> Any:
      # We don't want match other types with `shape` and `dtype` attributes.
      if not isinstance(x, (np.ndarray, jax.Array, jax.ShapeDtypeStruct)):
        raise ValueError(f'Invalid ShapeDtype: {type(x)}')
      if info.mode == 'python':
        return x
      s = jax.core.ShapedArray(x.shape, x.dtype).str_short(short_dtypes=True)
      if isinstance(x, batching.BatchedShapeDtype) and x.vmap_axes:
        try:
          vmap_axes_str = str(
              vmap_axes_serializer.to_json(x.vmap_axes), 'utf-8'
          )
        except pydantic_core.PydanticSerializationError:
          # vmap_axes may contain symbolic dimensions (e.g. _DimExpr) that can't
          # be serialized. Fall back to string representation.
          vmap_axes_str = str(x.vmap_axes)
        return f'{s}{{vmap_axes={vmap_axes_str}}}'
      return s

    def to_shape_dtype(value: str, handler) -> jax.ShapeDtypeStruct:
      if (match := cls.PATTERN.match(value)) is None:
        raise ValueError(f'Invalid ShapeDtype: {value}')
      dtype, shape, _, vmap_axes = handler(match.groups())
      if (dtype := cls.SHORT_DTYPE_NAMES_MAP.get(dtype)) is None:
        raise ValueError(f'Invalid ShapeDtype: {value}')
      if vmap_axes is None:
        return jax.ShapeDtypeStruct(shape, dtype)
      return batching.BatchedShapeDtype(shape, dtype, vmap_axes=vmap_axes)

    groups_schema = cs.tuple_schema([
        cs.any_schema(),
        cs.json_schema(tuple_schema(cs.int_schema())),
        cs.any_schema(),
        cs.nullable_schema(cs.json_schema(vmap_axes_schema)),
    ])
    from_str_schema = cs.chain_schema([
        cs.str_schema(),
        cs.no_info_wrap_validator_function(to_shape_dtype, groups_schema),
    ])
    return cs.json_or_python_schema(
        json_schema=from_str_schema,
        python_schema=cs.union_schema([
            cs.is_instance_schema(source),
            cs.is_instance_schema(jax.ShapeDtypeStruct),
            from_str_schema,
        ]),
        serialization=cs.plain_serializer_function_ser_schema(
            serialize, info_arg=True
        ),
    )


def get_arg_spec_model(name: str, signature: inspect.Signature) -> type[Any]:
  """Returns a new `TypedDict` type for the given `inspect.Signature`."""
  fields = {}
  for param_name, p in signature.parameters.items():
    if p.annotation is inspect.Parameter.empty:
      annotation = Any
    else:
      annotation = annotate(p.annotation)
    fields[param_name] = annotation
  ty = TypedDict(name, fields, total=False)  # pyrefly: ignore[invalid-argument]
  ty.__pydantic_config__ = pydantic.ConfigDict(
      arbitrary_types_allowed=True, extra='forbid'
  )
  return ty
