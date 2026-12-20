"""Shared immutable primitives and canonical serialization helpers for schemas."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_serializer, model_validator


class ImmutableList(list[Any]):
    """List that rejects every in-place mutation operation."""

    def _immutable(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("immutable list cannot be modified")

    append = extend = insert = pop = remove = clear = _immutable
    sort = reverse = _immutable
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _immutable

    def __copy__(self) -> ImmutableList:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ImmutableList:
        copied = ImmutableList(copy.deepcopy(list(self), memo))
        memo[id(self)] = copied
        return copied


class ImmutableDict(dict[Any, Any]):
    """Dict that rejects every in-place mutation operation."""

    def _immutable(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("immutable dict cannot be modified")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = _immutable
    update = __ior__ = _immutable

    def __copy__(self) -> ImmutableDict:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ImmutableDict:
        copied = ImmutableDict(copy.deepcopy(dict(self), memo))
        memo[id(self)] = copied
        return copied


def deep_freeze(value: Any) -> Any:
    """Recursively convert mutable containers into immutable equivalents."""

    if isinstance(value, dict):
        if type(value) is ImmutableDict and all(
            deep_freeze(item) is item for item in value.values()
        ):
            return value
        return ImmutableDict({key: deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        frozen = [deep_freeze(item) for item in value]
        if type(value) is ImmutableList and all(a is b for a, b in zip(value, frozen, strict=True)):
            return value
        return ImmutableList(frozen)
    if isinstance(value, tuple):
        return tuple(deep_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(deep_freeze(item) for item in value)
    return value


class StrictImmutableModel(BaseModel):
    """Strict raw/derived schema base with recursive container immutability."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        populate_by_name=True,
        validate_assignment=False,
    )

    _OMIT_NONE_FIELDS: ClassVar[frozenset[str]] = frozenset()
    _NON_NULLABLE_OPTIONAL_FIELDS: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_none_for_non_nullable_fields(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            illegal = sorted(
                name
                for name in cls._NON_NULLABLE_OPTIONAL_FIELDS
                if name in value and value[name] is None
            )
            if illegal:
                raise ValueError(
                    "Fields must be omitted rather than null when absent: " + ", ".join(illegal)
                )
        return value

    @model_validator(mode="after")
    def _freeze_nested_containers(self) -> StrictImmutableModel:
        for name in type(self).model_fields:
            value = getattr(self, name)
            frozen = deep_freeze(value)
            if frozen is not value:
                object.__setattr__(self, name, frozen)
        return self

    @model_serializer(mode="wrap")
    def _serialize_without_illegal_nulls(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for name in self._OMIT_NONE_FIELDS:
                if data.get(name) is None:
                    data.pop(name, None)
        return data


def canonical_json(value: Any) -> str:
    """Stable, compact JSON encoding used for all content hashes."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def content_id(payload: Any) -> str:
    """Return the SHA-256 content address for a JSON-serializable payload."""

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)
