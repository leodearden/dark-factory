"""Whether a dotted path is a key of a pydantic config class, and what kind of key it is."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Literal, get_args, get_origin

from pydantic import BaseModel

from shared.config_fields import DeclaredField, declared_fields

Segments = tuple[str, ...]


class ReloadTier(StrEnum):
    GREEN = 'green'
    RESTART = 'restart'
    MIXED = 'mixed'


@dataclass(frozen=True)
class ConfigKey:
    path: str
    type_name: str
    accepted_values: tuple[str, ...]
    reload_tier: ReloadTier
    child_keys: tuple[str, ...]
    description: str | None
    deprecated: bool


@dataclass(frozen=True)
class NoSuchConfigKey:
    path: str
    value_of: tuple[str, ...]
    same_name_at: tuple[str, ...]
    nearest_parent: str | None


def describe_config_key(
    path: str, model_cls: type[BaseModel], reloadable: frozenset[str]
) -> ConfigKey | NoSuchConfigKey:
    segments = _folded_segments(path)
    index = _by_folded_segments(model_cls)
    fields = declared_fields(model_cls)
    declared = index.get(segments)
    if declared is None:
        return NoSuchConfigKey(
            path=path,
            value_of=_fields_accepting(segments[-1], fields),
            same_name_at=_fields_named(segments[-1], fields),
            nearest_parent=_nearest_parent(segments, index),
        )
    return ConfigKey(
        path=declared.path,
        type_name=_type_name(declared.info.annotation),
        accepted_values=_accepted_values(declared.info.annotation),
        reload_tier=_reload_tier(declared.segments, fields, reloadable),
        child_keys=_child_keys(declared.segments, fields),
        description=declared.info.description,
        deprecated=bool(declared.info.deprecated),
    )


def _folded_segments(path: str) -> Segments:
    return tuple(segment.lower() for segment in path.split('.'))


@functools.cache
def _by_folded_segments(model_cls: type[BaseModel]) -> Mapping[Segments, DeclaredField]:
    return MappingProxyType({
        tuple(segment.lower() for segment in declared.segments): declared
        for declared in declared_fields(model_cls)
    })


def _type_name(annotation: object) -> str:
    if isinstance(annotation, type):
        return annotation.__name__
    return repr(annotation).replace('typing.', '')


def _accepted_values(annotation: object) -> tuple[str, ...]:
    if get_origin(annotation) is Literal:
        return tuple(str(value) for value in get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return tuple(str(member.value) for member in annotation)
    nested = (value for arg in get_args(annotation) for value in _accepted_values(arg))
    return tuple(dict.fromkeys(nested))


def _fields_accepting(folded_value: str, fields: tuple[DeclaredField, ...]) -> tuple[str, ...]:
    return tuple(
        declared.path
        for declared in fields
        if folded_value in (value.lower() for value in _accepted_values(declared.info.annotation))
    )


def _fields_named(folded_name: str, fields: tuple[DeclaredField, ...]) -> tuple[str, ...]:
    return tuple(declared.path for declared in fields if declared.segments[-1].lower() == folded_name)


def _nearest_parent(segments: Segments, index: Mapping[Segments, DeclaredField]) -> str | None:
    for depth in range(len(segments) - 1, 0, -1):
        declared = index.get(segments[:depth])
        if declared is not None:
            return declared.path
    return None


def _child_keys(segments: Segments, fields: tuple[DeclaredField, ...]) -> tuple[str, ...]:
    depth = len(segments)
    below = (
        declared.segments[depth]
        for declared in fields
        if len(declared.segments) > depth and declared.segments[:depth] == segments
    )
    return tuple(dict.fromkeys(below))


def _reload_tier(
    segments: Segments, fields: tuple[DeclaredField, ...], reloadable: frozenset[str]
) -> ReloadTier:
    if any('.'.join(segments[:depth]) in reloadable for depth in range(1, len(segments) + 1)):
        return ReloadTier.GREEN
    children = _child_keys(segments, fields)
    if not children:
        return ReloadTier.RESTART
    tiers = {_reload_tier((*segments, child), fields, reloadable) for child in children}
    return tiers.pop() if len(tiers) == 1 else ReloadTier.MIXED
