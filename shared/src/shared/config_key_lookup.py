"""Whether a dotted path is a key of a pydantic config class, and what kind of key it is."""

from __future__ import annotations

import functools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Literal, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from shared.config_fields import DeclaredField, Leaf, Submodel, Table, declared_fields

Segments = tuple[str, ...]


class ReloadTier(StrEnum):
    GREEN = 'green'
    RESTART = 'restart'
    MIXED = 'mixed'


class IfSet(StrEnum):
    IGNORED = 'ignored'
    REJECTED = 'rejected'
    KEPT_AS_EXTRA = 'kept_as_extra'
    INSIDE_A_VALUE = 'inside_a_value'


_IF_SET_BY_EXTRA = MappingProxyType({
    'ignore': IfSet.IGNORED,
    'forbid': IfSet.REJECTED,
    'allow': IfSet.KEPT_AS_EXTRA,
})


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
    declared_spelling: str | None
    value_of: tuple[str, ...]
    same_name_at: tuple[str, ...]
    nearest_parent: str | None
    if_set: IfSet


@dataclass(frozen=True)
class _TableRow:
    segments: Segments
    info: FieldInfo
    shape: Submodel

    @property
    def path(self) -> str:
        return '.'.join(self.segments)


_Node = DeclaredField | _TableRow


def describe_config_key(
    path: str, model_cls: type[BaseModel], reloadable: frozenset[str]
) -> ConfigKey | NoSuchConfigKey:
    segments = tuple(path.split('.'))
    index = _by_segments(model_cls)
    nodes = _nodes(model_cls)
    node = index.get(segments)
    if node is None:
        parent = _nearest_parent(segments, index)
        declared_spelling = _declared_case_variant(segments, nodes)
        folded_name = segments[-1].lower()
        return NoSuchConfigKey(
            path=path,
            declared_spelling=declared_spelling,
            value_of=_paths_accepting(folded_name, nodes),
            same_name_at=_paths_named(folded_name, nodes, excluding=declared_spelling),
            nearest_parent=None if parent is None else parent.path,
            if_set=_if_set(model_cls, parent),
        )
    return ConfigKey(
        path=node.path,
        type_name=_type_name(node.info.annotation),
        accepted_values=_values_of(node),
        reload_tier=_reload_tier(node.segments, nodes, reloadable),
        child_keys=_child_keys(node.segments, nodes),
        description=node.info.description,
        deprecated=bool(node.info.deprecated),
    )


@functools.cache
def _nodes(model_cls: type[BaseModel]) -> tuple[_Node, ...]:
    return tuple(_with_table_rows(declared_fields(model_cls)))


def _with_table_rows(fields: tuple[DeclaredField, ...]) -> Iterator[_Node]:
    for declared in fields:
        yield declared
        if isinstance(declared.shape, Table):
            row_cls = declared.shape.row_cls
            for member in declared.shape.key_enum:
                yield _TableRow(
                    (*declared.segments, member.value),
                    FieldInfo.from_annotation(row_cls),
                    Submodel(row_cls, optional=False),
                )


@functools.cache
def _by_segments(model_cls: type[BaseModel]) -> Mapping[Segments, _Node]:
    return MappingProxyType({node.segments: node for node in _nodes(model_cls)})


def _declared_case_variant(segments: Segments, nodes: tuple[_Node, ...]) -> str | None:
    folded = tuple(segment.lower() for segment in segments)
    return next(
        (node.path for node in nodes if tuple(segment.lower() for segment in node.segments) == folded),
        None,
    )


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


def _values_of(node: _Node) -> tuple[str, ...]:
    return _accepted_values(node.info.annotation) if isinstance(node.shape, Leaf) else ()


def _paths_accepting(folded_value: str, nodes: tuple[_Node, ...]) -> tuple[str, ...]:
    return tuple(
        node.path
        for node in nodes
        if folded_value in (value.lower() for value in _values_of(node))
    )


def _paths_named(
    folded_name: str, nodes: tuple[_Node, ...], *, excluding: str | None
) -> tuple[str, ...]:
    return tuple(
        node.path
        for node in nodes
        if node.segments[-1].lower() == folded_name and node.path != excluding
    )


def _nearest_parent(segments: Segments, index: Mapping[Segments, _Node]) -> _Node | None:
    for depth in range(len(segments) - 1, 0, -1):
        declared = index.get(segments[:depth])
        if declared is not None:
            return declared
    return None


def _if_set(model_cls: type[BaseModel], parent: _Node | None) -> IfSet:
    if parent is None:
        holder = model_cls
    elif isinstance(parent.shape, Submodel):
        holder = parent.shape.model_cls
    elif isinstance(parent.shape, Table):
        return IfSet.REJECTED
    else:
        return IfSet.INSIDE_A_VALUE
    return _IF_SET_BY_EXTRA[holder.model_config.get('extra') or 'ignore']


def _child_keys(segments: Segments, nodes: tuple[_Node, ...]) -> tuple[str, ...]:
    depth = len(segments)
    below = (
        node.segments[depth]
        for node in nodes
        if len(node.segments) > depth and node.segments[:depth] == segments
    )
    return tuple(dict.fromkeys(below))


def _reload_tier(
    segments: Segments, nodes: tuple[_Node, ...], reloadable: frozenset[str]
) -> ReloadTier:
    if any('.'.join(segments[:depth]) in reloadable for depth in range(1, len(segments) + 1)):
        return ReloadTier.GREEN
    children = _child_keys(segments, nodes)
    if not children:
        return ReloadTier.RESTART
    tiers = {_reload_tier((*segments, child), nodes, reloadable) for child in children}
    return tiers.pop() if len(tiers) == 1 else ReloadTier.MIXED


_TIER_MEANING = MappingProxyType({
    ReloadTier.GREEN: 'green (an edit hot-reloads into a running process)',
    ReloadTier.RESTART: 'restart (an edit takes effect only after a restart)',
    ReloadTier.MIXED: 'mixed (the tier is per key, so describe a child key)',
})


def render_config_key_lookup(result: ConfigKey | NoSuchConfigKey) -> str:
    match result:
        case ConfigKey():
            lines = _key_lines(result)
        case NoSuchConfigKey():
            lines = _not_a_key_lines(result)
    return '\n'.join(lines)


def _key_lines(key: ConfigKey) -> Iterator[str]:
    yield f'{key.path}: a config {"section" if key.child_keys else "key"}'
    yield f'  type: {key.type_name}'
    if key.accepted_values:
        yield f'  accepted values: {", ".join(key.accepted_values)}'
    if key.deprecated:
        yield '  DEPRECATED'
    yield f'  reload tier: {_TIER_MEANING[key.reload_tier]}'
    if key.child_keys:
        yield f'  child keys: {", ".join(key.child_keys)}'
    if key.description:
        yield f'  description: {key.description}'


def _not_a_key_lines(missing: NoSuchConfigKey) -> Iterator[str]:
    yield f'{missing.path}: NOT a config key \u2014 {_if_set_meaning(missing)}'
    if missing.declared_spelling:
        yield f'  keys are case-sensitive; declared as: {missing.declared_spelling}'
    if missing.value_of:
        yield f'  accepted as a VALUE of: {", ".join(missing.value_of)}'
    if missing.same_name_at:
        yield f'  a key of that name exists at: {", ".join(missing.same_name_at)}'
    if missing.nearest_parent:
        yield f'  nearest existing key: {missing.nearest_parent}'


def _if_set_meaning(missing: NoSuchConfigKey) -> str:
    match missing.if_set:
        case IfSet.IGNORED:
            return 'a config file that sets it is silently ignored'
        case IfSet.REJECTED:
            return 'a config file that sets it fails validation'
        case IfSet.KEPT_AS_EXTRA:
            return 'a config file that sets it keeps it as an undeclared extra'
        case IfSet.INSIDE_A_VALUE:
            return f'it is data inside the value of {missing.nearest_parent}, checked by that field\'s type'
