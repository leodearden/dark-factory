"""The orchestrator's reader and renderer of fused-memory's C3 ``task_facts`` reply field (plans/live-task-facts-at-recall-prd.md C3/C4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar

__all__ = [
    'TASK_FACTS_KEY',
    'Binding',
    'FactsUnavailable',
    'LiveTaskFacts',
    'Lookup',
    'TaskStatusEntry',
    'parse_task_facts',
]

TASK_FACTS_KEY = 'task_facts'


class Binding(StrEnum):
    STRUCTURAL = 'structural'
    MENTIONED = 'mentioned'


class Lookup(StrEnum):
    FOUND = 'found'
    NO_SUCH_TASK = 'no_such_task'
    COULD_NOT_CHECK = 'could_not_check'


WaitsOn = tuple[tuple[str, str], ...]
"""Each task a found task waits on, as its ``'project:id'`` ref and its status."""


@dataclass(frozen=True)
class TaskStatusEntry:
    project_id: str
    task_id: str
    binding: Binding
    lookup: Lookup
    status: str | None
    title: str | None
    reason: str | None
    waits_on: WaitsOn
    finished_how: str | None
    finished_commit: str | None

    def __post_init__(self) -> None:
        broken = _entry_defect(self)
        if broken is not None:
            raise ValueError(f'TaskStatusEntry for {self.ref!r} breaks an invariant: {broken}')

    @property
    def ref(self) -> str:
        return f'{self.project_id}:{self.task_id}'


def _entry_defect(entry: TaskStatusEntry) -> str | None:
    if not entry.project_id or not entry.task_id:
        return f'project_id and task_id are non-empty (got {entry.project_id!r}, {entry.task_id!r})'
    if not isinstance(entry.binding, Binding) or not isinstance(entry.lookup, Lookup):
        return f'binding and lookup are enum members (got {entry.binding!r}, {entry.lookup!r})'
    if (entry.reason is not None) != (entry.lookup is Lookup.COULD_NOT_CHECK):
        return f'reason is set iff COULD_NOT_CHECK (lookup={entry.lookup}, reason={entry.reason!r})'
    if (entry.status is not None) != (entry.lookup is Lookup.FOUND):
        return f'status is set iff FOUND (lookup={entry.lookup}, status={entry.status!r})'
    unsplit = [ref for ref, _ in entry.waits_on if _split_ref(ref) is None]
    if unsplit:
        return f"every waits_on ref is 'project:id' (got {unsplit!r})"
    return None


@dataclass(frozen=True)
class LiveTaskFacts:
    read_at: datetime
    tasks: tuple[TaskStatusEntry, ...]
    ambiguous: tuple[str, ...]
    omitted_tasks: int
    results_not_scanned: int

    def __post_init__(self) -> None:
        broken = _facts_defect(self)
        if broken is not None:
            raise ValueError(f'LiveTaskFacts breaks an invariant: {broken}')


def _facts_defect(facts: LiveTaskFacts) -> str | None:
    if facts.read_at.tzinfo is None or facts.read_at.utcoffset() is None:
        return f'read_at is aware (got {facts.read_at!r})'
    if facts.omitted_tasks < 0:
        return f'omitted_tasks is not negative (got {facts.omitted_tasks})'
    if facts.results_not_scanned < 0:
        return f'results_not_scanned is not negative (got {facts.results_not_scanned})'
    return None


@dataclass(frozen=True)
class FactsUnavailable:
    reason: str

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError(f'FactsUnavailable.reason must be non-empty, got {self.reason!r}')


def parse_task_facts(value: object) -> LiveTaskFacts | FactsUnavailable:
    """One reply's ``task_facts`` field as typed facts; never raises.

    A field that breaks the C3 shape is :class:`FactsUnavailable` naming the
    defect and the offending value, so the reader is told the facts could not
    be read rather than shown nothing.
    """
    try:
        return _parse(value)
    except (ValueError, TypeError, KeyError) as exc:
        return FactsUnavailable(f"the memory reply's task_facts field is malformed: {exc}")


def _parse(value: object) -> LiveTaskFacts | FactsUnavailable:
    if not isinstance(value, Mapping):
        raise TypeError(f'the field is not a JSON object: {value!r}')
    if 'unavailable' in value:
        return FactsUnavailable(_text(value, 'unavailable', 'the field'))
    return LiveTaskFacts(
        read_at=_read_at(value.get('read_at')),
        tasks=tuple(_entry(item, f'tasks[{index}]') for index, item in enumerate(_list(value, 'tasks'))),
        ambiguous=tuple(_text_item(item, f'ambiguous[{index}]') for index, item in enumerate(_list(value, 'ambiguous'))),
        omitted_tasks=_count(value, 'omitted_tasks'),
        results_not_scanned=_count(value, 'results_not_scanned'),
    )


def _entry(value: object, where: str) -> TaskStatusEntry:
    entry = _mapping(value, where)
    project_id, task_id = _ref(entry.get('ref'), f'{where}.ref')
    finished_how, finished_commit = _finished(entry.get('finished'), f'{where}.finished')
    return TaskStatusEntry(
        project_id=project_id,
        task_id=task_id,
        binding=_member(Binding, entry, 'binding', where),
        lookup=_member(Lookup, entry, 'lookup', where),
        status=_optional_text(entry, 'status', where),
        title=_optional_text(entry, 'title', where),
        reason=_optional_text(entry, 'reason', where),
        waits_on=_waits_on(entry.get('waits_on', []), f'{where}.waits_on'),
        finished_how=finished_how,
        finished_commit=finished_commit,
    )


def _waits_on(value: object, where: str) -> WaitsOn:
    if not isinstance(value, list):
        raise TypeError(f'{where} is not a list: {value!r}')
    waiting = [_mapping(item, f'{where}[{index}]') for index, item in enumerate(value)]
    return tuple(
        (_text(item, 'ref', f'{where}[{index}]'), _text(item, 'status', f'{where}[{index}]'))
        for index, item in enumerate(waiting)
    )


def _finished(value: object, where: str) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    finished = _mapping(value, where)
    return _optional_text(finished, 'how', where), _optional_text(finished, 'commit', where)


def _read_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f'read_at is not a string: {value!r}')
    try:
        read_at = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f'read_at is not an ISO-8601 time: {value!r}') from None
    if read_at.tzinfo is None or read_at.utcoffset() is None:
        raise ValueError(f'read_at has no UTC offset: {value!r}')
    return read_at


def _ref(value: object, where: str) -> tuple[str, str]:
    split = _split_ref(value) if isinstance(value, str) else None
    if split is None:
        raise ValueError(f"{where} is not a 'project:id' ref: {value!r}")
    return split


def _split_ref(ref: str) -> tuple[str, str] | None:
    project_id, colon, task_id = ref.partition(':')
    return (project_id, task_id) if colon and project_id and task_id else None


_E = TypeVar('_E', bound=StrEnum)


def _member(kind: type[_E], mapping: Mapping[str, Any], key: str, where: str) -> _E:
    value = mapping.get(key)
    try:
        return kind(value)
    except ValueError:
        allowed = [member.value for member in kind]
        raise ValueError(f'{where}.{key} is not one of {allowed} (got {value!r})') from None


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f'{where} is not a JSON object: {value!r}')
    return value


def _list(mapping: Mapping[str, Any], key: str) -> list[Any]:
    value = mapping.get(key)
    if not isinstance(value, list):
        raise TypeError(f'{key} is not a list: {value!r}')
    return value


def _text(mapping: Mapping[str, Any], key: str, where: str) -> str:
    return _text_item(mapping.get(key), f'{where}.{key}')


def _text_item(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f'{where} is not a string: {value!r}')
    return value


def _optional_text(mapping: Mapping[str, Any], key: str, where: str) -> str | None:
    value = mapping.get(key)
    return None if value is None else _text_item(value, f'{where}.{key}')


def _count(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f'{key} is not an integer: {value!r}')
    return value
