"""Tests for ``orchestrator.agents.live_task_status``: parsing fused-memory's C3
``task_facts`` reply field, combining one dispatch's fields, and rendering the
C4 live task status block. Every test drives the public functions only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from orchestrator.agents.live_task_status import (
    Binding,
    FactsUnavailable,
    LiveTaskFacts,
    Lookup,
    TaskStatusEntry,
    parse_task_facts,
)

READ_AT = '2026-11-13T15:04:05+00:00'
MALFORMED = "the memory reply's task_facts field is malformed: "


def _found(
    ref: str = 'dark_factory:3651',
    *,
    binding: str = 'structural',
    status: str = 'done',
    title: str | None = 'Short title',
    waits_on: tuple[tuple[str, str], ...] = (),
    finished: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    return {
        'ref': ref,
        'binding': binding,
        'result_ids': ['r-1'],
        'lookup': 'found',
        'status': status,
        'title': title,
        'waits_on': [{'ref': waiting, 'status': state} for waiting, state in waits_on],
        'finished': finished,
    }


def _no_such(ref: str, *, binding: str = 'structural') -> dict[str, Any]:
    return {'ref': ref, 'binding': binding, 'result_ids': ['r-1'], 'lookup': 'no_such_task'}


def _unchecked(ref: str, reason: str, *, binding: str = 'structural') -> dict[str, Any]:
    return {
        'ref': ref, 'binding': binding, 'result_ids': ['r-1'],
        'lookup': 'could_not_check', 'reason': reason,
    }


def _field(
    *tasks: dict[str, Any],
    read_at: str = READ_AT,
    ambiguous: tuple[str, ...] = (),
    omitted_tasks: int = 0,
    results_not_scanned: int = 0,
) -> dict[str, Any]:
    return {
        'read_at': read_at,
        'tasks': list(tasks),
        'ambiguous': list(ambiguous),
        'omitted_tasks': omitted_tasks,
        'results_not_scanned': results_not_scanned,
    }


def _parsed(value: object) -> LiveTaskFacts:
    facts = parse_task_facts(value)
    assert isinstance(facts, LiveTaskFacts), facts
    return facts


class TestParseTaskFacts:
    def test_a_full_value_parses_into_typed_facts_in_reply_order(self):
        facts = _parsed(_field(
            _found(finished={'how': 'merged', 'commit': '8ca12d33a1b2c3d4'}),
            _found(
                'dark_factory:9261', status='pending', title='Waits',
                waits_on=(('dark_factory:3057', 'pending'), ('reify:12', 'in-progress')),
            ),
            _no_such('dark_factory:77'),
            _unchecked('reify:132', 'project not registered'),
            _found('dark_factory:3127', binding='mentioned', title=None),
            ambiguous=('3674', '3675'),
            omitted_tasks=2,
            results_not_scanned=3,
        ))

        assert facts.read_at == datetime(2026, 11, 13, 15, 4, 5, tzinfo=UTC)
        assert facts.read_at.tzinfo is not None
        assert [(entry.project_id, entry.task_id) for entry in facts.tasks] == [
            ('dark_factory', '3651'), ('dark_factory', '9261'), ('dark_factory', '77'),
            ('reify', '132'), ('dark_factory', '3127'),
        ]
        assert facts.ambiguous == ('3674', '3675')
        assert facts.omitted_tasks == 2
        assert facts.results_not_scanned == 3

        merged, waiting, missing, unchecked, mentioned = facts.tasks
        assert merged == TaskStatusEntry(
            project_id='dark_factory', task_id='3651', binding=Binding.STRUCTURAL,
            lookup=Lookup.FOUND, status='done', title='Short title', reason=None,
            waits_on=(), finished_how='merged', finished_commit='8ca12d33a1b2c3d4',
        )
        assert waiting.waits_on == (('dark_factory:3057', 'pending'), ('reify:12', 'in-progress'))
        assert waiting.status == 'pending'
        assert missing.lookup is Lookup.NO_SUCH_TASK
        assert (missing.status, missing.title, missing.reason) == (None, None, None)
        assert unchecked.lookup is Lookup.COULD_NOT_CHECK
        assert unchecked.reason == 'project not registered'
        assert unchecked.status is None
        assert mentioned.binding is Binding.MENTIONED
        assert mentioned.title is None

    def test_a_read_at_with_an_offset_stays_aware(self):
        facts = _parsed(_field(read_at='2026-11-13T17:04:05+02:00'))

        assert facts.read_at == datetime(2026, 11, 13, 17, 4, 5, tzinfo=timezone(timedelta(hours=2)))

    def test_a_found_entry_with_no_finish_has_no_finished_parts(self):
        (entry,) = _parsed(_field(_found(finished=None))).tasks

        assert (entry.finished_how, entry.finished_commit) == (None, None)

    def test_a_finish_with_only_some_parts_keeps_the_parts_it_has(self):
        (entry,) = _parsed(_field(_found(finished={'how': 'found_on_main', 'commit': None}))).tasks

        assert (entry.finished_how, entry.finished_commit) == ('found_on_main', None)

    def test_the_enums_carry_the_c3_wire_words(self):
        assert [kind.value for kind in Binding] == ['structural', 'mentioned']
        assert [kind.value for kind in Lookup] == ['found', 'no_such_task', 'could_not_check']


class TestParseUnavailable:
    def test_an_unavailable_field_parses_to_its_reason(self):
        assert parse_task_facts({'unavailable': 'no task store configured'}) == FactsUnavailable(
            'no task store configured',
        )


def _broken_entry(**changes: Any) -> dict[str, Any]:
    entry = _found()
    for key, value in changes.items():
        if value is _ABSENT:
            entry.pop(key)
        else:
            entry[key] = value
    return entry


_ABSENT = object()

_MALFORMED_FIELDS: list[tuple[str, object, str]] = [
    ('a field that is not a dict', ['dark_factory:3651'], "['dark_factory:3651']"),
    ('a field that is a string', 'tasks', "'tasks'"),
    ('a ref with no colon', _field(_found('dark_factory3651')), "'dark_factory3651'"),
    ('a ref with an empty project', _field(_found(':3651')), "':3651'"),
    ('a ref with an empty task id', _field(_found('dark_factory:')), "'dark_factory:'"),
    ('an unknown lookup', _field(_broken_entry(lookup='missing')), "'missing'"),
    ('an unknown binding', _field(_broken_entry(binding='inferred')), "'inferred'"),
    ('a found entry missing status', _field(_broken_entry(status=_ABSENT)), 'status'),
    (
        'a could_not_check entry without a reason',
        _field({'ref': 'reify:132', 'binding': 'structural', 'result_ids': ['r-1'],
                'lookup': 'could_not_check'}),
        'reason',
    ),
    ('a naive read_at', _field(read_at='2026-11-13T15:04:05'), "'2026-11-13T15:04:05'"),
    ('an unparseable read_at', _field(read_at='yesterday'), "'yesterday'"),
    ('a tasks value that is not a list', {**_field(), 'tasks': 'none'}, "'none'"),
    ('an empty unavailable reason', {'unavailable': ''}, "''"),
    (
        'a waits_on ref with no colon',
        _field(_found(status='pending', waits_on=(('3057', 'pending'),))),
        "'3057'",
    ),
    ('a negative overflow count', _field(omitted_tasks=-1), '-1'),
]


class TestParseMalformed:
    @pytest.mark.parametrize(
        ('value', 'offending'),
        [(value, offending) for _, value, offending in _MALFORMED_FIELDS],
        ids=[name for name, _, _ in _MALFORMED_FIELDS],
    )
    def test_a_malformed_field_is_unavailable_naming_the_defect(self, value, offending):
        facts = parse_task_facts(value)

        assert isinstance(facts, FactsUnavailable), facts
        assert facts.reason.startswith(MALFORMED), facts.reason
        assert offending in facts.reason.removeprefix(MALFORMED), facts.reason
