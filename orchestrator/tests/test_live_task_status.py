"""Tests for ``orchestrator.agents.live_task_status``: parsing fused-memory's C3
``task_facts`` reply field, combining one dispatch's fields, and rendering the
C4 live task status block. Every test drives the public functions only.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from orchestrator.agents.live_task_status import (
    Binding,
    FactsUnavailable,
    LiveTaskFacts,
    Lookup,
    TaskStatusEntry,
    parse_task_facts,
    render_live_task_status,
)

READ_AT = '2026-11-13T15:04:05+00:00'
MALFORMED = "the memory reply's task_facts field is malformed: "
PROJECT = 'dark_factory'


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


HEADER = (
    '**Live task status** (read from the task store at 15:04Z; '
    'status words inside the memory text below are history)'
)


def _render(value: object, *, project_id: str = PROJECT, own_task_id: str | None = None) -> str:
    return render_live_task_status(
        parse_task_facts(value), project_id=project_id, own_task_id=own_task_id,
    )


def _lines(value: object, **kwargs: Any) -> list[str]:
    return _render(value, **kwargs).splitlines()


class TestRenderLiveTaskStatus:
    def test_the_block_groups_and_labels_every_kind_of_fact(self):
        field = _field(
            _found(finished={'how': 'merged', 'commit': '8ca12d33a1b2c3d4'}),
            _found('dark_factory:9261', status='pending', title='T', waits_on=(('dark_factory:3057', 'pending'),)),
            _found('dark_factory:4725', title='Other', finished={'how': 'found_on_main', 'commit': None}),
            _unchecked('reify:132', 'project not registered'),
            _found('dark_factory:3127', binding='mentioned', title='T'),
            _no_such('dark_factory:77', binding='mentioned'),
            ambiguous=('3674',),
        )

        assert _lines(field) == [
            HEADER,
            '- done: 3651 "Short title" (merged 8ca12d33a1) · 4725 "Other" (found on main)',
            '- pending: 9261 "T", waits on 3057 (pending)',
            '- mentioned in the text only, check the title: 3127 "T" (done)',
            '- no such task: 77',
            '- could not check: reify:132 (project not registered)',
            '- ambiguous, not looked up: 3674',
        ]

    def test_the_read_time_is_rendered_in_utc(self):
        assert _lines(_field(_found(), read_at='2026-11-13T17:04:05+02:00'))[0] == HEADER

    def test_a_done_task_without_a_finish_has_no_parenthesis(self):
        assert _lines(_field(_found()))[1:] == ['- done: 3651 "Short title"']

    def test_a_finish_renders_only_its_present_parts(self):
        field = _field(_found(finished={'how': 'merged', 'commit': None}))

        assert _lines(field)[1:] == ['- done: 3651 "Short title" (merged)']

    def test_every_wait_is_listed_with_its_status(self):
        field = _field(_found(
            'dark_factory:9261', status='pending', title='T',
            waits_on=(('dark_factory:3057', 'pending'), ('reify:12', 'in-progress')),
        ))

        assert _lines(field)[1:] == ['- pending: 9261 "T", waits on 3057 (pending), reify:12 (in-progress)']

    def test_no_such_task_and_could_not_check_ignore_the_binding(self):
        field = _field(
            _no_such('dark_factory:77'),
            _unchecked('reify:132', 'project not registered'),
            _no_such('dark_factory:78', binding='mentioned'),
            _unchecked('dark_factory:79', 'task store read failed: OSError: gone', binding='mentioned'),
        )

        assert _lines(field)[1:] == [
            '- no such task: 77 · 78',
            '- could not check: reify:132 (project not registered) · 79 (task store read failed: OSError: gone)',
        ]

    def test_ambiguous_numbers_are_listed_comma_joined(self):
        assert _lines(_field(ambiguous=('3674', '3675')))[1:] == ['- ambiguous, not looked up: 3674, 3675']

    @pytest.mark.parametrize(
        ('omitted_tasks', 'results_not_scanned', 'expected'),
        [
            (20, 5, '- not shown: 20 more tasks; 5 results not scanned'),
            (5, 0, '- not shown: 5 more tasks'),
            (0, 5, '- not shown: 5 results not scanned'),
            (1, 1, '- not shown: 1 more task; 1 result not scanned'),
        ],
    )
    def test_overflow_is_a_trailing_line_with_only_its_non_zero_parts(
        self, omitted_tasks, results_not_scanned, expected,
    ):
        field = _field(_found(), omitted_tasks=omitted_tasks, results_not_scanned=results_not_scanned)

        assert _lines(field)[-1] == expected

    def test_a_foreign_ref_is_qualified_and_an_own_one_bare_after_canonicalising(self):
        field = _field(
            _found('dark_factory:1', status='pending', title='T', waits_on=(('reify:12', 'pending'),)),
            _found('reify:5', title='T'),
        )

        assert _lines(field, project_id='Dark-Factory')[1:] == [
            '- pending: 1 "T", waits on reify:12 (pending)',
            '- done: reify:5 "T"',
        ]

    def test_a_title_renders_on_one_line_inside_its_own_quotes(self):
        field = _field(_found(title='Line one\n  line "two"'))

        assert _lines(field)[1:] == ['- done: 3651 "Line one line \'two\'"']

    def test_a_long_title_is_cut_at_a_word_and_a_missing_one_has_no_quotes(self):
        field = _field(
            _found('dark_factory:1', title='a title long enough that it must be cut somewhere past sixty characters'),
            _found('dark_factory:2', title=None),
        )

        assert _lines(field)[1:] == [
            '- done: 1 "a title long enough that it must be cut somewhere past…" · 2',
        ]

    def test_a_title_with_no_word_boundary_is_cut_hard_to_the_limit(self):
        (line,) = _lines(_field(_found(title='x' * 80)))[1:]

        assert line == f'- done: 3651 "{"x" * 59}…"'

    def test_the_dispatched_task_is_left_out(self):
        field = _field(
            _found('dark_factory:3609', status='pending', title='Mine'),
            _found(),
            _found('reify:3609', title='Theirs'),
        )

        assert _lines(field, project_id='Dark-Factory', own_task_id='3609')[1:] == [
            '- done: 3651 "Short title" · reify:3609 "Theirs"',
        ]

    def test_no_own_task_leaves_out_nothing(self):
        field = _field(_found('dark_factory:3609', status='pending', title='Mine'))

        assert _lines(field, own_task_id=None)[1:] == ['- pending: 3609 "Mine"']

    @pytest.mark.parametrize(
        'field',
        [_field(), _field(_found('dark_factory:3609', status='pending'))],
        ids=['no-tasks', 'only-the-dispatched-task'],
    )
    def test_nothing_to_report_renders_nothing(self, field):
        assert _render(field, own_task_id='3609') == ''

    def test_unavailable_facts_render_one_line_with_the_reason(self):
        assert _lines({'unavailable': 'no task store configured'}) == [
            '**Live task status** could not be read from the task store: no task store configured',
        ]


_FIXTURE = Path(__file__).resolve().parents[2] / 'shared' / 'tests' / 'fixtures' / 'task_facts' / 'c3_field.json'


def _groups(rendered: str) -> list[list[Any]]:
    """Each '- heading: items' line as [heading, [the leading label of each item]]."""
    groups: list[list[Any]] = []
    for line in rendered.splitlines():
        if not line.startswith('- '):
            continue
        heading, _, items = line.removeprefix('- ').partition(': ')
        groups.append([heading, [re.split(r'[\s,]', item, maxsplit=1)[0] for item in items.split(' · ')]])
    return groups


class TestRenderAgreesWithFusedMemory:
    """B17: shared/tests/fixtures/task_facts/README.md names the other renderer this agrees with."""

    def test_the_shared_fixture_renders_the_agreed_groups(self):
        fixture = json.loads(_FIXTURE.read_text())

        rendered = render_live_task_status(
            parse_task_facts(fixture['task_facts']), project_id=fixture['project_id'], own_task_id=None,
        )

        assert rendered.splitlines()[0] == HEADER
        assert _groups(rendered) == fixture['groups']
