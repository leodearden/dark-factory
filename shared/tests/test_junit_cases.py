"""Contract of shared/src/shared/junit_cases.py: junit rows as typed values, and the floor-cut table of them."""

from __future__ import annotations

import dataclasses
import io
import json
import math
from collections.abc import Callable
from xml.sax.saxutils import quoteattr

import pytest
import pytest_timeout

from shared.junit_cases import (
    CaseOutcome,
    CaseTimingTable,
    JunitCase,
    iter_junit_cases,
    retained,
)

_TIMEOUT_MESSAGE = f'Failed: {pytest_timeout.PYTEST_FAILURE_MESSAGE % 540.0}'
_SETUP_TIMEOUT_MESSAGE = f'failed on setup with "Failed: {pytest_timeout.PYTEST_FAILURE_MESSAGE % 2.0}"'
_CRASH_MESSAGE = "worker 'gw3' crashed while running 'tests/test_x.py::test_y'"
_QUOTES_A_TIMEOUT = f'Failed: the probe child did not finish. Its output: E   {_TIMEOUT_MESSAGE}'


def _testcase(classname: str, name: str, seconds: object, child: str = '') -> str:
    time = '' if seconds is None else f' time="{seconds}"'
    return f'<testcase classname={quoteattr(classname)} name={quoteattr(name)}{time}>{child}</testcase>'


def _report(*testcases: str) -> io.BytesIO:
    body = ''.join(testcases)
    xml = (
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        f'<testsuite name="pytest" tests="{len(testcases)}">{body}</testsuite></testsuites>'
    )
    return io.BytesIO(xml.encode('utf-8'))


def _failure(message: str) -> str:
    return f'<failure message={quoteattr(message)}>trace</failure>'


def _error(message: str) -> str:
    return f'<error message={quoteattr(message)}>trace</error>'


def test_every_testcase_is_one_typed_row_in_report_order() -> None:
    report = _report(
        _testcase('tests.test_a.TestA', 'test_slow', 12.5),
        _testcase('tests.test_a', 'test_untimed', None),
        _testcase('tests.test_b', 'test_garbled', 'not-a-number'),
    )

    assert list(iter_junit_cases(report)) == [
        JunitCase('tests.test_a.TestA', 'test_slow', 12.5, CaseOutcome.PASSED),
        JunitCase('tests.test_a', 'test_untimed', 0.0, CaseOutcome.PASSED),
        JunitCase('tests.test_b', 'test_garbled', 0.0, CaseOutcome.PASSED),
    ]


@pytest.mark.parametrize(
    ('child', 'outcome'),
    [
        ('', CaseOutcome.PASSED),
        ('<skipped type="pytest.skip" message="no db">skip</skipped>', CaseOutcome.SKIPPED),
        (_failure('assert 1 == 2'), CaseOutcome.FAILED),
        (_failure(_TIMEOUT_MESSAGE), CaseOutcome.TIMED_OUT),
        (_error(_SETUP_TIMEOUT_MESSAGE), CaseOutcome.TIMED_OUT),
        (_error(_CRASH_MESSAGE), CaseOutcome.CENSORED),
        (_failure(_QUOTES_A_TIMEOUT), CaseOutcome.FAILED),
    ],
    ids=['passed', 'skipped', 'failed', 'timed-out', 'timed-out-in-setup', 'worker-crash', 'quotes-a-timeout'],
)
def test_a_rows_outcome_is_classified_by_its_children(child: str, outcome: CaseOutcome) -> None:
    (case,) = iter_junit_cases(_report(_testcase('tests.test_a', 'test_x', 3.0, child)))

    assert case.outcome is outcome


def test_only_timed_out_and_censored_rows_carry_no_duration_of_their_own() -> None:
    assert {outcome for outcome in CaseOutcome if not outcome.has_duration} == {
        CaseOutcome.TIMED_OUT,
        CaseOutcome.CENSORED,
    }


@pytest.mark.parametrize(
    ('case', 'kept'),
    [
        (JunitCase('c', 'n', 10.0, CaseOutcome.PASSED), True),
        (JunitCase('c', 'n', 9.99, CaseOutcome.FAILED), False),
        (JunitCase('c', 'n', 0.1, CaseOutcome.TIMED_OUT), True),
        (JunitCase('c', 'n', 0.02, CaseOutcome.CENSORED), True),
    ],
    ids=['at-floor', 'below-floor', 'timed-out', 'censored'],
)
def test_a_row_is_retained_when_it_has_no_duration_or_reaches_the_floor(case: JunitCase, kept: bool) -> None:
    assert retained(case, 10.0) is kept


def _projected() -> CaseTimingTable:
    report = _report(
        _testcase('tests.test_a', 'test_fast', 0.5),
        _testcase('tests.test_a', 'test_slow', 12.0),
        _testcase('tests.test_a', 'test_failed', 3.0, _failure('assert 1 == 2')),
        _testcase('tests.test_a', 'test_hung', 0.1, _failure(_TIMEOUT_MESSAGE)),
    )
    return CaseTimingTable.project(report, floor_secs=10.0)


def test_a_projected_table_keeps_the_retained_rows_and_counts_the_rest() -> None:
    table = _projected()

    assert table.floor_secs == 10.0
    assert table.rows_below_floor == 2
    assert table.cases == (
        JunitCase('tests.test_a', 'test_slow', 12.0, CaseOutcome.PASSED),
        JunitCase('tests.test_a', 'test_hung', 0.1, CaseOutcome.TIMED_OUT),
    )


def test_a_table_round_trips_through_its_wire_shape() -> None:
    table = _projected()

    wire = json.loads(json.dumps(table.to_wire()))

    assert CaseTimingTable.from_wire(wire) == table
    assert wire == json.loads(json.dumps(dataclasses.asdict(table)))


_SLOW = JunitCase('c', 'n', 12.0, CaseOutcome.PASSED)


def _table(
    *, floor_secs: float = 10.0, rows_below_floor: int = 0, cases: tuple[JunitCase, ...] = (_SLOW,)
) -> CaseTimingTable:
    return CaseTimingTable(floor_secs=floor_secs, rows_below_floor=rows_below_floor, cases=cases)


@pytest.mark.parametrize(
    ('build', 'field', 'value'),
    [
        (lambda: _table(floor_secs=-1.0), 'floor_secs', '-1.0'),
        (lambda: _table(floor_secs=math.nan), 'floor_secs', 'nan'),
        (lambda: _table(floor_secs=math.inf), 'floor_secs', 'inf'),
        (lambda: _table(rows_below_floor=-3), 'rows_below_floor', '-3'),
        (
            lambda: _table(cases=(_SLOW, JunitCase('c', 'test_quick', 4.5, CaseOutcome.PASSED))),
            'cases',
            '4.5',
        ),
    ],
    ids=['negative-floor', 'nan-floor', 'infinite-floor', 'negative-count', 'timed-row-below-floor'],
)
def test_a_table_refuses_a_broken_invariant_naming_the_field_and_value(
    build: Callable[[], CaseTimingTable], field: str, value: str
) -> None:
    with pytest.raises(ValueError, match=field) as raised:
        build()

    assert value in str(raised.value)


def _wire(**overrides: object) -> dict[str, object]:
    return {**json.loads(json.dumps(_projected().to_wire())), **overrides}


def _without(key: str) -> dict[str, object]:
    wire = _wire()
    del wire[key]
    return wire


def _with_case(**overrides: object) -> dict[str, object]:
    row = {'classname': 'tests.test_a', 'name': 'test_slow', 'seconds': 12.0, 'outcome': 'passed'}
    return _wire(cases=[{**row, **overrides}])


@pytest.mark.parametrize(
    ('raw', 'field'),
    [
        ('not a table', 'table'),
        (_without('floor_secs'), 'floor_secs'),
        (_without('cases'), 'cases'),
        (_wire(rows_below_floor='two'), 'rows_below_floor'),
        (_wire(floor_secs='10'), 'floor_secs'),
        (_wire(cases='none'), 'cases'),
        (_with_case(outcome='exploded'), 'outcome'),
        (_with_case(seconds='slow'), 'seconds'),
        (_with_case(classname=7), 'classname'),
    ],
    ids=[
        'not-a-mapping',
        'missing-floor',
        'missing-cases',
        'count-not-int',
        'floor-not-number',
        'cases-not-list',
        'unknown-outcome',
        'seconds-not-number',
        'classname-not-str',
    ],
)
def test_a_malformed_wire_payload_is_refused_naming_the_field(raw: object, field: str) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        CaseTimingTable.from_wire(raw)
