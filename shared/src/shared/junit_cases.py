"""Per-test junit rows as typed values, and the floor-cut table of them a remote verify leg ships back.

A junit ``<testcase>`` becomes a :class:`JunitCase`.  Its ``seconds`` is the
per-test total, setup + call + teardown, which is what a timeout mark bounds.
Its :class:`CaseOutcome` is decided once, here, by :func:`case_outcome`, so the
host that ran a leg and the host that reads its rows back classify a row by
one rule:

* a row whose ``<error>``/``<failure>`` message reports an xdist worker crash
  is :attr:`CaseOutcome.CENSORED`;
* a row whose message IS pytest-timeout's failure
  (``pytest_timeout.PYTEST_FAILURE_MESSAGE``, as junitxml words a call
  failure or a setup or teardown error) is :attr:`CaseOutcome.TIMED_OUT`; a
  message that merely quotes that text, say a child pytest's output, is not.

Neither a censored nor a timed-out row's ``seconds`` is the duration of a test
that ran to its own end, so :func:`retained` keeps such a row whatever the
floor.  A :class:`CaseTimingTable` is one report cut at a floor: the retained
rows, and a count of the rest.

Pure stdlib, registered in ``shared/tests/test_pure_stdlib_leaves.py``.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed import SupportsRead

__all__ = [
    'CaseOutcome',
    'CaseTimingTable',
    'JunitCase',
    'case_outcome',
    'iter_junit_cases',
    'retained',
]

_WORKER_CRASH = re.compile(r"worker '[^']+' crashed while running")
_PYTEST_TIMEOUT = re.compile(
    r'(?:failed on (?:setup|teardown) with ")?Failed: Timeout \(>[0-9.]+s\) from pytest-timeout\.'
)


class CaseOutcome(StrEnum):
    """What a junit row says happened; TIMED_OUT and CENSORED rows carry no duration of their own."""

    PASSED = 'passed'
    FAILED = 'failed'
    SKIPPED = 'skipped'
    TIMED_OUT = 'timed_out'
    CENSORED = 'censored'

    @property
    def has_duration(self) -> bool:
        """Whether the row's junit ``time`` is the duration of a test that ran to its own end."""
        return self not in (CaseOutcome.TIMED_OUT, CaseOutcome.CENSORED)


@dataclass(frozen=True)
class JunitCase:
    """One junit row: ``seconds`` is the per-test total, setup + call + teardown."""

    classname: str
    name: str
    seconds: float
    outcome: CaseOutcome


def case_outcome(children: Iterable[tuple[str, str]]) -> CaseOutcome:
    """The outcome of a row whose child elements are *children*, each a ``(tag, message)`` pair."""
    tags_and_messages = tuple(children)
    messages = [message for tag, message in tags_and_messages if tag in ('error', 'failure')]
    if any(_WORKER_CRASH.search(message) for message in messages):
        return CaseOutcome.CENSORED
    if any(_PYTEST_TIMEOUT.match(message) for message in messages):
        return CaseOutcome.TIMED_OUT
    if messages:
        return CaseOutcome.FAILED
    if any(tag == 'skipped' for tag, _message in tags_and_messages):
        return CaseOutcome.SKIPPED
    return CaseOutcome.PASSED


def iter_junit_cases(report: SupportsRead[bytes]) -> Iterator[JunitCase]:
    """Stream *report*'s rows in report order; a missing or unparseable ``time`` reads as 0.0.

    Raises ``xml.etree.ElementTree.ParseError`` when *report* is not XML.
    """
    for _event, element in ET.iterparse(report, events=('end',)):
        if element.tag != 'testcase':
            continue
        case = JunitCase(
            classname=element.get('classname', ''),
            name=element.get('name', ''),
            seconds=_seconds(element.get('time')),
            outcome=case_outcome((child.tag, child.get('message', '')) for child in element),
        )
        element.clear()
        yield case


def retained(case: JunitCase, floor_secs: float) -> bool:
    """Whether *case* survives a cut at *floor_secs*: it has no duration of its own, or reaches the floor."""
    return not case.outcome.has_duration or case.seconds >= floor_secs


@dataclass(frozen=True)
class CaseTimingTable:
    """One junit report cut at ``floor_secs``: every :func:`retained` row in report order, and a count of the rest."""

    floor_secs: float
    rows_below_floor: int
    cases: tuple[JunitCase, ...]

    def __post_init__(self) -> None:
        _require(
            math.isfinite(self.floor_secs) and self.floor_secs >= 0,
            'floor_secs',
            self.floor_secs,
            'a finite number of seconds, at least 0',
        )
        _require(self.rows_below_floor >= 0, 'rows_below_floor', self.rows_below_floor, 'a count, at least 0')
        for case in self.cases:
            _require(
                retained(case, self.floor_secs), 'cases', case, f'only rows retained at floor_secs {self.floor_secs}'
            )

    @classmethod
    def project(cls, report: SupportsRead[bytes], *, floor_secs: float) -> CaseTimingTable:
        """*report*'s rows cut at *floor_secs*."""
        kept: list[JunitCase] = []
        below = 0
        for case in iter_junit_cases(report):
            if retained(case, floor_secs):
                kept.append(case)
            else:
                below += 1
        return cls(floor_secs, below, tuple(kept))

    def to_wire(self) -> dict[str, object]:
        """The table as plain JSON values, shaped as ``dataclasses.asdict`` shapes it."""
        return {
            'floor_secs': self.floor_secs,
            'rows_below_floor': self.rows_below_floor,
            'cases': [
                {'classname': case.classname, 'name': case.name, 'seconds': case.seconds, 'outcome': case.outcome.value}
                for case in self.cases
            ],
        }

    @classmethod
    def from_wire(cls, raw: object) -> CaseTimingTable:
        """The table :meth:`to_wire` shaped as *raw*; TypeError or ValueError naming the field it refuses."""
        table = _mapping(raw, 'timing table')
        rows = _field(table, 'cases')
        if not isinstance(rows, (list, tuple)):
            raise TypeError(f'cases = {rows!r}: expected a list of rows')
        return cls(
            floor_secs=_float(table, 'floor_secs'),
            rows_below_floor=_int(table, 'rows_below_floor'),
            cases=tuple(_case_from_wire(row, f'cases[{index}]') for index, row in enumerate(rows)),
        )


def _case_from_wire(raw: object, at: str) -> JunitCase:
    row = _mapping(raw, at)
    outcome = _str(row, 'outcome', at)
    try:
        typed_outcome = CaseOutcome(outcome)
    except ValueError:
        raise ValueError(f'{at}.outcome = {outcome!r}: expected one of {", ".join(CaseOutcome)}') from None
    return JunitCase(
        classname=_str(row, 'classname', at),
        name=_str(row, 'name', at),
        seconds=_float(row, 'seconds', at),
        outcome=typed_outcome,
    )


def _mapping(raw: object, at: str) -> Mapping[str, object]:
    if not isinstance(raw, Mapping):
        raise TypeError(f'{at} = {raw!r}: expected a mapping')
    return raw


def _field(raw: Mapping[str, object], key: str, at: str | None = None) -> object:
    if key not in raw:
        raise ValueError(f'{_named(key, at)} is missing')
    return raw[key]


def _str(raw: Mapping[str, object], key: str, at: str | None = None) -> str:
    value = _field(raw, key, at)
    if not isinstance(value, str):
        raise TypeError(f'{_named(key, at)} = {value!r}: expected a string')
    return value


def _int(raw: Mapping[str, object], key: str, at: str | None = None) -> int:
    value = _field(raw, key, at)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{_named(key, at)} = {value!r}: expected a count')
    return value


def _float(raw: Mapping[str, object], key: str, at: str | None = None) -> float:
    value = _field(raw, key, at)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{_named(key, at)} = {value!r}: expected a number of seconds')
    return float(value)


def _named(key: str, at: str | None) -> str:
    return key if at is None else f'{at}.{key}'


def _require(holds: bool, field: str, value: object, expected: str) -> None:
    if not holds:
        raise ValueError(f'{field} = {value!r}: expected {expected}')


def _seconds(raw: str | None) -> float:
    try:
        return float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0
