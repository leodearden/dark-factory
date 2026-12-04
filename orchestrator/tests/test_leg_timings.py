"""Contract of orchestrator/src/orchestrator/leg_timings.py: a leg's junit reports, cut into the tables that cross the wire."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest
import pytest_timeout
from shared.junit_cases import CaseOutcome, CaseTimingTable, JunitCase
from shared.testing_ceiling_anchors import CeilingAnchor, evidence_floor_secs, registered_anchors

from orchestrator.leg_timings import JunitReportRef, LegCaseTimings, case_timings_of

_TIMEOUT_MESSAGE = f'Failed: {pytest_timeout.PYTEST_FAILURE_MESSAGE % 1.0}'


def _write_junit(path: Path, classname: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" tests="2">'
        f'<testcase classname="{classname}" name="test_fast" time="0.01" />'
        f'<testcase classname="{classname}" name="test_hung" time="1.2">'
        f'<failure message={quoteattr(_TIMEOUT_MESSAGE)}>trace</failure></testcase>'
        '</testsuite></testsuites>',
        encoding='utf-8',
    )
    return path


def _hung(classname: str) -> JunitCase:
    return JunitCase(classname, 'test_hung', 1.2, CaseOutcome.TIMED_OUT)


def test_each_report_becomes_its_legs_table_cut_at_the_evidence_floor(tmp_path: Path) -> None:
    refs = (
        JunitReportRef(_write_junit(tmp_path / 'a.xml', 'tests.test_a'), 'pkg', None),
        JunitReportRef(_write_junit(tmp_path / 'b.xml', 'tests.scripts.test_b'), 'tests/scripts', 'seg1'),
    )
    floor = evidence_floor_secs(registered_anchors())

    timings = case_timings_of(refs)

    assert timings == (
        LegCaseTimings('pkg', None, CaseTimingTable(floor, 1, (_hung('tests.test_a'),))),
        LegCaseTimings('tests/scripts', 'seg1', CaseTimingTable(floor, 1, (_hung('tests.scripts.test_b'),))),
    )


def test_a_missing_report_contributes_nothing_and_logs_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    refs = (
        JunitReportRef(tmp_path / 'never-written.xml', 'pkg', None),
        JunitReportRef(_write_junit(tmp_path / 'b.xml', 'tests.test_b'), 'shared', None),
    )

    with caplog.at_level(logging.DEBUG, logger='orchestrator.leg_timings'):
        timings = case_timings_of(refs)

    assert timings is not None
    assert [leg.module_prefix for leg in timings] == ['shared']
    assert caplog.records == []


def test_a_report_that_is_not_xml_contributes_nothing_and_warns_naming_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    garbled = tmp_path / 'garbled.xml'
    garbled.write_text('this is a pytest log, not xml', encoding='utf-8')
    refs = (
        JunitReportRef(garbled, 'pkg', None),
        JunitReportRef(_write_junit(tmp_path / 'b.xml', 'tests.test_b'), 'shared', None),
    )

    with caplog.at_level(logging.WARNING, logger='orchestrator.leg_timings'):
        timings = case_timings_of(refs)

    assert timings is not None
    assert [leg.module_prefix for leg in timings] == ['shared']
    (warning,) = caplog.records
    assert warning.levelno == logging.WARNING
    assert str(garbled) in warning.getMessage()


def _unreadable_anchors() -> tuple[CeilingAnchor, ...]:
    raise OSError('shared/pyproject.toml is not where an editable install would put it')


@pytest.mark.parametrize(
    'read_anchors', [_unreadable_anchors, tuple], ids=['anchors-unreadable', 'no-anchors'],
)
def test_an_uncomputable_evidence_floor_ships_nothing_and_warns(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    read_anchors: Callable[[], tuple[CeilingAnchor, ...]],
) -> None:
    refs = (JunitReportRef(_write_junit(tmp_path / 'a.xml', 'tests.test_a'), 'pkg', None),)

    with caplog.at_level(logging.WARNING, logger='orchestrator.leg_timings'):
        timings = case_timings_of(refs, read_anchors=read_anchors)

    assert timings is None
    (warning,) = caplog.records
    assert 'evidence floor' in warning.getMessage()


@pytest.mark.parametrize('names', [(), ('never-written.xml',)], ids=['no-reports', 'only-missing-reports'])
def test_no_projectable_report_is_none(tmp_path: Path, names: tuple[str, ...]) -> None:
    assert case_timings_of(tuple(JunitReportRef(tmp_path / name, 'pkg', None) for name in names)) is None


def test_a_legs_timings_round_trip_through_their_wire_shape() -> None:
    timings = LegCaseTimings(
        'tests/scripts', 'seg1', CaseTimingTable(45.48, 3, (_hung('tests.scripts.test_b'),))
    )

    assert LegCaseTimings.from_wire(json.loads(json.dumps(timings.to_wire()))) == timings
