"""DegradedLaneAlarm: a remote task verify that lost its lane reports a cold-build fallback.

PRD ``plans/task-verify-lanes-prd.md`` §5 C9, aligned by Leo's 2026-11-23
ruling (task 11488): the first occurrence escalates, later ones append, and
only an investigation closes the record. Driven through the public seam with a
real reporter bound to a real queue and event store on disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _cold_fallback_fixtures import ReportedStores, bound_reporter
from escalation.categories import EscalationCategory

from orchestrator.cold_fallback import ColdFallbackReporter, ColdFallbackSite, ShortfallReason
from orchestrator.task_verify_lane import LaneNote
from orchestrator.task_verify_lane_alarm import LANE_NOTE_SHORTFALLS, DegradedLaneAlarm
from orchestrator.verify import VerifyResult

_COMMIT = 'c' * 40
_OTHER_COMMIT = 'd' * 40
_DEGRADED_NOTES = [note for note in LaneNote if note is not LaneNote.NONE]


def _lane_result(lane: str = '', kept: bool = False, note: str = '') -> VerifyResult:
    return VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='green',
        host_lane=lane, host_lane_kept=kept, host_lane_note=note,
    )


_NO_FREE_LANE = _lane_result('', False, LaneNote.NO_FREE_LANE)
_KEPT = _lane_result('_task-verify-0', True, '')


@pytest.fixture
def stores(tmp_path: Path) -> ReportedStores:
    return bound_reporter(tmp_path)


def _task_verify_lane_pending(stores: ReportedStores, reason: ShortfallReason):
    return stores.pending(ColdFallbackSite.TASK_VERIFY_LANE, reason)


class TestEveryLaneNoteReports:
    @pytest.mark.parametrize('note', _DEGRADED_NOTES, ids=lambda note: note.value)
    def test_the_first_degraded_result_files_one_l1(
        self, stores: ReportedStores, note: LaneNote,
    ) -> None:
        alarm = DegradedLaneAlarm(stores.reporter)

        reported = alarm.observe('laptop', _lane_result('', False, note), commit=_COMMIT)

        assert reported is not None
        [record] = _task_verify_lane_pending(stores, LANE_NOTE_SHORTFALLS[note])
        assert record.category == EscalationCategory.COLD_BUILD_FALLBACK
        assert record.level == 1
        for fact in ('laptop', _COMMIT, note.value):
            assert fact in record.detail
        assert len(stores.all_pending()) == 1

    def test_a_note_outside_lane_note_reports_as_lane_prepare_failed(
        self, stores: ReportedStores,
    ) -> None:
        alarm = DegradedLaneAlarm(stores.reporter)

        reported = alarm.observe(
            'laptop', _lane_result('', False, 'some_future_note'), commit=_COMMIT,
        )

        assert reported is not None
        [record] = _task_verify_lane_pending(stores, ShortfallReason.LANE_PREPARE_FAILED)
        assert 'some_future_note' in record.detail
        assert len(stores.all_pending()) == 1

    def test_a_second_host_with_the_same_note_appends(self, stores: ReportedStores) -> None:
        alarm = DegradedLaneAlarm(stores.reporter)
        alarm.observe('laptop', _NO_FREE_LANE, commit=_COMMIT)
        [filed] = _task_verify_lane_pending(stores, ShortfallReason.NO_FREE_LANE)

        alarm.observe('desktop', _NO_FREE_LANE, commit=_OTHER_COMMIT)

        [appended] = _task_verify_lane_pending(stores, ShortfallReason.NO_FREE_LANE)
        assert appended.id == filed.id
        assert appended.dedupe_count == 1
        assert 'laptop' in appended.detail
        assert 'desktop' in appended.detail


class TestDeliberateRunsReportNothing:
    @pytest.mark.parametrize('result', [
        pytest.param(_lane_result(), id='lanes-off'),
        pytest.param(_KEPT, id='kept'),
        pytest.param(_lane_result('_task-verify-0', False, ''), id='new-or-reset-lane-first-run'),
    ])
    def test_nothing_is_filed_or_emitted(self, stores: ReportedStores, result: VerifyResult) -> None:
        alarm = DegradedLaneAlarm(stores.reporter)

        reported = alarm.observe('laptop', result, commit=_COMMIT)

        assert reported is None
        assert stores.all_pending() == []
        assert stores.events() == []


def test_a_healthy_result_does_not_close_the_record(stores: ReportedStores) -> None:
    """Investigation, not recovery, closes it (Leo's 2026-11-23 ruling)."""
    alarm = DegradedLaneAlarm(stores.reporter)
    alarm.observe('laptop', _NO_FREE_LANE, commit=_COMMIT)
    [filed] = _task_verify_lane_pending(stores, ShortfallReason.NO_FREE_LANE)

    alarm.observe('laptop', _KEPT, commit=_OTHER_COMMIT)

    assert _task_verify_lane_pending(stores, ShortfallReason.NO_FREE_LANE) == [filed]


def test_an_unbound_reporter_files_nothing_and_never_raises(stores: ReportedStores) -> None:
    unbound = ColdFallbackReporter(project_id='p', host='workstation')
    alarm = DegradedLaneAlarm(unbound)

    reports = [alarm.observe('laptop', _NO_FREE_LANE, commit=_COMMIT) for _ in range(10)]
    unbound.bind(escalation_queue=stores.queue, event_store=None, filing_claimant_run_id=None)

    assert all(report is not None for report in reports)
    assert stores.all_pending() == []
