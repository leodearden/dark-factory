"""A park-stop trip escalates and never halts (task 4688, PRD scheduler-pause-halt-retirement).

Part A pins what one trip files: the pure record builder, plus a round trip
through a real EscalationQueue so the structured facts survive persistence.
Part B is PRD §7 boundary row 3, driven through a Harness, its real Scheduler
and a real EscalationQueue, with blocked writes as the only input.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _harness_mock_rig import make_harness_with_mocks, query_events
from escalation.models import Escalation, ParkStopTripFacts
from escalation.queue import EscalationQueue
from shared.project_layout import escalation_queue_dir

from orchestrator.config import OrchestratorConfig
from orchestrator.park_stop_trip import (
    PARK_STOP_CATEGORY,
    PARK_STOP_SENTINEL,
    PARK_STOP_STREAK_SENTINEL,
    PARK_STOP_TRIP_ROLE,
    PARK_STOP_TRIP_SPEC,
    park_stop_escalation,
    park_stop_trip_summary,
)
from orchestrator.pause_policy import PauseClass
from orchestrator.scheduler import Scheduler
from orchestrator.trip_escalation import TripFiling, TripVerdict

FACTS: ParkStopTripFacts = {'blocked_in_window': 15, 'window_secs': 3600.0, 'threshold': 15}
HALT_RETIREMENT_PRD = 'plans/scheduler-pause-halt-retirement-prd.md'
SCHEDULER_SENTINEL = '__scheduler__'
THRESHOLD = 3


def _verdict(filing: TripFiling, suppressed: int = 0) -> TripVerdict:
    return TripVerdict(filing, suppressed_in_window=suppressed, spec=PARK_STOP_TRIP_SPEC)


def _record(filing: TripFiling, suppressed: int = 0, *, escalation_id: str = 'e1'):
    return park_stop_escalation(
        escalation_id=escalation_id,
        verdict=_verdict(filing, suppressed),
        facts=FACTS,
        filing_claimant_run_id='run-1',
    )


class TestWhatATripFiles:
    def test_constants_and_spec(self) -> None:
        assert PARK_STOP_SENTINEL == '__park_stop__'
        assert PARK_STOP_STREAK_SENTINEL == '__park_stop_streak__'
        assert PARK_STOP_CATEGORY == 'park_stop_exceeded'
        assert PARK_STOP_TRIP_SPEC.sentinel == PARK_STOP_SENTINEL
        assert PARK_STOP_TRIP_SPEC.streak_sentinel == PARK_STOP_STREAK_SENTINEL
        assert PARK_STOP_TRIP_SPEC.category == PARK_STOP_CATEGORY

    def test_trip_record_carries_structured_facts(self) -> None:
        esc = _record(TripFiling.TRIP)
        assert esc.id == 'e1'
        assert esc.task_id == PARK_STOP_SENTINEL
        assert esc.category == 'park_stop_exceeded'
        assert esc.level == 1
        assert esc.severity == 'blocking'
        assert esc.agent_role == PARK_STOP_TRIP_ROLE
        assert esc.park_stop_trip == FACTS
        assert esc.filing_claimant_run_id == 'run-1'
        assert esc.summary == park_stop_trip_summary(FACTS)
        assert len(esc.summary) <= 200

    def test_summary_names_count_window_threshold_and_no_pause(self) -> None:
        summary = park_stop_trip_summary(FACTS)
        assert '15 tasks' in summary
        assert '1h' in summary
        assert 'threshold 15' in summary
        assert 'dispatch not paused' in summary

    def test_trip_detail_cites_prd_and_says_resolving_changes_nothing(self) -> None:
        detail = _record(TripFiling.TRIP).detail
        assert HALT_RETIREMENT_PRD in detail
        assert 'Resolving this record changes nothing about dispatch' in detail
        assert 'suppressed' not in detail

    def test_streak_record_files_on_streak_sentinel(self) -> None:
        esc = _record(TripFiling.STREAK, suppressed=4)
        assert esc.task_id == PARK_STOP_STREAK_SENTINEL
        assert esc.category == PARK_STOP_CATEGORY
        assert esc.summary == 'streak: ' + park_stop_trip_summary(FACTS)
        assert '4 further trips' in esc.detail
        assert 'suppressed' in esc.detail

    def test_suppressed_verdict_is_refused(self) -> None:
        with pytest.raises(ValueError, match='suppressed'):
            _record(TripFiling.SUPPRESSED)

    def test_round_trip_through_a_real_queue_keeps_fact_types(self, tmp_path: Path) -> None:
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_record(TripFiling.TRIP, escalation_id=queue.make_id(PARK_STOP_SENTINEL)))
        [stored] = queue.get_by_task(PARK_STOP_SENTINEL, status='pending')
        facts = stored.park_stop_trip
        assert facts == FACTS
        assert facts is not None
        assert type(facts['blocked_in_window']) is int
        assert type(facts['window_secs']) is float


class _Rig:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        harness, mock_run_store, event_store = make_harness_with_mocks(tmp_path)
        harness.config = OrchestratorConfig(
            project_root=tmp_path,
            park_stop_enabled=True,
            park_stop_parked_threshold=THRESHOLD,
            park_stop_parked_window_hours=1.0,
            park_stop_streak_threshold=2,
            park_stop_streak_window_secs=3600.0,
        )
        self.clock = [1_000_000.0]
        harness.scheduler = Scheduler(
            harness.config,
            callbacks=harness.scheduler.callbacks,
            monotonic_clock_source=lambda: self.clock[0],
        )
        harness.scheduler.finish_startup()
        self.queue = EscalationQueue(escalation_queue_dir(tmp_path))
        harness._escalation_queue = self.queue
        monkeypatch.setattr('orchestrator.scheduler.mcp_call', AsyncMock(return_value={}))
        self.harness = harness
        self.run_store: MagicMock = mock_run_store
        self.event_store = event_store
        self._next_task = 0

    async def block(self, count: int) -> None:
        for _ in range(count):
            self._next_task += 1
            await self.harness.scheduler.set_task_status(str(self._next_task), 'blocked')

    async def trip(self) -> None:
        """One crossing: drain the window, then fill it to threshold."""
        self.clock[0] += 3601.0
        await self.block(THRESHOLD)

    def pending_on(self, task_id: str) -> list[Escalation]:
        return self.queue.get_by_task(task_id, status='pending')

    def park_stop_records(self) -> list[Escalation]:
        return [e for e in self.queue.get_pending() if e.category == PARK_STOP_CATEGORY]

    def assert_not_paused(self) -> None:
        assert self.harness.scheduler.is_paused is False
        assert self.harness.scheduler.get_state_snapshot().is_paused is False


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Rig:
    return _Rig(tmp_path, monkeypatch)


class TestBoundaryRow3:
    @pytest.mark.asyncio
    async def test_threshold_blocked_writes_file_one_record_and_pause_nothing(
        self, rig: _Rig,
    ) -> None:
        await rig.block(THRESHOLD)

        assert query_events(rig.event_store, 'scheduler_paused') == []
        rig.assert_not_paused()
        rig.run_store.save_scheduler_pause.assert_not_called()
        assert rig.pending_on(SCHEDULER_SENTINEL) == []
        [record] = rig.pending_on(PARK_STOP_SENTINEL)
        assert record.category == 'park_stop_exceeded'
        assert record.level == 1
        assert record.park_stop_trip == {
            'blocked_in_window': THRESHOLD, 'window_secs': 3600.0, 'threshold': THRESHOLD,
        }

    @pytest.mark.asyncio
    async def test_repeated_crossings_file_one_trip_and_one_streak_record(
        self, rig: _Rig,
    ) -> None:
        for _ in range(4):
            await rig.trip()

        [trip] = rig.pending_on(PARK_STOP_SENTINEL)
        [streak] = rig.pending_on(PARK_STOP_STREAK_SENTINEL)
        assert streak.category == PARK_STOP_CATEGORY
        assert streak.summary == f'streak: {trip.summary}'
        assert len(rig.park_stop_records()) == 2
        rig.assert_not_paused()


class TestSentinelIsolation:
    @pytest.mark.asyncio
    async def test_an_open_pause_l1_does_not_suppress_a_trip(self, rig: _Rig) -> None:
        rig.queue.submit(Escalation(
            id=rig.queue.make_id(SCHEDULER_SENTINEL),
            task_id=SCHEDULER_SENTINEL,
            agent_role='test-filer',
            severity='blocking',
            category='scheduler_paused',
            summary='held',
            level=1,
        ))

        await rig.block(THRESHOLD)

        assert len(rig.pending_on(PARK_STOP_SENTINEL)) == 1

    @pytest.mark.asyncio
    async def test_an_open_park_stop_record_does_not_swallow_a_real_pause_l1(
        self, rig: _Rig,
    ) -> None:
        await rig.block(THRESHOLD)
        assert len(rig.pending_on(PARK_STOP_SENTINEL)) == 1

        await rig.harness.pause_scheduler('watcher_crashloop: t', PauseClass.WATCHER_GUARD)

        [pause_l1] = rig.pending_on(SCHEDULER_SENTINEL)
        assert pause_l1.category == 'scheduler_paused'

    @pytest.mark.asyncio
    async def test_resolving_the_park_stop_record_resumes_nothing(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = rig.harness
        await harness.pause_scheduler('watcher_crashloop: t', PauseClass.WATCHER_GUARD)
        await rig.block(THRESHOLD)
        [record] = rig.pending_on(PARK_STOP_SENTINEL)
        # A resolved non-__scheduler__ sentinel takes the generic orphan-unblock
        # path, which reads and writes the task store; keep it off live MCP.
        scheduler = harness.scheduler
        monkeypatch.setattr(scheduler, 'get_task', AsyncMock(return_value=None))
        monkeypatch.setattr(scheduler, 'get_status', AsyncMock(return_value=None))
        monkeypatch.setattr(scheduler, 'set_task_status', AsyncMock())
        monkeypatch.setattr(scheduler, 'update_task', AsyncMock(return_value=True))

        resolved = rig.queue.resolve(record.id, 'triaged the blocked burst')
        assert resolved is not None
        harness._on_escalation_resolved(resolved)
        await asyncio.gather(*list(harness._background_tasks))

        assert harness.scheduler.is_paused is True
        assert harness.scheduler.pause_class is PauseClass.WATCHER_GUARD


class TestATripWhilePausedForAnotherClass:
    @pytest.mark.asyncio
    async def test_it_still_escalates_and_leaves_the_held_pause_alone(self, rig: _Rig) -> None:
        await rig.harness.pause_scheduler('watcher_crashloop: t', PauseClass.WATCHER_GUARD)

        await rig.block(THRESHOLD)

        assert len(rig.pending_on(PARK_STOP_SENTINEL)) == 1
        assert rig.harness.scheduler.pause_class is PauseClass.WATCHER_GUARD
        rig.run_store.save_scheduler_pause.assert_called_once()


class TestReportingFailuresNeverFailTheWrite:
    @pytest.mark.asyncio
    async def test_without_a_queue_the_writes_complete_and_nothing_pauses(
        self, rig: _Rig,
    ) -> None:
        rig.harness._escalation_queue = None

        await rig.block(THRESHOLD)

        assert rig.harness.scheduler.parked_window_churn_count == THRESHOLD
        rig.assert_not_paused()
        rig.run_store.save_scheduler_pause.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_failing_submit_is_logged_and_the_writes_complete(
        self,
        rig: _Rig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(rig.queue, 'submit', MagicMock(side_effect=OSError('disk full')))

        with caplog.at_level(logging.WARNING, logger='orchestrator.harness'):
            await rig.block(THRESHOLD)

        assert 'Failed to file the park-stop escalation' in caplog.text
        assert rig.park_stop_records() == []
        rig.assert_not_paused()
        rig.run_store.save_scheduler_pause.assert_not_called()
