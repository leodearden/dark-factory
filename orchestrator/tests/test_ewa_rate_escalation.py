"""An EWA trip escalates and never halts (task 4687, PRD scheduler-pause-halt-retirement).

Boundary rows 1-2 of the PRD §7 table, driven through Harness._maybe_write_digest
against a real EscalationQueue in the directory the digest aggregates, so the
storm share on the record is the digest's own.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _harness_mock_rig import make_harness_with_mocks, query_events
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.cost_store import CostStore
from shared.project_layout import escalation_queue_dir

import orchestrator.digest as digest_mod
from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness
from orchestrator.pause_policy import PauseClass
from orchestrator.run_store import RunStore

EWA_SENTINEL = '__ewa_rate__'
EWA_STREAK_SENTINEL = '__ewa_rate_streak__'
EWA_CATEGORY = 'ewa_rate_exceeded'
SCHEDULER_SENTINEL = '__scheduler__'
EWA_FACT_KEYS = {
    'ewa', 'threshold', 'ratio', 'window_secs', 'dones_in_window',
    'submissions_in_step', 'dominant_category',
}
RETRY_CAP_TRIP = {'requeue_cause': 'warm_lane_steal_failed', 'cap': 5, 'requeue_count': 5}


@pytest_asyncio.fixture
async def cost_store(tmp_path: Path):
    store = CostStore(tmp_path / 'cost.db')
    await store.open()
    yield store
    await store.close()


class _Rig:
    def __init__(self, tmp_path: Path, cost_store: CostStore, *, threshold: float) -> None:
        harness, mock_run_store, event_store = make_harness_with_mocks(tmp_path)
        harness.config = OrchestratorConfig(
            project_root=tmp_path,
            digest_every_n_escalations=1,
            digest_ewa_threshold=threshold,
            digest_ewa_alpha=1.0,
            digest_ewa_streak_threshold=3,
            digest_ewa_streak_window_secs=3600.0,
        )
        harness.cost_store = cost_store
        self.queue = EscalationQueue(escalation_queue_dir(tmp_path))
        harness._escalation_queue = self.queue
        self.harness = harness
        self.run_store: MagicMock = mock_run_store
        self.event_store = event_store
        self.tmp_path = tmp_path

    def pending_on(self, task_id: str) -> list[Escalation]:
        return self.queue.get_by_task(task_id, status='pending')

    def ewa_records(self) -> list[Escalation]:
        return [e for e in self.queue.get_pending() if e.category == EWA_CATEGORY]

    def digest_markdown(self) -> str:
        files = sorted((self.tmp_path / 'data' / 'digests').glob('digest-*.md'))
        return files[-1].read_text()


@pytest.fixture
def rig(tmp_path: Path, cost_store: CostStore) -> _Rig:
    return _Rig(tmp_path, cost_store, threshold=0.01)


async def _tripping_step(harness: Harness, submissions: int = 1) -> None:
    harness._escalation_event_count += submissions
    harness._escalation_submit_count += submissions
    await harness._maybe_write_digest()


def _submit(queue: EscalationQueue, task_id: str, *, category: str, level: int, **fields: object) -> str:
    escalation = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='test-filer',
        severity='blocking',
        category=category,
        summary=f'{category} for task {task_id}',
        level=level,
    )
    return queue.submit(dataclasses.replace(escalation, **fields))


def _seed_retry_cap_storm(queue: EscalationQueue, **retry_cap_fields: object) -> None:
    for task_id in ('101', '102', '103'):
        _submit(queue, task_id, category='retry_cap_exhausted', level=1, **retry_cap_fields)
    _submit(queue, '104', category='design_concern', level=0)


def _the_ewa_record(rig: _Rig) -> Escalation:
    [record] = rig.pending_on(EWA_SENTINEL)
    return record


class TestATripEscalatesAndNeverHalts:
    @pytest.mark.asyncio
    async def test_one_tripping_step_files_one_ewa_record_and_pauses_nothing(
        self, rig: _Rig,
    ) -> None:
        await _tripping_step(rig.harness)

        assert rig.harness.scheduler.is_paused is False
        assert rig.harness.scheduler.get_state_snapshot().is_paused is False
        rig.run_store.save_scheduler_pause.assert_not_called()
        assert query_events(rig.event_store, 'scheduler_paused') == []
        assert rig.pending_on(SCHEDULER_SENTINEL) == []

        record = _the_ewa_record(rig)
        assert record.category == EWA_CATEGORY
        assert record.level == 1
        assert record.severity == 'blocking'
        assert record.agent_role == digest_mod.EWA_RATE_TRIP_ROLE
        facts = record.ewa_rate_trip
        assert facts is not None
        assert set(facts) == EWA_FACT_KEYS
        assert facts['ewa'] == rig.harness._ewa_value
        assert facts['threshold'] == 0.01
        assert facts['submissions_in_step'] == 1
        assert facts['dones_in_window'] == 0
        assert facts['ratio'] == 1.0
        assert facts['window_secs'] > 0

        assert '**TRIPPED**' in rig.digest_markdown()

    @pytest.mark.asyncio
    async def test_a_below_threshold_step_files_nothing(
        self, tmp_path: Path, cost_store: CostStore,
    ) -> None:
        rig = _Rig(tmp_path, cost_store, threshold=1e9)

        await _tripping_step(rig.harness)

        assert rig.ewa_records() == []
        assert rig.harness.scheduler.is_paused is False

    @pytest.mark.asyncio
    async def test_without_a_queue_a_trip_writes_its_digest_and_does_not_pause(
        self, rig: _Rig,
    ) -> None:
        rig.harness._escalation_queue = None

        await _tripping_step(rig.harness)

        assert '**TRIPPED**' in rig.digest_markdown()
        assert rig.harness.scheduler.is_paused is False
        rig.run_store.save_scheduler_pause.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_failing_submit_is_logged_and_the_digest_step_completes(
        self,
        rig: _Rig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(rig.queue, 'submit', MagicMock(side_effect=OSError('disk full')))

        with caplog.at_level(logging.WARNING, logger='orchestrator.harness'):
            await _tripping_step(rig.harness)

        assert 'Failed to file the EWA rate escalation' in caplog.text
        assert '**TRIPPED**' in rig.digest_markdown()
        assert rig.ewa_records() == []
        assert rig.harness.scheduler.is_paused is False
        rig.run_store.save_scheduler_pause.assert_not_called()


class TestTheStormShareRidesOnTheRecord:
    @pytest.mark.asyncio
    async def test_the_summary_and_facts_name_the_dominant_category(self, rig: _Rig) -> None:
        _seed_retry_cap_storm(rig.queue)

        await _tripping_step(rig.harness, submissions=4)

        record = _the_ewa_record(rig)
        assert re.search(r'· storm: 3/4 retry_cap_exhausted$', record.summary)
        assert record.ewa_rate_trip is not None
        assert record.ewa_rate_trip['dominant_category'] == {
            'category': 'retry_cap_exhausted', 'count': 3, 'total': 4, 'top_cause': None,
        }
        assert '3/4 retry_cap_exhausted' in rig.digest_markdown()

    @pytest.mark.asyncio
    async def test_the_sub_cause_is_carried_through(self, rig: _Rig) -> None:
        _seed_retry_cap_storm(rig.queue, retry_cap_trip=RETRY_CAP_TRIP)

        await _tripping_step(rig.harness, submissions=4)

        record = _the_ewa_record(rig)
        assert re.search(
            r'· storm: 3/4 retry_cap_exhausted\(warm_lane_steal_failed\)$', record.summary,
        )
        assert record.ewa_rate_trip is not None
        share = record.ewa_rate_trip['dominant_category']
        assert share is not None
        assert share['top_cause'] == {'cause': 'warm_lane_steal_failed', 'count': 3}

    @pytest.mark.asyncio
    async def test_an_empty_window_carries_no_storm(self, rig: _Rig) -> None:
        await _tripping_step(rig.harness)

        record = _the_ewa_record(rig)
        assert 'storm:' not in record.summary
        assert record.ewa_rate_trip is not None
        assert record.ewa_rate_trip['dominant_category'] is None


class TestRepeatedTripsAreCapped:
    @pytest.mark.asyncio
    async def test_five_tripping_steps_file_one_trip_and_one_streak_record(
        self, rig: _Rig,
    ) -> None:
        for _ in range(5):
            await _tripping_step(rig.harness)

        [trip] = rig.pending_on(EWA_SENTINEL)
        [streak] = rig.pending_on(EWA_STREAK_SENTINEL)
        assert streak.category == EWA_CATEGORY
        assert streak.level == 1
        assert streak.ewa_rate_trip is not None
        assert streak.summary == f'streak: {trip.summary}'
        assert '3 further trips inside the streak window were suppressed' in streak.detail
        assert 'were suppressed' not in trip.detail
        assert len(rig.ewa_records()) == 2
        assert rig.harness.scheduler.is_paused is False
        rig.run_store.save_scheduler_pause.assert_not_called()


class TestSentinelIsolation:
    @pytest.mark.asyncio
    async def test_an_open_ewa_record_does_not_swallow_a_real_pause_l1(self, rig: _Rig) -> None:
        await _tripping_step(rig.harness)
        assert len(rig.pending_on(EWA_SENTINEL)) == 1

        await rig.harness.pause_scheduler('watcher_crashloop: test', PauseClass.WATCHER_GUARD)

        [pause_l1] = rig.pending_on(SCHEDULER_SENTINEL)
        assert pause_l1.category == 'scheduler_paused'

    @pytest.mark.asyncio
    async def test_an_open_pause_l1_does_not_suppress_an_ewa_trip(self, rig: _Rig) -> None:
        _submit(rig.queue, SCHEDULER_SENTINEL, category='scheduler_paused', level=1)

        await _tripping_step(rig.harness)

        assert len(rig.pending_on(EWA_SENTINEL)) == 1

    @pytest.mark.asyncio
    async def test_resolving_the_ewa_record_resumes_nothing(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = rig.harness
        # A resolved non-__scheduler__ sentinel takes the generic orphan-unblock
        # path, which reads and writes the task store; keep it off live MCP.
        scheduler = harness.scheduler
        monkeypatch.setattr(scheduler, 'get_task', AsyncMock(return_value=None))
        monkeypatch.setattr(scheduler, 'get_status', AsyncMock(return_value=None))
        monkeypatch.setattr(scheduler, 'set_task_status', AsyncMock())
        monkeypatch.setattr(scheduler, 'update_task', AsyncMock(return_value=True))
        await harness.pause_scheduler('watcher_crashloop: test', PauseClass.WATCHER_GUARD)
        await _tripping_step(harness)
        record = _the_ewa_record(rig)

        resolved = rig.queue.resolve(record.id, 'triaged the storm')
        assert resolved is not None
        harness._on_escalation_resolved(resolved)
        await asyncio.gather(*list(harness._background_tasks))

        assert harness.scheduler.is_paused is True
        assert harness.scheduler.pause_class is PauseClass.WATCHER_GUARD


class TestATripWhilePausedForAnotherClass:
    @pytest.mark.asyncio
    async def test_it_still_escalates_and_leaves_the_held_pause_alone(self, rig: _Rig) -> None:
        await rig.harness.pause_scheduler('cost_ceiling: test', PauseClass.COST_CEILING)

        await _tripping_step(rig.harness)

        assert len(rig.pending_on(EWA_SENTINEL)) == 1
        assert rig.harness.scheduler.pause_class is PauseClass.COST_CEILING
        rig.run_store.save_scheduler_pause.assert_called_once()


def _runs_db(tmp_path: Path) -> Path:
    db_dir = tmp_path / 'data' / 'orchestrator'
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / 'runs.db'


class TestTheStoredEwaIsEvidenceOnly:
    @pytest.mark.asyncio
    async def test_a_legacy_ewa_rate_hold_is_declined_and_cleared_on_restart(
        self, tmp_path: Path,
    ) -> None:
        run_store = RunStore(_runs_db(tmp_path))
        harness = Harness(OrchestratorConfig(project_root=tmp_path))
        project_id = harness.config.fused_memory.project_id
        run_store.save_scheduler_pause(
            project_id,
            reason='ewa_trip_73.5900',
            pause_at_iso='2026-05-13T22:00:00+00:00',
            set_by_run_id='run-old',
            ewa_value=73.59,
            pause_class=PauseClass.EWA_RATE,
        )
        harness._run_store = run_store
        harness._run_id = 'run-new'
        event_store = EventStore(tmp_path / 'events.db', 'run-new')
        harness.event_store = event_store

        await harness._load_persisted_scheduler_pause()

        assert harness.scheduler.is_paused is False
        assert run_store.load_scheduler_pause(project_id) is None
        assert harness._restored_pause_reason is None
        assert harness._ewa_value == 0.0
        [event] = query_events(event_store, 'scheduler_pause_restored')
        payload = json.loads(event['data'])
        assert payload['reasserted'] is False
        assert payload['ewa_value'] == pytest.approx(73.59)

    @pytest.mark.asyncio
    async def test_a_digest_step_never_rewrites_a_held_rows_ewa_value(self, rig: _Rig) -> None:
        harness = rig.harness
        run_store = RunStore(_runs_db(rig.tmp_path))
        harness._run_store = run_store
        harness._ewa_value = 5.0
        await harness.pause_scheduler(
            'watcher_crashloop: 5 exits in 600s', PauseClass.WATCHER_GUARD,
        )

        await _tripping_step(harness)

        assert harness._ewa_value != 5.0
        row = run_store.load_scheduler_pause(harness.config.fused_memory.project_id)
        assert row is not None
        assert row['ewa_value'] == 5.0
