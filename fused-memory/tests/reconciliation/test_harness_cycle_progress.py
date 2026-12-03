"""The harness side of the cycle-progress alarm (task 3767).

The remediation pass moves the PARENT cycle's registry entry onto each of its
stages, executed by its own run_id, so the alarm reads the transcripts of the
run that is actually working. ``check_cycle_progress`` reads the harness
journal's per-run config dirs and files into the harness's recon queue.
"""
from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from escalation.queue import EscalationQueue

import fused_memory.reconciliation.harness as harness_module
from fused_memory.config.schema import ReconciliationConfig
from fused_memory.models.reconciliation import StageReport
from fused_memory.reconciliation.active_runs import ActiveRunRegistry
from fused_memory.reconciliation.cli_stage_runner import run_config_dir_path
from fused_memory.reconciliation.stages.task_knowledge_sync import IntegrityCheck
from reconciliation._cycle_progress_fixtures import FakeClock, touch_transcript
from reconciliation.blocked_calls import wait_until_entered
from reconciliation.harness_fixtures import (
    make_harness_config,
    make_memory_service,
    open_event_buffer,
    open_harness,
    open_journal,
    stub_stage_runs,
)
from reconciliation.remediation_pass_fixtures import (
    PROJECT_ID,
    finding_citing,
    in_progress_task,
    prepare_remediation_pass,
)

pytestmark = pytest.mark.medium

PARENT_RUN_ID = 'parent-run-id'
RUN_ID = '0123abcd-4567-89ef-0123-456789abcdef'
STARTED_AT = '2026-11-24T06:00:00+00:00'
THRESHOLD = ReconciliationConfig().cycle_progress_stall_threshold_seconds


@pytest_asyncio.fixture
async def journal(tmp_path):
    async with open_journal(tmp_path / 'progress_journal') as j:
        yield j


@pytest_asyncio.fixture
async def event_buffer(tmp_path):
    async with open_event_buffer(tmp_path / 'progress_eb.db') as b:
        yield b


@pytest.mark.asyncio
async def test_the_remediation_pass_advances_the_parent_cycle(
    journal, event_buffer, tmp_path, monkeypatch,
):
    async def _no_worktree_index(_project_root):
        return {}

    monkeypatch.setattr(harness_module, 'worktree_index_kwargs', _no_worktree_index)
    registry = ActiveRunRegistry(clock=FakeClock())
    findings = [finding_citing('901')]
    harness, _, run_pass = await prepare_remediation_pass(
        journal=journal, event_buffer=event_buffer, memory_service=make_memory_service(),
        tmp_path=tmp_path, monkeypatch=monkeypatch,
        findings=findings, cited_tasks=[in_progress_task('901')],
        active_runs=registry,
    )
    seen: list[tuple[str, str, tuple]] = []

    async def recording_run(
        self, events, watermark, prior_reports, run_id, model=None, resume_session_id=None,
    ):
        seen.append((self.stage_id.value, run_id, registry.progress_snapshot()))
        now = datetime.now(UTC)
        items_flagged = findings if isinstance(self, IntegrityCheck) else []
        return StageReport(
            stage=self.stage_id, started_at=now, completed_at=now, items_flagged=items_flagged,
        )

    stub_stage_runs(monkeypatch, recording_run)

    with registry.track(PARENT_RUN_ID, PROJECT_ID, STARTED_AT):
        await run_pass()

    assert seen, 'no stage ran: the test is not exercising the remediation stage loop'
    for stage_name, run_id, snapshot in seen:
        (entry,) = snapshot
        assert entry.run_id == PARENT_RUN_ID
        assert entry.stage == stage_name
        assert entry.stage_run_id == run_id
        assert run_id != PARENT_RUN_ID


@pytest.mark.asyncio
async def test_a_check_in_the_cycle_tail_after_a_long_remediation_stage_files_nothing(
    journal, event_buffer, tmp_path, monkeypatch,
):
    async def _no_worktree_index(_project_root):
        return {}

    monkeypatch.setattr(harness_module, 'worktree_index_kwargs', _no_worktree_index)
    clock = FakeClock()
    registry = ActiveRunRegistry(clock=clock)
    findings = [finding_citing('901')]
    harness, queue, run_pass = await prepare_remediation_pass(
        journal=journal, event_buffer=event_buffer, memory_service=make_memory_service(),
        tmp_path=tmp_path, monkeypatch=monkeypatch,
        findings=findings, cited_tasks=[in_progress_task('901')],
        project_root=str(tmp_path / 'project'),
        active_runs=registry,
    )
    monkeypatch.setattr(harness.config, 'transcript_archive_enabled', False)
    remediation_run_ids: set[str] = set()

    async def long_stage_run(
        self, events, watermark, prior_reports, run_id, model=None, resume_session_id=None,
    ):
        remediation_run_ids.add(run_id)
        clock.advance(THRESHOLD + 60)
        touch_transcript(harness.journal.data_dir, run_id, at=clock())
        now = datetime.now(UTC)
        items_flagged = findings if isinstance(self, IntegrityCheck) else []
        return StageReport(
            stage=self.stage_id, started_at=now, completed_at=now, items_flagged=items_flagged,
        )

    stub_stage_runs(monkeypatch, long_stage_run)

    with registry.track(PARENT_RUN_ID, PROJECT_ID, STARTED_AT):
        await run_pass()
        (remediation_run_id,) = remediation_run_ids
        assert not run_config_dir_path(harness.journal.data_dir, remediation_run_id).exists()
        clock.advance(60)

        assert await harness.check_cycle_progress() == []

    assert [e for e in queue.get_pending() if e.category == 'recon_cycle_stalled'] == []


@pytest.mark.asyncio
async def test_check_cycle_progress_reads_the_journal_transcripts_and_files(tmp_path):
    clock = FakeClock()
    registry = ActiveRunRegistry(clock=clock)
    queue = EscalationQueue(tmp_path / 'esc')
    async with open_harness(
        tmp_path,
        taskmaster=AsyncMock(),
        config=make_harness_config(judge_enabled=False),
        known_projects={PROJECT_ID: str(tmp_path / 'project')},
        active_runs=registry,
        escalation_queue=queue,
    ) as harness:
        with registry.track(RUN_ID, PROJECT_ID, STARTED_AT) as active:
            active.stage('memory_consolidator')
            clock.advance(THRESHOLD + 1)
            touch_transcript(harness.journal.data_dir, RUN_ID, at=clock() - timedelta(seconds=60))

            assert await harness.check_cycle_progress() == []
            assert queue.get_pending() == []

            clock.advance(THRESHOLD + 1)
            (stall,) = await harness.check_cycle_progress()

    assert stall.run_id == RUN_ID
    (record,) = queue.get_pending()
    assert record.category == 'recon_cycle_stalled'


class _StallSignallingQueue(EscalationQueue):
    """A real queue that tells the test's loop once a stall record is written."""

    def __init__(self, queue_dir, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(queue_dir)
        self._loop = loop
        self.stall_written = asyncio.Event()

    def submit(self, escalation) -> str:
        esc_id = super().submit(escalation)
        if escalation.category == 'recon_cycle_stalled':
            self._loop.call_soon_threadsafe(self.stall_written.set)
        return esc_id


@pytest.mark.asyncio
async def test_run_loop_runs_the_alarm_and_stops_it_on_shutdown(tmp_path, monkeypatch):
    clock = FakeClock()
    registry = ActiveRunRegistry(clock=clock)
    queue = _StallSignallingQueue(tmp_path / 'esc', asyncio.get_running_loop())
    async with open_harness(
        tmp_path,
        taskmaster=AsyncMock(),
        config=make_harness_config(judge_enabled=False),
        known_projects={PROJECT_ID: str(tmp_path / 'project')},
        active_runs=registry,
        escalation_queue=queue,
    ) as harness:
        monkeypatch.setattr(harness, '_start_escalation_server', AsyncMock())
        monkeypatch.setattr(harness, '_stop_escalation_server', AsyncMock())
        with registry.track(RUN_ID, PROJECT_ID, STARTED_AT) as active:
            active.stage('memory_consolidator')
            clock.advance(THRESHOLD + 1)
            loop_task = asyncio.create_task(harness.run_loop())
            try:
                await wait_until_entered(queue.stall_written, loop_task)
            finally:
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task

    (record,) = [e for e in queue.get_pending() if e.category == 'recon_cycle_stalled']
    assert RUN_ID in record.detail
    assert not [
        task for task in asyncio.all_tasks()
        if task.get_name() == 'recon-cycle-progress-alarm'
    ]
