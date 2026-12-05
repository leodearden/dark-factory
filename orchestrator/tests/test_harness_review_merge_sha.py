"""The review checkpoint hears the merge commit each DONE landed, carried from the workflow through the harness.

``Harness._run_slot`` maps ``TerminalReport.merge_sha`` onto ``TaskReport``,
and the real ``Harness.run`` loop hands each DONE's SHA to
``ReviewCheckpoint.record_merge``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from _recording_event_store import _RecordingEventStore
from _run_loop_board import build_board_harness, fleet_dir_env, plain, run_driven

from orchestrator.harness import Harness, TaskReport
from orchestrator.review_checkpoint import ReviewCheckpoint
from orchestrator.scheduler import TaskAssignment
from orchestrator.slot_lease import SlotLease
from orchestrator.workflow import TerminalReport, WorkflowOutcome, WorkflowState

pytestmark = pytest.mark.asyncio

_UNIT = 'orchestrator-review-merge-sha-test.service'
_TASK_ID = '7482'


@pytest.fixture
def fleet_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fleet_dir_env(monkeypatch, tmp_path, _UNIT)


@pytest.fixture
def harness(mock_orch_config: MagicMock) -> Harness:
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.OverrideStore'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        h = Harness(mock_orch_config)
    h.scheduler = MagicMock()
    h.scheduler.is_deterministic = MagicMock(return_value=False)
    h.scheduler.get_status = AsyncMock(return_value='in-progress')
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.update_task = AsyncMock(return_value=True)
    h.scheduler.get_task = AsyncMock(return_value={'id': _TASK_ID, 'metadata': {}})
    h.scheduler.release = MagicMock()
    h.event_store = _RecordingEventStore()
    return h


def _done(*, merge_sha: str | None = None) -> TerminalReport:
    return TerminalReport(
        outcome=WorkflowOutcome.DONE, reason='', phase=WorkflowState.DONE,
        detail='', category=None, merge_sha=merge_sha,
    )


async def _drive_slot(harness: Harness, terminal: TerminalReport) -> TaskReport:
    """Run ``_run_slot`` with ``build_workflow`` patched to a workflow whose run returns *terminal*."""
    assignment = TaskAssignment(task_id=_TASK_ID, task={'title': f'task {_TASK_ID}'}, modules=[])
    with patch('orchestrator.harness.build_workflow') as build_workflow:
        workflow = AsyncMock()
        workflow.artifacts = None
        workflow.run.return_value = terminal
        workflow.state = WorkflowState.DONE
        workflow.metrics = MagicMock(
            total_cost_usd=0.0, total_duration_ms=0, agent_invocations=0,
            execute_iterations=0, verify_attempts=0, review_cycles=0,
        )
        workflow._steward = None
        build_workflow.return_value = workflow
        report = await harness._run_slot(
            assignment, SlotLease(assignment.task_id, harness.scheduler, MagicMock()),
        )
    assert report is not None, 'expected _run_slot to return a TaskReport'
    return report


class TestRunSlotMapsTheMergeSha:
    async def test_a_done_that_landed_a_merge_reports_its_sha(self, harness: Harness) -> None:
        report = await _drive_slot(harness, _done(merge_sha='a' * 40))

        assert report.merge_sha == 'a' * 40

    async def test_a_done_that_landed_no_merge_reports_none(self, harness: Harness) -> None:
        report = await _drive_slot(harness, _done())

        assert report.merge_sha is None


@pytest.mark.host
@pytest.mark.usefixtures('fleet_dir')
async def test_the_run_loop_hands_each_done_s_merge_sha_to_the_review_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    h, board = build_board_harness(
        tmp_path, monkeypatch, general_slots=1, reserve=0, tasks=[plain('1'), plain('2')],
    )
    review = MagicMock(spec=ReviewCheckpoint)
    review.should_trigger.return_value = False
    h.review_checkpoint = review
    landed = {'1': 'b' * 40}

    async def landing_slot(assignment: TaskAssignment, lease: SlotLease) -> TaskReport:
        report = await board.run_slot(assignment, lease)
        if report.outcome is not WorkflowOutcome.DONE:
            return report
        return dataclasses.replace(report, merge_sha=landed.get(assignment.task_id))

    monkeypatch.setattr(h, '_run_slot', landing_slot)

    async def drive() -> None:
        await board.until(lambda: board.started('1'), 'task 1 dispatches')
        board.gates['1'].set()
        await board.until(lambda: board.started('2'), 'task 2 dispatches')
        board.gates['2'].set()

    await run_driven(h, board, drive)

    assert review.record_merge.call_args_list == [call('b' * 40), call(None)]
