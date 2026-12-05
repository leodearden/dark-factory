"""The review checkpoint hears the merge commit each DONE landed, carried from the workflow through the harness.

``Harness._run_slot`` maps ``TerminalReport.merge_sha`` onto ``TaskReport``; a
launched slot's done-callback hands a DONE's SHA to
``ReviewCheckpoint.record_merge``; and so does the real ``Harness.run`` loop.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest
from _run_loop_board import build_board_harness, fleet_dir_env, plain, run_driven
from _run_slot_driver import build_slot_harness, launch_slot, run_slot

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
    return build_slot_harness(mock_orch_config, task_id=_TASK_ID)


def _done(*, merge_sha: str | None = None) -> TerminalReport:
    return TerminalReport(
        outcome=WorkflowOutcome.DONE, reason='', phase=WorkflowState.DONE,
        detail='', category=None, merge_sha=merge_sha,
    )


class TestRunSlotMapsTheMergeSha:
    async def test_a_done_that_landed_a_merge_reports_its_sha(self, harness: Harness) -> None:
        report = await run_slot(harness, _done(merge_sha='a' * 40), task_id=_TASK_ID)

        assert report.merge_sha == 'a' * 40

    async def test_a_done_that_landed_no_merge_reports_none(self, harness: Harness) -> None:
        report = await run_slot(harness, _done(), task_id=_TASK_ID)

        assert report.merge_sha is None


class TestALaunchedSlotFeedsTheReviewCheckpoint:
    @pytest.mark.parametrize('merge_sha', ['a' * 40, None], ids=['landed', 'landed-none'])
    async def test_a_done_slot_hands_its_merge_sha_to_record_merge(
        self, harness: Harness, merge_sha: str | None,
    ) -> None:
        review = MagicMock(spec=ReviewCheckpoint)
        review.should_trigger.return_value = False
        harness.review_checkpoint = review

        reports = await launch_slot(harness, _done(merge_sha=merge_sha), task_id=_TASK_ID)

        assert [report.merge_sha for report in reports] == [merge_sha]
        review.record_merge.assert_called_once_with(merge_sha)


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
