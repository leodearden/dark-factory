"""The review arm's transient-reviewer requeue stamps a structured cause (task 6771).

``TaskWorkflow._execute_verify_review_loop`` runs for real through
``_review_loop_harness.review_loop_workflow``; the panel returns one reviewer
that failed with a provider 5xx, which is requeue-eligible.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _review_loop_harness import review_loop_workflow

from orchestrator.artifacts import ReviewAggregation
from orchestrator.requeue_cause import RequeueCause
from orchestrator.reviewer_failure import ReviewerFailure, ReviewerFailureKind, error_review
from orchestrator.workflow import WorkflowOutcome

pytestmark = pytest.mark.asyncio


def _server_error_panel() -> ReviewAggregation:
    failure = ReviewerFailure(
        ReviewerFailureKind.SERVER_ERROR, 'HTTP 529', api_error_status=529,
    )
    return ReviewAggregation(
        has_blocking_issues=False,
        blocking_issues=[],
        suggestions=[],
        reviews={},
        errored_reviews={
            'reviewer_a': error_review('reviewer_a', failure, summary='overloaded'),
        },
    )


async def test_transient_reviewer_requeue_stamps_reviewer_transient(tmp_path: Path):
    wf = review_loop_workflow(tmp_path)
    wf._review = AsyncMock(return_value=_server_error_panel())
    wf.scheduler.set_task_status = AsyncMock()  # type: ignore[method-assign]
    wf.scheduler.get_status = AsyncMock(return_value='in-progress')  # type: ignore[method-assign]

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.REQUEUED
    wf.scheduler.set_task_status.assert_awaited_once_with(wf.task_id, 'pending')
    report = wf._terminal_report
    assert report is not None
    assert report.outcome == WorkflowOutcome.REQUEUED
    assert report.requeue_cause is RequeueCause.REVIEWER_TRANSIENT
