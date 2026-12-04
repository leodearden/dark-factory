"""A blocking review at the review cap with no escalation queue goes straight to an amend (task 9921).

With no queue nobody can resolve a ``review_issues`` escalation, so the resume that follows one
never carries the blocker. The loop instead hands the blocking issues to the implementer as an
amendment pass that counts against the amendment allowance, and blocks once that is spent. A
workflow with a queue still escalates.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

import pytest
from _briefing_helpers import memory_transport
from _review_fixtures import review_aggregation, review_issue
from _review_loop_harness import review_loop_workflow
from escalation.queue import EscalationQueue

from orchestrator.agents.amendment_findings import AmendmentFindings
from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.resume_resolution import NO_CARRIED_RESOLUTIONS
from orchestrator.review_outcome import ReviewRoundCounts
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

pytestmark = pytest.mark.asyncio

_B1, _S1 = review_issue('b1', 'blocking'), review_issue('s1')
_B2, _S2 = review_issue('b2', 'blocking'), review_issue('s2')


@pytest.fixture
def offline_briefing(briefing: BriefingAssembler) -> Iterator[BriefingAssembler]:
    with memory_transport(AsyncMock(side_effect=ConnectionRefusedError('no memory in tests'))):
        yield briefing


def _deferred_batches(wf: TaskWorkflow) -> list[list[dict]]:
    defer = cast(AsyncMock, wf._defer_review_suggestions)
    return [c.args[0].suggestions for c in defer.await_args_list]


async def test_a_capped_blocker_is_amended_with_the_blockers_alone(
    tmp_path: Path, offline_briefing: BriefingAssembler,
):
    wf = review_loop_workflow(tmp_path, max_review_cycles=1)
    del wf._amend
    wf.briefing = offline_briefing
    prompts: list[str] = []

    async def invoke_writer(role, build_prompt, **kwargs):
        prompts.append(await build_prompt(None))

    wf._invoke_writer = AsyncMock(side_effect=invoke_writer)
    wf._review = AsyncMock(side_effect=[
        review_aggregation([_B1], [_S1]),
        review_aggregation([], [_S2]),
    ])

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.DONE
    assert wf.metrics.review_rounds[0] == ReviewRoundCounts(1, 1)
    assert len(wf.metrics.review_rounds) == 2
    assert wf.metrics.amendment_rounds == 1
    assert wf.artifacts is not None
    assert wf.artifacts.get_amendment_rounds_total() == 1
    [prompt] = prompts
    assert _B1['description'] in prompt
    assert _B1['location'] in prompt
    assert AmendmentFindings.BLOCKING_ISSUES.heading in prompt
    assert NO_CARRIED_RESOLUTIONS not in prompt
    assert _S1['description'] not in prompt
    assert _deferred_batches(wf) == [[_S1], [_S2]]
    cast(AsyncMock, wf._replan).assert_not_awaited()
    assert not wf.artifacts.review_archive_dir('amend-1').exists()
    assert cast(AsyncMock, wf._review).await_args_list[1].kwargs['amendment_ctx'] is None


async def test_a_capped_blocker_after_the_allowance_is_spent_blocks(tmp_path: Path):
    wf = review_loop_workflow(tmp_path, max_review_cycles=1)
    wf._review = AsyncMock(side_effect=[
        review_aggregation([_B1], [_S1]),
        review_aggregation([_B2], [_S2]),
    ])
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    wf._mark_blocked = mark_blocked

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.BLOCKED
    cast(AsyncMock, wf._amend).assert_awaited_once_with(
        [_B1], 1, findings=AmendmentFindings.BLOCKING_ISSUES,
    )
    assert _deferred_batches(wf) == [[_S1], [_S2]]
    assert mark_blocked.await_args is not None
    assert _B2['description'] in mark_blocked.await_args.kwargs['detail']
    assert wf.artifacts is not None
    assert wf.artifacts.get_amendment_rounds_total() == 1


async def test_a_blocker_amendment_that_overwrote_the_plan_escalates_uncounted(tmp_path: Path):
    wf = review_loop_workflow(tmp_path, max_review_cycles=1)
    wf._amend = AsyncMock(return_value=False)
    wf._review = AsyncMock(return_value=review_aggregation([_B1], [_S1]))

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.ESCALATED
    cast(AsyncMock, wf._review).assert_awaited_once()
    assert wf.metrics.amendment_rounds == 0


async def test_a_capped_blocker_with_a_queue_still_escalates(tmp_path: Path):
    wf = review_loop_workflow(tmp_path, max_review_cycles=1)
    queue = EscalationQueue(tmp_path / 'esc')
    wf.escalation_queue = queue
    wf._review = AsyncMock(return_value=review_aggregation([_B1], [_S1]))

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.ESCALATED
    cast(AsyncMock, wf._amend).assert_not_awaited()
    assert [e.category for e in queue.get_by_task(wf.task_id)] == ['review_issues']
