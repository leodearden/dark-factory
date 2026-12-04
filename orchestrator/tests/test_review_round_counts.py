"""``TaskWorkflow._execute_verify_review_loop`` tallies every decided review on
``WorkflowMetrics.review_rounds``, one ``ReviewRoundCounts`` per round, in order, so a
round-1 blocker leaves a trace after a later round passes (task 9921).
"""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

import pytest
from _review_fixtures import review_aggregation, review_issue
from _review_loop_harness import review_loop_workflow

from orchestrator.review_outcome import ReviewRoundCounts
from orchestrator.workflow import WorkflowOutcome

pytestmark = pytest.mark.asyncio


async def test_a_suggestion_amendment_tallies_the_review_and_its_re_review(tmp_path: Path):
    wf = review_loop_workflow(tmp_path, modules=['src/foo'], max_amendment_rounds=1)
    in_scope = {**review_issue('s1'), 'location': 'src/foo/s1.py:2'}
    wf._review = AsyncMock(side_effect=[
        review_aggregation([], [in_scope]),
        review_aggregation([], []),
    ])

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.DONE
    cast(AsyncMock, wf._amend).assert_awaited_once()
    assert wf.metrics.review_rounds == (
        ReviewRoundCounts(blocking=0, suggestions=1),
        ReviewRoundCounts(blocking=0, suggestions=0),
    )


async def test_a_blocking_review_below_the_cap_tallies_both_rounds(tmp_path: Path):
    wf = review_loop_workflow(tmp_path, max_review_cycles=2)
    wf._review = AsyncMock(side_effect=[
        review_aggregation([review_issue('b1', 'blocking')], [review_issue('s1')]),
        review_aggregation([], []),
    ])

    outcome = await wf._execute_verify_review_loop()

    assert outcome == WorkflowOutcome.DONE
    cast(AsyncMock, wf._replan).assert_awaited_once()
    assert wf.metrics.review_rounds == (
        ReviewRoundCounts(blocking=1, suggestions=1),
        ReviewRoundCounts(blocking=0, suggestions=0),
    )
