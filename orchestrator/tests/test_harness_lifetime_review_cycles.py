"""task_results.review_cycles counts the task's lifetime blocking review rounds (boundary row 9).

A task blocked twice (exhausting a cap of 2) and then re-dispatched to a pass
finishes with ``metrics.review_cycles == 0`` in its last dispatch. The ledger
row must still say 2: the rounds the reviewer actually blocked it, as recorded
by the ``review_completed`` events (plans/instruments-honesty-prd.md, task 8560).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _review_fixtures import review_issue
from _review_loop_harness import review_loop_workflow
from escalation.queue import EscalationQueue

from orchestrator.artifacts import ReviewAggregation
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness
from orchestrator.run_store import RunStore
from orchestrator.slot_lease import SlotLease
from orchestrator.workflow import TaskWorkflow, TerminalReport, WorkflowOutcome, WorkflowState

pytestmark = pytest.mark.asyncio

TASK_ID = '8560'
RUN_ID = 'run-8560'


def _aggregation(blocking: list[dict]) -> ReviewAggregation:
    return ReviewAggregation(
        has_blocking_issues=bool(blocking),
        blocking_issues=list(blocking),
        suggestions=[],
        reviews={'reviewer_a': {}},
    )


def _dispatch(tmp_path: Path, events: EventStore) -> TaskWorkflow:
    return review_loop_workflow(
        tmp_path, task_id=TASK_ID, event_store=events, max_review_cycles=2,
    )


async def _block_twice_to_exhaustion(tmp_path: Path, events: EventStore) -> None:
    first = _dispatch(tmp_path, events)
    first.escalation_queue = EscalationQueue(tmp_path / 'esc')
    first._review = AsyncMock(side_effect=[
        _aggregation([review_issue('b1', 'blocking')]),
        _aggregation([review_issue('b2', 'blocking')]),
    ])
    first._exit_review_cycles_exhausted = AsyncMock(return_value=WorkflowOutcome.ESCALATED)

    assert await first._execute_verify_review_loop() == WorkflowOutcome.ESCALATED


async def _redispatch_to_a_pass(tmp_path: Path, events: EventStore) -> TaskWorkflow:
    second = _dispatch(tmp_path, events)
    second._review = AsyncMock(return_value=_aggregation([]))

    assert await second._execute_verify_review_loop() == WorkflowOutcome.DONE
    assert second.metrics.review_cycles == 0
    second.run = AsyncMock(return_value=TerminalReport(
        outcome=WorkflowOutcome.DONE, reason='', phase=WorkflowState.DONE, detail='', category=None,
    ))
    return second


def _harness(mock_orch_config: MagicMock, store: RunStore, events: EventStore) -> Harness:
    mock_orch_config.fused_memory.project_id = 'dark_factory'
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
    h.scheduler.get_task = AsyncMock(return_value={'id': TASK_ID, 'metadata': {}})
    h.scheduler.update_task = AsyncMock(return_value=True)
    h.scheduler.release = MagicMock()
    h._run_store = store
    h._run_id = RUN_ID
    h.event_store = events
    return h


def _max_blocking_cycle(events: EventStore) -> int:
    return max(
        row['data']['cycle']
        for row in events.fetch_events_by_type('review_completed')
        if row['task_id'] == TASK_ID and row['data']['has_blocking_issues']
    )


def _persisted_review_cycles(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        (review_cycles,) = conn.execute(
            'SELECT review_cycles FROM task_results WHERE run_id = ? AND task_id = ?',
            (RUN_ID, TASK_ID),
        ).fetchone()
    finally:
        conn.close()
    return review_cycles


async def test_a_task_blocked_twice_then_passed_records_two_review_cycles(
    tmp_path: Path, mock_orch_config: MagicMock,
) -> None:
    db_path = tmp_path / 'runs.db'
    events = EventStore(db_path, RUN_ID)
    store = RunStore(db_path)
    store.start_run(RUN_ID, 'dark_factory', '2026-12-02T00:00:00+00:00')
    await _block_twice_to_exhaustion(tmp_path, events)
    second = await _redispatch_to_a_pass(tmp_path, events)
    h = _harness(mock_orch_config, store, events)
    assignment = MagicMock()
    assignment.task_id = TASK_ID
    assignment.task = {'title': 'lifetime review cycles'}

    with patch('orchestrator.harness.build_workflow', return_value=second):
        report = await h._run_slot(
            assignment, SlotLease(TASK_ID, h.scheduler, MagicMock()),
        )
    assert report is not None
    h._persist_task_result(report)

    [completed] = [
        row for row in events.fetch_events_by_type('task_completed') if row['task_id'] == TASK_ID
    ]
    assert _max_blocking_cycle(events) == 2
    assert report.review_cycles == 2
    assert completed['data']['review_cycles'] == 2
    assert _persisted_review_cycles(db_path) == 2
