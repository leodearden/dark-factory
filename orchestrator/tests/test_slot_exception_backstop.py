"""A slot that raises three times in a row blocks its task behind one escalation (task 11685).

``Harness._run_slot`` turns an unhandled slot exception into a bare BLOCKED
report and re-arms the flat requeue cooldown, leaving the task's status alone.
A task whose slot raises on every dispatch was therefore re-dispatched without
end. The fault is injected at the scheduler seam: the deterministic runner's
entry read, ``scheduler.get_task``, raises inside the slot.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from escalation.queue import EscalationQueue

from orchestrator.harness import Harness, TaskReport
from orchestrator.scheduler import TaskAssignment
from orchestrator.slot_exception_backstop import block_repeated_slot_failure
from orchestrator.slot_lease import SlotLease
from orchestrator.workflow import WorkflowOutcome

pytestmark = pytest.mark.asyncio

_FAULT = RuntimeError('injected slot fault')


@pytest.fixture
def harness(tmp_path: Path, mock_orch_config) -> Harness:
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.OverrideStore'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        h = Harness(mock_orch_config)
    h.scheduler = MagicMock(is_paused=False, pause_reason=None)
    h.scheduler.is_deterministic = MagicMock(return_value=True)
    h.scheduler.get_status = AsyncMock(return_value='pending')
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.get_task = AsyncMock(side_effect=_FAULT)
    h.scheduler.update_task = AsyncMock(return_value=True)
    h.scheduler.release = MagicMock()
    h._escalation_queue = EscalationQueue(tmp_path / 'esc')
    return h


def _assignment(task_id: str) -> TaskAssignment:
    task = {
        'id': task_id,
        'title': 'Operator gate',
        'description': 'Gate desc',
        'metadata': {'task_kind': 'deterministic', 'always_escalates': True, 'before_done': None},
    }
    return TaskAssignment(task_id=task_id, task=task, modules=[])


async def _slot(harness: Harness, task_id: str) -> TaskReport | None:
    return await harness._run_slot(
        _assignment(task_id), SlotLease(task_id, harness.scheduler, asyncio.Semaphore(1)),
    )


def _blocked_writes(harness: Harness, task_id: str) -> list:
    status_writes = harness.scheduler.set_task_status
    assert isinstance(status_writes, AsyncMock)
    return [
        call for call in status_writes.await_args_list
        if call.args[:2] == (task_id, 'blocked')
    ]


def _escalations(harness: Harness, task_id: str, status: str | None = None) -> list:
    queue = harness._escalation_queue
    assert queue is not None
    return queue.get_by_task(task_id, status=status)


async def test_three_consecutive_slot_exceptions_block_and_escalate_once(harness):
    await _slot(harness, 'g-1')
    await _slot(harness, 'g-1')

    assert _blocked_writes(harness, 'g-1') == []
    assert _escalations(harness, 'g-1') == []

    report = await _slot(harness, 'g-1')

    assert report is not None
    assert report.outcome == WorkflowOutcome.BLOCKED
    assert report.block_reason == 'slot_exception_backstop'
    assert len(_blocked_writes(harness, 'g-1')) == 1
    pending = _escalations(harness, 'g-1', status='pending')
    assert len(pending) == 1, pending
    assert pending[0].category == 'slot_exception_repeated'
    assert pending[0].level == 2
    assert 'RuntimeError' in pending[0].detail
    assert 'injected slot fault' in pending[0].detail


async def test_the_trip_starts_a_new_streak(harness):
    for _ in range(3):
        await _slot(harness, 'g-1')

    await _slot(harness, 'g-1')
    await _slot(harness, 'g-1')

    assert len(_blocked_writes(harness, 'g-1')) == 1


async def test_a_second_trip_files_nothing_while_the_first_escalation_is_pending(harness):
    async def refuse_blocked(task_id: str, status: str, **kwargs) -> None:
        if status == 'blocked':
            raise RuntimeError('fused-memory unreachable')

    harness.scheduler.set_task_status = AsyncMock(side_effect=refuse_blocked)

    for _ in range(6):
        report = await _slot(harness, 'g-3')

    assert report is not None and report.block_reason == 'slot_exception_backstop'
    assert len(_blocked_writes(harness, 'g-3')) == 2
    assert len(_escalations(harness, 'g-3', status='pending')) == 1


async def test_a_failing_escalation_queue_still_attempts_the_blocked_write(harness):
    queue = MagicMock()
    queue.get_by_task = MagicMock(side_effect=OSError('escalation dir unreadable'))

    filed = await block_repeated_slot_failure(
        'g-4',
        exc=_FAULT,
        scheduler=harness.scheduler,
        escalation_queue=queue,
        filing_claimant_run_id=None,
    )

    assert filed is None
    assert len(_blocked_writes(harness, 'g-4')) == 1


async def test_a_clean_slot_resets_the_streak(harness):
    await _slot(harness, 'g-2')
    await _slot(harness, 'g-2')
    harness.scheduler.get_task = AsyncMock(
        return_value={'id': 'g-2', 'status': 'done', 'metadata': {}},
    )
    clean = await _slot(harness, 'g-2')
    assert clean is not None and clean.outcome == WorkflowOutcome.DONE
    harness.scheduler.get_task = AsyncMock(side_effect=_FAULT)

    await _slot(harness, 'g-2')
    await _slot(harness, 'g-2')

    assert _blocked_writes(harness, 'g-2') == []
    assert _escalations(harness, 'g-2') == []


async def test_streaks_are_per_task(harness):
    for task_id in ('g-a', 'g-a', 'g-b', 'g-b'):
        await _slot(harness, task_id)

    for task_id in ('g-a', 'g-b'):
        assert _blocked_writes(harness, task_id) == []
        assert _escalations(harness, task_id) == []
