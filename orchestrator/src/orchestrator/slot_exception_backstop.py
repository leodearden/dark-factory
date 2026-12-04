"""Bound a task whose workflow slot raises on every dispatch (task 11685).

``Harness._run_slot`` answers an unhandled slot exception with a bare BLOCKED
report and a re-armed requeue cooldown, and leaves the task's status alone, so
a slot that raises every time re-dispatches its task without end; the only
trace is one ERROR line per tick. The harness records each such exception in
:class:`SlotExceptionStreaks`. At ``SLOT_EXCEPTION_CAP`` in a row,
:func:`block_repeated_slot_failure` sets the task blocked behind one born-at-L2
escalation, because a slot that keeps raising is a code defect for a human.
"""

from __future__ import annotations

import logging
from typing import Protocol

from escalation.categories import EscalationCategory
from escalation.models import Escalation
from escalation.queue import EscalationQueue

logger = logging.getLogger(__name__)

SLOT_EXCEPTION_CAP = 3
# The 'orchestrator-' prefix keeps a born-at-L2 record at level 2 past the
# severity downgrade gate.
SLOT_EXCEPTION_BACKSTOP_ROLE = 'orchestrator-slot-backstop'


class _StatusWriter(Protocol):
    async def set_task_status(self, task_id: str, status: str) -> None: ...


class SlotExceptionStreaks:
    """Consecutive unhandled slot exceptions per task; any other slot exit clears a task's count."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def record_failure(self, task_id: str) -> int:
        count = self._counts.get(task_id, 0) + 1
        self._counts[task_id] = count
        return count

    def clear(self, task_id: str) -> None:
        self._counts.pop(task_id, None)


def _already_escalated(escalation_queue: EscalationQueue, task_id: str) -> bool:
    pending = escalation_queue.get_by_task(
        task_id, status='pending', agent_role=SLOT_EXCEPTION_BACKSTOP_ROLE,
    )
    return any(esc.category == EscalationCategory.SLOT_EXCEPTION_REPEATED for esc in pending)


def _file(
    escalation_queue: EscalationQueue,
    task_id: str,
    *,
    failures: int,
    exc: BaseException,
    filing_claimant_run_id: str | None,
) -> str:
    kind = type(exc).__name__
    escalation = Escalation(
        id=escalation_queue.make_id(task_id),
        task_id=task_id,
        agent_role=SLOT_EXCEPTION_BACKSTOP_ROLE,
        severity='critical',
        category=EscalationCategory.SLOT_EXCEPTION_REPEATED,
        summary=f'Task {task_id} slot raised {failures} times in a row ({kind})'[:200],
        detail='\n'.join([
            f'The workflow slot for task {task_id} raised an unhandled exception '
            f'on {failures} consecutive dispatches.',
            f'Last exception: {kind}: {exc}',
            'After each earlier failure the slot only re-armed the flat requeue '
            'cooldown and left the task pending, so it was re-dispatched every tick.',
            'The task is now blocked. Fix the slot error named in the orchestrator '
            "journal ('Workflow slot error for task ...'), then resolve this "
            "escalation with resolution_action='resume'.",
        ]),
        level=2,
        filing_claimant_run_id=filing_claimant_run_id,
    )
    escalation_queue.submit(escalation)
    return escalation.id


async def block_repeated_slot_failure(
    task_id: str,
    *,
    failures: int,
    exc: BaseException,
    scheduler: _StatusWriter,
    escalation_queue: EscalationQueue | None,
    filing_claimant_run_id: str | None,
) -> str | None:
    """File one escalation unless one is pending, then set the task blocked; the filed id or None.

    The blocked write is best-effort: a failure is logged, never raised.
    """
    escalation_id: str | None = None
    if escalation_queue is not None and not _already_escalated(escalation_queue, task_id):
        escalation_id = _file(
            escalation_queue, task_id,
            failures=failures, exc=exc, filing_claimant_run_id=filing_claimant_run_id,
        )
        logger.error(
            'Task %s: slot raised %d times in a row — filed L2 %s escalation %s',
            task_id, failures, EscalationCategory.SLOT_EXCEPTION_REPEATED, escalation_id,
        )
    try:
        await scheduler.set_task_status(task_id, 'blocked')
    except Exception as write_exc:
        logger.warning(
            'Task %s: blocked write after %d consecutive slot exceptions failed: %s: %s',
            task_id, failures, type(write_exc).__name__, write_exc,
        )
    return escalation_id
