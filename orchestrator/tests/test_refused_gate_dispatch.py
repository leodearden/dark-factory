"""A gate whose done write is refused stops being re-selected (task 11685 acceptance).

A real ``Harness._run_slot`` runs the gate over a real ``Scheduler`` whose
fused-memory is a stateful in-process table that refuses the gate's done
write with the phantom-done payload. The requeue cooldown is 0, so the
cooldown the slot arms cannot be what keeps the gate from being re-selected:
only the task's own status can.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from _task_store_session import AppliedWritesTaskStoreSession
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.config import OrchestratorConfig
from orchestrator.deterministic_runner import DETERMINISTIC_AGENT_ROLE
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness
from orchestrator.run_store import RunStore
from orchestrator.slot_lease import SlotLease

pytestmark = pytest.mark.medium

GATE_ID = '11685'
BELOW_ID = '11686'
MISSING_FILE = 'ops/stray_audit.md'


def _refused_gate() -> dict:
    return {
        'id': GATE_ID,
        'title': 'Operator gate',
        'description': 'Remove the stray audit files',
        'status': 'pending',
        'priority': 'high',
        'dependencies': [],
        'metadata': {
            'task_kind': 'deterministic',
            'always_escalates': True,
            'before_done': None,
            'gate_escalated_at': '2026-12-01T00:00:00+00:00',
            'files': [MISSING_FILE],
        },
    }


def _task_below() -> dict:
    return {
        'id': BELOW_ID,
        'title': 'Ordinary work',
        'status': 'pending',
        'priority': 'low',
        'dependencies': [],
        'metadata': {},
    }


def _seed_resolved_gate(queue: EscalationQueue) -> None:
    record = Escalation(
        id=queue.make_id(GATE_ID), task_id=GATE_ID,
        agent_role=DETERMINISTIC_AGENT_ROLE, severity='critical',
        category='milestone_gate', summary='Operator gate', level=2,
    )
    queue.submit(record)
    queue.resolve(
        record.id, 'stray files removed', resolved_by='human',
        resolution_action='resume', resolution_class='actionable',
    )


@pytest.fixture
def rig(tmp_path: Path) -> tuple[Harness, AppliedWritesTaskStoreSession, EscalationQueue]:
    harness = Harness(OrchestratorConfig(project_root=tmp_path, requeue_cooldown_secs=0))
    harness._run_store = MagicMock(spec=RunStore)
    harness._run_id = 'run-11685'
    harness.event_store = EventStore(tmp_path / 'events.db', 'run-11685')
    session = AppliedWritesTaskStoreSession(
        [_refused_gate(), _task_below()], refuse_done_for={GATE_ID},
    )
    harness.scheduler._mcp_session = session
    queue = EscalationQueue(tmp_path / 'escalations')
    _seed_resolved_gate(queue)
    harness._escalation_queue = queue
    harness.scheduler.finish_startup()
    return harness, session, queue


@pytest.mark.asyncio
async def test_a_refused_gate_is_blocked_once_and_the_next_tick_picks_the_task_below_it(rig):
    harness, session, queue = rig

    first = await harness.scheduler.acquire_next()
    assert first is not None and first.task_id == GATE_ID
    await harness._run_slot(
        first, SlotLease(first.task_id, harness.scheduler, asyncio.Semaphore(1)),
    )

    assert session.row(GATE_ID)['status'] == 'blocked'
    pending = queue.get_by_task(GATE_ID, status='pending')
    assert len(pending) == 1, pending
    assert MISSING_FILE in pending[0].detail

    second = await harness.scheduler.acquire_next()
    assert second is not None and second.task_id == BELOW_ID
