"""A refused done write leaves the task blocked behind one escalation (task 11685).

fused-memory can refuse any of the runner's done writes: the phantom-done gate
(``DoneGateRejection``), provenance validation, or a refusal the scheduler only
knows as the family base. Each done-writing arm must then file one born-at-L2
escalation naming the refusal and set the task blocked, instead of raising out
of the slot and leaving the task pending for the next tick. Every row drives
``DeterministicRunner.run`` only, against an in-memory scheduler double that
raises the scheduler's real rejection types, and a real ``EscalationQueue``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.task_metadata import HUMAN_CURATOR_ADJUDICATED_AT_KEY, HUMAN_CURATOR_GATE_KEY

from orchestrator.deterministic_runner import DETERMINISTIC_AGENT_ROLE, DeterministicRunner
from orchestrator.scheduler import (
    DoneGateRejection,
    ProvenanceValidationRejection,
    SetTaskStatusRejected,
    TaskAssignment,
)
from orchestrator.workflow import WorkflowOutcome

TASK_ID = '11685'
MISSING_FILE = 'ops/stray_audit.md'
_RAW = 'set_task_status refused by fused-memory'


@dataclass
class _RefusingScheduler:
    """The scheduler surface the runner touches; a 'done' write raises *refusal*."""

    task: dict
    refusal: Exception
    statuses: list[str] = field(default_factory=list)

    async def get_task(self, task_id: str) -> dict:
        return self.task

    async def update_task(
        self, task_id: str, metadata: dict, *, metadata_mode: str | None = None,
        append: bool = False,
    ) -> bool:
        self.task['metadata'].update(metadata)
        return True

    async def set_task_status(self, task_id: str, status: str, **kwargs: Any) -> None:
        self.statuses.append(status)
        if status == 'done':
            raise self.refusal
        self.task['status'] = status


def _phantom_done_refusal() -> DoneGateRejection:
    return DoneGateRejection(TASK_ID, [MISSING_FILE], _RAW)


def _deterministic_row(metadata: dict) -> dict:
    return {
        'id': TASK_ID,
        'title': 'Operator gate',
        'description': 'Remove the stray audit files',
        'status': 'pending',
        'metadata': {'task_kind': 'deterministic', 'files': [MISSING_FILE], **metadata},
    }


def _deploy_before_done(target_unit: str | None) -> dict:
    return {
        'script': '/tmp/test-deploy.sh',
        'args': [],
        'env': {},
        'cwd': '/tmp',
        'timeout_secs': 30,
        'target_unit': target_unit,
    }


def _seed_resolved_own_record(queue: EscalationQueue) -> None:
    record = Escalation(
        id=queue.make_id(TASK_ID), task_id=TASK_ID,
        agent_role=DETERMINISTIC_AGENT_ROLE, severity='critical',
        category='milestone_gate', summary='Operator gate', level=2,
    )
    queue.submit(record)
    queue.resolve(
        record.id, 'stray files removed', resolved_by='human',
        resolution_action='resume', resolution_class='actionable',
    )


def _pure_gate_resume(queue: EscalationQueue) -> dict:
    _seed_resolved_own_record(queue)
    return _deterministic_row({
        'always_escalates': True,
        'before_done': None,
        'gate_escalated_at': '2026-12-01T00:00:00+00:00',
    })


def _curator_gate_resume(queue: EscalationQueue) -> dict:
    _seed_resolved_own_record(queue)
    return _deterministic_row({
        'always_escalates': True,
        'before_done': None,
        'gate_escalated_at': '2026-12-01T00:00:00+00:00',
        HUMAN_CURATOR_GATE_KEY: True,
        HUMAN_CURATOR_ADJUDICATED_AT_KEY: '2026-12-02T00:00:00+00:00',
    })


def _crash_resume_verified(queue: EscalationQueue) -> dict:
    return _deterministic_row({
        'always_escalates': False,
        'before_done': _deploy_before_done('orchestrator-reify.service'),
        'before_done_ran_at': '2026-12-01T00:00:00+00:00',
        'before_done_verified_at': '2026-12-01T00:01:00+00:00',
        'before_done_verified_pid': 4242,
    })


def _act_then_ask_resume(queue: EscalationQueue) -> dict:
    _seed_resolved_own_record(queue)
    return _deterministic_row({
        'always_escalates': True,
        'before_done': _deploy_before_done('orchestrator-reify.service'),
        'before_done_ran_at': '2026-12-01T00:00:00+00:00',
        'gate_escalated_at': '2026-12-01T00:05:00+00:00',
    })


def _target_unitless_deploy(queue: EscalationQueue) -> dict:
    return _deterministic_row({
        'always_escalates': False,
        'before_done': _deploy_before_done(None),
    })


def _passing_predicate(queue: EscalationQueue) -> dict:
    return _deterministic_row({
        'always_escalates': False,
        'before_done': {**_deploy_before_done(None), 'kind': 'predicate'},
    })


def _passing_recurrence_carrier(queue: EscalationQueue) -> dict:
    row = _passing_predicate(queue)
    row['metadata']['recurrence'] = {'key': 'stray-audit', 'interval_secs': 86400}
    return row


@dataclass
class _Run:
    scheduler: _RefusingScheduler
    queue: EscalationQueue
    sleeper: AsyncMock
    outcome: WorkflowOutcome

    def pending(self) -> list[Escalation]:
        return self.queue.get_by_task(
            TASK_ID, status='pending', agent_role=DETERMINISTIC_AGENT_ROLE,
        )


async def _run(
    tmp_path: Path,
    build_row: Callable[[EscalationQueue], dict],
    refusal: Exception,
) -> _Run:
    queue = EscalationQueue(tmp_path / 'escalations')
    scheduler = _RefusingScheduler(build_row(queue), refusal)
    sleeper = AsyncMock()
    runner = DeterministicRunner(
        scheduler=scheduler,
        escalation_queue=queue,
        unit_inspector=AsyncMock(),
        script_runner=AsyncMock(return_value=(0, 'ok')),
        sleeper=sleeper,
    )
    outcome = await runner.run(
        TaskAssignment(task_id=TASK_ID, task=scheduler.task, modules=[]),
    )
    return _Run(scheduler, queue, sleeper, outcome)


_DONE_WRITING_ARMS = [
    pytest.param(_pure_gate_resume, id='pure-gate-resume'),
    pytest.param(_curator_gate_resume, id='curator-gate-resume'),
    pytest.param(_act_then_ask_resume, id='act-then-ask-resume'),
    pytest.param(_crash_resume_verified, id='crash-resume-verified'),
    pytest.param(_target_unitless_deploy, id='writeback-deploy-success'),
    pytest.param(_passing_predicate, id='predicate-rc0'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('build_row', _DONE_WRITING_ARMS)
async def test_a_refused_done_write_blocks_behind_one_escalation(tmp_path, build_row):
    run = await _run(tmp_path, build_row, _phantom_done_refusal())

    assert run.outcome == WorkflowOutcome.BLOCKED
    assert run.scheduler.statuses.count('done') == 1, run.scheduler.statuses
    assert run.scheduler.statuses[-2:] == ['done', 'blocked'], run.scheduler.statuses
    pending = run.pending()
    assert len(pending) == 1, pending
    assert pending[0].level == 2
    assert pending[0].category == 'infra_issue'
    assert MISSING_FILE in pending[0].detail
    assert 'done_gate_missing_files' in pending[0].detail
    run.sleeper.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_carrier_close_files_milestone_check_failed(tmp_path):
    run = await _run(tmp_path, _passing_recurrence_carrier, _phantom_done_refusal())

    assert run.outcome == WorkflowOutcome.BLOCKED
    assert run.scheduler.statuses[-2:] == ['done', 'blocked'], run.scheduler.statuses
    pending = run.pending()
    assert len(pending) == 1, pending
    assert pending[0].category == 'milestone_check_failed'
    assert 'done_gate_missing_files' in pending[0].detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'refusal',
    [
        pytest.param(
            ProvenanceValidationRejection(TASK_ID, 'done_provenance_invalid', _RAW),
            id='provenance-invalid',
        ),
        pytest.param(
            SetTaskStatusRejected(TASK_ID, 'some_future_refusal', _RAW, target_status='done'),
            id='generic-refusal',
        ),
    ],
)
async def test_any_refusal_kind_blocks_behind_one_escalation_naming_it(tmp_path, refusal):
    run = await _run(tmp_path, _pure_gate_resume, refusal)

    assert run.outcome == WorkflowOutcome.BLOCKED
    assert run.scheduler.statuses[-2:] == ['done', 'blocked'], run.scheduler.statuses
    pending = run.pending()
    assert len(pending) == 1, pending
    assert refusal.error_code in pending[0].detail


@pytest.mark.asyncio
async def test_a_refusal_reporting_the_row_already_terminal_is_done_with_no_escalation(tmp_path):
    lost_race = SetTaskStatusRejected(
        TASK_ID, 'terminal_exit_rejected', _RAW, old_status='done', target_status='done',
    )

    run = await _run(tmp_path, _pure_gate_resume, lost_race)

    assert run.outcome == WorkflowOutcome.DONE
    assert run.pending() == []
    assert 'blocked' not in run.scheduler.statuses


@pytest.mark.asyncio
async def test_a_refused_gate_stays_quiescent_while_its_escalation_is_pending(tmp_path):
    first = await _run(tmp_path, _pure_gate_resume, _phantom_done_refusal())
    statuses_before = len(first.scheduler.statuses)

    runner = DeterministicRunner(scheduler=first.scheduler, escalation_queue=first.queue)
    outcome = await runner.run(
        TaskAssignment(task_id=TASK_ID, task=first.scheduler.task, modules=[]),
    )

    assert outcome == WorkflowOutcome.BLOCKED
    assert first.scheduler.statuses[statuses_before:] == []
    assert len(first.pending()) == 1
