"""Drive one task through a harness's slot path, its workflow stubbed to return a given ``TerminalReport``.

``build_slot_harness`` builds a ``Harness`` with its startup collaborators
patched out and a scheduler stub that answers every call the slot path makes.
``run_slot`` runs ``Harness._run_slot`` once and returns its report.
``launch_slot`` starts the slot through ``Harness._launch_slot``, whose
done-callback records the report the way the run loop's slots do, and returns
what it recorded once the slot ends.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from _recording_event_store import _RecordingEventStore

from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness, TaskReport
from orchestrator.scheduler import TaskAssignment
from orchestrator.slot_lease import SlotLease
from orchestrator.workflow import TerminalReport, WorkflowState


def build_slot_harness(config: OrchestratorConfig, *, task_id: str) -> Harness:
    """A harness over *config* whose scheduler stub reports *task_id* in progress."""
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.OverrideStore'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        harness = Harness(config)
    harness.scheduler = MagicMock()
    harness.scheduler.is_deterministic = MagicMock(return_value=False)
    harness.scheduler.get_status = AsyncMock(return_value='in-progress')
    harness.scheduler.set_task_status = AsyncMock()
    harness.scheduler.update_task = AsyncMock(return_value=True)
    harness.scheduler.get_task = AsyncMock(return_value={'id': task_id, 'metadata': {}})
    harness.scheduler.release = MagicMock()
    harness.event_store = _RecordingEventStore()
    return harness


async def run_slot(harness: Harness, terminal: TerminalReport, *, task_id: str) -> TaskReport:
    """``_run_slot``'s report for *task_id* when its workflow returns *terminal*."""
    assignment = _assignment(task_id)
    with _workflow_returning(terminal):
        report = await harness._run_slot(assignment, _lease(harness, assignment))
    assert report is not None, 'expected _run_slot to return a TaskReport'
    return report


async def launch_slot(
    harness: Harness, terminal: TerminalReport, *, task_id: str,
) -> list[TaskReport]:
    """The reports *task_id*'s launched slot recorded when its workflow returned *terminal*."""
    assignment = _assignment(task_id)
    reports: list[TaskReport] = []
    with _workflow_returning(terminal):
        slot = harness._launch_slot(assignment, _lease(harness, assignment), reports)
        await asyncio.wait({slot})
    return reports


def _assignment(task_id: str) -> TaskAssignment:
    return TaskAssignment(task_id=task_id, task={'title': f'task {task_id}'}, modules=[])


def _lease(harness: Harness, assignment: TaskAssignment) -> SlotLease:
    return SlotLease(assignment.task_id, harness.scheduler, MagicMock())


@contextmanager
def _workflow_returning(terminal: TerminalReport) -> Iterator[None]:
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
        yield
