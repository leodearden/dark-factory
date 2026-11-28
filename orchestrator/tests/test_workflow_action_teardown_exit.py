"""TaskWorkflow's exit while a Table-B action teardown owns the task row.

``orchestrator/src/orchestrator/harness.py::Harness._action_teardown_and_set_status``
(restart -> 'pending', abandon -> 'cancelled') stamps the task, writes its
target row, and only later sets the workflow's cancel event.  A workflow
that blocks inside that window has its own 'blocked' write absorbed by the
scheduler.  It must then yield its exit to the teardown: report what the
teardown's own soft cancel would have reported, and leave behind no
``last_blocked_at`` stamp, dry-run investigation or escalation against a
row the operator has already re-pended or cancelled.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

# ``_derive_meta_root_like_production`` is an autouse fixture: autouse only
# applies within a module where pytest can SEE the fixture, so its name is
# imported explicitly (same precedent as test_workflow_state_machine_boundary.py).
from _workflow_helpers import (
    AgentStub,
    FakeScheduler,
    _build_workflow_with_escalation,
    _derive_meta_root_like_production,  # noqa: F401  autouse fixture, see above
    _init_repo,
)
from escalation.queue import EscalationQueue
from shared.cli_invoke import AllAccountsCappedException

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.dry_run_unblock import investigation_task_name
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import TRANSIENT_INFRA_REASON_PREFIX, MergeOutcome
from orchestrator.scheduler import TaskAssignment
from orchestrator.verify import VerifyResult
from orchestrator.workflow import TaskWorkflow
from orchestrator.workflow_types import TerminalReport, WorkflowOutcome, WorkflowState


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    repo.mkdir()
    _init_repo(repo)
    return repo


@pytest.fixture
def config(git_repo: Path) -> OrchestratorConfig:
    return OrchestratorConfig(
        project_root=git_repo,
        max_concurrent_tasks=1,
        max_execute_iterations=5,
        max_verify_attempts=3,
        max_review_cycles=2,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )


@pytest.fixture
def git_ops(config: OrchestratorConfig) -> GitOps:
    return GitOps(config.git, config.project_root)


@pytest.fixture
def task_assignment() -> TaskAssignment:
    return TaskAssignment(
        task_id='42',
        task={
            'id': '42',
            'title': 'Add farewell function',
            'description': 'Add a farewell(name) function to lib.py with tests',
            'status': 'pending',
            'metadata': {'files': ['lib']},
            'dependencies': [],
        },
        modules=['lib'],
    )


@dataclass(frozen=True)
class TeardownRun:
    report: TerminalReport
    workflow: TaskWorkflow
    scheduler: FakeScheduler
    queue: EscalationQueue
    dry_run_calls: list[dict]


async def _run_under_teardown(
    config: OrchestratorConfig,
    git_ops: GitOps,
    assignment: TaskAssignment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    teardown_row: str | None,
) -> TeardownRun:
    """Run the workflow into a block; with *teardown_row* set, a teardown
    stamps the task and writes that row just before the block."""
    workflow, scheduler, queue = _build_workflow_with_escalation(
        config, git_ops, assignment, AgentStub(), tmp_path,
        spawn_merge_worker=False,
    )
    tid = workflow.task_id
    dry_run_calls: list[dict] = []

    async def record_dry_run(**kwargs):
        dry_run_calls.append(kwargs)

    async def teardown_then_cap(*args, **kwargs):
        if teardown_row is not None:
            scheduler.blocked_write_suppressed_ids.add(tid)
            await scheduler.set_task_status(tid, teardown_row)
        raise AllAccountsCappedException(
            retries=3, elapsed_secs=120.0, label='Task 42 [architect]',
        )

    monkeypatch.setattr('orchestrator.workflow.run_dry_run_unblock', record_dry_run)
    monkeypatch.setattr('orchestrator.workflow.invoke_agent', teardown_then_cap)

    report = await workflow.run()

    me = asyncio.current_task()
    investigations = [
        t for t in asyncio.all_tasks()
        if t is not me and t.get_name() == investigation_task_name(tid)
    ]
    await asyncio.gather(*investigations, return_exceptions=True)
    return TeardownRun(report, workflow, scheduler, queue, dry_run_calls)


def _last_blocked_at_stamps(scheduler: FakeScheduler) -> list[dict]:
    return [
        payload for _tid, payload in scheduler.update_task_calls
        if isinstance(payload, dict) and 'last_blocked_at' in payload
    ]


@pytest.mark.asyncio
class TestRestartOwnsTheRow:
    async def test_exit_is_the_soft_cancel_the_teardown_would_have_caused(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_under_teardown(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            teardown_row='pending',
        )

        assert run.report.outcome == WorkflowOutcome.SOFT_CANCELLED
        assert run.report.phase == run.workflow.machine.state == WorkflowState.CANCELLED
        assert run.scheduler.statuses[run.workflow.task_id][-1] == 'pending'

    async def test_leaves_no_block_side_effects_behind(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_under_teardown(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            teardown_row='pending',
        )

        assert _last_blocked_at_stamps(run.scheduler) == []
        assert run.dry_run_calls == []
        assert run.queue.get_by_task(run.workflow.task_id) == []


@pytest.mark.asyncio
class TestAbandonOwnsTheRow:
    async def test_exit_is_the_observed_cancellation_with_no_side_effects(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_under_teardown(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            teardown_row='cancelled',
        )

        assert run.report.outcome == WorkflowOutcome.CANCELLED
        assert run.workflow.machine.state == WorkflowState.CANCELLED
        assert run.scheduler.statuses[run.workflow.task_id][-1] == 'cancelled'
        assert _last_blocked_at_stamps(run.scheduler) == []
        assert run.dry_run_calls == []
        assert run.queue.get_by_task(run.workflow.task_id) == []


@pytest.mark.asyncio
class TestNoTeardown:
    async def test_block_still_reports_blocked_with_its_side_effects(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_under_teardown(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            teardown_row=None,
        )

        assert run.report.outcome == WorkflowOutcome.BLOCKED
        assert len(_last_blocked_at_stamps(run.scheduler)) == 1
        assert len(run.dry_run_calls) == 1
        assert run.queue.get_by_task(run.workflow.task_id) != []


@dataclass(frozen=True)
class MergeBlockRun:
    report: TerminalReport
    workflow: TaskWorkflow
    scheduler: FakeScheduler
    queue: EscalationQueue


async def _run_into_merge_phase_infra_block(
    config: OrchestratorConfig,
    git_ops: GitOps,
    assignment: TaskAssignment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart_lands_first: bool,
) -> MergeBlockRun:
    """Run the workflow to its merge, which comes back transient-infra blocked:
    a merge_phase=True block that goes straight to a human (escalate_to_human).
    With *restart_lands_first*, a restart stamps the task and re-pends its row
    while the merge is in flight."""
    stub = AgentStub()
    workflow, scheduler, queue = _build_workflow_with_escalation(
        config, git_ops, assignment, stub, tmp_path, spawn_merge_worker=False,
    )
    tid = workflow.task_id
    merge_queue = workflow.merge_queue
    assert merge_queue is not None

    async def merge_worker() -> None:
        request = await merge_queue.get()
        if restart_lands_first:
            scheduler.blocked_write_suppressed_ids.add(tid)
            await scheduler.set_task_status(tid, 'pending')
        request.result.set_result(MergeOutcome(
            'blocked', reason=f'{TRANSIENT_INFRA_REASON_PREFIX}: ENOSPC',
        ))

    monkeypatch.setattr('orchestrator.workflow.invoke_agent', stub.invoke_agent)
    monkeypatch.setattr(
        'orchestrator.workflow.run_scoped_verification',
        AsyncMock(return_value=VerifyResult(
            passed=True, test_output='OK', lint_output='',
            type_output='', summary='All checks passed',
        )),
    )
    worker = asyncio.create_task(merge_worker())
    try:
        report = await workflow.run()
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    return MergeBlockRun(report, workflow, scheduler, queue)


@pytest.mark.asyncio
class TestMergePhaseBlock:
    async def test_files_no_escalation_against_a_restarted_row(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_into_merge_phase_infra_block(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            restart_lands_first=True,
        )

        assert run.report.outcome == WorkflowOutcome.SOFT_CANCELLED
        assert run.report.phase == run.workflow.machine.state == WorkflowState.CANCELLED
        assert run.scheduler.statuses[run.workflow.task_id][-1] == 'pending'
        assert run.queue.get_by_task(run.workflow.task_id) == []

    async def test_without_a_teardown_the_block_goes_to_a_human(
        self, config, git_ops, task_assignment, tmp_path, monkeypatch,
    ):
        run = await _run_into_merge_phase_infra_block(
            config, git_ops, task_assignment, tmp_path, monkeypatch,
            restart_lands_first=False,
        )

        assert run.report.outcome == WorkflowOutcome.BLOCKED
        assert run.scheduler.statuses[run.workflow.task_id][-1] == 'blocked'
        assert [
            (e.level, e.category) for e in run.queue.get_by_task(run.workflow.task_id)
        ] == [(1, 'infra_issue')]
