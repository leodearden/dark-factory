"""The review arm's transient-reviewer requeue stamps a structured cause (task 6771).

A real ``TaskWorkflow.run()`` plans, executes and verifies through
``_workflow_helpers.AgentStub``; every reviewer then fails with a provider
5xx, which is requeue-eligible, so the run exits REQUEUED from the review arm.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _workflow_helpers import (
    AgentStub,
    _build_workflow,
    _derive_meta_root_like_production,
    _init_repo,
)

from orchestrator.agents.invoke import AgentResult
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.requeue_cause import RequeueCause
from orchestrator.scheduler import TaskAssignment
from orchestrator.verify import VerifyResult
from orchestrator.workflow import WorkflowOutcome

# Without the meta-root fixture, AgentStub's artifact writes are invisible to
# the workflow's meta_root and the run never leaves EXECUTE.
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.usefixtures(_derive_meta_root_like_production.__name__),
    pytest.mark.medium,
]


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


class _OverloadedReviewerStub(AgentStub):
    def _reviewer(self, role: str, output_schema: dict | None) -> AgentResult:
        return AgentResult(success=False, output='API Error: 529 Overloaded', api_error_status=529)


async def test_transient_reviewer_requeue_stamps_reviewer_transient(
    config, git_ops, task_assignment, monkeypatch,
):
    stub = _OverloadedReviewerStub()
    workflow, scheduler = _build_workflow(config, git_ops, task_assignment, stub)
    monkeypatch.setattr('orchestrator.workflow.invoke_agent', stub.invoke_agent)
    monkeypatch.setattr(
        'orchestrator.workflow.run_scoped_verification',
        AsyncMock(return_value=VerifyResult(
            passed=True, test_output='OK', lint_output='',
            type_output='', summary='All checks passed',
        )),
    )

    report = await workflow.run()

    assert report.outcome == WorkflowOutcome.REQUEUED
    assert report.requeue_cause is RequeueCause.REVIEWER_TRANSIENT
    assert any(role.startswith('reviewer') for role in stub.calls)
    assert scheduler.statuses[workflow.task_id][-1] == 'pending'
