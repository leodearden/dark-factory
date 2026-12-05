"""Builders for the TaskWorkflow and the classified-infra VerifyResults that
drive ``TaskWorkflow._run_scoped_verification_with_infra_retry``, and the
host-report cause hints those results carry when the infra condition is real.

The workflow's config mock is ``spec_set``, so every ``verify_infra_retry_*``
field the wrapper reads must be assigned in ``make_infra_retry_workflow``: an
unassigned field is a child MagicMock, and comparing it with an int raises
TypeError. Imported by bare module name -- ``orchestrator/tests/`` has no
``__init__.py``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from _orch_helpers import MOCK_WORKFLOW_PROJECT_ROOT, pydantic_spec

from orchestrator.config import OrchestratorConfig
from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import FailureCategory
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

# Lines a host emits verbatim on every attempt while the condition persists:
# the slot-acquire emitters and sentinel verify_classify.py's SEMAPHORE_TIMEOUT
# arm is grounded on, and the OS's ENOSPC rendering.
HOST_REPORT_HINTS: tuple[tuple[FailureCategory, str], ...] = (
    (
        FailureCategory.SEMAPHORE_TIMEOUT,
        'lib_test_semaphore.sh: failed to acquire test slot within 1800s '
        '(LOCK=/run/reify/test-slots.lock, N=8)',
    ),
    (
        FailureCategory.SEMAPHORE_TIMEOUT,
        'ERROR: cargo-test-occt-gated.sh: failed to acquire OCCT slot within 1800s '
        '(LOCK=/run/reify/occt-slots.lock, N=1)',
    ),
    (
        FailureCategory.SEMAPHORE_TIMEOUT,
        '@@REIFY_SLOT_TIMEOUT@@ reason=deadline slots=8 waited=1800 '
        'disposition=fatal lock=/run/reify/test-slots.lock',
    ),
    (FailureCategory.DISK_FULL, 'OSError: [Errno 28] No space left on device'),
)


def make_infra_retry_workflow(
    *,
    task_id: str = '1883',
    metadata: dict | None = None,
    verify_infra_retry_max_attempts: int = 3,
    verify_infra_retry_backoff_secs: float = 0.01,
    verify_infra_retry_max_backoff_secs: float = 0.1,
    verify_infra_retry_max_signature_repeat: int = 2,
    max_consecutive_infra_resumes: int = 3,
    task_verify=None,
) -> TaskWorkflow:
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {
        'id': task_id,
        'title': 'Test task',
        'description': 'Test desc',
        'metadata': metadata or {},
    }
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.project_root = MOCK_WORKFLOW_PROJECT_ROOT
    config.max_consecutive_infra_resumes = max_consecutive_infra_resumes
    config.verify_infra_retry_max_attempts = verify_infra_retry_max_attempts
    config.verify_infra_retry_backoff_secs = verify_infra_retry_backoff_secs
    config.verify_infra_retry_max_backoff_secs = verify_infra_retry_max_backoff_secs
    config.verify_infra_retry_max_signature_repeat = verify_infra_retry_max_signature_repeat
    config.max_verify_attempts = 5
    config.max_failure_signature_repeat = 3
    config.max_opaque_timeout_attempts = 3
    config.rebase_before_verify = False
    config.escalate_preexisting_main_break = False

    scheduler = MagicMock()
    scheduler.update_task = AsyncMock(return_value=True)
    scheduler.set_task_status = AsyncMock()
    scheduler.get_status = AsyncMock(return_value='in-progress')
    scheduler.get_task = AsyncMock(return_value={'id': task_id, 'metadata': metadata or {}})

    git_ops = MagicMock()
    git_ops.get_main_sha = AsyncMock(return_value='SHA-A')

    queue = MagicMock()
    queue.get_by_task = MagicMock(return_value=[])

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        escalation_queue=queue,
        task_verify=task_verify,
    )

    # Set up a fake worktree and artifacts so the loop doesn't crash on None
    wf.worktree = Path('/tmp/fake-worktree-1883')
    wf.artifacts = MagicMock()
    wf.artifacts.read_iteration_log = MagicMock(return_value=([], []))
    wf.artifacts.lane_plan_fault = MagicMock(return_value=None)

    # Stub _mark_blocked — the loop must NOT call this on transient retry
    wf._mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)

    return wf


def infra_category_verify_result(
    category: str = 'semaphore_timeout',
    *,
    cause_hint: str = '',
    summary: str = 'semaphore timeout',
) -> VerifyResult:
    return VerifyResult(
        passed=False,
        test_output='semaphore acquisition timed out',
        lint_output='',
        type_output='',
        summary=summary,
        category=category,
        cause_hint=cause_hint,
    )
