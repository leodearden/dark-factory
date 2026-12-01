"""The simulated provider-outage dispatch substrate.

A scenario built on it dispatches a scripted cast through the real
``Harness._run_slot`` -> real ``TaskWorkflow`` (from the real ``build_workflow``)
-> real ``Harness._apply_retry_cap`` -> a real ``Scheduler`` (park-stop wired to
the production callback) and a real ``EscalationQueue``, on one simulated clock.
Only boundaries owned by other PRDs or other processes are faked: the agent CLI
(``invoke_with_cap_retry`` answers from a ``CliScript``), the worktree and
already-merged probes, the merge tail, the briefing, and fused-memory (an
in-memory task store behind the scheduler's ``mcp_session`` seam). Each scenario
supplies its own ``build_workflow`` factory and decides which phases run for real.

One departure from production is deliberate: a scenario opens every dispatch's
lane under its own base, so the TASK-lifetime ``.task-meta`` root
(``TaskArtifacts.task_root_for``) is fresh rather than shared across the task's
lanes. A scenario that needs plan.json, iterations.jsonl or review state to
follow a task across re-dispatches must share the base instead.

The config is the package defaults: callers request conftest's
``code_default_config`` fixture, which unpins the operational yaml.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypedDict, Unpack
from unittest.mock import AsyncMock, patch

import pytest
from _orch_helpers import HermeticMcpSession
from escalation.queue import EscalationQueue

from orchestrator.agents.invoke import AgentResult
from orchestrator.artifacts import ReviewAggregation, TaskArtifacts
from orchestrator.config import OrchestratorConfig, TranscriptArchiveConfig
from orchestrator.harness import Harness, TaskReport
from orchestrator.scheduler import Scheduler, TaskAssignment
from orchestrator.slot_lease import SlotLease
from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import FailureCategory
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome, WorkflowState

__all__ = [
    'PROVIDER_529_ERROR',
    'AgentScript',
    'CliScript',
    'OutageTaskStore',
    'SimClock',
    'SubstrateKnobs',
    'build_outage_harness',
    'cast_assignment',
    'dispatch',
    'failing_verify_result',
    'healthy_implementer_result',
    'incident_529_result',
    'install_scenario',
    'one_step_plan',
    'open_lane',
    'package_default_config',
    'reify_4429_wedge_result',
    'sigkill_wedge_result',
    'stub_lane_setup',
    'stub_merge_landing',
    'stub_recovery_probes',
    'stub_review_passing',
    'stub_verify_passing',
]

PROVIDER_529_ERROR = (
    'API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
)

_EPOCH = datetime(2026, 7, 29, 9, 0, tzinfo=UTC)
_RUN_ID = 'run-api-outage-sim'
_KILL_DURATION_MS = 120_000
_MERGE_SHA = '3320' * 10


def incident_529_result() -> AgentResult:
    """The SIGTERM-flushed 529 kill: zero output, the provider error at the end of the stream."""
    return AgentResult(
        success=False,
        output='x' * 10_000 + PROVIDER_529_ERROR,
        timed_out=True,
        turns=0,
        cost_usd=0.0,
        duration_ms=_KILL_DURATION_MS,
        transcript_turns=0,
        api_error_status=529,
    )


def sigkill_wedge_result() -> AgentResult:
    """A SIGKILLed wedge: nothing flushed, so no status is attached."""
    return AgentResult(
        success=False,
        output='',
        timed_out=True,
        turns=0,
        cost_usd=0.0,
        duration_ms=_KILL_DURATION_MS,
        transcript_turns=0,
        api_error_status=None,
    )


def reify_4429_wedge_result() -> AgentResult:
    """The reify-4429 wedge: a 20-minute zero-output run with no status attached."""
    return AgentResult(
        success=False,
        output='Agent produced no output',
        timed_out=True,
        turns=0,
        cost_usd=0.0,
        duration_ms=1_200_000,
        transcript_turns=0,
        api_error_status=None,
    )


def failing_verify_result() -> VerifyResult:
    """A task verify that fails its tests, so the debugfix loop hands it to the debugger."""
    return VerifyResult(
        passed=False,
        test_output='FAILED test_farewell',
        lint_output='',
        type_output='',
        summary='tests failed',
        category=FailureCategory.TEST_FAILURE,
        cause_hint='FAILED test_lib.py::test_farewell',
    )


def healthy_implementer_result() -> AgentResult:
    """A productive implementer session with the provider up."""
    return AgentResult(
        success=True,
        output='step-1 implemented',
        timed_out=False,
        turns=12,
        cost_usd=0.42,
        duration_ms=90_000,
        transcript_turns=12,
    )


class SimClock:
    """Seconds since the outage began; feeds the scheduler's monotonic and wall clocks."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def wall(self) -> datetime:
        return _EPOCH + timedelta(seconds=self.now)

    def advance_to(self, at: float) -> None:
        assert at >= self.now, f'the simulated clock may not run backwards ({self.now} -> {at})'
        self.now = at


class OutageTaskStore(HermeticMcpSession):
    """fused-memory as the scheduler sees it: one status per task and an ordered write log."""

    def __init__(self, task_ids: tuple[str, ...]) -> None:
        super().__init__()
        self._status = dict.fromkeys(task_ids, 'pending')
        self._writes: dict[str, list[str]] = {tid: [] for tid in task_ids}

    async def call_tool(self, name: str, arguments: dict, timeout: float = 30) -> dict:
        if name == 'set_task_status':
            task_id, status = str(arguments['id']), str(arguments['status'])
            self._status[task_id] = status
            self._writes[task_id].append(status)
        if name == 'get_task':
            task_id = str(arguments['id'])
            return self._envelope(json.dumps({'id': task_id, 'status': self._status[task_id]}))
        return await super().call_tool(name, arguments, timeout)

    def writes(self) -> dict[str, tuple[str, ...]]:
        return {tid: tuple(log) for tid, log in self._writes.items()}

    def statuses(self) -> dict[str, str]:
        return dict(self._status)


AgentScript = Callable[[str, int], AgentResult]
"""A cast member's CLI: ``script(role, n)`` answers the member's n-th call, made by *role*."""

_INVOKE_LABEL = re.compile(r'Task (?P<task_id>\S+) \[(?P<role>[^\]]+)\]')


class CliScript:
    """``invoke_with_cap_retry`` for a cast: each call is answered by its task's script.

    A call is attributed to its task by the ``cwd`` its dispatch's lane registered,
    and to its role by the ``label`` ``TaskWorkflow._invoke`` passes. A successful
    implementer session marks its plan step done, as the implementer does through
    plan-tools.
    """

    def __init__(self, scripts: Mapping[str, AgentScript]) -> None:
        self._scripts = scripts
        self._dispatch_by_cwd: dict[Path, tuple[str, TaskArtifacts]] = {}
        self._calls: Counter[str] = Counter()
        self._role_calls: Counter[tuple[str, str]] = Counter()

    def register_worktree(self, worktree: Path, task_id: str, artifacts: TaskArtifacts) -> None:
        self._dispatch_by_cwd[worktree] = (task_id, artifacts)

    def calls(self, task_id: str) -> int:
        return self._calls[task_id]

    def calls_by_role(self, task_id: str) -> dict[str, int]:
        return {role: n for (tid, role), n in self._role_calls.items() if tid == task_id}

    def next_duration_secs(self, task_id: str, role: str) -> float:
        return self._scripts[task_id](role, self._calls[task_id] + 1).duration_ms / 1000

    async def __call__(self, **kwargs: object) -> AgentResult:
        task_id, artifacts = self._dispatch_by_cwd[Path(str(kwargs['cwd']))]
        role = _role_of(str(kwargs['label']), task_id)
        self._calls[task_id] += 1
        self._role_calls[task_id, role] += 1
        result = self._scripts[task_id](role, self._calls[task_id])
        if result.success and role == 'implementer':
            artifacts.update_step_status('step-1', 'done')
        return result


def _role_of(label: str, task_id: str) -> str:
    match = _INVOKE_LABEL.fullmatch(label)
    assert match is not None, f'unrecognised invoke label {label!r}'
    assert match['task_id'] == task_id, (
        f'invoke label {label!r} names another task than the lane it ran in ({task_id})'
    )
    return match['role']


class SubstrateKnobs(TypedDict, total=False):
    """The config knobs a scenario may move off their package defaults: none is PRD-owned."""

    reviewer_stagger_secs: float
    escalate_preexisting_main_break: bool


def package_default_config(tmp_path: Path, **knobs: Unpack[SubstrateKnobs]) -> OrchestratorConfig:
    """Package defaults for every PRD-owned knob; only substrate knobs may be overridden."""
    project_layer = Path(os.environ['ORCH_CONFIG_PATH'])
    assert not project_layer.exists(), (
        f'request the code_default_config fixture: the config would layer {project_layer}'
    )
    unknown = sorted(knobs.keys() - SubstrateKnobs.__optional_keys__)
    assert not unknown, f'{unknown} are not substrate knobs; PRD-owned knobs keep their defaults'
    return OrchestratorConfig(
        project_root=tmp_path,
        transcript_archive=TranscriptArchiveConfig(enabled=False),
        inter_iteration_rebase=False,
        **knobs,
    )


def install_scenario(
    monkeypatch: pytest.MonkeyPatch, build_workflow: Callable[..., TaskWorkflow], cli: CliScript,
) -> None:
    """``_run_slot`` builds its workflows with *build_workflow*, and every agent CLI call reaches *cli*."""
    monkeypatch.setattr('orchestrator.harness.build_workflow', build_workflow)
    monkeypatch.setattr('orchestrator.workflow.invoke_with_cap_retry', cli)


def build_outage_harness(
    config: OrchestratorConfig,
    store: OutageTaskStore,
    clock: SimClock,
    queue: EscalationQueue,
    *,
    seed: int,
) -> Harness:
    """A real ``Harness`` whose scheduler runs on *clock* against *store* and files into *queue*."""
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.OverrideStore'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        harness = Harness(config)
    scheduler = Scheduler(
        config,
        callbacks=harness.scheduler.callbacks,
        mcp_session=store,
        time_source=clock,
        monotonic_clock_source=clock,
        wall_time_source=clock.wall,
        jitter_source=random.Random(seed).uniform,
    )
    scheduler.finish_startup()
    scheduler.escalation_queue = queue
    harness.scheduler = scheduler
    harness._escalation_queue = queue
    harness._run_id = _RUN_ID
    harness.briefing.build_implementer_prompt = AsyncMock(return_value='Implement step-1.')
    return harness


async def dispatch(harness: Harness, assignment: TaskAssignment) -> TaskReport:
    """One dispatch: the task goes in-progress, then the real ``_run_slot`` runs it on a fresh lease."""
    task_id = assignment.task_id
    await harness.scheduler.set_task_status(task_id, 'in-progress')
    slot = asyncio.Semaphore(1)
    await slot.acquire()
    report = await harness._run_slot(assignment, SlotLease(task_id, harness.scheduler, slot))
    assert report is not None, f'task {task_id}: _run_slot returned no report'
    return report


def cast_assignment(
    task_id: str, *, description: str, metadata: Mapping[str, object] | None = None,
) -> TaskAssignment:
    return TaskAssignment(
        task_id=task_id,
        task={
            'id': task_id, 'title': f'task {task_id}', 'description': description,
            'status': 'pending', 'metadata': dict(metadata or {}), 'dependencies': [],
        },
        modules=['lib'],
    )


def one_step_plan(task_id: str) -> dict:
    return {
        'task_id': task_id,
        'title': f'task {task_id}',
        'files': [],
        'analysis': 'provider-outage simulation',
        'prerequisites': [],
        'steps': [{
            'id': 'step-1', 'type': 'impl', 'description': 'do the work', 'status': 'pending',
            'commit': None, 'prerequisites': [], 'files': [],
        }],
    }


def open_lane(wf: TaskWorkflow, lane: Path, cli: CliScript) -> TaskArtifacts:
    """What worktree setup leaves behind in the existing *lane*: initialised artifacts and the
    lane ``.task/`` links into them, registered with *cli*. No base commit is recorded."""
    artifacts = TaskArtifacts.for_task(lane, wf.task_id)
    artifacts.init(wf.task_id, wf.task.get('title', ''), wf.task.get('description', ''))
    artifacts.ensure_lane_symlinks()
    wf.worktree = lane
    wf.artifacts = artifacts
    cli.register_worktree(lane, wf.task_id, artifacts)
    return artifacts


def stub_lane_setup(
    wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch, setup: Callable[[str], Awaitable[None]],
) -> None:
    """Worktree setup is *setup*, called with the branch name; it ends by calling ``open_lane``."""
    monkeypatch.setattr(wf, '_setup_worktree_and_artifacts', setup)


def stub_recovery_probes(wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The already-merged, merge-retry and pre-execute recovery probes all find nothing to recover."""
    for probe in (
        '_recover_if_already_merged',
        '_resume_merge_retry_if_pending',
        '_recover_before_execute',
    ):
        monkeypatch.setattr(wf, probe, AsyncMock(return_value=None))


def stub_verify_passing(wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The verify/debugfix loop passes without running a verify or an agent."""
    monkeypatch.setattr(wf, '_verify_debugfix_loop', AsyncMock(return_value=WorkflowOutcome.DONE))


def stub_review_passing(wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The review phase passes without running a reviewer: no blocking issue, no suggestion."""
    monkeypatch.setattr(wf, '_review', AsyncMock(return_value=ReviewAggregation(
        has_blocking_issues=False, blocking_issues=[], suggestions=[], reviews={},
    )))


def stub_merge_landing(wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The merge phase lands: the done write, then the DONE phase, as the real tail orders them."""

    async def merge_and_finalise(branch_name: str) -> WorkflowOutcome:
        wf._enter_phase(WorkflowState.MERGE)
        await wf.scheduler.mark_done(wf.task_id, kind='merged', sha=_MERGE_SHA)
        wf._enter_phase(WorkflowState.DONE)
        return WorkflowOutcome.DONE

    monkeypatch.setattr(wf, '_merge_and_finalise', merge_and_finalise)
