"""A provider outage at every Phase-2 requeue producer, driven through the real dispatch stack.

``run_phase2_outage`` dispatches a fixed cast through the ``_api_outage_sim``
substrate: the real harness, workflow, scheduler and escalation queue on one
simulated clock. Each provider-down member runs its phase under test for real
and meets a 529 kill there: planning (no initial plan, so the real architect
path runs), simple_task (declared ``complexity='simple'``, so the real
SIMPLE_TASK path runs), review (the real review arm, after a healthy
implementer and a verify stubbed passing) and debugfix (the real verify/debugfix
loop, whose task verify fails so the debugger runs). A quality-error control
runs the same real review arm, but its reviewer completes without leaving a
verdict. Every other role the cast reaches is healthy.

Every lane is a real repository checked out on the task branch forked from
``main``, as worktree setup leaves it: the planning path probes the branch for
committed work, the review arm computes its diff with git, and the debugfix
loop reads HEAD around the debugger. A member dispatched with a plan finds its
branch one commit ahead, standing for its healthy implementer's work. The
debugfix member runs with ``escalate_preexisting_main_break`` off, so a
failing verify goes straight to the debugger rather than to a real verify of
main.

Every member is first dispatched at t=0. Each provider-down member is then
re-dispatched once the cooldown its last requeue armed has run out, until the
transient requeue cap blocks it; the members' dispatches interleave on the one
clock, as they would during a real outage. A member whose dispatch ends any
other way is not re-dispatched, so the gate's row assertions report it.

Each provider-down member gets a recording steward factory. The workflow calls
a steward factory only once an L0 is pending, so a recorded call is the
regression signal; the factory's stewards resolve that L0 rather than hang.
The control has no steward factory, so its block files its L0 and returns.
"""

from __future__ import annotations

import heapq
import itertools
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from unittest.mock import AsyncMock

import pytest
from _api_outage_sim import (
    AgentScript,
    CliScript,
    OutageTaskStore,
    SimClock,
    build_outage_harness,
    cast_assignment,
    dispatch,
    failing_verify_result,
    healthy_implementer_result,
    incident_529_result,
    install_scenario,
    one_step_plan,
    open_lane,
    package_default_config,
    stub_lane_setup,
    stub_merge_landing,
    stub_recovery_probes,
    stub_review_passing,
    stub_verify_passing,
)
from _workflow_helpers import _init_repo, _make_resolving_steward
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.scheduler_state import RequeueCooldown

from orchestrator.agents.invoke import AgentResult
from orchestrator.agents.roles import reviewers_for
from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness, TaskReport
from orchestrator.scheduler import RequeueRecord, TaskAssignment
from orchestrator.verify import VerifyResult
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome
from orchestrator.workflow import build_workflow as real_build_workflow

__all__ = [
    'OutagePhase',
    'Phase2Cast',
    'Phase2Dispatch',
    'Phase2Ledger',
    'RunSnapshot',
    'run_phase2_outage',
]

SEED = 3323

_PLANNING_ID = '9301'
_SIMPLE_ID = '9302'
_REVIEW_ID = '9303'
_CONTROL_ID = '9304'
_DEBUGFIX_ID = '9305'

_PROMPT_BUILDERS = (
    'build_architect_prompt',
    'build_simple_task_prompt',
    'build_reviewer_prompt',
    'build_context_complete_reviewer_prompt',
    'build_debugger_prompt',
)


class OutagePhase(StrEnum):
    """The Phase-2 requeue producer a cast member runs for real."""

    PLANNING = 'planning'
    SIMPLE_TASK = 'simple_task'
    REVIEW = 'review'
    DEBUGFIX = 'debugfix'


@dataclass(frozen=True)
class Phase2Cast:
    """One provider-down member per Phase-2 requeue producer, and the review arm's
    quality-error control."""

    planning: str
    simple: str
    review: str
    debugfix: str
    control: str

    @property
    def provider_down(self) -> tuple[str, ...]:
        return (self.planning, self.simple, self.review, self.debugfix)

    @property
    def all_ids(self) -> tuple[str, ...]:
        return (*self.provider_down, self.control)


@dataclass(frozen=True)
class Phase2Dispatch:
    """One dispatch's report, and what the operator read paths showed right after it.

    ``cli_calls``, ``verify_calls`` and ``status_writes`` are this dispatch's own;
    ``escalations`` is everything filed for the task by the time it ended.
    """

    task_id: str
    report: TaskReport
    cli_calls: Mapping[str, int]
    verify_calls: int
    status_writes: tuple[str, ...]
    escalations: tuple[Escalation, ...]
    cooldown: RequeueCooldown | None
    transient_requeue_count: int
    requeue_history: tuple[RequeueRecord, ...]
    parked_live_count: int
    paused: bool


@dataclass(frozen=True)
class RunSnapshot:
    pending_escalations: tuple[Escalation, ...]
    paused: bool
    parked_live_count: int


@dataclass(frozen=True)
class Phase2Ledger:
    config: OrchestratorConfig
    cast: Phase2Cast
    dispatches: tuple[Phase2Dispatch, ...]
    end_of_run: RunSnapshot
    steward_factory_calls: Mapping[str, int]
    status_writes: Mapping[str, tuple[str, ...]]
    final_status: Mapping[str, str]
    escalations_by_task: Mapping[str, tuple[Escalation, ...]]

    def dispatches_of(self, task_id: str) -> tuple[Phase2Dispatch, ...]:
        return tuple(d for d in self.dispatches if d.task_id == task_id)


async def run_phase2_outage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Phase2Ledger:
    """Requires conftest's ``code_default_config`` fixture."""
    simulation = _Simulation(tmp_path, monkeypatch)
    await simulation.run()
    return simulation.ledger()


@dataclass(frozen=True)
class _Member:
    task_id: str
    phase: OutagePhase
    script: AgentScript

    @property
    def metadata(self) -> Mapping[str, object]:
        return {'complexity': 'simple'} if self.phase is OutagePhase.SIMPLE_TASK else {}

    @property
    def starts_planned(self) -> bool:
        return self.phase not in (OutagePhase.PLANNING, OutagePhase.SIMPLE_TASK)

    def assignment(self) -> TaskAssignment:
        return cast_assignment(
            self.task_id, description=f'{self.phase} outage cast member', metadata=self.metadata,
        )


def _verdictless_review_result() -> AgentResult:
    """A reviewer session that completes normally but never records a verdict."""
    return AgentResult(
        success=True,
        output='review complete',
        timed_out=False,
        turns=8,
        cost_usd=0.2,
        duration_ms=60_000,
        transcript_turns=8,
    )


def _roles_answer(roles: frozenset[str], make_result: Callable[[], AgentResult]) -> AgentScript:
    """*roles* are answered by *make_result*; every other role finds the provider healthy."""

    def script(role: str, _n: int) -> AgentResult:
        return make_result() if role in roles else healthy_implementer_result()

    return script


class _FailingVerify:
    """The task-verify boundary: every run fails its tests, and each run is counted per task."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    async def __call__(self, *args: object, task_id: str, **kwargs: object) -> VerifyResult:
        self.calls[task_id] += 1
        return failing_verify_result()


class _RecordingStewardFactory:
    """A steward factory that counts its calls; its stewards resolve the task's pending L0s."""

    def __init__(self, queue: EscalationQueue, task_id: str) -> None:
        self._steward = _make_resolving_steward(queue, task_id)
        self.calls = 0

    def __call__(self, worktree: Path, config_dir: Path) -> object:
        self.calls += 1
        return self._steward(worktree, config_dir)


class _WorkflowFactory:
    """``build_workflow`` for ``_run_slot``: the real workflow, with the member's phase under
    test real and the phases outside it stubbed as Phase 1 stubs them."""

    def __init__(
        self,
        members: Mapping[str, _Member],
        stewards: Mapping[str, _RecordingStewardFactory],
        verify: _FailingVerify,
        dispatch_root: Path,
        cli: CliScript,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._members = members
        self._stewards = stewards
        self._verify = verify
        self._dispatch_root = dispatch_root
        self._cli = cli
        self._monkeypatch = monkeypatch
        self._sequence = 0

    def __call__(self, **kwargs) -> TaskWorkflow:
        assignment: TaskAssignment = kwargs['assignment']
        member = self._members[assignment.task_id]
        wf = real_build_workflow(**{
            **kwargs,
            'steward_factory': self._stewards.get(member.task_id),
            'initial_plan': one_step_plan(member.task_id) if member.starts_planned else None,
            'task_verify': self._verify,
        })
        self._sequence += 1
        lane = self._dispatch_root / f'{self._sequence:03d}-{member.task_id}' / 'lane'
        stub_lane_setup(wf, self._monkeypatch, self._setup(wf, lane, implemented=member.starts_planned))
        stub_recovery_probes(wf, self._monkeypatch)
        if member.phase is not OutagePhase.DEBUGFIX:
            stub_verify_passing(wf, self._monkeypatch)
        if member.phase is not OutagePhase.REVIEW:
            stub_review_passing(wf, self._monkeypatch)
        stub_merge_landing(wf, self._monkeypatch)
        return wf

    def _setup(self, wf: TaskWorkflow, lane: Path, *, implemented: bool):
        async def setup_worktree_and_artifacts(branch_name: str) -> None:
            _seed_task_branch(lane, branch_name, implemented=implemented)
            open_lane(wf, lane, self._cli)

        return setup_worktree_and_artifacts


def _seed_task_branch(lane: Path, branch_name: str, *, implemented: bool) -> None:
    """*lane* as a real checkout of *branch_name* forked from ``main``; an *implemented*
    branch is one commit ahead."""
    lane.parent.mkdir(parents=True)
    _init_repo(lane)
    _git(lane, 'checkout', '-q', '-b', branch_name)
    if not implemented:
        return
    lib = lane / 'lib.py'
    lib.write_text(lib.read_text() + '\n\ndef farewell(name: str) -> str:\n    return f"Bye, {name}"\n')
    _git(lane, 'commit', '-q', '-am', 'Add farewell')


def _git(checkout: Path, *args: str) -> None:
    subprocess.run(['git', *args], cwd=checkout, check=True, capture_output=True)


def _brief_every_role(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    for builder in _PROMPT_BUILDERS:
        monkeypatch.setattr(harness.briefing, builder, AsyncMock(return_value=f'{builder} prompt'))


class _Simulation:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cast = Phase2Cast(
            planning=_PLANNING_ID, simple=_SIMPLE_ID, review=_REVIEW_ID, debugfix=_DEBUGFIX_ID,
            control=_CONTROL_ID,
        )
        self.config = package_default_config(
            tmp_path, reviewer_stagger_secs=0.0, escalate_preexisting_main_break=False,
        )
        reviewers = frozenset(r.name for r in reviewers_for(self.config.review.reviewer_briefing))
        self.members = (
            _Member(
                self.cast.planning, OutagePhase.PLANNING,
                _roles_answer(frozenset({'architect'}), incident_529_result),
            ),
            _Member(
                self.cast.simple, OutagePhase.SIMPLE_TASK,
                _roles_answer(frozenset({'simple_task'}), incident_529_result),
            ),
            _Member(self.cast.review, OutagePhase.REVIEW, _roles_answer(reviewers, incident_529_result)),
            _Member(
                self.cast.debugfix, OutagePhase.DEBUGFIX,
                _roles_answer(frozenset({'debugger'}), incident_529_result),
            ),
            _Member(
                self.cast.control, OutagePhase.REVIEW,
                _roles_answer(reviewers, _verdictless_review_result),
            ),
        )
        self.clock = SimClock()
        self.store = OutageTaskStore(self.cast.all_ids)
        self.cli = CliScript({m.task_id: m.script for m in self.members})
        self.queue = EscalationQueue(tmp_path / 'escalations')
        self.harness = build_outage_harness(self.config, self.store, self.clock, self.queue, seed=SEED)
        self.scheduler = self.harness.scheduler
        _brief_every_role(self.harness, monkeypatch)
        self.stewards = {
            tid: _RecordingStewardFactory(self.queue, tid) for tid in self.cast.provider_down
        }
        self.verify = _FailingVerify()
        factory = _WorkflowFactory(
            {m.task_id: m for m in self.members}, self.stewards, self.verify,
            tmp_path / 'dispatches', self.cli, monkeypatch,
        )
        install_scenario(monkeypatch, factory, self.cli)
        self.dispatches: list[Phase2Dispatch] = []

    async def run(self) -> None:
        sequence = itertools.count()
        arrivals: list[tuple[float, int, _Member]] = [(0.0, next(sequence), m) for m in self.members]
        while arrivals:
            at, _, member = heapq.heappop(arrivals)
            self.clock.advance_to(at)
            record = await self.dispatch(member)
            if self._awaits_redispatch(record):
                heapq.heappush(arrivals, (self._redispatch_at(record), next(sequence), member))

    def _awaits_redispatch(self, record: Phase2Dispatch) -> bool:
        """A provider-down member re-pends after each requeue until the cap blocks it."""
        return (
            record.task_id in self.cast.provider_down
            and record.report.outcome is WorkflowOutcome.REQUEUED
            and self.store.statuses()[record.task_id] != 'blocked'
        )

    def _redispatch_at(self, record: Phase2Dispatch) -> float:
        task_id = record.task_id
        dispatched = sum(1 for d in self.dispatches if d.task_id == task_id)
        if dispatched > self.config.transient_requeue_cap:
            raise AssertionError(
                f'task {task_id} is still {self.store.statuses()[task_id]!r} after {dispatched} '
                f'dispatches; the transient requeue cap ({self.config.transient_requeue_cap}) never blocked it'
            )
        if record.cooldown is None:
            raise AssertionError(f'task {task_id} requeued with no cooldown armed')
        return self.clock.now + record.cooldown.armed_secs

    async def dispatch(self, member: _Member) -> Phase2Dispatch:
        task_id = member.task_id
        calls_before = self.cli.calls_by_role(task_id)
        writes_before = len(self.store.writes()[task_id])
        verify_before = self.verify.calls[task_id]
        report = await dispatch(self.harness, member.assignment())
        calls_after = self.cli.calls_by_role(task_id)
        record = Phase2Dispatch(
            task_id=task_id,
            report=report,
            cli_calls=MappingProxyType({
                role: n - calls_before.get(role, 0)
                for role, n in calls_after.items() if n > calls_before.get(role, 0)
            }),
            verify_calls=self.verify.calls[task_id] - verify_before,
            status_writes=self.store.writes()[task_id][writes_before:],
            escalations=tuple(self.queue.get_by_task(task_id)),
            cooldown=self.scheduler.get_state_snapshot().requeue_cooldowns.get(task_id),
            transient_requeue_count=self.scheduler.transient_requeue_count(task_id),
            requeue_history=tuple(self.scheduler.requeue_history(task_id)),
            parked_live_count=self.scheduler.parked_live_count,
            paused=self.scheduler.is_paused,
        )
        self.dispatches.append(record)
        return record

    def ledger(self) -> Phase2Ledger:
        return Phase2Ledger(
            config=self.config,
            cast=self.cast,
            dispatches=tuple(self.dispatches),
            end_of_run=RunSnapshot(
                pending_escalations=tuple(self.queue.get_pending()),
                paused=self.scheduler.is_paused,
                parked_live_count=self.scheduler.parked_live_count,
            ),
            steward_factory_calls={tid: f.calls for tid, f in self.stewards.items()},
            status_writes=self.store.writes(),
            final_status=self.store.statuses(),
            escalations_by_task={tid: tuple(self.queue.get_by_task(tid)) for tid in self.cast.all_ids},
        )
