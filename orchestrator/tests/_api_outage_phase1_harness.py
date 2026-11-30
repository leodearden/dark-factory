"""One simulated hour of a provider 5xx outage, driven through the real dispatch stack.

``run_incident_burst`` dispatches a scripted cast through the ``_api_outage_sim``
substrate: the real harness, workflow, scheduler and escalation queue on one
simulated clock. Every member runs from a one-step initial plan, with its review
and verify phases stubbed passing, so only the execute loop's handling of each
injected agent result is under test.

Attribution relies on the substrate's fresh per-dispatch base: the zero-output
evidence a dispatch reads back is its own, though every kill writes the same
``iter1`` file.
"""

from __future__ import annotations

import heapq
import itertools
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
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
    healthy_implementer_result,
    incident_529_result,
    merged_done,
    one_step_plan,
    open_lane,
    package_default_config,
    reify_4429_wedge_result,
    sigkill_wedge_result,
    stub_recovery_probes,
)
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.scheduler_state import RequeueCooldown

from orchestrator.agents.invoke import AgentResult
from orchestrator.artifacts import ReviewAggregation
from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import WarmLaneReseedContaminated
from orchestrator.harness import TaskReport
from orchestrator.scheduler import RequeueRecord, TaskAssignment
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome
from orchestrator.workflow import build_workflow as real_build_workflow

__all__ = [
    'BURST_SIZE',
    'KILLS_PER_TASK',
    'SEED',
    'BurstCast',
    'BurstLedger',
    'DispatchRecord',
    'Phase',
    'PhaseSnapshot',
    'ZeroOutputEvidence',
    'run_incident_burst',
]

BURST_SIZE = 15
KILLS_PER_TASK = 5
SEED = 3320


class Phase(StrEnum):
    """The incident hour's three phases, in the order they run."""

    BURST = 'burst'
    WEDGE = 'wedge'
    RECOVERY = 'recovery'


_BURST_FIRST_ID = 9001
_GENUINE_ID = '9101'
_SIGKILL_WEDGE_ID = '9201'
_REIFY_WEDGE_ID = '9202'
_STAGGER_SECS = 20.0
_GENUINE_ARRIVAL_SECS = BURST_SIZE * _STAGGER_SECS / 2


@dataclass(frozen=True)
class ZeroOutputEvidence:
    """The fields of a dispatch's zero-output evidence file that the gate reads."""

    api_error_status: int | None
    output_tail: str

    @classmethod
    def read(cls, path: Path) -> ZeroOutputEvidence:
        data = json.loads(path.read_text())
        return cls(api_error_status=data['api_error_status'], output_tail=data['output_tail'])


@dataclass(frozen=True)
class DispatchRecord:
    """One dispatch's report, and what the operator read paths showed right after it."""

    task_id: str
    phase: Phase
    at: float
    report: TaskReport
    cli_calls: int
    evidence: tuple[ZeroOutputEvidence, ...]
    cooldown: RequeueCooldown | None
    transient_requeue_count: int
    requeue_history: tuple[RequeueRecord, ...]
    parked_live_count: int
    parked_window_churn_count: int
    paused: bool

    @property
    def non_transient_requeue_count(self) -> int:
        """History entries outside the transient bucket: genuine and history-only requeues alike.

        ``report.counts_against_requeue_cap`` tells the two apart for this dispatch's requeue.
        """
        return len(self.requeue_history) - self.transient_requeue_count


@dataclass(frozen=True)
class PhaseSnapshot:
    pending_escalations: tuple[Escalation, ...]
    paused: bool
    parked_live_count: int
    parked_window_churn_count: int


@dataclass(frozen=True)
class BurstCast:
    """Burst tasks take the 529 kills; the genuine control requeues once for a non-5xx
    reason; the two wedge controls hang with no status attached on every invocation."""

    burst: tuple[str, ...]
    genuine: str
    sigkill_wedge: str
    reify_wedge: str

    @property
    def wedges(self) -> tuple[str, ...]:
        return (self.sigkill_wedge, self.reify_wedge)

    @property
    def all_ids(self) -> tuple[str, ...]:
        return (*self.burst, self.genuine, *self.wedges)


@dataclass(frozen=True)
class BurstLedger:
    config: OrchestratorConfig
    cast: BurstCast
    dispatches: tuple[DispatchRecord, ...]
    after_burst: PhaseSnapshot
    after_wedges: PhaseSnapshot
    end_of_run: PhaseSnapshot
    status_writes: Mapping[str, tuple[str, ...]]
    final_status: Mapping[str, str]
    escalations_by_task: Mapping[str, tuple[Escalation, ...]]
    park_stop_trip_wired: bool

    def dispatches_of(self, task_id: str) -> tuple[DispatchRecord, ...]:
        return tuple(r for r in self.dispatches if r.task_id == task_id)

    def kills_of(self, task_id: str) -> tuple[DispatchRecord, ...]:
        """The task's burst-phase dispatches: for a burst task, its incident kills."""
        return tuple(r for r in self.dispatches_of(task_id) if r.phase is Phase.BURST)

    def burst_dispatches(self) -> tuple[DispatchRecord, ...]:
        return tuple(r for r in self.dispatches if r.phase is Phase.BURST)


async def run_incident_burst(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BurstLedger:
    """Requires conftest's ``code_default_config`` fixture."""
    simulation = _Simulation(tmp_path, monkeypatch)
    after_burst, recovery_arrivals = await simulation.run_burst()
    after_wedges = await simulation.run_wedges()
    end_of_run = await simulation.run_recovery(recovery_arrivals)
    return simulation.ledger(after_burst=after_burst, after_wedges=after_wedges, end_of_run=end_of_run)


_Arrival = tuple[float, int, str]
"""A scheduled dispatch: (arrival time, tie-break sequence, task id)."""

_IMPLEMENTER = 'implementer'


def _burst_script(_role: str, n: int) -> AgentResult:
    return incident_529_result() if n <= KILLS_PER_TASK else healthy_implementer_result()


def _always(make_result: Callable[[], AgentResult]) -> AgentScript:
    return lambda _role, _n: make_result()


class _WorkflowFactory:
    """``build_workflow`` for ``_run_slot``: the real workflow, its peripheral phases stubbed.

    A task in *contaminated_first_lane* fails its first lane setup the way a warm
    lane that fails post-reseed verification does: a counting ``WarmLaneRequeue``.
    """

    def __init__(
        self,
        dispatch_root: Path,
        cli: CliScript,
        monkeypatch: pytest.MonkeyPatch,
        *,
        contaminated_first_lane: frozenset[str],
    ) -> None:
        self._dispatch_root = dispatch_root
        self._cli = cli
        self._monkeypatch = monkeypatch
        self._contaminated_first_lane = contaminated_first_lane
        self._sequence = itertools.count(1)
        self._dispatches: Counter[str] = Counter()
        self._latest: dict[str, TaskWorkflow] = {}

    def latest(self, task_id: str) -> TaskWorkflow:
        return self._latest[task_id]

    def __call__(self, **kwargs) -> TaskWorkflow:
        assignment: TaskAssignment = kwargs['assignment']
        task_id = assignment.task_id
        wf = real_build_workflow(
            **{**kwargs, 'steward_factory': None, 'initial_plan': one_step_plan(task_id)},
        )
        lane = self._dispatch_root / f'{next(self._sequence):03d}-{task_id}' / 'lane'
        self._dispatches[task_id] += 1
        contaminated = task_id in self._contaminated_first_lane and self._dispatches[task_id] == 1
        self._monkeypatch.setattr(
            wf, '_setup_worktree_and_artifacts', self._setup(wf, lane, contaminated=contaminated),
        )
        stub_recovery_probes(wf, self._monkeypatch)
        self._monkeypatch.setattr(
            wf, '_verify_debugfix_loop', AsyncMock(return_value=WorkflowOutcome.DONE),
        )
        self._monkeypatch.setattr(wf, '_review', AsyncMock(return_value=ReviewAggregation(
            has_blocking_issues=False, blocking_issues=[], suggestions=[], reviews={},
        )))
        self._monkeypatch.setattr(wf, '_merge_and_finalise', merged_done(wf))
        self._latest[task_id] = wf
        return wf

    def _setup(self, wf: TaskWorkflow, lane: Path, *, contaminated: bool):
        async def setup_worktree_and_artifacts(branch_name: str) -> None:
            if contaminated:
                raise WarmLaneReseedContaminated(
                    f'lane for {branch_name} still carries a prior occupant\'s commits after reseed',
                )
            lane.mkdir(parents=True)
            open_lane(wf, lane, self._cli)

        return setup_worktree_and_artifacts


class _Simulation:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cast = BurstCast(
            burst=tuple(str(_BURST_FIRST_ID + i) for i in range(BURST_SIZE)),
            genuine=_GENUINE_ID,
            sigkill_wedge=_SIGKILL_WEDGE_ID,
            reify_wedge=_REIFY_WEDGE_ID,
        )
        self.clock = SimClock()
        self.store = OutageTaskStore(self.cast.all_ids)
        self.cli = CliScript({
            **dict.fromkeys(self.cast.burst, _burst_script),
            self.cast.genuine: _always(healthy_implementer_result),
            self.cast.sigkill_wedge: _always(sigkill_wedge_result),
            self.cast.reify_wedge: _always(reify_4429_wedge_result),
        })
        self.config = package_default_config(tmp_path)
        self.queue = EscalationQueue(tmp_path / 'escalations')
        self.harness = build_outage_harness(self.config, self.store, self.clock, self.queue, seed=SEED)
        self.scheduler = self.harness.scheduler
        self.factory = _WorkflowFactory(
            tmp_path / 'dispatches', self.cli, monkeypatch,
            contaminated_first_lane=frozenset({self.cast.genuine}),
        )
        monkeypatch.setattr('orchestrator.harness.build_workflow', self.factory)
        monkeypatch.setattr('orchestrator.workflow.invoke_with_cap_retry', self.cli)
        self._sequence = itertools.count()
        self.dispatches: list[DispatchRecord] = []

    async def run_burst(self) -> tuple[PhaseSnapshot, list[_Arrival]]:
        """Dispatch until every burst task has taken its kills; return each requeued
        task's pending re-dispatch for the recovery phase."""
        arrivals: list[_Arrival] = []
        for i, task_id in enumerate(self.cast.burst):
            first = i * _STAGGER_SECS + self.cli.next_duration_secs(task_id, _IMPLEMENTER)
            heapq.heappush(arrivals, (first, next(self._sequence), task_id))
        heapq.heappush(arrivals, (_GENUINE_ARRIVAL_SECS, next(self._sequence), self.cast.genuine))
        recovery_arrivals: list[_Arrival] = []
        while arrivals:
            at, _, task_id = heapq.heappop(arrivals)
            record = await self._dispatch(task_id, at, Phase.BURST)
            if record.report.outcome != WorkflowOutcome.REQUEUED:
                continue
            arrival = (self._redispatch_at(record), next(self._sequence), task_id)
            if self._kill_pending(record):
                heapq.heappush(arrivals, arrival)
            else:
                recovery_arrivals.append(arrival)
        return self._snapshot(), recovery_arrivals

    async def run_wedges(self) -> PhaseSnapshot:
        for task_id in self.cast.wedges:
            await self._dispatch(task_id, self.clock.now, Phase.WEDGE)
        return self._snapshot()

    async def run_recovery(self, arrivals: list[_Arrival]) -> PhaseSnapshot:
        """Each requeued task's healthy re-dispatch; none may run before the wedge controls'."""
        for at, _, task_id in sorted(arrivals):
            await self._dispatch(task_id, max(at, self.clock.now), Phase.RECOVERY)
        return self._snapshot()

    def _kill_pending(self, record: DispatchRecord) -> bool:
        return record.task_id in self.cast.burst and self.cli.calls(record.task_id) < KILLS_PER_TASK

    def _redispatch_at(self, record: DispatchRecord) -> float:
        if record.cooldown is None:
            raise AssertionError(f'task {record.task_id} requeued with no cooldown armed')
        return (
            record.at + record.cooldown.armed_secs
            + self.cli.next_duration_secs(record.task_id, _IMPLEMENTER)
        )

    async def _dispatch(self, task_id: str, at: float, phase: Phase) -> DispatchRecord:
        self.clock.advance_to(at)
        calls_before = self.cli.calls(task_id)
        report = await dispatch(
            self.harness, cast_assignment(task_id, description='incident-burst cast member'),
        )
        record = DispatchRecord(
            task_id=task_id,
            phase=phase,
            at=at,
            report=report,
            cli_calls=self.cli.calls(task_id) - calls_before,
            evidence=_evidence(self.factory.latest(task_id)),
            cooldown=self.scheduler.get_state_snapshot().requeue_cooldowns.get(task_id),
            transient_requeue_count=self.scheduler.transient_requeue_count(task_id),
            requeue_history=tuple(self.scheduler.requeue_history(task_id)),
            parked_live_count=self.scheduler.parked_live_count,
            parked_window_churn_count=self.scheduler.parked_window_churn_count,
            paused=self.scheduler.is_paused,
        )
        self.dispatches.append(record)
        return record

    def _snapshot(self) -> PhaseSnapshot:
        return PhaseSnapshot(
            pending_escalations=tuple(self.queue.get_pending()),
            paused=self.scheduler.is_paused,
            parked_live_count=self.scheduler.parked_live_count,
            parked_window_churn_count=self.scheduler.parked_window_churn_count,
        )

    def ledger(
        self, *, after_burst: PhaseSnapshot, after_wedges: PhaseSnapshot, end_of_run: PhaseSnapshot,
    ) -> BurstLedger:
        return BurstLedger(
            config=self.config,
            cast=self.cast,
            dispatches=tuple(self.dispatches),
            after_burst=after_burst,
            after_wedges=after_wedges,
            end_of_run=end_of_run,
            status_writes=self.store.writes(),
            final_status=self.store.statuses(),
            escalations_by_task={tid: tuple(self.queue.get_by_task(tid)) for tid in self.cast.all_ids},
            park_stop_trip_wired=self.scheduler.callbacks.on_park_stop_trip is not None,
        )


def _evidence(wf: TaskWorkflow) -> tuple[ZeroOutputEvidence, ...]:
    if wf.artifacts is None:
        return ()
    pattern = Path(wf.artifacts.zero_output_evidence_glob())
    return tuple(ZeroOutputEvidence.read(p) for p in sorted(pattern.parent.glob(pattern.name)))
