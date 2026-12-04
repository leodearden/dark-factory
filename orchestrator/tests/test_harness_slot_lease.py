"""Slots launched on a ``SlotLease`` built at dispatch.

Every slot runs on the lease it was launched with, which holds the slot's
permit and module locks and gives each back exactly once when the slot ends,
however it ends. These tests drive the real ``_run_slot`` over a real
``Scheduler`` and a real ``RunSlots`` pool, with ``build_workflow`` patched to
a gated stub.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from enum import Enum
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from _orch_helpers import HermeticMcpSession, wait_responsive
from _run_loop_board import fleet_dir_env, run_ready_callbacks, until
from _workflow_helpers import _build_harness

from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness, TaskReport
from orchestrator.run_slots import DispatchScope, RunSlots
from orchestrator.scheduler import Scheduler, TaskAssignment
from orchestrator.slot_lease import SlotLease
from orchestrator.workflow import TerminalReport, WorkflowOutcome, WorkflowState
from orchestrator.workflow_types import CancellationScope, WorkflowCancelled

HARD_CANCEL_POLLS = 2
FORCE_RELEASE_POLLS = 3
CLEANUP_GRACE = 10.0
_UNIT = 'orchestrator-slot-lease-test.service'


@pytest.fixture(autouse=True)
def _fleet_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fleet_dir_env(monkeypatch, tmp_path, _UNIT)


class _Exit(Enum):
    """How a slot ends."""

    DONE = 'done'
    REQUEUE = 'requeue'
    EXCEPTION = 'exception'
    SHUTDOWN = 'shutdown'
    FORCED_RELEASE = 'forced-release'


_EXITS = list(_Exit)


def _exit_id(exit_: _Exit) -> str:
    return exit_.value


class _GatedWorkflow:
    """Stands in for ``TaskWorkflow``: ``run()`` waits for its task's gate, then ends as *exit_* says."""

    def __init__(self, gate: asyncio.Event, exit_: _Exit) -> None:
        self._gate = gate
        self._exit = exit_
        self._steward = None
        self.artifacts = None
        self.metrics = MagicMock(
            total_cost_usd=0.0,
            total_duration_ms=0,
            agent_invocations=0,
            execute_iterations=0,
            verify_attempts=0,
            review_cycles=0,
        )

    async def run(self) -> TerminalReport:
        await self._gate.wait()
        if self._exit is _Exit.EXCEPTION:
            raise RuntimeError('the workflow failed')
        if self._exit is _Exit.REQUEUE:
            return TerminalReport(
                outcome=WorkflowOutcome.REQUEUED, reason='', phase=WorkflowState.PLAN, detail='', category=None,
            )
        return TerminalReport(
            outcome=WorkflowOutcome.DONE, reason='', phase=WorkflowState.DONE, detail='', category=None,
        )


async def _ignore_cancels_until(release: asyncio.Event) -> None:
    while not release.is_set():
        try:
            await release.wait()
        except asyncio.CancelledError:
            continue


class _WedgedWorkflow:
    """A real ``CancellationScope`` whose body ignores every cancel until *release*.

    A hard-cancel exit is surfaced as the slot's CancelledError.
    """

    def __init__(self, release: asyncio.Event) -> None:
        self._release = release
        self._steward = None

    async def run(self) -> None:
        scope = CancellationScope(
            asyncio.Event(), [('stop_claimant_heartbeat', self._cleanup)], cancel_grace_secs=CLEANUP_GRACE,
        )
        with contextlib.suppress(WorkflowCancelled):
            await scope.supervise(_ignore_cancels_until(self._release))
        raise asyncio.CancelledError()

    async def _cleanup(self, _kind: str | None) -> None:
        return None


def _assignment(tid: str) -> TaskAssignment:
    module = f'{tid}.py'
    task = {'id': tid, 'title': f'Task {tid}', 'status': 'pending', 'dependencies': []}
    return TaskAssignment(task_id=tid, task=task, modules=[module])


class _Rig:
    """A real harness slot path over a real scheduler and a one-permit ``RunSlots`` pool."""

    def __init__(self, harness: Harness, scheduler: Scheduler, slots: RunSlots) -> None:
        self.harness = harness
        self.scheduler = scheduler
        self.slots = slots
        self.reports: list[TaskReport] = []
        self.exits: dict[str, _Exit] = {}
        self.statuses: dict[str, str] = {}
        self.gates: dict[str, asyncio.Event] = {}
        self.wedge_releases: list[asyncio.Event] = []
        self.slot_of: dict[str, asyncio.Task] = {}

    def gate(self, tid: str) -> asyncio.Event:
        return self.gates.setdefault(tid, asyncio.Event())

    def build_workflow(self, *, assignment: TaskAssignment, **_kwargs: object) -> _GatedWorkflow | _WedgedWorkflow:
        tid = assignment.task_id
        exit_ = self.exits.get(tid, _Exit.DONE)
        if exit_ is _Exit.FORCED_RELEASE:
            release = asyncio.Event()
            self.wedge_releases.append(release)
            return _WedgedWorkflow(release)
        return _GatedWorkflow(self.gate(tid), exit_)

    async def get_statuses(self, *_args: object, **_kwargs: object) -> tuple[dict[str, str], None]:
        return dict(self.statuses), None

    def assignment(self, tid: str) -> TaskAssignment:
        """*tid*'s assignment, with its module locks taken as the scheduler's dispatch takes them."""
        assignment = _assignment(tid)
        assert self.scheduler.lock_table.try_acquire(tid, list(assignment.modules))
        return assignment

    async def holding_lease(self, tid: str) -> SlotLease:
        sem = await self.slots.claim(DispatchScope.ANY, {'id': tid})
        return SlotLease(tid, self.scheduler, sem)

    def launch(self, assignment: TaskAssignment, lease: SlotLease) -> asyncio.Task:
        slot = self.harness._launch_slot(assignment, lease, self.reports)
        self.slot_of[assignment.task_id] = slot
        return slot

    async def wait_active(self, tid: str) -> None:
        await until(lambda: self.harness.is_workflow_active(tid), f'slot {tid} registered')

    async def scan(self, polls: int) -> None:
        for _ in range(polls):
            await self.harness._scan_for_terminal_active_tasks()
            await asyncio.sleep(0)

    async def end(self, tid: str) -> None:
        """End *tid*'s slot the way ``exits[tid]`` says."""
        slot = self.slot_of[tid]
        exit_ = self.exits.get(tid, _Exit.DONE)
        if exit_ is _Exit.FORCED_RELEASE:
            self.statuses[tid] = 'done'
            await self.scan(HARD_CANCEL_POLLS + FORCE_RELEASE_POLLS)
            assert not slot.done(), f'slot {tid} must still be wedged: the watcher released it, not its finally'
        else:
            if exit_ is _Exit.SHUTDOWN:
                slot.cancel()
            else:
                self.gate(tid).set()
            await wait_responsive(asyncio.wait({slot}), label=f'slot {tid} ends')
        assert not self.harness.is_workflow_active(tid)

    async def exactly_one_permit_free(self) -> bool:
        if self.slots.free_scope() is not DispatchScope.ANY:
            return False
        probe = await self.slots.claim(DispatchScope.ANY, {'id': 'probe'})
        try:
            return self.slots.free_scope() is None
        finally:
            probe.release()

    async def retire(self) -> None:
        """Let every gate and wedge through and wait for the slots, so no task that ignores cancels outlives the test."""
        for gate in self.gates.values():
            gate.set()
        for release in self.wedge_releases:
            release.set()
        if self.slot_of:
            await wait_responsive(asyncio.wait(set(self.slot_of.values())), label='every slot ends')


@pytest_asyncio.fixture
async def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Rig]:
    config = OrchestratorConfig(
        project_root=tmp_path,
        max_concurrent_tasks=1,
        terminal_status_hard_cancel_polls=HARD_CANCEL_POLLS,
        terminal_status_force_release_polls=FORCE_RELEASE_POLLS,
        terminal_cleanup_cancel_grace_secs=CLEANUP_GRACE,
    )
    harness = _build_harness(config)
    scheduler = Scheduler(config, mcp_session=HermeticMcpSession())
    harness.scheduler = scheduler
    rig = _Rig(harness, scheduler, RunSlots(general=1, main_health_fix_reserve=0))
    monkeypatch.setattr(scheduler, 'get_statuses', rig.get_statuses)
    monkeypatch.setattr('orchestrator.harness.build_workflow', rig.build_workflow)
    try:
        yield rig
    finally:
        await rig.retire()


@pytest.mark.asyncio
class TestSlotOnALease:

    async def test_a_slot_cancelled_before_its_first_step_releases_its_lease(self, rig: _Rig) -> None:
        assignment = rig.assignment('P')
        slot = rig.launch(assignment, await rig.holding_lease('P'))
        slot.cancel()
        await asyncio.gather(slot, return_exceptions=True)

        assert slot.cancelled()
        assert await rig.exactly_one_permit_free()
        assert not rig.scheduler.lock_table.is_held('P')

    async def test_a_holding_lease_slot_that_ends_returns_its_permit_and_frees_its_locks(
        self, rig: _Rig,
    ) -> None:
        slot = rig.launch(rig.assignment('P'), await rig.holding_lease('P'))
        await rig.wait_active('P')
        assert rig.slots.free_scope() is None

        rig.gate('P').set()
        report = await wait_responsive(slot, label='slot P ends')

        assert report is not None and report.outcome is WorkflowOutcome.DONE
        assert await rig.exactly_one_permit_free()
        assert not rig.scheduler.lock_table.is_held('P')


@pytest.mark.asyncio
class TestSlotEndedSignal:

    @pytest.mark.parametrize('exit_', _EXITS, ids=_exit_id)
    async def test_a_waiter_on_the_lease_wakes_once_its_locks_are_free_and_its_permit_returned(
        self, rig: _Rig, exit_: _Exit,
    ) -> None:
        rig.exits['P'] = exit_
        p_lease = await rig.holding_lease('P')
        rig.launch(rig.assignment('P'), p_lease)
        await rig.wait_active('P')
        seen: list[tuple[bool, DispatchScope | None]] = []

        async def waiter() -> None:
            await p_lease.wait_released()
            seen.append((rig.scheduler.lock_table.is_held('P'), rig.slots.free_scope()))

        waiting = asyncio.create_task(waiter())
        try:
            await run_ready_callbacks()
            assert not waiting.done(), 'the signal fired while P still runs'

            await rig.end('P')
            await wait_responsive(waiting, label='the slot-ended waiter wakes')
        finally:
            waiting.cancel()

        assert seen == [(False, DispatchScope.ANY)]
        assert await rig.exactly_one_permit_free()

        await rig.retire()
        assert await rig.exactly_one_permit_free(), 'a force-released slot released its lease again when it ended'
