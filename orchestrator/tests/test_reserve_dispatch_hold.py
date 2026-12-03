"""The scheduler does not start a task the allowance reserve would refuse (task 10431).

plans/allowance-reserve-by-account-prd.md §6.4 and rows C3-C7, with the
2026-11-17 amendment for the pin rule. Every scene runs against a real
UsageGate built from a fixture accounts file (shared.testing_reserve), in
state B2: every account but the reserve capped, the clock protected.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _orch_helpers import HermeticMcpSession
from shared.testing_reserve import (
    DEFAULT_RESERVE_BLOCK,
    PROTECTED,
    RELEASE_AT,
    ReserveClock,
    cap_all_but_reserve,
    reserve_gate,
)

from orchestrator.config import OrchestratorConfig, PsiAdmissionConfig, StarvationWatchdogConfig
from orchestrator.eligibility_clock import EligibilityClockStore
from orchestrator.event_store import EventStore, EventType
from orchestrator.overrides import OverrideSource, OverrideStore
from orchestrator.reserve_dispatch_hold import ReserveHoldTick
from orchestrator.scheduler import Scheduler, SchedulerCallbacks
from orchestrator.starvation_state import StarvationStateStore

pytestmark = [pytest.mark.usefixtures('code_default_config'), pytest.mark.asyncio]

ADMITS_PINNED_BLOCK = {**DEFAULT_RESERVE_BLOCK, 'admit_tiers': {'default': ['pinned', 'critical', 'high']}}
STARVED_FOR = timedelta(days=4)


def _task(tid: str, priority: str) -> dict:
    return {
        'id': tid, 'title': f'Task {tid}', 'status': 'pending', 'dependencies': [],
        'metadata': {'files': [f'{tid}/src.py']}, 'priority': priority,
    }


@dataclass
class _Scene:
    """Five pending tasks, each on its own files, over a real gate and a real Scheduler.

    L is a low task; S a low task the starvation watchdog would auto-pin
    (eligible for days, refused its locks); W a low task with a watchdog pin;
    P a low task with an operator pin; H a high task.
    """

    scheduler: Scheduler
    clock: ReserveClock
    events: EventStore
    overrides: OverrideStore
    tasks: list[dict]
    root: str

    async def tick(self) -> str | None:
        """One tick; the task it starts is then in progress, as its workflow would make it."""
        assignment = await self.scheduler.acquire_next()
        if assignment is None:
            return None
        for task in self.tasks:
            if task['id'] == assignment.task_id:
                task['status'] = 'in-progress'
        return assignment.task_id

    async def drain(self) -> tuple[list[str], int]:
        """Tick until a tick starts nothing: the tasks started, and the number of ticks."""
        started: list[str] = []
        ticks = 0
        while True:
            ticks += 1
            tid = await self.tick()
            if tid is None:
                return started, ticks
            started.append(tid)

    def holds(self) -> list[dict]:
        return [event['data'] for event in self.events.fetch_events_by_type(EventType.dispatch_reserve_hold)]

    def watchdog_pinned(self) -> set[str]:
        return {
            tid for tid, row in self.overrides.get_pin_queue(self.root)
            if row.source is OverrideSource.STARVATION_WATCHDOG
        }


def _scene(tmp_path: Path, *, hold: bool) -> _Scene:
    """The scene in state B2; *hold* False hands the scheduler no reserve question (the control)."""
    now = datetime.now(UTC)
    accounts = tmp_path / 'accounts'
    accounts.mkdir(parents=True)
    clock = ReserveClock(PROTECTED)
    gate = reserve_gate(accounts, clock=clock, block=ADMITS_PINNED_BLOCK)
    cap_all_but_reserve(gate)
    config = OrchestratorConfig(
        project_root=tmp_path, max_per_module=1,
        psi_admission=PsiAdmissionConfig(enabled=False),
        starvation_watchdog=StarvationWatchdogConfig(skip_threshold=1),
    )
    root = str(config.project_root)
    clock_store = EligibilityClockStore(tmp_path / 'eligibility.db')
    clock_store.stamp(root, {'S': now - STARVED_FOR})
    StarvationStateStore(clock_store.db_path).increment_refusals(root, ['S'])
    overrides = OverrideStore(tmp_path / 'overrides.db')
    assert overrides.create_watchdog_pin(root, 'W', ttl_until=now + timedelta(days=30)) is not None
    overrides.set_override(root, 'P', pinned=True)
    events = EventStore(tmp_path / 'runs.db', 'run-1')
    tasks = [_task('L', 'low'), _task('S', 'low'), _task('W', 'low'), _task('P', 'low'), _task('H', 'high')]
    scheduler = Scheduler(
        config, events,
        mcp_session=HermeticMcpSession(),
        wall_time_source=lambda: now,
        override_store=overrides,
        state_snapshot_path=tmp_path / 'scheduler_state.json',
        eligibility_clock_store=clock_store,
        callbacks=SchedulerCallbacks(allowance_reserve_refusal=gate.reserve_refusal if hold else None),
    )
    scheduler.finish_startup()

    async def get_tasks(**_: object) -> list[dict]:
        return [dict(task) for task in tasks]

    async def get_statuses(ids: list[str] | None = None) -> tuple[dict[str, str], None]:
        return {t['id']: t['status'] for t in tasks if ids is None or t['id'] in ids}, None

    scheduler.get_tasks = AsyncMock(side_effect=get_tasks)
    scheduler.get_statuses = AsyncMock(side_effect=get_statuses)
    return _Scene(scheduler, clock, events, overrides, tasks, root)


class TestC3AndC4AtTheScheduler:
    async def test_c3_only_admitted_tasks_start_and_the_rest_are_counted(self, tmp_path: Path) -> None:
        control = _scene(tmp_path / 'control', hold=False)
        await control.tick()
        assert 'S' in control.watchdog_pinned()

        scene = _scene(tmp_path / 'held', hold=True)
        started, ticks = await scene.drain()

        assert set(started) == {'P', 'H'}
        assert 'S' not in scene.watchdog_pinned()
        expected = {
            'held': 3, 'tiers': {'low': 3}, 'task_ids': ['L', 'S', 'W'],
            'release_at': RELEASE_AT.isoformat(),
        }
        assert scene.holds() == [expected] * ticks
        last = scene.scheduler.last_tick_reserve_hold
        assert isinstance(last, ReserveHoldTick)
        assert [hold.task_id for hold in last.holds] == ['L', 'S', 'W']

    async def test_c4_at_release_the_held_tasks_start_at_once(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path, hold=True)
        await scene.drain()
        holds_before = len(scene.holds())

        scene.clock.now = RELEASE_AT + timedelta(minutes=1)
        started, _ticks = await scene.drain()

        assert set(started) == {'L', 'S', 'W'}
        assert len(scene.holds()) == holds_before
        assert scene.scheduler.last_tick_reserve_hold is None
