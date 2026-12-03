"""The scheduler does not start a task the allowance reserve would refuse (task 10431).

plans/allowance-reserve-by-account-prd.md §6.4 and rows C3-C7, with the
2026-11-17 amendment for the pin rule. Every scene runs against a real
UsageGate built from a fixture accounts file (shared.testing_reserve), in
state B2: every account but the reserve capped, the clock protected.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import DEFAULT, AsyncMock, MagicMock

import pytest
from _orch_helpers import HermeticMcpSession
from _run_loop_board import Board, build_board_harness, fleet_dir_env, plain, run_driven, until
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.account_reserve import ReserveRefusal, ReserveState, WorkClass, WorkKind
from shared.cost_store import CostStore
from shared.project_layout import runs_db
from shared.testing_reserve import (
    DEFAULT_RESERVE_BLOCK,
    PROTECTED,
    RELEASE_AT,
    ReserveClock,
    cap_all_but_reserve,
    reserve_gate,
)
from shared.usage_gate import UsageGate

from orchestrator import reserve_dispatch_hold
from orchestrator.config import OrchestratorConfig, PsiAdmissionConfig, StarvationWatchdogConfig
from orchestrator.eligibility_clock import EligibilityClockStore
from orchestrator.event_store import EventStore, EventType
from orchestrator.harness import Harness
from orchestrator.overrides import OverrideSource, OverrideStore
from orchestrator.reserve_dispatch_hold import (
    QUERY_WARNING_INTERVAL_SECS,
    QueryWarningThrottle,
    ReserveHoldTick,
    reserve_hold,
    reserve_refusal,
)
from orchestrator.run_slots import DispatchScope
from orchestrator.scheduler import Scheduler, SchedulerCallbacks, TaskAssignment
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

    async def test_a_held_task_whose_merge_landed_is_still_driven_to_done(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path, hold=True)
        consulted: list[str] = []

        async def landed_outbox(tid: str) -> bool:
            consulted.append(tid)
            if tid != 'L':
                return False
            for task in scene.tasks:
                if task['id'] == 'L':
                    task['status'] = 'done'
            return True

        scene.scheduler._landed_outbox_gate = landed_outbox
        started, _ticks = await scene.drain()

        assert 'L' in consulted
        assert set(started) == {'P', 'H'}
        assert {tuple(hold['task_ids']) for hold in scene.holds()} == {('S', 'W')}


class TestTheReserveQueryGuard:
    """reserve_refusal is the one guard that keeps the reserve question from raising into dispatch."""

    async def test_a_raising_query_refuses_nothing(self) -> None:
        def raising(work_class: WorkClass) -> ReserveRefusal | None:
            raise RuntimeError('reserve table unreadable')

        assert reserve_refusal(raising, _low_call('L')) is None
        assert reserve_hold(raising, _low_call('L')) is None

    async def test_an_answer_that_is_not_a_refusal_refuses_nothing(self) -> None:
        assert reserve_refusal(MagicMock(return_value='refused'), _low_call('L')) is None

    async def test_a_raising_query_warns_again_after_the_interval(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        now = [0.0]
        monkeypatch.setattr(
            reserve_dispatch_hold, 'query_warnings',
            QueryWarningThrottle(interval=QUERY_WARNING_INTERVAL_SECS, clock=lambda: now[0]),
        )
        caplog.set_level(logging.DEBUG, logger='orchestrator.reserve_dispatch_hold')

        def raising(work_class: WorkClass) -> ReserveRefusal | None:
            raise RuntimeError('reserve table unreadable')

        def records_of_a_call_at(reading: float) -> list[logging.LogRecord]:
            now[0] = reading
            caplog.clear()
            assert reserve_refusal(raising, _low_call('L')) is None
            return [record for record in caplog.records if record.name == 'orchestrator.reserve_dispatch_hold']

        def warnings(records: list[logging.LogRecord]) -> list[logging.LogRecord]:
            return [record for record in records if record.levelno >= logging.WARNING]

        first = records_of_a_call_at(1000.0)
        assert len(warnings(first)) == 1
        assert warnings(first)[0].exc_info

        second = records_of_a_call_at(1001.0)
        assert warnings(second) == []
        assert [record.levelno for record in second] == [logging.DEBUG]

        third = records_of_a_call_at(1000.0 + QUERY_WARNING_INTERVAL_SECS)
        assert len(warnings(third)) == 1
        assert warnings(third)[0].exc_info


@dataclass
class _Loop:
    """The real Harness.run loop over a real Scheduler, one general run slot, and a real gate."""

    h: Harness
    board: Board
    gate: UsageGate
    clock: ReserveClock

    def status_of(self, tid: str) -> list[str]:
        return [task['status'] for task in self.board.tasks if task['id'] == tid]

    def release(self) -> None:
        self.clock.now = RELEASE_AT + timedelta(minutes=1)

    async def drive_then_release(self, drive: Callable[[], Awaitable[None]]) -> None:
        """Run the loop while *drive* steers it; the reserve releases after, so held work drains."""

        async def steer() -> None:
            try:
                await drive()
            finally:
                self.release()

        await run_driven(self.h, self.board, steer)


def _loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *tasks: dict) -> _Loop:
    fleet_dir_env(monkeypatch, tmp_path, 'orchestrator-reserve-hold-test.service')
    h, board = build_board_harness(tmp_path, monkeypatch, general_slots=1, reserve=0, tasks=list(tasks))
    accounts = tmp_path / 'accounts'
    accounts.mkdir()
    clock = ReserveClock(PROTECTED)
    gate = reserve_gate(accounts, clock=clock)
    h.usage_gate = gate
    return _Loop(h, board, gate, clock)


class TestTheRunLoop:
    @pytest.mark.host
    async def test_c4b_a_loop_whose_every_task_is_held_does_not_drain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        cap_all_but_reserve(loop.gate)

        async def drive() -> None:
            await loop.board.settle()
            assert not loop.board.started('L')
            assert loop.board.drained_sweeps() == 0
            assert loop.board.restart_safe_waits > 0

            loop.release()
            await loop.board.until(lambda: loop.board.started('L'), 'L starts once the reserve releases')

        await loop.drive_then_release(drive)

        assert loop.board.started('L')

    @pytest.mark.host
    async def test_c5_a_task_picked_just_before_the_reserve_refuses_it_is_put_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        board = loop.board
        recorded = board.scheduler.acquire_next
        picked: list[str] = []

        async def cap_once_l_is_picked(scope: DispatchScope = DispatchScope.ANY) -> TaskAssignment | None:
            assignment = await recorded(scope)
            if assignment is not None and assignment.task_id == 'L' and not picked:
                picked.append('L')
                cap_all_but_reserve(loop.gate)
            return assignment

        monkeypatch.setattr(board.scheduler, 'acquire_next', cap_once_l_is_picked)

        async def drive() -> None:
            await board.until(lambda: bool(picked), 'the loop picks L')
            await board.settle()
            assert not board.started('L')
            assert loop.status_of('L') == ['pending']
            assert not board.holds_locks('L')

            epoch = board.file(plain('H', 'high'))
            await board.until(lambda: board.started('H'), 'H starts on the freed slot')
            await board.settle()
            assert [tick.picked for tick in board.ticks_since(epoch) if tick.picked] == ['H']
            assert not board.started('L')

            board.gates['H'].set()
            loop.release()
            await board.until(lambda: board.started('L'), 'L starts once the reserve releases')

        await loop.drive_then_release(drive)

    @pytest.mark.host
    async def test_a_gate_whose_reserve_query_raises_holds_nothing_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        cap_all_but_reserve(loop.gate)

        def raising(work_class: WorkClass) -> ReserveRefusal | None:
            raise RuntimeError('reserve table unreadable')

        monkeypatch.setattr(loop.gate, 'reserve_refusal', raising)

        async def drive() -> None:
            await loop.board.until(lambda: loop.board.started('L'), 'L starts though the gate cannot answer')

        await loop.drive_then_release(drive)


def _low_call(task_id: str) -> WorkClass:
    return WorkClass(kind=WorkKind.TASK, tier='low', task_id=task_id, role='implementer')


@contextlib.asynccontextmanager
async def _reserve_waiters(gate: UsageGate) -> AsyncIterator[Callable[[int], Awaitable[None]]]:
    """``add(n)`` starts one more low call on *gate* and waits until *n* calls wait on the reserve; all are cancelled on exit."""
    waiters: list[asyncio.Task] = []

    async def add(count: int) -> None:
        waiters.append(asyncio.create_task(gate.before_invoke(work_class=_low_call(str(count)))))
        await until(lambda: gate.reserve_waiters == count, f'{count} call(s) wait on the reserve')

    try:
        yield add
    finally:
        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)


def _slot_waits(h: Harness) -> list[dict]:
    assert h.event_store is not None
    return [event['data'] | {'task_id': event['task_id']}
            for event in h.event_store.fetch_events_by_type(EventType.reserve_slot_wait)]


class TestTheSlotWait:
    """Row C6: a run slot held while its task's calls wait on the reserve is recorded, and escalated once."""

    @pytest.mark.host
    async def test_c6_a_long_wait_is_recorded_per_wait_and_escalated_once_per_window(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        board, gate, h = loop.board, loop.gate, loop.h
        h.slot_wait_clock = loop.clock
        queue = EscalationQueue(tmp_path / 'escalations')
        h._escalation_queue = queue
        project = h.config.fused_memory.project_id

        def pending_l2s() -> list[Escalation]:
            return [
                esc for esc in queue.get_pending()
                if esc.level == 2 and esc.agent_role == 'orchestrator-reserve-slot-wait'
            ]

        def slot_waits() -> list[dict]:
            return _slot_waits(h)

        async def drive() -> None:
            async with _reserve_waiters(gate) as add_waiter:
                await board.until(lambda: board.started('L'), 'L starts while every account is open')
                cap_all_but_reserve(gate)
                await add_waiter(1)
                board.file(plain('H', 'high'))
                await board.settle()
                loop.clock.advance(timedelta(hours=2, minutes=1))
                await board.settle()

                [escalation] = pending_l2s()
                assert project in escalation.root_cause
                assert RELEASE_AT.isoformat() in escalation.root_cause
                assert slot_waits() == []

                board.gates['L'].set()
                await board.until(lambda: board.started('H'), 'H starts once L ends')
                [first] = slot_waits()
                assert first['waited_secs'] >= 7260
                assert (first['reserve_waiters'], first['slots']) == (1, 1)
                assert (first['task_id'], first['tier'], first['outcome']) == ('H', 'high', 'started')

                await add_waiter(2)
                board.file(plain('H2', 'high'))
                await board.settle()
                loop.clock.advance(timedelta(hours=2, minutes=1))
                await board.settle()
                assert [esc.id for esc in pending_l2s()] == [escalation.id]

                board.gates['H'].set()
                await board.until(lambda: board.started('H2'), 'H2 starts once H ends')
                second = slot_waits()[1]
                assert (second['task_id'], second['reserve_waiters'], second['outcome']) == ('H2', 2, 'started')

        await loop.drive_then_release(drive)

    @pytest.mark.host
    async def test_a_wait_ended_by_a_tick_that_picks_nothing_is_recorded_as_nothing_picked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        board, gate, h = loop.board, loop.gate, loop.h
        h.slot_wait_clock = loop.clock

        async def drive() -> None:
            async with _reserve_waiters(gate) as add_waiter:
                await board.until(lambda: board.started('L'), 'L starts while every account is open')
                cap_all_but_reserve(gate)
                await add_waiter(1)
                board.file(plain('M', 'low'))
                loop.clock.advance(timedelta(minutes=2))
                await board.settle()

                board.gates['L'].set()
                await board.until(lambda: 'L' not in board.live, 'L ends')
                await board.settle()

                assert not board.started('M')
                assert _slot_waits(h) == [{
                    'waited_secs': 120, 'reserve_waiters': 1, 'slots': 1,
                    'tier': None, 'outcome': 'nothing_picked', 'task_id': None,
                }]

        await loop.drive_then_release(drive)

    @pytest.mark.host
    async def test_a_wait_ended_by_a_put_back_is_recorded_as_put_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        board, gate, h = loop.board, loop.gate, loop.h
        wait_clock = ReserveClock(PROTECTED)
        h.slot_wait_clock = wait_clock
        recorded = board.scheduler.acquire_next
        admit_next_tick = False

        async def admit_during_one_tick(scope: DispatchScope = DispatchScope.ANY) -> TaskAssignment | None:
            nonlocal admit_next_tick
            if not (admit_next_tick and scope is DispatchScope.ANY):
                return await recorded(scope)
            admit_next_tick = False
            loop.clock.now = RELEASE_AT + timedelta(minutes=1)
            try:
                return await recorded(scope)
            finally:
                loop.clock.now = PROTECTED

        monkeypatch.setattr(board.scheduler, 'acquire_next', admit_during_one_tick)

        async def drive() -> None:
            nonlocal admit_next_tick
            async with _reserve_waiters(gate) as add_waiter:
                await board.until(lambda: board.started('L'), 'L starts while every account is open')
                cap_all_but_reserve(gate)
                await add_waiter(1)
                board.file(plain('M', 'low'))
                wait_clock.advance(timedelta(minutes=2))
                await board.settle()

                admit_next_tick = True
                board.gates['L'].set()
                await board.until(lambda: any(tick.picked == 'M' for tick in board.ticks), 'the loop picks M')
                await board.settle()

                assert not board.started('M')
                assert not board.holds_locks('M')
                assert _slot_waits(h) == [{
                    'waited_secs': 120, 'reserve_waiters': 1, 'slots': 1,
                    'tier': 'low', 'outcome': 'put_back', 'task_id': 'M',
                }]

        await loop.drive_then_release(drive)

    @pytest.mark.host
    async def test_a_wait_whose_event_cannot_be_recorded_does_not_stop_the_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loop = _loop(tmp_path, monkeypatch, plain('L', 'low'))
        board, gate, h = loop.board, loop.gate, loop.h
        h.slot_wait_clock = loop.clock

        async def drive() -> None:
            async with _reserve_waiters(gate) as add_waiter:
                await board.until(lambda: board.started('L'), 'L starts while every account is open')
                events = h.event_store
                assert events is not None

                def refuse_slot_waits(event_type: EventType, **_: object) -> object:
                    if event_type is EventType.reserve_slot_wait:
                        raise OSError('disk full')
                    return DEFAULT

                monkeypatch.setattr(events, 'emit', MagicMock(wraps=events.emit, side_effect=refuse_slot_waits))
                cap_all_but_reserve(gate)
                await add_waiter(1)
                board.file(plain('H', 'high'))
                loop.clock.advance(timedelta(minutes=2))
                await board.settle()

                board.gates['L'].set()
                await board.until(lambda: board.started('H'), 'H starts once L ends')
                assert _slot_waits(h) == []

        await loop.drive_then_release(drive)


UNKNOWN_TIER_BLOCK = {**DEFAULT_RESERVE_BLOCK, 'admit_tiers': {'default': ['critical', 'urgent']}}
_ANY_TIME = ('2000-01-01T00:00:00+00:00', '2100-01-01T00:00:00+00:00')


class TestTierNamesAtStartUp:
    """Row C7: a reserve admitting a tier the orchestrator does not know is inert, and escalated once."""

    def _process(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block: dict[str, object],
    ) -> tuple[Harness, UsageGate]:
        """A process about to start: a board harness with no tasks, and its gate."""
        fleet_dir_env(monkeypatch, tmp_path, 'orchestrator-reserve-tiers-test.service')
        h, _board = build_board_harness(tmp_path, monkeypatch, general_slots=1, reserve=0, tasks=[])
        accounts = tmp_path / 'accounts'
        accounts.mkdir(exist_ok=True)
        gate = reserve_gate(accounts, clock=ReserveClock(PROTECTED), block=block)
        h.usage_gate = gate
        h._escalation_queue = EscalationQueue(tmp_path / 'escalations')
        return h, gate

    async def _start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block: dict[str, object],
    ) -> UsageGate:
        """One process start, run until idle; its gate."""
        h, gate = self._process(tmp_path, monkeypatch, block)
        await h.run(until_idle=True)
        return gate

    def _tier_l2s(self, tmp_path: Path) -> list[Escalation]:
        return [
            esc for esc in EscalationQueue(tmp_path / 'escalations').get_pending()
            if esc.level == 2 and esc.agent_role == 'orchestrator-reserve-tier-guard'
        ]

    async def _config_rows(self, tmp_path: Path) -> list[dict]:
        store = CostStore(runs_db(tmp_path))
        await store.open()
        try:
            rows = await store.account_events_in_window(*_ANY_TIME, event_type='reserve_config')
        finally:
            await store.close()
        return [json.loads(row['details']) for row in rows]

    @pytest.mark.host
    async def test_c7_an_unknown_tier_makes_the_reserve_inert_and_files_one_escalation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for start in (1, 2):
            gate = await self._start(tmp_path, monkeypatch, UNKNOWN_TIER_BLOCK)

            assert gate.reserve_state is ReserveState.INVALID
            rows = await self._config_rows(tmp_path)
            assert len(rows) == start
            assert rows[-1]['state'] == 'invalid'
            assert 'urgent' in rows[-1]['reason']

        [escalation] = self._tier_l2s(tmp_path)
        assert 'urgent' in escalation.detail

    @pytest.mark.host
    async def test_a_valid_block_leaves_the_reserve_active_and_heals_the_escalation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        await self._start(tmp_path, monkeypatch, UNKNOWN_TIER_BLOCK)
        assert len(self._tier_l2s(tmp_path)) == 1

        gate = await self._start(tmp_path, monkeypatch, ADMITS_PINNED_BLOCK)

        assert gate.reserve_state is ReserveState.ACTIVE
        assert (await self._config_rows(tmp_path))[-1]['state'] == 'active'
        assert self._tier_l2s(tmp_path) == []

    @pytest.mark.host
    async def test_a_tier_check_that_raises_leaves_the_reserve_alone_and_the_process_starts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        h, gate = self._process(tmp_path, monkeypatch, UNKNOWN_TIER_BLOCK)

        def raising(problem: Callable[..., str | None]) -> str | None:
            raise RuntimeError('tier vocabulary unavailable')

        monkeypatch.setattr(gate, 'invalidate_reserve_if', raising)
        await h.run(until_idle=True)

        assert gate.reserve_state is ReserveState.ACTIVE
        assert (await self._config_rows(tmp_path))[-1]['state'] == 'active'
        assert self._tier_l2s(tmp_path) == []
