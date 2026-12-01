"""The starvation watchdog through the real Scheduler (tasks 1880, 3821).

Observed only at behaviour seams: ``starvation_detected`` events in the event
store, the warn/resolve callbacks, and the override store.  Both clocks are
injected: the WALL clock drives the durable eligibility age, the monotonic
clock drives cooldowns.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _orch_helpers import HermeticMcpSession
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.psi import PsiSample

from orchestrator.config import (
    OrchestratorConfig,
    PsiAdmissionConfig,
    StarvationWatchdogConfig,
    apply_reload,
)
from orchestrator.eligibility_clock import EligibilityClockStore
from orchestrator.event_store import EventStore
from orchestrator.overrides import OverrideSource, OverrideStore
from orchestrator.scheduler import Scheduler, SchedulerCallbacks, TaskAssignment
from orchestrator.starvation_state import StarvationStateStore, WatchdogPin, WatchdogState
from orchestrator.starvation_watchdog import AUTO_PIN_CAP_SENTINEL, STARVATION_WATCHDOG_ROLE

T0 = datetime(2026, 10, 1, tzinfo=UTC)
FLOOR = 259200.0
_IDLE_PSI = PsiSample(cpu_some10=0.0, mem_some10=0.0, mem_full10=0.0, io_some10=0.0, read_ok=True)
_SATURATED_PSI = PsiSample(cpu_some10=99.0, mem_some10=0.0, mem_full10=0.0, io_some10=0.0, read_ok=True)

pytestmark = pytest.mark.usefixtures('forbid_live_mcp')


def _task(tid: str, priority: str, *files: str, **metadata: Any) -> dict:
    return {
        'id': tid, 'title': f'task {tid}', 'status': 'pending', 'priority': priority,
        'dependencies': [], 'metadata': {'files': list(files), **metadata},
    }


def _seed() -> dict:
    """Dispatches first and then holds the hot modules for the rest of the scene."""
    return _task('0', 'critical', 'hot/a.py', 'hot/b.py')


@dataclass
class _Rig:
    scheduler: Scheduler
    tasks: list[dict]
    wall: list[datetime]
    mono: list[float]
    warn: AsyncMock
    resolve: AsyncMock
    events_db: Path
    overrides: OverrideStore
    live_status: dict[str, str]
    status_faults: list[Exception]
    # Seconds both clocks advance after each task read: the phases that delay the watchdog.
    read_lag: list[float]
    live_holders: set[str] = field(default_factory=set)
    _low_seq: list[int] = field(default_factory=lambda: [1000])

    def advance(self, secs: float) -> None:
        self.wall[0] += timedelta(seconds=secs)
        self.mono[0] += secs

    def set_tasks(self, tasks: list[dict]) -> None:
        self.tasks[:] = tasks

    def slow_ticks_past_the_claimant_ttl(self) -> None:
        """From now on the watchdog runs a claimant TTL and a second after each task read."""
        self.read_lag[0] = self.scheduler.config.claimant_liveness_ttl_secs + 1

    def fresh_low(self, **metadata: Any) -> dict:
        self._low_seq[0] += 1
        n = self._low_seq[0]
        return _task(str(n), 'low', f'free/{n}.py', **metadata)

    def _heartbeat(self) -> None:
        """Each running live holder's workflow stamps its claimant heartbeat, as every tick."""
        for task in self.tasks:
            tid = str(task['id'])
            if tid in self.live_holders and task['status'] == 'in-progress':
                task['claimant_run_id'] = f'run-{tid}'
                task['heartbeat_at'] = self.wall[0].isoformat()

    async def tick(self, *, claim: bool = True) -> TaskAssignment | None:
        """One scheduler tick; *claim* False leaves a dispatched task pending and unclaimed."""
        self._heartbeat()
        assignment = await self.scheduler.acquire_next()
        if assignment is not None and claim:
            self.claim(assignment.task_id)
        return assignment

    def claim(self, task_id: str) -> None:
        """The dispatched workflow's in-progress claim; only a live holder then heartbeats."""
        self.set_status(task_id, 'in-progress')

    async def tick_id(self) -> str | None:
        assignment = await self.tick()
        return None if assignment is None else assignment.task_id

    async def tick_with_low_winner(self) -> None:
        """One scan in which a fresh low-priority task dispatches below everything else."""
        low = self.fresh_low()
        self.tasks.append(low)
        assert await self.tick_id() == low['id']

    def detected(self, task_id: str | None = None) -> list[dict]:
        conn = sqlite3.connect(str(self.events_db))
        try:
            rows = conn.execute(
                "SELECT task_id, data FROM events WHERE event_type='starvation_detected' "
                'ORDER BY id'
            ).fetchall()
        finally:
            conn.close()
        payloads = [{'task_id': tid, **json.loads(data)} for tid, data in rows]
        if task_id is None:
            return payloads
        return [p for p in payloads if p['task_id'] == task_id]

    def warned_ids(self) -> list[str]:
        return [str(c.args[0]) for c in self.warn.call_args_list]

    @property
    def root(self) -> str:
        return str(self.scheduler.config.project_root)

    def override_rows(self) -> dict:
        return self.overrides.get_overrides(self.root)

    def watchdog_pins(self) -> list[str]:
        return [
            tid for tid, row in self.overrides.get_pin_queue(self.root)
            if row.source is OverrideSource.STARVATION_WATCHDOG
        ]

    def set_status(self, task_id: str, status: str) -> None:
        for task in self.tasks:
            if str(task['id']) == task_id:
                task['status'] = status


def _rig(
    tmp_path: Path,
    *,
    skip_threshold: int = 3,
    idle_secs: float = FLOOR,
    idle_only_secs: float = FLOOR,
    enabled: bool = True,
    psi: PsiAdmissionConfig | None = None,
    tasks: list[dict] | None = None,
    wall: list[datetime] | None = None,
    **watchdog: Any,
) -> _Rig:
    config = OrchestratorConfig(
        project_root=tmp_path,
        max_per_module=1,
        starvation_watchdog=StarvationWatchdogConfig(
            enabled=enabled, skip_threshold=skip_threshold,
            idle_secs=idle_secs, idle_only_secs=idle_only_secs, **watchdog,
        ),
        psi_admission=psi if psi is not None else PsiAdmissionConfig(),
    )
    # Fairness parks would turn a top-skipped task into a parked one; these
    # scenes exercise the count gates, so parks stay out of the way.
    config.fairness.skip_threshold = 9999
    wall = wall if wall is not None else [T0]
    mono = [0.0]
    read_lag = [0.0]
    warn, resolve = AsyncMock(), AsyncMock()
    task_list: list[dict] = tasks if tasks is not None else []
    events_db = tmp_path / 'runs.db'
    overrides = OverrideStore(tmp_path / 'scheduler_overrides.db')
    scheduler = Scheduler(
        config,
        event_store=EventStore(events_db, run_id='run-starvation'),
        callbacks=SchedulerCallbacks(on_starvation_warn=warn, on_starvation_resolve=resolve),
        time_source=lambda: mono[0],
        wall_time_source=lambda: wall[0],
        override_store=overrides,
        eligibility_clock_store=EligibilityClockStore(tmp_path / 'scheduler_eligibility.db'),
        mcp_session=HermeticMcpSession(),
    )
    scheduler._read_psi_sample = lambda: _IDLE_PSI

    async def get_tasks(*, statuses: Any = None, **_: Any) -> list[dict]:
        wanted = None if statuses is None else set(statuses)
        snapshot = [dict(t) for t in task_list if wanted is None or t['status'] in wanted]
        wall[0] += timedelta(seconds=read_lag[0])
        mono[0] += read_lag[0]
        return snapshot

    live_status: dict[str, str] = {}
    status_faults: list[Exception] = []

    async def get_statuses(
        ids: list[str] | None = None,
    ) -> tuple[dict[str, str], Exception | None]:
        """The task list's statuses, with ``live_status`` overlaid; a queued fault fails one read."""
        if status_faults:
            return {}, status_faults.pop(0)
        statuses = {
            str(t['id']): t['status'] for t in task_list if ids is None or str(t['id']) in ids
        }
        statuses.update({tid: st for tid, st in live_status.items() if tid in statuses})
        return statuses, None

    scheduler.get_tasks = AsyncMock(side_effect=get_tasks)
    scheduler.get_statuses = AsyncMock(side_effect=get_statuses)
    scheduler.finish_startup()
    return _Rig(
        scheduler, task_list, wall, mono, warn, resolve, events_db, overrides,
        live_status, status_faults, read_lag,
    )


async def _contended(rig: _Rig, *extra: dict) -> None:
    """Seed dispatches and holds hot/; TOP (high) and S (medium) both want hot/."""
    rig.set_tasks([
        _seed(), _task('1', 'high', 'hot/a.py'), _task('2', 'medium', 'hot/b.py'), *extra,
    ])
    assert await rig.tick_id() == '0'


# ---------------------------------------------------------------------------
# The retuned predicate (task 3821)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deep_backlog_never_fires_on_age_alone(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    backlog = [_task(str(100 + i), 'low', f'free/l{i}.py') for i in range(300)]
    backlog += [_task(str(1000 + i), 'medium', f'free/m{i}.py') for i in range(200)]
    rig.set_tasks(backlog)

    await rig.tick()
    rig.advance(10 * 86400)
    for _ in range(5):
        assert await rig.tick() is not None

    assert rig.detected() == []
    rig.warn.assert_not_called()


@pytest.mark.asyncio
async def test_lock_refused_fires_for_a_task_passed_by_lower_ranked_dispatches(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    await _contended(rig)
    rig.advance(FLOOR)

    for _ in range(3):
        await rig.tick_with_low_winner()
    assert rig.detected('2') == []
    await rig.tick_with_low_winner()

    [event] = rig.detected('2')
    assert event['gate'] == 'lock_refused'
    assert event['lock_refusals'] >= 3
    assert event['eligible_age_secs'] >= FLOOR
    assert {'module': 'hot/b.py', 'owner': '0', 'kind': 'held'} in event['blockers']
    assert [e['task_id'] for e in rig.detected() if e['gate'] == 'lock_refused'] == ['2']
    assert rig.warned_ids().count('2') == 1


@pytest.mark.asyncio
async def test_no_winner_and_psi_deferred_scans_count_no_refusals(tmp_path: Path) -> None:
    rig = _rig(tmp_path, psi=PsiAdmissionConfig(cpu_some_avg10=85.0, min_inflight_floor=1))
    await _contended(rig)
    rig.advance(FLOOR)

    for _ in range(2):
        await rig.tick_with_low_winner()
    for _ in range(3):
        assert await rig.tick() is None
    rig.scheduler._read_psi_sample = lambda: _SATURATED_PSI
    for _ in range(3):
        gate_task = rig.fresh_low(task_kind='deterministic')
        rig.tasks.append(gate_task)
        assert await rig.tick_id() == gate_task['id']
    rig.scheduler._read_psi_sample = lambda: _IDLE_PSI
    await rig.tick()
    assert rig.detected('2') == []

    await rig.tick_with_low_winner()
    await rig.tick()

    [event] = rig.detected('2')
    assert event['gate'] == 'lock_refused'
    assert event['lock_refusals'] == 3


@pytest.mark.asyncio
async def test_restart_keeps_the_eligibility_age_and_forms_no_cohort(tmp_path: Path) -> None:
    wall = [T0]
    tasks: list[dict] = []
    first = _rig(tmp_path, tasks=tasks, wall=wall)
    await _contended(first, _task('9000', 'low', 'free/backlog.py'))

    wall[0] = T0 + timedelta(seconds=FLOOR)
    for task in tasks:
        task['status'] = 'pending'
    second = _rig(tmp_path, tasks=tasks, wall=wall)
    assert await second.tick_id() == '0'
    for _ in range(4):
        await second.tick_with_low_winner()

    [event] = second.detected('2')
    assert event['gate'] == 'lock_refused'
    assert event['eligible_age_secs'] >= FLOOR
    assert second.detected('9000') == []


@pytest.mark.asyncio
async def test_a_candidacy_gap_does_not_reset_the_eligibility_age(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    rig.set_tasks([_seed(), _task('2', 'medium', 'hot/b.py')])
    assert await rig.tick_id() == '0'
    for _ in range(3):
        assert await rig.tick() is None

    rig.scheduler.release('2', requeued=True)
    rig.wall[0] = T0 + timedelta(seconds=FLOOR / 2)
    await rig.tick()
    rig.mono[0] += rig.scheduler.config.requeue_cooldown_secs + 1
    rig.wall[0] = T0 + timedelta(seconds=FLOOR)
    await rig.tick()

    [event] = rig.detected('2')
    assert event['gate'] == 'dual'
    assert event['eligible_age_secs'] == FLOOR


@pytest.mark.asyncio
@pytest.mark.parametrize('restart', [False, True], ids=['same-process', 'across-restart'])
@pytest.mark.parametrize('status', ['cancelled', 'blocked'])
async def test_leaving_pending_restarts_the_eligibility_age(
    tmp_path: Path, status: str, restart: bool,
) -> None:
    wall = [T0]
    tasks: list[dict] = []
    rig = _rig(tmp_path, tasks=tasks, wall=wall)
    await _top_skipped(rig, 1)
    rig.set_status('2', status)
    await rig.tick()

    wall[0] = T0 + timedelta(seconds=FLOOR)
    rig.set_status('2', 'pending')
    if restart:
        rig.set_status('0', 'pending')
        rig = _rig(tmp_path, tasks=tasks, wall=wall)
        assert await rig.tick_id() == '0'
    for _ in range(3):
        assert await rig.tick() is None
    assert rig.detected() == []

    wall[0] = T0 + timedelta(seconds=2 * FLOOR)
    await rig.tick()

    [event] = rig.detected('2')
    assert event['eligible_age_secs'] == FLOOR


PARK_FLOOR = 14400.0


async def _parked_behind_holder(rig: _Rig) -> None:
    """H dispatches holding park/m2.py; P then parks over park/m1.py and park/m2.py."""
    rig.set_tasks([_task('H', 'critical', 'park/m2.py')])
    assert await rig.tick_id() == 'H'
    rig.tasks.append(_task('P', 'medium', 'park/m1.py', 'park/m2.py'))


@pytest.mark.asyncio
async def test_park_blocked_fires_naming_the_live_holder(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _parked_behind_holder(rig)
    rig.scheduler.lock_table.install_parks('P', ['park/m1.py', 'park/m2.py'], 'medium')
    rig.advance(PARK_FLOOR)

    for _ in range(3):
        assert await rig.tick() is None

    [event] = rig.detected('P')
    assert event['gate'] == 'park_blocked'
    assert event['blocking_holder'] == 'H'
    assert event['blocking_module'] == 'park/m2.py'
    assert event['park_age_secs'] >= PARK_FLOOR
    assert event['auto_pinned'] is False
    assert event['disposition'] == 'escalated_l1'
    assert 'P' not in rig.override_rows()
    rig.warn.assert_called_once()
    assert rig.warn.call_args.args[0] == 'P'
    assert rig.warn.call_args.kwargs['level'] == 1


@pytest.mark.asyncio
async def test_a_young_park_suppresses_every_gate_even_when_dual_is_satisfied(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    await _parked_behind_holder(rig)
    for _ in range(4):
        assert await rig.tick() is None
    rig.advance(FLOOR)
    rig.scheduler.lock_table.install_parks('P', ['park/m1.py', 'park/m2.py'], 'medium')
    rig.advance(PARK_FLOOR - 60)

    await rig.tick()

    assert rig.detected() == []
    rig.warn.assert_not_called()


# ---------------------------------------------------------------------------
# Bounded, owned auto-pin (task 3821)
# ---------------------------------------------------------------------------


async def _refused_while_lows_dispatch(rig: _Rig, *extra: dict) -> None:
    """S ('2') is refused hot/b.py in three scans that a lower-ranked low task wins.

    A young high task ('1') stays the top candidate, so S accrues lock
    refusals but no top-skips.  The next tick's watchdog pass fires S on
    gate 'lock_refused'.
    """
    rig.set_tasks([_seed(), _task('2', 'medium', 'hot/b.py'), *extra])
    assert await rig.tick_id() == '0'
    rig.advance(FLOOR)
    rig.tasks.append(_task('1', 'high', 'hot/a.py'))
    for _ in range(3):
        await rig.tick_with_low_winner()
    assert rig.detected() == []


@pytest.mark.asyncio
async def test_a_fire_pins_the_task_after_the_operator_pins(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    for tid in ('B1', 'B2'):
        rig.overrides.set_override(rig.root, tid, pinned=True)
    blocked = [_task(tid, 'medium', f'free/{tid}.py') for tid in ('B1', 'B2')]
    for task in blocked:
        task['status'] = 'blocked'
    await _refused_while_lows_dispatch(rig, *blocked)

    await rig.tick_with_low_winner()

    queue = rig.overrides.get_pin_queue(rig.root)
    assert [(tid, row.pin_order, row.source) for tid, row in queue] == [
        ('B1', 1, OverrideSource.OPERATOR),
        ('B2', 2, OverrideSource.OPERATOR),
        ('2', 3, OverrideSource.STARVATION_WATCHDOG),
    ]
    ttl = rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs
    assert queue[2][1].ttl_until == rig.wall[0] + timedelta(seconds=ttl)
    [event] = rig.detected('2')
    assert event['gate'] == 'lock_refused'
    assert event['auto_pinned'] is True
    assert event['pin_order'] == 3
    assert event['source'] == 'starvation_watchdog'
    assert event['disposition'] == 'auto_pinned'
    assert rig.warned_ids() == ['2']
    assert rig.warn.call_args.kwargs['level'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'override', [{'pinned': True}, {'boost_tier': 'high'}], ids=['pinned', 'boost-only'],
)
async def test_an_operator_row_is_never_touched(tmp_path: Path, override: dict) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    rig.overrides.set_override(rig.root, '2', **override)
    before = rig.override_rows()['2']

    await rig.tick_with_low_winner()

    assert rig.override_rows()['2'] == before
    [event] = rig.detected('2')
    assert event['auto_pinned'] is False
    assert event['disposition'] == 'operator_override'
    assert event['source'] == 'operator'
    assert rig.warned_ids() == ['2']


_COHORT_SCANS = 4
CAP_OF_TWO: dict[str, Any] = {'auto_pin_max_concurrent': 2, 'auto_pin_ttl_secs': 10 * FLOOR}


async def _three_starve_behind_a_cap_of_two(rig: _Rig, *extra: dict) -> EscalationQueue:
    """S1 and S2 starve first and take both watchdog pins; the cap turns S3 away.

    S3 depends on the seed for the first minute, so it becomes a candidate
    later than S1 and S2 while staying pending (and keeping its refusals).
    The young high '1' is the top candidate, so S1-S3 accrue refusals but no
    top-skips; it waits on S3's module, so its own later firing is no news.
    """
    queue = EscalationQueue(rig.scheduler.config.project_root / 'esc')
    rig.scheduler.escalation_queue = queue
    seed = _task('0', 'critical', 'hot/a.py', 'hot/b.py', 'hot/c.py', 'hot/d.py', 'hot/e.py')
    s3 = _task('S3', 'medium', 'hot/d.py')
    s3['dependencies'] = ['0']
    rig.set_tasks([
        seed, _task('S1', 'medium', 'hot/b.py'), _task('S2', 'medium', 'hot/c.py'), s3,
    ])
    assert await rig.tick_id() == '0'
    rig.advance(60)
    s3['dependencies'] = []
    assert await rig.tick() is None
    rig.advance(FLOOR)
    rig.tasks.extend([_task('1', 'high', 'hot/d.py'), *extra])
    for _ in range(_COHORT_SCANS):
        await rig.tick_with_low_winner()
    return queue


def _prior_cohort_refusals(tmp_path: Path, skip_threshold: int) -> None:
    """Refusals a previous process left for S1-S3, so the cohort forms in the usual scans.

    A scan is one tick, and accruing a production-sized threshold one tick at
    a time costs minutes on a loaded host; the durable state is the seam a
    previous process writes anyway.  The store adds one refusal per listed
    id, so every prior scan lands in one transaction.
    """
    scans = skip_threshold - (_COHORT_SCANS - 1)
    StarvationStateStore(tmp_path / 'scheduler_eligibility.db').increment_refusals(
        str(tmp_path), ['S1', 'S2', 'S3'] * scans,
    )


def _open_cap_l1s(queue: EscalationQueue) -> list[Escalation]:
    return queue.get_by_task(AUTO_PIN_CAP_SENTINEL, status='pending', level=1)


@pytest.mark.asyncio
async def test_the_cap_bounds_watchdog_pins_and_files_one_cohort_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, auto_pin_max_concurrent=2, auto_pin_ttl_secs=10 * FLOOR)
    queue = await _three_starve_behind_a_cap_of_two(rig, _task('S4', 'medium', 'hot/d.py'))

    assert sorted(rig.watchdog_pins()) == ['S1', 'S2']
    [capped] = rig.detected('S3')
    assert capped['disposition'] == 'cap_reached'
    assert capped['auto_pinned'] is False
    assert sorted(rig.warned_ids()) == ['S1', 'S2']
    [cap_l1] = queue.get_by_task(AUTO_PIN_CAP_SENTINEL, status='pending', level=1)
    assert 'task S3' in cap_l1.detail

    rig.advance(FLOOR)
    await rig.tick_with_low_winner()

    [later] = rig.detected('S4')
    assert later['disposition'] == 'cap_reached'
    assert len(queue.get_by_task(AUTO_PIN_CAP_SENTINEL, status='pending', level=1)) == 1
    assert sorted(rig.watchdog_pins()) == ['S1', 'S2']
    assert len(rig.detected('S3')) == 1, 'a task still waiting on a full cap is not re-announced'


@pytest.mark.asyncio
async def test_a_freed_slot_pins_the_capped_task_and_resolves_the_cap_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, auto_pin_max_concurrent=2, auto_pin_ttl_secs=10 * FLOOR)
    queue = await _three_starve_behind_a_cap_of_two(rig)
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL, status='pending')

    rig.scheduler.release('0')
    assert await rig.tick_id() == 'S1'
    assert await rig.tick_id() == 'S2'

    assert [e['disposition'] for e in rig.detected('S3')] == ['cap_reached', 'auto_pinned']
    assert rig.watchdog_pins() == ['S3']
    assert sorted(rig.warned_ids()) == ['S1', 'S2', 'S3']
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL, status='pending') == []
    [resolved] = queue.get_by_task(AUTO_PIN_CAP_SENTINEL)
    assert resolved.resolved_by == STARVATION_WATCHDOG_ROLE


@pytest.mark.asyncio
async def test_dispatch_releases_the_watchdog_pin_but_never_an_operator_pin(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['2']

    rig.scheduler.release('0')
    assert await rig.tick_id() == '2'
    assert '2' not in rig.override_rows()

    rig.tasks.append(_task('OP', 'low', 'free/op.py'))
    rig.overrides.set_override(rig.root, 'OP', pinned=True)
    assert await rig.tick_id() == 'OP'
    assert rig.override_rows()['OP'].source is OverrideSource.OPERATOR


@pytest.mark.asyncio
async def test_leaving_pending_releases_the_watchdog_pin(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['2']

    rig.set_status('2', 'blocked')
    await rig.tick()

    assert '2' not in rig.override_rows()


@pytest.mark.asyncio
async def test_a_previous_process_watchdog_pin_is_released_at_dispatch(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / 'scheduler_overrides.db')
    assert store.create_watchdog_pin(
        str(tmp_path), 'W', ttl_until=T0 + timedelta(days=3650),
    ) == 1
    rig = _rig(tmp_path, tasks=[_task('W', 'low', 'free/w.py')])

    assert await rig.tick_id() == 'W'

    assert 'W' not in rig.override_rows()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['blocked', 'in-progress'])
async def test_a_previous_process_watchdog_pin_is_released_once_its_task_is_not_pending(
    tmp_path: Path, status: str,
) -> None:
    store = OverrideStore(tmp_path / 'scheduler_overrides.db')
    store.create_watchdog_pin(str(tmp_path), 'W', ttl_until=T0 + timedelta(days=3650))
    store.set_override(str(tmp_path), 'OP', pinned=True)
    tasks = [_task('W', 'low', 'free/w.py'), _task('OP', 'low', 'free/op.py')]
    for task in tasks:
        task['status'] = status
    rig = _rig(tmp_path, tasks=tasks)

    await rig.tick()

    assert 'W' not in rig.override_rows()
    assert rig.override_rows()['OP'].source is OverrideSource.OPERATOR


# ---------------------------------------------------------------------------
# Kept watchdog behaviour (task 1880), on the wall clock
# ---------------------------------------------------------------------------


async def _top_skipped(rig: _Rig, ticks: int) -> None:
    """S is the top candidate, refused by the seed's lock, with no other winner."""
    rig.set_tasks([_seed(), _task('2', 'medium', 'hot/b.py')])
    assert await rig.tick_id() == '0'
    for _ in range(ticks):
        assert await rig.tick() is None


@pytest.mark.asyncio
async def test_dual_gate_fires_once_after_skips_and_age(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 3)
    rig.warn.assert_not_called()

    rig.advance(FLOOR)
    for _ in range(5):
        await rig.tick()

    assert rig.warned_ids() == ['2']
    assert 'STARVATION_WATCHDOG' in rig.warn.call_args.kwargs['summary']
    [event] = rig.detected('2')
    assert event['gate'] == 'dual'
    assert event['skip_count'] >= 3


@pytest.mark.asyncio
async def test_below_skip_threshold_does_not_fire(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 1)
    rig.advance(10 * FLOOR)
    await rig.tick()

    rig.warn.assert_not_called()
    assert rig.detected() == []


@pytest.mark.asyncio
async def test_below_age_floor_does_not_fire(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 6)
    rig.advance(FLOOR - 1)
    await rig.tick()

    rig.warn.assert_not_called()


@pytest.mark.asyncio
async def test_never_top_scored_low_task_does_not_fire_without_a_stuck_signal(
    tmp_path: Path,
) -> None:
    """The reify-5166 shape no longer fires: zero skips and zero refusals is backlog depth."""
    rig = _rig(tmp_path)
    low = _task('9000', 'low', 'backend/main.py')
    for n in range(4):
        high = _task(str(10 + n), 'high', 'frontend/main.py')
        rig.set_tasks([low, high])
        assert await rig.tick_id() == high['id']
        rig.scheduler.release(high['id'])
        if n == 1:
            rig.advance(10 * FLOOR)

    rig.warn.assert_not_called()
    assert rig.detected() == []


@pytest.mark.asyncio
async def test_disabled_watchdog_never_fires(tmp_path: Path) -> None:
    rig = _rig(tmp_path, enabled=False)
    await _top_skipped(rig, 5)
    rig.advance(10 * FLOOR)
    await rig.tick()

    rig.warn.assert_not_called()
    assert rig.detected() == []


@pytest.mark.asyncio
async def test_dispatch_resolves_the_escalation_and_restarts_the_clock(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 3)
    rig.advance(FLOOR)
    await rig.tick()
    assert rig.warned_ids() == ['2']

    rig.scheduler.release('0')
    assert await rig.tick_id() == '2'
    assert [str(c.args[0]) for c in rig.resolve.call_args_list] == ['2']

    rig.scheduler.release('2', requeued=True)
    rig.tasks[1]['status'] = 'pending'
    rig.tasks[0]['status'] = 'pending'
    rig.mono[0] += rig.scheduler.config.requeue_cooldown_secs + 1
    assert await rig.tick_id() == '0'
    for _ in range(4):
        await rig.tick()
    assert rig.warned_ids() == ['2'], 'the age restarts at dispatch, so no re-fire'


# ---------------------------------------------------------------------------
# Corroborate before acting; restart-safe dedup (task 3821)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('live', ['blocked', 'done'])
async def test_a_finding_the_live_read_contradicts_is_not_delivered(
    tmp_path: Path, live: str,
) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 3)
    rig.advance(FLOOR)
    rig.live_status['2'] = live

    for _ in range(2):
        await rig.tick()

    assert rig.detected() == []
    rig.warn.assert_not_called()
    assert rig.override_rows() == {}


@pytest.mark.asyncio
async def test_a_failed_live_read_delivers_nothing_and_retries_next_tick(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 3)
    rig.advance(FLOOR)
    rig.status_faults.append(RuntimeError('fused-memory unreachable'))

    await rig.tick()
    assert rig.detected() == []
    rig.warn.assert_not_called()

    await rig.tick()
    [event] = rig.detected('2')
    assert event['gate'] == 'dual'
    assert rig.warned_ids() == ['2']


def _previous_process_alarm(queue: EscalationQueue, task_id: str, level: int) -> Escalation:
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role=STARVATION_WATCHDOG_ROLE,
        severity='info',
        category='risk_identified',
        summary=f'STARVATION_WATCHDOG [dual]: task {task_id}',
        detail='filed before the restart',
        suggested_action='manual_investigation',
        level=level,
    )
    queue.submit(esc)
    return esc


@pytest.mark.asyncio
@pytest.mark.parametrize('level', [0, 1])
async def test_an_open_alarm_from_a_previous_process_is_not_refiled_and_is_gc_resolved(
    tmp_path: Path, level: int,
) -> None:
    queue = EscalationQueue(tmp_path / 'esc')
    _previous_process_alarm(queue, '2', level)
    rig = _rig(tmp_path)
    rig.scheduler.escalation_queue = queue
    await _top_skipped(rig, 3)
    rig.advance(FLOOR)

    for _ in range(2):
        await rig.tick()

    assert rig.detected('2') == []
    rig.warn.assert_not_called()

    rig.set_status('2', 'blocked')
    await rig.tick()

    assert [str(c.args[0]) for c in rig.resolve.call_args_list] == ['2']


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['done', 'blocked'])
async def test_leaving_pending_resolves_the_escalation(tmp_path: Path, status: str) -> None:
    rig = _rig(tmp_path)
    await _top_skipped(rig, 3)
    rig.advance(FLOOR)
    await rig.tick()
    assert rig.warned_ids() == ['2']

    rig.tasks[1]['status'] = status
    await rig.tick()

    assert [str(c.args[0]) for c in rig.resolve.call_args_list] == ['2']


# ---------------------------------------------------------------------------
# Restart safety (task 9636): the watchdog's inputs and announcements are durable
# ---------------------------------------------------------------------------


def _restart(
    rig: _Rig, tmp_path: Path, queue: EscalationQueue | None = None, **settings: Any,
) -> _Rig:
    """A second process on the same stores and task list, built with *settings*.

    Its lock table starts empty, so the seed is put back to pending and pinned
    at the head of the pin queue (a surviving watchdog pin would otherwise
    outrank it), which makes the seed the first dispatch and the holder again.
    """
    rig.set_status('0', 'pending')
    rig.overrides.set_override(rig.root, '0', pinned=True)
    pinned = [tid for tid, _ in rig.overrides.get_pin_queue(rig.root) if tid != '0']
    rig.overrides.reorder_pin_queue(rig.root, ['0', *pinned])
    second = _rig(tmp_path, tasks=rig.tasks, wall=rig.wall, **settings)
    second.scheduler.escalation_queue = queue
    return second


@pytest.mark.asyncio
@pytest.mark.parametrize('skip_threshold', [50, 150])
async def test_a_closed_cap_l1_is_not_refiled_after_a_restart(
    tmp_path: Path, skip_threshold: int,
) -> None:
    settings = {'skip_threshold': skip_threshold, **CAP_OF_TWO}
    _prior_cohort_refusals(tmp_path, skip_threshold)
    rig = _rig(tmp_path, **settings)
    queue = await _three_starve_behind_a_cap_of_two(rig)
    [cap_l1] = _open_cap_l1s(queue)
    queue.resolve(cap_l1.id, 'wait', resolved_by='human')

    second = _restart(rig, tmp_path, queue, **settings)
    assert await second.tick_id() == '0'
    for _ in range(_COHORT_SCANS):
        await second.tick_with_low_winner()

    assert _open_cap_l1s(queue) == []
    assert len(second.detected('S3')) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('skip_threshold', [50, 150])
async def test_an_open_cap_l1_stays_open_across_a_restart(
    tmp_path: Path, skip_threshold: int,
) -> None:
    settings = {'skip_threshold': skip_threshold, **CAP_OF_TWO}
    _prior_cohort_refusals(tmp_path, skip_threshold)
    rig = _rig(tmp_path, **settings)
    queue = await _three_starve_behind_a_cap_of_two(rig)
    [filed] = _open_cap_l1s(queue)

    second = _restart(rig, tmp_path, queue, **settings)
    assert await second.tick_id() == '0'
    assert [e.id for e in _open_cap_l1s(queue)] == [filed.id], (
        'an empty lock table before the holder re-dispatches explains nothing'
    )
    for _ in range(_COHORT_SCANS):
        await second.tick_with_low_winner()

    assert [e.id for e in _open_cap_l1s(queue)] == [filed.id]
    assert [e.status for e in queue.get_by_task(AUTO_PIN_CAP_SENTINEL)] == ['pending']


@pytest.mark.asyncio
async def test_lock_refusals_survive_a_restart(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    rig.set_tasks([_seed(), _task('2', 'medium', 'hot/b.py')])
    assert await rig.tick_id() == '0'
    rig.advance(FLOOR)
    rig.tasks.append(_task('1', 'high', 'hot/a.py'))
    for _ in range(2):
        await rig.tick_with_low_winner()

    second = _restart(rig, tmp_path)
    assert await second.tick_id() == '0'
    await second.tick_with_low_winner()
    assert second.detected('2') == []
    await second.tick()

    [event] = second.detected('2')
    assert event['gate'] == 'lock_refused'
    assert event['lock_refusals'] == 3


@pytest.mark.asyncio
async def test_an_announced_task_is_not_reannounced_after_a_restart(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    # A boost, not a pin: a pinned task leaves the scored scan and accrues no refusals.
    rig.overrides.set_override(rig.root, '2', boost_tier='high')
    await rig.tick_with_low_winner()
    assert rig.warned_ids() == ['2']

    second = _restart(rig, tmp_path)
    assert await second.tick_id() == '0'
    for _ in range(4):
        await second.tick_with_low_winner()

    assert '2' not in second.warned_ids()
    assert len(second.detected('2')) == 1


# ---------------------------------------------------------------------------
# A lapsed watchdog pin can be pinned again (task 12331)
# ---------------------------------------------------------------------------


async def _pinned_then_lapsed(rig: _Rig) -> None:
    """'2' is pinned by the watchdog, stays pending behind the seed, and its pin's TTL runs out."""
    await _refused_while_lows_dispatch(rig)
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['2']
    rig.advance(rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs + 1)


@pytest.mark.asyncio
async def test_a_pin_that_lapses_unstarted_lets_the_watchdog_pin_the_task_again(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    await _pinned_then_lapsed(rig)

    await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == ['2']
    ttl = rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs
    assert rig.override_rows()['2'].ttl_until == rig.wall[0] + timedelta(seconds=ttl)
    assert [e['disposition'] for e in rig.detected('2')] == ['auto_pinned', 'auto_pinned']


@pytest.mark.asyncio
async def test_a_repin_files_no_new_per_task_escalation(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _pinned_then_lapsed(rig)

    await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == ['2']
    assert rig.warned_ids() == ['2']


@pytest.mark.asyncio
async def test_a_repinned_task_is_not_redelivered_while_its_pin_stands(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _pinned_then_lapsed(rig)
    await rig.tick_with_low_winner()
    assert len(rig.detected('2')) == 2

    for _ in range(3):
        rig.advance(60)
        await rig.tick_with_low_winner()

    assert len(rig.detected('2')) == 2
    assert rig.watchdog_pins() == ['2']


@pytest.mark.asyncio
async def test_a_lapse_with_an_operator_row_standing_is_not_repinned(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _pinned_then_lapsed(rig)
    rig.status_faults.append(RuntimeError('fused-memory unreachable'))
    await rig.tick_with_low_winner()
    assert '2' not in rig.override_rows()
    rig.overrides.set_override(rig.root, '2', boost_tier='high')
    before = rig.override_rows()['2']

    for _ in range(3):
        await rig.tick_with_low_winner()

    assert len(rig.detected('2')) == 1
    assert rig.override_rows()['2'] == before
    assert rig.watchdog_pins() == []


@pytest.mark.asyncio
async def test_a_task_that_started_during_its_pin_is_unaffected(tmp_path: Path) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['2']
    rig.scheduler.release('0')
    assert await rig.tick_id() == '2'
    assert '2' not in rig.override_rows()

    rig.advance(rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs + 1)
    await rig.tick()

    assert len(rig.detected('2')) == 1
    assert rig.warned_ids() == ['2']
    state = WatchdogState.load_from(tmp_path / 'scheduler_eligibility.db', rig.root)
    assert state.pin('2') is None


@pytest.mark.asyncio
async def test_an_operator_unpin_of_a_watchdog_pin_is_not_undone_when_its_ttl_passes(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    await _refused_while_lows_dispatch(rig)
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['2']
    rig.overrides.clear_override(rig.root, '2', field='pinned')
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == []

    rig.advance(rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs + 1)
    await rig.tick_with_low_winner()
    await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == []
    assert [e['disposition'] for e in rig.detected('2')] == ['auto_pinned']
    assert rig.warned_ids() == ['2']


class _ProcessDied(BaseException):
    """The process ends here: nothing after the raise runs."""


@pytest.mark.asyncio
async def test_a_lapse_survives_the_process_dying_once_the_ttl_sweep_deleted_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _rig(tmp_path)
    await _pinned_then_lapsed(rig)
    sweep = rig.overrides.clear_expired

    def sweep_then_die(project_root: str, now: datetime | None = None) -> list[str]:
        sweep(project_root, now)
        raise _ProcessDied

    monkeypatch.setattr(rig.overrides, 'clear_expired', sweep_then_die)
    with pytest.raises(_ProcessDied):
        await rig.tick()
    assert '2' not in rig.override_rows()

    second = _restart(rig, tmp_path)
    assert await second.tick_id() == '0'
    await second.tick_with_low_winner()

    assert second.watchdog_pins() == ['2']


def test_announced_tasks_found_when_pin_history_begins_lapse_on_the_scheduler_wall_clock(
    tmp_path: Path,
) -> None:
    db = tmp_path / 'scheduler_eligibility.db'
    StarvationStateStore(db)
    conn = sqlite3.connect(str(db))
    with conn:
        conn.execute('DROP TABLE watchdog_pins')
        conn.execute(
            'INSERT INTO watchdog_announced (project_root, task_id) VALUES (?, ?)',
            (str(tmp_path), '2'),
        )
    conn.close()

    rig = _rig(tmp_path)

    assert WatchdogState.load_from(db, rig.root).pin('2') == WatchdogPin(pinned_at=T0, lapsed=True)


CAP_OF_THREE: dict[str, Any] = {'auto_pin_max_concurrent': 3, 'auto_pin_ttl_secs': FLOOR / 4}


async def _four_starve_behind_a_cap_of_three(rig: _Rig) -> EscalationQueue:
    """S1-S3 starve and take all three watchdog pins; the cap turns S4 away into the cohort.

    S2, S3 and S4 depend on the seed until a minute apart, each released in a
    tick a fresh critical task wins, so none is skipped or refused there and
    oldest first is S1, S2, S3, S4.  The young high '1' is then the top
    candidate, so they accrue refusals but no top-skips.
    """
    queue = EscalationQueue(rig.scheduler.config.project_root / 'esc')
    rig.scheduler.escalation_queue = queue
    seed = _task('0', 'critical', *(f'hot/{m}.py' for m in 'abcdef'))
    starving = [_task(f'S{n}', 'medium', f'hot/{m}.py') for n, m in enumerate('bcde', start=1)]
    for task in starving[1:]:
        task['dependencies'] = ['0']
    rig.set_tasks([seed, *starving])
    assert await rig.tick_id() == '0'
    for n, task in enumerate(starving[1:], start=1):
        rig.advance(60)
        task['dependencies'] = []
        winner = _task(f'C{n}', 'critical', f'free/c{n}.py')
        rig.tasks.append(winner)
        assert await rig.tick_id() == winner['id']
    rig.advance(FLOOR)
    rig.tasks.append(_task('1', 'high', 'hot/a.py'))
    for _ in range(_COHORT_SCANS):
        await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == ['S1', 'S2', 'S3']
    [capped] = rig.detected('S4')
    assert capped['disposition'] == 'cap_reached'
    return queue


def _past_the_pin_ttl(rig: _Rig) -> None:
    rig.advance(rig.scheduler.config.starvation_watchdog.auto_pin_ttl_secs + 1)


@pytest.mark.asyncio
async def test_a_never_pinned_waiter_takes_a_freed_slot_before_any_lapsed_task(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path, **CAP_OF_THREE)
    await _four_starve_behind_a_cap_of_three(rig)
    first_firing = len(rig.detected())

    _past_the_pin_ttl(rig)
    await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == ['S4', 'S1', 'S2']
    assert [(e['task_id'], e['disposition']) for e in rig.detected()[first_firing:]] == [
        ('S4', 'auto_pinned'), ('S1', 'auto_pinned'), ('S2', 'auto_pinned'),
    ]
    assert [e['disposition'] for e in rig.detected('S3')] == ['auto_pinned']


@pytest.mark.asyncio
async def test_after_the_next_lapse_the_least_recently_pinned_goes_first(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_THREE)
    await _four_starve_behind_a_cap_of_three(rig)
    _past_the_pin_ttl(rig)
    await rig.tick_with_low_winner()

    _past_the_pin_ttl(rig)
    await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == ['S3', 'S1', 'S2']


@pytest.mark.asyncio
async def test_a_repin_files_no_escalation_and_never_joins_the_cap_cohort(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_THREE)
    queue = await _four_starve_behind_a_cap_of_three(rig)
    [cap_l1] = _open_cap_l1s(queue)
    assert 'task S4' in cap_l1.detail

    _past_the_pin_ttl(rig)
    await rig.tick_with_low_winner()

    assert sorted(rig.warned_ids()) == ['S1', 'S2', 'S3', 'S4']
    assert _open_cap_l1s(queue) == []
    assert all('task S3' not in e.detail for e in queue.get_by_task(AUTO_PIN_CAP_SENTINEL))
    state = WatchdogState.load_from(tmp_path / 'scheduler_eligibility.db', rig.root)
    assert dict(state.waiting()) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize('restart', [False, True], ids=['same-process', 'across-restart'])
async def test_a_lapse_then_a_restart_keeps_the_pin_order(tmp_path: Path, restart: bool) -> None:
    rig = _rig(tmp_path, **CAP_OF_THREE)
    queue = await _four_starve_behind_a_cap_of_three(rig)
    _past_the_pin_ttl(rig)
    rig.status_faults.append(RuntimeError('fused-memory unreachable'))
    await rig.tick_with_low_winner()
    assert rig.watchdog_pins() == []

    if restart:
        rig = _restart(rig, tmp_path, queue, **CAP_OF_THREE)
        assert await rig.tick_id() == '0'
    else:
        await rig.tick_with_low_winner()

    assert rig.watchdog_pins() == ['S4', 'S1', 'S2']


# ---------------------------------------------------------------------------
# The cap L1 reports a change, and only behind a non-live holder (task 9636)
# ---------------------------------------------------------------------------


async def _capped_after_a_human_close(rig: _Rig, late: dict) -> EscalationQueue:
    """The cohort's L1 is filed and closed by a human; then *late* starves onto the full cap."""
    queue = await _three_starve_behind_a_cap_of_two(rig, late)
    [cap_l1] = _open_cap_l1s(queue)
    queue.resolve(cap_l1.id, 'wait', resolved_by='human')
    rig.advance(FLOOR)
    await rig.tick_with_low_winner()
    [capped] = rig.detected(str(late['id']))
    assert capped['disposition'] == 'cap_reached'
    return queue


@pytest.mark.asyncio
async def test_a_new_first_blocker_module_files_a_new_cap_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _capped_after_a_human_close(rig, _task('S5', 'medium', 'hot/e.py'))

    [cap_l1] = _open_cap_l1s(queue)
    assert cap_l1.agent_role == STARVATION_WATCHDOG_ROLE
    assert 'task S5' in cap_l1.detail
    assert 'hot/e.py' in cap_l1.detail


@pytest.mark.asyncio
async def test_a_standing_cohort_files_nothing_after_a_human_close(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _capped_after_a_human_close(rig, _task('S4', 'medium', 'hot/d.py'))

    assert _open_cap_l1s(queue) == []


@pytest.mark.asyncio
async def test_a_live_holder_taking_a_member_module_files_nothing_after_a_human_close(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _capped_after_a_human_close(rig, _task('S4', 'medium', 'aa/z.py', 'hot/d.py'))
    rig.tasks.append(_task('L', 'high', 'aa/z.py'))
    rig.live_holders.add('L')

    assert await rig.tick_id() == 'L'
    await rig.tick_with_low_winner()

    assert _open_cap_l1s(queue) == []


@pytest.mark.asyncio
async def test_the_open_cap_l1_is_refreshed_in_place_as_the_cohort_changes(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _three_starve_behind_a_cap_of_two(rig, _task('S4', 'medium', 'hot/d.py'))
    [filed] = _open_cap_l1s(queue)

    rig.advance(FLOOR)
    await rig.tick_with_low_winner()

    [grown] = _open_cap_l1s(queue)
    assert grown.id == filed.id
    assert grown.dedupe_count == 1
    assert 'task S3' in grown.detail
    assert 'task S4' in grown.detail

    rig.set_status('S1', 'blocked')
    await rig.tick()

    assert 'S3' in rig.watchdog_pins()
    [shrunk] = _open_cap_l1s(queue)
    assert shrunk.id == filed.id
    assert 'task S3' not in shrunk.detail
    assert 'task S4' in shrunk.detail


def _reloaded(rig: _Rig, **watchdog: Any) -> None:
    live = rig.scheduler.config
    fresh = live.model_copy(
        update={'starvation_watchdog': live.starvation_watchdog.model_copy(update=watchdog)},
    )
    report = apply_reload(live, fresh)
    assert report['reloaded'], report
    assert {f'starvation_watchdog.{key}' for key in watchdog} <= set(report['applied'])


@pytest.mark.asyncio
@pytest.mark.parametrize('reload', ['skip_threshold', 'enabled', 'idle_only_secs'])
@pytest.mark.parametrize('skip_threshold', [50, 150])
async def test_a_reload_that_stops_the_cohort_firing_resolves_the_cap_l1(
    tmp_path: Path, skip_threshold: int, reload: str,
) -> None:
    _prior_cohort_refusals(tmp_path, skip_threshold)
    rig = _rig(tmp_path, skip_threshold=skip_threshold, **CAP_OF_TWO)
    queue = await _three_starve_behind_a_cap_of_two(rig)
    [cap_l1] = _open_cap_l1s(queue)

    _reloaded(rig, **{
        'skip_threshold': {'skip_threshold': 3 * skip_threshold},
        'enabled': {'enabled': False},
        'idle_only_secs': {'idle_only_secs': 10 * FLOOR},
    }[reload])
    await rig.tick_with_low_winner()

    assert _open_cap_l1s(queue) == []
    resolved = queue.get(cap_l1.id)
    assert resolved is not None
    assert resolved.resolved_by == STARVATION_WATCHDOG_ROLE

    rig.set_status('S1', 'blocked')
    await rig.tick()
    await rig.tick()

    assert 'S3' not in rig.watchdog_pins()
    assert len(rig.detected('S3')) == 1


@pytest.mark.asyncio
async def test_a_live_holder_caps_the_cohort_without_an_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    rig.live_holders.add('0')
    queue = await _three_starve_behind_a_cap_of_two(rig)

    [capped] = rig.detected('S3')
    assert capped['disposition'] == 'cap_reached'
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []


@pytest.mark.asyncio
async def test_a_heartbeating_holder_reads_live_however_long_the_tick_runs_after_its_task_read(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    rig.live_holders.add('0')
    queue = await _three_starve_behind_a_cap_of_two(rig)
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []

    rig.slow_ticks_past_the_claimant_ttl()
    await rig.tick_with_low_winner()
    await rig.tick_with_low_winner()

    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('slow_ticks', [False, True], ids=['prompt-ticks', 'slow-ticks'])
async def test_a_holder_that_stops_heartbeating_files_one_cap_l1(
    tmp_path: Path, slow_ticks: bool,
) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    rig.live_holders.add('0')
    queue = await _three_starve_behind_a_cap_of_two(rig)
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []

    if slow_ticks:
        rig.slow_ticks_past_the_claimant_ttl()
    rig.live_holders.discard('0')
    rig.advance(rig.scheduler.config.claimant_liveness_ttl_secs + 1)
    await rig.tick_with_low_winner()
    await rig.tick_with_low_winner()

    [cap_l1] = _open_cap_l1s(queue)
    for text in (cap_l1.summary, cap_l1.detail):
        assert 'task 0' in text
        assert 'no_live_claimant' in text


async def _capped_behind_a_live_holder(rig: _Rig) -> EscalationQueue:
    """The live seed caps the cohort without an L1; S4 waits on its hot/d.py and on hot/x.py."""
    rig.live_holders.add('0')
    queue = await _three_starve_behind_a_cap_of_two(
        rig, _task('S4', 'medium', 'hot/d.py', 'hot/x.py'),
    )
    rig.advance(FLOOR)
    await rig.tick_with_low_winner()
    [capped] = rig.detected('S4')
    assert capped['disposition'] == 'cap_reached'
    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []
    return queue


@pytest.mark.asyncio
async def test_a_holder_dispatched_but_not_yet_claimed_files_no_cap_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _capped_behind_a_live_holder(rig)

    rig.tasks.append(_task('D', 'low', 'hot/x.py'))
    dispatched = await rig.tick(claim=False)
    assert dispatched is not None
    assert dispatched.task_id == 'D'
    await rig.tick()

    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []

    rig.claim('D')
    await rig.tick()

    [cap_l1] = _open_cap_l1s(queue)
    assert 'task D' in cap_l1.detail
    assert 'no_live_claimant' in cap_l1.detail


@pytest.mark.asyncio
async def test_a_finished_holder_still_holding_its_locks_files_no_cap_l1(tmp_path: Path) -> None:
    rig = _rig(tmp_path, **CAP_OF_TWO)
    queue = await _capped_behind_a_live_holder(rig)

    rig.set_status('0', 'done')
    await rig.tick()
    await rig.tick()

    assert queue.get_by_task(AUTO_PIN_CAP_SENTINEL) == []
