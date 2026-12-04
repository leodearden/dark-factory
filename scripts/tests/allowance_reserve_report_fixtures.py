"""Stores for the allowance-reserve report's tests, every row written by the real producers."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from orchestrator.event_store import EventStore, EventType
from orchestrator.reserve_dispatch_hold import ReserveHold, ReserveHoldTick
from orchestrator.reserve_slot_wait import SlotWait, SlotWaitOutcome, slot_wait_event_data
from shared.account_reserve import ReserveEvent, WeeklyReset, WorkClass, WorkClassSource, WorkKind
from shared.cost_store import CostStore
from shared.project_layout import runs_db
from shared.testing_reserve import (
    DEFAULT_RESERVE_BLOCK,
    RESERVE_ACCOUNT,
    ReserveClock,
    cap_account,
    cap_all_but_reserve,
    reserve_gate,
)
from shared.usage_gate import UsageGate

SCRIPT = Path(__file__).resolve().parents[1] / 'allowance_reserve_report.py'
WRITE_TIMEOUT_SECS = 5.0


class RecordingCostStore(CostStore):
    """A CostStore that signals each account event it has finished writing.

    Each row is stamped *backdate* earlier than its producer stamped it; nothing else in it changes.
    """

    def __init__(self, db_path: Path, *, backdate: timedelta = timedelta(0)) -> None:
        super().__init__(db_path)
        self.backdate = backdate
        self._written: Counter[str] = Counter()
        self._changed = asyncio.Condition()

    async def save_account_event(
        self,
        *,
        account_name: str,
        event_type: str,
        project_id: str | None,
        run_id: str | None,
        details: str | None,
        created_at: str,
    ) -> None:
        await super().save_account_event(
            account_name=account_name,
            event_type=event_type,
            project_id=project_id,
            run_id=run_id,
            details=details,
            created_at=(datetime.fromisoformat(created_at) - self.backdate).isoformat(),
        )
        async with self._changed:
            self._written[event_type] += 1
            self._changed.notify_all()

    def recorded(self, event_type: str) -> int:
        """How many rows of *event_type* this store has written so far."""
        return self._written[event_type]

    async def written(self, event_type: str, count: int = 1, timeout: float = WRITE_TIMEOUT_SECS) -> None:
        """Return once *count* rows of *event_type* have been written."""
        async with self._changed:
            await asyncio.wait_for(
                self._changed.wait_for(lambda: self._written[event_type] >= count), timeout
            )


def current_reset(now: datetime) -> datetime:
    """The reserve's weekly reset in every fixture: two hours before *now*, floored to the minute."""
    return (now - timedelta(hours=2)).replace(second=0, microsecond=0)


def protected_block(now: datetime) -> dict[str, object]:
    """The default reserve block, its weekly reset two hours before *now*: *now* is protected."""
    reset = current_reset(now)
    return {**DEFAULT_RESERVE_BLOCK, 'weekly_reset_utc': str(WeeklyReset(reset.weekday(), reset.time()))}


def real_now() -> datetime:
    return datetime.now(UTC)


@asynccontextmanager
async def attached_gate(
    store_path: Path,
    gate_dir: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str | None,
    started_ago: timedelta = timedelta(0),
) -> AsyncIterator[tuple[UsageGate, RecordingCostStore]]:
    """A reserve gate attached to a store at *store_path*, its config row written, its clock at *now*.

    The gate's process started *started_ago* before *now*: its config row is stamped then.
    """
    gate_dir.mkdir(parents=True, exist_ok=True)
    store = RecordingCostStore(store_path, backdate=started_ago)
    await store.open()
    clock = ReserveClock(now - started_ago)
    gate = reserve_gate(gate_dir, clock=clock, block=block)
    gate.run_id = run_id
    gate.project_id = project_id
    try:
        gate.attach_cost_store(store)
        if block is not None:
            await store.written('reserve_config')
        clock.advance(started_ago)
        store.backdate = timedelta(0)
        yield gate, store
    finally:
        await gate.shutdown()
        await store.close()


async def store_with_config(
    store_path: Path,
    tmp: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str | None,
) -> Path:
    """Write *store_path* as a process with reserve *block* would at start; return it."""
    async with attached_gate(
        store_path, tmp / f'gate-{run_id}', now=now, block=block, run_id=run_id, project_id=project_id
    ):
        pass
    return store_path


async def project_store_with_config(
    root: Path,
    tmp: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str | None,
) -> Path:
    """Write *root*'s runs.db as a process with reserve *block* would at start; return the store."""
    return await store_with_config(
        runs_db(root), tmp, now=now, block=block, run_id=run_id, project_id=project_id
    )


CAP_HIT = 'cap_hit'
OTHER_ACCOUNTS = 6
HIGH_CALL_USD = 1.25
STEWARD_CALL_USD = 0.75
CURATOR_CALL_USD = 0.50
LOW_WAIT_SECS = 0.5
SLOT_WAIT_SECS = 180
SLOTS = 2


@dataclass(frozen=True)
class Fleet:
    """Two project roots and a curator store, as B2 leaves them: every account but the reserve capped."""

    alpha: Path
    beta: Path
    curator_store: Path
    home: Path
    now: datetime
    reset: datetime
    log_sentinels: tuple[str, ...]

    @property
    def next_reset(self) -> datetime:
        return self.reset + timedelta(days=7)

    @property
    def previous_reset(self) -> datetime:
        return self.reset - timedelta(days=7)

    @property
    def release_at(self) -> datetime:
        return self.next_reset - timedelta(hours=int(str(DEFAULT_RESERVE_BLOCK['release_hours'])))


def _task(project_id: str, tier: str, task_id: str, role: str) -> WorkClass:
    return WorkClass(kind=WorkKind.TASK, project_id=project_id, tier=tier, task_id=task_id, role=role)


async def _call(gate: UsageGate, work_class: WorkClass, cost_usd: float) -> None:
    async with gate.invoke_slot(work_class=work_class) as slot:
        slot.confirm(cost_usd)


def _assert_none_ended(
    work_classes: Sequence[WorkClassSource | None], waits: Sequence[asyncio.Task[object]], when: str
) -> None:
    ended = {
        position: (work_classes[position], wait.exception() or wait.result())
        for position, wait in enumerate(waits)
        if wait.done()
    }
    if ended:
        raise AssertionError(
            f'every caller should have stayed parked on the reserve {when}; these ended, by position: {ended}'
        )


@pytest.mark.timing(reason='the gate times a reserve wait on the real monotonic clock, so the hold is real seconds')
async def record_reserve_waits(
    gate: UsageGate,
    store: RecordingCostStore,
    work_classes: Sequence[WorkClassSource | None],
    *,
    held_for: float = LOW_WAIT_SECS,
) -> None:
    """Every caller in *work_classes* parks on the reserve, is held there with the rest for *held_for*, then is cancelled; return once each wait is recorded as ended."""
    started = store.recorded(ReserveEvent.WAIT_STARTED)
    ended = store.recorded(ReserveEvent.WAIT_ENDED)
    waits = [asyncio.create_task(gate.before_invoke(work_class=work_class)) for work_class in work_classes]
    all_parked = asyncio.create_task(store.written(ReserveEvent.WAIT_STARTED, started + len(waits)))
    try:
        await asyncio.wait({all_parked, *waits}, return_when=asyncio.FIRST_COMPLETED)
        _assert_none_ended(work_classes, waits, 'until all had parked')
        try:
            await all_parked
        except TimeoutError:
            parked = store.recorded(ReserveEvent.WAIT_STARTED) - started
            raise AssertionError(
                f'{parked} of {len(waits)} callers began a reserve wait within {WRITE_TIMEOUT_SECS}s'
            ) from None
        await asyncio.sleep(held_for)
        _assert_none_ended(work_classes, waits, f'through the {held_for}s hold')
    finally:
        all_parked.cancel()
        for wait in waits:
            wait.cancel()
        await asyncio.gather(all_parked, return_exceptions=True)
        outcomes = await asyncio.gather(*waits, return_exceptions=True)
    assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes), outcomes
    await store.written(ReserveEvent.WAIT_ENDED, ended + len(waits))


async def _save_reserve_invocation(
    store: CostStore,
    *,
    model: str,
    model_id: str,
    cost_usd: float,
    completed_at: datetime,
    project_id: str = 'alpha',
    run_id: str = 'run-a1',
) -> None:
    await store.save_invocation(
        run_id=run_id,
        task_id='t7',
        project_id=project_id,
        account_name=RESERVE_ACCOUNT,
        model=model,
        role='implementer',
        cost_usd=cost_usd,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_create_tokens=None,
        duration_ms=1000,
        capped=False,
        started_at=(completed_at - timedelta(seconds=1)).isoformat(),
        completed_at=completed_at.isoformat(),
        model_id=model_id,
    )


async def _write_alpha(fleet: Fleet, tmp: Path) -> None:
    async with attached_gate(
        runs_db(fleet.alpha), tmp / 'gate-alpha', now=fleet.now,
        block=protected_block(fleet.now), run_id='run-a1', project_id='alpha',
    ) as (gate, store):
        cap_all_but_reserve(gate)
        await _call(gate, _task('alpha', 'high', 't7', 'implementer'), HIGH_CALL_USD)
        await _call(gate, WorkClass(kind=WorkKind.ESSENTIAL, project_id='alpha', role='steward'), STEWARD_CALL_USD)
        await record_reserve_waits(
            gate, store, [_task('alpha', 'low', 't1', 'implementer'), _task('alpha', 'low', 't2', 'implementer'), None]
        )
        cap_account(gate, RESERVE_ACCOUNT, resets_at=fleet.next_reset + timedelta(hours=1))
        await store.written(CAP_HIT, OTHER_ACCOUNTS + 1)
        await store.written(ReserveEvent.SERVED, 3)
        await store.written(ReserveEvent.SCHEDULE_DRIFT)
        await _save_reserve_invocation(
            store, model='opus', model_id='claude-opus-5-5', cost_usd=10.0,
            completed_at=fleet.reset - timedelta(hours=3),
        )
        await _save_reserve_invocation(
            store, model='claude-fable-5-1', model_id='claude-fable-5-1', cost_usd=5.0,
            completed_at=fleet.reset - timedelta(days=5),
        )
        await _save_reserve_invocation(
            store, model='opus', model_id='claude-opus-5-5', cost_usd=4.0,
            completed_at=fleet.now - timedelta(hours=1),
        )
    _emit_scheduler_events(fleet)


def _emit_scheduler_events(fleet: Fleet) -> None:
    events = EventStore(runs_db(fleet.alpha), 'run-a1')
    holds = {
        't1': ReserveHold(task_id='t1', tier='low', release_at=fleet.release_at),
        't2': ReserveHold(task_id='t2', tier='medium', release_at=fleet.release_at),
    }
    tick = ReserveHoldTick.of(holds)
    assert tick is not None
    for _ in range(2):
        events.emit(EventType.dispatch_reserve_hold, task_id=None, data=tick.event_data())
    now = datetime.now(UTC)
    wait = SlotWait(started_at=now - timedelta(seconds=SLOT_WAIT_SECS), reserve_waiters=2)
    events.emit(
        EventType.reserve_slot_wait,
        task_id='t9',
        data=slot_wait_event_data(wait, now, slots=SLOTS, tier='high', outcome=SlotWaitOutcome.STARTED),
    )


async def _write_beta(fleet: Fleet, tmp: Path) -> None:
    async with attached_gate(
        runs_db(fleet.beta), tmp / 'gate-beta', now=fleet.now, block=None, run_id='run-b1', project_id='beta',
    ) as (gate, store):
        cap_account(gate, 'max-d')
        await store.written(CAP_HIT)


async def _write_curator(fleet: Fleet, tmp: Path) -> None:
    async with attached_gate(
        fleet.curator_store, tmp / 'gate-curator', now=fleet.now,
        block=protected_block(fleet.now), run_id='run-c1', project_id=None,
    ) as (gate, store):
        cap_all_but_reserve(gate)
        await _call(gate, WorkClass(kind=WorkKind.ESSENTIAL, project_id='dark_factory', role='curator'), CURATOR_CALL_USD)
        await store.written(ReserveEvent.SERVED)
        await store.written(CAP_HIT, OTHER_ACCOUNTS)


PROXY_LOG = Path('.cli-proxy-api/auths/logs/main.log')


def _selector_line(at: datetime, account: str, sentinel: str) -> str:
    return (
        f'[{at:%Y-%m-%d %H:%M:%S}] [{uuid.uuid4().hex[:8]}] [info ] [selector.go:1204] '
        f'session-affinity: cache hit | session={sentinel} auth=claude-{account}.json '
        'provider=mixed model=claude-opus-5-5'
    )


def _cooldown_line(at: datetime, account: str, sentinel: str) -> str:
    return (
        f'[{at:%Y-%m-%d %H:%M:%S}] [{uuid.uuid4().hex[:8]}] [warn ] [conductor_selection.go:88] '
        f'cooldown session={sentinel} auth_file=claude-{account}.json for 60s'
    )


LogLine = Callable[[datetime, str], str]


def _write_log(path: Path, entries: Sequence[tuple[datetime, LogLine]]) -> tuple[str, ...]:
    """Write one line per entry, stamped in UTC, each carrying its own sentinel; return the sentinels."""
    sentinels = tuple(f'SENTINEL-{uuid.uuid4().hex}' for _ in entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{line(at, sentinel)}\n' for (at, line), sentinel in zip(entries, sentinels, strict=True)))
    return sentinels


def write_proxy_log(home: Path, reset: datetime, now: datetime) -> tuple[str, ...]:
    """The proxy's log as the interactive proxy writes it, stamps in UTC; one sentinel per line.

    max-h is asked twice this week and once the week before; max-d once; one cooldown line names
    max-h as an auth_file, which is not a request.
    """
    return _write_log(home / PROXY_LOG, [
        (reset - timedelta(days=2), lambda at, sentinel: _selector_line(at, RESERVE_ACCOUNT, sentinel)),
        (now - timedelta(minutes=30), lambda at, sentinel: _selector_line(at, RESERVE_ACCOUNT, sentinel)),
        (now - timedelta(minutes=25), lambda at, sentinel: _selector_line(at, 'max-d', sentinel)),
        (now - timedelta(minutes=24), lambda at, sentinel: _cooldown_line(at, RESERVE_ACCOUNT, sentinel)),
        (now - timedelta(minutes=20), lambda at, sentinel: _selector_line(at, RESERVE_ACCOUNT, sentinel)),
    ])


def rotated_proxy_log(home: Path, rotated_at: datetime) -> Path:
    """Where the proxy puts the log it rotated out of main.log at *rotated_at*."""
    return home / PROXY_LOG.parent / f'main-{rotated_at:%Y-%m-%dT%H-%M-%S}.000.log'


def write_rotated_proxy_log(home: Path, week_start: datetime, rotated_at: datetime) -> tuple[str, ...]:
    """A log the proxy rotated out at *rotated_at*: it begins with max-d asked an hour before *week_start*,
    and max-h is asked a day into that week."""
    return _write_log(rotated_proxy_log(home, rotated_at), [
        (week_start - timedelta(hours=1), lambda at, sentinel: _selector_line(at, 'max-d', sentinel)),
        (week_start + timedelta(days=1), lambda at, sentinel: _selector_line(at, RESERVE_ACCOUNT, sentinel)),
    ])


async def build_fleet(tmp_path: Path) -> Fleet:
    """alpha (active, waits, a cap on the reserve), beta (no reserve block), a curator store, a proxy log."""
    now = real_now()
    home = tmp_path / 'home'
    home.mkdir()
    fleet = Fleet(
        alpha=tmp_path / 'alpha',
        beta=tmp_path / 'beta',
        curator_store=tmp_path / 'curator_events.db',
        home=home,
        now=now,
        reset=current_reset(now),
        log_sentinels=write_proxy_log(home, current_reset(now), now),
    )
    await _write_alpha(fleet, tmp_path)
    await _write_beta(fleet, tmp_path)
    await _write_curator(fleet, tmp_path)
    return fleet


async def project_store_with_waits(
    root: Path, tmp: Path, *, now: datetime, task_ids: Sequence[str], started_ago: timedelta = timedelta(0)
) -> Path:
    """*root*'s store after low-tier tasks *task_ids* each waited on the reserve together; no scheduler events.

    The process that waited started *started_ago* before *now*.
    """
    async with attached_gate(
        runs_db(root), tmp / f'gate-waits-{root.name}', now=now,
        block=protected_block(now), run_id='run-w1', project_id=root.name, started_ago=started_ago,
    ) as (gate, store):
        cap_all_but_reserve(gate)
        await record_reserve_waits(gate, store, [_task(root.name, 'low', task_id, 'implementer') for task_id in task_ids])
    return runs_db(root)


async def project_store_without_reserve(root: Path, tmp: Path, *, now: datetime, spent_usd: float) -> Path:
    """*root*'s store from a process with no reserve block that spent *spent_usd* on the reserve account an hour ago."""
    async with attached_gate(
        runs_db(root), tmp / f'gate-none-{root.name}', now=now, block=None, run_id=f'run-{root.name}',
        project_id=root.name,
    ) as (_, store):
        await _save_reserve_invocation(
            store, model='opus', model_id='claude-opus-5-5', cost_usd=spent_usd,
            completed_at=now - timedelta(hours=1), project_id=root.name, run_id=f'run-{root.name}',
        )
    return runs_db(root)


def fleet_args(fleet: Fleet, weeks: int = 2) -> list[str]:
    return [
        '--weeks', str(weeks),
        '--project-root', str(fleet.alpha),
        '--project-root', str(fleet.beta),
        '--store', str(fleet.curator_store),
    ]


def report_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != 'DASHBOARD_KNOWN_PROJECT_ROOTS'}
    env.update(extra or {})
    env['TZ'] = 'UTC'
    return env


def run_report(args: Sequence[str], env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=report_env(env),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
