#!/usr/bin/env python3
"""The weekly allowance-reserve report and the --state predicate, read-only over each project's runs.db.

The contract is plans/allowance-reserve-by-account-prd.md §6.6-6.7. The script runs under the
system interpreter with the standard library only, so it keeps its own copies of the producers'
event names, the store path and the default calendar; scripts/tests/test_allowance_reserve_report.py
pins every copy to its owner.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Final, TypeVar


class AccountEvent(StrEnum):
    CONFIG = 'reserve_config'
    WAIT_STARTED = 'reserve_wait_started'
    WAIT_ENDED = 'reserve_wait_ended'
    SERVED = 'reserve_served'
    SCHEDULE_DRIFT = 'reserve_schedule_drift'
    ACCOUNT_UNAVAILABLE = 'reserve_account_unavailable'


CAP_HIT: Final = 'cap_hit'


class OrchestratorEvent(StrEnum):
    DISPATCH_HOLD = 'dispatch_reserve_hold'
    SLOT_WAIT = 'reserve_slot_wait'


RUNS_DB_RELPATH: Final = Path('data/orchestrator/runs.db')
PROXY_LOG_RELPATH: Final = Path('.cli-proxy-api/auths/logs/main.log')
WEEKLY_LIMIT_ESTIMATE_USD: Final = 2190
ALLOWANCE_WEIGHTS: Final = {'claude-fable-5-1': 2}
NOT_RECORDED: Final = ('reconciliation', 'the nightly census', 'evals')
AFTER_RESTART: Final = timedelta(hours=1)
WEEKDAYS: Final = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')
WEEK: Final = timedelta(days=7)
Row = TypeVar('Row')
SQL_SLACK: Final = timedelta(days=1)


def project_store(root: Path) -> Path:
    return Path(root) / RUNS_DB_RELPATH


@dataclass(frozen=True)
class Calendar:
    account: str
    reset_weekday: int
    reset_time: time
    release_hours: int

    def weekly_reset_text(self) -> str:
        return f'{WEEKDAYS[self.reset_weekday]} {self.reset_time:%H:%M}'

    def last_reset(self, now: datetime) -> datetime:
        """The last weekly reset at or before *now*."""
        now = now.astimezone(UTC)
        days_back = timedelta(days=(now.weekday() - self.reset_weekday) % 7)
        candidate = datetime.combine(now.date() - days_back, self.reset_time, tzinfo=UTC)
        return candidate if candidate <= now else candidate - WEEK

    def weeks(self, count: int, now: datetime) -> tuple[Week, ...]:
        """The *count* most recent weeks, reset to reset, oldest first; the last one holds *now*."""
        latest = self.last_reset(now)
        release = timedelta(hours=self.release_hours)
        starts = [latest - WEEK * back for back in reversed(range(count))]
        return tuple(Week(start, start + WEEK, start + WEEK - release, start == latest) for start in starts)


@dataclass(frozen=True)
class Week:
    start: datetime
    end: datetime
    release_at: datetime
    in_progress: bool

    def holds(self, instant: datetime) -> bool:
        return self.start <= instant < self.end


DEFAULT_CALENDAR: Final = Calendar(account='max-h', reset_weekday=0, reset_time=time(21, 0), release_hours=36)


DEFAULT_WEEKS: Final = 4
ROOTS_ENV: Final = 'DASHBOARD_KNOWN_PROJECT_ROOTS'
NOT_ACTIVE: Final = 'reserve not active in this process'
USAGE_ERROR: Final = 2
STATE_FAILED: Final = 1


# --- reading -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Store:
    label: str
    path: Path


class UnreadableStore(Exception):
    """A store that could not be opened or read; the message is the reason."""


def parse_instant(text: str) -> datetime:
    """An isoformat instant as stored; one written without an offset is read as UTC."""
    instant = datetime.fromisoformat(text)
    return instant.replace(tzinfo=UTC) if instant.tzinfo is None else instant.astimezone(UTC)


def _details(text: str | None) -> Mapping[str, object]:
    try:
        value = json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _text(details: Mapping[str, object], key: str) -> str | None:
    value = details.get(key)
    return None if value is None else str(value)


def _flag(details: Mapping[str, object], key: str) -> bool:
    return details.get(key) is True


def _count(details: Mapping[str, object], key: str) -> int | None:
    value = details.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(details: Mapping[str, object], key: str) -> float | None:
    value = details.get(key)
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _instant(details: Mapping[str, object], key: str) -> datetime | None:
    value = details.get(key)
    if not isinstance(value, str):
        return None
    try:
        return parse_instant(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class ConfigRow:
    """One reserve_config row: what a process reported about its reserve when it started."""

    store: str
    run_id: str | None
    created_at: datetime
    state: str
    account: str | None
    next_reset: datetime | None
    release_at: datetime | None
    reason: str | None

    @property
    def active(self) -> bool:
        return self.state == 'active'


@contextmanager
def read_only(store: Store) -> Iterator[sqlite3.Connection]:
    """A read-only connection to *store*, closed on leaving; any failure to read it is UnreadableStore."""
    if not store.path.is_file():
        raise UnreadableStore(f'no such file: {store.path}')
    try:
        conn = sqlite3.connect(f'{store.path.resolve().as_uri()}?mode=ro', uri=True)
    except (sqlite3.Error, OSError) as exc:
        raise UnreadableStore(str(exc)) from exc
    try:
        conn.execute('SELECT 1 FROM account_events LIMIT 1').fetchall()
        yield conn
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise UnreadableStore(str(exc)) from exc
    finally:
        conn.close()


def read_config_rows(conn: sqlite3.Connection, store: Store) -> list[ConfigRow]:
    rows = conn.execute(
        'SELECT run_id, details, created_at FROM account_events WHERE event_type = ?',
        (AccountEvent.CONFIG.value,),
    ).fetchall()
    return sorted((_config_row(store, *row) for row in rows), key=lambda row: row.created_at)


def _config_row(store: Store, run_id: str | None, details_text: str | None, created_at: str) -> ConfigRow:
    details = _details(details_text)
    return ConfigRow(
        store=store.label,
        run_id=run_id,
        created_at=parse_instant(created_at),
        state=_text(details, 'state') or 'unknown',
        account=_text(details, 'account'),
        next_reset=_instant(details, 'next_reset'),
        release_at=_instant(details, 'release_at'),
        reason=_text(details, 'reason'),
    )


def calendar_of(row: ConfigRow) -> Calendar | None:
    """The calendar an active reserve_config row reports, or None when it names none."""
    if not row.active or row.account is None or row.next_reset is None or row.release_at is None:
        return None
    release_hours = round((row.next_reset - row.release_at).total_seconds() / 3600)
    return Calendar(row.account, row.next_reset.weekday(), row.next_reset.time(), release_hours)


@dataclass(frozen=True)
class EventRow:
    """One account_events row, its details parsed."""

    store: str
    account: str
    event_type: str
    project_id: str | None
    run_id: str | None
    details: Mapping[str, object]
    created_at: datetime


@dataclass(frozen=True)
class CapRow:
    store: str
    created_at: datetime
    resets_at: datetime | None
    scope: str | None

    @classmethod
    def of(cls, row: EventRow) -> CapRow:
        return cls(row.store, row.created_at, _instant(row.details, 'resets_at'), _text(row.details, 'scope'))


@dataclass(frozen=True)
class DriftRow:
    store: str
    created_at: datetime
    configured: datetime | None
    observed: datetime | None

    @classmethod
    def of(cls, row: EventRow) -> DriftRow:
        return cls(
            row.store,
            row.created_at,
            _instant(row.details, 'configured_reset'),
            _instant(row.details, 'observed_reset'),
        )


@dataclass(frozen=True)
class ServedRow:
    """One call on the reserve that settled in its protected window (reserve_served)."""

    store: str
    project_id: str
    tier: str | None
    kind: str | None
    role: str | None
    cost_usd: float | None
    created_at: datetime

    @classmethod
    def of(cls, row: EventRow) -> ServedRow:
        return cls(
            store=row.store,
            project_id=_text(row.details, 'project_id') or row.project_id or row.store,
            tier=_text(row.details, 'tier'),
            kind=_text(row.details, 'kind'),
            role=_text(row.details, 'role'),
            cost_usd=_number(row.details, 'cost_usd'),
            created_at=row.created_at,
        )

    @property
    def group(self) -> str:
        return ' / '.join(part or '-' for part in (self.project_id, self.tier, self.kind, self.role))


@dataclass(frozen=True)
class WaitRow:
    """One ended reserve wait (reserve_wait_ended); it began waited_secs before it ended."""

    store: str
    run_id: str | None
    project_id: str
    tier: str | None
    kind: str | None
    role: str | None
    task_id: str | None
    unclassified: bool
    waited_secs: float
    ended_at: datetime

    @classmethod
    def of(cls, row: EventRow) -> WaitRow:
        return cls(
            store=row.store,
            run_id=row.run_id,
            project_id=_text(row.details, 'project_id') or row.project_id or row.store,
            tier=_text(row.details, 'tier'),
            kind=_text(row.details, 'kind'),
            role=_text(row.details, 'role'),
            task_id=_text(row.details, 'task_id'),
            unclassified=_flag(row.details, 'unclassified'),
            waited_secs=_number(row.details, 'waited_secs') or 0.0,
            ended_at=row.created_at,
        )

    @property
    def started_at(self) -> datetime:
        return self.ended_at - timedelta(seconds=self.waited_secs)

    @property
    def group(self) -> str:
        return ' / '.join(part or '-' for part in (self.project_id, self.tier, self.kind))

    @property
    def holds_a_task_slot(self) -> bool:
        return self.kind == 'task' and self.task_id is not None


@dataclass(frozen=True)
class WaitStart:
    store: str
    run_id: str | None
    created_at: datetime


def _tally(details: Mapping[str, object], key: str) -> dict[str, int]:
    value = details.get(key)
    if not isinstance(value, dict):
        return {}
    return {str(name): count for name, count in value.items() if isinstance(count, int) and not isinstance(count, bool)}


def _names(details: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = details.get(key)
    return tuple(str(name) for name in value) if isinstance(value, list) else ()


@dataclass(frozen=True)
class HoldRow:
    """One dispatch_reserve_hold event: the tasks one scheduler tick held back from dispatch."""

    held: int
    tiers: Mapping[str, int]
    task_ids: tuple[str, ...]
    at: datetime

    @classmethod
    def of(cls, data: Mapping[str, object], at: datetime) -> HoldRow:
        task_ids = _names(data, 'task_ids')
        return cls(
            held=_count(data, 'held') or len(task_ids),
            tiers=_tally(data, 'tiers'),
            task_ids=task_ids,
            at=at,
        )


@dataclass(frozen=True)
class SlotWaitRow:
    """One reserve_slot_wait event: the run loop waited for a slot while calls waited on the reserve."""

    waited_secs: float | None
    slots: int | None
    outcome: str | None
    at: datetime

    @classmethod
    def of(cls, data: Mapping[str, object], at: datetime) -> SlotWaitRow:
        return cls(
            waited_secs=_number(data, 'waited_secs'),
            slots=_count(data, 'slots'),
            outcome=_text(data, 'outcome'),
            at=at,
        )


@dataclass(frozen=True)
class InvocationRow:
    """One call on the reserve account, from the invocations table."""

    store: str
    project_id: str
    model: str
    cost_usd: float
    completed_at: datetime

    @property
    def allowance_usd(self) -> float:
        return self.cost_usd * ALLOWANCE_WEIGHTS.get(self.model, 1)


_REPORTED_EVENT_TYPES: Final = (
    AccountEvent.WAIT_STARTED.value,
    AccountEvent.WAIT_ENDED.value,
    AccountEvent.SERVED.value,
    AccountEvent.SCHEDULE_DRIFT.value,
    CAP_HIT,
)


def read_account_events(conn: sqlite3.Connection, store: Store, lower: datetime) -> list[EventRow]:
    marks = ', '.join('?' for _ in _REPORTED_EVENT_TYPES)
    rows = conn.execute(
        'SELECT account_name, event_type, project_id, run_id, details, created_at FROM account_events '
        f'WHERE created_at >= ? AND event_type IN ({marks})',
        (lower.isoformat(), *_REPORTED_EVENT_TYPES),
    ).fetchall()
    return [
        EventRow(store.label, account, event_type, project_id, run_id, _details(details), parse_instant(created_at))
        for account, event_type, project_id, run_id, details, created_at in rows
    ]


def read_invocations(conn: sqlite3.Connection, store: Store, account: str, lower: datetime) -> list[InvocationRow]:
    rows = conn.execute(
        'SELECT project_id, COALESCE(model_id, model), cost_usd, completed_at FROM invocations '
        'WHERE account_name = ? AND completed_at >= ?',
        (account, lower.isoformat()),
    ).fetchall()
    return [
        InvocationRow(store.label, project_id, model, float(cost_usd or 0.0), parse_instant(completed_at))
        for project_id, model, cost_usd, completed_at in rows
    ]


@dataclass(frozen=True)
class SchedulerEvents:
    """The orchestrator's reserve events in one store; a store with no events table has none."""

    holds: tuple[HoldRow, ...]
    slot_waits: tuple[SlotWaitRow, ...]


def has_table(conn: sqlite3.Connection, name: str) -> bool:
    found = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return found is not None


def read_scheduler_events(conn: sqlite3.Connection, lower: datetime) -> SchedulerEvents | None:
    if not has_table(conn, 'events'):
        return None
    types = tuple(event.value for event in OrchestratorEvent)
    rows = conn.execute(
        'SELECT event_type, data, timestamp FROM events WHERE timestamp >= ? AND event_type IN (?, ?)',
        (lower.isoformat(), *types),
    ).fetchall()
    parsed = [(event_type, _details(data), parse_instant(at)) for event_type, data, at in rows]
    return SchedulerEvents(
        holds=tuple(
            HoldRow.of(data, at) for event_type, data, at in parsed if event_type == OrchestratorEvent.DISPATCH_HOLD
        ),
        slot_waits=tuple(
            SlotWaitRow.of(data, at) for event_type, data, at in parsed if event_type == OrchestratorEvent.SLOT_WAIT
        ),
    )


@dataclass(frozen=True)
class StoreReading:
    """Everything the report reads from one store over the reported weeks."""

    store: Store
    configs: tuple[ConfigRow, ...]
    caps: tuple[CapRow, ...]
    drifts: tuple[DriftRow, ...]
    served: tuple[ServedRow, ...]
    invocations: tuple[InvocationRow, ...]
    waits: tuple[WaitRow, ...]
    wait_starts: tuple[WaitStart, ...]
    scheduler: SchedulerEvents | None

    def last_reported(self, before: datetime) -> ConfigRow | None:
        """The newest reserve_config row created before *before*."""
        rows = [row for row in self.configs if row.created_at < before]
        return rows[-1] if rows else None

    def active_in(self, week: Week) -> bool:
        """Whether the store's process reported an active reserve at any point in *week*.

        That is the report standing when the week began, or any report made during it.
        """
        reports = [row for row in self.configs if week.holds(row.created_at)]
        if (standing := self.last_reported(week.start)) is not None:
            reports.append(standing)
        return any(row.active for row in reports)

    @property
    def slots(self) -> int | None:
        """The store's slot count as its reserve_slot_wait rows record it, or None."""
        recorded = [row.slots for row in self.scheduler.slot_waits if row.slots] if self.scheduler else []
        return max(recorded) if recorded else None


def read_store(store: Store, configs: Sequence[ConfigRow], account: str, lower: datetime) -> StoreReading:
    with read_only(store) as conn:
        events = read_account_events(conn, store, lower)
        invocations = read_invocations(conn, store, account, lower)
        scheduler = read_scheduler_events(conn, lower)
    reserve = [row for row in events if row.account == account]
    return StoreReading(
        store=store,
        configs=tuple(configs),
        caps=tuple(CapRow.of(row) for row in reserve if row.event_type == CAP_HIT),
        drifts=tuple(DriftRow.of(row) for row in reserve if row.event_type == AccountEvent.SCHEDULE_DRIFT),
        served=tuple(ServedRow.of(row) for row in reserve if row.event_type == AccountEvent.SERVED),
        invocations=tuple(invocations),
        waits=tuple(WaitRow.of(row) for row in reserve if row.event_type == AccountEvent.WAIT_ENDED),
        wait_starts=tuple(
            WaitStart(row.store, row.run_id, row.created_at)
            for row in reserve
            if row.event_type == AccountEvent.WAIT_STARTED
        ),
        scheduler=scheduler,
    )


def config_rows_of(store: Store) -> list[ConfigRow]:
    with read_only(store) as conn:
        return read_config_rows(conn, store)


# --- the proxy's log ------------------------------------------------------------------------------

_LOG_STAMP: Final = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]')


@dataclass(frozen=True)
class ProxyCounts:
    """Requests the proxy sent to the reserve, per reported week, and where its log begins."""

    first: datetime | None
    per_week: Mapping[datetime, int]

    def count(self, week: Week) -> int:
        return self.per_week.get(week.start, 0)

    @classmethod
    def merged(cls, parts: Sequence[ProxyCounts]) -> ProxyCounts:
        """The counts of every part; the log begins at the earliest stamp of any part."""
        per_week: Counter[datetime] = Counter()
        for part in parts:
            per_week.update(part.per_week)
        return cls(min((part.first for part in parts if part.first is not None), default=None), per_week)


def _log_stamp(line: str) -> datetime | None:
    """A line's leading stamp; the proxy writes host-local time with no zone."""
    match = _LOG_STAMP.match(line)
    if match is None:
        return None
    return datetime.strptime(match.group(1), '%Y-%m-%d %H:%M:%S').astimezone(UTC)


def count_log_file(path: Path, token: re.Pattern[str], weeks: Sequence[Week]) -> ProxyCounts:
    """Count the lines of one log file *token* matches, per week; no line content is kept."""
    first: datetime | None = None
    per_week: Counter[datetime] = Counter()
    with path.open(encoding='utf-8', errors='replace') as log:
        for line in log:
            if first is None:
                first = _log_stamp(line)
            if token.search(line) is None or (at := _log_stamp(line)) is None:
                continue
            per_week.update(week.start for week in weeks if week.holds(at))
    return ProxyCounts(first, per_week)


def count_proxy_requests(
    paths: Sequence[Path], account: str, weeks: Sequence[Week]
) -> tuple[ProxyCounts | None, list[tuple[str, str]]]:
    """Count the selector lines naming *account* as their auth, per week, over every file of the log.

    Returns the counts of the files that could be read (None when none could) and each file that could not.
    """
    token = re.compile(rf'(?<!\S)auth=claude-{re.escape(account)}\.json(?!\S)')
    counted: list[ProxyCounts] = []
    unread: list[tuple[str, str]] = []
    for path in paths:
        try:
            counted.append(count_log_file(path, token, weeks))
        except OSError as exc:
            unread.append((f'proxy log {path}', exc.strerror or str(exc)))
    return (ProxyCounts.merged(counted) if counted else None), unread


def proxy_log_paths() -> list[Path]:
    """The proxy's log: the files it rotated out beside main.log (main-<when>.log), then main.log."""
    current = Path.home() / PROXY_LOG_RELPATH
    return [*sorted(current.parent.glob(f'{current.stem}-*{current.suffix}')), current]


# --- stores --------------------------------------------------------------------------------------


def discover_stores(
    roots: Sequence[Path] | None, stores: Sequence[Path] | None, environ: Mapping[str, str]
) -> list[Store]:
    """Each store named, once: a store reached a second time, by any spelling of its path, keeps its first label."""
    if roots is None:
        roots = [Path(entry.strip()) for entry in environ.get(ROOTS_ENV, '').split(',') if entry.strip()]
    named = [Store(label=str(root), path=project_store(root)) for root in roots]
    named += [Store(label=str(path), path=path) for path in stores or ()]
    found: dict[Path, Store] = {}
    for store in named:
        found.setdefault(store.path.resolve(), store)
    return list(found.values())


# --- rendering -----------------------------------------------------------------------------------


def when(instant: datetime | None) -> str:
    return '-' if instant is None else f'{instant.astimezone(UTC):%Y-%m-%d %H:%M} UTC'


def usd(amount: float) -> str:
    return f'${amount:,.2f}'


def hours(seconds: float) -> str:
    return f'{seconds / 3600:.4g} h'


def plural(count: int, noun: str) -> str:
    return f'{count} {noun}' if count == 1 else f'{count} {noun}s'


# --- --state -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StateVerdict:
    passed: bool
    line: str


def judge_state(store: Store, rows: Sequence[ConfigRow], since: datetime) -> StateVerdict:
    """A store passes when the newest reserve_config row its process reported is active and after *since*."""
    newest = rows[-1] if rows else None
    if newest is None or newest.created_at <= since:
        last = '' if newest is None else f' (last reported {newest.state} at {when(newest.created_at)})'
        return StateVerdict(False, f'{store.label}: no reserve_config row since {when(since)}{last}: {NOT_ACTIVE}')
    if not newest.active:
        return StateVerdict(
            False,
            f'{store.label}: {newest.state} at {when(newest.created_at)} (run {newest.run_id}): {newest.reason}',
        )
    return StateVerdict(
        True,
        f'{store.label}: active at {when(newest.created_at)} (run {newest.run_id}, '
        f'account {newest.account}, releases at {when(newest.release_at)})',
    )


def state_verdict(store: Store, since: datetime) -> StateVerdict:
    try:
        rows = config_rows_of(store)
    except UnreadableStore as exc:
        return StateVerdict(False, f'{store.label}: could not read: {exc}')
    return judge_state(store, rows, since)


def run_state(stores: Sequence[Store], since: datetime) -> int:
    verdicts = [state_verdict(store, since) for store in stores]
    for verdict in verdicts:
        print(verdict.line)
    passed = sum(verdict.passed for verdict in verdicts)
    print(f'{passed} of {len(verdicts)} stores report an active reserve since {when(since)}')
    return 0 if passed == len(verdicts) else STATE_FAILED


# --- wait analysis -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    """A time in which every slot was held by a task waiting on the reserve."""

    start: datetime
    end: datetime
    runs: frozenset[str | None]

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


def sweep(waits: Sequence[WaitRow]) -> Iterator[tuple[datetime, tuple[WaitRow, ...]]]:
    """Each instant at which some wait began or ended, with the waits in progress from then on.

    Only a wait that lasted some time held a slot: one that ended no later than it began is skipped.
    """
    lasted = [(index, wait) for index, wait in enumerate(waits) if wait.started_at < wait.ended_at]
    edges = sorted(
        [(wait.started_at, 1, index) for index, wait in lasted] + [(wait.ended_at, 0, index) for index, wait in lasted]
    )
    active: dict[int, WaitRow] = {}
    for at, group in itertools.groupby(edges, key=lambda edge: edge[0]):
        for _, starts, index in group:
            if starts:
                active[index] = waits[index]
            else:
                active.pop(index, None)
        yield at, tuple(active.values())


def waiting_tasks(active: Iterable[WaitRow]) -> int:
    return len({wait.task_id for wait in active})


def peak_waiting(waits: Sequence[WaitRow]) -> int:
    return max((waiting_tasks(active) for _, active in sweep(waits)), default=0)


def full_periods(waits: Sequence[WaitRow], slots: int) -> list[Period]:
    """The periods in which at least *slots* distinct tasks waited on the reserve at once."""
    periods: list[Period] = []
    opened: tuple[datetime, frozenset[str | None]] | None = None
    for at, active in sweep(waits):
        full = waiting_tasks(active) >= slots
        if full and opened is None:
            opened = (at, frozenset(wait.run_id for wait in active))
        elif not full and opened is not None:
            periods.append(Period(opened[0], at, opened[1]))
            opened = None
    return periods


def after_restart(period: Period, configs: Iterable[ConfigRow]) -> bool:
    """Whether *period* began within AFTER_RESTART of the start of a run holding its waits.

    A run's waits never precede its own reserve_config row, so there is no lower bound: a wait's start
    is its end less a duration rounded to 0.1 s, and may read a few milliseconds before that row.
    """
    return any(
        config.run_id in period.runs and period.start - config.created_at < AFTER_RESTART for config in configs
    )


def unended_starts(starts: Sequence[WaitStart], waits: Sequence[WaitRow], lower: datetime) -> list[WaitStart]:
    """Per run, the latest starts beyond the waits it recorded ending: waits with no recorded end."""
    ended = Counter(wait.run_id for wait in waits if wait.started_at >= lower)
    unended: list[WaitStart] = []
    for run_id, run_starts in itertools.groupby(sorted(starts, key=_run_then_time), key=lambda s: s.run_id):
        ordered = list(run_starts)
        missing = len(ordered) - ended[run_id]
        if missing > 0:
            unended += ordered[-missing:]
    return unended


def _run_then_time(start: WaitStart) -> tuple[str, datetime]:
    return (start.run_id or '', start.created_at)


# --- the weekly report ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalendarChoice:
    calendar: Calendar
    source: str


def choose_calendar(configs: Iterable[ConfigRow]) -> CalendarChoice:
    """The calendar of the newest active reserve_config row in any store, else the defaults."""
    reported = [(row, calendar) for row in configs if (calendar := calendar_of(row)) is not None]
    if not reported:
        return CalendarChoice(DEFAULT_CALENDAR, 'defaults: no store has an active reserve_config row')
    row, calendar = max(reported, key=lambda pair: pair[0].created_at)
    return CalendarChoice(calendar, f'from reserve_config of {row.store} at {when(row.created_at)}')


@dataclass(frozen=True)
class Report:
    """The rows of every readable store, read from *lower* on, and what the report could not read."""

    now: datetime
    choice: CalendarChoice
    weeks: tuple[Week, ...]
    lower: datetime
    readings: tuple[StoreReading, ...]
    proxy: ProxyCounts | None
    unreadable: tuple[tuple[str, str], ...]

    @property
    def account(self) -> str:
        return self.choice.calendar.account

    def caps(self, week: Week) -> list[CapRow]:
        return [cap for reading in self.readings for cap in reading.caps if week.holds(cap.created_at)]

    def drifts(self, week: Week) -> list[DriftRow]:
        return [row for reading in self.readings for row in reading.drifts if week.holds(row.created_at)]

    def invocations(self, week: Week) -> list[InvocationRow]:
        return [
            row for reading in self.readings for row in reading.invocations if week.holds(row.completed_at)
        ]

    def served(self, week: Week) -> list[ServedRow]:
        return [row for reading in self.readings for row in reading.served if week.holds(row.created_at)]

    def waits(self, week: Week) -> list[WaitRow]:
        return [row for reading in self.readings for row in reading.waits if week.holds(row.ended_at)]


def build_report(stores: Sequence[Store], weeks: int, now: datetime) -> Report:
    configs: dict[Store, list[ConfigRow]] = {}
    unreadable: list[tuple[str, str]] = []
    for store in stores:
        try:
            configs[store] = config_rows_of(store)
        except UnreadableStore as exc:
            unreadable.append((store.label, str(exc)))
    choice = choose_calendar(row for rows in configs.values() for row in rows)
    reported = choice.calendar.weeks(weeks, now)
    lower = reported[0].start - SQL_SLACK
    readings: list[StoreReading] = []
    for store, rows in configs.items():
        try:
            readings.append(read_store(store, rows, choice.calendar.account, lower))
        except UnreadableStore as exc:
            unreadable.append((store.label, str(exc)))
    proxy, unread_logs = count_proxy_requests(proxy_log_paths(), choice.calendar.account, reported)
    unreadable += unread_logs
    return Report(now, choice, reported, lower, tuple(readings), proxy, tuple(unreadable))


@dataclass(frozen=True)
class Tally:
    """Calls, their recorded dollars, and how many recorded no cost."""

    calls: int = 0
    usd: float = 0.0
    unknown: int = 0

    def add(self, cost_usd: float | None) -> Tally:
        if cost_usd is None:
            return Tally(self.calls + 1, self.usd, self.unknown + 1)
        return Tally(self.calls + 1, self.usd + cost_usd, self.unknown)

    def __str__(self) -> str:
        unknown = f' ({self.unknown} with no recorded cost)' if self.unknown else ''
        return f'{plural(self.calls, "call")}, {usd(self.usd)}{unknown}'


def tally_by(rows: Iterable[Row], key: Callable[[Row], str], cost: Callable[[Row], float | None]) -> dict[str, Tally]:
    """A tally per key, sorted by key."""
    tallies: dict[str, Tally] = defaultdict(Tally)
    for row in rows:
        tallies[key(row)] = tallies[key(row)].add(cost(row))
    return dict(sorted(tallies.items()))


def render_tallies(heading: str, tallies: Mapping[str, Tally]) -> list[str]:
    if not tallies:
        return [heading, f'  {plural(0, "call")}']
    return [heading, *(f'  {key}: {tally}' for key, tally in tallies.items())]


def render_limit(report: Report, week: Week) -> str:
    """Whether the reserve reached its weekly limit; if not, recorded spend against the estimate."""
    caps = [cap for cap in report.caps(week) if cap.scope is None]
    if caps:
        first = min(caps, key=lambda cap: cap.created_at)
        before = (week.end - first.created_at).total_seconds()
        return (
            f'Limit: the reserve reached its weekly limit at {when(first.created_at)} '
            f'(cap seen by {first.store}), {before / 3600:.1f} h before the reset'
        )
    spent = sum(row.allowance_usd for row in report.invocations(week))
    weights = ', '.join(f'{model} counted x{weight}' for model, weight in ALLOWANCE_WEIGHTS.items())
    so_far = ' so far, the week in progress' if week.in_progress else ''
    return (
        f'Limit: not reached; recorded spend on {report.account} {usd(spent)}{so_far} ({weights}) '
        f'against the ${WEEKLY_LIMIT_ESTIMATE_USD:,} weekly figure, {usd(WEEKLY_LIMIT_ESTIMATE_USD - spent)} left: '
        'an estimate that omits consumers that record no spend'
    )


def render_spend_by_project(report: Report, week: Week) -> list[str]:
    tallies = tally_by(report.invocations(week), key=lambda row: row.project_id, cost=lambda row: row.cost_usd)
    return render_tallies(f'Recorded spend on {report.account} by project (dollars as billed):', tallies)


def render_spend_by_window(report: Report, week: Week) -> list[str]:
    served = tally_by(report.served(week), key=lambda row: row.group, cost=lambda row: row.cost_usd)
    released = tally_by(
        (row for row in report.invocations(week) if row.completed_at >= week.release_at),
        key=lambda row: row.project_id,
        cost=lambda row: row.cost_usd,
    )
    return [
        *render_tallies(
            f'Protected window on {report.account} (reserve_served, by project / tier / kind / role):', served
        ),
        *render_tallies(f'Release window on {report.account} (invocations, by project):', released),
    ]


def render_banners(report: Report, week: Week) -> list[str]:
    resets = sorted({cap.resets_at for cap in report.caps(week) if cap.scope is None and cap.resets_at is not None})
    banners = f'account-level resets at {", ".join(when(reset) for reset in resets)}' if resets else 'none'
    lines = [f'Cap banners on {report.account}: {banners}']
    drifts = report.drifts(week)
    lines += [
        f'Schedule drift: configured {when(row.configured)}, observed {when(row.observed)}, recorded by {row.store}'
        for row in drifts
    ]
    return lines if drifts else [*lines, 'Schedule drift: none']


@dataclass(frozen=True)
class WaitTally:
    waits: int = 0
    seconds: float = 0.0

    def add(self, wait: WaitRow) -> WaitTally:
        return WaitTally(self.waits + 1, self.seconds + wait.waited_secs)

    def __str__(self) -> str:
        return f'{plural(self.waits, "wait")}, {hours(self.seconds)}'


def wait_tallies(waits: Iterable[WaitRow], key: Callable[[WaitRow], str]) -> dict[str, WaitTally]:
    tallies: dict[str, WaitTally] = defaultdict(WaitTally)
    for wait in waits:
        tallies[key(wait)] = tallies[key(wait)].add(wait)
    return dict(sorted(tallies.items()))


def render_wait_tallies(heading: str, tallies: Mapping[str, WaitTally]) -> list[str]:
    return [heading, *(f'  {key}: {tally}' for key, tally in tallies.items())] if tallies else [heading, '  0 waits']


def render_slots_held(waits: Sequence[WaitRow], slots: int | None, configs: Sequence[ConfigRow]) -> str:
    task_waits = [wait for wait in waits if wait.holds_a_task_slot]
    peak = plural(peak_waiting(task_waits), 'waiting task')
    if slots is None:
        return f'peak {peak} against a slot count not recorded; every slot held: not known without a slot count'
    periods = full_periods(task_waits, slots)
    held = f'every slot held {plural(len(periods), "time")}'
    if periods:
        restarted = sum(after_restart(period, configs) for period in periods)
        held += (
            f' for {hours(sum(period.seconds for period in periods))}, '
            f'{restarted} of them within {hours(AFTER_RESTART.total_seconds())} of a restart'
        )
    return f'peak {peak} against {plural(slots, "slot")}; {held}'


def render_store_waits(report: Report, reading: StoreReading, week: Week) -> str:
    label = reading.store.label
    if not reading.active_in(week):
        return f'{label}: {NOT_ACTIVE}'
    waits = [wait for wait in reading.waits if week.holds(wait.ended_at)]
    unended = [
        start
        for start in unended_starts(reading.wait_starts, reading.waits, report.lower)
        if week.holds(start.created_at)
    ]
    return (
        f'{label}: {plural(len(waits), "wait")}; {render_slots_held(waits, reading.slots, reading.configs)}; '
        f'{plural(len(unended), "wait")} with no recorded end'
    )


def render_waits(report: Report, week: Week) -> list[str]:
    waits = report.waits(week)
    return [
        *render_wait_tallies(
            f'Reserve waits on {report.account} (reserve_wait_ended, by project / tier / kind):',
            wait_tallies((wait for wait in waits if not wait.unclassified), key=lambda wait: wait.group),
        ),
        *render_wait_tallies(
            'Unclassified waits (by store and process):',
            wait_tallies(
                (wait for wait in waits if wait.unclassified),
                key=lambda wait: f'{wait.store} run {wait.run_id}',
            ),
        ),
        'Waits per store (every slot held: distinct waiting tasks >= slots; a restart: '
        'the reserve_config row of the run holding the waits):',
        *(f'  {render_store_waits(report, reading, week)}' for reading in report.readings),
    ]


def render_tier_ticks(holds: Sequence[HoldRow]) -> str:
    tiers: Counter[str] = Counter()
    for hold in holds:
        tiers.update(hold.tiers)
    return ', '.join(f'{tier} {count}' for tier, count in sorted(tiers.items())) or '-'


def render_holds(holds: Sequence[HoldRow]) -> str:
    ticks = f'{plural(len(holds), "tick")} held tasks back'
    if not holds:
        return ticks
    distinct = {task_id for hold in holds for task_id in hold.task_ids}
    return (
        f'{ticks}, {plural(len(distinct), "distinct task")}, largest hold {max(hold.held for hold in holds)}, '
        f'task-ticks by tier: {render_tier_ticks(holds)}'
    )


def render_slot_waits(waits: Sequence[SlotWaitRow]) -> str:
    counted = plural(len(waits), 'slot wait')
    if not waits:
        return counted
    waited = [wait.waited_secs for wait in waits if wait.waited_secs is not None]
    slots = max((wait.slots for wait in waits if wait.slots), default=None)
    outcomes = Counter(wait.outcome or '-' for wait in waits)
    return (
        f'{counted}, total {hours(sum(waited))}, longest {hours(max(waited, default=0.0))}, '
        f'slots {slots or "not recorded"}, '
        f'outcomes: {", ".join(f"{outcome} {count}" for outcome, count in sorted(outcomes.items()))}'
    )


def render_store_scheduler(reading: StoreReading, week: Week) -> str:
    label = reading.store.label
    if not reading.active_in(week):
        return f'{label}: {NOT_ACTIVE}'
    if reading.scheduler is None:
        return f'{label}: records no scheduler events'
    holds = [hold for hold in reading.scheduler.holds if week.holds(hold.at)]
    waits = [wait for wait in reading.scheduler.slot_waits if week.holds(wait.at)]
    return f'{label}: {render_holds(holds)}; {render_slot_waits(waits)}'


def render_scheduler(report: Report, week: Week) -> list[str]:
    return [
        'Scheduler signals per store (dispatch_reserve_hold ticks; reserve_slot_wait):',
        *(f'  {render_store_scheduler(reading, week)}' for reading in report.readings),
    ]


def render_proxy(report: Report, week: Week) -> str:
    heading = f'Interactive proxy requests to {report.account}'
    proxy = report.proxy
    if proxy is None:
        return f'{heading}: not counted, the proxy log could not be read'
    if proxy.first is None or week.end <= proxy.first:
        return f'{heading}: the log does not cover this week (it starts at {when(proxy.first)})'
    counted = plural(proxy.count(week), 'request')
    if week.start < proxy.first:
        return f'{heading}: {counted}, partial: the log starts at {when(proxy.first)}'
    return f'{heading}: {counted}'


def render_week(report: Report, week: Week) -> list[str]:
    progress = ', in progress' if week.in_progress else ''
    return [
        '',
        f'== Week {when(week.start)} to {when(week.end)}, release at {when(week.release_at)}{progress} ==',
        render_limit(report, week),
        *render_spend_by_project(report, week),
        *render_banners(report, week),
        *render_spend_by_window(report, week),
        *render_waits(report, week),
        *render_scheduler(report, week),
        render_proxy(report, week),
    ]


def render_store_state(report: Report, reading: StoreReading) -> str:
    """What the store's process last reported about its reserve."""
    label = reading.store.label
    row = reading.last_reported(report.now)
    if row is None:
        return f'{label}: {NOT_ACTIVE}'
    reported = f'(run {row.run_id}, reported {when(row.created_at)})'
    if row.active:
        return f'{label}: active {reported}'
    return f'{label}: {row.state} {reported}: {row.reason}'


def render_header(report: Report) -> list[str]:
    calendar = report.choice.calendar
    return [
        f'Allowance reserve report: {len(report.weeks)} week(s) to {when(report.now)}',
        f'Calendar: reserve {calendar.account}, weekly reset {calendar.weekly_reset_text()} UTC, '
        f'release {calendar.release_hours} h before it; {report.choice.source}',
        'Stores (the reserve each process last reported):',
        *(f'  {render_store_state(report, reading)}' for reading in report.readings),
        *(f'  {consumer}: not recorded (keeps no store)' for consumer in NOT_RECORDED),
        *(f'Could not read {label}: {error}' for label, error in report.unreadable),
    ]


def run_report(stores: Sequence[Store], weeks: int) -> int:
    report = build_report(stores, weeks, datetime.now(UTC))
    lines = render_header(report)
    for week in report.weeks:
        lines += render_week(report, week)
    print('\n'.join(lines))
    return 0


# --- entry point ---------------------------------------------------------------------------------


def _aware_instant(text: str) -> datetime:
    try:
        instant = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(f'{text!r} has no UTC offset')
    return instant.astimezone(UTC)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f'must be at least 1, got {value}')
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weeks', type=_positive_int, help=f'weeks to report, newest last (default {DEFAULT_WEEKS})')
    parser.add_argument('--state', action='store_true', help='print only the state each store last reported')
    parser.add_argument('--since', type=_aware_instant, help='with --state: an ISO instant with a UTC offset')
    parser.add_argument('--project-root', type=Path, action='append', help=f'a project root (default ${ROOTS_ENV})')
    parser.add_argument('--store', type=Path, action='append', help='a store that belongs to no project')
    args = parser.parse_args(argv)
    if args.state and args.since is None:
        parser.error('--state needs --since')
    if args.since is not None and not args.state:
        parser.error('--since is used only with --state')
    if args.state and args.weeks is not None:
        parser.error('--weeks is not used with --state')
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    stores = discover_stores(args.project_root, args.store, os.environ)
    if not stores:
        print(f'no stores: pass --project-root or --store, or set {ROOTS_ENV}', file=sys.stderr)
        return USAGE_ERROR
    if args.state:
        return run_state(stores, args.since)
    return run_report(stores, args.weeks or DEFAULT_WEEKS)


if __name__ == '__main__':
    sys.exit(main())
