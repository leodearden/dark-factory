#!/usr/bin/env python3
"""The weekly allowance-reserve report and the --state predicate, read-only over each project's runs.db.

The contract is plans/allowance-reserve-by-account-prd.md §6.6-6.7. The script runs under the
system interpreter with the standard library only, so it keeps its own copies of the producers'
event names, the store path and the default calendar; scripts/tests/test_allowance_reserve_report.py
pins every copy to its owner.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time
from enum import StrEnum
from pathlib import Path
from typing import Final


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
WEEKDAYS: Final = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')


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


def open_read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise UnreadableStore(f'no such file: {path}')
    try:
        conn = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)
        conn.execute('SELECT 1 FROM account_events LIMIT 1').fetchall()
    except (sqlite3.Error, OSError) as exc:
        raise UnreadableStore(str(exc)) from exc
    return conn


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


def config_rows_of(store: Store) -> list[ConfigRow]:
    conn = open_read_only(store.path)
    try:
        return read_config_rows(conn, store)
    except (sqlite3.Error, ValueError) as exc:
        raise UnreadableStore(str(exc)) from exc
    finally:
        conn.close()


# --- stores --------------------------------------------------------------------------------------


def discover_stores(
    roots: Sequence[Path] | None, stores: Sequence[Path] | None, environ: Mapping[str, str]
) -> list[Store]:
    if roots is None:
        roots = [Path(entry.strip()) for entry in environ.get(ROOTS_ENV, '').split(',') if entry.strip()]
    found = [Store(label=str(root), path=project_store(root)) for root in roots]
    found += [Store(label=str(path), path=path) for path in stores or ()]
    return found


# --- rendering -----------------------------------------------------------------------------------


def when(instant: datetime | None) -> str:
    return '-' if instant is None else f'{instant.astimezone(UTC):%Y-%m-%d %H:%M} UTC'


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
    return 0


if __name__ == '__main__':
    sys.exit(main())
