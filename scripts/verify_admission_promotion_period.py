#!/usr/bin/env python3
"""Print a project's verify-admission promotion period: the p95 task-leg admission wait, rounded up to the hour.

The value is ``verify_admission_priority_age_secs``
(plans/priority-at-later-gates-prd.md D9). The measurement rule is
plans/priority-at-later-gates-prd.evidence/measure.md Item 1. Read every
``verify_admission_plan`` event whose timestamp is in [start, end + 1 day),
where start = end - days. Count each leg of a ``task``-role plan whose
``arrived_at`` is in [start, end) and whose ``granted_at`` is set. Its wait is
granted_at - arrived_at, not the ``waited_secs`` field. The p95 is linear
interpolation, rounded up to the whole hour. The runs.db is opened read-only.

  verify_admission_promotion_period.py --db data/orchestrator/runs.db [--days 14] [--end ISO]
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# Copied from orchestrator/src/orchestrator/event_store.py::EventType.verify_admission_plan, not
# imported: scripts/tests run under `uv run --project shared`, which installs no orchestrator.
PLAN_EVENT_TYPE = 'verify_admission_plan'
TASK_ROLE = 'task'
BACKGROUND_ROLE = 'background'
SECS_PER_HOUR = 3600
DEFAULT_DAYS = 14.0
ROW_GRACE = timedelta(days=1)
CONFIG_KEY = 'verify_admission_priority_age_secs'


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime

    def holds(self, instant: datetime, *, grace: timedelta = timedelta(0)) -> bool:
        return self.start <= instant < self.end + grace


def window_ending(end: datetime, *, days: float) -> Window:
    return Window(start=end - timedelta(days=days), end=end)


@dataclass(frozen=True)
class Sample:
    waits: tuple[float, ...]
    background_legs: int
    ungranted_legs: int


def _at(iso: str) -> datetime:
    parsed = datetime.fromisoformat(iso)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _plan_payloads(db_path: Path, window: Window) -> Iterator[dict[str, Any]]:
    conn = sqlite3.connect(f'{db_path.resolve().as_uri()}?mode=ro', uri=True)
    try:
        rows = conn.execute(
            'SELECT timestamp, data FROM events WHERE event_type = ? ORDER BY id', (PLAN_EVENT_TYPE,),
        ).fetchall()
    finally:
        conn.close()
    for timestamp, data in rows:
        if window.holds(_at(timestamp), grace=ROW_GRACE):
            yield json.loads(data)


def load_task_waits(db_path: Path, window: Window) -> Sample:
    waits: list[float] = []
    background = ungranted = 0
    for payload in _plan_payloads(db_path, window):
        legs = [leg for leg in payload.get('legs') or () if window.holds(_at(leg['arrived_at']))]
        if payload.get('role') == BACKGROUND_ROLE:
            background += len(legs)
            continue
        if payload.get('role') != TASK_ROLE:
            continue
        for leg in legs:
            if leg.get('granted_at') is None:
                ungranted += 1
                continue
            waits.append((_at(leg['granted_at']) - _at(leg['arrived_at'])).total_seconds())
    return Sample(waits=tuple(waits), background_legs=background, ungranted_legs=ungranted)


def p95(values: Sequence[float]) -> float:
    """The linear-interpolation 95th percentile (numpy's 'linear'); one value is its own p95."""
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method='inclusive')[94]


def promotion_period(p95_secs: float) -> int:
    return math.ceil(p95_secs / SECS_PER_HOUR) * SECS_PER_HOUR


def _report(db_path: Path, window: Window) -> int:
    sample = load_task_waits(db_path, window)
    span = f'[{window.start.isoformat()}, {window.end.isoformat()})'
    if not sample.waits:
        print(f'{db_path}: no task-role legs granted with arrival in {span}; no period to print')
        return 1
    raw = p95(sample.waits)
    print(f'{db_path}: task-role legs granted with arrival in {span}')
    print(
        f'n={len(sample.waits)} (excluded: {sample.background_legs} background legs, '
        f'{sample.ungranted_legs} task legs never granted)',
    )
    print(f'p95 wait (linear interpolation): {raw:.1f} s')
    print(f'{CONFIG_KEY}: {promotion_period(raw)}')
    return 0


def _end_instant(value: str) -> datetime:
    try:
        return _at(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'expected an ISO-8601 instant, got {value!r}') from exc


def _positive_days(value: str) -> float:
    days = float(value)
    if not days > 0:
        raise argparse.ArgumentTypeError(f'expected a positive number of days, got {value!r}')
    return days


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--db', type=Path, required=True, metavar='PATH')
    parser.add_argument('--days', type=_positive_days, default=DEFAULT_DAYS)
    parser.add_argument('--end', type=_end_instant, default=None, metavar='ISO')
    args = parser.parse_args(argv)
    end = args.end if args.end is not None else datetime.now(UTC)
    try:
        return _report(args.db, window_ending(end, days=args.days))
    except sqlite3.OperationalError as exc:
        print(f'{args.db}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
