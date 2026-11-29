"""Plans the one-time seed of the first-eligible table.

plans/priority-at-later-gates-prd.md §6.2: tasks that predate the table are
stamped once from the oldest evidence that still follows their first
eligibility, so a seeded stamp under-ages a task.  The one accepted over-age
is §6.2's exception: a task that went ``done`` or ``cancelled`` and came back
before the seed takes its first dispatch from that earlier life.

- A task was a candidate before its first dispatch, so its first
  ``lock_acquired`` or ``task_started`` event, across all runs, follows its
  first eligibility.
- A pending candidate holds a watchdog anchor, taken at its first candidacy;
  a pending task dispatched before (a re-pend, including start-up step 2d's)
  ages from its first dispatch when that is older than its anchor.
- An in-progress, review or merge-deferred task has been dispatched, so it
  ages from its first dispatch; failing that, ``updatedAt`` is a last write.
- A blocked task ages from its first dispatch only: being blocked does not
  prove it was ever eligible (a dependent of a cancelled parent is blocked
  undispatched), so its ``updatedAt`` is no evidence.
- A deferred task is hand-carried and ages from its own enqueue, and a pending
  task with neither an anchor nor a dispatch has not been a candidate yet:
  neither is seeded.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shared.task_statuses import TaskStatus

from orchestrator.eligibility_clock import SeededStamp, SeedSource
from orchestrator.event_store import EventType
from orchestrator.strict_event_reads import BUSY_TIMEOUT_SECS, EventReadError

DISPATCH_PROVEN_STATUSES = frozenset({
    TaskStatus.IN_PROGRESS, TaskStatus.REVIEW, TaskStatus.MERGE_DEFERRED,
})
DISPATCHED_STATUSES = DISPATCH_PROVEN_STATUSES | {TaskStatus.BLOCKED}

_DISPATCH_EVENTS = (EventType.lock_acquired, EventType.task_started)


def seed_stamps(
    anchors: Mapping[str, datetime],
    tasks: Iterable[Mapping[str, Any]],
    first_dispatch: Mapping[str, datetime],
) -> dict[str, SeededStamp]:
    stamps: dict[str, SeededStamp] = {}
    for task in tasks:
        tid = str(task.get('id', ''))
        if not tid:
            continue
        stamp = _stamp_for(tid, task, anchors, first_dispatch)
        if stamp is not None:
            stamps[tid] = stamp
    return stamps


def _stamp_for(
    tid: str,
    task: Mapping[str, Any],
    anchors: Mapping[str, datetime],
    first_dispatch: Mapping[str, datetime],
) -> SeededStamp | None:
    status = task.get('status')
    dispatched = first_dispatch.get(tid)
    if status == TaskStatus.PENDING:
        return _earliest(anchors.get(tid), dispatched)
    if status not in DISPATCHED_STATUSES:
        return None
    if dispatched is not None:
        return SeededStamp(dispatched, SeedSource.DISPATCH_EVENT)
    if status not in DISPATCH_PROVEN_STATUSES:
        return None
    updated = _parse_instant(task.get('updatedAt'))
    return None if updated is None else SeededStamp(updated, SeedSource.UPDATED_AT)


def _earliest(anchor: datetime | None, dispatched: datetime | None) -> SeededStamp | None:
    if dispatched is not None and (anchor is None or dispatched < anchor):
        return SeededStamp(dispatched, SeedSource.DISPATCH_EVENT)
    return None if anchor is None else SeededStamp(anchor, SeedSource.ELIGIBILITY_ANCHOR)


def _parse_instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def first_dispatches(db_path: str | os.PathLike[str]) -> dict[str, datetime]:
    """Every task's earliest dispatch event, across every run; raises :class:`EventReadError` when the store cannot say.

    Read strictly, as orchestrator/src/orchestrator/strict_event_reads.py
    reads: the seed is once per project, so an unreadable history must fail
    it rather than read as "no task was ever dispatched".
    """
    uri = f'{Path(db_path).resolve().as_uri()}?mode=ro'
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_SECS)) as conn:
            rows = conn.execute(
                'SELECT task_id, timestamp FROM events '
                'WHERE event_type IN (?, ?) AND task_id IS NOT NULL',
                tuple(event_type.value for event_type in _DISPATCH_EVENTS),
            ).fetchall()
    except sqlite3.Error as exc:
        raise EventReadError(
            f'first_eligible seed: cannot read dispatch history from {db_path}: {exc}',
        ) from exc
    earliest: dict[str, datetime] = {}
    for task_id, timestamp in rows:
        instant = _parse_instant(timestamp)
        if not task_id or instant is None:
            continue
        held = earliest.get(task_id)
        if held is None or instant < held:
            earliest[task_id] = instant
    return earliest
