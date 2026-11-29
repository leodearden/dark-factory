"""Plans the one-time seed of the first-eligible table.

plans/priority-at-later-gates-prd.md §6.2: tasks that predate the table are
stamped once from the oldest evidence that still follows their first
eligibility, so a seeded stamp can only under-age a task, never over-age it.

- A task was a candidate before its first dispatch, so its first
  ``lock_acquired`` or ``task_started`` event, across all runs, follows its
  first eligibility.
- A pending candidate holds a watchdog anchor, taken at its first candidacy;
  a pending task dispatched before (a re-pend, including start-up step 2d's)
  ages from its first dispatch when that is older than its anchor.
- A dispatched task ages from its first dispatch; failing that, ``updatedAt``
  is a last write.
- A deferred task is hand-carried and ages from its own enqueue, and a pending
  task with neither an anchor nor a dispatch has not been a candidate yet:
  neither is seeded.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from shared.task_statuses import TaskStatus

from orchestrator.eligibility_clock import SeededStamp, SeedSource
from orchestrator.event_store import EventStore, EventType

DISPATCHED_STATUSES = frozenset({
    TaskStatus.IN_PROGRESS, TaskStatus.REVIEW,
    TaskStatus.MERGE_DEFERRED, TaskStatus.BLOCKED,
})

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


def first_dispatches(event_store: EventStore | None) -> dict[str, datetime]:
    """Every task's earliest dispatch event, across every run."""
    earliest: dict[str, datetime] = {}
    if event_store is None:
        return earliest
    for event_type in _DISPATCH_EVENTS:
        for row in event_store.fetch_events_by_type_all_runs(event_type):
            tid = row.get('task_id')
            instant = _parse_instant(row.get('timestamp'))
            if not tid or instant is None:
                continue
            held = earliest.get(tid)
            if held is None or instant < held:
                earliest[tid] = instant
    return earliest
