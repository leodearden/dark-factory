"""Plans the one-time seed of the first-eligible table.

plans/priority-at-later-gates-prd.md §6.2: tasks that predate the table are
stamped once from the oldest evidence that still follows their first
eligibility, so a seeded stamp can only under-age a task, never over-age it.

- A pending candidate holds a watchdog anchor, taken at its first candidacy.
- A dispatched task was a candidate before its first dispatch, so its first
  ``lock_acquired`` or ``task_started`` event, across all runs, follows its
  first eligibility; failing those, ``updatedAt`` is a last write.
- A deferred task is hand-carried and ages from its own enqueue, and a pending
  task without an anchor has not been a candidate yet: neither is seeded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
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
    first_dispatch: Callable[[str], datetime | None],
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
    first_dispatch: Callable[[str], datetime | None],
) -> SeededStamp | None:
    status = task.get('status')
    if status == TaskStatus.PENDING:
        anchor = anchors.get(tid)
        return None if anchor is None else SeededStamp(anchor, SeedSource.ELIGIBILITY_ANCHOR)
    if status not in DISPATCHED_STATUSES:
        return None
    dispatched = first_dispatch(tid)
    if dispatched is not None:
        return SeededStamp(dispatched, SeedSource.DISPATCH_EVENT)
    updated = _parse_instant(task.get('updatedAt'))
    return None if updated is None else SeededStamp(updated, SeedSource.UPDATED_AT)


def _parse_instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def first_dispatch_reader(
    event_store: EventStore | None,
) -> Callable[[str], datetime | None]:
    """The earliest dispatch event of a task, across every run."""

    def first_dispatch(task_id: str) -> datetime | None:
        if event_store is None:
            return None
        instants = [
            instant
            for event_type in _DISPATCH_EVENTS
            for row in event_store.fetch_events_by_type_all_runs(event_type, task_id=task_id)
            if (instant := _parse_instant(row.get('timestamp'))) is not None
        ]
        return min(instants, default=None)

    return first_dispatch
