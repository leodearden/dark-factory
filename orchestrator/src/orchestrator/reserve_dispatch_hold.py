"""Whether the allowance reserve holds a task back from dispatch, and one tick's holds as an event.

plans/allowance-reserve-by-account-prd.md §6.4 with the 2026-11-17 amendment:
the scheduler does not start a task whose agent calls the usage gate would
refuse now. A task's class comes only from
:func:`orchestrator.reserve_work_class.task_work_class`, so an operator pin is
admitted and an automatic pin is judged by its base tier.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TypeAlias

from shared.account_reserve import ReserveRefusal, WorkClass

from orchestrator.reserve_work_class import task_work_class
from orchestrator.task_priority import TaskPriorityLookup

__all__ = [
    'DISPATCH_ROLE',
    'QUERY_WARNING_INTERVAL_SECS',
    'QueryWarningThrottle',
    'ReserveHold',
    'ReserveHoldTick',
    'ReserveRefusalQuery',
    'dispatch_work_class',
    'query_warnings',
    'reserve_hold',
    'reserve_refusal',
]

logger = logging.getLogger(__name__)

ReserveRefusalQuery: TypeAlias = Callable[[WorkClass], ReserveRefusal | None]
"""Would the usage gate refuse a caller of this class now; the refusal, or None."""

DISPATCH_ROLE = 'dispatch'

QUERY_WARNING_INTERVAL_SECS: float = 180.0
"""Least time between two WARNINGs for a raising reserve query (harness.py::_PAUSED_IDLE_LOG_SECS)."""


@dataclass
class QueryWarningThrottle:
    """Whether a raising reserve query is due a WARNING now: at most one per *interval*."""

    interval: float = QUERY_WARNING_INTERVAL_SECS
    clock: Callable[[], float] = time.monotonic
    warned_at: float | None = None

    def due(self) -> bool:
        now = self.clock()
        if self.warned_at is not None and now - self.warned_at < self.interval:
            return False
        self.warned_at = now
        return True


query_warnings = QueryWarningThrottle()


def dispatch_work_class(
    *, project_id: str | None, task_id: str, lookup: TaskPriorityLookup | None, own_priority: object,
) -> WorkClass:
    """*task_id*'s class now, as the scheduler asks about it before starting it."""
    return task_work_class(
        project_id=project_id, task_id=task_id, role=DISPATCH_ROLE,
        lookup=lookup, own_priority=own_priority,
    )()


@dataclass(frozen=True)
class ReserveHold:
    """A task held back from dispatch until the reserve's *release_at*."""

    task_id: str
    tier: str
    release_at: datetime


def reserve_refusal(query: ReserveRefusalQuery | None, work_class: WorkClass) -> ReserveRefusal | None:
    """*query*'s refusal of *work_class* now, or None.

    The single guard that keeps the reserve question from raising into
    dispatch: a missing query, a raising one, or one answering anything but a
    :class:`ReserveRefusal` refuses nothing. That fails open, since the gate
    still refuses the task's calls when they are made. A raise is a WARNING
    with its traceback at most once per :data:`query_warnings` interval, and
    DEBUG in between, so a broken gate cannot flood the log every tick.
    """
    if query is None:
        return None
    try:
        refused = query(work_class)
    except Exception:
        if query_warnings.due():
            logger.warning(
                'Allowance reserve query raised: dispatch holds nothing back; '
                'the gate still refuses at call time', exc_info=True,
            )
        else:
            logger.debug(
                'Allowance reserve query raised again (WARNING throttled to one per %.0fs)',
                query_warnings.interval,
            )
        return None
    return refused if isinstance(refused, ReserveRefusal) else None


def reserve_hold(query: ReserveRefusalQuery | None, work_class: WorkClass) -> ReserveHold | None:
    """The hold *query* puts on *work_class*'s task now, or None; total (:func:`reserve_refusal`).

    *work_class* is a task's class (:func:`dispatch_work_class`), which names
    its task and tier; a class naming neither is never held.
    """
    if work_class.task_id is None or work_class.tier is None:
        return None
    refused = reserve_refusal(query, work_class)
    if refused is None:
        return None
    return ReserveHold(task_id=work_class.task_id, tier=work_class.tier, release_at=refused.release_at)


@dataclass(frozen=True)
class ReserveHoldTick:
    """The distinct tasks one scheduler tick held back, sorted by task id; never empty."""

    holds: tuple[ReserveHold, ...]

    @classmethod
    def of(cls, holds: Mapping[str, ReserveHold]) -> ReserveHoldTick | None:
        if not holds:
            return None
        return cls(tuple(sorted(holds.values(), key=lambda hold: hold.task_id)))

    @property
    def release_at(self) -> datetime:
        return min(hold.release_at for hold in self.holds)

    def event_data(self) -> dict[str, object]:
        """The ``dispatch_reserve_hold`` event's data (event_store.py::EventType)."""
        return {
            'held': len(self.holds),
            'tiers': dict(Counter(hold.tier for hold in self.holds)),
            'task_ids': [hold.task_id for hold in self.holds],
            'release_at': self.release_at.isoformat(),
        }
