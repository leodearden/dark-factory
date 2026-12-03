"""What one trip of a non-halting pause detector files, and when it files nothing.

A trip files a level-1 record on the detector's trip sentinel unless a pending
L1 of the same category is already open there (a category-scoped
``has_open_l1`` dedup). The trips that dedup suppresses are counted, and a
burst of them inside the window files one distinct record on the streak
sentinel, so a detector that keeps tripping while its first record stays open
is still heard (plans/scheduler-pause-halt-retirement-prd.md §6 invariant 5;
INV-4). A filed trip opens a new record, so it restarts that count: a streak
only ever counts the trips one open record suppressed. The gate only decides;
the consumer builds and submits the Escalation.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from escalation.categories import require_registered_category
from shared.storm_counter import StormCounter

if TYPE_CHECKING:
    from escalation.queue import EscalationQueue


class TripFiling(StrEnum):
    TRIP = 'trip'
    STREAK = 'streak'
    SUPPRESSED = 'suppressed'


@dataclass(frozen=True)
class TripEscalationSpec:
    sentinel: str
    streak_sentinel: str
    category: str

    def __post_init__(self) -> None:
        require_registered_category(self.category)


@dataclass(frozen=True)
class TripVerdict:
    filing: TripFiling
    suppressed_in_window: int
    spec: TripEscalationSpec

    @property
    def task_id(self) -> str | None:
        """The sentinel this verdict files against; None when the trip is suppressed."""
        match self.filing:
            case TripFiling.TRIP:
                return self.spec.sentinel
            case TripFiling.STREAK:
                return self.spec.streak_sentinel
            case TripFiling.SUPPRESSED:
                return None


class TripEscalationGate:
    """Judges each trip against the queue; never awaits, so judge-then-submit is atomic on a loop."""

    def __init__(
        self,
        spec: TripEscalationSpec,
        *,
        time_provider: Callable[[], float] = time.monotonic,
    ) -> None:
        self._spec = spec
        self._now = time_provider
        self._suppressed = StormCounter(time_provider)

    @property
    def spec(self) -> TripEscalationSpec:
        return self._spec

    def judge(
        self,
        queue: EscalationQueue,
        *,
        streak_threshold: int,
        window_seconds: float,
    ) -> TripVerdict:
        if streak_threshold < 1:
            raise ValueError(
                f'streak_threshold={streak_threshold!r} must be >= 1: it is how '
                'many suppressed trips inside the window file one streak record.'
            )
        spec = self._spec
        if not queue.has_open_l1(spec.sentinel, category=spec.category):
            self._suppressed = StormCounter(self._now)
            return TripVerdict(TripFiling.TRIP, suppressed_in_window=0, spec=spec)
        summary = self._suppressed.record(
            threshold=streak_threshold, window_seconds=window_seconds,
        )
        if summary is None or queue.has_open_l1(spec.streak_sentinel, category=spec.category):
            return TripVerdict(
                TripFiling.SUPPRESSED,
                suppressed_in_window=self._suppressed.prune(window_seconds),
                spec=spec,
            )
        return TripVerdict(TripFiling.STREAK, suppressed_in_window=summary['count'], spec=spec)
