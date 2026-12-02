"""Escalate a remote host whose task-verify lane keeps running without its kept build directory.

PRD ``plans/task-verify-lanes-prd.md`` §5 C9.  Per host, consecutive degraded
remote results form a streak; at its thresholds the alarm files under the
host's sentinel, and a healthy result clears it.  The alarm only escalates:
a degraded lane still returns correct verdicts, so nothing here benches a
host or changes a verdict.  The escalation queue is bound late, and an
unbound alarm only counts.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from escalation.categories import EscalationCategory
from escalation.models import Escalation

from orchestrator.born_at_l2 import BornAtL2Alarm, file_deduped_born_at_l2

if TYPE_CHECKING:
    from escalation.queue import EscalationQueue

    from orchestrator.verify import VerifyResult

logger = logging.getLogger(__name__)

DEGRADED_LANE_SENTINEL_PREFIX = '__task_verify_lane_degraded__'
L1_STREAK = 2
L2_STREAK = 10
REFILE_EVERY = 2
_ROLE = 'orchestrator-verify-host-monitor'


def degraded_lane_sentinel(host: str) -> str:
    """The task id every degraded-lane record for *host* is filed under."""
    return f'{DEGRADED_LANE_SENTINEL_PREFIX}{host}'


def lane_degraded(result: VerifyResult) -> bool:
    """Lane-configured, yet nothing was kept: a throwaway fallback, a dropped or
    recreated build directory, or the first run in a new lane."""
    return bool(result.host_lane or result.host_lane_note) and not result.host_lane_kept


@dataclass(frozen=True)
class _Streak:
    """One host's consecutive degraded results, with the most recent lane notes."""

    count: int = 0
    notes: tuple[str, ...] = ()

    def extended(self, result: VerifyResult) -> _Streak:
        note = f'lane={result.host_lane or "throwaway"} note={result.host_lane_note or "none"}'
        return _Streak(self.count + 1, (*self.notes, note)[-L2_STREAK:])

    def check_due(self) -> bool:
        threshold = L2_STREAK if self.count >= L2_STREAK else L1_STREAK
        return self.count >= threshold and (self.count - threshold) % REFILE_EVERY == 0


_Section = Callable[['EscalationQueue'], None]


class DegradedLaneAlarm:
    """Per-host degraded-lane streaks, and the escalations they file and clear."""

    def __init__(self) -> None:
        self._streaks: dict[str, _Streak] = {}
        self._checked: set[str] = set()
        self._lock = asyncio.Lock()
        self._queue: EscalationQueue | None = None

    def bind_queue(self, queue: EscalationQueue) -> None:
        self._queue = queue

    async def observe(self, host: str, result: VerifyResult) -> None:
        """Count *result* toward *host*'s streak, and file or clear its alarm when a check is due.

        Never raises: a queue failure is logged, so a verdict is never affected.
        """
        if lane_degraded(result):
            streak = self._streaks.get(host, _Streak()).extended(result)
            self._streaks[host] = streak
            if streak.check_due():
                await self._run(host, functools.partial(_ensure_filed, host=host, streak=streak))
            return
        ended = self._streaks.pop(host, _Streak())
        if ended.count < L1_STREAK and host in self._checked:
            return
        self._checked.discard(host)
        if await self._run(host, functools.partial(_resolve_pending, host=host)):
            self._checked.add(host)

    async def _run(self, host: str, section: _Section) -> bool:
        """Run *section* against the bound queue off the event loop, in arrival order;
        whether it ran to completion."""
        queue = self._queue
        if queue is None:
            return False
        async with self._lock:
            return await _finish_in_thread(functools.partial(_completed, section, queue, host))


async def _finish_in_thread(work: Callable[[], bool]) -> bool:
    """Run *work* in a worker thread and wait for it to return, even when cancelled.

    A cancel is re-raised only once the thread is done, so a lock held around
    this call is never released while the thread still touches the queue.
    """
    worker = asyncio.ensure_future(asyncio.to_thread(work))
    cancelled = False
    while not worker.done():
        try:
            await asyncio.wait({worker})
        except asyncio.CancelledError:
            cancelled = True
    completed = worker.result()
    if cancelled:
        raise asyncio.CancelledError
    return completed


def _completed(section: _Section, queue: EscalationQueue, host: str) -> bool:
    """Run *section*; whether it ran to completion.  A failure is logged, never raised."""
    try:
        section(queue)
    except Exception:
        logger.warning(
            'Degraded-lane alarm for %s (%s) could not reach the escalation queue',
            host, degraded_lane_sentinel(host), exc_info=True,
        )
        return False
    return True


def _ensure_filed(queue: EscalationQueue, *, host: str, streak: _Streak) -> None:
    """Below L2_STREAK, an L1 unless any record is pending; from it, an L2 that supersedes any L1."""
    pending = queue.get_by_task(degraded_lane_sentinel(host), status='pending')
    if streak.count >= L2_STREAK:
        _ensure_l2(queue, host, streak, pending)
    elif not pending:
        _file_l1(queue, host, streak)


def _ensure_l2(
    queue: EscalationQueue, host: str, streak: _Streak, pending: list[Escalation],
) -> None:
    l2 = next((record for record in pending if record.level == 2), None)
    if l2 is None:
        l2 = file_deduped_born_at_l2(
            queue, _l2_alarm(host),
            summary=_summary(host, streak), detail=_detail(host, streak),
            event_store=None, filing_claimant_run_id=None,
        )
    if l2 is None:
        return
    for record in pending:
        if record.level == 1:
            queue.resolve(
                record.id,
                f'superseded by {l2.id}: lane on {host} degraded for {streak.count} '
                'consecutive remote verifies',
                resolved_by=_ROLE, resolution_class='benign',
            )


def _l2_alarm(host: str) -> BornAtL2Alarm:
    sentinel = degraded_lane_sentinel(host)
    return BornAtL2Alarm(
        root_cause=sentinel,
        task_id=sentinel,
        role=_ROLE,
        category=EscalationCategory.INFRA_ISSUE,
        suggested_action=_suggested_action(host),
        created_reason='task-verify-lane-degraded',
    )


def _file_l1(queue: EscalationQueue, host: str, streak: _Streak) -> None:
    sentinel = degraded_lane_sentinel(host)
    queue.submit(Escalation(
        id=queue.make_id(sentinel),
        task_id=sentinel,
        agent_role=_ROLE,
        severity='blocking',
        level=1,
        category=EscalationCategory.INFRA_ISSUE,
        summary=_summary(host, streak),
        detail=_detail(host, streak),
        suggested_action=_suggested_action(host),
    ))


def _resolve_pending(queue: EscalationQueue, *, host: str) -> None:
    for record in queue.get_by_task(degraded_lane_sentinel(host), status='pending'):
        queue.resolve(
            record.id,
            f'A remote task verify on {host!r} kept its build directory again, or lanes '
            'are off there; the degraded-lane alarm has cleared.',
            resolved_by=_ROLE, resolution_class='benign',
        )


def _summary(host: str, streak: _Streak) -> str:
    return (
        f'Task-verify lane on {host!r} degraded for {streak.count} consecutive remote verifies'
    )


def _detail(host: str, streak: _Streak) -> str:
    notes = '\n'.join(f'  - {note}' for note in streak.notes)
    return (
        f'Host: {host}\n'
        f'Consecutive degraded remote verifies: {streak.count}\n'
        f'Most recent lane results, oldest first:\n{notes}\n'
        '\n'
        f'Task verifies on {host!r} are not keeping their build directory between runs, '
        'so each one pays a cold build.  Verdicts are still correct: a degraded verify '
        'runs from a throwaway worktree or a fresh lane.\n'
        '\n'
        f'This alarm clears on its own at the next remote verify on {host!r} that keeps '
        'its build directory, or reports no lane because lanes are off.  Closed while the '
        f'lane is still degraded, it is filed again within {REFILE_EVERY} further degraded '
        f'results; from {L2_STREAK} consecutive degraded results it is filed at level 2.\n'
        '\n'
        f"Inspect the lanes on {host!r}: orchestrator verify-lanes status --config <host yaml>\n"
        f"Clear their kept state:      orchestrator verify-lanes reset --config <host yaml>"
    )


def _suggested_action(host: str) -> str:
    return (
        f'On {host!r}, run `orchestrator verify-lanes status --config <host yaml>` and fix '
        'what it shows (lane root marker, disk space, a lane held by a live process); '
        '`orchestrator verify-lanes reset --config <host yaml>` clears kept state.'
    )
