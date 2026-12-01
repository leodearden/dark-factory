"""Bounds how many DETACHED merge-lane main-health probes run at once.

Design: plans/verify-oversubscription-control-prd.md §10.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')


def _checked_limit(limit: int) -> int:
    if limit < 1:
        raise ValueError(f'deferred main-probe limit must be >= 1: limit={limit!r}')
    return limit


@dataclass(frozen=True, eq=False)
class _Waiter:
    seq: int
    limit: Callable[[], int]
    turn: asyncio.Future[None]


class MainProbeTurns:
    """Probe turns granted in arrival order while fewer than ``limit()`` are held.

    Loop-confined: every call must come from the one event loop that runs the
    probes. The limit is read at every arrival and departure, so a reloaded
    value applies to the very next grant.
    """

    def __init__(self) -> None:
        self._queued: dict[int, _Waiter] = {}
        self._holding: set[int] = set()
        self._seq = itertools.count()

    async def run(
        self, probe: Callable[[], Awaitable[T]], *, limit: Callable[[], int], label: str,
    ) -> T:
        """Wait for a turn, then await ``probe()`` while holding it.

        *label* names the probe (the merge lane passes its task id) when it
        has to wait.
        """
        waiter = _Waiter(
            seq=next(self._seq),
            limit=limit,
            turn=asyncio.get_running_loop().create_future(),
        )
        self._queued[waiter.seq] = waiter
        try:
            limit_value = _checked_limit(limit())
            self._dispatch(limit_value)
            if not waiter.turn.done():
                logger.info(
                    'main-health probe for %s waits for a turn: running=%d '
                    'queued_ahead=%d limit=%d',
                    label, len(self._holding), len(self._queued) - 1, limit_value,
                )
            await waiter.turn
            return await probe()
        finally:
            self._leave(waiter)

    def _leave(self, waiter: _Waiter) -> None:
        # The single exit: a waiter still queued just leaves; one already
        # granted, even if cancelled before it resumed, hands its turn on.
        if self._queued.pop(waiter.seq, None) is not None:
            return
        if waiter.seq in self._holding:
            self._holding.discard(waiter.seq)
            self._dispatch(_checked_limit(waiter.limit()))

    def _dispatch(self, limit: int) -> None:
        while self._queued and len(self._holding) < limit:
            waiter = self._queued.pop(next(iter(self._queued)))
            if waiter.turn.done():
                continue
            self._holding.add(waiter.seq)
            waiter.turn.set_result(None)
