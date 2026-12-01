"""The merger waits here, before its look-ahead pop, for the verifier to dispatch the item it just queued.

The decision is what the item's successors stack on (its chain tip when it
chained), or None. It is published at dispatch or, for a dispatch that
reserved a chain, by its verify task once the build returns and its chain
and tested tree are on the entry; if that task ends first, the decision is
None. The contract is ``plans/deep-merge-ahead-prd.md`` (dispatch contract).
"""
from __future__ import annotations

import asyncio
import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class HoldEnded:
    """A hold that is over, with its successor base (None when no dispatch decided)."""

    successor_base: str | None


class LookaheadHold:
    """Pending successor-base decisions, keyed by the held item's request id."""

    def __init__(self) -> None:
        self._decisions: dict[str, asyncio.Future[str | None]] = {}

    def hold(self, request_id: str) -> None:
        """Register a pending decision for *request_id*."""
        if request_id in self._decisions:
            raise ValueError(f'look-ahead hold already registered for {request_id}')
        self._decisions[request_id] = asyncio.get_running_loop().create_future()

    def decide(self, request_id: str, successor_base: str | None) -> None:
        """Publish what *request_id*'s successors stack on; a no-op when nothing holds it."""
        decision = self._decisions.get(request_id)
        if decision is not None and not decision.done():
            decision.set_result(successor_base)

    def decide_on_exit(self, request_id: str, task: asyncio.Future[Any] | None) -> None:
        """Decide None on *request_id*'s current hold if *task* ends first.

        No *task* has ended already, so its hold is decided None at once and a
        merger is never left waiting on a task that does not exist. The hold
        registered now is captured, so a later hold for the same id is never
        decided by this *task*; a no-op when nothing holds it.
        """
        decision = self._decisions.get(request_id)
        if decision is None:
            return
        if task is None:
            self.decide(request_id, None)
            return

        def _undecided_at_exit(_task: asyncio.Future[Any]) -> None:
            if not decision.done():
                decision.set_result(None)

        task.add_done_callback(_undecided_at_exit)

    def is_held(self, request_id: str) -> bool:
        return request_id in self._decisions

    def release_all(self) -> None:
        """Decide None for every pending hold (lane stop)."""
        for request_id in list(self._decisions):
            self.decide(request_id, None)

    async def wait(
        self,
        request_id: str,
        *,
        alive: asyncio.Future,
        wake: asyncio.Future | None = None,
    ) -> HoldEnded | None:
        """Wait until *request_id*'s hold ends: decided, or undecided once
        *alive* (the verifier) has finished; an unheld id has ended already.

        Returns None, with the hold still standing, when *wake* finished first.
        """
        decision = self._decisions.get(request_id)
        if decision is None:
            return HoldEnded(None)
        watched = {decision, alive} if wake is None else {decision, alive, wake}
        try:
            await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            self._decisions.pop(request_id, None)
            raise
        if not (decision.done() or alive.done()):
            return None
        self._decisions.pop(request_id, None)
        return HoldEnded(decision.result() if decision.done() else None)
