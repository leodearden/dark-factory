"""Hold the running loop's clock so an asyncio deadline counts from a state the test reached.

While held, I/O and ``call_soon`` callbacks still run, so a subprocess keeps
being driven; only timers stop coming due. Wait for the precondition off-loop
(``asyncio.to_thread``): ``asyncio.sleep`` is itself a timer and never completes
while held. A deadline set inside the block must be awaited inside it. A held
clock can be stepped forward with ``step_held_loop_clock``, which returns once
every timer it made due has run.

Contrast ``shared/src/shared/testing_virtual_clock.py``, which JUMPS the clock
whenever the loop idles instead of holding it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Iterator


class HeldClock:
    """Reads the value *base* had at construction until released, then resumes from it."""

    def __init__(self, base: Callable[[], float]) -> None:
        self._base = base
        self._held_at = base()
        self._lag: float | None = None

    def __call__(self) -> float:
        if self._lag is None:
            return self._held_at
        return self._base() - self._lag

    def release(self) -> None:
        if self._lag is None:
            self._lag = self._base() - self._held_at

    def advance(self, seconds: float) -> None:
        """Move the held reading *seconds* forward; it stays held there."""
        if seconds < 0:
            raise ValueError(f'a held clock only steps forward, but was asked to advance by {seconds!r} seconds')
        if self._lag is not None:
            raise RuntimeError(
                f'cannot advance a released clock by {seconds!r} seconds: it runs at its base rate again',
            )
        self._held_at += seconds


@contextlib.contextmanager
def held_loop_clock() -> Iterator[Callable[[], None]]:
    """Hold the running loop's ``time()`` for the block; yields the release callable.

    Exit restores the loop's own clock by deleting the instance override, so a
    loop that already carries one (a nested hold included) is refused.
    """
    loop = asyncio.get_running_loop()
    if 'time' in vars(loop):
        raise RuntimeError(
            f'held_loop_clock needs the loop\'s own time(), but {loop!r} already has '
            f'an instance-level override {vars(loop)["time"]!r}'
        )
    clock = HeldClock(loop.time)
    loop.time = clock
    try:
        yield clock.release
    finally:
        del loop.time


async def step_held_loop_clock(seconds: float) -> None:
    """Step the running loop's held clock *seconds* forward; returns once every timer it made due has run.

    Every timer due at the new reading pops in the same loop iteration as the
    marker scheduled for that reading, and the marker wakes this coroutine only
    in a later iteration.
    """
    loop = asyncio.get_running_loop()
    clock = vars(loop).get('time')
    if not isinstance(clock, HeldClock):
        raise RuntimeError(
            f'step_held_loop_clock needs a clock held by held_loop_clock, but {loop!r} reads its time from {loop.time!r}',
        )
    clock.advance(seconds)
    stepped = loop.create_future()
    loop.call_at(clock(), stepped.set_result, None)
    await stepped
