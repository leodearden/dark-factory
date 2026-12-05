"""Await a condition polled off-loop, raced against the run whose side effects should make it true.

Pairs with ``_held_loop_clock.py``: while the loop clock is held ``asyncio.sleep``
never completes, so the condition is polled in a worker thread and the loop stays
free to drive the run's I/O.

The poll's real-time deadline, ``HANG_TRIPWIRE_SECS``, is a hang tripwire and never
a verdict: under a held clock the run's own deadline cannot fire, so a run that
never meets the condition would otherwise hang until the per-test timeout.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

import pytest

HANG_TRIPWIRE_SECS = 60.0
_POLL_SECS = 0.01

_Found = TypeVar('_Found')


@pytest.mark.timing(reason='a hang tripwire: a held loop clock stops the run deadline that would end the wait')
def _poll(condition: Callable[[], _Found | None], abandon: threading.Event, what: str) -> _Found | None:
    """*condition*'s first non-None value, or None once *abandon* is set."""
    deadline = time.monotonic() + HANG_TRIPWIRE_SECS
    while not abandon.is_set():
        found = condition()
        if found is not None:
            return found
        if time.monotonic() >= deadline:
            raise AssertionError(f'gave up after {HANG_TRIPWIRE_SECS}s waiting until {what}')
        abandon.wait(_POLL_SECS)
    return None


async def await_off_loop(condition: Callable[[], _Found | None], run: asyncio.Future[Any], *, what: str) -> _Found:
    """*condition*'s first non-None value while *run* is still pending; *run* ending first fails, naming its outcome.

    A still-pending *run* is left to the caller, neither awaited nor cancelled.
    """
    abandon = threading.Event()
    waiter = asyncio.ensure_future(asyncio.to_thread(_poll, condition, abandon, what))
    try:
        await asyncio.wait({run, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        abandon.set()
    found = await waiter
    if found is None or run.done():
        raise AssertionError(f'the run ended with {await run!r} before {what}')
    return found
