"""Holds a filesystem call aimed directly inside private_roots_dir() in its worker thread
until the test releases it, so a test can cancel a leg mid-call (task 12088)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar
from unittest import mock

from _orch_helpers import wait_responsive

from orchestrator.pytest_temp_root import private_roots_dir

HOLD_TIMEOUT_SECS = 30.0
LEG_STEP_TIMEOUT_SECS = 15.0

_T = TypeVar('_T')


class Hold:
    """A held call as the test's event loop sees it: awaitable entry and finish, and its release."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._entered = asyncio.Event()
        self._finished = asyncio.Event()
        self._released = threading.Event()

    def release(self) -> None:
        self._released.set()

    async def entered(self) -> None:
        await wait_responsive(self._entered.wait(), timeout=LEG_STEP_TIMEOUT_SECS, label='a held call under the private roots dir to enter')

    async def finished(self) -> None:
        await wait_responsive(self._finished.wait(), timeout=LEG_STEP_TIMEOUT_SECS, label='a held call under the private roots dir to finish')

    def run_held(self, target: Path, call: Callable[[], _T]) -> _T:
        self._loop.call_soon_threadsafe(self._entered.set)
        try:
            if not self._released.wait(HOLD_TIMEOUT_SECS):
                raise AssertionError(f'the held call on {target} was not released within {HOLD_TIMEOUT_SECS:g}s')
            return call()
        finally:
            self._loop.call_soon_threadsafe(self._finished.set)


@contextlib.contextmanager
def held_under_private_roots(
    module: ModuleType, name: str, *, unless: Callable[[Path], bool] = lambda _: False,
) -> Iterator[Hold]:
    """Patch ``module.name`` so a call whose first argument lies directly in the roots
    dir waits for release, unless *unless* exempts that path; every other call passes
    straight through. Leaving the block releases every held call."""
    real = getattr(module, name)
    roots = private_roots_dir()
    hold = Hold(asyncio.get_running_loop())

    def held(target: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(target, (str, os.PathLike)) or Path(target).parent != roots or unless(Path(target)):
            return real(target, *args, **kwargs)
        return hold.run_held(Path(target), lambda: real(target, *args, **kwargs))

    with mock.patch.object(module, name, held):
        try:
            yield hold
        finally:
            hold.release()
