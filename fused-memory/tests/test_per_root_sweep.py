"""The periodic per-root sweep loop: every root in order, a failing root logged, then the interval."""

from __future__ import annotations

import asyncio
import logging

import pytest

from fused_memory.utils.per_root_sweep import run_per_root_sweep

_LOG = logging.getLogger('test_per_root_sweep')


class _OnePass:
    """An injected sleep that records its interval and ends the loop, so no wall clock runs."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_the_loop_sweeps_every_root_in_order_then_sleeps_the_interval() -> None:
    swept: list[str] = []

    async def sweep(root: str) -> tuple[int, ...]:
        swept.append(root)
        return ()

    sleep = _OnePass()
    with pytest.raises(asyncio.CancelledError):
        await run_per_root_sweep(
            sweep, ['/a', '/b', '/c'], interval_secs=42.0, log=_LOG, failure_label='sweep_failed', sleep=sleep,
        )

    assert swept == ['/a', '/b', '/c']
    assert sleep.slept == [42.0]


@pytest.mark.asyncio
async def test_a_failing_root_is_logged_under_its_label_and_the_other_roots_are_still_swept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    swept: list[str] = []

    async def sweep(root: str) -> tuple[int, ...]:
        swept.append(root)
        if root == '/b':
            raise RuntimeError('store unreadable under /b')
        return ()

    caplog.set_level(logging.ERROR, logger=_LOG.name)
    with pytest.raises(asyncio.CancelledError):
        await run_per_root_sweep(
            sweep, ['/a', '/b', '/c'], interval_secs=1.0, log=_LOG, failure_label='sweep_failed', sleep=_OnePass(),
        )

    assert swept == ['/a', '/b', '/c']
    [failure] = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert failure.getMessage() == 'sweep_failed: project_root=/b'
    assert failure.exc_info is not None
