"""``SlotLease``: a slot's idempotent release of its locks and permit, and the slot-ended signal."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import pytest
from _orch_helpers import wait_responsive

from orchestrator.slot_lease import SlotLease

pytestmark = pytest.mark.asyncio

TASK = 'task-7'


class _RecordingScheduler:
    """Satisfies the lease's lock releaser and records every lock release."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def release(self, task_id: str, *, requeued: bool = False) -> None:
        self.calls.append((task_id, requeued))


class _RaisingScheduler(_RecordingScheduler):
    def release(self, task_id: str, *, requeued: bool = False) -> None:
        super().release(task_id, requeued=requeued)
        raise RuntimeError(f'lock release failed for {task_id}')


async def free_permits(sem: asyncio.Semaphore) -> int:
    """How many permits *sem* can hand out now, counted by taking and returning them."""
    taken = 0
    while not sem.locked():
        await sem.acquire()
        taken += 1
    for _ in range(taken):
        sem.release()
    return taken


async def _claimed(task_id: str, scheduler: _RecordingScheduler, pool: asyncio.Semaphore) -> SlotLease:
    await pool.acquire()
    return SlotLease(task_id, scheduler, pool)


def _completes_without_suspending(coro: Coroutine[Any, Any, None]) -> bool:
    try:
        coro.send(None)
    except StopIteration:
        return True
    coro.close()
    return False


@pytest.fixture
def scheduler() -> _RecordingScheduler:
    return _RecordingScheduler()


@pytest.fixture
def pool() -> asyncio.Semaphore:
    return asyncio.Semaphore(3)


async def test_a_holding_lease_returns_one_permit_and_releases_its_locks_once(
    scheduler: _RecordingScheduler, pool: asyncio.Semaphore,
) -> None:
    lease = await _claimed(TASK, scheduler, pool)
    assert lease.task_id == TASK
    assert not lease.released
    assert await free_permits(pool) == 2

    assert lease.release(requeued=True) is True
    assert await free_permits(pool) == 3
    assert scheduler.calls == [(TASK, True)]
    assert lease.released

    assert lease.release(requeued=False) is False
    assert await free_permits(pool) == 3
    assert scheduler.calls == [(TASK, True)]


class TestSlotEndedSignal:

    async def test_the_waiter_wakes_after_the_permit_is_returned_and_the_locks_released(
        self, scheduler: _RecordingScheduler,
    ) -> None:
        pool = asyncio.Semaphore(1)
        lease = await _claimed(TASK, scheduler, pool)
        seen: list[tuple[bool, list[tuple[str, bool]]]] = []

        async def waiter() -> None:
            await lease.wait_released()
            seen.append((pool.locked(), list(scheduler.calls)))

        waiting = asyncio.create_task(waiter())
        for _ in range(3):
            await asyncio.sleep(0)
        assert not waiting.done()

        lease.release(requeued=False)
        await wait_responsive(waiting, label='the slot-ended waiter wakes')

        assert seen == [(False, [(TASK, False)])]

    async def test_waiting_on_a_released_lease_returns_at_once(
        self, scheduler: _RecordingScheduler, pool: asyncio.Semaphore,
    ) -> None:
        lease = await _claimed(TASK, scheduler, pool)
        assert not _completes_without_suspending(lease.wait_released())

        lease.release(requeued=False)

        assert _completes_without_suspending(lease.wait_released())


class TestLockReleaseFailure:

    async def test_a_raising_lock_release_still_returns_the_permit_and_sets_the_signal(self) -> None:
        scheduler = _RaisingScheduler()
        pool = asyncio.Semaphore(1)
        lease = await _claimed(TASK, scheduler, pool)

        with pytest.raises(RuntimeError, match='lock release failed'):
            lease.release(requeued=False)

        assert lease.released
        assert await free_permits(pool) == 1
        assert _completes_without_suspending(lease.wait_released())
