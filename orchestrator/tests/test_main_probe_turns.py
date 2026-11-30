"""MainProbeTurns: at most ``limit()`` detached main-health probes run at once.

Driven through the one public seam, ``MainProbeTurns().run(probe, *, limit)``,
with every probe parked on its own asyncio Event. Nothing reads the limiter's
internals and nothing waits on the wall clock: "has not entered" is observed
after the loop has been yielded to, never by timing out.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from _orch_helpers import wait_responsive

from orchestrator.main_probe_turns import MainProbeTurns


async def _settle() -> None:
    """Yield to the loop enough times for any runnable task to reach its next await."""
    for _ in range(10):
        await asyncio.sleep(0)


class _Probes:
    """Runs on one MainProbeTurns. Each probe logs its entry, parks until
    released, logs its exit and returns its own label."""

    def __init__(self, limit: Callable[[], int]) -> None:
        self.turns = MainProbeTurns()
        self.limit = limit
        self.log: list[str] = []
        self.entered: dict[str, asyncio.Event] = {}
        self.release: dict[str, asyncio.Event] = {}
        self.tasks: dict[str, asyncio.Task[str]] = {}

    def start(self, label: str) -> asyncio.Task[str]:
        self.entered[label] = asyncio.Event()
        self.release[label] = asyncio.Event()
        task = asyncio.create_task(self.turns.run(lambda: self._probe(label), limit=self.limit))
        self.tasks[label] = task
        return task

    async def _probe(self, label: str) -> str:
        self.log.append(f'enter {label}')
        self.entered[label].set()
        await self.release[label].wait()
        self.log.append(f'leave {label}')
        return label

    def has_entered(self, label: str) -> bool:
        return self.entered[label].is_set()

    async def wait_entered(self, label: str) -> None:
        await wait_responsive(self.entered[label].wait(), label=f'probe {label} entered')

    async def finish(self, label: str) -> str:
        self.release[label].set()
        return await wait_responsive(self.tasks[label], label=f'probe {label} finished')

    async def cancel(self, label: str) -> None:
        self.tasks[label].cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_responsive(self.tasks[label], label=f'probe {label} cancelled')


async def _answer() -> int:
    return 42


class TestLimitBoundsConcurrentProbes:
    @pytest.mark.asyncio
    async def test_limit_one_runs_probes_one_at_a_time_in_arrival_order(self) -> None:
        probes = _Probes(limit=lambda: 1)
        for label in ('first', 'third', 'second'):
            probes.start(label)
            await _settle()

        await probes.wait_entered('first')
        assert not probes.has_entered('third')
        assert not probes.has_entered('second')

        assert await probes.finish('first') == 'first'
        await probes.wait_entered('third')
        await _settle()
        assert not probes.has_entered('second')

        await probes.finish('third')
        await probes.wait_entered('second')
        await probes.finish('second')
        assert probes.log == [
            'enter first', 'leave first',
            'enter third', 'leave third',
            'enter second', 'leave second',
        ]

    @pytest.mark.asyncio
    async def test_limit_two_runs_two_probes_at_once_and_queues_the_third(self) -> None:
        probes = _Probes(limit=lambda: 2)
        for label in ('a', 'b', 'c'):
            probes.start(label)

        await probes.wait_entered('a')
        await probes.wait_entered('b')
        await _settle()
        assert not probes.has_entered('c')

        await probes.finish('b')
        await probes.wait_entered('c')
        await probes.finish('a')
        await probes.finish('c')


class TestLimitIsReadAtEveryArrivalAndDeparture:
    @pytest.mark.asyncio
    async def test_a_raised_limit_admits_the_queued_run_at_the_next_arrival(self) -> None:
        cell = [1]
        probes = _Probes(limit=lambda: cell[0])
        probes.start('holder')
        await probes.wait_entered('holder')
        probes.start('queued')
        await _settle()
        assert not probes.has_entered('queued')

        cell[0] = 2
        probes.start('third')
        await probes.wait_entered('queued')
        await _settle()
        assert not probes.tasks['holder'].done()
        assert not probes.has_entered('third')

        for label in ('holder', 'queued', 'third'):
            await probes.finish(label)

    @pytest.mark.asyncio
    async def test_a_lowered_limit_holds_the_queued_run_at_the_next_departure(self) -> None:
        cell = [2]
        probes = _Probes(limit=lambda: cell[0])
        for label in ('a', 'b', 'queued'):
            probes.start(label)
        await probes.wait_entered('a')
        await probes.wait_entered('b')

        cell[0] = 1
        await probes.finish('a')
        await _settle()
        assert not probes.has_entered('queued')

        await probes.finish('b')
        await probes.wait_entered('queued')
        await probes.finish('queued')


class TestCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_a_queued_run_consumes_no_turn_and_keeps_the_order(self) -> None:
        probes = _Probes(limit=lambda: 1)
        for label in ('holder', 'cancelled', 'next', 'last'):
            probes.start(label)
        await probes.wait_entered('holder')
        await _settle()

        await probes.cancel('cancelled')
        await probes.finish('holder')
        await probes.wait_entered('next')
        await _settle()
        assert not probes.has_entered('last')

        await probes.finish('next')
        await probes.wait_entered('last')
        await probes.finish('last')
        assert probes.log == [
            'enter holder', 'leave holder',
            'enter next', 'leave next',
            'enter last', 'leave last',
        ]

    @pytest.mark.asyncio
    async def test_cancelling_a_running_probe_hands_its_turn_to_the_next_waiter(self) -> None:
        probes = _Probes(limit=lambda: 1)
        probes.start('running')
        probes.start('waiting')
        await probes.wait_entered('running')
        await _settle()
        assert not probes.has_entered('waiting')

        await probes.cancel('running')
        await probes.wait_entered('waiting')
        assert await probes.finish('waiting') == 'waiting'
        assert probes.log == ['enter running', 'enter waiting', 'leave waiting']


class TestOutcome:
    @pytest.mark.asyncio
    async def test_run_returns_the_probe_value_and_releases_its_turn(self) -> None:
        turns = MainProbeTurns()
        assert await turns.run(_answer, limit=lambda: 1) == 42
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1), label='the released turn admits the next probe',
        ) == 42

    @pytest.mark.asyncio
    async def test_run_reraises_the_probe_error_and_releases_its_turn(self) -> None:
        turns = MainProbeTurns()

        async def failing_probe() -> int:
            raise RuntimeError('main probe failed')

        with pytest.raises(RuntimeError, match='main probe failed'):
            await turns.run(failing_probe, limit=lambda: 1)
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1), label='the released turn admits the next probe',
        ) == 42


class TestLimitInvariant:
    @pytest.mark.asyncio
    async def test_a_limit_below_one_is_rejected_and_the_probe_never_runs(self) -> None:
        turns = MainProbeTurns()
        entered: list[str] = []

        async def probe() -> int:
            entered.append('probe')
            return 0

        with pytest.raises(ValueError, match=r'limit must be >= 1.*limit=0'):
            await turns.run(probe, limit=lambda: 0)
        assert entered == []
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1), label='the released turn admits the next probe',
        ) == 42
