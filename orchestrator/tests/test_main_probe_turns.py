"""MainProbeTurns: at most ``limit()`` detached main-health probes run at once.

Driven through the one public seam, ``MainProbeTurns().run(probe, *, limit, label)``,
with every probe parked on its own asyncio Event. Nothing reads the limiter's
internals and nothing waits on the wall clock: "has not entered" is observed
after the loop has been yielded to, never by timing out.
"""

from __future__ import annotations

import asyncio
import logging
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
        task = asyncio.create_task(
            self.turns.run(lambda: self._probe(label), limit=self.limit, label=label),
        )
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

    @pytest.mark.asyncio
    async def test_a_run_granted_but_cancelled_before_it_resumes_hands_its_turn_on(self) -> None:
        probes = _Probes(limit=lambda: 1)

        async def holder() -> str:
            probes.start('granted')
            probes.start('third')
            await _settle()
            return 'holder'

        # The holder runs in this test's own task, so its departure grants the
        # next turn and the cancel below lands in the same step, before 'granted'
        # has resumed to take it.
        assert await probes.turns.run(holder, limit=probes.limit, label='holder') == 'holder'
        await probes.cancel('granted')

        await probes.wait_entered('third')
        assert not probes.has_entered('granted')
        await probes.finish('third')
        assert probes.log == ['enter third', 'leave third']

    @pytest.mark.asyncio
    async def test_a_queued_run_cancelled_as_the_holder_departs_is_skipped_without_a_leak(
        self,
    ) -> None:
        cancel_at_next_read: list[str] = []

        def limit() -> int:
            # Read by the departing holder just before it hands its turn on, so
            # the cancelled run is still queued when the turn is handed out.
            for label in cancel_at_next_read:
                probes.tasks[label].cancel()
            cancel_at_next_read.clear()
            return 1

        probes = _Probes(limit=limit)
        probes.start('holder')
        await probes.wait_entered('holder')
        probes.start('cancelled')
        probes.start('next')
        await _settle()

        cancel_at_next_read.append('cancelled')
        await probes.finish('holder')
        await probes.wait_entered('next')
        with pytest.raises(asyncio.CancelledError):
            await wait_responsive(probes.tasks['cancelled'], label='probe cancelled cancelled')
        assert not probes.has_entered('cancelled')

        probes.start('last')
        await _settle()
        assert not probes.has_entered('last'), 'the skipped run must not leak a second turn'
        await probes.finish('next')
        await probes.wait_entered('last')
        await probes.finish('last')


class TestWaitLog:
    @pytest.mark.asyncio
    async def test_a_waiting_probe_is_logged_by_label_with_the_queue_ahead_of_it(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.INFO, logger='orchestrator.main_probe_turns')
        probes = _Probes(limit=lambda: 1)
        probes.start('holder')
        await probes.wait_entered('holder')
        probes.start('task-7')
        probes.start('task-9')
        await _settle()

        waits = [r.getMessage() for r in caplog.records if 'waits for a turn' in r.getMessage()]
        assert waits == [
            'main-health probe for task-7 waits for a turn: running=1 queued_ahead=0 limit=1',
            'main-health probe for task-9 waits for a turn: running=1 queued_ahead=1 limit=1',
        ]

        for label in ('holder', 'task-7', 'task-9'):
            await probes.finish(label)


class TestOutcome:
    @pytest.mark.asyncio
    async def test_run_returns_the_probe_value_and_releases_its_turn(self) -> None:
        turns = MainProbeTurns()
        assert await turns.run(_answer, limit=lambda: 1, label='answer') == 42
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1, label='answer'),
            label='the released turn admits the next probe',
        ) == 42

    @pytest.mark.asyncio
    async def test_run_reraises_the_probe_error_and_releases_its_turn(self) -> None:
        turns = MainProbeTurns()

        async def failing_probe() -> int:
            raise RuntimeError('main probe failed')

        with pytest.raises(RuntimeError, match='main probe failed'):
            await turns.run(failing_probe, limit=lambda: 1, label='failing')
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1, label='answer'),
            label='the released turn admits the next probe',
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
            await turns.run(probe, limit=lambda: 0, label='probe')
        assert entered == []
        assert await wait_responsive(
            turns.run(_answer, limit=lambda: 1, label='answer'),
            label='the released turn admits the next probe',
        ) == 42
