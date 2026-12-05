"""Tests for _held_loop_clock: a loop clock that stands still until released."""

from __future__ import annotations

import asyncio
import time

import pytest
from _held_loop_clock import HeldClock, held_loop_clock, step_held_loop_clock


def _fake_base(start: float) -> tuple[list[float], HeldClock]:
    now = [start]
    return now, HeldClock(lambda: now[0])


def test_a_held_clock_reads_the_held_value_while_its_base_advances():
    now, clock = _fake_base(100.0)
    now[0] = 250.0
    assert clock() == 100.0


def test_release_resumes_from_the_held_value_at_the_base_rate():
    now, clock = _fake_base(100.0)
    now[0] = 250.0
    clock.release()
    assert clock() == 100.0, 'release must resume from the held value, not jump to the base'
    now[0] += 7.0
    assert clock() == 107.0, 'after release the clock must advance at the base rate'


def test_a_second_release_does_not_reset_the_lag():
    now, clock = _fake_base(100.0)
    now[0] = 250.0
    clock.release()
    now[0] += 7.0
    before = clock()
    clock.release()
    assert clock() == before == 107.0


def test_advance_moves_the_held_reading_forward_and_it_stays_held():
    now, clock = _fake_base(100.0)
    clock.advance(7.5)
    assert clock() == 107.5
    now[0] = 250.0
    assert clock() == 107.5, 'an advanced clock must stay held at its new reading while its base moves on'


def test_advancing_by_zero_leaves_the_reading_unchanged():
    _now, clock = _fake_base(100.0)
    clock.advance(0)
    assert clock() == 100.0


def test_a_negative_advance_is_refused_naming_the_seconds():
    _now, clock = _fake_base(100.0)
    with pytest.raises(ValueError, match=r'-2\.5'):
        clock.advance(-2.5)
    assert clock() == 100.0


def test_advancing_a_released_clock_is_refused():
    _now, clock = _fake_base(100.0)
    clock.release()
    with pytest.raises(RuntimeError, match='released'):
        clock.advance(1.0)


@pytest.mark.asyncio
@pytest.mark.timing(reason='stepping the held loop clock past a timer is the behaviour under test')
async def test_a_step_runs_every_timer_it_made_due_before_returning():
    loop = asyncio.get_running_loop()
    fired: list[str] = []
    with held_loop_clock() as release:
        start = loop.time()
        handles = (loop.call_later(6, fired.append, 'six'), loop.call_later(9, fired.append, 'nine'))
        try:
            await step_held_loop_clock(7.5)
            assert fired == ['six'], (
                'a step to +7.5 must have run the +6 timer, and only it, by the time it returns'
            )
            assert loop.time() - start == 7.5
        finally:
            for handle in handles:
                handle.cancel()
            release()


@pytest.mark.asyncio
async def test_stepping_with_no_hold_in_force_is_refused():
    with pytest.raises(RuntimeError, match='held_loop_clock'):
        await step_held_loop_clock(1)


@pytest.mark.asyncio
async def test_a_deadline_set_while_held_survives_a_real_stall_past_its_budget():
    with held_loop_clock() as release:
        never = asyncio.get_running_loop().create_future()
        waiter = asyncio.ensure_future(asyncio.wait_for(never, timeout=0.05))
        await asyncio.to_thread(time.sleep, 0.2)
        for _ in range(5):
            await asyncio.sleep(0)
        assert not waiter.done(), (
            'a 0.05s deadline set while the clock is held must not expire during a '
            '0.2s off-loop stall: the budget counts from release, not from the stall'
        )
        release()
        with pytest.raises(TimeoutError):
            await waiter


def _assert_reads_its_own_clock(loop: asyncio.AbstractEventLoop) -> None:
    before = time.monotonic()
    now = loop.time()
    after = time.monotonic()
    assert before <= now <= after, (
        f'loop.time() must be time.monotonic() again after the block, but read {now!r} '
        f'outside [{before!r}, {after!r}]: the held clock was left installed'
    )


@pytest.mark.asyncio
async def test_leaving_the_block_restores_the_loops_own_clock():
    loop = asyncio.get_running_loop()
    with held_loop_clock() as release:
        await asyncio.to_thread(time.sleep, 0.05)
        release()
    _assert_reads_its_own_clock(loop)


class _RaisedInsideTheHold(Exception):
    pass


@pytest.mark.asyncio
async def test_an_exception_inside_the_block_still_restores_the_loops_own_clock():
    loop = asyncio.get_running_loop()
    with pytest.raises(_RaisedInsideTheHold), held_loop_clock():
        await asyncio.to_thread(time.sleep, 0.05)
        raise _RaisedInsideTheHold
    _assert_reads_its_own_clock(loop)


@pytest.mark.asyncio
async def test_a_hold_over_an_already_overridden_loop_clock_is_refused():
    loop = asyncio.get_running_loop()
    with held_loop_clock() as release:
        outer = loop.time
        refused = pytest.raises(RuntimeError, match='already has an instance-level override')
        with refused, held_loop_clock():
            pass
        assert loop.time is outer, 'a refused hold must leave the clock in force untouched'
        release()
    _assert_reads_its_own_clock(loop)
