"""Tests for _off_loop_wait: a condition polled off-loop, raced against the run meant to satisfy it."""

from __future__ import annotations

import asyncio

import pytest
from _off_loop_wait import await_off_loop


@pytest.mark.asyncio
async def test_a_condition_met_while_the_run_is_pending_returns_its_value_and_leaves_the_run_pending():
    run = asyncio.get_running_loop().create_future()
    try:
        found = await await_off_loop(lambda: 'logged', run, what='the log held the text')

        assert found == 'logged'
        assert not run.done()
    finally:
        run.cancel()


@pytest.mark.asyncio
async def test_a_run_that_ends_first_fails_the_wait_naming_its_outcome():
    run = asyncio.get_running_loop().create_future()
    run.set_result((1, ['# alpha: recording failed']))

    with pytest.raises(AssertionError, match=r"the run ended with \(1, \['# alpha: recording failed'\]\) before the log"):
        await await_off_loop(lambda: None, run, what='the log held the text')
