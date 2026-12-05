"""Every teardown gives the `_spec-` lane a verify ran in back to the pool (task 11485).

The lane scenes are ``_spec_lane_scene``'s: H verifying on the gated remote
'head-host' and S, merged speculatively behind it, verifying LOCAL in
``_spec-0``.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import pytest
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_fakes import TreeVerdict, VerifyScript, fails, hangs_until
from _orch_helpers import MERGE_GATE_BARRIER_TIMEOUT, wait_responsive
from _spec_lane_scene import (
    GREEN,
    HeldHeadRound,
    SpecLaneScene,
    always_green,
    s_behind_held_head,
    spec_lane_scene,
    until,
)
from shared.git_async import run_git

from orchestrator.merge_lane import MergeLane
from orchestrator.merge_lane.types import VerifyWorktreeHandle
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.medium

_RED = fails(category='test_failure', summary='H is red').result

#: What S's verify is doing when the teardown reaches it.
SState = Literal['running', 'verdict_returned']


class TestVerifyWorktreeHandleTake:
    """``take()`` hands the held worktree's release to exactly one taker.

    Take-once is load-bearing: ``WarmLanePool.release`` is not owner-keyed, so
    a second release of a lane another verify has re-acquired would free it
    under that verify.
    """

    def test_take_returns_the_held_worktree_and_clears_the_handle(self) -> None:
        lane = Path('/wt/_spec-0')
        handle = VerifyWorktreeHandle(merge_wt=lane, spec_warm=True)

        held = handle.take()

        assert held is not None
        assert held.merge_wt == lane
        assert held.spec_warm is True
        assert handle.merge_wt is None

    def test_second_take_returns_none(self) -> None:
        handle = VerifyWorktreeHandle(merge_wt=Path('/wt/_spec-0'), spec_warm=True)
        handle.take()

        assert handle.take() is None

    def test_take_on_an_empty_handle_returns_none(self) -> None:
        assert VerifyWorktreeHandle().take() is None


# ── the lane scene ───────────────────────────────────────────────────────────


def _red_with_h(files: frozenset[str]) -> VerifyResult:
    return _RED if 'H.txt' in files else GREEN


@contextlib.asynccontextmanager
async def _s_verifying_in_the_spec_lane(
    scene: SpecLaneScene, *, s_script: VerifyScript, s_entered: asyncio.Event,
    head_verdict: TreeVerdict = always_green,
) -> AsyncIterator[HeldHeadRound]:
    """Run the lane until S's first, local verify has entered while holding ``_spec-0``."""
    async with s_behind_held_head(scene, s_script=s_script, head_verdict=head_verdict) as round_:
        await wait_responsive(s_entered.wait(), label="S's local verify entered")
        assert scene.pool.is_assigned(scene.spec_lane), (
            f"S's speculative local verify must hold {scene.spec_lane}"
        )
        yield round_


@dataclasses.dataclass(frozen=True)
class _SFirstVerify:
    """S's first verify: still running at the teardown, or already answered
    green and waiting behind H with its lane handed on. A green answer waits
    for *hold* when one is given."""

    state: SState
    entered: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    answered: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    hold: asyncio.Event | None = None

    def script(self) -> VerifyScript:
        if self.state == 'running':
            return hangs_until(asyncio.Event(), entered=self.entered)
        answered, hold = self.answered, self.hold

        async def _answer(*_args: Any, **_options: Any) -> VerifyResult:
            if hold is not None:
                await hold.wait()
            answered.set()
            return GREEN
        return VerifyScript(result=GREEN, entered=self.entered, delegate=_answer)

    async def settle(self, lane: MergeLane) -> None:
        """Once S's verify has answered, wait the few steps until its run has
        taken the verdict and S waits behind H (task 8526)."""
        if self.state == 'running':
            return
        await wait_responsive(self.answered.wait(), label="S's first verify to answer")
        await until(
            lambda: _verdict_in_hand(lane, 'S'),
            label="S's verdict in hand while it waits behind H",
        )


def _verdict_in_hand(lane: MergeLane, task_id: str) -> bool:
    return any(
        row['task_id'] == task_id and row['activity'] == 'verified_pending_landing'
        for row in lane.snapshot()['occupancy']['leases']
    )


async def _land_foreign_commit(repo: Path) -> None:
    """Move main by a plain non-docs commit, staging only foreign.txt."""
    (repo / 'foreign.txt').write_text('landed elsewhere\n')
    for argv in (['git', 'add', 'foreign.txt'], ['git', 'commit', '-m', 'Foreign landing']):
        await wait_responsive(
            _past_the_index_lock(repo, argv),
            label=f'{" ".join(argv[:2])} past the live lane\'s index lock',
        )


async def _move_main_before_s_answers(repo: Path, s_first: _SFirstVerify) -> None:
    """Move main under S's held first verify, then let it answer: a stack that
    is no longer current adopts nothing (task 10995), so a green S waits behind H."""
    await wait_responsive(s_first.entered.wait(), label="S's first verify to start")
    await _land_foreign_commit(repo)
    assert s_first.hold is not None
    s_first.hold.set()


async def _past_the_index_lock(repo: Path, argv: list[str]) -> None:
    """Run *argv* in *repo*, retrying while the live lane holds the repo's index lock."""
    while not (result := await run_git(argv, cwd=repo)).ok:
        assert 'index.lock' in result.stderr, result.stderr
        await asyncio.sleep(0)


async def _assert_the_lane_comes_back(scene: SpecLaneScene, caplog: pytest.LogCaptureFixture) -> None:
    """Every ``_spec-`` lane is FREE, and the next acquire resets ``_spec-0`` warm."""
    await until(
        lambda: scene.assigned_lanes() == [],
        label='every _spec- lane back in the pool once S has landed',
        timeout=MERGE_GATE_BARRIER_TIMEOUT,
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='orchestrator.git_ops'):
        lane, warm = await scene.git_ops.acquire_spec_lane(await scene.git_ops.get_main_sha())
    try:
        assert (lane, warm) == (scene.spec_lane, True)
        assert 'acquire_spec_lane: reset' in caplog.text
        assert 'pool exhausted' not in caplog.text
    finally:
        await scene.git_ops.release_spec_lane(lane, warm=warm)


_S_STATES = pytest.mark.parametrize('s_state', ['running', 'verdict_returned'])


@pytest.mark.asyncio
class TestShutdownDrainReturnsTheSuccessorsLane:
    """stop()'s drain gives back S's ``_spec-0``, whether it cancels S's
    verify or S's verdict is already in hand behind H.

    Main moves before S answers green, so S's verdict adopts nothing ahead of
    it (task 10995) and H is still verifying at the drain."""

    @_S_STATES
    async def test_shutdown_drain_releases_the_successors_spec_lane(
        self, git_repo: Path, s_state: SState,
    ) -> None:
        scene = spec_lane_scene(git_repo)
        s_first = _SFirstVerify(s_state, hold=asyncio.Event())
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
        ) as round_:
            await _move_main_before_s_answers(git_repo, s_first)
            await s_first.settle(round_.lane)

        assert scene.assigned_lanes() == [], (
            'the shutdown drain must release the _spec- lane S verified in'
        )
        assert scene.spec_lane.is_dir(), (
            f'{scene.spec_lane} must go back to the pool, not be removed'
        )


@pytest.mark.asyncio
class TestCascadeReturnsTheSuccessorsLane:
    """H's FAIL cascades onto S, and S's ``_spec-0`` goes back to the pool.

    Main moves before S answers green, so S's verdict adopts nothing ahead of
    it (task 10995) and H still fails on its own."""

    @_S_STATES
    async def test_head_failure_cascade_releases_the_successors_spec_lane(
        self, git_repo: Path, caplog: pytest.LogCaptureFixture, s_state: SState,
    ) -> None:
        scene = spec_lane_scene(git_repo)
        s_first = _SFirstVerify(s_state, hold=asyncio.Event())
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
            head_verdict=_red_with_h,
        ) as round_:
            await _move_main_before_s_answers(git_repo, s_first)
            await s_first.settle(round_.lane)
            round_.release_head.set()

            assert (await round_.outcome('H')).status != 'done'
            assert (await round_.outcome('S')).status == 'done'
            await _assert_the_lane_comes_back(scene, caplog)


@pytest.mark.asyncio
class TestGateReanchorReturnsTheSuccessorsLane:
    """Main moves under H, H's gate re-verify tears S down, and S's
    ``_spec-0`` goes back to the pool."""

    @_S_STATES
    async def test_gate_reanchor_releases_the_successors_spec_lane(
        self, git_repo: Path, caplog: pytest.LogCaptureFixture, s_state: SState,
    ) -> None:
        scene = spec_lane_scene(git_repo)
        s_first = _SFirstVerify(s_state, hold=asyncio.Event())
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
        ) as round_:
            await _move_main_before_s_answers(git_repo, s_first)
            await s_first.settle(round_.lane)
            round_.release_head.set()

            assert (await round_.outcome('H')).status == 'done'
            assert (await round_.outcome('S')).status == 'done'
            await _assert_the_lane_comes_back(scene, caplog)
