"""Every teardown gives the `_spec-` lane a verify ran in back to the pool (task 11485).

The lane scenes run a live merger and verifier over a real tmp git repo with
a real ``_spec-`` pool of one lane: head H verifies on the gated remote
'head-host', and S, merged speculatively behind it, verifies LOCAL, so S's
verify swaps into ``_spec-0``. Every observation is public: the pool's own
readers, the request futures and the fakes' gates.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from _merge_deep_scene import _make_git_ops, _make_spec_git_config
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_fakes import (
    FakeVerifier,
    TreeKeyedRemote,
    TreeVerdict,
    VerifyScript,
    fails,
    hangs_until,
    lane_scene_config,
    make_lane,
    passes,
    running_lane,
)
from _orch_helpers import MERGE_GATE_BARRIER_TIMEOUT, MERGE_RESULT_TIMEOUT, wait_responsive
from shared.git_async import run_git

from orchestrator.config import MergeDeepConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeLane, MergeOutcome, MergeRequest, QueuedBranch
from orchestrator.merge_lane.types import VerifyWorktreeHandle
from orchestrator.verify import VerifyResult
from orchestrator.warm_lane_pool import WarmLanePool

_HEAD_HOST = 'head-host'
_GREEN = passes().result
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


@dataclasses.dataclass(frozen=True)
class _Scene:
    git_ops: GitOps
    config: OrchestratorConfig

    @property
    def pool(self) -> WarmLanePool:
        pool = self.git_ops.spec_warm_lane_pool
        assert pool is not None
        return pool

    @property
    def spec_lane(self) -> Path:
        (lane,) = self.pool.lane_paths()
        return lane

    def assigned_lanes(self) -> list[Path]:
        return [lane for lane in self.pool.lane_paths() if self.pool.is_assigned(lane)]


def _scene(repo: Path) -> _Scene:
    """A GitOps with a one-lane ``_spec-`` pool whose storage is marked present.

    The request worktrees create ``.worktrees`` before any lane is acquired,
    and acquire_spec_lane refuses to create a lane under an existing base
    without the ``.pool-root`` sentinel (falling back COLD), so the scene
    marks it as the first warm seed would.
    """
    git_ops = _make_git_ops(repo, pool=True, size=1)
    git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
    git_ops.mark_pool_storage_present()
    config = lane_scene_config(
        repo, _make_spec_git_config(),
        verify_host_policy='prefer_remote', verify_cross_check_remote_green=False,
        merge_deep=MergeDeepConfig(chain_cap=0),
    )
    return _Scene(git_ops=git_ops, config=config)


async def _request(scene: _Scene, name: str) -> MergeRequest:
    worktree = (await scene.git_ops.create_worktree(name)).path
    (worktree / f'{name}.txt').write_text(f'{name}\n')
    await scene.git_ops.commit(worktree, f'{name}: own work')
    return MergeRequest(
        task_id=name,
        branch=QueuedBranch.parse(name, scene.config.git.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=scene.config,
        result=asyncio.get_running_loop().create_future(),
        lane='normal',
    )


async def _until(
    predicate: Callable[[], bool], *, label: str, timeout: float = MERGE_RESULT_TIMEOUT,
) -> None:
    async def _poll() -> None:
        while not predicate():
            await asyncio.sleep(0)
    await wait_responsive(_poll(), timeout=timeout, label=label)


def _heads_first_tree(files: frozenset[str]) -> bool:
    """H's own merge tree, before any foreign move of main: the one verify the remote holds."""
    return 'H.txt' in files and 'foreign.txt' not in files


def _always_green(files: frozenset[str]) -> VerifyResult:
    return _GREEN


def _red_with_h(files: frozenset[str]) -> VerifyResult:
    return _RED if 'H.txt' in files else _GREEN


@dataclasses.dataclass
class _Round:
    """A running lane with H verifying on 'head-host' and S verifying in ``_spec-0``."""

    lane: MergeLane
    reqs: dict[str, MergeRequest]
    release_head: asyncio.Event

    async def outcome(self, name: str) -> MergeOutcome:
        return await wait_responsive(self.reqs[name].result, label=f'{name} outcome')


@contextlib.asynccontextmanager
async def _s_verifying_in_the_spec_lane(
    scene: _Scene, *, s_script: VerifyScript, s_entered: asyncio.Event,
    head_verdict: TreeVerdict = _always_green,
) -> AsyncIterator[_Round]:
    """Run a lane until S's first, local verify has entered while holding ``_spec-0``.

    H's first verify waits on 'head-host' for ``release_head`` and then
    answers *head_verdict*; every later verify on either host passes.
    """
    reqs = {name: await _request(scene, name) for name in ('H', 'S')}
    head_entered, release_head = asyncio.Event(), asyncio.Event()
    remote = TreeKeyedRemote(
        _HEAD_HOST, scene.git_ops.project_root, verdict=head_verdict,
        hold=_heads_first_tree, release=release_head, entered=head_entered,
    )
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        scene.git_ops, queue, verifier=FakeVerifier(sequence=[s_script]),
        speculation_depth=2, remote_runners=[remote],
    )
    async with running_lane(lane):
        queue.put_nowait(reqs['H'])
        await wait_responsive(head_entered.wait(), label='H verify under way on head-host')
        queue.put_nowait(reqs['S'])
        await wait_responsive(s_entered.wait(), label="S's local verify entered")
        assert scene.pool.is_assigned(scene.spec_lane), (
            f"S's speculative local verify must hold {scene.spec_lane}"
        )
        yield _Round(lane=lane, reqs=reqs, release_head=release_head)


@dataclasses.dataclass(frozen=True)
class _SFirstVerify:
    """S's first verify: still running at the teardown, or already answered
    green and waiting behind H with its lane handed on."""

    state: SState
    entered: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    answered: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

    def script(self) -> VerifyScript:
        if self.state == 'running':
            return hangs_until(asyncio.Event(), entered=self.entered)
        answered = self.answered

        async def _answer(*_args: Any, **_options: Any) -> VerifyResult:
            answered.set()
            return _GREEN
        return VerifyScript(result=_GREEN, entered=self.entered, delegate=_answer)

    async def settle(self, lane: MergeLane) -> None:
        """Once S's verify has answered, wait the few steps until its run has
        taken the verdict and S waits behind H (task 8526)."""
        if self.state == 'running':
            return
        await wait_responsive(self.answered.wait(), label="S's first verify to answer")
        await _until(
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


async def _past_the_index_lock(repo: Path, argv: list[str]) -> None:
    """Run *argv* in *repo*, retrying while the live lane holds the repo's index lock."""
    while not (result := await run_git(argv, cwd=repo)).ok:
        assert 'index.lock' in result.stderr, result.stderr
        await asyncio.sleep(0)


async def _assert_the_lane_comes_back(scene: _Scene, caplog: pytest.LogCaptureFixture) -> None:
    """Every ``_spec-`` lane is FREE, and the next acquire resets ``_spec-0`` warm."""
    await _until(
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
    verify or S's verdict is already in hand behind H."""

    @_S_STATES
    async def test_shutdown_drain_releases_the_successors_spec_lane(
        self, git_repo: Path, s_state: SState,
    ) -> None:
        scene = _scene(git_repo)
        s_first = _SFirstVerify(s_state)
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
        ) as round_:
            await s_first.settle(round_.lane)

        assert scene.assigned_lanes() == [], (
            'the shutdown drain must release the _spec- lane S verified in'
        )
        assert scene.spec_lane.is_dir(), (
            f'{scene.spec_lane} must go back to the pool, not be removed'
        )


@pytest.mark.asyncio
class TestCascadeReturnsTheSuccessorsLane:
    """H's FAIL cascades onto S, and S's ``_spec-0`` goes back to the pool."""

    @_S_STATES
    async def test_head_failure_cascade_releases_the_successors_spec_lane(
        self, git_repo: Path, caplog: pytest.LogCaptureFixture, s_state: SState,
    ) -> None:
        scene = _scene(git_repo)
        s_first = _SFirstVerify(s_state)
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
            head_verdict=_red_with_h,
        ) as round_:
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
        scene = _scene(git_repo)
        s_first = _SFirstVerify(s_state)
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=s_first.script(), s_entered=s_first.entered,
        ) as round_:
            await s_first.settle(round_.lane)
            await _land_foreign_commit(git_repo)
            round_.release_head.set()

            assert (await round_.outcome('H')).status == 'done'
            assert (await round_.outcome('S')).status == 'done'
            await _assert_the_lane_comes_back(scene, caplog)
