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
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from _merge_deep_scene import _make_git_ops, _make_spec_git_config
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_fakes import (
    FakeRemoteRunner,
    FakeVerifier,
    VerifyScript,
    hangs_until,
    lane_scene_config,
    make_lane,
    running_lane,
)
from _orch_helpers import wait_responsive

from orchestrator.config import MergeDeepConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeLane, MergeRequest, QueuedBranch
from orchestrator.merge_lane.types import VerifyWorktreeHandle
from orchestrator.warm_lane_pool import WarmLanePool

_HEAD_HOST = 'head-host'
_POLL_SECS = 0.005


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


async def _until(predicate: Callable[[], bool], *, label: str) -> None:
    async def _poll() -> None:
        while not predicate():
            await asyncio.sleep(_POLL_SECS)
    await wait_responsive(_poll(), label=label)


@dataclasses.dataclass
class _Round:
    """A running lane with H verifying on 'head-host' and S verifying in ``_spec-0``."""

    lane: MergeLane
    reqs: dict[str, MergeRequest]
    release_head: asyncio.Event


@contextlib.asynccontextmanager
async def _s_verifying_in_the_spec_lane(
    scene: _Scene, *, s_script: VerifyScript, s_entered: asyncio.Event,
) -> AsyncIterator[_Round]:
    """Run a lane until S's local verify has entered while holding ``_spec-0``."""
    reqs = {name: await _request(scene, name) for name in ('H', 'S')}
    head_entered, release_head = asyncio.Event(), asyncio.Event()
    remote = FakeRemoteRunner(_HEAD_HOST, release=release_head, entered=head_entered)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        scene.git_ops, queue, verifier=FakeVerifier(scripts={'S': s_script}),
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


@pytest.mark.asyncio
class TestCancelledVerifyReturnsItsLane:
    """A verify cancelled from outside gives back the lane it swapped into."""

    async def test_shutdown_drain_releases_the_running_verifys_spec_lane(
        self, git_repo: Path,
    ) -> None:
        """stop()'s drain cancels S's verify and cleans only S's pre-swap path."""
        scene = _scene(git_repo)
        s_entered = asyncio.Event()
        async with _s_verifying_in_the_spec_lane(
            scene, s_script=hangs_until(asyncio.Event(), entered=s_entered),
            s_entered=s_entered,
        ):
            pass

        assert scene.assigned_lanes() == [], (
            'a verify cancelled by the shutdown drain must release its _spec- lane'
        )
        assert scene.spec_lane.is_dir(), (
            f'{scene.spec_lane} must go back to the pool, not be removed'
        )
