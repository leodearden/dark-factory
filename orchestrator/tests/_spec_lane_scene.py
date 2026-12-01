"""A live merge lane whose speculative verify runs in a one-lane `_spec-` pool (task 11485).

The lane runs a live merger and verifier over a real tmp git repo: head H
verifies on the gated remote 'head-host', and S, merged speculatively behind
it, verifies LOCAL, so S's verify takes ``_spec-0``. Every observation is
public: the pool's own readers, the request futures and the fakes' gates.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from _merge_deep_scene import _make_git_ops, _make_spec_git_config
from _merge_lane_fakes import (
    FakeVerifier,
    TreeKeyedRemote,
    TreeVerdict,
    VerifyScript,
    lane_scene_config,
    make_lane,
    passes,
    running_lane,
)
from _orch_helpers import MERGE_RESULT_TIMEOUT, wait_responsive

from orchestrator.config import MergeDeepConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeLane, MergeOutcome, MergeRequest, QueuedBranch
from orchestrator.verify import VerifyResult
from orchestrator.warm_lane_pool import WarmLanePool

HEAD_HOST = 'head-host'
GREEN = passes().result


@dataclasses.dataclass(frozen=True)
class SpecLaneScene:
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


def spec_lane_scene(repo: Path) -> SpecLaneScene:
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
    return SpecLaneScene(git_ops=git_ops, config=config)


async def until(
    predicate: Callable[[], bool], *, label: str, timeout: float = MERGE_RESULT_TIMEOUT,
) -> None:
    async def _poll() -> None:
        while not predicate():
            await asyncio.sleep(0)
    await wait_responsive(_poll(), timeout=timeout, label=label)


def always_green(files: frozenset[str]) -> VerifyResult:
    return GREEN


@dataclasses.dataclass
class HeldHeadRound:
    """A running lane with H's first verify held on 'head-host' and S queued behind it."""

    lane: MergeLane
    reqs: dict[str, MergeRequest]
    release_head: asyncio.Event

    async def outcome(self, name: str) -> MergeOutcome:
        return await wait_responsive(self.reqs[name].result, label=f'{name} outcome')


@contextlib.asynccontextmanager
async def s_behind_held_head(
    scene: SpecLaneScene, *, s_script: VerifyScript, head_verdict: TreeVerdict = always_green,
) -> AsyncIterator[HeldHeadRound]:
    """Run a lane with H verifying on 'head-host' and S queued behind it.

    H's first verify waits for ``release_head`` and then answers
    *head_verdict*; S's first local verify runs *s_script*; every later
    verify on either host passes.
    """
    reqs = {name: await _request(scene, name) for name in ('H', 'S')}
    head_entered, release_head = asyncio.Event(), asyncio.Event()
    remote = TreeKeyedRemote(
        HEAD_HOST, scene.git_ops.project_root, verdict=head_verdict,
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
        yield HeldHeadRound(lane=lane, reqs=reqs, release_head=release_head)


async def _request(scene: SpecLaneScene, name: str) -> MergeRequest:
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


def _heads_first_tree(files: frozenset[str]) -> bool:
    """H's own merge tree, before any foreign move of main: the one verify the remote holds."""
    return 'H.txt' in files and 'foreign.txt' not in files
