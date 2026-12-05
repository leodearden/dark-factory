"""A `_spec-` lane held ASSIGNED that no in-flight verify names is a leak (task 11485).

The rule is checked over a real ``WarmLanePool`` and hand-built entries, then
end to end: a lane leaked out of a running lane's pool surfaces in that lane's
resource audit until it is released, and a lane a verify holds through its
acquire, before it can name it, is never reported.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest
from _merge_deep_scene import _make_git_ops
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_fakes import hangs_until, lane_scene_config, make_lane, running_lane
from _orch_helpers import wait_responsive
from _spec_lane_scene import s_behind_held_head, spec_lane_scene

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import MergeResult
from orchestrator.merge_lane.spec_lane_audit import spec_lane_leak_violations
from orchestrator.merge_lane.types import (
    ChainResult,
    InflightEntry,
    LandingCandidate,
    MergeOutcome,
    MergeRequest,
    PendingGate,
    QueuedBranch,
    RealMergeItem,
    VerifyWorktreeHandle,
)
from orchestrator.warm_lane_pool import WarmLanePool

pytestmark = pytest.mark.medium

_OWN_MERGE_WT = Path('/fake/_merge-own')


@pytest.fixture
def config(tmp_path: Path) -> OrchestratorConfig:
    return lane_scene_config(tmp_path, GitConfig())


@pytest.fixture
def pool(tmp_path: Path) -> WarmLanePool:
    return WarmLanePool(tmp_path / 'worktrees', size=2, name_prefix='_spec-')


async def _gate_decides() -> MergeOutcome:
    return MergeOutcome('blocked', reason='gate')


def _item(config: OrchestratorConfig) -> RealMergeItem:
    request = MergeRequest(
        task_id='S',
        branch=QueuedBranch.parse('task/S', config.git.branch_prefix),
        worktree=config.project_root,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
    )
    return RealMergeItem(
        request=request,
        merge_result=MergeResult(
            success=True, details='merged', merge_commit='sha-s',
            pre_merge_sha='sha-tip', merge_worktree=_OWN_MERGE_WT,
        ),
        merge_wt=_OWN_MERGE_WT,
        base_sha='sha-tip',
        speculative=True,
    )


def _entry(
    config: OrchestratorConfig, *, verify_wt: Path = _OWN_MERGE_WT, spec_warm: bool = False,
) -> InflightEntry:
    """An entry whose verify holds *verify_wt*, the item's own ``_merge-`` by default."""
    return InflightEntry(
        item=_item(config), lease=None, verify_task=None, merge_wt=_OWN_MERGE_WT,
        was_speculative=True,
        verify_wt=VerifyWorktreeHandle(merge_wt=verify_wt, spec_warm=spec_warm),
    )


def _acquiring_entry(config: OrchestratorConfig) -> InflightEntry:
    """An entry whose verify is acquiring the worktree it has not named yet."""
    entry = _entry(config)
    assert entry.verify_wt is not None
    entry.verify_wt.acquiring = True
    return entry


async def _acquire(pool: WarmLanePool) -> Path:
    lane = await pool.try_acquire()
    assert lane is not None
    return lane


def _named_by_adoption(config: OrchestratorConfig, lane: Path) -> InflightEntry:
    entry = _entry(config)
    entry.merge_wt = lane
    entry.spec_warm = True
    return entry


def _named_by_chain(config: OrchestratorConfig, lane: Path) -> InflightEntry:
    entry = _entry(config)
    entry.chain = ChainResult(links=[('S', 'sha-s')], tip='sha-s', lane=lane, lane_warm=True)
    return entry


def _named_by_gate(config: OrchestratorConfig, lane: Path) -> InflightEntry:
    entry = _entry(config)
    candidate = LandingCandidate(
        item=_item(config), sha='sha-s', merge_wt=lane, spec_warm=True,
        warm_results={}, verified_commit='sha-s',
    )
    entry.gate = PendingGate(
        task=asyncio.create_task(_gate_decides()),
        candidate=candidate, rebased_sha='sha-s2', rebased_onto='sha-main2',
    )
    return entry


@pytest.mark.asyncio
class TestSpecLaneLeakViolations:
    async def test_no_pool_reports_nothing(self, config: OrchestratorConfig) -> None:
        assert spec_lane_leak_violations(None, [_entry(config)]) == []

    async def test_a_pool_with_nothing_assigned_reports_nothing(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        assert spec_lane_leak_violations(pool, [_entry(config)]) == []

    async def test_a_lane_the_verify_holds_is_accounted_for(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        lane = await _acquire(pool)

        entry = _entry(config, verify_wt=lane, spec_warm=True)

        assert spec_lane_leak_violations(pool, [entry]) == []

    @pytest.mark.parametrize(
        'named_by', [_named_by_adoption, _named_by_chain, _named_by_gate],
        ids=['adopted_head_merge_wt', 'chain_lane', 'gate_candidate'],
    )
    async def test_a_lane_another_holder_names_is_accounted_for(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        named_by: Callable[[OrchestratorConfig, Path], InflightEntry],
    ) -> None:
        lane = await _acquire(pool)

        assert spec_lane_leak_violations(pool, [named_by(config, lane)]) == []

    async def test_a_lane_named_through_another_spelling_is_accounted_for(
        self, pool: WarmLanePool, config: OrchestratorConfig, tmp_path: Path,
    ) -> None:
        lane = await _acquire(pool)
        lane.parent.mkdir(parents=True)
        alias = tmp_path / 'alias'
        alias.symlink_to(lane.parent, target_is_directory=True)

        entry = _entry(config, verify_wt=alias / lane.name, spec_warm=True)

        assert spec_lane_leak_violations(pool, [entry]) == []

    async def test_an_assigned_lane_no_verify_names_is_reported(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        held = await _acquire(pool)
        await _acquire(pool)

        violations = spec_lane_leak_violations(
            pool, [_entry(config, verify_wt=held, spec_warm=True)],
        )

        assert len(violations) == 1, violations
        (violation,) = violations
        assert '_spec-1' in violation
        assert '_spec-0' not in violation
        assert 'no in-flight verify' in violation

    async def test_a_verify_still_acquiring_excuses_one_unnamed_lane(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        await _acquire(pool)

        assert spec_lane_leak_violations(pool, [_acquiring_entry(config)]) == []

    async def test_one_acquiring_verify_excuses_only_one_lane(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        await _acquire(pool)
        await _acquire(pool)

        assert len(spec_lane_leak_violations(pool, [_acquiring_entry(config)])) == 1

    async def test_a_verify_that_published_its_worktree_excuses_nothing(
        self, pool: WarmLanePool, config: OrchestratorConfig,
    ) -> None:
        """Published, the verify names what it holds: here a cold fallback."""
        await _acquire(pool)

        entry = _entry(config, verify_wt=Path('/fake/_merge-cold1234'))

        assert len(spec_lane_leak_violations(pool, [entry])) == 1


@pytest.mark.asyncio
class TestLeakReachesTheResourceAudit:
    async def test_a_leaked_spec_lane_is_reported_until_it_is_released(
        self, git_repo: Path,
    ) -> None:
        git_ops = _make_git_ops(git_repo, pool=True, size=2)
        pool = git_ops.spec_warm_lane_pool
        assert pool is not None
        lane = make_lane(git_ops)

        async with running_lane(lane):
            leaked = await _acquire(pool)
            leak_report = lane.snapshot()['resource_audit']['speculation_accounting']
            await pool.release(leaked)
            after_release = lane.snapshot()['resource_audit']['speculation_accounting']

        assert any(leaked.name in line for line in leak_report), leak_report
        assert after_release == []


@pytest.mark.asyncio
class TestTheAcquireWindowIsExcused:
    async def test_a_lane_held_while_the_verify_acquires_it_is_not_reported(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """S's verify holds ``_spec-0`` ASSIGNED, named by nothing, until
        acquire_spec_lane returns; the verify marks that window itself."""
        scene = spec_lane_scene(git_repo)
        holding, release = asyncio.Event(), asyncio.Event()
        acquire_spec_lane = scene.git_ops.acquire_spec_lane

        async def _acquire_then_hold(merge_commit: str) -> tuple[Path, bool]:
            held = await acquire_spec_lane(merge_commit)
            holding.set()
            await release.wait()
            return held

        monkeypatch.setattr(scene.git_ops, 'acquire_spec_lane', _acquire_then_hold)
        s_entered = asyncio.Event()
        async with s_behind_held_head(
            scene, s_script=hangs_until(asyncio.Event(), entered=s_entered),
        ) as round_:
            await wait_responsive(holding.wait(), label="S's verify holding _spec-0 mid-acquire")
            named_by_no_entry = spec_lane_leak_violations(scene.pool, [])
            mid_acquire = round_.lane.snapshot()['resource_audit']['speculation_accounting']
            release.set()
            await wait_responsive(s_entered.wait(), label="S's verify entered in _spec-0")

        assert named_by_no_entry, f'no entry names {scene.spec_lane} while S acquires it'
        assert mid_acquire == []
