"""A `_spec-` lane held ASSIGNED that no in-flight verify names is a leak (task 11485).

The rule is checked over a real ``WarmLanePool`` and hand-built entries, then
end to end: a lane leaked out of a running lane's pool surfaces in that lane's
resource audit, and stops being reported once it is released.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
import pytest_asyncio
from _merge_deep_scene import _make_git_ops
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_fakes import lane_scene_config, make_lane, running_lane

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import MergeResult
from orchestrator.merge_lane.spec_lane_audit import spec_lane_leak_violations
from orchestrator.merge_lane.types import (
    ChainPlan,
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
from orchestrator.verify_runner import HostLease
from orchestrator.warm_lane_pool import WarmLanePool

_OWN_MERGE_WT = Path('/fake/_merge-own')
_LOCAL = HostLease(name='local', runner=None, is_local=True)
_REMOTE = HostLease(name='remote-1', runner=None, is_local=False)


@pytest.fixture
def config(tmp_path: Path) -> OrchestratorConfig:
    return lane_scene_config(tmp_path, GitConfig())


@pytest.fixture
def pool(tmp_path: Path) -> WarmLanePool:
    return WarmLanePool(tmp_path / 'worktrees', size=2, name_prefix='_spec-')


async def _wait_forever() -> None:
    await asyncio.Event().wait()


async def _gate_decides() -> MergeOutcome:
    return MergeOutcome('blocked', reason='gate')


@pytest_asyncio.fixture
async def running_verify() -> AsyncIterator[Callable[[], asyncio.Task[None]]]:
    """Make verify tasks that stay running until the test ends."""
    tasks: list[asyncio.Task[None]] = []

    def _start() -> asyncio.Task[None]:
        task = asyncio.create_task(_wait_forever())
        tasks.append(task)
        return task

    yield _start
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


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


def _acquiring_entry(
    config: OrchestratorConfig, verify_task: asyncio.Task[None], lease: HostLease,
) -> InflightEntry:
    """An entry whose verify is still running and names no pool lane yet."""
    entry = _entry(config)
    entry.verify_task = verify_task
    entry.lease = lease
    return entry


def _published_to(path: Path) -> Callable[[InflightEntry], None]:
    """The swap published *path*: a cold fallback, the serial lane, or the item's own (safety valve)."""
    def _publish(entry: InflightEntry) -> None:
        assert entry.verify_wt is not None
        entry.verify_wt.merge_wt = path
        entry.verify_wt.swapped = True
    return _publish


def _not_speculative(entry: InflightEntry) -> None:
    assert isinstance(entry.item, RealMergeItem)
    entry.item.speculative = False


def _chain_planned(entry: InflightEntry) -> None:
    entry.chain_plan = ChainPlan(links=(entry.item.request,), base='sha-tip', verify_is_local=True)


def _chain_published(entry: InflightEntry) -> None:
    """The planned build returned a chain: the verify runs in its lane and never swaps."""
    _chain_planned(entry)
    entry.chain = ChainResult(links=[], tip='sha-s')


def _chain_degraded_to_cold(entry: InflightEntry) -> None:
    """The planned build returned no chain, so the swap ran and published a cold fallback."""
    _chain_planned(entry)
    _published_to(Path('/fake/_merge-cold1234'))(entry)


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

    async def test_a_local_verify_still_acquiring_excuses_one_unnamed_lane(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        running_verify: Callable[[], asyncio.Task[None]],
    ) -> None:
        await _acquire(pool)

        entry = _acquiring_entry(config, running_verify(), _LOCAL)

        assert spec_lane_leak_violations(pool, [entry]) == []

    async def test_one_acquiring_verify_excuses_only_one_lane(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        running_verify: Callable[[], asyncio.Task[None]],
    ) -> None:
        await _acquire(pool)
        await _acquire(pool)

        entry = _acquiring_entry(config, running_verify(), _LOCAL)

        assert len(spec_lane_leak_violations(pool, [entry])) == 1

    async def test_a_running_local_verify_with_an_unbuilt_chain_excuses_one_unnamed_lane(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        running_verify: Callable[[], asyncio.Task[None]],
    ) -> None:
        await _acquire(pool)
        entry = _acquiring_entry(config, running_verify(), _LOCAL)
        _not_speculative(entry)
        _chain_planned(entry)

        assert spec_lane_leak_violations(pool, [entry]) == []

    @pytest.mark.parametrize(
        'published',
        [
            _published_to(Path('/fake/_merge-cold1234')),
            _published_to(Path('/fake/_merge-verify')),
            _published_to(_OWN_MERGE_WT),
            _not_speculative,
            _chain_published,
            _chain_degraded_to_cold,
        ],
        ids=[
            'cold_fallback', 'serial_lane', 'safety_valve_own_worktree', 'non_speculative',
            'chain_built', 'chain_build_degraded_to_cold',
        ],
    )
    async def test_a_running_local_verify_that_already_published_excuses_nothing(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        running_verify: Callable[[], asyncio.Task[None]],
        published: Callable[[InflightEntry], None],
    ) -> None:
        await _acquire(pool)
        entry = _acquiring_entry(config, running_verify(), _LOCAL)
        published(entry)

        assert len(spec_lane_leak_violations(pool, [entry])) == 1

    async def test_a_remote_verify_excuses_nothing(
        self, pool: WarmLanePool, config: OrchestratorConfig,
        running_verify: Callable[[], asyncio.Task[None]],
    ) -> None:
        await _acquire(pool)

        entry = _acquiring_entry(config, running_verify(), _REMOTE)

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
