"""Every warm-lane fallback site reports its cold build; every deliberate cold build stays silent.

Driven through real git and a real seed script. The classification these
tests pin is stated once, in the ``orchestrator.cold_fallback`` module
docstring (Leo's ruling 2026-11-23, task 11488).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from _cold_fallback_fixtures import ReportedStores, bound_reporter
from _seed_script_stubs import (
    CURRENT_LOCKING_SEED_SCRIPT,
    commit_seed_script,
    make_seed_test_repo,
    warm_pool_git_config,
)

from orchestrator import verify as verify_module
from orchestrator.cold_fallback import ColdFallbackSite, ShortfallReason
from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import GitOps, WorktreeKind, _run
from orchestrator.main_tip_sweep_cadence import SweepSeedMode
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.medium

# The real script's disk guard refuses below 50 GiB free with rc 75.
_REFUSING_SEED_SCRIPT = '#!/usr/bin/env bash\nexit 75\n'
_PASSING_RESULT = VerifyResult(
    passed=True, test_output='', lint_output='', type_output='', summary='ok',
)


async def _head(repo: Path) -> str:
    _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    return sha.strip()


async def _commit_change(repo: Path, name: str) -> str:
    (repo / name).write_text(f'{name}\n')
    await _run(['git', 'add', name], cwd=repo)
    await _run(['git', 'commit', '-m', f'add {name}'], cwd=repo)
    return await _head(repo)


def _spec_git_ops(repo: Path, stores: ReportedStores, *, size: int) -> GitOps:
    return GitOps(
        warm_pool_git_config(), repo,
        merge_spec_warm_lane_pool_size=size, cold_fallbacks=stores.reporter,
    )


class TestSpecLaneSite:
    @pytest.mark.asyncio
    async def test_an_exhausted_pool_builds_cold_and_files_one_l1(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path)
        await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = _spec_git_ops(repo, stores, size=1)
        _, first_warm = await git_ops.acquire_spec_lane(await _head(repo))
        second_commit = await _commit_change(repo, 'second.txt')

        _, second_warm = await git_ops.acquire_spec_lane(second_commit)

        assert first_warm is True
        assert second_warm is False
        [record] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert second_commit in record.detail
        assert 'n_free=0' in record.detail
        assert len(stores.all_pending()) == 1

    @pytest.mark.asyncio
    async def test_a_repeat_while_pending_appends(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path)
        await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = _spec_git_ops(repo, stores, size=1)
        await git_ops.acquire_spec_lane(await _head(repo))
        await git_ops.acquire_spec_lane(await _commit_change(repo, 'second.txt'))
        [filed] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)

        _, warm = await git_ops.acquire_spec_lane(await _commit_change(repo, 'third.txt'))

        assert warm is False
        [appended] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert appended.id == filed.id
        assert appended.dedupe_count == 1
        assert len(stores.events()) == 2

    @pytest.mark.asyncio
    async def test_a_lane_that_cannot_seed_builds_cold_and_files_one_l1(
        self, tmp_path: Path,
    ) -> None:
        repo = make_seed_test_repo(tmp_path)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = _spec_git_ops(repo, stores, size=1)
        head = await _head(repo)

        _, warm = await git_ops.acquire_spec_lane(head)

        assert warm is False
        [record] = stores.all_pending()
        assert stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.SEED_FAILED) == [record]
        assert head in record.detail
        assert '_spec-0' in record.detail

    @pytest.mark.asyncio
    async def test_no_spec_pool_configured_builds_cold_silently(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = _spec_git_ops(repo, stores, size=0)

        _, warm = await git_ops.acquire_spec_lane(await _head(repo))

        assert warm is False
        assert stores.all_pending() == []
        assert stores.events() == []


@pytest.mark.asyncio
async def test_the_cold_primitive_itself_never_reports(tmp_path: Path) -> None:
    """The shadow compare, verify-task, the inv.6 safety valve and the remote
    chain build all build in this primitive, so none of them can file."""
    repo = make_seed_test_repo(tmp_path)
    stores = bound_reporter(tmp_path / 'stores')
    git_ops = _spec_git_ops(repo, stores, size=1)

    worktree = await git_ops.create_ephemeral_verify_worktree(await _head(repo))

    assert worktree.is_dir()
    assert stores.all_pending() == []
    assert stores.events() == []


def _warm_pool_git_ops(repo: Path, stores: ReportedStores) -> GitOps:
    return GitOps(
        warm_pool_git_config(), repo, warm_lane_pool_size=1, cold_fallbacks=stores.reporter,
    )


async def _sweep(git_ops: GitOps, repo: Path, seed_mode: SweepSeedMode) -> str:
    """Run the main-tip sweep at HEAD with a passing verification; return HEAD."""
    head = await _head(repo)

    async def _passing_verification(project_root: Path, cfg, **kwargs) -> VerifyResult:
        return _PASSING_RESULT

    with patch.object(verify_module, 'run_full_verification', side_effect=_passing_verification):
        await verify_module.run_main_tip_sweep(
            OrchestratorConfig(project_root=repo), git_ops, main_sha=head, seed_mode=seed_mode,
        )
    return head


class TestWarmSeedSites:
    @pytest.mark.asyncio
    async def test_a_warm_sweep_without_a_warm_base_files_one_l1(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path, warm_base=False)
        await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')

        head = await _sweep(_warm_pool_git_ops(repo, stores), repo, SweepSeedMode.WARM)

        [record] = stores.all_pending()
        assert stores.pending(
            ColdFallbackSite.MAIN_SWEEP_SEED, ShortfallReason.WARM_BASE_ABSENT,
        ) == [record]
        assert head in record.detail

    @pytest.mark.asyncio
    async def test_a_warm_sweep_whose_seed_refuses_files_one_l1(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path)
        await commit_seed_script(repo, _REFUSING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')

        await _sweep(_warm_pool_git_ops(repo, stores), repo, SweepSeedMode.WARM)

        [record] = stores.all_pending()
        assert stores.pending(
            ColdFallbackSite.MAIN_SWEEP_SEED, ShortfallReason.SEED_FAILED,
        ) == [record]

    @pytest.mark.asyncio
    async def test_a_main_probe_without_a_warm_base_files_one_l1(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path, warm_base=False)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = _warm_pool_git_ops(repo, stores)
        head = await _head(repo)

        async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, head, warm_seed=True):
            pass

        [record] = stores.all_pending()
        assert stores.pending(
            ColdFallbackSite.MAIN_PROBE_SEED, ShortfallReason.WARM_BASE_ABSENT,
        ) == [record]
        assert head in record.detail

    @pytest.mark.asyncio
    async def test_a_cold_sweep_is_deliberate(self, tmp_path: Path) -> None:
        repo = make_seed_test_repo(tmp_path, warm_base=False)
        await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')

        await _sweep(_warm_pool_git_ops(repo, stores), repo, SweepSeedMode.COLD)

        assert stores.all_pending() == []
        assert stores.events() == []

    @pytest.mark.asyncio
    async def test_a_warm_sweep_with_no_warm_lane_configured_is_deliberate(
        self, tmp_path: Path,
    ) -> None:
        repo = make_seed_test_repo(tmp_path, warm_base=False)
        await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
        stores = bound_reporter(tmp_path / 'stores')
        git_ops = GitOps(warm_pool_git_config(), repo, cold_fallbacks=stores.reporter)

        await _sweep(git_ops, repo, SweepSeedMode.WARM)

        assert stores.all_pending() == []
        assert stores.events() == []


@pytest.mark.asyncio
async def test_warm_seed_is_refused_for_a_kind_with_no_fallback_site(tmp_path: Path) -> None:
    repo = make_seed_test_repo(tmp_path)
    stores = bound_reporter(tmp_path / 'stores')
    git_ops = _warm_pool_git_ops(repo, stores)
    head = await _head(repo)
    before = sorted(git_ops.worktree_base.iterdir())

    with pytest.raises(ValueError, match='DRIFT_CHECK'):
        async with git_ops.ephemeral_worktree(WorktreeKind.DRIFT_CHECK, head, warm_seed=True):
            pytest.fail('the body ran')

    assert sorted(git_ops.worktree_base.iterdir()) == before
