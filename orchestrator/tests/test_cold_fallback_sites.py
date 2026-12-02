"""Every warm-lane fallback site reports its cold build; every deliberate cold build stays silent.

Driven through real git and a real seed script. The classification these
tests pin is stated once, in the ``orchestrator.cold_fallback`` module
docstring (Leo's ruling 2026-11-23, task 11488).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _cold_fallback_fixtures import ReportedStores, bound_reporter
from _seed_script_stubs import (
    CURRENT_LOCKING_SEED_SCRIPT,
    commit_seed_script,
    make_seed_test_repo,
    warm_pool_git_config,
)

from orchestrator.cold_fallback import ColdFallbackSite, ShortfallReason
from orchestrator.git_ops import GitOps, _run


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
