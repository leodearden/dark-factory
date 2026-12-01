"""Which commits a branch's landing merge brought into main, asked of real git."""
from __future__ import annotations

from pathlib import Path

import pytest
from _review_parent_landing_scene import (
    PARENT_BRANCH,
    ReviewParentScene,
    build_review_parent_scene,
)

from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps, GitQueryFailed
from orchestrator.merge_lane.branch_landing import branch_landing_membership


def _git_ops(root: Path) -> GitOps:
    config = GitConfig(
        main_branch='main', branch_prefix='task/', remote='origin',
        worktree_dir='.worktrees', push_after_advance=False,
    )
    return GitOps(config, root)


@pytest.fixture
def scene(tmp_path: Path) -> ReviewParentScene:
    return build_review_parent_scene(tmp_path / 'repo')


@pytest.mark.asyncio
class TestBranchLandingMembership:
    async def test_the_review_amend_was_brought_in_by_the_parent_landing(
        self, scene: ReviewParentScene,
    ) -> None:
        membership = await branch_landing_membership(
            _git_ops(scene.root), scene.parent_amend, PARENT_BRANCH,
        )

        assert membership.introduced is True
        assert membership.landing_merge == scene.parent_landing

    @pytest.mark.parametrize('commit', ['parent_work', 'parent_landing'])
    async def test_the_branch_work_and_the_merge_itself_are_introduced(
        self, scene: ReviewParentScene, commit: str,
    ) -> None:
        sha = getattr(scene, commit)

        membership = await branch_landing_membership(_git_ops(scene.root), sha, PARENT_BRANCH)

        assert membership.introduced is True

    @pytest.mark.parametrize('commit', ['pre', 'main_only'])
    async def test_main_history_before_the_landing_is_not_introduced(
        self, scene: ReviewParentScene, commit: str,
    ) -> None:
        sha = getattr(scene, commit)

        membership = await branch_landing_membership(_git_ops(scene.root), sha, PARENT_BRANCH)

        assert membership.introduced is False
        assert membership.landing_merge == scene.parent_landing

    async def test_another_tasks_landed_work_is_not_introduced(
        self, scene: ReviewParentScene,
    ) -> None:
        membership = await branch_landing_membership(
            _git_ops(scene.root), scene.unrelated_work, PARENT_BRANCH,
        )

        assert membership.introduced is False

    async def test_a_branch_that_never_landed_has_no_landing_merge(
        self, scene: ReviewParentScene,
    ) -> None:
        membership = await branch_landing_membership(
            _git_ops(scene.root), scene.parent_amend, 'task/9999',
        )

        assert membership.landing_merge is None
        assert membership.introduced is False

    async def test_a_restored_branch_ref_does_not_change_the_answer(
        self, scene: ReviewParentScene,
    ) -> None:
        scene.restore_branch(PARENT_BRANCH, scene.parent_amend)

        membership = await branch_landing_membership(
            _git_ops(scene.root), scene.parent_amend, PARENT_BRANCH,
        )

        assert membership.introduced is True
        assert membership.landing_merge == scene.parent_landing

    async def test_a_root_git_cannot_read_raises_rather_than_answering_no(
        self, scene: ReviewParentScene, tmp_path: Path,
    ) -> None:
        plain = tmp_path / 'plain'
        plain.mkdir()

        with pytest.raises(GitQueryFailed):
            await branch_landing_membership(_git_ops(plain), scene.parent_amend, PARENT_BRANCH)
