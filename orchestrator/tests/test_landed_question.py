"""answer_landed_question: has the work under one built-on tip landed? (task 10474)

Real temp git repositories (``_stacked_repo``); a git failure is forced only
through the PATH git shim.  Row numbers are the early-start PRD's
(plans/early-start-on-predecessor-branch-prd.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from _git_fault_shim import fail_git
from _stacked_repo import add_worktree, commit_files, git, make_repo, rev_parse

from orchestrator.git_ops import GitOps
from orchestrator.landed_question import (
    BuiltOnStart,
    LandedAnswer,
    LandedVerdict,
    RecordedLanding,
    answer_landed_question,
)

_F_LINES = tuple('abcdefghij')
_NO_OBJECT = 'deadbeef' * 5


def _f_text(**rewrites: str) -> str:
    """f.txt's ten distinct lines a..j, each named line replaced by its rewrite."""
    return ''.join(f'{rewrites.get(line, line)}\n' for line in _F_LINES)


@dataclass(frozen=True)
class Scene:
    """main carries f.txt (lines a..j); task/S's s1 rewrites line 'e'; the
    start built on S's tip while main was at ``start.main_tip``."""

    git_ops: GitOps
    s1: str
    start: BuiltOnStart

    @property
    def root(self) -> Path:
        return self.git_ops.project_root


@pytest_asyncio.fixture
async def scene(tmp_path: Path) -> Scene:
    git_ops = await make_repo(tmp_path / 'repo')
    start_main = await commit_files(git_ops.project_root, {'f.txt': _f_text()}, 'main: f.txt')
    s_wt = await add_worktree(git_ops, 'S', 'main')
    s1 = await commit_files(s_wt, {'f.txt': _f_text(e='e by S')}, 's1: rewrite line e')
    return Scene(git_ops=git_ops, s1=s1, start=BuiltOnStart(main_tip=start_main, at=1000.0))


async def _ask(
    scene: Scene, tip: str, landings: tuple[RecordedLanding, ...] = (),
) -> LandedVerdict:
    return await answer_landed_question(
        scene.git_ops, tip=tip, start=scene.start, landings=landings,
    )


async def _merge_into_main(scene: Scene, ref: str) -> str:
    await git(scene.root, 'merge', '--no-ff', '-m', f'merge {ref}', ref)
    return await rev_parse(scene.root, 'HEAD')


async def _main_moves_elsewhere(scene: Scene) -> str:
    return await commit_files(scene.root, {'m.txt': 'm\n'}, 'main moves in another file')


@pytest.mark.asyncio
class TestContainedTipLandedAsBuiltOn:
    async def test_row_13_the_tip_merged_into_main(self, scene: Scene) -> None:
        await _merge_into_main(scene, 'task/S')

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON

    async def test_row_14_a_later_tip_of_the_branch_merged_into_main(self, scene: Scene) -> None:
        s_wt = scene.git_ops.worktree_base / 'S'
        await commit_files(s_wt, {'s2.txt': 's2\n'}, 's2: another file')
        await _merge_into_main(scene, 'task/S')

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON

    async def test_row_15_a_clean_reapply_with_the_same_patch_id(self, scene: Scene) -> None:
        await _main_moves_elsewhere(scene)
        await git(scene.root, 'cherry-pick', scene.s1)

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON


@pytest.mark.asyncio
class TestUncontainedTipWithNoLanding:
    async def test_an_unlanded_tip_is_not_landed(self, scene: Scene) -> None:
        await _main_moves_elsewhere(scene)

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.NOT_LANDED


@pytest.mark.asyncio
class TestRow18ContainmentUnreadable:
    async def test_a_tip_naming_no_object_is_unknown(self, scene: Scene) -> None:
        verdict = await _ask(scene, _NO_OBJECT)

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert verdict.detail

    async def test_a_failing_cherry_read_is_unknown(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        await _merge_into_main(scene, 'task/S')
        fail_git(monkeypatch, tmp_path / 'bin', 'cherry*')

        verdict = await _ask(scene, scene.s1)

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert verdict.detail


@pytest.mark.asyncio
class TestTwoTipsOfOneBaseAskedIndependently:
    async def test_only_the_merged_tip_landed(self, scene: Scene) -> None:
        t_wt = await add_worktree(scene.git_ops, 'T', scene.start.main_tip)
        t1 = await commit_files(t_wt, {'t.txt': 't\n'}, 't1: add t.txt')
        n_wt = await add_worktree(scene.git_ops, 'N', scene.start.main_tip)
        await git(n_wt, 'merge', '--no-ff', '-m', 'N: built on S and T', 'task/S', 'task/T')
        await _merge_into_main(scene, 'task/S')

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON
        assert (await _ask(scene, t1)).answer is LandedAnswer.NOT_LANDED


class TestValueInvariants:
    def test_a_start_needs_a_full_sha(self) -> None:
        with pytest.raises(ValueError, match='not-a-sha'):
            BuiltOnStart(main_tip='not-a-sha', at=1000.0)

    def test_a_landing_commit_must_be_a_full_sha_when_named(self) -> None:
        assert RecordedLanding(at=1000.0).commit is None
        with pytest.raises(ValueError, match='abc123'):
            RecordedLanding(at=1000.0, commit='abc123')

    def test_an_unknown_verdict_needs_a_detail(self) -> None:
        with pytest.raises(ValueError, match='unknown'):
            LandedVerdict(LandedAnswer.UNKNOWN)
