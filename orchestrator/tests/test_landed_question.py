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
from _git_fault_shim import answer_git, fail_git
from _stacked_repo import add_worktree, commit_files, git, make_repo, rev_parse

from orchestrator.git_ops import GitOps, _run
from orchestrator.landed_question import (
    BuiltOnStart,
    LandedAnswer,
    LandedVerdict,
    RecordedLanding,
    answer_landed_question,
)

pytestmark = pytest.mark.medium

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


async def _reapply_resolving_conflict(scene: Scene, commit: str, path: str, resolved: str) -> str:
    """Cherry-pick *commit* onto main as the queue would, expecting a conflict
    on *path*, and resolve it to *resolved*.  Returns the re-applied commit."""
    rc, _, err = await _run(['git', 'cherry-pick', commit], cwd=scene.root)
    assert rc != 0, f'the cherry-pick of {commit} was expected to conflict'
    (scene.root / path).write_text(resolved)
    await git(scene.root, 'add', '--', path)
    await git(scene.root, '-c', 'core.editor=true', 'cherry-pick', '--continue')
    return await rev_parse(scene.root, 'HEAD')


async def _two_tips_of_one_base(scene: Scene) -> str:
    """task/T (t1 adds t.txt) is cut from the start's main beside task/S, and
    worktree N builds a base on both.  Returns T's tip."""
    t_wt = await add_worktree(scene.git_ops, 'T', scene.start.main_tip)
    t1 = await commit_files(t_wt, {'t.txt': 't\n'}, 't1: add t.txt')
    n_wt = await add_worktree(scene.git_ops, 'N', scene.start.main_tip)
    await git(n_wt, 'merge', '--no-ff', '-m', 'N: built on S and T', 'task/S', 'task/T')
    return t1


def _after_start(commit: str | None = None) -> RecordedLanding:
    return RecordedLanding(at=1001.0, commit=commit)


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
class TestMainIsResolvedOnce:
    async def test_every_read_asks_of_the_one_resolution_of_main(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        landed = await _merge_into_main(scene, 'task/S')
        answer_git(
            monkeypatch, tmp_path / 'bin', 'rev-parse --verify refs/heads/main*',
            scene.start.main_tip,
        )

        verdict = await _ask(scene, scene.s1, (_after_start(landed),))

        assert verdict.answer is LandedAnswer.NOT_LANDED

    async def test_an_unresolvable_main_is_unknown(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        await _merge_into_main(scene, 'task/S')
        fail_git(monkeypatch, tmp_path / 'bin', 'rev-parse --verify refs/heads/main*')

        verdict = await _ask(scene, scene.s1)

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert 'main' in verdict.detail


@pytest.mark.asyncio
class TestTwoTipsOfOneBaseAskedIndependently:
    async def test_only_the_merged_tip_landed(self, scene: Scene) -> None:
        t1 = await _two_tips_of_one_base(scene)
        await _merge_into_main(scene, 'task/S')

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON
        assert (await _ask(scene, t1)).answer is LandedAnswer.NOT_LANDED

    async def test_one_tip_landed_as_built_on_and_the_other_changed(self, scene: Scene) -> None:
        t1 = await _two_tips_of_one_base(scene)
        await _merge_into_main(scene, 'task/S')
        await commit_files(scene.root, {'t.txt': 't by main\n'}, 'main writes t.txt')
        t_landed = await _reapply_resolving_conflict(scene, t1, 't.txt', 't resolved\n')

        assert (await _ask(scene, scene.s1)).answer is LandedAnswer.LANDED_AS_BUILT_ON
        assert (await _ask(scene, t1, (_after_start(t_landed),))).answer is (
            LandedAnswer.LANDED_CHANGED
        )


@pytest.mark.asyncio
class TestRecordedLandingAfterTheStart:
    async def test_open_question_7_a_conflict_resolved_reapply_is_never_as_built_on(
        self, scene: Scene,
    ) -> None:
        await commit_files(scene.root, {'f.txt': _f_text(e='e by main')}, 'main rewrites e')
        landed = await _reapply_resolving_conflict(
            scene, scene.s1, 'f.txt', _f_text(e='e resolved'),
        )

        unrecorded = await _ask(scene, scene.s1)
        recorded = await _ask(scene, scene.s1, (_after_start(landed),))

        settle_premise = (
            'a range re-applied with a resolved conflict read as landed as built on; '
            'the settle (task 12590) relies on it never doing so'
        )
        assert unrecorded.answer is not LandedAnswer.LANDED_AS_BUILT_ON, settle_premise
        assert recorded.answer is not LandedAnswer.LANDED_AS_BUILT_ON, settle_premise
        assert unrecorded.answer is LandedAnswer.NOT_LANDED
        assert recorded.answer is LandedAnswer.LANDED_CHANGED
        assert landed in recorded.detail

    async def test_row_16_a_clean_reapply_over_a_changed_context_line(self, scene: Scene) -> None:
        await commit_files(scene.root, {'f.txt': _f_text(c='c by main')}, 'main rewrites c')
        await git(scene.root, 'cherry-pick', scene.s1)
        landed = await rev_parse(scene.root, 'HEAD')

        assert (await _ask(scene, scene.s1, (_after_start(landed),))).answer is (
            LandedAnswer.LANDED_CHANGED
        )

    async def test_a_landing_naming_no_commit_is_placed_by_its_time(self, scene: Scene) -> None:
        await _main_moves_elsewhere(scene)

        after = await _ask(scene, scene.s1, (RecordedLanding(at=1001.0),))
        before = await _ask(scene, scene.s1, (RecordedLanding(at=999.0),))

        assert after.answer is LandedAnswer.LANDED_CHANGED
        assert after.detail
        assert before.answer is LandedAnswer.NOT_LANDED

    async def test_row_39_a_commit_already_on_main_at_the_start_does_not_count(
        self, scene: Scene,
    ) -> None:
        before_l0 = scene.start.main_tip
        l0 = await _merge_into_main(scene, 'task/S')
        s_wt = scene.git_ops.worktree_base / 'S'
        await git(s_wt, 'reset', '--hard', l0)
        s2 = await commit_files(s_wt, {'f.txt': _f_text(e='e by S', h='h by S')}, 's2: reopened')
        landings = (_after_start(l0),)

        reopened = await answer_landed_question(
            scene.git_ops, tip=s2, start=BuiltOnStart(main_tip=l0, at=1000.0), landings=landings,
        )
        control = await answer_landed_question(
            scene.git_ops, tip=s2, start=BuiltOnStart(main_tip=before_l0, at=1000.0),
            landings=landings,
        )

        assert reopened.answer is LandedAnswer.NOT_LANDED
        assert control.answer is LandedAnswer.LANDED_CHANGED


@pytest.mark.asyncio
class TestRow18LandingsUnreadable:
    async def test_a_landing_commit_naming_no_object_is_unknown(self, scene: Scene) -> None:
        await _main_moves_elsewhere(scene)

        verdict = await _ask(scene, scene.s1, (_after_start(_NO_OBJECT),))

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert verdict.detail

    async def test_a_start_main_tip_naming_no_object_is_unknown(self, scene: Scene) -> None:
        landed = await _main_moves_elsewhere(scene)

        verdict = await answer_landed_question(
            scene.git_ops, tip=scene.s1, start=BuiltOnStart(main_tip=_NO_OBJECT, at=1000.0),
            landings=(_after_start(landed),),
        )

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert verdict.detail

    async def test_a_failing_ancestry_read_is_unknown(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        landed = await _main_moves_elsewhere(scene)
        fail_git(monkeypatch, tmp_path / 'bin', 'merge-base --is-ancestor*')

        verdict = await _ask(scene, scene.s1, (_after_start(landed),))

        assert verdict.answer is LandedAnswer.UNKNOWN
        assert verdict.detail


@pytest.mark.asyncio
class TestTipIsACommit:
    async def test_a_tip_that_is_not_a_full_sha_is_refused(self, scene: Scene) -> None:
        with pytest.raises(ValueError, match='task/S'):
            await _ask(scene, 'task/S')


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

    def test_a_landed_changed_verdict_needs_a_detail(self) -> None:
        with pytest.raises(ValueError, match='landed_changed'):
            LandedVerdict(LandedAnswer.LANDED_CHANGED)
