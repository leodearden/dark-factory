"""replay_own_work_onto_main: a stacked branch's own commits replayed onto main (task 10474).

The commits above the branch's recorded stack base move onto main; a conflict
pauses the replay rather than aborting it, and the record is dropped only once
the replay is complete.  Real temp git repositories (``_stacked_repo``'s PRD
row 42 scene); a git failure is forced only through the PATH git shim.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
from _git_fault_shim import fail_git
from _stacked_repo import (
    D_FILE,
    P_FILE,
    RestackScene,
    build_restack_scene,
    commit_files,
    git,
    make_repo,
    rev_parse,
)

from orchestrator.branch_stack import StackRecordState
from orchestrator.git_ops import _run
from orchestrator.own_work_replay import (
    OwnWorkReplay,
    ReplayOutcome,
    abort_own_work_replay,
    continue_own_work_replay,
    replay_own_work_onto_main,
)
from orchestrator.rebase_recovery import operation_still_in_progress

_D_BRANCH = 'task/D'


@pytest_asyncio.fixture
async def scene(tmp_path: Path) -> RestackScene:
    return await build_restack_scene(await make_repo(tmp_path / 'repo'))


@pytest_asyncio.fixture
async def conflict_scene(tmp_path: Path) -> RestackScene:
    """d1 rewrites p.txt over P's old tip; P's new tip, which rewrites it
    differently, has landed on main, so replaying d1 onto main conflicts."""
    scene = await build_restack_scene(await make_repo(tmp_path / 'repo'), conflicting=True)
    await git(scene.root, 'merge', '--no-ff', '-m', 'land task/P', 'task/P')
    return scene


async def _replay(scene: RestackScene) -> OwnWorkReplay:
    return await replay_own_work_onto_main(
        _run, scene.d_worktree, ledger=scene.ledger, branch=_D_BRANCH, main_ref='main',
    )


async def _is_ancestor(cwd: Path, ancestor: str, descendant: str) -> bool:
    rc, _, _ = await _run(['git', 'merge-base', '--is-ancestor', ancestor, descendant], cwd=cwd)
    return rc == 0


async def _d_tip(scene: RestackScene) -> str:
    return await rev_parse(scene.root, _D_BRANCH)


async def _resolve(scene: RestackScene, content: str) -> None:
    (scene.d_worktree / P_FILE).write_text(content)
    await git(scene.d_worktree, 'add', '--', P_FILE)


async def _continue(scene: RestackScene, paused: OwnWorkReplay) -> OwnWorkReplay:
    return await continue_own_work_replay(_run, paused, ledger=scene.ledger)


@pytest.mark.asyncio
class TestCleanReplay:
    async def test_own_work_moves_onto_main_and_the_record_is_dropped(
        self, scene: RestackScene,
    ) -> None:
        result = await _replay(scene)

        new_tip = await rev_parse(scene.d_worktree, 'HEAD')
        assert result.outcome is ReplayOutcome.COMPLETED
        assert result.new_tip == new_tip
        assert await _is_ancestor(scene.root, scene.main_tip, new_tip)
        assert not await _is_ancestor(scene.root, scene.p_old, new_tip)
        own_paths = await git(scene.d_worktree, 'diff', '--name-only', 'main', 'HEAD')
        assert own_paths.split() == [D_FILE]
        assert (await scene.ledger.read(_D_BRANCH)).state is StackRecordState.ABSENT
        assert result.base == scene.p_old
        assert result.onto == scene.main_tip
        assert result.old_tip == scene.d_tip


@pytest.mark.asyncio
class TestReplayNotStarted:
    async def test_a_branch_with_no_record_is_not_stacked(self, scene: RestackScene) -> None:
        await scene.ledger.forget(_D_BRANCH)

        result = await _replay(scene)

        assert result.outcome is ReplayOutcome.NOT_STACKED
        assert await _d_tip(scene) == scene.d_tip

    async def test_an_unreadable_record_refuses(
        self, scene: RestackScene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        fail_git(monkeypatch, tmp_path / 'bin', 'for-each-ref*')

        result = await _replay(scene)

        assert result.outcome is ReplayOutcome.REFUSED
        assert 'unreadable' in result.detail
        assert await _d_tip(scene) == scene.d_tip

    async def test_a_record_not_below_the_tip_refuses(self, scene: RestackScene) -> None:
        await scene.ledger.record(_D_BRANCH, scene.p_new)

        result = await _replay(scene)

        assert result.outcome is ReplayOutcome.REFUSED
        assert await _d_tip(scene) == scene.d_tip
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_new)

    async def test_a_dirty_worktree_refuses_without_starting_a_rebase(
        self, scene: RestackScene,
    ) -> None:
        (scene.d_worktree / D_FILE).write_text('uncommitted\n')

        result = await _replay(scene)

        assert result.outcome is ReplayOutcome.REFUSED
        assert not operation_still_in_progress(scene.d_worktree)
        assert (scene.d_worktree / D_FILE).read_text() == 'uncommitted\n'
        assert await _d_tip(scene) == scene.d_tip
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)


@pytest.mark.asyncio
class TestRecordKeptWhenItCannotBeDropped:
    async def test_a_failed_drop_is_a_check_failure_and_the_record_stays(
        self, scene: RestackScene, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        fail_git(monkeypatch, tmp_path / 'bin', 'update-ref -d*')

        result = await _replay(scene)

        assert result.outcome is ReplayOutcome.CHECK_FAILED
        assert scene.ledger.ref_for(_D_BRANCH) in result.detail
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)
        assert await _is_ancestor(scene.root, scene.main_tip, await _d_tip(scene))


@pytest.mark.asyncio
class TestConflictPausesTheReplay:
    async def test_rows_17_and_26_pause_then_continue_to_completion(
        self, conflict_scene: RestackScene,
    ) -> None:
        scene = conflict_scene

        paused = await _replay(scene)

        assert paused.outcome is ReplayOutcome.PAUSED
        assert paused.conflicted_paths == (P_FILE,)
        assert operation_still_in_progress(scene.d_worktree)
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)

        await _resolve(scene, 'resolved\n')
        done = await _continue(scene, paused)

        new_tip = await rev_parse(scene.d_worktree, 'HEAD')
        assert done.outcome is ReplayOutcome.COMPLETED
        assert done.new_tip == new_tip
        assert await _is_ancestor(scene.root, await rev_parse(scene.root, 'main'), new_tip)
        assert not await _is_ancestor(scene.root, scene.p_old, new_tip)
        assert not operation_still_in_progress(scene.d_worktree)
        assert (await scene.ledger.read(_D_BRANCH)).state is StackRecordState.ABSENT

    async def test_two_conflicting_own_commits_pause_twice(
        self, conflict_scene: RestackScene,
    ) -> None:
        scene = conflict_scene
        await commit_files(scene.d_worktree, {P_FILE: 'd edits p again\n'}, 'd2: more own work')

        paused = await _replay(scene)
        assert paused.outcome is ReplayOutcome.PAUSED

        await _resolve(scene, 'resolved\n')
        paused_again = await _continue(scene, paused)

        assert paused_again.outcome is ReplayOutcome.PAUSED
        assert paused_again.conflicted_paths == (P_FILE,)
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)

        await _resolve(scene, 'resolved again\n')
        done = await _continue(scene, paused_again)

        assert done.outcome is ReplayOutcome.COMPLETED
        assert (await scene.ledger.read(_D_BRANCH)).state is StackRecordState.ABSENT

    async def test_continuing_an_unresolved_conflict_stays_paused(
        self, conflict_scene: RestackScene,
    ) -> None:
        scene = conflict_scene
        paused = await _replay(scene)

        still = await _continue(scene, paused)

        assert still.outcome is ReplayOutcome.PAUSED
        assert still.conflicted_paths == (P_FILE,)
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)

    async def test_row_27_abort_puts_branch_and_record_back(
        self, conflict_scene: RestackScene,
    ) -> None:
        scene = conflict_scene
        paused = await _replay(scene)

        aborted = await abort_own_work_replay(_run, paused)

        assert aborted.outcome is ReplayOutcome.ABORTED
        assert await _d_tip(scene) == scene.d_tip
        assert not operation_still_in_progress(scene.d_worktree)
        assert (await scene.ledger.read(_D_BRANCH)).names(scene.p_old)


@pytest.mark.asyncio
class TestOnlyAPausedReplayContinuesOrAborts:
    async def test_continue_refuses_a_completed_replay(self, scene: RestackScene) -> None:
        completed = await _replay(scene)

        with pytest.raises(ValueError, match='completed'):
            await _continue(scene, completed)

    async def test_abort_refuses_a_completed_replay(self, scene: RestackScene) -> None:
        completed = await _replay(scene)

        with pytest.raises(ValueError, match='completed'):
            await abort_own_work_replay(_run, completed)


class TestResultInvariants:
    def test_completed_needs_a_new_tip(self) -> None:
        with pytest.raises(ValueError, match='completed'):
            OwnWorkReplay(
                outcome=ReplayOutcome.COMPLETED, branch=_D_BRANCH, worktree=Path('/wt'),
                onto='a' * 40, base='b' * 40, old_tip='c' * 40,
            )

    def test_paused_needs_onto_base_and_old_tip(self) -> None:
        with pytest.raises(ValueError, match='paused'):
            OwnWorkReplay(
                outcome=ReplayOutcome.PAUSED, branch=_D_BRANCH, worktree=Path('/wt'),
                onto=None, base='b' * 40, old_tip='c' * 40,
            )
