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
    RestackScene,
    build_restack_scene,
    git,
    make_repo,
    rev_parse,
)

from orchestrator.branch_stack import StackRecordState
from orchestrator.git_ops import _run
from orchestrator.own_work_replay import (
    OwnWorkReplay,
    ReplayOutcome,
    replay_own_work_onto_main,
)
from orchestrator.rebase_recovery import operation_still_in_progress

_D_BRANCH = 'task/D'


@pytest_asyncio.fixture
async def scene(tmp_path: Path) -> RestackScene:
    return await build_restack_scene(await make_repo(tmp_path / 'repo'))


async def _replay(scene: RestackScene) -> OwnWorkReplay:
    return await replay_own_work_onto_main(
        _run, scene.d_worktree, ledger=scene.ledger, branch=_D_BRANCH, main_ref='main',
    )


async def _is_ancestor(cwd: Path, ancestor: str, descendant: str) -> bool:
    rc, _, _ = await _run(['git', 'merge-base', '--is-ancestor', ancestor, descendant], cwd=cwd)
    return rc == 0


async def _d_tip(scene: RestackScene) -> str:
    return await rev_parse(scene.root, _D_BRANCH)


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
