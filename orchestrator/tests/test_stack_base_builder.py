"""Tests for orchestrator/src/orchestrator/stack_base_builder.py: a base built
from main and several branch tips in the object store, and its edges recorded
in the stack-base ledger (task 12587).

Every test runs against a REAL temp git repository.  The runner is a local
adapter over shared.git_async.run_git; history is read with rev-parse
``<c>^1`` / ``<c>^2`` and ls-tree only.

Fixture shape (``queued`` fixture):
  main: base.txt
  task/<id>, for each of four tasks: from main, one commit of its own file,
  each in its own worktree; task 9's worktree also holds an uncommitted edit.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from _stacked_repo import commit_files, git, rev_parse
from shared.git_async import run_git

from orchestrator.branch_stack import BaseEdge, EdgeKind, StackBaseLedger
from orchestrator.ref_ledger import GitRunner
from orchestrator.stack_base_builder import (
    BaseRefusal,
    BaseRefusalReason,
    BaseTip,
    BuiltBase,
    build_base,
)

pytestmark = pytest.mark.medium

EDGES_NAMESPACE = 'refs/dark-factory/stack-base-edges/'


async def _run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    result = await run_git(cmd, cwd=cwd)
    return result.returncode, result.stdout, result.stderr


async def _init_main(root: Path, writes: dict[str, str]) -> None:
    root.mkdir(parents=True)
    await git(root, 'init', '-b', 'main')
    await git(root, 'config', 'user.email', 'test@test.com')
    await git(root, 'config', 'user.name', 'Test')
    await commit_files(root, writes, 'M0: initial')


@dataclass(frozen=True)
class Queued:
    root: Path
    worktrees: dict[str, Path]
    tips: dict[str, str]

    def tip(self, task: str, kind: EdgeKind, first_enqueued_at: float) -> BaseTip:
        return BaseTip(BaseEdge(task, self.tips[task], kind), first_enqueued_at)


async def _add_task(
    root: Path, worktrees: Path, task: str, writes: dict[str, str], *, start: str = 'main',
) -> tuple[Path, str]:
    """A worktree on a new branch task/<task> at *start*, with one commit of *writes*."""
    wt = worktrees / task
    await git(root, 'worktree', 'add', '-b', f'task/{task}', str(wt), start)
    return wt, await commit_files(wt, writes, f'task {task}: own work')


async def build_queued(
    tmp_path: Path, files: dict[str, dict[str, str]], *, main_writes: dict[str, str] | None = None,
) -> Queued:
    """A repo at tmp_path/repo whose main carries *main_writes* (base.txt by
    default), and one task branch per entry of *files*, each from main with one
    commit of its writes."""
    root = tmp_path / 'repo'
    await _init_main(root, main_writes or {'base.txt': 'base\n'})
    worktrees: dict[str, Path] = {}
    tips: dict[str, str] = {}
    for task, writes in files.items():
        worktrees[task], tips[task] = await _add_task(root, tmp_path / 'worktrees', task, writes)
    return Queued(root=root, worktrees=worktrees, tips=tips)


DIRTY_TASK = '9'
DIRTY_EDIT = 's2 edited, never committed\n'


@pytest_asyncio.fixture
async def queued(tmp_path: Path) -> Queued:
    scene = await build_queued(tmp_path, {
        '10': {'s1.txt': 's1\n'},
        '9': {'s2.txt': 's2\n'},
        '3': {'s3.txt': 's3\n'},
        'x7': {'s4.txt': 's4\n'},
    })
    (scene.worktrees[DIRTY_TASK] / 's2.txt').write_text(DIRTY_EDIT)
    return scene


async def _snapshot(scene: Queued) -> dict[str, str]:
    """Every ref outside the edge namespace, and each checkout's HEAD and status."""
    refs = await git(scene.root, 'for-each-ref', '--format=%(refname) %(objectname)')
    state = {
        'refs': '\n'.join(
            line for line in refs.splitlines() if not line.startswith(EDGES_NAMESPACE)
        ),
    }
    for name, checkout in {'main': scene.root, **scene.worktrees}.items():
        state[f'{name} HEAD'] = await rev_parse(checkout, 'HEAD')
        state[f'{name} status'] = await git(checkout, 'status', '--porcelain=v1')
    return state


async def _merged_tips(commit: str, main: str, root: Path, steps: int) -> list[str]:
    """The second parents of the *steps* first-parent links from *commit* down
    to *main*, oldest first; asserts the walk ends exactly at *main*."""
    seconds: list[str] = []
    for _ in range(steps):
        seconds.append(await rev_parse(root, f'{commit}^2'))
        commit = await rev_parse(root, f'{commit}^1')
    assert commit == main
    return seconds[::-1]


async def _tree_files(root: Path, commit: str) -> set[str]:
    return set((await git(root, 'ls-tree', '-r', '--name-only', commit)).split())


async def _tree(root: Path, commit: str) -> str:
    return await rev_parse(root, f'{commit}^{{tree}}')


def _runner_pausing_after_a_base_ref(then: Callable[[], Awaitable[None]]) -> GitRunner:
    """:func:`_run`, except that once a ledger ``base`` ref has been created it
    awaits *then* before answering, so *then* runs between that create and the
    edge creates that follow it."""

    async def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
        answer = await _run(cmd, cwd=cwd)
        ref = ''.join(cmd[2:3])
        if cmd[1:2] == ['update-ref'] and ref.startswith(EDGES_NAMESPACE) and ref.endswith('/base'):
            await then()
        return answer

    return run


@pytest.mark.asyncio
class TestBuildBase:
    async def test_four_tips_are_built_into_a_base_without_touching_a_worktree(
        self, queued: Queued,
    ) -> None:
        tips = [
            queued.tip('10', EdgeKind.LOCK, 100.0),
            queued.tip('x7', EdgeKind.DEPENDENCY, 200.0),
            queued.tip('3', EdgeKind.LOCK, 50.0),
            queued.tip('9', EdgeKind.DEPENDENCY, 100.0),
        ]
        before = await _snapshot(queued)

        built = await build_base(_run, queued.root, main='main', tips=tips)

        assert isinstance(built, BuiltBase)
        main = await rev_parse(queued.root, 'main')
        assert built.main == main
        in_order = ['3', '9', '10', 'x7']
        assert [tip.edge.task for tip in built.tips] == in_order
        assert await _tree_files(queued.root, built.commit) == {
            'base.txt', 's1.txt', 's2.txt', 's3.txt', 's4.txt',
        }
        assert await _merged_tips(built.commit, main, queued.root, steps=4) == [
            queued.tips[task] for task in in_order
        ]
        assert await _snapshot(queued) == before
        assert (queued.worktrees[DIRTY_TASK] / 's2.txt').read_text() == DIRTY_EDIT
        assert built.edges == frozenset(tip.edge for tip in tips)
        read = await StackBaseLedger(queued.root, _run).edges_of(built.commit)
        assert read.names(built.edges)

    async def test_a_tip_that_is_main_still_gets_its_own_commit(self, tmp_path: Path) -> None:
        scene = await build_queued(tmp_path, {})
        main = await rev_parse(scene.root, 'main')
        tip = BaseTip(BaseEdge('5', main, EdgeKind.LOCK), 1.0)

        built = await build_base(_run, scene.root, main='main', tips=[tip])

        assert isinstance(built, BuiltBase)
        assert built.commit != main
        assert await rev_parse(scene.root, f'{built.commit}^1') == main
        assert await _tree(scene.root, built.commit) == await _tree(scene.root, main)

    async def test_a_tip_already_merged_into_main_still_gets_its_own_commit(
        self, tmp_path: Path,
    ) -> None:
        scene = await build_queued(tmp_path, {'6': {'s6.txt': 's6\n'}})
        await git(scene.root, 'merge', '--no-ff', '-m', 'land task 6', 'task/6')
        main = await rev_parse(scene.root, 'main')

        built = await build_base(
            _run, scene.root, main='main', tips=[scene.tip('6', EdgeKind.DEPENDENCY, 1.0)],
        )

        assert isinstance(built, BuiltBase)
        assert built.commit != main
        assert await _merged_tips(built.commit, main, scene.root, steps=1) == [scene.tips['6']]
        assert await _tree(scene.root, built.commit) == await _tree(scene.root, main)

    @pytest.mark.parametrize('dependent_first', [False, True])
    async def test_a_tip_whose_history_holds_an_earlier_tip_merges_cleanly(
        self, tmp_path: Path, dependent_first: bool,
    ) -> None:
        scene = await build_queued(tmp_path, {'40': {'a.txt': 'a\n'}})
        _, dependent_tip = await _add_task(
            scene.root, tmp_path / 'worktrees', '41', {'b.txt': 'b\n'}, start=scene.tips['40'],
        )
        earlier = scene.tip('40', EdgeKind.LOCK, 2.0 if dependent_first else 1.0)
        dependent = BaseTip(BaseEdge('41', dependent_tip, EdgeKind.DEPENDENCY), 1.5)
        main = await rev_parse(scene.root, 'main')

        built = await build_base(_run, scene.root, main='main', tips=[earlier, dependent])

        assert isinstance(built, BuiltBase)
        in_order = [dependent, earlier] if dependent_first else [earlier, dependent]
        assert list(built.tips) == in_order
        assert await _merged_tips(built.commit, main, scene.root, steps=2) == [
            tip.edge.tip for tip in in_order
        ]
        assert await _tree_files(scene.root, built.commit) == {'base.txt', 'a.txt', 'b.txt'}

    async def test_two_builds_of_the_same_tips_at_the_same_instant_make_two_bases(
        self, queued: Queued, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv('GIT_AUTHOR_DATE', '1700000000 +0000')
        monkeypatch.setenv('GIT_COMMITTER_DATE', '1700000000 +0000')
        tips = [queued.tip('3', EdgeKind.LOCK, 1.0), queued.tip('10', EdgeKind.DEPENDENCY, 2.0)]
        concurrent: list[BuiltBase | BaseRefusal] = []

        async def build_the_same_tips() -> None:
            concurrent.append(await build_base(_run, queued.root, main='main', tips=tips))

        built = await build_base(
            _runner_pausing_after_a_base_ref(build_the_same_tips),
            queued.root, main='main', tips=tips,
        )

        assert isinstance(built, BuiltBase)
        [other] = concurrent
        assert isinstance(other, BuiltBase)
        assert other.commit != built.commit
        assert await _tree(queued.root, other.commit) == await _tree(queued.root, built.commit)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

SHARED = 'shared.txt'
MAIN_WITH_SHARED = {'base.txt': 'base\n', SHARED: 'one line\n'}
MISSING_SHA = ('0123456789abcdef' * 3)[:40]


def _runner_refusing(subcommand: str, *, ref_suffix: str = '') -> GitRunner:
    """:func:`_run`, except that ``git <subcommand>`` answers rc 128; given
    *ref_suffix*, only when its first argument ends in it."""

    async def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
        if cmd[1:2] == [subcommand] and ''.join(cmd[2:3]).endswith(ref_suffix):
            return 128, '', 'fatal: injected failure'
        return await _run(cmd, cwd=cwd)

    return run


async def _recorded_edge_refs(root: Path) -> list[str]:
    return (await git(root, 'for-each-ref', '--format=%(refname)', EDGES_NAMESPACE)).split()


@pytest_asyncio.fixture
async def clashing(tmp_path: Path) -> Queued:
    return await build_queued(
        tmp_path,
        {'21': {SHARED: 'twenty-one\n'}, '22': {SHARED: 'twenty-two\n'}},
        main_writes=MAIN_WITH_SHARED,
    )


@pytest.mark.asyncio
class TestBuildBaseRefuses:
    async def test_tips_that_do_not_merge_together(self, clashing: Queued) -> None:
        first = clashing.tip('21', EdgeKind.LOCK, 10.0)
        later = clashing.tip('22', EdgeKind.DEPENDENCY, 20.0)
        before = await _snapshot(clashing)

        refusal = await build_base(_run, clashing.root, main='main', tips=[later, first])

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.TIPS_DO_NOT_MERGE
        assert refusal.tips == (first, later)
        assert refusal.failed_tip == later
        assert SHARED in refusal.conflicted_paths
        assert await _recorded_edge_refs(clashing.root) == []
        assert await _snapshot(clashing) == before

    async def test_a_tip_that_conflicts_with_main(self, tmp_path: Path) -> None:
        scene = await build_queued(
            tmp_path, {'31': {SHARED: 'thirty-one\n'}}, main_writes=MAIN_WITH_SHARED,
        )
        await commit_files(scene.root, {SHARED: 'main moved\n'}, 'M1: main rewrites the line')
        tip = scene.tip('31', EdgeKind.LOCK, 1.0)

        refusal = await build_base(_run, scene.root, main='main', tips=[tip])

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.TIPS_DO_NOT_MERGE
        assert refusal.failed_tip == tip
        assert SHARED in refusal.conflicted_paths
        assert await _recorded_edge_refs(scene.root) == []

    async def test_a_tip_naming_no_object_is_a_git_failure(self, queued: Queued) -> None:
        present = queued.tip('3', EdgeKind.LOCK, 1.0)
        missing = BaseTip(BaseEdge('42', MISSING_SHA, EdgeKind.DEPENDENCY), 2.0)

        refusal = await build_base(_run, queued.root, main='main', tips=[missing, present])

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.GIT_FAILED
        assert refusal.tips == (present, missing)
        assert refusal.failed_tip == missing
        assert refusal.conflicted_paths == ()
        assert refusal.detail
        assert await _recorded_edge_refs(queued.root) == []

    async def test_a_main_that_does_not_resolve_is_a_git_failure(self, queued: Queued) -> None:
        tip = queued.tip('3', EdgeKind.LOCK, 1.0)

        refusal = await build_base(_run, queued.root, main='no-such-branch', tips=[tip])

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.GIT_FAILED
        assert refusal.failed_tip is None
        assert refusal.tips == (tip,)
        assert refusal.detail

    async def test_edges_that_do_not_read_back_refuse_the_base(self, queued: Queued) -> None:
        tips = [queued.tip('3', EdgeKind.LOCK, 1.0), queued.tip('9', EdgeKind.DEPENDENCY, 2.0)]

        refusal = await build_base(
            _runner_refusing('update-ref'), queued.root, main='main', tips=tips,
        )

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.EDGES_UNRECORDED
        assert refusal.tips == tuple(tips)
        assert refusal.failed_tip is None
        assert 'absent' in refusal.detail

    async def test_edges_written_only_in_part_refuse_the_base(self, queued: Queued) -> None:
        tips = [queued.tip('3', EdgeKind.LOCK, 1.0), queued.tip('9', EdgeKind.DEPENDENCY, 2.0)]

        refusal = await build_base(
            _runner_refusing('update-ref', ref_suffix='/edges/lock/3'),
            queued.root, main='main', tips=tips,
        )

        assert isinstance(refusal, BaseRefusal)
        assert refusal.reason is BaseRefusalReason.EDGES_UNRECORDED
        assert refusal.tips == tuple(tips)
        assert 'recorded' in refusal.detail
        assert 'dependency 9' in refusal.detail

    async def test_no_tips_is_a_caller_error(self, queued: Queued) -> None:
        with pytest.raises(ValueError):
            await build_base(_run, queued.root, main='main', tips=[])

    async def test_two_tips_for_one_task_is_a_caller_error(self, queued: Queued) -> None:
        tips = [queued.tip('3', EdgeKind.LOCK, 1.0), queued.tip('3', EdgeKind.DEPENDENCY, 2.0)]

        with pytest.raises(ValueError) as raised:
            await build_base(_run, queued.root, main='main', tips=tips)

        assert "'3'" in str(raised.value)


class TestBaseTip:
    @pytest.mark.parametrize('when', [math.inf, -math.inf, math.nan])
    def test_a_first_enqueue_time_that_is_not_finite_is_rejected(self, when: float) -> None:
        with pytest.raises(ValueError) as raised:
            BaseTip(BaseEdge('3', 'a' * 40, EdgeKind.LOCK), when)

        assert repr(when) in str(raised.value)


class TestBuiltBase:
    TIPS = (BaseTip(BaseEdge('3', 'b' * 40, EdgeKind.LOCK), 1.0),)

    @pytest.mark.parametrize('commit', ['abc123', 'main', 'A' * 40, ''])
    def test_a_commit_that_is_not_a_full_sha_is_rejected(self, commit: str) -> None:
        with pytest.raises(ValueError) as raised:
            BuiltBase(commit, 'c' * 40, self.TIPS)

        assert repr(commit) in str(raised.value)

    @pytest.mark.parametrize('main', ['abc123', 'main', 'A' * 40, ''])
    def test_a_main_that_is_not_a_full_sha_is_rejected(self, main: str) -> None:
        with pytest.raises(ValueError) as raised:
            BuiltBase('a' * 40, main, self.TIPS)

        assert repr(main) in str(raised.value)

    def test_needs_tips(self) -> None:
        with pytest.raises(ValueError):
            BuiltBase('a' * 40, 'c' * 40, ())

    def test_holds_one_tip_per_task(self) -> None:
        again = BaseTip(BaseEdge('3', 'd' * 40, EdgeKind.DEPENDENCY), 2.0)

        with pytest.raises(ValueError) as raised:
            BuiltBase('a' * 40, 'c' * 40, (*self.TIPS, again))

        assert "'3'" in str(raised.value)

    def test_a_base_that_is_main_is_rejected(self) -> None:
        with pytest.raises(ValueError) as raised:
            BuiltBase('c' * 40, 'c' * 40, self.TIPS)

        assert 'c' * 40 in str(raised.value)


class TestBaseRefusal:
    def _tip(self, task: str) -> BaseTip:
        return BaseTip(BaseEdge(task, 'a' * 40, EdgeKind.LOCK), 1.0)

    def test_needs_tips(self) -> None:
        with pytest.raises(ValueError):
            BaseRefusal(BaseRefusalReason.GIT_FAILED, ())

    def test_tips_that_do_not_merge_name_the_failed_tip(self) -> None:
        with pytest.raises(ValueError):
            BaseRefusal(BaseRefusalReason.TIPS_DO_NOT_MERGE, (self._tip('3'),))

    def test_the_failed_tip_is_one_of_the_tips(self) -> None:
        with pytest.raises(ValueError) as raised:
            BaseRefusal(
                BaseRefusalReason.GIT_FAILED, (self._tip('3'),), failed_tip=self._tip('4'),
            )

        assert "'4'" in str(raised.value)

    @pytest.mark.parametrize(
        'reason', [BaseRefusalReason.GIT_FAILED, BaseRefusalReason.EDGES_UNRECORDED],
    )
    def test_only_tips_that_do_not_merge_carry_conflicted_paths(
        self, reason: BaseRefusalReason,
    ) -> None:
        with pytest.raises(ValueError) as raised:
            BaseRefusal(reason, (self._tip('3'),), conflicted_paths=(SHARED,))

        assert str(reason) in str(raised.value)
