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

from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from _stacked_repo import commit_files, git, rev_parse
from orchestrator.stack_base_builder import BaseTip, BuiltBase, build_base
from shared.git_async import run_git

from orchestrator.branch_stack import BaseEdge, EdgeKind, StackBaseLedger

EDGES_NAMESPACE = 'refs/dark-factory/stack-base-edges/'


async def _run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    result = await run_git(cmd, cwd=cwd)
    return result.returncode, result.stdout, result.stderr


async def _init_main(root: Path) -> None:
    root.mkdir(parents=True)
    await git(root, 'init', '-b', 'main')
    await git(root, 'config', 'user.email', 'test@test.com')
    await git(root, 'config', 'user.name', 'Test')
    await commit_files(root, {'base.txt': 'base\n'}, 'M0: initial')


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


async def build_queued(tmp_path: Path, files: dict[str, dict[str, str]]) -> Queued:
    """A repo at tmp_path/repo whose main carries base.txt, and one task branch
    per entry of *files*, each from main with one commit of its writes."""
    root = tmp_path / 'repo'
    await _init_main(root)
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
