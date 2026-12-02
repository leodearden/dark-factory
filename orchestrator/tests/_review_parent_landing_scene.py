"""A real repository where a review's parent task landed its amend into main by a ``--no-ff`` merge.

``task/5494`` (the parent) branches off main, commits its work and then a
review ``amend: ...`` commit, and lands as ``Merge task/5494 into main``.
``task/7777`` (an unrelated task) lands after it the same way.  Both branch
refs are then deleted, as worktree cleanup does, so only the merge markers on
main remain.

A consumer imports the ``scene`` fixture by redundant alias
(``from _review_parent_landing_scene import scene as scene``), because pytest
finds fixtures only in the requesting module's namespace and its conftests.

Deliberately imports no merge-lane module: it is shared support for real-git
tests, not a test of the lane seam, and stays out of the merge-lane ratchet.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from _git_fixtures import seed_repo
from _orch_helpers import assert_isolated_git_repo, git_env_with_ceiling

PARENT_BRANCH = 'task/5494'
UNRELATED_BRANCH = 'task/7777'


def _git(root: Path, *args: str) -> str:
    assert_isolated_git_repo(root)
    proc = subprocess.run(
        ['git', *args], cwd=str(root), capture_output=True,
        env=git_env_with_ceiling(root), text=True, check=False,
    )
    assert proc.returncode == 0, f'git {" ".join(args)} failed: {proc.stderr.strip()}'
    return proc.stdout.strip()


def _commit(root: Path, message: str, files: dict[str, str]) -> str:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _git(root, 'add', '-A')
    _git(root, 'commit', '-m', message)
    return _git(root, 'rev-parse', 'HEAD')


def _lines(prefix: str, count: int = 20) -> str:
    return ''.join(f'{prefix}_{i:04d} = {i * 7919}\n' for i in range(count))


def _land(root: Path, branch: str) -> str:
    _git(root, 'checkout', 'main')
    _git(root, 'merge', '--no-ff', branch, '-m', f'Merge {branch} into main')
    return _git(root, 'rev-parse', 'HEAD')


@dataclass(frozen=True)
class ReviewParentScene:
    """The scene's repository root and the sha of every commit a row names; HEAD is on main."""

    root: Path
    pre: str
    parent_work: str
    parent_amend: str
    main_only: str
    parent_landing: str
    unrelated_work: str
    unrelated_landing: str

    def restore_branch(self, name: str, sha: str) -> None:
        _git(self.root, 'branch', name, sha)

    def revert_on_main(self, sha: str) -> str:
        _git(self.root, 'revert', '--no-edit', sha)
        return _git(self.root, 'rev-parse', 'HEAD')


def build_review_parent_scene(root: Path) -> ReviewParentScene:
    seed_repo(root)
    pre = _commit(root, 'chore: groundwork on main', {'pkg/base.py': _lines('base')})

    _git(root, 'checkout', '-b', PARENT_BRANCH, 'main')
    parent_work = _commit(root, 'feat(5494): the parent work', {'pkg/parent.py': _lines('parent')})
    parent_amend = _commit(
        root, 'amend: address review suggestions 1 and 2', {'pkg/review.py': _lines('review')},
    )

    _git(root, 'checkout', 'main')
    main_only = _commit(root, 'chore: main-only work', {'pkg/main_only.py': _lines('main_only')})
    parent_landing = _land(root, PARENT_BRANCH)

    _git(root, 'checkout', '-b', UNRELATED_BRANCH, 'main')
    unrelated_work = _commit(root, 'feat(7777): unrelated work', {'pkg/unrelated.py': _lines('unrelated')})
    unrelated_landing = _land(root, UNRELATED_BRANCH)

    _git(root, 'branch', '-D', PARENT_BRANCH, UNRELATED_BRANCH)
    return ReviewParentScene(
        root=root, pre=pre, parent_work=parent_work, parent_amend=parent_amend,
        main_only=main_only, parent_landing=parent_landing,
        unrelated_work=unrelated_work, unrelated_landing=unrelated_landing,
    )


@pytest.fixture
def scene(tmp_path: Path) -> ReviewParentScene:
    return build_review_parent_scene(tmp_path / 'repo')
