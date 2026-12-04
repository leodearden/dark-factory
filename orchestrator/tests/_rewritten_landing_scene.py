"""A real repository where task 42 landed by a ``--no-ff`` merge and main later rewrote part of it.

``feat(42): add the capability`` adds ``pkg/cap.py`` with 30 unique lines and
lands as ``Merge task/42 into main``.  A later main commit replaces 6 of those
30 lines, so 24 of the 30 added lines survive at main: aggregate survival
24/30 = 0.8, below the 0.98 aggregate threshold (and the 0.90 per-file one).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from _git_fixtures import seed_repo
from _scene_git import commit, git, numbered_line, numbered_lines

TASK_BRANCH = 'task/42'
CAPABILITY_FILE = 'pkg/cap.py'
_ADDED_LINES = 30
_REWRITTEN_LINES = 6


def _partly_rewritten_capability() -> str:
    return ''.join(
        numbered_line('rewritten' if i < _REWRITTEN_LINES else 'cap', i) for i in range(_ADDED_LINES)
    )


@dataclass(frozen=True)
class RewrittenLandingScene:
    """The scene's repository root and the sha of every commit a test names; HEAD is on main."""

    root: Path
    work: str
    landing: str
    rewrite: str


def build_rewritten_landing_scene(root: Path) -> RewrittenLandingScene:
    seed_repo(root)
    commit(root, 'chore: groundwork on main', {'pkg/base.py': numbered_lines('base')})

    git(root, 'checkout', '-b', TASK_BRANCH, 'main')
    work = commit(
        root, 'feat(42): add the capability', {CAPABILITY_FILE: numbered_lines('cap', _ADDED_LINES)},
    )

    git(root, 'checkout', 'main')
    commit(root, 'chore: main-only work', {'pkg/main_only.py': numbered_lines('main_only')})
    git(root, 'merge', '--no-ff', TASK_BRANCH, '-m', f'Merge {TASK_BRANCH} into main')
    landing = git(root, 'rev-parse', 'HEAD')

    rewrite = commit(
        root, f'refactor: rewrite part of {CAPABILITY_FILE}',
        {CAPABILITY_FILE: _partly_rewritten_capability()},
    )

    git(root, 'branch', '-D', TASK_BRANCH)
    return RewrittenLandingScene(root=root, work=work, landing=landing, rewrite=rewrite)


@pytest.fixture
def scene(tmp_path: Path) -> RewrittenLandingScene:
    return build_rewritten_landing_scene(tmp_path / 'repo')
