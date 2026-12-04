"""A real repository where task 42 landed by a ``--no-ff`` merge and main later rewrote part of it.

``feat(42): add the capability`` adds ``pkg/cap.py`` with 30 unique lines and
lands as ``Merge task/42 into main``.  A later main commit replaces 6 of those
30 lines, so 24 of the 30 added lines survive at main: aggregate survival
24/30 = 0.8, below the 0.98 aggregate threshold (and the 0.90 per-file one).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from _git_fixtures import seed_repo
from _orch_helpers import assert_isolated_git_repo, git_env_with_ceiling

TASK_BRANCH = 'task/42'
CAPABILITY_FILE = 'pkg/cap.py'
_ADDED_LINES = 30
_REWRITTEN_LINES = 6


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


def _line(prefix: str, i: int) -> str:
    return f'{prefix}_{i:04d} = {i * 7919}\n'


def _lines(prefix: str, count: int = 20) -> str:
    return ''.join(_line(prefix, i) for i in range(count))


def _partly_rewritten_capability() -> str:
    return ''.join(
        _line('rewritten' if i < _REWRITTEN_LINES else 'cap', i) for i in range(_ADDED_LINES)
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
    _commit(root, 'chore: groundwork on main', {'pkg/base.py': _lines('base')})

    _git(root, 'checkout', '-b', TASK_BRANCH, 'main')
    work = _commit(
        root, 'feat(42): add the capability', {CAPABILITY_FILE: _lines('cap', _ADDED_LINES)},
    )

    _git(root, 'checkout', 'main')
    _commit(root, 'chore: main-only work', {'pkg/main_only.py': _lines('main_only')})
    _git(root, 'merge', '--no-ff', TASK_BRANCH, '-m', f'Merge {TASK_BRANCH} into main')
    landing = _git(root, 'rev-parse', 'HEAD')

    rewrite = _commit(
        root, f'refactor: rewrite part of {CAPABILITY_FILE}',
        {CAPABILITY_FILE: _partly_rewritten_capability()},
    )

    _git(root, 'branch', '-D', TASK_BRANCH)
    return RewrittenLandingScene(root=root, work=work, landing=landing, rewrite=rewrite)


@pytest.fixture
def scene(tmp_path: Path) -> RewrittenLandingScene:
    return build_rewritten_landing_scene(tmp_path / 'repo')
