"""A real ``git merge --no-ff`` landing: the merge commit a done-time reconcile measures.

The repo starts from :func:`_git_fixtures.build_repo`; one task branch adds *files* and main
merges it with ``--no-ff``, so ``merge_sha^1..merge_sha`` is exactly those files.
"""
from __future__ import annotations

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from _git_fixtures import README_SEED, build_repo
from _orch_helpers import git_env_with_ceiling
from df_pytest_isolation import git_redirect_env


@dataclass(frozen=True)
class LandedMerge:
    repo: Path
    merge_sha: str
    files: tuple[str, ...]


def numbered_lines(count: int, tag: str) -> str:
    return ''.join(f'{tag} {i}\n' for i in range(count))


def _git(repo: Path, *args: str) -> str:
    env = git_env_with_ceiling(repo)
    for key in git_redirect_env(env):
        del env[key]
    done = subprocess.run(
        ['git', *args], cwd=repo, env=env, check=True, capture_output=True, text=True,
    )
    return done.stdout.strip()


def land_branch(dest: Path, files: Mapping[str, str], *, task_id: str = '101') -> LandedMerge:
    """Build a repo at *dest* whose HEAD is the ``--no-ff`` merge of a branch adding *files*."""
    repo = build_repo(dest, README_SEED)
    branch = f'task/{task_id}'
    _git(repo, 'checkout', '-q', '-b', branch)
    for relpath, text in files.items():
        target = repo / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', f'task {task_id} work')
    _git(repo, 'checkout', '-q', 'main')
    _git(repo, 'merge', '--no-ff', '-q', '--no-edit', branch)
    return LandedMerge(
        repo=repo, merge_sha=_git(repo, 'rev-parse', 'HEAD'), files=tuple(sorted(files)),
    )
