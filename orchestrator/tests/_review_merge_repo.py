"""A scratch git repo where task merges land on main, for review-checkpoint tests."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from _git_fixtures import RepoSeed, seed_repo
from _orch_helpers import git_env_with_ceiling
from _review_checkpoint_root import review_scratch_root
from df_pytest_isolation import git_redirect_env

_SEED = RepoSeed(files=(('README.md', '# r\n'),), message='init')


@contextmanager
def scratch_review_repo(prefix: str) -> Iterator[Path]:
    """Yield a committed repo on branch ``main`` that ``ReviewCheckpoint`` agrees to review."""
    with review_scratch_root(prefix) as root:
        yield seed_repo(root, _SEED)


def git_out(repo: Path, *args: str) -> str:
    env = git_env_with_ceiling(repo)
    for key in git_redirect_env(env):
        del env[key]
    result = subprocess.run(
        ['git', *args], cwd=repo, env=env, check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def _write_and_commit(repo: Path, files: Mapping[str, str], message: str) -> None:
    for relpath, text in files.items():
        target = repo / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    git_out(repo, 'add', '--', *files)
    git_out(repo, 'commit', '-q', '-m', message)


def land_task_merge(repo: Path, task_id: str, files: Mapping[str, str]) -> str:
    """Land *files* on main as ``--no-ff`` merge of ``task/<task_id>``; return the merge SHA."""
    branch = f'task/{task_id}'
    git_out(repo, 'checkout', '-q', '-B', branch, 'main')
    _write_and_commit(repo, files, f'task {task_id}')
    git_out(repo, 'checkout', '-q', 'main')
    git_out(repo, 'merge', '-q', '--no-ff', '-m', f'Merge {branch} into main', branch)
    return git_out(repo, 'rev-parse', 'HEAD')


def commit_on_main(repo: Path, files: Mapping[str, str], message: str) -> str:
    """Commit *files* directly on main (no merge); return the commit SHA."""
    git_out(repo, 'checkout', '-q', 'main')
    _write_and_commit(repo, files, message)
    return git_out(repo, 'rev-parse', 'HEAD')


def commit_off_main(repo: Path, start: str, files: Mapping[str, str], message: str) -> str:
    """Commit *files* on a branch from *start* that main never merges; return the commit SHA."""
    git_out(repo, 'checkout', '-q', '-B', 'off-main', start)
    _write_and_commit(repo, files, message)
    sha = git_out(repo, 'rev-parse', 'HEAD')
    git_out(repo, 'checkout', '-q', 'main')
    return sha
