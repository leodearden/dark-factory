"""Git commands for building a real-repository test scene, confined to that scene's isolated repo.

Every call first asserts the repository is an isolated throwaway one and runs
git with a ceiling at its root, so a scene builder can never reach the
checkout running the tests.

Deliberately imports no merge-lane module: it is shared support for real-git
tests, not a test of the lane seam, and stays out of the merge-lane ratchet.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from _orch_helpers import assert_isolated_git_repo, git_env_with_ceiling


def git(root: Path, *args: str) -> str:
    """Run ``git *args`` in *root*, failing the test on a non-zero exit; returns stripped stdout."""
    assert_isolated_git_repo(root)
    proc = subprocess.run(
        ['git', *args], cwd=str(root), capture_output=True,
        env=git_env_with_ceiling(root), text=True, check=False,
    )
    assert proc.returncode == 0, f'git {" ".join(args)} failed: {proc.stderr.strip()}'
    return proc.stdout.strip()


def commit(root: Path, message: str, files: dict[str, str]) -> str:
    """Write *files* (repo-relative path to content), commit them all, and return the new sha."""
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    git(root, 'add', '-A')
    git(root, 'commit', '-m', message)
    return git(root, 'rev-parse', 'HEAD')


def numbered_line(prefix: str, i: int) -> str:
    """One distinct source line, unique per (*prefix*, *i*)."""
    return f'{prefix}_{i:04d} = {i * 7919}\n'


def numbered_lines(prefix: str, count: int = 20) -> str:
    """*count* distinct lines under *prefix*, so no two scene files share a line."""
    return ''.join(numbered_line(prefix, i) for i in range(count))
