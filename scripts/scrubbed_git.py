"""Run git against one repository, with ambient redirection scrubbed and a timeout."""

from __future__ import annotations

import os
import subprocess

from git_env import scrubbed_git_env

GIT_TIMEOUT_S = 60

GitRoot = str | os.PathLike[str]


def git_output(root: GitRoot, *args: str) -> str:
    """The stdout of ``git -C <root> <args>``.

    Raises CalledProcessError when git exits non-zero, and TimeoutExpired past
    GIT_TIMEOUT_S.
    """
    return subprocess.run(
        ['git', '-C', os.fspath(root), *args],
        capture_output=True, text=True, errors='surrogateescape',
        timeout=GIT_TIMEOUT_S, env=scrubbed_git_env(os.environ), check=True,
    ).stdout
