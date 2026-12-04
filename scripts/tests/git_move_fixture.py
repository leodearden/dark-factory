"""A contained real-git repo whose commits write, delete and rename files.

A plain module rather than a conftest fixture, the same convention as
``committed_git_repo``: conftest appends this directory to ``sys.path``, so
consumers import it by bare name. It follows
``shared/src/shared/testing_landing_history.py::LandingRepo``'s containment,
identity and own-time bounding, but its commits carry real file content, which
LandingRepo's empty commits cannot.
"""
from __future__ import annotations

import os
from pathlib import Path

from git_env import scrubbed_git_env
from shared.testing_own_time import run_on_own_time

from df_pytest_isolation import git_ceiling_value

GIT_CALL_BUDGET_S = 30.0

_CEILING = 'GIT_CEILING_DIRECTORIES'
_IDENTITY = (
    '-c', 'user.email=t@e', '-c', 'user.name=t',
    '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null',
)


def function_defs(*names: str) -> str:
    """Python source defining one trivial top-level function per name, in order."""
    return ''.join(f'def {name}():\n    return {name!r}\n\n\n' for name in names)


class GitMoveRepo:
    """A git repo at *root* whose history is built one staged change at a time.

    *root* may be absent, or an existing repo with no commits yet (such as a
    ``FixtureStore``'s root); either way HEAD is pointed at *branch*. Every git
    call runs in *root* under a ceiling naming *root*'s resolved parent, so
    git's upward walk cannot leave it (incident esc-3072-3), and is bounded by
    its own time.
    """

    def __init__(self, root: Path | str, *, branch: str = 'main') -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        env = scrubbed_git_env(os.environ)
        env[_CEILING] = git_ceiling_value(self.root.resolve().parent, existing=env.get(_CEILING))
        self._env = env
        self._git('init', '-q')
        self._git('symbolic-ref', 'HEAD', f'refs/heads/{branch}')

    def _git(self, *args: str) -> str:
        completed = run_on_own_time(
            ['git', *_IDENTITY, *args], cwd=self.root, env=self._env, budget=GIT_CALL_BUDGET_S,
        )
        completed.check_returncode()
        return completed.stdout.strip()

    def write(self, path: str, text: str) -> None:
        """Write *text* to *path* and stage it."""
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
        self._git('add', '--', path)

    def delete(self, path: str) -> None:
        """Remove *path* from the tree and the index."""
        self._git('rm', '-q', '--', path)

    def rename(self, old: str, new: str) -> None:
        """``git mv`` *old* to *new*."""
        (self.root / new).parent.mkdir(parents=True, exist_ok=True)
        self._git('mv', '--', old, new)

    def commit(self, message: str) -> str:
        """Commit what is staged on the branch; returns the new commit's sha."""
        self._git('commit', '-q', '--no-verify', '-m', message)
        return self._git('rev-parse', 'HEAD')

    def rev_parse(self, spec: str) -> str:
        """The object id *spec* (such as ``<commit>:<path>``) names."""
        return self._git('rev-parse', '--verify', spec)
