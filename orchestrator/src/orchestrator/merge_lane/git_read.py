"""Read-only git queries that keep git's own reason when they cannot answer.

``orchestrator/src/orchestrator/git_ops.py::GitOps`` answers a failed read with
``None`` or a message-only :class:`~orchestrator.git_ops.GitQueryFailed`.  The
merge content relation must hand git's stderr to its caller (PRD
``plans/one-merge-request-per-task-prd.md``, INV-2), so these reads raise
:class:`GitReadFailed`, which carries the command and the stderr as attributes.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from orchestrator.git_ops import GitOps, GitQueryFailed, _run


class GitReadFailed(GitQueryFailed):
    """A read-only git command exited non-zero; its command and stderr are attributes."""

    def __init__(self, command: Sequence[str], stderr: str) -> None:
        super().__init__(f'{" ".join(command)} failed: {stderr.strip()}')
        self.command = tuple(command)
        self.stderr = stderr


async def git_read_in(
    cwd: Path, command: list[str], *, input_text: str | None = None,
) -> str:
    """*command*'s stdout, run in *cwd*; a non-zero exit raises :class:`GitReadFailed`."""
    rc, out, err = await _run(command, cwd=cwd, input_text=input_text)
    if rc != 0:
        raise GitReadFailed(command, err)
    return out


async def git_read(
    git_ops: GitOps, command: list[str], *, input_text: str | None = None,
) -> str:
    """:func:`git_read_in` run in the project root."""
    return await git_read_in(git_ops.project_root, command, input_text=input_text)


async def resolve_commit(git_ops: GitOps, rev: str) -> str:
    """The full sha of the commit *rev* names, read once."""
    out = await git_read(git_ops, ['git', 'rev-parse', '--verify', f'{rev}^{{commit}}'])
    return out.strip()


async def resolve_commit_or_none_in(cwd: Path, rev: str) -> str | None:
    """The full sha of the commit *rev* names in *cwd*, or ``None`` when no commit by that name exists.

    Any other git failure raises :class:`GitReadFailed`.
    """
    command = ['git', 'rev-parse', '--verify', '--quiet', '--end-of-options', f'{rev}^{{commit}}']
    rc, out, err = await _run(command, cwd=cwd)
    if rc == 0:
        return out.strip()
    if rc == 1:
        return None
    raise GitReadFailed(command, err)


async def is_ancestor_or_raise(
    git_ops: GitOps, *, ancestor: str, descendant: str,
) -> bool:
    """Whether *ancestor* is an ancestor of *descendant*; a git error raises :class:`GitReadFailed`.

    The stderr-keeping twin of
    ``orchestrator/src/orchestrator/git_ops.py::GitOps.is_ancestor_checked``,
    for callers that must report why git could not answer.
    """
    command = ['git', 'merge-base', '--is-ancestor', ancestor, descendant]
    rc, _, err = await _run(command, cwd=git_ops.project_root)
    if rc in (0, 1):
        return rc == 0
    raise GitReadFailed(command, err)


__all__ = [
    'GitReadFailed',
    'git_read',
    'git_read_in',
    'is_ancestor_or_raise',
    'resolve_commit',
    'resolve_commit_or_none_in',
]
