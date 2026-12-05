"""The span of main a focused review covers, read from the task merges that landed in it."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from orchestrator.review_git import query_git

logger = logging.getLogger(__name__)

SCOPE_NAMED_PATH_CAP = 50

_PURPOSE = 'Merge-window read'

_FULL_REVIEW_SCOPE = """\
## Scope: Full Review

Review the entire codebase. Trace all critical paths end-to-end.
"""


@dataclass(frozen=True)
class MergeWindow:
    """Main from ``base`` to ``tip``, spanning *merges*; *paths* are exactly ``git diff --name-only base tip``."""

    base: str
    tip: str
    merges: tuple[str, ...]
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.merges or not self.base or not self.tip:
            raise ValueError(
                'a merge window needs at least one merge and both ends: '
                f'base={self.base!r} tip={self.tip!r} merges={self.merges!r}'
            )

    def to_dict(self) -> dict[str, object]:
        return {
            'base': self.base,
            'tip': self.tip,
            'merges': list(self.merges),
            'paths': list(self.paths),
        }


async def read_merge_window(
    project_root: Path, main_branch: str, merges: Sequence[str],
) -> MergeWindow | None:
    """*main_branch* from before the earliest of *merges* to its tip.

    None (logged) when git cannot read that span, or when some merge is not on
    *main_branch*: a window that left one out would under-cover the review.
    """
    if not merges:
        return None
    tip = await _git(project_root, 'rev-parse', '--verify', f'refs/heads/{main_branch}^{{commit}}')
    if tip is None or not await _all_reachable(project_root, main_branch, tip, merges):
        return None
    base = await _git(project_root, 'merge-base', '--octopus', tip, *(f'{m}^1' for m in merges))
    if base is None:
        return None
    diff = await _git(project_root, 'diff', '--name-only', '--no-renames', '-z', base, tip)
    if diff is None:
        return None
    return MergeWindow(
        base=base,
        tip=tip,
        merges=tuple(merges),
        paths=tuple(sorted(path for path in diff.split('\0') if path)),
    )


async def _all_reachable(
    project_root: Path, main_branch: str, tip: str, merges: Sequence[str],
) -> bool:
    beyond_tip = await _git(project_root, 'rev-list', '--max-count=1', *merges, f'^{tip}')
    if beyond_tip is None:
        return False
    if beyond_tip:
        logger.warning(
            '%s skipped for %s: merges %s are not all on %s at %s',
            _PURPOSE, project_root, ', '.join(merges), main_branch, tip,
        )
        return False
    return True


async def _git(project_root: Path, *args: str) -> str | None:
    stdout = await query_git(project_root, args, purpose=_PURPOSE)
    return None if stdout is None else stdout.rstrip('\n')


def render_review_scope(window: MergeWindow | None) -> str:
    """The prompt's scope section: focused on *window*, or the whole codebase when there is none."""
    if window is None:
        return _FULL_REVIEW_SCOPE
    return f"""\
## Scope: Focused Review

This review covers the task merges recorded since the last review that ran.
Main moved from `{window.base}`, before the earliest of them, to `{window.tip}`:
`git log --first-parent {window.base}..{window.tip}` lists every commit in that
span, and `git diff {window.base} {window.tip}` shows its net change.

{_path_listing(window)}

Focus your analysis on interactions **between** these areas and the rest of
the codebase. Pay special attention to wiring at module boundaries.
"""


def _path_listing(window: MergeWindow) -> str:
    if not window.paths:
        return 'No path differs between them.'
    shown = window.paths[:SCOPE_NAMED_PATH_CAP]
    lines = ['These paths differ between them:', '', *(f'- `{path}`' for path in shown)]
    hidden = len(window.paths) - len(shown)
    if hidden:
        lines.append(
            f'- …and {hidden} more; `git diff --name-only {window.base} {window.tip}` '
            'lists them all'
        )
    return '\n'.join(lines)
