"""The span of main a focused review covers, read from the task merges that landed in it."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from shared.git_async import run_git

logger = logging.getLogger(__name__)

_GIT_QUERY_TIMEOUT_SECS = 30.0

_GIT = ('git', '--no-optional-locks')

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


async def read_merge_window(project_root: Path, merges: Sequence[str]) -> MergeWindow | None:
    """Main's span from before the earliest of *merges* to HEAD, or None (logged) when git cannot read it."""
    if not merges:
        return None
    tip = await _git_query(project_root, ('rev-parse', '--verify', 'HEAD^{commit}'))
    if tip is None:
        return None
    base = await _git_query(
        project_root, ('merge-base', '--octopus', tip, *(f'{m}^1' for m in merges)),
    )
    if base is None:
        return None
    diff = await _git_query(project_root, ('diff', '--name-only', '--no-renames', '-z', base, tip))
    if diff is None:
        return None
    return MergeWindow(
        base=base,
        tip=tip,
        merges=tuple(merges),
        paths=tuple(sorted(path for path in diff.split('\0') if path)),
    )


async def _git_query(project_root: Path, args: tuple[str, ...]) -> str | None:
    """*args*' stdout without its trailing newline, or None (logged) when git fails."""
    query = (*_GIT, *args)
    try:
        result = await run_git(query, cwd=project_root, timeout=_GIT_QUERY_TIMEOUT_SECS)
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            'Merge-window read skipped for %s: `%s` raised %r',
            project_root, ' '.join(query), exc,
        )
        return None
    if not result.ok:
        logger.warning(
            'Merge-window read skipped for %s: `%s` rc=%s stderr=%s',
            project_root, ' '.join(query), result.returncode, result.stderr,
        )
        return None
    return result.stdout.rstrip('\n')


def render_review_scope(window: MergeWindow | None) -> str:
    """The prompt's scope section: focused on *window*, or the whole codebase when there is none."""
    if window is None:
        return _FULL_REVIEW_SCOPE
    listing = (
        '\n'.join(f'- `{path}`' for path in window.paths)
        if window.paths else 'No path differs between them.'
    )
    return f"""\
## Scope: Focused Review

{len(window.merges)} task merge(s) landed on main since the last review checkpoint.
Main moved from `{window.base}` to `{window.tip}`; run `git diff {window.base} {window.tip}`
to read the change. These paths differ between them:

{listing}

Focus your analysis on interactions **between** these areas and the rest of
the codebase. Pay special attention to wiring at module boundaries.
"""
