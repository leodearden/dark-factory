"""Fail-open git reads for the sections of a review prompt."""

from __future__ import annotations

import logging
from pathlib import Path

from shared.git_async import run_git

logger = logging.getLogger(__name__)

_GIT_QUERY_TIMEOUT_SECS = 30.0

_GIT = ('git', '--no-optional-locks')


async def query_git(project_root: Path, args: tuple[str, ...], *, purpose: str) -> str | None:
    """``git <args>``'s stdout in *project_root*, or None, logged as a skipped *purpose*, when git fails."""
    query = (*_GIT, *args)
    try:
        result = await run_git(query, cwd=project_root, timeout=_GIT_QUERY_TIMEOUT_SECS)
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            '%s skipped for %s: `%s` raised %r',
            purpose, project_root, ' '.join(query), exc,
        )
        return None
    if not result.ok:
        logger.warning(
            '%s skipped for %s: `%s` rc=%s stderr=%s',
            purpose, project_root, ' '.join(query), result.returncode, result.stderr,
        )
        return None
    return result.stdout
