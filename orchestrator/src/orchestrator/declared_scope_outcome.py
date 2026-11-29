"""The done-time comparison of a task's declared scope with what its merge landed.

One ``declared_scope_outcome`` event per done reconcile of a measured merge diff:
plans/follow-up-filing-shape-prd.md §6 row η and §3 decision 17. Its reader is θ,
``scripts/followup_filing_shape_report.py``. Every field that cannot be measured is None,
never a guessed band or a 0.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from pydantic import ValidationError
from shared.declared_scope import DECLARED_SCOPE_METADATA_KEY, DeclaredScope, DeclaredScopeBand
from shared.quality_series.git_lines import (
    GitObjectMissing,
    GitTimeout,
    GitUnavailable,
    PathClass,
    path_churn,
    path_class,
)

__all__ = ['DeclaredScopeOutcome', 'declared_scope_outcome']

logger = logging.getLogger(__name__)

_LANDED_LINES_TIMEOUT_SECONDS = 60.0

# Orchestrator scratch: files_landed leaves it out too (git_ops.py::GitOps.get_merge_diff_files).
_TASK_SCRATCH_PREFIX = '.task/'


@dataclass(frozen=True)
class DeclaredScopeOutcome:
    band: DeclaredScopeBand | None
    files_at_stamp: int | None
    files_post_plan: int | None
    files_landed: int
    lines_total: int | None
    lines_nontest: int | None

    def event_data(self) -> dict[str, object]:
        return asdict(self)


def _stamp(task_id: str, metadata: Mapping[str, object]) -> DeclaredScope | None:
    """The task's declared-scope stamp; None when it was never stamped or does not parse."""
    raw = metadata.get(DECLARED_SCOPE_METADATA_KEY)
    if raw is None:
        return None
    try:
        return DeclaredScope.model_validate(raw)
    except ValidationError as exc:
        logger.warning(
            'Task %s: metadata.%s does not parse, so its declared_scope_outcome band is unknown: %s',
            task_id, DECLARED_SCOPE_METADATA_KEY, exc,
        )
        return None


async def _landed_lines(
    task_id: str, repo: str | os.PathLike[str], merge_sha: str,
) -> tuple[int, int] | None:
    """(all, non-test) added + deleted lines of the paths ``merge_sha^1..merge_sha`` lands."""
    try:
        churn = await asyncio.to_thread(
            path_churn, repo, f'{merge_sha}^1', merge_sha, _LANDED_LINES_TIMEOUT_SECONDS,
        )
    except (GitTimeout, GitUnavailable, GitObjectMissing) as exc:
        logger.warning(
            'Task %s: cannot count the lines merge %s landed, so they read as unknown: %s',
            task_id, merge_sha, exc,
        )
        return None
    landed = [(path, lines) for path, lines in churn if not path.startswith(_TASK_SCRATCH_PREFIX)]
    total = sum(lines for _path, lines in landed)
    nontest = sum(lines for path, lines in landed if path_class(path) is not PathClass.TEST)
    return total, nontest


async def declared_scope_outcome(
    *,
    task_id: str,
    metadata: Mapping[str, object],
    recorded_files: Sequence[str] | None,
    landed: Sequence[str],
    repo: str | os.PathLike[str],
    merge_sha: str,
) -> DeclaredScopeOutcome:
    """*metadata*'s stamp and *recorded_files* (the post-plan declaration) against *landed*."""
    stamp = _stamp(task_id, metadata)
    lines = await _landed_lines(task_id, repo, merge_sha)
    return DeclaredScopeOutcome(
        band=None if stamp is None else stamp.band,
        files_at_stamp=None if stamp is None else stamp.files,
        files_post_plan=None if recorded_files is None else len(recorded_files),
        files_landed=len(landed),
        lines_total=None if lines is None else lines[0],
        lines_nontest=None if lines is None else lines[1],
    )
