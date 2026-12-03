"""A review suggestion held until its reviewed task merges, and the merge-time check
that drops one the task's own later commits rewrote (task 8031).

The git reading is confined to lines_rewritten_since_raised, behind RewriteQueries.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from orchestrator.agents.triage import suggestion_hash
from orchestrator.review_suggestions.amendment_scope import line_in_ranges
from orchestrator.review_suggestions.location import file_and_line
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeferredSuggestion:
    """A suggestion and the HEAD of the reviewed branch when it was raised."""

    suggestion: dict[str, Any]
    raised_at: str

    def to_record(self) -> dict[str, Any]:
        return {'suggestion': self.suggestion, 'raised_at': self.raised_at}

    @classmethod
    def from_record(cls, record: object) -> DeferredSuggestion | None:
        if not isinstance(record, dict):
            return None
        suggestion, raised_at = record.get('suggestion'), record.get('raised_at')
        if not isinstance(suggestion, dict) or not isinstance(raised_at, str):
            return None
        return cls(suggestion, raised_at)


def latest_raises(entries: Iterable[DeferredSuggestion]) -> list[DeferredSuggestion]:
    """One entry per suggestion_hash, in first-seen order, each carrying its last raise."""
    latest: dict[str, DeferredSuggestion] = {}
    for entry in entries:
        latest[suggestion_hash(dict(entry.suggestion))] = entry
    return list(latest.values())


@dataclass(frozen=True)
class ReviewedTip:
    """The head the final review passed and where it left main, both read before the merge; '' means unknown."""

    head: str
    fork_point: str


class RewriteQueries(Protocol):
    async def is_ancestor_checked(self, ancestor: str, descendant: str) -> bool | None: ...

    async def get_new_side_changed_line_ranges(
        self, worktree: Path, from_sha: str, to_sha: str = 'HEAD',
    ) -> dict[str, list[tuple[int, int]]]: ...


async def _followed_only_by_own_commits(
    git: RewriteQueries, reviewed: ReviewedTip, raised_at: str,
) -> bool:
    return (
        await git.is_ancestor_checked(raised_at, reviewed.head) is True
        and await git.is_ancestor_checked(reviewed.fork_point, raised_at) is True
    )


async def lines_rewritten_since_raised(
    git: RewriteQueries,
    worktree: Path,
    reviewed: ReviewedTip,
    raised_ats: Iterable[str],
) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """The raised-at tree's lines the task's later commits changed or removed, per raise.

    A raise is judged only when it is an ancestor of the reviewed head (no rebase
    rewrote the range) and descends from the fork point (main brought nothing into
    the branch after it). With both ancestry facts, the new side of
    ``head..raised_at`` is exactly the raised-at tree's lines the task's later
    commits changed or removed; without them the tree diff also carries main's
    changes, so such a raise is left out and its suggestions are filed.
    """
    if not reviewed.head or not reviewed.fork_point:
        return {}
    rewritten: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for raised_at in dict.fromkeys(raised_ats):
        if not raised_at or raised_at == reviewed.head:
            continue
        try:
            if not await _followed_only_by_own_commits(git, reviewed, raised_at):
                continue
            rewritten[raised_at] = await git.get_new_side_changed_line_ranges(
                worktree, reviewed.head, raised_at,
            )
        except Exception:
            logger.warning(
                'could not read the lines rewritten since %s; its suggestions are filed',
                raised_at, exc_info=True,
            )
    return rewritten


def _rewritten(
    entry: DeferredSuggestion,
    reviewed_head: str,
    rewritten_lines: Mapping[str, Mapping[str, Sequence[tuple[int, int]]]],
    context_lines: int,
) -> bool:
    if entry.raised_at == reviewed_head or entry.raised_at not in rewritten_lines:
        return False
    parsed = file_and_line(entry.suggestion.get('location'))
    if parsed is None:
        return False
    file_path, line = parsed
    if line is None:
        return False
    ranges = list(rewritten_lines[entry.raised_at].get(file_path, []))
    return line_in_ranges(line, ranges, context_lines)


def partition_rewritten(
    entries: Iterable[DeferredSuggestion],
    *,
    reviewed_head: str,
    rewritten_lines: Mapping[str, Mapping[str, Sequence[tuple[int, int]]]],
    context_lines: int,
) -> tuple[list[DeferredSuggestion], list[UnfiledSuggestion]]:
    """Split *entries* into those to file and those whose raised-at line was rewritten.

    *rewritten_lines* is lines_rewritten_since_raised's answer: only raises followed
    solely by the task's own commits appear in it, and any other raise is filed. A
    suggestion is rewritten only when its ``file:line`` falls in one of that raise's
    ranges (± *context_lines*); a file-level or unreadable location is filed.
    """
    fileable: list[DeferredSuggestion] = []
    rewritten: list[UnfiledSuggestion] = []
    for entry in entries:
        if _rewritten(entry, reviewed_head, rewritten_lines, context_lines):
            rewritten.append(
                UnfiledSuggestion(entry.suggestion, NotFiledReason.REWRITTEN_SINCE_RAISED),
            )
        else:
            fileable.append(entry)
    return fileable, rewritten
