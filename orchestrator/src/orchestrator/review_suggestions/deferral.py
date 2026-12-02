"""A review suggestion held until its reviewed task merges, and the merge-time check
that drops one the task's own later commits rewrote (task 8031).

Pure: the rewritten line ranges are passed in.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orchestrator.agents.triage import suggestion_hash
from orchestrator.review_suggestions.amendment_scope import line_in_ranges
from orchestrator.review_suggestions.location import file_and_line
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion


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

    *rewritten_lines* maps a raised-at head to the lines of that head's tree the
    task's later commits changed or removed, keyed by file. A suggestion is
    rewritten only when its ``file:line`` falls in one of them (± *context_lines*);
    a file-level or unreadable location, or a raise with no known ranges, is filed.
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
