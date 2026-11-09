"""Scope a post-amendment review to the amendment delta (task 2750).

After an in-workflow amendment round, the review re-runs all reviewers
against the full task diff, surfacing fresh suggestion-tier findings on code
the amendment never touched.  :func:`partition_suggestions_by_delta` is the
deterministic, enforceable half of the fix: it partitions the aggregated
reviewer suggestions by whether each finding's ``location`` (``file:line``)
falls within the amendment's NEW-side changed line ranges.  In-delta
suggestions stay in the verdict; out-of-delta suggestions are routed to the
curator by the caller instead of re-arming the amendment loop.

Sibling of :mod:`orchestrator.review_suggestions.dedup`.  Pure functions —
no git invocation, no workflow state.  :func:`location_file` is the one
home of the convention for a location's file part;
``TaskWorkflow._suggestions_in_scope`` and
:mod:`orchestrator.review_suggestions.attribution` call it.  The range-membership check
reuses the closed-interval overlap idea from
``workflow._line_ranges_stackable`` (``s1 <= e2 and s2 <= e1``).
"""

from __future__ import annotations

import re

_PATH_TOKEN = re.compile(r'[^\s(]+')


def _split_location(location: object) -> tuple[str, str | None] | None:
    """Split a reviewer ``location`` at its first ``:`` into ``(file, rest)``.

    ``rest`` is ``None`` when the location has no ``:`` at all.  ``None`` for
    a non-str location or a file part with no leading path token.  Never raises.
    """
    if not isinstance(location, str):
        return None
    file_part, colon, rest = location.strip().partition(':')
    match = _PATH_TOKEN.match(file_part.strip())
    if match is None:
        return None
    return (match.group(0), rest if colon else None)


def location_file(location: object) -> str | None:
    """Return the FILE part of a reviewer ``location``, or ``None``.

    The leading path token before the first ``:``, so ``file:line``,
    ``file:start-end`` and ``path::symbol`` all name their file, and a
    trailing `` (symbol)`` annotation is dropped.  ``None`` for a non-str, empty
    or whitespace-only location, or an empty file part (``":"``, ``":42"``).
    Never raises.
    """
    split = _split_location(location)
    return split[0] if split else None


def _parse_location(location: object) -> tuple[str, int | None] | None:
    """Parse a suggestion ``location`` into ``(file, line)``.

    Tolerant of the malformed inputs reviewers occasionally emit (mirrors the
    convention in ``_suggestions_in_scope``): never raises.

    Returns:
        - ``None`` when the location is unusable: it has no file part, or a
          ``:line`` suffix does not parse as an integer.
        - ``(file, None)`` for a file-level location (no ``:`` at all).
        - ``(file, line)`` for a well-formed ``file:line``.
    """
    split = _split_location(location)
    if split is None:
        return None
    file_path, line_suffix = split
    if line_suffix is None:
        return (file_path, None)
    try:
        return (file_path, int(line_suffix.strip()))
    except ValueError:
        # ':line' present but not an integer — unusable (out of delta).
        return None


def _line_in_ranges(
    line: int, ranges: list[tuple[int, int]], context_lines: int,
) -> bool:
    """Return True iff *line* falls within any range (± ``context_lines``).

    Closed-interval membership: a point ``[line, line]`` overlaps a range
    ``[start, end]`` widened by ``context_lines`` on each side iff
    ``start - context_lines <= line <= end + context_lines`` — the same
    ``s1 <= e2 and s2 <= e1`` intersection test used by
    ``workflow._line_ranges_stackable``.
    """
    return any(
        start - context_lines <= line <= end + context_lines
        for start, end in ranges
    )


def partition_suggestions_by_delta(
    suggestions: list[dict],
    delta_ranges: dict[str, list[tuple[int, int]]],
    *,
    context_lines: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Partition *suggestions* into (in_delta, out_of_delta) by amendment delta.

    *delta_ranges* is the amendment's NEW-side changed line ranges, keyed by
    new file path (the shape :func:`orchestrator.git_ops.parse_diff_added_line_ranges`
    produces).

    A suggestion is **in-delta** iff its location's file is a key of
    *delta_ranges* AND (the location is file-level — no ``:line`` — OR its line
    falls within one of that file's ranges widened by ``context_lines`` on each
    side).  Everything else — a different file, a line outside every range, or
    an unparseable/empty location — is **out-of-delta**.

    Input order is preserved within each partition.  Never raises on malformed
    locations.
    """
    in_delta: list[dict] = []
    out_of_delta: list[dict] = []
    for s in suggestions:
        parsed = _parse_location(s.get('location'))
        if parsed is None:
            out_of_delta.append(s)
            continue
        file_path, line = parsed
        ranges = delta_ranges.get(file_path)
        if ranges is None:
            # File not touched by the amendment.
            out_of_delta.append(s)
            continue
        if line is None:
            # File-level location on a touched file — in delta by construction.
            in_delta.append(s)
            continue
        if _line_in_ranges(line, ranges, context_lines):
            in_delta.append(s)
        else:
            out_of_delta.append(s)
    return in_delta, out_of_delta
