"""Could a reviewer's findings belong to the change under review? (task 4980).

Mechanises the tell a recipient agent used by hand on reify task 5784: a
verdict whose findings cite no file the task's own diff touches was produced
for some other change.  Pure — no git invocation, no workflow state.
"""

from __future__ import annotations

from orchestrator.git_ops import parse_diff_added_line_ranges, parse_diff_line_ranges

_RENAME_TO = 'rename to '


def _normalize_path(path: str) -> str:
    """Return *path* in repo-relative ``a/b/c`` form, or ``''`` if unusable."""
    normalized = path.strip().replace('\\', '/')
    while normalized.startswith('./'):
        normalized = normalized[2:]
    return normalized.lstrip('/')


def changed_files_from_diff(diff_text: str) -> frozenset[str]:
    """Return every path *diff_text* touches, on either side of the change.

    Only the paths of the two :mod:`orchestrator.git_ops` range parsers are
    used, so a diff with any amount of context is valid input.  A pure rename
    has no ``+++ b/`` line, so its target is read from ``rename to``.
    """
    paths = [
        *parse_diff_line_ranges(diff_text),
        *parse_diff_added_line_ranges(diff_text),
        *(
            line[len(_RENAME_TO):]
            for line in diff_text.splitlines()
            if line.startswith(_RENAME_TO)
        ),
    ]
    return frozenset(filter(None, map(_normalize_path, paths)))
