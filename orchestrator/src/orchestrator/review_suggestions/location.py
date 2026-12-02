"""Which file, and which line, a reviewer issue's ``location`` names.

Reviewers write ``file:line``, ``file:start-end``, ``path::symbol``,
``path (symbol)`` and comma- or semicolon-separated lists of these.  This
module is the one home of the rule for reading them.  It is pure and never raises.
"""

from __future__ import annotations

import re

_PATH_TOKEN = re.compile(r'[^\s(,;]+')


def split_location(location: object) -> tuple[str, str | None] | None:
    """Split a reviewer ``location`` at its first ``:`` into ``(file, rest)``.

    ``file`` is the leading path token of the part before the ``:``.
    ``rest`` is ``None`` when the location has no ``:`` at all.  ``None`` for
    a non-str location or a file part with no leading path token.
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
    ``file:start-end`` and ``path::symbol`` all name their file.  A trailing
    `` (symbol)`` annotation is dropped, and so is everything after a ``,``
    or ``;`` list separator.  ``None`` for a non-str, empty or whitespace-only
    location, or an empty file part (``":"``, ``":42"``).
    """
    split = split_location(location)
    return split[0] if split else None


def file_and_line(location: object) -> tuple[str, int | None] | None:
    """Parse a suggestion ``location`` into ``(file, line)``.

    The file part is :func:`split_location`'s.
    Tolerant of the malformed inputs reviewers occasionally emit: never raises.

    Returns:
        - ``None`` when the location is unusable: it has no file part, or a
          ``:line`` suffix does not parse as an integer.
        - ``(file, None)`` for a file-level location (no ``:`` at all).
        - ``(file, line)`` for a well-formed ``file:line``.
    """
    split = split_location(location)
    if split is None:
        return None
    file_path, line_suffix = split
    if line_suffix is None:
        return (file_path, None)
    try:
        return (file_path, int(line_suffix.strip()))
    except ValueError:
        # ':line' present but not an integer — unusable.
        return None
