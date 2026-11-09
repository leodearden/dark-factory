"""Could a reviewer's findings belong to the change under review? (task 4980).

Mechanises the tell a recipient agent used by hand on reify task 5784: a
verdict whose findings cite no file the task's own diff touches was produced
for some other change.  Pure — no git invocation, no workflow state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from orchestrator.git_ops import parse_diff_added_line_ranges, parse_diff_line_ranges
from orchestrator.review_payload import ReviewPayload
from orchestrator.review_suggestions.location import location_file
from orchestrator.reviewer_failure import ReviewerFailure, ReviewerFailureKind, error_review

MIN_CITED_FILES_FOR_SUSPICION: int = 2

_RENAME_TO = 'rename to '
_REASON_SAMPLE_SIZE = 5
_EXCERPT_CHARS = 200


@dataclass(frozen=True)
class AttributionCheck:
    suspect: bool
    cited_files: frozenset[str]
    changed_files: frozenset[str]
    reason: str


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


def _cited_files(payload: ReviewPayload) -> frozenset[str]:
    files = (location_file(issue.get('location')) or '' for issue in payload.issues)
    return frozenset(filter(None, map(_normalize_path, files)))


def _matches(cited: str, changed: frozenset[str]) -> bool:
    """True iff *cited* and a changed path agree on their trailing components."""
    return cited in changed or any(
        path.endswith('/' + cited) or cited.endswith('/' + path) for path in changed
    )


def _sample(items: Sequence[str], separator: str = ', ') -> str:
    shown = items[:_REASON_SAMPLE_SIZE]
    hidden = len(items) - len(shown)
    return separator.join(shown) + (f' (+{hidden} more)' if hidden else '')


def _excerpt(issue: Mapping[str, object]) -> str:
    description = ' '.join(str(issue.get('description', '')).split())
    if len(description) > _EXCERPT_CHARS:
        description = description[:_EXCERPT_CHARS - 1] + '…'
    return f'{issue.get("location")}: {description}'


def check_review_attribution(
    payload: ReviewPayload,
    changed_files: Iterable[str],
    *,
    min_cited_files: int = MIN_CITED_FILES_FOR_SUSPICION,
) -> AttributionCheck:
    """Judge whether *payload*'s findings cite no file of *changed_files*.

    Never suspect:
    - with no blocking issue — a suggestion-only verdict gates nothing, and
      ``_suggestions_in_scope`` already keeps foreign suggestions out of an amendment;
    - with no changed files — there is no basis to judge against;
    - with fewer than *min_cited_files* distinct cited files — too little evidence;
    - when any cited file matches a changed one — some finding is about this change.
    """
    changed = frozenset(filter(None, map(_normalize_path, changed_files)))
    cited = _cited_files(payload)
    suspect = (
        bool(payload.blocking_issues)
        and bool(changed)
        and len(cited) >= min_cited_files
        and not any(_matches(path, changed) for path in cited)
    )
    reason = (
        f'{len(cited)} cited file(s), none among the {len(changed)} changed; '
        f'cited: {_sample(sorted(cited))}; changed: {_sample(sorted(changed))}'
        if suspect else ''
    )
    return AttributionCheck(suspect, cited, changed, reason)


def misattributed_review(
    role_name: str, payload: ReviewPayload, check: AttributionCheck,
) -> dict:
    """The ERROR review that replaces suspect *payload*, carrying *check*'s evidence.

    The failure detail also excerpts *payload*'s blocking findings, so the
    escalation that blocks the task shows what the reviewer said.
    """
    blocking = payload.blocking_issues
    detail = (
        f'{check.reason}; discarded {len(blocking)} blocking finding(s): '
        f'{_sample([_excerpt(issue) for issue in blocking], separator=" | ")}'
    )
    return error_review(
        role_name,
        ReviewerFailure(ReviewerFailureKind.MISATTRIBUTED, detail),
        summary=(
            'Verdict discarded: it cites no file this change touches '
            f'(suspected cross-task misattribution). {check.reason}'
        ),
    )
