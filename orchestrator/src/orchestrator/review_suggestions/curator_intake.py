"""The ``submit_task`` arguments that hand one review suggestion to the curator, and the reader of the spawning-task link they write into the follow-up's metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orchestrator.agents.triage import suggestion_hash
from orchestrator.review_issue_contract import LocationKind, location_kind_of

_DETAIL_FIELDS = ('reviewer', 'severity', 'category', 'location', 'suggested_fix')

REVIEW_SUGGESTIONS_SPAWN_CONTEXT = 'review_suggestions'


def render_suggestion_details(suggestion: Mapping[str, Any], *, task_id: str) -> str:
    # Never a JSON document: FastMCP json-decodes such strings for non-`str` parameters.
    extra_fields = sorted(
        key for key in suggestion
        if key not in _DETAIL_FIELDS and key != 'description'
    )
    lines = [f'Review suggestion raised while reviewing task {task_id}.']
    lines.extend(
        f'{field}: {suggestion[field]}'
        for field in (*_DETAIL_FIELDS, *extra_fields)
        if field in suggestion
    )
    return '\n'.join(lines)


def review_suggestion_submit_arguments(
    suggestion: Mapping[str, Any], *, task_id: str, project_root: str,
) -> dict[str, Any]:
    kind = location_kind_of(suggestion)
    location = suggestion.get('location', '')
    if kind is not LocationKind.FILE:
        raise ValueError(
            f'no standalone task can deliver a suggestion targeting a {kind.value} '
            f'(location {location!r}); review_suggestions.target.partition_by_target '
            'holds such a suggestion on the reviewed task instead (task 8031)'
        )
    category = suggestion.get('category', '')
    description = suggestion.get('description', '')
    return {
        'title': f'[{category}] {location}: {description[:60]}',
        'description': description,
        'details': render_suggestion_details(suggestion, task_id=task_id),
        'priority': 'low',
        'project_root': project_root,
        'metadata': {
            'spawned_from': task_id,
            'spawn_context': REVIEW_SUGGESTIONS_SPAWN_CONTEXT,
            'escalation_id': f'review-suggestions-{task_id}',
            'suggestion_hash': suggestion_hash(dict(suggestion)),
        },
    }


def review_suggestion_parent(metadata: Mapping[str, Any]) -> str | None:
    """The task whose review spawned this follow-up, or None for any other task."""
    if metadata.get('spawn_context') != REVIEW_SUGGESTIONS_SPAWN_CONTEXT:
        return None
    return str(metadata.get('spawned_from') or '').strip() or None
