"""The submit_task arguments that hand one review suggestion to the curator."""

from __future__ import annotations

import json

import pytest
from _review_fixtures import review_issue

from orchestrator.agents.triage import suggestion_hash
from orchestrator.review_suggestions.curator_intake import (
    REVIEW_SUGGESTIONS_SPAWN_CONTEXT,
    review_suggestion_parent,
    review_suggestion_submit_arguments,
)

TASK_ID = '6201'
PROJECT_ROOT = '/srv/project'


def _arguments(suggestion: dict) -> dict:
    return review_suggestion_submit_arguments(
        suggestion, task_id=TASK_ID, project_root=PROJECT_ROOT,
    )


def test_title_description_priority_and_project_root() -> None:
    suggestion = review_issue('alpha')
    suggestion['description'] = 'x' * 100

    arguments = _arguments(suggestion)

    assert arguments['title'] == (
        f"[{suggestion['category']}] {suggestion['location']}: "
        f"{suggestion['description'][:60]}"
    )
    assert arguments['description'] == suggestion['description']
    assert arguments['priority'] == 'low'
    assert arguments['project_root'] == PROJECT_ROOT


def test_metadata_carries_provenance_and_the_per_item_idempotency_key() -> None:
    suggestion = review_issue('alpha')

    assert _arguments(suggestion)['metadata'] == {
        'spawned_from': TASK_ID,
        'spawn_context': 'review_suggestions',
        'escalation_id': f'review-suggestions-{TASK_ID}',
        'suggestion_hash': suggestion_hash(suggestion),
    }


def test_details_is_text_fastmcp_will_not_pre_parse_as_json() -> None:
    details = _arguments(review_issue('alpha'))['details']

    assert isinstance(details, str)
    with pytest.raises(ValueError):
        json.loads(details)


@pytest.mark.parametrize(
    'field', ['reviewer', 'severity', 'category', 'location', 'suggested_fix'],
)
def test_details_carries_every_field_but_the_description(field: str) -> None:
    suggestion = review_issue('alpha')

    assert suggestion[field] in _arguments(suggestion)['details']


def test_suggestion_missing_optional_keys_still_yields_arguments() -> None:
    arguments = _arguments({'description': 'only a description'})

    assert arguments['title'] == '[] : only a description'
    assert arguments['description'] == 'only a description'
    with pytest.raises(ValueError):
        json.loads(arguments['details'])


@pytest.mark.parametrize('kind', ['commit_message', 'edited_task_record'])
def test_a_suggestion_no_standalone_task_can_deliver_is_refused(kind: str) -> None:
    suggestion = {**review_issue('alpha'), 'location_kind': kind}

    with pytest.raises(ValueError) as refused:
        _arguments(suggestion)

    assert suggestion['location'] in str(refused.value)
    assert kind in str(refused.value)


def test_a_suggestion_declared_to_point_at_a_file_is_filed_as_without_the_field() -> None:
    plain = review_issue('alpha')

    declared = _arguments({**plain, 'location_kind': 'file'})

    assert declared['metadata'] == _arguments(plain)['metadata']
    assert declared['title'] == _arguments(plain)['title']


def test_the_parent_reader_parses_what_the_writer_wrote() -> None:
    metadata = _arguments(review_issue('alpha'))['metadata']

    assert metadata['spawn_context'] == REVIEW_SUGGESTIONS_SPAWN_CONTEXT
    assert review_suggestion_parent(metadata) == TASK_ID


@pytest.mark.parametrize('spawned_from', [5494, ' 5494 '])
def test_the_parent_is_normalised_to_a_bare_task_id(spawned_from: object) -> None:
    metadata = {'spawn_context': 'review_suggestions', 'spawned_from': spawned_from}

    assert review_suggestion_parent(metadata) == '5494'


@pytest.mark.parametrize('metadata', [
    {'spawn_context': 'agent_followup', 'spawned_from': '5494'},
    {'spawned_from': '5494'},
    {'spawn_context': 'review_suggestions'},
    {'spawn_context': 'review_suggestions', 'spawned_from': None},
    {'spawn_context': 'review_suggestions', 'spawned_from': ''},
])
def test_a_task_no_review_spawned_has_no_parent(metadata: dict) -> None:
    assert review_suggestion_parent(metadata) is None
