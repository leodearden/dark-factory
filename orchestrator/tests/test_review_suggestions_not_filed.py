"""The record a reviewed task keeps of a review suggestion not filed as a task (task 8031)."""

from __future__ import annotations

import dataclasses

import pytest
from _review_fixtures import review_issue

from orchestrator.agents.triage import suggestion_hash
from orchestrator.review_suggestions.not_filed import (
    NOT_FILED_METADATA_KEY,
    NotFiledReason,
    UnfiledSuggestion,
)


def test_the_metadata_key_is_review_suggestions_not_filed():
    assert NOT_FILED_METADATA_KEY == 'review_suggestions_not_filed'


def test_the_reasons_are_the_three_undeliverable_shapes():
    assert [reason.value for reason in NotFiledReason] == [
        'commit_message', 'edited_task_record', 'rewritten_since_raised',
    ]


def test_the_note_names_the_suggestion_by_hash_and_carries_its_identity_fields():
    suggestion = review_issue('alpha')

    note = UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE).note()

    assert note == {
        'suggestion_hash': suggestion_hash(dict(suggestion)),
        'reason': 'commit_message',
        'location': 'src/alpha.py:5',
        'category': 'category-alpha',
        'description': 'description-alpha',
    }


@pytest.mark.parametrize('absent', ['location', 'category', 'description'])
def test_an_absent_identity_field_is_noted_blank(absent):
    suggestion = review_issue('alpha')
    del suggestion[absent]

    note = UnfiledSuggestion(suggestion, NotFiledReason.EDITED_TASK_RECORD).note()

    assert note[absent] == ''
    assert note['suggestion_hash'] == suggestion_hash(dict(suggestion))


def test_an_unfiled_suggestion_is_frozen():
    unfiled = UnfiledSuggestion(review_issue('alpha'), NotFiledReason.REWRITTEN_SINCE_RAISED)

    with pytest.raises(dataclasses.FrozenInstanceError):
        unfiled.reason = NotFiledReason.COMMIT_MESSAGE  # type: ignore[misc]
