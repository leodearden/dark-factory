"""Which review suggestions no standalone task can deliver (task 8031)."""

from __future__ import annotations

import pytest
from _review_fixtures import review_issue

from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion
from orchestrator.review_suggestions.target import (
    CommitStanding,
    TargetPartition,
    named_commit_tokens,
    partition_by_target,
)


def _at(location: str | None, *, location_kind: str | None = None, tag: str = 'alpha') -> dict:
    suggestion = review_issue(tag)
    if location is None:
        del suggestion['location']
    else:
        suggestion['location'] = location
    if location_kind is not None:
        suggestion['location_kind'] = location_kind
    return suggestion


class TestNamedCommitTokens:
    @pytest.mark.parametrize(
        ('location', 'tokens'),
        [
            ('commit f36eb05 (message body, item 4)', ('f36eb05',)),
            ('a2ddba4 (commit message body, first bullet)', ('a2ddba4',)),
            ('git log f667cf1', ('f667cf1',)),
            ('Commit F36EB05', ('f36eb05',)),
            ('GIT LOG f667cf1', ('f667cf1',)),
            ('F667CF1', ('f667cf1',)),
            ('src/foo.py:42', ()),
            ('orchestrator/workflow.py:10 (since a2ddba4)', ()),
            ('abc1234def.py:3', ()),
            ('', ()),
            (None, ()),
        ],
    )
    def test_an_undeclared_suggestion_names_only_a_leading_sha(self, location, tokens):
        assert named_commit_tokens(_at(location)) == tokens

    def test_a_non_string_location_names_nothing(self):
        assert named_commit_tokens({'location': 42}) == ()

    def test_a_declared_commit_message_names_every_sha_in_order_once(self):
        suggestion = _at('f36eb05 and d68fd06, again F36EB05', location_kind='commit_message')

        assert named_commit_tokens(suggestion) == ('f36eb05', 'd68fd06')

    def test_a_declared_edited_task_record_names_no_commit(self):
        suggestion = _at('commit f36eb05', location_kind='edited_task_record')

        assert named_commit_tokens(suggestion) == ()


class TestPartitionByTarget:
    def test_a_declared_edited_task_record_is_unfiled_without_any_standing(self):
        suggestion = _at('task 117 record (details)', location_kind='edited_task_record')

        partition = partition_by_target([suggestion], {})

        assert partition == TargetPartition(
            fileable=(),
            unfiled=(UnfiledSuggestion(suggestion, NotFiledReason.EDITED_TASK_RECORD),),
            dropped=(),
        )

    def test_a_leading_sha_on_this_branch_only_is_an_unfiled_commit_message(self):
        suggestion = _at('git log f667cf1')

        partition = partition_by_target([suggestion], {'f667cf1': CommitStanding.BRANCH_ONLY})

        assert partition.unfiled == (UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE),)
        assert partition.fileable == ()
        assert partition.dropped == ()

    def test_a_leading_sha_main_contains_is_dropped_without_a_note(self):
        suggestion = _at('git log f667cf1')

        partition = partition_by_target([suggestion], {'f667cf1': CommitStanding.ON_MAIN})

        assert partition.dropped == (suggestion,)
        assert partition.unfiled == ()
        assert partition.fileable == ()

    @pytest.mark.parametrize('standings', [{'f667cf1': CommitStanding.ELSEWHERE}, {}])
    def test_a_leading_sha_elsewhere_or_unresolved_is_fileable(self, standings):
        suggestion = _at('git log f667cf1')

        partition = partition_by_target([suggestion], standings)

        assert partition.fileable == (suggestion,)
        assert partition.unfiled == ()
        assert partition.dropped == ()

    def test_a_declared_commit_message_with_no_resolvable_sha_is_unfiled(self):
        suggestion = _at('the subject line of the step-3 commit', location_kind='commit_message')

        partition = partition_by_target([suggestion], {})

        assert partition.unfiled == (UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE),)
        assert partition.fileable == ()

    def test_a_declared_commit_message_naming_a_commit_on_main_is_dropped(self):
        suggestion = _at('f36eb05 (body)', location_kind='commit_message')

        partition = partition_by_target([suggestion], {'f36eb05': CommitStanding.ON_MAIN})

        assert partition.dropped == (suggestion,)
        assert partition.unfiled == ()

    def test_code_suggestions_stay_fileable_in_order_as_the_same_objects(self):
        first, second = _at('src/a.py:3', tag='a'), _at('src/b.py', tag='b')
        held = _at('git log f667cf1', tag='c')

        partition = partition_by_target(
            [first, held, second], {'f667cf1': CommitStanding.BRANCH_ONLY},
        )

        assert len(partition.fileable) == 2
        assert partition.fileable[0] is first
        assert partition.fileable[1] is second
