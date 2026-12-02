"""A review suggestion held until its task merges, and the merge-time rewritten check (task 8031)."""

from __future__ import annotations

import pytest
from _review_fixtures import review_issue

from orchestrator.review_suggestions.deferral import (
    DeferredSuggestion,
    latest_raises,
    partition_rewritten,
)
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion


def _at(location: str, *, tag: str = 'alpha') -> dict:
    return {**review_issue(tag), 'location': location}


class TestRecord:
    def test_the_record_carries_the_suggestion_and_the_head_it_was_raised_at(self):
        suggestion = review_issue('alpha')

        assert DeferredSuggestion(suggestion, 'h1').to_record() == {
            'suggestion': suggestion, 'raised_at': 'h1',
        }

    def test_a_record_round_trips(self):
        deferred = DeferredSuggestion(review_issue('alpha'), 'h1')

        assert DeferredSuggestion.from_record(deferred.to_record()) == deferred

    @pytest.mark.parametrize(
        'record',
        [
            ['not', 'a', 'dict'],
            {'raised_at': 'h1'},
            {'suggestion': 'text', 'raised_at': 'h1'},
            {'suggestion': {'location': 'src/a.py:1'}},
            {'suggestion': {'location': 'src/a.py:1'}, 'raised_at': 7},
        ],
    )
    def test_a_malformed_record_reads_as_none(self, record):
        assert DeferredSuggestion.from_record(record) is None


def test_latest_raises_keeps_one_entry_per_suggestion_in_first_seen_order_with_its_last_raise():
    a, b = review_issue('alpha'), review_issue('beta')
    a_again = dict(a)

    latest = latest_raises([
        DeferredSuggestion(a, 'h1'), DeferredSuggestion(b, 'h1'), DeferredSuggestion(a_again, 'h3'),
    ])

    assert latest == [DeferredSuggestion(a_again, 'h3'), DeferredSuggestion(b, 'h1')]
    assert latest[0].suggestion is a_again


class TestPartitionRewritten:
    _REWRITTEN = {'h1': {'src/a.py': [(10, 12)]}, 'h3': {'src/a.py': [(10, 12)]}}

    def _partition(self, entries):
        return partition_rewritten(
            entries, reviewed_head='h3', rewritten_lines=self._REWRITTEN, context_lines=3,
        )

    @pytest.mark.parametrize('location', ['src/a.py:11', 'src/a.py:15'])
    def test_a_line_the_later_commits_rewrote_is_not_filed(self, location):
        entry = DeferredSuggestion(_at(location), 'h1')

        fileable, rewritten = self._partition([entry])

        assert fileable == []
        assert rewritten == [
            UnfiledSuggestion(entry.suggestion, NotFiledReason.REWRITTEN_SINCE_RAISED),
        ]

    @pytest.mark.parametrize(
        ('location', 'raised_at'),
        [
            ('src/a.py:30', 'h1'),
            ('src/b.py:11', 'h1'),
            ('src/a.py', 'h1'),
            ('git log abc1234', 'h1'),
            ('src/a.py:x', 'h1'),
            ('', 'h1'),
            ('src/a.py:11', 'h3'),
            ('src/a.py:11', 'h2'),
        ],
    )
    def test_anything_not_proven_rewritten_is_fileable(self, location, raised_at):
        entry = DeferredSuggestion(_at(location), raised_at)

        fileable, rewritten = self._partition([entry])

        assert fileable == [entry]
        assert rewritten == []

    def test_fileable_entries_keep_input_order(self):
        entries = [
            DeferredSuggestion(_at('src/b.py:1', tag='b'), 'h1'),
            DeferredSuggestion(_at('src/a.py:11', tag='a'), 'h1'),
            DeferredSuggestion(_at('src/c.py:1', tag='c'), 'h1'),
        ]

        fileable, _rewritten = self._partition(entries)

        assert fileable == [entries[0], entries[2]]
