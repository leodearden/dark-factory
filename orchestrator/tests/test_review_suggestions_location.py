"""Tests for reading a reviewer issue's ``location``: its file, and its file and line."""

from __future__ import annotations

import pytest

from orchestrator.review_suggestions.location import file_and_line, location_file


class TestLocationFile:
    def test_file_and_line(self):
        """(a) ``file:line`` → the file."""
        assert location_file('src/foo.py:42') == 'src/foo.py'

    def test_file_only(self):
        """(b) no ``:`` at all → the whole location."""
        assert location_file('src/foo.py') == 'src/foo.py'

    def test_line_range(self):
        """(c) ``file:start-end`` → the file, though no single line parses."""
        assert location_file('src/foo.py:12-20') == 'src/foo.py'

    def test_path_symbol_citation(self):
        """(d) the mandated ``path::symbol`` citation form → the path."""
        assert location_file('orchestrator/src/orchestrator/workflow.py::_review') == (
            'orchestrator/src/orchestrator/workflow.py'
        )

    def test_surrounding_whitespace_is_stripped(self):
        """(e) surrounding whitespace is not part of the file."""
        assert location_file('  src/foo.py:3  ') == 'src/foo.py'

    @pytest.mark.parametrize('unusable', [None, 123, '', '   ', ':42', ':'])
    def test_unusable_locations_are_none(self, unusable):
        """(f) non-str, empty, whitespace-only or empty file part → None."""
        assert location_file(unusable) is None

    @pytest.mark.parametrize('location', [
        'src/foo.py (helper)',
        'src/foo.py(helper)',
        'src/foo.py\t(x)',
        'src/foo.py (helper):42',
    ])
    def test_parenthetical_annotation_is_not_part_of_the_file(self, location):
        """(g) a ``path (symbol)`` citation names ``path``."""
        assert location_file(location) == 'src/foo.py'

    def test_slash_inside_annotation_does_not_leak_into_the_path(self):
        """(g) the real archived form: a ``/`` inside the parenthetical."""
        location = (
            'orchestrator/src/orchestrator/chronic_flake.py '
            '(compute_chronic_flakes / read_flaky_ledger)'
        )
        assert location_file(location) == 'orchestrator/src/orchestrator/chronic_flake.py'

    @pytest.mark.parametrize('location', ['(general)', '  (n/a)  '])
    def test_annotation_only_location_is_none(self, location):
        """(h) a location that is ONLY an annotation names no file."""
        assert location_file(location) is None

    @pytest.mark.parametrize('location', [
        'src/foo.py, src/bar.py',
        'src/foo.py,src/bar.py',
        'src/foo.py; x',
        'src/foo.py, src/bar.py:3',
    ])
    def test_a_list_separator_ends_the_file(self, location):
        """(i) a comma- or semicolon-separated list names its FIRST file."""
        assert location_file(location) == 'src/foo.py'


class TestFileAndLine:
    @pytest.mark.parametrize(
        ('location', 'read'),
        [
            ('src/a.py:15', ('src/a.py', 15)),
            (' src/a.py: 15 ', ('src/a.py', 15)),
            ('src/a.py', ('src/a.py', None)),
            ('README.md (setup section)', ('README.md', None)),
        ],
    )
    def test_a_file_with_an_optional_single_line(self, location, read):
        assert file_and_line(location) == read

    @pytest.mark.parametrize(
        'unusable', ['src/a.py:x', 'src/a.py:12-20', 'path.py::symbol', ':42', '', None, 42],
    )
    def test_a_location_with_no_file_or_no_single_line_after_the_colon_is_none(self, unusable):
        assert file_and_line(unusable) is None
