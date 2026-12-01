"""Tests for shared.filing_origin: the project a task filing names as the one it was filed from.

docs/task-authoring.md §3.5. Metadata uses the bare wire key ``'filed_from_project'`` so a renamed
constant fails here as the stored-data format change it is.
"""

from __future__ import annotations

import pytest

from shared.filing_origin import filed_from_project
from shared.task_metadata import parse_metadata


@pytest.mark.parametrize(('stamp', 'expected'), [
    pytest.param('reify', 'reify', id='plain'),
    pytest.param('Solar-Challenge', 'solar_challenge', id='normalised'),
    pytest.param('  dark_factory  ', 'dark_factory', id='padded'),
    pytest.param('', None, id='empty'),
    pytest.param('   ', None, id='blank'),
    pytest.param(None, None, id='none'),
    pytest.param(7, None, id='int'),
    pytest.param(['reify'], None, id='list'),
])
def test_filed_from_project_reads_the_stamp_as_a_normalised_project_id(stamp: object, expected: str | None) -> None:
    assert filed_from_project({'filed_from_project': stamp}) == expected


def test_an_unstamped_filing_names_no_origin_project() -> None:
    assert filed_from_project({}) is None


def test_filed_from_project_is_a_blessed_metadata_key() -> None:
    _, warnings = parse_metadata(
        {'filed_from_project': 'reify', 'filed_from_project_control': 'v'}, direction='read',
    )

    unknown_key_fields = {w.field for w in warnings if w.code == 'unknown_key'}
    assert 'filed_from_project' not in unknown_key_fields
    assert 'filed_from_project_control' in unknown_key_fields
