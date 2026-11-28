"""The curator vocabulary's defect surface: ``metadata.defects`` on a candidate (plans/defect-tests-prd.md θ1).

A candidate carries the declarations its submission sent, read leniently like its follow-up items,
and its ``payload_hash`` keys on their refs so a cached decision never outlives a change to them.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from shared.defects import (
    DEFECTS_METADATA_KEY,
    DefectDeclaration,
    DefectOrigin,
    DefectStatus,
    mint_explore_ref,
    mint_human_ref,
)

from fused_memory.middleware.curator_types import CandidateTask, RewrittenTask, defects_of

_CURATOR_TYPES_LOGGER = 'fused_memory.middleware.curator_types'
_DECLARED_AT = datetime(2026, 11, 28, 9, 30, tzinfo=UTC)


def _declaration(ref: str, summary: str = 'the retry loop swallows the timeout') -> DefectDeclaration:
    return DefectDeclaration(
        ref=ref,
        origin=DefectOrigin.EXPLORATORY,
        summary=summary,
        declared_at=_DECLARED_AT,
        declared_by='claude-task-1-implementer',
        status=DefectStatus.OPEN,
    )


_FIRST = _declaration(mint_explore_ref('run-1', 1))
_SECOND = _declaration(mint_explore_ref('run-1', 2))


def _census_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _CURATOR_TYPES_LOGGER and record.levelno == logging.WARNING
        and record.getMessage().startswith('task_metadata.schema_warning ')
    ]


@pytest.fixture
def census(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.WARNING, logger=_CURATOR_TYPES_LOGGER)
    return caplog


class TestDefectsOf:
    def test_an_absent_key_reads_as_none_without_a_census_line(
        self, census: pytest.LogCaptureFixture,
    ) -> None:
        assert defects_of({}) == ()
        assert _census_lines(census) == []

    def test_a_valid_list_is_its_declarations_in_stored_order(self) -> None:
        stored = [_SECOND.model_dump(mode='json'), _FIRST.model_dump(mode='json')]
        assert defects_of({DEFECTS_METADATA_KEY: stored}) == (_SECOND, _FIRST)

    @pytest.mark.parametrize(
        'value',
        [
            pytest.param(_FIRST.model_dump(mode='json'), id='not-a-list'),
            pytest.param([{**_FIRST.model_dump(mode='json'), 'ref': 'bogus:1'}], id='invalid-entry'),
            pytest.param(
                [_FIRST.model_dump(mode='json'), _declaration(_FIRST.ref, 'again').model_dump(mode='json')],
                id='repeated-ref',
            ),
        ],
    )
    def test_a_malformed_value_reads_as_none_with_a_census_line(
        self, value: Any, census: pytest.LogCaptureFixture,
    ) -> None:
        assert defects_of({DEFECTS_METADATA_KEY: value}) == ()
        [line] = _census_lines(census)
        assert f'key={DEFECTS_METADATA_KEY}' in line


class TestCandidateDefects:
    def test_a_candidate_defaults_to_no_declarations(self) -> None:
        assert CandidateTask(title='t').defects == ()

    def test_a_declaration_changes_the_payload_hash(self) -> None:
        bare = CandidateTask(title='t', description='d')
        declared = CandidateTask(title='t', description='d', defects=(_FIRST,))
        assert bare.payload_hash() != declared.payload_hash()

    def test_the_hash_is_blind_to_declaration_order(self) -> None:
        forward = CandidateTask(title='t', defects=(_FIRST, _SECOND))
        backward = CandidateTask(title='t', defects=(_SECOND, _FIRST))
        assert forward.payload_hash() == backward.payload_hash()

    def test_different_refs_hash_differently(self) -> None:
        other = _declaration(mint_human_ref(_DECLARED_AT, 'a human report'))
        assert (
            CandidateTask(title='t', defects=(_FIRST,)).payload_hash()
            != CandidateTask(title='t', defects=(other,)).payload_hash()
        )

    def test_a_rewritten_task_carries_no_declarations(self) -> None:
        rewritten = RewrittenTask(
            title='t', description='d', details='', files_to_modify=['a.py'], priority='low',
        )
        assert CandidateTask.from_rewritten_task(rewritten).defects == ()
