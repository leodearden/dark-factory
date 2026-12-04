"""Tests for fused_memory.middleware.agent_filing_routing_guard (task 4842)."""

from __future__ import annotations

import copy

import pytest
from shared.agent_filing_sources import AgentFilingSource
from shared.pure_gate_provenance import PURE_GATE_FROM_KEY, is_pure_gate_shape
from shared.task_metadata import HUMAN_CURATOR_GATE_KEY

from fused_memory.middleware.agent_filing_routing_guard import route_agent_filing
from fused_memory.middleware.gitignored_deliverable_guard import GitignoredDeliverableFinding

_IGNORED = '.taskmaster/tasks/tasks.json'
_FINDING = GitignoredDeliverableFinding(ignored_paths=(_IGNORED,))


def _agent_filing(source: str, **extra: object) -> dict[str, object]:
    return {'source': source, 'task_kind': 'normal', 'files': [_IGNORED], **extra}


class TestRouteAgentFiling:
    @pytest.mark.parametrize('source', list(AgentFilingSource))
    def test_agent_filing_of_gitignored_files_becomes_a_stamped_pure_gate(self, source):
        result = route_agent_filing(_agent_filing(source.value), _FINDING)

        assert is_pure_gate_shape(result.metadata)
        assert result.metadata[PURE_GATE_FROM_KEY] == 'gitignored_deliverable'
        assert result.metadata['files'] == [_IGNORED]
        assert result.metadata['source'] == source.value
        assert result.lint_finding is None

    @pytest.mark.parametrize(
        'metadata',
        [
            {'task_kind': 'normal', 'files': [_IGNORED]},
            {'source': 'manual', 'task_kind': 'normal', 'files': [_IGNORED]},
            {'source': 7, 'task_kind': 'normal', 'files': [_IGNORED]},
            {'source': ['agent-followup'], 'task_kind': 'normal', 'files': [_IGNORED]},
        ],
        ids=['source_absent', 'source_manual', 'source_int', 'source_list'],
    )
    def test_non_agent_filing_passes_through_with_its_finding(self, metadata):
        result = route_agent_filing(metadata, _FINDING)

        assert result.metadata is metadata
        assert result.lint_finding is _FINDING

    def test_agent_filing_without_finding_or_marker_is_untouched(self):
        metadata = _agent_filing(AgentFilingSource.AGENT_FOLLOWUP.value, files=['src/app/a.py'])

        result = route_agent_filing(metadata, None)

        assert result.metadata is metadata
        assert result.lint_finding is None

    @pytest.mark.parametrize('marker', [True, 'true'], ids=['bool_true', 'string_true_fails_closed'])
    def test_agent_filing_with_human_curator_gate_becomes_a_human_gate(self, marker):
        metadata = _agent_filing(
            AgentFilingSource.STEWARD_TRIAGE.value,
            files=['src/app/a.py'],
            **{HUMAN_CURATOR_GATE_KEY: marker},
        )

        result = route_agent_filing(metadata, None)

        assert is_pure_gate_shape(result.metadata)
        assert result.metadata[PURE_GATE_FROM_KEY] == 'human_curator_gate'
        assert result.metadata[HUMAN_CURATOR_GATE_KEY] == marker
        assert result.lint_finding is None

    def test_marker_wins_over_a_finding_and_consumes_it(self):
        metadata = _agent_filing(
            AgentFilingSource.REVIEW_CYCLE.value, **{HUMAN_CURATOR_GATE_KEY: True},
        )

        result = route_agent_filing(metadata, _FINDING)

        assert result.metadata[PURE_GATE_FROM_KEY] == 'human_curator_gate'
        assert result.lint_finding is None

    @pytest.mark.parametrize(
        'metadata',
        [
            {
                'source': 'agent-followup',
                'task_kind': 'deterministic',
                'before_done': {'kind': 'script', 'script': 'x.sh'},
                'files': [_IGNORED],
            },
            {
                'source': 'agent-followup',
                'task_kind': 'deterministic',
                'always_escalates': True,
                'files': [_IGNORED],
            },
        ],
        ids=['deterministic_with_before_done', 'already_a_pure_gate'],
    )
    def test_already_deterministic_agent_filing_is_untouched(self, metadata):
        before_done = copy.deepcopy(metadata.get('before_done'))

        result = route_agent_filing(metadata, _FINDING)

        assert result.metadata is metadata
        assert result.metadata.get('before_done') == before_done
        assert result.lint_finding is _FINDING

    def test_input_is_not_mutated_on_conversion(self):
        metadata = _agent_filing(AgentFilingSource.STEWARD_SWEEPUP.value)
        snapshot = copy.deepcopy(metadata)

        result = route_agent_filing(metadata, _FINDING)

        assert result.metadata is not metadata
        assert metadata == snapshot

    def test_non_agent_filing_with_human_curator_gate_is_untouched(self):
        metadata = {'task_kind': 'normal', 'files': ['src/app/a.py'], HUMAN_CURATOR_GATE_KEY: True}

        result = route_agent_filing(metadata, None)

        assert result.metadata is metadata
        assert result.lint_finding is None
