"""Tests for fused_memory.middleware.agent_filing_routing_guard (task 4842)."""

from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from _submit_stack import Stack
from _submit_stack import curator_creates as curator_creates
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from _submit_stack import stack as stack
from shared.agent_filing_sources import AgentFilingSource
from shared.pure_gate_provenance import PURE_GATE_FROM_KEY, PureGateTrigger, is_pure_gate_shape
from shared.task_metadata import HUMAN_CURATOR_GATE_KEY
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware.agent_filing_routing_guard import route_agent_filing
from fused_memory.middleware.curator_types import PreparedCandidate
from fused_memory.middleware.gitignored_deliverable_guard import GitignoredDeliverableFinding

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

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
        assert result.converted_by is PureGateTrigger.GITIGNORED_DELIVERABLE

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
        assert result.converted_by is None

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
        assert result.converted_by is PureGateTrigger.HUMAN_CURATOR_GATE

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


_ENFORCE_ENV_VAR = 'FUSED_GITIGNORED_DELIVERABLE_ENFORCE'
_COMMITTABLE = 'src/app/a.py'

# The keys each source's prompt template sends beside source and files.
_TEMPLATE_KEYS: dict[AgentFilingSource, dict[str, str]] = {
    AgentFilingSource.AGENT_FOLLOWUP: {'spawn_context': 'agent_followup'},
    AgentFilingSource.STEWARD_TRIAGE: {
        'spawn_context': 'steward-triage', 'escalation_id': 'esc-1-1', 'suggestion_hash': 'h-triage',
    },
    AgentFilingSource.STEWARD_SWEEPUP: {
        'spawn_context': 'steward-sweepup', 'escalation_id': 'esc-1-2', 'suggestion_hash': 'h-sweepup',
    },
    AgentFilingSource.REVIEW_CYCLE: {
        'review_id': 'review-1', 'escalation_id': 'esc-review-1-1', 'suggestion_hash': 'h-review',
    },
}


@pytest.fixture
def ignoring_stack(stack: Stack, monkeypatch: pytest.MonkeyPatch) -> Stack:
    """The stack's root as a real git repo ignoring ``.taskmaster/``, with the lint in warn mode."""
    if shutil.which('git') is None:
        pytest.skip('git is not available')
    subprocess.run(['git', 'init', '-q', stack.root], check=True)
    Path(stack.root, '.gitignore').write_text('.taskmaster/\n')
    monkeypatch.delenv(_ENFORCE_ENV_VAR, raising=False)
    return stack


async def _parent(stack: Stack) -> str:
    return await stack.seed('Ship the retry budget', {'files': [_COMMITTABLE]}, status='done')


def _filing_metadata(source: AgentFilingSource, parent: str, files: list[str], **extra: Any) -> dict[str, Any]:
    spawned_from = {} if source is AgentFilingSource.REVIEW_CYCLE else {'spawned_from': parent}
    return {'source': source.value, 'files': files, **_TEMPLATE_KEYS[source], **spawned_from, **extra}


async def _submit(
    stack: Stack, metadata: dict[str, Any], *, description: str = 'Edit the task store: one observation.',
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The submit_task response and the ticket's resolve_ticket answer."""
    submitted = await stack.call(
        'submit_task', title='Edit the task store', description=description, priority='low', metadata=metadata,
    )
    assert 'ticket' in submitted, submitted
    return submitted, await stack.resolve(submitted['ticket'])


async def _stored_metadata(stack: Stack, resolved: dict[str, Any]) -> dict[str, Any]:
    assert resolved.get('status') == 'created', resolved
    return await stack.metadata(str(resolved['task_id']))


def _assert_stored_pure_gate(metadata: dict[str, Any], trigger: str) -> None:
    assert metadata['task_kind'] == 'deterministic', metadata
    assert metadata['always_escalates'] is True, metadata
    assert metadata[PURE_GATE_FROM_KEY] == trigger, metadata


class TestAgentFilingRoutingAtSubmit:
    """Through tools.py::submit_task, the real interceptor and SqliteTaskBackend, against a real git repo."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize('source', list(AgentFilingSource))
    async def test_agent_filing_of_gitignored_files_is_stored_as_a_pure_gate(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate], source: AgentFilingSource,
    ) -> None:
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(ignoring_stack, _filing_metadata(source, parent, [_IGNORED]))

        assert submitted['routing_notice']['pure_gate_from'] == 'gitignored_deliverable', submitted
        assert 'gitignored_deliverable_warning' not in submitted, submitted
        _assert_stored_pure_gate(await _stored_metadata(ignoring_stack, resolved), 'gitignored_deliverable')

    @pytest.mark.asyncio
    async def test_planning_mode_agent_filing_is_stored_as_a_pure_gate(self, ignoring_stack: Stack) -> None:
        parent = await _parent(ignoring_stack)

        result = await ignoring_stack.call(
            'submit_task', title='Edit the task store', description='Edit the task store: one observation.',
            priority='low', planning_mode=True,
            metadata=_filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [_IGNORED]),
        )

        assert 'error' not in result, result
        assert result['routing_notice']['pure_gate_from'] == 'gitignored_deliverable', result
        assert 'gitignored_deliverable_warning' not in result, result
        _assert_stored_pure_gate(await ignoring_stack.metadata(str(result['task_id'])), 'gitignored_deliverable')

    @pytest.mark.asyncio
    async def test_non_agent_filing_keeps_the_warn_posture(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        submitted, resolved = await _submit(ignoring_stack, {'files': [_IGNORED]})

        assert 'gitignored_deliverable_warning' in submitted, submitted
        assert 'routing_notice' not in submitted, submitted
        stored = await _stored_metadata(ignoring_stack, resolved)
        assert stored['task_kind'] == 'normal', stored
        assert PURE_GATE_FROM_KEY not in stored, stored

    @pytest.mark.asyncio
    async def test_enforce_mode_converts_an_agent_filing_rather_than_rejecting_it(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate], monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(_ENFORCE_ENV_VAR, '1')
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack, _filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [_IGNORED]),
        )

        assert 'error' not in submitted, submitted
        _assert_stored_pure_gate(await _stored_metadata(ignoring_stack, resolved), 'gitignored_deliverable')

    @pytest.mark.asyncio
    async def test_agent_filing_with_human_curator_gate_is_stored_as_a_human_gate(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack,
            _filing_metadata(
                AgentFilingSource.AGENT_FOLLOWUP, parent, [_COMMITTABLE], **{HUMAN_CURATOR_GATE_KEY: True},
            ),
        )

        assert submitted['routing_notice']['pure_gate_from'] == 'human_curator_gate', submitted
        stored = await _stored_metadata(ignoring_stack, resolved)
        _assert_stored_pure_gate(stored, 'human_curator_gate')
        assert stored[HUMAN_CURATOR_GATE_KEY] is True, stored

    @pytest.mark.asyncio
    async def test_agent_filing_with_one_committable_path_stays_normal(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack,
            _filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [_IGNORED, _COMMITTABLE]),
        )

        assert 'routing_notice' not in submitted, submitted
        stored = await _stored_metadata(ignoring_stack, resolved)
        assert stored['task_kind'] == 'normal', stored
        assert PURE_GATE_FROM_KEY not in stored, stored


_ROUTING_INTENT_ENFORCE_ENV_VAR = 'FUSED_ROUTING_INTENT_ENFORCE'
_NO_CODE_DESCRIPTION = 'Edit the task store: no-code, one observation.'


class TestConvertedAgentFilingIsNotLintedAsANormalTask:
    """The routing-intent and operational-suggestion lints read the routed task, which is a pure gate."""

    @pytest.mark.asyncio
    async def test_a_converted_filing_that_declares_a_non_code_path_carries_no_routing_intent_warning(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack, _filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [_IGNORED]),
            description=_NO_CODE_DESCRIPTION,
        )

        assert submitted['routing_notice']['pure_gate_from'] == 'gitignored_deliverable', submitted
        assert 'routing_intent_warning' not in submitted, submitted
        _assert_stored_pure_gate(await _stored_metadata(ignoring_stack, resolved), 'gitignored_deliverable')

    @pytest.mark.asyncio
    async def test_routing_intent_enforce_mode_converts_rather_than_rejects_the_filing(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate], monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(_ROUTING_INTENT_ENFORCE_ENV_VAR, '1')
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack, _filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [_IGNORED]),
            description=_NO_CODE_DESCRIPTION,
        )

        assert 'error' not in submitted, submitted
        _assert_stored_pure_gate(await _stored_metadata(ignoring_stack, resolved), 'gitignored_deliverable')

    @pytest.mark.asyncio
    async def test_a_converted_human_gate_that_asks_for_a_confirmation_carries_no_operational_suggestion(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        parent = await _parent(ignoring_stack)

        submitted, resolved = await _submit(
            ignoring_stack,
            _filing_metadata(AgentFilingSource.AGENT_FOLLOWUP, parent, [], **{HUMAN_CURATOR_GATE_KEY: True}),
            description='Confirm the curated retry-budget list.',
        )

        assert submitted['routing_notice']['pure_gate_from'] == 'human_curator_gate', submitted
        assert 'operational_suggestion_warning' not in submitted, submitted
        _assert_stored_pure_gate(await _stored_metadata(ignoring_stack, resolved), 'human_curator_gate')

    @pytest.mark.asyncio
    async def test_a_non_agent_filing_that_declares_a_non_code_path_keeps_its_routing_intent_warning(
        self, ignoring_stack: Stack, curator_creates: list[PreparedCandidate],
    ) -> None:
        submitted, _resolved = await _submit(ignoring_stack, {'files': [_IGNORED]}, description=_NO_CODE_DESCRIPTION)

        assert 'routing_intent_warning' in submitted, submitted
        assert 'routing_notice' not in submitted, submitted
