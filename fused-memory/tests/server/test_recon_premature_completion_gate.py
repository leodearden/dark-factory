"""Integration tests for the premature-completion-claim write-gate in
add_memory and add_episode (task 2824).

A recon-stage- write that frames a specific task as COMPLETE in present/past
tense ("task N has landed and now enforces X") is soft-blocked when that
task's LIVE status is confirmed non-terminal; it passes when the task is
actually done/cancelled, and fails OPEN whenever the live status cannot be
resolved (task_interceptor unconfigured, project_id unknown, get_statuses
raises, or a status is unknown/absent).

Closes the gap left by task 2628 (live-status *fields*) and task 2624
(Stage-2's own *task* writes): neither cross-checked present-tense
completion-claim *phrasing* against the named task's live status.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from _task_facts_rows import task_facts_rows
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.server.tools import create_mcp_server

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

# Frames task 5252 as complete in present tense ("has landed", "now enforces").
_COMPLETION_CONTENT = 'task 5252 has landed and now enforces the manifest gate'
# (task 3403) The same claim, with a dotted doc-and-line citation between the
# ref and its completion phrase. Byte-identical to the unit fixture in
# test_recon_prose_grammar.py, keeping the unit and gate layers in lockstep. Before the
# clause-splitter widening every dot ended a clause, so this shattered into
# 'Task 5252 (see CLAUDE' + 'md:95) has landed and now enforces the gate' — the
# first clause holds the ref with no completion phrase, the second holds the
# completion phrase with no ref, and the gate never fired.
_COMPLETION_DOTTED_CONTENT = (
    'Task 5252 (see CLAUDE.md:95) has landed and now enforces the gate.'
)
_PROJECT_ID = 'dark_factory'
_KNOWN_PROJECTS = {'dark_factory': '/root'}


def _server_with_statuses(mock_service, statuses):
    """Build a server whose task store answers `statuses`, a string-keyed {id: status} map.

    This gate reads get_statuses; the completion-claim gate that runs after it
    reads get_task_facts, so both are stubbed from the same map.
    """
    task_interceptor = MagicMock()
    task_interceptor.get_statuses = AsyncMock(return_value=statuses)
    task_interceptor.get_task_facts = AsyncMock(return_value=task_facts_rows(statuses))
    return create_mcp_server(
        mock_service,
        task_interceptor=task_interceptor,
        known_projects=_KNOWN_PROJECTS,
    )


def _allowing_service():
    """An AsyncMock memory_service whose add_memory returns a dict-dumpable
    result (so the tool's `return result.model_dump()` yields a real dict).
    """
    mock_service = AsyncMock()
    _mem_result = MagicMock()
    _mem_result.model_dump.return_value = {'id': 'x'}
    mock_service.add_memory.return_value = _mem_result
    return mock_service


def _allowing_episode_service():
    """An AsyncMock memory_service whose add_episode returns a dict-dumpable
    result (so the tool's `return result.model_dump()` yields a real dict).
    """
    mock_service = AsyncMock()
    _ep_result = MagicMock()
    _ep_result.model_dump.return_value = {'id': 'ep'}
    mock_service.add_episode.return_value = _ep_result
    return mock_service


class TestAddMemoryPrematureCompletionGate:
    """Write-gate: recon-stage- agents must not write a present-tense
    completion claim about a task that is still LIVE/non-terminal via
    add_memory, for the gated categories (decisions_and_rationale /
    observations_and_summaries / entities_and_relations / temporal_facts).
    """

    @pytest.mark.asyncio
    async def test_rejects_completion_claim_for_in_progress_task(self):
        """Completion claim + gated category + recon-stage agent + the named
        task LIVE in-progress → rejected. Standard error dict, and
        memory_service.add_memory must NOT be called. (Acceptance case.)
        """
        mock_service = AsyncMock()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert isinstance(result, dict), f'Expected dict, got {type(result)}: {result!r}'
        assert result.get('error') == 'premature_completion_claim_write_blocked', (
            f"Expected error='premature_completion_claim_write_blocked', got: {result!r}"
        )
        assert result.get('error_type') == 'ReconPrematureCompletionClaimWriteRejected', (
            f"Expected error_type='ReconPrematureCompletionClaimWriteRejected', got: {result!r}"
        )
        assert result.get('content_excerpt') == _COMPLETION_CONTENT[:200], (
            f'Expected content_excerpt=content[:200], got: {result!r}'
        )
        assert result.get('hint'), f'Expected a non-empty hint, got: {result!r}'
        mock_service.add_memory.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_completion_claim_with_dotted_token_between_ref_and_claim(self):
        """(task 3403) A dotted doc citation between the ref and its completion
        phrase must not let a premature completion claim past the gate.

        This pins the shipped consequence of the clause-splitter widening, not
        just the pure detector: the live get_statuses cross-check only runs on a
        write the textual half already flagged, so a shattered clause meant the
        claim was never cross-checked at all. MEASURED before the widening:
        find_present_tense_completion_claim_task_ids returned set(), so this
        write was NOT blocked and add_memory ran.
        """
        mock_service = AsyncMock()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_DOTTED_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert isinstance(result, dict), f'Expected dict, got {type(result)}: {result!r}'
        assert result.get('error') == 'premature_completion_claim_write_blocked', (
            f"Expected error='premature_completion_claim_write_blocked' for a "
            f'completion claim whose ref is separated from its completion phrase '
            f'by a dotted doc citation, got: {result!r}'
        )
        assert result.get('blocked_task_ids') == [5252], (
            f'Expected blocked_task_ids=[5252], got: {result!r}'
        )
        mock_service.add_memory.assert_not_called()

    @pytest.mark.asyncio
    async def test_allows_completion_claim_for_done_task(self):
        """Same content + gated category + recon-stage agent but the named task
        is LIVE done (terminal) → gate does NOT fire; add_memory called once.
        (Acceptance case: a claim about an actually-complete task is allowed.)
        """
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'done'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire for a done (terminal) task; got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_allows_non_recon_agent(self):
        """Same content but agent_id='claude-interactive' (non-recon) → not
        blocked even though task 5252 is in-progress. The gate is scoped to
        recon-stage- agents only.
        """
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'claude-interactive',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire for a non-recon agent; got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_allows_none_category(self):
        """Same content + category=None (auto-classify) → not blocked. Bypassing
        category=None mirrors the 2628 live-status precedent.
        """
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': None,
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire when category=None (auto-classify path); got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_allows_non_gated_procedural_knowledge_category(self):
        """Same content + category=procedural_knowledge (non-gated, where a
        norm ABOUT completion phrasing legitimately lives) → not blocked.
        """
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'procedural_knowledge',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire for non-gated category=procedural_knowledge; got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_fails_open_when_task_interceptor_unconfigured(self):
        """Same content + gated category + recon-stage agent, but no
        task_interceptor is configured → the live status cannot be resolved, so
        the gate fails OPEN and the write proceeds (add_memory called once).
        """
        mock_service = _allowing_service()
        server = create_mcp_server(mock_service, known_projects=_KNOWN_PROJECTS)

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must fail open when task_interceptor is unconfigured; got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_fails_open_on_unknown_sentinel_status(self):
        """get_statuses maps a NULL/absent DB status to the literal 'unknown'
        sentinel (its documented contract). That is neither None nor a
        live/active status, so the gate must fail OPEN (write proceeds), NOT
        treat 'unknown' as a blocking non-terminal status. (task 2824 review.)
        """
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'unknown'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': _COMPLETION_CONTENT,
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f"Gate must fail open on the 'unknown' sentinel status; got: {result!r}"
        )
        mock_service.add_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_allows_a_merged_pull_request_number(self):
        """'PR #5252' names a pull request, so the in-progress task 5252 is not
        the subject of the 'Merged' and the write must not be blocked."""
        mock_service = _allowing_service()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_memory',
            {
                'content': 'Merged PR #5252 into main',
                'category': 'observations_and_summaries',
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not read PR #5252 as task 5252; got: {result!r}'
        )
        mock_service.add_memory.assert_called_once()


class TestAddEpisodePrematureCompletionGate:
    """Write-gate: recon-stage- agents must not write a present-tense completion
    claim about a task that is still LIVE/non-terminal via add_episode. Episodes
    carry no `category`, so the gate fires on recon-stage + content +
    status-check alone (mirroring the 2628 live-status add_episode arm).
    """

    @pytest.mark.asyncio
    async def test_rejects_completion_claim_for_in_progress_task(self):
        """Completion claim + recon-stage agent + the named task LIVE in-progress
        → rejected. Standard error dict, and add_episode must NOT be called.
        """
        mock_service = AsyncMock()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_episode',
            {
                'content': _COMPLETION_CONTENT,
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert isinstance(result, dict), f'Expected dict, got {type(result)}: {result!r}'
        assert result.get('error') == 'premature_completion_claim_write_blocked', (
            f"Expected error='premature_completion_claim_write_blocked', got: {result!r}"
        )
        assert result.get('error_type') == 'ReconPrematureCompletionClaimWriteRejected', (
            f"Expected error_type='ReconPrematureCompletionClaimWriteRejected', got: {result!r}"
        )
        assert result.get('content_excerpt') == _COMPLETION_CONTENT[:200], (
            f'Expected content_excerpt=content[:200], got: {result!r}'
        )
        assert result.get('hint'), f'Expected a non-empty hint, got: {result!r}'
        mock_service.add_episode.assert_not_called()

    @pytest.mark.asyncio
    async def test_allows_completion_claim_for_done_task(self):
        """Same content + recon-stage agent but the named task is LIVE done
        (terminal) → gate does NOT fire; add_episode called once.
        """
        mock_service = _allowing_episode_service()
        server = _server_with_statuses(mock_service, {'5252': 'done'})

        result = await server._tool_manager.call_tool(
            'add_episode',
            {
                'content': _COMPLETION_CONTENT,
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire for a done (terminal) task; got: {result!r}'
        )
        mock_service.add_episode.assert_called_once()

    @pytest.mark.asyncio
    async def test_allows_non_recon_agent(self):
        """Same content but agent_id='claude-interactive' (non-recon) → not
        blocked even though task 5252 is in-progress.
        """
        mock_service = _allowing_episode_service()
        server = _server_with_statuses(mock_service, {'5252': 'in-progress'})

        result = await server._tool_manager.call_tool(
            'add_episode',
            {
                'content': _COMPLETION_CONTENT,
                'agent_id': 'claude-interactive',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f'Gate must not fire for a non-recon agent; got: {result!r}'
        )
        mock_service.add_episode.assert_called_once()

    @pytest.mark.asyncio
    async def test_fails_open_on_unknown_sentinel_status(self):
        """get_statuses maps a NULL/absent DB status to the literal 'unknown'
        sentinel; the add_episode arm must fail OPEN on it (write proceeds), not
        treat 'unknown' as a blocking non-terminal status. (task 2824 review.)
        """
        mock_service = _allowing_episode_service()
        server = _server_with_statuses(mock_service, {'5252': 'unknown'})

        result = await server._tool_manager.call_tool(
            'add_episode',
            {
                'content': _COMPLETION_CONTENT,
                'agent_id': 'recon-stage-task_knowledge_sync',
                'project_id': _PROJECT_ID,
            },
        )

        assert result.get('error') != 'premature_completion_claim_write_blocked', (
            f"Gate must fail open on the 'unknown' sentinel status; got: {result!r}"
        )
        mock_service.add_episode.assert_called_once()
