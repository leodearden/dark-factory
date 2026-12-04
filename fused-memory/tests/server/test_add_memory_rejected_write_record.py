"""Every add_memory write a tool-body gate soft-blocks is recorded in the write journal.

Drives the real ``add_memory`` tool through ``create_mcp_server`` over an
AsyncMock memory service and a real ``WriteJournal`` on ``tmp_path``, then reads
the record back through ``WriteJournal.get_rejected_writes``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from fused_memory.server.tools import create_mcp_server
from fused_memory.services.write_journal import WriteJournal
from server.write_triage_harness import (
    TOPIC_MATCH_CONTENT,
    configure_pass_through_add_memory,
    configure_reject_guard_config,
    search_candidate,
    topic_cluster,
)

_PROJECT_ID = 'dark_factory'
_AGENT_ID = 'claude-interactive'
_SESSION_ID = 'session-4870'
_THRESHOLD = 0.92
_PAST = datetime.now(UTC) - timedelta(days=1)

_TOPIC_CONTENT = (
    f'{TOPIC_MATCH_CONTENT}. It fails because the plan-tools server was never '
    'registered for this session — ünïcödé and a second line follow.\n'
    'Second line pads the write past the 200-character excerpt the block quotes, '
    'so a recorder storing the excerpt instead of the content is caught.'
)
_DUPLICATE_CONTENT = (
    'Never run git stash in a dark-factory worktree: refs/stash is one ref in the '
    'shared .git dir, so every checkout pushes onto the same stack and the merge '
    'worker consumes it.\nPark WIP as a commit on a branch instead — ünïcödé.'
)
_CLEAN_CONTENT = 'Run the merge gate with a 300 s timeout when a commit stages Python.'


@pytest_asyncio.fixture
async def journal(tmp_path):
    j = WriteJournal(tmp_path / 'test_wj')
    await j.initialize()
    yield j
    await j.close()


def _guarded_service(*, search_hits: list, topic_clusters: list | None = None) -> AsyncMock:
    mock_service = AsyncMock()
    configure_reject_guard_config(
        mock_service,
        near_dup_guard_enabled=True,
        near_dup_threshold=_THRESHOLD,
        topic_clusters=topic_clusters,
    )
    mock_service.search.return_value = search_hits
    return mock_service


async def _add_memory(server, content: str, metadata: dict | None = None) -> dict:
    arguments = {
        'content': content,
        'category': 'procedural_knowledge',
        'agent_id': _AGENT_ID,
        'session_id': _SESSION_ID,
        'project_id': _PROJECT_ID,
    }
    if metadata is not None:
        arguments['metadata'] = metadata
    return await server._tool_manager.call_tool('add_memory', arguments)


def _assert_scope(row: dict, content: str) -> None:
    assert row['content'] == content
    assert row['category'] == 'procedural_knowledge'
    assert (row['project_id'], row['agent_id'], row['session_id']) == (
        _PROJECT_ID, _AGENT_ID, _SESSION_ID,
    )


@pytest.mark.asyncio
async def test_a_topic_cluster_block_is_recorded_whole(journal):
    assert len(_TOPIC_CONTENT) > 200
    unrecorded = await _add_memory(
        create_mcp_server(_guarded_service(search_hits=[], topic_clusters=[topic_cluster()])),
        _TOPIC_CONTENT,
        {'k': 'v'},
    )
    mock_service = _guarded_service(search_hits=[], topic_clusters=[topic_cluster()])

    result = await _add_memory(
        create_mcp_server(mock_service, write_journal=journal), _TOPIC_CONTENT, {'k': 'v'},
    )

    assert result == unrecorded
    assert result['error_type'] == 'ProceduralKnowledgeKnownTopicClusterWriteRejected'
    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['gate'] == 'topic_cluster'
    assert row['error_type'] == 'ProceduralKnowledgeKnownTopicClusterWriteRejected'
    _assert_scope(row, _TOPIC_CONTENT)
    assert row['metadata'] == {'k': 'v'}
    assert row['refusal'] == result
    assert row['refusal']['topic_id'] == 'test-topic'
    assert row['refusal']['matched_phrases']
    mock_service.add_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_near_duplicate_block_records_the_match_and_its_cosine(journal):
    assert len(_DUPLICATE_CONTENT) > 200
    matched = search_candidate(id_='m-dup', score=0.97)
    mock_service = _guarded_service(search_hits=[matched])

    result = await _add_memory(create_mcp_server(mock_service, write_journal=journal), _DUPLICATE_CONTENT)

    assert result['error_type'] == 'ProceduralKnowledgeNearDuplicateWriteRejected'
    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['gate'] == 'near_duplicate'
    assert row['error_type'] == 'ProceduralKnowledgeNearDuplicateWriteRejected'
    _assert_scope(row, _DUPLICATE_CONTENT)
    assert row['metadata'] is None
    assert row['matched_memory_id'] == 'm-dup'
    assert row['similarity'] == pytest.approx(0.97)
    assert row['similarity'] == pytest.approx(result['similarity'])
    assert row['refusal'] == result
    mock_service.add_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_write_no_gate_refuses_records_nothing(journal):
    mock_service = _guarded_service(
        search_hits=[search_candidate(id_='m-far', score=0.50)],
        topic_clusters=[topic_cluster()],
    )
    configure_pass_through_add_memory(mock_service)

    result = await _add_memory(create_mcp_server(mock_service, write_journal=journal), _CLEAN_CONTENT)

    assert 'error_type' not in result, result
    mock_service.add_memory.assert_awaited_once()
    assert await journal.get_rejected_writes(since=_PAST) == []


@pytest.mark.asyncio
async def test_without_a_journal_the_block_is_returned_unchanged():
    mock_service = _guarded_service(search_hits=[], topic_clusters=[topic_cluster()])

    result = await _add_memory(create_mcp_server(mock_service, write_journal=None), _TOPIC_CONTENT)

    assert result['error_type'] == 'ProceduralKnowledgeKnownTopicClusterWriteRejected'
    assert result['topic_id'] == 'test-topic'
    mock_service.add_memory.assert_not_awaited()
