"""The boundary markup guard's refusals of add_memory are recorded in the write journal."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _markup_guard_harness import _build_guarded_server, _payload
from fastmcp.exceptions import ToolError
from shared.mcp_markup_middleware import MarkupGuardMiddleware, RepairPolicy
from shared.toolcall_markup import CANONICAL_OPENER_PREFIX, INVOKE_CLOSER, closer_for

from fused_memory.server.boundary_guards import boundary_guard_chain
from fused_memory.server.main import _install_tool_dispatch_guards
from fused_memory.server.markup_residue_spool import MarkupResidueSpool
from fused_memory.server.rejected_write_recording import RecordingMarkupGuard
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.write_journal import WriteJournal

_PROJECT_ID = 'dark_factory'
_AGENT_ID = 'claude-task-4870'
_PAST = datetime.now(UTC) - timedelta(days=1)

# Specimens from tests/server/test_markup_tripwire_gate.py::_BOUNDARY_SPECIMENS,
# assembled from shared.toolcall_markup's constants so no raw sentinel is authored here.
_REPAIRABLE_CONTENT = 'a real memory sentence\n' + closer_for('content') + '\n' + INVOKE_CLOSER
_UNREPAIRABLE_CONTENT = 'a real memory sentence ' + INVOKE_CLOSER
_CLEAN_CONTENT = 'a perfectly ordinary memory about the merge lane'


def _parameter_opener(name: str) -> str:
    return CANONICAL_OPENER_PREFIX + '"' + name + '">'


_SWALLOWED_METADATA = '{"topic": "merge-lane"}'
_SWALLOWING_CONTENT = (
    'a real memory sentence\n'
    + closer_for('content') + '\n'
    + _parameter_opener('project_id') + _PROJECT_ID + closer_for('parameter') + '\n'
    + _parameter_opener('agent_id') + _AGENT_ID + closer_for('parameter') + '\n'
    + _parameter_opener('metadata') + _SWALLOWED_METADATA + closer_for('parameter') + '\n'
    + INVOKE_CLOSER
)


@pytest_asyncio.fixture
async def journal(tmp_path):
    j = WriteJournal(tmp_path / 'test_wj')
    await j.initialize()
    yield j
    await j.close()


def _add_memory_arguments(content: str, **extra) -> dict:
    return {
        'content': content,
        'category': 'observations_and_summaries',
        'project_id': _PROJECT_ID,
        'agent_id': _AGENT_ID,
        **extra,
    }


async def _refusal(server, tool: str, arguments: dict) -> dict:
    with pytest.raises(ToolError) as exc_info:
        await server._tool_manager.call_tool(tool, arguments)
    return _payload(exc_info)


@pytest.mark.asyncio
async def test_a_repairable_leak_is_recorded_with_the_raw_content(journal):
    unrecorded_server, _ = _build_guarded_server('add_memory', known_projects={})
    unrecorded = await _refusal(unrecorded_server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT))
    server, mock_service = _build_guarded_server(
        'add_memory', known_projects={}, rejected_write_journal=journal,
    )

    payload = await _refusal(server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT))

    assert payload['error_type'] == 'mcp_markup_detected'
    assert payload == unrecorded
    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['gate'] == 'mcp_markup'
    assert row['error_type'] == 'mcp_markup_detected'
    assert row['content'] == _REPAIRABLE_CONTENT
    assert row['category'] == 'observations_and_summaries'
    assert (row['project_id'], row['agent_id']) == (_PROJECT_ID, _AGENT_ID)
    assert row['refusal'] == payload
    mock_service.add_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failing_recorder_leaves_the_refusal_intact(journal, monkeypatch):
    monkeypatch.setattr(journal, 'log_rejected_write', AsyncMock(side_effect=RuntimeError('journal down')))
    server, mock_service = _build_guarded_server(
        'add_memory', known_projects={}, rejected_write_journal=journal,
    )

    payload = await _refusal(server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT))

    assert payload['error_type'] == 'mcp_markup_detected'
    mock_service.add_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_attribution_the_leak_swallowed_is_taken_from_the_repaired_call(journal):
    server, mock_service = _build_guarded_server(
        'add_memory', known_projects={}, rejected_write_journal=journal,
    )

    payload = await _refusal(server, 'add_memory', {
        'content': _SWALLOWING_CONTENT, 'category': 'observations_and_summaries',
    })

    assert payload['error_type'] == 'mcp_markup_detected'
    assert payload['recovered_params'] == ['agent_id', 'metadata', 'project_id']
    [row] = await journal.get_rejected_writes(since=_PAST)
    assert (row['project_id'], row['agent_id']) == (_PROJECT_ID, _AGENT_ID)
    assert row['metadata'] == {'topic': 'merge-lane'}
    assert row['category'] == 'observations_and_summaries'
    assert row['session_id'] is None
    assert row['content'] == _SWALLOWING_CONTENT
    assert row['refusal'] == payload
    mock_service.add_memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_project_id_is_recorded_canonical_like_the_tool_body_gates(journal):
    server, _ = _build_guarded_server('add_memory', known_projects={}, rejected_write_journal=journal)

    await _refusal(server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT, project_id='Dark-Factory'))

    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['project_id'] == _PROJECT_ID


@pytest.mark.asyncio
async def test_a_path_shaped_project_id_is_recorded_as_sent(journal):
    server, _ = _build_guarded_server('add_memory', known_projects={}, rejected_write_journal=journal)

    await _refusal(server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT, project_id='-home-leo-src-x'))

    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['project_id'] == '-home-leo-src-x'


@pytest.mark.asyncio
async def test_an_unrepairable_leak_is_recorded(journal):
    server, _ = _build_guarded_server('add_memory', known_projects={}, rejected_write_journal=journal)

    payload = await _refusal(server, 'add_memory', _add_memory_arguments(_UNREPAIRABLE_CONTENT))

    assert payload['error_type'] == 'mcp_markup_unrepairable'
    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['error_type'] == 'mcp_markup_unrepairable'
    assert row['content'] == _UNREPAIRABLE_CONTENT


@pytest.mark.asyncio
async def test_a_leak_on_another_tool_records_nothing(journal):
    server, mock_service = _build_guarded_server(
        'add_episode', known_projects={}, rejected_write_journal=journal,
    )

    await _refusal(server, 'add_episode', {
        'content': _UNREPAIRABLE_CONTENT, 'project_id': _PROJECT_ID, 'agent_id': _AGENT_ID,
    })

    mock_service.add_episode.assert_not_awaited()
    assert await journal.get_rejected_writes(since=_PAST) == []


@pytest.mark.asyncio
async def test_a_clean_write_reaches_the_service_and_records_nothing(journal):
    server, mock_service = _build_guarded_server(
        'add_memory', known_projects={}, rejected_write_journal=journal,
    )

    await server._tool_manager.call_tool('add_memory', _add_memory_arguments(_CLEAN_CONTENT))

    mock_service.add_memory.assert_awaited_once()
    assert await journal.get_rejected_writes(since=_PAST) == []


@pytest.mark.asyncio
async def test_an_inner_members_refusal_records_nothing(journal):
    server, mock_service = _build_guarded_server(
        'add_memory', known_projects={}, rejected_write_journal=journal,
    )

    await _refusal(server, 'add_memory', _add_memory_arguments(_CLEAN_CONTENT, undeclared_argument='x'))

    mock_service.add_memory.assert_not_awaited()
    assert await journal.get_rejected_writes(since=_PAST) == []


def test_without_a_journal_the_chain_starts_with_the_plain_markup_guard():
    [markup_member, *_] = boundary_guard_chain(known_projects={}, prefix_resolver=None)

    assert type(markup_member) is MarkupGuardMiddleware


def test_with_a_journal_the_markup_guard_is_wrapped_by_the_recorder(journal):
    [markup_member, *_] = boundary_guard_chain(
        known_projects={}, prefix_resolver=None, rejected_write_journal=journal,
    )

    assert isinstance(markup_member, RecordingMarkupGuard)
    assert isinstance(markup_member.guard, MarkupGuardMiddleware)
    assert markup_member.guard.policy is RepairPolicy.REJECT_WITH_REPAIR


@pytest.mark.asyncio
async def test_the_production_dispatch_guards_record_a_markup_refusal(journal, tmp_path):
    mock_service = AsyncMock()
    mock_service.add_memory.return_value = MagicMock()
    server = create_mcp_server(mock_service)
    _install_tool_dispatch_guards(
        server,
        known_projects={},
        prefix_resolver=None,
        residue_spool=MarkupResidueSpool(tmp_path / 'spool'),
        write_journal=journal,
    )

    payload = await _refusal(server, 'add_memory', _add_memory_arguments(_REPAIRABLE_CONTENT))

    [row] = await journal.get_rejected_writes(since=_PAST)
    assert row['gate'] == 'mcp_markup'
    assert row['content'] == _REPAIRABLE_CONTENT
    assert row['refusal'] == payload
    mock_service.add_memory.assert_not_awaited()
