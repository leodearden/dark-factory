"""Tests for MCP task-tool behavior (update_task, set_task_status, etc.)."""

import asyncio
import contextlib
import json
import logging
import subprocess
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import yaml
from reconciliation.harness_fixtures import open_harness
from shared.filing_origin import FILED_FROM_PROJECT_KEY
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware.cross_project_provenance import cross_project_line
from fused_memory.middleware.task_text_write_guard import text_fp_of
from fused_memory.reconciliation.active_runs import ActiveRunRegistry
from fused_memory.server.tools import create_mcp_server

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

_TOOLS_LOGGER = 'fused_memory.server.tools'


@pytest.fixture(autouse=True)
def passthrough_main_checkout(monkeypatch):
    """Stub resolve_main_checkout to pass its argument through unchanged.

    These tests use synthetic project_root values like ``/project`` that
    aren't real git working trees; the real resolver would reject them.
    End-to-end resolver behavior is exercised in
    test_main_checkout_resolver.py and test_canonical_tasks_json.py.
    """
    monkeypatch.setattr(
        'fused_memory.server.tools.resolve_main_checkout', lambda p: str(p),
    )


@pytest.fixture
def task_interceptor():
    ti = AsyncMock()
    ti.update_task = AsyncMock(return_value={'success': True})
    # The other three mutating tools return a dict too, so call_tool can
    # serialize their result (task 2712 forwarding tests rely on these).
    ti.set_task_status = AsyncMock(return_value={'success': True})
    ti.add_dependency = AsyncMock(return_value={'success': True})
    ti.remove_dependency = AsyncMock(return_value={'success': True})
    return ti


@pytest.fixture
def mcp_server_with_tasks(task_interceptor):
    """MCP server with a mocked task interceptor."""
    mock_service = AsyncMock()
    return create_mcp_server(mock_service, task_interceptor=task_interceptor)


@pytest_asyncio.fixture
async def real_task_stack(tmp_path):
    """Live SqliteTaskBackend + TaskInterceptor + MCP server stack.

    The status/done_provenance write-authority floor lives in
    ``SqliteTaskBackend.update_task`` (task C1); the mocked
    ``task_interceptor`` fixture above can't exercise it, so BT-C1
    rejection tests need a real backend + interceptor + create_mcp_server
    stack instead. No git repo or created task is needed — the floor
    raises before the row SELECT.

    Also wires a real ``TicketStore`` (mirrors test_task_interceptor.py's
    ``ticket_store=`` fixtures) so ``submit_task`` works against this stack —
    the interceptor's ``submit_task`` returns a ``ConfigError`` before even
    checking ``planning_mode`` when ``ticket_store`` is ``None``. None of the
    existing BT-C1 (``update_task``-only) tests touch ``submit_task``, so
    this is purely additive for them.
    """
    from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
    from fused_memory.config.schema import TaskmasterConfig
    from fused_memory.middleware.task_interceptor import TaskInterceptor
    from fused_memory.middleware.ticket_store import TicketStore
    from fused_memory.reconciliation.event_buffer import EventBuffer

    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    event_buffer = EventBuffer(db_path=tmp_path / 'real_stack_eb.db', buffer_size_threshold=100)
    await event_buffer.initialize()
    ticket_store = TicketStore(tmp_path / 'real_stack_tickets.db')
    await ticket_store.initialize()
    interceptor = TaskInterceptor(backend, None, event_buffer, ticket_store=ticket_store)
    server = create_mcp_server(AsyncMock(), task_interceptor=interceptor)
    try:
        yield server, interceptor
    finally:
        await ticket_store.close()
        for _wt in list(interceptor._worker_tasks.values()):
            if not _wt.done():
                _wt.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await _wt
        await event_buffer.close()
        await backend.close()


# ------------------------------------------------------------------
# update_task metadata coercion
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_metadata_dict_coerced_to_json_string(
    mcp_server_with_tasks, task_interceptor,
):
    """When metadata is passed as a dict (as MCP callers naturally do),
    the tool should JSON-serialize it before forwarding to the interceptor."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project', 'metadata': {'key': 'value'}},
    )
    task_interceptor.update_task.assert_called_once()
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['metadata'] == '{"key": "value"}'


@pytest.mark.asyncio
async def test_update_task_metadata_string_passed_through(
    mcp_server_with_tasks, task_interceptor,
):
    """When metadata is already a JSON string, it should pass through unchanged."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project', 'metadata': '{"key": "value"}'},
    )
    task_interceptor.update_task.assert_called_once()
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['metadata'] == '{"key": "value"}'


@pytest.mark.asyncio
async def test_update_task_metadata_none_passed_through(
    mcp_server_with_tasks, task_interceptor,
):
    """When metadata is None/omitted, it should pass through as None."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project'},
    )
    task_interceptor.update_task.assert_called_once()
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['metadata'] is None


# ------------------------------------------------------------------
# update_task parameter forwarding (prompt, append, tag)
# ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'tool_args, expected_overrides',
    [
        pytest.param(
            {'id': '1', 'project_root': '/project', 'prompt': 'Update the description'},
            {'prompt': 'Update the description', 'append': None, 'metadata_mode': None, 'tag': None},
            id='prompt-forwarded',
        ),
        pytest.param(
            {'id': '1', 'project_root': '/project', 'prompt': 'Extra info', 'append': True},
            {'prompt': 'Extra info', 'append': True, 'metadata_mode': None, 'tag': None},
            id='append-true',
        ),
        pytest.param(
            {'id': '1', 'project_root': '/project', 'tag': 'v2'},
            {'prompt': None, 'append': None, 'metadata_mode': None, 'tag': 'v2'},
            id='tag-forwarded',
        ),
        pytest.param(
            {'id': '1', 'project_root': '/project'},
            {'prompt': None, 'append': None, 'metadata_mode': None, 'tag': None},
            id='tag-none',
        ),
    ],
)
async def test_update_task_param_forwarding(
    tool_args, expected_overrides, mcp_server_with_tasks, task_interceptor,
):
    """update_task forwards all parameters to the interceptor with exact kwargs."""
    result = await mcp_server_with_tasks._tool_manager.call_tool('update_task', tool_args)
    assert result == {'success': True}
    base_kwargs = {
        'task_id': '1',
        'project_root': '/project',
        'metadata': None,
        'title': None,
        'description': None,
        'details': None,
        'priority': None,
        'status': None,
        'dependencies': None,
        'agent_id': None,
        'client_op_id': None,
        'expected_text_fp': None,
    }
    expected_kwargs = {**base_kwargs, **expected_overrides}
    task_interceptor.update_task.assert_called_once_with(**expected_kwargs)


# ------------------------------------------------------------------
# update_task metadata_mode wire-forwarding (step-7 RED / step-8 GREEN)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_metadata_mode_replace_forwarded(
    mcp_server_with_tasks, task_interceptor,
):
    """metadata_mode='replace' is forwarded raw to the interceptor."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project', 'metadata_mode': 'replace'},
    )
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['metadata_mode'] == 'replace', (
        f"Expected metadata_mode='replace'; got {kwargs.get('metadata_mode')!r}"
    )
    assert kwargs['append'] is None, (
        f"Expected append=None (unresolved); got {kwargs.get('append')!r}"
    )


@pytest.mark.asyncio
async def test_update_task_append_true_forwarded_raw(
    mcp_server_with_tasks, task_interceptor,
):
    """append=True is forwarded raw (unresolved) alongside metadata_mode=None."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project', 'append': True},
    )
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['append'] is True, (
        f"Expected append=True; got {kwargs.get('append')!r}"
    )
    assert kwargs['metadata_mode'] is None, (
        f"Expected metadata_mode=None; got {kwargs.get('metadata_mode')!r}"
    )


@pytest.mark.asyncio
async def test_update_task_no_arg_default_forwards_none_none(
    mcp_server_with_tasks, task_interceptor,
):
    """No-arg default: both append=None and metadata_mode=None forwarded (backend resolves)."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project'},
    )
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['append'] is None, (
        f"Expected append=None; got {kwargs.get('append')!r}"
    )
    assert kwargs['metadata_mode'] is None, (
        f"Expected metadata_mode=None; got {kwargs.get('metadata_mode')!r}"
    )


# ------------------------------------------------------------------
# update_task dotted-ID forwarding (post-SQLite-cutover regression lock)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_forwards_dotted_subtask_id_to_interceptor(
    mcp_server_with_tasks, task_interceptor,
):
    """Dotted subtask IDs pass through the MCP boundary to the interceptor unchanged.

    Locks the post-SQLite-cutover contract: the stale Node Taskmaster MCP
    wrapper used to reject dotted IDs with "taskId must be a positive integer".
    That wrapper was removed in the SQLite cutover. This test ensures that a
    future defence-in-depth integer-validation guard (analogous to
    _reject_if_ticket_id) cannot silently re-introduce the same rejection.
    """
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '2696.1',
            'project_root': '/project',
            'metadata': {'memory_hints': {'entities': ['X']}},
        },
    )
    # (a) No ValidationError or numeric-id rejection.
    assert isinstance(result, dict)
    assert result.get('error_type') != 'ValidationError'
    assert result == {'success': True}

    # (b) The interceptor was called once with the dotted id unchanged.
    task_interceptor.update_task.assert_called_once()
    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['task_id'] == '2696.1'

    # (c) Dict metadata is JSON-serialized before forwarding (standard coercion).
    # Use json.loads for the comparison so key-order / spacing differences don't
    # cause spurious failures (exact serialization form is covered by the dedicated
    # test_update_task_metadata_dict_coerced_to_json_string test).
    assert json.loads(kwargs['metadata']) == {'memory_hints': {'entities': ['X']}}


# ------------------------------------------------------------------
# update_task error handling
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_interceptor_error_returns_error_dict(
    mcp_server_with_tasks, task_interceptor,
):
    """When the interceptor raises an Exception, the tool returns {'error': str(e)}."""
    task_interceptor.update_task.side_effect = RuntimeError('backend unavailable')
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'backend unavailable' in result['error']
    assert result['error_type'] == RuntimeError.__name__


@pytest.mark.asyncio
async def test_update_task_relative_path_returns_validation_error(
    mcp_server_with_tasks,
):
    """When project_root is a relative path, update_task returns a ValidationError dict."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': 'relative/path'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert result['error_type'] == 'ValidationError'


# ------------------------------------------------------------------
# update_task rejects metadata.done_provenance (2026-04-27 hardening)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_done_provenance_rejection_byte_identical_across_surfaces(
    real_task_stack, tmp_path,
):
    """BT-C1: the tools.py surface and the interceptor surface return the
    byte-identical canonical done_provenance rejection dict.

    Today they diverge: tools.py's ``_reject_done_provenance_in_metadata``
    returns ``{'error_type': 'ValidationError', ...}`` while the interceptor
    returns the canonical ``{'success': False, 'error':
    'done_provenance_via_update_task', ...}`` shape. Drives both surfaces
    against a live SqliteTaskBackend + TaskInterceptor stack so the C1
    backend floor actually fires. No git repo / created task needed — the
    floor raises before the row SELECT.
    """
    from fused_memory.backends.task_backend_errors import done_provenance_via_update_task_error

    server, interceptor = real_task_stack
    payload = {'done_provenance': {'kind': 'merged', 'commit': 'abc'}}

    dict_tools = await server._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': str(tmp_path), 'metadata': payload},
    )
    dict_interceptor = await interceptor.update_task(
        '1', str(tmp_path), metadata=json.dumps(payload),
    )

    expected = done_provenance_via_update_task_error('1')
    assert dict_tools == expected, f'tools.py surface diverged from canonical shape: {dict_tools}'
    assert dict_interceptor == expected, (
        f'interceptor surface diverged from canonical shape: {dict_interceptor}'
    )
    assert dict_tools == dict_interceptor


@pytest.mark.asyncio
async def test_update_task_rejects_metadata_done_provenance_dict(
    real_task_stack, tmp_path,
):
    """A dict-shaped metadata carrying done_provenance is rejected with the
    canonical done_provenance_via_update_task shape (BT-C1)."""
    from fused_memory.backends.task_backend_errors import done_provenance_via_update_task_error

    server, _interceptor = real_task_stack
    result = await server._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': str(tmp_path),
            'metadata': {'done_provenance': {'kind': 'merged', 'commit': 'abc'}},
        },
    )
    assert result == done_provenance_via_update_task_error('1')


@pytest.mark.asyncio
async def test_update_task_rejects_metadata_done_provenance_json_string(
    real_task_stack, tmp_path,
):
    """A JSON-string metadata carrying done_provenance is also rejected (BT-C1)."""
    from fused_memory.backends.task_backend_errors import done_provenance_via_update_task_error

    server, _interceptor = real_task_stack
    result = await server._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': str(tmp_path),
            'metadata': '{"done_provenance": {"kind": "merged", "commit": "abc"}}',
        },
    )
    assert result == done_provenance_via_update_task_error('1')


@pytest.mark.asyncio
async def test_update_task_replace_retires_a_key_on_a_done_task_across_surfaces(
    real_task_stack, tmp_path,
):
    """Through the MCP tool, a whole-blob replace on a done task that carries
    the stamped done_provenance verbatim is accepted and retires the omitted
    key; dropping done_provenance is refused with the same canonical dict the
    interceptor returns. Metadata is sent as a dict, so the tool's own
    json.dumps coercion is on the path."""
    from _fm_git_repos import _init_git_repo

    from fused_memory.backends.task_backend_errors import done_provenance_via_update_task_error
    from fused_memory.middleware.task_interceptor import interceptor_write_succeeded

    server, interceptor = real_task_stack
    repo = tmp_path / 'repo'
    repo.mkdir()
    sha = _init_git_repo(repo)
    root = str(repo)
    await interceptor.taskmaster.add_task(
        project_root=root, title='T',
        metadata=json.dumps({'files': ['x.py'], 'stale_key': 1}),
    )
    done = await interceptor.set_task_status(
        '1', 'done', root, done_provenance={'kind': 'merged', 'commit': sha},
    )
    assert 'error' not in done, done
    stamped = (await interceptor.get_task('1', root))['metadata']

    without_done_provenance = {
        key: value for key, value in stamped.items()
        if key not in ('stale_key', 'done_provenance')
    }
    refused_tools = await server._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': root,
            'metadata': without_done_provenance, 'metadata_mode': 'replace',
        },
    )
    refused_interceptor = await interceptor.update_task(
        '1', root,
        metadata=json.dumps(without_done_provenance), metadata_mode='replace',
    )
    assert refused_tools == done_provenance_via_update_task_error('1')
    assert refused_tools == refused_interceptor

    passthrough = {key: value for key, value in stamped.items() if key != 'stale_key'}
    accepted = await server._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': root,
            'metadata': passthrough, 'metadata_mode': 'replace',
        },
    )
    assert interceptor_write_succeeded(accepted), accepted

    task = await interceptor.get_task('1', root)
    assert task['status'] == 'done'
    assert 'stale_key' not in task['metadata']
    assert task['metadata']['done_provenance'] == stamped['done_provenance']
    assert task['metadata']['files'] == ['x.py']


async def _seed_task_with_done_provenance(interceptor, root: str) -> dict:
    """Add task 1 carrying a done_provenance and return its stored metadata."""
    await interceptor.taskmaster.add_task(
        project_root=root, title='T',
        metadata=json.dumps({
            'done_provenance': {'kind': 'merged', 'commit': 'a' * 40},
            'files': ['x.py'],
        }),
    )
    return (await interceptor.get_task('1', root))['metadata']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('payload', 'received'),
    [('not json{', 'invalid_json'), ('"bare"', 'string'), ('7', 'number')],
)
async def test_update_task_non_object_metadata_rejection_byte_identical_across_surfaces(
    real_task_stack, tmp_path, payload, received,
):
    """A metadata payload that is not a JSON object is refused with the same
    canonical dict through the MCP tool and the interceptor, and the stored
    blob, done_provenance included, is left untouched (task 6130).

    The payloads are ones FastMCP's argument pre-parse hands to the tool body
    as strings; '[]' and 'null' are decoded before the tool runs and are
    pinned separately below."""
    from fused_memory.backends.task_backend_errors import metadata_not_an_object_error
    from fused_memory.middleware.task_interceptor import interceptor_write_succeeded

    server, interceptor = real_task_stack
    root = str(tmp_path)
    before = await _seed_task_with_done_provenance(interceptor, root)

    dict_tools = await server._tool_manager.call_tool(
        'update_task', {'id': '1', 'project_root': root, 'metadata': payload},
    )
    dict_interceptor = await interceptor.update_task(
        '1', root, metadata=payload, metadata_mode='replace',
    )

    expected = metadata_not_an_object_error('1', received)
    assert dict_tools == expected, f'tools.py surface diverged from canonical shape: {dict_tools}'
    assert dict_interceptor == expected, (
        f'interceptor surface diverged from canonical shape: {dict_interceptor}'
    )
    assert interceptor_write_succeeded(dict_tools) is False
    assert interceptor_write_succeeded(dict_interceptor) is False
    assert (await interceptor.get_task('1', root))['metadata'] == before


@pytest.mark.asyncio
@pytest.mark.parametrize('payload', ['[]', '["a"]'])
async def test_update_task_array_metadata_fails_mcp_argument_validation(
    real_task_stack, tmp_path, payload,
):
    """'[]' is the payload that wiped done_provenance in the original bug
    (task 6130). Through the MCP tool, FastMCP's argument pre-parse decodes it
    to a list, which fails argument validation before the tool body runs, and
    the stored blob, done_provenance included, is left untouched."""
    from mcp.server.fastmcp.exceptions import ToolError

    server, interceptor = real_task_stack
    root = str(tmp_path)
    before = await _seed_task_with_done_provenance(interceptor, root)

    with pytest.raises(ToolError, match=r'validation errors? for update_taskArguments\nmetadata\.'):
        await server._tool_manager.call_tool(
            'update_task', {'id': '1', 'project_root': root, 'metadata': payload},
        )
    assert (await interceptor.get_task('1', root))['metadata'] == before


@pytest.mark.asyncio
async def test_update_task_null_metadata_reads_as_omitted_at_mcp_surface(
    real_task_stack, tmp_path,
):
    """Through the MCP tool, a 'null' metadata payload is decoded to an
    omitted metadata argument (task 6130): the call writes no metadata, so the
    stored blob, done_provenance included, is left untouched. With no other
    field it is a fieldless call, which task 4867 refuses instead of
    reporting a success that wrote nothing."""
    server, interceptor = real_task_stack
    root = str(tmp_path)
    before = await _seed_task_with_done_provenance(interceptor, root)

    result = await server._tool_manager.call_tool(
        'update_task', {'id': '1', 'project_root': root, 'metadata': 'null'},
    )
    assert result['error_type'] == 'NoFieldsToUpdateError', result
    assert (await interceptor.get_task('1', root))['metadata'] == before


@pytest.mark.asyncio
async def test_update_task_allows_unrelated_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """Other metadata keys still pass through; the gate only blocks done_provenance
    and directory-charter violations."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': '/project',
            'metadata': {'files': ['orchestrator/src/foo.py'], 'priority': 'high'},
        },
    )
    assert result == {'success': True}
    task_interceptor.update_task.assert_called_once()


# ------------------------------------------------------------------
# update_task metadata discard WARN (task 2166 step-11)
#
# _reject_done_provenance_in_metadata's inline str->dict json.loads branch
# must delegate its malformed-input policy to
# shared.task_metadata.parse_metadata(direction='read') and emit a
# task_metadata.schema_warning WARNING on a genuine whole-metadata discard
# (unparseable JSON / non-object) instead of silently returning None — I4.
# The done_provenance rejection/pass-through behavior itself is unchanged.
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_json_string_with_done_provenance_still_rejected(
    real_task_stack, tmp_path, caplog,
):
    """A parseable JSON-string metadata carrying done_provenance is still
    rejected with the canonical shape, with no spurious discard warning."""
    from fused_memory.backends.task_backend_errors import done_provenance_via_update_task_error

    server, _interceptor = real_task_stack
    with caplog.at_level(logging.WARNING, logger=_TOOLS_LOGGER):
        result = await server._tool_manager.call_tool(
            'update_task',
            {
                'id': '1', 'project_root': str(tmp_path),
                'metadata': '{"done_provenance": {"kind": "merged", "commit": "abc"}}',
            },
        )
    assert result == done_provenance_via_update_task_error('1')
    warns = [
        r for r in caplog.records
        if r.name == _TOOLS_LOGGER and r.levelno >= logging.WARNING
    ]
    assert not warns, (
        f'a parseable metadata string must not emit a discard WARNING; got '
        f'{[r.message for r in warns]!r}'
    )


@pytest.mark.asyncio
async def test_update_task_json_string_without_done_provenance_not_rejected(
    mcp_server_with_tasks, task_interceptor, caplog,
):
    """A parseable JSON-string metadata without done_provenance is forwarded,
    with no spurious discard warning."""
    with caplog.at_level(logging.WARNING, logger=_TOOLS_LOGGER):
        result = await mcp_server_with_tasks._tool_manager.call_tool(
            'update_task',
            {
                'id': '1', 'project_root': '/project',
                'metadata': '{"priority": "high"}',
            },
        )
    assert result == {'success': True}
    task_interceptor.update_task.assert_called_once()
    warns = [
        r for r in caplog.records
        if r.name == _TOOLS_LOGGER and r.levelno >= logging.WARNING
    ]
    assert not warns, (
        f'a parseable metadata string must not emit a discard WARNING; got '
        f'{[r.message for r in warns]!r}'
    )


# ------------------------------------------------------------------
# update_task lock-charter guard (Change #2)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_task_rejects_directory_in_files_dict_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """update_task rejects metadata.files containing a directory entry (dict form).

    Mirrors the submit_task guard: a directory path must not be written to
    metadata.files via update_task either.
    """
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': '/project',
            'metadata': {'files': ['orchestrator/']},
        },
    )
    assert result.get('error_type') == 'LockCharterViolation', (
        f'Expected LockCharterViolation, got: {result}'
    )
    assert 'orchestrator/' in result.get('directory_paths', []), (
        f'Expected orchestrator/ in directory_paths; got {result}'
    )
    task_interceptor.update_task.assert_not_called()


@pytest.mark.asyncio
async def test_update_task_rejects_directory_in_files_merge_mode_files_only(
    mcp_server_with_tasks, task_interceptor,
):
    """update_task (metadata_mode='merge', files-only payload) rejects directory entries.

    Covers the REQUIRED merge-mode case where a caller supplies only
    {'files': [...]} — this is the scheduler's writeback shape.
    """
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': '/project',
            'metadata': {'files': ['src']},
            'metadata_mode': 'merge',
        },
    )
    assert result.get('error_type') == 'LockCharterViolation', (
        f'Expected LockCharterViolation, got: {result}'
    )
    task_interceptor.update_task.assert_not_called()


@pytest.mark.asyncio
async def test_update_task_accepts_file_level_files(
    mcp_server_with_tasks, task_interceptor,
):
    """update_task forwards when metadata.files contains only file-level paths."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': '/project',
            'metadata': {'files': ['pkg/mod/foo.py']},
        },
    )
    assert result == {'success': True}, f'Expected forwarded success; got {result}'
    task_interceptor.update_task.assert_called_once()


@pytest.mark.asyncio
async def test_update_task_accepts_empty_files_list(
    mcp_server_with_tasks, task_interceptor,
):
    """update_task forwards when metadata.files is [] (defer-to-architect value)."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1', 'project_root': '/project',
            'metadata': {'files': []},
        },
    )
    assert result == {'success': True}, f'Expected forwarded success; got {result}'
    task_interceptor.update_task.assert_called_once()


# ------------------------------------------------------------------
# update_task rejects status= kwarg (2026-05-08 hardening)
# ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('bad_status', ['done', 'pending', 'cancelled', 'in-progress', 'blocked'])
async def test_update_task_rejects_status_kwarg(
    real_task_stack, tmp_path, bad_status,
):
    """update_task with status= is rejected — agents must use set_task_status.

    Closes the bypass route used to mark reify tasks done without going through
    the terminal-exit, phantom-done, and done-provenance gates. The
    enforcement point is the SqliteTaskBackend write-authority floor (task
    C1), surfaced through the interceptor as the canonical
    status_via_update_task rejection dict (task C2) — drive through the real
    stack rather than asserting on a mocked interceptor.
    """
    from fused_memory.backends.task_backend_errors import status_via_update_task_error

    server, _interceptor = real_task_stack
    result = await server._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': str(tmp_path), 'status': bad_status},
    )
    assert result == status_via_update_task_error('1', bad_status)


@pytest.mark.asyncio
async def test_update_task_status_none_still_allowed(
    mcp_server_with_tasks, task_interceptor,
):
    """status=None (the default) is the metadata-only path and must still work."""
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project', 'status': None},
    )
    task_interceptor.update_task.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'ignored_arguments',
    [{}, {'append': True}, {'metadata_mode': 'merge'}, {'tag': 'master'}],
    ids=['bare', 'append-only', 'metadata_mode-only', 'tag-only'],
)
async def test_update_task_with_no_mutating_field_returns_typed_error(
    real_task_stack, tmp_path, ignored_arguments,
):
    """Task 4867: a fieldless update_task reports failure, never ``updated``.

    esc-3147-7 and esc-3671-7 came from a misnamed ``metadata`` argument being
    dropped, so the call wrote nothing and still reported success. The
    refusal reaches callers as the same ``error_type`` dict every other raw
    backend refusal uses, through the real tool, interceptor and backend. No
    task is created: the refusal is a floor that precedes the row lookup.
    """
    server, _interceptor = real_task_stack

    result = await server._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': str(tmp_path), **ignored_arguments},
    )

    assert result['error_type'] == 'NoFieldsToUpdateError', result
    assert result['error'].startswith('TASKMASTER_TOOL_ERROR: '), result
    assert 'metadata' in result['error'], result
    assert 'updated' not in result, result


# ------------------------------------------------------------------
# Defensive tool registration (always registered, even without Taskmaster)
# ------------------------------------------------------------------


def test_task_tools_registered_without_interceptor():
    """Task tools are registered even when no task_interceptor is provided."""
    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)  # No task_interceptor
    tool_names = [t.name for t in server._tool_manager.list_tools()]
    for name in ['get_tasks', 'get_task', 'set_task_status',
                 'update_task', 'remove_task', 'add_dependency',
                 'remove_dependency']:
        assert name in tool_names, f'{name} should be registered'
    for name in ['expand_task', 'parse_prd']:
        assert name not in tool_names, (
            f'{name} was retired with the Taskmaster cutover'
        )


def test_add_task_mcp_tool_not_registered():
    """The deprecated add_task MCP tool binding must not exist after facade removal."""
    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)
    tool_names = [t.name for t in server._tool_manager.list_tools()]
    assert 'add_task' not in tool_names, 'add_task MCP tool must be removed'


def test_add_subtask_mcp_tool_not_registered():
    """add_subtask MCP tool must not be registered after DF-D (task 1543).

    RED assertion: fails while add_subtask is still in server/tools.py,
    passes once step-4 removes it.
    """
    from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
    from fused_memory.middleware.task_interceptor import TaskInterceptor

    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)
    tool_names = [t.name for t in server._tool_manager.list_tools()]
    assert 'add_subtask' not in tool_names, (
        "'add_subtask' is still registered as an MCP tool; "
        'DF-D (task 1543) step-4 must delete it from server/tools.py.'
    )
    assert not hasattr(SqliteTaskBackend, 'add_subtask'), (
        'SqliteTaskBackend.add_subtask still exists; step-4 must delete it.'
    )
    assert not hasattr(TaskInterceptor, 'add_subtask'), (
        'TaskInterceptor.add_subtask still exists; step-4 must delete it.'
    )


def test_add_subtask_result_not_importable():
    """AddSubtaskResult must not be importable after DF-D (task 1543).

    RED assertion: fails while AddSubtaskResult is still defined in
    task_backend_types.py, passes once step-4 removes it.
    """
    import importlib

    # If already in sys.modules (cached), reload to re-check the symbol.
    module_name = 'fused_memory.backends.task_backend_types'
    mod = importlib.import_module(module_name)
    assert not hasattr(mod, 'AddSubtaskResult'), (
        'AddSubtaskResult is still exported from fused_memory.backends.task_backend_types; '
        'DF-D step-4 must delete it.'
    )


@pytest.mark.asyncio
async def test_task_tool_error_without_taskmaster():
    """Calling a task tool with no-taskmaster interceptor returns structured error."""
    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)  # No task_interceptor → fallback
    result = await server._tool_manager.call_tool(
        'get_tasks', {'project_root': '/project'},
    )
    assert 'error' in result
    assert 'not configured' in result['error'].lower()


# ------------------------------------------------------------------
# set_task_status input validation
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_task_status_rejects_invalid_status(mcp_server_with_tasks):
    """set_task_status with an invalid status returns an error dict."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'bogus'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'bogus' in result['error'] or 'invalid' in result['error'].lower()
    # Should mention valid statuses
    assert 'done' in result['error'] or 'pending' in result['error']


@pytest.mark.asyncio
async def test_set_task_status_valid_status_passes_through(
    mcp_server_with_tasks, task_interceptor,
):
    """set_task_status with a valid status passes through to the interceptor."""
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'done'},
    )
    task_interceptor.set_task_status.assert_called_once()
    assert 'error' not in result


@pytest.mark.asyncio
async def test_set_task_status_accepts_merge_deferred(
    mcp_server_with_tasks, task_interceptor,
):
    """set_task_status with 'merge-deferred' passes validation and forwards to the interceptor.

    merge-deferred is the non-terminal holding state for atomic-train members
    (PRD orchestrator-atomic-train-merge §9.2, task 1519).
    """
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'merge-deferred'},
    )
    assert 'error' not in result, (
        f"Expected no error for 'merge-deferred', got: {result.get('error')}"
    )
    task_interceptor.set_task_status.assert_called_once_with(
        task_id='1',
        status='merge-deferred',
        project_root='/project',
        tag=None,
        done_provenance=None,
        reopen_reason=None,
        agent_id=None,
        client_op_id=None,
        deferral=None,
        expected_stamped_at=None,
        restamp_only=False,
        release_holder=False,
    )


@pytest.mark.asyncio
async def test_set_task_status_forwards_agent_id_to_interceptor(
    mcp_server_with_tasks, task_interceptor,
):
    """set_task_status forwards caller identity (agent_id) to the interceptor
    so the transition-legality gate (task 2175/rho1b) can classify an actor.
    """
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {
            'id': '1',
            'project_root': '/project',
            'status': 'blocked',
            'agent_id': 'recon-stage-7',
        },
    )
    task_interceptor.set_task_status.assert_awaited_once()
    assert task_interceptor.set_task_status.call_args.kwargs.get('agent_id') == 'recon-stage-7', (
        f'Expected agent_id to be forwarded to the interceptor; '
        f'call_args={task_interceptor.set_task_status.call_args!r}'
    )


# ------------------------------------------------------------------
# submit_task / update_task forward ctx-resolved agent_id to the interceptor
# (task 2175 step-11/step-12 added handler acceptance; task 2223/W5-ε completes
# the plumbing by forwarding agent_id into interceptor.submit_task /
# interceptor.update_task — the substrate W5-ζ ReconWritePolicy consults inside
# interceptor.update_task, gated on a recon-stage agent_id. The interceptor
# captures agent_id as an explicit keyword-only param so it never leaks into the
# ticket blob / tm.update_task; see test_task_write_agent_id.py.)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_accepts_agent_id_and_forwards_existing_kwargs_unchanged(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task forwards agent_id (caller identity) to the interceptor without
    disturbing its existing forwarding of prompt/priority/etc."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Do the thing',
            'priority': 'high',
            'agent_id': 'recon-stage-7',
            # A recon-stage caller must now declare metadata.execution_class
            # (η guard, task 2225) or the submit is rejected before the
            # interceptor is reached — this test only exercises agent_id
            # forwarding, so declare a valid class to stay past the guard.
            'metadata': {'execution_class': 'code_tdd'},
        },
    )
    assert 'error' not in result
    task_interceptor.submit_task.assert_awaited_once()
    kwargs = task_interceptor.submit_task.call_args.kwargs
    assert kwargs.get('prompt') == 'Do the thing', f'Expected prompt forwarded; got {kwargs!r}'
    assert kwargs.get('priority') == 'high', f'Expected priority forwarded; got {kwargs!r}'
    assert kwargs.get('agent_id') == 'recon-stage-7', (
        f'submit_task must forward agent_id to the interceptor; got {kwargs!r}'
    )


@pytest.mark.asyncio
async def test_update_task_accepts_agent_id_and_forwards_existing_kwargs_unchanged(
    mcp_server_with_tasks, task_interceptor,
):
    """update_task forwards agent_id (caller identity) to the interceptor without
    disturbing its existing exact-kwarg forwarding."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1',
            'project_root': '/project',
            'title': 'New title',
            'priority': 'high',
            'agent_id': 'recon-stage-7',
        },
    )
    assert 'error' not in result
    task_interceptor.update_task.assert_called_once_with(
        task_id='1',
        project_root='/project',
        prompt=None,
        metadata=None,
        append=None,
        metadata_mode=None,
        tag=None,
        title='New title',
        description=None,
        details=None,
        priority='high',
        status=None,
        dependencies=None,
        agent_id='recon-stage-7',
        client_op_id=None,
        expected_text_fp=None,
    )


@pytest.mark.asyncio
async def test_update_task_forwards_expected_text_fp_verbatim(
    mcp_server_with_tasks, task_interceptor,
):
    await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {
            'id': '1',
            'project_root': '/project',
            'details': 'New body.',
            'expected_text_fp': 'tfp:abc',
        },
    )

    _, kwargs = task_interceptor.update_task.call_args
    assert kwargs['expected_text_fp'] == 'tfp:abc'


async def _real_backend_task(real_task_stack, tmp_path, details: str):
    from _fm_git_repos import _init_git_repo

    server, interceptor = real_task_stack
    repo = tmp_path / 'repo'
    repo.mkdir()
    _init_git_repo(repo)
    root = str(repo)
    await interceptor.taskmaster.add_task(
        project_root=root, title='T', description='Summary.', details=details,
    )

    async def read() -> dict:
        return await server._tool_manager.call_tool(
            'get_task', {'id': '1', 'project_root': root},
        )

    async def write(**params: object) -> dict:
        return await server._tool_manager.call_tool(
            'update_task',
            {
                'id': '1', 'project_root': root,
                'agent_id': 'recon-stage-task_knowledge_sync', **params,
            },
        )

    return read, write


@pytest.mark.asyncio
async def test_two_recon_writers_on_one_read_cannot_clobber_each_other(
    real_task_stack, tmp_path,
):
    """Task 4650's user-observable signal: two writers compose against the
    same read; the first lands and reads back, the second is refused instead
    of overwriting it, and lands only after re-reading."""
    read, write = await _real_backend_task(real_task_stack, tmp_path, 'Original body.')

    token_a = (await read())['task_text_fp']
    token_b = (await read())['task_text_fp']

    landed_a = await write(details='Body from writer A.', expected_text_fp=token_a)
    assert landed_a['text_verified'] is True, landed_a

    refused_b = await write(details='Body from writer B.', expected_text_fp=token_b)
    assert refused_b['error_type'] == 'TaskTextBaseStale', refused_b
    assert (await read())['details'] == 'Body from writer A.'

    reread = await read()
    landed_b = await write(
        details=reread['details'] + ' Amended by writer B.',
        expected_text_fp=reread['task_text_fp'],
    )
    assert landed_b['text_verified'] is True, landed_b
    assert (await read())['details'] == 'Body from writer A. Amended by writer B.'


@pytest.mark.asyncio
async def test_a_recon_append_onto_description_hears_the_backend_floor_first(
    real_task_stack, tmp_path,
):
    read, write = await _real_backend_task(real_task_stack, tmp_path, 'Original body.')

    refused = await write(description='More summary.', append=True)

    assert refused['error_type'] == 'AppendUnsupportedFieldError', refused
    assert (await read())['description'] == 'Summary.'


@pytest.mark.asyncio
async def test_a_recon_details_append_reads_back_verified_on_the_real_backend(
    real_task_stack, tmp_path,
):
    read, write = await _real_backend_task(real_task_stack, tmp_path, 'Original body.')

    landed = await write(details='Appended section.', append=True)

    assert landed['text_verified'] is True, landed
    assert (await read())['details'] == 'Original body.\n\nAppended section.'


@pytest.mark.asyncio
async def test_a_recon_trimming_replace_reads_back_verified_on_the_real_backend(
    real_task_stack, tmp_path,
):
    read, write = await _real_backend_task(
        real_task_stack, tmp_path, 'Para A. Para B is a false premise.',
    )

    landed = await write(details='Para A.', expected_text_fp=(await read())['task_text_fp'])

    assert landed['text_verified'] is True, landed
    assert (await read())['details'] == 'Para A.'


# ------------------------------------------------------------------
# submit_task execution-class guard η (task 2225/W5-η) — boundary test E1
#
# The unit-level invariant matrix for execution_class_error /
# inject_execution_class lives in test_execution_class_guard.py; these
# tests assert the guard is WIRED into the submit_task tool boundary so the
# E1 user-observable signal is actually delivered: a recon-stage caller that
# omits metadata.execution_class is rejected BEFORE the interceptor is
# reached, a valid class is accepted and persists into the forwarded
# metadata, and non-recon callers are entirely unaffected.
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_recon_stage_without_execution_class_rejected(
    mcp_server_with_tasks, task_interceptor,
):
    """E1: a recon-stage submit_task with no metadata.execution_class is
    rejected with a ValidationError and never reaches the interceptor."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Reconcile task 7',
            'agent_id': 'recon-stage-task_knowledge_sync',
        },
    )
    assert result.get('error_type') == 'ValidationError', f'got {result!r}'
    assert 'execution_class' in result.get('error', '')
    task_interceptor.submit_task.assert_not_awaited()


@pytest.mark.asyncio
async def test_submit_task_recon_stage_with_valid_execution_class_accepted_and_persisted(
    mcp_server_with_tasks, task_interceptor,
):
    """E1: a recon-stage submit_task with a valid execution_class is accepted
    and the declared class persists into the metadata forwarded to the
    interceptor (for 2085's routing + ξ's premise-lint to consume)."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Reconcile task 7',
            'agent_id': 'recon-stage-task_knowledge_sync',
            'metadata': {'execution_class': 'operational'},
        },
    )
    assert 'error' not in result
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'metadata not normalised to dict; got {forwarded!r}'
    assert forwarded.get('execution_class') == 'operational', (
        f'declared execution_class must persist into forwarded metadata; got {forwarded!r}'
    )


@pytest.mark.asyncio
async def test_submit_task_non_recon_without_execution_class_accepted(
    mcp_server_with_tasks, task_interceptor,
):
    """A non-recon caller (e.g. claude-interactive) is never enforced: a
    submit_task with no execution_class is accepted and reaches the
    interceptor unchanged."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Do the thing',
            'agent_id': 'claude-interactive',
        },
    )
    assert 'error' not in result
    task_interceptor.submit_task.assert_awaited_once()


# ------------------------------------------------------------------
# submit_task operational-routing boundary coercion (task 2802/β)
#
# The unit-level coercion-table matrix for inject_operational_routing lives
# in test_operational_routing_guard.py; these tests assert the transform is
# WIRED into the submit_task tool boundary AFTER inject_execution_class, so
# the operational→deterministic coercion is an unbypassable boundary
# invariant: the metadata FORWARDED to the interceptor is already coerced
# (task_kind='deterministic', always_escalates, before_done dropped) for
# operational/decision submissions, and untouched for code_tdd/absent.
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_operational_gate_coerced_at_boundary(
    mcp_server_with_tasks, task_interceptor,
):
    """(a) operational + operational_mode='gate' → forwarded metadata is a
    deterministic pure gate, with execution_class still present (proving the
    coercion runs AFTER inject_execution_class in the same chain)."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Handle the ask',
            'agent_id': 'claude-interactive',
            'metadata': {'execution_class': 'operational', 'operational_mode': 'gate'},
        },
    )
    assert 'error' not in result, f'got {result!r}'
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'got {forwarded!r}'
    assert forwarded.get('task_kind') == 'deterministic', f'got {forwarded!r}'
    assert forwarded.get('always_escalates') is True, f'got {forwarded!r}'
    assert 'before_done' not in forwarded, f'got {forwarded!r}'
    assert forwarded.get('execution_class') == 'operational', (
        f'execution_class must survive (ordering proof); got {forwarded!r}'
    )


@pytest.mark.asyncio
async def test_submit_task_operational_llm_stamps_marker_at_boundary(
    mcp_server_with_tasks, task_interceptor,
):
    """(b) operational + operational_mode='llm' → forwarded metadata is a
    deterministic pure gate AND carries the x_ llm-gate marker True."""
    from fused_memory.middleware.operational_routing_guard import (
        OPERATIONAL_LLM_GATE_MARKER_KEY,
    )

    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Handle the ask',
            'agent_id': 'claude-interactive',
            'metadata': {'execution_class': 'operational', 'operational_mode': 'llm'},
        },
    )
    assert 'error' not in result, f'got {result!r}'
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'got {forwarded!r}'
    assert forwarded.get('task_kind') == 'deterministic', f'got {forwarded!r}'
    assert forwarded.get(OPERATIONAL_LLM_GATE_MARKER_KEY) is True, f'got {forwarded!r}'


@pytest.mark.asyncio
async def test_submit_task_decision_coerced_at_boundary(
    mcp_server_with_tasks, task_interceptor,
):
    """(c) execution_class='decision' → forwarded metadata is a deterministic
    pure gate."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Adjudicate the design question',
            'agent_id': 'claude-interactive',
            'metadata': {'execution_class': 'decision'},
        },
    )
    assert 'error' not in result, f'got {result!r}'
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'got {forwarded!r}'
    assert forwarded.get('task_kind') == 'deterministic', f'got {forwarded!r}'


@pytest.mark.asyncio
async def test_submit_task_code_tdd_untouched_at_boundary(
    mcp_server_with_tasks, task_interceptor,
):
    """(d) execution_class='code_tdd' → forwarded task_kind stays 'normal'
    (op-routing leaves it untouched; only inject_task_kind's default applies)."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Implement the feature',
            'agent_id': 'claude-interactive',
            'metadata': {'execution_class': 'code_tdd'},
        },
    )
    assert 'error' not in result, f'got {result!r}'
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'got {forwarded!r}'
    assert forwarded.get('task_kind') == 'normal', f'got {forwarded!r}'


@pytest.mark.asyncio
async def test_submit_task_no_execution_class_untouched_at_boundary(
    mcp_server_with_tasks, task_interceptor,
):
    """(e) a plain submit with no execution_class → forwarded task_kind stays
    'normal' (op-routing is inert without an operational/decision class)."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'prompt': 'Do the thing',
            'agent_id': 'claude-interactive',
        },
    )
    assert 'error' not in result, f'got {result!r}'
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'got {forwarded!r}'
    assert forwarded.get('task_kind') == 'normal', f'got {forwarded!r}'


# ------------------------------------------------------------------
# submit_task operational-suggestion guard (task 2679, part 2) — warn-only
# boundary wiring
#
# The unit-level detection matrix for operational_suggestion_finding /
# operational_suggestion_warning lives in test_operational_suggestion_guard.py;
# these tests assert the guard is WIRED into the submit_task tool boundary
# and is WARN-ONLY: a flagged submission still reaches the interceptor with
# metadata NOT coerced (task_kind/execution_class untouched by this guard),
# and a submission that doesn't need the suggestion gets no warning key.
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_operational_phrasing_flagged_without_coercion(
    mcp_server_with_tasks, task_interceptor,
):
    """(a) A task_kind='normal' submission whose description declares
    restart/confirm phrasing with no metadata.files carries an
    'operational_suggestion_warning' in the result, AND the interceptor is
    still awaited once with metadata NOT coerced -- task_kind stays
    'normal' and no execution_class is injected for this non-recon
    caller -- proving warn-only, never-coerce."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Restart fused-memory',
            'description': 'Restart the fused-memory service and confirm it is back up.',
            'agent_id': 'claude-interactive',
        },
    )
    assert 'operational_suggestion_warning' in result
    task_interceptor.submit_task.assert_awaited_once()
    forwarded = task_interceptor.submit_task.call_args.kwargs.get('metadata')
    assert isinstance(forwarded, dict), f'metadata not normalised to dict; got {forwarded!r}'
    assert forwarded.get('task_kind') == 'normal', (
        f'task_kind must not be coerced; got {forwarded!r}'
    )
    assert 'execution_class' not in forwarded, (
        f'execution_class must not be injected for a non-recon caller; got {forwarded!r}'
    )


@pytest.mark.asyncio
async def test_submit_task_clean_normal_submission_has_no_operational_warning(
    mcp_server_with_tasks, task_interceptor,
):
    """(b) A clean normal task with no operational phrasing gets no
    'operational_suggestion_warning' key in the result."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Add a retry helper to the sync client',
            'description': 'Wrap the sync client call in a bounded retry loop.',
            'agent_id': 'claude-interactive',
        },
    )
    assert 'operational_suggestion_warning' not in result
    task_interceptor.submit_task.assert_awaited_once()


@pytest.mark.asyncio
async def test_submit_task_operational_warning_not_merged_when_result_is_error(
    mcp_server_with_tasks, task_interceptor,
):
    """(c) When task_interceptor.submit_task rejects the submission (a
    top-level 'error'/'error_type' in the result), the operational-
    suggestion warning is NOT merged in even though the text would
    otherwise be flagged -- the suggestion only applies to an accepted
    submission (task 2679 amendment pass, reviewer_comprehensive robustness
    finding)."""
    task_interceptor.submit_task = AsyncMock(
        return_value={'error': 'boom', 'error_type': 'SomeError'}
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Restart fused-memory',
            'description': 'Restart the fused-memory service and confirm it is back up.',
            'agent_id': 'claude-interactive',
        },
    )
    assert 'operational_suggestion_warning' not in result
    assert result.get('error') == 'boom'


@pytest.mark.asyncio
async def test_submit_task_stage2_stamp_does_not_blind_operational_suggestion(
    mcp_server_with_tasks, task_interceptor,
):
    """(d) A machine-injected Stage-2 doc-drift stamp appended to an
    operational ask must not blind this guard at the WIRE boundary. The
    stamp's bare "FIX" previously armed the code-change suppression, so the
    finding was never produced and no warning reached the caller (task 4569,
    ported from task 4532). Pins that the recovered finding actually flows
    through the wiring, not just through the unit function -- and that the
    guard stays WARN-ONLY, so the submission still reaches the
    interceptor."""
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Restart fused-memory',
            'description': (
                'Restart the fused-memory service and confirm it is back up.'
                '\n\n[Stage 2 task-knowledge sync 2026-07-07] DOC-DRIFT FIX '
                '(finding 4e06f01a-cacb-4688-9670-ff6d6ce41baf): the '
                '`dependencies` array carries 32 entries, but this prose '
                'previously itemized only 31.'
            ),
            'agent_id': 'claude-interactive',
        },
    )
    assert 'operational_suggestion_warning' in result, (
        f'stamp must not blind the guard at the wire boundary; got: {result!r}'
    )
    task_interceptor.submit_task.assert_awaited_once()


# ------------------------------------------------------------------
# trigger_reconciliation without taskmaster
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trigger_reconciliation_without_taskmaster_returns_not_configured():
    """trigger_reconciliation without a task_interceptor returns a clear 'not configured' error."""
    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)  # No task_interceptor
    result = await server._tool_manager.call_tool(
        'trigger_reconciliation',
        {'project_id': 'proj'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'not configured' in result['error'].lower()


# ------------------------------------------------------------------
# rebuild_candidate_key_index (task 2402)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rebuild_candidate_key_index_forwards_project_root_and_returns_result(
    mcp_server_with_tasks, task_interceptor,
):
    """rebuild_candidate_key_index forwards project_root to
    task_interceptor.taskmaster.reaudit_candidate_key_index (the live,
    on-demand re-run of the self-heal migration) and returns its result
    dict unchanged."""
    canned_result = {
        'index_built': True, 'healed': [], 'flagged': [], 'user_version': 4,
    }
    task_interceptor.taskmaster.reaudit_candidate_key_index.return_value = canned_result
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'rebuild_candidate_key_index',
        {'project_root': '/project'},
    )
    task_interceptor.taskmaster.reaudit_candidate_key_index.assert_called_once_with(
        '/project',
    )
    assert result == canned_result


@pytest.mark.asyncio
async def test_rebuild_candidate_key_index_without_taskmaster_returns_not_configured():
    """rebuild_candidate_key_index without a task_interceptor returns a clear
    'not configured' error, matching trigger_reconciliation's guard, instead
    of raising (e.g. AttributeError on ``task_interceptor.taskmaster``)."""
    mock_service = AsyncMock()
    server = create_mcp_server(mock_service)  # No task_interceptor
    result = await server._tool_manager.call_tool(
        'rebuild_candidate_key_index',
        {'project_root': '/project'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'not configured' in result['error'].lower()


# ------------------------------------------------------------------
# error_type in exception handler responses
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_task_status_exception_includes_error_type(
    mcp_server_with_tasks, task_interceptor,
):
    """When set_task_status interceptor raises RuntimeError, result includes error_type='RuntimeError'."""
    task_interceptor.set_task_status = AsyncMock(
        side_effect=RuntimeError('backend unavailable')
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'done'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'backend unavailable' in result['error']
    assert result.get('error_type') == RuntimeError.__name__


@pytest.mark.asyncio
async def test_update_task_exception_includes_error_type(
    mcp_server_with_tasks, task_interceptor,
):
    """When update_task interceptor raises ValueError, result includes error_type='ValueError'."""
    task_interceptor.update_task = AsyncMock(
        side_effect=ValueError('invalid field')
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'update_task',
        {'id': '1', 'project_root': '/project'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'invalid field' in result['error']
    assert result.get('error_type') == ValueError.__name__


# ------------------------------------------------------------------
# [REVIEW FIX] Regression: 'blocked' must be a valid task status
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_task_status_blocked_passes_through(
    mcp_server_with_tasks, task_interceptor,
):
    """[Regression] set_task_status with status='blocked' must pass through — not rejected.

    'blocked' is a TaskInterceptor.STATUS_TRIGGERS value and is documented in the
    set_task_status docstring. Rejecting it would be a functional regression.
    """
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'blocked'},
    )
    # Must NOT be a validation error
    assert isinstance(result, dict)
    assert 'error' not in result, (
        f"'blocked' should be accepted as a valid status, got error: {result.get('error')}"
    )
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['done', 'blocked', 'cancelled', 'deferred'])
async def test_set_task_status_all_trigger_statuses_pass_through(
    status, mcp_server_with_tasks, task_interceptor,
):
    """All TaskInterceptor.STATUS_TRIGGERS values must be accepted by validation."""
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': status},
    )
    assert isinstance(result, dict)
    assert 'error' not in result, (
        f"STATUS_TRIGGERS value {status!r} should be accepted, got: {result}"
    )


# ---------------------------------------------------------------------------
# pre-done hook error passthrough at the MCP surface
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_task_status_mcp_tool_surfaces_pre_done_hook_error(
    mcp_server_with_tasks, task_interceptor,
):
    """The set_task_status MCP tool passes pre_done_hook_rejected errors through unchanged.

    Confirms the existing dict-passthrough at tools.py propagates the new
    error code correctly — no exception raised, no field stripping.
    """
    task_interceptor.set_task_status = AsyncMock(
        return_value={
            'success': False,
            'error': 'pre_done_hook_rejected',
            'task_id': '1',
            'exit_code': 1,
            'stderr': 'hook validation failed',
            'command': '/bin/false',
            'hint': 'Fix the underlying issue and retry.',
        }
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'set_task_status',
        {'id': '1', 'project_root': '/project', 'status': 'done'},
    )
    assert isinstance(result, dict)
    assert result['error'] == 'pre_done_hook_rejected'
    assert result['task_id'] == '1'
    assert result['exit_code'] == 1
    # error_type is only added by the exception handler — must not appear here
    assert 'error_type' not in result


# ---------------------------------------------------------------------------
# step-17: ticket-shaped id rejection for all id-accepting tools
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize('tool_name,extra_kwargs', [
    ('set_task_status', {'status': 'done'}),
    ('update_task', {'title': 'new title'}),
    ('remove_task', {}),
    ('add_dependency', {'depends_on': '5'}),
    ('remove_dependency', {'depends_on': '5'}),
])
async def test_id_accepting_tools_reject_ticket_shaped_ids(
    tool_name, extra_kwargs, mcp_server_with_tasks, task_interceptor,
):
    """Tools that accept an ``id`` arg must reject tkt_-prefixed ids with a ValidationError."""
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    task_interceptor.update_task = AsyncMock(return_value={'success': True})
    task_interceptor.remove_tasks = AsyncMock(return_value={'success': True})
    task_interceptor.add_dependency = AsyncMock(return_value={'success': True})
    task_interceptor.remove_dependency = AsyncMock(return_value={'success': True})

    args = {'id': 'tkt_abc', 'project_root': '/project', **extra_kwargs}
    result = await mcp_server_with_tasks._tool_manager.call_tool(tool_name, args)

    assert isinstance(result, dict), f'Expected dict, got {type(result)}: {result!r}'
    assert result.get('error_type') == 'ValidationError', (
        f'Expected ValidationError, got: {result}'
    )
    assert 'tkt_' in result.get('error', '') or 'ticket' in result.get('error', '').lower(), (
        f'Error message should mention ticket resolution: {result.get("error")!r}'
    )
    # Must NOT have called the backend. The wire tool ``remove_task``
    # dispatches to the interceptor's ``remove_tasks`` method (renamed at
    # the protocol layer); map the wire name to the interceptor attr.
    interceptor_attr = 'remove_tasks' if tool_name == 'remove_task' else tool_name
    getattr(task_interceptor, interceptor_attr).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('tool_name', ['add_dependency', 'remove_dependency'])
async def test_dependency_tools_reject_ticket_shaped_depends_on(
    tool_name, mcp_server_with_tasks, task_interceptor,
):
    """Dependency tools must also reject tkt_-prefixed depends_on values."""
    task_interceptor.add_dependency = AsyncMock(return_value={'success': True})
    task_interceptor.remove_dependency = AsyncMock(return_value={'success': True})

    args = {'id': '1', 'project_root': '/project', 'depends_on': 'tkt_abc'}
    result = await mcp_server_with_tasks._tool_manager.call_tool(tool_name, args)

    assert isinstance(result, dict)
    assert result.get('error_type') == 'ValidationError', (
        f'Expected ValidationError for ticket depends_on, got: {result}'
    )
    getattr(task_interceptor, tool_name).assert_not_called()


# ---------------------------------------------------------------------------
# remove_task wire-shape normalisation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remove_task_single_id_normalises_to_singleton_list(
    mcp_server_with_tasks, task_interceptor,
):
    """A single id on the wire reaches the interceptor as ['<id>']."""
    task_interceptor.remove_tasks = AsyncMock(
        return_value={'successful': 1, 'failed': 0, 'removed_ids': ['5']},
    )
    await mcp_server_with_tasks._tool_manager.call_tool(
        'remove_task', {'id': '5', 'project_root': '/project'},
    )
    task_interceptor.remove_tasks.assert_called_once()
    _, kwargs = task_interceptor.remove_tasks.call_args
    assert kwargs['ids'] == ['5']


@pytest.mark.asyncio
async def test_remove_task_csv_normalises_to_list(
    mcp_server_with_tasks, task_interceptor,
):
    """The MCP tool accepts a comma-separated id string and forwards a
    structured ``list[str]`` to the interceptor — the wire-shape boundary."""
    task_interceptor.remove_tasks = AsyncMock(
        return_value={'successful': 3, 'failed': 0,
                      'removed_ids': ['966.1', '966.2', '1680.1']},
    )
    await mcp_server_with_tasks._tool_manager.call_tool(
        'remove_task',
        {'id': '966.1, 966.2 ,1680.1', 'project_root': '/project'},
    )
    task_interceptor.remove_tasks.assert_called_once()
    _, kwargs = task_interceptor.remove_tasks.call_args
    # CSV split + per-element strip
    assert kwargs['ids'] == ['966.1', '966.2', '1680.1']


@pytest.mark.asyncio
async def test_remove_task_empty_after_strip_is_noop(
    mcp_server_with_tasks, task_interceptor,
):
    """All-whitespace / empty-CSV input returns the empty-noop DTO without
    touching the interceptor."""
    task_interceptor.remove_tasks = AsyncMock()
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'remove_task', {'id': ' , ,', 'project_root': '/project'},
    )
    assert result == {
        'successful': 0,
        'failed': 0,
        'removed_ids': [],
        'message': 'no ids supplied',
    }
    task_interceptor.remove_tasks.assert_not_called()


@pytest.mark.asyncio
async def test_remove_task_taskmaster_error_returns_structured_dict(
    mcp_server_with_tasks, task_interceptor,
):
    """TaskmasterError from the backend is converted to a structured error dict.

    Wire-contract regression: when the interceptor raises
    ``TaskmasterError('INVALID_TASK_ID', ...)`` the MCP exception handler must
    return ``{'error': '...INVALID_TASK_ID...', 'error_type': 'TaskmasterError'}``
    — the shape that programmatic callers parse.  A nested-subtask-id value is
    used as a realistic driver but the test's actual coverage is the generic
    exception-to-dict adapter in the MCP handler.  Also asserts that the CSV
    split forwarded the malformed id as ``ids=['1.2.3']`` (i.e. the MCP
    boundary doesn't pre-validate grammar; it delegates to the backend).
    """
    from fused_memory.backends.task_backend_errors import TaskmasterError

    task_interceptor.remove_tasks = AsyncMock(
        side_effect=TaskmasterError(
            'INVALID_TASK_ID', "nested subtask ids not supported: '1.2.3'"
        )
    )

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'remove_task', {'id': '1.2.3', 'project_root': '/project'},
    )

    assert result['error_type'] == 'TaskmasterError'
    assert 'INVALID_TASK_ID' in result['error']
    assert 'nested subtask ids not supported' in result['error']

    # Confirm the CSV split forwarded the id without pre-validation.
    task_interceptor.remove_tasks.assert_called_once()
    _, kwargs = task_interceptor.remove_tasks.call_args
    assert kwargs['ids'] == ['1.2.3']


# ---------------------------------------------------------------------------
# get_statuses MCP tool tests (step-7)
# ---------------------------------------------------------------------------


def test_get_statuses_registered(mcp_server_with_tasks):
    """get_statuses is registered as a tool in the MCP server."""
    tool_names = [t.name for t in mcp_server_with_tasks._tool_manager.list_tools()]
    assert 'get_statuses' in tool_names


@pytest.mark.asyncio
async def test_get_statuses_forwards_to_interceptor(mcp_server_with_tasks, task_interceptor):
    """get_statuses wraps the interceptor result in {'statuses': ...}."""
    from unittest.mock import AsyncMock
    task_interceptor.get_statuses = AsyncMock(return_value={'1': 'done'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_statuses', {'project_root': '/project'},
    )
    assert result == {'statuses': {'1': 'done'}}


@pytest.mark.asyncio
async def test_get_statuses_relative_path_returns_validation_error(mcp_server_with_tasks):
    """Relative project_root returns a ValidationError dict."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_statuses', {'project_root': 'relative/path'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert result['error_type'] == 'ValidationError'


@pytest.mark.asyncio
async def test_get_statuses_interceptor_exception_returns_error_type(
    mcp_server_with_tasks, task_interceptor,
):
    """RuntimeError from the interceptor surfaces as {'error': ..., 'error_type': 'RuntimeError'}."""
    from unittest.mock import AsyncMock
    task_interceptor.get_statuses = AsyncMock(side_effect=RuntimeError('backend failure'))
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_statuses', {'project_root': '/project'},
    )
    assert isinstance(result, dict)
    assert 'error' in result
    assert 'backend failure' in result['error']
    assert result['error_type'] == 'RuntimeError'


# ------------------------------------------------------------------
# planning_mode + resolve_ticket idempotency + commit_planning
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_forwards_planning_mode_flag(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task MCP tool forwards planning_mode=True to the interceptor."""
    from unittest.mock import AsyncMock
    task_interceptor.submit_task = AsyncMock(
        return_value={'task_id': '7', 'status': 'deferred', 'planning_mode': True},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {'project_root': '/project', 'title': 'X', 'planning_mode': True},
    )
    assert result == {'task_id': '7', 'status': 'deferred', 'planning_mode': True}
    kwargs = task_interceptor.submit_task.call_args.kwargs
    assert kwargs.get('planning_mode') is True


@pytest.mark.asyncio
async def test_submit_task_planning_mode_default_false(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task defaults planning_mode=False when omitted."""
    from unittest.mock import AsyncMock
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task', {'project_root': '/project', 'title': 'X'},
    )
    kwargs = task_interceptor.submit_task.call_args.kwargs
    assert kwargs.get('planning_mode') is False


@pytest.mark.asyncio
async def test_resolve_ticket_idempotent_passthrough_for_numeric_id(
    mcp_server_with_tasks, task_interceptor,
):
    """A numeric task id passed to resolve_ticket short-circuits to created/idempotent."""
    from unittest.mock import AsyncMock
    task_interceptor.resolve_ticket = AsyncMock()  # Should not be called.
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'resolve_ticket', {'ticket': '42', 'project_root': '/project'},
    )
    assert result == {
        'status': 'created',
        'task_id': '42',
        'reason': 'idempotent_passthrough',
    }
    task_interceptor.resolve_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_ticket_idempotent_passthrough_strips_whitespace(
    mcp_server_with_tasks, task_interceptor,
):
    """Numeric ids with surrounding whitespace are accepted and stripped.

    The MCP wire schema enforces ``ticket: str``, so int passthrough is
    only meaningful at the interceptor layer; it's covered by the
    ``looks_like_task_id`` unit tests in shared/tests/test_task_submit.py.
    """
    from unittest.mock import AsyncMock
    task_interceptor.resolve_ticket = AsyncMock()
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'resolve_ticket', {'ticket': '  42  ', 'project_root': '/project'},
    )
    assert result == {
        'status': 'created',
        'task_id': '42',
        'reason': 'idempotent_passthrough',
    }
    task_interceptor.resolve_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_ticket_rejects_non_ticket_non_numeric(
    mcp_server_with_tasks,
):
    """resolve_ticket still rejects strings that are neither tickets nor numeric ids."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'resolve_ticket', {'ticket': 'not-a-ticket', 'project_root': '/project'},
    )
    assert result['error_type'] == 'ValidationError'
    assert 'tkt_' in result['error']


@pytest.mark.asyncio
async def test_resolve_ticket_real_ticket_still_resolves(
    mcp_server_with_tasks, task_interceptor,
):
    """tkt_-prefixed tickets still flow to the interceptor's resolve_ticket."""
    from unittest.mock import AsyncMock
    task_interceptor.resolve_ticket = AsyncMock(
        return_value={'status': 'created', 'task_id': '99'},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'resolve_ticket',
        {'ticket': 'tkt_abc', 'project_root': '/project'},
    )
    assert result == {'status': 'created', 'task_id': '99'}
    task_interceptor.resolve_ticket.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_forwards_to_set_task_status(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning bulk-flips ids via set_task_status with the target_status."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock(
        return_value={'success': True, 'results': []},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '42,43,44'},
    )
    assert result == {'success': True, 'results': []}
    kwargs = task_interceptor.set_task_status.call_args.kwargs
    assert kwargs['task_id'] == '42,43,44'
    assert kwargs['status'] == 'pending'
    assert kwargs['project_root'] == '/project'


@pytest.mark.asyncio
async def test_commit_planning_target_status_defaults_to_pending(
    mcp_server_with_tasks, task_interceptor,
):
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7'},
    )
    assert task_interceptor.set_task_status.call_args.kwargs['status'] == 'pending'


@pytest.mark.asyncio
async def test_commit_planning_accepts_alternate_targets(
    mcp_server_with_tasks, task_interceptor,
):
    """deferred and cancelled are valid commit targets (commit / abort / discard)."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})
    for target in ('deferred', 'cancelled'):
        await mcp_server_with_tasks._tool_manager.call_tool(
            'commit_planning',
            {'project_root': '/project', 'task_ids': '7', 'target_status': target},
        )
    statuses = [c.kwargs['status'] for c in task_interceptor.set_task_status.call_args_list]
    assert statuses == ['deferred', 'cancelled']


@pytest.mark.asyncio
async def test_commit_planning_rejects_invalid_target_status(
    mcp_server_with_tasks, task_interceptor,
):
    """Statuses other than pending/deferred/cancelled are rejected at the MCP layer."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock()
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7', 'target_status': 'in-progress'},
    )
    assert result['error_type'] == 'ValidationError'
    assert 'in-progress' in result['error']
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_rejects_empty_task_ids(
    mcp_server_with_tasks, task_interceptor,
):
    """Empty / whitespace task_ids string is rejected."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock()
    for ids in ('', '   ', ',,,'):
        result = await mcp_server_with_tasks._tool_manager.call_tool(
            'commit_planning',
            {'project_root': '/project', 'task_ids': ids},
        )
        assert result['error_type'] == 'ValidationError'
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_rejects_ticket_id_in_batch(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning rejects ticket UUIDs — only resolved task ids are valid."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock()
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '42,tkt_abc,44'},
    )
    assert result['error_type'] == 'ValidationError'
    assert 'tkt_abc' in result['error']
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_relative_path_returns_validation_error(
    mcp_server_with_tasks,
):
    """Relative project_root rejected with the standard ValidationError shape."""
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': 'relative/path', 'task_ids': '7'},
    )
    assert result['error_type'] == 'ValidationError'


@pytest.mark.asyncio
async def test_commit_planning_interceptor_exception_returns_error_type(
    mcp_server_with_tasks, task_interceptor,
):
    """Exceptions from set_task_status surface as {'error', 'error_type'}."""
    from unittest.mock import AsyncMock
    task_interceptor.set_task_status = AsyncMock(
        side_effect=RuntimeError('backend down'),
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7'},
    )
    assert result['error_type'] == 'RuntimeError'
    assert 'backend down' in result['error']


def test_commit_planning_registered(mcp_server_with_tasks):
    """commit_planning shows up in the MCP server's tool list."""
    tool_names = [t.name for t in mcp_server_with_tasks._tool_manager.list_tools()]
    assert 'commit_planning' in tool_names


# ---------------------------------------------------------------------------
# add_dependency / remove_dependency qualified depends_on wire tests (step-11)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_dependency_qualified_not_ticket_rejected_and_forwarded(
    mcp_server_with_tasks, task_interceptor,
):
    """A qualified depends_on ("project_id:task_id") is not tkt_-rejected and
    is forwarded verbatim to task_interceptor.add_dependency.

    Guards that _reject_if_ticket_id only catches the 'tkt_' prefix — a
    colon-separated qualified id is NOT tkt_-shaped and must pass through
    unchanged.
    """
    task_interceptor.add_dependency = AsyncMock(
        return_value={'id': '1', 'dependency_id': 'dark_factory:13', 'message': 'ok'},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'add_dependency',
        {'id': '1', 'depends_on': 'dark_factory:13', 'project_root': '/project'},
    )
    # Must NOT be a ValidationError ticket rejection.
    assert result.get('error_type') != 'ValidationError', (
        f'Qualified depends_on was incorrectly ticket-rejected: {result}'
    )
    task_interceptor.add_dependency.assert_awaited_once()
    _, kwargs = task_interceptor.add_dependency.call_args
    assert kwargs['depends_on'] == 'dark_factory:13'


@pytest.mark.asyncio
async def test_add_dependency_self_loop_taskmaster_error_wire_shape(
    mcp_server_with_tasks, task_interceptor,
):
    """When the backend raises TaskmasterError for self-loop, the tool returns
    {'error': 'TASKMASTER_TOOL_ERROR: add_dependency: task cannot depend on itself',
     'error_type': 'TaskmasterError'}.

    Confirms the specific error wire shape from the observable signal (plan
    §OBSERVABLE SIGNAL).
    """
    from fused_memory.backends.task_backend_errors import TaskmasterError

    task_interceptor.add_dependency = AsyncMock(
        side_effect=TaskmasterError(
            'TASKMASTER_TOOL_ERROR',
            'add_dependency: task cannot depend on itself',
        )
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'add_dependency',
        {'id': '1', 'depends_on': 'my_project:1', 'project_root': '/project'},
    )
    assert result['error_type'] == 'TaskmasterError'
    assert 'TASKMASTER_TOOL_ERROR' in result['error']
    assert 'task cannot depend on itself' in result['error']


# ---------------------------------------------------------------------------
# get_tasks / get_task project provenance stamp (task 1661)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_tasks_stamps_project_provenance(mcp_server_with_tasks, task_interceptor):
    """get_tasks result envelope carries project_id and project_root provenance stamps.

    The stamped keys allow the caller (including Stage-3 LLM agents) to verify
    which project a bulk dump came from.  Existing 'tasks' list must be untouched.
    """
    task_interceptor.get_tasks = AsyncMock(
        return_value={'tasks': [{'id': '1', 'title': 'real df task', 'status': 'pending'}]}
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory'},
    )
    # Provenance stamps must be present
    assert result.get('project_id') == 'dark_factory', (
        f"Expected project_id='dark_factory', got: {result.get('project_id')!r}"
    )
    assert result.get('project_root') == '/home/leo/src/dark-factory', (
        f"Expected project_root='/home/leo/src/dark-factory', got: {result.get('project_root')!r}"
    )
    # The original tasks list must be preserved untouched
    assert result.get('tasks') == [{'id': '1', 'title': 'real df task', 'status': 'pending'}]


@pytest.mark.asyncio
async def test_get_task_stamps_project_id(mcp_server_with_tasks, task_interceptor):
    """get_task result dict carries project_id and project_root provenance stamps.

    Full symmetry with get_tasks lets callers cross-check single-task and bulk reads.
    The existing id/title/status fields must be preserved intact.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={'id': 1654, 'title': 'real df task', 'status': 'done'}
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_task',
        {'id': '1654', 'project_root': '/home/leo/src/dark-factory'},
    )
    # Provenance stamps must be present (symmetric with get_tasks)
    assert result.get('project_id') == 'dark_factory', (
        f"Expected project_id='dark_factory', got: {result.get('project_id')!r}"
    )
    assert result.get('project_root') == '/home/leo/src/dark-factory', (
        f"Expected project_root='/home/leo/src/dark-factory', got: {result.get('project_root')!r}"
    )
    # Existing fields must be preserved
    assert result.get('id') == 1654
    assert result.get('title') == 'real df task'
    assert result.get('status') == 'done'


@pytest.mark.asyncio
async def test_get_task_carries_the_task_text_fingerprint(
    mcp_server_with_tasks, task_interceptor,
):
    row = {'id': '4650', 'description': 'Summary.', 'details': 'Body.', 'status': 'pending'}
    task_interceptor.get_task = AsyncMock(return_value=row)

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_task', {'id': '4650', 'project_root': '/project'},
    )

    assert result['task_text_fp'] == text_fp_of(row)


@pytest.mark.asyncio
async def test_get_task_error_carries_no_task_text_fingerprint(
    mcp_server_with_tasks, task_interceptor,
):
    task_interceptor.get_task = AsyncMock(return_value={'error': 'Task 4650 not found'})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_task', {'id': '4650', 'project_root': '/project'},
    )

    assert 'task_text_fp' not in result


@pytest.mark.asyncio
async def test_remove_dependency_qualified_not_ticket_rejected_and_forwarded(
    mcp_server_with_tasks, task_interceptor,
):
    """A qualified depends_on is not tkt_-rejected and is forwarded verbatim to
    task_interceptor.remove_dependency.
    """
    task_interceptor.remove_dependency = AsyncMock(
        return_value={'id': '1', 'dependency_id': 'dark_factory:13', 'message': 'ok'},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'remove_dependency',
        {'id': '1', 'depends_on': 'dark_factory:13', 'project_root': '/project'},
    )
    # Must NOT be a ValidationError ticket rejection.
    assert result.get('error_type') != 'ValidationError', (
        f'Qualified depends_on was incorrectly ticket-rejected: {result}'
    )
    task_interceptor.remove_dependency.assert_awaited_once()
    _, kwargs = task_interceptor.remove_dependency.call_args
    assert kwargs['depends_on'] == 'dark_factory:13'


# ---------------------------------------------------------------------------
# get_tasks pagination (task 1727)
# ---------------------------------------------------------------------------

_FIVE_TASKS = [
    {'id': str(i), 'title': f'task {i}', 'status': 'pending'} for i in range(1, 6)
]


@pytest.mark.asyncio
async def test_get_tasks_pagination_slices_and_reports_metadata(
    mcp_server_with_tasks, task_interceptor
):
    """get_tasks with page_size slices the task list and attaches a pagination envelope.

    Provenance stamps (project_id, project_root) must survive pagination.
    Three sub-scenarios in one fixture setup:
      (a) first page  → tasks 1-2, has_more=True
      (b) last page   → task 5 only, has_more=False
      (c) beyond end  → empty list, returned=0, has_more=False
    """
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})

    # (a) First page: offset=0, page_size=2
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': 2, 'offset': 0},
    )
    assert result.get('tasks') == _FIVE_TASKS[:2], f'Expected first 2 tasks, got: {result.get("tasks")}'
    assert result.get('pagination') == {
        'total': 5,
        'offset': 0,
        'page_size': 2,
        'returned': 2,
        'has_more': True,
    }, f'Unexpected pagination dict: {result.get("pagination")}'
    # Provenance stamps must survive pagination
    assert result.get('project_id') == 'dark_factory'
    assert result.get('project_root') == '/home/leo/src/dark-factory'

    # (b) Last item: offset=4, page_size=2 → only task 5
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    result2 = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': 2, 'offset': 4},
    )
    assert result2.get('tasks') == _FIVE_TASKS[4:], f'Expected last task, got: {result2.get("tasks")}'
    assert result2['pagination']['returned'] == 1
    assert result2['pagination']['has_more'] is False
    assert result2['pagination']['total'] == 5

    # (c) Past end: offset=10
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    result3 = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': 2, 'offset': 10},
    )
    assert result3.get('tasks') == [], f'Expected empty list, got: {result3.get("tasks")}'
    assert result3['pagination']['returned'] == 0
    assert result3['pagination']['has_more'] is False


@pytest.mark.asyncio
async def test_get_tasks_pagination_validation_and_backward_compat(
    mcp_server_with_tasks, task_interceptor
):
    """get_tasks pagination: backward-compat + input validation.

    (a) Backward-compat: no page_size → full list returned, no 'pagination' key.
    (b) page_size=0  → ValidationError, interceptor NOT called.
    (c) page_size=-1 → ValidationError, interceptor NOT called.
    (d) offset=-1 with page_size=2 → ValidationError, interceptor NOT called.
    """
    # (a) Backward-compat: default call (no page_size)
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory'},
    )
    assert result.get('tasks') == _FIVE_TASKS, (
        f'Backward-compat: full list expected, got: {result.get("tasks")}'
    )
    assert 'pagination' not in result, (
        f'Backward-compat: pagination key must be absent, got: {result}'
    )

    # (b) page_size=0 → ValidationError
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    bad0 = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': 0},
    )
    assert bad0.get('error_type') == 'ValidationError', f'Expected ValidationError for page_size=0, got: {bad0}'
    assert 'page_size' in bad0.get('error', '').lower(), f'Error message should mention page_size: {bad0}'
    task_interceptor.get_tasks.assert_not_awaited()

    # (c) page_size=-1 → ValidationError
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    bad_neg = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': -1},
    )
    assert bad_neg.get('error_type') == 'ValidationError', f'Expected ValidationError for page_size=-1, got: {bad_neg}'
    task_interceptor.get_tasks.assert_not_awaited()

    # (d) offset=-1 with page_size=2 → ValidationError
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_FIVE_TASKS)})
    bad_off = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'page_size': 2, 'offset': -1},
    )
    assert bad_off.get('error_type') == 'ValidationError', f'Expected ValidationError for offset=-1, got: {bad_off}'
    assert 'offset' in bad_off.get('error', '').lower(), f'Error message should mention offset: {bad_off}'
    task_interceptor.get_tasks.assert_not_awaited()


# ---------------------------------------------------------------------------
# get_tasks statuses filter (task 1758)
# ---------------------------------------------------------------------------

_PENDING_TASKS = [
    {'id': '1', 'title': 'task 1', 'status': 'pending'},
    {'id': '3', 'title': 'task 3', 'status': 'pending'},
]


@pytest.mark.asyncio
async def test_get_tasks_status_filter_forwarded_and_composes(
    mcp_server_with_tasks, task_interceptor
):
    """get_tasks tool: statuses forwarded to interceptor; composes with pagination; validation.

    (a) statuses=['pending'] forwarded as kwarg; result tasks + provenance stamps pass through.
    (b) statuses=['pending'] + page_size=1 → pagination slices the already-filtered list.
    (c) no statuses (default) → interceptor called with statuses=None, full result returned.
    (d) statuses=[] → forwarded as-is (NOT a ValidationError).
    (e) statuses='done' (non-list) → ValidationError, interceptor NOT awaited.
    """
    # (a) Forwarding: statuses=['pending'] kwarg forwarded, result + provenance pass through
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_PENDING_TASKS)})
    result_a = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'statuses': ['pending']},
    )
    task_interceptor.get_tasks.assert_awaited_once()
    _, kwargs_a = task_interceptor.get_tasks.call_args
    assert kwargs_a.get('statuses') == ['pending'], (
        f'Expected statuses kwarg forwarded, got call_args: {task_interceptor.get_tasks.call_args}'
    )
    assert result_a.get('tasks') == _PENDING_TASKS, (
        f'Expected pending tasks passed through, got: {result_a.get("tasks")}'
    )
    assert result_a.get('project_id') == 'dark_factory', f'Missing project_id: {result_a}'
    assert result_a.get('project_root') == '/home/leo/src/dark-factory', f'Missing project_root: {result_a}'

    # (b) Compose: statuses + page_size → pagination slices the already-filtered list
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_PENDING_TASKS)})
    result_b = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'statuses': ['pending'], 'page_size': 1},
    )
    assert result_b.get('tasks') == _PENDING_TASKS[:1], (
        f'Expected first 1 task from filtered list, got: {result_b.get("tasks")}'
    )
    assert result_b.get('pagination') == {
        'total': 2,
        'offset': 0,
        'page_size': 1,
        'returned': 1,
        'has_more': True,
    }, f'Unexpected pagination: {result_b.get("pagination")}'

    # (c) Default (no statuses) → interceptor called with statuses=None, full result returned
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': list(_PENDING_TASKS)})
    result_c = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory'},
    )
    task_interceptor.get_tasks.assert_awaited_once()
    _, kwargs_c = task_interceptor.get_tasks.call_args
    assert kwargs_c.get('statuses') is None, (
        f'Expected statuses=None when omitted, got: {kwargs_c.get("statuses")}'
    )
    assert result_c.get('tasks') == _PENDING_TASKS, f'Expected full result, got: {result_c}'

    # (d) statuses=[] is valid ("match nothing") — forwarded as-is, not a ValidationError
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': []})
    result_d = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'statuses': []},
    )
    assert result_d.get('error_type') != 'ValidationError', (
        f'statuses=[] should not be a ValidationError, got: {result_d}'
    )
    task_interceptor.get_tasks.assert_awaited_once()
    _, kwargs_d = task_interceptor.get_tasks.call_args
    assert kwargs_d.get('statuses') == [], (
        f'Expected statuses=[] forwarded, got: {kwargs_d.get("statuses")}'
    )

    # (e) statuses='done' (bare string, non-list) → ValidationError, interceptor NOT awaited
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': []})
    result_e = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'statuses': 'done'},
    )
    assert result_e.get('error_type') == 'ValidationError', (
        f'Expected ValidationError for non-list statuses, got: {result_e}'
    )
    assert 'statuses' in result_e.get('error', '').lower(), (
        f'Error message should mention statuses: {result_e}'
    )
    task_interceptor.get_tasks.assert_not_awaited()

    # (f) statuses=[None] (list with non-string elements) → ValidationError, interceptor NOT awaited
    task_interceptor.get_tasks = AsyncMock(return_value={'tasks': []})
    result_f = await mcp_server_with_tasks._tool_manager.call_tool(
        'get_tasks',
        {'project_root': '/home/leo/src/dark-factory', 'statuses': [None]},
    )
    assert result_f.get('error_type') == 'ValidationError', (
        f'Expected ValidationError for statuses=[None], got: {result_f}'
    )
    assert 'statuses' in result_f.get('error', '').lower(), (
        f'Error message should mention statuses: {result_f}'
    )
    task_interceptor.get_tasks.assert_not_awaited()


# ---------------------------------------------------------------------------
# Lock-charter guard γ — submit_task wiring tests (step-5 RED / step-6 GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_rejects_directory_in_files_dict_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task rejects metadata.files containing a directory (dict form)."""
    task_interceptor.submit_task = AsyncMock(return_value={'task_id': '1'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'X',
            'metadata': {'files': ['orchestrator/']},
        },
    )
    assert result.get('error_type') == 'LockCharterViolation'
    assert 'orchestrator/' in result.get('directory_paths', [])
    task_interceptor.submit_task.assert_not_called()


@pytest.mark.asyncio
async def test_submit_task_rejects_directory_in_files_json_string_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task rejects metadata.files containing a directory (JSON-string form)."""
    task_interceptor.submit_task = AsyncMock(return_value={'task_id': '2'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Y',
            'metadata': '{"files": ["src"]}',
        },
    )
    assert result.get('error_type') == 'LockCharterViolation'
    assert 'src' in result.get('directory_paths', [])
    task_interceptor.submit_task.assert_not_called()


@pytest.mark.asyncio
async def test_submit_task_planning_mode_rejects_directory_in_files(
    mcp_server_with_tasks, task_interceptor,
):
    """planning_mode=True submit_task is also guarded (catches #4552 human-decompose class)."""
    task_interceptor.submit_task = AsyncMock(
        return_value={'task_id': '3', 'status': 'deferred', 'planning_mode': True},
    )
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'Z',
            'planning_mode': True,
            'metadata': {'files': ['crates/reify-eval/src']},
        },
    )
    assert result.get('error_type') == 'LockCharterViolation'
    assert 'crates/reify-eval/src' in result.get('directory_paths', [])
    task_interceptor.submit_task.assert_not_called()


@pytest.mark.asyncio
async def test_submit_task_accepts_file_level_files(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task forwards when metadata.files contains only file-level paths."""
    task_interceptor.submit_task = AsyncMock(return_value={'task_id': '10'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'A',
            'metadata': {'files': ['pkg/mod/foo.py']},
        },
    )
    assert result == {'task_id': '10'}
    task_interceptor.submit_task.assert_called_once()


@pytest.mark.asyncio
async def test_submit_task_accepts_empty_files_list(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task forwards when metadata.files is [] (defer-to-architect value)."""
    task_interceptor.submit_task = AsyncMock(return_value={'task_id': '11'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'B',
            'metadata': {'files': []},
        },
    )
    assert result == {'task_id': '11'}
    task_interceptor.submit_task.assert_called_once()


@pytest.mark.asyncio
async def test_submit_task_accepts_none_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """submit_task forwards when metadata is None (no files declared)."""
    task_interceptor.submit_task = AsyncMock(return_value={'task_id': '12'})
    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': '/project',
            'title': 'C',
        },
    )
    assert result == {'task_id': '12'}
    task_interceptor.submit_task.assert_called_once()


# ---------------------------------------------------------------------------
# Retired-key guard — retired_key_modules_error at the MCP boundary (task 4529)
#
# The unit matrix lives in test_retired_key_modules_guard.py. These drive the
# REAL stack: a NEW submission carrying metadata.modules is rejected on both
# creation paths and persists nothing, while update_task and commit_planning
# stay tolerant of the historical carriers already in the corpus
# (plans/metadata-modules-retirement-prd.md decision 3). Paths are UNOWNED by
# any project prefix so the interceptor's path-scope guard never answers first.
# ---------------------------------------------------------------------------


async def _seed_modules_carrier(interceptor, root, status='pending'):
    """Write a historical carrier straight through the backend, bypassing the
    submit-time guard exactly as every pre-retirement record did."""
    added = await interceptor.taskmaster.add_task(
        project_root=root, title='Legacy carrier',
        metadata=json.dumps({'files': ['src/a.py'], 'modules': ['src']}),
        status=status,
    )
    return added['id']


_MODULES_CARRIER_METADATA = {'modules': ['widget'], 'files': ['widget/src/widget/app.py']}


async def _submit_carrier_shaped(server, root, planning_mode, metadata):
    """Submit the one payload both paired tests share, varying only metadata.
    The description quotes the retired key, which must never trip the guard."""
    return await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Declare widget scope',
            'description': 'metadata.modules is retired; scope is declared in files',
            'planning_mode': planning_mode,
            'metadata': metadata,
        },
    )


_ENCODINGS = pytest.mark.parametrize('encode', [dict, json.dumps], ids=['dict', 'json'])
_CREATION_PATHS = pytest.mark.parametrize(
    'planning_mode', [True, False], ids=['planning', 'curator'],
)


@_ENCODINGS
@_CREATION_PATHS
@pytest.mark.asyncio
async def test_submit_task_modules_carrier_returns_retired_key_modules_error(
    planning_mode, encode, real_task_stack, tmp_path,
):
    server, interceptor = real_task_stack
    root = str(tmp_path)

    result = await _submit_carrier_shaped(
        server, root, planning_mode, encode(_MODULES_CARRIER_METADATA),
    )

    assert result.get('error_type') == 'RetiredMetadataKey', f'got {result!r}'
    assert result['retired_key'] == 'modules'
    assert result['replacement_key'] == 'files'
    assert result['error']
    assert result['hint']
    assert 'ticket' not in result
    assert 'task_id' not in result
    assert await interceptor.get_statuses(root) == {}


@_ENCODINGS
@_CREATION_PATHS
@pytest.mark.asyncio
async def test_submit_task_without_modules_key_succeeds(
    planning_mode, encode, real_task_stack, tmp_path,
):
    """Paired positive: the rejected payload minus ``modules`` is accepted, so
    dropping the key is the whole fix."""
    server, interceptor = real_task_stack
    root = str(tmp_path)
    metadata = {k: v for k, v in _MODULES_CARRIER_METADATA.items() if k != 'modules'}

    result = await _submit_carrier_shaped(server, root, planning_mode, encode(metadata))

    assert 'error' not in result, f'got {result!r}'
    if planning_mode:
        assert result.get('status') == 'deferred', f'got {result!r}'
        persisted = (await interceptor.get_task(result['task_id'], root))['metadata']
        assert persisted['files'] == metadata['files']
        assert 'modules' not in persisted
    else:
        assert result['ticket'].startswith('tkt_'), f'got {result!r}'


@pytest.mark.asyncio
async def test_update_task_rewrite_of_existing_modules_carrier_is_not_rejected_by_retired_key_modules_error(
    real_task_stack, tmp_path,
):
    """Amendments re-write an existing carrier whole, so the update path must
    stay tolerant of the key it already holds."""
    from fused_memory.middleware.task_interceptor import interceptor_write_succeeded

    server, interceptor = real_task_stack
    root = str(tmp_path)
    task_id = await _seed_modules_carrier(interceptor, root)

    replaced = await server._tool_manager.call_tool(
        'update_task',
        {
            'id': task_id, 'project_root': root,
            'metadata': {'files': ['src/a.py'], 'modules': ['src'], 'note': 'rewritten'},
            'metadata_mode': 'replace',
        },
    )
    assert interceptor_write_succeeded(replaced), replaced

    merged = await server._tool_manager.call_tool(
        'update_task',
        {'id': task_id, 'project_root': root, 'metadata': {'note': 'amended'}},
    )
    assert interceptor_write_succeeded(merged), merged

    persisted = (await interceptor.get_task(task_id, root))['metadata']
    assert persisted['modules'] == ['src']
    assert persisted['note'] == 'amended'


@pytest.mark.asyncio
async def test_commit_planning_of_modules_carrier_is_not_rejected_by_retired_key_modules_error(
    real_task_stack, tmp_path,
):
    """A deferred historical carrier still commits: commit_planning releases
    existing rows and mints no new carrier."""
    server, interceptor = real_task_stack
    root = str(tmp_path)
    task_id = await _seed_modules_carrier(interceptor, root, status='deferred')

    result = await server._tool_manager.call_tool(
        'commit_planning', {'project_root': root, 'task_ids': task_id},
    )

    assert 'error' not in result, result
    assert await interceptor.get_statuses(root, ids=[task_id]) == {task_id: 'pending'}


# ---------------------------------------------------------------------------
# Simple-task files guard δ — simple_task_files_error at the MCP boundary (task 4524)
#
# The unit matrix lives in test_simple_task_files_guard.py. These drive the
# REAL stack: a complexity='simple' submission with no declared files is
# rejected on both creation paths and persists nothing, while declaring files
# (or not declaring simple) is accepted. Paths are UNOWNED by any project
# prefix so the interceptor's path-scope guard never answers first.
# ---------------------------------------------------------------------------


async def _submit_simple_shaped(server, root, planning_mode, metadata):
    """Submit the one payload the δ tests share, varying only metadata."""
    return await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Rename widget helper',
            'description': 'Rename the widget helper for clarity',
            'planning_mode': planning_mode,
            'metadata': metadata,
        },
    )


@pytest.mark.parametrize(
    'metadata',
    [{'complexity': 'simple'}, {'complexity': 'simple', 'files': []}, {'complexity': ' Simple '}],
    ids=['files-absent', 'files-empty', 'non-canonical-spelling'],
)
@_ENCODINGS
@_CREATION_PATHS
@pytest.mark.asyncio
async def test_submit_task_simple_without_files_returns_simple_task_files_error(
    planning_mode, encode, metadata, real_task_stack, tmp_path,
):
    server, interceptor = real_task_stack
    root = str(tmp_path)

    result = await _submit_simple_shaped(server, root, planning_mode, encode(metadata))

    assert result.get('error_type') == 'SimpleTaskFilesRequired', f'got {result!r}'
    assert result['required_key'] == 'files'
    assert result['error']
    assert result['hint']
    assert 'ticket' not in result
    assert 'task_id' not in result
    assert await interceptor.get_statuses(root) == {}


@_ENCODINGS
@_CREATION_PATHS
@pytest.mark.asyncio
async def test_submit_task_simple_with_files_succeeds(
    planning_mode, encode, real_task_stack, tmp_path,
):
    """Paired positive: the rejected payload plus ``files`` is accepted, so
    declaring the files is the whole fix."""
    server, interceptor = real_task_stack
    root = str(tmp_path)
    metadata = {'complexity': 'simple', 'files': ['widget/src/widget/app.py']}

    result = await _submit_simple_shaped(server, root, planning_mode, encode(metadata))

    assert 'error' not in result, f'got {result!r}'
    if planning_mode:
        assert result.get('status') == 'deferred', f'got {result!r}'
        persisted = (await interceptor.get_task(result['task_id'], root))['metadata']
        assert persisted['complexity'] == 'simple'
        assert persisted['files'] == metadata['files']
    else:
        assert result['ticket'].startswith('tkt_'), f'got {result!r}'


@pytest.mark.parametrize(
    'metadata', [{'complexity': 'full'}, {}], ids=['full', 'no-complexity'],
)
@_ENCODINGS
@_CREATION_PATHS
@pytest.mark.asyncio
async def test_submit_task_non_simple_without_files_is_not_rejected_by_simple_task_files_error(
    planning_mode, encode, metadata, real_task_stack, tmp_path,
):
    """A fileless full-path task stays legal: its architect derives scope."""
    server, _ = real_task_stack
    root = str(tmp_path)

    result = await _submit_simple_shaped(server, root, planning_mode, encode(metadata))

    assert 'error' not in result, f'got {result!r}'
    if planning_mode:
        assert result.get('status') == 'deferred', f'got {result!r}'
    else:
        assert result['ticket'].startswith('tkt_'), f'got {result!r}'


# ---------------------------------------------------------------------------
# Lock-charter guard γ — commit_planning wiring tests (step-7 RED / step-8 GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_commit_planning_rejects_directory_in_task_files(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning rejects atomically when any task has directory files."""
    # Task 42 has file-level files; task 43 has a directory → whole batch rejected.
    async def _get_task(tid, *args, **kwargs):
        if tid == '43':
            return {'id': '43', 'metadata': {'files': ['orchestrator/']}}
        return {'id': tid, 'metadata': {'files': ['a/b.rs']}}

    task_interceptor.get_task = AsyncMock(side_effect=_get_task)
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '42,43'},
    )

    assert result.get('error_type') == 'LockCharterViolation'
    # The offending task id must appear in the error message.
    assert '43' in result.get('error', '')
    # The offending directory path must appear in directory_paths.
    assert 'orchestrator/' in result.get('directory_paths', [])
    # set_task_status must NOT have been called (whole-batch atomic reject).
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_accepts_all_file_level_tasks(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning forwards when all tasks have file-level metadata.files."""
    task_interceptor.get_task = AsyncMock(
        return_value={'id': '7', 'metadata': {'files': ['src/main.py']}},
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7'},
    )

    assert result == {'success': True}
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_accepts_empty_files_list(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning accepts tasks with files=[] (defer-to-architect value)."""
    task_interceptor.get_task = AsyncMock(
        return_value={'id': '8', 'metadata': {'files': []}},
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '8'},
    )

    assert result == {'success': True}
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_early_rejection_paths_do_not_call_get_task(
    mcp_server_with_tasks, task_interceptor,
):
    """Early-rejection paths (invalid target/empty ids/ticket) skip get_task and set_task_status."""
    task_interceptor.get_task = AsyncMock()
    task_interceptor.set_task_status = AsyncMock()

    # Invalid target_status
    r1 = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7', 'target_status': 'in-progress'},
    )
    assert r1['error_type'] == 'ValidationError'

    # Empty ids
    r2 = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': ''},
    )
    assert r2['error_type'] == 'ValidationError'

    # Ticket id in batch
    r3 = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '42,tkt_abc'},
    )
    assert r3['error_type'] == 'ValidationError'

    task_interceptor.get_task.assert_not_called()
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_bad_task_id_returns_structured_error(
    mcp_server_with_tasks, task_interceptor,
):
    """commit_planning returns structured error dict when get_task raises (e.g. unknown id).

    Previously the guard loop ran OUTSIDE the try/except, so a TaskmasterError
    from get_task would escape and change the response shape.  Now the whole
    guard + set_task_status block is inside a single try/except, guaranteeing
    a consistent {'error', 'error_type'} response even for missing/invalid ids.
    """
    from unittest.mock import AsyncMock

    from fused_memory.backends.task_backend_errors import TaskmasterError

    task_interceptor.get_task = AsyncMock(
        side_effect=TaskmasterError('INVALID_TASK_ID', 'task not found: 99999'),
    )
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '99999'},
    )

    assert 'error' in result
    assert result.get('error_type') == 'TaskmasterError'
    task_interceptor.set_task_status.assert_not_called()


# ---------------------------------------------------------------------------
# commit_planning capability-manifest stamping (PRD γ, task 2578)
# ---------------------------------------------------------------------------

_FOO_PRD_SIDECAR_YAML = """\
prd: plans/foo-prd.md
schema_version: 1
tasks:
  - label: alpha
    task_id: null
    title: Producer alpha
    capabilities:
      - name: alpha_grep
        binding: 'grep for alpha marker'
        verdict: PASS
        delivered_check:
          kind: grep
          pattern: 'TODO(alpha)'
          expect: absent
          paths:
            - src/alpha.py
  - label: beta
    task_id: null
    title: Producer beta
    capabilities:
      - name: beta_script
        binding: 'run beta checker'
        verdict: PASS
        delivered_check:
          kind: script
          script: scripts/check_beta.sh
          args: []
          timeout_secs: 15
"""


@pytest.mark.asyncio
async def test_commit_planning_stamps_manifest_and_copies_delivered_checks(
    real_task_stack, tmp_path,
):
    """Boundary row 1: commit_planning stamps real task_ids into the
    capability-manifest sidecar and copies each label's MECHANICAL
    delivered_checks into the producer task's metadata.delivered_checks,
    while sibling metadata keys survive the merge-safe write (1827/1828)."""
    plans_dir = tmp_path / 'plans'
    plans_dir.mkdir()
    (plans_dir / 'foo-prd.md').write_text('# Foo PRD\n', encoding='utf-8')
    sidecar_path = plans_dir / 'foo-prd.capability-manifest.yaml'
    sidecar_path.write_text(_FOO_PRD_SIDECAR_YAML, encoding='utf-8')

    server, _interceptor = real_task_stack
    root = str(tmp_path)

    submit_alpha = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Producer alpha',
            'planning_mode': True,
            'metadata': {
                'files': ['src/alpha.py'],
                'prd_path': 'plans/foo-prd.md',
                'prd_task_label': 'alpha',
                'note': 'sibling-value-alpha',
            },
        },
    )
    submit_beta = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Producer beta',
            'planning_mode': True,
            'metadata': {
                'files': ['scripts/check_beta.sh'],
                'prd_path': 'plans/foo-prd.md',
                'prd_task_label': 'beta',
                'note': 'sibling-value-beta',
            },
        },
    )
    assert submit_alpha['status'] == 'deferred', f'got {submit_alpha!r}'
    assert submit_beta['status'] == 'deferred', f'got {submit_beta!r}'
    alpha_id = submit_alpha['task_id']
    beta_id = submit_beta['task_id']

    result = await server._tool_manager.call_tool(
        'commit_planning',
        {'project_root': root, 'task_ids': f'{alpha_id},{beta_id}'},
    )

    assert result['manifest_stamping'] == {
        'path': 'plans/foo-prd.capability-manifest.yaml',
        'stamped': ['alpha', 'beta'],
        'missing_labels': [],
        'errors': [],
    }
    assert 'manifest_stamping_action_required' not in result

    alpha_task = await server._tool_manager.call_tool(
        'get_task', {'id': alpha_id, 'project_root': root},
    )
    beta_task = await server._tool_manager.call_tool(
        'get_task', {'id': beta_id, 'project_root': root},
    )

    # Mechanical checks copied into metadata.delivered_checks.
    assert alpha_task['metadata']['delivered_checks'] == [
        {
            'name': 'alpha_grep',
            'kind': 'grep',
            'pattern': 'TODO(alpha)',
            'expect': 'absent',
            'paths': ['src/alpha.py'],
            'script': None,
            'args': [],
            'timeout_secs': None,
        },
    ]
    assert beta_task['metadata']['delivered_checks'] == [
        {
            'name': 'beta_script',
            'kind': 'script',
            'pattern': None,
            'expect': None,
            'paths': [],
            'script': 'scripts/check_beta.sh',
            'args': [],
            'timeout_secs': 15,
        },
    ]

    # Sibling metadata keys survive the merge-safe write.
    assert alpha_task['metadata']['prd_path'] == 'plans/foo-prd.md'
    assert alpha_task['metadata']['prd_task_label'] == 'alpha'
    assert alpha_task['metadata']['files'] == ['src/alpha.py']
    assert alpha_task['metadata']['human_decomposed'] is True
    assert alpha_task['metadata']['note'] == 'sibling-value-alpha'
    assert beta_task['metadata']['prd_path'] == 'plans/foo-prd.md'
    assert beta_task['metadata']['prd_task_label'] == 'beta'
    assert beta_task['metadata']['files'] == ['scripts/check_beta.sh']
    assert beta_task['metadata']['human_decomposed'] is True
    assert beta_task['metadata']['note'] == 'sibling-value-beta'

    # The status flip landed too (target_status defaults to 'pending').
    assert alpha_task['status'] == 'pending'
    assert beta_task['status'] == 'pending'

    # On-disk sidecar now carries the real int task_ids.
    reloaded = yaml.safe_load(sidecar_path.read_text(encoding='utf-8'))
    by_label = {t['label']: t['task_id'] for t in reloaded['tasks']}
    assert by_label == {'alpha': int(alpha_id), 'beta': int(beta_id)}


@pytest.mark.asyncio
async def test_commit_planning_surfaces_unlabeled_task_without_blocking_flip(
    real_task_stack, tmp_path,
):
    """A PRD-bound task whose label sits under a near-miss key never blocks
    the flip, but the response carries a top-level action list naming it.
    Repairing the key and re-running commit_planning on the now-pending task
    stamps the label and clears the action list."""
    plans_dir = tmp_path / 'plans'
    plans_dir.mkdir()
    sidecar_path = plans_dir / 'foo-prd.capability-manifest.yaml'
    sidecar_path.write_text(_FOO_PRD_SIDECAR_YAML, encoding='utf-8')

    server, _interceptor = real_task_stack
    root = str(tmp_path)

    submitted = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Producer alpha',
            'planning_mode': True,
            'metadata': {
                'files': ['src/alpha.py'],
                'prd_path': 'plans/foo-prd.md',
                'prd_label': 'alpha',
            },
        },
    )
    assert submitted['status'] == 'deferred', f'got {submitted!r}'
    task_id = submitted['task_id']

    result = await server._tool_manager.call_tool(
        'commit_planning', {'project_root': root, 'task_ids': task_id},
    )

    task = await server._tool_manager.call_tool(
        'get_task', {'id': task_id, 'project_root': root},
    )
    assert task['status'] == 'pending'
    assert result['manifest_stamping']['near_miss_keys'] == [
        {'task_id': task_id, 'key': 'prd_label', 'value': 'alpha', 'sidecar_label': 'alpha'},
    ]
    action = result['manifest_stamping_action_required']
    assert action
    assert any(task_id in line for line in action)

    await server._tool_manager.call_tool(
        'update_task',
        {'id': task_id, 'project_root': root, 'metadata': {'prd_task_label': 'alpha'}},
    )
    rerun = await server._tool_manager.call_tool(
        'commit_planning', {'project_root': root, 'task_ids': task_id},
    )

    assert rerun['manifest_stamping']['stamped'] == ['alpha']
    assert 'manifest_stamping_action_required' not in rerun
    reloaded = yaml.safe_load(sidecar_path.read_text(encoding='utf-8'))
    by_label = {t['label']: t['task_id'] for t in reloaded['tasks']}
    assert by_label == {'alpha': int(task_id), 'beta': None}


@pytest.mark.asyncio
async def test_commit_planning_legacy_response_byte_identical_without_prd_metadata(
    mcp_server_with_tasks, task_interceptor,
):
    """Boundary row 2: a pending commit whose tasks carry no prd_path/
    prd_task_label metadata (no capability-manifest involvement at all)
    leaves the response byte-identical to legacy — no manifest_stamping
    key — while set_task_status still runs normally."""
    task_interceptor.get_task = AsyncMock(
        return_value={'id': '7', 'metadata': {'files': ['src/main.py']}},
    )
    task_interceptor.set_task_status = AsyncMock(
        return_value={'success': True, 'results': []},
    )

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '7'},
    )

    assert result == {'success': True, 'results': []}
    assert 'manifest_stamping' not in result
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_malformed_sidecar_flip_proceeds_fail_soft(
    real_task_stack, tmp_path,
):
    """Boundary row 9: a malformed capability-manifest sidecar (fails the
    shared α-loader's validation — here a grep check missing `expect`)
    never strands the commit_planning status flip. The flip PROCEEDS to
    pending, the manifest_stamping report carries a non-empty errors list,
    and no metadata.delivered_checks is written."""
    plans_dir = tmp_path / 'plans'
    plans_dir.mkdir()
    sidecar_path = plans_dir / 'bad-prd.capability-manifest.yaml'
    sidecar_path.write_text(
        """\
prd: plans/bad-prd.md
schema_version: 1
tasks:
  - label: gamma
    task_id: null
    title: Broken task
    capabilities:
      - name: broken_check
        binding: 'grep for something'
        verdict: PASS
        delivered_check:
          kind: grep
          pattern: 'something'
""",
        encoding='utf-8',
    )

    server, _interceptor = real_task_stack
    root = str(tmp_path)

    submit_gamma = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Producer gamma',
            'planning_mode': True,
            'metadata': {
                'files': ['src/gamma.py'],
                'prd_path': 'plans/bad-prd.md',
                'prd_task_label': 'gamma',
            },
        },
    )
    assert submit_gamma['status'] == 'deferred', f'got {submit_gamma!r}'
    gamma_id = submit_gamma['task_id']

    result = await server._tool_manager.call_tool(
        'commit_planning',
        {'project_root': root, 'task_ids': gamma_id},
    )

    assert result['manifest_stamping']['path'] == 'plans/bad-prd.capability-manifest.yaml'
    assert result['manifest_stamping']['stamped'] == []
    assert len(result['manifest_stamping']['errors']) == 1

    gamma_task = await server._tool_manager.call_tool(
        'get_task', {'id': gamma_id, 'project_root': root},
    )
    # The flip PROCEEDED despite the malformed sidecar.
    assert gamma_task['status'] == 'pending'
    assert 'delivered_checks' not in gamma_task['metadata']


# ---------------------------------------------------------------------------
# commit_planning delivered_check POLARITY gate (task 3500, step-11 RED /
# step-12 GREEN)
#
# The invariant: a sound delivered_check FAILS at the authoring tree and
# PASSES once its producer lands. `commit_planning` runs BEFORE the task is
# implemented, so HEAD *is* the pre-task tree — a check that is already green
# here can never signal anything, and one that can never go green wedges its
# dependent forever (the measured 5799 -> 5919 wedge).
#
# Modelled on the lock-charter commit_planning exemplar above: same
# `mcp_server_with_tasks`/`task_interceptor` fixtures, same `get_task`
# side_effect shape, same `_tool_manager.call_tool` invocation, and the same
# all-or-nothing `set_task_status.assert_not_called()` assertion. The one
# addition is a REAL git repo — the gate greps a tree, so a synthetic
# `/project` root cannot exercise a verdict (it exercises the fail-open-on-
# infra path instead, which is step-13's business).
# ---------------------------------------------------------------------------

#: Token COMMITTED into the polarity fixture repo. An `expect='present'`
#: grep for it already matches at the authoring tree -> vacuous_present.
_POLARITY_COMMITTED_TOKEN = 'AlreadyLandedSymbol'
#: Token absent from the fixture repo. An `expect='present'` grep for it is
#: the healthy forward-looking majority case; an `expect='absent'` grep for
#: it is already satisfied -> vacuous_absent.
_POLARITY_FUTURE_TOKEN = 'NotYetWrittenSymbol'
#: Token committed into BOTH fixture files. An `expect='absent'` grep for it
#: is healthy under the 2x2 (it still matches, so it can go green) but is
#: over-broad relative to a task declaring only the seed file -> warn.
_POLARITY_WIDE_TOKEN = 'WidelyUsedSymbol'
_POLARITY_SEED_REL = 'src/seeded.py'
_POLARITY_OTHER_REL = 'src/other.py'


def _run_polarity_git(root, *args):
    subprocess.run(
        ['git', '-C', str(root), *args], check=True, capture_output=True, text=True,
    )


@pytest.fixture
def polarity_repo(tmp_path):
    """A real one-commit git repo whose tree contains _POLARITY_COMMITTED_TOKEN.

    Returns the repo root as a str, ready to pass as ``project_root`` — the
    autouse ``passthrough_main_checkout`` fixture makes ``resolve_main_checkout``
    the identity, so the path arrives at the gate unchanged.
    """
    root = tmp_path / 'polarity_repo'
    root.mkdir()
    subprocess.run(
        ['git', 'init', '-b', 'main', str(root)],
        check=True, capture_output=True, text=True,
    )
    _run_polarity_git(root, 'config', 'user.email', 'polarity-test@example.com')
    _run_polarity_git(root, 'config', 'user.name', 'Polarity Test')
    seed = root / _POLARITY_SEED_REL
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text(
        f'class {_POLARITY_COMMITTED_TOKEN}:\n'
        f'    pass\n'
        f'\n'
        f'{_POLARITY_WIDE_TOKEN} = 1\n',
        encoding='utf-8',
    )
    other = root / _POLARITY_OTHER_REL
    other.write_text(f'use({_POLARITY_WIDE_TOKEN})\n', encoding='utf-8')
    _run_polarity_git(root, 'add', _POLARITY_SEED_REL, _POLARITY_OTHER_REL)
    _run_polarity_git(root, 'commit', '-m', 'seed the authoring tree')
    return str(root)


def _grep_check(name, pattern, expect, paths=None):
    """A minimal metadata.delivered_checks entry."""
    return {
        'name': name,
        'kind': 'grep',
        'pattern': pattern,
        'expect': expect,
        'paths': list(paths or []),
    }


@pytest.mark.asyncio
async def test_commit_planning_rejects_vacuous_present_check(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """A check already green at the authoring tree rejects the WHOLE batch.

    The 5799 shape: the producer asserted ``expect=present`` for a pattern its
    own diff was scoped to REMOVE, so the pattern was necessarily present when
    the check was written — the check passed on day one, gated nothing, and its
    dependent dispatched as if unguarded.
    """
    async def _get_task(tid, *args, **kwargs):
        if tid == '43':
            return {
                'id': '43',
                'metadata': {
                    'files': [_POLARITY_SEED_REL],
                    'delivered_checks': [
                        _grep_check(
                            'seeded-symbol-present',
                            _POLARITY_COMMITTED_TOKEN,
                            'present',
                            [_POLARITY_SEED_REL],
                        ),
                    ],
                },
            }
        return {'id': tid, 'metadata': {'files': ['a/b.py']}}

    task_interceptor.get_task = AsyncMock(side_effect=_get_task)
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '42,43'},
    )

    assert result.get('error_type') == 'DeliveredCheckPolarityViolation'
    # The offending task id and check name must both be in the error message.
    assert '43' in result.get('error', '')
    assert 'seeded-symbol-present' in result.get('error', '')
    codes = [c['code'] for c in result.get('checks', [])]
    assert codes == ['vacuous_present'], f'got {result.get("checks")!r}'
    # All-or-nothing: the gate runs BEFORE the flip, exactly like lock-charter.
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_rejects_vacuous_absent_check(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """The symmetric cell: expect='absent' for a pattern already absent."""
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '44',
            'metadata': {
                'files': [_POLARITY_SEED_REL],
                'delivered_checks': [
                    _grep_check(
                        'future-symbol-gone', _POLARITY_FUTURE_TOKEN, 'absent',
                    ),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '44'},
    )

    assert result.get('error_type') == 'DeliveredCheckPolarityViolation'
    assert '44' in result.get('error', '')
    codes = [c['code'] for c in result.get('checks', [])]
    assert codes == ['vacuous_absent'], f'got {result.get("checks")!r}'
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_rejects_a_check_naming_a_declared_file(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """MODE 3 as task 3536 measured it: the pattern is the name of a file the
    task declares but has not created, so only metadata.files reveals it."""
    declared = 'tests/test_zeta_strand.py'
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '46',
            'metadata': {
                'files': [declared],
                'delivered_checks': [
                    _grep_check('strand-suite-exists', 'test_zeta_strand', 'present', ['tests/']),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '46'},
    )

    assert result.get('error_type') == 'DeliveredCheckPolarityViolation'
    assert [c['code'] for c in result.get('checks', [])] == ['filename_shaped']
    assert declared in result['checks'][0]['message']
    task_interceptor.set_task_status.assert_not_called()


@pytest.mark.asyncio
async def test_commit_planning_accepts_forward_looking_present_check(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """The healthy MAJORITY case commits normally and reports no polarity error.

    An ``expect='present'`` grep for a symbol the producer has not written yet
    fails at the authoring tree and passes once it lands — a 0->N transition,
    which is exactly what a dep-gate is for. The gate must be invisible here.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '45',
            'metadata': {
                'files': [_POLARITY_SEED_REL],
                'delivered_checks': [
                    _grep_check(
                        'new-symbol-present', _POLARITY_FUTURE_TOKEN, 'present',
                    ),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '45'},
    )

    assert result.get('error_type') != 'DeliveredCheckPolarityViolation'
    assert result == {'success': True}
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_lock_charter_still_wins_over_polarity(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """When one task violates BOTH gates, lock-charter is the reported one.

    Ordering assertion: the polarity lint is layered AFTER the existing
    directory-lock scan inside the same loop, so the new gate can never mask
    the one already in place.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '46',
            'metadata': {
                'files': ['orchestrator/'],
                'delivered_checks': [
                    _grep_check(
                        'seeded-symbol-present',
                        _POLARITY_COMMITTED_TOKEN,
                        'present',
                    ),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock()

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '46'},
    )

    assert result.get('error_type') == 'LockCharterViolation'
    assert 'orchestrator/' in result.get('directory_paths', [])
    task_interceptor.set_task_status.assert_not_called()


# ---------------------------------------------------------------------------
# commit_planning polarity gate — SCOPING, fail-open-on-infra, and
# response-shape stability (task 3500, step-13 RED / step-14 GREEN)
#
# These are the properties that keep the rest of this file green. The gate is
# fail-closed on a VERDICT and fail-open on INFRASTRUCTURE: an unevaluable
# check must degrade toward the pre-gate status quo (task commits, dependent
# dispatches ungated) and be LOUDLY reported, never toward the wedge the gate
# exists to prevent, and never toward a silent pass.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_commit_planning_polarity_fails_open_on_non_git_root(
    mcp_server_with_tasks, task_interceptor,
):
    """A non-git project_root reports 'errored', it does not reject.

    `/project` (and `real_task_stack`'s bare tmp_path) are not git trees, so
    the lint cannot reach a verdict there. Blocking would redden this whole
    file and would halt planning on any non-git root; silently passing would
    make an availability failure read as a clean bill of health. The third
    option — report it and commit — is the only one that is both.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '50',
            'metadata': {
                'files': ['src/seeded.py'],
                'delivered_checks': [
                    _grep_check('unevaluable-check', 'AnySymbol', 'present'),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': '/project', 'task_ids': '50'},
    )

    assert result.get('error_type') != 'DeliveredCheckPolarityViolation'
    task_interceptor.set_task_status.assert_called_once()
    warnings = result.get('delivered_check_warnings')
    assert warnings, f'an unevaluable check must be REPORTED, got {result!r}'
    assert [w['severity'] for w in warnings] == ['errored']
    assert warnings[0]['name'] == 'unevaluable-check'
    assert warnings[0]['task_id'] == '50'


@pytest.mark.asyncio
@pytest.mark.parametrize('target_status', ['cancelled', 'deferred'])
async def test_commit_planning_polarity_gate_is_pending_scoped(
    mcp_server_with_tasks, task_interceptor, polarity_repo, target_status,
):
    """A reject-tier batch still commits at a non-'pending' target status.

    `pending` is the only status that releases a task for scheduling, and so
    the only one at which its delivered_checks begin gating dependents.
    Gating a `cancelled`/`deferred` commit would block cleanup of exactly the
    mis-authored batch the author is trying to discard.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '51',
            'metadata': {
                'files': [_POLARITY_SEED_REL],
                'delivered_checks': [
                    _grep_check(
                        'seeded-symbol-present',
                        _POLARITY_COMMITTED_TOKEN,
                        'present',
                        [_POLARITY_SEED_REL],
                    ),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {
            'project_root': polarity_repo,
            'task_ids': '51',
            'target_status': target_status,
        },
    )

    assert result.get('error_type') != 'DeliveredCheckPolarityViolation'
    task_interceptor.set_task_status.assert_called_once()


@pytest.mark.asyncio
async def test_commit_planning_reports_absent_overbroad_as_warning(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """An over-broad expect='absent' check commits AND is reported.

    MODE 2 is genuinely undecidable at authoring time — task 3534's pattern
    legitimately matched inside the very file it owned — so on a hard gate a
    false reject costs more than a missed catch. It lands as a warn.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '52',
            'metadata': {
                # Declares ONLY the seed file, but the pattern also matches
                # src/other.py, which this task does not own.
                'files': [_POLARITY_SEED_REL],
                'delivered_checks': [
                    _grep_check('wide-symbol-gone', _POLARITY_WIDE_TOKEN, 'absent'),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '52'},
    )

    assert result.get('error_type') != 'DeliveredCheckPolarityViolation'
    task_interceptor.set_task_status.assert_called_once()
    warnings = result.get('delivered_check_warnings')
    assert warnings, f'an over-broad absent check must be reported, got {result!r}'
    assert [(w['name'], w['code'], w['severity']) for w in warnings] == [
        ('wide-symbol-gone', 'absent_overbroad', 'warn'),
    ]


@pytest.mark.asyncio
async def test_commit_planning_clean_batch_response_is_byte_identical(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """A clean batch's response gains NO new key.

    `delivered_check_warnings` is attached only when non-empty, following the
    precedent `manifest_stamping` already sets — the exact
    `result == {'success': True}` assertions elsewhere in this file depend on
    it.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={
            'id': '53',
            'metadata': {
                'files': [_POLARITY_SEED_REL],
                'delivered_checks': [
                    _grep_check(
                        'new-symbol-present',
                        _POLARITY_FUTURE_TOKEN,
                        'present',
                        [_POLARITY_SEED_REL],
                    ),
                ],
            },
        },
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '53'},
    )

    assert result == {'success': True}
    assert 'delivered_check_warnings' not in result


@pytest.mark.asyncio
async def test_commit_planning_polarity_gate_tolerates_malformed_metadata(
    mcp_server_with_tasks, task_interceptor, polarity_repo,
):
    """An unparseable metadata JSON string commits normally and never crashes.

    Benign-absent: an unreadable blob means "no checks to lint" here. A gate
    that raised on a metadata shape it was not built to catch would take down
    planning for a defect it does not even diagnose.
    """
    task_interceptor.get_task = AsyncMock(
        return_value={'id': '54', 'metadata': '{not valid json'},
    )
    task_interceptor.set_task_status = AsyncMock(return_value={'success': True})

    result = await mcp_server_with_tasks._tool_manager.call_tool(
        'commit_planning',
        {'project_root': polarity_repo, 'task_ids': '54'},
    )

    assert result == {'success': True}
    assert 'delivered_check_warnings' not in result
    task_interceptor.set_task_status.assert_called_once()


# ---------------------------------------------------------------------------
# client_op_id wire-forwarding (task 2712)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('tool_name, method, extra_args', [
    ('update_task', 'update_task', {}),
    ('set_task_status', 'set_task_status', {'status': 'in-progress'}),
    ('add_dependency', 'add_dependency', {'depends_on': '5'}),
    ('remove_dependency', 'remove_dependency', {'depends_on': '5'}),
])
async def test_client_op_id_forwarded_to_interceptor(
    tool_name, method, extra_args, mcp_server_with_tasks, task_interceptor,
):
    """A supplied client_op_id is forwarded verbatim to the matching
    interceptor method (task 2712)."""
    args = {'id': '1', 'project_root': '/project', 'client_op_id': 'op-xyz', **extra_args}
    await mcp_server_with_tasks._tool_manager.call_tool(tool_name, args)

    getattr(task_interceptor, method).assert_called_once()
    kwargs = getattr(task_interceptor, method).call_args.kwargs
    assert kwargs['client_op_id'] == 'op-xyz', (
        f'{tool_name} must forward client_op_id; got {kwargs.get("client_op_id")!r}'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('tool_name, method, extra_args', [
    ('update_task', 'update_task', {}),
    ('set_task_status', 'set_task_status', {'status': 'in-progress'}),
    ('add_dependency', 'add_dependency', {'depends_on': '5'}),
    ('remove_dependency', 'remove_dependency', {'depends_on': '5'}),
])
async def test_client_op_id_defaults_to_none_when_omitted(
    tool_name, method, extra_args, mcp_server_with_tasks, task_interceptor,
):
    """Omitting client_op_id forwards client_op_id=None — byte-identical to
    today's behavior."""
    args = {'id': '1', 'project_root': '/project', **extra_args}
    await mcp_server_with_tasks._tool_manager.call_tool(tool_name, args)

    getattr(task_interceptor, method).assert_called_once()
    kwargs = getattr(task_interceptor, method).call_args.kwargs
    assert kwargs['client_op_id'] is None, (
        f'{tool_name} must forward client_op_id=None when omitted; '
        f'got {kwargs.get("client_op_id")!r}'
    )


# ------------------------------------------------------------------
# submit_task cross-project provenance stamp (task 4868)
#
# A reconciliation run of one project filing into another names its origin
# through the run its _causation_id carries; the boundary stamps
# metadata.filed_from_project and opens the description with a line naming
# both projects, so the filing never reads as the target project's own
# (the task-3057 defect).
# ------------------------------------------------------------------

_RECON_STARTED_AT = '2026-12-05T00:00:00+00:00'
_REIFY_RECON_PROSE = 'Filed by reify reconciliation Stage 2 (run run-reify) from Stage 1 finding f-1'
_STAMP_KNOWN = {'dark_factory': '/srv/dark-factory', 'reify': '/srv/reify'}


@pytest.mark.asyncio
async def test_submit_task_stamps_another_projects_recon_filing_end_to_end(
    real_task_stack, tmp_path,
):
    _server, interceptor = real_task_stack
    root = str(tmp_path)
    harness_dir = tmp_path / 'recon'
    harness_dir.mkdir()
    registry = ActiveRunRegistry()

    async with open_harness(harness_dir, taskmaster=None, active_runs=registry) as harness:
        server = create_mcp_server(
            AsyncMock(),
            task_interceptor=interceptor,
            reconciliation_harness=harness,
            known_projects={'dark_factory': root, 'reify': '/srv/reify'},
        )
        with registry.track('run-reify', 'reify', _RECON_STARTED_AT):
            submitted = await server._tool_manager.call_tool(
                'submit_task',
                {
                    'project_root': root,
                    'planning_mode': True,
                    'agent_id': 'recon-stage-task_knowledge_sync',
                    'title': 'T',
                    'description': _REIFY_RECON_PROSE,
                    'metadata': {'_causation_id': 'run-reify', 'execution_class': 'code_tdd'},
                },
            )

    assert submitted.get('status') == 'deferred', f'got {submitted!r}'
    task = await interceptor.get_task(submitted['task_id'], root)
    assert task['description'] == (
        cross_project_line('reify', 'dark_factory') + '\n\n' + _REIFY_RECON_PROSE
    )
    assert task['metadata'][FILED_FROM_PROJECT_KEY] == 'reify'


@pytest.mark.asyncio
async def test_submit_task_forwards_a_recon_filing_into_its_own_project_unchanged(
    task_interceptor, tmp_path,
):
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    registry = ActiveRunRegistry()

    async with open_harness(tmp_path, taskmaster=None, active_runs=registry) as harness:
        server = create_mcp_server(
            AsyncMock(),
            task_interceptor=task_interceptor,
            reconciliation_harness=harness,
            known_projects=_STAMP_KNOWN,
        )
        with registry.track('run-df', 'dark_factory', _RECON_STARTED_AT):
            result = await server._tool_manager.call_tool(
                'submit_task',
                {
                    'project_root': _STAMP_KNOWN['dark_factory'],
                    'agent_id': 'recon-stage-task_knowledge_sync',
                    'title': 'T',
                    'description': 'Own work',
                    'metadata': {'_causation_id': 'run-df', 'execution_class': 'code_tdd'},
                },
            )

    assert 'error' not in result, f'got {result!r}'
    kwargs = task_interceptor.submit_task.call_args.kwargs
    assert kwargs['description'] == 'Own work'
    assert FILED_FROM_PROJECT_KEY not in kwargs['metadata']


@pytest.mark.asyncio
async def test_submit_task_without_reconciliation_stamps_a_declared_origin(task_interceptor):
    task_interceptor.submit_task = AsyncMock(return_value={'ticket': 'tkt_x'})
    server = create_mcp_server(
        AsyncMock(), task_interceptor=task_interceptor, known_projects=_STAMP_KNOWN,
    )

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': _STAMP_KNOWN['dark_factory'],
            'agent_id': 'claude-interactive',
            'title': 'T',
            'description': 'Work from reify',
            'metadata': {FILED_FROM_PROJECT_KEY: 'reify'},
        },
    )

    assert 'error' not in result, f'got {result!r}'
    kwargs = task_interceptor.submit_task.call_args.kwargs
    assert kwargs['description'] == (
        cross_project_line('reify', 'dark_factory') + '\n\nWork from reify'
    )
    assert kwargs['metadata'][FILED_FROM_PROJECT_KEY] == 'reify'
