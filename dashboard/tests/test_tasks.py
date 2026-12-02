"""Unit tests for dashboard.data.tasks._shape_task and fetch_external_statuses.

Focus: the field-mapping contract at the MCP→dashboard boundary and the
fetch_external_statuses short-circuit + fail-safe semantics.
"""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

from dashboard.data.tasks import DEFAULT_PER_CALL_TIMEOUT, _shape_task

# ---------------------------------------------------------------------------
# updated_at preservation (step-1/step-2)
# ---------------------------------------------------------------------------


def test_shape_task_preserves_updated_at():
    """_shape_task must carry MCP 'updatedAt' through as 'updated_at'."""
    raw = {
        'id': '7',
        'title': 'my task',
        'status': 'done',
        'updatedAt': '2026-05-29T10:00:00+00:00',
        'dependencies': [],
        'metadata': {},
    }
    shaped = _shape_task(raw)
    assert shaped is not None
    assert shaped['updated_at'] == '2026-05-29T10:00:00+00:00'


def test_shape_task_updated_at_none_when_absent():
    """updated_at must be None (not KeyError) when updatedAt is missing."""
    raw = {
        'id': '8',
        'title': 'other task',
        'status': 'pending',
        'dependencies': [],
        'metadata': {},
    }
    shaped = _shape_task(raw)
    assert shaped is not None
    # Must be present in the dict with value None (not missing key)
    assert 'updated_at' in shaped
    assert shaped['updated_at'] is None


def test_shape_task_updated_at_none_when_explicitly_null():
    """updated_at must be None when updatedAt is explicitly None."""
    raw = {
        'id': '9',
        'title': 'null task',
        'status': 'in-progress',
        'updatedAt': None,
        'dependencies': [],
        'metadata': {},
    }
    shaped = _shape_task(raw)
    assert shaped is not None
    assert shaped['updated_at'] is None


# ---------------------------------------------------------------------------
# Existing invariants: id coercion, None on invalid id
# ---------------------------------------------------------------------------


def test_shape_task_coerces_string_id_to_int():
    raw = {'id': '42', 'title': 'x', 'status': 'pending', 'dependencies': []}
    shaped = _shape_task(raw)
    assert shaped is not None
    assert shaped['id'] == 42


def test_shape_task_returns_none_on_missing_id():
    assert _shape_task({'title': 'no id', 'status': 'pending'}) is None


def test_shape_task_returns_none_on_non_numeric_id():
    assert _shape_task({'id': 'abc', 'title': 'bad id', 'status': 'pending'}) is None


def test_shape_task_drops_description_and_details():
    """Rows carry no prose: the Task Detail pane and the Escalations drawer fetch their own."""
    raw = {
        'id': '12',
        'title': 'x',
        'status': 'pending',
        'description': 'the escalation drawer fetches this',
        'details': 'implementation notes ' * 500,
    }
    shaped = _shape_task(raw)
    assert shaped is not None
    assert 'description' not in shaped
    assert 'details' not in shaped


# ---------------------------------------------------------------------------
# fetch_external_statuses (step-3 / step-4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_external_statuses_empty_deps_short_circuits(dummy_config):
    """fetch_external_statuses(deps=[]) returns {} immediately without any MCP call."""
    from dashboard.data.tasks import fetch_external_statuses

    called = []

    async def _fail_if_called(*args, **kwargs):
        called.append(args)
        raise AssertionError('mcp_tool_call must not be called when deps=[]')

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_fail_if_called):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, [])

    assert result == {}
    assert called == [], 'mcp_tool_call must not be invoked for empty deps'


@pytest.mark.asyncio
async def test_fetch_external_statuses_returns_bare_status_map(dummy_config):
    """fetch_external_statuses returns the BARE {dep: status} map on success."""
    from dashboard.data.tasks import fetch_external_statuses

    bare_map = {'dark_factory:13': 'done', 'reify:8': 'unknown_task'}

    async def _fake_mcp(client, url, tool, args):
        assert tool == 'get_external_statuses'
        assert args == {'deps': ['dark_factory:13', 'reify:8']}
        return bare_map

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_fake_mcp):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(
                client, dummy_config, ['dark_factory:13', 'reify:8']
            )

    assert result == {'dark_factory:13': 'done', 'reify:8': 'unknown_task'}


@pytest.mark.asyncio
async def test_fetch_external_statuses_returns_empty_on_connect_error(dummy_config):
    """fetch_external_statuses returns the offline marker on ConnectError (all URLs exhausted)."""
    from dashboard.data.tasks import fetch_external_statuses

    async def _raise_connect(*args, **kwargs):
        raise httpx.ConnectError('refused')

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_raise_connect):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, ['dark_factory:13'])

    assert result.get('offline') is True
    assert result.get('error')


@pytest.mark.asyncio
async def test_fetch_external_statuses_returns_empty_on_non_dict_result(dummy_config):
    """fetch_external_statuses returns the offline marker if MCP returns a non-dict (all URLs exhausted)."""
    from dashboard.data.tasks import fetch_external_statuses

    async def _bad_result(*args, **kwargs):
        return ['not', 'a', 'dict']

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_bad_result):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, ['dark_factory:13'])

    assert result.get('offline') is True
    assert result.get('error')


@pytest.mark.asyncio
async def test_fetch_external_statuses_failover_on_error_dict(two_url_config):
    """fetch_external_statuses continues to the next URL when the first returns an error dict.

    Multi-server failover must not be silently lost when mcp_tool_call returns a
    structured error (e.g. {'error': '...'}). The second URL succeeds and its map
    is returned.
    """
    from dashboard.data.tasks import fetch_external_statuses

    good_map = {'dark_factory:13': 'done'}
    calls: list[str] = []

    async def _two_urls(client, url, tool, args):
        calls.append(url)
        if url == two_url_config.fused_memory_urls[0]:
            return {'error': 'server overloaded'}
        return good_map

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_two_urls):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, two_url_config, ['dark_factory:13'])

    assert result == good_map, 'should fall through to second URL on error dict'
    assert len(calls) == 2, 'both URLs should have been tried'


@pytest.mark.asyncio
async def test_fetch_external_statuses_failover_on_empty_dict(two_url_config):
    """fetch_external_statuses continues to the next URL when the first returns an empty dict.

    An empty {} result (e.g. from a parse failure) is a soft failure and should
    trigger multi-server failover rather than returning an empty map prematurely.
    """
    from dashboard.data.tasks import fetch_external_statuses

    good_map = {'dark_factory:13': 'in-progress'}
    calls: list[str] = []

    async def _two_urls(client, url, tool, args):
        calls.append(url)
        if url == two_url_config.fused_memory_urls[0]:
            return {}  # empty — soft failure
        return good_map

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_two_urls):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, two_url_config, ['dark_factory:13'])

    assert result == good_map, 'should fall through to second URL on empty dict'
    assert len(calls) == 2, 'both URLs should have been tried'


@pytest.mark.asyncio
async def test_fetch_external_statuses_returns_offline_marker_on_connect_error(dummy_config):
    """fetch_external_statuses must return {'offline':True,'error':...} when ALL URLs fail.

    Fails today because the all-fail path returns {}, indistinguishable from empty deps.
    """
    from dashboard.data.tasks import fetch_external_statuses

    async def _raise_connect(*args, **kwargs):
        raise httpx.ConnectError('refused')

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_raise_connect):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, ['dark_factory:13'])

    assert result.get('offline') is True, f'expected offline=True, got: {result}'
    assert result.get('error'), f'expected non-empty error string, got: {result}'


@pytest.mark.asyncio
async def test_fetch_external_statuses_returns_offline_marker_on_all_non_dict(dummy_config):
    """fetch_external_statuses must return offline marker when all URLs return non-dicts.

    Fails today because non-dict results just continue to the empty {} fallback.
    """
    from dashboard.data.tasks import fetch_external_statuses

    async def _bad_result(*args, **kwargs):
        return ['not', 'a', 'dict']

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_bad_result):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, ['dark_factory:13'])

    assert result.get('offline') is True, f'expected offline=True, got: {result}'
    assert result.get('error'), f'expected non-empty error string, got: {result}'


@pytest.mark.asyncio
async def test_fetch_external_statuses_empty_deps_still_returns_empty_dict(dummy_config):
    """Empty deps must still return {} (benign short-circuit), NOT the offline marker."""
    from dashboard.data.tasks import fetch_external_statuses

    with patch('dashboard.data.tasks.mcp_tool_call', side_effect=AssertionError('should not be called')):
        async with httpx.AsyncClient() as client:
            result = await fetch_external_statuses(client, dummy_config, [])

    assert result == {}, f'empty deps must return {{}}, got: {result}'


# ---------------------------------------------------------------------------
# fetch_status_counts: the census's count read (task 9310). The reply's shape
# is checked HERE, at the boundary, so a malformed answer fails over to the
# next url instead of reaching census_from_counts as data.
# ---------------------------------------------------------------------------


class TestFetchStatusCounts:
    async def test_one_call_carries_the_root_and_the_timeout(self, dummy_config, tmp_path):
        from dashboard.data.tasks import fetch_status_counts

        calls: list[tuple[str, dict, dict]] = []

        async def _fake(client, url, tool, args, **kwargs):
            calls.append((tool, args, kwargs))
            return {'counts': {'pending': 2, 'done': 3}, 'total': 5}

        with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_fake):
            async with httpx.AsyncClient() as client:
                result = await fetch_status_counts(
                    client, dummy_config, tmp_path / 'proj', timeout=DEFAULT_PER_CALL_TIMEOUT,
                )

        assert calls == [
            ('get_status_counts', {'project_root': str(tmp_path / 'proj')}, {'timeout': DEFAULT_PER_CALL_TIMEOUT}),
        ]
        assert dict(result) == {'pending': 2, 'done': 3}

    async def test_the_answer_is_never_the_dict_offline_marker(self, dummy_config):
        """task_snapshot._bounded tells success from failure by ``isinstance(dict)``."""
        from dashboard.data.tasks import fetch_status_counts

        async def _fake(client, url, tool, args, **kwargs):
            return {'counts': {}, 'total': 0}

        with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_fake):
            async with httpx.AsyncClient() as client:
                result = await fetch_status_counts(
                    client, dummy_config, '/p', timeout=DEFAULT_PER_CALL_TIMEOUT,
                )

        assert not isinstance(result, dict)
        assert dict(result) == {}

    @pytest.mark.parametrize('reply', [
        pytest.param({'error': 'no such project'}, id='structured-error'),
        pytest.param({'counts': {'done': -1}, 'total': -1}, id='negative-count'),
        pytest.param({'counts': {'done': '3'}, 'total': 3}, id='string-count'),
        pytest.param({'counts': {'done': True}, 'total': 1}, id='bool-count'),
        pytest.param({'counts': {7: 3}, 'total': 3}, id='non-str-status'),
        pytest.param({'counts': [['done', 3]], 'total': 3}, id='non-mapping-counts'),
        pytest.param({'counts': {'done': 3, 'pending': 1}, 'total': 5}, id='total-mismatch'),
        pytest.param({'counts': {'done': 3}}, id='no-total'),
    ])
    async def test_a_malformed_reply_fails_over_to_the_next_url(self, two_url_config, reply):
        from dashboard.data.tasks import fetch_status_counts

        good = {'counts': {'pending': 4}, 'total': 4}
        calls: list[str] = []

        async def _two_urls(client, url, tool, args, **kwargs):
            calls.append(url)
            return reply if url == two_url_config.fused_memory_urls[0] else good

        with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_two_urls):
            async with httpx.AsyncClient() as client:
                result = await fetch_status_counts(
                    client, two_url_config, '/p', timeout=DEFAULT_PER_CALL_TIMEOUT,
                )

        assert dict(result) == {'pending': 4}
        assert calls == list(two_url_config.fused_memory_urls)

    async def test_every_url_failing_returns_the_offline_marker_naming_each(
        self, two_url_config,
    ):
        from dashboard.data.tasks import fetch_status_counts

        async def _broken(client, url, tool, args, **kwargs):
            if url == two_url_config.fused_memory_urls[0]:
                raise httpx.ConnectError('refused')
            return {'error': 'database is locked'}

        with patch('dashboard.data.tasks.mcp_tool_call', side_effect=_broken):
            async with httpx.AsyncClient() as client:
                result = await fetch_status_counts(
                    client, two_url_config, '/p', timeout=DEFAULT_PER_CALL_TIMEOUT,
                )

        assert isinstance(result, dict)
        assert result.get('offline') is True
        error = result['error']
        assert isinstance(error, str)
        assert 'refused' in error
        assert 'database is locked' in error
