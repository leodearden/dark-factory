"""Tests for dashboard.data.memory — MCP session-based memory health metrics."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from _dashboard_helpers import (
    cold_session_responses,
    mcp_init_response,
    mcp_notify_response,
    mcp_sse_tool_response,
    mcp_tool_response,
)
from shared.mcp_post import MCP_POST_HEADERS, mcp_endpoint_url
from shared.testing_virtual_clock import virtual_clock_test
from shared.write_queue_statuses import CLAIMABLE, WriteQueueStatus

from dashboard.data.datum import Datum, DatumState, unknown_datum, validate_datum
from dashboard.data.memory import get_curator_state

pytestmark = pytest.mark.medium


class _SessionAwareHandler:
    """Mock handler that responds to initialize, notify, and tools/call.

    The one mock MCP server for this module — every failure shape is a knob
    here rather than a separate handler class, because each such class
    re-implements this same initialize / notifications / tools-call dispatch
    and a drifted copy makes a test pass for the wrong reason.

    The failure knobs model three distinct server states:

    - ``fail_port`` — the server is DOWN: every request to that port raises
      ``ConnectError`` before dispatch.
    - ``error_on_all`` / ``error_on_tool`` / ``error_status`` — the server is
      up and answering badly (a raised transport error, or an HTTP error
      status on the ``tools/call``).
    - ``hang_port`` / ``hang_always`` — the server is UP and SILENT: the
      handshake completes, then ``tools/call`` parks on a never-set
      ``asyncio.Event`` forever. This is the shape a per-HTTP-request budget
      cannot bound, and the one that used to wedge a cached session or park an
      aggregating loop before it reached the remaining urls.

    ``make_raw_tool_response`` is the framing knob: a factory for a finished
    ``httpx.Response`` (an SSE-framed or malformed reply), called afresh on
    every ``tools/call`` and returned verbatim in place of wrapping the
    ``tool_response`` dict in the default JSON envelope.

    ``__call__`` is ``async`` for the sake of that last knob:
    ``httpx.MockTransport.handle_async_request`` awaits a handler that returns
    an awaitable, so parking here parks the post exactly as a silent server
    would. (It accepts sync handlers too, which is why this used to be a plain
    ``def``; the async form is a superset for every async-client test here.)
    """

    def __init__(self, tool_response: dict | None = None, *, error_status: int | None = None,
                 error_on_tool: Exception | None = None, error_on_all: Exception | None = None,
                 fail_port: int | None = None,
                 hang_port: int | None = None, hang_always: bool = False,
                 make_raw_tool_response: Callable[[], httpx.Response] | None = None):
        self.tool_response = tool_response or {}
        self.make_raw_tool_response = make_raw_tool_response
        self.error_status = error_status
        self.error_on_tool = error_on_tool
        self.error_on_all = error_on_all
        self.fail_port = fail_port
        self.hang_port = hang_port
        self.hang_always = hang_always
        self._never = asyncio.Event()
        self.calls: list[dict] = []
        self.ports_seen: set[int] = set()

    @property
    def tool_calls(self) -> int:
        """How many ``tools/call`` requests reached dispatch — hung ones included.

        Derived from ``calls`` rather than counted separately so the two can
        never disagree; the hang below parks *after* the body is recorded.
        """
        return sum(1 for c in self.calls if c.get('method') == 'tools/call')

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Dispatch a mock HTTP request.

        `ports_seen` records every attempted port, including those that raise
        ConnectError via `fail_port`. `calls` only records requests that pass
        all pre-dispatch guards (fail_port check, error_on_all check, and body
        parsing); it is therefore empty when an early-exit path fires.
        """
        port = request.url.port
        assert port is not None, f'Request to {request.url} has no port'
        self.ports_seen.add(port)

        if self.fail_port is not None and port == self.fail_port:
            raise httpx.ConnectError('refused')

        if self.error_on_all:
            raise self.error_on_all

        body = json.loads(request.content)
        method = body.get('method', '')
        request_id = body.get('id', 1)
        self.calls.append(body)

        if method == 'initialize':
            return mcp_init_response(request_id)

        if method.startswith('notifications/'):
            return mcp_notify_response()

        # tools/call
        if self.error_on_tool:
            raise self.error_on_tool
        if self.error_status:
            return httpx.Response(self.error_status, text='Server Error')
        if self.hang_always or (self.hang_port is not None and port == self.hang_port):
            # Deliberately AFTER the handshake branches above: a silent server
            # still completes initialize/notify, which is what makes the
            # session cache-able — and therefore wedge-able.
            await self._never.wait()
            raise AssertionError('unreachable')  # pragma: no cover
        if self.make_raw_tool_response is not None:
            return self.make_raw_tool_response()
        return mcp_tool_response(self.tool_response, request_id)


class TestSessionAwareHandler:
    """Unit tests for _SessionAwareHandler port-tracking behaviour.

    These drive ``__call__`` directly rather than through a transport, so each
    is ``async`` and awaits it — the handler is a coroutine function so that
    ``hang_port``/``hang_always`` can park a post (see its docstring).
    """

    def _init_request(self, port: int = 9001) -> httpx.Request:
        """Build a minimal JSON-RPC initialize request targeting *port*."""
        body = json.dumps(
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'}
        ).encode()
        return httpx.Request('POST', f'http://localhost:{port}/mcp', content=body)

    def test_ports_seen_initializes_empty(self):
        """Handler initializes with an empty ports_seen set."""
        handler = _SessionAwareHandler({'ok': True})
        assert handler.ports_seen == set()

    async def test_ports_seen_after_request(self):
        """After a request to port 9001, ports_seen contains 9001."""
        handler = _SessionAwareHandler({'ok': True})
        await handler(self._init_request(9001))
        assert 9001 in handler.ports_seen

    async def test_calls_populated_for_successful_request(self):
        """handler.calls is populated after a successful request."""
        handler = _SessionAwareHandler({'ok': True})
        await handler(self._init_request(9001))
        assert len(handler.calls) == 1
        assert handler.calls[0]['method'] == 'initialize'

    async def test_fail_port_raises_connect_error(self):
        """Request to fail_port raises httpx.ConnectError."""
        handler = _SessionAwareHandler({'ok': True}, fail_port=9000)
        with pytest.raises(httpx.ConnectError):
            await handler(self._init_request(9000))

    async def test_fail_port_records_port_before_error(self):
        """Port is recorded in ports_seen even when ConnectError is raised."""
        handler = _SessionAwareHandler({'ok': True}, fail_port=9000)
        with pytest.raises(httpx.ConnectError):
            await handler(self._init_request(9000))
        assert 9000 in handler.ports_seen
        assert len(handler.calls) == 0

    async def test_fail_port_does_not_affect_other_ports(self):
        """Requests to ports other than fail_port succeed normally."""
        handler = _SessionAwareHandler({'ok': True}, fail_port=9000)
        response = await handler(self._init_request(9001))
        assert response.status_code == 200
        assert 9001 in handler.ports_seen
        assert 9000 not in handler.ports_seen

    async def test_portless_url_raises_assertion_error(self):
        """Request to a URL without an explicit port raises AssertionError."""
        handler = _SessionAwareHandler({'ok': True})
        body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'}).encode()
        request = httpx.Request('POST', 'http://localhost/mcp', content=body)
        with pytest.raises(AssertionError):
            await handler(request)

    async def test_hang_port_still_completes_the_handshake(self):
        """hang_port models a SILENT server, not a dead one: initialize answers.

        The distinction is what makes the hang reachable at all — a session is
        only cached (and so only wedge-able) once its handshake succeeded. If
        the hang check ever migrates above the initialize branch, every test
        that relies on it would park in the handshake instead of in
        ``tools/call``, and would still "pass" by timing out for the wrong
        reason.
        """
        handler = _SessionAwareHandler({'ok': True}, hang_port=9000)
        response = await asyncio.wait_for(
            handler(self._init_request(9000)), timeout=5,
        )
        assert response.status_code == 200
        assert handler.tool_calls == 0, 'no tools/call was issued'


def _stall_host_before(port, seconds, handler):
    """Wrap *handler* so a request to *port* first blocks the loop THREAD for *seconds*.

    Models a starved xdist worker: the wall clock moves while the event loop cannot run.
    """

    async def stalled(request: httpx.Request) -> httpx.Response:
        if request.url.port == port:
            time.sleep(seconds)
        return await handler(request)

    return stalled


@pytest.fixture(autouse=True)
def _clean_sessions():
    """Reset session cache before each test."""
    from dashboard.data.memory import reset_sessions
    reset_sessions()
    yield
    reset_sessions()


# ── mcp_tool_call ───────────────────────────────────────────────


class TestMcpToolCall:
    """Tests for the low-level mcp_tool_call function."""

    async def test_successful_call(self):
        """Valid MCP response is parsed and inner dict returned."""
        from dashboard.data.memory import mcp_tool_call

        expected = {'graphiti': {'connected': True}, 'mem0': {'connected': True}}
        handler = _SessionAwareHandler(expected)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await mcp_tool_call(
                client, 'http://localhost:8000', 'get_status', {'project_id': 'dark_factory'}
            )

        assert result == expected

    async def test_session_initialization(self):
        """mcp_tool_call performs initialize + initialized notification before tool call."""
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler({'ok': True})
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await mcp_tool_call(client, 'http://localhost:9999', 'get_status', {})

        methods = [c['method'] for c in handler.calls]
        assert methods == ['initialize', 'notifications/initialized', 'tools/call']

    async def test_session_cached_across_calls(self):
        """Second call on same URL reuses session (no re-init)."""
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler({'ok': True})
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await mcp_tool_call(client, 'http://localhost:9998', 'get_status', {})
            await mcp_tool_call(client, 'http://localhost:9998', 'get_status', {})

        methods = [c['method'] for c in handler.calls]
        # init + notify + tool_call1 + tool_call2  (no second init)
        assert methods == [
            'initialize', 'notifications/initialized', 'tools/call', 'tools/call',
        ]

    async def test_timeout_propagates(self):
        """httpx.TimeoutException from the transport propagates to caller."""
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler(error_on_all=httpx.TimeoutException('timed out'))
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.TimeoutException):
                await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

    async def test_non_200_raises(self):
        """Non-200 HTTP status raises httpx.HTTPStatusError."""
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler(error_status=500)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

    async def test_posts_to_correct_url_path(self):
        """mcp_tool_call posts to '{base_url}/mcp' (no trailing slash)."""
        from dashboard.data.memory import mcp_tool_call

        captured_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_paths.append(request.url.path)
            body = json.loads(request.content)
            method = body.get('method', '')
            rid = body.get('id', 1)
            if method == 'initialize':
                return mcp_init_response(rid)
            if method.startswith('notifications/'):
                return mcp_notify_response()
            return mcp_tool_response({'ok': True}, rid)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        assert all(p == '/mcp' for p in captured_paths), (
            f'Expected all paths to be /mcp, got {captured_paths}'
        )


# ── mcp_tool_call evicts a session that hangs or is cancelled ───


class TestMcpToolCallInvalidatesOnHang:
    """mcp_tool_call is the cache-aware chokepoint every MCP caller passes.

    ``_get_session`` caches one ``McpSession`` per base url and
    ``invalidate_session`` is the only teardown; ``McpSession.call_tool`` is an
    instance method with no knowledge of that cache, so it structurally cannot
    evict itself. A session whose post hangs must therefore be evicted HERE, or
    it stays wedged in ``_sessions`` and every later poll reuses it — including
    for callers outside this module (``task_runtime._probe_one`` catches
    TimeoutError from its own wait_for and never invalidated at all).
    """

    @virtual_clock_test
    async def test_cancellation_invalidates_the_cached_session(self):
        """Runs on shared/src/shared/testing_virtual_clock.py::virtual_clock_test."""
        from dashboard.data.memory import _get_session, _sessions, mcp_tool_call

        deadline_seconds = 0.05
        host_stall_seconds = 2 * deadline_seconds
        url = 'http://localhost:8000'
        handler = _SessionAwareHandler(hang_always=True)
        transport = httpx.MockTransport(
            _stall_host_before(8000, host_stall_seconds, handler),
        )
        _get_session(url)
        assert url in _sessions

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    mcp_tool_call(client, url, 'get_status', {}),
                    timeout=deadline_seconds,
                )

        assert handler.tool_calls == 1, 'the hang must be in tools/call'
        assert url not in _sessions, (
            'a session cancelled mid-post must be evicted, or every later '
            'poll reuses the wedged session and hangs identically'
        )

    async def test_bare_timeout_error_propagates_and_invalidates(self):
        from dashboard.data.memory import _get_session, _sessions, mcp_tool_call

        url = 'http://localhost:8000'
        handler = _SessionAwareHandler(error_on_tool=TimeoutError('slow'))
        transport = httpx.MockTransport(handler)
        _get_session(url)

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(TimeoutError):
                await mcp_tool_call(client, url, 'get_status', {})

        assert url not in _sessions, (
            'an escaping builtin TimeoutError must evict the session too'
        )

    async def test_httpx_timeout_evicts_the_session_so_the_next_call_reinitialises(self):
        """An httpx per-request expiry is hang-shaped. An outer ``wait_for``
        sized by ``memory.py::enclosing_deadline`` lets it arrive un-pre-empted,
        so the guard must evict on it just as it evicts on a cancellation.
        """
        from dashboard.data.memory import mcp_tool_call

        url = 'http://localhost:8000'
        handler = _SessionAwareHandler(error_on_tool=httpx.ReadTimeout(''))
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(transport=transport) as client:
            for _ in range(2):
                with pytest.raises(httpx.ReadTimeout):
                    await mcp_tool_call(client, url, 'get_status', {})

        handshakes = [c['method'] for c in handler.calls].count('initialize')
        assert handshakes == 2, (
            'a session whose tools/call timed out must be evicted, so the next '
            f'call re-runs the handshake; saw {handshakes} initialize request(s)'
        )

    async def test_http_status_error_propagates_WITHOUT_invalidating(self):
        """Negative control: the guard stays narrow, never `except BaseException`.

        Teardown policy for ordinary transport/soft failures already belongs to
        the callers (first_success, get_queue_stats, get_wal_status), which
        invalidate themselves. A blanket handler here would force a cold
        three-post handshake on every 500 and silently change that policy, so
        this test fails if the guard is ever broadened.
        """
        from dashboard.data.memory import _get_session, _sessions, mcp_tool_call

        url = 'http://localhost:8000'
        handler = _SessionAwareHandler(error_status=500)
        transport = httpx.MockTransport(handler)
        _get_session(url)

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await mcp_tool_call(client, url, 'get_status', {})

        assert url in _sessions, (
            'mcp_tool_call must NOT invalidate on an HTTP status error — that '
            "remains the caller's decision"
        )

# ── client_op_id injection (twin of orchestrator McpSession) ────


class TestDashboardClientOpIdInjection:
    """The dashboard McpSession twin injects a client_op_id for mutating task
    tools, mirroring the orchestrator (task 2712). Inert today (the dashboard
    issues only reads) but keeps the two twins from diverging and is write-safe
    by construction if the dashboard ever gains a mutating call.
    """

    async def test_injects_client_op_id_for_mutating_tool(self):
        from dashboard.data.memory import McpSession

        session = McpSession('http://localhost:8000')
        resp = mcp_tool_response({'ok': True})
        # MockTransport normally attaches the request; set it here since we
        # bypass the transport and return the response from a mocked client.
        resp.request = httpx.Request('POST', 'http://localhost:8000/mcp')
        mock_client = AsyncMock()
        mock_client.post.return_value = resp

        await session._raw_call(
            mock_client, 'tools/call',
            {'name': 'update_task', 'arguments': {'id': '1'}},
        )

        posted = mock_client.post.call_args.kwargs['json']
        op_id = posted['params']['arguments'].get('client_op_id')
        assert isinstance(op_id, str) and op_id, (
            'a mutating tool call must get a non-empty client_op_id injected'
        )

    async def test_no_injection_for_read_tool(self):
        from dashboard.data.memory import McpSession

        session = McpSession('http://localhost:8000')
        resp = mcp_tool_response({'ok': True})
        resp.request = httpx.Request('POST', 'http://localhost:8000/mcp')
        mock_client = AsyncMock()
        mock_client.post.return_value = resp

        await session._raw_call(
            mock_client, 'tools/call',
            {'name': 'get_status', 'arguments': {}},
        )

        posted = mock_client.post.call_args.kwargs['json']
        assert 'client_op_id' not in posted['params']['arguments'], (
            'read tools must not get a client_op_id injected'
        )


# ── per-call timeout budget threading ──────────────────────────


class TestMcpToolCallTimeoutBudget:
    """A caller's per-call budget must reach EVERY post of the flow.

    ``timeout=`` on ``client.post`` bounds connect/read/write *and pool
    acquisition*. Without threading, a caller working to a 2.0s budget still
    waited up to httpx's 10s default for a pool slot on each of the three
    posts a cold session performs — the incoherence this closes. The
    ``notifications/initialized`` post is the subtlest of the three: it
    hardcoded 10 with no parameter at all.
    """

    async def test_budget_reaches_every_post_of_a_cold_session(self):
        from dashboard.data.memory import mcp_tool_call

        mock_client = AsyncMock()
        mock_client.post.side_effect = cold_session_responses({'ok': True})

        result = await mcp_tool_call(
            mock_client, 'http://localhost:8000', 'get_status', {}, timeout=2.0,
        )

        assert result == {'ok': True}
        posts = mock_client.post.call_args_list
        assert len(posts) == 3, (
            f'cold session should post initialize + notify + tools/call, '
            f'got {len(posts)} posts'
        )
        timeouts = [c.kwargs['timeout'] for c in posts]
        assert timeouts == [2.0, 2.0, 2.0], (
            f'the caller budget must reach every post (including the notify, '
            f'which hardcoded 10), got {timeouts}'
        )

    async def test_default_timeout_is_unchanged_at_ten(self):
        """Guard: the default must stay 10 — nothing is silently raised."""
        from dashboard.data.memory import mcp_tool_call

        mock_client = AsyncMock()
        mock_client.post.side_effect = cold_session_responses({'ok': True})

        await mcp_tool_call(mock_client, 'http://localhost:8000', 'get_status', {})

        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [10, 10, 10], (
            f'omitting timeout must keep the pre-existing 10s default on every '
            f'post, got {timeouts}'
        )


def test_enclosing_deadline_headroom_dwarfs_scheduling_jitter():
    """Merely positive headroom would still let the outer timer win the race."""
    from dashboard.data.memory import enclosing_deadline

    assert all(enclosing_deadline(b) - b >= 0.5 for b in (0.05, 5.0))


class TestAggregateTimeoutBudget:
    """The two multi-URL aggregates must thread a budget to every post.

    ``metrics.py`` wraps ``get_memory_status`` and ``get_queue_stats`` in
    ``asyncio.wait_for``, but those wrappers bound the *aggregate*: both
    functions walk N fused-memory URLs (``get_memory_status`` short-circuits
    on the first success, ``get_queue_stats`` visits all of them), so the
    outer bound alone left each individual post free to wait httpx's 10s
    default — including for a pool slot. The two layers are complementary,
    not redundant, so both must be present.
    """

    async def test_get_memory_status_threads_budget_across_failover(
        self, two_url_config,
    ):
        from dashboard.data.memory import get_memory_status

        url_a, url_b = two_url_config.fused_memory_urls
        mock_client = AsyncMock()
        # First URL's initialize post fails outright → fall through to the
        # second, which serves a full cold-session sequence.
        mock_client.post.side_effect = [
            httpx.ConnectError('refused'),
            *cold_session_responses({'graphiti': {'connected': True}}, url_b),
        ]

        result = await get_memory_status(mock_client, two_url_config, timeout=3.0)

        assert result.get('offline') is not True, f'expected failover success: {result}'
        posts = mock_client.post.call_args_list
        assert len(posts) == 4, (
            f'expected 1 failed post on {url_a} + 3 cold-session posts on '
            f'{url_b}, got {len(posts)}'
        )
        timeouts = [c.kwargs['timeout'] for c in posts]
        assert timeouts == [3.0] * 4, (
            f'the budget must reach every post of every URL tried, got {timeouts}'
        )

    async def test_get_memory_status_default_timeout_is_ten(self, two_url_config):
        """Guard: omitting the budget keeps the pre-existing 10s default."""
        from dashboard.data.memory import get_memory_status

        _url_a, url_b = two_url_config.fused_memory_urls
        mock_client = AsyncMock()
        mock_client.post.side_effect = cold_session_responses({'ok': True}, url_b)

        await get_memory_status(mock_client, two_url_config)

        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [10, 10, 10], f'default must stay 10, got {timeouts}'

    async def test_get_queue_stats_threads_budget_to_every_url(self, two_url_config):
        from dashboard.data.memory import get_queue_stats

        url_a, url_b = two_url_config.fused_memory_urls
        stats = {'counts': {'graphiti': 1}, 'oldest_pending_age_seconds': 2.0}
        mock_client = AsyncMock()
        # get_queue_stats visits ALL urls — two cold sessions, six posts.
        mock_client.post.side_effect = [
            *cold_session_responses(stats, url_a),
            *cold_session_responses(stats, url_b),
        ]

        result = await get_queue_stats(mock_client, two_url_config, timeout=3.0)

        assert result.get('offline') is not True, f'expected success: {result}'
        assert result['counts'] == {'graphiti': 2}, 'both urls must be summed'
        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [3.0] * 6, (
            f'the budget must reach every post of all N urls, got {timeouts}'
        )

    async def test_get_queue_stats_default_timeout_is_ten(self, two_url_config):
        """Guard: omitting the budget keeps the pre-existing 10s default."""
        from dashboard.data.memory import get_queue_stats

        url_a, url_b = two_url_config.fused_memory_urls
        stats = {'counts': {'graphiti': 1}, 'oldest_pending_age_seconds': 2.0}
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            *cold_session_responses(stats, url_a),
            *cold_session_responses(stats, url_b),
        ]

        await get_queue_stats(mock_client, two_url_config)

        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [10] * 6, f'default must stay 10, got {timeouts}'


class TestRemainingHelpersThreadTheirBudget:
    """The last two helpers that were still pinned to the 10s default.

    Threading the budget through most of this module but not these two left a
    live incoherence: /api/v2/dashboard/curator gathered get_curator_state
    alongside a fan_out_list_tickets leg honouring a 5s budget, so during a
    fused-memory outage one leg could still block for roughly N x 3 x 10s.
    ``get_wal_status`` had the same shape inside /memory.
    """

    async def test_get_wal_status_threads_budget_to_every_url(self, two_url_config):
        from dashboard.data.memory import get_wal_status

        url_a, url_b = two_url_config.fused_memory_urls
        payload = {'stores': {'tasks': {'busy': 0}}}
        mock_client = AsyncMock()
        # get_wal_status collects from ALL urls — two cold sessions, six posts.
        mock_client.post.side_effect = [
            *cold_session_responses(payload, url_a),
            *cold_session_responses(payload, url_b),
        ]

        result = await get_wal_status(mock_client, two_url_config, timeout=3.0)

        assert result.get('offline') is not True, f'expected success: {result}'
        assert set(result['stores']) == {url_a, url_b}, 'one column per server'
        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [3.0] * 6, (
            f'the budget must reach every post of all N urls, got {timeouts}'
        )

    async def test_get_wal_status_default_timeout_is_ten(self, two_url_config):
        from dashboard.data.memory import get_wal_status

        url_a, url_b = two_url_config.fused_memory_urls
        payload = {'stores': {}}
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            *cold_session_responses(payload, url_a),
            *cold_session_responses(payload, url_b),
        ]

        await get_wal_status(mock_client, two_url_config)

        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [10] * 6, f'default must stay 10, got {timeouts}'

    async def test_get_curator_state_threads_budget_across_failover(
        self, two_url_config,
    ):
        from dashboard.data.memory import get_curator_state

        url_a, url_b = two_url_config.fused_memory_urls
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            httpx.ConnectError('refused'),
            *cold_session_responses({'paused': False}, url_b),
        ]

        result = await get_curator_state(mock_client, two_url_config, timeout=3.0)

        assert result.get('offline') is not True, f'expected failover success: {result}'
        posts = mock_client.post.call_args_list
        assert len(posts) == 4, (
            f'expected 1 failed post on {url_a} + 3 cold-session posts on '
            f'{url_b}, got {len(posts)}'
        )
        timeouts = [c.kwargs['timeout'] for c in posts]
        assert timeouts == [3.0] * 4, (
            f'the budget must reach every post of every URL tried, got {timeouts}'
        )

    async def test_get_curator_state_default_timeout_is_ten(self, two_url_config):
        from dashboard.data.memory import get_curator_state

        _url_a, url_b = two_url_config.fused_memory_urls
        mock_client = AsyncMock()
        mock_client.post.side_effect = cold_session_responses({'paused': False}, url_b)

        await get_curator_state(mock_client, two_url_config)

        timeouts = [c.kwargs['timeout'] for c in mock_client.post.call_args_list]
        assert timeouts == [10, 10, 10], f'default must stay 10, got {timeouts}'


# ── SSE response parsing ───────────────────────────────────────


def _sse_reply_without_a_data_line() -> httpx.Response:
    return httpx.Response(
        200, text='event: message\n\n', headers={'content-type': 'text/event-stream'},
    )


class TestSseResponseParsing:
    """A Streamable-HTTP SSE answer is decoded through the public seam.

    The decoder's own contract (both ``data:`` prefixes, last frame wins, the
    error wording) is owned and pinned by ``shared/tests/test_mcp_post.py``;
    these pin only that the dashboard's entry points route through it.
    """

    async def test_sse_framed_tool_reply_is_decoded(self):
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler(
            make_raw_tool_response=lambda: mcp_sse_tool_response({'ok': True}),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        assert result == {'ok': True}

    async def test_sse_reply_without_a_data_line_raises_value_error(self):
        from dashboard.data.memory import mcp_tool_call

        handler = _SessionAwareHandler(make_raw_tool_response=_sse_reply_without_a_data_line)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ValueError):
                await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

    async def test_undecodable_reply_reports_memory_status_offline(self, dashboard_config):
        """ValueError is a per-URL soft failure (``FANOUT_FAILURE_EXCEPTIONS``)."""
        from dashboard.data.memory import get_memory_status

        handler = _SessionAwareHandler(make_raw_tool_response=_sse_reply_without_a_data_line)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await get_memory_status(client, dashboard_config)

        assert result['offline'] is True


# ── Headers ─────────────────────────────────────────────────────


class TestMcpHeaders:
    """Tests that the MCP client sends correct HTTP headers."""

    async def test_every_post_sends_the_shared_mcp_post_headers_to_the_shared_endpoint(self):
        """Initialize, notify and tools/call all carry shared.mcp_post's wire contract.

        The base is given WITH a trailing slash: the endpoint must still be the
        slash-less ``/mcp`` that ``mcp_endpoint_url`` produces.
        """
        from dashboard.data.memory import mcp_tool_call

        base_url = 'http://localhost:8000/'
        server = _SessionAwareHandler({'ok': True})
        posts: list[httpx.Request] = []

        async def recording_server(request: httpx.Request) -> httpx.Response:
            posts.append(request)
            return await server(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(recording_server)) as client:
            await mcp_tool_call(client, base_url, 'get_status', {})

        assert [c['method'] for c in server.calls] == [
            'initialize', 'notifications/initialized', 'tools/call',
        ]
        for request in posts:
            assert request.headers['content-type'] == MCP_POST_HEADERS['Content-Type']
            assert request.headers['accept'] == MCP_POST_HEADERS['Accept']
            assert str(request.url) == mcp_endpoint_url(base_url)

    async def test_session_id_sent_after_init(self):
        """After initialize, subsequent requests include Mcp-Session-Id header."""
        from dashboard.data.memory import mcp_tool_call

        captured_headers: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.append(dict(request.headers))
            body = json.loads(request.content)
            method = body.get('method', '')
            rid = body.get('id', 1)
            if method == 'initialize':
                return mcp_init_response(rid)
            if method.startswith('notifications/'):
                return mcp_notify_response()
            return mcp_tool_response({'ok': True}, rid)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        # First request (initialize) has no session ID
        assert 'mcp-session-id' not in captured_headers[0]
        # Subsequent requests have the session ID
        for headers in captured_headers[1:]:
            assert headers.get('mcp-session-id') == 'test-session-id'


# ── get_memory_status (multi-URL) ──────────────────────────────


_STATUS_PAYLOAD = {
    'graphiti': {'connected': True},
    'mem0': {'connected': True},
    'projects': {
        'dark_factory': {'graphiti_nodes': 42, 'mem0_memories': 5},
    },
    'queue': {'counts': {'pending': 1, 'completed': 8}, 'oldest_pending_age_seconds': 1.2},
}


class TestGetMemoryStatus:
    """Tests for get_memory_status."""

    async def test_successful_status(self, dashboard_config):
        """Returns the parsed status dict from a successful MCP response."""
        from dashboard.data.memory import get_memory_status

        handler = _SessionAwareHandler(_STATUS_PAYLOAD)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_memory_status(client, dashboard_config)

        assert result == _STATUS_PAYLOAD
        assert result['projects']['dark_factory']['graphiti_nodes'] == 42

    async def test_all_servers_down_returns_offline(self, dashboard_config):
        """When all URLs fail, returns offline with combined error."""
        from dashboard.data.memory import get_memory_status

        handler = _SessionAwareHandler(error_on_all=httpx.ConnectError('refused'))
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_memory_status(client, dashboard_config)

        assert result['offline'] is True
        assert 'error' in result

    async def test_first_server_down_falls_through(self, two_url_config):
        """If first URL fails, tries subsequent URLs.

        Uses a two-URL config [9000, 9001] so port 9000 is attempted first and
        fails, proving the fallback to 9001 is actually exercised (not a trivial
        pass where the first server already succeeds).
        """
        from dashboard.data.memory import get_memory_status

        handler = _SessionAwareHandler(_STATUS_PAYLOAD, fail_port=9000)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_memory_status(client, two_url_config)

        assert result == _STATUS_PAYLOAD
        assert 'offline' not in result
        # Prove port 9000 was actually attempted before falling through to 9001
        assert 9000 in handler.ports_seen
        # Prove the fallback server (9001) was actually reached
        assert 9001 in handler.ports_seen


# ── get_queue_stats (aggregation) ──────────────────────────────


_QUEUE_STATS_PAYLOAD = {
    'counts': {'pending': 3, 'in_flight': 1, 'retry': 0, 'completed': 10, 'dead': 0},
    'oldest_pending_age_seconds': 5.5,
}


class TestGetQueueStats:
    """Tests for get_queue_stats."""

    async def test_successful_stats(self, dashboard_config):
        """Returns aggregated queue stats from all reachable servers."""
        from dashboard.data.memory import get_queue_stats

        handler = _SessionAwareHandler(_QUEUE_STATS_PAYLOAD)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_queue_stats(client, dashboard_config)

        # 1 server × 3 pending = 3 (all share same transport/handler)
        assert result['counts']['pending'] == 3
        assert result['oldest_pending_age_seconds'] == 5.5

    async def test_all_down_returns_offline(self, two_url_config):
        """When all servers are unreachable, returns offline naming each failure."""
        from dashboard.data.memory import get_queue_stats

        handler = _SessionAwareHandler(error_on_all=httpx.ConnectError('refused'))
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_queue_stats(client, two_url_config)

        assert result['offline'] is True
        assert 'http://localhost:9000: ConnectError: refused' in result['error']
        assert 'http://localhost:9001: ConnectError: refused' in result['error']

    async def test_partial_failure_aggregates_available(self, two_url_config):
        """If some servers are down, aggregate from those that are up.

        Uses two_url_config [9000, 9001]: port 9000 fails, port 9001 succeeds.
        Multi-server aggregation (1 server × 3 = 3) is already covered by
        test_successful_stats; this test focuses on the partial-failure path.
        """
        from dashboard.data.memory import get_queue_stats

        handler = _SessionAwareHandler(_QUEUE_STATS_PAYLOAD, fail_port=9000)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await get_queue_stats(client, two_url_config)

        # 1 server (9001) × 3 pending = 3
        assert result['counts']['pending'] == 3
        assert 'offline' not in result
        # Prove both ports were actually contacted
        assert 9000 in handler.ports_seen
        assert 9001 in handler.ports_seen


class TestWriteQueueDatum:
    """write_queue_datum: the one normaliser of the queue answer for /memory."""

    MEASURED_AT = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
    REACHABLE = {
        'counts': {'pending': 4, 'retry': 1, 'in_flight': 2, 'completed': 9},
        'oldest_pending_age_seconds': 12.5,
    }

    def test_reachable_answer_is_a_fresh_datum_of_the_shown_counts(self):
        from dashboard.data.memory import (
            WRITE_QUEUE_FRESHNESS_BOUND_SECONDS,
            write_queue_datum,
        )

        datum = write_queue_datum(self.REACHABLE, measured_at=self.MEASURED_AT)

        assert datum == Datum(
            {
                'pending': 4, 'retry': 1, 'parked': 0, 'dead': 0,
                'awaiting_operator': 0, 'oldest_pending_age_seconds': 12.5,
            },
            self.MEASURED_AT,
            DatumState.FRESH,
            None,
            WRITE_QUEUE_FRESHNESS_BOUND_SECONDS,
        )

    def test_a_parked_backlog_is_shown(self):
        from dashboard.data.memory import write_queue_datum

        datum = write_queue_datum(
            {'counts': {'parked': 111, 'completed': 40}, 'oldest_pending_age_seconds': 86400.0},
            measured_at=self.MEASURED_AT,
        )

        assert datum.state is DatumState.FRESH
        assert datum.value is not None
        assert (datum.value['parked'], datum.value['pending']) == (111, 0)
        assert datum.value['oldest_pending_age_seconds'] == 86400.0

    def test_awaiting_operator_counts_the_parked_and_dead_rows(self):
        from dashboard.data.memory import write_queue_datum

        datum = write_queue_datum(
            {
                'counts': {
                    'pending': 4, 'retry': 1, 'parked': 111, 'in_flight': 3,
                    'completed': 40, 'dead': 2,
                },
                'oldest_pending_age_seconds': 86400.0,
            },
            measured_at=self.MEASURED_AT,
        )

        assert datum.value is not None
        assert datum.value['awaiting_operator'] == 113

    def test_the_shown_counts_follow_the_shared_vocabulary(self):
        from dashboard.data.memory import write_queue_datum

        datum = write_queue_datum(self.REACHABLE, measured_at=self.MEASURED_AT)

        assert datum.value is not None
        shown = [
            key for key in datum.value
            if key not in ('awaiting_operator', 'oldest_pending_age_seconds')
        ]
        assert shown == [s.value for s in (*CLAIMABLE, WriteQueueStatus.DEAD)]

    def test_offline_answer_is_unknown_with_the_verbatim_error(self):
        from dashboard.data.memory import (
            WRITE_QUEUE_FRESHNESS_BOUND_SECONDS,
            write_queue_datum,
        )

        datum = write_queue_datum(
            {'offline': True, 'error': 'X'}, measured_at=self.MEASURED_AT,
        )

        assert datum == unknown_datum('X', WRITE_QUEUE_FRESHNESS_BOUND_SECONDS)

    def test_offline_answer_without_an_error_still_says_why(self):
        from dashboard.data.memory import write_queue_datum

        datum = write_queue_datum({'offline': True}, measured_at=self.MEASURED_AT)

        assert datum.state is DatumState.UNKNOWN
        assert 'get_queue_stats' in (datum.reason or '')

    @pytest.mark.parametrize('stats', [REACHABLE, {'offline': True, 'error': 'X'}])
    def test_result_passes_the_datum_contract(self, stats):
        from dashboard.data.memory import write_queue_datum

        datum = write_queue_datum(stats, measured_at=self.MEASURED_AT)

        validate_datum(datum, self.MEASURED_AT)


class TestPlanRouteDatum:
    """plan_route_datum: the one normaliser of get_status's plan_route for /memory."""

    MEASURED_AT = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
    CAPPED = {
        'state': 'capped',
        'proxy_host': 'plan-proxy.internal',
        'capped_since': '2026-10-03T11:40:00+00:00',
        'resets_at': '2026-10-03T16:00:00+00:00',
        'next_probe_at': '2026-10-03T12:10:00+00:00',
        'parked_items': 3,
        'judge_fail_opens_since_latch': 2,
        'escalation_id': 'esc-plan-route-capped-1',
    }
    OK = {
        'state': 'ok',
        'proxy_host': 'plan-proxy.internal',
        'capped_since': None,
        'resets_at': None,
        'next_probe_at': None,
        'parked_items': 0,
        'judge_fail_opens_since_latch': 0,
        'escalation_id': None,
    }

    @staticmethod
    def _status(plan_route: object) -> dict:
        return {'graphiti': {}, 'mem0': {}, 'projects': {}, 'plan_route': plan_route}

    def test_a_capped_route_is_a_fresh_datum_of_exactly_its_fields(self):
        from dashboard.data.memory import PLAN_ROUTE_FRESHNESS_BOUND_SECONDS, plan_route_datum

        datum = plan_route_datum(
            self._status({**self.CAPPED, 'a_newer_servers_field': 1}),
            measured_at=self.MEASURED_AT,
        )

        assert datum == Datum(
            self.CAPPED,
            self.MEASURED_AT,
            DatumState.FRESH,
            None,
            PLAN_ROUTE_FRESHNESS_BOUND_SECONDS,
        )

    def test_an_ok_route_is_a_fresh_datum(self):
        from dashboard.data.memory import plan_route_datum

        datum = plan_route_datum(self._status(self.OK), measured_at=self.MEASURED_AT)

        assert datum.state is DatumState.FRESH
        assert datum.value == self.OK

    @pytest.mark.parametrize('plan_route', ['capped', None, ['ok']], ids=['str', 'null', 'list'])
    def test_a_plan_route_that_is_not_an_object_is_unknown(self, plan_route):
        from dashboard.data.memory import plan_route_datum

        datum = plan_route_datum(self._status(plan_route), measured_at=self.MEASURED_AT)

        assert datum.state is DatumState.UNKNOWN
        assert 'plan_route' in (datum.reason or '')

    def test_the_servers_own_failure_to_read_the_route_is_unknown_with_its_error(self):
        from dashboard.data.memory import PLAN_ROUTE_FRESHNESS_BOUND_SECONDS, plan_route_datum

        datum = plan_route_datum(
            self._status({'error': 'latch read failed'}), measured_at=self.MEASURED_AT,
        )

        assert datum == unknown_datum('latch read failed', PLAN_ROUTE_FRESHNESS_BOUND_SECONDS)

    def test_an_offline_status_is_unknown_with_the_verbatim_error(self):
        from dashboard.data.memory import PLAN_ROUTE_FRESHNESS_BOUND_SECONDS, plan_route_datum

        datum = plan_route_datum(
            {'offline': True, 'error': 'X'}, measured_at=self.MEASURED_AT,
        )

        assert datum == unknown_datum('X', PLAN_ROUTE_FRESHNESS_BOUND_SECONDS)

    def test_an_offline_status_without_an_error_still_says_why(self):
        from dashboard.data.memory import plan_route_datum

        datum = plan_route_datum({'offline': True}, measured_at=self.MEASURED_AT)

        assert datum.state is DatumState.UNKNOWN
        assert 'get_status' in (datum.reason or '')

    def test_a_server_that_reports_no_plan_route_is_unknown(self):
        from dashboard.data.memory import plan_route_datum

        datum = plan_route_datum(
            {'graphiti': {}, 'mem0': {}, 'projects': {}}, measured_at=self.MEASURED_AT,
        )

        assert datum.state is DatumState.UNKNOWN
        assert 'plan_route' in (datum.reason or '')

    @pytest.mark.parametrize(
        'status',
        [
            {'plan_route': CAPPED},
            {'plan_route': 'capped'},
            {'offline': True, 'error': 'X'},
            {},
        ],
        ids=['capped', 'not-an-object', 'offline', 'absent'],
    )
    def test_result_passes_the_datum_contract(self, status):
        from dashboard.data.memory import plan_route_datum

        datum = plan_route_datum(status, measured_at=self.MEASURED_AT)

        validate_datum(datum, self.MEASURED_AT)


# ── the hand-rolled per-URL loops obey the same log policy ──────


class TestAggregatingLoopsLogFailuresAtWarning:
    """get_queue_stats / get_wal_status visit ALL N urls, not first-success.

    They are therefore the paths where a *partial* outage silently
    under-reports — a summed count quietly missing one server's contribution,
    a WAL column quietly absent — and at DEBUG that left no journal trace at
    all. They now share mcp_fanout's transition-only WARNING policy (task
    3871) instead of each hand-rolling its own level.
    """

    async def test_get_queue_stats_partial_failure_warns_once_per_url(
        self, two_url_config, caplog,
    ):
        from dashboard.data.memory import get_queue_stats

        handler = _SessionAwareHandler(_QUEUE_STATS_PAYLOAD, fail_port=9000)
        transport = httpx.MockTransport(handler)
        with caplog.at_level(logging.WARNING, logger='dashboard.data.mcp_fanout'):
            async with httpx.AsyncClient(transport=transport) as client:
                result = await get_queue_stats(client, two_url_config)

        assert 'offline' not in result, 'the reachable server still aggregates'
        warnings = [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and r.name == 'dashboard.data.mcp_fanout'
        ]
        assert len(warnings) == 1, (
            f'the one dead server must leave exactly one trace, got {warnings}'
        )
        assert 'get_queue_stats' in warnings[0] and '9000' in warnings[0], (
            f'the warning must name the path and the failing url, got {warnings[0]}'
        )

    async def test_get_wal_status_partial_failure_warns_once_per_url(
        self, two_url_config, caplog,
    ):
        from dashboard.data.memory import get_wal_status

        handler = _SessionAwareHandler({'stores': {}}, fail_port=9000)
        transport = httpx.MockTransport(handler)
        with caplog.at_level(logging.WARNING, logger='dashboard.data.mcp_fanout'):
            async with httpx.AsyncClient(transport=transport) as client:
                result = await get_wal_status(client, two_url_config)

        assert 'offline' not in result, 'the reachable server still reports'
        warnings = [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and r.name == 'dashboard.data.mcp_fanout'
        ]
        assert len(warnings) == 1, (
            f'the one dead server must leave exactly one trace, got {warnings}'
        )
        assert 'get_wal_status' in warnings[0] and '9000' in warnings[0], (
            f'the warning must name the path and the failing url, got {warnings[0]}'
        )

    async def test_repeat_failures_do_not_flood(self, two_url_config, caplog):
        """A sustained partial outage warns once, not once per 2s poll."""
        from dashboard.data.memory import get_queue_stats

        handler = _SessionAwareHandler(_QUEUE_STATS_PAYLOAD, fail_port=9000)
        transport = httpx.MockTransport(handler)
        with caplog.at_level(logging.WARNING, logger='dashboard.data.mcp_fanout'):
            async with httpx.AsyncClient(transport=transport) as client:
                for _ in range(5):
                    await get_queue_stats(client, two_url_config)

        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and r.name == 'dashboard.data.mcp_fanout'
        ]
        assert len(warnings) == 1, (
            f'five poll cycles against one dead server must warn once, got '
            f'{[r.getMessage() for r in warnings]}'
        )


# ── one hung url must not starve the hand-rolled per-URL loops ──


class TestHandRolledLoopsBoundEachUrl:
    """get_queue_stats / get_wal_status visit ALL N urls, in a plain for-loop.

    Neither goes through ``first_success``, so neither inherited its
    whole-operation deadline: a url that accepted the request and then went
    silent parked the loop forever, and the remaining urls were never visited —
    the aggregate simply never returned. Each url now gets the same
    ``call_with_deadline`` bound, after which the hung url is logged,
    invalidated and skipped.

    Both run on shared/src/shared/testing_virtual_clock.py::virtual_clock_test.
    The outer ``asyncio.wait_for(..., 5)`` is mandatory: without it a regression
    parks until pytest-timeout kills the worker with no traceback.
    """

    DEADLINE_SECONDS = 0.05
    HOST_STALL_SECONDS = 2 * DEADLINE_SECONDS

    @pytest.fixture(autouse=True)
    def _short_deadline(self, monkeypatch):
        from dashboard.data import mcp_fanout

        monkeypatch.setattr(
            mcp_fanout, '_DEFAULT_PER_URL_DEADLINE_SECONDS', self.DEADLINE_SECONDS,
        )

    @virtual_clock_test
    async def test_get_queue_stats_skips_the_hung_url_and_aggregates_the_rest(
        self, two_url_config,
    ):
        from dashboard.data.memory import _get_session, _sessions, get_queue_stats

        hung = 'http://localhost:9000'
        _get_session(hung)
        handler = _SessionAwareHandler(_QUEUE_STATS_PAYLOAD, hang_port=9000)
        transport = httpx.MockTransport(
            _stall_host_before(9001, self.HOST_STALL_SECONDS, handler),
        )

        async with httpx.AsyncClient(transport=transport) as client:
            result = await asyncio.wait_for(
                get_queue_stats(client, two_url_config), timeout=5,
            )

        assert 'offline' not in result, (
            f'the healthy server must still aggregate, got {result}'
        )
        assert result['counts']['pending'] == 3, (
            f"port 9001's contribution must be present, got {result}"
        )
        assert 9001 in handler.ports_seen, 'the loop must reach the second url'
        assert hung not in _sessions, "the hung url's session must be evicted"

    @virtual_clock_test
    async def test_get_wal_status_skips_the_hung_url_and_reports_the_rest(
        self, two_url_config,
    ):
        from dashboard.data.memory import _get_session, _sessions, get_wal_status

        hung = 'http://localhost:9000'
        _get_session(hung)
        stores = {'graphiti': {'busy': 0}}
        handler = _SessionAwareHandler({'stores': stores}, hang_port=9000)
        transport = httpx.MockTransport(
            _stall_host_before(9001, self.HOST_STALL_SECONDS, handler),
        )

        async with httpx.AsyncClient(transport=transport) as client:
            result = await asyncio.wait_for(
                get_wal_status(client, two_url_config), timeout=5,
            )

        assert 'offline' not in result, (
            f'the healthy server must still report, got {result}'
        )
        assert result['stores'] == {'http://localhost:9001': stores}, (
            f"only port 9001's per-url entry is expected, got {result}"
        )
        assert 9001 in handler.ports_seen, 'the loop must reach the second url'
        assert hung not in _sessions, "the hung url's session must be evicted"

# ── Malformed responses ─────────────────────────────────────────


class TestMalformedResponse:
    """Tests for mcp_tool_call with malformed MCP responses."""

    async def test_missing_content_key(self):
        """Response with no result.content path returns empty dict."""
        from dashboard.data.memory import mcp_tool_call

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            method = body.get('method', '')
            rid = body.get('id', 1)
            if method == 'initialize':
                return mcp_init_response(rid)
            if method.startswith('notifications/'):
                return mcp_notify_response()
            return httpx.Response(
                200,
                json={'jsonrpc': '2.0', 'id': rid, 'result': {}},
                headers={'mcp-session-id': 'test'},
            )

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        assert result == {}

    async def test_empty_content_array(self):
        """Response with empty content array returns empty dict."""
        from dashboard.data.memory import mcp_tool_call

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            method = body.get('method', '')
            rid = body.get('id', 1)
            if method == 'initialize':
                return mcp_init_response(rid)
            if method.startswith('notifications/'):
                return mcp_notify_response()
            return httpx.Response(
                200,
                json={'jsonrpc': '2.0', 'id': rid, 'result': {'content': []}},
                headers={'mcp-session-id': 'test'},
            )

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        assert result == {}


# ── Logging ─────────────────────────────────────────────────────


class TestMcpToolCallLogging:
    """Tests that mcp_tool_call emits WARNING-level logs on parse failures."""

    async def test_invalid_inner_json_logs_warning(self, caplog):
        """Inner text is not JSON → logs a WARNING and returns empty dict."""
        from dashboard.data.memory import mcp_tool_call

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            method = body.get('method', '')
            rid = body.get('id', 1)
            if method == 'initialize':
                return mcp_init_response(rid)
            if method.startswith('notifications/'):
                return mcp_notify_response()
            return httpx.Response(
                200,
                json={
                    'jsonrpc': '2.0', 'id': rid,
                    'result': {'content': [{'type': 'text', 'text': 'not json!!!'}]},
                },
                headers={'mcp-session-id': 'test'},
            )

        transport = httpx.MockTransport(handler)
        with caplog.at_level(logging.WARNING, logger='dashboard.data.memory'):
            async with httpx.AsyncClient(transport=transport) as client:
                result = await mcp_tool_call(client, 'http://localhost:8000', 'get_status', {})

        assert result == {}
        assert any(
            r.levelno == logging.WARNING and 'dashboard.data.memory' in r.name
            for r in caplog.records
        )


# ── invalidate_session ──────────────────────────────────────────


class TestInvalidateSession:
    """Unit tests for the public invalidate_session helper.

    Each test relies on the module-scoped _clean_sessions autouse fixture
    (defined above) to guarantee a clean _sessions dict before and after.
    """

    def test_removes_cached_entry(self):
        """invalidate_session removes an existing entry keyed to the base URL."""
        from dashboard.data.memory import _get_session, _sessions, invalidate_session

        _get_session('http://x:8000')
        assert 'http://x:8000' in _sessions

        invalidate_session('http://x:8000')
        assert 'http://x:8000' not in _sessions

    def test_trailing_slash_normalized(self):
        """invalidate_session with trailing slash removes entry keyed without slash."""
        from dashboard.data.memory import _get_session, _sessions, invalidate_session

        # _get_session strips trailing slashes, so the key has none.
        _get_session('http://x:8000')
        assert 'http://x:8000' in _sessions

        # Caller passes URL with trailing slash — should still work.
        invalidate_session('http://x:8000/')
        assert 'http://x:8000' not in _sessions

    def test_unknown_url_is_no_op(self):
        """invalidate_session with a URL not in the cache does not raise."""
        from dashboard.data.memory import invalidate_session

        # Must not raise — idempotent by design.
        invalidate_session('http://unknown:9999')


# ── get_curator_state ───────────────────────────────────────────


def _make_test_config(*, fused_memory_urls: list[str], tmp_path=None):
    """Build a minimal DashboardConfig for get_curator_state tests."""
    from pathlib import Path

    from dashboard.config import DashboardConfig

    root = tmp_path or Path('/tmp/test-curator-state')
    return DashboardConfig(
        project_root=root,
        fused_memory_urls=fused_memory_urls,
    )


class TestGetCuratorState:
    """Tests for the get_curator_state helper in memory.py."""

    @pytest.mark.asyncio
    async def test_get_curator_state_returns_state_from_mcp(self):
        """Helper calls get_curator_state tool and returns the payload on success."""
        mcp_payload = {
            'paused': True,
            'paused_reason': 'all capped',
            'soonest_open_at': '2026-06-01T00:00:00+00:00',
            'account_count': 2,
        }

        config = _make_test_config(fused_memory_urls=['http://localhost:18765'])

        with patch('dashboard.data.memory.mcp_tool_call', new=AsyncMock(return_value=mcp_payload)):
            async with httpx.AsyncClient() as client:
                result = await get_curator_state(client, config)

        assert result == mcp_payload, f'Unexpected result: {result!r}'

    @pytest.mark.asyncio
    async def test_get_curator_state_returns_offline_dict_when_all_urls_fail(self):
        """Helper returns offline dict and calls mcp_tool_call once per URL on failure."""
        config = _make_test_config(
            fused_memory_urls=['http://localhost:18765', 'http://localhost:18766'],
        )

        with patch(
            'dashboard.data.memory.mcp_tool_call',
            new=AsyncMock(side_effect=httpx.ConnectError('refused')),
        ) as mock_call:
            async with httpx.AsyncClient() as client:
                result = await get_curator_state(client, config)

        assert result.get('offline') is True, f'Expected offline=True, got: {result!r}'
        assert 'error' in result, f'Expected error key, got: {result!r}'
        assert 'refused' in result['error'], f'Expected "refused" in error: {result["error"]!r}'
        assert mock_call.call_count == 2, (
            f'Expected mcp_tool_call called twice (once per URL), '
            f'got {mock_call.call_count}'
        )
