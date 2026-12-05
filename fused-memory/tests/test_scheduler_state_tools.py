"""Tests for get_scheduler_state and get_scheduler_events MCP tools.

All tools read from orchestrator-owned files under
``<project_root>/data/orchestrator/``.  Tests use a ``tmp_path``-rooted
project_root with the ``passthrough_main_checkout`` autouse fixture so the
path isn't rejected by the git-worktree validator.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import statistics
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from orchestrator.config import OrchestratorConfig
from orchestrator.pause_policy import PauseClass
from orchestrator.pin_reservation import PinOrder
from orchestrator.run_store import RunStore
from orchestrator.scheduler import Scheduler
from shared.project_layout import scheduler_state_json
from shared.scheduler_state import CheckedSchedulerState, SchedulerStateSnapshot

from fused_memory.mcp_tools.scheduler_state import (
    SchedulerStateUnreadable,
    read_scheduler_state,
    read_scheduler_state_strict,
    served_scheduler_state,
)
from fused_memory.server.tools import create_mcp_server

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Fixtures (mirror test_scheduler_overrides_tools.py pattern)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def passthrough_main_checkout(monkeypatch):
    """Stub resolve_main_checkout to pass its argument through unchanged.

    These tests use synthetic project_root values rooted in tmp_path that
    aren't real git working trees; the real resolver would reject them.
    """
    monkeypatch.setattr(
        'fused_memory.server.tools.resolve_main_checkout', lambda p: str(p),
    )


@pytest.fixture
def memory_service():
    """Mocked MemoryService with all methods as AsyncMocks."""
    svc = AsyncMock()
    svc.add_memory = AsyncMock(return_value=None)
    return svc


@pytest.fixture
def task_interceptor():
    """Mocked task interceptor."""
    ti = AsyncMock()
    ti.set_task_status = AsyncMock(return_value={'success': True})
    return ti


@pytest.fixture
def mcp_server(memory_service, task_interceptor):
    """MCP server with mocked MemoryService and task interceptor."""
    return create_mcp_server(memory_service, task_interceptor=task_interceptor)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COLD_START = {
    'skip_counts': {},
    'parks': {},
    'park_stacks': {},
    'pin_reservations': {},
    'effective_priorities': {},
    'pin_queue': [],
    'overrides': {},
    'current_holders': {},
    'held_by_task': {},
    'holder_limits': {},
    'successor_of': {},
    'holder_roles': {},
    'built_on': {},
    'lock_depth': None,
    'is_paused': False,
    'pause_reason': None,
    'pause_class': None,
    'requeue_cooldowns': {},
    'snapshot_at': None,
    'snapshot_age_s': None,
    'pause_row': None,
    'pause_disagreement': False,
}

_READER_FIELDS = {'snapshot_age_s', 'pause_row', 'pause_disagreement'}

_REQUEUE_COOLDOWN_FIELDS = {
    'armed_secs', 'envelope_secs', 'transient', 'transient_count', 'armed_at', 'expires_at',
}


_PARK_STACKS_FIXTURE = {
    'mod/a': [
        {'owner': 'L', 'rank': 5, 'shadowed': True,
         'installed_at': '2026-06-01T00:00:00+00:00'},
        {'owner': 'H', 'rank': 9, 'shadowed': False,
         'installed_at': '2026-06-01T00:00:00+00:00'},
    ],
}

_SNAPSHOT_WITH_PARK_STACKS = {
    'skip_counts': {},
    'parks': {},
    'park_stacks': _PARK_STACKS_FIXTURE,
    'effective_priorities': {},
    'pin_queue': [],
    'overrides': {},
    'current_holders': {},
    'is_paused': False,
    'pause_reason': None,
    'snapshot_at': '2026-06-01T12:00:00+00:00',
}


def _write_snapshot(project_root: Path, data: dict) -> Path:
    """Write a synthetic scheduler_state.json under project_root."""
    return _write_snapshot_text(project_root, json.dumps(data))


def _write_snapshot_text(project_root: Path, text: str) -> Path:
    path = scheduler_state_json(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


async def _get_scheduler_state(mcp_server, project_root: Path) -> dict:
    return await mcp_server._tool_manager.call_tool(
        'get_scheduler_state', {'project_root': str(project_root)},
    )


def _runs_db_path(project_root: Path) -> Path:
    return project_root / 'data' / 'orchestrator' / 'runs.db'


def _save_pause_row(project_root: Path, reason: str, pause_class: PauseClass) -> str:
    """Persist a runs.db pause row the way the orchestrator does; returns its pause_at."""
    db_path = _runs_db_path(project_root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    pause_at = datetime.now(UTC).isoformat()
    RunStore(db_path).save_scheduler_pause(
        project_id='dark_factory',
        reason=reason,
        pause_at_iso=pause_at,
        set_by_run_id='run-1',
        pause_class=pause_class,
    )
    return pause_at


_SNAPSHOT_READ_BUDGET_MS = 50


def _median_thread_cpu_ms(call: Callable[[], object], *, warmup: int, samples: int) -> float:
    """Median CPU time, in ms, that ``call`` spends on the calling thread.

    Time spent waiting for a CPU on a loaded host is not charged to ``call``;
    ``TestMedianThreadCpuMs`` pins that behaviour.
    """
    for _ in range(warmup):
        call()
    deltas_ms: list[float] = []
    for _ in range(samples):
        started = time.thread_time()
        call()
        deltas_ms.append((time.thread_time() - started) * 1000)
    return statistics.median(deltas_ms)


# ===========================================================================
# Step-19: get_scheduler_state tool
# ===========================================================================


class TestGetSchedulerStateTool:
    """get_scheduler_state reads the on-disk JSON snapshot."""

    @pytest.mark.asyncio
    async def test_returns_snapshot_from_disk(self, tmp_path, mcp_server):
        """An older producer's body comes back with the keys it lacks at their defaults."""
        synthetic = {
            'skip_counts': {'T1': 3},
            'parks': {'T2': {'modules': ['m/src'], 'installed_at': '2026-01-01T00:00:00+00:00'}},
            'effective_priorities': {'T1': 'high'},
            'pin_queue': [{'task_id': 'T3', 'order': 1}],
            'overrides': {'T1': {'boost_tier': 'high', 'pinned': False,
                                 'reserve_now': False, 'ttl_until': None}},
            'current_holders': {'m/src': 'T4'},
            'is_paused': True,
            'pause_reason': 'park-stop: 5 tasks parked in 1h',
            'snapshot_at': '2026-05-14T12:00:00+00:00',
        }
        _write_snapshot(tmp_path, synthetic)

        result = await _get_scheduler_state(mcp_server, tmp_path)
        age = result.pop('snapshot_age_s')
        assert isinstance(age, float)
        assert age > 0
        expected = {**_COLD_START, **synthetic}
        del expected['snapshot_age_s']
        assert result == expected

    @pytest.mark.asyncio
    async def test_cold_start_returns_every_key_and_a_null_snapshot_at(
        self, tmp_path, mcp_server
    ):
        """B6: with no scheduler_state.json, every key comes back empty."""
        result = await _get_scheduler_state(mcp_server, tmp_path)
        assert result == _COLD_START

    @pytest.mark.asyncio
    async def test_returns_the_values_one_scheduler_write_produced(self, tmp_path, mcp_server):
        """B6: after one real scheduler write the tool returns exactly what it wrote."""
        scheduler = Scheduler(
            OrchestratorConfig(project_root=tmp_path, lock_depth=3, max_per_module=1),
        )
        scheduler.finish_startup()
        scheduler.lock_table.install_parks('P', ['pin/mod'], PinOrder(1))
        scheduler.record_requeue(
            'T1', phase='execute', reason='agent API error: HTTP 529', detail='',
            run_id='run-1', cost_usd=0.0, api_error_status=529,
        )
        scheduler.release('T1', requeued=True)
        await scheduler.flush_state_snapshot()

        result = await _get_scheduler_state(mcp_server, tmp_path)

        written = json.loads(scheduler_state_json(tmp_path).read_text())
        assert {key: result[key] for key in written} == written
        assert set(result) == set(written) | _READER_FIELDS
        assert result['lock_depth'] == 3
        assert 'P' in result['pin_reservations']
        assert set(result['requeue_cooldowns']['T1']) == _REQUEUE_COOLDOWN_FIELDS
        assert isinstance(result['snapshot_at'], str)

    @pytest.mark.asyncio
    async def test_reports_the_structured_pause_class_a_scheduler_holds(
        self, tmp_path, mcp_server
    ):
        scheduler = Scheduler(OrchestratorConfig(project_root=tmp_path, max_per_module=1))
        scheduler.finish_startup()
        scheduler.pause('cost_ceiling_orch_exceeded', PauseClass.COST_CEILING)
        await scheduler.flush_state_snapshot()

        result = await _get_scheduler_state(mcp_server, tmp_path)

        assert result['is_paused'] is True
        assert result['pause_reason'] == 'cost_ceiling_orch_exceeded'
        assert result['pause_class'] == 'cost_ceiling'

    @pytest.mark.asyncio
    async def test_unknown_key_from_a_newer_producer_is_not_returned(
        self, tmp_path, mcp_server
    ):
        _write_snapshot(tmp_path, {**_SNAPSHOT_WITH_PARK_STACKS, 'added_by_a_newer_producer': 1})
        result = await _get_scheduler_state(mcp_server, tmp_path)
        assert set(result) == set(_COLD_START)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'body', ['{not json', '[]', '{"lock_depth": true}'],
        ids=['invalid-json', 'non-object', 'malformed-shape'],
    )
    async def test_unparseable_snapshot_reads_as_cold_start_and_warns(
        self, tmp_path, mcp_server, caplog, body
    ):
        _write_snapshot_text(tmp_path, body)
        with caplog.at_level(logging.WARNING, logger='shared.scheduler_state'):
            result = await _get_scheduler_state(mcp_server, tmp_path)
        assert result == _COLD_START
        assert any(
            r.levelno == logging.WARNING and r.name == 'shared.scheduler_state'
            for r in caplog.records
        ), [r.getMessage() for r in caplog.records]

    @pytest.mark.asyncio
    async def test_a_flushed_pause_and_its_row_agree(self, tmp_path, mcp_server):
        """PRD boundary row 3: pause, flush, persist the row; the reply agrees and is fresh."""
        scheduler = Scheduler(OrchestratorConfig(project_root=tmp_path, max_per_module=1))
        scheduler.finish_startup()
        before = datetime.now(UTC)
        scheduler.pause('cost_ceiling_orch_exceeded', PauseClass.COST_CEILING)
        await scheduler.flush_state_snapshot()
        pause_at = _save_pause_row(tmp_path, 'cost_ceiling_orch_exceeded', PauseClass.COST_CEILING)

        result = await _get_scheduler_state(mcp_server, tmp_path)

        assert result['is_paused'] is True
        assert result['pause_disagreement'] is False
        assert datetime.fromisoformat(result['snapshot_at']) >= before
        assert result['snapshot_age_s'] is not None
        assert result['pause_row'] == {
            'reason': 'cost_ceiling_orch_exceeded',
            'pause_at': pause_at,
            'pause_class': 'cost_ceiling',
        }

    @pytest.mark.asyncio
    async def test_a_stale_running_snapshot_over_a_pause_row_serves_the_row(
        self, tmp_path, mcp_server
    ):
        """PRD boundary row 4: the snapshot says running, the runs.db row says paused."""
        _write_snapshot(
            tmp_path,
            SchedulerStateSnapshot(is_paused=False, snapshot_at=datetime.now(UTC)).to_json(),
        )
        _save_pause_row(tmp_path, 'cost_ceiling_orch_exceeded', PauseClass.COST_CEILING)

        result = await _get_scheduler_state(mcp_server, tmp_path)

        assert result['is_paused'] is True
        assert result['pause_reason'] == 'cost_ceiling_orch_exceeded'
        assert result['pause_class'] == 'cost_ceiling'
        assert result['pause_disagreement'] is True

    @pytest.mark.asyncio
    async def test_invalid_project_root_returns_validation_error(
        self, tmp_path, mcp_server
    ):
        """Empty string project_root triggers the ValidationError envelope."""
        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_state',
            {'project_root': ''},
        )
        assert isinstance(result, dict), f'Expected dict, got {type(result)}'
        assert result.get('error_type') == 'ValidationError', (
            f'Expected ValidationError, got {result!r}'
        )
        assert 'error' in result

    def test_read_scheduler_state_passes_park_stack_entries_through(self, tmp_path):
        """Park-stack entries are open records: every key survives the parse."""
        _write_snapshot(tmp_path, _SNAPSHOT_WITH_PARK_STACKS)

        result = read_scheduler_state(tmp_path)
        assert result.park_stacks == {
            module: tuple(entries) for module, entries in _PARK_STACKS_FIXTURE.items()
        }

    @pytest.mark.asyncio
    async def test_get_scheduler_state_surfaces_park_stacks(
        self, tmp_path, mcp_server
    ):
        """get_scheduler_state MCP tool surfaces park_stacks from a snapshot on disk.

        GREEN-from-start end-to-end regression guard: verifies the full chain
        (json.loads → asyncio.to_thread → MCP tool) does not drop park_stacks.
        Catches a future whitelist/filter at any layer in the stack.
        """
        _write_snapshot(tmp_path, _SNAPSHOT_WITH_PARK_STACKS)

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_state',
            {'project_root': str(tmp_path)},
        )
        assert result['park_stacks'] == _PARK_STACKS_FIXTURE, (
            f'Expected park_stacks surfaced end-to-end, got {result.get("park_stacks")!r}'
        )


class TestServedSchedulerState:
    def test_is_paused_follows_the_pause_row(self, tmp_path):
        _write_snapshot(
            tmp_path,
            {'is_paused': False, 'snapshot_at': (datetime.now(UTC) - timedelta(hours=1)).isoformat()},
        )
        _save_pause_row(tmp_path, 'operator halt', PauseClass.OPERATOR)

        served = served_scheduler_state(tmp_path)

        assert isinstance(served, CheckedSchedulerState)
        assert served.is_paused is True


class TestReadSchedulerStateStrict:
    """The strict reader tells an absent snapshot from one it cannot read."""

    def test_an_absent_snapshot_reads_as_none(self, tmp_path):
        assert read_scheduler_state_strict(tmp_path) is None

    def test_a_present_snapshot_is_returned_with_its_holders(self, tmp_path):
        _write_snapshot(
            tmp_path, {'current_holders': {'m/src': '42'}, 'held_by_task': {'7': ['m/src']}},
        )

        result = read_scheduler_state_strict(tmp_path)

        assert result is not None
        assert result.holder_task_ids() == frozenset({'42', '7'})

    @pytest.mark.parametrize(
        'body', ['', '{not json', '[]', '{"lock_depth": true}'],
        ids=['empty', 'invalid-json', 'non-object', 'malformed-shape'],
    )
    def test_an_unparseable_snapshot_raises_naming_the_path(self, tmp_path, body):
        _write_snapshot_text(tmp_path, body)

        with pytest.raises(SchedulerStateUnreadable) as exc:
            read_scheduler_state_strict(tmp_path)

        assert exc.value.path == scheduler_state_json(tmp_path)
        assert str(scheduler_state_json(tmp_path)) in str(exc.value)
        assert read_scheduler_state(tmp_path) == SchedulerStateSnapshot.empty()

    def test_an_unreadable_path_raises_rather_than_reading_as_absent(self, tmp_path):
        scheduler_state_json(tmp_path).mkdir(parents=True)

        with pytest.raises(SchedulerStateUnreadable):
            read_scheduler_state_strict(tmp_path)

        assert read_scheduler_state(tmp_path) == SchedulerStateSnapshot.empty()


# ===========================================================================
# Step-21: get_scheduler_events tool
# ===========================================================================

_EVENTS_SCHEMA = """\
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    run_id      TEXT    NOT NULL,
    task_id     TEXT,
    event_type  TEXT    NOT NULL,
    phase       TEXT,
    role        TEXT,
    data        TEXT    DEFAULT '{}',
    cost_usd    REAL,
    duration_ms INTEGER
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
"""


def _seed_runs_db(project_root: Path, rows: list[dict]) -> Path:
    """Create runs.db and insert rows with controlled timestamps.

    Each row dict supports keys: timestamp, run_id, task_id, event_type, data.
    """
    db_path = project_root / 'data' / 'orchestrator' / 'runs.db'
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(_EVENTS_SCHEMA)
        for row in rows:
            conn.execute(
                'INSERT INTO events '
                '(timestamp, run_id, task_id, event_type, data) '
                'VALUES (?, ?, ?, ?, ?)',
                (
                    row['timestamp'],
                    row.get('run_id', 'run-1'),
                    row.get('task_id'),
                    row['event_type'],
                    json.dumps(row.get('data', {})),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


class TestGetSchedulerEventsTool:
    """get_scheduler_events reads events from runs.db."""

    @pytest.mark.asyncio
    async def test_returns_events_from_runs_db(self, tmp_path, mcp_server):
        """Tool returns three events in newest-first order."""
        rows = [
            {'timestamp': '2026-05-14T10:00:00+00:00', 'event_type': 'task_skipped',
             'task_id': 'T1', 'data': {'reason': 'held'}},
            {'timestamp': '2026-05-14T11:00:00+00:00', 'event_type': 'lock_acquired',
             'task_id': 'T2', 'data': {'module': 'm/src'}},
            {'timestamp': '2026-05-14T12:00:00+00:00', 'event_type': 'lock_released',
             'task_id': 'T3', 'data': {}},
        ]
        _seed_runs_db(tmp_path, rows)

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(tmp_path)},
        )
        assert isinstance(result, dict), f'Expected dict, got {type(result)!r}'
        events = result['events']
        assert result['count'] == 3, f'Expected count=3, got {result["count"]}'
        # newest-first order
        assert events[0]['event_type'] == 'lock_released'
        assert events[1]['event_type'] == 'lock_acquired'
        assert events[2]['event_type'] == 'task_skipped'
        # data is a parsed dict, not a string
        assert isinstance(events[2]['data'], dict)
        assert events[2]['data'] == {'reason': 'held'}

    @pytest.mark.asyncio
    async def test_event_types_filter(self, tmp_path, mcp_server):
        """Tool returns only rows matching the requested event_types."""
        rows = [
            {'timestamp': '2026-05-14T10:00:00+00:00', 'event_type': 'task_skipped',
             'task_id': 'T1'},
            {'timestamp': '2026-05-14T11:00:00+00:00', 'event_type': 'lock_acquired',
             'task_id': 'T2'},
            {'timestamp': '2026-05-14T12:00:00+00:00', 'event_type': 'task_skipped',
             'task_id': 'T3'},
        ]
        _seed_runs_db(tmp_path, rows)

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(tmp_path), 'event_types': ['task_skipped']},
        )
        assert result['count'] == 2, f'Expected count=2, got {result["count"]}'
        assert all(e['event_type'] == 'task_skipped' for e in result['events'])

    @pytest.mark.asyncio
    async def test_since_filter(self, tmp_path, mcp_server):
        """Tool returns only events at or after the `since` timestamp."""
        rows = [
            {'timestamp': '2026-05-14T09:00:00+00:00', 'event_type': 'task_skipped',
             'task_id': 'T1'},
            {'timestamp': '2026-05-14T11:00:00+00:00', 'event_type': 'lock_acquired',
             'task_id': 'T2'},
            {'timestamp': '2026-05-14T12:00:00+00:00', 'event_type': 'lock_released',
             'task_id': 'T3'},
        ]
        _seed_runs_db(tmp_path, rows)

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(tmp_path), 'since': '2026-05-14T10:00:00+00:00'},
        )
        assert result['count'] == 2, f'Expected count=2, got {result["count"]}'
        # Only T2 and T3 are >= 10:00
        returned_tasks = {e['task_id'] for e in result['events']}
        assert returned_tasks == {'T2', 'T3'}

    @pytest.mark.asyncio
    async def test_limit_caps_results(self, tmp_path, mcp_server):
        """Tool caps results to the `limit` parameter."""
        rows = [
            {'timestamp': f'2026-05-14T0{i}:00:00+00:00', 'event_type': 'task_skipped',
             'task_id': f'T{i}'}
            for i in range(5)
        ]
        _seed_runs_db(tmp_path, rows)

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(tmp_path), 'limit': 2},
        )
        assert result['count'] == 2, f'Expected count=2, got {result["count"]}'
        assert len(result['events']) == 2

    @pytest.mark.asyncio
    async def test_returns_empty_when_db_missing(self, tmp_path, mcp_server):
        """Tool returns empty result when runs.db does not exist."""
        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(tmp_path)},
        )
        assert result == {'events': [], 'count': 0}, (
            f'Expected empty result, got {result!r}'
        )

    @pytest.mark.asyncio
    async def test_invalid_project_root_returns_validation_error(
        self, tmp_path, mcp_server
    ):
        """Empty string project_root triggers the ValidationError envelope."""
        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': ''},
        )
        assert isinstance(result, dict), f'Expected dict, got {type(result)}'
        assert result.get('error_type') == 'ValidationError', (
            f'Expected ValidationError, got {result!r}'
        )

    @pytest.mark.asyncio
    async def test_read_scheduler_events_builds_uri_via_path_as_uri(
        self, tmp_path, mcp_server
    ):
        """read_scheduler_events must build the SQLite connect URI in canonical file:/// form.

        Verifies that the connect string passed to aiosqlite.connect starts with
        ``file:///``, ends with ``?mode=ro``, carries ``uri=True``, and that the
        path portion contains no unencoded ``?`` characters.  Exact formula is not
        re-derived (that would be a change-detector); the implementation-independent
        checks below fully enforce the URI canonicalization contract.
        """
        from unittest.mock import patch

        import aiosqlite as _aiosqlite

        _seed_runs_db(
            tmp_path,
            [
                {
                    'timestamp': '2026-05-14T12:00:00+00:00',
                    'event_type': 'lock_released',
                    'task_id': 'T1',
                    'data': {},
                }
            ],
        )

        real_connect = _aiosqlite.connect
        captured_uri = None
        captured_uri_kwarg = None

        # spy must be a plain function (not async): aiosqlite.connect() returns a
        # _ConnectionContextManager that supports `async with`, not a coroutine.
        # Wrapping in `async def` would return a coroutine instead, breaking __aexit__.
        def spy(*args, **kwargs):
            nonlocal captured_uri, captured_uri_kwarg
            captured_uri = args[0] if args else None
            captured_uri_kwarg = kwargs.get('uri')
            return real_connect(*args, **kwargs)

        with patch('aiosqlite.connect', spy):
            result = await mcp_server._tool_manager.call_tool(
                'get_scheduler_events',
                {'project_root': str(tmp_path)},
            )

        assert isinstance(result, dict), f'Expected dict, got {type(result)!r}'
        assert 'count' in result, (
            f"Expected 'count' key (got error envelope instead): {result!r}"
        )
        assert result['count'] == 1, f'Expected count=1, got {result!r}'
        assert captured_uri is not None
        assert captured_uri.startswith('file:///'), (
            f'Expected file:/// form (Path.as_uri()), got {captured_uri!r}'
        )
        assert captured_uri_kwarg is True, (
            f'Expected uri=True kwarg, got uri={captured_uri_kwarg!r}'
        )
        # Implementation-independent checks (don't mirror as_uri() formula):
        assert captured_uri.endswith('?mode=ro'), (
            f'URI must end with ?mode=ro, got {captured_uri!r}'
        )
        # Path portion must not contain a literal '?' (reserved chars must be %-encoded).
        path_portion = captured_uri.removesuffix('?mode=ro')
        assert '?' not in path_portion, (
            f'Unencoded ? in path portion of URI: {captured_uri!r}'
        )
        # Canonicalization check: path portion must equal the *resolved* db path URI.
        # If .resolve() were dropped from production, this would catch the regression on
        # platforms where tmp_path contains symlink components (e.g. /tmp -> /private/tmp
        # on macOS).
        resolved_db = (tmp_path / 'data' / 'orchestrator' / 'runs.db').resolve()
        assert path_portion == resolved_db.as_uri(), (
            f'URI path portion does not match resolved-path URI; '
            f'got {path_portion!r}, want {resolved_db.as_uri()!r}'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize('fragment', ['has?question', 'has#hash', 'has%41literal'])
    async def test_handles_uri_reserved_chars_in_project_root(
        self, tmp_path, mcp_server, fragment
    ):
        """Tool returns events even when project_root path contains URI-reserved chars.

        Linux filesystems accept '?', '#', and '%' in directory names.  Without
        URL-encoding the db_path before embedding it in the SQLite URI
        (``file:<path>?mode=ro``), those characters are misinterpreted: '?' and
        '#' as URI query-string / fragment delimiters (causing aiosqlite to fail
        or open the wrong file), and a literal '%41' as the percent-encoded form
        of 'A' (silently opening a different file path).  All three cases surface
        as ``{'error': ..., 'error_type': ...}`` (no 'count' key) instead of
        the expected ``{'events': [...], 'count': 1}`` shape.  This test is the
        regression canary for task 1331.
        """
        project_root = tmp_path / fragment
        project_root.mkdir()
        _seed_runs_db(
            project_root,
            [
                {
                    'timestamp': '2026-05-14T12:00:00+00:00',
                    'event_type': 'lock_released',
                    'task_id': 'T1',
                    'data': {},
                }
            ],
        )

        result = await mcp_server._tool_manager.call_tool(
            'get_scheduler_events',
            {'project_root': str(project_root)},
        )
        assert isinstance(result, dict), f'Expected dict, got {type(result)!r}'
        assert 'count' in result, (
            f"Expected 'count' key (got error envelope instead): {result!r}"
        )
        assert result['count'] == 1, f'Expected count=1, got {result!r}'
        events = result['events']
        assert len(events) == 1
        assert events[0]['event_type'] == 'lock_released'


# ===========================================================================
# Step-23: get_scheduler_state performance
# ===========================================================================


def _burn_60ms_of_thread_cpu() -> None:
    started = time.thread_time()
    while time.thread_time() - started < 0.06:
        pass


class TestMedianThreadCpuMs:
    """The perf instrument charges the calling thread's CPU work, and nothing else."""

    def test_time_spent_off_cpu_is_not_charged(self):
        median_ms = _median_thread_cpu_ms(
            lambda: time.sleep(0.06), warmup=0, samples=3,
        )
        assert median_ms < _SNAPSHOT_READ_BUDGET_MS, (
            f'A 60ms sleep was charged {median_ms:.3f}ms; off-CPU time must '
            f'not count against the {_SNAPSHOT_READ_BUDGET_MS}ms budget'
        )

    def test_cpu_work_on_other_threads_is_not_charged(self):
        def wait_for_another_thread_to_burn_60ms():
            worker = threading.Thread(target=_burn_60ms_of_thread_cpu)
            worker.start()
            worker.join()

        median_ms = _median_thread_cpu_ms(
            wait_for_another_thread_to_burn_60ms, warmup=0, samples=3,
        )
        assert median_ms < _SNAPSHOT_READ_BUDGET_MS, (
            f'60ms of CPU work on another thread was charged {median_ms:.3f}ms; '
            f'other threads in the worker must not count against the '
            f'{_SNAPSHOT_READ_BUDGET_MS}ms budget'
        )

    def test_cpu_work_is_charged(self):
        median_ms = _median_thread_cpu_ms(
            _burn_60ms_of_thread_cpu, warmup=0, samples=3,
        )
        assert median_ms >= _SNAPSHOT_READ_BUDGET_MS, (
            f'60ms of CPU work was charged only {median_ms:.3f}ms; it must '
            f'trip the {_SNAPSHOT_READ_BUDGET_MS}ms budget'
        )


class TestSnapshotPerformance:
    """A 1500-task `read_scheduler_state` must cost under 50ms of thread CPU.

    Orchestrator snapshot-read budget; regression canary for task 1230.
    """

    def test_read_scheduler_state_under_50ms_for_1500_tasks(self, tmp_path):
        """Median thread-CPU cost for a 1500-task snapshot is < 50ms (task 1230 acceptance criterion)."""
        n = 1500
        snapshot = {
            'skip_counts': {f'T{i}': i % 5 for i in range(n)},
            'parks': {
                f'T{i}': {'modules': [f'm{i}/src'], 'installed_at': '2026-05-14T00:00:00+00:00'}
                for i in range(0, n, 10)
            },
            'effective_priorities': {f'T{i}': 'medium' for i in range(n)},
            'pin_queue': [{'task_id': f'T{i}', 'order': i} for i in range(10)],
            'overrides': {
                f'T{i}': {'boost_tier': 'high', 'pinned': False,
                           'reserve_now': False, 'ttl_until': None}
                for i in range(0, n, 5)
            },
            'current_holders': {f'm{i}/src': f'T{i}' for i in range(n)},
            'snapshot_at': '2026-05-14T12:00:00+00:00',
        }
        _write_snapshot(tmp_path, snapshot)

        # A skeleton fallback or truncated payload would make the budget trivially pass.
        skip_count = len(read_scheduler_state(tmp_path).skip_counts)
        assert skip_count == n, (
            f'Expected {n} skip_counts entries, got {skip_count}: skeleton '
            f'fallback or truncated payload'
        )

        # Times the sync helper: the MCP tool runs it via asyncio.to_thread, so its
        # CPU would land on a worker thread this clock does not see. Do NOT loosen the budget.
        median_ms = _median_thread_cpu_ms(
            lambda: read_scheduler_state(tmp_path), warmup=2, samples=20,
        )
        assert median_ms < _SNAPSHOT_READ_BUDGET_MS, (
            f'Median thread-CPU {median_ms:.1f}ms exceeds the '
            f'{_SNAPSHOT_READ_BUDGET_MS}ms snapshot-read budget (task 1230)'
        )

        # served_scheduler_state is the helper the get_scheduler_state tool runs in
        # asyncio.to_thread, so it carries the same budget. The seeded pause row
        # makes the timed read open runs.db and SELECT it, not stop at a missing file.
        _save_pause_row(tmp_path, 'cost_ceiling_orch_exceeded', PauseClass.COST_CEILING)
        served = served_scheduler_state(tmp_path)
        assert len(served.skip_counts) == n
        assert served.pause_row is not None
        served_median_ms = _median_thread_cpu_ms(
            lambda: served_scheduler_state(tmp_path), warmup=2, samples=20,
        )
        assert served_median_ms < _SNAPSHOT_READ_BUDGET_MS, (
            f'Median thread-CPU {served_median_ms:.1f}ms of served_scheduler_state exceeds '
            f'the {_SNAPSHOT_READ_BUDGET_MS}ms snapshot-read budget (task 1230)'
        )
