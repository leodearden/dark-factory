"""FalkorServerAlarm: one record when FalkorDB restarts while fused-memory keeps running (task 7797).

No FalkorDB I/O: the server is a fake with the alarm's two reads, the clock is
a fake, and every record lands in a real escalation queue under tmp_path.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from redis.exceptions import BusyLoadingError
from shared.project_layout import escalation_queue_dir
from shared.testing_virtual_clock import virtual_clock_test

from fused_memory.backends.falkor_server_identity import FalkorServerIdentity
from fused_memory.backends.falkor_server_settings import FalkorServerSettings
from fused_memory.config.schema import FalkorServerAlarmConfig
from fused_memory.middleware import _folded_escalation
from fused_memory.services.falkor_server_alarm import (
    ANCHOR_TASK_IDS,
    FalkorAlarmKind,
    FalkorServerAlarm,
    start_falkor_server_alarm,
)

pytestmark = pytest.mark.skipif(
    not _folded_escalation.HAS_ESCALATION,
    reason='escalation package unavailable (minimal env)',
)

_ROLE = 'fused-memory/falkordb-server-alarm'
_ALARM_LOGGER = 'fused_memory.services.falkor_server_alarm'
_START = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
_A_DAY = 86400
_TICK = 60
_OK = FalkorServerSettings(expected_graph_timeout_ms=30000, graph_timeout_ms=30000, appendonly='yes')
_RESTART_ANCHOR = ANCHOR_TASK_IDS[FalkorAlarmKind.RESTART]


def _records(root: Path) -> list[dict]:
    records = (json.loads(p.read_text()) for p in escalation_queue_dir(root).rglob('esc-*.json'))
    return [r for r in records if r['agent_role'] == _ROLE and r['status'] == 'pending']


def _under(root: Path, anchor: str) -> list[dict]:
    return [r for r in _records(root) if r['task_id'] == anchor]


class _FakeServer:
    def __init__(
        self, *, run_id: str = 'r1', uptime_seconds: int = _A_DAY,
        settings: FalkorServerSettings = _OK,
    ) -> None:
        self.run_id = run_id
        self.uptime_seconds = uptime_seconds
        self.settings = settings
        self.identity_error: Exception | None = None
        self.settings_error: Exception | None = None

    async def read_server_identity(self) -> FalkorServerIdentity:
        if self.identity_error is not None:
            raise self.identity_error
        return FalkorServerIdentity(self.run_id, self.uptime_seconds)

    async def read_server_settings(self) -> FalkorServerSettings:
        if self.settings_error is not None:
            raise self.settings_error
        return self.settings


class _HungIdentityServer(_FakeServer):
    async def read_server_identity(self) -> FalkorServerIdentity:
        await asyncio.Event().wait()
        raise AssertionError('unreachable: the event never fires')


class _Clock:
    def __init__(self, now: datetime = _START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _alarm(server: _FakeServer, clock: _Clock, root: Path) -> FalkorServerAlarm:
    return FalkorServerAlarm(
        server,
        project_root=str(root),
        config=FalkorServerAlarmConfig(read_timeout_seconds=0.05),
        clock=clock,
    )


async def _tick(alarm: FalkorServerAlarm, clock: _Clock, server: _FakeServer, seconds: int = _TICK):
    clock.advance(seconds)
    server.uptime_seconds += seconds
    return await alarm.check()


class TestNoRestart:
    @pytest.mark.asyncio
    async def test_a_healthy_server_raises_nothing(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)

        for _ in range(10):
            assert await _tick(alarm, clock, server) == ()

        assert _records(tmp_path) == []

    @pytest.mark.asyncio
    async def test_a_server_started_before_fused_memory_is_not_a_restart(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer(run_id='never-seen', uptime_seconds=500)
        alarm = _alarm(server, clock, tmp_path)

        assert await _tick(alarm, clock, server) == ()
        assert _records(tmp_path) == []

    @pytest.mark.asyncio
    async def test_whole_second_uptime_truncation_is_within_the_slack(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer(uptime_seconds=100)
        alarm = _alarm(server, clock, tmp_path)
        clock.advance(100.6)

        assert await alarm.check() == ()
        assert _records(tmp_path) == []


class TestRestart:
    @pytest.mark.asyncio
    async def test_one_restart_files_one_alarm(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        for _ in range(5):
            await _tick(alarm, clock, server)
        server.run_id, server.uptime_seconds = 'r2', 30

        [fired] = await alarm.check()

        assert fired.kind is FalkorAlarmKind.RESTART
        [record] = _records(tmp_path)
        assert record['task_id'] == _RESTART_ANCHOR
        assert record['level'] == 1
        assert record['category'] == 'risk_identified'
        assert record['severity'] == 'blocking'
        started = clock.now - timedelta(seconds=30)
        assert f'{started:%Y-%m-%dT%H:%M:%SZ}' in record['summary']
        assert 'a crash or a manual restart' in record['summary']
        assert 'run_id=r2' in record['detail'].splitlines()
        assert 'ExecStartPre' in record['detail']
        assert 'before fused-memory starts' in record['detail']
        assert "docker logs docker-falkordb-1 | grep -a 'crashed by signal'" in (
            record['suggested_action']
        )

    @pytest.mark.asyncio
    async def test_repeat_ticks_on_the_same_run_id_file_nothing_more(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        for _ in range(5):
            await _tick(alarm, clock, server)
        server.run_id, server.uptime_seconds = 'r2', 30
        await alarm.check()

        for _ in range(5):
            assert await _tick(alarm, clock, server) == ()

        assert len(_records(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_a_second_restart_files_a_new_alarm(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        for _ in range(5):
            await _tick(alarm, clock, server)
        server.run_id, server.uptime_seconds = 'r2', 30
        await alarm.check()
        for _ in range(5):
            await _tick(alarm, clock, server)
        server.run_id, server.uptime_seconds = 'r3', 20

        [fired] = await alarm.check()

        assert fired.kind is FalkorAlarmKind.RESTART
        assert len(_under(tmp_path, _RESTART_ANCHOR)) == 2


class TestTheLoadingWindow:
    @pytest.mark.asyncio
    async def test_failing_reads_through_loading_wait_then_the_restart_alarms_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        for _ in range(2):
            await _tick(alarm, clock, server)
        loading = BusyLoadingError('Redis is loading the dataset in memory')
        server.identity_error = server.settings_error = loading

        with caplog.at_level(logging.WARNING, logger=_ALARM_LOGGER):
            for _ in range(180 // _TICK):
                assert await _tick(alarm, clock, server) == ()

        assert _records(tmp_path) == []
        assert any(
            r.name == _ALARM_LOGGER and r.levelno == logging.WARNING
            and 'identity' in r.getMessage()
            for r in caplog.records
        )

        server.identity_error = server.settings_error = None
        server.run_id, server.uptime_seconds = 'r2', 200
        clock.advance(_TICK)
        fired = await alarm.check()

        assert [a.kind for a in fired] == [FalkorAlarmKind.RESTART]
        assert [r['task_id'] for r in _records(tmp_path)] == [_RESTART_ANCHOR]

    @pytest.mark.asyncio
    async def test_settings_errors_while_info_answers_raise_nothing(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)
        server.settings = FalkorServerSettings(
            expected_graph_timeout_ms=30000,
            graph_timeout_ms=None,
            appendonly='yes',
            read_errors=("GRAPH.CONFIG GET TIMEOUT: BusyLoadingError('loading')",),
        )

        for _ in range(180 // _TICK):
            assert await _tick(alarm, clock, server) == ()

        assert _records(tmp_path) == []


class TestAHungRead:
    @virtual_clock_test
    async def test_a_hung_read_is_bounded_and_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        clock, server = _Clock(), _HungIdentityServer()
        alarm = _alarm(server, clock, tmp_path)

        with caplog.at_level(logging.WARNING, logger=_ALARM_LOGGER):
            assert await asyncio.wait_for(alarm.check(), timeout=2) == ()

        assert any(
            r.name == _ALARM_LOGGER and r.levelno == logging.WARNING for r in caplog.records
        )


_SHORTFALL_ANCHOR = ANCHOR_TASK_IDS[FalkorAlarmKind.SETTINGS_SHORTFALL]
_UNREADABLE_ANCHOR = ANCHOR_TASK_IDS[FalkorAlarmKind.UNREADABLE]
_PATIENCE_TICKS = int(FalkorServerAlarmConfig().unreadable_alarm_after_seconds // _TICK)


def _settings(*, graph_timeout_ms: int | None = 30000, appendonly: str | None = 'yes',
              read_errors: tuple[str, ...] = ()) -> FalkorServerSettings:
    return FalkorServerSettings(
        expected_graph_timeout_ms=30000, graph_timeout_ms=graph_timeout_ms,
        appendonly=appendonly, read_errors=read_errors,
    )


_LOW_TIMEOUT = _settings(graph_timeout_ms=1000)
_LOW_TIMEOUT_NO_AOF = _settings(graph_timeout_ms=1000, appendonly='no')
_ERRORS_ONLY = _settings(
    graph_timeout_ms=None, appendonly=None,
    read_errors=("GRAPH.CONFIG GET TIMEOUT: ConnectionError('refused')",),
)


def _kinds(alarms) -> list[FalkorAlarmKind]:
    return [a.kind for a in alarms]


class TestSettingsShortfall:
    @pytest.mark.asyncio
    async def test_one_shortfall_files_one_alarm(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer(settings=_LOW_TIMEOUT)
        alarm = _alarm(server, clock, tmp_path)

        fired = await _tick(alarm, clock, server)

        assert _kinds(fired) == [FalkorAlarmKind.SETTINGS_SHORTFALL]
        [record] = _records(tmp_path)
        assert record['task_id'] == _SHORTFALL_ANCHOR
        assert record['level'] == 1
        assert record['category'] == 'risk_identified'
        assert record['severity'] == 'blocking'
        assert _LOW_TIMEOUT.shortfalls[0] in record['summary']
        detail = record['detail'].splitlines()
        assert 'graph_timeout_ms=1000' in detail
        assert 'appendonly=yes' in detail
        assert 'FalkorDB settings and the recreate gate' in record['suggested_action']
        assert 'fused-memory never sets' in record['suggested_action']

    @pytest.mark.asyncio
    async def test_the_same_shortfall_on_repeat_ticks_files_nothing_more(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer(settings=_LOW_TIMEOUT)
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)

        for _ in range(5):
            assert await _tick(alarm, clock, server) == ()

        assert len(_records(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_a_different_shortfall_text_is_a_new_event_folded_into_the_open_record(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer(settings=_LOW_TIMEOUT)
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)
        server.settings = _LOW_TIMEOUT_NO_AOF

        fired = await _tick(alarm, clock, server)

        assert _kinds(fired) == [FalkorAlarmKind.SETTINGS_SHORTFALL]
        assert len(_under(tmp_path, _SHORTFALL_ANCHOR)) == 1

    @pytest.mark.asyncio
    async def test_an_ok_read_rearms_the_shortfall(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer(settings=_LOW_TIMEOUT)
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)
        server.settings = _OK
        assert await _tick(alarm, clock, server) == ()
        server.settings = _LOW_TIMEOUT

        fired = await _tick(alarm, clock, server)

        assert _kinds(fired) == [FalkorAlarmKind.SETTINGS_SHORTFALL]

    @pytest.mark.asyncio
    async def test_a_read_error_alone_is_not_a_shortfall(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer(settings=_ERRORS_ONLY)
        alarm = _alarm(server, clock, tmp_path)

        assert await _tick(alarm, clock, server) == ()
        assert _under(tmp_path, _SHORTFALL_ANCHOR) == []

    @pytest.mark.asyncio
    async def test_a_read_error_does_not_rearm_the_shortfall(self, tmp_path: Path) -> None:
        clock, server = _Clock(), _FakeServer(settings=_LOW_TIMEOUT)
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)
        server.settings = _ERRORS_ONLY
        await _tick(alarm, clock, server)
        server.settings = _LOW_TIMEOUT

        assert await _tick(alarm, clock, server) == ()


class TestPersistentlyUnreadable:
    @staticmethod
    async def _fail_until_alarm(
        alarm: FalkorServerAlarm, clock: _Clock, server: _FakeServer,
    ) -> tuple[datetime, tuple]:
        server.identity_error = server.settings_error = ConnectionError('refused')
        assert await _tick(alarm, clock, server) == ()
        since = clock.now
        for _ in range(_PATIENCE_TICKS - 1):
            assert await _tick(alarm, clock, server) == ()
        return since, await _tick(alarm, clock, server)

    @pytest.mark.asyncio
    async def test_reads_failing_past_the_patience_file_one_alarm(
        self, tmp_path: Path,
    ) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        await _tick(alarm, clock, server)

        since, fired = await self._fail_until_alarm(alarm, clock, server)

        assert _kinds(fired) == [FalkorAlarmKind.UNREADABLE]
        [record] = _records(tmp_path)
        assert record['task_id'] == _UNREADABLE_ANCHOR
        assert record['level'] == 1
        assert record['category'] == 'risk_identified'
        waited = int((clock.now - since).total_seconds())
        assert f'unreadable for {waited}s' in record['summary']
        assert f'{since:%Y-%m-%dT%H:%M:%SZ}' in record['summary']
        assert "ConnectionError('refused')" in record['summary']
        action = record['suggested_action']
        for needle in (
            'docker ps -a', 'INFO persistence', 'loading:1', 'crashed by signal',
            'FalkorDB settings and the recreate gate',
        ):
            assert needle in action, needle

        for _ in range(3):
            assert await _tick(alarm, clock, server) == ()

    @pytest.mark.asyncio
    async def test_a_clean_read_ends_the_episode(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        clock, server = _Clock(), _FakeServer()
        alarm = _alarm(server, clock, tmp_path)
        await self._fail_until_alarm(alarm, clock, server)
        server.identity_error = server.settings_error = None

        with caplog.at_level(logging.INFO, logger=_ALARM_LOGGER):
            assert await _tick(alarm, clock, server) == ()

        assert any(
            r.name == _ALARM_LOGGER and r.levelno == logging.INFO
            and 'readable again' in r.getMessage()
            for r in caplog.records
        )
        _, fired = await self._fail_until_alarm(alarm, clock, server)

        assert _kinds(fired) == [FalkorAlarmKind.UNREADABLE]


_LOOP_CONFIG = FalkorServerAlarmConfig(check_interval_seconds=0.01, read_timeout_seconds=0.05)


class _CountingServer(_FakeServer):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.identity_reads = 0
        self._read = asyncio.Event()

    async def read_server_identity(self) -> FalkorServerIdentity:
        self.identity_reads += 1
        self._read.set()
        return await super().read_server_identity()

    async def reads(self, count: int) -> None:
        """Return once the server has been read *count* times in all."""
        while self.identity_reads < count:
            self._read.clear()
            await self._read.wait()


async def _stop(task: asyncio.Task[None]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


class TestTheLoop:
    @virtual_clock_test
    async def test_the_loop_reads_the_server_repeatedly(self, tmp_path: Path) -> None:
        server = _CountingServer()
        task = start_falkor_server_alarm(server, _LOOP_CONFIG, project_root=str(tmp_path))
        try:
            await asyncio.wait_for(server.reads(2), timeout=2)
            assert task.get_name() == 'falkor_server_alarm'
        finally:
            await _stop(task)

    @virtual_clock_test
    async def test_cancelling_the_task_ends_it_cleanly(self, tmp_path: Path) -> None:
        server = _CountingServer()
        task = start_falkor_server_alarm(server, _LOOP_CONFIG, project_root=str(tmp_path))
        await asyncio.wait_for(server.reads(1), timeout=2)

        await _stop(task)

        assert task.done()

    @pytest.mark.asyncio
    async def test_a_failed_filing_does_not_stop_the_loop(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        unopenable = escalation_queue_dir(tmp_path).parent
        unopenable.parent.mkdir(parents=True, exist_ok=True)
        unopenable.write_text('a file where the queue directory must go')
        server = _CountingServer(settings=_LOW_TIMEOUT)

        with caplog.at_level(logging.ERROR, logger=_ALARM_LOGGER):
            task = start_falkor_server_alarm(server, _LOOP_CONFIG, project_root=str(tmp_path))
            try:
                await server.reads(3)
            finally:
                await _stop(task)

        assert any(
            r.name == _ALARM_LOGGER and 'could not open the escalation queue' in r.getMessage()
            for r in caplog.records
        )
