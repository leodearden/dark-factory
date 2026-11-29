"""Tests for Harness._sweep_t3_sessions, the orchestrator-startup trigger of the T3 thread sweep.

The scene is a fake T3 (``_fake_t3_server``) this host is paired with, and one
live t3 record in a tmp fleet root whose thread T3 no longer has. The lane's
own sweep behaviour is covered in ``test_spawn_t3_lane.py``; these tests pin
the harness step's wiring: it runs the sweep, waits on it no longer than its
budget, and logs its verdict.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from _fake_t3_server import ENVIRONMENT_ID, FakeT3Server, ToolFailure, ToolSuccess
from _t3_host_isolation import path_without_t3, write_server_runtime

from orchestrator import session_reaper, session_records, spawn_t3_lane
from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness

_GONE_THREAD_ID = 'th-gone'
_SLUG = 'sibling-df-7651-1'


@pytest.fixture
def fleet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fleet_root = tmp_path / 'fleet'
    monkeypatch.setenv('CLAUDE_FLEET_ROOT', str(fleet_root))
    monkeypatch.setenv('PATH', path_without_t3())
    return fleet_root


@pytest.fixture
def t3(tmp_path: Path, fleet: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeT3Server]:
    """A fake T3 the server runtime names, this host paired with it, and no active thread."""
    with FakeT3Server.running() as server:
        t3_home = tmp_path / 't3home'
        write_server_runtime(t3_home, origin=server.origin)
        monkeypatch.setenv('T3CODE_HOME', str(t3_home))
        server.write_paired_credential(fleet)
        server.tool_replies |= {
            't3_thread_list': ToolSuccess({'threads': [], 'nextCursor': None, 'total': 0}),
            't3_thread_read': ToolFailure('thread_not_found', f'Thread {_GONE_THREAD_ID} was not found.'),
        }
        yield server


def _write_live_t3_record(fleet: Path) -> None:
    record = session_records.SessionRecord(
        session_slug=_SLUG,
        status=session_records.Status.RUNNING,
        display=session_records.Display(kind='t3', t3_thread_id=_GONE_THREAD_ID),
    )
    session_records.write_record(record, root=fleet)
    session_records.write_t3_thread_pointer(_GONE_THREAD_ID, _SLUG, root=fleet)
    record_path = session_records.record_path_for_slug(_SLUG, root=fleet)
    written_before_any_listing = record_path.stat().st_mtime - 60
    os.utime(record_path, (written_before_any_listing, written_before_any_listing))


def _harness_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == 'orchestrator.harness']


@pytest.mark.asyncio
class TestSweepT3SessionsAtStartup:
    async def test_a_record_whose_thread_is_gone_is_marked_and_the_verdict_logged(
        self, tmp_path: Path, fleet: Path, t3: FakeT3Server, caplog: pytest.LogCaptureFixture,
    ) -> None:
        _write_live_t3_record(fleet)
        harness = Harness(OrchestratorConfig(project_root=tmp_path))

        with caplog.at_level(logging.INFO, logger='orchestrator.harness'):
            await harness._sweep_t3_sessions()

        record = session_records.read_record(_SLUG, root=fleet)
        assert (record.status, record.exit_code) == (session_records.Status.EXITED, session_reaper.ORPHAN_EXIT_CODE)
        [line] = [record for record in _harness_lines(caplog) if 'swept' in record.getMessage()]
        assert line.levelno == logging.INFO
        assert ENVIRONMENT_ID in line.getMessage()

    async def test_without_a_t3_server_the_step_logs_why_and_writes_nothing(
        self, tmp_path: Path, fleet: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        harness = Harness(OrchestratorConfig(project_root=tmp_path))

        with caplog.at_level(logging.INFO, logger='orchestrator.harness'):
            await harness._sweep_t3_sessions()

        assert any('server-runtime-missing' in record.getMessage() for record in _harness_lines(caplog))
        assert not fleet.exists()

    @pytest.mark.timing(reason='the startup sweep budget: a sweep still running at its deadline is left behind')
    async def test_a_sweep_outrunning_its_budget_is_logged_and_left_behind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    ) -> None:
        released = threading.Event()

        def hung_sweep(env: Mapping[str, str]) -> str:
            released.wait()
            return 'swept'

        monkeypatch.setattr(spawn_t3_lane, 'sweep_t3_sessions', hung_sweep)
        harness = Harness(OrchestratorConfig(project_root=tmp_path))

        try:
            with caplog.at_level(logging.INFO, logger='orchestrator.harness'):
                await harness._sweep_t3_sessions(budget_secs=0.05)
        finally:
            released.set()

        [line] = [record for record in _harness_lines(caplog) if 'T3 session sweep' in record.getMessage()]
        assert line.levelno == logging.WARNING
        assert 'still running' in line.getMessage()
