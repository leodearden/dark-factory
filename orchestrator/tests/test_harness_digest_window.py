"""The first digest after a restart opens where the previous digest closed.

The end of the last digest window is persisted in runs.db ``digest_window``
and restored at startup (plans/instruments-honesty-prd.md decision 6,
boundary row 20). With no row the first digest looks back 24 h.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from _dry_run_harness import dry_run_harness
from shared.project_layout import runs_db

from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness
from orchestrator.run_store import RunStore

_RUN_ID = 'digest-window-run'
_LOOKBACK = timedelta(hours=24)
_CLOCK_SLACK = timedelta(seconds=30)


def _harness(tmp_path: Path) -> Harness:
    harness = Harness(OrchestratorConfig(
        project_root=tmp_path,
        digest_dir=str(tmp_path / 'digests'),
        digest_every_n_escalations=1,
        digest_ewa_threshold=999.0,
    ))
    harness._run_store = RunStore(runs_db(tmp_path))
    harness._run_id = _RUN_ID
    harness.event_store = EventStore(runs_db(tmp_path), _RUN_ID)
    harness._escalation_event_count = 1
    harness._escalation_submit_count = 1
    return harness


def _window(tmp_path: Path) -> tuple[datetime, datetime]:
    files = list((tmp_path / 'digests').glob('digest-*.md'))
    assert len(files) == 1, f'expected one digest file; got {files}'
    section = files[0].read_text().split('## Window\n', 1)[1].split('\n## ', 1)[0]
    fields = dict(
        line.removeprefix('- ').split(':', 1) for line in section.splitlines() if line.startswith('- ')
    )
    return datetime.fromisoformat(fields['Start'].strip()), datetime.fromisoformat(fields['End'].strip())


def _stored_window_end(tmp_path: Path) -> datetime | None:
    return RunStore(runs_db(tmp_path)).load_digest_window_end()


def _assert_looked_back_24h(start: datetime, end: datetime) -> None:
    assert abs((end - start) - _LOOKBACK) < _CLOCK_SLACK, (start, end)


class TestRestartedDigestWindow:
    @pytest.mark.asyncio
    async def test_a_stored_window_end_opens_the_next_digest(self, tmp_path: Path) -> None:
        t0 = (datetime.now(UTC) - timedelta(hours=3)).replace(microsecond=0)
        RunStore(runs_db(tmp_path)).save_digest_window_end(t0)
        harness = _harness(tmp_path)

        harness._restore_digest_window_end()
        await harness._maybe_write_digest()

        start, end = _window(tmp_path)
        assert start == t0
        assert _stored_window_end(tmp_path) == end

    @pytest.mark.asyncio
    async def test_no_stored_row_looks_back_24h_and_then_stores_the_end(self, tmp_path: Path) -> None:
        harness = _harness(tmp_path)

        harness._restore_digest_window_end()
        await harness._maybe_write_digest()

        start, end = _window(tmp_path)
        _assert_looked_back_24h(start, end)
        assert _stored_window_end(tmp_path) == end

    @pytest.mark.asyncio
    async def test_an_unreadable_row_falls_back_to_the_24h_lookback(self, tmp_path: Path) -> None:
        RunStore(runs_db(tmp_path))
        conn = sqlite3.connect(str(runs_db(tmp_path)))
        try:
            conn.execute(
                "INSERT INTO digest_window (singleton, window_end_iso) VALUES (1, 'not-a-time')"
            )
            conn.commit()
        finally:
            conn.close()
        harness = _harness(tmp_path)

        harness._restore_digest_window_end()
        await harness._maybe_write_digest()

        start, end = _window(tmp_path)
        _assert_looked_back_24h(start, end)


class TestRunRestoresTheWindow:
    @pytest.mark.asyncio
    async def test_run_seeds_the_window_end_from_runs_db(
        self, tmp_path: Path, mock_orch_config: MagicMock, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_orch_config.fused_memory.project_id = 'test'
        t0 = datetime(2026, 11, 30, 6, 0, tzinfo=UTC)
        RunStore(runs_db(tmp_path)).save_digest_window_end(t0)
        h = dry_run_harness(mock_orch_config, tmp_path, monkeypatch)

        await h.run(dry_run=True)

        assert h._last_digest_window_end_iso == t0.isoformat()
