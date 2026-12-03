"""A run's cap pause reaches its runs row (boundary row 10).

The usage gate's pause seconds are recorded on the report BEFORE finish_run
writes the runs row at shutdown (plans/instruments-honesty-prd.md, task 8560).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _dry_run_harness import dry_run_harness
from _orch_helpers import make_mock_gate
from shared.project_layout import runs_db

from orchestrator.harness import HarnessReport

pytestmark = pytest.mark.host


async def _run_with_gate_paused_for(
    total_pause_secs: float,
    tmp_path: Path,
    mock_orch_config: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[HarnessReport, sqlite3.Row]:
    mock_orch_config.fused_memory.project_id = 'test'
    h = dry_run_harness(mock_orch_config, tmp_path, monkeypatch)
    gate = make_mock_gate(total_pause_secs=total_pause_secs)
    gate.check_at_startup = AsyncMock()
    gate.shutdown = AsyncMock()
    h.usage_gate = gate

    report = await h.run(dry_run=True)

    conn = sqlite3.connect(str(runs_db(tmp_path)))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute('SELECT paused_for_cap, cap_pause_secs FROM runs').fetchall()
    finally:
        conn.close()
    assert len(rows) == 1, rows
    return report, rows[0]


class TestCapPauseReachesTheRunsRow:
    @pytest.mark.asyncio
    async def test_a_paused_run_records_its_pause_seconds(
        self, tmp_path: Path, mock_orch_config: MagicMock, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        report, row = await _run_with_gate_paused_for(42.0, tmp_path, mock_orch_config, monkeypatch)

        assert row['paused_for_cap'] == 1
        assert row['cap_pause_secs'] == pytest.approx(42.0)
        assert report.paused_for_cap is True
        assert report.cap_pause_duration_secs == pytest.approx(42.0)

    @pytest.mark.asyncio
    async def test_an_unpaused_run_records_zero(
        self, tmp_path: Path, mock_orch_config: MagicMock, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        report, row = await _run_with_gate_paused_for(0.0, tmp_path, mock_orch_config, monkeypatch)

        assert row['paused_for_cap'] == 0
        assert row['cap_pause_secs'] == pytest.approx(0.0)
        assert report.paused_for_cap is False
