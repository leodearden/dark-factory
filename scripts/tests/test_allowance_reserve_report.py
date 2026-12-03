"""scripts/allowance_reserve_report.py: the --state predicate and the weekly reserve report,
read from stores the real producers wrote."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import allowance_reserve_report as report
from allowance_reserve_report_fixtures import (
    SCRIPT,
    project_store_with_config,
    protected_block,
    real_now,
    report_env,
    run_report,
    store_with_config,
)
from orchestrator.event_store import EventType
from shared.account_reserve import ReserveEvent
from shared.project_layout import runs_db
from shared.testing_reserve import DEFAULT_RESERVE_BLOCK


class TestLocalCopies:
    def test_account_event_names_are_the_producers(self):
        assert {e.value for e in report.AccountEvent} == {e.value for e in ReserveEvent}

    def test_orchestrator_event_names_are_the_producers(self):
        assert {e.value for e in report.OrchestratorEvent} == {
            EventType.dispatch_reserve_hold.value,
            EventType.reserve_slot_wait.value,
        }

    def test_store_path_is_the_project_layouts(self, tmp_path: Path):
        assert report.project_store(tmp_path) == runs_db(tmp_path)

    def test_default_calendar_is_the_shipped_default_block(self):
        calendar = report.DEFAULT_CALENDAR
        assert calendar.account == DEFAULT_RESERVE_BLOCK['account']
        assert calendar.weekly_reset_text() == DEFAULT_RESERVE_BLOCK['weekly_reset_utc']
        assert calendar.release_hours == DEFAULT_RESERVE_BLOCK['release_hours']



USAGE_ERROR = 2


async def _active_fleet(tmp_path: Path, now: datetime) -> tuple[Path, Path, Path]:
    alpha, beta = tmp_path / 'alpha', tmp_path / 'beta'
    block = protected_block(now)
    await project_store_with_config(alpha, tmp_path, now=now, block=block, run_id='run-a1', project_id='alpha')
    await project_store_with_config(beta, tmp_path, now=now, block=block, run_id='run-b1', project_id='beta')
    curator = await store_with_config(
        tmp_path / 'curator_events.db', tmp_path, now=now, block=block, run_id='run-c1', project_id='curator'
    )
    return alpha, beta, curator


def _hour_before(now: datetime) -> str:
    return (now - timedelta(hours=1)).isoformat()


def _state_args(since: str, roots: Sequence[Path] = (), stores: Sequence[Path] = ()) -> list[str]:
    args = ['--state', '--since', since]
    for root in roots:
        args += ['--project-root', str(root)]
    for store in stores:
        args += ['--store', str(store)]
    return args


def _line_naming(stdout: str, name: Path) -> str:
    lines = [line for line in stdout.splitlines() if line.startswith(f'{name}:')]
    assert len(lines) == 1, stdout
    return lines[0]


class TestState:
    async def test_every_store_active_passes(self, tmp_path: Path):
        now = real_now()
        alpha, beta, curator = await _active_fleet(tmp_path, now)

        result = run_report(_state_args(_hour_before(now), [alpha, beta], [curator]))

        assert result.returncode == 0, result.stdout + result.stderr
        for name in (alpha, beta, curator):
            assert 'active' in _line_naming(result.stdout, name)

    async def test_a_root_with_no_config_row_fails(self, tmp_path: Path):
        now = real_now()
        alpha, beta = tmp_path / 'alpha', tmp_path / 'beta'
        await project_store_with_config(
            alpha, tmp_path, now=now, block=protected_block(now), run_id='run-a1', project_id='alpha'
        )
        await project_store_with_config(beta, tmp_path, now=now, block=None, run_id='run-b1', project_id='beta')

        result = run_report(_state_args(_hour_before(now), [alpha, beta]))

        assert result.returncode == 1, result.stdout + result.stderr
        assert 'active' in _line_naming(result.stdout, alpha)
        assert 'no reserve_config row since' in _line_naming(result.stdout, beta)

    async def test_an_invalid_block_fails_naming_its_reason(self, tmp_path: Path):
        now = real_now()
        alpha = tmp_path / 'alpha'
        block = {**protected_block(now), 'account': 'max-z'}
        await project_store_with_config(alpha, tmp_path, now=now, block=block, run_id='run-a1', project_id='alpha')

        result = run_report(_state_args(_hour_before(now), [alpha]))

        assert result.returncode == 1, result.stdout + result.stderr
        line = _line_naming(result.stdout, alpha)
        assert 'invalid' in line
        assert "'max-z' names no listed account" in line

    async def test_a_since_after_every_row_fails(self, tmp_path: Path):
        now = real_now()
        alpha, beta, curator = await _active_fleet(tmp_path, now)

        result = run_report(_state_args((now + timedelta(minutes=5)).isoformat(), [alpha, beta], [curator]))

        assert result.returncode == 1, result.stdout + result.stderr
        assert 'no reserve_config row since' in _line_naming(result.stdout, alpha)

    async def test_a_missing_store_fails_and_is_named(self, tmp_path: Path):
        now = real_now()
        alpha, beta, curator = await _active_fleet(tmp_path, now)
        missing = tmp_path / 'nowhere' / 'curator_events.db'

        result = run_report(_state_args(_hour_before(now), [alpha, beta], [curator, missing]))

        assert result.returncode == 1, result.stdout + result.stderr
        assert 'could not read' in _line_naming(result.stdout, missing)

    async def test_roots_default_to_the_dashboards_known_roots(self, tmp_path: Path):
        now = real_now()
        alpha, beta, _ = await _active_fleet(tmp_path, now)

        result = run_report(
            _state_args(_hour_before(now)),
            {'DASHBOARD_KNOWN_PROJECT_ROOTS': f' {alpha} ,, {beta},'},
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert 'active' in _line_naming(result.stdout, alpha)
        assert 'active' in _line_naming(result.stdout, beta)

    def test_no_stores_is_a_usage_error(self):
        result = run_report(_state_args(datetime.now().astimezone().isoformat()))

        assert result.returncode == USAGE_ERROR, result.stdout + result.stderr

    def test_a_since_without_an_offset_is_a_usage_error(self, tmp_path: Path):
        result = run_report(['--state', '--since', '2026-12-01T10:00:00', '--project-root', str(tmp_path)])

        assert result.returncode == USAGE_ERROR, result.stdout + result.stderr

    def test_state_without_since_is_a_usage_error(self, tmp_path: Path):
        result = run_report(['--state', '--project-root', str(tmp_path)])

        assert result.returncode == USAGE_ERROR, result.stdout + result.stderr

    async def test_runs_by_path_under_the_system_interpreter(self, tmp_path: Path):
        now = real_now()
        alpha, beta, curator = await _active_fleet(tmp_path, now)
        venv_bin = str(Path(sys.executable).parent)
        env = {
            k: v
            for k, v in report_env().items()
            if k not in {'VIRTUAL_ENV', 'PYTHONPATH', 'PYTHONHOME'}
        }
        env['PATH'] = os.pathsep.join(p for p in env.get('PATH', '').split(os.pathsep) if p != venv_bin)

        result = subprocess.run(
            [str(SCRIPT), *_state_args(_hour_before(now), [alpha, beta], [curator])],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        assert result.returncode == 0, result.stdout + result.stderr

