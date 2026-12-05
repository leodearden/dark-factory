"""Gate θ reads the summary real link-heal sweeps leave (tasks 6188, 10218).

Report-mode sweeps over the in-process server in ``_link_heal_harness`` write
``summary.json``. θ's predicate, ``scripts/check_write_triage_readiness_gate.py``,
then runs over it with θ's own summary bounds, so a key θ requires that the
producer stops writing fails here, and so does a summary no run has replaced
since it expired. A burst of hand runs on one afternoon does not meet θ's run
bound while six nights do, even six that each forecast the backlog, and a forecast
backlog does not fail θ's escape bound while a forecast misfile share does. The
predicate is reached through the repository, which is why this module is apart
from ``test_link_heal_metrics``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from _link_heal_forecasts import BACKLOG_FORECAST, MISFILE_SHARE_FORECAST, seed_in_window
from _link_heal_harness import (
    ALL_LINK_HEAL_PREFIXES,
    DEFAULT_LIMITS,
    DF,
    FakeAdjudicator,
    RecordingFiler,
    build_harness,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.maintenance.link_heal import HealAction, Verdict
from fused_memory.maintenance.link_heal_executor import RunLimits
from fused_memory.maintenance.link_heal_ledger import LinkHealLedger
from fused_memory.maintenance.link_heal_metrics import (
    SUMMARY_TTL,
    SweepMetricsTarget,
    summary_path,
)
from fused_memory.maintenance.link_heal_sweep import SweepSettings, run_sweep

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

GATE_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'check_write_triage_readiness_gate.py'
#: Gate θ's three summary bounds, copied verbatim from task 6191's metadata.before_done.args
#: as they read after the 2026-11-22 re-base recorded in plans/write-triage-link-healing-prd.md
#: §9 "Threshold home and re-bases".
THETA_SUMMARY_REQUIRES = (
    ('s', 'run_days_7d', '>=', '6'),
    ('s', 'would_escape_non_backlog_7d', '<=', '0'),
    ('s', 'adjudication_failure_rate_7d', '<=', '0.05'),
)
RUN_DAYS_BOUND = 's:run_days_7d >= 6'
NON_BACKLOG_BOUND = 's:would_escape_non_backlog_7d <= 0'


@pytest_asyncio.fixture
async def harness(build_memory_service, mock_config, tmp_path):
    built = await build_harness(
        build_memory_service, mock_config, tmp_path, metadata_patch_prefixes=ALL_LINK_HEAL_PREFIXES,
    )
    yield built
    await built.journal.close()


@pytest.fixture
def ledger(tmp_path: Path):
    opened = LinkHealLedger(tmp_path / 'link_heal.db')
    yield opened
    opened.close()


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


async def _report_mode_sweep(
    harness,
    ledger,
    tmp_path: Path,
    now: datetime,
    *,
    adjudicate: FakeAdjudicator | None = None,
    limits: RunLimits = DEFAULT_LIMITS,
    dry_run: bool = False,
) -> Path:
    """Sweep, at *now* and without writes, what is seeded; the summary it leaves."""
    root = tmp_path / 'memory-evals'
    await run_sweep(
        adjudicate=adjudicate or FakeAdjudicator(lambda _text: Verdict.SAME),
        store=harness.store(),
        census=harness.mem0,
        ledger=ledger,
        limits=limits,
        settings=SweepSettings(
            projects=(DF,), writes=False, dry_run=dry_run,
            actions=frozenset({HealAction.DETACH, HealAction.RELABEL}), window_hours=24,
            max_adjudications=200,
        ),
        filer=RecordingFiler(),
        reports_dir=tmp_path / 'reports',
        now=now,
        metrics=SweepMetricsTarget(root, DF),
    )
    return summary_path(root)


async def _one_sighting_sweep(harness, ledger, tmp_path: Path, now: datetime) -> Path:
    """Sweep, at *now*, one sighting inside its window."""
    seed_in_window(harness, ['a sighting'], swept_at=now)
    return await _report_mode_sweep(harness, ledger, tmp_path, now)


def _theta(summary: Path) -> dict:
    """θ's full verdict over *summary* with θ's own summary bounds."""
    argv = [sys.executable, str(GATE_SCRIPT), '--gate', 'theta', '--report', 's', str(summary)]
    for require in THETA_SUMMARY_REQUIRES:
        argv += ['--require', *require]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    return json.loads(completed.stdout.strip().splitlines()[-2])


def _failing(verdict: dict) -> list[str]:
    return [check['check'] for check in verdict['checks'] if not check['ok']]


def _check(verdict: dict, label: str) -> dict:
    (found,) = [check for check in verdict['checks'] if check['check'] == label]
    return found


class TestThetaReadsTheSummary:
    @pytest.mark.asyncio
    async def test_every_theta_summary_bound_resolves_to_a_number(
        self, harness, ledger, tmp_path,
    ):
        summary = await _one_sighting_sweep(harness, ledger, tmp_path, _now())

        verdict = _theta(summary)

        expiry, *requires = verdict['checks']
        assert expiry['check'] == 's:expires_at' and expiry['ok'], expiry
        assert len(requires) == 3
        for check in requires:
            assert check['note'] is None, check
            assert isinstance(check['actual'], int | float), check
            assert not isinstance(check['actual'], bool), check
        assert _failing(verdict) == [RUN_DAYS_BOUND]

    @pytest.mark.asyncio
    async def test_a_summary_no_run_replaced_for_over_a_ttl_fails_theta(
        self, harness, ledger, tmp_path,
    ):
        swept_at = _now() - SUMMARY_TTL - timedelta(hours=1)
        summary = await _one_sighting_sweep(harness, ledger, tmp_path, swept_at)

        verdict = _theta(summary)

        failed = [check for check in verdict['checks'] if not check['ok']]
        assert failed[0]['check'] == 's:expires_at'
        assert failed[0]['actual'] == json.loads(summary.read_text())['expires_at']


class TestThetasRunBoundCountsDays:
    @pytest.mark.asyncio
    async def test_six_hand_runs_on_one_afternoon_do_not_meet_it(
        self, harness, ledger, tmp_path,
    ):
        now = _now()
        seed_in_window(harness, ['a sighting'], swept_at=now)
        for minutes_before in (25, 20, 15, 10, 5, 0):
            summary = await _report_mode_sweep(
                harness, ledger, tmp_path, now - timedelta(minutes=minutes_before), dry_run=True,
            )

        verdict = _theta(summary)

        assert json.loads(summary.read_text())['runs_7d'] == 6
        assert RUN_DAYS_BOUND in _failing(verdict)

    @pytest.mark.asyncio
    async def test_a_run_on_each_of_six_days_each_forecasting_the_backlog_meets_every_summary_bound(
        self, harness, ledger, tmp_path,
    ):
        now = _now()
        texts = BACKLOG_FORECAST.texts
        for night, days_before in enumerate(range(5, -1, -1)):
            swept_at = now - timedelta(days=days_before)
            seed_in_window(harness, texts, swept_at=swept_at, first=night * len(texts))
            summary = await _report_mode_sweep(
                harness, ledger, tmp_path, swept_at,
                adjudicate=BACKLOG_FORECAST.adjudicator(), limits=BACKLOG_FORECAST.limits,
            )

        verdict = _theta(summary)

        written = json.loads(summary.read_text())
        assert written['run_days_7d'] == 6
        assert (written['would_escape_7d'], written['would_escape_backlog_7d']) == (6, 6)
        assert _failing(verdict) == []


class TestThetasEscapeBoundLeavesOutTheBacklog:
    @pytest.mark.asyncio
    async def test_a_forecast_backlog_alone_meets_it(self, harness, ledger, tmp_path):
        now = _now()
        seed_in_window(harness, BACKLOG_FORECAST.texts, swept_at=now)

        summary = await _report_mode_sweep(
            harness, ledger, tmp_path, now,
            adjudicate=BACKLOG_FORECAST.adjudicator(), limits=BACKLOG_FORECAST.limits,
        )

        written = json.loads(summary.read_text())
        assert written['would_escape_7d'] == 1
        assert written['would_escape_backlog_7d'] == 1
        bound = _check(_theta(summary), NON_BACKLOG_BOUND)
        assert (bound['ok'], bound['actual']) == (True, 0)

    @pytest.mark.asyncio
    async def test_a_forecast_misfile_share_fails_it(self, harness, ledger, tmp_path):
        now = _now()
        seed_in_window(harness, MISFILE_SHARE_FORECAST.texts, swept_at=now)

        summary = await _report_mode_sweep(
            harness, ledger, tmp_path, now,
            adjudicate=MISFILE_SHARE_FORECAST.adjudicator(), limits=MISFILE_SHARE_FORECAST.limits,
        )

        bound = _check(_theta(summary), NON_BACKLOG_BOUND)
        assert (bound['ok'], bound['actual']) == (False, 1)
