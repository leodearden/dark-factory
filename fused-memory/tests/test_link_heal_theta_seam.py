"""Gate θ reads the summary real link-heal sweeps leave (tasks 6188, 10218).

Report-mode sweeps over the in-process server in ``_link_heal_harness`` write
``summary.json``. θ's predicate, ``scripts/check_write_triage_readiness_gate.py``,
then runs over it with θ's own summary bounds, so a key θ requires that the
producer stops writing fails here, and so does a summary no run has replaced
since it expired. A burst of hand runs on one afternoon does not meet θ's run
bound while six nights do, and a forecast backlog does not fail θ's escape bound
while a forecast misfile share does. The predicate is reached through the
repository, which is why this module is apart from ``test_link_heal_metrics``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from _link_heal_harness import (
    ALL_LINK_HEAL_PREFIXES,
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
from fused_memory.server.grouped_read import SIGHTING_KIND

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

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
LIMITS = RunLimits(
    max_actions_per_run=25, backlog_multiplier=5, write_failure_streak=3,
    misfile_share_ceiling=0.25, corrects_share_ceiling=0.60,
)
#: A run may stage one heal, so three staged heals forecast the backlog.
ONE_HEAL_LIMITS = RunLimits(
    max_actions_per_run=1, backlog_multiplier=1, write_failure_streak=3,
    misfile_share_ceiling=0.25, corrects_share_ceiling=0.60,
)


@pytest_asyncio.fixture
async def harness(mock_config, tmp_path):
    built = await build_harness(
        mock_config, tmp_path, metadata_patch_prefixes=ALL_LINK_HEAL_PREFIXES,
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


def _id(prefix: str, n: int) -> str:
    return f'{prefix}-0000-4000-8000-{n:012d}'


def _seed_sightings(harness, texts: list[str], *, created_at: datetime) -> None:
    """One sighting per text, each under its own parent, created at *created_at*."""
    for n, text in enumerate(texts):
        harness.seed_link(
            kind=SIGHTING_KIND, child=_id('cccccccc', n), parent=_id('dddddddd', n),
            child_text=text, parent_text=f'the parent of {text}',
            meta={'created_at': created_at.isoformat()},
        )


async def _report_mode_sweep(
    harness,
    ledger,
    tmp_path: Path,
    now: datetime,
    *,
    adjudicate: FakeAdjudicator | None = None,
    limits: RunLimits = LIMITS,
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
    """Sweep, at *now*, one sighting created half a day before it."""
    _seed_sightings(harness, ['a sighting'], created_at=now - timedelta(hours=12))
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
        _seed_sightings(harness, ['a sighting'], created_at=now - timedelta(hours=12))
        for minutes_before in (25, 20, 15, 10, 5, 0):
            summary = await _report_mode_sweep(
                harness, ledger, tmp_path, now - timedelta(minutes=minutes_before), dry_run=True,
            )

        verdict = _theta(summary)

        assert json.loads(summary.read_text())['runs_7d'] == 6
        assert RUN_DAYS_BOUND in _failing(verdict)

    @pytest.mark.asyncio
    async def test_a_run_on_each_of_six_days_meets_every_summary_bound(
        self, harness, ledger, tmp_path,
    ):
        now = _now()
        _seed_sightings(harness, ['a sighting'], created_at=now - timedelta(hours=12))
        for days_before in range(5, -1, -1):
            summary = await _report_mode_sweep(
                harness, ledger, tmp_path, now - timedelta(days=days_before),
            )

        verdict = _theta(summary)

        assert json.loads(summary.read_text())['run_days_7d'] == 6
        assert _failing(verdict) == []


class TestThetasEscapeBoundLeavesOutTheBacklog:
    @pytest.mark.asyncio
    async def test_a_forecast_backlog_alone_meets_it(self, harness, ledger, tmp_path):
        now = _now()
        _seed_sightings(
            harness, [f'an extending sighting {n}' for n in range(3)],
            created_at=now - timedelta(hours=12),
        )

        summary = await _report_mode_sweep(
            harness, ledger, tmp_path, now,
            adjudicate=FakeAdjudicator(lambda _text: Verdict.EXTENDS), limits=ONE_HEAL_LIMITS,
        )

        written = json.loads(summary.read_text())
        assert written['would_escape_7d'] == 1
        assert written['would_escape_backlog_7d'] == 1
        bound = _check(_theta(summary), NON_BACKLOG_BOUND)
        assert (bound['ok'], bound['actual']) == (True, 0)

    @pytest.mark.asyncio
    async def test_a_forecast_misfile_share_fails_it(self, harness, ledger, tmp_path):
        now = _now()
        _seed_sightings(
            harness,
            [f'misfiled sighting {n}' if n < 8 else f'belonging sighting {n}' for n in range(20)],
            created_at=now - timedelta(hours=12),
        )

        summary = await _report_mode_sweep(
            harness, ledger, tmp_path, now,
            adjudicate=FakeAdjudicator(
                lambda text: Verdict.RELATED if text.startswith('misfiled') else Verdict.SAME,
            ),
        )

        bound = _check(_theta(summary), NON_BACKLOG_BOUND)
        assert (bound['ok'], bound['actual']) == (False, 1)
