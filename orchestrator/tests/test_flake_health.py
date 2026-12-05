"""Tests for the flake-ledger health sweep (task 3792, θ; plans/flake-ledger-prd.md §5.6).

The subject is ``orchestrator/src/orchestrator/flake_health.py``.  Every assertion reads
a public surface: a real ledger seeded with raw sqlite (``_flake_ledger_seed``), a real
``EscalationQueue``, the pass report and the owner fake's own call records.

Every async class carries ``@pytest.mark.asyncio`` and every sync test sits in a class
without it (pytest-asyncio STRICT; see test_flake_report.py's module docstring).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from _flake_ledger_seed import seed_occurrence
from escalation.categories import EscalationCategory
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.task_submit import SubmitOutcome

from orchestrator import flake_report
from orchestrator.config import FlakeLedgerConfig
from orchestrator.flake_health import HEALTH_ESCALATION_ROLE, FlakeHealthSweep
from orchestrator.flake_ledger import (
    UNKNOWN_TEST_ID,
    FlakeCallSite,
    FlakeVerdict,
    ensure_schema,
)

NOW = datetime(2026, 10, 18, 12, 0, tzinfo=UTC)
PROJECT = 'dark_factory'


def _cfg(**overrides: Any) -> FlakeLedgerConfig:
    """Every knob pinned explicitly, so no assertion here leans on a code default."""
    values: dict[str, Any] = {
        'enabled': True,
        'debt_age_escalate_days': 3,
        'gate_blind_rate_threshold': 0.25,
        'gate_blind_min_observations': 8,
        'gate_blind_window_hours': 168,
        'systemic_distinct_tests': 4,
        'systemic_window_minutes': 60,
        'health_sweep_interval_secs': 900.0,
    }
    values.update(overrides)
    return FlakeLedgerConfig(**values)


class _Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class _OwnerTasks:
    """The sweep's ``FlakeLedgerTaskClient``: ``get_task`` / ``get_statuses`` answer from
    ``{id: {'status', 'metadata'}}`` and record every call.  ``on_call(method)`` runs
    before each answer, so a test can change the ledger mid-pass.  The sweep must never
    file a task, so ``submit_task`` and ``commit_planning`` raise."""

    def __init__(self, tasks: dict[str, dict] | None = None) -> None:
        self.tasks = dict(tasks or {})
        self.unreachable = False
        self.statuses_unreachable = False
        self.on_call: Callable[[str], None] | None = None
        self.task_calls: list[str] = []
        self.statuses_calls: list[list[str]] = []

    def _enter(self, method: str) -> None:
        if self.on_call is not None:
            self.on_call(method)

    async def get_statuses(self, ids: list[str]) -> tuple[dict[str, str], Exception | None]:
        self.statuses_calls.append(list(ids))
        self._enter('get_statuses')
        if self.unreachable or self.statuses_unreachable:
            return {}, ConnectionError('unreachable')
        return {i: self.tasks[i]['status'] for i in ids if i in self.tasks}, None

    async def get_task(self, task_id: str) -> tuple[dict | None, Exception | None]:
        self.task_calls.append(task_id)
        self._enter('get_task')
        if self.unreachable:
            return None, ConnectionError('unreachable')
        task = self.tasks.get(task_id)
        if task is None:
            return None, None
        return {'id': task_id, 'status': task['status'], 'metadata': task.get('metadata', {})}, None

    async def submit_task(self, arguments: dict) -> SubmitOutcome:
        raise AssertionError('the health sweep must never file a task')

    async def commit_planning(self, task_ids: list[str]) -> None:
        raise AssertionError('the health sweep must never commit planning')


def _ledger(tmp_path: Path) -> Path:
    db_path = tmp_path / 'runs.db'
    ensure_schema(db_path)
    return db_path


def _seed_unconfirmable(
    db_path: Path,
    count: int,
    *,
    call_site: str = FlakeCallSite.merge_gate,
    before: datetime = NOW,
) -> None:
    for i in range(count):
        seed_occurrence(
            db_path,
            test_id=UNKNOWN_TEST_ID,
            observed_at=(before - timedelta(hours=1, minutes=i)).isoformat(),
            verdict=FlakeVerdict.unconfirmable,
            call_site=call_site,
        )


def _pending(queue: EscalationQueue, category: str | None = None) -> list[Escalation]:
    return [e for e in queue.get_pending() if category is None or e.category == category]


def _resolve(queue: EscalationQueue, record: Escalation) -> None:
    """Close *record* as a human does; a level-2 close must state its class."""
    queue.resolve(record.id, 'looked at it', resolved_by='interactive', resolution_class='actionable')


def _gate_blind_bucket_after(now: datetime, window_hours: int) -> datetime:
    """One hour into the epoch-aligned gate-blind bucket that follows *now*'s."""
    width = window_hours * 3600
    start = (math.floor(now.timestamp() / width) + 1) * width
    return datetime.fromtimestamp(start, UTC) + timedelta(hours=1)


class _SweepFixture:
    """One sweep instance over one ledger and one queue, ticked as the harness would."""

    def __init__(self, tmp_path: Path) -> None:
        self.db_path = _ledger(tmp_path)
        self.queue = EscalationQueue(tmp_path / 'esc')
        self.clock = _Clock(NOW)
        self.tasks = _OwnerTasks()
        self.sweep = FlakeHealthSweep(clock=self.clock)

    async def tick(
        self,
        cfg: FlakeLedgerConfig,
        *,
        db_path: Path | None = None,
        queue: EscalationQueue | None | str = 'default',
    ):
        return await self.sweep.run_tick(
            self.db_path if db_path is None else db_path,
            PROJECT,
            cfg,
            task_client=self.tasks,
            escalation_queue=self.queue if queue == 'default' else queue,
            filing_claimant_run_id=None,
        )


@pytest.fixture
def fx(tmp_path: Path) -> _SweepFixture:
    return _SweepFixture(tmp_path)


GATE_BLIND = EscalationCategory.FLAKE_LEDGER_GATE_BLIND


@pytest.mark.asyncio
class TestGateBlind:
    async def test_a_blind_call_site_files_one_born_at_l2_record(self, fx):
        _seed_unconfirmable(fx.db_path, 8)

        await fx.tick(_cfg())

        (record,) = _pending(fx.queue)
        assert record.level == 2
        assert record.severity == 'critical'
        assert record.agent_role == HEALTH_ESCALATION_ROLE == 'orchestrator-flake-ledger-health'
        assert record.category == GATE_BLIND
        assert 'merge_gate' in record.summary
        assert '1.00' in record.summary
        assert '0.25' in record.summary
        assert record.id.startswith(f'esc-{record.task_id}-')

    async def test_a_second_pass_in_the_same_window_files_nothing(self, fx):
        _seed_unconfirmable(fx.db_path, 8)
        await fx.tick(_cfg())
        fx.clock.advance(seconds=901)

        report = await fx.tick(_cfg())

        assert len(_pending(fx.queue)) == 1
        assert report is not None
        assert report.filed == ()
        assert report.deduped == 1

    async def test_a_resolved_record_is_not_refiled_in_the_same_window(self, fx):
        _seed_unconfirmable(fx.db_path, 8)
        await fx.tick(_cfg())
        (record,) = _pending(fx.queue)
        _resolve(fx.queue, record)
        fx.clock.advance(seconds=901)

        await fx.tick(_cfg())

        assert _pending(fx.queue) == []

    async def test_the_next_window_files_again_while_the_condition_holds(self, fx):
        _seed_unconfirmable(fx.db_path, 8)
        await fx.tick(_cfg())
        (first,) = _pending(fx.queue)
        _resolve(fx.queue, first)
        fx.clock.now = _gate_blind_bucket_after(NOW, 168)

        await fx.tick(_cfg())

        (second,) = _pending(fx.queue, GATE_BLIND)
        assert second.task_id != first.task_id

    async def test_below_the_observation_floor_files_nothing(self, fx):
        _seed_unconfirmable(fx.db_path, 7)

        await fx.tick(_cfg())

        assert _pending(fx.queue) == []

    async def test_call_sites_are_never_summed(self, fx):
        _seed_unconfirmable(fx.db_path, 8, call_site=FlakeCallSite.offline_lane)

        await fx.tick(_cfg())

        (record,) = _pending(fx.queue)
        assert 'offline_lane' in record.summary
        assert 'merge_gate' not in record.summary


@pytest.mark.asyncio
class TestTickGating:
    async def test_a_tick_before_the_interval_does_nothing_until_a_reload_shortens_it(self, fx):
        assert await fx.tick(_cfg()) is not None
        _seed_unconfirmable(fx.db_path, 8)
        fx.clock.advance(seconds=60)

        assert await fx.tick(_cfg()) is None
        assert _pending(fx.queue) == []

        fx.clock.advance(seconds=60)
        assert await fx.tick(_cfg(health_sweep_interval_secs=100.0)) is not None
        assert len(_pending(fx.queue, GATE_BLIND)) == 1

    async def test_disabled_reads_no_ledger_and_files_nothing(self, fx, monkeypatch):
        reads: list[Path] = []

        def _recording_build_report(db_path: Path, **kwargs: object):
            reads.append(db_path)
            raise AssertionError('a disabled sweep read the ledger')

        monkeypatch.setattr(flake_report, 'build_report', _recording_build_report)
        _seed_unconfirmable(fx.db_path, 8)

        assert await fx.tick(_cfg(enabled=False)) is None
        assert reads == []
        assert _pending(fx.queue) == []

    async def test_an_absent_ledger_files_nothing_and_creates_nothing(self, fx, tmp_path):
        absent = tmp_path / 'project' / 'data' / 'orchestrator' / 'runs.db'

        await fx.tick(_cfg(), db_path=absent)

        assert _pending(fx.queue) == []
        assert not absent.exists()
        assert not (tmp_path / 'project').exists()

    async def test_no_queue_logs_the_decision_and_does_not_raise(self, fx, caplog):
        _seed_unconfirmable(fx.db_path, 8)

        with caplog.at_level(logging.WARNING, logger='orchestrator.flake_health'):
            await fx.tick(_cfg(), queue=None)

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any('merge_gate' in m and GATE_BLIND in m for m in warnings), warnings
