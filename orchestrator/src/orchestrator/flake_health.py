"""Flake-ledger health sweep: the three born-at-L2 ledger-health escalations (task θ).

plans/flake-ledger-prd.md §5.6 names three ways the ledger itself says the flake
machinery has stopped working, and each files one critical L2 record a human reads: the
gate has gone blind (class 1, one call site's unconfirmable rate), the de-flake cycle is
not converging (class 2, an open debt row past its age backstop), and the host rather
than the suite is sick (class 3, many distinct tests suppressed at once).  An individual
suppression never escalates.  Every counter comes from
``orchestrator/src/orchestrator/flake_report.py``; class 2's recurrence half is
``flake_debt_drain.py``'s ``regressed_after_resolution`` and is not re-fired here.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from escalation.categories import EscalationCategory
from shared.task_metadata import parse_metadata
from shared.task_statuses import OwnerLiveness, owner_liveness

from orchestrator.config import FlakeLedgerConfig
from orchestrator.flake_ledger import (
    NEVER_WIDEN_A_TIMEOUT,
    NOT_RECORDED,
    DebtRow,
    FlakeLedgerTaskClient,
    read_debt,
    resolve_debt,
)
from orchestrator.flake_report import (
    DEFAULT_OWNER_READ_BUDGET_SECS,
    DebtReportRow,
    FlakeLedgerReport,
    GateBlindCounter,
    OwnerStatuses,
    SystemicCounter,
    build_configured_report,
    corroborate_owners,
    format_age,
    is_over_age,
)

if TYPE_CHECKING:
    from escalation.models import EvidenceEntry

logger = logging.getLogger(__name__)

#: The harness wakes the sweep this often; ``health_sweep_interval_secs`` decides
#: whether a wake runs a pass, so a reload of that knob takes effect at the next wake.
HEALTH_TICK_SECS: Final = 60.0

#: The ``orchestrator-`` prefix marks a harness sentinel, which the escalation server
#: never downgrades from ``critical``.
HEALTH_ESCALATION_ROLE: Final = 'orchestrator-flake-ledger-health'

_SUMMARY_LIMIT = 200

#: Class 2 re-reads a not-yet-escalated row and its owner live, so a pass bounds how
#: many such rows it re-reads.
NON_CONVERGENCE_ROWS_PER_PASS: Final = 50

#: The owner metadata keys ``flake_ledger.py::_deflake_metadata`` writes: the debt row
#: has no call-site column, so the origin is read off the owner.
_ORIGIN_KEYS: Final = ('flake_debt_call_site', 'flake_debt_trigger', 'flake_debt_command')

_OWNER_LABEL: Final = {
    OwnerLiveness.OPEN: 'open',
    OwnerLiveness.DEFERRED: 'deferred, so never dispatched',
    OwnerLiveness.CLOSED: 'cancelled or gone',
    OwnerLiveness.DONE: 'done, but its debt cycle did not close',
}
_FILENAME_SAFE = re.compile(r'[a-z0-9_]+')


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _token(text: str) -> str:
    """*text* when it is already filename-safe, else a 16-hex digest of it, so every
    sentinel can name an escalation file (``make_id`` / ``newest_terminal_by_task``)."""
    if _FILENAME_SAFE.fullmatch(text):
        return text
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class HealthAlarm:
    """One ledger-health condition, ready to file.  *sentinel* is the record's task_id
    and the dedup key: one record per subject per window.  A record of any
    *also_covered_by* sentinel answers the alarm too."""

    category: EscalationCategory
    sentinel: str
    summary: str
    detail: str
    suggested_action: str
    evidence: tuple[EvidenceEntry, ...]
    also_covered_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class HealthPassReport:
    """What one health pass did: the sentinels it filed, and how many alarms an existing
    record already covered."""

    filed: tuple[str, ...]
    deduped: int


# --- class 1: the gate has gone blind -----------------------------------------


def _gate_blind_alarm(call_site: str, gb: GateBlindCounter, now: datetime) -> HealthAlarm:
    bucket = math.floor(now.timestamp() / (gb.window_hours * 3600))
    rate = gb.rate or 0.0
    truncated = (
        ' The occurrence read hit its row cap, so this window is PARTIAL.' if gb.truncated else ''
    )
    return HealthAlarm(
        category=EscalationCategory.FLAKE_LEDGER_GATE_BLIND,
        sentinel=f'flake-ledger-gate-blind-{_token(call_site)}-w{bucket}',
        summary=(
            f'Flake gate blind at {call_site}: unconfirmable rate {rate:.2f} > '
            f'{gb.threshold:.2f} over {gb.window_hours}h ({gb.unconfirmable}/{gb.total})'
        ),
        detail=(
            f'Call site {call_site} recorded {gb.unconfirmable} unconfirmable and '
            f'{gb.confirmed} confirmed flake verdicts ({gb.total} in all) in the '
            f'{gb.window_hours}h window ending {now.isoformat()}: an unconfirmable rate of '
            f'{rate:.2f} against the threshold {gb.threshold:.2f}, over the floor of '
            f'{gb.min_observations} observations.{truncated} An unconfirmable verdict is a '
            'failure the isolated rerun could not classify, so at this rate the gate is '
            'passing or suppressing failures it cannot see.\n\n' + NEVER_WIDEN_A_TIMEOUT
        ),
        suggested_action=(
            f'Run `orchestrator flake-ledger` and read the unconfirmable occurrences at '
            f'{call_site}; find why the isolated rerun reaches no verdict there and restore it.'
        ),
        evidence=(
            {
                'observation': (
                    f'{call_site}: unconfirmable={gb.unconfirmable} confirmed={gb.confirmed} '
                    f'rate={rate:.2f} threshold={gb.threshold:.2f} '
                    f'floor={gb.min_observations} truncated={gb.truncated}'
                ),
                'measured_at': f'{gb.window_hours}h window ending {now.isoformat()}',
                'ref': 'orchestrator flake-ledger',
            },
        ),
    )


def gate_blind_alarms(report: FlakeLedgerReport, now: datetime) -> list[HealthAlarm]:
    """One class-1 alarm per call site whose unconfirmable rate is over threshold.

    The sentinel's window is the epoch-aligned ``window_hours`` bucket holding *now*, so a
    call site that stays blind files once per window, not once per pass.
    """
    if not report.measured:
        return []
    return [
        _gate_blind_alarm(call_site, gb, now)
        for call_site, gb in report.gate_blind_by_call_site.items()
        if gb.exceeds_threshold
    ]


# --- class 3: the host, not the suite ------------------------------------------


def systemic_read_hours(cfg: FlakeLedgerConfig) -> int:
    """The class-3 occurrence read: one systemic window plus one sweep interval, so no
    spike falls between two passes, and an old escalated peak cannot mask a new one."""
    return math.ceil((cfg.systemic_window_minutes * 60 + cfg.health_sweep_interval_secs) / 3600)


def _systemic_alarm(call_site: str, sy: SystemicCounter, peak_start: datetime) -> HealthAlarm:
    bucket = math.floor(peak_start.timestamp() / (sy.window_minutes * 60))
    stem = f'flake-ledger-systemic-{_token(call_site)}-w'
    psi = 'n/a (not measured)' if sy.peak_window_psi is None else f'{sy.peak_window_psi:.1f}'
    return HealthAlarm(
        category=EscalationCategory.FLAKE_LEDGER_SYSTEMIC,
        sentinel=f'{stem}{bucket}',
        summary=(
            f'Systemic flake pressure at {call_site}: {sy.peak_distinct_tests} distinct tests '
            f'suppressed within {sy.window_minutes}m (threshold {sy.threshold})'
        ),
        detail=(
            f'Call site {call_site} suppressed {sy.peak_distinct_tests} distinct tests (each '
            f'passed in isolation) inside the {sy.window_minutes}-minute window starting '
            f'{sy.peak_window_start}, at or over the threshold {sy.threshold}. Peak CPU PSI '
            f'(some avg10) recorded on that window\'s rows: {psi}. That many different tests '
            'at once points at the host rather than at the tests, so de-flaking them one by '
            'one would treat the symptom.'
        ),
        suggested_action=(
            'Look at host pressure over that window (shared.psi readings, concurrent verifies '
            'and memory) before touching the tests; `orchestrator flake-ledger` lists them.'
        ),
        evidence=(
            {
                'observation': (
                    f'{call_site}: {sy.peak_distinct_tests} distinct suppressed tests, '
                    f'threshold {sy.threshold}, peak psi_cpu_some10 {psi}'
                ),
                'measured_at': f'{sy.window_minutes}m window starting {sy.peak_window_start}',
                'ref': 'orchestrator flake-ledger',
            },
        ),
        also_covered_by=(f'{stem}{bucket - 1}',),
    )


def systemic_alarms(report: FlakeLedgerReport) -> list[HealthAlarm]:
    """One class-3 alarm per call site whose peak window holds enough distinct tests.

    The distinct-test count is the whole predicate; PSI is quoted as evidence only.  The
    sentinel's window is the ``window_minutes`` bucket of the peak's start, and the
    previous bucket also covers it, so one episode whose peak start drifts across a
    bucket boundary files once.
    """
    if not report.measured:
        return []
    return [
        _systemic_alarm(call_site, sy, datetime.fromisoformat(sy.peak_window_start))
        for call_site, sy in report.systemic_by_call_site.items()
        if sy.exceeds_threshold and sy.peak_window_start is not None
    ]


# --- class 2: the de-flake cycle is not converging ------------------------------


class _OwnerUnreadable(Exception):
    """A live owner read failed: nothing is known about the owner (INV-4)."""


def non_convergence_candidates(report: FlakeLedgerReport) -> list[DebtReportRow]:
    """Every open row past the age backstop, oldest first.

    Only from a measured report whose batch owner read succeeded.  An unowned row whose
    owner filing is still on the due list is the drain's to report, so it is left out.
    """
    if not report.measured or not isinstance(report.owner_read, OwnerStatuses):
        return []
    age_days = report.non_convergence.age_threshold_days
    return [
        row for row in report.open_debt
        if is_over_age(row.age, age_days)
        and not (row.debt.owner_task_id is None and row.pending_since is not None)
    ]


def non_convergence_sentinel(debt: DebtRow) -> str:
    """The class-2 record's task_id: one record per debt row per cycle."""
    return f'flake-ledger-non-convergence-{_token(debt.test_id)}-cycle-{debt.open_count}'


async def _same_open_cycle(db_path: Path, debt: DebtRow) -> DebtRow | None:
    """*debt*'s row re-read live, or ``None`` unless it is still the same open cycle."""
    live = await asyncio.to_thread(read_debt, db_path, debt.test_id)
    if live is None or live.resolved_at is not None:
        return None
    same = (live.opened_at, live.open_count, live.owner_task_id)
    return live if same == (debt.opened_at, debt.open_count, debt.owner_task_id) else None


async def _read_owner(task_client: FlakeLedgerTaskClient, owner_task_id: str) -> dict | None:
    """The owner read live; ``None`` is a corroborated absence.  Raises
    :class:`_OwnerUnreadable` on a raise, an in-band error or the budget expiring."""
    try:
        async with asyncio.timeout(DEFAULT_OWNER_READ_BUDGET_SECS):
            task, error = await task_client.get_task(owner_task_id)
    except Exception as exc:
        raise _OwnerUnreadable(f'{type(exc).__name__}: {exc}') from exc
    if error is not None:
        raise _OwnerUnreadable(f'{type(error).__name__}: {error}')
    return task


def _origin(owner: dict | None) -> dict[str, str]:
    extra: dict[str, Any] = {}
    if owner is not None:
        metadata, _warnings = parse_metadata(owner.get('metadata'), direction='read')
        extra = metadata.model_extra or {}
    return {key: str(extra.get(key) or NOT_RECORDED) for key in _ORIGIN_KEYS}


def _non_convergence_alarm(
    debt: DebtRow, age_delta: timedelta | None, owner: dict | None, age_days: int, now: datetime,
) -> HealthAlarm:
    age = format_age(age_delta)
    if debt.owner_task_id is None:
        owner_text = 'no owner: no live task owns this row and no owner filing is pending'
    else:
        liveness = owner_liveness(None if owner is None else owner.get('status'))
        owner_text = f'task {debt.owner_task_id}, {_OWNER_LABEL[liveness]}'
    origin = _origin(owner)
    return HealthAlarm(
        category=EscalationCategory.FLAKE_LEDGER_NON_CONVERGENCE,
        sentinel=non_convergence_sentinel(debt),
        summary=(
            f'Flake debt not converging: {debt.test_id} open {age} '
            f'(cycle {debt.open_count}, backstop {age_days}d)'
        ),
        detail=(
            f'{debt.test_id} has held open flake debt for {age}, past the {age_days} days age '
            f'backstop (open_count {debt.open_count}, opened at {debt.opened_at}). Owner: '
            f'{owner_text}. Origin read off the owner: call site '
            f'{origin["flake_debt_call_site"]}, trigger {origin["flake_debt_trigger"]}, '
            f'command {origin["flake_debt_command"]}. A test that re-enters debt after a fix '
            'is reported separately as regressed_after_resolution; this record is the age '
            'backstop alone.\n\n' + NEVER_WIDEN_A_TIMEOUT
        ),
        suggested_action=(
            'Find why no fix for this test has landed: read the owner de-flake task, or file '
            'one if no live task owns the row. `orchestrator flake-ledger` shows its chain.'
        ),
        evidence=(
            {
                'observation': (
                    f'{debt.test_id} open {age} > {age_days}d, open_count {debt.open_count}, '
                    f'owner {owner_text}'
                ),
                'measured_at': f'opened_at={debt.opened_at}; read at {now.isoformat()}',
                'ref': f'owner_task_id={debt.owner_task_id or "none"}',
            },
        ),
    )


async def _corroborated_alarm(
    db_path: Path,
    project_id: str,
    row: DebtReportRow,
    age_days: int,
    now: datetime,
    *,
    task_client: FlakeLedgerTaskClient,
) -> HealthAlarm | None:
    """*row*'s class-2 alarm, only if a live re-read still finds it open (INV-3).

    A DONE owner is closed through :func:`resolve_debt` first; only a cycle that still
    will not close escalates.  Raises :class:`_OwnerUnreadable`.
    """
    debt = await _same_open_cycle(db_path, row.debt)
    if debt is None:
        return None
    owner = None
    if debt.owner_task_id is not None:
        owner = await _read_owner(task_client, debt.owner_task_id)
        if owner_liveness(None if owner is None else owner.get('status')) is OwnerLiveness.DONE:
            if await resolve_debt(db_path, project_id, debt.test_id, task_client=task_client):
                return None
            debt = await _same_open_cycle(db_path, debt)
            if debt is None:
                return None
    return _non_convergence_alarm(debt, row.age, owner, age_days, now)


# --- filing --------------------------------------------------------------------


def _is_own_record(esc: Any) -> bool:
    return esc.agent_role == HEALTH_ESCALATION_ROLE


def _covered(sentinels: tuple[str, ...], category: EscalationCategory, queue: Any) -> bool:
    """A pending L2 or a terminal record of any of *sentinels* already answers the alarm:
    a resolved record still covers its window, or the next pass would re-file it."""
    return any(
        queue.get_by_task(sentinel, status='pending', level=2)
        or queue.newest_terminal_by_task(sentinel, category, _is_own_record) is not None
        for sentinel in sentinels
    )


def _file(alarm: HealthAlarm, queue: Any, filing_claimant_run_id: str | None) -> bool:
    """File *alarm* as a born-at-L2 critical record unless one already covers it.
    ``True`` iff this call filed it.  With no queue the decision is logged instead."""
    if queue is None:
        logger.warning(
            'flake_health: %s — %s — but no escalation queue is wired, so it is visible only '
            'in `orchestrator flake-ledger`',
            alarm.category,
            alarm.summary,
        )
        return False
    if _covered((alarm.sentinel, *alarm.also_covered_by), alarm.category, queue):
        return False

    from escalation.models import Escalation  # local, escalation optional dep

    queue.submit(
        Escalation(
            id=queue.make_id(alarm.sentinel),
            task_id=alarm.sentinel,
            agent_role=HEALTH_ESCALATION_ROLE,
            severity='critical',
            level=2,
            category=alarm.category,
            summary=alarm.summary[:_SUMMARY_LIMIT],
            detail=alarm.detail,
            suggested_action=alarm.suggested_action,
            evidence=list(alarm.evidence),
            filing_claimant_run_id=filing_claimant_run_id,
        )
    )
    return True


class _PassFiler:
    """Files one pass's alarms and tallies what it filed and what a record already covered."""

    def __init__(self, queue: Any, filing_claimant_run_id: str | None) -> None:
        self._queue = queue
        self._claimant = filing_claimant_run_id
        self._filed: list[str] = []
        self._deduped = 0

    def file(self, alarm: HealthAlarm) -> None:
        if _file(alarm, self._queue, self._claimant):
            self._filed.append(alarm.sentinel)
        elif self._queue is not None:
            self._deduped += 1

    def is_covered(self, sentinel: str, category: EscalationCategory) -> bool:
        """``False`` with no queue, so every alarm still reaches :func:`_file`'s log."""
        return self._queue is not None and _covered((sentinel,), category, self._queue)

    def count_covered(self, count: int) -> None:
        self._deduped += count

    def report(self) -> HealthPassReport:
        return HealthPassReport(tuple(self._filed), self._deduped)


async def _non_convergence_pass(
    db_path: Path,
    project_id: str,
    report: FlakeLedgerReport,
    now: datetime,
    filer: _PassFiler,
    *,
    task_client: FlakeLedgerTaskClient,
) -> None:
    """Class 2: rows a record already covers are counted with no live read, so the oldest
    rows cannot starve the rest; at most :data:`NON_CONVERGENCE_ROWS_PER_PASS` uncovered
    rows are re-read (INV-3).  An unreadable owner stops class 2 for the pass (INV-4)."""
    candidates = non_convergence_candidates(report)
    uncovered = [
        row for row in candidates
        if not filer.is_covered(
            non_convergence_sentinel(row.debt), EscalationCategory.FLAKE_LEDGER_NON_CONVERGENCE,
        )
    ]
    filer.count_covered(len(candidates) - len(uncovered))
    age_days = report.non_convergence.age_threshold_days
    for row in uncovered[:NON_CONVERGENCE_ROWS_PER_PASS]:
        try:
            alarm = await _corroborated_alarm(
                db_path, project_id, row, age_days, now, task_client=task_client,
            )
        except _OwnerUnreadable as exc:
            logger.warning(
                'flake_health: the owner of %s could not be read (%s); class 2 stops for '
                'this pass', row.debt.test_id, exc,
            )
            return
        if alarm is not None:
            filer.file(alarm)


# --- the sweep -----------------------------------------------------------------


class FlakeHealthSweep:
    """Runs a health pass at most once per ``health_sweep_interval_secs``.

    The harness ticks it every :data:`HEALTH_TICK_SECS`; ``enabled``, the interval and
    every threshold are read from the config handed to each tick, so all of them are
    live under ``reload_config``.
    """

    def __init__(self, *, clock: Callable[[], datetime] = _utc_now) -> None:
        self._clock = clock
        self._last_pass: datetime | None = None

    def _due(self, now: datetime, cfg: FlakeLedgerConfig) -> bool:
        if self._last_pass is None:
            return True
        return (now - self._last_pass).total_seconds() >= cfg.health_sweep_interval_secs

    async def run_tick(
        self,
        db_path: Path,
        project_id: str,
        cfg: FlakeLedgerConfig,
        *,
        task_client: FlakeLedgerTaskClient,
        escalation_queue: Any,
        filing_claimant_run_id: str | None,
    ) -> HealthPassReport | None:
        """One harness tick: ``None`` when disabled, not yet due, or the pass failed.
        Never raises; a cancellation propagates."""
        if not cfg.enabled:
            return None
        now = self._clock()
        if not self._due(now, cfg):
            return None
        self._last_pass = now
        try:
            return await self._run_pass(
                db_path, project_id, cfg, now,
                task_client=task_client,
                escalation_queue=escalation_queue,
                filing_claimant_run_id=filing_claimant_run_id,
            )
        except Exception:
            logger.warning('flake_health: the health pass failed', exc_info=True)
            return None

    async def _run_pass(
        self,
        db_path: Path,
        project_id: str,
        cfg: FlakeLedgerConfig,
        now: datetime,
        *,
        task_client: FlakeLedgerTaskClient,
        escalation_queue: Any,
        filing_claimant_run_id: str | None,
    ) -> HealthPassReport:
        report = await asyncio.to_thread(build_configured_report, db_path, cfg, now=now)
        recent = await asyncio.to_thread(
            build_configured_report, db_path, cfg, now=now, window_hours=systemic_read_hours(cfg),
        )
        report = await corroborate_owners(report, task_client.get_statuses)
        filer = _PassFiler(escalation_queue, filing_claimant_run_id)
        for alarm in [*gate_blind_alarms(report, now), *systemic_alarms(recent)]:
            filer.file(alarm)
        # Last, so a failing owner read cannot cost the other two classes.
        await _non_convergence_pass(
            db_path, project_id, report, now, filer, task_client=task_client,
        )
        result = filer.report()
        logger.info(
            'flake_health: pass at %s filed %d record(s) %s, %d already covered',
            now.isoformat(), len(result.filed), list(result.filed), result.deduped,
        )
        return result
