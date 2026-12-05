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
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from escalation.categories import EscalationCategory

from orchestrator.config import FlakeLedgerConfig
from orchestrator.flake_ledger import NEVER_WIDEN_A_TIMEOUT, FlakeLedgerTaskClient
from orchestrator.flake_report import (
    FlakeLedgerReport,
    GateBlindCounter,
    build_configured_report,
    corroborate_owners,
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
    and the dedup key: one record per subject per window."""

    category: EscalationCategory
    sentinel: str
    summary: str
    detail: str
    suggested_action: str
    evidence: tuple[EvidenceEntry, ...]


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


# --- filing --------------------------------------------------------------------


def _is_own_record(esc: Any) -> bool:
    return esc.agent_role == HEALTH_ESCALATION_ROLE


def _already_filed(alarm: HealthAlarm, queue: Any) -> bool:
    """A pending L2 or a terminal record of this sentinel already answers *alarm*: a
    resolved record still covers its window, or the next pass would re-file it."""
    return bool(queue.get_by_task(alarm.sentinel, status='pending', level=2)) or (
        queue.newest_terminal_by_task(alarm.sentinel, alarm.category, _is_own_record) is not None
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
    if _already_filed(alarm, queue):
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
                db_path, cfg, now,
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
        cfg: FlakeLedgerConfig,
        now: datetime,
        *,
        task_client: FlakeLedgerTaskClient,
        escalation_queue: Any,
        filing_claimant_run_id: str | None,
    ) -> HealthPassReport:
        report = await asyncio.to_thread(build_configured_report, db_path, cfg, now=now)
        report = await corroborate_owners(report, task_client.get_statuses)
        filed: list[str] = []
        deduped = 0
        for alarm in gate_blind_alarms(report, now):
            if _file(alarm, escalation_queue, filing_claimant_run_id):
                filed.append(alarm.sentinel)
            elif escalation_queue is not None:
                deduped += 1
        logger.info(
            'flake_health: pass at %s filed %d record(s) %s, %d already covered',
            now.isoformat(), len(filed), filed, deduped,
        )
        return HealthPassReport(tuple(filed), deduped)
