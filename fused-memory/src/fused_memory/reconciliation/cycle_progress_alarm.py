"""Recon-progress stall alarm (task 3767).

Escalates a reconciliation full cycle that stops ADVANCING while the event
loop stays responsive: the half-wedge that /alive and /health cannot see. It
measures progress — a stage transition, or a write to the executing stage
CLI's session transcript — never total elapsed time, so a long Stage 1 that
keeps working never alarms.

It files on the reconciliation escalation queue (port 8103) only, one record
per stall episode, and never resolves one: the recon-escalation-watcher is
the sole closer (A7b). The response is an escalation, never a restart, which
would destroy the in-flight cycle it exists to diagnose.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

logger = logging.getLogger(__name__)

try:
    from escalation import dedupe  # type: ignore[import-untyped]
    from escalation.models import Escalation  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised only without the optional package
    dedupe = None  # type: ignore[assignment]
    Escalation = None  # type: ignore[assignment,misc]


CYCLE_STALLED_CATEGORY = 'recon_cycle_stalled'

_AGENT_ROLE = 'reconciliation-progress-alarm'

_SUGGESTED_ACTION = (
    'Diagnose, do not restart: a restart destroys the in-flight cycle. Check '
    '/health recon_busy for the run_id and read the journal around '
    'last_progress_at. The recon-escalation-watcher on the reconciliation '
    'escalation queue (port 8103) closes this once the run has advanced or ended.'
)


@dataclass(frozen=True)
class CycleStall:
    """One in-flight cycle observed making no progress past the threshold."""

    project_id: str
    run_id: str
    stage: str | None
    stage_run_id: str
    started_at: str
    progressed_at: datetime
    stalled_for_seconds: float
    threshold_seconds: float


def _subject(stall: CycleStall) -> str:
    return f'recon-{stall.run_id[:8]}'


def _summary(stall: CycleStall) -> str:
    return (
        f'Reconciliation cycle {stall.run_id} ({stall.project_id}) made no '
        f'progress for {int(stall.stalled_for_seconds)}s in stage {stall.stage}'
    )


def _detail(stall: CycleStall) -> str:
    return '\n'.join([
        f'project_id: {stall.project_id}',
        f'run_id: {stall.run_id}',
        f'stage: {stall.stage}',
        f'stage_run_id: {stall.stage_run_id}',
        f'started_at: {stall.started_at}',
        f'last_progress_at: {stall.progressed_at.isoformat()}',
        f'stalled_for_seconds: {int(stall.stalled_for_seconds)}',
        f'threshold_seconds: {stall.threshold_seconds:g}',
    ])


def _episode_key(stall: CycleStall) -> str:
    return f'{stall.project_id}:{stall.run_id}:{stall.progressed_at.isoformat()}'


def _evidence(stall: CycleStall) -> list[dict]:
    return [{
        'observation': (
            f'run {stall.run_id}: no stage transition or stage-CLI transcript '
            f'write since {stall.progressed_at.isoformat()}'
        ),
        'measured_at': datetime.now(UTC).isoformat(),
        'ref': 'ActiveRunRegistry.progress_snapshot + newest_transcript_write',
    }]


async def file_cycle_stall(queue, stall: CycleStall) -> bool:
    """Put *stall* on the recon queue; True when a record now carries it.

    Minted and folded both count as delivered. Never raises: a missing
    package, a missing queue or any failure is a WARNING and False, the
    not-delivered signal the alarm's sentinel keys on.
    """
    if Escalation is None or dedupe is None or queue is None:
        logger.warning(
            'cycle_progress_alarm: no escalation queue; stall of run %s not filed',
            stall.run_id,
        )
        return False
    try:
        subject = _subject(stall)
        esc = Escalation(
            id=queue.make_id(subject),
            task_id=subject,
            agent_role=_AGENT_ROLE,
            severity='blocking',
            category=CYCLE_STALLED_CATEGORY,
            summary=_summary(stall),
            detail=_detail(stall),
            suggested_action=_SUGGESTED_ACTION,
            level=1,
            evidence=_evidence(stall),
            dedupe_fingerprint=dedupe.compute_content_fingerprint(
                CYCLE_STALLED_CATEGORY, 'cycle_stalled', [_episode_key(stall)],
            ),
        )
        await dedupe.submit_or_dedupe_off_loop(
            queue, esc, dedupe.DedupeConfig.for_content_fingerprint(CYCLE_STALLED_CATEGORY),
        )
    except Exception as exc:
        logger.warning(
            'cycle_progress_alarm: failed to file stall of run %s (project %s): %s',
            stall.run_id, stall.project_id, exc,
        )
        return False
    logger.warning(
        'reconciliation.cycle_stalled: run=%s project=%s stage=%s stalled_for=%ds',
        stall.run_id, stall.project_id, stall.stage, int(stall.stalled_for_seconds),
    )
    return True
