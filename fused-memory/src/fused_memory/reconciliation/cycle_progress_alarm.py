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

import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

from escalation.dedupe import (
    DedupeConfig,
    compute_content_fingerprint,
    submit_or_dedupe,
)
from escalation.models import STATUS_ACCEPTED_UNPERSISTED, Escalation, EvidenceEntry
from escalation.queue import EscalationQueue

from fused_memory.reconciliation import RECONCILIATION_STAGE_CAP_WAIT_SANITY_SECS
from fused_memory.reconciliation.active_runs import CycleProgress

logger = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 60.0

# Stage entry stamps progress before BaseStage.run assembles its payload and
# spawns the CLI. The longest measured gap from one stage's CLI returning to
# the next stage's spawn was 553s, over 12,043 completed runs (2026-04-07 to
# 2026-11-29), and it bounds that assembly from above.
STAGE_PRE_SPAWN_ALLOWANCE_SECS = 600.0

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
    """One in-flight cycle observed, at *observed_at*, making no progress past the threshold."""

    project_id: str
    run_id: str
    stage: str | None
    stage_run_id: str
    started_at: str
    progressed_at: datetime
    observed_at: datetime
    threshold_seconds: float

    @property
    def stalled_for_seconds(self) -> float:
        return (self.observed_at - self.progressed_at).total_seconds()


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


def _evidence(stall: CycleStall) -> list[EvidenceEntry]:
    return [{
        'observation': (
            f'run {stall.run_id}: no stage transition or stage-CLI transcript '
            f'write since {stall.progressed_at.isoformat()}'
        ),
        'measured_at': stall.observed_at.isoformat(),
        'ref': 'ActiveRunRegistry.progress_snapshot + newest_transcript_write',
    }]


def _escalation(queue: EscalationQueue, stall: CycleStall) -> Escalation:
    subject = _subject(stall)
    return Escalation(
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
        dedupe_fingerprint=compute_content_fingerprint(
            CYCLE_STALLED_CATEGORY, 'cycle_stalled', [_episode_key(stall)],
        ),
    )


def file_cycle_stall(queue: EscalationQueue | None, stall: CycleStall) -> bool:
    """Put *stall* on the recon queue and report whether it is on record.

    True when the queue confirms a record carries the stall: a minted record
    re-read on disk, or a fold into its pending parent. An accepted write the
    queue could not read back (accepted_unpersisted), a missing queue, or any
    failure is a WARNING and False, the not-delivered signal the alarm's
    sentinel keys on.

    Blocking queue I/O from the id mint to the read-back: the alarm runs it
    on its own worker thread.
    """
    if queue is None:
        logger.warning(
            'cycle_progress_alarm: no escalation queue; stall of run %s not filed',
            stall.run_id,
        )
        return False
    try:
        outcome = submit_or_dedupe(
            queue,
            _escalation(queue, stall),
            DedupeConfig.for_content_fingerprint(CYCLE_STALLED_CATEGORY),
        )
    except Exception as exc:
        logger.warning(
            'cycle_progress_alarm: failed to file stall of run %s (project %s): %s',
            stall.run_id, stall.project_id, exc,
        )
        return False
    if outcome.get('status') == STATUS_ACCEPTED_UNPERSISTED:
        logger.warning(
            'cycle_progress_alarm: stall of run %s (project %s) was accepted as %s '
            'but not confirmed on disk (persist_check=%s); it stays unclaimed so '
            'the next check files again',
            stall.run_id, stall.project_id, outcome.get('id'),
            outcome.get('persist_check'),
        )
        return False
    logger.warning(
        'reconciliation.cycle_stalled: run=%s project=%s stage=%s stalled_for=%ds',
        stall.run_id, stall.project_id, stall.stage, int(stall.stalled_for_seconds),
    )
    return True


def minimum_stall_threshold_seconds(stage_startup_grace_secs: float) -> float:
    """The floor a stall threshold must exceed.

    After its entry stamp a healthy stage may legitimately write nothing
    through its pre-spawn payload assembly, its whole usage-cap park and its
    CLI startup grace, so a threshold at or below their sum would alarm on it.
    """
    return (
        STAGE_PRE_SPAWN_ALLOWANCE_SECS
        + RECONCILIATION_STAGE_CAP_WAIT_SANITY_SECS
        + stage_startup_grace_secs
    )


def _stall_of(
    cycle: CycleProgress,
    transcript_write: datetime | None,
    *,
    now: datetime,
    threshold_seconds: float,
) -> CycleStall | None:
    progressed_at = max(cycle.progressed_at, transcript_write or cycle.progressed_at)
    stall = CycleStall(
        project_id=cycle.project_id,
        run_id=cycle.run_id,
        stage=cycle.stage,
        stage_run_id=cycle.stage_run_id,
        started_at=cycle.started_at,
        progressed_at=progressed_at,
        observed_at=now,
        threshold_seconds=threshold_seconds,
    )
    return stall if stall.stalled_for_seconds > threshold_seconds else None


def find_stalled_cycles(
    cycles: Iterable[CycleProgress],
    transcript_writes: Mapping[str, datetime | None],
    *,
    now: datetime,
    threshold_seconds: float,
) -> list[CycleStall]:
    """Each cycle whose last progress is older than *threshold_seconds*.

    Last progress is the later of the registry's stamp and the newest
    transcript write of the run executing the cycle's stage.
    """
    stalls = (
        _stall_of(
            cycle,
            transcript_writes.get(cycle.stage_run_id),
            now=now,
            threshold_seconds=threshold_seconds,
        )
        for cycle in cycles
    )
    return [stall for stall in stalls if stall is not None]


class CycleProgressAlarm:
    """Files one recon_cycle_stalled escalation per stall episode.

    A stall episode is one run stuck at one last-progress instant. The
    alarm remembers the instant it delivered for each run, so it files again
    only once that run has progressed past it and stalled anew, or for a new
    run.

    The transcript reads and the filing run on a worker thread the alarm
    owns, so a default executor exhausted by threads stuck elsewhere cannot
    silence it, and queue I/O never blocks the loop. ``close()`` releases
    that thread.
    """

    def __init__(
        self,
        *,
        read_cycles: Callable[[], Sequence[CycleProgress]],
        read_transcript_write: Callable[[str], datetime | None],
        file_stall: Callable[[CycleStall], bool],
        threshold_seconds: float,
        stage_startup_grace_secs: float,
        clock: Callable[[], datetime],
    ) -> None:
        floor = minimum_stall_threshold_seconds(stage_startup_grace_secs)
        if threshold_seconds <= floor:
            raise ValueError(
                f'cycle_progress_stall_threshold_seconds={threshold_seconds:g} must '
                f'exceed {floor:g}s: the stage pre-spawn allowance '
                f'({STAGE_PRE_SPAWN_ALLOWANCE_SECS:g}s) plus the stage cap-wait bound '
                f'({RECONCILIATION_STAGE_CAP_WAIT_SANITY_SECS:g}s) plus '
                f'stage_startup_grace_secs ({stage_startup_grace_secs:g}s)'
            )
        self._read_cycles = read_cycles
        self._read_transcript_write = read_transcript_write
        self._file_stall = file_stall
        self._threshold_seconds = threshold_seconds
        self._clock = clock
        self._delivered: dict[str, datetime] = {}
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='recon-progress-alarm',
        )

    async def check_once(self) -> list[CycleStall]:
        """File each new stall episode; return the stalls delivered."""
        cycles = self._read_cycles()
        self._forget_ended_runs(cycles)
        stage_run_ids = frozenset(cycle.stage_run_id for cycle in cycles)
        transcript_writes = await asyncio.get_running_loop().run_in_executor(
            self._worker, self._read_transcript_writes, stage_run_ids,
        )
        stalls = find_stalled_cycles(
            cycles,
            transcript_writes,
            now=self._clock(),
            threshold_seconds=self._threshold_seconds,
        )
        delivered = []
        for stall in stalls:
            if not self._already_delivered(stall) and await self._deliver(stall):
                delivered.append(stall)
        return delivered

    async def run_forever(self, interval_seconds: float = CHECK_INTERVAL_SECONDS) -> None:
        """Check every *interval_seconds* until cancelled.

        A failed check is a WARNING, and so is a check still running after
        *interval_seconds*: the sign of a blocked worker thread.
        """
        while True:
            await self._check_reporting_overrun(interval_seconds)
            await asyncio.sleep(interval_seconds)

    def close(self) -> None:
        """Release the worker thread, never waiting on a blocked one."""
        self._worker.shutdown(wait=False, cancel_futures=True)

    async def _check_reporting_overrun(self, interval_seconds: float) -> None:
        check = asyncio.ensure_future(self.check_once())
        try:
            _, still_running = await asyncio.wait({check}, timeout=interval_seconds)
            if still_running:
                logger.warning(
                    'cycle_progress_alarm: a check is still running after %gs; its '
                    'worker thread may be blocked on transcript or queue I/O',
                    interval_seconds,
                )
            await check
        except Exception as exc:
            logger.warning('cycle_progress_alarm: check failed: %r', exc)
        finally:
            check.cancel()

    def _forget_ended_runs(self, cycles: Sequence[CycleProgress]) -> None:
        live = {cycle.run_id for cycle in cycles}
        for run_id in self._delivered.keys() - live:
            del self._delivered[run_id]

    def _read_transcript_writes(
        self, stage_run_ids: Iterable[str],
    ) -> dict[str, datetime | None]:
        return {run_id: self._read_transcript_write(run_id) for run_id in stage_run_ids}

    def _already_delivered(self, stall: CycleStall) -> bool:
        delivered_for = self._delivered.get(stall.run_id)
        return delivered_for is not None and stall.progressed_at <= delivered_for

    async def _deliver(self, stall: CycleStall) -> bool:
        filed = await asyncio.get_running_loop().run_in_executor(
            self._worker, self._file_stall, stall,
        )
        if not filed:
            return False
        self._delivered[stall.run_id] = stall.progressed_at
        return True
