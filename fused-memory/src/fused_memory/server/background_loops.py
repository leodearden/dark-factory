"""The background loops and startup recovery that ``server/main.py::run_server`` runs beside the MCP transport.

Each spawn helper returns its task handle; ``run_server`` owns teardown.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING

from fused_memory.server.tools import _checkpoint_overrides_db_if_exists
from fused_memory.server.wal_status import CHECKPOINT_STATUS

if TYPE_CHECKING:
    from shared.cost_store import CostStore

    from fused_memory.services.journal_growth_alarm import JournalGrowthAlarm

logger = logging.getLogger(__name__)

# Periodic WAL TRUNCATE checkpoint interval. The 2026-05-13 incident
# (see docs/task-recovery-2026-05-13/) was caused in part by SQLite's
# default auto-checkpoint stalling for ~60 hours under reader pressure,
# letting the WAL accumulate ~3 days of un-checkpointed writes. The
# periodic loop below TRUNCATEs each store's WAL on a known cadence so
# the on-disk main DB advances independent of reader-snapshot pinning.
# 5 min is short enough to bound recovery work on crash to a small
# WAL window, long enough to avoid I/O churn under steady load.
CHECKPOINT_INTERVAL = 300.0


def collect_checkpoint_targets(
    *,
    taskmaster,
    recon_journal,
    event_buffer,
    ticket_store,
    write_journal,
    memory_service,
    known_projects: dict[str, str] | None = None,
    recon_ledger=None,
    invocations_store: CostStore | None = None,
) -> list[tuple[str, object]]:
    """Gather every live SQLite store that exposes a ``checkpoint`` method.

    Returns ``[(name, callable)]`` pairs. ``SqliteTaskBackend.checkpoint_all``
    returns a per-project dict; the others return ``(busy, log, checkpointed)``.
    The loop in :func:`periodic_checkpoint_loop` normalises both.

    When *known_projects* is provided (a ``{project_id: project_root}`` map),
    one ``overrides:{project_id}`` target is appended per project.  Each target
    calls :func:`~fused_memory.server.tools._checkpoint_overrides_db_if_exists`,
    which is a no-op when the DB file is absent (preventing phantom DB creation
    for projects that have never set an override).  Passing ``None`` (the
    default) leaves existing callers unchanged.
    """
    targets: list[tuple[str, object]] = []
    if taskmaster is not None and hasattr(taskmaster, 'checkpoint_all'):
        targets.append(('task_backend', taskmaster.checkpoint_all))
    if recon_journal is not None and hasattr(recon_journal, 'checkpoint'):
        targets.append(('recon_journal', recon_journal.checkpoint))
    if event_buffer is not None and hasattr(event_buffer, 'checkpoint'):
        targets.append(('event_buffer', event_buffer.checkpoint))
    if ticket_store is not None and hasattr(ticket_store, 'checkpoint'):
        targets.append(('ticket_store', ticket_store.checkpoint))
    if recon_ledger is not None and hasattr(recon_ledger, 'checkpoint'):
        targets.append(('recon_ledger', recon_ledger.checkpoint))
    if write_journal is not None and hasattr(write_journal, 'checkpoint'):
        targets.append(('write_journal', write_journal.checkpoint))
    dq = getattr(memory_service, 'durable_queue', None)
    if dq is not None and hasattr(dq, 'checkpoint'):
        targets.append(('durable_queue', dq.checkpoint))
    pe = getattr(memory_service, 'planned_episode_registry', None)
    if pe is not None and hasattr(pe, 'checkpoint'):
        targets.append(('planned_episode_registry', pe.checkpoint))
    shadow = getattr(memory_service, 'overreach_shadow', None)
    if shadow is not None and hasattr(shadow, 'checkpoint'):
        targets.append(('overreach_shadow', shadow.checkpoint))
    if invocations_store is not None and hasattr(invocations_store, 'checkpoint'):
        targets.append(('invocations_ledger', invocations_store.checkpoint))
    if known_projects:
        for project_id, root in known_projects.items():
            targets.append((
                f'overrides:{project_id}',
                partial(_checkpoint_overrides_db_if_exists, root),
            ))
    return targets


async def _run_checkpoint_cycle(targets: list[tuple[str, object]]) -> None:
    """One pass of WAL TRUNCATE checkpoints over every target.

    Updates :data:`~fused_memory.server.wal_status.CHECKPOINT_STATUS` and logs
    WARN when busy>0. Extracted from :func:`periodic_checkpoint_loop` so unit
    tests can exercise the bookkeeping without waiting for
    ``CHECKPOINT_INTERVAL``.
    """
    now_iso = datetime.now(UTC).isoformat()
    for name, fn in targets:
        try:
            result = await fn()  # type: ignore[misc]
        except Exception as exc:
            logger.exception('checkpoint %s failed', name)
            CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': -1,
                'log': -1,
                'checkpointed': -1,
                'detail': f'error: {exc}',
            }
            continue
        if isinstance(result, dict):
            # SqliteTaskBackend.checkpoint_all returns per-project dict.
            # Aggregate to a single triple for the dashboard and log
            # per-project rows for diagnosis.
            agg_busy = 0
            agg_log = 0
            agg_chk = 0
            for proj, r in result.items():
                agg_busy = max(agg_busy, int(r.get('busy', 0) or 0))
                agg_log += int(r.get('log', 0) or 0)
                agg_chk += int(r.get('checkpointed', 0) or 0)
                if int(r.get('busy', 0) or 0) > 0:
                    logger.warning(
                        'checkpoint busy: %s project=%s busy=%s log=%s checkpointed=%s',
                        name, proj, r.get('busy'), r.get('log'),
                        r.get('checkpointed'),
                    )
            CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': agg_busy,
                'log': agg_log,
                'checkpointed': agg_chk,
                'detail': f'{len(result)} project(s)',
            }
        else:
            busy, log_n, chk = result
            CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': busy,
                'log': log_n,
                'checkpointed': chk,
                'detail': None,
            }
            if busy > 0:
                logger.warning(
                    'checkpoint busy: %s busy=%s log=%s checkpointed=%s',
                    name, busy, log_n, chk,
                )


async def periodic_checkpoint_loop(
    targets: list[tuple[str, object]],
    *,
    growth_alarm: JournalGrowthAlarm | None = None,
    interval: float = CHECKPOINT_INTERVAL,
) -> None:
    """Run ``_run_checkpoint_cycle`` every *interval* s (:data:`CHECKPOINT_INTERVAL`).

    Bounds the un-flushed WAL window so a stalled PASSIVE auto-checkpoint
    (the 2026-05-13 failure mode) can't accumulate indefinitely. The
    cycle is independent of the per-project write lock — SQLite serialises
    the checkpoint against writers internally. After each cycle the
    write-journal *growth_alarm* gets its tick; its failure is logged and
    never stops checkpointing.
    """
    while True:
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return
        await _run_checkpoint_cycle(targets)
        if growth_alarm is not None:
            try:
                await growth_alarm.maybe_check()
            except Exception:
                logger.exception('write_journal growth alarm failed; checkpointing continues')
