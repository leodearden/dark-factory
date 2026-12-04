"""The background loops and startup recovery that ``server/main.py::run_server`` runs beside the MCP transport.

Each spawn helper returns its task handle; ``run_server`` owns teardown.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Protocol

from fused_memory.maintenance.rebuild_summaries import RebuildResult
from fused_memory.middleware.recurrence_mint import (
    REMINT_SWEEP_INTERVAL_SECS,
    run_remint_sweep_loop,
)
from fused_memory.models.scope import is_phantom_project_root
from fused_memory.server.tools import _checkpoint_overrides_db_if_exists
from fused_memory.server.wal_status import CHECKPOINT_STATUS
from fused_memory.services.mem0_write_retry import run_periodic_mem0_retry
from fused_memory.services.supersession_mark import mark_superseded_after_retry
from fused_memory.utils.per_root_sweep import run_per_root_sweep

if TYPE_CHECKING:
    from shared.cost_store import CostStore

    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
    from fused_memory.config.schema import FusedMemoryConfig
    from fused_memory.services.consolidation_ops import MemoryUpdater
    from fused_memory.services.journal_growth_alarm import JournalGrowthAlarm
    from fused_memory.services.mem0_retry_backlog_alarm import Mem0RetryBacklogChecker
    from fused_memory.services.mem0_write_retry import Mem0RetryRunner, OnMem0Landed

    class _Mem0WriteDurabilityService(
        Mem0RetryRunner, Mem0RetryBacklogChecker, MemoryUpdater, Protocol
    ):
        """What startup recovery, the Mem0 retry loop and their supersession landing hook read of the memory service."""

        async def recover_mem0_intents(
            self, *, on_landed: OnMem0Landed | None = None
        ) -> object: ...

    class _FollowupHoldBackfiller(Protocol):
        """What the startup follow-up hold backfill calls on the task interceptor."""

        async def backfill_followup_holds(self, project_root: str, *, known_roots: Sequence[str]) -> int: ...

    class _FollowupRepromoter(Protocol):
        """What the follow-up repromote sweep calls on the task interceptor."""

        async def repromote_followup_holds(
            self, project_root: str, *, known_roots: Sequence[str],
        ) -> tuple[int, ...]: ...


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

# Thread-monitor sampling interval: one thread-count line a minute.
_THREAD_MONITOR_INTERVAL = 60.0

# Event-loop lag heartbeat sampling interval (task 3778). Deliberately much
# shorter than thread_monitor_loop's 60s: the signal is how late a timer actually
# ran, so a stall is only measured when it OVERLAPS a deadline. At 5s, a 15-43s
# wedge overlaps several deadlines and is reported at close to full magnitude;
# at 60s it would be caught roughly half the time and under-reported.
_LOOP_LAG_INTERVAL = 5.0

# How many consecutive BELOW-threshold samples pass before one routine INFO
# heartbeat is emitted (12 x 5s ≈ 60s, matching thread_monitor_loop's cadence).
# Frequent sampling is what makes a stall observable; logging every one of
# those samples would be ~17k INFO lines a day. Threshold CROSSINGS bypass
# this entirely and are always reported on the sample they occur (INV-4
# loud-over-silent) — the throttle only bounds routine chatter.
_LOOP_LAG_INFO_EVERY = 12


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


def _snapshot_threads() -> dict[str, int]:
    """Return a categorised count of live threads plus a ``_total`` key.

    Buckets:
      - ``main``        — the MainThread
      - ``asyncio_pool`` — asyncio loop-internal workers (names start with
                           ``asyncio_``; since CPython 3.9 asyncio's default
                           :class:`~concurrent.futures.ThreadPoolExecutor` uses
                           ``thread_name_prefix='asyncio'``, so its workers are
                           counted here, not in ``executor``)
      - ``executor``    — user-created :class:`concurrent.futures.ThreadPoolExecutor`
                           workers that retain the default ``'ThreadPoolExecutor'``
                           thread name prefix (names start with ``ThreadPoolExecutor``)
      - ``aiosqlite``   — aiosqlite connection worker threads (name starts with
                           ``aiosqlite``)
      - ``timer``       — :class:`threading.Timer` instances (short-lived)
      - ``other``       — everything else

    ``_total`` equals ``len(threading.enumerate())`` at snapshot time.
    """
    threads = threading.enumerate()
    buckets: dict[str, int] = {
        'main': 0,
        'asyncio_pool': 0,
        'executor': 0,
        'aiosqlite': 0,
        'timer': 0,
        'other': 0,
    }
    for t in threads:
        name = t.name or ''
        if name == 'MainThread':
            buckets['main'] += 1
        elif name.startswith('asyncio_'):
            buckets['asyncio_pool'] += 1
        elif name.startswith('ThreadPoolExecutor'):
            buckets['executor'] += 1
        elif name.startswith('aiosqlite'):
            buckets['aiosqlite'] += 1
        elif isinstance(t, threading.Timer):
            buckets['timer'] += 1
        else:
            buckets['other'] += 1
    buckets['_total'] = len(threads)
    return buckets


def _thread_monitor_iteration(prev: int, threshold: int) -> int:
    """Single iteration of the thread-monitor loop.

    Reads ``threading.active_count()``, decides log level, and emits log
    records. Returns the new *prev* value for the next iteration.

    When above *threshold*, :func:`_snapshot_threads` is called *before*
    logging so the ``threads=N`` WARNING line and the ``breakdown=`` line
    are guaranteed to derive from the same :func:`threading.enumerate` call.

    If the snapshot's ``_total`` settles back to ≤ *threshold* and delta is
    zero (transient burst that resolved between the two reads), one INFO line
    with ``transient=true`` is emitted so operators can distinguish a resolved
    spike from a sustained one.  When the spike resolves but delta is non-zero
    (count changed relative to *prev*), the first branch emits an ordinary INFO
    line — that is intentional, as the non-zero delta already distinguishes it
    from steady-state silence.

    Extracted from :func:`thread_monitor_loop` so unit tests can exercise the
    logging logic without mocking ``asyncio.sleep``.
    """
    count = threading.active_count()
    snapshot: dict[str, int] | None = None
    if count > threshold:
        # Snapshot first so the WARNING and breakdown lines are consistent.
        snapshot = _snapshot_threads()
        count = snapshot['_total']
    delta = count - prev
    if delta != 0 or count > threshold:
        level = logging.WARNING if count > threshold else logging.INFO
        logger.log(level, 'thread_monitor: threads=%d delta=%+d', count, delta)
        if count > threshold and snapshot is not None:
            breakdown = ' '.join(f'{k}={v}' for k, v in sorted(snapshot.items()))
            logger.log(level, 'thread_monitor: breakdown %s', breakdown)
    elif snapshot is not None:
        # Transient spike: active_count exceeded threshold but settled by snapshot time.
        # delta is always 0 here (the guarding `if` excludes delta != 0), so it is
        # omitted from the message to avoid a misleading constant "delta=+0" token.
        logger.info('thread_monitor: threads=%d transient=true', count)
    return count


async def thread_monitor_loop(threshold: int, interval: float = _THREAD_MONITOR_INTERVAL) -> None:
    """Log the live thread count every *interval* s, warning above *threshold*, via :func:`_thread_monitor_iteration`.

    A raising sample is logged and skipped, keeping the previous count, as
    :func:`_loop_lag_monitor` does: a dead heartbeat looks like a quiet one.
    """
    prev = 0
    while True:
        await asyncio.sleep(interval)
        try:
            prev = _thread_monitor_iteration(prev, threshold)
        except Exception:
            logger.exception('thread_monitor: sample failed; continuing')


def _loop_lag_iteration(overshoot_ms: float, threshold_ms: float) -> None:
    """Log one event-loop-lag sample: INFO below *threshold_ms*, WARNING at/above.

    *overshoot_ms* is how much LATER than requested a timer callback actually
    ran — i.e. how long the loop thread was occupied by something that did not
    yield. It is the on-loop counterpart to
    ``server/main.py::_watchdog_thread_loop``, which pings systemd from a dedicated OS thread precisely so a wedged loop
    cannot suppress the heartbeat. That off-loop design is what let task 3778's
    defect run for days: the watchdog kept pinging, the process stayed alive,
    and the only visible symptom was ``/health`` timing out for 15-43s while
    the reconciliation renderer fanned ~500 synchronous ``git`` probes out on
    the loop thread. This function is the missing half — it reports that the
    loop itself stopped being scheduled.

    The measured lag is rendered INTO the message rather than only exposed as a
    queryable field: the failure mode was that nobody was told, so the signal
    has to be loud at the moment it occurs (INV-4 loud-over-silent).

    At/above (not merely above) the threshold warns, so a lag sitting exactly
    on an operator's configured bar is not silently rounded into the quiet
    branch.

    Extracted from the :func:`_loop_lag_monitor` coroutine for the same reason
    :func:`_thread_monitor_iteration` was extracted from
    :func:`thread_monitor_loop` — so unit tests can exercise the logging logic without mocking
    ``asyncio.sleep``.
    """
    if overshoot_ms >= threshold_ms:
        logger.warning(
            'loop_lag: lag=%.1fms threshold=%.0fms — event loop was blocked '
            '(on-loop heartbeat; see _watchdog_thread_loop for the off-loop one)',
            overshoot_ms, threshold_ms,
        )
    else:
        logger.info(
            'loop_lag: lag=%.1fms threshold=%.0fms', overshoot_ms, threshold_ms,
        )


async def _loop_lag_monitor(threshold_ms: float, interval: float | None = None) -> None:
    """Sample event-loop scheduling delay forever, reporting via _loop_lag_iteration.

    Each pass records ``loop.time()``, sleeps *interval*, and measures how far
    past the deadline the callback actually ran. A healthy loop overshoots by
    microseconds-to-milliseconds; a loop occupied by blocking work overshoots
    by however long that work took.

    *interval* defaults to the module-level :data:`_LOOP_LAG_INTERVAL` at CALL
    time (not as a bound default argument) so a test can move the constant.

    Reporting policy: every at/above-threshold sample is reported immediately —
    a crossing is never deferred or aggregated away — while below-threshold
    samples are throttled to one INFO per :data:`_LOOP_LAG_INFO_EVERY` samples
    so the routine heartbeat matches :func:`thread_monitor_loop`'s ~60s cadence
    instead of logging every sample.

    A raising :func:`_loop_lag_iteration` is caught and logged rather than
    allowed to end the loop, for the same reason
    ``server/main.py::_watchdog_thread_loop`` guards its ping (task 1731): a dead heartbeat is indistinguishable from a
    healthy one, which is exactly the failure class this probe exists to close.
    """
    loop = asyncio.get_running_loop()
    quiet_samples = 0
    while True:
        sample_interval = _LOOP_LAG_INTERVAL if interval is None else interval
        started = loop.time()
        await asyncio.sleep(sample_interval)
        overshoot_ms = max(0.0, (loop.time() - started - sample_interval) * 1000)
        crossed = overshoot_ms >= threshold_ms
        quiet_samples += 1
        if crossed or quiet_samples >= _LOOP_LAG_INFO_EVERY:
            quiet_samples = 0
            try:
                _loop_lag_iteration(overshoot_ms, threshold_ms)
            except Exception:
                logger.exception(
                    'loop_lag: heartbeat report failed (lag=%.1fms); continuing',
                    overshoot_ms,
                )


def start_loop_lag_monitor(config) -> asyncio.Task[None]:
    """Spawn the loop-lag heartbeat and RETURN its handle for teardown.

    Returning the task is the load-bearing difference from
    :func:`thread_monitor_loop`, which ``run_server`` spawns with a bare
    unreferenced ``asyncio.create_task``: an un-referenced task can be
    garbage-collected mid-flight and emits a "Task was destroyed but it is
    pending" line on shutdown. ``run_server``'s ``checkpoint_task`` is the
    correct precedent — retain the handle, then ``cancel()`` + ``await`` it in
    ``run_server``'s teardown.

    The threshold is read from :class:`ServerConfig` (``loop_lag_warn_ms``)
    rather than hardcoded, so an operator can tune it per box — across a
    RESTART, exactly like ``thread_warn_threshold``, which ``run_server`` hands
    :func:`thread_monitor_loop` by value the same way ``threshold_ms`` is
    captured below.

    It is deliberately NOT hot-reloadable, and saying so here is the point:
    ``server.loop_lag_warn_ms`` is absent from
    :data:`fused_memory.config.reload.RELOADABLE_FIELDS`, so ``reload_config``
    reports the leaf ``restart_required`` and leaves the running monitor
    alone. It could not simply be allowlisted either — the value is captured BY
    VALUE here and closed over by a task that runs for the process lifetime,
    which is the "captured at construction" shape ``reload.py``'s docstring
    names as the disqualifying condition. Promoting it to the green tier means
    BOTH halves: pass the config object down and re-read the leaf per sample,
    then add the allowlist entry with the live-consumer test its neighbours
    carry.
    """
    threshold_ms = float(config.server.loop_lag_warn_ms)
    return asyncio.create_task(
        _loop_lag_monitor(threshold_ms=threshold_ms),
        name='loop_lag_monitor',
    )


def _mark_supersedes_on_landing(memory_service: MemoryUpdater) -> OnMem0Landed:
    """The hook every Mem0 re-issue path runs when it lands: mark the write's journaled supersedes.

    Composed here because the service layer cannot import supersession_mark
    without pulling server modules up into it.
    """
    return partial(mark_superseded_after_retry, memory_service)


async def recover_mem0_intents_at_startup(memory_service: _Mem0WriteDurabilityService) -> None:
    summary = await memory_service.recover_mem0_intents(
        on_landed=_mark_supersedes_on_landing(memory_service)
    )
    logger.info(f'mem0 intent recovery at startup: {summary}')


def start_mem0_retry_loop(memory_service: _Mem0WriteDurabilityService) -> asyncio.Task[None]:
    """Spawn the Mem0 write retry pass and its backlog check on the service's own policy; RETURN one handle for teardown.

    Each runs in its own loop, so a failing pass never skips the check.
    """
    policy = memory_service.mem0_retry_policy

    async def _run_both() -> None:
        async with asyncio.TaskGroup() as loops:
            loops.create_task(run_periodic_mem0_retry(
                partial(
                    memory_service.retry_due_mem0_intents,
                    on_landed=_mark_supersedes_on_landing(memory_service),
                ),
                interval_seconds=policy.poll_interval_seconds,
                what='retry pass',
            ))
            loops.create_task(run_periodic_mem0_retry(
                memory_service.check_mem0_retry_backlog,
                interval_seconds=policy.backlog_check_interval_seconds,
                what='retry backlog check',
            ))

    task = asyncio.create_task(_run_both(), name='mem0_write_retry')
    logger.info(
        '  Mem0 write retry loop: every %.0fs, up to %d due intents per pass; '
        'backlog age checked every %.0fs',
        policy.poll_interval_seconds,
        policy.batch_size,
        policy.backlog_check_interval_seconds,
    )
    return task


def start_remint_sweep(
    task_backend: TaskBackendProtocol | None,
    remint: Callable[[str], Awaitable[object]],
    project_roots: Iterable[str],
) -> asyncio.Task[None] | None:
    """Spawn the recurrence re-mint sweep (task 6572) and RETURN its handle for teardown.

    The sweep repairs chains left done with no successor by a failed mint or a
    crash between the done write and the mint. Without a task backend there
    is no chain to repair, so nothing is spawned.
    """
    if task_backend is None:
        logger.info('  Recurrence re-mint sweep: disabled (no task backend)')
        return None
    roots = tuple(project_roots)
    logger.info(
        '  Recurrence re-mint sweep: enabled (at startup, then every %.0fs, %d project root(s))',
        REMINT_SWEEP_INTERVAL_SECS,
        len(roots),
    )
    return asyncio.create_task(
        run_remint_sweep_loop(remint, roots), name='recurrence_remint_sweep',
    )


async def backfill_followup_holds_at_startup(
    config: FusedMemoryConfig,
    interceptor: _FollowupHoldBackfiller,
    project_roots: Iterable[str],
) -> None:
    """Hold each known project's pending follow-up stock behind its holder, before serving.

    One project's failure is logged and never blocks startup or the other
    projects (plans/follow-up-filing-shape-prd.md §3 decision 12). Every
    project's backfill reads every real root, since another project can wait
    on its follow-ups.
    """
    if not config.followup_hold.backfill_enabled:
        logger.info('  Follow-up hold backfill: disabled (followup_hold.backfill_enabled)')
        return
    real_roots = await _real_project_roots(project_roots)
    for root in real_roots:
        try:
            held = await interceptor.backfill_followup_holds(root, known_roots=real_roots)
        except Exception:
            logger.exception('  Follow-up hold backfill failed for %s', root)
            continue
        logger.info('  Follow-up hold backfill: held %d task(s) in %s', held, root)


def start_followup_repromote_sweep(
    config: FusedMemoryConfig,
    repromoter: _FollowupRepromoter,
    project_roots: Iterable[str],
) -> asyncio.Task[None] | None:
    """Spawn the sweep that re-drives lost follow-up promotions, and RETURN its handle for teardown.

    Each pass sweeps every real root, reading every real root, since a task in one project can
    wait on a held task in another (plans/follow-up-filing-shape-prd.md §3 decision 14).
    """
    if not config.followup_hold.repromote_enabled:
        logger.info('  Follow-up repromote sweep: disabled (followup_hold.repromote_enabled)')
        return None
    interval_secs = config.followup_hold.repromote_interval_seconds
    roots = tuple(project_roots)

    async def sweep_real_roots() -> None:
        real_roots = await _real_project_roots(roots)
        logger.info(
            '  Follow-up repromote sweep: at startup, then every %.0fs, %d project root(s)',
            interval_secs,
            len(real_roots),
        )
        await run_per_root_sweep(
            partial(repromoter.repromote_followup_holds, known_roots=real_roots),
            real_roots,
            interval_secs=interval_secs,
            log=logger,
            failure_label='followup_repromote_sweep_failed',
        )

    return asyncio.create_task(sweep_real_roots(), name='followup_repromote_sweep')


async def _real_project_roots(project_roots: Iterable[str]) -> tuple[str, ...]:
    real_roots: list[str] = []
    for root in project_roots:
        if await asyncio.to_thread(is_phantom_project_root, root):
            logger.warning('  Follow-up hold: skipping %s, not a directory', root)
        else:
            real_roots.append(root)
    return tuple(real_roots)


async def _run_rebuild_summaries_cycle(memory_service, cfg) -> None:
    """One pass of the entity-summary staleness backstop (fix (b), task 1958).

    Follow-up to task 1949's fix (a) (best-effort post-ingestion refresh of
    the edge endpoints returned by a single write): that leaves residual
    drift for entities graphiti_core resolves against but that are not in
    the returned edge list. This periodic sweep of
    ``memory_service.rebuild_entity_summaries`` bounds that drift regardless
    of cause. Extracted from :func:`periodic_rebuild_summaries_loop` so unit
    tests can exercise the fan-out without waiting for
    ``cfg.interval_seconds``.

    Each project's result (``rebuilt``/``stale_entities``/``skipped``/
    ``errors`` and the four read-completeness keys) is logged so an operator
    can see whether the sweep is actually reducing staleness — at WARNING
    when the project reported any per-entity errors OR its corpus is not
    proven complete (either verdict not ``is True``), INFO otherwise.
    """
    if not cfg.enabled or not cfg.projects:
        return
    for project_id in cfg.projects:
        try:
            raw = await memory_service.rebuild_entity_summaries(
                project_id=project_id,
                force=cfg.force,
                _source='periodic_maintenance',
            )
        except Exception:
            logger.exception('rebuild_entity_summaries failed for project %s', project_id)
            continue
        result = RebuildResult.from_service_result(raw or {})
        log_fn = (
            logger.warning
            if result.errors or not result.corpus_proven_complete
            else logger.info
        )
        log_fn(
            'summary rebuild project=%s rebuilt=%s stale=%s skipped=%s errors=%s %s',
            project_id,
            result.rebuilt,
            result.stale_entities,
            result.skipped,
            result.errors,
            result.completeness_summary,
        )


async def periodic_rebuild_summaries_loop(memory_service, cfg) -> None:
    """Run ``_run_rebuild_summaries_cycle`` every ``cfg.interval_seconds``.

    Mirrors :func:`periodic_checkpoint_loop`: sleeps first so a restart
    doesn't immediately re-sweep, returns cleanly on cancellation, and bounds
    entity-summary staleness (fix (b), esc-1949-18) regardless of cause.
    """
    while True:
        try:
            await asyncio.sleep(cfg.interval_seconds)
        except asyncio.CancelledError:
            return
        logger.debug(
            'summary rebuild loop: sweep starting over %d project(s)', len(cfg.projects)
        )
        await _run_rebuild_summaries_cycle(memory_service, cfg)
