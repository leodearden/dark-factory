"""Pure shape adapters that reshape existing aggregator outputs into the
``window.DF_DATA`` keys consumed by the redux React dashboard.

These functions are deliberately I/O-free and FastAPI-free so they can be
exercised in unit tests with synthetic aggregator output.  Routes in
``dashboard.app`` call the existing async aggregators, then pass their results
through the matching ``shape_*`` function before serialising as JSON.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from shared.timestamps import parse_timestamp_or_warn

from dashboard.data import census
from dashboard.data.burndown import (
    SAMPLE_FRESHNESS_BOUND_SECONDS,
    aggregate_forecast_confidence,
    aggregate_window_completion,
    compute_forecast_confidence,
    compute_parity_alarm,
    compute_window_completion,
)
from dashboard.data.chart_utils import ChartData, trim_leading_zero_buckets
from dashboard.data.datum import (
    Datum,
    DatumContractError,
    DatumInvariant,
    DatumState,
    aged_at,
    map_datum,
    validate_datum,
)
from dashboard.data.escalation_corpus import EscalationView
from dashboard.data.label_spans import label_spans
from dashboard.data.merge_queue import LandingRateSeries, MergeAttempts
from dashboard.data.outcome_colors import assign_outcome_colors
from dashboard.data.performance import EMPTY_HISTORY, PerformanceHistory, PerformanceListing
from dashboard.data.reconciliation import AgentActivity
from dashboard.data.stats_utils import percentile
from dashboard.data.utils import resolve_now
from dashboard.data.write_journal import MemoryOps
from dashboard.project_labels import ProjectLabels, basename_label

# ---------------------------------------------------------------------------
# ORCHESTRATORS + PROJECTS
# ---------------------------------------------------------------------------


def shape_orchestrators(
    orchestrators: Iterable[Mapping[str, Any]],
    *,
    labels: ProjectLabels,
    running_spark: Mapping[str, list] | None = None,
) -> dict[str, Any]:
    """Return ``{ORCHESTRATORS: [...], PROJECTS: [...]}`` for the API.

    ``orchestrators`` is the raw list from
    :func:`dashboard.data.orchestrator.discover_orchestrators`.  Every project
    is named by its project label (``dashboard/project_labels.py::ProjectLabels``),
    and ``labels.roots`` are the configured roots: a project without a running
    orchestrator is still surfaced (with ``active: False``).  A running
    orchestrator's root outside them is labelled alongside them
    (``ProjectLabels.including``), so no two projects share an id.  ``running_spark`` is an
    optional ``{labels, values}`` time-series of the total running-orchestrator
    count over the last day, surfaced as ``ORCHESTRATORS_SPARK``.

    ``summary`` is NOT projected. ``discover_orchestrators`` stopped reading a
    task tree, so there is no count here to shape; ``dict(o.get('summary') or
    {})`` would put a fabricated all-zero summary on the wire, which reads as
    a measured "this orchestrator has no tasks". The real counts, each with
    the instant it was measured, ride ``TASKS_SNAPSHOT`` on
    ``/api/v2/dashboard/tasks``.

    ``last_update``, ``offline``, ``degraded`` and ``error`` have had NO
    PRODUCER since then. Discovery is a local ``ps`` scan that attempts no
    read, so in production they are always ``None``, ``False``, ``False`` and
    absent. ``timeago`` renders that ``None`` as unknown rather than as a
    fabricated instant, and a constant ``False`` is honest for a discovery
    that cannot fail. They stay projected because the PRD contract keeps
    ``last_update``, ``offline`` and ``error`` on these entries, and because a
    caller may still supply them. ``offline`` and ``degraded`` are projected
    as an unconditional PAIR, an absent key shaping to ``False`` so that no
    consumer branches on presence, and one is never collapsed into the other.
    Leaf γ2 (task 5589) kept the fields and the OrchTab status pips that read
    them, since the PRD contract keeps ``offline`` and ``error`` here. Those
    pips no longer tell the counts' health: each count surface reads it off
    its project's census Datum, whose state and reason travel with the count.
    """
    orchestrators = list(orchestrators)
    active_roots = {str(o.get('project_root') or '') for o in orchestrators}
    named = labels.including(active_roots)
    out_orchs: list[dict] = []
    for o in orchestrators:
        pids = o.get('pids') or []
        primary_pid = pids[0] if pids else None
        project_root = o.get('project_root') or ''
        orch_entry: dict = {
            'pid': primary_pid,
            'pids': list(pids),
            'label': o.get('label') or named.of(project_root),
            'project': named.of(project_root),
            'project_root': str(project_root),
            'running': bool(o.get('running')),
            'started': o.get('started') or '',
            'last_update': o.get('last_update'),
            'offline': bool(o.get('offline')),
            'degraded': bool(o.get('degraded')),
        }
        if o.get('error') is not None:
            orch_entry['error'] = o['error']
        out_orchs.append(orch_entry)

    # PROJECTS: union of active roots + known roots.  ``active`` reflects
    # whether an orchestrator is currently running for that root.
    seen: set[str] = set()
    out_projects: list[dict] = []
    for root in (*active_roots, *(str(r) for r in labels.roots)):
        if root in seen:
            continue
        seen.add(root)
        name = named.of(root)
        out_projects.append({
            'id': name,
            'name': name,
            'active': root in active_roots,
        })

    spark_block = (
        {'labels': list(running_spark.get('labels') or []),
         'values': list(running_spark.get('values') or [])}
        if running_spark else {'labels': [], 'values': []}
    )

    return {
        'ORCHESTRATORS': out_orchs,
        'PROJECTS': out_projects,
        'ORCHESTRATORS_SPARK': spark_block,
    }


# ---------------------------------------------------------------------------
# MEMORY_STATUS  (also surfaces queue stats inline)
# ---------------------------------------------------------------------------


_EMPTY_SERIES: dict[str, list] = {'labels': [], 'values': []}


def _empty_series_dict() -> dict[str, list]:
    return {'labels': [], 'values': []}


def _queue_block(
    queue: object, queue_spark: Mapping[str, list] | None, served_at: datetime,
) -> dict[str, Any]:
    """The write-queue block, identical whichever branch of the status serves it."""
    spark_q = queue_spark or _EMPTY_SERIES
    return {
        'stats': _wire_served(queue, 'MEMORY_STATUS queue.stats', served_at),
        'spark': {
            'labels': list(spark_q.get('labels') or []),
            'values': list(spark_q.get('values') or []),
        },
    }


def shape_memory(
    status: Mapping[str, Any],
    queue: Datum[dict[str, Any]],
    *,
    plan_route: Datum[dict[str, Any]],
    served_at: datetime,
    sparks: Mapping[str, Mapping[str, list]] | None = None,
    queue_spark: Mapping[str, list] | None = None,
    delta_24h: Mapping[str, Mapping[str, Any]] | None = None,
    wal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{MEMORY_STATUS: {...}, served_at}`` matching the redux UI's read sites.

    ``queue`` is the write queue as one Datum (``memory.py::write_queue_datum``)
    served under ``queue.stats``, aged to *served_at*; the queue block is the
    same whether ``get_status`` answered or not, because the two probes are
    independent. ``plan_route`` is the plan route's cap latch as one Datum
    (``memory.py::plan_route_datum``), served under ``plan_route`` on both
    branches the same way. ``sparks`` (optional) carries ``{graphiti_nodes,
    mem0_memories}`` time series; ``queue_spark`` carries the pending-queue
    series; ``delta_24h`` carries per-project ``{graphiti_nodes,
    mem0_memories}`` snapshots from ~24h ago for delta rendering.  All three
    are populated from metrics.db; absent / empty when history is sparse.

    graphiti/mem0 ``connected`` is served as ``get_status`` measured it, and
    null when unmeasured: an absent flag, or fused-memory itself unreachable.
    """
    spark_g = (sparks or {}).get('graphiti_nodes') or _EMPTY_SERIES
    spark_m = (sparks or {}).get('mem0_memories') or _EMPTY_SERIES
    delta_map = delta_24h or {}
    queue_block = _queue_block(queue, queue_spark, served_at)
    plan_route_block = _wire_served(plan_route, 'MEMORY_STATUS plan_route', served_at)

    def _project_block(pid: str, payload: Mapping[str, Any]) -> dict:
        before = delta_map.get(pid) or {}
        return {
            **dict(payload),
            'graphiti_nodes_24h_ago': before.get('graphiti_nodes'),
            'mem0_memories_24h_ago': before.get('mem0_memories'),
        }

    if status.get('offline'):
        return {'MEMORY_STATUS': {
            'graphiti': {'connected': None, 'node_count': 0, 'edge_count': 0, 'episode_count': 0,
                         'spark': _empty_series_dict()},
            'mem0': {'connected': None, 'memory_count': 0, 'spark': _empty_series_dict()},
            'queue': queue_block,
            'plan_route': plan_route_block,
            'projects': {},
            'wal': _shape_wal_status(wal),
            'offline': True,
            'error': status.get('error'),
            'uptime_seconds': None,
            'started_at': None,
        }, 'served_at': served_at.isoformat()}

    graphiti = dict(status.get('graphiti') or {})
    graphiti['connected'] = graphiti.get('connected')
    for _key in ('node_count', 'edge_count', 'episode_count'):
        graphiti.setdefault(_key, 0)
    graphiti['spark'] = {
        'labels': list(spark_g.get('labels') or []),
        'values': list(spark_g.get('values') or []),
    }
    mem0 = dict(status.get('mem0') or {})
    mem0['connected'] = mem0.get('connected')
    mem0.setdefault('memory_count', 0)
    mem0['spark'] = {
        'labels': list(spark_m.get('labels') or []),
        'values': list(spark_m.get('values') or []),
    }
    raw_projects = dict(status.get('projects') or {})
    enriched_projects = {pid: _project_block(pid, payload) for pid, payload in raw_projects.items()}

    wal_block = _shape_wal_status(wal)

    return {'MEMORY_STATUS': {
        'graphiti': graphiti,
        'mem0': mem0,
        'queue': queue_block,
        'plan_route': plan_route_block,
        'projects': enriched_projects,
        'wal': wal_block,
        'uptime_seconds': status.get('uptime_seconds'),
        'started_at': status.get('started_at'),
    }, 'served_at': served_at.isoformat()}


# Thresholds for surfacing WAL health alarms in the UI. Aligned with the
# hardening plan from docs/task-recovery-2026-05-13/: a checkpoint loop
# that hasn't ticked in over an hour is "stale"; a WAL with more than
# 5000 frames suggests checkpoint backpressure.
_WAL_STALE_SECONDS = 3600
_WAL_LOG_FRAMES_WARN = 5000


def _shape_wal_status(
    wal: Mapping[str, Any] | None, *, now: datetime | None = None,
) -> dict[str, Any]:
    """Shape the get_wal_status payload into a redux-ready block.

    Returns ``{'status': 'ok' | 'warn' | 'red' | 'offline',
              'reason': str | None, 'rows': [...]}``. The status field is
    what the UI badges off of; ``rows`` carries per-store detail for an
    expanded panel. ``offline`` indicates we couldn't reach any
    fused-memory server.

    *now* defaults to the live clock via :func:`dashboard.data.utils.resolve_now`;
    callers computing ages for multiple rows in one request should resolve it
    once and pass the concrete value through so every row's age shares the
    same reference instant.
    """
    if not wal or wal.get('offline'):
        return {
            'status': 'offline',
            'reason': (wal or {}).get('error') or 'No data',
            'rows': [],
        }

    rows: list[dict[str, Any]] = []
    worst_status: str = 'ok'
    worst_reason: str | None = None
    now = resolve_now(now)

    for server_url, stores in (wal.get('stores') or {}).items():
        if not isinstance(stores, Mapping):
            continue
        for store_name, payload in stores.items():
            if not isinstance(payload, Mapping):
                continue
            ts_raw = payload.get('ts')
            if ts_raw is None:
                ts_dt, ts_ok = None, True  # missing ts is benign
            else:
                ts_dt, ts_ok = parse_timestamp_or_warn(
                    ts_raw,
                    context=f'wal_status {server_url}/{store_name}',
                )
            age_s = (now - ts_dt).total_seconds() if ts_dt is not None and ts_ok else None
            busy = int(payload.get('busy') or 0)
            log_frames = int(payload.get('log') or 0)

            row_status = 'ok'
            row_reason: str | None = None
            if busy < 0:
                row_status = 'red'
                row_reason = str(payload.get('detail') or 'error')
            elif busy > 0:
                row_status = 'red'
                row_reason = f'busy={busy}'
            elif not ts_ok:
                row_status = 'red'
                row_reason = 'corrupt ts'
            elif age_s is not None and age_s > _WAL_STALE_SECONDS:
                row_status = 'red'
                row_reason = f'stale ({int(age_s)}s)'
            elif log_frames > _WAL_LOG_FRAMES_WARN:
                row_status = 'warn'
                row_reason = f'log={log_frames} frames'

            rows.append({
                'server': server_url,
                'store': store_name,
                'ts': ts_raw,
                'age_seconds': int(age_s) if age_s is not None else None,
                'busy': busy,
                'log': log_frames,
                'checkpointed': int(payload.get('checkpointed') or 0),
                'detail': payload.get('detail'),
                'status': row_status,
                'reason': row_reason,
            })

            # Escalate the panel-level status to the worst row.
            order = {'ok': 0, 'warn': 1, 'red': 2, 'offline': 3}
            if order[row_status] > order[worst_status]:
                worst_status = row_status
                worst_reason = f'{store_name}: {row_reason}'

    return {
        'status': worst_status,
        'reason': worst_reason,
        'rows': rows,
    }


# ---------------------------------------------------------------------------
# MEMORY_OPS
# ---------------------------------------------------------------------------


_MEMORY_OPS_SERIES_KEYS = ('labels', 'reads', 'writes', 'other', 'total', 'by_operation')


def _memory_ops_series(ops: MemoryOps | None) -> dict[str, list]:
    """The block's chart series; every one empty for an unmeasured window."""
    if ops is None:
        return {key: [] for key in _MEMORY_OPS_SERIES_KEYS}
    return {
        'labels': list(ops.labels),
        'reads': list(ops.reads),
        'writes': list(ops.writes),
        'other': list(ops.other),
        'total': [r + w + o for r, w, o in zip(ops.reads, ops.writes, ops.other, strict=True)],
        'by_operation': [{'label': label, 'value': count} for label, count in ops.by_operation],
    }


def shape_memory_graphs(ops: Datum[MemoryOps], *, served_at: datetime) -> dict[str, Any]:
    """Return ``{MEMORY_OPS, served_at}``: one window's operations, both views.

    The hourly ``total`` series and the two readings, the window ``totals``
    and the ``newest_hour_total``, are derived here and nowhere else, so the
    client never re-counts: the reads/writes/other caption, the donut's centre
    and the ops/min tile read the same served numbers, and ``totals.total``
    equals the ``by_operation`` sum by MemoryOps' invariant. Both readings
    carry *ops*'s provenance. An unmeasured window serves them ``unknown``
    with every series empty, so no chart draws a flat zero line over a hole.
    """
    series = _memory_ops_series(ops.value)
    if ops.value is None:
        totals = newest_hour_total = None
    else:
        reads, writes, other = sum(series['reads']), sum(series['writes']), sum(series['other'])
        totals = {'reads': reads, 'writes': writes, 'other': other, 'total': reads + writes + other}
        newest_hour_total = series['total'][-1]

    return {
        'MEMORY_OPS': {
            **series,
            'totals': _wire_served(replace(ops, value=totals), 'MEMORY_OPS totals', served_at),
            'newest_hour_total': _wire_served(
                replace(ops, value=newest_hour_total), 'MEMORY_OPS newest_hour_total', served_at,
            ),
        },
        'served_at': served_at.isoformat(),
    }


# ---------------------------------------------------------------------------
# RECON_STATE + AGENTS
# ---------------------------------------------------------------------------


def shape_recon(
    *,
    buffer_stats: Mapping[str, Any],
    burst_state: Iterable[Mapping[str, Any]],
    watermarks: Iterable[Mapping[str, Any]],
    verdict: Mapping[str, Any] | None,
    runs: Iterable[Mapping[str, Any]],
    sparks: Mapping[str, Mapping[str, list]] | None = None,
) -> dict[str, Any]:
    """Return ``{RECON_STATE: {...}, AGENTS: [...]}``.

    ``watermarks`` is converted from a list-of-dicts to a project-keyed dict.
    ``runs`` and ``burst_state`` are passed through as lists.  ``burst_state``
    is :func:`reconciliation.partition_burst_state`'s ACTIVE partition, and
    ``agent_activity`` partitions it again by the stamp each row carries, so
    its counts sum to the burst list's length.  A row without a stamp raises:
    a route that skipped the partition is a wiring bug, not zero agents.
    ``AGENTS`` is the distinct sorted set of ``agent_id`` values from
    ``burst_state``.
    """
    burst_list = list(burst_state)
    activity_counts = Counter(AgentActivity(row['activity']) for row in burst_list)
    wm_map: dict[str, dict] = {}
    for wm in watermarks:
        pid = wm.get('project_id')
        if not pid:
            continue
        wm_map[pid] = {k: v for k, v in wm.items() if k != 'project_id'}

    runs_list = [dict(r) for r in runs]
    agents = sorted({b['agent_id'] for b in burst_list if b.get('agent_id')})

    sparks = sparks or {}
    buffered_spark = sparks.get('buffered_count') or _EMPTY_SERIES
    agents_spark = sparks.get('active_agents') or _EMPTY_SERIES

    buffer_block = {**dict(buffer_stats), 'spark': {
        'labels': list(buffered_spark.get('labels') or []),
        'values': list(buffered_spark.get('values') or []),
    }}

    return {
        'RECON_STATE': {
            'buffer': buffer_block,
            'burst_state': [dict(b) for b in burst_list],
            'agent_activity': {
                activity.value: activity_counts[activity] for activity in AgentActivity
            },
            'watermarks': wm_map,
            'verdict': dict(verdict) if verdict else None,
            'runs': runs_list,
            'agents_spark': {
                'labels': list(agents_spark.get('labels') or []),
                'values': list(agents_spark.get('values') or []),
            },
        },
        'AGENTS': agents,
    }


# ---------------------------------------------------------------------------
# MERGE_QUEUE
# ---------------------------------------------------------------------------


def _wire_served(
    candidate: object,
    field: str,
    served_at: datetime,
    *,
    project: Callable[[Any], object] | None = None,
) -> dict[str, object]:
    """*candidate* as served at *served_at*: aged, validated and rendered to the wire.

    A route fills every Datum field of its payload, so a *field* holding
    anything but a Datum is a wiring bug and raises ``DATUM_REQUIRED``, as
    does a Datum that breaks its contract at *served_at*. *project*, when
    given, reshapes a known value for the wire (:func:`map_datum`).
    """
    if not isinstance(candidate, Datum):
        raise DatumContractError(
            DatumInvariant.DATUM_REQUIRED, f'{field} must be a Datum, got {candidate!r}',
        )
    if project is not None:
        candidate = map_datum(candidate, project)
    aged = aged_at(candidate, served_at)
    validate_datum(aged, served_at)
    return aged.to_wire()


def _wire_views(
    views: Mapping[EscalationView, object] | None, field: str, served_at: datetime,
) -> dict[str, dict[str, object]]:
    """Every escalation view of *views*, wired; a missing one is a wiring bug."""
    held = views or {}
    return {
        view.value: _wire_served(held.get(view), f'{field}.views.{view.value}', served_at)
        for view in EscalationView
    }


def _shape_outcomes(chart: ChartData) -> dict[str, Any]:
    """An outcome chart's ``{labels, values}`` plus a parallel ``colors`` list.

    The colors come from :func:`~dashboard.data.outcome_colors.assign_outcome_colors`.
    """
    return {**chart, 'colors': assign_outcome_colors(chart['labels'])}


def _shape_attempts(attempts: MergeAttempts) -> dict[str, Any]:
    """One window's attempts as the donut's colored chart and the latency block."""
    return {'outcomes': _shape_outcomes(attempts.outcome_chart()), 'latency': attempts.latency()}


def _shape_depth(series: ChartData) -> dict[str, Any]:
    """Serve a depth series as ``{labels, values}``, leading zero buckets trimmed."""
    trimmed = trim_leading_zero_buckets(series)
    return {'labels': list(trimmed['labels']), 'values': list(trimmed['values'])}


def _shape_landing_rate(series: LandingRateSeries) -> dict[str, Any]:
    """Serve a landing rate as ``{labels, values, trailing_minutes, window_mean_per_day}``.

    Leading zero points are trimmed; the window mean is the one the series
    counted over its whole window, served as it is.
    """
    trimmed = trim_leading_zero_buckets(series)
    return {
        'labels': list(trimmed['labels']),
        'values': list(trimmed['values']),
        'trailing_minutes': series['trailing_minutes'],
        'window_mean_per_day': series['window_mean_per_day'],
    }


def shape_merge_queue(
    per_project: Mapping[str, Mapping[str, Any]],
    *,
    labels: ProjectLabels,
    served_at: datetime,
    active_sparks: Mapping[str, Mapping[str, list]] | None = None,
    halt_status: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return ``{MERGE_QUEUE: {project_label: {...}}, served_at}``.

    The aggregator already returns one entry per project; we relabel the keys
    from absolute project_root paths to each root's project label
    (``dashboard/project_labels.py::ProjectLabels``) so the React side can
    match against ``PROJECTS[].name``.  Per project: ``depth`` (renamed from
    ``depth_timeseries``, its value shaped by :func:`_shape_depth`),
    ``attempts`` (one value ``{outcomes, latency}``, whose latency's
    ``with_duration`` and ``without_duration`` sum to the outcomes total),
    ``recent``, ``recent_total`` (how many merges the window holds;
    ``recent`` is capped), ``speculative``, ``active`` (the live probe's
    entries), ``in_queue``, ``live_probe_configured`` (false keeps the
    project out of the client's multi-project in-queue totals),
    ``runs_db_present`` (false keeps the project out of the client's runs.db
    totals), ``active_spark``, ``halt``, ``train_events``,
    ``train_throughput``, ``landing_rate`` (landings per day, its value
    shaped by :func:`_shape_landing_rate`). ``depth``, ``attempts``,
    ``in_queue``, ``speculative``, ``recent_total``, ``train_throughput``,
    ``landing_rate``, ``live_probe_configured`` and ``runs_db_present`` are
    required: the route resolves them for every project.

    ``depth``, ``attempts``, ``in_queue``, ``speculative``, ``recent_total``,
    ``train_throughput``, ``landing_rate`` and every ``recent``/``active``
    row's ``title`` are Datums the route resolved, each aged to *served_at*, validated against it
    and rendered to the wire. A field that is not a Datum, or a Datum that
    breaks its contract there, is a wiring or shaper bug, and the
    :class:`~dashboard.data.datum.DatumContractError` propagates.

    ``active_sparks`` (optional) is ``in_queue``'s sampled history, keyed by
    absolute project_root path, surfaced as ``active_spark`` per label.

    ``halt_status`` (optional) is keyed by project label and carries
    ``{wired, halted, owner_esc_id, offline}`` per orchestrator. Missing
    projects fall back to ``{offline: True}`` so the UI can render an Offline
    pill on every panel.
    """
    def _served(
        candidate: object, field: str, *, project: Callable[[Any], object] | None = None,
    ) -> dict[str, object]:
        return _wire_served(candidate, f'MERGE_QUEUE {field}', served_at, project=project)

    def _titled(rows: Iterable[Mapping[str, Any]] | None, table: str) -> list[dict[str, Any]]:
        return [
            {**row, 'title': _served(row.get('title'), f'{table} row title')}
            for row in rows or ()
        ]

    sparks = active_sparks or {}
    halts = halt_status or {}
    out: dict[str, dict] = {}
    for pid, data in per_project.items():
        spark = sparks.get(pid) or _EMPTY_SERIES
        label = labels.of(pid)
        out[label] = {
            'depth': _served(data.get('depth_timeseries'), f'{label}.depth', project=_shape_depth),
            'attempts': _served(data.get('attempts'), f'{label}.attempts', project=_shape_attempts),
            'recent': _titled(data.get('recent'), f'{label}.recent'),
            'recent_total': _served(data.get('recent_total'), f'{label}.recent_total'),
            'speculative': _served(data.get('speculative'), f'{label}.speculative'),
            'active': _titled(data.get('active'), f'{label}.active'),
            'in_queue': _served(data.get('in_queue'), f'{label}.in_queue'),
            'live_probe_configured': bool(data['live_probe_configured']),
            'runs_db_present': bool(data['runs_db_present']),
            'active_spark': {
                'labels': list(spark.get('labels') or []),
                'values': list(spark.get('values') or []),
            },
            'halt': dict(halts.get(label) or {'offline': True}),
            'train_events': [dict(e) for e in (data.get('train_events') or [])],
            'train_throughput': _served(
                data.get('train_throughput'), f'{label}.train_throughput', project=dict,
            ),
            'landing_rate': _served(
                data.get('landing_rate'), f'{label}.landing_rate', project=_shape_landing_rate,
            ),
            # ι=1894: live retries-per-landing + drift-at-detection metrics
            'metrics': dict(data.get('live_metrics') or {}),
        }
    return {'MERGE_QUEUE': out, 'served_at': served_at.isoformat()}


# ---------------------------------------------------------------------------
# COSTS
# ---------------------------------------------------------------------------


def _sum_models(models: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Reduce ``[{model, total}, ...]`` to ``{model: total}``."""
    acc: dict[str, float] = {}
    for m in models:
        name = m.get('model') or 'unknown'
        acc[name] = acc.get(name, 0.0) + float(m.get('total') or 0.0)
    return acc


def _shape_model_role_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Round one aggregate_model_role_rollup() row for the wire.

    ``cost_per_done`` stays ``None`` (not 0.0) when the cell has zero done
    tasks — distinguishes "no completed tasks yet" from "$0 per done" (same
    contract as the digest-side ``ModelRoleRow``).
    """
    cost_per_done = row.get('cost_per_done')
    return {
        'model': row.get('model'),
        'role': row.get('role'),
        'invocation_count': int(row.get('invocation_count') or 0),
        'done_count': int(row.get('done_count') or 0),
        'blocked_count': int(row.get('blocked_count') or 0),
        'done_rate': round(float(row.get('done_rate') or 0.0), 4),
        'blocked_rate': round(float(row.get('blocked_rate') or 0.0), 4),
        'capped_count': int(row.get('capped_count') or 0),
        'cap_hit_rate': round(float(row.get('cap_hit_rate') or 0.0), 4),
        'total_cost_usd': round(float(row.get('total_cost_usd') or 0.0), 4),
        'cost_per_done': round(float(cost_per_done), 4) if cost_per_done is not None else None,
    }


def shape_costs(
    *,
    summary: Mapping[str, Mapping[str, Any]],
    by_project: Mapping[str, Iterable[Mapping[str, Any]]],
    by_account: Mapping[str, Mapping[str, Any]],
    by_role: Mapping[str, Mapping[str, Mapping[str, float]]],
    trend: Mapping[str, Iterable[Mapping[str, Any]]],
    events: Iterable[Mapping[str, Any]],
    by_model_role: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reduce per-project aggregator output to the flat ``COSTS`` shape.

    The mock data in ``data.js`` flattens summaries to a single org-wide row
    plus per-project / per-account / per-role lists.  We do the same:
    ``summary`` and ``trend`` sum across projects; ``by_project``,
    ``by_account``, and ``by_role`` become sorted lists ready for chart
    rendering.

    ``by_model_role`` is the (already cross-DB-merged)
    ``aggregate_model_role_rollup()`` output — ``{'rows': [...],
    'turn_cap_saturation': {...}}`` — threaded through mostly as-is (values
    rounded for the wire) since the merge already happened upstream. ``None``
    (the default — no per-project DBs, or the caller predates task 2534)
    renders as the empty-but-well-formed ``{'rows': [], 'turn_cap_saturation':
    {}}`` block.
    """
    # ── summary ──
    total = sum(float(p.get('total_spend') or 0.0) for p in summary.values())
    runs = sum(int(p.get('task_count') or 0) for p in summary.values())
    by_project_list: list[dict] = []
    for pid, models in by_project.items():
        models_list = list(models)
        sums = _sum_models(models_list)
        by_project_list.append({
            'project': basename_label(pid),
            'total': round(sum(sums.values()), 4),
            **{k: round(v, 4) for k, v in sums.items()},
        })
    by_project_list.sort(key=lambda r: r['total'], reverse=True)

    # ── by_account ──
    grand_account_total = sum(float(v.get('spend') or 0.0) for v in by_account.values()) or 1.0
    by_account_list = [
        {
            'account': acct,
            'total': round(float(info.get('spend') or 0.0), 4),
            'status': info.get('status') or 'active',
            'resets_at': info.get('resets_at'),
            'share': round(float(info.get('spend') or 0.0) / grand_account_total * 100, 1),
        }
        for acct, info in by_account.items()
    ]
    by_account_list.sort(key=lambda r: r['total'], reverse=True)

    # ── by_role ── (sum across projects + models)
    role_totals: dict[str, float] = {}
    for project_roles in by_role.values():
        for role, models in project_roles.items():
            role_totals[role] = role_totals.get(role, 0.0) + sum(
                float(v) for v in (models or {}).values()
            )
    grand_role_total = sum(role_totals.values()) or 1.0
    by_role_list = [
        {
            'role': role,
            'total': round(t, 4),
            'share': round(t / grand_role_total * 100, 1),
        }
        for role, t in role_totals.items()
    ]
    by_role_list.sort(key=lambda r: r['total'], reverse=True)

    # ── trend ── (sum per day across projects, preserve chronological order)
    day_totals: dict[str, float] = {}
    for series in trend.values():
        for entry in series:
            day = entry.get('day')
            if not day:
                continue
            day_totals[day] = day_totals.get(day, 0.0) + float(entry.get('total') or 0.0)
    sorted_days = sorted(day_totals)
    trend_values = [round(day_totals[d], 4) for d in sorted_days]
    trend_block = {
        'labels': sorted_days,
        'values': trend_values,
    }
    # Day-over-day delta from the tail of the trend.  Returns None when there
    # isn't enough history to compute it (consumers render '—').
    if len(trend_values) >= 2 and trend_values[-2] > 0:
        delta_pct = round(
            (trend_values[-1] - trend_values[-2]) / trend_values[-2] * 100, 1,
        )
    else:
        delta_pct = None

    # ── events ── (already a flat list, normalise field names)
    events_list = [
        {
            'ts': ev.get('created_at') or '',
            'account': ev.get('account_name') or '',
            'event': ev.get('event_type') or '',
            'detail': ev.get('details') or '',
            'project': ev.get('project_id'),
        }
        for ev in events
    ]

    # Global tokens: component-wise sum across projects.  Returns None when no
    # project reports tokens (UI renders '—' rather than a misleading 0).
    global_tokens: dict[str, int] = {
        'input': 0, 'output': 0, 'cache_read': 0, 'cache_create': 0, 'total': 0,
    }
    saw_tokens = False
    for p in summary.values():
        t = p.get('tokens') if isinstance(p, Mapping) else None
        if not isinstance(t, Mapping):
            continue
        saw_tokens = True
        for key in global_tokens:
            global_tokens[key] += int(t.get(key) or 0)
    tokens_block = global_tokens if saw_tokens else None

    # Global p95: concatenate per-project run_costs and recompute, so
    # cross-project distribution drives the org-wide percentile rather than
    # averaging per-project p95s.
    all_run_costs: list[float] = []
    for p in summary.values():
        rc = p.get('run_costs') if isinstance(p, Mapping) else None
        if isinstance(rc, list):
            all_run_costs.extend(float(c) for c in rc if c is not None)
    if all_run_costs:
        all_run_costs.sort()
        p95_run_cost = round(percentile(all_run_costs, 95), 4)
    else:
        p95_run_cost = None

    # Hint surfaces the cause of a missing delta so the UI's '—' is
    # interpretable.  Empty when delta_pct is computable.
    delta_hint = (
        'need ≥2 days for delta'
        if delta_pct is None and len(trend_values) <= 1 and trend_values
        else None
    )

    summary_block = {
        'total': round(total, 4),
        'runs': runs,
        'today': trend_values[-1] if trend_values else 0.0,
        'tokens': tokens_block,
        'p95_run_cost': p95_run_cost,
        'delta_pct': delta_pct,
        'delta_hint': delta_hint,
    }

    # ── by_model_role ── (already merged across DBs upstream; round for the wire)
    rollup = by_model_role or {}
    by_model_role_block = {
        'rows': [_shape_model_role_row(row) for row in (rollup.get('rows') or [])],
        'turn_cap_saturation': {
            role: (round(float(value), 4) if value is not None else None)
            for role, value in (rollup.get('turn_cap_saturation') or {}).items()
        },
    }

    return {'COSTS': {
        'summary': summary_block,
        'by_project': by_project_list,
        'by_account': by_account_list,
        'by_role': by_role_list,
        'trend': trend_block,
        'events': events_list,
        'by_model_role': by_model_role_block,
    }}


# ---------------------------------------------------------------------------
# ESCALATIONS
# ---------------------------------------------------------------------------

_ESCALATION_CARD_FIELDS: tuple[str, ...] = ('id', 'title', 'status')
"""What ``tab_escalations.jsx::EscalationSidebar`` reads of a card; it reads the prose on demand from ``api/task_prose.py``."""


def _wire_card(card: object, field: str, served_at: datetime) -> dict[str, object]:
    """*card*, a ``tasks._shape_task`` row's Datum, wired at *served_at* as :data:`_ESCALATION_CARD_FIELDS`.

    A known card lacking one of those fields is a wiring bug and raises
    ``VALUE_CONTRACT``, naming *field* and the missing keys.
    """
    def project(row: Mapping[str, Any]) -> dict[str, Any]:
        missing = [key for key in _ESCALATION_CARD_FIELDS if key not in row]
        if missing:
            raise DatumContractError(
                DatumInvariant.VALUE_CONTRACT,
                f'{field} lacks card field(s) {missing}; it holds {sorted(row)}',
            )
        return {key: row[key] for key in _ESCALATION_CARD_FIELDS}

    return _wire_served(card, field, served_at, project=project)


def shape_escalations(
    queues: Mapping[str, Any],
    cards: Mapping[tuple[str, Any], Datum[dict]],
    *,
    served_at: datetime,
) -> dict[str, Any]:
    """``{ESCALATIONS: {subsections, summary, views}, served_at}`` from ``build_escalation_queues``.

    Each row keeps its escalation fields and ``project``, and gains ``task``:
    its card from *cards* (keyed by ``(subsection id, escalation id)``),
    projected to :data:`_ESCALATION_CARD_FIELDS` and wired at *served_at*.
    Each subsection, and the top level, carries ``views``,
    every :class:`~dashboard.data.escalation_corpus.EscalationView` wired the
    same way. A row with no card or a missing view is a wiring bug and raises
    ``DATUM_REQUIRED``; a card lacking a card field raises ``VALUE_CONTRACT``.

    ``skipped`` (the queue's unreadable files) and ``summary.skipped_count``
    sit beside the counts they qualify (INV-2), copied so the payload never
    aliases the builder's lists.
    """
    out_subsections: list[dict[str, Any]] = []
    for sub in queues.get('subsections') or []:
        sub_id = sub.get('id') or ''
        label = sub.get('label')
        rows = [
            {
                **{k: v for k, v in esc.items() if k != 'project_root'},
                'task': _wire_card(
                    cards.get((sub_id, esc.get('id'))),
                    f"ESCALATIONS {label} {esc.get('id')} task", served_at,
                ),
            }
            for esc in sub.get('escalations') or []
        ]
        out_subsections.append({
            'id': sub_id,
            'label': label,
            'kind': sub.get('kind'),
            'summary': dict(sub.get('summary') or {}),
            'skipped': [dict(e) for e in sub.get('skipped') or []],
            'escalations': rows,
            'views': _wire_views(sub.get('views'), f'ESCALATIONS {label}', served_at),
        })
    return {
        'ESCALATIONS': {
            'subsections': out_subsections,
            'summary': dict(queues.get('summary') or {}),
            'views': _wire_views(queues.get('views'), 'ESCALATIONS', served_at),
        },
        'served_at': served_at.isoformat(),
    }


def shape_escalation_analytics(
    payload: Mapping[str, Any], *, served_at: datetime,
) -> dict[str, Any]:
    """``{ESCALATION_ANALYTICS: payload, served_at}`` with every view wired at *served_at*."""
    per_project = [
        {
            **entry,
            'views': _wire_views(
                entry.get('views'), f"ESCALATION_ANALYTICS {entry.get('project')}", served_at,
            ),
        }
        for entry in payload.get('per_project') or []
    ]
    return {
        'ESCALATION_ANALYTICS': {
            **payload,
            'per_project': per_project,
            'views': _wire_views(payload.get('views'), 'ESCALATION_ANALYTICS', served_at),
        },
        'served_at': served_at.isoformat(),
    }


# ---------------------------------------------------------------------------
# PERFORMANCE
# ---------------------------------------------------------------------------


def shape_performance(
    *,
    listing: PerformanceListing,
    history: Mapping[str, PerformanceHistory] | None = None,
    served_at: datetime,
) -> dict[str, Any]:
    """Each project's cards Datum beside its hour-bucketed histories, as served at *served_at*.

    Output: ``{PERFORMANCE: {project_basename: {cards, history_labels,
    time_centiles_history: {p50, p95}, one_pass_history: {values},
    escalation_history: {values}}}, PERFORMANCE_LISTING, served_at}``, where
    every history series aligns to the one ``history_labels`` axis
    (:meth:`dashboard.data.performance.PerformanceHistory.to_wire`) and
    ``cards`` is the project's wire Datum from
    :func:`dashboard.data.performance.aggregate_performance_cards` and
    ``served_at`` is the instant every Datum was validated against — the one
    the client ages each ``as_of`` from.

    ``listing.cards`` decides which projects appear: exactly those with a
    cards Datum, measured or UNKNOWN. ``PERFORMANCE_LISTING`` is
    ``listing.listed``, aged, validated and wired: the authority on whether an
    empty ``PERFORMANCE`` means no project completed anything or no runs.db
    could be read. ``history`` (optional) is
    :func:`dashboard.data.performance.aggregate_performance_history`'s
    output; a project absent from it gets empty history blocks. A Datum that
    breaks its contract at *served_at* is a shaper bug, and the
    :class:`~dashboard.data.datum.DatumContractError` propagates.
    """
    history = history or {}
    out: dict[str, dict] = {}
    for pid, datum in listing.cards.items():
        validate_datum(datum, served_at)
        out[basename_label(pid)] = {
            'cards': datum.to_wire(),
            **history.get(pid, EMPTY_HISTORY).to_wire(),
        }
    return {
        'PERFORMANCE': out,
        'PERFORMANCE_LISTING': _wire_served(listing.listed, 'PERFORMANCE_LISTING', served_at),
        'served_at': served_at.isoformat(),
    }


# ---------------------------------------------------------------------------
# BURNDOWN + BURNDOWN_BY_PROJECT
# ---------------------------------------------------------------------------


# The wire carries the nine census members only.  The rows' in-progress split
# and ``concurrency_cap`` are read server-side, from the raw series, for the
# parity verdict alone (``data/burndown.py::compute_parity_alarm``).
_BURNDOWN_KEYS = tuple(census.SERIES_KEYS.values())

# Read for a per-project block's newest counts only (task 8419). Never summed:
# _carry_last_sum turns a None into a hole, so an aggregate held would read
# "no holder minted" fleet-wide whenever one project lacks a holder. Never sent
# as a series: no client reads one, and per-row values would cost the 90-day
# payload about 160 KB (dashboard/src/dashboard/payload_budgets.json).
_PROJECT_LATEST_ONLY_KEYS = ('held',)


_COMPLETION_FIELDS = ('completed', 'velocity', 'window_days')

_NO_SAMPLE_REASON = 'no measured burndown sample in this window'

_NO_FORECAST_REASON = 'no forecast: needs 7 distinct days of co-length measured history'


@dataclass(frozen=True, slots=True)
class _Provenance:
    """When a burndown block's newest point was measured, and how far it is trusted."""

    as_of: datetime | None
    state: DatumState
    reason: str | None


_NOTHING_MEASURED = _Provenance(None, DatumState.UNKNOWN, _NO_SAMPLE_REASON)

_NO_FORECAST = _Provenance(None, DatumState.UNKNOWN, _NO_FORECAST_REASON)


def shape_burndown(
    series_by_project: Mapping[str, Mapping[str, Any]],
    *,
    labels: ProjectLabels,
    served_at: datetime | None = None,
) -> dict[str, Any]:
    """Build ``{BURNDOWN, BURNDOWN_BY_PROJECT}`` from per-project series.

    ``BURNDOWN_BY_PROJECT`` is keyed by project label
    (``dashboard/project_labels.py::ProjectLabels``); a series for a root
    outside *labels* is labelled alongside them (``ProjectLabels.including``),
    so no series overwrites another.  Both blocks carry
    one series per census member, two served Datums — ``latest`` and
    ``forecast`` — and a parity block.  Per-project blocks also carry
    ``completed_per_day``, and the nullable follow-up ``held`` count as
    ``latest.value.counts.held`` alone, where null means no holder minted.

    Provenance.  ``latest.value`` is ``{counts, completed, velocity,
    window_days}``: ``counts`` holds every series key's value at the block's
    newest point, so the aggregate tile's number IS its spark's endpoint.
    ``forecast.value`` is ``{forecast_low, forecast_high}``.  Both are judged
    at *served_at* (the live clock when omitted) against
    ``burndown.py::SAMPLE_FRESHNESS_BOUND_SECONDS``.  A project measured at
    the newest sample within the bound is FRESH; one carried to it is STALE
    as of its own last sample; one with nothing measured in the window is
    UNKNOWN.  The aggregate is as of its OLDEST contribution, STALE when any
    project is carried or the newest sample is past the bound, and a
    LOWER_BOUND when a listed project has nothing measured —
    ``static/redux/datum.js::lowerBoundCombinedDatum``'s rules, applied where the
    aggregate is built.  A forecast absent for want of 7 days of history is
    UNKNOWN.  Every reason is built from the data alone, so shaping one
    series at two instants past the bound gives one payload.

    Consumer contract — the two label rows are NOT interchangeable:

    * ``BURNDOWN['labels']`` is the sorted UNION of every project's snapshot
      timestamps.  At each union label every project contributes its last
      measured row at or before it, carried whole, and the aggregate is their
      sum (:func:`_carry_last_sum`).  A project contributes from its first
      measured row in the window on; a value missing or None in a
      contributing row is a hole, and a hole anywhere is a hole (None) in the
      total, never a 0.  Each aggregate series is always ``len(labels)``.
    * Each ``BURNDOWN_BY_PROJECT[p]`` block carries that project's OWN
      measured rows, generally SHORTER than the union row.  It sends that
      row as ``label_spans`` — half-open ``[start, stop)`` index ranges into
      ``BURNDOWN['labels']``, in the row's own order — rather than repeating
      the timestamps.  The client recovers the row with
      ``static/redux/burndown_bands.js::projectBurndownBlock``, Python with
      ``data/label_spans.py::labels_from_spans``.  Its series are copied
      verbatim, so they are co-length with that row exactly as far as the
      caller made them so — :func:`~dashboard.data.burndown.get_burndown_series`
      appends one value per key per snapshot row, which is what establishes
      the invariant; this function preserves it but does not enforce it (a
      ragged input is passed through unnormalized, with ``completed`` /
      ``velocity`` zeroed by the length guard in ``compute_window_completion``).

    So a consumer must pair per-project values with the project's OWN decoded
    row, never with the union.  Pairing them with ``BURNDOWN['labels']`` both
    overruns the values and index-shifts them onto the wrong timestamps — the
    defect fixed at the per-project status-mix chart in
    ``static/redux/tabs.jsx``.

    Per-project rows are deliberately not densified onto the union row: a
    0-fill would assert a measurement that was never taken, and a carried or
    null fill would first require every downstream consumer
    (``deriveVelocitySeries``, the summary-table last-value reads,
    ``compute_window_completion``) to tell a carried value from a measured one.

    Forecast, completion and parity are folds over the per-project MEASURED
    series (:func:`~dashboard.data.burndown.aggregate_forecast_confidence`,
    :func:`~dashboard.data.burndown.aggregate_window_completion`,
    :func:`_aggregate_parity`), never readings of the carried aggregate: a
    carried copy is not evaluated a second time, and a gap row never reaches
    this function at all (``burndown.py::_measured_rows``).  Parity reads each
    project's raw series.

    The aggregate parity block is an **OR over per-project alarms**, never a
    comparison of summed in-progress against summed caps.  Summing hides a
    real breach behind an idle project's headroom (33-against-24 beside
    3-against-100 reads as 35-against-124) and invents a fake one when a
    capless project inflates the numerator against a partial denominator.
    ``parity_peak`` / ``parity_cap`` travel as a matched pair from the
    worst-margin breaching project — a peak from one project beside a cap from
    another explains nothing — and are ``None`` when nothing breaches.
    ``parity_projects`` names the breaching projects so an operator reading the
    aggregate banner is not left hunting for which one.
    """
    served_at = resolve_now(served_at)
    named = labels.including(series_by_project)
    raw = {named.of(pid): series for pid, series in series_by_project.items()}
    completions = {pid: compute_window_completion(series) for pid, series in raw.items()}
    provenance, aggregate_provenance = _burndown_provenance(
        {pid: _newest_label(series) for pid, series in raw.items()}, served_at,
    )

    union_labels = sorted({label for series in raw.values() for label in series.get('labels') or []})
    by_project = {
        pid: _project_block(
            raw[pid], completions[pid], provenance[pid], served_at, union_labels,
        )
        for pid in raw
    }

    aggregate: dict[str, Any] = {
        'labels': union_labels,
        **_carry_last_sum(raw.values(), union_labels),
    }
    latest = {
        'counts': _counts_at_newest(union_labels, {key: aggregate[key] for key in _BURNDOWN_KEYS}),
        **aggregate_window_completion(completions, union_labels),
    }
    aggregate['latest'] = _served_datum(latest, aggregate_provenance, served_at)
    aggregate['forecast'] = _forecast_datum(
        aggregate_forecast_confidence(raw.values()), aggregate_provenance, served_at,
    )
    aggregate.update(_aggregate_parity(by_project))

    return {'BURNDOWN': aggregate, 'BURNDOWN_BY_PROJECT': by_project}


def _project_block(
    series: Mapping[str, Any],
    completion: Mapping[str, Any],
    provenance: _Provenance,
    served_at: datetime,
    union_labels: Sequence[str],
) -> dict[str, Any]:
    """One project's own measured rows, its two served Datums and its parity verdict.

    The rows' labels go out as spans over *union_labels*; everything else is
    read from the project's own row.
    """
    labels = list(series.get('labels') or [])
    columns = {key: list(series.get(key) or []) for key in _BURNDOWN_KEYS}
    latest_only = {key: list(series.get(key) or []) for key in _PROJECT_LATEST_ONLY_KEYS}
    latest = {
        'counts': _counts_at_newest(labels, {**columns, **latest_only}),
        **{field: completion[field] for field in _COMPLETION_FIELDS},
    }
    return {
        'label_spans': label_spans(labels, union_labels),
        **columns,
        'completed_per_day': completion['completed_per_day'],
        'latest': _served_datum(latest, provenance, served_at),
        'forecast': _forecast_datum(compute_forecast_confidence(series), provenance, served_at),
        **compute_parity_alarm(series),
    }


def _newest_label(series: Mapping[str, Any]) -> str | None:
    labels = series.get('labels') or []
    return max(labels) if labels else None


def _counts_at_newest(labels: list[Any], columns: Mapping[str, list[Any]]) -> dict[str, Any]:
    """Each column's value on the newest-labelled row; None where the row has none."""
    if not labels:
        return dict.fromkeys(columns)
    row = max(range(len(labels)), key=labels.__getitem__)
    return {key: values[row] if row < len(values) else None for key, values in columns.items()}


def _measured(as_of: datetime, reason: str | None) -> _Provenance:
    """FRESH with no reason to doubt the sample, STALE with one."""
    return _Provenance(as_of, DatumState.FRESH if reason is None else DatumState.STALE, reason)


def _burndown_provenance(
    newest_by_project: Mapping[str, str | None], served_at: datetime,
) -> tuple[dict[str, _Provenance], _Provenance]:
    """Each project's provenance, and the aggregate's, from each project's newest label."""
    per_project = dict.fromkeys(newest_by_project, _NOTHING_MEASURED)
    measured = {pid: label for pid, label in newest_by_project.items() if label is not None}
    if not measured:
        return per_project, _NOTHING_MEASURED
    newest = max(measured.values())
    parsed = {label: _label_instant(label) for label in {newest, *measured.values()}}
    unparseable = sorted(repr(label) for label, at in parsed.items() if at is None)
    if unparseable:
        broken = _Provenance(
            None, DatumState.UNKNOWN,
            f'unparseable burndown sample label(s): {", ".join(unparseable)}',
        )
        return {**per_project, **dict.fromkeys(measured, broken)}, broken
    instants = {label: at for label, at in parsed.items() if at is not None}

    age_reason = _sample_age_reason(newest, instants[newest], served_at)
    carried = {
        pid: _carried_reason(label, newest, instants)
        for pid, label in measured.items() if label != newest
    }
    per_project.update({
        pid: _measured(instants[label], carried.get(pid) or age_reason)
        for pid, label in measured.items()
    })
    oldest = min(instants[label] for label in measured.values())
    unmeasured = [pid for pid in newest_by_project if pid not in measured]
    return per_project, _aggregate_provenance(oldest, carried, unmeasured, age_reason)


def _aggregate_provenance(
    as_of: datetime, carried: Mapping[str, str], unmeasured: list[str], age_reason: str | None,
) -> _Provenance:
    """The total's provenance by ``static/redux/datum.js::lowerBoundCombinedDatum``'s rules.

    As of the oldest contribution; LOWER_BOUND over STALE over FRESH; one
    reason part per carried or unmeasured project, and one for the newest
    sample's own age.
    """
    parts = [f'{pid}: {reason}' for pid, reason in carried.items()]
    parts += [f'{pid}: {_NO_SAMPLE_REASON}' for pid in unmeasured]
    if age_reason:
        parts.append(age_reason)
    reason = '; '.join(parts) or None
    if unmeasured:
        return _Provenance(as_of, DatumState.LOWER_BOUND, reason)
    return _measured(as_of, reason)


def _label_instant(label: str) -> datetime | None:
    instant, parsed = parse_timestamp_or_warn(label, context='shape_burndown')
    return instant if parsed else None


def _carried_reason(own: str, newest: str, instants: Mapping[str, datetime]) -> str:
    seconds = int((instants[newest] - instants[own]).total_seconds())
    return f'not measured at the newest sample {newest}, carried from {own} ({seconds}s earlier)'


def _sample_age_reason(newest: str, newest_at: datetime, served_at: datetime) -> str | None:
    """Why the newest sample itself is not fresh at *served_at*, or None if it is.

    Only the clock-skew case names a *served_at*-derived number: past the
    bound the reason names the bound, so it does not change second to second.
    """
    age = (served_at - newest_at).total_seconds()
    if age < 0:
        return f'newest sample {newest} is {-age:g}s after the serving instant (clock skew)'
    if age > SAMPLE_FRESHNESS_BOUND_SECONDS:
        return (
            f'newest sample {newest} is older than the '
            f'{SAMPLE_FRESHNESS_BOUND_SECONDS}s freshness bound'
        )
    return None


def _served_datum(value: Any, provenance: _Provenance, served_at: datetime) -> dict[str, object]:
    """*value* under *provenance*, validated at *served_at*, on the wire.

    A :class:`DatumContractError` here is a shaper bug and propagates.
    """
    datum = Datum(
        value=None if provenance.state is DatumState.UNKNOWN else value,
        as_of=provenance.as_of,
        state=provenance.state,
        reason=provenance.reason,
        freshness_bound_seconds=SAMPLE_FRESHNESS_BOUND_SECONDS,
    )
    validate_datum(datum, served_at)
    return datum.to_wire()


def _forecast_datum(
    forecast: Mapping[str, Any], latest: _Provenance, served_at: datetime,
) -> dict[str, object]:
    """The forecast under its block's provenance; UNKNOWN when it could not be made."""
    unforecastable = forecast['forecast_low'] is None or forecast['forecast_high'] is None
    if unforecastable and latest.state is not DatumState.UNKNOWN:
        latest = _NO_FORECAST
    return _served_datum(dict(forecast), latest, served_at)


def _carry_last_sum(
    series_list: Iterable[Mapping[str, Any]], union_labels: Sequence[str],
) -> dict[str, list[int | None]]:
    """Sum, at every union label, each project's last measured row at or before it.

    Rows travel whole: one index names one observation, so its columns are
    never mixed with another row's.  One forward walk per project over the
    sorted union.  A project with no row yet contributes nothing; a value
    missing from, or None in, a contributing row makes that key's total None
    at that label.
    """
    totals: dict[str, list[int | None]] = {key: [0] * len(union_labels) for key in _BURNDOWN_KEYS}
    for series in series_list:
        labels = list(series.get('labels') or [])
        columns = {key: list(series.get(key) or []) for key in _BURNDOWN_KEYS}
        rows = sorted(range(len(labels)), key=labels.__getitem__)
        carried = -1
        for at, union_label in enumerate(union_labels):
            while carried + 1 < len(rows) and labels[rows[carried + 1]] <= union_label:
                carried += 1
            if carried < 0:
                continue
            row = rows[carried]
            for key, values in columns.items():
                value = values[row] if row < len(values) else None
                total = totals[key][at]
                totals[key][at] = None if value is None or total is None else total + value
    return totals


def _aggregate_parity(by_project: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Fold per-project parity verdicts into one aggregate block.

    See :func:`shape_burndown` for why this is an OR rather than a comparison
    of summed counts against summed caps.
    """
    breaching = sorted(
        (label for label, block in by_project.items() if block.get('parity_alarm')),
    )
    breach_count = sum(int(b.get('parity_breach_count') or 0) for b in by_project.values())

    worst_peak: int | None = None
    worst_cap: int | None = None
    worst_margin: int | None = None
    for label in breaching:
        block = by_project[label]
        peak, cap = block.get('parity_peak'), block.get('parity_cap')
        if not isinstance(peak, int) or not isinstance(cap, int):
            continue  # an alarm always carries both; belt-and-braces
        margin = peak - cap
        if worst_margin is None or margin > worst_margin:
            worst_margin, worst_peak, worst_cap = margin, peak, cap

    return {
        'parity_alarm': bool(breaching),
        'parity_cap': worst_cap,
        'parity_peak': worst_peak,
        'parity_breach_count': breach_count,
        'parity_projects': breaching,
    }


# ---------------------------------------------------------------------------
# CURATOR_STATE
# ---------------------------------------------------------------------------




def shape_curator(
    *,
    pending: list[dict],
    curator_sparks: Mapping[str, Mapping[str, list]],
    capped_spark: Mapping[str, list],
    capped_now: int,
    paused_reason: str | None,
    pending_total: int,
    accounts_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{CURATOR_STATE: {pending, latency_spark, pending_spark, capped_spark, state}}``.

    Pure, I/O-free — mirrors ``shape_recon`` / ``shape_costs`` style.

    *curator_sparks* is the 4-key ``{pending, p50, p90, p99}`` dict returned by
    ``get_curator_sparks``.  All four series are now fully consumed:

    * ``pending``  → ``pending_spark``  (top-level ``{labels, values}`` ChartData)
    * ``p50/p90/p99`` → ``latency_spark`` (flat ``{labels, p50, p90, p99}`` shape,
      using p50 labels as the shared time axis since all series share the same rows)

    *capped_spark* is passed through unchanged (``{labels, values}`` ChartData).

    *accounts_summary* is the ``{total, capped, available, capped_accounts}`` dict
    produced by :func:`~dashboard.data.cap_history.summarize_accounts`.  Defaults to
    an all-zero empty summary when omitted.  Passed through into ``state.accounts_summary``
    so the React UI can render "{available}/{total} available" when not all-capped.
    """
    sparks = curator_sparks or {}
    p50_series = sparks.get('p50') or {}
    p90_series = sparks.get('p90') or {}
    p99_series = sparks.get('p99') or {}
    pending_series = sparks.get('pending') or {}

    latency_spark: dict[str, list] = {
        'labels': list(p50_series.get('labels') or []),
        'p50': list(p50_series.get('values') or []),
        'p90': list(p90_series.get('values') or []),
        'p99': list(p99_series.get('values') or []),
    }

    pending_spark: dict[str, list] = {
        'labels': list(pending_series.get('labels') or []),
        'values': list(pending_series.get('values') or []),
    }

    return {
        'CURATOR_STATE': {
            'pending': list(pending),
            'latency_spark': latency_spark,
            'pending_spark': pending_spark,
            'capped_spark': dict(capped_spark) if capped_spark else {'labels': [], 'values': []},
            'state': {
                'capped_now': capped_now,
                'paused_reason': paused_reason,
                'pending_total': pending_total,
                # Fresh literal each call — avoids sharing the mutable capped_accounts
                # list from a module-level constant across multiple default responses.
                'accounts_summary': dict(accounts_summary) if accounts_summary else {'total': 0, 'capped': 0, 'available': 0, 'capped_accounts': [], 'account_names': []},
            },
        }
    }


# ---------------------------------------------------------------------------
# SCHEDULER
# ---------------------------------------------------------------------------


def shape_scheduler(
    *,
    rows: list,
    modules: list,
    pin_queue: list,
    events_by_task: dict,
    offline_projects: list,
    degraded_projects: list,
    paused_projects: list,
    recovery_events: dict,
    snapshot_at: str | None,
) -> dict:
    """Return ``{SCHEDULER: {rows, modules, pin_queue, events_by_task, snapshot_at, offline, offline_projects, degraded, degraded_projects, paused, paused_projects, recovery_events, recovery_event_counts}}``.

    Pure, I/O-free — mirrors ``shape_curator`` style.  Shallow-copies top-level
    containers only (``list(rows)``, ``dict(events_by_task)``); inner dicts and
    sparkline lists are still aliased to the caller's objects.  This is benign
    because the collector builds fresh dicts, but callers must not mutate the
    inner objects if they need the originals to remain unchanged.

    ``recovery_events`` arrives from the collector keyed by project label
    (see the shape contract in ``dashboard.data.scheduler``) and is projected
    onto the wire as two fields:

    * ``recovery_events`` — a FLAT list; every row already carries its own
      ``project`` tag, so flattening loses nothing and the UI can render one
      table without walking a nested map.
    * ``recovery_event_counts`` — ``{project_label: int}``.  A project that
      answered but had no sweeps reads ``0``; an OFFLINE project has no key at
      all, because it never appears in the collector's map.  That asymmetry is
      the point: zero and unknown must not collapse, or a dead orchestrator
      renders as a quiet one.

    ``degraded_projects`` is its own ``degraded``/``degraded_projects`` pair,
    never folded into ``offline_projects``: offline means the read FAILED,
    degraded means the project's state is UNKNOWN (see the ``scheduler``
    module docstring).

    ``recovery_events`` and ``degraded_projects`` are required keywords: a new
    collector element must be threaded through here deliberately, and until it
    is the mismatch is a loud ``TypeError`` rather than a field that silently
    never reaches the UI.
    """
    return {
        'SCHEDULER': {
            'rows': list(rows),
            'modules': list(modules),
            'pin_queue': list(pin_queue),
            'events_by_task': dict(events_by_task),
            'snapshot_at': snapshot_at,
            'offline': bool(offline_projects),
            'offline_projects': list(offline_projects),
            'degraded': bool(degraded_projects),
            'degraded_projects': list(degraded_projects),
            'paused': bool(paused_projects),
            'paused_projects': list(paused_projects),
            'recovery_events': [
                ev for rows_ in recovery_events.values() for ev in rows_
            ],
            'recovery_event_counts': {
                label: len(rows_) for label, rows_ in recovery_events.items()
            },
        }
    }


# ---------------------------------------------------------------------------
# MEMORY_EVALS
# ---------------------------------------------------------------------------


def shape_memory_evals(
    *,
    generated_at: str | None = None,
    root_present: bool = False,
    storm_escape: dict | None = None,
    evals: list[dict] | None = None,
    issues: list[dict] | None = None,
    issue_count: int = 0,
    unmatched_escalations: list[dict] | None = None,
    escalation_queue: str | None = None,
) -> dict[str, Any]:
    """Return ``{MEMORY_EVALS: {generated_at, root_present, storm_escape, evals, issues, issue_count, unmatched_escalations, escalation_queue}}``.

    Pure, I/O-free — mirrors ``shape_curator`` / ``shape_scheduler`` style.
    The route calls this with ``**build_memory_evals(...)``; all disk access
    lives in that builder (which the route runs off the event loop), so nothing
    here reads.

    **These field names are the contract.**  ``docs/prds/memory-eval-dashboard.md``
    open question 4 assigns the payload vocabulary to this shape fn plus
    ``dashboard/tests/test_memory_evals_data.py``; the React section consumes
    exactly these names.  The parameters are spelled out rather than swallowed
    by ``**_``: a new builder key must be threaded through here deliberately,
    and until it is, the mismatch is a loud ``TypeError`` rather than a field
    that silently never reaches the UI.

    ``storm_escape`` is the run-scoped, program-wide escape block — one banner
    source, carried beside the eval rows rather than only inside them, so the
    UI never has to elect a row to read it from and it survives a root with
    zero eval dirs.

    ``escalation_queue`` is the ESCALATIONS subsection id where every
    escalation this payload links lives, ``None`` in the default body.

    Shallow-copies top-level containers only (``list(evals)``); the inner eval
    /issue /escalation dicts stay aliased to the builder's objects, which is
    benign because the builder constructs them fresh per call.  Defaults are
    fresh literals per call, never a shared module-level constant, so one
    response can never mutate another's.  A default-shaped body is structurally
    identical to a real one — same keys, ``root_present=False`` — so the UI
    never has to branch on which it got.
    """
    return {
        'MEMORY_EVALS': {
            'generated_at': generated_at,
            'root_present': root_present,
            'storm_escape': dict(storm_escape) if storm_escape else None,
            'evals': list(evals) if evals else [],
            'issues': list(issues) if issues else [],
            'issue_count': issue_count,
            'unmatched_escalations': list(unmatched_escalations) if unmatched_escalations else [],
            'escalation_queue': escalation_queue,
        }
    }
