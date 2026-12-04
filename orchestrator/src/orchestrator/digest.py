"""Digest helpers for AFK hardening — per-N-escalation markdown digests + EWA trip.

Task 1327: Every N escalation events the harness writes an append-only markdown
digest summarising recent activity, and tracks an EWA of escalations/done that
files an ``ewa_rate_exceeded`` escalation when it trips; it never halts
dispatch (plans/scheduler-pause-halt-retirement-prd.md decision 1).

The path-taking readers and writers in this module are fail-open: they return
sentinels / zeros / None and log warnings rather than raising.  The digest is
observability, not a correctness gate.  The connection-taking `query_*` forms
beneath count_done_in_window, landings_in_window and model_role_rollup raise
instead (sqlite3.Error, and for query_landings_in_window the landing datum's
typed errors too), for a caller that must tell a failed read from a quiet
window (scripts/sitting/fleet_state.py).

Design decisions (see plan.json):
- Pure, Harness-free helpers here; harness.py owns the trigger and state.
- Task 4559: the digest GATE counts escalation-lifecycle events (submits AND
  resolves), but the EWA NUMERATOR counts SUBMISSIONS only — a resolve is work
  being cleared, not a new fault.  A pure-drain window therefore has numerator
  0 and the EWA decays, so draining a backlog heals the breaker instead of
  re-tripping it.  The gate is deliberately left on all lifecycle events: a
  submissions-only gate would fire no digest at all during a drain, freezing a
  tripped EWA forever.  Task 3821: ``counts_toward_ewa_numerator`` keeps the
  starvation watchdog's alarms out of the numerator; they are observations of
  the queue, not faults (they still advance the gate).  The EWA detector's own
  trip report (task 4687) and the park-stop trip report (task 12749) are kept
  out the same way.
- EWA state is process-local and starts at 0.0 on every process start.
  scheduler_state.ewa_value is pause-time evidence, never restored.
- write_digest_entry never raises; digest_dir is auto-created if missing.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any

    from shared.cost_store import CostStore

from escalation.models import CategoryShareFacts, Escalation, EwaRateTripFacts
from escalation.queue import iter_all_escalation_paths
from shared.quality_series.landings import landings, parse_utc

from orchestrator.chain_telemetry import ChainTelemetry, summarize_chain_telemetry
from orchestrator.event_store import EventType
from orchestrator.lane_record_divergence import LANE_RECORD_DIVERGENCE, LaneDivergence
from orchestrator.park_stop_trip import PARK_STOP_TRIP_ROLE
from orchestrator.starvation_watchdog import STARVATION_WATCHDOG_ROLE
from orchestrator.workflow import WorkflowOutcome

logger = logging.getLogger(__name__)

# Canonical 'done' / 'blocked' outcome values sourced directly from
# WorkflowOutcome so that any future rename is caught at import time rather
# than silently zeroing done/blocked counts.
_DONE_OUTCOME: str = WorkflowOutcome.DONE.value
_BLOCKED_OUTCOME: str = WorkflowOutcome.BLOCKED.value

#: What count_done_in_window counts, named wherever that figure is shown.
DONE_RUNS_LABEL = (
    'orchestrator runs that finished done (excludes hand carries and merge-deferred landings)'
)
#: The rollup column dividing cost by distinct done tasks (runs), not by landings.
PER_DONE_RUN_LABEL = '$ per done run'

# ---------------------------------------------------------------------------
# EWA math
# ---------------------------------------------------------------------------


#: The agent_role the harness files EWA trips under.
EWA_RATE_TRIP_ROLE: str = 'orchestrator-ewa-rate'

# Roles whose escalations observe the queue rather than report a fault: the
# starvation watchdog (task 3821), the EWA detector's own trip report, and the
# park-stop trip report (task 12749), which aggregates blocked transitions whose
# own escalations were already counted.
_OBSERVATION_ROLES: frozenset[str] = frozenset(
    {STARVATION_WATCHDOG_ROLE, EWA_RATE_TRIP_ROLE, PARK_STOP_TRIP_ROLE}
)


def counts_toward_ewa_numerator(escalation: Escalation) -> bool:
    """Whether a submitted *escalation* is a fault the EWA breaker should weigh."""
    return escalation.agent_role not in _OBSERVATION_ROLES


def _step_ratio(submissions: int, dones: int) -> float:
    return submissions / max(dones, 1)


def update_ewa(
    prev_ewa: float,
    escalations_in_step: int,
    done_in_step: int,
    alpha: float,
) -> float:
    """Compute one EWA step.

    EWA(t+1) = alpha * (escalations_in_step / max(done_in_step, 1))
               + (1 - alpha) * prev_ewa

    Caller contract: escalations_in_step must be >= 0.  Zero is LEGITIMATE.
    As of task 4559 the numerator counts escalation SUBMISSIONS only —
    resolutions still advance the digest GATE but no longer feed the
    numerator — so a backlog-drain window (many resolutions, zero
    submissions) reaches here with escalations_in_step == 0.  That case is
    not a caller error but the healthy one: the ratio is 0, so
    EWA(t+1) = (1 - alpha) * prev_ewa, pure decay.  Draining a backlog
    therefore HEALS the breaker instead of re-tripping it, which is the
    defect task 4559 exists to fix.  (Before 4559 this raised, on the
    assumption that the digest gate guaranteed esc >= N >= 1; that
    assumption held only while gate and numerator were the same counter.)

    A NEGATIVE count is still rejected loudly: counters are monotonically
    non-decreasing and the diff is taken against an earlier snapshot, so
    esc < 0 means a counter was reset or a snapshot went backwards.

    done_in_step == 0 (with esc > 0) uses denominator 1 so a step with
    escalations and zero completions (the worst-case signal) pushes EWA up
    rather than crashing.

    No other exception handling — pure arithmetic.
    """
    if escalations_in_step < 0:
        raise ValueError(
            'update_ewa: escalations_in_step must be >= 0; '
            f'got {escalations_in_step} — counters only ever increase, so a '
            'negative step diff means a reset or a backwards snapshot'
        )
    ratio = _step_ratio(escalations_in_step, done_in_step)
    return alpha * ratio + (1 - alpha) * prev_ewa


# ---------------------------------------------------------------------------
# Escalation aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CauseShare:
    """One structured sub-cause's count within its category."""

    cause: str
    count: int


@dataclass(frozen=True)
class CategoryShare:
    """One escalation category's count out of the window's total.

    ``top_cause`` is the category's most frequent structured sub-cause, when
    any of its records carries one; a partial share renders as ``n/m`` so the
    annotation never implies a unanimity the window does not show.
    """

    category: str
    count: int
    total: int
    top_cause: CauseShare | None = None

    def __str__(self) -> str:
        head = f'{self.count}/{self.total} {self.category}'
        if self.top_cause is None:
            return head
        if self.top_cause.count == self.count:
            return f'{head}({self.top_cause.cause})'
        return f'{head}({self.top_cause.count}/{self.count} {self.top_cause.cause})'

    def to_facts(self) -> CategoryShareFacts:
        top_cause = self.top_cause
        return {
            'category': self.category,
            'count': self.count,
            'total': self.total,
            'top_cause': (
                None if top_cause is None
                else {'cause': top_cause.cause, 'count': top_cause.count}
            ),
        }

    @classmethod
    def from_facts(cls, facts: CategoryShareFacts) -> CategoryShare:
        top_cause = facts['top_cause']
        return cls(
            category=facts['category'],
            count=facts['count'],
            total=facts['total'],
            top_cause=(
                None if top_cause is None
                else CauseShare(cause=top_cause['cause'], count=top_cause['count'])
            ),
        )


def escalation_cause(esc: Escalation) -> str | None:
    """The structured sub-cause *esc* carries, or None when its record holds none.

    ``Escalation.from_dict`` checks no field types, so a hand-edited or foreign
    record may hold any JSON shape here; anything but a non-empty string cause
    inside a dict trip reads as no cause rather than failing the aggregation.
    """
    trip: object = esc.retry_cap_trip
    cause = trip.get('requeue_cause') if isinstance(trip, dict) else None
    return cause if isinstance(cause, str) and cause else None


@dataclass
class EscalationStats:
    """Aggregated escalation statistics for a digest window."""

    # Mapping of (category, level, status) → count for in-window escalations
    category_level_status_counts: dict[tuple[str, int, str], int] = field(default_factory=dict)
    # Mapping of (category, structured sub-cause) → count, for in-window
    # escalations whose record carries a cause (see escalation_cause)
    category_cause_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    # ISO timestamps of first and last in-window escalations (None if empty)
    first_ts: str | None = None
    last_ts: str | None = None
    # Total count of dedupe children across all in-window escalations
    dedupe_children_total: int = 0
    # Count of in-window escalations with status == 'pending'
    pending_total: int = 0

    def dominant_category(self) -> CategoryShare | None:
        """The most frequent category across every level and status, with its top
        sub-cause; ties go to the smallest name."""
        per_category: Counter[str] = Counter()
        for (category, _level, _status), count in self.category_level_status_counts.items():
            per_category[category] += count
        if not per_category:
            return None
        category, count = _most_frequent(per_category)
        return CategoryShare(
            category=category, count=count, total=sum(per_category.values()),
            top_cause=self._top_cause(category),
        )

    def _top_cause(self, category: str) -> CauseShare | None:
        per_cause = Counter({
            cause: count
            for (cause_category, cause), count in self.category_cause_counts.items()
            if cause_category == category
        })
        if not per_cause:
            return None
        cause, count = _most_frequent(per_cause)
        return CauseShare(cause=cause, count=count)


def _most_frequent(counts: Counter[str]) -> tuple[str, int]:
    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def aggregate_escalations(
    escalations_dir: Path,
    window_start_iso: str,
    window_end_iso: str,
) -> EscalationStats:
    """Aggregate escalation statistics for the given time window.

    Walks escalations_dir (root + archive subtree) using iter_all_escalation_paths
    which handles root-precedence deduplication. Filters by
    window_start_iso <= esc.timestamp <= window_end_iso.

    Performance: applies two layers of prefiltering before full JSON parse:
      1. Directory-level: archive/YYYY-MM-DD/ dirs strictly before window_start
         date are skipped entirely (archive layout is date-partitioned).
      2. File-level: reads only the 'timestamp' field from raw JSON and skips
         the file if it is outside the window before constructing a full
         Escalation object.

    Timezone robustness: timestamp comparison uses datetime.fromisoformat()
    rather than lexicographic string comparison, so 'Z' and '+00:00' suffixes
    are handled correctly.  Falls back to lexicographic comparison when
    fromisoformat() cannot parse.

    Fail-open: on any per-file error, logs a warning and continues.
    """
    stats = EscalationStats()

    # Parse window bounds as aware datetimes once for the whole loop.
    try:
        window_start_dt = datetime.fromisoformat(window_start_iso)
        window_end_dt = datetime.fromisoformat(window_end_iso)
    except ValueError:
        logger.warning(
            'aggregate_escalations: cannot parse window bounds %r / %r — returning empty stats',
            window_start_iso, window_end_iso,
        )
        return stats

    # window_start date prefix for directory-level prefilter (YYYY-MM-DD).
    window_start_date = window_start_iso[:10]

    for path in iter_all_escalation_paths(escalations_dir):
        # (1) Directory-level prefilter: skip archive/YYYY-MM-DD/ dirs entirely
        # when the date partition is strictly before the window start date.
        # archive layout: <escalations_dir>/archive/YYYY-MM-DD/esc-*.json
        try:
            rel = path.relative_to(escalations_dir)
            rel_parts = rel.parts
            if (
                len(rel_parts) >= 3
                and rel_parts[0] == 'archive'
                and len(rel_parts[1]) == 10
                and rel_parts[1][4] == '-'
                and rel_parts[1][7] == '-'
                and rel_parts[1] < window_start_date
            ):
                continue
        except ValueError:
            pass  # path not relative to escalations_dir — skip dir check

        # (2) File-level prefilter: read raw JSON and parse only 'timestamp'
        # before constructing the full Escalation object.
        try:
            text = path.read_text()
        except Exception:
            logger.warning('aggregate_escalations: failed to read %s', path, exc_info=True)
            continue

        ts: str = ''
        ts_dt: datetime | None = None
        try:
            raw = json.loads(text)
            ts = raw.get('timestamp') or ''
        except Exception:
            pass  # malformed JSON — attempt full parse below, let from_json report it

        if ts:
            try:
                ts_dt = datetime.fromisoformat(ts)
                if ts_dt < window_start_dt or ts_dt > window_end_dt:
                    continue
            except ValueError:
                # fromisoformat failed (e.g. unusual suffix) — fall back to lexicographic
                if ts < window_start_iso or ts > window_end_iso:
                    continue
        else:
            continue  # no timestamp → skip

        # Full parse only for in-window files.
        try:
            esc = Escalation.from_json(text)
        except Exception:
            logger.warning('aggregate_escalations: failed to parse %s', path, exc_info=True)
            continue

        esc_ts = esc.timestamp or ts  # prefer parsed timestamp for stats

        # Update counts
        key = (esc.category, esc.level, esc.status)
        stats.category_level_status_counts[key] = (
            stats.category_level_status_counts.get(key, 0) + 1
        )
        cause = escalation_cause(esc)
        if cause is not None:
            cause_key = (esc.category, cause)
            stats.category_cause_counts[cause_key] = (
                stats.category_cause_counts.get(cause_key, 0) + 1
            )

        # Track first / last timestamps in window (use raw ts for consistency)
        if stats.first_ts is None or esc_ts < stats.first_ts:
            stats.first_ts = esc_ts
        if stats.last_ts is None or esc_ts > stats.last_ts:
            stats.last_ts = esc_ts

        # Dedupe children
        stats.dedupe_children_total += len(esc.dedupe_children or [])

        # Pending
        if esc.status == 'pending':
            stats.pending_total += 1

    return stats


# ---------------------------------------------------------------------------
# Shared read-only-events-DB scaffold: every events.db reader in this module
# goes through it, so the fail-open contract lives in exactly one place.
# ---------------------------------------------------------------------------


def _query_events_ro(
    events_db: Path,
    log_prefix: str,
    default: Any,
    query_fn: Callable[[sqlite3.Connection], Any],
) -> Any:
    """Run `query_fn` against a read-only connection to the events DB.

    Owns the boilerplate common to every events.db stats reader: the
    missing-DB existence check, the read-only URI construction, connection
    lifecycle, and the TOCTOU-aware fail-open exception handler. `query_fn`
    receives the open connection and returns the caller's desired result
    shape (a scalar count, a dict, ...); `default` is returned verbatim on
    a missing DB or any other failure, so each caller's fail-open value
    stays caller-specified rather than baked into this helper.

    Missing DB logs at DEBUG; other failures log at WARNING — both under
    `log_prefix` so log lines stay attributable to the calling function.
    """
    try:
        if not Path(events_db).exists():
            logger.debug('%s: DB not found (fail-open): %s', log_prefix, events_db)
            return default
        # Use Path.resolve().as_uri() so the path is always absolute (as_uri()
        # requires an absolute path) and special characters are percent-encoded
        # before appending the ?mode=ro query string.  resolve() follows symlinks;
        # this is intentional — the resolved target is what SQLite will open and
        # callers that need symlink-identity preservation should pass an absolute
        # path directly.
        db_uri = Path(events_db).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            return query_fn(conn)
        finally:
            conn.close()
    except Exception:
        # TOCTOU guard: if the file disappeared between the structural check
        # above and sqlite3.connect(), re-detect that as a missing-DB (DEBUG)
        # rather than an unexpected failure (WARNING).
        if not Path(events_db).exists():
            logger.debug('%s: DB not found (fail-open): %s', log_prefix, events_db)
        else:
            logger.warning('%s: failed (fail-open)', log_prefix, exc_info=True)
        return default


# ---------------------------------------------------------------------------
# Done count from EventStore
# ---------------------------------------------------------------------------


def query_count_done_in_window(
    conn: sqlite3.Connection,
    window_start_iso: str,
    window_end_iso: str,
) -> int:
    """Count done task_completed events in the window on *conn*.

    sqlite3.Error propagates, and *conn* is neither opened nor closed here;
    count_done_in_window is the fail-open form.
    """
    (count,) = conn.execute(
        "SELECT COUNT(*) FROM events "
        "WHERE event_type = 'task_completed' "
        "  AND timestamp BETWEEN ? AND ? "
        "  AND json_extract(data, '$.outcome') = ?",
        (window_start_iso, window_end_iso, _DONE_OUTCOME),
    ).fetchone()
    return int(count)


def count_done_in_window(
    events_db: Path,
    window_start_iso: str,
    window_end_iso: str,
) -> int:
    """Count task_completed events with outcome='done' inside the given window.

    Uses sqlite3 directly (read-only).  Fail-open: any exception returns 0.
    Missing DB returns 0 (DEBUG); other failures return 0 (WARNING).
    """
    return _query_events_ro(
        events_db, 'count_done_in_window', 0,
        lambda conn: query_count_done_in_window(conn, window_start_iso, window_end_iso),
    )


# ---------------------------------------------------------------------------
# Landings in the window, from the quality dashboard's landing datum
# ---------------------------------------------------------------------------


def query_landings_in_window(
    conn: sqlite3.Connection,
    repo: str | os.PathLike[str],
    window_start_iso: str,
    window_end_iso: str,
    *,
    main_ref: str = 'main',
) -> int:
    """Count landings on *main_ref* whose landed_at lies in the inclusive window.

    The landing datum is shared.quality_series.landings.landings (plans/quality-dashboard-prd.md):
    each train member counts, and a fast-forward counts like a merge commit. *main_ref* is the
    project's configured main branch. *conn* is neither opened nor closed here. sqlite3.Error and landings()'s typed errors propagate;
    landings_in_window is the fail-open form. The call runs a blocking ``git rev-list``, so a
    coroutine calls the path form through ``asyncio.to_thread``.
    """
    start, end = parse_utc(window_start_iso), parse_utc(window_end_iso)
    batch = landings(conn, repo, since_cursor=None, main_ref=main_ref)
    return sum(1 for landing in batch.landings if start <= landing.landed_at <= end)


def landings_in_window(
    events_db: Path,
    repo: str | os.PathLike[str],
    window_start_iso: str,
    window_end_iso: str,
    *,
    main_ref: str = 'main',
) -> int | None:
    """The fail-open form of query_landings_in_window: None, never 0, when it cannot be read."""
    return _query_events_ro(
        events_db, 'landings_in_window', None,
        lambda conn: query_landings_in_window(
            conn, repo, window_start_iso, window_end_iso, main_ref=main_ref),
    )


# ---------------------------------------------------------------------------
# Merge-disposition counts from EventStore (task 2384 γ, mechanism M2 of
# plans/merge-skew-attribution-prd.md, boundary row 7).
#
# GROUPs merge_attempt events by their optional 'disposition' payload key
# (task 2381 α's MergeFailureDisposition, persisted by
# merge_queue._emit_merge_attempt) so operator stats can separate
# integration_skew from branch_bug/indeterminate instead of lumping every
# merge-time verify failure into one undifferentiated bucket. The counted
# keys are exactly MergeFailureDisposition's values — main_red,
# integration_skew, branch_bug, indeterminate (there is no 'flakes' member;
# indeterminate is the closest bucket for inconclusive/flake-shaped
# evidence) — see merge_disposition.py for what each means.
# ---------------------------------------------------------------------------


def merge_disposition_counts(
    events_db: Path,
    window_start_iso: str,
    window_end_iso: str,
) -> dict[str, int]:
    """Count merge_attempt events inside the window, grouped by disposition.

    Rows with no ``'disposition'`` key (pre-α/β emitters, or non-orchestrator
    submit paths) are excluded from the map. Every row that DOES carry a
    disposition is counted verbatim, including ``'main_red'`` — those are
    preexisting-on-main failures (caught by α's ``preexisting`` refinement),
    not merge/integration failures, so callers that want a merge-caused-only
    view should exclude that key rather than assume this map is pre-filtered
    to it.

    Uses sqlite3 directly (read-only).  Fail-open: any exception returns {}.
    Missing DB returns {} (DEBUG); other failures return {} (WARNING).
    """
    def _query(conn: sqlite3.Connection) -> dict[str, int]:
        rows = conn.execute(
            "SELECT json_extract(data, '$.disposition') AS disp, COUNT(*) FROM events "
            "WHERE event_type = 'merge_attempt' "
            "  AND timestamp BETWEEN ? AND ? "
            "  AND json_extract(data, '$.disposition') IS NOT NULL "
            "GROUP BY disp",
            (window_start_iso, window_end_iso),
        ).fetchall()
        return {disp: int(count) for disp, count in rows}

    return _query_events_ro(events_db, 'merge_disposition_counts', {}, _query)


# ---------------------------------------------------------------------------
# Deep merge-ahead chain telemetry (task 3188, PRD ε of
# plans/deep-merge-ahead-prd.md).  This module owns the window;
# orchestrator/src/orchestrator/chain_telemetry.py owns the arithmetic.
# ---------------------------------------------------------------------------


def _parse_payload(raw: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def chain_telemetry_in_window(
    events_db: Path,
    window_start_iso: str,
    window_end_iso: str,
) -> ChainTelemetry:
    """Summarise merge_verify and merge_finalized events inside the window.

    Both event types are windowed over the same run-agnostic
    ``timestamp BETWEEN`` bounds, so the items-landed numerator and the
    deep-verify denominator cover the same span across fleet redeploys.
    A row whose ``data`` is not a JSON object is skipped.

    Uses sqlite3 directly (read-only).  Fail-open: any exception returns
    ``ChainTelemetry()``.
    """
    def _payloads(conn: sqlite3.Connection, event_type: EventType) -> list[dict[str, Any]]:
        rows = conn.execute(
            'SELECT data FROM events '
            'WHERE event_type = ? AND timestamp BETWEEN ? AND ? ORDER BY id',
            (event_type.value, window_start_iso, window_end_iso),
        ).fetchall()
        return [_parse_payload(raw) for (raw,) in rows]

    def _query(conn: sqlite3.Connection) -> ChainTelemetry:
        return summarize_chain_telemetry(
            _payloads(conn, EventType.merge_verify),
            _payloads(conn, EventType.merge_finalized),
        )

    return _query_events_ro(
        events_db, 'chain_telemetry_in_window', ChainTelemetry(), _query,
    )


# ---------------------------------------------------------------------------
# Cost statistics from CostStore
# ---------------------------------------------------------------------------


@dataclass
class CostStats:
    """Cost aggregation for a digest window and trailing-24h."""

    watcher_cost_in_window: float = 0.0
    total_cost_in_window: float = 0.0
    watcher_cost_24h: float = 0.0
    total_cost_24h: float = 0.0


async def cost_in_window(
    cost_store: CostStore | None,
    window_start_iso: str,
    window_end_iso: str,
) -> CostStats:
    """Return cost aggregation for the digest window and trailing-24h.

    Delegates to ``CostStore.cost_totals_in_window`` — once for the explicit
    window bounds and once for the trailing-24h window ending at now.

    The trailing-24h upper bound is ``now_iso`` (a captured snapshot): any
    invocations written after that snapshot are silently excluded, which is
    acceptable for informational cost reporting.

    Fail-open: cost_store is None or any exception → CostStats with all zeros.
    """
    if cost_store is None:
        return CostStats()
    try:
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        cutoff_24h_iso = (now - timedelta(hours=24)).isoformat()

        total_win, watcher_win = await cost_store.cost_totals_in_window(
            window_start_iso, window_end_iso
        )
        total_24h, watcher_24h = await cost_store.cost_totals_in_window(
            cutoff_24h_iso, now_iso
        )

        return CostStats(
            watcher_cost_in_window=watcher_win,
            total_cost_in_window=total_win,
            watcher_cost_24h=watcher_24h,
            total_cost_24h=total_24h,
        )
    except Exception:
        logger.warning('cost_in_window: query failed (fail-open)', exc_info=True)
        return CostStats()


# ---------------------------------------------------------------------------
# Model×role outcome rollup (task 2534 δ, plans/adaptive-model-routing-prd.md,
# boundary test 12) — per-(model, role) invocation counts, done/blocked
# rates, cap-hit rate, and $ per done run, joined from CostStore's `invocations`
# table and RunStore's `task_results` table on (run_id, task_id).  Both
# tables (plus EventStore's `events` table, used for turn-cap saturation
# below) live in the same runs.db file — see harness.py:1373-1398 — so one
# DB path is sufficient for the whole rollup.  Cost per LANDING is the quality
# dashboard's series (plans/quality-dashboard-prd.md), not this rollup's.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRoleRow:
    """One (model, role) cell of the outcome rollup for a digest window."""

    model: str
    role: str
    invocation_count: int
    done_count: int
    blocked_count: int
    done_rate: float
    blocked_rate: float
    capped_count: int
    cap_hit_rate: float
    total_cost_usd: float
    # Cost per done run (PER_DONE_RUN_LABEL); None when the cell has zero done
    # runs, distinguishing "none finished yet" from "$0 per done run".
    cost_per_done: float | None


@dataclass
class ModelRoleRollup:
    """Per-(model, role) outcome rollup + per-role turn-cap saturation.

    turn_cap_saturation maps role -> fraction of invocation_end events with
    turns >= that role's max_turns, or None when the role has no
    routing_decision max_turns in the window (fail-open, never crash).
    Populated by model_role_rollup(); empty on a missing/unreadable DB.
    """

    rows: list[ModelRoleRow] = field(default_factory=list)
    turn_cap_saturation: dict[str, float | None] = field(default_factory=dict)


def _compute_turn_cap_saturation(
    conn: sqlite3.Connection,
    window_start_iso: str,
    window_end_iso: str,
) -> dict[str, float | None]:
    """Per-role turn-cap saturation from the `events` table.

    max_turns is role-constant config, not stored on invocation_end, but
    dep 2533's routing_decision event persists it per invocation — MAX(...)
    over the window recovers the effective per-role cap. saturation[role] =
    fraction of that role's invocation_end events with data.turns >=
    max_turns[role]. Roles with invocation_end rows but no routing_decision
    max_turns in the window report None (fail-open — not 0/1, which would
    misleadingly claim zero or total saturation for an unmeasured cap).

    Only workflow roles that emit invocation_end are covered — steward/
    triage/module_tagger go through invoke_with_cap_retry and emit none.
    """
    max_turns_rows = conn.execute(
        "SELECT role, MAX(json_extract(data, '$.max_turns')) FROM events "
        "WHERE event_type = 'routing_decision' "
        "  AND timestamp BETWEEN ? AND ? "
        "  AND role IS NOT NULL "
        'GROUP BY role',
        (window_start_iso, window_end_iso),
    ).fetchall()
    max_turns_by_role: dict[str, float] = {
        role: max_turns for role, max_turns in max_turns_rows if max_turns is not None
    }

    turns_rows = conn.execute(
        "SELECT role, json_extract(data, '$.turns') FROM events "
        "WHERE event_type = 'invocation_end' "
        '  AND timestamp BETWEEN ? AND ? '
        '  AND role IS NOT NULL',
        (window_start_iso, window_end_iso),
    ).fetchall()
    turns_by_role: dict[str, list[float]] = {}
    for role, turns in turns_rows:
        if turns is None:
            continue
        turns_by_role.setdefault(role, []).append(turns)

    saturation: dict[str, float | None] = {}
    for role, turns_list in turns_by_role.items():
        max_turns = max_turns_by_role.get(role)
        if max_turns is None:
            saturation[role] = None
        else:
            hits = sum(1 for turns in turns_list if turns >= max_turns)
            saturation[role] = hits / len(turns_list)

    return saturation


def query_model_role_rollup(
    conn: sqlite3.Connection,
    window_start_iso: str,
    window_end_iso: str,
) -> ModelRoleRollup:
    """Aggregate per-(model, role) invocation outcomes for a window on *conn*.

    *conn* is a runs.db connection (the file backing EventStore/CostStore/
    RunStore). One query LEFT JOINs `invocations` to `task_results` on
    (run_id, task_id) so module_tagger rows (task_id IS NULL, never matched)
    still contribute invocation_count/cost/cap-hit but count as neither done
    nor blocked — an honest representation, not a dropped row.

    Rates are derived in Python with divide-by-zero guards; cost_per_done is
    the cost per done run, None (not 0/inf) when a cell has zero distinct done
    tasks. Cost per landing is the quality dashboard's series
    (plans/quality-dashboard-prd.md), not this one.

    sqlite3.Error propagates, and *conn* is neither opened nor closed here;
    model_role_rollup is the fail-open form.
    """
    raw_rows = conn.execute(
        'SELECT i.model, i.role, '
        '       COUNT(*) AS invocation_count, '
        '       SUM(i.capped) AS capped_count, '
        '       SUM(i.cost_usd) AS total_cost_usd, '
        '       SUM(CASE WHEN tr.outcome = ? THEN 1 ELSE 0 END) AS done_count, '
        '       SUM(CASE WHEN tr.outcome = ? THEN 1 ELSE 0 END) AS blocked_count, '
        '       COUNT(DISTINCT CASE WHEN tr.outcome = ? THEN i.task_id END) '
        '           AS distinct_done_tasks '
        'FROM invocations i '
        'LEFT JOIN task_results tr '
        '    ON i.run_id = tr.run_id AND i.task_id = tr.task_id '
        'WHERE i.completed_at BETWEEN ? AND ? '
        'GROUP BY i.model, i.role',
        (
            _DONE_OUTCOME, _BLOCKED_OUTCOME, _DONE_OUTCOME,
            window_start_iso, window_end_iso,
        ),
    ).fetchall()

    rows: list[ModelRoleRow] = []
    for (
        model, role, invocation_count, capped_count, total_cost_usd,
        done_count, blocked_count, distinct_done_tasks,
    ) in raw_rows:
        invocation_count = int(invocation_count or 0)
        capped_count = int(capped_count or 0)
        total_cost_usd = float(total_cost_usd or 0.0)
        done_count = int(done_count or 0)
        blocked_count = int(blocked_count or 0)
        distinct_done_tasks = int(distinct_done_tasks or 0)

        done_rate = (done_count / invocation_count) if invocation_count else 0.0
        blocked_rate = (blocked_count / invocation_count) if invocation_count else 0.0
        cap_hit_rate = (capped_count / invocation_count) if invocation_count else 0.0
        cost_per_done = (
            (total_cost_usd / distinct_done_tasks) if distinct_done_tasks > 0 else None
        )

        rows.append(ModelRoleRow(
            model=model,
            role=role,
            invocation_count=invocation_count,
            done_count=done_count,
            blocked_count=blocked_count,
            done_rate=done_rate,
            blocked_rate=blocked_rate,
            capped_count=capped_count,
            cap_hit_rate=cap_hit_rate,
            total_cost_usd=total_cost_usd,
            cost_per_done=cost_per_done,
        ))

    turn_cap_saturation = _compute_turn_cap_saturation(
        conn, window_start_iso, window_end_iso,
    )
    return ModelRoleRollup(rows=rows, turn_cap_saturation=turn_cap_saturation)


def model_role_rollup(
    runs_db: Path,
    window_start_iso: str,
    window_end_iso: str,
) -> ModelRoleRollup:
    """Fail-open form of query_model_role_rollup over a read-only `runs_db`.

    A missing/unreadable DB returns an empty ModelRoleRollup.
    """
    return _query_events_ro(
        runs_db, 'model_role_rollup', ModelRoleRollup(),
        lambda conn: query_model_role_rollup(conn, window_start_iso, window_end_iso),
    )


# ---------------------------------------------------------------------------
# Scheduler-pause visibility (task 5311)
# ---------------------------------------------------------------------------

SCHEDULER_PAUSE_RESURFACE_AGE: timedelta = timedelta(hours=2)


@dataclass(frozen=True)
class RependedWhilePaused:
    """A task a resolution re-pended while dispatch was paused."""

    task_id: str
    escalation_id: str
    repended_at: str


@dataclass(frozen=True)
class OverdueEscalation:
    """A pending escalation older than its re-surface age."""

    escalation_id: str
    age: timedelta
    summary: str


@dataclass(frozen=True)
class PauseVisibility:
    """What the digest's '## Paused, waiting' section renders."""

    pause_reason: str | None = None
    repended_waiting: tuple[RependedWhilePaused, ...] = ()
    overdue_pause_escalations: tuple[OverdueEscalation, ...] = ()


def repended_during_current_pause(events_db: Path) -> tuple[RependedWhilePaused, ...]:
    """Latest re-pend per task since the last pause ended (a resume, or a restart that
    declined to re-assert it), across every run; fail-open ()."""

    def _query(conn: sqlite3.Connection) -> tuple[RependedWhilePaused, ...]:
        rows = conn.execute(
            "SELECT task_id, json_extract(data, '$.escalation_id'), timestamp, MAX(id) "
            'FROM events WHERE event_type = ? '
            'AND id > (SELECT COALESCE(MAX(id), 0) FROM events WHERE event_type = ? '
            "OR (event_type = ? AND json_extract(data, '$.reasserted') = 0)) "
            'GROUP BY task_id ORDER BY task_id',
            (
                EventType.repend_while_paused.value,
                EventType.scheduler_resumed.value,
                EventType.scheduler_pause_restored.value,
            ),
        ).fetchall()
        return tuple(
            RependedWhilePaused(task_id=task_id, escalation_id=escalation_id, repended_at=ts)
            for task_id, escalation_id, ts, _ in rows
        )

    return _query_events_ro(events_db, 'repended_during_current_pause', (), _query)


def overdue_pending_escalations(
    pending: Iterable[Escalation],
    *,
    category: str,
    min_age: timedelta,
    now: datetime,
) -> tuple[OverdueEscalation, ...]:
    """Pending escalations of *category* at least *min_age* old, oldest first."""
    overdue: list[OverdueEscalation] = []
    for esc in pending:
        if esc.status != 'pending' or esc.category != category:
            continue
        try:
            age = now - datetime.fromisoformat(esc.timestamp)
        except (ValueError, TypeError):
            continue
        if age >= min_age:
            overdue.append(OverdueEscalation(esc.id, age, esc.summary))
    return tuple(sorted(overdue, key=lambda o: o.age, reverse=True))


def _paused_waiting_lines(visibility: PauseVisibility) -> list[str]:
    lines = ['## Paused, waiting']
    if visibility.pause_reason is not None:
        lines.append(
            f'- Paused with {len(visibility.repended_waiting)} re-pended tasks waiting '
            f'(pause reason: {visibility.pause_reason})'
        )
        lines.extend(
            f'  - task {w.task_id} (re-pended {w.repended_at} via {w.escalation_id})'
            for w in visibility.repended_waiting
        )
    else:
        lines.append('- Not paused')
    if visibility.overdue_pause_escalations:
        hour = timedelta(hours=1)
        lines.append(
            '- Unresolved scheduler-pause escalations pending > '
            f'{SCHEDULER_PAUSE_RESURFACE_AGE / hour:g}h:'
        )
        lines.extend(
            f'  - {o.escalation_id} pending {o.age / hour:.1f}h: {o.summary}'
            for o in visibility.overdue_pause_escalations
        )
    lines.append('')
    return lines


# ---------------------------------------------------------------------------
# Digest inputs and markdown rendering
# ---------------------------------------------------------------------------


@dataclass
class DigestInputs:
    """All data needed to render one digest entry."""

    window_start_iso: str
    window_end_iso: str
    escalation_stats: EscalationStats
    # count_done_in_window: the EWA denominator, rendered under DONE_RUNS_LABEL.
    done_count: int
    cost_stats: CostStats
    parked_live: int
    parked_window_churn: int
    ewa_value: float
    ewa_threshold: float
    tripped: bool
    # Dict of flag_name → bool; only True flags are rendered in Anomalies
    anomaly_flags: dict[str, bool]
    # Free-text cluster descriptions (or empty list for "none detected")
    watcher_clusters: list[str]
    # Free-text proposal summaries (or empty list for "none queued")
    dry_run_proposals: list[str]
    # Per-(model×role) outcome rollup (task 2534 δ, boundary test 12).
    # Defaulted so existing constructors/call sites remain valid.
    model_role_rollup: ModelRoleRollup = field(default_factory=ModelRoleRollup)
    # Stale non-terminal warm-lane assignments (leaf γ, task 2891).  Each entry
    # is a rendered census line for a durable ASSIGNED/IN_USE record whose live
    # (pending/in-progress/blocked) task has been idle past lane_stale_report_days.
    # Defaulted (placed after model_role_rollup) so every existing constructor
    # stays valid.  These lanes are NEVER auto-reclaimed (WIP-preserving) — the
    # census only surfaces them for operator attention.
    stale_lane_census: list[str] = field(default_factory=list)
    # Task 4559 — the gate/numerator split, rendered so the operator can see
    # WHICH number drove the EWA.  submissions_in_step is the EWA NUMERATOR
    # (new escalations only); lifecycle_events_in_step is the digest GATE
    # (submits + resolves).  Defaulted to 0, appended last, so every existing
    # constructor across digest.py, harness.py and the test suite stays valid.
    submissions_in_step: int = 0
    lifecycle_events_in_step: int = 0
    # Task 5311 — the '## Paused, waiting' section; defaulted and appended last.
    pause_visibility: PauseVisibility = field(default_factory=PauseVisibility)
    # Task 3188 ε — the '## Deep merge-ahead chains' section; defaulted and appended last.
    chain_telemetry: ChainTelemetry = field(default_factory=ChainTelemetry)
    # Task 2987 δ; None = durable lane records unreadable.
    lane_record_divergence: tuple[LaneDivergence, ...] | None = ()
    # Task 8563 ε; landings on main in the window, None = runs.db or git unreadable.
    landings_count: int | None = None


def ewa_rate_trip_facts(inputs: DigestInputs) -> EwaRateTripFacts:
    """The facts the trip escalation carries, derived from the same numbers the digest renders."""
    share = inputs.escalation_stats.dominant_category()
    window = parse_utc(inputs.window_end_iso) - parse_utc(inputs.window_start_iso)
    return {
        'ewa': inputs.ewa_value,
        'threshold': inputs.ewa_threshold,
        'ratio': _step_ratio(inputs.submissions_in_step, inputs.done_count),
        'window_secs': window.total_seconds(),
        'dones_in_window': inputs.done_count,
        'submissions_in_step': inputs.submissions_in_step,
        'dominant_category': None if share is None else share.to_facts(),
    }


def render_digest_markdown(inputs: DigestInputs) -> str:
    """Render a DigestInputs as a markdown string.

    All sections are always present; empty lists render as 'none detected' /
    'none queued'.  Costs are formatted as $X.XX.  No I/O — pure string
    computation.
    """
    lines: list[str] = []

    # Header
    lines.append('# Digest')
    lines.append('')

    # Window
    lines.append('## Window')
    lines.append(f'- Start: {inputs.window_start_iso}')
    lines.append(f'- End:   {inputs.window_end_iso}')
    lines.append('')

    # Escalation outcomes
    lines.append('## Escalation outcomes')
    counts = inputs.escalation_stats.category_level_status_counts
    if counts:
        lines.append('| category | level | status | count |')
        lines.append('|----------|-------|--------|-------|')
        for (category, level, status), count in sorted(counts.items()):
            lines.append(f'| {category} | {level} | {status} | {count} |')
    else:
        lines.append('_none_')
    esc = inputs.escalation_stats
    lines.append(f'- Pending: {esc.pending_total}')
    lines.append(f'- Dedupe children: {esc.dedupe_children_total}')
    if esc.first_ts:
        lines.append(f'- First: {esc.first_ts}')
        lines.append(f'- Last:  {esc.last_ts}')
    lines.append('')

    lines.append('## Landings in window')
    if inputs.landings_count is None:
        lines.append(
            '_unavailable: landings could not be read (runs.db or git); '
            'the orchestrator log names why_'
        )
    else:
        lines.append(f'{inputs.landings_count}')
    lines.append('')

    # Cost
    cs = inputs.cost_stats
    lines.append('## Cost')
    lines.append(f'- Watcher (window):  ${cs.watcher_cost_in_window:.2f}')
    lines.append(f'- Total   (window):  ${cs.total_cost_in_window:.2f}')
    lines.append(f'- Watcher (24h):     ${cs.watcher_cost_24h:.2f}')
    lines.append(f'- Total   (24h):     ${cs.total_cost_24h:.2f}')
    lines.append('')

    # Parked tasks
    lines.append('## Parked tasks')
    lines.append(f'- Live parked:    {inputs.parked_live}')
    lines.append(f'- Window churn:   {inputs.parked_window_churn}')
    lines.append('')

    # EWA
    tripped_marker = ' — **TRIPPED**' if inputs.tripped else ''
    lines.append('## EWA')
    lines.append(
        f'- Value / threshold: {inputs.ewa_value:.4f} / {inputs.ewa_threshold:.4f}'
        f'{tripped_marker}'
    )
    # Task 4559: make the gate/numerator split legible.  Reading a trip digest
    # without these two figures cannot distinguish a burst of new escalations
    # from a cleanup sweep of old ones.
    lines.append(f'- Submissions in step (EWA numerator): {inputs.submissions_in_step}')
    lines.append(
        f'- Lifecycle events in step (digest gate): {inputs.lifecycle_events_in_step}'
    )
    lines.append(f'- {DONE_RUNS_LABEL}, the EWA denominator: {inputs.done_count}')
    share = inputs.escalation_stats.dominant_category()
    lines.append(f'- Dominant escalation category: {share if share is not None else "none"}')
    lines.append('')

    lines.extend(_paused_waiting_lines(inputs.pause_visibility))

    # Anomalies
    lines.append('## Anomalies')
    active = [name for name, val in sorted(inputs.anomaly_flags.items()) if val]
    if active:
        for name in active:
            lines.append(f'- {name}')
    else:
        lines.append('_none_')
    lines.append('')

    # Cross-escalation patterns
    lines.append('## Cross-escalation patterns')
    if inputs.watcher_clusters:
        for cluster in inputs.watcher_clusters:
            lines.append(f'- {cluster}')
    else:
        lines.append('none detected')
    lines.append('')

    # Dry-run proposals
    lines.append('## Dry-run proposals')
    if inputs.dry_run_proposals:
        for proposal in inputs.dry_run_proposals:
            lines.append(f'- {proposal}')
    else:
        lines.append('none queued')
    lines.append('')

    # Per-(model×role) rollup (task 2534 δ, boundary test 12)
    rollup = inputs.model_role_rollup
    lines.append('## Per-(model×role) rollup')
    if rollup.rows:
        lines.append(
            f'| model | role | invocations | done% | blocked% | cap-hit% | {PER_DONE_RUN_LABEL} |'
        )
        lines.append('|-------|------|--------------|-------|----------|----------|--------|')
        for row in sorted(rollup.rows, key=lambda r: (r.model, r.role)):
            cost_per_done_str = (
                f'${row.cost_per_done:.2f}' if row.cost_per_done is not None else '—'
            )
            lines.append(
                f'| {row.model} | {row.role} | {row.invocation_count} | '
                f'{row.done_rate * 100:.1f}% | {row.blocked_rate * 100:.1f}% | '
                f'{row.cap_hit_rate * 100:.1f}% | {cost_per_done_str} |'
            )
    else:
        lines.append('_none_')
    lines.append('')
    lines.append('### Turn-cap saturation (per role)')
    if rollup.turn_cap_saturation:
        for role, saturation in sorted(rollup.turn_cap_saturation.items()):
            saturation_str = f'{saturation * 100:.1f}%' if saturation is not None else 'n/a'
            lines.append(f'- {role}: {saturation_str}')
    else:
        lines.append('_none_')
    lines.append('')

    lines.extend(_render_chain_telemetry_section(inputs.chain_telemetry))

    # Stale lane assignments (leaf γ, task 2891) — non-terminal warm-lane
    # records idle past lane_stale_report_days; surfaced for operator attention,
    # never auto-reclaimed (WIP-preserving invariant).
    lines.append('## Stale lane assignments')
    if inputs.stale_lane_census:
        for line in inputs.stale_lane_census:
            lines.append(f'- {line}')
    else:
        lines.append('_none_')
    lines.append('')

    lines.extend(_lane_record_divergence_lines(inputs.lane_record_divergence))

    return '\n'.join(lines)


def _lane_record_divergence_lines(
    divergences: tuple[LaneDivergence, ...] | None,
) -> list[str]:
    lines = [f'## Lane record divergence ({LANE_RECORD_DIVERGENCE})']
    if divergences is None:
        lines.append('_unavailable: durable lane records could not be read_')
    elif not divergences:
        lines.append('_none_')
    else:
        lines.extend(f'- {d.render()}' for d in divergences)
    lines.append('')
    return lines


def _render_chain_telemetry_section(telemetry: ChainTelemetry) -> list[str]:
    lines = ['## Deep merge-ahead chains']
    if telemetry.chain_items_histogram:
        lines.append('| chain items | verifies | passed | pass rate |')
        lines.append('|-------------|----------|--------|-----------|')
        for chain_items, bucket in sorted(telemetry.chain_items_histogram.items()):
            rate = bucket.rate
            rate_str = f'{rate * 100:.1f}%' if rate is not None else 'n/a'
            lines.append(f'| {chain_items} | {bucket.total} | {bucket.passed} | {rate_str} |')
    else:
        lines.append('_none_')
    per_verify = telemetry.items_landed_per_deep_verify
    lines.append(
        f'- Items landed per deep verify: {per_verify:.2f}'
        if per_verify is not None else '- Items landed per deep verify: n/a'
    )
    fail_rate = telemetry.deep_fail_rate
    lines.append(
        f'- Deep-fail rate: {fail_rate * 100:.1f}% '
        f'({telemetry.deep_failures}/{telemetry.deep_verifies})'
        if fail_rate is not None else '- Deep-fail rate: n/a'
    )
    lines.append(f'- Excluded legacy depth>=2 events: {telemetry.excluded_legacy_depth}')
    lines.append('')
    return lines


# ---------------------------------------------------------------------------
# write_digest_entry — atomic file write, never raises
# ---------------------------------------------------------------------------


@dataclass
class DigestResult:
    """Return value from write_digest_entry.

    path is None when the write failed (fail-open — log warning, no raise).
    """

    path: Path | None
    tripped: bool
    ewa_value: float


def write_digest_entry(digest_dir: Path, inputs: DigestInputs) -> DigestResult:
    """Write a digest markdown file to digest_dir and return a DigestResult.

    - mkdir(parents=True, exist_ok=True) so the dir is auto-created.
    - File named digest-<YYYYMMDDTHHmmSS_ffffff>.md — microsecond suffix
      prevents collisions on rapid back-to-back calls.
    - Written atomically via a tmp file + rename so a partial write is never
      left behind.
    - NEVER raises: any exception logs a warning and returns
      DigestResult(path=None, tripped=inputs.tripped, ewa_value=inputs.ewa_value).

    Task 1327 AFK hardening.
    """
    try:
        digest_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%f')
        filename = f'digest-{ts}.md'
        target = digest_dir / filename
        # Atomic write: tmp → rename
        tmp = digest_dir / f'.tmp-{filename}'
        markdown = render_digest_markdown(inputs)
        tmp.write_text(markdown, encoding='utf-8')
        tmp.rename(target)
        return DigestResult(path=target, tripped=inputs.tripped, ewa_value=inputs.ewa_value)
    except Exception:
        logger.warning('write_digest_entry: failed to write digest (fail-open)', exc_info=True)
        return DigestResult(path=None, tripped=inputs.tripped, ewa_value=inputs.ewa_value)
