"""Ticket persistence store for two-phase add_task submit/resolve flow.

Tickets survive fused-memory restarts via SQLite (sibling DB to reconciliation.db).

Two statuses are non-terminal. ``pending`` is queued for, or in, curation.
``awaiting_curation`` is parked: the curator could not judge the submission,
so it waits for its ``next_attempt_at`` and the ticket janitor requeues it to
``pending``. ``attempts`` counts its deferrals and ``defer_reason`` holds the
:class:`DeferReason` of the latest one, which says why it could not.
``reason_attempts`` counts the consecutive deferrals for that reason, the
streak that began at ``reason_first_deferred_at`` and last deferred at
``last_deferred_at``; ``first_deferred_at`` is the ticket's first deferral for
any reason, and ``last_defer_error`` is the latest deferral's scrubbed error.
All of them survive the requeue. A parked ticket has no terminal bound: it
waits for a verdict.

A resolved row's ``model_verdict`` records that a model verdict put it where it
landed; a ``created`` row's ``fail_open_mode`` records the :class:`FailOpenMode`
of a create that no curator verdict stands behind.

A ``pending`` row whose worker is gone (a restart, or a dead worker) is
recovered by one rule: one already deferred (``attempts > 0``) is re-parked,
due now; one never deferred is failed. A restart also makes every parked row
due now.

A second table, ``dedup_outage_filings``, holds the ticket janitor's last
dedup-outage filing per project (:class:`DedupOutageFiling`), so a restart
cannot re-file what it already reported.
"""

from __future__ import annotations

import json
import logging
import secrets
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final

import aiosqlite
from shared.async_sqlite_base import (
    AtomicConnection,
    CheckpointResult,
    apply_full_durability_pragmas,
    connect_daemon,
)
from shared.sqlite_column_migration import add_column_if_missing
from shared.task_submit import TICKET_ID_PREFIX

from fused_memory.middleware.curation_deferral import (
    BacklogKind,
    DeferReason,
    deferral_justification,
    scrub_defer_error,
)

if TYPE_CHECKING:
    from fused_memory.middleware.curation_deferral import CurationRetryPolicy

class TicketStatus(StrEnum):
    PENDING = 'pending'
    AWAITING_CURATION = 'awaiting_curation'
    CREATED = 'created'
    COMBINED = 'combined'
    REFUSED = 'refused'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


OPEN_TICKET_STATUSES: Final = frozenset({TicketStatus.PENDING, TicketStatus.AWAITING_CURATION})
TERMINAL_TICKET_STATUSES: Final = frozenset(TicketStatus) - OPEN_TICKET_STATUSES
TASK_LANDED_STATUSES: Final = (TicketStatus.CREATED, TicketStatus.COMBINED)


class FailOpenMode(StrEnum):
    """How a created ticket came to exist with no curator verdict behind it.

    ``NO_CURATOR_DECISION`` is a submission with no title: a live curator cannot
    read it, so it is never asked to judge, and nothing dedupes it.
    """

    ZERO_OUTPUT_HANG = 'zero-output-hang'
    DEGRADED_DECISION = 'degraded-decision'
    NO_CURATOR_DECISION = 'no-curator-decision'
    CURATOR_UNAVAILABLE = 'curator-unavailable'


class ResolveReason(StrEnum):
    """A reason resolve_ticket answers with that no ticket row carries."""

    WAIT_TIMEOUT = 'wait_timeout'
    WAIT_INTERRUPTED = 'wait_interrupted'
    STORE_UNAVAILABLE = 'store_unavailable'
    UNKNOWN_TICKET = 'unknown_ticket'
    STORE_NOT_CONFIGURED = 'ticket_store not configured'


@dataclass(frozen=True)
class DedupHealth:
    """One project's curator verdicts over a window (see :meth:`TicketStore.dedup_health`).

    ``fail_open`` counts the created tickets with no curator verdict behind
    them, and ``fail_open_modes`` names their :class:`FailOpenMode` families.
    """

    resolved: int
    combined: int
    fail_open: int
    fail_open_modes: frozenset[FailOpenMode]
    last_model_combine_at: datetime | None
    median_resolve_seconds: float | None
    top_create_reasons: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class DedupOutageFiling:
    """The janitor's durable memory of the dedup-outage signature it last reported for a project."""

    filed_at: datetime
    fail_open_modes: frozenset[FailOpenMode]
    escalation_id: str

    def __post_init__(self) -> None:
        if self.filed_at.tzinfo is None or self.filed_at.utcoffset() is None:
            raise ValueError(
                f'DedupOutageFiling.filed_at must be timezone-aware, got naive '
                f'{self.filed_at.isoformat()} for {self.escalation_id}'
            )
        if not self.fail_open_modes:
            raise ValueError(
                f'DedupOutageFiling.fail_open_modes must name at least one fail-open mode, '
                f'got none for {self.escalation_id}: only a fail-open signature is ever filed'
            )


@dataclass(frozen=True)
class CurationBacklog:
    """One project's parked tickets of one reason and kind (see :meth:`TicketStore.summarise_awaiting_curation`).

    ``curated_meanwhile`` counts the distinct other tickets of the project that
    resolved where a model verdict put them while some member kept failing.
    """

    project_id: str
    defer_reason: DeferReason
    kind: BacklogKind
    count: int
    oldest_created_at: str
    max_attempts: int
    max_reason_attempts: int
    curated_meanwhile: int


@dataclass(frozen=True)
class OrphanedPendingRecovery:
    """What recovering a gone worker's ``pending`` rows did to each of them."""

    failed_ids: tuple[str, ...]
    reparked_ids: tuple[str, ...]


# Crockford Base32 alphabet — omits I, L, O, U to reduce transcription errors.
_CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'


def _new_ticket_id() -> str:
    """Return a ``tkt_``-prefixed, lexicographically time-ordered ticket id.

    Composition: upper 6 bytes of ``time.time_ns()`` (big-endian, ~65 µs
    resolution) concatenated with 10 bytes of ``secrets.token_bytes``.
    The 16-byte payload is Crockford-base32 encoded into 26 characters.
    Total length: 4 (prefix) + 26 = 30 characters.
    """
    # Upper 6 bytes of the nanosecond timestamp give ~65 µs resolution and
    # sort correctly for hundreds of years without wrapping.
    ts = time.time_ns().to_bytes(8, 'big')[:6]
    rand = secrets.token_bytes(10)
    raw = ts + rand  # 16 bytes = 128 bits

    # Encode 128 bits into 26 Crockford-base32 chars (5 bits each, MSB first).
    n = int.from_bytes(raw, 'big')
    chars: list[str] = []
    for _ in range(26):
        chars.append(_CROCKFORD[n & 0x1F])
        n >>= 5
    return TICKET_ID_PREFIX + ''.join(reversed(chars))

logger = logging.getLogger(__name__)

# Table creation runs first; index creation runs after the in-place
# ``escalated_at`` migration so legacy DBs (without the column) don't trip
# the ``ix_tickets_status_escalated`` reference during schema bootstrap.
TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id   TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL,
    candidate_json TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT '{TicketStatus.PENDING.value}',
    task_id     TEXT,
    reason      TEXT,
    result_json TEXT,
    created_at  TEXT NOT NULL,
    resolved_at TEXT,
    expires_at  TEXT NOT NULL,
    escalated_at TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT,
    defer_reason TEXT,
    last_defer_error TEXT,
    reason_attempts INTEGER NOT NULL DEFAULT 0,
    reason_first_deferred_at TEXT,
    last_deferred_at TEXT,
    first_deferred_at TEXT,
    model_verdict INTEGER NOT NULL DEFAULT 0,
    fail_open_mode TEXT
);

CREATE TABLE IF NOT EXISTS dedup_outage_filings (
    project_id      TEXT PRIMARY KEY,
    filed_at        TEXT NOT NULL,
    fail_open_modes TEXT NOT NULL,
    escalation_id   TEXT NOT NULL
);
"""

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS ix_tickets_project_status
    ON tickets (project_id, status);

CREATE INDEX IF NOT EXISTS ix_tickets_status_created
    ON tickets (status, created_at);

CREATE INDEX IF NOT EXISTS ix_tickets_status_escalated
    ON tickets (status, escalated_at);

CREATE INDEX IF NOT EXISTS ix_tickets_project_status_resolved
    ON tickets (project_id, status, resolved_at);

CREATE INDEX IF NOT EXISTS ix_tickets_status_next_attempt
    ON tickets (status, next_attempt_at);
"""

# The window read behind :meth:`TicketStore.dedup_health`. It runs once a
# janitor tick per project, so ``ix_tickets_project_status_resolved`` keeps
# its cost bounded by the window rather than by the unpruned table.
DEDUP_HEALTH_SQL = f"""
SELECT status, reason, created_at, resolved_at, fail_open_mode, model_verdict FROM tickets
WHERE project_id = ? AND status IN ({', '.join('?' * len(TASK_LANDED_STATUSES))})
  AND resolved_at IS NOT NULL AND resolved_at >= ?
"""

# A ticket ``other`` resolved where a model verdict put it while parked ticket
# ``parked`` kept failing: strictly between the first and the latest deferral
# of its current reason streak, or of its whole parked history when that streak
# is a single deferral and so spans no time. A legacy row's NULL window matches
# nothing.
_LANDED_PARAMS: Final = {f'landed_{i}': status for i, status in enumerate(TASK_LANDED_STATUSES)}
_CURATED_WHILE_FAILING_SQL = f"""
    other.project_id = parked.project_id
    AND other.status IN ({', '.join(f':{name}' for name in _LANDED_PARAMS)})
    AND other.model_verdict = 1
    AND other.resolved_at > CASE WHEN parked.reason_attempts > 1
                                 THEN parked.reason_first_deferred_at
                                 ELSE parked.first_deferred_at END
    AND other.resolved_at < parked.last_deferred_at
"""

# Every parked ticket with its ``curated_meanwhile`` count and the
# :class:`BacklogKind` it implies. Its subquery walks
# ``ix_tickets_project_status_resolved``.
_CLASSIFIED_PARKED_SQL = f"""
WITH counted AS (
    SELECT parked.*,
           (SELECT COUNT(*) FROM tickets AS other WHERE {_CURATED_WHILE_FAILING_SQL})
               AS curated_meanwhile
    FROM tickets AS parked WHERE parked.status = :parked
),
classified AS (
    SELECT counted.*,
           CASE WHEN curated_meanwhile > 0 THEN :others_curated ELSE :nothing_curated END AS kind
    FROM counted
)
"""

_CLASSIFIED_PARKED_PARAMS: Final = {
    'parked': TicketStatus.AWAITING_CURATION,
    'others_curated': BacklogKind.OTHERS_CURATED,
    'nothing_curated': BacklogKind.NOTHING_CURATED,
    **_LANDED_PARAMS,
}

# Back-compat alias — third-party code (and old tests) imported SCHEMA_SQL
# directly. Keep the symbol exporting the combined script.
SCHEMA_SQL = TABLE_SQL + INDEX_SQL


_CURATION_COLUMNS: Final = {
    'attempts': 'INTEGER NOT NULL DEFAULT 0',
    'next_attempt_at': 'TEXT',
    'defer_reason': 'TEXT',
    'last_defer_error': 'TEXT',
    'reason_attempts': 'INTEGER NOT NULL DEFAULT 0',
    'reason_first_deferred_at': 'TEXT',
    'last_deferred_at': 'TEXT',
    'first_deferred_at': 'TEXT',
    'model_verdict': 'INTEGER NOT NULL DEFAULT 0',
    'fail_open_mode': 'TEXT',
}


def _placeholders(values: tuple[str, ...]) -> str:
    return ', '.join('?' * len(values))


def _utc_iso(moment: datetime) -> str:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f'expected a timezone-aware datetime, got naive {moment.isoformat()}')
    return moment.astimezone(UTC).isoformat()


async def _recover_orphaned_pending(
    db: aiosqlite.Connection, *, reason: str, project_id: str | None = None,
) -> OrphanedPendingRecovery:
    """Re-park every deferred ``pending`` row, due now; fail the rest with *reason*.

    Runs inside the caller's write unit. *project_id* None covers every project.
    """
    scope_sql, scope_params = ('', ()) if project_id is None else (' AND project_id = ?', (project_id,))
    rows = await db.execute_fetchall(
        f'SELECT ticket_id, attempts FROM tickets WHERE status = ?{scope_sql} '
        'ORDER BY created_at, ticket_id',
        (TicketStatus.PENDING, *scope_params),
    )
    reparked_ids = tuple(row['ticket_id'] for row in rows if row['attempts'] > 0)
    failed_ids = tuple(row['ticket_id'] for row in rows if row['attempts'] == 0)
    await db.execute(
        f"""
        UPDATE tickets SET status = ?, next_attempt_at = NULL
        WHERE status = ? AND attempts > 0{scope_sql}
        """,
        (TicketStatus.AWAITING_CURATION, TicketStatus.PENDING, *scope_params),
    )
    await db.execute(
        f"""
        UPDATE tickets SET status = ?, reason = ?, resolved_at = ?
        WHERE status = ? AND attempts = 0{scope_sql}
        """,
        (
            TicketStatus.FAILED, reason, datetime.now(UTC).isoformat(),
            TicketStatus.PENDING, *scope_params,
        ),
    )
    return OrphanedPendingRecovery(failed_ids=failed_ids, reparked_ids=reparked_ids)


class TicketStore:
    """SQLite-backed store for two-phase add_task tickets."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._access: AtomicConnection | None = None

    async def initialize(self) -> None:
        """Open the SQLite connection and create the schema.

        Idempotent at both the connection level and the schema level:

        * **Connection-level** — if the store is already open (e.g. from a
          prior ``initialize()`` or a reconnect-via-reinit pattern), the
          existing connection is closed first via :meth:`close` (which also
          checkpoints the WAL and nulls ``self._access``) before a fresh one is
          opened.  This prevents orphaning the aiosqlite worker thread, which
          would otherwise raise ``"Event loop is closed"`` on GC (tasks 1560,
          1562).

        * **Schema-level** — ``CREATE TABLE IF NOT EXISTS`` and
          ``CREATE INDEX IF NOT EXISTS`` make repeated calls safe on an
          already-initialised database.
        """
        if self._access is not None:
            # Idempotent / reconnect-safe: close (checkpoint WAL + close +
            # null out) any prior connection before reassigning.  Orphaning it
            # leaks the aiosqlite worker thread and raises "Event loop is
            # closed" on GC (tasks 1560, 1562).
            await self.close()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await connect_daemon(str(self._db_path))
        conn.row_factory = aiosqlite.Row
        await apply_full_durability_pragmas(conn, busy_timeout_ms=5000)
        self._access = AtomicConnection(conn)
        # Tables first, then in-place migrate, then indexes — the
        # escalated_at index references the column added by the migration.
        async with self._access.write() as db:
            await db.executescript(TABLE_SQL)
        await self._migrate_add_escalated_at()
        await self._migrate_add_curation_columns()
        async with self._access.write() as db:
            await db.executescript(INDEX_SQL)
        logger.info('TicketStore initialized at %s', self._db_path)

    async def _migrate_add_escalated_at(self) -> None:
        """Add the ``escalated_at`` column to existing DBs that pre-date it.

        ``CREATE TABLE IF NOT EXISTS`` is a no-op on existing tables, so the
        column needs an explicit ALTER for legacy DBs.
        """
        async with self._require_access().write() as db:
            added = await add_column_if_missing(db, 'tickets', 'escalated_at', 'TEXT')
        if added:
            logger.info('TicketStore: migrated tickets table — added escalated_at column')

    async def _migrate_add_curation_columns(self) -> None:
        async with self._require_access().write() as db:
            added = [
                column
                for column, column_ddl in _CURATION_COLUMNS.items()
                if await add_column_if_missing(db, 'tickets', column, column_ddl)
            ]
        if added:
            logger.info('TicketStore: migrated tickets table — added %s', ', '.join(added))

    def _require_access(self) -> AtomicConnection:
        if self._access is None:
            raise RuntimeError('TicketStore not initialized — call initialize() first')
        return self._access

    async def submit(
        self,
        project_id: str,
        candidate_json: str,
    ) -> str:
        """Insert a new pending ticket and return its ticket_id.

        ``expires_at`` is written as a far-future placeholder. The wall-clock
        TTL janitor was retired in favour of a worker-liveness reaper (see
        :class:`TicketJanitor.tick`); the column stays NOT NULL for schema
        back-compat and the value is no longer load-bearing.
        """
        ticket_id = _new_ticket_id()
        now = datetime.now(UTC)
        # Advisory placeholder; reaper is worker-liveness based, not TTL.
        expires_at = now + timedelta(days=365)
        async with self._require_access().write() as db:
            await db.execute(
                """
                INSERT INTO tickets
                    (ticket_id, project_id, candidate_json, status, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id, project_id, candidate_json, TicketStatus.PENDING,
                    now.isoformat(), expires_at.isoformat(),
                ),
            )
        return ticket_id

    async def mark_resolved(
        self,
        ticket_id: str,
        *,
        status: str,
        task_id: str | None = None,
        reason: str | None = None,
        result_json: str | None = None,
        from_statuses: tuple[str, ...] = (TicketStatus.PENDING,),
        model_verdict: bool = False,
        fail_open_mode: FailOpenMode | None = None,
    ) -> bool:
        """Update the ticket to a terminal status.

        Only updates a row whose status is one of *from_statuses*; a
        double-resolve attempt returns ``False`` without clobbering the
        existing terminal data. *model_verdict* records that the ticket landed
        where a model verdict put it, so only a ``TASK_LANDED_STATUSES``
        resolve may set it. *fail_open_mode* records how a ``created`` ticket
        came to exist with no curator verdict behind it, so only a ``created``
        resolve without a model verdict may set it.
        """
        if not from_statuses:
            raise ValueError('mark_resolved needs at least one status to resolve from')
        if model_verdict and status not in TASK_LANDED_STATUSES:
            raise ValueError(
                f'mark_resolved: model_verdict may be set only on a '
                f'{"/".join(TASK_LANDED_STATUSES)} resolve, got ticket {ticket_id} '
                f'model_verdict={model_verdict!r} status={str(status)!r}'
            )
        if fail_open_mode is not None and status != TicketStatus.CREATED:
            raise ValueError(
                f'mark_resolved: fail_open_mode may be set only on a '
                f'{TicketStatus.CREATED} resolve, got ticket {ticket_id} '
                f'fail_open_mode={str(fail_open_mode)!r} status={str(status)!r}'
            )
        if fail_open_mode is not None and model_verdict:
            raise ValueError(
                f'mark_resolved: a fail-open create has no model verdict behind it, got ticket '
                f'{ticket_id} fail_open_mode={str(fail_open_mode)!r} model_verdict={model_verdict!r}'
            )
        now = datetime.now(UTC).isoformat()
        async with self._require_access().write() as db:
            cursor = await db.execute(
                f"""
                UPDATE tickets
                SET status = ?, task_id = ?, reason = ?, result_json = ?, resolved_at = ?,
                    next_attempt_at = NULL, model_verdict = ?, fail_open_mode = ?
                WHERE ticket_id = ? AND status IN ({_placeholders(from_statuses)})
                """,
                (
                    status, task_id, reason, result_json, now, int(model_verdict),
                    None if fail_open_mode is None else fail_open_mode.value,
                    ticket_id, *from_statuses,
                ),
            )
            if cursor.rowcount == 0:
                logger.warning(
                    'mark_resolved: ticket %s not in %s (double-resolve or unknown)',
                    ticket_id, '/'.join(from_statuses),
                )
                return False
        return True

    async def mark_awaiting_curation(
        self,
        ticket_id: str,
        *,
        reason: DeferReason,
        policy: CurationRetryPolicy,
        error: str | None = None,
        now: datetime | None = None,
    ) -> int | None:
        """Park a ``pending`` ticket the curator could not judge, for *reason*, having hit *error*.

        Extends the ticket's reason streak when its latest deferral was for
        *reason* too, and otherwise starts a new one at *now*.

        Returns the ticket's new ``attempts``, or ``None`` when the row is not
        ``pending`` (unknown, cancelled, resolved, or already parked).
        """
        now = datetime.now(UTC) if now is None else now
        deferred_at = _utc_iso(now)
        async with self._require_access().write() as db:
            row = next(iter(await db.execute_fetchall(
                """
                SELECT attempts, defer_reason, reason_attempts, reason_first_deferred_at
                FROM tickets WHERE ticket_id = ? AND status = ?
                """,
                (ticket_id, TicketStatus.PENDING),
            )), None)
            if row is None:
                return None
            attempts = row['attempts'] + 1
            if row['defer_reason'] == reason.value and row['reason_attempts'] > 0:
                reason_attempts = row['reason_attempts'] + 1
                reason_first_deferred_at = row['reason_first_deferred_at']
            else:
                reason_attempts, reason_first_deferred_at = 1, deferred_at
            next_attempt_at = policy.next_attempt_at(attempts=attempts, now=now)
            await db.execute(
                """
                UPDATE tickets
                SET status = ?, attempts = ?, next_attempt_at = ?, defer_reason = ?, reason = ?,
                    last_defer_error = ?, reason_attempts = ?, reason_first_deferred_at = ?,
                    last_deferred_at = ?, first_deferred_at = COALESCE(first_deferred_at, ?)
                WHERE ticket_id = ? AND status = ?
                """,
                (
                    TicketStatus.AWAITING_CURATION, attempts, _utc_iso(next_attempt_at),
                    reason.value, deferral_justification(reason),
                    scrub_defer_error(error), reason_attempts, reason_first_deferred_at,
                    deferred_at, deferred_at,
                    ticket_id, TicketStatus.PENDING,
                ),
            )
        return attempts

    async def requeue_awaiting_curation(self, ticket_id: str) -> bool:
        """Hand a parked ticket back to curation: ``awaiting_curation`` → ``pending``.

        Keeps ``attempts``. Returns ``False``, changing nothing, when the row is
        not parked, so a second requeue of one ticket is a no-op.
        """
        async with self._require_access().write() as db:
            cursor = await db.execute(
                """
                UPDATE tickets SET status = ?, next_attempt_at = NULL
                WHERE ticket_id = ? AND status = ?
                """,
                (TicketStatus.PENDING, ticket_id, TicketStatus.AWAITING_CURATION),
            )
        return cursor.rowcount == 1

    async def fetch_due_awaiting_curation(self, *, now: datetime, limit: int) -> list[dict]:
        """Return parked tickets due at *now*, oldest ``created_at`` first.

        A NULL ``next_attempt_at`` is due at once.
        """
        rows = await self._require_access().read_all(
            """
            SELECT * FROM tickets
            WHERE status = ? AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
            ORDER BY created_at, ticket_id
            LIMIT ?
            """,
            (TicketStatus.AWAITING_CURATION, _utc_iso(now), limit),
        )
        return [dict(r) for r in rows]

    async def summarise_awaiting_curation(self) -> list[CurationBacklog]:
        """Return the parked-ticket backlog per ``(project_id, defer_reason, kind)``, in that order.

        A parked ticket is :attr:`BacklogKind.OTHERS_CURATED` when some other
        ticket of its project resolved where a model verdict put it strictly
        inside its current reason streak (its whole parked history when that
        streak is one deferral), and :attr:`BacklogKind.NOTHING_CURATED`
        otherwise.
        """
        rows = await self._require_access().read_all(
            f"""
            {_CLASSIFIED_PARKED_SQL}
            SELECT parked.project_id, parked.defer_reason, parked.kind,
                   COUNT(DISTINCT parked.ticket_id) AS count,
                   MIN(parked.created_at) AS oldest_created_at,
                   MAX(parked.attempts) AS max_attempts,
                   MAX(parked.reason_attempts) AS max_reason_attempts,
                   COUNT(DISTINCT other.ticket_id) AS curated_meanwhile
            FROM classified AS parked
            LEFT JOIN tickets AS other ON {_CURATED_WHILE_FAILING_SQL}
            GROUP BY parked.project_id, parked.defer_reason, parked.kind
            ORDER BY parked.project_id, parked.defer_reason, parked.kind
            """,
            _CLASSIFIED_PARKED_PARAMS,
        )
        return [
            CurationBacklog(
                project_id=row['project_id'],
                defer_reason=DeferReason(row['defer_reason']),
                kind=BacklogKind(row['kind']),
                count=row['count'],
                oldest_created_at=row['oldest_created_at'],
                max_attempts=row['max_attempts'],
                max_reason_attempts=row['max_reason_attempts'],
                curated_meanwhile=row['curated_meanwhile'],
            )
            for row in rows
        ]

    async def oldest_awaiting_curation(
        self, project_id: str, *, defer_reason: DeferReason, kind: BacklogKind, limit: int,
    ) -> list[dict]:
        """Return the project's tickets parked for *defer_reason* of *kind*, oldest ``created_at`` first.

        Each row carries its own ``curated_meanwhile`` count.
        """
        rows = await self._require_access().read_all(
            f"""
            {_CLASSIFIED_PARKED_SQL}
            SELECT * FROM classified
            WHERE project_id = :project_id AND defer_reason = :defer_reason AND kind = :kind
            ORDER BY created_at, ticket_id
            LIMIT :limit
            """,
            {
                **_CLASSIFIED_PARKED_PARAMS,
                'project_id': project_id,
                'defer_reason': defer_reason.value,
                'kind': kind.value,
                'limit': limit,
            },
        )
        return [dict(r) for r in rows]

    async def flush_pending_on_startup(self) -> int:
        """Recover the tickets a previous server run left non-terminal.

        Called once at startup. Every parked row becomes due now, and every
        ``pending`` row is recovered by the module's one rule, failing as
        ``server_restart``. Returns the number of rows failed.
        """
        async with self._require_access().write() as db:
            await db.execute(
                'UPDATE tickets SET next_attempt_at = NULL WHERE status = ?',
                (TicketStatus.AWAITING_CURATION,),
            )
            recovery = await _recover_orphaned_pending(db, reason='server_restart')
        logger.info(
            'flush_pending_on_startup: failed %d pending ticket(s), re-parked %d',
            len(recovery.failed_ids), len(recovery.reparked_ids),
        )
        return len(recovery.failed_ids)

    async def get(self, ticket_id: str) -> dict | None:
        """Return the ticket row as a plain dict, or None if not found."""
        row = await self._require_access().read_one(
            'SELECT * FROM tickets WHERE ticket_id = ?', (ticket_id,)
        )
        if row is None:
            return None
        return dict(row)

    async def list_projects_with_pending(self) -> list[str]:
        """Return distinct ``project_id``s that currently have pending tickets.

        Used by :class:`TicketJanitor` to drive the worker-liveness reaper —
        for each project with pending rows, the janitor asks an injected
        liveness probe whether the per-project worker is still alive; dead
        workers' rows get terminalised as ``failed/worker_dead``.
        """
        rows = await self._require_access().read_all(
            'SELECT DISTINCT project_id FROM tickets WHERE status = ?', (TicketStatus.PENDING,),
        )
        return [row['project_id'] for row in rows]

    async def recover_pending_for_dead_worker(
        self, project_id: str, *, reason: str,
    ) -> OrphanedPendingRecovery:
        """Recover every ``pending`` ticket of a project whose curator worker is gone.

        The module's one rule: a deferred row is re-parked due now, the rest
        fail with *reason*. The read and the writes run in ONE write unit, so
        the returned ids exactly match the rows this call changed.
        """
        async with self._require_access().write() as db:
            return await _recover_orphaned_pending(db, reason=reason, project_id=project_id)

    async def list_tickets(
        self,
        project_id: str,
        *,
        status: str | None = None,
        since: datetime | None = None,
        limit: int = 500,
    ) -> list[dict]:
        """Return tickets for a project, newest-first, optionally filtered.

        ``status`` matches a :class:`TicketStatus` value. A ``refused`` row is
        terminal and has a NULL ``task_id`` — a deterministic guard rejected
        the candidate and no task was created. ``since`` filters by
        ``created_at``.
        Default window when ``since`` is None: last 7 days.
        """
        if since is None:
            since = datetime.now(UTC) - timedelta(days=7)
        sql_parts = [
            'SELECT * FROM tickets',
            'WHERE project_id = ? AND created_at >= ?',
        ]
        params: list = [project_id, since.isoformat()]
        if status is not None:
            sql_parts.append('AND status = ?')
            params.append(status)
        sql_parts.append('ORDER BY created_at DESC LIMIT ?')
        params.append(limit)
        rows = await self._require_access().read_all(' '.join(sql_parts), tuple(params))
        return [dict(r) for r in rows]

    async def dedup_health(self, project_id: str, *, since: datetime) -> DedupHealth:
        """Summarise ``created`` / ``combined`` verdicts resolved at or after *since*.

        ``fail_open`` and ``fail_open_modes`` come from the rows'
        ``fail_open_mode``; ``last_model_combine_at`` is the newest
        ``resolved_at`` of a ``combined`` row a model verdict put there, so a
        deterministic combine (an idempotency hit, say) counts in ``combined``
        but never sets it.

        Latency is raw wall clock (``resolved_at - created_at``), so a verdict
        reached after parking counts its parked time. Pending and parked rows
        and ``failed`` / ``refused`` / ``cancelled`` rows are not curator dedup
        verdicts and are excluded. A NULL create reason counts as
        ``'(unrecorded)'``.
        """
        rows = await self._require_access().read_all(
            DEDUP_HEALTH_SQL,
            (project_id, *TASK_LANDED_STATUSES, since.isoformat()),
        )
        fail_open_modes = [
            FailOpenMode(row['fail_open_mode']) for row in rows if row['fail_open_mode'] is not None
        ]
        model_combine_times = [
            datetime.fromisoformat(row['resolved_at'])
            for row in rows
            if row['status'] == TicketStatus.COMBINED and row['model_verdict'] == 1
        ]
        latencies = [
            (
                datetime.fromisoformat(row['resolved_at'])
                - datetime.fromisoformat(row['created_at'])
            ).total_seconds()
            for row in rows
        ]
        create_reasons = Counter(
            row['reason'] or '(unrecorded)' for row in rows if row['status'] == TicketStatus.CREATED
        )
        return DedupHealth(
            resolved=len(rows),
            combined=sum(1 for row in rows if row['status'] == TicketStatus.COMBINED),
            fail_open=len(fail_open_modes),
            fail_open_modes=frozenset(fail_open_modes),
            last_model_combine_at=max(model_combine_times, default=None),
            median_resolve_seconds=statistics.median(latencies) if latencies else None,
            top_create_reasons=tuple(create_reasons.most_common(5)),
        )

    async def record_dedup_outage_filing(self, project_id: str, filing: DedupOutageFiling) -> None:
        """Remember *filing* as the project's last dedup-outage filing, so a restart cannot re-file it."""
        async with self._require_access().write() as db:
            await db.execute(
                """
                INSERT INTO dedup_outage_filings (project_id, filed_at, fail_open_modes, escalation_id)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    filed_at = excluded.filed_at,
                    fail_open_modes = excluded.fail_open_modes,
                    escalation_id = excluded.escalation_id
                """,
                (
                    project_id, _utc_iso(filing.filed_at),
                    json.dumps(sorted(mode.value for mode in filing.fail_open_modes)),
                    filing.escalation_id,
                ),
            )

    async def last_dedup_outage_filing(self, project_id: str) -> DedupOutageFiling | None:
        """Return the project's last dedup-outage filing, the janitor's memory of what it reported."""
        row = await self._require_access().read_one(
            'SELECT filed_at, fail_open_modes, escalation_id FROM dedup_outage_filings '
            'WHERE project_id = ?',
            (project_id,),
        )
        if row is None:
            return None
        return DedupOutageFiling(
            filed_at=datetime.fromisoformat(row['filed_at']),
            fail_open_modes=frozenset(FailOpenMode(mode) for mode in json.loads(row['fail_open_modes'])),
            escalation_id=row['escalation_id'],
        )

    async def fetch_unescalated_failures(
        self,
        project_id: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Return failed tickets that the janitor has not yet reported.

        Selects ``status='failed'`` rows whose ``escalated_at`` is still NULL
        and whose ``reason`` is not ``idempotency_hit`` (idempotency-hits land
        as ``status='combined'`` so are already excluded by the status filter,
        but the explicit guard belts-and-braces against future renames). Rows
        are ordered by ``resolved_at`` so the oldest failure escalates first.

        ``status='refused'`` is DELIBERATELY excluded and must stay excluded.
        A refusal is a successful, intended outcome of an operator-authored
        policy (the cancelled-premise blocklist / recon premise registry) —
        not an error. Sweeping refusals into the janitor's failure path would
        page a steward every time the blocklist did its job, training
        operators to ignore the signal. Do not "fix" this omission — it is
        pinned by
        ``tests/test_ticket_store.py::test_fetch_unescalated_failures_never_returns_refused``,
        so broadening this predicate (e.g. to "all terminal non-created
        statuses") fails there rather than in production.

        Args:
            project_id: When set, restrict to a single project. Default None
                returns all projects (the janitor groups across projects).
            limit: Maximum rows per call (default 100). Aligns with
                ``curator.janitor.batch_limit``.
        """
        sql = (
            "SELECT * FROM tickets "
            "WHERE status = ? "
            "  AND escalated_at IS NULL "
            "  AND (reason IS NULL OR reason != 'idempotency_hit')"
        )
        params: tuple = (TicketStatus.FAILED,)
        if project_id is not None:
            sql += " AND project_id = ?"
            params = (*params, project_id)
        sql += " ORDER BY resolved_at LIMIT ?"
        params = (*params, limit)
        rows = await self._require_access().read_all(sql, params)
        return [dict(r) for r in rows]

    async def mark_escalated(self, ticket_ids: list[str] | tuple[str, ...]) -> int:
        """Bulk-stamp ``escalated_at`` on the given tickets.

        Returns the number of rows updated. Caller is expected to pass an
        already-deduped sequence of ticket ids; SQLite handles parameter
        expansion via ``?, ?, ...`` placeholders.
        """
        if not ticket_ids:
            return 0
        now = datetime.now(UTC).isoformat()
        placeholders = ','.join('?' * len(ticket_ids))
        async with self._require_access().write() as db:
            cursor = await db.execute(
                f"UPDATE tickets SET escalated_at = ? "
                f"WHERE ticket_id IN ({placeholders})",
                (now, *ticket_ids),
            )
        return cursor.rowcount

    async def close(self) -> None:
        """Close the underlying aiosqlite connection.

        Runs a final ``wal_checkpoint(TRUNCATE)`` so the next open sees an
        empty WAL and the main DB is fully up to date. Best-effort —
        failures don't block the close.
        """
        if self._access is not None:
            await self._access.close()
            self._access = None

    async def checkpoint(self) -> CheckpointResult:
        return await AtomicConnection.checkpoint_or_unavailable(self._access)
