"""Tests for the TicketStore SQLite persistence layer (two-phase add_task)."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from _fm_helpers import seed_resolved_ticket
from shared.async_sqlite_base import CheckpointResult
from test_daemon_connect_consolidation import assert_connection_thread_is_daemon

from fused_memory.middleware.curation_deferral import BacklogKind, CurationRetryPolicy, DeferReason
from fused_memory.middleware.ticket_store import (
    CurationBacklog,
    DedupOutageFiling,
    FailOpenMode,
    OrphanedPendingRecovery,
    TicketStatus,
    TicketStore,
    _new_ticket_id,
)


@pytest_asyncio.fixture
async def store(tmp_path):
    s = TicketStore(tmp_path / 'tickets.db')
    await s.initialize()
    yield s
    await s.close()


def _assert_connection_closed(conn) -> None:
    """Assert that an aiosqlite Connection is fully closed.

    Checks ``Connection._connection`` (set to ``None`` by ``close()``).
    Isolated here so the internal-attribute dependency lives in one place — a
    future aiosqlite rename only needs updating here (task 1560).
    """
    assert conn._connection is None, (
        'aiosqlite connection was not closed — its non-daemon worker thread '
        'stays alive and raises "Event loop is closed" on GC (task 1560)'
    )


@pytest.mark.asyncio
async def test_initialize_creates_schema_and_reinit_after_close_is_safe(tmp_path):
    """initialize() creates the tickets table; re-initializing after close() does not raise.

    Tests the init→close→init cycle (safe usage pattern).  Back-to-back
    initialize() without an intervening close() is not covered here because
    initialize() unconditionally opens a new connection, orphaning the previous
    one.  The production footgun is out of scope for task 1560 (flagged via
    escalate_info); tests exercise the safe pattern and guard against leaks.
    """
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    # task 1560: capture the first connection before the idempotent re-init;
    # initialize() unconditionally opens a new aiosqlite connection, orphaning
    # the previous one if not explicitly closed first.  The orphaned non-daemon
    # worker thread raises "Event loop is closed" on GC.
    first_db = store._require_access().connection
    # Close the first connection before the idempotent re-init so it is not
    # orphaned (task 1560: its non-daemon worker would otherwise leak).
    await store.close()
    # Second call must be idempotent (CREATE IF NOT EXISTS)
    await store.initialize()
    try:
        # Verify the table exists with the expected columns
        db = store._require_access().connection
        assert db is not None
        cursor = await db.execute("PRAGMA table_info(tickets)")
        rows = await cursor.fetchall()
        col_names = {row[1] for row in rows}

        expected_columns = {
            'ticket_id',
            'project_id',
            'candidate_json',
            'status',
            'task_id',
            'reason',
            'result_json',
            'created_at',
            'resolved_at',
            'expires_at',
            'escalated_at',
            'attempts',
            'next_attempt_at',
            'defer_reason',
            'last_defer_error',
            'reason_attempts',
            'reason_first_deferred_at',
            'last_deferred_at',
            'first_deferred_at',
            'model_verdict',
            'fail_open_mode',
        }
        assert expected_columns == col_names, (
            f"Missing columns: {expected_columns - col_names}; "
            f"Extra columns: {col_names - expected_columns}"
        )
    finally:
        await store.close()
    # task 1560: every connection this test opened must now be closed.
    assert first_db is not None, 'first_db should have been set after initialize()'
    _assert_connection_closed(first_db)
    assert await store.checkpoint() == CheckpointResult.unavailable(), 'the store must be closed after close() (task 1560)'


@pytest.mark.asyncio
async def test_double_initialize_without_close_is_idempotent_and_no_leak(tmp_path):
    """A second initialize() WITHOUT an intervening close() is safe and leaks no connection.

    Covers the back-to-back init→init path (task 1562).  After the second
    initialize():
    - The prior connection is CLOSED (not orphaned).
    - The new connection is a fresh, daemon-backed worker.
    - The store is fully usable through the new connection.

    This test is RED on current code because initialize() unconditionally opens a
    new connection, orphaning the prior one (task 1562).
    """
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    first_db = store._require_access().connection
    assert first_db is not None

    # Second initialize() WITHOUT an intervening close() — the idempotency path.
    store_second_db = None
    try:
        await store.initialize()
        store_second_db = store._require_access().connection

        # (a) A fresh connection was opened.
        assert store._require_access().connection is not first_db, (
            'the second initialize() should open a new connection'
        )

        # (b) RED ASSERTION: the prior connection must be closed, not orphaned.
        # On current code first_db._connection is still set → AssertionError.
        # Guarantees no "Event loop is closed" ResourceWarning on GC because
        # aiosqlite.Connection.__del__ early-returns when _connection is None.
        # NOTE: _assert_connection_closed() is the deterministic contract here —
        # aiosqlite sets ._connection = None synchronously in close()'s finally.
        # The worker thread exits asynchronously after the stop-future resolves,
        # so asserting thread.is_alive() races teardown and can flake on loaded
        # CI.  Thread death is best-effort; do not poll or assert it here
        # (amendment pass, suggestion 1).
        _assert_connection_closed(first_db)

        # (c) The NEW connection is a live daemon-backed worker.
        assert_connection_thread_is_daemon(store._require_access().connection, 'TicketStore re-init')

        # (d) Usability: submit + get through the new connection.
        tid = await store.submit(project_id='p', candidate_json='{}')
        row = await store.get(tid)
        assert row is not None and row['status'] == 'pending'

    finally:
        await store.close()
        assert await store.checkpoint() == CheckpointResult.unavailable(), 'the store must be closed after close()'
        if store_second_db is not None:
            _assert_connection_closed(store_second_db)


@pytest.mark.asyncio
async def test_reconnect_close_then_initialize_preserves_data_and_no_leak(tmp_path):
    """Simulated reconnect (close→initialize) preserves data and opens a fresh connection.

    Net-new coverage over test_initialize_creates_schema_and_reinit_after_close_is_safe:
    data persistence across the close()→initialize() cycle.  Schema idempotency and
    the connection-closed / no-leak guarantees on the explicit-close path are already
    covered by that test; this test pins the data-persistence contract against
    regression (amendment pass, suggestion 2).
    """
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    tid = await store.submit(project_id='p', candidate_json='{}')
    first_db = store._require_access().connection
    assert first_db is not None

    # Explicit close — the canonical safe teardown path.
    await store.close()
    assert await store.checkpoint() == CheckpointResult.unavailable()

    # Reconnect via initialize().
    try:
        await store.initialize()

        # New connection is a fresh daemon-backed worker, distinct from the prior one.
        assert store._require_access().connection is not first_db
        assert_connection_thread_is_daemon(store._require_access().connection, 'TicketStore reconnect')

        # Data survived the reconnect — net-new assertion over the schema-only test.
        row = await store.get(tid)
        assert row is not None and row['status'] == 'pending', (
            f'ticket {tid!r} not found after reconnect'
        )

    finally:
        await store.close()
        assert await store.checkpoint() == CheckpointResult.unavailable()


@pytest.mark.asyncio
async def test_new_ticket_id_has_tkt_prefix_and_sorts_by_time():
    """_new_ticket_id() returns tkt_-prefixed ids that are lexicographically time-ordered."""
    id1 = _new_ticket_id()
    await asyncio.sleep(0.001)  # ensure nanosecond timestamp advances
    id2 = _new_ticket_id()

    # Both must start with tkt_
    assert id1.startswith('tkt_'), f"id1 missing tkt_ prefix: {id1!r}"
    assert id2.startswith('tkt_'), f"id2 missing tkt_ prefix: {id2!r}"

    # Exactly the documented length: 4 (prefix) + 26 (crockford base32 of 16 bytes)
    assert len(id1) == 30, f"Expected length 30, got {len(id1)}"
    assert len(id2) == 30, f"Expected length 30, got {len(id2)}"

    # Later id sorts after the earlier one (monotonic time-ordered)
    assert id1 < id2, f"Expected id1 < id2 but got {id1!r} >= {id2!r}"


@pytest.mark.asyncio
async def test_submit_persists_pending_ticket_and_returns_id(store):
    """submit() inserts a pending row and returns a tkt_-prefixed id."""
    candidate = json.dumps({'title': 'Test Task', 'description': 'Do it'})
    ticket_id = await store.submit(project_id='p', candidate_json=candidate)

    assert ticket_id.startswith('tkt_')

    # Verify the persisted row
    row = await store.get(ticket_id)
    assert row is not None
    assert row['status'] == 'pending'
    assert row['project_id'] == 'p'
    assert row['candidate_json'] == candidate

    # created_at must be set; expires_at is now an advisory placeholder set
    # far in the future (worker-liveness reaper supplanted wall-clock TTL).
    created_at = datetime.fromisoformat(row['created_at'])
    expires_at = datetime.fromisoformat(row['expires_at'])
    assert created_at.tzinfo is not None  # timezone-aware
    assert expires_at > created_at + timedelta(days=180), (
        f'expires_at must be far-future placeholder, got {expires_at}'
    )

    # Unresolved columns must be NULL
    assert row['task_id'] is None
    assert row['reason'] is None
    assert row['resolved_at'] is None
    assert row['result_json'] is None


@pytest.mark.asyncio
async def test_get_returns_row_or_none(store):
    """get() returns a dict for known tickets and None for unknown ids."""
    candidate = json.dumps({'title': 'T'})
    ticket_id = await store.submit(project_id='proj', candidate_json=candidate)

    row = await store.get(ticket_id)
    assert row is not None
    assert isinstance(row, dict)
    expected_keys = {
        'ticket_id', 'project_id', 'candidate_json', 'status',
        'task_id', 'reason', 'result_json', 'created_at', 'resolved_at',
        'expires_at', 'escalated_at', 'attempts', 'next_attempt_at', 'defer_reason',
        'last_defer_error', 'reason_attempts', 'reason_first_deferred_at', 'last_deferred_at',
        'first_deferred_at', 'model_verdict', 'fail_open_mode',
    }
    assert expected_keys == set(row.keys())
    assert row['ticket_id'] == ticket_id

    missing = await store.get('tkt_nonexistent_000000000000')
    assert missing is None


@pytest.mark.asyncio
async def test_mark_resolved_sets_terminal_status_and_resolved_at(store):
    """mark_resolved() sets status, resolved_at, task_id, reason, result_json."""
    candidate = json.dumps({'title': 'T'})

    # --- created ---
    tid = await store.submit(project_id='p', candidate_json=candidate)
    result = await store.mark_resolved(tid, status='created', task_id='42', result_json='{"id":"42"}')
    assert result is True
    row = await store.get(tid)
    assert row['status'] == 'created'
    assert row['task_id'] == '42'
    assert row['result_json'] == '{"id":"42"}'
    assert row['resolved_at'] is not None

    # --- combined (task_id populated, reason optional) ---
    tid2 = await store.submit(project_id='p', candidate_json=candidate)
    await store.mark_resolved(tid2, status='combined', task_id='5', reason='dedup')
    row2 = await store.get(tid2)
    assert row2['status'] == 'combined'
    assert row2['task_id'] == '5'
    assert row2['reason'] == 'dedup'

    # --- dropped (task_id None, reason populated) ---
    tid3 = await store.submit(project_id='p', candidate_json=candidate)
    await store.mark_resolved(tid3, status='dropped', reason='backlog_full')
    row3 = await store.get(tid3)
    assert row3['status'] == 'dropped'
    assert row3['task_id'] is None
    assert row3['reason'] == 'backlog_full'

    # --- failed ---
    tid4 = await store.submit(project_id='p', candidate_json=candidate)
    await store.mark_resolved(tid4, status='failed', reason='db locked')
    row4 = await store.get(tid4)
    assert row4['status'] == 'failed'
    assert row4['reason'] == 'db locked'
    assert row4['resolved_at'] is not None

    # Double-resolve attempt: mark_resolved on an already-resolved ticket
    # returns False (no-op) without clobbering the existing data.
    result_again = await store.mark_resolved(tid, status='failed', reason='clobber attempt')
    assert result_again is False
    row_after = await store.get(tid)
    assert row_after['status'] == 'created'  # unchanged


@pytest.mark.asyncio
async def test_flush_pending_on_startup_marks_all_pending_failed(store):
    """flush_pending_on_startup() marks all pending tickets failed/server_restart."""
    candidate = json.dumps({'title': 'T'})

    # Submit three pending tickets
    t1 = await store.submit(project_id='p', candidate_json=candidate)
    t2 = await store.submit(project_id='p', candidate_json=candidate)
    t3 = await store.submit(project_id='p', candidate_json=candidate)

    # Resolve one of them before the flush
    await store.mark_resolved(t1, status='created', task_id='99')

    count = await store.flush_pending_on_startup()
    assert count == 2  # two pending tickets flushed

    row2 = await store.get(t2)
    assert row2['status'] == 'failed'
    assert row2['reason'] == 'server_restart'
    assert row2['resolved_at'] is not None

    row3 = await store.get(t3)
    assert row3['status'] == 'failed'
    assert row3['reason'] == 'server_restart'

    # The already-resolved ticket must be untouched
    row1 = await store.get(t1)
    assert row1['status'] == 'created'


# ---------------------------------------------------------------------------
# Janitor-facing helpers: fetch_unescalated_failures + mark_escalated
# ---------------------------------------------------------------------------


async def _force_failed(store: TicketStore, ticket_id: str, *, reason: str) -> None:
    """Test helper: terminalise a ticket as failed with the given reason."""
    db = store._require_access().connection
    assert db is not None
    now = datetime.now(UTC).isoformat()
    await db.execute(
        "UPDATE tickets SET status = 'failed', reason = ?, resolved_at = ? "
        "WHERE ticket_id = ?",
        (reason, now, ticket_id),
    )
    await db.commit()


@pytest.mark.asyncio
async def test_fetch_unescalated_failures_returns_only_failed_null_escalated(store):
    """fetch_unescalated_failures excludes pending, combined, idempotency_hit,
    and rows already stamped via mark_escalated."""
    pending_id = await store.submit(project_id='p', candidate_json='{}')
    failed_id = await store.submit(project_id='p', candidate_json='{}')
    await _force_failed(store, failed_id, reason='curator_failed')
    idem_id = await store.submit(project_id='p', candidate_json='{}')
    await _force_failed(store, idem_id, reason='idempotency_hit')

    rows = await store.fetch_unescalated_failures()
    ids = {r['ticket_id'] for r in rows}
    assert failed_id in ids
    assert pending_id not in ids
    assert idem_id not in ids, (
        'idempotency_hit must be excluded — happy-path even when status=failed'
    )

    # After mark_escalated, the row no longer surfaces.
    n = await store.mark_escalated([failed_id])
    assert n == 1
    rows_after = await store.fetch_unescalated_failures()
    assert all(r['ticket_id'] != failed_id for r in rows_after)


@pytest.mark.asyncio
async def test_fetch_unescalated_failures_never_returns_refused(store):
    """task 3126: a refusal must NEVER reach the janitor's failure sweep.

    A ``refused`` ticket is a successful, intended outcome of an
    operator-authored policy (the cancelled-premise blocklist / recon premise
    registry) — not an error. It is terminal with ``escalated_at IS NULL``
    forever, so it looks exactly like an un-swept failure to any predicate
    broader than ``status = 'failed'``. Sweeping refusals in would page a
    steward every time the blocklist did its job, training operators to ignore
    the signal. Today the exclusion holds only because the SQL hardcodes
    ``status = 'failed'``; this test pins it so a future 'all terminal
    non-created statuses' broadening fails here instead of in production.
    """
    refused_id = await store.submit(project_id='p', candidate_json='{}')
    assert await store.mark_resolved(
        refused_id,
        status='refused',
        task_id=None,
        reason='cancelled-premise-blocklist: dead-premise: superseded',
    )
    failed_id = await store.submit(project_id='p', candidate_json='{}')
    await _force_failed(store, failed_id, reason='curator_failed')

    # Precondition: the refused row IS an unescalated terminal row — its
    # absence below is the status filter doing the work, not a stale stamp.
    row = await store.get(refused_id)
    assert row is not None
    assert row['status'] == 'refused'
    assert row['escalated_at'] is None
    assert row['task_id'] is None

    rows = await store.fetch_unescalated_failures()
    ids = {r['ticket_id'] for r in rows}
    assert failed_id in ids, 'a genuine failure must still be swept'
    assert refused_id not in ids, (
        'a refusal is a policy verdict, not a failure — sweeping it in would '
        'page a steward every time the blocklist did its job'
    )


@pytest.mark.asyncio
async def test_fetch_unescalated_failures_filters_by_project(store):
    a_id = await store.submit(project_id='proj-a', candidate_json='{}')
    b_id = await store.submit(project_id='proj-b', candidate_json='{}')
    await _force_failed(store, a_id, reason='curator_failed')
    await _force_failed(store, b_id, reason='curator_failed')

    a_only = await store.fetch_unescalated_failures(project_id='proj-a')
    assert {r['ticket_id'] for r in a_only} == {a_id}

    both = await store.fetch_unescalated_failures()
    assert {r['ticket_id'] for r in both} == {a_id, b_id}


@pytest.mark.asyncio
async def test_fetch_unescalated_failures_orders_by_resolved_at(store):
    older = await store.submit(project_id='p', candidate_json='{}')
    newer = await store.submit(project_id='p', candidate_json='{}')
    # Force resolved_at directly so ordering is deterministic in CI.
    db = store._require_access().connection
    await db.execute(
        "UPDATE tickets SET status='failed', reason='r', resolved_at=? WHERE ticket_id=?",
        ('2026-01-01T00:00:00+00:00', older),
    )
    await db.execute(
        "UPDATE tickets SET status='failed', reason='r', resolved_at=? WHERE ticket_id=?",
        ('2026-02-01T00:00:00+00:00', newer),
    )
    await db.commit()

    rows = await store.fetch_unescalated_failures()
    assert [r['ticket_id'] for r in rows] == [older, newer]


@pytest.mark.asyncio
async def test_mark_escalated_bulk_updates(store):
    a_id = await store.submit(project_id='p', candidate_json='{}')
    b_id = await store.submit(project_id='p', candidate_json='{}')
    c_id = await store.submit(project_id='p', candidate_json='{}')
    await _force_failed(store, a_id, reason='r')
    await _force_failed(store, b_id, reason='r')
    await _force_failed(store, c_id, reason='r')

    n = await store.mark_escalated([a_id, b_id])
    assert n == 2
    a = await store.get(a_id)
    b = await store.get(b_id)
    c = await store.get(c_id)
    assert a['escalated_at'] is not None
    assert b['escalated_at'] is not None
    assert c['escalated_at'] is None


@pytest.mark.asyncio
async def test_mark_escalated_empty_is_noop(store):
    n = await store.mark_escalated([])
    assert n == 0


@pytest.mark.asyncio
async def test_migration_adds_escalated_at_to_legacy_db(tmp_path):
    """An existing DB without the escalated_at column gets the column added."""
    import aiosqlite

    db_path = tmp_path / 'tickets.db'
    # Create a legacy schema (no escalated_at).
    legacy_conn = await aiosqlite.connect(str(db_path))
    try:
        await legacy_conn.execute("""
            CREATE TABLE tickets (
                ticket_id   TEXT PRIMARY KEY,
                project_id  TEXT NOT NULL,
                candidate_json TEXT NOT NULL,
                status      TEXT NOT NULL DEFAULT 'pending',
                task_id     TEXT,
                reason      TEXT,
                result_json TEXT,
                created_at  TEXT NOT NULL,
                resolved_at TEXT,
                expires_at  TEXT NOT NULL
            )
        """)
        await legacy_conn.commit()
    finally:
        await legacy_conn.close()

    # Initialise — the migration must add escalated_at.
    store = TicketStore(db_path)
    await store.initialize()
    # task 1560: capture the first connection before the idempotent re-init;
    # initialize() unconditionally opens a new aiosqlite connection, orphaning
    # the previous one if not explicitly closed first.  The orphaned non-daemon
    # worker thread raises "Event loop is closed" on GC.
    first_db = store._require_access().connection
    try:
        cursor = await store._require_access().connection.execute('PRAGMA table_info(tickets)')
        cols = {r[1] for r in await cursor.fetchall()}
        assert 'escalated_at' in cols
        # Close the first connection before the idempotent re-init so it is not
        # orphaned (task 1560).
        await store.close()
        # And idempotent: re-initialising must not raise.
        await store.initialize()
    finally:
        await store.close()
    # task 1560: every connection this test opened must now be closed.
    assert first_db is not None, 'first_db should have been set after initialize()'
    _assert_connection_closed(first_db)
    assert await store.checkpoint() == CheckpointResult.unavailable(), 'the store must be closed after close() (task 1560)'


# ---------------------------------------------------------------------------
# list_tickets — caller-facing discovery
# ---------------------------------------------------------------------------


async def _force_created_at(store: TicketStore, ticket_id: str, when: datetime) -> None:
    """Test helper: rewrite a ticket's created_at so window filters can be exercised."""
    db = store._require_access().connection
    assert db is not None
    await db.execute(
        'UPDATE tickets SET created_at = ? WHERE ticket_id = ?',
        (when.isoformat(), ticket_id),
    )
    await db.commit()


@pytest.mark.asyncio
async def test_list_tickets_default_window_7d(store):
    """Default window (no since=) returns rows newer than now-7d only."""
    now = datetime.now(UTC)
    recent = await store.submit(project_id='p', candidate_json='{}')
    old = await store.submit(project_id='p', candidate_json='{}')
    await _force_created_at(store, recent, now - timedelta(days=1))
    await _force_created_at(store, old, now - timedelta(days=8))

    rows = await store.list_tickets('p')
    ids = [r['ticket_id'] for r in rows]
    assert recent in ids
    assert old not in ids


@pytest.mark.asyncio
async def test_list_tickets_status_filter_excludes_other_states(store):
    """status='failed' returns only the failed row."""
    pending = await store.submit(project_id='p', candidate_json='{}')
    failed = await store.submit(project_id='p', candidate_json='{}')
    combined = await store.submit(project_id='p', candidate_json='{}')
    await _force_failed(store, failed, reason='curator_failed')
    db = store._require_access().connection
    await db.execute(
        "UPDATE tickets SET status='combined', resolved_at=? WHERE ticket_id=?",
        (datetime.now(UTC).isoformat(), combined),
    )
    await db.commit()

    rows = await store.list_tickets('p', status='failed')
    ids = {r['ticket_id'] for r in rows}
    assert ids == {failed}, f'expected only {failed}, got {ids}'

    pending_rows = await store.list_tickets('p', status='pending')
    assert {r['ticket_id'] for r in pending_rows} == {pending}


@pytest.mark.asyncio
async def test_list_tickets_orders_newest_first_and_caps_at_limit(store):
    """Rows come back in DESC created_at order and the limit is honoured."""
    now = datetime.now(UTC)
    ids: list[str] = []
    for i in range(5):
        tid = await store.submit(project_id='p', candidate_json='{}')
        await _force_created_at(store, tid, now - timedelta(minutes=i))
        ids.append(tid)
    # ids[0] is newest (offset 0min), ids[4] is oldest (offset 4min).

    rows = await store.list_tickets('p')
    assert [r['ticket_id'] for r in rows] == ids, 'expected newest-first ordering'

    capped = await store.list_tickets('p', limit=2)
    assert [r['ticket_id'] for r in capped] == ids[:2]


@pytest.mark.asyncio
async def test_list_tickets_filters_by_project(store):
    """Rows from another project never leak into the result."""
    a_id = await store.submit(project_id='proj-a', candidate_json='{}')
    b_id = await store.submit(project_id='proj-b', candidate_json='{}')

    try:
        a_rows = await store.list_tickets('proj-a')
        assert {r['ticket_id'] for r in a_rows} == {a_id}
        b_rows = await store.list_tickets('proj-b')
        assert {r['ticket_id'] for r in b_rows} == {b_id}
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_recover_pending_for_dead_worker_returns_reaped_ids(store):
    """recover_pending_for_dead_worker reports the never-deferred rows it failed.

    Verifies:
    * failed_ids is exactly the pending ticket_ids in project A.
    * Reaped rows are now status='failed'/reason='worker_dead' with resolved_at set.
    * A ticket in project B (different project) is NOT reaped.
    * An already-terminal ticket in A (forced to failed) is excluded from the result.
    """
    # Pending tickets for project A.
    a1 = await store.submit(project_id='proj-a', candidate_json='{}')
    a2 = await store.submit(project_id='proj-a', candidate_json='{}')
    a3 = await store.submit(project_id='proj-a', candidate_json='{}')

    # Already-terminal ticket in A — must NOT appear in the return value.
    a_already_failed = await store.submit(project_id='proj-a', candidate_json='{}')
    await _force_failed(store, a_already_failed, reason='curator_failed')

    # Pending ticket in project B — must NOT be reaped.
    b1 = await store.submit(project_id='proj-b', candidate_json='{}')

    # Call under test.
    recovery = await store.recover_pending_for_dead_worker('proj-a', reason='worker_dead')

    assert set(recovery.failed_ids) == {a1, a2, a3}, (
        f'expected exactly the 3 pending A ticket_ids, got {recovery}'
    )
    assert recovery.reparked_ids == ()

    # Reaped rows are terminal with correct fields.
    for tid in (a1, a2, a3):
        row = await store.get(tid)
        assert row['status'] == 'failed', f'{tid}: {row}'
        assert row['reason'] == 'worker_dead', f'{tid}: {row["reason"]!r}'
        assert row['resolved_at'] is not None, f'{tid}: resolved_at not set'

    # Already-terminal row in A is untouched (reason remains curator_failed).
    row_af = await store.get(a_already_failed)
    assert row_af['reason'] == 'curator_failed'

    # Project B ticket stays pending.
    row_b = await store.get(b1)
    assert row_b['status'] == 'pending', f'B ticket was unexpectedly reaped: {row_b}'


@pytest.mark.asyncio
async def test_a_cancelled_write_does_not_discard_a_concurrent_submit(tmp_path):
    """Cancelling one unit must not roll back another coroutine's in-flight submit.

    Rollback is a property of the CONNECTION, and every coroutine shares the
    store's one connection, so a cancelled unit that rolls back takes any other
    coroutine's uncommitted INSERT with it — whose own commit then succeeds.
    Measured before ``AtomicConnection``: the survivor ticket was LOST 3/3.
    Same shape as
    ``tests/test_recon_db_atomicity.py::test_a_cancelled_write_does_not_discard_a_concurrent_one``.
    """
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    try:
        seed = await store.submit('p', '{}')
        victim = asyncio.create_task(store.recover_pending_for_dead_worker('p', reason='x'))
        survivor = asyncio.create_task(store.submit('q', '{}'))
        await asyncio.sleep(0)
        victim.cancel()

        _, tid = await asyncio.wait_for(
            asyncio.gather(victim, survivor, return_exceptions=True), 10
        )

        assert isinstance(tid, str), tid
        assert await store.get(tid) is not None, (
            "the surviving submit is gone: the cancelled unit's connection-wide "
            'rollback discarded it, and its own commit reported success'
        )
        seed_row = await store.get(seed)
        assert seed_row is not None
        assert seed_row['status'] == 'pending', (
            'the cancelled reap left a partial write behind'
        )
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_checkpoint_after_close_answers_unavailable(tmp_path):
    """A checkpoint tick landing after ``close()`` answers the sentinel, never a raise.

    ``server/background_loops.py::_run_checkpoint_cycle`` runs on a timer against stores
    whose shutdown it does not own, so this is an expected race.
    """
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    try:
        await store.close()
        assert await store.checkpoint() == CheckpointResult.unavailable()
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# dedup_health — the rolling-window read behind the dedup-outage detector
# ---------------------------------------------------------------------------


class TestDedupHealthWindow:
    """``TicketStore.dedup_health`` summarises one project's curator verdicts
    over a window: resolved/combined counts, the fail-open creates and their
    modes, the newest model-verdict combine, raw wall-clock median resolve
    latency, and the most common create reasons as opaque strings.
    """

    _OUTAGE_REASON = 'create: llm-failed: FileNotFoundError: x'

    @pytest.fixture
    def db_path(self, tmp_path):
        return tmp_path / 'tickets.db'

    @pytest.fixture
    def now(self):
        return datetime.now(UTC)

    @pytest.fixture
    def since(self, now):
        return now - timedelta(hours=6)

    @pytest.mark.asyncio
    async def test_outage_shape(self, store, db_path, now, since):
        for i in range(20):
            await seed_resolved_ticket(
                store, db_path, 'proj', status='created',
                latency_s=1.5 + i * (1.5 / 19), resolved_at=now - timedelta(minutes=i + 1),
                reason=self._OUTAGE_REASON, fail_open_mode=FailOpenMode.DEGRADED_DECISION,
            )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 20
        assert health.combined == 0
        assert health.fail_open == 20
        assert health.fail_open_modes == frozenset({FailOpenMode.DEGRADED_DECISION})
        assert health.median_resolve_seconds == pytest.approx(2.25, abs=1e-3)
        assert health.top_create_reasons == ((self._OUTAGE_REASON, 20),)

    @pytest.mark.asyncio
    async def test_healthy_shape(self, store, db_path, now, since):
        for i in range(15):
            await seed_resolved_ticket(
                store, db_path, 'proj', status='created', latency_s=60 + i * 8,
                resolved_at=now - timedelta(minutes=i + 1), reason='create: new work',
            )
        for i in range(5):
            await seed_resolved_ticket(
                store, db_path, 'proj', status='combined', latency_s=100 + i * 20,
                resolved_at=now - timedelta(minutes=i + 1), reason='combine: same as 12',
            )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 20
        assert health.combined == 5
        assert health.fail_open == 0
        assert health.median_resolve_seconds is not None
        assert 60 <= health.median_resolve_seconds <= 180
        assert health.top_create_reasons == (('create: new work', 15),)

    @pytest.mark.asyncio
    async def test_since_excludes_older_rows(self, store, db_path, now, since):
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=2.0,
            resolved_at=now - timedelta(days=7), reason=self._OUTAGE_REASON,
        )
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=90.0,
            resolved_at=now - timedelta(minutes=5), reason='create: new work',
        )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 1
        assert health.median_resolve_seconds == pytest.approx(90.0, abs=1e-3)
        assert health.top_create_reasons == (('create: new work', 1),)

    @pytest.mark.asyncio
    async def test_only_the_named_project_is_counted(self, store, db_path, now, since):
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=2.0,
            resolved_at=now - timedelta(minutes=5), reason=self._OUTAGE_REASON,
        )
        for _ in range(3):
            await seed_resolved_ticket(
                store, db_path, 'other', status='combined', latency_s=120.0,
                resolved_at=now - timedelta(minutes=5), reason='combine: x',
            )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 1
        assert health.combined == 0

    @pytest.mark.asyncio
    async def test_pending_and_non_verdict_statuses_are_excluded(
        self, store, db_path, now, since,
    ):
        for latency in (1.0, 2.0, 3.0):
            await seed_resolved_ticket(
                store, db_path, 'proj', status='created', latency_s=latency,
                resolved_at=now - timedelta(minutes=5), reason=self._OUTAGE_REASON,
            )
        await store.submit('proj', '{}')
        for status in ('failed', 'refused', 'cancelled'):
            await seed_resolved_ticket(
                store, db_path, 'proj', status=status, latency_s=500.0,
                resolved_at=now - timedelta(minutes=5), reason=f'{status}: x',
            )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 3
        assert health.combined == 0
        assert health.median_resolve_seconds == pytest.approx(2.0, abs=1e-3)
        assert health.top_create_reasons == ((self._OUTAGE_REASON, 3),)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('latencies', 'expected_median'),
        [((1.0, 2.0, 10.0), 2.0), ((1.0, 2.0, 4.0, 10.0), 3.0)],
        ids=['odd', 'even'],
    )
    async def test_median_for_odd_and_even_counts(
        self, store, db_path, now, since, latencies, expected_median,
    ):
        for latency in latencies:
            await seed_resolved_ticket(
                store, db_path, 'proj', status='created', latency_s=latency,
                resolved_at=now - timedelta(minutes=5), reason='create: x',
            )

        health = await store.dedup_health('proj', since=since)

        assert health.median_resolve_seconds == pytest.approx(expected_median, abs=1e-3)

    @pytest.mark.asyncio
    async def test_empty_window(self, store, since):
        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 0
        assert health.combined == 0
        assert health.fail_open == 0
        assert health.fail_open_modes == frozenset()
        assert health.last_model_combine_at is None
        assert health.median_resolve_seconds is None
        assert health.top_create_reasons == ()

    @pytest.mark.asyncio
    async def test_a_window_mixing_modes_reports_their_distinct_set(
        self, store, db_path, now, since,
    ):
        seeded = (
            [FailOpenMode.DEGRADED_DECISION] * 3 + [FailOpenMode.ZERO_OUTPUT_HANG] * 2 + [None] * 4
        )
        for mode in seeded:
            await seed_resolved_ticket(
                store, db_path, 'proj', status='created', latency_s=5.0,
                resolved_at=now - timedelta(minutes=5), reason='create: x', fail_open_mode=mode,
            )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 9
        assert health.fail_open == 5
        assert health.fail_open_modes == frozenset(
            {FailOpenMode.DEGRADED_DECISION, FailOpenMode.ZERO_OUTPUT_HANG},
        )

    @pytest.mark.asyncio
    async def test_last_model_combine_at_is_the_newest_model_verdict_combine(
        self, store, db_path, now, since,
    ):
        newest = now - timedelta(minutes=10)
        for resolved_at in (now - timedelta(minutes=50), newest, now - timedelta(minutes=30)):
            await seed_resolved_ticket(
                store, db_path, 'proj', status='combined', latency_s=90.0,
                resolved_at=resolved_at, reason='combine: same as 12', model_verdict=True,
            )
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=90.0,
            resolved_at=now - timedelta(minutes=1), reason='create: new', model_verdict=True,
        )

        health = await store.dedup_health('proj', since=since)

        assert health.last_model_combine_at == newest
        assert health.last_model_combine_at.utcoffset() == timedelta(0)

    @pytest.mark.asyncio
    async def test_a_deterministic_combine_counts_but_is_no_model_combine(
        self, store, db_path, now, since,
    ):
        await seed_resolved_ticket(
            store, db_path, 'proj', status='combined', latency_s=0.5,
            resolved_at=now - timedelta(minutes=5), reason='idempotency_hit',
        )

        health = await store.dedup_health('proj', since=since)

        assert health.combined == 1
        assert health.last_model_combine_at is None

    @pytest.mark.asyncio
    async def test_rows_before_since_contribute_no_fail_open_and_no_combine_time(
        self, store, db_path, now, since,
    ):
        before = since - timedelta(minutes=1)
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=2.0, resolved_at=before,
            reason=self._OUTAGE_REASON, fail_open_mode=FailOpenMode.ZERO_OUTPUT_HANG,
        )
        await seed_resolved_ticket(
            store, db_path, 'proj', status='combined', latency_s=90.0, resolved_at=before,
            reason='combine: same as 12', model_verdict=True,
        )

        health = await store.dedup_health('proj', since=since)

        assert health.resolved == 0
        assert health.fail_open == 0
        assert health.fail_open_modes == frozenset()
        assert health.last_model_combine_at is None

    @pytest.mark.asyncio
    async def test_null_reason_buckets_as_unrecorded(self, store, db_path, now, since):
        await seed_resolved_ticket(
            store, db_path, 'proj', status='created', latency_s=2.0,
            resolved_at=now - timedelta(minutes=5), reason=None,
        )

        health = await store.dedup_health('proj', since=since)

        assert health.top_create_reasons == (('(unrecorded)', 1),)

    @pytest.mark.asyncio
    async def test_top_create_reasons_keeps_the_five_most_frequent(
        self, store, db_path, now, since,
    ):
        for count, reason in enumerate(('a', 'b', 'c', 'd', 'e', 'f', 'g'), start=1):
            for _ in range(count):
                await seed_resolved_ticket(
                    store, db_path, 'proj', status='created', latency_s=2.0,
                    resolved_at=now - timedelta(minutes=5), reason=f'create: {reason}',
                )

        health = await store.dedup_health('proj', since=since)

        assert health.top_create_reasons == (
            ('create: g', 7), ('create: f', 6), ('create: e', 5),
            ('create: d', 4), ('create: c', 3),
        )

    @pytest.mark.asyncio
    async def test_window_read_seeks_on_resolved_at(self, store, db_path, since):
        """EXPLAIN QUERY PLAN, so the per-tick read is bounded by the window, not the table."""
        import sqlite3

        from fused_memory.middleware.ticket_store import DEDUP_HEALTH_SQL

        with sqlite3.connect(db_path) as conn:
            plan = ' '.join(
                row[3] for row in conn.execute(
                    f'EXPLAIN QUERY PLAN {DEDUP_HEALTH_SQL}',
                    ('proj', TicketStatus.CREATED, TicketStatus.COMBINED, since.isoformat()),
                )
            )

        assert 'SEARCH' in plan, plan
        assert 'resolved_at>?' in plan, plan
        assert 'SCAN' not in plan, plan

    @pytest.mark.asyncio
    async def test_value_is_frozen(self, store, since):
        import dataclasses

        from fused_memory.middleware.ticket_store import DedupHealth

        health = await store.dedup_health('proj', since=since)

        assert isinstance(health, DedupHealth)
        with pytest.raises(dataclasses.FrozenInstanceError):
            health.resolved = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# dedup_outage_filings — the janitor's durable record of what it last reported
# ---------------------------------------------------------------------------


_FILED_AT = datetime(2026, 11, 24, 12, 3, 0, tzinfo=UTC)
_BOTH_MODES = frozenset({FailOpenMode.DEGRADED_DECISION, FailOpenMode.ZERO_OUTPUT_HANG})


class TestDedupOutageFilings:
    @pytest.mark.asyncio
    async def test_a_fresh_store_has_no_filing(self, store):
        assert await store.last_dedup_outage_filing('proj') is None

    @pytest.mark.asyncio
    async def test_a_filing_round_trips(self, store):
        filing = DedupOutageFiling(
            filed_at=_FILED_AT, fail_open_modes=_BOTH_MODES, escalation_id='esc-ticket-janitor-3',
        )

        await store.record_dedup_outage_filing('proj', filing)
        read_back = await store.last_dedup_outage_filing('proj')

        assert read_back == filing
        assert read_back.filed_at.utcoffset() == timedelta(0)

    @pytest.mark.asyncio
    async def test_a_second_filing_replaces_the_first(self, store):
        await store.record_dedup_outage_filing('proj', DedupOutageFiling(
            filed_at=_FILED_AT, fail_open_modes=_BOTH_MODES, escalation_id='esc-ticket-janitor-3',
        ))
        second = DedupOutageFiling(
            filed_at=_FILED_AT + timedelta(hours=7),
            fail_open_modes=frozenset({FailOpenMode.CURATOR_UNAVAILABLE}),
            escalation_id='esc-ticket-janitor-9',
        )

        await store.record_dedup_outage_filing('proj', second)

        assert await store.last_dedup_outage_filing('proj') == second

    @pytest.mark.asyncio
    async def test_a_filing_belongs_to_its_project_alone(self, store):
        await store.record_dedup_outage_filing('a', DedupOutageFiling(
            filed_at=_FILED_AT, fail_open_modes=_BOTH_MODES, escalation_id='esc-ticket-janitor-3',
        ))

        assert await store.last_dedup_outage_filing('b') is None

    @pytest.mark.asyncio
    async def test_a_filing_survives_a_restart(self, tmp_path):
        db_path = tmp_path / 'tickets.db'
        filing = DedupOutageFiling(
            filed_at=_FILED_AT, fail_open_modes=_BOTH_MODES, escalation_id='esc-ticket-janitor-3',
        )
        first = TicketStore(db_path)
        await first.initialize()
        try:
            await first.record_dedup_outage_filing('proj', filing)
        finally:
            await first.close()

        restarted = TicketStore(db_path)
        await restarted.initialize()
        try:
            assert await restarted.last_dedup_outage_filing('proj') == filing
        finally:
            await restarted.close()

    def test_a_naive_filed_at_is_refused(self):
        naive = datetime(2026, 11, 24, 12, 3, 0)

        with pytest.raises(ValueError) as raised:
            DedupOutageFiling(
                filed_at=naive, fail_open_modes=_BOTH_MODES, escalation_id='esc-ticket-janitor-3',
            )

        assert naive.isoformat() in str(raised.value)

    def test_a_filing_without_a_fail_open_mode_is_refused(self):
        with pytest.raises(ValueError) as raised:
            DedupOutageFiling(
                filed_at=_FILED_AT, fail_open_modes=frozenset(),
                escalation_id='esc-ticket-janitor-3',
            )

        assert 'fail_open_modes' in str(raised.value)
        assert 'esc-ticket-janitor-3' in str(raised.value)


# ---------------------------------------------------------------------------
# Curation parking — a submission the curator could not judge (task 4503)
# ---------------------------------------------------------------------------


_POLICY = CurationRetryPolicy(backoff_base_seconds=60.0, backoff_max_seconds=1800.0)


def _rewrite_row(db_path, ticket_id: str, **columns) -> None:
    """Pin columns of one row through an independent connection: the db file is the fixture."""
    assignments = ', '.join(f'{name} = ?' for name in columns)
    with sqlite3.connect(db_path, timeout=5) as conn:
        conn.execute(
            f'UPDATE tickets SET {assignments} WHERE ticket_id = ?',
            (*columns.values(), ticket_id),
        )


async def _submitted_at(store: TicketStore, ticket_id: str) -> datetime:
    row = await store.get(ticket_id)
    assert row is not None
    return datetime.fromisoformat(row['created_at'])


async def _park(
    store: TicketStore,
    ticket_id: str,
    *,
    after_seconds: float = 10.0,
    reason: DeferReason = DeferReason.ALL_ACCOUNTS_CAPPED,
    error: str | None = None,
    now: datetime | None = None,
) -> int | None:
    if now is None:
        now = await _submitted_at(store, ticket_id) + timedelta(seconds=after_seconds)
    return await store.mark_awaiting_curation(
        ticket_id, reason=reason, policy=_POLICY, error=error, now=now,
    )


_T1 = datetime(2026, 10, 18, 12, 0, 0, tzinfo=UTC)
_T2 = datetime(2026, 10, 18, 12, 30, 0, tzinfo=UTC)
_T3 = datetime(2026, 10, 18, 13, 0, 0, tzinfo=UTC)
_HISTORY_COLUMNS = ('last_defer_error', 'reason_attempts', 'reason_first_deferred_at', 'last_deferred_at')


def _history(row: dict) -> tuple:
    return tuple(row[column] for column in _HISTORY_COLUMNS)


async def _park_requeued(store: TicketStore, ticket_id: str, **park) -> None:
    """Park *ticket_id* again, as the janitor's requeue and the worker's next deferral would."""
    assert await store.requeue_awaiting_curation(ticket_id) is True
    await _park(store, ticket_id, **park)


class TestCurationParking:
    @pytest.fixture
    def db_path(self, tmp_path):
        return tmp_path / 'tickets.db'

    @pytest.mark.asyncio
    async def test_legacy_db_gains_attempts_next_attempt_at_and_defer_reason(self, tmp_path):
        db_path = tmp_path / 'tickets.db'
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE tickets (
                    ticket_id   TEXT PRIMARY KEY,
                    project_id  TEXT NOT NULL,
                    candidate_json TEXT NOT NULL,
                    status      TEXT NOT NULL DEFAULT 'pending',
                    task_id     TEXT,
                    reason      TEXT,
                    result_json TEXT,
                    created_at  TEXT NOT NULL,
                    resolved_at TEXT,
                    expires_at  TEXT NOT NULL,
                    escalated_at TEXT
                )
            """)
            conn.execute(
                "INSERT INTO tickets (ticket_id, project_id, candidate_json, created_at, expires_at) "
                "VALUES ('tkt_legacy', 'p', '{}', '2026-10-18T12:00:00+00:00', '2027-10-18T12:00:00+00:00')"
            )

        store = TicketStore(db_path)
        await store.initialize()
        try:
            legacy = await store.get('tkt_legacy')
            assert legacy is not None
            assert legacy['attempts'] == 0
            assert legacy['next_attempt_at'] is None
            assert legacy['defer_reason'] is None
            assert _history(legacy) == (None, 0, None, None)
            assert legacy['model_verdict'] == 0
            assert legacy['fail_open_mode'] is None
            assert await _park(store, 'tkt_legacy') == 1
        finally:
            await store.close()

        with sqlite3.connect(db_path) as conn:
            columns = {row[1] for row in conn.execute('PRAGMA table_info(tickets)')}
            indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {
        'attempts', 'next_attempt_at', 'defer_reason', 'model_verdict', 'fail_open_mode',
        *_HISTORY_COLUMNS,
    } <= columns
        assert 'ix_tickets_status_next_attempt' in indexes

    @pytest.mark.asyncio
    async def test_a_park_records_its_error_and_opens_a_reason_streak(self, store):
        tid = await store.submit('p', '{}')

        await _park(store, tid, error='RuntimeError: boom', now=_T1)

        row = await store.get(tid)
        assert _history(row) == ('RuntimeError: boom', 1, _T1.isoformat(), _T1.isoformat())

    @pytest.mark.asyncio
    async def test_a_second_park_for_the_same_reason_extends_the_streak(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, reason=DeferReason.LLM_FAILED, error='RuntimeError: a', now=_T1)

        await _park_requeued(store, tid, reason=DeferReason.LLM_FAILED, error='RuntimeError: b', now=_T2)

        row = await store.get(tid)
        assert row['attempts'] == 2
        assert _history(row) == ('RuntimeError: b', 2, _T1.isoformat(), _T2.isoformat())

    @pytest.mark.asyncio
    async def test_a_park_for_another_reason_restarts_the_streak(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, reason=DeferReason.LLM_FAILED, error='RuntimeError: a', now=_T1)
        await _park_requeued(store, tid, reason=DeferReason.LLM_FAILED, error='RuntimeError: b', now=_T2)

        await _park_requeued(
            store, tid, reason=DeferReason.CORPUS_FAILED, error='AttributeError: c', now=_T3,
        )

        row = await store.get(tid)
        assert (row['defer_reason'], row['attempts']) == ('corpus-failed', 3)
        assert _history(row) == ('AttributeError: c', 1, _T3.isoformat(), _T3.isoformat())
        assert row['first_deferred_at'] == _T1.isoformat()

    @pytest.mark.asyncio
    async def test_the_stored_error_is_the_latest_deferrals_even_when_it_has_none(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, error='RuntimeError: boom', now=_T1)

        await _park_requeued(store, tid, error=None, now=_T2)

        assert (await store.get(tid))['last_defer_error'] is None

    @pytest.mark.asyncio
    async def test_the_stored_error_is_scrubbed(self, store):
        tid = await store.submit('p', '{}')

        await _park(
            store, tid, error='HTTPStatusError: url https://h.invalid/v1/embeddings?api-key=SECRET\nmore',
            now=_T1,
        )

        stored = (await store.get(tid))['last_defer_error']
        assert stored == 'HTTPStatusError: url https://h.invalid/v1/embeddings?<redacted>'

    @pytest.mark.asyncio
    async def test_a_requeue_keeps_the_history(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, error='RuntimeError: boom', now=_T1)
        parked = _history(await store.get(tid))

        assert await store.requeue_awaiting_curation(tid) is True

        assert _history(await store.get(tid)) == parked

    @pytest.mark.asyncio
    async def test_park_moves_pending_to_awaiting_curation_without_resolving(self, store):
        tid = await store.submit('p', '{}')

        attempts = await _park(store, tid)

        row = await store.get(tid)
        assert attempts == 1
        assert row['status'] == TicketStatus.AWAITING_CURATION == 'awaiting_curation'
        assert row['attempts'] == 1
        assert row['reason'] == 'curation-deferred: all-accounts-capped'
        assert row['defer_reason'] == 'all-accounts-capped'
        assert row['resolved_at'] is None
        assert row['task_id'] is None

    @pytest.mark.asyncio
    async def test_park_schedules_by_policy(self, store):
        tid = await store.submit('p', '{}')
        submitted = await _submitted_at(store, tid)

        await _park(store, tid, after_seconds=10.0)
        first = await store.get(tid)
        assert await store.requeue_awaiting_curation(tid) is True
        assert await _park(store, tid, after_seconds=5000.0) == 2
        second = await store.get(tid)

        assert datetime.fromisoformat(first['next_attempt_at']) == submitted + timedelta(seconds=70)
        assert datetime.fromisoformat(second['next_attempt_at']) == submitted + timedelta(seconds=5120)

    @pytest.mark.asyncio
    async def test_park_refuses_a_non_pending_row(self, store):
        resolved = await store.submit('p', '{}')
        await store.mark_resolved(resolved, status='created', task_id='7')
        parked = await store.submit('p', '{}')
        await _park(store, parked)

        assert await _park(store, resolved) is None
        assert await _park(store, parked) is None
        assert await store.mark_awaiting_curation(
            'tkt_unknown', reason=DeferReason.ALL_ACCOUNTS_CAPPED, policy=_POLICY, now=datetime.now(UTC),
        ) is None
        assert (await store.get(resolved))['status'] == 'created'
        assert (await store.get(parked))['attempts'] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize('reason', list(DeferReason))
    async def test_park_derives_the_human_reason_from_the_defer_reason(self, store, reason):
        tid = await store.submit('p', '{}')

        await _park(store, tid, reason=reason)

        row = await store.get(tid)
        assert row['defer_reason'] == reason.value
        assert row['reason'] == f'curation-deferred: {reason.value}'

    @pytest.mark.asyncio
    async def test_a_never_parked_row_has_no_defer_reason(self, store):
        tid = await store.submit('p', '{}')

        assert (await store.get(tid))['defer_reason'] is None

    @pytest.mark.asyncio
    async def test_requeue_flips_parked_to_pending_keeping_attempts(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, reason=DeferReason.ACCOUNTS_AUTH_FAILED)

        assert await store.requeue_awaiting_curation(tid) is True

        row = await store.get(tid)
        assert row['status'] == 'pending'
        assert row['attempts'] == 1
        assert row['next_attempt_at'] is None
        assert row['resolved_at'] is None
        assert row['defer_reason'] == 'accounts-auth-failed'

    @pytest.mark.asyncio
    async def test_a_reparked_row_records_the_latest_defer_reason(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid, reason=DeferReason.ACCOUNTS_AUTH_FAILED)
        await store.requeue_awaiting_curation(tid)

        await _park(store, tid, reason=DeferReason.ALL_ACCOUNTS_CAPPED)

        row = await store.get(tid)
        assert (row['defer_reason'], row['attempts']) == ('all-accounts-capped', 2)

    @pytest.mark.asyncio
    async def test_requeue_refuses_a_non_parked_row(self, store):
        pending = await store.submit('p', '{}')
        resolved = await store.submit('p', '{}')
        await store.mark_resolved(resolved, status='created', task_id='7')
        parked = await store.submit('p', '{}')
        await _park(store, parked)
        assert await store.requeue_awaiting_curation(parked) is True

        assert await store.requeue_awaiting_curation(pending) is False
        assert await store.requeue_awaiting_curation(resolved) is False
        assert await store.requeue_awaiting_curation(parked) is False
        assert await store.requeue_awaiting_curation('tkt_unknown') is False
        assert (await store.get(resolved))['status'] == 'created'

    @pytest.mark.asyncio
    async def test_fetch_due_returns_due_rows_oldest_first_and_respects_limit(self, store, db_path):
        now = datetime(2026, 10, 18, 12, 0, 10, tzinfo=UTC)
        due_with_micros = await store.submit('p', '{}')
        due_exactly_now = await store.submit('p', '{}')
        due_from_restart = await store.submit('q', '{}')
        not_yet_due = await store.submit('p', '{}')
        still_pending = await store.submit('p', '{}')
        for tid in (due_with_micros, due_exactly_now, due_from_restart, not_yet_due):
            await _park(store, tid)
        _rewrite_row(db_path, due_with_micros,
                     created_at='2026-10-18T11:00:03+00:00', next_attempt_at='2026-10-18T12:00:09.999999+00:00')
        _rewrite_row(db_path, due_exactly_now,
                     created_at='2026-10-18T11:00:02.500000+00:00', next_attempt_at='2026-10-18T12:00:10+00:00')
        _rewrite_row(db_path, due_from_restart,
                     created_at='2026-10-18T11:00:01+00:00', next_attempt_at=None)
        _rewrite_row(db_path, not_yet_due,
                     created_at='2026-10-18T11:00:00+00:00', next_attempt_at='2026-10-18T12:00:10.000001+00:00')
        _rewrite_row(db_path, still_pending, created_at='2026-10-18T10:00:00+00:00')

        due = await store.fetch_due_awaiting_curation(now=now, limit=10)
        first_two = await store.fetch_due_awaiting_curation(now=now, limit=2)

        assert [row['ticket_id'] for row in due] == [due_from_restart, due_exactly_now, due_with_micros]
        assert [row['ticket_id'] for row in first_two] == [due_from_restart, due_exactly_now]
        assert due[0]['project_id'] == 'q'

    @pytest.mark.asyncio
    async def test_fetch_due_rejects_a_naive_now(self, store):
        with pytest.raises(ValueError, match='timezone'):
            await store.fetch_due_awaiting_curation(now=datetime(2026, 10, 18, 12, 0, 0), limit=10)

    @pytest.mark.asyncio
    async def test_summarise_groups_parked_rows_by_project_and_defer_reason(self, store, db_path):
        capped = DeferReason.ALL_ACCOUNTS_CAPPED
        auth_failed = DeferReason.ACCOUNTS_AUTH_FAILED
        twice = await store.submit('p', '{}')
        once = await store.submit('p', '{}')
        p_auth = await store.submit('p', '{}')
        other = await store.submit('q', '{}')
        await store.submit('p', '{}')
        for tid in (twice, once, other):
            await _park(store, tid)
        await _park(store, p_auth, reason=auth_failed)
        await store.requeue_awaiting_curation(twice)
        await _park(store, twice)
        _rewrite_row(db_path, once, created_at='2026-10-18T09:00:00+00:00')
        _rewrite_row(db_path, twice, created_at='2026-10-18T09:30:00+00:00')
        _rewrite_row(db_path, p_auth, created_at='2026-10-18T10:00:00+00:00')
        _rewrite_row(db_path, other, created_at='2026-10-18T08:00:00+00:00')

        backlog = await store.summarise_awaiting_curation()

        nothing = BacklogKind.NOTHING_CURATED
        assert backlog == [
            CurationBacklog(project_id='p', defer_reason=auth_failed, kind=nothing, count=1,
                            oldest_created_at='2026-10-18T10:00:00+00:00', max_attempts=1,
                            max_reason_attempts=1, curated_meanwhile=0),
            CurationBacklog(project_id='p', defer_reason=capped, kind=nothing, count=2,
                            oldest_created_at='2026-10-18T09:00:00+00:00', max_attempts=2,
                            max_reason_attempts=2, curated_meanwhile=0),
            CurationBacklog(project_id='q', defer_reason=capped, kind=nothing, count=1,
                            oldest_created_at='2026-10-18T08:00:00+00:00', max_attempts=1,
                            max_reason_attempts=1, curated_meanwhile=0),
        ]
        assert all(type(group.kind) is BacklogKind for group in backlog)
        assert all(type(group.defer_reason) is DeferReason for group in backlog)

    @pytest.mark.asyncio
    async def test_oldest_awaiting_curation_is_filtered_ordered_and_limited(self, store, db_path):
        capped, auth_failed = DeferReason.ALL_ACCOUNTS_CAPPED, DeferReason.ACCOUNTS_AUTH_FAILED
        newest, oldest, middle, wrong_reason, other_project = [
            await store.submit(project, '{}') for project in ('p', 'p', 'p', 'p', 'q')
        ]
        unparked = await store.submit('p', '{}')
        for tid, reason in [
            (newest, capped), (oldest, capped), (middle, capped),
            (wrong_reason, auth_failed), (other_project, capped),
        ]:
            await _park(store, tid, reason=reason)
        for tid, created_at in [
            (oldest, '2026-10-18T08:00:00+00:00'), (middle, '2026-10-18T09:00:00+00:00'),
            (newest, '2026-10-18T10:00:00+00:00'), (wrong_reason, '2026-10-18T07:00:00+00:00'),
            (other_project, '2026-10-18T06:00:00+00:00'), (unparked, '2026-10-18T05:00:00+00:00'),
        ]:
            _rewrite_row(db_path, tid, created_at=created_at)

        rows = await store.oldest_awaiting_curation(
            'p', defer_reason=capped, kind=BacklogKind.NOTHING_CURATED, limit=2,
        )

        assert [row['ticket_id'] for row in rows] == [oldest, middle]

    @pytest.mark.asyncio
    async def test_summarise_is_empty_with_nothing_parked(self, store):
        await store.submit('p', '{}')

        assert await store.summarise_awaiting_curation() == []

    @pytest.mark.asyncio
    async def test_cancel_from_parked_via_from_statuses(self, store):
        tid = await store.submit('p', '{}')
        await _park(store, tid)

        refused_by_default = await store.mark_resolved(tid, status='cancelled', reason='user_cancelled')
        assert refused_by_default is False
        assert (await store.get(tid))['status'] == TicketStatus.AWAITING_CURATION

        cancelled = await store.mark_resolved(
            tid, status='cancelled', reason='user_cancelled',
            from_statuses=('pending', TicketStatus.AWAITING_CURATION),
        )

        row = await store.get(tid)
        assert cancelled is True
        assert row['status'] == 'cancelled'
        assert row['resolved_at'] is not None
        assert row['next_attempt_at'] is None
        assert await store.requeue_awaiting_curation(tid) is False


# ---------------------------------------------------------------------------
# Whether a parked ticket kept failing while its project's others curated (task 7365)
# ---------------------------------------------------------------------------


_BETWEEN = datetime(2026, 10, 18, 12, 15, 0, tzinfo=UTC)


async def _failing_between(
    store: TicketStore, project: str, first: datetime, last: datetime,
    *, reason: DeferReason = DeferReason.CORPUS_FAILED,
) -> str:
    """A ticket of *project* parked for *reason* at *first* and again at *last*."""
    tid = await store.submit(project, '{}')
    await _park(store, tid, reason=reason, error='RuntimeError: first', now=first)
    await _park_requeued(store, tid, reason=reason, error='RuntimeError: last', now=last)
    return tid


async def _resolved(
    store: TicketStore, db_path, project: str, *, status: str = 'created', at: datetime = _T2,
    model_verdict: bool = True, reason: str | None = None,
) -> str:
    tid = await store.submit(project, '{}')
    assert await store.mark_resolved(
        tid, status=status, task_id='7', reason=reason, model_verdict=model_verdict,
    ) is True
    _rewrite_row(db_path, tid, resolved_at=at.isoformat())
    return tid


async def _kinds(store: TicketStore) -> list[tuple[str, BacklogKind, int, int]]:
    return [
        (group.project_id, group.kind, group.count, group.curated_meanwhile)
        for group in await store.summarise_awaiting_curation()
    ]


class TestModelVerdictColumn:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('status', ['created', 'combined'])
    async def test_a_landed_resolve_persists_its_model_verdict(self, store, status):
        judged = await store.submit('p', '{}')
        unjudged = await store.submit('p', '{}')

        assert await store.mark_resolved(judged, status=status, task_id='7', model_verdict=True)
        assert await store.mark_resolved(unjudged, status=status, task_id='7')

        assert (await store.get(judged))['model_verdict'] == 1
        assert (await store.get(unjudged))['model_verdict'] == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize('status', ['failed', 'refused', 'cancelled'])
    async def test_a_resolve_that_landed_no_task_refuses_a_model_verdict(self, store, status):
        tid = await store.submit('p', '{}')

        with pytest.raises(ValueError) as raised:
            await store.mark_resolved(tid, status=status, model_verdict=True)

        assert 'model_verdict' in str(raised.value)
        assert status in str(raised.value)
        assert (await store.get(tid))['status'] == TicketStatus.PENDING


class TestFailOpenModeColumn:
    def test_the_modes_are_the_four_fail_open_families(self):
        assert {mode.name: mode.value for mode in FailOpenMode} == {
            'ZERO_OUTPUT_HANG': 'zero-output-hang',
            'DEGRADED_DECISION': 'degraded-decision',
            'NO_CURATOR_DECISION': 'no-curator-decision',
            'CURATOR_UNAVAILABLE': 'curator-unavailable',
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize('mode', list(FailOpenMode), ids=lambda mode: mode.value)
    async def test_a_created_resolve_persists_its_fail_open_mode(self, store, mode):
        tid = await store.submit('p', '{}')

        assert await store.mark_resolved(tid, status=TicketStatus.CREATED, task_id='7', fail_open_mode=mode)

        assert (await store.get(tid))['fail_open_mode'] == mode.value

    @pytest.mark.asyncio
    async def test_a_resolve_without_a_mode_stores_null(self, store):
        tid = await store.submit('p', '{}')

        assert await store.mark_resolved(tid, status=TicketStatus.CREATED, task_id='7')

        assert (await store.get(tid))['fail_open_mode'] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('status', ['combined', 'failed', 'refused', 'cancelled'])
    async def test_a_resolve_that_created_nothing_refuses_a_fail_open_mode(self, store, status):
        tid = await store.submit('p', '{}')

        with pytest.raises(ValueError) as raised:
            await store.mark_resolved(tid, status=status, fail_open_mode=FailOpenMode.DEGRADED_DECISION)

        assert tid in str(raised.value)
        assert status in str(raised.value)
        assert FailOpenMode.DEGRADED_DECISION.value in str(raised.value)
        assert (await store.get(tid))['status'] == TicketStatus.PENDING

    @pytest.mark.asyncio
    async def test_a_fail_open_mode_never_stands_beside_a_model_verdict(self, store):
        tid = await store.submit('p', '{}')

        with pytest.raises(ValueError) as raised:
            await store.mark_resolved(
                tid, status=TicketStatus.CREATED, task_id='7', model_verdict=True,
                fail_open_mode=FailOpenMode.ZERO_OUTPUT_HANG,
            )

        assert 'model_verdict' in str(raised.value)
        assert 'fail_open_mode' in str(raised.value)
        assert tid in str(raised.value)
        assert (await store.get(tid))['status'] == TicketStatus.PENDING


class TestCuratedWhileFailing:
    @pytest.fixture
    def db_path(self, tmp_path):
        return tmp_path / 'tickets.db'

    @pytest.mark.asyncio
    async def test_a_ticket_failing_around_others_verdicts_is_others_curated(self, store, db_path):
        parked = await _failing_between(store, 'p', _T1, _T3)
        await _resolved(store, db_path, 'p', status='created')
        await _resolved(store, db_path, 'p', status='combined')
        created_at = (await store.get(parked))['created_at']

        backlog = await store.summarise_awaiting_curation()

        assert backlog == [
            CurationBacklog(
                project_id='p', defer_reason=DeferReason.CORPUS_FAILED,
                kind=BacklogKind.OTHERS_CURATED, count=1, oldest_created_at=created_at,
                max_attempts=2, max_reason_attempts=2, curated_meanwhile=2,
            ),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('project', 'status', 'at', 'model_verdict'),
        [
            ('p', 'created', _T1 - timedelta(minutes=1), True),
            ('p', 'created', _T1, True),
            ('p', 'created', _T3, True),
            ('p', 'created', _T3 + timedelta(minutes=1), True),
            ('p', 'failed', _T2, False),
            ('p', 'refused', _T2, False),
            ('p', 'cancelled', _T2, False),
            ('q', 'created', _T2, True),
            ('p', 'created', _T2, False),
            ('p', 'combined', _T2, False),
        ],
        ids=[
            'before-the-window', 'at-its-start', 'at-its-end', 'after-the-window',
            'failed', 'refused', 'cancelled', 'another-project',
            'created-without-a-model-verdict', 'combined-without-a-model-verdict',
        ],
    )
    async def test_only_a_verdict_of_the_same_project_strictly_inside_the_window_counts(
        self, store, db_path, project, status, at, model_verdict,
    ):
        await _failing_between(store, 'p', _T1, _T3)
        await _resolved(store, db_path, project, status=status, at=at, model_verdict=model_verdict)

        assert await _kinds(store) == [('p', BacklogKind.NOTHING_CURATED, 1, 0)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('status', ['failed', 'refused', 'cancelled'])
    async def test_a_model_verdict_bit_on_a_ticket_that_landed_no_task_does_not_count(
        self, store, db_path, status,
    ):
        parked = await _failing_between(store, 'p', _T1, _T3)
        unlanded = await _resolved(store, db_path, 'p', status=status, at=_T2, model_verdict=False)
        _rewrite_row(db_path, unlanded, model_verdict=1)

        rows = await store.oldest_awaiting_curation(
            'p', defer_reason=DeferReason.CORPUS_FAILED, kind=BacklogKind.NOTHING_CURATED, limit=10,
        )

        assert await _kinds(store) == [('p', BacklogKind.NOTHING_CURATED, 1, 0)]
        assert [(row['ticket_id'], row['curated_meanwhile']) for row in rows] == [(parked, 0)]

    @pytest.mark.asyncio
    async def test_a_single_deferral_has_an_empty_window(self, store, db_path):
        tid = await store.submit('p', '{}')
        await _park(store, tid, now=_T2)
        await _resolved(store, db_path, 'p', at=_T2)

        assert await _kinds(store) == [('p', BacklogKind.NOTHING_CURATED, 1, 0)]

    @pytest.mark.asyncio
    async def test_an_idempotency_hit_inside_the_window_is_nothing_curated(self, store, db_path):
        parked = await _failing_between(store, 'p', _T1, _T3, reason=DeferReason.LLM_FAILED)
        hit = await store.submit('p', '{}')
        assert await store.mark_resolved(hit, status='combined', task_id='7', reason='idempotency_hit')
        _rewrite_row(db_path, hit, resolved_at=_T2.isoformat())

        [group] = await store.summarise_awaiting_curation()
        rows = await store.oldest_awaiting_curation(
            'p', defer_reason=DeferReason.LLM_FAILED, kind=BacklogKind.NOTHING_CURATED, limit=10,
        )

        assert (group.kind, group.curated_meanwhile) == (BacklogKind.NOTHING_CURATED, 0)
        assert [(row['ticket_id'], row['curated_meanwhile']) for row in rows] == [(parked, 0)]

    @pytest.mark.asyncio
    async def test_a_legacy_row_without_a_window_is_nothing_curated(self, store, db_path):
        tid = await _failing_between(store, 'p', _T1, _T3)
        _rewrite_row(
            db_path, tid, reason_attempts=0, reason_first_deferred_at=None, last_deferred_at=None,
        )
        await _resolved(store, db_path, 'p')

        [group] = await store.summarise_awaiting_curation()

        assert (group.kind, group.max_reason_attempts, group.curated_meanwhile) == (
            BacklogKind.NOTHING_CURATED, 0, 0,
        )

    @pytest.mark.asyncio
    async def test_one_reason_splits_into_a_stalled_and_an_others_curated_group(self, store, db_path):
        long_streak = await _failing_between(store, 'p', _T1, _T3)
        await _resolved(store, db_path, 'p', at=_T2)
        inside_outage = await _failing_between(store, 'p', _T2 + timedelta(minutes=5), _T3)

        backlog = await store.summarise_awaiting_curation()
        stalled = await store.oldest_awaiting_curation(
            'p', defer_reason=DeferReason.CORPUS_FAILED, kind=BacklogKind.NOTHING_CURATED, limit=10,
        )
        others = await store.oldest_awaiting_curation(
            'p', defer_reason=DeferReason.CORPUS_FAILED, kind=BacklogKind.OTHERS_CURATED, limit=10,
        )

        assert [(g.defer_reason, g.kind, g.count) for g in backlog] == [
            (DeferReason.CORPUS_FAILED, BacklogKind.NOTHING_CURATED, 1),
            (DeferReason.CORPUS_FAILED, BacklogKind.OTHERS_CURATED, 1),
        ]
        assert [row['ticket_id'] for row in stalled] == [inside_outage]
        assert [row['ticket_id'] for row in others] == [long_streak]

    @pytest.mark.asyncio
    async def test_a_group_counts_each_curated_other_once(self, store, db_path):
        await _failing_between(store, 'p', _T1, _T3)
        await _failing_between(store, 'p', _T1, _T3)
        await _resolved(store, db_path, 'p')

        assert await _kinds(store) == [('p', BacklogKind.OTHERS_CURATED, 2, 1)]

    @pytest.mark.asyncio
    async def test_oldest_awaiting_curation_reads_one_kind_oldest_first_and_limited(
        self, store, db_path,
    ):
        oldest, middle, newest = [await _failing_between(store, 'p', _T1, _T3) for _ in range(3)]
        stalled = await _failing_between(store, 'p', _BETWEEN, _T3)
        await _resolved(store, db_path, 'p', at=_T2 - timedelta(minutes=20))
        for tid, created_at in [
            (oldest, '2026-10-18T08:00:00+00:00'), (middle, '2026-10-18T09:00:00+00:00'),
            (newest, '2026-10-18T10:00:00+00:00'), (stalled, '2026-10-18T07:00:00+00:00'),
        ]:
            _rewrite_row(db_path, tid, created_at=created_at)

        rows = await store.oldest_awaiting_curation(
            'p', defer_reason=DeferReason.CORPUS_FAILED, kind=BacklogKind.OTHERS_CURATED, limit=2,
        )

        assert [row['ticket_id'] for row in rows] == [oldest, middle]
        assert [row['curated_meanwhile'] for row in rows] == [1, 1]
        assert _history(rows[0]) == ('RuntimeError: last', 2, _T1.isoformat(), _T3.isoformat())


# ---------------------------------------------------------------------------
# Restart and dead-worker recovery of curation parking (task 4503)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_flush_keeps_parked_rows_and_makes_them_due(store):
    parked = await store.submit('p', '{}')
    await _park(store, parked)
    assert await store.fetch_due_awaiting_curation(
        now=await _submitted_at(store, parked), limit=10,
    ) == []

    failed = await store.flush_pending_on_startup()

    row = await store.get(parked)
    assert failed == 0
    assert row['status'] == TicketStatus.AWAITING_CURATION
    assert row['attempts'] == 1
    assert row['next_attempt_at'] is None
    assert row['resolved_at'] is None
    due = await store.fetch_due_awaiting_curation(now=await _submitted_at(store, parked), limit=10)
    assert [r['ticket_id'] for r in due] == [parked]


@pytest.mark.asyncio
async def test_flush_reparks_a_requeued_pending_row(store):
    requeued = await store.submit('p', '{}')
    await _park(store, requeued, reason=DeferReason.ACCOUNTS_AUTH_FAILED)
    await store.requeue_awaiting_curation(requeued)
    never_deferred = await store.submit('p', '{}')

    failed = await store.flush_pending_on_startup()

    row = await store.get(requeued)
    assert failed == 1
    assert row['status'] == TicketStatus.AWAITING_CURATION
    assert row['attempts'] == 1
    assert row['next_attempt_at'] is None
    assert row['resolved_at'] is None
    assert row['defer_reason'] == 'accounts-auth-failed'
    assert row['reason'] == 'curation-deferred: accounts-auth-failed'
    fresh = await store.get(never_deferred)
    assert (fresh['status'], fresh['reason']) == ('failed', 'server_restart')


@pytest.mark.asyncio
async def test_recover_for_dead_worker_reparks_requeued_and_fails_the_rest(store):
    requeued = await store.submit('p', '{}')
    await _park(store, requeued, reason=DeferReason.ACCOUNTS_AUTH_FAILED)
    await store.requeue_awaiting_curation(requeued)
    never_deferred = await store.submit('p', '{}')
    parked = await store.submit('p', '{}')
    await _park(store, parked)
    parked_before = await store.get(parked)
    other_project = await store.submit('q', '{}')

    recovery = await store.recover_pending_for_dead_worker('p', reason='worker_dead')

    assert recovery == OrphanedPendingRecovery(failed_ids=(never_deferred,), reparked_ids=(requeued,))
    reparked = await store.get(requeued)
    assert (
        reparked['status'], reparked['attempts'], reparked['next_attempt_at'], reparked['defer_reason'],
        reparked['reason'],
    ) == (TicketStatus.AWAITING_CURATION, 1, None, 'accounts-auth-failed', 'curation-deferred: accounts-auth-failed')
    failed = await store.get(never_deferred)
    assert (failed['status'], failed['reason']) == ('failed', 'worker_dead')
    assert await store.get(parked) == parked_before
    assert (await store.get(other_project))['status'] == 'pending'


# ---------------------------------------------------------------------------
# The 4718 dedup-outage window and curation parking (task 4503, decision 16)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dedup_health_excludes_parked_rows(store, tmp_path):
    now = datetime.now(UTC)
    await seed_resolved_ticket(
        store, tmp_path / 'tickets.db', 'proj', status='created', latency_s=90.0,
        resolved_at=now - timedelta(minutes=5), reason='create: new work',
    )
    for _ in range(3):
        await _park(store, await store.submit('proj', '{}'))

    health = await store.dedup_health('proj', since=now - timedelta(hours=6))

    assert health.resolved == 1
    assert health.median_resolve_seconds == pytest.approx(90.0, abs=1e-3)


@pytest.mark.asyncio
async def test_a_verdict_after_parking_counts_its_parked_latency(store, tmp_path):
    tid = await store.submit('proj', '{}')
    submitted = datetime.now(UTC) - timedelta(seconds=900)
    _rewrite_row(tmp_path / 'tickets.db', tid, created_at=submitted.isoformat())
    await store.mark_awaiting_curation(
        tid, reason=DeferReason.ALL_ACCOUNTS_CAPPED, policy=_POLICY,
    )
    await store.requeue_awaiting_curation(tid)
    await store.mark_resolved(tid, status='combined', task_id='12', reason='combine: same as 12')

    health = await store.dedup_health('proj', since=submitted - timedelta(hours=1))

    assert health.resolved == 1
    assert health.combined == 1
    assert health.median_resolve_seconds == pytest.approx(900.0, abs=30.0)
