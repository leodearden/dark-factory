"""Tests for :mod:`fused_memory.middleware.ticket_janitor`.

The janitor sweeps failed tickets out of :class:`TicketStore`, batches them
by ``(project_id, task_id, escalation_id)`` and submits one info-severity
``ticket_failure`` escalation per batch. These tests exercise:

* Grouping by metadata + correct row-stamping after submit.
* Cooldown stamping that suppresses re-escalation of the same group.
* Pass-through of ``failed/server_restart`` rows.
* Fallback for ``failed/bad_candidate_json`` (unparseable JSON).
* No-orchestrator path: tickets stay un-escalated and retry next tick.
"""

from __future__ import annotations

import fcntl
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Literal, overload

import pytest
import pytest_asyncio
from _escalation_queue_probe import probe_escalation_queue_io
from _fm_helpers import LoopFreedomProbe, seed_resolved_ticket
from _swallowed_failure_log import swallowed_causes
from escalation.queue import EscalationQueue
from shared.project_layout import escalation_queue_dir
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware import ticket_janitor
from fused_memory.middleware.curation_deferral import (
    BacklogKind,
    CurationRetryPolicy,
    DeferReason,
    backlog_remediation,
    backlog_severity,
)
from fused_memory.middleware.ticket_janitor import (
    CURATION_BACKLOG_ANCHOR,
    TicketJanitor,
    curation_backlog_anchor,
)
from fused_memory.middleware.ticket_store import (
    DedupOutageFiling,
    FailOpenMode,
    TicketStatus,
    TicketStore,
)

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)


@pytest_asyncio.fixture
async def store(tmp_path):
    s = TicketStore(tmp_path / 'tickets.db')
    await s.initialize()
    yield s
    await s.close()


@overload
def _make_orchestrator_layout(root, *, hold_lock: Literal[True]) -> IO[bytes]: ...
@overload
def _make_orchestrator_layout(root, *, hold_lock: Literal[False]) -> None: ...
def _make_orchestrator_layout(root, *, hold_lock: bool) -> IO[bytes] | None:
    """Create ``data/orchestrator/orchestrator.lock`` and optionally hold LOCK_EX.

    Mirrors the helper in test_curator_escalator.py so the janitor's
    liveness probe sees the same shape as the curator escalator's.
    """
    lock_dir = root / 'data' / 'orchestrator'
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / 'orchestrator.lock'
    lock_path.write_text('')
    if not hold_lock:
        return None
    handle = lock_path.open('r+b')
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def _project_id_for(root: Path) -> str:
    """Reproduce :func:`scope.resolve_project_id` for test setup."""
    return root.name.lower().replace('-', '_')


def _candidate_blob(
    *,
    title: str = 'A task',
    task_id: str | None = None,
    escalation_id: str | None = None,
    suggestion_hash: str | None = None,
) -> str:
    """Build a synthetic candidate_json that mirrors the interceptor's format."""
    metadata: dict = {}
    if task_id is not None:
        metadata['task_id'] = task_id
    if escalation_id is not None:
        metadata['escalation_id'] = escalation_id
    if suggestion_hash is not None:
        metadata['suggestion_hash'] = suggestion_hash
    return json.dumps({
        'project_root': '/dummy',
        'kwargs': {'title': title},
        'metadata': metadata,
    })


async def _force_failed(store: TicketStore, ticket_id: str, *, reason: str) -> None:
    db = store._require_access().connection
    await db.execute(
        "UPDATE tickets SET status='failed', reason=?, resolved_at=datetime('now') "
        "WHERE ticket_id=?",
        (reason, ticket_id),
    )
    await db.commit()


@pytest.mark.asyncio
async def test_groups_failures_and_emits_one_escalation_per_group(store, tmp_path):
    """Two failed tickets sharing (task, escalation) → 1 escalation; rows stamped."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        # Two rows in the same group.
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(
                title='A', task_id='task-42', escalation_id='esc-42-1',
                suggestion_hash='hash-A',
            ),
        )
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(
                title='B', task_id='task-42', escalation_id='esc-42-1',
                suggestion_hash='hash-B',
            ),
        )
        await _force_failed(store, a, reason='curator_rejected')
        await _force_failed(store, b, reason='curator_rejected')

        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        await janitor.tick()

        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 1, [f.name for f in files]
        body = json.loads(files[0].read_text())
        assert body['category'] == 'ticket_failure'
        assert body['severity'] == 'info'
        assert body['agent_role'] == 'fused-memory/ticket-janitor'
        assert body['task_id'] == 'task-42'
        # Detail JSON-encodes the per-row payload, which the steward reads.
        detail = json.loads(body['detail'])
        assert {row['ticket_id'] for row in detail} == {a, b}
        for row in detail:
            assert row['suggestion_hash'] in {'hash-A', 'hash-B'}

        # Both rows must be stamped so a follow-up tick doesn't re-escalate.
        for tid in (a, b):
            row = await store.get(tid)
            assert row['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_files_into_the_layout_escalation_queue_when_relocated(
    store, tmp_path, escalation_queue_relocation,
):
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        ticket = await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(task_id='task-42', escalation_id='esc-42-1'),
        )
        await _force_failed(store, ticket, reason='curator_rejected')

        await TicketJanitor(store, primary_project_root=str(tmp_path)).tick()

        assert len(sorted(escalation_queue_dir(tmp_path).glob('esc-*.json'))) == 1
        assert not (tmp_path / escalation_queue_relocation.legacy_relpath).exists()
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_separate_escalations_for_distinct_groups(store, tmp_path):
    """Two tickets with different escalation_ids → two queue files."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t1', escalation_id='esc-1'),
        )
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t1', escalation_id='esc-2'),
        )
        await _force_failed(store, a, reason='r')
        await _force_failed(store, b, reason='r')

        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        await janitor.tick()

        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 2
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_cooldown_stamps_rows_without_emitting_escalation(store, tmp_path):
    """Within the cooldown, a fresh group still gets ``escalated_at`` stamped
    so the next tick doesn't re-evaluate it — accepted loss-of-signal."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        # First batch: emits one escalation.
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t', escalation_id='e'),
        )
        await _force_failed(store, a, reason='r')

        janitor = TicketJanitor(
            store,
            cooldown_secs=3600.0,
            primary_project_root=str(tmp_path),
        )
        await janitor.tick()
        first = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(first) == 1

        # Second batch (same group) within the cooldown.
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t', escalation_id='e'),
        )
        await _force_failed(store, b, reason='r')

        await janitor.tick()
        second = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(second) == 1, 'cooldown must suppress the re-escalation'
        # …but `b` must be stamped so a third tick doesn't re-evaluate it.
        row = await store.get(b)
        assert row['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_no_orchestrator_leaves_rows_for_retry(store, tmp_path):
    """Liveness probe negative → log + skip; rows stay un-stamped."""
    # Lock file exists but no exclusive holder.
    _make_orchestrator_layout(tmp_path, hold_lock=False)
    project_id = _project_id_for(tmp_path)

    a = await store.submit(
        project_id=project_id,
        candidate_json=_candidate_blob(task_id='t', escalation_id='e'),
    )
    await _force_failed(store, a, reason='r')

    janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
    await janitor.tick()

    files = list((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
    assert files == [], 'no orchestrator → no escalation submitted'
    row = await store.get(a)
    assert row['escalated_at'] is None, 'row must remain unstamped for retry'


@pytest.mark.asyncio
async def test_server_restart_rows_get_escalated(store, tmp_path):
    """Rows produced by ``flush_pending_on_startup`` are picked up normally."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t', escalation_id='e'),
        )
        # Simulate a clean restart: flush_pending_on_startup() turns this row
        # into status='failed' / reason='server_restart'.
        n = await store.flush_pending_on_startup()
        assert n == 1

        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        await janitor.tick()

        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 1
        body = json.loads(files[0].read_text())
        detail = json.loads(body['detail'])
        assert detail[0]['ticket_id'] == a
        assert detail[0]['reason'] == 'server_restart'
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_bad_candidate_json_falls_back_to_unparseable_group(store, tmp_path):
    """Rows whose candidate_json is unparseable still emit one escalation."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json='not valid json',
        )
        await _force_failed(store, a, reason='bad_candidate_json')

        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        await janitor.tick()

        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 1
        body = json.loads(files[0].read_text())
        # Falls back to the curator-bucket task_id rather than a real task id.
        assert body['task_id'] == ticket_janitor._ANCHOR_TASK_ID
        assert 'unparseable' in body['summary']
        # Row stamped so it doesn't re-escalate.
        row = await store.get(a)
        assert row['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_idempotency_hit_rows_excluded(store, tmp_path):
    """combined/idempotency_hit is happy-path — never escalated."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t', escalation_id='e'),
        )
        # Force a failed-status row with the idempotency-hit reason. (Real
        # idempotency hits land as status='combined' which is also excluded
        # by the status='failed' filter; this synthetic case verifies the
        # belts-and-braces ``reason`` exclusion.)
        await _force_failed(store, a, reason='idempotency_hit')

        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        await janitor.tick()

        files = list((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert files == []
        # And the row must remain un-stamped so the explicit filter keeps
        # excluding it (semantic: it's healthy, not "handled").
        row = await store.get(a)
        assert row['escalated_at'] is None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_worker_dead_marks_pending_tickets_failed_worker_dead(store, tmp_path):
    """When a project's curator worker is dead (no live asyncio.Task and no
    ``_worker_intent`` placeholder), pending tickets for that project must be
    terminalised as ``failed/worker_dead`` and surface as a single
    ``ticket_failure`` escalation grouped by
    ``(project_id, ticket_janitor._ANCHOR_TASK_ID, _no_escalation_)``.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='Aa'),
        )
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='Bb'),
        )

        janitor = TicketJanitor(
            store, primary_project_root=str(tmp_path),
            liveness_probe=lambda pid: False,  # always dead
        )
        await janitor.tick()

        # Both rows must now be terminal failed/worker_dead.
        for tid in (a, b):
            row = await store.get(tid)
            assert row['status'] == 'failed', f'{tid}: {row}'
            assert row['reason'] == 'worker_dead', f'{tid}: {row["reason"]!r}'

        # And exactly one escalation file must have been emitted (grouped).
        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 1, [f.name for f in files]
        body = json.loads(files[0].read_text())
        assert body['category'] == 'ticket_failure'
        assert body['task_id'] == ticket_janitor._ANCHOR_TASK_ID
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_worker_alive_leaves_pending_alone(store, tmp_path):
    """When the liveness probe reports the project's worker is alive, pending
    tickets must remain pending — the reaper is liveness-gated, not
    timer-gated.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='still going'),
        )

        janitor = TicketJanitor(
            store, primary_project_root=str(tmp_path),
            liveness_probe=lambda pid: True,  # always alive
        )
        await janitor.tick()

        row = await store.get(a)
        assert row['status'] == 'pending', f'expected pending, got {row}'
        assert row['reason'] is None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_worker_intent_present_treated_as_alive(store, tmp_path):
    """The ``_worker_intent`` set carried by TaskInterceptor closes the
    spawn-race window between submit_task setting up a queue entry and
    ``_start_worker_if_needed`` actually creating an asyncio.Task: a project
    in the intent set must count as alive even if no Task exists yet."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='spawning'),
        )

        intent = {project_id}

        def _liveness(pid: str) -> bool:
            # Simulate: no Task yet, but project has been added to the
            # intent set by submit_task.
            return pid in intent

        janitor = TicketJanitor(
            store, primary_project_root=str(tmp_path),
            liveness_probe=_liveness,
        )
        await janitor.tick()

        row = await store.get(a)
        assert row['status'] == 'pending'
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_worker_dead_escalations_respect_cooldown(store, tmp_path):
    """Two ticks back-to-back with the same dead-worker project must not emit
    duplicate escalations — the existing per-group cooldown still applies to
    rows the reaper terminalises.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='first batch'),
        )

        janitor = TicketJanitor(
            store,
            cooldown_secs=3600.0,
            primary_project_root=str(tmp_path),
            liveness_probe=lambda pid: False,
        )
        await janitor.tick()
        first = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(first) == 1

        # Second batch lands while the cooldown window is still open.
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='second batch'),
        )
        await janitor.tick()

        # Still one escalation, but b must be stamped so a third tick doesn't
        # re-evaluate it.
        second = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(second) == 1, 'cooldown must suppress the re-escalation'
        row_b = await store.get(b)
        assert row_b['status'] == 'failed'
        assert row_b['reason'] == 'worker_dead'
        assert row_b['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_janitor_accepts_known_projects_kwarg_and_uses_injected_map(store, tmp_path):
    """Injected known_projects map drives tick() resolution even when primary_project_root=''.

    Uses primary_project_root='' deliberately so the only way to resolve
    project_root is via the injected map. An escalation file landing at
    tmp_path/data/escalations/ proves the map was used.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        ticket_id = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(task_id='t1', escalation_id='esc-di-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')

        janitor = TicketJanitor(
            store,
            primary_project_root='',
            known_projects={project_id: str(tmp_path)},
        )
        await janitor.tick()

        files = sorted((tmp_path / 'data' / 'escalations').glob('esc-*.json'))
        assert len(files) == 1, (
            f'Expected exactly one escalation file via injected map; got {[f.name for f in files]}'
        )
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_janitor_default_known_projects_kwarg_falls_back_to_build_known_projects_map(
    store, tmp_path
):
    """When known_projects kwarg is omitted, janitor falls back to build_known_projects_map.

    Verifies back-compat: existing tests that pass primary_project_root still work.
    """
    from fused_memory.models.scope import build_known_projects_map

    janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
    expected = build_known_projects_map(str(tmp_path))
    assert janitor._known_projects == expected


@pytest.mark.asyncio
async def test_init_snapshots_known_projects_against_post_init_env_mutation(
    store, tmp_path, monkeypatch
):
    """_known_projects is frozen at __init__ time; post-init env mutations have no effect.

    Guards the snapshot contract from task 1164: the registry is built once at
    construction and never rebuilt on tick(), so DASHBOARD_KNOWN_PROJECT_ROOTS
    changes require a restart to take effect.
    """
    proj_a = tmp_path / 'proj_a'
    proj_b = tmp_path / 'proj_b'
    proj_a.mkdir()
    proj_b.mkdir()

    monkeypatch.setenv('DASHBOARD_KNOWN_PROJECT_ROOTS', str(proj_a))
    janitor = TicketJanitor(store, primary_project_root='')

    pre_mutation = dict(janitor._known_projects)
    proj_a_id = _project_id_for(proj_a)
    assert pre_mutation, 'registry must be non-empty after init with env var set'
    assert proj_a_id in pre_mutation, (
        f'proj_a project_id {proj_a_id!r} must appear in registry; got {pre_mutation}'
    )

    # Submit a failed ticket so tick() has a row to process, forcing it through
    # the _known_projects.get() code path.  Without rows tick() returns early
    # and never touches the registry — the snapshot contract would be untested.
    ticket_id = await store.submit(
        project_id=proj_a_id,
        candidate_json=_candidate_blob(task_id='t1', escalation_id='esc-1'),
    )
    await _force_failed(store, ticket_id, reason='curator_rejected')

    monkeypatch.setenv('DASHBOARD_KNOWN_PROJECT_ROOTS', str(proj_b))

    # tick() must route the failed ticket using the snapshotted registry, not
    # the current env.  The proj_a orchestrator lock doesn't exist so the
    # escalation is skipped, but the _known_projects lookup itself is exercised.
    await janitor.tick()

    proj_b_id = _project_id_for(proj_b)
    assert proj_b_id not in janitor._known_projects, (
        'post-init env mutation must not leak into snapshotted registry'
    )
    assert janitor._known_projects == pre_mutation, (
        'post-init env mutation must not change the janitor registry; '
        f'registry changed from {pre_mutation} to {janitor._known_projects}'
    )


@pytest.mark.asyncio
async def test_repeated_probe_raises_surface_infra_issue_escalation(store, tmp_path):
    """Consecutive probe raises accumulate and surface an infra_issue at the threshold.

    Below the threshold (3) no escalation is emitted.  At the threshold,
    exactly one infra_issue escalation is submitted.  The pending ticket must
    remain status='pending' throughout — fail-open is preserved; the reaper
    never fires and the ticket is never stamped.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        ticket_id = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='stranded task'),
        )

        def _always_raises(pid: str) -> bool:
            raise RuntimeError('probe broken')

        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=_always_raises,
            probe_defect_threshold=3,
        )

        esc_dir = tmp_path / 'data' / 'escalations'

        # Tick 1 — below threshold, no escalation
        await janitor.tick()
        files = sorted(esc_dir.glob('esc-*.json')) if esc_dir.exists() else []
        assert files == [], (
            f'Expected no escalation after 1st tick; got {[f.name for f in files]}'
        )
        row = await store.get(ticket_id)
        assert row['status'] == 'pending', f'ticket must stay pending after 1st tick; got {row}'
        assert row['reason'] is None

        # Tick 2 — below threshold, still no escalation
        await janitor.tick()
        files = sorted(esc_dir.glob('esc-*.json')) if esc_dir.exists() else []
        assert files == [], (
            f'Expected no escalation after 2nd tick; got {[f.name for f in files]}'
        )
        row = await store.get(ticket_id)
        assert row['status'] == 'pending', f'ticket must stay pending after 2nd tick; got {row}'
        assert row['reason'] is None

        # Tick 3 — at threshold, exactly one infra_issue escalation surfaced
        await janitor.tick()
        files = sorted(esc_dir.glob('esc-*.json'))
        assert len(files) == 1, (
            f'Expected exactly 1 escalation after 3rd tick; got {[f.name for f in files]}'
        )
        body = json.loads(files[0].read_text())
        assert body['category'] == 'infra_issue'
        assert body['severity'] == 'info'
        assert body['agent_role'] == 'fused-memory/ticket-janitor'
        # Count and project_id must round-trip through detail and summary.
        detail = json.loads(body['detail'])
        assert detail['consecutive_probe_failures'] == 3, (
            f'Expected consecutive_probe_failures=3 in detail; got {detail}'
        )
        assert detail['project_id'] == project_id, (
            f'Expected project_id={project_id!r} in detail; got {detail}'
        )
        assert str(3) in body['summary'], (
            f'Expected "3" in summary to confirm count was serialised; got {body["summary"]!r}'
        )
        # Fail-open preserved: ticket is still pending, never reaped, never stamped
        row = await store.get(ticket_id)
        assert row['status'] == 'pending', (
            f'Ticket must stay pending (fail-open); got {row}'
        )
        assert row['reason'] is None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_probe_defect_escalation_is_rate_limited(store, tmp_path):
    """Post-threshold probe raises must not flood the escalation queue.

    With probe_defect_threshold=1 the first raise surfaces immediately.
    Subsequent raises within the cooldown window must be suppressed so that
    only a single esc-*.json file exists across multiple ticks.  The pending
    ticket remains status='pending' throughout.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        ticket_id = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='still stranded'),
        )

        def _always_raises(pid: str) -> bool:
            raise RuntimeError('probe still broken')

        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=_always_raises,
            probe_defect_threshold=1,
            cooldown_secs=3600.0,
        )

        esc_dir = tmp_path / 'data' / 'escalations'

        # 4 ticks — first one surfaces at threshold=1, rest must be suppressed
        for _ in range(4):
            await janitor.tick()

        files = sorted(esc_dir.glob('esc-*.json'))
        assert len(files) == 1, (
            f'Cooldown must suppress duplicate probe-defect escalations; '
            f'got {[f.name for f in files]}'
        )
        # Ticket is still pending the entire time
        row = await store.get(ticket_id)
        assert row['status'] == 'pending'
        assert row['reason'] is None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_probe_success_resets_consecutive_failure_counter(store, tmp_path):
    """A probe success resets the per-project counter so intermittent blips never accumulate.

    A probe that alternates raise/succeed/raise/succeed... never builds up
    3 consecutive raises and must therefore never surface an escalation, even
    across many ticks.  The pending ticket stays pending throughout.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        ticket_id = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='intermittent probe'),
        )

        call_count = [0]

        def _alternating_probe(pid: str) -> bool:
            call_count[0] += 1
            if call_count[0] % 2 == 1:  # odd calls raise
                raise RuntimeError('intermittent probe failure')
            return True  # even calls succeed

        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=_alternating_probe,
            probe_defect_threshold=3,
        )

        esc_dir = tmp_path / 'data' / 'escalations'

        # 6 ticks: alternating raise/succeed — consecutive count never reaches 3
        for _ in range(6):
            await janitor.tick()

        files = sorted(esc_dir.glob('esc-*.json')) if esc_dir.exists() else []
        assert files == [], (
            f'Intermittent probe raises must never surface an escalation; '
            f'got {[f.name for f in files]}'
        )
        row = await store.get(ticket_id)
        assert row['status'] == 'pending'
        assert row['reason'] is None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_probe_defect_bail_out_when_orchestrator_not_running(store, tmp_path):
    """_surface_probe_defect bail-out when the orchestrator is not running.

    Guards the branches of _surface_probe_defect that return early before
    queue.submit — analogous to the no-orchestrator path in tick() step 4.

    Invariants when the orchestrator is absent:
    (a) No esc-*.json file is written (bail-out before submit).
    (b) The per-project failure counter is NOT reset — it keeps accumulating
        so the defect will be surfaced once the orchestrator starts.
    (c) _escalation_log[(pid, _PROBE_DEFECT, _PROBE_DEFECT)] stays empty so
        there is no cooldown recorded and the next tick retries immediately.
    """
    from fused_memory.middleware.ticket_janitor import _PROBE_DEFECT

    # Create the lock file but do NOT hold it — is_orchestrator_lock_held returns False.
    _make_orchestrator_layout(tmp_path, hold_lock=False)
    project_id = _project_id_for(tmp_path)
    ticket_id = await store.submit(
        project_id=project_id,
        candidate_json=_candidate_blob(title='bail-out probe test'),
    )

    def _always_raises(pid: str) -> bool:
        raise RuntimeError('probe broken')

    # threshold=1: the very first raise should try to surface — but bail-out
    # because the orchestrator is not running.
    janitor = TicketJanitor(
        store,
        primary_project_root=str(tmp_path),
        liveness_probe=_always_raises,
        probe_defect_threshold=1,
    )

    for _ in range(3):
        await janitor.tick()

    esc_dir = tmp_path / 'data' / 'escalations'
    files = sorted(esc_dir.glob('esc-*.json')) if esc_dir.exists() else []

    # (a) No escalation file submitted.
    assert files == [], (
        f'Expected no escalation when orchestrator is not running; '
        f'got {[f.name for f in files]}'
    )
    # (b) Counter keeps accumulating — not reset by the bail-out.
    assert janitor._probe_failures[project_id] == 3, (
        f'Counter must accumulate (not reset) on bail-out; '
        f'got {janitor._probe_failures[project_id]}'
    )
    # (c) Cooldown log stays empty — no cooldown recorded so next tick retries.
    key = (project_id, _PROBE_DEFECT, _PROBE_DEFECT)
    assert janitor._escalation_log[key] == [], (
        f'Cooldown log must stay empty on bail-out; '
        f'got {janitor._escalation_log[key]}'
    )
    # Ticket is still pending throughout (fail-open preserved).
    row = await store.get(ticket_id)
    assert row['status'] == 'pending'
    assert row['reason'] is None


def _escalation_categories(root: Path) -> list[str]:
    esc_dir = root / 'data' / 'escalations'
    return [
        json.loads(f.read_text())['category']
        for f in sorted(esc_dir.glob('esc-*.json'))
    ]


@pytest.mark.asyncio
async def test_ticket_failure_path_probes_orchestrator_off_the_event_loop(
    store, tmp_path, monkeypatch,
):
    """tick()'s ticket_failure path runs the orchestrator probe off the loop thread."""
    probe = LoopFreedomProbe()
    seen: list[str] = []

    def _blocking_lock_probe(project_root):
        seen.append(project_root)
        probe.block()
        return True

    monkeypatch.setattr(ticket_janitor, 'is_orchestrator_lock_held', _blocking_lock_probe)
    ticket_id = await store.submit(
        project_id=_project_id_for(tmp_path),
        candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
    )
    await _force_failed(store, ticket_id, reason='curator_rejected')

    await TicketJanitor(store, primary_project_root=str(tmp_path)).tick()

    probe.assert_loop_stayed_free()
    assert seen == [str(tmp_path)]
    assert _escalation_categories(tmp_path) == ['ticket_failure']


@pytest.mark.asyncio
async def test_probe_defect_path_probes_orchestrator_off_the_event_loop(
    store, tmp_path, monkeypatch,
):
    """The probe-defect path runs the orchestrator probe off the loop thread."""
    probe = LoopFreedomProbe()

    def _blocking_lock_probe(project_root):
        probe.block()
        return True

    def _raising_liveness_probe(pid: str) -> bool:
        raise RuntimeError('probe broken')

    monkeypatch.setattr(ticket_janitor, 'is_orchestrator_lock_held', _blocking_lock_probe)
    await store.submit(
        project_id=_project_id_for(tmp_path),
        candidate_json=_candidate_blob(title='stranded task'),
    )
    janitor = TicketJanitor(
        store,
        primary_project_root=str(tmp_path),
        liveness_probe=_raising_liveness_probe,
        probe_defect_threshold=1,
    )

    await janitor.tick()

    probe.assert_loop_stayed_free()
    assert _escalation_categories(tmp_path) == ['infra_issue']


@pytest.mark.asyncio
async def test_ticket_failure_path_files_off_the_event_loop(store, tmp_path, monkeypatch):
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        probe = LoopFreedomProbe()
        probe_escalation_queue_io(monkeypatch, probe)
        ticket_id = await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')

        await TicketJanitor(store, primary_project_root=str(tmp_path)).tick()

        probe.assert_loop_stayed_free()
        assert _escalation_categories(tmp_path) == ['ticket_failure']
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_probe_defect_path_files_off_the_event_loop(store, tmp_path, monkeypatch):
    """Drives _submit_infra_escalation, the filer the dedup-outage path shares."""
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        probe = LoopFreedomProbe()
        probe_escalation_queue_io(monkeypatch, probe)

        def _raising_liveness_probe(pid: str) -> bool:
            raise RuntimeError('probe broken')

        await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(title='stranded task'),
        )
        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=_raising_liveness_probe,
            probe_defect_threshold=1,
        )

        await janitor.tick()

        probe.assert_loop_stayed_free()
        assert _escalation_categories(tmp_path) == ['infra_issue']
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_ticket_failure_whose_id_cannot_be_minted_is_retried_next_tick(
    store, tmp_path, monkeypatch, caplog,
):
    caplog.set_level(logging.WARNING, logger='fused_memory.middleware.ticket_janitor')
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        ticket_id = await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')
        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))

        def _unmintable(self, prefix):
            raise OSError('counter unwritable')

        with monkeypatch.context() as m:
            m.setattr(EscalationQueue, 'make_id', _unmintable)
            await janitor.tick()

        assert _escalation_categories(tmp_path) == []
        assert swallowed_causes(caplog, 'failed to submit escalation for group') == [OSError]
        row = await store.get(ticket_id)
        assert row is not None
        assert row['escalated_at'] is None

        await janitor.tick()

        assert _escalation_categories(tmp_path) == ['ticket_failure']
        row = await store.get(ticket_id)
        assert row is not None
        assert row['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_ticket_failure_whose_queue_cannot_be_opened_is_retried_next_tick(
    store, tmp_path, caplog,
):
    caplog.set_level(logging.WARNING, logger='fused_memory.middleware.ticket_janitor')
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        ticket_id = await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')
        janitor = TicketJanitor(store, primary_project_root=str(tmp_path))
        queue_dir_blocker = escalation_queue_dir(tmp_path)
        queue_dir_blocker.write_text('a file where the queue directory belongs')

        await janitor.tick()

        assert swallowed_causes(caplog, 'failed to submit escalation for group') == [FileExistsError]
        row = await store.get(ticket_id)
        assert row is not None
        assert row['escalated_at'] is None

        queue_dir_blocker.unlink()
        await janitor.tick()

        assert _escalation_categories(tmp_path) == ['ticket_failure']
        row = await store.get(ticket_id)
        assert row is not None
        assert row['escalated_at'] is not None
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_infra_escalation_whose_queue_cannot_be_opened_names_its_cause_and_is_retried(
    store, tmp_path, caplog,
):
    """Drives _submit_infra_escalation, the filer the dedup-outage path shares."""
    caplog.set_level(logging.WARNING, logger='fused_memory.middleware.ticket_janitor')
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        def _raising_liveness_probe(pid: str) -> bool:
            raise RuntimeError('probe broken')

        await store.submit(
            project_id=_project_id_for(tmp_path),
            candidate_json=_candidate_blob(title='stranded task'),
        )
        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=_raising_liveness_probe,
            probe_defect_threshold=1,
        )
        queue_dir_blocker = escalation_queue_dir(tmp_path)
        queue_dir_blocker.write_text('a file where the queue directory belongs')

        await janitor.tick()

        assert swallowed_causes(caplog, 'failed to submit infra escalation') == [FileExistsError]

        queue_dir_blocker.unlink()
        await janitor.tick()

        assert _escalation_categories(tmp_path) == ['infra_issue']
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_startup_nudge_emitted_once_across_two_constructions(
    store, tmp_path, caplog, monkeypatch
):
    """The startup INFO nudge fires exactly once per process regardless of
    how many TicketJanitor instances are constructed.

    Guards the once-per-process semantics from task 1210: the class-level
    ``_registry_log_emitted`` flag must be set to True after the first
    construction and suppress the log in all subsequent ones.  Resetting
    the flag at the start of this test makes the assertion order-independent
    — it does not matter which earlier test in the module already tripped
    the flag.
    """
    # Reset via monkeypatch so pytest restores the original value automatically,
    # even if an assertion fails mid-test.
    monkeypatch.setattr(TicketJanitor, '_registry_log_emitted', False)
    caplog.set_level(logging.INFO, logger='fused_memory.middleware.ticket_janitor')

    j1 = TicketJanitor(store, primary_project_root=str(tmp_path))
    # Guard's side-effect: flag must be True after the first construction.
    assert TicketJanitor._registry_log_emitted is True

    TicketJanitor(store, primary_project_root=str(tmp_path))  # second construction must not re-emit

    nudge_records = [
        r for r in caplog.records
        if 'project registry snapshotted at init' in r.getMessage()
    ]
    assert len(nudge_records) == 1, (
        f'Expected exactly 1 startup nudge across 2 constructions; '
        f'got {len(nudge_records)}: {[r.getMessage() for r in nudge_records]}'
    )
    # Verify the %d argument was actually passed to the logger (not pre-formatted
    # into the message string) and equals the project count.  LogRecord.args[0]
    # gives the raw integer directly — no string parsing, no digit collisions
    # with unrelated tokens in the log message (e.g. task references).
    assert nudge_records[0].args[0] == len(j1._known_projects), (
        f'Expected logger arg {len(j1._known_projects)} but got '
        f'{nudge_records[0].args[0]!r}'
    )


@pytest.mark.asyncio
async def test_worker_dead_reap_invokes_signal_callback_per_ticket(store, tmp_path):
    """When the reaper terminalises pending tickets for a dead worker, the
    injected signal_ticket_resolved callback is invoked exactly once per
    reaped ticket id — no more, no less.

    RED until TicketJanitor accepts signal_ticket_resolved and invokes it.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='Ticket-A'),
        )
        b = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='Ticket-B'),
        )

        signalled: list[str] = []
        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=lambda pid: False,  # always dead
            signal_ticket_resolved=signalled.append,
        )
        await janitor.tick()

        # Callback must have been called once per reaped ticket id.
        assert set(signalled) == {a, b}, (
            f'Expected callback for both ticket ids; got {signalled}'
        )
        assert len(signalled) == 2, (
            f'Expected exactly 2 callback invocations; got {len(signalled)}'
        )

        # Rows are terminal failed/worker_dead.
        for tid in (a, b):
            row = await store.get(tid)
            assert row['status'] == 'failed', f'{tid}: {row}'
            assert row['reason'] == 'worker_dead', f'{tid}: {row["reason"]!r}'
    finally:
        handle.close()


@pytest.mark.asyncio
async def test_worker_dead_reap_no_signal_callback_is_safe(store, tmp_path):
    """With the default signal_ticket_resolved=None, the reaper still
    terminalises pending tickets and tick() does not raise — back-compat.
    """
    handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
    try:
        project_id = _project_id_for(tmp_path)
        a = await store.submit(
            project_id=project_id,
            candidate_json=_candidate_blob(title='Ticket-A'),
        )

        # signal_ticket_resolved defaults to None — must not raise.
        janitor = TicketJanitor(
            store,
            primary_project_root=str(tmp_path),
            liveness_probe=lambda pid: False,
        )
        await janitor.tick()  # must not raise

        row = await store.get(a)
        assert row['status'] == 'failed'
        assert row['reason'] == 'worker_dead'
    finally:
        handle.close()


class TestDedupOutageDetector:
    """The janitor escalates the dedup-outage signature: a window in which
    enough curated tickets resolved and at least ``min_fail_open_share`` of
    them were created with no curator verdict behind them (tasks 4718, 11620).

    The detector walks the injected project registry, so an unresolvable
    project_root cannot arise for it; its routing bail-outs are the
    escalation package being absent, the orchestrator not running, and the
    submit raising.
    """

    _OUTAGE_REASON = 'create: parse-failed: x'
    _REASONED_REASON = 'create: No pool task covers this; parent 990 is in progress, not combine-eligible'

    @pytest.fixture
    def pid(self, tmp_path):
        return _project_id_for(tmp_path)

    @pytest.fixture
    def lock(self, tmp_path):
        handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
        yield handle
        handle.close()

    @staticmethod
    def _janitor(store, tmp_path, pid, cfg=None, **kwargs):
        from fused_memory.config.schema import DedupOutageDetectorConfig

        return TicketJanitor(
            store,
            known_projects={pid: str(tmp_path)},
            dedup_outage=cfg if cfg is not None else DedupOutageDetectorConfig(),
            **kwargs,
        )

    @classmethod
    async def _seed(
        cls, store, tmp_path, pid, *, fail_open=0, reasoned=0, combined=0, latency_s=2.0,
        fail_open_mode=FailOpenMode.DEGRADED_DECISION, reason=None, resolved_ago=timedelta(minutes=5),
    ):
        """Seed *fail_open* creates of *fail_open_mode*, *reasoned* creates a verdict judged, and *combined* model combines."""
        resolved_at = datetime.now(UTC) - resolved_ago
        for _ in range(fail_open):
            await seed_resolved_ticket(
                store, tmp_path / 'tickets.db', pid, status='created', latency_s=latency_s,
                resolved_at=resolved_at, reason=reason or cls._OUTAGE_REASON, fail_open_mode=fail_open_mode,
            )
        for _ in range(reasoned):
            await seed_resolved_ticket(
                store, tmp_path / 'tickets.db', pid, status='created', latency_s=latency_s,
                resolved_at=resolved_at, reason=cls._REASONED_REASON, model_verdict=True,
            )
        for _ in range(combined):
            await seed_resolved_ticket(
                store, tmp_path / 'tickets.db', pid, status='combined', latency_s=latency_s,
                resolved_at=resolved_at, reason='combine: x', model_verdict=True,
            )

    @staticmethod
    def _escalations(root: Path) -> list[dict]:
        esc_dir = root / 'data' / 'escalations'
        if not esc_dir.exists():
            return []
        return [json.loads(f.read_text()) for f in sorted(esc_dir.glob('esc-*.json'))]

    @pytest.mark.asyncio
    async def test_fires_one_blocking_infra_escalation_naming_the_reason(
        self, store, tmp_path, pid, lock,
    ):
        await self._seed(store, tmp_path, pid, fail_open=10)
        window_seconds = 21600.0

        before = datetime.now(UTC)
        await self._janitor(store, tmp_path, pid).tick()
        after = datetime.now(UTC)

        escalations = self._escalations(tmp_path)
        assert len(escalations) == 1, escalations
        body = escalations[0]
        assert body['category'] == 'infra_issue'
        assert body['agent_role'] == 'fused-memory/ticket-janitor'
        assert body['task_id'] == 'task-curator', (
            "OPERATIONS.md §'Is the curator deduping, or just creating?' tells "
            'operators this record files under task id task-curator; changing '
            'the curator bucket id is a contract change, not a rename'
        )
        assert body['level'] == 1
        assert body['severity'] == 'blocking'
        assert body['summary'].startswith(f'curator dedup outage signature for project {pid}')
        assert '10 of 10 tickets created with no curator verdict' in body['summary']
        assert FailOpenMode.DEGRADED_DECISION.value in body['summary']
        assert '0 combined' in body['summary']
        detail = json.loads(body['detail'])
        assert detail['project_id'] == pid
        assert detail['window_seconds'] == window_seconds
        assert detail['resolved'] == 10
        assert detail['combined'] == 0
        assert detail['fail_open'] == 10
        assert detail['fail_open_modes'] == [FailOpenMode.DEGRADED_DECISION.value]
        assert detail['min_fail_open_share'] == 0.5
        evidence_since = datetime.fromisoformat(detail['evidence_since'])
        window = timedelta(seconds=window_seconds)
        assert before - window <= evidence_since <= after - window
        assert detail['median_resolve_seconds'] == pytest.approx(2.0, abs=1e-3)
        assert detail['top_create_reasons'] == [[self._OUTAGE_REASON, 10]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('resolved', 'median_s'),
        [(11, 8.4), (18, 9.2), (18, 10.7), (15, 11.4)],
        ids=[
            'scoping_intake-2026-11-26-low', 'scoping_intake-2026-11-26-high',
            'reify-esc-task-curator-32', 'reify-esc-task-curator-33',
        ],
    )
    async def test_a_fast_burst_of_reasoned_creates_does_not_fire(
        self, store, tmp_path, pid, lock, resolved, median_s,
    ):
        await self._seed(store, tmp_path, pid, reasoned=resolved, latency_s=median_s)

        await self._janitor(store, tmp_path, pid).tick()

        assert self._escalations(tmp_path) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('fail_open', 'reasoned'), [(4, 6), (9, 0)], ids=['below-the-share', 'below-min-samples'],
    )
    async def test_does_not_fire_without_the_full_signature(
        self, store, tmp_path, pid, lock, fail_open, reasoned,
    ):
        await self._seed(store, tmp_path, pid, fail_open=fail_open, reasoned=reasoned)

        await self._janitor(store, tmp_path, pid).tick()

        assert self._escalations(tmp_path) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('fail_open', 'reasoned', 'latency_s', 'reason'),
        [
            (5, 5, 2.0, None),
            (10, 0, 100.0, None),
            (10, 0, 2.0, 'create: llm-failed: FileNotFoundError: claude'),
        ],
        ids=['exactly-the-share', 'slow-fail-open-window', '2026-08-15-shape'],
    )
    async def test_fires_at_the_share_whatever_the_latency(
        self, store, tmp_path, pid, lock, fail_open, reasoned, latency_s, reason,
    ):
        await self._seed(
            store, tmp_path, pid, fail_open=fail_open, reasoned=reasoned, latency_s=latency_s, reason=reason,
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert len(self._escalations(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_disabled_or_omitted_config_does_not_fire(self, store, tmp_path, pid, lock):
        from fused_memory.config.schema import DedupOutageDetectorConfig

        await self._seed(store, tmp_path, pid, fail_open=10)

        await self._janitor(
            store, tmp_path, pid, cfg=DedupOutageDetectorConfig(enabled=False),
        ).tick()
        await TicketJanitor(store, known_projects={pid: str(tmp_path)}).tick()

        assert self._escalations(tmp_path) == []

    @staticmethod
    async def _model_combine(store, tmp_path, pid, *, resolved_at, model_verdict=True, reason='combine: same as 7'):
        await seed_resolved_ticket(
            store, tmp_path / 'tickets.db', pid, status='combined', latency_s=90.0,
            resolved_at=resolved_at, reason=reason, model_verdict=model_verdict,
        )

    async def _filed_after_a_recovery(self, store, tmp_path, pid, *, model_verdict=True, reason='combine: same as 7'):
        """A filing an hour ago over fail-open creates two hours old, then a combine 50 minutes ago."""
        now = datetime.now(UTC)
        await store.record_dedup_outage_filing(pid, DedupOutageFiling(
            filed_at=now - timedelta(hours=1),
            fail_open_modes=frozenset({FailOpenMode.DEGRADED_DECISION}),
            escalation_id='esc-ticket-janitor-1',
        ))
        await self._seed(store, tmp_path, pid, fail_open=10, resolved_ago=timedelta(hours=2))
        combine_at = now - timedelta(minutes=50)
        await self._model_combine(
            store, tmp_path, pid, resolved_at=combine_at, model_verdict=model_verdict, reason=reason,
        )
        return combine_at

    @pytest.mark.asyncio
    async def test_a_sustained_signature_is_filed_once(self, store, tmp_path, pid, lock):
        await self._seed(store, tmp_path, pid, fail_open=10)
        janitor = self._janitor(store, tmp_path, pid)

        await janitor.tick()
        await janitor.tick()

        [record] = self._escalations(tmp_path)
        filing = await store.last_dedup_outage_filing(pid)
        assert filing is not None
        assert filing.escalation_id == record['id']
        assert filing.fail_open_modes == frozenset({FailOpenMode.DEGRADED_DECISION})

    @pytest.mark.asyncio
    async def test_a_restarted_janitor_does_not_refile_the_reported_window(self, store, tmp_path, pid, lock):
        await self._seed(store, tmp_path, pid, fail_open=10)
        await self._janitor(store, tmp_path, pid).tick()

        await self._janitor(store, tmp_path, pid).tick()

        assert len(self._escalations(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_a_benign_closed_signature_is_not_refiled(self, store, tmp_path, pid, lock):
        await self._seed(store, tmp_path, pid, fail_open=10)
        await self._janitor(store, tmp_path, pid).tick()
        [record] = self._escalations(tmp_path)
        EscalationQueue(escalation_queue_dir(tmp_path)).resolve(
            record['id'], 'benign: reasoned creates', resolution_class='benign',
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert [body['id'] for body in self._escalations(tmp_path) if body['id'] != record['id']] == []

    @pytest.mark.asyncio
    async def test_window_turnover_rearms(self, store, tmp_path, pid, lock):
        window_seconds = 21600.0
        await store.record_dedup_outage_filing(pid, DedupOutageFiling(
            filed_at=datetime.now(UTC) - timedelta(seconds=window_seconds + 60),
            fail_open_modes=frozenset({FailOpenMode.DEGRADED_DECISION}),
            escalation_id='esc-ticket-janitor-1',
        ))
        await self._seed(store, tmp_path, pid, fail_open=10)

        await self._janitor(store, tmp_path, pid).tick()

        assert len(self._escalations(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_a_new_failure_mode_rearms(self, store, tmp_path, pid, lock):
        await self._seed(store, tmp_path, pid, fail_open=10)
        janitor = self._janitor(store, tmp_path, pid)
        await janitor.tick()
        await self._seed(store, tmp_path, pid, fail_open=1, fail_open_mode=FailOpenMode.ZERO_OUTPUT_HANG)

        await janitor.tick()

        both = [FailOpenMode.DEGRADED_DECISION.value, FailOpenMode.ZERO_OUTPUT_HANG.value]
        first, second = self._escalations(tmp_path)
        assert json.loads(second['detail'])['fail_open_modes'] == sorted(both)
        filing = await store.last_dedup_outage_filing(pid)
        assert filing is not None
        assert filing.escalation_id == second['id']
        assert sorted(mode.value for mode in filing.fail_open_modes) == sorted(both)

    @pytest.mark.asyncio
    async def test_a_recovery_does_not_rereport_old_evidence(self, store, tmp_path, pid, lock):
        await self._filed_after_a_recovery(store, tmp_path, pid)

        await self._janitor(store, tmp_path, pid).tick()

        assert self._escalations(tmp_path) == []

    @pytest.mark.asyncio
    async def test_a_fresh_signature_after_a_recovery_rearms(self, store, tmp_path, pid, lock):
        combine_at = await self._filed_after_a_recovery(store, tmp_path, pid)
        await self._seed(store, tmp_path, pid, fail_open=10, resolved_ago=timedelta(minutes=10))

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._escalations(tmp_path)
        detail = json.loads(record['detail'])
        assert datetime.fromisoformat(detail['evidence_since']) == combine_at
        assert detail['resolved'] == 11
        assert detail['fail_open'] == 10

    @pytest.mark.asyncio
    async def test_a_deterministic_combine_is_not_a_recovery(self, store, tmp_path, pid, lock):
        await self._filed_after_a_recovery(
            store, tmp_path, pid, model_verdict=False, reason='idempotency_hit',
        )
        await self._seed(store, tmp_path, pid, fail_open=10, resolved_ago=timedelta(minutes=10))

        await self._janitor(store, tmp_path, pid).tick()

        assert self._escalations(tmp_path) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('bail_out', ['no-escalation-package', 'submit-raises'])
    async def test_bail_out_records_no_rate_limit(
        self, store, tmp_path, pid, lock, monkeypatch, bail_out,
    ):
        await self._seed(store, tmp_path, pid, fail_open=10)
        janitor = self._janitor(store, tmp_path, pid)

        def _raise(*_args, **_kwargs):
            raise OSError('disk full')

        with monkeypatch.context() as m:
            if bail_out == 'no-escalation-package':
                m.setattr(ticket_janitor, 'HAS_ESCALATION', False)
            else:
                m.setattr(ticket_janitor.EscalationQueue, 'submit', _raise)
            await janitor.tick()
        assert self._escalations(tmp_path) == []
        assert await store.last_dedup_outage_filing(pid) is None

        await janitor.tick()
        assert len(self._escalations(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_orchestrator_not_running_records_no_rate_limit(self, store, tmp_path, pid):
        _make_orchestrator_layout(tmp_path, hold_lock=False)
        await self._seed(store, tmp_path, pid, fail_open=10)
        janitor = self._janitor(store, tmp_path, pid)

        await janitor.tick()
        assert self._escalations(tmp_path) == []
        assert await store.last_dedup_outage_filing(pid) is None

        handle = _make_orchestrator_layout(tmp_path, hold_lock=True)
        try:
            await janitor.tick()
        finally:
            handle.close()
        assert len(self._escalations(tmp_path)) == 1

    @pytest.mark.asyncio
    async def test_a_filing_the_store_cannot_record_is_logged_with_its_escalation_id(
        self, store, tmp_path, pid, lock, monkeypatch, caplog,
    ):
        import sqlite3
        from unittest.mock import AsyncMock

        caplog.set_level(logging.ERROR, logger='fused_memory.middleware.ticket_janitor')
        await self._seed(store, tmp_path, pid, fail_open=10)
        monkeypatch.setattr(
            store, 'record_dedup_outage_filing',
            AsyncMock(side_effect=sqlite3.OperationalError('disk I/O error')),
        )

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._escalations(tmp_path)
        [logged] = [r for r in caplog.records if r.levelno == logging.ERROR and record['id'] in r.getMessage()]
        assert pid in logged.getMessage()
        assert logged.exc_info is not None and isinstance(logged.exc_info[1], sqlite3.OperationalError)

    @pytest.mark.asyncio
    async def test_raising_health_read_leaves_the_failure_sweep_running(
        self, store, tmp_path, pid, lock, monkeypatch,
    ):
        from unittest.mock import AsyncMock

        ticket_id = await store.submit(
            project_id=pid,
            candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')
        monkeypatch.setattr(
            store, 'dedup_health', AsyncMock(side_effect=RuntimeError('db gone')),
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert _escalation_categories(tmp_path) == ['ticket_failure']

    @pytest.mark.asyncio
    async def test_detector_and_failure_sweep_both_run_in_one_tick(
        self, store, tmp_path, pid, lock,
    ):
        await self._seed(store, tmp_path, pid, fail_open=10)
        ticket_id = await store.submit(
            project_id=pid,
            candidate_json=_candidate_blob(task_id='task-7', escalation_id='esc-7-1'),
        )
        await _force_failed(store, ticket_id, reason='curator_rejected')

        await self._janitor(store, tmp_path, pid).tick()

        assert sorted(_escalation_categories(tmp_path)) == ['infra_issue', 'ticket_failure']

    @pytest.mark.asyncio
    async def test_each_project_is_judged_independently(self, store, tmp_path):
        from fused_memory.config.schema import DedupOutageDetectorConfig

        roots = {name: tmp_path / name for name in ('alpha', 'beta')}
        handles = [_make_orchestrator_layout(root, hold_lock=True) for root in roots.values()]
        try:
            await self._seed(store, tmp_path, 'alpha', fail_open=10)
            await self._seed(store, tmp_path, 'beta', reasoned=10)
            janitor = TicketJanitor(
                store,
                known_projects={pid: str(root) for pid, root in roots.items()},
                dedup_outage=DedupOutageDetectorConfig(),
            )

            await janitor.tick()
        finally:
            for handle in handles:
                handle.close()

        assert len(self._escalations(roots['alpha'])) == 1
        assert self._escalations(roots['beta']) == []


_PARK_POLICY = CurationRetryPolicy(backoff_base_seconds=60.0, backoff_max_seconds=1800.0)


async def _park(
    store: TicketStore,
    project_id: str,
    *,
    title: str = 'A task',
    reason: DeferReason = DeferReason.ALL_ACCOUNTS_CAPPED,
    deferrals: int = 1,
    parked_at: datetime | None = None,
    last_parked_at: datetime | None = None,
    error: str | None = None,
) -> str:
    """Submit a ticket and defer it *deferrals* times, leaving it parked.

    Every deferral but the last is at *parked_at*; the last is at
    *last_parked_at*, which defaults to *parked_at*.
    """
    parked_at = datetime.now(UTC) - timedelta(hours=1) if parked_at is None else parked_at
    last_parked_at = parked_at if last_parked_at is None else last_parked_at
    ticket_id = await store.submit(project_id=project_id, candidate_json=_candidate_blob(title=title))
    for deferral in range(deferrals):
        if deferral:
            assert await store.requeue_awaiting_curation(ticket_id)
        attempts = await store.mark_awaiting_curation(
            ticket_id, reason=reason, policy=_PARK_POLICY, error=error,
            now=last_parked_at if deferral == deferrals - 1 else parked_at,
        )
        assert attempts == deferral + 1
    return ticket_id


class _RecordingRequeue:
    """A stand-in for the interceptor's requeue: hands the row back to ``pending``."""

    def __init__(self, store: TicketStore, events: list[str] | None = None) -> None:
        self._store = store
        self.calls: list[tuple[str, str]] = []
        self._events = events if events is not None else []

    async def __call__(self, project_id: str, ticket_id: str) -> bool:
        self.calls.append((project_id, ticket_id))
        self._events.append(f'requeue:{ticket_id}')
        return await self._store.requeue_awaiting_curation(ticket_id)


class TestCurationDrain:
    """Tick step 0 hands each due parked ticket back to curation, oldest first."""

    @pytest.mark.asyncio
    async def test_drain_requeues_due_parked_rows_oldest_first(self, store, tmp_path):
        pid = _project_id_for(tmp_path)
        oldest, middle, newest = [await _park(store, pid, title=t) for t in 'ABC']
        requeue = _RecordingRequeue(store)

        await TicketJanitor(store, known_projects={}, requeue_ticket=requeue, batch_limit=2).tick()

        assert requeue.calls == [(pid, oldest), (pid, middle)]
        assert [(await store.get(t))['status'] for t in (oldest, middle, newest)] == [
            'pending', 'pending', TicketStatus.AWAITING_CURATION,
        ]

    @pytest.mark.asyncio
    async def test_drain_skips_rows_not_yet_due(self, store, tmp_path):
        pid = _project_id_for(tmp_path)
        due = await _park(store, pid, title='due')
        not_due = await _park(store, pid, title='not-due', parked_at=datetime.now(UTC))
        requeue = _RecordingRequeue(store)

        await TicketJanitor(store, known_projects={}, requeue_ticket=requeue).tick()

        assert requeue.calls == [(pid, due)]
        assert (await store.get(not_due))['status'] == TicketStatus.AWAITING_CURATION

    @pytest.mark.asyncio
    async def test_a_raising_requeue_leaves_the_row_parked_and_the_tick_running(
        self, store, tmp_path,
    ):
        pid = _project_id_for(tmp_path)
        doomed, survivor = await _park(store, pid, title='doomed'), await _park(store, pid, title='ok')
        handed_back: list[str] = []

        async def requeue(project_id: str, ticket_id: str) -> bool:
            if ticket_id == doomed:
                raise RuntimeError('worker start failed')
            handed_back.append(ticket_id)
            return await store.requeue_awaiting_curation(ticket_id)

        probed: list[str] = []

        def probe(project_id: str) -> bool:
            probed.append(project_id)
            return True

        janitor = TicketJanitor(store, known_projects={}, requeue_ticket=requeue, liveness_probe=probe)
        await janitor.tick()

        assert handed_back == [survivor]
        assert (await store.get(doomed))['status'] == TicketStatus.AWAITING_CURATION
        assert probed == [pid]

    @pytest.mark.asyncio
    async def test_drain_runs_before_the_reaper(self, store, tmp_path):
        pid = _project_id_for(tmp_path)
        ticket = await _park(store, pid)
        events: list[str] = []

        def probe(project_id: str) -> bool:
            events.append(f'probe:{project_id}')
            return True

        janitor = TicketJanitor(
            store, known_projects={}, requeue_ticket=_RecordingRequeue(store, events),
            liveness_probe=probe,
        )
        await janitor.tick()

        assert events == [f'requeue:{ticket}', f'probe:{pid}']

    @pytest.mark.asyncio
    async def test_reaper_signals_reparked_and_failed(self, store, tmp_path):
        pid = _project_id_for(tmp_path)
        never_deferred = await store.submit(project_id=pid, candidate_json=_candidate_blob(title='new'))
        deferred_in_flight = await _park(store, pid, title='requeued')
        assert await store.requeue_awaiting_curation(deferred_in_flight)
        signalled: list[str] = []

        janitor = TicketJanitor(
            store, known_projects={}, liveness_probe=lambda _pid: False,
            signal_ticket_resolved=signalled.append,
        )
        await janitor.tick()

        assert sorted(signalled) == sorted([never_deferred, deferred_in_flight])
        failed, reparked = await store.get(never_deferred), await store.get(deferred_in_flight)
        assert (failed['status'], failed['reason']) == ('failed', 'worker_dead')
        assert (reparked['status'], reparked['attempts']) == (TicketStatus.AWAITING_CURATION, 1)


# scripts/sitting/inventory.py::ESC_ID_RE
_ESC_ID_RE = re.compile(r'\besc-(?:[A-Za-z0-9_]+-)+\d+\b')


class TestCurationBacklogEscalation:
    """One folded ``infra_issue`` per project and defer reason once a parked
    ticket has survived a retry; its severity comes from the reason."""

    @pytest.fixture
    def pid(self, tmp_path):
        return _project_id_for(tmp_path)

    @staticmethod
    def _janitor(store, tmp_path, pid, **kwargs):
        return TicketJanitor(store, known_projects={pid: str(tmp_path)}, **kwargs)

    @staticmethod
    def _pending(
        root: Path, reason: DeferReason, kind: BacklogKind = BacklogKind.NOTHING_CURATED,
    ) -> list:
        from escalation.queue import EscalationQueue

        queue = EscalationQueue(escalation_queue_dir(str(root)))
        return queue.get_by_task(curation_backlog_anchor(reason, kind), status='pending')

    @staticmethod
    def _all_records(root: Path) -> list[Path]:
        return sorted(escalation_queue_dir(str(root)).glob('esc-*.json'))

    @pytest.mark.asyncio
    async def test_one_record_once_a_parked_row_survives_a_retry(self, store, tmp_path, pid):
        oldest = await _park(store, pid, title='first', deferrals=2)
        await _park(store, pid, title='second')

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)
        assert (record.category, record.severity, record.level) == ('infra_issue', 'info', 1)
        assert pid in record.summary
        detail = json.loads(record.detail)
        assert {k: v for k, v in detail.items() if k != 'tickets'} == {
            'project_id': pid,
            'defer_reason': 'all-accounts-capped',
            'severity': 'info',
            'kind': 'nothing-curated',
            'count': 2,
            'oldest_created_at': (await store.get(oldest))['created_at'],
            'max_attempts': 2,
            'max_reason_attempts': 2,
            'curated_meanwhile': 0,
        }
        assert {t['ticket_id'] for t in detail['tickets']} == {
            r['ticket_id'] for r in await store.list_tickets(pid, status=TicketStatus.AWAITING_CURATION)
        }

    @pytest.mark.asyncio
    async def test_later_ticks_fold_into_the_open_record(self, store, tmp_path, pid):
        await _park(store, pid, deferrals=2)
        janitor = self._janitor(store, tmp_path, pid, cooldown_secs=0.0)

        for _ in range(3):
            await janitor.tick()

        assert len(self._all_records(tmp_path)) == 1
        assert len(self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('deferrals', 'min_attempts', 'files'),
        [(1, 2, False), (2, 2, True), (1, 1, True)],
        ids=['one-deferral', 'survived-a-retry', 'threshold-lowered'],
    )
    async def test_below_threshold_files_nothing(
        self, store, tmp_path, pid, deferrals, min_attempts, files,
    ):
        await _park(store, pid, deferrals=deferrals)

        await self._janitor(store, tmp_path, pid, curation_backlog_min_attempts=min_attempts).tick()

        assert bool(self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)) is files

    @pytest.mark.asyncio
    async def test_cooldown_suppresses_a_refile_after_resolution(self, store, tmp_path, pid):
        from escalation.queue import EscalationQueue

        await _park(store, pid, deferrals=2)
        janitor = self._janitor(store, tmp_path, pid, cooldown_secs=3600.0)
        await janitor.tick()
        [record] = self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)
        EscalationQueue(escalation_queue_dir(str(tmp_path))).resolve(record.id, 'credentials fixed')

        await janitor.tick()

        assert self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED) == []

    @pytest.mark.asyncio
    async def test_unknown_project_files_nothing(self, store, tmp_path, pid):
        await _park(store, pid, deferrals=2)

        await TicketJanitor(store, known_projects={}).tick()

        assert self._all_records(tmp_path) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('reason', list(DeferReason))
    async def test_the_minted_escalation_id_is_one_the_sitting_inventory_can_cite(
        self, store, tmp_path, pid, reason,
    ):
        await _park(store, pid, reason=reason, deferrals=2)

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, reason)
        assert _ESC_ID_RE.fullmatch(record.id)

    @pytest.mark.asyncio
    async def test_capped_files_info_and_auth_failed_files_blocking_side_by_side(
        self, store, tmp_path, pid,
    ):
        await _park(store, pid, title='capped', deferrals=2)
        auth_failed = await _park(
            store, pid, title='auth', reason=DeferReason.ACCOUNTS_AUTH_FAILED, deferrals=2,
        )

        await self._janitor(store, tmp_path, pid).tick()

        [capped_record] = self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)
        [auth_record] = self._pending(tmp_path, DeferReason.ACCOUNTS_AUTH_FAILED)
        assert (capped_record.severity, auth_record.severity) == ('info', 'blocking')
        assert curation_backlog_anchor(
            DeferReason.ACCOUNTS_AUTH_FAILED, BacklogKind.NOTHING_CURATED,
        ) == f'{CURATION_BACKLOG_ANCHOR}-accounts-auth-failed'
        auth_detail = json.loads(auth_record.detail)
        assert (auth_detail['defer_reason'], auth_detail['severity'], auth_detail['count']) == (
            'accounts-auth-failed', 'blocking', 1,
        )
        assert [t['ticket_id'] for t in auth_detail['tickets']] == [auth_failed]

    @pytest.mark.asyncio
    async def test_each_record_names_its_own_reasons_remediation(self, store, tmp_path, pid):
        await _park(store, pid, title='corpus', reason=DeferReason.CORPUS_FAILED, deferrals=2)
        await _park(store, pid, title='capped', reason=DeferReason.ALL_ACCOUNTS_CAPPED, deferrals=2)

        await self._janitor(store, tmp_path, pid).tick()

        [corpus_record] = self._pending(tmp_path, DeferReason.CORPUS_FAILED)
        [capped_record] = self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)
        assert corpus_record.severity == 'blocking'
        nothing = BacklogKind.NOTHING_CURATED
        assert backlog_remediation(DeferReason.CORPUS_FAILED, nothing) in corpus_record.suggested_action
        assert (
            backlog_remediation(DeferReason.ALL_ACCOUNTS_CAPPED, nothing)
            not in corpus_record.suggested_action
        )
        assert backlog_remediation(DeferReason.ALL_ACCOUNTS_CAPPED, nothing) in capped_record.suggested_action

    @pytest.mark.asyncio
    async def test_a_possibly_transient_blocking_record_does_not_claim_it_never_clears(
        self, store, tmp_path, pid,
    ):
        await _park(store, pid, title='corpus', reason=DeferReason.CORPUS_FAILED, deferrals=2)

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, DeferReason.CORPUS_FAILED)
        assert record.severity == 'blocking'
        assert 'will not clear by itself' not in record.suggested_action

    @staticmethod
    async def _failing_while_one_other_curates(
        store, tmp_path, pid, *, title: str, reason: DeferReason, error: str,
    ) -> str:
        """A ticket parked for *reason* an hour ago and again ten minutes ago, around another's create."""
        now = datetime.now(UTC)
        ticket_id = await _park(
            store, pid, title=title, reason=reason, deferrals=2, error=error,
            parked_at=now - timedelta(hours=1), last_parked_at=now - timedelta(minutes=10),
        )
        await seed_resolved_ticket(
            store, tmp_path / 'tickets.db', pid, status='created',
            latency_s=1.0, resolved_at=now - timedelta(minutes=30), model_verdict=True,
        )
        return ticket_id

    @pytest.mark.asyncio
    async def test_a_ticket_failing_while_others_curate_files_an_info_others_curated_record(
        self, store, tmp_path, pid,
    ):
        llm_failed, others = DeferReason.LLM_FAILED, BacklogKind.OTHERS_CURATED
        ticket_id = await self._failing_while_one_other_curates(
            store, tmp_path, pid, title='poisoned', reason=llm_failed, error='RuntimeError: bad input',
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert curation_backlog_anchor(llm_failed, others) == 'curation-backlog-llm-failed-others-curated'
        [record] = self._pending(tmp_path, llm_failed, others)
        assert self._pending(tmp_path, llm_failed) == []
        assert record.severity == 'info'
        assert pid in record.summary
        assert 'llm-failed' in record.summary
        assert '1 other submission(s) curated' in record.summary
        assert backlog_remediation(llm_failed, others) in record.suggested_action
        assert 'cancel_ticket' in record.suggested_action
        detail = json.loads(record.detail)
        assert (detail['kind'], detail['curated_meanwhile'], detail['max_reason_attempts']) == (
            'others-curated', 1, 2,
        )
        [ticket] = detail['tickets']
        row = await store.get(ticket_id)
        assert {k: ticket[k] for k in ('ticket_id', 'last_error', 'reason_attempts', 'last_deferred_at',
                                       'curated_meanwhile')} == {
            'ticket_id': ticket_id,
            'last_error': 'RuntimeError: bad input',
            'reason_attempts': 2,
            'last_deferred_at': row['last_deferred_at'],
            'curated_meanwhile': 1,
        }

    @pytest.mark.asyncio
    async def test_a_ticket_failing_while_nothing_curates_keeps_todays_blocking_record(
        self, store, tmp_path, pid,
    ):
        now = datetime.now(UTC)
        await _park(
            store, pid, title='stalled', reason=DeferReason.LLM_FAILED, deferrals=2,
            parked_at=now - timedelta(hours=1), last_parked_at=now - timedelta(minutes=10),
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert curation_backlog_anchor(DeferReason.LLM_FAILED, BacklogKind.NOTHING_CURATED) == (
            'curation-backlog-llm-failed'
        )
        [record] = self._pending(tmp_path, DeferReason.LLM_FAILED)
        assert self._pending(tmp_path, DeferReason.LLM_FAILED, BacklogKind.OTHERS_CURATED) == []
        assert record.severity == 'blocking'
        assert 'no other submission curated' in record.summary
        assert json.loads(record.detail)['kind'] == 'nothing-curated'

    @pytest.mark.asyncio
    async def test_an_idempotency_hit_while_a_ticket_fails_keeps_the_blocking_record(
        self, store, tmp_path, pid,
    ):
        llm_failed = DeferReason.LLM_FAILED
        now = datetime.now(UTC)
        await _park(
            store, pid, title='stalled', reason=llm_failed, deferrals=2,
            parked_at=now - timedelta(hours=1), last_parked_at=now - timedelta(minutes=10),
        )
        await seed_resolved_ticket(
            store, tmp_path / 'tickets.db', pid, status='combined', reason='idempotency_hit',
            latency_s=1.0, resolved_at=now - timedelta(minutes=30),
        )

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, llm_failed, BacklogKind.NOTHING_CURATED)
        assert record.severity == 'blocking'
        assert self._pending(tmp_path, llm_failed, BacklogKind.OTHERS_CURATED) == []

    @pytest.mark.asyncio
    async def test_an_outage_and_a_poisoned_ticket_of_one_reason_file_separately(
        self, store, tmp_path, pid,
    ):
        corpus = DeferReason.CORPUS_FAILED
        poisoned = await self._failing_while_one_other_curates(
            store, tmp_path, pid, title='poisoned', reason=corpus, error='BadRequestError: 400',
        )
        now = datetime.now(UTC)
        stalled = await _park(
            store, pid, title='stalled', reason=corpus, deferrals=2, error='RateLimitError: 429',
            parked_at=now - timedelta(minutes=20), last_parked_at=now - timedelta(minutes=10),
        )

        await self._janitor(store, tmp_path, pid).tick()

        [outage] = self._pending(tmp_path, corpus)
        [others] = self._pending(tmp_path, corpus, BacklogKind.OTHERS_CURATED)
        assert (outage.severity, others.severity) == ('blocking', 'info')
        assert [(t['ticket_id'], t['last_error']) for t in json.loads(outage.detail)['tickets']] == [
            (stalled, 'RateLimitError: 429'),
        ]
        assert [(t['ticket_id'], t['last_error']) for t in json.loads(others.detail)['tickets']] == [
            (poisoned, 'BadRequestError: 400'),
        ]

    @pytest.mark.asyncio
    async def test_the_min_attempts_gate_counts_only_the_current_reasons_streak(
        self, store, tmp_path, pid,
    ):
        ticket_id = await _park(store, pid, reason=DeferReason.LLM_FAILED, deferrals=2)
        assert await store.requeue_awaiting_curation(ticket_id)
        assert await store.mark_awaiting_curation(
            ticket_id, reason=DeferReason.CORPUS_FAILED, policy=_PARK_POLICY,
            now=datetime.now(UTC) - timedelta(minutes=5),
        ) == 3

        await self._janitor(store, tmp_path, pid, curation_backlog_min_attempts=2).tick()

        assert self._all_records(tmp_path) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('min_attempts', 'deferrals', 'files'),
        [(2, 9, False), (2, 10, True), (3, 14, False), (3, 15, True)],
        ids=['default-gate-one-short', 'default-gate-five-fold', 'gate-3-one-short', 'gate-3-five-fold'],
    )
    async def test_a_ticket_whose_reason_changes_every_deferral_surfaces_at_five_times_the_gate(
        self, store, tmp_path, pid, min_attempts, deferrals, files,
    ):
        alternating = [DeferReason.CORPUS_FAILED, DeferReason.ALL_ACCOUNTS_CAPPED]
        reasons = [alternating[n % 2] for n in range(deferrals)]
        parked_at = datetime.now(UTC) - timedelta(hours=1)
        ticket_id = await store.submit(project_id=pid, candidate_json=_candidate_blob(title='flip'))
        for n, reason in enumerate(reasons):
            if n:
                assert await store.requeue_awaiting_curation(ticket_id)
            await store.mark_awaiting_curation(
                ticket_id, reason=reason, policy=_PARK_POLICY, error=f'RuntimeError: {reason}',
                now=parked_at + timedelta(minutes=n),
            )

        await self._janitor(store, tmp_path, pid, curation_backlog_min_attempts=min_attempts).tick()

        current = reasons[-1]
        records = self._all_records(tmp_path)
        assert len(records) == int(files)
        if files:
            [record] = self._pending(tmp_path, current)
            assert record.severity == backlog_severity(current, BacklogKind.NOTHING_CURATED)
            detail = json.loads(record.detail)
            assert (detail['max_attempts'], detail['max_reason_attempts']) == (deferrals, 1)
            assert [(t['ticket_id'], t['last_error']) for t in detail['tickets']] == [
                (ticket_id, f'RuntimeError: {current}'),
            ]

    @pytest.mark.asyncio
    async def test_a_poisoned_ticket_after_one_blip_files_no_blocking_nothing_curated_record(
        self, store, tmp_path, pid,
    ):
        llm_failed = DeferReason.LLM_FAILED
        start = datetime.now(UTC) - timedelta(hours=2)
        reasons = [llm_failed] * 10 + [DeferReason.ALL_ACCOUNTS_CAPPED, llm_failed]
        ticket_id = await store.submit(project_id=pid, candidate_json=_candidate_blob(title='poisoned'))
        for n, reason in enumerate(reasons):
            if n:
                assert await store.requeue_awaiting_curation(ticket_id)
            await store.mark_awaiting_curation(
                ticket_id, reason=reason, policy=_PARK_POLICY, error='RuntimeError: bad input',
                now=start + timedelta(minutes=n),
            )
        await seed_resolved_ticket(
            store, tmp_path / 'tickets.db', pid, status='created',
            latency_s=1.0, resolved_at=start + timedelta(minutes=5, seconds=30), model_verdict=True,
        )

        await self._janitor(store, tmp_path, pid).tick()

        assert self._pending(tmp_path, llm_failed) == []
        [record] = self._pending(tmp_path, llm_failed, BacklogKind.OTHERS_CURATED)
        assert record.severity == 'info'
        detail = json.loads(record.detail)
        assert (detail['max_attempts'], detail['max_reason_attempts'], detail['curated_meanwhile']) == (
            12, 1, 1,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize('reason', list(DeferReason))
    async def test_an_others_curated_record_is_info_for_every_reason(self, store, tmp_path, pid, reason):
        await self._failing_while_one_other_curates(
            store, tmp_path, pid, title='poisoned', reason=reason, error='RuntimeError: x',
        )

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, reason, BacklogKind.OTHERS_CURATED)
        assert record.severity == 'info'

    @pytest.mark.asyncio
    async def test_the_detail_lists_at_most_twenty_tickets(self, store, tmp_path, pid):
        parked_oldest_first = [
            await _park(store, pid, title=f't{n}', deferrals=2) for n in range(21)
        ]

        await self._janitor(store, tmp_path, pid).tick()

        [record] = self._pending(tmp_path, DeferReason.ALL_ACCOUNTS_CAPPED)
        detail = json.loads(record.detail)
        assert detail['count'] == 21
        assert [t['ticket_id'] for t in detail['tickets']] == parked_oldest_first[:20]
