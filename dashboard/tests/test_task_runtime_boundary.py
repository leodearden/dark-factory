"""B+H integration gate — consumer leg (B5-B6).

Task 2638 (epsilon), PRD ``plans/dashboard-task-runtime-endpoint-prd.md``.
Feeds a DECODED producer-shaped wire payload —
``TaskRuntimeSnapshot.model_validate`` of the exact ``get_task_runtime_state``
envelope shape — into the row shaper, roping the SAME shared contract
(``shared.task_runtime_state``) the producer side
(``orchestrator/tests/test_task_runtime_snapshot.py``) emits onto the wire.
Existing consumer unit tests (``test_active_tasks.py``) construct
``TaskRuntimeEntry``/``TaskRuntimeSnapshot`` by hand and never decode a real
producer emission — so a producer/consumer contract drift would not be
caught there.

No product code (alpha/beta/gamma/delta) is modified — all four are already
merged and green; this is a pure characterization/integration suite (every
test passes on arrival).

Exception: ``test_b6_online_per_task_read_failure_yields_none_started`` was
added later by task 4055 and, unlike the original arrival-green suite, arrived
RED — it drove a one-line data-side fix in ``_minutes_since``.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from shared.task_runtime_state import TaskRuntimeSnapshot

from dashboard.config import DashboardConfig
from dashboard.data.active_tasks import _acquire_and_shape
from dashboard.data.task_snapshot import SnapshotFailure

_NOW = datetime(2026, 7, 16, 12, 0, 0, tzinfo=UTC)
"""The instant these tests stamp against.

Threaded in rather than left to the clock: ``_acquire_and_shape`` stamps both
halves of the unit with the caller's instant, and a test that cannot say what
that instant is cannot check a row's derived age.
"""

# ---------------------------------------------------------------------------
# Scaffolding
# ---------------------------------------------------------------------------


def _shape_task(task_id: int, title: str, status: str) -> dict:
    """Minimal dashboard-shaped task dict (mirrors test_active_tasks.py's _shape_task)."""
    return {
        'id': task_id,
        'title': title,
        'description': '',
        'details': '',
        'status': status,
        'priority': None,
        'dependencies': [],
        'metadata': {},
        'updated_at': None,
    }


@pytest.fixture(autouse=True)
def _clear_the_snapshot_unit():
    """The unit caches per root for 15 s — no test may inherit another's."""
    import dashboard.data.task_snapshot as snapshot_mod

    snapshot_mod.clear_snapshot_cache()
    yield
    snapshot_mod.clear_snapshot_cache()


def _register_fetch_tasks(monkeypatch, tasks: list[dict]) -> None:
    """Monkeypatch the snapshot unit's three reads to a fixed shaped task list.

    The reads live in ``dashboard.data.task_snapshot`` since task 5587, so
    that is where the fakes are registered; ``active_tasks`` holds no fetch
    name to patch.  Each fake honours its real contract — ``fetch_tasks``
    applies ``statuses`` as a server-side row filter and answers in ascending
    id order, ``fetch_status_counts`` tallies the WHOLE tree and
    ``fetch_statuses`` answers only the ids it is asked about — because a fake
    laxer than the real signature is how a call-site regression passes.

    ``timeout`` is accepted-and-ignored: the unit threads its own per-call
    budget into every read, so a stub missing the keyword raises TypeError.
    ``fields`` is ignored too: *tasks* are already shaped.
    """

    async def _fake_fetch_tasks(
        client, config, project_root, *,
        statuses=None, fields=None, timeout=None,
    ):
        rows = list(tasks)
        if statuses is not None:
            rows = [r for r in rows if r.get('status') in statuses]
        rows.sort(key=lambda r: r.get('id') or 0)  # ORDER BY id ASC
        return rows

    async def _fake_fetch_status_counts(client, config, project_root, *, timeout):
        return dict(Counter(r.get('status') for r in tasks if isinstance(r.get('id'), int)))

    async def _fake_fetch_statuses(client, config, project_root, *, ids, timeout=None):
        return {
            r['id']: r.get('status') for r in tasks
            if isinstance(r.get('id'), int) and r['id'] in ids
        }

    monkeypatch.setattr('dashboard.data.task_snapshot.fetch_tasks', _fake_fetch_tasks)
    monkeypatch.setattr(
        'dashboard.data.task_snapshot.fetch_status_counts', _fake_fetch_status_counts,
    )
    monkeypatch.setattr(
        'dashboard.data.task_snapshot.fetch_statuses', _fake_fetch_statuses,
    )


def _producer_wire_entry(
    task_id: int,
    *,
    has_worktree: bool = True,
    loops: int | None = 0,
    attempts: int | None = 0,
    started: str | None = None,
    lane: str | None = None,
    phase: str | None = None,
    lane_state: str | None = None,
    error: str | None = None,
) -> dict:
    """One entry in the get_task_runtime_state wire envelope's 'tasks' list."""
    return {
        'task_id': task_id, 'has_worktree': has_worktree, 'loops': loops,
        'attempts': attempts, 'started': started, 'lane': lane, 'phase': phase,
        'lane_state': lane_state, 'error': error,
    }


def _producer_wire_dict(
    *,
    offline: bool = False,
    offline_reason: str | None = None,
    tasks: list[dict] | None = None,
) -> dict:
    """The exact get_task_runtime_state JSON envelope shape.

    ``offline_reason`` is dashboard-synthesized (task 3517) — the producer
    itself always emits ``None`` — but it travels through this SAME envelope
    and must decode through the SAME shared contract, so it belongs here.
    """
    return {'offline': offline, 'offline_reason': offline_reason, 'tasks': tasks or []}


def _decode(wire: dict) -> TaskRuntimeSnapshot:
    """Decode a producer-shaped wire dict through the SAME shared contract
    the consumer join (``fetch_task_runtime``) decodes in production."""
    return TaskRuntimeSnapshot.model_validate(wire)


def _project_root(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    return root


# ---------------------------------------------------------------------------
# B5 — Consumer join
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b5_producer_wire_entry_populates_row_via_join(dummy_client, monkeypatch, tmp_path):
    """A decoded producer wire entry's loops/attempts/lane/phase/lane_state
    join onto the row: proves the join consumes a REAL decoded producer
    emission (not a hand-built TaskRuntimeEntry) end-to-end.
    """
    fixed = datetime(2026, 7, 16, 12, 0, 0, tzinfo=UTC)
    entry_started = (fixed - timedelta(minutes=7)).isoformat()
    wire = _producer_wire_dict(tasks=[
        _producer_wire_entry(
            42, loops=3, attempts=1, started=entry_started,
            lane='_lane-3', phase='EXECUTE', lane_state='assigned',
        ),
    ])
    snapshot = _decode(wire)

    _register_fetch_tasks(monkeypatch, [_shape_task(42, 'warm task', 'in-progress')])
    root = _project_root(tmp_path, 'warmlane')
    config = DashboardConfig(project_root=root)

    active, snapshot_unit = await _acquire_and_shape(
        dummy_client, config, root, now=fixed, runtime=snapshot,
    )

    assert snapshot_unit.failure is SnapshotFailure.NONE
    assert len(active) == 1
    row = active[0]
    assert row['loops'] == 3
    assert row['attempts'] == 1
    assert row['lane'] == '_lane-3'
    assert row['phase'] == 'EXECUTE'
    assert row['lane_state'] == 'assigned'
    assert row['agent'] == 'claude-task-42'
    assert row['started'] == 7
    assert row['runtime_offline'] is False
    assert row['runtime_status'] == 'ok'


# ---------------------------------------------------------------------------
# B6 — Consumer offline degradation (+ honest-empty contrast)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b6_offline_snapshot_yields_none_not_zero(dummy_client, monkeypatch, tmp_path):
    """runtime=TaskRuntimeSnapshot(offline=True) degrades every runtime-sourced
    field to None (never a fabricated 0) with runtime_offline=True.
    """
    _register_fetch_tasks(monkeypatch, [_shape_task(5, 'stuck task', 'in-progress')])
    root = _project_root(tmp_path, 'downlane')
    config = DashboardConfig(project_root=root)

    active, _snapshot_unit = await _acquire_and_shape(
        dummy_client, config, root, now=_NOW, runtime=TaskRuntimeSnapshot(offline=True),
    )

    assert len(active) == 1
    row = active[0]
    assert row['runtime_offline'] is True
    for key in ('loops', 'attempts', 'started', 'lane', 'phase', 'lane_state'):
        assert row[key] is None, f'expected {key} is None when offline, got {row[key]!r}'
    # No reason on the snapshot -> the honest sentinel, not a guessed diagnosis.
    assert row['runtime_status'] == 'unknown'


@pytest.mark.asyncio
async def test_b6_wire_offline_reason_reaches_the_row(dummy_client, monkeypatch, tmp_path):
    """A wire envelope carrying offline_reason decodes through the SAME shared
    contract and lands on the row as runtime_status (task 3517).

    Ropes the new discriminator end-to-end — decode -> _probe_status ->
    _runtime_fields -> row — rather than only against hand-built models.
    """
    snapshot = _decode(_producer_wire_dict(
        offline=True, offline_reason='deadline_exceeded',
    ))
    assert snapshot.offline_reason == 'deadline_exceeded'

    _register_fetch_tasks(monkeypatch, [_shape_task(5, 'stuck task', 'in-progress')])
    root = _project_root(tmp_path, 'starvedlane')
    config = DashboardConfig(project_root=root)

    active, _snapshot_unit = await _acquire_and_shape(
        dummy_client, config, root, now=_NOW, runtime=snapshot,
    )

    assert len(active) == 1
    row = active[0]
    assert row['runtime_status'] == 'deadline_exceeded'
    assert row['runtime_offline'] is True
    for key in ('loops', 'attempts', 'started', 'lane', 'phase', 'lane_state'):
        assert row[key] is None, f'expected {key} is None when offline, got {row[key]!r}'


@pytest.mark.asyncio
async def test_b6_online_but_task_absent_gets_honest_zero_contrast(dummy_client, monkeypatch, tmp_path):
    """Contrast case: an ONLINE snapshot that simply has no entry for the
    task (``TaskRuntimeSnapshot(tasks=[])``) gets honest 0s, not None --
    offline and honest-empty must stay distinguishable on the data contract
    that feeds rtCell (``dashboard/tests/js/runtime_format.test.mjs``:
    ``rtCell(None) -> '—'``, ``rtCell(0) -> 0`` -- the render leg,
    already surfaced under pytest via test_graph_layout_js.py's node --test
    wrapper).
    """
    _register_fetch_tasks(monkeypatch, [_shape_task(5, 'stuck task', 'in-progress')])
    root = _project_root(tmp_path, 'downlane-online')
    config = DashboardConfig(project_root=root)

    active, _snapshot_unit = await _acquire_and_shape(
        dummy_client, config, root, now=_NOW, runtime=TaskRuntimeSnapshot(tasks=[]),
    )

    assert len(active) == 1
    row = active[0]
    assert row['runtime_offline'] is False
    assert row['runtime_status'] == 'ok'
    assert row['loops'] == 0
    assert row['attempts'] == 0
    assert row['started'] == 0


@pytest.mark.asyncio
async def test_b6_online_per_task_read_failure_yields_none_started(
    dummy_client, monkeypatch, tmp_path,
):
    """Third leg of the three-way contract: an ONLINE snapshot whose entry for
    the task carries a per-task read failure (loops/attempts/started/phase all
    None + a non-empty ``error``) yields None fields with runtime_offline still
    False -- honest error != offline project.

    The full contract, all three legs now covered here: offline -> all None
    (``test_b6_offline_snapshot_yields_none_not_zero``); online + task absent ->
    honest 0 (``test_b6_online_but_task_absent_gets_honest_zero_contrast``);
    online + entry-with-read-failure -> None with runtime_offline False (this
    test). This is the leg ``shared/src/shared/task_runtime_state.py``'s
    honest-failure projection promises -- it reports loops/attempts/phase/
    started as None on a per-task artifact READ FAILURE, "never a fabricated
    0" -- and it is roped through the same decoded-producer-wire path as its
    siblings so the promise is checked against a real producer emission.
    """
    wire = _producer_wire_dict(tasks=[
        _producer_wire_entry(
            5, loops=None, attempts=None, started=None, phase=None,
            lane_state=None, error='artifact read failed',
        ),
    ])
    snapshot = _decode(wire)

    _register_fetch_tasks(monkeypatch, [_shape_task(5, 'flaky task', 'in-progress')])
    root = _project_root(tmp_path, 'flakylane')
    config = DashboardConfig(project_root=root)

    active, _snapshot_unit = await _acquire_and_shape(
        dummy_client, config, root, now=_NOW, runtime=snapshot,
    )

    assert len(active) == 1
    row = active[0]
    assert row['started'] is None, (
        "a per-task read failure must not fabricate '0m running'"
    )
    assert row['loops'] is None
    assert row['attempts'] is None
    assert row['runtime_offline'] is False
