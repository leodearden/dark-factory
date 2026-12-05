"""Wiring tests for task 3535's recovery emission at the reconcile sweep.

The pure half of the mechanism (payload primitives, streak tracker, streak-L1
filer) is pinned in ``test_recovery_emission.py``.  THIS module pins the
harness WIRING: that ``Harness._reconcile_stranded_in_progress`` /
``_reconcile_one_stranded`` actually describe the dispositions they reach, at
the right cadence, WITHOUT moving any of them.

The load-bearing test in here is not any single emission assertion — it is
``TestZeroDispositionChange``, which re-runs each matrix row with
``recovery_emission.enabled`` flipped and demands byte-identical writes.  Task
3535's whole contract is emission BEFORE behavior (PRD
plans/task-escalation-state-graph-prd.md D5); an emission that changed a
disposition would be a defect no amount of correct payload could redeem.

Facts are injected through a stub ground-truth resolver, but the CLASSIFIER is
the real ``classify_recovery`` — so every row's disposition is the production
one and the ``_RECOVERY`` table is never mocked away.
"""

import json
import shutil
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _landing_evidence_helpers import stub_landing_commit_check
from _null_task_escalation import submit_null_task_escalation
from _orch_helpers import (
    wire_clear_claim_then_set_status,
    wire_live_status_from_get_task,
    wire_scheduler_liveness_mock,
)
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.deploy_state import DeployPhase
from shared.task_statuses import TaskStatus

from orchestrator.config import RecoveryEmissionConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.harness import Harness
from orchestrator.merge_lane.landed_outbox import MergeProvenance
from orchestrator.recovery_emission import (
    RECOVERY_VETO_STREAK_ROLE,
    RECOVERY_VETO_STREAK_SENTINEL_PREFIX,
    LeaveReason,
    RecoverySite,
    RecoveryVetoStreakTracker,
    emit_recovery_veto_streak_escalation,
)
from orchestrator.task_ground_truth import (
    BranchState,
    BranchStateKind,
    Claimant,
    ClaimantSource,
    EscalationRef,
    RecoveryAction,
    TruthReport,
    classify_recovery,
)


@pytest.fixture(autouse=True)
def _reset_merge_provenance():
    """MergeProvenance._outbox is a process-global — never leak a bound outbox
    into another test (mirrors the identically-named fixture in
    test_reconcile_stranded.py / test_task_ground_truth.py)."""
    MergeProvenance._outbox = None
    yield
    MergeProvenance._outbox = None


# ---------------------------------------------------------------------------
# Report builders — the injected FACTS.  classify_recovery stays real.
# ---------------------------------------------------------------------------

def _iso(*, secs_ago: float) -> str:
    """An ISO-8601 UTC stamp *secs_ago* seconds in the past."""
    return (datetime.now(UTC) - timedelta(seconds=secs_ago)).isoformat()


def _ref(
    esc_id: str,
    *,
    level: int = 1,
    severity: str = 'blocking',
    category: str = 'needs_human',
    age_secs: float = 300.0,
    members: tuple[str, ...] = (),
) -> EscalationRef:
    """A pinning record, by default one the auto-watcher has NOT yet promoted.

    ``classify_pins`` link 3 buckets levels 1 and 2 identically, so the default
    changes no bucket, payload or signature here; it is level 1 because a
    hold pinned only by L2s files no streak alarm (task 4541), and the alarm
    tests below must keep exercising the path that does.
    """
    return EscalationRef(
        id=esc_id,
        level=level,
        category=category,
        severity=severity,
        created_at=_iso(secs_ago=age_secs),
        members=members,
    )


def _report(
    *,
    db_status: str = TaskStatus.IN_PROGRESS,
    claimant: Claimant | None = None,
    branch: BranchStateKind = BranchStateKind.ON_MAIN,
    sha: str | None = 'a' * 40,
    escalations: list[EscalationRef] | None = None,
    deploy_phase: DeployPhase | None = None,
    store_unavailable: bool = False,
) -> TruthReport:
    return TruthReport(
        db_status=db_status,
        live_claimant=claimant,
        branch_state=BranchState(branch, sha),
        worktree_present=True,
        open_escalations=list(escalations or []),
        deploy_phase=deploy_phase,
        escalation_store_unavailable=store_unavailable,
    )


def _pinned_hold(
    *,
    escalations: list[EscalationRef] | None = None,
    **kw,
) -> TruthReport:
    """A pinned, unclaimed strand that STILL classifies LEAVE — `blocked`.

    Every veto assertion in this module used to be anchored on the
    IN_PROGRESS + no-claimant + ON_MAIN + pinned shape (``_RECOVERY`` row
    (f)).  Task 3539 moved that shape — and the other three pinned
    in-progress branch shapes with it — onto
    :attr:`RecoveryAction.CONVERT_TO_BLOCKED`, because a silent LEAVE left
    the row churning a dispatchable `in-progress` forever (measured: 39
    consecutive ``recovery_vetoed`` over 10.5h on task 3717).  Silencing
    THAT veto is what 3539 is for, so a test still asserting a veto row for
    it would be asserting the defect.

    The veto machinery itself is untouched and keeps a real population: a
    `blocked` task carrying a non-merge-remediable pin is absent from
    ``_RECOVERY`` entirely, falls through to the LEAVE default, and is swept
    (``_RECONCILE_SWEEP_STATUSES`` is {'in-progress', 'blocked'}) — so it
    reaches the same chokepoint with the same ``escalation_pinned`` reason.
    That is the population these tests now ride, and it is also 3539's own
    POST-conversion resting state, which makes it the shape an operator will
    actually be looking at when one of these rows fires.

    NOTE the pin category matters: ``_ref``'s default ``needs_human`` is not
    in ``Harness.MERGE_REMEDIABLE_ESC_CATEGORIES``, so
    ``_only_merge_remediable`` is False and neither sweep-side blocked
    upgrade clause (-> MARK_DONE_WITH_PROVENANCE / -> RE_FILE_ESCALATION)
    fires.  A ``stranded_blocked`` pin here would NOT hold.
    """
    return _report(
        db_status=TaskStatus.BLOCKED,
        escalations=list(escalations or [_ref('esc-1')]),
        **kw,
    )


def _live_claimant() -> Claimant:
    return Claimant(
        run_id='run-live', heartbeat_at=_iso(secs_ago=5.0),
        source=ClaimantSource.IN_MEMORY,
    )


class _StubGroundTruth:
    """Stands in for TaskGroundTruth so a test pins the exact TruthReport.

    ``recovery_for`` composes the REAL ``classify_recovery`` over the injected
    report, exactly as the production resolver does — so a disposition asserted
    here is the one the ``_RECOVERY`` table actually produces, not a mocked
    stand-in.  Only the facts are injected.
    """

    def __init__(self, reports: dict[str, TruthReport]):
        self.escalation_queue = None
        self.reports = reports

    async def recovery_for(self, tid: str) -> tuple[TruthReport, RecoveryAction]:
        report = self.reports[tid]
        return report, classify_recovery(report)


def _bind_reports(harness: Harness, reports: dict[str, TruthReport]) -> _StubGroundTruth:
    """Point *harness* at a stub resolver holding *reports*, and drive the sweep
    over exactly those task ids."""
    stub = _StubGroundTruth(reports)
    harness._get_ground_truth = lambda: stub  # type: ignore[method-assign]
    statuses = {tid: str(r.db_status) for tid, r in reports.items()}
    harness.scheduler.get_statuses = AsyncMock(return_value=(statuses, None))
    harness.scheduler.get_task = AsyncMock(
        side_effect=lambda tid: {'status': statuses.get(tid), 'metadata': {}},
    )
    return stub


# ---------------------------------------------------------------------------
# Event-store readback
# ---------------------------------------------------------------------------

def _rows(harness: Harness, event_type: EventType | None = None) -> list[dict]:
    """Every event row, oldest first, with ``data`` JSON-decoded."""
    conn = sqlite3.connect(str(harness.event_store.db_path))  # type: ignore[union-attr]
    try:
        sql = 'SELECT task_id, event_type, data FROM events'
        params: tuple = ()
        if event_type is not None:
            sql += ' WHERE event_type = ?'
            params = (event_type.value,)
        return [
            {'task_id': tid, 'event_type': et, 'data': json.loads(raw or '{}')}
            for tid, et, raw in conn.execute(sql + ' ORDER BY id', params)
        ]
    finally:
        conn.close()


def _recovery_rows(harness: Harness) -> list[dict]:
    """Both recovery event types, in emission order."""
    return [
        r for r in _rows(harness)
        if r['event_type'] in (
            EventType.recovery_vetoed.value, EventType.recovery_left.value,
        )
    ]


# ---------------------------------------------------------------------------
# Harness fixture — the reconcile-sweep subset of test_reconcile_stranded.py's,
# plus a REAL EventStore and a REAL EscalationQueue on tmp_path (so JSON
# round-tripping and queue dedup are exercised for real, not mocked).
# ---------------------------------------------------------------------------

@pytest.fixture
def harness(tmp_path: Path, mock_orch_config):
    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        h = Harness(mock_orch_config)

    h.scheduler = MagicMock()
    wire_scheduler_liveness_mock(h.scheduler)
    wire_clear_claim_then_set_status(h.scheduler)
    wire_live_status_from_get_task(h.scheduler)
    h.scheduler.get_tasks = AsyncMock(return_value=[])
    h.scheduler.get_statuses = AsyncMock(return_value=({}, None))
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.mark_done = AsyncMock()

    h.git_ops.worktree_base = (tmp_path / '.worktrees').resolve()
    h.git_ops.cleanup_worktree = AsyncMock(
        side_effect=lambda path, tid: shutil.rmtree(path, ignore_errors=True),
    )
    h.git_ops.is_ancestor = AsyncMock(return_value=False)
    h.git_ops.resolve_branch_sha = AsyncMock(return_value='b' * 40)
    h.git_ops.find_merge_marker = AsyncMock(return_value=None)
    h.git_ops.find_task_citation_commit = AsyncMock(return_value='b' * 40)
    h.git_ops.warm_lane_ref_is_degenerate = AsyncMock(return_value=False)
    stub_landing_commit_check(h.git_ops, merge=False)
    h._branch_is_degenerate = AsyncMock(return_value=False)

    # Real collaborators — the emission path writes to both.
    h.event_store = EventStore(tmp_path / 'runs.db', 'run-test')
    h._escalation_queue = EscalationQueue(tmp_path / 'escalations')

    # A REAL config model: mock_orch_config's spec'd MagicMock would hand the
    # streak predicate a MagicMock threshold, which the emitter's fail-open
    # guard would swallow — hiding whatever this suite meant to assert.
    h.config.recovery_emission = RecoveryEmissionConfig()
    h.config.stranded_blocked_escalate_enabled = False

    return h


# ---------------------------------------------------------------------------
# Boundary #9 — a pinned, unclaimed strand on landing evidence classifies
# LEAVE.  The MARK_DONE the evidence would otherwise justify is VETOED, and
# until task 3535 that veto was completely silent.
#
# RE-ANCHORED BY TASK 3539 (sanctioned fixture repair, esc-3539-1).  The
# boundary was originally stated over ``_RECOVERY`` row (f) — IN_PROGRESS +
# no claimant + ON_MAIN + open escalation.  3539 remapped that row (and the
# three sibling pinned in-progress branch shapes) to CONVERT_TO_BLOCKED
# precisely so this veto STOPS being a silent, forever-churning hold, so the
# in-progress shape no longer emits a veto row and can no longer carry the
# boundary.  The contract itself is unchanged and still has a live
# population: the same facts on a `blocked` task (see ``_pinned_hold``) still
# fall through to LEAVE with reason ``escalation_pinned`` — and that is the
# state 3539 CONVERTS the in-progress row into, so this class now describes
# the veto exactly where an operator will meet it.  What is asserted here is
# the same veto, moved; no assertion was weakened or deleted.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestBoundary9VetoIsDescribed:
    async def test_pinned_on_main_task_is_left_alone(self, harness):
        """The disposition half: nothing is written, exactly as before."""
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert harness.scheduler.set_task_status.await_count == 0, (
            'boundary #9 must remain a LEAVE — emission may not flip a status'
        )
        assert harness.scheduler.mark_done.await_count == 0

    async def test_pinned_on_main_task_emits_one_vetoed_row(self, harness):
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        rows = _recovery_rows(harness)
        assert len(rows) == 1, f'expected exactly one recovery row, got {rows}'
        assert rows[0]['event_type'] == EventType.recovery_vetoed.value
        assert rows[0]['task_id'] == 'T1', (
            'task_id must be a first-class column so the row joins against '
            'task_completed / escalation_created'
        )

    async def test_vetoed_payload_carries_the_full_key_set(self, harness):
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        data = _recovery_rows(harness)[0]['data']
        assert set(data) == {
            'task_id', 'site', 'shape', 'reason', 'escalation_ids',
            'ages_secs', 'measured_at', 'store_unavailable', 'streak',
        }
        assert data['task_id'] == 'T1'
        assert data['site'] == 'reconcile_sweep'
        assert data['reason'] == 'escalation_pinned'
        assert data['store_unavailable'] is False
        assert data['streak'] == 1

    async def test_vetoed_payload_names_the_shape_that_was_classified(self, harness):
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        # The rendered key of the shape that was classified: blocked, no live
        # claimant, on main, escalation present, no deploy phase.  Absent from
        # `_RECOVERY` entirely (its only blocked row, (g), keys
        # has_open_escalation=False), so it reaches LEAVE via the table's
        # fail-safe default — which is exactly the hold this row describes.
        assert _recovery_rows(harness)[0]['data']['shape'] == (
            'blocked|false|on_main|true|-'
        )

    async def test_vetoed_payload_names_the_pinning_ids(self, harness):
        _bind_reports(harness, {
            'T1': _pinned_hold(escalations=[_ref('esc-2'), _ref('esc-1')]),
        })

        await harness._reconcile_stranded_in_progress(mid_run=False)

        buckets = _recovery_rows(harness)[0]['data']['escalation_ids']
        flat = sorted(i for ids in buckets.values() for i in ids)
        assert flat == ['esc-1', 'esc-2'], (
            'the operator-visible payoff of this task is naming WHICH records '
            'held the strand'
        )

    async def test_vetoed_payload_ages_each_pinning_id_by_id(self, harness):
        _bind_reports(harness, {
            'T1': _pinned_hold(escalations=[
                _ref('esc-1', age_secs=300.0), _ref('esc-2', age_secs=90.0),
            ]),
        })

        await harness._reconcile_stranded_in_progress(mid_run=False)

        ages = _recovery_rows(harness)[0]['data']['ages_secs']
        assert set(ages) == {'esc-1', 'esc-2'}, 'ages join by id, never by position'
        assert 250.0 < ages['esc-1'] < 400.0
        assert 60.0 < ages['esc-2'] < 200.0

    async def test_vetoed_payload_stamps_an_iso_utc_measured_at(self, harness):
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        stamp = datetime.fromisoformat(
            _recovery_rows(harness)[0]['data']['measured_at'],
        )
        assert stamp.tzinfo is not None, 'measured_at must be tz-aware'
        assert abs((datetime.now(UTC) - stamp).total_seconds()) < 120

    async def test_one_pass_emits_once_despite_two_veto_sites(self, harness):
        """The LEAVE chokepoint and the open-escalation early-return both see
        this task in the SAME pass.  Emitting at both would double every
        boundary-#9 row and silently double any consumer's counts."""
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert len(_recovery_rows(harness)) == 1


# ---------------------------------------------------------------------------
# The healthy majority must stay silent, or it buries the strand signal.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestNoStormForHealthyTasks:
    async def test_live_claimant_leave_emits_nothing(self, harness):
        _bind_reports(harness, {'T1': _report(claimant=_live_claimant())})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert _recovery_rows(harness) == [], (
            'a running task is the healthy majority of every sweep; emitting '
            'for it would drown the strands this task exists to surface'
        )

    async def test_live_claimant_with_open_escalation_still_emits_nothing(self, harness):
        """Held AND pinned is still just "running" — link 1 of the precedence
        chain outranks the veto for exactly this reason."""
        _bind_reports(harness, {
            'T1': _report(claimant=_live_claimant(), escalations=[_ref('esc-1')]),
        })

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert _recovery_rows(harness) == []

    async def test_acted_on_tasks_emit_nothing(self, harness):
        """REVERT_TO_PENDING is an action, not a hold — leave_reason returns
        None for it, so no row may claim the task was held."""
        _bind_reports(harness, {
            'T1': _report(branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None),
        })

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert _recovery_rows(harness) == []


# ---------------------------------------------------------------------------
# Cadence: emission is signature-transition-gated, not one-row-per-observation.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestQuietRepeats:
    async def test_second_sweep_with_identical_signature_adds_no_row(self, harness):
        harness.config.recovery_emission = RecoveryEmissionConfig(
            veto_streak_threshold=3,
        )
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)
        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert len(_recovery_rows(harness)) == 1, (
            'an unchanged hold is the SAME fact re-observed; re-emitting it '
            'every sweep is the INV-4 storm this gating exists to prevent'
        )

    async def test_the_threshold_crossing_sweep_speaks_once_more(self, harness):
        """should_emit_event's SECOND clause: the event store must record the
        moment the streak reached the alarm threshold, even though the
        signature has not changed since sweep 1."""
        harness.config.recovery_emission = RecoveryEmissionConfig(
            veto_streak_threshold=3,
        )
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        for _ in range(5):
            await harness._reconcile_stranded_in_progress(mid_run=False)

        rows = _recovery_rows(harness)
        assert [r['data']['streak'] for r in rows] == [1, 3], (
            'exactly two rows: the new hold, and the threshold crossing — '
            'sweeps 4 and 5 must stay quiet forever after'
        )

    async def test_changed_pinning_id_set_re_emits(self, harness):
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})
        await harness._reconcile_stranded_in_progress(mid_run=False)

        # A different record now holds the task — a genuinely new fact.
        stub.reports['T1'] = _pinned_hold(escalations=[_ref('esc-1'), _ref('esc-9')])
        await harness._reconcile_stranded_in_progress(mid_run=False)

        rows = _recovery_rows(harness)
        assert len(rows) == 2
        second = sorted(
            i for ids in rows[1]['data']['escalation_ids'].values() for i in ids
        )
        assert second == ['esc-1', 'esc-9']

    async def test_repeat_sweeps_still_charge_the_streak(self, harness):
        """Quiet does not mean unobserved: the streak keeps climbing so the L1
        detector can fire even while no event row is written."""
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        for _ in range(3):
            await harness._reconcile_stranded_in_progress(mid_run=False)

        assert harness._recovery_veto_tracker.streak('reconcile_sweep', 'T1') == 3


# ---------------------------------------------------------------------------
# The store-correctness third state, made visible.
# ---------------------------------------------------------------------------

def _unreadable_store_leave() -> TruthReport:
    """A LEAVE reached while the escalation store could not be READ.

    FAILED is one of the deliberately-unmapped deploy phases, so this shape is
    absent from ``_RECOVERY`` and falls through to LEAVE while carrying an
    empty open_escalations list — the exact shape a store outage produces.
    """
    return _report(
        branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
        deploy_phase=DeployPhase.FAILED, store_unavailable=True,
    )


@pytest.mark.asyncio
class TestStoreUnavailableIsNamed:
    async def test_unreadable_store_emits_recovery_left(self, harness):
        _bind_reports(harness, {'T1': _unreadable_store_leave()})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        rows = _recovery_rows(harness)
        assert len(rows) == 1
        assert rows[0]['event_type'] == EventType.recovery_left.value, (
            'nothing VETOED this task — the store simply could not be read, '
            'which is a fall-through, not a hold'
        )

    async def test_unreadable_store_payload_says_so(self, harness):
        _bind_reports(harness, {'T1': _unreadable_store_leave()})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        data = _recovery_rows(harness)[0]['data']
        assert data['reason'] == 'escalation_store_unavailable'
        assert data['store_unavailable'] is True
        assert data['escalation_ids'] == {} or not any(
            data['escalation_ids'].values()
        ), 'an unreadable store yields no ids — never a falsely-empty veto'

    async def test_unreadable_store_does_not_change_the_disposition(self, harness):
        """The flag is EMITTED, never folded into the shape key — a store
        outage must not turn a revert into a hold."""
        _bind_reports(harness, {
            'T1': _report(
                branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
                store_unavailable=True,
            ),
        })
        harness._revert_in_progress_if_no_live_claimant = AsyncMock(
            return_value='reverted',
        )

        await harness._reconcile_stranded_in_progress(mid_run=False)

        harness._revert_in_progress_if_no_live_claimant.assert_awaited_once()
        assert _recovery_rows(harness) == [], 'an ACTION is not a hold'


# ---------------------------------------------------------------------------
# THE load-bearing contract.  Emission before behavior: flipping the kill
# switch must change what is OBSERVED and nothing else.
# ---------------------------------------------------------------------------

def _matrix_rows() -> dict[str, tuple[TruthReport, RecoveryAction]]:
    """One report per recovery action, each asserted to classify as named."""
    rows = {
        # Task 3539 re-anchor: the pinned IN_PROGRESS shape this row used to
        # ride now classifies CONVERT_TO_BLOCKED (see _pinned_hold).  The
        # LEAVE arm of the matrix moves onto the pinned `blocked` shape, which
        # is still a genuine hold.
        'leave_pinned': (
            _pinned_hold(), RecoveryAction.LEAVE,
        ),
        # Task 3539's new action, held to the SAME byte-identity contract as
        # the four it joins: the pinned in-progress strand the table now
        # converts.  Its applier ships behind `convert_to_blocked_enforce`
        # (default False), so like every row here it must write identically
        # with emission on and off.
        'convert_to_blocked': (
            _report(escalations=[_ref('esc-1')]),
            RecoveryAction.CONVERT_TO_BLOCKED,
        ),
        'revert_to_pending': (
            _report(branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None),
            RecoveryAction.REVERT_TO_PENDING,
        ),
        'mark_done_with_provenance': (
            _report(), RecoveryAction.MARK_DONE_WITH_PROVENANCE,
        ),
        're_file_escalation': (
            _report(
                branch=BranchStateKind.GONE_NO_MARKER, sha=None,
                deploy_phase=DeployPhase.RAN,
            ),
            RecoveryAction.RE_FILE_ESCALATION,
        ),
    }
    for name, (report, expected) in rows.items():
        assert classify_recovery(report) is expected, (
            f'matrix row {name!r} no longer classifies {expected} — the row is '
            f'stale, not the emission code'
        )
    return rows


@pytest.mark.asyncio
class TestZeroDispositionChange:
    @staticmethod
    async def _run(harness, report: TruthReport) -> dict:
        """Run one sweep and return every write the harness performed.

        The two APPLIERS are spied rather than executed: this test is about
        which disposition was reached, and running the real appliers would drag
        in git archaeology that has nothing to do with emission.
        """
        _bind_reports(harness, {'T1': report})
        harness._revert_in_progress_if_no_live_claimant = AsyncMock(
            return_value='reverted',
        )
        harness._mark_in_progress_done = AsyncMock(return_value=True)
        harness._delivered_checks_block = AsyncMock(return_value=None)

        with patch(
            'orchestrator.harness.validate_attributed_landing',
            AsyncMock(return_value=MagicMock(accepted=True)),
        ):
            result = await harness._reconcile_stranded_in_progress(mid_run=False)

        return {
            'result': result,
            'reverts': harness._revert_in_progress_if_no_live_claimant.await_count,
            'mark_dones': harness._mark_in_progress_done.await_count,
            'status_writes': [
                (c.args, sorted(c.kwargs))
                for c in harness.scheduler.set_task_status.await_args_list
            ],
            'escalations': sorted(
                e.id for e in _queue(harness).get_by_task(
                    'T1', status='pending',
                )
            ),
        }

    @pytest.mark.parametrize('row_name', list(_matrix_rows()))
    async def test_writes_are_identical_with_emission_on_and_off(self, harness, row_name):
        report, _expected = _matrix_rows()[row_name]

        harness.config.recovery_emission = RecoveryEmissionConfig(enabled=True)
        with_emission = await TestZeroDispositionChange._run(harness, report)

        # Fresh recorders + a fresh tracker, so run two is not influenced by
        # run one's bookkeeping.
        harness.scheduler.set_task_status = AsyncMock()
        harness._recovery_veto_tracker.clear('reconcile_sweep', 'T1')
        harness.config.recovery_emission = RecoveryEmissionConfig(enabled=False)
        without_emission = await TestZeroDispositionChange._run(harness, report)

        assert with_emission == without_emission, (
            f'row {row_name!r}: emission moved a disposition — this is the one '
            f'failure mode task 3535 may not have'
        )

    async def test_disabled_emission_writes_no_rows(self, harness):
        harness.config.recovery_emission = RecoveryEmissionConfig(enabled=False)
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert _recovery_rows(harness) == [], (
            'the kill switch must actually silence the detector'
        )

    async def test_emission_never_files_against_the_real_task(self, harness):
        """A record on the real task id would be read by every veto predicate —
        an observability signal mutating into a disposition change."""
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await harness._reconcile_stranded_in_progress(mid_run=False)

        assert _queue(harness).get_by_task('T1', status='pending') == []

    async def test_a_broken_event_store_never_disturbs_the_sweep(self, harness):
        """Telemetry is fire-and-forget: a store fault must not strand a task
        the sweep would otherwise have recovered."""
        harness.event_store = MagicMock()
        harness.event_store.emit.side_effect = OSError('disk full')
        _bind_reports(harness, {
            'T1': _report(branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None),
        })
        harness._revert_in_progress_if_no_live_claimant = AsyncMock(
            return_value='reverted',
        )

        result = await harness._reconcile_stranded_in_progress(mid_run=False)

        assert result == 1
        harness._revert_in_progress_if_no_live_claimant.assert_awaited_once()


# ---------------------------------------------------------------------------
# BOUNDARY #17 — the N-consecutive-vetoes alarm, end to end.
#
# The streak L1 is the only part of task 3535 that WRITES to the escalation
# queue, so it is also the only part that could break the zero-behavior-change
# contract.  It writes against a SENTINEL id for exactly that reason: a record
# on the real task id would be read back by every veto predicate — including
# the one that observed the hold — turning an observability signal into a
# disposition change.  ``test_the_alarm_never_touches_the_subject_task`` is the
# load-bearing assertion of this whole section.
# ---------------------------------------------------------------------------

class _FakeClock:
    """A monotonic clock the sweep cadence can be driven by, deterministically.

    The alarm predicate is two-dimensional (streak AND elapsed span), so a test
    that could not control time could only ever exercise one half of it.
    """

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, secs: float) -> None:
        self.now += secs


#: The production sweep interval both charging sites run at
#: (``stranded_reconcile_interval_secs`` / ``deterministic_recon_sweep_interval_secs``).
_SWEEP_INTERVAL = 900.0


@pytest.fixture
def clocked(harness):
    """(harness, clock) whose veto tracker rides an injected monotonic clock."""
    clock = _FakeClock()
    harness._recovery_veto_tracker = RecoveryVetoStreakTracker(clock=clock)
    return harness, clock


async def _sweeps(harness, clock, count: int, *, interval: float = _SWEEP_INTERVAL):
    """Run *count* sweeps *interval* seconds apart, as the real loop would."""
    for i in range(count):
        if i:
            clock.advance(interval)
        await harness._reconcile_stranded_in_progress(mid_run=False)


def _queue(harness) -> EscalationQueue:
    return harness._escalation_queue


def _alarms(harness, tid: str = 'T1') -> list:
    """Pending veto-streak alarms filed against *tid*'s SENTINEL id."""
    return _queue(harness).get_by_task(
        f'{RECOVERY_VETO_STREAK_SENTINEL_PREFIX}{tid}', status='pending',
    )


def _outside_l2(
    queue: EscalationQueue,
    esc_id: str,
    *,
    members: tuple[str, ...],
    task_id: str = '9',
    severity: str = 'blocking',
) -> Escalation:
    """A pending cluster L2 the auto-watcher filed under ANOTHER task id."""
    l2 = Escalation(
        id=esc_id, task_id=task_id, agent_role='escalation-watcher-auto',
        severity=severity, category='risk_identified', summary='cluster',
        level=2, members=list(members),
    )
    queue.submit(l2)
    return l2


def _count_pending_scans(monkeypatch, queue: EscalationQueue) -> list[None]:
    """One entry per ``queue.get_pending()`` call — each a full root scan."""
    scans: list[None] = []
    real = queue.get_pending

    def counted():
        scans.append(None)
        return real()

    monkeypatch.setattr(queue, 'get_pending', counted)
    return scans


@pytest.mark.asyncio
class TestVetoStreakAlarm:
    async def test_the_first_two_sweeps_file_nothing(self, clocked):
        """Two sweeps is contention, not an incident."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 2)

        assert _alarms(harness) == []

    async def test_the_threshold_crossing_sweep_files_exactly_one_l1(self, clocked):
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 3)

        alarms = _alarms(harness)
        assert len(alarms) == 1, f'expected one alarm, got {alarms}'
        assert alarms[0].level == 1, 'the streak alarm is an L1, not a page'
        assert alarms[0].severity == 'blocking'

    async def test_further_sweeps_never_file_a_second(self, clocked):
        """Boundary #17, "no storm": a hold that lasts a week is ONE alarm."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 8)

        assert len(_alarms(harness)) == 1

    async def test_the_alarm_names_the_task_the_site_and_the_hold(self, clocked):
        """An operator must be able to act on the alarm without a second query."""
        harness, clock = clocked
        _bind_reports(harness, {
            'T1': _pinned_hold(escalations=[_ref('esc-1', age_secs=4200.0)]),
        })

        await _sweeps(harness, clock, 3)

        body = ' '.join((_alarms(harness)[0].summary, _alarms(harness)[0].detail))
        assert 'T1' in body, 'the REAL task id, not just the sentinel'
        assert 'reconcile_sweep' in body, 'which site observed the streak'
        assert 'esc-1' in body, 'which record has been holding it'
        assert '3' in body, 'the streak that tripped the alarm'
        assert 'escalation_pinned' in body

    async def test_the_alarm_never_touches_the_subject_task(self, clocked):
        """THE zero-behavior-change assertion of this section.

        A record filed on the real id would be returned by
        ``_resolve_open_escalations`` on the very next sweep, deepening the
        hold that filing it merely observed.
        """
        harness, clock = clocked
        report = _pinned_hold(escalations=[_ref('esc-1')])
        _bind_reports(harness, {'T1': report})

        await _sweeps(harness, clock, 5)

        assert len(_alarms(harness)) == 1, 'precondition: the alarm did fire'
        assert _queue(harness).get_by_task('T1', status='pending') == [], (
            'the subject task\'s own pending set must be untouched by the alarm'
        )
        assert classify_recovery(report) is RecoveryAction.LEAVE, (
            'and its classification must be exactly what it was before'
        )
        assert harness.scheduler.set_task_status.await_count == 0
        assert harness.scheduler.mark_done.await_count == 0

    async def test_the_crossing_sweep_also_writes_its_event_row(self, clocked):
        """The event store must record the MOMENT the alarm was filed, even
        though the veto signature has not changed since sweep 1 — otherwise the
        L1 and the event stream disagree about when the hold became an
        incident."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 3)

        assert [r['data']['streak'] for r in _recovery_rows(harness)] == [1, 3]
        assert len(_alarms(harness)) == 1

    async def test_a_changed_signature_restarts_the_streak(self, clocked):
        """An alarm may only ever describe N genuinely IDENTICAL vetoes.

        Four consecutive held sweeps, but the pinning set changed midway, so
        the longest identical run is two — no alarm.
        """
        harness, clock = clocked
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 2)
        stub.reports['T1'] = _pinned_hold(escalations=[_ref('esc-9')])
        await _sweeps(harness, clock, 2)

        assert _alarms(harness) == []
        assert harness._recovery_veto_tracker.streak('reconcile_sweep', 'T1') == 2

    async def test_a_fast_streak_alone_does_not_alarm(self, clocked):
        """The SECOND dimension.  Three sweeps seconds apart is a retry loop or
        a test fixture, not a task stranded for half an hour — and a per-tick
        site that ever charged this counter must not be able to page anyone
        seconds after a strand appears."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 6, interval=1.0)

        assert _alarms(harness) == [], (
            'streak >= threshold is necessary but not sufficient'
        )

    async def test_the_threshold_is_honoured_from_config(self, clocked):
        """The crossing moves when an operator retunes the (green-tier) knob."""
        harness, clock = clocked
        harness.config.recovery_emission = RecoveryEmissionConfig(
            veto_streak_threshold=2,
        )
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 1, interval=1600.0)
        assert _alarms(harness) == []

        await _sweeps(harness, clock, 2, interval=1600.0)
        assert len(_alarms(harness)) == 1

    async def test_the_kill_switch_stops_the_l1_but_not_the_events(self, clocked):
        """``streak_escalation_enabled`` is the narrow switch for the only part
        that writes to the queue — silencing it must not blind the sweep."""
        harness, clock = clocked
        harness.config.recovery_emission = RecoveryEmissionConfig(
            streak_escalation_enabled=False,
        )
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 5)

        assert _alarms(harness) == []
        assert [r['data']['streak'] for r in _recovery_rows(harness)] == [1, 3], (
            'the events are a separate, cheaper signal and keep flowing'
        )


@pytest.mark.asyncio
class TestVetoStreakAlarmRecovery:
    """The resolve half is not polish: without it the ``has_open_l1`` dedup
    would silence this detector for that task for the life of the queue."""

    async def test_the_alarm_auto_resolves_when_the_veto_stops(self, clocked):
        harness, clock = clocked
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})
        await _sweeps(harness, clock, 3)
        assert len(_alarms(harness)) == 1, 'precondition: the alarm did fire'

        # The operator resolves the pinning record; the next sweep finds the
        # task recoverable and acts on it as it always would have.  Unpinned,
        # a `blocked` task on an unmerged branch is the sweep's
        # RE_FILE_ESCALATION shape (the second blocked-side upgrade clause) —
        # an ACTION, so no veto is emitted and the alarm must release.  The
        # backstop's own writes are already disarmed by the fixture's
        # `stranded_blocked_escalate_enabled = False`, so this sweep leaves no
        # record of its own to confuse the assertions below.
        stub.reports['T1'] = _report(
            db_status=TaskStatus.BLOCKED,
            branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
        )
        await _sweeps(harness, clock, 1)

        assert _alarms(harness) == [], 'a resolved condition must not hold a blocker'
        assert 'T1' not in harness._recovery_streak_filed_at, (
            'the memo must be dropped with it, or a later recurrence would be '
            'short-circuited before it ever reached the queue'
        )
        assert harness._recovery_veto_tracker.streak('reconcile_sweep', 'T1') == 0, (
            'the tracker entry is POPPED, so the dict stays proportional to '
            'currently-held tasks over a weeks-long run'
        )

    async def test_a_later_recurrence_files_again(self, clocked):
        """The whole point of the resolve half."""
        harness, clock = clocked
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})
        await _sweeps(harness, clock, 3)
        stub.reports['T1'] = _report(
            db_status=TaskStatus.BLOCKED,
            branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
        )
        await _sweeps(harness, clock, 1)
        assert _alarms(harness) == [], 'precondition: the first alarm resolved'

        stub.reports['T1'] = _pinned_hold(escalations=[_ref('esc-1')])
        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1, (
            'a task that strands again must alarm again — a detector that '
            'fires once per task per queue lifetime is not a detector'
        )

    async def test_a_healthy_task_never_pays_for_the_resolve_check(self, clocked):
        """The release path runs for EVERY swept task, so it must not put a
        pending-queue scan on the healthy path."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _report(claimant=_live_claimant())})
        harness._escalation_queue = MagicMock(wraps=harness._escalation_queue)

        await _sweeps(harness, clock, 3)

        assert harness._escalation_queue.has_open_l1.call_count == 0
        assert harness._escalation_queue.submit.call_count == 0


@pytest.mark.asyncio
class TestHumanParkedHoldsDoNotAlarm:
    """Task 4541 RC#1, end to end through the reconcile sweep's adapter.

    A hold whose every pin is already an L2 is in front of a human, so the
    alarm — whose trigger was "a human-facing escalation is still open" —
    must not file, and must not be regenerated when an operator closes it.
    """

    async def test_a_hold_pinned_only_by_an_l2_files_no_alarm(self, clocked):
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=2)])})

        await _sweeps(harness, clock, 8)

        assert _alarms(harness) == []

    async def test_suppression_is_not_blindness(self, clocked):
        """The veto rows still name the pin; only the queue write is skipped."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=2)])})

        await _sweeps(harness, clock, 8)

        rows = _recovery_rows(harness)
        assert [r['data']['streak'] for r in rows] == [1, 3]
        assert all(r['event_type'] == EventType.recovery_vetoed.value for r in rows)
        assert all('esc-1' in json.dumps(r['data']) for r in rows)

    async def test_an_unpromoted_pin_still_alarms_at_the_threshold(self, clocked):
        """COUNTER-SIGNAL: an L1 pin is not yet in front of a human."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 2)
        assert _alarms(harness) == []
        clock.advance(_SWEEP_INTERVAL)
        await _sweeps(harness, clock, 1)

        assert len(_alarms(harness)) == 1

    async def test_closing_the_alarm_after_promotion_does_not_regenerate_it(
        self, clocked,
    ):
        """FOREVER-LOOP REGRESSION: the ``esc-recovery-veto-streak-backlog-*`` cycle."""
        harness, clock = clocked
        stub = _bind_reports(
            harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])},
        )
        await _sweeps(harness, clock, 3)
        (alarm,) = _alarms(harness)
        _queue(harness).resolve(
            alarm.id, 'the pin is with a human now', resolved_by='interactive',
        )
        stub.reports['T1'] = _pinned_hold(escalations=[_ref('esc-1', level=2)])

        await _sweeps(harness, clock, 8)

        assert _alarms(harness) == []

    async def test_the_knob_restores_the_old_filing(self, clocked):
        harness, clock = clocked
        harness.config.recovery_emission = RecoveryEmissionConfig(
            streak_escalation_suppress_human_parked=False,
        )
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=2)])})

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    async def test_a_mixed_pin_set_alarms(self, clocked):
        harness, clock = clocked
        _bind_reports(harness, {
            'T1': _pinned_hold(escalations=[_ref('a', level=2), _ref('b', level=1)]),
        })

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    async def test_a_hold_pinned_by_an_l2_and_its_member_l1_files_no_alarm(self, clocked):
        """Task 7709: the promoted hold — the L1 stays open beside the L2 that
        names it in members until the L2's cascade closes it."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[
            _ref('esc-1', level=1), _ref('esc-2', level=2, members=('esc-1',)),
        ])})

        await _sweeps(harness, clock, 8)

        assert _alarms(harness) == []

    async def test_an_l1_beside_an_l2_that_does_not_hold_it_still_alarms(self, clocked):
        """COUNTER-SIGNAL: an L2 holding some other id leaves the L1 unpromoted."""
        harness, clock = clocked
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[
            _ref('esc-1', level=1), _ref('esc-2', level=2, members=('esc-other',)),
        ])})

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    # -- task 7716: the L2 holding the L1 was filed under ANOTHER task id --

    async def test_an_l1_held_by_an_l2_filed_under_another_task_files_no_alarm(
        self, clocked,
    ):
        """``promote_to_l2`` mints a cluster L2 under one task id, so the task's
        own read never sees it; the pending queue does."""
        harness, clock = clocked
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',))
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 8)

        assert _alarms(harness) == []

    async def test_outside_holder_suppression_is_not_blindness(self, clocked):
        """The veto rows still name the task's own pin, and never the outside L2."""
        harness, clock = clocked
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',))
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 8)

        rows = _rows(harness, EventType.recovery_vetoed)
        assert rows
        assert all('esc-1' in json.dumps(r['data']) for r in rows)
        assert not [r for r in rows if 'esc-9-2' in json.dumps(r['data'])]

    async def test_an_outside_l2_holding_another_id_still_alarms(self, clocked):
        """COUNTER-SIGNAL: the outside L2 leaves this task's L1 unpromoted."""
        harness, clock = clocked
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-other',))
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    async def test_a_resolved_outside_l2_holds_nothing(self, clocked):
        """COUNTER-SIGNAL: a closed L2 is no longer in front of anyone."""
        harness, clock = clocked
        holder = _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',))
        _queue(harness).resolve(holder.id, 'answered', resolution_class='actionable')
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    async def test_an_info_outside_l2_holds_nothing(self, clocked):
        """COUNTER-SIGNAL: link 1 makes an info L2 an annotation, not a handoff."""
        harness, clock = clocked
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',), severity='info')
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})

        await _sweeps(harness, clock, 3)

        assert len(_alarms(harness)) == 1

    async def test_each_sweep_scans_the_pending_queue_once_per_held_task(
        self, clocked, monkeypatch,
    ):
        harness, clock = clocked
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',))
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})
        scans = _count_pending_scans(monkeypatch, _queue(harness))

        await _sweeps(harness, clock, 3)

        assert len(scans) == 3

    async def test_with_the_suppression_off_no_sweep_scans_the_pending_queue(
        self, clocked, monkeypatch,
    ):
        """Every pending read is a root scan, and with the knob off no filing
        reads the answer."""
        harness, clock = clocked
        harness.config.recovery_emission = RecoveryEmissionConfig(
            streak_escalation_suppress_human_parked=False,
        )
        _outside_l2(_queue(harness), 'esc-9-2', members=('esc-1',))
        _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1', level=1)])})
        scans = _count_pending_scans(monkeypatch, _queue(harness))

        await _sweeps(harness, clock, 3)

        assert scans == []
        assert len(_alarms(harness)) == 1


@pytest.mark.asyncio
class TestPerTickSitesNeverCharge:
    """Only the SWEEP-frequency sites charge the counter.

    The dispatch gate and the scheduler's blocked-redispatch phase run per
    dispatch TICK — seconds apart, not 900s apart — so charging them would file
    a blocking L1 within seconds of a hold appearing.  The span dimension is
    the belt-and-braces backstop; this is the primary guard.
    """

    async def test_hammering_the_dispatch_gate_never_files_an_l1(self, harness):
        _queue(harness).submit(Escalation(
            id='esc-T1-1', task_id='T1', agent_role='implementer',
            severity='blocking', category='design_concern',
            summary='an open handoff on task T1', level=1,
        ))
        harness.scheduler.get_task = AsyncMock(
            return_value={'id': 'T1', 'metadata': {}},
        )
        harness._mark_in_progress_done = AsyncMock()

        for _ in range(30):
            assert await harness._already_landed_dispatch_gate('T1') is False

        assert _alarms(harness) == [], (
            'a per-tick site charging this counter would page an operator '
            'seconds after a hold appeared, not after three 900s sweeps'
        )


# ---------------------------------------------------------------------------
# AMENDMENT (review cycle 1) — the two adapters cannot drift on the signature
# ---------------------------------------------------------------------------


class TestBothAdaptersAgreeOnTheVetoSignature:
    """``Harness`` and ``Scheduler`` must sign the same hold identically.

    The veto signature is the one string in this mechanism whose FORMAT is
    load-bearing: the tracker decides "unchanged hold, stay quiet" versus "new
    fact, emit" by comparing two of them.  Spelled per-site (as it was), the
    same hold observed at a sweep site and at a tick site could produce unequal
    signatures and the two sites' cadence gating would diverge with nothing
    failing anywhere.  Both now route through
    ``recovery_emission.veto_signature``; these tests pin the AGREEMENT rather
    than the shared call, so an inlined copy would fail here even if it
    happened to compile.

    Asserted through the tracker's public API: an adapter that recorded
    exactly *sig* makes a follow-up ``observe`` with *sig* a non-transition.
    """

    def _bare_harness(self):
        from orchestrator.recovery_emission import RecoveryVetoStreakTracker

        h = Harness.__new__(Harness)
        h.config = MagicMock()
        h.config.recovery_emission = RecoveryEmissionConfig()
        h.event_store = None
        h._escalation_queue = None
        h._recovery_veto_tracker = RecoveryVetoStreakTracker()
        h._recovery_process_notices = set()
        return h

    def _bare_scheduler(self):
        from orchestrator.recovery_emission import RecoveryVetoStreakTracker
        from orchestrator.scheduler import Scheduler

        s = Scheduler.__new__(Scheduler)
        s.config = MagicMock()
        s.config.recovery_emission = RecoveryEmissionConfig()
        s.event_store = None
        s._recovery_veto_tracker = RecoveryVetoStreakTracker()
        return s

    def _hold(self):
        """One hold, described by both adapters: same reason, shape, records."""
        from orchestrator.recovery_emission import LeaveReason

        rows = [
            Escalation(
                id='esc-b', task_id='T1', agent_role='implementer',
                severity='blocking', category='infra_issue', summary='held',
                level=1,
            ),
            Escalation(
                id='esc-a', task_id='T1', agent_role='implementer',
                severity='blocking', category='infra_issue', summary='held',
                level=1,
            ),
        ]
        return LeaveReason.escalation_pinned, 'blocked|False|unknown|True|-', rows

    def _expected(self, reason, shape, rows) -> str:
        from orchestrator.recovery_emission import pin_buckets, veto_signature

        return veto_signature(
            reason, shape,
            pin_buckets('T1', rows, store_unavailable=False).buckets,
        )

    def test_the_same_hold_signs_identically_at_both_sites(self):
        from orchestrator.recovery_emission import RecoverySite

        reason, shape, rows = self._hold()
        expected = self._expected(reason, shape, rows)

        h = self._bare_harness()
        h._emit_recovery_disposition(
            'T1',
            site=RecoverySite.already_landed_gate,
            reason=reason,
            shape=shape,
            records=rows,
        )
        s = self._bare_scheduler()
        s._emit_recovery_disposition(
            'T1', reason=reason, shape=shape, rows=rows,
        )

        assert h._recovery_veto_tracker.observe(
            RecoverySite.already_landed_gate, 'T1', expected,
        ).changed is False, 'the harness adapter signed this hold differently'
        assert s._recovery_veto_tracker.observe(
            RecoverySite.scheduler_blocked_redispatch, 'T1', expected,
        ).changed is False, 'the scheduler adapter signed this hold differently'

    def test_neither_adapter_is_sensitive_to_record_order(self):
        """Store order is not guaranteed stable, and an order-sensitive
        signature would re-emit the SAME hold on every reshuffle."""
        from orchestrator.recovery_emission import RecoverySite

        reason, shape, rows = self._hold()

        h = self._bare_harness()
        h._emit_recovery_disposition(
            'T1', site=RecoverySite.already_landed_gate, reason=reason,
            shape=shape, records=rows,
        )
        s = self._bare_scheduler()
        s._emit_recovery_disposition(
            'T1', reason=reason, shape=shape, rows=list(reversed(rows)),
        )

        expected = self._expected(reason, shape, rows)
        assert h._recovery_veto_tracker.observe(
            RecoverySite.already_landed_gate, 'T1', expected,
        ).changed is False
        assert s._recovery_veto_tracker.observe(
            RecoverySite.scheduler_blocked_redispatch, 'T1', expected,
        ).changed is False

    def test_both_adapters_bucket_a_store_outage_the_same_way(self):
        """The other half they used to hand-roll: ``records=None`` is
        classify_pins' third state at BOTH sites, never an empty list."""
        from orchestrator.recovery_emission import (
            LeaveReason,
            RecoverySite,
            pin_buckets,
            veto_signature,
        )

        reason = LeaveReason.escalation_store_unavailable
        shape = 'blocked|False|unknown|unknown|-'
        expected = veto_signature(
            reason, shape,
            pin_buckets('T1', None, store_unavailable=True).buckets,
        )

        h = self._bare_harness()
        h._emit_recovery_disposition(
            'T1', site=RecoverySite.already_landed_gate, reason=reason,
            shape=shape, records=None, store_unavailable=True,
        )
        s = self._bare_scheduler()
        s._emit_recovery_disposition(
            'T1', reason=reason, shape=shape, rows=None,
        )

        assert h._recovery_veto_tracker.observe(
            RecoverySite.already_landed_gate, 'T1', expected,
        ).changed is False
        assert s._recovery_veto_tracker.observe(
            RecoverySite.scheduler_blocked_redispatch, 'T1', expected,
        ).changed is False



def _inherit_pending_alarms(harness) -> None:
    """Startup step 2c3, as the restarted process runs it."""
    harness._inherit_pending_streak_alarms()


def _restart_with_prior_alarm(harness, *, deterministic_sweep: bool) -> None:
    """Make *harness* the RESTARTED process: a prior one filed T1's alarm."""
    harness.config.deterministic_recon_sweep_enabled = deterministic_sweep
    assert emit_recovery_veto_streak_escalation(
        escalation_queue=_queue(harness), task_id='T1',
        site=RecoverySite.reconcile_sweep, streak=3, threshold=3,
        span_seconds=3600.0, min_span_seconds=0.0,
        reason=LeaveReason.escalation_pinned, shape='x', escalation_ids=['esc-1'],
        human_parked=False, suppress_human_parked=True,
    ) is True
    _inherit_pending_alarms(harness)


@pytest.mark.asyncio
class TestVetoStreakAlarmSurvivesRestart:
    """The fixture harness is the restarted process: its tracker and memo are
    empty, and the prior process's alarm exists only on the queue."""

    async def test_a_task_that_left_the_candidate_set_is_released(self, clocked):
        harness, clock = clocked
        _restart_with_prior_alarm(harness, deterministic_sweep=False)
        # T9 keeps the status map non-empty, so the sweep does not abort.
        _bind_reports(harness, {'T9': _report(claimant=_live_claimant())})

        await _sweeps(harness, clock, 1)

        assert _alarms(harness, 'T1') == []

    async def test_a_null_task_id_record_does_not_stop_the_inheritance(self, clocked):
        harness, clock = clocked
        null_record = submit_null_task_escalation(_queue(harness))
        _restart_with_prior_alarm(harness, deterministic_sweep=False)
        _bind_reports(harness, {'T9': _report(claimant=_live_claimant())})

        await _sweeps(harness, clock, 1)

        assert _alarms(harness, 'T1') == []
        assert null_record.id in {esc.id for esc in _queue(harness).get_pending()}

    async def test_a_task_still_held_keeps_one_alarm_until_the_hold_clears(
        self, clocked,
    ):
        harness, clock = clocked
        _restart_with_prior_alarm(harness, deterministic_sweep=False)
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 5)
        assert len(_alarms(harness, 'T1')) == 1, 'no duplicate of the inherited alarm'

        stub.reports['T1'] = _report(
            db_status=TaskStatus.BLOCKED,
            branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
        )
        await _sweeps(harness, clock, 1)

        assert _alarms(harness, 'T1') == []

    async def test_a_hold_that_clears_below_the_threshold_resolves_it(self, clocked):
        """Two held sweeps are below the threshold of 3, so this process's own
        streak cannot open the resolver's gate; only the inherited memo can."""
        harness, clock = clocked
        _restart_with_prior_alarm(harness, deterministic_sweep=False)
        stub = _bind_reports(harness, {'T1': _pinned_hold(escalations=[_ref('esc-1')])})

        await _sweeps(harness, clock, 2)
        stub.reports['T1'] = _report(
            db_status=TaskStatus.BLOCKED,
            branch=BranchStateKind.EXISTS_OFF_MAIN, sha=None,
        )
        await _sweeps(harness, clock, 1)

        assert _alarms(harness, 'T1') == []

    async def test_every_released_site_must_vouch_before_the_alarm_resolves(
        self, clocked,
    ):
        """The disk record does not say which site charged it, so the
        deterministic sweep must also pass without T1 — failing toward NOT
        releasing, as the release's flap guard requires."""
        harness, clock = clocked
        _restart_with_prior_alarm(harness, deterministic_sweep=True)
        _bind_reports(harness, {'T9': _report(claimant=_live_claimant())})

        await _sweeps(harness, clock, 1)
        assert len(_alarms(harness, 'T1')) == 1

        await harness._run_deterministic_recon_sweep()

        assert _alarms(harness, 'T1') == []

    async def test_a_real_id_echo_is_inherited_and_resolved(self, clocked):
        harness, clock = clocked
        harness.config.deterministic_recon_sweep_enabled = False
        _queue(harness).submit(Escalation(
            id='esc-T1-echo', task_id='T1', agent_role=RECOVERY_VETO_STREAK_ROLE,
            severity='blocking', level=1, category='risk_identified',
            summary='echoed streak alarm',
        ))
        _inherit_pending_alarms(harness)
        _bind_reports(harness, {'T9': _report(claimant=_live_claimant())})

        await _sweeps(harness, clock, 1)

        assert _queue(harness).get_by_task('T1', status='pending') == []

    async def test_no_queue_is_a_no_op(self, clocked):
        harness, _clock = clocked
        harness.config.deterministic_recon_sweep_enabled = True
        harness._escalation_queue = None

        _inherit_pending_alarms(harness)

        assert tuple(harness._recovery_veto_tracker.tracked()) == ()
