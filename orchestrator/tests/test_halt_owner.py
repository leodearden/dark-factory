"""Tests for Harness._on_escalation_resolved halt-owner predicate.

These tests target the phantom-L1 bug: previously, ANY `wip_conflict` resolve
triggered `unhalt_wip()` — so an unrelated escalation's resolution released
the halt while the real blocker stayed pending. The fix keys the un-halt on
the escalation ID that owns the halt (the merge worker's ``halt_owner_esc_id``),
registered by the workflow handler right after submitting the escalation.

These are regression guards — the test setup deliberately reproduces the
original failure shape (two wip_conflict escalations; only one owns the halt).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.harness import Harness
from orchestrator.merge_lane.worker import SpeculativeMergeWorker

pytestmark = pytest.mark.medium


@pytest.fixture
def harness(tmp_path: Path, mock_orch_config) -> Harness:
    """Real Harness with a real EscalationQueue; other internals mocked.

    Its project_root (tmp_path) is not a git repository, so the task-3876
    predicate re-test reads as unmeasurable and keeps the halt (fail-safe); the
    clean and dirty directions are covered in test_merge_halt_rehydration.py and
    test_harness_merge_halt_rehydration.py.
    """
    mock_orch_config.orphan_l0_reaper_enabled = False

    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        h = Harness(mock_orch_config)

    h._escalation_queue = EscalationQueue(tmp_path / 'escalations')
    h._escalation_queue.set_resolve_callback(h._on_escalation_resolved)
    return h


def _make_wip_esc(
    queue: EscalationQueue,
    task_id: str,
    *,
    category: str = 'wip_conflict',
    timestamp: str | None = None,
    worktree: str | None = None,
) -> Escalation:
    kwargs: dict = dict(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='orchestrator',
        severity='blocking',
        category=category,
        summary='test wip escalation',
        detail='detail',
        suggested_action='manual_intervention',
        level=1,
        worktree=worktree,
    )
    if timestamp is not None:
        kwargs['timestamp'] = timestamp
    esc = Escalation(**kwargs)
    queue.submit(esc)
    return esc


class _FakeMergeWorker:
    """Minimal halt-owner state machine — same contract as MergeWorker."""

    def __init__(self) -> None:
        self._halted = False
        self._owner: str | None = None

    @property
    def is_wip_halted(self) -> bool:
        return self._halted

    @property
    def halt_owner_esc_id(self) -> str | None:
        return self._owner

    def halt_for_wip(self, reason: str) -> None:
        self._halted = True
        self._owner = None

    def set_halt_owner(self, esc_id: str) -> None:
        assert self._owner is None
        self._owner = esc_id

    def is_halt_owner(self, esc_id: str) -> bool:
        return self._owner is not None and self._owner == esc_id

    def unhalt_wip(self) -> None:
        self._halted = False
        self._owner = None


class TestHaltOwnerUnhaltPredicate:
    """Harness._on_escalation_resolved un-halts only for the owning escalation."""

    def test_resolving_non_owner_does_not_unhalt(self, harness: Harness):
        """Regression guard for esc-1888-57: resolving esc-B must NOT un-halt
        when esc-A owns the halt. Prior code matched on category alone and
        released the halt prematurely.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc_a = _make_wip_esc(queue, '1888')  # will own the halt
        esc_b = _make_wip_esc(queue, '9999')  # unrelated

        worker.halt_for_wip('pop_conflict_no_advance')
        worker.set_halt_owner(esc_a.id)
        assert worker.is_wip_halted

        # Resolve the non-owner — un-halt must NOT fire.
        queue.resolve(esc_b.id, 'unrelated cleanup', resolved_by='test')
        assert worker.is_wip_halted, (
            'Resolving a non-owning wip_conflict must not release the halt'
        )
        assert worker.is_halt_owner(esc_a.id), (
            'Owner pointer must still point at esc_a'
        )

        # Resolve the owner — un-halt fires.
        queue.resolve(esc_a.id, 'user cleaned up', resolved_by='test')
        assert not worker.is_wip_halted
        assert not worker.is_halt_owner(esc_a.id)

    def test_resolving_unmerged_state_owner_unhalts(self, harness: Harness):
        """Category is irrelevant — any owning category un-halts. unmerged_state
        owns the halt in the new handler path; resolving it must release.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '55', category='unmerged_state')

        worker.halt_for_wip('unmerged_state')
        worker.set_halt_owner(esc.id)

        queue.resolve(esc.id, 'user cleared UU markers', resolved_by='test')
        assert not worker.is_wip_halted

    def test_resolving_when_no_owner_is_safe(self, harness: Harness):
        """Gap window: halt set but owner not yet registered — resolve
        should leave the halt in place (no premature un-halt, no crash).
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        worker.halt_for_wip('simulated gap window')
        assert worker.is_wip_halted
        assert worker.halt_owner_esc_id is None

        esc = _make_wip_esc(queue, '42')
        # NO set_halt_owner — simulate the gap between halt_for_wip and
        # the workflow's set_halt_owner registration.
        queue.resolve(esc.id, 'fake', resolved_by='test')

        assert worker.is_wip_halted, (
            'With no owner registered, resolve must leave the halt alone'
        )

    def test_resolving_when_not_halted_does_nothing(self, harness: Harness):
        """No halt in effect: resolve callback must be a no-op on the worker."""
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '7')
        queue.resolve(esc.id, 'any reason', resolved_by='test')

        assert not worker.is_wip_halted


class TestRehydrateMergeHalt:
    """Harness._rehydrate_merge_halt restores halt+owner from preserved L1s on restart."""

    @pytest.mark.asyncio
    async def test_rehydrate_restores_halt_and_owner_from_preserved_wip_conflict(
        self, harness: Harness
    ):
        """Core regression: after restart with a preserved wip_conflict L1,
        the halt and owner must be restored.  Simulates restart by assigning
        a fresh (un-halted, owner=None) _FakeMergeWorker and calling
        _rehydrate_merge_halt() directly.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '1111')  # level-1, wip_conflict (preserved L1)

        result = await harness._rehydrate_merge_halt()

        assert worker.is_wip_halted is True
        assert worker.halt_owner_esc_id == esc.id
        assert result == esc.id

    @pytest.mark.asyncio
    async def test_rehydrate_restores_from_unmerged_state(self, harness: Harness):
        """Single preserved level-1 unmerged_state L1 restores halt+owner."""
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '2222', category='unmerged_state')

        result = await harness._rehydrate_merge_halt()

        assert worker.is_wip_halted is True
        assert worker.halt_owner_esc_id == esc.id
        assert result == esc.id

    @pytest.mark.asyncio
    async def test_rehydrate_restores_from_stash_failed(self, harness: Harness):
        """Single preserved level-1 stash_failed L1 restores halt+owner.

        stash_failed is a main-checkout-hygiene halt category (task 2758),
        parallel to unmerged_state: a park of project_root's dirty tracked
        tree failed and halted the queue.  A preserved L1 of that category
        must therefore re-own the halt across an orchestrator restart, so the
        operator's later resolve cleanly releases it.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '2758', category='stash_failed')

        result = await harness._rehydrate_merge_halt()

        assert worker.is_wip_halted is True
        assert worker.halt_owner_esc_id == esc.id
        assert result == esc.id

    @pytest.mark.asyncio
    @pytest.mark.parametrize('setup', [
        'empty_queue',
        'wrong_category',
        'wrong_level',
    ])
    async def test_rehydrate_noop_when_no_relevant_l1(
        self, harness: Harness, setup: str
    ):
        """No qualifying L1 means no-op: worker stays un-halted, result is None."""
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        if setup == 'empty_queue':
            pass  # nothing submitted
        elif setup == 'wrong_category':
            # level-1 but irrelevant category
            _make_wip_esc(queue, '3333', category='infra_issue')
        elif setup == 'wrong_level':
            # wip_conflict but level-0 (not a preserved L1)
            esc = Escalation(
                id=queue.make_id('4444'),
                task_id='4444',
                agent_role='orchestrator',
                severity='blocking',
                category='wip_conflict',
                summary='test wip escalation',
                detail='detail',
                suggested_action='manual_intervention',
                level=0,
            )
            queue.submit(esc)

        result = await harness._rehydrate_merge_halt()

        assert worker.is_wip_halted is False
        assert worker.halt_owner_esc_id is None
        assert result is None

    @pytest.mark.asyncio
    async def test_rehydrate_picks_most_recent_l1(self, harness: Harness):
        """When two preserved L1s qualify, the most recent by timestamp wins."""
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc_older = _make_wip_esc(
            queue, '5555', timestamp='2026-05-27T10:00:00+00:00'
        )
        esc_newer = _make_wip_esc(
            queue, '6666', timestamp='2026-05-27T11:00:00+00:00'
        )

        result = await harness._rehydrate_merge_halt()

        # The most recent escalation must own the halt
        assert worker.halt_owner_esc_id == esc_newer.id
        assert result == esc_newer.id
        _ = esc_older  # referenced for clarity

    @pytest.mark.asyncio
    async def test_rehydrate_logs_warning_for_multiple_l1s(
        self, harness: Harness, caplog: pytest.LogCaptureFixture
    ):
        """When multiple qualifying L1s exist, a warning pinning the premature-
        resume risk must be logged alongside the normal halt-restore warning.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        _make_wip_esc(queue, '7001', timestamp='2026-05-27T09:00:00+00:00')
        _make_wip_esc(queue, '7002', timestamp='2026-05-27T10:00:00+00:00')
        _make_wip_esc(queue, '7003', timestamp='2026-05-27T11:00:00+00:00')

        with caplog.at_level(logging.WARNING, logger='orchestrator.harness'):
            await harness._rehydrate_merge_halt()

        # The multi-L1 advisory warning must appear in the log output
        advisory_msgs = [
            r for r in caplog.records
            # Task 3537 widened the candidate predicate to level >= 1, so the
            # advisory no longer says "L1s" — match the level-agnostic prose.
            if 'qualifying level-≥1 record(s) found' in r.message
        ]
        assert advisory_msgs, (
            'Expected a warning about multiple qualifying L1s; got none. '
            f'Log records: {[r.message for r in caplog.records]}'
        )
        # Sanity: the halt is set and owner is the most recent
        assert worker.is_wip_halted
        assert worker.halt_owner_esc_id is not None

    @pytest.mark.asyncio
    async def test_rehydrate_against_real_speculative_merge_worker(
        self, harness: Harness
    ):
        """Integration guard: _rehydrate_merge_halt works with the real
        SpeculativeMergeWorker, ensuring _FakeMergeWorker can't drift from
        the real implementation's halt-owner contract.
        """
        real_worker = SpeculativeMergeWorker(
            git_ops=MagicMock(),
            queue=asyncio.Queue(),
        )
        harness._merge_worker = real_worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        # Initial state must match the post-restart shape: un-halted, no owner
        assert real_worker.is_wip_halted is False
        assert real_worker.halt_owner_esc_id is None

        esc = _make_wip_esc(queue, '8888')

        result = await harness._rehydrate_merge_halt()

        assert real_worker.is_wip_halted is True, (
            'Real SpeculativeMergeWorker must be halted after rehydration'
        )
        assert real_worker.halt_owner_esc_id == esc.id, (
            'Real SpeculativeMergeWorker owner must be the preserved L1 id'
        )
        assert result == esc.id

    # -----------------------------------------------------------------
    # Boundary #24 (task 3537): the halt token survives PROMOTION.
    #
    # Spec docs/task-escalation-state-spec.md §7.9: halt rehydration matches
    # on category at level >= 1 — promotion must not change rehydration
    # identity.  ``queue.park()`` promotes a halt-owner record IN PLACE
    # (level -> 2, status STAYS 'pending', category preserved, not archived),
    # and ``dismiss_all_pending`` only dismisses level == 0.  So a parked halt
    # owner survives a restart as a pending L2 still carrying its halt
    # category — and the old ``esc.level == 1`` filter dropped it, silently
    # bringing the merge queue back UN-halted over a dirty project_root.
    # -----------------------------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'category', ['wip_conflict', 'unmerged_state', 'stash_failed'],
    )
    async def test_rehydrate_restores_from_parked_l2(
        self, harness: Harness, category: str,
    ):
        """A halt owner promoted L1 -> L2 by ``park()`` still re-asserts the
        halt after restart.

        RED before the widening: the ``esc.level == 1`` filter excludes the
        parked record, ``_rehydrate_merge_halt`` returns None, and the queue
        comes back un-halted over a tree nobody has cleaned.
        """
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, f'24-{category}', category=category)

        # Park BEFORE assigning the post-restart worker, so this test isolates
        # the REHYDRATION half: park() fires the queue's resolve callback
        # (wired to harness._on_escalation_resolved by the fixture), and with
        # no worker assigned yet that callback cannot touch halt state at all.
        # The LIVE half — that the callback leaves an already-halted worker
        # halted when the park fires — is pinned by
        # test_parking_halt_owner_keeps_halt_live_and_after_restart below.
        parked = queue.park(esc.id, 'promoted for human triage')
        assert parked is not None
        assert parked.level == 2, 'park() must promote in place'
        assert parked.status == 'pending', 'a parked record stays open'
        assert parked.category == category, 'park() must preserve the category'

        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        # The post-restart shape: a fresh, un-halted worker with no owner.
        assert worker.is_wip_halted is False
        assert worker.halt_owner_esc_id is None

        result = await harness._rehydrate_merge_halt()

        assert worker.is_wip_halted is True, (
            f'a parked (L2) {category} halt owner must still re-assert the '
            f'halt — otherwise the merge queue resumes over a dirty '
            f'project_root at the next restart'
        )
        assert worker.halt_owner_esc_id == parked.id
        assert result == parked.id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'category', ['wip_conflict', 'unmerged_state', 'stash_failed'],
    )
    async def test_parking_halt_owner_keeps_halt_live_and_after_restart(
        self, harness: Harness, category: str,
    ):
        """One record, one meaning: a PARKED halt owner still blocks — live AND
        after a restart, pinned in a single flow.

        The two halves are wired to the same record and must agree.  Before
        this amendment they did not: ``park()`` fires the queue's resolve
        callback, ``_on_escalation_resolved`` saw the parked record as its halt
        owner and called ``unhalt_wip()``, so the merge queue RESUMED in the
        running process — while ``_rehydrate_merge_halt``'s ``level >= 1``
        filter re-asserted the halt from that same record at the next restart
        (the fleet redeploys on an ~8h clock).  The operator would then need a
        full resolve or ``force_unhalt_merge_queue`` to clear a record they had
        deliberately parked rather than resolved.

        ``park()`` is not a resolution — the record stays ``status='pending'``,
        i.e. OPEN — and spec §7.9 makes the halt's only unhalt edge that
        record's *resolution*.  So: parking keeps the halt engaged (live), the
        restart re-asserts it from the same record, and only ``resolve()``
        releases it.
        """
        queue = harness._escalation_queue
        assert queue is not None

        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]

        esc = _make_wip_esc(queue, f'24-live-{category}', category=category)
        worker.halt_for_wip(category)
        worker.set_halt_owner(esc.id)
        assert worker.is_wip_halted

        # ── live half: park fires the wired resolve callback ──────────────
        parked = queue.park(esc.id, 'promoted for human triage')
        assert parked is not None
        assert parked.status == 'pending', 'a parked record is still OPEN'

        assert worker.is_wip_halted is True, (
            f'parking the {category} halt owner must NOT release the halt — '
            f'the record is still open, and the restart below re-asserts the '
            f'halt from it, so releasing here makes one record mean two '
            f'opposite things'
        )
        assert worker.halt_owner_esc_id == esc.id, (
            'the owner pointer must survive the park — clearing it would '
            'strand the halt with nothing to resolve it'
        )

        # ── post-restart half: same record, same meaning ──────────────────
        restarted = _FakeMergeWorker()
        harness._merge_worker = restarted  # type: ignore[assignment]
        assert restarted.is_wip_halted is False

        assert await harness._rehydrate_merge_halt() == parked.id
        assert restarted.is_wip_halted is True
        assert restarted.halt_owner_esc_id == parked.id

        # ── and resolution — the ONE unhalt edge — still releases it ──────
        queue.resolve(parked.id, 'operator cleaned project_root', resolved_by='test', resolution_class='actionable')
        assert restarted.is_wip_halted is False, (
            'resolving the parked record is the sole unhalt edge and must '
            'still work after the promotion'
        )

    @pytest.mark.asyncio
    async def test_rehydrate_mixed_levels_picks_most_recent(
        self, harness: Harness, caplog: pytest.LogCaptureFixture,
    ):
        """With a pending L1 and a NEWER parked L2 both qualifying, the L2 wins.

        The widening changes only the candidate SET; the ``max`` by timestamp
        most-recent-wins selection and the multi-candidate advisory warning are
        unchanged.
        """
        queue = harness._escalation_queue
        assert queue is not None

        esc_older = _make_wip_esc(
            queue, '24-older', timestamp='2026-08-15T10:00:00+00:00',
        )
        esc_newer = _make_wip_esc(
            queue, '24-newer', category='stash_failed',
            timestamp='2026-08-15T11:00:00+00:00',
        )
        parked_newer = queue.park(esc_newer.id, 'promoted for human triage')
        assert parked_newer is not None and parked_newer.level == 2

        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]

        with caplog.at_level(logging.WARNING):
            result = await harness._rehydrate_merge_halt()

        assert result == esc_newer.id, (
            'the newer PARKED record must win over the older pending L1'
        )
        assert worker.halt_owner_esc_id == esc_newer.id
        assert worker.is_wip_halted is True
        assert any(
            'qualifying' in r.getMessage() and 'most recent' in r.getMessage()
            for r in caplog.records if r.levelno >= logging.WARNING
        ), (
            'the multi-candidate premature-resume advisory must still fire '
            'when a promoted record joins the candidate set'
        )
        _ = esc_older  # referenced for clarity

    @pytest.mark.asyncio
    async def test_rehydrate_parked_l2_against_real_speculative_merge_worker(
        self, harness: Harness,
    ):
        """Anti-drift for the promoted-record path.

        Mirrors ``test_rehydrate_against_real_speculative_merge_worker`` so the
        boundary-#24 case is validated against the PRODUCTION halt-owner
        contract, not only against ``_FakeMergeWorker``.
        """
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '24-real', category='unmerged_state')
        parked = queue.park(esc.id, 'promoted for human triage')
        assert parked is not None and parked.level == 2

        real_worker = SpeculativeMergeWorker(
            git_ops=MagicMock(),
            queue=asyncio.Queue(),
        )
        harness._merge_worker = real_worker  # type: ignore[assignment]
        assert real_worker.is_wip_halted is False
        assert real_worker.halt_owner_esc_id is None

        result = await harness._rehydrate_merge_halt()

        assert real_worker.is_wip_halted is True, (
            'Real SpeculativeMergeWorker must be halted after rehydrating a '
            'PARKED (L2) halt owner'
        )
        assert real_worker.halt_owner_esc_id == parked.id
        assert result == parked.id


class TestForceUnhaltMergeQueue:
    """Operator escape hatch for orphan halts (no escalation owns the halt).

    Regression for the 2026-05-04 know-live incident: workflow soft-cancel
    raced merge submission, so the queue halted on a request whose
    workflow had already exited.  No escalation existed to resolve — the
    only recovery was an orchestrator restart.  ``force_unhalt_merge_queue``
    closes that gap while preserving the legitimate
    ``resolve_issue → _on_escalation_resolved`` un-halt path.
    """

    def test_force_unhalt_when_no_owner_succeeds(self, harness: Harness):
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]

        worker.halt_for_wip('orphan halt — no owner registered')
        assert worker.is_wip_halted
        assert worker.halt_owner_esc_id is None

        result = harness.force_unhalt_merge_queue('orphan recovery')
        assert result['unhalted'] is True
        assert result['prior_owner'] is None
        assert result['reason'] == 'orphan recovery'
        assert not worker.is_wip_halted

    def test_force_unhalt_when_owner_resolved_succeeds(
        self, harness: Harness,
    ):
        """If the owner escalation is already resolved, force-unhalt may proceed.

        Idempotent against the legitimate path: resolving the owner
        normally fires ``_on_escalation_resolved`` which un-halts; if that
        ran (worker not halted), force-unhalt reports ``queue not halted``.
        If for some reason it didn't run, force-unhalt completes the job.
        """
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '321')
        worker.halt_for_wip('halt with owner')
        worker.set_halt_owner(esc.id)
        # Resolve the owning escalation directly via the queue — this
        # fires the resolve callback which un-halts the worker.
        queue.resolve(esc.id, 'cleanup done', resolved_by='test')
        # Worker should have been unhalted by the callback path.
        assert not worker.is_wip_halted

        # Calling force-unhalt now is a no-op.
        result = harness.force_unhalt_merge_queue('belt and braces')
        assert result['unhalted'] is False
        assert result.get('reason') == 'queue not halted'

    def test_force_unhalt_when_active_owner_refused(self, harness: Harness):
        """If the halt has an active owning escalation, refuse force-unhalt."""
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]
        queue = harness._escalation_queue
        assert queue is not None

        esc = _make_wip_esc(queue, '4242')
        worker.halt_for_wip('legit halt with active owner')
        worker.set_halt_owner(esc.id)

        result = harness.force_unhalt_merge_queue('try anyway')
        assert result['unhalted'] is False
        assert result.get('owner_esc_id') == esc.id
        assert 'resolve_issue' in result.get('error', '')
        # Worker still halted, owner still set.
        assert worker.is_wip_halted
        assert worker.is_halt_owner(esc.id)

    def test_force_unhalt_when_not_halted_noop(self, harness: Harness):
        worker = _FakeMergeWorker()
        harness._merge_worker = worker  # type: ignore[assignment]

        result = harness.force_unhalt_merge_queue('nothing to do')
        assert result['unhalted'] is False
        assert result.get('reason') == 'queue not halted'

    def test_force_unhalt_when_no_merge_worker(self, harness: Harness):
        """Bare harness (no merge worker wired) reports the wiring problem."""
        harness._merge_worker = None
        result = harness.force_unhalt_merge_queue('test')
        assert result['unhalted'] is False
        assert 'merge worker' in result.get('error', '').lower()


class TestHaltMergeQueue:
    """Operator-initiated merge-queue halt (backs the halt_merge_queue tool).

    Exercised against a REAL SpeculativeMergeWorker so operator_halt() and the
    halt-state contract (is_wip_halted / halt_owner_esc_id) can't drift.  An
    operator halt sets the same _wip_halt with no owning escalation, so
    get_merge_halt_status reports halted=True and force_unhalt_merge_queue
    cleanly reverses it (its active-owner refusal does not trigger).
    """

    def test_halt_then_unhalt_round_trip(self, harness: Harness):
        worker = SpeculativeMergeWorker(git_ops=MagicMock(), queue=asyncio.Queue())
        harness._merge_worker = worker  # type: ignore[assignment]

        # Initially un-halted.
        assert harness.get_merge_halt_status() == {
            'wired': True, 'halted': False, 'owner_esc_id': None,
        }

        result = harness.halt_merge_queue('operator halt: bad main')
        assert result == {'halted': True, 'reason': 'operator halt: bad main'}

        # Reads as halted with NO owner, and the operator-halt signal is set.
        status = harness.get_merge_halt_status()
        assert status['halted'] is True
        assert status['owner_esc_id'] is None
        assert worker.is_operator_halted is True

        # The existing force_unhalt_merge_queue cleanly reverses it (no owner →
        # active-owner refusal does not fire) and clears the operator signal.
        unhalt = harness.force_unhalt_merge_queue('all clear')
        assert unhalt['unhalted'] is True
        assert unhalt['prior_owner'] is None
        assert harness.get_merge_halt_status()['halted'] is False
        assert worker.is_operator_halted is False

    def test_halt_when_already_halted_is_noop(self, harness: Harness):
        worker = SpeculativeMergeWorker(git_ops=MagicMock(), queue=asyncio.Queue())
        harness._merge_worker = worker  # type: ignore[assignment]

        assert harness.halt_merge_queue('first')['halted'] is True
        # Second call short-circuits without re-halting.
        again = harness.halt_merge_queue('second')
        assert again == {'halted': False, 'reason': 'queue already halted'}

    def test_halt_when_no_merge_worker(self, harness: Harness):
        harness._merge_worker = None
        result = harness.halt_merge_queue('test')
        assert result['halted'] is False
        assert 'merge worker' in result.get('error', '').lower()
