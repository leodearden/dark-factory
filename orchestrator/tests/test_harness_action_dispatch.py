"""Tests for Harness action dispatch — β (Pair A, B, C, D, E, F).

Covers the refactored _on_escalation_resolved that generalises from a
resume-only cascade+orphan flip into a full action dispatch keyed on
Escalation.resolution_action, with legacy fallback mapping (D10).

Step-1 (Pair A) — legacy mapping + close_only no-op + dispatch skeleton:
  B8  — explicit close_only → no set_task_status
  B14 — legacy dismissed (resolution_action=None, status=dismissed) → close_only → no flip
  (Fix#1a regression) — legacy resolved → resume → set_task_status('pending')
  _resolve_escalation_action unit assertions (method must exist; fail until step-2)
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import wire_scheduler_liveness_mock
from escalation.action_effects import ACTION_EFFECTS, ANY, WORKFLOW_NONE, TaskEffect
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from escalation.server import create_server
from fastmcp.tools.function_tool import FunctionTool

from orchestrator.harness import Harness

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Fixture — same pattern as test_cascade_unblock.py
# ---------------------------------------------------------------------------

@pytest.fixture
def harness(tmp_path: Path, mock_orch_config) -> Harness:
    """Harness with mocked internals for action-dispatch unit testing."""
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.OverrideStore'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        h = Harness(mock_orch_config)

    # Replace scheduler with async mocks (same as test_cascade_unblock.py)
    h.scheduler = MagicMock()
    # Task 3540: is_actively_held auto-mocks TRUTHY on a bare MagicMock,
    # so every row would read as having a live claimant and every
    # resume flip would be silently skipped. Wire the real accessors.
    wire_scheduler_liveness_mock(h.scheduler)
    h.scheduler.get_status = AsyncMock(return_value='blocked')
    h.scheduler.set_task_status = AsyncMock()
    # Task 3540: the row must carry 'status' too, and it must AGREE with
    # get_status above. _cascade_unblock_member re-reads the row immediately
    # before the write and re-applies the status/liveness gate to THAT
    # snapshot (INV-3), so a row that omits 'status' describes a task that
    # cannot exist and reads as "left the re-pendable statuses" -> no write.
    h.scheduler.get_task = AsyncMock(
        return_value={'id': 'task', 'status': 'blocked', 'metadata': {}}
    )
    h.scheduler.update_task = AsyncMock(return_value=True)

    # _merge_worker stays None — unhalt branch skipped in all tests here
    return h


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_esc(
    task_id: str = 'task-1',
    status: str = 'resolved',
    resolved_by: str = 'steward',
    level: int = 1,
    resolution_action: str | None = None,
    worktree: str | None = None,
) -> Escalation:
    return Escalation(
        id=f'esc-{task_id}-1',
        task_id=task_id,
        agent_role='workflow',
        severity='blocking',
        category='infra_issue',
        summary='dispatch test',
        level=level,
        status=status,
        resolved_by=resolved_by,
        resolution_action=resolution_action,
        worktree=worktree,
    )


# ---------------------------------------------------------------------------
# Pair A — _resolve_escalation_action unit tests
# (RED until the helper is added in step-2)
# ---------------------------------------------------------------------------

class TestResolveEscalationAction:
    """Unit tests for the new _resolve_escalation_action() helper."""

    def test_explicit_resolution_action_returned(self, harness: Harness):
        """When resolution_action is set on the record, return it directly."""
        esc = _make_esc(resolution_action='close_only', status='dismissed')
        # Fails until _resolve_escalation_action exists (step-2)
        action = harness._resolve_escalation_action(esc)
        assert action == 'close_only'

    def test_explicit_resume_returned(self, harness: Harness):
        """Explicit resolution_action='resume' is returned as-is."""
        esc = _make_esc(resolution_action='resume', status='resolved')
        action = harness._resolve_escalation_action(esc)
        assert action == 'resume'

    def test_explicit_restart_returned(self, harness: Harness):
        """Explicit resolution_action='restart' is returned as-is."""
        esc = _make_esc(resolution_action='restart', status='resolved')
        action = harness._resolve_escalation_action(esc)
        assert action == 'restart'

    def test_legacy_dismissed_maps_to_close_only(self, harness: Harness):
        """Legacy: resolution_action=None, status='dismissed' → 'close_only' (D10)."""
        esc = _make_esc(resolution_action=None, status='dismissed', resolved_by='steward')
        action = harness._resolve_escalation_action(esc)
        assert action == 'close_only'

    def test_legacy_resolved_maps_to_resume(self, harness: Harness):
        """Legacy: resolution_action=None, status='resolved' → 'resume' (D10)."""
        esc = _make_esc(resolution_action=None, status='resolved', resolved_by='steward')
        action = harness._resolve_escalation_action(esc)
        assert action == 'resume'


# ---------------------------------------------------------------------------
# Pair A — dispatch behavioral tests
# (Some are already GREEN pre-step-2; all serve as regression net)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestDispatchCloseOnly:
    """B8: close_only → no set_task_status call, no kill."""

    async def test_explicit_close_only_no_flip(self, harness: Harness):
        """Explicit resolution_action='close_only' → set_task_status NOT awaited."""
        esc = _make_esc(
            task_id='task-1',
            resolution_action='close_only',
            status='dismissed',
            resolved_by='interactive',
            level=1,
        )
        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_explicit_close_only_level0_no_flip(self, harness: Harness):
        """close_only at level 0 also produces no flip."""
        esc = _make_esc(
            task_id='task-2',
            resolution_action='close_only',
            status='dismissed',
            level=0,
        )
        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]


@pytest.mark.asyncio
class TestDispatchLegacyPaths:
    """B14, D10: Legacy mapping paths through the dispatch."""

    async def test_legacy_dismiss_close_only_no_flip(self, harness: Harness):
        """Legacy dismissed (resolution_action=None, status='dismissed') → close_only → no flip."""
        esc = _make_esc(
            task_id='task-3',
            resolution_action=None,
            status='dismissed',
            resolved_by='steward',
            level=1,
        )
        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_legacy_resolve_orphan_flip_pending(self, harness: Harness):
        """Legacy resolve (resolution_action=None, status='resolved') → resume → set_task_status('pending').

        Preserves Fix#1a: orphan L1 (no active workflow), not l2-cascade,
        task is blocked → flipped to pending.
        """
        task_id = 'task-4'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='escalation-watcher-auto',
            level=1,
        )
        # No _escalation_events entry → orphaned (no active workflow)
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )

    async def test_legacy_resolve_active_workflow_no_flip(self, harness: Harness):
        """Legacy resolve with active workflow (task_id in _escalation_events) → no flip.

        The workflow owns its own re-pend (woken by event.set()).
        """
        task_id = 'task-5'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='escalation-watcher-auto',
            level=1,
        )
        # Active workflow slot registered
        harness._escalation_events[task_id] = asyncio.Event()
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]
        assert harness._escalation_events[task_id].is_set(), (
            'Wake event must be set synchronously even when flip is suppressed'
        )

    async def test_legacy_resolve_level0_orphan_flips(self, harness: Harness):
        """Legacy resolve at level 0, ORPHANED → flips.

        Re-anchored by task 3540 (PRD D8, spec E9). This previously codified
        the `level >= 1` floor ("no flip at level 0"), whose premise was that
        every L0 has a live workflow waiting on the synchronous `event.set()`.
        That is false for a workflow that died between filing its escalation
        and exiting: its `_escalation_events` entry is already popped, so the
        wake set nothing and the floor then dropped the re-pend in silence.
        Liveness, not level, is the discriminator — the live-workflow half is
        `test_legacy_resolve_level0_active_workflow_no_flip` below.
        """
        task_id = 'task-6'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='steward',
            level=0,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness._escalation_events.pop(task_id, None)  # orphan: no live workflow

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )

    async def test_legacy_resolve_level0_active_workflow_no_flip(
        self, harness: Harness
    ):
        """The preserved half of the old level-0 floor.

        A LIVE L0 workflow still owns its own re-pend and must not be raced —
        and it is still woken synchronously. This is the twin of
        `test_legacy_resolve_active_workflow_no_flip` above at level 0, which
        is what makes the level gate's removal safe rather than merely wider.
        """
        task_id = 'task-6-live'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='steward',
            level=0,
        )
        harness._escalation_events[task_id] = asyncio.Event()
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]
        assert harness._escalation_events[task_id].is_set(), (
            'Wake event must be set synchronously even when the flip is suppressed'
        )


# ---------------------------------------------------------------------------
# Pair B — the resume gate.  D7 widened it from level==1 to level>=1; task
# 3540 (PRD plans/task-escalation-state-graph-prd.md D8, spec E9) removed the
# level floor entirely and replaced it with claimant liveness.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestResumeLevelGate:
    """B7: the resume gate keys on LIVENESS, at every escalation level.

    Retains its original name because it is still the cell that owns the
    gate's contract — what changed is the discriminator, not the subject.
    """

    async def test_born_at_l2_resume_flips_blocked(self, harness: Harness):
        """(a) Born-at-L2 (level=2, resolution_action='resume', direct resolve,
        NOT in _escalation_events, status='blocked') → set_task_status('pending').

        Currently strands because the resume gate is level==1.  Fails until
        step-4 widens the gate to level>=1.
        """
        task_id = 'task-l2-born'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='resume',
            status='resolved',
            resolved_by='interactive',
            level=2,
        )
        # Not in _escalation_events → orphan (no active workflow)
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # RED until step-4: currently no flip because level==2 != 1
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )

    async def test_level0_resume_orphan_flips(self, harness: Harness):
        """(b) level=0 direct resume, ORPHANED → flips.

        Re-anchored by task 3540 (PRD D8, spec E9): the level floor this cell
        used to preserve is gone, replaced by claimant liveness. The same
        re-anchor applied to the legacy-mapping twin in
        `TestDispatchLegacyPaths.test_legacy_resolve_level0_orphan_flips`; here
        the action is EXPLICIT (`resolution_action='resume'`) rather than
        derived, so the two together show the widening is a property of the
        resume EFFECT, not of how the action string was arrived at.
        """
        task_id = 'task-l0'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='resume',
            status='resolved',
            resolved_by='steward',
            level=0,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness._escalation_events.pop(task_id, None)  # orphan: no live workflow

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )

    async def test_cascade_member_parent_resume_action_flips(self, harness: Harness):
        """(c) Cascade member (level=1, resolved_by='l2-cascade:<id>') whose
        parent L2 carries resolution_action='resume' → flips blocked→pending
        via _resolve_escalation_action parent lookup.
        """
        parent_id = 'esc-l2-7'
        task_id = 'task-member-7'
        # Wire a mock queue that returns a parent with explicit resolution_action
        parent_esc = _make_esc(
            task_id='task-cluster-7',
            resolution_action='resume',
            status='resolved',
            resolved_by='interactive',
            level=2,
        )
        parent_esc = Escalation(
            id=parent_id,
            task_id='task-cluster-7',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='infra_issue',
            summary='L2 parent with resume',
            level=2,
            status='resolved',
            resolved_by='interactive',
            resolution_action='resume',
        )
        mock_queue = MagicMock()
        mock_queue.get = MagicMock(return_value=parent_esc)
        harness._escalation_queue = mock_queue

        esc = Escalation(
            id=f'esc-{task_id}-1',
            task_id=task_id,
            agent_role='workflow',
            severity='blocking',
            category='infra_issue',
            summary='L1 cascade member',
            level=1,
            status='resolved',
            resolved_by=f'l2-cascade:{parent_id}',
            resolution_action=None,  # cascade doesn't copy resolution_action
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # Parent lookup returns 'resume' → should flip
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )
        # Verify queue.get was called with the parent id
        mock_queue.get.assert_called_once_with(parent_id)

    async def test_cascade_member_legacy_parent_no_action_still_flips(
        self, harness: Harness
    ):
        """Cascade member whose parent L2 has NO resolution_action → legacy map
        → status='resolved' → 'resume' → still flips (regression safety).
        """
        parent_id = 'esc-l2-legacy'
        task_id = 'task-member-legacy'
        parent_esc = Escalation(
            id=parent_id,
            task_id='task-cluster-legacy',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='infra_issue',
            summary='legacy L2 no action',
            level=2,
            status='resolved',
            resolved_by='interactive',
            resolution_action=None,  # legacy — no action set
        )
        mock_queue = MagicMock()
        mock_queue.get = MagicMock(return_value=parent_esc)
        harness._escalation_queue = mock_queue

        esc = Escalation(
            id=f'esc-{task_id}-1',
            task_id=task_id,
            agent_role='workflow',
            severity='blocking',
            category='infra_issue',
            summary='L1 cascade member',
            level=1,
            status='resolved',
            resolved_by=f'l2-cascade:{parent_id}',
            resolution_action=None,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # Legacy map: member status='resolved' → 'resume' → flip
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )


# ---------------------------------------------------------------------------
# Pair C — restart/park/abandon status writes + terminal recheck (no kill)
# Step-5: RED until _action_teardown_and_set_status is wired (step-6)
# ---------------------------------------------------------------------------

def _make_l1_for_queue(
    queue: EscalationQueue, esc_id: str, task_id: str,
) -> Escalation:
    """Submit a minimal L1 escalation to a real queue."""
    esc = Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role='steward',
        severity='blocking',
        category='design_concern',
        summary='L1 test escalation',
        level=1,
    )
    queue.submit(esc)
    return esc


def _make_l2_with_action_in_queue(
    queue: EscalationQueue,
    l2_id: str,
    member_ids: list[str],
    resolution_action: str | None,
) -> Escalation:
    """Submit a minimal L2 cluster escalation to a real queue."""
    esc = Escalation(
        id=l2_id,
        task_id='task-cluster-c',
        agent_role='escalation-watcher-auto',
        severity='blocking',
        category='design_concern',
        summary='L2 cluster with action',
        level=2,
        root_cause='shared root cause C',
        members=list(member_ids),
        resolution_action=resolution_action,
    )
    queue.submit(esc)
    return esc


@pytest.mark.asyncio
class TestDispatchTeardownNoKill:
    """Pair C (B4/B5): restart/park/abandon write status + terminal recheck.

    is_workflow_active is False in all tests here (no kill path exercised).
    Fails until _action_teardown_and_set_status is wired in step-6.
    """

    async def test_restart_sets_pending(self, harness: Harness):
        """resolution_action='restart' on orphan blocked task → set_task_status('pending')."""
        task_id = 'task-restart'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='restart',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'pending',
        )

    async def test_park_sets_blocked(self, harness: Harness):
        """resolution_action='park' → set_task_status('blocked') (version-a: kept open, not dismissed)."""
        task_id = 'task-park'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='park',
            status='pending',
            resolved_by='interactive',
            level=2,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'blocked',
        )

    async def test_abandon_sets_cancelled(self, harness: Harness):
        """resolution_action='abandon' → set_task_status('cancelled')."""
        task_id = 'task-abandon'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='abandon',
            status='dismissed',
            resolved_by='interactive',
            level=1,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'cancelled',
        )

    async def test_terminal_task_not_overwritten(self, harness: Harness):
        """Terminal recheck: if task is already done/cancelled, no write."""
        for terminal_status in ('done', 'cancelled'):
            harness.scheduler.get_status = AsyncMock(return_value=terminal_status)
            harness.scheduler.set_task_status = AsyncMock()
            harness.is_workflow_active = MagicMock(return_value=False)

            for action in ('restart', 'park', 'abandon'):
                harness.scheduler.set_task_status.reset_mock()  # type: ignore[attr-defined]
                task_id = f'task-terminal-{terminal_status}-{action}'
                esc = _make_esc(
                    task_id=task_id,
                    resolution_action=action,
                    # park stays 'pending' (version-a: kept open at L2); abandon → dismissed; restart → resolved
                    status='pending' if action == 'park' else ('dismissed' if action == 'abandon' else 'resolved'),
                    resolved_by='interactive',
                    level=1,
                )
                harness._on_escalation_resolved(esc)
                await asyncio.gather(*list(harness._background_tasks))

                harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_level0_teardown_executes(self, harness: Harness):
        """(amend, Suggestion 4) level=0 escalation with explicit resolution_action triggers
        teardown — restart/park/abandon have NO level gate (unlike resume which requires
        level>=1).  This documents the intended asymmetry: resume re-pend is a
        blocking-handoff behavior that only applies at level>=1, while teardown actions
        apply whenever an explicit resolution_action is set regardless of escalation level.
        """
        harness.is_workflow_active = MagicMock(return_value=False)

        for action, expected_target in (
            ('restart', 'pending'),
            ('park', 'blocked'),
            ('abandon', 'cancelled'),
        ):
            harness.scheduler.get_status = AsyncMock(return_value='blocked')
            harness.scheduler.set_task_status = AsyncMock()

            task_id = f'task-level0-{action}'
            esc = _make_esc(
                task_id=task_id,
                resolution_action=action,
                # park stays 'pending' (version-a: kept open at L2); abandon → dismissed; restart → resolved
                status='pending' if action == 'park' else ('dismissed' if action == 'abandon' else 'resolved'),
                resolved_by='interactive',
                level=0,  # level=0 — no level gate for teardown actions
            )
            harness._on_escalation_resolved(esc)
            await asyncio.gather(*list(harness._background_tasks))

            harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
                task_id, expected_target,
            ), f'level=0 {action} must write {expected_target}'

    async def test_l2_park_cascade_sets_both_members_blocked(
        self, harness: Harness, tmp_path: Path
    ):
        """Integration: L2 cluster parked via queue.park() + two blocked L1 members
        → all three tasks get set_task_status('blocked') via parent-action lookup;
        L2 stays pending (open, not dismissed).

        Requires harness._escalation_queue wired so the member callbacks can
        read the parent L2's resolution_action.

        Fails: queue.park() member cascade not yet implemented (step-8).
        """
        queue = EscalationQueue(tmp_path / 'esc_c')
        l1_a = _make_l1_for_queue(queue, 'esc-c-l1-a', 'task-park-a')
        l1_b = _make_l1_for_queue(queue, 'esc-c-l1-b', 'task-park-b')
        l2 = _make_l2_with_action_in_queue(
            queue, 'esc-c-l2-park', [l1_a.id, l1_b.id], resolution_action='park',
        )

        # Wire the queue so _resolve_escalation_action can look up the parent L2.
        harness._escalation_queue = queue
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)
        queue.set_resolve_callback(harness._on_escalation_resolved)

        # Version-a: queue.park() keeps the L2 open and cascades in-memory to members.
        queue.park(l2.id, 'park the cluster')
        await asyncio.gather(*list(harness._background_tasks))

        awaits = harness.scheduler.set_task_status.await_args_list  # type: ignore[attr-defined]
        # All three tasks should be set to 'blocked': the L2 cluster task itself
        # ('task-cluster-c') is also written because the L2's own _on_escalation_resolved
        # callback fires first (before the member cascades) and dispatches the same park
        # teardown for its own task_id.
        task_ids_written = [a.args[0] for a in awaits]
        assert 'task-park-a' in task_ids_written, (
            f'task-park-a not written; writes: {task_ids_written}'
        )
        assert 'task-park-b' in task_ids_written, (
            f'task-park-b not written; writes: {task_ids_written}'
        )
        assert 'task-cluster-c' in task_ids_written, (
            f'task-cluster-c (L2 self-write) not written; writes: {task_ids_written}'
        )
        # All three writes must target 'blocked' (version-a).
        statuses_written = {a.args[0]: a.args[1] for a in awaits}
        for tid in ('task-park-a', 'task-park-b', 'task-cluster-c'):
            assert statuses_written[tid] == 'blocked', (
                f'{tid}: expected blocked, got {statuses_written[tid]}'
            )
        # L2 must stay pending (open) — not dismissed.
        l2_record = queue.get(l2.id)
        assert l2_record is not None and l2_record.status == 'pending', (
            f'L2 must stay open (status=pending); got {l2_record}'
        )

    async def test_l2_legacy_dismiss_no_touch(
        self, harness: Harness, tmp_path: Path
    ):
        """Integration: legacy L2 (no resolution_action) dismissed → close_only
        → members NOT touched (old behavior preserved)."""
        queue = EscalationQueue(tmp_path / 'esc_d')
        l1 = _make_l1_for_queue(queue, 'esc-d-l1', 'task-d-member')
        l2 = _make_l2_with_action_in_queue(
            queue, 'esc-d-l2-legacy', [l1.id], resolution_action=None,
        )

        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)
        queue.set_resolve_callback(harness._on_escalation_resolved)

        queue.resolve(l2.id, 'legacy dismiss', dismiss=True, resolution_class='benign')
        await asyncio.gather(*list(harness._background_tasks))

        # Legacy L2 dismissed → close_only → no status write
        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Pair D — live-workflow kill sequence + status-precedes-kill (C3.1, D9)
# Step-7: RED until the kill sequence is wired in step-8
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestTeardownKillSequence:
    """B6: kill live workflow after writing target status; status PRECEDES kill."""

    def _make_kill_harness(self, harness: Harness):
        """Set up harness for kill-sequence tests: live workflow initially active."""
        call_log: list[str] = []

        async def fake_set_status(tid, status):
            call_log.append(f'set_status:{tid}:{status}')

        def fake_cancel(tid):
            call_log.append(f'cancel:{tid}')
            return True

        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock(side_effect=fake_set_status)
        harness.cancel_workflow = MagicMock(side_effect=fake_cancel)
        harness.hard_cancel_workflow = MagicMock(return_value=True)

        # is_workflow_active: True until cancel is called, then False (slot cleared)
        def fake_is_active(tid):
            return not any(e.startswith('cancel:') for e in call_log)

        harness.is_workflow_active = MagicMock(side_effect=fake_is_active)
        # Small poll budget so tests are fast
        harness.config.terminal_status_hard_cancel_polls = 3

        return call_log

    async def test_restart_status_precedes_kill(self, harness: Harness):
        """resolution_action='restart' on live workflow: set_task_status('pending')
        BEFORE cancel_workflow -- status-precedes-kill (C3.1).
        """
        call_log = self._make_kill_harness(harness)
        task_id = 'task-kill-restart'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='restart',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # cancel_workflow must be called
        harness.cancel_workflow.assert_called_once_with(task_id)  # type: ignore[attr-defined]

        # Ordering: set_status BEFORE cancel
        assert any('set_status' in e for e in call_log), 'set_task_status not recorded'
        assert any('cancel:' in e for e in call_log), 'cancel_workflow not recorded'
        first_set = next(i for i, e in enumerate(call_log) if 'set_status' in e)
        first_cancel = next(i for i, e in enumerate(call_log) if 'cancel:' in e)
        assert first_set < first_cancel, (
            f'set_status must precede cancel_workflow; call_log={call_log}'
        )

    async def test_park_kills_workflow(self, harness: Harness):
        """resolution_action='park' on live workflow: cancel_workflow called,
        task written to 'blocked' (version-a: park keeps escalation open at L2).
        """
        self._make_kill_harness(harness)
        task_id = 'task-kill-park'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='park',
            status='pending',
            resolved_by='interactive',
            level=2,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.cancel_workflow.assert_called_once_with(task_id)  # type: ignore[attr-defined]
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'blocked',
        )

    async def test_abandon_kills_workflow(self, harness: Harness):
        """resolution_action='abandon' on live workflow: cancel_workflow called,
        task written to 'cancelled'.
        """
        self._make_kill_harness(harness)
        task_id = 'task-kill-abandon'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='abandon',
            status='dismissed',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.cancel_workflow.assert_called_once_with(task_id)  # type: ignore[attr-defined]
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, 'cancelled',
        )

    async def test_hard_cancel_called_if_slot_persists(self, harness: Harness):
        """If the workflow slot does not clear within the poll budget,
        hard_cancel_workflow is called as the escalation.
        is_workflow_active always True -> polls exhaust -> hard_cancel called.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock()
        harness.cancel_workflow = MagicMock(return_value=True)
        harness.hard_cancel_workflow = MagicMock(return_value=True)
        # Always active -- slot never clears
        harness.is_workflow_active = MagicMock(return_value=True)
        # Very small poll budget so test terminates fast
        harness.config.terminal_status_hard_cancel_polls = 2

        task_id = 'task-kill-hard'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='restart',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # hard_cancel must be called because the slot never cleared.
        # task 3172: the call now also attributes itself (see
        # TestTeardownHardCancelIsAttributed below), so match on the task_id
        # positionally and let the reason kwarg ride along.
        harness.hard_cancel_workflow.assert_called_once()  # type: ignore[attr-defined]
        assert harness.hard_cancel_workflow.call_args.args[0] == task_id  # type: ignore[attr-defined]


@pytest.mark.asyncio
class TestTeardownHardCancelIsAttributed:
    """Escalation-action teardown names ITSELF when it hard-cancels (task 3172).

    Without this, a teardown-cancelled slot's synthetic TaskReport falls into
    the ``cancelled_unattributed`` residue bucket and is indistinguishable in
    runs.db from a shutdown drain — the same flattening this task removes on
    the escalation-sweep side.  The reason carries the ACTION so restart, park
    and abandon stay separable.
    """

    def _make_wedged_harness(self, harness: Harness) -> None:
        """Slot never clears → the poll budget exhausts → hard cancel fires."""
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock()
        harness.cancel_workflow = MagicMock(return_value=True)
        harness.hard_cancel_workflow = MagicMock(return_value=True)
        harness.is_workflow_active = MagicMock(return_value=True)
        harness.config.terminal_status_hard_cancel_polls = 2

    async def test_restart_teardown_attributes_the_action(self, harness: Harness):
        self._make_wedged_harness(harness)
        task_id = 'task-attributed-restart'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='restart',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.hard_cancel_workflow.assert_called_once()  # type: ignore[attr-defined]
        kwargs = harness.hard_cancel_workflow.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs.get('reason') == 'action_teardown:restart', (
            f'restart teardown must attribute itself; got {kwargs.get("reason")!r}'
        )

    async def test_park_teardown_attributes_the_action(self, harness: Harness):
        """Park is the case an INFERRED cause would get wrong.

        Park writes target_status='blocked', so ``_should_stamp`` is False and
        it leaves NO ``_action_teardown_tasks`` marker behind (harness.py's
        ``_should_stamp = target_status != 'blocked'``).  A reason reverse-
        inferred from that marker would silently mislabel every park; a stamped
        reason is correct by construction.
        """
        self._make_wedged_harness(harness)
        task_id = 'task-attributed-park'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='park',
            status='pending',
            resolved_by='interactive',
            level=2,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # Precondition: park really does leave no teardown marker.
        assert task_id not in harness._action_teardown_tasks

        harness.hard_cancel_workflow.assert_called_once()  # type: ignore[attr-defined]
        kwargs = harness.hard_cancel_workflow.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs.get('reason') == 'action_teardown:park', (
            f'park teardown must attribute itself; got {kwargs.get("reason")!r}'
        )


# ---------------------------------------------------------------------------
# Pair F — _action_teardown_tasks set + scheduler hook wiring + stamp/clear
# Step-11: RED until step-12 wires the set, installs the hook, and stamps.
# ---------------------------------------------------------------------------

class TestActionTeardownTasksSet:
    """Pair F (step-11, task 1620): Harness._action_teardown_tasks Counter + scheduler hook.

    RED until step-12:
      - Adds ``self._action_teardown_tasks: Counter[str] = Counter()`` to Harness.__init__
        (amend: was set[str]; changed to Counter for refcount safety — Suggestion 3).
      - Installs ``self.scheduler._suppress_blocked_write = self._action_teardown_tasks.__contains__``
        right beside the existing _on_park_stop_trip / _on_external_dep_block installs.
    """

    def test_action_teardown_tasks_is_empty_counter(self, harness: Harness):
        """(a.1) Harness exposes _action_teardown_tasks as an empty Counter after construction.

        Fails before step-12 with AttributeError: Harness has no _action_teardown_tasks.
        Changed from set→Counter (amend, Suggestion 3): Counter.__contains__ works identically
        to set.__contains__ for membership checks, so the scheduler hook is unaffected.
        """
        assert isinstance(getattr(harness, '_action_teardown_tasks', None), Counter), (
            'Harness._action_teardown_tasks must be a Counter (changed from set, amend Suggestion 3)'
        )
        assert len(harness._action_teardown_tasks) == 0, (
            '_action_teardown_tasks must start empty'
        )

    def test_scheduler_suppress_hook_wired_to_teardown_counter(
        self, tmp_path: Path, mock_orch_config
    ):
        """(a.2) callbacks.suppress_blocked_write is wired to
        harness._is_action_teardown_task (a bound-method wrapper over
        _action_teardown_tasks.__contains__, task 2235): returns True for
        stamped tids, False otherwise.

        Uses the real-Scheduler construction path (Scheduler NOT patched) so that
        the constructor-injected SchedulerCallbacks bundle — built with
        ``suppress_blocked_write=self._is_action_teardown_task`` — survives on the
        actual Scheduler instance; the harness fixture replaces the scheduler
        after construction, which would discard the hook.

        Counter.__contains__ returns True for keys with positive count and False otherwise
        (as long as zero-count keys are deleted on decrement, which _action_teardown_and_set_status
        guarantees).  Amend: stamp via ``counter[task_id] += 1`` (not set.add).
        """
        with (
            patch('orchestrator.harness.McpLifecycle'),
            patch('orchestrator.harness.OverrideStore'),
            patch('orchestrator.harness.BriefingAssembler'),
        ):
            h = Harness(mock_orch_config)
        # h.scheduler is a real Scheduler here (not replaced by the fixture).
        hook = h.scheduler._callbacks.suppress_blocked_write
        assert hook is not None, 'suppress_blocked_write must be wired (None before step-12)'
        h._action_teardown_tasks['task-X'] += 1  # Counter increment (was set.add — amend)
        assert hook('task-X') is True, 'hook must return True for stamped task_id'
        assert hook('task-Y') is False, 'hook must return False for unstamped task_id'


@pytest.mark.asyncio
class TestTeardownStampClear:
    """Pair F (step-11): stamp/clear discipline in _action_teardown_and_set_status.

    RED until step-12 adds the stamp before the kill and the clear in the finally block.
    """

    async def test_stamp_present_during_cancel_window(self, harness: Harness):
        """(b) task_id is in _action_teardown_tasks when cancel_workflow is called
        (stamped BEFORE the kill) and cleared after the slot clears.

        Fails before step-12 because _action_teardown_tasks doesn't exist.
        """
        stamped_at_cancel: dict[str, bool] = {}
        call_log: list[str] = []

        async def fake_set_status(tid: str, status: str) -> None:
            call_log.append(f'set_status:{tid}:{status}')

        def fake_cancel(tid: str) -> None:
            call_log.append(f'cancel:{tid}')
            # Record whether the stamp was present at cancel time.
            stamped_at_cancel[tid] = tid in harness._action_teardown_tasks

        def fake_is_active(tid: str) -> bool:
            # Active until cancel is logged (simulates immediate slot clear).
            return not any(e == f'cancel:{tid}' for e in call_log)

        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock(side_effect=fake_set_status)
        harness.cancel_workflow = MagicMock(side_effect=fake_cancel)
        harness.hard_cancel_workflow = MagicMock()
        harness.is_workflow_active = MagicMock(side_effect=fake_is_active)
        harness.config.terminal_status_hard_cancel_polls = 3

        task_id = 'task-stamp-check'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='restart',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.cancel_workflow.assert_called_once_with(task_id)  # type: ignore[attr-defined]
        # Stamp must have been present when cancel_workflow was called.
        assert stamped_at_cancel.get(task_id) is True, (
            f'task_id must be in _action_teardown_tasks when cancel_workflow is called; '
            f'stamped_at_cancel={stamped_at_cancel}'
        )
        # After slot clears, stamp must be discarded.
        assert task_id not in harness._action_teardown_tasks, (
            '_action_teardown_tasks must be cleared once the slot clears'
        )

    async def test_park_blocked_write_not_stamped(self, harness: Harness):
        """park does NOT stamp _action_teardown_tasks (target='blocked', no suppression needed).

        A racing workflow _mark_blocked writes the same value (idempotent); stamping would
        suppress park's OWN write via scheduler _suppress_blocked_write.  So _action_teardown_and_set_status
        must skip the stamp/clear entirely when target_status=='blocked'.

        Fails: current code stamps unconditionally, so stamped_at_cancel[task_id] is True.
        """
        stamped_at_cancel: dict[str, bool] = {}
        call_log: list[str] = []

        def fake_cancel(tid: str) -> None:
            call_log.append(f'cancel:{tid}')
            # Record whether the stamp was present at cancel time — expect False for park.
            stamped_at_cancel[tid] = tid in harness._action_teardown_tasks

        def fake_is_active(tid: str) -> bool:
            return not any(e == f'cancel:{tid}' for e in call_log)

        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock()
        harness.cancel_workflow = MagicMock(side_effect=fake_cancel)
        harness.hard_cancel_workflow = MagicMock()
        harness.is_workflow_active = MagicMock(side_effect=fake_is_active)
        harness.config.terminal_status_hard_cancel_polls = 3

        task_id = 'task-park-stamp'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='park',
            status='pending',
            resolved_by='interactive',
            level=2,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.cancel_workflow.assert_called_once_with(task_id)  # type: ignore[attr-defined]
        # park must NOT stamp: _action_teardown_tasks must be empty at cancel time.
        assert stamped_at_cancel.get(task_id) is False, (
            f'task_id must NOT be in _action_teardown_tasks when cancel_workflow is called for park; '
            f'stamped_at_cancel={stamped_at_cancel}'
        )
        # Counter must remain empty after teardown completes.
        assert task_id not in harness._action_teardown_tasks, (
            '_action_teardown_tasks must stay empty for park (no stamp/clear)'
        )

    async def test_abandon_stamp_cleared_no_crash(self, harness: Harness):
        """(c) abandon stamps (harmless — abandon→cancelled is terminal, already protected
        by scheduler terminal-exit gate) and clears cleanly; no crash.

        Fails before step-12 because _action_teardown_tasks doesn't exist.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.set_task_status = AsyncMock()
        harness.is_workflow_active = MagicMock(return_value=False)
        harness.cancel_workflow = MagicMock()

        task_id = 'task-abandon-stamp'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='abandon',
            status='dismissed',
            resolved_by='interactive',
            level=1,
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        # No crash; stamp must be cleared after completion.
        assert task_id not in harness._action_teardown_tasks, (
            '_action_teardown_tasks must not contain task_id after abandon completes'
        )


# ---------------------------------------------------------------------------
# ω3 (task 2196) — dispatch must be SOURCED from the shared Table B
# (escalation.action_effects.ACTION_EFFECTS / effect_for), the same authority
# escalation.server.resolve_issue already consumes (server.py:671), instead
# of the harness's own independent _ACTION_TARGETS copy + action-string
# routing. These tests patch the table itself (rather than asserting today's
# values, which would be green either way) so they can only pass once the
# harness genuinely reads its target/routing through effect_for().
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestActionEffectsTableCoupling:
    """ω3: dispatch must read its target_status/routing from Table B."""

    @pytest.mark.parametrize('action', ['restart', 'park', 'abandon'])
    async def test_teardown_target_status_sourced_from_table(
        self, harness: Harness, action: str,
    ):
        """Patching a teardown action's table target_status must change what
        the harness writes — proving the write is sourced from the table, not
        from a hardcoded local copy (_ACTION_TARGETS).
        """
        orig = ACTION_EFFECTS[(action, ANY, ANY)]
        task_id = f'task-table-{action}'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=action,
            # park stays 'pending' (version-a: kept open at L2); abandon → dismissed; restart → resolved
            status='pending' if action == 'park' else ('dismissed' if action == 'abandon' else 'resolved'),
            resolved_by='interactive',
            level=1,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.is_workflow_active = MagicMock(return_value=False)

        with patch.dict(
            ACTION_EFFECTS,
            {(action, ANY, ANY): TaskEffect('__SENTINEL_TARGET__', orig.workflow_disposition)},
        ):
            harness._on_escalation_resolved(esc)
            await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, '__SENTINEL_TARGET__',
        )

    async def test_routing_follows_workflow_disposition(self, harness: Harness):
        """Routing must follow the table's workflow_disposition, not the action
        string — patching resume's disposition to WORKFLOW_NONE must suppress
        the flip even though the resolved action string is still 'resume'.
        """
        task_id = 'task-table-resume-none'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='escalation-watcher-auto',
            level=1,
        )
        # Not in _escalation_events → orphan (no active workflow)
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        with patch.dict(
            ACTION_EFFECTS, {('resume', ANY, ANY): TaskEffect('pending', WORKFLOW_NONE)},
        ):
            harness._on_escalation_resolved(esc)
            await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_unrecognised_action_effect_none_no_write(self, harness: Harness):
        """effect_for returns None for an action outside the five recognised
        actions → warning, no status write. Parity guard: green both before
        and after the refactor (documents the None path stays behaviour-safe).
        """
        task_id = 'task-table-bogus'
        esc = _make_esc(
            task_id=task_id,
            resolution_action='bogus',
            status='resolved',
            resolved_by='interactive',
            level=1,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_resume_flip_target_sourced_from_table(self, harness: Harness):
        """_cascade_unblock_member's normal blocked→pending flip must also be
        sourced from Table B — closing the third divergent copy of the
        resume→pending mapping (the first two, _ACTION_TARGETS and the
        dispatch action-string routing, were closed in step-2).
        """
        orig = ACTION_EFFECTS[('resume', ANY, ANY)]
        task_id = 'task-table-resume-flip'
        esc = _make_esc(
            task_id=task_id,
            resolution_action=None,
            status='resolved',
            resolved_by='escalation-watcher-auto',
            level=1,
        )
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        # 'status' must be present and AGREE with get_status above — task
        # 3540's corroborating read (INV-3) re-applies the status/liveness gate
        # to this snapshot immediately before the write, so a row omitting
        # 'status' reads as "left the re-pendable statuses" and no flip lands.
        harness.scheduler.get_task = AsyncMock(
            return_value={  # no infra_hold
                'id': task_id, 'status': 'blocked', 'metadata': {},
            },
        )
        harness._escalation_events.pop(task_id, None)  # ensure orphan (no active workflow)

        with patch.dict(
            ACTION_EFFECTS,
            {('resume', ANY, ANY): TaskEffect('__RESUME_SENTINEL__', orig.workflow_disposition)},
        ):
            harness._on_escalation_resolved(esc)
            await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            task_id, '__RESUME_SENTINEL__',
        )


# ---------------------------------------------------------------------------
# Task 3024 (Part 2) — restart clears metadata.merge_retry_pending
#
# A task carrying a merge_retry_pending stamp fast-paths straight to the merge
# phase on dispatch (workflow._resume_merge_retry_if_pending), skipping
# plan/execute/verify/review.  restart's whole purpose is to force a FRESH run,
# so the stamp must not survive it — otherwise the re-dispatch re-enters the
# same fast-path and an operator restart cannot break a wedged task out of it.
# ---------------------------------------------------------------------------


def _replace_metadata_calls(update_task: AsyncMock) -> list[dict]:
    """Return the metadata blob of every update_task call made with mode='replace'.

    Isolates the stamp-clearing write from the restart path's OTHER metadata
    write (the deterministic gate-stamp clear, which uses mode='merge').
    """
    out: list[dict] = []
    for args, kwargs in update_task.await_args_list:
        if kwargs.get('metadata_mode') != 'replace':
            continue
        metadata = kwargs.get('metadata') if 'metadata' in kwargs else args[1]
        out.append(metadata)
    return out


_MRP_METADATA = {
    'merge_retry_pending': {'branch_head': 'X'},
    'sibling': 1,
}


def _wire_stateful_task_store(harness: Harness, metadata: dict) -> dict:
    """Wire get_task/update_task as a tiny stateful stand-in for one task's metadata.

    The restart teardown clears the stamp TWICE — once before the status write
    (to beat a re-dispatch) and once in the finally block after the kill window
    closes (to delete a stamp the dying workflow resurrected in between).  A
    ``get_task`` mock returning the same stamped blob forever would therefore
    make the second, idempotent clear look like a duplicate write.  This fake
    honours delete-by-omission the way fused-memory does, so the second clear
    reads the already-cleaned metadata and correctly writes nothing.

    Returns the mutable store so a test can assert the end state.
    """
    store = {'metadata': dict(metadata)}

    async def _get_task(_task_id):
        return {'id': 'task-1', 'metadata': dict(store['metadata'])}

    async def _update_task(_task_id, metadata=None, *, metadata_mode=None, **_kw):
        incoming = dict(metadata or {})
        if metadata_mode == 'replace':
            store['metadata'] = incoming
        else:  # 'merge'/'additive' — omitted keys are PRESERVED
            store['metadata'] = {**store['metadata'], **incoming}
        return True

    harness.scheduler.get_task = AsyncMock(side_effect=_get_task)
    harness.scheduler.update_task = AsyncMock(side_effect=_update_task)
    return store


@pytest.mark.asyncio
class TestRestartClearsMergeRetryPending:
    """Part 2: restart teardown voids the durable merge-retry stamp."""

    async def test_restart_clears_stamp_before_pending_write(self, harness: Harness):
        """The stamp is dropped by a replace-mode write, other keys preserved."""
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        store = _wire_stateful_task_store(harness, _MRP_METADATA)
        harness.is_workflow_active = MagicMock(return_value=False)

        # Order matters: the clear must land BEFORE the task goes 'pending', or
        # the scheduler can re-dispatch it while the stamp is still readable.
        manager = MagicMock()
        manager.attach_mock(harness.scheduler.update_task, 'update_task')  # type: ignore[arg-type]
        manager.attach_mock(harness.scheduler.set_task_status, 'set_task_status')  # type: ignore[arg-type]

        await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        replaced = _replace_metadata_calls(harness.scheduler.update_task)  # type: ignore[arg-type]
        assert len(replaced) == 1, (
            f'expected exactly one replace-mode clearing write, got {replaced}'
        )
        assert 'merge_retry_pending' not in replaced[0], (
            "replace-mode write must omit 'merge_retry_pending' (delete-by-omission)"
        )
        # Delete-by-omission means every OTHER key must be carried through.
        assert replaced[0].get('sibling') == 1
        # End state at the backend, and proof the post-kill re-clear is a no-op
        # once the first clear landed (exactly one write above).
        assert 'merge_retry_pending' not in store['metadata']
        assert store['metadata'].get('sibling') == 1

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'pending',
        )
        names = [c[0] for c in manager.mock_calls]
        assert names.index('update_task') < names.index('set_task_status'), (
            f'stamp clear must precede the pending write; order was {names}'
        )

    async def test_restart_without_stamp_makes_no_clearing_write(self, harness: Harness):
        """No stamp → no metadata write at all (the common case stays free)."""
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.get_task = AsyncMock(
            return_value={'id': 'task-1', 'metadata': {'sibling': 1}},
        )
        harness.is_workflow_active = MagicMock(return_value=False)

        await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        harness.scheduler.update_task.assert_not_awaited()  # type: ignore[attr-defined]
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'pending',
        )

    async def test_non_restart_teardown_preserves_stamp(self, harness: Harness):
        """abandon must NOT clear the stamp — only restart re-plans from scratch.

        park/abandon are not "run it again"; nothing about them invalidates a
        merge-retry obligation, so the stamp is left for whoever picks the task
        up next (matching how those actions already preserve gate stamps).
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.get_task = AsyncMock(
            return_value={'id': 'task-1', 'metadata': dict(_MRP_METADATA)},
        )
        harness.is_workflow_active = MagicMock(return_value=False)

        await harness._action_teardown_and_set_status('task-1', 'cancelled', 'abandon', escalation_id='esc-task-1-1')

        assert _replace_metadata_calls(harness.scheduler.update_task) == [], (  # type: ignore[arg-type]
            'abandon must make no stamp-clearing write'
        )
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'cancelled',
        )

    async def test_restart_reclears_a_stamp_resurrected_during_the_kill_window(
        self, harness: Harness,
    ):
        """A workflow metadata write racing the teardown must not outlive it.

        The first clear is ordered before the status write so a re-dispatch can
        never read the stamp — which leaves the still-live workflow free to write
        it back in the meantime: every workflow metadata read-modify-write goes
        through ``_merge_fresh_metadata``'s ``{**in_memory, **backend}`` union in
        merge mode, so a stamp still held in that workflow's in-memory copy is
        persisted straight back and the re-dispatch fast-paths to merge anyway.
        The idempotent second clear, after the kill window closes, deletes it.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        store = _wire_stateful_task_store(harness, _MRP_METADATA)

        cancelled: list[str] = []

        def _cancel(task_id):
            # The dying workflow flushes its own metadata (stamp included) on the
            # way out — a merge-mode write, so the cleared key comes back.
            store['metadata'] = {**store['metadata'], **dict(_MRP_METADATA)}
            cancelled.append(task_id)
            return True

        harness.cancel_workflow = MagicMock(side_effect=_cancel)
        harness.hard_cancel_workflow = MagicMock(return_value=True)
        harness.is_workflow_active = MagicMock(side_effect=lambda _tid: not cancelled)
        harness.config.terminal_status_hard_cancel_polls = 3

        await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        harness.cancel_workflow.assert_called_once_with('task-1')  # type: ignore[attr-defined]
        replaced = _replace_metadata_calls(harness.scheduler.update_task)  # type: ignore[arg-type]
        assert len(replaced) == 2, (
            'the post-kill clear must re-fire and delete the resurrected stamp; '
            f'replace-mode writes were {replaced}'
        )
        assert all('merge_retry_pending' not in m for m in replaced)
        # What actually matters: the restart does not leave the stamp behind.
        assert 'merge_retry_pending' not in store['metadata']
        assert store['metadata'].get('sibling') == 1

    async def test_unreadable_task_is_logged_not_silently_skipped(
        self, harness: Harness, caplog,
    ):
        """A None read must be loud: it is the failure that actually happens.

        ``scheduler.get_task`` catches every exception and returns ``None``, so
        the realistic read failure is not the except arm but a falsy task.
        Returning quietly there would make 'this task had no obligation'
        indistinguishable from 'we could not tell' — the silent degradation the
        no-silent-fail-soft invariant forbids.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.get_task = AsyncMock(return_value=None)
        harness.is_workflow_active = MagicMock(return_value=False)

        with caplog.at_level(logging.WARNING, logger='orchestrator.harness'):
            await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        harness.scheduler.update_task.assert_not_awaited()  # type: ignore[attr-defined]
        assert any(
            'could not read task task-1 to clear merge_retry_pending' in r.getMessage()
            for r in caplog.records
        ), f'an unreadable task must be logged; records={caplog.records}'
        # Best-effort: the restart still proceeds.
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'pending',
        )

    async def test_rejected_clearing_write_is_not_logged_as_success(
        self, harness: Harness, caplog,
    ):
        """update_task returns False on MCP failure — it does not raise.

        Emitting the 'cleared merge_retry_pending stamp' line regardless would
        actively mislead an operator debugging a restart that failed to break the
        fast-path: they would read the success line and rule out the real cause.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.get_task = AsyncMock(
            return_value={'id': 'task-1', 'metadata': dict(_MRP_METADATA)},
        )
        harness.scheduler.update_task = AsyncMock(return_value=False)
        harness.is_workflow_active = MagicMock(return_value=False)

        with caplog.at_level(logging.INFO, logger='orchestrator.harness'):
            await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        messages = [r.getMessage() for r in caplog.records]
        assert any('was rejected (update_task returned False)' in m for m in messages), (
            f'a rejected clearing write must be logged as a failure; got {messages}'
        )
        assert not any('cleared merge_retry_pending stamp' in m for m in messages), (
            f'must not claim the stamp was cleared when the write never landed; {messages}'
        )
        # Best-effort: the restart still proceeds.
        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'pending',
        )

    async def test_clear_failure_does_not_block_the_restart(self, harness: Harness):
        """A metadata write failure must not swallow the restart itself.

        The clear is best-effort: it runs before the status write, so an
        unguarded raise here would abort the teardown and leave the task stuck
        in its pre-restart status with the kill sequence never run — strictly
        worse than a surviving stamp.
        """
        harness.scheduler.get_status = AsyncMock(return_value='blocked')
        harness.scheduler.get_task = AsyncMock(
            return_value={'id': 'task-1', 'metadata': dict(_MRP_METADATA)},
        )
        harness.scheduler.update_task = AsyncMock(side_effect=RuntimeError('mcp down'))
        harness.is_workflow_active = MagicMock(return_value=False)

        await harness._action_teardown_and_set_status('task-1', 'pending', 'restart', escalation_id='esc-task-1-1')

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            'task-1', 'pending',
        )


# ---------------------------------------------------------------------------
# Task 3096 — an eval-lane record (shared/src/shared/eval_lane.py) is inert:
# no workflow wake, no cascade, no task-status write, whatever the action.
# ---------------------------------------------------------------------------

_EVAL_WORKTREE = '/home/leo/src/dark-factory-eval-worktrees/shadow_5383_01JCELL/run-c2fbbe84'
_PRODUCTION_WORKTREE = '/home/leo/src/dark-factory/.worktrees/5383'

_EVAL_LANE_RECORDS = pytest.mark.parametrize(
    ('task_id', 'worktree'),
    [('5383', _EVAL_WORKTREE), ('df_task_2430_adv_plan', None)],
)


def _assert_no_task_effect(harness: Harness) -> None:
    harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]
    harness.scheduler.get_status.assert_not_awaited()  # type: ignore[attr-defined]
    harness.scheduler.get_task.assert_not_awaited()  # type: ignore[attr-defined]


@pytest.mark.asyncio
class TestEvalLaneResolutionIsInert:
    @_EVAL_LANE_RECORDS
    @pytest.mark.parametrize(
        'resolution_action', [None, 'resume', 'abandon', 'close_only'],
    )
    async def test_no_status_effect_without_a_live_workflow(
        self, harness: Harness, task_id: str, worktree: str | None,
        resolution_action: str | None,
    ):
        esc = _make_esc(
            task_id=task_id, worktree=worktree,
            resolution_action=resolution_action, status='resolved',
        )

        harness._on_escalation_resolved(esc)
        await asyncio.gather(*list(harness._background_tasks))

        _assert_no_task_effect(harness)

    @_EVAL_LANE_RECORDS
    @pytest.mark.parametrize('status', ['resolved', 'dismissed'])
    async def test_live_workflow_is_not_woken(
        self, harness: Harness, task_id: str, worktree: str | None, status: str,
    ):
        event = asyncio.Event()
        harness._escalation_events[task_id] = event

        harness._on_escalation_resolved(
            _make_esc(task_id=task_id, worktree=worktree, status=status),
        )

        assert not event.is_set()

    @_EVAL_LANE_RECORDS
    async def test_merge_halt_owner_is_still_unhalted(
        self, harness: Harness, task_id: str, worktree: str | None,
    ):
        esc = _make_esc(task_id=task_id, worktree=worktree, status='resolved')
        merge_worker = MagicMock()
        merge_worker.is_halt_owner = MagicMock(side_effect=lambda esc_id: esc_id == esc.id)
        harness._merge_worker = merge_worker

        harness._on_escalation_resolved(esc)

        merge_worker.unhalt_wip.assert_called_once_with()

    async def test_same_id_from_production_worktree_still_wakes(self, harness: Harness):
        event = asyncio.Event()
        harness._escalation_events['5383'] = event

        harness._on_escalation_resolved(
            _make_esc(task_id='5383', worktree=_PRODUCTION_WORKTREE),
        )

        assert event.is_set()

    async def test_same_id_from_production_worktree_still_repends(self, harness: Harness):
        harness._on_escalation_resolved(
            _make_esc(task_id='5383', worktree=_PRODUCTION_WORKTREE),
        )
        await asyncio.gather(*list(harness._background_tasks))

        harness.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            '5383', 'pending',
        )

    async def test_contained_filing_through_the_real_server_is_inert(
        self, harness: Harness, tmp_path: Path,
    ):
        queue = EscalationQueue(tmp_path / 'esc')
        harness._escalation_queue = queue
        queue.set_resolve_callback(harness._on_escalation_resolved)
        server = create_server(queue, startup_sweep=False)
        event = asyncio.Event()
        harness._escalation_events['5383'] = event

        tool = await server.get_tool('escalate_blocker')
        assert isinstance(tool, FunctionTool)
        result = await tool.fn(
            task_id='5383',
            worktree=_EVAL_WORKTREE,
            agent_role='implementer',
            category='design_concern',
            summary='refusing seeded wrong step',
        )

        assert result['status'] == 'resolved', result
        record = queue.get(result['id'])
        assert record is not None
        assert harness._resolve_escalation_action(record) == 'close_only'
        assert not event.is_set()
        await asyncio.gather(*list(harness._background_tasks))
        harness.scheduler.set_task_status.assert_not_awaited()  # type: ignore[attr-defined]
        harness.scheduler.get_task.assert_not_awaited()  # type: ignore[attr-defined]
