"""Tests for Harness._reap_orphan_l0_escalations()."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _curator_fake import FakeCurator
from escalation.classify import (
    DONE_STEP_COMMIT_ORPHAN_CLASS,
    HARNESS_ROLE,
    SCOPE_DIVERGENCE_SUGGESTED_ACTION,
    is_done_step_commit_orphan,
)
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.escalation_router import AGGREGATE_ROLE, status_info_sentinel
from orchestrator.harness import Harness


@pytest.fixture
def harness(tmp_path: Path, mock_orch_config) -> Harness:
    """Real Harness with a real EscalationQueue on tmp_path.

    Other internals are mocked; only the reaper path is under test.
    """
    mock_orch_config.orphan_l0_reaper_enabled = True
    mock_orch_config.orphan_l0_timeout_secs = 60.0
    mock_orch_config.orphan_l0_check_interval_secs = 1.0
    mock_orch_config.info_l0_router_enabled = True
    mock_orch_config.info_l0_router_ticket_timeout_secs = 900.0
    mock_orch_config.info_l0_router_max_conversions_per_sweep = 20

    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        h = Harness(mock_orch_config)

    # Task 2878: h.scheduler is a MagicMock (Scheduler is patched above), so
    # is_actively_held() would otherwise return a truthy Mock by default.
    # Default to "not held" so the existing "no live holder -> promote"
    # semantics are preserved for every test in this file; tests exercising
    # the live-recheck gate override this explicitly.
    h.scheduler.is_actively_held = MagicMock(return_value=False)

    # The reaper reads get_task for a record under a live signal and for the
    # done-step-commit class; tests that don't stub it would otherwise hit an
    # un-awaitable MagicMock. Default to a benign in-progress row, mirroring
    # task 2878's is_actively_held default. Tests needing a specific row
    # override this explicitly.
    h.scheduler.get_task = AsyncMock(
        return_value={'status': 'in-progress', 'metadata': {}},
    )

    # Task 5223: an aged info L0 is routed through the curator, never by
    # Scheduler.dispatch_tool's live HTTP path.
    h.scheduler.dispatch_tool = FakeCurator()

    h._escalation_queue = EscalationQueue(tmp_path / 'escalations')
    return h


def _submit_aged(
    queue: EscalationQueue,
    task_id: str,
    seconds_ago: float,
    *,
    level: int = 0,
    category: str = 'design_concern',
    worktree: str | None = None,
    severity: str = 'blocking',
) -> Escalation:
    """Submit an escalation whose timestamp is ``seconds_ago`` in the past.

    Blocking by default: the info-L0 router (task 5223) owns aged info L0s,
    and these tests describe the reaper's blocking path.
    """
    ts = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='integration-reviewer',
        severity=severity,
        category=category,
        summary=f'aged {seconds_ago}s',
        detail='detail',
        suggested_action='investigate',
        timestamp=ts,
        worktree=worktree,
        level=level,
    )
    queue.submit(esc)
    return esc


def _submit_aged_done_step_commit_orphan(
    queue: EscalationQueue,
    task_id: str,
    seconds_ago: float,
    *,
    step_id: str = 'step-7',
    stale_commit: str = 'fb62c8e439abc123',
) -> Escalation:
    """Submit an aged L0 matching the done-step-commit class filed by
    ``TaskWorkflow._escalate_unreconciled_done_step`` (workflow.py:5488) —
    ``agent_role='orchestrator'``, ``category='infra_issue'``,
    ``suggested_action='verify_wip_reconciliation'``.
    """
    ts = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='orchestrator',
        severity='info',
        category='infra_issue',
        summary=(
            f"Done step {step_id}'s commit {stale_commit[:10]} is orphaned "
            'and could not be auto-reconciled against WIP tip <none>'
        ),
        detail=(
            f'Step {step_id} recorded commit {stale_commit}, which is no '
            'longer reachable from HEAD.'
        ),
        suggested_action='verify_wip_reconciliation',
        timestamp=ts,
        level=0,
    )
    queue.submit(esc)
    return esc


class TestOrphanL0Reaper:
    """Harness._reap_orphan_l0_escalations promotes aged orphan L0s to L1."""

    @pytest.mark.asyncio
    async def test_no_queue_is_noop(self, harness: Harness):
        harness._escalation_queue = None
        assert await harness._reap_orphan_l0_escalations() == 0

    @pytest.mark.asyncio
    async def test_empty_queue(self, harness: Harness):
        assert await harness._reap_orphan_l0_escalations() == 0

    @pytest.mark.asyncio
    async def test_young_l0_not_promoted(self, harness: Harness):
        assert harness._escalation_queue is not None
        _submit_aged(harness._escalation_queue, 'review-abc', seconds_ago=10.0)
        assert await harness._reap_orphan_l0_escalations() == 0
        pending = harness._escalation_queue.get_pending()
        assert len(pending) == 1
        assert pending[0].level == 0

    @pytest.mark.asyncio
    async def test_aged_orphan_l0_promoted(self, harness: Harness):
        assert harness._escalation_queue is not None
        original = _submit_aged(
            harness._escalation_queue, 'review-abc', seconds_ago=300.0,
            worktree='/home/leo/src/dark-factory/.worktrees/review-abc',
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 1

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        # Original is dismissed
        refreshed = harness._escalation_queue.get(original.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'

        # New L1 exists
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1
        l1 = l1s[0]
        assert l1.task_id == 'review-abc'
        assert l1.agent_role == 'harness-orphan-reaper'
        assert l1.category == 'design_concern'
        assert l1.suggested_action == original.suggested_action
        assert l1.status == 'pending'
        assert original.summary in l1.summary  # original summary preserved
        # A1: the promoted L1 cites a durable branch ref, not the ephemeral
        # worktree (which is reaped before a human reads it).
        assert l1.worktree is None
        assert 'branch=task/review-abc' in (l1.detail or '')

    @pytest.mark.asyncio
    async def test_aged_orphan_l0_with_open_l1_dismissed_not_promoted(
        self, harness: Harness,
    ):
        """B2: an aged orphan L0 for a task that already has an open L1 is
        dismissed by the reaper, not promoted to a duplicate "echo" L1.

        Reproduces the 3843/3861/3555 echo pattern: a still-pending L0 was
        re-promoted ~10 min after the workflow had already raised an L1 for
        the same condition.
        """
        assert harness._escalation_queue is not None
        # An L1 is already open for this task (e.g. raised by the workflow).
        _submit_aged(
            harness._escalation_queue, 'task-99', seconds_ago=5.0, level=1,
        )
        # A separate aged orphan L0 exists for the same task.
        orphan = _submit_aged(
            harness._escalation_queue, 'task-99', seconds_ago=300.0, level=0,
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 0  # nothing promoted

        # The orphan L0 was dismissed by the reaper...
        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'

        # ...and no second L1 was created — only the pre-existing one remains.
        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1

    @pytest.mark.asyncio
    async def test_active_workflow_l0_not_promoted(self, harness: Harness):
        """An L0 for a task_id with an active workflow is left alone."""
        assert harness._escalation_queue is not None
        import asyncio
        _submit_aged(harness._escalation_queue, 'task-42', seconds_ago=300.0)
        harness._escalation_events['task-42'] = asyncio.Event()

        assert await harness._reap_orphan_l0_escalations() == 0

    @pytest.mark.asyncio
    async def test_live_holder_l0_not_promoted(self, harness: Harness):
        """Task 2878: kill the stale-snapshot FP race against live
        redispatches.

        A divergence-class L0 (filed by
        ``TaskWorkflow._check_scope_invariant`` when metadata.files trails
        plan.files during in-flight scope reconciliation) is aged past
        ``orphan_l0_timeout_secs`` and its task_id is no longer in
        ``_escalation_events`` — the dict is popped on workflow-slot exit
        and goes stale across a coordinated batch-redispatch tick, even
        though the scheduler still shows the task actively holding its
        metadata.files locks (a live/re-dispatched workflow). The reaper
        must re-check live holder state via ``Scheduler.is_actively_held``
        before promoting, and skip (fail-safe wait) when it is True.

        RED on main: the reaper ignores live holder state and promotes the
        L0 unconditionally once it's absent from ``_escalation_events`` and
        aged out, so count == 1 and an L1 is filed instead of 0/none.
        """
        assert harness._escalation_queue is not None
        original = _submit_aged_divergence(
            harness, 'task-42', 300.0, filing_claimant_run_id=None,
        )
        # Deliberately NOT added to harness._escalation_events, so the
        # stale-snapshot gate alone would not skip it.

        # Scheduler shows the task actively holding its metadata.files
        # locks right now — a live/re-dispatched workflow.
        harness.scheduler.is_actively_held = MagicMock(return_value=True)

        assert await harness._reap_orphan_l0_escalations() == 0

        refreshed = harness._escalation_queue.get(original.id)
        assert refreshed is not None
        assert refreshed.status == 'pending'

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 0

    @pytest.mark.asyncio
    async def test_l1_not_touched(self, harness: Harness):
        """Level-1 escalations are never promoted (they're already at the top)."""
        assert harness._escalation_queue is not None
        _submit_aged(
            harness._escalation_queue, 'review-abc', seconds_ago=300.0, level=1,
        )
        assert await harness._reap_orphan_l0_escalations() == 0
        pending = harness._escalation_queue.get_pending()
        assert len(pending) == 1
        assert pending[0].level == 1

    @pytest.mark.asyncio
    async def test_multiple_orphans_all_promoted(self, harness: Harness):
        assert harness._escalation_queue is not None
        _submit_aged(harness._escalation_queue, 'review-a', seconds_ago=300.0)
        _submit_aged(harness._escalation_queue, 'review-b', seconds_ago=300.0)
        _submit_aged(harness._escalation_queue, 'review-c', seconds_ago=10.0)  # young

        assert await harness._reap_orphan_l0_escalations() == 2

        pending = harness._escalation_queue.get_pending()
        l1s = [e for e in pending if e.level == 1]
        l0s = [e for e in pending if e.level == 0]
        assert len(l1s) == 2
        assert len(l0s) == 1  # the young one remains

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'task_row',
        [
            pytest.param({'status': 'done', 'metadata': {'done_provenance': {'kind': 'merged'}}}, id='merged'),
            pytest.param(
                {'status': 'done', 'metadata': {'done_provenance': {'kind': 'found_on_main'}}},
                id='found_on_main',
            ),
            pytest.param(
                {'status': 'done', 'metadata': {'done_provenance': {'kind': 'dispatch-gate-marker-found'}}},
                id='dispatch-gate-marker-found',
            ),
            pytest.param({'status': 'done', 'metadata': {}}, id='provenance-absent'),
            pytest.param({'status': 'in-progress', 'metadata': {}}, id='still-live'),
            pytest.param(None, id='no-task-row'),
        ],
    )
    async def test_done_step_commit_orphan_closes_status_info_under_its_aggregate(
        self, harness: Harness, task_row: dict | None,
    ):
        """Task 5223 replaced task 2725's dismiss-or-promote split for this
        always-info class: the info-L0 router closes it ``status-info`` whatever
        the subject's state, and one aggregate L1 per sweep lists it
        (plans/info-l0-disposition-router-prd.md D8)."""
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-2679', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(return_value=task_row)

        assert await harness._reap_orphan_l0_escalations() == 0

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert (refreshed.status, refreshed.resolution_class) == ('dismissed', 'status-info')
        assert _reaper_l1s(harness._escalation_queue) == []
        (aggregate,) = [
            e for e in harness._escalation_queue.get_by_task(
                status_info_sentinel(DONE_STEP_COMMIT_ORPHAN_CLASS), status='pending', level=1,
            )
            if e.agent_role == AGGREGATE_ROLE
        ]
        assert orphan.id in aggregate.detail

    @pytest.mark.asyncio
    async def test_non_step_commit_class_orphan_unaffected_by_status_lookup(
        self, harness: Harness,
    ):
        """Task 2725: the terminal+merged skip is scoped to the
        done-step-commit class only. A differently-classed aged orphan
        (agent_role='integration-reviewer', category='design_concern' —
        see ``_submit_aged``) on a done+merged task is promoted exactly as
        before, and the class-gate short-circuits before ever awaiting
        ``scheduler.get_task``.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged(
            harness._escalation_queue, 'task-other-class', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={
                'status': 'done',
                'metadata': {'done_provenance': {'kind': 'merged'}},
            },
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 1
        harness.scheduler.get_task.assert_not_awaited()

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1
        assert l1s[0].task_id == 'task-other-class'

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'


class TestDoneStepCommitArmUnderTheKillSwitch:
    """Task 2725's done-step-commit arm as it ran before the info-L0 router.

    With ``info_l0_router_enabled`` hot-reloaded off, this always-info class
    falls past the router branch to the arm again, so the kill switch's
    fallback keeps the coverage it had (task 5223).
    """

    @pytest.fixture
    def harness(self, harness: Harness) -> Harness:
        harness.config.info_l0_router_enabled = False
        return harness

    @pytest.mark.asyncio
    async def test_done_step_commit_orphan_dismissed_when_subject_terminal_merged(
        self, harness: Harness,
    ):
        """Task 2725: a done-step-commit-class orphan (filed by
        ``TaskWorkflow._escalate_unreconciled_done_step``) whose subject
        task is terminal ('done') and merged
        (``done_provenance.kind='merged'``) is a rebase-superseded false
        positive — the step's content landed on main under a new SHA, so
        the reaper dismisses the orphan instead of promoting a duplicate
        manual-triage L1.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-2679', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={
                'status': 'done',
                'metadata': {'done_provenance': {'kind': 'merged'}},
            },
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 0  # nothing promoted

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'
        # Positively distinguish this benign rebase-superseded dismiss path
        # from the has_open_l1 dismiss branch and the promotion path, both
        # of which also use resolved_by='harness-orphan-reaper'.
        assert refreshed.resolution is not None
        assert 'rebase-superseded' in refreshed.resolution

        # No new L1 was created for this orphan.
        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'metadata',
        [
            pytest.param(
                {'done_provenance': {'kind': 'found_on_main'}}, id='found_on_main',
            ),
            pytest.param(
                {'done_provenance': {'kind': 'operational-verified'}},
                id='operational-verified',
            ),
            pytest.param({}, id='provenance-absent'),
        ],
    )
    async def test_done_step_commit_orphan_promoted_when_subject_not_merged(
        self, harness: Harness, metadata: dict,
    ):
        """Task 2725: a done-step-commit-class orphan whose subject task is
        'done' but NOT in the terminal+merged family must still be
        promoted — the dismiss skip is scoped narrowly to positively
        confirmed merges only:

        - 'found_on_main' is deliberately excluded — it is the class this
          skip might otherwise mask, and it already has its own dedicated
          landing guards (PRD 5dd39a4c42, batch 2674-2683).
        - 'operational-verified' is a commitless closure kind — never had
          a step commit to orphan in the first place.
        - Absent provenance can't be positively confirmed benign — fail
          open (promote).

        Fails against step-2's naive status=='done' impl, which wrongly
        dismisses all three instead of promoting.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-not-merged', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={'status': 'done', 'metadata': metadata},
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 1

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1
        assert l1s[0].agent_role == 'harness-orphan-reaper'
        assert l1s[0].task_id == 'task-not-merged'

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        # Dismissed via the PROMOTION path (superseded-by-L1), not the
        # benign rebase-superseded skip message.
        assert refreshed.resolution is not None
        assert 'Auto-promoted to level 1' in refreshed.resolution
        assert 'rebase-superseded' not in refreshed.resolution

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'kind',
        [
            pytest.param(
                'dispatch-gate-marker-found', id='dispatch-gate-marker-found',
            ),
            pytest.param(
                'dispatch-gate-content-equivalent',
                id='dispatch-gate-content-equivalent',
            ),
        ],
    )
    async def test_done_step_commit_orphan_dismissed_for_other_merged_kinds(
        self, harness: Harness, kind: str,
    ):
        """Task 2725: the merged family covers three done_provenance.kind
        values. 'merged' is covered by
        test_done_step_commit_orphan_dismissed_when_subject_terminal_merged
        above — this locks in the remaining two dispatch-gate kinds.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-merged-family', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={
                'status': 'done',
                'metadata': {'done_provenance': {'kind': kind}},
            },
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 0  # nothing promoted

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'
        # Positively distinguish this benign rebase-superseded dismiss path
        # from the has_open_l1 dismiss branch and the promotion path, both
        # of which also use resolved_by='harness-orphan-reaper'.
        assert refreshed.resolution is not None
        assert 'rebase-superseded' in refreshed.resolution

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 0

    @pytest.mark.asyncio
    async def test_done_step_commit_orphan_dismissed_when_subject_cancelled(
        self, harness: Harness,
    ):
        """A cancelled subject will never land the step, so its done-step-commit
        orphan is moot: dismissed, never promoted (amendment 2026-09-08 (b)(i))."""
        queue = _bound_queue(harness)
        orphan = _submit_aged_done_step_commit_orphan(
            queue, 'task-cancelled', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={'status': 'cancelled', 'metadata': {}},
        )

        assert await harness._reap_orphan_l0_escalations() == 0

        refreshed = queue.get(orphan.id)
        assert refreshed is not None
        assert (refreshed.status, refreshed.resolved_by) == (
            'dismissed', 'harness-orphan-reaper',
        )
        assert _reaper_l1s(queue) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'status',
        [
            pytest.param('pending', id='pending'),
            pytest.param('in-progress', id='in-progress'),
            pytest.param('blocked', id='blocked'),
        ],
    )
    async def test_done_step_commit_orphan_promoted_when_subject_still_live(
        self, harness: Harness, status: str,
    ):
        """Task 2725: a done-step-commit orphan whose subject task has not
        yet reached a terminal status is promoted as before — the
        rebase-superseded false positive only exists once the task has
        actually reached done+merged.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-still-live', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(
            return_value={'status': status, 'metadata': {}},
        )

        count = await harness._reap_orphan_l0_escalations()
        assert count == 1

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1
        assert l1s[0].agent_role == 'harness-orphan-reaper'
        assert l1s[0].task_id == 'task-still-live'

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolution is not None
        assert 'Auto-promoted to level 1' in refreshed.resolution

    @pytest.mark.asyncio
    async def test_done_step_commit_orphan_promoted_when_get_task_returns_none(
        self, harness: Harness,
    ):
        """Task 2725: fail-safe — if scheduler.get_task cannot confirm the
        subject task (``None`` on failure or absence), the orphan is
        promoted rather than silently dismissed.
        """
        assert harness._escalation_queue is not None
        orphan = _submit_aged_done_step_commit_orphan(
            harness._escalation_queue, 'task-unknown', seconds_ago=300.0,
        )
        harness.scheduler.get_task = AsyncMock(return_value=None)

        count = await harness._reap_orphan_l0_escalations()
        assert count == 1

        all_escs = [
            harness._escalation_queue.get(p.stem)
            for p in (harness._escalation_queue.queue_dir).glob('esc-*.json')
        ]
        l1s = [e for e in all_escs if e and e.level == 1]
        assert len(l1s) == 1
        assert l1s[0].task_id == 'task-unknown'

        refreshed = harness._escalation_queue.get(orphan.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolution is not None
        assert 'Auto-promoted to level 1' in refreshed.resolution


# ---------------------------------------------------------------------------
# task 3541 (eta), part 4 — THE IMMORTAL-L0 FIX (spec S6).
#
# The reaper's two liveness gates (`esc.task_id in _escalation_events`, and
# `scheduler.is_actively_held`) ask "is ANY workflow live for this task?".
# Spec S6 says the question is a different one: "is the incarnation that FILED
# this record still live?"  A newer incarnation never keeps a prior
# incarnation's unconsumed L0 alive — but under the task-level gates it does,
# forever, because a re-dispatched task is perpetually "live".
#
# The gates also move BELOW the age check, so the cheap filters stay cheap: a
# `get_task` is paid only for records that are BOTH aged out AND currently
# deferred, and it is reused by the done-step-commit branch rather than
# adding a second RPC.
# ---------------------------------------------------------------------------

_FILER_ID = 'run-old/sess-old/pid=111'
_LIVE_ID = 'run-new/sess-new/pid=222'


def _bound_queue(harness: Harness) -> EscalationQueue:
    """The queue the `harness` fixture bound, narrowed from `... | None`."""
    queue = harness._escalation_queue
    assert queue is not None
    return queue


def _submit_aged_blocking(
    harness: Harness,
    task_id: str,
    seconds_ago: float,
    *,
    filing_claimant_run_id: str | None = None,
    severity: str = 'blocking',
    agent_role: str = 'implementer',
    category: str = 'design_concern',
    summary: str | None = None,
    suggested_action: str = 'investigate',
) -> Escalation:
    """An aged L0 that is L0-LEGAL and non-info, so link 4 can decide it.

    `severity='info'` buckets NON_PINNING at link 1, which is neither
    `dead_l0` nor `queue_handoff`, and is deliberately outside the new
    promotion arm.

    Takes the HARNESS rather than the queue so the `harness` fixture's binding
    is resolved in one place instead of at every call site.
    """
    queue = _bound_queue(harness)
    ts = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role=agent_role,
        severity=severity,
        category=category,
        summary=summary or f'aged {seconds_ago}s',
        detail='detail',
        suggested_action=suggested_action,
        timestamp=ts,
        level=0,
        filing_claimant_run_id=filing_claimant_run_id,
    )
    queue.submit(esc)
    return esc


def _submit_aged_divergence(
    harness: Harness,
    task_id: str,
    seconds_ago: float,
    *,
    filing_claimant_run_id: str | None,
) -> Escalation:
    """An aged L0 in the shape `TaskWorkflow._escalate_scope_invariant_violation` files."""
    return _submit_aged_blocking(
        harness, task_id, seconds_ago,
        filing_claimant_run_id=filing_claimant_run_id,
        agent_role=HARNESS_ROLE,
        category='infra_issue',
        summary=f'plan.files/metadata.files divergence detected for task {task_id}',
        suggested_action=SCOPE_DIVERGENCE_SUGGESTED_ACTION,
    )


def _make_live(
    harness: Harness,
    tid: str,
    *,
    claimant_run_id: str | None,
    metadata: dict | None = None,
) -> AsyncMock:
    """Make *tid* read as held by an incarnation stamped *claimant_run_id*."""
    harness.scheduler.is_actively_held = MagicMock(return_value=True)
    getter = AsyncMock(return_value={
        'status': 'in-progress',
        'claimant_run_id': claimant_run_id,
        'metadata': metadata or {},
    })
    harness.scheduler.get_task = getter  # type: ignore[method-assign]
    return getter


@pytest.mark.asyncio
class TestOrphanL0PromotesOnFilingIncarnationDeath:
    """Spec S6: liveness is judged against the FILER, never against the task."""

    async def test_a_prior_incarnations_l0_is_promoted_under_a_newer_workflow(
        self, harness: Harness,
    ) -> None:
        """THE FIX.  Both task-level gates say "live"; the record still promotes.

        Without it this record is immortal: every sweep sees a live workflow
        for the task and defers, while the incarnation that could consume the
        handoff died long ago.
        """
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 1

    async def test_the_filers_own_live_l0_is_still_deferred(
        self, harness: Harness,
    ) -> None:
        """A genuinely live handoff — the consumer is still there to consume it."""
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        _make_live(harness, 'T1', claimant_run_id=_FILER_ID)

        assert await harness._reap_orphan_l0_escalations() == 0

    @pytest.mark.parametrize(
        ('filed_by', 'live_id'),
        [
            pytest.param(None, _LIVE_ID, id='legacy-record-no-filing-identity'),
            pytest.param(_FILER_ID, None, id='in-memory-holder-no-identity'),
            pytest.param('bare-session-id', _LIVE_ID, id='filer-not-composed'),
            pytest.param(_FILER_ID, 'bare-session-id', id='live-not-composed'),
            pytest.param('', _LIVE_ID, id='blank-filing-identity'),
        ],
    )
    async def test_every_unprovable_case_is_still_deferred(
        self, harness: Harness, filed_by: str | None, live_id: str | None,
    ) -> None:
        """FAIL-SAFE, inherited from `classify_pins` rather than re-derived.

        The classifier may only convert an L0 when it can PROVE the filing
        incarnation dead.  An unknown identity on EITHER side — absent, blank,
        or not in `compose_claimant_run_id` shape — is not proof, so the record
        stays a QUEUE_HANDOFF and the reaper behaves exactly as it does today.
        """
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=filed_by,
        )
        _make_live(harness, 'T1', claimant_run_id=live_id)

        assert await harness._reap_orphan_l0_escalations() == 0

    async def test_no_live_incarnation_promotes_without_a_task_read(
        self, harness: Harness,
    ) -> None:
        """UNCHANGED, and still free: the common case pays no `get_task`."""
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        getter = AsyncMock(return_value={'status': 'in-progress', 'metadata': {}})
        harness.scheduler.get_task = getter  # type: ignore[method-assign]

        assert await harness._reap_orphan_l0_escalations() == 1
        getter.assert_not_awaited()

    async def test_a_young_record_is_skipped_without_a_task_read(
        self, harness: Harness,
    ) -> None:
        """The gates moved BELOW the age check, so cheap filters stay cheap."""
        _submit_aged_blocking(
            harness, 'T1', 1.0,
            filing_claimant_run_id=_FILER_ID,
        )
        getter = _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 0
        getter.assert_not_awaited()

    async def test_at_most_one_task_read_per_record(
        self, harness: Harness,
    ) -> None:
        """The done-step-commit arm reuses the row the liveness arm fetched.

        A dead filer under a live signal is the one record shape that reaches
        BOTH readers: the liveness arm reads the row to name the current
        claimant, then the done-step-commit arm reads it to rule out a
        rebase-superseded subject.
        """
        esc = _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
            agent_role=HARNESS_ROLE,
            category='infra_issue',
            suggested_action='verify_wip_reconciliation',
        )
        assert is_done_step_commit_orphan(esc)
        getter = _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 1

        assert getter.await_count == 1, (
            f'one record must cost exactly one get_task, got '
            f'{getter.await_count}'
        )


def _ago(seconds: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()


def _no_stamp() -> dict:
    return {}


def _routing_stamp(seconds_ago: float = 5.0) -> dict:
    return {'routing': {'latest': {
        'role': 'reviewer_comprehensive', 'decided_at': _ago(seconds_ago),
    }}}


def _merge_phase_stamp(seconds_ago: float = 5.0) -> dict:
    return {'merge_phase_liveness': {'entered_at': _ago(seconds_ago)}}


def _pending_l1s(harness: Harness, tid: str) -> list[Escalation]:
    return [
        e for e in _bound_queue(harness).get_by_task(tid, status='pending')
        if e.level == 1
    ]


@pytest.mark.asyncio
class TestDivergenceL0FollowsTheFilingIncarnationAlone:
    """A divergence L0's fate is decided by its filer's liveness, never by a stamp.

    A live in-slot reviewer or adjudicator always carries a live signal, so the
    filing-incarnation arm already defers its L0.  A `routing.latest` or
    `merge_phase_liveness` stamp on the task row therefore proves nothing the
    arm has not: it is left by a FINISHED invocation, or by a NEWER incarnation
    that spec S6 forbids from keeping a prior incarnation's L0 alive.
    """

    @pytest.mark.parametrize(
        'stamp',
        [
            pytest.param(_no_stamp, id='no-stamp'),
            pytest.param(_routing_stamp, id='fresh-routing'),
            pytest.param(_merge_phase_stamp, id='fresh-merge-phase'),
        ],
    )
    async def test_a_dead_filers_divergence_l0_is_promoted_despite_a_newer_incarnations_fresh_stamp(
        self, harness: Harness, stamp,
    ) -> None:
        esc = _submit_aged_divergence(
            harness, 'T1', 120.0, filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID, metadata=stamp())

        assert await harness._reap_orphan_l0_escalations() == 1

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'
        assert len(_pending_l1s(harness, 'T1')) == 1

    @pytest.mark.parametrize(
        'stamp',
        [
            pytest.param(_no_stamp, id='no-stamp'),
            pytest.param(_routing_stamp, id='fresh-routing'),
            pytest.param(_merge_phase_stamp, id='fresh-merge-phase'),
        ],
    )
    async def test_a_signal_less_divergence_l0_is_promoted_whatever_its_stamps(
        self, harness: Harness, stamp,
    ) -> None:
        """The row is read once, by the landing check, and its stamps change nothing."""
        esc = _submit_aged_divergence(
            harness, 'T1', 120.0, filing_claimant_run_id=_FILER_ID,
        )
        getter = AsyncMock(return_value={'status': 'in-progress', 'metadata': stamp()})
        harness.scheduler.get_task = getter

        assert await harness._reap_orphan_l0_escalations() == 1

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'
        assert len(_pending_l1s(harness, 'T1')) == 1
        getter.assert_awaited_once_with('T1')

    async def test_a_live_in_slot_reviewers_divergence_l0_is_deferred_however_old_its_dispatch(
        self, harness: Harness,
    ) -> None:
        """The esc-3000-2 shape: a reviewer dispatch more than 610s before the sweep."""
        esc = _submit_aged_divergence(
            harness, 'T1', 650.0, filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(
            harness, 'T1', claimant_run_id=_FILER_ID,
            metadata=_routing_stamp(seconds_ago=650.0),
        )

        assert await harness._reap_orphan_l0_escalations() == 0

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'pending'
        assert _pending_l1s(harness, 'T1') == []


@pytest.mark.asyncio
class TestScopeDivergenceL0OnALandedSubject:
    """A divergence L0 asks for the task's lock scope to be reconciled before it
    lands, so a merged or cancelled subject moots it; any other subject still
    needs a human."""

    @pytest.mark.parametrize(
        'row',
        [
            pytest.param(
                {'status': 'done', 'metadata': {'done_provenance': {'kind': 'merged'}}},
                id='done-merged',
            ),
            pytest.param({'status': 'cancelled', 'metadata': {}}, id='cancelled'),
        ],
    )
    async def test_it_is_dismissed_not_promoted(self, harness: Harness, row: dict) -> None:
        esc = _submit_aged_divergence(harness, 'T1', 120.0, filing_claimant_run_id=None)
        harness.scheduler.get_task = AsyncMock(return_value=row)

        assert await harness._reap_orphan_l0_escalations() == 0

        queue = _bound_queue(harness)
        refreshed = queue.get(esc.id)
        assert refreshed is not None
        assert (refreshed.status, refreshed.resolved_by) == (
            'dismissed', 'harness-orphan-reaper',
        )
        assert _reaper_l1s(queue) == []

    @pytest.mark.parametrize(
        'row',
        [
            pytest.param(
                {'status': 'done', 'metadata': {'done_provenance': {'kind': 'found_on_main'}}},
                id='done-found-on-main',
            ),
            pytest.param({'status': 'in-progress', 'metadata': {}}, id='in-progress'),
            pytest.param(None, id='no-row'),
        ],
    )
    async def test_it_is_still_promoted(self, harness: Harness, row: dict | None) -> None:
        esc = _submit_aged_divergence(harness, 'T1', 120.0, filing_claimant_run_id=None)
        harness.scheduler.get_task = AsyncMock(return_value=row)

        assert await harness._reap_orphan_l0_escalations() == 1

        queue = _bound_queue(harness)
        refreshed = queue.get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert [e.task_id for e in _reaper_l1s(queue)] == ['T1']


@pytest.mark.asyncio
class TestInfoSeverityL0IsUntouchedByThisArm:
    """THE AMENDMENT RESTRICTION, asserted explicitly rather than incidentally.

    An info L0 buckets NON_PINNING at link 1, so it is neither `dead_l0` nor
    `queue_handoff` and the `dead_l0`-only guard leaves it exactly where it is.
    Task 5223 replaced the info-L0 path behind that guard: once nothing is
    live, the info-L0 router routes the record instead of promoting it.
    """

    async def test_an_info_l0_is_still_deferred_while_any_workflow_is_live(
        self, harness: Harness,
    ) -> None:
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID, severity='info',
        )
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 0, (
            'an info L0 must NOT ride the new dead-filer promotion arm'
        )

    async def test_an_info_l0_is_routed_when_nothing_is_live(
        self, harness: Harness,
    ) -> None:
        esc = _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID, severity='info',
        )

        assert await harness._reap_orphan_l0_escalations() == 0

        curator = harness.scheduler.dispatch_tool
        assert isinstance(curator, FakeCurator)
        (submitted,) = curator.calls_named('submit_task')
        assert submitted['metadata']['escalation_id'] == esc.id
        assert _reaper_l1s(_bound_queue(harness)) == []


@pytest.mark.asyncio
class TestPromotedRecordStillCarriesTheReapersIdentity:
    """The promoted L1 is stamped by the REAPER, not by the dead filer."""

    async def test_the_promoted_l1_carries_the_reapers_filing_identity(
        self, harness: Harness,
    ) -> None:
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 1

        promoted = [
            e for e in _bound_queue(harness).get_pending() if e.level == 1
        ]
        assert len(promoted) == 1
        assert promoted[0].filing_claimant_run_id == harness._filing_claimant_run_id
        assert promoted[0].filing_claimant_run_id != _FILER_ID


@pytest.mark.asyncio
class TestUnreadableTaskRowUnderALiveSignal:
    """The `(live_row or {})` fallback, driven rather than read.

    `_task_row()` can legitimately return ``None`` — a `get_task` that finds no
    row — WHILE a liveness signal reads true, because the two come from
    different sources (`_escalation_events` / `is_actively_held` are in-process,
    the row is a Taskmaster read).  The fallback exists for exactly that, and it
    resolves the live identity to ``None``, which `classify_pins` cannot prove
    anything from — so the record stays a QUEUE_HANDOFF and is deferred.

    Asserted directly because the alternative reading of that branch —
    "unknown live identity means the filer must be gone" — would PROMOTE here,
    and nothing else in this file would notice.
    """

    async def test_a_none_task_row_defers_rather_than_promoting(
        self, harness: Harness,
    ) -> None:
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        getter = AsyncMock(return_value=None)
        harness.scheduler.get_task = getter  # type: ignore[method-assign]

        assert await harness._reap_orphan_l0_escalations() == 0, (
            'an unreadable task row proves nothing about the filer — the '
            'record must be deferred, not promoted'
        )
        getter.assert_awaited()

    async def test_the_record_stays_open_for_the_next_sweep(
        self, harness: Harness,
    ) -> None:
        """Deferred, not dropped: the next sweep re-checks it."""
        esc = _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness.scheduler.is_actively_held = MagicMock(return_value=True)
        harness.scheduler.get_task = AsyncMock(return_value=None)  # type: ignore[method-assign]

        await harness._reap_orphan_l0_escalations()

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'pending'


@pytest.mark.asyncio
class TestThePromotionIsVisibleToALiveRun:
    """The downstream consequence, pinned as a DECISION rather than left to emerge.

    `TaskWorkflow._check_escalations` reads
    `get_by_task(task_id, status='pending')` — TASK-scoped, not
    incarnation-scoped — so the record this arm dismisses is one a LIVE newer
    run can be sitting on, and the L1 that replaces it is one
    `_is_gating_escalation` deliberately does NOT gate (a plain blocking L1 is a
    prior-run steward hand-off; sinking the current run on it caused the
    run-2 false-blocked outcome, esc-2911-22).

    So promotion RELEASES a live run that was gated on a prior incarnation's
    blocker.  That is spec S6's intent — the prior incarnation's handoff was
    never the current run's to consume, and its visibility moves to a human via
    the L1 — but it is load-bearing enough that it must be asserted, not
    inferred.  Task 5222 owns narrowing `_is_gating_escalation` onto
    `escalation.pins.is_queue_handoff`; these assertions are what will tell it
    whether it changed this outcome.
    """

    @staticmethod
    def _gating(harness: Harness, tid: str) -> list[Escalation]:
        """Exactly what a live `TaskWorkflow` would compute for *tid*."""
        from orchestrator.workflow import _is_gating_escalation

        return [
            e for e in _bound_queue(harness).get_by_task(tid, status='pending')
            if _is_gating_escalation(e)
        ]

    async def test_a_live_run_gated_on_the_prior_l0_is_released_by_promotion(
        self, harness: Harness,
    ) -> None:
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert self._gating(harness, 'T1'), (
            "precondition: the prior incarnation's blocking L0 gates the "
            'live run (_is_gating_escalation disjunct 1)'
        )

        assert await harness._reap_orphan_l0_escalations() == 1

        assert not self._gating(harness, 'T1'), (
            'after promotion the live run sees only the plain blocking L1, '
            'which _is_gating_escalation deliberately does not gate — the '
            "run resumes and the record's visibility moves to a human"
        )
        pending = _bound_queue(harness).get_by_task('T1', status='pending')
        assert [e.level for e in pending] == [1]

    async def test_a_deferred_record_keeps_gating_the_live_run(
        self, harness: Harness,
    ) -> None:
        """The other half: no promotion, no release.

        The filer is still live, so the handoff is genuinely the current run's
        to consume and must keep gating it.
        """
        _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        _make_live(harness, 'T1', claimant_run_id=_FILER_ID)

        assert await harness._reap_orphan_l0_escalations() == 0
        assert self._gating(harness, 'T1')


@pytest.mark.asyncio
class TestThePromotedRecordSaysWhichArmPromotedIt:
    """A promoted L1 may only claim what the arm that promoted it established.

    The dead-filer arm promotes precisely when a workflow IS live, so the
    original "no active workflow" wording would be false there — and it is the
    dismissal note a live agent is handed on resume (see
    `TestThePromotionIsVisibleToALiveRun`), not merely operator-facing prose.
    """

    @staticmethod
    def _promoted(harness: Harness) -> Escalation:
        promoted = [e for e in _bound_queue(harness).get_pending() if e.level == 1]
        assert len(promoted) == 1
        return promoted[0]

    async def test_the_dead_filer_arm_names_both_incarnations(
        self, harness: Harness,
    ) -> None:
        esc = _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )
        harness._escalation_events['T1'] = MagicMock()
        _make_live(harness, 'T1', claimant_run_id=_LIVE_ID)

        assert await harness._reap_orphan_l0_escalations() == 1

        summary = self._promoted(harness).summary
        assert 'no active workflow' not in summary, (
            'a workflow IS live on this arm — only the FILER is gone'
        )
        assert _FILER_ID in summary
        assert _LIVE_ID in summary

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.resolution is not None
        assert 'Auto-promoted to level 1' in refreshed.resolution
        assert 'no active workflow' not in refreshed.resolution
        assert _FILER_ID in refreshed.resolution
        assert _LIVE_ID in refreshed.resolution

    async def test_the_nothing_live_arm_keeps_its_original_wording(
        self, harness: Harness,
    ) -> None:
        """UNCHANGED for every pre-3541 promotion: nothing was running."""
        esc = _submit_aged_blocking(
            harness, 'T1', 120.0,
            filing_claimant_run_id=_FILER_ID,
        )

        assert await harness._reap_orphan_l0_escalations() == 1

        assert 'no active workflow' in self._promoted(harness).summary
        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.resolution is not None
        assert 'no active workflow' in refreshed.resolution


_EVAL_WORKTREE = '/home/leo/src/dark-factory-eval-worktrees/df_task_2339/run-ac3ab562'


def _reaper_l1s(queue: EscalationQueue) -> list[Escalation]:
    return [
        e for e in (queue.get(p.stem) for p in queue.queue_dir.glob('esc-*.json'))
        if e is not None and e.level == 1 and e.agent_role == 'harness-orphan-reaper'
    ]


@pytest.mark.asyncio
class TestTheReaperPromotesTheWholeFinding:
    """The reaper's L1 carries the filer's whole finding, behind the reaper's
    summary wrap and ahead of its durable-branch note."""

    @staticmethod
    def _submit_whole_finding(harness: Harness) -> Escalation:
        queue = _bound_queue(harness)
        esc = Escalation(
            id=queue.make_id('T7385'),
            task_id='T7385',
            agent_role='implementer',
            severity='blocking',
            category='design_concern',
            summary='Plan drift detected',
            detail='Line one.\nLine two.',
            suggested_action='investigate',
            timestamp=_ago(300.0),
            worktree='/home/leo/src/dark-factory/.worktrees/T7385',
            level=0,
            evidence=[{
                'observation': 'plan names a file the diff never touches',
                'measured_at': 'HEAD=9856ed15dc',
                'ref': 'task/T7385',
            }],
            options=['A: keep', 'B: revert'],
            root_cause='r',
            project_id='dark_factory',
        )
        queue.submit(esc)
        return esc

    async def test_the_l1_carries_the_finding(self, harness: Harness) -> None:
        l0 = self._submit_whole_finding(harness)

        assert await harness._reap_orphan_l0_escalations() == 1

        (l1,) = _reaper_l1s(_bound_queue(harness))
        assert re.fullmatch(
            r'Orphan L0 \(\d+s old, no active workflow\): ' + re.escape(l0.summary),
            l1.summary,
        )
        assert l1.detail.startswith(l0.detail)
        assert (
            f'[promoted from {l0.id}: orphan L0 for task_id=T7385 (no active workflow)]'
            in l1.detail
        )
        assert l1.detail.endswith(
            '\n\n[note] originating worktree may be reaped; branch=task/T7385',
        )
        assert (
            l1.suggested_action, l1.evidence, l1.options, l1.root_cause,
            l1.project_id, l1.severity, l1.category,
        ) == (
            l0.suggested_action, l0.evidence, l0.options, l0.root_cause,
            l0.project_id, l0.severity, l0.category,
        )
        assert l1.worktree is None
        assert l1.agent_role == 'harness-orphan-reaper'
        assert l1.filing_claimant_run_id == harness._filing_claimant_run_id

    async def test_the_l0_is_dismissed_naming_the_l1(self, harness: Harness) -> None:
        l0 = self._submit_whole_finding(harness)

        await harness._reap_orphan_l0_escalations()

        (l1,) = _reaper_l1s(_bound_queue(harness))
        stored = _bound_queue(harness).get(l0.id)
        assert stored is not None
        assert (stored.status, stored.resolved_by) == ('dismissed', 'harness-orphan-reaper')
        assert stored.resolution is not None
        assert stored.resolution.startswith('Auto-promoted to level 1')
        assert l1.id in stored.resolution
        assert 'no active workflow' in stored.resolution


@pytest.mark.asyncio
class TestEvalLaneOrphansAreDismissed:
    """An eval-lane L0 (``shared/src/shared/eval_lane.py``) is dismissed, never
    promoted, and costs no taskmaster or liveness read."""

    def _assert_dismissed(self, harness: Harness, esc: Escalation, reason: str) -> None:
        queue = _bound_queue(harness)
        refreshed = queue.get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert refreshed.resolved_by == 'harness-orphan-reaper'
        assert refreshed.resolution_class == 'benign'
        assert reason in (refreshed.resolution or '')
        assert _reaper_l1s(queue) == []
        get_task = harness.scheduler.get_task
        assert isinstance(get_task, AsyncMock)
        get_task.assert_not_awaited()

    @pytest.mark.parametrize('task_id', ['df_task_2430_adv_plan', 'shadow_5383_01JCELL'])
    async def test_aged_fixture_id_l0_is_dismissed(self, harness: Harness, task_id: str) -> None:
        esc = _submit_aged(_bound_queue(harness), task_id, seconds_ago=120.0)

        assert await harness._reap_orphan_l0_escalations() == 0

        self._assert_dismissed(harness, esc, f'fixture-task-id:{task_id}')

    async def test_numeric_id_from_eval_worktree_is_dismissed(self, harness: Harness) -> None:
        esc = _submit_aged(
            _bound_queue(harness), '2339', seconds_ago=120.0, worktree=_EVAL_WORKTREE,
        )

        assert await harness._reap_orphan_l0_escalations() == 0

        self._assert_dismissed(harness, esc, f'eval-worktree:{_EVAL_WORKTREE}')

    async def test_dismissed_ahead_of_the_liveness_arm(self, harness: Harness) -> None:
        """Production 2339 looks live; the eval-worktree record is still
        dismissed, not deferred on its unstamped filing identity."""
        esc = _submit_aged(
            _bound_queue(harness), '2339', seconds_ago=120.0, worktree=_EVAL_WORKTREE,
        )
        harness.scheduler.is_actively_held = MagicMock(return_value=True)

        assert await harness._reap_orphan_l0_escalations() == 0

        self._assert_dismissed(harness, esc, f'eval-worktree:{_EVAL_WORKTREE}')

    async def test_dismissal_wakes_no_production_workflow(self, harness: Harness) -> None:
        queue = _bound_queue(harness)
        queue.set_resolve_callback(harness._on_escalation_resolved)
        event = asyncio.Event()
        harness._escalation_events['2339'] = event
        esc = _submit_aged(queue, '2339', seconds_ago=120.0, worktree=_EVAL_WORKTREE)

        assert await harness._reap_orphan_l0_escalations() == 0

        self._assert_dismissed(harness, esc, f'eval-worktree:{_EVAL_WORKTREE}')
        assert not event.is_set()

    async def test_young_eval_lane_l0_is_left_pending(self, harness: Harness) -> None:
        esc = _submit_aged(_bound_queue(harness), 'df_task_2430_adv_plan', seconds_ago=10.0)

        assert await harness._reap_orphan_l0_escalations() == 0

        refreshed = _bound_queue(harness).get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'pending'

    @pytest.mark.parametrize(
        ('task_id', 'worktree'),
        [
            ('3096', '/home/leo/src/dark-factory/.worktrees/3096'),
            ('task-path-guard', None),
        ],
    )
    async def test_production_orphan_is_still_promoted(
        self, harness: Harness, task_id: str, worktree: str | None,
    ) -> None:
        queue = _bound_queue(harness)
        esc = _submit_aged(queue, task_id, seconds_ago=120.0, worktree=worktree)

        assert await harness._reap_orphan_l0_escalations() == 1

        assert [l1.task_id for l1 in _reaper_l1s(queue)] == [task_id]
        refreshed = queue.get(esc.id)
        assert refreshed is not None
        assert refreshed.status == 'dismissed'
        assert 'Auto-promoted to level 1' in (refreshed.resolution or '')
