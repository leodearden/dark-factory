"""Tests for task 2757: the generic merge-blocked fall-through in
``TaskWorkflow._submit_to_merge_queue`` must ALWAYS surface.

Root cause (Reify 5120 RCA RC-2): with an UNRELATED open L1, a new merge-verify
failure produced ``merge_finalized state=blocked`` followed by total silence —
no escalation (both ``has_open_l1`` gates suppressed by the unrelated L1), no
requeue (merge_phase), and no durable event.

Two obligations verified here:
  * Part A (step-5): an unconditional ``EventType.merge_blocked`` durable event
    is emitted BEFORE ``_mark_blocked`` (ungated by ``has_open_l1``), and the
    real merge review-category is threaded into ``_mark_blocked`` (not the
    default ``'task_failure'``).
  * Parts B (steps 7/9): the two ``has_open_l1`` gates become signature-aware so
    a NEW root cause is no longer suppressed by an unrelated open L1.

Harness mirrors ``test_workflow_skew_surfacing.py``'s ``_make_routing_workflow``
+ ``_fake_enqueue`` + ``patch(enqueue_merge_request)``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _merge_lane_fakes import drive_merge

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane.outcome_facts import ConflictEvidence, MergeBlockCategory
from orchestrator.merge_lane.worker import MergeOutcome
from orchestrator.scheduler import TaskAssignment
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

pytestmark = pytest.mark.medium

MAIN_SHA = 'deadbeef1234567890'


def _make_routing_config(tmp_path: Path) -> OrchestratorConfig:
    return OrchestratorConfig(
        project_root=tmp_path,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )


def _make_routing_workflow(
    config: OrchestratorConfig,
    worktree: Path,
    *,
    event_store: EventStore | None = None,
) -> TaskWorkflow:
    """Mirrors ``_make_routing_workflow`` in test_workflow_skew_surfacing.py — a
    full TaskWorkflow capable of driving ``_submit_to_merge_queue`` — with an
    optional real EventStore attached (the merge_blocked emit is guarded by
    ``if self.event_store``)."""
    assignment = TaskAssignment(
        task_id='42',
        task={
            'id': '42', 'title': 'X', 'description': '',
            'status': 'pending', 'metadata': {'files': ['lib']},
            'dependencies': [],
        },
        modules=['lib'],
    )
    git_ops = MagicMock(spec=GitOps)
    git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)
    # spec=GitOps hides the __init__-assigned ``config`` attr, so set it explicitly.
    git_ops.config = MagicMock(branch_prefix='task/', main_branch='main')
    git_ops.rebind_branch_to_head = AsyncMock(return_value=True)
    scheduler = MagicMock()
    scheduler.set_task_status = AsyncMock()
    workflow = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        event_store=event_store,
    )
    workflow.worktree = worktree
    artifacts = TaskArtifacts(worktree)
    artifacts.init('42', 'X', 'desc', base_commit='base-sha')
    workflow.artifacts = artifacts
    workflow.plan = {'task_id': '42', 'steps': []}
    return workflow


def _surface_blocked(
    tmp_path: Path, outcome: MergeOutcome,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Surface *outcome* through ``_submit_to_merge_queue``'s blocked path.

    Returns the ``merge_blocked`` rows the real EventStore recorded and the
    keyword arguments ``_mark_blocked`` was called with. A REAL queue carries
    the request, so the REAL enqueue path runs; nothing drains it, so
    ``drive_merge`` plays the merger and resolves the request with *outcome*.
    """
    config = _make_routing_config(tmp_path)
    worktree = tmp_path / 'task-wt'
    worktree.mkdir()
    store = EventStore(tmp_path / 'runs.db', run_id='run-mb')
    workflow = _make_routing_workflow(config, worktree, event_store=store)

    mark_blocked_mock = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    workflow._mark_blocked = mark_blocked_mock  # type: ignore[method-assign]
    workflow._write_merge_failure_review = MagicMock()
    queue: asyncio.Queue = asyncio.Queue()
    workflow.merge_queue = queue

    driven = asyncio.run(drive_merge(
        workflow._submit_to_merge_queue('task/42', pre_rebased=False, merge_phase=True),
        queue,
        outcome,
    ))

    assert driven.result == WorkflowOutcome.BLOCKED
    mark_blocked_mock.assert_called_once()
    return store.fetch_events_by_type(EventType.merge_blocked), mark_blocked_mock.call_args[1]


class TestGenericMergeBlockedSurfacing:
    """The generic (non-short-circuit) blocked fall-through in
    ``_submit_to_merge_queue`` must emit exactly one ``EventType.merge_blocked``
    row (carrying reason/category/failure_category) BEFORE ``_mark_blocked``, and
    must thread the computed review-category into ``_mark_blocked`` (not the
    default ``'task_failure'``)."""

    def test_generic_blocked_emits_merge_blocked_and_threads_category(
        self, tmp_path: Path,
    ) -> None:
        # Default INDETERMINATE disposition + a reason not matching any earlier
        # short-circuit prefix -> generic fall-through.
        generic_outcome = MergeOutcome(
            'blocked',
            reason='Post-merge verification failed: pytest failed',
            failure_category='test_failure',
            block_category=MergeBlockCategory.POST_MERGE_VERIFY,
        )

        rows, call_kwargs = _surface_blocked(tmp_path, generic_outcome)

        # (a) exactly one merge_blocked row, carrying reason/category/failure_category.
        assert len(rows) == 1, f'expected exactly one merge_blocked row; got {rows}'
        assert rows[0]['task_id'] == '42'
        data = rows[0]['data']
        assert data['reason'] == 'Post-merge verification failed: pytest failed'
        assert data['category'] == 'post_merge_verify'
        assert data['failure_category'] == 'test_failure'

        # (b) _mark_blocked threaded the REAL category (not the default
        # 'task_failure') and forwarded merge_phase=True.
        assert call_kwargs.get('category') == 'post_merge_verify', (
            f'Expected category=post_merge_verify threaded into _mark_blocked; '
            f'got {call_kwargs}'
        )
        assert call_kwargs.get('merge_phase') is True, (
            f'Expected merge_phase=True forwarded; got {call_kwargs}'
        )


#: Copied verbatim from the runs.db merge_blocked row for task 5861 at
#: 2026-10-30T01:49:25Z, which the reason-substring inference filed as
#: merge_ff_failed because 'Suffix' contains 'ff'.
_RECORDED_BOUNCE_REASON = (
    "Suffix item needs rebase onto frozen-prefix tip: branch '5861' has a real "
    "rebase conflict onto frozen tip '1c7d61e180b95ee59af3ce08462f75e1292e6c80' "
    "(bounce escalation #3 of tracker 775d1d1b)"
)

_FORMER_TRIGGER_REASON = 'Merge stood off: the diff no longer applies, main advanced past the Suffix head'


class TestBlockedCategoryIsTyped:
    """The workflow files a generic blocked outcome under the category its
    producer stated, never one inferred from the reason prose (task 7302), and
    records any conflict evidence the outcome carries in the merge_blocked row."""

    @pytest.mark.parametrize(
        ('outcome', 'expected_data'),
        [
            pytest.param(
                MergeOutcome(
                    'blocked',
                    reason=_RECORDED_BOUNCE_REASON,
                    block_category=MergeBlockCategory.MERGE_NEEDS_REBASE,
                    conflict_evidence=ConflictEvidence(
                        conflicted_paths=('orchestrator/src/orchestrator/workflow.py',),
                        counterpart_task_ids=('7202',),
                    ),
                ),
                {
                    'reason': _RECORDED_BOUNCE_REASON,
                    'category': 'merge_needs_rebase',
                    'failure_category': '',
                    'cause_hint': '',
                    'conflicted_paths': ['orchestrator/src/orchestrator/workflow.py'],
                    'conflicted_paths_total': 1,
                    'counterpart_task_ids': ['7202'],
                },
                id='recorded-bounce-replay',
            ),
            pytest.param(
                MergeOutcome('blocked', reason=_FORMER_TRIGGER_REASON),
                {
                    'reason': _FORMER_TRIGGER_REASON,
                    'category': 'merge_error',
                    'failure_category': '',
                    'cause_hint': '',
                },
                id='unstamped-reason-with-former-triggers',
            ),
            pytest.param(
                MergeOutcome(
                    'blocked',
                    reason='Train union gate refused the tip',
                    block_category=MergeBlockCategory.POST_MERGE_VERIFY,
                ),
                {
                    'reason': 'Train union gate refused the tip',
                    'category': 'post_merge_verify',
                    'failure_category': '',
                    'cause_hint': '',
                },
                id='category-from-the-field-not-the-prose',
            ),
        ],
    )
    def test_merge_blocked_row_and_mark_blocked_carry_the_stated_category(
        self, tmp_path: Path, outcome: MergeOutcome, expected_data: dict[str, Any],
    ) -> None:
        rows, call_kwargs = _surface_blocked(tmp_path, outcome)

        assert [row['data'] for row in rows] == [expected_data]
        assert call_kwargs['category'] == expected_data['category']


class TestEnsureL1EscalationSignatureAware:
    """The terminal L1 gate in ``_ensure_l1_escalation_for_blocked`` (the
    unconditional fall-through from ``_mark_blocked``) must be signature-aware: a
    NEW root cause (different category) is no longer suppressed by an UNRELATED
    open L1, while a SAME-category open L1 still dedupes.

    Direct-drive pattern mirrors test_workflow_merge_thrash.py's
    ``test_ensure_l1_escalation_stamps_root_cause``.
    """

    def test_different_category_open_l1_does_not_suppress_new_l1(
        self, tmp_path: Path,
    ) -> None:
        config = _make_routing_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        store = EventStore(tmp_path / 'runs.db', run_id='run-l1')
        workflow = _make_routing_workflow(config, worktree, event_store=store)

        submitted_escs: list = []

        def _has_open_l1(task_id, *, category=None):
            # An UNRELATED L1 is open (a bare no-category query sees it), but
            # NONE of the 'merge_error' signature -> a new root cause must file.
            # The bare-query True is what the OLD gate reads (RED: it suppresses).
            if category is None:
                return True
            return category != 'merge_error'

        mock_queue = MagicMock()
        mock_queue.has_open_l1 = MagicMock(side_effect=_has_open_l1)
        mock_queue.make_id = MagicMock(return_value='esc-test-1')
        mock_queue.submit = MagicMock(side_effect=submitted_escs.append)
        workflow.escalation_queue = mock_queue  # type: ignore[assignment]

        with patch.object(
            workflow, '_build_train_state', new=AsyncMock(return_value=None),
        ), patch.object(workflow, '_durable_ref_suffix', return_value=''):
            asyncio.run(
                workflow._ensure_l1_escalation_for_blocked(
                    'Post-merge verification failed: pytest failed',
                    'detail here',
                    category='merge_error',
                )
            )

        # A new L1 IS submitted with the real category (not suppressed).
        assert len(submitted_escs) == 1, (
            f'Expected 1 submitted escalation (a different-category open L1 must '
            f'NOT suppress a new root cause); got {submitted_escs}'
        )
        assert submitted_escs[0].category == 'merge_error'
        assert submitted_escs[0].level == 1

        # The gate queried has_open_l1 WITH the category kwarg (signature-aware).
        assert any(
            call.kwargs.get('category') == 'merge_error'
            for call in mock_queue.has_open_l1.call_args_list
        ), (
            f'has_open_l1 never queried with category=merge_error; '
            f'calls={mock_queue.has_open_l1.call_args_list}'
        )

        # An escalation_created(level=1) event fired for the new L1.
        rows = store.fetch_events_by_type(EventType.escalation_created)
        assert len(rows) == 1, f'expected one escalation_created row; got {rows}'
        assert rows[0]['data']['level'] == 1
        assert rows[0]['data']['category'] == 'merge_error'

    def test_same_category_open_l1_still_dedupes(self, tmp_path: Path) -> None:
        config = _make_routing_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        workflow = _make_routing_workflow(config, worktree)

        submitted_escs: list = []
        mock_queue = MagicMock()
        # A SAME-signature L1 is open -> True for the category query.
        mock_queue.has_open_l1 = MagicMock(return_value=True)
        mock_queue.make_id = MagicMock(return_value='esc-test-2')
        mock_queue.submit = MagicMock(side_effect=submitted_escs.append)
        workflow.escalation_queue = mock_queue  # type: ignore[assignment]

        with patch.object(
            workflow, '_build_train_state', new=AsyncMock(return_value=None),
        ), patch.object(workflow, '_durable_ref_suffix', return_value=''):
            asyncio.run(
                workflow._ensure_l1_escalation_for_blocked(
                    'Post-merge verification failed: pytest failed',
                    'detail here',
                    category='merge_error',
                )
            )

        # A same-signature open L1 still dedupes -> no submit.
        assert submitted_escs == [], (
            f'A same-category open L1 must dedupe (no new submit); got {submitted_escs}'
        )
        # And the gate queried WITH the category kwarg (RED on the old bare call).
        assert mock_queue.has_open_l1.call_args is not None
        assert mock_queue.has_open_l1.call_args.kwargs.get('category') == 'merge_error', (
            f'Expected has_open_l1 queried with category=merge_error; '
            f'got {mock_queue.has_open_l1.call_args}'
        )


class TestPreStewardL0GateSignatureAware:
    """The pre-steward L0 gate in ``_mark_blocked`` must be signature-aware: a
    DIFFERENT-signature open L1 no longer suppresses the steward-facing L0.

    Drives ``_mark_blocked`` directly with the terminal fall-through L1 stubbed
    out (``_ensure_l1_escalation_for_blocked`` -> AsyncMock) and no steward, so
    ``has_open_l1`` is exercised exactly once — at the L0 gate under test.
    """

    def test_different_category_open_l1_does_not_suppress_l0(
        self, tmp_path: Path,
    ) -> None:
        config = _make_routing_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        workflow = _make_routing_workflow(config, worktree)

        submitted_escs: list = []

        def _has_open_l1(task_id, *, category=None):
            # An UNRELATED L1 is open (bare query True — what the OLD gate reads),
            # but NOT of the 'merge_error' signature -> the steward-facing L0 must
            # still be filed.
            if category is None:
                return True
            return category != 'merge_error'

        mock_queue = MagicMock()
        mock_queue.has_open_l1 = MagicMock(side_effect=_has_open_l1)
        mock_queue.make_id = MagicMock(return_value='esc-l0-1')
        mock_queue.submit = MagicMock(side_effect=submitted_escs.append)
        mock_queue.get_by_task = MagicMock(return_value=[])
        workflow.escalation_queue = mock_queue  # type: ignore[assignment]

        # Isolate the L0 gate: no steward, and stub the terminal fall-through L1.
        with patch.object(
            workflow, '_ensure_steward_started', new=AsyncMock(return_value=None),
        ), patch.object(
            workflow, '_ensure_l1_escalation_for_blocked',
            new=AsyncMock(return_value=None),
        ):
            workflow._steward = None
            outcome = asyncio.run(
                workflow._mark_blocked(
                    reason='verification failed: X',
                    merge_phase=True,
                    escalate_to_human=False,
                    category='merge_error',
                )
            )

        assert outcome == WorkflowOutcome.BLOCKED

        # (a) has_open_l1 was queried WITH the category kwarg at the L0 gate.
        assert any(
            call.kwargs.get('category') == 'merge_error'
            for call in mock_queue.has_open_l1.call_args_list
        ), (
            f'L0 gate never queried has_open_l1 with category=merge_error; '
            f'calls={mock_queue.has_open_l1.call_args_list}'
        )

        # (b) a steward-facing L0 (level==0) was submitted with the real category —
        # a different-signature open L1 no longer suppresses it.
        l0s = [e for e in submitted_escs if e.level == 0]
        assert len(l0s) == 1, (
            f'Expected exactly one L0 escalation submitted (a different-category '
            f'open L1 must not suppress the steward-facing L0); got {submitted_escs}'
        )
        assert l0s[0].category == 'merge_error'


_SCREEN_REASON = (
    'Merge screen found 1 failing check on the merged tree: inline_suppressions: '
    'scripts/x.py:3 adds a suppression with no debt or ratified owner'
)


def _screen_bounce() -> MergeOutcome:
    return MergeOutcome(
        'blocked',
        reason=_SCREEN_REASON,
        failure_category='merge_screen',
        failure_cause_hint='inline_suppressions',
        block_category=MergeBlockCategory.MERGE_SCREEN,
    )


def _l0_capturing_queue(submitted: list) -> MagicMock:
    queue = MagicMock()
    queue.has_open_l1 = MagicMock(return_value=False)
    queue.make_id = MagicMock(return_value='esc-screen-1')
    queue.submit = MagicMock(side_effect=submitted.append)
    queue.get_by_task = MagicMock(return_value=[])
    return queue


class TestMergeScreenBounceSurfacing:
    """A merge screen bounce (task 7919) files under ``merge_screen`` everywhere
    the generic blocked path files a category, and thrashes like a verify failure."""

    def test_the_review_l0_and_event_carry_the_merge_screen_category(self, tmp_path: Path) -> None:
        config = _make_routing_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        store = EventStore(tmp_path / 'runs.db', run_id='run-screen')
        workflow = _make_routing_workflow(config, worktree, event_store=store)
        submitted: list = []
        merge_queue: asyncio.Queue = asyncio.Queue()
        workflow.merge_queue = merge_queue
        bounce = _screen_bounce()

        with patch.object(
            workflow, 'escalation_queue', new=_l0_capturing_queue(submitted),
        ), patch.object(
            workflow, '_ensure_steward_started', new=AsyncMock(return_value=None),
        ), patch.object(
            workflow, '_ensure_l1_escalation_for_blocked', new=AsyncMock(return_value=None),
        ), patch.object(workflow, '_steward', new=None):
            driven = asyncio.run(drive_merge(
                workflow._submit_to_merge_queue('task/42', pre_rebased=False, merge_phase=True),
                merge_queue,
                bounce,
            ))

        assert driven.result == WorkflowOutcome.BLOCKED
        assert workflow.artifacts is not None
        review = json.loads(workflow.artifacts.artifact_path('reviews/merge.json').read_text())
        assert [issue['category'] for issue in review['issues']] == ['merge_screen']
        l0s = [esc for esc in submitted if esc.level == 0]
        assert [esc.category for esc in l0s] == ['merge_screen']
        assert 'scripts/x.py:3' in l0s[0].summary
        assert 'scripts/x.py:3' in l0s[0].detail
        (row,) = store.fetch_events_by_type(EventType.merge_blocked)
        assert row['data']['category'] == 'merge_screen'
        assert row['data']['failure_category'] == 'merge_screen'
        assert row['data']['cause_hint'] == 'inline_suppressions'

    def test_two_identical_screen_bounces_escalate_to_a_human(self, tmp_path: Path) -> None:
        config = _make_routing_config(tmp_path)
        assert config.max_consecutive_merge_thrash == 2
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        workflow = _make_routing_workflow(config, worktree)
        workflow.scheduler.update_task = AsyncMock(return_value=True)
        mark_blocked = AsyncMock(side_effect=[
            WorkflowOutcome.REQUEUED, WorkflowOutcome.REQUEUED, WorkflowOutcome.BLOCKED,
        ])
        merge_queue: asyncio.Queue = asyncio.Queue()
        workflow.merge_queue = merge_queue

        async def bounce_then_check_thrash() -> WorkflowOutcome | None:
            bounce = _screen_bounce()
            driven = await drive_merge(
                workflow._submit_to_merge_queue('task/42', pre_rebased=False, merge_phase=True),
                merge_queue,
                bounce,
            )
            assert driven.result == WorkflowOutcome.REQUEUED
            assert workflow._last_merge_block_reason == _SCREEN_REASON, (
                '_run_merge_phase runs the thrash guard only when the bounce set this gate'
            )
            ledger =(workflow.task.get('metadata') or {}).get('retry_ledger') or {}
            return await workflow._check_merge_outcome_thrash(
                ledger.get('last_merge_outcome_signature'), workflow._merge_outcome_signature(),
            )

        async def two_bounces() -> list[WorkflowOutcome | None]:
            return [await bounce_then_check_thrash() for _ in range(2)]

        with patch.object(workflow, '_mark_blocked', new=mark_blocked), patch.object(
            workflow, '_write_merge_failure_review', new=MagicMock(),
        ):
            first, second = asyncio.run(two_bounces())

        assert first is None
        assert second == WorkflowOutcome.BLOCKED
        assert mark_blocked.await_count == 3
        assert mark_blocked.await_args is not None
        assert mark_blocked.await_args.kwargs.get('escalate_to_human') is True
