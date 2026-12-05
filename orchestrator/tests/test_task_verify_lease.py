"""Tests for GitOps.task_verify_lease — the warm-lane consumer-hold (task 3027).

The warm-lane-gc corruption race (reify esc-5236-7 / esc-5275-10, 3+
reproductions): reify's ``warm-lane-gc.sh reclaim`` reseeds a warm lane whose
LIVE consumer is mid-nextest, deleting in-flight test binaries → exit-127
vanished-artifact failures. Nothing held ``<lane_dir>.lock`` for the DURATION
of a bare task-lane nextest run. ``task_verify_lease`` is the DF half: hold the
lane's flock across the task-lane verify so a concurrent reclaim's per-lane
``flock -n`` refuses/queues (reify task 5354 is the paired reify-side
acquire-time guard).

Deliberately DIFFERENT from :meth:`GitOps.merge_verify_lease` in two ways:
  - flock-ONLY: it does NOT write the global merge-verify holder-pgid
    rendezvous (that single global key would be stomped by many concurrent
    task-lane verifies and would spuriously gate reset_persistent_merge_worktree
    / _run_warm_lane_gc_reclaim).
  - fail-OPEN on flock contention (WARNING + proceed), never raising
    MergeVerifyLeaseContended — a task-lane verify must never be blocked or
    aborted by its own lane lease.

This module builds the CM up from the bottom:
  step-1/2 — the happy-path flock hold + release (flock-only)
  step-3/4 — fail-open on a contended flock
  step-5/6 — the two workflow.py task-lane verify sites hold the lease. Both
    structurally-independent sites get their OWN held-flock call-site spy: the
    implement-phase _run_scoped_verification_with_infra_retry
    (TestTaskLaneVerifyHoldsLease) and the merge-phase post-rebase re-verify in
    _run_merge_phase (TestMergePhaseReverifyHoldsLease), so unwrapping either
    one fails a test. Since task 6580 the merge-phase re-verify runs only with
    the ``pre_merge_reverify`` rollback switch on; by default the merge phase
    rebases and submits holding no lease.
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# Reused read-only (cross-module helper, mirroring the suite's convention, e.g.
# test_harness_task_runtime importing from test_task_runtime): the workflow spy
# factory that builds a TaskWorkflow with all collaborators mocked.
from test_workflow_verify_retry import _make_workflow

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.event_store import EventType
from orchestrator.git_ops import GitOps
from orchestrator.scheduler import TaskAssignment
from orchestrator.verify import VerifyResult
from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
    lane_lock_path,
    read_lock_holder_pgid,
    release_merge_verify_flock,
)

pytestmark = pytest.mark.medium


def _git_config(**overrides) -> GitConfig:
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        **overrides,
    )


def _git_ops(tmp_path: Path, **config_overrides) -> GitOps:
    """A pure-FS GitOps: these lease tests never shell out to git, so
    project_root need not be a real git repo (mirrors
    test_merge_verify_lease_guard.py::_git_ops)."""
    project_root = tmp_path / 'project'
    project_root.mkdir(exist_ok=True)
    return GitOps(_git_config(**config_overrides), project_root)


@pytest.mark.asyncio
class TestTaskVerifyLeaseHoldsLaneLock:
    """task_verify_lease holds <lane_dir>.lock for the block, flock-only
    (step-1/2)."""

    async def test_lane_flock_held_inside_released_after_and_flockonly(
        self, tmp_path: Path,
    ):
        """(a) FLOCK-PATH PIN: the lease holds lane_lock_path(lane_dir) for the
        duration of the block — a fresh non-blocking (0.0s) acquire on that same
        path from THIS process observes contention (separate open file
        description → None). (b) After the block exits the lock is FREE — the
        same acquire now returns a real fd. (c) FLOCK-ONLY: the merge-verify
        GLOBAL holder-pgid rendezvous (read_lock_holder_pgid(worktree_base)) is
        never written — None both inside and after the block (pins the
        single-purpose merge-verify holder-pgid design decision).
        """
        git_ops = _git_ops(tmp_path)
        lane_dir = git_ops.worktree_base / '3027'
        lock_path = lane_lock_path(lane_dir)

        # Sanity: nothing held before the block.
        assert read_lock_holder_pgid(git_ops.worktree_base) is None

        async with git_ops.task_verify_lease(lane_dir):
            # (a) The per-lane flock is HELD — a fresh bounded-wait-0.0 acquire
            # from this same process contends (returns None).
            contended = acquire_merge_verify_flock(lock_path, 0.0)
            assert contended is None, (
                'the lane flock must be HELD for the duration of the block'
            )
            # (c) flock-only: NO merge-verify holder-pgid may be written.
            assert read_lock_holder_pgid(git_ops.worktree_base) is None, (
                'task_verify_lease must NOT write the merge-verify holder-pgid'
            )

        # (b) After exit: the lock is released — a fresh acquire now succeeds.
        freed = acquire_merge_verify_flock(lock_path, 0.0)
        assert freed is not None and freed >= 0, (
            'the lane flock must be released when the block exits'
        )
        release_merge_verify_flock(freed)

        # (c) still no holder-pgid after exit.
        assert read_lock_holder_pgid(git_ops.worktree_base) is None


@pytest.mark.asyncio
class TestTaskVerifyLeaseFailsOpenOnContention:
    """A contended flock (bounded wait times out → acquire returns None) must
    FAIL OPEN: log a WARNING and still run the verify body, never raise
    (step-3/4).

    Contrast merge_verify_lease's fail-CLOSED MergeVerifyLeaseContended raise:
    a task-lane verify must never be blocked or aborted by its own lane lease,
    and proceeding-without-the-hold is exactly today's baseline (nothing held
    it), so fail-open is strictly non-regressive.
    """

    async def test_contended_flock_warns_and_enters_body_without_raising(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        git_ops = _git_ops(tmp_path)
        lane_dir = git_ops.worktree_base / '3027'
        lock_path = lane_lock_path(lane_dir)

        # Simulate acquire_merge_verify_flock's bounded-wait TIMEOUT (→ None):
        # the racing reseed held the lane lock past _TASK_VERIFY_LEASE_WAIT_SECS.
        monkeypatch.setattr(
            'orchestrator.git_ops.acquire_merge_verify_flock',
            lambda *a, **k: None,
        )

        entered = False
        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            async with git_ops.task_verify_lease(lane_dir):
                entered = True  # body MUST run — fail-open, not fail-closed

        assert entered, (
            'a contended lane flock must fail OPEN — the verify body must still '
            'run (never blocked/aborted by its own lane lease)'
        )
        # A WARNING naming the contended lane lock must have been logged; and no
        # fd-related TypeError may have propagated (release must not be called
        # on a None fd).
        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and str(lock_path) in r.getMessage()
        ]
        assert warnings, (
            f'expected a WARNING naming the contended lane lock {lock_path}; '
            f'got: {[r.getMessage() for r in caplog.records]}'
        )


def _passing_result() -> VerifyResult:
    return VerifyResult(
        passed=True,
        test_output='',
        lint_output='',
        type_output='',
        summary='ok',
        timed_out=False,
    )


def _build_task_workflow(tmp_path: Path, **config_overrides):
    """A TaskWorkflow on a REAL pure-FS GitOps + a real (non-git) worktree dir.

    project_root need not be a git repo: this path exercises only
    task_verify_lease's flock (pure-FS) and the PATCHED run_scoped_verification,
    never a real git operation. Reuses test_workflow_verify_retry._make_workflow
    so the TaskWorkflow's collaborators are wired identically to the primary
    verify-retry tests.
    """
    project_root = tmp_path / 'project'
    project_root.mkdir(exist_ok=True)
    config = OrchestratorConfig(
        project_root=project_root, git=_git_config(), **config_overrides,
    )
    git_ops = GitOps(config.git, config.project_root)
    worktree = git_ops.worktree_base / '42'
    worktree.mkdir(parents=True, exist_ok=True)
    assignment = TaskAssignment(
        task_id='42',
        task={
            'id': '42', 'title': 'X', 'description': '',
            'status': 'pending', 'metadata': {'files': ['lib']},
            'dependencies': [],
        },
        modules=['lib'],
    )
    workflow, _artifacts = _make_workflow(config, git_ops, assignment, worktree)
    return workflow


@pytest.mark.asyncio
class TestTaskLaneVerifyHoldsLease:
    """The implement-phase task-lane verify runs INSIDE task_verify_lease
    (step-5/6).

    A call-site spy: the patched run_scoped_verification, when invoked, tries a
    fresh non-blocking acquire of the task lane's flock. If the verify call is
    wrapped in the lease (step-6) that acquire CONTENDS (None); if not (RED) it
    succeeds, so the assertion fails.
    """

    async def test_infra_retry_verify_holds_task_lane_flock(self, tmp_path: Path):
        workflow = _build_task_workflow(tmp_path)
        assert workflow.worktree is not None  # narrow Path | None for the spy
        lock_path = lane_lock_path(workflow.worktree)

        def _assert_flock_held(*_args, **_kwargs) -> VerifyResult:
            # The task lane flock must be HELD for the duration of the verify
            # call — a fresh bounded-wait-0.0 acquire from this same process
            # must contend (separate open file description → None).
            fd = acquire_merge_verify_flock(lock_path, 0.0)
            try:
                assert fd is None, (
                    'the task lane flock must be HELD (task_verify_lease) while '
                    'run_scoped_verification runs — a fresh 0.0s acquire must '
                    'contend, but it succeeded (the verify call is not wrapped '
                    'in the lease)'
                )
            finally:
                if fd is not None:
                    release_merge_verify_flock(fd)
            return _passing_result()

        verify_mock = AsyncMock(side_effect=_assert_flock_held)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr('orchestrator.workflow.run_scoped_verification', verify_mock)
            result = await workflow._run_scoped_verification_with_infra_retry(
                verify_attempt=0,
            )

        assert result is not None and result.passed, (
            'the wrapped verify must return the passing VerifyResult (proving '
            'the in-mock held-flock assertion passed)'
        )
        assert verify_mock.await_count == 1


class _StopMergePhase(Exception):
    """Sentinel raised by the merge-phase spy the instant it has asserted the
    held flock, to unwind out of _run_merge_phase without driving the whole
    downstream merge-queue submit path."""


def _stub_merge_phase_preamble(mp: pytest.MonkeyPatch, workflow) -> None:
    """Mock the _run_merge_phase preamble so control reaches Phase 1 (the
    pre-merge rebase) without any real git / state-machine work. Only the REAL
    task_verify_lease flock and the patched seams matter here.
    (_check_escalations is already MagicMock->[] via _make_workflow.)"""
    mp.setattr(workflow, '_maybe_defer_as_train_member', AsyncMock(return_value=None))
    mp.setattr(workflow, '_enter_phase', MagicMock())
    mp.setattr(workflow, '_check_scope_invariant', AsyncMock(return_value=None))
    mp.setattr(workflow, '_recover_before_merge', AsyncMock(return_value=None))
    mp.setattr(workflow.git_ops, 'get_main_sha', AsyncMock(return_value='mainsha'))
    mp.setattr(workflow.git_ops, 'rebase_onto_main', AsyncMock(return_value=True))
    # git rev-parse HEAD in the preamble — return a stub head SHA.
    mp.setattr(
        'orchestrator.workflow._run', AsyncMock(return_value=(0, 'headsha\n', '')),
    )


@pytest.mark.asyncio
class TestMergePhaseReverifyHoldsLease:
    """The merge phase's Phase-1 rebase and its lane lease (task 6580).

    Default (``pre_merge_reverify`` False, Leo ruling 2026-10-09): the merge
    phase rebases and submits with NO task-role verify and NO lane lease — the
    merge gate verifies every landing (task 1724).

    Rollback arm (``pre_merge_reverify`` True): the post-rebase re-verify runs
    INSIDE task_verify_lease (step-6). That site is STRUCTURALLY INDEPENDENT of
    the implement-phase site covered by TestTaskLaneVerifyHoldsLease — a future
    edit could unwrap this one without failing that test — so it gets its OWN
    held-flock call-site spy (the exact warm-lane-gc race task 3027 targets).
    Each spy raises _StopMergePhase to unwind before the downstream merge path.
    """

    @pytest.mark.parametrize(
        ('case', 'expect_pre_rebased', 'expect_verifies'),
        [
            ('clean_rebase', True, 0),
            ('rebase_conflict', False, 0),
            ('main_moved', False, 0),
            ('rollback_red_verify', False, 1),
        ],
    )
    async def test_red_tip_reaches_merge_with_the_lane_free(
        self, tmp_path: Path, case: str, expect_pre_rebased: bool,
        expect_verifies: int,
    ):
        """A RED task-scope verdict at the rebased tip never stops the submit,
        and the lane flock is free when it happens: the merge gate verifies
        every landing (task 1724). pre_rebased is True only for a clean rebase
        onto an unmoved main. The default arm never asks the re-verify; the
        rollback arm asks once and records one post_rebase_verify_fail."""
        workflow = _build_task_workflow(
            tmp_path, pre_merge_reverify=(case == 'rollback_red_verify'),
        )
        assert workflow.worktree is not None  # narrow Path | None for the spy
        lock_path = lane_lock_path(workflow.worktree)
        event_store = MagicMock()
        verify_mock = AsyncMock(return_value=VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='red at the rebased tip', timed_out=False,
        ))
        submitted: dict = {}

        async def _submit_spy(branch_name, *, pre_rebased, merge_phase):
            fd = acquire_merge_verify_flock(lock_path, 0.0)
            try:
                assert fd is not None, (
                    'the task lane flock must be FREE when the merge phase '
                    'submits — any task_verify_lease has been released'
                )
            finally:
                if fd is not None:
                    release_merge_verify_flock(fd)
            submitted.update(branch=branch_name, pre_rebased=pre_rebased)
            raise _StopMergePhase()

        with pytest.MonkeyPatch.context() as mp:
            _stub_merge_phase_preamble(mp, workflow)
            mp.setattr(workflow, 'event_store', event_store)
            mp.setattr('orchestrator.workflow.run_scoped_verification', verify_mock)
            mp.setattr(workflow, '_submit_to_merge_queue', _submit_spy)
            if case == 'rebase_conflict':
                mp.setattr(
                    workflow.git_ops, 'rebase_onto_main', AsyncMock(return_value=False),
                )
            elif case == 'main_moved':
                shas = itertools.count()
                mp.setattr(
                    workflow.git_ops, 'get_main_sha',
                    AsyncMock(side_effect=lambda: f'main-{next(shas)}'),
                )
            with pytest.raises(_StopMergePhase):
                await workflow._run_merge_phase('task/42')

        assert verify_mock.await_count == expect_verifies
        assert submitted == {'branch': 'task/42', 'pre_rebased': expect_pre_rebased}
        waste_types = [
            c.kwargs['data']['waste_type']
            for c in event_store.emit.call_args_list
            if c.args and c.args[0] == EventType.waste_detected
        ]
        assert waste_types == ['post_rebase_verify_fail'] * expect_verifies

    async def test_pre_merge_reverify_holds_task_lane_flock(self, tmp_path: Path):
        workflow = _build_task_workflow(tmp_path, pre_merge_reverify=True)
        assert workflow.worktree is not None  # narrow Path | None for the spy
        lock_path = lane_lock_path(workflow.worktree)

        held_asserted = False

        def _assert_flock_held_then_bail(*_args, **_kwargs) -> VerifyResult:
            nonlocal held_asserted
            # The task lane flock must be HELD (task_verify_lease) for the
            # duration of the merge-phase re-verify — a fresh bounded-wait-0.0
            # acquire from this same process must contend (separate open file
            # description → None).
            fd = acquire_merge_verify_flock(lock_path, 0.0)
            try:
                assert fd is None, (
                    'the task lane flock must be HELD (task_verify_lease) while '
                    'the merge-phase post-rebase re-verify runs — a fresh 0.0s '
                    'acquire must contend, but it succeeded (this verify call is '
                    'not wrapped in the lease)'
                )
            finally:
                if fd is not None:
                    release_merge_verify_flock(fd)
            held_asserted = True
            # Unwind out of _run_merge_phase now: we only assert the hold across
            # THIS call, not the downstream merge submit.
            raise _StopMergePhase()

        verify_mock = AsyncMock(side_effect=_assert_flock_held_then_bail)

        with pytest.MonkeyPatch.context() as mp:
            _stub_merge_phase_preamble(mp, workflow)
            mp.setattr('orchestrator.workflow.run_scoped_verification', verify_mock)
            with pytest.raises(_StopMergePhase):
                await workflow._run_merge_phase('task/42')

        assert held_asserted, (
            'the merge-phase re-verify spy must have run and asserted the held '
            'flock — the re-verify call must be wrapped in task_verify_lease'
        )
        assert verify_mock.await_count == 1
