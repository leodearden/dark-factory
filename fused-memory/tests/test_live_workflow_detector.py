"""Tests for the per-task live-workflow detector (fused_memory.services.live_workflow_detector).

Step-1 covers the two git-derived signals (worktree_registered, recent_commit) in isolation.
Step-3 adds the orchestrator_live signal, OR-aggregation, and the convenience wrapper.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

# RED in step-1: module does not exist yet; import will fail until step-2.
from _fm_helpers import as_async_run_git as _as_async_run_git
from shared.scheduler_state import SchedulerStateSnapshot
from shared.task_claimant import DEFAULT_CLAIMANT_HEARTBEAT_TTL, carries_claimant
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

import fused_memory.services.live_workflow_detector as detector_module
from fused_memory.services.live_workflow_detector import (
    DEFAULT_MAX_WORKTREE_AGE_HOURS,
    ClaimantLabel,
    Corroboration,
    CorroborationInputs,
    WorkflowLiveness,
    _routing_decided_after_restart,
    claimant_label,
    corroboration_for_task,
    corroboration_verdict,
    detect_live_workflow,
    has_live_workflow_corroboration,
    is_corroboration_gated,
    is_pure_gate_metadata,
    is_unclaimed_awaiting_dependency,
    is_workflow_live_for_task,
    read_corroboration_inputs,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TASK_ID = '4321'
_BRANCH = f'task/{_TASK_ID}'


def _worktree_porcelain_with_branch(branch: str, path: str = '/tmp/fake') -> str:
    """Return minimal `git worktree list --porcelain` output that includes *branch*."""
    return (
        f'worktree {path}\n'
        f'HEAD abc1234\n'
        f'branch refs/heads/{branch}\n'
        '\n'
    )


def _worktree_porcelain_no_branch() -> str:
    """Return `git worktree list --porcelain` output with NO task branch."""
    return (
        'worktree /home/leo/src/dark-factory\n'
        'HEAD abc1234\n'
        'branch refs/heads/main\n'
        '\n'
    )


def _worktree_porcelain_prunable(branch: str, path: str = '/tmp/gone') -> str:
    """Return `git worktree list --porcelain` output for a REAPED worktree.

    Its directory was removed but git still carries a stale registration for
    *branch*, marked `prunable` — reify#5245's shape.
    """
    return (
        f'worktree {path}\n'
        f'HEAD abc1234\n'
        f'branch refs/heads/{branch}\n'
        'prunable gitdir file points to non-existent location\n'
        '\n'
    )


def _git_side_effect(
    *,
    worktree_stdout: str,
    log_rc: int = 0,
    log_stdout: str = '',
    log_raises: bool = False,
    revlist_stdout: str = '3',
    revlist_rc: int = 0,
    revlist_raises: bool = False,
):
    """Build a three-way `subprocess.run` side_effect: porcelain / rev-list / git log.

    Shared by the `worktree_stale` test classes (TestWorktreeStaleSignal,
    TestWorktreeStaleBareBranchGuard, TestWorktreeStaleGate), which all drive
    the same three git legs independently and previously each carried a
    private ~30-line copy of this dispatch.

    Returns ``(side_effect, calls)`` where ``calls`` is a dict mutated in
    place with a ``'rev_list'`` counter incremented on every rev-list
    invocation — used by tests pinning the memoization/deferred-call
    invariants. Callers that don't need the counter unpack it as ``_``.
    """
    calls = {'rev_list': 0}

    def side_effect(args, **kwargs):
        if '--porcelain' in args:
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=worktree_stdout, stderr='',
            )
        if 'rev-list' in args:
            calls['rev_list'] += 1
            if revlist_raises:
                raise subprocess.TimeoutExpired(cmd=args, timeout=10)
            return subprocess.CompletedProcess(
                args=args, returncode=revlist_rc, stdout=revlist_stdout, stderr='',
            )
        # git log call
        if log_raises:
            raise subprocess.TimeoutExpired(cmd=args, timeout=10)
        return subprocess.CompletedProcess(
            args=args, returncode=log_rc, stdout=log_stdout, stderr='',
        )

    return side_effect, calls


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _patch_orchestrator_live_default(monkeypatch):
    """Isolate git signals by making orchestrator always report not-live by default.

    Monkeypatches the name as imported *inside* the detector module so the
    OR-aggregation tests in step-3 can flip it independently per-test.
    """
    monkeypatch.setattr(detector_module, 'is_orchestrator_live_for', lambda _pr: False)


# ---------------------------------------------------------------------------
# Signal (a): worktree_registered
# ---------------------------------------------------------------------------

class TestWorktreeSignal:
    """detect_live_workflow.worktree_registered reflects git worktree list."""

    def _make_run(self, stdout: str, returncode: int = 0):
        """Build a mock subprocess.CompletedProcess for worktree list."""
        result = subprocess.CompletedProcess(
            args=['git', 'worktree', 'list', '--porcelain'],
            returncode=returncode,
            stdout=stdout,
            stderr='',
        )
        return result

    def _make_log_run(self, stdout: str = '', returncode: int = 1):
        """Build a mock subprocess.CompletedProcess for git log (branch absent by default)."""
        return subprocess.CompletedProcess(
            args=['git', 'log', '-1', '--format=%cI', _BRANCH],
            returncode=returncode,
            stdout=stdout,
            stderr='',
        )

    def _run_side_effect(self, worktree_stdout: str, log_stdout: str = '', log_rc: int = 1):
        """Return a side_effect callable for subprocess.run."""
        worktree_result = self._make_run(worktree_stdout)
        log_result = self._make_log_run(log_stdout, log_rc)

        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return worktree_result
            # git log call
            return log_result

        return side_effect

    @pytest.mark.asyncio
    async def test_worktree_registered_true_when_branch_present(self, tmp_path):
        """worktree_registered=True and is_live=True when branch task/<id> is listed."""
        side_effect = self._run_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert isinstance(result, WorkflowLiveness)
        assert result.worktree_registered is True
        assert result.is_live is True
        assert result.branch == _BRANCH

    @pytest.mark.asyncio
    async def test_worktree_registered_false_when_branch_absent(self, tmp_path):
        """worktree_registered=False when no task/<id> branch in worktree list."""
        side_effect = self._run_side_effect(
            _worktree_porcelain_no_branch()
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is False

    @pytest.mark.asyncio
    async def test_worktree_signal_false_on_subprocess_error(self, tmp_path):
        """subprocess.run raising does not propagate — worktree_registered=False (fail-safe)."""
        def raise_oserror(args, **kwargs):
            raise OSError('git not found')

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(raise_oserror)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is False
        assert result.recent_commit is False
        # is_live False because all three signals are suppressed
        assert result.is_live is False

    @pytest.mark.asyncio
    async def test_worktree_signal_false_on_non_zero_returncode(self, tmp_path):
        """A non-zero returncode from worktree list => worktree_registered=False (fail-safe)."""
        # Override: make worktree list return non-zero
        def failing_side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(args=args, returncode=1, stdout='', stderr='')
            return subprocess.CompletedProcess(args=args, returncode=1, stdout='', stderr='')

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(failing_side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is False


# ---------------------------------------------------------------------------
# Signal (b): recent_commit
# ---------------------------------------------------------------------------

class TestRecentCommitSignal:
    """detect_live_workflow.recent_commit reflects git log on task/<id>."""

    _NOW = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)

    def _run_side_effect(self, commit_ts_str: str | None, log_rc: int = 0):
        """Return subprocess.run side_effect with canned git log output."""
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                # No worktree registered
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr=''
                )
            # git log call
            stdout = commit_ts_str or ''
            return subprocess.CompletedProcess(
                args=args, returncode=log_rc, stdout=stdout, stderr=''
            )
        return side_effect

    @pytest.mark.asyncio
    async def test_recent_commit_true_when_commit_within_threshold(self, tmp_path):
        """recent_commit=True and is_live=True when tip commit is within max_commit_age_hours."""
        # Commit 1 hour ago — well within default threshold (6h)
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._run_side_effect(ts))):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, max_commit_age_hours=6.0
            )

        assert result.recent_commit is True
        assert result.is_live is True
        assert result.last_commit_at is not None

    @pytest.mark.asyncio
    async def test_recent_commit_false_when_commit_older_than_threshold(self, tmp_path):
        """recent_commit=False when tip commit is older than max_commit_age_hours."""
        # Commit 10 hours ago — outside the 6h threshold
        ts = (self._NOW - timedelta(hours=10)).isoformat()
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._run_side_effect(ts))):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, max_commit_age_hours=6.0
            )

        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_recent_commit_false_when_branch_missing(self, tmp_path):
        """recent_commit=False when git log returns non-zero (branch does not exist)."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._run_side_effect(None, log_rc=1))):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW
            )

        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_recent_commit_false_on_empty_log_output(self, tmp_path):
        """recent_commit=False when git log returns empty string."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._run_side_effect('', log_rc=0))):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW
            )

        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_recent_commit_false_on_parse_error(self, tmp_path):
        """recent_commit=False when git log returns an unparseable timestamp."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._run_side_effect('not-a-timestamp'))):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW
            )

        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_recent_commit_false_on_subprocess_exception(self, tmp_path):
        """recent_commit=False when subprocess raises during git log (fail-safe)."""
        call_count = [0]

        def side_effect(args, **kwargs):
            call_count[0] += 1
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr=''
                )
            # git log call
            raise subprocess.TimeoutExpired(cmd=args, timeout=10)

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW
            )

        assert result.recent_commit is False
        # No exception propagated


# ---------------------------------------------------------------------------
# Step-3: orchestrator_live signal and OR-aggregation
# ---------------------------------------------------------------------------


class TestOrchestratorLiveSignal:
    """detect_live_workflow.orchestrator_live is sourced from is_orchestrator_live_for."""

    def _all_git_signals_false(self) -> object:
        """subprocess.run side_effect that makes both git signals False."""
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )
        return side_effect

    @pytest.mark.asyncio
    async def test_orchestrator_live_true_when_is_orchestrator_live_for_returns_true(
        self, tmp_path, monkeypatch
    ):
        """orchestrator_live=True and is_live=True when is_orchestrator_live_for returns True.

        Both git signals are False so is_live being True demonstrates the orchestrator
        signal is the sole contributor.
        """
        # Override the default autouse=False patch (both git signals stay False via side_effect)
        monkeypatch.setattr(detector_module, 'is_orchestrator_live_for', lambda _pr: True)

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._all_git_signals_false())):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.orchestrator_live is True
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_orchestrator_live_false_when_is_orchestrator_live_for_returns_false(
        self, tmp_path
    ):
        """orchestrator_live=False (default autouse patch) and git signals False => is_live=False."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._all_git_signals_false())):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.orchestrator_live is False
        assert result.is_live is False

    @pytest.mark.asyncio
    async def test_is_orchestrator_live_for_is_called_with_project_root(
        self, tmp_path, monkeypatch
    ):
        """is_orchestrator_live_for must be called with project_root as its argument."""
        captured_roots: list[str | object] = []

        def capturing_detector(pr):
            captured_roots.append(pr)
            return False

        monkeypatch.setattr(detector_module, 'is_orchestrator_live_for', capturing_detector)

        project_root = str(tmp_path)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._all_git_signals_false())):
            await detect_live_workflow(_TASK_ID, project_root)

        assert len(captured_roots) == 1
        assert str(captured_roots[0]) == project_root


class TestAllSignalsFalse:
    """When all three signals are False, is_live is False — the genuine stranded case."""

    @pytest.mark.asyncio
    async def test_all_false_yields_not_live(self, tmp_path):
        """is_live=False with all three signals False — genuine stranded work must escalate."""
        def all_signals_false(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(all_signals_false)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.orchestrator_live is False
        assert result.is_live is False


class TestConvenienceWrapper:
    """is_workflow_live_for_task returns the same boolean as detect_live_workflow.is_live."""

    @pytest.mark.asyncio
    async def test_wrapper_returns_true_when_live(self, tmp_path, monkeypatch):
        """is_workflow_live_for_task returns True when is_live is True."""
        monkeypatch.setattr(detector_module, 'is_orchestrator_live_for', lambda _pr: True)

        def all_git_false(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(all_git_false)):
            live = await is_workflow_live_for_task(_TASK_ID, str(tmp_path))
            expected = (await detect_live_workflow(_TASK_ID, str(tmp_path))).is_live

        assert live is True
        assert live == expected

    @pytest.mark.asyncio
    async def test_wrapper_returns_false_when_not_live(self, tmp_path):
        """is_workflow_live_for_task returns False when all signals are False."""
        def all_git_false(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(all_git_false)):
            live = await is_workflow_live_for_task(_TASK_ID, str(tmp_path))

        assert live is False

    @pytest.mark.asyncio
    async def test_wrapper_accepts_same_kwargs_as_detect(self, tmp_path):
        """is_workflow_live_for_task forwards kwargs (e.g. now, max_commit_age_hours)."""
        now = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)
        # Recent commit (1h ago)
        ts = (now - timedelta(hours=1)).isoformat()

        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=ts, stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path), now=now, max_commit_age_hours=6.0
            )

        assert live is True


# ---------------------------------------------------------------------------
# Status-scoped orchestrator_live signal
# ---------------------------------------------------------------------------


class TestStatusScopedOrchestratorSignal:
    """detect_live_workflow(status=...) suppresses the project-wide orchestrator_live
    signal for statuses that are never actively dispatched (deferred/done/cancelled),
    while the per-task worktree_registered/recent_commit signals remain unaffected.
    """

    def _no_worktree_no_commit_side_effect(self):
        """subprocess.run side_effect driving both git signals False."""
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )
        return side_effect

    @pytest.mark.parametrize('status', ['deferred', 'done', 'cancelled'])
    @pytest.mark.asyncio
    async def test_ineligible_status_suppresses_orchestrator_signal(self, tmp_path, status):
        """Ineligible statuses force orchestrator_live False even when _orchestrator_live=True.

        Both git signals are False, so is_live=False proves the project-wide
        orchestrator lock is not being consulted at all for these statuses.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status=status, _orchestrator_live=True
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is False

    @pytest.mark.parametrize(
        'status', ['pending', 'in-progress', 'review', 'merge-deferred']
    )
    @pytest.mark.asyncio
    async def test_non_ineligible_status_preserves_orchestrator_signal(self, tmp_path, status):
        """Non-ineligible statuses leave the project-wide orchestrator_live signal intact.

        'blocked' is deliberately EXCLUDED from this parametrize list (unlike prior to
        task 2409): with no task_kind passed (defaults to None) and no git evidence,
        'blocked' now depends on rule 3 (see _orchestrator_signal_ineligible) rather
        than being unconditionally preserved. See
        TestBlockedNormalOrchestratorSuppression (bare case: suppressed) and
        TestBlockedDeterministicOrchestratorSuppression for 'blocked''s task_kind-aware
        coverage.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status=status, _orchestrator_live=True
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_status_none_preserves_orchestrator_signal_backward_compatible(self, tmp_path):
        """status=None (the default) is backward-compatible: signal is unaffected."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), _orchestrator_live=True
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_ineligible_status_does_not_suppress_worktree_signal(self, tmp_path):
        """A deferred task with a REGISTERED worktree is still live — per-task evidence wins."""
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_with_branch(_BRANCH), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout='', stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status='deferred', _orchestrator_live=True
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_is_workflow_live_for_task_forwards_status(self, tmp_path):
        """is_workflow_live_for_task forwards status through to detect_live_workflow."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path), status='deferred', _orchestrator_live=True
            )

        assert live is False


# ---------------------------------------------------------------------------
# Blocked-deterministic orchestrator_live suppression (task 2067)
# ---------------------------------------------------------------------------


class TestBlockedDeterministicOrchestratorSuppression:
    """detect_live_workflow(status='blocked', task_kind='deterministic') suppresses the
    project-wide orchestrator_live signal for deterministic tasks that are blocked.

    A deterministic task (task_kind == 'deterministic') never acquires a worktree/branch
    (it is routed to DeterministicRunner instead), so the bare project-wide orchestrator
    lock is not task-specific evidence for it while blocked. Normal blocked tasks
    (task_kind != 'deterministic', including task_kind=None) keep the signal ONLY when
    they carry genuine per-task evidence (a registered worktree or a recent commit) —
    since task 2409, the bare-orchestrator-only case is suppressed too. See
    TestBlockedNormalOrchestratorSuppression below for that case (task 2409 closes the
    repeated re-deferral loop this caused for tasks 2335/2196).
    """

    def _no_worktree_no_commit_side_effect(self):
        """subprocess.run side_effect driving both git signals False."""
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )
        return side_effect

    @pytest.mark.asyncio
    async def test_blocked_deterministic_suppresses_orchestrator_signal(self, tmp_path):
        """status='blocked' + task_kind='deterministic' forces orchestrator_live False.

        Both git signals are False, so is_live=False proves the project-wide
        orchestrator lock is not being consulted at all for this combination.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='deterministic', _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is False

    # test_blocked_non_deterministic_preserves_orchestrator_signal previously lived
    # here, asserting that a blocked normal/None-task_kind task with NO worktree and
    # NO recent commit still preserved the orchestrator_live signal. Task 2409
    # reverses that premise for the bare-evidence case (it caused a repeated
    # re-deferral loop for tasks 2335/2196) — see
    # TestBlockedNormalOrchestratorSuppression below, which folds in both the
    # inverted bare-suppression case and the with-worktree/with-recent-commit
    # preservation cases.

    @pytest.mark.asyncio
    async def test_blocked_deterministic_does_not_suppress_worktree_signal(self, tmp_path):
        """A blocked deterministic task with a REGISTERED worktree is still live —
        per-task evidence wins even though the bare orchestrator signal is suppressed.
        """
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_with_branch(_BRANCH), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout='', stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='deterministic', _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_non_blocked_status_preserves_orchestrator_signal_even_when_deterministic(
        self, tmp_path, status
    ):
        """Only the blocked+deterministic combination triggers the new rule.

        Other live statuses (pending/in-progress/review/merge-deferred) with a
        deterministic task_kind leave the project-wide orchestrator_live signal intact.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status=status, task_kind='deterministic', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_is_workflow_live_for_task_forwards_task_kind(self, tmp_path):
        """is_workflow_live_for_task forwards task_kind through to detect_live_workflow."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='deterministic', _orchestrator_live=True,
            )

        assert live is False


# ---------------------------------------------------------------------------
# Blocked-normal bare-orchestrator suppression (task 2409)
# ---------------------------------------------------------------------------


class TestBlockedNormalOrchestratorSuppression:
    """detect_live_workflow(status='blocked', task_kind in (None, 'normal')) suppresses
    the project-wide orchestrator_live signal when the task carries NO per-task
    evidence (no registered worktree, no recent commit) — the bare-orchestrator false
    positive that caused tasks 2335/2196 to loop through repeated re-deferral: a
    blocked, normal-kind task with satisfied deps and no genuine live pipeline showed
    only 'orchestrator' in Live-Workflow Signals and was treated as owned/live.

    When genuine per-task evidence DOES exist (a registered worktree or a recent
    commit on the task's branch), the project-wide orchestrator lock remains real
    corroborating evidence and is preserved — a normal blocked task may legitimately
    be mid-pipeline and auto-unblock (task 2031's concern). Non-blocked statuses
    (pending/in-progress/review/merge-deferred) are entirely unaffected by this rule,
    regardless of task_kind or git signals — the status guard from task 2031
    preserves dispatch-raceable and in-pipeline tasks.
    """

    def _no_worktree_no_commit_side_effect(self):
        """subprocess.run side_effect driving both git signals False."""
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )
        return side_effect

    @pytest.mark.parametrize('task_kind', ['normal', None])
    @pytest.mark.asyncio
    async def test_blocked_normal_bare_orchestrator_signal_suppressed(self, tmp_path, task_kind):
        """status='blocked' + task_kind in ('normal', None) + no worktree/commit forces
        orchestrator_live False — the bare-orchestrator false positive (tasks 2335/2196).

        Both git signals are False, so is_live=False proves the project-wide
        orchestrator lock is not being consulted at all for this combination. This
        inverts the pre-2409 expectation (see the note left in
        TestBlockedDeterministicOrchestratorSuppression where the old
        test_blocked_non_deterministic_preserves_orchestrator_signal used to live).
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind=task_kind, _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is False

    @pytest.mark.asyncio
    async def test_blocked_normal_with_registered_worktree_preserves_signal(self, tmp_path):
        """status='blocked' + task_kind='normal' + a REGISTERED worktree keeps
        orchestrator_live True — genuine per-task evidence means the bare-evidence
        guard does not apply, and the project-wide lock is still reported honestly
        for the renderer's per-signal display.
        """
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_with_branch(_BRANCH), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout='', stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='normal', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_blocked_normal_with_recent_commit_preserves_signal(self, tmp_path):
        """status='blocked' + task_kind='normal' + a recent commit on task/<id> keeps
        orchestrator_live True — genuine per-task evidence means the bare-evidence
        guard does not apply.
        """
        now = datetime(2026, 1, 1, tzinfo=UTC)
        recent_ts = (now - timedelta(hours=1)).isoformat()

        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=recent_ts, stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='normal', _orchestrator_live=True,
                now=now,
            )

        assert result.orchestrator_live is True
        assert result.recent_commit is True
        assert result.is_live is True

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_non_blocked_status_preserves_orchestrator_signal_for_normal_task(
        self, tmp_path, status
    ):
        """Only the blocked+normal(-or-None) combination triggers rule 3. Other live
        statuses (pending/in-progress/review/merge-deferred) with a normal task_kind
        leave the project-wide orchestrator_live signal intact — the status guard
        preserves dispatch-raceable / in-pipeline tasks regardless of task_kind.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status=status, task_kind='normal', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_is_workflow_live_for_task_suppresses_for_blocked_normal(self, tmp_path):
        """is_workflow_live_for_task returns False for a blocked normal task with no
        git signals and only the bare project-wide orchestrator lock as evidence.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path),
                status='blocked', task_kind='normal', _orchestrator_live=True,
            )

        assert live is False


# ---------------------------------------------------------------------------
# Pure-gate metadata classifier (task 3751)
# ---------------------------------------------------------------------------


class TestIsPureGateMetadata:
    """is_pure_gate_metadata identifies the DeterministicRunner PURE-GATE shape.

    A pure gate is `always_escalates` truthy AND `before_done` absent/falsy — the
    same two metadata fields DeterministicRunner itself branches on. Its whole
    execution is "file one born-at-L2 escalation, stamp metadata.gate_escalated_at,
    set status blocked": no script, no systemd, no git_ops. A truthy `before_done`
    DISQUALIFIES the shape because that path runs a blocking deploy/predicate
    script while the task's status is still 'pending'.

    Fail-safe direction: only POSITIVE evidence of the shape returns True. Any
    non-Mapping input (None, a string, an int, a list) returns False, so an
    absent/unparseable metadata blob leaves the task live.
    """

    def test_always_escalates_alone_is_a_pure_gate(self):
        """`always_escalates` truthy with `before_done` absent entirely => True.

        This is dark_factory task 3845's exact metadata shape (verified by a
        direct get_task read): no `before_done` key at all.
        """
        assert is_pure_gate_metadata({'always_escalates': True}) is True

    def test_explicit_none_before_done_is_a_pure_gate(self):
        """An explicit `before_done: None` is equivalent to the key being absent."""
        assert is_pure_gate_metadata({'always_escalates': True, 'before_done': None}) is True

    def test_truthy_before_done_disqualifies(self):
        """A before_done deploy/predicate task is NOT a pure gate.

        `Harness._run_deterministic_slot` never flips the task to 'in-progress',
        so such a task stays 'pending' for the entire duration of a blocking
        script run — recon must not treat it as provably-idle.
        """
        metadata = {
            'always_escalates': True,
            'before_done': {'kind': 'predicate', 'script': 'x.sh'},
        }
        assert is_pure_gate_metadata(metadata) is False

    @pytest.mark.parametrize(
        'metadata',
        [
            {'always_escalates': False},
            {},
            {'task_kind': 'deterministic'},
        ],
        ids=['always_escalates_false', 'empty', 'task_kind_only'],
    )
    def test_missing_or_falsy_always_escalates_is_not_a_pure_gate(self, metadata):
        """Without truthy `always_escalates` there is no positive evidence of the shape."""
        assert is_pure_gate_metadata(metadata) is False

    @pytest.mark.parametrize(
        'metadata',
        [None, 'not-a-dict', 42, []],
        ids=['none', 'str', 'int', 'list'],
    )
    def test_non_mapping_input_is_not_a_pure_gate(self, metadata):
        """Fail-safe toward live: anything that is not a Mapping returns False."""
        assert is_pure_gate_metadata(metadata) is False

    def test_truthiness_not_identity(self):
        """A truthy-but-not-`True` value still qualifies.

        Task metadata round-trips through JSON, so the classifier must use
        truthiness rather than `is True`.
        """
        assert is_pure_gate_metadata({'always_escalates': 'true'}) is True


# ---------------------------------------------------------------------------
# Pending-deterministic pure-gate orchestrator_live suppression (task 3751)
# ---------------------------------------------------------------------------


class TestPendingDeterministicPureGateOrchestratorSuppression:
    """detect_live_workflow(status='pending', task_kind='deterministic', pure_gate=True)
    suppresses the project-wide orchestrator_live signal — rule 5, task 3751.

    A PURE GATE (`always_escalates` truthy, `before_done` absent) never acquires a
    worktree/branch and its whole DeterministicRunner run is "file escalation, stamp
    gate_escalated_at, set blocked" — no script, no systemd, no git_ops. So the bare
    project-wide orchestrator lock is not task-specific evidence for it while pending.

    This is the direct sibling of TestBlockedDeterministicOrchestratorSuppression
    (task 2067's blocked case) and is deliberately NARROWER than adding 'pending' to
    ORCH_LIVE_INELIGIBLE_STATUSES: a pending deterministic task WITH `before_done`
    may be mid-deploy inside DeterministicRunner (Harness._run_deterministic_slot
    never flips it to 'in-progress'), and it has no git evidence to reveal that.
    """

    def _no_worktree_no_commit_side_effect(self):
        """subprocess.run side_effect driving both git signals False."""
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout=_worktree_porcelain_no_branch(), stderr=''
            )
        return side_effect

    @pytest.mark.asyncio
    async def test_pending_deterministic_pure_gate_suppresses_orchestrator_signal(self, tmp_path):
        """THE REGRESSION — status='pending' + deterministic + pure_gate forces
        orchestrator_live False.

        This is dark_factory task 3845's exact shape (verified first-hand:
        `always_escalates=True` with no `before_done`), which stalled 3+ consecutive
        reconciliation cycles showing ONLY the bare `orchestrator` signal. Both git
        signals are False, so is_live=False proves the project-wide lock is not being
        consulted at all for this combination.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind='deterministic', pure_gate=True,
                _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is False

    @pytest.mark.asyncio
    async def test_pending_deterministic_without_pure_gate_preserves_signal(self, tmp_path):
        """NARROWING — pure_gate=False keeps the orchestrator signal for a pending
        deterministic task.

        Such a task carries a `before_done` deploy/predicate and may be mid-run inside
        DeterministicRunner with zero git evidence to reveal it; recon must not race it.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind='deterministic', pure_gate=False,
                _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.parametrize('task_kind', ['normal', None], ids=['normal', 'absent'])
    @pytest.mark.asyncio
    async def test_non_deterministic_task_kind_preserves_signal(self, tmp_path, task_kind):
        """task_kind guard — rule 5 requires task_kind == 'deterministic'.

        An ordinary pending task is dispatch-eligible, so the project-wide lock stays
        real evidence for it regardless of any pure_gate value.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind=task_kind, pure_gate=True,
                _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.parametrize('status', ['in-progress', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_non_pending_status_preserves_signal(self, tmp_path, status):
        """status guard — only 'pending' joins 'blocked' for the deterministic rules."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status=status, task_kind='deterministic', pure_gate=True,
                _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_pure_gate_omitted_is_inert(self, tmp_path):
        """DEFAULT INERTNESS — omitting pure_gate entirely preserves today's behavior.

        Byte-for-byte backward compatibility for every existing caller that does not
        pass the new kwarg.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind='deterministic', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_pure_gate_does_not_suppress_worktree_signal(self, tmp_path):
        """PER-TASK EVIDENCE WINS — a pending pure gate with a REGISTERED worktree is
        still live, even though the bare orchestrator signal is suppressed.

        Mirrors task 2067's test_blocked_deterministic_does_not_suppress_worktree_signal.
        This is also what satisfies the "never dispatched / no worktree ever created"
        framing without needing a separate branch-absence condition.
        """
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_with_branch(_BRANCH), stderr=''
                )
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout='', stderr=''
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind='deterministic', pure_gate=True,
                _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_is_workflow_live_for_task_forwards_pure_gate(self, tmp_path):
        """is_workflow_live_for_task forwards pure_gate through **kwargs."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(self._no_worktree_no_commit_side_effect())):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path),
                status='pending', task_kind='deterministic', pure_gate=True,
                _orchestrator_live=True,
            )

        assert live is False


# ---------------------------------------------------------------------------
# Unclaimed-awaiting-dependency classifier (task 8330)
# ---------------------------------------------------------------------------


def _awaiting_task(**overrides: object) -> dict:
    """reify task 8162's shape: pending, unclaimed, no heartbeat, one local dependency."""
    task: dict = {
        'id': '8162',
        'status': 'pending',
        'claimant_run_id': None,
        'heartbeat_at': None,
        'dependencies': [9739],
    }
    task.update(overrides)
    return task


# Claimant values covering None, blank strings, a non-str value and a real id;
# the detector must read them as shared.task_claimant.carries_claimant does.
_CLAIMANT_SHAPES = [None, '', '   ', '\t\n', 0, 'run-x/y/pid=1']


class TestIsUnclaimedAwaitingDependency:
    """is_unclaimed_awaiting_dependency: positive evidence that a task has no claimant,
    no heartbeat and at least one local dependency the scheduler cannot count satisfied.

    Fail-safe toward live: absent, unreadable or ambiguous input returns False.
    """

    def test_reify_8162_shape_is_awaiting(self):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {'9739': 'pending'}) is True

    @pytest.mark.parametrize(
        'dep_status', ['pending', 'in-progress', 'blocked', 'deferred', 'review', 'infra-hold'],
    )
    def test_every_non_terminal_non_merge_deferred_dep_status_is_unmet(self, dep_status):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {'9739': dep_status}) is True

    @pytest.mark.parametrize('dep_status', ['done', 'cancelled'])
    def test_terminal_dep_is_satisfied(self, dep_status):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {'9739': dep_status}) is False

    def test_all_deps_terminal_is_not_awaiting(self):
        task = _awaiting_task(dependencies=[9739, 9740])
        statuses = {'9739': 'done', '9740': 'cancelled'}
        assert is_unclaimed_awaiting_dependency(task, statuses) is False

    def test_one_unmet_dep_among_satisfied_ones_is_awaiting(self):
        task = _awaiting_task(dependencies=[9739, 9740])
        statuses = {'9739': 'done', '9740': 'pending'}
        assert is_unclaimed_awaiting_dependency(task, statuses) is True

    def test_merge_deferred_dep_is_not_evidence(self):
        """The scheduler's same-train allowance (dependency_verdict._local_verdict)
        may count a merge-deferred dep satisfied, so it proves nothing here."""
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {'9739': 'merge-deferred'}) is False

    def test_dep_absent_from_status_map_is_not_evidence(self):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {}) is False

    def test_unknown_sentinel_is_not_evidence(self):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), {'9739': 'unknown'}) is False

    def test_claimant_disqualifies(self):
        task = _awaiting_task(claimant_run_id='run-x/y/pid=1')
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is False

    def test_blank_claimant_counts_as_no_claimant(self):
        task = _awaiting_task(claimant_run_id='  ')
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is True

    def test_heartbeat_disqualifies_even_without_claimant(self):
        task = _awaiting_task(heartbeat_at='2026-11-04T10:00:00+00:00')
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is False

    @pytest.mark.parametrize(
        'task',
        [_awaiting_task(dependencies=[]), {k: v for k, v in _awaiting_task().items() if k != 'dependencies'}],
        ids=['empty', 'key_absent'],
    )
    def test_no_dependencies_is_not_awaiting(self, task):
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is False

    @pytest.mark.parametrize('task', [None, 'x'], ids=['none', 'str'])
    def test_non_mapping_task_is_not_awaiting(self, task):
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is False

    @pytest.mark.parametrize('statuses', [None, [('9739', 'pending')]], ids=['none', 'list'])
    def test_non_mapping_status_map_is_not_awaiting(self, statuses):
        assert is_unclaimed_awaiting_dependency(_awaiting_task(), statuses) is False

    def test_csv_string_dependencies_resolve(self):
        task = _awaiting_task(dependencies='9739, 9740')
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'done', '9740': 'pending'}) is True

    @pytest.mark.parametrize('dep_id', [9739, '9739'], ids=['int', 'str'])
    def test_int_and_str_dep_ids_match_the_string_key(self, dep_id):
        task = _awaiting_task(dependencies=[dep_id])
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) is True

    @pytest.mark.parametrize('claimant', _CLAIMANT_SHAPES)
    def test_no_claimant_reading_is_the_shared_one(self, claimant):
        task = _awaiting_task(claimant_run_id=claimant)
        assert is_unclaimed_awaiting_dependency(task, {'9739': 'pending'}) == (
            not carries_claimant({'claimant_run_id': claimant})
        )


# ---------------------------------------------------------------------------
# Pending-normal awaiting-dependency orchestrator_live suppression (task 8330)
# ---------------------------------------------------------------------------


class TestPendingAwaitingDependencyOrchestratorSuppression:
    """detect_live_workflow(status='pending', task_kind in (None, 'normal'),
    unclaimed_awaiting_dependency=True) drops the bare project-wide lock — rule 6.

    The scheduler never dispatches a task with an unmet local dependency, so for an
    unclaimed pending task the lock cannot be evidence of a dispatch a recon write
    could race. Any per-task git evidence keeps the signal.
    """

    _NOW = datetime(2026, 1, 1, tzinfo=UTC)

    async def _detect(self, tmp_path, *, worktree_stdout=None, log_rc=1, log_stdout='', **kwargs):
        side_effect, _ = _git_side_effect(
            worktree_stdout=worktree_stdout or _worktree_porcelain_no_branch(),
            log_rc=log_rc,
            log_stdout=log_stdout,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            return await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, _orchestrator_live=True, **kwargs,
            )

    @pytest.mark.parametrize('task_kind', ['normal', None], ids=['normal', 'absent'])
    @pytest.mark.asyncio
    async def test_bare_lock_dropped_for_unclaimed_task_awaiting_dependency(self, tmp_path, task_kind):
        result = await self._detect(
            tmp_path, status='pending', task_kind=task_kind, unclaimed_awaiting_dependency=True,
        )

        assert result.orchestrator_live is False
        assert result.is_live is False
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_registered_worktree_keeps_the_signal(self, tmp_path):
        result = await self._detect(
            tmp_path,
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            status='pending', task_kind='normal', unclaimed_awaiting_dependency=True,
        )

        assert result.orchestrator_live is True
        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_recent_commit_keeps_the_signal(self, tmp_path):
        result = await self._detect(
            tmp_path,
            log_rc=0, log_stdout=(self._NOW - timedelta(hours=1)).isoformat(),
            status='pending', task_kind='normal', unclaimed_awaiting_dependency=True,
        )

        assert result.orchestrator_live is True
        assert result.recent_commit is True
        assert result.is_live is True

    @pytest.mark.parametrize(
        'awaiting_kwargs',
        [{'unclaimed_awaiting_dependency': False}, {}],
        ids=['false', 'omitted'],
    )
    @pytest.mark.asyncio
    async def test_dispatch_eligible_pending_task_keeps_the_signal(self, tmp_path, awaiting_kwargs):
        result = await self._detect(tmp_path, status='pending', task_kind='normal', **awaiting_kwargs)

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.parametrize('task_kind', ['deterministic', 'other'])
    @pytest.mark.asyncio
    async def test_other_task_kinds_keep_the_signal(self, tmp_path, task_kind):
        result = await self._detect(
            tmp_path, status='pending', task_kind=task_kind, unclaimed_awaiting_dependency=True,
        )

        assert result.orchestrator_live is True

    @pytest.mark.parametrize('status', ['in-progress', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_non_pending_statuses_keep_the_signal(self, tmp_path, status):
        result = await self._detect(
            tmp_path, status=status, task_kind='normal', unclaimed_awaiting_dependency=True,
        )

        assert result.orchestrator_live is True


# ---------------------------------------------------------------------------
# reify#5245 hardening: reaped-worktree / bare-branch / stranded-orchestrator
# false-positive (task 2767)
# ---------------------------------------------------------------------------


class TestPrunableWorktreeSignal:
    """A worktree porcelain entry marked `prunable` (its directory was reaped) must
    not count as worktree_registered — a reaped worktree is not a live workspace,
    even though its branch line is still present in the porcelain stanza
    (reify#5245's shape).
    """

    def _make_run(self, stdout: str, returncode: int = 0):
        """Build a mock subprocess.CompletedProcess for worktree list."""
        return subprocess.CompletedProcess(
            args=['git', 'worktree', 'list', '--porcelain'],
            returncode=returncode,
            stdout=stdout,
            stderr='',
        )

    def _make_log_run(self, stdout: str = '', returncode: int = 1):
        """Build a mock subprocess.CompletedProcess for git log (branch absent by default)."""
        return subprocess.CompletedProcess(
            args=['git', 'log', '-1', '--format=%cI', _BRANCH],
            returncode=returncode,
            stdout=stdout,
            stderr='',
        )

    def _make_revlist_run(self, stdout: str = '0', returncode: int = 0):
        """Build a mock subprocess.CompletedProcess for the (forthcoming) rev-list call."""
        return subprocess.CompletedProcess(
            args=['git', 'rev-list', '--count', f'main..{_BRANCH}'],
            returncode=returncode,
            stdout=stdout,
            stderr='',
        )

    def _run_side_effect(
        self,
        worktree_stdout: str,
        log_stdout: str = '',
        log_rc: int = 1,
        revlist_stdout: str = '0',
        revlist_rc: int = 0,
    ):
        """Return a function-style subprocess.run side_effect dispatching on args.

        Matches the existing style in TestWorktreeSignal (NOT a list side_effect),
        so an unanticipated extra call — e.g. the rev-list call landing in a later
        step — degrades gracefully instead of raising StopIteration.
        """
        worktree_result = self._make_run(worktree_stdout)
        log_result = self._make_log_run(log_stdout, log_rc)
        revlist_result = self._make_revlist_run(revlist_stdout, revlist_rc)

        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return worktree_result
            if 'rev-list' in args:
                return revlist_result
            return log_result

        return side_effect

    @pytest.mark.asyncio
    async def test_prunable_worktree_not_counted(self, tmp_path):
        """A prunable (reaped) worktree entry does not count as worktree_registered,
        even though its branch line is present in the same porcelain stanza.
        """
        side_effect = self._run_side_effect(
            _worktree_porcelain_prunable(_BRANCH),
            log_rc=1,
            revlist_stdout='0',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is False
        assert result.is_live is False

    @pytest.mark.asyncio
    async def test_live_nonprunable_worktree_still_counts_even_when_bare(self, tmp_path):
        """A LIVE (non-prunable) worktree stays a live signal even when the branch
        itself is bare (zero own commits) — a just-started dispatch (branch created,
        no commits yet) must stay live.
        """
        side_effect = self._run_side_effect(
            _worktree_porcelain_with_branch(_BRANCH),
            log_rc=1,
            revlist_stdout='0',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path))

        assert result.worktree_registered is True
        assert result.is_live is True


class TestBareBranchRecentCommit:
    """A branch's tip timestamp does not count as `recent_commit` when the branch
    has zero commits of its own — its tip is only the base-branch commit, not
    task work (reify#5245's shape: the reflog held only a "Created from main"
    entry with HEAD == main).
    """

    _NOW = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)

    def _run_side_effect(
        self,
        commit_ts_str: str | None,
        revlist_stdout: str = '0',
        revlist_rc: int = 0,
        revlist_raises: bool = False,
    ):
        """Return a subprocess.run side_effect: no worktree registered, a given
        git-log tip timestamp, and a canned (or error/raising) rev-list count.
        """
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr=''
                )
            if 'rev-list' in args:
                if revlist_raises:
                    raise subprocess.TimeoutExpired(cmd=args, timeout=10)
                return subprocess.CompletedProcess(
                    args=args, returncode=revlist_rc, stdout=revlist_stdout, stderr=''
                )
            # git log call
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=commit_ts_str or '', stderr=''
            )
        return side_effect

    @pytest.mark.asyncio
    async def test_bare_branch_suppresses_recent_commit(self, tmp_path):
        """A recent tip timestamp is suppressed when rev-list reports zero own
        commits — the recent tip is only the base commit, not task work.
        """
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        side_effect = self._run_side_effect(ts, revlist_stdout='0', revlist_rc=0)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_recent_commit_preserved_when_branch_has_own_commits(self, tmp_path):
        """A recent tip timestamp is preserved when rev-list reports own commits."""
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        side_effect = self._run_side_effect(ts, revlist_stdout='3', revlist_rc=0)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.recent_commit is True

    @pytest.mark.asyncio
    async def test_revlist_error_treated_as_not_bare(self, tmp_path):
        """An unknown own-commit count (rev-list error or exception) fails safe:
        not bare => no suppression => recent_commit stays True.
        """
        ts = (self._NOW - timedelta(hours=1)).isoformat()

        side_effect_rc1 = self._run_side_effect(ts, revlist_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect_rc1)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)
        assert result.recent_commit is True

        side_effect_raises = self._run_side_effect(ts, revlist_raises=True)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect_raises)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)
        assert result.recent_commit is True


class TestBareStrandedOrchestratorSuppression:
    """The reify#5245 reproduction: a task whose branch is bare (zero own
    commits) and whose worktree was reaped (prunable) must not be kept "live"
    by the bare project-wide orchestrator_live signal — that signal only
    reflects a running orchestrator process is dispatching SOME task in the
    project, not necessarily this one.  Status-agnostic (unlike rules 1-3):
    a bare branch with a reaped worktree is per-task proof whatever the task's
    status or kind, so the suppression fires regardless of status (excluding
    the statuses/combinations already handled by rules 1-3).
    """

    def _side_effect(
        self,
        worktree_stdout: str,
        revlist_stdout: str = '0',
        revlist_rc: int = 0,
        log_rc: int = 1,
        log_stdout: str = '',
    ):
        """subprocess.run side_effect: canned worktree/rev-list/git-log results."""
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0, stdout=worktree_stdout, stderr=''
                )
            if 'rev-list' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=revlist_rc, stdout=revlist_stdout, stderr=''
                )
            # git log call
            return subprocess.CompletedProcess(
                args=args, returncode=log_rc, stdout=log_stdout, stderr=''
            )
        return side_effect

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_bare_stranded_task_not_live_under_running_orchestrator(self, tmp_path, status):
        """A prunable worktree + a bare branch must suppress the bare project-wide
        orchestrator_live signal, across every status not already covered by
        rules 1-3 — the exact reify#5245 shape.  Also asserts through
        is_workflow_live_for_task, the precise call recon_write_policy Gate 2
        makes (status passed, task_kind not passed).
        """
        side_effect = self._side_effect(_worktree_porcelain_prunable(_BRANCH))
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status=status, _orchestrator_live=True,
            )
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path), status=status, _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.is_live is False
        assert live is False

    @pytest.mark.asyncio
    async def test_bare_branch_with_live_worktree_stays_live(self, tmp_path):
        """A LIVE (non-prunable) worktree on a bare branch must NOT be suppressed —
        rule 4 must not fire when a live worktree exists, protecting a
        freshly-dispatched pipeline (branch just created, worktree present, no
        commits yet).
        """
        side_effect = self._side_effect(_worktree_porcelain_with_branch(_BRANCH))
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status='pending', _orchestrator_live=True,
            )

        assert result.worktree_registered is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_absent_branch_preserves_orchestrator_signal(self, tmp_path):
        """No branch at all (not-yet-dispatched task) => rev-list fails => count
        None => NOT bare => rule 4 stays inert => the deliberate task-2031
        dispatch-race protection is preserved (a live orchestrator elsewhere
        still marks a pending task potentially-about-to-be-dispatched as live).
        """
        side_effect = self._side_effect(
            _worktree_porcelain_no_branch(), revlist_rc=1, revlist_stdout='',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status='pending', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_revlist_error_keeps_orchestrator_signal(self, tmp_path):
        """A rev-list exception (not just a non-zero return) also yields an unknown
        count => NOT bare => the orchestrator signal is preserved (fail-safe
        toward live, matching TestBareBranchRecentCommit's rev-list-error case).
        """
        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0,
                    stdout=_worktree_porcelain_no_branch(), stderr='',
                )
            if 'rev-list' in args:
                raise subprocess.TimeoutExpired(cmd=args, timeout=10)
            return subprocess.CompletedProcess(args=args, returncode=1, stdout='', stderr='')

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), status='pending', _orchestrator_live=True,
            )

        assert result.orchestrator_live is True
        assert result.is_live is True


class TestWorktreeStaleSignal:
    """detect_live_workflow.worktree_stale (task 3947) — a companion signal that
    fires ONLY on positive evidence that a registered worktree's branch has
    gone stale: no recent commit, and the branch's newest commit predates
    `max_worktree_age_hours`. `worktree_registered` itself is never rewritten —
    it keeps reporting exactly what `git worktree list --porcelain` says;
    staleness is a separate, policy-thresholded judgement about the branch.
    """

    _NOW = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_stale_fires_on_old_tip_with_registered_worktree(self, tmp_path):
        """A 30-day-old tip on a registered worktree => worktree_stale True, with
        the raw worktree_registered/recent_commit/last_commit_at signals
        preserved (not rewritten by the new companion signal)."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is True
        assert result.worktree_registered is True
        assert result.recent_commit is False
        assert result.last_commit_at is not None

    @pytest.mark.asyncio
    async def test_fresh_tip_not_stale(self, tmp_path):
        """A 1-hour-old tip is well within any staleness window."""
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_tip_older_than_recent_commit_threshold_not_yet_stale(self, tmp_path):
        """A 10-hour-old tip is older than the 6h recent-commit threshold (so
        recent_commit is False) but far newer than the 168h staleness default —
        the two thresholds are independent."""
        ts = (self._NOW - timedelta(hours=10)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.recent_commit is False
        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_tip_exactly_at_threshold_not_stale(self, tmp_path):
        """The comparison is strict (`>`), mirroring _check_recent_commit's `<=`
        boundary: a tip exactly `max_worktree_age_hours` old is not yet
        considered stale. Guards against an accidental flip to `>=`, which
        the 10h/30d-only coverage elsewhere in this class would not catch."""
        ts = (self._NOW - timedelta(hours=DEFAULT_MAX_WORKTREE_AGE_HOURS)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_no_worktree_registered_not_stale(self, tmp_path):
        """Staleness is a statement ABOUT a registered worktree — with none
        registered, worktree_stale is False regardless of tip age."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_no_branch(),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_prunable_worktree_not_stale(self, tmp_path):
        """A prunable (reaped) worktree registration is already handled by task
        2767's worktree_registered=False; it must not ALSO be double-reported
        as stale."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_prunable(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_registered is False
        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_threshold_disabled_via_none(self, tmp_path):
        """max_worktree_age_hours=None is the explicit opt-out."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, max_worktree_age_hours=None,
            )

        assert result.worktree_stale is False

    @pytest.mark.parametrize('threshold', [0, 0.0, -1.0])
    @pytest.mark.asyncio
    async def test_non_positive_threshold_is_inert(self, tmp_path, threshold):
        """A non-positive threshold would mark every registered worktree stale
        instantly; treat it as disabled — fail-safe toward live."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, max_worktree_age_hours=threshold,
            )

        assert result.worktree_stale is False

    @pytest.mark.parametrize(
        'log_rc, log_stdout, log_raises',
        [
            (1, '', False),  # branch missing / git log error
            (0, '', False),  # empty stdout
            (0, 'not-a-timestamp', False),  # unparseable
            (0, '', True),  # subprocess.TimeoutExpired
        ],
    )
    @pytest.mark.asyncio
    async def test_unknown_tip_age_never_stale(self, tmp_path, log_rc, log_stdout, log_raises):
        """An unknown tip age (missing branch, empty/unparseable output, or a
        raised TimeoutExpired) is never positive evidence of staleness."""
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=log_rc, log_stdout=log_stdout, log_raises=log_raises,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_default_field_value_on_plain_live_result(self, tmp_path):
        """A plain live result (registered worktree, fresh tip) has
        worktree_stale default False."""
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False


class TestWorktreeStaleBareBranchGuard:
    """worktree_stale additionally requires POSITIVE evidence that the branch
    carries its own task work (task 3947).

    `last_commit_at` is the branch TIP timestamp. For a bare branch (created
    from `base_branch`, zero own commits) that tip IS the base-branch commit,
    so its age describes `main`, not this worktree. In a low-traffic repo an
    old `main` tip would make a just-created worktree look instantly stale.
    Only `git rev-list --count <base>..<branch> > 0` proves the age belongs
    to this task's own work.
    """

    _NOW = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_bare_branch_not_stale(self, tmp_path):
        """A branch with zero own commits: the ancient tip is the base commit,
        not task work -- worktree_stale stays False even at a 30-day-old tip."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts, revlist_stdout='0', revlist_rc=0,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_branch_with_own_commits_is_stale(self, tmp_path):
        """A branch with own commits beyond base_branch: the old tip is genuine
        task-work evidence -- worktree_stale fires."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts, revlist_stdout='3', revlist_rc=0,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is True

    @pytest.mark.parametrize(
        'revlist_rc, revlist_stdout, revlist_raises',
        [
            (1, '', False),  # rev-list error
            (0, 'not-a-number', False),  # unparseable
            (0, '', True),  # subprocess.TimeoutExpired
        ],
    )
    @pytest.mark.asyncio
    async def test_unknown_own_commit_count_fails_safe(
        self, tmp_path, revlist_rc, revlist_stdout, revlist_raises
    ):
        """An unknown own-commit count (`_branch_own_commit_count` returns
        None) is never positive evidence of staleness."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
            revlist_rc=revlist_rc, revlist_stdout=revlist_stdout,
            revlist_raises=revlist_raises,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_at_most_one_revlist_call(self, tmp_path):
        """The own-commit-count confirmation is memoized: at most one rev-list
        subprocess call per detect_live_workflow invocation, guarding against
        the memo being dropped and a second subprocess call being added to
        the recon fan-out path."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts, revlist_stdout='3', revlist_rc=0,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert calls['rev_list'] == 1

    @pytest.mark.asyncio
    async def test_revlist_skipped_when_threshold_disabled(self, tmp_path):
        """The rev-list confirmation is deferred behind the cheap age test: with
        max_worktree_age_hours=None disabling the check outright, rev-list is
        never consulted at all -- even with a registered worktree and a
        30-day tip that would otherwise be a stale candidate.

        (Contrast: a FRESH 1-hour tip still triggers a rev-list call today,
        via the pre-existing branch_bare short-circuit at lines 402-406 --
        that call predates this task and is not exercised by this test.)
        """
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts, revlist_stdout='3', revlist_rc=0,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, max_worktree_age_hours=None,
            )

        assert result.worktree_stale is False
        assert calls['rev_list'] == 0

    @pytest.mark.asyncio
    async def test_branch_bare_rule_unaffected_by_new_revlist_call(self, tmp_path):
        """A registered LIVE worktree pins branch_bare False via the
        pre-existing short-circuit (lines 402-403) regardless of what the new
        worktree_stale rev-list confirmation finds -- _orchestrator_signal_
        ineligible's rule 4 (which requires `not worktree_registered`) stays
        inert, so the orchestrator_live signal is reported honestly."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts, revlist_stdout='0', revlist_rc=0,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, _orchestrator_live=True,
            )

        assert result.orchestrator_live is True


# ---------------------------------------------------------------------------
# Corroboration helpers (task 2963)
# ---------------------------------------------------------------------------

_CORROB_NOW = datetime(2026, 7, 23, 12, 0, 0, tzinfo=UTC)
_CORROB_TASK_ID = '2763'


def _routing_metadata(decided_at: str | None) -> dict:
    """Build a task ``metadata`` dict with a valid ``routing.latest`` mirror.

    Supplies all RoutingDecisionMirror-required fields so ``.latest`` is
    non-None; ``decided_at`` is the only field the corroboration path reads.
    """
    return {
        'routing': {
            'latest': {
                'role': 'implementer',
                'model': 'claude',
                'effort': 'high',
                'budget_usd': 1.0,
                'max_turns': 10,
                'source_layer': 'default',
                'decided_at': decided_at,
            }
        }
    }


def _snap(**wire_fields: object) -> SchedulerStateSnapshot:
    return SchedulerStateSnapshot.from_json(wire_fields)


def _scheduler_corroborates(
    task_id: str | int, scheduler_state: SchedulerStateSnapshot | None,
) -> bool:
    return has_live_workflow_corroboration(
        task_id,
        claimant_live=False,
        scheduler_state=scheduler_state,
        routing_latest_decided_at=None,
        orchestrator_started_at=None,
    )


class TestSchedulerHoldersOrParksCorroboration:
    """The scheduler signal: task_id is a parks key OR a lock holder the snapshot names."""

    def test_true_when_task_id_is_parks_key(self):
        state = _snap(parks={_CORROB_TASK_ID: {'modules': ['x']}})
        assert _scheduler_corroborates(_CORROB_TASK_ID, state) is True

    def test_true_when_task_id_is_current_holders_value(self):
        # current_holders is {module: task_id}; the task_id is a VALUE, not a key.
        state = _snap(current_holders={'reconciliation': _CORROB_TASK_ID})
        assert _scheduler_corroborates(_CORROB_TASK_ID, state) is True

    @pytest.mark.parametrize('named', ['A', 'B'])
    def test_true_for_every_holder_of_a_shared_key(self, named):
        state = _snap(
            current_holders={'OPERATIONS.md': named},
            held_by_task={'A': ['OPERATIONS.md'], 'B': ['OPERATIONS.md']},
        )
        assert _scheduler_corroborates('A', state) is True
        assert _scheduler_corroborates('B', state) is True

    def test_int_task_id_matches_a_held_by_task_key(self):
        assert _scheduler_corroborates(2763, _snap(held_by_task={'2763': ['m']})) is True

    def test_false_when_in_neither(self):
        state = _snap(
            parks={'9999': {}},
            current_holders={'mod': '9999'},
            held_by_task={'9999': ['mod']},
        )
        assert _scheduler_corroborates(_CORROB_TASK_ID, state) is False

    def test_false_when_state_none(self):
        assert _scheduler_corroborates(_CORROB_TASK_ID, None) is False

    def test_false_when_no_producer_has_written(self):
        assert _scheduler_corroborates(_CORROB_TASK_ID, SchedulerStateSnapshot.empty()) is False

    def test_int_task_id_matches_str_key(self):
        # Snapshot keys/values are strings (JSON); an int task_id still matches.
        assert _scheduler_corroborates(2763, _snap(parks={'2763': {}})) is True


class TestRoutingDecidedAfterRestart:
    """_routing_decided_after_restart: decided_at strictly newer than started."""

    _STARTED = datetime(2026, 7, 23, 10, 0, 0, tzinfo=UTC)

    def test_true_when_decided_after_started(self):
        assert _routing_decided_after_restart('2026-07-23T11:00:00Z', self._STARTED) is True

    def test_false_when_decided_before_started(self):
        assert _routing_decided_after_restart('2026-07-23T09:00:00Z', self._STARTED) is False

    def test_false_when_decided_equals_started(self):
        assert _routing_decided_after_restart('2026-07-23T10:00:00Z', self._STARTED) is False

    def test_false_when_decided_none(self):
        assert _routing_decided_after_restart(None, self._STARTED) is False

    def test_false_when_decided_unparseable(self):
        assert _routing_decided_after_restart('not-a-time', self._STARTED) is False

    def test_false_when_started_none(self):
        # Cannot prove post-restart without a restart boundary.
        assert _routing_decided_after_restart('2026-07-23T11:00:00Z', None) is False


class TestHasLiveWorkflowCorroboration:
    """has_live_workflow_corroboration: OR of the three per-task signals."""

    _STARTED = datetime(2026, 7, 23, 10, 0, 0, tzinfo=UTC)

    def test_true_when_claimant_live_short_circuits(self):
        # Even with empty scheduler state and no routing, a live claimant suffices.
        assert has_live_workflow_corroboration(
            _CORROB_TASK_ID,
            claimant_live=True,
            scheduler_state=None,
            routing_latest_decided_at=None,
            orchestrator_started_at=None,
        ) is True

    def test_true_via_scheduler_only(self):
        assert has_live_workflow_corroboration(
            _CORROB_TASK_ID,
            claimant_live=False,
            scheduler_state=_snap(parks={_CORROB_TASK_ID: {}}),
            routing_latest_decided_at=None,
            orchestrator_started_at=None,
        ) is True

    def test_true_via_routing_only(self):
        assert has_live_workflow_corroboration(
            _CORROB_TASK_ID,
            claimant_live=False,
            scheduler_state=None,
            routing_latest_decided_at='2026-07-23T11:00:00Z',
            orchestrator_started_at=self._STARTED,
        ) is True

    def test_false_when_all_absent(self):
        assert has_live_workflow_corroboration(
            _CORROB_TASK_ID,
            claimant_live=False,
            scheduler_state=SchedulerStateSnapshot.empty(),
            routing_latest_decided_at='2026-07-23T09:00:00Z',  # before started
            orchestrator_started_at=self._STARTED,
        ) is False


class TestCorroborationForTask:
    """corroboration_for_task: assembles the three signals from a task dict."""

    _STARTED = datetime(2026, 7, 23, 10, 0, 0, tzinfo=UTC)

    def _default_ttl_task(self, heartbeat_at: datetime) -> dict:
        return {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            'claimant_run_id': 'run-1/sess-1/pid=42',
            'heartbeat_at': heartbeat_at.isoformat(),
        }

    def test_default_ttl_just_inside_is_corroborated(self):
        task = self._default_ttl_task(
            _CORROB_NOW - DEFAULT_CLAIMANT_HEARTBEAT_TTL + timedelta(seconds=1),
        )
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=None,
        ) is True

    def test_default_ttl_just_outside_is_not_corroborated(self):
        task = self._default_ttl_task(
            _CORROB_NOW - DEFAULT_CLAIMANT_HEARTBEAT_TTL - timedelta(seconds=1),
        )
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=None,
        ) is False

    def test_fresh_heartbeat_true(self):
        task = {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            'claimant_run_id': 'run-1/sess-1/pid=42',
            'heartbeat_at': (_CORROB_NOW - timedelta(minutes=1)).isoformat(),
        }
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=None,
        ) is True

    def test_stale_heartbeat_no_other_signal_false(self):
        task = {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            'claimant_run_id': 'run-1/sess-1/pid=42',
            # 30 min old > 10 min ttl → stale → not a live claimant.
            'heartbeat_at': (_CORROB_NOW - timedelta(minutes=30)).isoformat(),
        }
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=SchedulerStateSnapshot.empty(),
            orchestrator_started_at=self._STARTED,
        ) is False

    def test_routing_after_started_true(self):
        task = {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            # No fresh claimant.
            'claimant_run_id': None,
            'metadata': _routing_metadata('2026-07-23T11:00:00Z'),  # after started
        }
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=self._STARTED,
        ) is True

    def test_routing_before_started_false(self):
        task = {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            'claimant_run_id': None,
            'metadata': _routing_metadata('2026-07-23T09:00:00Z'),  # before started
        }
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=self._STARTED,
        ) is False

    def test_missing_metadata_no_raise_relies_on_other_signals(self):
        # No metadata, no claimant, but present in scheduler parks → True (no raise).
        task = {'id': _CORROB_TASK_ID, 'status': 'in-progress', 'claimant_run_id': None}
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=_snap(parks={_CORROB_TASK_ID: {}}),
            orchestrator_started_at=self._STARTED,
        ) is True

    def test_empty_metadata_no_raise_all_absent_false(self):
        task = {
            'id': _CORROB_TASK_ID, 'status': 'in-progress',
            'claimant_run_id': None, 'metadata': {},
        }
        assert corroboration_for_task(
            task, _CORROB_TASK_ID, now=_CORROB_NOW,
            scheduler_state=None, orchestrator_started_at=None,
        ) is False


_DETECTOR_LOGGER = 'fused_memory.services.live_workflow_detector'


def _detector_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.name == _DETECTOR_LOGGER and r.levelno == logging.WARNING
    ]


class TestReadCorroborationInputs:
    """read_corroboration_inputs: the two on-disk reads, with a failed read never read as absence."""

    _STARTED = datetime(2026, 7, 23, 10, 0, 0, tzinfo=UTC)

    def _orchestrator_dir(self, tmp_path):
        directory = tmp_path / 'data' / 'orchestrator'
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _write_lock(self, tmp_path):
        (self._orchestrator_dir(tmp_path) / 'orchestrator.lock').write_text(
            f'PID 12345 started {self._STARTED.isoformat()}\n', encoding='utf-8',
        )

    def _write_scheduler_state(self, tmp_path, text: str):
        (self._orchestrator_dir(tmp_path) / 'scheduler_state.json').write_text(
            text, encoding='utf-8',
        )

    def test_real_files_are_parsed_and_complete(self, tmp_path):
        state = {'parks': {_CORROB_TASK_ID: {}}, 'current_holders': {'mod': _CORROB_TASK_ID}}
        self._write_lock(tmp_path)
        self._write_scheduler_state(tmp_path, json.dumps(state))

        inputs = read_corroboration_inputs(tmp_path)

        assert inputs == CorroborationInputs(
            scheduler_state=SchedulerStateSnapshot.from_json(state),
            orchestrator_started_at=self._STARTED,
            complete=True,
        )

    def test_absent_files_are_a_successful_read(self, tmp_path):
        inputs = read_corroboration_inputs(tmp_path)

        assert inputs == CorroborationInputs(
            scheduler_state=SchedulerStateSnapshot.empty(),
            orchestrator_started_at=None,
            complete=True,
        )

    def test_corrupt_scheduler_state_is_incomplete_not_empty(self, tmp_path, caplog):
        self._write_lock(tmp_path)
        self._write_scheduler_state(tmp_path, 'not json {')

        with caplog.at_level(logging.WARNING, logger=_DETECTOR_LOGGER):
            inputs = read_corroboration_inputs(tmp_path)

        assert inputs.complete is False
        assert inputs.scheduler_state is None
        assert inputs.orchestrator_started_at == self._STARTED
        warnings = _detector_warnings(caplog)
        assert any('read_scheduler_state' in message for message in warnings), warnings

    def test_raising_start_time_read_is_incomplete(self, tmp_path, monkeypatch, caplog):
        def _raise(_project_root):
            raise OSError('lock unreadable')

        monkeypatch.setattr(detector_module, 'orchestrator_started_at', _raise)

        with caplog.at_level(logging.WARNING, logger=_DETECTOR_LOGGER):
            inputs = read_corroboration_inputs(tmp_path)

        assert inputs.complete is False
        assert inputs.orchestrator_started_at is None
        assert inputs.scheduler_state == SchedulerStateSnapshot.empty()
        warnings = _detector_warnings(caplog)
        assert any('orchestrator_started_at' in message for message in warnings), warnings


class TestCorroborationInputsInvariant:
    """A complete read always carries a snapshot: None there would read as 'no holder or park'."""

    def test_complete_without_a_snapshot_is_refused(self):
        with pytest.raises(ValueError, match=r'complete=True.*scheduler_state=None'):
            CorroborationInputs(
                scheduler_state=None, orchestrator_started_at=None, complete=True,
            )

    def test_incomplete_without_a_snapshot_is_allowed(self):
        inputs = CorroborationInputs(
            scheduler_state=None, orchestrator_started_at=None, complete=False,
        )

        assert inputs.complete is False


class TestIsCorroborationGated:
    """is_corroboration_gated: the task-2963 gate applies only to an in-progress task dict."""

    def test_in_progress_mapping_is_gated(self):
        assert is_corroboration_gated('in-progress', {'id': _CORROB_TASK_ID}) is True

    @pytest.mark.parametrize(
        'status', ['pending', 'blocked', 'review', 'done', 'cancelled', 'deferred', None],
    )
    def test_other_statuses_are_not_gated(self, status):
        assert is_corroboration_gated(status, {'id': _CORROB_TASK_ID}) is False

    @pytest.mark.parametrize('task', [None, 'task 2763', ['in-progress']])
    def test_non_mapping_task_is_not_gated(self, task):
        assert is_corroboration_gated('in-progress', task) is False


_COMPLETE_INPUTS = CorroborationInputs(
    scheduler_state=SchedulerStateSnapshot.empty(),
    orchestrator_started_at=None,
    complete=True,
)
_INCOMPLETE_INPUTS = CorroborationInputs(
    scheduler_state=None,
    orchestrator_started_at=None,
    complete=False,
)


class TestCorroborationVerdict:
    """corroboration_verdict: the guard, the assembler and the UNKNOWN contract in one call."""

    def _task(self, heartbeat_at: datetime) -> dict:
        return {
            'id': _CORROB_TASK_ID,
            'status': 'in-progress',
            'claimant_run_id': 'run-1/sess-1/pid=42',
            'heartbeat_at': heartbeat_at.isoformat(),
        }

    def _fresh_task(self) -> dict:
        return self._task(_CORROB_NOW - timedelta(minutes=1))

    def _stale_task(self) -> dict:
        return self._task(_CORROB_NOW - timedelta(minutes=30))

    def _verdict(self, task: object, *, status='in-progress', inputs=_COMPLETE_INPUTS, now=_CORROB_NOW):
        return corroboration_verdict(
            task, _CORROB_TASK_ID, status=status, now=now, inputs=inputs,
        )

    def test_non_in_progress_status_is_not_gated(self):
        assert self._verdict(self._stale_task(), status='pending') is Corroboration.NOT_GATED

    def test_non_mapping_task_is_not_gated(self):
        assert self._verdict(None) is Corroboration.NOT_GATED

    def test_fresh_heartbeat_is_corroborated(self):
        assert self._verdict(self._fresh_task()) is Corroboration.CORROBORATED

    def test_stale_heartbeat_over_complete_inputs_is_uncorroborated(self):
        assert self._verdict(self._stale_task()) is Corroboration.UNCORROBORATED

    def test_stale_heartbeat_over_incomplete_inputs_is_unknown(self):
        verdict = self._verdict(self._stale_task(), inputs=_INCOMPLETE_INPUTS)
        assert verdict is Corroboration.UNKNOWN

    def test_positive_evidence_survives_incomplete_inputs(self):
        verdict = self._verdict(self._fresh_task(), inputs=_INCOMPLETE_INPUTS)
        assert verdict is Corroboration.CORROBORATED

    def test_assembler_error_is_unknown_and_logged(self, monkeypatch, caplog):
        def _raise(*_args, **_kwargs):
            raise RuntimeError('assembler exploded')

        monkeypatch.setattr(detector_module, 'corroboration_for_task', _raise)

        with caplog.at_level(logging.WARNING, logger=_DETECTOR_LOGGER):
            verdict = self._verdict(self._stale_task())

        assert verdict is Corroboration.UNKNOWN
        warnings = _detector_warnings(caplog)
        assert any(_CORROB_TASK_ID in message for message in warnings), warnings

    def test_supplied_now_is_honoured_not_the_wall_clock(self):
        snapshot_at = datetime.now(UTC) - timedelta(days=30)
        task = self._task(snapshot_at - timedelta(minutes=1))

        verdict = self._verdict(task, now=snapshot_at)

        assert verdict is Corroboration.CORROBORATED


class TestCorroborationDetectorInput:
    """Corroboration.detector_input: UNKNOWN resolves to whichever side LIVE protects."""

    @pytest.mark.parametrize(
        ('verdict', 'live_is_protective', 'expected'),
        [
            (Corroboration.NOT_GATED, True, None),
            (Corroboration.NOT_GATED, False, None),
            (Corroboration.CORROBORATED, True, True),
            (Corroboration.CORROBORATED, False, True),
            (Corroboration.UNCORROBORATED, True, False),
            (Corroboration.UNCORROBORATED, False, False),
            (Corroboration.UNKNOWN, True, None),
            (Corroboration.UNKNOWN, False, False),
        ],
    )
    def test_detector_input_table(self, verdict, live_is_protective, expected):
        assert verdict.detector_input(live_is_protective=live_is_protective) is expected


class TestClaimantLabel:
    """claimant_label: the display-only claimant state of a task dict, total over its input."""

    _NOW = datetime(2026, 8, 18, 22, 20, tzinfo=UTC)
    _RUN = 'run-a1d3b5dba75a/3879-011fcff1/pid=1807449'

    def _label(self, task: object, **kwargs) -> ClaimantLabel:
        return claimant_label(task, now=self._NOW, **kwargs)

    def test_fresh_heartbeat_is_live(self):
        task = {'claimant_run_id': self._RUN, 'heartbeat_at': (self._NOW - timedelta(seconds=30)).isoformat()}
        assert self._label(task) is ClaimantLabel.LIVE

    def test_heartbeat_older_than_the_ttl_is_stale(self):
        task = {'claimant_run_id': self._RUN, 'heartbeat_at': (self._NOW - timedelta(minutes=45)).isoformat()}
        assert self._label(task) is ClaimantLabel.STALE

    def test_claimant_without_heartbeat_is_stale(self):
        assert self._label({'claimant_run_id': self._RUN, 'heartbeat_at': None}) is ClaimantLabel.STALE

    def test_claimant_with_unparseable_heartbeat_is_stale(self):
        task = {'claimant_run_id': self._RUN, 'heartbeat_at': 'not-a-timestamp'}
        assert self._label(task) is ClaimantLabel.STALE

    def test_null_claimant_is_none(self):
        assert self._label({'claimant_run_id': None, 'heartbeat_at': None}) is ClaimantLabel.NONE

    def test_blank_claimant_is_none(self):
        assert self._label({'claimant_run_id': '   ', 'heartbeat_at': None}) is ClaimantLabel.NONE

    def test_empty_task_is_none(self):
        assert self._label({}) is ClaimantLabel.NONE

    @pytest.mark.parametrize('claimant', _CLAIMANT_SHAPES)
    def test_none_label_follows_the_shared_reading(self, claimant):
        label = self._label({'claimant_run_id': claimant, 'heartbeat_at': None})
        assert (label is ClaimantLabel.NONE) == (
            not carries_claimant({'claimant_run_id': claimant})
        )

    @pytest.mark.parametrize('unreadable', [None, 'task 3254'])
    def test_unreadable_task_is_unknown_never_none(self, unreadable: object):
        assert self._label(unreadable) is ClaimantLabel.UNKNOWN

    def test_explicit_ttl_is_honoured(self):
        task = {'claimant_run_id': self._RUN, 'heartbeat_at': (self._NOW - timedelta(minutes=45)).isoformat()}
        assert self._label(task, heartbeat_ttl=timedelta(hours=2)) is ClaimantLabel.LIVE

    def test_default_ttl_is_the_corroboration_ttl(self):
        just_inside = {
            'claimant_run_id': self._RUN,
            'heartbeat_at': (self._NOW - DEFAULT_CLAIMANT_HEARTBEAT_TTL + timedelta(seconds=1)).isoformat(),
        }
        assert self._label(just_inside) is ClaimantLabel.LIVE

    def test_default_ttl_just_outside_is_stale(self):
        just_outside = {
            'claimant_run_id': self._RUN,
            'heartbeat_at': (self._NOW - DEFAULT_CLAIMANT_HEARTBEAT_TTL - timedelta(seconds=1)).isoformat(),
        }
        assert self._label(just_outside) is ClaimantLabel.STALE


class TestCorroborationGate:
    """detect_live_workflow's in-progress corroboration gate + the new
    WorkflowLiveness.indeterminate field (task 2963)."""

    _NOW = datetime(2026, 7, 23, 12, 0, 0, tzinfo=UTC)

    def _side_effect(
        self,
        *,
        worktree_branch: bool = True,
        log_rc: int = 1,
        log_stdout: str = '',
        revlist_stdout: str = '1',
        revlist_rc: int = 0,
    ):
        """Drive the three git subprocess signals independently.

        ``worktree_branch``: whether the porcelain output lists ``task/<id>``
        (a LIVE, non-prunable worktree). ``log_rc``/``log_stdout``: the git-log
        recent-commit probe. ``revlist_stdout``: the branch's own-commit count
        (``'1'`` = non-bare, keeps rule-4 inert so the orchestrator signal is
        reported honestly).
        """
        worktree_stdout = (
            _worktree_porcelain_with_branch(_BRANCH)
            if worktree_branch
            else _worktree_porcelain_no_branch()
        )

        def side_effect(args, **kwargs):
            if '--porcelain' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=0, stdout=worktree_stdout, stderr='',
                )
            if 'rev-list' in args:
                return subprocess.CompletedProcess(
                    args=args, returncode=revlist_rc, stdout=revlist_stdout, stderr='',
                )
            return subprocess.CompletedProcess(
                args=args, returncode=log_rc, stdout=log_stdout, stderr='',
            )

        return side_effect

    @pytest.mark.asyncio
    async def test_gate_fires_worktree_only_uncorroborated(self, tmp_path):
        """in-progress, worktree-only (recent_commit False), corroborated=False
        → is_live False, indeterminate True, raw signals preserved."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False,
            )
        assert result.worktree_registered is True  # raw detection preserved
        assert result.recent_commit is False
        assert result.is_live is False
        assert result.indeterminate is True

    @pytest.mark.asyncio
    async def test_gate_fires_orchestrator_only_uncorroborated(self, tmp_path):
        """in-progress, orchestrator-lock-only (no worktree, non-bare branch),
        corroborated=False → is_live False, indeterminate True, orchestrator
        signal still reported honestly."""
        side = self._side_effect(worktree_branch=False, log_rc=1, revlist_stdout='1')
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', _orchestrator_live=True, corroborated=False,
            )
        assert result.worktree_registered is False
        assert result.orchestrator_live is True  # raw detection preserved
        assert result.recent_commit is False
        assert result.is_live is False
        assert result.indeterminate is True

    @pytest.mark.asyncio
    async def test_gate_inert_when_corroborated_true(self, tmp_path):
        """corroborated=True keeps the task live (indeterminate False)."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=True,
            )
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_gate_inert_when_corroborated_none_default(self, tmp_path):
        """corroborated=None (default) is backward-compatible — existing behavior."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, status='in-progress',
            )
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_recent_commit_exempt_from_gate(self, tmp_path):
        """A recent commit is genuine per-task evidence — gate does not fire."""
        recent_ts = (self._NOW - timedelta(hours=1)).isoformat()
        side = self._side_effect(
            worktree_branch=False, log_rc=0, log_stdout=recent_ts, revlist_stdout='1',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False,
            )
        assert result.recent_commit is True
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.parametrize('status', ['pending', 'review', 'merge-deferred'])
    @pytest.mark.asyncio
    async def test_gate_is_in_progress_only(self, tmp_path, status):
        """Non-in-progress statuses are never gated, even worktree-only + corroborated=False."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status=status, corroborated=False,
            )
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_genuine_not_live_is_not_indeterminate(self, tmp_path):
        """All signals False (nothing to downgrade) → is_live False AND indeterminate
        False — distinct from the gated indeterminate case."""
        side = self._side_effect(worktree_branch=False, log_rc=1, revlist_stdout='1')
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False,
            )
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert result.orchestrator_live is False
        assert result.is_live is False
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_is_workflow_live_for_task_forwards_corroborated(self, tmp_path):
        """The convenience wrapper threads corroborated through **kwargs."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            live = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False,
            )
        assert live is False

    @pytest.mark.asyncio
    async def test_indeterminate_defaults_false_on_normal_live(self, tmp_path):
        """A normal live result (no status/corroborated) has indeterminate False."""
        side = self._side_effect(worktree_branch=True, log_rc=1)
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)
        assert result.is_live is True
        assert result.indeterminate is False


class TestWorktreeStaleGate:
    """detect_live_workflow's is_live downgrade gate for a stale worktree
    registration (task 3947) -- the behaviour that actually closes the
    reported gap: `worktree_registered` alone can never expire (only
    `git worktree remove`/prune clears it), so a standing policy waiting for
    it to resolve on its own could wait forever. `worktree_stale AND NOT
    orchestrator_live AND corroborated is not True` closes that gap: a stale
    registration downgrades `is_live` to False and flags `indeterminate`
    True, exactly mirroring the task-2963 corroboration gate's semantics (a
    signal existed but was not trustworthy evidence of liveness) -- the two
    gates are ORed together and cannot conflict, since both produce
    identical (is_live=False, indeterminate=True) output. The
    `corroborated is not True` conjunct additionally guards against the
    stale gate overriding a caller-supplied POSITIVE corroboration (see
    test_corroborated_true_prevents_stale_downgrade below).
    """

    _NOW = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_gate_fires_when_stale_is_sole_signal(self, tmp_path):
        """A stale worktree with no live orchestrator downgrades is_live to
        False and flags indeterminate True; the raw signals are preserved."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_registered is True
        assert result.worktree_stale is True
        assert result.recent_commit is False
        assert result.orchestrator_live is False
        assert result.is_live is False
        assert result.indeterminate is True

    @pytest.mark.asyncio
    async def test_live_orchestrator_lock_overrides_staleness(self, tmp_path):
        """A stale worktree never overrides a live project-wide orchestrator
        lock -- the signal is still reported honestly, but is_live stays
        True and indeterminate stays False."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, _orchestrator_live=True,
            )

        assert result.worktree_stale is True
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_corroborated_true_prevents_stale_downgrade(self, tmp_path):
        """A caller-supplied corroborated=True (fresh per-task evidence -- a
        live claimant heartbeat, a scheduler holder/park, or a post-restart
        routing decision) must not be overridden by branch age alone: the
        stale gate honors the same 'any one fresh per-task signal keeps it
        live' contract the 2963 gate already does. Without the
        `corroborated is not True` conjunct this would incorrectly downgrade
        a task an in-progress caller just vouched for."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=True,
            )

        assert result.worktree_stale is True
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_deferred_task_with_stale_worktree_finally_resolves(self, tmp_path):
        """The know_live-598 deferral shape: a deferred task with a lingering
        worktree registration and old commits under a (still-running) live
        orchestrator. _orchestrator_signal_ineligible rule 1 zeroes
        orchestrator_live for a deferred status, so the stale gate then
        fires -- this is the exact gap the task closes. The companion
        max_worktree_age_hours=None assertion shows the signal could never
        resolve on its own without this task's threshold."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='deferred', _orchestrator_live=True,
            )
            result_disabled = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='deferred', _orchestrator_live=True, max_worktree_age_hours=None,
            )

        assert result.orchestrator_live is False
        assert result.worktree_stale is True
        assert result.is_live is False
        assert result.indeterminate is True

        assert result_disabled.is_live is True

    @pytest.mark.parametrize('status', ['done', 'cancelled'])
    @pytest.mark.asyncio
    async def test_done_and_cancelled_tasks_with_stale_worktree_resolve(self, tmp_path, status):
        """Rule 1 of _orchestrator_signal_ineligible covers deferred/done/
        cancelled alike, and a lingering worktree on a done/cancelled task --
        the most common lingering-registration shape after a merge -- is the
        case whose is_live now flips from True to False for
        recon_write_policy Gate 2. Mirrors
        test_deferred_task_with_stale_worktree_finally_resolves for the
        other two ineligible statuses."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status=status, _orchestrator_live=True,
            )

        assert result.orchestrator_live is False
        assert result.worktree_stale is True
        assert result.is_live is False
        assert result.indeterminate is True

    @pytest.mark.asyncio
    async def test_fresh_worktree_stays_live(self, tmp_path):
        """A 1-hour-old tip is well within any staleness window."""
        ts = (self._NOW - timedelta(hours=1)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.worktree_stale is False
        assert result.is_live is True
        assert result.indeterminate is False

    @pytest.mark.asyncio
    async def test_tip_inside_staleness_window_stays_live(self, tmp_path):
        """Regression guard: the 6h recent-commit threshold must not leak
        into the 168h staleness threshold."""
        ts = (self._NOW - timedelta(hours=10)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.recent_commit is False
        assert result.worktree_stale is False
        assert result.is_live is True

    @pytest.mark.asyncio
    async def test_genuine_not_live_is_not_indeterminate(self, tmp_path):
        """Preserves the task-2963 semantic distinction between 'never had a
        signal' and 'had a signal that was downgraded'."""
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_no_branch(),
            log_rc=1, log_stdout='', revlist_stdout='1',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.is_live is False
        assert result.indeterminate is False
        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_coexists_with_corroboration_gate(self, tmp_path):
        """Both gates agree on a stale, uncorroborated in-progress task --
        ORing them together must not produce a contradiction."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False,
            )

        assert result.is_live is False
        assert result.indeterminate is True

    @pytest.mark.asyncio
    async def test_corroboration_gate_fires_without_staleness(self, tmp_path):
        """Pins that the pre-existing task-2963 gate is untouched: with
        staleness disabled and no tip at all, it alone still downgrades
        is_live."""
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=1, log_stdout='',
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                status='in-progress', corroborated=False, max_worktree_age_hours=None,
            )

        assert result.is_live is False
        assert result.indeterminate is True
        assert result.worktree_stale is False

    @pytest.mark.asyncio
    async def test_wrapper_passthrough(self, tmp_path):
        """The convenience wrapper threads max_worktree_age_hours through
        **kwargs."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            live = await is_workflow_live_for_task(_TASK_ID, str(tmp_path), now=self._NOW)
            live_disabled = await is_workflow_live_for_task(
                _TASK_ID, str(tmp_path), now=self._NOW, max_worktree_age_hours=None,
            )

        assert live is False
        assert live_disabled is True

    @pytest.mark.asyncio
    async def test_stale_downgrade_logs_at_info(self, tmp_path, caplog):
        """The stale gate firing is observable via logs (loud-over-silent-
        degradation norm): every other fail-safe branch in this module logs
        at debug, but this is the one path that flips a signal AGAINST
        liveness, so an operator debugging why a task vanished from the
        Live-Workflow Signals section has something to grep for."""
        ts = (self._NOW - timedelta(days=30)).isoformat()
        side_effect, _calls = _git_side_effect(
            worktree_stdout=_worktree_porcelain_with_branch(_BRANCH),
            log_rc=0, log_stdout=ts,
        )
        with (
            caplog.at_level(logging.INFO, logger='fused_memory.services.live_workflow_detector'),
            patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)),
        ):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.is_live is False
        assert 'stale-worktree downgrade' in caplog.text


# ---------------------------------------------------------------------------
# task 3778 step-5: the worktree-list hoist
# ---------------------------------------------------------------------------


def _counting_git_side_effect(worktree_stdout: str):
    """A `_git_side_effect` that additionally tallies calls PER git subcommand.

    Returns ``(side_effect, counts)`` where ``counts`` carries a
    ``'worktree_list'`` key.  The hoist's whole point is that this particular
    tally stops scaling with the number of tasks probed, so it has to be
    countable independently of the other two legs.
    """
    counts = {'worktree_list': 0, 'log': 0, 'rev_list': 0}

    def side_effect(args, **kwargs):
        if '--porcelain' in args:
            counts['worktree_list'] += 1
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=worktree_stdout, stderr='',
            )
        if 'rev-list' in args:
            counts['rev_list'] += 1
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout='3', stderr='',
            )
        counts['log'] += 1
        return subprocess.CompletedProcess(args=args, returncode=1, stdout='', stderr='')

    return side_effect, counts


class TestParseWorktreeIndex:
    """`parse_worktree_index` is the SINGLE home of the stanza/prunable semantics.

    `_check_worktree_registered` is re-expressed on top of it, so the porcelain
    grammar cannot drift between the per-task probe and the hoisted index.
    """

    def test_matching_stanza_without_prunable_line_is_not_prunable(self):
        index = detector_module.parse_worktree_index(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        assert index[f'refs/heads/{_BRANCH}'] is False

    def test_matching_stanza_with_prunable_line_is_prunable(self):
        index = detector_module.parse_worktree_index(
            _worktree_porcelain_prunable(_BRANCH)
        )

        assert index[f'refs/heads/{_BRANCH}'] is True

    def test_absent_branch_is_absent_from_the_map(self):
        index = detector_module.parse_worktree_index(_worktree_porcelain_no_branch())

        assert f'refs/heads/{_BRANCH}' not in index
        assert index['refs/heads/main'] is False

    @pytest.mark.parametrize(
        'stdout',
        ['', '\n', '\n\n\n', '   \n  \n', 'garbage without any branch line\n',
         'worktree /x\nHEAD abc\n\n'],
        ids=['empty', 'newline', 'blank-stanzas', 'whitespace', 'garbage', 'detached'],
    )
    def test_malformed_or_empty_input_yields_empty_map_never_raises(self, stdout):
        assert detector_module.parse_worktree_index(stdout) == {}

    def test_multiple_stanzas_all_indexed(self):
        stdout = (
            _worktree_porcelain_no_branch()
            + _worktree_porcelain_prunable(_BRANCH)
        )

        index = detector_module.parse_worktree_index(stdout)

        assert index == {'refs/heads/main': False, f'refs/heads/{_BRANCH}': True}


@pytest.mark.usefixtures('_patch_orchestrator_live_default')
class TestDetectLiveWorkflowWorktreeIndexHoist:
    """`worktree_index` short-circuits the per-task `git worktree list` probe.

    Three-valued contract, deliberately:
      ``None``  -> unknown (probe failed, or no hoist) -> probe per task
      ``{}``    -> known: the repo has no registered worktrees -> no probe
      ``{...}`` -> known: use it

    Collapsing `None` into `{}` would turn a transient git glitch into a
    project-wide "nothing is live" verdict — precisely the false negative the
    exemption rules exist to prevent.
    """

    _NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_injected_index_issues_no_worktree_list_subprocess(self, tmp_path):
        side_effect, counts = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                worktree_index={f'refs/heads/{_BRANCH}': False},
            )

        assert counts['worktree_list'] == 0, 'the hoisted index must skip the probe'
        assert result.worktree_registered is True
        # The other two legs are untouched by this hoist and still run.
        assert counts['log'] + counts['rev_list'] > 0

    @pytest.mark.asyncio
    async def test_default_none_is_todays_behaviour_one_probe_per_detect(self, tmp_path):
        side_effect, counts = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert counts['worktree_list'] == 1
        assert result.worktree_registered is True

    @pytest.mark.asyncio
    async def test_empty_map_means_known_empty_not_unknown(self, tmp_path):
        """`{}` is a POSITIVE answer, distinct from `None` — still no probe."""
        side_effect, counts = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW, worktree_index={},
            )

        assert counts['worktree_list'] == 0
        assert result.worktree_registered is False

    @pytest.mark.asyncio
    async def test_injected_prunable_entry_is_not_registered(self, tmp_path):
        """Fail-safe parity: prunable => not registered, same as the subprocess path."""
        side_effect, counts = _counting_git_side_effect(
            _worktree_porcelain_prunable(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            hoisted = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                worktree_index={f'refs/heads/{_BRANCH}': True},
            )
            probed = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert counts['worktree_list'] == 1, 'only the un-hoisted call may probe'
        assert hoisted.worktree_registered is False
        assert probed.worktree_registered is False


class TestWorktreeIndexFor:
    """`worktree_index_for` is the one place the hoisted subprocess happens."""

    @pytest.mark.asyncio
    async def test_returns_parsed_index_on_success(self, tmp_path):
        side_effect, counts = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            index = await detector_module.worktree_index_for(str(tmp_path))

        assert index == {f'refs/heads/{_BRANCH}': False}
        assert counts['worktree_list'] == 1

    @pytest.mark.asyncio
    async def test_returns_none_on_subprocess_error(self, tmp_path):
        """`None`, NOT `{}` — an error must not read as "no worktrees exist"."""
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(OSError('boom'))):
            assert await detector_module.worktree_index_for(str(tmp_path)) is None

    @pytest.mark.asyncio
    async def test_returns_none_on_timeout(self, tmp_path):
        """A timeout is RETURNED as a flagged result, so only the rc check catches it.

        `run_git` hands back `GitResult(returncode=TIMEOUT_RETURNCODE,
        timed_out=True)` rather than raising, so the `returncode != 0` leg is
        the ONLY thing standing between a timed-out probe and a `{}` that would
        read as "no worktrees exist" — the exact false negative the
        `None`-vs-`{}` sentinel contract exists to prevent.

        The call tally is load bearing: this test previously patched the
        retired `subprocess.run` seam, which intercepted nothing, forked a REAL
        `git worktree list --porcelain` child, and passed incidentally via the
        non-zero-rc leg because `tmp_path` sits outside a git repo. A future
        seam move now fails loudly here instead of silently reverting to
        real-subprocess passthrough.
        """
        calls = 0
        timing_out = _as_async_run_git(subprocess.TimeoutExpired(cmd=['git'], timeout=10))

        async def counting_run_git(*args, **kwargs):
            nonlocal calls
            calls += 1
            return await timing_out(*args, **kwargs)

        with patch.object(detector_module, 'run_git', counting_run_git):
            assert await detector_module.worktree_index_for(str(tmp_path)) is None

        assert calls == 1, (
            'the run_git seam did not intercept — the probe reached a real git child'
        )

    @pytest.mark.asyncio
    async def test_returns_none_on_nonzero_returncode(self, tmp_path):
        def _fail(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=128, stdout='', stderr='not a git repository',
            )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(_fail)):
            assert await detector_module.worktree_index_for(str(tmp_path)) is None

    @pytest.mark.asyncio
    async def test_returns_empty_map_for_a_repo_with_no_matching_worktrees(self, tmp_path):
        """Success with nothing to report is `{}` — a real answer, not `None`."""
        side_effect, _ = _counting_git_side_effect('')

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            assert await detector_module.worktree_index_for(str(tmp_path)) == {}


class TestWorktreeIndexForLogsEveryUnknownLoudly:
    """An "unknown" index is never silent — WARNING, not DEBUG.

    The three failure legs are the ones this function DESIGNS for, so a
    caller's `except Exception` can never see them; at DEBUG they were the
    silent ones. An unknown index makes every probed task re-run its own
    worktree list (up to MAX_ACTIVE_TASKS_RENDERED of them, at `_GIT_TIMEOUT`
    each when git hangs) — the invisible degradation task 3778 exists to end.
    """

    _LOGGER = 'fused_memory.services.live_workflow_detector'
    _EVENT = 'live_workflow_detector.worktree_index_unavailable'

    async def _warnings_for(self, side_effect, tmp_path, caplog) -> list[str]:
        with (
            caplog.at_level(logging.DEBUG, logger=self._LOGGER),
            patch.object(
                detector_module, 'run_git', side_effect=_as_async_run_git(side_effect),
            ),
        ):
            assert await detector_module.worktree_index_for(str(tmp_path)) is None

        return [
            r.getMessage() for r in caplog.records
            if r.name == self._LOGGER and r.levelno >= logging.WARNING
        ]

    @pytest.mark.asyncio
    async def test_spawn_oserror_warns(self, tmp_path, caplog):
        warnings = await self._warnings_for(OSError('boom'), tmp_path, caplog)

        assert len(warnings) == 1, f'expected one WARNING; got {warnings}'
        assert self._EVENT in warnings[0]
        assert 'boom' in warnings[0], 'the WARNING must name the underlying error'

    @pytest.mark.asyncio
    async def test_nonzero_returncode_warns(self, tmp_path, caplog):
        def _fail(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=128, stdout='', stderr='not a git repository',
            )

        warnings = await self._warnings_for(_fail, tmp_path, caplog)

        assert len(warnings) == 1, f'expected one WARNING; got {warnings}'
        assert self._EVENT in warnings[0]
        assert 'not a git repository' in warnings[0], 'git stderr is the diagnosis'

    @pytest.mark.asyncio
    async def test_timeout_warns_and_says_so(self, tmp_path, caplog):
        """A timeout is the costliest leg (`_GIT_TIMEOUT` per probe), so it is named.

        `run_git` RETURNS a timeout as `timed_out=True` with a non-zero rc
        rather than raising, so it shares the rc leg — the message reads
        `timed_out` to distinguish "git hung" from "git said no".
        """
        warnings = await self._warnings_for(
            subprocess.TimeoutExpired(cmd=['git'], timeout=10), tmp_path, caplog,
        )

        assert len(warnings) == 1, f'expected one WARNING; got {warnings}'
        assert self._EVENT in warnings[0]
        assert 'TIMED OUT' in warnings[0], (
            'a hung git must be distinguishable from a non-zero rc: '
            f'{warnings[0]!r}'
        )

    @pytest.mark.asyncio
    async def test_success_is_quiet(self, tmp_path, caplog):
        """No false alarm on the happy path — the signal has to stay meaningful."""
        side_effect, _ = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with (
            caplog.at_level(logging.DEBUG, logger=self._LOGGER),
            patch.object(
                detector_module, 'run_git', side_effect=_as_async_run_git(side_effect),
            ),
        ):
            assert await detector_module.worktree_index_for(str(tmp_path)) is not None

        noisy = [
            r.getMessage() for r in caplog.records
            if r.name == self._LOGGER and r.levelno >= logging.WARNING
        ]
        assert not noisy, f'a successful probe must not warn; got {noisy}'


class TestWorktreeIndexKwargs:
    """`worktree_index_kwargs` is the SINGLE home of the hoist wiring.

    Both fan-out call sites (`render_live_workflow_section` and the harness
    integrity gate) splat it into `detect_live_workflow`, so the three-valued
    contract — and its fail-safe — lives in one place rather than being spelled
    out twice (task 3778 review, heuristic 11 SPOT).
    """

    _LOGGER = 'fused_memory.services.live_workflow_detector'

    @pytest.mark.asyncio
    async def test_known_index_is_passed_as_the_kwarg(self, tmp_path):
        side_effect, _ = _counting_git_side_effect(
            _worktree_porcelain_with_branch(_BRANCH)
        )

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            kwargs = await detector_module.worktree_index_kwargs(str(tmp_path))

        assert kwargs == {'worktree_index': {f'refs/heads/{_BRANCH}': False}}

    @pytest.mark.asyncio
    async def test_known_empty_repo_is_a_real_answer_not_an_omission(self, tmp_path):
        """`{'worktree_index': {}}` — the hoist must not be wasted on the cheap case."""
        side_effect, _ = _counting_git_side_effect('')

        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(side_effect)):
            kwargs = await detector_module.worktree_index_kwargs(str(tmp_path))

        assert kwargs == {'worktree_index': {}}

    @pytest.mark.asyncio
    async def test_unknown_omits_the_kwarg_entirely(self, tmp_path):
        """A failed probe must NOT arrive as an empty index.

        `{'worktree_index': {}}` from a hoisted ERROR would report every task
        `worktree_registered=False` — a transient git glitch read as a
        project-wide "nothing is live". Omitting the kwarg restores the
        pre-hoist per-task probe instead.
        """
        with patch.object(detector_module, 'run_git', side_effect=_as_async_run_git(OSError('boom'))):
            kwargs = await detector_module.worktree_index_kwargs(str(tmp_path))

        assert kwargs == {}

    @pytest.mark.asyncio
    async def test_unexpected_exception_degrades_and_warns_with_a_traceback(
        self, tmp_path, caplog,
    ):
        """The fail-safe catch lives here so no call site can forget it."""
        async def _boom(_project_root):
            raise RuntimeError('unclassified')

        with (
            caplog.at_level(logging.DEBUG, logger=self._LOGGER),
            patch.object(detector_module, 'worktree_index_for', _boom),
        ):
            kwargs = await detector_module.worktree_index_kwargs(str(tmp_path))

        assert kwargs == {}
        warnings = [
            r for r in caplog.records
            if r.name == self._LOGGER and r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1, f'expected one WARNING; got {warnings}'
        assert 'worktree_index_unavailable' in warnings[0].getMessage()
        assert warnings[0].exc_info is not None, (
            'an UNEXPECTED exception must carry its traceback — it is the only '
            'leg whose cause the message cannot name'
        )


# ---------------------------------------------------------------------------
# Task 3778 — the async surface and its new patch seam
# ---------------------------------------------------------------------------

class TestDetectorIsAsyncOverRunGit:
    """The detector's git probes are non-blocking, via `shared.git_async.run_git`.

    The measured defect: `detect_live_workflow` shelled out with blocking
    `subprocess.run` while being fanned out across every active task from
    inside a coroutine, pinning the event loop for 15-43 s at a time.

    Two properties are pinned here. (1) The public entry points are coroutine
    functions, so a caller physically cannot invoke them without an `await`.
    (2) `run_git` is bound as an attribute of the detector MODULE — a bare-name
    import, not a qualified `shared.git_async.run_git` call — which is what
    makes `patch.object(detector_module, 'run_git', ...)` the single seam
    intercepting every git call the detector can make. That binding is load
    bearing for the ~90 canned-response tests migrated onto it.
    """

    _NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    @staticmethod
    def _recording_run_git(calls: list):
        """A `run_git` fake recording every invocation; reports no signals."""
        from shared.git_async import GitResult

        async def fake(cmd, cwd=None, *, input_text=None, timeout=None):
            calls.append({'cmd': list(cmd), 'timeout': timeout})
            return GitResult(returncode=1, stdout='', stderr='')

        return fake

    # ----- (a) the surface is async -----

    def test_public_entry_points_are_coroutine_functions(self):
        import inspect

        assert inspect.iscoroutinefunction(detector_module.detect_live_workflow), (
            'detect_live_workflow must be async — a sync detector shelling out to '
            'git is the event-loop stall task 3778 exists to fix'
        )
        assert inspect.iscoroutinefunction(detector_module.is_workflow_live_for_task)

    def test_probe_helpers_are_coroutine_functions(self):
        import inspect

        for name in (
            '_check_worktree_registered',
            '_check_recent_commit',
            '_branch_own_commit_count',
            'worktree_index_for',
        ):
            fn = getattr(detector_module, name)
            assert inspect.iscoroutinefunction(fn), f'{name} still blocks the loop'

    # ----- (b) every git call goes through the module-bound run_git -----

    @pytest.mark.asyncio
    async def test_all_probes_route_through_module_bound_run_git(self, tmp_path):
        """No `subprocess.run` survives anywhere under a detect call."""
        calls: list = []
        with (
            patch.object(detector_module, 'run_git', self._recording_run_git(calls)),
            patch('subprocess.run') as blocking,
        ):
            await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert not blocking.called, (
            'the detector still reaches blocking subprocess.run — '
            f'{blocking.call_args_list}'
        )
        assert calls, 'no git call was routed through run_git at all'
        # Match on argv ELEMENTS, never a substring of the joined command: the
        # project_root is a tmp_path whose name can itself contain 'worktree'.
        assert any('--porcelain' in c['cmd'] for c in calls), calls

    @pytest.mark.asyncio
    async def test_every_call_carries_the_per_call_git_timeout(self, tmp_path):
        """(d) `_GIT_TIMEOUT` is still applied per call, not dropped in the move.

        `run_git` degrades a timeout into a fail-open result, but only when it
        is given one; an un-timed-out probe can hang the caller forever.
        """
        calls: list = []
        with patch.object(detector_module, 'run_git', self._recording_run_git(calls)):
            await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert calls
        assert all(c['timeout'] == detector_module._GIT_TIMEOUT for c in calls), (
            f'expected every probe to pass timeout={detector_module._GIT_TIMEOUT}; '
            f'got {[c["timeout"] for c in calls]}'
        )

    # ----- (c) the fail-open contract survives the seam change -----

    @pytest.mark.asyncio
    async def test_run_git_raising_oserror_is_fail_safe(self, tmp_path):
        """`run_git` propagates OSError (git binary missing); the detector absorbs it."""
        async def boom(cmd, cwd=None, *, input_text=None, timeout=None):
            raise OSError('git: command not found')

        with patch.object(detector_module, 'run_git', boom):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.is_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False

    @pytest.mark.asyncio
    async def test_timed_out_result_is_fail_safe(self, tmp_path):
        """A timeout is RETURNED by run_git, not raised — it must read as no signal."""
        from shared.git_async import TIMEOUT_RETURNCODE, GitResult

        async def timed_out(cmd, cwd=None, *, input_text=None, timeout=None):
            return GitResult(
                returncode=TIMEOUT_RETURNCODE, stdout='', stderr='timed out',
                timed_out=True,
            )

        with patch.object(detector_module, 'run_git', timed_out):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.is_live is False
        assert result.worktree_registered is False
        assert result.recent_commit is False
        assert await detector_module.worktree_index_for(str(tmp_path)) is None

    @pytest.mark.asyncio
    async def test_nonzero_returncode_is_fail_safe(self, tmp_path):
        from shared.git_async import GitResult

        async def rc1(cmd, cwd=None, *, input_text=None, timeout=None):
            return GitResult(returncode=1, stdout='', stderr='fatal: not a git repo')

        with patch.object(detector_module, 'run_git', rc1):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.is_live is False
        assert await detector_module.worktree_index_for(str(tmp_path)) is None

    @pytest.mark.asyncio
    async def test_unparseable_stdout_is_fail_safe(self, tmp_path):
        """rc==0 with garbage output must not fabricate a signal."""
        from shared.git_async import GitResult

        async def garbage(cmd, cwd=None, *, input_text=None, timeout=None):
            return GitResult(returncode=0, stdout='not-a-timestamp', stderr='')

        with patch.object(detector_module, 'run_git', garbage):
            result = await detect_live_workflow(_TASK_ID, str(tmp_path), now=self._NOW)

        assert result.recent_commit is False
        assert result.last_commit_at is None

    # ----- (e) the step-6 hoist still short-circuits on the new seam -----

    @pytest.mark.asyncio
    async def test_injected_worktree_index_still_skips_the_probe(self, tmp_path):
        """The task-3778 hoist must survive the async conversion."""
        calls: list = []
        with patch.object(detector_module, 'run_git', self._recording_run_git(calls)):
            result = await detect_live_workflow(
                _TASK_ID, str(tmp_path), now=self._NOW,
                worktree_index={f'refs/heads/{_BRANCH}': False},
            )

        assert result.worktree_registered is True
        # Element match, not substring: tmp_path's own name contains 'worktree'.
        assert not any('--porcelain' in c['cmd'] for c in calls), (
            f'hoisted index was ignored — worktree list still probed: {calls}'
        )


class TestAsyncRunGitAdapter:
    """The migration adapter itself is load-bearing, so it is tested.

    ~90 tests are re-pointed at `run_git` through `_as_async_run_git`. If the
    adapter silently mistranslated a canned response, those tests would keep
    passing while asserting against behaviour the real helper never produces.
    """

    @pytest.mark.asyncio
    async def test_completed_process_becomes_a_git_result(self):
        def side_effect(args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout='  out\n', stderr=' err ',
            )

        result = await _as_async_run_git(side_effect)(['git', 'status'])

        assert result.returncode == 0
        assert result.stdout == 'out', 'run_git strips stdout; the adapter must too'
        assert result.stderr == 'err'
        assert result.timed_out is False
        assert result.ok is True

    @pytest.mark.asyncio
    async def test_timeout_expired_is_converted_not_raised(self):
        """`subprocess.run` raises on timeout; `run_git` returns a flagged result."""
        def side_effect(args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=args, timeout=10)

        result = await _as_async_run_git(side_effect)(['git', 'log'], timeout=10)

        assert result.timed_out is True
        assert result.returncode != 0
        assert result.ok is False

    @pytest.mark.asyncio
    async def test_bare_exception_side_effect_is_raised(self):
        """mock semantics: a bare exception instance means 'raise this'."""
        with pytest.raises(OSError, match='boom'):
            await _as_async_run_git(OSError('boom'))(['git', 'status'])

    @pytest.mark.asyncio
    async def test_bare_timeout_expired_instance_is_converted(self):
        result = await _as_async_run_git(
            subprocess.TimeoutExpired(cmd=['git'], timeout=10)
        )(['git', 'log'], timeout=10)

        assert result.timed_out is True

    @pytest.mark.asyncio
    async def test_argv_is_forwarded_to_the_side_effect(self):
        """Dispatching side_effects branch on argv, so it must arrive intact."""
        seen: list = []

        def side_effect(args, **kwargs):
            seen.append(args)
            return subprocess.CompletedProcess(args=args, returncode=0, stdout='', stderr='')

        await _as_async_run_git(side_effect)(['git', '-C', '/p', 'worktree', 'list'])

        assert seen == [['git', '-C', '/p', 'worktree', 'list']]
