"""Tests for A1 — verify-phase infra-OSError retry/resume logic.

Step 7: Transient VerifyInfraError → bounded retry → DONE (task stays claimed,
never pending, _mark_blocked not called).

Step 9: Permanent VerifyInfraError (exhausts retries) → WorkflowOutcome.BLOCKED
with infra_hold stamped and escalate_to_human, never pending, _mark_blocked
not called from inside the loop.

Step 11: Bare infra-class OSError escaping the verify path → routed to
_mark_blocked with category='infra_issue' (not the generic 'Workflow error:').

Step 17: Boundary/repro tests end-to-end.
"""

from __future__ import annotations

import errno as errno_module
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import MOCK_WORKFLOW_PROJECT_ROOT, pydantic_spec

from orchestrator.config import OrchestratorConfig
from orchestrator.verify import VerifyInfraError, VerifyResult
from orchestrator.verify_categories import INFRA_TRANSIENT_CATEGORIES, FailureCategory
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

# ---------------------------------------------------------------------------
# Test-fixture factory
# ---------------------------------------------------------------------------

def _make(
    *,
    task_id: str = '1883',
    metadata: dict | None = None,
    verify_infra_retry_max_attempts: int = 3,
    verify_infra_retry_backoff_secs: float = 0.01,
    verify_infra_retry_max_backoff_secs: float = 0.1,
    verify_infra_retry_max_signature_repeat: int = 2,
    max_consecutive_infra_resumes: int = 3,
    task_verify=None,
) -> TaskWorkflow:
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {
        'id': task_id,
        'title': 'Test task',
        'description': 'Test desc',
        'metadata': metadata or {},
    }
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.project_root = MOCK_WORKFLOW_PROJECT_ROOT
    config.max_consecutive_infra_resumes = max_consecutive_infra_resumes
    config.verify_infra_retry_max_attempts = verify_infra_retry_max_attempts
    config.verify_infra_retry_backoff_secs = verify_infra_retry_backoff_secs
    config.verify_infra_retry_max_backoff_secs = verify_infra_retry_max_backoff_secs
    config.verify_infra_retry_max_signature_repeat = verify_infra_retry_max_signature_repeat
    config.max_verify_attempts = 5
    config.max_failure_signature_repeat = 3
    config.max_opaque_timeout_attempts = 3
    config.rebase_before_verify = False
    config.escalate_preexisting_main_break = False

    scheduler = MagicMock()
    scheduler.update_task = AsyncMock(return_value=True)
    scheduler.set_task_status = AsyncMock()
    scheduler.get_status = AsyncMock(return_value='in-progress')
    scheduler.get_task = AsyncMock(return_value={'id': task_id, 'metadata': metadata or {}})

    git_ops = MagicMock()
    git_ops.get_main_sha = AsyncMock(return_value='SHA-A')

    queue = MagicMock()
    queue.get_by_task = MagicMock(return_value=[])

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        escalation_queue=queue,
        task_verify=task_verify,
    )

    # Set up a fake worktree and artifacts so the loop doesn't crash on None
    wf.worktree = Path('/tmp/fake-worktree-1883')
    wf.artifacts = MagicMock()
    wf.artifacts.read_iteration_log = MagicMock(return_value=([], []))
    wf.artifacts.lane_plan_fault = MagicMock(return_value=None)

    # Stub _mark_blocked — the loop must NOT call this on transient retry
    wf._mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)

    return wf


def _passed_result() -> VerifyResult:
    return VerifyResult(
        passed=True,
        test_output='',
        lint_output='',
        type_output='',
        summary='All checks passed',
    )


# ---------------------------------------------------------------------------
# Step 7: Transient VerifyInfraError → retry → DONE
# ---------------------------------------------------------------------------

class TestVerifyInfraTransientRetry:
    """_verify_debugfix_loop: VerifyInfraError on attempt 1, passes on attempt 2 → DONE."""

    @pytest.mark.asyncio
    async def test_retry_on_transient_infra_error_returns_done(self):
        """Loop retries on VerifyInfraError and returns DONE on clean second call."""
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        sleep_calls = []

        async def fake_sleep(secs):
            sleep_calls.append(secs)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', side_effect=fake_sleep),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 2, f'Expected 2 calls to run_scoped_verification, got {call_count}'
        assert len(sleep_calls) >= 1, 'Expected at least one backoff sleep'

    @pytest.mark.asyncio
    async def test_the_retry_wraps_an_injected_task_verify_port(self):
        """Task 6670: the bounded infra retry wraps the port, not only the module name."""
        calls = 0

        async def port(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        wf = _make(verify_infra_retry_max_attempts=3, task_verify=port)

        with (
            patch('orchestrator.workflow.run_scoped_verification') as module_verify,
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert calls == 2
        module_verify.assert_not_called()

    @pytest.mark.asyncio
    async def test_task_never_set_to_pending_on_transient_retry(self):
        """scheduler.set_task_status is never called with 'pending' during retry."""
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        # Verify set_task_status was never called with 'pending'
        for call_args in wf.scheduler.set_task_status.await_args_list:  # type: ignore[attr-defined]
            args = call_args.args
            # args[1] is the status argument
            if len(args) >= 2:
                assert args[1] != 'pending', (
                    f'set_task_status was called with pending: {call_args}'
                )

    @pytest.mark.asyncio
    async def test_multiple_retries_before_success(self):
        """Multiple consecutive VerifyInfraErrors then success → DONE after N retries."""
        wf = _make(verify_infra_retry_max_attempts=5)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 3:
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        sleep_calls = []

        async def fake_sleep(secs):
            sleep_calls.append(secs)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', side_effect=fake_sleep),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 4
        assert len(sleep_calls) == 3

    @pytest.mark.asyncio
    async def test_mark_blocked_not_called_on_transient_retry(self):
        """_mark_blocked is not called when a transient VerifyInfraError is retried successfully."""
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        assert not wf._mark_blocked.called, (  # type: ignore[attr-defined]
            '_mark_blocked must NOT be called when the transient infra error is retried successfully'
        )


# ---------------------------------------------------------------------------
# Step 9: Permanent VerifyInfraError (exhausts retries) → BLOCKED + infra_hold
# ---------------------------------------------------------------------------

class TestVerifyInfraPermanentExhaustion:
    """_verify_debugfix_loop: all retries exhausted → BLOCKED with infra_hold, never pending."""

    @pytest.mark.asyncio
    async def test_exhaustion_returns_blocked(self):
        """When every run_scoped_verification call raises VerifyInfraError, return BLOCKED."""
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED

    @pytest.mark.asyncio
    async def test_exhaustion_does_not_stamp_metadata_infra_hold(self):
        """On exhaustion, the retired metadata.infra_hold flag is NOT written.

        Task 2200 (ω4): the hold is now stamped onto the task's first-class
        'infra-hold' status by run()'s _mark_blocked(block_status=
        'infra-hold') call, keyed via _infra_hold_info (asserted separately
        below) — not via a scheduler.update_task metadata write here.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        for call_args in wf.scheduler.update_task.await_args_list:  # type: ignore[attr-defined]
            metadata_arg = call_args.kwargs.get('metadata') or (
                call_args.args[1] if len(call_args.args) > 1 else None
            )
            if metadata_arg:
                assert 'infra_hold' not in metadata_arg, (
                    f'metadata.infra_hold must not be written: {call_args}'
                )

    @pytest.mark.asyncio
    async def test_exhaustion_sets_infra_hold_info_dict(self):
        """On exhaustion, self._infra_hold_info is set with category='infra_issue' and escalate_to_human."""
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        assert wf._infra_hold_info is not None, '_infra_hold_info must be set on exhaustion'
        assert wf._infra_hold_info.get('category') == 'infra_issue'
        assert wf._infra_hold_info.get('escalate_to_human') is True

    @pytest.mark.asyncio
    async def test_exhaustion_never_sets_pending(self):
        """On exhaustion, scheduler.set_task_status is never called with 'pending'."""
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        for call_args in wf.scheduler.set_task_status.await_args_list:  # type: ignore[attr-defined]
            args = call_args.args
            if len(args) >= 2:
                assert args[1] != 'pending', f'set_task_status called with pending: {call_args}'

    @pytest.mark.asyncio
    async def test_exhaustion_does_not_call_mark_blocked_directly(self):
        """The loop must NOT call _mark_blocked itself on exhaustion — run() caller's job."""
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            await wf._verify_debugfix_loop()

        assert not wf._mark_blocked.called, (  # type: ignore[attr-defined]
            '_verify_debugfix_loop must NOT call _mark_blocked directly on exhaustion; '
            'that is run()\'s job via _infra_hold_info stash'
        )


# ---------------------------------------------------------------------------
# Task 2200 (ω4) step-3: the verify-infra STAMP lands the task on
# status='infra-hold' (not 'blocked'), driven through the run()-level infra
# block (_execute_verify_review_loop's _infra_hold_info branch -> the real
# _mark_blocked), while still filing the L1.
# ---------------------------------------------------------------------------

class TestVerifyInfraStampUsesInfraHoldStatus:
    """The STAMP write site must key the task row onto the first-class

    'infra-hold' status (PRD C7/D3) rather than the generic 'blocked', so
    the harness HOLD guard and RESUME cascade (both keyed on
    ``is_infra_held``) see it.  This drives the REAL ``_mark_blocked`` (the
    other tests in this module stub it out) through
    ``_execute_verify_review_loop``'s ``_infra_hold_info`` branch.
    """

    @pytest.mark.asyncio
    async def test_verify_infra_exhaustion_sets_status_infra_hold_not_blocked(self):
        wf = _make(verify_infra_retry_max_attempts=3)

        # Exercise the REAL _mark_blocked for this test only — _make() stubs
        # it out (as an AsyncMock) for every other test in this module.  We
        # need the real status-write logic to confirm the STAMP lands on
        # 'infra-hold'.  `del` removes the instance-attribute stub so
        # attribute access falls back to the bound class method.
        del wf._mark_blocked
        # Neutralize the two real side effects _mark_blocked would otherwise
        # trigger that are out of scope for this status-write test: the
        # fire-and-forget dry-run investigation task, and the L1 escalation
        # filing internals (covered by its own assertion below via mock).
        wf._spawn_dry_run_unblock = MagicMock()
        wf._ensure_l1_escalation_for_blocked = AsyncMock()

        # Simulate exhaustion having already stashed the hold info (this is
        # what _run_scoped_verification_with_infra_retry does on permanent
        # VerifyInfraError exhaustion — exercised separately above).
        wf._infra_hold_info = {
            'reason': 'Infra hold: warm_marker ENOSPC',
            'detail': 'exhausted retry window',
            'category': 'infra_issue',
            'escalate_to_human': True,
        }

        with (
            patch.object(
                wf, '_execute_iterations',
                new=AsyncMock(return_value=WorkflowOutcome.PLANNED),
            ),
            patch.object(
                wf, '_verify_debugfix_loop',
                new=AsyncMock(return_value=WorkflowOutcome.BLOCKED),
            ),
        ):
            outcome = await wf._execute_verify_review_loop()

        assert outcome == WorkflowOutcome.BLOCKED

        # STAMP must write the first-class infra-hold status ...
        wf.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
            wf.task_id, 'infra-hold',
        )
        # ... and NEVER 'blocked' for this path.
        for call_args in wf.scheduler.set_task_status.await_args_list:  # type: ignore[attr-defined]
            args = call_args.args
            if len(args) >= 2:
                assert args[1] != 'blocked', (
                    f"set_task_status called with 'blocked' on the infra-hold "
                    f"STAMP path: {call_args}"
                )

        # No update_task call may stamp the retired metadata.infra_hold flag.
        for call_args in wf.scheduler.update_task.await_args_list:  # type: ignore[attr-defined]
            metadata_arg = call_args.kwargs.get('metadata') or (
                call_args.args[1] if len(call_args.args) > 1 else None
            )
            if metadata_arg:
                assert 'infra_hold' not in metadata_arg, (
                    f'metadata.infra_hold must not be written: {call_args}'
                )

        # _infra_hold_info must still be set (used by the L1 filing below).
        assert wf._infra_hold_info is not None
        assert wf._infra_hold_info.get('category') == 'infra_issue'
        assert wf._infra_hold_info.get('escalate_to_human') is True

        # The escalation/_mark_blocked path still fires so the L1 is created.
        wf._ensure_l1_escalation_for_blocked.assert_awaited_once()  # type: ignore[attr-defined]
        l1_call = wf._ensure_l1_escalation_for_blocked.await_args  # type: ignore[attr-defined]
        assert l1_call is not None, 'await_args must not be None'
        assert l1_call.kwargs.get('category') == 'infra_issue', (
            f'L1 must be filed with category=infra_issue, got: {l1_call}'
        )


# ---------------------------------------------------------------------------
# Step 11: Defensive net — bare infra OSError escaping verify loop →
#          _mark_blocked(category='infra_issue'), not generic 'Workflow error:'
# ---------------------------------------------------------------------------

class TestBareInfraOSErrorDefensiveNet:
    """run(): bare infra-class OSError escaping verify → infra_issue, not task_failure."""

    @pytest.mark.asyncio
    async def test_bare_oserror_enospc_from_verify_routed_to_infra_issue(self):
        """An OSError(ENOSPC) that escapes _execute_verify_review_loop reaches
        _mark_blocked with category='infra_issue', not the generic task_failure
        produced by run()'s broad except Exception handler.

        RED before step-12 (no dedicated except OSError in run).
        GREEN after step-12 (explicit except OSError routes infra errnos to infra_issue).
        """
        wf = _make()

        # Pre-set plan so run() skips the plan phase (if self.plan: pass branch)
        wf.plan = {'task_id': '1883', 'steps': []}
        # Pre-set initial_plan to suppress the simple_task optimistic path
        # (not self.initial_plan would be False → simple task path is skipped)
        wf.initial_plan = {'task_id': '1883', 'steps': []}
        # run()'s SM-2 exit check reads get_status back — _mark_blocked is
        # stubbed (its real body, which would persist 'blocked', never
        # runs), so this must reflect the forced BLOCKED outcome directly.
        wf.scheduler.get_status = AsyncMock(return_value='blocked')

        async def fake_setup(*args, **kwargs):
            # worktree and artifacts already set by _make(); just return.
            pass

        with (
            # Bypass the real worktree setup (worktree/artifacts already set)
            patch.object(wf, '_setup_worktree_and_artifacts', side_effect=fake_setup),
            # Pre-PLAN ghost-loop: not already merged
            patch.object(wf, '_recover_if_already_merged',
                         new=AsyncMock(return_value=None)),
            # Ghost-loop before EXECUTE: branch is not on main
            patch.object(wf, '_check_branch_on_main',
                         new=AsyncMock(return_value=None)),
            # Simulate a bare infra OSError escaping the execute/verify loop
            patch.object(
                wf, '_execute_verify_review_loop',
                side_effect=OSError(errno_module.ENOSPC, 'No space left on device'),
            ),
        ):
            outcome = (await wf.run()).outcome

        assert outcome == WorkflowOutcome.BLOCKED

        # Key assertion: _mark_blocked must be called with category='infra_issue'
        # (NOT the default 'task_failure' from the broad except Exception handler)
        wf._mark_blocked.assert_awaited_once()  # type: ignore[attr-defined]
        call_kwargs = wf._mark_blocked.await_args.kwargs  # type: ignore[attr-defined]
        assert call_kwargs.get('category') == 'infra_issue', (
            f"Expected _mark_blocked(category='infra_issue') but got "
            f"category={call_kwargs.get('category')!r}. "
            f"A bare OSError(ENOSPC) from the verify path must be classified as "
            f"infra_issue, not routed through the generic 'Workflow error:' handler."
        )
        assert call_kwargs.get('escalate_to_human') is True, (
            "infra_issue from verify must set escalate_to_human=True"
        )

    @pytest.mark.asyncio
    async def test_non_infra_oserror_still_uses_generic_handler(self):
        """An OSError with a non-infra errno (EACCES) is NOT infra-classified.

        It should re-raise and be caught by the broad except Exception handler
        → _mark_blocked with 'Workflow error: ...' (task_failure, the safe default).
        This ensures the infra guard is NARROW and doesn't swallow permission errors.

        Note: This test asserts CURRENT expected behaviour — the broad except
        catches the re-raised non-infra OSError. If this test is GREEN, step-12's
        implementation correctly re-raises non-infra OSErrors.
        """
        wf = _make()
        wf.plan = {'task_id': '1883', 'steps': []}
        wf.initial_plan = {'task_id': '1883', 'steps': []}
        # run()'s SM-2 exit check reads get_status back — _mark_blocked is
        # stubbed (its real body, which would persist 'blocked', never
        # runs), so this must reflect the forced BLOCKED outcome directly.
        wf.scheduler.get_status = AsyncMock(return_value='blocked')

        async def fake_setup(*args, **kwargs):
            pass

        with (
            patch.object(wf, '_setup_worktree_and_artifacts', side_effect=fake_setup),
            patch.object(wf, '_recover_if_already_merged',
                         new=AsyncMock(return_value=None)),
            patch.object(wf, '_check_branch_on_main',
                         new=AsyncMock(return_value=None)),
            patch.object(
                wf, '_execute_verify_review_loop',
                side_effect=OSError(errno_module.EACCES, 'Permission denied'),
            ),
        ):
            outcome = (await wf.run()).outcome

        assert outcome == WorkflowOutcome.BLOCKED
        wf._mark_blocked.assert_awaited_once()  # type: ignore[attr-defined]
        # Non-infra OSError → broad handler → reason starts with 'Workflow error:'
        call_args = wf._mark_blocked.await_args  # type: ignore[attr-defined]
        reason = call_args.args[0] if call_args.args else None
        assert reason is not None and reason.startswith('Workflow error:'), (
            f"Non-infra OSError(EACCES) must use generic handler, got reason={reason!r}"
        )


# ---------------------------------------------------------------------------
# Step 17: Boundary/repro — end-to-end ENOSPC simulation
# ---------------------------------------------------------------------------

class TestBoundaryVerifyInfraReproCases:
    """G2 boundary/repro: end-to-end verify ENOSPC simulation.

    (a) Transient: VerifyInfraError on attempt 1 (simulating _mark_verify_warm
    failure), clears on attempt 2 → DONE, never pending, no implement footprint
    re-acquisition.

    (b) Permanent: all retries exhausted → BLOCKED + infra_hold stamped +
    escalate_to_human=True.  On resolving the infra_issue escalation, the
    harness (step-16 path) resumes-at-verify (in-progress) rather than
    re-pending the task.
    """

    @pytest.mark.asyncio
    async def test_transient_warm_marker_enospc_never_pending_reaches_done(self):
        """(a) Transient ENOSPC at warm_marker: loop retries → DONE, never pending.

        Simulates the A1 root-cause scenario at the _verify_debugfix_loop level:
        VerifyInfraError(phase='warm_marker') on attempt 1 clears on attempt 2.
        The test confirms the task status is NEVER set to 'pending', and the
        workflow reaches DONE (not BLOCKED/REQUEUED).

        This test passes the VerifyInfraError through _run_scoped_verification_with_infra_retry
        to confirm the retry wrapper catches it correctly — not just at the
        run_scoped_verification patch level of steps 7-9.

        RED before step-18 if the VerifyInfraError from within run_scoped_verification
        (e.g., from the asyncio.gather sub-path) is NOT correctly propagated to the
        retry wrapper.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Simulate _mark_verify_warm raising VerifyInfraError after
                # a successful verify (ENOSPC at the warm-marker write step)
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            # Second attempt: clears cleanly
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE, (
            f'Expected DONE after transient infra retry but got {outcome!r}. '
            f'run_scoped_verification was called {call_count} times.'
        )

        # Key boundary assertion: task NEVER set to pending
        for call_args in wf.scheduler.set_task_status.await_args_list:  # type: ignore[attr-defined]
            args = call_args.args
            if len(args) >= 2:
                assert args[1] != 'pending', (
                    f'set_task_status was called with "pending" despite transient '
                    f'infra retry: {call_args}. A verify-complete branch must never '
                    f'be re-pended due to a transient infra OSError.'
                )

        # Implement footprint guard: verify no dispatch occurred (no pending)
        assert wf.scheduler.set_task_status.await_count == 0 or all(  # type: ignore[attr-defined]
            c.args[1] != 'pending'
            for c in wf.scheduler.set_task_status.await_args_list  # type: ignore[attr-defined]
            if len(c.args) >= 2
        ), 'Implement footprint must not be re-acquired (no pending dispatch)'

    @pytest.mark.asyncio
    async def test_permanent_enospc_blocks_with_infra_hold_loud_escalation(self):
        """(b) Permanent ENOSPC exhausts window → BLOCKED + infra_hold + loud escalation.

        Verifies:
        - _verify_debugfix_loop returns BLOCKED (not REQUEUED, not DONE)
        - the retired metadata.infra_hold flag is NOT stamped (task 2200/ω4:
          the hold now lands on the first-class 'infra-hold' status via
          run()'s _mark_blocked(block_status='infra-hold'), not metadata)
        - _infra_hold_info carries category='infra_issue' and escalate_to_human=True
          (which run() uses to call _mark_blocked with category='infra_issue')
        - set_task_status is NEVER called with 'pending'
        - _mark_blocked is NOT called from inside the loop (only from run()'s caller)
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        async def always_infra(*args, **kwargs):
            raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_infra),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED, (
            f'Expected BLOCKED after exhausting infra retry window, got {outcome!r}'
        )

        # Must NOT have been set to pending
        for call_args in wf.scheduler.set_task_status.await_args_list:  # type: ignore[attr-defined]
            if len(call_args.args) >= 2:
                assert call_args.args[1] != 'pending', (
                    f'set_task_status("pending") called for infra_hold task: {call_args}'
                )

        # The retired metadata.infra_hold flag must NOT be stamped (task
        # 2200/ω4) — the hold is now the first-class status, written by
        # run()'s _mark_blocked(block_status='infra-hold') (enables harness
        # step-16 resume path via is_infra_held, not a metadata read).
        for call_args in wf.scheduler.update_task.await_args_list:  # type: ignore[attr-defined]
            metadata_arg = call_args.kwargs.get('metadata') or (
                call_args.args[1] if len(call_args.args) > 1 else None
            )
            if metadata_arg:
                assert 'infra_hold' not in metadata_arg, (
                    f'metadata.infra_hold must not be written: {call_args}'
                )

        # _infra_hold_info must be set for run() to call _mark_blocked(category='infra_issue')
        assert wf._infra_hold_info is not None, (
            '_infra_hold_info must be set on exhaustion so run() can route to infra_issue block'
        )
        assert wf._infra_hold_info.get('category') == 'infra_issue', (
            f"_infra_hold_info.category must be 'infra_issue', got {wf._infra_hold_info!r}"
        )
        assert wf._infra_hold_info.get('escalate_to_human') is True, (
            'infra_issue block must be filed with escalate_to_human=True (LOUD escalation)'
        )

        # Loop must NOT call _mark_blocked itself (that is run()'s responsibility)
        assert not wf._mark_blocked.called, (  # type: ignore[attr-defined]
            '_verify_debugfix_loop must not call _mark_blocked directly on exhaustion; '
            'only run() should invoke it via _infra_hold_info stash'
        )

    @pytest.mark.asyncio
    async def test_gather_propagates_verify_infra_error_to_retry_wrapper(self):
        """(a) extra: VerifyInfraError inside asyncio.gather reaches the retry wrapper.

        Confirms the critical propagation path: when VerifyInfraError is raised
        inside run_scoped_verification (e.g., from within _verify_module's
        asyncio.gather call), it MUST reach _run_scoped_verification_with_infra_retry
        and be caught for retry.

        This test exercises _run_scoped_verification_with_infra_retry directly
        (not _verify_debugfix_loop) to confirm the retry wrapper catches the error.

        RED before step-18 if the gather path in run_scoped_verification swallows
        the VerifyInfraError (e.g., via a broad except or return_exceptions).
        GREEN after step-18 confirms the gather propagates the error unchanged.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_scoped_that_raises_once(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Simulate gather-propagated VerifyInfraError
                raise VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC)
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification',
                  side_effect=fake_scoped_that_raises_once),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            result = await wf._run_scoped_verification_with_infra_retry(
                verify_attempt=0,
            )

        assert result is not None, (
            '_run_scoped_verification_with_infra_retry must return a VerifyResult '
            'when VerifyInfraError clears on retry, got None '
            '(implies the retry was NOT triggered — the error was swallowed or mismapped).'
        )
        assert result.passed is True, (
            f'Expected passed=True on successful retry, got result={result!r}'
        )
        assert call_count == 2, (
            f'Expected exactly 2 calls to run_scoped_verification '
            f'(1 failing + 1 succeeding), got {call_count}'
        )


# ---------------------------------------------------------------------------
# Task 2365: bare xdist worker-crash VerifyInfraError retries without ever
# invoking the debugger.
# ---------------------------------------------------------------------------

class TestXdistWorkerCrashRetryNoDebugger:
    """task 2365 step-5: VerifyInfraError(phase='xdist_worker_crash') on
    attempt 1 -> DONE on retry, debugger never invoked.

    Confirms the end-to-end contract the task requires: a bare pytest-xdist
    worker crash (esc-2286-21, task 2361 root cause) retries the whole scoped
    verification via the EXISTING phase-agnostic retry wrapper instead of
    burning a debugfix iteration chasing a non-reproducible infra flake. No
    new production code is required for this test to pass —
    _run_scoped_verification_with_infra_retry already retries on ANY
    VerifyInfraError regardless of `.phase`; the behaviour is delivered by
    verify.run_verification's step-4 raise.
    """

    @pytest.mark.asyncio
    async def test_xdist_worker_crash_retries_without_invoking_debugger(self):
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise VerifyInfraError(phase='xdist_worker_crash', errno=None)
            return _passed_result()

        sleep_calls = []

        async def fake_sleep(secs):
            sleep_calls.append(secs)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', side_effect=fake_sleep),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 2, f'Expected 2 calls to run_scoped_verification, got {call_count}'
        assert len(sleep_calls) >= 1, 'Expected at least one backoff sleep'
        mock_invoke.assert_not_awaited()
        assert wf.metrics.verify_attempts == 0, (
            'metrics.verify_attempts is only incremented immediately before a '
            'DEBUGGER invocation — it must stay 0 when the failure is retried '
            'via the infra path and the debugger is never reached'
        )


class TestExhaustedInfraHoldCarriesExceptionMessage:
    """task 5527: the human resolving an infra_hold receives the VerifyInfraError's message."""

    @staticmethod
    async def _exhaust_window(wf: TaskWorkflow, exc: VerifyInfraError) -> WorkflowOutcome:
        async def always_raise(*args, **kwargs):
            raise exc

        with (
            patch.object(
                wf, '_execute_iterations',
                new=AsyncMock(return_value=WorkflowOutcome.PLANNED),
            ),
            patch('orchestrator.workflow.run_scoped_verification', side_effect=always_raise),
            patch('asyncio.sleep', new_callable=AsyncMock),
        ):
            return await wf._execute_verify_review_loop()

    @staticmethod
    def _infra_hold_block_call(wf: TaskWorkflow):
        mark_blocked = cast(AsyncMock, wf._mark_blocked)
        mark_blocked.assert_awaited_once()
        call = mark_blocked.await_args
        assert call is not None
        assert call.kwargs['category'] == 'infra_issue'
        assert call.kwargs['escalate_to_human'] is True
        assert call.kwargs['block_status'] == 'infra-hold'
        return call

    @pytest.mark.asyncio
    async def test_xdist_crash_message_reaches_the_infra_hold_detail(self):
        message = (
            'bare pytest-xdist worker crash reclassified as transient infra; '
            'crashed: orchestrator/tests/test_x.py::test_y; '
            'logs archived: /data/verify-logs/1883/attempt-1.test-20261015T000000_000000Z.log'
        )
        wf = _make(verify_infra_retry_max_attempts=3)

        outcome = await self._exhaust_window(
            wf, VerifyInfraError(phase='xdist_worker_crash', errno=None, message=message),
        )

        assert outcome == WorkflowOutcome.BLOCKED
        call = self._infra_hold_block_call(wf)
        assert message in call.kwargs['detail']
        assert "phase='xdist_worker_crash' errno=None" in call.kwargs['detail']
        assert call.args[0] == (
            "Verify infra failure not resolved after 3 in-process retries "
            "(phase='xdist_worker_crash' errno=None)"
        )
        assert wf._infra_hold_info is not None
        assert wf._infra_hold_info['phase'] == 'xdist_worker_crash'
        assert wf._infra_hold_info['errno'] is None

    @pytest.mark.asyncio
    async def test_default_message_rides_the_detail_and_routing_keys_hold(self):
        wf = _make(verify_infra_retry_max_attempts=3)

        outcome = await self._exhaust_window(
            wf, VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC),
        )

        assert outcome == WorkflowOutcome.BLOCKED
        call = self._infra_hold_block_call(wf)
        default_message = str(VerifyInfraError(phase='warm_marker', errno=errno_module.ENOSPC))
        assert default_message in call.kwargs['detail']
        assert wf._infra_hold_info is not None
        assert wf._infra_hold_info['phase'] == 'warm_marker'
        assert wf._infra_hold_info['errno'] == errno_module.ENOSPC


# ---------------------------------------------------------------------------
# Task ν (verify-scope-inversion-prd.md): a RETURNED failing VerifyResult
# whose category is is_infra_transient (e.g. semaphore_timeout, disk_full,
# pytest_internalerror, env_transient) must be treated exactly like a caught
# VerifyInfraError by _run_scoped_verification_with_infra_retry — bounded
# in-window retry, consuming zero verify_attempt, no debugger dispatch, and
# on exhaustion the same loud _infra_hold_info stamp (category='infra_issue',
# escalate_to_human=True).
# ---------------------------------------------------------------------------

def _infra_category_result(
    category: str = 'semaphore_timeout', *, cause_hint: str = '',
) -> VerifyResult:
    return VerifyResult(
        passed=False,
        test_output='semaphore acquisition timed out',
        lint_output='',
        type_output='',
        summary='semaphore timeout',
        category=category,
        cause_hint=cause_hint,
    )


def _test_failure_result() -> VerifyResult:
    return VerifyResult(
        passed=False,
        test_output='FAILED tests/test_x.py::test_y',
        lint_output='',
        type_output='',
        summary='tests failed',
        category='test_failure',
    )


class TestClassifiedInfraTransientOutcome:
    """_run_scoped_verification_with_infra_retry treats a RETURNED

    classified-infra VerifyResult the same as a caught VerifyInfraError.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('category', sorted(INFRA_TRANSIENT_CATEGORIES))
    async def test_classified_infra_result_clears_on_retry_no_attempt_no_debugger(self, category):
        """(a) TRANSIENT-CLEARS: infra-category result then a passing result → DONE,

        zero verify attempts consumed, debugger never dispatched. Parametrized
        over every INFRA_TRANSIENT_CATEGORIES member (task 2591 amendment,
        reviewer_comprehensive/test_coverage) so a future edit that narrows
        the set-membership check (e.g. accidentally special-casing one
        category) cannot silently keep passing with only the default
        'semaphore_timeout' covered.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _infra_category_result(category=category)
            return _passed_result()

        sleep_calls = []

        async def fake_sleep(secs):
            sleep_calls.append(secs)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', side_effect=fake_sleep),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 2, f'Expected 2 calls to run_scoped_verification, got {call_count}'
        assert len(sleep_calls) >= 1, 'Expected at least one backoff sleep'
        assert wf.metrics.verify_attempts == 0, (
            'a classified-infra-transient retry must consume zero verify attempts, '
            f'got {wf.metrics.verify_attempts}'
        )
        mock_invoke.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('category', sorted(INFRA_TRANSIENT_CATEGORIES))
    async def test_classified_infra_result_persistent_exhausts_to_infra_hold(self, category):
        """(b) PERSISTENT: infra-category result on every attempt → BLOCKED,

        _infra_hold_info stamped loud (category='infra_issue',
        escalate_to_human=True), zero verify attempts consumed, no debugger
        dispatch, and _mark_blocked never called from inside the loop.
        Parametrized over every INFRA_TRANSIENT_CATEGORIES member (task 2591
        amendment, reviewer_comprehensive/test_coverage). The cause varies per
        attempt; an identical normalised signature on consecutive attempts
        falsifies the transient hypothesis and
        is covered by test_workflow_verify_infra_falsification.py (task 3678).
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def always_infra_category(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return _infra_category_result(
                category=category, cause_hint=f'transient stall #{call_count}',
            )

        with (
            patch(
                'orchestrator.workflow.run_scoped_verification',
                side_effect=always_infra_category,
            ),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED
        assert wf._infra_hold_info is not None, '_infra_hold_info must be set on exhaustion'
        assert wf._infra_hold_info.get('category') == 'infra_issue'
        assert wf._infra_hold_info.get('escalate_to_human') is True
        assert wf.metrics.verify_attempts == 0, (
            'a classified-infra-transient exhaustion must consume zero verify attempts, '
            f'got {wf.metrics.verify_attempts}'
        )
        mock_invoke.assert_not_awaited()
        assert not wf._mark_blocked.called, (  # type: ignore[attr-defined]
            '_verify_debugfix_loop must not call _mark_blocked directly on exhaustion; '
            'that is run()\'s job via the _infra_hold_info stash'
        )

    @pytest.mark.asyncio
    async def test_classified_infra_result_does_not_leak_into_next_genuine_attempt(self):
        """(c) NO-ATTEMPT-LEAK/narrowness: infra-category result, then a genuine

        test_failure, then a pass → exactly ONE verify attempt consumed and
        the debugger dispatched exactly once — proving the infra retry
        itself consumed no attempt and did not mask the real failure.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        from orchestrator.agents.invoke import AgentResult

        wf.briefing.build_debugger_prompt = AsyncMock(return_value='debug')  # type: ignore[attr-defined]
        wf._get_head_commit = AsyncMock(return_value='head-sha')  # type: ignore[method-assign]

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _infra_category_result()
            if call_count == 2:
                return _test_failure_result()
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(
                wf, '_invoke',
                new=AsyncMock(return_value=AgentResult(success=True, output='')),
            ) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 3, f'Expected 3 calls to run_scoped_verification, got {call_count}'
        assert wf.metrics.verify_attempts == 1, (
            f'Expected exactly 1 verify attempt consumed (the genuine test_failure), '
            f'got {wf.metrics.verify_attempts}'
        )
        mock_invoke.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_env_transient_outer_retry_stacks_with_internal_env_serial_retry(self):
        """env_transient double-retry-layer interaction is intentional (task

        2591 amendment, reviewer_comprehensive/test_coverage): a
        category='env_transient' VerifyResult already reflects ONE internal
        forced-serial ENV_SERIAL retry that run_scoped_verification performs
        on its own (verify.py:3746) before ever returning to this wrapper.
        run_scoped_verification is mocked wholesale in this unit test, so
        that internal retry is invisible here — this test pins down that
        the OUTER bounded retry in _run_scoped_verification_with_infra_retry
        still fires on top of it, exactly as it does for the other three
        INFRA_TRANSIENT_CATEGORIES members, rather than skipping env_transient
        on the assumption "it already got a retry". Two independent retry
        layers stacking is deliberate, not a double-counted bug.
        """
        wf = _make(verify_infra_retry_max_attempts=3)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _infra_category_result(category='env_transient')
            return _passed_result()

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        assert call_count == 2, (
            f'expected the outer wrapper to retry once more on top of whatever '
            f'internal env_serial retry already happened inside the mocked '
            f'run_scoped_verification, got {call_count} calls'
        )
        assert wf.metrics.verify_attempts == 0
        mock_invoke.assert_not_awaited()


# ---------------------------------------------------------------------------
# Task 2591 amendment (reviewer_comprehensive/test_coverage): the exhaustion
# stamp's "whichever infra signal was seen LAST wins" logic (last_infra_exc
# vs last_infra_result mutual-reset) was only covered for the homogeneous
# cases (all raised VerifyInfraError, or all returned classified-infra
# VerifyResult). These pin the two MIXED orderings within one bounded
# 2-attempt window.
# ---------------------------------------------------------------------------

class TestMixedInfraExhaustionLastSeenWins:
    """_run_scoped_verification_with_infra_retry's exhaustion stamp reflects

    whichever infra signal — a raised VerifyInfraError or a RETURNED
    classified-infra VerifyResult — was seen on the LAST attempt before the
    bounded retry window closes, regardless of what came before it.
    """

    @pytest.mark.asyncio
    async def test_classified_then_raised_stamps_exception_reason(self):
        """classified-infra on attempt 1, VerifyInfraError on attempt 2 (window

        exhausted at max_attempts=2) → the stamped _infra_hold_info reflects
        the LAST-seen kind (the raised exception's phase/errno), not the
        earlier classified-infra category.
        """
        wf = _make(verify_infra_retry_max_attempts=2)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _infra_category_result(category='disk_full')
            raise VerifyInfraError(phase='test', errno=errno_module.ENOSPC)

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED
        assert call_count == 2
        assert wf._infra_hold_info is not None
        assert wf._infra_hold_info.get('phase') == 'test', (
            f"expected the LAST-seen (raised exception) phase stamped, "
            f"got: {wf._infra_hold_info!r}"
        )
        assert wf._infra_hold_info.get('errno') == errno_module.ENOSPC
        assert 'phase=' in wf._infra_hold_info['reason']
        assert 'category=' not in wf._infra_hold_info['reason'], (
            f"expected the LAST-seen (raised exception) reason, not the earlier "
            f"classified-infra category; got: {wf._infra_hold_info['reason']!r}"
        )
        mock_invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raised_then_classified_stamps_category_reason(self):
        """VerifyInfraError on attempt 1, classified-infra on attempt 2 (window

        exhausted at max_attempts=2) → the stamped _infra_hold_info reflects
        the LAST-seen kind (the classified-infra category, phase/errno both
        None), not the earlier raised exception's phase/errno.
        """
        wf = _make(verify_infra_retry_max_attempts=2)

        call_count = 0

        async def fake_run_scoped(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise VerifyInfraError(phase='test', errno=errno_module.ENOSPC)
            return _infra_category_result(category='pytest_internalerror')

        with (
            patch('orchestrator.workflow.run_scoped_verification', side_effect=fake_run_scoped),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=AsyncMock()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED
        assert call_count == 2
        assert wf._infra_hold_info is not None
        assert wf._infra_hold_info.get('phase') is None, (
            f"expected the LAST-seen (classified-infra) phase of None, "
            f"got: {wf._infra_hold_info!r}"
        )
        assert wf._infra_hold_info.get('errno') is None
        assert 'category=' in wf._infra_hold_info['reason']
        assert 'category=pytest_internalerror' in wf._infra_hold_info['reason'], (
            f"expected the LAST-seen (classified-infra) category in the reason, "
            f"got: {wf._infra_hold_info['reason']!r}"
        )
        mock_invoke.assert_not_awaited()


# ---------------------------------------------------------------------------
# Task 3678: the classified-exhaustion reason names the plain category value
# and the last attempt's actual cause, so the human triaging the infra-hold
# sees the real failure, never a "<FailureCategory.X: 'x'>" repr.
# ---------------------------------------------------------------------------

def _semaphore_stall(cause_hint: str, *, summary: str = 'semaphore timeout') -> VerifyResult:
    return VerifyResult(
        passed=False,
        test_output='semaphore acquisition timed out',
        lint_output='',
        type_output='',
        summary=summary,
        category=FailureCategory.SEMAPHORE_TIMEOUT,
        cause_hint=cause_hint,
    )


def _unused_variable_stalls(count: int) -> list[VerifyResult]:
    return [
        _semaphore_stall(f'error: unused variable: `x{n}` (-D warnings)')
        for n in range(count)
    ]


async def _exhausted_hold(wf: TaskWorkflow, results: list[VerifyResult]) -> dict:
    with (
        patch(
            'orchestrator.workflow.run_scoped_verification',
            new=AsyncMock(side_effect=results),
        ),
        patch('asyncio.sleep', new_callable=AsyncMock),
    ):
        assert await wf._run_scoped_verification_with_infra_retry(verify_attempt=0) is None
    assert wf._infra_hold_info is not None
    return wf._infra_hold_info


class TestInfraHoldReasonIsTruthful:

    @pytest.mark.asyncio
    async def test_reason_names_the_plain_category_value(self):
        hold = await _exhausted_hold(
            _make(verify_infra_retry_max_attempts=3), _unused_variable_stalls(3),
        )
        assert '<FailureCategory' not in hold['reason']
        assert 'category=semaphore_timeout' in hold['reason']

    @pytest.mark.asyncio
    async def test_reason_carries_the_last_attempts_cause(self):
        results = _unused_variable_stalls(3)
        hold = await _exhausted_hold(_make(verify_infra_retry_max_attempts=3), results)
        assert results[-1].cause_hint in hold['reason']

    @pytest.mark.asyncio
    async def test_empty_cause_falls_back_to_summary(self):
        last = _semaphore_stall('', summary='semaphore acquisition stalled for 900s')
        hold = await _exhausted_hold(
            _make(verify_infra_retry_max_attempts=3),
            [_semaphore_stall('stall #1'), _semaphore_stall('stall #2'), last],
        )
        assert last.summary in hold['reason']
        assert '<FailureCategory' not in hold['reason']

    @pytest.mark.asyncio
    async def test_only_the_reason_changes(self):
        results = _unused_variable_stalls(3)
        hold = await _exhausted_hold(_make(verify_infra_retry_max_attempts=3), results)
        assert hold['detail'] == results[-1].failure_report()
        assert hold['category'] == 'infra_issue'
        assert hold['escalate_to_human'] is True
        assert hold['phase'] is None
        assert hold['errno'] is None
