"""The verify infra-retry wrapper once the transient hypothesis is falsified.

``TaskWorkflow._run_scoped_verification_with_infra_retry`` retries a RETURNED
classified-infra-transient ``VerifyResult`` inside a bounded window (task ν).
A genuine transient essentially never repeats byte-identically, so once
``verify_infra_retry_max_signature_repeat`` consecutive attempts return the same
``(category, normalised cause_hint)`` signature the wrapper hands the result to
``_verify_debugfix_loop``'s normal routing instead of burning the rest of the
window into an infra-hold nobody can act on (task 3678). Verdict-indeterminate
categories keep the full window: their label is structural, not text-derived.
"""

from __future__ import annotations

import errno
from unittest.mock import AsyncMock, patch

import pytest
from test_workflow_verify_infra_resume import _infra_category_result, _make

from orchestrator.agents.invoke import AgentResult
from orchestrator.verify import VerifyInfraError, VerifyResult
from orchestrator.verify_categories import (
    INDETERMINATE_VERDICT_CATEGORIES,
    INFRA_TRANSIENT_CATEGORIES,
    FailureCategory,
)
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

LINT_HINT = 'error: unused variable: `x` (-D warnings)'

FALSIFIABLE_CATEGORIES = sorted(
    INFRA_TRANSIENT_CATEGORIES - INDETERMINATE_VERDICT_CATEGORIES,
)


def _stub_debugger(wf: TaskWorkflow) -> None:
    wf.briefing.build_debugger_prompt = AsyncMock(return_value='debug')  # type: ignore[method-assign]
    wf._get_head_commit = AsyncMock(return_value='head-sha')  # type: ignore[method-assign]


def _debugger_invoke() -> AsyncMock:
    return AsyncMock(return_value=AgentResult(success=True, output=''))


def _stalls(*hints: str) -> list[VerifyResult]:
    return [
        _infra_category_result(category='semaphore_timeout', cause_hint=hint)
        for hint in hints
    ]


async def _run_wrapper(wf: TaskWorkflow, verify: AsyncMock) -> VerifyResult | None:
    with (
        patch('orchestrator.workflow.run_scoped_verification', new=verify),
        patch('asyncio.sleep', new_callable=AsyncMock),
    ):
        return await wf._run_scoped_verification_with_infra_retry(verify_attempt=0)


def _assert_loud_infra_hold(wf: TaskWorkflow) -> None:
    assert wf._infra_hold_info is not None
    assert wf._infra_hold_info['category'] == 'infra_issue'
    assert wf._infra_hold_info['escalate_to_human'] is True


class TestInfraTransientSameSignatureFalsification:

    @pytest.mark.asyncio
    @pytest.mark.parametrize('category', FALSIFIABLE_CATEGORIES)
    async def test_byte_identical_repeat_returns_the_failure_early(self, category):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        failing = _infra_category_result(category=category, cause_hint=LINT_HINT)
        verify = AsyncMock(return_value=failing)

        result = await _run_wrapper(wf, verify)

        assert verify.await_count == 2
        assert result is failing
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_falsified_failure_reaches_debugger_then_signature_guard(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        _stub_debugger(wf)
        verify = AsyncMock(return_value=_infra_category_result(
            category='semaphore_timeout', cause_hint=LINT_HINT,
        ))

        with (
            patch('orchestrator.workflow.run_scoped_verification', new=verify),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=_debugger_invoke()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        debugfix_repeat = wf.config.max_failure_signature_repeat
        assert outcome == WorkflowOutcome.BLOCKED
        assert wf._infra_hold_info is None
        assert mock_invoke.await_count == debugfix_repeat - 1
        assert verify.await_count == (
            wf.config.verify_infra_retry_max_signature_repeat * debugfix_repeat
        )

    @pytest.mark.asyncio
    async def test_verdict_indeterminate_category_keeps_full_window_and_loud_hold(self):
        assert FailureCategory.INFRA_KILL in INDETERMINATE_VERDICT_CATEGORIES
        wf = _make(verify_infra_retry_max_attempts=5)
        verify = AsyncMock(return_value=_infra_category_result(
            category='infra_kill', cause_hint='',
        ))

        with (
            patch('orchestrator.workflow.run_scoped_verification', new=verify),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=_debugger_invoke()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        mock_invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_differing_signatures_keep_the_full_window(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        verify = AsyncMock(side_effect=_stalls(*(f'stall #{n}' for n in range(5))))

        with (
            patch('orchestrator.workflow.run_scoped_verification', new=verify),
            patch('asyncio.sleep', new_callable=AsyncMock),
            patch.object(wf, '_invoke', new=_debugger_invoke()) as mock_invoke,
        ):
            outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        assert wf.metrics.verify_attempts == 0
        mock_invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_alternating_signatures_are_never_a_consecutive_repeat(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        verify = AsyncMock(side_effect=_stalls('A', 'B', 'A', 'B', 'A'))

        result = await _run_wrapper(wf, verify)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)

    @pytest.mark.asyncio
    async def test_raised_infra_error_breaks_the_consecutive_run(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        x1, x3, x4, x5 = _stalls('X', 'X', 'X', 'X')
        verify = AsyncMock(side_effect=[
            x1, VerifyInfraError(phase='test', errno=errno.ENOSPC), x3, x4, x5,
        ])

        result = await _run_wrapper(wf, verify)

        assert verify.await_count == 4
        assert result is x4
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_repeat_above_max_attempts_disables_the_guard(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=6,
        )
        verify = AsyncMock(return_value=_infra_category_result(
            category='semaphore_timeout', cause_hint=LINT_HINT,
        ))

        result = await _run_wrapper(wf, verify)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)

    @pytest.mark.asyncio
    async def test_byte_identical_raised_infra_error_still_exhausts(self):
        wf = _make(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        verify = AsyncMock(
            side_effect=VerifyInfraError(phase='warm_marker', errno=errno.ENOSPC),
        )

        result = await _run_wrapper(wf, verify)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
