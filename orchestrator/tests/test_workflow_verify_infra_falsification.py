"""The verify infra-retry wrapper once the transient hypothesis is falsified.

``TaskWorkflow._run_scoped_verification_with_infra_retry`` retries a RETURNED
classified-infra-transient ``VerifyResult`` inside a bounded window (task ν).
Once ``verify_infra_retry_max_signature_repeat`` consecutive attempts return
an identical normalised ``(category, cause_hint)`` signature whose hint is a
branch diagnostic, the wrapper hands the result to ``_verify_debugfix_loop``
instead of burning the rest of the window into an infra-hold nobody can act on
(task 3678). Two kinds of repeat keep the full window and the loud hold: a
verdict-indeterminate label, which is structural, and a hint that is the
host's own report of the labelled condition, which a persistent condition
repeats verbatim.
"""

from __future__ import annotations

import errno
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _verify_infra_retry_helpers import (
    HOST_REPORT_HINTS,
    infra_category_verify_result,
    make_infra_retry_workflow,
)

from orchestrator.agents.invoke import AgentResult
from orchestrator.event_store import EventStore, EventType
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
    wf.briefing.build_debugger_prompt = AsyncMock(return_value='debug')
    wf._get_head_commit = AsyncMock(return_value='head-sha')


def _debugger_invoke() -> AsyncMock:
    return AsyncMock(return_value=AgentResult(success=True, output=''))


def _stalls(*hints: str) -> list[VerifyResult]:
    return [
        infra_category_verify_result(category='semaphore_timeout', cause_hint=hint)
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
    async def test_identical_normalised_signature_returns_the_failure_early(self, category):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        failing = infra_category_verify_result(category=category, cause_hint=LINT_HINT)
        verify = AsyncMock(return_value=failing)

        result = await _run_wrapper(wf, verify)

        assert verify.await_count == 2
        assert result is failing
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_falsified_failure_reaches_debugger_then_signature_guard(self):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        _stub_debugger(wf)
        verify = AsyncMock(return_value=infra_category_verify_result(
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
        wf = make_infra_retry_workflow(verify_infra_retry_max_attempts=5)
        verify = AsyncMock(return_value=infra_category_verify_result(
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
    @pytest.mark.parametrize(('category', 'hint'), HOST_REPORT_HINTS)
    async def test_repeated_host_report_keeps_full_window_and_loud_hold(self, category, hint):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store
        verify = AsyncMock(return_value=infra_category_verify_result(
            category=category, cause_hint=hint,
        ))

        result = await _run_wrapper(wf, verify)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        assert _waste_emissions(store) == []

    @pytest.mark.asyncio
    async def test_differing_signatures_keep_the_full_window(self):
        wf = make_infra_retry_workflow(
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
        wf = make_infra_retry_workflow(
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
        wf = make_infra_retry_workflow(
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
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=6,
        )
        verify = AsyncMock(return_value=infra_category_verify_result(
            category='semaphore_timeout', cause_hint=LINT_HINT,
        ))

        result = await _run_wrapper(wf, verify)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)

    @pytest.mark.asyncio
    async def test_identical_raised_infra_error_still_exhausts(self):
        wf = make_infra_retry_workflow(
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


def _waste_emissions(store: MagicMock) -> list:
    return [
        call for call in store.emit.call_args_list
        if call.args and call.args[0] == EventType.waste_detected
    ]


class TestFalsificationIsObservableInRunsDb:

    @pytest.mark.asyncio
    async def test_falsification_emits_one_waste_event_counting_the_save(self):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store
        verify = AsyncMock(return_value=infra_category_verify_result(
            category=FailureCategory.SEMAPHORE_TIMEOUT, cause_hint=LINT_HINT,
        ))

        await _run_wrapper(wf, verify)

        [emission] = _waste_emissions(store)
        assert emission.kwargs['task_id'] == wf.task_id
        assert emission.kwargs['phase'] == 'verify'
        assert emission.kwargs['data'] == {
            'waste_type': 'infra_transient_falsified',
            'category': 'semaphore_timeout',
            'signature_repeat': 2,
            'attempts_used': 2,
            'attempts_saved': wf.config.verify_infra_retry_max_attempts - 2,
        }

    @pytest.mark.asyncio
    async def test_genuine_exhaustion_emits_no_waste_event(self):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store
        verify = AsyncMock(side_effect=_stalls(*(f'stall #{n}' for n in range(5))))

        assert await _run_wrapper(wf, verify) is None

        assert _waste_emissions(store) == []

    @pytest.mark.asyncio
    async def test_falsification_without_an_event_store_still_returns(self):
        wf = make_infra_retry_workflow(
            verify_infra_retry_max_attempts=5,
            verify_infra_retry_max_signature_repeat=2,
        )
        assert wf.event_store is None
        failing = infra_category_verify_result(category='semaphore_timeout', cause_hint=LINT_HINT)
        verify = AsyncMock(return_value=failing)

        assert await _run_wrapper(wf, verify) is failing
        assert verify.await_count == 2
