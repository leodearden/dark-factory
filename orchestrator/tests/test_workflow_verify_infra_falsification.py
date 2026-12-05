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

Each test hands its verify double to the workflow through the ``task_verify``
port, the seam the wrapper prefers over the module-level verify function.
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


def _workflow(
    verify: AsyncMock, *, max_attempts: int = 5, signature_repeat: int = 2,
) -> TaskWorkflow:
    return make_infra_retry_workflow(
        verify_infra_retry_max_attempts=max_attempts,
        verify_infra_retry_max_signature_repeat=signature_repeat,
        task_verify=verify,
    )


def _stub_debugger(wf: TaskWorkflow) -> None:
    wf.briefing.build_debugger_prompt = AsyncMock(return_value='debug')
    wf._get_head_commit = AsyncMock(return_value='head-sha')


def _stalls(*hints: str) -> list[VerifyResult]:
    return [
        infra_category_verify_result(category='semaphore_timeout', cause_hint=hint)
        for hint in hints
    ]


async def _run_wrapper(wf: TaskWorkflow) -> VerifyResult | None:
    with patch('asyncio.sleep', new_callable=AsyncMock):
        return await wf._run_scoped_verification_with_infra_retry(verify_attempt=0)


async def _run_debugfix_loop(wf: TaskWorkflow) -> tuple[WorkflowOutcome, AsyncMock]:
    debugger = AsyncMock(return_value=AgentResult(success=True, output=''))
    with (
        patch('asyncio.sleep', new_callable=AsyncMock),
        patch.object(wf, '_invoke', new=debugger),
    ):
        return await wf._verify_debugfix_loop(), debugger


def _assert_loud_infra_hold(wf: TaskWorkflow) -> None:
    assert wf._infra_hold_info is not None
    assert wf._infra_hold_info['category'] == 'infra_issue'
    assert wf._infra_hold_info['escalate_to_human'] is True


def _waste_emissions(store: MagicMock) -> list:
    return [
        call for call in store.emit.call_args_list
        if call.args and call.args[0] == EventType.waste_detected
    ]


class TestInfraTransientSameSignatureFalsification:

    @pytest.mark.asyncio
    @pytest.mark.parametrize('category', FALSIFIABLE_CATEGORIES)
    async def test_identical_normalised_signature_returns_the_failure_early(self, category):
        failing = infra_category_verify_result(category=category, cause_hint=LINT_HINT)
        verify = AsyncMock(return_value=failing)
        wf = _workflow(verify)

        result = await _run_wrapper(wf)

        assert verify.await_count == 2
        assert result is failing
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_hints_differing_only_by_a_file_line_tail_are_one_signature(self):
        first, second = _stalls(
            'error: unused variable: `x` --> src/lib.rs:12:5',
            'error: unused variable: `x` --> src/lib.rs:99:5',
        )
        verify = AsyncMock(side_effect=[first, second])
        wf = _workflow(verify)

        result = await _run_wrapper(wf)

        assert verify.await_count == 2
        assert result is second
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_falsified_failure_reaches_debugger_then_signature_guard(self):
        verify = AsyncMock(return_value=infra_category_verify_result(
            category='semaphore_timeout', cause_hint=LINT_HINT,
        ))
        wf = _workflow(verify)
        _stub_debugger(wf)

        outcome, debugger = await _run_debugfix_loop(wf)

        debugfix_repeat = wf.config.max_failure_signature_repeat
        assert outcome == WorkflowOutcome.BLOCKED
        assert wf._infra_hold_info is None
        assert debugger.await_count == debugfix_repeat - 1
        assert verify.await_count == (
            wf.config.verify_infra_retry_max_signature_repeat * debugfix_repeat
        )

    @pytest.mark.asyncio
    async def test_verdict_indeterminate_category_keeps_full_window_and_loud_hold(self):
        assert FailureCategory.INFRA_KILL in INDETERMINATE_VERDICT_CATEGORIES
        verify = AsyncMock(return_value=infra_category_verify_result(
            category='infra_kill', cause_hint='',
        ))
        wf = _workflow(verify)

        outcome, debugger = await _run_debugfix_loop(wf)

        assert outcome == WorkflowOutcome.BLOCKED
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        debugger.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('category', 'hint'), HOST_REPORT_HINTS)
    async def test_repeated_host_report_keeps_full_window_and_loud_hold(self, category, hint):
        verify = AsyncMock(return_value=infra_category_verify_result(
            category=category, cause_hint=hint,
        ))
        wf = _workflow(verify)
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store

        result = await _run_wrapper(wf)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        assert _waste_emissions(store) == []

    @pytest.mark.asyncio
    async def test_differing_signatures_keep_the_full_window(self):
        verify = AsyncMock(side_effect=_stalls(*(f'stall #{n}' for n in range(5))))
        wf = _workflow(verify)

        outcome, debugger = await _run_debugfix_loop(wf)

        assert outcome == WorkflowOutcome.BLOCKED
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)
        assert wf.metrics.verify_attempts == 0
        debugger.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_alternating_signatures_are_never_a_consecutive_repeat(self):
        verify = AsyncMock(side_effect=_stalls('A', 'B', 'A', 'B', 'A'))
        wf = _workflow(verify)

        result = await _run_wrapper(wf)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)

    @pytest.mark.asyncio
    async def test_raised_infra_error_breaks_the_consecutive_run(self):
        x1, x3, x4, x5 = _stalls('X', 'X', 'X', 'X')
        verify = AsyncMock(side_effect=[
            x1, VerifyInfraError(phase='test', errno=errno.ENOSPC), x3, x4, x5,
        ])
        wf = _workflow(verify)

        result = await _run_wrapper(wf)

        assert verify.await_count == 4
        assert result is x4
        assert wf._infra_hold_info is None

    @pytest.mark.asyncio
    async def test_repeat_above_max_attempts_disables_the_guard(self):
        verify = AsyncMock(return_value=infra_category_verify_result(
            category='semaphore_timeout', cause_hint=LINT_HINT,
        ))
        wf = _workflow(verify, signature_repeat=6)

        result = await _run_wrapper(wf)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)

    @pytest.mark.asyncio
    async def test_identical_raised_infra_error_still_exhausts(self):
        verify = AsyncMock(
            side_effect=VerifyInfraError(phase='warm_marker', errno=errno.ENOSPC),
        )
        wf = _workflow(verify)

        result = await _run_wrapper(wf)

        assert result is None
        assert verify.await_count == 5
        _assert_loud_infra_hold(wf)


class TestFalsificationIsObservableInRunsDb:

    @pytest.mark.asyncio
    async def test_falsification_emits_one_waste_event_counting_the_save(self):
        verify = AsyncMock(return_value=infra_category_verify_result(
            category=FailureCategory.SEMAPHORE_TIMEOUT, cause_hint=LINT_HINT,
        ))
        wf = _workflow(verify)
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store

        await _run_wrapper(wf)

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
        verify = AsyncMock(side_effect=_stalls(*(f'stall #{n}' for n in range(5))))
        wf = _workflow(verify)
        store = MagicMock(spec_set=EventStore)
        wf.event_store = store

        assert await _run_wrapper(wf) is None

        assert _waste_emissions(store) == []

    @pytest.mark.asyncio
    async def test_falsification_without_an_event_store_still_returns(self):
        failing = infra_category_verify_result(category='semaphore_timeout', cause_hint=LINT_HINT)
        verify = AsyncMock(return_value=failing)
        wf = _workflow(verify)
        assert wf.event_store is None

        assert await _run_wrapper(wf) is failing
        assert verify.await_count == 2
