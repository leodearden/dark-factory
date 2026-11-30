"""Phase-2 integration gate for ``plans/server-side-api-error-handling-prd.md``.

One provider outage, driven once through the real harness, workflow, scheduler
and escalation queue by ``_api_outage_phase2_harness.run_phase2_outage``, must
hold at every Phase-2 requeue producer: planning, simple_task, review and
debugfix. Each assertion helper owns one boundary row, or the requeue premise
row 6 rests on, and prefixes its messages with it so a failure names what broke.
"""

from __future__ import annotations

from collections import defaultdict

import pytest
from _api_outage_phase2_harness import Phase2Ledger, run_phase2_outage
from _api_outage_sim import incident_529_result
from escalation.models import Escalation
from shared.cli_invoke import AgentFailureKind, classify_agent_failure

from orchestrator.agents.roles import reviewers_for
from orchestrator.requeue_cause import RequeueCause
from orchestrator.scheduler import RequeueLane, is_transient_api_requeue
from orchestrator.server_error_failure import is_server_error_failure
from orchestrator.workflow import WorkflowOutcome

_API_ERROR_MARKER = 'agent API error: HTTP 529'


@pytest.mark.asyncio
@pytest.mark.usefixtures('code_default_config')
async def test_phase2_outage_rows_6_to_8_and_14_hold_in_one_harness_run(tmp_path, monkeypatch):
    ledger = await run_phase2_outage(tmp_path, monkeypatch)

    _assert_premises(ledger)
    _assert_planning_and_simple_requeue(ledger)
    _assert_row_7(ledger)
    _assert_row_8(ledger)
    _assert_row_14(ledger)
    _assert_row_6(ledger)
    _assert_end_of_run(ledger)


def _assert_premises(ledger: Phase2Ledger) -> None:
    config = ledger.config
    assert config.transient_requeue_cap == 10, 'premise: transient requeue cap default'
    assert config.requeue_cap == 3, 'premise: genuine requeue cap default'
    assert config.max_reviewer_retries >= 1, (
        'premise: a reviewer retry budget must exist for a skipped retry burn to be observable'
    )
    assert config.simple_task_enabled is True, 'premise: the simple_task path is enabled by default'
    members = len(ledger.cast.all_ids)
    assert config.park_stop_parked_threshold > members, (
        f'premise: {members} cast members blocking must not trip park-stop '
        f'(threshold {config.park_stop_parked_threshold})'
    )

    shape = incident_529_result()
    assert is_server_error_failure(shape), 'premise: the injected 529 shape is a server-error failure'
    classified = classify_agent_failure(shape)
    assert classified.kind == AgentFailureKind.API_ERROR, (
        f'premise: the injected 529 shape classifies API_ERROR, got {classified.kind!r}'
    )
    assert _API_ERROR_MARKER in classified.summary, f'premise: marker missing from {classified.summary!r}'


def _assert_planning_and_simple_requeue(ledger: Phase2Ledger) -> None:
    phases = {
        ledger.cast.planning: ('planning', 'architect', 'Planning failed'),
        ledger.cast.simple: ('simple_task', 'simple_task', 'SIMPLE_TASK failed'),
    }
    for tid, (phase, role, reason_prefix) in phases.items():
        where = f'{phase} requeue: task {tid} dispatch 1'
        first = ledger.dispatches_of(tid)[0]
        report = first.report
        assert report.outcome == WorkflowOutcome.REQUEUED, f'{where}: outcome {report.outcome!r}'
        assert report.api_error_status == 529, f'{where}: api_error_status {report.api_error_status!r}'
        assert _API_ERROR_MARKER in report.block_reason, f'{where}: reason {report.block_reason!r}'
        assert report.block_reason.startswith(reason_prefix), f'{where}: reason {report.block_reason!r}'
        assert report.requeue_cause is RequeueCause.PROVIDER_SERVER_ERROR, (
            f'{where}: requeue_cause {report.requeue_cause!r}'
        )
        assert is_transient_api_requeue(
            report.block_reason, api_error_status=report.api_error_status,
        ), f'{where}: the scheduler does not read this report as a transient requeue'
        assert first.transient_requeue_count == 1, (
            f'{where}: transient_requeue_count {first.transient_requeue_count}'
        )
        lanes = [record.lane for record in first.requeue_history]
        assert lanes == [RequeueLane.TRANSIENT], f'{where}: requeue history lanes {lanes}'
        cooldown = first.cooldown
        assert cooldown is not None, f'{where}: no cooldown armed'
        assert cooldown.transient is True, f'{where}: cooldown not marked transient'
        assert cooldown.transient_count == 1, f'{where}: transient_count {cooldown.transient_count}'
        assert first.cli_calls == {role: 1}, (
            f'{where}: CLI calls by role {first.cli_calls} — only one {role} run may happen'
        )
        assert report.steward_invocations == 0, f'{where}: steward_invocations {report.steward_invocations}'
        assert ledger.steward_factory_calls[tid] == 0, (
            f'{where}: the steward factory was called {ledger.steward_factory_calls[tid]} times'
        )
        assert first.escalations == (), f'{where}: escalations filed: {first.escalations}'
        assert 'blocked' not in first.status_writes, f'{where}: written blocked: {first.status_writes}'

    simple = ledger.dispatches_of(ledger.cast.simple)[0]
    for role in ('architect', 'implementer'):
        assert simple.cli_calls.get(role, 0) == 0, (
            f'simple_task requeue: task {ledger.cast.simple} ran the {role} into the outage '
            '(PRD decision 9)'
        )


def _reviewer_names(ledger: Phase2Ledger) -> tuple[str, ...]:
    roster = reviewers_for(ledger.config.review.reviewer_briefing)
    assert roster, 'premise: the default review briefing has a reviewer roster'
    return tuple(role.name for role in roster)


def _assert_row_7(ledger: Phase2Ledger) -> None:
    tid = ledger.cast.review
    where = f'row 7: review member {tid} dispatch 1'
    first = ledger.dispatches_of(tid)[0]
    report = first.report
    assert report.outcome == WorkflowOutcome.REQUEUED, f'{where}: outcome {report.outcome!r}'
    assert report.api_error_status == 529, f'{where}: api_error_status {report.api_error_status!r}'
    assert _API_ERROR_MARKER in report.block_reason, f'{where}: reason {report.block_reason!r}'
    assert report.requeue_cause is RequeueCause.REVIEWER_TRANSIENT, (
        f'{where}: requeue_cause {report.requeue_cause!r}'
    )
    assert is_transient_api_requeue(
        report.block_reason, api_error_status=report.api_error_status,
    ), f'{where}: the scheduler does not read this report as a transient requeue'
    assert first.transient_requeue_count == 1, (
        f'{where}: transient_requeue_count {first.transient_requeue_count}'
    )
    for name in _reviewer_names(ledger):
        calls = first.cli_calls.get(name, 0)
        assert calls == 1, (
            f'{where}: reviewer {name} ran {calls} times — a 5xx must skip the in-phase retry burn '
            f'(max_reviewer_retries={ledger.config.max_reviewer_retries})'
        )
    assert first.cli_calls.get('debugger', 0) == 0, f'{where}: CLI calls by role {first.cli_calls}'
    assert 'blocked' not in first.status_writes, f'{where}: written blocked: {first.status_writes}'
    assert first.escalations == (), f'{where}: escalations filed: {first.escalations}'
    assert report.steward_invocations == 0, f'{where}: steward_invocations {report.steward_invocations}'
    assert ledger.steward_factory_calls[tid] == 0, (
        f'{where}: the steward factory was called {ledger.steward_factory_calls[tid]} times'
    )


def _assert_row_8(ledger: Phase2Ledger) -> None:
    tid = ledger.cast.control
    where = f'row 8: quality-error control {tid} dispatch 1'
    first = ledger.dispatches_of(tid)[0]
    report = first.report
    assert report.outcome == WorkflowOutcome.BLOCKED, f'{where}: outcome {report.outcome!r}'
    assert 'without a usable verdict' in report.block_reason, f'{where}: reason {report.block_reason!r}'
    assert report.api_error_status is None, f'{where}: api_error_status {report.api_error_status!r}'
    assert not is_transient_api_requeue(report.block_reason, api_error_status=None), (
        f'{where}: reason reads as a transient requeue: {report.block_reason!r}'
    )
    assert first.transient_requeue_count == 0, (
        f'{where}: transient_requeue_count {first.transient_requeue_count}'
    )
    for name in _reviewer_names(ledger):
        calls = first.cli_calls.get(name, 0)
        expected = 1 + ledger.config.max_reviewer_retries
        assert calls == expected, (
            f'{where}: reviewer {name} ran {calls} times, expected the full in-phase retry burn of {expected}'
        )
    assert 'blocked' in first.status_writes, f'{where}: never written blocked: {first.status_writes}'
    levels = [e.level for e in first.escalations]
    assert 0 in levels, f'{where}: no L0 filed, escalation levels {levels}'
    categories = [e.category for e in first.escalations]
    assert 'retry_cap_exhausted' not in categories, f'{where}: escalation categories {categories}'


def _assert_row_14(ledger: Phase2Ledger) -> None:
    tid = ledger.cast.debugfix
    where = f'row 14: debugfix member {tid} dispatch 1'
    first = ledger.dispatches_of(tid)[0]
    report = first.report
    assert report.outcome == WorkflowOutcome.REQUEUED, f'{where}: outcome {report.outcome!r}'
    assert report.api_error_status == 529, f'{where}: api_error_status {report.api_error_status!r}'
    assert _API_ERROR_MARKER in report.block_reason, f'{where}: reason {report.block_reason!r}'
    assert report.block_reason.startswith('Debug fix failed'), f'{where}: reason {report.block_reason!r}'
    assert report.requeue_cause is RequeueCause.PROVIDER_SERVER_ERROR, (
        f'{where}: requeue_cause {report.requeue_cause!r}'
    )
    assert 'Verification attempts exhausted' not in report.block_reason, (
        f'{where}: the verify budget was burned: {report.block_reason!r}'
    )
    assert first.cli_calls.get('debugger', 0) == 1, (
        f'{where}: CLI calls by role {first.cli_calls} — the loop must exit on the first 5xx-killed debugger'
    )
    assert first.verify_calls == 1, (
        f'{where}: {first.verify_calls} verify runs — no verify may follow the 5xx-killed debugger'
    )
    for name in _reviewer_names(ledger):
        assert first.cli_calls.get(name, 0) == 0, f'{where}: reviewer {name} ran: {first.cli_calls}'
    assert first.transient_requeue_count == 1, (
        f'{where}: transient_requeue_count {first.transient_requeue_count}'
    )
    assert 'blocked' not in first.status_writes, f'{where}: written blocked: {first.status_writes}'
    assert first.escalations == (), f'{where}: escalations filed: {first.escalations}'
    assert report.steward_invocations == 0, f'{where}: steward_invocations {report.steward_invocations}'
    assert ledger.steward_factory_calls[tid] == 0, (
        f'{where}: the steward factory was called {ledger.steward_factory_calls[tid]} times'
    )


def _assert_row_6(ledger: Phase2Ledger) -> None:
    cap = ledger.config.transient_requeue_cap
    server_error_trip = (RequeueCause.PROVIDER_SERVER_ERROR, 'overloaded_error')
    trips = {
        ledger.cast.planning: server_error_trip,
        ledger.cast.simple: server_error_trip,
        ledger.cast.review: (RequeueCause.REVIEWER_TRANSIENT, 'kind=server_error api_error_status=529'),
        ledger.cast.debugfix: server_error_trip,
    }
    assert set(trips) == set(ledger.cast.provider_down), 'row 6: a provider-down member has no expected trip'
    for tid, (cause, provider_error) in trips.items():
        dispatches = ledger.dispatches_of(tid)
        assert len(dispatches) == cap, (
            f'row 6: task {tid} was dispatched {len(dispatches)} times, expected the transient cap {cap}'
        )
        for n, record in enumerate(dispatches[:-1], start=1):
            where = f'row 6: task {tid} dispatch {n}'
            assert record.report.outcome == WorkflowOutcome.REQUEUED, (
                f'{where}: outcome {record.report.outcome!r}'
            )
            assert record.transient_requeue_count == n, (
                f'{where}: transient_requeue_count {record.transient_requeue_count}'
            )
            cooldown = record.cooldown
            assert cooldown is not None, f'{where}: no cooldown armed'
            assert cooldown.transient is True, f'{where}: cooldown not marked transient'
            assert cooldown.transient_count == n, f'{where}: transient_count {cooldown.transient_count}'
            assert 'blocked' not in record.status_writes, f'{where}: written blocked: {record.status_writes}'
            assert record.escalations == (), f'{where}: escalations filed: {record.escalations}'

        last = dispatches[-1]
        where = f'row 6: task {tid} dispatch {cap}'
        assert last.status_writes[-1:] == ('blocked',), f'{where}: status writes {last.status_writes}'
        assert ledger.status_writes[tid][-1] == 'blocked', f'{where}: last write {ledger.status_writes[tid]}'
        assert ledger.final_status[tid] == 'blocked', f'{where}: final status {ledger.final_status[tid]!r}'
        assert len(last.escalations) == 1, f'{where}: escalations {last.escalations}'
        _assert_cap_escalation(
            last.escalations[0], cause=cause, provider_error=provider_error, cap=cap, where=where,
        )
        assert ledger.escalations_by_task[tid] == last.escalations, (
            f'{where}: escalations filed after the cap tripped: {ledger.escalations_by_task[tid]}'
        )
        assert last.transient_requeue_count == 0, (
            f'{where}: transient_requeue_count {last.transient_requeue_count} survived the cap trip'
        )
        assert ledger.steward_factory_calls[tid] == 0, (
            f'row 6: task {tid}: the steward factory was called {ledger.steward_factory_calls[tid]} times'
        )


def _assert_cap_escalation(
    esc: Escalation, *, cause: RequeueCause, provider_error: str, cap: int, where: str,
) -> None:
    """*provider_error* is how the requeue's producer recorded the 529: the CLI's own error
    text for ``_requeue_on_server_error``, the reviewer failure record for the review arm."""
    assert esc.category == 'retry_cap_exhausted', f'{where}: category {esc.category!r}'
    assert esc.level == 1, f'{where}: level {esc.level}'
    assert f'HTTP 529 x{cap}' in esc.summary, f'{where}: summary does not name the outage: {esc.summary!r}'
    assert f'0 genuine/{cap} transient, cap={cap}' in esc.summary, (
        f'{where}: summary does not name n_transient: {esc.summary!r}'
    )
    trip = esc.retry_cap_trip
    assert trip is not None, f'{where}: no retry_cap_trip facts'
    assert trip['requeue_cause'] == cause.value, f'{where}: retry_cap_trip {trip}'
    assert trip['requeue_count'] == cap, f'{where}: retry_cap_trip {trip}'
    assert trip['cap'] == cap, f'{where}: retry_cap_trip {trip}'
    last_error = [line for line in esc.detail.splitlines() if line.startswith('Last provider error: ')]
    assert len(last_error) == 1, f'{where}: detail does not name the last provider error: {esc.detail!r}'
    assert provider_error in last_error[0], f'{where}: {last_error[0]!r} does not carry {provider_error!r}'


def _assert_end_of_run(ledger: Phase2Ledger) -> None:
    end = ledger.end_of_run
    pending: defaultdict[str, list[Escalation]] = defaultdict(list)
    for esc in end.pending_escalations:
        pending[esc.task_id].append(esc)
    strays = sorted(set(pending) - set(ledger.cast.all_ids))
    assert not strays, (
        f'end of run: escalations pending for keys outside the cast {strays}: '
        f'{[e for key in strays for e in pending[key]]}'
    )
    for tid in ledger.cast.provider_down:
        shapes = [(e.category, e.level) for e in pending[tid]]
        assert shapes == [('retry_cap_exhausted', 1)], f'end of run: task {tid} pending escalations {shapes}'
    control = ledger.cast.control
    shapes = [(e.category, e.level) for e in pending[control]]
    assert len(shapes) == 1 and shapes[0][1] == 1, (
        f'end of run: control {control} pending {shapes}, expected the one L1 its stewardless block filed'
    )
    assert shapes[0][0] != 'retry_cap_exhausted', f'end of run: control {control} hit the retry cap'
    filed_l0s = [e.id for e in ledger.escalations_by_task[control] if e.level == 0]
    assert filed_l0s, f'end of run: control {control} never filed an L0'
    still_open = sorted(set(filed_l0s) & {e.id for e in pending[control]})
    assert not still_open, f'end of run: control {control} L0s not covered by its L1: {still_open}'
    assert end.paused is False, 'end of run: scheduler paused'
    assert end.parked_live_count < ledger.config.park_stop_parked_threshold, (
        f'end of run: parked_live_count {end.parked_live_count} reached the park-stop threshold'
    )
