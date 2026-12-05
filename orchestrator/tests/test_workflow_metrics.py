"""WorkflowMetrics.record_invocation folds each returned invocation into the run's totals."""

from __future__ import annotations

import pytest
from shared.cli_invoke import AgentResult
from shared.vllm_bridge_route import BridgeSettings

from orchestrator.agents.token_pricing import TokenUsage
from orchestrator.routing import DispatchedRoute, RoutingDecision
from orchestrator.workflow import FailedInvocation, InvocationUsage, WorkflowMetrics


def _route(role: str, model: str) -> DispatchedRoute:
    decision = RoutingDecision(
        model=model, effort='high', budget_usd=5.0, max_turns=120,
        source_layer='config', rule_id=None,
    )
    return DispatchedRoute(role, decision, model)


def test_each_invocation_adds_to_the_totals_and_records_its_route():
    metrics = WorkflowMetrics()
    first_route = _route('implementer', 'opus')
    second_route = _route('reviewer', 'sonnet')

    metrics.record_invocation(
        AgentResult(
            success=True, output='', cost_usd=0.5, duration_ms=100, turns=3,
            input_tokens=10, output_tokens=20, cache_read_tokens=5, cache_create_tokens=1,
        ),
        first_route,
        backend='claude',
    )
    metrics.record_invocation(
        AgentResult(success=True, output='', cost_usd=0.25, duration_ms=50, turns=2),
        second_route,
        backend='claude',
    )

    assert metrics.total_cost_usd == pytest.approx(0.75)
    assert metrics.total_duration_ms == 150
    assert metrics.agent_invocations == 2
    assert metrics.total_turns == 5
    assert metrics.total_input_tokens == 10
    assert metrics.total_output_tokens == 20
    assert metrics.total_cache_read_tokens == 5
    assert metrics.total_cache_create_tokens == 1
    assert metrics.dispatched_routes == (first_route, second_route)


def test_a_fresh_run_has_no_usage_and_no_routes():
    metrics = WorkflowMetrics()

    assert metrics.invocation_usages == ()
    assert metrics.dispatched_routes == ()


def test_each_invocation_keeps_its_usage_and_route():
    metrics = WorkflowMetrics()
    first_route = _route('implementer', 'opus')
    second_route = _route('reviewer', 'sonnet')

    metrics.record_invocation(
        AgentResult(
            success=True, output='', cost_usd=0.5, duration_ms=100, turns=3,
            input_tokens=10, output_tokens=20, cache_read_tokens=5, cache_create_tokens=1,
        ),
        first_route,
        backend='claude',
    )
    metrics.record_invocation(
        AgentResult(success=True, output='', cost_usd=0.25, duration_ms=50, turns=2),
        second_route,
        backend='claude',
    )

    assert metrics.invocation_usages == (
        InvocationUsage(first_route, TokenUsage(10, 20, 5, 1), 3, 0.5),
        InvocationUsage(second_route, TokenUsage(), 2, 0.25),
    )


def test_a_failed_invocation_keeps_its_usage_too():
    metrics = WorkflowMetrics()
    route = _route('debugger', 'glm')
    result = AgentResult(
        success=False, output='zcode exited rc=1', cost_usd=0.125, turns=4,
        input_tokens=7, output_tokens=3,
    )

    metrics.record_invocation(result, route, backend='zcode')

    assert metrics.failed_invocations == (FailedInvocation('debugger', 'zcode', result),)
    assert metrics.invocation_usages == (
        InvocationUsage(route, TokenUsage(input_tokens=7, output_tokens=3), 4, 0.125),
    )


def test_usage_records_keep_dispatch_order_and_an_earlier_record_never_changes():
    metrics = WorkflowMetrics()
    first_route = _route('implementer', 'opus')
    second_route = _route('judge', 'sonnet')

    metrics.record_invocation(
        AgentResult(success=True, output='', cost_usd=1.0, turns=1, input_tokens=2),
        first_route,
        backend='claude',
    )
    held = metrics.invocation_usages
    metrics.record_invocation(
        AgentResult(success=True, output='', cost_usd=2.0, turns=5, output_tokens=9),
        second_route,
        backend='claude',
    )

    first_usage = InvocationUsage(first_route, TokenUsage(input_tokens=2), 1, 1.0)
    assert held == (first_usage,)
    assert metrics.invocation_usages == (
        first_usage,
        InvocationUsage(second_route, TokenUsage(output_tokens=9), 5, 2.0),
    )


def test_an_unbridged_run_records_no_bridge():
    metrics = WorkflowMetrics()
    assert metrics.bridge_settings is None

    metrics.record_invocation(
        AgentResult(success=True, output=''), _route('implementer', 'opus'), backend='claude',
    )

    assert metrics.bridge_settings is None


def test_a_run_records_the_most_confounded_bridge_settings_it_ran_under():
    metrics = WorkflowMetrics()
    route = _route('implementer', 'qwen')

    for settings in (BridgeSettings(True, 32768), None, BridgeSettings(True, 8192)):
        metrics.record_invocation(
            AgentResult(success=True, output='', bridge_settings=settings), route, backend='claude',
        )

    assert metrics.bridge_settings == BridgeSettings(stream_forced_off=True, output_cap=8192)


def test_a_failed_invocation_is_kept_with_its_role_and_backend():
    metrics = WorkflowMetrics()
    result = AgentResult(success=False, output='zcode exited rc=1', api_error_status=429)

    metrics.record_invocation(result, _route('debugger', 'glm'), backend='zcode')

    assert metrics.failed_invocations == (FailedInvocation('debugger', 'zcode', result),)
    assert metrics.failed_invocations[0].result is result


def test_a_successful_invocation_keeps_no_failure():
    metrics = WorkflowMetrics()
    assert metrics.failed_invocations == ()

    metrics.record_invocation(
        AgentResult(success=True, output=''), _route('implementer', 'opus'), backend='claude',
    )

    assert metrics.failed_invocations == ()


def test_failures_keep_dispatch_order_and_an_earlier_record_never_changes():
    metrics = WorkflowMetrics()
    first = AgentResult(success=False, output='first', api_error_status=429)
    second = AgentResult(success=False, output='second')

    metrics.record_invocation(first, _route('implementer', 'opus'), backend='claude')
    held = metrics.failed_invocations
    metrics.record_invocation(second, _route('debugger', 'glm'), backend='zcode')

    assert held == (FailedInvocation('implementer', 'claude', first),)
    assert metrics.failed_invocations == (
        FailedInvocation('implementer', 'claude', first),
        FailedInvocation('debugger', 'zcode', second),
    )
