"""WorkflowMetrics.record_invocation folds each returned invocation into the run's totals."""

from __future__ import annotations

import pytest
from shared.cli_invoke import AgentResult
from shared.vllm_bridge_route import BridgeSettings

from orchestrator.routing import DispatchedRoute, RoutingDecision
from orchestrator.workflow import WorkflowMetrics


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
    )
    metrics.record_invocation(
        AgentResult(success=True, output='', cost_usd=0.25, duration_ms=50, turns=2),
        second_route,
    )

    assert metrics.total_cost_usd == pytest.approx(0.75)
    assert metrics.total_duration_ms == 150
    assert metrics.agent_invocations == 2
    assert metrics.total_turns == 5
    assert metrics.total_input_tokens == 10
    assert metrics.total_output_tokens == 20
    assert metrics.total_cache_read_tokens == 5
    assert metrics.total_cache_create_tokens == 1
    assert metrics.dispatched_routes == [first_route, second_route]


def test_an_unbridged_run_records_no_bridge():
    metrics = WorkflowMetrics()
    assert metrics.bridge_settings is None

    metrics.record_invocation(AgentResult(success=True, output=''), _route('implementer', 'opus'))

    assert metrics.bridge_settings is None


def test_a_run_records_the_most_confounded_bridge_settings_it_ran_under():
    metrics = WorkflowMetrics()
    route = _route('implementer', 'qwen')

    for settings in (BridgeSettings(True, 32768), None, BridgeSettings(True, 8192)):
        metrics.record_invocation(AgentResult(success=True, output='', bridge_settings=settings), route)

    assert metrics.bridge_settings == BridgeSettings(stream_forced_off=True, output_cap=8192)
