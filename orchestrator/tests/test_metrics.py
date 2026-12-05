"""Tests for evals/metrics.py — composite scoring, false-green guard, null-work guard."""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest
from shared.cli_invoke import AgentResult

from orchestrator.agents.token_pricing import FALLBACK_PRICE, TokenUsage, price_tokens
from orchestrator.config import ModelsConfig
from orchestrator.evals.metrics import (
    DispatchRecord,
    EndpointKind,
    EvalMetrics,
    compute_composite,
    dispatched_models,
    is_false_green,
    is_null_work,
    off_pin_roles,
    reached_done,
    workflow_taint_stamps,
)
from orchestrator.routing import DispatchedRoute, RoutingDecision
from orchestrator.workflow import FailedInvocation


class TestComputeComposite:
    def test_tests_fail_scores_zero(self):
        m = EvalMetrics(tests_pass=False, plan_steps=4)
        assert compute_composite(m) == 0.0

    def test_tests_none_scores_zero(self):
        """``tests_pass=None`` (from the guards) must gate to 0."""
        m = EvalMetrics(tests_pass=None, plan_steps=4)
        assert compute_composite(m) == 0.0

    def test_clean_run_scores_one(self):
        m = EvalMetrics(
            tests_pass=True, plan_steps=8,
            review_blocking_issues=0, debug_cycles=0,
        )
        assert compute_composite(m) == 1.0

    def test_blocking_issues_reduce_score(self):
        # 2 blocking / 8 steps = 0.25 rate; 1 - 0.5 = 0.5
        m = EvalMetrics(
            tests_pass=True, plan_steps=8,
            review_blocking_issues=2, debug_cycles=0,
        )
        assert compute_composite(m) == 0.5

    def test_debug_cycles_penalty(self):
        m = EvalMetrics(
            tests_pass=True, plan_steps=8,
            review_blocking_issues=0, debug_cycles=4,
        )
        # 1 - 0 - 0.2 = 0.8
        assert compute_composite(m) == 0.8


class TestFalseGreenGuard:
    """The 404-bug signature: capped iterations, $0 cost, no diff, yet T/T/T."""

    def _sig(self, **overrides) -> EvalMetrics:
        base: dict[str, Any] = dict(
            tests_pass=True,
            lint_clean=True,
            typecheck_clean=True,
            lines_changed=0,
            files_changed=0,
            iterations=20,
            cost_usd=0.0,
        )
        base.update(overrides)
        return EvalMetrics(**base)

    def test_matches_exact_signature(self):
        assert is_false_green(self._sig(), max_iterations=20) is True

    def test_exceeds_cap_still_matches(self):
        assert is_false_green(self._sig(iterations=25), max_iterations=20) is True

    def test_below_cap_does_not_match(self):
        assert is_false_green(self._sig(iterations=19), max_iterations=20) is False

    def test_any_cost_does_not_match(self):
        assert is_false_green(self._sig(cost_usd=0.01), max_iterations=20) is False

    def test_any_lines_changed_does_not_match(self):
        assert is_false_green(self._sig(lines_changed=1), max_iterations=20) is False

    def test_any_files_changed_does_not_match(self):
        assert is_false_green(self._sig(files_changed=1), max_iterations=20) is False

    def test_tests_fail_does_not_match(self):
        """Baselines that already fail are score-safe and should pass through."""
        assert (
            is_false_green(self._sig(tests_pass=False), max_iterations=20) is False
        )

    def test_tests_none_does_not_match(self):
        assert is_false_green(self._sig(tests_pass=None), max_iterations=20) is False

    def test_legitimate_done_run_does_not_match(self):
        """A real done outcome (short, made changes, spent money) must pass through."""
        m = EvalMetrics(
            tests_pass=True,
            lint_clean=True,
            typecheck_clean=True,
            lines_changed=171,
            files_changed=10,
            iterations=4,
            cost_usd=0.0,  # vLLM runs show $0; this alone is fine
        )
        assert is_false_green(m, max_iterations=20) is False

    def test_higher_cap_config_raises_threshold(self):
        """A task with max_iterations=30 should not match on 20 iterations."""
        assert is_false_green(self._sig(iterations=20), max_iterations=30) is False
        assert is_false_green(self._sig(iterations=30), max_iterations=30) is True


class TestNullWorkGuard:
    """NULL-byte implementer signature: real inference, zero code changes."""

    def _sig(self, **overrides) -> EvalMetrics:
        base: dict[str, Any] = dict(
            tests_pass=True,
            lint_clean=True,
            typecheck_clean=True,
            lines_changed=0,
            files_changed=0,
            iterations=5,
            cost_usd=0.42,
        )
        base.update(overrides)
        return EvalMetrics(**base)

    def test_matches_exact_signature(self):
        assert is_null_work(self._sig()) is True

    def test_single_iteration_matches(self):
        assert is_null_work(self._sig(iterations=1)) is True

    def test_high_cost_still_matches(self):
        assert is_null_work(self._sig(cost_usd=12.50)) is True

    def test_lines_changed_does_not_match(self):
        assert is_null_work(self._sig(lines_changed=1)) is False

    def test_files_changed_does_not_match(self):
        assert is_null_work(self._sig(files_changed=1)) is False

    def test_zero_cost_does_not_match(self):
        """Zero cost is the 404-bug guard's domain, not ours."""
        assert is_null_work(self._sig(cost_usd=0.0)) is False

    def test_zero_iterations_does_not_match(self):
        """No iterations means the implementer never ran — not our signature."""
        assert is_null_work(self._sig(iterations=0)) is False

    def test_legitimate_run_does_not_match(self):
        """A real run that made changes must not trigger."""
        m = EvalMetrics(
            tests_pass=True,
            lint_clean=True,
            typecheck_clean=True,
            lines_changed=171,
            files_changed=10,
            iterations=4,
            cost_usd=1.23,
        )
        assert is_null_work(m) is False

    def test_false_green_takes_priority_over_null_work(self):
        """The guards are mutually exclusive on the cost dimension:
        false-green requires cost==0, null-work requires cost>0."""
        # Exact false-green signature has cost_usd=0 -> null_work cannot match
        m_false_green = EvalMetrics(
            tests_pass=True, lines_changed=0, files_changed=0,
            iterations=20, cost_usd=0.0,
        )
        assert is_false_green(m_false_green, max_iterations=20) is True
        assert is_null_work(m_false_green) is False

        # Null-work signature has cost > 0 -> false-green cannot match
        m_null_work = EvalMetrics(
            tests_pass=True, lines_changed=0, files_changed=0,
            iterations=5, cost_usd=0.42,
        )
        assert is_false_green(m_null_work, max_iterations=20) is False
        assert is_null_work(m_null_work) is True


# ---------------------------------------------------------------------------
# Task 2477 step-01: resolve_cost_usd — Invariant P5 cost-source resolution
# ---------------------------------------------------------------------------

class TestResolveCostUsd:
    """A PURE resolver of ``(cost_usd, cost_source)`` implementing Invariant P5.

    Cost provenance ∈ {price_table, price_table_no_cache_rate, cli, unpriced_proxy}:
      - price_table  → the run's model is listed in ``prices`` (trust the table)
      - price_table_no_cache_rate → listed, but cache tokens met a missing
                       cache rate and were priced at input_per_1m (WARNING)
      - cli          → NATIVE cloud endpoint, model unlisted (CLI cost is
                       trustworthy for the real Anthropic API)
      - unpriced_proxy → a PROXIED endpoint (cli_cost_untrusted) whose model is
                       unlisted → loud WARNING + a DEFINED fallback, never the
                       raw CLI number (which is wrong for proxied endpoints).
    """

    def test_priced_model_uses_price_table(self):
        from orchestrator.evals.metrics import resolve_cost_usd

        # 1_000_000 in @ $2/1M + 500_000 out @ $8/1M = 2.0 + 4.0 = 6.0
        cost, source = resolve_cost_usd(
            TokenUsage(input_tokens=1_000_000, output_tokens=500_000),
            model='model-x',
            prices={'model-x': {'input_per_1m': 2.0, 'output_per_1m': 8.0}},
            cli_cost_usd=99.0,          # must be IGNORED when the model is priced
            cli_cost_untrusted=False,
        )
        assert source == 'price_table'
        assert cost == pytest.approx(6.0)

    def test_priced_model_accepts_price_entry_object(self):
        """Dual handling: a PriceEntry object works exactly like a plain dict."""
        from orchestrator.config import PriceEntry
        from orchestrator.evals.metrics import resolve_cost_usd

        cost, source = resolve_cost_usd(
            TokenUsage(input_tokens=1_000_000, output_tokens=500_000),
            model='model-x',
            prices={'model-x': PriceEntry(input_per_1m=2.0, output_per_1m=8.0)},
            cli_cost_usd=99.0,
            cli_cost_untrusted=False,
        )
        assert source == 'price_table'
        assert cost == pytest.approx(6.0)

    def test_native_cloud_unlisted_uses_cli_cost(self):
        from orchestrator.evals.metrics import resolve_cost_usd

        cost, source = resolve_cost_usd(
            TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000),
            model='claude-sonnet-4',    # not in prices
            prices={},
            cli_cost_usd=3.5,
            cli_cost_untrusted=False,       # NATIVE cloud → CLI cost is trustworthy
        )
        assert source == 'cli'
        assert cost == pytest.approx(3.5)

    def test_proxied_unlisted_warns_and_uses_defined_fallback(self, caplog):
        from orchestrator.evals.metrics import resolve_cost_usd

        with caplog.at_level(logging.WARNING, logger='orchestrator.evals.metrics'):
            cost, source = resolve_cost_usd(
                TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000),
                model='local-llama-70b',    # not in prices
                prices={},
                cli_cost_usd=0.0,           # raw CLI cost is WRONG for proxied
                cli_cost_untrusted=True,        # PROXIED endpoint (ANTHROPIC_BASE_URL)
            )

        assert source == 'unpriced_proxy'
        # Defined fallback ($2/1M in + $8/1M out): (1e6*2 + 1e6*8)/1e6 = 10.0
        assert cost == pytest.approx(10.0)
        # Crucially NOT the raw CLI cost (0.0) — a defined number, never silent.
        assert cost != 0.0
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings, (
            'Expected a WARNING at orchestrator.evals.metrics for an unpriced '
            'proxied model; got none'
        )

    def test_proxied_but_priced_still_uses_price_table(self):
        """A proxied endpoint whose model IS listed trusts the table, not 'cli'."""
        from orchestrator.evals.metrics import resolve_cost_usd

        cost, source = resolve_cost_usd(
            TokenUsage(input_tokens=1_000_000, output_tokens=500_000),
            model='model-x',
            prices={'model-x': {'input_per_1m': 2.0, 'output_per_1m': 8.0}},
            cli_cost_usd=99.0,
            cli_cost_untrusted=True,        # proxied — but priced → price_table wins
        )
        assert source == 'price_table'
        assert cost == pytest.approx(6.0)

    # Measured counts of eval cell endpoint__46074e01, at GLM-5.3's published rates.
    _MEASURED_USAGE = TokenUsage(
        input_tokens=1_193,
        output_tokens=12_537,
        cache_read_tokens=1_370_402,
        cache_create_tokens=13_702,
    )
    _GLM_RATES = {
        'input_per_1m': 1.40,
        'output_per_1m': 4.40,
        'cached_input_per_1m': 0.26,
        'cache_write_per_1m': 1.40,
    }

    def test_priced_model_prices_cache_tokens_at_their_own_rates(self):
        from orchestrator.evals.metrics import resolve_cost_usd

        cost, source = resolve_cost_usd(
            self._MEASURED_USAGE,
            model='glm-5.3',
            prices={'glm-5.3': self._GLM_RATES},
            cli_cost_usd=99.0,
            cli_cost_untrusted=True,
        )
        assert (cost, source) == (pytest.approx(0.43232032), 'price_table')

    def test_missing_cached_rate_labels_and_warns(self, caplog):
        from orchestrator.evals.metrics import resolve_cost_usd

        usage = TokenUsage(input_tokens=100, output_tokens=10, cache_read_tokens=1_000)
        with caplog.at_level(logging.WARNING, logger='orchestrator.evals.metrics'):
            cost, source = resolve_cost_usd(
                usage,
                model='mimo-pro',
                prices={'mimo-pro': {'input_per_1m': 1.0, 'output_per_1m': 4.0}},
                cli_cost_usd=0.0,
                cli_cost_untrusted=True,
            )

        assert source == 'price_table_no_cache_rate'
        assert cost == pytest.approx((100 * 1.0 + 1_000 * 1.0 + 10 * 4.0) / 1e6)
        warnings = [
            r.getMessage() for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.evals.metrics'
        ]
        assert any('mimo-pro' in w and 'cached_input_per_1m' in w for w in warnings), warnings

    def test_missing_cache_rates_without_cache_tokens_stay_price_table(self, caplog):
        from orchestrator.evals.metrics import resolve_cost_usd

        with caplog.at_level(logging.WARNING, logger='orchestrator.evals.metrics'):
            _, source = resolve_cost_usd(
                TokenUsage(input_tokens=100, output_tokens=10),
                model='mimo-pro',
                prices={'mimo-pro': {'input_per_1m': 1.0, 'output_per_1m': 4.0}},
                cli_cost_usd=0.0,
                cli_cost_untrusted=True,
            )

        assert source == 'price_table'
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_proxied_unlisted_prices_cache_tokens_at_the_fallback(self):
        from orchestrator.evals.metrics import resolve_cost_usd

        cost, source = resolve_cost_usd(
            self._MEASURED_USAGE,
            model='local-llama-70b',
            prices={},
            cli_cost_usd=0.0,
            cli_cost_untrusted=True,
        )

        assert source == 'unpriced_proxy'
        assert cost == pytest.approx(price_tokens(FALLBACK_PRICE, self._MEASURED_USAGE).cost_usd)


class TestComposeCostSource:
    """Task 3656: collapse a TWO-COMPONENT cost sum's provenance to ONE label.

    ``run_architect_eval``'s ``cost_usd`` is architect spend PLUS plan-judge
    spend. Only the architect component is resolved through
    :func:`resolve_cost_usd`; the judge is always a native-cloud opus call, so
    its component is always CLI-sourced and re-resolving it against the
    candidate's price table would price opus tokens at a vLLM rate. That makes
    one ``cost_source`` label describe two differently-sourced components the
    moment the architect side resolves to ``price_table`` / ``unpriced_proxy``
    — so the label COMPOSES: agreement → that source, disagreement (with judge
    dollars actually in the sum) → ``'mixed'``.

    ``'mixed'`` is deliberately the SAME word ``metrics.py::summarize_cost_sources``
    already emits for the cross-role and cross-trial forms of the same situation, so the
    reporting vocabulary stays one word list and no report-side change is
    needed.
    """

    _SOURCES = ('cli', 'price_table', 'unpriced_proxy')

    @pytest.mark.parametrize('primary', _SOURCES)
    def test_no_second_component_keeps_the_primary_verbatim(self, primary):
        """$0 judge spend → no second component entered the sum, so the label
        describes the primary alone (every judge-SKIPPED architect branch)."""
        from orchestrator.evals.metrics import compose_cost_source

        assert compose_cost_source(primary, secondary_cost_usd=0.0) == primary

    def test_agreeing_sources_keep_that_source(self):
        """TODAY'S architect cell: a native candidate resolves 'cli' and the
        judge is 'cli' too, so a spending judge must NOT make it 'mixed'."""
        from orchestrator.evals.metrics import compose_cost_source

        assert compose_cost_source('cli', secondary_cost_usd=0.42) == 'cli'

    def test_price_table_primary_with_cli_judge_is_mixed(self):
        from orchestrator.evals.metrics import compose_cost_source

        assert compose_cost_source(
            'price_table', secondary_cost_usd=0.42,
        ) == 'mixed'

    def test_unpriced_proxy_primary_with_cli_judge_is_mixed(self):
        from orchestrator.evals.metrics import compose_cost_source

        assert compose_cost_source(
            'unpriced_proxy', secondary_cost_usd=0.42,
        ) == 'mixed'

    @pytest.mark.parametrize('primary', _SOURCES)
    def test_negative_secondary_is_treated_as_no_second_component(self, primary):
        """Defensive: ``coerce_cost_usd`` already floors a nonsense figure to
        0.0 upstream, but a negative that slipped through must never MANUFACTURE
        a 'mixed' label out of spend that did not happen."""
        from orchestrator.evals.metrics import compose_cost_source

        assert compose_cost_source(primary, secondary_cost_usd=-1.0) == primary


class TestIsProxiedEndpoint:
    """Task 3656 (amendment): the proxied-endpoint predicate has ONE home.

    ``ANTHROPIC_BASE_URL`` decides both whether ``build_eval_orch_config``
    seeds the proxied price table (task 2820) and whether ``collect_metrics`` /
    ``run_architect_eval`` stop trusting the CLI's own cost figure. Three
    inline copies of the same env read could drift — a seeded table beside a
    "native, trust the CLI" flag would resolve one candidate's cost two
    different ways — so all three call the same helper.
    """

    @pytest.mark.parametrize('env_overrides,expected', [
        ({'ANTHROPIC_BASE_URL': 'http://localhost:8000/v1'}, True),
        ({'ANTHROPIC_BASE_URL': '', 'ANTHROPIC_MODEL': 'qwen3-coder'}, False),
        ({'ANTHROPIC_MODEL': 'qwen3-coder'}, False),
        ({}, False),
        (None, False),
    ])
    def test_predicate(self, env_overrides, expected):
        from orchestrator.evals.metrics import is_proxied_endpoint

        assert is_proxied_endpoint(env_overrides) is expected

    def test_runner_uses_the_metrics_singleton(self):
        """Identity, not mere equality — a re-declared local copy in runner.py
        (the price-table seeding site) would fail this."""
        from orchestrator.evals import metrics, runner

        assert runner.is_proxied_endpoint is metrics.is_proxied_endpoint


class TestEndpointKindAndCostTrustPersistence:
    def test_the_endpoint_kind_survives_a_json_round_trip_as_the_member(self):
        m = EvalMetrics(endpoint_kind=EndpointKind.VENDOR_CLOUD)
        persisted = json.loads(json.dumps(m.to_dict()))
        assert persisted['endpoint_kind'] == 'vendor_cloud'
        assert EvalMetrics.from_dict(persisted).endpoint_kind is EndpointKind.VENDOR_CLOUD

    def test_an_empty_record_has_no_endpoint_kind_and_trusts_the_cli_cost(self):
        m = EvalMetrics.from_dict({})
        assert m.endpoint_kind is None
        assert m.cli_cost_untrusted is False


# ---------------------------------------------------------------------------
# Task 2477 step-03: blend_composite — the C4 efficiency-adjusted composite
# ---------------------------------------------------------------------------

class TestReachedDone:
    """Only a workflow that reached DONE finished its answer; every other outcome is unfinished."""

    def test_done_is_finished(self):
        assert reached_done('done') is True

    @pytest.mark.parametrize(
        'outcome', ['blocked', 'cancelled', 'timeout', 'requeued', 'completed', ''],
    )
    def test_every_other_outcome_is_unfinished(self, outcome):
        assert reached_done(outcome) is False


class TestBlendComposite:
    """The C4 ``composite`` = quality blended with normalized cost + latency,
    keeping the ``tests_pass`` HARD GATE (decision 11). PURE and additive —
    ``compute_composite`` (the pure ``quality`` score) is untouched.
    """

    def test_default_weights_sum_to_one(self):
        from orchestrator.evals.metrics import DEFAULT_COMPOSITE_WEIGHTS

        assert sum(DEFAULT_COMPOSITE_WEIGHTS.values()) == pytest.approx(1.0)

    def test_tests_fail_hard_gates_to_zero(self):
        """The HARD GATE: tests_pass falsy → 0.0 regardless of the axes."""
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            1.0, 1.0, 1.0, tests_pass=False,
        ) == 0.0

    def test_weighted_blend_default_weights(self):
        from orchestrator.evals.metrics import blend_composite

        # 0.6*1.0 + 0.2*0.5 + 0.2*0.5 == 0.6 + 0.1 + 0.1 == 0.8
        assert blend_composite(
            1.0, 0.5, 0.5, tests_pass=True,
        ) == pytest.approx(0.8, abs=1e-4)

    def test_best_on_every_axis_is_one(self):
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            1.0, 1.0, 1.0, tests_pass=True,
        ) == pytest.approx(1.0)

    def test_result_clamped_to_unit_interval(self):
        from orchestrator.evals.metrics import blend_composite

        # Over-unit inputs clamp to 1.0 …
        assert blend_composite(
            2.0, 1.0, 1.0, tests_pass=True,
        ) == 1.0
        # … and a negative combination clamps to 0.0 (still, tests passed).
        assert blend_composite(
            -5.0, 0.0, 0.0, tests_pass=True,
        ) == 0.0

    # -- task 3099: the PLAN-ONLY path ------------------------------------
    # An architect eval freezes every downstream role, so the cell never runs
    # a test. The ``tests_pass`` hard gate is therefore the wrong instrument
    # there: it reads "no test signal collected" as "the answer was wrong" and
    # zeroes the number that drives survivor selection. Under ``plan_only``
    # the caller supplies plan_quality as the QUALITY axis instead.

    def test_plan_only_blends_plan_quality_without_test_signal(self):
        """plan_only=True scores the θ-rubric plan_quality, not tests_pass."""
        from orchestrator.evals.metrics import blend_composite

        # 0.6*0.9 + 0.2*1.0 + 0.2*1.0 == 0.54 + 0.2 + 0.2 == 0.94
        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=None, plan_only=True,
        ) == pytest.approx(0.94, abs=1e-4)

    def test_plan_only_bypasses_the_tests_pass_hard_gate(self):
        """Even an explicit tests_pass=False must not gate a plan-only cell.

        A plan-only cell has NO test signal at all, so ``tests_pass`` — whatever
        its value — must not decide its composite. Pinned separately from the
        ``None`` case so a future "treat False as authoritative" edit fails.
        """
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=False, plan_only=True,
        ) == pytest.approx(0.94, abs=1e-4)

    def test_plan_only_defaults_false_so_the_implementer_gate_is_intact(self):
        """The workflow path is byte-identical: no plan_only → hard gate."""
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            1.0, 1.0, 1.0, tests_pass=False,
        ) == 0.0
        assert blend_composite(
            1.0, 1.0, 1.0, tests_pass=None,
        ) == 0.0

    def test_plan_only_result_still_clamped_to_unit_interval(self):
        """The bound is a property of the blend, not of the gate."""
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            2.0, 1.0, 1.0, tests_pass=None, plan_only=True,
        ) == 1.0
        assert blend_composite(
            -5.0, 0.0, 0.0, tests_pass=None, plan_only=True,
        ) == 0.0

    # -- task 3302: the NO-PLAN hard gate ---------------------------------
    # The exact analogue of ``test_tests_fail_hard_gates_to_zero``, for the
    # one quality signal a plan-only cell ALWAYS has. Flooring the quality
    # axis to 0.0 bounds only 0.6 of the weight: the remaining 0.2 cost +
    # 0.2 latency is still collected, so a no-plan cell caps at 0.40 — and a
    # cell that is the sole member of its (fixture, plan_only) group takes
    # the *_all fallback baseline and earns ratios of 1.0 on both axes,
    # banking the full 0.40 for having FAILED. Measured on the pre-fix HEAD
    # (task 3302 review): A (plan_steps=0, $0.3/60s) = 0.40 outranked B (a
    # real 6-step plan, plan_quality=0.35, $4.0/400s) = 0.26 and survived
    # top_k=2. That is the same "cheap+fast WRONG answer outranks a correct
    # one" the tests_pass gate exists to prevent.

    def test_no_plan_hard_gates_to_zero(self):
        """The HARD GATE: no_plan → 0.0 regardless of the efficiency axes."""
        from orchestrator.evals.metrics import blend_composite

        # Perfect efficiency ratios, but the architect produced nothing.
        assert blend_composite(
            0.0, 1.0, 1.0, tests_pass=None, plan_only=True, no_plan=True,
        ) == 0.0

    def test_no_plan_gate_ignores_a_fabricated_quality_axis(self):
        """Even the ungated LLM judge's number for a stepless artifact — the
        `plan_steps=0` beside `plan_quality=0.95` shape — cannot buy credit."""
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            0.95, 1.0, 1.0, tests_pass=None, plan_only=True, no_plan=True,
        ) == 0.0

    def test_the_no_plan_gate_is_unconditional_not_scoped_to_plan_only(self):
        """Pins ``blend_composite``'s own contract that the *no_plan* gate is
        UNCONDITIONAL rather than scoped to *plan_only* — quoting its
        docstring, "so a caller cannot silently bypass it by forgetting the
        flag." Deliberately exercised here at a shape the report layer's
        ``no_plan = has_plan_quality_score(m) and not produced_a_plan(m)``
        call site never itself builds (it always passes ``plan_only``
        alongside ``no_plan``) — a defence-in-depth contract of this PURE
        function. (Cited by symbol/quote rather than line number: both drift
        as the surrounding docstrings are edited.)

        Both pre-existing no_plan tests above also pass ``plan_only=True``, so
        before this test the source could be relaxed to
        ``if plan_only and no_plan:`` and the whole eval sweep would stay
        green (MEASURED with that mutant in place). ``plan_only`` is
        therefore OMITTED here — not passed as ``False`` — to exercise the
        exact "forgot the flag" hazard the docstring cites, the same
        omit-the-flag idiom the default-behaviour tests above use.

        ``tests_pass=True`` is deliberate, not incidental: under ``None`` or
        ``False`` the FIRST gate would already return ``0.0``, and the
        assertion would pass under the mutant too, proving nothing about the
        second gate.
        """
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=True, no_plan=True,
        ) == 0.0

    def test_no_plan_defaults_false_so_every_existing_blend_is_identical(self):
        """Additive: the default leaves the plan-only path byte-identical."""
        from orchestrator.evals.metrics import blend_composite

        # 0.6*0.9 + 0.2 + 0.2 == 0.94, exactly as before the gate existed.
        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=None, plan_only=True,
        ) == pytest.approx(0.94, abs=1e-4)

    def test_explicit_no_plan_false_is_unchanged(self):
        """Passing the flag off must be identical to omitting it."""
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=None, plan_only=True, no_plan=False,
        ) == pytest.approx(0.94, abs=1e-4)

    def test_explicit_unfinished_false_is_unchanged(self):
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            0.9, 1.0, 1.0, tests_pass=None, plan_only=True, unfinished=False,
        ) == pytest.approx(0.94, abs=1e-4)

    def test_an_unfinished_cell_scores_zero_however_good_its_tree(self):
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(1.0, 1.0, 1.0, tests_pass=True, unfinished=True) == 0.0

    def test_the_unfinished_gate_applies_whatever_plan_only_says(self):
        from orchestrator.evals.metrics import blend_composite

        assert blend_composite(
            1.0, 1.0, 1.0, tests_pass=True, plan_only=True, unfinished=True,
        ) == 0.0


# ---------------------------------------------------------------------------
# Task 8499: the persisted per-role dispatch record and the off-pin accessor.
# ---------------------------------------------------------------------------

_SEATED_SONNET = ModelsConfig(implementer='sonnet', judge='sonnet')
_CAPACITY_EXHAUSTED = 'config:model-capacity-exhausted'


def _dispatched(
    role: str, model: str, source_layer: str, rule_id: str | None, served: str | None,
    *, rejected: tuple[str, ...] = (),
) -> DispatchedRoute:
    decision = RoutingDecision(
        model=model, effort='high', budget_usd=5.0, max_turns=80,
        source_layer=source_layer, rule_id=rule_id, rejected=rejected,
    )
    return DispatchedRoute(role, decision, served)


def _record(
    model: str, served: str | None, source_layer: str, rule_id: str | None,
    *, configured_model: str | None, rejected: list[str] | None = None,
) -> DispatchRecord:
    return DispatchRecord(
        model=model, served_model_id=served, source_layer=source_layer, rule_id=rule_id,
        configured_model=configured_model, rejected=rejected or [],
    )


class TestDispatchedModels:
    def test_each_role_keeps_its_distinct_records_in_first_dispatch_order(self):
        sonnet = _dispatched('implementer', 'sonnet', 'config', 'large-plan-steps', 'claude-sonnet-5-5')
        routes = [
            sonnet,
            sonnet,
            _dispatched('judge', 'sonnet', 'config', None, 'claude-sonnet-5-5'),
            sonnet,
            _dispatched('implementer', 'opus', 'policy_rule', 'retry-tier-up', 'claude-opus-5-5'),
        ]

        assert dispatched_models(routes, _SEATED_SONNET) == {
            'implementer': [
                _record(
                    'sonnet', 'claude-sonnet-5-5', 'config', 'large-plan-steps',
                    configured_model='sonnet',
                ),
                _record(
                    'opus', 'claude-opus-5-5', 'policy_rule', 'retry-tier-up',
                    configured_model='sonnet',
                ),
            ],
            'judge': [_record('sonnet', 'claude-sonnet-5-5', 'config', None, configured_model='sonnet')],
        }

    def test_no_routes_is_an_empty_mapping(self):
        assert dispatched_models([], _SEATED_SONNET) == {}

    def test_a_decision_rejection_persists_as_a_list(self):
        routes = [
            _dispatched('implementer', 'opus', 'role_default', None, None, rejected=(_CAPACITY_EXHAUSTED,)),
        ]

        [record] = dispatched_models(routes, _SEATED_SONNET)['implementer']

        assert record['rejected'] == [_CAPACITY_EXHAUSTED]

    def test_configured_model_is_read_from_the_role_seat(self):
        routes = [
            _dispatched('reviewer_comprehensive', 'haiku', 'config', None, None),
            _dispatched('resettled_adjudicator', 'opus', 'role_default', None, None),
        ]

        dispatched = dispatched_models(routes, ModelsConfig(reviewer='haiku'))

        assert dispatched['reviewer_comprehensive'][0]['configured_model'] == 'haiku'
        assert dispatched['resettled_adjudicator'][0]['configured_model'] is None

    def test_off_pin_roles_reads_none_as_not_recorded(self):
        assert off_pin_roles(None) is None

    def test_off_pin_roles_of_an_empty_mapping_is_empty(self):
        assert off_pin_roles({}) == []

    @pytest.mark.parametrize(
        ('source_layer', 'rejected'),
        [
            ('policy_rule', []),
            ('metadata_override', []),
            ('role_default', [_CAPACITY_EXHAUSTED]),
        ],
    )
    def test_a_seated_role_that_ran_another_model_is_off_pin(
        self, source_layer: str, rejected: list[str],
    ):
        dispatched = {
            'implementer': [
                _record('sonnet', 'claude-sonnet-5-5', 'config', None, configured_model='sonnet'),
                _record(
                    'opus', 'claude-opus-5-5', source_layer, None,
                    configured_model='sonnet', rejected=rejected,
                ),
            ],
            'judge': [_record('sonnet', 'claude-sonnet-5-5', 'config', None, configured_model='sonnet')],
        }

        assert off_pin_roles(dispatched) == ['implementer']

    def test_a_role_without_a_seat_is_never_off_pin(self):
        dispatched = {
            'implementer': [_record('sonnet', None, 'config', None, configured_model='sonnet')],
            'resettled_adjudicator': [_record('opus', None, 'role_default', None, configured_model=None)],
        }

        assert off_pin_roles(dispatched) == []

    def test_running_the_seated_model_is_on_pin_whatever_the_layer(self):
        dispatched = {
            'implementer': [_record('sonnet', None, 'metadata_override', None, configured_model='sonnet')],
        }

        assert off_pin_roles(dispatched) == []

    def test_several_off_pin_roles_come_back_sorted(self):
        dispatched = {
            'implementer': [_record('opus', None, 'role_default', None, configured_model='sonnet')],
            'architect': [_record('opus', None, 'config', None, configured_model='opus')],
            'debugger': [_record('opus', None, 'policy_rule', 'large-plan-steps', configured_model='sonnet')],
        }

        assert off_pin_roles(dispatched) == ['debugger', 'implementer']

    def test_a_legacy_cell_reads_back_as_not_recorded(self):
        assert EvalMetrics.from_dict({}).dispatched_models is None

    def test_dispatched_models_survive_a_json_round_trip(self):
        m = EvalMetrics(dispatched_models={
            'implementer': [
                _record(
                    'sonnet', 'claude-sonnet-5-5', 'config', 'large-plan-steps',
                    configured_model='sonnet',
                ),
                _record(
                    'opus', None, 'role_default', None,
                    configured_model='sonnet', rejected=[_CAPACITY_EXHAUSTED],
                ),
            ],
            'judge': [_record('sonnet', None, 'config', None, configured_model='sonnet')],
        })

        assert EvalMetrics.from_dict(json.loads(json.dumps(m.to_dict()))) == m


# ---------------------------------------------------------------------------
# Task 9919: a workflow cell's provider refusals, as persisted taint stamps.
# ---------------------------------------------------------------------------


def _refused_debugger() -> FailedInvocation:
    return FailedInvocation(
        'debugger', 'claude',
        AgentResult(success=False, output='API Error: Request rejected (429)', api_error_status=429),
    )


def _content_failure() -> FailedInvocation:
    return FailedInvocation(
        'debugger', 'claude', AgentResult(success=False, output='tests still failing'),
    )


class TestWorkflowTaintStamps:
    def test_a_refusal_taints_the_cell_with_its_record(self):
        assert workflow_taint_stamps((_refused_debugger(),)) == {
            'invocation_errors': [
                {'stage': 'workflow', 'cause': 'api_error', 'reason': 'debugger: HTTP 429'},
            ],
            'cap_tainted': True,
        }

    @pytest.mark.parametrize('failures', [(), (_content_failure(),)])
    def test_no_refusal_leaves_the_cell_untainted(self, failures):
        assert workflow_taint_stamps(failures) == {
            'invocation_errors': None, 'cap_tainted': False,
        }

    @pytest.mark.parametrize('failures', [[_refused_debugger()], MagicMock(), None])
    def test_anything_but_a_tuple_is_refused(self, failures):
        with pytest.raises(TypeError, match='not a tuple of failed invocations'):
            workflow_taint_stamps(failures)

    @pytest.mark.parametrize('failures', [(_refused_debugger(),), ()])
    def test_the_stamps_round_trip_through_the_persisted_record(self, failures):
        stamps = workflow_taint_stamps(failures)

        persisted = EvalMetrics(**stamps).to_dict()

        assert persisted['invocation_errors'] == stamps['invocation_errors']
        assert persisted['cap_tainted'] == stamps['cap_tainted']
