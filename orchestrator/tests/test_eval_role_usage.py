"""A workflow eval cell's usage per role: each role priced at its own model, and the candidate's share."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from orchestrator.agents.token_pricing import TokenUsage
from orchestrator.config import PriceEntry
from orchestrator.evals.composite_report import build_composite_report, format_composite_table
from orchestrator.evals.metrics import (
    CANDIDATE_WORKFLOW_ROLES,
    EvalMetrics,
    RoleUnderTest,
    RoleUsage,
    candidate_usage,
    role_cli_cost_untrusted,
    role_usage,
    sum_role_usage,
    summarize_cost_sources,
)
from orchestrator.evals.results import EvalResult
from orchestrator.routing import DispatchedRoute, RoutingDecision
from orchestrator.workflow import InvocationUsage

_PRICES = {
    'mimo-pro': PriceEntry(
        input_per_1m=1.0, output_per_1m=4.0, cached_input_per_1m=0.1, cache_write_per_1m=1.25,
    ),
}
_PROXIED = {'ANTHROPIC_BASE_URL': 'https://x'}
_A_MILLION_INPUT = TokenUsage(input_tokens=1_000_000)


def _usage(
    role: str, model: str, *, tokens: TokenUsage = _A_MILLION_INPUT, turns: int = 1, cli: float = 0.0,
) -> InvocationUsage:
    decision = RoutingDecision(
        model=model, effort='high', budget_usd=5.0, max_turns=120,
        source_layer='config', rule_id=None,
    )
    return InvocationUsage(DispatchedRoute(role, decision, model), tokens, turns, cli)


def _record(
    *,
    invocations: int = 0,
    turns: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_create_tokens: int = 0,
    cost_usd: float = 0.0,
    cost_source: str = 'cli',
) -> RoleUsage:
    return RoleUsage(
        invocations=invocations, turns=turns, input_tokens=input_tokens,
        output_tokens=output_tokens, cache_read_tokens=cache_read_tokens,
        cache_create_tokens=cache_create_tokens, cost_usd=cost_usd, cost_source=cost_source,
    )


def _proxied(*usages: InvocationUsage, prices: dict | None = None) -> dict[str, RoleUsage]:
    return role_usage(
        usages, prices=_PRICES if prices is None else prices,
        env_overrides=_PROXIED, role_env_overrides={},
    )


class TestRoleUsageGroupsByRole:
    def test_each_role_sums_its_own_invocations_in_first_dispatch_order(self):
        usages = (
            _usage('implementer', 'mimo-pro', tokens=TokenUsage(10, 20, 30, 40), turns=3, cli=0.5),
            _usage('judge', 'sonnet', tokens=TokenUsage(1, 2, 3, 4), turns=2, cli=0.125),
            _usage('implementer', 'mimo-pro', tokens=TokenUsage(5, 6, 7, 8), turns=4, cli=0.25),
            _usage('reviewer_comprehensive', 'opus', tokens=TokenUsage(0, 9, 0, 900), turns=5, cli=2.0),
        )

        by_role = role_usage(usages, prices={}, env_overrides={}, role_env_overrides={})

        assert list(by_role) == ['implementer', 'judge', 'reviewer_comprehensive']
        assert by_role['implementer'] == _record(
            invocations=2, turns=7, input_tokens=15, output_tokens=26,
            cache_read_tokens=37, cache_create_tokens=48, cost_usd=0.75, cost_source='cli',
        )
        assert by_role['judge'] == _record(
            invocations=1, turns=2, input_tokens=1, output_tokens=2,
            cache_read_tokens=3, cache_create_tokens=4, cost_usd=0.125, cost_source='cli',
        )
        assert by_role['reviewer_comprehensive'] == _record(
            invocations=1, turns=5, output_tokens=9, cache_create_tokens=900,
            cost_usd=2.0, cost_source='cli',
        )

    def test_a_role_on_two_models_prices_each_share_at_its_own_entry(self):
        prices = {
            **_PRICES,
            'mimo-lite': PriceEntry(
                input_per_1m=0.5, output_per_1m=2.0, cached_input_per_1m=0.05, cache_write_per_1m=0.5,
            ),
        }

        by_role = _proxied(
            _usage('implementer', 'mimo-pro', cli=9.0),
            _usage('implementer', 'mimo-lite', cli=9.0),
            prices=prices,
        )

        assert by_role['implementer']['cost_usd'] == pytest.approx(1.0 + 0.5)
        assert by_role['implementer']['cost_source'] == 'price_table'
        assert by_role['implementer']['invocations'] == 2

    def test_a_role_whose_models_resolve_differently_reads_mixed(self):
        by_role = role_usage(
            (_usage('implementer', 'mimo-pro', cli=9.0), _usage('implementer', 'opus', cli=0.25)),
            prices=_PRICES, env_overrides={}, role_env_overrides={},
        )

        assert by_role['implementer']['cost_usd'] == pytest.approx(1.0 + 0.25)
        assert by_role['implementer']['cost_source'] == 'mixed'

    @pytest.mark.parametrize('not_a_tuple', [[], None, MagicMock()])
    def test_anything_but_a_tuple_of_usages_is_refused_loudly(self, not_a_tuple):
        with pytest.raises(TypeError, match='not a tuple of invocation usages'):
            role_usage(not_a_tuple, prices={}, env_overrides={}, role_env_overrides={})


class TestEachRoleIsPricedAtItsOwnModel:
    def test_a_listed_candidate_on_a_proxied_cell_is_priced_at_its_entry(self):
        tokens = TokenUsage(
            input_tokens=1_000_000, output_tokens=500_000,
            cache_read_tokens=2_000_000, cache_create_tokens=400_000,
        )

        implementer = _proxied(_usage('implementer', 'mimo-pro', tokens=tokens, cli=9.0))['implementer']

        assert implementer['cost_usd'] == pytest.approx(1.0 + 2.0 + 0.2 + 0.5)
        assert implementer['cost_source'] == 'price_table'

    @pytest.mark.parametrize(('role', 'model'), [
        ('reviewer_comprehensive', 'opus'),
        ('judge', 'sonnet'),
    ])
    def test_a_claude_role_on_a_proxied_cell_takes_its_own_cli_figure(self, role, model):
        record = _proxied(_usage(role, model, cli=0.75))[role]

        assert record['cost_usd'] == pytest.approx(0.75)
        assert record['cost_source'] == 'cli'

    def test_an_unlisted_candidate_on_a_proxied_cell_is_an_unpriced_proxy(self):
        tokens = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)

        implementer = _proxied(
            _usage('implementer', 'mimo-pro', tokens=tokens, cli=9.0), prices={},
        )['implementer']

        assert implementer['cost_source'] == 'unpriced_proxy'
        assert implementer['cost_usd'] == pytest.approx(2.0 + 8.0)

    def test_a_role_env_override_makes_that_role_untrusted_on_a_native_cell(self):
        by_role = role_usage(
            (_usage('judge', 'sonnet', cli=0.75), _usage('reviewer_comprehensive', 'opus', cli=0.5)),
            prices={}, env_overrides={}, role_env_overrides={'judge': _PROXIED},
        )

        assert by_role['judge']['cost_source'] == 'unpriced_proxy'
        assert by_role['reviewer_comprehensive']['cost_source'] == 'cli'


class TestRoleCliCostUntrusted:
    @pytest.mark.parametrize(('role', 'untrusted'), [
        ('implementer', True),
        ('debugger', True),
        ('judge', False),
        ('reviewer_comprehensive', False),
    ])
    def test_a_proxied_cell_reaches_only_the_env_override_roles(self, role, untrusted):
        assert role_cli_cost_untrusted(
            role, env_overrides=_PROXIED, role_env_overrides={},
        ) is untrusted

    @pytest.mark.parametrize(('role', 'untrusted'), [
        ('implementer', False),
        ('debugger', False),
        ('judge', True),
        ('reviewer_comprehensive', False),
    ])
    def test_a_role_env_override_reaches_only_its_own_role(self, role, untrusted):
        assert role_cli_cost_untrusted(
            role, env_overrides={}, role_env_overrides={'judge': _PROXIED},
        ) is untrusted

    def test_a_role_env_override_is_merged_over_the_cell_env(self):
        assert role_cli_cost_untrusted(
            'implementer', env_overrides=_PROXIED,
            role_env_overrides={'implementer': {'ANTHROPIC_BASE_URL': ''}},
        ) is False


class TestSumRoleUsage:
    def test_every_count_and_cost_adds_up(self):
        total = sum_role_usage([
            _record(invocations=1, turns=2, input_tokens=3, output_tokens=4,
                    cache_read_tokens=5, cache_create_tokens=6, cost_usd=0.5),
            _record(invocations=10, turns=20, input_tokens=30, output_tokens=40,
                    cache_read_tokens=50, cache_create_tokens=60, cost_usd=0.25),
        ])

        assert total == _record(
            invocations=11, turns=22, input_tokens=33, output_tokens=44,
            cache_read_tokens=55, cache_create_tokens=66, cost_usd=0.75,
        )

    def test_a_single_distinct_source_passes_through(self):
        total = sum_role_usage([
            _record(cost_source='price_table'), _record(cost_source='price_table'),
        ])

        assert total['cost_source'] == 'price_table'

    def test_differing_sources_read_mixed(self):
        total = sum_role_usage([_record(cost_source='price_table'), _record(cost_source='cli')])

        assert total['cost_source'] == 'mixed'

    def test_nothing_sums_to_a_zero_record_labelled_cli(self):
        assert sum_role_usage([]) == _record()


class TestCandidateUsage:
    _BY_ROLE = {
        'architect': _record(invocations=1, input_tokens=1, cache_create_tokens=1, cost_usd=0.125),
        'implementer': _record(invocations=2, input_tokens=10, cache_create_tokens=0, cost_usd=1.0,
                               cost_source='price_table'),
        'debugger': _record(invocations=1, input_tokens=20, cache_create_tokens=0, cost_usd=0.5,
                            cost_source='price_table'),
        'judge': _record(invocations=1, input_tokens=300, cache_create_tokens=3_000, cost_usd=0.25),
        'reviewer_comprehensive': _record(
            invocations=1, input_tokens=4_000, cache_create_tokens=40_000, cost_usd=2.0,
        ),
    }

    def test_every_role_under_test_names_its_candidate_roles(self):
        assert set(CANDIDATE_WORKFLOW_ROLES) == set(RoleUnderTest)

    def test_an_implementer_cell_sums_the_implementer_and_debugger_only(self):
        candidate = candidate_usage(self._BY_ROLE, RoleUnderTest.IMPLEMENTER)

        assert candidate == _record(
            invocations=3, input_tokens=30, cache_create_tokens=0, cost_usd=1.5,
            cost_source='price_table',
        )

    def test_a_judge_cell_is_the_judge_alone(self):
        assert candidate_usage(self._BY_ROLE, RoleUnderTest.JUDGE) == self._BY_ROLE['judge']

    def test_an_end_to_end_cell_adds_the_architect(self):
        candidate = candidate_usage(self._BY_ROLE, RoleUnderTest.END_TO_END)

        assert candidate['invocations'] == 4
        assert candidate['input_tokens'] == 31
        assert candidate['cost_usd'] == pytest.approx(1.625)
        assert candidate['cost_source'] == 'mixed'

    def test_a_cell_whose_candidate_roles_never_ran_is_the_zero_record(self):
        by_role = {'judge': self._BY_ROLE['judge']}

        assert candidate_usage(by_role, RoleUnderTest.IMPLEMENTER) == _record()


class TestSummarizeCostSources:
    @pytest.mark.parametrize(('sources', 'label'), [
        (set(), 'cli'),
        ({'price_table'}, 'price_table'),
        (['price_table', 'price_table'], 'price_table'),
        ({'price_table', 'cli'}, 'mixed'),
    ])
    def test_one_distinct_source_passes_through_and_several_read_mixed(self, sources, label):
        assert summarize_cost_sources(sources) == label


def _workflow_cell(config_name: str, *, by_role: dict[str, RoleUsage] | None, cost_source: str) -> EvalResult:
    """A persisted implementer cell; *by_role* None is a cell written before task 9968."""
    metrics = EvalMetrics(
        tests_pass=True,
        composite_score=1.0,
        workflow_duration_ms=1_000,
        role_under_test=RoleUnderTest.IMPLEMENTER,
        cost_usd=2.5,
        cost_source=cost_source,
        role_usage=by_role,
        candidate_usage=None if by_role is None else candidate_usage(by_role, RoleUnderTest.IMPLEMENTER),
    )
    return EvalResult(
        task_id='f1', config_name=config_name, outcome='done',
        metrics=metrics.to_dict(), worktree_path='/tmp/eval', trial=1,
    )


class TestTheCompositeRowLabelsTheCandidatesPricing:
    _UNPRICED_CANDIDATE_BESIDE_CLAUDE_ROLES = {
        'implementer': _record(invocations=1, cost_usd=2.0, cost_source='unpriced_proxy'),
        'judge': _record(invocations=1, cost_usd=0.5),
    }

    def test_an_unpriced_candidate_shows_its_marker_beside_native_claude_roles(self):
        by_role = self._UNPRICED_CANDIDATE_BESIDE_CLAUDE_ROLES
        cell = _workflow_cell(
            'C', by_role=by_role, cost_source=sum_role_usage(by_role.values())['cost_source'],
        )

        report = build_composite_report([cell])

        [row] = report['configs']
        assert cell.metrics['cost_source'] == 'mixed'
        assert row['cost_source'] == 'unpriced_proxy'
        assert row['cost_usd'] == pytest.approx(2.5)
        assert 'unpriced_proxy' in format_composite_table(report)

    def test_a_cell_without_a_candidate_record_keeps_its_cell_label(self):
        cell = _workflow_cell('L', by_role=None, cost_source='price_table')

        [row] = build_composite_report([cell])['configs']

        assert row['cost_source'] == 'price_table'
