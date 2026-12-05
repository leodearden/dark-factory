"""runner.collect_metrics, the executor's metric collection, measured against a real git worktree."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _campaign_gate_helpers import eval_base_config
from _eval_diff_repo import repo_with_commit
from _eval_workflow_cell import executor_task, stub_workflow_cell
from _review_fixtures import review_aggregation, review_issue
from _zcode_fixture import refused_stderr
from shared.cli_invoke import AgentResult, SubprocessResult
from shared.vllm_bridge_route import BridgeSettings

from orchestrator.agents.zcode_backend import parse_zcode_output
from orchestrator.config import ModelsConfig, PriceEntry
from orchestrator.evals import runner
from orchestrator.evals.cell_sandbox import CellSandbox
from orchestrator.evals.configs import EvalConfig
from orchestrator.evals.metrics import EndpointKind, EvalMetrics, RoleUnderTest, compute_composite
from orchestrator.evals.results import EvalResult, ResultStore
from orchestrator.evals.runner import collect_metrics
from orchestrator.implementer_brief_variant import ImplementerBriefVariant
from orchestrator.review_outcome import ReviewRoundCounts
from orchestrator.routing import DispatchedRoute, RoutingDecision
from orchestrator.verify import VerifyResult
from orchestrator.workflow import FailedInvocation, WorkflowMetrics

pytestmark = pytest.mark.medium

_RUNNER_LOGGER = 'orchestrator.evals.runner'


def _recorded_metrics(*invocations: tuple[DispatchedRoute, AgentResult]) -> WorkflowMetrics:
    """Real WorkflowMetrics holding *invocations*, recorded as TaskWorkflow._invoke records them."""
    metrics = WorkflowMetrics()
    for route, result in invocations:
        metrics.record_invocation(result, route, backend='claude')
    return metrics


def _workflow() -> MagicMock:
    wf = MagicMock()
    wf.metrics = WorkflowMetrics()
    wf.config.models = ModelsConfig()
    wf.config.prices = {}
    wf.config.env_overrides = {}
    wf.config.role_env_overrides = {}
    wf.config.max_execute_iterations = 20
    wf.artifacts.read_plan.return_value = {'steps': []}
    wf.artifacts.aggregate_reviews.return_value = None
    return wf


async def _collect(
    worktree: Path,
    base_commit: str,
    *,
    role: RoleUnderTest = RoleUnderTest.IMPLEMENTER,
    replay_frame: str | None = None,
    workflow: MagicMock | None = None,
    sandbox_backend: CellSandbox = 'landlock',
    endpoint_kind: EndpointKind = EndpointKind.NATIVE_ANTHROPIC,
    task_id: str = 't',
    outcome: str = 'done',
) -> EvalMetrics:
    verification = VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='',
    )
    with patch('orchestrator.verify.run_verification', AsyncMock(return_value=verification)):
        return await collect_metrics(
            workflow or _workflow(), worktree, {'id': task_id, 'pre_task_commit': base_commit},
            role=role, replay_frame=replay_frame, sandbox_backend=sandbox_backend,
            endpoint_kind=endpoint_kind, outcome=outcome,
        )


def _runner_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.name == _RUNNER_LOGGER and r.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
async def test_collect_metrics_sets_role_and_replay_frame_on_the_dataclass(tmp_path: Path):
    repo, base = repo_with_commit(tmp_path / 'repo', {})

    m = await _collect(repo, base, role=RoleUnderTest.JUDGE, replay_frame='f')

    assert m.role_under_test is RoleUnderTest.JUDGE
    assert m.replay_frame == 'f'


@pytest.mark.asyncio
async def test_collect_metrics_stamps_the_sandbox_backend(tmp_path: Path):
    repo, base = repo_with_commit(tmp_path / 'repo', {})

    m = await _collect(repo, base, sandbox_backend='bwrap')

    assert m.sandbox_backend == 'bwrap'


@pytest.mark.asyncio
async def test_collect_metrics_stamps_the_endpoint_kind(tmp_path: Path):
    repo, base = repo_with_commit(tmp_path / 'repo', {})

    m = await _collect(repo, base, endpoint_kind=EndpointKind.SELF_HOSTED_VLLM)

    assert m.endpoint_kind is EndpointKind.SELF_HOSTED_VLLM


@pytest.mark.asyncio
async def test_the_cost_trust_flag_follows_the_env_not_the_endpoint_kind(tmp_path: Path):
    repo, base = repo_with_commit(tmp_path / 'repo', {})
    proxied = _workflow()
    proxied.config.env_overrides = {
        'ANTHROPIC_BASE_URL': 'https://token-plan-ams.xiaomimimo.com/anthropic',
    }

    proxied_native = await _collect(
        repo, base, workflow=proxied, endpoint_kind=EndpointKind.NATIVE_ANTHROPIC,
    )
    unproxied_vllm = await _collect(repo, base, endpoint_kind=EndpointKind.SELF_HOSTED_VLLM)

    assert proxied_native.cli_cost_untrusted is True
    assert proxied_native.endpoint_kind is EndpointKind.NATIVE_ANTHROPIC
    assert unproxied_vllm.cli_cost_untrusted is False
    assert unproxied_vllm.endpoint_kind is EndpointKind.SELF_HOSTED_VLLM


@pytest.mark.asyncio
class TestDiffStats:
    """lines_changed / files_changed measure the base..HEAD diff.

    A measurement that failed reads (-1, -1) with a WARNING, never a silent
    (0, 0) that would pass for a genuine no-change run (task 1809).
    """

    async def test_committed_change_counts_lines_and_files(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(
            tmp_path / 'repo',
            {'README.md': '# Changed\n', 'src/b.py': 'x = 1\ny = 2\n'},
        )

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, base)

        assert (m.lines_changed, m.files_changed) == (4, 2)
        assert not _runner_warnings(caplog)

    async def test_nothing_committed_since_base_is_zero_zero(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, base)

        assert (m.lines_changed, m.files_changed) == (0, 0)
        assert not _runner_warnings(caplog)

    async def test_unknown_base_commit_is_the_sentinel_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, _base = repo_with_commit(tmp_path / 'repo', {})

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, 'deadbeef')

        assert (m.lines_changed, m.files_changed) == (-1, -1)
        assert _runner_warnings(caplog)

    async def test_absent_worktree_is_the_sentinel_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(tmp_path / 'absent', 'deadbeef')

        assert (m.lines_changed, m.files_changed) == (-1, -1)
        assert _runner_warnings(caplog)


def _glm_cell_workflow(price: PriceEntry) -> MagicMock:
    """A proxied glm-5.3 cell carrying the measured endpoint__46074e01 counts."""
    wf = _workflow()
    wf.config.models.implementer = 'glm-5.3'
    wf.config.env_overrides = {'ANTHROPIC_BASE_URL': 'https://x'}
    wf.config.prices = {'glm-5.3': price}
    wf.metrics = _recorded_metrics((
        _dispatched('implementer', 'glm-5.3', 'config', None, 'glm-5.3'),
        AgentResult(
            success=True, output='', cost_usd=99.0, turns=1,
            input_tokens=1_193, output_tokens=12_537,
            cache_read_tokens=1_370_402, cache_create_tokens=13_702,
        ),
    ))
    return wf


@pytest.mark.asyncio
class TestCollectMetricsPricesCacheTokens:
    async def test_cache_tokens_are_priced_at_their_own_rates(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        price = PriceEntry(
            input_per_1m=1.40, output_per_1m=4.40,
            cached_input_per_1m=0.26, cache_write_per_1m=1.40,
        )

        m = await _collect(repo, base, workflow=_glm_cell_workflow(price))

        assert m.cost_usd == pytest.approx(0.43232032)
        assert m.cost_source == 'price_table'
        assert m.cache_read_tokens == 1_370_402

    async def test_missing_cache_rates_label_the_cell(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        price = PriceEntry(input_per_1m=1.40, output_per_1m=4.40)

        m = await _collect(repo, base, workflow=_glm_cell_workflow(price))

        assert m.cost_source == 'price_table_no_cache_rate'


_MIMO_PRO = PriceEntry(
    input_per_1m=1.0, output_per_1m=4.0, cached_input_per_1m=0.1, cache_write_per_1m=1.25,
)
# 1M input at 1.0, 0.5M output at 4.0, 2M cache reads at 0.1, no cache writes.
_IMPLEMENTER_AT_MIMO_PRO = 1.0 + 2.0 + 0.2
_JUDGE_CLI = 0.25
_REVIEWER_CLI = 1.5


def _role_split_workflow() -> MagicMock:
    """A proxied mimo-pro implementer cell whose Claude judge and reviewer run natively."""
    wf = _workflow()
    wf.config.models = ModelsConfig(
        implementer='mimo-pro', debugger='mimo-pro', judge='sonnet', reviewer='opus',
    )
    wf.config.env_overrides = {'ANTHROPIC_BASE_URL': 'https://x'}
    wf.config.prices = {'mimo-pro': _MIMO_PRO}
    invocations = (
        ('implementer', 'mimo-pro', AgentResult(
            success=True, output='', cost_usd=9.0, turns=7,
            input_tokens=1_000_000, output_tokens=500_000,
            cache_read_tokens=2_000_000, cache_create_tokens=0,
        )),
        ('judge', 'sonnet', AgentResult(
            success=True, output='', cost_usd=_JUDGE_CLI, turns=2,
            input_tokens=3_000, output_tokens=400,
            cache_read_tokens=10_000, cache_create_tokens=5_000,
        )),
        ('reviewer_comprehensive', 'opus', AgentResult(
            success=True, output='', cost_usd=_REVIEWER_CLI, turns=6,
            input_tokens=8_000, output_tokens=2_000,
            cache_read_tokens=50_000, cache_create_tokens=120_000,
        )),
    )
    wf.metrics = _recorded_metrics(*(
        (_dispatched(role, model, 'config', None, model), result)
        for role, model, result in invocations
    ))
    return wf


@pytest.mark.asyncio
class TestCollectMetricsBreaksUsageDownByRole:
    """Each role is priced at its own model, and the candidate's spend is its own (task 9968)."""

    async def test_each_role_keeps_its_own_counts(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())

        assert m.role_usage is not None
        assert list(m.role_usage) == ['implementer', 'judge', 'reviewer_comprehensive']
        assert m.role_usage['judge'] == {
            'invocations': 1, 'turns': 2, 'input_tokens': 3_000, 'output_tokens': 400,
            'cache_read_tokens': 10_000, 'cache_create_tokens': 5_000,
            'cost_usd': _JUDGE_CLI, 'cost_source': 'cli',
        }
        assert m.role_usage['reviewer_comprehensive']['cache_create_tokens'] == 120_000

    async def test_the_candidate_excludes_the_claude_roles_cache_writes(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())

        assert m.candidate_usage is not None
        assert m.candidate_usage['cache_create_tokens'] == 0
        assert m.cache_create_tokens == 125_000

    async def test_the_candidate_is_priced_at_its_own_entry(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())

        assert m.candidate_usage is not None
        assert m.candidate_usage['cost_usd'] == pytest.approx(_IMPLEMENTER_AT_MIMO_PRO)
        assert m.candidate_usage['cost_source'] == 'price_table'

    async def test_the_claude_roles_take_their_own_cli_figures(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())

        assert m.role_usage is not None
        assert m.role_usage['judge']['cost_usd'] == pytest.approx(_JUDGE_CLI)
        assert m.role_usage['reviewer_comprehensive']['cost_usd'] == pytest.approx(_REVIEWER_CLI)
        assert m.role_usage['reviewer_comprehensive']['cost_source'] == 'cli'

    async def test_the_cell_cost_sums_every_role_at_its_own_price(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())

        assert m.cost_usd == pytest.approx(_IMPLEMENTER_AT_MIMO_PRO + _JUDGE_CLI + _REVIEWER_CLI)
        assert m.cost_source == 'mixed'

    async def test_both_breakdowns_survive_a_json_round_trip(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, workflow=_role_split_workflow())
        read_back = EvalMetrics.from_dict(json.loads(json.dumps(m.to_dict())))

        assert read_back.role_usage == m.role_usage
        assert read_back.candidate_usage == m.candidate_usage

    async def test_a_judge_cell_stamps_the_judge_alone_as_its_candidate(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base, role=RoleUnderTest.JUDGE, workflow=_role_split_workflow())

        assert m.role_usage is not None
        assert m.candidate_usage == m.role_usage['judge']


def test_unrecorded_role_usage_reads_none() -> None:
    legacy = EvalMetrics.from_dict({})

    assert legacy.role_usage is None
    assert legacy.candidate_usage is None


def _zero_work_workflow(variant: ImplementerBriefVariant, iterations: int) -> MagicMock:
    wf = _workflow()
    wf.config.implementer_brief_variant = variant
    wf.config.prices = {}
    wf.metrics.execute_iterations = iterations
    wf.artifacts.read_plan.return_value = {
        'prerequisites': [],
        'steps': [{'id': f's{i}', 'status': 'pending'} for i in range(3)],
    }
    return wf


@pytest.mark.asyncio
class TestFalseGreenAtTheEnforcedCap:
    """The false-green guard reads the cap the EXECUTE loop enforced, not max_execute_iterations.

    Under one-step a 3-step plan stops at 3 + slack = 6 iterations, far short
    of the eval default of 20, so a zero-work $0 T/T/T run must still be nulled.
    """

    async def test_one_step_run_stopped_at_its_cap_is_flagged(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(
            repo, base,
            workflow=_zero_work_workflow(ImplementerBriefVariant.ONE_STEP, 6),
        )

        assert m.tests_pass is None
        assert m.lint_clean is None
        assert m.typecheck_clean is None

    async def test_whole_plan_run_short_of_max_execute_iterations_is_not_flagged(
        self, tmp_path: Path,
    ):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(
            repo, base,
            workflow=_zero_work_workflow(ImplementerBriefVariant.WHOLE_PLAN, 6),
        )

        assert m.tests_pass is True


def _dispatched(
    role: str, model: str, source_layer: str, rule_id: str | None, served: str,
    *, rejected: tuple[str, ...] = (),
) -> DispatchedRoute:
    decision = RoutingDecision(
        model=model, effort='high', budget_usd=5.0, max_turns=120,
        source_layer=source_layer, rule_id=rule_id, rejected=rejected,
    )
    return DispatchedRoute(role, decision, served)


_CAPACITY_EXHAUSTED = 'config:model-capacity-exhausted'

_PINNED_SONNET = {
    'model': 'sonnet', 'served_model_id': 'claude-sonnet-5-5',
    'source_layer': 'config', 'rule_id': 'large-plan-steps',
    'configured_model': 'sonnet', 'rejected': [],
}

_PINNED_JUDGE = {
    'model': 'sonnet', 'served_model_id': 'claude-sonnet-5-5',
    'source_layer': 'config', 'rule_id': None,
    'configured_model': 'sonnet', 'rejected': [],
}


def _clean_routes() -> list[DispatchedRoute]:
    sonnet = _dispatched('implementer', 'sonnet', 'config', 'large-plan-steps', 'claude-sonnet-5-5')
    return [sonnet, _dispatched('judge', 'sonnet', 'config', None, 'claude-sonnet-5-5'), sonnet]


def _seated_workflow(routes: list[DispatchedRoute]) -> MagicMock:
    wf = _workflow()
    wf.config.models = ModelsConfig(implementer='sonnet', judge='sonnet')
    wf.metrics = _recorded_metrics(*((route, AgentResult(success=True, output='')) for route in routes))
    return wf


@pytest.mark.asyncio
class TestCollectMetricsRecordsDispatchedModels:
    """collect_metrics persists the workflow's dispatched routes and warns on an
    off-pin cell (task 8499)."""

    async def test_a_pinned_cell_records_each_role_once_and_does_not_warn(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _seated_workflow(_clean_routes())

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, base, workflow=wf)

        assert m.dispatched_models == {'implementer': [_PINNED_SONNET], 'judge': [_PINNED_JUDGE]}
        assert m.role_usage is not None
        assert m.role_usage.keys() == {'implementer', 'judge'}
        assert not _runner_warnings(caplog)

    async def test_a_role_without_a_seat_on_its_default_does_not_warn(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _seated_workflow([
            *_clean_routes(),
            _dispatched('resettled_adjudicator', 'opus', 'role_default', None, 'claude-opus-5-5'),
        ])

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, base, workflow=wf)

        assert m.dispatched_models is not None
        assert m.dispatched_models['resettled_adjudicator'] == [{
            'model': 'opus', 'served_model_id': 'claude-opus-5-5',
            'source_layer': 'role_default', 'rule_id': None,
            'configured_model': None, 'rejected': [],
        }]
        assert not _runner_warnings(caplog)

    async def test_an_off_pin_cell_is_recorded_and_warned_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _seated_workflow([
            *_clean_routes(),
            _dispatched('implementer', 'opus', 'policy_rule', 'large-plan-steps', 'claude-opus-5-5'),
        ])

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            m = await _collect(repo, base, workflow=wf, task_id='df_task_8499')

        assert m.dispatched_models is not None
        assert m.dispatched_models['implementer'] == [
            _PINNED_SONNET,
            {
                'model': 'opus', 'served_model_id': 'claude-opus-5-5',
                'source_layer': 'policy_rule', 'rule_id': 'large-plan-steps',
                'configured_model': 'sonnet', 'rejected': [],
            },
        ]
        [warning] = [w for w in _runner_warnings(caplog) if 'df_task_8499' in w]
        assert 'implementer' in warning
        assert 'opus' in warning
        assert 'judge' not in warning

    async def test_a_capacity_fallback_to_the_role_default_warns_with_its_rejection(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _seated_workflow([
            _dispatched(
                'implementer', 'opus', 'role_default', None, 'claude-opus-5-5',
                rejected=(_CAPACITY_EXHAUSTED,),
            ),
        ])

        with caplog.at_level(logging.WARNING, logger=_RUNNER_LOGGER):
            await _collect(repo, base, workflow=wf, task_id='df_task_8499')

        [warning] = [w for w in _runner_warnings(caplog) if 'df_task_8499' in w]
        assert 'implementer' in warning
        assert _CAPACITY_EXHAUSTED in warning

    async def test_a_workflow_with_no_recorded_routes_records_an_empty_mapping(
        self, tmp_path: Path,
    ) -> None:
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base)

        assert m.dispatched_models == {}


@pytest.mark.asyncio
class TestCollectMetricsRecordsReviewRounds:
    """collect_metrics persists every decided review round and the amendment count, while
    review_blocking_issues / review_suggestions keep their final-round meaning (task 9921)."""

    async def _blocked_then_passed(self, tmp_path: Path) -> EvalMetrics:
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _workflow()
        wf.config.prices = {}
        wf.metrics.review_rounds = (ReviewRoundCounts(1, 7), ReviewRoundCounts(0, 7))
        wf.metrics.amendment_rounds = 1
        wf.artifacts.aggregate_reviews.return_value = review_aggregation(
            [], [review_issue(f's{i}') for i in range(7)],
        )
        return await _collect(repo, base, workflow=wf)

    async def test_a_blocked_round_stays_on_the_record_after_a_later_pass(
        self, tmp_path: Path,
    ) -> None:
        m = await self._blocked_then_passed(tmp_path)

        assert m.review_rounds == [
            {'blocking': 1, 'suggestions': 7}, {'blocking': 0, 'suggestions': 7},
        ]
        assert m.amendment_rounds == 1
        assert m.review_blocking_issues == 0
        assert m.review_suggestions == 7

    async def test_the_round_fields_survive_a_json_round_trip(self, tmp_path: Path) -> None:
        m = await self._blocked_then_passed(tmp_path)

        restored = EvalMetrics.from_dict(json.loads(json.dumps(m.to_dict())))

        assert restored.review_rounds == m.review_rounds
        assert restored.amendment_rounds == m.amendment_rounds


def test_unrecorded_review_rounds_and_amendments_read_none() -> None:
    m = EvalMetrics()

    assert m.review_rounds is None
    assert m.amendment_rounds is None


@pytest.mark.asyncio
class TestFailedCollectionKeepsItsReviewRounds:
    """A cell whose metric collection raised still persists its review rounds (task 9921)."""

    async def test_a_cell_whose_collection_raised_still_records_its_review_rounds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch,
            review_rounds=(ReviewRoundCounts(1, 2), ReviewRoundCounts(0, 2)),
            amendment_rounds=1,
        )

        m = EvalMetrics.from_dict(persisted.metrics)
        assert m.review_rounds == [
            {'blocking': 1, 'suggestions': 2}, {'blocking': 0, 'suggestions': 2},
        ]
        assert m.amendment_rounds == 1

    async def test_an_unreadable_review_round_record_is_not_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch, review_rounds=object(), amendment_rounds=1,
        )

        m = EvalMetrics.from_dict(persisted.metrics)
        assert m.review_rounds is None
        assert m.amendment_rounds is None

    async def test_an_unreadable_amendment_count_is_not_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch, review_rounds=(ReviewRoundCounts(1, 2),), amendment_rounds=object(),
        )

        m = EvalMetrics.from_dict(persisted.metrics)
        assert m.review_rounds is None
        assert m.amendment_rounds is None


@pytest.mark.asyncio
async def test_a_cell_whose_collection_raised_records_no_usage_breakdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """The fallback stamps no cost-bearing field, so no breakdown sits beside a missing cell total (task 9968)."""
    persisted = await _failed_collection_cell(
        tmp_path, monkeypatch,
        invocations=((
            _dispatched('implementer', 'sonnet', 'config', None, 'claude-sonnet-5-5'),
            AgentResult(success=True, output='', cost_usd=2.0, turns=3, input_tokens=1_000),
        ),),
    )

    assert 'cost_usd' not in persisted.metrics
    assert 'role_usage' not in persisted.metrics
    assert 'candidate_usage' not in persisted.metrics


@pytest.mark.asyncio
class TestBridgeConfoundIsRecorded:
    """What shared.vllm_bridge did to a cell's claude calls reaches its EvalResult (task 9969)."""

    async def test_a_bridged_cell_records_the_cap_and_the_forced_stream(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})
        wf = _workflow()
        wf.metrics.bridge_settings = BridgeSettings(stream_forced_off=True, output_cap=8192)

        m = await _collect(repo, base, workflow=wf, endpoint_kind=EndpointKind.SELF_HOSTED_VLLM)

        assert m.bridged is True
        assert m.stream_forced_off is True
        assert m.output_cap == 8192
        record = m.to_dict()
        assert record['bridged'] is True
        assert record['stream_forced_off'] is True
        assert record['output_cap'] == 8192

    async def test_an_unbridged_cell_records_no_bridge(self, tmp_path: Path):
        repo, base = repo_with_commit(tmp_path / 'repo', {})

        m = await _collect(repo, base)

        assert m.bridged is False
        assert m.stream_forced_off is False
        assert m.output_cap is None

    async def test_a_legacy_cell_reads_back_as_not_recorded(self):
        m = EvalMetrics.from_dict({})

        assert m.bridged is None
        assert m.stream_forced_off is None
        assert m.output_cap is None

    async def test_a_cell_whose_collection_raised_still_records_its_bridge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch,
            bridge_settings=BridgeSettings(stream_forced_off=True, output_cap=8192),
        )

        m = EvalMetrics.from_dict(persisted.metrics)
        assert m.bridged is True
        assert m.stream_forced_off is True
        assert m.output_cap == 8192

    async def test_an_unreadable_bridge_record_on_a_failed_collection_is_not_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(tmp_path, monkeypatch, bridge_settings=object())

        m = EvalMetrics.from_dict(persisted.metrics)
        assert m.bridged is None
        assert m.stream_forced_off is None
        assert m.output_cap is None


async def _raising_collect(
    _wf, _wt, _task, *, role, replay_frame, sandbox_backend, endpoint_kind, outcome,
):
    raise RuntimeError('metric collection exploded')


async def _failed_collection_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, bridge_settings: object = None, failed_invocations: object = (),
    review_rounds: object = (), amendment_rounds: object = 0,
    invocations: tuple[tuple[DispatchedRoute, AgentResult], ...] = (),
) -> EvalResult:
    """The persisted cell of a run whose workflow holds these records and whose metric collection raised."""
    workflow = MagicMock()

    async def run():
        return SimpleNamespace(outcome='done')

    workflow.run = run
    workflow.config.models = ModelsConfig()
    workflow.metrics = _recorded_metrics(*invocations)
    workflow.metrics.bridge_settings = bridge_settings
    workflow.metrics.failed_invocations = failed_invocations
    workflow.metrics.review_rounds = review_rounds
    workflow.metrics.amendment_rounds = amendment_rounds
    stub_workflow_cell(monkeypatch, executor_task(tmp_path), workflow, collect=_raising_collect)
    store = ResultStore(tmp_path / 'results')

    await runner.run_eval(
        Path('/fake/task.json'), EvalConfig('qwen-vllm', 'claude', 'qwen', 'max', endpoint_kind=EndpointKind.SELF_HOSTED_VLLM),
        eval_base_config(tmp_path), usage_gate=None, store=store,
    )

    [persisted] = store.load_all()
    return persisted


_REFUSED_DEBUGGER = FailedInvocation(
    'debugger', 'claude',
    AgentResult(success=False, output='API Error: Request rejected (429)', api_error_status=429),
)
_WORKFLOW_429 = {'stage': 'workflow', 'cause': 'api_error', 'reason': 'debugger: HTTP 429'}


def _refused_zcode_debugger() -> FailedInvocation:
    run = SubprocessResult(
        stdout='', stderr=refused_stderr(429), returncode=1, duration_ms=1234, timed_out=False,
    )
    return FailedInvocation(
        'debugger', 'zcode', parse_zcode_output(run, cost_of=lambda uncached, output, cached: 0.0),
    )


def _failing_workflow(*failures: FailedInvocation) -> MagicMock:
    wf = _workflow()
    wf.metrics.failed_invocations = failures
    return wf


def _changed_repo(tmp_path: Path) -> tuple[Path, str]:
    return repo_with_commit(tmp_path / 'repo', {'lib.py': 'def f():\n    return 1\n'})


@pytest.mark.asyncio
class TestRefusalsTaintTheCell:
    """A workflow role the provider refused taints the whole cell (task 9919)."""

    async def test_a_refused_claude_debugger_taints_the_persisted_cell(self, tmp_path: Path):
        repo, base = _changed_repo(tmp_path)

        m = await _collect(repo, base, workflow=_failing_workflow(_REFUSED_DEBUGGER))

        record = m.to_dict()
        assert record['cap_tainted'] is True
        assert record['invocation_errors'] == [_WORKFLOW_429]

    async def test_a_refused_zcode_debugger_taints_the_persisted_cell(self, tmp_path: Path):
        repo, base = _changed_repo(tmp_path)

        m = await _collect(repo, base, workflow=_failing_workflow(_refused_zcode_debugger()))

        record = m.to_dict()
        assert record['cap_tainted'] is True
        assert [(r['stage'], r['cause']) for r in record['invocation_errors']] == [
            ('workflow', 'api_error'),
        ]

    async def test_an_ordinary_failure_leaves_the_cell_untainted(self, tmp_path: Path):
        repo, base = _changed_repo(tmp_path)
        content_failure = FailedInvocation(
            'debugger', 'claude', AgentResult(success=False, output='tests still failing'),
        )

        m = await _collect(repo, base, workflow=_failing_workflow(content_failure))

        assert m.cap_tainted is False
        assert m.invocation_errors is None

    async def test_a_tainted_collection_warns_once_naming_the_cell(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        repo, base = _changed_repo(tmp_path)
        caplog.set_level(logging.WARNING, logger=_RUNNER_LOGGER)

        await _collect(repo, base, workflow=_failing_workflow(_REFUSED_DEBUGGER), task_id='t-429')

        [warning] = [w for w in _runner_warnings(caplog) if 'cap_tainted' in w]
        assert 't-429' in warning


@pytest.mark.asyncio
class TestCompositeFollowsTheOutcome:
    """Only a cell whose workflow reached DONE persists a composite (task 9919)."""

    @pytest.mark.parametrize('outcome', ['blocked', 'cancelled', 'timeout'])
    async def test_an_unfinished_cell_scores_zero_though_its_tree_verifies(
        self, tmp_path: Path, outcome: str,
    ):
        repo, base = _changed_repo(tmp_path)

        m = await _collect(repo, base, outcome=outcome)

        assert m.tests_pass is True
        assert m.composite_score == 0.0

    async def test_a_done_cell_scores_its_composite(self, tmp_path: Path):
        repo, base = _changed_repo(tmp_path)

        m = await _collect(repo, base, outcome='done')

        assert m.composite_score == compute_composite(m)
        assert m.composite_score > 0

    async def test_a_blocked_cell_never_outscores_a_done_one(self, tmp_path: Path):
        repo, base = _changed_repo(tmp_path)

        blocked = await _collect(repo, base, outcome='blocked')
        done = await _collect(repo, base, outcome='done')

        assert blocked.composite_score <= done.composite_score


@pytest.mark.asyncio
class TestFailedCollectionKeepsItsTaint:
    """A refused cell whose metric collection also raised still persists its taint."""

    async def test_a_refused_cell_whose_collection_raised_is_still_tainted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch, failed_invocations=(_REFUSED_DEBUGGER,),
        )

        assert persisted.metrics['cap_tainted'] is True
        assert persisted.metrics['invocation_errors'] == [_WORKFLOW_429]

    async def test_an_unreadable_failure_record_is_not_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        persisted = await _failed_collection_cell(
            tmp_path, monkeypatch, failed_invocations=object(),
        )

        assert 'cap_tainted' not in persisted.metrics
        assert 'invocation_errors' not in persisted.metrics
