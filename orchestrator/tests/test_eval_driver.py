"""μ OFAT→matrix→confirm driver in evals/runner.py (task 2478).

Hermetic driver tests. The both-live end-to-end path and the three fan-out
stages compose the EXISTING run_eval / run_architect_eval / run_end_to_end
executors, so every test monkeypatches those executors (the test_runner_matrix
pattern) or mocks build_workflow+collect_metrics (the test_eval_architect
pattern) — no live worktree, no LLM, no cloud call.

Step map:
  step-03/04  build_eval_orch_config(architect_config=...) both-live override
  step-05/06  run_end_to_end (architect + implementer both LIVE)
  step-07/08  run_ofat_stage (role-dispatching fan-out)
  step-09/10  run_matrix_stage (architect×implementer cross product)
  step-11/12  run_confirm_stage (single winning combo × N trials)
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _campaign_gate_helpers import (
    NO_INJECTED_GATE as _NO_INJECTED_GATE,
)
from _campaign_gate_helpers import (
    CampaignGateProbe as _CampaignGateProbe,
)
from _campaign_gate_helpers import (
    assert_a_degraded_campaign_stays_ungated as _assert_a_degraded_campaign_stays_ungated,
)
from _campaign_gate_helpers import (
    assert_one_gate_serves_every_cell as _assert_one_gate_serves_every_cell,
)
from _campaign_gate_helpers import (
    assert_teardown_survives_a_failing_cell as _assert_teardown_survives_a_failing_cell,
)
from _campaign_gate_helpers import (
    assert_teardown_survives_cancellation as _assert_teardown_survives_cancellation,
)
from _campaign_gate_helpers import (
    eval_base_config as _base_config,
)
from _eval_config_lookup import named_eval_config

from orchestrator.evals.configs import EvalConfig
from orchestrator.evals.metrics import EvalMetrics, RoleUnderTest, dispatched_models, off_pin_roles
from orchestrator.evals.results import EvalResult, ResultStore
from orchestrator.routing import DispatchedRoute, PlanShape, RoutingDecision
from orchestrator.workflow import WorkflowOutcome


def _impl_cfg() -> EvalConfig:
    return EvalConfig('claude-sonnet-max', 'claude', 'sonnet', 'max')


def _arch_cfg() -> EvalConfig:
    # model!='opus' and effort!='high' so both diverge from the hardcoded pin.
    return EvalConfig('architect-sonnet-max', 'claude', 'sonnet', 'max', role=RoleUnderTest.ARCHITECT)


def _judge_cfg() -> EvalConfig:
    return EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE)


def _fake_collect_metrics(collect_side_effect: BaseException | None) -> AsyncMock:
    """A collect_metrics stand-in that honours its executor-stamp keywords."""

    async def fake_collect(
        _wf, _wt, _task, *, role, replay_frame=None, sandbox_backend=None, endpoint_kind=None,
        outcome: str | None = None,
    ):
        if collect_side_effect is not None:
            raise collect_side_effect
        return EvalMetrics(
            composite_score=0.9, tests_pass=True,
            role_under_test=role, replay_frame=replay_frame, sandbox_backend=sandbox_backend,
            endpoint_kind=endpoint_kind,
        )

    return AsyncMock(side_effect=fake_collect)


# ---------------------------------------------------------------------------
# step-03/04 — build_eval_orch_config gains an optional architect_config param.
#
# Default None keeps the current opus/claude/high architect pin byte-identical
# (every existing caller + the P1/B1 parity tripwire stay intact); a supplied
# architect_config derives models/backends/effort.architect from the candidate
# for the both-live end-to-end run, leaving implementer/reviewer unchanged.
# ---------------------------------------------------------------------------

class TestBuildEvalOrchConfigArchitectOverride:
    def test_default_none_keeps_opus_architect_pin(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base, architect_config=None)

        # Current pin, unchanged: architect stays opus/claude/high.
        assert cfg.models.architect == 'opus'
        assert cfg.backends.architect == 'claude'
        assert cfg.effort.architect == 'high'
        # Implementer still driven by the eval config under test.
        assert cfg.models.implementer == 'sonnet'
        assert cfg.backends.implementer == 'claude'
        # Reviewer still the 1× opus comprehensive reviewer.
        assert cfg.models.reviewer == 'opus'

    def test_architect_config_overrides_architect_fields(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        impl, arch = _impl_cfg(), _arch_cfg()
        cfg = build_eval_orch_config(impl, {}, base, architect_config=arch)

        # Architect now derives from the candidate (both-live end-to-end run).
        assert cfg.models.architect == arch.model        # 'sonnet' (was 'opus')
        assert cfg.backends.architect == arch.backend     # 'claude'
        assert cfg.effort.architect == arch.effort         # 'max' (was 'high')

        # Implementer / reviewer fields are untouched by the architect override.
        assert cfg.models.implementer == impl.model        # 'sonnet'
        assert cfg.backends.implementer == impl.backend
        assert cfg.models.reviewer == 'opus'
        assert cfg.backends.reviewer == 'claude'

    def test_architect_config_none_is_backward_compatible_positionally(self, tmp_path: Path):
        # The new param must be keyword-optional with a None default so every
        # existing positional caller (run_eval / run_architect_eval) is intact.
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)
        assert cfg.models.architect == 'opus'


# ---------------------------------------------------------------------------
# task 8371 — every claude-backend seat's model (implementer, architect, judge)
# that is outside the project's routing.allowed_models is admitted into the
# CELL's allowlist, so resolve_route does not silently fall back to the role
# default model. Non-claude seats are never checked against it, so never admitted.
# ---------------------------------------------------------------------------

def _endpoint_impl_cfg() -> EvalConfig:
    return EvalConfig(
        'mimo-v2.6-pro-endpoint', 'claude', 'mimo-v2.6-pro', 'high',
        env_overrides={
            'ANTHROPIC_BASE_URL': 'https://endpoint.invalid/anthropic',
            'ANTHROPIC_AUTH_TOKEN': 'dummy',
        },
    )


def _fable_arch_cfg() -> EvalConfig:
    from orchestrator.evals.configs import get_config_by_name

    arch = get_config_by_name('architect-fable-high')
    assert arch is not None
    return arch


def _off_allowlist_judge_cfg() -> EvalConfig:
    return EvalConfig('judge-fable', 'claude', 'claude-fable-5', 'medium', role=RoleUnderTest.JUDGE)


def _route(cfg, role_name: str, *, plan_shape: PlanShape | None = None, routing_tier: int = 0):
    from orchestrator.routing import RoleDefaults, RouteInputs, resolve_route

    return resolve_route(
        RouteInputs(
            role_name=role_name,
            task_id='shadow_1_a',
            task_metadata={},
            plan_shape=plan_shape,
            routing_tier=routing_tier,
            dispatch_count=0,
            role_defaults=RoleDefaults('sonnet', 'high', 5.0, 50),
        ),
        cfg,
    )


class TestBuildEvalOrchConfigAdmitsCandidateModel:
    @pytest.mark.parametrize(
        ('role_name', 'build_kwargs'),
        [
            ('implementer', lambda: {'config': _endpoint_impl_cfg()}),
            ('architect', lambda: {'config': _impl_cfg(), 'architect_config': _fable_arch_cfg()}),
            ('judge', lambda: {'config': _impl_cfg(), 'judge_config': _off_allowlist_judge_cfg()}),
            ('implementer', lambda: {'config': named_eval_config('implementer-fable52-high')}),
            ('implementer', lambda: {'config': named_eval_config('implementer-fable52-medium')}),
        ],
        ids=[
            'implementer', 'architect', 'judge',
            'fable52-high-implementer', 'fable52-medium-implementer',
        ],
    )
    def test_claude_candidate_seat_is_admitted_and_routes_unrejected(
        self, tmp_path: Path, role_name: str, build_kwargs,
    ):
        from orchestrator.evals.runner import build_eval_orch_config

        kwargs = build_kwargs()
        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(task={}, base_config=base, **kwargs)
        candidate_model = getattr(cfg.models, role_name)
        assert candidate_model not in base.routing.allowed_models

        assert candidate_model in cfg.routing.allowed_models
        decision = _route(cfg, role_name)
        assert decision.model == candidate_model
        assert decision.source_layer == 'config'
        assert decision.rejected == ()
        assert candidate_model not in base.routing.allowed_models
        assert cfg.routing.ladder == base.routing.ladder

    def test_stock_candidate_leaves_allowed_models_unchanged(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)

        assert cfg.routing.allowed_models == base.routing.allowed_models

    def test_non_claude_candidate_model_is_not_admitted(self, tmp_path: Path):
        from orchestrator.evals.configs import get_config_by_name
        from orchestrator.evals.runner import build_eval_orch_config

        codex = get_config_by_name('codex-gpt6.2-sol')
        assert codex is not None and codex.backend != 'claude'
        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(codex, {}, base)

        assert cfg.routing.allowed_models == base.routing.allowed_models


# ---------------------------------------------------------------------------
# task 8499 — the cell's routing pins every role's model against the policy
# rules it inherits from the base (large-plan-steps, the large-plan-modules
# split pair, retry-tier-up), while the same rule still matches and still
# supplies its non-model set fields.
# ---------------------------------------------------------------------------

_LARGE_BY_STEPS = PlanShape(20, ('pkg/a.py',))
_LARGE_BY_MODULES = PlanShape(3, ('a/x.py', 'b/y.py', 'c/z.py', 'd/w.py'))


def _assert_pinned_against_base_rule(base, cfg, role_name: str, **route_inputs) -> None:
    base_decision = _route(base, role_name, **route_inputs)
    model_setting_rules = {r.id for r in base.routing.rules if r.set.model is not None}
    assert base_decision.rule_id in model_setting_rules

    decision = _route(cfg, role_name, **route_inputs)
    assert decision.model == getattr(cfg.models, role_name)
    assert decision.source_layer == 'config'
    assert decision.rejected == ()
    assert decision.rule_id == base_decision.rule_id
    assert decision.max_turns == base_decision.max_turns


class TestCellRoutingPinsEveryRoleModel:
    @pytest.mark.parametrize('role_name', ['implementer', 'debugger'])
    @pytest.mark.parametrize(
        'plan_shape', [_LARGE_BY_STEPS, _LARGE_BY_MODULES], ids=['by-steps', 'by-modules'],
    )
    def test_large_plan_rule_keeps_the_candidate_model(
        self, tmp_path: Path, plan_shape: PlanShape, role_name: str,
    ):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)

        assert _route(base, role_name, plan_shape=plan_shape).model == 'opus'
        _assert_pinned_against_base_rule(base, cfg, role_name, plan_shape=plan_shape)

    @pytest.mark.parametrize(
        ('role_name', 'build_kwargs'),
        [
            ('implementer', lambda: {'config': _impl_cfg()}),
            ('implementer', lambda: {'config': _endpoint_impl_cfg()}),
            ('architect', lambda: {'config': _impl_cfg(), 'architect_config': _arch_cfg()}),
        ],
        ids=['implementer', 'off-ladder-implementer', 'architect'],
    )
    def test_retry_tier_rule_keeps_the_candidate_model(
        self, tmp_path: Path, role_name: str, build_kwargs,
    ):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(task={}, base_config=base, **build_kwargs())

        _assert_pinned_against_base_rule(base, cfg, role_name, routing_tier=1)

    def test_non_claude_candidate_on_a_large_plan_keeps_its_model(self, tmp_path: Path):
        from orchestrator.evals.configs import get_config_by_name
        from orchestrator.evals.runner import build_eval_orch_config

        codex = get_config_by_name('codex-gpt6.2-sol')
        assert codex is not None and codex.backend != 'claude'
        cfg = build_eval_orch_config(codex, {}, _base_config(tmp_path))

        decision = _route(cfg, 'implementer', plan_shape=_LARGE_BY_STEPS)
        assert decision.model == codex.model
        assert decision.model != 'opus'

    def test_building_a_cell_leaves_base_and_rule_table_intact(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)

        base_by_id = {r.id: r for r in base.routing.rules}
        assert base_by_id['large-plan-steps'].set.model == 'opus'
        assert [r.id for r in cfg.routing.rules] == [r.id for r in base.routing.rules]
        assert [r.match for r in cfg.routing.rules] == [r.match for r in base.routing.rules]
        for rule in cfg.routing.rules:
            assert rule.set.model is None
            assert rule.set.model_dump(exclude={'model'}) == (
                base_by_id[rule.id].set.model_dump(exclude={'model'})
            )

    def test_a_role_without_a_seat_on_its_default_is_not_off_pin(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        cfg = build_eval_orch_config(_impl_cfg(), {}, _base_config(tmp_path))
        names = ('implementer', 'reviewer_comprehensive', 'resettled_adjudicator')
        decisions = {name: _route(cfg, name, plan_shape=_LARGE_BY_STEPS) for name in names}

        assert decisions['resettled_adjudicator'].source_layer == 'role_default'
        assert decisions['resettled_adjudicator'].rejected == ()
        routes = [DispatchedRoute(name, decision, None) for name, decision in decisions.items()]
        assert off_pin_roles(dispatched_models(routes, cfg.models)) == []


# ---------------------------------------------------------------------------
# task 2847 BUG 2a — build_eval_orch_config pins the eval verify interpreter to
# the target's .python-version via verify_env['UV_PYTHON'], so `uv run
# pytest/ruff/pyright` runs under the worktree's own 3.13 venv. Absent a
# .python-version, no pin is injected (fail-safe).
# ---------------------------------------------------------------------------

class TestBuildEvalOrchConfigVerifyPythonPin:
    def test_pins_uv_python_from_project_python_version(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        # The target project_root pins 3.13 (df fixtures do); base carries a
        # pre-existing verify_env key that must survive the merge.
        (tmp_path / '.python-version').write_text('3.13\n')
        base = _base_config(tmp_path).model_copy(
            update={'verify_env': {'PRESET': 'x'}},
        )
        task = {'project_root': str(tmp_path)}

        cfg = build_eval_orch_config(_impl_cfg(), task, base)

        # Base/profiled keys preserved; the pin is added and wins on conflict.
        assert cfg.verify_env == {'PRESET': 'x', 'UV_PYTHON': '3.13'}

    def test_no_pin_when_project_has_no_python_version(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        # No .python-version under project_root → inject nothing (fail-safe):
        # verify_env is left exactly as the profiled/base value.
        base = _base_config(tmp_path).model_copy(
            update={'verify_env': {'PRESET': 'x'}},
        )
        task = {'project_root': str(tmp_path)}

        cfg = build_eval_orch_config(_impl_cfg(), task, base)

        assert cfg.verify_env == {'PRESET': 'x'}
        assert 'UV_PYTHON' not in cfg.verify_env


# ---------------------------------------------------------------------------
# _Sentinel: a short-circuit exception reused by the verify-pin capturing test
# below (test_run_eval_verify_pin_follows_project_root_not_worktree) to abort
# run_eval right after build_eval_orch_config is called, without doing any real
# workflow/worktree work. (Task 2851's worktree-threading guards that formerly
# lived here were removed with the `worktree` param in task 2875.)
# ---------------------------------------------------------------------------

class _Sentinel(Exception):
    """Short-circuit sentinel raised by a capturing build stand-in mid-run_eval."""


# ---------------------------------------------------------------------------
# task 2875 — the eval verify UV_PYTHON pin follows the target project_root's
# CURRENT checkout, NOT the eval worktree checked out at an old pre_task_commit.
# run_eval threads the worktree it reuses/creates into build_eval_orch_config;
# post-2851 build sourced the pin from THAT worktree, which for older fixtures
# predates .python-version → no pin → uv default 3.14t → aiosqlite failure.
#
# A call-site capturing test (decision 3): wrap the REAL build to record
# verify_env then short-circuit via _Sentinel. It is RED on current code
# (worktree threaded → pin follows the pinless worktree → no UV_PYTHON) and
# stays invariant across step-4's removal of the `worktree` param — it never
# references `worktree=`, so **kwargs absorbs whatever the call site forwards.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_eval_verify_pin_follows_project_root_not_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from orchestrator.evals import runner

    # project_root's CURRENT checkout pins 3.13 (df fixtures do); the eval
    # worktree — checked out at an old pre_task_commit — carries NO
    # .python-version (the fixture divergence this task guards against).
    project_root = tmp_path / 'proj'
    project_root.mkdir()
    (project_root / '.python-version').write_text('3.13\n')
    wt = tmp_path / 'wt'
    wt.mkdir()

    # Capture the REAL build's verify_env, then short-circuit before any
    # workflow/worktree work. **kwargs swallows whatever the call site forwards
    # (memory_endpoint / judge_config / — today — worktree), so this test is
    # agnostic to step-4's removal of the worktree kwarg.
    real_build = runner.build_eval_orch_config
    captured: dict = {}

    def _capture_build(config, task, base_config=None, **kwargs):
        cfg = real_build(config, task, base_config, **kwargs)
        captured['verify_env'] = dict(cfg.verify_env)
        raise _Sentinel

    monkeypatch.setattr(runner, 'build_eval_orch_config', _capture_build)
    # run_eval checks its frozen plan before anything else, so the fixture has one.
    monkeypatch.setattr(
        runner, 'load_task',
        lambda _p: {
            'id': 't', 'project_root': str(project_root),
            'plan': {'steps': [{'id': 's1', 'status': 'pending'}]},
        },
    )

    # worktree_path=wt short-circuits create_eval_worktree and binds the eval
    # worktree; the build call is NOT inside a try, so _Sentinel propagates.
    with pytest.raises(_Sentinel):
        await runner.run_eval(
            tmp_path / 'task.json', _impl_cfg(),
            base_config=_base_config(project_root), worktree_path=wt,
        )

    # The verify pin follows project_root's 3.13, NOT the pinless worktree.
    assert captured['verify_env'].get('UV_PYTHON') == '3.13', (
        "eval verify UV_PYTHON must pin from project_root's current checkout "
        f"(3.13), got {captured['verify_env'].get('UV_PYTHON')!r}"
    )


# ---------------------------------------------------------------------------
# task 2875 amendment — the SAME project_root-sourced verify pin must hold for
# the OTHER both-live executor, run_end_to_end, not run_eval alone (reviewer
# test-coverage finding). run_end_to_end has NO worktree_path param — it always
# create_eval_worktree()s a fresh worktree at the fixture's old pre_task_commit —
# so this capturing test fakes that boundary and asserts the pin still follows
# project_root's CURRENT checkout. (run_architect_eval calls build_eval_orch_
# config identically but INSIDE a try/finally, so a _Sentinel short-circuit is
# swallowed there; its build path stays covered by the build-level
# TestBuildEvalOrchConfigVerifyPythonPin, which asserts the pin sources from
# task['project_root'].)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_end_to_end_verify_pin_follows_project_root_not_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from orchestrator.evals import runner

    # project_root's CURRENT checkout pins 3.13; the eval worktree
    # create_eval_worktree returns (checked out at an old pre_task_commit) carries
    # NO .python-version — the fixture divergence this task guards against.
    project_root = tmp_path / 'proj'
    project_root.mkdir()
    (project_root / '.python-version').write_text('3.13\n')
    wt = tmp_path / 'wt'
    wt.mkdir()

    real_build = runner.build_eval_orch_config
    captured: dict = {}

    def _capture_build(config, task, base_config=None, **kwargs):
        cfg = real_build(config, task, base_config, **kwargs)
        captured['verify_env'] = dict(cfg.verify_env)
        raise _Sentinel

    async def fake_create_wt(*_a, **_k):
        # run_end_to_end has no worktree_path param — it ALWAYS creates a fresh
        # worktree; return the pinless one without any real git work.
        return wt, 'run-e2e'

    monkeypatch.setattr(runner, 'create_eval_worktree', fake_create_wt)
    monkeypatch.setattr(runner, 'build_eval_orch_config', _capture_build)
    monkeypatch.setattr(
        runner, 'load_task',
        lambda _p: {
            'id': 't', 'project_root': str(project_root),
            'pre_task_commit': 'basecommit',
        },
    )

    # build_eval_orch_config is called OUTSIDE run_end_to_end's try block, so
    # _Sentinel propagates cleanly (mirrors the run_eval capturing test above).
    with pytest.raises(_Sentinel):
        await runner.run_end_to_end(
            tmp_path / 'task.json', _arch_cfg(), _impl_cfg(),
            base_config=_base_config(project_root),
        )

    # The verify pin follows project_root's 3.13, NOT the pinless worktree.
    assert captured['verify_env'].get('UV_PYTHON') == '3.13', (
        "eval end-to-end verify UV_PYTHON must pin from project_root's current "
        f"checkout (3.13), got {captured['verify_env'].get('UV_PYTHON')!r}"
    )


# ---------------------------------------------------------------------------
# step-01/02 — build_eval_orch_config gains an optional judge_config param.
#
# Default None keeps the current sonnet/medium/claude judge pin byte-identical
# (every existing caller + the P1/B1 parity tripwire stay intact); a supplied
# judge_config derives ONLY models.judge / effort.judge from the candidate for
# the judge OFAT axis, leaving backends.judge / budgets.judge PINNED (always-
# Claude read-only judge) and implementer/architect/reviewer untouched.
# ---------------------------------------------------------------------------

class TestBuildEvalOrchConfigJudgeOverride:
    def test_default_none_keeps_sonnet_judge_pin(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base, judge_config=None)

        # Current pin, unchanged (byte-identical parity tripwire): the completion
        # judge stays sonnet/medium/claude at its pinned 0.50 budget.
        assert cfg.models.judge == 'sonnet'
        assert cfg.effort.judge == 'medium'
        assert cfg.budgets.judge == 0.50
        assert cfg.backends.judge == 'claude'
        # Implementer / architect / reviewer are untouched by the judge knob.
        assert cfg.models.implementer == 'sonnet'
        assert cfg.models.architect == 'opus'
        assert cfg.models.reviewer == 'opus'

    def test_judge_config_overrides_judge_model_and_effort(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        # model!='sonnet' AND effort!='medium' so BOTH derived fields diverge.
        judge = EvalConfig('judge-haiku-high', 'claude', 'haiku', 'high', role=RoleUnderTest.JUDGE)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base, judge_config=judge)

        # The judge's model/effort now derive from the candidate (judge OFAT axis).
        assert cfg.models.judge == 'haiku'
        assert cfg.effort.judge == 'high'
        # Backend and budget stay PINNED (not derived) — always-Claude read-only judge.
        assert cfg.backends.judge == 'claude'
        assert cfg.budgets.judge == 0.50
        # Implementer / architect / reviewer are untouched by the judge override.
        assert cfg.models.implementer == 'sonnet'
        assert cfg.models.architect == 'opus'
        assert cfg.models.reviewer == 'opus'

    def test_judge_config_none_backward_compatible_positionally(self, tmp_path: Path):
        # The new param must be keyword-optional with a None default so every
        # existing positional caller (run_eval / run_end_to_end) is intact.
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)
        assert cfg.models.judge == 'sonnet'


# ---------------------------------------------------------------------------
# step-03/04 — run_eval threads judge_config into build_eval_orch_config, and
# when supplied RELABELS the result to the judge candidate and stamps
# metrics['role_under_test']='judge' (mirrors run_end_to_end's end_to_end stamp).
#
# The implementer stays PINNED to `config` (only the judge varies); the label
# must key on the judge candidate (not the pinned implementer, which would
# collide both judge rows) so select_survivors groups judge runs as their own
# OFAT axis. Boundaries mocked (the _run_end_to_end_hermetic pattern):
# create_eval_worktree / build_workflow / collect_metrics / load_task, and the
# injected result store. judge_config=None → byte-identical to today.
# ---------------------------------------------------------------------------

def _judge_task(tmp_path: Path) -> dict:
    # run_eval raises without a non-empty plan (the frozen plan it scores).
    return {
        'id': 'df_task_judge',
        'project_root': str(tmp_path),
        'pre_task_commit': 'basecommit',
        'task_definition': {'title': 'W', 'description': 'd'},
        'modules': ['pkg/mod.py'],
        'plan': {'steps': [{'id': 's1', 'status': 'pending'}]},
    }


async def _run_eval_hermetic(
    config: EvalConfig,
    base,
    task: dict,
    monkeypatch: pytest.MonkeyPatch,
    *,
    judge_config: EvalConfig | None = None,
    outcome: WorkflowOutcome = WorkflowOutcome.DONE,
    gate=None,
    injected_gate=_NO_INJECTED_GATE,
    run_side_effect: BaseException | None = None,
    collect_side_effect: BaseException | None = None,
    worktree_path: Path | None = None,
    dispatched_routes: Iterable[DispatchedRoute] = (),
):
    """Drive run_eval with the worktree/workflow/metrics boundaries mocked.

    Returns ``(result, captured)`` where ``captured['build_workflow']`` is the
    kwargs dict build_workflow received (for asserting the threaded config) and
    ``captured['create_wt']`` the worktree-creation mock (its return value is
    the created ``(worktree, run_id)``). ``worktree_path=`` forwards to
    run_eval's worktree-reuse parameter.

    The cell's gate builder is replaced UNCONDITIONALLY (task 4427): runner's
    ``owned_usage_gate`` is rebound to the real context manager with
    ``captured['build_gate']`` as its ``factory``. It has to be: the packaged
    default is ``usage_cap.enabled: true``, so the real builder would otherwise
    construct a live ``UsageGate`` off ``_base_config``'s resolved cap block —
    touching the filesystem for probe dirs and account state, and leaving
    whether the gate resolves to ``None`` dependent on whatever credentials the
    test machine happens to export. ``gate=`` sets what that factory returns
    (default ``None``, i.e. the ungated cell every pre-4427 case here already
    meant).

    ``injected_gate=`` forwards to ``run_eval``'s own ``usage_gate=`` parameter —
    a gate a campaign owner already built, which this cell must use without
    tearing down. Omitted, no argument is passed at all (the owned path);
    ``injected_gate=None`` passes an explicit ``None``, which is NOT the same
    thing. ``run_side_effect`` / ``collect_side_effect`` make ``workflow.run()``
    / ``collect_metrics`` raise, the two ways a cell can fail after the gate is
    resolved — which is what proves the owned teardown really is in a
    ``finally``.

    The fake workflow carries the cell config build_workflow received and
    ``dispatched_routes=`` as the routes its invocations ran on.
    """
    from orchestrator.evals import eval_gate, runner

    captured: dict = {}
    mock_create_wt = AsyncMock(return_value=(Path('/fake/wt'), 'run-eval'))

    fake_wf = MagicMock()
    fake_wf.run = AsyncMock(
        return_value=SimpleNamespace(outcome=outcome), side_effect=run_side_effect,
    )
    fake_wf.metrics.dispatched_routes = dispatched_routes

    def fake_build_workflow(**kwargs):
        captured['build_workflow'] = kwargs
        fake_wf.config = kwargs['config']
        return fake_wf

    mock_collect = _fake_collect_metrics(collect_side_effect)
    mock_store = MagicMock(spec=ResultStore)
    mock_build_gate = AsyncMock(return_value=gate)

    monkeypatch.setattr(runner, 'create_eval_worktree', mock_create_wt)
    monkeypatch.setattr(runner, 'build_workflow', fake_build_workflow)
    monkeypatch.setattr(runner, 'collect_metrics', mock_collect)
    monkeypatch.setattr(runner, 'load_task', lambda _p: task)
    monkeypatch.setattr(
        runner, 'owned_usage_gate',
        functools.partial(eval_gate.owned_usage_gate, factory=mock_build_gate),
    )
    captured['build_gate'] = mock_build_gate
    captured['wf'] = fake_wf
    captured['save'] = mock_store.save
    captured['collect'] = mock_collect
    captured['create_wt'] = mock_create_wt

    extra: dict[str, Any] = (
        {} if injected_gate is _NO_INJECTED_GATE else {'usage_gate': injected_gate}
    )
    result = await runner.run_eval(
        Path('/fake/task.json'), config, base, judge_config=judge_config,
        worktree_path=worktree_path, store=mock_store, **extra,
    )
    return result, captured


@pytest.mark.asyncio
class TestRunEvalJudgeConfig:
    async def test_judge_config_threads_into_config_and_relabels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        base = _base_config(tmp_path)
        impl = EvalConfig('claude-sonnet-max', 'claude', 'sonnet', 'max')
        judge = EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE)
        result, captured = await _run_eval_hermetic(
            impl, base, _judge_task(tmp_path), monkeypatch, judge_config=judge,
        )

        # (a) judge_config threaded into build_eval_orch_config → the judge model
        # derives from the candidate while the implementer stays PINNED to `config`.
        cfg = captured['build_workflow']['config']
        assert cfg.models.judge == 'haiku'          # the judge varies
        assert cfg.models.implementer == 'sonnet'    # implementer PINNED (NOT the judge model)

        # (b) result RELABELED to the judge candidate (so per-judge composite rows
        # don't collide on the pinned implementer name) and tagged role_under_test.
        assert result.config_name == 'judge-haiku'
        assert result.metrics['role_under_test'] == 'judge'

    async def test_no_judge_config_is_byte_identical(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        base = _base_config(tmp_path)
        impl = EvalConfig('claude-sonnet-max', 'claude', 'sonnet', 'max')
        result, captured = await _run_eval_hermetic(
            impl, base, _judge_task(tmp_path), monkeypatch,
        )

        # judge_config defaults None → label is the implementer config name, the
        # judge stays the sonnet incumbent, and the cell is an implementer cell.
        assert result.config_name == 'claude-sonnet-max'
        assert captured['build_workflow']['config'].models.judge == 'sonnet'
        assert result.metrics.get('role_under_test') == RoleUnderTest.IMPLEMENTER


# ---------------------------------------------------------------------------
# step-05/06 — run_end_to_end: the ONE both-live executor (architect LIVE +
# implementer LIVE). It builds the both-live orch config
# (build_eval_orch_config(architect_config=arch)) and constructs the workflow
# via build_workflow(initial_plan=None) so the architect plans live and feeds
# the live implementer — the only place the plan-style/implementer coupling
# question exists (PRD decision 9). Boundaries mocked (test_eval_architect
# pattern): create_eval_worktree / build_workflow / collect_metrics / load_task,
# and the injected result store. GitOps/scheduler/briefing/mcp construct for
# real (I/O-free) so the config threaded into build_workflow is the genuine
# article we assert on.
# ---------------------------------------------------------------------------

def _e2e_task(tmp_path: Path) -> dict:
    return {
        'id': 'df_task_e2e',
        'project_root': str(tmp_path),
        'pre_task_commit': 'basecommit123',
        'task_definition': {'title': 'Widget', 'description': 'build the widget'},
        'modules': ['pkg/mod.py'],
    }


async def _run_end_to_end_hermetic(
    arch_cfg: EvalConfig,
    impl_cfg: EvalConfig,
    base,
    task: dict,
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: WorkflowOutcome = WorkflowOutcome.DONE,
    gate=None,
    injected_gate=_NO_INJECTED_GATE,
    run_side_effect: BaseException | None = None,
    collect_side_effect: BaseException | None = None,
    dispatched_routes: Iterable[DispatchedRoute] = (),
):
    """Drive run_end_to_end with the worktree/workflow/metrics boundaries mocked.

    Returns ``(result, captured, mocks)`` where ``captured['build_workflow']``
    is the kwargs dict build_workflow received (for asserting config + plan)
    and ``mocks['build_gate']`` is the gate factory the cell's
    ``owned_usage_gate`` was bound to.

    The gate knobs (``gate`` / ``injected_gate`` / ``run_side_effect`` /
    ``collect_side_effect``) and ``dispatched_routes`` mean exactly what they
    mean in :func:`_run_eval_hermetic` — see its docstring for why the builder
    is replaced unconditionally.
    """
    from orchestrator.evals import eval_gate, runner

    captured: dict = {}
    mock_create_wt = AsyncMock(return_value=(Path('/fake/wt'), 'run-e2e'))

    fake_wf = MagicMock()
    fake_wf.run = AsyncMock(
        return_value=SimpleNamespace(outcome=outcome), side_effect=run_side_effect,
    )
    fake_wf.metrics.dispatched_routes = dispatched_routes

    def fake_build_workflow(**kwargs):
        captured['build_workflow'] = kwargs
        fake_wf.config = kwargs['config']
        return fake_wf

    mock_collect = _fake_collect_metrics(collect_side_effect)
    mock_store = MagicMock(spec=ResultStore)
    mock_build_gate = AsyncMock(return_value=gate)

    monkeypatch.setattr(runner, 'create_eval_worktree', mock_create_wt)
    monkeypatch.setattr(runner, 'build_workflow', fake_build_workflow)
    monkeypatch.setattr(runner, 'collect_metrics', mock_collect)
    monkeypatch.setattr(runner, 'load_task', lambda _p: task)
    monkeypatch.setattr(
        runner, 'owned_usage_gate',
        functools.partial(eval_gate.owned_usage_gate, factory=mock_build_gate),
    )

    extra: dict[str, Any] = (
        {} if injected_gate is _NO_INJECTED_GATE else {'usage_gate': injected_gate}
    )
    result = await runner.run_end_to_end(
        Path('/fake/task.json'), arch_cfg, impl_cfg, base, store=mock_store, **extra,
    )
    return result, captured, {
        'collect': mock_collect, 'save': mock_store.save, 'wf': fake_wf,
        'build_gate': mock_build_gate, 'create_wt': mock_create_wt,
    }


@pytest.mark.asyncio
class TestRunEndToEnd:
    async def test_builds_both_live_config_and_live_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        base = _base_config(tmp_path)
        arch, impl = _arch_cfg(), _impl_cfg()
        _result, captured, _ = await _run_end_to_end_hermetic(
            arch, impl, base, _e2e_task(tmp_path), monkeypatch,
        )

        # (a) both-live orch config: architect AND implementer from the candidates.
        kw = captured['build_workflow']
        cfg = kw['config']
        assert cfg.models.architect == arch.model      # architect LIVE (sonnet)
        assert cfg.models.implementer == impl.model     # implementer LIVE (sonnet)
        assert cfg.backends.architect == arch.backend

        # (b) build_workflow gets initial_plan=None → the architect plans LIVE
        # (NOT a frozen plan handed in like run_eval does).
        assert kw['initial_plan'] is None

    async def test_result_encodes_combo_and_tags_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        base = _base_config(tmp_path)
        arch, impl = _arch_cfg(), _impl_cfg()
        result, _captured, mocks = await _run_end_to_end_hermetic(
            arch, impl, base, _e2e_task(tmp_path), monkeypatch,
        )

        # (c) config_name encodes BOTH the architect and implementer ids.
        assert arch.name in result.config_name
        assert impl.name in result.config_name
        # role_under_test stamped 'end_to_end' (distinct from implementer/architect).
        assert result.metrics['role_under_test'] == 'end_to_end'
        assert result.task_id == 'df_task_e2e'
        assert result.outcome == 'done'

        # (d) persisted through the injected store — the very cell returned.
        mocks['save'].assert_called_once()
        assert mocks['save'].call_args.args[0] is result


@pytest.mark.asyncio
class TestEndToEndCarriesReplayFrame:
    """The live architect of a both-live cell is replay-framed and stamped (4844)."""

    async def test_workflow_architect_is_briefed_with_the_replay_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.agents.briefing import BriefingAssembler
        from orchestrator.evals.replay_frame import (
            ReplayFramedBriefingAssembler,
            build_replay_frame_block,
        )

        _result, captured, _ = await _run_end_to_end_hermetic(
            _arch_cfg(), _impl_cfg(), _base_config(tmp_path),
            _e2e_task(tmp_path), monkeypatch,
        )

        briefing = captured['build_workflow']['briefing']
        assert isinstance(briefing, ReplayFramedBriefingAssembler)
        t = {'id': 'df_task_e2e', 'title': 'Widget', 'description': 'build the widget'}
        production = BriefingAssembler(captured['build_workflow']['config'])
        assert await briefing.build_architect_prompt(t, context='CTX') == (
            await production.build_architect_prompt(t, context='CTX')
            + build_replay_frame_block('basecommit123')
        )

    async def test_end_to_end_cell_is_stamped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals.replay_frame import REPLAY_FRAME_ID

        result, _captured, _ = await _run_end_to_end_hermetic(
            _arch_cfg(), _impl_cfg(), _base_config(tmp_path),
            _e2e_task(tmp_path), monkeypatch,
        )

        assert result.metrics['replay_frame'] == REPLAY_FRAME_ID

    async def test_stamp_survives_metric_collection_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals.replay_frame import REPLAY_FRAME_ID

        result, _captured, _ = await _run_end_to_end_hermetic(
            _arch_cfg(), _impl_cfg(), _base_config(tmp_path),
            _e2e_task(tmp_path), monkeypatch, collect_side_effect=RuntimeError('x'),
        )

        assert result.metrics['replay_frame'] == REPLAY_FRAME_ID

    async def test_frozen_plan_implementer_path_is_not_framed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals.replay_frame import ReplayFramedBriefingAssembler

        result, captured = await _run_eval_hermetic(
            _impl_cfg(), _base_config(tmp_path), _judge_task(tmp_path), monkeypatch,
        )

        assert not isinstance(
            captured['build_workflow']['briefing'], ReplayFramedBriefingAssembler,
        )
        assert result.metrics.get('replay_frame') is None


# ---------------------------------------------------------------------------
# task 6738 — the workflow-cell executors through their public entry points.
# Each adapter normalises to ``(result, captured)``, ``captured`` holding the
# mocks (``save``, ``collect``, ``create_wt``) and ``build_workflow`` kwargs.
# ---------------------------------------------------------------------------

async def _cell_via_run_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw):
    result, captured = await _run_eval_hermetic(
        _impl_cfg(), _base_config(tmp_path), _judge_task(tmp_path), monkeypatch, **kw,
    )
    return result, captured


async def _cell_via_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw):
    result, captured = await _run_eval_hermetic(
        _impl_cfg(), _base_config(tmp_path), _judge_task(tmp_path), monkeypatch,
        judge_config=_judge_cfg(), **kw,
    )
    return result, captured


async def _cell_via_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw):
    result, captured, mocks = await _run_end_to_end_hermetic(
        _arch_cfg(), _impl_cfg(), _base_config(tmp_path), _e2e_task(tmp_path),
        monkeypatch, **kw,
    )
    return result, {**captured, **mocks}


def _role_cells():
    from orchestrator.evals.replay_frame import REPLAY_FRAME_ID

    return [
        pytest.param(_cell_via_run_eval, RoleUnderTest.IMPLEMENTER, None, id='implementer'),
        pytest.param(_cell_via_judge, RoleUnderTest.JUDGE, None, id='judge'),
        pytest.param(
            _cell_via_end_to_end, RoleUnderTest.END_TO_END, REPLAY_FRAME_ID,
            id='end_to_end',
        ),
    ]


@pytest.mark.asyncio
class TestExecutorsStampTheirRole:
    """Each executor hands its role (and frame, when framed) to collect_metrics.

    A cell whose collection raised still carries the stamps the executor knows.
    """

    async def test_run_eval_cell_is_an_implementer_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        _result, captured = await _cell_via_run_eval(tmp_path, monkeypatch)

        captured['collect'].assert_awaited_once()
        assert captured['collect'].await_args.kwargs['role'] is RoleUnderTest.IMPLEMENTER
        persisted = captured['save'].call_args.args[0]
        assert persisted.metrics['role_under_test'] == RoleUnderTest.IMPLEMENTER

    async def test_judge_cell_hands_the_judge_role_to_collection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        result, captured = await _cell_via_judge(tmp_path, monkeypatch)

        assert captured['collect'].await_args.kwargs['role'] is RoleUnderTest.JUDGE
        assert result.config_name == 'judge-haiku'
        assert result.metrics['role_under_test'] == 'judge'

    async def test_end_to_end_cell_hands_role_and_frame_to_collection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals.replay_frame import REPLAY_FRAME_ID

        _result, captured = await _cell_via_end_to_end(tmp_path, monkeypatch)

        kwargs = captured['collect'].await_args.kwargs
        assert kwargs['role'] is RoleUnderTest.END_TO_END
        assert kwargs['replay_frame'] == REPLAY_FRAME_ID

    @pytest.mark.parametrize(('drive', 'role', 'frame'), _role_cells())
    async def test_role_survives_a_failed_collection(
        self, drive, role: RoleUnderTest, frame: str | None,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        _result, captured = await drive(
            tmp_path, monkeypatch, collect_side_effect=RuntimeError('x'),
        )

        persisted = captured['save'].call_args.args[0]
        assert persisted.metrics['role_under_test'] == role
        assert persisted.metrics.get('replay_frame') == frame


_CELL_EXECUTORS = [
    pytest.param(_cell_via_run_eval, id='run_eval'),
    pytest.param(_cell_via_end_to_end, id='run_end_to_end'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('drive', _CELL_EXECUTORS)
class TestWorkflowCellContract:
    """What every workflow cell guarantees, whichever executor ran it."""

    @pytest.mark.parametrize(
        ('failure', 'outcome'),
        [(TimeoutError(), 'timeout'), (RuntimeError('boom'), 'blocked')],
        ids=['timed_out', 'raised'],
    )
    async def test_a_failed_workflow_persists_its_outcome(
        self, drive, failure: BaseException, outcome: str,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        result, captured = await drive(tmp_path, monkeypatch, run_side_effect=failure)

        assert result.outcome == outcome
        assert captured['save'].call_args.args[0].outcome == outcome

    @pytest.mark.parametrize(
        'run_side_effect', [TimeoutError(), RuntimeError('boom'), None],
        ids=['timed_out', 'raised', 'healthy'],
    )
    async def test_collection_is_handed_the_cell_outcome(
        self, drive, run_side_effect: BaseException | None,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        result, captured = await drive(tmp_path, monkeypatch, run_side_effect=run_side_effect)

        assert captured['collect'].await_args.kwargs['outcome'] == result.outcome

    async def test_the_saved_cell_is_the_result_at_the_created_worktree(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        result, captured = await drive(tmp_path, monkeypatch)

        worktree, run_id = captured['create_wt'].return_value
        captured['save'].assert_called_once()
        assert captured['save'].call_args.args[0] is result
        assert result.run_id == run_id
        assert result.worktree_path == str(worktree)
        assert result.wall_clock_ms >= 0

    async def test_a_failed_collection_still_records_the_dispatched_models(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        decision = RoutingDecision(
            model='sonnet', effort='max', budget_usd=10.0, max_turns=120,
            source_layer='config', rule_id=None,
        )
        route = DispatchedRoute('implementer', decision, 'claude-sonnet-5-5')

        result, _captured = await drive(
            tmp_path, monkeypatch, dispatched_routes=[route],
            collect_side_effect=RuntimeError('x'),
        )

        assert result.metrics['dispatched_models'] == {'implementer': [{
            'model': 'sonnet', 'served_model_id': 'claude-sonnet-5-5',
            'source_layer': 'config', 'rule_id': None,
            'configured_model': 'sonnet', 'rejected': [],
        }]}

    async def test_an_unreadable_dispatch_record_still_saves_the_failed_cell(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        result, captured = await drive(
            tmp_path, monkeypatch, dispatched_routes=_UnreadableRoutes(),
            collect_side_effect=RuntimeError('x'),
        )

        assert captured['save'].call_args.args[0] is result
        assert result.metrics['dispatched_models'] is None
        assert 'role_under_test' in result.metrics


class _UnreadableRoutes:
    """A dispatched-route record that raises when read."""

    def __iter__(self) -> Iterator[DispatchedRoute]:
        raise RuntimeError('unreadable')


@pytest.mark.asyncio
class TestRunEvalPlan:
    async def test_a_planless_fixture_fails_before_any_worktree_exists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner

        task = {k: v for k, v in _judge_task(tmp_path).items() if k != 'plan'}
        with pytest.raises(ValueError, match='df_task_judge'):
            await _run_eval_hermetic(_impl_cfg(), _base_config(tmp_path), task, monkeypatch)

        create_wt = runner.create_eval_worktree
        assert isinstance(create_wt, AsyncMock)
        create_wt.assert_not_awaited()

    async def test_a_reused_worktree_resumes_its_relocated_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.workflow import _meta_root_for_worktree

        wt = tmp_path / 'wt'
        wt.mkdir()
        resumed = {'steps': [{'id': 's1', 'status': 'done'}, {'id': 's2', 'status': 'pending'}]}
        meta_root = _meta_root_for_worktree(wt)
        meta_root.mkdir(parents=True)
        (meta_root / 'plan.json').write_text(json.dumps(resumed))

        result, captured = await _run_eval_hermetic(
            _impl_cfg(), _base_config(tmp_path), _judge_task(tmp_path), monkeypatch,
            worktree_path=wt,
        )

        captured['create_wt'].assert_not_awaited()
        assert result.run_id == 'wt'
        assert result.worktree_path == str(wt)
        assert captured['build_workflow']['initial_plan'] == resumed


# ---------------------------------------------------------------------------
# task 4427 — run_eval / run_end_to_end gain the same injected-gate contract
# run_architect_eval got: build-and-tear-down only when the caller supplied
# nothing; use-and-leave-alone when a campaign owner handed one down.
#
# These two paths had ZERO gate coverage before this task — nothing outside
# test_eval_architect.py ever exercised the seam — and they also never tore
# their OWN gate down (469a2b5bd0 closed that leak for run_architect_eval
# alone), so the owned-path teardown pins below are closing a pre-existing bug
# as well as pinning new behaviour.
# ---------------------------------------------------------------------------

# The two executors differ only in their hermetic driver's arity and in where
# it parks the patched builder, so the contract is pinned ONCE and parametrized
# over them rather than cloned class-for-class. Each adapter normalises to
# ``(result, build_workflow_kwargs, build_gate_mock)``.

async def _drive_run_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **gate_kw):
    result, captured = await _run_eval_hermetic(
        _impl_cfg(), _base_config(tmp_path), _judge_task(tmp_path), monkeypatch,
        **gate_kw,
    )
    return result, captured['build_workflow'], captured['build_gate']


async def _drive_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **gate_kw):
    result, captured, mocks = await _run_end_to_end_hermetic(
        _arch_cfg(), _impl_cfg(), _base_config(tmp_path), _e2e_task(tmp_path),
        monkeypatch, **gate_kw,
    )
    return result, captured['build_workflow'], mocks['build_gate']


_GATE_EXECUTORS = [
    pytest.param(_drive_run_eval, id='run_eval'),
    pytest.param(_drive_run_end_to_end, id='run_end_to_end'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('drive', _GATE_EXECUTORS)
class TestInjectedGateContract:
    async def test_injected_gate_reaches_the_workflow(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        gate = make_gate_mock()
        _result, wf_kwargs, build_gate = await drive(
            tmp_path, monkeypatch, injected_gate=gate,
        )

        assert wf_kwargs['usage_gate'] is gate
        # The hoist is pointless if the cell builds one anyway.
        build_gate.assert_not_awaited()

    async def test_injected_gate_is_never_torn_down(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Shutting down a borrowed gate would take failover from every sibling."""
        from shared.testing import make_gate_mock

        gate = make_gate_mock()
        await drive(tmp_path, monkeypatch, injected_gate=gate)

        gate.shutdown.assert_not_awaited()

    async def test_injected_gate_survives_a_failing_workflow(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        gate = make_gate_mock()
        result, _wf_kwargs, _build_gate = await drive(
            tmp_path, monkeypatch, injected_gate=gate,
            run_side_effect=RuntimeError('workflow exploded'),
        )

        assert result.outcome == 'blocked'
        gate.shutdown.assert_not_awaited()

    async def test_explicit_none_means_ungated_not_unset(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """A campaign that degraded to ungated must not have cells rebuild."""
        _result, wf_kwargs, build_gate = await drive(
            tmp_path, monkeypatch, injected_gate=None,
        )

        build_gate.assert_not_awaited()
        assert wf_kwargs['usage_gate'] is None

    async def test_owned_gate_is_built_and_torn_down(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Closes a pre-existing leak: neither executor shut its own gate down."""
        from shared.testing import make_gate_mock

        gate = make_gate_mock()
        _result, wf_kwargs, build_gate = await drive(
            tmp_path, monkeypatch, gate=gate,
        )

        build_gate.assert_awaited_once()
        assert wf_kwargs['usage_gate'] is gate
        gate.shutdown.assert_awaited_once()

    @pytest.mark.parametrize(
        'failure', ['run', 'collect'],
        ids=['workflow_run_raises', 'collect_metrics_raises'],
    )
    async def test_owned_gate_teardown_is_in_a_finally(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
    ):
        """Both post-gate failure shapes must still reach the teardown.

        A cell that failed is the one most likely to have hit a cap, i.e. the
        one holding a live account-resume probe loop — leaking there leaks
        exactly where it costs most.
        """
        from shared.testing import make_gate_mock

        gate = make_gate_mock()
        boom = RuntimeError('boom')
        kwargs: dict[str, Any] = (
            {'run_side_effect': boom} if failure == 'run'
            else {'collect_side_effect': boom}
        )
        await drive(tmp_path, monkeypatch, gate=gate, **kwargs)

        gate.shutdown.assert_awaited_once()

    async def test_a_failing_owned_shutdown_never_damages_the_cell(
        self, drive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        """Best-effort teardown, mirroring run_architect_eval's finally."""
        import logging

        from shared.testing import make_gate_mock

        caplog.set_level(logging.WARNING, logger='orchestrator.evals.eval_gate')
        gate = make_gate_mock()
        gate.shutdown = AsyncMock(side_effect=RuntimeError('teardown boom'))

        result, _wf_kwargs, _build_gate = await drive(
            tmp_path, monkeypatch, gate=gate,
        )

        assert result.outcome == 'done'
        assert 'shutdown failed' in caplog.text


# ---------------------------------------------------------------------------
# step-07/08 — run_ofat_stage: role-dispatching bounded-concurrency fan-out.
#
# OFAT reuses the EXISTING frozen-input executors (decision 9): an implementer
# candidate (role=='implementer') dispatches to run_eval (frozen plan), an
# architect candidate (role=='architect') to run_architect_eval (live architect,
# downstream frozen). It is a role-dispatching fan-out, not new per-role
# machinery. Mirrors test_runner_matrix's monkeypatch + non-cancel-continue
# regression guard.
# ---------------------------------------------------------------------------

def _ofat_task_loader(path: Path) -> dict:
    return {'id': path.stem, 'project_root': '/fake', 'pre_task_commit': 'x'}


# ---------------------------------------------------------------------------
# task 4427 — ONE gate per campaign, shared by every cell of a stage fan-out.
#
# A stage IS the campaign: it expands fixtures × candidates × trials and fans
# the cells out. Owning the gate there is what lets cell N+1 inherit cell N's
# cap knowledge instead of re-leasing an account already proved capped — the
# wall-clock win φ's failover was added for, which a per-cell gate forfeits.
#
# The probe, the sentinels and the assertion bodies live in
# _campaign_gate_helpers so test_runner_matrix and test_eval_architect_usage_gate
# pin the same contract from the same code.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestRunOfatStage:
    async def test_dispatches_each_candidate_by_role_over_every_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()
        impl_cfg = EvalConfig('claude-opus-high', 'claude', 'opus', 'high')
        arch_cfg = EvalConfig('architect-sonnet-high', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT)

        eval_calls: list[tuple[str, str, int]] = []
        arch_calls: list[tuple[str, str, int]] = []

        async def fake_run_eval(task_path, config, *_a, trial=1, **_k):
            eval_calls.append((task_path.stem, config.name, trial))
            return EvalResult(task_path.stem, config.name, 'done', {}, '/tmp/wt', trial=trial)

        async def fake_run_arch(task_path, config, *_a, trial=1, **_k):
            arch_calls.append((task_path.stem, config.name, trial))
            return EvalResult(task_path.stem, config.name, 'done',
                              {'role_under_test': 'architect'}, '/tmp/wt', trial=trial)

        monkeypatch.setattr(runner, 'load_task', _ofat_task_loader)
        monkeypatch.setattr(runner, 'run_eval', fake_run_eval)
        monkeypatch.setattr(runner, 'run_architect_eval', fake_run_arch)

        results = await runner.run_ofat_stage(
            [t1, t2], [impl_cfg, arch_cfg], base_config=None, trials=2,
        )

        # Implementer candidate → run_eval; architect candidate → run_architect_eval.
        assert {c[1] for c in eval_calls} == {'claude-opus-high'}
        assert {c[1] for c in arch_calls} == {'architect-sonnet-high'}
        # Exactly one dispatch per (fixture, trial) per candidate: 2 fixtures × 2 trials.
        assert len(eval_calls) == 4
        assert len(arch_calls) == 4
        # Flattened results cover every (candidate, fixture, trial) cell.
        assert len(results) == 2 * 2 * 2  # candidates × fixtures × trials

    async def test_non_cancel_failure_in_one_cell_does_not_abort_others(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        import logging

        from orchestrator.evals import runner

        t_ok = tmp_path / 'df_task_ok.json'
        t_fail = tmp_path / 'df_task_fail.json'
        t_ok.touch()
        t_fail.touch()
        impl_cfg = EvalConfig('claude-opus-high', 'claude', 'opus', 'high')

        async def fake_run_eval(task_path, config, *_a, trial=1, **_k):
            if 'fail' in task_path.stem:
                raise RuntimeError('boom in one cell')
            return EvalResult(task_path.stem, config.name, 'done', {}, '/tmp/wt', trial=trial)

        monkeypatch.setattr(runner, 'load_task', _ofat_task_loader)
        monkeypatch.setattr(runner, 'run_eval', fake_run_eval)

        with caplog.at_level(logging.ERROR, logger='orchestrator.evals.runner'):
            results = await runner.run_ofat_stage(
                [t_ok, t_fail], [impl_cfg], base_config=None, trials=1,
            )

        # The failing cell is logged and skipped; the ok cell still returns.
        assert len(results) == 1
        assert results[0].task_id == 'df_task_ok'
        assert any('failed' in r.message.lower() for r in caplog.records)

    # --- task 4427: the OFAT stage owns ONE gate for the whole screen -------

    def _cells(self, tmp_path: Path):
        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()
        return [t1, t2], [
            EvalConfig('claude-opus-high', 'claude', 'opus', 'high'),
            EvalConfig('architect-sonnet-high', 'claude', 'sonnet', 'high',
                       role=RoleUnderTest.ARCHITECT),
            EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE),
        ]

    def _stage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe, **kw):
        from orchestrator.evals import runner

        paths, candidates = self._cells(tmp_path)
        probe.install('run_eval', 'run_architect_eval', **kw)
        base = _base_config(tmp_path)

        async def stage():
            return await runner.run_ofat_stage(
                paths, candidates, base_config=base, trials=2,
            )
        return stage

    async def test_one_gate_serves_every_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_one_gate_serves_every_cell(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )
        # All three role branches (implementer / architect / judge-via-run_eval)
        # ride the same gate — the judge branch pins JUDGE_OFAT_IMPLEMENTER_PIN
        # as its config and would be easy to miss when threading.
        assert len(probe.seen) == 2 * 3 * 2  # fixtures × candidates × trials

    async def test_teardown_survives_a_failing_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_a_failing_cell(
            probe, self._stage(tmp_path, monkeypatch, probe, fail_on='df_task_a'),
        )

    async def test_teardown_survives_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_cancellation(
            probe, self._stage(tmp_path, monkeypatch, probe, cancel_on='df_task_a'),
        )

    async def test_a_degraded_campaign_stays_ungated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        probe = _CampaignGateProbe(monkeypatch, None)
        await _assert_a_degraded_campaign_stays_ungated(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )


# ---------------------------------------------------------------------------
# step-07/08 (task 2825) — run_ofat_stage gains a role=='judge' branch.
#
# A judge candidate must NOT dispatch as an implementer (the pre-ο else branch
# would run it as config → the implementer co-varies, swamping the judge signal).
# The judge branch dispatches to run_eval with the implementer PINNED to
# JUDGE_OFAT_IMPLEMENTER_PIN and the judge candidate riding judge_config, so only
# the judge varies (true OFAT). Implementer and architect paths are untouched.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestRunOfatStageJudge:
    async def test_judge_candidate_pins_implementer_and_rides_judge_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner
        from orchestrator.evals.configs import JUDGE_OFAT_IMPLEMENTER_PIN

        t1 = tmp_path / 'df_task_a.json'
        t1.touch()
        # impl_cfg deliberately != the pin so the judge branch's pin is visible.
        impl_cfg = EvalConfig('claude-opus-high', 'claude', 'opus', 'high')
        judge_cfg = EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE)

        # Records (fixture, config.name, judge_config.name|None, trial) per dispatch.
        eval_calls: list[tuple[str, str, str | None, int]] = []
        arch_calls: list[str] = []

        async def fake_run_eval(task_path, config, *_a, trial=1, judge_config=None, **_k):
            eval_calls.append(
                (task_path.stem, config.name,
                 judge_config.name if judge_config else None, trial),
            )
            label = judge_config.name if judge_config else config.name
            return EvalResult(task_path.stem, label, 'done', {}, '/tmp/wt', trial=trial)

        async def fake_run_arch(task_path, config, *_a, trial=1, **_k):
            arch_calls.append(config.name)
            return EvalResult(task_path.stem, config.name, 'done', {}, '/tmp/wt', trial=trial)

        monkeypatch.setattr(runner, 'load_task', _ofat_task_loader)
        monkeypatch.setattr(runner, 'run_eval', fake_run_eval)
        monkeypatch.setattr(runner, 'run_architect_eval', fake_run_arch)

        results = await runner.run_ofat_stage(
            [t1], [impl_cfg, judge_cfg], base_config=None, trials=1,
        )

        # (a) the JUDGE candidate dispatches to run_eval with the implementer PINNED
        # to JUDGE_OFAT_IMPLEMENTER_PIN and the judge riding judge_config — NOT
        # config=='judge-haiku' (which would co-vary the implementer).
        judge_dispatch = [c for c in eval_calls if c[2] == 'judge-haiku']
        assert len(judge_dispatch) == 1
        assert judge_dispatch[0][1] == JUDGE_OFAT_IMPLEMENTER_PIN.name  # implementer pinned
        assert judge_dispatch[0][1] != 'judge-haiku'

        # (b) the IMPLEMENTER candidate dispatches to run_eval with judge_config None
        # and config==the implementer candidate itself (unchanged else-branch).
        impl_dispatch = [c for c in eval_calls if c[2] is None]
        assert len(impl_dispatch) == 1
        assert impl_dispatch[0][1] == impl_cfg.name

        # (c) no architect candidate → run_architect_eval never called.
        assert arch_calls == []
        # (d) every (candidate, fixture, trial) cell returned a result.
        assert len(results) == 2

    async def test_mixed_roles_route_each_to_its_executor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner
        from orchestrator.evals.configs import JUDGE_OFAT_IMPLEMENTER_PIN

        t1 = tmp_path / 'df_task_a.json'
        t1.touch()
        impl_cfg = EvalConfig('claude-opus-high', 'claude', 'opus', 'high')
        arch_cfg = EvalConfig('architect-sonnet-high', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT)
        judge_cfg = EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE)

        eval_calls: list[tuple[str, str | None]] = []
        arch_calls: list[str] = []

        async def fake_run_eval(task_path, config, *_a, trial=1, judge_config=None, **_k):
            eval_calls.append((config.name, judge_config.name if judge_config else None))
            return EvalResult(task_path.stem, config.name, 'done', {}, '/tmp/wt', trial=trial)

        async def fake_run_arch(task_path, config, *_a, trial=1, **_k):
            arch_calls.append(config.name)
            return EvalResult(task_path.stem, config.name, 'done',
                              {'role_under_test': 'architect'}, '/tmp/wt', trial=trial)

        monkeypatch.setattr(runner, 'load_task', _ofat_task_loader)
        monkeypatch.setattr(runner, 'run_eval', fake_run_eval)
        monkeypatch.setattr(runner, 'run_architect_eval', fake_run_arch)

        results = await runner.run_ofat_stage(
            [t1], [impl_cfg, arch_cfg, judge_cfg], base_config=None, trials=1,
        )

        # Architect still routes to run_architect_eval UNCHANGED (the μ path).
        assert arch_calls == ['architect-sonnet-high']
        # Implementer (judge_config None) and judge (pinned impl + judge_config) both
        # go through run_eval — the judge NEVER reaches run_architect_eval.
        assert (impl_cfg.name, None) in eval_calls
        assert (JUDGE_OFAT_IMPLEMENTER_PIN.name, 'judge-haiku') in eval_calls
        assert len(results) == 3


# ---------------------------------------------------------------------------
# step-09/10 — run_matrix_stage: the architect×implementer cross product.
#
# The matrix stage is one of the two both-live stages (matrix/confirm): it fans
# run_end_to_end out over configs.matrix_pairs(arch_survivors, impl_survivors) ×
# fixtures × trials — the FULL cross product, INCLUDING the same-family diagonal
# (e.g. sonnet-arch × sonnet-impl), the pair that tests whether a plan style
# couples to its own family's implementer (PRD decision 9). run_end_to_end is
# monkeypatched to record (arch, impl) pairs — the ONLY both-live executor.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestRunMatrixStage:

    def _invoke(self, runner, paths, base):
        arch_survivors = [
            EvalConfig('arch-sonnet', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT),
            EvalConfig('arch-opus', 'claude', 'opus', 'high', role=RoleUnderTest.ARCHITECT),
        ]
        impl_survivors = [EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high')]

        async def stage():
            return await runner.run_matrix_stage(
                paths, arch_survivors, impl_survivors, base_config=base, trials=2,
            )
        return stage

    # --- task 4427: the stage owns ONE gate for the whole fan-out ----------

    def _stage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe, **kw):
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()
        probe.install('run_end_to_end', **kw)
        base = _base_config(tmp_path)
        return self._invoke(runner, [t1, t2], base)

    async def test_one_gate_serves_every_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_one_gate_serves_every_cell(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )

    async def test_teardown_survives_a_failing_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_a_failing_cell(
            probe, self._stage(tmp_path, monkeypatch, probe, fail_on='df_task_a'),
        )

    async def test_teardown_survives_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_cancellation(
            probe, self._stage(tmp_path, monkeypatch, probe, cancel_on='df_task_a'),
        )

    async def test_a_degraded_campaign_stays_ungated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        probe = _CampaignGateProbe(monkeypatch, None)
        await _assert_a_degraded_campaign_stays_ungated(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )
    async def test_runs_end_to_end_over_full_cross_product_incl_diagonal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import configs, runner

        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()

        # 2 architect × 2 implementer survivors. The same-model/backend pairs
        # (arch-sonnet × impl-sonnet, arch-opus × impl-opus) are the same-family
        # diagonals the matrix must NOT skip.
        arch_survivors = [
            EvalConfig('arch-sonnet', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT),
            EvalConfig('arch-opus', 'claude', 'opus', 'high', role=RoleUnderTest.ARCHITECT),
        ]
        impl_survivors = [
            EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high'),
            EvalConfig('impl-opus', 'claude', 'opus', 'high'),
        ]

        e2e_calls: list[tuple[str, str, str, int]] = []

        async def fake_run_end_to_end(
            task_path, arch_config, impl_config, *_a, trial=1, **_k,
        ):
            e2e_calls.append(
                (task_path.stem, arch_config.name, impl_config.name, trial)
            )
            return EvalResult(
                task_path.stem, f'{arch_config.name}+{impl_config.name}',
                'done', {'role_under_test': 'end_to_end'}, '/tmp/wt', trial=trial,
            )

        monkeypatch.setattr(runner, 'run_end_to_end', fake_run_end_to_end)

        results = await runner.run_matrix_stage(
            [t1, t2], arch_survivors, impl_survivors, base_config=None, trials=1,
        )

        # Every (arch, impl) pair from the FULL cross product is covered.
        expected_pairs = {
            (a.name, i.name)
            for a, i in configs.matrix_pairs(arch_survivors, impl_survivors)
        }
        seen_pairs = {(c[1], c[2]) for c in e2e_calls}
        assert seen_pairs == expected_pairs
        # Full cross product = len(arch) × len(impl) = 4 pairs; both same-family
        # diagonals present (NOT excluded).
        assert ('arch-sonnet', 'impl-sonnet') in seen_pairs
        assert ('arch-opus', 'impl-opus') in seen_pairs
        # Exactly one run_end_to_end per (pair, fixture, trial): 4 × 2 × 1.
        assert len(e2e_calls) == 4 * 2 * 1
        # Flattened results cover every cell.
        assert len(results) == 4 * 2 * 1
        assert all(r.metrics['role_under_test'] == 'end_to_end' for r in results)

    async def test_covers_pairs_across_multiple_trials(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t1.touch()

        arch_survivors = [
            EvalConfig('arch-sonnet', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT),
        ]
        impl_survivors = [
            EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high'),
            EvalConfig('impl-opus', 'claude', 'opus', 'high'),
        ]

        seen_trials: list[int] = []

        async def fake_run_end_to_end(task_path, arch_config, impl_config, *_a, trial=1, **_k):
            seen_trials.append(trial)
            return EvalResult(
                task_path.stem, f'{arch_config.name}+{impl_config.name}',
                'done', {}, '/tmp/wt', trial=trial,
            )

        monkeypatch.setattr(runner, 'run_end_to_end', fake_run_end_to_end)

        results = await runner.run_matrix_stage(
            [t1], arch_survivors, impl_survivors, base_config=None, trials=3,
        )

        # 1 arch × 2 impl = 2 pairs × 1 fixture × 3 trials = 6 cells.
        assert len(results) == 2 * 1 * 3
        assert sorted(seen_trials) == [1, 1, 2, 2, 3, 3]


# ---------------------------------------------------------------------------
# step-11/12 — run_confirm_stage: ONE end-to-end confirmation batch of the winner.
#
# The final both-live stage: the SINGLE winning (arch, impl) combo run across
# every fixture × N trials, N>=3 by default (decision 10's statistics floor —
# enough trials for a CI95 on the winner, NOT the 1-trial screen default of the
# OFAT/matrix stages). run_end_to_end is monkeypatched to record the combo.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestRunConfirmStage:

    def _invoke(self, runner, paths, base):
        arch_winner = EvalConfig('arch-opus', 'claude', 'opus', 'high',
                                 role=RoleUnderTest.ARCHITECT)
        impl_winner = EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high')

        async def stage():
            return await runner.run_confirm_stage(
                paths, arch_winner, impl_winner, base_config=base, trials=3,
            )
        return stage

    # --- task 4427: the stage owns ONE gate for the whole fan-out ----------

    def _stage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe, **kw):
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()
        probe.install('run_end_to_end', **kw)
        base = _base_config(tmp_path)
        return self._invoke(runner, [t1, t2], base)

    async def test_one_gate_serves_every_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_one_gate_serves_every_cell(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )

    async def test_teardown_survives_a_failing_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_a_failing_cell(
            probe, self._stage(tmp_path, monkeypatch, probe, fail_on='df_task_a'),
        )

    async def test_teardown_survives_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from shared.testing import make_gate_mock

        probe = _CampaignGateProbe(monkeypatch, make_gate_mock())
        await _assert_teardown_survives_cancellation(
            probe, self._stage(tmp_path, monkeypatch, probe, cancel_on='df_task_a'),
        )

    async def test_a_degraded_campaign_stays_ungated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        probe = _CampaignGateProbe(monkeypatch, None)
        await _assert_a_degraded_campaign_stays_ungated(
            probe, self._stage(tmp_path, monkeypatch, probe),
        )
    async def test_runs_single_winning_combo_over_fixtures_and_trials(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t2 = tmp_path / 'df_task_b.json'
        t1.touch()
        t2.touch()

        arch_winner = EvalConfig('arch-opus', 'claude', 'opus', 'high', role=RoleUnderTest.ARCHITECT)
        impl_winner = EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high')

        e2e_calls: list[tuple[str, str, str, int]] = []

        async def fake_run_end_to_end(task_path, arch_config, impl_config, *_a, trial=1, **_k):
            e2e_calls.append((task_path.stem, arch_config.name, impl_config.name, trial))
            return EvalResult(
                task_path.stem, f'{arch_config.name}+{impl_config.name}',
                'done', {'role_under_test': 'end_to_end'}, '/tmp/wt', trial=trial,
            )

        monkeypatch.setattr(runner, 'run_end_to_end', fake_run_end_to_end)

        results = await runner.run_confirm_stage(
            [t1, t2], arch_winner, impl_winner, base_config=None, trials=4,
        )

        # Exactly ONE combo — the winner — across every cell.
        seen_pairs = {(c[1], c[2]) for c in e2e_calls}
        assert seen_pairs == {('arch-opus', 'impl-sonnet')}
        # N trials per fixture: 2 fixtures × 4 trials = 8 cells.
        assert len(e2e_calls) == 2 * 4
        assert len(results) == 2 * 4
        # N distinct trials per fixture (all confirmation trials of the winner).
        trials_for_t1 = sorted(c[3] for c in e2e_calls if c[0] == 'df_task_a')
        assert trials_for_t1 == [1, 2, 3, 4]

    async def test_default_trials_meets_statistics_floor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        # Decision 10's statistics floor: the confirmation batch defaults to
        # N>=3 trials (enough for a CI95 on the winner) — NOT the 1-trial default
        # of the OFAT/matrix screen stages.
        from orchestrator.evals import runner

        t1 = tmp_path / 'df_task_a.json'
        t1.touch()

        arch_winner = EvalConfig('arch-opus', 'claude', 'opus', 'high', role=RoleUnderTest.ARCHITECT)
        impl_winner = EvalConfig('impl-sonnet', 'claude', 'sonnet', 'high')

        async def fake_run_end_to_end(task_path, arch_config, impl_config, *_a, trial=1, **_k):
            return EvalResult(
                task_path.stem, f'{arch_config.name}+{impl_config.name}',
                'done', {}, '/tmp/wt', trial=trial,
            )

        monkeypatch.setattr(runner, 'run_end_to_end', fake_run_end_to_end)

        # Called WITHOUT an explicit trials= → the N>=3 default kicks in.
        results = await runner.run_confirm_stage(
            [t1], arch_winner, impl_winner, base_config=None,
        )

        # >=3 results for the single fixture, distinct trials 1..N.
        assert len(results) >= 3
        assert {r.trial for r in results} >= {1, 2, 3}


# ---------------------------------------------------------------------------
# Task 2820 (ν follow-up, escalation esc-2479-1 finding #3) — build_eval_orch_
# config auto-merges claude_endpoint_price_table() into config.prices whenever
# the candidate's env_overrides carries a proxied ANTHROPIC_BASE_URL, so an
# operator no longer has to seed prices manually for resolve_cost_usd to
# resolve cost_source='price_table' instead of 'unpriced_proxy'. Merge, not
# replace: an existing (manually-seeded) config.prices entry still wins.
# ---------------------------------------------------------------------------

class TestBuildEvalOrchConfigAutoSeedsProxiedPrices:
    def test_proxied_candidate_resolves_price_table_without_manual_seed(
        self, tmp_path: Path,
    ):
        # End-to-end via the driver: build_eval_orch_config (evals/runner.py)
        # feeds the REAL resolve_cost_usd (evals/metrics.py) with no manual
        # price seed on `base` — the auto-seed alone must be enough to land on
        # cost_source='price_table'.
        from orchestrator.agents.token_pricing import TokenUsage
        from orchestrator.evals.configs import MINIMAX_BASE_URL, MINIMAX_MODEL
        from orchestrator.evals.metrics import resolve_cost_usd
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        proxied = EvalConfig(
            'minimax-m3.1-flash-endpoint', 'claude', MINIMAX_MODEL, 'high',
            env_overrides={
                'ANTHROPIC_BASE_URL': MINIMAX_BASE_URL,
                'ANTHROPIC_AUTH_TOKEN': 'dummy',
            },
        )

        cfg = build_eval_orch_config(proxied, {}, base)

        cost, source = resolve_cost_usd(
            TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000),
            model=cfg.models.implementer,
            prices=cfg.prices,
            cli_cost_usd=999.0,           # deliberately wrong CLI figure —
            cli_cost_untrusted=True,          # must be IGNORED once price_table hits
        )
        assert source == 'price_table'
        assert cost != 999.0

    def test_existing_config_prices_entry_wins_over_auto_seed(
        self, tmp_path: Path,
    ):
        from orchestrator.config import PriceEntry
        from orchestrator.evals.configs import MINIMAX_BASE_URL, MINIMAX_MODEL
        from orchestrator.evals.runner import build_eval_orch_config

        manual_rate = PriceEntry(input_per_1m=1234.0, output_per_1m=5678.0)
        base = _base_config(tmp_path).model_copy(
            update={'prices': {MINIMAX_MODEL: manual_rate}},
        )
        proxied = EvalConfig(
            'minimax-m3.1-flash-endpoint', 'claude', MINIMAX_MODEL, 'high',
            env_overrides={
                'ANTHROPIC_BASE_URL': MINIMAX_BASE_URL,
                'ANTHROPIC_AUTH_TOKEN': 'dummy',
            },
        )

        cfg = build_eval_orch_config(proxied, {}, base)

        # The manually-seeded entry is preserved, NOT overwritten by the
        # auto-seeded claude_endpoint_price_table() figure.
        assert cfg.prices[MINIMAX_MODEL].input_per_1m == 1234.0
        assert cfg.prices[MINIMAX_MODEL].output_per_1m == 5678.0

    def test_non_proxied_candidate_prices_are_untouched(self, tmp_path: Path):
        from orchestrator.evals.runner import build_eval_orch_config

        base = _base_config(tmp_path)
        cfg = build_eval_orch_config(_impl_cfg(), {}, base)

        # No ANTHROPIC_BASE_URL override → no auto-seed; prices stay exactly
        # the base/profiled default price table.
        assert cfg.prices == base.prices
