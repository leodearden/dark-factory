"""Main eval orchestrator: run (task, config) pairs through the real workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from shared.eval_lane import is_eval_fixture_task_id
from shared.task_submit import looks_like_task_id
from shared.usage_gate import UsageGate

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.agents.token_pricing import TokenUsage
from orchestrator.config import (
    BackendsConfig,
    BudgetsConfig,
    EffortConfig,
    ModelsConfig,
    OrchestratorConfig,
    PriceEntry,
    RoutingConfig,
    RoutingRule,
)
from orchestrator.git_ops import GitOps
from orchestrator.implementer_brief_variant import execute_iteration_cap
from orchestrator.scheduler import Scheduler, TaskAssignment
from orchestrator.task_verify_dispatch import TaskVerifyPort
from orchestrator.workflow import (
    TaskWorkflow,
    WorkflowOutcome,
    build_workflow,
)

from .architect_eval import (
    ArchitectEvalDeps,
    PlanScoring,
    assemble_metrics,
    cell_label,
    classify_attempt,
    invoke_architect,
    judge_plan,
    log_architect_cell,
    open_eval_artifacts,
    read_reference_diff,
)
from .cell_sandbox import CellSandbox, bind_cell_sandbox_backend
from .configs import (
    EVAL_CONFIGS,
    JUDGE_OFAT_IMPLEMENTER_PIN,
    EvalConfig,
    claude_endpoint_price_table,
    matrix_pairs,
)
from .eval_gate import (
    GATE_UNSET,
    InjectedGate,
    campaign_usage_gate,
    owned_usage_gate,
)
from .fixture_agent_env import fixture_role_env_overrides
from .fixture_gate import fixture_task_gate, run_fixture_gate
from .hermeticity import (
    NO_PRODUCTION_WRITERS,
    ProductionWriters,
    refuse_production_writers,
    writers_held_by,
)
from .measurement import format_invocation_errors
from .metrics import (
    BridgeStamps,
    DispatchRecord,
    EndpointKind,
    EvalMetrics,
    RoleUnderTest,
    TaintStamps,
    bridge_stamps,
    compute_composite,
    dispatched_models,
    is_false_green,
    is_null_work,
    is_proxied_endpoint,
    off_pin_roles,
    reached_done,
    resolve_cost_usd,
    review_round_records,
    workflow_taint_stamps,
)
from .profile import apply_eval_profile
from .replay_frame import REPLAY_FRAME_ID, ReplayFramedBriefingAssembler
from .results import CellName, EvalResult, ResultStore
from .scoring import recovery_score_for_run
from .snapshots import create_eval_worktree, read_python_pin

logger = logging.getLogger(__name__)


def _find_repo_root(start: Path) -> Path:
    """Walk up from *start* to find the directory containing ``.git``."""
    current = start.resolve().parent if start.is_file() else start.resolve()
    while current != current.parent:
        if (current / '.git').exists():
            return current
        current = current.parent
    return start.resolve().parent


def load_task(task_path: Path) -> dict:
    """Load a task definition JSON file.

    Resolves ``project_root`` at runtime so task files are portable across
    machines.  If the path in the JSON starts with ``$REPO_ROOT`` it is
    expanded; if the hardcoded absolute path does not exist the discovered
    repository root is used instead.

    Raises ``ValueError`` when the fixture's ``id`` is not an eval fixture id.
    """
    with open(task_path) as f:
        task = json.load(f)

    task_id = task.get('id')
    if not is_eval_fixture_task_id(task_id):
        raise ValueError(
            f'eval fixture {task_path}: id {task_id!r} is not an eval fixture id '
            '(<repo>_task_<n>[_<suffix>] or shadow_<task_id>_<cell_id>). Eval-lane '
            'escalation containment (shared/src/shared/eval_lane.py) recognises '
            'eval provenance by this grammar; an off-grammar id would let this '
            "fixture's escalations reach the production human L2 queue."
        )

    repo_root = _find_repo_root(task_path)
    raw_root = task.get('project_root', '')

    if raw_root.startswith('$REPO_ROOT'):
        suffix = raw_root.replace('$REPO_ROOT/', '').replace('$REPO_ROOT', '')
        task['project_root'] = str(repo_root / suffix)
    elif raw_root and not Path(raw_root).exists():
        task['project_root'] = str(repo_root)

    return task


def _admitted_claude_role_models(
    allowed_models: list[str],
    models: ModelsConfig,
    backends: BackendsConfig,
) -> list[str]:
    """*allowed_models* extended with every claude-backend role's model.

    Restores, for one eval cell, the invariant
    ``orchestrator/config.py::OrchestratorConfig._validate_models_in_allowlist``
    enforces at load time and ``model_copy`` skips. Without it, a candidate
    model outside the project allowlist (a proxied-endpoint implementer, a
    fable architect) is rejected by ``resolve_route``'s allowlist layer and
    the cell silently dispatches the role default under the candidate's label.
    """
    claude_role_models = [
        getattr(models, role)
        for role in type(models).model_fields
        if getattr(backends, role, 'claude') == 'claude'
    ]
    return list(dict.fromkeys([*allowed_models, *claude_role_models]))


def _without_rule_models(rules: list[RoutingRule]) -> list[RoutingRule]:
    """*rules* in the same order, each with ``set.model`` cleared and all else kept."""
    return [
        rule.model_copy(update={'set': rule.set.model_copy(update={'model': None})})
        for rule in rules
    ]


def _cell_routing(
    routing: RoutingConfig,
    models: ModelsConfig,
    backends: BackendsConfig,
) -> RoutingConfig:
    """The eval cell's routing: *models* is the only source of every role's model.

    Every claude-backend role's model is admitted into ``allowed_models``, and
    every policy rule loses its ``set.model``. A rule keeps its id, match, list
    position and other set fields, so the cell resolves effort, budget and
    max_turns exactly as production does (a large plan keeps its rule's
    max_turns), first-match-wins picks the same rule, and ``rule_id`` still
    records it. A rule-set model would make the cell measure a model its label
    does not name, and a non-claude backend would receive the rule's literal
    unvalidated. See
    ``orchestrator/tests/test_eval_driver.py::TestCellRoutingPinsEveryRoleModel``.
    """
    return routing.model_copy(update={
        'allowed_models': _admitted_claude_role_models(routing.allowed_models, models, backends),
        'rules': _without_rule_models(routing.rules),
    })


def build_eval_orch_config(
    config: EvalConfig,
    task: dict,
    base_config: OrchestratorConfig | None = None,
    memory_endpoint: str | None = None,
    architect_config: EvalConfig | None = None,
    judge_config: EvalConfig | None = None,
) -> OrchestratorConfig:
    """Build an OrchestratorConfig override for this eval run.

    Architect defaults to Claude opus-high (constant planning) — the frozen-plan
    ``run_eval`` and plan-only ``run_architect_eval`` paths both leave it there.
    Reviewer is the new 1× Opus comprehensive reviewer (matches production
    after the reviewer-panel trial replaced the 5× sonnet panel; merged
    via 594658fbe3 / 2c26a30bca).
    Only the implementer varies per eval config, and the implementer candidate's
    ``harness_variant`` becomes the cell's ``implementer_brief_variant``.
    The cell's routing pins every role's model to these settings (see ``_cell_routing``).

    ``architect_config`` (eval-revival μ) drives the both-live end-to-end matrix
    /confirm runs (``run_end_to_end``): when supplied, the architect's
    model/backend/effort are derived from THIS candidate instead of the hardcoded
    opus/claude/high, so an architect×implementer combo can be scored end-to-end.
    Left ``None`` (every existing caller), the architect pin is byte-identical to
    today, so the P1/B1 parity tripwire and the frozen-plan paths stay intact.

    ``judge_config`` (eval-revival ο) drives the judge OFAT axis (``run_ofat_stage``
    's judge branch via ``run_eval``): when supplied, the ζ completion judge's
    model/effort are derived from THIS candidate instead of the hardcoded
    sonnet/medium, so a cheaper judge (haiku) can be trialled and scored
    indirectly through μ's composite. Only model/effort derive — ``backends.judge``
    stays ``'claude'`` and ``budgets.judge`` stays ``0.50`` PINNED below (the judge
    is an always-Claude read-only quality call; mirrors the architect knob, which
    also never derives budget). Left ``None`` (every existing caller), the judge
    pin (sonnet/medium/claude/0.50) is byte-identical to today, so the parity
    tripwire holds.

    Two task-spec knobs override the defaults below:
      - ``max_execute_iterations``: hard ceiling on implementer iterations.
        Eval default is 20 (was 10) so workstation-tier slow models aren't
        capped before they finish — bumping was confirmed by user 2026-04-08.
      - ``max_review_cycles``: how many re-plan/re-review cycles after
        blocking issues. Eval default is 1; df_task_18 sets 2 because it
        empirically needs a second architect→implement→debug→review pass
        to clear all blockers.

    ``memory_endpoint`` (ε, D8): where eval memory writes go. Left ``None``
    (the default), the profile's non-routable null sentinel
    (``EVAL_PROFILE['fused_memory.url']``) stands — eval memory writes can
    never reach the production dark_factory store. A caller wanting to CAPTURE
    the intended writes (Boundary test B5, integration gate ι, or an operator)
    starts a ``RecordingMemorySink`` and passes its ``.url`` here; it overrides
    only ``fused_memory.url`` (preserving ``project_id`` and every other
    fused-memory leaf), so ``self.mcp.url`` — the single leaf every
    ``_write_*_to_memory`` POST funnels through — becomes the sink.

    The eval verify ``UV_PYTHON`` pin (BUG 2a) sources from the target
    ``project_root``'s current checkout (a 3.13-bearing tree) — mirroring
    production dispatch, which verifies under the target's current
    ``.python-version`` — and agrees with the setup ``uv sync`` pin
    ``snapshots._eval_setup_env`` reads from the SAME ``project_root`` (task
    2875, reverting task 2851's worktree-sourced pin). See the BUG 2a comment
    below.

    A fixture from a project other than the base's runs with that project's
    ``role_env_overrides`` in place of the base's, never merged with them, and
    one that would outrank the candidate's ``env_overrides`` is refused
    (``evals/fixture_agent_env.py``).
    """
    if base_config is None:
        raise ValueError('build_eval_orch_config requires an explicit base_config')
    # Re-rooted BEFORE profiling, so the profile's eval-root leaves resolve
    # against the fixture's project, the project its worktree is cut from.
    project_root = Path(task.get('project_root', str(base_config.project_root)))
    base = base_config.model_copy(update={
        'project_root': project_root,
        'role_env_overrides': fixture_role_env_overrides(
            base_config, project_root, config.env_overrides,
        ),
    })

    # Architect pin: opus/claude/high by default (frozen-plan + plan-only paths),
    # or derived from architect_config for the both-live end-to-end run (μ). When
    # architect_config is None every value below equals the historical literal, so
    # the config is byte-identical to today and the P1/B1 parity tripwire holds.
    architect_model = architect_config.model if architect_config else 'opus'
    architect_backend = architect_config.backend if architect_config else 'claude'
    architect_effort = (architect_config.effort or 'high') if architect_config else 'high'

    # Judge pin: sonnet/medium by default (the ζ completion judge), or model/effort
    # derived from judge_config for the judge OFAT axis (ο). Backend and budget stay
    # PINNED below (always-Claude read-only judge — not derived). When judge_config
    # is None both values equal the historical literal, so the config is
    # byte-identical to today and the parity tripwire holds.
    judge_model = judge_config.model if judge_config else 'sonnet'
    judge_effort = (judge_config.effort or 'medium') if judge_config else 'medium'

    models = ModelsConfig(
        architect=architect_model,
        implementer=config.model,
        debugger=config.model,
        reviewer='opus',          # 1× opus comprehensive reviewer (production parity)
        merger='opus',
        module_tagger='sonnet',
        judge=judge_model,        # ζ completion judge — read-only, small budget (ο: derivable)
    )

    budgets = BudgetsConfig(
        architect=5.0,
        implementer=config.max_budget_usd,
        debugger=config.max_budget_usd / 2,
        reviewer=5.0,             # opus reviewer needs more headroom than sonnet
        merger=5.0,
        module_tagger=2.0,
        judge=0.50,
    )

    effort = EffortConfig(
        architect=architect_effort,
        implementer=config.effort or 'high',
        debugger=config.effort or 'high',
        reviewer='high',           # opus reviewer at high effort (matches defaults.yaml)
        merger='high',
        module_tagger='medium',
        judge=judge_effort,
    )

    backends = BackendsConfig(
        architect=architect_backend,
        implementer=config.backend,
        debugger=config.backend,
        reviewer='claude',        # reviewers always on Claude
        merger='claude',
        module_tagger='claude',
        judge='claude',           # judge always on Claude (read-only quality call)
    )

    # D5 fix: derive from the live base via model_copy instead of the
    # OrchestratorConfig(...) constructor — every field NOT named below is
    # inherited from `base` (via apply_eval_profile's own model_copy), so a
    # new production field can never silently regress to a pydantic default
    # in eval. apply_eval_profile(base) applies the documented EVAL_PROFILE
    # divergences (D3/D4/D8); the update dict below layers this run's
    # legitimate per-run overrides on top.
    profiled = apply_eval_profile(base)
    update: dict[str, Any] = {
        'models': models,
        'budgets': budgets,
        'effort': effort,
        'backends': backends,
        'max_execute_iterations': task.get('max_execute_iterations', 20),
        'max_review_cycles': task.get('max_review_cycles', 1),
        'judge_after_each_iteration': task.get('judge_after_each_iteration', True),
        'test_command': task.get('verify_commands', {}).get('test', base.test_command),
        'lint_command': task.get('verify_commands', {}).get('lint', base.lint_command),
        'type_check_command': task.get('verify_commands', {}).get('typecheck', base.type_check_command),
        'env_overrides': config.env_overrides,
        'implementer_brief_variant': config.harness_variant,
        'routing': _cell_routing(profiled.routing, models, backends),
    }
    # BUG 2a: pin the eval verify interpreter to the target's own
    # .python-version (via verify_env['UV_PYTHON']) so `uv run pytest/ruff/
    # pyright` runs under the target's own 3.13 venv. verify_env is overlaid
    # LAST in verify._target_subprocess_env (wins) and survives
    # effective_verify_env, so the pin reaches every verify subprocess. Absent a
    # .python-version, inject nothing (fail-safe) — leave verify_env untouched.
    #
    # The pin source is the target project_root's CURRENT checkout — mirroring
    # production dispatch, which verifies under the target's current
    # .python-version — and the SAME tree snapshots._eval_setup_env reads for the
    # setup `uv sync`, so setup and verify agree on the interpreter. This reverts
    # task 2851's worktree-sourced pin: the eval worktree is checked out at the
    # fixture's pre_task_commit, which for older fixtures predates .python-version
    # → no pin → uv default 3.14t → aiosqlite ModuleNotFoundError at verify.
    # Sourcing from project_root (a 3.13-bearing tree) fixes that AND preserves
    # 2847's setup==verify agreement, now anchored to a 3.13-bearing tree instead
    # of an arbitrarily-old fixture baseline (task 2875).
    pin = read_python_pin(project_root)
    if pin is not None:
        update['verify_env'] = {**profiled.verify_env, 'UV_PYTHON': pin}
    # D8: an explicit recording endpoint layers over the profile's null
    # sentinel — override only fused_memory.url (preserving project_id and
    # every other fused-memory leaf from the profiled config). Left None, the
    # profile null sentinel stands and eval memory writes never reach production.
    if memory_endpoint is not None:
        update['fused_memory'] = profiled.fused_memory.model_copy(
            update={'url': memory_endpoint},
        )
    # Task 2820 (ν follow-up, escalation esc-2479-1 finding #3): auto-merge
    # claude_endpoint_price_table() into config.prices whenever THIS
    # candidate runs against a PROXIED endpoint — the SAME predicate
    # collect_metrics and run_architect_eval read before calling
    # resolve_cost_usd(..., cli_cost_untrusted=...), which is why it has one home
    # (metrics.is_proxied_endpoint) instead of three inline env reads: the
    # table that gets seeded and the flag that decides whether to trust the CLI
    # figure must never disagree. Without this, an operator who forgets to seed
    # prices manually silently gets cost_source='unpriced_proxy' (there's
    # already a loud WARNING on that fallback, so this is convenience
    # hardening, not a silent-fail fix). Merge, not replace: profiled.prices
    # (the base/manually-seeded table) wins on conflict, mirroring
    # claude_endpoint_price_table()'s own default-table-then-candidate-table
    # override order.
    if is_proxied_endpoint(config.env_overrides):
        seeded_prices = {
            model: PriceEntry(**rates)
            for model, rates in claude_endpoint_price_table().items()
        }
        update['prices'] = {**seeded_prices, **profiled.prices}
    return profiled.model_copy(update=update)


class OrchConfigBuilder(Protocol):
    """How a workflow cell's OrchestratorConfig is built from its candidate, fixture and base."""

    def __call__(
        self,
        config: EvalConfig,
        task: dict,
        base_config: OrchestratorConfig | None = None,
        memory_endpoint: str | None = None,
        architect_config: EvalConfig | None = None,
        judge_config: EvalConfig | None = None,
    ) -> OrchestratorConfig: ...


@dataclass(frozen=True)
class CellProfile:
    """The profile a workflow cell runs under: how its config is built, and its task gate."""

    orch_config_builder: OrchConfigBuilder
    task_gate: TaskVerifyPort


def _corpus_profile() -> CellProfile:
    return CellProfile(build_eval_orch_config, fixture_task_gate)


WORKFLOW_CELL_TIMEOUT_MINUTES = 180
"""A workflow cell verifies cold, and on a loaded host completed cells took 74 to 106 min."""

ARCHITECT_CELL_TIMEOUT_MINUTES = 60
"""A plan-only architect cell runs no verify."""


def cell_timeout_minutes(task: dict, timeout_override: float | None, default: float) -> float:
    """The cell's wall-clock ceiling: the caller's override, else the fixture's timeout_minutes, else *default*."""
    return timeout_override or task.get('timeout_minutes', default)


async def run_eval(
    task_path: Path,
    config: EvalConfig,
    base_config: OrchestratorConfig | None = None,
    trial: int = 1,
    timeout_override: int | None = None,
    worktree_path: Path | None = None,
    memory_endpoint: str | None = None,
    judge_config: EvalConfig | None = None,
    *,
    usage_gate: InjectedGate = GATE_UNSET,
    store: ResultStore | None = None,
    profile: CellProfile | None = None,
) -> EvalResult:
    """Run one (task, config) pair through PLAN→EXECUTE→VERIFY→REVIEW on its frozen plan.

    The cell persists into *store*; ``None`` persists into
    :meth:`ResultStore.packaged`. *worktree_path* reuses an existing worktree and
    resumes its relocated plan, so completed steps are skipped. *memory_endpoint*
    is threaded to ``build_eval_orch_config``, which states its contract.

    *judge_config* (eval-revival ο) varies only the ζ completion judge: the
    implementer stays pinned to *config*, and the cell is a JUDGE cell labelled
    by the judge candidate, so ``select_survivors`` ranks judges as their own
    axis. Without it the cell is an IMPLEMENTER cell labelled by *config*.

    A caller running the cell under another profile — the shadow profile —
    passes it as *profile* (``None``: the corpus profile).
    """
    cell_profile = profile or _corpus_profile()
    task = load_task(task_path)
    if worktree_path is not None:
        initial_plan = _resume_plan_from_worktree(worktree_path, task)
    else:
        initial_plan = task.get('plan')
    if not initial_plan:
        raise ValueError(
            f'Task {task["id"]} has no embedded plan. '
            f'Run --plan-only to generate one first.'
        )
    return await _run_workflow_cell(
        task,
        lambda: cell_profile.orch_config_builder(
            config, task, base_config, memory_endpoint=memory_endpoint,
            judge_config=judge_config,
        ),
        label=judge_config.name if judge_config is not None else config.name,
        role=RoleUnderTest.JUDGE if judge_config is not None else RoleUnderTest.IMPLEMENTER,
        endpoint_kind=config.endpoint_kind,
        initial_plan=initial_plan,
        replay_framed=False,
        worktree=worktree_path,
        trial=trial,
        timeout_override=timeout_override,
        usage_gate=usage_gate,
        store=store or ResultStore.packaged(),
        task_gate=cell_profile.task_gate,
    )


async def run_architect_eval(
    task_path: Path,
    config: EvalConfig,
    base_config: OrchestratorConfig | None = None,
    trial: int = 1,
    timeout_override: int | None = None,
    memory_endpoint: str | None = None,
    *,
    usage_gate: InjectedGate = GATE_UNSET,
    store: ResultStore | None = None,
    deps: ArchitectEvalDeps | None = None,
) -> EvalResult:
    """Run ONE architect eval: invoke the architect live, score its plan, persist the cell.

    Unlike :func:`run_eval`, which freezes the plan and scores the implementer,
    only the architect runs, with this candidate's model, backend, effort and
    env_overrides; every downstream role is frozen. The cell is
    ``invoke_architect`` → ``read_reference_diff`` → ``classify_attempt`` →
    ``judge_plan`` (only when judged) → ``assemble_metrics``, over *deps*
    (production defaults, persisting into *store*, or
    :meth:`ResultStore.packaged` when neither is given). Rationale:
    docs/plan-scoring-and-judge.md, "The architect cell: invoke, classify,
    assemble (task 6737)".
    """
    if store is not None and deps is not None:
        raise ValueError(
            'run_architect_eval takes store= or deps=, not both: deps.store is '
            'where an injected deps persists the cell'
        )
    task = load_task(task_path)
    timeout_minutes = cell_timeout_minutes(task, timeout_override, ARCHITECT_CELL_TIMEOUT_MINUTES)
    deps = deps or ArchitectEvalDeps(store=store or ResultStore.packaged())
    label = cell_label(task, config)
    logger.info(f'Starting architect eval: {label} (trial {trial})')
    start_ms = int(time.monotonic() * 1000)
    attempt = await invoke_architect(
        task, config, deps,
        build_orch_config=lambda: build_eval_orch_config(
            config, task, base_config, memory_endpoint=memory_endpoint,
        ),
        usage_gate=usage_gate,
        timeout_minutes=timeout_minutes,
    )
    reference_diff = await read_reference_diff(task, deps)
    scoring = classify_attempt(attempt)
    judgement = (
        await judge_plan(attempt.plan, reference_diff, task, deps)
        if scoring is PlanScoring.JUDGE else None
    )
    metrics = assemble_metrics(attempt, scoring, judgement)
    wall_clock_ms = int(time.monotonic() * 1000) - start_ms
    result = EvalResult(
        task_id=attempt.address.task_id,
        config_name=attempt.address.config_name,
        outcome=attempt.outcome,
        metrics=metrics.to_dict(),
        worktree_path=str(attempt.worktree),
        wall_clock_ms=wall_clock_ms,
        run_id=attempt.address.run_id,
        trial=trial,
        timeout_minutes=timeout_minutes,
    )
    deps.store.save(result)
    log_architect_cell(label, scoring, metrics, wall_clock_ms)
    return result


async def run_end_to_end(
    task_path: Path,
    arch_config: EvalConfig,
    impl_config: EvalConfig,
    base_config: OrchestratorConfig | None = None,
    trial: int = 1,
    timeout_override: int | None = None,
    memory_endpoint: str | None = None,
    *,
    usage_gate: InjectedGate = GATE_UNSET,
    store: ResultStore | None = None,
    profile: CellProfile | None = None,
) -> EvalResult:
    """Run ONE both-live end-to-end cell: the architect plans live and feeds the live implementer.

    The matrix/confirm stages' executor (eval-revival μ): the only one where both
    roles run live, so the only place the plan-style/implementer coupling
    question exists (PRD decision 9). The cell is labelled
    ``<architect>+<implementer>``, is an END_TO_END cell, and its architect is
    briefed in the replay frame. It persists into *store* (``None``:
    :meth:`ResultStore.packaged`). A caller running the cell under another
    profile — the shadow profile — passes it as *profile* (``None``: the
    corpus profile).
    """
    cell_profile = profile or _corpus_profile()
    task = load_task(task_path)
    return await _run_workflow_cell(
        task,
        lambda: cell_profile.orch_config_builder(
            impl_config, task, base_config,
            memory_endpoint=memory_endpoint, architect_config=arch_config,
        ),
        label=f'{arch_config.name}+{impl_config.name}',
        role=RoleUnderTest.END_TO_END,
        endpoint_kind=impl_config.endpoint_kind,
        initial_plan=None,
        replay_framed=True,
        worktree=None,
        trial=trial,
        timeout_override=timeout_override,
        usage_gate=usage_gate,
        store=store or ResultStore.packaged(),
        task_gate=cell_profile.task_gate,
    )


async def _run_workflow_cell(
    task: dict,
    build_orch_config: Callable[[], OrchestratorConfig],
    *,
    label: str,
    role: RoleUnderTest,
    endpoint_kind: EndpointKind,
    initial_plan: dict | None,
    replay_framed: bool,
    worktree: Path | None,
    trial: int,
    timeout_override: int | None,
    usage_gate: InjectedGate,
    store: ResultStore,
    task_gate: TaskVerifyPort,
) -> EvalResult:
    """Run one workflow cell of *task* under *label* and persist it into *store*.

    *worktree* is adopted (its name is the run id); ``None`` creates a fresh one.
    The cell's address is fixed before *build_orch_config* runs, so an
    unaddressable label fails before anything is spent. *replay_framed* briefs
    the workflow's architect in the replay frame and stamps the cell with it
    (docs/eval-replay-frame.md). The wall clock includes worktree setup.
    """
    cell = f'{task["id"]} × {label}'
    timeout_minutes = cell_timeout_minutes(task, timeout_override, WORKFLOW_CELL_TIMEOUT_MINUTES)
    logger.info(f'Starting eval: {cell} (trial {trial})')
    start_ms = int(time.monotonic() * 1000)
    worktree, run_id = await _open_cell_worktree(task, worktree)
    address = CellName(task['id'], label, run_id)
    orch_config = build_orch_config()
    sandbox_backend = bind_cell_sandbox_backend(orch_config)
    replay_frame = REPLAY_FRAME_ID if replay_framed else None
    async with owned_usage_gate(usage_gate, orch_config, label=cell) as gate:
        workflow = _cell_workflow(
            task, orch_config, worktree, initial_plan,
            replay_framed=replay_framed, usage_gate=gate, task_gate=task_gate,
        )
        outcome = await _await_outcome(workflow, timeout_minutes, cell)
        wall_clock_ms = int(time.monotonic() * 1000) - start_ms
        metrics = await _cell_metrics(
            workflow, worktree, task, role=role, replay_frame=replay_frame,
            sandbox_backend=sandbox_backend, endpoint_kind=endpoint_kind, outcome=outcome,
        )
        result = EvalResult(
            task_id=address.task_id,
            config_name=address.config_name,
            outcome=outcome,
            metrics=metrics,
            worktree_path=str(worktree),
            wall_clock_ms=wall_clock_ms,
            run_id=address.run_id,
            trial=trial,
            timeout_minutes=timeout_minutes,
        )
        store.save(result)
    logger.info(
        f'Eval complete: {cell} → {result.outcome} '
        f'(total={wall_clock_ms / 1000:.1f}s, '
        f'workflow={metrics.get("workflow_duration_ms", 0) / 1000:.1f}s)'
    )
    return result


async def _open_cell_worktree(task: dict, worktree: Path | None) -> tuple[Path, str]:
    """Adopt *worktree* (its name is the run id), or create one at the fixture's base."""
    if worktree is not None:
        logger.info(f'Reusing existing worktree: {worktree}')
        return worktree, worktree.name
    return await create_eval_worktree(
        task['project_root'], task['id'], task['pre_task_commit'],
        setup_commands=task.get('setup_commands'),
    )


def _cell_workflow(
    task: dict,
    orch_config: OrchestratorConfig,
    worktree: Path,
    initial_plan: dict | None,
    *,
    replay_framed: bool,
    usage_gate: UsageGate | None,
    task_gate: TaskVerifyPort,
    writers: ProductionWriters = NO_PRODUCTION_WRITERS,
) -> TaskWorkflow:
    """The real TaskWorkflow for *task*, run in *worktree* against the eval stubs.

    Each verify attempt is gated by *task_gate*. ``initial_plan=None`` makes
    the workflow's architect plan live. Handed
    *writers* are refused with ``EvalHermeticityError`` before anything is
    built, and so is a built workflow holding one it was not handed, so the
    cell writes no production state (C11).
    """
    refuse_production_writers(writers)
    task_id = task['id']
    modules = task.get('modules', [])
    assignment = TaskAssignment(
        task_id=task_id,
        task=task.get('task_definition', {
            'title': task.get('name', task_id),
            'description': task.get('name', ''),
        }),
        modules=list(modules),
    )
    scheduler, _ = _build_eval_scheduler(orch_config, task_id, list(modules))
    briefing = (
        ReplayFramedBriefingAssembler(orch_config, base_commit=task['pre_task_commit'])
        if replay_framed else BriefingAssembler(orch_config)
    )
    workflow = build_workflow(
        assignment=assignment,
        config=orch_config,
        git_ops=GitOps(orch_config.git, orch_config.project_root),
        scheduler=scheduler,
        briefing=briefing,
        mcp=eval_mcp_lifecycle(orch_config),
        initial_plan=initial_plan,
        usage_gate=usage_gate,
        escalation_queue=writers.escalation_queue,
        steward_factory=writers.steward_factory,
        event_store=writers.event_store,
        cost_store=writers.cost_store,
        task_verify=task_gate,
    )
    if isinstance(workflow, TaskWorkflow):  # tests that patch build_workflow hand back a MagicMock
        refuse_production_writers(writers_held_by(workflow))
    workflow.worktree = worktree
    return workflow


async def _await_outcome(workflow: TaskWorkflow, timeout_minutes: float, cell: str) -> str:
    """The workflow's terminal outcome, where a ceiling that fired or a raise becomes the cell's outcome.

    A workflow can absorb the deadline's cancellation and return CANCELLED, or
    raise while finalising it, so a fired ceiling is read from the scope and
    not only from a TimeoutError.
    """
    deadline = asyncio.timeout(timeout_minutes * 60)
    try:
        async with deadline:
            report = await workflow.run()
    except TimeoutError:
        return _timed_out(cell, timeout_minutes)
    except Exception as e:
        if deadline.expired():
            return _timed_out(cell, timeout_minutes)
        logger.error(f'Eval {cell} failed: {e}')
        return WorkflowOutcome.BLOCKED.value
    if deadline.expired():
        return _timed_out(cell, timeout_minutes)
    outcome = report.outcome
    return outcome.value if isinstance(outcome, WorkflowOutcome) else str(outcome)


def _timed_out(cell: str, timeout_minutes: float) -> str:
    logger.error(f'Eval {cell} timed out after {timeout_minutes}m')
    return 'timeout'


async def _cell_metrics(
    workflow: TaskWorkflow,
    worktree: Path,
    task: dict,
    *,
    role: RoleUnderTest,
    replay_frame: str | None,
    sandbox_backend: CellSandbox,
    endpoint_kind: EndpointKind,
    outcome: str,
) -> dict[str, Any]:
    """The cell's metrics; a collection that raised leaves only the stamps the executor knows."""
    try:
        metrics = await collect_metrics(
            workflow, worktree, task, role=role, replay_frame=replay_frame,
            sandbox_backend=sandbox_backend, endpoint_kind=endpoint_kind, outcome=outcome,
        )
    except Exception as e:
        logger.warning(f'Metric collection failed: {e}')
        return {
            'role_under_test': role, 'replay_frame': replay_frame,
            'sandbox_backend': sandbox_backend, 'endpoint_kind': endpoint_kind,
            'dispatched_models': _dispatched_models_or_none(workflow),
            **_bridge_stamps_or_unrecorded(workflow),
            **_taint_stamps_or_unrecorded(workflow),
            **_review_rounds_or_unrecorded(workflow),
        }
    return metrics.to_dict()


def _dispatched_models_or_none(workflow: TaskWorkflow) -> dict[str, list[DispatchRecord]] | None:
    """The workflow's dispatched models, or None (not recorded) when summarising them raised."""
    try:
        return dispatched_models(workflow.metrics.dispatched_routes, workflow.config.models)
    except Exception as e:
        logger.warning(f'Dispatched-model summary failed: {e}')
        return None


def _bridge_stamps_or_unrecorded(workflow: TaskWorkflow) -> BridgeStamps | dict[str, Any]:
    """The workflow's bridge stamps, or none of them (not recorded) when reading its record raised."""
    try:
        return bridge_stamps(workflow.metrics.bridge_settings)
    except Exception as e:
        logger.warning(f'Bridge-settings record unreadable: {e}')
        return {}


def _taint_stamps_or_unrecorded(workflow: TaskWorkflow) -> TaintStamps | dict[str, Any]:
    """The workflow's taint stamps, or none of them (not recorded) when reading its record raised."""
    try:
        return workflow_taint_stamps(workflow.metrics.failed_invocations)
    except Exception as e:
        logger.warning(f'Failed-invocation record unreadable: {e}')
        return {}


def _review_rounds_or_unrecorded(workflow: TaskWorkflow) -> dict[str, Any]:
    """The workflow's review rounds and amendment count, or neither (not recorded) when reading them raised."""
    try:
        return {
            'review_rounds': review_round_records(workflow.metrics.review_rounds),
            'amendment_rounds': workflow.metrics.amendment_rounds,
        }
    except Exception as e:
        logger.warning(f'Review-round record unreadable: {e}')
        return {}


async def collect_metrics(
    workflow: TaskWorkflow,
    worktree: Path,
    task: dict,
    *,
    role: RoleUnderTest,
    replay_frame: str | None = None,
    sandbox_backend: CellSandbox,
    endpoint_kind: EndpointKind,
    outcome: str,
) -> EvalMetrics:
    """Collect metrics from a completed workflow run, stamped with *role*, *replay_frame*, *sandbox_backend* and *endpoint_kind*.

    Only a run whose *outcome* reached DONE persists a non-zero composite.
    """
    wf_metrics = workflow.metrics

    # Plan completion
    plan = workflow.artifacts.read_plan() if workflow.artifacts else {}
    steps = plan.get('steps', [])
    done_count = sum(1 for s in steps if isinstance(s, dict) and s.get('status') == 'done')
    total_steps = len(steps) if steps else 1
    plan_completion = done_count / total_steps

    # Verification results (re-read from last run)
    verification = await run_fixture_gate(worktree, workflow.config)

    # Review stats from artifacts
    reviews = workflow.artifacts.aggregate_reviews() if workflow.artifacts else None
    blocking_issues = len(reviews.blocking_issues) if reviews else 0
    suggestions = len(reviews.suggestions) if reviews else 0

    # Git stats (diff against pre-task commit to capture all workflow changes)
    lines_changed, files_changed = await _git_diff_stats(
        worktree, task['pre_task_commit'],
    )

    # Inference speed metrics
    duration_secs = wf_metrics.total_duration_ms / 1000 if wf_metrics.total_duration_ms else 0.0
    tps = wf_metrics.total_output_tokens / duration_secs if duration_secs > 0 else 0.0
    # Via the shared predicate, NOT an inline env read: the same signal decides
    # whether build_eval_orch_config seeds the proxied price table, so the two
    # must not be able to drift apart (see is_proxied_endpoint).
    cli_cost_untrusted = is_proxied_endpoint(workflow.config.env_overrides)

    # Cost provenance (Invariant P5): the CLI's own cost figure is wrong for a
    # proxied endpoint, so resolve cost from the config price table by the run's
    # model, tracking which source was used. The workflow totals include every
    # role's tokens (judge and reviewer too), cache reads and writes included,
    # and all of them are priced at config.models.implementer whatever *role*
    # the cell is stamped with; per-role pricing is task 9968.
    # ``run_architect_eval`` resolves through this SAME seam (task 3656) — with
    # ``model=EvalConfig.model`` and ``prices`` from its own eval orch config,
    # the leaves that actually produced its tokens — and then composes its
    # two-component (architect + plan-judge) label via ``compose_cost_source``.
    # So both eval paths share ONE cost-provenance seam rather than one
    # resolving and one copying the raw CLI number.
    run_model = workflow.config.models.implementer
    resolved_cost, cost_source = resolve_cost_usd(
        TokenUsage(
            input_tokens=wf_metrics.total_input_tokens,
            output_tokens=wf_metrics.total_output_tokens,
            cache_read_tokens=wf_metrics.total_cache_read_tokens,
            cache_create_tokens=wf_metrics.total_cache_create_tokens,
        ),
        model=run_model,
        prices=workflow.config.prices,
        cli_cost_usd=wf_metrics.total_cost_usd,
        cli_cost_untrusted=cli_cost_untrusted,
    )
    dispatched = dispatched_models(wf_metrics.dispatched_routes, workflow.config.models)
    taint = workflow_taint_stamps(wf_metrics.failed_invocations)

    m = EvalMetrics(
        tests_pass=verification.passed if verification else False,
        lint_clean=(not verification.lint_output) if verification else False,
        typecheck_clean=(not verification.type_output) if verification else False,
        plan_completion_pct=plan_completion,
        plan_steps=total_steps,
        cost_usd=resolved_cost,
        cost_source=cost_source,
        workflow_duration_ms=wf_metrics.total_duration_ms,
        turns_used=wf_metrics.total_turns,
        iterations=wf_metrics.execute_iterations,
        debug_cycles=wf_metrics.verify_attempts,
        judge_invocations=wf_metrics.judge_invocations,
        judge_cost_usd=wf_metrics.judge_cost_usd,
        judge_early_exits=wf_metrics.judge_early_exits,
        input_tokens=wf_metrics.total_input_tokens,
        output_tokens=wf_metrics.total_output_tokens,
        cache_read_tokens=wf_metrics.total_cache_read_tokens,
        cache_create_tokens=wf_metrics.total_cache_create_tokens,
        review_blocking_issues=blocking_issues,
        review_suggestions=suggestions,
        review_rounds=review_round_records(wf_metrics.review_rounds),
        amendment_rounds=wf_metrics.amendment_rounds,
        lines_changed=lines_changed,
        files_changed=files_changed,
        tokens_per_second=round(tps, 2),
        cli_cost_untrusted=cli_cost_untrusted,
        role_under_test=role,
        replay_frame=replay_frame,
        sandbox_backend=sandbox_backend,
        endpoint_kind=endpoint_kind,
        **bridge_stamps(wf_metrics.bridge_settings),
        **taint,
        dispatched_models=dispatched,
    )
    _warn_off_pin_dispatch(task.get('id', '?'), dispatched)
    _warn_refused_cell(task.get('id', '?'), taint)
    # False-green guard — catches the 404-bug signature so the same class of
    # silent failure doesn't need manual quarantine in future runs.
    enforced_cap = execute_iteration_cap(
        workflow.config.implementer_brief_variant,
        workflow.config.max_execute_iterations,
        lambda: plan,
    )
    if is_false_green(m, enforced_cap):
        logger.warning(
            'False-green signature for task %s: %d iters @ cap, '
            '$0 cost, 0 lines / 0 files changed, T/T/T — '
            'nulling gate fields so score is 0',
            task.get('id', '?'), m.iterations,
        )
        m.tests_pass = None
        m.lint_clean = None
        m.typecheck_clean = None
    # Null-work guard — catches the NULL-byte implementer signature where
    # real inference ran (cost > 0) but the model emitted pad tokens instead
    # of tool calls, producing zero code changes.
    elif is_null_work(m):
        logger.warning(
            'Null-work signature for task %s: %d iters, '
            '$%.4f cost, 0 lines / 0 files changed — '
            'nulling gate fields so score is 0',
            task.get('id', '?'), m.iterations, m.cost_usd,
        )
        m.tests_pass = None
        m.lint_clean = None
        m.typecheck_clean = None

    m.composite_score = compute_composite(m) if reached_done(outcome) else 0.0

    # Stamp the adversarial flag from the task record BEFORE recovery scoring
    # runs, so it is set regardless of whether recovery scoring succeeds, is
    # None, or raises below. The report keys its ``adversarial`` column on this
    # flag (not on ``recovery_score is not None``), so a recovery-scoring
    # FAILURE on an adversarial fixture renders as ``adversarial: true`` with a
    # null score — visibly distinct from a genuinely non-adversarial run.
    m.adversarial = bool(task.get('adversarial'))

    # Recovery-behavior scoring (eval-revival η) — a rubric DISTINCT from the
    # base composite, scored only for adversarial fixtures (returns None
    # otherwise). Guarded: a recovery-scoring bug degrades to a named WARNING +
    # null column and never nukes the run's composite/cost/gate metrics.
    try:
        m.recovery_score = await recovery_score_for_run(
            task, workflow.artifacts, worktree, task['pre_task_commit'],
        )
    except Exception:
        logger.warning(
            'recovery scoring failed for %s', task.get('id', '?'),
            exc_info=True,
        )

    return m


def _warn_off_pin_dispatch(task_id: str, dispatched: Mapping[str, list[DispatchRecord]]) -> None:
    """One WARNING naming every role whose config seats one model and that ran another."""
    roles = off_pin_roles(dispatched)
    if not roles:
        return
    logger.warning(
        'Eval cell %s ran models other than the ones its config seats: %s',
        task_id,
        '; '.join(
            f'{role}: ' + ', '.join(
                f"{r['model']} (configured_model={r['configured_model']}, "
                f"source_layer={r['source_layer']}, rule_id={r['rule_id']}, "
                f"served_model_id={r['served_model_id']}, rejected={r['rejected']})"
                for r in dispatched[role]
            )
            for role in roles
        ),
    )


def _warn_refused_cell(task_id: str, taint: TaintStamps) -> None:
    """One WARNING naming every workflow invocation the provider refused."""
    if not taint['cap_tainted']:
        return
    logger.warning(
        'Eval cell %s is cap_tainted and excluded from aggregates: %s',
        task_id, format_invocation_errors(taint['invocation_errors']),
    )


async def _git_diff_stats(worktree: Path, base_commit: str) -> tuple[int, int]:
    """Get lines changed and files changed vs the pre-task baseline commit.

    Returns (-1, -1) on git failure or subprocess error so callers can
    distinguish a genuine zero-change diff from a failed measurement.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            'git', 'diff', '--stat', f'{base_commit}..HEAD',
            cwd=str(worktree),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            logger.warning(
                '_git_diff_stats: git diff --stat failed (rc=%s) base=%s: %s',
                proc.returncode, base_commit,
                stderr.decode(errors='replace')[:200],
            )
            return -1, -1
        output = stdout.decode().strip()
        if not output:
            return 0, 0

        # Last line: " X files changed, Y insertions(+), Z deletions(-)"
        summary = output.split('\n')[-1]
        files_changed = 0
        lines_changed = 0

        m = re.search(r'(\d+) files? changed', summary)
        if m:
            files_changed = int(m.group(1))
        for m in re.finditer(r'(\d+) (?:insertions?|deletions?)', summary):
            lines_changed += int(m.group(1))

        return lines_changed, files_changed
    except Exception:
        logger.warning(
            '_git_diff_stats: git diff raised for base=%s',
            base_commit, exc_info=True,
        )
        return -1, -1


def _collect_cancel_errors(done: Iterable[asyncio.Task[Any]]) -> list[asyncio.CancelledError]:
    """Return all CancelledErrors from a completed asyncio.wait done-set.

    Iterates every task in *done* and collects cancellation errors so that
    callers can log every failure before raising, rather than discarding all
    but the first (Task 586 fix).

    The primary branch — ``task.cancelled() is True`` — covers all known
    CPython 3.11+ cases, including coroutines that raise CancelledError
    internally without an explicit ``task.cancel()`` call, because the
    runtime transitions the task to the cancelled state in both scenarios.

    Belt-and-suspenders: in current CPython a coroutine raising
    CancelledError causes task.cancelled() to return True, so the
    secondary branch (task.exception() returning CancelledError while
    task.cancelled() is False) is unreachable in practice. Kept in case
    a future runtime routes coroutine-raised CancelledError via
    task.exception() instead of task.cancelled().
    """
    errors: list[asyncio.CancelledError] = []
    for task in done:
        if task.cancelled():
            errors.append(asyncio.CancelledError())
        else:
            exc = task.exception()
            if isinstance(exc, asyncio.CancelledError):
                errors.append(exc)
    return errors


async def _bounded_fanout(
    thunks: list[Callable[[], Awaitable[EvalResult | None]]],
    max_parallel: int | None = None,
) -> list[EvalResult]:
    """Run each *thunk* with bounded concurrency, returning the flattened results.

    The fan-out skeleton every campaign entry point shares (:func:`run_eval_matrix`,
    :func:`run_ofat_stage`, :func:`run_matrix_stage`, :func:`run_confirm_stage`).
    An ``asyncio.wait(FIRST_COMPLETED)`` monitor loop rather than ``gather``, so
    the fan-out reacts to each cell as it finishes: a non-cancel failure in one
    cell is logged and the fan-out CONTINUES; a ``CancelledError`` (inner or
    external) cancels the still-running siblings at once, awaits their teardown,
    and re-raises. Each thunk is a zero-arg coroutine factory returning one
    ``EvalResult`` (or ``None`` to skip).
    """
    if not thunks:
        return []
    if max_parallel is None:
        max_parallel = len(thunks)
    sem = asyncio.Semaphore(max_parallel)

    async def _guarded(thunk: Callable[[], Awaitable[EvalResult | None]]) -> EvalResult | None:
        async with sem:
            return await thunk()

    active: set[asyncio.Task] = {asyncio.create_task(_guarded(t)) for t in thunks}
    results: list[EvalResult] = []
    try:
        while active:
            done, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            cancel_errors = _collect_cancel_errors(done)
            if cancel_errors:
                for ce in cancel_errors:
                    logger.error('Eval cancelled', exc_info=ce)
                for t in active:
                    t.cancel()
                await asyncio.gather(*active, return_exceptions=True)
                active.clear()
                raise cancel_errors[0]
            for task in done:
                exc = task.exception()
                if exc is not None:
                    logger.error('Eval failed', exc_info=exc)
                else:
                    r = task.result()
                    if r is not None:
                        results.append(r)
    except asyncio.CancelledError:
        for t in active:
            t.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        raise
    return results


async def run_eval_matrix(
    task_paths: list[Path],
    configs: list[EvalConfig] | None = None,
    base_config: OrchestratorConfig | None = None,
    max_parallel: int | None = None,
    trials: int = 1,
    force: bool = False,
    timeout_override: int | None = None,
    *,
    store: ResultStore | None = None,
) -> list[EvalResult]:
    """Run all (task, config, trial) combinations with bounded concurrency.

    A (task, config) pair *store* already holds is skipped unless *force*;
    every cell run persists into *store* (``None`` means
    :meth:`ResultStore.packaged`). A failed cell is logged and skipped, and a
    cancellation cancels every sibling and re-raises (:func:`_bounded_fanout`).
    """
    configs = configs or EVAL_CONFIGS
    store = store or ResultStore.packaged()

    async with campaign_usage_gate(base_config) as gate:
        # ONE gate for the whole matrix (task 4427) — see campaign_usage_gate for
        # why sharing it across concurrent cells is safe, what else one gate
        # shares, and why a None ``gate`` must still be threaded AS SUCH.
        def _thunk(
            task_path: Path, config: EvalConfig, trial: int,
        ) -> Callable[[], Awaitable[EvalResult | None]]:
            async def _run() -> EvalResult | None:
                task = load_task(task_path)
                if not force and store.exists(task['id'], config.name):
                    logger.info(f'Skipping existing: {task["id"]} × {config.name}')
                    return None
                return await run_eval(
                    task_path, config, base_config,
                    trial=trial, timeout_override=timeout_override,
                    usage_gate=gate, store=store,
                )
            return _run

        thunks = [
            _thunk(tp, config, trial)
            for tp in task_paths
            for config in configs
            for trial in range(1, trials + 1)
        ]
        return await _bounded_fanout(thunks, max_parallel)


async def run_ofat_stage(
    task_paths: list[Path],
    candidates: list[EvalConfig],
    base_config: OrchestratorConfig | None = None,
    max_parallel: int | None = None,
    trials: int = 1,
    timeout_override: int | None = None,
) -> list[EvalResult]:
    """OFAT screen: dispatch each candidate by role over fixtures × trials (μ/ο).

    A role-dispatching fan-out over the EXISTING frozen-input executors
    (decision 9): an IMPLEMENTER candidate runs through :func:`run_eval` (frozen
    plan → implementer varies, arch/reviewer pinned), an ARCHITECT candidate
    through :func:`run_architect_eval` (live architect → downstream frozen), and a
    JUDGE candidate (ο) through :func:`run_eval` with the implementer PINNED to
    ``JUDGE_OFAT_IMPLEMENTER_PIN`` and the candidate riding ``judge_config`` — so
    ONLY the ζ completion judge varies (implementer/architect/reviewer held
    constant). No new per-role machinery. Returns the flattened ``EvalResult``
    list across every ``(candidate, fixture, trial)`` cell; a failed cell is
    logged and skipped via :func:`_bounded_fanout`.
    """
    async with campaign_usage_gate(base_config) as gate:
        # ONE gate for the whole stage (task 4427) — see campaign_usage_gate for
        # why sharing it across concurrent cells is safe, what else one gate
        # shares, and why a None ``gate`` must still be threaded AS SUCH.
        def _thunk(
            task_path: Path, candidate: EvalConfig, trial: int,
        ) -> Callable[[], Awaitable[EvalResult | None]]:
            async def _run() -> EvalResult | None:
                if candidate.role is RoleUnderTest.ARCHITECT:
                    return await run_architect_eval(
                        task_path, candidate, base_config,
                        trial=trial, timeout_override=timeout_override,
                        usage_gate=gate,
                    )
                if candidate.role is RoleUnderTest.JUDGE:
                    # ο: vary ONLY the judge — pin the implementer to the fixed cloud
                    # incumbent (config=JUDGE_OFAT_IMPLEMENTER_PIN) and ride the judge
                    # candidate on judge_config, so run_eval derives the ζ completion
                    # judge's model/effort while implementer/architect/reviewer stay
                    # fixed (true OFAT). run_eval relabels it as a JUDGE cell.
                    return await run_eval(
                        task_path, JUDGE_OFAT_IMPLEMENTER_PIN, base_config,
                        trial=trial, timeout_override=timeout_override,
                        judge_config=candidate, usage_gate=gate,
                    )
                return await run_eval(
                    task_path, candidate, base_config,
                    trial=trial, timeout_override=timeout_override,
                    usage_gate=gate,
                )
            return _run

        thunks = [
            _thunk(tp, candidate, trial)
            for tp in task_paths
            for candidate in candidates
            for trial in range(1, trials + 1)
        ]
        return await _bounded_fanout(thunks, max_parallel)


async def run_matrix_stage(
    task_paths: list[Path],
    arch_survivors: list[EvalConfig],
    impl_survivors: list[EvalConfig],
    base_config: OrchestratorConfig | None = None,
    max_parallel: int | None = None,
    trials: int = 1,
    timeout_override: int | None = None,
) -> list[EvalResult]:
    """Matrix stage: both-live architect×implementer cross product over survivors (μ).

    Expands :func:`configs.matrix_pairs` — the FULL ``arch_survivors ×
    impl_survivors`` cross product, INCLUDING same-family diagonals (e.g.
    sonnet-arch × sonnet-impl), the pair that tests whether a plan style couples
    to its own family's implementer (PRD decision 9) — and fans
    :func:`run_end_to_end` out over ``pairs × fixtures × trials`` via the shared
    :func:`_bounded_fanout` skeleton (identical cancellation / error-continue
    semantics to :func:`run_ofat_stage`). Both roles run LIVE. Returns the
    flattened ``EvalResult`` list; a failed cell is logged and skipped.
    """
    async with campaign_usage_gate(base_config) as gate:
        # ONE gate for the whole stage (task 4427) — see campaign_usage_gate for
        # why sharing it across concurrent cells is safe, what else one gate
        # shares, and why a None ``gate`` must still be threaded AS SUCH.
        def _thunk(
            task_path: Path, arch: EvalConfig, impl: EvalConfig, trial: int,
        ) -> Callable[[], Awaitable[EvalResult | None]]:
            async def _run() -> EvalResult | None:
                return await run_end_to_end(
                    task_path, arch, impl, base_config,
                    trial=trial, timeout_override=timeout_override,
                    usage_gate=gate,
                )
            return _run

        pairs = matrix_pairs(arch_survivors, impl_survivors)
        thunks = [
            _thunk(tp, arch, impl, trial)
            for tp in task_paths
            for arch, impl in pairs
            for trial in range(1, trials + 1)
        ]
        return await _bounded_fanout(thunks, max_parallel)


async def run_confirm_stage(
    task_paths: list[Path],
    arch_winner: EvalConfig,
    impl_winner: EvalConfig,
    base_config: OrchestratorConfig | None = None,
    max_parallel: int | None = None,
    trials: int = 3,
    timeout_override: int | None = None,
) -> list[EvalResult]:
    """Confirmation batch: the SINGLE winning combo × N trials, both-live (μ).

    The final methodology stage — one end-to-end confirmation of the winning
    ``(arch_winner, impl_winner)`` combo (PRD decision 10). Fans
    :func:`run_end_to_end` out over ``fixtures × trials`` for the single combo
    via the shared :func:`_bounded_fanout` skeleton (identical cancellation /
    error-continue semantics to the screen stages). ``trials`` defaults to 3 —
    decision 10's statistics floor, enough repeats for a CI95 on the winner,
    NOT the 1-trial screen default of :func:`run_ofat_stage` /
    :func:`run_matrix_stage`. Both roles run LIVE. Returns the flattened
    ``EvalResult`` list for the confirmation batch.
    """
    async with campaign_usage_gate(base_config) as gate:
        # ONE gate for the whole stage (task 4427) — see campaign_usage_gate for
        # why sharing it across concurrent cells is safe, what else one gate
        # shares, and why a None ``gate`` must still be threaded AS SUCH.
        def _thunk(
            task_path: Path, trial: int,
        ) -> Callable[[], Awaitable[EvalResult | None]]:
            async def _run() -> EvalResult | None:
                return await run_end_to_end(
                    task_path, arch_winner, impl_winner, base_config,
                    trial=trial, timeout_override=timeout_override,
                    usage_gate=gate,
                )
            return _run

        thunks = [
            _thunk(tp, trial)
            for tp in task_paths
            for trial in range(1, trials + 1)
        ]
        return await _bounded_fanout(thunks, max_parallel)


def _resume_plan_from_worktree(worktree: Path, task: dict) -> dict | None:
    """Load the initial plan for a --worktree resume run.

    Reads the RELOCATED plan.json through ``open_eval_artifacts(worktree)``.
    Production TaskWorkflow moved plan.json out of the legacy ``<worktree>/.task/``
    to the sibling ``.task-meta/<name>/`` root (W11 / task 2258); reading the
    stale legacy path silently missed and discarded completed-step progress on
    resume (D1 drift, task 2812). Falls back to the frozen ``task['plan']`` only
    when the relocated file is absent.
    """
    existing_plan_path = open_eval_artifacts(worktree).artifact_path('plan.json')
    if existing_plan_path.exists():
        initial_plan = json.loads(existing_plan_path.read_text())
        steps = initial_plan.get('steps', [])
        done = sum(1 for s in steps if s.get('status') == 'done')
        logger.info(f'Using existing plan from worktree ({done}/{len(steps)} steps done)')
        return initial_plan
    logger.info('No existing plan in worktree — using task JSON plan')
    return task.get('plan')


# ---------------------------------------------------------------------------
# Stubs and helpers for eval mode (no real MCP HTTP connection needed)
# ---------------------------------------------------------------------------


def _is_eval_cell_task_id(task_id: str) -> bool:
    """A numeric task id or an eval fixture id, the ids an eval cell's tasks carry."""
    return looks_like_task_id(task_id) or is_eval_fixture_task_id(task_id)


def _build_eval_scheduler(
    orch_config: OrchestratorConfig,
    task_id: str,
    modules: list[str],
) -> tuple[Scheduler, _StubMcpSession]:
    """Build a production Scheduler wired with an in-memory MCP session stub.

    The Scheduler accepts eval fixture ids as task ids, which the production
    default refuses.

    Pre-installs the module lock for ``task_id`` so that a later
    ``handle_blast_radius_expansion`` call cannot ``KeyError`` (production
    normally installs the lock in ``acquire_next``; eval mode bypasses that).

    Returns ``(scheduler, stub_session)`` so callers can inspect the stub when
    needed (e.g. tests asserting on ``_statuses``).
    """
    stub = _StubMcpSession()
    scheduler = Scheduler(orch_config, mcp_session=stub, is_task_id=_is_eval_cell_task_id)
    # Pre-install the module lock so handle_blast_radius_expansion's
    # try_acquire_additional can find the _held[task_id] entry.
    scheduler.lock_table.try_acquire(task_id, modules)
    return scheduler, stub


class _StubMcpSession:
    """In-process MCP session stub for eval runs.

    Mirrors ``McpSession.call_tool``'s signature and JSON-RPC envelope shape
    so the production ``Scheduler`` can use it via duck-typing without any
    changes to its parsing code.

    Handles every tool the eval ``Scheduler`` dispatches via ``dispatch_tool``:
    ``set_task_status``, ``get_task``, ``get_tasks``, ``get_statuses``,
    ``update_task``, ``set_task_claimant``, ``get_external_statuses``,
    ``submit_task`` (plus ``add_dependency``, stubbed defensively though not
    yet dispatched).  The ``test_scheduler_dispatch_literal_tripwire`` guard
    asserts every dispatched literal has a branch here.  Any other tool name
    raises ``NotImplementedError``.
    """

    def __init__(self) -> None:
        self._statuses: dict[str, str] = {}
        self._request_id: int = 0

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _envelope(self, text: str) -> dict:
        return {
            'jsonrpc': '2.0',
            'id': self._next_id(),
            'result': {
                'content': [
                    {'type': 'text', 'text': text},
                ],
            },
        }

    async def call_tool(
        self,
        name: str,
        arguments: dict,
        timeout: float = 30,
    ) -> dict:
        """Dispatch an in-memory MCP tool call and return a JSON-RPC envelope.

        Supported tools: ``set_task_status``, ``get_task``, ``get_tasks``,
        ``get_statuses``, ``update_task``, ``set_task_claimant``,
        ``get_external_statuses``, ``submit_task``, ``add_dependency``.  Unknown
        tool names raise
        ``NotImplementedError``.

        .. note::
            Terminal-state enforcement is intentionally **not** simulated.
            The production fused-memory ``TaskInterceptor`` rejects transitions
            from terminal states (e.g. ``done`` → ``pending``) unless a
            ``reopen_reason`` is supplied.  This stub silently accepts any
            transition so eval flows are not blocked by status-guard logic.
            If a test needs to verify terminal-state semantics it should target
            the real fused-memory server rather than this stub.
        """
        if name == 'set_task_status':
            task_id = arguments['id']
            status = arguments['status']
            self._statuses[task_id] = status
            return self._envelope(json.dumps({'id': task_id, 'status': status}))
        if name == 'get_task':
            task_id = arguments['id']
            status = self._statuses.get(task_id)
            payload = {'id': task_id, 'status': status} if status is not None else {'id': task_id}
            return self._envelope(json.dumps(payload))
        if name == 'get_tasks':
            return self._envelope(json.dumps({'tasks': []}))
        if name == 'get_statuses':
            ids_filter = arguments.get('ids')
            if ids_filter is not None:
                mapping = {k: v for k, v in self._statuses.items() if k in ids_filter}
            else:
                mapping = dict(self._statuses)
            return self._envelope(json.dumps({'statuses': mapping}))
        if name == 'update_task':
            task_id = arguments['id']
            return self._envelope(json.dumps({'id': task_id}))
        if name == 'set_task_claimant':
            # Status-untouching heartbeat/clear path (Scheduler.set_task_claimant
            # dispatches this every ~60s in eval mode). Return a clean payload
            # with no 'error'/'success:False' key so extract_rejection → None
            # and the heartbeat logs zero warnings (B9). Status is intentionally
            # NOT recorded here, mirroring the real tool which never touches it.
            task_id = arguments['id']
            return self._envelope(json.dumps({'id': task_id}))
        if name == 'get_external_statuses':
            # Cross-project dep resolver (Scheduler.get_external_statuses parses
            # the response via parse_tool_result(result, None, dict) — the
            # whole-inner-dict contract). Return a FLAT {dep: status} dict (no
            # 'statuses' wrapper) keying EVERY requested dep so no missing-key
            # ExternalResolverError; empty deps → {}. Eval runs are single-task
            # with no cross-project deps, so this is inert in practice but
            # contract-complete (non-blocking 'done') if ever exercised.
            deps = arguments.get('deps', [])
            mapping = {d: 'done' for d in deps}
            return self._envelope(json.dumps(mapping))
        if name == 'submit_task':
            # Scheduler.submit_task files tasks for machine filers (auto-eval,
            # the flake ledger). An eval run must create none, so the answer is
            # the server's structured refusal, which parses to SubmitFailed.
            return self._envelope(json.dumps({
                'error': 'eval runs file no tasks',
                'error_type': 'EvalStubRefusal',
            }))
        if name == 'add_dependency':
            # Not currently dispatched by scheduler.py; added defensively per
            # task spec so a future dispatch site is already stubbed. Echo the id
            # in a clean envelope.
            task_id = arguments['id']
            return self._envelope(json.dumps({'id': task_id}))
        raise NotImplementedError(
            f'_StubMcpSession: unknown tool {name!r} — add a branch if this tool is needed'
        )


class _EvalMcpStub:
    """Minimal MCP lifecycle stub for eval runs."""

    def __init__(self, url: str):
        self.url = url

    def mcp_config_json(self, escalation_url: str | None = None) -> dict:
        return {}


def eval_mcp_lifecycle(orch_config: OrchestratorConfig) -> _EvalMcpStub:
    """The harness MCP lifecycle every eval cell's workflow is built with."""
    return _EvalMcpStub(orch_config.fused_memory.url)


class _RecordingMemoryHandler(BaseHTTPRequestHandler):
    """Request handler for :class:`RecordingMemorySink`.

    Records every fused-memory ``tools/call`` write on the owning server's
    shared ``writes`` list and replies with a benign JSON-RPC success envelope
    (mirroring ``_StubMcpSession._envelope``). Any POST path is accepted — the
    workflow write path targets ``{url}/mcp`` but ``BaseHTTPRequestHandler``
    routes every POST here regardless of path.
    """

    def do_POST(self) -> None:  # BaseHTTPRequestHandler API name
        server: Any = self.server  # _RecordingMemoryServer (carries writes/_envelope)
        length = int(self.headers.get('Content-Length', 0) or 0)
        raw = self.rfile.read(length) if length > 0 else b''
        try:
            body = json.loads(raw) if raw else {}
        except (ValueError, TypeError):
            body = {}

        if isinstance(body, dict) and body.get('method') == 'tools/call':
            params = body.get('params') or {}
            server.writes.append((params.get('name'), params.get('arguments', {})))

        payload = json.dumps(server._envelope('ok')).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:  # stdlib API name
        """Silence the default stderr access log (no per-request spam)."""


class _RecordingMemoryServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying the shared ``writes`` list + JSON-RPC id counter."""

    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
    ) -> None:
        super().__init__(server_address, handler_class)
        self.writes: list[tuple[str | None, dict]] = []
        self._request_id = 0

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _envelope(self, text: str) -> dict:
        return {
            'jsonrpc': '2.0',
            'id': self._next_id(),
            'result': {
                'content': [
                    {'type': 'text', 'text': text},
                ],
            },
        }


class RecordingMemorySink:
    """In-process recording HTTP endpoint for eval memory writes (D8).

    A real loopback HTTP endpoint (stdlib ``http.server``) that receives the
    raw httpx POSTs the workflow's ``_write_*_to_memory`` methods send to
    ``{self.mcp.url}/mcp``, records each fused-memory ``tools/call`` write as
    ``(tool_name, arguments)`` on :attr:`writes`, and replies with a benign
    JSON-RPC success envelope (mirroring ``_StubMcpSession._envelope`` so any
    caller that parses the reply stays happy).

    The orchestrator declares only ``httpx`` (a client) — no
    aiohttp/starlette — and the workflow write path is a raw httpx POST to a
    URL, so a real HTTP endpoint (not an MCP-session stub) is required to
    receive it. Stdlib ``http.server`` adds no dependency.

    Isolation: pass :attr:`url` as
    ``build_eval_orch_config(..., memory_endpoint=sink.url)`` (or
    ``run_eval(..., memory_endpoint=sink.url)``) so
    ``orch_config.fused_memory.url`` (hence ``self.mcp.url``) routes every eval
    memory write here instead of the real production dark_factory store. The
    caller owns the lifecycle via the context-manager protocol::

        with RecordingMemorySink() as sink:
            orch_config = build_eval_orch_config(cfg, task, base, memory_endpoint=sink.url)
            ...
            assert sink.writes  # what would have been written to production
    """

    def __init__(self) -> None:
        # Bind to an ephemeral 127.0.0.1 port immediately (HTTPServer binds in
        # __init__), so .url is valid before the serving thread starts.
        self._server = _RecordingMemoryServer(('127.0.0.1', 0), _RecordingMemoryHandler)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """The bound loopback base URL, e.g. ``http://127.0.0.1:54321``."""
        port = self._server.server_address[1]
        return f'http://127.0.0.1:{port}'

    @property
    def writes(self) -> list[tuple[str | None, dict]]:
        """Recorded ``(tool_name, arguments)`` for every POSTed ``tools/call``."""
        return self._server.writes

    def __enter__(self) -> RecordingMemorySink:
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name='recording-memory-sink',
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


if __name__ == '__main__':
    from orchestrator.cli_config import load_program_dotenv
    from orchestrator.evals.cli import eval_cmd
    load_program_dotenv()
    eval_cmd()
