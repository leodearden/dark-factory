"""Eval-cell metric vocabularies, the EvalMetrics record and its pure scoring."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypedDict

from shared.vllm_bridge_route import BridgeSettings

# The per-token cost formula and its primitives have a SINGLE home in
# agents.token_pricing, a leaf module that invoke._estimate_cost prices through
# too, so runtime and eval figures cannot drift apart.
from orchestrator.agents.token_pricing import FALLBACK_PRICE, TokenUsage, price_tokens
from orchestrator.config import ENV_OVERRIDE_ROLES
from orchestrator.routing import configured_model
from orchestrator.shadow_types import ReferenceKind
from orchestrator.workflow_types import WorkflowOutcome

from .cell_sandbox import CellSandbox
from .measurement import UnmeasuredRecord, workflow_invocation_errors
from .plan_predicates import is_scorable_plan

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    # TYPE_CHECKING only, deliberately: this module must not gain a RUNTIME
    # import of orchestrator.artifacts. read_decline_artifacts below reaches
    # the readers by getattr, so it needs the NAME for the signature and
    # nothing at import time.
    from orchestrator.artifacts import TaskArtifacts
    from orchestrator.config import ModelsConfig
    from orchestrator.review_outcome import ReviewRoundCounts
    from orchestrator.routing import DispatchedRoute
    from orchestrator.workflow import FailedInvocation, InvocationUsage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Terminal outcome vocabulary (task 4760) — what the architect's LAST statement
# about the task actually was.
#
# ``DECLINE_READERS`` single-sources the kind <-> artifact correspondence: each
# key is a member of DECLINE_KINDS, each value the ``TaskArtifacts`` reader that
# answers "did the architect take that exit?".  It is the ONE place the two
# vocabularies below and :func:`read_decline_artifacts` all derive from, so a
# sixth architect exit cannot be half-added.
# test_eval_terminal_kind.py::test_every_decline_kind_has_a_real_task_artifacts_reader
# pins every value against the real class, so a rename there fails the suite
# instead of silently degrading that kind to ``'none'``.
# ---------------------------------------------------------------------------
DECLINE_READERS: Mapping[str, str] = MappingProxyType({
    'already_done': 'read_already_done',
    'blocking_dependency': 'read_blocking_dependency',
    'false_premise': 'read_false_premise',
    'unactionable': 'read_unactionable_task',
    'ready_to_merge': 'read_ready_to_merge',
})

# The five EXPLICIT plan-tools decline exits (plan_tools._report_* →
# artifacts.TaskArtifacts.write_*), in the fixed order that breaks a
# same-timestamp tie in :func:`resolve_terminal_kind`.
DECLINE_KINDS: tuple[str, ...] = tuple(DECLINE_READERS)

# The CLOSED terminal vocabulary: a scorable plan, the five declines, or
# neither.  :func:`resolve_terminal_kind` always returns a member of this tuple.
TERMINAL_KINDS: tuple[str, ...] = ('planned', *DECLINE_KINDS, 'none')


class RoleUnderTest(StrEnum):
    """Which role an eval cell put under test."""

    IMPLEMENTER = 'implementer'
    ARCHITECT = 'architect'
    JUDGE = 'judge'
    END_TO_END = 'end_to_end'


class EndpointKind(StrEnum):
    """Who serves the candidate's model, as its config builder declares it.

    Orthogonal to the harness, which ``EvalConfig.backend`` records.
    """

    NATIVE_ANTHROPIC = 'native_anthropic'
    """Anthropic's own API serves the model."""
    SELF_HOSTED_VLLM = 'self_hosted_vllm'
    """A vLLM server we run, whether a workstation or a RunPod pod."""
    VENDOR_CLOUD = 'vendor_cloud'
    """A third-party model vendor's hosted API, metered or subscription, whichever harness drives it."""


# The roles an OFAT candidate can vary; END_TO_END is a methodology stage.
CANDIDATE_ROLES: frozenset[RoleUnderTest] = frozenset({
    RoleUnderTest.IMPLEMENTER, RoleUnderTest.ARCHITECT, RoleUnderTest.JUDGE,
})

# Per role under test, the workflow roles whose spend is the candidate's.
CANDIDATE_WORKFLOW_ROLES: Mapping[RoleUnderTest, frozenset[str]] = MappingProxyType({
    RoleUnderTest.IMPLEMENTER: frozenset({'implementer', 'debugger'}),
    RoleUnderTest.ARCHITECT: frozenset({'architect'}),
    RoleUnderTest.JUDGE: frozenset({'judge'}),
    RoleUnderTest.END_TO_END: frozenset({'architect', 'implementer', 'debugger'}),
})


class DispatchRecord(TypedDict):
    """The persisted, JSON-safe form of one distinct route a role ran on."""

    model: str
    served_model_id: str | None
    source_layer: str
    rule_id: str | None
    # The model the cell config seats for the role (routing.configured_model);
    # None: the config seats none.
    configured_model: str | None
    # The decision's rejected reasons; forensic only, nothing parses them.
    rejected: list[str]


class ReviewRoundRecord(TypedDict):
    """The persisted, JSON-safe counts of one decided review round."""

    blocking: int
    suggestions: int


class RoleUsage(TypedDict):
    """The persisted, JSON-safe usage of one workflow role, or of several roles summed."""

    invocations: int
    turns: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_create_tokens: int
    cost_usd: float
    cost_source: str


@dataclass
class EvalMetrics:
    """Metrics collected from a single eval run."""

    # Correctness (pass/fail gate). ``None`` means "unknown / suspicious" —
    # see the false-green and null-work guards at the bottom of
    # ``runner.collect_metrics``.
    tests_pass: bool | None = False
    lint_clean: bool | None = False
    typecheck_clean: bool | None = False
    plan_completion_pct: float = 0.0
    plan_steps: int = 0

    # Efficiency
    cost_usd: float = 0.0
    # Cost provenance (Invariant P5): one of 'price_table' |
    # 'price_table_no_cache_rate' | 'cli' | 'unpriced_proxy' | 'mixed'. The
    # first four are what :func:`resolve_cost_usd` resolves for a SINGLE
    # invocation's spend. 'price_table_no_cache_rate' is a listed model whose
    # entry lacks a cache rate its tokens needed: the figure prices those cache
    # tokens at input_per_1m in place of the missing rate, which over-states
    # cache reads and under-states a provider's surcharged cache writes.
    # 'mixed' labels a sum whose components' sources disagree, rather than
    # letting one label silently describe them all: the ARCHITECT path's
    # two-component sum (architect spend + plan-judge spend, see
    # :func:`compose_cost_source`), and a workflow cell whose roles resolved
    # differently (see :func:`summarize_cost_sources`). Defaults to 'cli' (the
    # trustworthy native-cloud source) so a result JSON persisted before this
    # field existed reads back sanely.
    cost_source: str = 'cli'
    # True when the cell config's env_overrides point the Claude CLI at a
    # non-Anthropic base URL (is_proxied_endpoint). On an architect cell that env
    # is the architect's, and resolve_cost_usd never takes its CLI cost figure.
    # On a workflow cell it reaches only config.py::ENV_OVERRIDE_ROLES; each
    # role's own trust is role_cli_cost_untrusted, so cost_usd can hold other
    # roles' trusted CLI figures. Legacy cells stored this as 'is_local_model'
    # (results.py legacy rule).
    cli_cost_untrusted: bool = False
    # The declared EvalConfig.endpoint_kind of the config whose env the cell's
    # workflow ran under, which is not always the labelled candidate: run_eval's
    # implementer config (on a judge cell, the pinned implementer, not the judge
    # candidate), run_end_to_end's impl_config (not the architect), and the
    # architect config on an architect cell. None for a cell recorded before
    # task 9970.
    endpoint_kind: EndpointKind | None = None
    # What shared.vllm_bridge did to this cell's claude calls (task 9969; bridge_stamps). None:
    # not recorded (a cell from before these fields, the architect path, or an unreadable record).
    bridged: bool | None = None
    stream_forced_off: bool | None = None
    output_cap: int | None = None
    workflow_duration_ms: int = 0
    turns_used: int = 0
    iterations: int = 0          # implementer re-invocations
    debug_cycles: int = 0        # debugger invocations

    # Judge spend, populated by TWO producers: ``runner.collect_metrics`` copies it
    # from ``workflow.metrics`` on the implementer path (the completion judge,
    # ζ), and ``run_architect_eval`` sets it from the plan judge's verdict on
    # the architect path (θ, eval-revival υ). judge_cost_usd is a SUBSET of
    # cost_usd on BOTH paths, not disjoint — report generators should not
    # double-count. A $0.00 judge_cost_usd on an architect cell does not mean
    # the judge ran for free; it means the judge was either SKIPPED (tainted,
    # refused-with-a-plan, or an unscorable plan — judge_invocations reads 0)
    # or RAISED after being asked (judge_invocations ALSO reads 0 there,
    # because whether ``invoke_agent`` was ever reached before the raise
    # isn't determinable from the runner — but ``invocation_errors`` then
    # carries a judge/raised record, so the cell is legible as "judge raised,
    # spend unknown", not silently byte-indistinguishable from a skip).
    judge_invocations: int = 0
    judge_cost_usd: float = 0.0
    judge_early_exits: int = 0

    # Token usage
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0

    # Quality signals
    review_blocking_issues: int = 0
    review_suggestions: int = 0
    # One entry per decided review round, in order, and the implementer amendment
    # passes, suggestion- or blocker-driven. None means not recorded: a cell before
    # task 9921, an architect cell, or a collection that raised. The two counts
    # above stay final-round.
    review_rounds: list[ReviewRoundRecord] | None = None
    amendment_rounds: int | None = None
    lines_changed: int = 0
    files_changed: int = 0

    # Inference speed
    tokens_per_second: float = 0.0       # output_tokens / generation_seconds

    # Derived
    composite_score: float = 0.0

    # Recovery-behavior rubric (eval-revival η) — a rubric DISTINCT from the
    # base composite, populated ONLY for adversarial fixtures. ``None`` is the
    # C4 ``recovery_score | null`` sentinel for non-adversarial runs, kept
    # distinct from a genuinely scored ``0.0``.
    recovery_score: float | None = None

    # Whether this run scored an ADVERSARIAL fixture (eval-revival η), threaded
    # explicitly from the task record. Kept distinct from ``recovery_score`` so
    # that a recovery-scoring FAILURE (which the ``runner.collect_metrics`` guard
    # degrades to ``recovery_score=None``) stays distinguishable from a
    # genuinely non-adversarial run: the report keys its ``adversarial`` column
    # on THIS flag, not on ``recovery_score is not None``. Otherwise an
    # adversarial run whose recovery scoring raised would be silently mislabeled
    # ``adversarial: false``, hiding the failure.
    adversarial: bool = False

    # Plan-quality rubric (eval-revival θ) — the architect-eval analogues of
    # recovery_score/adversarial above. ``plan_quality`` is a rubric DISTINCT
    # from the base composite, populated ONLY for architect runs
    # (role_under_test ARCHITECT); ``None`` is the C4 ``plan_quality | null``
    # sentinel for non-architect (implementer) runs, kept distinct from a
    # genuinely scored ``0.0``. Unlike recovery scoring (which degrades to None
    # on failure), an architect run that was actually ASKED always emits a
    # non-sentinel float — ``run_architect_eval`` degrades to the deterministic
    # ``score_plan_structure`` floor if the LLM plan judge fails.
    #
    # ``None`` therefore has exactly TWO causes, disambiguated by the markers
    # below: (1) not an architect run at all (role_under_test not ARCHITECT,
    # ``cap_tainted`` False), or (2) an architect run we could NOT measure
    # because the invocation was refused at the transport layer — a 429 cap hit
    # or auth failure — which carries ``cap_tainted=True`` and an architect
    # ``invocation_errors`` record (task 3118). A scoring FAILURE is still never a cause:
    # it degrades to the structural floor, not to None.
    plan_quality: float | None = None

    # END_TO_END marks a both-live methodology cell. None only for cells persisted
    # before task 6738, which results.normalize_legacy_metrics maps to IMPLEMENTER.
    role_under_test: RoleUnderTest | None = None

    # Infra-failure markers (tasks 3118, 6734). ``invocation_errors`` holds one
    # typed record per stage that produced no measurement; ``None`` means none was
    # observed, including an ordinary content failure, which keeps scoring.
    # ``cap_tainted`` is the scoring decision: no model content exists, so every
    # aggregate EXCLUDES the cell. docs/plan-scoring-and-judge.md, "Unmeasured
    # cells: typed causes (task 6734)".
    invocation_errors: list[UnmeasuredRecord] | None = None
    cap_tainted: bool = False

    # The third member of that family (eval-revival σ, task 3628) — a VALIDITY
    # bound rather than an exclusion.
    #
    # True means: this cell's persisted ``plan_quality`` IS the LLM judge's own
    # score, and the judge was handed an EMPTY ``reference_diff``. It graded
    # the plan on PLAUSIBILITY, never against the landed change, because no
    # ground truth was available (the fixture carried no ``reference`` block or
    # no ``post_task_commit``, or materializing the diff failed).
    #
    # What it does NOT mean: it is NOT an exclusion. The cell stays in every
    # pool — quality, composite, cost — at its real score, and the reported
    # means still average it in. Only the CONFIDENCE attached to that number is
    # reduced. That is what makes it disjoint from both existing counts:
    # ``cap_tainted`` cells have no ``plan_quality`` at all, so there is
    # nothing to bound; and a no-plan/structural-floor cell's score comes from
    # ``score_plan_structure``, which never consults a reference, so it is
    # valid ground-truth-independently. Marking either would inflate the count
    # with cells that are not at risk and make the bound useless.
    #
    # ``False`` is the right legacy default for the same reason ``cap_tainted``
    # defaults False: a result persisted before this field existed reads back
    # as not-degraded. Cell-level ABSENCE, however, is NOT interchangeable with
    # False — ``to_dict`` is a bare ``asdict``, so every cell written by
    # post-σ code carries the key, and a consumer
    # (``scripts/run_fable_trial_v2_campaign.py``, task 3632) reads a MISSING
    # key as "never measured". Do not make the write conditional.
    #
    # Provenance: the 2026-07-29 v1 campaign judged half the hard subset this
    # way — including reify_task_12, the fixture carrying the entire v1 result
    # — and it was discoverable only by archaeology
    # (``docs/plan-scoring-and-judge.md``). This marker exists so the next
    # referenceless fixture is loud at run time instead.
    judged_without_reference: bool = False

    # The architect's TERMINAL STATEMENT about this task (task 4760) — a member
    # of ``TERMINAL_KINDS``, resolved by :func:`resolve_terminal_kind`:
    #
    #   ``'planned'``               a scorable plan was the terminal statement.
    #   ``'already_done'`` |
    #   ``'blocking_dependency'`` |
    #   ``'false_premise'`` |
    #   ``'unactionable'`` |
    #   ``'ready_to_merge'``        the architect took THAT explicit plan-tools
    #                               exit (plan_tools._report_* → an artifact on
    #                               disk), which the prompt tells it to take
    #                               INSTEAD of planning.
    #   ``'none'``                  neither a scorable plan nor any decline
    #                               artifact — the genuine "could not plan"
    #                               outcome, or an infra failure (read
    #                               ``invocation_errors`` / ``cap_tainted`` to
    #                               tell those two apart).
    #
    # A DECLINE IS NOT A FAILURE. ``plan_steps``, ``produced_a_plan`` and the
    # report layer's ``plan_rate`` are DELIBERATELY untouched by this field —
    # planRate keeps its exact historical derivation (``plan_steps > 0``) so
    # every committed campaign artifact quoting it stays comparable. This field
    # exists so a ``plan_steps = 0`` cell can be split BY CAUSE without
    # transcript forensics, which is the whole defect: tranche-1's 47 no-plan
    # cells were every one of them an explicit, server-accepted decline, and
    # the readout could not say so because the artifacts were rmtree'd
    # unread. A plan-then-decline cell persists BOTH facts
    # (``plan_steps=6, terminal_kind='already_done'``), so neither reading is
    # destroyed.
    #
    # ``None`` means NOT MEASURED: either a non-architect cell (disambiguated by
    # ``role_under_test``, exactly as ``plan_quality``'s null is) or a cell
    # persisted before this field existed. A MISSING KEY means the same thing,
    # and every consumer reads the two ALIKE: :func:`terminal_kind_of` answers
    # ``None`` for both, and the report layer's ``terminal_kind_unmeasured``
    # counts both. That is deliberate. Over the architect rows that count ranges
    # on, the two shapes state ONE fact — nobody resolved this cell's terminal
    # statement — and giving an explicit null its own silent third arm would
    # read it back as "measured, did not decline", which is the exact collapse
    # the counter exists to prevent.
    #
    # Do not make the write conditional even so. ``to_dict`` below is a bare
    # ``asdict``, so every cell written by post-4760 code carries the key
    # regardless of value; THAT is what keeps ``terminal_kind_unmeasured``
    # meaning "the instrument did not exist yet" instead of "the instrument
    # declined to say", and it is the same presence-on-every-cell property
    # ``judged_without_reference`` depends on. A consumer that ever needs to
    # separate the two causes can still test key PRESENCE directly — none does
    # today, and the count above deliberately does not.
    terminal_kind: str | None = None

    # The replay regime the harness ran this architect-bearing cell under
    # (``replay_frame.REPLAY_FRAME_ID``). ``None`` means not framed: a cell from
    # before task 4844, or a path with no live architect such as ``run_eval``.
    # The key is written unconditionally; see docs/eval-replay-frame.md.
    replay_frame: str | None = None

    # What this cell's sandboxed agents ran under (evals/cell_sandbox.py::CellSandbox).
    # None means an architect cell, whose agents are all unsandboxed roles, or a
    # cell recorded before task 9849. Since that task an architect cell of a
    # fixture from another project does run with that project's agent env
    # (evals/fixture_agent_env.py).
    sandbox_backend: CellSandbox | None = None

    # Per role, the distinct routes its invocations ran on. None means not
    # recorded (a cell before task 8499, or summarising the routes failed);
    # off_pin_roles reads it.
    dispatched_models: dict[str, list[DispatchRecord]] | None = None

    # Per workflow role, what its invocations spent, each role priced at its own
    # model (role_usage). None means not recorded: a cell before task 9968, the
    # architect path, or a failed collection. See docs/plan-scoring-and-judge.md
    # "Workflow cells: per-role usage (task 9968)".
    role_usage: dict[str, RoleUsage] | None = None
    # The sum of role_usage over the roles whose spend is the candidate's
    # (candidate_usage); None exactly when role_usage is.
    candidate_usage: RoleUsage | None = None

    # Live shadow eval (plans/live-shadow-eval-prd.md C1/C4): the shadow_cells row
    # is the record's home and this is its pointer. None on every non-shadow cell
    # and on every result persisted before these fields existed.
    shadow_cell_id: str | None = None
    reference_kind: ReferenceKind | None = None

    def __post_init__(self) -> None:
        if self.reference_kind is not None:
            self.reference_kind = ReferenceKind(self.reference_kind)
        if self.endpoint_kind is not None:
            self.endpoint_kind = EndpointKind(self.endpoint_kind)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalMetrics:
        """A persisted metrics dict read back; a key this dataclass does not declare is ignored."""
        declared = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in declared})


def terminal_kind_of(metrics: dict[str, Any]) -> str | None:
    """THE consumer accessor for :attr:`EvalMetrics.terminal_kind` (task 4760).

    Sibling of ``plan_predicates.produced_a_plan``: both read ONE persisted field off
    a metrics dict and nothing else, and both exist so the report layer and the
    campaign driver consult the same expression rather than two bare ``.get``
    calls that a later change has to keep in sync.

    Returns ``None`` for BOTH a missing key and an explicit ``None`` — the two
    are indistinguishable to a consumer that only wants the kind, and both mean
    UNMEASURED. ``plan_quality_report.py::build_plan_quality_report``'s
    ``terminal_kind_unmeasured`` counts them TOGETHER, through this accessor,
    on purpose: over the architect rows it counts, the two shapes state one
    fact, and a third arm for the explicit null would read that cell back as
    "did not decline" — see the field's docstring.

    A caller that genuinely needs to separate "predates the field" from "the
    field was written null" must test key PRESENCE (``'terminal_kind' in
    metrics``) itself. That test means something only because the write is
    never conditional; no caller needs it today.

    Pure: no I/O, no mutation.
    """
    return metrics.get('terminal_kind')


def dispatched_models(
    routes: Iterable[DispatchedRoute], models: ModelsConfig,
) -> dict[str, list[DispatchRecord]]:
    """Per role, the distinct :class:`DispatchRecord` of *routes*, in first-dispatch
    order, each stamped with the model *models* seats for that role."""
    by_role: dict[str, list[DispatchRecord]] = {}
    for route in routes:
        record = DispatchRecord(
            model=route.decision.model,
            served_model_id=route.served_model_id,
            source_layer=route.decision.source_layer,
            rule_id=route.decision.rule_id,
            configured_model=configured_model(route.role_name, models),
            rejected=list(route.decision.rejected),
        )
        records = by_role.setdefault(route.role_name, [])
        if record not in records:
            records.append(record)
    return by_role


def review_round_records(rounds: Iterable[ReviewRoundCounts]) -> list[ReviewRoundRecord]:
    """The persisted form of each decided review round's counts, in order."""
    return [
        ReviewRoundRecord(blocking=r.blocking, suggestions=r.suggestions) for r in rounds
    ]


class ReviewRoundStamps(TypedDict):
    """The :class:`EvalMetrics` fields that record a workflow cell's review rounds and amendments."""

    review_rounds: list[ReviewRoundRecord]
    amendment_rounds: int


def review_round_stamps(
    rounds: tuple[ReviewRoundCounts, ...], amendment_rounds: int,
) -> ReviewRoundStamps:
    """The review-round fields of a workflow cell with these decided *rounds* and *amendment_rounds*.

    Raises TypeError unless *rounds* is a tuple and *amendment_rounds* an int.
    """
    if not isinstance(rounds, tuple):
        raise TypeError(f'not a tuple of review rounds: {rounds!r}')
    if not isinstance(amendment_rounds, int):
        raise TypeError(f'not an amendment count: {amendment_rounds!r}')
    return ReviewRoundStamps(
        review_rounds=review_round_records(rounds), amendment_rounds=amendment_rounds,
    )


def off_pin_roles(dispatched: Mapping[str, list[DispatchRecord]] | None) -> list[str] | None:
    """THE consumer accessor for :attr:`EvalMetrics.dispatched_models`.

    In an eval cell the config pins a role's model only through its ModelsConfig
    seat, so the off-pin roles are the sorted roles with a seat that ran any model
    other than the seated one. A role with no seat (e.g.
    agents/resettled_adjudicator.py::RESETTLED_ADJUDICATOR) runs its role
    default and is never off-pin. ``None`` when the dispatches were not
    recorded.
    """
    if dispatched is None:
        return None
    return sorted(
        role for role, records in dispatched.items()
        if any(
            record['configured_model'] is not None
            and record['model'] != record['configured_model']
            for record in records
        )
    )


class BridgeStamps(TypedDict):
    """The :class:`EvalMetrics` fields that record what shared.vllm_bridge did to a cell."""

    bridged: bool
    stream_forced_off: bool
    output_cap: int | None


def bridge_stamps(settings: BridgeSettings | None) -> BridgeStamps:
    """The bridge fields of a cell whose workflow's combined bridge settings are *settings*.

    Raises TypeError for anything that is neither a BridgeSettings nor None.
    """
    if settings is None:
        return BridgeStamps(bridged=False, stream_forced_off=False, output_cap=None)
    if not isinstance(settings, BridgeSettings):
        raise TypeError(f'not a BridgeSettings: {settings!r}')
    return BridgeStamps(
        bridged=True, stream_forced_off=settings.stream_forced_off, output_cap=settings.output_cap,
    )


class TaintStamps(TypedDict):
    """The :class:`EvalMetrics` fields that record which of a cell's invocations were refused."""

    invocation_errors: list[UnmeasuredRecord] | None
    cap_tainted: bool


def workflow_taint_stamps(failures: tuple[FailedInvocation, ...]) -> TaintStamps:
    """The taint fields of a workflow cell whose failed invocations are *failures*.

    Raises TypeError for anything that is not a tuple.
    """
    if not isinstance(failures, tuple):
        raise TypeError(f'not a tuple of failed invocations: {failures!r}')
    records = workflow_invocation_errors(failures)
    return TaintStamps(invocation_errors=records or None, cap_tainted=bool(records))


def _parse_terminal_stamp(value: object) -> datetime | None:
    """Parse one ISO-8601 terminal-call stamp, or ``None`` if it cannot order.

    Both producers write ``datetime.now(UTC).isoformat()`` — the five
    ``artifacts.TaskArtifacts.write_*`` decline artifacts stamp ``reported_at``
    and ``plan_tools._confirm_plan`` stamps ``_finalized_at`` — so the two are
    directly comparable and no inference is needed. Anything else (absent,
    empty, not a string, unparseable) returns ``None``, which
    :func:`resolve_terminal_kind` reads as UNORDERABLE.

    A NAIVE stamp is normalised to UTC rather than rejected: both producers
    write UTC, so that is the faithful reading, and it keeps the comparison
    TOTAL — an aware-vs-naive ``>`` raises ``TypeError``, which inside
    ``run_architect_eval``'s ``finally`` would cost an already-scored cell.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _stamp_of(artifact: object, field: str) -> datetime | None:
    """``_parse_terminal_stamp`` of ``artifact[field]``, tolerating a non-dict."""
    if not isinstance(artifact, dict):
        return None
    return _parse_terminal_stamp(artifact.get(field))


def resolve_terminal_kind(
    plan: dict | None,
    declines: Mapping[str, dict | None],
) -> str:
    """Resolve the architect's TERMINAL STATEMENT to one ``TERMINAL_KINDS`` member.

    PURE: plain dicts in, a string out. No I/O, and neither argument is
    mutated. ``plan`` is what ``artifacts.read_plan`` returned; ``declines`` is
    what :func:`read_decline_artifacts` returned (a possibly-partial map of
    kind -> artifact-or-``None``).

    **LAST TERMINAL CALL WINS** — the policy, and why it is this one. A cell can
    carry BOTH a plan and a decline: on reify_task_4026 / run e522b1b0 the
    architect confirmed a 6-step plan and then, at turn 176, called
    ``report_task_already_done``. Scoring that as a planning success reports
    the OPPOSITE of what the model itself concluded, so the LAST of the two
    statements is the one this function returns. It is decided from timestamps
    both producers already write (``reported_at`` vs ``_finalized_at``, same
    format — see :func:`_parse_terminal_stamp`), so it is an exact comparison
    rather than an inference, and it needs no new plumbing.

    **AMBIGUITY RESOLVES TOWARD THE DECLINE.** A decline artifact exists only
    because the architect made an explicit, server-accepted terminal tool call
    that the prompt tells it to make INSTEAD of planning; a plan without
    ``_finalized_at`` is, by ``workflow._plan``'s own rule, not a terminal
    statement at all. So the plan wins ONLY when it is confirmed AND provably
    later. Concretely, the decline side wins whenever: the plan is not scorable,
    the plan carries no parseable ``_finalized_at``, the winning decline carries
    no parseable ``reported_at``, or the two stamps are equal.

    Winner selection among SEVERAL declines: the one with the greatest
    ``reported_at``, with an UNORDERABLE stamp sorting last (i.e. winning),
    because a decline nobody can place in time is exactly the ambiguity the rule
    above resolves toward. Ties, and the all-unorderable case, break by the
    fixed :data:`DECLINE_KINDS` order, so the same input always resolves the
    same way.

    This changes NO existing metric. ``plan_steps`` still counts the plan's
    steps and ``produced_a_plan`` still derives planRate from it, so a
    plan-then-decline cell persists BOTH facts and a downstream reader can
    bucket it either way. See :attr:`EvalMetrics.terminal_kind`.
    """
    # Built in DECLINE_KINDS order, so every fallback below (`[0]`, and the
    # first-match scan) applies the fixed precedence rather than dict order.
    present = [kind for kind in DECLINE_KINDS if declines.get(kind)]
    if not present:
        return 'planned' if is_scorable_plan(plan) else 'none'

    stamps = {k: _stamp_of(declines.get(k), 'reported_at') for k in present}
    orderable = {k: at for k, at in stamps.items() if at is not None}
    if len(orderable) < len(present):
        # At least one present decline cannot be placed in time: it sorts last,
        # so it wins, and the plan can never be shown to be later than it.
        winner, winner_at = next(k for k in present if stamps[k] is None), None
    else:
        winner_at = max(orderable.values())
        winner = next(k for k in present if stamps[k] == winner_at)

    if not is_scorable_plan(plan) or winner_at is None:
        return winner
    finalized_at = _stamp_of(plan, '_finalized_at')
    return 'planned' if finalized_at is not None and finalized_at > winner_at else winner


def read_decline_artifacts(
    artifacts: TaskArtifacts | None,
) -> dict[str, dict | None]:
    """Read all five decline artifacts off ``artifacts``, best-effort (task 4760).

    Returns a map whose key set is ALWAYS exactly :data:`DECLINE_KINDS` — a kind
    the architect did not report reads ``None``, and so does a kind that could
    not be read. A complete key set means a consumer never has to distinguish
    "not reported" from "not asked".

    PER-KIND DEGRADATION: an unreadable field costs exactly ONE field's
    visibility, never the whole eval cell. Each reader is called inside its own
    ``try/except Exception`` that logs a warning naming the kind, so a corrupt
    ``already_done.json`` still lets the other four report. EVERY route to ``None``-for-an-unreadable-kind
    logs — the raise, the missing reader, and a file whose JSON parses but is
    not an OBJECT (``[]``, ``"x"``, ``3``), which no ``except`` would catch.
    Only a kind the architect never reported goes quiet, because that ``None``
    is a measurement, not a degradation. This matters because the SOLE caller,
    ``architect_eval.invoke_architect``, reads immediately before
    ``cleanup_worktree`` ``rmtree``s the meta root — the last moment the
    artifacts exist — where a raise would turn an already-scored cell into a
    lost run.

    ``artifacts is None`` (the harness-error path, where it was never
    constructed) and an object missing a reader (a legacy or monkeypatched
    double) both yield the all-``None`` map rather than raising.
    """
    out: dict[str, dict | None] = dict.fromkeys(DECLINE_KINDS)
    if artifacts is None:
        return out
    for kind, reader_name in DECLINE_READERS.items():
        reader = getattr(artifacts, reader_name, None)
        if not callable(reader):
            logger.warning(
                'decline artifact %s unreadable: %s has no %s()',
                kind, type(artifacts).__name__, reader_name,
            )
            continue
        try:
            artifact = reader()
        except Exception as exc:
            logger.warning(
                'decline artifact %s unreadable (%s): %s', kind,
                type(exc).__name__, exc,
            )
            continue
        if artifact is not None and not isinstance(artifact, dict):
            # A file holding VALID JSON that is not an object (``[]``, ``"x"``,
            # ``3``) parses cleanly, so neither ``except`` above fires — and
            # dropping it silently would read downstream as "the architect
            # never declined", degrading exactly the signal this function
            # exists to make legible. Loud over silent: same warning shape as
            # the two above, naming the kind and what was actually seen.
            logger.warning(
                'decline artifact %s unreadable: expected a JSON object, got %s',
                kind, type(artifact).__name__,
            )
            continue
        out[kind] = artifact
    return out


def is_false_green(m: EvalMetrics, max_iterations: int) -> bool:
    """The 404-bug signature: iteration cap hit with zero work but T/T/T.

    When every agent subprocess errors at the network layer (e.g. the vLLM
    bridge 404 bug, 2026-04-08), the workflow burns through its iteration
    budget making no code changes, verify then runs against the untouched
    baseline, and reports clean gates for whatever the pre-task tree already
    passed. Cost lands at $0 because the CLI never completed a usage-tracked
    turn. See ``docs/vllm-eval-status.md`` (2026-04-08 afternoon).
    """
    return (
        bool(m.tests_pass)
        and m.lines_changed == 0
        and m.files_changed == 0
        and m.iterations >= max_iterations
        and m.cost_usd == 0.0
    )


def is_null_work(m: EvalMetrics) -> bool:
    """The NULL-byte implementer signature: real inference but zero code changes.

    When a vLLM model emits pad tokens (\\u0000) instead of tool calls — e.g.
    the reap-139b minimax_m2 parser bug (2026-04-08) — the Claude CLI reports
    "success" on each turn but no tool calls are executed, so the worktree is
    unchanged.  Cost is non-zero because inference actually ran, distinguishing
    this from the 404-bug (``is_false_green``).  Verify gates then pass
    against the unchanged baseline → false T/T/T.
    """
    return (
        m.iterations > 0
        and m.lines_changed == 0
        and m.files_changed == 0
        and m.cost_usd > 0
    )


def reached_done(outcome: str) -> bool:
    """Did the cell's workflow reach DONE? The one predicate the persisted composite
    and the report's hard gate both read."""
    return outcome == WorkflowOutcome.DONE.value


def compute_composite(m: EvalMetrics) -> float:
    """Pure quality score bounded to 0..1.

    - Fails tests (or ``tests_pass=None`` from the false-green/null-work
      guards) → score 0
    - blocking_rate = blocking_issues / plan_steps (larger tasks tolerate more issues)
    - debug_cycles get a light penalty (the system self-correcting is good)
    - Final score = quality, clamped to [0, 1]

    ``plan_completion_pct`` is still collected as a diagnostic signal (visible
    in result JSON) but no longer gates the composite. It was previously a
    multiplier, but local models that write correct code without updating
    plan.json status fields would get score 0 despite T/T/T gates.

    The cell's outcome is not an input: its persisting caller applies
    :func:`reached_done` as the outcome gate.
    """
    if not m.tests_pass:
        return 0.0
    steps = max(m.plan_steps, 1)
    blocking_rate = m.review_blocking_issues / steps
    quality = 1.0 - (blocking_rate * 2.0) - (m.debug_cycles * 0.05)
    quality = max(quality, 0.0)
    quality = min(quality, 1.0)
    return round(quality, 4)


# The C4 efficiency-adjusted composite weights (decision 11 / this task λ):
# quality dominant, with cost + latency as secondary tie-breakers, summing to
# 1.0 so a best-on-every-axis run scores exactly 1.0. Code-owned (not config) so
# price can never silently override correctness.
DEFAULT_COMPOSITE_WEIGHTS: dict[str, float] = {
    'quality': 0.6,
    'cost': 0.2,
    'latency': 0.2,
}


def blend_composite(
    quality: float,
    cost_score: float,
    latency_score: float,
    *,
    tests_pass: bool | None,
    plan_only: bool = False,
    no_plan: bool = False,
    unfinished: bool = False,
    weights: dict[str, float] = DEFAULT_COMPOSITE_WEIGHTS,
) -> float:
    """The C4 efficiency-adjusted ``composite``: *quality* blended with
    normalized cost + latency scores, bounded to ``[0, 1]``.

    TWO HARD GATES, one per path, resting on ONE argument: a cheap+fast WRONG
    answer must never outrank a correct one.

    - Keeps ``compute_composite``'s gate (decision 11): a failing (or ``None``)
      *tests_pass* returns ``0.0`` regardless of the efficiency axes.
    - **no_plan** (task 3302): the architect produced NO PLAN, so the plan-only
      path returns ``0.0`` the same way. The asymmetry the earlier docstring got
      wrong is that the plan-only path bypasses *tests_pass* because "no test
      signal was collected" is not "the answer was wrong" — but "the architect
      produced no plan" IS the answer being wrong, and it is the one quality
      signal a plan-only cell ALWAYS has. It therefore gates exactly the way a
      failing workflow trial does.

    The bound *no_plan* closes: flooring such a cell's *quality* axis to ``0.0``
    (the report layer's :func:`cell_admission.plan_quality_score`) bounds only
    the 0.6 quality weight. The remaining 0.2 cost + 0.2 latency is still
    collected, so an ungated no-plan cell caps at ``0.40`` — and a cell that is
    the sole member of its ``(fixture, 'plan_only')`` group takes the report
    layer's all-trials fallback baseline, earning ratios of ``1.0`` on both axes
    and banking the full ``0.40`` for having FAILED. Measured (task 3302
    review): a no-plan cell at ``0.40`` outranked a config that produced a real
    6-step plan at ``0.26`` and survived ``select_survivors(top_k=2)``, while
    the plan-producing one was cut. Barring the cell from SEEDING its group's
    floor closes only the intra-group route; this gate closes the cross-group
    one.

    The gate is UNCONDITIONAL rather than scoped to *plan_only*, so a caller
    cannot silently bypass it by forgetting the flag. The report layer computes
    it as ``plan_only and not produced_a_plan(m)``, so it is never ``True`` on
    the workflow path — where the plan-production question does not exist.

    **unfinished** (task 9919) gates beside *no_plan*: a workflow cell whose run
    did not reach DONE (blocked, cancelled, timeout) produced no finished answer,
    so it gates like a failing trial. Ungated, its tree's passing verify plus up
    to 0.4 of efficiency credit let it outrank a done cell. The caller computes
    it, as it does *no_plan*.

    *quality* is the pure :func:`compute_composite` score; *cost_score* and
    *latency_score* are per-fixture NORMALIZED efficiency scores in ``[0, 1]``
    (``1.0`` == the cheapest / fastest run of the fixture — see
    ``composite_report.py::_ratio_score``), supplied by the report layer where the
    cross-config context to normalize exists. PURE and additive: this does not
    touch ``compute_composite``.

    **plan_only** (task 3099) — the cell under test is a PLAN-ONLY run (an
    architect eval freezes implementer/debugger/reviewer/verify), so no test was
    ever run and there is no test signal to gate on. The caller then supplies
    *quality* as the θ-rubric ``plan_quality`` and the ``tests_pass`` hard gate
    is deliberately bypassed: keeping it would read "no signal collected" as
    "the answer was wrong" and zero the number that drives survivor selection.

    Under *plan_only* the CALLER — not this function — owns the exclusion of an
    UNMEASURABLE cell: a cap-tainted trial (no ``plan_quality`` at all) must be
    dropped from the pool by the report layer, never passed here as a fabricated
    ``0.0``, which would penalise whichever candidate happened to be scheduled
    inside a cap window (the task-3118 invariant, one layer up). *no_plan* is
    owned by the caller for the same reason it owns *tests_pass* and *plan_only*:
    this function stays PURE over floats + bools and never sees a metrics dict.
    """
    # The two hard gates, as one parallel pair — not one gate plus a special
    # case. Left: the workflow path's answer was wrong. Right: there was no
    # answer (no plan, or a workflow that never reached DONE).
    if not plan_only and not tests_pass:
        return 0.0
    if no_plan or unfinished:
        return 0.0
    blended = (
        weights['quality'] * quality
        + weights['cost'] * cost_score
        + weights['latency'] * latency_score
    )
    return round(min(max(blended, 0.0), 1.0), 4)


def is_proxied_endpoint(env_overrides: dict[str, str] | None) -> bool:
    """Whether *env_overrides* points the CLI at a PROXIED endpoint.

    ``ANTHROPIC_BASE_URL`` is the single leaf that tells a vLLM/proxy candidate
    apart from a native-cloud one, and THREE sites key on it: ``runner
    .build_eval_orch_config`` (which seeds :func:`claude_endpoint_price_table`
    into ``config.prices`` for a proxied candidate, task 2820),
    ``runner.collect_metrics`` (per role, through
    :func:`role_cli_cost_untrusted`) and ``architect_eval.invoke_architect``
    (both of which pass it to :func:`resolve_cost_usd` as the
    do-not-trust-the-CLI-cost flag).
    Those three MUST agree — a seeded price table beside a "native, trust the
    CLI figure" flag would resolve one candidate's cost two different ways — so
    the predicate gets ONE home rather than three copies a future change to the
    proxy signal (an additional env leaf, say) could silently desynchronise
    (the single-home discipline of task 2459; reviewer: code-reuse).

    Total: ``None``, an empty mapping and an empty URL are all native-cloud.
    """
    return bool((env_overrides or {}).get('ANTHROPIC_BASE_URL'))


def resolve_cost_usd(
    usage: TokenUsage,
    *,
    model: str,
    prices: dict[str, Any] | None,
    cli_cost_usd: float,
    cli_cost_untrusted: bool,
) -> tuple[float, str]:
    """Resolve ``(cost_usd, cost_source)`` for one invocation's *usage*, per Invariant P5.

    ``cost_source`` ∈ ``{'price_table', 'price_table_no_cache_rate', 'cli',
    'unpriced_proxy'}``:

    - **price_table** — the run's *model* is listed in *prices*: cost prices
      all four token counts through ``agents.token_pricing.price_tokens``, the
      formula ``invoke._estimate_cost`` uses. This wins even for a proxied
      endpoint — a listed price is always preferred to the
      (proxy-untrustworthy) CLI number.
    - **price_table_no_cache_rate** — listed, but the entry lacks a cache rate
      that nonzero cache tokens needed. Those tokens are priced at
      input_per_1m in place of the missing rate, and a WARNING names the
      missing keys.
    - **cli** — a NATIVE cloud endpoint (``cli_cost_untrusted=False``) whose model
      is unlisted: the CLI's own ``cli_cost_usd`` is trustworthy for the real
      Anthropic API, so it is used verbatim.
    - **unpriced_proxy** — a PROXIED endpoint (``cli_cost_untrusted=True`` —
      ``ANTHROPIC_BASE_URL`` set) whose model is unlisted: the CLI cost is
      WRONG for a proxied endpoint, so emit a loud WARNING (mirroring task
      2459) and price the usage at the DEFINED ``FALLBACK_PRICE`` — never a
      silent or raw-CLI number.

    Pure apart from logging: no I/O, no config access; *prices* is passed in
    by the caller, and ``PriceEntry`` objects and plain dicts are accepted
    interchangeably.
    """
    entry = prices.get(model) if prices else None
    if entry is not None:
        priced = price_tokens(entry, usage)
        if not priced.defaulted_rates:
            return priced.cost_usd, 'price_table'
        logger.warning(
            'Price entry for model %r has no %s; its cache tokens were priced '
            'at input_per_1m in place of the missing rate (add the rate to '
            'config.prices to silence)',
            model, ', '.join(sorted(priced.defaulted_rates)),
        )
        return priced.cost_usd, 'price_table_no_cache_rate'

    if not cli_cost_untrusted:
        # Native cloud endpoint — the CLI's own cost figure is trustworthy.
        return cli_cost_usd, 'cli'

    # Proxied endpoint with an unlisted model: the CLI cost is wrong here, so
    # warn loudly and fall back to a DEFINED rate rather than a silent number.
    logger.warning(
        'No configured price for proxied-endpoint model %r; the CLI cost is '
        'unreliable for a proxied endpoint, falling back to $%.2f/1M input, '
        '$%.2f/1M output (add it to config.prices to silence)',
        model, FALLBACK_PRICE['input_per_1m'], FALLBACK_PRICE['output_per_1m'],
    )
    return price_tokens(FALLBACK_PRICE, usage).cost_usd, 'unpriced_proxy'


def compose_cost_source(primary: str, *, secondary_cost_usd: float) -> str:
    """Collapse a TWO-COMPONENT cost sum's provenance to ONE honest label.

    :func:`resolve_cost_usd` answers "where did THIS figure come from?" for a
    single invocation. ``run_architect_eval``'s ``cost_usd`` is not a single
    invocation: it is the architect's spend PLUS the plan judge's spend. Only
    the ARCHITECT component is resolved — the plan judge is always a
    native-cloud opus call (``judge_plan_quality`` does not take the
    candidate's model or ``env_overrides``), so its CLI figure is trustworthy
    by construction and re-resolving it against the candidate's price table
    would price opus tokens at a vLLM rate.

    That is the mixed-provenance problem this helper exists to solve: the
    moment the architect side resolves to ``'price_table'`` or
    ``'unpriced_proxy'``, a single ``cost_source`` would silently describe two
    differently-sourced components. Rather than let one label stand in for two
    sources (the defect one level up, just quieter) or persist a second
    ``judge_cost_source`` field (which every result JSON written before it
    would read back as a default, mislabelling the existing corpus), the label
    COMPOSES:

    - *secondary_cost_usd* ``<= 0`` — no second component entered the sum, so
      the label describes the primary alone. This is every judge-SKIPPED
      architect branch (tainted, refused-with-a-plan, unscorable plan), plus
      the defensive negative case: :func:`~orchestrator.evals.measurement.coerce_cost_usd` already floors a
      nonsense figure to ``0.0`` upstream, and spend that did not happen must
      never MANUFACTURE a ``'mixed'`` label.
    - the two sources AGREE — that source. Today's architect cell is a native
      candidate resolving ``'cli'`` beside a ``'cli'`` judge, so a spending
      judge leaves it ``'cli'``, byte-identical to what already landed.
    - they DISAGREE — ``'mixed'``.

    ``'mixed'`` is deliberately the SAME label :func:`summarize_cost_sources`
    emits for the structurally identical situation across a workflow cell's
    roles and across a report row's trials ("this figure blends more than one
    distinct cost source, so no single source honestly labels it"). Reusing the
    word keeps ONE vocabulary across the cell and the report row, needs zero
    report-side change (a single distinct cell label passes straight through
    ``summarize_cost_sources``), and means an operator reading ``mixed`` need
    not learn which level produced it.

    The second component's source is ``'cli'`` BY CONSTRUCTION (the judge's
    native-cloud opus call), so it is NOT a parameter: a ``secondary=`` keyword
    would be speculative generality with no caller to justify it (reviewer:
    over-engineering). A future caller whose second component IS differently
    sourced adds the keyword then — a non-breaking change, since every call
    site today means ``'cli'``.

    Pure: no I/O, no config, mirroring :func:`resolve_cost_usd`.
    """
    if secondary_cost_usd <= 0.0:
        return primary
    return primary if primary == 'cli' else 'mixed'


def summarize_cost_sources(sources: Iterable[str]) -> str:
    """One label for a figure that sums components of these cost *sources*.

    Exactly one distinct source is that source, more than one is ``'mixed'``, and
    none is ``'cli'``.
    """
    distinct = set(sources)
    if not distinct:
        return 'cli'
    if len(distinct) == 1:
        return next(iter(distinct))
    return 'mixed'


def role_cli_cost_untrusted(
    role_name: str,
    *,
    env_overrides: Mapping[str, str] | None,
    role_env_overrides: Mapping[str, Mapping[str, str]],
) -> bool:
    """Whether the env workflow.py::TaskWorkflow._build_agent_env gives *role_name*
    points it at a proxied endpoint, whose CLI cost figure is untrusted."""
    cell_env = (env_overrides or {}) if role_name in ENV_OVERRIDE_ROLES else {}
    return is_proxied_endpoint({**cell_env, **role_env_overrides.get(role_name, {})})


def role_usage(
    usages: tuple[InvocationUsage, ...],
    *,
    prices: dict[str, Any] | None,
    env_overrides: Mapping[str, str] | None,
    role_env_overrides: Mapping[str, Mapping[str, str]],
) -> dict[str, RoleUsage]:
    """Per role, in first-dispatch order, what its *usages* spent, each model's share
    priced at that model by :func:`resolve_cost_usd`.

    Raises TypeError for anything that is not a tuple.
    """
    if not isinstance(usages, tuple):
        raise TypeError(f'not a tuple of invocation usages: {usages!r}')
    by_route: dict[tuple[str, str], list[InvocationUsage]] = {}
    for usage in usages:
        by_route.setdefault((usage.route.role_name, usage.route.decision.model), []).append(usage)
    shares: dict[str, list[RoleUsage]] = {}
    for (role, model), group in by_route.items():
        untrusted = role_cli_cost_untrusted(
            role, env_overrides=env_overrides, role_env_overrides=role_env_overrides,
        )
        shares.setdefault(role, []).append(
            _priced_share(group, model=model, prices=prices, cli_cost_untrusted=untrusted),
        )
    return {role: sum_role_usage(records) for role, records in shares.items()}


def _priced_share(
    group: list[InvocationUsage],
    *,
    model: str,
    prices: dict[str, Any] | None,
    cli_cost_untrusted: bool,
) -> RoleUsage:
    tokens = TokenUsage(
        input_tokens=sum(usage.tokens.input_tokens for usage in group),
        output_tokens=sum(usage.tokens.output_tokens for usage in group),
        cache_read_tokens=sum(usage.tokens.cache_read_tokens for usage in group),
        cache_create_tokens=sum(usage.tokens.cache_create_tokens for usage in group),
    )
    cost_usd, cost_source = resolve_cost_usd(
        tokens,
        model=model,
        prices=prices,
        cli_cost_usd=sum((usage.cli_cost_usd for usage in group), 0.0),
        cli_cost_untrusted=cli_cost_untrusted,
    )
    return RoleUsage(
        invocations=len(group),
        turns=sum(usage.turns for usage in group),
        input_tokens=tokens.input_tokens,
        output_tokens=tokens.output_tokens,
        cache_read_tokens=tokens.cache_read_tokens,
        cache_create_tokens=tokens.cache_create_tokens,
        cost_usd=cost_usd,
        cost_source=cost_source,
    )


def sum_role_usage(records: Iterable[RoleUsage]) -> RoleUsage:
    """Every count and cost of *records* added up, labelled by :func:`summarize_cost_sources`."""
    rows = list(records)
    return RoleUsage(
        invocations=sum(row['invocations'] for row in rows),
        turns=sum(row['turns'] for row in rows),
        input_tokens=sum(row['input_tokens'] for row in rows),
        output_tokens=sum(row['output_tokens'] for row in rows),
        cache_read_tokens=sum(row['cache_read_tokens'] for row in rows),
        cache_create_tokens=sum(row['cache_create_tokens'] for row in rows),
        cost_usd=sum((row['cost_usd'] for row in rows), 0.0),
        cost_source=summarize_cost_sources(row['cost_source'] for row in rows),
    )


def candidate_usage(by_role: Mapping[str, RoleUsage], role: RoleUnderTest) -> RoleUsage:
    """The summed usage of the workflow roles whose spend is *role*'s candidate's."""
    candidate_roles = CANDIDATE_WORKFLOW_ROLES[role]
    return sum_role_usage(usage for name, usage in by_role.items() if name in candidate_roles)
