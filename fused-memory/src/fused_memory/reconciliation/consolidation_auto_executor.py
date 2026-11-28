"""The auto-consolidation executor post-step (``plans/consolidation-adjudicator-prd.md`` K4).

:func:`run_auto_consolidation` runs once per full recon Stage-1 cycle, after the
LLM turn has emitted its ``propose_consolidation`` rows. It publishes the
adjudicator's identity, takes the calibration one step and resolves K4's
switches (``consolidation_auto_switches.py``), then ranks the rows under the
shared flood policy (``consolidation_flood_control.py``) and takes each
selected cluster through three tiers. Code reads the facts, repairs what is
decidable and refuses or retries what code can rule on
(``consolidation_auto_code_ruling.py``); the adjudicator judges every proposal
that would write, reused from the memo when its context is unchanged
(``consolidation_auto_adjudication.py``, ``consolidation_auto_memo.py``); and a
human is reached only through a ``blocking`` queue record. The verdict is
applied under the pure predicate (``consolidation_auto.py``) and recorded on
the proposal row (``consolidation_proposal.py``), and an execution the closure
check rejects is reverted. It files no task. Every stat it reports has one
home, :func:`auto_consolidation_initial_stats`.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fused_memory.config.schema import FusedMemoryConfig
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator import (
    Adjudication,
    AdjudicationFailure,
    AdjudicationRequest,
    ClaimCheck,
    Decision,
    Verdict,
    adjudicate,
    keep_rule_holds,
)
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    CalibrationRecord,
    CalibrationResult,
    mark_stale_if_drifted,
    run_calibration,
)
from fused_memory.reconciliation.consolidation_auto import (
    REASON_CODE_CLASSES,
    UNREADABLE,
    AutoOutcome,
    AutoProposal,
    AutoReasonCode,
    AutoVerdict,
    FlowReasonCode,
    ReasonCodeClass,
    build_auto_canonical,
    evaluate_auto_predicate,
    is_incumbent,
)
from fused_memory.reconciliation.consolidation_auto_adjudication import (
    AdjudicatorWiring,
    ReadFailed,
    Waiver,
    adjudication_record,
    build_request,
    derive_waivers,
    request_context_key,
    verdict_from_record,
)
from fused_memory.reconciliation.consolidation_auto_attempts import count_attempt, read_attempts
from fused_memory.reconciliation.consolidation_auto_code_ruling import (
    CodeRuling,
    RulingKind,
    rule_by_code,
)
from fused_memory.reconciliation.consolidation_auto_memo import (
    MemoEntry,
    MemoIndex,
    load_memo_index,
)
from fused_memory.reconciliation.consolidation_auto_switches import (
    OUTAGE_CYCLES,
    AutoMode,
    Switches,
    UnavailableReason,
    adjudicator_unreachable,
    read_previous_stage1_stats,
    resolve_switches,
    tried_without_verdict,
)
from fused_memory.reconciliation.consolidation_flood_control import (
    FloodCandidate,
    rank_and_cap,
)
from fused_memory.reconciliation.consolidation_gate import (
    GATE_METADATA_KEY,
    ClosureVerdict,
    build_consolidation_gate_task,
    closure_exists_probe,
    declared_gate_topic,
    evaluate_closure,
    resolve_unstamped_live_ids,
)
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    AdjudicationRecord,
    ConsolidationProposal,
    ProposalOutcome,
    ProposalRef,
    ProposalState,
    from_ledger_record,
    members_key,
    newest_per_topic,
    outcome_from_record,
    record_outcome,
    refusal_streak,
    row_expired,
)
from fused_memory.reconciliation.curator_gate_resolution_sweep import (
    extract_open_gate_task_ids,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord
from fused_memory.server.consolidation import (
    ProposalLimits,
    claim_problems,
    proposal_shape_codes,
)
from fused_memory.server.mem0_update_authz import resolve_mem0_update_authorization
from fused_memory.services.consolidation_ops import (
    RetainArmApplied,
    RetainArmRefused,
    apply_retain_arm,
    read_topic_closure,
)

if TYPE_CHECKING:
    from fused_memory.config.schema import ConsolidationAutoConfig

logger = logging.getLogger(__name__)

#: Page size of the one canonical-slug scroll per cycle. A full page means the
#: slug list may be partial, so the cycle fails closed rather than let
#: ``slug_near_collision`` miss a twin topic.
CANONICAL_SLUG_LIMIT = 1000

_EXECUTOR_AGENT_ID = f'recon-stage-{StageId.memory_consolidator.value}'
_SOURCE = 'auto_consolidation'
_RUN_STAMP_KEY = 'x_auto_consolidated_run'
_CANONICAL_STAMP_KEY = 'x_auto_consolidated'
_SYSTEM_RECORD_KIND = 'auto_consolidation'
_SYSTEM_RECORD_FACTS_KEY = 'x_auto_consolidation'

REFUSED_CATEGORY = 'recon_auto_consolidation_refused'
BACKLOG_CATEGORY = 'recon_auto_consolidation_backlog'
_ESCALATION_KEY = 'auto-consolidation'
_ESCALATION_ROLE = 'reconciliation-stage1'
_REVERT_SOURCE = 'auto_consolidation_revert'

#: Some of :class:`ProposalOutcome`'s fields by name: what one step knows about a row.
_Fields = Mapping[str, Any]


class ExecutorFinding(StrEnum):
    """What a non-routine record the executor files under :data:`REFUSED_CATEGORY` found."""

    STORE_INCONSISTENT = 'store_inconsistent'
    ADJUDICATOR_UNREACHABLE = 'adjudicator_unreachable'
    CLOSURE_FAILED_REVERTED = 'closure_failed_reverted'
    CLOSURE_FAILED_REVERT_FAILED = 'closure_failed_revert_failed'
    REFUSAL_STREAK = 'refusal_streak'


class RefusalCode(StrEnum):
    """Benign refusals only the executor can name (the validator names the rest)."""

    PROPOSAL_UNDECODABLE = 'proposal_undecodable'
    CATEGORY_NOT_CONSOLIDATABLE = 'category_not_consolidatable'
    EXECUTION_REFUSED = 'execution_refused'


def auto_consolidation_initial_stats() -> dict[str, Any]:
    """Every stat the executor reports, at its initial value."""
    return {
        'auto_consolidations': 0,
        'auto_consolidations_tag_only': 0,
        'auto_consolidations_dry_run': 0,
        'auto_consolidations_noop': 0,
        'auto_consolidations_skipped_project': 0,
        'auto_consolidation_skipped_unavailable': None,
        'auto_consolidation_refusals': {},
        'auto_consolidation_applied_cap': 0,
        'auto_consolidation_unexecuted': 0,
        'auto_consolidation_backlog_tripped': False,
        'auto_consolidation_proposals_listed': 0,
        'auto_consolidation_proposals_expired': 0,
        'auto_consolidation_proposals_superseded': 0,
        'auto_consolidation_closure_failures': 0,
        'auto_consolidation_unrecorded': 0,
        'auto_consolidation_pointers': [],
        'auto_consolidation_adjudicator_identity': None,
        'auto_consolidation_mode': None,
        'auto_consolidation_calibration': None,
        'auto_consolidation_adjudications': 0,
        'auto_consolidation_memo_hits': 0,
        'auto_consolidation_adjudicator_failures': 0,
        'auto_consolidation_dropped': 0,
        'auto_consolidation_unresolved': 0,
        'auto_consolidation_repairs': {},
        'auto_consolidation_reverted': 0,
        'auto_consolidation_adjudication_cost_usd': 0.0,
    }


@dataclass
class _Cycle:
    """One cycle's inputs, plus the budgets and stats its walk consumes."""

    memory_service: Any
    escalation_queue: Any
    ledger: Any
    project_id: str
    run_id: str
    config: ConsolidationAutoConfig
    now: datetime
    stats: dict[str, Any]
    wiring: AdjudicatorWiring
    mode: AutoMode
    #: The identity's calibration row as this cycle's step left it.
    calibration: CalibrationRecord | None
    open_gates: dict[str, str] = field(default_factory=dict)
    canonical_slugs: tuple[str, ...] = ()
    memo: MemoIndex = field(default_factory=MemoIndex.empty)
    executions: int = 0

    def outcome(self, state: ProposalState, *layers: _Fields) -> ProposalOutcome:
        """An outcome acted on this cycle with *layers*' fields, merged: a later layer's value wins.

        Steps hand their facts over as layers, never as keyword splats, so two
        steps naming one field cannot raise; the caller's order is the precedence.
        """
        merged: dict[str, Any] = {}
        for layer in layers:
            merged.update(layer)
        merged.update(state=state, acted_run_id=self.run_id, acted_at=self.now.isoformat())
        return ProposalOutcome(**merged)

    @property
    def retention(self) -> timedelta:
        """How long a row left unwritten is kept past its ``acted_at`` (K6)."""
        return timedelta(days=self.config.outcome_retention_days)

    async def record(self, row: ReconLedgerRecord, outcome: ProposalOutcome) -> bool:
        """Move *row* to *outcome*, retained :attr:`retention` when it wrote nothing."""
        return await record_outcome(self.ledger, row, outcome, retention=self.retention)


@dataclass(frozen=True)
class ClusterFacts:
    """One cluster's deterministic read: each member's record and the topic's canonical count.

    A member maps to its record, ``None`` for a genuine miss, or
    :data:`UNREADABLE` when the read did not answer; ``canonical_count`` is
    ``None`` when the count did not answer.
    """

    members: dict[str, Any]
    canonical_count: int | None


async def run_auto_consolidation(
    memory_service: Any,
    taskmaster: Any,
    escalation_queue: Any,
    *,
    project_id: str,
    project_root: str,
    run_id: str,
    config: ConsolidationAutoConfig,
    active_tasks: list[dict[str, Any]] | None,
    report: StageReport,
    now: datetime | None = None,
    adjudicator: AdjudicatorWiring | None = None,
) -> None:
    """Run one cycle's auto-consolidation; the full stat set lands in ``report.stats``.

    *adjudicator* is what the cycle adjudicates and calibrates through; None
    builds the production one from ``memory_service.config``. Its identity is
    published on every cycle, staged or not. *taskmaster* and *project_root*
    are read by nothing: the executor files no task, and the Stage 1 call site
    still passes them.

    Fails closed: a project outside ``config.enabled_projects`` is skipped; a
    missing ledger or adjudicator, a calibration that does not allow
    adjudication (K4's switches), or a missing task tree or canonical-slug list
    skips the cycle naming what is missing. With ``config.enabled`` false every
    would-be write is recorded as ``dry_run`` instead.
    """
    stats = auto_consolidation_initial_stats()
    try:
        await _run(
            memory_service,
            escalation_queue,
            project_id=project_id,
            run_id=run_id,
            config=config,
            active_tasks=active_tasks,
            adjudicator=adjudicator,
            stats=stats,
            now=now or datetime.now(UTC),
        )
    finally:
        report.stats.update(stats)


async def _run(
    memory_service: Any,
    escalation_queue: Any,
    *,
    project_id: str,
    run_id: str,
    config: ConsolidationAutoConfig,
    active_tasks: list[dict[str, Any]] | None,
    adjudicator: AdjudicatorWiring | None,
    stats: dict[str, Any],
    now: datetime,
) -> None:
    wiring = adjudicator if adjudicator is not None else wiring_from_config(memory_service)
    stats['auto_consolidation_adjudicator_identity'] = None if wiring is None else wiring.identity
    if project_id not in config.enabled_projects:
        stats['auto_consolidations_skipped_project'] = 1
        _publish_switches(stats, resolve_switches(staged=False, enabled=config.enabled, calibration=None))
        return
    ledger = getattr(memory_service, 'recon_ledger', None)
    if ledger is None:
        _publish_switches(stats, Switches.unavailable(UnavailableReason.ledger))
        return
    if wiring is None:
        _publish_switches(stats, Switches.unavailable(UnavailableReason.adjudicator_settings))
        return
    calibration = await _calibrate(ledger, wiring, config=config, now=now)
    switches = resolve_switches(staged=True, enabled=config.enabled, calibration=calibration)
    cycle = _Cycle(
        memory_service=memory_service,
        escalation_queue=escalation_queue,
        ledger=ledger,
        project_id=project_id,
        run_id=run_id,
        config=config,
        now=now,
        stats=stats,
        wiring=wiring,
        mode=switches.mode,
        calibration=calibration.record,
    )
    _record_calibration(cycle, calibration)
    _publish_switches(stats, switches)
    if not switches.adjudicates:
        return
    if active_tasks is None:
        _skip(stats, UnavailableReason.task_tree)
        return
    slugs = await read_canonical_slugs(memory_service, project_id)
    if slugs is None:
        _skip(stats, UnavailableReason.canonical_slugs)
        return
    await _walk(
        dataclasses.replace(
            cycle,
            open_gates=_open_gate_topics(active_tasks),
            canonical_slugs=slugs,
            memo=await load_memo_index(ledger, project_id, now=now, memo_days=config.memo_days),
        ),
    )


def wiring_from_config(memory_service: Any) -> AdjudicatorWiring | None:
    """The production adjudicator over ``memory_service.config``; None when it cannot be built."""
    config = getattr(memory_service, 'config', None)
    if not isinstance(config, FusedMemoryConfig):
        logger.warning(
            'auto_consolidation: the memory service config is a %s, not a FusedMemoryConfig; '
            'no adjudicator',
            type(config).__name__,
        )
        return None
    try:
        return AdjudicatorWiring.from_config(config)
    except Exception:
        logger.exception('auto_consolidation: building the adjudicator from the config failed')
        return None


def _skip(stats: dict[str, Any], reason: UnavailableReason) -> None:
    stats['auto_consolidation_skipped_unavailable'] = reason.value


def _publish_switches(stats: dict[str, Any], switches: Switches) -> None:
    stats['auto_consolidation_mode'] = switches.mode.value
    if switches.skip is not None:
        _skip(stats, switches.skip)


async def _calibrate(
    ledger: Any, wiring: AdjudicatorWiring, *, config: ConsolidationAutoConfig, now: datetime,
) -> CalibrationResult:
    """K5's step for this cycle, awaited inline; a run it starts is scored before it returns."""
    return await run_calibration(
        ledger=ledger,
        settings=wiring.settings,
        model_call=wiring.model_call,
        claim_check=_claim_check(config),
        now=now,
        eval_set_path=wiring.eval_set_path,
        wall_time_limit_s=wiring.calibration_wall_time_s,
        retry_delay_s=wiring.calibration_retry_delay_s,
    )


def _claim_check(config: ConsolidationAutoConfig) -> ClaimCheck:
    return functools.partial(claim_problems, limits=ProposalLimits.from_config(config))


def _record_calibration(cycle: _Cycle, calibration: CalibrationResult) -> None:
    """The state of a run that ended this cycle, and the one filing of what it found."""
    if calibration.ran and calibration.state is not None:
        cycle.stats['auto_consolidation_calibration'] = calibration.state.value
    if calibration.finding is None:
        return
    identity = cycle.wiring.identity
    state = 'none' if calibration.state is None else calibration.state.value
    _escalate(
        cycle,
        category=REFUSED_CATEGORY,
        severity='blocking',
        finding=calibration.finding.value,
        affected=[identity],
        summary=(
            f'{calibration.finding.value}: adjudicator {identity[:12]} '
            f'({cycle.wiring.settings.model}), calibration {state}'
        ),
        detail='\n'.join([
            f'project_id: {cycle.project_id}',
            f'executor_run_id: {cycle.run_id}',
            f'adjudicator_identity: {identity}',
            f'calibration_state: {state}',
            f'failed_bounds: {", ".join(calibration.failed_bounds) or "none"}',
            *([f'detail: {calibration.detail}'] if calibration.detail else []),
        ]),
    )


async def _walk(cycle: _Cycle) -> None:
    """Rank this cycle's proposals and rule on each selected one."""
    config, stats = cycle.config, cycle.stats
    proposals = await _live_proposals(cycle)
    plan = rank_and_cap(
        [
            FloodCandidate(
                key=topic,
                size=len(proposal.member_ids),
                category=proposal.category,
                canonical_absent=topic not in cycle.canonical_slugs,
            )
            for topic, (_, proposal) in proposals.items()
        ],
        cap=config.max_adjudications_per_cycle,
        config=config,
    )
    stats['auto_consolidation_applied_cap'] = plan.cap
    if plan.backlog_tripped:
        stats['auto_consolidation_backlog_tripped'] = True
        stats['auto_consolidation_unexecuted'] = len(plan.deferred) + len(plan.excluded)
        _escalate(
            cycle,
            category=BACKLOG_CATEGORY,
            severity='info',
            finding='',
            affected=[cycle.project_id],
            summary=(
                f'{cycle.project_id}: {len(proposals)} consolidation proposals exceed the '
                f'backlog threshold {plan.backlog_threshold}; nothing was executed or filed'
            ),
            detail=f'project_id: {cycle.project_id}\nexecutor_run_id: {cycle.run_id}',
        )
        return
    stats['auto_consolidation_unexecuted'] += len(plan.deferred)
    for candidate in plan.excluded:
        record, _ = proposals[candidate.key]
        await _refuse(
            cycle,
            record,
            (RefusalCode.CATEGORY_NOT_CONSOLIDATABLE,),
            detail=f'category {candidate.category!r} carries no flood weight',
        )
    for candidate in plan.selected:
        record, proposal = proposals[candidate.key]
        try:
            shape_codes = _shape_codes(proposal, cycle.config)
            if shape_codes:
                await _refuse(cycle, record, shape_codes, detail='re-validated aged row')
                continue
            await _evaluate(cycle, record, proposal)
        except Exception:
            logger.exception(
                'auto_consolidation: proposal for topic %r failed; row left as it was',
                proposal.topic,
                extra={'project_id': cycle.project_id, 'run_id': cycle.run_id, 'topic': proposal.topic},
            )
    await _report_outage(cycle)


async def _report_outage(cycle: _Cycle) -> None:
    """K4 "Outage": one ``blocking`` record once :data:`OUTAGE_CYCLES` Stage 1 cycles got no verdict.

    Read only when this cycle tried and got none. This cycle's own summary is
    written after the executor returns, so its stats are appended to the
    persisted ones rather than read back.
    """
    if not tried_without_verdict(cycle.stats):
        return
    try:
        previous = await read_previous_stage1_stats(
            cycle.ledger, cycle.project_id, OUTAGE_CYCLES - 1,
        )
    except Exception:
        logger.warning(
            'auto_consolidation: the previous Stage 1 summaries could not be read',
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        return
    if not adjudicator_unreachable([*previous, cycle.stats]):
        return
    identity = cycle.wiring.identity
    finding = ExecutorFinding.ADJUDICATOR_UNREACHABLE
    _escalate(
        cycle,
        category=REFUSED_CATEGORY,
        severity='blocking',
        finding=finding,
        affected=[cycle.project_id],
        summary=(
            f'{cycle.project_id}: {finding}: adjudicator {identity[:12]} '
            f'({cycle.wiring.settings.model}) gave no verdict in {OUTAGE_CYCLES} Stage 1 cycles'
        ),
        detail='\n'.join([
            f'project_id: {cycle.project_id}',
            f'executor_run_id: {cycle.run_id}',
            f'adjudicator_identity: {identity}',
            f'adjudicator_failures_this_cycle: {cycle.stats["auto_consolidation_adjudicator_failures"]}',
        ]),
    )


async def read_canonical_slugs(memory_service: Any, project_id: str) -> tuple[str, ...] | None:
    """Every canonical's topic slug, or ``None`` when the list may be partial."""
    try:
        rows = await memory_service.get_memories_by_metadata(
            project_id=project_id, filters={'canonical': True}, limit=CANONICAL_SLUG_LIMIT,
        )
    except Exception:
        logger.warning(
            'auto_consolidation: the canonical-slug scroll failed; skipping the cycle',
            exc_info=True,
            extra={'project_id': project_id},
        )
        return None
    if not isinstance(rows, list) or len(rows) >= CANONICAL_SLUG_LIMIT:
        return None
    slugs = {_metadata(row).get('topic') for row in rows}
    return tuple(sorted(s for s in slugs if isinstance(s, str)))


def _open_gate_topics(active_tasks: list[dict[str, Any]]) -> dict[str, str]:
    """``{topic: gate task id}`` for every open consolidation gate."""
    gate_ids = set(extract_open_gate_task_ids(active_tasks))
    topics: dict[str, str] = {}
    for task in active_tasks:
        if not isinstance(task, dict) or str(task.get('id')) not in gate_ids:
            continue
        topic = declared_gate_topic(task.get('metadata'))
        if topic is not None:
            topics.setdefault(topic, str(task['id']))
    return topics


async def _live_proposals(
    cycle: _Cycle,
) -> dict[str, tuple[ReconLedgerRecord, ConsolidationProposal]]:
    """The newest unexpired decodable proposal per topic, keyed by topic.

    Expired rows are counted and left for ``ReconLedgerStore.gc``; older rows
    of a topic are moved to ``superseded``.
    """
    rows = await cycle.ledger.list_by_kind(
        cycle.project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, ProposalState.PROPOSED.value,
    )
    cycle.stats['auto_consolidation_proposals_listed'] = len(rows)
    live = [row for row in rows if not row_expired(row, cycle.now)]
    cycle.stats['auto_consolidation_proposals_expired'] = len(rows) - len(live)
    keep, superseded = newest_per_topic(live)
    for row in superseded:
        if await cycle.record(row, cycle.outcome(ProposalState.SUPERSEDED)):
            cycle.stats['auto_consolidation_proposals_superseded'] += 1
    decoded: dict[str, tuple[ReconLedgerRecord, ConsolidationProposal]] = {}
    for row in keep:
        try:
            decoded[row.flag_type] = (row, from_ledger_record(row))
        except ValueError as exc:
            await _refuse(cycle, row, (RefusalCode.PROPOSAL_UNDECODABLE,), detail=str(exc))
    return decoded


def _shape_codes(
    proposal: ConsolidationProposal, config: ConsolidationAutoConfig,
) -> tuple[str, ...]:
    """The validator's codes for an aged row, re-checked under today's limits."""
    return tuple(
        code.value
        for code in proposal_shape_codes(
            topic=proposal.topic,
            member_ids=list(proposal.member_ids),
            run_id=proposal.run_id,
            claim=proposal.claim,
            category=proposal.category,
            rationale=proposal.rationale,
            seeded_from=proposal.seeded_from,
            limits=ProposalLimits.from_config(config),
        )
    )


@dataclass(frozen=True)
class _Judged:
    """One proposal as code ruled on it (K4 step 1)."""

    record: ReconLedgerRecord
    proposal: ConsolidationProposal
    facts: ClusterFacts
    members_key: str
    ruling: CodeRuling

    def fields(self) -> _Fields:
        """What every outcome of a ruled proposal records."""
        return {'members_key': self.members_key, 'repaired': self.ruling.repaired}


@dataclass(frozen=True)
class _Decided:
    """The adjudicator's verdict on one proposal: from this cycle's call, or reused from a memo."""

    verdict: Verdict
    adjudication: AdjudicationRecord
    adjudication_reused_from: ProposalRef | None = None

    def fields(self) -> _Fields:
        return {
            'adjudication': self.adjudication,
            'adjudication_reused_from': self.adjudication_reused_from,
        }


@dataclass(frozen=True)
class _Proceed:
    """A ``proceed`` whose kept list held the keep rule (K4 step 5)."""

    decided: _Decided
    waivers: tuple[Waiver, ...]

    @property
    def kept_ids(self) -> tuple[str, ...]:
        return self.decided.verdict.keep_member_ids

    @property
    def claim(self) -> str | None:
        return self.decided.verdict.claim

    def fields(self) -> _Fields:
        return {**self.decided.fields(), 'kept_ids': self.kept_ids}


@dataclass(frozen=True)
class _Approved:
    """What K4 step 7 executes: the re-read over the kept members and its passing verdict."""

    proceed: _Proceed
    facts: ClusterFacts
    verdict: AutoVerdict
    #: The claim a mint leads with; None on a tag-only, which never rewrites the incumbent.
    claim: str | None
    category: str

    def fields(self) -> _Fields:
        return {
            **self.proceed.fields(),
            **_verdict_fields(self.verdict),
            'effective_claim': self.claim,
            'effective_category': self.category,
        }


async def _evaluate(
    cycle: _Cycle, record: ReconLedgerRecord, proposal: ConsolidationProposal,
) -> None:
    """K4 step 1, then the step its ruling names."""
    judged = await _judge(cycle, record, proposal)
    if judged.ruling.store_inconsistent:
        # A code saying the store is wrong is believed only on a second read (A9).
        judged = await _judge(cycle, record, proposal)
    ruling = judged.ruling
    _count_repairs(cycle, ruling)
    if ruling.kind is RulingKind.NOOP:
        await _record_noop(cycle, judged, ruling.verdict)
    elif ruling.kind is RulingKind.RETRY:
        await _retry(cycle, judged, FlowReasonCode.unreadable)
    elif ruling.kind is RulingKind.REFUSE:
        await _refuse(
            cycle,
            record,
            ruling.codes,
            detail=_ruling_detail(ruling),
            judged=judged,
            store_inconsistent=ruling.store_inconsistent,
        )
    elif (reverted := cycle.memo.revert(judged.members_key)) is not None:
        await _record_memo_refusal(
            cycle, record, (FlowReasonCode.closure_failed_previously,), reverted, judged.fields(),
        )
    else:
        await _adjudicate(cycle, judged)


async def _judge(
    cycle: _Cycle, record: ReconLedgerRecord, proposal: ConsolidationProposal,
) -> _Judged:
    """Read the cluster's facts and rule on them by code."""
    facts = await read_cluster_facts(
        cycle.memory_service,
        project_id=cycle.project_id,
        topic=proposal.topic,
        member_ids=proposal.member_ids,
    )
    settings = cycle.wiring.settings
    ruling = rule_by_code(
        AutoProposal(
            topic=proposal.topic,
            member_ids=proposal.member_ids,
            category=proposal.category,
        ),
        members=facts.members,
        canonical_count=facts.canonical_count,
        open_gate_id=cycle.open_gates.get(proposal.topic),
        existing_canonical_slugs=cycle.canonical_slugs,
        config=cycle.config,
        member_min=settings.member_min,
        member_max=settings.member_max,
    )
    return _Judged(record, proposal, facts, members_key(proposal.member_ids, facts.members), ruling)


def _ruling_detail(ruling: CodeRuling) -> str:
    codes = set(ruling.codes)
    details = [r.detail for r in ruling.verdict.reasons if r.code in codes and r.detail]
    return '; '.join(details) or 'refused by code'


def _count_repairs(cycle: _Cycle, ruling: CodeRuling) -> None:
    repairs = cycle.stats['auto_consolidation_repairs']
    for code in ruling.repaired:
        repairs[code] = repairs.get(code, 0) + 1


async def read_cluster_facts(
    memory_service: Any,
    *,
    project_id: str,
    topic: str,
    member_ids: Sequence[str],
) -> ClusterFacts:
    """Re-read every member by id, and count the topic's canonicals."""
    members: dict[str, Any] = {}
    for member_id in member_ids:
        try:
            members[member_id] = await memory_service.get_memory_by_id(
                project_id=project_id, memory_id=member_id,
            )
        except Exception:
            members[member_id] = UNREADABLE
    try:
        canonical_count = await memory_service.count_memories_by_metadata(
            project_id=project_id,
            filters={'topic': topic, 'canonical': True},
        )
    except Exception:
        canonical_count = None
    return ClusterFacts(members=members, canonical_count=canonical_count)


def _verdict_fields(verdict: AutoVerdict) -> _Fields:
    return {
        'verdict': verdict.outcome,
        'reason_codes': tuple(reason.code.value for reason in verdict.reasons),
        'predicate_version': verdict.predicate_version,
        'stripped_ids': verdict.stripped_ids,
    }


async def _record_noop(
    cycle: _Cycle, judged: _Judged, verdict: AutoVerdict, *layers: _Fields,
) -> None:
    gate_ids = [
        reason.ids[0]
        for reason in verdict.reasons
        if reason.code is AutoReasonCode.already_gated and reason.ids
    ]
    state = ProposalState.ADDRESSED if cycle.mode is AutoMode.live else ProposalState.DRY_RUN
    moved = await cycle.record(
        judged.record,
        cycle.outcome(
            state,
            {'gate_task_id': gate_ids[0] if gate_ids else None},
            _verdict_fields(verdict),
            judged.fields(),
            *layers,
        ),
    )
    if moved:
        cycle.stats['auto_consolidations_noop'] += 1
        if state is ProposalState.DRY_RUN:
            cycle.stats['auto_consolidations_dry_run'] += 1


async def _record_unwritten(
    cycle: _Cycle, judged: _Judged, state: ProposalState, stat: str, *layers: _Fields,
) -> None:
    """Record an outcome that wrote nothing, and count it under *stat* once the row moved."""
    if await cycle.record(judged.record, cycle.outcome(state, judged.fields(), *layers)):
        cycle.stats[stat] += 1


async def _record_memo_refusal(
    cycle: _Cycle,
    record: ReconLedgerRecord,
    codes: Sequence[str],
    original: MemoEntry,
    *layers: _Fields,
) -> None:
    """A refusal the memo already holds for these members: recorded and counted, filed nowhere."""
    names = tuple(str(c) for c in codes)
    moved = await cycle.record(
        record,
        cycle.outcome(
            ProposalState.REFUSED, *layers, {'reason_codes': names, 'reused_from': original.ref},
        ),
    )
    if moved:
        cycle.stats['auto_consolidation_memo_hits'] += 1
        _count_refusals(cycle, names)


async def _adjudicate(cycle: _Cycle, judged: _Judged) -> None:
    """K4 steps 2 and 3: no call for a write this cycle cannot make; a memo; else one call."""
    if cycle.mode is AutoMode.live and cycle.executions >= cycle.config.max_auto_per_cycle:
        cycle.stats['auto_consolidation_unexecuted'] += 1
        return
    proposal = judged.proposal
    request = await build_request(
        cycle.memory_service,
        cycle.project_id,
        topic=proposal.topic,
        claim=proposal.claim,
        ruling=judged.ruling,
        members=judged.facts.members,
        canonical_count=judged.facts.canonical_count,
    )
    if isinstance(request, ReadFailed):
        logger.warning(
            'auto_consolidation: the %s read for topic %r failed (%s)',
            request.kind.value,
            request.topic,
            request.detail,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        await _retry(cycle, judged, FlowReasonCode.unreadable)
        return
    context_key = request_context_key(cycle.wiring.identity, judged.members_key, request)
    reused = _memo_decision(cycle, context_key)
    if reused is not None:
        cycle.stats['auto_consolidation_memo_hits'] += 1
        await _apply_verdict(cycle, judged, reused)
        return
    attempts = await read_attempts(cycle.ledger, cycle.project_id, judged.members_key, now=cycle.now)
    if attempts is not None and attempts.exhausted:
        await _record_exhausted(cycle, judged, attempts.code)
        return
    decided = await _call(cycle, judged, request, context_key)
    if decided is None:
        await _retry(cycle, judged, FlowReasonCode.adjudicator_failed)
        return
    await _apply_verdict(cycle, judged, decided)


def _memo_decision(cycle: _Cycle, context_key: str) -> _Decided | None:
    """The memo's verdict for *context_key*, reused; None when it holds none that still parses."""
    entry = cycle.memo.adjudication(context_key)
    if entry is None or entry.outcome.adjudication is None:
        return None
    verdict = verdict_from_record(entry.outcome.adjudication, entry.outcome.kept_ids)
    if verdict is None:
        logger.warning(
            'auto_consolidation: the memo adjudication on %s/%s for context key %s no longer '
            'parses; adjudicating afresh',
            entry.ref.topic,
            entry.ref.run_id,
            context_key,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        return None
    return _Decided(
        verdict=verdict, adjudication=entry.outcome.adjudication, adjudication_reused_from=entry.ref,
    )


async def _call(
    cycle: _Cycle, judged: _Judged, request: AdjudicationRequest, context_key: str,
) -> _Decided | None:
    """The one adjudicator call; None when it failed, whatever raised (flow decision 5)."""
    topic = judged.proposal.topic
    try:
        result = await adjudicate(
            request,
            settings=cycle.wiring.settings,
            model_call=cycle.wiring.model_call,
            claim_check=_claim_check(cycle.config),
        )
    except Exception:
        logger.exception(
            'auto_consolidation: the adjudicator call for topic %r raised',
            topic,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        cycle.stats['auto_consolidation_adjudicator_failures'] += 1
        return None
    _count_call(cycle, result)
    if result.meta is not None and cycle.calibration is not None:
        await mark_stale_if_drifted(
            cycle.ledger, cycle.calibration, result.meta.resolved_model, now=cycle.now,
        )
    if isinstance(result, AdjudicationFailure):
        logger.warning(
            'auto_consolidation: the adjudicator failed for topic %r (%s: %s)',
            topic,
            result.kind.value,
            result.detail,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        return None
    verdict = result.verdict
    return _Decided(
        verdict=verdict,
        adjudication=adjudication_record(
            request,
            verdict,
            result.meta,
            members=judged.facts.members,
            waivers=derive_waivers(judged.ruling.hazards, verdict),
            context_key=context_key,
            field_chars=cycle.wiring.settings.field_chars,
        ),
    )


def _count_call(cycle: _Cycle, result: Adjudication | AdjudicationFailure) -> None:
    stats = cycle.stats
    key = (
        'auto_consolidation_adjudications'
        if isinstance(result, Adjudication)
        else 'auto_consolidation_adjudicator_failures'
    )
    stats[key] += 1
    if result.meta is not None and result.meta.cost_usd is not None:
        stats['auto_consolidation_adjudication_cost_usd'] += result.meta.cost_usd


async def _retry(cycle: _Cycle, judged: _Judged, code: FlowReasonCode) -> None:
    """K4's bounded retry: count the attempt, and at the limit end the proposal unresolved."""
    attempts = await count_attempt(
        cycle.ledger, cycle.project_id, judged.members_key, code, now=cycle.now,
    )
    if attempts is not None and attempts.exhausted:
        await _record_exhausted(cycle, judged, attempts.code)


async def _record_exhausted(cycle: _Cycle, judged: _Judged, code: FlowReasonCode) -> None:
    await _record_unwritten(
        cycle, judged, ProposalState.UNRESOLVED, 'auto_consolidation_unresolved',
        {'reason_codes': (code.value,)},
    )


async def _apply_verdict(cycle: _Cycle, judged: _Judged, decided: _Decided) -> None:
    """K4 steps 4 and 5: a drop or unresolved ends the proposal; a proceed must hold the keep rule.

    Only a drop or unresolved IS the verdict, so only those copy a reused
    verdict's decision; everything code decides after a proceed is this row's own.
    """
    verdict = decided.verdict
    if verdict.decision is Decision.drop:
        await _record_unwritten(
            cycle, judged, ProposalState.DROPPED, 'auto_consolidation_dropped',
            decided.fields(), {'reused_from': decided.adjudication_reused_from},
        )
        return
    if verdict.decision is Decision.unresolved:
        await _record_unwritten(
            cycle, judged, ProposalState.UNRESOLVED, 'auto_consolidation_unresolved',
            decided.fields(), {'reused_from': decided.adjudication_reused_from},
        )
        return
    kept = verdict.keep_member_ids
    if not keep_rule_holds(len(kept), judged.ruling.proposed, member_min=cycle.wiring.settings.member_min):
        await _record_unwritten(
            cycle, judged, ProposalState.DROPPED, 'auto_consolidation_dropped',
            decided.fields(),
            {'reason_codes': (FlowReasonCode.too_few_kept.value,), 'kept_ids': kept},
        )
        return
    await _recheck(cycle, judged, _Proceed(decided, derive_waivers(judged.ruling.hazards, verdict)))


async def _recheck(cycle: _Cycle, judged: _Judged, proceed: _Proceed) -> None:
    """K4 step 6: re-read the kept members and rule over them again, with the derived waivers."""
    topic = judged.proposal.topic
    member_ids = tuple(
        member_id
        for member_id in judged.proposal.member_ids
        if member_id in proceed.kept_ids or is_incumbent(judged.facts.members.get(member_id), topic)
    )
    facts = await read_cluster_facts(
        cycle.memory_service, project_id=cycle.project_id, topic=topic, member_ids=member_ids,
    )
    category = judged.ruling.category
    verdict = evaluate_auto_predicate(
        AutoProposal(topic=topic, member_ids=member_ids, category=category),
        members=facts.members,
        canonical_count=facts.canonical_count,
        open_gate_id=cycle.open_gates.get(topic),
        existing_canonical_slugs=cycle.canonical_slugs,
        config=cycle.config,
        waived=frozenset(proceed.waivers),
    )
    if any(REASON_CODE_CLASSES[r.code] is ReasonCodeClass.RETRY for r in verdict.reasons):
        logger.warning(
            'auto_consolidation: the re-read for topic %r did not answer',
            topic,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        await _retry(cycle, judged, FlowReasonCode.unreadable)
        return
    if verdict.outcome is AutoOutcome.FAIL:
        await _refuse(
            cycle,
            judged.record,
            tuple(dict.fromkeys(r.code.value for r in verdict.reasons)),
            proceed.fields(),
            detail='the kept members, re-read after the adjudication',
            judged=judged,
        )
        return
    if verdict.outcome is AutoOutcome.NOOP:
        await _record_noop(cycle, judged, verdict, proceed.fields())
        return
    minted = verdict.outcome is AutoOutcome.PASS
    approved = _Approved(
        proceed=proceed,
        facts=facts,
        verdict=verdict,
        claim=(proceed.claim or judged.proposal.claim) if minted else None,
        category=category,
    )
    if cycle.mode is AutoMode.dry_run:
        await _record_unwritten(
            cycle, judged, ProposalState.DRY_RUN, 'auto_consolidations_dry_run', approved.fields(),
        )
        return
    await _execute(cycle, judged, approved)


async def _execute(cycle: _Cycle, judged: _Judged, approved: _Approved) -> None:
    """K4 step 7, over the kept members, the effective claim and the effective category."""
    cycle.executions += 1
    topic = judged.proposal.topic
    try:
        arm = await apply_auto_verdict(
            cycle.memory_service,
            project_id=cycle.project_id,
            run_id=cycle.run_id,
            now=cycle.now,
            topic=topic,
            claim=approved.claim,
            category=approved.category,
            verdict=approved.verdict,
            members=approved.facts.members,
            agent_id=_EXECUTOR_AGENT_ID,
            source=_SOURCE,
            adjudicator_identity=cycle.wiring.identity,
        )
    except Exception as exc:
        # The arm raises only from the canonical write, before any peer patch.
        logger.warning(
            'auto_consolidation: the retain arm raised for topic %r',
            topic,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        await _refuse(
            cycle, judged.record, (RefusalCode.EXECUTION_REFUSED,), approved.proceed.fields(),
            detail=type(exc).__name__, judged=judged,
        )
        return
    if isinstance(arm, RetainArmRefused):
        await _refuse(
            cycle,
            judged.record,
            (RefusalCode.EXECUTION_REFUSED,),
            approved.proceed.fields(),
            detail=str(arm.response.get('error_type')),
            judged=judged,
        )
        return
    await _record_execution(cycle, judged, approved, arm)


async def _record_execution(
    cycle: _Cycle, judged: _Judged, approved: _Approved, arm: RetainArmApplied,
) -> None:
    """Record writes that have landed, and revert them when the topic is not closed (K4 step 8).

    The ledger row is written first: it is the authoritative home and the
    reversal source, so the revert reads it and it must not depend on the
    pointer write. A run counts as a consolidation only once its row has moved
    over a closed topic; a reverted run leaves no pointer and no system record.
    """
    proposal, kept = judged.proposal, approved.proceed.kept_ids
    closure = await _closure(cycle, proposal.topic, kept)
    minted = approved.verdict.outcome is AutoOutcome.PASS
    outcome = cycle.outcome(
        ProposalState.ADDRESSED,
        approved.fields(),
        judged.fields(),
        {
            'canonical_id': arm.canonical_id,
            'canonical_minted': minted,
            'tagged_ids': tuple(arm.retained),
            'tag_failure_ids': tuple(str(f.get('id')) for f in arm.retain_failures),
            'closure_codes': tuple(str(r.get('code')) for r in closure.reasons),
        },
    )
    landed = await _record_landed(cycle, judged.record, outcome, topic=proposal.topic)
    if not closure.closed:
        cycle.stats['auto_consolidation_closure_failures'] += 1
        if await _revert_unclosed(cycle, judged.record, closure, landed=landed):
            return
    elif landed:
        cycle.stats['auto_consolidations' if minted else 'auto_consolidations_tag_only'] += 1
    cycle.stats['auto_consolidation_pointers'].append(
        {'topic': proposal.topic, 'canonical_id': arm.canonical_id, 'run_id': cycle.run_id},
    )
    try:
        await _write_system_record(cycle, proposal.topic, kept, arm)
    except Exception:
        logger.warning(
            'auto_consolidation: the system record for topic %r failed; the ledger row holds the facts',
            proposal.topic,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )


async def _revert_unclosed(
    cycle: _Cycle, record: ReconLedgerRecord, closure: ClosureVerdict, *, landed: bool,
) -> bool:
    """Undo an execution that left its topic unclosed; ``True`` once it is undone.

    One record is filed either way: ``info`` when the revert landed, else
    ``blocking`` naming what failed. An outcome that never reached the row is
    not reverted, since the row is what names the writes to undo.
    """
    failures = (
        await _revert_failures(cycle, record) if landed
        else ('the executed outcome was not recorded on the row',)
    )
    reverted = not failures
    if reverted:
        cycle.stats['auto_consolidation_reverted'] += 1
    finding = (
        ExecutorFinding.CLOSURE_FAILED_REVERTED if reverted
        else ExecutorFinding.CLOSURE_FAILED_REVERT_FAILED
    )
    codes = [str(r.get('code')) for r in closure.reasons]
    _escalate(
        cycle,
        category=REFUSED_CATEGORY,
        severity='info' if reverted else 'blocking',
        finding=finding,
        affected=[f'{cycle.project_id}:{record.flag_type}'],
        summary=f'{record.flag_type}: {finding} ({", ".join(codes)})',
        detail='\n'.join([
            f'project_id: {cycle.project_id}',
            f'ledger_key: {_ledger_key(record)}',
            f'executor_run_id: {cycle.run_id}',
            *(
                f'{r.get("code")}: {", ".join(str(i) for i in r.get("ids") or ())}'
                for r in closure.reasons
            ),
            f'closure: {closure.message}',
            *(f'revert_failure: {failure}' for failure in failures),
        ]),
    )
    return reverted


async def _revert_failures(cycle: _Cycle, record: ReconLedgerRecord) -> tuple[str, ...]:
    """Revert the execution recorded on *record*'s row; what failed, empty once it is undone."""
    try:
        row = await cycle.ledger.get_by_identity(
            project_id=record.project_id,
            record_kind=record.record_kind,
            task_id=record.task_id,
            flag_type=record.flag_type,
            run_id=record.run_id,
        )
        if row is None:
            return ('the executed row could not be re-read',)
        result = await revert_auto_consolidation(
            cycle.memory_service, row, agent_id=_EXECUTOR_AGENT_ID, retention=cycle.retention,
        )
    except Exception as exc:
        logger.warning(
            'auto_consolidation: reverting topic %r raised',
            record.flag_type,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        return (f'{type(exc).__name__}: {exc}',)
    if result.reverted:
        return ()
    return tuple(
        f'{f.get("id")}: {f.get("error_type")}: {f.get("error")}' for f in result.failures
    ) or ('the reverted outcome was not recorded on the row',)


async def _record_landed(
    cycle: _Cycle, record: ReconLedgerRecord, outcome: ProposalOutcome, *, topic: str,
) -> bool:
    """Record an executed outcome; ``False`` when the row could not be moved.

    The corpus writes have already landed, so a lost row is counted and logged
    with the facts a reversal needs; the pointer and system record remain.
    """
    try:
        moved = await cycle.record(record, outcome)
    except Exception:
        logger.warning(
            'auto_consolidation: recording the outcome for topic %r raised',
            topic,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        moved = False
    if not moved:
        cycle.stats['auto_consolidation_unrecorded'] += 1
        logger.warning(
            'auto_consolidation: the %s outcome for topic %r was not recorded; '
            'canonical %s, tagged %s',
            outcome.state.value,
            topic,
            outcome.canonical_id,
            list(outcome.tagged_ids),
            extra={
                'project_id': cycle.project_id,
                'run_id': cycle.run_id,
                'topic': topic,
                'canonical_id': outcome.canonical_id,
                'tagged_ids': list(outcome.tagged_ids),
            },
        )
    return moved


async def _refuse(
    cycle: _Cycle,
    record: ReconLedgerRecord,
    codes: Sequence[str],
    *layers: _Fields,
    detail: str,
    judged: _Judged | None = None,
    store_inconsistent: bool = False,
) -> None:
    """Record a refusal on the row, count each code, and escalate it.

    *layers* are the outcome's facts beyond the ruling (the adjudication). A
    refusal of the *judged* members for codes the memo already holds is a copy
    of that original: recorded with ``reused_from``, filed nowhere (K4
    "Memo"); any other refusal is an original, even one made after a reused
    verdict. A row refused before it was ruled on (a shape, undecodable or
    flood-excluded row) is always an original.

    The topic's refusal streak is read from its own rows BEFORE this refusal is
    recorded. Routine refusals are ``info`` and fold per (project, topic); at
    the threshold the record is ``blocking`` under its own fingerprint, so it
    never folds into the pending info parent. A *store_inconsistent* refusal
    files one ``blocking`` record of that finding instead.
    """
    names = tuple(str(c) for c in codes)
    if judged is not None:
        layers = (judged.fields(), *layers)
    original = None if judged is None else cycle.memo.refusal(judged.members_key, names)
    if original is not None:
        await _record_memo_refusal(cycle, record, names, original, *layers)
        return
    prior_streak = refusal_streak(
        await cycle.ledger.list_by_flag_type(
            cycle.project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, record.flag_type,
        ),
    )
    moved = await cycle.record(
        record,
        cycle.outcome(ProposalState.REFUSED, *layers, {'reason_codes': names}),
    )
    if not moved:
        return
    _count_refusals(cycle, names)
    severity, finding = _refusal_filing(
        store_inconsistent=store_inconsistent,
        streak_escaped=prior_streak >= cycle.config.refusal_streak_threshold,
    )
    headline = f'{record.flag_type}: {", ".join(names)}'
    _escalate(
        cycle,
        category=REFUSED_CATEGORY,
        severity=severity,
        finding=finding,
        affected=[f'{cycle.project_id}:{record.flag_type}'],
        summary=f'{headline} ({finding})' if finding else headline,
        detail='\n'.join([
            f'project_id: {cycle.project_id}',
            f'ledger_key: {_ledger_key(record)}',
            f'proposal_run_id: {record.run_id}',
            f'executor_run_id: {cycle.run_id}',
            f'codes: {", ".join(names)}',
            f'prior_refusal_streak: {prior_streak}',
            f'detail: {detail}',
        ]),
    )


def _refusal_filing(*, store_inconsistent: bool, streak_escaped: bool) -> tuple[str, str]:
    """The severity and finding of a refusal's one record; a routine one has no finding."""
    if store_inconsistent:
        return 'blocking', ExecutorFinding.STORE_INCONSISTENT
    if streak_escaped:
        return 'blocking', ExecutorFinding.REFUSAL_STREAK
    return 'info', ''


def _count_refusals(cycle: _Cycle, names: Sequence[str]) -> None:
    refusals = cycle.stats['auto_consolidation_refusals']
    for name in names:
        refusals[name] = refusals.get(name, 0) + 1


def _ledger_key(record: ReconLedgerRecord) -> str:
    return f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{record.flag_type}/{record.run_id}'


def _escalate(
    cycle: _Cycle,
    *,
    category: str,
    severity: str,
    finding: str,
    affected: list[str],
    summary: str,
    detail: str,
) -> None:
    """File one level-1 record on the recon queue. Never raises.

    Records fold on ``(category, finding, affected)``.
    """
    if cycle.escalation_queue is None:
        return
    try:
        from escalation.dedupe import (
            DedupeConfig,
            compute_content_fingerprint,
            submit_or_dedupe,
        )
        from escalation.models import Escalation
    except ImportError:
        return
    queue = cycle.escalation_queue
    try:
        esc = Escalation(
            id=queue.make_id(_ESCALATION_KEY),
            task_id=_ESCALATION_KEY,
            agent_role=_ESCALATION_ROLE,
            severity=severity,
            category=category,
            summary=summary,
            detail=detail,
            level=1,
            dedupe_fingerprint=compute_content_fingerprint(category, finding, affected, ''),
            project_id=cycle.project_id,
        )
        submit_or_dedupe(queue, esc, DedupeConfig.for_content_fingerprint(category))
    except Exception:
        logger.warning(
            'auto_consolidation: filing the %s escalation %r failed',
            category,
            summary,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )


async def apply_auto_verdict(
    memory_service: Any,
    *,
    project_id: str,
    run_id: str,
    now: datetime,
    topic: str,
    claim: str | None,
    category: str,
    verdict: AutoVerdict,
    members: Mapping[str, Any],
    agent_id: str,
    source: str,
    adjudicator_identity: str | None = None,
) -> RetainArmApplied | RetainArmRefused:
    """Mint (PASS) or resolve (PASS_TAG_ONLY) the canonical; tag only unstamped members.

    *members* is the :class:`ClusterFacts` read the verdict was ruled over. A
    minted canonical's stamp names *adjudicator_identity* when one approved it.
    Raises ``ValueError`` before any read or write for a verdict that is not
    actionable, or for a PASS with no *claim* to mint from.
    """
    if verdict.outcome not in (AutoOutcome.PASS, AutoOutcome.PASS_TAG_ONLY):
        raise ValueError(
            f'topic {topic!r}: a {verdict.outcome.value} verdict is not actionable; '
            'only pass and pass_tag_only write',
        )
    canonical_content: str | None = None
    if verdict.outcome is AutoOutcome.PASS:
        if claim is None:
            raise ValueError(
                f'topic {topic!r}: a pass verdict mints a canonical and needs a claim',
            )
        canonical_content = build_auto_canonical(claim, topic, len(verdict.retain_ids), run_id)
    mint = canonical_content is not None
    to_tag = [
        member_id
        for member_id in verdict.retain_ids
        if _metadata(members.get(member_id)).get('topic') != topic
    ]
    return await apply_retain_arm(
        memory_service,
        project_id=project_id,
        topic=topic,
        canonical_content=canonical_content,
        retain_ids=to_tag,
        category=category,
        agent_id=agent_id,
        run_id=run_id,
        extra_canonical_meta=(
            {
                _CANONICAL_STAMP_KEY: {
                    'run_id': run_id,
                    'predicate_version': verdict.predicate_version,
                    'members_count': len(verdict.retain_ids),
                    'at': now.isoformat(),
                    **(
                        {}
                        if adjudicator_identity is None
                        else {'adjudicator_identity': adjudicator_identity}
                    ),
                },
            }
            if mint
            else None
        ),
        extra_peer_meta={_RUN_STAMP_KEY: run_id},
        source=source,
    )


async def _closure(cycle: _Cycle, topic: str, member_ids: Sequence[str]) -> ClosureVerdict:
    """Task 4808's closure check over the topic after this run's writes, observing *member_ids*."""
    closure = await read_topic_closure(
        cycle.memory_service,
        project_id=cycle.project_id,
        topic=topic,
        run_id=cycle.run_id,
    )
    gate_block = build_consolidation_gate_task(
        topic=topic, observed_members=member_ids,
    ).metadata[GATE_METADATA_KEY]
    try:
        live = await resolve_unstamped_live_ids(
            gate_block,
            members=closure.members,
            exists=closure_exists_probe(cycle.memory_service),
            project_id=cycle.project_id,
        )
    except Exception:
        logger.warning(
            'auto_consolidation: the unstamped-member probe failed for topic %r',
            topic,
            exc_info=True,
            extra={'project_id': cycle.project_id, 'run_id': cycle.run_id},
        )
        return evaluate_closure(
            gate_block,
            members=closure.members,
            scroll_total=closure.total,
            scroll_truncated=closure.truncated,
            scroll_available=False,
        )
    return evaluate_closure(
        gate_block,
        members=closure.members,
        scroll_total=closure.total,
        scroll_truncated=closure.truncated,
        scroll_available=closure.available,
        unstamped_live_ids=live,
    )


async def _write_system_record(
    cycle: _Cycle, topic: str, member_ids: Sequence[str], arm: RetainArmApplied,
) -> None:
    """The run's pointer record over the kept *member_ids*. Its facts are nested so it never joins the topic."""
    await cycle.memory_service.add_system_record(
        content=(
            f'Auto-consolidation run {cycle.run_id} consolidated topic '
            f'{topic} under canonical {arm.canonical_id}.'
        ),
        project_id=cycle.project_id,
        agent_id=_EXECUTOR_AGENT_ID,
        category='observations_and_summaries',
        metadata={
            'record_kind': _SYSTEM_RECORD_KIND,
            _SYSTEM_RECORD_FACTS_KEY: {
                'topic': topic,
                'canonical_id': arm.canonical_id,
                'run_id': cycle.run_id,
                'member_ids': list(member_ids),
                'tagged_ids': list(arm.retained),
            },
        },
        _source=_SOURCE,
    )


def _metadata(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    metadata = record.get('metadata')
    return metadata if isinstance(metadata, dict) else {}


class RevertNotAuthorized(PermissionError):
    """*agent_id* may not patch Mem0 metadata, so nothing was reverted."""

    def __init__(self, error_type: str | None, error: str | None) -> None:
        super().__init__(error or 'not authorized to revert an auto-consolidation')
        self.error_type = error_type


@dataclass(frozen=True)
class RevertResult:
    canonical_deleted: str | None
    untagged: tuple[str, ...]
    failures: tuple[dict[str, Any], ...]
    reverted: bool


async def revert_auto_consolidation(
    memory_service: Any,
    ledger_row: ReconLedgerRecord,
    *,
    agent_id: str,
    retention: timedelta | None = None,
) -> RevertResult:
    """Undo one executed auto-consolidation recorded on *ledger_row* (PRD C4, D7).

    Un-stamps exactly the members that run tagged, then deletes the canonical
    only if that run minted it; an incumbent is never touched. Members go
    first, so a failed delete leaves a lone canonical rather than stamped
    members without one. The row moves to ``reverted`` only when every step
    succeeded, and then expires *retention* past the execution's ``acted_at``
    (no *retention*: it keeps the executed row's, which is none). Raises
    ``ValueError`` for a row that records no execution and
    :class:`RevertNotAuthorized` before any write.
    """
    outcome = outcome_from_record(ledger_row)
    if outcome is None or not outcome.executed:
        raise ValueError(
            f'ledger row in state {ledger_row.state!r} records no executed '
            'auto-consolidation to revert'
        )
    decision = resolve_mem0_update_authorization(
        memory_service, agent_id=agent_id, content_amend=False, metadata_patch=True,
    )
    if not decision.allowed:
        raise RevertNotAuthorized(decision.error_type, decision.error)

    project_id = ledger_row.project_id
    untagged: list[str] = []
    failures: list[dict[str, Any]] = []
    for member_id in outcome.tagged_ids:
        failure = await _untag(memory_service, member_id, project_id=project_id, agent_id=agent_id)
        if failure is None:
            untagged.append(member_id)
        else:
            failures.append({'id': member_id, **failure})

    canonical_deleted: str | None = None
    if outcome.canonical_minted and outcome.canonical_id is not None:
        try:
            await memory_service.delete_memory(
                outcome.canonical_id,
                'mem0',
                project_id=project_id,
                agent_id=agent_id,
                _source=_REVERT_SOURCE,
            )
            canonical_deleted = outcome.canonical_id
        except Exception as exc:
            failures.append(
                {'id': outcome.canonical_id, 'error': str(exc), 'error_type': type(exc).__name__},
            )

    reverted = not failures
    ledger = getattr(memory_service, 'recon_ledger', None)
    if reverted and ledger is not None:
        reverted = await record_outcome(
            ledger,
            ledger_row,
            dataclasses.replace(outcome, state=ProposalState.REVERTED),
            retention=retention,
        )
    return RevertResult(
        canonical_deleted=canonical_deleted,
        untagged=tuple(untagged),
        failures=tuple(failures),
        reverted=reverted,
    )


async def _untag(
    memory_service: Any, member_id: str, *, project_id: str, agent_id: str,
) -> dict[str, Any] | None:
    """Remove this machinery's stamps from one member; ``None`` on success.

    A raise and a returned ``{'error_type'}`` are the same event, as in
    ``services/consolidation_ops.py::patch_memory_metadata``.
    """
    try:
        result = await memory_service.update_memory(
            memory_id=member_id,
            project_id=project_id,
            content=None,
            metadata_delete_keys=['topic', _RUN_STAMP_KEY],
            agent_id=agent_id,
            _source=_REVERT_SOURCE,
        )
    except Exception as exc:
        return {'error': str(exc), 'error_type': type(exc).__name__}
    if isinstance(result, dict) and result.get('error_type'):
        return {'error': result.get('error'), 'error_type': result.get('error_type')}
    return None
