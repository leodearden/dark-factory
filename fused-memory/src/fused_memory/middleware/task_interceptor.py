"""Intercepts task state transitions for targeted reconciliation."""

import asyncio
import contextlib
import dataclasses
import json
import logging
import uuid as uuid_mod
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar

import shared.deploy_state  # noqa: F401  # populate W3 metadata registry with the deploy_state sub-model (DS shared-visible registration; §5.2)
from shared import process_identity
from shared.declared_scope import (
    DECLARED_SCOPE_METADATA_KEY,
    derive_declared_scope,
    stamp_violation,
)
from shared.defects import Declare, DeclareEvent, OutcomeEvent, Sighting
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY, PromotionCause
from shared.followup_items import (
    FOLLOWUP_ITEMS_METADATA_KEY,
    FollowupBundleInvalid,
    FollowupItem,
    merge_items,
    task_items,
    with_derived_bundle_keys,
)
from shared.git_async import run_git
from shared.mcp_envelope import write_failure_reason
from shared.pure_gate_provenance import PureGateTrigger, pure_gate_stamped
from shared.task_metadata import DoneProvenance, ExternalDep
from shared.task_metadata_wire import coerce_task_metadata
from shared.task_statuses import TERMINAL as TERMINAL_STATUSES
from shared.task_statuses import TaskStatus
from shared.task_transitions import derive_actor_class, is_legal_transition

from fused_memory.backends import defect_ref_lookup
from fused_memory.backends.defect_records import (
    DefectCreationRefused,
    DefectWriteRefused,
    require_creation_floor,
)
from fused_memory.backends.metadata_lookup import DEFAULT_LOOKUP_LIMIT
from fused_memory.backends.sqlite_task_backend import task_timestamp_now
from fused_memory.backends.task_backend_errors import (
    DeclaredScopeWriteAuthorityError,
    DefectRecordsWriteAuthorityError,
    DeferralWriteAuthorityError,
    DependencyCycle,
    DoneProvenanceWriteAuthorityError,
    DuplicateCandidateKeyError,
    FollowupItemsRefusedError,
    LeakedEnvelopeMarkupError,
    MetadataNotAnObjectError,
    StatusWriteAuthorityError,
)
from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
from fused_memory.backends.task_backend_types import (
    AmendmentAdvisory,
    MetadataLookupResult,
    TaskFactsRow,
)
from fused_memory.config.schema import CuratorConfig
from fused_memory.live_workflow_thresholds import DEFAULT_MAX_WORKTREE_AGE_HOURS
from fused_memory.middleware import (
    deferral_gate,
    gate_stamp_lifecycle,
    recon_write_policy,
    task_text_write_guard,
)
from fused_memory.middleware.amendment_advisory import (
    TASK_TEXT_FIELDS,
    AmendmentWriter,
    amendment_advisory,
    text_fields_written,
)
from fused_memory.middleware.candidate_key import normalize_title
from fused_memory.middleware.combine_defects import combine_defect_events
from fused_memory.middleware.curation_deferral import (
    POOL_UNAVAILABLE_ERRORS,
    CurationRetryPolicy,
    DeferReason,
    dedupe_skipped_marker,
    pool_defer_reason,
)
from fused_memory.middleware.curator_complexity_hint import with_complexity_hint
from fused_memory.middleware.curator_registry import RegistryHealth
from fused_memory.middleware.curator_types import (
    CandidateTask,
    CuratorDecision,
    PreparedCandidate,
    declared_scope_of,
    defects_of,
    exception_summary,
    followup_items_of,
    is_combine_eligible,
    spawned_from_of,
)
from fused_memory.middleware.curator_zot_duplicate_sweep import (
    CorpusSearcher,
    build_duplicate_metadata,
    sweep_zot_duplicate,
)
from fused_memory.middleware.deferral_gate import StatusWriteScope
from fused_memory.middleware.done_provenance import (
    GitProbeRunner,
    StaleEvidenceMode,
    check_reopen_freshness,
    provenance_kind,
    provenance_stamp_now,
    validate_done_provenance,
)
from fused_memory.middleware.followup_hold import (
    HOLDER_GATE_KEYS,
    HOLDER_MINT_SOURCE,
    FollowupHolders,
    HoldEmit,
    HolderEdgeStripRefusedError,
    HolderProtection,
    PromotionDeferredError,
    PromotionStage,
    backfill,
    carry_hold_record,
    external_dependencies,
    external_dependencies_to_promote,
    hold_birth,
    hold_scope,
    is_holder,
    judge_update,
    promote,
    promote_after_update,
    promote_dependencies_of,
    protected_status,
    protected_update,
    protection_refusal,
    release_held,
    releases_holder,
    remove_holder_edge,
    repromote,
    starts_waiting,
)
from fused_memory.middleware.followup_parent import (
    record_followup_on_parent,
    with_unfinished_parent_edge,
)
from fused_memory.middleware.followup_promotion_escalation import file_followup_promotion_failure
from fused_memory.middleware.host_half_successor import (
    HOST_HALF_SUCCESSOR_SOURCE,
    HostHalfOutcomeKind,
    file_host_half_successor,
    unexecuted_host_half,
)
from fused_memory.middleware.live_task_write_guard import (
    FileFindingFn,
    guarded_recon_task_write,
)
from fused_memory.middleware.lock_charter_guard import (
    directory_locks,
    extract_files,
    lock_charter_error,
)
from fused_memory.middleware.metadata_dict import (
    extract_metadata_dict,
    fresh_metadata_copy,
    raw_metadata_dict,
)
from fused_memory.middleware.operational_routing_guard import (
    inject_operational_routing,
    pure_gate_routing_notice,
)
from fused_memory.middleware.path_scope_guard import (
    PathGuardVerdict,
    all_files_foreign_owner,
    check_files_for_scope,
    check_text_for_scope,
    is_routing_override,
    local_attesting_signals,
)
from fused_memory.middleware.pre_done_hook import run_hook as _run_hook
from fused_memory.middleware.project_prefix_registry import ProjectPrefixRegistry
from fused_memory.middleware.r4_idempotency import (
    DroppedItem,
    R4Lookup,
    R4Verdict,
    check_r4,
    metadata_keeping,
)
from fused_memory.middleware.recurrence_mint import (
    RECURRENCE_MINT_SOURCE,
    MintOutcome,
    MintOutcomeKind,
    MintTrigger,
    broken_chains,
    mint_successor,
    mints_successor,
    remint_broken_chain,
)
from fused_memory.middleware.scope_violation_escalator import ScopeViolationEscalator
from fused_memory.middleware.soft_scope_signals import (
    SoftScopeFinding,
    collect_soft_scope_signals,
    soft_scope_enforced,
)
from fused_memory.middleware.task_creation_journal import (
    UNATTRIBUTED,
    CreationAttribution,
    creation_operation_for,
)
from fused_memory.middleware.task_curator import CorpusSearchError, TaskCurator, flatten_task_tree
from fused_memory.middleware.ticket_store import (
    OPEN_TICKET_STATUSES,
    FailOpenMode,
    ResolveReason,
    TicketStatus,
)
from fused_memory.models.reconciliation import (
    EventSource,
    EventType,
    ReconciliationEvent,
)
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.audit_trail_rotation import (
    AuditTrailArchive,
    RotationOutcome,
    bound_audit_trail,
    task_fingerprint,
)
from fused_memory.reconciliation.consolidation_gate import (
    GATE_METADATA_KEY,
    declared_gate_topic,
    evaluate_closure,
    handrolled_member_enumeration,
    resolve_unstamped_live_ids,
)
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.reconciliation.stale_gate_citation_guard import (
    stale_gate_citation_error,
)
from fused_memory.utils.data_dir import dark_factory_data_dir

if TYPE_CHECKING:
    from shared.cost_store import CostStore
    from shared.usage_gate import UsageGate

    from fused_memory.config.schema import FusedMemoryConfig
    from fused_memory.middleware.curator_escalator import CuratorEscalator
    from fused_memory.middleware.path_scope_adjudicator import PathScopeAdjudicator
    from fused_memory.middleware.ticket_store import TicketStore
    from fused_memory.reconciliation.backlog_policy import BacklogPolicy
    from fused_memory.reconciliation.bulk_reset_guard import BulkResetGuard
    from fused_memory.reconciliation.event_queue import EventQueue
    from fused_memory.reconciliation.targeted import TargetedReconciler
    from fused_memory.services.write_journal import WriteJournal

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

# The escalation-gate stamp, named once so the writers stay greppably
# coupled. WRITERS: ``operational_routing_guard.inject_operational_routing``
# (the declared execution_class='operational'|'decision' boundary coercion)
# and ``shared/src/shared/pure_gate_provenance.py::pure_gate_stamped`` (via the
# curator's route_deterministic fallback), which between them set every key below.
#
# NOT a reader-coupling: ``TaskInterceptor._is_gate_metadata`` (task 3446)
# does NOT consult this constant — its gate predicate is deliberately
# narrower than this tuple and hardcodes its three keys inline, and
# 'task_kind' is intentionally excluded from that predicate. The sole
# consumer of this constant is the combine-guard refusal WARNING below,
# which uses it to build the `declared` dict named in the log line.
_GATE_MARKER_KEYS = ('execution_class', 'operational_mode', 'task_kind', 'always_escalates')

# The metadata keys through which a filer DECLARES a deliverable, in the order
# ``TaskInterceptor._extract_deliverable_signals_from_meta`` unions them.
# ``TaskInterceptor._pure_consolidation_gate_topic`` reads the same keys for
# mere presence, so the two cannot disagree about what counts as a declaration.
# The retired ``metadata.modules`` is deliberately absent
# (plans/metadata-modules-retirement-prd.md decision 6).
_DELIVERABLE_SIGNAL_KEYS = ('files', 'files_to_modify')


class _CombineRewrite(TypedDict):
    title: str
    description: str
    details: str


class _CombineCarry(StrEnum):
    """Whether a combine that rewrote its target also landed the candidate's declarations there."""

    CARRIED = 'carried'
    """The candidate is combined."""
    STRANDED = 'stranded'
    """The rewrite stands without them, so the candidate is created as well, to carry them."""


def _has_branch_base_sha(metadata: Any) -> bool:
    """True when *metadata* records a non-blank ``branch_base_sha``.

    The orchestrator stamps that key at first dispatch
    (``orchestrator/src/orchestrator/workflow.py``), so the task already owns a branch.
    Absent, non-dict or unparseable metadata answers False without emitting a schema warning.
    """
    meta = coerce_task_metadata(metadata)
    sha = (meta or {}).get('branch_base_sha')
    return isinstance(sha, str) and sha.strip() != ''


def _journal_param_clip(value: Any, *, limit: int = 200) -> Any:
    """Best-effort clip of a value for journal ``params`` dict storage.

    Strings are truncated; everything else is passed through unchanged
    so JSON-serialisable structures (ints, lists, etc.) keep their
    natural shape. The journal layer JSON-encodes the dict; large
    free-form prompt fields are the dominant size driver, so clipping
    those is sufficient.
    """
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + '…'
    return value


def _resolve_backend_label(taskmaster: Any) -> str:
    """Return the stable journal label for the configured task backend.

    Used as ``backend`` on ``backend_ops`` rows. After the SQLite cutover
    the only production backend is :class:`SqliteTaskBackend`; tests with
    AsyncMock doubles fall through to ``'unknown'``.
    """
    if taskmaster is None:
        return 'unknown'
    cls = type(taskmaster).__name__
    if cls == 'SqliteTaskBackend':
        return 'sqlite_task_backend'
    return 'unknown'


# Terminal statuses the server refuses to exit without a reopen_reason:
# shared.task_statuses.TERMINAL (PRD task-status-authority C1/C2), the single
# source of truth, imported above as TERMINAL_STATUSES.
#
# 'merge-deferred' is deliberately NOT in this set — a property of
# shared.TERMINAL, not this module. It is a non-terminal holding state for
# atomic-train members awaiting the group merge (PRD
# orchestrator-atomic-train-merge §9.2, task 1519); transitions out of
# merge-deferred to done/in-progress/blocked are routine and must not
# require a reopen_reason. The regression guard test_merge_deferred_is_non_terminal
# locks this contract.

# Sentinel distinguishing "leave the claimant column untouched" (default) from
# "clear it to NULL" (explicit None) on the claimant_run_id/heartbeat_at
# pass-through (task 2182). Mirrors the backend's own _UNSET
# (fused_memory.backends.sqlite_task_backend) — kept as a separate object
# rather than imported, since the interceptor only ever forwards these values
# and never compares them to the backend's sentinel.
_UNSET = object()


def _maybe_kwargs(sentinel: object, **pairs: object) -> dict:
    """Return only the *pairs* entries whose value is not *sentinel*.

    Small shared shape for the tri-state (untouched / clear / set)
    kwarg-forwarding pattern repeated below for claimant_run_id/heartbeat_at
    (task 2188) — kept local to this module rather than shared with the
    MCP-tools/scheduler layers, since each layer needs its own sentinel
    (JSON cannot carry Python's ``_UNSET`` object across the wire).
    """
    return {k: v for k, v in pairs.items() if v is not sentinel}


def _status_write_claimant_kwargs(
    status: str, claimant_run_id: object, heartbeat_at: object,
) -> dict[str, Any]:
    """Claimant kwargs a status write forwards to the backend writer.

    docs/prds/claimant-invariant-enforcement.md C4-E2: a terminal target whose
    caller supplied no claimant (unsupplied or explicit None) clears BOTH
    columns, so a heartbeat never outlives its claimant on a terminal row. A
    supplied non-NULL claimant is honoured verbatim. C4-E3: every non-terminal
    write keeps the plain tri-state forwarding.
    """
    if status in TERMINAL_STATUSES and (claimant_run_id is _UNSET or claimant_run_id is None):
        return dict(claimant_run_id=None, heartbeat_at=None)
    return _maybe_kwargs(_UNSET, claimant_run_id=claimant_run_id, heartbeat_at=heartbeat_at)


def _claimant_exception_entry(
    status: str, claimant_run_id: object, *, agent_id: str | None, tag: str | None,
) -> dict[str, Any] | None:
    """Ledger entry for a terminal write that honours an explicit non-NULL claimant.

    docs/prds/claimant-invariant-detection.md D-5/E-2: the sanctioned C4-E2
    exception leaves its name in ``metadata.claimant_exception``. Every other
    write (non-terminal, unsupplied or explicit-NULL claimant) gets None.
    """
    if status not in TERMINAL_STATUSES or claimant_run_id is _UNSET or claimant_run_id is None:
        return None
    return {
        'claimant_run_id': claimant_run_id,
        'target_status': status,
        'agent_id': agent_id,
        'tag': tag,
        'stamped_at': datetime.now(UTC).isoformat(),
    }


class TicketStoreNotConfiguredError(RuntimeError):
    """Raised by a read that needs the ticket store when the interceptor has none."""


@dataclasses.dataclass
class _PreparedTicket:
    """Per-ticket bundle accumulated by :meth:`TaskInterceptor._curator_worker`.

    Carries the ticket-store row + parsed blob plus the curator's prepared
    candidate (corpus pool, pool sizes, prompt-token estimate).  The token
    estimate is what the worker uses to gate the in-flight batch on the soft
    :attr:`CuratorConfig.batch_token_threshold` accumulator before fetching
    the next ticket from the queue.

    ``prepared`` is None only when ``candidate`` is None (no title — the
    curator cannot judge it) or there was no curator at prepare time; with no
    candidate the dispatch path skips the curator decision and goes straight to
    ``tm.add_task``, and a missing bundle is prepared at batch time once a
    curator exists. A ``prepare_candidate`` that raised yields
    :meth:`PreparedCandidate.corpus_failed`, which the pipeline defers.
    """

    ticket_id: str
    project_root: str
    project_id: str
    kwargs: dict
    metadata: Any
    candidate: CandidateTask | None
    prepared: PreparedCandidate | None
    attribution: CreationAttribution
    r4_dropped: tuple[DroppedItem, ...] = ()

    def keeping(self, verdict: R4Verdict) -> '_PreparedTicket':
        """This ticket filing only the verdict's kept items, carrying what R4 dropped."""
        candidate = (
            None if self.candidate is None
            else dataclasses.replace(self.candidate, items=verdict.kept)
        )
        prepared = (
            None if self.prepared is None or candidate is None
            else dataclasses.replace(self.prepared, candidate=candidate)
        )
        return dataclasses.replace(
            self,
            metadata=metadata_keeping(coerce_task_metadata(self.metadata) or {}, verdict),
            candidate=candidate,
            prepared=prepared,
            r4_dropped=verdict.dropped,
        )

    @property
    def prompt_tokens(self) -> int:
        """Estimated user-prompt token cost for this ticket's batch section.

        Returns 0 when there is no prepared bundle: nothing is counted for a
        bundle the batch has yet to prepare.
        """
        return self.prepared.prompt_tokens if self.prepared is not None else 0


async def _prepare_bundle(
    curator: TaskCurator,
    candidate: CandidateTask,
    *,
    ticket_id: str,
    project_id: str,
    project_root: str,
) -> PreparedCandidate:
    """``curator.prepare_candidate``, with any raise turned into a bundle that defers.

    ``prepare_candidate`` already turns a corpus-build failure into
    :meth:`PreparedCandidate.corpus_failed`. An exception here is unexpected,
    and gets the same bundle, so the pipeline defers it ``CORPUS_FAILED``.
    """
    try:
        return await curator.prepare_candidate(candidate, project_id, project_root)
    except Exception as exc:
        logger.exception('curator.prepare_candidate failed for ticket %s', ticket_id)
        return PreparedCandidate.corpus_failed(
            candidate, f'prepare_candidate raised: {exception_summary(exc)}',
        )


@dataclasses.dataclass
class _TicketLifecycle:
    """Mutable per-ticket record threaded through one batch dispatch.

    Wraps a ticket's :class:`_PreparedTicket` bundle together with the
    curator decision and the resolved terminal, so a single object is the
    source of truth for a ticket's entire journey through
    :meth:`TaskInterceptor._process_add_tickets_batch_prepared`.  This
    replaces that method's historical correlated parallel arrays
    (``decisions``, ``resolved_task_ids``) and the ``non_none-space`` <->
    ``ticket_data-space`` index remapping those arrays required.

    ``target`` is a DIRECT reference to the sibling record a within-batch
    ``drop`` or ``combine`` decision points at (resolved once, at
    decision-attach time, from the curator's ``batch_target_index`` position
    within the curatable slice) — never an integer index, so there is no
    second index space left to get wrong.
    """

    ticket: _PreparedTicket
    decision: CuratorDecision | None = None
    # Self-referential — task_interceptor.py has no
    # `from __future__ import annotations`, so this MUST stay a string
    # forward-ref: a bare `_TicketLifecycle | None` annotation would
    # NameError at class-definition time (the class doesn't exist yet
    # while its own body is being evaluated).
    target: '_TicketLifecycle | None' = None
    status: str | None = None
    task_id: str | None = None
    dispatched: bool = False


class _SiblingOutcome(StrEnum):
    """Where a dispatched batch-edge target ended up, when it did not park."""

    CREATED = 'created'
    RESOLVED = 'resolved'  # onto a task it did not create
    NO_TASK = 'no_task'


def _sibling_outcome(sibling: _TicketLifecycle) -> _SiblingOutcome | DeferReason:
    """What a batch edge onto dispatched *sibling* resolves against: why it parked, if it did."""
    if sibling.decision is not None and sibling.decision.defer_reason is not None:
        return sibling.decision.defer_reason
    if not sibling.task_id:
        return _SiblingOutcome.NO_TASK
    if sibling.status == TicketStatus.CREATED:
        return _SiblingOutcome.CREATED
    return _SiblingOutcome.RESOLVED


def _parked_sibling_error(sibling: _TicketLifecycle) -> str:
    """The error a batch edge onto parked *sibling* parks with: the sibling, and what it hit."""
    parked = f'batch target ticket {sibling.ticket.ticket_id} parked'
    sibling_error = sibling.decision.defer_error if sibling.decision is not None else None
    return f'{parked}: {sibling_error}' if sibling_error else parked


_HELD_BY_RESULT_KEY = 'held_by'


def _format_ticket_result(row: dict) -> dict:
    """Format a terminal ticket row as the public resolve_ticket answer.

    Exposes only ``{status, task_id?, reason?}`` — does NOT leak ``result_json``.
    """
    result: dict = {'status': row['status']}
    if row.get('task_id') is not None:
        result['task_id'] = row['task_id']
    if row.get('reason') is not None:
        result['reason'] = row['reason']
    return result


def _open_ticket_answer(status: TicketStatus, ticket: str, reason: str) -> dict:
    return {'status': status, 'ticket': ticket, 'reason': reason}


def _resolve_answer(row: dict, *, ticket: str) -> dict:
    """resolve_ticket's answer for a row that is not ``pending``.

    A parked row is open, with its ticket and the reason it was parked for;
    any other row is answered as stored.
    """
    if row['status'] == TicketStatus.AWAITING_CURATION:
        return _open_ticket_answer(TicketStatus.AWAITING_CURATION, ticket, row['reason'])
    return _format_ticket_result(row)


async def _wait_for_ticket_signal(event: asyncio.Event, timeout_seconds: float | None) -> ResolveReason:
    """Wait for *event*; return why a ticket still open afterwards is unanswered."""
    try:
        await asyncio.wait_for(event.wait(), timeout=timeout_seconds)
    except TimeoutError:
        return ResolveReason.WAIT_TIMEOUT
    return ResolveReason.WAIT_INTERRUPTED


# The label a non-create decision carries when its ticket still ends in a
# create: a combine or drop that could not be executed fell through, and
# route_deterministic creates by design.
_CREATE_FALLTHROUGH_LABELS: dict[str, str] = {
    'combine': 'combine-failed',
    'drop': 'drop-failed',
    'route_deterministic': 'route_deterministic',
}

# The dedupe_skipped label of a create judged over a pool no corpus stream read
# because every attempted stream refused the candidate's input.
_CORPUS_REFUSED_LABEL = 'corpus-refused'


class CuratorUnavailableCause(StrEnum):
    DISABLED = 'disabled'
    CLOSED = 'closed'
    CONSTRUCTION_FAILED = 'construction-failed'
    UNKNOWN = 'unknown'


@dataclasses.dataclass(frozen=True)
class CuratorUnavailable:
    cause: CuratorUnavailableCause
    detail: str | None = None

    @property
    def label(self) -> str:
        if self.detail is None:
            return str(self.cause)
        return f'{self.cause}: {self.detail}'


def _create_labels(
    decision: CuratorDecision | None, *, curator_unavailable: CuratorUnavailable | None,
) -> list[str]:
    if decision is None:
        if curator_unavailable is None:
            return ['no-curator-decision']
        return ['curator-unavailable', curator_unavailable.label]
    labels = []
    if decision.action in _CREATE_FALLTHROUGH_LABELS:
        labels.append(_CREATE_FALLTHROUGH_LABELS[decision.action])
    if decision.justification:
        labels.append(decision.justification)
    return labels


def _create_reason(
    decision: CuratorDecision | None, *, curator_unavailable: CuratorUnavailable | None = None,
) -> str:
    """The ``tickets.reason`` a ``created`` ticket persists: why it was created.

    *curator_unavailable* is given only when no curator existed to decide; a
    curator that existed but produced no decision is ``no-curator-decision``.
    """
    return ': '.join(['create', *_create_labels(decision, curator_unavailable=curator_unavailable)])


def _dedupe_skipped_reason(
    decision: CuratorDecision | None, *, curator_unavailable: CuratorUnavailable | None,
) -> str | None:
    """The ``dedupe_skipped`` marker reason for a create no usable verdict judged, or one judged over a pool no corpus stream read, else None.

    Marked: a create no :meth:`CuratorDecision.is_usable_create_verdict`
    stands behind, and one whose curator produced no decision or could not be
    had (construction failed, interceptor closed). Also marked: a create judged
    over a pool that no corpus stream read because every attempted stream
    refused the candidate's input; it is absent from the corpus for the same
    refusal, and the marker is the key of the re-dedupe sweep task 6322 is to
    add. Not marked: a curator disabled by config.
    """
    if curator_unavailable is not None and curator_unavailable.cause is CuratorUnavailableCause.DISABLED:
        return None
    if decision is None or not decision.is_usable_create_verdict():
        return ': '.join(_create_labels(decision, curator_unavailable=curator_unavailable))
    if decision.every_stream_refused:
        return ': '.join([_CORPUS_REFUSED_LABEL, ', '.join(decision.unavailable_streams)])
    return None


def _model_verdict_landed(decision: CuratorDecision | None, status: str) -> bool:
    """Whether a ticket resolved to *status* landed where *decision*'s model verdict put it.

    A drop that fell through to create, or a create that collided into a
    combine, did not.
    """
    if decision is None or not decision.model_judged:
        return False
    match decision.action:
        case 'create':
            return status == TicketStatus.CREATED
        case 'drop' | 'combine':
            return status == TicketStatus.COMBINED
        case _:
            return False


def _fail_open_mode_landed(
    decision: CuratorDecision | None, status: str, *, curator_unavailable: CuratorUnavailable | None,
) -> FailOpenMode | None:
    """How a ticket resolved to *status* came to be created with no curator verdict behind it, if it did.

    A curator that config switched off is not failing, so its creates carry no mode.
    """
    if status != TicketStatus.CREATED:
        return None
    if decision is None:
        if curator_unavailable is None:
            return FailOpenMode.NO_CURATOR_DECISION
        if curator_unavailable.cause is CuratorUnavailableCause.DISABLED:
            return None
        return FailOpenMode.CURATOR_UNAVAILABLE
    if decision.degraded_by_zot:
        return FailOpenMode.ZERO_OUTPUT_HANG
    if decision.degraded:
        return FailOpenMode.DEGRADED_DECISION
    return None


def _with_declared_scope_stamp(metadata: Any, kwargs: dict[str, Any]) -> Any:
    """*metadata* plus its ``declared_scope`` stamp; an unreadable wire value is returned as is."""
    readable = coerce_task_metadata(metadata)
    if readable is None:
        return metadata
    stamp = derive_declared_scope(
        extract_files(readable),
        kwargs.get('description') or '',
        kwargs.get('details') or '',
        basis='submit',
    )
    return {**readable, DECLARED_SCOPE_METADATA_KEY: stamp.model_dump()}


def _with_derived_bundle_keys(metadata: Any) -> Any:
    """*metadata* with its follow-up bundle's R4 keys derived; any other wire value is returned as is."""
    readable = coerce_task_metadata(metadata)
    if readable is None or FOLLOWUP_ITEMS_METADATA_KEY not in readable:
        return metadata
    return with_derived_bundle_keys(readable)


class TaskInterceptor:
    """Wraps Taskmaster operations, intercepts state transitions for targeted reconciliation."""

    # Status values that cause set_task_status to fire targeted reconciliation.
    # 'merge-deferred' is deliberately excluded per PRD orchestrator-atomic-train-merge
    # §9.2 (task 1519): targeted reconciliation does not fire on entry to the holding
    # state because no downstream consumer needs the signal until the group merge
    # eventually flips members to 'done'. The regression guard
    # test_set_task_status_merge_deferred_does_not_trigger_reconciliation locks this contract.
    STATUS_TRIGGERS = {'done', 'blocked', 'cancelled', 'deferred'}

    def __init__(
        self,
        taskmaster: TaskBackendProtocol | None,
        targeted_reconciler: 'TargetedReconciler | None',
        event_buffer: EventBuffer,
        config: 'FusedMemoryConfig | None' = None,
        escalator: 'CuratorEscalator | None' = None,
        event_queue: 'EventQueue | None' = None,
        backlog_policy: 'BacklogPolicy | None' = None,
        usage_gate: 'UsageGate | None' = None,
        cost_store: 'CostStore | None' = None,
        ticket_store: 'TicketStore | None' = None,
        bulk_reset_guard: 'BulkResetGuard | None' = None,
        prefix_registry: ProjectPrefixRegistry | None = None,
        scope_violation_escalator: ScopeViolationEscalator | None = None,
        path_scope_adjudicator: 'PathScopeAdjudicator | None' = None,
        curator: TaskCurator | None = None,
        proc_root: Path = process_identity.PROC_ROOT,
        git_runner: GitProbeRunner = run_git,
        provenance_stamp_clock: Callable[[], str] = provenance_stamp_now,
    ):
        self.taskmaster = taskmaster
        # Runs the done-provenance git probes (see
        # middleware/done_provenance.py::GitProbeRunner).
        self._git_runner = git_runner
        # Writes done_provenance.stamped_at for a found_on_main close.
        self._provenance_stamp_clock = provenance_stamp_clock
        # Where the deferral gate reads a held_by_session holder's /proc entries.
        self._proc_root = proc_root
        self.reconciler = targeted_reconciler
        self.buffer = event_buffer
        self._followup_holders = FollowupHolders(on_minted=self._journal_minted_holder)
        # WP-B: when an event queue is wired in, journalling is fire-and-forget
        # via the background drainer. If None, fall back to inline buffer.push
        # — preserves the legacy call pattern for tests that haven't yet been
        # updated to construct a queue.
        self.event_queue = event_queue
        # WP-D: bounded-backlog enforcement. Each mutating public method calls
        # ``_backlog_policy.check(project_id, project_root)`` before acquiring
        # the project lock; a rejection verdict short-circuits to a structured
        # error dict with no taskmaster mutation.
        self._backlog_policy = backlog_policy
        # Task 918: defence-in-depth bulk-reset circuit-breaker.  When set,
        # _apply_status_transition calls observe_attempt after the same-status
        # no-op check and before the terminal-exit gate.  Rejections
        # short-circuit without any taskmaster mutation, event emission, or
        # reconciliation scheduling.
        self._bulk_reset_guard = bulk_reset_guard
        self._background_tasks: set[asyncio.Task] = set()

        # Task curator: LLM-judged drop/combine/create gate. Lazy-initialized in
        # _get_curator() because it pulls in a Qdrant client + embedder, unless
        # *curator* injects a pre-built one. Either way close() closes it.
        self._config = config
        self._curator: TaskCurator | None = curator
        # exception_summary() of the last failed TaskCurator construction.
        self._curator_construction_error: str | None = None
        self._escalator = escalator
        # Forwarded to ``TaskCurator`` for cap-aware LLM invocation across the
        # shared account pool. ``None`` falls back to the legacy single-shot
        # path with no cap retry — preserved for tests.
        self._usage_gate = usage_gate
        # BORROWED from main.py, which owns its close; forwarded to TaskCurator
        # so every curator CLI call lands a row in its invocations ledger.
        self._cost_store = cost_store
        # Split per-project locks (2026-04-20; updated 2026-04-22 for ticket queue):
        #
        # ``_write_locks`` (short, high-frequency) serialises tasks.json
        # mutations for every write op (set_task_status, update_task,
        # add_dependency, remove_dependency, and the actual tm.add_task
        # write inside the worker). Held only across the fast Taskmaster
        # stdio call. Every mutation takes this lock.
        #
        # ``_curator_locks`` (long, curator-family) serialises curator
        # decisions within a project so concurrent candidates can't both
        # decide "create" for a duplicate (R3). The worker holds it across
        # each whole batch, an LLM round-trip included, and ``remove_tasks``
        # takes it too; ``_curator_lock``'s docstring states the span.
        #
        # NOTE: add_task's *queueing* is provided by per-project ticket
        # queues and workers (_curator_worker) — one asyncio.Queue and one
        # asyncio.Task per project_id — so a slow curator round-trip on
        # project A does not delay submissions on project B.  Within a
        # project, the lock provides single-threaded curator execution;
        # across projects, the per-project queue+worker+lock architecture
        # preserves fairness.
        #
        # Lock ordering is always curator_lock BEFORE write_lock to avoid
        # deadlock. Write-only ops take just write_lock, so a long curator
        # call on a project no longer blocks status updates on the same
        # project — fixing the symptom that caused 50+ spurious "Failed to
        # set task X status to Y: " errors in the reify orchestrator run
        # on 2026-04-20.
        self._write_locks: dict[str, asyncio.Lock] = {}
        self._curator_locks: dict[str, asyncio.Lock] = {}
        # One-shot flag: prevents redundant auto-backfill checks on subsequent calls.
        self._backfill_triggered: bool = False
        # Set by close(); prevents _get_curator() from re-creating a curator.
        self._closed: bool = False
        # Set on first start() call; makes a second start() a true no-op so
        # flush_pending_on_startup cannot flip in-flight tickets to failed.
        self._started: bool = False
        # Two-phase ticket store: persists submitted tickets across restarts.
        self._ticket_store = ticket_store
        # Per-project in-memory queues of ticket_ids pending worker processing.
        # Each project_id gets its own Queue so a slow curator on project A
        # does not delay submissions on project B.  Queues are created lazily
        # on first submit_task call (via setdefault) — no empty-queue overhead
        # for projects that never use submit_task.
        self._ticket_queues: dict[str, asyncio.Queue[str]] = {}
        # Per-project asyncio.Task handles for the curator workers.  Keyed by
        # project_id, lazily started on first submit_task for that project.
        self._worker_tasks: dict[str, asyncio.Task] = {}
        # Spawn-race shield: ``submit_task`` adds the project_id BEFORE
        # ``queue.put`` so the worker-liveness reaper (TicketJanitor) does
        # not mis-classify a freshly-submitted ticket as "dead worker" in
        # the window between the SQLite insert and ``_start_worker_if_needed``
        # actually creating the asyncio.Task.  Cleared inside
        # ``_start_worker_if_needed`` once the Task entry is in place.
        self._worker_intent: set[str] = set()
        # Per-ticket asyncio.Event lists: resolve_ticket appends one per caller
        # so multiple concurrent waiters (e.g. reconnect/retry patterns) each
        # get their own event.  _signal_ticket_event sets and removes all of them.
        self._ticket_events: dict[str, list[asyncio.Event]] = {}
        # Multi-project routing: None falls back to the built-in
        # ProjectPrefixRegistry.default() (task 2208) so the registry is
        # NEVER absent — the generalised multi-project guard is the only
        # path, for every caller, single-project deployments included. When
        # a scope-violation escalator is also configured, _path_guard_or_skip
        # fires a scope_violation escalation alongside any rejection/advisory.
        self._prefix_registry = (
            prefix_registry if prefix_registry is not None else ProjectPrefixRegistry.default()
        )
        self._scope_violation_escalator = scope_violation_escalator
        # Stage-2 LLM adjudicator (task 1822): runs only on Stage-1 heuristic hit
        # to distinguish real misroutes from incidental-mention false positives.
        # None (default) → exact current behavior (guard not weakened).
        self._path_scope_adjudicator = path_scope_adjudicator

        # Task write-journal (Commit 7): mirrors MemoryService's
        # ``set_write_journal`` pattern. When wired by the bootstrap, every
        # mutation logs a ``write_op`` row at the public method top
        # (regardless of cancellation/failure outcome) and a ``backend_op``
        # row for the resolved task backend. Without a journal, the
        # helpers no-op.
        self._write_journal: WriteJournal | None = None

        # Task 2624: code-enforced before/after live-task-write self-check.
        # When wired by the bootstrap (post ReconReportState construction —
        # see set_lifecycle_reset_filer), recon-stage update_task/
        # set_task_status writes to a live in-progress claimed task are
        # routed through live_task_write_guard.guarded_recon_task_write,
        # which self-files a task_lifecycle_reset_detected finding on
        # unexpected status/claimant_run_id divergence. None (default) ->
        # exact current behavior (the pre-existing inline write).
        self._lifecycle_reset_filer: FileFindingFn | None = None
        # Task 4650: where an unconfirmed recon-stage text write is reported.
        # None (default) -> the readback still annotates text_verified, but
        # nothing is filed; see set_text_write_unconfirmed_filer.
        self._text_write_unconfirmed_filer: (
            task_text_write_guard.FileTextFindingFn | None
        ) = None
        # Task 5771: where recon-stage writes archive rotated-out audit trail.
        # None (default) -> no rotation; see set_audit_trail_archive.
        self._audit_trail_archive: AuditTrailArchive | None = None
        # Task 3112: the consolidation-gate closure scroll. Optional and
        # DORMANT when unwired — the interceptor holds no MemoryService, and
        # self.reconciler is None at server/main.py's reconciliation-disabled
        # site and in most tests, so it is not a safe dependency to reach
        # through. Wired by set_consolidation_scroll (see its docstring).
        self._consolidation_scroll: Any | None = None
        self._consolidation_count: Any | None = None
        # Task 4808: the per-candidate existence probe that makes
        # `unstamped_cluster_member` reachable. DORMANT on the same terms as
        # the scroll above — unwired, the derivation returns () and the gate
        # behaves exactly as it did before.
        self._consolidation_exists: Any | None = None

    def set_write_journal(self, journal: 'WriteJournal') -> None:
        """Wire the write journal for durable auditing of task writes.

        Bootstrap calls this once at startup. After the call, the public
        mutation methods emit ``write_op`` + ``backend_op`` rows; before
        the call (and for tests that don't configure a journal) the
        instrumentation is a no-op.
        """
        self._write_journal = journal

    async def _idempotency_replay(self, client_op_id: str | None) -> dict | None:
        """Return a previously-recorded outcome for ``client_op_id`` (task 2712).

        No-op returning ``None`` when the caller supplied no key or no journal
        is wired — so tests/callers without a journal keep behavior
        byte-identical (mirrors ``_journal_around``'s no-journal gating). A
        ``None`` result means "not a replay — proceed with the write".
        """
        if not client_op_id or self._write_journal is None:
            return None
        return await self._write_journal.get_idempotent_result(client_op_id)

    async def _idempotency_record(
        self, client_op_id: str | None, operation: str, result: Any
    ) -> None:
        """Record a mutating write's outcome under ``client_op_id`` (task 2712).

        No-op unless a key was supplied, a journal is wired, AND the result is
        a ``dict`` (a gate rejection may return a non-dict / the write may not
        have produced a replayable outcome). ``record_idempotent_result`` is
        first-write-wins, so a rare concurrent double records once.

        Only SUCCESSFUL outcomes are pinned. A failure dict — ``success`` is
        explicitly ``False`` or a truthy ``error`` — is deliberately NOT
        recorded, so a transiently-failed write (e.g. a backend hiccup whose
        HTTP response was then lost) is RE-ATTEMPTED on the retry rather than
        replaying a stale failure. This mirrors the gate-rejection rule (a
        never-applied op is not pinned) and the double-apply protection is
        unaffected: a failed write applied nothing to protect.
        """
        if (
            not client_op_id
            or self._write_journal is None
            or not isinstance(result, dict)
            or result.get('success') is False
            or result.get('error')
        ):
            return
        await self._write_journal.record_idempotent_result(
            client_op_id, operation, result
        )

    def set_lifecycle_reset_filer(self, filer: FileFindingFn) -> None:
        """Wire the async lifecycle-reset finding filer (task 2624).

        Bootstrap calls this once at startup, after the server's
        ReconReportState is constructed (the filer needs it). Before the
        call (and for tests that don't configure a filer), the before/after
        live-task-write self-check around recon-stage writes is dormant and
        those writes proceed via the pre-existing inline path — zero
        behavior change.
        """
        self._lifecycle_reset_filer = filer

    def set_text_write_unconfirmed_filer(
        self, filer: task_text_write_guard.FileTextFindingFn,
    ) -> None:
        """Wire the async filer for recon-stage text writes that do not read back (task 4650).

        Bootstrap calls this once, after ReconReportState exists. Until then
        the readback still sets ``text_verified``; it just files nothing.
        """
        self._text_write_unconfirmed_filer = filer

    def set_audit_trail_archive(self, archive: AuditTrailArchive) -> None:
        """Wire the audit-trail rotation archive (task 5771).

        Until called, recon-stage ``update_task`` writes are never rotated.
        """
        self._audit_trail_archive = archive

    def set_consolidation_scroll(
        self, scroll: Any, count: Any = None, exists: Any = None
    ) -> None:
        """Wire the consolidation-gate closure scroll (task 3112).

        *scroll* is an async ``(filters, *, limit, project_id) -> list[payload]``
        and *count* an async ``(filters, *, project_id) -> int`` — in
        production, ``project_id``-adapting wrappers over
        ``MemoryService.get_memories_by_metadata`` /
        ``count_memories_by_metadata``, whose own first positional argument
        is that scope. Scoping is not optional: a cross-project scroll would
        judge one project's gate against another project's memories.
        *count* when omitted it is taken from
        ``scroll.count`` if present, so a single bound collaborator object also
        works. Bootstrap calls this once at each ``server/main.py``
        ``TaskInterceptor`` construction site, where ``memory_service`` is
        already in scope.

        *exists* (task 4808) is an async ``(memory_id, *, project_id) -> bool``
        — in production a wrapper over ``MemoryService.get_memory_by_id``,
        built by ``consolidation_gate.py::closure_exists_probe`` (the shared
        factory ``server/main.py::_wire_closure_collaborators`` and
        ``scripts/check_consolidation_closure.py`` both bind). It is what lets
        the seam derive ``unstamped_live_ids`` from the gate block's inert
        provenance, and it is scoped for the same non-optional reason the
        scroll is. Like *count* it falls back to ``scroll.exists`` when
        omitted, so one bound collaborator object still carries all three.
        When it is not wired the unstamped-member derivation is DORMANT and
        the gate behaves exactly as it did before: without a probe an observed
        id missing from the scroll cannot be told apart from one that was
        absorbed and deleted, and guessing would make every correctly executed
        delete-arm consolidation permanently uncloseable.

        *scroll* stays positional and *count* keeps its position, so existing
        positional callers are untouched.

        Before the call — and in every test that does not configure one — the
        consolidation-closure gate is DORMANT and status transitions proceed
        exactly as before: zero behaviour change, mirroring
        :meth:`set_lifecycle_reset_filer`.
        """
        self._consolidation_scroll = scroll
        self._consolidation_count = count if count is not None else getattr(scroll, 'count', None)
        self._consolidation_exists = (
            exists if exists is not None else getattr(scroll, 'exists', None)
        )

    #: Per-check cap on the consolidation-closure scroll. Mirrors the
    #: `consolidate_memories` topic-members listing: a single Qdrant scroll,
    #: capped, with truncation DISCLOSED rather than silently swallowed.
    _CONSOLIDATION_SCROLL_LIMIT = 200

    async def _consolidation_closure_error(
        self, task_id: str, before: Any, project_id: str
    ) -> dict | None:
        """Refuse a ``done`` transition on a consolidation gate whose cluster
        is not in the Option-C end state (task 3112, Defect 2).

        Returns ``None`` — proceed — when the gate is dormant (no scroll wired,
        no gate marker, not a gate) or when the live cluster checks out.

        FAIL-CLOSED. Any exception from the scroll becomes a REFUSAL, never a
        pass: ``get_memories_by_metadata`` propagates a read ``TimeoutError``
        rather than returning ``[]``, so an unreadable store is reachable, and
        a gate whose entire job is refuting a false closure claim must not pass
        when it cannot see (INV-3).

        COST ORDERING copies the landed op: count first, scroll only on a
        non-zero count, and disclose truncation — so the common path is cheap
        and a capped scroll never reads as complete.

        UNSTAMPED MEMBERS (task 4808). The seam also derives
        ``unstamped_live_ids`` from the gate block's inert provenance, via
        ``consolidation_gate.py::resolve_unstamped_live_ids``. This is the ONE
        thing provenance may contribute, and it can only ever ADD a refusal —
        never grant a pass — which is the design statement
        ``consolidation_gate.py::build_consolidation_gate_task`` already makes
        about the enumeration it writes. The derivation sits INSIDE the
        fail-closed ``try`` below on purpose: a probe timeout then becomes the
        same refusal an unreadable scroll already produces, with no new policy
        and no second decision to keep in sync.
        """
        scroll = self._consolidation_scroll
        if scroll is None:
            return None
        meta = extract_metadata_dict(
            before.get('metadata') if isinstance(before, dict) else None,
            source='TaskInterceptor._consolidation_closure_error',
        )
        if not meta or meta.get('operational_mode') != 'gate':
            return None
        block = meta.get(GATE_METADATA_KEY)
        if not isinstance(block, dict):
            # Task 4808, the SECOND gap. `operational_mode == 'gate'` is a
            # GENERIC human-gate marker, so a block-less gate cannot be
            # refused — that would brick the 123 measured gates that
            # legitimately carry no block. But a gate that hand-rolled its own
            # member list under `memory_ids`/`related_memory_ids` is very
            # likely a consolidation gate the seam simply cannot see, so it is
            # FLAGGED rather than silently skipped. See
            # `consolidation_gate.py::handrolled_member_enumeration` for the
            # measured basis and the flag-don't-refuse decision.
            handrolled = handrolled_member_enumeration(meta)
            if handrolled is not None:
                key, ids = handrolled
                logger.warning(
                    'task=%s enumerates cluster members under `metadata.%s` '
                    '(%s) but carries no `%s` block, so the consolidation '
                    'gate is DORMANT for it and this `done` transition '
                    'closes it unchecked. File it through '
                    '`build_consolidation_gate_task` to arm the gate.',
                    task_id,
                    key,
                    ', '.join(str(i) for i in ids),
                    GATE_METADATA_KEY,
                )
            return None
        topic = block.get('topic')
        if not isinstance(topic, str) or not topic:
            # A gate whose topic is missing/malformed can never be corroborated,
            # so it cannot be closed — the same direction as an unreadable store.
            return _consolidation_not_closed_error(
                task_id,
                topic='',
                reasons=[
                    {
                        'code': 'gate_topic_missing',
                        'ids': [],
                        'detail': (
                            f'The {GATE_METADATA_KEY} block carries no usable '
                            '`topic`, so the live cluster cannot be located.'
                        ),
                    }
                ],
            )

        filters = {'topic': topic}
        limit = self._CONSOLIDATION_SCROLL_LIMIT
        # Initialised BEFORE the try so the except path cannot raise
        # UnboundLocalError — a handler that itself raises would convert a
        # fail-closed refusal into a 500. That path forces available=False
        # anyway, which makes evaluate_closure return `scroll_unavailable`
        # and ignore everything else.
        unstamped: tuple[str, ...] = ()
        try:
            total: int | None = None
            if self._consolidation_count is not None:
                total = await self._consolidation_count(filters, project_id=project_id)
            members = (
                []
                if total == 0
                else list(await scroll(filters, limit=limit, project_id=project_id))
            )
            available = True
            truncated = len(members) >= limit or (
                total is not None and total > len(members)
            )
            if total is None:
                total = len(members)
            unstamped = await resolve_unstamped_live_ids(
                block,
                members=members,
                exists=self._consolidation_exists,
                project_id=project_id,
            )
        except Exception as exc:  # every failure is a refusal
            logger.warning(
                'consolidation closure scroll or probe failed for task=%s '
                'topic=%s: %s; REFUSING the done transition (fail-closed)',
                task_id,
                topic,
                exc,
            )
            members, total, truncated, available = [], None, False, False

        verdict = evaluate_closure(
            block,
            members=members,
            scroll_total=total,
            scroll_truncated=truncated,
            scroll_available=available,
            unstamped_live_ids=unstamped,
        )
        if verdict.closed:
            return None
        return _consolidation_not_closed_error(
            task_id,
            topic=verdict.topic,
            reasons=list(verdict.reasons),
            waived=list(verdict.waived),
            message=verdict.message,
        )

    async def _log_write_op_row(
        self,
        operation: str,
        project_root: str | None,
        params: dict[str, Any],
        *,
        agent_id: str | None,
        causation_id: str | None = None,
        success: bool = True,
        error: str | None = None,
    ) -> str:
        """Mint a ``write_op_id`` and write the Layer-1 intent row for it.

        THE single writer of that row. :meth:`_journal_around` calls it and
        reuses the returned id for its ``backend_op`` rows; a REFUSED done
        write calls it directly with ``success=False`` so the refusal leaves
        exactly the same row shape rather than inventing a second row kind.

        No-ops (but still returns a fresh id) when :meth:`set_write_journal`
        was never called, and swallows-and-debug-logs a journal failure — the
        audit trail must never be able to fail a write.
        """
        write_op_id = str(uuid_mod.uuid4())
        ji = self._write_journal
        if ji is not None:
            try:
                await ji.log_write_op(
                    write_op_id=write_op_id,
                    causation_id=causation_id,
                    operation=operation,
                    project_id=resolve_project_id(project_root) if project_root else None,
                    agent_id=agent_id,
                    params=params,
                    success=success,
                    error=error,
                )
            except Exception:
                logger.debug('write_journal: log_write_op failed', exc_info=True)
        return write_op_id

    async def _journal_creation_outcome(
        self,
        *,
        project_root: str | None,
        status: str,
        task_id: str | None,
        attribution: CreationAttribution,
        ticket_id: str | None,
        path: str,
    ) -> None:
        """Write the creation-journal row for one curator or planning-mode outcome.

        No row unless the outcome minted or folded into a task
        (:func:`creation_operation_for`) and names it. Inherits
        :meth:`_log_write_op_row`'s never-fail-the-write contract.
        """
        operation = creation_operation_for(status)
        if operation is None or not task_id:
            return
        await self._log_write_op_row(
            operation,
            project_root,
            {'task_id': str(task_id), 'ticket_id': ticket_id, 'path': path},
            agent_id=attribution.agent_id,
            causation_id=attribution.causation_id,
        )

    async def _journal_around(
        self,
        operation: str,
        project_root: str | None,
        params: dict[str, Any],
        body,
        *,
        agent_id: str | None = 'task-interceptor',
    ) -> Any:
        """Wrap *body* (an awaitable) with write_op + backend_op journaling.

        Logs a ``write_op`` row before awaiting (so cancelled/failed writes
        still leave an intent record) and a ``backend_op`` row on success
        or failure with ``backend=`` resolved from the configured task
        backend.

        ``agent_id`` defaults to the historical ``'task-interceptor'``
        literal, so every call site that omits it is byte-identical. The done
        write passes the RESOLVED CALLER instead (task 5241) — including an
        explicit ``None``, which needs no sentinel because "the caller
        supplied no identity" is itself the fact worth recording.

        No-ops when :meth:`set_write_journal` was never called.
        """
        ji = self._write_journal
        backend_label = _resolve_backend_label(self.taskmaster)
        write_op_id = await self._log_write_op_row(
            operation, project_root, params, agent_id=agent_id,
        )
        try:
            result = await body
        except BaseException as exc:
            if ji is not None:
                try:
                    await ji.log_backend_op(
                        write_op_id=write_op_id,
                        backend=backend_label,
                        operation=operation,
                        payload=params,
                        success=False,
                        error=str(exc)[:500],
                    )
                except Exception:
                    logger.debug(
                        'write_journal: log_backend_op (error path) failed',
                        exc_info=True,
                    )
            raise
        if ji is not None:
            try:
                summary = str(result)[:500] if result is not None else None
                await ji.log_backend_op(
                    write_op_id=write_op_id,
                    backend=backend_label,
                    operation=operation,
                    payload=params,
                    result_summary=summary,
                    success=True,
                )
            except Exception:
                logger.debug(
                    'write_journal: log_backend_op (success path) failed',
                    exc_info=True,
                )
        return result

    async def _ensure_taskmaster(self) -> TaskBackendProtocol:
        """Return a connected task backend, or raise with a structured error."""
        if self.taskmaster is None:
            raise RuntimeError('Taskmaster is not configured.')
        await self.taskmaster.ensure_connected()
        return self.taskmaster

    async def _backlog_gate(self, project_root: str) -> dict | None:
        """WP-D guard. Returns a structured error dict if the policy rejects;
        otherwise ``None`` and the caller proceeds.
        """
        if self._backlog_policy is None:
            return None
        project_id = resolve_project_id(project_root)
        verdict = await self._backlog_policy.check(project_id, project_root)
        if verdict.is_rejection:
            return verdict.to_error_dict()
        return None

    def _make_event(
        self, event_type: EventType, project_root: str, payload: dict
    ) -> ReconciliationEvent:
        payload = {**payload, '_project_root': project_root}
        return ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=event_type,
            source=EventSource.agent,
            project_id=resolve_project_id(project_root),
            timestamp=datetime.now(UTC),
            payload=payload,
        )

    async def _journal(self, event: ReconciliationEvent) -> None:
        """Hand off an event for persistence.

        WP-B: when a fire-and-forget ``EventQueue`` is configured, enqueue
        synchronously and return immediately — the MCP hot path never
        awaits SQLite. Without a queue (legacy / test setups), fall back
        to an inline ``buffer.push``.
        """
        if self.event_queue is not None:
            self.event_queue.enqueue(event)
            return
        # Legacy inline push (no queue wired) — tests and degraded setups.
        buffer = self.buffer
        await buffer.push(event)

    async def _advise_text_amendment(
        self,
        task_id: str,
        project_root: str,
        written: Mapping[str, Any],
        fields_changed: Sequence[str],
        *,
        writer_source: AmendmentWriter,
        agent_id: str | None,
    ) -> AmendmentAdvisory | None:
        advisory = amendment_advisory(task_id, written.get('updated_task'), fields_changed)
        if advisory is None:
            return None
        try:
            await self._journal(
                self._make_event(
                    EventType.task_text_amended,
                    project_root,
                    {**advisory, 'writer_source': writer_source.value, 'agent_id': agent_id},
                )
            )
        except Exception:
            logger.warning(
                'task_text_amended: journalling the amendment of task %s by %s failed',
                task_id,
                writer_source.value,
                exc_info=True,
            )
        return advisory

    @staticmethod
    def _on_reconciliation_done(task: asyncio.Task) -> None:
        """Callback for fire-and-forget reconciliation tasks."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            logger.error(f'Background reconciliation failed: {exc}')

    async def drain(self) -> None:
        """Await all pending background tasks (commits + reconciliation).

        Call at shutdown or when you need to guarantee all fire-and-forget
        work has completed.
        """
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks)
        logger.info('Draining %d background tasks', len(tasks))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                logger.error('Background task failed during drain: %s', result)

    async def close(self) -> None:
        """Release resources held by the interceptor.

        1. Sets the ``_closed`` flag so ``submit_task`` rejects new work.
        2. Cancels and awaits the curator worker task (if running).  Note:
           queued tickets that have not yet been dequeued remain ``pending``
           in the store; the next ``start()`` re-parks those that were ever
           deferred and marks the rest ``failed/server_restart``.  Parked
           (``awaiting_curation``) rows are untouched.  In-flight callers
           waiting in ``resolve_ticket`` are woken immediately (step 3) so
           they do not hang indefinitely.
        3. Signals all registered ``_ticket_events`` so any ``resolve_ticket``
           callers blocked on ``event.wait()`` re-read the ticket row; one
           still ``pending`` answers ``pending/wait_interrupted``, or
           ``store_unavailable`` once the store is closed.
        4. Drains any remaining fire-and-forget background tasks.
        5. Closes the :class:`TaskCurator`'s Qdrant connection.
        6. Closes the :class:`TicketStore`'s SQLite connection.

        Idempotent: safe to call multiple times.
        """
        # Set closed first so submit_task rejects new tickets before we cancel
        # the worker — prevents a TOCTOU race between close() and submit_task().
        self._closed = True

        # Cancel all per-project curator workers so they stop blocking on
        # curator.curate_prepared().  Gather all tasks regardless of done-state so we
        # can detect any task that raised unexpectedly.
        running_workers = [t for t in self._worker_tasks.values() if not t.done()]
        for t in running_workers:
            t.cancel()
        if running_workers:
            await asyncio.gather(*running_workers, return_exceptions=True)

        # Wake all resolve_ticket callers that are waiting on an event so they
        # don't block forever after the worker has been cancelled.  They re-read
        # the row and answer it open (pending/wait_interrupted) if still pending.
        for events in list(self._ticket_events.values()):
            for event in events:
                event.set()

        await self.drain()
        if self._curator is not None:
            await self._curator.close()
            self._curator = None

        if self._ticket_store is not None:
            await self._ticket_store.close()

    async def start(self) -> None:
        """Initialise runtime state after construction.

        Call exactly once after constructing the interceptor and before
        accepting submit_task traffic.  Guarded by an ``_started`` flag so a
        second invocation is a true no-op — without the guard,
        ``flush_pending_on_startup`` would flip any in-flight tickets (rows
        submitted by the current run but not yet resolved by the worker) to
        ``failed/server_restart`` and corrupt their waiters.

        Performs ``flush_pending_on_startup``: a ``pending`` ticket left from a
        previous server run is re-parked ``awaiting_curation`` if it was ever
        deferred and marked ``failed/server_restart`` otherwise, and every
        parked ticket is made due now for the ticket janitor's next drain.

        If no ``ticket_store`` is wired in, this is a no-op.
        """
        if self._started:
            return
        self._started = True
        if self._ticket_store is None:
            return
        flushed = await self._ticket_store.flush_pending_on_startup()
        if flushed:
            logger.warning('start(): flushed %d orphaned pending ticket(s) from prior run', flushed)

    # ── Status transitions (with targeted reconciliation) ──────────────

    async def set_task_status(
        self,
        task_id: str,
        status: str,
        project_root: str,
        tag: str | None = None,
        done_provenance: dict | None = None,
        reopen_reason: str | None = None,
        *,
        claimant_run_id: str | None = _UNSET,  # type: ignore[assignment]
        heartbeat_at: str | None = _UNSET,  # type: ignore[assignment]
        agent_id: str | None = None,
        client_op_id: str | None = None,
        deferral: dict | None = None,
        expected_stamped_at: str | None = None,
        restamp_only: bool = False,
        scope: StatusWriteScope = StatusWriteScope.STATUS,
        release_holder: bool = False,
    ) -> dict:
        """Proxy to Taskmaster, then fire-and-forget targeted reconciliation if triggered.

        ``task_id`` may be a single id (``"12"``) or a comma-separated list
        (``"12,13,14"``). CSV input runs each id through the same gates
        independently and returns ``{'success': bool, 'results': [...]}``;
        single-id input returns the raw per-id result dict for backwards
        compatibility.

        ``claimant_run_id``/``heartbeat_at`` (task 2182) are forwarded to the
        backend's ``set_task_status`` only when explicitly supplied — the
        default ``_UNSET`` keeps the backend call byte-identical to today's,
        so every existing caller is unaffected. Purely a pass-through: no
        gate logic, event payload, or reconciliation behavior is added here.

        ``agent_id`` (task 2175/rho1b) classifies the caller into an
        :class:`~shared.task_transitions.ActorClass` for the transition-
        legality gate in ``_apply_status_transition``. Keyword-optional and
        forwarded per-id through the CSV loop so a comma-separated call is
        classified identically to a single-id call; every existing internal
        caller omits it and is unaffected (``None`` -> HUMAN, safe-open).

        ``client_op_id`` is an optional client idempotency key (task 2712): on a
        retry with a recorded key the replay below returns the prior outcome
        (whole-call, covering both the CSV and single-id branches) and skips the
        transition. It is NOT threaded into ``_apply_status_transition`` — dedup
        is a public-method concern only. Absent a key behavior is unchanged.

        ``deferral``, ``expected_stamped_at`` and ``restamp_only`` are the
        metadata.deferral arguments of the MCP tool; ``scope`` is internal,
        passed only by ``commit_planning``. ``deferral_gate`` decides them:
        its row-independent checks run once here, before the write lock.

        ``release_holder`` lets a follow-up holder leave ``pending`` for a settled status
        (:func:`fused_memory.middleware.followup_hold.protected_status`); it is ignored on any
        other task.
        """
        if (hit := await self._idempotency_replay(client_op_id)) is not None:
            return hit
        if err := await self._backlog_gate(project_root):
            return err
        tm = await self._ensure_taskmaster()
        deferral_call = await deferral_gate.corroborate(
            task_id=task_id,
            status=status,
            raw_deferral=deferral,
            expected_stamped_at=expected_stamped_at,
            restamp_only=restamp_only,
            scope=scope,
            read_task=lambda carrier_id: tm.get_task(carrier_id, project_root, tag),
            proc_root=self._proc_root,
            now=datetime.now(UTC),
        )
        if isinstance(deferral_call, deferral_gate.DeferralInvalidRefusal):
            return await self._journal_deferral_refusal(
                deferral_call,
                project_root,
                {'task_id': task_id, 'status': status, 'tag': tag},
                agent_id,
            )

        if ',' in task_id:
            ids = [t.strip() for t in task_id.split(',') if t.strip()]
            results: list[dict] = []
            # One `metadata.pending_since` clock for the whole batch (task
            # 3816, PRD §C1 invariants / rule 5). A CSV flip -- what
            # `commit_planning` issues -- is ONE atomic release, so it must
            # read as one instant: per-id clock reads drift by tens of ms
            # across a batch of gated transactions, and under the scheduler's
            # age term that spread is a real score delta, enough to order the
            # batch by commit sequence when intra-batch order is required to
            # fall through to CPM and then numeric id. `task_timestamp_now` is
            # the store's PUBLIC clock and its docstring carries the format
            # contract; this module's own `datetime.now(UTC).isoformat()`
            # helper is deliberately NOT interchangeable with it.
            batch_pending_since = (
                task_timestamp_now() if status == TaskStatus.PENDING else None
            )
            for tid in ids:
                per_result = await self._apply_status_transition(
                    task_id=tid,
                    status=status,
                    project_root=project_root,
                    tag=tag,
                    done_provenance=done_provenance,
                    reopen_reason=reopen_reason,
                    claimant_run_id=claimant_run_id,
                    heartbeat_at=heartbeat_at,
                    agent_id=agent_id,
                    pending_since_now=batch_pending_since,
                    deferral_call=deferral_call,
                    release_holder=release_holder,
                )
                results.append({'task_id': tid, 'result': per_result})
            all_ok = all(
                isinstance(r.get('result'), dict) and r['result'].get('error') is None
                for r in results
            )
            csv_result = {'success': all_ok, 'results': results}
            await self._idempotency_record(client_op_id, 'set_task_status', csv_result)
            return csv_result

        result = await self._apply_status_transition(
            task_id=task_id,
            status=status,
            project_root=project_root,
            tag=tag,
            done_provenance=done_provenance,
            reopen_reason=reopen_reason,
            claimant_run_id=claimant_run_id,
            heartbeat_at=heartbeat_at,
            agent_id=agent_id,
            deferral_call=deferral_call,
            release_holder=release_holder,
        )
        await self._idempotency_record(client_op_id, 'set_task_status', result)
        return result

    async def _journal_deferral_refusal(
        self,
        refusal: deferral_gate.GateRefusal,
        project_root: str,
        params: dict[str, Any],
        agent_id: str | None,
    ) -> dict:
        """Journal a deferral refusal as a ``success=False`` row and return its wire dict."""
        await self._log_write_op_row(
            'set_task_status',
            project_root,
            params,
            agent_id=agent_id,
            success=False,
            error=refusal.journal_text(),
        )
        return refusal.to_error_dict()

    async def _apply_status_transition(
        self,
        *,
        task_id: str,
        status: str,
        project_root: str,
        tag: str | None,
        done_provenance: dict | None,
        reopen_reason: str | None,
        claimant_run_id: str | None = _UNSET,  # type: ignore[assignment]
        heartbeat_at: str | None = _UNSET,  # type: ignore[assignment]
        agent_id: str | None = None,
        pending_since_now: str | None = None,
        deferral_call: deferral_gate.DeferralCall,
        release_holder: bool = False,
    ) -> dict:
        """Single-id status transition with all gates + event emission.

        Extracted so the public ``set_task_status`` can loop over CSV ids
        and apply the gates per-id. Holds the write lock across
        read→check→write, emits the event outside the lock.

        ``pending_since_now`` is a pure pass-through to the backend's wait-
        anchor stamp (task 3816): the CSV branch above supplies one value for
        a whole batch, and the single-id branch leaves it ``None`` so the
        backend computes its own clock, exactly as before. No gate logic,
        event payload, or reconciliation behaviour keys on it.
        """
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        resolved_provenance: dict | None = None
        resolved_reopen_reason: str | None = None
        # Task 2649: reopen_*/done_provenance audit fields accumulate here
        # instead of being persisted via separate stamp_audit_metadata calls.
        # When non-empty at write time, the write goes through the single
        # atomic tm.set_status_and_stamp_audit instead of plain
        # tm.set_task_status — see _do_set_task_status_write below.
        audit_fields: dict[str, Any] = {}
        # Task 2624: computed once and reused both by the recon_write_policy
        # gate below and by the lifecycle-reset guard around the write
        # further down, so the two stay in agreement on what counts as a
        # recon-stage caller.
        is_recon_stage_write = isinstance(agent_id, str) and agent_id.startswith('recon-stage-')
        async with self._write_lock(project_id):
            # 1. Get before-state
            before = await tm.get_task(task_id, project_root, tag)

            # 2. Same-status guard: no-op if nothing changed. A done->done
            # call that supplies a non-empty done_provenance is routed to
            # the sanctioned same-status repair (task 2401) instead of the
            # plain no-op — see _repair_done_provenance_same_status. This is
            # the only way to correct a legacy done_provenance blob (e.g.
            # missing the now-required `kind`) on a task that is already
            # `done`, since a fresh done transition never reaches the normal
            # done-provenance persist (2b, below) when old_status == status.
            old_status = _extract_status(before)

            # W5-ζ ReconWritePolicy: only consulted for recon-stage callers.
            # Reuses old_status (already read above under the lock) rather
            # than issuing a second get_task. snapshot_token is always None
            # here — not an oversight: set_task_status carries no metadata
            # payload to source a snapshot token from, so gate 3
            # (stale-snapshot) is reachable only via update_task in
            # practice, even though check()'s gate 3 itself is op-agnostic.
            #
            # check() is a coroutine function and is awaited DIRECTLY (task
            # 3778). It used to be dispatched via asyncio.to_thread, because
            # gate 2 (live workflow) called is_workflow_live_for_task, which
            # shelled out to git synchronously (up to _GIT_TIMEOUT seconds per
            # git call); this whole branch runs under _write_lock, so an inline
            # call would have both blocked the event loop and held this
            # project's write lock for however long git took — stalling every
            # other write to the project. That offload is now INTRINSIC rather
            # than bolted on here: the detector's git probes await
            # shared.git_async.run_git, and check() offloads its one remaining
            # blocking call (the corroboration verdict's two on-disk reads) via
            # its own asyncio.to_thread. The lock's ordering guarantee is
            # unchanged — this coroutine still holds it across the await — and
            # the event loop is free to service other work meanwhile.
            #
            # Wrapping a coroutine function in asyncio.to_thread would now be a
            # BUG, not merely redundant: the worker thread would return an
            # un-awaited coroutine object, `verdict.is_rejection` would raise
            # AttributeError, and every gate would stop rejecting. The sibling
            # call site in update_task (further down this module) was already
            # inline and is likewise a plain await now, so the two are
            # symmetric for the first time.
            #
            # task_metadata (task 3751) comes off the SAME `before` snapshot
            # as old_status, so the metadata and live_status the gate sees can
            # never disagree, and no second get_task is issued. The RAW value
            # is forwarded deliberately: check() owns the coercion (via
            # _coerce_metadata_dict), so a dict, a JSON-object string, a
            # malformed blob, or an absent key all degrade to
            # task_kind=None / pure_gate=False — fail-safe TOWARD live. What
            # the forwarding enables at gate 2 is live_workflow_detector's
            # task_kind-scoped rules: rule 2 (blocked + deterministic, task
            # 2067), rule 3 (blocked + normal + bare, task 2409), rule 5
            # (pending + deterministic + pure gate, task 3751) and rule 6
            # (pending + normal + awaiting a dependency, task 8330). Only
            # rules 5 and 6 change gate 2's verdict — rule 3 already fired there
            # on the previous implicit task_kind=None, and rule 2's extra
            # coverage is masked because gate 2 reads is_live, which ORs in
            # the per-task worktree/commit evidence. See check()'s Gate 2
            # docstring for the full no-widening argument and the tests
            # pinning it.
            #
            # task_snapshot (task 2964) is that SAME `before` dict — not a
            # second read. old_status, task_metadata and the claimant fields
            # the corroboration gate needs (`claimant_run_id`/`heartbeat_at`,
            # the same top-level pair live_task_write_guard.has_live_claimant
            # (before) consumes further down this method) therefore all come
            # from one snapshot taken under _write_lock, so they can never
            # disagree, and no extra get_task is issued. It is passed as a
            # SEPARATE kwarg from task_metadata because those two claimant
            # fields live at the task's top level, not inside `metadata` — see
            # check()'s Gate 2 docstring. The corroboration assembly performs
            # two more blocking on-disk reads (scheduler_state.json and
            # orchestrator.lock); check() owns their asyncio.to_thread offload
            # (task 3778) rather than re-blocking the event loop, which is why
            # the verdict is computed inside check() rather than here. What it
            # unlocks is the detector's in-progress corroboration gate (task
            # 2963): an in-progress task killed by a fleet redeploy, whose
            # lingering worktree registration and freshly re-acquired
            # project-wide lock both still assert liveness with no recent
            # commit, is now downgraded here exactly as the render-time
            # Live-Workflow Signals section already downgrades it — closing
            # the task 599/600 Gate-2-vs-renderer divergence (5 consecutive
            # guard rejections, run dbfa3df8-0d7d-40e6-bc4a-bc30cce38228).
            #
            # The other check() call site — update_task's, further down this
            # module — is deliberately NOT given a task_snapshot: gate 2 fires
            # only for op == 'set_task_status', so the kwarg would be inert
            # there and would only buy that path two pointless disk reads.
            if is_recon_stage_write:
                # is_recon_stage_write already guarantees this (it's defined
                # as `isinstance(agent_id, str) and ...`); re-asserted here
                # only to keep pyright's narrowing in sync with the hoisted
                # boolean, matching the recon_write_policy.check(agent_id: str)
                # signature below.
                assert isinstance(agent_id, str)
                # Read under the same _write_lock as `before`, so no interceptor write
                # can move a dependency before the status write; see check()'s Gate 2.
                dependency_statuses = await recon_write_policy.read_dependency_statuses(
                    tm, before, project_root=project_root, tag=tag,
                )
                verdict = await recon_write_policy.check(
                    'set_task_status',
                    task_id=task_id,
                    project_root=project_root,
                    agent_id=agent_id,
                    target_status=status,
                    live_status=old_status,
                    snapshot_token=None,
                    task_metadata=before.get('metadata') if isinstance(before, dict) else None,
                    task_snapshot=before if isinstance(before, dict) else None,
                    dependency_statuses=dependency_statuses,
                    max_worktree_age_hours=(
                        self._config.reconciliation.live_workflow_max_worktree_age_hours
                        if self._config is not None
                        else DEFAULT_MAX_WORKTREE_AGE_HOURS
                    ),
                )
                if verdict.is_rejection:
                    return verdict.to_error_dict()

            # Task 5241: ONE params dict and ONE journal identity for every
            # write_op row this method writes — the accepted write, the
            # refused-provenance row, and the same-status repair row — so
            # those three can never disagree about what was asked or who
            # asked. Both extras are scoped to a DONE write: a non-done row's
            # params and agent_id stay byte-identical to their pre-5241
            # shape, so no existing consumer of the 'task-interceptor'
            # literal changes meaning.
            _journal_params: dict[str, Any] = {
                'task_id': task_id,
                'status': status,
                'tag': tag,
            }
            _journal_agent_id = 'task-interceptor'
            if status == 'done':
                _journal_params['done_provenance_kind'] = provenance_kind(done_provenance)
                _journal_agent_id = agent_id

            stored_metadata = before.get('metadata') if isinstance(before, dict) else None

            if status == old_status:
                same_status = deferral_gate.plan_same_status(
                    status=status,
                    stored_metadata=stored_metadata,
                    call=deferral_call,
                    task_id=task_id,
                    agent_id=agent_id,
                )
                unchanged: dict[str, Any] | None = None
                match same_status:
                    case deferral_gate.Restamp():
                        unchanged = await self._apply_restamp(
                            tm,
                            task_id=task_id,
                            project_root=project_root,
                            tag=tag,
                            restamp=same_status,
                            journal_params=_journal_params,
                            journal_agent_id=_journal_agent_id,
                        )
                    case deferral_gate.NoWrite():
                        pass
                    case refusal:
                        return await self._journal_deferral_refusal(
                            refusal, project_root, _journal_params, agent_id,
                        )
                if unchanged is None and status == 'done' and done_provenance:
                    repair = await _repair_done_provenance_same_status(
                        tm,
                        task_id,
                        done_provenance,
                        project_root,
                        tag,
                        is_recon_stage=is_recon_stage_write,
                        agent_id=agent_id,
                        config=self._config,
                        git_runner=self._git_runner,
                        stamp_clock=self._provenance_stamp_clock,
                    )
                    # This seam had NO journal row at all before 5241: a
                    # repair of an already-`done` task was invisible to the
                    # audit trail, which is exactly where a hand-passed blob
                    # would go to get re-stamped. Classified with the shared
                    # `interceptor_write_succeeded` rather than a hand-rolled
                    # `'error' in result` check, so the journal agrees with
                    # every other internal consumer about what counts as a
                    # successful write.
                    await self._log_write_op_row(
                        'set_task_status',
                        project_root,
                        _journal_params,
                        agent_id=_journal_agent_id,
                        success=interceptor_write_succeeded(repair),
                        error=_journal_error_text(repair),
                    )
                    unchanged = dict(repair)
                return await self._repeat_release(
                    tm, project_root, task_id, before,
                    status=status, release_holder=release_holder,
                    result=unchanged if unchanged is not None else {'success': True, 'no_op': True, 'task_id': task_id},
                )

            if (protection := protected_status(before, status, release_holder=release_holder)) is not None:
                return await self._refuse_holder_write(
                    tm, project_root, holder_id=task_id, protection=protection, attempted_status=status,
                )

            # 2a-pre. Bulk-reset circuit-breaker (task 918, refined task 1016):
            # observe the attempt before the terminal-exit gate so the guard
            # catches reversal patterns regardless of whether individual attempts
            # carry a reopen_reason.  The 2026-04 bulk resets DID carry
            # reopen_reason — the guard fires on the *pattern*, not the per-id
            # legitimacy check.
            #
            # Split-counter design (task 1016): the two reversal kinds
            # (done→pending and in-progress→pending) are tracked against
            # independent thresholds, so a legitimate startup stranded-task
            # reconcile (e.g. the 2026-04-24 reify incident,
            # esc-bulk-reset-reify-2026-04-24T070944_6456580000: 27
            # in-progress→pending reversals in ~2 s) does not trip the
            # done→pending counter, which is tuned to catch data-loss patterns
            # (task 918, default threshold 10/60 s).  The in-progress→pending
            # counter has a higher default (100/60 s) to allow large startup
            # reconciles while still catching pathological runaways.
            #
            # Trade-off: placing the guard BEFORE the terminal-exit gate means
            # that done→pending attempts *without* a reopen_reason also consume
            # window slots, even though the terminal-exit gate below would
            # reject them anyway.  In a pathological burst of unauthorised
            # (no-reopen_reason) done→pending attempts, the guard will trip and
            # emit an escalation even though no actual reversals were allowed.
            # This is intentional: the *attempt pattern* is the signal.
            # False-positive trips from such bursts are acceptable because
            # (a) the escalation text names the affected task IDs so a steward
            # can distinguish legitimate from illegitimate reversals, and
            # (b) the guard's primary goal is limiting blast radius, not
            # distinguishing authorised from unauthorised reversals.
            #
            # IMPORTANT: This block MUST remain outside (before) the
            # ``if old_status in TERMINAL_STATUSES:`` check below.  Moving it
            # inside that branch would leave in-progress→pending reversals
            # (which are non-terminal and bypass that gate entirely) completely
            # unguarded.  The guard's _reversal_kind classifier handles its own
            # filtering; the interceptor must not pre-filter by old_status.
            if self._bulk_reset_guard is not None:
                # Lock-order contract: see BulkResetGuard.observe_attempt —
                # guard-global lock acquired under per-project write_lock, never the reverse.
                _brg_verdict = await self._bulk_reset_guard.observe_attempt(
                    project_id=project_id,
                    task_id=task_id,
                    old_status=old_status,
                    new_status=status,
                    project_root=project_root,
                )
                if _brg_verdict.is_rejection:
                    return _brg_verdict.to_error_dict()

            # 2a. Terminal-exit gate: reject done→non-done and cancelled→non-done
            # unless a non-empty reopen_reason is provided. Moves the terminal
            # FSM server-side so two independent writers (scheduler + steward)
            # can no longer race past a stale client cache.
            if old_status in TERMINAL_STATUSES:
                reason = (reopen_reason or '').strip()
                if not reason:
                    return _terminal_exit_error(task_id, old_status, status)
                resolved_reopen_reason = reason
                # reopen_* are WRITE-AUTHORITY audit fields. Accumulated here
                # rather than persisted immediately: task 2649 merges them
                # into metadata AND updates the status column in ONE atomic
                # tm.set_status_and_stamp_audit call at write time (below)
                # instead of a separate stamp_audit_metadata commit — the
                # pre-2649 two-commit split left a window where an observer
                # could see reopen_* applied but the status column
                # unchanged. update_task remains unusable for this: when a
                # task is reopened out of a TERMINAL_STATUS it may carry a
                # metadata.done_provenance stamped when it was marked done,
                # and update_task unconditionally rejects any
                # metadata.done_provenance (SqliteTaskBackend floor, task
                # C1). The atomic writer does its own fresh-read
                # read-modify-write merge under the write-lock, preserving
                # every sibling key (memory_hints / files / external_deps /
                # done_provenance), so we pass only the reopen_* fields.
                audit_fields['reopen_reason'] = reason
                audit_fields['reopen_from'] = old_status
                audit_fields['reopen_at'] = datetime.now(UTC).isoformat()

            # 2b. Done-provenance gate: authorize the caller, parse
            # done_provenance and ancestor-check any commit first, so the
            # verified result can decide whether the phantom-done gate also
            # needs to fire.
            #
            # 2c. Phantom-done gate: refuse when metadata.files lists paths
            # absent at project_root. Skipped when 2b's resolved provenance
            # vouches for the work some other way (_provenance_vouches_for_files):
            # a kind in ``DoneProvenance.COMMIT_REQUIRED_KINDS`` with a verified
            # commit, since the architect's plan can include files that get
            # squashed/refactored away before merge and the ancestor-checked
            # commit already vouches that the work is on main; or a kind in
            # ``DoneProvenance.DECLARED_FILES_EXEMPT_KINDS``, whose close cites
            # a resolved gate escalation rather than delivered files (task
            # 11685). Defense for non-workflow callers (no provenance / any
            # other commitless kind) preserves the original gate behaviour.
            if status == 'done':
                validation_err, resolved_provenance = await validate_done_provenance(
                    task_id,
                    done_provenance,
                    project_root,
                    require=self._require_done_provenance(),
                    is_recon_stage=is_recon_stage_write,
                    agent_id=agent_id,
                    config=self._config,
                    git_runner=self._git_runner,
                    stamp_clock=self._provenance_stamp_clock,
                )
                if validation_err is not None:
                    # Task 5241: the done-provenance VERDICT is journaled with
                    # the caller — this refusal, and the acceptance below.
                    # SCOPE, deliberately: the other done-write refusals
                    # (terminal-exit, phantom-done, bulk-reset, backlog policy,
                    # pre-done hook) keep their own existing surfaces. PRD C5's
                    # promise is about the PROVENANCE write, which is the one
                    # seam where the caller identity was the missing fact
                    # (incident 5156 recorded 'task-interceptor' and so lost
                    # the caller); widening to six unrelated early returns
                    # would add surface and no new fact.
                    await self._log_write_op_row(
                        'set_task_status',
                        project_root,
                        _journal_params,
                        agent_id=_journal_agent_id,
                        success=False,
                        error=_journal_error_text(validation_err),
                    )
                    return validation_err

                # 2b-bis. Reopen-freshness gate (task 2674, PRD task alpha):
                # refuse (enforce) or warn-census (S4) a done-write that cites
                # commit-bearing evidence dated BEFORE this task's most recent
                # reopen (metadata.reopen_at, stamped atomically by 2a above
                # on a prior write). Must run after validate_done_provenance
                # succeeds (needs the ancestor-checked resolved SHA) and
                # before audit_fields['done_provenance'] is set below, so an
                # accepted stale_evidence_override (S6) mutates
                # resolved_provenance in time to be persisted.
                _reopen_freshness_err = await check_reopen_freshness(
                    task_id,
                    resolved_provenance=resolved_provenance,
                    raw_done_provenance=done_provenance,
                    before=before,
                    project_root=project_root,
                    agent_id=agent_id,
                    is_recon_stage=is_recon_stage_write,
                    mode=self._reject_stale_done_evidence_mode(),
                    git_runner=self._git_runner,
                )
                if _reopen_freshness_err is not None:
                    return _reopen_freshness_err

                if not _provenance_vouches_for_files(resolved_provenance):
                    declared = _extract_metadata_files(before)
                    if declared:
                        missing = _missing_files(project_root, declared)
                        if missing:
                            return _done_gate_error(
                                task_id,
                                declared,
                                missing,
                            )

                if resolved_provenance is not None:
                    # done_provenance is a WRITE-AUTHORITY field: update_task
                    # unconditionally rejects metadata.done_provenance
                    # (SqliteTaskBackend floor, task C1). Accumulated here
                    # rather than persisted immediately — task 2649 merges it
                    # into metadata AND updates the status column in ONE
                    # atomic tm.set_status_and_stamp_audit call at write time
                    # (below), preserving every sibling key (memory_hints /
                    # files / external_deps / reopen_*) via the same
                    # fresh-read read-modify-write merge stamp_audit_metadata
                    # used, so we pass only the field being stamped rather
                    # than a pre-merged blob keyed off the (possibly stale)
                    # ``before`` snapshot.
                    audit_fields['done_provenance'] = resolved_provenance

            # 2d. Pre-done hook gate: invoke a configurable subprocess validator.
            # Runs after all cheap/deterministic gates (same-status guard,
            # bulk-reset, terminal-exit, done-provenance, phantom-done) and
            # before the actual write — only fires on status == 'done'.
            # Non-zero exit refuses the transition (fail-closed).
            # Unconfigured (env var unset or empty) → no-op with zero overhead.
            if status == 'done':
                _hook_err = await _run_hook(task_id, project_root)
                if _hook_err is not None:
                    return _hook_err

            # 2d-bis. Consolidation-closure gate (task 3112). Placed here
            # deliberately: the pre-done hook gate above is the closest
            # existing analogue — likewise status == 'done'-scoped, likewise
            # returning error-dict-or-None — and this must run BEFORE the
            # transition-legality gate and inside the write lock, reusing the
            # `before` snapshot already fetched rather than re-reading.
            #
            # Unconditional when wired AND marked, but dormant by construction
            # otherwise: it only fires for a task carrying operational_mode ==
            # 'gate' AND the x_recon_consolidation_gate block, which only gates
            # filed by build_consolidation_gate_task carry. No task on the
            # current corpus can regress, so there is nothing a warn-mode soak
            # could learn — and a default-off flag would ship the machinery and
            # none of the protection (PRD delta point 2).
            if status == 'done':
                _closure_err = await self._consolidation_closure_error(
                    task_id, before, project_id
                )
                if _closure_err is not None:
                    return _closure_err

            # 2e. Transition-legality gate (Table A, task 2175/rho1b).
            # Classifies the caller into an ActorClass and checks the
            # (old_status, status, actor) triple against the shared transition
            # authority (shared.task_transitions). Runs after every other gate
            # and immediately before the write so old_status/status/actor are
            # all in scope. An out-of-vocabulary old/new status (ValueError
            # from TaskStatus coercion) is a vocabulary rejection — rho1a's
            # job, not this gate's — so it is treated as legal (never brick).
            # reopen mirrors the terminal-exit gate above (2a): a terminal->X
            # write that already cleared that gate (resolved_reopen_reason set)
            # is treated as a legal reopen by the table, not double-flagged.
            # Default (task_status.enforce_transitions=False) is LOG-MODE: an
            # illegal verdict logs a grep-stable WARNING and the write still
            # proceeds. Set True only after the Gamma soak: a typed
            # illegal_transition rejection short-circuits before the write.
            actor = derive_actor_class(agent_id)
            try:
                _legal_transition = is_legal_transition(
                    old_status,
                    status,
                    actor,
                    reopen=(resolved_reopen_reason is not None),
                )
            except ValueError:
                _legal_transition = True
            if not _legal_transition:
                if self._enforce_transitions():
                    return _illegal_transition_error(task_id, old_status, status, str(actor))
                logger.warning(
                    'illegal_transition would-reject %s->%s actor=%s',
                    old_status,
                    status,
                    actor,
                )

            # 2f. The deferral gate runs last, so a refusal's self-correction
            # hint never sends the caller into a gate above that refuses the
            # retry (a terminal exit with no reopen_reason, an illegal edge).
            deferral_write = deferral_gate.plan_status_change(
                old_status=old_status,
                status=status,
                stored_metadata=stored_metadata,
                call=deferral_call,
                task_id=task_id,
                agent_id=agent_id,
            )
            if isinstance(deferral_write, deferral_gate.GateRefusal):
                return await self._journal_deferral_refusal(
                    deferral_write, project_root, _journal_params, agent_id,
                )
            audit_fields.update(deferral_write.audit_fields)

            # 3. Execute status change. Convert the typed DTO to a plain
            # dict so callers can tack on the reconciliation key below.
            # Sits after the same-status no-op (C4-E5) and feeds both writers:
            # a terminal target clears an unsupplied claimant (task 4866).
            claimant_kwargs: dict[str, Any] = _status_write_claimant_kwargs(
                status, claimant_run_id, heartbeat_at,
            )
            claimant_exception = _claimant_exception_entry(
                status, claimant_run_id, agent_id=agent_id, tag=tag,
            )
            if claimant_exception is not None:
                audit_fields['claimant_exception'] = claimant_exception
            # Same tri-state forwarding shape, one more kwarg: omitted unless
            # a batch clock was supplied, so the single-id call stays
            # byte-identical to a pre-3816 one (task 3816).
            claimant_kwargs.update(
                _maybe_kwargs(None, pending_since_now=pending_since_now),
            )

            async def _do_set_task_status_write() -> Any:
                return await self._journal_around(
                    'set_task_status',
                    project_root,
                    _journal_params,
                    _status_write_body(
                        tm, task_id, status, project_root, tag,
                        audit_fields=audit_fields,
                        clear_keys=deferral_write.clear_keys
                        | gate_stamp_lifecycle.terminal_crossing_clear_keys(
                            old_status=old_status,
                            new_status=status,
                            stored_metadata=stored_metadata,
                        ),
                        claimant_kwargs=claimant_kwargs,
                    ),
                    agent_id=_journal_agent_id,
                )

            # Task 2624: code-enforced before/after live-task-write
            # self-check (incident: dark_factory task 2588 un-claim). Only
            # engages for recon-stage writes once a filer is wired
            # (set_lifecycle_reset_filer) — with no filer (the default),
            # this is the pre-existing inline write, byte-identical.
            if is_recon_stage_write and self._lifecycle_reset_filer is not None:
                result: dict[str, Any] = dict(
                    await guarded_recon_task_write(
                        task_id=task_id,
                        project_id=project_id,
                        op='set_task_status',
                        get_task=tm.get_task,
                        do_write=_do_set_task_status_write,
                        file_finding=self._lifecycle_reset_filer,
                        project_root=project_root,
                        tag=tag,
                        before_task=before,
                        requested_status=status,
                        requested_claimant_write='claimant_run_id' in claimant_kwargs,
                        requested_heartbeat_write='heartbeat_at' in claimant_kwargs,
                    )
                )
            else:
                result = dict(await _do_set_task_status_write())
            if interceptor_write_succeeded(result):
                await self._run_promotion(
                    PromotionStage.ON_TRANSITION,
                    lambda: self._promote_on_transition(
                        tm, project_root, task_id, before,
                        old_status=old_status, status=status, release_holder=release_holder,
                    ),
                    project_root=project_root, task_id=task_id, result=result,
                )

        # 4b. False-success propagation guard (task 2649 step-11). The
        # backend read-back verify (steps 3/4) reports a lost/suppressed
        # status write explicitly instead of a fabricated success:
        # {'success': False, 'error': 'status_write_not_persisted', ...}.
        # Short-circuit BEFORE emitting task_status_changed (step 5) and
        # BEFORE firing targeted reconciliation (step 6) so a write that
        # never actually persisted cannot journal a fabricated transition
        # or drive reconciliation into memory/graph for a status change
        # that never happened. Covers both the guarded-recon and plain
        # write branches above, which converge on `result` here. Happy-path
        # SetTaskStatusResult payloads (message/tasks) have no 'success'
        # key, so `result.get('success') is False` is False for them and
        # this check is a no-op.
        if result.get('success') is False and result.get('error') == 'status_write_not_persisted':
            return result

        if (persisted_exception := audit_fields.get('claimant_exception')) is not None:
            logger.warning(
                'claimant_exception: terminal write honoured an explicit claimant — '
                'task_id=%s target_status=%s claimant_run_id=%s agent_id=%s tag=%s stamped_at=%s',
                task_id,
                persisted_exception['target_status'],
                persisted_exception['claimant_run_id'],
                persisted_exception['agent_id'],
                persisted_exception['tag'],
                persisted_exception['stamped_at'],
            )

        # 5. Emit event
        payload: dict[str, Any] = {
            'task_id': task_id,
            'old_status': old_status,
            'new_status': status,
        }
        if resolved_provenance is not None:
            payload['done_provenance'] = resolved_provenance
        if resolved_reopen_reason is not None:
            payload['reopen_reason'] = resolved_reopen_reason
            payload['reopen_from'] = old_status
        payload.update(deferral_write.event_fields)
        result.update(deferral_write.echo)
        event = self._make_event(
            EventType.task_status_changed,
            project_root,
            payload,
        )
        await self._journal(event)

        # 5b. A recurrence carrier completed done mints its successor inline,
        # so the caller's next read sees it (task 4866 r2). The mint takes the
        # project write lock itself, so it stays outside the transition's
        # (non-reentrant) lock.
        if mints_successor(status, before):
            await self._mint_recurrence_successor(
                task_id=task_id,
                project_root=project_root,
                tag=tag,
                project_id=project_id,
            )

        # 5c. A found_on_main close whose files name host-install artifacts
        # files the host half as a pure gate (task 4615). Like 5b, the filing
        # takes the project write lock itself.
        host_paths = unexecuted_host_half(before, resolved_provenance)
        if host_paths and self._file_host_half_successors():
            await self._run_shielded_post_write(
                self._file_host_half_and_journal(
                    task_id=task_id,
                    project_root=project_root,
                    tag=tag,
                    project_id=project_id,
                    host_paths=host_paths,
                ),
                name=f'host-half-successor-{task_id}',
            )

        # 6. Targeted reconciliation for trigger statuses (fire-and-forget)
        if status in self.STATUS_TRIGGERS and self.reconciler:
            task = asyncio.create_task(
                self.reconciler.reconcile_task(
                    task_id=task_id,
                    transition=status,
                    project_id=resolve_project_id(project_root),
                    project_root=project_root,
                    task_before=before,
                    # Threaded so the cancellation-sweep recursion guard in
                    # ``_on_task_cancelled`` can detect its own descendant
                    # writes (reopen_reason starting "parent_cancelled:")
                    # and short-circuit before re-walking the dep-tree.
                    reopen_reason=reopen_reason,
                ),
                name=f'targeted-recon-{task_id}-{status}',
            )
            self._background_tasks.add(task)
            task.add_done_callback(lambda t: self._background_tasks.discard(t))
            task.add_done_callback(self._on_reconciliation_done)
            result['reconciliation'] = {'status': 'async', 'task_id': task_id}

        # 7. Decision 14 across projects, last: it waits on each cited project's write lock, and
        # the transition's own event and reconciliation must not wait with it. A status write
        # leaves metadata alone, so the row read before it names the external deps.
        if (
            interceptor_write_succeeded(result) and starts_waiting(old_status, status)
            and external_dependencies(before)
        ):
            await self._run_promotion(
                PromotionStage.EXTERNAL_DEPENDENCIES,
                lambda: self._promote_external_dependencies_of(tm, project_root, task_id),
                project_root=project_root, task_id=task_id, result=result,
            )

        return result

    async def _apply_restamp(
        self,
        tm: TaskBackendProtocol,
        *,
        task_id: str,
        project_root: str,
        tag: str | None,
        restamp: deferral_gate.Restamp,
        journal_params: dict[str, Any],
        journal_agent_id: str | None,
    ) -> dict:
        """Replace a deferred row's record: not a status change, so no status event,
        transition gate or targeted reconciliation (PRD decision 3)."""
        result = dict(
            await self._journal_around(
                'set_task_status',
                project_root,
                journal_params,
                _status_write_body(
                    tm, task_id, TaskStatus.DEFERRED.value, project_root, tag,
                    audit_fields=restamp.audit_fields,
                    clear_keys=frozenset(),
                    claimant_kwargs={},
                ),
                agent_id=journal_agent_id,
            )
        )
        if result.get('success') is False:
            return result
        await self._journal(
            self._make_event(
                EventType.deferral_restamped,
                project_root,
                {'task_id': task_id, 'old': restamp.old, 'new': restamp.new},
            )
        )
        return {**result, **restamp.echo}

    async def _run_shielded_post_write(self, work: Coroutine[Any, Any, None], *, name: str) -> None:
        """Run *work* after a committed status write, surviving the request's cancellation.

        The status write has already committed, so *work* runs as a tracked
        background task behind ``asyncio.shield``: a cancelled request leaves
        it running to completion, and ``drain()`` awaits it at close, instead
        of silently dropping the write's follow-on.
        """
        task = asyncio.create_task(work, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        await asyncio.shield(task)

    async def _mint_recurrence_successor(
        self, *, task_id: str, project_root: str, tag: str | None, project_id: str,
    ) -> None:
        """Mint a completed carrier's successor link, surviving the request's cancellation."""
        await self._run_shielded_post_write(
            self._mint_and_journal(
                task_id=task_id, project_root=project_root, tag=tag, project_id=project_id,
            ),
            name=f'recurrence-mint-{task_id}',
        )

    async def _file_host_half_and_journal(
        self,
        *,
        task_id: str,
        project_root: str,
        tag: str | None,
        project_id: str,
        host_paths: tuple[str, ...],
    ) -> None:
        outcome = await file_host_half_successor(
            await self._ensure_taskmaster(),
            write_lock=self._write_lock(project_id),
            parent_id=task_id,
            project_root=project_root,
            tag=tag,
            host_paths=host_paths,
        )
        if outcome.kind is HostHalfOutcomeKind.FILED:
            await self._journal(self._make_event(
                EventType.task_created,
                project_root,
                {
                    'operation': 'add_task',
                    'task_id': outcome.successor_id,
                    'source': HOST_HALF_SUCCESSOR_SOURCE,
                    'spawned_from': task_id,
                },
            ))

    async def _mint_and_journal(
        self, *, task_id: str, project_root: str, tag: str | None, project_id: str,
    ) -> None:
        tm = await self._ensure_taskmaster()
        outcome = await mint_successor(
            tm,
            write_lock=self._write_lock(project_id),
            predecessor_id=task_id,
            project_root=project_root,
            tag=tag,
        )
        if outcome.kind is MintOutcomeKind.MINTED:
            await self._journal_minted_successor(
                successor_id=outcome.successor_id,
                predecessor_id=task_id,
                project_root=project_root,
                trigger=MintTrigger.DONE_WRITE,
            )

    async def backfill_followup_holds(self, project_root: str, *, known_roots: Sequence[str]) -> int:
        """Hold the project's pending follow-up stock behind its holder; see ``followup_hold.backfill``."""
        return await backfill(
            await self._ensure_taskmaster(),
            project_root,
            holders=self._followup_holders,
            write_lock=self._write_lock(resolve_project_id(project_root)),
            emit=self.hold_emit(project_root),
            known_roots=known_roots,
        )

    async def repromote_followup_holds(self, project_root: str, *, known_roots: Sequence[str]) -> tuple[int, ...]:
        """One pass of the repromote sweep over *project_root*; see ``followup_hold.repromote``.

        Each failed seed, and a pass that could not read *project_root*, is logged and escalated
        in *project_root*'s queue like a failed trigger promotion, naming the seed or the root; the
        next pass retries.
        """
        tm = await self._ensure_taskmaster()
        swept = await self._run_promotion(
            PromotionStage.REPROMOTE_SWEEP,
            lambda: repromote(
                tm, project_root,
                write_lock=self._write_lock(resolve_project_id(project_root)),
                emit=self.hold_emit(project_root),
                known_roots=known_roots,
            ),
            project_root=project_root, task_id=None,
        )
        if swept is None:
            return ()
        for failure in swept.failures:
            task_id = str(failure.task_id)
            logger.warning(
                'followup promotion (%s) failed for task %s in %s',
                PromotionStage.REPROMOTE_SWEEP, task_id, project_root, exc_info=failure.error,
            )
            await self._file_promotion_failure(
                PromotionStage.REPROMOTE_SWEEP, failure.error, project_root=project_root, task_id=task_id,
            )
        if swept.promoted:
            logger.info('followup repromote sweep promoted %s in %s', list(swept.promoted), project_root)
        return swept.promoted

    async def _run_promotion(
        self,
        stage: PromotionStage,
        promotion: Callable[[], Awaitable[_T]],
        *,
        project_root: str,
        task_id: str | None,
        result: dict[str, Any] | None = None,
        warnings_key: str = 'post_write_warnings',
    ) -> _T | None:
        """Run a follow-up promotion; a failure is noted on *result* and reported, never raised.

        A trigger's write has committed before its promotion runs, so raising would skip its event
        and reconciliation for a write that happened. Every trigger repeats safely: a task already
        promoted is skipped. *task_id* is the task whose trigger this serves, None for the
        repromote sweep. Returns the promotion's value, None when it failed.
        """
        try:
            return await promotion()
        except Exception as exc:
            if result is not None:
                result.setdefault(warnings_key, []).append({'stage': stage.value, 'error': str(exc)})
            logger.warning(
                'followup promotion (%s) failed for task %s in %s', stage, task_id, project_root, exc_info=True,
            )
            await self._file_promotion_failure(stage, exc, project_root=project_root, task_id=task_id)
            return None

    @staticmethod
    async def _file_promotion_failure(
        stage: PromotionStage, error: Exception, *, project_root: str, task_id: str | None,
    ) -> None:
        """File a follow-up promotion that raised to the project's folded escalation."""
        await asyncio.to_thread(
            file_followup_promotion_failure, project_root, stage=stage, task_id=task_id, error=error,
        )

    async def _promote_external_dependencies_of(
        self, tm: TaskBackendProtocol, project_root: str, task_id: str,
    ) -> None:
        """Decision 14 across projects: promote each held task a waiting *task_id* names in ``external_deps``.

        The caller holds no write lock. Each promotion takes the held task's own project lock, so
        two write locks are never held at once, even when a task names its own project. A project
        the server does not know promotes nothing: the scheduler already escalates an
        unresolvable external dependency.
        """
        dependent = ExternalDep(project_id=resolve_project_id(project_root), task_id=str(task_id)).render()
        cited = await external_dependencies_to_promote(tm, project_root, task_id)
        for project_id, held_ids in sorted(cited.items()):
            root = self._prefix_registry.root_for_project(project_id)
            if root is None:
                logger.warning(
                    'followup promotion: task %s names project %s in external_deps, which this server '
                    'does not know; nothing promoted there', dependent, project_id,
                )
                continue
            for held_id in sorted(held_ids):
                async with self._write_lock(resolve_project_id(root)):
                    await promote(
                        tm, root, held_id, by=PromotionCause.DEPENDENT, ref=dependent, emit=self.hold_emit(root),
                    )

    def hold_emit(self, project_root: str) -> HoldEmit:
        """Journal a hold or promotion event for *project_root*; the emitter every ``followup_hold`` call takes."""

        async def emit(event_type: EventType, payload: Mapping[str, object]) -> None:
            await self._journal(self._make_event(event_type, project_root, dict(payload)))

        return emit

    async def _promote_on_transition(
        self,
        tm: TaskBackendProtocol,
        project_root: str,
        task_id: str,
        before: Mapping[str, object],
        *,
        old_status: str | None,
        status: str,
        release_holder: bool,
    ) -> None:
        """Decision 14 at the status chokepoint; the caller holds the write lock and the write landed.

        An explicit release promotes every held follow-up; a landing that starts a task waiting
        (:func:`followup_hold.starts_waiting`) promotes the held tasks it depends on.
        """
        emit = self.hold_emit(project_root)
        if releases_holder(before, status, release_holder=release_holder):
            await release_held(tm, project_root, int(task_id), emit=emit)
        elif starts_waiting(old_status, status):
            await promote_dependencies_of(tm, project_root, int(task_id), emit=emit)

    async def _repeat_release(
        self,
        tm: TaskBackendProtocol,
        project_root: str,
        task_id: str,
        before: Mapping[str, object],
        *,
        status: str,
        release_holder: bool,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """A holder already at a release status: ``release_holder=True`` releases again.

        It promotes whatever is still held, so a release that stopped partway can be finished.
        """
        if interceptor_write_succeeded(result) and releases_holder(before, status, release_holder=release_holder):
            await self._run_promotion(
                PromotionStage.RELEASE_HOLDER,
                lambda: release_held(tm, project_root, int(task_id), emit=self.hold_emit(project_root)),
                project_root=project_root, task_id=task_id, result=result,
            )
        return result

    async def remint_broken_recurrence_chains(self, project_root: str) -> tuple[MintOutcome, ...]:
        """Mint the missing successor of every chain ``recurrence_mint.broken_chains`` finds."""
        tm = await self._ensure_taskmaster()
        write_lock = self._write_lock(resolve_project_id(project_root))
        outcomes: list[MintOutcome] = []
        for chain in await broken_chains(tm, project_root):
            outcome = await remint_broken_chain(
                tm, write_lock=write_lock, chain=chain, project_root=project_root,
            )
            if outcome.kind is MintOutcomeKind.MINTED:
                await self._journal_minted_successor(
                    successor_id=outcome.successor_id,
                    predecessor_id=chain.link_id,
                    project_root=project_root,
                    trigger=MintTrigger.REMINT_SWEEP,
                )
            outcomes.append(outcome)
        return tuple(outcomes)

    async def _journal_minted_successor(
        self,
        *,
        successor_id: str | None,
        predecessor_id: str,
        project_root: str,
        trigger: MintTrigger,
    ) -> None:
        event = self._make_event(
            EventType.task_created,
            project_root,
            {
                'operation': 'add_task',
                'task_id': successor_id,
                'source': RECURRENCE_MINT_SOURCE,
                'minted_from': predecessor_id,
                'trigger': trigger.value,
            },
        )
        await self._journal(event)

    async def _journal_minted_holder(self, project_root: str, holder_id: int) -> None:
        await self._journal(self._make_event(
            EventType.task_created,
            project_root,
            {'operation': 'add_task', 'task_id': str(holder_id), 'source': HOLDER_MINT_SOURCE},
        ))

    # ── Claimant-only writes (no status-FSM gate) ───────────────────────

    async def set_task_claimant(
        self,
        task_id: str,
        project_root: str,
        *,
        claimant_run_id: str | None = _UNSET,  # type: ignore[assignment]
        heartbeat_at: str | None = _UNSET,  # type: ignore[assignment]
        tag: str | None = None,
    ) -> dict:
        """Stamp/refresh/clear claimant_run_id/heartbeat_at without touching status.

        Thin delegate to the backend's dedicated ``set_task_claimant`` (task 2182)
        — mirrors ``get_statuses``: no write-lock, no event emission, no
        reconciliation. Tri-state preserved across the boundary: a string
        stamps the column, explicit ``None`` clears it to NULL (release), and
        the default ``_UNSET`` is omitted from the backend call entirely so
        its own default takes over and the column is left untouched.
        """
        tm = await self._ensure_taskmaster()
        claimant_kwargs: dict[str, Any] = _maybe_kwargs(
            _UNSET, claimant_run_id=claimant_run_id, heartbeat_at=heartbeat_at,
        )
        return await tm.set_task_claimant(
            task_id=task_id, project_root=project_root, tag=tag, **claimant_kwargs,
        )

    # ── Curator helpers ────────────────────────────────────────────────

    async def curator(self) -> TaskCurator | None:
        """The filing curator, so another judge shares its account pool, cost ledger and breaker."""
        return await self._get_curator()

    async def _get_curator(self) -> TaskCurator | None:
        """Lazily construct the task curator gate.

        On first construction, triggers a background backfill check via
        ``_maybe_backfill_corpus()`` so pre-existing tasks are indexed into the
        curator corpus without blocking the caller.

        Returns ``None`` after :meth:`close` to prevent re-creating resources.
        """
        if self._closed:
            return None
        if self._curator is not None:
            return self._curator
        if self._config is None or not self._config.curator.enabled:
            return None
        try:
            from pathlib import Path as _Path

            cwd = None
            project_root: str | None = None
            # Read project_root from our own config; the task backend is not
            # required to expose its own config attribute.
            pr = (
                self._config.taskmaster.project_root
                if self._config and self._config.taskmaster
                else None
            )
            if pr:
                cwd = _Path(pr)
                project_root = str(pr)
            self._curator = TaskCurator(
                config=self._config,
                taskmaster=self.taskmaster,
                cwd=cwd,
                escalator=self._escalator,
                usage_gate=self._usage_gate,
                cost_store=self._cost_store,
            )
            self._curator_construction_error = None
            # Trigger the one-shot backfill check as a background task so the
            # caller is not delayed by the Qdrant count() round-trip.
            if project_root is not None:
                bg = asyncio.create_task(
                    self._maybe_backfill_corpus(self._curator, project_root),
                    name='curator-backfill-check',
                )
                self._background_tasks.add(bg)
                bg.add_done_callback(lambda t: self._background_tasks.discard(t))
                # Ask once whether the curator's backend binary resolves (task
                # 4448) and whether its guard registries load (task 6622).
                # Backgrounded for the same reason as the backfill check: a PATH
                # lookup and registry reads must not delay task creation. The
                # check reports and returns a verdict rather than raising — a
                # curator that fails it still fails open, which is strictly
                # better than the `except Exception` below turning a refusal
                # into a silently absent curator.
                check = asyncio.create_task(
                    self._curator.startup_self_check(
                        resolve_project_id(project_root), project_root,
                    ),
                    name='curator-startup-self-check',
                )
                self._background_tasks.add(check)
                check.add_done_callback(lambda t: self._background_tasks.discard(t))
            return self._curator
        except Exception as exc:
            logger.warning('Failed to create TaskCurator', exc_info=True)
            self._curator_construction_error = exception_summary(exc)
            return None

    def curator_registry_health(self) -> tuple[RegistryHealth, ...]:
        """The curator's guard registry health; ``()`` when no curator exists.

        Never constructs one, so a status read has none of _get_curator's
        side effects.
        """
        if self._curator is None:
            return ()
        return self._curator.registry_health()

    def _curator_unavailable(self) -> CuratorUnavailable:
        """Why ``_get_curator()`` has no curator to hand out right now.

        Disabled-by-config outranks closed: a curator that config switched off
        never judged anything, whether or not the interceptor is closing.
        """
        if self._config is None or not self._config.curator.enabled:
            return CuratorUnavailable(CuratorUnavailableCause.DISABLED)
        if self._closed:
            return CuratorUnavailable(CuratorUnavailableCause.CLOSED)
        if self._curator_construction_error is not None:
            return CuratorUnavailable(
                CuratorUnavailableCause.CONSTRUCTION_FAILED, self._curator_construction_error,
            )
        return CuratorUnavailable(CuratorUnavailableCause.UNKNOWN)

    async def _maybe_backfill_corpus(self, curator: TaskCurator, project_root: str) -> None:
        """Trigger a one-shot background backfill if the collection is empty.

        Called after the curator is constructed (or lazily on first use).
        Checks collection point count via Qdrant. If count is 0 (or the
        collection doesn't exist), fetches the full task tree, flattens it,
        and awaits ``curator.backfill_corpus()`` inline (this method itself
        runs as a background task spawned by ``_get_curator``).

        The ``_backfill_triggered`` flag prevents re-triggering on subsequent
        calls. All failures degrade silently — nothing here must ever block
        task creation.
        """
        if self._backfill_triggered:
            return
        self._backfill_triggered = True

        try:
            project_id = resolve_project_id(project_root)

            # Check whether the collection already has tasks via the public API.
            count = await curator.corpus_count(project_id)

            if count > 0:
                logger.debug(
                    'task_curator: corpus for project %s has %d points — skipping auto-backfill',
                    project_id,
                    count,
                )
                return

            # Fetch the task tree so we can backfill.
            if self.taskmaster is None:
                return
            try:
                tasks_result = await self.taskmaster.get_tasks(project_root)
                flat_tasks = flatten_task_tree(tasks_result)
            except Exception:
                logger.warning(
                    'task_curator: auto-backfill: get_tasks failed',
                    exc_info=True,
                )
                return

            if not flat_tasks:
                return

            try:
                result = await curator.backfill_corpus(flat_tasks, project_id)
                logger.info(
                    'task_curator: auto-backfill complete — upserted=%d skipped=%d errors=%d',
                    result.upserted,
                    result.skipped,
                    result.errors,
                )
            except Exception:
                logger.warning(
                    'task_curator: auto-backfill failed',
                    exc_info=True,
                )

        except Exception:
            logger.warning('task_curator: _maybe_backfill_corpus raised', exc_info=True)

    async def index_committed_tasks(self, tasks: list[dict], project_root: str) -> None:
        """Best-effort write-time indexing seam for ``commit_planning``.

        ``planning_mode`` tasks (see ``_submit_task_planning_mode``) are
        created via ``tm.add_task(status='deferred')`` directly, bypassing
        the ticket/curator record path entirely — they never flow through
        ``_dispatch_ticket_decision``, so ``curator.record_task`` is never
        called for them. ``commit_planning`` calls this method when it flips
        a batch from ``deferred`` to ``pending`` so those tasks become
        visible to ``search_tasks`` immediately, mirroring the indexing the
        normal ticketed path already gets, instead of waiting on the
        one-shot empty-corpus ``_maybe_backfill_corpus`` check.

        ``tasks`` is a list of get_task-shaped dicts (``{id, title,
        description, details, priority, metadata, ...}``). Each is converted
        to a ``CandidateTask`` via :meth:`_build_candidate`; entries with no
        title are skipped (the curator cannot embed a candidate it cannot
        read a title from) as are non-dict entries and entries with no
        usable id. Every ``record_task`` call is independently guarded — a
        single failure is logged and does not prevent the remaining tasks in
        the batch from being recorded. This method never raises: if the
        curator is disabled/unavailable, it is a no-op.
        """
        curator = await self._get_curator()
        if curator is None:
            return
        project_id = resolve_project_id(project_root)
        for task in tasks:
            if not isinstance(task, dict):
                continue
            candidate = TaskInterceptor._build_candidate(task)
            if candidate is None:
                continue
            task_id = str(task.get('id') or '')
            if not task_id:
                continue
            # Unlike the ticket path (_dispatch_ticket_decision, which pairs
            # note_created + record_task under _curator_lock(project_id) to
            # preserve the R3 in-memory dedup invariant — see the
            # _curator_locks note in __init__), this seam intentionally
            # skips both the lock and note_created. record_task is an
            # idempotent UUID5-keyed upsert (task_curator.py), so corpus
            # visibility — the goal here — is achieved regardless. The
            # trade-off: these committed tasks never land in the curator's
            # in-memory recent-created snapshot, so a concurrent add_task
            # for a near-duplicate falls back to the (now up to date)
            # corpus search instead of the in-memory pre-LLM check. A minor
            # consistency gap, not a correctness break — deliberate, not an
            # oversight.
            try:
                await curator.record_task(task_id, candidate, project_id)
            except Exception:
                logger.warning(
                    'index_committed_tasks: record_task failed for %s',
                    task_id,
                    exc_info=True,
                )

    @staticmethod
    def _parse_metadata(kwargs: dict[str, Any]) -> dict:
        """Parse and normalise ``kwargs['metadata']`` to a plain dict.

        Always returns a dict (empty for absent or unreadable input) so
        callers such as :meth:`_extract_meta_files` and
        :meth:`_build_candidate` can read keys without additional guarding.

        Resolved by ``fused_memory/middleware/metadata_dict.py::raw_metadata_dict``,
        so unreadable metadata emits a ``task_metadata.schema_warning`` WARNING
        before collapsing to ``{}`` — I4: this replaces a silent ``{}`` coercion.
        """
        return raw_metadata_dict(kwargs.get('metadata'), source='TaskInterceptor._parse_metadata')

    @staticmethod
    def _extract_meta_files_from_meta(meta: dict) -> list[str]:
        """Extract the file list from an already-parsed metadata dict.

        Priority: ``files`` (canonical orchestrator field) →
        ``files_to_modify`` (legacy curator-internal name). Coerces the
        result to a list of non-empty strings, and returns ``[]`` when
        neither key is present, both values are empty / falsy, or both
        values are malformed (see below).

        Malformed-value guard (task 3407): mirrors
        :meth:`_extract_deliverable_signals_from_meta`'s guard (task 3106).
        ``metadata`` is unvalidated caller kwargs at this seam and
        :meth:`_parse_metadata` deliberately warns-and-continues rather than
        raising, so a value that is neither a string nor a list/tuple/set
        (e.g. ``files: 5``) is discarded the same way instead of raising
        ``TypeError`` out of :func:`check_files_for_scope` /
        :func:`all_files_foreign_owner` as an unstructured crash — a
        discarded ``files`` falls through to ``files_to_modify``, same as
        an absent/falsy one. A dict value (e.g. ``files: {'a/b.py': 1}``)
        is the quiet variant: plain iteration would walk its KEYS and could
        silently drive the FILES-certain hard reject off metadata the
        author never meant as a path list, so it is discarded too rather
        than iterated.

        Callers that have not yet parsed metadata should use the kwargs-taking
        entry point :meth:`_extract_meta_files` instead.
        """
        files: list | tuple | set | None = None
        for key in ('files', 'files_to_modify'):
            value = meta.get(key)
            if not value:
                continue
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, (list, tuple, set)):
                logger.warning(
                    'task_metadata.schema_warning source=%s error=%s '
                    '(type=%s); meta-files key discarded',
                    'TaskInterceptor._extract_meta_files_from_meta',
                    f'metadata.{key} is not a list/tuple/set of paths',
                    type(value).__name__,
                )
                continue
            files = value
            break
        if files is None:
            files = []
        return [str(f) for f in files if f]

    @staticmethod
    def _extract_meta_files(kwargs: dict[str, Any]) -> list[str]:
        """Extract metadata-supplied file/module list from add_task kwargs.

        Thin wrapper around :meth:`_extract_meta_files_from_meta` that handles
        the ``kwargs → meta`` parsing step via :meth:`_parse_metadata`.

        Used in two places to keep the title-bearing and prompt-only
        FILES-certain branches in lockstep on which metadata keys feed
        :meth:`_files_scope_check` (:func:`check_files_for_scope`):
          - ``_build_candidate`` (title-bearing branch, populates
            ``CandidateTask.files_to_modify``) — calls
            :meth:`_extract_meta_files_from_meta` directly when a pre-parsed
            ``meta`` dict is already in scope, avoiding a second parse.
          - ``_files_scope_check`` prompt-only branch (no ``CandidateTask``
            to read ``files_to_modify`` from, so it parses kwargs directly)
        """
        meta = TaskInterceptor._parse_metadata(kwargs)
        return TaskInterceptor._extract_meta_files_from_meta(meta)

    @staticmethod
    def _extract_deliverable_signals_from_meta(meta: dict) -> list[str]:
        """Extract the UNION of declared deliverable signals from *meta*.

        Reads ``files`` then ``files_to_modify``, coercing a scalar string to
        a one-element list, ``str()``-coercing each entry, dropping falsy
        ones, and deduplicating while preserving first-occurrence order.

        SEPARATE HELPER, NOT A WIDENING of
        :meth:`_extract_meta_files_from_meta` — deliberately (task 3106).
        That helper feeds the FILES-CERTAIN hard reject
        (:func:`check_files_for_scope`) and the cross-repo tagger
        (:func:`all_files_foreign_owner`), where its ``files``-over-
        ``files_to_modify`` PRECEDENCE is correct because those callers need
        ONE authoritative declared file list.

        Attribution wants the widest view of what the filer declared, and
        this list feeds ONLY :meth:`_local_attesting_signals`, so it can
        never weaken a rejection.  :func:`local_attesting_signals` documents
        how the extra entries are treated in BOTH directions — they can
        attest, and a foreign one vetoes.  The retired ``metadata.modules``
        contributes nothing in either direction: it neither attests nor
        vetoes.
        """
        out: list[str] = []
        seen: set[str] = set()
        for key in _DELIVERABLE_SIGNAL_KEYS:
            values = meta.get(key) or []
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple, set)):
                # Malformed caller metadata (``files_to_modify: 5``,
                # ``files_to_modify: {...}``).  ``metadata`` is still
                # unvalidated kwargs at this seam and :func:`_parse_metadata`
                # deliberately warns-and-continues rather than raising, so
                # degrade the same way: an unusable value contributes NO
                # signal (falling back to the unchanged advisory) instead of
                # raising ``TypeError`` out of ``submit_task`` as an
                # unstructured crash.  A dict is the quiet variant —
                # iterating it would walk its KEYS and could silently attest.
                logger.warning(
                    'task_metadata.schema_warning source=%s error=%s '
                    '(type=%s); deliverable-signal key discarded',
                    'TaskInterceptor._extract_deliverable_signals_from_meta',
                    f'metadata.{key} is not a list/tuple/set of paths',
                    type(values).__name__,
                )
                continue
            for value in values:
                if not value:
                    continue
                entry = str(value)
                if entry in seen:
                    continue
                seen.add(entry)
                out.append(entry)
        return out

    @staticmethod
    def _build_candidate(kwargs: dict[str, Any]) -> CandidateTask | None:
        """Extract a CandidateTask from any task-shaped mapping.

        Accepts add_task kwargs or a stored ``get_task`` dict (as the
        update-path re-embed and :meth:`index_committed_tasks` pass).

        Returns None if there's no title (e.g. pure prompt-only add_task) —
        the curator cannot judge a candidate it cannot read.
        """
        title = str(kwargs.get('title') or '').strip()
        if not title:
            return None

        meta = TaskInterceptor._parse_metadata(kwargs)
        files = TaskInterceptor._extract_meta_files_from_meta(meta)

        return CandidateTask(
            title=title,
            description=str(kwargs.get('description') or ''),
            details=str(kwargs.get('details') or ''),
            files_to_modify=files,
            priority=str(kwargs.get('priority') or 'medium'),
            spawned_from=spawned_from_of(meta),
            spawn_context=str(meta.get('spawn_context') or 'manual'),
            execution_class=meta.get('execution_class'),
            items=followup_items_of(meta),
            defects=defects_of(meta),
            declared_scope=declared_scope_of(meta),
        )

    def _files_scope_check(
        self,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_id: str,
    ) -> PathGuardVerdict:
        """Run the FILES-CERTAIN path-scope check and return its verdict.

        Classifies concrete ``metadata.files`` entries via the exact
        ``registry.attributed_owner`` lookup (:func:`check_files_for_scope`)
        — the CERTAIN counterpart to the heuristic regex-over-prose
        :meth:`_path_guard_check`.  A rejection here is definitive: the
        file is either owned by a known other project or it isn't, so
        there is nothing for an LLM to adjudicate (task 2206).

        A no-op (``ok``) when no :attr:`_prefix_registry` is configured —
        without a registry there is no per-project owner map to classify a
        file against.  Since task 2208 the constructor always defaults
        :attr:`_prefix_registry` to ``ProjectPrefixRegistry.default()``, so
        this branch is unreachable via normal construction; it is kept as a
        defensive belt-and-suspenders guard for any caller that assigns
        ``_prefix_registry = None`` directly (e.g. a test or subclass).
        """
        registry = self._prefix_registry
        if registry is None:
            return PathGuardVerdict(outcome='ok', project_id=project_id)
        files = (
            candidate.files_to_modify if candidate is not None
            else self._extract_meta_files(kwargs)
        )
        return check_files_for_scope(files, project_id, registry)

    def _all_files_foreign_owner(
        self,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_id: str,
    ) -> str | None:
        """Return the single foreign owner iff EVERY declared file is owned by
        ONE other project (the cross-repo deliverable shape, task 3004).

        Reads the same ``metadata.files`` list as :meth:`_files_scope_check`
        and delegates to the pure :func:`all_files_foreign_owner`. This is the
        cross-repo *allow-and-tag* counterpart to the FILES-certain hard reject
        (:func:`check_files_for_scope`): a task filed under *project_id* whose
        files are ALL owned by one OTHER registered project (the reify-task
        5308 shape) is a legitimate cross-repo deliverable, not a scope error —
        its own branch is empty because the deliverable lands on that project's
        branch.

        Returns ``None`` when no :attr:`_prefix_registry` is configured (the
        caller then falls through to the existing hard reject), when any file
        is locally owned, when no file is foreign, or when foreign files span
        more than one owner — i.e. the partial/mixed case that
        :func:`check_files_for_scope` still hard-rejects (task 2206 preserved).
        """
        registry = self._prefix_registry
        if registry is None:
            return None
        files = (
            candidate.files_to_modify if candidate is not None
            else self._extract_meta_files(kwargs)
        )
        return all_files_foreign_owner(files, project_id, registry)

    def _local_attesting_signals(
        self,
        meta: dict,
        project_id: str,
    ) -> list[str]:
        """Return the declared deliverable signals in *meta* that ATTEST *project_id*.

        Thin wrapper — registry guard here, all registry logic in the pure
        :func:`local_attesting_signals` (which documents the two conditions
        attestation requires and why).  Same shape as the sibling
        :meth:`_all_files_foreign_owner`, and, like it, returns the WITNESS
        rather than a bare bool so the caller can name it in the log.

        Reads the parsed metadata rather than ``candidate.files_to_modify``:
        the candidate's list has already been narrowed by
        :meth:`_extract_meta_files_from_meta`'s ``files``-over-
        ``files_to_modify`` precedence, so it is the wrong signal for
        attribution, which wants the UNION (see
        :meth:`_extract_deliverable_signals_from_meta`).

        Returns ``[]`` when no :attr:`_prefix_registry` is configured — with
        no owner map nothing can attest, so the caller falls through to the
        unchanged advisory.
        """
        registry = self._prefix_registry
        if registry is None:
            return []
        return local_attesting_signals(
            self._extract_deliverable_signals_from_meta(meta), project_id, registry,
        )

    @staticmethod
    def _pure_consolidation_gate_topic(meta: dict) -> str | None:
        """Return the declared topic iff *meta* describes a PURE consolidation gate.

        A pure consolidation gate declares no deliverable, and its subject is
        the filing project's own memory topic (the closure scroll is resolved
        with this project's ``project_id``), so a foreign path in its prose is
        quoted memory content.  Any declared deliverable leaves attribution to
        :meth:`_local_attesting_signals`.  See
        ``reconciliation/consolidation_gate.py::declared_gate_topic`` and
        outcome (3) of :mod:`fused_memory.middleware.path_scope_guard`.

        "Declares" means the key carries a value at all, malformed or not:
        :meth:`_extract_deliverable_signals_from_meta` discards a
        ``files_to_modify: 5`` as unusable, but the filer still claimed a
        deliverable, so that gate is not pure and keeps the advisory.  The
        retired ``metadata.modules`` is not a declaration, so a gate carrying
        it stays pure.
        """
        if any(meta.get(key) for key in _DELIVERABLE_SIGNAL_KEYS):
            return None
        return declared_gate_topic(meta)

    @staticmethod
    def _log_prose_advisory_suppressed(
        verdict: PathGuardVerdict, project_id: str, *, attested_by: list[str],
    ) -> None:
        """Emit the ONE structured INFO record for a suppressed prose advisory."""
        logger.info(
            'path-guard PROSE ADVISORY SUPPRESSED: the declared metadata '
            'attributes the submission to the filing project, so the prose '
            'citation is incidental — '
            'no possible_scope_mismatch stamp and no escalation. '
            'project_id=%s matched_paths=%s suggested_project=%s '
            'attested_by=%s',
            project_id,
            list(verdict.matched_paths),
            verdict.suggested_project,
            attested_by,
        )

    def _path_guard_check(
        self,
        candidate: CandidateTask | None,
        kwargs: dict,
        project_id: str,
    ) -> PathGuardVerdict:
        """Run the PROSE-ONLY heuristic path-scope guard and return its verdict.

        Runs the generalised multi-project guard against
        :attr:`_prefix_registry` — always configured (defaults to
        ``ProjectPrefixRegistry.default()``, task 2208), so this is the only
        path; there is no back-compat branch left to fall back to.

        Scans title / description / details (candidate branch) or prompt /
        title / description / details (prompt-only branch) ONLY.  Concrete
        ``metadata.files`` entries are the FILES-certain check's job
        (:meth:`_files_scope_check` / :func:`check_files_for_scope`) — this
        heuristic regex-over-prose scanner must never re-scan them, or a
        file would be double-classified by both the exact lookup and the
        heuristic (task 2206).  A rejection here is always a non-rejecting
        advisory in :meth:`_path_guard_or_skip` (task 2208 — the last
        hard-reject-on-prose back-compat path has been retired).
        """
        registry = self._prefix_registry
        if candidate is not None:
            text = '\n'.join([
                candidate.title or '',
                candidate.description or '',
                candidate.details or '',
            ])
        else:
            text = '\n'.join(
                str(kwargs.get(k) or '') for k in ('prompt', 'title', 'description', 'details')
            )
        return check_text_for_scope(text, project_id, registry)

    def _soft_scope_check(
        self,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_id: str,
    ) -> SoftScopeFinding:
        """Collect the SOFT (non-structural) scope signals for a candidate.

        The third classifier at this seam, and the only one that sees the
        FILELESS class.  :meth:`_files_scope_check` classifies declared paths
        exactly; :meth:`_path_guard_check` lexes repo-relative prefixes out of
        prose; both are blind to a task that declares no files and cites no
        repo-relative prefix — roughly half of the measured real misfiles.
        This one reads the leading ``<project>:`` title convention, absolute
        foreign roots, and bare foreign project names instead (see
        :mod:`fused_memory.middleware.soft_scope_signals`).

        A no-op (empty finding) when no :attr:`_prefix_registry` is
        configured, mirroring :meth:`_files_scope_check`'s defensive guard —
        without a registry there are no foreign roots or names to match
        against.
        """
        registry = self._prefix_registry
        if not registry:
            return SoftScopeFinding()
        title, description, details = self._soft_scope_texts(candidate, kwargs)
        return collect_soft_scope_signals(
            title, description, details, project_id, registry,
        )

    @staticmethod
    def _soft_scope_texts(
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
    ) -> tuple[str, str, str]:
        """The ``(title, description, details)`` the soft signals scan.

        Factored out so :meth:`_soft_scope_branch` can hand the CONFIRMATION
        step exactly the text the SCAN matched on.  Deriving them
        independently at the two call sites is how the two drift apart, and
        the drift is silent: the adjudicator would be asked to rule on
        evidence it was never shown, and would answer from whatever text it
        did get.
        """
        if candidate is not None:
            return (
                candidate.title or '',
                candidate.description or '',
                candidate.details or '',
            )
        return (
            str(kwargs.get('title') or ''),
            str(kwargs.get('description') or kwargs.get('prompt') or ''),
            str(kwargs.get('details') or ''),
        )

    async def _soft_scope_branch(
        self,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_root: str,
        project_id: str,
    ) -> None:
        """Soft-signal branch: adjudicate a fileless misfile candidate.

        Always returns ``None`` — this branch NEVER blocks creation, in
        either warn-only or enforce mode.  The measured prose precision of
        this signal family is 10.7%, so the maximum action it may take is
        advisory.

        WHERE THIS RUNS, AND WHY ONLY THERE.  It attaches to exactly ONE of
        :meth:`_path_guard_or_skip`'s exits — the ``not verdict.is_rejection``
        early return, which IS the fileless path: a task with no declared
        files and no repo-relative prose prefix produces a non-rejection
        verdict and leaves the function there.  Every other exit has already
        classified the submission, and re-opening any of them would be
        actively wrong:

        * ROUTING OVERRIDE — a deliberate operator bypass.  Spending an LLM
          call there would defeat the override.
        * FILES-CERTAIN reject — ``attributed_owner`` is exact.  A file's
          owner is either known and different or it isn't; there is nothing
          to adjudicate.
        * CROSS-REPO allow-and-tag (task 3004) — already tagged
          ``cross_repo`` + ``cross_repo_project`` from a CERTAIN single-owner
          result.
        * PROSE-ADVISORY SUPPRESSED BY LOCAL ATTRIBUTION (task 3106) — a
          deliberate attribution decision reached with the CERTAIN
          ``attributed_owner`` classifier over declared deliverables, whose
          stated purpose is REMOVING operator-queue noise.  Re-adjudicating
          it would spend an LLM call to second-guess a certain classifier
          with an uncertain one and re-raise precisely the noise 3106
          removed.  Declared-file attribution is 3106's problem; this branch
          is solely about producing a signal where none exists at all.
        * PROSE-ADVISORY fired — already stamped and escalated; running here
          would double-stamp.
        """
        finding = self._soft_scope_check(candidate, kwargs, project_id)
        adjudicator = self._path_scope_adjudicator
        if not finding.should_adjudicate or adjudicator is None:
            return None
        # SHOW THE CONFIRMATION STEP THE EVIDENCE IT IS RULING ON.  The
        # signals scan title/description/details JOINED, so a strong signal
        # can be found in `details` alone; adjudicating that on a
        # title+description prompt would ask the classifier to rule on text
        # it was never shown.  `adjudicate` has no `details` parameter, so
        # details ride along in `description` — the same joined blob the scan
        # matched on, via the same extraction helper.
        title, description, details = self._soft_scope_texts(candidate, kwargs)
        prompt_description = '\n'.join(p for p in (description, details) if p)
        try:
            adjudication = await adjudicator.adjudicate(
                title=title,
                description=prompt_description,
                matched_paths=finding.matched_paths,
                project_id=project_id,
                suggested_project=finding.suggested_project,
                project_root=project_root,
            )
        except Exception:
            # adjudicate() is documented never to raise, but this branch is a
            # pure OBSERVATION on an allowed submission — mirroring
            # _emit_scope_violation_escalation's never-raise convention, a
            # future regression there must not turn a soft observation into a
            # failed submit.
            logger.warning(
                'soft_scope_lint: adjudication raised for project_id=%s; '
                'treating as no-signal',
                project_id,
                exc_info=True,
            )
            return None

        # CENSUS — the line the enforce flip is meant to be based on,
        # following FUSED_ROUTING_INTENT_ENFORCE's precedent exactly (ship
        # warn-only, measure from a greppable WARNING, then flip).
        #
        # UNCONDITIONAL ON THE VERDICT, deliberately.  Precision is
        # confirmations over firings; the firing rate is already known from
        # corpus measurement, but the CONFIRMATION rate only exists once the
        # adjudicator actually runs.  Logging only confirmations would give
        # the flip decision a numerator and no denominator.  It keeps firing
        # in enforce mode too, so the census does not go dark exactly when
        # the change starts acting.
        enforced = soft_scope_enforced()
        logger.warning(
            'soft_scope_lint.flagged kinds=%s suggested_project=%s '
            'verdict=%s failed=%s enforced=%s',
            ','.join(sig.kind for sig in finding.signals),
            finding.suggested_project,
            getattr(adjudication, 'verdict', None),
            getattr(adjudication, 'failed', None),
            enforced,
        )

        # ENFORCE — advisory only, and ONLY on an affirmatively CONFIRMED
        # misroute.  `is_confirmed_misroute` rather than `not
        # should_allow_creation` is the whole polarity argument: this
        # branch's base state is allow-and-do-nothing, so reading the
        # reject-polarised property would stamp a misroute on every timeout,
        # breaker-open and exception (see AdjudicationVerdict for the full
        # writeup).
        if not (enforced and getattr(adjudication, 'is_confirmed_misroute', False)):
            return None

        # PathGuardVerdict purely as the transport shape for the two existing
        # seams — reusing them inherits escalation wording, dedupe,
        # root_for_project resolution and metadata normalisation rather than
        # reimplementing any of it.  advisory=True because creation is NOT
        # blocked, which also inherits task 4159's submit-phase-1 wording
        # (the escalation must not claim a task already exists).
        transport = PathGuardVerdict(
            outcome='rejection',
            project_id=project_id,
            matched_paths=finding.matched_paths,
            suggested_project=finding.suggested_project,
        )
        self._emit_scope_violation_escalation(
            transport, candidate, kwargs, project_root, project_id,
            llm_reason=getattr(adjudication, 'reason', None),
            advisory=True,
        )
        self._attach_possible_scope_mismatch(
            kwargs, transport, source='soft-signal',
        )
        return None

    def _escalation_suggested_root(self, suggested_project: str | None) -> str | None:
        """Resolve the filesystem root of *suggested_project*, or ``None``.

        Shared by both scope_violation emit helpers so the resolution — and in
        particular the defensive ``registry is not None`` guard — exists once.
        That guard is belt-and-suspenders (see :meth:`_files_scope_check`): the
        constructor has guaranteed a non-None :attr:`_prefix_registry` since
        task 2208, but ``root_for_project`` must never be reached on a None
        registry from an escalation path, where an AttributeError would
        convert a reporting side-effect into a guard exception.
        """
        registry = self._prefix_registry
        if not suggested_project or registry is None:
            return None
        return registry.root_for_project(suggested_project)

    @staticmethod
    def _escalation_candidate_title(
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
    ) -> str:
        """Best available human label for an escalation record, length-bounded.

        Shared by both scope_violation emit helpers.  Note where the ``[:200]``
        binds: it applies to the WHOLE expression, so a candidate-supplied
        title is bounded too.  Binding it to the fallback branch alone (the
        earlier shape) left the common case — a real ``CandidateTask`` whose
        title came from caller-supplied text — unbounded in a field that is
        rendered verbatim into agent briefings.
        """
        return (
            (candidate.title if candidate else '')
            or str(kwargs.get('title') or kwargs.get('prompt') or '<unknown>')
        )[:200]

    def _emit_scope_violation_escalation(
        self,
        verdict: PathGuardVerdict,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_root: str,
        project_id: str,
        *,
        llm_reason: str | None = None,
        advisory: bool = False,
    ) -> None:
        """Fire the scope_violation escalation for EITHER guard outcome.

        Pure side-effect helper: resolves the suggested root, builds the
        candidate title, and delegates to :attr:`_scope_violation_escalator`.
        Errors are logged and swallowed so a queue failure can never convert
        a guard outcome into an exception (matches the never-raise
        convention).  No-ops when no escalator is configured.

        This helper is the SEAM where the two outcomes of
        :meth:`_path_guard_or_skip` are distinguished, so *advisory* selects
        which one the operator-facing escalation describes (task 3119):

        * ``False`` (default) — the FILES-certain hard reject.  No task was
          created; the caller receives the ``DarkFactoryPathScopeViolation``
          error dict.
        * ``True`` — the PROSE-only advisory.  Nothing was blocked: the
          submission proceeds, stamped with
          ``metadata.possible_scope_mismatch``.

        Getting this wrong is not cosmetic — an advisory filed with rejection
        wording tells the operator (and any agent reading it in a briefing)
        that a task was rejected when nothing was blocked, and instructs a
        resubmission of work that was never turned away.  The advisory
        wording must not over-claim in the other direction either: this seam
        sits in ``submit_task`` PHASE-1, before ``tm.add_task`` and before
        the submission has been resolved (it may yield a new task, be folded
        into an existing one, or be dropped), so neither this docstring nor
        the escalation may state that a task exists (task 4159).

        The optional *llm_reason* is forwarded to ``report_rejection``
        (task 1822) so genuine-misroute / fail-safe cases carry the LLM
        adjudicator's reason in the escalation detail.
        """
        if self._scope_violation_escalator is None:
            return
        suggested_root = self._escalation_suggested_root(verdict.suggested_project)
        candidate_title = self._escalation_candidate_title(candidate, kwargs)
        try:
            self._scope_violation_escalator.report_rejection(
                project_root=project_root,
                project_id=project_id,
                candidate_title=candidate_title,
                matched_paths=verdict.matched_paths,
                suggested_project=verdict.suggested_project,
                suggested_root=suggested_root,
                llm_reason=llm_reason,
                advisory=advisory,
            )
        except Exception:  # pragma: no cover — defensive only
            # Escalator is built to never raise (queue failures are
            # logged), but if a future change regresses we must not
            # turn a rejection into an exception.
            logger.exception(
                'task_interceptor: scope_violation_escalator raised; '
                'continuing with rejection error',
            )

    @staticmethod
    def _override_matched_paths(
        files_verdict: PathGuardVerdict,
        prose_verdict: PathGuardVerdict,
    ) -> tuple[str, ...]:
        """Union the two REPORTING-ONLY verdicts' paths for the audit record.

        Files-certain paths first (they are exact owner lookups), then any
        prose prefixes not already present.  Order-stable and deduplicated so
        the recorded list is reproducible — the record's whole value is that
        it can be checked against the guard's behaviour after the fact.
        """
        paths: list[str] = []
        for verdict in (files_verdict, prose_verdict):
            for path in verdict.matched_paths:
                if path not in paths:
                    paths.append(path)
        return tuple(paths)

    def _emit_routing_override_escalation(
        self,
        *,
        reason: str,
        candidate: CandidateTask | None,
        kwargs: dict[str, Any],
        project_root: str,
        project_id: str,
        files_verdict: PathGuardVerdict,
        prose_verdict: PathGuardVerdict,
    ) -> None:
        """File the AUDIT record for a routing-override bypass.

        Pure side-effect helper modelled on
        :meth:`_emit_scope_violation_escalation`, with the same never-raise
        contract — and here it matters MORE, not less: the submission this
        describes has already been allowed, so a queue failure must not
        convert an allowed submission into an exception.  No-ops when no
        escalator is configured.

        *files_verdict* / *prose_verdict* are computed for REPORTING ONLY by
        the caller; nothing is enforced from them.  ``suggested_project`` is
        the files verdict's suggestion when it rejected AND named one, else
        the prose verdict's, else ``None``.
        """
        if self._scope_violation_escalator is None:
            return
        # UNCONDITIONAL — deliberately NOT gated on `matched_paths` being
        # non-empty.  The defect being fixed is "a bypass leaves no
        # operator-visible record", not "a bypass that MATTERED leaves no
        # record".  An override whose verdicts both came back clean is the
        # single most useful data point available: direct evidence that the
        # parameter was reached for unnecessarily, which is what any later
        # tightening of it has to be measured against.  Gating on "the guard
        # would have fired" would reproduce the original defect for exactly
        # the over-cautious caller, and would make the census under-count.
        # Flood risk is handled by the escalator's content-fingerprint fold,
        # not by suppressing the signal.
        matched_paths = self._override_matched_paths(files_verdict, prose_verdict)
        # The files verdict wins when it rejected — it is the CERTAIN signal
        # (an exact metadata.files owner mismatch) against the prose scan's
        # heuristic.  But it can reject and STILL yield no suggestion: with
        # two distinct foreign owners in metadata.files, check_files_for_scope
        # cannot pick one and returns None.  Falling through to the prose
        # suggestion there rather than reporting None keeps the degradation
        # symmetric with :meth:`_override_matched_paths`, which unions both
        # signals for exactly this multi-signal case.  Nothing enforces on
        # this field — it is the audit record's best-available hint.
        suggested_project = (
            (files_verdict.suggested_project if files_verdict.is_rejection else None)
            or prose_verdict.suggested_project
        )
        suggested_root = self._escalation_suggested_root(suggested_project)
        candidate_title = self._escalation_candidate_title(candidate, kwargs)
        try:
            self._scope_violation_escalator.report_routing_override(
                project_root=project_root,
                project_id=project_id,
                candidate_title=candidate_title,
                reason=reason,
                matched_paths=matched_paths,
                suggested_project=suggested_project,
                suggested_root=suggested_root,
            )
        except Exception:  # pragma: no cover — defensive only
            logger.exception(
                'task_interceptor: scope_violation_escalator raised on the '
                'routing-override audit path; the submission stays allowed',
            )

    async def _path_guard_or_skip(
        self,
        kwargs: dict[str, Any],
        project_root: str,
        project_id: str,
        candidate: CandidateTask | None = None,
        *,
        routing_override_reason: str = '',
    ) -> dict | None:
        """Run the path-scope guard, escalate on rejection, return error dict.

        Returns the structured error dict on a hard rejection, or ``None``
        when the submission is allowed (including the PROSE-ADVISORY case,
        which allows creation but attaches a marker).

        This method IS the evaluation order the three-outcome taxonomy in
        :mod:`fused_memory.middleware.path_scope_guard`'s module docstring
        describes — read it there rather than re-deriving it here; only the
        facts specific to this seam are recorded below.

        * Outcome (0), AUDITED BYPASS — a non-blank *routing_override_reason*.
          Checked FIRST, and deliberately so: it makes "no enforcement
          side-effect fires on the override path" a STRUCTURAL property of
          this method rather than one every future branch would have to
          re-establish.  Since task 3123 the verdicts ARE computed inside
          this branch, purely to populate an audit record — they are pure
          functions returning frozen verdicts, and NONE of the enforcement
          side-effects (the reject dict, the ``possible_scope_mismatch``
          stamp, the ``cross_repo`` tag, ``report_rejection``) is reachable
          from it.  That computation is itself guarded, so a defect anywhere
          in the guard machinery degrades the audit record's path list rather
          than breaking a submission that explicitly asked to bypass it.
          A ``scope_violation`` override record is filed via
          :meth:`_emit_routing_override_escalation` so the bypass is visible
          in the operator queue and not only in a ``logger.warning``.
        * Outcome (1), FILES-CERTAIN reject — :meth:`_files_scope_check`.  No
          LLM adjudication: the file's owner is either known and different,
          or it isn't, so there is nothing to adjudicate.
        * Outcome (2), CROSS-REPO allow-and-tag — :meth:`_all_files_foreign_owner`.
        * Outcome (3), PROSE-ADVISORY — :meth:`_path_guard_check`, gated on
          :meth:`_local_attesting_signals` and then on
          :meth:`_pure_consolidation_gate_topic`.  The registry is always present
          (defaults to ``ProjectPrefixRegistry.default()``, task 2208), so
          the advisory is the ONLY prose path — the pre-task-2208
          hard-reject-on-prose back-compat branch has been retired.  On an
          unsuppressed hit,
          ``kwargs['metadata']['possible_scope_mismatch']`` is attached (via
          :meth:`_attach_possible_scope_mismatch`) and a ``scope_violation``
          escalation fires (loud, non-blocking).  Both act on the
          SUBMISSION: this runs in ``submit_task`` phase-1, so the stamp
          reaches a task only if one is later CREATED from that submission,
          and the escalation must not claim otherwise (task 4159).

          NOT SILENT when suppressed: one structured INFO record carries the
          matched prose prefixes, the prose-suggested owner, the filing
          project and the attesting signals, so the branch stays auditable
          without putting a non-actionable item in the operator queue.

        * Outcome (4), SOFT-SIGNAL (task 3122) — :meth:`_soft_scope_branch`,
          attached to the ``not verdict.is_rejection`` EARLY RETURN below.
          That exit is the FILELESS path: no declared files and no
          repo-relative prose prefix, which is what roughly half the measured
          real misfiles look like and what outcomes (1)-(3) are all
          structurally blind to.  A STRONG soft signal (the leading
          ``<project>:`` title convention, or an absolute foreign root in the
          prose) invokes :attr:`_path_scope_adjudicator` as a confirmation
          step.  NEVER blocks creation.

        The inline Stage-2 LLM adjudicator (task 1822) is not consulted on
        outcomes (1)-(3): FILES-certain rejects have nothing to adjudicate,
        and PROSE hits no longer gate a rejection for it to downgrade.
        Outcome (4) is its ONLY caller here, and it reads
        ``AdjudicationVerdict.is_confirmed_misroute`` rather than ``not
        should_allow_creation``, because its base state is allow-and-do-
        nothing (see that property's docstring for the polarity argument).

        On any rejection or advisory, fires a ``scope_violation`` escalation
        via :attr:`_scope_violation_escalator` (when configured) so the
        operator queue surfaces the misroute even if the calling agent never
        reports it.  Escalation is purely additive — a queue write failure
        is logged and swallowed.

        The optional *candidate* parameter lets callers pass an already-built
        :class:`CandidateTask`; when ``None`` and the guard needs to scan a
        candidate, this helper lazy-builds via ``_build_candidate``.

        Call-site pattern:
            ``if err := await self._path_guard_or_skip(kwargs, project_root, project_id): return err``
        """
        # Routing override, outcome (0) — AUDITED BYPASS.  Deliberate bypass
        # of BOTH the FILES-certain reject and the PROSE-advisory.  Stays the
        # FIRST action so that "no enforcement side-effect fires here" is
        # STRUCTURAL rather than a property every future branch would have to
        # re-establish independently.
        #
        # Since task 3123 the verdicts ARE computed inside this branch — for
        # REPORTING ONLY.  check_files_for_scope / check_text_for_scope are
        # pure and return frozen PathGuardVerdicts, so this cannot leak an
        # enforcement action: no reject dict, no possible_scope_mismatch
        # stamp, no cross_repo tag and no report_rejection is reachable from
        # here.  It buys the audit record its paths.
        if is_routing_override(routing_override_reason):
            # NEVER-RAISE, and the reason is stronger here than for the
            # escalation emit below.  Before task 3123 this branch did
            # literally nothing, which made an override caller STRUCTURALLY
            # immune to any defect in the guard machinery; buying the audit
            # record its paths must not hand that immunity back.  A raise out
            # of candidate-building or either verdict — a future extractor
            # meeting a malformed metadata shape, a registry/regex change, a
            # path string that trips normpath/expanduser — would turn a
            # submission the caller EXPLICITLY asked to bypass into an
            # exception out of submit_task, which is the precise failure the
            # reporting-only design exists to be immune to.  Degrade to empty
            # verdicts instead: the audit record is still filed (with no
            # paths, which is honest — the guard genuinely produced none), and
            # the bypass still bypasses.
            try:
                if candidate is None:
                    candidate = self._build_candidate(kwargs)
                files_verdict = self._files_scope_check(candidate, kwargs, project_id)
                prose_verdict = self._path_guard_check(candidate, kwargs, project_id)
            except Exception:
                logger.exception(
                    'task_interceptor: path-guard verdict computation raised on '
                    'the ROUTING-OVERRIDE reporting path for project_id=%s; '
                    'filing the audit record with no paths and leaving the '
                    'submission allowed',
                    project_id,
                )
                files_verdict = PathGuardVerdict(outcome='ok', project_id=project_id)
                prose_verdict = PathGuardVerdict(outcome='ok', project_id=project_id)
            override_paths = self._override_matched_paths(files_verdict, prose_verdict)
            logger.warning(
                'path-guard ROUTING OVERRIDE: skipping path guards for '
                'project_id=%s reason=%r would_have_matched=%s',
                project_id,
                routing_override_reason.strip(),
                list(override_paths),
            )
            self._emit_routing_override_escalation(
                reason=routing_override_reason,
                candidate=candidate,
                kwargs=kwargs,
                project_root=project_root,
                project_id=project_id,
                files_verdict=files_verdict,
                prose_verdict=prose_verdict,
            )
            return None

        if candidate is None:
            candidate = self._build_candidate(kwargs)

        # FILES-CERTAIN: an exact metadata.files owner-mismatch is a hard
        # reject, no LLM adjudication. Runs BEFORE the heuristic prose scan
        # below.
        files_verdict = self._files_scope_check(candidate, kwargs, project_id)
        if files_verdict.is_rejection:
            # CROSS-REPO DELIVERABLE (task 3004): a submission whose declared
            # files are ALL owned by ONE other project is not a scope error —
            # its own branch is legitimately empty because the deliverable
            # lands on the owner's branch (the reify-task 5308 shape). Tag it
            # (cross_repo=True + cross_repo_project=<owner>) and ALLOW it, so
            # the orchestrator pre-merge gate routes it to
            # OutcomeKind.plan_files_cross_repo instead of flagging 'files not
            # touched'. Only the ALL-foreign single-owner shape qualifies; a
            # partial/mixed submission returns None here and falls through to
            # the existing hard reject (task 2206 preserved).
            cross_repo_owner = self._all_files_foreign_owner(
                candidate, kwargs, project_id,
            )
            if cross_repo_owner is not None:
                self._attach_cross_repo_marker(kwargs, cross_repo_owner)
                return None
            self._emit_scope_violation_escalation(
                files_verdict, candidate, kwargs, project_root, project_id,
                llm_reason=None,
            )
            return files_verdict.to_error_dict()

        verdict = self._path_guard_check(candidate, kwargs, project_id)
        if not verdict.is_rejection:
            # SOFT-SIGNAL branch (task 3122).  THIS early return IS the
            # FILELESS path — no declared files, no repo-relative prose
            # prefix — so it is the only exit where a soft signal is still
            # worth asking about.  See _soft_scope_branch for why it must not
            # attach anywhere else.  Never blocks: returns None regardless.
            return await self._soft_scope_branch(
                candidate, kwargs, project_root, project_id,
            )

        # PROSE-hit SUPPRESSED BY LOCAL ATTRIBUTION (task 3106): the declared
        # deliverables attest local work (see local_attesting_signals for the
        # exact conditions), so the foreign path in the prose is an incidental
        # citation ("mirror the logic in <other-project>/x.rs"), not a
        # misrouting — neither the stamp nor the escalation fires.
        #
        # INFO, not WARNING, and deliberately not an escalation: this is a
        # CORRECT attribution decision replacing operator-queue noise, so it
        # belongs in the log trail rather than in a queue an operator has to
        # triage. But it is never SILENT — the guard's most consequential
        # branch has to stay auditable by anyone asking why a task was not
        # flagged, so the record carries every fact the decision turned on.
        meta = self._parse_metadata(kwargs)
        attesting_signals = self._local_attesting_signals(meta, project_id)
        if attesting_signals:
            self._log_prose_advisory_suppressed(
                verdict, project_id, attested_by=attesting_signals,
            )
            return None
        gate_topic = self._pure_consolidation_gate_topic(meta)
        if gate_topic is not None:
            self._log_prose_advisory_suppressed(
                verdict, project_id,
                attested_by=[f'{GATE_METADATA_KEY}.topic={gate_topic}'],
            )
            return None

        # PROSE-ADVISORY: a heuristic hit never blocks creation — the
        # escalation below preserves the signal loudly; the marker lets
        # async triage see it too.  advisory=True so the escalation the
        # operator reads says nothing was blocked, rather than reporting a
        # rejection (task 3119) — and, since this is submit_task phase-1,
        # without claiming a task exists either (task 4159).
        self._emit_scope_violation_escalation(
            verdict, candidate, kwargs, project_root, project_id,
            llm_reason=None, advisory=True,
        )
        self._attach_possible_scope_mismatch(kwargs, verdict)
        return None

    async def _execute_combine(
        self,
        project_root: str,
        decision: CuratorDecision,
        *,
        candidate: CandidateTask,
        ticket_id: str,
        candidate_metadata: Any = None,
    ) -> _CombineCarry | None:
        """Apply a curator combine decision to the target task.

        Returns None when nothing was written (the caller falls back to
        create), else whether the rewrite also carried the candidate's
        declarations (:class:`_CombineCarry`). Combine is implemented via Taskmaster's
        ``update_task``, writing the curator's rewrite as structured fields
        and MERGING the combine's keys into the target's existing metadata
        blob (``metadata_mode='merge'``) — it does not replace that blob. See
        the comment at the write for why (task 3446). Those keys are the three
        ``curator_*`` markers, the ``declared_scope`` re-stamped from the
        rewrite (``basis='combine'``, the one sanctioned re-stamp, written
        backend-direct), and ``followup_items``: the order-preserving union of
        the target's and the candidate's items, written when non-empty. It
        never writes ``metadata.files``. A malformed stored bundle on either
        side aborts, unaudited, a combine every other guard would let
        through; an eligibility refusal of that target is still audited, with
        no items recorded.

        Before writing, verifies the decision found its target and that the
        target is still combine-ELIGIBLE, IN THAT ORDER. A mismatched
        fingerprint (curator targeted the wrong task) aborts first, so a
        misdirected decision can never be recorded as an eligibility refusal
        against a row it never meant. Eligibility is then the shared
        ``curator_types.is_combine_eligible`` — the same predicate the
        curator's selection snapshot uses, so the two cannot drift apart, and
        a follow-up holder refuses under its own token (``target_is_holder``) —
        conjoined with an execution-only check the snapshot cannot make: a
        target carrying a ``claimant_run_id`` stamp is refused even when its
        status is pending (task 4035). That conjunct tests only for a present,
        non-blank stamp; unlike ``shared.task_claimant.has_live_claimant`` it
        does NOT check heartbeat freshness, so a stale stamp refuses too —
        conservative by design, since refusing only degrades to ``create``.
        A target whose metadata carries a non-blank ``branch_base_sha`` is
        also refused (``target_has_branch``).
        Every abort returns None so the caller degrades to ``create`` instead
        of clobbering a task that has moved on since selection. Eligibility
        refusals are recorded in the combine audit with a ``refused_reason``
        token so the refusal rate is countable.

        A third abort condition joins those two: *candidate_metadata*
        declaring an escalation gate while the live target does not. Apart
        from its follow-up items, the candidate's own metadata is never
        written anywhere by this path, so
        such a combine would silently strip a human decision gate — the
        target-side ``'merge'`` above cannot help. Refusing degrades to
        ``create``, which files the gate as its own task (task 3446).

        A corrupt *existing* metadata blob on the target now also aborts the
        combine: ``_merge_metadata`` refuses to merge into unparseable bytes
        and raises, which the ``except`` below turns into a WARNING plus
        ``None``. Under the old ``'replace'`` that same row was silently
        overwritten — combine is not a corrupt-row repair, so refusing is the
        wanted behaviour (loud over silent).

        The candidate's ``defects`` reach the target as Declare/Sighting events
        (``combine_defects.py::combine_defect_events``), dry-run as a guard before
        the rewrite and written through the backend core after it; a refusal
        degrades to ``create``, which carries them. A write that fails after the
        rewrite cannot undo it: the target is finished like any combine and the
        result is ``STRANDED``, so the candidate is created as well and its work
        is on two tasks.
        """
        if decision.rewritten_task is None or decision.target_id is None:
            return None
        rt = decision.rewritten_task
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)

        # ── Guard: fetch live target and verify fingerprint + status ──
        try:
            raw_target = await tm.get_task(decision.target_id, project_root)
        except Exception as exc:
            logger.warning(
                'combine-guard: get_task failed for target=%s: %s — aborting combine',
                decision.target_id,
                exc,
            )
            return None

        target = _extract_task_dict(raw_target)
        if target is None:
            logger.warning(
                'combine-guard: target %s returned no task dict — aborting combine',
                decision.target_id,
            )
            return None

        target_title = str(target.get('title', '') or '')

        # ── Guard: the decision must be aimed at the task it named ──
        # Ordered FIRST, ahead of the eligibility check, precisely because the
        # eligibility refusal is AUDITED. A mismatched fingerprint means the
        # curator targeted the wrong row, so this row's status/title/
        # description describe a task that was never the intended target;
        # auditing it as an eligibility refusal would write an actively
        # misleading old.* record AND contaminate the refusal-rate metric
        # with a separate population (mis-targeting, not raced-target).
        # Refusing here keeps the audited population exactly "decisions that
        # found their target but arrived too late" (task 4035).
        expected_fp = normalize_title(target_title)
        got_fp = normalize_title(decision.target_fingerprint or '')
        if not got_fp or expected_fp != got_fp:
            logger.warning(
                'combine-guard: fingerprint mismatch for target=%s: '
                'expected=%r got=%r — aborting combine',
                decision.target_id,
                target_title[:80],
                (decision.target_fingerprint or '')[:80],
            )
            return None

        target_metadata = target.get('metadata')
        target_meta = coerce_task_metadata(target_metadata)
        candidate_meta = (
            extract_metadata_dict(candidate_metadata, source='TaskInterceptor._execute_combine') or {}
        )
        audit_context, items_after = _combine_fold(
            decision,
            ticket_id=ticket_id,
            target_title=target_title,
            target_meta=target_meta or {},
            candidate=candidate,
            candidate_meta=candidate_meta,
        )

        # ── Guard: the target must still be combine-ELIGIBLE right now ──
        # Shared with the curator's selection snapshot (curator_types'
        # is_combine_eligible) so the two cannot drift apart again —
        # the hand-copied `status == 'pending'` that used to live here as
        # `in {'done','cancelled'}` let 20.2% of combines rewrite targets
        # that had moved on since selection (task 4035).
        target_status = str(target.get('status', '') or '')
        # Present-and-non-blank, NOT `is not None`: a blank/whitespace
        # claimant is this codebase's spelling for "unclaimed"
        # (shared/task_claimant.py; live_task_write_guard.has_live_claimant),
        # and .get() keeps it safe on a row with no such key at all.
        #
        # Deliberately WEAKER than shared.task_claimant.has_live_claimant:
        # this checks only that a claimant STAMP is present, not that its
        # heartbeat is fresh, so a stale stamp left by a hard-crashed run
        # also refuses. That is the conservative direction (refusing degrades
        # to create, which loses no work), and reading heartbeat_at against a
        # configured TTL here would put a liveness policy in the combine path
        # that the selection snapshot cannot mirror. Do not describe this as
        # a "live" claimant — it is not that check.
        target_claimant = target.get('claimant_run_id')
        target_is_claimed = isinstance(target_claimant, str) and target_claimant.strip() != ''

        if not is_combine_eligible(target):
            refused_reason = (
                COMBINE_REFUSED_HOLDER if is_holder(target) else COMBINE_REFUSED_NOT_PENDING
            )
            logger.warning(
                'combine-guard: target %s is not combine-eligible (status=%r, %s) — '
                'aborting combine to avoid silently losing candidate work',
                decision.target_id,
                target_status,
                refused_reason,
            )
        elif target_is_claimed:
            # Status alone has the same TOCTOU shape one level down: a target
            # can read 'pending' at the check above and be dispatched a moment
            # later. The claimant rides along on the dict already re-read
            # above, so this closes the inner window at no extra I/O.
            refused_reason = COMBINE_REFUSED_CLAIMED
            logger.warning(
                'combine-guard: target %s carries a claimant stamp — aborting '
                'combine to avoid rewriting a task under an agent that may '
                'still be running',
                decision.target_id,
            )
        elif _has_branch_base_sha(target_metadata):
            refused_reason = COMBINE_REFUSED_HAS_BRANCH
            logger.warning(
                'combine-guard: target %s already carries metadata.branch_base_sha '
                '(dispatched into a branch) — aborting combine; rewriting it would '
                'retitle a task whose branch the identity guard then quarantines. '
                'Degrading to create.',
                decision.target_id,
            )
        else:
            refused_reason = None

        if refused_reason is not None:
            # Audit the refusal so it is COUNTABLE, not merely logged: a
            # refusal rate cannot be computed from success records alone. The
            # old.* fields come from the live re-read above — and, thanks to
            # the fingerprint guard ABOVE, they always describe the task the
            # curator actually meant to combine into. The new.* fields record
            # the rewrite that was averted.
            _append_combine_audit(
                project_id=project_id,
                target_id=decision.target_id,
                old_title=target_title,
                old_description=str(target.get('description', '') or ''),
                old_status=target_status,
                new_title=rt.title,
                new_description=rt.description,
                justification=decision.justification,
                context=audit_context,
                refused_reason=refused_reason,
            )
            return None

        # ── Guard: never absorb a gated CANDIDATE into an ungated target ──
        # metadata_mode='merge' fixes the target-side loss only; the
        # candidate's metadata is never written anywhere by this path, so a
        # human decision gate folded into ordinary agent work would still
        # lose its gate status and be dispatched to an architect.
        #
        # Refuse rather than propagate the candidate's markers onto the
        # target: the pure-gate stamp is task_kind='deterministic' +
        # always_escalates=True with before_done DELETED, but under shallow
        # merge a before_done already on the target SURVIVES (the incoming
        # blob carries no such key), so propagation could construct exactly
        # the combination deterministic_task_guard invariant 6 rejects.
        # Degrading to create files the gate as its own task, which is the
        # right conservative outcome for a duplicate human gate.
        #
        # Placed before the success-path _append_combine_audit so this refusal
        # writes no audit record, matching the fingerprint guard above. Only
        # the ELIGIBILITY guard is audited (task 4035): its refusal rate is
        # the operational signal being measured, whereas a gate-metadata or
        # fingerprint refusal means the curator targeted the wrong task —
        # a decision-quality problem the audit's old-vs-new record does not
        # help diagnose. Guard ORDER is what keeps those populations apart:
        # fingerprint runs before eligibility, so a mis-targeted decision
        # exits above and never lands in the audited count.
        if self._is_gate_metadata(candidate_metadata) and not self._is_gate_metadata(
            target_metadata
        ):
            declared = {k: candidate_meta[k] for k in _GATE_MARKER_KEYS if k in candidate_meta}
            # _is_gate_metadata answers False both when the target genuinely
            # has no gate AND when its metadata blob is unparseable/corrupt
            # (permissive-on-parse-failure by design). Distinguish the two in
            # the log text: `target_meta`, parsed above from the SAME
            # `target_metadata` this condition consulted, is None exactly for
            # the unreadable blob. The refuse-and-degrade decision itself is
            # unchanged either way.
            if target_meta is None:
                target_reason = 'the target metadata could not be read (corrupt/unparseable)'
            else:
                target_reason = 'the target does not declare a gate'
            logger.warning(
                'combine-guard: candidate declares an escalation gate (%s) but %s '
                '(target=%s) — aborting combine; a human decision gate must not be '
                'absorbed into an ungated task. Degrading to create.',
                declared,
                target_reason,
                decision.target_id,
            )
            return None

        # Unaudited, like the gate guard: a combine that cannot keep every
        # item must not write, but only a combine every guard above passed
        # reaches here, so an eligibility refusal stays counted.
        if items_after is None:
            logger.warning(
                'combine-guard: target %s or its candidate carries a malformed follow-up '
                'bundle — aborting combine, which could not keep every item. Degrading '
                'to create.',
                decision.target_id,
            )
            return None

        # Unaudited, like the items guard: a dry run, so the post-rewrite write below can fail only on I/O.
        try:
            defect_events = combine_defect_events(target_meta or {}, candidate.defects)
        except DefectWriteRefused as exc:
            logger.warning(
                'combine-guard: target %s cannot take the candidate\'s defect declarations '
                '(%s: %s; refs=%s) — aborting combine. Degrading to create.',
                decision.target_id,
                exc.refusal.value,
                exc.message,
                [defect.ref for defect in candidate.defects],
            )
            return None

        # The curator already produced the coherent rewrite — push it to the
        # backend as structured fields. No prompt, no LLM rewrite at the
        # write boundary; sqlite writes the columns directly. The
        # files_to_modify list is encoded into details (no dedicated
        # column; readers parse it back from the FILES_TO_MODIFY marker —
        # kept for compatibility with existing parsers).
        files_block = '\n'.join(f'  - {f}' for f in rt.files_to_modify)
        details_with_files = f'FILES_TO_MODIFY:\n{files_block}\n\nDETAILS:\n{rt.details}'
        combine_keys: dict[str, Any] = {
            'curator_action': 'combine',
            'curator_justification': decision.justification[:500],
            'combined_at': datetime.now(UTC).isoformat(),
            DECLARED_SCOPE_METADATA_KEY: derive_declared_scope(
                rt.files_to_modify, rt.description, rt.details, basis='combine',
            ).model_dump(),
        }
        if items_after:
            combine_keys[FOLLOWUP_ITEMS_METADATA_KEY] = [
                item.model_dump(mode='json') for item in items_after
            ]
        combine_metadata = json.dumps(combine_keys)

        # ── Audit: persist old-vs-new BEFORE the mutation so we can
        # recover if the write crashes mid-flight.
        _append_combine_audit(
            project_id=project_id,
            target_id=decision.target_id,
            old_title=target_title,
            old_description=str(target.get('description', '') or ''),
            old_status=target_status,
            new_title=rt.title,
            new_description=rt.description,
            justification=decision.justification,
            context=audit_context,
        )

        rewrite = _CombineRewrite(
            title=rt.title, description=rt.description, details=details_with_files,
        )
        try:
            combined = dict(
                await tm.update_task(
                    task_id=decision.target_id,
                    project_root=project_root,
                    metadata=combine_metadata,
                    # Combine MERGES its marker keys into the target's blob; it
                    # does NOT overwrite the blob. Shallow last-write-wins
                    # ({**old, **new}, sqlite_task_backend._merge_metadata) keeps
                    # the keys above authoritative while everything else
                    # already on the target survives: the escalation-gate stamp
                    # (execution_class / operational_mode / task_kind /
                    # always_escalates / gate_escalated_at) plus source,
                    # spawned_from, candidate_key, milestone, model_overrides, …
                    #
                    # Task 3446: under the previous 'replace' this write deleted
                    # every pre-existing key. Task 3426 ("Human gate: …") was
                    # combined into, silently lost always_escalates=True, and was
                    # then dispatched to an architect — a human decision gate
                    # handed to an agent.
                    #
                    # Do NOT "restore" 'replace'. It was never a design choice:
                    # bc4344db10 (task 2751 step-6) mechanically migrated a legacy
                    # bare append=False onto the explicit co-signal the task-2180
                    # metadata-wipe guard demands, annotated "Behaviour-
                    # preserving" — i.e. it inherited the pre-2180 destructive
                    # default rather than selecting it.
                    #
                    # append stays None, so the task-2180 bare-append=False
                    # rejection in _resolve_metadata_mode is still satisfied and
                    # the details path is unaffected (append falsy → replace).
                    metadata_mode='merge',
                    priority=rt.priority,
                    **rewrite,
                )
            )
        except LeakedEnvelopeMarkupError as exc:
            logger.warning(
                'task_curator: combine refused for target=%s: the rewrite carries '
                'leaked tool-call markup in %r',
                decision.target_id,
                exc.column,
                extra={
                    'column': exc.column,
                    'fragment': exc.fragment,
                    'recovered': exc.recovered,
                },
            )
            return None
        except Exception as exc:
            logger.warning(
                'task_curator: combine update failed for target=%s: %s',
                decision.target_id,
                exc,
            )
            return None
        carry = await self._carry_combine_defects(tm, project_root, decision.target_id, defect_events)
        if not hold_scope(candidate_metadata, candidate.priority):
            target_id = decision.target_id
            await self._run_promotion(
                PromotionStage.COMBINED,
                lambda: promote(
                    tm, project_root, int(target_id),
                    by=PromotionCause.COMBINE, ref=ticket_id, emit=self.hold_emit(project_root),
                ),
                project_root=project_root, task_id=target_id, result=combined,
            )
        await self._advise_text_amendment(
            decision.target_id,
            project_root,
            combined,
            text_fields_written(rewrite),
            writer_source=AmendmentWriter.CURATOR_COMBINE,
            agent_id=None,
        )
        return carry

    @staticmethod
    async def _carry_combine_defects(
        tm: Any, project_root: str, target_id: str, events: Sequence[Declare | Sighting],
    ) -> _CombineCarry:
        """Write a combine's defect *events* onto its already-rewritten target."""
        if not events:
            return _CombineCarry.CARRIED
        # The backend core, not self.apply_defect_events: our caller holds the
        # non-reentrant _write_lock that method would take again.
        try:
            await tm.apply_defect_events(target_id, project_root, events)
        except Exception as exc:
            logger.error(
                'task_curator: combine rewrote target=%s but could not write its defect '
                'declarations (refs=%s): %s — creating the candidate as well, to carry them, '
                'so its work is now on two tasks',
                target_id,
                [event.ref for event in events],
                exc,
            )
            return _CombineCarry.STRANDED
        return _CombineCarry.CARRIED

    # ── Write pass-throughs (emit event, no targeted reconciliation) ───

    def _write_lock(self, project_id: str) -> asyncio.Lock:
        """Per-project lock for tasks.json mutations.

        Short-held; covers a single Taskmaster stdio write or an equivalent
        sqlite mutation. Every mutating op (set_task_status, update_task,
        add_dependency, remove_dependency, the actual tm.add_task /
        tm.remove_task calls) takes this lock.
        """
        lock = self._write_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self._write_locks[project_id] = lock
        return lock

    def _curator_lock(self, project_id: str) -> asyncio.Lock:
        """Per-project lock for curator-family operations.

        Taken by ``remove_tasks`` (curator_lock, then write_lock) and by the
        worker's batch path, :meth:`_process_add_tickets_batch_prepared`, so
        curator decisions are mutually exclusive within a project.  Lock
        order: curator_lock BEFORE write_lock.  Short writes
        (set_task_status etc.) never take this lock and so are not blocked
        by an in-flight curator decision.

        On the batch path the span is the contract.  The R4 idempotency
        check, the curate call (an LLM round-trip) and, per ticket, the
        dispatch, :meth:`_persist_worker_outcome`, the ``task_created``
        journal event and the waiter signal all run inside the lock.  So a
        ``remove_tasks`` never observes a created task whose ticket still
        reads ``pending``.

        A cancellation between ``tm.add_task`` and the persist is
        deliberately not shielded.  The restart sweep marks the ticket
        ``failed/server_restart``, and a re-submit collides on the
        ``candidate_key`` partial UNIQUE index, which
        :meth:`_dispatch_ticket_decision` resolves ``combined``.  The
        rationale is decision 9 of
        ``plans/review-all-s11-curator-pipeline-prd.md``.
        """
        lock = self._curator_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self._curator_locks[project_id] = lock
        return lock

    @staticmethod
    def _is_gate_metadata(metadata: Any) -> bool:
        """True when *metadata* declares an escalation gate (task 3446).

        Normalises through ``metadata_dict.py::extract_metadata_dict`` so a JSON-string
        blob, a dict, and ``None`` are all handled by the one shared shape
        policy — never a hand-rolled ``json.loads``. Unparseable or non-dict
        metadata answers False (ungated): the shape WARNING is already emitted
        by the helper, and the permissive answer keeps a malformed blob from
        turning into a hard failure of the combine path.

        The test is VALUE-sensitive, mirroring
        :mod:`deterministic_task_guard`'s own strictness — it uses
        ``always_escalates is True`` precisely so non-bool truthy values
        (``'false'``, ``1``) do NOT satisfy the gate, since ``bool('false')``
        is True and would silently accept the opposite of the caller's
        intent. Reading the same keys loosely here would let a task the guard
        considers ungated be treated as gated (and vice versa).
        """
        meta = extract_metadata_dict(metadata, source='TaskInterceptor._is_gate_metadata')
        if not meta:
            return False
        return (
            meta.get('always_escalates') is True
            or meta.get('operational_mode') == 'gate'
            or meta.get('execution_class') == 'operational'
        )

    @staticmethod
    def _inject_routing_override(metadata: Any, reason: str) -> dict:
        """Return a metadata dict with ``routing_override_reason`` set to *reason*.

        Builds on ``metadata_dict.py::fresh_metadata_copy`` to normalise the incoming
        shape (absent or unreadable → fresh dict) before writing the key, so
        the result is always a plain dict ready for JSON serialisation.

        **Data loss note**: when *metadata* is present but cannot be parsed
        as a JSON-object (e.g. a bare list, an unparseable string), the
        original value is discarded and a fresh dict is used.  A WARNING is
        emitted in that case so the loss is visible in logs and greppable.
        Without an override the same malformed metadata is stored as-is in
        the ticket blob, so enabling an override would otherwise silently
        change behaviour for such inputs.
        """
        meta = fresh_metadata_copy(metadata, site='routing-override')
        meta['routing_override_reason'] = reason
        return meta

    @staticmethod
    def _attach_possible_scope_mismatch(
        kwargs: dict[str, Any],
        verdict: PathGuardVerdict,
        *,
        source: str = 'prose',
    ) -> None:
        """Attach a ``possible_scope_mismatch`` advisory marker to ``kwargs['metadata']``.

        Task 2206: the PROSE-ADVISORY counterpart to :meth:`_inject_routing_override`
        — normalises the existing ``kwargs['metadata']`` (via
        ``metadata_dict.py::fresh_metadata_copy``: absent or unreadable → fresh dict,
        unreadable input discarded with a WARNING, same as the override path)
        into a plain dict, sets ``possible_scope_mismatch``, and writes the
        result back into ``kwargs['metadata']`` in place.

        Called from :meth:`_path_guard_or_skip`, which runs BEFORE
        ``submit_task`` pops ``kwargs['metadata']`` and serialises it into the
        ticket blob — so this in-place mutation is sufficient to carry the
        marker onto the task the curator creates from that ticket, when one
        is created, with no new plumbing.  It does not reach a ``combine``
        target: :meth:`_execute_combine` never copies a candidate's
        ``possible_scope_mismatch``; it writes only the ``curator_*`` markers,
        ``declared_scope`` and ``followup_items`` (task 4159).

        *source* names the PROVENANCE of the finding and is the marker's only
        discriminator between them: ``'prose'`` (the default, so every
        pre-existing caller is unchanged byte-for-byte) for the task-2206
        repo-relative prose hit, ``'soft-signal'`` for the task-3122
        adjudicator-confirmed fileless finding.  ONE key serves both
        deliberately: ``possible_scope_mismatch`` is the sole member of
        ``recon_write_policy.CLEARABLE_ANNOTATION_KEYS``, a frozen-by-default
        allowlist (task 2684) whose contract is that a NEWLY introduced
        metadata key stays BLOCKED on terminal tasks until deliberately
        added — so a second marker key would be silently un-clearable there,
        and would force every consumer to read two keys where one suffices.
        """
        meta = fresh_metadata_copy(kwargs.get('metadata'), site='scope-mismatch-advisory')
        meta['possible_scope_mismatch'] = {
            'matched_paths': list(verdict.matched_paths),
            'suggested_project': verdict.suggested_project,
            'source': source,
        }
        kwargs['metadata'] = meta

    @staticmethod
    def _attach_cross_repo_marker(kwargs: dict[str, Any], owner: str) -> None:
        """Tag ``kwargs['metadata']`` as a cross-repo deliverable (task 3004).

        Set when every declared ``metadata.files`` entry is owned by ONE other
        project (:meth:`_all_files_foreign_owner` / :func:`all_files_foreign_owner`):
        the task's own branch is legitimately empty because the deliverable
        lands on *owner*'s branch, so this is NOT a scope error.  Mirrors
        :meth:`_attach_possible_scope_mismatch`'s in-place metadata
        normalisation (via ``metadata_dict.py::fresh_metadata_copy``: absent or unreadable
        → fresh dict, unreadable input discarded with a WARNING) and, like
        it, runs inside :meth:`_path_guard_or_skip` BEFORE
        ``submit_task`` serialises ``kwargs['metadata']`` into the ticket blob,
        so the in-place write carries the marker with no new plumbing.

        The orchestrator pre-merge narrowing gate reads ``metadata.cross_repo``
        + ``cross_repo_project`` to route the task to
        ``OutcomeKind.plan_files_cross_repo`` instead of flagging 'files not
        touched'.
        """
        meta = fresh_metadata_copy(kwargs.get('metadata'), site='cross-repo-marker')
        meta['cross_repo'] = True
        meta['cross_repo_project'] = owner
        kwargs['metadata'] = meta

    async def _check_escalation_idempotency(
        self,
        *,
        lookup: R4Lookup | None,
        project_root: str,
        metadata,
    ) -> R4Verdict:
        """R4 for one ticket's metadata (``r4_idempotency.py::check_r4``); no hit when it cannot run.

        *lookup* is the batch's, None without a backend. A lookup that raised falls through to
        CREATE with every item, logged here.
        """
        meta = extract_metadata_dict(metadata, source='TaskInterceptor._check_escalation_idempotency')
        if not meta or lookup is None:
            return R4Verdict()
        try:
            verdict = await check_r4(lookup, project_root, meta)
        except Exception:
            logger.warning(
                'r4: metadata lookup failed during idempotency check',
                exc_info=True,
            )
            return R4Verdict()
        if verdict.hit is not None:
            logger.warning(
                'r4: idempotency hit — returning existing task %s (%s) for '
                'escalation_id=%s suggestion_hash=%s',
                verdict.hit.task_id,
                verdict.match,
                meta.get('escalation_id'),
                meta.get('suggestion_hash'),
            )
        return verdict

    async def submit_task(
        self, project_root: str, *, agent_id: str | None = None, **kwargs: Any
    ) -> dict:
        """Phase-1 of the two-phase add: persist a ticket and return its id immediately.

        ``agent_id`` identifies the caller that initiated this write (derived
        from the MCP context by the tool handler). It is captured as an
        explicit keyword-only parameter — out of ``**kwargs`` — so it never
        enters the blob's kwargs nor reaches ``tm.add_task``. It rides the
        blob only as creation attribution, beside the ``_causation_id`` from
        *metadata*, so the outcome's creation-journal row names who submitted
        it and under which run.

        The curator decision (drop / combine / create) is deferred to the
        single-worker queue so concurrent callers never contend on a long LLM
        round-trip. Use ``resolve_ticket`` to block until the worker decides.

        Returns ``{'ticket': 'tkt_<id>'}`` so callers can poll or block via
        ``resolve_ticket``. Does NOT call ``tm.add_task``.

        Cancellation caveat
        -------------------
        If ``close()`` cancels the worker while ``tm.add_task`` is already
        mid-flight, the task may be written to ``tasks.json`` but the ticket
        row stays ``pending`` (the worker was interrupted before
        ``mark_resolved``).  On the next ``start()``, that ticket is marked
        ``failed/server_restart``.  A re-submit with the same title and files
        then collides on the ``candidate_key`` index and resolves
        ``combined`` (decision 9 of
        ``plans/review-all-s11-curator-pipeline-prd.md``).  A retry that
        changes either is not caught there: supply ``escalation_id`` +
        ``suggestion_hash`` metadata so the R4 gate short-circuits it.
        """
        if self._closed:
            return {
                'error': 'TaskInterceptor is closed; cannot submit new tasks',
                'error_type': 'ClosedError',
            }

        if self._ticket_store is None:
            return {
                'error': 'ticket_store not configured; cannot use submit_task',
                'error_type': 'ConfigError',
            }

        if err := await self._backlog_gate(project_root):
            return err

        project_id = resolve_project_id(project_root)

        # Pop and normalise routing_override_reason BEFORE the guard so it
        # never leaks into the ticket-blob kwargs or tm.add_task.  Stripping
        # ensures whitespace-only values are treated as absent.
        routing_override_reason = str(
            kwargs.pop('routing_override_reason', '') or ''
        ).strip()

        # First, so no reader of this submission on either creation path, the path guard's
        # candidate included, sees a caller-sent follow-up key (plans/follow-up-filing-shape-prd.md
        # §3 decision 3).
        if 'metadata' in kwargs:
            try:
                kwargs['metadata'] = _with_derived_bundle_keys(kwargs['metadata'])
            except FollowupBundleInvalid as exc:
                return FollowupItemsRefusedError(exc).to_error_dict()

        # Path-scope guard: reject before persisting if the candidate references
        # paths owned by another project.  The guard runs for every project
        # (including dark_factory) against the always-present prefix registry
        # (defaults to ProjectPrefixRegistry.default(), task 2208).  Rejections
        # also fire a scope_violation escalation when the escalator is configured.
        # Must run before kwargs.pop('metadata') below so the helper can read metadata.
        if err := await self._path_guard_or_skip(
            kwargs, project_root, project_id,
            routing_override_reason=routing_override_reason,
        ):
            return err

        metadata = kwargs.pop('metadata', None)
        incoming_metadata = coerce_task_metadata(metadata)
        if 'deferral' in (incoming_metadata or {}):
            return DeferralWriteAuthorityError(None).to_error_dict()
        if (violation := stamp_violation({}, incoming_metadata or {}, replace=False)) is not None:
            return DeclaredScopeWriteAuthorityError(None, violation).to_error_dict()
        # Before the planning_mode split, so both creation paths refuse
        # synchronously, before a ticket or a row is written.
        try:
            require_creation_floor(incoming_metadata)
        except DefectCreationRefused as exc:
            return exc.to_error_dict()

        # Inject the override reason into task metadata (both the normal ticket
        # path and the planning_mode path benefit from this placement).  When no
        # override was supplied the metadata dict is left untouched.
        if routing_override_reason:
            metadata = self._inject_routing_override(metadata, routing_override_reason)

        # Operational-routing boundary coercion (task 2802/β) — direct-path
        # TWIN of the server/tools.py boundary coercion. Placed before the
        # planning_mode split so this ONE call covers both the direct-normal
        # and direct-planning_mode interceptor paths (callers that bypass
        # tools.py). Idempotent, so for MCP-tool callers — where tools.py has
        # already coerced before delegating — re-running here is a no-op; the
        # twin's real job is the direct caller. Distinct from
        # _dispatch_ticket_decision's pure_gate_stamped call
        # (the curator's untagged-substring route_deterministic fallback),
        # which is a different mechanism, not this declared-tag coercion.
        # The routing notice is derived here so it is right whichever layer
        # (tools.py or this twin) converted; the curator's route_deterministic
        # converts after this response is built, so it never carries one.
        metadata = inject_operational_routing(metadata)
        routing_notice = pure_gate_routing_notice(metadata)
        attribution = CreationAttribution.from_submission(metadata, agent_id)
        metadata = _with_declared_scope_stamp(metadata, kwargs)

        planning_mode = bool(kwargs.pop('planning_mode', False))
        if planning_mode:
            result = await self._submit_task_planning_mode(
                project_root=project_root,
                project_id=project_id,
                kwargs=kwargs,
                metadata=metadata,
                attribution=attribution,
            )
            if routing_notice and interceptor_write_succeeded(result):
                return {**result, **routing_notice}
            return result

        # Serialise the full call payload so the worker can reconstruct it.
        # Stored as a canonical JSON blob: {project_root, kwargs, metadata}.
        # No default=str: non-JSON-native values (e.g. datetime, Path, enum)
        # must fail fast here with a TypeError so the caller gets a structured
        # ValidationError rather than silently storing a mangled blob that the
        # worker cannot faithfully execute.
        try:
            blob = json.dumps(
                {
                    'project_root': project_root,
                    'kwargs': kwargs,
                    'metadata': metadata,
                    'creation_attribution': attribution.to_blob_value(),
                }
            )
        except (TypeError, ValueError) as exc:
            return {
                'error': f'submit_task: non-serialisable argument — {exc}',
                'error_type': 'ValidationError',
            }

        ticket_id = await self._ticket_store.submit(
            project_id=project_id,
            candidate_json=blob,
        )
        self._enqueue_ticket(project_id, ticket_id)
        return {'ticket': ticket_id, **routing_notice}

    async def _submit_task_planning_mode(
        self,
        *,
        project_root: str,
        project_id: str,
        kwargs: dict[str, Any],
        metadata: Any,
        attribution: CreationAttribution,
    ) -> dict:
        """Synchronous, curator-bypassing path for batched human decomposition.

        Creates the task directly via ``tm.add_task(status='deferred')`` — a
        single committed INSERT that lands the row already in ``deferred`` so
        the orchestrator scheduler cannot claim it before the planner finishes
        wiring up siblings and dependencies.  There is no transient ``pending``
        state for a concurrent reader (the polling orchestrator) to observe and
        dispatch.  The planner releases the batch by calling ``commit_planning``
        (deferred → pending) once all sibling tasks and dependencies are in
        place.

        Skips the ticket store, the per-project curator queue, and the curator
        LLM round-trip entirely.  Persists ``human_decomposed=True`` in task
        metadata as a forensic marker so future curator hooks on status
        transitions can defensively skip these tasks, and the ``planning``
        deferral record attributed to the submitter.

        A birth the hold rule matches is born deferred AND held behind the
        follow-up holder, and journals ``followup_held``. Since every planning
        birth carries ``human_decomposed``, only a marked finding-set member
        matches (plans/follow-up-filing-shape-prd.md §3 decision 9). A
        follow-up birth whose spawned_from parent is unfinished is also born
        depending on it (docs/task-authoring.md §3.5).

        Returns ``{'task_id', 'status', 'planning_mode'}`` synchronously, plus
        ``held_by``, the holder's id, when the birth was held. A failure of the
        parent read, the hold or the insert returns ``{'error', 'error_type'}``,
        and the submitted task is not created.
        """
        normalized_metadata: dict[str, Any]
        if metadata is None:
            normalized_metadata = {}
        elif isinstance(metadata, str):
            try:
                parsed = json.loads(metadata)
            except (TypeError, ValueError) as exc:
                return {
                    'error': f'submit_task[planning_mode]: metadata JSON-decode failed: {exc}',
                    'error_type': 'ValidationError',
                }
            if not isinstance(parsed, dict):
                return {
                    'error': 'submit_task[planning_mode]: metadata must decode to an object',
                    'error_type': 'ValidationError',
                }
            normalized_metadata = parsed
        elif isinstance(metadata, Mapping):
            normalized_metadata = dict(metadata)
        else:
            return {
                'error': 'submit_task[planning_mode]: metadata must be a dict or JSON string',
                'error_type': 'ValidationError',
            }
        normalized_metadata['human_decomposed'] = True
        normalized_metadata['deferral'] = deferral_gate.planning_birth_record(
            stamped_by=attribution.agent_id, now=datetime.now(UTC),
        )
        try:
            json.dumps(normalized_metadata)
        except (TypeError, ValueError) as exc:
            return {
                'error': f'submit_task[planning_mode]: metadata not JSON-serialisable: {exc}',
                'error_type': 'ValidationError',
            }

        tm = await self._ensure_taskmaster()
        task_id_str: str | None = None
        async with self._write_lock(project_id):
            try:
                parent_kwargs = await with_unfinished_parent_edge(tm, project_root, kwargs, normalized_metadata)
                held_kwargs, held_metadata, birth_holder = await hold_birth(
                    tm, project_root, self._followup_holders, parent_kwargs, normalized_metadata,
                )
                add_result = await tm.add_task(
                    project_root=project_root,
                    metadata=json.dumps(held_metadata),
                    status='deferred',
                    **held_kwargs,
                )
            except DuplicateCandidateKeyError as exc:
                # The partial UNIQUE index rejected this insert — resolve as
                # a combine pointing at the surviving row rather than
                # reintroducing the duplicate via a generic error dict.
                existing_id = str(exc.existing_id) if exc.existing_id is not None else None
                await self._journal_creation_outcome(
                    project_root=project_root,
                    status=TicketStatus.COMBINED,
                    task_id=existing_id,
                    attribution=attribution,
                    ticket_id=None,
                    path='planning_mode',
                )
                return {
                    'task_id': existing_id,
                    'status': exc.existing_status,
                    'combined': True,
                    'planning_mode': True,
                }
            except Exception as exc:
                logger.exception(
                    'submit_task[planning_mode]: the parent read, the hold or tm.add_task failed for project=%s',
                    project_id,
                )
                return {'error': str(exc), 'error_type': type(exc).__name__}

            task_id_str = str(add_result['id'])
            await record_followup_on_parent(tm, project_root, held_metadata, task_id_str)

        event = self._make_event(
            EventType.task_created,
            project_root,
            {'operation': 'add_task', 'task_id': task_id_str, 'planning_mode': True},
        )
        await self._journal(event)
        if birth_holder is not None:
            await self._journal_followup_held(project_root, task_id_str, birth_holder)
        await self._journal_creation_outcome(
            project_root=project_root,
            status=TicketStatus.CREATED,
            task_id=task_id_str,
            attribution=attribution,
            ticket_id=None,
            path='planning_mode',
        )

        return {
            'task_id': task_id_str,
            'status': 'deferred',
            'planning_mode': True,
            **({} if birth_holder is None else {_HELD_BY_RESULT_KEY: str(birth_holder)}),
        }

    async def _journal_followup_held(self, project_root: str, task_id: str, holder_id: int | str) -> None:
        """The ``followup_held`` event of a birth :func:`hold_birth` held, from either creation path."""
        await self._journal(self._make_event(
            EventType.followup_held, project_root, {'task_id': task_id, 'holder_id': str(holder_id)},
        ))

    async def resolve_ticket(
        self,
        ticket: str,
        project_root: str,
        timeout_seconds: float | None = None,
    ) -> dict:
        """Phase 2 of the two-phase add: answer *ticket*'s outcome, waiting while it is ``pending``.

        ``status`` is a :class:`~fused_memory.middleware.ticket_store.TicketStatus`.
        An OPEN answer (``pending``, ``awaiting_curation``) is not a decision:
        it carries ``ticket`` and a ``reason`` (a
        :class:`~fused_memory.middleware.ticket_store.ResolveReason`, or a
        parked row's own reason) and never ``task_id``, and the row is left
        unchanged. A TERMINAL answer is the row as stored,
        ``{status, task_id?, reason?}``, never ``result_json``. With no row to
        read the answer is ``failed`` without a ``task_id`` key. The caller
        rule is ``skills/_shared/ticket-failure-handling.md``.

        A ``pending`` row is waited on for up to *timeout_seconds* (no limit
        when None), then re-read. Each waiter registers its own event before
        the first read, so no signal is lost between them. The worker,
        :meth:`cancel_ticket`, the worker-liveness reaper
        (:meth:`TicketJanitor.tick`, via ``signal_ticket_resolved``) and
        :meth:`close` wake waiters.
        """
        if self._ticket_store is None:
            return {'status': TicketStatus.FAILED, 'reason': ResolveReason.STORE_NOT_CONFIGURED}
        event = asyncio.Event()
        self._ticket_events.setdefault(ticket, []).append(event)
        try:
            row = await self._ticket_store.get(ticket)
            if row is not None and row['status'] == TicketStatus.PENDING:
                wait_reason = await _wait_for_ticket_signal(event, timeout_seconds)
                row = await self._ticket_store.get(ticket)
                if row is not None and row['status'] == TicketStatus.PENDING:
                    return _open_ticket_answer(TicketStatus.PENDING, ticket, wait_reason)
        except RuntimeError as exc:
            logger.debug('resolve_ticket: ticket_store closed while reading %s: %s', ticket, exc)
            return _open_ticket_answer(TicketStatus.PENDING, ticket, ResolveReason.STORE_UNAVAILABLE)
        finally:
            self._discard_ticket_event(ticket, event)
        if row is None:
            return {'status': TicketStatus.FAILED, 'reason': ResolveReason.UNKNOWN_TICKET}
        return _resolve_answer(row, ticket=ticket)

    def _discard_ticket_event(self, ticket: str, event: asyncio.Event) -> None:
        """Drop one waiter's event, leaving other waiters' events registered."""
        events = self._ticket_events.get(ticket)
        if events is None:
            return
        with contextlib.suppress(ValueError):
            events.remove(event)
        if not events:
            self._ticket_events.pop(ticket, None)

    async def list_tickets(
        self,
        *,
        project_root: str,
        status: str | None = None,
        since: datetime | None = None,
        limit: int = 500,
    ) -> dict:
        """Return recent submit_task tickets for ``project_root``.

        Thin wrapper around :meth:`TicketStore.list_tickets` that resolves
        the project_id and shapes each row for at-a-glance triage. See
        :func:`fused_memory.server.tools._summarise_ticket_row` for the
        per-row shape.
        """
        if self._ticket_store is None:
            return {
                'error': 'ticket_store not configured; cannot use list_tickets',
                'error_type': 'ConfigError',
            }
        project_id = resolve_project_id(project_root)
        rows = await self._ticket_store.list_tickets(
            project_id=project_id,
            status=status,
            since=since,
            limit=max(1, min(limit, 2000)),
        )
        return {
            'project_id': project_id,
            'count': len(rows),
            'rows': rows,
        }

    async def get_ticket_row(self, ticket_id: str) -> dict | None:
        """Return the ticket row for ``ticket_id``, or None if it does not exist.

        A PURE READ: no wait, no mutation, no created_at window. It is the
        existence authority for ``tkt_`` claims in the completion-claim
        verification gate (task 3142,
        :mod:`fused_memory.services.completion_claim_gate`).

        Deliberately NOT :meth:`list_tickets`, which the task text named:
        list_tickets defaults to a 7-day window and requires a project_root, so
        it would report a genuine but older ticket as absent (a FALSE
        unverified verdict) and would force a project-scoping choice.
        :meth:`TicketStore.get` is a primary-key lookup over the single shared
        ``tickets.db``, so it is window-free, exact and project-agnostic — and
        the row it returns NAMES its owning ``project_id``, which is what lets
        a cross-project claim (esc-3085-1 instance (2): a reify agent claiming
        a dark_factory ticket) be adjudicated without knowing the writer's
        project.

        None means only "the registry has no such ticket". A missing store
        raises :class:`TicketStoreNotConfiguredError` instead, so a caller
        cannot mistake misconfiguration for absence; the gate would otherwise
        report every ``tkt_`` claim as a fabricated ticket.
        """
        if self._ticket_store is None:
            raise TicketStoreNotConfiguredError(
                f'ticket_store not configured; existence of ticket {ticket_id} '
                f'cannot be read',
            )
        return await self._ticket_store.get(ticket_id)

    async def cancel_ticket(self, ticket_id: str) -> dict:
        """Cancel a pending or parked (``awaiting_curation``) curator ticket by ticket_id.

        Four outcome shapes (v1 contract):

        * **config_error** — ticket store not configured (server misconfiguration):
                             ``{'error': 'ticket_store not configured',
                                'error_type': 'ConfigError', 'ticket_id': ticket_id}``
        * **not_found** — ticket does not exist:
                          ``{'error': 'not_found', 'ticket_id': ticket_id}``
        * **no_op** — ticket row exists but is already terminal (including
                      TOCTOU race):
                      ``{'status': <current>, 'ticket_id': ticket_id, 'no_op': True}``
        * **cancelled** — ticket was pending or parked and we won the race → marks it
                          cancelled, signals any resolve_ticket waiter, returns
                          ``{'status': 'cancelled', 'ticket_id': ticket_id}``

        v1 trade-off: in-flight curator/LLM calls are NOT interrupted.
        ``_prepare_ticket`` drops non-pending rows when the worker dequeues
        them, so queued-but-not-started tickets are cleaned up automatically.

        Race handling: ``mark_resolved`` has a ``WHERE status IN (pending, awaiting_curation)`` guard
        and returns ``False`` if a concurrent writer terminated the ticket
        between our ``get`` and the ``UPDATE``.  In that case we re-fetch the
        actual status and return the no_op shape so callers always see the
        persisted truth.  We call ``_signal_ticket_event`` regardless; if the
        race winner already signalled, it is a harmless no-op on an empty list.
        """
        if self._ticket_store is None:
            return {
                'error': 'ticket_store not configured',
                'error_type': 'ConfigError',
                'ticket_id': ticket_id,
            }
        row = await self._ticket_store.get(ticket_id)
        if row is None:
            return {'error': 'not_found', 'ticket_id': ticket_id}
        if row['status'] not in OPEN_TICKET_STATUSES:
            return {'status': row['status'], 'ticket_id': ticket_id, 'no_op': True}
        did_cancel = await self._ticket_store.mark_resolved(
            ticket_id, status=TicketStatus.CANCELLED, reason='user_cancelled',
            from_statuses=tuple(OPEN_TICKET_STATUSES),
        )
        self._signal_ticket_event(ticket_id)
        if not did_cancel:
            # TOCTOU race: concurrent writer terminated the ticket between our
            # get() and the UPDATE.  Re-fetch the actual status and return the
            # no_op shape so callers see the persisted truth.
            row = await self._ticket_store.get(ticket_id)
            if row is None:
                return {'error': 'not_found', 'ticket_id': ticket_id}
            logger.info(
                'cancel_ticket: lost race for ticket %s, current status=%s',
                ticket_id,
                row['status'],
            )
            return {'status': row['status'], 'ticket_id': ticket_id, 'no_op': True}
        logger.info('cancel_ticket: cancelled %s ticket %s', row['status'], ticket_id)
        return {'status': TicketStatus.CANCELLED, 'ticket_id': ticket_id}

    async def requeue_awaiting_curation_ticket(self, project_id: str, ticket_id: str) -> bool:
        """Hand a parked ticket back to *project_id*'s curator worker for another attempt.

        The ticket janitor's drain target. Returns ``True`` only when this call
        flipped the row ``awaiting_curation`` → ``pending`` and enqueued it;
        anything else (not parked, unknown, already requeued, interceptor
        closed) returns ``False`` and changes nothing.
        """
        if self._closed or self._ticket_store is None:
            return False
        if not await self._ticket_store.requeue_awaiting_curation(ticket_id):
            return False
        self._enqueue_ticket(project_id, ticket_id)
        return True

    def _enqueue_ticket(self, project_id: str, ticket_id: str) -> None:
        queue = self._ticket_queues.setdefault(project_id, asyncio.Queue())
        # Mark intent BEFORE the put so a janitor tick that lands between the
        # row write and _start_worker_if_needed sees the project as "alive"
        # (worker about to spawn) rather than reaping the pending row.
        self._worker_intent.add(project_id)
        queue.put_nowait(ticket_id)
        self._start_worker_if_needed(project_id)

    def _start_worker_if_needed(self, project_id: str) -> None:
        """Lazily start the per-project curator worker asyncio.Task if not running.

        One worker per project_id so a slow LLM on project A does not delay
        add_task traffic on project B.  Within a project, tickets are still
        serialised (one curator.curate_prepared() batch at a time).

        Workers are intentionally NOT added to ``_background_tasks``: they are
        long-running infinite-loop tasks.  Adding them would cause ``drain()``
        to block forever.  Lifecycle is managed explicitly by ``close()``.

        TOCTOU safety: ``_closed`` is re-checked here (not only in
        ``submit_task``) so a worker created in the window between
        ``submit_task``'s closed check and ``close()`` completing is never
        left running untracked.  When closed, we simply don't start a new
        worker; the already-queued ticket will be marked
        ``failed/server_restart`` by the next ``start()`` call.
        """
        if self._ticket_store is None:
            return
        if self._closed:
            return
        existing = self._worker_tasks.get(project_id)
        if existing is None or existing.done():
            self._worker_tasks[project_id] = asyncio.create_task(
                self._curator_worker(project_id),
                name=f'task-interceptor-curator-worker-{project_id}',
            )
        # Spawn-race shield released — a real Task now backs this project.
        self._worker_intent.discard(project_id)

    def is_worker_alive(self, project_id: str) -> bool:
        """Return True iff the per-project curator worker is alive or about
        to spawn.

        Used by :class:`TicketJanitor` as the liveness probe for the
        worker-dead reaper. Treats a project in ``_worker_intent`` as alive
        to close the spawn-race window between ``submit_task`` enqueueing a
        ticket and ``_start_worker_if_needed`` actually creating the Task.
        """
        if project_id in self._worker_intent:
            return True
        task = self._worker_tasks.get(project_id)
        if task is None:
            return False
        return not task.done()

    async def _curator_worker(self, project_id: str) -> None:
        """Drain pending tickets for *project_id* from its per-project queue.

        Builds each batch with a token-budgeted accumulator: blocks on
        ``queue.get()`` for the first ticket, then opportunistically drains
        more via ``queue.get_nowait()`` while both ``len(batch) < batch_max``
        AND the running prompt-token estimate stays under the soft
        :attr:`CuratorConfig.batch_token_threshold`.  When the next prepared
        candidate would push the batch over the threshold, it is parked as
        ``lookahead_ticket_id`` and processed first in the next cycle (where
        it is re-prepared so its corpus snapshot stays fresh).

        Failure handling: an exception escaping the batch is logged, every
        ticket in it is marked ``failed/curator_failed`` (best-effort) and its
        waiters are signalled so ``resolve_ticket`` callers are not blocked
        forever. The worker never waits for the curator to recover: a
        submission the curator could not judge comes back as a ``defer``
        decision, which parks the ticket durably (``awaiting_curation``) for
        the ticket janitor to requeue.

        Independent workers per project restore the per-project fairness of
        the old curator_lock approach: project B is never blocked by a slow
        LLM call for project A.

        Lifecycle: cancellable; ``close()`` cancels all worker tasks and
        awaits them so in-flight work is not silently dropped.
        """
        queue = self._ticket_queues.setdefault(project_id, asyncio.Queue())
        curator_cfg = getattr(self._config, 'curator', None)
        # Defaults mirror CuratorConfig: batch_max=5, batch_token_threshold=50_000.
        # Falling back to the documented defaults (instead of disabling the
        # batch path) keeps tests without explicit config exercising the same
        # code path that runs in production.
        _raw = getattr(curator_cfg, 'batch_max', None)
        batch_max: int = (
            _raw if isinstance(_raw, int) and not isinstance(_raw, bool) and _raw >= 1 else 5
        )
        _tt = getattr(curator_cfg, 'batch_token_threshold', None)
        threshold_tokens: int = (
            _tt if isinstance(_tt, int) and not isinstance(_tt, bool) and _tt >= 1 else 50_000
        )

        # Carries one ticket between cycles when adding it would have pushed
        # the previous batch over the token threshold.  Stored as a bare
        # ticket_id (NOT a prepared bundle) so the next cycle re-prepares it
        # under the fresh curator_lock — avoids dispatching against a corpus
        # snapshot that went stale across cycles.
        lookahead_ticket_id: str | None = None

        try:
            while True:
                # Resolve the first ticket of this cycle: prefer the carried-
                # over lookahead from the previous cycle.  Otherwise block.
                if lookahead_ticket_id is not None:
                    first_ticket_id: str = lookahead_ticket_id
                    lookahead_ticket_id = None
                else:
                    first_ticket_id = await queue.get()

                batch_ticket_ids: list[str] = [first_ticket_id]
                try:
                    prepared_batch: list[_PreparedTicket] = []
                    first_prepared = await self._prepare_ticket(first_ticket_id)
                    if first_prepared is not None:
                        prepared_batch.append(first_prepared)
                        batch_tokens = first_prepared.prompt_tokens
                    else:
                        # _prepare_ticket already wrote terminal + signalled.
                        batch_tokens = 0

                    # Opportunistic drain with token-budget gate.  First-ticket-
                    # always-included is preserved by the threshold check
                    # gating only AFTER the first prepared sits in the batch.
                    while len(prepared_batch) < batch_max:
                        try:
                            tid = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        prep = await self._prepare_ticket(tid)
                        if prep is None:
                            # Skipped (missing/terminal/bad-json) — queue
                            # accounting still needs the get to be balanced.
                            queue.task_done()
                            continue
                        if prepared_batch and batch_tokens + prep.prompt_tokens > threshold_tokens:
                            # Park as lookahead; do NOT add to batch.  The
                            # corresponding queue.task_done() runs below in
                            # the success/finally branch only for tickets
                            # that *were* in batch_ticket_ids.  This ticket
                            # was got() but not task_done()'d — instead we
                            # re-claim it as the first ticket of the next
                            # cycle and balance with task_done() then.
                            lookahead_ticket_id = tid
                            break
                        prepared_batch.append(prep)
                        batch_ticket_ids.append(tid)
                        batch_tokens += prep.prompt_tokens

                    if prepared_batch:
                        await self._process_add_tickets_batch_prepared(
                            prepared_batch,
                        )
                except Exception:
                    logger.exception(
                        '_curator_worker: unhandled error processing batch '
                        'of %d tickets for project %s',
                        len(batch_ticket_ids),
                        project_id,
                    )
                    # Terminalise every ticket in the batch so they don't sit
                    # ``pending`` waiting for a wall-clock janitor sweep —
                    # ``mark_resolved`` is best-effort (suppress) so the
                    # signal-waiters guarantee below holds even if the store
                    # is closed mid-shutdown.
                    if self._ticket_store is not None:
                        for tid in batch_ticket_ids:
                            with contextlib.suppress(Exception):
                                await self._ticket_store.mark_resolved(
                                    tid,
                                    status=TicketStatus.FAILED,
                                    reason='curator_failed',
                                )
                    # Signal so resolve_ticket callers are not blocked forever
                    # when _process_add_tickets_batch_prepared raised before
                    # mark_resolved + signal for each ticket.
                    for tid in batch_ticket_ids:
                        self._signal_ticket_event(tid)
                finally:
                    # Balance queue.task_done() for every ticket we got() in
                    # this cycle's batch.
                    for _ in batch_ticket_ids:
                        queue.task_done()
        except asyncio.CancelledError:
            pass

    async def _prepare_ticket(self, ticket_id: str) -> _PreparedTicket | None:
        """Load + parse a ticket and prepare its curator corpus.

        Returns ``None`` if the ticket is missing, already terminal, or has
        bad ``candidate_json``.  In the bad-JSON case the ticket is marked
        ``failed`` and waiters are signalled before returning ``None``.

        Returns a populated :class:`_PreparedTicket` for valid tickets.
        ``prepared`` is ``None`` only when the ticket has no title (the
        curator cannot judge it) or there is no curator yet. A
        ``prepare_candidate`` that raises yields
        :meth:`PreparedCandidate.corpus_failed`, which the pipeline defers.
        """
        if self._ticket_store is None:
            return None
        row = await self._ticket_store.get(ticket_id)
        if row is None:
            logger.warning(
                '_prepare_ticket: ticket %s not found in store, skipping',
                ticket_id,
            )
            return None
        if row['status'] != TicketStatus.PENDING:
            logger.warning(
                '_prepare_ticket: ticket %s already terminal (%s), skipping',
                ticket_id,
                row['status'],
            )
            return None

        try:
            blob = json.loads(row['candidate_json'])
        except Exception:
            logger.exception(
                '_prepare_ticket: bad candidate_json for %s',
                ticket_id,
            )
            await self._ticket_store.mark_resolved(
                ticket_id,
                status=TicketStatus.FAILED,
                reason='bad_candidate_json',
            )
            self._signal_ticket_event(ticket_id)
            return None

        project_root: str = blob['project_root']
        kwargs: dict = dict(blob.get('kwargs', {}))
        metadata = blob.get('metadata')
        project_id = resolve_project_id(project_root)

        kwargs_for_candidate = dict(kwargs)
        if metadata is not None:
            kwargs_for_candidate['metadata'] = metadata
        candidate = self._build_candidate(kwargs_for_candidate)

        prepared: PreparedCandidate | None = None
        if candidate is not None:
            curator = await self._get_curator()
            if curator is not None:
                prepared = await _prepare_bundle(
                    curator, candidate,
                    ticket_id=ticket_id, project_id=project_id, project_root=project_root,
                )

        return _PreparedTicket(
            ticket_id=ticket_id,
            project_root=project_root,
            project_id=project_id,
            kwargs=kwargs,
            metadata=metadata,
            candidate=candidate,
            prepared=prepared,
            attribution=CreationAttribution.from_blob_value(blob.get('creation_attribution')),
        )

    async def _dispatch_ticket_decision(
        self,
        *,
        ticket_id: str,
        project_root: str,
        project_id: str,
        candidate: CandidateTask | None,
        decision: CuratorDecision | None,
        kwargs: dict,
        metadata: Any,
        curator: Any,  # TaskCurator | None
        curator_unavailable: CuratorUnavailable | None = None,
    ) -> tuple[str, str | None, str | None, dict | None]:
        """Execute the refuse/defer/drop/combine/create dispatch for one curator decision.

        Returns (status, task_id, reason, result_dict).
        *curator_unavailable* is why *curator* is None, as the batch saw it when
        it fetched the curator, so a create's reason, its ``dedupe_skipped``
        marker and its persisted fail-open mode all read one snapshot. Left
        unset with no curator, it is read here.
        A ``defer`` returns ``TicketStatus.AWAITING_CURATION`` and creates nothing.
        Does NOT persist, signal, journal, or commit — the caller does, via
        :meth:`_persist_worker_outcome`. The one journal written here is the
        ``task_created`` of a follow-up holder this create mints, which
        ``FollowupHolders`` journals as it mints. A create born held carries
        ``result_dict[_HELD_BY_RESULT_KEY]``, the holder's id: the caller journals
        ``followup_held`` from it, and it persists in the ticket's ``result_json``.

        The one dispatch chokepoint, reached from the worker's batch path,
        :meth:`_process_add_tickets_batch_prepared`. A create that no usable
        curator verdict judged, or one judged over a pool no corpus stream read,
        is stamped ``metadata.dedupe_skipped`` here
        (:func:`_dedupe_skipped_reason`), and a healthy curated create its
        complexity hint
        (``curator_complexity_hint.py::with_complexity_hint``).
        """
        if decision is not None and decision.action == 'refuse':
            # Deterministic refusal (cancelled-premise blocklist / recon premise
            # guard): the candidate's premise is dead. Unlike 'drop' — which means
            # "fold into existing target task N" and needs a target — this creates
            # NOTHING and must never reach tm.add_task.
            #
            # Checked FIRST, ahead of the drop branch, so a refusal carrying a
            # stray target_id cannot be shadowed into the dedupe path and silently
            # reported as 'combined'.
            #
            # task_id is None so _format_ticket_result omits the key entirely — a
            # caller therefore cannot mistake a refusal for a creation. That makes
            # `reason` the only legibility channel reaching the caller (result_json
            # is deliberately not exposed), so it states outright that no task was
            # created.
            logger.info(
                'ticket %s: curator REFUSED the candidate (no task created): %s',
                ticket_id, decision.justification,
            )
            result_dict = {
                'id': None,
                'title': candidate.title if candidate else '',
                'created': False,
                'refused': True,
                'action': 'refuse',
                'justification': decision.justification,
            }
            return (
                TicketStatus.REFUSED,
                None,
                f'refused (no task created): {decision.justification}',
                result_dict,
            )

        if decision is not None and decision.action == 'defer':
            logger.info('ticket %s: curation deferred, parking it: %s', ticket_id, decision.justification)
            return (TicketStatus.AWAITING_CURATION, None, decision.justification, None)

        if decision is not None and decision.action == 'drop' and decision.target_id:
            # Drop: fold candidate into the existing target task (status='combined').
            # Preserves legacy result shape for the add_task facade.
            result_dict = {
                'id': decision.target_id,
                'title': candidate.title if candidate else '',
                'deduplicated': True,
                'action': 'drop',
                'justification': decision.justification,
            }
            return (
                TicketStatus.COMBINED,
                decision.target_id,
                f'drop: {decision.justification}',
                result_dict,
            )

        if (
            decision is not None and decision.action == 'combine' and decision.target_id
            and candidate is not None
        ):
            # Combine: rewrite target task under write_lock, spawn reembed background task.
            async with self._write_lock(project_id):
                # candidate_metadata is this ticket's post-inject_operational_routing
                # submission metadata — the same value stamped by
                # pure_gate_stamped and serialised into tm.add_task
                # below. _execute_combine reads it to refuse absorbing a gated
                # candidate into an ungated target (task 3446).
                carry = await self._execute_combine(
                    project_root, decision,
                    candidate=candidate, ticket_id=ticket_id, candidate_metadata=metadata,
                )
            if carry is not None and decision.rewritten_task is not None and curator is not None:
                rt_candidate = CandidateTask.from_rewritten_task(decision.rewritten_task)
                bg = asyncio.create_task(
                    curator.reembed_task(
                        decision.target_id,
                        rt_candidate,
                        project_id,
                    ),
                    name=f'curator-reembed-{decision.target_id}',
                )
                self._background_tasks.add(bg)
                bg.add_done_callback(lambda t: self._background_tasks.discard(t))
            if carry is _CombineCarry.CARRIED:
                result_dict = {
                    'id': decision.target_id,
                    'title': (
                        decision.rewritten_task.title
                        if decision.rewritten_task
                        else (candidate.title if candidate else '')
                    ),
                    'deduplicated': True,
                    'action': 'combine',
                    'justification': decision.justification,
                }
                return (
                    TicketStatus.COMBINED,
                    decision.target_id,
                    f'combine: {decision.justification}',
                    result_dict,
                )
            # Nothing written, or the declarations were stranded: create the candidate.

        if decision is not None and decision.action == 'route_deterministic':
            # Operational-ask registry match (filing-policy gate): stamp
            # metadata as a deterministic PURE-GATE and fall through to the
            # ordinary create path below.
            metadata = pure_gate_stamped(
                fresh_metadata_copy(metadata, site='deterministic-pure-gate'),
                PureGateTrigger.OPERATIONAL_ASK_REGISTRY,
            )

        # ── Create task ───────────────────────────────────────────────
        status: str = TicketStatus.FAILED
        task_id: str | None = None
        reason: str | None = None
        result_dict: dict | None = None

        if curator is None and curator_unavailable is None:
            curator_unavailable = self._curator_unavailable()
        skipped_reason = _dedupe_skipped_reason(decision, curator_unavailable=curator_unavailable)
        if skipped_reason is not None:
            metadata = {
                **fresh_metadata_copy(metadata, site='dedupe-skipped-marker'),
                **dedupe_skipped_marker(skipped_reason, at=datetime.now(UTC)),
            }
        metadata = with_complexity_hint(metadata, title=kwargs.get('title'), decision=decision)

        tm = await self._ensure_taskmaster()

        async with self._write_lock(project_id):
            kwargs = await with_unfinished_parent_edge(tm, project_root, kwargs, metadata)
            kwargs, metadata, birth_holder = await hold_birth(
                tm, project_root, self._followup_holders, kwargs, metadata,
            )
            metadata_json: str | None = None
            if metadata:
                metadata_json = metadata if isinstance(metadata, str) else json.dumps(metadata)
            try:
                try:
                    result = await tm.add_task(
                        project_root=project_root,
                        metadata=metadata_json,
                        **kwargs,
                    )
                    atomic_metadata_written = metadata_json is not None
                except TypeError:
                    # Legacy two-step fallback for a backend whose add_task()
                    # doesn't accept metadata= (see
                    # test_add_task_falls_back_to_two_step_on_typeerror).
                    # Nested inside the outer try so a collision on THIS
                    # retry also resolves as 'combined' below rather than
                    # escaping this method uncaught.
                    result = await tm.add_task(project_root=project_root, **kwargs)
                    atomic_metadata_written = False
            except DuplicateCandidateKeyError as exc:
                # The partial UNIQUE index on (tag, candidate_key) rejected
                # this insert — resolve as a combine pointing at the
                # surviving row rather than falling through to 'failed'
                # (PRD decision #3: a collision is not a failure). Covers
                # both the primary add_task() call and its TypeError
                # fallback retry above.
                existing_id = (
                    str(exc.existing_id) if exc.existing_id is not None else None
                )
                result_dict = {
                    'id': existing_id,
                    'title': candidate.title if candidate else '',
                    'deduplicated': True,
                    'action': 'candidate_key_collision',
                    'justification': 'candidate_key_collision',
                }
                return (
                    TicketStatus.COMBINED,
                    existing_id,
                    'candidate_key_collision',
                    result_dict,
                )

            # The task backend's add_task is contractually guaranteed to return
            # an AddTaskResult DTO with a non-empty `id` — anything else raises
            # TaskmasterError, which propagates out of the try block above.
            task_id_str = str(result['id'])
            # ── Latch success immediately — post-create errors must NOT
            # downgrade this to 'failed'. Once tm.add_task returns, the
            # task exists in tasks.json; marking the ticket 'failed' would
            # strand the task and cause duplicate-on-retry.
            task_id = task_id_str
            status = TicketStatus.CREATED
            reason = _create_reason(decision, curator_unavailable=curator_unavailable)
            result_dict = dict(result)
            if birth_holder is not None:
                result_dict[_HELD_BY_RESULT_KEY] = str(birth_holder)
            await record_followup_on_parent(tm, project_root, metadata, task_id_str)

            if metadata_json and task_id_str and not atomic_metadata_written:
                try:
                    await tm.update_task(
                        task_id=task_id_str,
                        metadata=metadata_json,
                        project_root=project_root,
                    )
                except Exception as e:
                    logger.warning(
                        '_dispatch_ticket_decision: metadata follow-up for %s failed: %s',
                        task_id_str,
                        e,
                    )
            if birth_holder is None and kwargs.get('dependencies'):
                await self._run_promotion(
                    PromotionStage.DEPENDENCIES,
                    lambda: promote_dependencies_of(
                        tm, project_root, int(task_id_str), emit=self.hold_emit(project_root),
                    ),
                    project_root=project_root, task_id=task_id_str, result=result_dict,
                    warnings_key='post_create_warnings',
                )

            # note_created + record_task under curator_lock + write_lock
            # (R3 invariant): by holding curator_lock across curate_prepared()
            # → note_created, concurrent curator calls cannot race on a stale
            # in-memory snapshot.
            # Each is wrapped independently: a failure appends to
            # post_create_warnings and is logged, but does NOT flip status.
            if curator is not None and candidate is not None and task_id_str:
                # task_id_str truthy ↔ we took the else-branch above, so
                # result_dict was assigned; assert to satisfy the type checker.
                assert result_dict is not None
                try:
                    curator.note_created(project_id, candidate, task_id_str)
                except Exception as exc:
                    logger.warning(
                        '_dispatch_ticket_decision: curator.note_created failed for %s: %s',
                        task_id_str,
                        exc,
                    )
                    result_dict.setdefault('post_create_warnings', []).append(
                        {'stage': 'note_created', 'error': str(exc)}
                    )
                try:
                    await curator.record_task(task_id_str, candidate, project_id)
                except Exception as exc:
                    logger.warning(
                        '_dispatch_ticket_decision: curator.record_task failed for %s',
                        task_id_str,
                        exc_info=True,
                    )
                    result_dict.setdefault('post_create_warnings', []).append(
                        {'stage': 'record_task', 'error': str(exc)}
                    )

        if birth_holder is None and external_dependencies({'metadata': metadata}):
            await self._run_promotion(
                PromotionStage.EXTERNAL_DEPENDENCIES,
                lambda: self._promote_external_dependencies_of(tm, project_root, task_id_str),
                project_root=project_root, task_id=task_id_str, result=result_dict,
                warnings_key='post_create_warnings',
            )

        if (
            decision is not None and decision.degraded_by_zot
            and curator is not None and candidate is not None
        ):
            # After the write lock: the task is latched, and the sweep's embed,
            # corpus query and escalation I/O must not stall every other write.
            assert task_id is not None and result_dict is not None
            await self._flag_zot_duplicate(
                tm=tm,
                project_root=project_root,
                project_id=project_id,
                task_id=task_id,
                candidate=candidate,
                decision=decision,
                curator=curator,
                result_dict=result_dict,
            )

        return (status, task_id, reason, result_dict)

    async def _flag_zot_duplicate(
        self,
        *,
        tm: Any,
        project_root: str,
        project_id: str,
        task_id: str,
        candidate: CandidateTask,
        decision: CuratorDecision,
        curator: CorpusSearcher,
        result_dict: dict,
    ) -> None:
        """Flag a near-duplicate of a create whose curator dedupe a ZOT hang skipped.

        Advisory and best-effort: the task already exists, so a failure here is
        a ``post_create_warnings`` entry and never changes the ticket status.
        A sweep that could not run is such a warning, never "no duplicate".
        Runs outside the write lock; only the stamp itself takes it.
        """
        curator_cfg = self._config.curator if self._config is not None else CuratorConfig()
        if not curator_cfg.zot_duplicate_sweep_enabled:
            return
        try:
            finding = await sweep_zot_duplicate(
                curator,
                project_id=project_id,
                task_id=task_id,
                title=candidate.title,
                description=candidate.description,
                files_to_modify=candidate.files_to_modify,
                read_statuses=lambda ids: tm.get_statuses(project_root, ids=ids),
                threshold=curator_cfg.zot_duplicate_score_threshold,
                limit=curator_cfg.zot_duplicate_search_limit,
            )
        except Exception as exc:
            logger.warning(
                '_flag_zot_duplicate: duplicate sweep for %s could not run; '
                'duplicate status unknown', task_id, exc_info=True,
            )
            result_dict.setdefault('post_create_warnings', []).append(
                {'stage': 'zot_duplicate_sweep', 'error': str(exc)}
            )
            return
        if finding is None:
            return
        logger.info(
            'zot duplicate sweep: task %s ~ task %s (score %.3f, zot escalation %s)',
            finding.task_id, finding.duplicate_task_id, finding.score,
            decision.zot_escalation_id,
        )
        stamped = False
        try:
            async with self._write_lock(project_id):
                await tm.update_task(
                    task_id=task_id,
                    metadata=json.dumps(build_duplicate_metadata(
                        finding, zot_escalation_id=decision.zot_escalation_id,
                    )),
                    metadata_mode='merge',
                    project_root=project_root,
                )
            stamped = True
        except Exception as exc:
            logger.warning(
                '_flag_zot_duplicate: stamping %s failed', task_id, exc_info=True,
            )
            result_dict.setdefault('post_create_warnings', []).append(
                {'stage': 'zot_duplicate_stamp', 'error': str(exc)}
            )
        if self._escalator is None:
            return
        try:
            await self._escalator.report_zot_duplicate(
                project_root=project_root,
                project_id=project_id,
                finding=finding,
                candidate_title=candidate.title,
                zot_escalation_id=decision.zot_escalation_id,
                stamped=stamped,
            )
        except Exception as exc:
            logger.warning(
                '_flag_zot_duplicate: escalating duplicate of %s failed', task_id,
                exc_info=True,
            )
            result_dict.setdefault('post_create_warnings', []).append(
                {'stage': 'zot_duplicate_escalation', 'error': str(exc)}
            )

    def _curation_retry_policy(self) -> CurationRetryPolicy:
        return CurationRetryPolicy.from_config(
            self._config.curator if self._config is not None else CuratorConfig(),
        )

    async def _persist_worker_outcome(
        self,
        ticket_id: str,
        *,
        decision: CuratorDecision | None,
        status: str,
        task_id: str | None,
        reason: str | None,
        result_dict: dict | None,
        caller: str,
        project_root: str | None,
        attribution: CreationAttribution,
        curator_unavailable: CuratorUnavailable | None,
    ) -> bool:
        """Persist what the dispatch decided: park a deferral, otherwise write the terminal."""
        if status != TicketStatus.AWAITING_CURATION:
            return await self._persist_worker_terminal(
                ticket_id, status=status, task_id=task_id, reason=reason,
                result_dict=result_dict, caller=caller, project_root=project_root,
                attribution=attribution, model_verdict=_model_verdict_landed(decision, status),
                fail_open_mode=_fail_open_mode_landed(
                    decision, status, curator_unavailable=curator_unavailable,
                ),
            )
        assert self._ticket_store is not None
        assert decision is not None and decision.defer_reason is not None, (
            f'ticket {ticket_id}: only a defer decision parks, got {decision!r}'
        )
        attempts = await asyncio.shield(self._ticket_store.mark_awaiting_curation(
            ticket_id,
            reason=decision.defer_reason,
            policy=self._curation_retry_policy(),
            error=decision.defer_error,
        ))
        return attempts is not None

    async def _persist_worker_terminal(
        self,
        ticket_id: str,
        *,
        status: str,
        task_id: str | None,
        reason: str | None,
        result_dict: dict | None,
        caller: str,
        project_root: str | None = None,
        attribution: CreationAttribution = UNATTRIBUTED,
        model_verdict: bool = False,
        fail_open_mode: FailOpenMode | None = None,
    ) -> bool:
        """Persist a worker's terminal status via asyncio.shield and warn on orphan-race.

        Wraps ``asyncio.shield(self._ticket_store.mark_resolved(...))`` and
        logs a WARNING when the call returns ``False`` AND ``status == 'created'``
        AND ``task_id`` is non-None.  That combination indicates an orphan-race:
        ``tm.add_task`` succeeded (the task is live in tasks.json) but a
        concurrent ``cancel_ticket`` call won the row-level race and the ticket
        is now ``cancelled`` with ``task_id=NULL``.

        Then writes the outcome's creation-journal row whatever
        ``mark_resolved`` returned: in the orphan-race case the backend write
        still happened, so the task it minted or folded into is real.

        Args:
            caller: Short label identifying which worker step invoked this
                helper (``'add_tickets_batch'`` or
                ``'add_tickets_batch_idempotency'``).  Included in the
                orphan-race WARNING so production logs remain greppable
                per-caller.

        Returns:
            The ``bool`` returned by ``mark_resolved`` (``True`` if the row was
            still pending and the UPDATE landed; ``False`` if a concurrent writer
            already terminalized it).
        """
        # All callers guard against _ticket_store being None before reaching here.
        assert self._ticket_store is not None
        resolved = await asyncio.shield(
            self._ticket_store.mark_resolved(
                ticket_id,
                status=status,
                task_id=task_id,
                reason=reason,
                result_json=json.dumps(result_dict) if result_dict is not None else None,
                model_verdict=model_verdict,
                fail_open_mode=fail_open_mode,
            )
        )
        if not resolved and status == TicketStatus.CREATED and task_id is not None:
            logger.warning(
                'orphan-race: ticket %s — '
                'tm.add_task created task %s but ticket row was terminalized '
                'by a concurrent writer (likely cancel_ticket); task is live '
                'in tasks.json, recover via journal task_created event '
                '[caller=%s]',
                ticket_id,
                task_id,
                caller,
            )
        await self._journal_creation_outcome(
            project_root=project_root,
            status=status,
            task_id=task_id,
            attribution=attribution,
            ticket_id=ticket_id,
            path='curator',
        )
        return resolved

    async def _resolve_batch_edge(
        self,
        edge: CuratorDecision,
        sibling: _TicketLifecycle,
        *,
        ticket: _PreparedTicket,
        candidate: CandidateTask,
    ) -> CuratorDecision:
        """The decision *ticket*'s drop or combine onto *sibling*, already dispatched, dispatches as.

        Either edge parks with a parked sibling. A drop lands on any task the
        sibling resolved to, and is audited. A combine rewrites only a task the
        sibling created, through :meth:`_execute_combine` and so every combine
        guard; ``batch_target_index`` stays set, so its audit row is
        batch-internal. An edge with nothing to land on is created on its own,
        and a combine that could not be made is audited as refused.
        *candidate* is *ticket*'s.
        """
        onto_sibling = f'batch_target_index (ticket={sibling.ticket.ticket_id}): {edge.justification}'
        sibling_task = sibling.task_id
        match edge.action, _sibling_outcome(sibling):
            case 'drop' | 'combine', DeferReason() as reason:
                return CuratorDecision.deferred(reason, error=_parked_sibling_error(sibling))
            case 'drop', _SiblingOutcome.CREATED | _SiblingOutcome.RESOLVED if sibling_task:
                drop = CuratorDecision(
                    action='drop', target_id=sibling_task, justification=onto_sibling,
                    model_judged=edge.model_judged,
                )
                await self._audit_drop_onto_sibling(
                    drop, sibling_task, ticket=ticket, candidate=candidate,
                )
                return drop
            case 'drop', _:
                logger.warning(
                    '_resolve_batch_edge: ticket %s drops onto ticket %s, which has no '
                    'task; degrading to create',
                    ticket.ticket_id,
                    sibling.ticket.ticket_id,
                )
                return CuratorDecision(
                    action='create',
                    justification='batch-sibling-failed: degraded to create',
                    degraded=True,
                )
            case 'combine', _SiblingOutcome.CREATED:
                return dataclasses.replace(
                    edge, target_id=sibling_task, justification=onto_sibling,
                )
            case 'combine', _:
                await self._audit_unmade_batch_combine(edge, sibling, ticket=ticket, candidate=candidate)
                return CuratorDecision(
                    action='create',
                    justification=(
                        f'{COMBINE_REFUSED_BATCH_TARGET_NOT_CREATE}: ticket '
                        f'{sibling.ticket.ticket_id} was {sibling.status}, not created; '
                        f'{edge.justification}'
                    ),
                    degraded=True,
                )
            case _:
                return edge

    async def _audit_drop_onto_sibling(
        self,
        drop: CuratorDecision,
        target_id: str,
        *,
        ticket: _PreparedTicket,
        candidate: CandidateTask,
    ) -> None:
        """Audit *ticket*'s drop onto *target_id*, the task its batch sibling resolved to.

        A drop rewrites nothing, so ``new`` repeats ``old``, read live from the
        target, and its items are the target's before and after, or none when
        its stored bundle is malformed. Best-effort like every audit row: a
        failed read logs a WARNING, writes no row, and never changes the drop.
        The append runs off the event loop.
        """
        try:
            tm = await self._ensure_taskmaster()
            target = _extract_task_dict(await tm.get_task(target_id, ticket.project_root))
        except Exception as exc:
            logger.warning('combine-audit: drop target=%s could not be read: %s', target_id, exc)
            return
        if target is None:
            logger.warning('combine-audit: drop target=%s returned no task dict', target_id)
            return
        title = str(target.get('title', '') or '')
        description = str(target.get('description', '') or '')
        context = _drop_fold(
            ticket_id=ticket.ticket_id,
            target_title=title,
            target_meta=coerce_task_metadata(target.get('metadata')) or {},
            candidate=candidate,
            candidate_meta=extract_metadata_dict(
                ticket.metadata, source='TaskInterceptor._audit_drop_onto_sibling',
            ) or {},
        )
        await asyncio.to_thread(
            _append_combine_audit,
            project_id=ticket.project_id,
            target_id=target_id,
            old_title=title,
            old_description=description,
            old_status=str(target.get('status', '') or ''),
            new_title=title,
            new_description=description,
            justification=drop.justification,
            context=context,
        )

    @staticmethod
    async def _audit_unmade_batch_combine(
        edge: CuratorDecision,
        sibling: _TicketLifecycle,
        *,
        ticket: _PreparedTicket,
        candidate: CandidateTask,
    ) -> None:
        """Audit *ticket*'s combine into *sibling*, refused because the sibling was not created.

        ``old`` is the sibling's candidate, which has no task status; the row
        names the sibling's ticket and the status it ended in, and
        ``target_id`` the task it resolved to, if any. The candidate is created
        with its own items, so ``items_after`` is its keys and nothing is lost.
        The append runs off the event loop.
        """
        logger.warning(
            '_resolve_batch_edge: ticket %s combines into ticket %s, which was %s and '
            'not created; creating it on its own',
            ticket.ticket_id,
            sibling.ticket.ticket_id,
            sibling.status,
        )
        origin = sibling.ticket.candidate
        old_title, old_description = (origin.title, origin.description) if origin else ('', '')
        rewrite = edge.rewritten_task
        new_title, new_description = (rewrite.title, rewrite.description) if rewrite else ('', '')
        context, _ = _combine_fold(
            edge,
            ticket_id=ticket.ticket_id,
            target_title=old_title,
            target_meta={},
            candidate=candidate,
            candidate_meta=extract_metadata_dict(
                ticket.metadata, source='TaskInterceptor._audit_unmade_batch_combine',
            ) or {},
        )
        unmade = _UnmadeSibling(ticket_id=sibling.ticket.ticket_id, ticket_status=sibling.status or '')
        await asyncio.to_thread(
            _append_combine_audit,
            project_id=ticket.project_id,
            target_id=sibling.task_id,
            old_title=old_title,
            old_description=old_description,
            old_status='',
            new_title=new_title,
            new_description=new_description,
            justification=edge.justification,
            context=dataclasses.replace(context, unmade_sibling=unmade),
            refused_reason=COMBINE_REFUSED_BATCH_TARGET_NOT_CREATE,
        )

    async def _process_add_tickets_batch_prepared(
        self,
        prepared_tickets: list[_PreparedTicket],
    ) -> None:
        """Run the full curator + write pipeline for a batch of pre-prepared tickets.

        Calls :meth:`TaskCurator.curate_prepared` once for all candidates
        (re-using the already-built corpus pools carried on each
        :class:`_PreparedTicket`), then dispatches each per-ticket decision
        under a single ``_curator_lock`` acquisition (R3 invariant).  All
        tickets in a batch must share the same project_id — guaranteed by the
        per-project queue draining in :meth:`_curator_worker`.

        Terminal status values written (per ticket):
        - ``created``  — task was created via ``tm.add_task``
        - ``combined`` — candidate was folded into an existing task (drop/combine)
        - ``failed``   — an unrecoverable error occurred for that ticket

        Per-ticket failures are isolated: one ticket failing does not prevent
        other tickets from being processed.

        ``curate_prepared`` returns one decision per bundle and raises only a
        pool error (``POOL_UNAVAILABLE_ERRORS``) or ``CancelledError``: every
        other curator failure is decided inside it. A pool error from the
        curator's LLM call is decided there too, one defer per bundle, so the
        pool arm here serves only a pool error raised elsewhere in the
        pipeline, deferring every curatable ticket under the pool's reason. A
        submission the curator could not judge parks ``awaiting_curation``,
        and a within-batch drop or combine onto a parked sibling parks with
        it; nothing is created for them. :meth:`_resolve_batch_edge` says what
        every other within-batch edge dispatches as.
        """
        if self._ticket_store is None:
            return
        if not prepared_tickets:
            return

        # All tickets in the batch must share project_id (per-project queue
        # invariant).  Reject mixed-project batches defensively.
        project_id = prepared_tickets[0].project_id
        project_root = prepared_tickets[0].project_root
        ticket_data = [t for t in prepared_tickets if t.project_id == project_id]
        if len(ticket_data) != len(prepared_tickets):
            for t in prepared_tickets:
                if t.project_id != project_id:
                    logger.warning(
                        '_process_add_tickets_batch_prepared: ticket %s has '
                        'project_id=%s, expected %s; skipping',
                        t.ticket_id,
                        t.project_id,
                        project_id,
                    )

        # ── Curator + dispatch under a single curator_lock ─────────────────────
        async with self._curator_lock(project_id):
            curator = await self._get_curator()
            curator_unavailable = self._curator_unavailable() if curator is None else None

            # ── R4 idempotency checks (per-ticket, before curator call) ──────
            # A ticket whose work a live task already carries resolves
            # 'combined' onto it and is excluded from the curate call; one
            # carrying some live items is filed with the rest. No task is
            # written between these checks, so they share one R4Lookup and
            # its single scan of the live follow-up items.
            r4_lookup = None if self.taskmaster is None else R4Lookup(self.taskmaster)
            active_ticket_data: list[_PreparedTicket] = []
            for t in ticket_data:
                verdict = await self._check_escalation_idempotency(
                    lookup=r4_lookup,
                    project_root=t.project_root,
                    metadata=t.metadata,
                )
                if verdict.hit is not None:
                    await self._persist_worker_terminal(
                        t.ticket_id,
                        status=TicketStatus.COMBINED,
                        task_id=str(verdict.hit.task_id),
                        reason='idempotency_hit',
                        result_dict=verdict.hit_result(),
                        caller='add_tickets_batch_idempotency',
                        project_root=t.project_root,
                        attribution=t.attribution,
                    )
                    self._signal_ticket_event(t.ticket_id)
                else:
                    active_ticket_data.append(t.keeping(verdict) if verdict.partial else t)
            ticket_data = active_ticket_data

            if not ticket_data:
                return  # All tickets short-circuited by idempotency

            # Build one lifecycle record per active ticket — the single
            # source of truth for that ticket's decision, within-batch-drop
            # target, and resolved terminal.  Replaces the
            # historical non_none-space / ticket_data-space parallel arrays
            # entirely (see _TicketLifecycle docstring).
            records: list[_TicketLifecycle] = [
                _TicketLifecycle(ticket=t) for t in ticket_data
            ]

            # Curatable slice: every record whose ticket has a candidate, while
            # a curator exists. A ticket prepared before the curator could be
            # built gets its bundle now. Built as one fused loop so
            # curatable_records and curatable_bundles stay index-aligned — the
            # invariant curate_prepared's positional response relies on.
            curatable_records: list[_TicketLifecycle] = []
            curatable_bundles: list[PreparedCandidate] = []
            if curator is not None:
                for r in records:
                    candidate = r.ticket.candidate
                    if candidate is None:
                        continue
                    bundle = r.ticket.prepared
                    if bundle is None:
                        bundle = await _prepare_bundle(
                            curator, candidate,
                            ticket_id=r.ticket.ticket_id, project_id=project_id,
                            project_root=project_root,
                        )
                    curatable_records.append(r)
                    curatable_bundles.append(bundle)

            # One pipeline for the whole slice. curate_prepared returns one
            # decision per bundle and raises only a pool error or
            # CancelledError; every other curator failure is already decided.
            if curator is not None and curatable_bundles:
                try:
                    batch_decisions = await curator.curate_prepared(
                        curatable_bundles,
                        project_id,
                        project_root,
                    )
                    if len(batch_decisions) != len(curatable_records):
                        logger.error(
                            '_process_add_tickets_batch_prepared: curate_prepared '
                            'returned %d decision(s) for %d bundle(s) of project %s; '
                            'deferring every one of them',
                            len(batch_decisions), len(curatable_records), project_id,
                        )
                        mismatch = (
                            f'curate_prepared returned {len(batch_decisions)} decision(s) '
                            f'for {len(curatable_records)} bundle(s)'
                        )
                        batch_decisions = [
                            CuratorDecision.deferred(DeferReason.CURATOR_RAISED, error=mismatch)
                            for _ in curatable_records
                        ]
                    # Attach each returned decision to its record and resolve
                    # batch_target_index — a position WITHIN curatable_records
                    # (the slice the curator actually saw) — to a DIRECT
                    # reference to that sibling record.  No arithmetic and no
                    # second index space: the topological dispatch below
                    # reads rec.target.task_id / rec.target.dispatched
                    # straight off the object.
                    for rec, bd in zip(curatable_records, batch_decisions, strict=True):
                        if bd.batch_target_index is not None:
                            local_bti = bd.batch_target_index
                            if 0 <= local_bti < len(curatable_records):
                                rec.decision = bd
                                rec.target = curatable_records[local_bti]
                            else:
                                # Out-of-range within the curatable slice:
                                # degrade to create to avoid substituting a
                                # wrong task_id.
                                logger.warning(
                                    '_process_add_tickets_batch_prepared: '
                                    'batch_target_index=%d out of curatable '
                                    'range [0, %d) for ticket %s; degrading '
                                    'to create',
                                    local_bti,
                                    len(curatable_records),
                                    rec.ticket.ticket_id,
                                )
                                rec.decision = CuratorDecision(
                                    action='create',
                                    justification=(f'batch-target-out-of-range: local={local_bti}'),
                                    degraded=True,
                                )
                                rec.target = None
                        else:
                            rec.decision = bd
                            rec.target = None
                except POOL_UNAVAILABLE_ERRORS as exc:
                    logger.warning(
                        '_process_add_tickets_batch_prepared: curator pool unavailable '
                        'for project %s; deferring %d candidates: %s',
                        project_id, len(curatable_records), exc,
                    )
                    for rec in curatable_records:
                        rec.decision = CuratorDecision.deferred(
                            pool_defer_reason(exc), error=exception_summary(exc),
                        )
                        rec.target = None

            # ── Topologically-ordered dispatch ────────────────────────────────
            # Records with a target wait for that target to be dispatched
            # first so we can substitute the target's task_id into the
            # dependent's mark_resolved.  We use an iterative pass that
            # drains records that are ready (target already dispatched or no
            # target at all).  After each full pass we check for progress; if
            # none is made (all remaining records form a cycle), we coerce
            # them to create and drain.  Cycles should not occur in practice
            # because _parse_batch_decisions already degrades cycles, but we
            # handle them defensively here too.
            pending: list[_TicketLifecycle] = list(records)

            while pending:
                made_progress = False
                still_pending: list[_TicketLifecycle] = []
                for rec in pending:
                    dec = rec.decision
                    target = rec.target

                    # Can dispatch if: no target, OR target already dispatched.
                    if target is not None and not target.dispatched:
                        still_pending.append(rec)
                        continue

                    t = rec.ticket
                    effective_decision = dec
                    if dec is not None and target is not None and t.candidate is not None:
                        effective_decision = await self._resolve_batch_edge(
                            dec, target, ticket=t, candidate=t.candidate,
                        )

                    status = TicketStatus.FAILED
                    task_id: str | None = None
                    reason: str | None = None
                    result_dict: dict | None = None

                    try:
                        (
                            status,
                            task_id,
                            reason,
                            result_dict,
                        ) = await self._dispatch_ticket_decision(
                            ticket_id=t.ticket_id,
                            project_root=t.project_root,
                            project_id=project_id,
                            candidate=t.candidate,
                            decision=effective_decision,
                            kwargs=t.kwargs,
                            metadata=t.metadata,
                            curator=curator,
                            curator_unavailable=curator_unavailable,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.exception(
                            '_process_add_tickets_batch_prepared: dispatch failed for ticket %s',
                            t.ticket_id,
                        )
                        status = TicketStatus.FAILED
                        reason = str(exc)
                        task_id = None
                        result_dict = None

                    if t.r4_dropped:
                        result_dict = {
                            **(result_dict or {}),
                            'idempotency_dropped_items': [d.to_record() for d in t.r4_dropped],
                        }
                        logger.info(
                            'r4: ticket %s filed without %d item(s) already live: %s',
                            t.ticket_id, len(t.r4_dropped),
                            ', '.join(f'{d.key}->{d.owner.task_id}' for d in t.r4_dropped),
                        )

                    await self._persist_worker_outcome(
                        t.ticket_id,
                        decision=effective_decision,
                        status=status,
                        task_id=task_id,
                        reason=reason,
                        result_dict=result_dict,
                        caller='add_tickets_batch',
                        project_root=t.project_root,
                        attribution=t.attribution,
                        curator_unavailable=curator_unavailable,
                    )

                    # Emit journal event and schedule commit (create path only).
                    if status == TicketStatus.CREATED and task_id:
                        event = self._make_event(
                            EventType.task_created,
                            t.project_root,
                            {'operation': 'add_task', 'task_id': task_id},
                        )
                        await self._journal(event)
                        if result_dict is not None and _HELD_BY_RESULT_KEY in result_dict:
                            await self._journal_followup_held(
                                t.project_root, task_id, result_dict[_HELD_BY_RESULT_KEY],
                            )

                    self._signal_ticket_event(t.ticket_id)

                    # Record this ticket's result for downstream sibling edges.
                    rec.decision = effective_decision
                    rec.status = status
                    rec.task_id = task_id
                    rec.dispatched = True
                    made_progress = True

                pending = still_pending

                if pending and not made_progress:
                    # Remaining records form a cycle (should not happen after
                    # parser cycle detection, but handle defensively).
                    logger.warning(
                        '_process_add_tickets_batch_prepared: cycle in '
                        'batch_target_index graph for project %s; coercing '
                        '%d items to create',
                        project_id,
                        len(pending),
                    )
                    for rec in pending:
                        rec.decision = CuratorDecision(
                            action='create',
                            justification='batch-cycle: coerced to create',
                            degraded=True,
                        )
                        rec.target = None
                    # Don't update pending — the next iteration will drain them.

    def _signal_ticket_event(self, ticket_id: str) -> None:
        """Wake all callers waiting on resolve_ticket for this ticket.

        Pops the entire event list for *ticket_id* atomically so no caller is
        signalled twice.  Invariant: after this call there is no entry for
        *ticket_id* in ``_ticket_events``; ``resolve_ticket``'s ``finally``
        block harmlessly no-ops its subsequent ``evs.remove()`` attempt on the
        already-popped (and discarded) list via ``contextlib.suppress(ValueError)``.
        This pop-then-set ordering is intentional: asyncio is single-threaded, so
        there is no true data race, but the explicit pop makes the ownership
        transfer clear and prevents a future refactor from accidentally re-adding
        an already-signalled event.
        """
        events = self._ticket_events.pop(ticket_id, None)
        if events:
            for event in events:
                event.set()

    async def update_task(
        self,
        task_id: str,
        project_root: str,
        *,
        agent_id: str | None = None,
        client_op_id: str | None = None,
        expected_text_fp: str | None = None,
        **kwargs: Any,
    ) -> dict:
        """Write task metadata through all interceptor gates.

        ``agent_id`` identifies the caller that initiated this write (derived
        from the MCP context by the tool handler). It is captured as an
        explicit keyword-only parameter — out of ``**kwargs`` — so it is never
        forwarded to the Taskmaster backend nor journalled alongside the other
        kwargs; it is a read accessor for downstream consumers (W5-ζ
        ReconWritePolicy, W5-η).

        Gates (run in order; each returns early with a structured error dict on rejection):

        1. The SqliteTaskBackend write-authority floor (task C1) — unconditionally
           rejects a non-None ``status``, and rejects any add, change or removal of
           ``metadata.done_provenance``: unconditionally in merge/additive/default
           mode, and under ``metadata_mode='replace'`` unless the payload carries
           the stored value verbatim (checked in-transaction). It raises
           :class:`~fused_memory.backends.task_backend_errors.StatusWriteAuthorityError`
           / :class:`~fused_memory.backends.task_backend_errors.DoneProvenanceWriteAuthorityError`;
           caught below and converted via ``.to_error_dict()`` into the canonical
           ``{'success': False, 'error': 'status_via_update_task' | 'done_provenance_via_update_task',
           'task_id': …, …}`` shape defined in ``task_backend_errors.py`` (task C2).
           Any add, alter or removal of ``metadata.deferral`` raises
           ``DeferralWriteAuthorityError``, returned the same way, and so does
           any add, change or removal of ``metadata.defects`` /
           ``metadata.defect_test_retirements`` (the same carry-verbatim rule as
           ``done_provenance``): :class:`~fused_memory.backends.task_backend_errors.DefectRecordsWriteAuthorityError`,
           ``error='defect_records_via_update_task'``, for every caller.
           The backend also rejects a metadata payload that is not a JSON object,
           in every mode, with
           :class:`~fused_memory.backends.task_backend_errors.MetadataNotAnObjectError`,
           converted the same way to the canonical
           ``{'success': False, 'error': 'metadata_not_an_object', …}`` shape (task 6130).
        2. ``_reject_directory_locks_in_update_metadata`` — rejects ``metadata.files``
           entries that name a directory; returns ``lock_charter_error(...)``.
        3. ``_backlog_gate`` — rejects when the reconciliation backlog exceeds the
           project threshold; returns ``BacklogVerdict.to_error_dict()`` which has the
           shape ``{'error': '<msg>', 'error_type': 'ReconciliationBacklogExceeded', …}``
           (no ``success`` key).
        4. The task-text compare-and-swap (task 4650) —
           :func:`~fused_memory.middleware.task_text_write_guard.check_text_base`,
           judged against a ``before`` read under the write lock.
           ``expected_text_fp`` is the ``task_text_fp`` of the read the write
           was composed against. A supplied token that no longer matches is
           rejected for every caller (``TaskTextBaseStale``); a recon-stage
           write replacing ``description``/``details``/``prompt`` without one
           is rejected (``ReconTaskTextBaseRequired``). Declared explicitly so
           it never reaches the backend or the journal.
        5. ``_declared_scope_refusal`` — under the write lock, refuses any add, alter or
           removal of ``metadata.declared_scope`` (an unchanged echo passes) with
           ``DeclaredScopeWriteAuthorityError.to_error_dict()``. It is here, not in the
           backend floor, to leave room for the ``basis='combine'`` re-stamp that task
           8415 adds in ``_execute_combine``, which writes through the backend directly.
        6. ``_holder_update_refusal`` — refuses a write that would ungate the follow-up
           holder, with ``FollowupHolderProtectedError.to_error_dict()``. It and step 5
           judge one ``_guarded_metadata_write``, so the stored row is read at most once.

        A call with no mutating argument raises
        :class:`~fused_memory.backends.task_backend_errors.NoFieldsToUpdateError`
        out of the backend. Like ``AppendUnsupportedFieldError`` it is NOT caught
        below: it propagates raw to ``mcp_tool_errors``, which reports
        ``error_type='NoFieldsToUpdateError'`` (task 4867).

        Callers must use :func:`interceptor_write_succeeded` to distinguish a successful
        write from a gate rejection — do NOT re-implement the formula inline.

        ``metadata_mode`` and ``append`` pass through unchanged via ``**kwargs`` to
        the backend, which single-sources mode resolution via
        :func:`~fused_memory.backends.sqlite_task_backend._resolve_metadata_mode`.

        ``client_op_id`` is an optional client-supplied idempotency key (task
        2712). Declared explicitly (like ``agent_id``) so it is never swept into
        ``**kwargs`` → the backend. On a retry with a recorded key, the replay
        below returns the prior outcome and skips the write, event, and re-embed
        entirely. Absent a key (or a journal) behavior is byte-identical.
        """
        if (hit := await self._idempotency_replay(client_op_id)) is not None:
            return hit
        if err := _reject_directory_locks_in_update_metadata(
            task_id,
            kwargs.get('metadata'),
        ):
            return err
        if err := await self._backlog_gate(project_root):
            return err
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        # WP-E: serialise the write; re-embed below reads only and stays
        # outside the lock.
        is_recon_stage_write = isinstance(agent_id, str) and agent_id.startswith('recon-stage-')
        text_write = task_text_write_guard.plan_text_write(kwargs)
        tag = kwargs.get('tag')
        before: dict[str, Any] | None = None
        async with self._write_lock(project_id):
            # W5-ζ ReconWritePolicy: only consulted for recon-stage callers.
            # `before` is read here — under the lock, immediately ahead of
            # the write below — rather than before the lock is acquired, so
            # the live_status/snapshot check is atomic with the write that
            # follows (mirrors _apply_status_transition's read old_status ->
            # check -> write ordering; a prior version of this gate read
            # `before` before the lock, which let the live task status drift
            # between the check and the write). snapshot_token is extracted
            # from the incoming metadata payload so gate 3 (stale-snapshot)
            # can fire on this path. This same `before` read is reused by
            # THREE other consumers, so a recon-stage write never issues two
            # before-reads: the lifecycle-reset guard's before-snapshot
            # (task 2624) below, the stale-gate-citation guard's live
            # `dependencies` array (task 4919) immediately after the verdict
            # check, and the task-text compare-and-swap (task 4650) after it.
            if is_recon_stage_write:
                # is_recon_stage_write already guarantees this (it's defined
                # as `isinstance(agent_id, str) and ...`); re-asserted here
                # only to keep pyright's narrowing in sync with the hoisted
                # boolean, matching the recon_write_policy.check(agent_id: str)
                # signature below.
                assert isinstance(agent_id, str)
                before = await tm.get_task(task_id, project_root, tag)
                # Awaited, not inline (task 3778): check() is a coroutine
                # function now, so an un-awaited call would evaluate
                # `.is_rejection` on a coroutine object — never a rejection —
                # and silently disable Gates 1 and 3 on this path. This was
                # also the latent sibling of _apply_status_transition's
                # to_thread hop: gate 2 fires only for op == 'set_task_status',
                # so this call site never paid for the blocking git I/O, but
                # any widening of that scope would have put it on the event
                # loop under _write_lock. Both call sites are plain awaits now.
                verdict = await recon_write_policy.check(
                    'update_task',
                    task_id=task_id,
                    project_root=project_root,
                    agent_id=agent_id,
                    target_status=None,
                    live_status=_extract_status(before),
                    snapshot_token=recon_write_policy.extract_snapshot_token(
                        kwargs.get('metadata'),
                    ),
                    # task 2684/2695: same kwargs dict as the snapshot_token
                    # extraction above — a metadata-only, merge-mode write
                    # touching only CLEARABLE_ANNOTATION_KEYS (e.g.
                    # possible_scope_mismatch) bypasses Gate 1's terminal
                    # rejection, and so does one touching only x_-prefixed
                    # forward-compat annotation keys (the sanctioned
                    # namespace shared.task_metadata.parse_metadata already
                    # admits silently). is_terminal_annotation_exempt is the
                    # single-parse combined form of is_terminal_annotation_clear
                    # or is_terminal_annotation_add (efficiency amendment,
                    # task 2695 — avoids re-coercing the same metadata payload
                    # twice). set_task_status is unaffected (Gate 1 is
                    # update_task-only).
                    is_annotation_clear=recon_write_policy.is_terminal_annotation_exempt(kwargs),
                )
                if verdict.is_rejection:
                    return verdict.to_error_dict()

                # Task 4919: reject a relay that cites a pending external gate
                # absent from the task's live `dependencies`. Incident: task
                # 3708's relay prose kept naming 3660 as a live blocker for
                # three cycles after 3660 was coalesced into 4856, because each
                # relay copied the gate list forward from the previous relay's
                # prose instead of re-deriving it.
                #
                # The prose is judged against the array the write LEAVES
                # BEHIND. A non-None `dependencies` kwarg is that array, so it
                # takes precedence over `before`. `None` means the write leaves
                # the array untouched — the backend's own contract
                # (backends/sqlite_task_backend.py::TaskBackend.update_task) —
                # and server/tools.py::update_task always forwards the key, so
                # a presence test would never fall back to `before`. `[]`
                # clears the array and is enforced as such. `before` is reused
                # rather than re-read (see the comment block above).
                incoming_dependencies = kwargs.get('dependencies')
                if err := stale_gate_citation_error(
                    kwargs.get('details'),
                    agent_id,
                    live_dependencies=(
                        incoming_dependencies if incoming_dependencies is not None
                        else (before or {}).get('dependencies')
                    ),
                    metadata_payloads=(
                        (before or {}).get('metadata'), kwargs.get('metadata'),
                    ),
                ):
                    return err

            if before is None and expected_text_fp is not None:
                before = await tm.get_task(task_id, project_root, tag)
            if rejection := task_text_write_guard.check_text_base(
                before=before,
                write=text_write,
                expected_text_fp=expected_text_fp,
                fp_required=is_recon_stage_write,
                task_id=task_id,
                agent_id=agent_id,
            ):
                return rejection.to_error_dict()
            guarded = await _guarded_metadata_write(tm, task_id, project_root, kwargs, before)
            if guarded is not None:
                if err := _declared_scope_refusal(task_id, guarded):
                    return err
                if err := await self._holder_update_refusal(tm, task_id, project_root, guarded):
                    return err
                if (carried := carry_hold_record(guarded.stored, guarded.payload, replace=guarded.replace)):
                    kwargs = {**kwargs, 'metadata': json.dumps(carried)}
            try:
                promotion = await judge_update(
                    tm, project_root, task_id, before,
                    metadata=kwargs.get('metadata'), dependencies=kwargs.get('dependencies'),
                    agent_id=agent_id, emit=self.hold_emit(project_root),
                )
            except (HolderEdgeStripRefusedError, PromotionDeferredError) as e:
                return e.to_error_dict()

            async def _do_update_task_write() -> Any:
                return await self._journal_around(
                    'update_task',
                    project_root,
                    {'task_id': task_id, **{k: _journal_param_clip(v) for k, v in kwargs.items()}},
                    tm.update_task(
                        task_id=task_id,
                        project_root=project_root,
                        **kwargs,
                    ),
                )

            try:
                # Task 2624: code-enforced before/after live-task-write
                # self-check (incident: dark_factory task 2588 un-claim).
                # Only engages for recon-stage writes once a filer is wired
                # (set_lifecycle_reset_filer) — with no filer (the default),
                # this is the pre-existing inline write, byte-identical.
                if is_recon_stage_write and self._lifecycle_reset_filer is not None:
                    result: dict[str, Any] = dict(
                        await guarded_recon_task_write(
                            task_id=task_id,
                            project_id=project_id,
                            op='update_task',
                            get_task=tm.get_task,
                            do_write=_do_update_task_write,
                            file_finding=self._lifecycle_reset_filer,
                            project_root=project_root,
                            before_task=before,
                            requested_status=None,
                            requested_claimant_write=False,
                            requested_heartbeat_write=False,
                        )
                    )
                else:
                    result = dict(await _do_update_task_write())
            except (
                StatusWriteAuthorityError,
                DoneProvenanceWriteAuthorityError,
                DefectRecordsWriteAuthorityError,
                DeferralWriteAuthorityError,
                MetadataNotAnObjectError,
                DependencyCycle,
            ) as e:
                # The typed SqliteTaskBackend refusals update_task returns as a
                # dict; each class documents what it refuses.
                # _journal_around already logged the failing backend_op row and
                # re-raised; convert to the canonical rejection dict here so
                # this surface's long-standing contract — return a dict, never
                # raise — holds for both tools.py (which delegates here) and
                # direct interceptor callers (task C2).
                return e.to_error_dict()
            if interceptor_write_succeeded(result):
                await self._run_promotion(
                    PromotionStage.AFTER_UPDATE,
                    lambda: promote_after_update(tm, project_root, promotion, emit=self.hold_emit(project_root)),
                    project_root=project_root, task_id=task_id, result=result,
                )
            # Under the lock, before audit-trail rotation: confirms THIS write, not a rewrite.
            if is_recon_stage_write and interceptor_write_succeeded(result):
                result = await task_text_write_guard.verify_text_write_landed(
                    result,
                    task_id=task_id,
                    project_id=project_id,
                    project_root=project_root,
                    tag=tag,
                    write=text_write,
                    get_task=tm.get_task,
                    file_finding=self._text_write_unconfirmed_filer,
                )
        rotation: RotationOutcome | None = None
        if is_recon_stage_write and interceptor_write_succeeded(result):
            result, rotation = await self._with_bounded_audit_trail(
                result, task_id, project_root, project_id,
            )
        event = self._make_event(
            EventType.task_modified,
            project_root,
            {'task_id': task_id, 'operation': 'update_task'},
        )
        await self._journal(event)
        # After the event: it waits on each cited project's write lock.
        if interceptor_write_succeeded(result) and promotion.external_deps_written:
            await self._run_promotion(
                PromotionStage.EXTERNAL_DEPENDENCIES,
                lambda: self._promote_external_dependencies_of(tm, project_root, task_id),
                project_root=project_root, task_id=task_id, result=result,
            )

        # Re-embed if any corpus-relevant field changed. Taskmaster's update_task
        # accepts a free-form ``prompt`` for AI-driven edits, so we can't know
        # exactly what changed without re-fetching. Re-embed unconditionally when
        # the caller passed any of these hints.
        description_rewritten = rotation is not None and rotation.description_rewritten
        should_reembed = any(k in kwargs for k in TASK_TEXT_FIELDS) or description_rewritten
        if should_reembed:
            advisory = await self._advise_text_amendment(
                task_id,
                project_root,
                result,
                text_fields_written(kwargs, description_rewritten=description_rewritten),
                writer_source=AmendmentWriter.UPDATE_TASK,
                agent_id=agent_id,
            )
            if advisory is not None:
                result['amendment_advisory'] = advisory
            curator = await self._get_curator()
            if curator is not None:
                try:
                    refreshed = await tm.get_task(task_id, project_root)
                    candidate = self._build_candidate(refreshed)
                    if candidate is not None:
                        bg = asyncio.create_task(
                            curator.reembed_task(
                                task_id,
                                candidate,
                                project_id,
                            ),
                            name=f'curator-reembed-{task_id}',
                        )
                        self._background_tasks.add(bg)
                        bg.add_done_callback(
                            lambda t: self._background_tasks.discard(t),
                        )
                except Exception:
                    logger.debug(
                        'task_curator: reembed_task on update failed for %s',
                        task_id,
                        exc_info=True,
                    )
        await self._idempotency_record(client_op_id, 'update_task', result)
        return result

    async def _holder_update_refusal(
        self,
        tm: TaskBackendProtocol,
        task_id: str,
        project_root: str,
        guarded: '_GuardedMetadataWrite',
    ) -> dict[str, Any] | None:
        """The refusal for an update that would ungate the follow-up holder; called under the write lock."""
        protection = protected_update(guarded.stored, guarded.payload, replace=guarded.replace)
        if protection is None:
            return None
        return await self._refuse_holder_write(
            tm, project_root, holder_id=task_id, protection=protection, attempted_status=None,
        )

    async def _refuse_holder_write(
        self,
        tm: TaskBackendProtocol,
        project_root: str,
        *,
        holder_id: str,
        protection: HolderProtection,
        attempted_status: str | None,
    ) -> dict[str, Any]:
        """Journal a refused write on the follow-up holder and return its wire dict."""
        error = await protection_refusal(tm, project_root, holder_id, protection, attempted_status)
        await self._journal(self._make_event(
            EventType.followup_holder_protected, project_root, error.event_payload(),
        ))
        return error.to_error_dict()

    async def _with_bounded_audit_trail(
        self, result: dict[str, Any], task_id: str, project_root: str, project_id: str,
    ) -> tuple[dict[str, Any], RotationOutcome | None]:
        """The landed recon write's response, plus its audit-trail rotation outcome (task 5771).

        The recon write has already committed, so a rotation failure is
        reported in the response and logged, never turned into an error reply.
        """
        if self._audit_trail_archive is None:
            return result, None
        try:
            outcome = await self._bound_audit_trail(
                self._audit_trail_archive, task_id, project_root, project_id,
            )
        except Exception as e:
            logger.warning(
                'audit_trail_rotation: rotating task %s failed after the recon write landed',
                task_id, exc_info=True,
            )
            outcome = RotationOutcome.failed(task_id, e)
        if outcome is None:
            return result, None
        bounded = {**result, 'audit_trail_rotation': outcome.as_dict()}
        if outcome.committed_task is not None:
            bounded['updated_task'] = dict(outcome.committed_task)
        return bounded, outcome

    async def _bound_audit_trail(
        self, archive: AuditTrailArchive, task_id: str, project_root: str, project_id: str,
    ) -> RotationOutcome | None:
        tm = await self._ensure_taskmaster()

        async def commit(
            *, expected_fingerprint: str, description: str | None, metadata: dict[str, Any],
        ) -> dict[str, Any] | None:
            async with self._write_lock(project_id):
                if task_fingerprint(await tm.get_task(task_id, project_root)) != expected_fingerprint:
                    return None
                written = await self._journal_around(
                    'rewrite_audit_trail',
                    project_root,
                    {
                        'task_id': task_id,
                        'description': _journal_param_clip(description),
                        'metadata': _journal_param_clip(json.dumps(metadata)),
                    },
                    tm.rewrite_audit_trail(  # type: ignore[attr-defined]
                        task_id, project_root, description=description, metadata=metadata,
                    ),
                )
                return written['updated_task']

        return await bound_audit_trail(
            await tm.get_task(task_id, project_root),
            project_id=project_id,
            now=datetime.now(UTC),
            archive=archive,
            commit=commit,
        )

    async def remove_tasks(self, ids: list[str], project_root: str, tag: str | None = None) -> dict:
        if err := await self._backlog_gate(project_root):
            return err
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        # curator_lock (conservative): a concurrent add_task curator decision
        # of ``combine target=<one of these ids>`` would
        # hold the curator_lock; blocking remove_tasks here prevents the
        # target from vanishing between the curator's decision and
        # _execute_combine's guarded write. _execute_combine also has a
        # fingerprint-and-status guard that degrades to ``create`` on
        # mismatch, so this is belt-and-braces, not load-bearing.
        async with (
            self._curator_lock(project_id),
            self._write_lock(project_id),
        ):
            result = dict(
                await self._journal_around(
                    'remove_tasks',
                    project_root,
                    {'ids': list(ids), 'tag': tag},
                    tm.remove_tasks(list(ids), project_root, tag),
                )
            )
            # Layer A witness-eviction (curator corpus RC1 — task 2520):
            # evict each removed task's vector from the curator corpus so it
            # never lingers as a stale duplicate-detection neighbour.
            # Best-effort, and still inside the curator lock so the next
            # curator waiter sees row-gone AND vector-gone together. Wrapped
            # defense-in-depth beyond evict_task's own swallow — an eviction
            # error must never fail the removal itself. Evictions run
            # concurrently (not a sequential loop) so a multi-id batch does
            # not serialize N Qdrant round-trips while holding both locks —
            # each evict_task call already swallows its own errors, so a
            # failure in one does not short-circuit the others.
            try:
                removed = result.get('removed_ids') or ids
                curator = await self._get_curator()
                if curator is not None:
                    await asyncio.gather(
                        *(curator.evict_task(project_id, str(tid)) for tid in removed)
                    )
            except Exception:
                logger.warning('remove_tasks: curator eviction failed', exc_info=True)
        # One task_deleted event per requested id — clearer reconciliation
        # signal than a single batched event, and matches the existing
        # per-id semantics elsewhere in the journal.
        for task_id in ids:
            event = self._make_event(
                EventType.task_deleted,
                project_root,
                {'task_id': task_id, 'operation': 'remove_task'},
            )
            await self._journal(event)
        return result

    async def add_dependency(
        self,
        task_id: str,
        depends_on: str,
        project_root: str,
        tag: str | None = None,
        *,
        client_op_id: str | None = None,
    ) -> dict:
        """Add a dependency for a task.

        ``depends_on`` is forwarded verbatim to the backend.

        - **Qualified form** (``"project_id:task_id"``, contains ``':'``): routed by the
          backend to the dependent task's ``metadata.external_deps`` list via an
          append-safe merge.  ``'-'`` in the project_id is normalised to ``'_'``.
          The foreign target is not verified at write time (lenient).
        - **Bare integer form**: recorded in the integer ``dependencies`` table,
          unchanged from the original behavior. An edge that would close a cycle
          comes back as the :class:`DependencyCycle` refusal dict, nothing written.

        Once the edge lands, a dependent that
        :func:`followup_hold.waits_on_its_dependencies` promotes every held
        follow-up it depends on (``by='dependent'``,
        :func:`followup_hold.promote_dependencies_of`; docs/task-authoring.md
        §3.4).  A qualified edge promotes the held task it names in that task's
        own project, under that project's write lock, once this one's is
        released and the event is journaled.  The journal and ``task_modified``
        event are emitted regardless of which branch the backend takes.

        ``client_op_id`` is an optional client idempotency key (task 2712): a
        retry with a recorded key replays the prior outcome and skips the write
        + event. Absent a key behavior is unchanged.
        """
        if (hit := await self._idempotency_replay(client_op_id)) is not None:
            return hit
        if err := await self._backlog_gate(project_root):
            return err
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        # WP-E: serialise against concurrent mutations on the same project.
        try:
            async with self._write_lock(project_id):
                result = dict(
                    await self._journal_around(
                        'add_dependency',
                        project_root,
                        {'task_id': task_id, 'depends_on': depends_on, 'tag': tag},
                        tm.add_dependency(
                            task_id,
                            depends_on,
                            project_root,
                            tag,
                        ),
                    )
                )
                if interceptor_write_succeeded(result):
                    await self._run_promotion(
                        PromotionStage.DEPENDENCIES,
                        lambda: promote_dependencies_of(
                            tm, project_root, int(task_id), emit=self.hold_emit(project_root),
                        ),
                        project_root=project_root, task_id=task_id, result=result,
                    )
        except DependencyCycle as e:
            return e.to_error_dict()
        event = self._make_event(
            EventType.task_modified,
            project_root,
            {'task_id': task_id, 'depends_on': depends_on, 'operation': 'add_dependency'},
        )
        await self._journal(event)
        # After the event: it waits on the cited project's write lock.
        if interceptor_write_succeeded(result) and ':' in depends_on:
            await self._run_promotion(
                PromotionStage.EXTERNAL_DEPENDENCIES,
                lambda: self._promote_external_dependencies_of(tm, project_root, task_id),
                project_root=project_root, task_id=task_id, result=result,
            )
        await self._idempotency_record(client_op_id, 'add_dependency', result)
        return result

    async def remove_dependency(
        self,
        task_id: str,
        depends_on: str,
        project_root: str,
        tag: str | None = None,
        *,
        client_op_id: str | None = None,
    ) -> dict:
        """Remove a dependency from a task.

        - **Qualified form** (``"project_id:task_id"``, contains ``':'``): the
          backend removes the canonical entry from the dependent task's
          ``metadata.external_deps`` list.  Idempotent — no error if the entry
          is absent.
        - **Bare integer form**: the backend deletes the edge from the integer
          ``dependencies`` table — except a held follow-up's holder edge, which
          the interceptor removes as a human promotion
          (:func:`followup_hold.remove_holder_edge`, ``ref='remove_dependency'``):
          the result carries ``promoted``, and a registered promotion guard can
          refuse it with ``followup_promotion_deferred``, nothing written
          (docs/task-authoring.md §3.4).

        The journal and ``task_modified`` event are emitted for every removal
        that lands.

        ``client_op_id`` is an optional client idempotency key (task 2712): a
        retry with a recorded key replays the prior outcome and skips the write
        + event. Absent a key behavior is unchanged.
        """
        if (hit := await self._idempotency_replay(client_op_id)) is not None:
            return hit
        if err := await self._backlog_gate(project_root):
            return err
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        # WP-E: serialise against concurrent mutations on the same project.
        try:
            async with self._write_lock(project_id):
                result = dict(
                    await self._journal_around(
                        'remove_dependency',
                        project_root,
                        {'task_id': task_id, 'depends_on': depends_on, 'tag': tag},
                        self._remove_dependency_write(tm, task_id, depends_on, project_root, tag),
                    )
                )
        except PromotionDeferredError as e:
            return e.to_error_dict()
        event = self._make_event(
            EventType.task_modified,
            project_root,
            {'task_id': task_id, 'depends_on': depends_on, 'operation': 'remove_dependency'},
        )
        await self._journal(event)
        await self._idempotency_record(client_op_id, 'remove_dependency', result)
        return result

    async def _remove_dependency_write(
        self, tm: TaskBackendProtocol, task_id: str, depends_on: str, project_root: str, tag: str | None,
    ) -> Mapping[str, Any]:
        """A held task's holder edge leaves only by promotion (open question 2); any other edge is removed plainly."""
        promoted = await remove_holder_edge(tm, project_root, task_id, depends_on, emit=self.hold_emit(project_root))
        if promoted is None:
            return await tm.remove_dependency(task_id, depends_on, project_root, tag)
        return {
            'id': task_id,
            'dependency_id': depends_on,
            'message': f'Removed the follow-up holder edge: task {task_id} is promoted by human',
            'promoted': [str(promoted_id) for promoted_id in promoted],
        }

    # ── Pure reads (direct pass-through) ───────────────────────────────

    async def get_tasks(
        self, project_root: str, tag: str | None = None,
        statuses: list[str] | None = None,
        fields: Sequence[str] | None = None,
    ) -> dict:
        tm = await self._ensure_taskmaster()
        return dict(await tm.get_tasks(project_root, tag, statuses=statuses, fields=fields))

    async def get_statuses(
        self,
        project_root: str,
        ids: list[str] | None = None,
        tag: str | None = None,
    ) -> dict[str, str]:
        """Return a ``{id_str: status_str}`` mapping for tasks in *project_root*.

        This is a pure read — no events are emitted, no journal entry is written.

        Args:
            project_root: Absolute path to project root.
            ids: When given, only these task ids are returned (unknown ids are
                 silently omitted).  ``None`` returns all tasks.  ``[]`` returns
                 ``{}``.
            tag: Tag context forwarded to ``get_statuses_raw`` (optional).

        Notes:
            A ``NULL`` or absent status in the database maps to the sentinel
            value ``'unknown'``, coerced at the backend layer (never via
            intermediate task dicts).  Callers that need to distinguish a
            genuine ``'unknown'`` status from a missing record should treat
            any ``'unknown'`` value as indeterminate.
        """
        tm = await self._ensure_taskmaster()
        return await tm.get_statuses_raw(project_root, tag=tag, ids=ids)

    async def get_status_counts(
        self, project_root: str, tag: str | None = None,
    ) -> dict[str, int]:
        """Pure read of the backend's ``{status: n}`` counts; no events, no journal entry."""
        tm = await self._ensure_taskmaster()
        return await tm.get_status_counts(project_root, tag=tag)

    async def get_task_facts(
        self, ids: Sequence[str], project_root: str,
    ) -> dict[str, TaskFactsRow]:
        """Pure read of the backend's task facts; no events, no journal entry."""
        tm = await self._ensure_taskmaster()
        return await tm.get_task_facts(ids, project_root)

    async def get_statuses_fresh(
        self,
        project_root: str,
        ids: list[str] | None = None,
        tag: str | None = None,
    ) -> dict[str, str]:
        """Return a snapshot-fresh ``{id_str: status_str}`` census (task 2388).

        Delegates verbatim to the wrapped taskmaster's ``get_statuses_fresh``
        — like ``get_statuses``, this is a pure read: no events are emitted,
        no journal entry is written.

        Args:
            project_root: Absolute path to project root.
            ids: When given, only these task ids are returned (unknown ids are
                 silently omitted).  ``None`` returns all tasks.  ``[]`` returns
                 ``{}``.
            tag: Tag context forwarded to ``get_statuses_fresh`` (optional).
        """
        tm = await self._ensure_taskmaster()
        return await tm.get_statuses_fresh(project_root, ids=ids, tag=tag)

    async def search_tasks(
        self,
        project_root: str,
        query: str,
        *,
        limit: int = 10,
        score_threshold: float = 0.3,
    ) -> dict[str, Any]:
        """Semantic search over already-filed tasks, enriched with live status.

        Delegates the nearest-neighbour lookup to the task curator's corpus
        (the same Qdrant collection populated during ``submit_task``), then
        annotates each hit with its current Taskmaster status so callers can
        tell whether a near-match is already complete.

        Args:
            project_root: Absolute path to project root.
            query: Free-text query to embed and match against filed tasks.
            limit: Max number of hits to return.
            score_threshold: Drop hits below this cosine score (0–1).

        Returns:
            ``{'results': [...]}`` on success, where each hit carries a
            ``status`` key (``None`` if the task no longer exists). Returns a
            ``ConfigurationError`` shape when the curator is disabled. When
            the corpus cannot be searched it returns ``{'results': [],
            'degraded': True, 'error', 'error_type', 'billing_exhausted'}``:
            the answer is unknown, not "nothing similar", and a caller that
            treats any ``error`` key as a failed call never reads it as
            "no match".
        """
        curator = await self._get_curator()
        if curator is None:
            return {
                'error': 'Task curator is not enabled',
                'error_type': 'ConfigurationError',
                'results': [],
            }
        project_id = resolve_project_id(project_root)
        try:
            hits = await curator.search_corpus(
                query, project_id, limit=limit, score_threshold=score_threshold,
            )
        except CorpusSearchError as exc:
            logger.warning(
                'search_tasks: corpus search failed for %s; answering degraded',
                project_id, exc_info=True,
            )
            return {
                'results': [],
                'degraded': True,
                'error': str(exc),
                'error_type': exc.error_type,
                'billing_exhausted': exc.billing_exhausted,
            }
        # Enrich with live status via a single status read for the whole set.
        statuses = await self.get_statuses(project_root)
        for hit in hits:
            hit['status'] = statuses.get(str(hit.get('task_id')))
        return {'results': hits}

    async def get_task(self, task_id: str, project_root: str, tag: str | None = None) -> dict:
        tm = await self._ensure_taskmaster()
        return await tm.get_task(task_id, project_root, tag)

    async def find_tasks_by_metadata(
        self,
        project_root: str,
        key: str,
        value: str | int | None = None,
        *,
        statuses: list[str] | None = None,
        limit: int = DEFAULT_LOOKUP_LIMIT,
        offset: int = 0,
        tag: str | None = None,
        include_value: bool = False,
        include_rows: bool = False,
    ) -> MetadataLookupResult:
        tm = await self._ensure_taskmaster()
        return await tm.find_tasks_by_metadata(
            project_root, key, value,
            statuses=statuses, limit=limit, offset=offset, tag=tag,
            include_value=include_value, include_rows=include_rows,
        )

    async def apply_defect_events(
        self,
        task_id: str,
        project_root: str,
        events: Sequence[DeclareEvent | OutcomeEvent],
        *,
        operation: Literal['declare_defect', 'record_defect_outcome'],
        agent_id: str | None,
        tag: str | None = None,
    ) -> dict[str, Any]:
        """The defect-record tools' write: the backend core under the write lock, journalled.

        No backlog gate and no idempotency key: a proof or ruling must never be
        shed under reconciliation backlog, and a replayed proof is refused by
        I2's later-proof rule rather than replayed. A refusal returns its
        ``to_error_dict()``; nothing was written.
        """
        tm = await self._ensure_taskmaster()
        project_id = resolve_project_id(project_root)
        async with self._write_lock(project_id):
            try:
                result = await self._journal_around(
                    operation,
                    project_root,
                    {'task_id': task_id, 'events': [event.model_dump(mode='json') for event in events]},
                    tm.apply_defect_events(task_id, project_root, events, tag=tag),
                    agent_id=agent_id,
                )
            except DefectWriteRefused as exc:
                return exc.to_error_dict(task_id=task_id)
        await self._journal(
            self._make_event(
                EventType.task_modified,
                project_root,
                {'task_id': task_id, 'operation': operation},
            )
        )
        return {'success': True, **result}

    async def lookup_defect_ref(
        self, project_root: str, ref: str, *, tag: str | None = None,
    ) -> defect_ref_lookup.DefectRefLookup:
        return await defect_ref_lookup.lookup_defect_ref(self, project_root, ref, tag=tag)

    def _require_done_provenance(self) -> bool:
        """True when the provenance gate is enforcing (reject missing/invalid).

        False during phased rollout — in that mode a missing/malformed
        provenance payload logs a warning and the transition proceeds.
        """
        cfg = self._config
        if cfg is None:
            return False
        recon = getattr(cfg, 'reconciliation', None)
        return bool(getattr(recon, 'require_done_provenance', False))

    def _file_host_half_successors(self) -> bool:
        """True unless config switches off the found_on_main host-half filing (step 5c).

        True when config or its ``reconciliation`` section is absent, the
        field's schema default; mirrors :meth:`_require_done_provenance`.
        """
        cfg = self._config
        if cfg is None:
            return True
        recon = getattr(cfg, 'reconciliation', None)
        return bool(getattr(recon, 'file_host_half_successors', True))

    def _enforce_transitions(self) -> bool:
        """True when the transition-legality gate is enforcing (reject illegal).

        False during phased rollout (log-mode default) — in that mode an
        illegal ``(from, to, actor)`` transition logs a
        ``illegal_transition would-reject`` WARNING and the transition
        proceeds. Mirrors :meth:`_require_done_provenance`.
        """
        cfg = self._config
        if cfg is None:
            return False
        task_status = getattr(cfg, 'task_status', None)
        return bool(getattr(task_status, 'enforce_transitions', False))

    def _reject_stale_done_evidence_mode(self) -> StaleEvidenceMode:
        """Return the reopen-freshness gate mode: ``'warn'`` or ``'enforce'``.

        ``'warn'`` (the default) when config or its ``reconciliation``
        section is absent — mirrors :meth:`_require_done_provenance`, whose
        every-caller-not-yet-updated phased-rollout shape this gate reuses
        (task 2674 / PRD task alpha).
        """
        cfg = self._config
        if cfg is None:
            return 'warn'
        recon = getattr(cfg, 'reconciliation', None)
        return getattr(recon, 'reject_stale_done_evidence', 'warn')


def _status_write_body(
    tm: TaskBackendProtocol,
    task_id: str,
    status: str,
    project_root: str,
    tag: str | None,
    *,
    audit_fields: dict[str, Any],
    clear_keys: frozenset[str],
    claimant_kwargs: dict[str, Any],
) -> Awaitable[Any]:
    """The status write: atomic with its metadata changes when there are any.

    Task 2649: an audit-carrying transition (reopen_*, done_provenance, a
    deferral record) or one that clears a key writes through the single atomic
    set_status_and_stamp_audit, so the status column and the metadata commit
    together, both or neither. Every other write keeps plain set_task_status.
    """
    if audit_fields or clear_keys:
        clear_kwargs = {'clear_keys': clear_keys} if clear_keys else {}
        write_body = tm.set_status_and_stamp_audit(  # type: ignore[attr-defined]
            task_id, status, project_root, tag,
            audit_fields=audit_fields, **clear_kwargs, **claimant_kwargs,
        )
    else:
        write_body = tm.set_task_status(task_id, status, project_root, tag, **claimant_kwargs)
    return write_body


def _extract_status(task_data: dict) -> str:
    """Extract status from Taskmaster get_task response."""
    if 'status' in task_data:
        return task_data['status']
    data = task_data.get('data', {})
    if isinstance(data, dict):
        return data.get('status', 'unknown')
    return 'unknown'


def _extract_metadata_files(task_data: Any) -> list[str]:
    """Return ``metadata.files`` as a list[str] from a Taskmaster task dict.

    Silently returns ``[]`` when the field is absent, empty, or the task_data /
    metadata are not dicts — these are benign-absent paths and the phantom-done
    gate simply does not fire.

    Emits a WARNING when ``metadata.files`` is *present* but not a list (the gate
    would silently self-exempt), and when a non-empty files list yields dropped
    non-str / empty entries (partial data loss is observable).
    """
    if not isinstance(task_data, dict):
        return []
    metadata = task_data.get('metadata')
    if not isinstance(metadata, dict):
        return []
    files = metadata.get('files')
    if files is None:
        # Benign absent — phantom-done gate simply does not fire.
        return []
    if not isinstance(files, list):
        logger.warning(
            "_extract_metadata_files: metadata.files is present but not a list "
            "(type=%s); treating as empty. got: %s",
            type(files).__name__,
            repr(files)[:200],
        )
        return []
    filtered = [f for f in files if isinstance(f, str) and f]
    if files and len(filtered) < len(files):
        dropped = len(files) - len(filtered)
        logger.warning(
            "_extract_metadata_files: dropped %d non-str/empty entr%s from metadata.files. "
            "got: %s",
            dropped,
            'y' if dropped == 1 else 'ies',
            repr(files)[:200],
        )
    return filtered


def _provenance_vouches_for_files(resolved_provenance: object) -> bool:
    """Whether a resolved done provenance stands in for the declared-files check."""
    if not isinstance(resolved_provenance, dict):
        return False
    kind = resolved_provenance.get('kind')
    if kind in DoneProvenance.DECLARED_FILES_EXEMPT_KINDS:
        return True
    return (
        kind in DoneProvenance.COMMIT_REQUIRED_KINDS
        and resolved_provenance.get('commit') is not None
    )


def _missing_files(project_root: str, declared: list[str]) -> list[str]:
    """Return the subset of ``declared`` that does not exist under ``project_root``."""
    root = Path(project_root)
    return [f for f in declared if not (root / f).exists()]


def _terminal_exit_error(task_id: str, from_status: str, to_status: str) -> dict:
    """Structured error returned when the terminal-exit gate trips.

    Mirrors :func:`_done_gate_error` in shape so MCP callers (scheduler,
    steward, human un-defer scripts) can handle the rejection uniformly.
    """
    return {
        'success': False,
        'error': 'terminal_exit_rejected',
        'task_id': task_id,
        'from_status': from_status,
        'to_status': to_status,
        'hint': (
            f'Cannot transition task from {from_status!r} to {to_status!r} '
            'without reopen_reason. Terminal statuses (done, cancelled) are '
            'server-side frozen; pass reopen_reason="<short explanation>" to '
            "override — e.g. 'un-defer script', 'manual re-scope', "
            "'reconciliation: re-implementation required'. The reason is "
            'persisted as task metadata for audit.'
        ),
    }


def _illegal_transition_error(
    task_id: str, from_status: str, to_status: str, actor: str,
) -> dict:
    """Structured error returned when the transition-legality gate rejects (enforce-mode).

    Mirrors :func:`_terminal_exit_error` in shape so MCP callers handle the
    rejection uniformly. Only returned when
    ``task_status.enforce_transitions=True``; in the default log-mode the
    same illegal verdict instead logs a ``illegal_transition would-reject``
    WARNING and the transition proceeds.
    """
    return {
        'success': False,
        'error': 'illegal_transition',
        'task_id': task_id,
        'from_status': from_status,
        'to_status': to_status,
        'actor': actor,
        'hint': (
            f'Transition from {from_status!r} to {to_status!r} is not permitted '
            f'for actor {actor!r} (task-status-authority Table A). This is '
            'enforced because task_status.enforce_transitions=True; during the '
            'phased log-mode rollout the same verdict only logs a warning and '
            'proceeds. If this transition should be legal, the shared Table A '
            '(shared/src/shared/task_transitions.py) needs updating, not this gate.'
        ),
    }


def _done_gate_error(task_id: str, declared: list[str], missing: list[str]) -> dict:
    """Structured error returned when the phantom-done gate trips."""
    return {
        'success': False,
        'error': 'done_gate_missing_files',
        'task_id': task_id,
        'missing_files': missing,
        'files_checked': declared,
        'hint': (
            'Cannot mark task done: files listed in metadata.files do not exist '
            "at project_root. Either the implementation wasn't committed, or "
            'metadata.files is stale. Land the implementation (or fix '
            'metadata.files via update_task) before retrying.'
        ),
    }


async def _repair_done_provenance_same_status(
    tm: Any,
    task_id: str,
    done_provenance: dict,
    project_root: str,
    tag: str | None,
    *,
    is_recon_stage: bool = False,
    agent_id: str | None = None,
    config: Any = None,
    git_runner: GitProbeRunner,
    stamp_clock: Callable[[], str],
) -> dict:
    """Sanctioned done->done repair path for a legacy ``done_provenance`` blob.

    ``_apply_status_transition``'s same-status guard returns before the
    normal done-provenance persist (2b) is ever reached, so a task that is
    already ``done`` — carrying a legacy ``metadata.done_provenance`` written
    before ``kind`` became a required field (e.g. ``{"commit": sha}``) — can
    never be corrected via a fresh done transition. This helper is the
    sanctioned repair (task 2401): validate the supplied ``done_provenance``
    exactly like a fresh done transition
    (:func:`validate_done_provenance`, ``require=False`` — a same-status
    repair must never itself demand provenance) and, on success, persist the
    correction through the privileged, non-protocol ``stamp_audit_metadata``
    seam (the sole sanctioned ``done_provenance`` writer, since ``update_task``
    now unconditionally rejects ``metadata.done_provenance`` — SqliteTaskBackend
    floor, task C1), still inside the caller's write lock. The seam's own
    fresh-read read-modify-write merge preserves sibling keys.

    No status write, no event, no reconciliation — the status is unchanged,
    so those side effects do not apply; this is a pure metadata correction.

    Callers must only invoke this when ``done_provenance`` is already known
    to be non-empty (``_apply_status_transition``'s same-status guard checks
    this); a caller with no supplied provenance should use the plain no-op
    instead.

    ``is_recon_stage`` forwards the caller's recon-stage classification into
    :func:`validate_done_provenance` so a recon-stage caller cannot use this
    sanctioned repair seam to record ``kind="operational-verified"`` either
    (closing the loophole a fresh-transition-only rejection would leave open).
    ``agent_id`` and ``config`` travel the same way and for the same reason:
    the `deterministic-*` caller bar (task 5241) must close BOTH seams, or a
    legacy blob could be re-stamped around it on an already-``done`` task.
    """
    validation_err, resolved = await validate_done_provenance(
        task_id,
        done_provenance,
        project_root,
        require=False,
        is_recon_stage=is_recon_stage,
        agent_id=agent_id,
        config=config,
        git_runner=git_runner,
        stamp_clock=stamp_clock,
    )
    if validation_err is not None:
        return validation_err
    if resolved is None:
        return {'success': True, 'no_op': True, 'task_id': task_id}

    # done_provenance is a WRITE-AUTHORITY field: update_task now
    # UNCONDITIONALLY rejects metadata.done_provenance (SqliteTaskBackend
    # floor, task C1), so this legacy done->done repair must persist through
    # the privileged, non-protocol stamp_audit_metadata seam — the sole
    # sanctioned done_provenance writer. The seam does its own fresh-read
    # read-modify-write merge under the write-lock, preserving every sibling
    # key (memory_hints / files / external_deps / reopen_*), so we pass only
    # the field being repaired rather than a pre-merged blob keyed off the
    # (possibly stale) ``before`` snapshot.
    await tm.stamp_audit_metadata(  # type: ignore[attr-defined]
        task_id=task_id,
        project_root=project_root,
        fields={'done_provenance': resolved},
        tag=tag,
    )
    return {
        'success': True,
        'no_op': True,
        'task_id': task_id,
        'done_provenance_repaired': True,
        'done_provenance': resolved,
    }


_GUARDED_METADATA_KEYS = frozenset({DECLARED_SCOPE_METADATA_KEY, FOLLOWUP_HOLD_METADATA_KEY, *HOLDER_GATE_KEYS})


@dataclasses.dataclass(frozen=True)
class _GuardedMetadataWrite:
    """An ``update_task`` metadata payload that could trip a metadata guard, and the metadata it lands on."""

    payload: dict[str, Any]
    replace: bool
    stored: object


async def _guarded_metadata_write(
    tm: TaskBackendProtocol,
    task_id: str,
    project_root: str,
    kwargs: Mapping[str, Any],
    before: dict[str, Any] | None,
) -> _GuardedMetadataWrite | None:
    """The write every metadata guard of ``update_task`` judges; None when none of them could refuse it.

    Called under the write lock. The stored row is read once, only when the payload names a
    guarded key or replaces the whole blob, and a row read earlier in the call is reused.
    """
    raw = kwargs.get('metadata')
    payload = None if raw is None else coerce_task_metadata(raw)
    if payload is None:
        return None
    replace = kwargs.get('metadata_mode') == 'replace'
    if not replace and _GUARDED_METADATA_KEYS.isdisjoint(payload):
        return None
    row = before if before is not None else await tm.get_task(task_id, project_root, kwargs.get('tag'))
    return _GuardedMetadataWrite(payload=payload, replace=replace, stored=row.get('metadata'))


def _declared_scope_refusal(task_id: str, guarded: _GuardedMetadataWrite) -> dict[str, Any] | None:
    """The refusal for an update that would add, alter or remove ``metadata.declared_scope``."""
    stored = coerce_task_metadata(guarded.stored) or {}
    violation = stamp_violation(stored, guarded.payload, replace=guarded.replace)
    if violation is None:
        return None
    return DeclaredScopeWriteAuthorityError(
        task_id, violation, stored.get(DECLARED_SCOPE_METADATA_KEY),
    ).to_error_dict()


def _reject_directory_locks_in_update_metadata(
    task_id: str,
    metadata: str | dict[str, Any] | None,
) -> dict | None:
    """Reject ``update_task`` calls that try to write directory paths to ``metadata.files``.

    Defense-in-depth alongside the same check in ``server/tools.py``.
    ``extract_files`` handles dict|str|None benign-absent → [].
    Returns ``lock_charter_error(dirs, task_id=task_id)`` when directory
    entries are detected, ``None`` otherwise.

    The returned dict has a truthy ``'error'`` key so
    :func:`interceptor_write_succeeded` correctly classifies it as a
    write failure without any new success-detection logic.
    """
    dirs = directory_locks(extract_files(metadata))
    if dirs:
        return lock_charter_error(dirs, task_id=task_id)
    return None


def interceptor_write_succeeded(resp: object) -> bool:
    """Return True iff *resp* represents a successful TaskInterceptor write.

    The predicate's single home is ``shared.mcp_envelope.write_failure_reason``;
    this boolean form is for INTERNAL consumers (e.g.
    ``TargetedReconciler._on_task_blocked``).  MCP passthrough sites
    (``server/tools.py``'s ``update_task``) must return the raw dict instead.
    """
    return write_failure_reason(resp) is None


def _journal_error_text(resp: object) -> str | None:
    """The refusal text a ``write_ops`` row should carry for *resp*.

    ``None`` when :func:`interceptor_write_succeeded` classifies *resp* as a
    success — a successful row carries no error, matching
    ``_journal_around``'s own success path.

    Otherwise the structured ``error`` token PLUS the human-readable
    ``reason``/``hint`` when one is present: the token alone says only
    ``done_provenance_invalid``, which cannot tell an operator WHICH of that
    error's many branches fired. Bounded at 500 chars, the same ceiling
    ``log_backend_op``'s error column already uses.
    """
    if interceptor_write_succeeded(resp):
        return None
    if not isinstance(resp, dict):
        return str(resp)[:500]
    detail = resp.get('reason') or resp.get('hint')
    error = resp.get('error')
    return (f'{error}: {detail}' if detail else str(error))[:500]


def _extract_task_dict(raw: Any) -> dict | None:
    """Return ``raw`` if it's a dict, else None.

    Retained as a thin guard for callers that still want defensive
    None-handling; the task backend now returns a flat task dict from
    ``get_task``, so the legacy ``{'data': {...}}`` unwrap path is no
    longer needed.
    """
    return raw if isinstance(raw, dict) else None


def _combine_audit_path() -> Path:
    """Resolve the combine-audit log path.

    Honours ``DARK_FACTORY_DATA_DIR``; defaults to ``data/`` relative to the
    process CWD (which for the shared systemd server is the repo root).
    """
    return dark_factory_data_dir() / 'combine_audit.jsonl'


# Refusal-reason vocabulary for the combine audit (task 4035). Stable
# coarse tokens, deliberately NOT one per status: an operator greps these to
# compute the refusal rate, while the record's own old.status field supplies
# the per-status breakdown for free. A token per status would make this
# vocabulary track the status enum and force a consumer update every time a
# status is added. The third marks a target already dispatched into a branch;
# the fourth a follow-up holder, which is pending forever and never a target.
COMBINE_REFUSED_NOT_PENDING = 'target_not_pending'
COMBINE_REFUSED_CLAIMED = 'target_claimed'
COMBINE_REFUSED_HAS_BRANCH = 'target_has_branch'
COMBINE_REFUSED_HOLDER = 'target_is_holder'
# A within-batch combine whose target sibling was not created (task 8416).
# Hyphenated, unlike the tokens above, because it is also the justification
# prefix of the create the combine degrades to. Its target was a candidate,
# not a task, so its old.status is empty and its breakdown is by
# sibling_ticket_status instead.
COMBINE_REFUSED_BATCH_TARGET_NOT_CREATE = 'batch-target-not-create'


@dataclasses.dataclass(frozen=True)
class _UnmadeSibling:
    """The batch sibling a within-batch combine aimed at, and the status its ticket ended in."""

    ticket_id: str
    ticket_status: str


@dataclasses.dataclass(frozen=True)
class _CombineAuditContext:
    """What one combine folded and on whose behalf: the audit's candidate and item fields.

    ``action`` names the decision that wrote the row: a combine, or a
    within-batch drop onto a sibling (task 8416), which folds nothing. A row
    written before it existed has no ``action`` key and was a combine.
    ``unmade_sibling`` is set only on a ``batch-target-not-create`` refusal.
    """

    action: Literal['combine', 'drop']
    candidate_ticket_id: str
    candidate_source: str | None
    candidate_spawned_from: str | None
    batch_internal: bool
    items_before: tuple[str, ...]
    items_after: tuple[str, ...]
    unmade_sibling: _UnmadeSibling | None = None

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            'action': self.action,
            'candidate_ticket_id': self.candidate_ticket_id,
            'candidate_source': self.candidate_source,
            'candidate_spawned_from': self.candidate_spawned_from,
            'batch_internal': self.batch_internal,
            'items_before': list(self.items_before),
            'items_after': list(self.items_after),
        }
        if self.unmade_sibling is not None:
            record['sibling_ticket_id'] = self.unmade_sibling.ticket_id
            record['sibling_ticket_status'] = self.unmade_sibling.ticket_status
        return record


def _combine_fold(
    decision: CuratorDecision,
    *,
    ticket_id: str,
    target_title: str,
    target_meta: Mapping[str, Any],
    candidate: CandidateTask,
    candidate_meta: Mapping[str, Any],
) -> tuple[_CombineAuditContext, tuple[FollowupItem, ...] | None]:
    """What a combine folds: its audit context, and the union of items it leaves on the target.

    The union is None when a stored bundle on either side is malformed, logged here: no combine
    can keep every item, and the context then records no items, so a refusal is still auditable.
    """
    items_after: tuple[FollowupItem, ...] | None
    try:
        items_before = _stored_items(target_title, target_meta)
        extra = task_items(
            title=candidate.title, files=candidate.files_to_modify, metadata=candidate_meta,
        )
        items_after = merge_items(items_before, extra)
    except FollowupBundleInvalid as exc:
        logger.warning(
            'combine-guard: a follow-up bundle on target=%s or its candidate is malformed (%s)',
            decision.target_id,
            exc,
        )
        items_before, items_after = (), None
    context = _CombineAuditContext(
        action='combine',
        candidate_ticket_id=ticket_id,
        candidate_source=_candidate_source(candidate_meta),
        candidate_spawned_from=candidate.spawned_from,
        batch_internal=decision.batch_target_index is not None,
        items_before=tuple(item.key for item in items_before),
        items_after=tuple(item.key for item in items_after or ()),
    )
    return context, items_after


def _drop_fold(
    *,
    ticket_id: str,
    target_title: str,
    target_meta: Mapping[str, Any],
    candidate: CandidateTask,
    candidate_meta: Mapping[str, Any],
) -> _CombineAuditContext:
    """The audit context of a within-batch drop onto a sibling's task, which folds nothing.

    Its items are the target's, before and after. When the target's stored
    bundle is malformed, logged here, it records no items, as
    :func:`_combine_fold` does, so the drop is still audited.
    """
    try:
        keys = tuple(item.key for item in _stored_items(target_title, target_meta))
    except FollowupBundleInvalid as exc:
        logger.warning('combine-audit: the drop target %r has a malformed follow-up bundle (%s)', target_title, exc)
        keys = ()
    return _CombineAuditContext(
        action='drop',
        candidate_ticket_id=ticket_id,
        candidate_source=_candidate_source(candidate_meta),
        candidate_spawned_from=candidate.spawned_from,
        batch_internal=True,
        items_before=keys,
        items_after=keys,
    )


def _stored_items(title: str, meta: Mapping[str, Any]) -> tuple[FollowupItem, ...]:
    """The follow-up items a stored task stands for; raises FollowupBundleInvalid when malformed."""
    return task_items(title=title, files=extract_files(dict(meta)), metadata=meta)


def _candidate_source(candidate_meta: Mapping[str, Any]) -> str | None:
    source = candidate_meta.get('source')
    return source if isinstance(source, str) else None


def _append_combine_audit(
    *,
    project_id: str,
    target_id: str | None,
    old_title: str,
    old_description: str,
    old_status: str,
    new_title: str,
    new_description: str,
    justification: str,
    context: _CombineAuditContext,
    refused_reason: str | None = None,
) -> None:
    """Append a one-line JSON record documenting a combine, or a within-batch drop.

    Rows partition first by ``action``: ``'combine'``, or ``'drop'`` for a
    within-batch drop onto a sibling's task (task 8416); a row without the key
    predates it and is a combine. Combines then partition by
    ``refused_reason``: absent on an about-to-happen combine, a refusal token
    on a REFUSED one (task 4035) — an operator cannot compute a refusal rate
    from success records alone. A drop row carries no ``refused_reason`` and is
    not an applied combine, so a count of combine rows filters on ``action``
    first. The historical keys keep their shape, so existing records stay
    parseable; *context* adds ``action`` and the candidate and item fields.

    ``old`` describes the task ``target_id`` names, read live, except on a
    ``batch-target-not-create`` refusal. That combine aimed at a sibling
    candidate that never became its own task: ``old`` describes the candidate
    and has no status, ``sibling_ticket_id`` and ``sibling_ticket_status`` name
    its ticket and how it ended, and ``target_id`` is the task that sibling
    resolved to, if any.

    The ``new`` block is populated on a refusal too: it records the title and
    description that would have overwritten the target, which is precisely the
    work that was almost lost.

    Append-only, best-effort. Failures log WARN but never propagate —
    a flaky audit write should not block task-merge progress.
    """
    record = {
        'ts': datetime.now(UTC).isoformat(),
        'project_id': project_id,
        'target_id': target_id,
        'curator_decision_id': str(uuid_mod.uuid4()),
        'old': {
            'title': old_title,
            'description_truncated': old_description[:500],
            'status': old_status,
        },
        'new': {
            'title': new_title,
            'description_truncated': new_description[:500],
        },
        'justification_truncated': justification[:500],
    }
    record.update(context.to_record())
    if refused_reason is not None:
        record['refused_reason'] = refused_reason
    path = _combine_audit_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record) + '\n')
    except Exception as exc:
        logger.warning(
            'combine-audit: failed to append audit record for target=%s: %s',
            target_id,
            exc,
        )


def _consolidation_not_closed_error(
    task_id: str,
    *,
    topic: str,
    reasons: list[dict],
    waived: list[dict] | None = None,
    message: str = '',
) -> dict:
    """Structured error returned when the consolidation-closure gate trips.

    Mirrors :func:`_terminal_exit_error` / :func:`_done_gate_error` in shape so
    MCP callers handle the rejection uniformly. The ``'error'`` key is
    MANDATORY, not decorative: the CSV branch computes ``all_ok`` from
    ``r['result'].get('error') is None``, so a refusal lacking it would be
    reported to the caller as a SUCCESS.
    """
    return {
        'success': False,
        'error': 'consolidation_not_closed',
        'task_id': task_id,
        'topic': topic,
        'reasons': reasons,
        'waived': waived or [],
        'message': message,
        'hint': (
            f'This consolidation gate cannot be closed while the live '
            f'`metadata.topic={topic!r}` cluster is not in the Option-C end '
            'state (N short single-claim peers, exactly one `canonical: true`, '
            'nothing claimed in `supersedes` still live). Surviving same-topic '
            'PEERS are never the problem — see `reasons` for the offending '
            'ids. Run `scripts/check_consolidation_closure.py` to reproduce '
            'this verdict by hand. If a flagged live entry was considered and '
            f'deliberately kept, record it under `metadata.{GATE_METADATA_KEY}'
            ".considered_and_kept` as {id, note, recorded_at, recorded_by} — "
            'the note is mandatory.'
        ),
    }
