"""Core orchestration layer — owns backends, classifier, router, durable queue."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import time
import uuid as uuid_mod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple, assert_never, cast

from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.nodes import EpisodeType

from fused_memory.backends.episode_toolcall_leak_scan import EpisodeToolcallLeakScan
from fused_memory.backends.graphiti_client import (
    GraphitiBackend,
    ReadCompleteness,
    build_llm_client,
    read_all_valid_edges_checked,
    read_entity_nodes_checked,
)
from fused_memory.backends.graphiti_entity_types import entity_types_for
from fused_memory.backends.llm_token_usage import TokenMeasurement
from fused_memory.backends.mem0_client import (
    _FUSED_MEMORY_OWNED_METADATA_KEYS,
    Mem0Backend,
    split_managed_metadata,
)
from fused_memory.config.schema import (
    FusedMemoryConfig,
    MemoryMetadataConfig,
    TaskmasterConfig,
)
from fused_memory.memory_metadata import (
    PARENT_ID_DEAD_CODE,
    PARENT_ID_UNAVAILABLE_CODE,
    CanonicalUniquenessViolation,
    MemoryMetadataValidationError,
    MetadataViolation,
    ParentHasChildrenError,
    check_canonical_routing,
    is_canonical,
    is_valid_topic_slug,
    parent_liveness_violation,
    validate_memory_metadata,
)
from fused_memory.middleware import dead_letter_escalator
from fused_memory.middleware.entity_mint_storm_escalator import (
    emit_entity_mint_storm_escalation,
)
from fused_memory.middleware.mem0_update_storm_escalator import Mem0UpdateStormEscalator
from fused_memory.models.enums import (
    CATEGORY_SOURCE_METADATA_KEY,
    GRAPHITI_PRIMARY,
    MEM0_PRIMARY,
    CategorySource,
    ClassificationFallback,
    MemoryCategory,
    SourceStore,
    routes_to_graphiti,
    routes_to_mem0,
)
from fused_memory.models.known_projects_remedy import KNOWN_PROJECTS_REMEDY
from fused_memory.models.memory import (
    AddEpisodeResponse,
    AddMemoryResponse,
    EpisodeStatus,
    MemoryResult,
    ReadRouteResult,
    graphiti_hit_attribution,
    mem0_hit_attribution,
    render_add_memory_message,
)
from fused_memory.models.reconciliation import (
    EventSource,
    EventType,
    ReconciliationEvent,
)
from fused_memory.models.scope import (
    Scope,
    configured_primary_root,
)
from fused_memory.reconciliation.flag_record_contract import (
    enforce_flag_record_write_contract,
)
from fused_memory.reconciliation.recon_pool_map import (
    CYCLE_SUMMARY_KIND as _CYCLE_SUMMARY_KIND,
)
from fused_memory.reconciliation.recon_pool_map import (
    CYCLE_SUMMARY_STAGE_TO_RECON_POOL as _CYCLE_SUMMARY_STAGE_TO_RECON_POOL,
)
from fused_memory.reconciliation.recon_pool_map import (
    CYCLE_SUMMARY_TTL_DAYS,
)
from fused_memory.reconciliation.standing_decision_constants import (
    EXPIRY_REASON_MERGE,
    STATE_ACTIVE,
)
from fused_memory.reconciliation.standing_decision_writer import (
    expire_entity_standing_decision,
)
from fused_memory.reconciliation.summary_pool import decode_cycle_summary_agent_outcome
from fused_memory.routing.classifier import WriteClassifier
from fused_memory.routing.router import ReadRouter
from fused_memory.services import mem0_retry_backlog_alarm, mem0_write_retry, overreach_guard
from fused_memory.services.agent_project_storm_counters import AgentProjectStormCounters
from fused_memory.services.billing_exhaustion_alarm import (
    ApiKeyCreditsParkGuard,
    BillingExhaustionAlarm,
)
from fused_memory.services.billing_park_policy import BillingParkPolicy
from fused_memory.services.classification_fallback_alarm import (
    ClassificationFallbackAlarm,
    journal_params,
)
from fused_memory.services.completion_claim_gate import UNVERIFIED_CLAIM_TAG
from fused_memory.services.durable_queue import (
    DeadLetterEvent,
    DurableWriteQueue,
    release_attempt_budget,
)
from fused_memory.services.episode_identity import (
    EpisodeIdentityReconciler,
    EpisodeWriteResult,
)
from fused_memory.services.journaled_ops import journaled_op
from fused_memory.services.mem0_add_outcome import (
    RAISED_MEM0_ADD,
    Mem0AddOutcome,
    Mem0LegResult,
    read_mem0_add_result,
)
from fused_memory.services.mem0_write_retry import (
    DEFAULT_MEM0_RETRY_POLICY,
    Mem0RetryPassSummary,
    Mem0RetryPolicy,
    OnMem0Landed,
    TransientProviderFailure,
    classify_transient_provider_failure,
    mem0_write_op_landed,
    retry_reason,
)
from fused_memory.services.memory_metadata_census import (
    UnknownKeyStormDetector,
    emit_schema_warnings,
    file_unknown_key_storm_escalation,
)
from fused_memory.services.overreach_shadow import (
    OverreachShadow,
    open_overreach_shadow,
    shadow_job_from_write,
)
from fused_memory.services.plan_cap_alarm import PlanCapAlarm
from fused_memory.services.plan_route import (
    DetachedPlanCapListener,
    PlanRoute,
    PlanRouteParkGuard,
    PlanRouteSite,
)
from fused_memory.services.planned_episode_registry import PlannedEpisodeRegistry
from fused_memory.services.provider_billing import (
    BillingSource,
    billing_source_of,
    classify_billing_exhaustion,
)
from fused_memory.services.queued_writes import (
    DecodedReferents,
    QueueCallback,
    QueuedEpisodeWrite,
    QueuedGraphitiMemoryWrite,
    QueuedMem0Add,
    QueuedMem0Fact,
    QueuedWrite,
    WriteEnvelope,
)
from fused_memory.services.read_telemetry import (
    fallback_search_summary,
    summarize_search_query,
    summarize_search_results,
)
from fused_memory.services.topic_anchor import (
    _ANCHOR_SCROLL_LIMIT,
    _MAX_ANCHOR_TOPICS,
    extract_anchor_topics,
    resolve_topic_anchor_enabled,
    select_canonical_payload,
)
from fused_memory.services.write_journal import (
    Mem0IntentStatus,
    Mem0WriteMethod,
    decode_mem0_intent_metadata,
    decode_mem0_intent_write_method,
)
from fused_memory.utils.async_utils import gather_collect, gather_or_raise
from fused_memory.utils.mem0_content_keys import mem0_payload_text
from fused_memory.utils.referent_resolution import (
    resolve_referents,
)
from fused_memory.utils.validation import _safe_repr, require_full_uuid

if TYPE_CHECKING:
    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
    from fused_memory.reconciliation.event_buffer import EventBuffer
    from fused_memory.reconciliation.journal import ReconciliationJournal
    from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore
    from fused_memory.services.write_journal import WriteJournal

logger = logging.getLogger(__name__)

# Per-sub-close timeout used by MemoryService._safe_close (task 2701). A healthy
# FalkorDB/Qdrant localhost driver teardown completes in well under 1s; 3s gives
# headroom under load while capping a hung network-driver close so no single
# backend can consume the whole shutdown budget or starve the durable-flush
# SQLite closes (_write_journal/_event_buffer) that run after it. The paired
# outer step budget lives in server/main.py as _MEMORY_CLOSE_STEP_TIMEOUT and
# must dominate MemoryService.close_budget_secs() (guarded by TestShutdownBudgetArithmetic).
_SUBCLOSE_TIMEOUT = 3.0

# SDK connection-pool releases (classifier, router) only close local idle sockets: httpx opens its TLS streams with standard_compatible=False, so no close waits on the peer.
# They run after every durable-flush close and lose nothing if cut short.
_POOL_RELEASE_TIMEOUT = 0.5

# The overreach shadow's close cancels its judge jobs rather than draining them, but its sidecar's close still runs a best-effort WAL checkpoint.
# A cut at this budget abandons only that compaction; the connection still shuts (shared/src/shared/async_sqlite_base.py::AtomicConnection.close).
_SHADOW_CLOSE_TIMEOUT = 0.5

# The durable-queue group_id prefix that distinguishes a project's Mem0 writes
# from its Graphiti ones, whose group_id is the bare project_id
# (``Scope.graphiti_group_id``). Written by ``_dual_write_callback`` and read
# back by ``_project_id_from_queue_group_id``; one constant so the two can
# never drift apart.
_MEM0_GROUP_PREFIX = 'mem0_'

# Reciprocal Rank Fusion constant for the cross-store merge in
# MemoryService.search (task 3658, PRD D4 — deliberately a module constant, not
# config: it is part of the documented read contract, not an operator knob).
#
# The consequence worth internalizing: because K dominates the ranks in play
# (limit is typically <= 20), the fused value is an ORDINAL, never a similarity.
# Every possible score lives in the narrow band 1/(K+1) .. 1/(K+limit) — for
# K=60, roughly 0.0164 down to 0.0125. Do not read a fused score as "how
# similar"; per-store truth lives in metadata['store_score'].
RRF_K = 60


def _rrf_score(rank: int) -> float:
    """Reciprocal Rank Fusion score for a 1-based per-store rank (task 3658).

    The value is ORDINAL, never a similarity: rank-1 scores 1/(RRF_K + 1) =
    1/61 ~ 0.0164 and rank-2 scores 1/62 ~ 0.0161, regardless of how good
    either result actually is.  Consumers must not compare it across API
    versions or treat it as a distance; the honest per-store signal is
    ``metadata['store_score']`` (the Mem0 cosine; ``None`` for Graphiti, which
    exposes no scores at all — the very reason RRF was chosen over score
    calibration).

    The PRD writes fusion as ``Σ over stores of 1/(K + rank_store(r))``, but
    that sum degenerates to this single term for every result here: Graphiti
    results are keyed by edge uuid and Mem0 results by memory id, and there is
    no cross-store dedup anywhere in the pipeline, so no result is ever
    contributed by more than one store.  A real multi-term accumulator would be
    dead code no input can exercise.

    That degeneracy is exactly what fixes the Mem0 shut-out: with one term per
    result, the merged order becomes a rank INTERLEAVE (graphiti-1, mem0-1,
    graphiti-2, mem0-2, ...) rather than one store's results wholesale
    preceding the other's.
    """
    return 1.0 / (RRF_K + rank)


# Mem0Backend.add() (backends/mem0_client.py) currently pins infer=False
# unconditionally for every write, which guarantees a successful mem0.add()
# always returns exactly one result with an id — so an empty result is
# always anomalous (task 1974; see the empty-result WARNING below). Flip
# this to False in lockstep if that pin is ever lifted or made
# configurable, so the WARNING doesn't degenerate into a recurring,
# non-actionable per-write log line under a legitimate infer-driven
# dedup/no-op.
_MEM0_ADD_INFER_PINNED_FALSE = True

def metadata_row_text(row: Mapping[str, Any]) -> str:
    """The text of one ``get_memories_by_metadata`` row, or ``''``.

    That row is ``{'id', 'created_at', 'metadata'}``
    (``backends/mem0_client.py::Mem0Backend._normalise_point``) with no
    top-level text key: the text lives only inside the ``metadata`` payload,
    read by ``utils/mem0_content_keys.py::mem0_payload_text``.
    """
    payload = row.get('metadata')
    return mem0_payload_text(payload) if isinstance(payload, dict) else ''


def _decode_mem0_tombstone(record: ReconLedgerRecord) -> dict | None:
    """A ``mem0_tombstone`` row's payload plus its own timestamps, or ``None`` (one WARNING).

    The one decode behind ``MemoryService.get_mem0_deletion_tombstone`` and
    ``MemoryService.find_mem0_deletion_tombstones``; that first method's
    docstring says why the row's timestamps are added under their own names.
    """
    try:
        payload = json.loads(record.payload_json)
    except (TypeError, ValueError):
        payload = None
    if not isinstance(payload, dict):
        logger.warning(
            'mem0 tombstone: unreadable payload for memory_id=%s in project=%s; '
            'reporting no tombstone',
            record.task_id,
            record.project_id,
            extra={'project_id': record.project_id, 'memory_id': record.task_id},
        )
        return None
    return {
        **payload,
        'tombstone_created_at': record.created_at,
        'tombstone_expires_at': record.expires_at,
    }


def _mem0_category(meta: dict) -> MemoryCategory | None:
    """The MemoryCategory a raw Mem0 payload declares, or ``None``.

    ``None`` for an absent key AND for an unrecognised value: a payload's
    ``category`` is a plain string with no read-time schema enforcement, so an
    unknown value degrades to "no category" rather than raising mid-search.
    Shared by ``_search_mem0`` and the topic-anchored pin so both paths agree
    on what an unrecognised category means (INV-5).
    """
    if 'category' not in meta:
        return None
    with contextlib.suppress(ValueError):
        return MemoryCategory(meta['category'])
    return None


# Canonical stage -> recon_pool map for per-cycle reconciliation summaries
# (metadata.kind == 'cycle_summary'), imported above from the leaf module
# reconciliation/recon_pool_map.py (task 2140) so this map and the per-stage
# _STAGE1_CYCLE_SUMMARY_RECON_POOL / _STAGE2_CYCLE_SUMMARY_RECON_POOL
# constants in reconciliation/stages/*.py are literally the same object —
# see recon_pool_map.py for why importing it here doesn't recreate the
# circular import that used to force a duplicated dict.


def _infer_recon_pool(meta: dict) -> str | None:
    """Infer the recon_pool tag for a cycle_summary write from metadata.stage.

    Returns None when meta['kind'] != 'cycle_summary' (non-cycle-summary
    writes are never touched) or when meta['stage'] is missing/unknown (the
    pool cannot be inferred; callers must not clobber any caller-supplied
    recon_pool in that case).
    """
    if meta.get('kind') != _CYCLE_SUMMARY_KIND:
        return None
    stage = meta.get('stage')
    if not isinstance(stage, str):
        return None
    return _CYCLE_SUMMARY_STAGE_TO_RECON_POOL.get(stage)


_REQUIRED_CYCLE_SUMMARY_KEYS: tuple[str, ...] = ('stage', 'run_id')


def _missing_cycle_summary_keys(meta: dict) -> list[str]:
    """Return which required keys among _REQUIRED_CYCLE_SUMMARY_KEYS are
    missing/invalid on a cycle_summary write; [] for non-cycle_summary kinds
    (and whenever all required keys are present and valid).

    stage is invalid when absent, non-str, or not a known key in
    _CYCLE_SUMMARY_STAGE_TO_RECON_POOL — the same "known stage" check
    _infer_recon_pool uses, so there is one source of truth for the stage
    set. run_id is invalid when absent, non-str, or empty/whitespace-only
    (an empty run_id is as useless to the Path-2 triple-filter
    count_memories_by_metadata({kind, run_id, stage}) pre-check as an absent
    one). Order is stable: 'stage' before 'run_id'.
    """
    if meta.get('kind') != _CYCLE_SUMMARY_KIND:
        return []

    missing: list[str] = []
    stage = meta.get('stage')
    if not isinstance(stage, str) or stage not in _CYCLE_SUMMARY_STAGE_TO_RECON_POOL:
        missing.append('stage')
    run_id = meta.get('run_id')
    if not isinstance(run_id, str) or not run_id.strip():
        missing.append('run_id')
    return missing


def _cycle_summary_run_id_backfill(meta: dict, causation_id: str | None) -> str | None:
    """Return a backfill value for a missing/invalid cycle_summary run_id, or
    None when there is nothing to repair (task 2109).

    run_id is LLM-supplied (see the reconciliation stage1/stage2 prompts) and
    empirically gets dropped under prompt-compliance failures. Rather than
    only warning (the task-2094 behavior), repair it server-side from an
    authoritative causation id — mirrors the _infer_recon_pool precedent
    (task 2077): derive/repair authoritatively rather than trust the LLM.

    Two candidate sources are checked, in order:
      1. meta['_causation_id'] — set by a direct in-process caller (and the
         literal source the task names).
      2. the causation_id parameter — the production MCP-boundary path:
         server/tools.py::_extract_causation pops '_causation_id' out of the
         metadata dict into this parameter before MemoryService.add_memory
         runs, so on the real reconciliation stage-agent path
         meta['_causation_id'] is always absent and the run_id value lives
         only in this parameter. Checking meta alone would never fire in
         production.

    Returns None (nothing to backfill) when: kind != 'cycle_summary'; run_id
    is already a non-empty string (must not clobber a valid value); or
    neither candidate source is a non-empty string.

    KNOWN LIMITATION (flagged in task 2109 amendment review): the
    causation_id parameter is authoritative BY CONVENTION, not by proof.
    server/tools.py::_extract_causation never actually passes None through —
    when '_causation_id' is absent from metadata it synthesizes a fresh
    str(uuid4()) on the spot (tools.py ~398-399). This function cannot tell
    that call-scoped synthetic UUID apart from a genuine run-scoped
    causation id (reconciliation/harness.py generates run_id the same way,
    via str(uuid4())), so a cycle_summary write that drops BOTH run_id and
    '_causation_id' before reaching the MCP boundary still gets a
    plausible-looking run_id backfilled here — silently suppressing the
    fallback warning that would otherwise flag the fully-dropped case, and
    handing the Path-2 triple-filter count_memories_by_metadata pre-check a
    run_id that will never match any sibling write from the same real run.
    Closing this gap requires _extract_causation to flag whether it
    synthesized (vs. received) the id and, for a synthesized id, skip this
    backfill in favor of the warning — a change to
    fused_memory/server/tools.py, outside this task's locked module scope.
    See TestCycleSummaryRunIdBackfillToolsBoundary in
    tests/test_memory_service.py, which pins today's behavior so this stays
    a tracked, visible follow-up rather than silent debt.
    """
    if meta.get('kind') != _CYCLE_SUMMARY_KIND:
        return None
    run_id = meta.get('run_id')
    if isinstance(run_id, str) and run_id.strip():
        return None
    for candidate in (meta.get('_causation_id'), causation_id):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _normalize_task_id_metadata(meta: dict) -> None:
    """Coerce ``meta['task_id']`` to ``str`` in place, when present and non-None.

    Shared by add_memory, add_system_record, count_memories_by_metadata, and
    get_memories_by_metadata (task 2620 and its amendment rounds, closing
    gaps flagged in the task-2620 review — add_system_record is a parallel
    Mem0-only write path sharing add_memory's exact-match read filters, and
    count_memories_by_metadata/get_memories_by_metadata are the read side of
    those same filters) so every path that can produce or consume a
    task_id-keyed marker gets the same handling: those read filters are
    exact-match, and the project-wide convention is a string task_id
    (recon_ledger's task_id column is TEXT; every reader queries with
    str(task_id)) — an int-typed value written without this coercion
    silently false-negatives against a str-typed query filter, making a
    write invisible to its own gate (e.g. the stage2_suppress
    completion-guard). Coercing at the write boundary closes that gap for
    every future write instead of relying on each LLM-prompt-driven writer
    to remember the convention (task 2620, sibling of task 2454's
    flag_dedup-specific fix).

    On the read side (count_memories_by_metadata/get_memories_by_metadata),
    callers pass their own ``filters`` dict; those two methods copy it
    before calling this helper so the caller's original dict is never
    mutated in place. This direction only protects a caller who queries
    with an int-typed task_id filter (forgetting the str convention)
    against the now-str-normalized data the write side produces — it does
    NOT retroactively make historical int-typed task_id values, or
    anything written by a path that bypasses add_memory/add_system_record,
    matchable. Qdrant's payload filter is type-sensitive, so a str-coerced
    query can only ever match str-typed stored data; reaching legacy
    int-typed rows needs a separate backfill/migration, not read-side
    coercion.

    Assumes a scalar (int/str) task_id, matching today's single-task-id
    write convention on this path. A list/tuple value would str()-coerce to
    a Python repr (e.g. ``'[5040, 5149]'``), not a filter-compatible
    canonical form — unlike ``server/recon_report._canonicalize_task_id_string``'s
    comma-joined-string canonicalization used elsewhere for multi-task dedup
    signatures. No current caller passes a non-scalar task_id on this path;
    if one ever does, canonicalize consistently with that helper instead of
    relying on this bare ``str()`` (task-2620 review, noted as a latent edge
    case rather than a live defect).
    """
    if 'task_id' in meta and meta['task_id'] is not None:
        meta['task_id'] = str(meta['task_id'])


def _stamp_unverified_claim(meta: dict, unverified_claim: bool) -> None:
    """Make the completion-claim gate the ONLY writer of ``UNVERIFIED_CLAIM_TAG``.

    The key is server-stamped, like ``category``, so a caller-supplied value
    is discarded rather than trusted: a write can neither forge the tag nor
    persist it as False, and an untagged record carries no key at all.
    Shared by add_memory and add_system_record, the two seams whose metadata
    reaches the validator that lists the key in ``SERVER_STAMPED_KEYS`` and so
    no longer censuses it as unknown (task 4715).
    """
    meta.pop(UNVERIFIED_CLAIM_TAG, None)
    if unverified_claim:
        meta[UNVERIFIED_CLAIM_TAG] = True


def _file_unknown_key_storm_under_primary_root(
    taskmaster: TaskmasterConfig | None,
    *,
    project_id: str,
    agent_id: str | None,
    keys: list[str],
) -> None:
    """File the storm escalation into the registry's primary root
    (``models/scope.py::configured_primary_root``), resolved per crossing.

    Blocking filesystem work end to end, so it runs off the event loop.  With
    no configured ``taskmaster.project_root`` there is no project queue to file
    into; the census lines are already out, so only the escalation is lost.
    """
    project_root = configured_primary_root(taskmaster)
    if not project_root:
        logger.debug(
            'memory_metadata: unknown-key storm from project_id=%r '
            'agent_id=%r but no project_root is configured; not escalating',
            project_id, agent_id,
        )
        return
    file_unknown_key_storm_escalation(
        project_root, project_id=project_id, agent_id=agent_id, keys=keys,
    )


async def _apply_memory_metadata_validation(
    meta: dict,
    *,
    project_id: str,
    agent_id: str | None,
    config: MemoryMetadataConfig,
    storm_detector: UnknownKeyStormDetector,
    taskmaster: TaskmasterConfig | None,
    parent_lookup: Callable[[str, str], Awaitable[dict | None]],
    reaches_mem0: bool,
    count_canonical: Callable[[str, dict], Awaitable[int]],
    find_canonical: Callable[..., Awaitable[list[dict]]],
    baseline: dict | None = None,
) -> None:
    """Validate the Mem0 metadata vocabulary at the write boundary, in place.

    Task 3195 (leaf β of ``docs/prds/memory-metadata-vocabulary.md``).  The
    third of this module's shared in-place metadata helpers, alongside
    :func:`_normalize_task_id_metadata` and
    :func:`_apply_cycle_summary_metadata_tagging`, and shared by ALL THREE
    Mem0 write paths — ``add_memory``, ``add_system_record`` and (task 3523)
    ``update_memory`` — for the same reason the task-2222 amendment made the
    cycle-summary tagging shared: PRD D8/§2 pin enforcement at the SERVICE
    seam precisely because ``add_system_record`` is a second write path that
    a tools-layer validator would leak past.  Call sites with drifting
    behaviour would reopen that hole.

    ``update_memory`` is the third such path and reproduced exactly that
    leak until task 3523: a patch could set any ``topic`` spelling or a
    second ``canonical`` for a taken topic without ever reaching this
    function.  D8/§2 enumerated only the two add paths, and that silence
    read as coverage.  If a FOURTH write path appears, it belongs here too —
    the enumeration above is the checkable list.

    Discharges five obligations:

    1. **Normalize + shape-check** via ``validate_memory_metadata`` (the only
       in-place mutation is ``supersedes`` scalar→list, PRD D2), plus (task
       3508) ``check_canonical_routing`` — the one shape rule that needs a
       routing fact the pure validator cannot see: ``canonical: True`` on a
       write that will not reach Mem0 is refused.
    2. **Resolve ``parent_id`` LIVENESS** (task 3197, leaf δ) — see below.
    3. **Census** every violation, fatal or not, so warn-mode leaves a trace.
    4. **Reject** — but ONLY when ``enforce`` is on AND at least one
       violation is fatal.  Unknown keys are never fatal, so flipping
       ``enforce`` cannot turn the 1,627-key long tail into an outage.
    5. **Re-check ``canonical`` UNIQUENESS** (task 3198, leaf ε) via
       :func:`_check_canonical_uniqueness`, which raises its own
       :class:`CanonicalUniquenessViolation`.  It runs AFTER the reject arm
       above: malformed metadata is refused on shape before any live-state
       probe is spent on it.

    ``baseline`` — JUDGE THE DELTA, NEVER THE CORPUS (task 3523).  The two
    add paths CREATE a record, so there is no pre-image: they pass no
    ``baseline`` and every obligation above applies to the whole dict,
    bit-identically to before this parameter existed.  ``update_memory``
    AMENDS one, and passes the record's pre-image custom subset.  When it is
    supplied, obligations 2 through 5 are reduced to what this write actually
    CHANGED — a violation the record already carried (on a key this write
    left alone) is neither re-censused nor re-rejected, the ``parent_id``
    liveness probe fires only for a parent this write ASSERTS, and the
    uniqueness probe fires only for a ``canonical``/``topic`` claim the
    record does not already hold.

    That reduction has THREE implementation sites, not one, because the
    rules reach live state differently.  Obligations 3 and 4 are reduced by
    the ``(key, code)`` subtraction below; obligation 5 by
    :func:`_check_canonical_uniqueness`'s guard 3; obligation 2 by its own
    claim-is-NEW gate on the liveness block, because the subtraction
    structurally cannot see liveness codes (the pure validator cannot
    produce them) and would let both survive every patch.  A fourth rule
    that reads live state needs its own gate too — the subtraction will not
    cover it.

    That reduction is not a leniency knob; it is what keeps ``enforce``
    meaning "reject WRITES" instead of quietly becoming "re-validate the
    corpus".  Both PRD §9 leaf ε's 2026-08-04 amendment and
    :func:`_check_canonical_uniqueness` state that model in prose, and task
    3626's decision to flip ``enforce`` on is measured against it (~20 → ~19
    false rejections/week).  Validating the full effective dict on every
    patch would silently invalidate that measurement: legacy records are
    known fatal-invalid today (``scripts/sweep_toolcall_xml_leak.py``
    enumerates the classes — unknown ``kind``, malformed ``supersedes``,
    non-bool ``canonical``), so re-tagging exactly those records would start
    failing the moment the flip landed.  ``scripts/retro_stamp_topics.py``
    is the in-repo bulk re-tagger that would hit it: it stamps ``topic``
    onto legacy records through THIS path, one metadata-only patch each.
    (That sweep is cited for the enumeration and for the re-tagging
    exposure, NOT as a caller of this arm — it repairs by delete + re-add
    through ``add_memory`` and pre-checks with ``validate_memory_metadata``
    itself, so it never reaches ``update_memory``.)  Costs one extra PURE
    synchronous
    ``validate_memory_metadata`` call on a shallow copy, and zero I/O; see
    the block comment at the subtraction for the two-halves forgiveness rule
    and its ordering constraints.

    LIVENESS IS HERE, NOT IN THE REGISTRY, on purpose.  Leaf β made
    ``validate_memory_metadata`` a pure synchronous function taking only a
    dict, so it structurally *cannot* perform a store lookup — a boundary
    its docstring states explicitly so a later leaf "cannot accidentally
    grow a second implementation of it in here (INV-5)".  This helper is
    the nearest layer that can reach a store, and it is already the SINGLE
    shared home for both write paths, so putting liveness here gets
    ``add_system_record`` covered by construction.  Only the CODES and the
    message wording stay in the registry, behind
    :func:`~fused_memory.memory_metadata.parent_liveness_violation`, so the
    rule still has exactly one normative home.

    The lookup fires only when ``parent_id`` is PRESENT, already
    shape-valid, *and* (task 3523, when a ``baseline`` is supplied) actually
    ASSERTED by this write: the common write path (no ``parent_id`` at all —
    leaf α measured zero live records carrying one) pays no round-trip, an
    id no store could resolve is never spent on, and a patch that leaves an
    existing ``parent_id`` untouched is answerable for neither the lookup
    nor its verdict.  Liveness ADDS a violation
    rather than opening a second rejection path: because
    ``parent_liveness_violation`` is ``fatal=True``, warn mode censuses and
    proceeds while ``enforce`` rejects, both through the same arms below.

    A lookup that FAILS is a different fact from a parent that is gone, and
    gets its own code (``parent_id_liveness_unavailable``).
    ``Mem0Backend.get_point_by_id`` propagates a Qdrant read-timeout rather
    than collapsing it into ``None`` precisely to preserve that
    distinction; folding both into ``dead_parent_id`` would discard it here
    and tell an operator a live parent is dead.  That code is fatal too, so
    ``enforce`` fails CLOSED on it — INV-3 read literally: an actor that
    cannot corroborate must not act.  The blast radius of failing closed is
    confined to writes that actually carry ``parent_id``, a population leaf
    α measured at zero live records, and only while ``enforce`` is on.

    ``parent_lookup`` is REQUIRED and takes no ``None`` default.  A
    defaultable resolver would let a future third write path construct this
    helper without one and silently skip liveness — reintroducing the exact
    silent-orphan class leaf δ exists to close, and doing it invisibly.

    ``reaches_mem0`` IS THE ROUTING OUTCOME, NOT THE CATEGORY, and is
    REQUIRED — no default, for the same reason as ``parent_lookup`` above.
    "Will this land in Mem0", not "is the category Mem0-primary", because
    ``dual_write=True`` routes a Graphiti-primary category into Mem0 too,
    where ``canonical`` IS stored and IS enforceable.  ``add_memory`` passes
    its own ``write_mem0``; ``add_system_record`` and ``update_memory`` pass
    ``True``, because both always land in Mem0 whatever their ``category``
    tag.

    The enforce flags are read PER CALL off the shared config object rather
    than captured, so a config edit takes effect on the next write.

    Raises :class:`MemoryMetadataValidationError` when enforcing.  Everything
    else here — the census line, the storm detector, the escalation filing —
    is strictly best-effort and structurally cannot raise, because it runs on
    the live memory write path where a raise would fail the write because the
    *complaint about* the write failed.

    ASYNC ON PURPOSE — do not re-inline the escalation hop.  Validation,
    census and detection are pure CPU and stay inline, but
    ``file_unknown_key_storm_escalation`` does blocking filesystem I/O
    (``EscalationQueue`` construction, a queue-directory scan, a durable
    fsync-flushed write), and so does resolving the root it files into, which
    is why ``taskmaster`` is passed unresolved and resolved only inside the
    hop, on a crossing.  Called directly from these coroutines it would run
    that I/O ON the event loop and stall every other concurrent memory write
    for its duration.  The ported precedent
    (``middleware/candidate_key_escalation``) is invoked from a synchronous
    SQLite-migration path, so its never-raises contract transfers but its
    sync-context assumption does not.  ``asyncio.to_thread`` is awaited rather
    than fire-and-forgotten so the call can never outlive the write or be
    dropped by task GC; it yields the loop, which is the property that
    matters.
    """
    violations = validate_memory_metadata(meta)

    # parent_id LIVENESS (leaf δ). Gated on the SHAPE check having passed —
    # `validate_memory_metadata` emits `invalid_parent_id_shape` under the
    # same key, so any parent_id-keyed violation means the id is malformed
    # and no store could resolve it in that spelling.
    #
    # ALSO gated on the parent_id claim being NEW (task 3523), mirroring
    # `_check_canonical_uniqueness`'s guard 3 in shape and for the same
    # reason. Liveness is the ONE rule the (key, code) subtraction below
    # structurally cannot delta-scope: the baseline set is built by the PURE
    # `validate_memory_metadata`, which cannot produce `dead_parent_id` or
    # `parent_id_liveness_unavailable`, so those codes would survive the
    # subtraction on EVERY patch — including one that never mentions
    # parent_id. A record whose parent was later deleted would then become
    # permanently un-patchable under `enforce` (and census a `dead_parent_id`
    # line per patch under the shipped warn mode), which is exactly the
    # "`enforce` re-validates the corpus" failure the delta rule exists to
    # prevent. So the scoping happens HERE, at the source, instead.
    #
    # Fail-CLOSED is preserved for every write that ASSERTS a parent: a new
    # or CHANGED parent_id still pays the round-trip and still rejects under
    # `enforce`. Only an untouched pre-existing one is forgiven — the same
    # value-unchanged half the shape rules use below. Compared raw rather
    # than against the normalized copy because `validate_memory_metadata`'s
    # only in-place mutation is `supersedes`; `parent_id` is never rewritten.
    if (
        'parent_id' in meta
        and (baseline is None or baseline.get('parent_id') != meta['parent_id'])
        and not any(v.key == 'parent_id' for v in violations)
    ):
        try:
            parent = await parent_lookup(project_id, meta['parent_id'])
        except Exception as exc:
            # `Exception`, never `BaseException`: CancelledError,
            # KeyboardInterrupt and SystemExit must keep propagating, per
            # the repo's cancellation convention.
            #
            # The exception TYPE is logged so the raw backend cause is
            # degraded, not discarded — the census code says only "could
            # not be checked", and an operator debugging a burst of
            # `parent_id_liveness_unavailable` needs something to correlate
            # against.
            logger.warning(
                'memory_metadata: parent_id liveness lookup failed for '
                'project_id=%r parent_id=%r: %s: %s',
                project_id, meta['parent_id'], type(exc).__name__, exc,
            )
            liveness_code = PARENT_ID_UNAVAILABLE_CODE
        else:
            liveness_code = None if parent is not None else PARENT_ID_DEAD_CODE
        if liveness_code is not None:
            violations.append(
                parent_liveness_violation(meta['parent_id'], code=liveness_code)
            )

    # DELTA SCOPING (task 3523) — judge what this write CHANGED, never the
    # record at rest.  Supplied only by `update_memory`, which is amending an
    # existing record; the two add paths create one and so have no pre-image,
    # pass no baseline, and are bit-identical to before.
    #
    # Reducing the set here, ONCE, is what makes the rule uniform: all three
    # arms below — census, storm detector, enforce-reject — then operate on
    # NEW violations only.  Re-censusing a pre-existing violation on every
    # patch would inflate the census stream the task-3626 flip is measured
    # from and trip false unknown-key storms off a long tail that was already
    # counted; re-rejecting one would quietly restate `enforce` from "rejects
    # WRITES" to "re-validates the corpus", which is the model both
    # `_check_canonical_uniqueness`'s docstring and PRD §9 leaf ε's
    # 2026-08-04 amendment state and measure against.
    #
    # AFTER the liveness block on purpose: that block gates its round-trip on
    # `parent_id` carrying no shape violation, so subtracting first would let
    # a pre-existing `invalid_parent_id_shape` spend a lookup on an id no
    # store could resolve and then census `dead_parent_id` for it — blaming
    # the wrong rule, which leaf δ explicitly forbids.
    #
    # THIS SUBTRACTION DOES NOT DELTA-SCOPE LIVENESS, and cannot: `already`
    # comes from the PURE `validate_memory_metadata`, which structurally
    # cannot emit `dead_parent_id` / `parent_id_liveness_unavailable`, so
    # `(v.key, v.code) not in already` is unconditionally True for both and
    # they would survive every patch. Liveness is delta-scoped at its SOURCE
    # instead — see the claim-is-NEW gate on the block above. Do not "unify"
    # the two by deleting that gate and relying on this list comprehension:
    # it would silently reinstate corpus re-validation for exactly one rule.
    #
    # Forgiven only when BOTH halves hold: the baseline already carried this
    # (key, code) AND the write left that key's value alone.  (key, code)
    # alone is not enough — swapping one bad slug for a DIFFERENT bad slug
    # repeats the pair while being entirely this write's doing, and would
    # earn a free pass.  "Judge what the write CHANGED" is about the KEY's
    # value, not about which rule happens to fire.
    #
    # Compared against the NORMALIZED baseline copy, not the raw pre-image:
    # `validate_memory_metadata` mutates in place, so a record whose stored
    # `supersedes` is a legacy scalar would otherwise read as "changed" on
    # every patch that never mentioned it.
    #
    # One extra PURE synchronous call on a shallow COPY, and zero I/O.
    if baseline is not None:
        _unset = object()
        before = dict(baseline)
        already = {
            (v.key, v.code)
            for v in validate_memory_metadata(before)
        }
        violations = [
            v for v in violations
            if (v.key, v.code) not in already
            or meta.get(v.key, _unset) != before.get(v.key, _unset)
        ]

    # Extended IMMEDIATELY BEFORE the `if violations:` block below, and that
    # placement is load-bearing (task 3508): folding the routing rule into the
    # SAME list gives it census emission and the `enforce and any(v.fatal)`
    # rejection — which precedes the write-ahead Mem0 intent and every backend
    # call — with zero new machinery.
    #
    # AFTER the delta subtraction on purpose: the subtraction scopes only
    # codes the PURE validator can emit about the record at rest, whereas
    # this rule is a fact about THIS write's routing.  The only caller that
    # supplies a baseline (`update_memory`) passes `reaches_mem0=True`, under
    # which the rule cannot fire, so delta-scoping it would be moot.
    violations += check_canonical_routing(meta, reaches_mem0=reaches_mem0)
    # NOTE: this is `if violations:`, not an early `return` — the canonical
    # uniqueness re-check below must still run for metadata that is
    # perfectly well-formed, which is the overwhelmingly common case for a
    # canonical write.  An early return here would make the whole check
    # dead code that still looked wired up.
    if violations:
        emit_schema_warnings(violations, project_id=project_id, agent_id=agent_id)

        unknown_keys = [v.key for v in violations if v.code == 'unknown_key']
        if unknown_keys and storm_detector.record(project_id, agent_id, unknown_keys):
            await asyncio.to_thread(
                _file_unknown_key_storm_under_primary_root,
                taskmaster,
                project_id=project_id,
                agent_id=agent_id,
                keys=unknown_keys,
            )

        if config.enforce and any(v.fatal for v in violations):
            raise MemoryMetadataValidationError([v for v in violations if v.fatal])

    await _check_canonical_uniqueness(
        meta,
        project_id=project_id,
        agent_id=agent_id,
        config=config,
        reaches_mem0=reaches_mem0,
        count_canonical=count_canonical,
        find_canonical=find_canonical,
        baseline=baseline,
    )


#: Returned as the incumbent id when the count says an incumbent exists but
#: the follow-up scroll comes back empty (a concurrent delete between the two
#: round-trips).  A structured rejection with an unresolvable id beats an
#: IndexError on the live write path.
_CANONICAL_INCUMBENT_UNKNOWN = '<unknown>'


async def _check_canonical_uniqueness(
    meta: dict,
    *,
    project_id: str,
    agent_id: str | None,
    config: MemoryMetadataConfig,
    reaches_mem0: bool,
    count_canonical: Callable[[str, dict], Awaitable[int]],
    find_canonical: Callable[..., Awaitable[list[dict]]],
    baseline: dict | None = None,
) -> None:
    """Enforce <=1 canonical memory per ``(project, topic)`` (PRD V1, INV-3).

    The live half of ``canonical``.  It lives HERE rather than in
    :func:`~fused_memory.memory_metadata.validate_memory_metadata` because
    it needs store state, and that validator is pure by construction — the
    shape half (``canonical_without_topic``) stays there.

    Collaborators are injected as bound callables rather than as ``self``,
    matching how this seam already takes ``storm_detector``/``config``: the
    module-level helper stays decoupled from ``MemoryService`` and trivially
    stubbable.

    SCOPE — THE INVARIANT HOLDS FOR ALL SIX CATEGORIES ONCE ``enforce`` IS
    ON, NOT TODAY (task 3508; supersedes the 3198 amendment, whose text
    said the scope limit was permanent and is now wrong).  Both probes are
    still Mem0/Qdrant payload filters, and this seam still runs BEFORE the
    ``write_graphiti``/``write_mem0`` branching so no write path can bypass
    the vocabulary rules.  What changed is what happens to a canonical
    write that will not reach Mem0: the seam now REFUSES it
    (``check_canonical_routing`` → ``canonical_on_non_mem0_write``, fatal)
    instead of admitting it, so either the write lands in Mem0 and this
    probe checks uniqueness exactly as before, or the assertion never
    happens — at zero new I/O.

    BUT THAT REFUSAL IS WARN-MODE-FIRST, behind the same
    ``memory_metadata.enforce`` flag as every sibling check, and the flag
    SHIPS OFF.  Under the default a doomed canonical write is censused and
    still proceeds, its marker discarded exactly as before: the mechanism
    is in place, the closure is not yet live, and the only live-fleet
    change is one extra census line.  Do not read the paragraph above as
    describing today's fleet.  Task 3626 is the gate for the flip.

    THE PREDICATE IS ``reaches_mem0``, NOT CATEGORY MEMBERSHIP — and that
    is the hazard the superseded text correctly identified, preserved
    rather than lost.  ``dual_write=True`` routes a Graphiti-primary
    category into Mem0 too, where ``canonical`` genuinely IS stored and IS
    enforceable; keying on category would be wrong exactly when it
    mattered.  Keying on the routing OUTCOME is what lets the probe be
    skipped safely: the old always-probe rule was a conservative PROXY for
    "dual_write might route this into Mem0", and ``reaches_mem0`` measures
    that condition exactly instead of approximating it.
    ``test_dual_write_canonical_is_rejected_when_a_mem0_twin_exists`` pins
    the dual_write direction specifically so a later reader cannot
    "simplify" this to ``resolved_category in MEM0_PRIMARY``.

    WHY A GRAPHITI-SIDE COUNT WAS REJECTED RATHER THAN DEFERRED — do not
    fake one here.  On the Graphiti path the metadata is DISCARDED, not
    merely uncounted, and there is no filtered count to issue against it
    even if it were kept.  The measurement (graphiti_core 0.28.2) is
    single-homed rather than restated: see
    :func:`~fused_memory.memory_metadata.check_canonical_routing`'s
    docstring for the discard finding, and the leaf-ε section of
    ``docs/prds/memory-metadata-vocabulary.md`` for the four findings that
    make a Graphiti-side count a PRD-sized change rather than a leaf.

    PROBE FAILURE (3198 amendment).  Both probes talk to Qdrant and
    ``Mem0Backend.count_by_metadata`` propagates a read timeout by
    contract, so the probe can fail for reasons that have nothing to do
    with the write.  Explicitly decided, not incidental:

    * a failure is ALWAYS censused, under ``code``
      ``canonical_uniqueness_check_unavailable`` — degradation is loud, and
      an operator can grep the same census stream they already watch;
    * ``enforce = False`` (the shipped default) → the write PROCEEDS.  Warn
      mode's whole contract is "census the violation and let the write
      through"; failing a valid write because the *complaint machinery* was
      unavailable would be strictly worse than the duplicate it is trying to
      prevent, and would contradict this seam's promise that everything but
      the enforce-raise is best-effort;
    * ``enforce = True`` → FAIL CLOSED: the original backend error is
      re-raised.  An operator who turned enforcement on asked for the
      invariant to hold; admitting an unverifiable canonical would be the
      silent fail-soft the house norm forbids.  The error surfaces as
      itself (bare ``raise``, traceback intact) rather than being dressed up
      as a :class:`CanonicalUniquenessViolation`, because "the store was
      unreachable" and "a duplicate exists" are different facts and a caller
      must be able to tell them apart.

    Ordering and guards are load-bearing — the ORDINARY write path must
    issue ZERO extra round-trips:

    1. not an asserted canonical → return.  Every non-canonical write, i.e.
       almost all of them, stops here having done no I/O.
    2. ``topic`` missing or not slug-valid → return.  The shape violation
       was already reported by the pure validator, and we must never build
       a query on a malformed key (``count_by_metadata`` also rejects an
       empty filter).
    3. *baseline* supplied and the effective ``(canonical, topic)`` claim
       EQUALS the baseline's → return (task 3523).  This write asserts no
       claim the record does not already hold, so there is nothing new to
       check, and ε's contracted zero-extra-round-trips property must hold
       for a no-op too.  Only ``update_memory`` supplies a baseline; the two
       add paths pass none, keep this guard inert, and so keep today's exact
       guard order and round-trip count.

       THIS IS WHAT MAKES SELF-INCUMBENCY STRUCTURALLY IMPOSSIBLE — do not
       "fix" it later by adding an ``exclude_id``.  The probe now runs only
       when the record is ACQUIRING a claim, and a record that does not yet
       hold the claim in the store cannot appear in the store-side count.
       An ``exclude_id`` would instead cost an extra round-trip on every
       canonical patch, need ``limit=2`` to filter self out of the scroll,
       add a parameter to both injected collaborators, and risk
       over-excluding a genuine duplicate — while STILL needing this guard
       to avoid probing on a no-op.

       Compared as a PAIR, not on ``canonical`` alone: a canonical record
       re-homed from topic T to topic U changes no ``canonical`` value but
       is acquiring a claim at U, where it genuinely is not the incumbent.
       The held claim is read through ``is_canonical``, so a non-bool
       pre-image (int ``1`` or ``1.0``) is not a held claim and is probed.
    4. the write will not reach Mem0 → return (task 3508).  The seam already
       censused — and under ``enforce`` refused — it as
       ``canonical_on_non_mem0_write``; the probe could only ever count 0.
    5. count == 0 → return.  The happy path pays exactly one exact Qdrant
       count and never scrolls.
    6. otherwise resolve the incumbent's id and reject.

    WHY COUNT THEN SCROLL: V1 contract-fixes ``count_memories_by_metadata``
    as the INV-3 mechanism, but also requires the error to name the existing
    canonical's id — which an ``int`` structurally cannot carry.  Counting
    first honours both, and confines the second round-trip to a path that is
    already failing the write, where its cost is irrelevant.

    WHY THE EXISTING ``enforce`` FLAG AND NOT A NEW ONE: measured, not
    assumed.  When this was written the live ``dark_factory`` corpus held
    exactly ONE ``canonical: true`` record, and its ``topic`` was
    ``eval_worktree_plan_tools_missing`` — snake_case, which fails
    ``TOPIC_SLUG_RE``.  Enforcing uniqueness on day one over a topic key
    whose own live values still only warn would be the census-refuted-premise
    outage the warn default exists to prevent, and would make uniqueness the
    single fatal check that ignores the flag every sibling check honours.

    THAT SPECIFIC HAZARD IS NOW CLEARED, AND θ WAS NOT ACTUALLY THE GATE
    (measured 2026-08-04).  Two corrections to the paragraph above, both
    recorded because the original wording sent a reader to the wrong check:

    * ``retro_stamp_topics.py`` has now been RUN (``--apply``), and the
      residual records outside its id-bounded manifest were normalized too,
      so ``legacy_topic_spelling_remains`` is empty and every live
      ``canonical: true`` topic conforms in BOTH projects.  Note the trap
      this sentence used to set: task 3201 was ``done`` for months meaning
      the SCRIPT had landed, while the sweep had never been applied
      (``stamped_total: 0``).  "Has θ landed?" is the wrong question —
      re-run the script and read ``legacy_topic_spelling_remains``.
    * θ was necessary bookkeeping but nearly irrelevant to blast radius.
      ``enforce`` rejects WRITES and never re-validates the corpus, so
      normalizing records at rest moved the measured false-rejection rate
      by ~1/week (~20 → ~19).  Rejections came from NEW writes by writers
      who had never been told the rule — and leaf ι (task 3202) has now
      told SOME of them.  Read the coverage precisely before flipping
      anything; "ι landed" is the same wrong question θ set above.

      COVERED by ι: ``orchestrator.agents.roles`` splices
      ``METADATA_VOCABULARY_INSTRUCTIONS`` onto ``_MEMORY_INSTRUCTIONS``,
      reaching the five memory-writing agent roles (architect, implementer,
      debugger, deep_reviewer, simple_task), plus the two interactive
      surfaces ``CLAUDE.md`` and ``.claude/commands/memory.md``.

      NOT COVERED by ι — and this is the one that matters: the
      reconciliation STAGE prompts.  ``reconciliation/prompts/stage1.py``
      still says nothing about slugs, kebab-case or ``topic``, and Stage 1's
      ``recon-stage-memory_consolidator`` is the writer the PRD measured as
      the TOP source of rejections in BOTH projects
      (``docs/prds/memory-metadata-vocabulary.md``, the 2026-08-04
      amendment).  It is unattended, so a hard reject there is silent.

      What the pin actually guarantees is likewise narrower than "the
      vocabulary agrees with this registry".
      ``fused-memory/tests/test_metadata_vocabulary_prompt_pinning.py``
      relates the prose to this module on exactly two axes: the five
      ``RESERVED_VOCABULARY_KEYS`` names each have a documented line, and
      the quoted slug cap resolves to ``TOPIC_SLUG_MAX_LEN``.  The prose's
      kebab-case DESCRIPTION is not pinned to ``TOPIC_SLUG_RE`` — no test
      would fail if the regex changed shape and the prose did not.

      So 3626 must do one of two things before flipping ``enforce``, not
      assume ι discharged the precondition: extend the vocabulary section to
      the stage prompts (``prompts/stage1.py`` first), or re-measure the
      rejection rate PER WRITER and confirm the uncovered stages are not
      still generating it.  Either way the empirical question stands —
      whether the measured false-rejection rate ACTUALLY fell for the
      writers that WERE told.  Re-measure it; do not assume it did.

    STILL TRUE AFTER TASK 3523, and deliberately so.  Wiring this seam into
    ``update_memory`` added a third write path, but its enforcement is
    DELTA-scoped: a patch is judged only on the violations and claims it
    introduces, so amending a record never re-validates what that record
    already carried.  Had it been full-dict instead, every patch of a legacy
    record would have become a rejection under ``enforce`` and the ~19/week
    figure above — the number 3626 flips against — would have silently
    stopped describing the system.  Guard 3 is the uniqueness half of that
    rule; see :func:`_apply_memory_metadata_validation`'s ``baseline`` for
    the shape half.

    Task 3626 is the gate that re-measures and decides the flip; it carries
    the full model and the re-measurement recipes.  Do not flip from this
    docstring alone.

    RESIDUAL — this check is inherently TOCTOU-windowed: two concurrent
    first-canonical writes for one topic can both observe 0 and both
    succeed.  The PRD specifies no locking and Qdrant has no unique
    constraint, so the window is stated plainly rather than papered over
    with an implication of atomicity.  ``pick_survivor``
    (``fused-memory/scripts/audit_duplicate_memories.py``) remains the
    after-the-fact backstop that resolves a duplicate pair.  Do NOT add
    locking here — that would be an unreviewed scope expansion.
    """
    if not is_canonical(meta):
        return

    topic = meta.get('topic')
    if not isinstance(topic, str) or not is_valid_topic_slug(topic):
        return

    # Guard 3 (task 3523) — no NEW claim, no probe.  See the numbered list in
    # the docstring: this is what makes the record's own presence in the
    # store irrelevant, so no `exclude_id` is needed anywhere below.
    if (
        baseline is not None
        and is_canonical(baseline)
        and baseline.get('topic') == topic
    ):
        return

    # Guard 4 (task 3508) — this write cannot land in Mem0, so the probe could
    # only ever count 0.  Skipping it saves the round-trip and keeps a probe
    # failure from censusing `canonical_uniqueness_check_unavailable` for a
    # write the seam has already censused as `canonical_on_non_mem0_write`.
    if not reaches_mem0:
        return

    filters = {'topic': topic, 'canonical': True}

    def _census(code: str, message: str) -> None:
        """Emit one uniqueness census line.

        Routed through the SAME ``emit_schema_warnings`` path the shape
        violations use, so every code this check can produce is
        grep-anchored in the one census format operators already know
        (V1: "grep-anchored, never renamed").
        """
        emit_schema_warnings(
            [MetadataViolation(key='canonical', code=code, message=message, fatal=True)],
            project_id=project_id,
            agent_id=agent_id,
        )

    try:
        if await count_canonical(project_id, filters) == 0:
            return
        records = await find_canonical(project_id, filters, limit=1)
    except Exception as exc:
        # The PROBE failed, not the write — a Qdrant timeout/outage, which
        # `count_by_metadata` propagates by contract.  Always censused
        # (degradation is loud); fail-open under the shipped warn default
        # because failing a valid write when only the complaint machinery
        # broke is worse than the duplicate it guards against; fail-closed
        # under `enforce` because an unverifiable canonical must not be
        # admitted silently.  Re-raised bare so the caller sees the real
        # backend error rather than a CanonicalUniquenessViolation that
        # would assert a duplicate we never actually observed.  Full
        # reasoning under PROBE FAILURE in the docstring.
        _census(
            'canonical_uniqueness_check_unavailable',
            f'could not verify <=1 canonical per (project, topic) for '
            f'project_id={project_id!r} topic={topic!r}: '
            f'{type(exc).__name__}: {exc}',
        )
        if config.enforce:
            raise
        return

    incumbent_id = (
        records[0].get('id', _CANONICAL_INCUMBENT_UNKNOWN)
        if records
        else _CANONICAL_INCUMBENT_UNKNOWN
    )
    error = CanonicalUniquenessViolation(
        project_id=project_id, topic=topic, incumbent_id=incumbent_id
    )

    # `config.enforce` is read PER CALL off the shared config object, never
    # captured, so a config edit takes effect on the next write — the same
    # note this seam already makes about the shape-check enforce flag.
    if config.enforce:
        raise error

    # Warn mode: census the violation and let the write proceed.
    _census('canonical_uniqueness_violation', str(error))


def _strip_recon_pool_from_non_cycle_summary(
    meta: dict,
    *,
    project_id: str,
    agent_id: str | None,
) -> None:
    """Enforce "a Mem0 record carries recon_pool only if kind == cycle_summary"
    (task 3239) by popping a caller-supplied recon_pool from any other write,
    with one WARNING so the prompt-compliance failure behind it stays visible.

    Keys on the key's presence, not its value: an unhashable LLM-supplied
    value cannot raise, and a list value (which Qdrant would still match
    element-wise against the pool filter) is stripped too.
    """
    if meta.get('kind') == _CYCLE_SUMMARY_KIND or 'recon_pool' not in meta:
        return
    stripped = meta.pop('recon_pool')
    logger.warning(
        'MemoryService: stripped caller-supplied recon_pool=%s from a '
        'non-cycle_summary write (kind=%s, agent_id=%s) — recon_pool is '
        'server-stamped on kind=cycle_summary writes only, and a stray tag '
        'would join a reconciliation trim pool',
        _safe_repr(stripped), _safe_repr(meta.get('kind')), agent_id,
        extra={
            'project_id': project_id,
            'agent_id': agent_id,
            'kind': meta.get('kind'),
            'caller_recon_pool': stripped,
        },
    )


def _apply_cycle_summary_metadata_tagging(
    meta: dict,
    causation_id: str | None,
    *,
    project_id: str,
    agent_id: str | None,
) -> None:
    """Apply server-side cycle_summary metadata tagging to ``meta`` in place.

    Shared by add_memory and add_system_record (task 2222 amendment) so
    every write path that can carry a cycle_summary payload gets the same
    authoritative treatment: recon_pool auto-tag from metadata.stage (task
    2077) — the pool-cap trim
    (reconciliation/summary_pool.py::enforce_summary_pool_cap) enumerates on
    recon_pool together with kind, while
    fused-memory/scripts/prune_recon_cycle_summaries.py keys on kind and
    stage; run_id auto-backfill from the causation id (task 2109) — run_id
    drives the Path-2 triple-filter verification pre-check; and a WARNING
    for whatever remains missing/invalid after the backfill (task
    2094/2109), so an untagged or unverifiable cycle_summary write is
    observable instead of silently piling up unbounded or dropping out of
    the Path-2 pre-check. A write whose kind is not cycle_summary is left
    untouched EXCEPT that a caller-supplied recon_pool is stripped, with one
    WARNING (task 3239, :func:`_strip_recon_pool_from_non_cycle_summary`).
    """
    _strip_recon_pool_from_non_cycle_summary(
        meta, project_id=project_id, agent_id=agent_id,
    )

    inferred_recon_pool = _infer_recon_pool(meta)
    if inferred_recon_pool is not None:
        meta['recon_pool'] = inferred_recon_pool

    backfilled_run_id = _cycle_summary_run_id_backfill(meta, causation_id)
    if backfilled_run_id is not None:
        meta['run_id'] = backfilled_run_id

    missing_keys = _missing_cycle_summary_keys(meta)
    if missing_keys:
        logger.warning(
            'MemoryService: cycle_summary write missing required '
            'metadata key(s) %s — stage drives recon_pool (pool-cap trim); '
            'run_id drives the Path-2 triple-filter verification pre-check',
            missing_keys,
            extra={
                'project_id': project_id,
                'stage': meta.get('stage'),
                'run_id': meta.get('run_id'),
                'caller_recon_pool': meta.get('recon_pool'),
                'causation_id': causation_id,
                'missing_cycle_summary_keys': missing_keys,
            },
        )


class MemoryNotFoundError(Exception):
    """Raised when a mem0 memory id is not found."""


def memory_not_found(
    store: str, memory_id: str, project_id: str, *, nothing_was: str
) -> dict:
    """The RETURNED refusal for a mutation whose target id resolves to nothing."""
    return {
        'error': (
            f'Memory {memory_id!r} does not exist in {store} for project '
            f'{project_id!r}; nothing was {nothing_was}.'
        ),
        'error_type': 'MemoryNotFound',
        'store': store,
        'id': memory_id,
    }


def _serialize_temporal(
    valid_at: Any,
    invalid_at: Any,
) -> dict[str, str | None] | None:
    """Serialize valid_at/invalid_at to an ISO 8601 dict or None.

    Returns None when both values are None (common case — no temporal context).
    Uses .isoformat() when available, falls back to str() for pre-serialized strings
    or other types.
    """
    if valid_at is None and invalid_at is None:
        return None

    def _to_iso(v: Any) -> str | None:
        if v is None:
            return None
        if hasattr(v, 'isoformat'):
            return v.isoformat()
        return str(v)

    return {
        'valid_at': _to_iso(valid_at),
        'invalid_at': _to_iso(invalid_at),
    }


def _created_at_to_utc_iso(created_at: datetime | None) -> str | None:
    """Serialize an episode's or edge's created_at to canonical UTC ISO-8601, or None.

    str(created_at) preserves the stored UTC offset (and uses a space
    separator), so emitted-string order can diverge from instant order
    when episodes carry differing offsets. Normalizing to UTC ISO-8601
    makes the emitted strings sort lexically iff the instants do. Naive
    (tzinfo-less) values are assumed to already be UTC, matching
    retrieve_episodes' own naive-datetime handling.
    """
    if created_at is None:
        return None
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    return created_at.astimezone(UTC).isoformat()


def _node_to_dict(n: Any) -> dict:
    """Normalize a Graphiti node into get_entity's node dict shape.

    Accepts either a dict (exact-match path, from graphiti.get_nodes_by_exact_name)
    or an object with attributes (fuzzy-match path, from graphiti.search_nodes).
    Missing/None 'labels' default to [] in both cases.
    """
    if isinstance(n, dict):
        uuid, name, summary, labels = n.get('uuid'), n.get('name'), n.get('summary'), n.get('labels')
    else:
        uuid = getattr(n, 'uuid', None)
        name = getattr(n, 'name', None)
        summary = getattr(n, 'summary', None)
        labels = getattr(n, 'labels', None)
    return {'uuid': uuid, 'name': name, 'summary': summary, 'labels': labels or []}


def _edge_to_dict(e: Any) -> dict:
    """Normalize a Graphiti edge into get_entity's edge dict shape.

    Accepts either a dict (exact-match path, from graphiti.get_valid_edges_for_node —
    a DatedEdgeDict {uuid, fact, name, valid_at, invalid_at} carrying the stored
    ISO-8601 validity window) or an object with attributes (fuzzy-match path, from
    graphiti.search — a graphiti_core EntityEdge with valid_at/invalid_at). Both
    shapes map their window through _serialize_temporal.
    """
    if isinstance(e, dict):
        return {
            'uuid': e.get('uuid'),
            'fact': e.get('fact', ''),
            'temporal': _serialize_temporal(e.get('valid_at'), e.get('invalid_at')),
        }
    return {
        'uuid': getattr(e, 'uuid', None),
        'fact': getattr(e, 'fact', str(e)),
        'temporal': _serialize_temporal(
            getattr(e, 'valid_at', None),
            getattr(e, 'invalid_at', None),
        ),
    }


def _edge_is_retired(edge: Any) -> bool:
    """True when a graphiti-core ``EntityEdge``'s ``invalid_at`` is set — the
    Python mirror of backends/relates_to_schema.py::ACTIVE_EDGE_PREDICATE, which
    explains why ``expired_at`` is deliberately not consulted (a restored edge
    keeps it).
    """
    return getattr(edge, 'invalid_at', None) is not None


def _edge_provenance(edge: Any) -> list[str]:
    return [str(ep) for ep in (getattr(edge, 'episodes', None) or [])]


def _surviving_search_edges(
    edges: Sequence[Any], planned_uuids: set[str], *, include_planned: bool, limit: int,
) -> list[tuple[Any, bool]]:
    """The first *limit* search edges a caller sees, each paired with whether it is planned-only.

    A retired edge is dropped, and so is a planned-only edge (every provenance
    episode planned) unless *include_planned*.
    """
    survivors: list[tuple[Any, bool]] = []
    for edge in edges:
        if len(survivors) >= limit:
            break
        if _edge_is_retired(edge):
            continue
        provenance = _edge_provenance(edge)
        is_planned = bool(provenance) and all(ep in planned_uuids for ep in provenance)
        if is_planned and not include_planned:
            continue
        survivors.append((edge, is_planned))
    return survivors


def _edge_endpoint_uuids(edge: Any) -> tuple[str, ...]:
    """The distinct node uuids a graphiti-core ``EntityEdge`` joins, source first."""
    ends = (getattr(edge, 'source_node_uuid', None), getattr(edge, 'target_node_uuid', None))
    return tuple(dict.fromkeys(node_uuid for node_uuid in ends if node_uuid))


def _graph_search_result(
    edge: Any, rank: int, *, is_planned: bool, node_names: Mapping[str, str],
) -> MemoryResult:
    """A surviving search edge as a MemoryResult naming its endpoints, source first."""
    metadata: dict[str, Any] = {'store_rank': rank, 'store_score': None}
    if is_planned:
        metadata['planned'] = True
    return MemoryResult(
        id=getattr(edge, 'uuid', str(rank)),
        content=getattr(edge, 'fact', str(edge)),
        category=None,
        source_store=SourceStore.graphiti,
        relevance_score=_rrf_score(rank),
        provenance=_edge_provenance(edge),
        temporal=_serialize_temporal(
            getattr(edge, 'valid_at', None), getattr(edge, 'invalid_at', None),
        ),
        entities=list(dict.fromkeys(
            node_names[node_uuid]
            for node_uuid in _edge_endpoint_uuids(edge)
            if node_uuid in node_names
        )),
        metadata=metadata,
        created_at=_created_at_to_utc_iso(getattr(edge, 'created_at', None)),
        **graphiti_hit_attribution(getattr(edge, 'group_id', None)),
    )


# Defensive: resolve the embedding-provider's RateLimitError class at module
# load. If the openai SDK is absent or its exception hierarchy is renamed,
# _is_rate_limit_or_quota_error still works via its duck-typed fallback checks
# below rather than raising an ImportError.
try:
    from openai import RateLimitError as _OpenAIRateLimitError
except Exception:
    _OpenAIRateLimitError = None


def _is_rate_limit_or_quota_error(exc: BaseException) -> bool:
    """Return True if *exc* represents an embedding-provider rate-limit or quota error.

    Matches ANY ``openai.RateLimitError`` and any duck-typed
    ``status_code == 429``, so a transient too-many-requests rate limit and
    exhausted credits are deliberately ONE condition here. get_entity's
    degraded fallback is fine with that because it has no retry loop of its
    own: on a match it degrades immediately rather than retrying, for either
    cause. Callers that must tell the two apart ask
    ``provider_billing.py::classify_billing_exhaustion`` directly.

    The quota half is that classifier's verdict, so the rules for reading
    ``insufficient_quota`` (through a wrapper's ``__cause__``, structured
    fields over a message substring, task 2448) have one home.

    Never matches a bare BaseException (e.g. ``asyncio.CancelledError``,
    ``KeyboardInterrupt``, ``SystemExit``) — those are structured-concurrency
    shutdown signals, not application-level errors, and must always
    propagate unchanged.
    """
    if not isinstance(exc, Exception):
        return False
    if _OpenAIRateLimitError is not None and isinstance(exc, _OpenAIRateLimitError):
        return True
    if getattr(exc, 'status_code', None) == 429:
        return True
    return classify_billing_exhaustion(exc) is not None


def _graphiti_degraded_entity_result() -> dict:
    """Return get_entity's degraded-fallback superset dict.

    Centralizes the {'nodes': [], 'edges': [], 'degraded': True,
    'failed_stores': [...]} shape so get_entity's exact-match and
    fuzzy-fallback degrade sites (see get_entity) cannot drift apart.
    Deliberately NOT shared with search()'s degraded convention
    (memory_service.py's SearchResults / search() failed_stores
    construction): that path returns a SearchResults list-subclass, not a
    plain dict, and the two shapes are intentionally different types.
    """
    return {
        'nodes': [],
        'edges': [],
        'degraded': True,
        'failed_stores': [SourceStore.graphiti.value],
    }


def _degrade_or_reraise(exc: Exception, name: str) -> dict:
    """Classify *exc*: return get_entity's degraded superset dict, or re-raise.

    Shared by get_entity's exact-match and fuzzy-fallback ``except`` blocks
    (task 2448 review) so the classification guard, warning log, and
    degraded-dict return can't drift apart between the two call sites.
    Re-raises *exc* unchanged (same object, so callers still see the
    original type/traceback) when ``_is_rate_limit_or_quota_error(exc)`` is
    False.

    The warning log deliberately does not hardcode "429": the
    message-substring fallback branch of ``_is_rate_limit_or_quota_error``
    can match an error that carries no ``status_code`` attribute at all, so
    asserting 429 unconditionally would misdescribe that classification path
    (task 2448 review). It logs the exception's actual
    ``getattr(exc, 'status_code', None)`` instead.
    """
    if not _is_rate_limit_or_quota_error(exc):
        raise exc
    logger.warning(
        'get_entity degraded: rate-limit/quota error for %r (status_code=%s): %s',
        name,
        getattr(exc, 'status_code', None),
        exc,
    )
    return _graphiti_degraded_entity_result()


def _store_failure_diagnostics(
    store: SourceStore,
    exc: BaseException | None,
    *,
    query: str,
    project_id: str,
    reason: str,
) -> dict:
    """Build a structured failure-diagnostics dict for a degraded search() store.

    Called from search() for both root-cause variants a selected store can hit:
    ``reason='exception'`` when the store's search task raised (see search()'s
    per-task except block), and ``reason='timeout'`` when the store's task was
    still pending when the OUTER ``search_timeout_seconds`` asyncio.wait deadline
    elapsed and was cancelled (there, *exc* is None — there is no exception object,
    only the fact of the timeout).

    INNER vs OUTER TIMEOUT, and why ``reason`` is the only discriminator.  A
    BACKEND read timeout from either store (``Mem0Backend.search`` or
    ``GraphitiBackend.search`` exceeding ``backend_read_timeout_seconds``, tasks
    5265 / 5699) arrives at the ``'exception'`` branch, where it used to be
    swallowed into an empty response and never reach here at all.  Both
    variants carry ``error_type='TimeoutError'``, so they are told apart ONLY by
    ``reason``: inner backend read timeout → ``'exception'``; outer fan-out
    deadline → ``'timeout'``.  The inner one additionally carries a non-empty
    ``error`` naming the store, operation and budget, because both backends
    raise through ``backends/timeout_budget.py::await_within`` rather than
    letting ``asyncio.wait_for``'s empty-stringifying ``TimeoutError`` through.

    This is the diagnosability fix for task 2653: search()'s prior degraded-path
    WARNING carried only ``{'store': ..., 'error': str(e)}`` — no exception type, no
    query shape, no rate-limit/quota classification — which left a recurring
    degradation unattributable even though get_status/`/health` reported the store
    as connected (a query-execution failure, not a connectivity loss). Returns a
    plain dict (not raised, not logged) so callers can both log it and collect it
    into SearchResults.failure_diagnostics without doing either twice.

    Args:
        store: Which store failed.
        exc: The raised exception, or None for the outer-timeout variant (there,
            error_type/error describe the timeout itself rather than a real
            exception object).
        query: The search query text — only its length is recorded (``query_len``),
            never its content.  Diagnostics are logged and shipped off-box, so
            they stay content-free by design; this is deliberately NOT the
            write journal's rule, which since task 3212 records the query text
            (bounded by ``read_telemetry.SEARCH_TELEMETRY_MAX_QUERY_CHARS``)
            into a local SQLite file that nothing ships.
        project_id: The project scope the search ran under. Deliberately embedded
            in every per-store dict (even though one search() call shares a single
            project_id across all its diagnostics) so each entry is independently
            self-describing — a log shipper or downstream consumer reading one
            failure_diagnostics entry (e.g. off a WARNING's ``extra``) never needs
            to join back against the parent SearchResults or the enclosing
            search() call's scope to know which project it came from.
        reason: ``'exception'`` or ``'timeout'`` — which degrade variant produced
            this diagnostic.

    Returns:
        dict with keys: store, reason, error_type, error, rate_limit_or_quota,
        billing_exhausted (the exhausted ``BillingSource`` value, or None),
        query_len, project_id.
    """
    return {
        'store': store.value,
        'reason': reason,
        'error_type': type(exc).__name__ if exc is not None else 'TimeoutError',
        'error': (str(exc)[:500] if exc is not None else 'search_timeout'),
        'rate_limit_or_quota': _is_rate_limit_or_quota_error(exc) if exc is not None else False,
        'billing_exhausted': billing_source_of(exc),
        'query_len': len(query),
        # Intentionally repeated per-entry (not deduped onto SearchResults) so
        # each diagnostic stays self-contained for independent log consumption —
        # see the `project_id` Args note above.
        'project_id': project_id,
    }


class SearchResults(list):
    """list subclass returned by MemoryService.search carrying in-band degrade metadata.

    All ~11 internal list-consuming callers (context_assembler, targeted, flag_dedup,
    mem0_dedup, task_knowledge_sync) keep working unchanged — only tools.py reads the
    extra attributes (task 1812).

    Attributes:
        degraded: True when one or more selected stores raised or timed out.
        failed_stores: List of store name strings (SourceStore.value) that failed.
        failure_diagnostics: List of structured failure-diagnostic dicts (task 2653),
            one per failed store — see _store_failure_diagnostics. Empty when
            degraded is False.

    .. warning::
        The `degraded`, `failed_stores`, and `failure_diagnostics` metadata do
        **not** survive list-returning operations (slicing, sorted(), concatenation,
        list comprehensions).  Those operations return a plain ``list``, silently
        dropping the degrade metadata. Callers that need the metadata after a
        transform should read the attributes *before* the transform, or pass the
        SearchResults object directly without intermediate list operations.
    """

    def __init__(
        self,
        iterable=(),
        *,
        degraded: bool = False,
        failed_stores=None,
        failure_diagnostics=None,
    ):
        super().__init__(iterable)
        self.degraded = degraded
        self.failed_stores: list[str] = failed_stores if failed_stores is not None else []
        self.failure_diagnostics: list[dict] = (
            failure_diagnostics if failure_diagnostics is not None else []
        )


def _search_result_summary(results: SearchResults, project_id: str) -> dict[str, Any]:
    """The journaled ``result_summary`` of a causation-tagged ``MemoryService.search``.

    The second producer of the shape whose single home is
    ``read_telemetry.py::summarize_search_results`` (INV-5). It summarises the
    RAW results, unlike the MCP tool site's GROUPED payload: grouping is applied
    only at the MCP boundary, so below it the raw list is what the caller gets.
    A telemetry fault must never break a search, so a raising summariser falls
    back to the full envelope marked ``telemetry_error``, never a bare count.
    """
    try:
        return summarize_search_results(results, failed_stores=results.failed_stores)
    except Exception:
        logger.warning(
            'search telemetry FAILED for project=%s; journalling the '
            'telemetry_error envelope',
            project_id,
            exc_info=True,
        )
        return fallback_search_summary(len(results), failed_stores=results.failed_stores)


class DescendantScan(NamedTuple):
    """What a cascade WOULD destroy — and whether that answer is complete.

    ``truncated`` is not decoration: a read-only walk cannot page past
    ``MemoryService._CHILD_SCAN_LIMIT``, so the id list can genuinely be a
    subset. Carrying that as data forces a caller gating an irreversible
    multi-record delete to decide what to do about "I could not see all of
    them" instead of reading a partial set as complete.
    """

    ids: list[str]
    truncated: bool


def _elapsed_ms_since(started: float) -> float:
    """Milliseconds since a ``time.perf_counter()`` reading, to 3 decimals."""
    return round((time.perf_counter() - started) * 1000, 3)


class MemoryService:
    """Central orchestration — fused read/write across Graphiti + Mem0."""

    def __init__(
        self,
        config: FusedMemoryConfig,
        *,
        write_journal: WriteJournal,
        known_projects: Mapping[str, str],
        graphiti: GraphitiBackend | None = None,
        mem0: Mem0Backend | None = None,
        taskmaster: TaskBackendProtocol | None = None,
        recon_journal: ReconciliationJournal | None = None,
        recon_ledger: ReconLedgerStore | None = None,
        planned_registry: PlannedEpisodeRegistry | None = None,
        mem0_retry_policy: Mem0RetryPolicy = DEFAULT_MEM0_RETRY_POLICY,
        queue_clock: Callable[[], float] = time.time,
    ):
        """*queue_clock* schedules the durable queue, and the plan route, whose probe times become parked rows' horizons."""
        self.config = config
        self._mem0_retry_policy = mem0_retry_policy
        self._queue_clock = queue_clock
        self.graphiti = GraphitiBackend(config) if graphiti is None else graphiti
        self.mem0 = Mem0Backend(config) if mem0 is None else mem0
        self.classifier = WriteClassifier(config)
        self.router = ReadRouter(config)
        self._billing_alarm = BillingExhaustionAlarm(
            resolve_project_root=lambda: configured_primary_root(self.config.taskmaster) or None,
        )
        def queue_moment() -> datetime:
            return datetime.fromtimestamp(queue_clock(), UTC)

        self._plan_cap_alarm = PlanCapAlarm(
            resolve_project_root=lambda: configured_primary_root(self.config.taskmaster) or None,
            count_parked_or_in_flight=self._count_parked_or_in_flight_writes,
            clock=queue_moment,
        )
        self.plan_route = PlanRoute(
            config.plan_route, listener=DetachedPlanCapListener(self._plan_cap_alarm),
            clock=queue_moment,
        )
        qcfg = config.queue
        self.durable_queue = DurableWriteQueue(
            data_dir=qcfg.data_dir,
            execute_write=self._execute_durable_write,
            workers_per_group=qcfg.workers_per_group,
            semaphore_limit=qcfg.semaphore_limit,
            max_attempts=qcfg.max_attempts,
            retry_base_seconds=qcfg.retry_base_seconds,
            retry_max_delay_seconds=qcfg.retry_max_delay_seconds,
            write_timeout_seconds=qcfg.write_timeout_seconds,
            transient_max_attempts=qcfg.transient_max_attempts,
            transient_error_names=qcfg.transient_error_names,
            on_terminal=self._record_queue_terminal_outcome,
            on_dead_letter=self._report_queue_dead_letter,
            park_policy=BillingParkPolicy({
                BillingSource.API_KEY_CREDITS: ApiKeyCreditsParkGuard(self._billing_alarm),
                BillingSource.PLAN_CAP: PlanRouteParkGuard(self.plan_route),
            }),
            clock=self._queue_clock,
        )
        self.durable_queue.register_callback(
            QueueCallback.DUAL_WRITE_EPISODE, self._dual_write_callback
        )
        self.durable_queue.register_callback(
            QueueCallback.REFRESH_ENTITY_SUMMARIES, self._refresh_summaries_callback
        )
        self._event_buffer: EventBuffer | None = None
        self._write_journal = write_journal
        self.taskmaster = taskmaster
        self.planned_episode_registry = planned_registry
        # Public: recon's O4 handoff reads flags through it (task 6137).
        self.overreach_shadow: OverreachShadow | None = None
        self.recon_ledger = recon_ledger
        # Read-only runs-table source for get_cycle_summary_presence; the
        # harness owns every journal write.
        self.recon_journal = recon_journal
        # {project_id: project_root}, copied so a later mutation of the
        # caller's map cannot change resolution under an in-flight escalation.
        self._known_projects = dict(known_projects)
        self.identity = EpisodeIdentityReconciler(
            graphiti=self.graphiti,
            write_journal=write_journal,
            known_projects=self._known_projects,
            taskmaster=taskmaster,
        )
        # INV-4 storm escape for update_memory's silent-rewrite primitive (task
        # 3088). Both are constructed UNCONDITIONALLY — never obtained from
        # ReconciliationHarness (built behind `if config.reconciliation ...
        # enabled:` in server/main.py) or curator_escalator (built after this
        # service). An alarm bound to either would vanish in exactly the
        # degraded configuration where an unattended rewrite loop is least
        # likely to be noticed any other way.
        self._mem0_update_storm_counters = AgentProjectStormCounters()
        self._mem0_update_storm_escalator = Mem0UpdateStormEscalator(
            known_projects=self._known_projects,
        )
        logger.info(
            'MemoryService constructed: %s. Remedy if unintended: %s.',
            {
                'known_project_count': len(self._known_projects),
                'referent_narrowing': 'active' if self._known_projects else 'permissive',
                'task_backend': 'absent' if taskmaster is None else 'wired',
            },
            KNOWN_PROJECTS_REMEDY,
        )
        # INV-4 storm escape for the ensure_entity_node MCP tool (task 4932),
        # keyed per `(agent_id, project_id)` for the same attribution reason as
        # the update_memory registry above: one agent's mints in another
        # project cannot inflate the count filed into this project's queue.
        # No escalator OBJECT beside it: `middleware/entity_mint_storm_escalator`
        # is a module FUNCTION taking project_root explicitly, so there is no
        # queue cache to own.
        self._entity_mint_storm_counters = AgentProjectStormCounters()
        # Warn-ONCE latch for a corrupt/absent `entity_mint.storm_*` leaf. The
        # corrupt-leaf branch of `_record_entity_mint` is reached on EVERY mint
        # (unlike the `_known_projects` miss beside it, which only fires at a
        # breach), so an unconditional WARN would put one line per mint in the
        # log and drown the operator it exists to reach. Cleared whenever the
        # leaves read back valid, so a green-tier hot reload that fixes and
        # later re-breaks them earns a second line.
        self._entity_mint_storm_config_warned = False
        # INV-4 storm escape for WriteClassifier LLM fallbacks on the unlabelled
        # write path: services/classification_fallback_alarm.py.
        self._classification_fallback_alarm = ClassificationFallbackAlarm()
        # Test seam for the injectable-clock convention: a 3600s window has to
        # be exercised by advancing a fake clock, not by sleeping.
        self._mem0_update_storm_time_provider: Callable[[], float] = time.time
        # Same seam for the entity-mint burst alarm's own 3600s window.
        self._entity_mint_storm_time_provider: Callable[[], float] = time.time
        # Process-start baselines for uptime reporting
        self._started_at: datetime = datetime.now(UTC)
        self._start_monotonic: float = time.monotonic()
        # Mem0 metadata unknown-key storm detector (task 3195, leaf β).
        # Constructed ONCE so warn counts survive across writes but never leak
        # between processes; a per-write detector would reset its window every
        # time and could never reach the threshold, leaving the escape hatch
        # as dead code that still looked wired up. This is also why the two
        # storm-tuning config leaves are restart-only rather than
        # hot-reloadable — see MemoryMetadataConfig's docstring.
        self._metadata_storm_detector = UnknownKeyStormDetector(
            threshold=config.memory_metadata.unknown_key_storm_threshold,
            window_seconds=config.memory_metadata.unknown_key_storm_window_seconds,
        )

    def set_event_buffer(self, buffer: EventBuffer) -> None:
        """Wire the reconciliation event buffer: the one setter allowed, and only before start()."""
        if self.durable_queue.started:
            raise RuntimeError('event_buffer wired after start()')
        self._event_buffer = buffer

    @property
    def write_journal(self) -> WriteJournal:
        """The service's journal — a supported accessor for out-of-package readers.

        ``reconciliation/context_assembler.py`` journals its memory_hints
        executions (task 3212 item 3) and has no journal of its own: it receives
        only (memory_service, taskmaster, config, project_root), and adding a
        fifth constructor parameter would break six
        ``fake_assembler_factory(...)`` stubs in ``tests/test_harness.py``.
        This read-only property is the smallest honest alternative to reaching
        across the package boundary into ``_write_journal``.
        """
        return self._write_journal

    @property
    def mem0_update_storm_tracked_agents(self) -> frozenset[str]:
        """The ``agent_id`` labels holding an ``update_memory`` storm window in any project.

        ``agent_id`` is caller-supplied and unbounded, so evicting dormant
        agents is a real memory bound on a long-lived server and belongs in the
        interface, as ``UnknownKeyStormDetector.tracked_writers`` argues.
        """
        return self._mem0_update_storm_counters.tracked_agents

    @property
    def entity_mint_storm_tracked_agents(self) -> frozenset[str]:
        """The ``agent_id`` labels holding an ``ensure_entity_node`` storm window in any project.

        The same bound as :attr:`mem0_update_storm_tracked_agents`, for the
        entity-mint burst alarm.
        """
        return self._entity_mint_storm_counters.tracked_agents

    async def _emit_event(self, event: ReconciliationEvent) -> None:
        if self._event_buffer:
            await self._event_buffer.push(event)

    async def _count_parked_writes(self) -> int:
        return (await self.durable_queue.get_stats())['counts'].get('parked', 0)

    async def _count_parked_or_in_flight_writes(self) -> int:
        counts = (await self.durable_queue.get_stats())['counts']
        return counts.get('parked', 0) + counts.get('in_flight', 0)

    async def _global_parked_count(self, queue_stats: object, project_id: str | None) -> int:
        """The global parked count, read from *queue_stats* when they are unscoped."""
        if project_id is None and isinstance(queue_stats, dict) and 'counts' in queue_stats:
            return queue_stats['counts'].get('parked', 0)
        return await self._count_parked_writes()

    async def _plan_route_status(
        self, queue_stats: object, project_id: str | None,
    ) -> dict[str, Any]:
        """get_status's plan_route field. A queue that cannot be counted costs
        only ``parked_items`` (None), never the latch."""
        try:
            parked_items: int | None = await self._global_parked_count(queue_stats, project_id)
        except Exception:
            logger.warning(
                'get_status: could not count parked writes; plan_route reports parked_items=None',
                exc_info=True,
            )
            parked_items = None
        return self.plan_route.state().to_status(
            parked_items=parked_items, escalation_id=self._plan_cap_alarm.escalation_id(),
        )

    async def initialize(self) -> None:
        """Open the backends, the planned registry, the overreach shadow, the billing alarm's restored state and the queue store's schema; start nothing."""
        await self.graphiti.initialize(
            llm_client=build_llm_client(
                self.config,
                gated_http_client_for=functools.partial(
                    self.plan_route.http_client_for, site=PlanRouteSite.GRAPHITI,
                ),
            ),
        )

        # Co-located with the durable queue's data; an injected registry is kept.
        if self.planned_episode_registry is None:
            self.planned_episode_registry = PlannedEpisodeRegistry(
                data_dir=self.config.queue.data_dir,
            )
            await self.planned_episode_registry.initialize()

        try:
            self.overreach_shadow = await open_overreach_shadow(
                self.config, read_edges=self.graphiti.get_edges_by_uuids,
            )
        except Exception:
            logger.warning('overreach shadow failed to open; running without it', exc_info=True)

        await self._billing_alarm.restore()
        await self.durable_queue.initialize()

        logger.info('MemoryService initialized')

    async def initialize_for_reads(self) -> None:
        """Open only what search, count_memories_by_metadata and get_memories_by_metadata need.

        Runs no Graphiti startup maintenance, starts no durable write queue and
        opens the planned registry read-only, unless one is already wired, which
        it keeps as initialize() does. It does NOT make the service
        write-proof: mem0 writes would still reach Qdrant.
        """
        await self.graphiti.initialize(skip_maintenance=True)

        if self.planned_episode_registry is None:
            self.planned_episode_registry = await self._open_planned_registry_read_only()

        logger.info('MemoryService initialized for reads')

    async def start(self) -> None:
        """Start the durable queue's workers once wiring is done; a second call is a no-op."""
        if self.durable_queue.started:
            return
        await self.durable_queue.start()
        logger.info('MemoryService started')

    async def _open_planned_registry_read_only(self) -> PlannedEpisodeRegistry | None:
        data_dir = self.config.queue.data_dir
        try:
            return await PlannedEpisodeRegistry.open_read_only(data_dir)
        except FileNotFoundError:
            logger.warning(
                'no planned episode registry under %s; search will filter no '
                'planned-only Graphiti edges',
                data_dir,
            )
            return None

    async def _safe_close(self, label: str, resource: Any, timeout: float) -> None:
        """Close one resource, time-boxed and logging any failure without re-raising.

        Each close is bounded by ``timeout`` so a hung network-driver teardown
        can neither consume the whole shutdown budget nor starve the
        durable-flush closes that run after it. The bound applies
        UNIFORMLY to every resource, including the durable-flush SQLite closes
        (durable_queue/write_journal/event_buffer), not just the graphiti/mem0
        network drivers — see the cancel-branch comment below for why hard-bounding
        (and, on overrun, cancelling) even a durable close drops no committed data.
        Both the timeout and the generic-failure paths swallow the error so close()
        continues through every resource.
        """
        start = time.monotonic()
        try:
            close_task = asyncio.ensure_future(resource.close())
        except Exception:
            # resource.close() raised synchronously, or returned a
            # non-awaitable (e.g. a bare Mock in tests, or a driver whose
            # close() is a plain function). Match the pre-time-boxing
            # `await resource.close()` behaviour: log and swallow so close()
            # continues through every remaining resource.
            logger.exception('MemoryService.close: %s.close failed', label)
            return
        # asyncio.wait signals a budget overrun structurally (via `pending`),
        # never by raising — so a TimeoutError the resource's own close() raises
        # stays a generic failure (ERROR) instead of being misread as an overrun.
        _, pending = await asyncio.wait({close_task}, timeout=timeout)
        if pending:
            # Budget expired: the close is still running. Cancel it and move on
            # so a hung backend can't starve the durable-flush closes that follow.
            # Cancelling is data-safe for EVERY resource this bounds, not only the
            # network drivers:
            #  * graphiti/mem0 closes only tear down sockets; their writes are
            #    already durable via durable_queue / synchronous commits, and the
            #    OS reclaims the sockets on process exit.
            #  * durable_queue/write_journal/event_buffer are aiosqlite (WAL mode,
            #    full-durability pragmas): every row commits synchronously during
            #    normal operation, so it is durable in the WAL BEFORE close() runs.
            #    Their close() only drains already-persisted in-flight work and runs
            #    a best-effort wal_checkpoint(TRUNCATE) + connection close — pure
            #    housekeeping. Cancelling abandons that compaction, never a committed
            #    row (SQLite replays the WAL on next open); and aiosqlite's
            #    per-connection worker thread finishes any in-flight statement rather
            #    than tearing it mid-write.
            # The WARNING names the label + budget so the restart journal identifies
            # the culprit.
            close_task.cancel()
            with contextlib.suppress(BaseException):
                await close_task
            logger.warning(
                'MemoryService.close: %s.close exceeded %.1fs budget '
                '(elapsed %.2fs) — cancelled to avoid starving later closes',
                label,
                timeout,
                time.monotonic() - start,
            )
            return
        try:
            close_task.result()
        except Exception:
            logger.exception('MemoryService.close: %s.close failed', label)
        else:
            logger.debug(
                'MemoryService.close: %s.close completed in %.2fs',
                label,
                time.monotonic() - start,
            )

    def _bounded_closes(self) -> tuple[tuple[str, Any, float], ...]:
        """Each sub-close close() runs, in order, with its time budget."""
        return (
            ('durable_queue', self.durable_queue, _SUBCLOSE_TIMEOUT),
            ('overreach_shadow', self.overreach_shadow, _SHADOW_CLOSE_TIMEOUT),
            ('graphiti', self.graphiti, _SUBCLOSE_TIMEOUT),
            ('mem0', self.mem0, _SUBCLOSE_TIMEOUT),
            ('write_journal', self._write_journal, _SUBCLOSE_TIMEOUT),
            ('event_buffer', self._event_buffer, _SUBCLOSE_TIMEOUT),
            ('planned_episode_registry', self.planned_episode_registry, _SUBCLOSE_TIMEOUT),
            ('classifier', self.classifier, _POOL_RELEASE_TIMEOUT),
            ('router', self.router, _POOL_RELEASE_TIMEOUT),
        )

    def close_budget_secs(self) -> float:
        """Worst-case seconds close() can take: every sub-close's budget, summed."""
        return sum(timeout for _, _, timeout in self._bounded_closes())

    async def close(self) -> None:
        for label, resource, timeout in self._bounded_closes():
            if resource is not None:
                await self._safe_close(label, resource, timeout)

    # ------------------------------------------------------------------
    # Journal helper
    # ------------------------------------------------------------------

    @property
    def _journaled_op(self):
        """:func:`journaled_op` on this service's journal.

        Unannotated on purpose: pyright infers the partial's remaining
        signature, so every call site's keywords stay checked.
        """
        return functools.partial(journaled_op, self._write_journal)

    def _bounded_identity_lock(self, group_id: str):
        """``identity_lock`` with the MCP/reconciliation bound, read live per call."""
        return self.graphiti.identity_lock(
            group_id, timeout=self.config.identity_lock.acquire_timeout_seconds,
        )

    async def _journaled_backend_call(
        self,
        write_op_id: str | None,
        causation_id: str | None,
        backend: str,
        operation: str,
        payload: dict[str, Any],
        coro: Any,
        *,
        token_probe: Callable[[], contextlib.AbstractAsyncContextManager[TokenMeasurement]]
        | None = None,
        on_landed: Callable[[], None] | None = None,
    ) -> Any:
        """Execute a backend call and log to write journal.

        Every backend inherits ``duration_ms`` (the awaited call's wall time,
        on success and failure alike) from this choke point, with no
        per-call-site opt-in. A ``token_probe`` window wraps only the awaited
        call, and the LLM tokens it measured are journaled with the row. A
        probe that fails to open is journaled as this call's failure, and
        ``coro`` is closed unawaited. Only a failed or cancelled BACKEND call
        is journaled as a failure: an interrupted success-row write journals
        nothing rather than a false failure. ``on_landed`` lets a queue
        executor declare the moment its write landed: it runs once the call
        returns, before its success row is journaled.
        """
        measurement = TokenMeasurement()
        started = time.perf_counter()
        try:
            async with (
                token_probe() if token_probe is not None else contextlib.nullcontext(measurement)
            ) as measurement:
                result = await coro
        except (Exception, asyncio.CancelledError) as e:
            if asyncio.iscoroutine(coro):
                coro.close()
            await self._write_journal.log_backend_op(
                write_op_id=write_op_id,
                causation_id=causation_id,
                backend=backend,
                operation=operation,
                payload=payload,
                success=False,
                error=f'{type(e).__name__}: {e}',
                duration_ms=_elapsed_ms_since(started),
                llm_tokens=measurement.usage,
                llm_tokens_by_model=measurement.by_model,
            )
            raise
        duration_ms = _elapsed_ms_since(started)
        if on_landed is not None:
            on_landed()
        await self._write_journal.log_backend_op(
            write_op_id=write_op_id,
            causation_id=causation_id,
            backend=backend,
            operation=operation,
            payload=payload,
            result_summary=str(result)[:500] if result else None,
            success=True,
            duration_ms=duration_ms,
            llm_tokens=measurement.usage,
            llm_tokens_by_model=measurement.by_model,
        )
        return result

    async def _record_queue_terminal_outcome(
        self,
        write_op_id: str,
        terminal_status: str,
        error: str | None = None,
    ) -> None:
        """Write a durable-queue terminal outcome back onto its write_op row.

        Passed to ``DurableWriteQueue(on_terminal=...)`` in ``__init__``.
        Because it lives at the queue seam, every enqueue site inherits the
        write-back: ``add_episode``, ``add_memory``'s Graphiti leg, and the
        retained ``mem0_add`` dispatcher alike.
        """
        await self._write_journal.record_terminal_outcome(
            write_op_id=write_op_id,
            terminal_status=terminal_status,
            terminal_error=error,
        )

    def _project_id_from_queue_group_id(self, group_id: str) -> str:
        """Resolve a durable-queue ``group_id`` to the project it belongs to.

        The ORDER is the whole content of this method:

        1. An EXACT match against ``self._known_projects`` wins. A project
           literally named ``mem0_thing`` has a Graphiti group_id of
           ``mem0_thing``, which is indistinguishable by shape from the Mem0
           group of a project named ``thing``; the injected registry is the
           only evidence that settles it, so it outranks the prefix strip.
        2. Otherwise a ``mem0_`` prefix strips — the shape
           ``_dual_write_callback`` writes — WHETHER OR NOT the remainder is
           itself in the registry. The map may be empty or stale, and a prefix
           this codebase itself writes is better evidence than none, so there
           is deliberately no membership test on the stripped remainder.
        3. Otherwise the group_id is returned UNCHANGED, so the caller reaches
           its unresolvable-root WARNING rather than filing into a project it
           guessed.

        A pure function of injected data: no I/O, and deliberately no fallback
        to ``config.taskmaster.project_root``, which defaults to ``'.'`` — a
        fallback would file into the server's cwd where no operator watches,
        and report success while doing it.
        """
        if group_id in self._known_projects:
            return group_id
        if group_id.startswith(_MEM0_GROUP_PREFIX):
            return group_id[len(_MEM0_GROUP_PREFIX):]
        return group_id

    async def _report_queue_dead_letter(self, event: DeadLetterEvent) -> None:
        """Escalate a permanently-abandoned durable write to the operator queue.

        Passed to ``DurableWriteQueue(on_dead_letter=...)`` in ``__init__``.
        Because it lives at the queue seam, every enqueue site inherits the
        alarm — ``add_episode``, ``add_memory``'s Graphiti leg, and each derived
        ``mem0_classify_and_add`` alike — including ``replay_from_store`` and
        legacy rows enqueued without a ``_write_op_id``, which the
        terminal-outcome hook beside this one correctly skips.

        PROJECT ROOT resolution has NO FALLBACK, exactly as in
        ``_record_entity_mint``. Falling back to
        ``config.taskmaster.project_root`` is forbidden: it defaults to ``'.'``,
        so the fallback would file into the server's cwd, where no operator
        watches, and report success while doing it — a silent misfile is
        strictly worse than a logged refusal, because it also destroys the
        evidence that the alarm ever fired.
        """
        project_id = self._project_id_from_queue_group_id(event.group_id)
        project_root = self._known_projects.get(project_id)
        if not project_root:
            logger.warning(
                'durable write dead-letter for operation=%r in project_id=%r '
                '(group_id=%r, queue_item_id=%s, attempts=%s) could NOT be '
                'escalated: the project is absent from `_known_projects`, so '
                'no project queue can be resolved. %s to restore this alarm. '
                'error=%r',
                event.operation, project_id, event.group_id, event.item_id,
                event.attempts, KNOWN_PROJECTS_REMEDY, event.error,
            )
            return

        value = event.value
        content_preview = value.written_text if value is not None else event.raw_payload
        # The id the caller was HANDED and is holding: add_episode's correlation
        # id, never an episode uuid (esc-3583-5).
        caller_reference = value.correlation_id if isinstance(value, QueuedEpisodeWrite) else None

        try:
            # to_thread is LOAD-BEARING, not stylistic: EscalationQueue.submit
            # is a synchronous fsync-flushed filesystem write and this hook runs
            # on the event loop inside the durable queue's worker, so calling it
            # directly would stall the pool that is draining every other group.
            # Same call-site discipline as _record_entity_mint.
            await asyncio.to_thread(
                dead_letter_escalator.emit_dead_letter_escalation,
                project_root,
                project_id=project_id,
                operation=event.operation,
                group_id=event.group_id,
                item_id=event.item_id,
                attempts=event.attempts,
                error=event.error,
                error_class=event.failure.error_class,
                post_execute=event.post_execute,
                content_preview=content_preview,
                write_op_id=event.write_op_id,
                caller_reference=caller_reference,
            )
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            # The escalator is itself never-raise; this is the belt to its
            # braces. The item is already committed dead, and the queue worker
            # must keep draining whatever happens here.
            logger.exception(
                'durable write dead-letter escalation failed for operation=%r '
                'in project_id=%r (queue_item_id=%s)',
                event.operation, project_id, event.item_id,
            )

    @staticmethod
    def _mem0_payload_digest(
        content: str,
        project_id: str | None,
        agent_id: str | None,
        session_id: str | None,
        category: str | None,
        metadata: dict | None,
    ) -> str | None:
        """sha256 over the canonical mem0 write payload — audit/idempotency key.

        Used to stamp the write-ahead ``mem0_intent`` (task 2710) so a
        dead-lettered intent carries a stable fingerprint of exactly what
        would have been written, for audit and manual replay.

        Never raises, like ``WriteJournal.log_mem0_intent``: on failure it logs
        at ERROR and returns None.
        """
        try:
            canonical = json.dumps(
                {
                    'content': content,
                    'project_id': project_id,
                    'agent_id': agent_id,
                    'session_id': session_id,
                    'category': category,
                    'metadata': metadata or {},
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            return hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        except Exception as e:
            logger.error(
                'mem0 payload digest could not be computed (%s: %s); the '
                'mem0_intent is journaled without a digest',
                type(e).__name__,
                e,
            )
            return None

    # ------------------------------------------------------------------
    # Durable queue: execute write dispatcher
    # ------------------------------------------------------------------

    async def _execute_durable_write(self, value: QueuedWrite) -> Any:
        """Route a decoded queued write to its backend executor."""
        match value:
            case QueuedEpisodeWrite() | QueuedGraphitiMemoryWrite():
                return await self._execute_graphiti_write(value)
            case QueuedMem0Fact():
                return await self._execute_mem0_classify_and_add(value)
            case QueuedMem0Add():
                return await self._execute_mem0_write(value)
            case _:
                assert_never(value)

    def _submit_overreach_shadow(
        self, result: Any, *, group_id: str, content: str, category: MemoryCategory | None,
    ) -> None:
        """Hand a landed class write to the overreach shadow; a failure never fails the write."""
        if self.overreach_shadow is None or not overreach_guard.is_guarded_category(category):
            return
        try:
            job = shadow_job_from_write(
                result, group_id=group_id, content=content, category=category,
            )
            if job is not None:
                self.overreach_shadow.submit(job)
        except Exception:
            logger.warning('overreach shadow: submit failed for group_id=%r',
                           group_id, exc_info=True)

    async def _execute_graphiti_write(
        self, value: QueuedEpisodeWrite | QueuedGraphitiMemoryWrite
    ) -> Any:
        """Dispatch a queued write to the Graphiti backend.

        EPISODE-UUID CONTRACT (task 3561).  ``graphiti_core.Graphiti.add_episode``
        treats its ``uuid=`` argument as a LOAD instruction, not a
        create-with-this-id instruction (verified against the installed
        0.28.2)::

            episode = (await EpisodicNode.get_by_uuid(self.driver, uuid)
                       if uuid is not None
                       else EpisodicNode(...))

        So a *freshly minted* uuid is unconditionally ``NodeNotFoundError``,
        and only ``uuid=None`` reaches the CREATE branch.  Three consequences
        are load-bearing here, and each has a guard below:

        * The add_episode branch passes ``uuid=None`` unconditionally and is
          deliberately not parameterised — there is no value other than None a
          caller could legitimately supply at this seam.
        * A legacy ``'uuid'`` key is ignored and warned about when the row is
          decoded (``queued_writes``), so no value carries one. The durable
          queue outlives the deploy that stopped writing that key; without
          that, the defect would survive its own fix for as long as the
          backlog does.
        * Planning-episode registration keys on ``result.episode.uuid`` — the
          uuid graphiti_core actually minted, and the ONLY place it is
          observable.  Registering anything else is silently vacuous:
          ``_search_graphiti`` matches registered uuids against edge episode
          PROVENANCE, so a uuid naming no graph node makes the planned-episode
          filter permanently inert while ``is_planned()`` still answers True.

        ANTI-REGRESSION.  ``GraphitiBackend.add_episode`` still accepts a
        ``uuid=`` parameter, and task 3561 deliberately did not remove it —
        that layer is a faithful pass-through to graphiti_core, and the
        parameter is meaningful for its documented purpose (naming an episode
        that ALREADY exists).  It is not a create-time id, and no caller may
        pass it a freshly minted one.  This function is the only production
        caller; keep it that way, or re-derive this contract at the new one.
        """
        try:
            episode_type = EpisodeType[value.source]
        except KeyError:
            episode_type = EpisodeType.text
        envelope = value.envelope
        group_id = envelope.group_id
        match value:
            case QueuedEpisodeWrite():
                temporal_context = value.temporal_context
                reference_time = value.reference_time
                correlation_id = value.correlation_id
                memory_category = None
            case QueuedGraphitiMemoryWrite():
                temporal_context = None
                reference_time = None
                correlation_id = None
                # task 6137: the overreach shadow's class key.
                memory_category = overreach_guard.category_of(value.memory_category)
        # task 3670: the referent set resolved at the write boundary. `refs`
        # and `ambiguous` reach the identity reconciler's verification pass
        # below, INSIDE the identity-lock critical section, so no
        # wrongly-attached state is ever externally visible between the write
        # and its verification. The backend sees only
        # `entity_types_for(referents.refs)` (task 4876).
        referents = value.referents
        # INV-4 escape: EVERY Graphiti write attempt is counted before
        # add_episode, so the absent and degraded paths, and a write that
        # fails, are counted rather than silently falling through.
        self.identity.record_referent_source(referents.source)

        # Write-time identity gate (task 2202 / W6-β): add_episode and the
        # folded post-write reconcile run as ONE critical section under α's
        # (task 2198) per-group_id identity lock, so entity identity is a
        # write-time guarantee rather than a best-effort post-hoc race. This
        # is what obsoletes the recurring "duplicate Graphiti node -> manual
        # FalkorDB merge" operator runbook (tasks 2073/2081/2110/2118, the
        # /unblock Graphiti-dedup protocol). `_execute_durable_write` routes
        # both Graphiti value types here, so ALL Graphiti writes for a given
        # group_id fully serialize, not just add_episode (intended per B1;
        # distinct group_ids/projects still proceed concurrently).
        # Graphiti-only critical section — _execute_mem0_write never acquires
        # this lock (B3). This is the ONE unbounded holder (D8).
        async with self.graphiti.identity_lock(group_id, timeout=None):
            result = await self._journaled_backend_call(
                write_op_id=envelope.write_op_id,
                causation_id=envelope.causation_id,
                backend='graphiti',
                operation='add_episode',
                # referent_source/referent_count (task 3670) are the DURABLE
                # half of the telemetry split, and come from the ONE decode
                # above — never re-derived, so the durable channel and the
                # in-process counter cannot disagree. The counter is the
                # unconditional INV-4 escape (it exists even when
                # `_write_journal` is None); this row is what gives leaf iota
                # per-project, time-windowed data, through a journal row that
                # already exists — no new schema, no new table, no new write.
                payload={
                    'content': value.content[:200],
                    'group_id': group_id,
                    'referent_source': referents.source,
                    'referent_count': len(referents.refs),
                },
                coro=self.graphiti.add_episode(
                    name=value.name,
                    content=value.content,
                    source=episode_type,
                    group_id=group_id,
                    source_description=value.source_description,
                    # UNCONDITIONALLY None, and deliberately NOT parameterised
                    # (task 3561). None is the only value graphiti_core's CREATE
                    # branch accepts: any other value selects the LOAD branch
                    # (EpisodicNode.get_by_uuid), which for a not-yet-existing
                    # episode is NodeNotFoundError.
                    uuid=None,
                    temporal_context=temporal_context,
                    reference_time=reference_time,
                    unverified_claim=value.unverified_claim,
                    extraction_category=memory_category,
                    entity_types=entity_types_for(referents.refs),
                ),
                # The only LLM-bearing graphiti path. Deletes and edge updates
                # spend no LLM, so they stay unprobed rather than journaling a
                # zero that reads like a measurement.
                token_probe=self.graphiti.token_probe,
                on_landed=release_attempt_budget,
            )
            reconcile_stats = await self.identity.run(
                result, group_id=group_id, referents=referents.refs,
                # THREE things zeta needs beyond the decoded set.
                # `ambiguous` is the producer's own ambiguity set, threaded off
                # the wire since task 5262, which is what lets zeta tell an
                # AMBIGUOUS endpoint from a genuine conflation without
                # re-deriving it. `None` means the row predates that key.
                # `content` is now only the LEGACY fallback's input, for exactly
                # that case -- still the FULL content, not the 200-char journal
                # excerpt above, since a truncated body would silently lose the
                # second half of an ambiguity pair.
                # `referent_source` is so an ambient `metadata['task_id']`
                # declaration is never mistaken for evidence about which node an
                # edge belongs on.
                ambiguous=referents.ambiguous,
                content=value.content,
                referent_source=referents.source,
            )
            logger.debug(
                'Reconciled episode identity for group_id=%r: %r',
                group_id, reconcile_stats,
            )

        # After the lock: the judge needs no identity lock, and an LLM round trip
        # inside it would serialize every decision write for the group
        # (design.md §6 'Lock placement').
        self._submit_overreach_shadow(
            result, group_id=group_id, content=value.content, category=memory_category,
        )

        # Register planning episodes so they can be filtered from search results.
        #
        # Keys on the uuid graphiti_core actually MINTED (result.episode.uuid)
        # (task 3561): no value carries an episode uuid, and the search filter
        # at _search_graphiti matches these uuids against edge episode
        # provenance, so any other key could never match anything.
        #
        # Read through EpisodeWriteResult.from_graphiti because a None or
        # malformed result must not crash this path — see
        # test_execute_graphiti_write_none_result_no_crash.
        # The ONLY record tying the id returned at enqueue time to the node the
        # write actually created (task 3561). AddEpisodeResponse.episode_id is
        # a correlation id minted before the node exists, so without this line
        # the mapping is unrecoverable — nothing else in the system records it.
        # Tasks 3583/3584 key off this.
        real_uuid = EpisodeWriteResult.from_graphiti(result).episode_uuid
        # Episodes only: a memory write carries no correlation_id, so logging
        # it here would mislabel it in the one stream 3583/3584 mine.
        if isinstance(value, QueuedEpisodeWrite):
            logger.info(
                '%s write executed: correlation_id=%r -> episode_uuid=%r '
                '(group_id=%r, causation_id=%r)',
                value.operation.value, correlation_id, real_uuid,
                group_id, envelope.causation_id,
            )

        # INVARIANT (task 3561): every path below is either a register or a
        # loud warning — never an implicit fallthrough. A planning episode is
        # only ever OBSERVABLE via search results, so a missed registration
        # does not surface as an error; it surfaces, much later, as
        # aspirational PRD content leaking into default factual search. By
        # then nothing points back to the write that missed. That is why the
        # `if/elif`-with-no-else this replaced was a defect in its own right,
        # and why the miss must be diagnosable from logs alone.
        if temporal_context == 'planning' and self.planned_episode_registry is not None:
            episode_uuid = real_uuid
            if episode_uuid and group_id:
                await self.planned_episode_registry.register(episode_uuid, group_id)
            else:
                missing = ' and '.join(
                    part for part, absent in (
                        ('result.episode.uuid', not episode_uuid),
                        ('group_id', not group_id),
                    ) if absent
                )
                logger.warning(
                    'Skipping planned episode registration (%s missing): this '
                    'planning episode will NOT be filtered out of default search '
                    'results. correlation_id=%r group_id=%r causation_id=%r '
                    'episode_uuid=%r',
                    missing, correlation_id, group_id, envelope.causation_id,
                    episode_uuid,
                )

        return result

    async def _execute_mem0_write(self, value: QueuedMem0Add) -> Any:
        """Execute a queued Mem0 add operation."""
        envelope = value.envelope
        causation_id = envelope.causation_id
        scope = Scope(
            project_id=envelope.project_id,
            agent_id=envelope.agent_id,
            session_id=envelope.session_id,
        )
        metadata = dict(value.metadata)

        async with self._journaled_op(
            'add_memory',
            {'content': value.content[:200], 'category': metadata.get('category', '')},
            source='durable_queue', project_id=envelope.project_id,
            agent_id=envelope.agent_id, session_id=envelope.session_id,
            causation_id=causation_id, write_op_id=envelope.write_op_id,
        ) as op:
            result = await self._journaled_backend_call(
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                backend='mem0',
                operation='add',
                payload={'content': value.content[:200]},
                coro=self.mem0.add(
                    content=value.content, scope=scope, metadata=metadata
                ),
                on_landed=release_attempt_budget,
            )
            op.result_summary = str(result)[:500] if result else None
        return result

    async def _record_classification_fallback(
        self, fallback: ClassificationFallback | None, project_id: str
    ) -> None:
        await self._classification_fallback_alarm.record(
            fallback,
            project_id=project_id,
            project_root=self._known_projects.get(project_id),
        )

    async def _execute_mem0_classify_and_add(self, value: QueuedMem0Fact) -> Any:
        """Classify a fact extracted from an episode and write to Mem0 if appropriate."""
        fact_text = value.fact_text
        causation_id = value.envelope.causation_id
        temporal_context = value.temporal_context
        unverified_claim = value.unverified_claim
        scope = Scope(
            project_id=value.envelope.project_id,
            agent_id=value.envelope.agent_id,
            session_id=value.envelope.session_id,
        )

        classification = await self.classifier.classify(fact_text)
        if classification.primary not in MEM0_PRIMARY and classification.secondary is None:
            return None  # Not Mem0-bound

        metadata = {
            'category': classification.primary.value,
            CATEGORY_SOURCE_METADATA_KEY: CategorySource.auto.value,
            'source': 'episode_extraction',
            'confidence': classification.confidence,
        }
        if classification.secondary:
            metadata['secondary_category'] = classification.secondary.value
        if temporal_context == 'planning':
            metadata['planned'] = True
        # Omitted entirely when untagged (task 3142) rather than set False, so
        # no existing record shape changes and a metadata filter for the key
        # matches only genuinely flagged facts.
        if unverified_claim:
            metadata['unverified_claim'] = True

        async with self._journaled_op(
            'add_memory',
            {
                'content': fact_text[:200],
                'category': classification.primary.value,
                **journal_params(classification.fallback),
            },
            source='dual_write', provenance='derived', project_id=scope.project_id,
            agent_id=scope.agent_id, session_id=scope.session_id,
            causation_id=causation_id, write_op_id=value.envelope.write_op_id,
        ) as op:
            result = await self._journaled_backend_call(
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                backend='mem0',
                operation='add',
                payload={'content': fact_text[:200]},
                coro=self.mem0.add(content=fact_text, scope=scope, metadata=metadata),
                on_landed=release_attempt_budget,
            )
            # Only once the write has landed: a failed write is retried through this
            # whole executor, and a retry must not count the same fact again.
            await self._record_classification_fallback(classification.fallback, scope.project_id)
            op.result_summary = str(result)[:500] if result else None

        logger.debug(f'Durable dual-wrote fact to Mem0: {fact_text[:80]}')
        return result

    async def _refresh_entity_summaries_from_result(
        self, result: Any, group_id: str
    ) -> None:
        """Best-effort post-ingestion summary refresh for edge endpoints in *result*.

        Graphiti's ``add_episode`` LLM extraction pipeline invalidates/supersedes/
        dedups edges internally as a side effect of ingestion, without any
        fused-memory code observing which edges changed. This helper closes that
        gap: it reads the edges returned by the ingestion call (through
        ``EpisodeWriteResult.from_graphiti``), collects the deduplicated set
        of non-empty source/target node uuids, and calls
        ``refresh_entity_summary`` for each — so the entity nodes touched by
        this write get a freshly rebuilt summary.

        Args:
            result: The value returned by ``add_episode`` (or equivalent),
                    typically carrying an ``edges`` (or ``entity_edges``)
                    attribute. ``None`` and empty/missing edges are a no-op.
            group_id: Graphiti graph id to refresh within.
        """
        edges = EpisodeWriteResult.from_graphiti(result).edges
        if not edges:
            return

        uuids: dict[str, None] = {}  # ordered dedup set
        for edge in edges:
            src_uuid = getattr(edge, 'source_node_uuid', '') or ''
            tgt_uuid = getattr(edge, 'target_node_uuid', '') or ''
            if src_uuid:
                uuids[src_uuid] = None
            if tgt_uuid:
                uuids[tgt_uuid] = None

        for node_uuid in uuids:
            try:
                await self.graphiti.refresh_entity_summary(node_uuid, group_id=group_id)
            except Exception as exc:
                logger.warning(
                    'post-ingest refresh_entity_summary failed for uuid=%s group=%s: %s',
                    node_uuid, group_id, exc,
                )

    async def _dual_write_callback(self, value: QueuedWrite, result: Any) -> None:
        """Post-process callback: extract facts and enqueue each for durable Mem0
        write, then trigger a best-effort post-ingestion entity-summary refresh.

        Instead of writing directly to Mem0 (fire-and-forget), we batch-enqueue
        each extracted fact as a ``mem0_classify_and_add`` queue item so it gets
        independent retry / dead-letter handling. After the Mem0 enqueue, we also
        refresh the summary of every entity node touched by an edge endpoint in
        this result — closing the ingestion-time staleness gap where graphiti_core
        invalidates/supersedes/dedups edges internally without any fused-memory
        code observing which nodes changed.
        """
        if not isinstance(value, QueuedEpisodeWrite):
            raise TypeError(
                f'the dual-write callback takes a QueuedEpisodeWrite, got {type(value).__name__}'
            )
        if result is None:
            return

        edges = EpisodeWriteResult.from_graphiti(result).edges

        envelope = value.envelope
        if edges:
            fact_envelope = WriteEnvelope(
                project_id=envelope.project_id,
                group_id=f'{_MEM0_GROUP_PREFIX}{envelope.project_id}',
                agent_id=envelope.agent_id,
                session_id=envelope.session_id,
                causation_id=envelope.causation_id,
            )
            # task 3142: each derived fact is its own queue row, so the
            # episode's unverified_claim tag is copied onto every one — those
            # facts ARE the artefacts the incident produced.
            batch = [
                (
                    QueuedMem0Fact.extracted(
                        fact_envelope,
                        fact_text=getattr(edge, 'fact', None) or str(edge),
                        temporal_context=value.temporal_context,
                        unverified_claim=value.unverified_claim,
                    ),
                    None,
                )
                for edge in edges
            ]

            await self.durable_queue.enqueue_batch(batch)

        await self._refresh_entity_summaries_from_result(result, group_id=envelope.group_id)

    async def _refresh_summaries_callback(self, value: QueuedWrite, result: Any) -> None:
        """Refresh-only post-ingestion callback: no Mem0 enqueue.

        Used by ingestion paths that already handle Mem0 elsewhere —
        ``add_memory`` writes Mem0 directly and ``replay_from_store`` only
        re-ingests into Graphiti — so, unlike ``_dual_write_callback``, this
        callback must not also batch-enqueue a ``mem0_classify_and_add`` for
        each edge (that would double-write Mem0). It only triggers the
        best-effort post-ingestion entity-summary refresh.
        """
        await self._refresh_entity_summaries_from_result(result, group_id=value.envelope.group_id)

    # ------------------------------------------------------------------
    # Write: add_episode
    # ------------------------------------------------------------------

    async def add_episode(
        self,
        content: str,
        source: str = 'text',
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        reference_time: datetime | None = None,
        source_description: str = '',
        causation_id: str | None = None,
        temporal_context: str | None = None,
        unverified_claim: bool = False,
        _source: str = 'mcp_tool',
        declared_referents: list[dict] | None = None,
    ) -> AddEpisodeResponse:
        """Full ingestion pipeline — durably enqueue episode, return immediately.

        ``unverified_claim`` (task 3142) marks an episode carrying a completion
        claim that could not be confirmed against its live authority. It is a
        LABEL, never a rejection: the episode is ingested either way, and the
        flag follows the same payload -> backend path as ``temporal_context``
        so both the Graphiti episodic node and every derived Mem0 fact carry
        it.

        THE ENQUEUE PAYLOAD MUST NEVER CARRY A ``'uuid'`` KEY (task 3561).
        ``_execute_graphiti_write`` forwards the payload to graphiti_core,
        where ``uuid=`` means "LOAD this existing episode" — so a uuid minted
        here, before any node exists, is unconditionally ``NodeNotFoundError``.
        That is precisely what commit 64cb2538fe ("fix: include uuid in
        add_episode enqueue payload") introduced: from it until task 3561
        every add_episode write failed this way (304 attempts, 0 successes,
        0 of 28 historical episode_ids resolving to a real node).  The
        correlation id below therefore rides a ``'correlation_id'`` key, which
        no code path can mistake for a load instruction.

        ``AddEpisodeResponse.episode_id`` is consequently a CORRELATION id,
        ``corr_``-prefixed, not an episode uuid: it is returned synchronously
        at enqueue time, and the real uuid does not exist until the queued
        write runs.  The two are tied together by an INFO log in
        ``_execute_graphiti_write``, which is the only record of the mapping.

        ``declared_referents`` (task 3669, PRD leaf delta) is the caller's
        EXPLICIT statement of which referents this episode is about — the
        strongest source in gamma's precedence chain. It arrives from the
        ``entities`` parameter on the ``add_episode`` MCP tool, verbatim and
        unparsed.

        TRI-STATE, and all three states are distinct on the wire:
        ``None`` = never considered (falls through to the derived scan);
        ``[]`` = considered and none apply, HONOURED as a declaration and
        stamped ``source='declared'`` with an empty set; ``[...]`` = declared.
        The ``[]``/``None`` distinction is the "the agent considered referents
        and none applied" versus "the agent never looked" signal leaf iota
        counts, so nothing on this path may collapse one onto the other.

        The chain is SHORTER here than at ``add_memory``, and by construction:
        this method takes no ``metadata`` parameter at all, so the ladder is
        ``declared > derived > none`` with the metadata rung absent rather than
        merely unused. See the ``resolve_referents`` call below.

        Deliberately UNVALIDATED here, exactly as at ``add_memory``: gamma's
        ``_declared_referents`` owns the TOTAL ``InputValidationError``
        contract, and a direct service caller that passes a malformed list gets
        that raise — which is correct. A CONFLICTING declaration is likewise
        legal at this layer: this is mechanism, and
        ``server/entities_gate.py`` is the policy that refuses it at the tool
        boundary.
        """
        scope = Scope(project_id=project_id, agent_id=agent_id, session_id=session_id)
        # task 3561: this id is minted HERE, at enqueue time, before the queued
        # write executes and therefore before any Graphiti node exists. It is a
        # CORRELATION id for the queued write, never an episode uuid. The
        # 'corr_' prefix is a legibility aid, not a validated guard: nothing
        # rejects a 'corr_' id, but a caller who copies this value into e.g.
        # delete_episode sees it verbatim in the resulting NodeNotFoundError
        # (remove_episode loads by uuid first, so an unresolvable id — prefixed
        # or bare — always failed loudly) and can tell at a glance WHY it
        # failed. The bare uuid4 this used to return failed just as loudly
        # while looking exactly like a real node uuid. The real uuid is minted
        # by graphiti_core and read back off result.episode.uuid in
        # _execute_graphiti_write, which logs the two together so the mapping
        # is recoverable.
        correlation_uuid = str(uuid_mod.uuid4())
        episode_id = f'corr_{correlation_uuid}'

        # Parse source type name for storage
        try:
            source_name = EpisodeType[source.lower()].name
        except (KeyError, AttributeError):
            source_name = 'text'

        # Resolve WHICH referents this episode is about (task 3670, PRD leaf
        # epsilon) BEFORE the journaled block below, for the same loud-over-silent reason
        # add_memory's call sits outside its own try: gamma raises
        # InputValidationError on a structural wiring bug, and that must not be
        # absorbed by an enqueue-failure handler.
        #
        # metadata=None is not an oversight, and it is not a choice this method
        # could make differently: add_episode takes no `metadata` parameter at
        # all — the same fact that forced task 3142's `unverified_claim` onto
        # this payload channel — so the bridge has nothing to read. It stays
        # None now that leaf delta has landed: adding one "for symmetry with
        # add_memory" would hand this producer a rung whose value nothing
        # persists. tests/test_referent_queue_threading.py pins that absence on
        # the signature.
        #
        # The seam leaf delta (task 3669) fills: `declared_referents` is the
        # `entities` parameter on the add_episode MCP tool, forwarded verbatim.
        # Its `entities_gate` has already rejected any declaration the content
        # contradicts and any malformed entry, so neither can reach here FROM
        # THAT PATH — a direct service caller still gets gamma's raise, which
        # is the intended loud failure.
        resolution = resolve_referents(
            declared=declared_referents,
            metadata=None,
            content=content,
            group_id=scope.graphiti_group_id,
            known_project_ids=self._known_projects,
        )

        # `success` on this write_ops row means "the enqueue was ACCEPTED": a
        # raised or cancelled enqueue journals as failed.
        async with self._journaled_op(
            'add_episode', {'content': content[:200], 'source': source},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            # NO 'uuid' KEY — deliberately (task 3561). graphiti_core
            # (verified against the installed 0.28.2) does, in
            # Graphiti.add_episode:
            #     episode = (await EpisodicNode.get_by_uuid(self.driver, uuid)
            #                if uuid is not None
            #                else EpisodicNode(...))
            # so a caller-supplied uuid means "LOAD this EXISTING episode",
            # never "create the new episode under this uuid". Handing it a
            # freshly-minted uuid is therefore unconditionally
            # NodeNotFoundError — which is exactly what commit 64cb2538fe
            # ("fix: include uuid in add_episode enqueue payload") did when it
            # added this key, and every add_episode write failed from then
            # until task 3561. Let graphiti_core mint the uuid and read the
            # real one back off result.episode.uuid in
            # _execute_graphiti_write.
            await self.durable_queue.enqueue(
                QueuedEpisodeWrite(
                    envelope=WriteEnvelope(
                        project_id=project_id,
                        group_id=scope.graphiti_group_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        causation_id=causation_id,
                        write_op_id=op.write_op_id,
                    ),
                    # Off the RAW uuid4, deliberately — NOT off the prefixed
                    # episode_id, so the correlation prefix never leaks into
                    # episode names stored in the graph (task 3561).
                    name=f'episode_{correlation_uuid[:8]}',
                    content=content,
                    # Not a uuid field, so it can never be forwarded to
                    # graphiti_core as a load instruction.
                    correlation_id=episode_id,
                    source=source_name,
                    source_description=source_description,
                    temporal_context=temporal_context,
                    unverified_claim=unverified_claim,
                    reference_time=reference_time,
                    referents=DecodedReferents.from_resolution(resolution),
                ),
                callback=QueueCallback.DUAL_WRITE_EPISODE,
            )
            op.result_summary = {'episode_id': episode_id, 'status': 'queued'}

        await self._emit_event(ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=EventType.episode_added,
            source=EventSource.agent,
            project_id=project_id,
            timestamp=datetime.now(UTC),
            payload={'episode_id': episode_id, 'content_preview': content[:200]},
            agent_id=agent_id,
        ))

        return AddEpisodeResponse(
            episode_id=episode_id,
            status=EpisodeStatus.queued,
            message=(
                f'Episode queued for processing in project {project_id}. '
                f'episode_id is a correlation id for the queued write, not a '
                f'Graphiti episode uuid — the node does not exist until the '
                f'write executes.'
            ),
        )

    # ------------------------------------------------------------------
    # Write: add_memory
    # ------------------------------------------------------------------

    async def add_memory(
        self,
        content: str,
        category: str | MemoryCategory | None = None,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        metadata: dict | None = None,
        dual_write: bool = False,
        causation_id: str | None = None,
        unverified_claim: bool = False,
        _source: str = 'mcp_tool',
        declared_referents: list[dict] | None = None,
        defer_transient_mem0_failure: bool = True,
    ) -> AddMemoryResponse:
        """Lightweight classified write — skip extraction pipeline.

        ``unverified_claim`` (task 4715) is a LABEL set by the tool-layer
        completion-claim gate, never a rejection: the write lands either way.
        On the Graphiti leg it rides the queue payload exactly as add_episode's
        does; on the Mem0 leg it is stamped into the record's metadata under
        the same key episode-derived facts carry, and omitted when untagged.
        Only this parameter sets it: the same key in ``metadata`` is discarded.

        ``declared_referents`` (task 3669, PRD leaf delta) is the caller's
        EXPLICIT statement of which referents this write is about — the
        strongest source in gamma's precedence chain, outranking the
        ``metadata['task_id']`` bridge, the derived content scan and ``none``.
        It arrives from the ``entities`` parameter on the ``add_memory`` MCP
        tool, verbatim and unparsed.

        TRI-STATE, and all three states are distinct on the wire:
        ``None`` = never considered (falls through to the tiers below);
        ``[]`` = considered and none apply, HONOURED as a declaration and
        stamped ``source='declared'`` with an empty set; ``[...]`` = declared.
        The ``[]``/``None`` distinction is the "the agent considered referents
        and none applied" versus "the agent never looked" signal leaf iota
        counts, so nothing on this path may collapse one onto the other.

        SCOPED TO THE GRAPHITI LEG, and say it plainly because the three
        sentences above read as if it were universal: a declaration is
        RESOLVED, encoded and stamped only on a write that actually reaches
        Graphiti — a ``GRAPHITI_PRIMARY`` category, or ``dual_write=True``. On
        a Mem0-primary write (``procedural_knowledge``,
        ``preferences_and_norms``, ``observations_and_summaries``) the
        ``resolve_referents`` call below never runs, no referent set is
        encoded, and ``EpisodeIdentityReconciler.counts.referent_sources`` never increments. The
        declaration is accepted and then discarded.

        That is deliberate, not an oversight, and it follows from where the
        referent set LIVES: it is a field on the Graphiti queue payload, read
        by ``_execute_graphiti_write`` and verified against the resulting edges
        by leaf zeta. A Mem0-primary write produces no queue row and no edges,
        so there is nothing to stamp it onto and nothing for zeta to check.
        Resolving anyway would compute a set with no destination. The
        consequence leaf iota must price in: its declaration-rate denominator
        is "every Graphiti write", NOT "every add_memory call", so the
        Mem0-primary share of traffic is outside the counter entirely rather
        than counted as undeclared. Widening that denominator is iota's call to
        make, and needs a second counting site — it is not a thing this method
        can fix by moving one call.

        The tool-boundary ``entities_gate`` shape-checks every declaration but
        conflict-checks only one that will be RECORDED: an explicit
        Mem0-primary category without ``dual_write`` discards the declaration
        here, so a conflict verdict could only cost a false rejection (pinned
        by
        ``tests/server/test_entities_gate_ingestion.py::TestAddMemoryEntitiesGate::test_a_mem0_primary_write_is_never_conflict_rejected``).
        Both sides read :func:`~fused_memory.models.enums.routes_to_graphiti`,
        so they cannot disagree about which writes record it.

        Deliberately UNVALIDATED here: gamma's ``_declared_referents`` owns the
        TOTAL ``InputValidationError`` contract, and a direct service caller
        that passes a malformed list gets that raise — which is correct. The
        resolve sits OUTSIDE the enqueue ``try`` below precisely so a wiring
        bug stays loud rather than degrading to a silently dropped Graphiti
        write. A CONFLICTING declaration is likewise legal here: this layer is
        mechanism, and ``server/entities_gate.py`` is the policy that refuses
        it at the tool boundary.

        ``defer_transient_mem0_failure=False`` is for callers that need the Mem0
        id synchronously because they act on it in the same call: a transient
        failure is then reported failed, not queued, and is safe to re-run
        (an openai error proves nothing persisted, per
        ``mem0_write_retry.classify_transient_provider_failure``).
        """
        scope = Scope(project_id=project_id, agent_id=agent_id, session_id=session_id)

        # Stage-1 flag-record write contract: flag_record_contract.py.
        meta = enforce_flag_record_write_contract(metadata, agent_id=agent_id)

        # Resolve category
        classification_fallback: ClassificationFallback | None = None
        category_source = CategorySource.auto if category is None else CategorySource.explicit
        if category is None:
            classification = await self.classifier.classify(content)
            resolved_category = classification.primary
            classification_fallback = classification.fallback
            await self._record_classification_fallback(classification_fallback, project_id)
        elif isinstance(category, str):
            resolved_category = MemoryCategory(category)
        else:
            resolved_category = category

        memory_ids: list[str] = []
        stores_written: list[SourceStore] = []
        stores_queued: list[SourceStore] = []
        stores_pending_retry: list[SourceStore] = []
        meta['category'] = resolved_category.value
        meta[CATEGORY_SOURCE_METADATA_KEY] = category_source.value
        _stamp_unverified_claim(meta, unverified_claim)

        # Normalize metadata.task_id to str at this shared write boundary
        # (task 2620, sibling of task 2454's flag_dedup-specific fix; shared
        # with add_system_record below per the task-2620 amendment review —
        # see _normalize_task_id_metadata's docstring for the full
        # rationale).
        _normalize_task_id_metadata(meta)

        # Server-side cycle_summary metadata tagging (recon_pool auto-tag
        # task 2077, run_id auto-backfill task 2109, missing-key warning
        # task 2094/2109) — factored into a shared helper (task 2222
        # amendment) so add_system_record gets the identical authoritative
        # treatment. See _apply_cycle_summary_metadata_tagging's docstring.
        _apply_cycle_summary_metadata_tagging(
            meta, causation_id, project_id=project_id, agent_id=agent_id,
        )

        # Mem0 metadata vocabulary validation (task 3195, leaf β). Placement is
        # load-bearing at BOTH ends:
        #   AFTER the two tagging helpers above, so category/recon_pool/run_id
        #   are already in `meta` and get classified as server-stamped rather
        #   than censused as unknown keys (the alternative is a second copy of
        #   the server-stamped key list — an INV-5 violation);
        #   BEFORE the write_graphiti/write_mem0 branching below, the
        #   write-ahead mem0 intent, and every backend call, so a rejection can
        #   never leave a pending intent for recover_mem0_intents to reconcile
        #   or a half-written Graphiti twin. Being before the branching is also
        #   what makes this cover Graphiti-primary writes, which never reach
        #   Mem0 at all — V1 covers the seam, not just the Mem0 branch.
        #
        # `write_mem0` is HOISTED above the call (task 3508) so ONE value
        # answers both "does this write go to Mem0" and the seam's
        # `reaches_mem0`.
        write_mem0 = routes_to_mem0(resolved_category, dual_write=dual_write)

        await _apply_memory_metadata_validation(
            meta,
            project_id=project_id,
            agent_id=agent_id,
            config=self.config.memory_metadata,
            storm_detector=self._metadata_storm_detector,
            taskmaster=self.config.taskmaster,
            reaches_mem0=write_mem0,
            parent_lookup=self.get_memory_by_id,
            count_canonical=self.count_memories_by_metadata,
            find_canonical=self.get_memories_by_metadata,
        )

        write_graphiti = routes_to_graphiti(resolved_category, dual_write=dual_write)
        # `write_mem0` is computed above, hoisted to feed the validation
        # seam's `reaches_mem0`. See the comment at that call site.

        # Resolve WHICH referents this write is about (task 3670, PRD leaf
        # epsilon), so leaf zeta can verify the resulting edges against it.
        #
        # Placement is load-bearing at every end:
        #   ONLY for a Graphiti-bound write — a Mem0-only write never reaches
        #   Graphiti, so it pays for no scan;
        #   BEFORE the journaled block, like add_episode's: gamma raises
        #   InputValidationError on structural inputs (a non-str content or
        #   group_id) precisely so a wiring bug is loud, and a rejected input
        #   is a pre-write gate that leaves no write_ops row;
        #   OUTSIDE the enqueue's `try:` below, which degrades to
        #   `_graphiti_error` and DROPS the Graphiti write, so resolving inside
        #   it would convert that loud signal into a silently skipped write.
        #
        # `meta` is read AFTER _normalize_task_id_metadata has coerced
        # task_id to a scalar str, which is the contract gamma's metadata
        # bridge documents itself against.
        #
        # The seam leaf delta (task 3669) fills: `declared_referents` is
        # the `entities` parameter on the add_memory MCP tool, forwarded
        # verbatim. Its `entities_gate` has already rejected any declaration
        # the content contradicts and any malformed entry, so neither can
        # reach here FROM THAT PATH — a direct service caller still gets
        # gamma's raise, which is the intended loud failure.
        graphiti_referents = (
            DecodedReferents.from_resolution(
                resolve_referents(
                    declared=declared_referents,
                    metadata=meta,
                    content=content,
                    group_id=scope.graphiti_group_id,
                    known_project_ids=self._known_projects,
                )
            )
            if write_graphiti
            else None
        )

        _graphiti_error = None
        _mem0_error = None
        _mem0_pending = None
        _mem0_empty_result: str | None = None

        async with self._journaled_op(
            'add_memory',
            {
                'content': content[:200],
                'category': resolved_category.value,
                CATEGORY_SOURCE_METADATA_KEY: category_source.value,
                **journal_params(classification_fallback),
            },
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            # Graphiti: enqueue via durable queue (async, but durably persisted)
            if graphiti_referents is not None:
                try:
                    await self.durable_queue.enqueue(
                        QueuedGraphitiMemoryWrite(
                            envelope=WriteEnvelope(
                                project_id=scope.project_id,
                                group_id=scope.graphiti_group_id,
                                agent_id=scope.agent_id,
                                session_id=scope.session_id,
                                causation_id=causation_id,
                                write_op_id=op.write_op_id,
                            ),
                            name=f'memory_{resolved_category.value}',
                            content=content,
                            source='text',
                            source_description=f'add_memory:{resolved_category.value}',
                            memory_category=resolved_category.value,
                            referents=graphiti_referents,
                            unverified_claim=unverified_claim,
                        ),
                        callback=QueueCallback.REFRESH_ENTITY_SUMMARIES,
                    )
                    stores_queued.append(SourceStore.graphiti)
                except Exception as e:
                    logger.error(f'Graphiti enqueue failed: {e}')
                    _graphiti_error = f'{type(e).__name__}: {e}'

            # Mem0: direct synchronous call so memory_ids are returned to the caller.
            # The durable-queue path cannot return server-assigned IDs because Mem0
            # assigns IDs server-side and the queue worker has no path back to the caller.
            # Durability is retained via write_journal (log_backend_op captures every call).
            # QueueOperation.MEM0_ADD rows still decode and execute for backward
            # compat — any in-flight queue items from before this fix still drain correctly.
            if write_mem0:
                leg = await self._write_mem0_leg(
                    Mem0WriteMethod.ADD,
                    content=content,
                    project_id=project_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    category=resolved_category.value,
                    metadata=meta,
                    write_op_id=op.write_op_id,
                    causation_id=causation_id,
                    defer_transient=defer_transient_mem0_failure,
                )
                memory_ids.extend(leg.outcome.memory_ids)
                stores_written.extend(leg.outcome.stores_written)
                _mem0_empty_result = leg.outcome.empty_result_error
                _mem0_pending = leg.pending_retry_reason
                if leg.pending_retry:
                    stores_pending_retry.append(SourceStore.mem0)
                if leg.error is not None:
                    logger.error(f'Mem0 write failed: {leg.error}')
                    _mem0_error = leg.error
                if _mem0_empty_result:
                    # mem0.add() did not raise but returned no results — a silent
                    # dedup/infer no-op drop (task 1974). Under the pinned
                    # infer=False, a successful write always returns exactly one
                    # result with an id, so this is always anomalous.
                    logger.warning(
                        'MemoryService.add_memory: mem0 add returned zero memory_ids '
                        '(silent empty-result drop; possible dedup/infer no-op)',
                        extra={
                            'project_id': project_id,
                            'category': resolved_category.value,
                            'causation_id': causation_id,
                            'kind': meta.get('kind'),
                        },
                    )
            op.result_summary = {
                'memory_ids': memory_ids,
                'stores': [s.value for s in stores_written],
                'stores_queued': [s.value for s in stores_queued],
                'stores_pending': [s.value for s in stores_pending_retry],
            }
            failure = _graphiti_error or _mem0_error or _mem0_empty_result
            if failure:
                op.fail(failure)

        await self._emit_event(ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=EventType.memory_added,
            source=EventSource.agent,
            project_id=project_id,
            timestamp=datetime.now(UTC),
            payload={
                'memory_ids': memory_ids,
                'category': resolved_category.value,
                'content_preview': content[:200],
            },
            agent_id=agent_id,
        ))

        return AddMemoryResponse(
            memory_ids=memory_ids,
            stores_written=stores_written,
            stores_queued=stores_queued,
            stores_pending_retry=stores_pending_retry,
            category=resolved_category,
            message=render_add_memory_message(
                stores_written=stores_written,
                stores_queued=stores_queued,
                stores_pending_retry=stores_pending_retry,
                graphiti_error=_graphiti_error,
                mem0_error=_mem0_error,
                mem0_empty_result=_mem0_empty_result,
                mem0_pending_retry=_mem0_pending,
                classification_fallback=classification_fallback,
            ),
            classification_fallback=classification_fallback,
        )

    async def _write_mem0_leg(
        self,
        write_method: Mem0WriteMethod,
        *,
        content: str,
        project_id: str,
        agent_id: str | None,
        session_id: str | None,
        category: str,
        metadata: dict,
        write_op_id: str,
        causation_id: str | None,
        defer_transient: bool,
    ) -> Mem0LegResult:
        """Write one Mem0 leg behind a write-ahead intent; defer a transient failure when asked.

        The intent (task 2710) is committed BEFORE the await, so a crash
        mid-write leaves a ``pending`` row that ``recover_mem0_intents``
        reconciles against the mem0 backend_op journaled under the same
        ``write_op_id``. It journals the caller's raw ``project_id``.
        """
        scope = Scope(project_id=project_id, agent_id=agent_id, session_id=session_id)
        intent_id = str(uuid_mod.uuid4())
        await self._write_journal.log_mem0_intent(
            intent_id=intent_id,
            write_op_id=write_op_id,
            causation_id=causation_id,
            project_id=project_id,
            agent_id=agent_id,
            session_id=session_id,
            category=category,
            content=content,
            metadata=metadata,
            payload_digest=self._mem0_payload_digest(
                content, project_id, agent_id, session_id, category, metadata
            ),
            write_method=write_method,
        )
        try:
            outcome = await self._call_mem0_write(
                write_method,
                content=content,
                scope=scope,
                metadata=metadata,
                write_op_id=write_op_id,
                causation_id=causation_id,
            )
        except Exception as e:
            reason = (
                await self._defer_mem0_write_for_retry(
                    e, intent_id=intent_id, write_op_id=write_op_id
                )
                if defer_transient
                else None
            )
            if reason is not None:
                return Mem0LegResult(RAISED_MEM0_ADD, pending_retry_reason=reason)
            # The add provably raised, so mem0 did NOT persist: the reconciler
            # treats a failed intent with a failed-only backend_op as safe to
            # re-issue.
            await self._write_journal.resolve_mem0_intent(
                intent_id, Mem0IntentStatus.FAILED, reason=str(e)
            )
            return Mem0LegResult(RAISED_MEM0_ADD, error=str(e))
        if outcome.empty_result_error:
            await self._write_journal.resolve_mem0_intent(
                intent_id, Mem0IntentStatus.FAILED, reason=outcome.empty_result_error
            )
        else:
            await self._write_journal.resolve_mem0_intent(
                intent_id, Mem0IntentStatus.COMPLETED
            )
        return Mem0LegResult(outcome)

    async def _defer_mem0_write_for_retry(
        self, error: Exception, *, intent_id: str, write_op_id: str
    ) -> str | None:
        """Queue a transiently failed Mem0 leg for server-side retry; return why, or None.

        ``None`` means the write was NOT deferred: the error is not transient,
        or no durable ``retrying`` intent row could be made, so the caller
        reports the leg failed.
        """
        failure = classify_transient_provider_failure(error)
        if failure is None:
            return None
        reason = retry_reason(failure, error)
        deferred = await self._write_journal.schedule_mem0_retry(
            intent_id,
            reason=reason,
            retry_at=self._mem0_retry_policy.retry_at(attempts=1, now=datetime.now(UTC)),
        )
        if not deferred:
            return None
        logger.warning(
            'Mem0 write deferred for server-side retry '
            '(intent_id=%s, write_op_id=%s, failure=%s)',
            intent_id,
            write_op_id,
            failure.value,
        )
        if failure is TransientProviderFailure.BILLING_EXHAUSTED:
            exhaustion = classify_billing_exhaustion(error)
            if exhaustion is not None:
                await self._billing_alarm.record_exhausted(exhaustion, site='mem0_write')
        return reason

    async def reissue_mem0_intent(self, intent: Mapping[str, Any]) -> Mem0AddOutcome:
        """Re-issue a journaled Mem0 write intent under its original write_op_id."""
        content = intent.get('content') or ''
        scope = Scope(
            project_id=intent.get('project_id') or 'main',
            agent_id=intent.get('agent_id'),
            session_id=intent.get('session_id'),
        )
        return await self._call_mem0_write(
            decode_mem0_intent_write_method(intent),
            content=content,
            scope=scope,
            metadata=decode_mem0_intent_metadata(intent),
            write_op_id=intent['write_op_id'],
            causation_id=intent.get('causation_id'),
        )

    async def _call_mem0_write(
        self,
        write_method: Mem0WriteMethod,
        *,
        content: str,
        scope: Scope,
        metadata: dict,
        write_op_id: str,
        causation_id: str | None,
    ) -> Mem0AddOutcome:
        """Write through the ``Mem0Backend`` method ``write_method`` names and read its result.

        The one dispatch from method to backend call, shared by the original
        write and its re-issue so the two cannot diverge. The backend_op label
        is ``add`` for both methods: the mem0 primitive each one calls. A write
        that lands proves OpenAI credits are back, so it resolves an open
        billing page.
        """
        match write_method:
            case Mem0WriteMethod.ADD:
                coro = self.mem0.add(content=content, scope=scope, metadata=metadata)
                zero_ids_anomalous = _MEM0_ADD_INFER_PINNED_FALSE
            case Mem0WriteMethod.ADD_SYSTEM_RECORD:
                coro = self.mem0.add_system_record(
                    content=content, scope=scope, metadata=metadata
                )
                # Mem0Backend.add_system_record pins infer=False locally.
                zero_ids_anomalous = True
            case _:
                assert_never(write_method)
        raw = await self._journaled_backend_call(
            write_op_id=write_op_id,
            causation_id=causation_id,
            backend='mem0',
            operation='add',
            payload={'content': content[:200]},
            coro=coro,
        )
        outcome = read_mem0_add_result(
            raw, operation=write_method.value, zero_ids_anomalous=zero_ids_anomalous
        )
        if outcome.landed:
            await self._billing_alarm.record_recovered(site='mem0_write')
        return outcome

    @property
    def mem0_retry_policy(self) -> Mem0RetryPolicy:
        return self._mem0_retry_policy

    async def retry_due_mem0_intents(
        self,
        *,
        now: datetime | None = None,
        on_landed: OnMem0Landed | None = None,
    ) -> Mem0RetryPassSummary:
        """Run one server-side retry pass."""
        return await mem0_write_retry.retry_due_mem0_intents(
            self._write_journal,
            self.reissue_mem0_intent,
            policy=self._mem0_retry_policy,
            now=now or datetime.now(UTC),
            on_landed=on_landed,
        )

    async def check_mem0_retry_backlog(self, *, now: datetime | None = None) -> list[str]:
        """Escalate each project whose Mem0 retry backlog is older than the policy allows; return the escalation ids."""
        return await mem0_retry_backlog_alarm.alarm_on_stale_mem0_retries(
            self._write_journal,
            now=now or datetime.now(UTC),
            max_age=timedelta(seconds=self._mem0_retry_policy.backlog_alarm_age_seconds),
            project_roots=self._known_projects,
            billing=self._billing_alarm.state(),
        )

    # ------------------------------------------------------------------
    # Recovery: reconcile crash-mid-write mem0 intents (task 2710)
    # ------------------------------------------------------------------

    async def recover_mem0_intents(
        self, *, on_landed: OnMem0Landed | None = None
    ) -> dict[str, int]:
        """Reconcile every crash-mid-write mem0 intent still ``pending``.

        A ``pending`` intent means the process died between the write-ahead
        intent (committed before the mem0 await) and its terminal stamp.
        Classify each by the existing per-call mem0 ``backend_op`` keyed on
        ``write_op_id`` — reusing durable evidence rather than a second
        bookkeeping channel:

        - a SUCCESS mem0 backend_op → the write provably landed (only the
          completion stamp was lost) → mark ``completed``; NOT an orphan, no
          re-issue.
        - only FAILED mem0 backend_op(s) → ``add()`` raised. In the common
          (clean, pre-persist) failure mem0 did not land, so re-issue is safe
          (0 prior writes + 1 = 1): ``reissue_mem0_intent``; ``completed`` on
          success, then ``on_landed`` is told what landed, as the retry pass
          tells it; ``retrying`` on a transient provider error (the periodic
          retry pass takes it over), ``dead`` on any other error. Crash
          after re-issue: ``fused-memory/tests/test_mem0_intent_recovery.py::TestRecoverMem0Intents::test_crash_after_successful_reissue_is_reconciled_not_reissued_again``.
          RESIDUAL DUPLICATE RISK (accepted, documented): a failure raised
          AFTER mem0 committed but at/near the response (e.g. a read-timeout
          on an otherwise-successful add) ALSO records a FAILED backend_op
          while the write actually landed — re-issuing then mints a duplicate
          twin, since the pinned ``infer=False`` add is non-idempotent. We
          accept this narrow post-send-failure risk to heal the far more
          common clean-failure case; the fully UNKNOWN no-beop case below is
          the one we refuse to auto-re-issue.
        - NO mem0 backend_op → outcome UNKNOWN (killed before/inside the
          await) → dead-letter with a structured reason. ``mem0.add`` pins
          ``infer=False`` and is non-idempotent, so a blind re-issue risks a
          duplicate twin; the goal is that a partial write is never SILENT,
          not automatic healing. Manual replay remains available.

        Every outcome is a durable row (readable via ``get_mem0_intents``)
        plus a loud log line. Idempotent — no pending intents ⇒ zeroed
        summary — so it is safe to run on every startup.
        """
        summary = {
            'scanned': 0,
            'reconciled': 0,
            'reissued': 0,
            'deferred': 0,
            'dead_lettered': 0,
        }
        pending = await self._write_journal.get_incomplete_mem0_intents()
        for intent in pending:
            summary['scanned'] += 1
            intent_id = intent['id']
            write_op_id = intent['write_op_id']
            payload_digest = intent.get('payload_digest')

            beops = await self._write_journal.get_backend_ops_for_write_op(
                write_op_id
            )
            mem0_beops = [b for b in beops if b.get('backend') == 'mem0']

            if mem0_write_op_landed(beops):
                # Write landed; only the completion stamp was lost.
                await self._write_journal.resolve_mem0_intent(
                    intent_id,
                    Mem0IntentStatus.COMPLETED,
                    reason='reconciled: mem0 backend_op confirms write landed',
                )
                summary['reconciled'] += 1
                logger.info(
                    'recover_mem0_intents: intent %s reconciled completed — '
                    'mem0 backend_op confirms write landed (write_op_id=%s)',
                    intent_id,
                    write_op_id,
                )
            elif mem0_beops:
                # Only failed backend_op(s) → add() raised → re-issue. Heals the
                # common pre-persist failure; see the RESIDUAL DUPLICATE RISK
                # note in this method's docstring for the narrow
                # post-commit-failure case where this can mint a duplicate twin.
                try:
                    landed = await self.reissue_mem0_intent(intent)
                    await self._write_journal.resolve_mem0_intent(
                        intent_id,
                        Mem0IntentStatus.COMPLETED,
                        reason='reconciled: re-issued after failed-only mem0 backend_op',
                    )
                    summary['reissued'] += 1
                    logger.warning(
                        'recover_mem0_intents: intent %s re-issued and completed — '
                        'prior mem0 add failed (write_op_id=%s)',
                        intent_id,
                        write_op_id,
                    )
                except Exception as e:
                    if await self._defer_mem0_write_for_retry(
                        e, intent_id=intent_id, write_op_id=write_op_id
                    ):
                        summary['deferred'] += 1
                    else:
                        reason = (
                            f're-issue failed: {type(e).__name__}: {e} '
                            f'(write_op_id={write_op_id}, payload_digest={payload_digest})'
                        )
                        await self._write_journal.resolve_mem0_intent(
                            intent_id, Mem0IntentStatus.DEAD, reason=reason
                        )
                        summary['dead_lettered'] += 1
                        logger.error(
                            'recover_mem0_intents: intent %s dead-lettered — re-issue '
                            'raised: %s',
                            intent_id,
                            e,
                        )
                else:
                    if on_landed is not None:
                        await mem0_write_retry.report_mem0_landing(on_landed, intent, landed)
            else:
                # No backend_op → UNKNOWN outcome → dead-letter (never silent).
                reason = (
                    'dead-lettered: no mem0 backend_op for '
                    f'write_op_id={write_op_id} — outcome UNKNOWN (killed '
                    'before/inside the mem0 await). '
                    f'payload_digest={payload_digest} '
                    f'project_id={intent.get("project_id")} '
                    f'agent_id={intent.get("agent_id")} '
                    f'session_id={intent.get("session_id")}. '
                    'Not auto-re-issued: infer=False add is non-idempotent and '
                    'would risk a duplicate twin; manual replay available.'
                )
                await self._write_journal.resolve_mem0_intent(
                    intent_id, Mem0IntentStatus.DEAD, reason=reason
                )
                summary['dead_lettered'] += 1
                logger.warning(
                    'recover_mem0_intents: intent %s dead-lettered — no mem0 '
                    'backend_op, outcome UNKNOWN (write_op_id=%s, payload_digest=%s)',
                    intent_id,
                    write_op_id,
                    payload_digest,
                )

        if summary['scanned']:
            logger.info('recover_mem0_intents complete: %s', summary)
        return summary

    async def add_system_record(
        self,
        content: str,
        *,
        project_id: str,
        agent_id: str | None,
        category: str | MemoryCategory,
        metadata: dict | None = None,
        causation_id: str | None = None,
        session_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> AddMemoryResponse:
        """Dedup-exempt, Mem0-only system write (task 2222 / W5-δ).

        Always writes through ``Mem0Backend.add_system_record`` — never the
        general ``add()`` — so the write is structurally exempt from Mem0's
        (future) dedup behaviour regardless of any change to the general
        add path. Never routes to Graphiti, regardless of ``category``:
        category is stamped into the metadata as a tag only, not used for
        store routing. Models the Mem0 branch of :meth:`add_memory` minus
        the Graphiti half and minus the general-add dedup-dependent path.
        It writes ahead a mem0 intent naming ``add_system_record``, so a
        transient provider failure is acked ``stores_pending_retry`` and
        re-issued through the same dedup-exempt method.
        """
        # Stage-1 flag-record write contract: flag_record_contract.py.
        meta = enforce_flag_record_write_contract(metadata, agent_id=agent_id)

        resolved_category = MemoryCategory(category) if isinstance(category, str) else category

        meta['category'] = resolved_category.value
        meta[CATEGORY_SOURCE_METADATA_KEY] = CategorySource.explicit.value
        # No completion-claim gate runs on this path, so it never tags.
        _stamp_unverified_claim(meta, False)

        # Same task_id normalization add_memory applies (task 2620 amendment
        # review): this Mem0-only path shares add_memory's exact-match read
        # filters (count_memories_by_metadata/get_memories_by_metadata), so
        # a task_id-keyed marker written here needs the same str convention.
        # See _normalize_task_id_metadata's docstring for the full rationale.
        _normalize_task_id_metadata(meta)

        # Same authoritative cycle_summary tagging add_memory applies (task
        # 2222 amendment): the tool docstring names the cycle-summary Mem0
        # mirror as the intended caller, and recon_pool/run_id are the keys
        # the pool-cap trim and Path-2 triple-filter pre-check rely on — a
        # system-record cycle_summary must not go untagged just because it
        # bypassed add_memory.
        _apply_cycle_summary_metadata_tagging(
            meta, causation_id, project_id=project_id, agent_id=agent_id,
        )

        # Same vocabulary validation add_memory applies (task 3195, leaf β).
        # PRD D8/§2 name add_system_record as the second unguarded write path
        # that a tools-layer validator would leak past, so it shares the very
        # same helper rather than getting a parallel implementation that could
        # drift. Placed after the tagging helpers and before the write-ahead
        # intent and backend call below, for the reasons spelled out at
        # add_memory's call site.
        #
        # `reaches_mem0=True` unconditionally (task 3508): this path never
        # routes to Graphiti (this method's docstring), and `category` is a
        # metadata TAG here, so a canonical marker is always stored. Copying
        # add_memory's category test would refuse valid records on a tag.
        await _apply_memory_metadata_validation(
            meta,
            project_id=project_id,
            agent_id=agent_id,
            config=self.config.memory_metadata,
            storm_detector=self._metadata_storm_detector,
            taskmaster=self.config.taskmaster,
            reaches_mem0=True,
            parent_lookup=self.get_memory_by_id,
            count_canonical=self.count_memories_by_metadata,
            find_canonical=self.get_memories_by_metadata,
        )

        async with self._journaled_op(
            'add_system_record', {'content': content[:200], 'category': resolved_category.value},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            leg = await self._write_mem0_leg(
                Mem0WriteMethod.ADD_SYSTEM_RECORD,
                content=content,
                project_id=project_id,
                agent_id=agent_id,
                session_id=session_id,
                category=resolved_category.value,
                metadata=meta,
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                defer_transient=True,
            )
            mem0_outcome = leg.outcome
            if leg.error is not None:
                # Without this the raise would leave no audit trail on the
                # guaranteed-persistence system-write path (task 2222 amendment).
                logger.error(f'Mem0 system-record write failed: {leg.error}')

            # Mem0Backend.add_system_record pins infer=False LOCALLY and
            # unconditionally (never inherited from the general add() pin — see
            # its docstring; MUST NEVER pass infer=True), so a successful write
            # always returns exactly one result with an id. An empty result is
            # therefore always a silent-drop anomaly (mirrors the add_memory
            # empty-result check, task 1974) — and silence is exactly what this
            # guaranteed-persistence system-write path exists to rule out, so it
            # must not be journaled as an unconditional success.
            mem0_ids = list(mem0_outcome.memory_ids)
            stores_written = mem0_outcome.stores_written
            stores_pending_retry = [SourceStore.mem0] if leg.pending_retry else []
            if mem0_outcome.empty_result_error:
                logger.warning(
                    'MemoryService.add_system_record: mem0 add_system_record '
                    'returned zero memory_ids (silent empty-result drop on the '
                    'dedup-exempt system-write path)',
                    extra={
                        'project_id': project_id,
                        'category': resolved_category.value,
                        'causation_id': causation_id,
                        'kind': meta.get('kind'),
                    },
                )
            op.result_summary = {
                'memory_ids': mem0_ids,
                'stores': [s.value for s in stores_written],
                'stores_pending': [s.value for s in stores_pending_retry],
            }
            # A write durably queued for retry was accepted, as on add_memory.
            if not (mem0_outcome.landed or leg.pending_retry):
                op.fail(
                    leg.error
                    or mem0_outcome.empty_result_error
                    or 'mem0 add_system_record did not land'
                )

        # A write that did not land is tagged on the event payload itself, not
        # just the Layer-1 journal, so a reconciliation consumer keying off
        # memory_added alone can tell a real write from a drop (task 2222
        # amendment) and from one queued for retry.
        _event_payload = {
            'memory_ids': mem0_ids,
            'category': resolved_category.value,
            'content_preview': content[:200],
        }
        if leg.pending_retry:
            _event_payload['pending_retry'] = True
        elif not mem0_outcome.landed:
            _event_payload['empty_result'] = True
            if leg.error:
                _event_payload['error'] = leg.error

        await self._emit_event(ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=EventType.memory_added,
            source=EventSource.agent,
            project_id=project_id,
            timestamp=datetime.now(UTC),
            payload=_event_payload,
            agent_id=agent_id,
        ))

        return AddMemoryResponse(
            memory_ids=mem0_ids,
            stores_written=stores_written,
            stores_pending_retry=stores_pending_retry,
            category=resolved_category,
            message=render_add_memory_message(
                stores_written=stores_written,
                stores_pending_retry=stores_pending_retry,
                mem0_error=leg.error,
                mem0_empty_result=mem0_outcome.empty_result_error,
                mem0_pending_retry=leg.pending_retry_reason,
            ),
        )

    # ------------------------------------------------------------------
    # Replay: re-ingest Mem0 memories into Graphiti
    # ------------------------------------------------------------------

    async def replay_from_store(
        self,
        source_project_id: str,
        target_project_id: str | None = None,
        limit: int | None = None,
    ) -> int:
        """Fetch memories from Mem0 and enqueue each for Graphiti write.

        Args:
            limit: Max memories to replay. None = all (up to 1000).

        Returns the count of items queued.
        """
        target = target_project_id or source_project_id
        scope = Scope(project_id=source_project_id)
        fetch_limit = limit if limit else 1000
        all_mems = await self.mem0.get_all(scope, limit=fetch_limit)
        memories = all_mems.get('results', [])
        if not memories:
            return 0

        batch: list[tuple[QueuedWrite, QueueCallback | None]] = []
        for mem in memories:
            content = mem.get('memory', '')
            if not content:
                continue
            if not isinstance(content, str):
                # `resolve_referents` (task 3670) raises InputValidationError on
                # a truthy non-str content, deliberately — but this call sits in
                # a per-memory loop whose `enqueue_batch` only runs AFTER the
                # loop completes, so letting it propagate would abort the WHOLE
                # replay and enqueue nothing over ONE malformed Mem0 record.
                # Skipping the record keeps the blast radius at one row, which
                # is what it was before referents were threaded here. Loud
                # rather than silent, unlike the empty-content skip above: an
                # empty memory is ordinary, a non-str one is a Mem0 anomaly.
                logger.warning(
                    'Skipping replay of a Mem0 record whose memory is not a '
                    'string (got %s): %s',
                    type(content).__name__, _safe_repr(content),
                )
                continue
            meta = mem.get('metadata', {}) or {}
            category = meta.get('category', 'observations_and_summaries')
            # The THIRD and last producer of add_memory_graphiti rows (task
            # 3670, PRD leaf epsilon). Threaded even though the PRD named only
            # the two primary write-boundary sites: replayed rows carry real
            # prose whose referents the derived scanner can see, so leaving
            # them on the absent path would stamp them 'none' and inflate leaf
            # iota's undeclared bucket with writes that were plainly derivable
            # — a false regression signal in the very counter this task exists
            # to make trustworthy. They also produce real graph edges leaf zeta
            # will want to verify.
            #
            # Unlike add_episode, this loop DOES hold a metadata dict (the Mem0
            # record's own), so the bridge is live here. declared=None STAYS
            # None now that leaf delta (task 3669) has landed: this producer
            # replays STORED Mem0 rows and has no caller to declare anything.
            # Its two siblings take `declared_referents` from the tool boundary;
            # there is no tool boundary here.
            #
            # add_system_record is deliberately NOT threaded — it is Mem0-only
            # and never routes to Graphiti.
            resolution = resolve_referents(
                declared=None, metadata=meta, content=content, group_id=target,
                known_project_ids=self._known_projects,
            )
            batch.append((
                QueuedGraphitiMemoryWrite(
                    envelope=WriteEnvelope(project_id=target, group_id=target),
                    name=f'replay_{category}',
                    content=content,
                    source='text',
                    source_description=f'replay_from_mem0:{category}',
                    referents=DecodedReferents.from_resolution(resolution),
                ),
                QueueCallback.REFRESH_ENTITY_SUMMARIES,
            ))

        if batch:
            await self.durable_queue.enqueue_batch(batch)
        return len(batch)

    # ------------------------------------------------------------------
    # Read: search
    #
    # Cross-store merge is Reciprocal Rank Fusion with RRF_K (task 3658, PRD
    # D4). The router's primary_store is a TIEBREAK, not precedence: it used to
    # order results wholesale, which let one store fill `limit` and made the
    # other structurally unreachable no matter how well it matched. Graphiti
    # emits no synthesized scores any more — it has none of its own to report,
    # which is why fusion is by rank rather than by calibrated score. See
    # `_rrf_score` and the `search` docstring for the full consumer contract.
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        project_id: str = 'main',
        categories: list[str] | None = None,
        stores: list[str] | None = None,
        limit: int = 10,
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        include_planned: bool = False,
        anchor_topics: bool = True,
    ) -> list[MemoryResult]:
        """Unified search across both stores with automatic fan-out.

        When include_planned=False (default), edges and memories from planning
        episodes (temporal_context='planning') are excluded.  Set include_planned=True
        to include them — useful for reconciliation and auditing.

        Ordering (task 3658, PRD D4).  Each responding store ranks its own
        results — Mem0 by cosine descending, Graphiti by its backend rank — and
        the two are merged by Reciprocal Rank Fusion with ``K = RRF_K``, ties
        broken by (router primary store, store-internal rank).  The router's
        primary store is a TIEBREAK ONLY; it is no longer precedence, so
        neither store can fill ``limit`` and shut the other out.

        Scores.  ``relevance_score`` is the fused RRF value and is **ORDINAL,
        never a similarity**: single-store rank-1 is 1/61 ~ 0.0164 no matter
        how good the match is.  Do not threshold it, do not compare it across
        API versions, and do not compare it to a cosine.  Per-store truth lives
        in ``metadata``:

          - ``store_rank`` — int, 1-based rank within the store that returned
            it (over that store's surviving results; deliberately not
            renumbered by the category filter below, since it is a per-store
            telemetry fact rather than a position in the merged output).
          - ``store_score`` — the Mem0 cosine, verbatim; ``None`` for Graphiti,
            whose public search() exposes no scores at all.

        ``degraded`` / ``failed_stores`` / ``failure_diagnostics`` and
        per-store error absorption are unchanged: a store that raises or times
        out is absorbed, and the surviving store's results are still returned.

        ``anchor_topics`` (task 3111).  Topic-anchored recall is a PROMOTION,
        not an addition: the returned window stays exactly ``limit`` long, so
        each pinned canonical evicts the lowest-ranked genuine hit.  That trade
        is right for an AGENT-FACING read, where surfacing a cluster's
        canonical is worth one marginal tail result, and WRONG for a
        correctness-critical machine consumer that treats the window as a
        candidate set.  Pass ``anchor_topics=False`` from any caller which:

          - thresholds or post-filters the window and would silently lose a
            genuine candidate to displacement — the procedural_knowledge
            near-duplicate WRITE guard (``server/tools.py``, which searches at
            ``limit=5``) is the sharp case.  A pinned canonical deliberately
            carries NO ``metadata['store_score']`` (see the score contract
            below), so it can never qualify in ``find_near_duplicate_memory``:
            every pin is a candidate slot spent on a record the guard must
            ignore, shrinking an effective 5-candidate set toward 2 on exactly
            the consolidated topics the guard exists to protect.
          - is an IDEMPOTENCY check, where a displaced prior record reads as
            "absent" and causes a duplicate WRITE
            (``reconciliation/mem0_dedup.find_prior_memories``).
          - sweeps for markers, where a displaced marker is silently "not
            swept this cycle"
            (``reconciliation/stages/task_knowledge_sync._query_stage2_flags``).

        The default stays ``True`` because the agent-facing seams are the
        majority of call sites and are the ones this task exists to fix; the
        flag is an explicit OPT-OUT so a future machine consumer that forgets
        it degrades to today's already-shipped behaviour rather than to a
        silent correctness bug.  The pin is NOT relocated to the MCP boundary:
        a non-suppressing pin is contractually placed at this seam (task 3111
        scope note) so that ``stores=['mem0']`` / category-scoped agent
        searches are anchored too, unlike the SUPPRESSING grouped read, which
        PRD V2 bars from this seam precisely because it would blind these same
        machine consumers with no way to opt out.

        A call carrying ``causation_id`` (the reconciliation paths) journals
        one ``kind='read'`` row; a degraded, raising or cancelled search
        journals it as failed.
        """
        run_search = functools.partial(
            self._search_unjournaled,
            query,
            project_id=project_id,
            categories=categories,
            stores=stores,
            limit=limit,
            agent_id=agent_id,
            session_id=session_id,
            include_planned=include_planned,
            anchor_topics=anchor_topics,
        )
        if not causation_id:
            return await run_search()
        async with self._journaled_op(
            'search', {**summarize_search_query(query), 'limit': limit},
            kind='read', source='mcp_tool', project_id=project_id,
            agent_id=agent_id, session_id=session_id, causation_id=causation_id,
        ) as op:
            results = await run_search()
            op.result_summary = _search_result_summary(results, project_id)
            if results.degraded:
                op.fail('degraded: ' + ', '.join(results.failed_stores))
        return results

    async def _search_unjournaled(
        self,
        query: str,
        *,
        project_id: str,
        categories: list[str] | None,
        stores: list[str] | None,
        limit: int,
        agent_id: str | None,
        session_id: str | None,
        include_planned: bool,
        anchor_topics: bool,
    ) -> SearchResults:
        scope = Scope(project_id=project_id, agent_id=agent_id, session_id=session_id)

        # Determine routing
        stores_override = [SourceStore(s) for s in stores] if stores else None
        route: ReadRouteResult = await self.router.route(query, stores_override)

        # Fan out to stores in parallel with timeout
        search_timeout = self.config.queue.search_timeout_seconds
        store_list: list[SourceStore] = []
        task_list: list[asyncio.Task] = []

        if SourceStore.graphiti in route.stores:
            store_list.append(SourceStore.graphiti)
            task_list.append(asyncio.create_task(
                self._search_graphiti(query, scope, limit, include_planned=include_planned)
            ))
        if SourceStore.mem0 in route.stores:
            store_list.append(SourceStore.mem0)
            task_list.append(asyncio.create_task(
                self._search_mem0(query, scope, limit, include_planned=include_planned, categories=categories)
            ))

        results: list[MemoryResult] = []
        failed_stores: list[SourceStore] = []
        failure_diagnostics: list[dict] = []
        if task_list:
            done, pending = await asyncio.wait(
                task_list, timeout=search_timeout, return_when=asyncio.ALL_COMPLETED
            )
            for t in pending:
                t.cancel()

            timed_out_stores = [
                store_list[i] for i, t in enumerate(task_list) if t in pending
            ]
            if timed_out_stores:
                logger.warning(
                    f'Search timed out for stores: {[s.value for s in timed_out_stores]}'
                )
            failed_stores.extend(timed_out_stores)
            failure_diagnostics.extend(
                _store_failure_diagnostics(
                    store, None, query=query, project_id=project_id, reason='timeout'
                )
                for store in timed_out_stores
            )

            for i, t in enumerate(task_list):
                if t not in done:
                    continue
                try:
                    store_results = t.result()
                    results.extend(store_results)
                except Exception as e:
                    diag = _store_failure_diagnostics(
                        store_list[i], e, query=query, project_id=project_id, reason='exception'
                    )
                    logger.warning('search.store_failed', extra=diag)
                    failed_stores.append(store_list[i])
                    failure_diagnostics.append(diag)

        # Merge by Reciprocal Rank Fusion (task 3658, PRD D4).  Primary sort is
        # the fused score descending; the router's primary store is only a
        # TIEBREAK — it used to be outright precedence, which let one store
        # fill `limit` and made the other structurally unreachable.  Store rank
        # is the final tiebreak, which makes the ordering total and
        # deterministic (is_primary already distinguishes the only two stores
        # that can tie on score).  Read store_rank defensively so a result from
        # a future code path that lacks the key can never raise here.
        def sort_key(r: MemoryResult) -> tuple[float, int, int]:
            primary_rank = 0 if r.source_store == route.primary_store else 1
            return (-r.relevance_score, primary_rank, r.metadata.get('store_rank', 0))

        results.sort(key=sort_key)

        # Graphiti results: filter by category and infer category for ambiguous
        # nodes.  Mem0 results are already category-scoped server-side via the
        # pushdown in Mem0Backend.search (see task 1083), so this block is
        # redundant-but-harmless for mem0 and acts as defence-in-depth.
        if categories:
            cat_set = {MemoryCategory(c) for c in categories}
            graphiti_overlap = cat_set & GRAPHITI_PRIMARY
            results = [
                r for r in results
                if r.category in cat_set
                or (
                    r.source_store == SourceStore.graphiti
                    and r.category is None
                    and graphiti_overlap
                )
            ]
            # Assign inferred category to Graphiti results when unambiguous
            if len(graphiti_overlap) == 1:
                inferred = next(iter(graphiti_overlap))
                for r in results:
                    if r.source_store == SourceStore.graphiti and r.category is None:
                        r.category = inferred

        # ---- Topic-anchored canonical pin (task 3111) -------------------
        # PLACEMENT IS LOAD-BEARING, in both directions:
        #   * AFTER the category filter above, because that comprehension
        #     REBINDS `results`, and a pinned mem0 row whose category fell
        #     outside `cat_set` would simply be dropped there (only Graphiti
        #     rows with category None get the escape hatch).
        #   * AFTER the sort at the top of this tail, because `sort_key` orders
        #     by -relevance_score and every RRF score is <= 1/61 — a pin with
        #     no synthetic score could not survive a re-sort, and giving it one
        #     is forbidden (see the store_score contract below).
        #   * BEFORE `final = results[:limit]`, so the pinned record lands
        #     INSIDE the returned window and the limit contract is preserved by
        #     construction rather than by arithmetic.
        # GATE: read LIVE off the shared config object on every call, never
        # captured at construction — that live read is what makes the knob
        # genuinely green-tier hot-reloadable (config/reload.py's reload-safety
        # rule); a construction-captured value would not observe an in-place
        # reload and would have to stay restart-only.
        # GATE 1 (per-call): `anchor_topics=False` is the caller asserting it
        # reads this window as a CANDIDATE SET, not as a presentation — see the
        # docstring.  Checked FIRST and cheaply, so an opted-out caller pays
        # neither the config read nor the harvest.  Gate 2 is the live,
        # green-tier config knob.
        if anchor_topics and resolve_topic_anchor_enabled(self):
            try:
                # HARVEST FROM THE WINDOW THE CALLER WILL ACTUALLY SEE, not from the
                # full merged list.  `results` here still holds every merged hit, and
                # the slice to `limit` happens below — so harvesting from all of it
                # would let a topic carried ONLY by an out-of-window record pull in a
                # canonical that then DISPLACES an in-window record the caller would
                # otherwise have been shown.  That inverts the contract both
                # agent-facing docstrings state ("finding any member of a consolidated
                # cluster also surfaces that topic's canonical"): the agent would pay
                # the displacement for a cluster it never found a member of.  It also
                # spends a Qdrant round-trip per invisible topic on the hot path.
                # NAMED `topics_to_anchor`, not `anchor_topics`: the latter is now
                # the boolean OPT-OUT PARAMETER of this method, and reusing it here
                # would shadow it — silently making the gate above unreachable to any
                # later read of the flag within this block.
                topics_to_anchor = extract_anchor_topics(
                    results[:limit], max_topics=_MAX_ANCHOR_TOPICS
                )
                # FAN OUT, don't serialize.  The lookups are fully independent reads
                # (`pinned_ids` is a post-hoc dedup and `pin_at` is pure ordering —
                # neither is an input to any lookup), and this seam is the hottest read
                # path in the system: every agent search runs it.  (The
                # procedural_knowledge near-dup pre-check does NOT — it opts out via
                # `anchor_topics=False` — so it pays none of this.)  Serialized,
                # the cap would add up to
                # _MAX_ANCHOR_TOPICS round-trips of latency instead of one round-trip's
                # worth.  No semaphore, unlike grouped_read._bounded_gather: that
                # module's fan-out is sized by the CALLER's result list (up to the
                # search tool's 1000-hit clamp), whereas this one is bounded at 3 by
                # _MAX_ANCHOR_TOPICS before it starts.
                payload_sets = await gather_collect(
                    self.get_memories_by_metadata(
                        project_id,
                        {'topic': topic, 'canonical': True},
                        limit=_ANCHOR_SCROLL_LIMIT,
                    )
                    for topic in topics_to_anchor
                )
                for payloads in payload_sets:
                    # gather_collect CAPTURES per-item exceptions rather than raising
                    # (its documented Pass-2 "caller classifies" contract).  Re-raise
                    # the first so the two-tier band below classifies a fan-out failure
                    # exactly as it classified a sequential await: a wiring bug stays
                    # loud, a backend fault still fails open.
                    if isinstance(payloads, Exception):
                        raise payloads

                # BUILD INTO A LOCAL COPY and rebind only on FULL success, so the
                # fail-open below can honestly promise the un-pinned list.  Mutating
                # `results` in place would leave the first topic's pin applied when the
                # second one raised — a partially-transformed list is not the "returning
                # un-pinned results" the WARNING claims.
                pinned = list(results)
                # Two distinct topics can legitimately resolve to the SAME canonical, so
                # pinned ids are tracked across the loop: without this the second topic
                # would pin an already-pinned record a second time.
                pinned_ids: set[str] = set()
                # Flags are applied only once the whole loop has succeeded: setting
                # `topic_anchored` on a moved result mutates an object SHARED with
                # `results`, so an eager write would survive the fail-open rebind and
                # leak a half-applied pin into the "untouched" list.
                to_flag: list[MemoryResult] = []
                # Pins accumulate in TOPIC-RANK order: each lands just after the
                # previously-pinned ones rather than at index 0, so the canonical of the
                # highest-ranked topic stays ahead of the next topic's.  A plain
                # insert(0) would emit them in reverse.  Every slot in [0, pin_at) is a
                # pin whose id is already in `pinned_ids`, so the move-to-front branch
                # below can only ever find `existing >= pin_at` and its pop cannot
                # disturb them.
                pin_at = 0
                for payloads in payload_sets:
                    canonical = select_canonical_payload(
                        payloads,
                        allowed_categories=set(categories) if categories else None,
                        include_planned=include_planned,
                    )
                    if canonical is None:
                        continue
                    canonical_id = canonical.get('id', '')
                    if canonical_id in pinned_ids:
                        continue
                    pinned_ids.add(canonical_id)

                    # MOVE, don't rebuild, when the canonical is already among the
                    # cosine results — which is the measured inversion itself: it IS a
                    # genuine match, just the worst one in its own cluster, so it sits
                    # at the bottom of the window or just outside it.  Its
                    # relevance_score and its metadata (including the real
                    # metadata['store_score'] cosine `_search_mem0` stamped) are honest
                    # measurements; replacing them with a freshly-built zero-scored
                    # result would destroy signal every score-reading consumer depends
                    # on, the near-duplicate write guard first among them.  Only the
                    # ORDER changes, plus the topic_anchored flag.
                    existing = next(
                        (i for i, r in enumerate(pinned) if r.id == canonical_id), None
                    )
                    if existing is not None:
                        moved = pinned.pop(existing)
                        to_flag.append(moved)
                        pinned.insert(pin_at, moved)
                        pin_at += 1
                        continue

                    payload_meta = canonical.get('metadata') or {}
                    # WIRE SHAPE: partition the raw payload and put only the CUSTOM half
                    # on the wire, exactly as grouped_read._promoted_parent does for the
                    # structurally identical raw-payload -> search-hit conversion.
                    # split_managed_metadata is the DECIDED HOME for that partition
                    # (INV-5), so this reuses it rather than re-deriving the key set.
                    # Forwarding the raw payload would give ONE canonical two different
                    # wire shapes depending on how it was reached — pinned vs. direct
                    # hit — leaking hash/user_id/role to the MCP consumer and emitting
                    # the body text TWICE (once as `content`, once as metadata['data']),
                    # which also works against this arm's measured 1070 tokens/query on
                    # the hottest read path in the system.
                    #
                    # `content` still reads the RAW payload: 'data' is a mem0-MANAGED
                    # key, so it lands in `managed`, never in the custom half that goes
                    # on the wire.  `created_at` comes off the scroll dict's top-level
                    # key — get_memories_by_metadata's documented return shape — which
                    # scroll_by_metadata lifts from that same managed payload key.
                    managed, custom = split_managed_metadata(dict(payload_meta))
                    created_at = canonical.get('created_at')
                    if not isinstance(created_at, str):
                        created_at = managed.get('created_at')
                    # SCORE CONTRACT: the injected anchor must never gain a
                    # 'store_score' — note the split above cannot introduce one,
                    # since a raw scroll payload has no such key and only
                    # _search_mem0 ever stamps it.  The
                    # write-time near-duplicate guard reads the cosine from
                    # metadata['store_score'] and qualifies on `>= threshold`
                    # (near_duplicate_guard.py::find_near_duplicate_memory, via
                    # near_duplicate_guard.py::cosine_of); a MISSING cosine means "not comparable" and can
                    # never qualify at any threshold, while a synthetic one would
                    # hard-block EVERY procedural_knowledge write on a consolidated
                    # topic — turning a retrieval fix into a write outage on precisely
                    # the topics it exists to help.  relevance_score is NOT the cosine
                    # since task 3658 (it is an ordinal RRF value, rank-1 ~ 0.0164), so
                    # setting it is not a substitute either.  The pin is by ORDER ONLY.
                    #
                    # Order alone SUFFICES because nothing downstream re-sorts it: the
                    # sort in this method already ran, above, and the only other
                    # transform between here and the agent —
                    # grouped_read.group_search_results at the MCP boundary — is
                    # append-only, with no sort() and no truncation of its own.  A
                    # record placed at index 0 here is still at index 0 when the agent
                    # reads it.  (Its one way to lose slot 0 is _suppress_child folding
                    # a CHILD-shaped hit into its parent, which is why
                    # select_canonical_payload excludes child-shaped payloads outright
                    # rather than trusting writes to be well-formed.)
                    pinned.insert(pin_at, MemoryResult(
                        id=canonical_id,
                        content=mem0_payload_text(payload_meta),
                        category=_mem0_category(custom),
                        source_store=SourceStore.mem0,
                        relevance_score=0.0,
                        metadata=custom,
                        created_at=created_at if isinstance(created_at, str) else None,
                        **mem0_hit_attribution(managed, custom),
                        topic_anchored=True,
                    ))
                    pin_at += 1

                # COMMIT POINT.  Nothing above this line has touched `results` or any
                # object reachable from it, so every `raise` between here and the `try`
                # leaves the un-pinned list exactly as the sort/filter tail produced it.
                for result in to_flag:
                    result.topic_anchored = True
                results = pinned
            except (TypeError, AttributeError, NameError):
                # A wiring/programming bug — e.g. a future signature change to
                # get_memories_by_metadata or to the topic_anchor selectors —
                # rather than a transient backend failure.  Re-raise so it
                # surfaces loudly with a traceback instead of being absorbed
                # into fail-open, which would quietly leave the transform inert
                # in production behind nothing but a WARNING log.  Same two-tier
                # idiom as the near-duplicate pre-check in server/tools.py.
                raise
            except Exception:
                # FAIL-OPEN. Anchoring is a retrieval ENRICHMENT, so a failure
                # to enrich must never become a failure to RETRIEVE.  This seam
                # is shared by every MemoryService.search call site, so without
                # this one Qdrant read timeout would break every search in the
                # system — and get_memories_by_metadata genuinely PROPAGATES a
                # TimeoutError, so that is a live path, not a hypothetical.
                #
                # `results` is left exactly as the sort/filter tail produced it
                # — including its ORDER and every result's topic_anchored flag —
                # because the pins are built into a local copy and both the copy
                # and the flags are committed in one step at the end of the
                # `try`.  An ALL-OR-NOTHING pin, not a partial one: a list
                # carrying the first topic's pin and not the second's would be a
                # third state neither this WARNING nor any caller expects.
                logger.warning(
                    'topic-anchored recall failed; returning un-pinned results',
                    exc_info=True,
                )

        degraded = bool(failed_stores)
        final = results[:limit]

        return SearchResults(
            final,
            degraded=degraded,
            failed_stores=[s.value for s in failed_stores],
            failure_diagnostics=failure_diagnostics,
        )

    async def _search_graphiti(
        self, query: str, scope: Scope, limit: int, include_planned: bool = False
    ) -> list[MemoryResult]:
        """Search Graphiti and convert results to MemoryResult.

        When include_planned=False (default), edges whose entire provenance is
        composed of planned-only episodes are excluded.  When include_planned=True,
        those edges are returned and marked with metadata['planned'] = True.

        Results are ranked by Graphiti's own backend ordering and carry, in
        metadata (task 3658):

          - ``store_rank``: 1-based rank, contiguous over the SURVIVING edges
            (an edge dropped for ``invalid_at`` or planned-only provenance does
            not consume a rank).
          - ``store_score``: always ``None`` — Graphiti's public ``search()``
            exposes no scores, and synthesizing one would be a lie the
            cross-store merge would then act on.

        ``relevance_score`` is the ordinal ``_rrf_score(store_rank)``, not a
        similarity.

        ``entities`` names each hit's endpoints, source first, from one
        ``get_node_names_by_uuids`` read over the survivors; that read is not
        caught, so its failure fails this leg.
        """
        edges = await self.graphiti.search(
            query=query,
            group_ids=[scope.graphiti_group_id],
            num_results=int(limit * 1.5) + 1,
        )

        # Fetch planned UUIDs once (avoid per-edge DB hits).
        planned_uuids: set[str] = set()
        if self.planned_episode_registry is not None:
            planned_uuids = await self.planned_episode_registry.get_planned_uuids(
                scope.graphiti_group_id
            )

        survivors = _surviving_search_edges(
            edges, planned_uuids, include_planned=include_planned, limit=limit,
        )
        endpoint_uuids = list(dict.fromkeys(
            node_uuid for edge, _ in survivors for node_uuid in _edge_endpoint_uuids(edge)
        ))
        names = (
            await self.graphiti.get_node_names_by_uuids(
                endpoint_uuids, group_id=scope.graphiti_group_id,
            )
            if endpoint_uuids else {}
        )
        # Rank over SURVIVORS only (task 3658): RRF maps rank directly to score,
        # so a gap would silently penalize Graphiti for facts the caller never sees.
        return [
            _graph_search_result(edge, rank, is_planned=is_planned, node_names=names)
            for rank, (edge, is_planned) in enumerate(survivors, start=1)
        ]

    async def _search_mem0(
        self,
        query: str,
        scope: Scope,
        limit: int,
        include_planned: bool = False,
        categories: list[str] | None = None,
    ) -> list[MemoryResult]:
        """Search Mem0 and convert results to MemoryResult.

        When include_planned=False (default), results tagged with planned=True
        in their metadata are excluded.  When include_planned=True they are returned.

        Results are ranked by Mem0's own cosine-descending ordering and carry,
        in metadata (task 3658):

          - ``store_rank``: 1-based rank, contiguous over the SURVIVING results
            (a result dropped for ``planned`` does not consume a rank).
          - ``store_score``: Mem0's raw cosine, verbatim and un-clamped — the
            honest per-store signal for the E1 retrieval probe and the task
            3212 telemetry.

        ``relevance_score`` is the ordinal ``_rrf_score(store_rank)``: the
        cosine no longer reaches it, so it is no longer comparable to a
        similarity.
        """
        # Forward categories so Mem0Backend pushes the filter down to Qdrant
        # (task 1083: prevents false-negatives caused by post-filtering on
        # an already-truncated top-N that excludes low-ranked matching memories).
        response = await self.mem0.search(query=query, scope=scope, limit=limit, categories=categories)
        mem0_results = response.get('results', [])
        results = []
        for item in mem0_results:
            content = item.get('memory', '')
            score = float(item.get('score', 0.0))
            meta = item.get('metadata', {}) or {}

            # Filter out planning-tagged results unless explicitly requested.
            if meta.get('planned') is True and not include_planned:
                continue

            category = _mem0_category(meta)

            # Rank over SURVIVORS only (task 3658) — a result skipped above must
            # not consume a rank, since RRF maps rank directly to score.
            rank = len(results) + 1

            # COPY before stamping: `meta` is the dict object handed back by
            # Mem0Backend.search, i.e. the caller's own response structure.
            # Stamping into it would mutate that response in place.  The cosine
            # is stored raw and un-clamped — store_score is a plain dict value
            # with no pydantic bound, and clamping would corrupt the honest
            # per-store signal.  (The old min(score, 1.0) existed only to
            # satisfy MemoryResult.relevance_score's le=1.0; the RRF value is
            # <= 1/61, so that clamp is no longer needed there either.)
            metadata = dict(meta)
            metadata['store_rank'] = rank
            metadata['store_score'] = score

            results.append(MemoryResult(
                id=item.get('id', ''),
                content=content,
                category=category,
                source_store=SourceStore.mem0,
                relevance_score=_rrf_score(rank),
                metadata=metadata,
                created_at=item.get('created_at'),
                **mem0_hit_attribution(item, meta),
            ))
        return results

    # ------------------------------------------------------------------
    # Read: get_entity
    # ------------------------------------------------------------------

    async def get_entity(
        self,
        name: str,
        project_id: str = 'main',
        *,
        edge_limit: int = 10,
    ) -> dict:
        """Entity lookup in Graphiti — returns nodes + edges.

        Tries an exact, case-sensitive name match first (via
        graphiti.get_nodes_by_exact_name): canonical labels like "Task 115" resolve to
        the exact node instead of scattering across fuzzy neighbours. On an exact hit,
        fuzzy node search (search_nodes) is skipped entirely, and edges are fetched
        from each resolved node's uuid via graphiti.get_valid_edges_for_node (a uuid
        traversal) instead of a semantic fact search — this keeps edges consistent
        with the resolved node(s) rather than scattering across unrelated nodes that
        happen to be textually similar. When multiple nodes share the exact name
        (duplicate-name pathology), edges are fetched for every matched uuid and
        unioned, deduped by edge uuid, so `edges` stays consistent with the full
        `nodes` array. Only the fuzzy fallback below uses the semantic edge search.
        On no exact match, falls back to the fuzzy gather path.

        Concurrent Graphiti calls — both the exact-match branch's per-uuid
        get_valid_edges_for_node fetches and the fuzzy fallback's node/edge
        search — run via asyncio.gather(return_exceptions=True). This ensures no
        call becomes an orphaned background task in the error path: gather()
        awaits every coroutine to settlement before returning, even when one (or
        more) raise an exception. If any call fails, all exceptions are logged
        (warning) then the first exception is re-raised.

        Performance trade-off: the exact-match lookup below is a serial round-trip
        that runs in front of the fuzzy gather on every call — its result (hit vs.
        miss) gates which branch runs, so it cannot be folded into the concurrent
        gather(). This adds one extra round-trip of latency even to calls that end
        up on the fuzzy path. Accepted because canonical-label lookups (e.g.
        "Task 115") are this fast path's primary target; gating it behind a
        name-pattern regex was considered and rejected (see plan design_decisions)
        as added complexity that would leave non-numeric exact lookups (e.g.
        "Auth Service") still exposed to fuzzy neighbours for no benefit.

        Edge cap: `edge_limit` (default 10) applies ONLY to the fuzzy-fallback
        branch, where edges are gathered via a single graphiti.search() call
        passing edge_limit as num_results. graphiti.search returns edges in
        RELEVANCE-ranked order, so when an entity has more than `edge_limit`
        valid edges, the lowest-ranked ones are silently dropped — raise
        edge_limit to fetch more, or cross-check completeness via a direct
        search() call. The exact-match branch does NOT use edge_limit: its
        get_valid_edges_for_node traversal returns every valid edge for the
        resolved node uuid(s), uncapped. Both branches exclude invalidated
        edges (invalid_at set): the exact branch at the Cypher level
        (backends/relates_to_schema.py::ACTIVE_EDGE_PREDICATE), and the fuzzy
        branch via `_edge_is_retired` applied to the search() results,
        mirroring search()'s own drop (task 312) — so neither branch surfaces
        superseded facts (task 2726). Neither filters on `expired_at`: a
        restored edge keeps it (task 4714).

        EXACT vs. FUZZY edge sets are fundamentally different — TOPOLOGICAL
        vs. SEMANTIC — and comparing them across branches will produce
        false-positive "missing edges" findings. The exact branch's
        get_valid_edges_for_node (graphiti_client.py) runs a plain, uncached
        Cypher MATCH — `MATCH (n:Entity {uuid: $uuid})-[e:RELATES_TO]-()
        WHERE e.invalid_at IS NULL` — with no LIMIT and no ranking: it
        returns every RELATES_TO edge that is graph-connected to the
        resolved node uuid(s), full stop. The fuzzy branch's graphiti.search()
        instead does a semantic/relevance search over edge fact TEXT, which
        can surface edges whose fact merely mentions the entity's name (or is
        contextually related) without that edge being RELATES_TO-incident on
        this node at all. So an edge that appears in a search() result for
        this entity's name but is ABSENT from get_entity's exact-branch
        `edges` is not necessarily an omission bug — it may simply not be
        topologically connected to the resolved node. Before flagging
        get_entity as "silently omitting valid edges," confirm which branch
        was actually compared: the topological get_valid_edges_for_node set,
        or a semantic search() set. (This exact confusion produced a
        cross-project false positive: solar_challenge_platform's Stage-1
        reconciliation flagged get_entity for `review/briefing.yaml` as
        omitting edges found via search(); it became dark_factory task 2404,
        cancelled 2026-07-09 once the architect confirmed it was expected
        topological-vs-semantic divergence, not a bug.)

        Degraded fallback: if an embedding-provider rate-limit or quota error
        (openai.RateLimitError or a duck-typed equivalent — see
        _is_rate_limit_or_quota_error) is raised by either the exact-match or
        fuzzy-fallback Graphiti calls, this returns the degraded superset
        dict {'nodes': [], 'edges': [], 'degraded': True, 'failed_stores':
        ['graphiti']} instead of raising. The RESPONSE SHAPE mirrors
        search()'s degraded/failed_stores convention, but the TRIGGER is
        narrower than search()'s: search() degrades on ANY per-store
        Exception (task 1812), whereas get_entity degrades ONLY on a
        classified rate-limit/quota error — a Graphiti connection failure,
        timeout, or other backend error still propagates as a hard
        exception here, unlike search(). All other errors (including
        asyncio.CancelledError, a BaseException that never reaches this
        except clause) propagate unchanged.
        """
        # NOTE: each try/except below wraps ONLY the awaited Graphiti calls, not
        # the local dict-building that follows a successful gather (_node_to_dict/
        # _edge_to_dict, the edge-dedup loop). Keeping that pure data-transformation
        # code outside the guarded region means a bug there raises normally instead
        # of risking mis-classification as a degraded quota error (see plan review).
        try:
            # See "Performance trade-off" above: this call is intentionally serial —
            # its 0/1/many result decides whether the fuzzy gather runs at all.
            exact = await self.graphiti.get_nodes_by_exact_name(name, group_id=project_id)
            if exact:
                uuids = [uuid for n in exact if (uuid := n.get('uuid'))]
                # Two-tier check via gather_or_raise (fused_memory.utils.async_utils),
                # mirroring the fuzzy fallback below: return_exceptions=True ensures a
                # transient failure in one concurrent get_valid_edges_for_node call
                # cannot leave sibling coroutines running as orphaned background
                # tasks. Pass 1 re-raises structured-cancellation signals; Pass 2
                # logs every exception, then raises the first (get_entity's local
                # Pass-2 semantics — see async_utils docstring).
                edge_results = await gather_or_raise(
                    (self.graphiti.get_valid_edges_for_node(u, group_id=project_id) for u in uuids),
                    label='get_entity: get_valid_edges_for_node failed',
                    logger=logger,
                )
        except Exception as exc:
            return _degrade_or_reraise(exc, name)

        if exact:
            edge_lists = cast(list, edge_results)
            # Duplicate-name matches each contribute their own edges; dedup by
            # edge uuid so `edges` stays consistent with the (possibly
            # multi-node) `nodes` array instead of double-counting shared edges.
            seen: set = set()
            edges = []
            for edge_list in edge_lists:
                for e in edge_list:
                    edge_uuid = e.get('uuid')
                    if edge_uuid is not None:
                        if edge_uuid in seen:
                            continue
                        seen.add(edge_uuid)
                    edges.append(e)
            node_data = [_node_to_dict(n) for n in exact]
            edge_data = [_edge_to_dict(e) for e in edges]
            return {'nodes': node_data, 'edges': edge_data}

        try:
            # Two-tier check via gather_or_raise (fused_memory.utils.async_utils).
            # Both coroutines settle before either is inspected (no orphans).
            # Pass 1: re-raises structured-cancellation signals (CancelledError,
            #   KeyboardInterrupt, SystemExit) before any per-call logging —
            #   cancellation takes precedence over application-level failures
            #   regardless of position in the results list.
            # Pass 2: logs each captured Exception and raises the first — these
            #   are application-level failures from the Graphiti backend.
            results = await gather_or_raise(
                (
                    self.graphiti.search_nodes(
                        query=name,
                        group_ids=[project_id],
                        max_nodes=5,
                    ),
                    self.graphiti.search(
                        query=name,
                        group_ids=[project_id],
                        num_results=edge_limit,
                    ),
                ),
                label='get_entity: Graphiti call failed',
                logger=logger,
            )
        except Exception as exc:
            return _degrade_or_reraise(exc, name)

        nodes = cast(list, results[0])
        edges = cast(list, results[1])

        node_data = [_node_to_dict(n) for n in nodes]
        # Drop superseded edges (invalid_at set) so the fuzzy/semantic branch
        # presents the same valid-edge semantics as the exact/topological branch
        # (get_valid_edges_for_node's Cypher
        # backends/relates_to_schema.py::ACTIVE_EDGE_PREDICATE) and as
        # search() (task 312) — otherwise an agent resolving via the fuzzy
        # fallback could silently act on a stale fact (task 2726).
        edge_data = [_edge_to_dict(e) for e in edges if not _edge_is_retired(e)]

        return {'nodes': node_data, 'edges': edge_data}

    # ------------------------------------------------------------------
    # Read: get_edge (thin wrapper for cite_edge — task β)
    # ------------------------------------------------------------------

    async def get_edge(self, edge_uuid: str, project_id: str) -> dict:
        """Fetch a single edge by UUID from Graphiti.

        Returns {uuid, name, fact} on success.  Raises EdgeNotFoundError on miss.
        group_id is mapped from project_id to match the Graphiti storage convention.
        """
        name, fact = await self.graphiti.get_edge_text(edge_uuid, group_id=project_id)
        return {'uuid': edge_uuid, 'name': name, 'fact': fact}

    # ------------------------------------------------------------------
    # Read: get_entity_by_uuid (topological direct-UUID diagnostic — task 2086)
    # ------------------------------------------------------------------

    async def get_entity_by_uuid(self, entity_uuid: str, project_id: str) -> dict:
        """Fetch a single Entity node by UUID from Graphiti (topological readback).

        Unlike get_entity (name-based, with fuzzy fallback and a semantic edge
        gather), this is a direct UUID lookup with no edge gather — intended as
        a diagnostic for confirming node identity without the fuzzy/semantic
        matching that can mask duplicate-node pathology.

        Returns {uuid, name, summary} on success.  Raises NodeNotFoundError on
        miss.  group_id is mapped from project_id to match the Graphiti storage
        convention.
        """
        name, summary = await self.graphiti.get_node_text(entity_uuid, group_id=project_id)
        return {'uuid': entity_uuid, 'name': name, 'summary': summary}

    # ------------------------------------------------------------------
    # Read: get_memory (thin dispatcher for cite_memory — task β)
    # ------------------------------------------------------------------

    async def get_memory(self, memory_id: str, store: str, project_id: str) -> dict:
        """Fetch a memory by id from either Graphiti or Mem0.

        Returns a minimal metadata fingerprint dict:
          {category, agent_id, created_at} for mem0;
          {name, fact_snippet} for graphiti.

        WHERE EACH MEM0 FIELD LIVES, and why it is not obvious.  mem0's
        ``Memory.get`` / ``AsyncMemory.get`` (verified against installed mem0
        1.0.11, ``mem0/memory/main.py``) do not hand back the stored Qdrant
        payload as-is.  They LIFT ``promoted_payload_keys`` — ``user_id``,
        ``agent_id``, ``run_id``, ``actor_id``, ``role`` — to the record's TOP
        LEVEL, and EXCLUDE those same keys from ``metadata`` via
        ``core_and_promoted_keys``.  Every other payload key, ``category``
        among them, stays INSIDE ``metadata``.  So the correct reads are
        split across two levels, and reading either field at the other one
        yields ``None`` for every record ever stored — which is the defect
        task 5265 fixed, after 5/5 real ``cite_memory`` calls came back with
        ``category`` and ``agent_id`` null against payloads that carried both.

        TWO TRAPS the reads below must survive, both measured against the
        installed package:
          * ``metadata`` can be literally ``None``, not merely absent:
            ``MemoryItem.model_dump()`` always emits ``metadata: None`` and
            ``result_item['metadata']`` is overwritten only ``if
            additional_metadata:``.  The ``or {}`` is load-bearing.
          * a promoted key is copied only ``if key in memory.payload``, so
            ``agent_id`` can be absent from the record entirely — hence
            ``.get()``, never a subscript.

        AUDIT OF THE REMAINING PROMOTED KEYS.  ``agent_id`` is the only one
        this fingerprint touches.  ``user_id`` / ``run_id`` / ``actor_id`` /
        ``role`` are equally available at the top level and are deliberately
        NOT added: the three-key shape is a contract with
        ``ReconReportState.cite_memory``, ``reconciliation/prompts/__init__``
        and ``cli_stage_runner``'s JSON schema.

        This read is deliberately NOT re-routed through
        ``Mem0Backend.get_point_by_id`` to share
        ``reconciliation/citation_repair.py::_fingerprint_from_record``'s
        extraction: that would read ``created_at`` off the unnormalised raw
        payload instead of mem0's ``_normalize_iso_timestamp_to_utc`` value,
        regressing the one field that was always correct.  The two extractions
        agree on VALUES while still reading different SHAPES; that agreement
        is pinned by a test rather than by unifying the call path.

        Raises:
            EdgeNotFoundError: graphiti path, edge absent.
            MemoryNotFoundError: mem0 path, the id genuinely does not exist.
            TimeoutError: PROPAGATED from the backend read, never converted.

        A MISS and a TIMEOUT must never be conflated, in either direction:
        this function is where the two are still distinguishable, and
        ``ReconReportState.cite_memory`` renders a ``MemoryNotFoundError`` as
        ``memory_not_found`` — a false absence in a durable report.  The full
        chain, and the corroboration gate that bounds it, are stated once at
        ``backends/mem0_client.py::Mem0Backend.get``; do not re-derive them
        here.  Do not add a ``try/except TimeoutError`` either: ``Mem0Backend.
        get`` propagates precisely so this function can tell the two apart.
        """
        if store == 'graphiti':
            name, fact = await self.graphiti.get_edge_text(memory_id, group_id=project_id)
            return {'name': name, 'fact_snippet': fact[:120]}

        # mem0 path
        from fused_memory.models.scope import Scope

        scope = Scope(project_id=project_id)
        rec = await self.mem0.get(memory_id, scope)
        if rec is None:
            raise MemoryNotFoundError(memory_id)
        metadata = rec.get('metadata') or {}
        return {
            'category': metadata.get('category'),
            'agent_id': rec.get('agent_id'),
            'created_at': rec.get('created_at'),
        }

    # ------------------------------------------------------------------
    # Read: get_episodes
    # ------------------------------------------------------------------

    async def get_episodes(
        self,
        project_id: str = 'main',
        last_n: int = 10,
    ) -> list[dict]:
        """Retrieve raw episodes from Graphiti."""
        episodes = await self.graphiti.retrieve_episodes(
            group_ids=[project_id],
            last_n=last_n,
        )
        return [
            {
                'uuid': getattr(ep, 'uuid', None),
                'name': getattr(ep, 'name', None),
                'content': getattr(ep, 'content', None),
                'created_at': _created_at_to_utc_iso(getattr(ep, 'created_at', None)),
                'source': getattr(ep, 'source', None),
                'group_id': getattr(ep, 'group_id', None),
            }
            for ep in episodes
        ]

    def earliest_unfinished_graphiti_write_start(self, project_id: str) -> datetime | None:
        """When the earliest Graphiti write still executing for *project_id* began.

        graphiti_core stamps an episode's created_at when add_episode BEGINS
        and persists the node only after extraction, so an episode created at
        or after this instant may not be readable yet. mem0 queue writes run on
        their own queue group and are never counted.
        """
        return self.durable_queue.earliest_executing_start(
            Scope(project_id=project_id).graphiti_group_id
        )

    # ------------------------------------------------------------------
    # Read: get_episode_content
    # ------------------------------------------------------------------

    async def get_episode_content(self, episode_uuid: str, project_id: str) -> str | None:
        """Fetch a single episode's original source text by UUID.

        Thin passthrough to graphiti.get_episode_by_uuid. Unlike get_episodes
        (recent-N only) or search results (edge/fact text only), this is the
        by-UUID episode-body lookup needed by the reconciliation promotion-time
        batch-plan gate (task 2033) to run is_batch_plan_framing on the
        episode's actual content. Returns None when the episode is not found;
        a Graphiti read timeout propagates as ``TimeoutError`` (see
        ``GraphitiBackend.get_episode_by_uuid``).
        """
        node = await self.graphiti.get_episode_by_uuid(episode_uuid, group_id=project_id)
        return getattr(node, 'content', None) if node is not None else None

    # ------------------------------------------------------------------
    # Read: deterministic metadata count
    # ------------------------------------------------------------------

    async def count_memories_by_metadata(
        self,
        project_id: str,
        filters: dict,
    ) -> int:
        """Deterministic Mem0 count for the given metadata equality filters.

        Use this when you need a reliable key-equality lookup instead of
        semantic search — e.g. counting persistence markers or escalation
        markers keyed by ``flag_id``.  Goes through ``Mem0Backend.count_by_metadata``
        which talks to Qdrant's count API directly with a payload filter, so
        the result is exact rather than top-N-bounded.

        A ``task_id`` filter is normalized to str here too (task 2620
        amendment), symmetric with the add_memory/add_system_record
        write-side coercion — see ``_normalize_task_id_metadata``'s
        docstring. This protects a caller that queries with an int-typed
        task_id filter (forgetting the str convention) against the
        now-str-normalized data those write paths produce — it does NOT
        retroactively make historical int-typed task_id values, or
        anything written by a path that bypasses add_memory/
        add_system_record, matchable. Qdrant's payload filter is
        type-sensitive, so a str-coerced query can only ever match
        str-typed stored data; reaching legacy int-typed rows needs a
        separate backfill/migration, not this read-side coercion.
        """
        scope = Scope(project_id=project_id)
        filters = dict(filters)
        _normalize_task_id_metadata(filters)
        return await self.mem0.count_by_metadata(scope, filters)

    async def scan_memory_content(
        self,
        project_id: str,
        needles: list[str] | None = None,
        *,
        filters: dict | None = None,
        exhaustive: bool = False,
        limit: int | None = None,
    ) -> dict:
        """Literal substring scan over Mem0 payload TEXT (task 3083, WORK b).

        Thin passthrough to ``Mem0Backend.scan_payload_text``. Neither semantic
        (``search``) nor metadata equality
        (``count_memories_by_metadata``/``get_memories_by_metadata``) — it
        matches the memory TEXT itself, which is the capability whose absence
        made the tool-call XML leak corpus unsweepable: a leaked serialized
        fragment carries almost no semantic signal, so a live 2026-07-26
        semantic probe for it returned zero.

        *needles* and *filters* of ``None`` are passed through AS ``None``;
        the backend supplies the default needle set from
        ``fused_memory.utils.toolcall_xml_leak.PREFILTER_NEEDLES`` so the
        sentinels are defined in exactly one place. The caller's collections
        are copied before use and never mutated.

        A ``task_id`` filter is normalized to str on the COPY, exactly as
        ``count_memories_by_metadata``/``get_memories_by_metadata`` do — see
        ``_normalize_task_id_metadata``'s docstring. The backend turns every
        filter entry into a ``MatchValue`` equality condition and Qdrant's
        payload filter is TYPE-SENSITIVE, so without this an int ``task_id``
        would match nothing and return an empty scan with no error: a
        silently-wrong clean verdict, which is the exact failure class this
        tool exists to eliminate.

        Returns ``{'matches': [...], 'scanned': int, 'truncated': bool,
        'collection': str}`` — a verbatim passthrough of
        ``Mem0Backend.scan_payload_text``'s result.

        ``collection`` names the Qdrant collection the backend actually
        scrolled. It is part of the shape because a scan result is a
        MEASUREMENT of a collection, and one that does not identify what it
        measured cannot be audited later (task 3243). Note that the MCP
        ``scan_memory_content`` tool rebuilds its response from an explicit
        key whitelist and deliberately does NOT forward this key; direct
        callers of this method — such as
        ``scripts/sweep_toolcall_xml_leak.py`` — do receive it.

        A Qdrant read-timeout is PROPAGATED (raises ``TimeoutError``), not
        returned as an empty match list — a timed-out scan must never be
        mistaken for a clean corpus — and is surfaced at the MCP boundary as
        ``{'error', 'error_type': 'TimeoutError'}`` by ``@mcp_tool_errors``.
        """
        scope = Scope(project_id=project_id)
        scan_filters = None
        if filters is not None:
            scan_filters = dict(filters)
            _normalize_task_id_metadata(scan_filters)
        return await self.mem0.scan_payload_text(
            scope=scope,
            needles=list(needles) if needles is not None else None,
            filters=scan_filters,
            exhaustive=exhaustive,
            limit=limit,
        )

    async def scan_episode_toolcall_leaks(self, project_id: str) -> EpisodeToolcallLeakScan:
        """The Graphiti counterpart of :meth:`scan_memory_content`: which of the
        project's episodes carry a leaked tool-call fragment."""
        return await self.graphiti.scan_episode_toolcall_leaks(group_id=project_id)

    async def get_memories_by_metadata(
        self,
        project_id: str,
        filters: dict,
        limit: int = 1000,
    ) -> list[dict]:
        """Deterministic (non-semantic) enumeration of Mem0 memories matching *filters*.

        Counterpart to ``count_memories_by_metadata``: where that returns only
        an int, this returns the full list of matching memory dicts so callers
        can inspect IDs, timestamps, and metadata for GC or pool-cap enforcement.

        Goes through ``Mem0Backend.scroll_by_metadata`` which talks to Qdrant's
        scroll API directly with a payload filter — NOT semantic search.  Using
        semantic search for pool GC is the failure mode that caused the
        stage2_cycle_summary pool to grow unboundedly (tasks 20e8c2f1, 45489c2b,
        db2ea69e).

        Returns a list of ``{'id', 'created_at', 'metadata'}`` dicts.

        A ``task_id`` filter is normalized to str here too — see
        ``count_memories_by_metadata`` above and ``_normalize_task_id_metadata``'s
        docstring (task 2620 amendment).

        A Qdrant read-timeout is PROPAGATED (raises ``TimeoutError``), not
        returned as ``[]`` — aligning with ``count_memories_by_metadata`` — and
        is surfaced at the MCP boundary as ``{'error', 'error_type':
        'TimeoutError'}`` via the ``@mcp_tool_errors`` decorator.
        """
        scope = Scope(project_id=project_id)
        filters = dict(filters)
        _normalize_task_id_metadata(filters)
        return await self.mem0.scroll_by_metadata(scope, filters, limit)

    async def get_memory_by_id(
        self,
        project_id: str,
        memory_id: str,
    ) -> dict | None:
        """Raw Mem0 point-id read (content + full payload), non-semantic.

        Fetches a single Mem0 record by its raw Qdrant point-id (the memory
        UUID) via ``Mem0Backend.get_point_by_id`` — bypassing BOTH semantic
        ranking (``search``) and metadata-equality filtering
        (``count_memories_by_metadata`` / ``get_memories_by_metadata``). Distinct
        from the fingerprint-only :meth:`get_memory` (which returns only
        {category, agent_id, created_at} through the mem0 layer and raises on a
        miss): this returns the full raw payload plus a ready-to-read content
        string.

        Returns ``{'id', 'content', 'metadata'}`` — where ``content`` is the
        first non-empty string among the canonical
        ``utils/mem0_content_keys.py::MEM0_CONTENT_KEYS``
        (``data`` → ``memory`` → ``content``) and ``metadata`` is the FULL
        unprocessed Qdrant payload — or ``None`` on a genuine not-found.

        A Qdrant read-timeout is PROPAGATED (raises ``TimeoutError``), NOT
        collapsed into ``None`` — so the caller can distinguish "memory
        genuinely absent" from "backend timed out" (no-silent-fail invariant);
        surfaced at the MCP boundary as ``{'error', 'error_type': 'TimeoutError'}``.
        """
        scope = Scope(project_id=project_id)
        payload = await self.mem0.get_point_by_id(memory_id, scope)
        if payload is None:
            return None
        return {'id': memory_id, 'content': mem0_payload_text(payload), 'metadata': payload}

    async def cosine_to_memories(
        self, *, query: str, memory_ids: Sequence[str], project_id: str,
    ) -> dict[str, float]:
        """The Mem0 cosine of *query* to each listed memory id: ``{id: cosine}``.

        On the scale search stamps as ``metadata['store_score']``; ids not in
        the store are omitted.  Errors propagate: the caller owns any fail-open.
        """
        return await self.mem0.cosine_to_points(query, memory_ids, Scope(project_id=project_id))

    async def get_mem0_deletion_tombstone(
        self,
        project_id: str,
        memory_id: str,
    ) -> dict | None:
        """Why a tombstoning delete path deleted Mem0 record *memory_id*, or ``None``.

        Reads the ``mem0_tombstone`` ledger row written by the
        :mod:`~fused_memory.reconciliation.mem0_tombstone` writers after a
        confirmed delete on a tombstoning path (enumerated in that module's
        docstring), and returns its decoded payload: which delete path took
        the record (``deleter``), which run
        performed the deletion (``deleting_run_id``), which agent issued it
        (``deleting_agent_id``, ``None`` for a Python sweep), when
        (``deleted_at``), the surviving canonical that absorbed it
        (``absorbed_by``, ``None`` when nothing did), and the victim's
        identifying metadata (``kind``, ``record_type``, ``source``,
        ``recon_pool``, ``run_id``, ``created_at``).

        The row's own timestamps are added as ``tombstone_created_at`` /
        ``tombstone_expires_at`` rather than merged bare, because the payload
        already carries a ``created_at`` — the VICTIM's, i.e. how old the
        evicted record was — while the row's is when the tombstone was
        written. Flattening them together would clobber the former with the
        latter, reproducing exactly the kind of run/timestamp conflation that
        made the original recon-gate-165 report unreadable.

        **Strictly additive** (task 3041): this is a sibling of
        :meth:`get_memory_by_id`, which is deliberately left untouched. Its
        ``None``-on-miss contract is load-bearing for at least three
        in-process callers (``reconciliation/citation_verifier.py``,
        reconciliation stage1, and ``server/recon_report.py``'s
        ``cite_memory``), all of which branch on ``is None``; widening it to
        return a dict-with-tombstone would silently flip every one of them.
        The tombstone is instead surfaced at the MCP boundary, on
        ``server/tools.py``'s ``get_memory_by_id`` not-found branch, so the
        exact query that dead-ended for the audit now self-explains.

        Fail-safe throughout — a tombstone is diagnostic, so a problem
        reading one must never be worse than not having it. No ledger wired
        (``recon_ledger_enabled=False``, same
        ``getattr(self, 'recon_ledger', None)`` precedent as
        :meth:`get_cycle_summary_presence`), no row, a payload that is
        undecodable or not a JSON object, and a *raising* store read (ledger
        not initialized, SQLite locked/corrupt, aiosqlite thread error) all
        return ``None``.

        The two FAULT cases — malformed payload and a raising store read —
        each log one WARNING (the latter with ``exc_info``); the two ordinary
        states (no ledger, no row) log nothing. That split is the point: a
        broken tombstone store must not be indistinguishable from "no
        tombstone exists", which is the same undiscoverability class task 3041
        was filed to fix (loud-over-silent / no-silent-fail-soft, see
        ``docs/legibility/design-invariants.md``). The store guard lives HERE
        rather than only at the MCP boundary so that "fail-safe throughout"
        holds for every caller, not just the one that happens to wrap it
        (reviewer finding robustness, task 3041 amendment pass).

        ``None`` therefore means "no readable tombstone", which covers both
        "never deliberately deleted" and "the tombstone expired past
        :data:`~fused_memory.reconciliation.mem0_tombstone.MEM0_TOMBSTONE_TTL_DAYS`".
        A tombstone proves deliberate deletion; its absence does not prove
        the converse.
        """
        ledger = getattr(self, 'recon_ledger', None)
        if ledger is None:
            return None
        try:
            record = await ledger.get_mem0_tombstone(project_id, memory_id)
        except Exception:
            # A FAULT, not an ordinary state — the caller cannot tell this
            # apart from "no tombstone exists" by the return value alone, so
            # it must be loud in the log even though the return degrades.
            logger.warning(
                'get_mem0_deletion_tombstone: tombstone store read FAILED for '
                'memory_id=%s in project=%s; reporting no tombstone',
                memory_id,
                project_id,
                exc_info=True,
                extra={'project_id': project_id, 'memory_id': memory_id},
            )
            return None
        if record is None:
            return None
        return _decode_mem0_tombstone(record)

    async def find_mem0_deletion_tombstones(
        self, project_id: str, prefix: str
    ) -> list[dict] | None:
        """Every readable tombstone whose memory id starts with *prefix*, or ``None``.

        Feeds the uuid-prefix miss report (PRD C4, task 5323): the tombstone
        store is keyed by the full id, so a prefix needs a listing, read in
        one query. Each row decodes exactly as :meth:`get_mem0_deletion_tombstone`
        decodes it, tagged with its ``memory_id``.

        ``None`` means the tombstone store could not be read: no ledger is
        wired, or the listing raised (one WARNING). It is never ``[]``, which a
        reader would take for "nothing with this prefix was reaped" (INV-11).
        """
        ledger = getattr(self, 'recon_ledger', None)
        if ledger is None:
            return None
        try:
            records = await ledger.mem0_tombstones_with_prefix(project_id, prefix)
        except Exception:
            logger.warning(
                'find_mem0_deletion_tombstones: tombstone store listing FAILED for '
                'prefix=%s in project=%s; reporting tombstones unchecked',
                prefix,
                project_id,
                exc_info=True,
                extra={'project_id': project_id, 'prefix': prefix},
            )
            return None
        found: list[dict] = []
        for record in records:
            decoded = _decode_mem0_tombstone(record)
            if decoded is not None:
                found.append({'memory_id': record.task_id, **decoded})
        return found

    # ------------------------------------------------------------------
    # Read: cycle_summary ledger presence (task 2436, τ1)
    # ------------------------------------------------------------------

    async def get_cycle_summary_presence(
        self,
        project_id: str,
        run_id: str,
        stage: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Report whether the AUTHORITATIVE cycle_summary ReconLedgerStore row exists.

        Thin read against ``ReconLedgerStore.get_by_identity``, mapping
        ``stage`` to the ledger's ``flag_type`` column to disambiguate the
        Stage 1 (``memory_consolidator``) vs Stage 2 (``task_knowledge_sync``)
        rows written under the same ``run_id`` (see
        ``summary_pool.write_cycle_summary``). This is the definitive presence
        check Stage 3 uses instead of relying solely on the best-effort Mem0
        mirror.

        Returns an INCONCLUSIVE ``{'present': False, 'ledger_available':
        False, ...}`` when no ledger is wired — mirrors
        ``write_cycle_summary`` returning ``False`` when unwired. Callers
        must not read that as a definitive absence.

        The returned dict also carries a ``remediation`` field (task 2652)
        sourced from the row's ``payload_json['remediation']`` marker (see
        ``summary_pool.write_cycle_summary``): ``True``/``False`` for a
        present row written under this change, or ``None`` when the row is
        absent, the ledger is unwired, the row predates this change and
        lacks the key (legacy), or the key is present but holds a non-bool
        value (corrupted/hand-edited row) — lets Stage 3 disambiguate a
        remediation run's expected missing Stage 1 (``memory_consolidator``)
        cycle_summary — Stage 1 still runs a focused turn on such a pass and
        may still emit findings; it only skips its own per-cycle summary
        write, by design (task 2652) — from a genuine Stage 1 write failure.

        ``agent_outcome`` (task 5982) is the row's ``StageAgentOutcome`` value
        as stamped by ``write_cycle_summary``, or ``None`` for an absent,
        unwired, legacy or corrupt row. A present row whose outcome is not
        ``'completed'`` records a stage agent that did not run to completion
        (e.g. ``'zero_output_timeout'``: killed by the startup-wedge watchdog
        before its first turn) — not a clean zero-work cycle. See
        plans/recon-stage-startup-wedge-rca-2026-09-27.md.

        **Typed absence (task 3731).** ``present=False`` on its own conflates
        four unrelated situations, only ONE of which is a defect:

        1. the stage RAN and its ledger write was lost — a genuine gap;
        2. the stage never ran (the run died before reaching it);
        3. the row existed and was reaped by ``ReconLedgerStore.gc()``, which
           hard-DELETEs, leaving nothing to distinguish it from (2);
        4. nothing is wired to answer the question.

        ``reason`` names which one, resolved by joining the ``runs`` table —
        which carries no TTL and so outlives the ledger — through
        ``recon_journal``. It is single-valued and evaluated top-down:

        ================== ========================================= ========
        reason             meaning                                   expected
        ================== ========================================= ========
        present            row found                                 True
        ledger_unavailable no ledger wired                           None
        run_unknown        journal unwired, no runs row, read
                           raised, stage_reports unparseable, or
                           the run is in flight and has not
                           settled its stage_reports yet             None
        stage_not_run      SETTLED runs row present, stage absent
                           from stage_reports                        False
        expired            run older than the retention window, so
                           any row would have been gc()'d            None
        missing            stage ran, within retention, no row       True
        ================== ========================================= ========

        ``stage_not_run`` deliberately outranks ``expired``: it is a positive
        fact from the never-reaped ``runs`` table and stays true regardless of
        TTL, whereas ``expired`` only says the evidence was destroyed.

        ``stage_not_run`` is reachable only for a run whose ``stage_reports``
        have SETTLED (the journal projection's ``settled`` verdict, see
        ``reconciliation/journal.py::ReconciliationJournal._stage_reports_are_settled``).
        A run still executing
        has not had the blob written yet, so the absence of a stage key there is
        not evidence — and Stage 3 checks the CURRENT run from inside the
        still-running stage loop, which is the common case, not an edge one.
        Such a run reports ``run_unknown``, sending the caller to its existing
        fallback rather than declaring the stage never ran. That covers the
        adopt-and-resume case too, where the run is executing again behind a
        disk status that still reads ``'interrupted'``.

        **The consumer rule is: flag a genuine gap ONLY when ``present`` is
        False AND ``expected`` is True.** ``expected=False`` means there was
        nothing to write; ``expected=None`` means the question is unanswerable
        and the caller should fall through to its existing best-effort
        fallback exactly as it does today.

        ``run_status`` is carried as evidence for a finding's report line and
        is **DIAGNOSTIC ONLY — never gate on it**. Gating on it looks right on
        the majority case and is wrong: three measured ``failed`` runs really
        did execute Stage 2 and lose the ledger write, so a status gate would
        suppress precisely the real data-loss findings it appears to filter.

        Residual false negative, accepted deliberately: if a stage ran but
        BOTH its ``stage_reports`` entry and its ledger row were lost, this
        reports ``stage_not_run`` and the gap is suppressed. That is the
        fail-safe direction — never flag on uncertainty — and matches the
        contract's existing inconclusive-means-do-not-report norm (PRD
        plans/stage3-ledger-presence-prd.md §8.3).

        Now that reaping is routine, ``present=False`` on any run older than
        the retention window carries NO information about whether the stage
        wrote a summary — the row would have been hard-DELETEd either way.
        That is exactly why ``expected`` is ``None`` there rather than True.

        *now* injects the clock for the retention comparison, matching the
        convention ``ReconLedgerStore`` and ``summary_pool.write_cycle_summary``
        already follow, so tests can pin the boundary deterministically. The
        MCP tool surface does not expose it.
        """
        ledger = getattr(self, 'recon_ledger', None)
        journal = getattr(self, 'recon_journal', None)
        if ledger is None:
            return {
                'present': False,
                'ledger_available': False,
                'project_id': project_id,
                'run_id': run_id,
                'stage': stage,
                'remediation': None,
                'agent_outcome': None,
                'reason': 'ledger_unavailable',
                'expected': None,
                'run_lookup_available': journal is not None,
                'run_status': None,
            }
        # Presence is intentionally state-agnostic here: any row matching the
        # five-part identity counts as present, regardless of `record.state`.
        # This is safe because cycle_summary rows are always upserted with a
        # fixed state='active' by write_cycle_summary — no writer ever flips
        # a cycle_summary row to a different state — and expiry is a hard
        # DELETE via ReconLedgerStore.gc(), not a soft-delete/supersede. If a
        # future writer introduces a non-active cycle_summary state, revisit
        # this to filter on `record.state == 'active'`.
        record = await ledger.get_by_identity(
            project_id,
            record_kind='cycle_summary',
            task_id='',
            flag_type=stage,
            run_id=run_id,
        )
        remediation: bool | None = None
        agent_outcome: str | None = None
        if record is not None:
            # Guard ONLY this parse — not the get_by_identity read above — so
            # a malformed payload degrades to remediation=None rather than
            # crashing presence detection, while a genuine ledger read error
            # still propagates uncaught (test_ledger_read_error_is_not_swallowed_as_definitive_absent).
            # The runs-table guard below follows the same rule for the same
            # reason: it wraps only the journal read, never the ledger read.
            try:
                payload = json.loads(record.payload_json)
            except (TypeError, ValueError):
                payload = None
            raw_remediation = payload.get('remediation') if isinstance(payload, dict) else None
            # write_cycle_summary always stamps a bool, so this should
            # already be True/False/absent — but coerce defensively: a
            # corrupted/hand-edited row with a non-bool value (e.g. the
            # string "yes") must degrade to None (report-as-missing), not
            # be trusted as a suppression signal for Stage 3 (task 2652
            # amendment).
            remediation = raw_remediation if isinstance(raw_remediation, bool) else None
            decoded = decode_cycle_summary_agent_outcome(record)
            agent_outcome = decoded.value if decoded is not None else None

        reason, expected, run_status = await self._classify_summary_absence(
            journal,
            project_id,
            run_id,
            stage,
            present=record is not None,
            now=now or datetime.now(UTC),
        )
        return {
            'present': record is not None,
            'ledger_available': True,
            'project_id': project_id,
            'run_id': run_id,
            'stage': stage,
            'remediation': remediation,
            'agent_outcome': agent_outcome,
            'reason': reason,
            'expected': expected,
            'run_lookup_available': journal is not None,
            'run_status': run_status,
        }

    async def _classify_summary_absence(
        self,
        journal: ReconciliationJournal | None,
        project_id: str,
        run_id: str,
        stage: str,
        *,
        present: bool,
        now: datetime,
    ) -> tuple[str, bool | None, str | None]:
        """Explain an absent cycle_summary row as ``(reason, expected, run_status)``.

        See :meth:`get_cycle_summary_presence` for the full ladder. Best-effort
        by construction: it only ever EXPLAINS an absence the ledger has
        already established, so every failure degrades to the inconclusive
        ``run_unknown`` rather than propagating.
        """
        if present:
            # Presence needs no explanation — don't pay for the runs query.
            return 'present', True, None
        if journal is None:
            return 'run_unknown', None, None

        try:
            execution = await journal.get_run_stage_execution(project_id, run_id, stage)
        except Exception:
            # A FAULT, not an ordinary state — the caller cannot tell a broken
            # runs lookup from an unrecorded run by the return value alone.
            logger.warning(
                'get_cycle_summary_presence: runs lookup FAILED for run_id=%s '
                'stage=%s in project=%s; cannot type the absence',
                run_id,
                stage,
                project_id,
                exc_info=True,
                extra={'project_id': project_id, 'run_id': run_id, 'stage': stage},
            )
            return 'run_unknown', None, None

        if execution is None:
            return 'run_unknown', None, None
        run_status = execution['status']
        if execution['stage_ran'] is None:
            return 'run_unknown', None, run_status
        if execution['stage_ran'] is False:
            if not execution['settled']:
                # The blob is not a finished account of this run, so the
                # absence of the key is not evidence of anything.
                return 'run_unknown', None, run_status
            # Checked BEFORE retention: a positive fact from the never-reaped
            # runs table, true regardless of TTL.
            return 'stage_not_run', False, run_status

        # The stage ran. Whether its missing row is data loss depends on
        # whether the row could still exist at all: past the retention window
        # gc() has hard-DELETEd it either way, so absence says nothing.
        #
        # Aged from started_at, never completed_at, because the two cliffs must
        # not cross. write_cycle_summary stamps expires_at from ITS OWN write
        # time, which falls between the two: the run row is completed only
        # after the whole stage loop — after Stage 3's LLM turn, and far later
        # for an interrupted-then-resumed run. Aging from completed_at would
        # put the reader's cliff AFTER gc()'s, and every absence in that window
        # would read as a confident `missing` for a row that was merely reaped.
        # started_at is always <= the write time, so the reader's cliff lands
        # at or before gc()'s and the ambiguous window degrades to the
        # inconclusive `expired` — the fail-safe direction.
        reference_iso = execution['started_at']
        try:
            reference = datetime.fromisoformat(reference_iso)
            # A naive journal timestamp is UTC, the convention every other
            # reader of this column already applies (throughput.py,
            # summary_pool.py::_assume_utc). Normalising INSIDE the guard keeps
            # the docstring's promise that every failure here degrades to
            # run_unknown: a residual mixed-awareness comparison raises
            # TypeError, which a read-only presence check must not propagate.
            if reference.tzinfo is None:
                reference = reference.replace(tzinfo=UTC)
            expired = reference + timedelta(days=CYCLE_SUMMARY_TTL_DAYS) < now
        except (TypeError, ValueError):
            logger.warning(
                'get_cycle_summary_presence: could not age run timestamp %r '
                'for run_id=%s stage=%s in project=%s; cannot age the absence',
                reference_iso,
                run_id,
                stage,
                project_id,
                extra={'project_id': project_id, 'run_id': run_id, 'stage': stage},
            )
            return 'run_unknown', None, run_status
        if expired:
            return 'expired', None, run_status
        return 'missing', True, run_status

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    #: How many child ids :meth:`delete_memory` lists in one scroll.
    #:
    #: The refusal message has to be READABLE — an unbounded listing of a
    #: pathological fan-out would produce an error string no agent or
    #: operator can act on, and the scroll fetches full payloads.  When the
    #: live count exceeds what the scroll returned, the listing is marked
    #: ``truncated`` ("at least N") rather than silently reading as
    #: exhaustive.  A CASCADE is not bounded by this: it re-scrolls until a
    #: pass yields no unvisited children.
    _CHILD_SCAN_LIMIT = 100

    async def _count_children(self, memory_id: str, *, project_id: str) -> int:
        """Live count of records whose ``metadata.parent_id`` is *memory_id*.

        The cheap exact primitive (Qdrant's count API), read fresh at every
        call — INV-3: corroborate against the store, never against
        remembered state.  A child can be written between two deletes, so a
        gate trusting a cached "childless" answer would be checking history.
        """
        return await self.count_memories_by_metadata(
            project_id, {'parent_id': memory_id}
        )

    async def _list_children(self, memory_id: str, *, project_id: str) -> list[str]:
        """Ids of *memory_id*'s children, bounded by ``_CHILD_SCAN_LIMIT``."""
        rows = await self.get_memories_by_metadata(
            project_id, {'parent_id': memory_id}, limit=self._CHILD_SCAN_LIMIT
        )
        return [row['id'] for row in rows]

    async def list_descendant_ids(
        self, memory_id: str, *, project_id: str
    ) -> DescendantScan:
        """Every descendant of *memory_id*, deepest-first — WITHOUT deleting.

        The read-only twin of :meth:`_cascade_delete_children`: same
        primitives (:meth:`_count_children` / :meth:`_list_children`), same
        visited-set termination for self-parent records and cycles, same
        deepest-first order, no new backend call and no second tree-walk
        (INV-5).  The enumeration a caller GATES on and the traversal the
        cascade PERFORMS therefore cannot disagree about the shape of the
        tree — a disagreement would mean checking one set and destroying
        another.

        Public and side-effect-free on purpose.  The citation-repoint gate
        lives at the MCP tool layer, which needs to ask "what would this
        cascade destroy?" *before* anything is destroyed; a hook that
        mutated would turn look-before-you-leap into the leap.

        ONE deliberate divergence from the cascade, surfaced as data rather
        than hidden: ``truncated``.  ``_cascade_delete_children`` re-scrolls
        past ``_CHILD_SCAN_LIMIT`` only because DELETING a page is what
        makes the next one visible; a non-mutating walk has no such lever,
        so a fan-out wider than the bound genuinely cannot be fully seen
        here.  Do not "fix" this by copying the cascade's ``while`` loop
        into this context — it would spin on the same page forever.  Say so
        instead, and let the caller refuse.

        Returns:
            DescendantScan: ``ids`` deepest-first (the order the cascade
            would destroy them in), excluding *memory_id* itself; and
            ``truncated``, true when any visited node reported more children
            than the bounded scroll returned.
        """
        # Seeded with the target so a record that is its own parent, or a
        # cycle leading back to the target, terminates instead of recursing.
        visited = {memory_id}
        ordered: list[str] = []
        truncated = False

        async def walk(node: str) -> None:
            nonlocal truncated
            # Count first, scroll only on a non-zero count — the same cheap
            # ordering the refusal gate uses, so a leaf costs one exact
            # count and no payload fetch.
            count = await self._count_children(node, project_id=project_id)
            if not count:
                return
            children = await self._list_children(node, project_id=project_id)
            if len(children) < count:
                truncated = True
            for child in children:
                if child in visited:
                    continue
                visited.add(child)
                await walk(child)
                # Appended AFTER its own subtree: post-order is what makes
                # the listing deepest-first.
                ordered.append(child)

        await walk(memory_id)
        return DescendantScan(ids=ordered, truncated=truncated)

    async def list_child_ids(
        self, memory_id: str, *, project_id: str
    ) -> DescendantScan:
        """*memory_id*'s DIRECT children — one level deep, WITHOUT deleting.

        Deliberately not :meth:`list_descendant_ids`' transitive post-order
        walk.  The consolidate op re-points a victim's immediate children
        onto the new canonical and then deletes only that victim; its
        grandchildren keep a living parent throughout and are never touched.
        Enumerating them here would invite reparenting records whose own
        parent is still alive — a pointer rewrite nothing asked for.

        Public and side-effect-free for the same reason
        :meth:`refuse_if_children` is: the tool layer has to pre-flight
        "what would I have to reparent?" BEFORE the destructive part of the
        operation starts.

        Built from the same :meth:`_count_children` / :meth:`_list_children`
        primitives as every other child read (INV-5) — no new scroll — so
        the count-then-scroll ordering, the ``_CHILD_SCAN_LIMIT`` bound and
        the truncation semantics keep exactly one home.  Count first: the
        count is exact and cheap while the scroll fetches full payloads, and
        a childless victim (the common case) must not pay for a listing
        with nothing in it.

        Returns:
            DescendantScan: ``ids`` in scroll order, bounded by
            ``_CHILD_SCAN_LIMIT``; and ``truncated``, true when the live
            count exceeds what the scroll returned — the bound above, or a
            concurrent write landing between the two reads.  A caller that
            reparents a truncated listing and then deletes the parent
            silently orphans everything it could not see, so the
            disagreement is carried as data rather than reconciled toward
            the smaller answer.
        """
        count = await self._count_children(memory_id, project_id=project_id)
        if not count:
            return DescendantScan(ids=[], truncated=False)
        ids = await self._list_children(memory_id, project_id=project_id)
        return DescendantScan(ids=ids, truncated=len(ids) < count)

    async def refuse_if_children(self, memory_id: str, *, project_id: str) -> None:
        """Raise ``ParentHasChildrenError`` if *memory_id* still has children.

        PUBLIC and side-effect-free (it either raises or returns), for the
        same reason :meth:`list_descendant_ids` is: the MCP tool layer needs
        to ask "would this delete be refused?" BEFORE it runs the citation
        gate, whose repoint pass mutates live task metadata.  Without that
        pre-flight a delete of a cited PARENT rewrote every citation to the
        replacement and only then hit this refusal — mutation left behind by
        an operation that reported failure, and the exact asymmetry the
        cascade path avoids by enumerating before it gates.  Exposing the
        one gate (rather than a count the caller re-wraps in its own error)
        keeps the refusal's construction — ids, count, ``truncated``,
        registry pointer — with exactly one home (INV-5).

        Count FIRST, scroll only on a non-zero count: the count is exact and
        cheap while the scroll fetches full payloads, and ``delete_memory``
        has six in-repo recon callers (including bulk pool GC) that would
        otherwise pay for a listing nobody reads.

        A scroll returning FEWER ids than the count — the bound above, or a
        concurrent write between the two reads — still refuses, marked
        ``truncated``.  Downgrading a disagreement to "no children" would be
        precisely the silent orphan this gate exists to prevent; presenting
        a partial list as exhaustive would understate it.
        """
        child_count = await self._count_children(memory_id, project_id=project_id)
        if child_count == 0:
            return
        child_ids = await self._list_children(memory_id, project_id=project_id)
        raise ParentHasChildrenError(
            parent_id=memory_id,
            child_ids=child_ids,
            truncated=len(child_ids) < child_count,
        )

    async def _cascade_delete_children(
        self,
        memory_id: str,
        *,
        project_id: str,
        agent_id: str | None,
        session_id: str | None,
        causation_id: str | None,
        _source: str,
        visited: set[str] | None,
    ) -> list[str]:
        """Delete *memory_id*'s subtree, depth-first, and return EVERY id it took.

        The return value is the whole destroyed set — grandchildren
        included, deepest-first — not just the direct children.  It is what
        the caller reports as ``cascaded_child_ids`` on the result, the
        journal row and the ``memory_deleted`` event, and an MCP caller
        never sees the server's journal: naming only the direct children
        would tell them a SMALLER set was destroyed than actually was, and
        leave them to reconstruct the rest from a log they cannot read.

        CHILDREN FIRST, parent last — the caller deletes the parent only
        after this returns.  Parent-first would re-open precisely the orphan
        window this gate closes: a crash between the two leaves live
        children pointing at a dead uuid, still recognised as children,
        still suppressed from grouped search, content unreachable while
        remaining in Qdrant.  Children-first fails safe: the surviving state
        is "parent alive, some children gone", which the refusal gate still
        protects and an operator can retry.

        Each child is deleted by RE-ENTERING :meth:`delete_memory` rather
        than by a local ``mem0.delete`` loop, so every child gets its own
        write-journal row, its own reconciliation event and its own child
        gate for free — no second, unguarded delete implementation to drift
        (INV-5).

        The ``await`` loop is SEQUENTIAL on purpose: an ``asyncio.gather``
        would destroy the ordering the contract depends on (and trip the
        repo's gather-convention guard).

        *visited* terminates self-parent records and parent cycles: it is
        seeded with the parent id and carries every id the chain has
        committed to deleting, so a cycle's second visit is filtered out
        instead of recursing.  The loop re-scrolls until a pass yields
        nothing unvisited, so a fan-out wider than ``_CHILD_SCAN_LIMIT`` is
        fully covered — the id LISTING is bounded, the cascade is not.
        :meth:`list_descendant_ids` walks the same tree read-only and
        therefore CANNOT re-scroll like this (deleting a page is what makes
        the next one visible), which is why it reports ``truncated`` where
        this loop simply keeps going.

        Then CORROBORATE (INV-3, after acting): re-count the children and
        raise rather than delete the parent if any survived.  Survivors are
        measured against the ENCLOSING frames' in-flight set only, never
        against the ids this frame just deleted — otherwise a child whose
        delete silently did not take would be filtered out as "already
        handled", which is exactly the partial-failure this re-read exists
        to catch.  Without it the operation reports success while leaving
        an orphan behind.
        """
        # Records an ENCLOSING frame is already committed to deleting. They
        # are excluded from the corroboration below — an ancestor still in
        # flight is not an orphan-to-be. Ids THIS frame deletes are
        # deliberately NOT added here, so a delete that silently did not
        # take resurfaces as a survivor instead of being explained away.
        in_flight = set(visited) if visited else set()
        in_flight.add(memory_id)
        visited = set(in_flight)
        deleted: list[str] = []

        while await self._count_children(memory_id, project_id=project_id):
            child_ids = await self._list_children(memory_id, project_id=project_id)
            fresh = [cid for cid in child_ids if cid not in visited]
            if not fresh:
                break
            for child_id in fresh:
                visited.add(child_id)
                child_result = await self.delete_memory(
                    memory_id=child_id,
                    store='mem0',
                    project_id=project_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    causation_id=causation_id,
                    _source=_source,
                    cascade=True,
                    _visited=visited,
                    _cascade_parent=memory_id,
                )
                # The child's OWN subtree went first, so its ids precede it
                # here — the same deepest-first order the deletes actually
                # ran in. Dropping this frame's return value would report
                # A→B→C as having destroyed only B. A child that vanished
                # before its own delete (MemoryNotFound) was not destroyed by
                # this cascade, so it is not reported; one that genuinely
                # survived is still caught by the re-count below.
                if child_result.get('status') == 'deleted':
                    deleted.extend(child_result.get('cascaded_child_ids') or [])
                    deleted.append(child_id)

        if await self._count_children(memory_id, project_id=project_id):
            survivors = [
                cid
                for cid in await self._list_children(
                    memory_id, project_id=project_id
                )
                if cid not in in_flight
            ]
            if survivors:
                raise ParentHasChildrenError(
                    parent_id=memory_id, child_ids=survivors
                )

        return deleted

    async def memory_exists(
        self, memory_id: str, *, store: SourceStore, project_id: str
    ) -> bool:
        """Whether *memory_id* resolves in *store*; a read failure propagates.

        Only a definite miss answers False, so an unknown (a ``TimeoutError``
        included) is never mistaken for an absent record.

        PUBLIC and side-effect-free for the reason :meth:`refuse_if_children`
        is: the MCP tool layer settles the target's existence BEFORE its
        citation passes mutate task metadata, since the refusal below in
        :meth:`delete_memory` fires only after them.
        """
        if store == SourceStore.mem0:
            return await self.get_memory_by_id(project_id, memory_id) is not None
        try:
            await self.graphiti.get_edge_text(memory_id, group_id=project_id)
        except EdgeNotFoundError:
            return False
        return True

    async def delete_memory(
        self,
        memory_id: str,
        store: str,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
        *,
        cascade: bool = False,
        _visited: set[str] | None = None,
        _cascade_parent: str | None = None,
    ) -> dict:
        """Delete a memory from the specified store.

        REFUSES to orphan children (task 3197, leaf δ; PRD V3's lifecycle
        contract — "no operation may silently orphan a child or dangle a
        pointer it could have seen").  Deleting a Mem0 record that other
        records point at via ``metadata.parent_id`` raises
        :class:`~fused_memory.memory_metadata.ParentHasChildrenError`
        listing the child ids, BEFORE any backend call, journal row or
        reconciliation event — so a refused delete leaves nothing claiming a
        deletion happened.  The caller's explicit way out is
        ``cascade=True``.

        The gate is UNCONDITIONAL — deliberately not behind
        ``memory_metadata.enforce``, unlike the V1 shape checks.  It is a
        lifecycle safety gate, not a vocabulary check: behind a default-off
        flag the orphan hole would stay open exactly as long as the flag
        stayed off, i.e. the machinery would ship and none of the
        protection.  Shipping it on is safe because leaf α measured
        ``metadata.parent_id`` at zero live corpus footprint — there are no
        existing children, so no live delete (including the six in-repo
        recon callers) can regress.

        The child check is a LIVE re-read per INV-3, never cached state, and
        it is charged only where the relationship can exist: ``parent_id``
        is a Mem0 payload key, so the graphiti arm keeps its current
        zero-extra-round-trip cost.  On the common childless path the cost
        is ONE exact Qdrant count and ZERO scrolls; the payload scroll is
        paid only when there is something to list, because the error
        contract needs the child *ids* and a count cannot supply them.

        ``cascade=True`` is the caller's explicit opt-in: it deletes the
        CHILDREN FIRST and the parent last, then re-checks.  See
        :meth:`_cascade_delete_children`.  The result's
        ``cascaded_child_ids`` — and the journal row and ``memory_deleted``
        event that carry it — name EVERY record the cascade destroyed,
        grandchildren included, deepest-first.  ``cascade`` is Mem0-only:
        ``store='graphiti'`` with ``cascade=True`` raises ``ValueError``
        rather than performing a silent plain delete (see below).

        ``memory_id`` is validated for SHAPE ONLY: it must be a canonical
        36-character UUID. A truncated id (e.g. an 8-char hex prefix lifted out
        of a search-result snippet) raises rather than silently no-opping —
        both backends treat a miss as "already deleted", so without this guard
        such a call got a confirming ``{'status': 'deleted'}`` envelope, a
        ``success=True`` journal entry and a ``memory_deleted`` event while
        nothing was removed.

        EXISTENCE IS CHECKED next, in both stores, for the same backend reason:
        a well-formed UUID that resolves to nothing (a stale id from an old
        report, a survivor of an earlier consolidation) RETURNS
        ``MemoryNotFound`` and leaves no backend call, journal row or event. It
        returns rather than raises because every internal and script caller
        treats "did not raise" as success, and some delete one id twice by
        design. A raised read propagates, because an unknown is not a miss.
        ``GraphitiBackend.remove_edge`` stays idempotent for its other callers;
        the Graphiti read is ``get_edge_text``. In the mem0 arm the read runs
        before the child gate, so a ``cascade=True`` aimed at a missing parent
        destroys NOTHING: children still carrying its dead ``parent_id`` are
        not swept up. They are live records and the correct referents of
        whatever cites them; deleting them is a separate, explicit call.

        Both guards sit above the store branch so ONE check covers both the
        Graphiti and Mem0 paths, and above the journal write and event emission
        so a rejected delete leaves no false audit trail. The shape guard sits
        BELOW ``SourceStore(store)`` so a call that is wrong in both ways reports the
        bad store first — the same store-then-shape precedence the MCP boundary
        gives agents, rather than the inverse for internal callers.

        Raises:
            ParentHasChildrenError: the target still has children and
                ``cascade`` was not requested — or a child SURVIVED a
                requested cascade, in which case the parent is left in
                place too.
            ValueError: ``cascade=True`` was combined with a non-Mem0
                store, which no store branch can honour.
        """
        scope = Scope(project_id=project_id)
        source = SourceStore(store)
        # `cascade` is MEM0-ONLY, and an unhonourable request is refused
        # rather than dropped. The graphiti arm has no `metadata.parent_id`
        # to recurse on, so tolerating the flag there meant a plain delete
        # returning a bare {'status': 'deleted'} — while the `memory_deleted`
        # event still carried `cascade: True` with an empty child list,
        # recording a cascade as requested-and-satisfied when nothing
        # recursive ever ran. Refusing keeps the audit trail unable to lie
        # (loud-over-silent-degradation).
        #
        # Placed with the store check and BEFORE `require_full_uuid` so this
        # layer and the MCP boundary agree on precedence: store validity,
        # then store/cascade compatibility, then id shape.
        if cascade and source != SourceStore.mem0:
            raise ValueError(
                f'cascade=True is not supported for store={store!r}: parent/child '
                'links are the Mem0 payload key metadata.parent_id, so a '
                f'{store} record has no children to cascade to. Retry without '
                'cascade if a plain delete of this record is what was meant.'
            )
        require_full_uuid(memory_id, field_name='memory_id')
        if not await self.memory_exists(memory_id, store=source, project_id=project_id):
            return memory_not_found(store, memory_id, project_id, nothing_was='deleted')

        # Child gate — BEFORE the backend call, the journal row and the
        # event, so a refused delete leaves no trace claiming a deletion.
        # `parent_id` is a Mem0 payload key, which is why only the mem0
        # store is gated.
        cascaded_child_ids: list[str] = []
        if source == SourceStore.mem0:
            if cascade:
                cascaded_child_ids = await self._cascade_delete_children(
                    memory_id,
                    project_id=project_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    causation_id=causation_id,
                    _source=_source,
                    visited=_visited,
                )
            else:
                await self.refuse_if_children(memory_id, project_id=project_id)

        params = {
            'memory_id': memory_id,
            'store': store,
            'cascade': cascade,
            # Whose cascade took this record. Without it a cascaded
            # delete is indistinguishable from a direct one in the
            # journal, and the PRD's "children deleted too,
            # journalled" signal is only half legible.
            'cascade_parent_id': _cascade_parent,
        }
        async with self._journaled_op(
            'delete_memory', params, source=_source, project_id=project_id,
            agent_id=agent_id, session_id=session_id, causation_id=causation_id,
        ) as op:
            if source == SourceStore.graphiti:
                await self._journaled_backend_call(
                    write_op_id=op.write_op_id,
                    causation_id=causation_id,
                    backend='graphiti',
                    operation='remove_edge',
                    payload={'memory_id': memory_id},
                    coro=self.graphiti.remove_edge(memory_id, group_id=project_id),
                )
                result = {'status': 'deleted', 'store': 'graphiti', 'id': memory_id}
            else:
                del_result = await self._journaled_backend_call(
                    write_op_id=op.write_op_id,
                    causation_id=causation_id,
                    backend='mem0',
                    operation='delete',
                    payload={'memory_id': memory_id},
                    coro=self.mem0.delete(memory_id, scope),
                )
                result = {'status': 'deleted', 'store': 'mem0', 'id': memory_id, **del_result}
                if cascaded_child_ids:
                    result['cascaded_child_ids'] = cascaded_child_ids
            op.result_summary = result

        await self._emit_event(ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=EventType.memory_deleted,
            source=EventSource.agent,
            project_id=project_id,
            timestamp=datetime.now(UTC),
            payload={
                'memory_id': memory_id,
                'store': store,
                'cascade': cascade,
                'cascade_parent_id': _cascade_parent,
                'cascaded_child_ids': cascaded_child_ids,
            },
        ))

        return result

    def _record_content_amend(self, project_id: str, agent_id: str | None) -> None:
        """Count one in-place content amendment; escalate on a burst (INV-4).

        Post-write and never blocking: this is a monitoring alarm, not a rate
        limiter. Crossing the threshold must not reject the write that crossed
        it, or a legitimate large consolidation cycle would fail mid-run over
        its own success count.

        Counts the CONTENT arm only. A metadata patch is cheap to notice and
        cheap to correct; counting patches would drown the signal that a silent
        content-rewrite loop is running.

        One counter per ``(agent_id, project_id)``. Two independently-busy
        agents cannot sum into a false alarm, and one agent's amendments in
        another project cannot inflate the count filed into this project's
        queue, so the number is reproducible from this project's own journal
        rows. Recon stage ids (``recon-stage-<stage>``) are project-independent,
        which is why the project is part of the key. The threshold and window
        are read LIVE off the shared config and passed into ``record()`` per
        call — captured once, they would make both green-tier leaves
        restart-only in disguise.
        """
        label = agent_id or '<unattributed>'
        cfg = getattr(self.config, 'mem0_update', None)
        threshold = getattr(cfg, 'storm_threshold', None)
        window_seconds = getattr(cfg, 'storm_window_seconds', None)
        if not isinstance(threshold, int) or not isinstance(window_seconds, int | float):
            return

        # agent_id is caller-supplied and unbounded; KeyedStormCounters sweeps
        # the dormant ones on every record.
        storm = self._mem0_update_storm_counters.record(
            label,
            project_id,
            threshold=threshold,
            window_seconds=float(window_seconds),
            now=self._mem0_update_storm_time_provider(),
        )
        if storm is None:
            return

        # Never let the alarm's own failure reach the caller: the write already
        # landed, and turning a completed amendment into an exception would be
        # strictly worse than losing the signal. The escalator is itself
        # never-raise; this is the belt to its braces.
        try:
            self._mem0_update_storm_escalator.report_storm(
                project_id=project_id,
                agent_id=label,
                count=storm['count'],
                threshold=storm['threshold'],
                window_seconds=storm['window_seconds'],
            )
        except Exception:
            logger.exception(
                'update_memory storm escalation failed for agent %r in project %r '
                '(count=%s); the amendment itself succeeded',
                label, project_id, storm['count'],
            )

    @staticmethod
    def _apply_metadata_delta(
        existing_custom: dict[str, Any],
        *,
        metadata_patch: dict | None,
        metadata_delete_keys: list[str] | None,
        metadata_mode: str,
    ) -> dict[str, Any]:
        """Apply an ``update_memory`` metadata delta to a record's CUSTOM subset.

        The single home for merge / replace / delete semantics (task 3088). Both
        the metadata-only routes and the combined content+metadata fold call
        this, so a caller gets the same resulting metadata whether or not it
        also amended the content — semantics that drifted between the two arms
        would be invisible to any test that exercised only one of them (INV-5).

        *existing_custom* is the mem0-owned-key-stripped subset from
        :func:`split_managed_metadata`; mem0-owned keys never reach here, which
        is why nothing below has to defend against clobbering them.

        ``metadata_mode='replace'`` replaces the custom subset with exactly what
        *metadata_patch* supplies, PLUS any ``_FUSED_MEMORY_OWNED_METADATA_KEYS``
        carried over from *existing_custom* — never the whole Qdrant payload.
        The carry-through is what stops a routine re-tag from silently evicting
        the record from every category-scoped search (``category`` is a Qdrant
        payload filter, so losing it has no symptom at all); a *metadata_patch*
        that names the key explicitly still wins, so deliberate
        re-categorization needs no special case. Deletions apply after the
        merge. Returns a fresh dict; the input is not mutated.
        """
        if metadata_mode == 'replace':
            # Seed with the protected subset rather than {}: replace still means
            # replace for ordinary custom keys, but a key nothing restores must
            # not be destroyable by omission.
            new_custom = {
                k: v for k, v in existing_custom.items()
                if k in _FUSED_MEMORY_OWNED_METADATA_KEYS
            }
        else:
            new_custom = dict(existing_custom)
        new_custom.update(metadata_patch or {})
        for key in metadata_delete_keys or ():
            new_custom.pop(key, None)
        return new_custom

    async def update_memory(
        self,
        memory_id: str,
        project_id: str = 'main',
        content: str | None = None,
        metadata_patch: dict | None = None,
        metadata_delete_keys: list[str] | None = None,
        metadata_mode: str = 'merge',
        reason: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        emit_event: bool = False,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Amend a Mem0 record's content and/or patch its metadata IN PLACE.

        Task 3088; contract in ``plans/mem0-in-place-update-decision.md`` §3.
        The Qdrant point id is preserved, so the record keeps its identity and
        every reference to it stays valid — which is the whole point, and also
        why the tool sits behind an authorization gate and a storm alarm: an
        in-place amendment is invisible to every downstream reader.

        Argument validation (arm presence, reserved-key rejection, contradictory
        key lists, ``metadata_mode`` values) belongs to the MCP tool layer, which
        fails those loud before dispatching here — mirroring how ``update_edge``
        splits its boundary checks from its write path.

        METADATA VOCABULARY is the exception, and belongs HERE (task 3523).  A
        patch runs :func:`_apply_memory_metadata_validation` at this seam, the
        same one ``add_memory`` and ``add_system_record`` use, for the reason
        PRD D8 pins enforcement at the service layer: a tools-layer validator
        leaks past every additional write path, and this was the third one.
        Placed after the §5(c) existence check and before every journaled
        backend call, so a rejection cannot leave a journal row, a partial
        write, or a pending mem0 intent behind.

        Two properties of that check are deliberate and easy to "simplify" away:

        * It is DELTA-scoped — only violations and ``canonical`` claims NEW
          relative to the record's pre-image are judged.  Amending a record
          never re-validates the record.  See ``baseline`` on the seam.
        * A CONTENT-ONLY amend does not run it at all.  Such a write leaves the
          metadata byte-identical, so there is nothing it is responsible for.
          That reason stands unaided; the consequence of getting it wrong is
          that a legacy record's TEXT would become uncorrectable under
          ``enforce`` because of metadata the amend never touched.

        Returns the ``{'status': 'updated', 'store': 'mem0', 'id': memory_id,
        ...}`` envelope on success, or a structured ``{'error_type': ...}``
        rejection. The id is echoed so a caller can assert identity stability
        straight from the response instead of re-fetching.

        A vocabulary rejection is the one outcome that does NOT use that
        envelope: :class:`MemoryMetadataValidationError` and
        :class:`CanonicalUniquenessViolation` PROPAGATE from here, exactly as
        they do from ``add_memory``.  PRD V1 keeps the two deliberately
        distinguishable at an ``except`` (neither subclasses the other), and
        flattening them into ``error_type`` strings at this layer would discard
        their structured fields — the incumbent id a caller needs in order to
        act.  The MCP tool above converts every exception to an
        ``{'error', 'error_type'}`` envelope via ``@mcp_tool_errors()``, and
        does so identically for all three write paths.

        *emit_event* forces a ``memory_updated`` event on a metadata-only route,
        which is otherwise silent (a patch leaves the record saying the same
        thing). It is deliberately INTERNAL: no MCP-level argument surfaces it
        in this ship, because no concrete consumer needs it yet and an
        unexercised knob on the event channel is one more thing to get wrong.
        A content amend always emits, flag or not.
        """
        # Journal params: truncated copies for the audit row only. The full
        # values go to the backend — same convention as update_edge's fact.
        params: dict[str, Any] = {'memory_id': memory_id, 'metadata_mode': metadata_mode}
        if content is not None:
            params['content'] = content[:200]
        if metadata_patch:
            params['metadata_patch'] = metadata_patch
        if metadata_delete_keys:
            params['metadata_delete_keys'] = list(metadata_delete_keys)
        if reason:
            params['reason'] = reason[:200]

        # §5(c) read leg — runs FIRST, in EVERY arm, before any write.
        #
        # Not merely a convenience read for the metadata-reforwarding dance: it
        # is the existence check. Qdrant's set_payload/delete_payload return
        # acknowledged/completed for an UNKNOWN point id rather than an error,
        # so the metadata-only fast paths would otherwise emit a success
        # envelope AND a journal row for a write that touched nothing.
        #
        # A TimeoutError from here PROPAGATES untouched — the uniform posture
        # of every Mem0Backend read since task 5265, get() included. That is
        # what keeps "genuinely absent" distinguishable from "backend timed
        # out"; catching both into one MemoryNotFound outcome would throw that
        # distinction away at the one layer that still has it.
        existing = await self.get_memory_by_id(project_id=project_id, memory_id=memory_id)
        if existing is None:
            return memory_not_found('mem0', memory_id, project_id, nothing_was='updated')

        # The FULL raw Qdrant payload — mem0-owned keys and custom provenance
        # keys alike. Copied so the arms below can compute a delta against it
        # without mutating the value the read leg returned.
        existing_payload: dict[str, Any] = dict(existing.get('metadata') or {})
        managed, existing_custom = split_managed_metadata(existing_payload)

        # ONE delta computation, consumed by the two routes that must construct
        # a full metadata dict themselves: the content arm's ``mem0.update``
        # (whose backend starts from a FRESH payload) and the metadata-only
        # ``overwrite_payload`` route. Sharing it is what keeps merge / replace
        # / delete semantics from drifting between the combined path and the
        # metadata-only path — a caller must get the same resulting metadata
        # whether or not it also amended the content.
        #
        # The set_payload / delete_payload fast paths read it for VALUES only
        # (task 3523 — so the seam's `supersedes` scalar→list normalization is
        # not lost on this route), never for merge / delete SEMANTICS: they
        # still name only the patch keys / key list and let Qdrant apply the
        # merge and the delete SERVER-side, which is the entire reason those
        # routes can skip a read-modify-write. So the INV-5 single-home claim is
        # narrower than "every arm calls _apply_metadata_delta": merge and
        # delete semantics have two implementations that have to agree — this
        # one and Qdrant's primitives. ``TestMetadataFastPathEquivalence`` pins
        # that agreement, so a new rule added here (a second protected key,
        # say) fails a test instead of silently splitting the routes apart.
        new_custom = self._apply_metadata_delta(
            existing_custom,
            metadata_patch=metadata_patch,
            metadata_delete_keys=metadata_delete_keys,
            metadata_mode=metadata_mode,
        )

        # Mem0 metadata vocabulary validation on the THIRD write path (task
        # 3523). PRD D8/§2 pin enforcement at this seam precisely because a
        # second write path leaks past a tools-layer validator; update_memory
        # is a third one and reproduced exactly that leak.
        #
        # Placement mirrors add_memory's (see the note at its call site):
        # AFTER the §5(c) read leg's existence check and the delta, so the
        # EFFECTIVE post-patch custom subset is what gets judged; BEFORE
        # `scope` and every _journaled_backend_call below, so a rejection can
        # never leave a journal row or a half-applied patch behind.
        #
        # GATED ON A METADATA DELTA EXISTING. A content-only amend leaves the
        # record's metadata byte-identical, so this write is responsible for
        # none of it; validating it anyway would be corpus re-validation by
        # another name. That first-principles reason is the whole
        # justification and stands unaided — do not prop it up with a named
        # repair sweep: no in-repo sweep drives this arm (grepped — the only
        # callers of MemoryService.update_memory are the MCP tool and
        # scripts/retro_stamp_topics.py, and the latter never amends
        # content). The consequence of getting it wrong is nonetheless real:
        # under `enforce` a legacy record's TEXT would become uncorrectable
        # because of unrelated legacy metadata, and `enforce` would quietly
        # restate from "rejects WRITES" to "re-validates the corpus", the
        # model task 3626's flip measurement depends on. It also keeps the
        # seam's cost off the one arm that already pays for a re-embed.
        if metadata_patch or metadata_delete_keys:
            await _apply_memory_metadata_validation(
                new_custom,
                project_id=project_id,
                agent_id=agent_id,
                config=self.config.memory_metadata,
                storm_detector=self._metadata_storm_detector,
                taskmaster=self.config.taskmaster,
                # `True` unconditionally (task 3508), as in add_system_record:
                # this amends a record that already lives in Mem0 and never
                # routes to Graphiti, and `category` in a patch is a metadata
                # TAG. Testing the patched category would wrongly refuse
                # canonical patches on Graphiti-tagged Mem0 records.
                reaches_mem0=True,
                parent_lookup=self.get_memory_by_id,
                count_canonical=self.count_memories_by_metadata,
                find_canonical=self.get_memories_by_metadata,
                # The record's PRE-IMAGE, free from the §5(c) read leg above.
                # Only violations NEW relative to it are this write's problem.
                baseline=existing_custom,
            )

        scope = Scope(project_id=project_id)

        if content is not None:
            # Journal the PRIOR text beside the new one, so the audit row is a
            # genuine before/after rather than a record of what the text was
            # rewritten TO. The read leg above already fetched it, so this costs
            # nothing; without it the storm escalation's "inspect the affected
            # records" instruction sends an operator to a journal with nothing
            # to diff against, which is exactly the forensic evidence a
            # silent-rewrite alarm exists to make reachable. Truncated at 200
            # like `content`, same convention update_edge uses for `fact`.
            params['content_before'] = (existing.get('content') or '')[:200]

        async with self._journaled_op(
            'update_memory', params, source=_source, project_id=project_id,
            agent_id=agent_id, session_id=session_id, causation_id=causation_id,
        ) as op:
            if content is not None:
                # Content-amend arm, folding in any metadata delta rather than
                # issuing a second write for it — a combined call must never leave
                # the record carrying new content with stale metadata.
                #
                # Forward ONLY the custom subset as metadata=: mem0's
                # _update_memory starts a FRESH payload from deepcopy(metadata) and
                # re-attaches just its own nine keys, so anything custom that is not
                # forwarded here is destroyed. This is the read-modify-forward dance
                # tag_cgl_eta_rehome_scope.apply_tags already had to solve; the
                # mem0-owned keys are deliberately NOT forwarded because mem0
                # restores or recomputes each of them itself.
                result_data = await self._journaled_backend_call(
                    write_op_id=op.write_op_id,
                    causation_id=causation_id,
                    backend='mem0',
                    operation='update_memory',
                    payload=params,
                    coro=self.mem0.update(
                        memory_id, content, scope, metadata=new_custom,
                    ),
                )
                result: dict[str, Any] = {
                    'status': 'updated',
                    'store': 'mem0',
                    'id': memory_id,
                    'content_amended': True,
                    'metadata_patched': bool(metadata_patch or metadata_delete_keys),
                }
                if isinstance(result_data, dict):
                    result.update(result_data)
                    # Re-stamp the envelope keys the backend response must not be
                    # able to overwrite — 'id' above all, since the whole contract
                    # is that the caller can read identity stability off it.
                    result['status'] = 'updated'
                    result['store'] = 'mem0'
                    result['id'] = memory_id
            else:
                # Metadata-only arm — §5(b)'s decision table. Deliberately routes
                # AROUND mem0's Memory.update, which would re-embed the content,
                # rewrite updated_at and append a history row for what may be a
                # purely cosmetic tag.
                #
                # The three primitives are not interchangeable: set_payload and
                # delete_payload are native PARTIAL operations, so the new payload
                # need not be computed from the old one; overwrite_payload replaces
                # the ENTIRE point payload and therefore requires the mem0-owned
                # subset re-attached underneath, or the point loses its own
                # data/hash/created_at and becomes unreadable by mem0's get/search.
                wants_replace = metadata_mode == 'replace'
                if (metadata_patch and metadata_delete_keys) or wants_replace:
                    # One read-modify-overwrite_payload write. Chosen over
                    # set_payload-then-delete_payload because two round-trips have
                    # no ordering guarantee, no atomicity and no rollback: a failed
                    # second call leaves the record half-patched while the journal
                    # row claims the whole edit landed.
                    #
                    # overwrite_payload replaces the ENTIRE point payload, so the
                    # mem0-owned subset rides along underneath — omit it and the
                    # point loses its own data/hash/created_at and stops being
                    # readable by mem0's own get/search.
                    new_payload = {**managed, **new_custom}
                    operation = 'update_memory_overwrite_payload'
                    coro = self.mem0.overwrite_payload(memory_id, new_payload, scope)
                elif metadata_patch:
                    # Qdrant merges server-side, so unlisted pre-existing keys
                    # survive without this layer reconstructing the whole payload.
                    #
                    # The VALIDATED values for the patch keys, not the raw patch
                    # (task 3523): the vocabulary seam normalizes in place —
                    # `supersedes` scalar→list, PRD D2 — and writing the raw patch
                    # here would persist the legacy scalar on this route while the
                    # overwrite and content arms persisted a list. Restricted to
                    # the patch keys, so the fast path keeps its whole point:
                    # Qdrant still merges server-side and no pre-image key the
                    # caller did not name is rewritten.
                    #
                    # UNFILTERED on purpose, and LOUD if that ever stops holding.
                    # This branch is reached only for `metadata_mode == 'merge'`
                    # with no delete keys, so `_apply_metadata_delta`'s
                    # `new_custom.update(metadata_patch)` puts every patch key in
                    # and the seam only ever ASSIGNS (`meta['supersedes'] =
                    # members`), never pops — so `missing` is unreachable today.
                    # Were a future normalizer to drop a key, an `if k in
                    # new_custom` filter would silently skip it here while
                    # set_payload merged server-side and LEFT THE OLD VALUE in
                    # Qdrant, whereas the overwrite and content arms would drop
                    # it: the three-route split this whole change closed,
                    # reopened silently. Raising costs the write and names the
                    # divergence, which is the house's loud-over-silent norm; it
                    # happens before the coroutine is built, so no un-awaited
                    # coroutine is left behind, and the write_ops row records
                    # the write as failed (success=0).
                    missing = [k for k in metadata_patch if k not in new_custom]
                    if missing:
                        raise RuntimeError(
                            'update_memory: the metadata vocabulary seam removed '
                            f'patch key(s) {missing!r} from the effective metadata; '
                            'the set_payload fast path cannot express a key REMOVAL '
                            '(Qdrant merges server-side), so this write would leave '
                            'the stale value in place while the overwrite and '
                            'content arms would drop it. Route key-removing '
                            'normalization through the overwrite arm instead.'
                        )
                    operation = 'update_memory_set_payload'
                    coro = self.mem0.set_payload(
                        memory_id,
                        {k: new_custom[k] for k in metadata_patch},
                        scope,
                    )
                else:
                    operation = 'update_memory_delete_payload'
                    coro = self.mem0.delete_payload(
                        memory_id, list(metadata_delete_keys or ()), scope,
                    )

                await self._journaled_backend_call(
                    write_op_id=op.write_op_id,
                    causation_id=causation_id,
                    backend='mem0',
                    operation=operation,
                    payload=params,
                    coro=coro,
                )
                result = {
                    'status': 'updated',
                    'store': 'mem0',
                    'id': memory_id,
                    'content_amended': False,
                    'metadata_patched': True,
                }
            op.result_summary = result

        # Event on the content arm always; on a metadata-only route only when a
        # caller explicitly opts in. A metadata patch leaves the record saying
        # exactly what it said before, so there is nothing for a downstream
        # consolidator to re-read — announcing it would be noise on a channel
        # whose consumers act on changed CONTENT.
        if content is not None or emit_event:
            await self._emit_event(ReconciliationEvent(
                id=str(uuid_mod.uuid4()),
                type=EventType.memory_updated,
                source=EventSource.agent,
                project_id=project_id,
                timestamp=datetime.now(UTC),
                payload={'memory_id': memory_id, 'store': 'mem0'},
            ))

        if content is not None:
            self._record_content_amend(project_id=project_id, agent_id=agent_id)

        return result

    async def update_edge(
        self,
        edge_uuid: str,
        fact: str | None = None,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
        invalid_at: datetime | None = None,
        clear_invalid_at: bool = False,
    ) -> dict:
        """Update an existing Graphiti edge's fact text and/or invalidate it.

        At least one of ``fact``, ``invalid_at``, or ``clear_invalid_at`` must
        be supplied. Setting ``invalid_at`` marks the edge as superseded as of
        that moment (used by reconciliation to retire contradicted facts without
        destroying their audit trail). Setting ``clear_invalid_at=True`` resets
        ``invalid_at`` to ``None``, restoring the edge to active status.

        **Guard-2 verification (TOCTOU note):** when *fact* is supplied, a
        ``get_edge_text`` readback is performed after the save to confirm
        persistence. When *clear_invalid_at* is supplied, a separate
        ``get_edge_invalid_at`` readback confirms the edge was actually
        restored to active status — this is independent of the fact
        verdict, so a combined ``fact`` + ``clear_invalid_at`` call is
        ``verified`` only when *both* readbacks confirm. A pure
        ``invalid_at=<timestamp>`` supersede (no fact, no clear) is not
        readback-verified — it is the same targeted ``SET e.invalid_at``
        write the clear uses, only without a readback. There is a small
        TOCTOU window between each save and its readback — if a concurrent
        writer updates the same edge in that window (another reconciliation
        cycle, an interactive agent, or a retry) the readback may return a
        different value and ``verified`` will be ``False`` even though *our*
        save did persist.  This is a known false-negative mode; reconciliation
        is mostly single-writer per edge so it is rare in practice.
        Undercounting ``edges_updated`` (the conservative outcome) is safer
        than overcounting, so the behaviour is intentional.  Both readbacks
        (``get_edge_text`` and ``get_edge_invalid_at``) resolve their Cypher
        through the same per-``group_id`` graph object
        (``GraphitiBackend._graph_for``) that the backend's targeted
        ``invalid_at`` write uses, so read-after-write consistency for
        *our own* write is expected within that connection — the TOCTOU risk
        above is about a *different* writer racing us, not about our own
        write lagging its readback.
        """
        if fact is None and invalid_at is None and not clear_invalid_at:
            raise ValueError('update_edge requires fact, invalid_at, or clear_invalid_at to be set')

        params: dict[str, Any] = {'edge_uuid': edge_uuid}
        if fact is not None:
            # Truncated copy for journal/payload logging only.  The full fact
            # is passed to graphiti.update_edge and used for the Guard-2
            # readback comparison.  A verified=False journal entry will show
            # params['fact'] (truncated) as the 'expected' value — the actual
            # equality check was against the un-truncated string.
            params['fact'] = fact[:200]
        if invalid_at is not None:
            params['invalid_at'] = invalid_at.isoformat()
        if clear_invalid_at:
            params['clear_invalid_at'] = True

        async with self._journaled_op(
            'update_edge', params, source=_source, project_id=project_id,
            agent_id=agent_id, session_id=session_id, causation_id=causation_id,
        ) as op:
            result_data = await self._journaled_backend_call(
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                backend='graphiti',
                operation='update_edge',
                payload=params,
                coro=self.graphiti.update_edge(
                    edge_uuid, fact, group_id=project_id, invalid_at=invalid_at,
                    clear_invalid_at=clear_invalid_at,
                ),
            )
            result = {'status': 'updated', 'store': 'graphiti', **result_data}

            # Guard 2: post-write persistence verification.
            # Only when fact text was supplied — invalid_at-only updates have nothing to compare.
            if fact is not None:
                try:
                    _name, readback_fact = await self.graphiti.get_edge_text(
                        edge_uuid, group_id=project_id
                    )
                    result['verified'] = readback_fact == fact
                    if not result['verified']:
                        result['verification_error'] = (
                            f'Readback fact mismatch: expected {fact!r}, got {readback_fact!r}'
                        )
                except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as e:
                    # Log unexpected exceptions (e.g. AttributeError from a future
                    # signature change) so they remain observable in logs even
                    # though we don't re-raise — the save succeeded and must be
                    # reported; only the verification signal is lost.
                    logger.exception(
                        'update_edge verification readback failed for edge %s',
                        edge_uuid,
                        exc_info=e,
                    )
                    result['verified'] = False
                    result['verification_error'] = f'{type(e).__name__}: {e}'
            else:
                # No fact supplied — nothing to compare yet. May be revised below
                # by the clear_invalid_at readback; a pure invalid_at=<timestamp>
                # supersede (no fact, no clear) stays trivially verified here.
                result['verified'] = True

            # Guard 2b: post-write clear_invalid_at verification, independent of
            # the fact verdict above. Combines via AND — a fact+clear call is
            # verified only when both readbacks confirm.
            if clear_invalid_at:
                try:
                    readback_invalid_at = await self.graphiti.get_edge_invalid_at(
                        edge_uuid, group_id=project_id
                    )
                    cleared = readback_invalid_at is None
                    result['verified'] = bool(result.get('verified', True)) and cleared
                    if not cleared:
                        error_msg = f'invalid_at not cleared: readback={readback_invalid_at!r}'
                        existing_error = result.get('verification_error')
                        result['verification_error'] = (
                            f'{existing_error}; {error_msg}' if existing_error else error_msg
                        )
                except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as e:
                    logger.exception(
                        'update_edge clear_invalid_at verification readback failed for edge %s',
                        edge_uuid,
                        exc_info=e,
                    )
                    result['verified'] = False
                    error_msg = f'{type(e).__name__}: {e}'
                    existing_error = result.get('verification_error')
                    result['verification_error'] = (
                        f'{existing_error}; {error_msg}' if existing_error else error_msg
                    )
            op.result_summary = result

        await self._emit_event(ReconciliationEvent(
            id=str(uuid_mod.uuid4()),
            type=EventType.memory_updated,
            source=EventSource.agent,
            project_id=project_id,
            timestamp=datetime.now(UTC),
            payload={'edge_uuid': edge_uuid, 'store': 'graphiti'},
        ))

        return result

    async def reassign_edge(
        self,
        edge_uuid: str,
        new_endpoint_uuid: str,
        which_end: str,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Re-point one Graphiti edge's endpoint to a different Entity node, losslessly.

        Delegates to GraphitiBackend.reassign_edge(), which moves ONE end
        (``which_end='source'`` or ``'target'``) of the edge onto
        ``new_endpoint_uuid`` via an atomic uuid-preserving CREATE-new +
        DELETE-old, preserving the fact, fact_embedding, valid_at/invalid_at/
        expired_at, created_at, group_id, episodes, and the edge uuid, then
        refreshes the two affected endpoint summaries. Journals the operation
        and emits a memory_updated event (mirroring update_edge).

        Args:
            edge_uuid: UUID of the RELATES_TO edge to reassign.
            new_endpoint_uuid: UUID of the Entity node the endpoint moves onto.
            which_end: Which end to move — ``'source'`` or ``'target'``.
            project_id: Project scope (graph key + journal logging).
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for the journal entry.

        Returns:
            ``{'status': 'reassigned', 'store': 'graphiti', **audit}`` where
            audit is the backend's dict (uuid, which_end, old/new/unchanged
            endpoint uuids, moved, refreshed_nodes).
        """
        async with self._journaled_op(
            'reassign_edge', {
                'edge_uuid': edge_uuid,
                'new_endpoint_uuid': new_endpoint_uuid,
                'which_end': which_end,
            },
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            async with self._bounded_identity_lock(project_id):
                result = await self.graphiti.reassign_edge(
                    edge_uuid, new_endpoint_uuid, which_end=which_end, group_id=project_id,
                )
            op.result_summary = result

        # Reached only on a SUCCESSFUL reassign (a backend failure re-raises
        # out of the journaled block above, never landing here). Emit the
        # memory_updated event ONLY when the edge actually moved: a no-op
        # reassign (moved=False — the new endpoint already equals the current
        # one) changed nothing in the graph, so emitting would trigger spurious
        # downstream reconciliation for an edge that did not change. The journal
        # still records the (successful) no-op call as an accurate audit trail.
        if result.get('moved'):
            await self._emit_event(ReconciliationEvent(
                id=str(uuid_mod.uuid4()),
                type=EventType.memory_updated,
                source=EventSource.agent,
                project_id=project_id,
                timestamp=datetime.now(UTC),
                payload={'edge_uuid': edge_uuid, 'store': 'graphiti'},
            ))

        return {'status': 'reassigned', 'store': 'graphiti', **result}

    async def ensure_entity_node(
        self,
        name: str,
        *,
        project_id: str,
        summary: str = '',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Resolve an Entity node by exact name, MINTING one if none exists.

        Composes three ``backends/graphiti_client.py::GraphitiBackend``
        primitives — ``identity_lock``, ``get_nodes_by_exact_name`` and
        ``_mint_entity_node`` — under the two guards an MCP-reachable mint needs
        and the backend deliberately does not carry.

        GUARD 1 — BOUNDED IDENTITY LOCK. The pre-read and the mint run under
        ``identity_lock`` with the ``identity_lock.acquire_timeout_seconds``
        bound. On expiry ``IdentityLockBusy`` propagates, journaled as a failed
        op, and the MCP layer renders it as a refusal. The mint makes an
        embedding round trip inside the lock, so its hold time matters too.

        GUARD 2 — EXACT-NAME PRE-READ under that lock, via the read-only
        ``get_nodes_by_exact_name``. It is the mint's ONLY identity read: on 0
        matches the wrapper calls ``_mint_entity_node``, which has no resolve
        arm, so the irreversible >=2 COLLAPSE is unreachable from this tool by
        construction. The pre-read is therefore load-bearing — removing it
        would mint duplicates. 1 match short-circuits to a pure resolve with no
        backend write, and >=2 returns a structured refusal that merges NOTHING.

        The ambiguity refusal is a VALUE, not a raise, so an MCP caller gets the
        conflicting uuids an operator needs to adjudicate them.

        Args:
            name: The node name to resolve or mint. Callers are expected to have
                validated it with ``server/entity_mint_authz.py::validate_mint_name``;
                this layer does not re-parse it.
            project_id: Project scope (graph key, lock key, journal logging).
            summary: Optional summary for a newly minted node.
            agent_id: Which agent is calling (journal + storm attribution).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for the journal entry.

        Returns:
            ``{'status': 'minted'|'resolved', 'store': 'graphiti', 'uuid': str,
            'minted': bool, 'name': str}`` on success, or
            ``{'status': 'refused', 'error': str, 'error_type': str, ...}`` on a
            refusal.

        Raises:
            IdentityLockBusy: the identity lock stayed held past the bound.
        """
        async with self._journaled_op(
            'ensure_entity_node', {'name': name, 'summary': summary},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            async with self._bounded_identity_lock(project_id):
                existing = await self.graphiti.get_nodes_by_exact_name(
                    name, group_id=project_id,
                )
                if len(existing) >= 2:
                    uuids = [n.get('uuid') for n in existing]
                    result = {
                        'status': 'refused',
                        'error_type': 'EntityMintAmbiguousName',
                        'error': (
                            f'{len(existing)} Entity nodes already carry the name '
                            f'{name!r} in project {project_id!r}, so this tool '
                            'refuses to act. Collapsing them is irreversible and '
                            'is deliberately NOT done here — adjudicate the '
                            f'duplicates by hand. Conflicting uuids: {uuids!r}.'
                        ),
                        'name': name,
                        'uuids': uuids,
                    }
                    op.fail(result['error_type'])
                elif len(existing) == 1:
                    # A pure resolve: no backend call, no write of any kind.
                    result = {
                        'status': 'resolved',
                        'store': 'graphiti',
                        'uuid': existing[0].get('uuid'),
                        'minted': False,
                        'name': name,
                    }
                else:
                    # 0 matches observed under the lock we hold: the primitive's precondition.
                    uuid = await self.graphiti._mint_entity_node(
                        name, group_id=project_id, summary=summary,
                    )
                    result = {
                        'status': 'minted',
                        'store': 'graphiti',
                        'uuid': uuid,
                        'minted': True,
                        'name': name,
                    }
            op.result_summary = result

        # GUARD 7, the MINT branch only, and only once the lock is released. A
        # resolve created nothing and a refusal wrote nothing, so neither is
        # evidence of a mint storm.
        if result.get('minted'):
            await self._record_entity_mint(project_id, agent_id)

        return result

    async def _record_entity_mint(
        self, project_id: str, agent_id: str | None,
    ) -> None:
        """Count one MINT; escalate on a burst (INV-4, guard 7).

        Post-write and never blocking: this is a monitoring alarm, not a rate
        limiter. Crossing the threshold must not reject the mint that crossed
        it, or a legitimate large repair batch would fail mid-run over its own
        success count — precisely when the batch is going well.

        Counts the MINT branch ONLY. A resolve makes no backend call at all and
        the two refusals write nothing, so counting them would measure tool
        TRAFFIC while the operator question is how many new nodes entered the
        identity graph. Nothing sweeps orphan minted nodes, which is what makes
        that the load-bearing number.

        Called AFTER the identity lock is released, and the emit is dispatched
        through ``asyncio.to_thread`` because ``EscalationQueue.submit`` is a
        synchronous filesystem write — holding the lock across it would extend
        exactly the hold time the bounded acquire in ``ensure_entity_node``
        exists to bound, and would stall the event loop besides.

        One counter per ``(agent_id, project_id)``. Two independently-busy
        agents cannot sum into a false alarm, and one agent's mints in another
        project cannot inflate the count filed into this project's queue, so
        the number is reproducible from this project's own
        ``ensure_entity_node`` journal rows. Recon stage ids
        (``recon-stage-<stage>``) are project-independent, which is why the
        project is part of the key. The threshold and window are read LIVE off
        the shared config and passed INTO ``record()`` per call — captured
        once, they would make both green-tier leaves restart-only in disguise.
        """
        label = agent_id or '<unattributed>'
        cfg = getattr(self.config, 'entity_mint', None)
        threshold = getattr(cfg, 'storm_threshold', None)
        window_seconds = getattr(cfg, 'storm_window_seconds', None)
        if not isinstance(threshold, int) or isinstance(threshold, bool) \
                or not isinstance(window_seconds, int | float) \
                or isinstance(window_seconds, bool):
            # A corrupt or absent config leaf costs the ALARM, never the mint
            # that already landed — but it says so. Returning silently here
            # would disable the only signal a mint loop produces and tell
            # nobody, which is the same silent-degradation shape this alarm
            # exists to rule out; an operator who mistypes a leaf would lose
            # the alarm and never learn it. Deliberately LOUDER than the
            # `_record_content_amend` branch this otherwise mirrors, and in
            # the same shape as the `_known_projects` miss below: name the
            # offending leaf, carry its value, say what it costs, and say that
            # minting continues.
            if not self._entity_mint_storm_config_warned:
                self._entity_mint_storm_config_warned = True
                logger.warning(
                    'entity mint storm alarm DISABLED by a malformed config '
                    'leaf: entity_mint.storm_threshold=%r (want a non-bool '
                    'int), entity_mint.storm_window_seconds=%r (want a '
                    'non-bool int/float). No mint burst can be escalated '
                    'until this is fixed; minting continues meanwhile. Both '
                    'leaves are green-tier, so reload_config repairs this '
                    'with no restart. Logged once per contiguous run of bad '
                    'config, not once per mint.',
                    threshold, window_seconds,
                )
            return
        self._entity_mint_storm_config_warned = False

        # agent_id is caller-supplied and unbounded; KeyedStormCounters sweeps
        # the dormant ones on every record.
        storm = self._entity_mint_storm_counters.record(
            label,
            project_id,
            threshold=threshold,
            window_seconds=float(window_seconds),
            now=self._entity_mint_storm_time_provider(),
        )
        if storm is None:
            return

        # PROJECT ROOT resolution has NO FALLBACK. graphiti's ``group_id`` IS
        # the ``project_id``, so ``_known_projects`` is the correct and only
        # answer. Falling back to ``config.taskmaster.project_root`` is
        # forbidden: it defaults to ``'.'``, so the fallback files into the
        # server's cwd, where no operator watches, and reports success doing it
        # — a silent misfile is strictly worse than a logged refusal, because it
        # also destroys the evidence that the alarm ever fired.
        project_root = self._known_projects.get(project_id)
        if not project_root:
            logger.warning(
                'entity mint storm from agent_id=%r in project_id=%r '
                '(count=%s, threshold=%s, window_seconds=%s) could NOT be '
                'escalated: the project is absent from `_known_projects`, so '
                'no project queue can be resolved. %s to restore this alarm. '
                'Minting continues.',
                label, project_id, storm['count'], storm['threshold'],
                storm['window_seconds'], KNOWN_PROJECTS_REMEDY,
            )
            return

        # Never let the alarm's own failure reach the caller: the mint already
        # landed, and turning a completed mint into an exception would be
        # strictly worse than losing the signal. The escalator is itself
        # never-raise; this is the belt to its braces.
        try:
            await asyncio.to_thread(
                emit_entity_mint_storm_escalation,
                project_root,
                project_id=project_id,
                agent_id=label,
                count=storm['count'],
                threshold=storm['threshold'],
                window_seconds=storm['window_seconds'],
            )
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.exception(
                'entity mint storm escalation failed for agent %r in project %r '
                '(count=%s); the mint itself succeeded',
                label, project_id, storm['count'],
            )

    async def delete_episode(
        self,
        episode_id: str,
        project_id: str = 'main',
        cascade: bool = True,
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Delete a Graphiti episode's node; no cascade is applied, whatever *cascade* asks.

        The entities and RELATES_TO edges extracted from it survive and keep
        citing its uuid in ``r.episodes``. The cascade policy is human-gated:
        docs/dangling-episode-refs-sweep-2026-12/investigation.md.
        """
        async with self._journaled_op(
            'delete_episode', {'episode_id': episode_id, 'cascade': cascade},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            await self._journaled_backend_call(
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                backend='graphiti',
                operation='remove_episode',
                payload={'episode_id': episode_id},
                coro=self.graphiti.remove_episode(episode_id, group_id=project_id),
            )
            result = {
                'status': 'deleted', 'episode_id': episode_id,
                'cascade_requested': cascade, 'cascade_applied': False,
            }
            op.result_summary = result

        return result

    async def redact_episode_content(
        self,
        episode_uuid: str,
        new_content: str,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Replace one Graphiti episode's raw content in place, preserving its edges.

        The non-destructive counterpart to ``delete_episode`` for an episode
        whose text carries a leaked serialized tool-call fragment (task 3083).
        ``delete_episode`` would orphan its extracted edges' provenance, so the
        leak is neutralised in the raw text and the extracted knowledge is left alone.

        See ``GraphitiBackend.redact_episode_content`` for the full rationale
        and for the loud refusals (blank replacement, or a replacement that
        still carries a leak, or an absent episode uuid).

        Returns:
            ``{status, store, uuid, old_content, new_content}``.
        """
        # Truncated copies for the journal only — the full strings are
        # returned to the caller for audit.
        params = {'episode_uuid': episode_uuid, 'new_content': new_content[:200]}
        async with self._journaled_op(
            'redact_episode_content', params, source=_source, project_id=project_id,
            agent_id=agent_id, session_id=session_id, causation_id=causation_id,
        ) as op:
            result_data = await self._journaled_backend_call(
                write_op_id=op.write_op_id,
                causation_id=causation_id,
                backend='graphiti',
                operation='redact_episode_content',
                payload={'episode_uuid': episode_uuid},
                coro=self.graphiti.redact_episode_content(
                    episode_uuid, group_id=project_id, new_content=new_content,
                ),
            )
            op.result_summary = {'status': 'redacted'}

        return {
            'status': 'redacted',
            'store': 'graphiti',
            **(result_data or {}),
        }

    async def refresh_entity_summary(
        self,
        entity_uuid: str | None = None,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
        entity_name: str | None = None,
    ) -> dict:
        """Regenerate a Graphiti entity node's summary from its valid edges.

        Accepts either *entity_uuid* (canonical identifier) or *entity_name*
        (resolved via an exact name lookup).  When both are supplied, entity_uuid
        takes precedence.  Raises ValueError if neither is provided.

        Delegates to GraphitiBackend.refresh_entity_summary(), which queries
        remaining valid edges, deduplicates their facts, and writes back a
        clean summary. Logs the operation via write journal if available.

        Args:
            entity_uuid: UUID of the Entity node to refresh (optional when entity_name is given).
            entity_name: Exact entity name to resolve to a UUID (optional when entity_uuid is given).
            project_id: Project scope (for journal logging).
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.

        Returns:
            Dict from backend: {uuid, name, old_summary, new_summary, edge_count}.

        Raises:
            ValueError: if neither entity_uuid nor entity_name is provided.
        """
        if entity_uuid is None and entity_name is None:
            raise ValueError('Either entity_uuid or entity_name must be provided')

        # Resolve entity_name → UUID when UUID is not directly supplied
        if entity_uuid is None:
            assert entity_name is not None  # guaranteed by the ValueError check above
            entity_uuid = await self.graphiti.resolve_entity_by_name(
                entity_name, group_id=project_id
            )

        journal_params: dict = {'entity_uuid': entity_uuid}
        if entity_name is not None:
            journal_params['entity_name'] = entity_name
        async with self._journaled_op(
            'refresh_entity_summary', journal_params,
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            result = await self.graphiti.refresh_entity_summary(entity_uuid, group_id=project_id)
            op.result_summary = result

        return result

    async def set_entity_summary(
        self,
        entity_uuid: str | None = None,
        summary: str | None = None,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
        entity_name: str | None = None,
    ) -> dict:
        """Overwrite a Graphiti entity node's summary with explicit text, verbatim.

        Unlike refresh_entity_summary (which regenerates the summary from the
        entity's currently-valid edges), this writes *summary* exactly as given —
        it never reads or derives from edges. An empty string clears the summary
        entirely. This is the operator/reconciliation escape hatch for stale
        narrative text that edge-derived regeneration cannot remove.

        Accepts either *entity_uuid* (canonical identifier) or *entity_name*
        (resolved via an exact name lookup). When both are supplied, entity_uuid
        takes precedence. Raises ValueError if neither is provided, or if
        summary is not provided.

        Args:
            entity_uuid: UUID of the Entity node to overwrite (optional when entity_name is given).
            summary: Exact text to write as the new summary. May be '' to clear.
            entity_name: Exact entity name to resolve to a UUID (optional when entity_uuid is given).
            project_id: Project scope (for journal logging).
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.

        Returns:
            Dict from backend: {uuid, name, old_summary, new_summary}.

        Raises:
            ValueError: if summary is None, or if neither entity_uuid nor entity_name is provided.
        """
        if summary is None:
            raise ValueError('summary must be provided')
        if entity_uuid is None and entity_name is None:
            raise ValueError('Either entity_uuid or entity_name must be provided')

        # Resolve entity_name → UUID when UUID is not directly supplied
        if entity_uuid is None:
            assert entity_name is not None  # guaranteed by the ValueError check above
            entity_uuid = await self.graphiti.resolve_entity_by_name(
                entity_name, group_id=project_id
            )

        journal_params: dict = {'entity_uuid': entity_uuid}
        if entity_name is not None:
            journal_params['entity_name'] = entity_name
        async with self._journaled_op(
            'set_entity_summary', journal_params,
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            result = await self.graphiti.set_entity_summary(entity_uuid, summary, group_id=project_id)
            op.result_summary = result

        return result

    async def rename_entity(
        self,
        new_name: str | None = None,
        entity_uuid: str | None = None,
        entity_name: str | None = None,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Rename a Graphiti entity node to *new_name*, verbatim.

        Operator-facing escape hatch that corrects a mis-cased/mis-pluralized
        task-entity node name (e.g. 'task 132' -> 'Task 132') minted by
        graphiti-core's LLM entity extraction, for pre-existing bad nodes an
        episode may never re-touch (task 2110). Mirrors set_entity_summary's
        identifier-resolution, validation, and journal-logging contract.

        Accepts either *entity_uuid* (canonical identifier) or *entity_name*
        (resolved via an exact name lookup). When both are supplied, entity_uuid
        takes precedence. Raises ValueError if neither is provided, or if
        new_name is not provided or is empty.

        Args:
            new_name: Exact new name to write. Must be non-empty.
            entity_uuid: UUID of the Entity node to rename (optional when entity_name is given).
            entity_name: Exact entity name to resolve to a UUID (optional when entity_uuid is given).
            project_id: Project scope (for journal logging and group_id).
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.

        Returns:
            Dict from backend: {uuid, old_name, new_name}.

        Raises:
            ValueError: if new_name is None/empty, or if neither entity_uuid nor
                        entity_name is provided.
        """
        if not new_name:
            raise ValueError('new_name must be provided')
        if entity_uuid is None and entity_name is None:
            raise ValueError('Either entity_uuid or entity_name must be provided')

        # Resolve entity_name → UUID when UUID is not directly supplied
        if entity_uuid is None:
            assert entity_name is not None  # guaranteed by the ValueError check above
            entity_uuid = await self.graphiti.resolve_entity_by_name(
                entity_name, group_id=project_id
            )

        journal_params: dict = {'entity_uuid': entity_uuid, 'new_name': new_name}
        if entity_name is not None:
            journal_params['entity_name'] = entity_name
        async with self._journaled_op(
            'rename_entity', journal_params,
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            async with self._bounded_identity_lock(project_id):
                result = await self.graphiti.rename_entity_node(
                    entity_uuid, new_name, group_id=project_id,
                )
            op.result_summary = result

        return result

    async def rebuild_entity_summaries(
        self,
        project_id: str = 'main',
        force: bool = False,
        dry_run: bool = False,
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
        entity_uuids: list[str] | None = None,
    ) -> dict:
        """Batch-rebuild Entity node summaries from their current valid edges.

        Orchestrates the rebuild pipeline:
        1. Target selection — entity_uuids (targeted, bypasses detection) takes
           precedence over detect_stale_with_edges (force=False) or the
           whole node read (force=True).
        2. Fan-out — asyncio.Semaphore(20) + gather_collect (fused_memory.utils.async_utils)
           calling graphiti.rebuild_entity_from_edges for each target.
        3. Error accumulation — two-tier: gather_collect's Pass 1 (cancellation
           propagation) then per-entity dict accumulation (Pass 2).

        Logs the operation via write journal if available.

        Args:
            project_id: Project scope (determines FalkorDB graph).
            force: Rebuild every entity regardless of staleness.
            dry_run: Detect stale entities but do not write any summaries.
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.
            entity_uuids: When provided (non-empty), force-regenerate exactly
                these entities from their currently-valid edges, bypassing
                staleness detection entirely (takes precedence over force).

        Returns:
            Dict with keys: total_entities, stale_entities, rebuilt, skipped,
            errors, details, and the tri-state read completeness
            entities_complete / entities_incomplete_kind / edges_complete /
            edges_incomplete_kind.  True: the read was proven complete.
            False: it was observed incomplete; the rebuild proceeded on what
            was fetched and the policy warned.  None: no verdict for that
            read on this path, because the read was not issued.  The
            force=False dry_run probe issues no whole-graph edge read, so its
            edges_* are None and its entities_* carry the probe's node-read
            verdict.  Gate on ``is True``.  The raise/warn split is
            fused-memory/src/fused_memory/backends/graphiti_client.py::apply_incompleteness_policy.
        """
        async with self._journaled_op(
            'rebuild_entity_summaries', {'force': force, 'dry_run': dry_run, 'entity_uuids': entity_uuids},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            # --- Target selection ---
            targets: list[dict] = []
            all_edges: dict[str, list] = {}
            total_entities: int = 0
            not_found_details: list[dict] = []
            entities_completeness: ReadCompleteness | None = None
            edges_completeness: ReadCompleteness | None = None

            if entity_uuids is not None and len(entity_uuids) > 0:
                requested = list(dict.fromkeys(entity_uuids))  # dedupe, preserve order
                all_entities, entities_completeness = await read_entity_nodes_checked(
                    self.graphiti, group_id=project_id, log=logger
                )
                by_uuid = {e['uuid']: e for e in all_entities}
                targets = [
                    {'uuid': u, 'name': by_uuid[u]['name'], 'old_summary': by_uuid[u]['summary']}
                    for u in requested
                    if u in by_uuid
                ]
                not_found_details = [
                    {'uuid': u, 'name': None, 'status': 'not_found'}
                    for u in requested
                    if u not in by_uuid
                ]
                total_entities = len(targets)
                if not dry_run:
                    all_edges, edges_completeness = await read_all_valid_edges_checked(
                        self.graphiti, group_id=project_id, log=logger
                    )
            elif entity_uuids is not None:
                # entity_uuids == [] — explicit zero-count no-op, no backend calls.
                pass
            elif force:
                all_entities, entities_completeness = await read_entity_nodes_checked(
                    self.graphiti, group_id=project_id, log=logger
                )
                targets = [
                    {'uuid': e['uuid'], 'name': e['name'], 'old_summary': e['summary']}
                    for e in all_entities
                ]
                total_entities = len(all_entities)
                if not dry_run:
                    all_edges, edges_completeness = await read_all_valid_edges_checked(
                        self.graphiti, group_id=project_id, log=logger
                    )
            else:
                if dry_run:
                    probe = await self.graphiti.detect_stale_dry_run(
                        group_id=project_id, log=logger
                    )
                    stale = probe.stale
                    total_entities = probe.total_count
                    entities_completeness = probe.entities_completeness
                else:
                    detect_result = await self.graphiti.detect_stale_with_edges(
                        group_id=project_id, log=logger
                    )
                    stale = detect_result.stale
                    all_edges = detect_result.all_edges
                    total_entities = detect_result.total_count
                    entities_completeness = detect_result.entities_completeness
                    edges_completeness = detect_result.edges_completeness
                targets = [
                    {'uuid': s['uuid'], 'name': s['name'], 'old_summary': s['summary']}
                    for s in stale
                ]

            stale_entities = len(targets)
            rebuilt = 0
            skipped = 0
            errors = 0
            details: list[dict] = []

            if dry_run:
                skipped = stale_entities
                for t in targets:
                    details.append({
                        'uuid': t['uuid'],
                        'name': t['name'],
                        'status': 'skipped_dry_run',
                    })
            else:
                sem = asyncio.Semaphore(20)

                async def _rebuild_one(t: dict) -> dict:
                    async with sem:
                        edges = all_edges.get(t['uuid'], [])
                        return await self.graphiti.rebuild_entity_from_edges(
                            t['uuid'], t['name'], edges,
                            group_id=project_id,
                            old_summary=t['old_summary'],
                        )

                # Pass 1: propagate CancelledError before per-entity accumulation.
                try:
                    gather_results = await gather_collect(_rebuild_one(t) for t in targets)
                except BaseException as e:
                    if not isinstance(e, Exception):
                        logger.warning(
                            'rebuild_entity_summaries: cancellation signal received '
                            'group=%s rebuilt_so_far=%d errors_so_far=%d; propagating',
                            project_id, rebuilt, errors,
                        )
                    raise

                # Pass 2: per-entity accumulation.
                for t, r in zip(targets, gather_results, strict=True):
                    if isinstance(r, Exception):
                        errors += 1
                        logger.error(
                            'rebuild_entity_summaries: failed to rebuild node=%s name=%r: %s',
                            t['uuid'], t['name'], r,
                        )
                        details.append({
                            'uuid': t['uuid'],
                            'name': t['name'],
                            'status': 'error',
                            'error': str(r),
                        })
                    else:
                        if not isinstance(r, dict):
                            raise TypeError(
                                f'rebuild_entity_summaries: rebuild_entity_from_edges returned '
                                f'unexpected type {type(r).__name__!r} for node={t["uuid"]} '
                                f'name={t["name"]!r}'
                            )
                        rebuilt += 1
                        details.append({
                            'uuid': t['uuid'],
                            'name': t['name'],
                            'status': 'rebuilt',
                            'old_summary': r.get('old_summary', ''),
                            'new_summary': r.get('new_summary', ''),
                            'edge_count': r.get('edge_count', 0),
                        })

            # Requested UUIDs absent from the graph are reported alongside the
            # rebuilt/skipped/error details in both dry_run and write modes,
            # without affecting rebuilt/skipped/errors counts.
            details.extend(not_found_details)

            completeness = {
                **ReadCompleteness.result_keys('entities', entities_completeness),
                **ReadCompleteness.result_keys('edges', edges_completeness),
            }
            logger.info(
                'rebuild_entity_summaries: group=%s total=%d stale=%d rebuilt=%d '
                'skipped=%d errors=%d dry_run=%s force=%s entities_complete=%s '
                'edges_complete=%s',
                project_id, total_entities, stale_entities, rebuilt, skipped, errors,
                dry_run, force, completeness['entities_complete'],
                completeness['edges_complete'],
            )
            result = {
                'total_entities': total_entities,
                'stale_entities': stale_entities,
                'rebuilt': rebuilt,
                'skipped': skipped,
                'errors': errors,
                'details': details,
                **completeness,
            }
            op.result_summary = {
                key: result[key]
                for key in (
                    'total_entities', 'stale_entities', 'rebuilt', 'skipped', 'errors',
                    'entities_complete', 'edges_complete',
                )
            }

        return result

    async def merge_entities(
        self,
        deprecated_uuid: str,
        surviving_uuid: str,
        project_id: str = 'main',
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Merge two Graphiti entity nodes by redirecting edges and deleting the deprecated.

        Delegates to GraphitiBackend.merge_entities(), which validates both nodes,
        redirects all RELATES_TO edges AND relocates Episodic MENTIONS provenance
        from the deprecated node onto the surviving node, deletes the deprecated
        node, and refreshes the surviving node's summary.
        Logs the operation via write journal if available.

        Args:
            deprecated_uuid: UUID of the entity node to be deleted.
            surviving_uuid: UUID of the entity node that absorbs the edges.
            project_id: Project scope (for journal logging).
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.

        Returns:
            Audit dict from backend: {surviving_uuid, surviving_name, deprecated_uuid,
            deprecated_name, deprecated_summary, edges_redirected,
            mentions_redirected, residual_relationships_destroyed,
            duplicate_edges_removed, surviving_summary}.

            This dict is exactly what the journaled op persists as
            `result_summary` below, so the merge's provenance record — including
            the deprecated node's summary text, which nothing else preserves — is
            durable in the write journal and not only in the backend's log line.
        """
        async with self._journaled_op(
            'merge_entities', {'deprecated_uuid': deprecated_uuid, 'surviving_uuid': surviving_uuid},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            async with self._bounded_identity_lock(project_id):
                result = await self.graphiti.merge_entities(
                    deprecated_uuid, surviving_uuid, group_id=project_id,
                )
            op.result_summary = result

        # ζ (task 2899) — best-effort standing-decision invalidation. Reached
        # only on a SUCCESSFUL merge (a backend failure re-raises out of the
        # journaled block above, never landing here). The post-merge entity is a new
        # subject, so any ACTIVE decision on either merged uuid no longer
        # applies and is flipped to expired/merge. merge_entities is the
        # authoritative operation; this secondary consequence must NEVER break
        # it — a hook failure is logged and swallowed (the row simply stays
        # ACTIVE, caught later by TTL or the growth sweep).
        try:
            await self._expire_standing_decisions_for_merge(
                project_id, deprecated_uuid, surviving_uuid
            )
        except Exception as hook_exc:
            logger.warning(
                'merge_entities: standing-decision invalidation hook failed for '
                'deprecated=%s surviving=%s project_id=%s (merge already '
                'committed; row left ACTIVE for TTL/growth sweep): %s',
                deprecated_uuid,
                surviving_uuid,
                project_id,
                hook_exc,
            )

        return result

    async def _expire_standing_decisions_for_merge(
        self,
        project_id: str,
        deprecated_uuid: str,
        surviving_uuid: str,
    ) -> int:
        """Expire ACTIVE ``entity_standing_decision`` rows on EITHER merged uuid.

        ζ's ``merge_entities`` invalidation hook (task 2899). A merge fuses two
        entity nodes into one new subject, so a prior "this class of complaint
        about entity X was dismissed" decision on either the deprecated or the
        surviving uuid no longer applies — re-deriving the complaint once
        against the merged entity is correct (PRD §Staleness; also the first fix
        for the dangling-uuid hazard, research fact 9).

        Enumerates ACTIVE standing rows via ``list_entity_standing_decisions``
        (state=active) and filters to those whose ``entity_uuid`` is one of the
        two merged uuids, flipping each through the single-source
        :func:`~fused_memory.reconciliation.standing_decision_writer.expire_entity_standing_decision`
        primitive with ``reason='merge'``. List+filter is used (NOT
        ``get_active_entity_standing_decision``, which raises on >1 active
        grounds for one entity) so this stays robust to the future
        multiple-active-grounds-per-entity case.

        Returns the number of rows expired. An unwired ledger
        (``self.recon_ledger is None``) is a no-op returning ``0`` (did-not-run,
        never a spurious miss) — matching the ledger-None-returns-0 convention
        of the ζ growth sweep and the writer's guard.
        """
        ledger = getattr(self, 'recon_ledger', None)
        if ledger is None:
            return 0
        rows = await ledger.list_entity_standing_decisions(project_id, state=STATE_ACTIVE)
        merged_uuids = {deprecated_uuid, surviving_uuid}
        expired = 0
        for row in rows:
            if row.entity_uuid not in merged_uuids:
                continue
            # Per-row fail-safe: a single malformed row (e.g. a payload missing
            # edge_count_at_decision, which the flip helper reads directly) must
            # NOT block the sibling merged uuid's flip. Leave the bad row ACTIVE
            # (re-caught later by TTL or the growth sweep) and continue — the
            # same per-row guard _sweep_entity_standing_decision_growth uses.
            try:
                await expire_entity_standing_decision(
                    ledger, row, reason=EXPIRY_REASON_MERGE
                )
                expired += 1
            except Exception:
                logger.warning(
                    '_expire_standing_decisions_for_merge: flip to expired/merge '
                    'failed for entity_uuid=%s project_id=%s (left active for '
                    'TTL/growth sweep)',
                    row.entity_uuid,
                    project_id,
                    exc_info=True,
                )
        return expired

    async def delete_entity(
        self,
        entity_uuid: str,
        project_id: str = 'main',
        force: bool = False,
        agent_id: str | None = None,
        session_id: str | None = None,
        causation_id: str | None = None,
        _source: str = 'mcp_tool',
    ) -> dict:
        """Delete a Graphiti entity node by UUID, refreshing connected neighbours.

        Delegates to GraphitiBackend.delete_entity(), which validates the node
        exists, guards against accidental deletion of nodes with active edges
        (unless force=True), collects neighbours before deletion, performs
        DETACH DELETE, then refreshes each neighbour's summary.
        Logs the operation via write journal if available.

        Args:
            entity_uuid: UUID of the entity node to delete.
            project_id: Project scope (for Graphiti group_id and journal logging).
            force: When True, bypass the active-edges guard.
            agent_id: Which agent is calling (optional).
            session_id: Session context (optional).
            causation_id: Reconciliation causation ID (optional).
            _source: Source label for journal entry.

        Returns:
            Audit dict from backend: {deleted_uuid, deleted_name, active_edge_count,
            forced, connected_refreshed}.

        Raises:
            NodeNotFoundError: if the entity does not exist.
            ActiveEdgesError: if the node has valid active edges and force=False.
        """
        async with self._journaled_op(
            'delete_entity', {'entity_uuid': entity_uuid, 'force': force},
            source=_source, project_id=project_id, agent_id=agent_id,
            session_id=session_id, causation_id=causation_id,
        ) as op:
            async with self._bounded_identity_lock(project_id):
                result = await self.graphiti.delete_entity(
                    entity_uuid, group_id=project_id, force=force,
                )
            op.result_summary = result

        return result

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------

    async def get_status(self, project_id: str | None = None) -> dict:
        """Health check and per-project statistics for both backends."""
        status: dict[str, Any] = {}

        # Graphiti connectivity + project discovery
        graphiti_counts: dict[str, int] = {}
        graphiti_status: dict[str, Any]
        try:
            graphs = await self.graphiti.list_graphs()
            for graph_name in graphs:
                try:
                    graphiti_counts[graph_name] = await self.graphiti.node_count(graph_name)
                except Exception:
                    graphiti_counts[graph_name] = -1
            graphiti_status = {'connected': True}
        except Exception as e:
            graphiti_status = {'connected': False, 'error': str(e)}
        graphiti_status['server_settings'] = (await self.graphiti.read_server_settings()).to_status()
        status['graphiti'] = graphiti_status

        # Mem0 connectivity + project discovery
        mem0_counts: dict[str, int] = {}
        try:
            mem0_projects = await self.mem0.list_projects()
            for pid, _collection_name in mem0_projects:
                try:
                    scope = Scope(project_id=pid)
                    mem0_counts[pid] = await self.mem0.count(scope)
                except Exception:
                    mem0_counts[pid] = -1
            status['mem0'] = {'connected': True}
        except Exception as e:
            status['mem0'] = {'connected': False, 'error': str(e)}

        # Merge into per-project dict
        all_project_ids = sorted(set(graphiti_counts) | set(mem0_counts))
        if project_id:
            all_project_ids = [p for p in all_project_ids if p == project_id]
        projects: dict[str, dict] = {}
        for pid in all_project_ids:
            projects[pid] = {
                'graphiti_nodes': graphiti_counts.get(pid, 0),
                'mem0_memories': mem0_counts.get(pid, 0),
            }
        status['projects'] = projects

        # Queue stats — scoped to project_id when given so dead-letter counts
        # reflect only this project's rows, not the global write_queue table.
        try:
            status['queue'] = await self.durable_queue.get_stats(group_id=project_id)
        except Exception as e:
            status['queue'] = {'error': str(e)}

        status['plan_route'] = await self._plan_route_status(status.get('queue'), project_id)

        # Server uptime fields (informational; dashboard reads uptime_seconds as primary)
        status['started_at'] = self._started_at.isoformat()
        status['uptime_seconds'] = int(time.monotonic() - self._start_monotonic)

        return status

    def get_consolidation_tools(self) -> dict:
        """Return the restricted tool set for the consolidation agent."""
        return {
            'search': self.search,
            'add_memory': self.add_memory,
            'delete_memory': self.delete_memory,
            'get_episodes': self.get_episodes,
            'get_status': self.get_status,
        }
